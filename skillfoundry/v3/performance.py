"""Phase F Performance (U15 Bounded Predictive Preloading & U17 Adaptive Routing + Context/Version-Keyed Cache)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.v3.identity import canonical_sha256, parse_markdown_sections
from skillfoundry.v3.ranking import rank_eligible_candidates
from skillfoundry.v3.reader import build_skill_outline_markdown
from skillfoundry.v3.store import V3Store

# Workspace/repo context indicator files -> stack signal keywords for predictive prefetch
_WORKSPACE_SIGNAL_FILES: Dict[str, Tuple[str, ...]] = {
    "pyproject.toml": ("python", "pytest", "pip"),
    "requirements.txt": ("python", "pip"),
    "package.json": ("node", "javascript", "typescript", "npm"),
    "tsconfig.json": ("typescript", "node"),
    "next.config.js": ("nextjs", "react", "typescript"),
    "next.config.mjs": ("nextjs", "react", "typescript"),
    "next.config.ts": ("nextjs", "react", "typescript"),
    "Cargo.toml": ("rust", "cargo"),
    "go.mod": ("go", "golang"),
    "Dockerfile": ("docker", "container"),
    "wrangler.toml": ("cloudflare", "workers", "wrangler"),
    "wrangler.jsonc": ("cloudflare", "workers", "wrangler"),
    "firebase.json": ("firebase", "firestore"),
    "vercel.json": ("vercel", "deployment"),
    "terraform.tf": ("terraform", "iac"),
    "main.tf": ("terraform", "iac"),
}


def predictive_prefetch_v3(
    *,
    workspace: str,
    budget_bytes: int,
    max_items: int,
    requests: Sequence[Dict[str, Any]],
    cap_bytes: int = 65536,
) -> Dict[str, Any]:
    """U15: Preload approved metadata/outlines/sections within strict byte & item caps; never loads full bodies or executes tasks."""
    eff_cap = min(max(0, int(budget_bytes)), int(cap_bytes))
    limit = max(0, int(max_items))
    if eff_cap == 0 or limit == 0:
        return {"workspace": workspace, "prefetched": [], "bytes_loaded": 0}

    eligible: List[Dict[str, Any]] = []
    for req in requests:
        if req.get("approved") is not True:
            continue
        kind = str(req.get("kind") or "metadata").lower()
        if kind not in ("metadata", "outline", "section"):
            continue
        size = int(req.get("bytes", 0))
        if size <= 0 or size > eff_cap:
            continue
        eligible.append(req)

    eligible.sort(key=lambda r: (-float(r.get("score", 0.0)), int(r.get("bytes", 0)), str(r.get("skill"))))

    prefetched: List[str] = []
    bytes_loaded = 0
    for req in eligible:
        if len(prefetched) >= limit:
            break
        size = int(req["bytes"])
        if bytes_loaded + size > eff_cap:
            continue
        sname = str(req["skill"])
        if sname not in prefetched:
            prefetched.append(sname)
            bytes_loaded += size

    return {
        "workspace": workspace,
        "prefetched": prefetched,
        "bytes_loaded": bytes_loaded,
    }


def adaptive_route_compute_v3(
    *,
    request: Dict[str, Any],
    catalog: Sequence[Dict[str, Any]],
    mandatory: Sequence[str],
    now_ms: int,
    cache: Optional[Dict[str, Any]] = None,
    cosine: Optional[float] = None,
    margin: Optional[float] = None,
    judge_reply: Optional[Dict[str, Any]] = None,
    skip_cosine: float = 0.80,
    skip_margin: float = 0.14,
    min_judge_fit: int = 7,
) -> Dict[str, Any]:
    """U17: Context/policy/catalog-keyed decision cache + adaptive deterministic-vs-judge routing."""
    budget = int(request.get("budget", 8000))
    active_approved = {
        str(c.get("skill") or c.get("name")): c
        for c in catalog
        if c.get("approved", True) is True and c.get("compatible", True) is True
    }

    # 1. Validate cache key equality, TTL freshness, and active catalog approval
    if isinstance(cache, dict) and isinstance(cache.get("key"), dict):
        key_matches = cache["key"] == request
        not_expired = int(now_ms) < int(cache.get("expires_ms", 0))
        cached_skills = [str(s) for s in (cache.get("skills") or [])]
        still_approved = all(s in active_approved and int(active_approved[s].get("tokens", 0)) <= budget for s in cached_skills)
        if key_matches and not_expired and still_approved:
            act = "select" if len(cached_skills) == 1 else ("compose" if len(cached_skills) > 1 else "abstain")
            return {
                "action": act,
                "cache_hit": True,
                "skills": cached_skills,
                "judge_calls": 0,
            }

    # 2. Cache miss -> run deterministic candidate filtering & ranking
    enriched_catalog = []
    for item in catalog:
        c = dict(item)
        if cosine is not None and "cosine" not in c:
            c["cosine"] = cosine
        enriched_catalog.append(c)

    ranked = rank_eligible_candidates(enriched_catalog, mandatory=mandatory, budget=budget)
    if ranked["action"] != "select" or not ranked["skills"]:
        return {
            "action": "abstain",
            "cache_hit": False,
            "skills": [],
            "missing": ranked.get("missing", list(mandatory)),
            "judge_calls": 0,
        }

    # 3. High-confidence deterministic fast path skips local LLM judge
    eff_cos = float(cosine if cosine is not None else 0.0)
    eff_margin = float(margin if margin is not None else 1.0)
    if eff_cos >= skip_cosine and eff_margin >= skip_margin:
        return {
            "action": "select",
            "cache_hit": False,
            "skills": ranked["skills"],
            "judge_calls": 0,
        }

    # 4. Ambiguous / borderline similarity -> invoke local judge once and honor explicit rejection
    if judge_reply is not None:
        pick = judge_reply.get("pick")
        evals = {str(e.get("name")): float(e.get("fit", 0)) for e in (judge_reply.get("evaluations") or []) if isinstance(e, dict)}
        if isinstance(pick, str) and pick in active_approved and evals.get(pick, min_judge_fit) >= min_judge_fit:
            return {
                "action": "select",
                "cache_hit": False,
                "skills": [pick],
                "judge_calls": 1,
            }
        return {
            "action": "abstain",
            "cache_hit": False,
            "skills": [],
            "judge_calls": 1,
        }

    return {
        "action": "select",
        "cache_hit": False,
        "skills": ranked["skills"],
        "judge_calls": 0,
    }


def detect_workspace_signals(workspace_dir: Optional[Path]) -> List[str]:
    """Read-only workspace file inspection to extract stack signals for predictive prefetch."""
    if workspace_dir is None:
        return []
    root = Path(workspace_dir)
    if not root.is_dir():
        return []
    signals: List[str] = []
    for fname, sigs in _WORKSPACE_SIGNAL_FILES.items():
        if (root / fname).exists():
            for s in sigs:
                if s not in signals:
                    signals.append(s)
    if (root / ".github" / "workflows").is_dir():
        for s in ("ci", "github", "actions"):
            if s not in signals:
                signals.append(s)
    return signals


def build_outline_cache_key(skill: str, version: int, package_sha: str) -> str:
    return canonical_sha256({"kind": "outline", "skill": skill, "version": int(version), "package_sha": package_sha.lower()})


def prefetch_for_workspace_context(
    db: FoundryDB,
    store: V3Store,
    cfg: FoundryConfig,
    *,
    workspace: str,
    policy_sha: str,
    catalog_sha: str,
    signals: Sequence[str] = (),
    workspace_dir: Optional[Path] = None,
    candidate_skills: Optional[Sequence[Dict[str, Any]]] = None,
    max_items: int = 8,
    cap_bytes: int = 65536,
    ttl_s: int = 600,
    now_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """Bounded outline prefetch driven by workspace/repo context signals, cached persistently in sf3_cache."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    eff_signals = list(dict.fromkeys([*(str(s).strip().lower() for s in signals if str(s).strip()), *detect_workspace_signals(workspace_dir)]))
    active_catalog = store.get_active_catalog()
    skills_by_name = {s["name"]: s for s in db.list_all_skills(include_embeddings=False)}

    scored_reqs: List[Dict[str, Any]] = []
    outline_payloads: Dict[str, Dict[str, Any]] = {}

    # Seed priority scores from explicit candidate_skills if provided
    cand_boost = {
        str(c.get("skill") or c.get("name")): float(c.get("score", 0.5))
        for c in (candidate_skills or [])
        if c.get("skill") or c.get("name")
    }

    for crec in active_catalog:
        sname = str(crec["skill"])
        ver = int(crec["version"])
        pkg_sha = str(crec["package_sha"]).lower()
        srow = skills_by_name.get(sname) or {}
        hay = f"{sname} {srow.get('description', '')} {srow.get('tags', '')} {' '.join(crec['manifest'].get('capabilities') or [])}".lower()
        sig_hits = sum(1 for sig in eff_signals if sig in hay)
        base_score = cand_boost.get(sname, 0.0) + (0.25 * sig_hits)
        if base_score <= 0.0 and eff_signals:
            continue
        if base_score <= 0.0 and not eff_signals and not cand_boost:
            base_score = 0.10

        secs = crec["manifest"].get("sections") or []
        cpath = Path(str(srow.get("canonical_path") or crec.get("object_ref") or ""))
        pkg_root = cpath.parent if cpath.is_file() else None
        outline_text = build_skill_outline_markdown(
            skill=sname,
            version=ver,
            parsed_secs=secs,
            pkg_root=pkg_root,
            files_meta=crec["manifest"].get("files") or (),
        )
        b_size = len(outline_text.encode("utf-8"))

        scored_reqs.append(
            {
                "skill": sname,
                "approved": True,
                "kind": "outline",
                "bytes": max(1, b_size),
                "score": round(base_score, 4),
            }
        )
        outline_payloads[sname] = {
            "skill": sname,
            "version": ver,
            "package_sha": pkg_sha,
            "outline": outline_text,
            "tokens": max(1, len(outline_text) // 4),
        }

    plan = predictive_prefetch_v3(
        workspace=workspace,
        budget_bytes=cap_bytes,
        max_items=max_items,
        requests=scored_reqs,
        cap_bytes=cap_bytes,
    )

    cached_count = 0
    for sname in plan["prefetched"]:
        payload = outline_payloads.get(sname)
        if not payload:
            continue
        key = build_outline_cache_key(sname, payload["version"], payload["package_sha"])
        store.cache_put(
            namespace="section",
            scope=workspace,
            key=key,
            policy_sha=policy_sha,
            catalog_sha=catalog_sha,
            value=payload,
            ttl_s=ttl_s,
            max_entries=256,
            now_ms=ts_ms,
        )
        cached_count += 1

    return {
        "workspace": workspace,
        "signals": eff_signals,
        "prefetched": plan["prefetched"],
        "bytes_loaded": plan["bytes_loaded"],
        "cached_entries": cached_count,
    }


class PersistentQueryCache:
    """SQLite-backed query & metadata cache over sf3_cache that survives MCP server restarts."""

    def __init__(self, store: V3Store, *, default_ttl_s: int = 300, max_entries: int = 256) -> None:
        self.store = store
        self.default_ttl_s = max(1, int(default_ttl_s))
        self.max_entries = max(16, int(max_entries))

    def make_key(self, payload: Dict[str, Any], *, policy_sha: str, catalog_sha: str) -> str:
        return canonical_sha256({**payload, "policy_sha": policy_sha, "catalog_sha": catalog_sha})

    def get(
        self,
        *,
        namespace: str,
        scope: str,
        payload: Dict[str, Any],
        policy_sha: str,
        catalog_sha: str,
        now_ms: Optional[int] = None,
    ) -> Optional[Any]:
        key = self.make_key(payload, policy_sha=policy_sha, catalog_sha=catalog_sha)
        return self.store.cache_get(
            namespace=namespace,
            scope=scope,
            key=key,
            policy_sha=policy_sha,
            catalog_sha=catalog_sha,
            now_ms=now_ms,
        )

    def put(
        self,
        *,
        namespace: str,
        scope: str,
        payload: Dict[str, Any],
        policy_sha: str,
        catalog_sha: str,
        value: Any,
        ttl_s: Optional[int] = None,
        now_ms: Optional[int] = None,
    ) -> str:
        key = self.make_key(payload, policy_sha=policy_sha, catalog_sha=catalog_sha)
        self.store.cache_put(
            namespace=namespace,
            scope=scope,
            key=key,
            policy_sha=policy_sha,
            catalog_sha=catalog_sha,
            value=value,
            ttl_s=int(ttl_s if ttl_s is not None else self.default_ttl_s),
            max_entries=self.max_entries,
            now_ms=now_ms,
        )
        return key
