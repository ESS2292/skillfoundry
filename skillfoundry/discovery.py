"""Phase A Federated External Discovery: local-first gating, secret redaction, caching, deduplication, and ranking."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from skillfoundry.adapters import ADAPTER_REGISTRY
from skillfoundry.adapters.base import DiscoveryAdapter, ExternalCandidate
from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.retrieval import cosine_similarity, find_skills

# Secret & private-context redaction patterns (NEVER leak local paths, tokens, or credentials to public registries)
_SECRET_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("api_key", re.compile(r"\b(?:sk|pk|ob_sk|ghp|gho|ghu|github_pat|xox[baprs]|AIza)[-_A-Za-z0-9]{10,}\b")),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}")),
    ("kv_secret", re.compile(r"(?i)\b(?:api[_-]?key|token|secret|password|passwd|auth)\s*[:=]\s*\S+")),
    ("windows_path", re.compile(r"(?i)\b[A-Z]:\\[^\s\"']+")),
    ("unix_home_path", re.compile(r"(?:^|\s)(?:/Users/|/home/|/root/|/etc/|/var/)[^\s\"']+")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("private_ip", re.compile(r"\b(?:127\.\d+\.\d+\.\d+|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[0-1])\.\d+\.\d+)\b")),
    ("long_hex", re.compile(r"\b[0-9a-fA-F]{32,}\b")),
]

_PERMISSIVE_LICENSES = frozenset(
    {"MIT", "APACHE-2.0", "BSD-2-CLAUSE", "BSD-3-CLAUSE", "ISC", "MPL-2.0", "UNLICENSE", "CC0-1.0"}
)


def sanitize_discovery_query(raw_query: str) -> Tuple[str, List[str]]:
    """Strip secrets, local paths, emails, and private IPs before querying any public registry."""
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", raw_query or "")
    redacted: List[str] = []
    for label, pat in _SECRET_PATTERNS:
        if pat.search(cleaned):
            cleaned = pat.sub(" ", cleaned)
            redacted.append(label)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Cap query length to avoid oversharing verbose prompts
    if len(cleaned) > 160:
        cleaned = cleaned[:160].rsplit(" ", 1)[0].strip()
        redacted.append("truncated_length")
    return cleaned, redacted


@dataclass
class SourceStatus:
    source_id: str
    adapter: str
    status: str  # "ok" | "cache_hit" | "offline" | "disabled" | "error"
    count: int = 0
    error: Optional[str] = None


@dataclass
class DiscoveryResult:
    status: str  # "local_hit" | "ok" | "offline" | "disabled" | "no_matches" | "blocked_empty_query"
    raw_query: str
    sanitized_query: str
    redactions: List[str]
    network_called: bool
    cache_hits: int
    local_match: Optional[Dict[str, Any]] = None
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    sources: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _deduplicate_candidates(candidates: List[ExternalCandidate]) -> List[ExternalCandidate]:
    """Conservative identity merge: dedupe by (repo, path) or normalized source_url."""
    merged: Dict[str, ExternalCandidate] = {}
    for c in candidates:
        if c.repo and c.path:
            key = f"rp:{c.repo.lower()}::{c.path.lower()}"
        else:
            key = f"url:{c.source_url.rstrip('/').lower()}"
        existing = merged.get(key)
        if existing is None:
            merged[key] = c
            continue
        # Prefer candidate with pinned commit SHA (40 hex chars), then higher stars, then longer description
        def _quality(x: ExternalCandidate) -> Tuple[int, int, int]:
            is_sha = 1 if re.fullmatch(r"[0-9a-fA-F]{40}", x.revision or "") else 0
            return (is_sha, x.stars, len(x.description))

        if _quality(c) > _quality(existing):
            merged[key] = c
    return list(merged.values())


def _rank_candidates(
    candidates: List[ExternalCandidate],
    sanitized_query: str,
    client: Any,
    cfg: FoundryConfig,
    vault_names: set[str],
) -> List[ExternalCandidate]:
    """70% relevance (tokens + optional local embedding) + 20% trust/license + 10% community signal."""
    if not candidates:
        return []
    q_tokens = {t for t in re.findall(r"[a-z0-9]{2,}", sanitized_query.lower())}

    # Optional local embedding similarity (best-effort, zero network)
    q_vec: Optional[List[float]] = None
    cand_vecs: List[Optional[List[float]]] = [None] * len(candidates)
    if client is not None and hasattr(client, "embed_batch"):
        try:
            texts = [sanitized_query] + [f"{c.name} {c.description} {c.path}" for c in candidates]
            vecs = client.embed_batch(texts, model=cfg.embed_model, keep_alive=cfg.embed_keep_alive)
            if len(vecs) == len(texts):
                q_vec = vecs[0]
                cand_vecs = vecs[1:]
        except Exception:
            q_vec = None

    for c, cvec in zip(candidates, cand_vecs):
        c.already_in_vault = c.name.lower() in vault_names
        hay = {t for t in re.findall(r"[a-z0-9]{2,}", f"{c.name} {c.description} {c.path} {c.repo}".lower())}
        tok_rel = (len(q_tokens & hay) / max(1, len(q_tokens))) if q_tokens else 0.0
        emb_rel = max(0.0, cosine_similarity(q_vec, cvec)) if (q_vec and cvec) else tok_rel
        relevance = 0.55 * emb_rel + 0.45 * tok_rel

        lic_upper = (c.license or "UNKNOWN").upper()
        lic_score = 1.0 if lic_upper in _PERMISSIVE_LICENSES else (0.35 if lic_upper != "UNKNOWN" else 0.2)
        pin_bonus = 0.2 if re.fullmatch(r"[0-9a-fA-F]{40}", c.revision or "") else 0.0
        trust = min(1.0, 0.8 * lic_score + pin_bonus)

        popularity = min(1.0, math.log1p(max(0, c.stars)) / 10.0)
        archived_pen = 0.25 if c.metadata.get("archived") else 0.0
        total = max(0.0, 0.70 * relevance + 0.20 * trust + 0.10 * popularity - archived_pen)
        c.score = round(total, 4)

    candidates.sort(key=lambda x: (-x.score, x.already_in_vault, x.name.lower()))
    return candidates


def discover_skills(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    query: str,
    *,
    limit: int = 10,
    source_ids: Optional[List[str]] = None,
    offline: bool = False,
    skip_if_local_hit: bool = True,
    force_refresh: bool = False,
    adapters: Optional[Dict[str, DiscoveryAdapter]] = None,
) -> DiscoveryResult:
    """Federated read-only public discovery with local-first gating, secret redaction, and SQLite caching."""
    # 1. Local-first gate: confident local hit MUST NEVER access external network
    if skip_if_local_hit and db.count_skills() > 0:
        local = find_skills(db, client, cfg, query, k=3, use_judge=False)
        if local.candidates:
            top = local.candidates[0]
            local_confident = (
                (local.retrieval_mode == "hybrid_rrf" and float(top["cosine_score"]) >= cfg.discovery_local_hit_threshold)
                or (local.retrieval_mode == "fts5_only_fallback" and float(top["bm25_score"]) >= 2.0)
            )
            if local_confident:
                return DiscoveryResult(
                    status="local_hit",
                    raw_query=query,
                    sanitized_query="",
                    redactions=[],
                    network_called=False,
                    cache_hits=0,
                    local_match={
                        "skill": top["name"],
                        "cosine_score": top["cosine_score"],
                        "bm25_score": top["bm25_score"],
                        "retrieval_mode": local.retrieval_mode,
                        "suggest": local.suggest,
                    },
                    candidates=[],
                    sources=[],
                )

    if not cfg.discovery_enabled:
        return DiscoveryResult(
            status="disabled",
            raw_query=query,
            sanitized_query="",
            redactions=[],
            network_called=False,
            cache_hits=0,
        )

    # 2. Mandatory query sanitization (strip secrets, paths, emails, private IPs)
    sanitized, redactions = sanitize_discovery_query(query)
    if len(sanitized) < 2:
        return DiscoveryResult(
            status="blocked_empty_query",
            raw_query=query,
            sanitized_query=sanitized,
            redactions=redactions,
            network_called=False,
            cache_hits=0,
        )

    eff_offline = offline or cfg.discovery_offline
    registry = adapters if adapters is not None else ADAPTER_REGISTRY
    per_source_limit = min(max(1, limit), cfg.discovery_max_candidates_per_source)
    allowed_ids = {s.strip() for s in source_ids} if source_ids else None

    raw_candidates: List[ExternalCandidate] = []
    source_statuses: List[SourceStatus] = []
    network_called = False
    cache_hits = 0

    for src in cfg.discovery_sources:
        sid = str(src.get("id") or "unknown")
        adapter_name = str(src.get("adapter") or "")
        if allowed_ids is not None and sid not in allowed_ids:
            continue
        if not src.get("enabled", True):
            source_statuses.append(SourceStatus(source_id=sid, adapter=adapter_name, status="disabled"))
            continue

        adapter = registry.get(adapter_name)
        if adapter is None:
            source_statuses.append(
                SourceStatus(
                    source_id=sid,
                    adapter=adapter_name,
                    status="error",
                    error=f"Unknown adapter '{adapter_name}'",
                )
            )
            continue

        src_fingerprint = json.dumps(src, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        policy_fingerprint = json.dumps(
            {
                "allowed_licenses": sorted(x.upper() for x in cfg.acquisition_allowed_licenses),
                "blocked_licenses": sorted(x.upper() for x in cfg.acquisition_blocked_licenses),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        cache_key = hashlib.sha256(
            f"v3|{sid}|{adapter_name}|{src_fingerprint}|{policy_fingerprint}|{sanitized.lower()}|{per_source_limit}".encode("utf-8")
        ).hexdigest()

        if not force_refresh:
            cached = db.get_discovery_cache(cache_key)
            if cached is not None:
                cands = [ExternalCandidate.from_dict(item) for item in (cached.get("payload") or [])]
                raw_candidates.extend(cands)
                cache_hits += 1
                source_statuses.append(
                    SourceStatus(source_id=sid, adapter=adapter_name, status="cache_hit", count=len(cands))
                )
                continue

        if eff_offline:
            source_statuses.append(SourceStatus(source_id=sid, adapter=adapter_name, status="offline"))
            continue

        network_called = True
        try:
            found = adapter.search(
                src,
                sanitized,
                limit=per_source_limit,
                timeout_s=cfg.discovery_timeout_s,
                max_bytes=cfg.discovery_max_response_bytes,
            )
            found = found[:per_source_limit]
            db.set_discovery_cache(
                cache_key=cache_key,
                source_id=sid,
                query_text=sanitized,
                payload=[c.to_dict() for c in found],
                ttl_s=cfg.discovery_cache_ttl_s,
            )
            raw_candidates.extend(found)
            source_statuses.append(SourceStatus(source_id=sid, adapter=adapter_name, status="ok", count=len(found)))
        except Exception as exc:
            source_statuses.append(
                SourceStatus(source_id=sid, adapter=adapter_name, status="error", error=str(exc))
            )

    # 3. Deduplicate, annotate against local Vault, rank, and persist candidates
    vault_names = {s["name"].lower() for s in db.list_all_skills(include_embeddings=False)}
    deduped = _deduplicate_candidates(raw_candidates)
    ranked = _rank_candidates(deduped, sanitized, client, cfg, vault_names)
    bounded = ranked[: min(limit, cfg.discovery_max_total_candidates)]

    persisted_dicts: List[Dict[str, Any]] = []
    for c in bounded:
        cid = db.upsert_external_candidate(c.to_dict())
        c.id = cid
        persisted_dicts.append(c.to_dict())

    if eff_offline and not persisted_dicts:
        overall = "offline"
    elif persisted_dicts:
        overall = "ok"
    else:
        overall = "no_matches"

    return DiscoveryResult(
        status=overall,
        raw_query=query,
        sanitized_query=sanitized,
        redactions=redactions,
        network_called=network_called,
        cache_hits=cache_hits,
        candidates=persisted_dicts,
        sources=[asdict(s) for s in source_statuses],
    )
