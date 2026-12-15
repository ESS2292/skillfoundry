"""Phase F Performance (U15 Bounded Predictive Preloading & U17 Adaptive Routing + Context/Version-Keyed Cache)."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

from skillfoundry.v3.ranking import rank_eligible_candidates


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
