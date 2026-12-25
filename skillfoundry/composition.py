"""Phase D Skill Composition: ordered, conflict-free, budget-bounded skill sets with explicit coverage."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.retrieval import cosine_similarity, find_skills

_ROLE_ORDER = {"workflow": 0, "domain": 1, "tool": 2}


@dataclass
class CompositionResult:
    status: str  # "COMPOSED" | "INSUFFICIENT" | "OVER_BUDGET" | "CONFLICT"
    skills: List[Dict[str, Any]] = field(default_factory=list)
    ordered_names: List[str] = field(default_factory=list)
    coverage_ratio: float = 0.0
    covered_requirements: List[str] = field(default_factory=list)
    missing_requirements: List[str] = field(default_factory=list)
    total_token_est: int = 0
    conflicts_skipped: List[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_STOP_WORDS = frozenset(
    {
        "to", "in", "on", "at", "by", "of", "or", "an", "as", "is", "it", "be",
        "do", "if", "so", "no", "up", "we", "he", "me", "my", "us", "am",
        "the", "and", "for", "with", "that", "this", "from", "into", "must",
        "should", "need", "needs", "use", "using", "used", "can", "will", "are",
        "all", "any", "not", "but", "have", "has", "had", "our", "your", "their",
    }
)
_CAP_TOKEN_RE = re.compile(r"(?:[a-z0-9]+(?:\+\+|#)|\.[a-z0-9]{2,}|[a-z0-9]{2,})")


def _normalize_cap_token(tok: str) -> str:
    t = tok.lstrip(".")
    if len(t) >= 5 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def _req_tokens(req: str) -> set[str]:
    raw = _CAP_TOKEN_RE.findall((req or "").lower())
    out: set[str] = set()
    for tok in raw:
        if tok in _STOP_WORDS:
            continue
        out.add(_normalize_cap_token(tok))
    return out


def _skill_covers_req(skill: Dict[str, Any], req: str) -> bool:
    rtoks = _req_tokens(req)
    if not rtoks:
        return False
    hay = f"{skill['name']} {skill.get('description', '')} {skill.get('skill_card', '')} {skill.get('tags', '')}".lower()
    htoks = {_normalize_cap_token(t) for t in _CAP_TOKEN_RE.findall(hay) if t not in _STOP_WORDS}
    if not htoks:
        return False
    overlap = len(rtoks & htoks)
    if len(rtoks) <= 2:
        return overlap == len(rtoks)
    return (overlap / len(rtoks)) >= 0.60 or (len(rtoks) >= 4 and overlap >= 3)


_TOOL_META_CACHE: Dict[tuple[str, int, int], set[str]] = {}


def _parse_tool_list(raw: Any) -> set[str]:
    if isinstance(raw, str):
        parts = re.split(r"[,\s]+", raw.strip())
        return {p.strip().lower() for p in parts if p.strip()}
    if isinstance(raw, (list, tuple, set)):
        out: set[str] = set()
        for item in raw:
            s = str(item).strip().lower()
            if s:
                out.add(s)
        return out
    return set()


def _skill_required_tools(row: Dict[str, Any]) -> set[str]:
    """Extract declared required_tools / allowed-tools from frontmatter (lowercased, mtime-cached)."""
    from pathlib import Path

    raw_tools = row.get("required_tools")
    if isinstance(raw_tools, (list, tuple, set, str)):
        return _parse_tool_list(raw_tools)
    cpath = row.get("canonical_path")
    if not cpath:
        return set()
    p = Path(str(cpath))
    try:
        st = p.stat()
    except OSError:
        return set()
    cache_key = (str(p), st.st_mtime_ns, st.st_size)
    cached = _TOOL_META_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        text = p.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
    except Exception:
        return set()
    result: set[str] = set()
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            try:
                import yaml

                meta = yaml.safe_load(parts[1]) or {}
            except Exception:
                meta = {}
            if isinstance(meta, dict):
                result |= _parse_tool_list(meta.get("required_tools"))
                result |= _parse_tool_list(meta.get("allowed-tools"))
                result |= _parse_tool_list(meta.get("allowed_tools"))
    if len(_TOOL_META_CACHE) > 4096:
        _TOOL_META_CACHE.clear()
    _TOOL_META_CACHE[cache_key] = result
    return result


def skill_allowed_by_tools(
    row: Dict[str, Any],
    *,
    allowed_tools: Sequence[str] = (),
    denied_tools: Sequence[str] = (),
    allowed_restricted: bool = False,
) -> tuple[bool, str]:
    """Check whether a skill's required_tools satisfy explicit denied/allowed tool constraints."""
    req = _skill_required_tools(row)
    if not req:
        return True, ""
    denied = {str(t).strip().lower() for t in denied_tools if str(t).strip()}
    blocked = sorted(req & denied)
    if blocked:
        return False, f"requires denied tool(s): {', '.join(blocked)}"
    allowed = {str(t).strip().lower() for t in allowed_tools if str(t).strip()}
    if allowed_restricted or allowed:
        disallowed = sorted(req - allowed)
        if disallowed:
            return False, f"requires tool(s) outside allowed_tools: {', '.join(disallowed)}"
    return True, ""


def compose_skills(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    *,
    intent: str,
    requirements: Optional[List[str]] = None,
    project_signals: Optional[List[str]] = None,
    max_skills: int = 3,
    token_budget: int = 8000,
    conflict_cosine_threshold: float = 0.88,
    allowed_tools: Optional[Sequence[str]] = None,
    denied_tools: Optional[Sequence[str]] = None,
    allowed_restricted: bool = False,
) -> CompositionResult:
    """Propose a small, conflict-free, dependency-ordered set of skills covering explicit requirements."""
    reqs = [r.strip() for r in (requirements or []) if r and r.strip()]
    if not reqs:
        # Split compound intent on conjunctions/clauses as lightweight requirements
        parts = [p.strip() for p in re.split(r"\b(?:and then|then|plus|and also|;)\b|,", intent) if len(p.strip()) >= 8]
        reqs = parts[:4] if len(parts) > 1 else [intent]

    has_tool_filter = bool(denied_tools or allowed_tools or allowed_restricted)
    all_skills = {s["name"]: s for s in db.list_all_skills(include_embeddings=True)}
    if not all_skills:
        return CompositionResult(
            status="INSUFFICIENT",
            missing_requirements=reqs,
            reason="Vault index is empty.",
        )

    # Gather candidate pool across overall intent + each individual requirement
    pool_names: List[str] = []
    seen_pool: set[str] = set()
    for q in [intent] + reqs:
        try:
            res = find_skills(db, client, cfg, q, k=5, project_signals=project_signals, use_judge=False)
            for c in res.candidates:
                if c["name"] not in seen_pool:
                    seen_pool.add(c["name"])
                    pool_names.append(c["name"])
        except Exception:
            continue

    pool = [all_skills[n] for n in pool_names if n in all_skills]
    if has_tool_filter:
        pool = [
            s for s in pool
            if skill_allowed_by_tools(
                s,
                allowed_tools=allowed_tools or (),
                denied_tools=denied_tools or (),
                allowed_restricted=allowed_restricted,
            )[0]
        ]
    if not pool:
        return CompositionResult(
            status="INSUFFICIENT",
            missing_requirements=reqs,
            reason="No candidate skills matched the requirements.",
        )

    # Greedy set-cover with conflict & context-budget checks
    selected: List[Dict[str, Any]] = []
    covered: set[int] = set()
    total_tokens = 0
    conflicts_skipped: List[str] = []

    while len(selected) < max_skills and len(covered) < len(reqs):
        best_skill: Optional[Dict[str, Any]] = None
        best_new_cov: set[int] = set()

        for cand in pool:
            if any(s["name"] == cand["name"] for s in selected):
                continue

            # Context budget check
            cand_tok = int(cand.get("token_est") or 0)
            if total_tokens + cand_tok > token_budget:
                continue

            # Conflict check against already selected skills
            cvec = cand.get("embedding_vec") or []
            conflicting = False
            for sel in selected:
                svec = sel.get("embedding_vec") or []
                if cvec and svec and cosine_similarity(cvec, svec) >= conflict_cosine_threshold:
                    conflicts_skipped.append(f"{cand['name']} (overlaps {sel['name']})")
                    conflicting = True
                    break
            if conflicting:
                continue

            new_cov = {idx for idx, r in enumerate(reqs) if idx not in covered and _skill_covers_req(cand, r)}
            if len(new_cov) > len(best_new_cov):
                best_new_cov = new_cov
                best_skill = cand

        if best_skill is None or not best_new_cov:
            break
        selected.append(best_skill)
        covered |= best_new_cov
        total_tokens += int(best_skill.get("token_est") or 0)

    if not selected:
        # Check if budget was the blocker
        min_tok = min(int(s.get("token_est") or 0) for s in pool)
        status = "OVER_BUDGET" if min_tok > token_budget else "INSUFFICIENT"
        return CompositionResult(
            status=status,
            missing_requirements=reqs,
            conflicts_skipped=conflicts_skipped,
            reason=f"Could not compose within token_budget={token_budget}." if status == "OVER_BUDGET" else "No skill covered the stated requirements.",
        )

    # Dependency order: workflow -> domain -> tool
    selected.sort(key=lambda s: (_ROLE_ORDER.get(s.get("role", "domain"), 1), s["name"]))

    cov_reqs = [reqs[i] for i in sorted(covered)]
    miss_reqs = [reqs[i] for i in range(len(reqs)) if i not in covered]
    cov_ratio = round(len(cov_reqs) / max(1, len(reqs)), 4)

    status = "COMPOSED" if not miss_reqs else "INSUFFICIENT"
    clean_skills = [
        {
            "name": s["name"],
            "role": s["role"],
            "version": int(s.get("version") or 1),
            "token_est": int(s.get("token_est") or 0),
            "description": s.get("description", ""),
        }
        for s in selected
    ]

    return CompositionResult(
        status=status,
        skills=clean_skills,
        ordered_names=[s["name"] for s in clean_skills],
        coverage_ratio=cov_ratio,
        covered_requirements=cov_reqs,
        missing_requirements=miss_reqs,
        total_token_est=total_tokens,
        conflicts_skipped=conflicts_skipped,
        reason=f"Composed {len(clean_skills)} compatible skill(s) covering {len(cov_reqs)}/{len(reqs)} requirement(s).",
    )
