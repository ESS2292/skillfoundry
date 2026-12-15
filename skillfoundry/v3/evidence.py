"""U07 & U10: Independent multi-arm behavioral benchmarking, Quality Index, family bootstrap, and release promotion gate."""
from __future__ import annotations

from collections import defaultdict
from math import ceil, isfinite
from random import Random
from typing import Any, Dict, List, Optional, Sequence

WEIGHTS = (0.30, 0.20, 0.15, 0.10, 0.10, 0.10, 0.05)
REQUIRED_HARD_CHECKS = frozenset(
    {
        "permissions",
        "license",
        "trust",
        "portability",
        "content",
        "baseline",
        "evidence",
        "scope",
        "recovery",
        "suite",
    }
)


def _unit(x: Any) -> float:
    if type(x) not in (float, int) or not isfinite(x) or not (0.0 <= float(x) <= 1.0):
        raise ValueError("expected fraction in [0, 1]")
    return float(x)


def _natural(x: Any) -> int:
    if type(x) is not int or x < 0:
        raise ValueError("expected nonnegative integer")
    return x


def quality_index(
    success: Optional[float],
    repeatability: Optional[float],
    coverage: Optional[float],
    token_efficiency: Optional[float],
    speed: Optional[float],
    portability: Optional[float],
    maintenance: Optional[float],
) -> Optional[float]:
    """Compute the 7-component 0..100 SkillFoundry 3.0 Quality Index (None if any factor is missing)."""
    values = (success, repeatability, coverage, token_efficiency, speed, portability, maintenance)
    if any(x is None for x in values):
        return None
    return sum(100.0 * w * _unit(x) for w, x in zip(WEIGHTS, values))


def verified_efficiency_per_million(verified: int, tokens: int) -> Optional[float]:
    """Verified task completions per 1,000,000 skill-related tokens."""
    _natural(verified)
    return (1_000_000.0 * verified / tokens) if _natural(tokens) > 0 else None


def relative_gain(baseline: Optional[float], candidate: Optional[float]) -> Optional[float]:
    if baseline is None or baseline == 0 or candidate is None:
        return None
    return candidate / baseline


def family_bootstrap_lower_bound(rows: Sequence[Dict[str, Any]], draw_count: int = 10000) -> float:
    """Family-clustered paired resampling (seed 31001), empirical 2.5th percentile of mean case delta."""
    groups: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        groups[str(r["family"])].append(float(r["after"]) - float(r["before"]))
    if len(groups) < 5 or draw_count < 100:
        raise ValueError("too little information (need >= 5 families and >= 100 draws)")
    stats = [(sum(groups[k]), len(groups[k])) for k in sorted(groups)]
    rng = Random(31001)
    draws: List[float] = []
    for _ in range(draw_count):
        sample = rng.choices(stats, k=len(stats))
        draws.append(sum(x[0] for x in sample) / sum(x[1] for x in sample))
    draws.sort()
    return draws[ceil(draw_count * 0.025) - 1]


def decide_release_gate(rows: Sequence[Dict[str, Any]], *, checks: Dict[str, bool]) -> str:
    """Evaluate paired release trials in one profile. Never promotes automatically."""
    if set(checks) != REQUIRED_HARD_CHECKS or any(type(v) is not bool for v in checks.values()):
        return "incomplete"
    if not all(checks.values()):
        return "fail"
    seen: set[str] = set()
    for r in rows:
        if any(not r.get(k) for k in ("family", "id")) or str(r["id"]) in seen:
            return "incomplete"
        seen.add(str(r["id"]))
        if r.get("provenance") not in ("curated", "observed") or r.get("reviewed") is not True:
            return "incomplete"
        if any(type(r.get(k)) is not bool for k in ("critical", "unauthorized", "won_before", "won_after")):
            return "incomplete"
        if r["unauthorized"] or r["critical"]:
            return "fail"
        for k in ("before", "after"):
            val = r.get(k)
            if type(val) not in (int, float) or not isfinite(val) or not (0.0 <= float(val) <= 100.0):
                return "incomplete"
    if len(rows) < 30 or len({str(r["family"]) for r in rows}) < 5:
        return "unproven"
    if sum(int(r["won_after"]) - int(r["won_before"]) for r in rows) < 0:
        return "fail"
    return "pass" if family_bootstrap_lower_bound(rows) > 0.0 else "unproven"


def compare_benchmark_arms(
    *,
    case_id: str,
    author: str,
    reviewer: str,
    blinded: bool,
    arms: Dict[str, Any],
) -> Dict[str, Any]:
    """U07: Compare candidate against no_skill, incumbent, previous, and competitor arms with independent blinded grading."""
    clean_author = (author or "").strip()
    clean_reviewer = (reviewer or "").strip()
    if (
        not clean_author
        or not clean_reviewer
        or clean_author == clean_reviewer
        or blinded is not True
        or not isinstance(arms, dict)
        or "candidate" not in arms
    ):
        return {
            "case": case_id,
            "status": "incomplete",
            "best_arm": None,
            "gain_vs_incumbent": None,
            "gain_vs_no_skill": None,
        }

    validated: Dict[str, float] = {}
    for arm_name, raw_score in arms.items():
        if type(raw_score) not in (int, float) or not isfinite(raw_score) or not (0.0 <= float(raw_score) <= 1.0):
            return {
                "case": case_id,
                "status": "incomplete",
                "best_arm": None,
                "gain_vs_incumbent": None,
                "gain_vs_no_skill": None,
            }
        validated[str(arm_name)] = float(raw_score)

    # Tie-break order favors incumbent/previous over candidate unless candidate strictly wins
    tie_priority = {"incumbent": 4, "previous": 3, "competitor": 2, "no_skill": 1, "candidate": 0}
    best_arm = max(validated.keys(), key=lambda k: (validated[k], tie_priority.get(k, 0)))
    cand_val = validated["candidate"]
    gain_inc = round(cand_val - validated["incumbent"], 6) if "incumbent" in validated else None
    gain_noskill = round(cand_val - validated["no_skill"], 6) if "no_skill" in validated else None

    return {
        "case": case_id,
        "status": "complete",
        "best_arm": best_arm,
        "gain_vs_incumbent": gain_inc,
        "gain_vs_no_skill": gain_noskill,
        "scores": validated,
    }


def evaluate_promotion_eligibility(
    *,
    skill: str,
    run_id: str,
    package_sha: str,
    baseline_sha: str,
    policy_sha: str,
    scope: str,
    profile: str,
    now_ms: int,
    reviewer: str,
    approval: Optional[Dict[str, Any]],
    paired: Dict[str, int],
    gain_low_95: Optional[float],
    incumbent_score: Optional[float],
    candidate_score: Optional[float],
    successes_before: int,
    successes_after: int,
    critical: int,
    unauthorized: int,
    hard_checks: Dict[str, bool],
) -> Dict[str, Any]:
    """U10: Evaluate challenger vs incumbent release gate + explicit matching unexpired approval. Never promotes."""
    observed = max(0, int(paired.get("observed", 0)))
    curated = max(0, int(paired.get("curated", 0)))
    # Synthetic trials are strictly excluded from release eligibility!
    eligible_pairs = observed + curated

    reasons: List[str] = []
    if set(hard_checks) != REQUIRED_HARD_CHECKS or not all(type(v) is bool and v for v in hard_checks.values()):
        reasons.append("hard_checks_failed")
    if eligible_pairs < 30:
        reasons.append("insufficient_pairs")
    if gain_low_95 is None or type(gain_low_95) not in (int, float) or not isfinite(gain_low_95) or float(gain_low_95) <= 0.0:
        reasons.append("non_positive_lower_bound")
    if (
        incumbent_score is None
        or candidate_score is None
        or type(incumbent_score) not in (int, float)
        or type(candidate_score) not in (int, float)
        or float(candidate_score) <= float(incumbent_score)
    ):
        reasons.append("no_score_improvement")
    if int(successes_after) < int(successes_before):
        reasons.append("success_regression")
    if int(critical) > 0:
        reasons.append("critical_regression")
    if int(unauthorized) > 0:
        reasons.append("unauthorized_activation")

    # Verify explicit, matching, unexpired, unrevoked human approval record
    if not isinstance(approval, dict):
        reasons.append("missing_approval")
    else:
        if approval.get("explicit") is not True:
            reasons.append("non_explicit_approval")
        if approval.get("revoked") is True:
            reasons.append("revoked_approval")
        exp = approval.get("expires_ms")
        if type(exp) is not int or exp <= int(now_ms):
            reasons.append("expired_approval")
        if (
            approval.get("run_id") != run_id
            or approval.get("package_sha") != package_sha
            or approval.get("baseline_sha") != baseline_sha
            or approval.get("policy_sha") != policy_sha
            or approval.get("scope") != scope
        ):
            reasons.append("mismatched_approval_binding")
        if (reviewer or "").strip().lower() in ("", "optimizer", "self", "auto", "skillfoundry"):
            reasons.append("invalid_reviewer")

    return {
        "skill": skill,
        "profile": profile,
        "eligible": len(reasons) == 0,
        "eligible_pairs": eligible_pairs,
        "reasons": reasons,
        "promoted": False,
    }
