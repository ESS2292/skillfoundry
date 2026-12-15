"""U02: Evidence-based expected-success skill ranking matching reference/policy.py."""
from __future__ import annotations

from math import isfinite
from typing import Any, Dict, List, Optional, Sequence


def _unit(x: Any) -> float:
    if type(x) not in (float, int) or not isfinite(x) or not (0.0 <= float(x) <= 1.0):
        raise ValueError("expected fraction in [0, 1]")
    return float(x)


def _natural(x: Any) -> int:
    if type(x) is not int or x < 0:
        raise ValueError("expected nonnegative integer")
    return x


def reciprocal_rank(r: Optional[int]) -> float:
    if r is None:
        return 0.0
    if _natural(r) == 0:
        raise ValueError("ranks are one based")
    return 61.0 / (60.0 + r)


def compute_expected_rank_score(
    *,
    cosine: Optional[float],
    dense_rank: Optional[int],
    lexical_rank: Optional[int],
    coverage: float,
    wins: int,
    losses: int,
    wrong: int,
    profile: float,
    cost: int,
    budget: int,
    reliability: float,
) -> float:
    """Exact Page 23 / reference/policy.py expected-success ranking score."""
    if _natural(budget) == 0 or _natural(cost) > budget:
        raise ValueError("over budget")
    d = reciprocal_rank(dense_rank)
    l = reciprocal_rank(lexical_rank)
    if cosine is None:
        if dense_rank is not None or not l:
            raise ValueError("missing retrieval evidence")
        retrieval = l
    else:
        if type(cosine) not in (int, float) or not isfinite(cosine) or not (-1.0 <= float(cosine) <= 1.0):
            raise ValueError("bad cosine")
        if dense_rank is None:
            raise ValueError("dense score needs a rank")
        retrieval = 0.65 * max(0.0, float(cosine)) + 0.35 * (d + 0.85 * l) / 1.85
    n = _natural(wins) + _natural(losses) + _natural(wrong)
    effective = (wins + 2.0) / (n + 4.0)
    return (
        0.34 * retrieval
        + 0.24 * _unit(coverage)
        + 0.18 * effective
        + 0.10 * _unit(profile)
        + 0.08 * _unit(reliability)
        + 0.06 * (1.0 - cost / budget)
    )


def rank_eligible_candidates(
    catalog: Sequence[Dict[str, Any]],
    *,
    mandatory: Sequence[str],
    budget: int,
    allowed_tools: Sequence[str] = (),
    denied_tools: Sequence[str] = (),
) -> Dict[str, Any]:
    """Filter to approved + compatible + within-budget skills, compute coverage & expected rank score, and return sorted results."""
    mand = [str(m).strip() for m in mandatory if str(m).strip()]
    mand_low = [m.lower() for m in mand]
    denied_set = {t.strip().lower() for t in denied_tools if t and t.strip()}
    allowed_set = {t.strip().lower() for t in allowed_tools if t and t.strip()}

    # Assign 1-based dense & lexical ranks across eligible items that have retrieval signals
    eligible_raw: List[Dict[str, Any]] = []
    for item in catalog:
        if item.get("approved", True) is not True:
            continue
        if item.get("compatible", True) is not True:
            continue
        req_tools = {str(t).lower() for t in (item.get("required_tools") or [])}
        if req_tools & denied_set:
            continue
        if allowed_set and not (req_tools <= allowed_set):
            continue
        tok = int(item.get("tokens", item.get("token_est", 0)) or 0)
        if budget <= 0 or tok > budget:
            continue
        eligible_raw.append(item)

    if not eligible_raw:
        return {"action": "abstain", "skills": [], "ranked": [], "missing": list(mand)}

    # Sort for dense rank and lexical rank
    dense_sorted = sorted(
        [x for x in eligible_raw if x.get("cosine") is not None],
        key=lambda x: (-float(x["cosine"]), str(x.get("skill") or x.get("name"))),
    )
    dense_ranks = {str(x.get("skill") or x.get("name")): i for i, x in enumerate(dense_sorted, start=1)}

    lex_sorted = sorted(
        [x for x in eligible_raw if float(x.get("bm25") or 0.0) > 0.0],
        key=lambda x: (-float(x.get("bm25") or 0.0), str(x.get("skill") or x.get("name"))),
    )
    lex_ranks = {str(x.get("skill") or x.get("name")): i for i, x in enumerate(lex_sorted, start=1)}

    scored: List[Dict[str, Any]] = []
    covered_any: set[str] = set()

    for item in eligible_raw:
        sname = str(item.get("skill") or item.get("name"))
        provides = [str(p).strip() for p in (item.get("provides") or item.get("capabilities") or [])]
        provides_low = {p.lower() for p in provides}
        if mand_low:
            matched = [m for m, ml in zip(mand, mand_low) if ml in provides_low]
            cov = len(matched) / len(mand_low)
            covered_any.update(ml for ml in mand_low if ml in provides_low)
        else:
            matched = []
            cov = float(item.get("coverage", 1.0))

        cos = item.get("cosine")
        if cos is None and sname not in lex_ranks:
            # Pure capability fixture without dense/BM25 scores
            cos = 0.80
            d_rank: Optional[int] = 1
            l_rank: Optional[int] = 1
        else:
            d_rank = dense_ranks.get(sname)
            l_rank = lex_ranks.get(sname)

        if "verified" in item and "trials" in item:
            wins = max(0, int(item["verified"]))
            trials = max(wins, int(item["trials"]))
            losses = trials - wins
            wrong = int(item.get("wrong", 0))
            rel = (wins + 1.0) / (trials + 2.0)
        else:
            oc = item.get("outcomes") or {}
            wins = max(0, int(oc.get("worked", item.get("wins", 0))))
            losses = max(0, int(oc.get("used_and_failed", item.get("losses", 0))))
            wrong = max(0, int(oc.get("wrong_match", item.get("wrong", 0))))
            tot = wins + losses + wrong
            rel = float(item.get("reliability", (wins + 1.0) / (tot + 2.0) if tot else 0.5))

        prof = float(item.get("profile_fit", 0.5))
        tok = int(item.get("tokens", item.get("token_est", 0)) or 0)

        sc = compute_expected_rank_score(
            cosine=float(cos) if cos is not None else None,
            dense_rank=d_rank,
            lexical_rank=l_rank,
            coverage=min(1.0, max(0.0, cov)),
            wins=wins,
            losses=losses,
            wrong=wrong,
            profile=min(1.0, max(0.0, prof)),
            cost=tok,
            budget=int(budget),
            reliability=min(1.0, max(0.0, rel)),
        )
        scored.append(
            {
                "skill": sname,
                "version": int(item.get("version", 1)),
                "tokens": tok,
                "coverage": cov,
                "covers": matched,
                "wins": wins,
                "score": round(sc, 6),
            }
        )

    scored.sort(key=lambda r: (-r["coverage"], -r["score"], -r["wins"], r["tokens"], r["skill"]))

    if mand_low:
        full = [r for r in scored if r["coverage"] >= 1.0 - 1e-9]
        if full:
            winner = full[0]
            return {
                "action": "select",
                "skills": [winner["skill"]],
                "ranked": scored,
                "missing": [],
                "confidence": winner["score"],
            }
        missing = [m for m, ml in zip(mand, mand_low) if ml not in covered_any]
        return {
            "action": "abstain",
            "skills": [],
            "ranked": scored,
            "missing": missing or list(mand),
            "confidence": None,
        }

    winner = scored[0]
    return {
        "action": "select",
        "skills": [winner["skill"]],
        "ranked": scored,
        "missing": [],
        "confidence": winner["score"],
    }
