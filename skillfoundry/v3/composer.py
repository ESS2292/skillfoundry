"""U04: Bounded multi-skill sequence composition with input/output handoff verification and budget checks."""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from skillfoundry.v3.graph import resolve_skill_dependencies


def compose_skill_sequence(
    catalog: Sequence[Dict[str, Any]],
    *,
    mandatory: Sequence[str],
    initial_input: Optional[str] = None,
    budget: int = 8000,
    max_skills: int = 3,
    max_search_states: int = 512,
    edges: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """Search up to max_search_states ordered plans (<= max_skills) verifying coverage, dependencies, handoffs, and budget."""
    mand = [str(m).strip() for m in mandatory if str(m).strip()]
    mand_low = [m.lower() for m in mand]

    eligible: List[Dict[str, Any]] = []
    for item in catalog:
        if item.get("approved", True) is not True:
            continue
        if item.get("compatible", True) is not True:
            continue
        eligible.append(item)

    if not eligible:
        return {"action": "abstain", "skills": [], "missing": list(mand), "cost": 0, "reason": "no_eligible_skills"}

    by_name = {str(x.get("skill") or x.get("name")): x for x in eligible}

    # Check which mandatory capabilities exist anywhere in the eligible catalog
    cap_union: Set[str] = set()
    for item in eligible:
        for p in item.get("provides") or item.get("capabilities") or []:
            cap_union.add(str(p).strip().lower())

    missing_caps = [m for m, ml in zip(mand, mand_low) if ml not in cap_union]
    if missing_caps:
        return {
            "action": "abstain",
            "skills": [],
            "missing": missing_caps,
            "cost": 0,
            "reason": "missing_capability",
        }

    init_artifacts: Set[str] = (
        {initial_input.strip().lower()} if (initial_input and initial_input.strip()) else set()
    )

    def _subtask_alignment_penalty(seq_names: Sequence[str]) -> Tuple[int, ...]:
        """Prefer sequences that cover mandatory subtasks in their decomposed order."""
        positions: List[int] = []
        for ml in mand_low:
            pos = len(seq_names)
            for idx, sname in enumerate(seq_names):
                it = by_name.get(sname) or {}
                prov = {str(p).strip().lower() for p in (it.get("provides") or it.get("capabilities") or [])}
                if ml in prov:
                    pos = idx
                    break
            positions.append(pos)
        inversions = sum(
            1
            for i in range(len(positions))
            for j in range(i + 1, len(positions))
            if positions[i] > positions[j]
        )
        return (inversions, *positions)

    # BFS / best-first search over partial sequences: (ordered_skills, available_artifacts, covered_mand_set, total_cost)
    # Also track whether a handoff-valid sequence existed that only failed on token budget (to distinguish 'budget' vs 'handoff')
    best_valid: Optional[Tuple[List[str], int, float]] = None
    best_over_budget: Optional[Tuple[List[str], int]] = None
    any_handoff_rejected = False
    states_explored = 0

    queue: deque[Tuple[List[str], Set[str], Set[str], int, float]] = deque()
    queue.append(([], set(init_artifacts), set(), 0, 0.0))

    while queue and states_explored < max_search_states:
        seq, avail, cov, cost, score_sum = queue.popleft()
        states_explored += 1

        if len(cov) == len(mand_low) and seq:
            # Verify dependency graph & conflicts on the candidate sequence (without budget check first to classify budget vs dep)
            dep_unbounded = resolve_skill_dependencies(
                seq,
                eligible,
                edges=edges,
                max_skills=max_skills,
                budget=10**9,
            )
            if dep_unbounded.action in ("select", "compose"):
                full_cost = dep_unbounded.total_tokens
                # Preserve exact handoff sequence when no extra prereqs were prepended; otherwise verify handoff on expanded sequence
                final_seq = seq if set(dep_unbounded.skills) == set(seq) else dep_unbounded.skills
                if full_cost <= budget:
                    cand_tuple = (final_seq, full_cost, score_sum)
                    if best_valid is None or (
                        len(final_seq),
                        -round(score_sum, 9),
                        full_cost,
                        _subtask_alignment_penalty(final_seq),
                        final_seq,
                    ) < (
                        len(best_valid[0]),
                        -round(best_valid[2], 9),
                        best_valid[1],
                        _subtask_alignment_penalty(best_valid[0]),
                        best_valid[0],
                    ):
                        best_valid = cand_tuple
                else:
                    if best_over_budget is None or full_cost < best_over_budget[1]:
                        best_over_budget = (final_seq, full_cost)
            continue

        if len(seq) >= max_skills:
            continue

        for sname, item in by_name.items():
            if sname in seq:
                continue
            provides_low = {
                str(p).strip().lower()
                for p in (item.get("provides") or item.get("capabilities") or [])
                if str(p).strip()
            }
            newly_covered = {ml for ml in mand_low if ml in provides_low and ml not in cov}
            out_val = str(item.get("output") or "").strip().lower()
            explicit_outputs = (
                {out_val}
                if out_val
                else {str(o).strip().lower() for o in (item.get("outputs") or []) if str(o).strip()}
            )
            outputs_set = explicit_outputs if explicit_outputs else set(provides_low)

            # Only add skills that either cover an open mandatory requirement OR produce an intermediate artifact needed by another skill
            if not newly_covered and not explicit_outputs:
                continue

            req_in = str(item.get("input") or "").strip().lower()
            req_inputs = (
                {req_in}
                if req_in
                else {str(i).strip().lower() for i in (item.get("inputs") or []) if str(i).strip()}
            )
            if req_inputs and not (req_inputs <= avail):
                any_handoff_rejected = True
                continue

            tok = int(item.get("tokens", item.get("token_est", 0)) or 0)
            item_score = float(item.get("score", 1.0))
            queue.append(
                (
                    seq + [sname],
                    avail | outputs_set,
                    cov | newly_covered,
                    cost + tok,
                    score_sum + item_score,
                )
            )

    if best_valid is not None:
        seq, total_cost, _ = best_valid
        action = "select" if len(seq) == 1 else "compose"
        return {
            "action": action,
            "skills": seq,
            "missing": [],
            "cost": total_cost,
            "reason": "ok",
            "states_explored": states_explored,
        }

    if best_over_budget is not None:
        return {
            "action": "block",
            "skills": [],
            "missing": [],
            "cost": best_over_budget[1],
            "reason": "budget",
            "states_explored": states_explored,
        }

    if any_handoff_rejected:
        return {
            "action": "block",
            "skills": [],
            "missing": [],
            "cost": 0,
            "reason": "handoff",
            "states_explored": states_explored,
        }

    return {
        "action": "abstain",
        "skills": [],
        "missing": list(mand),
        "cost": 0,
        "reason": "uncomposable",
        "states_explored": states_explored,
    }
