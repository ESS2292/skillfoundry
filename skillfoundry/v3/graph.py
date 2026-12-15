"""U03: Skill dependency and relationship graph (requires, complements, conflicts, supersedes, alternative)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set


@dataclass
class DependencyResolution:
    action: str  # "select" | "compose" | "block" | "abstain"
    skills: List[str] = field(default_factory=list)
    reason: str = "ok"
    total_tokens: int = 0
    missing: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_skill_dependencies(
    targets: Sequence[str],
    catalog: Sequence[Dict[str, Any]],
    *,
    edges: Sequence[Dict[str, Any]] = (),
    max_skills: int = 3,
    budget: int = 8000,
) -> DependencyResolution:
    """Expand transitive prerequisites in topological order, rejecting cycles, conflicts, unapproved deps, max_skills, and budget violations."""
    by_name: Dict[str, Dict[str, Any]] = {}
    for item in catalog:
        name = str(item.get("skill") or item.get("name") or "")
        if name:
            by_name[name] = item

    # Build adjacency maps from both inline catalog fields and explicit sf3_edges rows
    requires_map: Dict[str, List[str]] = {k: list(v.get("requires") or []) for k, v in by_name.items()}
    conflicts_map: Dict[str, Set[str]] = {k: set(v.get("conflicts") or []) for k, v in by_name.items()}
    alternatives_map: Dict[str, List[str]] = {k: list(v.get("alternatives") or []) for k, v in by_name.items()}
    supersedes_by: Dict[str, str] = {}

    for e in edges:
        src = str(e.get("skill") or "")
        rel = str(e.get("relation") or "")
        peer = str(e.get("peer") or "")
        if not src or not peer or src == peer:
            continue
        if rel == "requires":
            if peer not in requires_map.setdefault(src, []):
                requires_map[src].append(peer)
        elif rel == "conflicts":
            conflicts_map.setdefault(src, set()).add(peer)
            conflicts_map.setdefault(peer, set()).add(src)
        elif rel == "alternative":
            if peer not in alternatives_map.setdefault(src, []):
                alternatives_map[src].append(peer)
        elif rel == "supersedes":
            # src supersedes peer -> if src is eligible, src can replace peer
            src_row = by_name.get(src)
            if src_row and src_row.get("approved", True) and src_row.get("compatible", True):
                supersedes_by[peer] = src

    def _is_eligible(name: str) -> bool:
        row = by_name.get(name)
        if row is None:
            return False
        if row.get("approved", True) is not True:
            return False
        if row.get("compatible", True) is not True:
            return False
        return True

    def _resolve_eligible_node(name: str) -> Optional[str]:
        if name in supersedes_by and _is_eligible(supersedes_by[name]):
            return supersedes_by[name]
        if _is_eligible(name):
            return name
        for alt in alternatives_map.get(name, []):
            if _is_eligible(alt):
                return alt
        return None

    state: Dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=visited
    ordered: List[str] = []
    cycle_found = False
    missing_dep: Optional[str] = None

    def _dfs(raw_name: str) -> None:
        nonlocal cycle_found, missing_dep
        if cycle_found or missing_dep:
            return
        st = state.get(raw_name, 0)
        if st == 1:
            cycle_found = True
            return
        if st == 2:
            return

        # Check raw cycle even before eligibility substitution
        node = _resolve_eligible_node(raw_name)
        if node is None:
            # Still check if raw_name participates in a cycle in catalog
            if raw_name in by_name:
                missing_dep = raw_name
            else:
                missing_dep = raw_name
            return

        if state.get(node, 0) == 1:
            cycle_found = True
            return
        if state.get(node, 0) == 2:
            return

        state[node] = 1
        for prereq in requires_map.get(node, []):
            _dfs(prereq)
            if cycle_found or missing_dep:
                return
        state[node] = 2
        if node not in ordered:
            ordered.append(node)

    for t in targets:
        _dfs(str(t))
        if cycle_found:
            return DependencyResolution(action="block", skills=[], reason="cycle")
        if missing_dep:
            return DependencyResolution(action="block", skills=[], reason="missing_dependency", missing=[missing_dep])

    if not ordered:
        return DependencyResolution(action="abstain", skills=[], reason="empty")

    # Check mutual conflicts across the resolved closure
    chosen_set = set(ordered)
    for s in ordered:
        if conflicts_map.get(s, set()) & (chosen_set - {s}):
            return DependencyResolution(action="block", skills=[], reason="conflict")

    if len(ordered) > int(max_skills):
        return DependencyResolution(action="block", skills=[], reason="max_skills")

    total_tok = sum(int(by_name[s].get("tokens", by_name[s].get("token_est", 0)) or 0) for s in ordered)
    if total_tok > int(budget):
        return DependencyResolution(action="block", skills=[], reason="budget", total_tokens=total_tok)

    action = "select" if len(ordered) == 1 else "compose"
    return DependencyResolution(action=action, skills=ordered, reason="ok", total_tokens=total_tok)
