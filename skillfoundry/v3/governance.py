"""Phase G Governance: U18 Operating Evidence Dashboard & U19 Controlled Recursive Self-Improvement."""
from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, List, Optional, Sequence

from skillfoundry.v3.evidence import verified_efficiency_per_million
from skillfoundry.v3.store import V3Store

# Hard immutability boundary: the optimizer may NEVER alter these targets regardless of allowlists or flags
IMMUTABLE_GOVERNANCE_TARGETS = frozenset(
    {
        "promotion_authority",
        "approval_authority",
        "security_policy",
        "trust_policy",
        "benchmark_answers",
        "benchmark_cases",
        "benchmark_labels",
        "evaluation_requirements",
        "release_gate",
        "rollback_protection",
        "rollback_rules",
        "permission_grants",
        "auto_promote",
    }
)

TUNABLE_OPTIMIZER_TARGETS = frozenset(
    {
        "retrieval_logic",
        "ranking_weights",
        "skill_selection",
        "trigger_description",
        "skill_descriptions",
        "composition_strategy",
        "context_efficiency",
        "failure_diagnosis",
        "skill_creation",
        "learning_strategy",
        "skill_md_instructions",
    }
)


def build_evidence_dashboard_v3(
    *,
    workspace: str,
    catalog: Sequence[str],
    suggestions: Sequence[str],
    events: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """U18: Workspace-scoped operating evidence dashboard separating live observed vs curated test vs synthetic events."""
    active_set = {str(s) for s in catalog if str(s).strip()}
    active_suggested_set = {str(s) for s in suggestions if str(s) in active_set}
    active_suggested = len(active_suggested_set)
    never_surfaced = len(active_set - active_suggested_set)

    live_attempts = 0
    live_verified_wins = 0
    live_tokens = 0
    live_evidence_refs: List[str] = []

    synthetic_attempts = 0
    curated_attempts = 0

    for ev in events:
        if str(ev.get("workspace") or "") != workspace:
            continue
        prov = str(ev.get("provenance") or "observed").lower()
        if prov == "synthetic":
            synthetic_attempts += 1
            continue
        if prov == "curated":
            curated_attempts += 1
            continue

        # Live observed production episode
        live_attempts += 1
        live_tokens += max(0, int(ev.get("tokens") or 0))
        if ev.get("verified") is True and str(ev.get("disposition")) == "worked":
            live_verified_wins += 1
            ev_id = str(ev.get("id") or "")
            if ev_id and ev_id not in live_evidence_refs:
                live_evidence_refs.append(ev_id)

    eff = verified_efficiency_per_million(live_verified_wins, live_tokens)
    return {
        "workspace": workspace,
        "catalog_active": len(active_set),
        "active_suggested": active_suggested,
        "never_surfaced": never_surfaced,
        "live": {
            "attempts": live_attempts,
            "verified_wins": live_verified_wins,
            "tokens": live_tokens,
            "verified_per_million_tokens": eff,
        },
        "separated": {
            "synthetic_attempts": synthetic_attempts,
            "curated_attempts": curated_attempts,
        },
        "evidence": live_evidence_refs,
    }


def propose_self_improvement_v3(
    store: Optional[V3Store],
    *,
    actor: str,
    target: str,
    change: str,
    mode: str = "shadow",
    allowlist: Sequence[str] = (),
    external_review_required: bool = True,
    workspace: str = "default",
) -> Dict[str, Any]:
    """U19: Shadow-mode recursive self-improvement with immutable security/approval/benchmark boundaries."""
    clean_target = (target or "").strip().lower()
    allowed_set = {str(x).strip().lower() for x in allowlist if str(x).strip()}
    clean_mode = (mode or "").strip().lower()

    if (
        clean_target in IMMUTABLE_GOVERNANCE_TARGETS
        or clean_target not in TUNABLE_OPTIMIZER_TARGETS
        or clean_target not in allowed_set
        or clean_mode != "shadow"
        or external_review_required is not True
    ):
        if store is not None:
            eid = f"evt-deny-{hashlib.sha256(f'{actor}|{clean_target}|{time.time_ns()}'.encode('utf-8')).hexdigest()[:16]}"
            store.append_event(
                event_id=eid,
                scope=workspace,
                subject=clean_target or "unknown",
                event_type="self_improve_denied",
                payload={"actor": actor, "target": clean_target, "mode": clean_mode},
            )
        return {
            "action": "block",
            "status": "denied",
            "requires_review": True,
            "target": clean_target,
        }

    proposal_id = f"shadow-{hashlib.sha256(f'{actor}|{clean_target}|{change}'.encode('utf-8')).hexdigest()[:16]}"
    if store is not None:
        store.append_event(
            event_id=proposal_id,
            scope=workspace,
            subject=clean_target,
            event_type="self_improve_shadow_proposal",
            payload={
                "proposal_id": proposal_id,
                "actor": actor,
                "target": clean_target,
                "change": change[:500],
                "mode": "shadow",
                "requires_review": True,
            },
        )
    return {
        "action": "propose",
        "status": "shadow_only",
        "requires_review": True,
        "proposal_id": proposal_id,
        "target": clean_target,
    }
