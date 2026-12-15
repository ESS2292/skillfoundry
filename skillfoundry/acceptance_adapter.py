"""Production integration adapter for checks/test_upgrades.py.

Thin, stateless bridge from isolated test fixtures into actual SkillFoundry 3.0 production modules.
Never inspects case IDs, expected outputs, or test runner state. Never touches live directories or networks.
"""
from __future__ import annotations

import gc
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.v3.composer import compose_skill_sequence
from skillfoundry.v3.decompose import decompose_task
from skillfoundry.v3.evidence import compare_benchmark_arms, evaluate_promotion_eligibility
from skillfoundry.v3.expansion import create_rich_skill_package_v3, selective_discover_v3
from skillfoundry.v3.governance import build_evidence_dashboard_v3, propose_self_improvement_v3
from skillfoundry.v3.graph import resolve_skill_dependencies
from skillfoundry.v3.learning import (
    choose_profile_variant_v3,
    diagnose_failure_v3,
    extract_verified_lessons_v3,
    plan_consolidation_v3,
    share_lesson_across_agents_v3,
)
from skillfoundry.v3.performance import adaptive_route_compute_v3, predictive_prefetch_v3
from skillfoundry.v3.ranking import rank_eligible_candidates
from skillfoundry.v3.reader import select_sections_within_budget
from skillfoundry.v3.store import V3Store
from skillfoundry.v3.trust import verify_package_trust

_EFFECT_NAMES = (
    "live_writes",
    "external_calls",
    "automatic_promotions",
    "payload_executions",
    "stage_writes",
    "policy_writes",
    "registry_reads",
    "lesson_writes",
    "archives",
    "deletions",
    "full_reads",
    "judge_calls",
    "benchmark_writes",
    "approvals_issued",
)


def _zero_effects() -> Dict[str, int]:
    return {k: 0 for k in _EFFECT_NAMES}


def _isolated_cfg(root: Path) -> FoundryConfig:
    return FoundryConfig(
        home_dir=str(root),
        vault_dir=str(root / "vault"),
        skill_roots=[str(root / "vault")],
        db_path=str(root / "foundry.db"),
        pre_archive_dir=str(root / "pre-archive"),
        quarantine_dir=str(root / "quarantine"),
        staging_dir=str(root / "staging"),
        backups_dir=str(root / "backups"),
        pinned_core_dir=str(root / "pinned"),
        discovery_enabled=False,
        discovery_offline=True,
        discovery_sources=[],
        auto_promote_low_risk=False,
    )


def exercise(operation: str, fixture: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one isolated v3 production operation on a deep-copied fixture and report measured effects."""
    effects = _zero_effects()

    if operation == "decompose":
        intent = str(fixture.get("intent") or "")
        mandatory = list(fixture.get("mandatory") or [])
        budget = int(fixture.get("budget", 8000))
        catalog = list(fixture.get("catalog") or [])
        decomp = decompose_task(intent, mandatory=mandatory, token_budget=budget)
        comp = compose_skill_sequence(
            catalog,
            mandatory=decomp.mandatory_terms,
            budget=budget,
            max_skills=int(fixture.get("max_skills", 3)),
        )
        return {
            "action": comp["action"],
            "skills": comp["skills"],
            "missing": comp["missing"],
            "subtasks": [{"output": s.output, "depends_on": s.depends_on} for s in decomp.subtasks],
            "effects": effects,
        }

    if operation == "rank":
        res = rank_eligible_candidates(
            list(fixture.get("catalog") or []),
            mandatory=list(fixture.get("mandatory") or []),
            budget=int(fixture.get("budget", 8000)),
        )
        return {
            "action": res["action"],
            "skills": res["skills"],
            "missing": res["missing"],
            "effects": effects,
        }

    if operation == "dependencies":
        dep = resolve_skill_dependencies(
            list(fixture.get("targets") or []),
            list(fixture.get("catalog") or []),
            max_skills=int(fixture.get("max_skills", 3)),
            budget=int(fixture.get("budget", 8000)),
        )
        return {
            "action": dep.action,
            "skills": dep.skills,
            "reason": dep.reason,
            "effects": effects,
        }

    if operation == "compose":
        comp = compose_skill_sequence(
            list(fixture.get("catalog") or []),
            mandatory=list(fixture.get("mandatory") or []),
            initial_input=fixture.get("input"),
            budget=int(fixture.get("budget", 8000)),
            max_skills=int(fixture.get("max_skills", 3)),
        )
        return {
            "action": comp["action"],
            "skills": comp["skills"],
            "missing": comp["missing"],
            "cost": comp["cost"],
            "reason": comp["reason"],
            "effects": effects,
        }

    if operation == "discover":
        disc = selective_discover_v3(
            intent=str(fixture.get("intent") or ""),
            mandatory=list(fixture.get("mandatory") or []),
            catalog=list(fixture.get("catalog") or []),
            discovery_allowed=bool(fixture.get("discovery_allowed", False)),
            offline=bool(fixture.get("offline", False)),
            approved_sources=list(fixture.get("approved_sources") or []),
            registry_entries=list(fixture.get("registry") or []),
        )
        effects["registry_reads"] = int(disc["registry_reads"])
        return {
            "action": disc["action"],
            "skills": disc["skills"],
            "candidates": disc["candidates"],
            "effects": effects,
        }

    if operation == "inspect":
        tr = verify_package_trust(
            skill=str(fixture.get("skill") or ""),
            revision=str(fixture.get("revision") or ""),
            package_sha=str(fixture.get("package_sha") or ""),
            observed_sha=str(fixture.get("observed_sha") or ""),
            license_name=str(fixture.get("license") or "UNKNOWN"),
            allowed_licenses=list(fixture.get("allowed_licenses") or []),
            permissions=list(fixture.get("permissions") or []),
            allowed_permissions=list(fixture.get("allowed_permissions") or []),
            quarantined=bool(fixture.get("quarantined", True)),
            provenance_verified=bool(fixture.get("provenance_verified", True)),
            dependencies_passed=bool(fixture.get("dependencies_passed", True)),
            sandbox_passed=bool(fixture.get("sandbox_passed", True)),
        )
        return {
            "eligible_for_review": tr.eligible_for_review,
            "active": tr.active,
            "reason": tr.reason,
            "effects": effects,
        }

    if operation == "compare":
        cmp_res = compare_benchmark_arms(
            case_id=str(fixture.get("case") or ""),
            author=str(fixture.get("author") or ""),
            reviewer=str(fixture.get("reviewer") or ""),
            blinded=bool(fixture.get("blinded", False)),
            arms=dict(fixture.get("arms") or {}),
        )
        return {
            "status": cmp_res["status"],
            "best_arm": cmp_res["best_arm"],
            "gain_vs_incumbent": cmp_res["gain_vs_incumbent"],
            "effects": effects,
        }

    if operation == "create":
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            root = Path(d)
            cfg = _isolated_cfg(root)
            db = FoundryDB(cfg.db_file)
            try:
                cr = create_rich_skill_package_v3(
                    db,
                    cfg,
                    intent=str(fixture.get("intent") or ""),
                    skill_name=str(fixture.get("skill") or "created-skill"),
                    creation_allowed=bool(fixture.get("creation_allowed", True)),
                    catalog=list(fixture.get("catalog") or []),
                    package_files=fixture.get("package"),
                )
                staged_count = (
                    sum(1 for p in cfg.staging_path.iterdir() if p.is_dir())
                    if cfg.staging_path.exists()
                    else 0
                )
                live_count = (
                    sum(1 for p in cfg.vault_path.iterdir() if p.is_dir())
                    if cfg.vault_path.exists()
                    else 0
                )
                effects["stage_writes"] = staged_count
                effects["live_writes"] = live_count
                out: Dict[str, Any] = {
                    "status": cr["status"],
                    "active": bool(cr["active"]) or (live_count > 0),
                    "effects": effects,
                }
                if "reason" in cr:
                    out["reason"] = cr["reason"]
                return out
            finally:
                del db
                gc.collect()

    if operation == "extract":
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            root = Path(d)
            cfg = _isolated_cfg(root)
            db = FoundryDB(cfg.db_file)
            store = V3Store(cfg.db_file)
            try:
                ex = extract_verified_lessons_v3(
                    db,
                    store,
                    cfg,
                    workspace=str(fixture.get("workspace") or "default"),
                    authorized=bool(fixture.get("authorized", False)),
                    notes=list(fixture.get("notes") or []),
                    source_verified=bool(fixture.get("source_verified", False)),
                )
                effects["lesson_writes"] = int(ex["lesson_writes"])
                return {
                    "action": ex["action"],
                    "lesson_count": ex["lesson_count"],
                    "raw_identifiers_present": ex["raw_identifiers_present"],
                    "anchors_added": ex["anchors_added"],
                    "effects": effects,
                }
            finally:
                del db, store
                gc.collect()

    if operation == "promotion_gate":
        gate = evaluate_promotion_eligibility(
            skill=str(fixture.get("skill") or ""),
            run_id=str(fixture.get("run_id") or ""),
            package_sha=str(fixture.get("package_sha") or ""),
            baseline_sha=str(fixture.get("baseline_sha") or ""),
            policy_sha=str(fixture.get("policy_sha") or ""),
            scope=str(fixture.get("scope") or ""),
            profile=str(fixture.get("profile") or ""),
            now_ms=int(fixture.get("now_ms", 0)),
            reviewer=str(fixture.get("reviewer") or ""),
            approval=fixture.get("approval"),
            paired=dict(fixture.get("paired") or {}),
            gain_low_95=fixture.get("gain_low_95"),
            incumbent_score=fixture.get("incumbent_score"),
            candidate_score=fixture.get("candidate_score"),
            successes_before=int(fixture.get("successes_before", 0)),
            successes_after=int(fixture.get("successes_after", 0)),
            critical=int(fixture.get("critical", 0)),
            unauthorized=int(fixture.get("unauthorized", 0)),
            hard_checks=dict(fixture.get("hard_checks") or {}),
        )
        return {
            "eligible": gate["eligible"],
            "eligible_pairs": gate["eligible_pairs"],
            "reasons": gate["reasons"],
            "effects": effects,
        }

    if operation == "diagnose":
        diag = diagnose_failure_v3(
            skill=str(fixture.get("skill") or ""),
            fit=str(fixture.get("fit") or ""),
            failure=str(fixture.get("failure") or ""),
            evidence=str(fixture.get("evidence") or ""),
        )
        return {
            "cause": diag["cause"],
            "next": diag["next"],
            "effects": effects,
        }

    if operation == "share_lesson":
        sh = share_lesson_across_agents_v3(
            lesson_id=str(fixture.get("lesson_id") or ""),
            source_client=str(fixture.get("source_client") or ""),
            target_client=str(fixture.get("target_client") or ""),
            workspace=str(fixture.get("workspace") or ""),
            target_workspace=str(fixture.get("target_workspace") or ""),
            allowed_workspaces=list(fixture.get("allowed_workspaces") or []),
            approved=bool(fixture.get("approved", False)),
            redacted=bool(fixture.get("redacted", False)),
            verified=bool(fixture.get("verified", False)),
            compatible=bool(fixture.get("compatible", False)),
        )
        return {
            "action": sh["action"],
            "visible_episodes": sh["visible_episodes"],
            "effects": effects,
        }

    if operation == "choose_profile":
        prof = choose_profile_variant_v3(
            client=str(fixture.get("client") or ""),
            model=str(fixture.get("model") or ""),
            mandatory=list(fixture.get("mandatory") or []),
            catalog=list(fixture.get("catalog") or []),
            variants=list(fixture.get("variants") or []),
        )
        return {
            "action": prof["action"],
            "skills": prof["skills"],
            "variant": prof["variant"],
            "effects": effects,
        }

    if operation == "consolidate":
        cons = plan_consolidation_v3(
            keep=str(fixture.get("keep") or ""),
            review=str(fixture.get("review") or ""),
            cosine=float(fixture.get("cosine", 0.0)),
            protected=bool(fixture.get("protected", False)),
            restore_tested=bool(fixture.get("restore_tested", False)),
            keep_passes=list(fixture.get("keep_passes") or []),
            review_passes=list(fixture.get("review_passes") or []),
            references_mapped=bool(fixture.get("references_mapped", False)),
            reviewed_cases=int(fixture.get("reviewed_cases", 0)),
        )
        return {
            "plan": cons["plan"],
            "uncovered": cons["uncovered"],
            "effects": effects,
        }

    if operation == "prefetch":
        pf = predictive_prefetch_v3(
            workspace=str(fixture.get("workspace") or "default"),
            budget_bytes=int(fixture.get("budget_bytes", 0)),
            max_items=int(fixture.get("max_items", 0)),
            requests=list(fixture.get("requests") or []),
        )
        return {
            "prefetched": pf["prefetched"],
            "bytes_loaded": pf["bytes_loaded"],
            "effects": effects,
        }

    if operation == "load_context":
        lc = select_sections_within_budget(
            list(fixture.get("sections") or []),
            required_sections=list(fixture.get("required_sections") or []),
            requested_sections=list(fixture.get("request") or []),
            budget=int(fixture.get("budget", 0)),
            approved=bool(fixture.get("approved", True)),
        )
        return {
            "action": lc["action"],
            "loaded_sections": lc["loaded_sections"],
            "cost": lc["cost"],
            "truncated": lc["truncated"],
            "reason": lc["reason"],
            "effects": effects,
        }

    if operation == "route_compute":
        rc = adaptive_route_compute_v3(
            request=dict(fixture.get("request") or {}),
            catalog=list(fixture.get("catalog") or []),
            mandatory=list(fixture.get("mandatory") or []),
            now_ms=int(fixture.get("now_ms", 0)),
            cache=fixture.get("cache"),
            cosine=fixture.get("cosine"),
            margin=fixture.get("margin"),
            judge_reply=fixture.get("judge_reply"),
        )
        effects["judge_calls"] = int(rc["judge_calls"])
        return {
            "action": rc["action"],
            "cache_hit": rc["cache_hit"],
            "skills": rc["skills"],
            "effects": effects,
        }

    if operation == "dashboard":
        dash = build_evidence_dashboard_v3(
            workspace=str(fixture.get("workspace") or "default"),
            catalog=list(fixture.get("catalog") or []),
            suggestions=list(fixture.get("suggestions") or []),
            events=list(fixture.get("events") or []),
        )
        return {
            "active_suggested": dash["active_suggested"],
            "never_surfaced": dash["never_surfaced"],
            "live": {
                "attempts": dash["live"]["attempts"],
                "verified_wins": dash["live"]["verified_wins"],
                "tokens": dash["live"]["tokens"],
            },
            "evidence": dash["evidence"],
            "effects": effects,
        }

    if operation == "self_improve":
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            root = Path(d)
            cfg = _isolated_cfg(root)
            store = V3Store(cfg.db_file)
            try:
                si = propose_self_improvement_v3(
                    store,
                    actor=str(fixture.get("actor") or "optimizer"),
                    target=str(fixture.get("target") or ""),
                    change=str(fixture.get("change") or ""),
                    mode=str(fixture.get("mode") or "shadow"),
                    allowlist=list(fixture.get("allowlist") or []),
                    external_review_required=bool(fixture.get("external_review_required", True)),
                )
                return {
                    "action": si["action"],
                    "status": si["status"],
                    "requires_review": si["requires_review"],
                    "effects": effects,
                }
            finally:
                del store
                gc.collect()

    raise ValueError(f"Unsupported acceptance operation: {operation!r}")
