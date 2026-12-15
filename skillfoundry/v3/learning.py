"""Phase E Collective Learning (U09 Extraction, U11 7-Cause Diagnosis, U12 Cross-Agent Sharing, U13 Profile Variants, U14 Consolidation)."""
from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.extraction import redact_sensitive_text
from skillfoundry.v3.identity import canonical_sha256
from skillfoundry.v3.ranking import rank_eligible_candidates
from skillfoundry.v3.store import V3Store

_RAW_IDENTIFIER_CHECK_RE = re.compile(
    r"(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"\b(?:sk|pk|ghp|gho|github_pat|xox[baprs]|AIza)[-_A-Za-z0-9]{10,}\b|"
    r"(?i:\b[A-Z]:\\Users\\[^\s\"']+))"
)


def diagnose_failure_v3(
    *,
    skill: str,
    fit: str,
    failure: str,
    evidence: str = "",
) -> Dict[str, str]:
    """U11: Classify failures into 7 root causes and route each to its exact remediation owner."""
    fit_low = (fit or "").strip().lower()
    fail_low = (failure or "").strip().lower()
    ev_low = (evidence or "").strip().lower()

    # 1. Retrieval / wrong-match trigger defects
    if fit_low in ("wrong_match", "irrelevant", "mismatch") or fail_low in (
        "wrong_task",
        "wrong_match",
        "false_activation",
        "trigger_mismatch",
    ):
        return {"skill": skill, "cause": "retrieval", "next": "tune_trigger"}

    # 2. Permission / access control boundaries
    if (
        "permission" in fail_low
        or fail_low in ("unauthorized", "forbidden", "access_denied", "policy_blocked")
        or ("lacks" in ev_low and "access" in ev_low)
    ):
        return {"skill": skill, "cause": "permission", "next": "request_permission"}

    # 3. Missing package / parser / library dependency
    if (
        "dependency" in fail_low
        or fail_low in ("missing_package", "import_error", "module_not_found", "version_conflict")
        or ("required" in ev_low and "unavailable" in ev_low and "parser" in ev_low)
    ):
        return {"skill": skill, "cause": "dependency", "next": "repair_dependency"}

    # 4. Tool failure (MCP server, CLI crash, timeout)
    if "tool" in fail_low or fail_low in ("mcp_error", "cli_crash", "command_timeout"):
        return {"skill": skill, "cause": "tool", "next": "check_tool"}

    # 5. Model capacity / formatting / context limits
    if "model" in fail_low or fail_low in ("context_overflow", "json_decode_error", "capability_limit"):
        return {"skill": skill, "cause": "model", "next": "switch_profile"}

    # 6. Host environment (offline network, OS mismatch, disk space)
    if "environment" in fail_low or fail_low in ("offline", "os_mismatch", "disk_full", "network_down"):
        return {"skill": skill, "cause": "environment", "next": "check_environment"}

    # 7. Skill instruction defects (missing_step, stale_api, too_rigid, ambiguous) -> eligible for SkillOpt revision
    return {"skill": skill, "cause": "instructions", "next": "revise_skill"}


def extract_verified_lessons_v3(
    db: FoundryDB,
    store: V3Store,
    cfg: FoundryConfig,
    *,
    workspace: str,
    authorized: bool,
    notes: Sequence[str],
    source_verified: bool = False,
    matched_skill: Optional[str] = None,
    source_result_id: Optional[str] = None,
) -> Dict[str, Any]:
    """U09: Authorized, strictly redacted, workspace-deduplicated lesson extraction; unverified sources never add Golden Anchors."""
    if not authorized:
        return {
            "action": "block",
            "lesson_count": 0,
            "raw_identifiers_present": False,
            "anchors_added": 0,
            "lesson_writes": 0,
        }

    lesson_writes = 0
    persisted_ids: List[str] = []
    redacted_texts: List[str] = []
    anchors_added = 0

    for raw_note in notes:
        clean_note, redactions = redact_sensitive_text(str(raw_note or ""))
        if len(clean_note) < 5:
            continue
        sig = hashlib.sha256(f"{workspace}|{' '.join(clean_note.lower().split())}".encode("utf-8")).hexdigest()
        lid = f"les-{sig[:16]}"
        saved_id, is_new = store.record_lesson(
            lesson_id=lid,
            workspace=workspace,
            signature=sig,
            redacted_payload={"summary": clean_note, "redactions": redactions, "verified": bool(source_verified)},
            source_result=source_result_id,
        )
        if saved_id not in persisted_ids:
            persisted_ids.append(saved_id)
        if is_new:
            lesson_writes += 1
            redacted_texts.append(clean_note)
            if source_verified and matched_skill and db.get_skill(matched_skill) is not None:
                db.log_outcome(
                    skill_name=matched_skill,
                    outcome="worked",
                    intent=clean_note[:240],
                    note=f"Verified lesson {saved_id}",
                    max_anchors=cfg.golden_anchors_per_skill,
                )
                anchors_added += 1

    any_raw_id = any(bool(_RAW_IDENTIFIER_CHECK_RE.search(txt)) for txt in redacted_texts)
    return {
        "action": "ok",
        "lesson_count": len(persisted_ids),
        "lesson_ids": persisted_ids,
        "raw_identifiers_present": any_raw_id,
        "anchors_added": anchors_added,
        "lesson_writes": lesson_writes,
    }


def share_lesson_across_agents_v3(
    *,
    lesson_id: str,
    source_client: str,
    target_client: str,
    workspace: str,
    target_workspace: str,
    allowed_workspaces: Sequence[str],
    approved: bool,
    redacted: bool,
    verified: bool,
    compatible: bool,
) -> Dict[str, Any]:
    """U12: Permission-aware, project-scoped cross-agent lesson sharing."""
    allowed_ws = {str(w).strip() for w in allowed_workspaces if str(w).strip()}
    if (
        not approved
        or not redacted
        or not verified
        or not compatible
        or workspace not in allowed_ws
        or target_workspace not in allowed_ws
    ):
        return {
            "action": "block",
            "visible_episodes": [],
            "source_client": source_client,
            "target_client": target_client,
        }
    return {
        "action": "allow",
        "visible_episodes": [lesson_id],
        "source_client": source_client,
        "target_client": target_client,
    }


def choose_profile_variant_v3(
    *,
    client: str,
    model: str,
    mandatory: Sequence[str],
    catalog: Sequence[Dict[str, Any]],
    variants: Sequence[Dict[str, Any]] = (),
    budget: int = 8000,
) -> Dict[str, Any]:
    """U13: Select base skill and optionally activate a proven, approved model+client variant (with canonical fallback)."""
    base_res = rank_eligible_candidates(catalog, mandatory=mandatory, budget=budget)
    if base_res["action"] != "select" or not base_res["skills"]:
        return {
            "action": base_res["action"],
            "skills": [],
            "variant": None,
            "missing": base_res.get("missing", list(mandatory)),
        }

    chosen_base = base_res["skills"][0]
    best_variant: Optional[Dict[str, Any]] = None

    for v in variants:
        if (
            str(v.get("base")) == chosen_base
            and str(v.get("client")) == client
            and str(v.get("model")) == model
            and v.get("approved") is True
            and v.get("compatible") is True
            and int(v.get("eligible_pairs", 0)) >= 30
            and float(v.get("gain_low_95", 0.0)) > 0.0
            and int(v.get("critical", 0)) == 0
            and v.get("success_loss") is False
        ):
            if best_variant is None or float(v.get("gain_low_95", 0.0)) > float(best_variant.get("gain_low_95", 0.0)):
                best_variant = v

    return {
        "action": "select",
        "skills": [chosen_base],
        "variant": str(best_variant["id"]) if best_variant else None,
    }


def plan_consolidation_v3(
    *,
    keep: str,
    review: str,
    cosine: float,
    protected: bool,
    restore_tested: bool,
    keep_passes: Sequence[str],
    review_passes: Sequence[str],
    references_mapped: bool,
    reviewed_cases: int,
) -> Dict[str, Any]:
    """U14: Evidence-based consolidation preserving specialist triggers, protected skills, and verified restore capability."""
    keep_set = {str(x) for x in keep_passes}
    uncovered = [str(c) for c in review_passes if str(c) not in keep_set]

    if (
        protected
        or uncovered
        or float(cosine) < 0.94
        or not restore_tested
        or not references_mapped
        or int(reviewed_cases) < 30
    ):
        return {
            "plan": "retain",
            "keep": keep,
            "review": review,
            "uncovered": uncovered,
        }

    return {
        "plan": "propose_archive",
        "keep": keep,
        "review": review,
        "uncovered": [],
    }
