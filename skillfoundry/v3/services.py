"""Draft 2020-12 schema-validated execution entrypoints for all 6 additive SkillFoundry 3.0 MCP tools."""
from __future__ import annotations

import hashlib
import time
from typing import Any, Dict

from jsonschema import Draft202012Validator, ValidationError

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.trigger_tuner import queue_surgical_trigger_patch
from skillfoundry.v3.flags import compute_policy_sha, get_v3_flags
from skillfoundry.v3.governance import build_evidence_dashboard_v3, propose_self_improvement_v3
from skillfoundry.v3.identity import canonical_sha256, load_tool_schemas
from skillfoundry.v3.learning import diagnose_failure_v3, extract_verified_lessons_v3
from skillfoundry.v3.planner import execute_plan_v3
from skillfoundry.v3.reader import execute_read_v3
from skillfoundry.v3.store import V3Error, V3Store


def _validate_in_out(tool_name: str, params: Dict[str, Any], execute_fn: Any) -> Dict[str, Any]:
    schemas = load_tool_schemas()[tool_name]
    in_validator = Draft202012Validator(schemas["input"])
    out_validator = Draft202012Validator(schemas["output"])
    req_id = str((params or {}).get("request_id") or "req-invalid")
    if not req_id or not req_id[0].isalnum():
        req_id = "req-invalid"

    try:
        in_validator.validate({"params": params})
    except ValidationError as exc:
        err = V3Error("INVALID", f"Invalid {tool_name} request: {exc.message}", retryable=False).to_envelope(req_id)
        out_validator.validate(err)
        return err

    try:
        resp = execute_fn()
    except V3Error as exc:
        resp = exc.to_envelope(req_id)
    except TimeoutError as exc:
        resp = V3Error("TIMEOUT", str(exc) or "Operation timed out", retryable=True).to_envelope(req_id)
    except Exception as exc:
        resp = V3Error("INTERNAL", str(exc) or "Unexpected error", retryable=False).to_envelope(req_id)

    out_validator.validate(resp)
    return resp


def _require_v3_enabled(cfg: FoundryConfig, feature_key: str) -> Dict[str, Any]:
    flags = get_v3_flags(cfg)
    if not (flags.get("enabled") or flags.get("mode") in ("shadow", "active") or flags.get(feature_key)):
        raise V3Error(
            "UNAVAILABLE",
            f"SkillFoundry v3 '{feature_key}' is disabled by default (mode='off'). Enable v3.{feature_key} or v3.enabled in config.",
            retryable=False,
        )
    return flags


def service_plan_v3(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    params: Dict[str, Any],
    *,
    force_enable: bool = False,
    use_judge: bool = True,
    allowed_restricted: bool = False,
) -> Dict[str, Any]:
    def _run() -> Dict[str, Any]:
        if not force_enable:
            _require_v3_enabled(cfg, "planner")
        store = V3Store(cfg.db_file)
        return execute_plan_v3(db, store, client, cfg, params, use_judge=use_judge, allowed_restricted=allowed_restricted)

    return _validate_in_out("foundry_plan_v3", params, _run)


def service_read_v3(
    db: FoundryDB,
    cfg: FoundryConfig,
    params: Dict[str, Any],
    *,
    force_enable: bool = False,
) -> Dict[str, Any]:
    def _run() -> Dict[str, Any]:
        if not force_enable:
            _require_v3_enabled(cfg, "read")
        store = V3Store(cfg.db_file)
        return execute_read_v3(db, store, cfg, params)

    return _validate_in_out("foundry_read_v3", params, _run)


def service_report_v3(
    db: FoundryDB,
    cfg: FoundryConfig,
    params: Dict[str, Any],
    *,
    force_enable: bool = False,
    tuner_client: Any = None,
) -> Dict[str, Any]:
    def _run() -> Dict[str, Any]:
        if not force_enable:
            _require_v3_enabled(cfg, "telemetry")
        store = V3Store(cfg.db_file)
        req_id = str(params["request_id"])
        workspace = str(params["workspace"])
        harness = str(params["harness"])
        decision_id = str(params["decision_id"])
        skill = str(params["skill"])
        version = int(params["version"])
        package_sha = str(params["package_sha"]).lower()
        outcome = str(params["outcome"])
        cause = params.get("cause")
        evidence_ref = params.get("evidence_ref")
        note = str(params.get("note") or "")
        skill_tokens = int(params["skill_tokens"])
        latency_ms = int(params["latency_ms"])

        input_sha = canonical_sha256(params)
        ev_sha = hashlib.sha256(f"{workspace}|{decision_id}|{evidence_ref}".encode("utf-8")).hexdigest() if evidence_ref else None
        is_verified = bool(evidence_ref)

        # Run 8-cause failure diagnosis on wrong_match / used_and_failed before recording
        diag: Optional[Dict[str, str]] = None
        if outcome in ("wrong_match", "used_and_failed"):
            diag = diagnose_failure_v3(
                skill=skill,
                fit=outcome,
                failure=str(cause or outcome),
                evidence=note,
            )
            if not cause:
                cause = diag["cause"]

        # Also mirror to v2 outcome_log with pinned decision intent when verified OR on wrong_match/used_and_failed
        drec = store.get_decision_with_items(decision_id)
        legacy_id = None
        intent_text = str(drec["intent_clean"])[:500] if drec is not None else ""
        if drec is not None and str(drec["workspace"]) == workspace:
            legacy_id = db.log_outcome(
                skill_name=skill,
                outcome=outcome,
                note=note[:500] if note else None,
                intent=intent_text if (is_verified or outcome in ("wrong_match", "used_and_failed")) else None,
                harness=harness,
                max_anchors=cfg.golden_anchors_per_skill,
            )

        res_id = f"res-{hashlib.sha256(f'{decision_id}|{skill}|{req_id}'.encode('utf-8')).hexdigest()[:16]}"
        saved_id, verified_flag, learn_ok = store.record_result(
            result_id=res_id,
            decision_id=decision_id,
            workspace=workspace,
            actor=harness,
            skill=skill,
            version=version,
            package_sha=package_sha,
            request_key=req_id,
            input_sha=input_sha,
            disposition=outcome,
            cause=cause,
            evidence_sha=ev_sha,
            verified=is_verified,
            latency_ms=latency_ms,
            tokens=skill_tokens,
            legacy_id=legacy_id,
        )

        # Runtime self-healing pipeline on wrong_match / used_and_failed:
        # 1. Persist diagnosis event, 2. Extract redacted failure lesson, 3. Queue surgical trigger boundary patch into staging
        if diag is not None:
            evt_id = f"evt-diag-{hashlib.sha256(f'{saved_id}|{skill}|{outcome}'.encode('utf-8')).hexdigest()[:16]}"
            store.append_event(
                event_id=evt_id,
                scope=workspace,
                subject=skill,
                event_type="failure_diagnosed",
                payload={
                    "result_id": saved_id,
                    "decision_id": decision_id,
                    "outcome": outcome,
                    "cause": diag["cause"],
                    "next": diag["next"],
                    "verified": verified_flag,
                },
            )
            lesson_note = f"[{outcome}/{diag['cause']}] intent='{intent_text[:200]}' note='{note[:240]}'"
            extract_verified_lessons_v3(
                db,
                store,
                cfg,
                workspace=workspace,
                authorized=True,
                notes=[lesson_note],
                source_verified=False,  # Failures never add 'worked' Golden Anchors
                matched_skill=None,
                source_result_id=saved_id,
            )
            if outcome == "wrong_match" or diag["next"] == "tune_trigger":
                patch_res = queue_surgical_trigger_patch(
                    db,
                    cfg,
                    skill_name=skill,
                    wrong_intent=intent_text or note,
                    note=note,
                    client=tuner_client,
                )
                patch_evt_id = f"evt-tpatch-{hashlib.sha256(f'{saved_id}|{skill}'.encode('utf-8')).hexdigest()[:16]}"
                store.append_event(
                    event_id=patch_evt_id,
                    scope=workspace,
                    subject=skill,
                    event_type="trigger_patch_staged" if patch_res.get("staged") else "trigger_patch_skipped",
                    payload={
                        "result_id": saved_id,
                        "staged": bool(patch_res.get("staged")),
                        "run_id": patch_res.get("run_id"),
                        "reason": str(patch_res.get("reason") or "")[:300],
                    },
                )
                if patch_res.get("staged"):
                    propose_self_improvement_v3(
                        store,
                        actor=harness,
                        target="trigger_description",
                        change=f"Staged contrastive boundary patch {patch_res.get('run_id')} for {skill}",
                        mode="shadow",
                        allowlist=["trigger_description"],
                        external_review_required=True,
                        workspace=workspace,
                    )

        return {
            "ok": True,
            "request_id": req_id,
            "data": {
                "result_id": saved_id,
                "verified": verified_flag,
                "learning_eligible": learn_ok,
            },
        }

    return _validate_in_out("foundry_report_v3", params, _run)


def service_evaluate_v3(
    db: FoundryDB,
    cfg: FoundryConfig,
    params: Dict[str, Any],
    *,
    force_enable: bool = False,
) -> Dict[str, Any]:
    def _run() -> Dict[str, Any]:
        if not force_enable:
            _require_v3_enabled(cfg, "evaluation")
        store = V3Store(cfg.db_file)
        req_id = str(params["request_id"])
        workspace = str(params["workspace"])
        harness = str(params["harness"])
        model = str(params["model"])
        run_id = str(params["run_id"])
        skill = str(params["skill"])
        cand_sha = str(params["candidate_sha"]).lower()
        base_sha = str(params["baseline_sha"]).lower()
        suite_sha = str(params["suite_sha"]).lower()
        profile = str(params["profile"])

        input_sha = canonical_sha256(params)
        policy_sha = compute_policy_sha(cfg)
        eval_id = f"eval-{hashlib.sha256(f'{workspace}|{harness}|{req_id}'.encode('utf-8')).hexdigest()[:16]}"
        saved_id, state = store.enqueue_evaluation(
            evaluation_id=eval_id,
            skill=skill,
            scope=workspace,
            actor=harness,
            run_id=run_id,
            request_key=req_id,
            input_sha=input_sha,
            candidate_sha=cand_sha,
            baseline_sha=base_sha,
            policy_sha=policy_sha,
            suite_sha=suite_sha,
            profile=profile,
            judge=f"independent:{cfg.judge_model}",
            status="queued",
            now_ms=int(time.time() * 1000),
        )
        return {
            "ok": True,
            "request_id": req_id,
            "data": {
                "evaluation_id": saved_id,
                "state": state,
                "promoted": False,
            },
        }

    return _validate_in_out("foundry_evaluate_v3", params, _run)


def service_metrics_v3(
    db: FoundryDB,
    cfg: FoundryConfig,
    params: Dict[str, Any],
    *,
    force_enable: bool = False,
) -> Dict[str, Any]:
    def _run() -> Dict[str, Any]:
        if not force_enable:
            _require_v3_enabled(cfg, "dashboard")
        store = V3Store(cfg.db_file)
        req_id = str(params["request_id"])
        data = store.query_metrics(
            workspace=str(params["workspace"]),
            from_ms=int(params["from_ms"]),
            to_ms=int(params["to_ms"]),
            group=str(params["group"]),
            cursor=params.get("cursor"),
            limit=int(params["limit"]),
        )
        return {
            "ok": True,
            "request_id": req_id,
            "data": data,
        }

    return _validate_in_out("foundry_metrics_v3", params, _run)


def service_status_v3(
    db: FoundryDB,
    cfg: FoundryConfig,
    params: Dict[str, Any],
    *,
    force_enable: bool = False,
) -> Dict[str, Any]:
    def _run() -> Dict[str, Any]:
        if not force_enable:
            _require_v3_enabled(cfg, "schema")
        store = V3Store(cfg.db_file)
        req_id = str(params["request_id"])
        data = store.get_status(
            kind=str(params["kind"]),
            ref=str(params["ref"]),
            workspace=str(params["workspace"]),
        )
        return {
            "ok": True,
            "request_id": req_id,
            "data": data,
        }

    return _validate_in_out("foundry_status_v3", params, _run)


def service_dashboard_evidence_v3(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    workspace: str = "default",
) -> Dict[str, Any]:
    """Assemble live workspace-scoped operating evidence using v3.governance.build_evidence_dashboard_v3."""
    store = V3Store(cfg.db_file)
    active_skills = [s["name"] for s in db.list_all_skills(include_embeddings=False)]
    with db._connect() as conn:
        suggested = [
            str(r["skill_name"])
            for r in conn.execute("SELECT DISTINCT skill_name FROM suggest_log").fetchall()
        ]
    results = store.list_results_for_workspace(workspace, limit=500)
    events = [
        {
            "id": str(r["id"]),
            "workspace": str(r["workspace"]),
            "provenance": "observed",
            "disposition": str(r["disposition"]),
            "verified": bool(r["verified"]),
            "tokens": int(r["tokens"] or 0),
        }
        for r in results
    ]
    return build_evidence_dashboard_v3(
        workspace=workspace,
        catalog=active_skills,
        suggestions=suggested,
        events=events,
    )
