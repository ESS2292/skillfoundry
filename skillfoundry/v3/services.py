"""Draft 2020-12 schema-validated execution entrypoints for all 6 additive SkillFoundry 3.0 MCP tools."""
from __future__ import annotations

import hashlib
import time
from typing import Any, Dict

from jsonschema import Draft202012Validator, ValidationError

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.v3.flags import compute_policy_sha, get_v3_flags
from skillfoundry.v3.identity import canonical_sha256, load_tool_schemas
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
) -> Dict[str, Any]:
    def _run() -> Dict[str, Any]:
        if not force_enable:
            _require_v3_enabled(cfg, "planner")
        store = V3Store(cfg.db_file)
        return execute_plan_v3(db, store, client, cfg, params, use_judge=use_judge)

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

        # Also mirror to v2 outcome_log with pinned decision intent when verified
        drec = store.get_decision_with_items(decision_id)
        legacy_id = None
        if drec is not None and str(drec["workspace"]) == workspace:
            legacy_id = db.log_outcome(
                skill_name=skill,
                outcome=outcome,
                note=note[:500] if note else None,
                intent=str(drec["intent_clean"])[:500] if is_verified else None,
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
