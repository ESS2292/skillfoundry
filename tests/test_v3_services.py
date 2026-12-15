"""End-to-end unit tests for SkillFoundry 3.0 services, schema contracts, recovery, and governance."""
from __future__ import annotations

from pathlib import Path

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import reindex_all
from skillfoundry.v3.governance import propose_self_improvement_v3
from skillfoundry.v3.migrate import backfill_v2_registry
from skillfoundry.v3.operations import JournaledOperationManager
from skillfoundry.v3.services import (
    service_evaluate_v3,
    service_metrics_v3,
    service_plan_v3,
    service_read_v3,
    service_report_v3,
    service_status_v3,
)
from skillfoundry.v3.store import V3Store
from tests.conftest import FakeOllamaClient


def _write_skill_pkg(vault: Path, name: str, description: str, body: str) -> Path:
    pkg = vault / name
    pkg.mkdir(parents=True, exist_ok=True)
    md = pkg / "SKILL.md"
    md.write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n",
        encoding="utf-8",
    )
    return pkg


def test_v3_tools_disabled_by_default(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    vault = tmp_path / "vault"
    runtime.mkdir()
    vault.mkdir()
    cfg = FoundryConfig(
        home_dir=str(runtime),
        db_path=str(runtime / "foundry.db"),
        skill_roots=[str(vault)],
        vault_dir=str(vault),
    )
    db = FoundryDB(cfg.db_file)
    resp = service_plan_v3(
        db,
        None,
        cfg,
        {
            "request_id": "req-off-1",
            "workspace": "ws-test",
            "harness": "codex",
            "model": "local",
            "intent": "Validate SQLite schema migrations safely",
            "requirements": [
                {"id": "r1", "text": "sqlite", "required": True, "needs": [], "artifacts": []}
            ],
            "allowed_tools": [],
            "denied_tools": [],
            "offline": True,
            "allow_discover": False,
            "allow_create": False,
            "token_budget": 1500,
            "max_skills": 2,
        },
        use_judge=False,
    )
    assert resp["ok"] is False
    assert resp["error"]["code"] == "UNAVAILABLE"


def test_v3_end_to_end_plan_read_report_eval_metrics_status(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    vault = tmp_path / "vault"
    runtime.mkdir()
    vault.mkdir()

    _write_skill_pkg(
        vault,
        "sqlite-migration-safety",
        "Design additive SQLite migrations, foreign key checks, and atomic backfill rollbacks.",
        "# SQLite Migration Safety\n\n## Workflow\nRun PRAGMA foreign_key_check and atomic transactions.\n\n## Verification\nCheck integrity_check == ok.\n",
    )
    _write_skill_pkg(
        vault,
        "pytest-regression-harness",
        "Write deterministic pytest fixtures and isolated regression test harnesses in Python.",
        "# Pytest Regression Harness\n\n## Setup\nUse tmp_path and monkeypatch.\n\n## Assertions\nAssert exact exit codes.\n",
    )

    cfg = FoundryConfig(
        home_dir=str(runtime),
        db_path=str(runtime / "foundry.db"),
        skill_roots=[str(vault)],
        vault_dir=str(vault),
        v3={"enabled": True, "mode": "active"},
    )
    db = FoundryDB(cfg.db_file)
    fake_client = FakeOllamaClient()
    reindex_all(db, fake_client, cfg)

    bf = backfill_v2_registry(db, cfg)
    assert bf["active_count"] == 2

    plan_params = {
        "request_id": "req-plan-001",
        "workspace": "ws-alpha",
        "harness": "antigravity",
        "model": "local",
        "intent": "Design additive SQLite migrations with foreign key checks",
        "requirements": [
            {"id": "r1", "text": "SQLite migrations", "required": True, "needs": [], "artifacts": []}
        ],
        "allowed_tools": [],
        "denied_tools": [],
        "offline": True,
        "allow_discover": False,
        "allow_create": False,
        "token_budget": 2000,
        "max_skills": 2,
    }
    plan_resp = service_plan_v3(db, fake_client, cfg, plan_params, use_judge=False)
    assert plan_resp["ok"] is True
    pdata = plan_resp["data"]
    assert pdata["action"] in ("select", "compose")
    assert "sqlite-migration-safety" in [s["skill"] for s in pdata["plan"]]
    decision_id = pdata["decision_id"]
    selected0 = pdata["plan"][0]

    # Idempotent replay with identical request_id + payload returns identical decision_id
    replay_resp = service_plan_v3(db, fake_client, cfg, plan_params, use_judge=False)
    assert replay_resp["ok"] is True
    assert replay_resp["data"]["decision_id"] == decision_id

    # Same request_id with mutated payload must fail with CONFLICT
    conflict_params = dict(plan_params, intent="Completely different mutated request")
    conflict_resp = service_plan_v3(db, fake_client, cfg, conflict_params, use_judge=False)
    assert conflict_resp["ok"] is False
    assert conflict_resp["error"]["code"] == "CONFLICT"

    # Progressive read using pinned decision_id + package_sha
    read_resp = service_read_v3(
        db,
        cfg,
        {
            "request_id": "req-read-001",
            "workspace": "ws-alpha",
            "harness": "antigravity",
            "model": "local",
            "decision_id": decision_id,
            "skill": selected0["skill"],
            "version": selected0["version"],
            "package_sha": selected0["package_sha"],
            "mode": "section",
            "section": selected0["sections"][0],
            "remaining_tokens": 500,
        },
    )
    assert read_resp["ok"] is True
    assert read_resp["data"]["tokens"] <= 500
    assert len(read_resp["data"]["content"]) > 0

    # Cross-workspace read is denied (UNAUTHORIZED)
    cross_ws_read = service_read_v3(
        db,
        cfg,
        {
            "request_id": "req-read-cross",
            "workspace": "ws-other",
            "harness": "antigravity",
            "model": "local",
            "decision_id": decision_id,
            "skill": selected0["skill"],
            "version": selected0["version"],
            "package_sha": selected0["package_sha"],
            "mode": "section",
            "section": selected0["sections"][0],
            "remaining_tokens": 500,
        },
    )
    assert cross_ws_read["ok"] is False
    assert cross_ws_read["error"]["code"] == "UNAUTHORIZED"

    # Verified outcome report
    rep_resp = service_report_v3(
        db,
        cfg,
        {
            "request_id": "req-rep-001",
            "workspace": "ws-alpha",
            "harness": "antigravity",
            "model": "local",
            "decision_id": decision_id,
            "skill": selected0["skill"],
            "version": selected0["version"],
            "package_sha": selected0["package_sha"],
            "outcome": "worked",
            "cause": None,
            "evidence_ref": "ev-pytest-001",
            "note": "All 9 migration checks passed",
            "skill_tokens": read_resp["data"]["tokens"],
            "latency_ms": 42,
        },
    )
    assert rep_resp["ok"] is True
    assert rep_resp["data"]["verified"] is True
    assert rep_resp["data"]["learning_eligible"] is True

    # Challenger evaluation queue (never auto-promotes)
    eval_resp = service_evaluate_v3(
        db,
        cfg,
        {
            "request_id": "req-eval-001",
            "workspace": "ws-alpha",
            "harness": "antigravity",
            "model": "local",
            "run_id": "run-001",
            "skill": selected0["skill"],
            "candidate_sha": "a" * 64,
            "baseline_sha": selected0["package_sha"],
            "suite_sha": "b" * 64,
            "profile": "antigravity.local",
        },
    )
    assert eval_resp["ok"] is True
    assert eval_resp["data"]["promoted"] is False

    # Metrics & Status queries
    metrics_resp = service_metrics_v3(
        db,
        cfg,
        {
            "request_id": "req-met-001",
            "workspace": "ws-alpha",
            "harness": "antigravity",
            "model": "local",
            "from_ms": 1,
            "to_ms": 9_999_999_999_999,
            "group": "skill",
            "cursor": None,
            "limit": 20,
        },
    )
    assert metrics_resp["ok"] is True
    assert len(metrics_resp["data"]["rows"]) >= 1

    status_resp = service_status_v3(
        db,
        cfg,
        {
            "request_id": "req-stat-001",
            "workspace": "ws-alpha",
            "harness": "antigravity",
            "model": "local",
            "kind": "decision",
            "ref": decision_id,
        },
    )
    assert status_resp["ok"] is True
    assert status_resp["data"]["state"] in ("done", "complete", "select", "compose")


def test_v3_operation_recovery_and_self_improvement_bounds(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    store = V3Store(runtime / "foundry.db")
    mgr = JournaledOperationManager(store)
    op = mgr.begin(
        op_id="op-rec-001",
        skill="demo-skill",
        scope="ws-rec",
        actor="cli",
        kind="adopt",
        key="req-op-1",
        input_sha="a" * 64,
        target_sha="b" * 64,
        base_generation=0,
        target_version=1,
        journal_ref="journal-001",
    )
    assert op["state"] == "prepared"
    recovered = mgr.recover_unfinished()
    assert any(r["operation"] == "op-rec-001" and r["state"] == "compensated" for r in recovered)

    # Verify U19 recursive self-improvement blocks immutable governance targets even when listed in allowlist
    blocked = propose_self_improvement_v3(
        store,
        actor="optimizer",
        target="approval_authority",
        change="enable auto_promote",
        mode="shadow",
        allowlist=["approval_authority", "ranking_weights"],
        workspace="ws-rec",
    )
    assert blocked["action"] == "block"
    assert blocked["status"] == "denied"

    allowed_shadow = propose_self_improvement_v3(
        store,
        actor="optimizer",
        target="ranking_weights",
        change="increase coverage prior from 0.20 to 0.24",
        mode="shadow",
        allowlist=["ranking_weights"],
        workspace="ws-rec",
    )
    assert allowed_shadow["action"] == "propose"
    assert allowed_shadow["status"] == "shadow_only"
    assert allowed_shadow["requires_review"] is True
