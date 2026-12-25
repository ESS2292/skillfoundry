"""Revision 5 Section 1 failing behavioral regressions."""
from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

from skillfoundry.config import FoundryConfig
from skillfoundry.creator import create_skill
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import reindex_all
from skillfoundry.mcp_server import PlanInput, foundry_plan
from skillfoundry.promoter import ensure_vault_git_repo
from skillfoundry.v3.eval_worker import run_single_evaluation
from skillfoundry.v3.store import V3Store
from tests.conftest import FakeOllamaClient, write_skill


def test_rev5_create_with_promote_stays_staged_without_human_approval(
    tmp_foundry: FoundryConfig,
    tmp_path: Path,
) -> None:
    """foundry_create/create_skill with promote=True and no independent human approval must NOT write into live vault."""
    db = FoundryDB(tmp_foundry.db_file)
    vault = tmp_foundry.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    tmp_foundry.skill_roots = [str(vault)]
    client = FakeOllamaClient()

    cr = create_skill(
        db,
        tmp_foundry,
        "Format markdown tables with aligned columns and verify alignment",
        promote=True,
        ollama_client=client,
    )
    assert cr.promoted is False, f"Unapproved create promoted into live vault! status={cr.status}, path={cr.vault_path}"
    assert cr.status in ("STAGED", "PENDING_REVIEW", "VALIDATION_FAILED"), f"Unexpected status: {cr.status}"
    assert not (vault / cr.skill_name).exists(), f"Live vault directory created without approval: {vault / cr.skill_name}"


def test_rev5_eval_worker_rejects_mismatched_candidate_digest_before_execution(
    tmp_foundry: FoundryConfig,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Evaluating a staged package with a mismatched candidate_sha must reject BEFORE reading/running tests or granting evidence."""
    db = FoundryDB(tmp_foundry.db_file)
    store = V3Store(tmp_foundry.db_file)
    vault = tmp_foundry.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    tmp_foundry.skill_roots = [str(vault)]

    run_id = "eval-mismatch-run"
    pkg = tmp_foundry.staging_path / run_id / "packages" / "demo-eval"
    (pkg / "scripts").mkdir(parents=True)
    (pkg / "tests").mkdir(parents=True)
    (pkg / "SKILL.md").write_text(
        "---\nname: demo-eval\ndescription: Demo skill for digest mismatch test.\n---\n# Demo\n",
        encoding="utf-8",
    )
    (pkg / "scripts" / "evil.py").write_text("print('SHOULD_NOT_RUN')\n", encoding="utf-8")
    (pkg / "tests" / "cases.json").write_text(
        json.dumps([{"id": "c1", "command": ["python", "scripts/evil.py"]}]),
        encoding="utf-8",
    )
    manifest = {
        "schema": "skillfoundry-staging",
        "schema_version": 2,
        "kind": "acquire_package",
        "run_id": run_id,
        "created_at": 1.0,
        "skills": [
            {
                "skill_name": "demo-eval",
                "package_dir": "packages/demo-eval",
                "proposed_file": "packages/demo-eval/SKILL.md",
                "live_skill_path": str(vault / "demo-eval" / "SKILL.md"),
                "sha256": "0" * 64,
                "package_sha256": "0" * 64,
            }
        ],
    }
    (tmp_foundry.staging_path / run_id / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    attempts: list = []

    def _forbid(*args, **kwargs):
        attempts.append((args, kwargs))
        raise AssertionError(f"eval_worker attempted subprocess execution: {args!r}")

    monkeypatch.setattr(subprocess, "run", _forbid)

    ev_id = "ev-mismatch-1"
    store.enqueue_evaluation(
        evaluation_id=ev_id,
        skill="demo-eval",
        scope="default",
        actor="agent",
        run_id=run_id,
        request_key="req-mismatch-1",
        input_sha="a" * 64,
        candidate_sha="f" * 64,  # intentionally wrong digest
        baseline_sha="b" * 64,
        policy_sha="c" * 64,
        suite_sha="d" * 64,
        profile="offline",
        judge="independent:test",
        status="queued",
        now_ms=1000,
    )
    claimed = store.claim_queued_evaluations(limit=1, now_ms=1001)
    assert claimed
    ev_row = claimed[0]
    res = run_single_evaluation(db, store, tmp_foundry, ev_row, now_ms=1002)
    assert attempts == [], f"eval_worker executed code on mismatched digest: {attempts}"
    assert res.get("status") in ("fail", "failed", "rejected", "blocked") or res.get("passed") is False, res
    assert res.get("gate_passed") is not True, res


def test_rev5_pinned_denies_bash_after_ordinary_indexing(tmp_foundry: FoundryConfig, monkeypatch) -> None:
    """After ordinary indexing (no manual enrich_catalog_graph), pinned mode must deny skills declaring bash in required_tools or allowed-tools."""
    db = FoundryDB(tmp_foundry.db_file)
    client = FakeOllamaClient()
    vault = tmp_foundry.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    write_skill(
        vault,
        "csv-shell-req",
        "---\nname: csv-shell-req\ndescription: Normalize CSV headers with shell scripts.\nrequired_tools:\n  - bash\n---\n# CSV Shell Req\n",
    )
    write_skill(
        vault,
        "csv-shell-allow",
        "---\nname: csv-shell-allow\ndescription: Normalize CSV headers with bash awk.\nallowed-tools: Bash, Read\n---\n# CSV Shell Allow\n",
    )
    tmp_foundry.skill_roots = [str(vault)]
    reindex_all(db, client, tmp_foundry, force=True)
    monkeypatch.setattr("skillfoundry.mcp_server._runtime", lambda: (tmp_foundry, db, client))

    ctrl = json.loads(
        asyncio.run(
            foundry_plan(
                PlanInput(
                    mode="pinned",
                    request_id="req-bash-ctrl-1",
                    workspace="ws-test",
                    harness="antigravity",
                    model="test-model",
                    intent="Normalize CSV headers with shell scripts",
                    offline=True,
                    allow_discover=False,
                    allow_create=False,
                    use_judge=False,
                )
            )
        )
    )
    assert ctrl["ok"] is True, ctrl
    assert ctrl["data"]["plan"], f"Unrestricted control did not select any skill: {ctrl}"

    denied = json.loads(
        asyncio.run(
            foundry_plan(
                PlanInput(
                    mode="pinned",
                    request_id="req-bash-deny-1",
                    workspace="ws-test",
                    harness="antigravity",
                    model="test-model",
                    intent="Normalize CSV headers with shell scripts",
                    offline=True,
                    allow_discover=False,
                    allow_create=False,
                    use_judge=False,
                    denied_tools=["bash"],
                )
            )
        )
    )
    assert denied["ok"] is True, denied
    picked = [p["skill"] for p in denied["data"]["plan"]]
    assert "csv-shell-req" not in picked and "csv-shell-allow" not in picked, (
        f"Pinned mode selected bash-using skill after ordinary indexing: {denied}"
    )


def test_rev5_pinned_disjoint_allowlists_returns_valid_ok_response(tmp_foundry: FoundryConfig, monkeypatch) -> None:
    """Intersecting ['read'] and ['python'] in pinned mode must return ok=True (no schema error on __none__), exclude tool skills, and allow tool-free skills."""
    db = FoundryDB(tmp_foundry.db_file)
    client = FakeOllamaClient()
    vault = tmp_foundry.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    write_skill(
        vault,
        "csv-shell",
        "---\nname: csv-shell\ndescription: Normalize CSV headers with shell scripts.\nrequired_tools:\n  - shell\n---\n# CSV Shell\n",
    )
    tmp_foundry.skill_roots = [str(vault)]
    reindex_all(db, client, tmp_foundry, force=True)
    monkeypatch.setattr("skillfoundry.mcp_server._runtime", lambda: (tmp_foundry, db, client))

    res = json.loads(
        asyncio.run(
            foundry_plan(
                PlanInput(
                    mode="pinned",
                    request_id="req-disjoint-ok-1",
                    workspace="ws-test",
                    harness="antigravity",
                    model="test-model",
                    intent="Normalize CSV headers with shell scripts",
                    offline=True,
                    allow_discover=False,
                    allow_create=False,
                    use_judge=False,
                    allowed_tools=["read"],
                    constraints={"allowed_tools": ["python"]},
                )
            )
        )
    )
    assert res["ok"] is True, f"Disjoint allowlists failed schema/validation instead of returning valid ok=True: {res}"
    picked = [p["skill"] for p in res["data"]["plan"]]
    assert "csv-shell" not in picked, res


def test_rev5_unknown_constraint_key_rejected(tmp_foundry: FoundryConfig, monkeypatch) -> None:
    """Typo constraint keys like deneid_tools must be explicitly rejected with the offending key named."""
    db = FoundryDB(tmp_foundry.db_file)
    client = FakeOllamaClient()
    monkeypatch.setattr("skillfoundry.mcp_server._runtime", lambda: (tmp_foundry, db, client))

    res = json.loads(
        asyncio.run(
            foundry_plan(
                PlanInput(
                    mode="resolve",
                    intent="Normalize CSV headers",
                    offline=True,
                    allow_discover=False,
                    allow_create=False,
                    use_judge=False,
                    constraints={"deneid_tools": ["shell"]},
                )
            )
        )
    )
    assert "error" in res and "deneid_tools" in res["error"], res
