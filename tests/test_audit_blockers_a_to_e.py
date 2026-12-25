"""Behavioral regression tests for Revision 2 audit blockers A, B, C, and D."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from skillfoundry.acquisition import acquire_candidate, inspect_candidate
from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.mcp_server import GetInput, PlanInput, ReportInput, foundry_get, foundry_plan, foundry_report
from skillfoundry.v3.services import service_plan_v3
from skillfoundry.promoter import _append_receipt_once, ensure_vault_git_repo
from skillfoundry.resolver import _analyze_intent
from tests.conftest import FakeOllamaClient, write_skill


def test_blocker_a_malformed_skill_with_comment_script_stays_block(tmp_foundry: FoundryConfig) -> None:
    """Adding a harmless scripts/demo.py must never downgrade a structural BLOCK to HOLD_REVIEW."""
    db = FoundryDB(tmp_foundry.db_file)
    bad_md = b"# No frontmatter here\nJust body text.\n"
    r1 = inspect_candidate(
        db,
        tmp_foundry,
        "bad-no-script",
        raw_entries=[("SKILL.md", bad_md), ("LICENSE", b"MIT License\nPermission is hereby granted")],
        fetch_if_needed=False,
    )
    assert r1.verdict == "BLOCK"
    assert any("missing_frontmatter" in x or "frontmatter" in x.lower() for x in r1.reasons)

    marker = tmp_foundry.home_path / "executed.txt"
    script = f"# harmless comment\nfrom pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n".encode("utf-8")
    r2 = inspect_candidate(
        db,
        tmp_foundry,
        "bad-with-script",
        raw_entries=[
            ("SKILL.md", bad_md),
            ("scripts/demo.py", script),
            ("LICENSE", b"MIT License\nPermission is hereby granted"),
        ],
        fetch_if_needed=False,
    )
    assert not marker.exists(), "Inspection must never execute untrusted scripts"
    assert r2.verdict == "BLOCK", f"Expected BLOCK, got {r2.verdict} (reasons={r2.reasons})"
    assert any("frontmatter" in x.lower() for x in r2.reasons)
    assert any("script" in str(f.get("code", "")).lower() or "script" in str(f.get("detail", "")).lower() for f in r2.findings)


def test_blocker_b_corrupt_receipt_is_preserved_never_overwritten(tmp_path: Path) -> None:
    """_append_receipt_once must fail closed and preserve exact original bytes on corrupt/wrong-shape receipts."""
    bad_bytes = b"{not valid json!!"
    p1 = tmp_path / "adopted.json"
    p1.write_bytes(bad_bytes)
    with pytest.raises(RuntimeError, match="corrupt|invalid|receipt"):
        _append_receipt_once(p1, {"skill_name": "demo", "sha256": "abc"}, "sha256")
    assert p1.read_bytes() == bad_bytes

    wrong_shape = b'{"not": "a list"}\n'
    p2 = tmp_path / "rejected.json"
    p2.write_bytes(wrong_shape)
    with pytest.raises(RuntimeError, match="corrupt|invalid|receipt"):
        _append_receipt_once(p2, {"skill_name": "demo", "sha256": "abc"}, "sha256")
    assert p2.read_bytes() == wrong_shape


def test_blocker_d_stricter_top_level_constraints_win_in_resolve(tmp_foundry: FoundryConfig, monkeypatch) -> None:
    """Top-level offline=True, token_budget=100, denied_tools=['shell'] must override looser nested constraints."""
    db = FoundryDB(tmp_foundry.db_file)
    vault = tmp_foundry.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    write_skill(
        vault,
        "shell-helper",
        "---\nname: shell-helper\ndescription: Run shell scripts for CSV processing.\n---\n# Shell Helper\nRun shell commands.\n",
    )
    tmp_foundry.skill_roots = [str(vault)]

    # Direct _analyze_intent must expose allowed_tools and denied_tools
    analyzed = _analyze_intent(
        "Process CSV with shell",
        {"offline": True, "token_budget": 100, "denied_tools": ["shell"], "allowed_tools": ["read"]},
    )
    assert analyzed["denied_tools"] == ["shell"]
    assert analyzed["allowed_tools"] == ["read"]

    captured: dict = {}

    def _spy_resolve(d, c, cfg, **kwargs):
        captured.update(kwargs)
        return {"status": "NO_MATCH", "constraints": kwargs["constraints"]}

    monkeypatch.setattr("skillfoundry.mcp_server._runtime", lambda: (tmp_foundry, db, FakeOllamaClient()))
    monkeypatch.setattr("skillfoundry.mcp_server.service_resolve", _spy_resolve)

    params = PlanInput(
        mode="resolve",
        intent="Process CSV with shell",
        offline=True,
        allow_discover=False,
        allow_create=False,
        token_budget=100,
        denied_tools=["shell"],
        constraints={"offline": False, "allow_discover": True, "allow_create": True, "token_budget": 9000, "denied_tools": []},
    )
    asyncio.run(foundry_plan(params))
    eff = captured["constraints"]
    assert eff["offline"] is True
    assert eff["allow_discover"] is False
    assert eff["allow_create"] is False
    assert eff["token_budget"] == 100
    assert "shell" in eff["denied_tools"]


def test_blocker_e_pinned_mcp_works_on_fresh_defaults(tmp_foundry: FoundryConfig, monkeypatch) -> None:
    """Consolidated 17-tool pinned MCP modes must work out of the box even when cfg.v3 is empty/default."""
    tmp_foundry.v3 = {}
    db = FoundryDB(tmp_foundry.db_file)
    client = FakeOllamaClient()
    monkeypatch.setattr("skillfoundry.mcp_server._runtime", lambda: (tmp_foundry, db, client))

    # Direct low-level service_plan_v3 still respects default-off guard
    direct_payload = {
        "request_id": "req-direct-off-1",
        "workspace": "ws-test",
        "harness": "antigravity",
        "model": "test-model",
        "intent": "parse csv file",
        "requirements": [],
        "allowed_tools": [],
        "denied_tools": [],
        "offline": True,
        "allow_discover": False,
        "allow_create": False,
        "token_budget": 1000,
        "max_skills": 2,
    }
    direct = service_plan_v3(db, client, tmp_foundry, direct_payload)
    assert direct["ok"] is False
    assert direct["error"]["code"] == "UNAVAILABLE"

    # Empty vault through foundry_plan(mode="pinned") succeeds cleanly (no UNAVAILABLE)
    empty_plan = json.loads(
        asyncio.run(
            foundry_plan(
                PlanInput(
                    mode="pinned",
                    request_id="req-empty-1",
                    workspace="ws-test",
                    harness="antigravity",
                    model="test-model",
                    intent="parse csv file",
                    offline=True,
                    allow_discover=False,
                    allow_create=False,
                )
            )
        )
    )
    assert empty_plan["ok"] is True, empty_plan
    assert empty_plan["data"]["action"] in ("select", "compose", "clarify", "block", "abstain", "pending")

    # Seeded vault: plan -> verified get -> report -> idempotent replay
    vault = tmp_foundry.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    write_skill(
        vault,
        "csv-analyzer",
        "---\nname: csv-analyzer\ndescription: Analyze CSV spreadsheets and summarize columns.\n---\n# CSV Analyzer\nUse Python csv module.\n",
    )
    tmp_foundry.skill_roots = [str(vault)]
    from skillfoundry.indexer import reindex_all
    reindex_all(db, client, tmp_foundry, force=True)

    seeded_plan = json.loads(
        asyncio.run(
            foundry_plan(
                PlanInput(
                    mode="pinned",
                    request_id="req-seeded-1",
                    workspace="ws-test",
                    harness="antigravity",
                    model="test-model",
                    intent="analyze csv spreadsheet columns",
                    offline=True,
                    allow_discover=False,
                    allow_create=False,
                    use_judge=False,
                )
            )
        )
    )
    assert seeded_plan["ok"] is True, seeded_plan
    plan_items = seeded_plan["data"]["plan"]
    assert plan_items, seeded_plan
    item = plan_items[0]

    read_res = json.loads(
        asyncio.run(
            foundry_get(
                GetInput(
                    request_id="req-read-1",
                    workspace="ws-test",
                    harness="antigravity",
                    model="test-model",
                    decision_id=seeded_plan["data"]["decision_id"],
                    skill=item["skill"],
                    version=item["version"],
                    package_sha=item["package_sha"],
                    mode="outline",
                    remaining_tokens=4000,
                )
            )
        )
    )
    assert read_res["ok"] is True, read_res

    rep1 = json.loads(
        asyncio.run(
            foundry_report(
                ReportInput(
                    request_id="req-rep-1",
                    workspace="ws-test",
                    harness="antigravity",
                    model="test-model",
                    decision_id=seeded_plan["data"]["decision_id"],
                    skill=item["skill"],
                    version=item["version"],
                    package_sha=item["package_sha"],
                    outcome="worked",
                    skill_tokens=50,
                    latency_ms=10,
                )
            )
        )
    )
    assert rep1["ok"] is True, rep1

    rep2 = json.loads(
        asyncio.run(
            foundry_report(
                ReportInput(
                    request_id="req-rep-1",
                    workspace="ws-test",
                    harness="antigravity",
                    model="test-model",
                    decision_id=seeded_plan["data"]["decision_id"],
                    skill=item["skill"],
                    version=item["version"],
                    package_sha=item["package_sha"],
                    outcome="worked",
                    skill_tokens=50,
                    latency_ms=10,
                )
            )
        )
    )
    assert rep2["ok"] is True
    assert rep2["data"]["result_id"] == rep1["data"]["result_id"]


def test_blocker_1a_acquire_promote_without_validation_is_blocked(tmp_foundry: FoundryConfig, tmp_path: Path) -> None:
    """acquire_candidate(..., promote=True) must never install into live Vault without passing validation for the exact package SHA."""
    db = FoundryDB(tmp_foundry.db_file)
    vault = tmp_foundry.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    tmp_foundry.skill_roots = [str(vault)]

    fixture = tmp_path / "benign_unvalidated"
    fixture.mkdir()
    (fixture / "SKILL.md").write_text(
        "---\n"
        "name: benign-unvalidated\n"
        "description: Format plain text notes cleanly.\n"
        "---\n"
        "# Benign Unvalidated\nTrim trailing spaces.\n",
        encoding="utf-8",
    )
    (fixture / "LICENSE").write_text("MIT License\nPermission is hereby granted.", encoding="utf-8")

    # Stage first so we can verify no live file exists, then attempt unvalidated direct promote
    res = acquire_candidate(
        db,
        tmp_foundry,
        "cand-unval-1",
        local_dir=fixture,
        promote=True,
        ollama_client=FakeOllamaClient(),
    )
    assert db.get_latest_validation_for_sha("benign-unvalidated", res.package_sha256) is None
    assert not (vault / "benign-unvalidated").exists(), (
        f"Unvalidated candidate was installed into live vault! status={res.status}, promoted={res.promoted}"
    )
    assert res.promoted is False


def test_blocker_1b_denied_tools_block_selection_resolve_and_pinned(tmp_foundry: FoundryConfig, monkeypatch) -> None:
    """Denied tools must prevent selecting csv-shell across BOTH resolve and pinned modes, including nested constraints."""
    from skillfoundry.indexer import reindex_all
    from skillfoundry.v3.graph_enricher import enrich_catalog_graph
    from skillfoundry.v3.store import V3Store

    db = FoundryDB(tmp_foundry.db_file)
    client = FakeOllamaClient()
    vault = tmp_foundry.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    write_skill(
        vault,
        "csv-shell",
        "---\n"
        "name: csv-shell\n"
        "description: Normalize CSV headers with shell scripts and awk.\n"
        "required_tools:\n"
        "  - shell\n"
        "---\n"
        "# CSV Shell\nNormalize CSV headers using shell scripts.\n",
    )
    tmp_foundry.skill_roots = [str(vault)]
    reindex_all(db, client, tmp_foundry, force=True)
    store = V3Store(tmp_foundry.db_file)
    enrich_catalog_graph(db, store, tmp_foundry)
    monkeypatch.setattr("skillfoundry.mcp_server._runtime", lambda: (tmp_foundry, db, client))

    intent = "Normalize CSV headers with shell scripts"

    # Unrestricted resolve control MUST select csv-shell
    ctrl_resolve = json.loads(
        asyncio.run(
            foundry_plan(
                PlanInput(
                    mode="resolve",
                    intent=intent,
                    offline=True,
                    allow_discover=False,
                    allow_create=False,
                    use_judge=False,
                    constraints={"min_local_confidence": 0.0},
                )
            )
        )
    )
    assert "csv-shell" in (ctrl_resolve.get("skill_ids") or []), f"Control resolve did not select csv-shell: {ctrl_resolve}"

    # Denied resolve MUST NOT select csv-shell
    denied_resolve = json.loads(
        asyncio.run(
            foundry_plan(
                PlanInput(
                    mode="resolve",
                    intent=intent,
                    offline=True,
                    allow_discover=False,
                    allow_create=False,
                    use_judge=False,
                    denied_tools=["shell"],
                    constraints={"min_local_confidence": 0.0},
                )
            )
        )
    )
    assert "csv-shell" not in (denied_resolve.get("skill_ids") or []), (
        f"Resolve mode ignored denied_tools=['shell'] and selected csv-shell: {denied_resolve}"
    )

    # Pinned mode with nested denied_tools MUST NOT select csv-shell
    denied_pinned_nested = json.loads(
        asyncio.run(
            foundry_plan(
                PlanInput(
                    mode="pinned",
                    request_id="req-pin-nested-deny-1",
                    workspace="ws-test",
                    harness="antigravity",
                    model="test-model",
                    intent=intent,
                    offline=True,
                    allow_discover=False,
                    allow_create=False,
                    use_judge=False,
                    constraints={"denied_tools": ["shell"]},
                )
            )
        )
    )
    picked_pinned = [p["skill"] for p in ((denied_pinned_nested.get("data") or {}).get("plan") or [])]
    assert "csv-shell" not in picked_pinned, (
        f"Pinned mode ignored nested denied_tools=['shell'] and selected csv-shell: {denied_pinned_nested}"
    )


def test_receipt_empty_object_entry_is_rejected_and_preserved(tmp_path: Path) -> None:
    """A receipt list containing an empty object [{}] must fail validation and preserve exact bytes."""
    bad_bytes = b"[{}]\n"
    p = tmp_path / "adopted.json"
    p.write_bytes(bad_bytes)
    with pytest.raises(RuntimeError, match="corrupt|invalid|receipt"):
        _append_receipt_once(p, {"skill_name": "demo", "package_sha256": "abc"}, "package_sha256")
    assert p.read_bytes() == bad_bytes
