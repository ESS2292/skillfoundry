"""Behavioral regression tests for Revision 2 audit blockers A, B, C, and D."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from skillfoundry.acquisition import acquire_candidate, inspect_candidate
from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.mcp_server import PlanInput, foundry_plan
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
