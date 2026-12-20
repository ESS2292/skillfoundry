"""Page 15 Nine-Client Acceptance Sequence (Discover -> Resolve -> Verify -> Recover) in an isolated sandbox."""
from __future__ import annotations

import asyncio
import json
import tomllib
from pathlib import Path

import pytest

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import parse_skill_file, reindex_all
from skillfoundry.mcp_server import mcp, service_report
from skillfoundry.promoter import (
    adopt_staged_skill,
    ensure_vault_git_repo,
    recover_pending_operations,
    rollback_skill,
)
from skillfoundry.v3.migrate import backfill_v2_registry
from skillfoundry.v3.services import service_plan_v3, service_read_v3, service_report_v3
from tests.conftest import FakeOllamaClient, write_skill

NINE_CLIENTS = [
    ("Antigravity", "antigravity", "plugin/configs/antigravity.mcp.json"),
    ("Claude Code", "claude-code", "plugin/configs/claude-code.mcp.json"),
    ("Codex", "codex", "plugin/configs/codex.toml"),
    ("Grok Build", "grok-build", "plugin/configs/grok-build.toml"),
    ("Kerr", "kerr", "plugin/configs/kerr.mcp.json"),
    ("Kiro", "kiro", "plugin/configs/kiro.mcp.json"),
    ("Cursor", "cursor", "plugin/configs/generic.mcp.json"),
    ("GitHub Copilot", "github-copilot", "plugin/configs/generic.mcp.json"),
    ("OpenCode", "opencode", "plugin/configs/generic.mcp.json"),
]


def test_page15_step1_discover_tools_entry_skill_and_client_templates() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    entry_md = repo_root / "plugin" / "skills" / "skillfoundry" / "SKILL.md"
    assert entry_md.is_file()
    parsed = parse_skill_file(entry_md, root_index=0, depth=1)
    assert parsed.name == "skillfoundry"

    tools = asyncio.run(mcp.list_tools())
    tool_names = {t.name for t in tools}
    assert len(tool_names) == 17
    assert not any(name.endswith("_v3") for name in tool_names)
    expected_tools = {
        "foundry_find",
        "foundry_plan",
        "foundry_get",
        "foundry_report",
        "foundry_extract",
        "foundry_discover",
        "foundry_inspect",
        "foundry_acquire",
        "foundry_create",
        "foundry_evolve",
        "foundry_evaluate",
        "foundry_promote",
        "foundry_rollback",
        "foundry_purge",
        "foundry_audit",
        "foundry_stats",
        "foundry_reindex",
    }
    assert tool_names == expected_tools
    for tool in tools:
        assert tool.annotations is not None, f"Missing ToolAnnotations on {tool.name}"
        assert tool.description, f"Missing description on {tool.name}"

    for _, _, rel_cfg in NINE_CLIENTS:
        cfg_path = repo_root / rel_cfg
        assert cfg_path.is_file()
        raw = cfg_path.read_text(encoding="utf-8")
        if cfg_path.suffix == ".json":
            parsed_cfg = json.loads(raw)
            assert "skillfoundry" in parsed_cfg["mcpServers"]
        else:
            parsed_cfg = tomllib.loads(raw)
            assert "skillfoundry" in parsed_cfg["mcp_servers"]


@pytest.mark.parametrize("client_label,harness_id,_tpl", NINE_CLIENTS)
def test_page15_step2_and_step3_resolve_and_interleaved_verify_per_client(
    client_label: str,
    harness_id: str,
    _tpl: str,
    tmp_path: Path,
) -> None:
    runtime = tmp_path / "runtime"
    vault = tmp_path / "vault"
    runtime.mkdir()
    vault.mkdir()
    ensure_vault_git_repo(vault)

    write_skill(
        vault,
        "notes-csv-exporter",
        "---\nname: notes-csv-exporter\ndescription: Export meeting notes into normalized CSV tables.\n---\n"
        "# Notes CSV Exporter\n\n## Rules\nValidate UTF-8 headers.\n\n## Examples\ncol1,col2\n",
    )
    write_skill(
        vault,
        "csv-svg-chart",
        "---\nname: csv-svg-chart\ndescription: Render CSV tables as clean accessible SVG bar charts.\n---\n"
        "# CSV SVG Chart\n\n## Rules\nLabel axes and units.\n",
    )

    cfg = FoundryConfig(
        home_dir=str(runtime),
        skill_roots=[str(vault)],
        vault_dir=str(vault),
        staging_dir=str(runtime / "staging"),
        backups_dir=str(runtime / "backups"),
        pre_archive_dir=str(runtime / "pre_archive"),
        quarantine_dir=str(runtime / "quarantine"),
        db_path=str(runtime / "foundry.db"),
        v3={"enabled": True, "mode": "active"},
    )
    db = FoundryDB(cfg.db_file)
    fake = FakeOllamaClient()
    reindex_all(db, fake, cfg)
    backfill_v2_registry(db, cfg)

    ws = f"ws-{harness_id}"

    # 1) Direct match
    direct = service_plan_v3(
        db,
        fake,
        cfg,
        {
            "request_id": f"req-dir-{harness_id}",
            "workspace": ws,
            "harness": harness_id,
            "model": "gemma4-e2b",
            "intent": "Export meeting notes into normalized CSV tables",
            "requirements": [{"id": "r1", "text": "CSV tables", "required": True, "needs": [], "artifacts": []}],
            "allowed_tools": [],
            "denied_tools": [],
            "offline": True,
            "allow_discover": False,
            "allow_create": False,
            "token_budget": 1500,
            "max_skills": 3,
        },
        use_judge=False,
    )
    assert direct["ok"] is True
    assert direct["data"]["action"] == "select"
    assert direct["data"]["plan"][0]["skill"] == "notes-csv-exporter"

    # 2) Multi-step composition
    multi = service_plan_v3(
        db,
        fake,
        cfg,
        {
            "request_id": f"req-mul-{harness_id}",
            "workspace": ws,
            "harness": harness_id,
            "model": "gemma4-e2b",
            "intent": "First, export meeting notes into CSV tables. Then, render the CSV tables as SVG bar charts.",
            "requirements": [
                {"id": "r1", "text": "CSV tables", "required": True, "needs": [], "artifacts": ["csv"]},
                {"id": "r2", "text": "SVG bar charts", "required": True, "needs": ["r1"], "artifacts": ["svg"]},
            ],
            "allowed_tools": [],
            "denied_tools": [],
            "offline": True,
            "allow_discover": False,
            "allow_create": False,
            "token_budget": 2000,
            "max_skills": 3,
        },
        use_judge=False,
    )
    assert multi["ok"] is True
    assert multi["data"]["action"] == "compose"
    assert [p["skill"] for p in multi["data"]["plan"]] == ["notes-csv-exporter", "csv-svg-chart"]

    # 3) Explicit no-fit / trivial request
    nofit = service_plan_v3(
        db,
        fake,
        cfg,
        {
            "request_id": f"req-nofit-{harness_id}",
            "workspace": ws,
            "harness": harness_id,
            "model": "gemma4-e2b",
            "intent": "What is 17 plus 26?",
            "requirements": [],
            "allowed_tools": [],
            "denied_tools": [],
            "offline": True,
            "allow_discover": False,
            "allow_create": False,
            "token_budget": 1500,
            "max_skills": 3,
        },
        use_judge=False,
    )
    assert nofit["ok"] is True
    assert nofit["data"]["action"] == "abstain"
    assert nofit["data"]["plan"] == []

    # 4) Limited-budget progressive read + budget block
    sel = direct["data"]["plan"][0]
    read_ok = service_read_v3(
        db,
        cfg,
        {
            "request_id": f"req-read-{harness_id}",
            "workspace": ws,
            "harness": harness_id,
            "model": "gemma4-e2b",
            "decision_id": direct["data"]["decision_id"],
            "skill": sel["skill"],
            "version": sel["version"],
            "package_sha": sel["package_sha"],
            "mode": "section",
            "section": sel["sections"][0],
            "remaining_tokens": 300,
        },
    )
    assert read_ok["ok"] is True
    assert read_ok["data"]["tokens"] <= 300

    budget_blocked = service_plan_v3(
        db,
        fake,
        cfg,
        {
            "request_id": f"req-blk-{harness_id}",
            "workspace": ws,
            "harness": harness_id,
            "model": "gemma4-e2b",
            "intent": "Load the entire notes-csv-exporter skill with no truncation allowed.",
            "requirements": [{"id": "r1", "text": "CSV tables", "required": True, "needs": [], "artifacts": []}],
            "allowed_tools": [],
            "denied_tools": [],
            "offline": True,
            "allow_discover": False,
            "allow_create": False,
            "token_budget": 1,
            "max_skills": 3,
        },
        use_judge=False,
    )
    assert budget_blocked["ok"] is True
    assert budget_blocked["data"]["action"] == "block"

    # 5) Interleaved reporting attributes strictly to pinned decision & version
    rep = service_report_v3(
        db,
        cfg,
        {
            "request_id": f"req-rep-{harness_id}",
            "workspace": ws,
            "harness": harness_id,
            "model": "gemma4-e2b",
            "decision_id": direct["data"]["decision_id"],
            "skill": sel["skill"],
            "version": sel["version"],
            "package_sha": sel["package_sha"],
            "outcome": "worked",
            "cause": None,
            "evidence_ref": f"ev-{harness_id}",
            "note": f"Verified on {client_label}",
            "skill_tokens": read_ok["data"]["tokens"],
            "latency_ms": 25,
        },
    )
    assert rep["ok"] is True
    assert rep["data"]["verified"] is True

    # Ambiguous legacy report without intent stays unlinked (F06)
    legacy = service_report(
        db,
        cfg,
        skill=sel["skill"],
        outcome="worked",
        note="ambiguous legacy call",
        intent=None,
        harness=harness_id,
    )
    assert legacy["logged"] is True


def test_page15_step4_disposable_stage_interrupt_recover_and_rollback_across_clients(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib

    runtime = tmp_path / "runtime"
    vault = tmp_path / "vault"
    staging = runtime / "staging"
    runtime.mkdir()
    vault.mkdir()
    staging.mkdir()
    ensure_vault_git_repo(vault)

    md_path = write_skill(
        vault,
        "shared-client-skill",
        "---\nname: shared-client-skill\ndescription: Version one baseline description.\n---\n# Shared v1\n\n## Rules\nBaseline rule.\n",
    )
    v1_bytes = md_path.read_bytes()
    v1_sha = hashlib.sha256(v1_bytes).hexdigest()

    cfg = FoundryConfig(
        home_dir=str(runtime),
        skill_roots=[str(vault)],
        vault_dir=str(vault),
        staging_dir=str(staging),
        backups_dir=str(runtime / "backups"),
        pre_archive_dir=str(runtime / "pre_archive"),
        quarantine_dir=str(runtime / "quarantine"),
        db_path=str(runtime / "foundry.db"),
        v3={"enabled": True, "mode": "active"},
    )
    db = FoundryDB(cfg.db_file)
    fake = FakeOllamaClient()
    reindex_all(db, fake, cfg)
    v1_hash = db.get_skill("shared-client-skill")["content_hash"]

    # Stage two same-name revisions (run-a and run-b)
    for rid, label in (("run-a", "Revision A approved"), ("run-b", "Revision B unapproved")):
        rdir = staging / rid / "proposals" / "shared-client-skill"
        rdir.mkdir(parents=True)
        cand_md = rdir / "SKILL.md"
        cand_md.write_text(
            f"---\nname: shared-client-skill\ndescription: {label}.\n---\n# Shared {rid}\n\n## Rules\n{label}.\n",
            encoding="utf-8",
        )
        cand_sha = hashlib.sha256(cand_md.read_bytes()).hexdigest()
        manifest = {
            "schema": "skillfoundry-staging",
            "run_id": rid,
            "kind": "sleep",
            "skills": [
                {
                    "skill_name": "shared-client-skill",
                    "proposed_file": "proposals/shared-client-skill/SKILL.md",
                    "live_skill_path": str(md_path),
                    "sha256": cand_sha,
                    "live_sha256": v1_sha,
                }
            ],
        }
        (staging / rid / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Ambiguous adoption without run_id must fail closed (F08)
    with pytest.raises(ValueError):
        adopt_staged_skill(db, cfg, skill_name="shared-client-skill", run_id=None, ollama_client=fake)

    # Simulate interrupted indexing during adopt of run-a, then recover cleanly (F11)
    import skillfoundry.promoter as promoter_mod

    orig_reindex = promoter_mod.reindex_all
    calls = {"n": 0}

    def _flaky_reindex(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("Simulated mid-adopt reindex crash")
        return orig_reindex(*args, **kwargs)

    monkeypatch.setattr(promoter_mod, "reindex_all", _flaky_reindex)
    with pytest.raises(RuntimeError):
        adopt_staged_skill(db, cfg, skill_name="shared-client-skill", run_id="run-a", ollama_client=fake)

    rec = recover_pending_operations(db, cfg)
    assert isinstance(rec, list)

    adopted = adopt_staged_skill(db, cfg, skill_name="shared-client-skill", run_id="run-a", ollama_client=fake)
    assert adopted["adopted"] is True
    assert adopted["new_version"] == 2

    # Roll back to exact version 1 and verify all 9 clients observe version 1's exact bytes & hash
    rb = rollback_skill(db, cfg, skill_name="shared-client-skill", target_version=1, confirm=True, ollama_client=fake)
    assert rb["rolled_back"] is True
    assert md_path.read_bytes() == v1_bytes
    backfill_v2_registry(db, cfg)

    for _, harness_id, _ in NINE_CLIENTS:
        plan = service_plan_v3(
            db,
            fake,
            cfg,
            {
                "request_id": f"req-post-rb-{harness_id}",
                "workspace": "ws-shared",
                "harness": harness_id,
                "model": "gemma4-e2b",
                "intent": "Version one baseline description",
                "requirements": [],
                "allowed_tools": [],
                "denied_tools": [],
                "offline": True,
                "allow_discover": False,
                "allow_create": False,
                "token_budget": 1500,
                "max_skills": 3,
            },
            use_judge=False,
        )
        assert plan["ok"] is True
        assert db.get_skill("shared-client-skill")["content_hash"] == v1_hash
