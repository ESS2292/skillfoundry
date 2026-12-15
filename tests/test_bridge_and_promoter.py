"""Tests for Tier 2 SkillOpt-Sleep bridge (Golden Anchors + multi-skill fan-out) and Pre-Archive Room."""
from __future__ import annotations

import json
from pathlib import Path

from skillfoundry.bridge import export_tasks_for_sleep, run_foundry_sleep
from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import reindex_all
from skillfoundry.promoter import adopt_staged_skill, archive_skill, restore_skill
from tests.conftest import FakeOllamaClient, write_skill


def test_bridge_exports_golden_anchors_and_runs_skillopt_mock_sleep(tmp_foundry: FoundryConfig) -> None:
    claude = Path(tmp_foundry.skill_roots[0])
    write_skill(
        claude,
        "api-debugger",
        "---\nname: api-debugger\ndescription: Debug REST API errors and HTTP status codes\n---\n# API Debugger\nCheck headers.\n",
    )
    db = FoundryDB(tmp_foundry.db_file)
    fake = FakeOllamaClient()
    reindex_all(db, fake, tmp_foundry)

    # Seed Golden Anchors + 3 failures (meets threshold)
    db.log_outcome(skill_name="api-debugger", outcome="worked", intent="trace 502 gateway timeout", note="checked upstream")
    db.log_outcome(skill_name="api-debugger", outcome="worked", intent="verify cors preflight headers", note="fixed options")
    for i in range(3):
        db.log_outcome(
            skill_name="api-debugger",
            outcome="used_and_failed",
            failure_type="missing_step",
            intent=f"debug 429 rate limit retry {i}",
            note="forgot Retry-After header",
        )

    tasks, selected, tasks_path, synth_count = export_tasks_for_sleep(
        db, tmp_foundry, policy="failures_only", backend_name="mock"
    )
    assert synth_count == 0
    assert selected == ["api-debugger"]
    assert tasks_path.exists()
    payload = json.loads(tasks_path.read_text(encoding="utf-8"))
    assert payload["format"] == "skillopt_sleep.tasks.v1"
    assert payload["reviewed"] is True
    assert all(t["skill_hint"] == "api-debugger" for t in payload["tasks"])
    # Verify both val and train splits exist and Golden Anchors are mixed into val
    splits = {t["split"] for t in payload["tasks"]}
    assert "train" in splits and "val" in splits
    assert any("golden_anchor" in t["tags"] and t["split"] == "val" for t in payload["tasks"])

    # Run real SkillOpt-Sleep engine with MockBackend (verifies full integration contract!)
    sleep_res = run_foundry_sleep(db, tmp_foundry, backend_name="mock", policy="failures_only", dry_run=False)
    assert sleep_res.target_skills == ["api-debugger"]
    assert sleep_res.tasks_exported == 5


def test_archive_and_restore_pre_archive_room(tmp_foundry: FoundryConfig) -> None:
    claude = Path(tmp_foundry.skill_roots[0])
    write_skill(
        claude,
        "cold-skill",
        "---\nname: cold-skill\ndescription: Rarely used legacy SOAP client helper\n---\n# SOAP\n",
    )
    db = FoundryDB(tmp_foundry.db_file)
    fake = FakeOllamaClient()
    reindex_all(db, fake, tmp_foundry)
    assert db.count_skills() == 1

    ar = archive_skill(db, tmp_foundry, skill_name="cold-skill", ollama_client=fake)
    assert ar["archived"] is True
    assert db.count_skills() == 0
    assert len(db.list_pre_archive_skills()) == 1

    rs = restore_skill(db, tmp_foundry, skill_name="cold-skill", ollama_client=fake)
    assert rs["restored"] is True
    assert db.count_skills() == 1
    assert len(db.list_pre_archive_skills()) == 0


def test_adopt_fails_closed_if_live_file_modified_after_staging(tmp_foundry: FoundryConfig) -> None:
    claude = Path(tmp_foundry.skill_roots[0])
    live_md = write_skill(
        claude,
        "guarded",
        "---\nname: guarded\ndescription: Guarded skill\n---\n# Original\n",
    )
    db = FoundryDB(tmp_foundry.db_file)
    fake = FakeOllamaClient()
    reindex_all(db, fake, tmp_foundry)

    # Create a fake staged proposal pinned to original SHA
    stage = tmp_foundry.staging_path / "manual-run-1"
    stage.mkdir(parents=True)
    prop = stage / "proposed_SKILL.guarded.md"
    prop.write_text("---\nname: guarded\ndescription: Updated\n---\n# New\n", encoding="utf-8")
    import hashlib

    manifest = {
        "schema": "skillfoundry-staging",
        "schema_version": 1,
        "kind": "trigger_tune",
        "run_id": "manual-run-1",
        "skills": [
            {
                "skill_name": "guarded",
                "change_type": "trigger_tune",
                "proposed_file": prop.name,
                "live_skill_path": str(live_md),
                "sha256": hashlib.sha256(prop.read_bytes()).hexdigest(),
                "live_sha256": hashlib.sha256(live_md.read_bytes()).hexdigest(),
            }
        ],
    }
    (stage / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Mutate live file externally after staging
    live_md.write_text("---\nname: guarded\ndescription: Externally edited\n---\n# Edited\n", encoding="utf-8")

    import pytest

    with pytest.raises(RuntimeError, match="baseline SHA mismatch"):
        adopt_staged_skill(db, tmp_foundry, skill_name="guarded", run_id="manual-run-1", ollama_client=fake)
