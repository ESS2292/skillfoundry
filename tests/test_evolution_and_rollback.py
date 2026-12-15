"""Phase F Evolution & Promotion tests: regression rejection, stale baseline rejection, rollback, safer culling, gated auto-promote."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from skillfoundry.config import FoundryConfig
from skillfoundry.creator import create_skill
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import reindex_all
from skillfoundry.promoter import (
    adopt_staged_skill,
    auto_promote_staged_run,
    ensure_vault_git_repo,
    purge_garbage_skills,
    rollback_skill,
)
from tests.conftest import FakeOllamaClient, write_skill


def _setup(cfg: FoundryConfig) -> tuple[FoundryDB, FakeOllamaClient]:
    vault = cfg.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    cfg.skill_roots = [str(vault)]
    return FoundryDB(cfg.db_file), FakeOllamaClient()


def test_adopt_then_rollback_restores_prior_content_and_index(tmp_foundry: FoundryConfig) -> None:
    db, fake = _setup(tmp_foundry)
    original_text = (
        "---\nname: cache-tuner\ndescription: Tune Redis cache TTLs and eviction rules safely.\n---\n"
        "# Cache Tuner v1\n\n## Workflow\n1. Inspect memory.\n"
    )
    skill_md = write_skill(tmp_foundry.vault_path, "cache-tuner", original_text)
    reindex_all(db, fake, tmp_foundry)

    # Stage an upgraded v2 revision
    stage = tmp_foundry.staging_path / "upgrade-run-1"
    stage.mkdir(parents=True)
    new_text = (
        "---\nname: cache-tuner\ndescription: Tune Redis cache TTLs, eviction, and stampede locks safely.\n---\n"
        "# Cache Tuner v2\n\n## Workflow\n1. Inspect memory.\n2. Add singleflight stampede lock.\n"
    )
    prop = stage / "proposed_SKILL.cache-tuner.md"
    prop.write_text(new_text, encoding="utf-8")
    manifest = {
        "schema": "skillfoundry-staging",
        "schema_version": 1,
        "kind": "sleep_fanout",
        "run_id": "upgrade-run-1",
        "skills": [
            {
                "skill_name": "cache-tuner",
                "change_type": "adopt_sleep",
                "proposed_file": prop.name,
                "live_skill_path": str(skill_md),
                "sha256": hashlib.sha256(prop.read_bytes()).hexdigest(),
                "live_sha256": hashlib.sha256(skill_md.read_bytes()).hexdigest(),
                "reason": "+0.25 held-out gate",
            }
        ],
    }
    (stage / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Adopt v2
    ad = adopt_staged_skill(db, tmp_foundry, skill_name="cache-tuner", run_id="upgrade-run-1", ollama_client=fake)
    assert ad["new_version"] == 2
    assert "Cache Tuner v2" in skill_md.read_text(encoding="utf-8")
    assert "stampede locks" in db.get_skill("cache-tuner")["description"]

    # Rollback without confirm=True MUST fail closed
    with pytest.raises(PermissionError):
        rollback_skill(db, tmp_foundry, skill_name="cache-tuner", confirm=False, ollama_client=fake)

    # Rollback with confirm=True restores exact v1 bytes AND updates SQLite index!
    rb = rollback_skill(db, tmp_foundry, skill_name="cache-tuner", confirm=True, ollama_client=fake)
    assert rb["rolled_back"] is True
    assert rb["new_version"] == 3
    assert skill_md.read_text(encoding="utf-8") == original_text
    assert "stampede locks" not in db.get_skill("cache-tuner")["description"]


def test_safer_culling_protects_core_and_worked_skills(tmp_foundry: FoundryConfig) -> None:
    db, fake = _setup(tmp_foundry)
    write_skill(tmp_foundry.vault_path, "karpathy-guidelines", "---\nname: karpathy-guidelines\ndescription: Core\n---\n# Core\n")
    write_skill(tmp_foundry.vault_path, "worked-short", "---\nname: worked-short\ndescription: Short but proven\n---\n# Proven\n")
    write_skill(tmp_foundry.vault_path, "true-junk", "---\nname: true-junk\ndescription: x\n---\nTODO\n")
    reindex_all(db, fake, tmp_foundry)

    db.log_outcome(skill_name="worked-short", outcome="worked", intent="short task", note="helped")

    res = purge_garbage_skills(
        db,
        tmp_foundry,
        skill_names=["karpathy-guidelines", "worked-short", "true-junk"],
        dry_run=False,
        ollama_client=fake,
    )
    assert res["deleted_skills"] == ["true-junk"]
    assert len(res["skipped_protected"]) == 2
    assert (tmp_foundry.vault_path / "karpathy-guidelines").exists()
    assert (tmp_foundry.vault_path / "worked-short").exists()
    assert not (tmp_foundry.vault_path / "true-junk").exists()


def test_gated_auto_promote_respects_policy_flag_and_low_risk_only(tmp_foundry: FoundryConfig) -> None:
    db, fake = _setup(tmp_foundry)
    cr = create_skill(
        db,
        tmp_foundry,
        "lint SQL queries for N+1 patterns",
        skill_name="sql-n1-linter",
        requirements=["Scan ORM queries inside loops.", "Verify eager loading fix."],
        client=None,
        promote=False,
    )
    assert cr.status == "STAGED"

    # Default auto_promote_low_risk=False does NOT promote
    off_res = auto_promote_staged_run(db, tmp_foundry, run_id=cr.run_id, ollama_client=fake)
    assert off_res["auto_promoted"] == []
    assert not (tmp_foundry.vault_path / "sql-n1-linter").exists()

    # Enabling auto_promote_low_risk=True promotes low-risk validated candidate cleanly
    tmp_foundry.auto_promote_low_risk = True
    on_res = auto_promote_staged_run(db, tmp_foundry, run_id=cr.run_id, ollama_client=fake)
    assert len(on_res["auto_promoted"]) == 1
    assert (tmp_foundry.vault_path / "sql-n1-linter" / "SKILL.md").exists()
