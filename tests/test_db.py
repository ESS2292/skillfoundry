"""Tests for SQLite WAL + FTS5 storage, append-only telemetry, Golden Anchors, and versions."""
from __future__ import annotations

from pathlib import Path

import pytest

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from tests.conftest import deterministic_embed


def test_upsert_fts_and_prune(tmp_foundry: FoundryConfig) -> None:
    db = FoundryDB(tmp_foundry.db_file)
    db.upsert_skill(
        name="shoehorn-migrator",
        canonical_path=str(Path(tmp_foundry.skill_roots[0]) / "shoehorn-migrator" / "SKILL.md"),
        root_index=0,
        content_hash="abc123",
        description="Migrate TypeScript test files from as casts to @total-typescript/shoehorn.",
        skill_card="Skill: shoehorn-migrator\nKeywords: shoehorn, typescript, vitest",
        role="domain",
        tags="shoehorn, typescript, vitest",
        token_est=250,
        embedding=deterministic_embed("shoehorn typescript test casts"),
        lint_findings=[],
    )
    assert db.count_skills() == 1
    hits = db.fts_search("shoehorn typescript")
    assert hits and hits[0][0] == "shoehorn-migrator"

    pruned = db.prune_missing_skills(set())
    assert pruned == 1
    assert db.count_skills() == 0


def test_three_way_outcomes_golden_anchors_and_version_scoping(tmp_foundry: FoundryConfig) -> None:
    db = FoundryDB(tmp_foundry.db_file)
    db.upsert_skill(
        name="alpha",
        canonical_path="/tmp/alpha/SKILL.md",
        root_index=0,
        content_hash="h1",
        description="Alpha skill",
        skill_card="Skill: alpha",
        role="workflow",
        tags="alpha",
        token_est=100,
        embedding=deterministic_embed("alpha"),
        lint_findings=[],
    )

    # Log 3-way outcomes and verify invalid outcome raises
    with pytest.raises(ValueError):
        db.log_outcome(skill_name="alpha", outcome="invalid_status")

    db.log_outcome(skill_name="alpha", outcome="worked", intent="fix auth bug", note="clean fix", max_anchors=2)
    db.log_outcome(skill_name="alpha", outcome="worked", intent="debug token", note="great", max_anchors=2)
    db.log_outcome(skill_name="alpha", outcome="worked", intent="check refresh", note="solid", max_anchors=2)
    db.log_outcome(
        skill_name="alpha",
        outcome="used_and_failed",
        failure_type="stale_api",
        intent="migrate oauth",
        note="old endpoint",
    )
    db.log_outcome(skill_name="alpha", outcome="wrong_match", intent="edit blender mesh", note="unrelated")

    # Golden anchors capped at max_anchors=2
    anchors = db.get_golden_anchors("alpha")
    assert len(anchors) == 2

    counts_v1 = db.get_current_version_outcomes()["alpha"]
    assert counts_v1 == {"worked": 3, "wrong_match": 1, "used_and_failed": 1}

    # Version bump resets current-version counters while preserving append-only history
    new_ver = db.bump_skill_version(
        skill_name="alpha",
        change_type="adopt_sleep",
        baseline_sha256="h1",
        new_sha256="h2",
        summary="+0.20 held-out gate",
    )
    assert new_ver == 2
    assert "alpha" not in db.get_current_version_outcomes()
    assert len(db.get_outcomes_for_skill("alpha", current_version_only=False)) == 5


def test_smart_recency_clears_penalty_on_worked_and_tracks_unreported_fetches(tmp_foundry: FoundryConfig) -> None:
    db = FoundryDB(tmp_foundry.db_file)
    db.log_query_and_suggestions(
        mode="find",
        intent="build mcp server",
        project_signals=[],
        top_score=0.8,
        judged=False,
        suggested_skill="mcp-builder",
        no_fit=False,
        room_match=None,
        suggestions=[
            {"name": "mcp-builder", "rrf_score": 0.03, "cosine_score": 0.8},
            {"name": "stale-mcp", "rrf_score": 0.02, "cosine_score": 0.6},
        ],
    )
    db.log_fetch(skill_name="mcp-builder", mode="full")
    assert "mcp-builder" in db.get_unreported_fetches()

    # Before outcome, both have recency count 1
    penalties_before = db.get_recent_recency_penalties(window=10)
    assert penalties_before.get("mcp-builder") == 1
    assert penalties_before.get("stale-mcp") == 1

    # Confirmed 'worked' clears recency penalty AND clears unreported fetch nudge
    db.log_outcome(skill_name="mcp-builder", outcome="worked", note="nailed it")
    assert "mcp-builder" not in db.get_unreported_fetches()
    penalties_after = db.get_recent_recency_penalties(window=10)
    assert "mcp-builder" not in penalties_after
    assert penalties_after.get("stale-mcp") == 1
