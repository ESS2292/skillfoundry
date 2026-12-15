"""Tests for Tier 1 local contrastive trigger optimizer (gemma4:e2b + embedding confusion-matrix gate)."""
from __future__ import annotations

import json
from pathlib import Path

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import reindex_all
from skillfoundry.promoter import adopt_staged_skill, render_review_markdown
from skillfoundry.trigger_tuner import tune_triggers
from tests.conftest import FakeOllamaClient, write_skill


def test_trigger_tuner_stages_gated_improvement_and_adopts_with_reindex(tmp_foundry: FoundryConfig) -> None:
    claude = Path(tmp_foundry.skill_roots[0])
    skill_md = write_skill(
        claude,
        "mcp-builder",
        "---\nname: mcp-builder\ndescription: General tool for building servers, cooking recipes, and blender meshes\n---\n# MCP Builder\nKeep this body untouched.\n",
    )
    db = FoundryDB(tmp_foundry.db_file)
    reindex_all(db, FakeOllamaClient(), tmp_foundry)

    # Record positive anchor + repeated wrong_match intents
    db.log_outcome(skill_name="mcp-builder", outcome="worked", intent="build python fastmcp stdio server", note="great")
    for i in range(3):
        db.log_outcome(
            skill_name="mcp-builder",
            outcome="wrong_match",
            intent=f"repair 3d blender mesh geometry {i}",
            note="wrong domain",
        )

    proposed_json = json.dumps(
        {
            "description": "Build Python FastMCP stdio servers and MCP tools. Do NOT use for 3D modeling or cooking.",
            "reason": "Removed unrelated domains and narrowed to FastMCP stdio servers.",
        }
    )
    fake = FakeOllamaClient(chat_response=proposed_json)
    run = tune_triggers(db, fake, tmp_foundry)
    assert len(run.proposals) == 1
    p = run.proposals[0]
    assert p.accepted is True
    assert p.margin_after > p.margin_before

    # Review markdown shows diff
    rev_md = render_review_markdown(tmp_foundry, run_id=run.run_id)
    assert "mcp-builder" in rev_md
    assert "```diff" in rev_md

    # Adopt verifies SHA-256, updates frontmatter only, bumps version, and reindexes
    res = adopt_staged_skill(db, tmp_foundry, skill_name="mcp-builder", run_id=run.run_id, ollama_client=fake)
    assert res["adopted"] is True
    assert res["new_version"] == 2
    updated_text = skill_md.read_text(encoding="utf-8")
    assert "Keep this body untouched." in updated_text
    assert "FastMCP stdio servers" in updated_text
    assert db.get_skill("mcp-builder")["version"] == 2
