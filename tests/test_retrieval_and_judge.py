"""Tests for hybrid RRF retrieval, smart recency, confidence-gated gemma4 judge, and safety fencing."""
from __future__ import annotations

import json
from pathlib import Path

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import reindex_all
from skillfoundry.retrieval import brainstorm_skills, find_skills
from tests.conftest import FakeOllamaClient, write_skill


def _seed_skills(cfg: FoundryConfig) -> FoundryDB:
    claude = Path(cfg.skill_roots[0])
    write_skill(
        claude,
        "mcp-server-patterns",
        "---\nname: mcp-server-patterns\ndescription: Build Python FastMCP stdio servers and tools\n---\n# MCP\n",
    )
    write_skill(
        claude,
        "mcp-auth-debugger",
        "---\nname: mcp-auth-debugger\ndescription: Debug OAuth tokens for MCP server endpoints\n---\n# Auth\n",
    )
    write_skill(
        claude,
        "blender-mesh-fixer",
        "---\nname: blender-mesh-fixer\ndescription: Repair 3D Blender mesh geometry and normals\n---\n# Blender\n",
    )
    write_skill(
        claude,
        "shoehorn-migrator",
        "---\nname: shoehorn-migrator\ndescription: Replace TypeScript as assertions with shoehorn partial mocks\n---\n# Shoehorn\n",
    )
    db = FoundryDB(cfg.db_file)
    reindex_all(db, FakeOllamaClient(), cfg)
    return db


def test_confidence_gated_judge_runs_when_ambiguous_and_strips_hallucinations(tmp_foundry: FoundryConfig) -> None:
    db = _seed_skills(tmp_foundry)
    # Judge hallucinates a fake skill name alongside real candidates
    judge_payload = json.dumps(
        {
            "evaluations": [
                {"name": "mcp-server-patterns", "fit": 9, "why": "Exact FastMCP server guide", "why_not": "None"},
                {"name": "hallucinated-skill", "fit": 10, "why": "Made up", "why_not": ""},
                {"name": "mcp-auth-debugger", "fit": 4, "why": "Only auth", "why_not": "Not building server"},
            ],
            "pick": "mcp-server-patterns",
            "reason": "Directly covers FastMCP server creation.",
        }
    )
    fake = FakeOllamaClient(chat_response=judge_payload)
    # Force judge to run by raising skip threshold
    tmp_foundry.judge_skip_min_cosine = 0.99

    res = find_skills(db, fake, tmp_foundry, "build a python mcp server with stdio tools", k=3)
    assert res.judged is True
    assert res.suggested_skill == "mcp-server-patterns"
    # Verify keep_alive="0" was explicitly sent to release RAM immediately
    assert len(fake.chat_calls) == 1
    assert fake.chat_calls[0]["keep_alive"] == "0"
    assert fake.chat_calls[0]["model"] == "gemma4:e2b"
    # Verify untrusted candidates are fenced as data
    user_msg = fake.chat_calls[0]["messages"][1]["content"]
    assert "<candidates>" in user_msg
    # Verify hallucinated skill was stripped
    returned_names = {c["name"] for c in res.candidates}
    assert "hallucinated-skill" not in returned_names


def test_fast_path_skips_judge_on_clear_winner(tmp_foundry: FoundryConfig) -> None:
    db = _seed_skills(tmp_foundry)
    fake = FakeOllamaClient()
    tmp_foundry.judge_skip_min_cosine = 0.20
    tmp_foundry.judge_skip_min_margin = 0.05

    res = find_skills(db, fake, tmp_foundry, "Repair 3D Blender mesh geometry and normals", k=3)
    assert res.judged is False
    assert res.judge_skipped_reason == "high_confidence_fast_path"
    assert len(fake.chat_calls) == 0
    assert res.candidates[0]["name"] == "blender-mesh-fixer"


def test_ollama_offline_degrades_cleanly_to_fts5_bm25(tmp_foundry: FoundryConfig) -> None:
    db = _seed_skills(tmp_foundry)
    offline = FakeOllamaClient(fail_embed=True, fail_chat=True)

    res = find_skills(db, offline, tmp_foundry, "shoehorn partial mocks typescript", k=3)
    assert res.retrieval_mode == "fts5_only_fallback"
    assert res.candidates[0]["name"] == "shoehorn-migrator"
    assert res.judge_error is not None  # recorded cleanly without crashing


def test_brainstorm_returns_diverse_picks_plus_wildcards(tmp_foundry: FoundryConfig) -> None:
    db = _seed_skills(tmp_foundry)
    res = brainstorm_skills(db, FakeOllamaClient(), tmp_foundry, "mcp tools", k=4, seed=42)
    assert len(res["candidates"]) >= 3
