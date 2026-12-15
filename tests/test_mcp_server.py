"""Tests for MCP server service functions (tiered get, 3-way report, pending nudge, read-only guard)."""
from __future__ import annotations

from pathlib import Path

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.mcp_server import (
    service_audit,
    service_find,
    service_get,
    service_reindex,
    service_report,
    service_stats,
)
from tests.conftest import FakeOllamaClient, write_skill


def test_mcp_full_lifecycle_tiered_get_and_pending_nudge(tmp_foundry: FoundryConfig) -> None:
    claude = Path(tmp_foundry.skill_roots[0])
    skill_path = write_skill(
        claude,
        "postgres-tuning",
        (
            "---\n"
            "name: postgres-tuning\n"
            "description: Optimize PostgreSQL queries, indexes, and EXPLAIN plans.\n"
            "---\n"
            "# Postgres Tuning\n\n"
            "## Indexing Rules\n"
            "Always inspect EXPLAIN ANALYZE before adding composite B-Tree indexes.\n\n"
            "## Connection Pooling\n"
            "Use PgBouncer in transaction mode.\n"
        ),
        extra_files={"scripts/explain.sql": "EXPLAIN ANALYZE SELECT 1;"},
    )
    original_bytes = skill_path.read_bytes()

    db = FoundryDB(tmp_foundry.db_file)
    fake = FakeOllamaClient()

    re = service_reindex(db, fake, tmp_foundry)
    assert re["indexed_total"] == 1

    # 1. Outline mode
    out = service_get(db, tmp_foundry, skill="postgres-tuning", mode="outline")
    assert "## Indexing Rules" in out["content"]
    assert "PgBouncer" not in out["content"]
    assert "scripts/explain.sql" in out["sibling_files"]

    # 2. Section mode
    sec = service_get(db, tmp_foundry, skill="postgres-tuning", mode="section", section="Connection Pooling")
    assert "PgBouncer" in sec["content"]
    assert "B-Tree" not in sec["content"]

    # 3. Next find call nudges about unreported fetch!
    f = service_find(db, fake, tmp_foundry, intent="optimize postgres index", skip_judge=True)
    assert "postgres-tuning" in f["unreported_from_last_task"]

    # 4. Report clears nudge and records Golden Anchor
    rep = service_report(
        db,
        tmp_foundry,
        skill="postgres-tuning",
        outcome="worked",
        note="Composite index cut query from 2s to 12ms",
        intent="optimize postgres index",
    )
    assert rep["logged"] is True
    assert db.get_unreported_fetches() == []

    # 5. Stats & Audit work cleanly, and live file bytes were NEVER mutated
    st = service_stats(db, tmp_foundry)
    assert st["outcomes"]["worked"] == 1
    md = service_audit(db, tmp_foundry, fmt="markdown")
    assert "# SkillFoundry Audit Report" in md
    assert skill_path.read_bytes() == original_bytes
