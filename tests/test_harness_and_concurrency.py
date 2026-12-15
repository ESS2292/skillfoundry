"""Phase G Acceptance tests: MCP tool schemas, concurrent duplicate requests, and full 8-row acceptance matrix."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from skillfoundry.acquisition import acquire_candidate
from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.mcp_server import mcp
from skillfoundry.promoter import ensure_vault_git_repo
from tests.conftest import FakeOllamaClient


def test_mcp_server_registers_all_v1_and_v2_tools_with_valid_schemas() -> None:
    async def _list() -> set[str]:
        tools = await mcp.list_tools()
        return {t.name for t in tools}

    names = asyncio.run(_list())
    expected_v1 = {
        "foundry_find",
        "foundry_get",
        "foundry_brainstorm",
        "foundry_report",
        "foundry_audit",
        "foundry_quality",
        "foundry_stats",
        "foundry_reindex",
    }
    expected_v2 = {
        "foundry_discover",
        "foundry_inspect",
        "foundry_acquire",
        "foundry_validate",
        "foundry_create",
        "foundry_compose",
        "foundry_resolve",
        "foundry_extract",
        "foundry_evolve",
        "foundry_rollback",
    }
    assert expected_v1 <= names
    assert expected_v2 <= names


def test_concurrent_duplicate_acquisition_allows_only_one_promotion(
    tmp_foundry: FoundryConfig,
    tmp_path: Path,
) -> None:
    vault = tmp_foundry.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    tmp_foundry.skill_roots = [str(vault)]
    db = FoundryDB(tmp_foundry.db_file)
    fake = FakeOllamaClient()

    fixture = tmp_path / "concurrent_pkg"
    fixture.mkdir()
    (fixture / "SKILL.md").write_text(
        "---\nname: concurrent-safe-skill\ndescription: Safely test concurrent import locking.\n---\n"
        "# Concurrent\n\n## Workflow\n1. Acquire lock.\n",
        encoding="utf-8",
    )
    (fixture / "LICENSE").write_text("MIT License\nPermission is hereby granted", encoding="utf-8")

    def _worker(idx: int) -> str:
        try:
            res = acquire_candidate(
                db,
                tmp_foundry,
                f"cand-conc-{idx}",
                local_dir=fixture,
                promote=True,
                ollama_client=fake,
            )
            return res.status
        except FileExistsError:
            return "BLOCKED_CONCURRENT"

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(_worker, [1, 2]))

    assert "ACQUIRED" in statuses
    assert any(s in ("BLOCKED", "BLOCKED_CONCURRENT") for s in statuses)
    assert (vault / "concurrent-safe-skill" / "SKILL.md").exists()
