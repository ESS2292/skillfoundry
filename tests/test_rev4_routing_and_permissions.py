"""Revision 4 behavioral regressions: disjoint allowlists, discovery crash, allowed-tools parsing, and strict constraint types."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from skillfoundry.adapters.base import DiscoveryAdapter, ExternalCandidate
from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import reindex_all
from skillfoundry.mcp_server import PlanInput, foundry_plan
from skillfoundry.promoter import ensure_vault_git_repo
from skillfoundry.resolver import resolve_task
from skillfoundry.v3.graph_enricher import enrich_catalog_graph
from skillfoundry.v3.store import V3Store
from tests.conftest import FakeOllamaClient, write_skill


class _StaticAdapter(DiscoveryAdapter):
    def __init__(self, adapter_id: str, cands: list[ExternalCandidate]):
        self.adapter_id = adapter_id
        self._cands = cands

    def search(self, query: str, *, limit: int = 5):
        return self._cands[:limit]


def test_rev4_disjoint_allowlists_exclude_tool_skill_in_pinned_mode(tmp_foundry: FoundryConfig, monkeypatch) -> None:
    db = FoundryDB(tmp_foundry.db_file)
    client = FakeOllamaClient()
    vault = tmp_foundry.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    write_skill(
        vault,
        "csv-shell",
        "---\nname: csv-shell\ndescription: Normalize CSV headers with shell scripts.\nrequired_tools:\n  - shell\n---\n# CSV Shell\n",
    )
    tmp_foundry.skill_roots = [str(vault)]
    reindex_all(db, client, tmp_foundry, force=True)
    enrich_catalog_graph(db, V3Store(tmp_foundry.db_file), tmp_foundry)
    monkeypatch.setattr("skillfoundry.mcp_server._runtime", lambda: (tmp_foundry, db, client))

    res = json.loads(
        asyncio.run(
            foundry_plan(
                PlanInput(
                    mode="pinned",
                    request_id="req-disjoint-1",
                    workspace="ws-test",
                    harness="antigravity",
                    model="test-model",
                    intent="Normalize CSV headers with shell scripts",
                    offline=True,
                    allow_discover=False,
                    allow_create=False,
                    use_judge=False,
                    allowed_tools=["read"],
                    constraints={"allowed_tools": ["python"]},
                )
            )
        )
    )
    picked = [p["skill"] for p in ((res.get("data") or {}).get("plan") or [])]
    assert "csv-shell" not in picked, f"Disjoint allowlists failed to exclude csv-shell: {res}"


def test_rev4_denied_local_plus_already_installed_discovery_does_not_crash(tmp_foundry: FoundryConfig) -> None:
    db = FoundryDB(tmp_foundry.db_file)
    client = FakeOllamaClient()
    vault = tmp_foundry.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    write_skill(
        vault,
        "csv-shell",
        "---\nname: csv-shell\ndescription: Normalize CSV headers with shell scripts.\nrequired_tools:\n  - shell\n---\n# CSV Shell\n",
    )
    tmp_foundry.skill_roots = [str(vault)]
    tmp_foundry.discovery_sources = [{"id": "mock", "adapter": "mock_ext", "enabled": True}]
    reindex_all(db, client, tmp_foundry, force=True)

    dup = ExternalCandidate(
        source_id="mock",
        adapter="mock_ext",
        name="csv-shell",
        description="Already installed duplicate",
        source_url="https://github.com/org/csv-shell/blob/main/SKILL.md",
        license="MIT",
    )
    res = resolve_task(
        db,
        client,
        tmp_foundry,
        "Normalize CSV headers with shell scripts",
        constraints={"denied_tools": ["shell"], "min_local_confidence": 0.0, "allow_discover": True, "allow_acquire": True, "allow_create": False},
        use_judge=False,
        adapters={"mock_ext": _StaticAdapter("mock_ext", [dup])},
    )
    assert res.status in ("NO_MATCH", "BLOCKED", "NO_SKILL_NEEDED")
    assert "csv-shell" not in res.skill_ids


def test_rev4_allowed_tools_string_frontmatter_enforced_without_graph_enrich(tmp_foundry: FoundryConfig, monkeypatch) -> None:
    db = FoundryDB(tmp_foundry.db_file)
    client = FakeOllamaClient()
    vault = tmp_foundry.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    write_skill(
        vault,
        "bash-notes",
        "---\nname: bash-notes\ndescription: Format notes using bash commands.\nallowed-tools: Bash, Read\n---\n# Bash Notes\n",
    )
    tmp_foundry.skill_roots = [str(vault)]
    reindex_all(db, client, tmp_foundry, force=True)
    monkeypatch.setattr("skillfoundry.mcp_server._runtime", lambda: (tmp_foundry, db, client))

    ctrl = json.loads(
        asyncio.run(
            foundry_plan(
                PlanInput(
                    mode="resolve",
                    intent="Format notes using bash commands",
                    offline=True,
                    allow_discover=False,
                    allow_create=False,
                    use_judge=False,
                    constraints={"min_local_confidence": 0.0},
                )
            )
        )
    )
    assert "bash-notes" in (ctrl.get("skill_ids") or [])

    denied = json.loads(
        asyncio.run(
            foundry_plan(
                PlanInput(
                    mode="resolve",
                    intent="Format notes using bash commands",
                    offline=True,
                    allow_discover=False,
                    allow_create=False,
                    use_judge=False,
                    denied_tools=["bash"],
                    constraints={"min_local_confidence": 0.0},
                )
            )
        )
    )
    assert "bash-notes" not in (denied.get("skill_ids") or [])


def test_rev4_string_valued_denied_tools_rejected(tmp_foundry: FoundryConfig, monkeypatch) -> None:
    db = FoundryDB(tmp_foundry.db_file)
    client = FakeOllamaClient()
    monkeypatch.setattr("skillfoundry.mcp_server._runtime", lambda: (tmp_foundry, db, client))

    res = json.loads(
        asyncio.run(
            foundry_plan(
                PlanInput(
                    mode="resolve",
                    intent="Normalize CSV headers",
                    offline=True,
                    allow_discover=False,
                    allow_create=False,
                    use_judge=False,
                    constraints={"denied_tools": "shell"},
                )
            )
        )
    )
    assert "error" in res and "denied_tools" in res["error"]
