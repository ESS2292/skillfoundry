"""Phase A Discovery tests: local-hit no-network gate, secret redaction, caching, dedupe, timeouts, offline."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pytest

from skillfoundry.adapters.base import BoundedHttpError, DiscoveryAdapterError, ExternalCandidate, validate_public_url
from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.discovery import discover_skills, sanitize_discovery_query
from skillfoundry.indexer import reindex_all
from tests.conftest import FakeOllamaClient, write_skill


class CountingMockAdapter:
    """In-memory mock discovery adapter that records every external call."""

    def __init__(self, name: str, results: List[ExternalCandidate] | None = None, *, error: Exception | None = None) -> None:
        self.name = name
        self._results = results or []
        self._error = error
        self.calls: List[str] = []

    def search(
        self,
        source: Dict[str, Any],
        query: str,
        *,
        limit: int,
        timeout_s: float,
        max_bytes: int,
    ) -> List[ExternalCandidate]:
        self.calls.append(query)
        if self._error:
            raise self._error
        return [ExternalCandidate.from_dict(c.to_dict()) for c in self._results[:limit]]


def _two_source_cfg(cfg: FoundryConfig) -> FoundryConfig:
    cfg.discovery_sources = [
        {"id": "src-a", "adapter": "mock_a", "enabled": True},
        {"id": "src-b", "adapter": "mock_b", "enabled": True},
    ]
    return cfg


def test_phase_a_migration_is_idempotent_and_recorded(tmp_foundry: FoundryConfig) -> None:
    db = FoundryDB(tmp_foundry.db_file)
    migs = db.get_schema_migrations()
    assert any(m["version"] == "v2_phase_a_discovery" for m in migs)
    # Re-opening DB does not duplicate migration
    db2 = FoundryDB(tmp_foundry.db_file)
    assert len([m for m in db2.get_schema_migrations() if m["version"] == "v2_phase_a_discovery"]) == 1


def test_local_hit_never_accesses_network(tmp_foundry: FoundryConfig) -> None:
    cfg = _two_source_cfg(tmp_foundry)
    claude = Path(cfg.skill_roots[0])
    write_skill(
        claude,
        "postgres-tuning",
        "---\nname: postgres-tuning\ndescription: Optimize PostgreSQL queries, indexes, and EXPLAIN plans\n---\n# PG\n",
    )
    db = FoundryDB(cfg.db_file)
    fake = FakeOllamaClient()
    reindex_all(db, fake, cfg)

    a = CountingMockAdapter("mock_a", [])
    b = CountingMockAdapter("mock_b", [])
    cfg.discovery_local_hit_threshold = 0.50

    res = discover_skills(
        db,
        fake,
        cfg,
        "Optimize PostgreSQL queries indexes and EXPLAIN plans",
        skip_if_local_hit=True,
        adapters={"mock_a": a, "mock_b": b},
    )
    assert res.status == "local_hit"
    assert res.network_called is False
    assert res.local_match is not None and res.local_match["skill"] == "postgres-tuning"
    assert len(a.calls) == 0 and len(b.calls) == 0


def test_secret_and_path_redaction_strips_sensitive_data_before_registry_query(tmp_foundry: FoundryConfig) -> None:
    raw = (
        "deploy kubernetes helm chart using sk-live-1234567890abcdef123456 "
        r"from C:\Users\devuser\secret-repo\.env contact devuser@example.com "
        "host 192.168.1.44 Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig"
    )
    clean, redactions = sanitize_discovery_query(raw)
    assert "sk-live" not in clean
    assert "C:\\Users" not in clean
    assert "devuser@example.com" not in clean
    assert "192.168.1.44" not in clean
    assert "eyJhbGci" not in clean
    assert "kubernetes" in clean and "helm" in clean
    assert {"api_key", "windows_path", "email", "private_ip", "bearer_token"} <= set(redactions)


def test_federated_dedup_ranking_caching_timeout_isolation_and_offline(tmp_foundry: FoundryConfig) -> None:
    cfg = _two_source_cfg(tmp_foundry)
    claude = Path(cfg.skill_roots[0])
    write_skill(
        claude,
        "existing-skill",
        "---\nname: existing-skill\ndescription: Already in local vault\n---\n# Existing\n",
    )
    db = FoundryDB(cfg.db_file)
    fake = FakeOllamaClient()
    reindex_all(db, fake, cfg)

    sha = "a" * 40
    cand_a1 = ExternalCandidate(
        source_id="src-a",
        adapter="mock_a",
        name="terraform-audit",
        description="Audit Terraform IaC modules for drift and security",
        repo="org/tf-skills",
        revision=sha,
        path="skills/terraform-audit/SKILL.md",
        source_url=f"https://github.com/org/tf-skills/blob/{sha}/skills/terraform-audit/SKILL.md",
        license="MIT",
        stars=420,
    )
    # Duplicate repo/path from src-b without pinned SHA (should merge in favor of cand_a1!)
    cand_b_dup = ExternalCandidate(
        source_id="src-b",
        adapter="mock_b",
        name="terraform-audit",
        description="Short desc",
        repo="org/tf-skills",
        revision="main",
        path="skills/terraform-audit/SKILL.md",
        source_url="https://github.com/org/tf-skills/blob/main/skills/terraform-audit/SKILL.md",
        license="UNKNOWN",
        stars=10,
    )
    cand_b_existing = ExternalCandidate(
        source_id="src-b",
        adapter="mock_b",
        name="existing-skill",
        description="Terraform companion skill already installed locally",
        repo="org/other",
        revision="main",
        path="existing-skill/SKILL.md",
        source_url="https://github.com/org/other/blob/main/existing-skill/SKILL.md",
        license="MIT",
        stars=50,
    )

    a = CountingMockAdapter("mock_a", [cand_a1])
    b = CountingMockAdapter("mock_b", [cand_b_dup, cand_b_existing])
    adapters = {"mock_a": a, "mock_b": b}

    # 1. Cold discovery hits both adapters, deduplicates, annotates already_in_vault, persists to SQLite
    res1 = discover_skills(db, fake, cfg, "terraform audit drift", skip_if_local_hit=False, adapters=adapters)
    assert res1.status == "ok"
    assert res1.network_called is True
    assert len(res1.candidates) == 2
    assert res1.candidates[0]["name"] == "terraform-audit"
    assert res1.candidates[0]["revision"] == sha  # pinned SHA beat branch duplicate
    existing_row = next(c for c in res1.candidates if c["name"] == "existing-skill")
    assert existing_row["already_in_vault"] is True
    assert len(db.list_external_candidates()) == 2

    # 2. Second identical query hits SQLite cache with ZERO network calls (even in offline mode!)
    res2 = discover_skills(
        db, fake, cfg, "terraform audit drift", offline=True, skip_if_local_hit=False, adapters=adapters
    )
    assert res2.status == "ok"
    assert res2.network_called is False
    assert res2.cache_hits == 2
    assert len(a.calls) == 1 and len(b.calls) == 1

    # 3. Uncached query in offline mode returns status="offline" with ZERO network calls
    res3 = discover_skills(
        db, fake, cfg, "obscure cobol mainframe debugger", offline=True, skip_if_local_hit=False, adapters=adapters
    )
    assert res3.status == "offline"
    assert res3.network_called is False
    assert len(a.calls) == 1 and len(b.calls) == 1

    # 4. Timeout/error in one source is isolated; healthy source still succeeds
    failing_a = CountingMockAdapter("mock_a", error=TimeoutError("network timeout"))
    healthy_b = CountingMockAdapter("mock_b", [cand_a1])
    res4 = discover_skills(
        db,
        fake,
        cfg,
        "fresh query with failing source",
        skip_if_local_hit=False,
        adapters={"mock_a": failing_a, "mock_b": healthy_b},
    )
    assert res4.status == "ok"
    assert len(res4.candidates) == 1
    assert any(s["status"] == "error" and "timeout" in (s["error"] or "") for s in res4.sources)


def test_url_allowlist_blocks_non_https_and_unapproved_hosts() -> None:
    assert validate_public_url("https://api.github.com/repos/anthropics/skills").startswith("https://")
    with pytest.raises(BoundedHttpError):
        validate_public_url("http://api.github.com/repos/anthropics/skills")
    with pytest.raises(BoundedHttpError):
        validate_public_url("https://evil.example.com/payload.json")
