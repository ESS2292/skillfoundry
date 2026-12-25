"""Tests for Ollama per-endpoint circuit breaker and automatic missing-vector recovery on reindex."""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import reindex_all
from skillfoundry.ollama_client import OllamaClient, reset_circuit_breaker
from tests.conftest import FakeOllamaClient, write_skill


def test_ollama_circuit_breaker_skips_repeated_outage_timeouts(tmp_foundry: FoundryConfig) -> None:
    tmp_foundry.ollama_host = "http://127.0.0.1:1"
    tmp_foundry.embed_timeout_s = 1.0
    reset_circuit_breaker()

    client = OllamaClient(tmp_foundry)
    try:
        t0 = time.perf_counter()
        with pytest.raises(Exception):
            client.embed("first attempt")
        first_ms = (time.perf_counter() - t0) * 1000.0

        # Second call (even via a fresh client instance) must short-circuit immediately
        client2 = OllamaClient(tmp_foundry)
        t1 = time.perf_counter()
        with pytest.raises(ConnectionError, match="cooldown"):
            client2.embed("second attempt")
        second_ms = (time.perf_counter() - t1) * 1000.0
        client2.close()

        assert second_ms < 25.0, f"Expected fast circuit-breaker skip, got {second_ms:.2f}ms (first={first_ms:.2f}ms)"
    finally:
        client.close()
        reset_circuit_breaker()


def test_reindex_recovers_missing_embeddings_without_force_or_version_bump(tmp_foundry: FoundryConfig) -> None:
    root = Path(tmp_foundry.skill_roots[0])
    write_skill(
        root,
        "csv-normalizer",
        "---\nname: csv-normalizer\ndescription: Normalize CSV headers and validate columns.\n---\n# CSV\n",
    )
    db = FoundryDB(tmp_foundry.db_file)

    class _DownClient:
        def embed_batch(self, texts, **_kw):
            raise ConnectionError("offline")

    # 1. Initial offline index leaves dim == 0
    r1, _ = reindex_all(db, _DownClient(), tmp_foundry)
    assert r1.embed_backend_used == "fts5_only_fallback"
    assert db.get_missing_embedding_names() == {"csv-normalizer"}
    v1 = db.get_skill("csv-normalizer")["version"]

    # 2. Backend recovers: normal reindex (force=False) backfills vector without version bump
    fake = FakeOllamaClient()
    r2, _ = reindex_all(db, fake, tmp_foundry, force=False)
    assert r2.embedded_new_or_changed == 1
    assert db.get_missing_embedding_names() == set()
    assert db.get_skill("csv-normalizer")["version"] == v1

    # 3. Healthy subsequent reindex does zero redundant embedding work
    r3, _ = reindex_all(db, fake, tmp_foundry, force=False)
    assert r3.embedded_new_or_changed == 0
    assert r3.unchanged_skipped == 1
