"""Tests for honest quarantine trust flags and surfacing corrupt operation journals/receipts."""
from __future__ import annotations

from pathlib import Path

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.promoter import list_staged_runs, recover_pending_operations


def test_corrupt_operation_journal_is_surfaced_and_preserved(tmp_foundry: FoundryConfig, capsys) -> None:
    op_dir = tmp_foundry.home_path / ".operations"
    op_dir.mkdir(parents=True, exist_ok=True)
    bad = op_dir / "op-corrupt.json"
    bad.write_text("{not valid json", encoding="utf-8")

    db = FoundryDB(tmp_foundry.db_file)
    recovered = recover_pending_operations(db, tmp_foundry)
    err = capsys.readouterr().err

    assert bad.exists(), "Corrupt journal evidence must never be discarded"
    assert any(r["op_id"] == "op-corrupt" and r["outcome"] == "corrupt_journal" for r in recovered)
    assert "unreadable operation journal op-corrupt.json" in err


def test_corrupt_staging_manifest_and_receipts_warn(tmp_foundry: FoundryConfig, capsys) -> None:
    bad_dir = tmp_foundry.staging_path / "run-bad"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "manifest.json").write_text("{bad", encoding="utf-8")

    ok_dir = tmp_foundry.staging_path / "run-ok"
    ok_dir.mkdir(parents=True, exist_ok=True)
    (ok_dir / "manifest.json").write_text(
        '{"schema": "skillfoundry-staging", "run_id": "run-ok", "kind": "evolve", "skills": []}',
        encoding="utf-8",
    )
    (ok_dir / "adopted.json").write_text("{bad", encoding="utf-8")

    runs = list_staged_runs(tmp_foundry)
    err = capsys.readouterr().err

    assert len(runs) == 1
    assert runs[0]["run_id"] == "run-ok"
    assert "corrupt staging manifest" in err
    assert "corrupt adopted receipt" in err
