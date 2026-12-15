"""Phase E Extraction tests: secret redaction, repeated-lesson dedupe, merge with existing skill, validation reuse."""
from __future__ import annotations

from pathlib import Path

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.extraction import extract_lesson, redact_sensitive_text
from skillfoundry.indexer import reindex_all
from skillfoundry.promoter import ensure_vault_git_repo
from tests.conftest import FakeOllamaClient, write_skill


def _setup(cfg: FoundryConfig) -> tuple[FoundryDB, FakeOllamaClient]:
    vault = cfg.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    cfg.skill_roots = [str(vault)]
    return FoundryDB(cfg.db_file), FakeOllamaClient()


def test_extraction_redacts_secrets_paths_emails_and_validates_new_staged_skill(tmp_foundry: FoundryConfig) -> None:
    db, fake = _setup(tmp_foundry)

    noisy_notes = (
        "1. Export data from C:\\Users\\devuser\\private-repo\\db.sqlite using Bearer eyJhbGciOiJIUzI1NiJ9.secret.sig.\n"
        "2. Authenticate with api_key=sk-live-99887766554433221100 and notify devuser@example.com on 10.0.0.42.\n"
        "3. Verify row counts match before closing transaction.\n"
    )
    res1 = extract_lesson(
        db,
        fake,
        tmp_foundry,
        intent="safely export sqlite snapshots with row verification",
        transcript_or_notes=noisy_notes,
        harness="claude-code",
        skill_name="sqlite-snapshot-exporter",
    )
    assert res1.status == "STAGED_NEW"
    assert res1.validation_passed is True
    assert res1.is_new_lesson is True
    assert {"api_key", "bearer_token", "email", "private_ip", "windows_path"} <= set(res1.redactions)

    # Verify staged SKILL.md contains ZERO sensitive data
    staged_md = Path(res1.staging_dir) / "packages" / "sqlite-snapshot-exporter" / "SKILL.md"
    staged_text = staged_md.read_text(encoding="utf-8")
    assert "sk-live" not in staged_text
    assert "C:\\Users\\devuser" not in staged_text
    assert "devuser@example.com" not in staged_text
    assert "10.0.0.42" not in staged_text

    # Repeating the exact same lesson MUST NOT produce a duplicate skill!
    res2 = extract_lesson(
        db,
        fake,
        tmp_foundry,
        intent="safely export sqlite snapshots with row verification",
        transcript_or_notes=noisy_notes,
        harness="codex",
        skill_name="sqlite-snapshot-exporter",
    )
    assert res2.status == "DEDUPED_LESSON"
    assert res2.is_new_lesson is False
    assert res2.occurrences == 2


def test_extraction_merges_with_existing_vault_skill_instead_of_duplicating(tmp_foundry: FoundryConfig) -> None:
    db, fake = _setup(tmp_foundry)
    write_skill(
        tmp_foundry.vault_path,
        "prisma-migrations",
        "---\nname: prisma-migrations\ndescription: Run safe Prisma database migrations and shadow DB checks\n---\n# Prisma\n1. Run prisma migrate deploy.\n",
    )
    reindex_all(db, fake, tmp_foundry)

    res = extract_lesson(
        db,
        fake,
        tmp_foundry,
        intent="Run safe Prisma database migrations and shadow DB checks",
        transcript_or_notes="1. Always run prisma migrate status before deploy.\n2. Verify shadow DB diff.\n",
        harness="kiro",
        skill_name="prisma-migrations",
    )
    assert res.status == "MERGED_EXISTING"
    assert res.matched_skill == "prisma-migrations"
    # Verify evidence landed in Golden Anchor Pool + outcome_log with harness tag
    anchors = db.get_golden_anchors("prisma-migrations")
    assert len(anchors) == 1
    outcomes = db.get_outcomes_for_skill("prisma-migrations")
    assert outcomes[0]["harness"] == "kiro"


def test_redact_sensitive_text_helper() -> None:
    clean, flags = redact_sensitive_text("token=ghp_abcdefghijklmnopqrstuvwxyz123456 at /home/alice/.ssh/id_rsa")
    assert "ghp_" not in clean
    assert "/home/alice" not in clean
    assert "api_key" in flags and "unix_home_path" in flags
