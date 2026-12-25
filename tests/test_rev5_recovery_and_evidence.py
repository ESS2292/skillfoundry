"""Revision 5 recovery and evidence semantics regressions."""
from __future__ import annotations

import subprocess
from pathlib import Path

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.promoter import _git_head_oid, _restore_checkpoint_scoped, ensure_vault_git_repo
from skillfoundry.validation import validate_skill_package


def test_operation_scoped_recovery_preserves_unrelated_edits(tmp_path: Path) -> None:
    """_restore_checkpoint_scoped must restore only the target skill without wiping unrelated staged, unstaged, or untracked edits."""
    vault = tmp_path / "vault"
    vault.mkdir()
    ensure_vault_git_repo(vault)

    target = vault / "target-skill" / "SKILL.md"
    target.parent.mkdir()
    target.write_text("# Target v1\n", encoding="utf-8")
    other = vault / "other-skill" / "SKILL.md"
    other.parent.mkdir()
    other.write_text("# Other v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(vault), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(vault), check=True, capture_output=True)
    checkpoint_oid = _git_head_oid(vault)

    # Simulate unrelated user work: unstaged edit, staged file, and untracked file
    other.write_text("# Other user edit (unstaged)\n", encoding="utf-8")
    staged_file = vault / "staged-note.txt"
    staged_file.write_text("keep staged\n", encoding="utf-8")
    subprocess.run(["git", "add", "staged-note.txt"], cwd=str(vault), check=True, capture_output=True)
    untracked = vault / "untracked-note.txt"
    untracked.write_text("keep untracked\n", encoding="utf-8")

    # Simulate target skill commit that must be rolled back
    target.write_text("# Target v2 (bad)\n", encoding="utf-8")
    subprocess.run(["git", "add", "target-skill"], cwd=str(vault), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "bad target"], cwd=str(vault), check=True, capture_output=True)
    assert _git_head_oid(vault) != checkpoint_oid

    _restore_checkpoint_scoped(vault, "target-skill", checkpoint_oid)

    assert _git_head_oid(vault) == checkpoint_oid
    assert target.read_text(encoding="utf-8") == "# Target v1\n"
    assert other.read_text(encoding="utf-8") == "# Other user edit (unstaged)\n"
    assert staged_file.read_text(encoding="utf-8") == "keep staged\n"
    assert untracked.read_text(encoding="utf-8") == "keep untracked\n"


def test_validation_sets_scripts_unrun_and_review_pending_flags(
    tmp_foundry: FoundryConfig,
    tmp_path: Path,
) -> None:
    """Static validation with bundled scripts must explicitly mark scripts_unrun=True and review_pending=True."""
    db = FoundryDB(tmp_foundry.db_file)
    pkg = tmp_path / "pkg_scripted"
    (pkg / "scripts").mkdir(parents=True)
    (pkg / "SKILL.md").write_text(
        "---\n"
        "name: scripted-evidence-demo\n"
        "description: Format structured notes and verify markdown output safely.\n"
        "---\n"
        "# Scripted Demo\n\n"
        "## When to use\n"
        "Use when formatting notes. Do not use for arbitrary shell execution.\n\n"
        "## Steps\n"
        "1. Parse headings and lists.\n"
        "2. Normalize spacing.\n"
        "3. Verify output.\n",
        encoding="utf-8",
    )
    (pkg / "scripts" / "helper.py").write_text("print('hi')\n", encoding="utf-8")

    rep = validate_skill_package(db, tmp_foundry, pkg, target_type="package", run_behavioral=False)
    assert rep.scripts_unrun is True
    assert rep.review_pending is True

    # Contrast: script-free package has scripts_unrun=False and review_pending=False
    pkg_plain = tmp_path / "pkg_plain"
    pkg_plain.mkdir(parents=True)
    (pkg_plain / "SKILL.md").write_text(
        "---\n"
        "name: plain-evidence-demo\n"
        "description: Format structured notes and verify markdown output safely.\n"
        "---\n"
        "# Plain Demo\n\n"
        "## When to use\n"
        "Use when formatting notes. Do not use for arbitrary shell execution.\n\n"
        "## Steps\n"
        "1. Parse headings and lists.\n"
        "2. Normalize spacing.\n"
        "3. Verify output.\n",
        encoding="utf-8",
    )
    rep_plain = validate_skill_package(db, tmp_foundry, pkg_plain, target_type="package", run_behavioral=False)
    assert rep_plain.scripts_unrun is False
    assert rep_plain.review_pending is False


def test_human_approval_token_gate_blocks_missing_and_mismatched_tokens(
    tmp_foundry: FoundryConfig,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """When SKILLFOUNDRY_REQUIRE_APPROVAL_TOKEN=1, promotion requires an exact HMAC-SHA256 token bound to (op, skill, sha)."""
    import hashlib
    import hmac
    import pytest
    from skillfoundry.acquisition import acquire_candidate
    from skillfoundry.promoter import adopt_staged_skill
    from tests.conftest import FakeOllamaClient

    db = FoundryDB(tmp_foundry.db_file)
    vault = tmp_foundry.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    tmp_foundry.skill_roots = [str(vault)]
    fake = FakeOllamaClient()

    pkg = tmp_path / "hmac_pkg"
    pkg.mkdir()
    (pkg / "SKILL.md").write_text(
        "---\nname: hmac-gated-skill\ndescription: Safely test out-of-band approval token.\n---\n# HMAC Gated\n",
        encoding="utf-8",
    )
    (pkg / "LICENSE").write_text("MIT License\nPermission is hereby granted.", encoding="utf-8")

    staged = acquire_candidate(db, tmp_foundry, "cand-hmac-1", local_dir=pkg, promote=False, ollama_client=fake)
    db.record_validation_evidence(
        target_name="hmac-gated-skill",
        target_type="acquired_package",
        package_sha256=staged.package_sha256,
        passed=True,
        schema_ok=True,
        security_ok=True,
        portability_ok=True,
        redundancy_ok=True,
        baseline_score=0.0,
        candidate_score=1.0,
        details={"source": "test_hmac"},
    )

    secret = "test-owner-out-of-band-secret"
    monkeypatch.setenv("SKILLFOUNDRY_REQUIRE_APPROVAL_TOKEN", "1")
    monkeypatch.setenv("SKILLFOUNDRY_APPROVAL_SECRET", secret)

    # Missing token -> blocked
    with pytest.raises(PermissionError, match="missing out-of-band"):
        adopt_staged_skill(db, tmp_foundry, skill_name="hmac-gated-skill", run_id=staged.run_id, ollama_client=fake)
    assert not (vault / "hmac-gated-skill").exists()

    # Wrong-op token -> blocked
    wrong_op_tok = hmac.new(
        secret.encode("utf-8"), f"adopt:hmac-gated-skill:{staged.package_sha256}".encode("utf-8"), hashlib.sha256
    ).hexdigest()
    with pytest.raises(PermissionError, match="does not match"):
        adopt_staged_skill(
            db, tmp_foundry, skill_name="hmac-gated-skill", run_id=staged.run_id, ollama_client=fake, approval_token=wrong_op_tok
        )
    assert not (vault / "hmac-gated-skill").exists()

    # Exact matching token -> succeeds once
    good_tok = hmac.new(
        secret.encode("utf-8"), f"promote:hmac-gated-skill:{staged.package_sha256}".encode("utf-8"), hashlib.sha256
    ).hexdigest()
    res = adopt_staged_skill(
        db, tmp_foundry, skill_name="hmac-gated-skill", run_id=staged.run_id, ollama_client=fake, approval_token=good_tok
    )
    assert res["adopted"] is True
    assert (vault / "hmac-gated-skill" / "SKILL.md").exists()


def test_human_approval_token_gate_covers_rollback_and_purge(
    tmp_foundry: FoundryConfig,
    monkeypatch,
) -> None:
    """When SKILLFOUNDRY_REQUIRE_APPROVAL_TOKEN=1, rollback_skill and purge_garbage_skills also require exact HMAC tokens."""
    import hashlib
    import hmac
    import pytest
    from skillfoundry.indexer import reindex_all
    from skillfoundry.promoter import purge_garbage_skills, rollback_skill
    from tests.conftest import FakeOllamaClient, write_skill

    db = FoundryDB(tmp_foundry.db_file)
    vault = tmp_foundry.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    write_skill(vault, "demo-rb", "---\nname: demo-rb\ndescription: Demo skill for rollback gate.\n---\n# Demo\n")
    tmp_foundry.skill_roots = [str(vault)]
    fake = FakeOllamaClient()
    reindex_all(db, fake, tmp_foundry, force=True)

    secret = "test-owner-secret-rb-purge"
    monkeypatch.setenv("SKILLFOUNDRY_REQUIRE_APPROVAL_TOKEN", "1")
    monkeypatch.setenv("SKILLFOUNDRY_APPROVAL_SECRET", secret)

    with pytest.raises(PermissionError, match="missing out-of-band"):
        rollback_skill(db, tmp_foundry, skill_name="demo-rb", target_version=1, confirm=True, ollama_client=fake)

    with pytest.raises(PermissionError, match="missing out-of-band"):
        purge_garbage_skills(db, tmp_foundry, skill_names=["demo-rb"], dry_run=False, force_protected=True, ollama_client=fake)
    assert (vault / "demo-rb" / "SKILL.md").exists()

    del_sha = hashlib.sha256(b"demo-rb").hexdigest()
    good_purge_tok = hmac.new(
        secret.encode("utf-8"), f"purge:demo-rb:{del_sha}".encode("utf-8"), hashlib.sha256
    ).hexdigest()
    res = purge_garbage_skills(
        db,
        tmp_foundry,
        skill_names=["demo-rb"],
        dry_run=False,
        force_protected=True,
        ollama_client=fake,
        approval_token=good_purge_tok,
    )
    assert "demo-rb" in (res.get("deleted") or res.get("purged") or [d["skill"] for d in res.get("results", [])]) or not (vault / "demo-rb").exists()


def test_default_on_approval_gate_blocks_without_env_var(
    tmp_foundry: FoundryConfig,
    monkeypatch,
) -> None:
    """With SKILLFOUNDRY_REQUIRE_APPROVAL_TOKEN completely unset, live writes must fail closed by default."""
    import pytest
    from skillfoundry.indexer import reindex_all
    from skillfoundry.promoter import purge_garbage_skills, rollback_skill
    from tests.conftest import FakeOllamaClient, write_skill

    monkeypatch.delenv("SKILLFOUNDRY_REQUIRE_APPROVAL_TOKEN", raising=False)
    monkeypatch.delenv("SKILLFOUNDRY_APPROVAL_SECRET", raising=False)

    db = FoundryDB(tmp_foundry.db_file)
    vault = tmp_foundry.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    write_skill(vault, "default-on-skill", "---\nname: default-on-skill\ndescription: Default-on gate check.\n---\n# Check\n")
    tmp_foundry.skill_roots = [str(vault)]
    fake = FakeOllamaClient()
    reindex_all(db, fake, tmp_foundry, force=True)

    with pytest.raises(PermissionError, match="SKILLFOUNDRY_APPROVAL_SECRET"):
        rollback_skill(db, tmp_foundry, skill_name="default-on-skill", target_version=1, confirm=True, ollama_client=fake)

    with pytest.raises(PermissionError, match="SKILLFOUNDRY_APPROVAL_SECRET"):
        purge_garbage_skills(db, tmp_foundry, skill_names=["default-on-skill"], dry_run=False, force_protected=True, ollama_client=fake)
    assert (vault / "default-on-skill" / "SKILL.md").exists()
