"""Tests for non-destructive Vault migration, backup, and Pinned Core trimming."""
from __future__ import annotations

from pathlib import Path

from skillfoundry.config import FoundryConfig
from skillfoundry.migrator import migrate_to_vault
from tests.conftest import write_skill


def test_migrate_dry_run_then_apply_preserves_claude_canonical_and_creates_backup(
    tmp_foundry: FoundryConfig,
) -> None:
    claude = Path(tmp_foundry.skill_roots[0])
    agents = Path(tmp_foundry.skill_roots[1])

    write_skill(claude, "core-one", "---\nname: core-one\ndescription: Primary core skill\n---\n# Claude Core\n")
    write_skill(agents, "core-one", "---\nname: core-one\ndescription: Duplicate in agents\n---\n# Agents Dup\n")
    write_skill(claude, "vault-only", "---\nname: vault-only\ndescription: Moves to vault\n---\n# Vault\n")

    # Dry-run leaves directories untouched
    dry = migrate_to_vault(tmp_foundry, core_skills=["core-one"], agent_dirs_to_trim=[agents], dry_run=True)
    assert dry.dry_run is True
    assert dry.canonical_count == 2
    assert dry.duplicates_skipped == 1
    assert not tmp_foundry.vault_path.exists()

    # Apply consolidates into git-backed Vault, backs up agents dir, and trims agents dir to core + skillfoundry
    applied = migrate_to_vault(tmp_foundry, core_skills=["core-one"], agent_dirs_to_trim=[agents], dry_run=False)
    assert applied.dry_run is False
    assert applied.canonical_count == 2
    assert (tmp_foundry.vault_path / "core-one" / "SKILL.md").exists()
    assert "# Claude Core" in (tmp_foundry.vault_path / "core-one" / "SKILL.md").read_text(encoding="utf-8")
    assert (tmp_foundry.vault_path / "vault-only" / "SKILL.md").exists()
    assert (tmp_foundry.vault_path / ".git").exists()
    assert applied.backup_dir and Path(applied.backup_dir).exists()

    # Trimmed agents dir now holds ONLY core-one and skillfoundry
    remaining = sorted(p.name for p in agents.iterdir() if p.is_dir())
    assert remaining == ["core-one", "skillfoundry"]
