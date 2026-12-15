"""Non-destructive Vault migration and Pinned Core management (Windows-safe)."""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from skillfoundry.config import FoundryConfig
from skillfoundry.indexer import scan_skills
from skillfoundry.promoter import ensure_vault_git_repo

PLUGIN_SKILL_SRC = Path(__file__).resolve().parent.parent / "plugin" / "skills" / "skillfoundry"


@dataclass
class MigrationReport:
    dry_run: bool
    canonical_count: int
    duplicates_skipped: int
    vault_dir: str
    backup_dir: Optional[str] = None
    pinned_core: List[str] = field(default_factory=list)
    synced_agent_dirs: List[str] = field(default_factory=list)
    vault_commit: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def migrate_to_vault(
    cfg: FoundryConfig,
    *,
    core_skills: Sequence[str] = (),
    agent_dirs_to_trim: Sequence[Path] = (),
    dry_run: bool = True,
) -> MigrationReport:
    """Safely consolidate skill roots (priority order: .claude/skills first) into ~/.skillfoundry/vault.

    When dry_run=True (default), reports exact counts without modifying any directory.
    When dry_run=False:
      1. Copies canonical deduplicated skill folders into vault_dir (never deletes originals before backup).
      2. Initializes git in vault_dir and creates a clean baseline commit.
      3. Copies full backups of any agent_dirs_to_trim into backups_dir/<timestamp>/.
      4. Replaces trimmed agent dirs with ONLY `skillfoundry` + requested `core_skills`.
      5. Updates config.json `skill_roots` to point at `[vault_dir]`.
    """
    scan = scan_skills(cfg.resolved_skill_roots, exclude_dirs=cfg.exclude_dirs)
    core_set = {c.strip() for c in core_skills if c.strip()}
    vault = cfg.vault_path

    if dry_run:
        return MigrationReport(
            dry_run=True,
            canonical_count=len(scan.canonical),
            duplicates_skipped=len(scan.duplicates),
            vault_dir=str(vault),
            pinned_core=sorted(core_set | {"skillfoundry"}),
            synced_agent_dirs=[str(p) for p in agent_dirs_to_trim],
        )

    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)

    # 1. Copy every canonical skill folder into Vault
    copied_folders: Dict[str, Path] = {}
    for name, parsed in scan.canonical.items():
        src_folder = parsed.path.parent
        dest_folder = vault / src_folder.name
        # Avoid folder-name collision if two distinct names share folder basename
        if dest_folder.exists() and dest_folder.resolve() != src_folder.resolve():
            dest_folder = vault / name
        if src_folder.resolve() != dest_folder.resolve():
            shutil.copytree(src_folder, dest_folder, dirs_exist_ok=True)
        copied_folders[name] = dest_folder

    # 2. Baseline git commit in Vault
    commit_sha: Optional[str] = None
    try:
        subprocess.run(["git", "add", "."], cwd=str(vault), check=True, capture_output=True)
        res = subprocess.run(
            ["git", "commit", "-m", f"init: migrated {len(scan.canonical)} canonical skills to vault"],
            cwd=str(vault),
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            rev = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(vault),
                capture_output=True,
                text=True,
            )
            commit_sha = rev.stdout.strip()
    except Exception:
        commit_sha = None

    # 3. Backup and trim requested active agent skill directories to Pinned Core + skillfoundry
    backup_root: Optional[Path] = None
    synced: List[str] = []
    if agent_dirs_to_trim:
        ts = time.strftime("%Y%m%d-%H%M%S")
        backup_root = cfg.backups_path / f"pre-migrate-{ts}"
        backup_root.mkdir(parents=True, exist_ok=True)

        for idx, agent_dir in enumerate(agent_dirs_to_trim):
            if not agent_dir.exists():
                continue
            b_dest = backup_root / f"root_{idx}_{agent_dir.parent.name}_{agent_dir.name}"
            shutil.copytree(agent_dir, b_dest, symlinks=True, dirs_exist_ok=True)

            # Clear non-core skill folders safely (handling Windows junctions, symlinks, and read-only files)
            def _handle_readonly(func, path_str, _exc):
                try:
                    os.chmod(path_str, stat.S_IWRITE)
                    func(path_str)
                except OSError:
                    pass

            for child in list(agent_dir.iterdir()):
                if child.is_symlink() or (hasattr(child, "is_junction") and child.is_junction()):
                    child.unlink()
                elif child.is_dir():
                    if sys.version_info >= (3, 12):
                        shutil.rmtree(child, onexc=_handle_readonly)
                    else:
                        shutil.rmtree(child, onerror=_handle_readonly)
                else:
                    child.unlink()

            # Install front-door skillfoundry skill
            if PLUGIN_SKILL_SRC.exists():
                shutil.copytree(PLUGIN_SKILL_SRC, agent_dir / "skillfoundry", dirs_exist_ok=True)

            # Install Pinned Core skills from Vault
            for cname in sorted(core_set):
                src = copied_folders.get(cname)
                if src and src.exists():
                    shutil.copytree(src, agent_dir / src.name, dirs_exist_ok=True)
            synced.append(str(agent_dir))

    # 4. Update config to point at Vault as canonical source
    cfg.skill_roots = [str(vault)]
    cfg.save()

    return MigrationReport(
        dry_run=False,
        canonical_count=len(scan.canonical),
        duplicates_skipped=len(scan.duplicates),
        vault_dir=str(vault),
        backup_dir=str(backup_root) if backup_root else None,
        pinned_core=sorted(core_set | {"skillfoundry"}),
        synced_agent_dirs=synced,
        vault_commit=commit_sha,
    )
