"""Cross-Harness State Sync, Active-Version Lockfiles, Passive Hooks, and Non-Destructive MCP Config Health Checks."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.semver_docs import extract_skill_semver
from skillfoundry.v3.flags import compute_catalog_sha, compute_policy_sha
from skillfoundry.v3.identity import compute_dir_digests
from skillfoundry.v3.migrate import backfill_v2_registry
from skillfoundry.v3.store import V3Store

_LEGACY_LIBRARIAN_RE = re.compile(r"(?i)\bskill[-_]?librarian\b")
_SKILLFOUNDRY_RE = re.compile(r"(?i)\bskillfoundry\b")


def default_mcp_config_candidates() -> List[Dict[str, str]]:
    """Well-known MCP client configuration locations for read-only health auditing (never auto-overwritten)."""
    home = Path.home()
    return [
        {"client": "antigravity", "path": str(home / ".gemini" / "antigravity" / "mcp_config.json")},
        {"client": "claude-code", "path": str(home / ".claude.json")},
        {"client": "claude-desktop", "path": str(home / ".claude" / "settings.json")},
        {"client": "codex", "path": str(home / ".codex" / "config.toml")},
        {"client": "kiro", "path": str(home / ".kiro" / "settings" / "mcp.json")},
    ]


def build_lockfile_payload(db: FoundryDB, store: V3Store, cfg: FoundryConfig) -> Dict[str, Any]:
    """Build deterministic active-version lockfile payload over all active skills."""
    backfill_v2_registry(db, cfg)
    active_catalog = store.get_active_catalog()
    skills_by_name = {s["name"]: s for s in db.list_all_skills(include_embeddings=False)}
    policy_sha = compute_policy_sha(cfg)
    catalog_sha = compute_catalog_sha(active_catalog)

    entries: List[Dict[str, Any]] = []
    for crec in sorted(active_catalog, key=lambda r: str(r["skill"])):
        sname = str(crec["skill"])
        srow = skills_by_name.get(sname) or {}
        cpath = Path(str(srow.get("canonical_path") or crec.get("object_ref") or ""))
        if cpath.is_file():
            raw_text = cpath.read_text(encoding="utf-8", errors="replace")
            pkg_sha, entry_sha, _ = compute_dir_digests(cpath.parent)
            semver_str = str(extract_skill_semver(raw_text, fallback_int_version=int(crec["version"])))
        else:
            pkg_sha = str(crec["package_sha"])
            entry_sha = str(crec["entry_sha"])
            semver_str = f"{int(crec['version'])}.0.0"

        entries.append(
            {
                "skill": sname,
                "version": int(crec["version"]),
                "semver": semver_str,
                "package_sha256": pkg_sha,
                "entry_sha256": entry_sha,
                "license": str((crec.get("manifest") or {}).get("license") or "UNKNOWN"),
                "canonical_path": str(cpath),
            }
        )

    return {
        "schema": "skillfoundry-lockfile",
        "schema_version": 1,
        "generated_at": time.time(),
        "policy_sha": policy_sha,
        "catalog_sha": catalog_sha,
        "skill_count": len(entries),
        "skills": entries,
    }


def generate_lockfile(
    db: FoundryDB,
    store: V3Store,
    cfg: FoundryConfig,
    *,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Write deterministic SkillFoundry active-version lockfile cleanly via atomic replace."""
    target = Path(output_path) if output_path else (cfg.home_path / "skillfoundry.lock.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = build_lockfile_payload(db, store, cfg)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return {
        "lockfile": str(target),
        "skill_count": payload["skill_count"],
        "catalog_sha": payload["catalog_sha"],
        "policy_sha": payload["policy_sha"],
    }


def verify_lockfile(
    db: FoundryDB,
    store: V3Store,
    cfg: FoundryConfig,
    *,
    lockfile_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compare live active SkillFoundry vault/DB state against a lockfile without mutating anything."""
    target = Path(lockfile_path) if lockfile_path else (cfg.home_path / "skillfoundry.lock.json")
    if not target.is_file():
        return {
            "ok": False,
            "lockfile": str(target),
            "error": "lockfile_not_found",
            "added": [],
            "removed": [],
            "drifted": [],
        }

    locked = json.loads(target.read_text(encoding="utf-8-sig"))
    current = build_lockfile_payload(db, store, cfg)

    locked_map = {str(s["skill"]): s for s in (locked.get("skills") or [])}
    current_map = {str(s["skill"]): s for s in (current.get("skills") or [])}

    added = sorted(set(current_map) - set(locked_map))
    removed = sorted(set(locked_map) - set(current_map))
    drifted: List[Dict[str, Any]] = []
    for sname in sorted(set(locked_map) & set(current_map)):
        lrec = locked_map[sname]
        crec = current_map[sname]
        if (
            int(lrec.get("version", 0)) != int(crec.get("version", 0))
            or str(lrec.get("package_sha256", "")) != str(crec.get("package_sha256", ""))
            or str(lrec.get("semver", "")) != str(crec.get("semver", ""))
        ):
            drifted.append(
                {
                    "skill": sname,
                    "locked_version": lrec.get("version"),
                    "current_version": crec.get("version"),
                    "locked_semver": lrec.get("semver"),
                    "current_semver": crec.get("semver"),
                    "locked_sha": str(lrec.get("package_sha256", ""))[:12],
                    "current_sha": str(crec.get("package_sha256", ""))[:12],
                }
            )

    catalog_match = str(locked.get("catalog_sha")) == str(current.get("catalog_sha"))
    policy_match = str(locked.get("policy_sha")) == str(current.get("policy_sha"))
    ok = (not added) and (not removed) and (not drifted) and catalog_match

    return {
        "ok": ok,
        "lockfile": str(target),
        "catalog_sha_match": catalog_match,
        "policy_sha_match": policy_match,
        "added": added,
        "removed": removed,
        "drifted": drifted,
        "locked_count": len(locked_map),
        "current_count": len(current_map),
    }


def generate_passive_hooks(
    cfg: FoundryConfig,
    *,
    hooks_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate non-blocking cross-platform passive skill-usage/outcome hook scripts (SkillFoundry-only)."""
    out_dir = Path(hooks_dir) if hooks_dir else (cfg.home_path / "hooks")
    out_dir.mkdir(parents=True, exist_ok=True)

    py_hook = '''#!/usr/bin/env python3
"""Passive non-blocking SkillFoundry usage/outcome reporter for AI coding harness hooks."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Passively log SkillFoundry skill outcome")
    ap.add_argument("--skill", required=True)
    ap.add_argument("--outcome", choices=["worked", "wrong_match", "used_and_failed"], default="worked")
    ap.add_argument("--harness", default="hook")
    ap.add_argument("--intent", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    try:
        from skillfoundry.config import FoundryConfig
        from skillfoundry.db import FoundryDB

        cfg = FoundryConfig.load(Path(args.config) if args.config else None)
        db = FoundryDB(cfg.db_file)
        db.log_outcome(
            skill_name=args.skill,
            outcome=args.outcome,
            note=args.note or None,
            intent=args.intent or None,
            harness=args.harness,
            max_anchors=cfg.golden_anchors_per_skill,
        )
    except Exception:
        # Passive hooks MUST NEVER fail or block the calling agent session
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

    sh_hook = '''#!/usr/bin/env sh
# Passive SkillFoundry harness hook (POSIX) — non-blocking, never alters unrelated settings.
SKILL="${1:-}"
OUTCOME="${2:-worked}"
HARNESS="${3:-posix-hook}"
INTENT="${4:-}"
NOTE="${5:-}"
if [ -z "$SKILL" ]; then
  exit 0
fi
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
python3 "$SCRIPT_DIR/sf_hook_reporter.py" --skill "$SKILL" --outcome "$OUTCOME" --harness "$HARNESS" --intent "$INTENT" --note "$NOTE" >/dev/null 2>&1 || true
exit 0
'''

    ps1_hook = '''# Passive SkillFoundry harness hook (Windows PowerShell) — non-blocking, SkillFoundry-only.
param(
    [string]$Skill = "",
    [ValidateSet("worked", "wrong_match", "used_and_failed")]
    [string]$Outcome = "worked",
    [string]$Harness = "windows-hook",
    [string]$Intent = "",
    [string]$Note = ""
)
if ([string]::IsNullOrWhiteSpace($Skill)) { exit 0 }
try {
    $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    $PyScript = Join-Path $ScriptDir "sf_hook_reporter.py"
    & python $PyScript --skill $Skill --outcome $Outcome --harness $Harness --intent $Intent --note $Note 2>$null | Out-Null
} catch {
    # Never block caller
}
exit 0
'''

    py_path = out_dir / "sf_hook_reporter.py"
    sh_path = out_dir / "sf-passive-hook.sh"
    ps1_path = out_dir / "sf-passive-hook.ps1"

    py_path.write_text(py_hook, encoding="utf-8", newline="\n")
    sh_path.write_text(sh_hook, encoding="utf-8", newline="\n")
    ps1_path.write_text(ps1_hook, encoding="utf-8", newline="\n")

    return {
        "hooks_dir": str(out_dir),
        "files": [str(py_path), str(sh_path), str(ps1_path)],
    }


def _audit_single_mcp_config(client_name: str, cfg_path: Path) -> Dict[str, Any]:
    """Strictly read-only health check on a single JSON or TOML MCP client config file."""
    if not cfg_path.is_file():
        return {
            "client": client_name,
            "path": str(cfg_path),
            "exists": False,
            "status": "not_found",
            "has_skillfoundry": False,
            "stale_legacy_entries": [],
            "issues": [],
        }

    raw = cfg_path.read_text(encoding="utf-8-sig", errors="replace")
    stale_entries: List[str] = []
    issues: List[str] = []
    has_sf = False
    command_info: Optional[str] = None

    if cfg_path.suffix.lower() == ".json":
        try:
            doc = json.loads(raw)
        except Exception as exc:
            return {
                "client": client_name,
                "path": str(cfg_path),
                "exists": True,
                "status": "parse_error",
                "has_skillfoundry": False,
                "stale_legacy_entries": [],
                "issues": [f"Invalid JSON: {exc}"],
            }
        servers = doc.get("mcpServers") or doc.get("mcp_servers") or {}
        if isinstance(servers, dict):
            for key, entry in servers.items():
                if _LEGACY_LIBRARIAN_RE.search(str(key)):
                    stale_entries.append(str(key))
                elif isinstance(entry, dict) and _LEGACY_LIBRARIAN_RE.search(json.dumps(entry)):
                    stale_entries.append(str(key))
                if _SKILLFOUNDRY_RE.search(str(key)):
                    has_sf = True
                    if isinstance(entry, dict):
                        cmd = str(entry.get("command") or "")
                        args = entry.get("args") or []
                        command_info = f"{cmd} {' '.join(str(a) for a in args)}".strip()
                        if cmd and (Path(cmd).is_absolute() and not Path(cmd).exists()):
                            issues.append(f"Configured skillfoundry executable does not exist: {cmd}")
                        if "skillfoundry.mcp_server" not in " ".join(str(a) for a in args) and "skillfoundry-mcp" not in cmd:
                            issues.append("skillfoundry entry does not invoke skillfoundry.mcp_server or skillfoundry-mcp")
        # Also scan raw text in case nested keys reference skill-librarian
        if not stale_entries and _LEGACY_LIBRARIAN_RE.search(raw):
            stale_entries.append("legacy_reference_in_file")
    else:
        # TOML or plain text config (e.g. ~/.codex/config.toml)
        if re.search(r"(?im)^\s*\[mcp_servers\.skillfoundry\]", raw) or _SKILLFOUNDRY_RE.search(raw):
            has_sf = True
        for m in re.finditer(r"(?im)^\s*\[(?:mcp_servers\.)?([^\]]*skill[-_]?librarian[^\]]*)\]", raw):
            stale_entries.append(m.group(1).strip())
        if not stale_entries and _LEGACY_LIBRARIAN_RE.search(raw):
            stale_entries.append("legacy_skill_librarian_reference")

    if stale_entries:
        issues.append(
            f"Stale legacy skill-librarian entry detected ({', '.join(stale_entries)}). "
            "Remove it manually or replace with skillfoundry — SkillFoundry never destructively overwrites client configs."
        )

    if not has_sf:
        status = "missing_skillfoundry" if not stale_entries else "legacy_stale_found"
    elif stale_entries or issues:
        status = "warning"
    else:
        status = "healthy"

    return {
        "client": client_name,
        "path": str(cfg_path),
        "exists": True,
        "status": status,
        "has_skillfoundry": has_sf,
        "command": command_info,
        "stale_legacy_entries": stale_entries,
        "issues": issues,
    }


def audit_mcp_client_configs(
    config_paths: Optional[Sequence[Path]] = None,
) -> Dict[str, Any]:
    """Read-only health check across MCP client configs; flags stale skill-librarian entries without modifying files."""
    checks: List[Dict[str, Any]] = []
    if config_paths:
        for p in config_paths:
            cp = Path(p)
            checks.append(_audit_single_mcp_config(cp.stem, cp))
    else:
        for item in default_mcp_config_candidates():
            checks.append(_audit_single_mcp_config(item["client"], Path(item["path"])))

    stale_total = sum(len(c["stale_legacy_entries"]) for c in checks)
    healthy = sum(1 for c in checks if c["status"] == "healthy")
    warnings = sum(1 for c in checks if c["status"] in ("warning", "legacy_stale_found", "parse_error"))
    return {
        "configs_checked": len(checks),
        "healthy_count": healthy,
        "warning_count": warnings,
        "stale_legacy_count": stale_total,
        "non_destructive": True,
        "results": checks,
    }


def sync_harnesses(
    db: FoundryDB,
    store: V3Store,
    cfg: FoundryConfig,
    *,
    lockfile_path: Optional[Path] = None,
    hooks_dir: Optional[Path] = None,
    config_paths: Optional[Sequence[Path]] = None,
    verify_only: bool = False,
) -> Dict[str, Any]:
    """Generate/verify active-version lockfile, generate passive hooks, and audit MCP client configs."""
    if verify_only:
        lock_res = verify_lockfile(db, store, cfg, lockfile_path=lockfile_path)
        hooks_res: Optional[Dict[str, Any]] = None
    else:
        lock_gen = generate_lockfile(db, store, cfg, output_path=lockfile_path)
        lock_ver = verify_lockfile(db, store, cfg, lockfile_path=Path(lock_gen["lockfile"]))
        lock_res = {**lock_gen, "verification": lock_ver}
        hooks_res = generate_passive_hooks(cfg, hooks_dir=hooks_dir)

    mcp_audit = audit_mcp_client_configs(config_paths=config_paths)
    return {
        "verify_only": verify_only,
        "lockfile": lock_res,
        "hooks": hooks_res,
        "mcp_health": mcp_audit,
    }
