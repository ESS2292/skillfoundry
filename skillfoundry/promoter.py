"""Review, SHA-256 verified transactional adoption, Vault git commits, auto-reindex, and Pre-Archive Room."""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import parse_skill_file, reindex_all
from skillfoundry.ollama_client import OllamaClient
from skillfoundry.policy import (
    ensure_contained_path,
    scan_file_content,
    validate_relative_package_path,
    validate_safe_skill_name,
)
from skillfoundry.scorer import build_protected_skill_set
from skillfoundry.v3.identity import (
    build_and_validate_manifest,
    canonical_sha256,
    compute_dir_digests,
    parse_markdown_sections,
)
from skillfoundry.v3.operations import JournaledOperationManager
from skillfoundry.v3.store import V3Store

_HARDCODED_ABS_PATH_RE = re.compile(r"(?i)(?:[A-Z]:\\Users\\|/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/)")
_REF_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


@contextmanager
def _vault_write_lock(cfg: FoundryConfig, timeout_s: float = 15.0) -> Iterator[None]:
    """Exclusive cross-process lock file protecting concurrent harness promotions & imports."""
    lock_path = cfg.home_path / ".vault.write.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + timeout_s
    fd: Optional[int] = None
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.write(fd, f"pid={os.getpid()} ts={time.time():.3f}\n".encode("utf-8"))
            break
        except FileExistsError:
            if time.time() >= deadline:
                raise TimeoutError(f"Could not acquire Vault write lock ({lock_path}) within {timeout_s}s")
            time.sleep(0.05)
    try:
        yield
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compute_dir_package_sha256(pkg_dir: Path) -> str:
    entries: List[Tuple[str, bytes]] = []
    for p in pkg_dir.rglob("*"):
        if p.is_file() and not p.is_symlink():
            rel = str(p.relative_to(pkg_dir)).replace("\\", "/")
            entries.append((rel, p.read_bytes()))
    h = hashlib.sha256()
    for rel, data in sorted(entries, key=lambda x: x[0]):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(data)
        h.update(b"\0")
    return h.hexdigest()


def _save_blob(cfg: FoundryConfig, raw_bytes: bytes) -> str:
    sha = hashlib.sha256(raw_bytes).hexdigest()
    blob_dir = cfg.backups_path / "blobs"
    blob_dir.mkdir(parents=True, exist_ok=True)
    blob_path = blob_dir / f"{sha}.blob"
    if not blob_path.exists() or _sha256_file(blob_path) != sha:
        tmp = blob_dir / f".{sha}.tmp.{os.getpid()}"
        tmp.write_bytes(raw_bytes)
        os.replace(tmp, blob_path)
    return sha


def _read_blob(cfg: FoundryConfig, expected_sha: str) -> Optional[bytes]:
    if not expected_sha or len(expected_sha) != 64:
        return None
    blob_path = cfg.backups_path / "blobs" / f"{expected_sha}.blob"
    if not blob_path.is_file():
        return None
    data = blob_path.read_bytes()
    if hashlib.sha256(data).hexdigest() == expected_sha:
        return data
    return None


def _operations_dir(cfg: FoundryConfig) -> Path:
    d = cfg.home_path / ".operations"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_journal(cfg: FoundryConfig, op_id: str, payload: Dict[str, Any]) -> Path:
    d = _operations_dir(cfg)
    jpath = d / f"{op_id}.json"
    tmp = d / f".{op_id}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, jpath)
    return jpath


def _git_head_oid(vault_dir: Path) -> Optional[str]:
    if not (vault_dir / ".git").exists():
        return None
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(vault_dir),
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        return None
    return None


def _invalidate_v3_catalog_cache(db_path: Path) -> None:
    try:
        from skillfoundry.v3.planner import invalidate_catalog_cache

        invalidate_catalog_cache(db_path)
    except Exception:
        pass


def _v3_begin_op(
    db: FoundryDB,
    *,
    op_id: str,
    skill: str,
    kind: str,
    target_sha: str,
    target_version: int,
    journal_ref: str,
    before_sha: Optional[str] = None,
    checkpoint_oid: Optional[str] = None,
    actor: str = "promoter",
    scope: str = "default",
) -> Optional[Tuple[V3Store, JournaledOperationManager]]:
    """Open a journaled sf3_operations row for any live skill mutation."""
    try:
        store = V3Store(db.db_path)
        head = store.get_head(skill)
        base_gen = int(head["generation"]) if head else 0
        mgr = JournaledOperationManager(store)
        mgr.begin(
            op_id=op_id,
            skill=skill,
            scope=scope,
            actor=actor,
            kind=kind,
            key=op_id,
            input_sha=canonical_sha256({"op_id": op_id, "skill": skill, "kind": kind, "target_sha": target_sha}),
            target_sha=target_sha,
            base_generation=base_gen,
            target_version=max(1, int(target_version)),
            journal_ref=journal_ref,
            before_sha=before_sha,
            checkpoint_oid=checkpoint_oid,
        )
        return store, mgr
    except Exception:
        return None


def _v3_complete_op_with_revision(
    v3_ctx: Optional[Tuple[V3Store, JournaledOperationManager]],
    *,
    op_id: str,
    skill: str,
    version: int,
    pkg_dir: Path,
    state: str = "active",
    origin: str = "revision",
    license_name: str = "UNKNOWN",
    oid: Optional[str] = None,
) -> Optional[str]:
    """Upsert sf3_revisions + sf3_heads and seal immutable sf3_receipts row."""
    if v3_ctx is None:
        return None
    store, mgr = v3_ctx
    try:
        pkg_sha, entry_sha, files_meta = compute_dir_digests(pkg_dir)
        skill_md = pkg_dir / "SKILL.md"
        raw_text = skill_md.read_text(encoding="utf-8", errors="replace") if skill_md.is_file() else ""
        sections = parse_markdown_sections(raw_text)
        manifest = build_and_validate_manifest(
            skill=skill,
            version=max(1, int(version)),
            entry_sha=entry_sha,
            package_sha=pkg_sha,
            files=files_meta,
            sections=sections,
            origin=origin,
            source_revision=f"sha256:{pkg_sha}",
            license_name=license_name or "UNKNOWN",
        )
        # Handle version bump if an earlier revision already occupied (skill, version) with different pkg_sha
        eff_ver = max(1, int(version))
        existing_rev = store.get_revision(skill, eff_ver)
        while existing_rev is not None and str(existing_rev["package_sha"]).lower() != pkg_sha.lower():
            eff_ver += 1
            manifest["version"] = eff_ver
            existing_rev = store.get_revision(skill, eff_ver)

        store.upsert_revision_and_head(
            skill=skill,
            version=eff_ver,
            package_sha=pkg_sha,
            entry_sha=entry_sha,
            manifest=manifest,
            state=state,
            git_oid=oid or "local",
            object_ref=str(skill_md if skill_md.is_file() else pkg_dir),
            source_revision=f"sha256:{pkg_sha}",
        )
        return mgr.complete_with_receipt(
            op_id=op_id,
            skill=skill,
            version=eff_ver,
            package_sha=pkg_sha,
            oid=oid or "local",
        )
    except Exception as exc:
        print(f"[skillfoundry] warning: v3 receipt sync failed for op={op_id}: {exc}", file=sys.stderr)
        try:
            mgr.advance(op_id, "needs_review", failure_code="V3_RECEIPT_SYNC_ERROR")
        except Exception as adv_exc:
            print(f"[skillfoundry] warning: failed advancing op={op_id} to needs_review: {adv_exc}", file=sys.stderr)
        return None


def recover_pending_operations(db: FoundryDB, cfg: FoundryConfig) -> List[Dict[str, Any]]:
    """Recover any unfinished write-ahead operation journals (file + sf3_operations SQLite)."""
    recovered: List[Dict[str, Any]] = []
    try:
        v3_store = V3Store(db.db_path)
        for item in JournaledOperationManager(v3_store).recover_unfinished():
            recovered.append(
                {
                    "op_id": item["operation"],
                    "skill": item["skill"],
                    "outcome": item["state"],
                    "source": "sf3_operations",
                }
            )
    except Exception:
        pass

    op_dir = cfg.home_path / ".operations"
    if not op_dir.exists():
        return recovered
    for jpath in sorted(op_dir.glob("*.json")):
        try:
            rec = json.loads(jpath.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[skillfoundry] warning: unreadable operation journal {jpath.name}: {exc}", file=sys.stderr)
            recovered.append({"op_id": jpath.stem, "skill": "", "outcome": "corrupt_journal", "source": str(jpath)})
            continue
        state = rec.get("state")
        if state in ("complete", "compensated", "needs_review"):
            continue
        skill = str(rec.get("skill") or "")
        before_sha = str(rec.get("before_sha") or "")
        live_path_str = str(rec.get("live_path") or "")
        checkpoint_oid = rec.get("checkpoint_oid")
        try:
            if state in ("prepared", "swapped") and live_path_str:
                live_p = Path(live_path_str)
                if before_sha:
                    raw = _read_blob(cfg, before_sha)
                    if raw is None and rec.get("backup_path") and Path(rec["backup_path"]).is_file():
                        cand = Path(rec["backup_path"]).read_bytes()
                        if hashlib.sha256(cand).hexdigest() == before_sha:
                            raw = cand
                    if raw is not None:
                        live_p.parent.mkdir(parents=True, exist_ok=True)
                        tmp = live_p.parent / f".recover.tmp.{os.getpid()}"
                        tmp.write_bytes(raw)
                        os.replace(tmp, live_p)
                elif rec.get("kind") == "import" and live_p.parent.exists():
                    shutil.rmtree(live_p.parent, ignore_errors=True)
                if "before_db_row" in rec and skill:
                    db.restore_skill_row_snapshot(skill, rec["before_db_row"])
                _restore_checkpoint_scoped(cfg.vault_path, skill, str(checkpoint_oid) if checkpoint_oid else None)
                rec["state"] = "compensated"
                rec["updated_at"] = time.time()
                _write_journal(cfg, str(rec["op_id"]), rec)
                recovered.append({"op_id": rec["op_id"], "skill": skill, "outcome": "compensated"})
            else:
                rec["state"] = "needs_review"
                rec["updated_at"] = time.time()
                _write_journal(cfg, str(rec["op_id"]), rec)
                recovered.append({"op_id": rec.get("op_id", jpath.stem), "skill": skill, "outcome": "needs_review"})
        except Exception:
            rec["state"] = "needs_review"
            _write_journal(cfg, str(rec.get("op_id", jpath.stem)), rec)
    return recovered


def verify_human_approval_token(
    *,
    op: str,
    skill_name: str,
    target_sha: str,
    approval_token: Optional[str] = None,
) -> None:
    """Require an HMAC-SHA256 token bound to (op, skill, target_sha) by default (fail-closed).

    The signing key comes from SKILLFOUNDRY_APPROVAL_SECRET (out-of-band from agent tool arguments).
    Set SKILLFOUNDRY_REQUIRE_APPROVAL_TOKEN=0 only to explicitly opt out in controlled local setups.
    """
    import hmac

    req = os.environ.get("SKILLFOUNDRY_REQUIRE_APPROVAL_TOKEN", "1").strip().lower()
    if req in ("0", "false", "no"):
        return
    secret = os.environ.get("SKILLFOUNDRY_APPROVAL_SECRET", "")
    if not secret:
        raise PermissionError(
            "Human approval token required (SKILLFOUNDRY_REQUIRE_APPROVAL_TOKEN=1), "
            "but SKILLFOUNDRY_APPROVAL_SECRET is not configured."
        )
    if not approval_token:
        raise PermissionError(
            f"Refusing live {op} for '{skill_name}': missing out-of-band human approval token."
        )
    msg = f"{op}:{skill_name}:{str(target_sha).lower()}".encode("utf-8")
    expected = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, str(approval_token).strip().lower()):
        raise PermissionError(
            f"Refusing live {op} for '{skill_name}': human approval token does not match (op, skill, digest)."
        )


def _restore_checkpoint_scoped(vault: Path, skill_name: str, checkpoint_oid: Optional[str]) -> None:
    """Operation-scoped recovery: soft-reset HEAD and restore only target skill path.

    Preserves unrelated staged, unstaged, and untracked edits in the Vault.
    """
    if not checkpoint_oid:
        return
    if _git_head_oid(vault) in (None, checkpoint_oid):
        return
    subprocess.run(["git", "reset", "--soft", str(checkpoint_oid)], cwd=str(vault), capture_output=True)
    safe = str(skill_name).strip()
    if safe and "/" not in safe and "\\" not in safe and ".." not in safe:
        chk = subprocess.run(
            ["git", "cat-file", "-e", f"{checkpoint_oid}:{safe}"],
            cwd=str(vault),
            capture_output=True,
        )
        subprocess.run(["git", "reset", "HEAD", "--", safe], cwd=str(vault), capture_output=True)
        if chk.returncode == 0:
            subprocess.run(["git", "checkout", str(checkpoint_oid), "--", safe], cwd=str(vault), capture_output=True)


def _append_receipt_once(adopted_path: Path, receipt: Dict[str, Any], dedupe_sha_key: str) -> None:
    receipts: List[Dict[str, Any]] = []
    if adopted_path.exists():
        raw_text = adopted_path.read_text(encoding="utf-8")
        try:
            parsed = json.loads(raw_text)
        except Exception as exc:
            raise RuntimeError(
                f"Refusing to overwrite corrupt receipt file {adopted_path}: invalid JSON ({exc})"
            ) from exc
        if not isinstance(parsed, list) or not all(
            isinstance(r, dict)
            and bool(r.get("skill_name"))
            and bool(r.get(dedupe_sha_key) or r.get("sha256") or r.get("package_sha256") or r.get("run_id"))
            for r in parsed
        ):
            raise RuntimeError(
                f"Refusing to overwrite invalid receipt file {adopted_path}: expected a JSON list of valid receipt objects."
            )
        receipts = parsed
    sname = receipt.get("skill_name")
    sha_val = receipt.get(dedupe_sha_key)
    if not any(r.get("skill_name") == sname and r.get(dedupe_sha_key) == sha_val for r in receipts):
        receipts.append(receipt)
    tmp = adopted_path.parent / f".adopted.json.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, adopted_path)


def _verify_package_structural_integrity(pkg_src: Path, cfg: FoundryConfig) -> List[str]:
    """Deterministic structural, security, and relative-reference validation gate required before Vault promotion."""
    issues: List[str] = []
    skill_md = pkg_src / "SKILL.md"
    if not skill_md.is_file():
        return ["Missing root SKILL.md in staged package."]
    parsed = parse_skill_file(skill_md)
    try:
        validate_safe_skill_name(parsed.name)
    except ValueError as exc:
        issues.append(str(exc))
    for lf in parsed.lint_findings:
        if lf.get("code") in ("missing_frontmatter", "yaml_strict_warning", "non_dict_frontmatter"):
            issues.append(f"Invalid frontmatter ({lf['code']}): {lf.get('detail', '')}")

    for fpath in sorted(pkg_src.rglob("*")):
        if fpath.is_symlink():
            issues.append(f"Unsafe symlink in package: {fpath.name}")
            continue
        if not fpath.is_file():
            continue
        rel = str(fpath.relative_to(pkg_src)).replace("\\", "/")
        try:
            validate_relative_package_path(rel, max_depth=cfg.acquisition_max_depth)
            ensure_contained_path(pkg_src, fpath)
        except ValueError as exc:
            issues.append(str(exc))
            continue
        raw = fpath.read_bytes()
        for pf in scan_file_content(rel, raw):
            if pf.severity in ("critical", "high"):
                issues.append(f"[{pf.code}] {pf.detail} ({pf.file})")
        text = raw.decode("utf-8", errors="replace")
        if _HARDCODED_ABS_PATH_RE.search(text):
            issues.append(f"Non-portable hardcoded user home path detected in {rel}")

    for target in _REF_LINK_RE.findall(parsed.body):
        t = target.strip().split("#")[0]
        if not t or "://" in t or t.startswith("mailto:"):
            continue
        try:
            ref_path = ensure_contained_path(pkg_src, pkg_src / Path(*t.split("/")))
            if not ref_path.exists():
                issues.append(f"Broken relative reference in SKILL.md: {target}")
        except ValueError:
            issues.append(f"Unsafe reference link in SKILL.md: {target}")

    return issues


def ensure_vault_git_repo(vault_dir: Path) -> bool:
    """Initialize a local git repo inside ~/.skillfoundry/vault if not already initialized."""
    vault_dir.mkdir(parents=True, exist_ok=True)
    if (vault_dir / ".git").exists():
        return True
    try:
        subprocess.run(
            ["git", "init", "-q"],
            cwd=str(vault_dir),
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "SkillFoundry"],
            cwd=str(vault_dir),
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["git", "config", "user.email", "skillfoundry@local"],
            cwd=str(vault_dir),
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["git", "config", "core.autocrlf", "false"],
            cwd=str(vault_dir),
            check=True,
            capture_output=True,
            text=True,
        )
        return True
    except Exception:
        return False


def _git_commit_if_inside_vault(target_file: Path, vault_dir: Path, message: str) -> Optional[str]:
    try:
        target_res = target_file.resolve()
        vault_res = vault_dir.resolve()
        rel = target_res.relative_to(vault_res)
    except ValueError:
        return None
    if not ensure_vault_git_repo(vault_res):
        return None
    try:
        subprocess.run(["git", "add", str(rel)], cwd=str(vault_res), check=True, capture_output=True)
        res = subprocess.run(
            ["git", "commit", "-m", message],
            cwd=str(vault_res),
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            rev = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(vault_res),
                capture_output=True,
                text=True,
            )
            return rev.stdout.strip()
    except Exception:
        return None
    return None


def list_staged_runs(cfg: FoundryConfig) -> List[Dict[str, Any]]:
    """List all SkillFoundry staging manifests (Tier 1 trigger tunes + Tier 2 sleep fan-outs)."""
    if not cfg.staging_path.exists():
        return []
    runs: List[Dict[str, Any]] = []
    for d in sorted(cfg.staging_path.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        mpath = d / "manifest.json"
        if not mpath.exists():
            continue
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[skillfoundry] warning: corrupt staging manifest {mpath}: {exc}", file=sys.stderr)
            continue
        if manifest.get("schema") != "skillfoundry-staging":
            continue
        adopted_path = d / "adopted.json"
        adopted_set = set()
        if adopted_path.exists():
            try:
                adopted_set = {r["skill_name"] for r in json.loads(adopted_path.read_text(encoding="utf-8"))}
            except Exception as exc:
                print(f"[skillfoundry] warning: corrupt adopted receipt {adopted_path}: {exc}", file=sys.stderr)
        rejected_path = d / "rejected.json"
        rejected_set = set()
        if rejected_path.exists():
            try:
                rejected_set = {r["skill_name"] for r in json.loads(rejected_path.read_text(encoding="utf-8"))}
            except Exception as exc:
                print(f"[skillfoundry] warning: corrupt rejected receipt {rejected_path}: {exc}", file=sys.stderr)
        pending = [
            r
            for r in (manifest.get("skills") or [])
            if r["skill_name"] not in adopted_set and r["skill_name"] not in rejected_set
        ]
        runs.append(
            {
                "run_id": manifest.get("run_id", d.name),
                "kind": manifest.get("kind", "unknown"),
                "staging_dir": str(d),
                "pending_skills": pending,
                "adopted_skills": sorted(adopted_set),
                "rejected_skills": sorted(rejected_set),
            }
        )
    return runs


def render_review_markdown(cfg: FoundryConfig, *, run_id: Optional[str] = None) -> str:
    runs = list_staged_runs(cfg)
    if run_id:
        runs = [r for r in runs if r["run_id"] == run_id]
    if not runs:
        return "# SkillFoundry Review\n\nNo pending staged proposals. Run `skillfoundry tune-triggers` or `skillfoundry sleep` first.\n"

    lines = ["# SkillFoundry Staged Proposals Review", ""]
    for run in runs:
        pending = run["pending_skills"]
        lines.append(f"## Run `{run['run_id']}` ({run['kind']})")
        if not pending:
            lines.append("- All proposals in this run have already been adopted.")
            lines.append("")
            continue
        for row in pending:
            sname = row["skill_name"]
            live_p = Path(row["live_skill_path"])
            prop_p = Path(run["staging_dir"]) / row["proposed_file"]
            lines.append(f"### Skill: `{sname}` (`{row.get('change_type', run['kind'])}`)")
            if row.get("semver_before") and row.get("semver_after"):
                lines.append(
                    f"- SemVer: `{row['semver_before']}` -> `{row['semver_after']}` ({row.get('bump_type', 'patch')})"
                )
            if "margin_before" in row:
                lines.append(f"- Contrastive margin: `{row['margin_before']}` -> `{row['margin_after']}`")
            if row.get("reason"):
                lines.append(f"- Reason: {row['reason']}")
            if live_p.exists() and prop_p.exists():
                old_lines = live_p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
                new_lines = prop_p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
                diff = "".join(
                    difflib.unified_diff(
                        old_lines,
                        new_lines,
                        fromfile=f"live/{sname}/SKILL.md",
                        tofile=f"proposed/{sname}/SKILL.md",
                        n=2,
                    )
                )
                lines.append("```diff")
                lines.append(diff.strip()[:3000] or "(no textual diff)")
                lines.append("```")
            lines.append(f"Approve with: `skillfoundry adopt --skill {sname} --staging {run['run_id']}`")
            lines.append("")
    return "\n".join(lines) + "\n"


def adopt_staged_skill(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    skill_name: str,
    run_id: Optional[str] = None,
    ollama_client: Optional[Any] = None,
    approval_token: Optional[str] = None,
) -> Dict[str, Any]:
    """SHA-256 verified journaled adoption -> backup -> atomic replace -> reindex -> git commit -> receipt."""
    recover_pending_operations(db, cfg)
    runs = list_staged_runs(cfg)
    if run_id:
        runs = [r for r in runs if r["run_id"] == run_id]
    matches: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for r in runs:
        for row in r["pending_skills"]:
            if row["skill_name"] == skill_name:
                matches.append((r, row))

    if not matches:
        raise ValueError(f"No pending staged proposal found for skill '{skill_name}'.")
    if not run_id and len(matches) > 1:
        candidate_runs = [m[0]["run_id"] for m in matches]
        raise ValueError(
            f"Ambiguous staging run for '{skill_name}': multiple pending runs {candidate_runs}; specify explicit run_id."
        )

    target_run, target_row = matches[0]
    stage_dir = Path(target_run["staging_dir"])

    # Route full staged packages (acquired or created skills) through the transactional package importer
    if target_row.get("package_dir"):
        return promote_staged_package(
            db,
            cfg,
            staging_dir=stage_dir,
            skill_name=skill_name,
            ollama_client=ollama_client,
            approval_token=approval_token,
        )

    prop_path = stage_dir / target_row["proposed_file"]
    live_path = Path(target_row["live_skill_path"])
    verify_human_approval_token(
        op="adopt",
        skill_name=skill_name,
        target_sha=str(target_row.get("sha256") or ""),
        approval_token=approval_token,
    )

    if not prop_path.exists():
        raise FileNotFoundError(f"Staged proposal file missing: {prop_path}")
    if not live_path.exists():
        raise FileNotFoundError(f"Live skill file missing: {live_path}")

    with _vault_write_lock(cfg):
        prop_bytes = prop_path.read_bytes()
        live_bytes = live_path.read_bytes()
        prop_sha = hashlib.sha256(prop_bytes).hexdigest()
        if prop_sha != target_row["sha256"]:
            raise RuntimeError(f"Proposal SHA-256 mismatch for {skill_name}; aborting adopt.")
        live_sha = hashlib.sha256(live_bytes).hexdigest()
        expected_live_sha = target_row.get("live_sha256") or ""
        if expected_live_sha and live_sha != expected_live_sha:
            raise RuntimeError(
                f"Live file {live_path} changed since staging (baseline SHA mismatch); re-run staging before adopting."
            )

        # Immutable content-addressed blobs + explicit run backup
        _save_blob(cfg, live_bytes)
        _save_blob(cfg, prop_bytes)
        backup_dir = stage_dir / "backups" / skill_name
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_file = backup_dir / f"SKILL.{int(time.time())}.bak.md"
        backup_file.write_bytes(live_bytes)

        before_db_row = db.get_skill_raw(skill_name)
        checkpoint_oid = _git_head_oid(cfg.vault_path)
        op_id = f"adopt-{target_run['run_id']}-{skill_name}-{time.time_ns()}"
        journal: Dict[str, Any] = {
            "op_id": op_id,
            "kind": "adopt",
            "skill": skill_name,
            "run_id": target_run["run_id"],
            "live_path": str(live_path),
            "backup_path": str(backup_file),
            "before_sha": live_sha,
            "target_sha": prop_sha,
            "before_db_row": before_db_row,
            "checkpoint_oid": checkpoint_oid,
            "state": "prepared",
            "started_at": time.time(),
            "updated_at": time.time(),
        }
        _write_journal(cfg, op_id, journal)
        cur_ver = int((before_db_row or {}).get("version") or 1)
        v3_ctx = _v3_begin_op(
            db,
            op_id=op_id,
            skill=skill_name,
            kind="adopt",
            target_sha=prop_sha,
            target_version=cur_ver + 1,
            journal_ref=str(_operations_dir(cfg) / f"{op_id}.json"),
            before_sha=live_sha,
            checkpoint_oid=checkpoint_oid,
        )

        tmp_path = live_path.parent / f".SKILL.md.tmp.{os.getpid()}"
        receipt_sha: Optional[str] = None
        try:
            tmp_path.write_bytes(prop_bytes)
            os.replace(tmp_path, live_path)
            journal["state"] = "swapped"
            journal["updated_at"] = time.time()
            _write_journal(cfg, op_id, journal)
            if v3_ctx is not None:
                v3_ctx[1].advance(op_id, "swapped")

            # Reindex BEFORE committing version bump or receipt so an interrupted reindex leaves zero partial state
            client = ollama_client or OllamaClient(cfg)
            re_rep, _ = reindex_all(db, client, cfg, force=False)
            journal["state"] = "indexed"
            journal["updated_at"] = time.time()
            _write_journal(cfg, op_id, journal)
            if v3_ctx is not None:
                v3_ctx[1].advance(op_id, "indexed")

            change_type = str(target_row.get("change_type") or target_run["kind"])
            commit_sha = _git_commit_if_inside_vault(
                live_path,
                cfg.vault_path,
                f"{change_type}({skill_name}): adopted from {target_run['run_id']}",
            )
            new_ver = db.bump_skill_version(
                skill_name=skill_name,
                change_type=change_type,
                baseline_sha256=live_sha,
                new_sha256=prop_sha,
                summary=str(target_row.get("reason") or f"Adopted from {target_run['run_id']}"),
                backup_path=str(backup_file),
            )
            journal["state"] = "committed"
            journal["updated_at"] = time.time()
            _write_journal(cfg, op_id, journal)

            prov_row = db.get_skill_provenance(skill_name) or {}
            receipt_sha = _v3_complete_op_with_revision(
                v3_ctx,
                op_id=op_id,
                skill=skill_name,
                version=new_ver,
                pkg_dir=live_path.parent,
                state="active",
                origin="revision",
                license_name=str(prov_row.get("license") or "UNKNOWN"),
                oid=commit_sha,
            )

            adopted_path = stage_dir / "adopted.json"
            receipt = {
                "skill_name": skill_name,
                "adopted_at": time.time(),
                "baseline_sha256": live_sha,
                "new_sha256": prop_sha,
                "backup_path": str(backup_file),
                "receipt_sha": receipt_sha,
            }
            _append_receipt_once(adopted_path, receipt, "new_sha256")

            journal["state"] = "complete"
            journal["updated_at"] = time.time()
            _write_journal(cfg, op_id, journal)
            _invalidate_v3_catalog_cache(db.db_path)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            restore_tmp = live_path.parent / f".SKILL.md.restore.{os.getpid()}"
            restore_tmp.write_bytes(live_bytes)
            os.replace(restore_tmp, live_path)
            db.restore_skill_row_snapshot(skill_name, before_db_row)
            _restore_checkpoint_scoped(cfg.vault_path, skill_name, checkpoint_oid)
            if v3_ctx is not None:
                try:
                    v3_ctx[1].advance(op_id, "compensated", failure_code="ADOPT_FAILED")
                except Exception:
                    pass
            journal["state"] = "compensated"
            journal["updated_at"] = time.time()
            _write_journal(cfg, op_id, journal)
            raise

    return {
        "adopted": True,
        "skill": skill_name,
        "run_id": target_run["run_id"],
        "new_version": new_ver,
        "backup_path": str(backup_file),
        "vault_commit": commit_sha,
        "receipt_sha": receipt_sha,
        "operation_id": op_id,
        "reindexed_changed": re_rep.embedded_new_or_changed,
    }


def promote_staged_package(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    staging_dir: Path,
    skill_name: str,
    allow_overwrite: bool = False,
    ollama_client: Optional[Any] = None,
    approval_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Transactionally verify per-file SHA-256 pins + validation evidence, install package into Vault, git commit, record provenance, and reindex."""
    recover_pending_operations(db, cfg)
    safe_name = validate_safe_skill_name(skill_name)
    mpath = Path(staging_dir) / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Staging manifest missing: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    row = next((r for r in (manifest.get("skills") or []) if r.get("skill_name") == safe_name), None)
    if row is None:
        raise ValueError(f"Skill '{safe_name}' not found in staging manifest {mpath}")

    pkg_src = ensure_contained_path(Path(staging_dir), Path(staging_dir) / row["package_dir"])
    if not pkg_src.exists():
        raise FileNotFoundError(f"Staged package directory missing: {pkg_src}")

    # Verify EVERY staged file's SHA-256 pin before taking Vault mutation actions
    expected_files = row.get("files") or []
    if not expected_files:
        raise RuntimeError(f"Staging manifest for '{safe_name}' has no pinned files.")
    pinned_rel_set: set[str] = set()
    for frow in expected_files:
        rel = frow["path"]
        pinned_rel_set.add(rel)
        fp = ensure_contained_path(pkg_src, pkg_src / Path(*rel.split("/")))
        if not fp.exists():
            raise FileNotFoundError(f"Pinned staged file missing: {rel}")
        actual_sha = _sha256_file(fp)
        if actual_sha != frow["sha256"]:
            raise RuntimeError(f"Staged file SHA-256 mismatch for {rel}; aborting promotion.")

    actual_files = {
        str(p.relative_to(pkg_src)).replace("\\", "/")
        for p in pkg_src.rglob("*")
        if p.is_file() or p.is_symlink()
    }
    if actual_files != pinned_rel_set:
        raise RuntimeError(f"Staged package files changed after manifest pinning for '{safe_name}'.")

    actual_pkg_sha = _compute_dir_package_sha256(pkg_src)
    expected_pkg_sha = str(row.get("package_sha256") or "")
    if expected_pkg_sha and actual_pkg_sha != expected_pkg_sha:
        raise RuntimeError(f"Package SHA-256 mismatch for '{safe_name}'; aborting promotion.")

    # Enforce recorded validation evidence & structural/portability gate before touching Vault (F08 / 1A)
    recorded_val = db.get_latest_validation_for_sha(safe_name, actual_pkg_sha)
    if recorded_val is None or int(recorded_val.get("passed", 0)) != 1:
        if recorded_val is None:
            raise RuntimeError(
                f"Cannot adopt '{safe_name}': missing passing validation evidence for package {actual_pkg_sha[:12]}."
            )
        val_issues = "; ".join((recorded_val.get("details") or {}).get("issues") or ["failed package validation"])
        raise RuntimeError(
            f"Cannot adopt '{safe_name}': recorded validation evidence for package {actual_pkg_sha[:12]} failed ({val_issues})."
        )
    structural_issues = _verify_package_structural_integrity(pkg_src, cfg)
    if structural_issues:
        raise RuntimeError(f"Package validation failed for '{safe_name}': {'; '.join(structural_issues)}")

    verify_human_approval_token(
        op="promote",
        skill_name=safe_name,
        target_sha=actual_pkg_sha,
        approval_token=approval_token,
    )

    with _vault_write_lock(cfg):
        vault = cfg.vault_path
        vault.mkdir(parents=True, exist_ok=True)
        dest_dir = ensure_contained_path(vault, vault / safe_name)

        if dest_dir.exists() and not allow_overwrite:
            raise FileExistsError(f"Destination skill already exists in Vault: {dest_dir}")

        before_db_row = db.get_skill_raw(safe_name)
        checkpoint_oid = _git_head_oid(vault)
        op_id = f"import-{manifest.get('run_id', Path(staging_dir).name)}-{safe_name}-{time.time_ns()}"
        journal: Dict[str, Any] = {
            "op_id": op_id,
            "kind": "import",
            "skill": safe_name,
            "live_path": str(dest_dir / "SKILL.md"),
            "before_sha": "",
            "target_sha": actual_pkg_sha,
            "before_db_row": before_db_row,
            "checkpoint_oid": checkpoint_oid,
            "state": "prepared",
            "started_at": time.time(),
            "updated_at": time.time(),
        }
        _write_journal(cfg, op_id, journal)
        v3_ctx = _v3_begin_op(
            db,
            op_id=op_id,
            skill=safe_name,
            kind="import",
            target_sha=actual_pkg_sha,
            target_version=int((before_db_row or {}).get("version") or 0) + 1 if before_db_row else 1,
            journal_ref=str(_operations_dir(cfg) / f"{op_id}.json"),
            before_sha="",
            checkpoint_oid=checkpoint_oid,
        )

        tmp_dest = ensure_contained_path(vault, vault / f".tmp-import-{safe_name}-{os.getpid()}")
        prev_backup_dir: Optional[Path] = None
        receipt_sha: Optional[str] = None
        if tmp_dest.exists():
            shutil.rmtree(tmp_dest)
        try:
            shutil.copytree(pkg_src, tmp_dest, symlinks=False)
            if dest_dir.exists() and allow_overwrite:
                backup_root = Path(staging_dir) / "backups" / safe_name
                backup_root.mkdir(parents=True, exist_ok=True)
                prev_backup_dir = backup_root / f"prev-{int(time.time())}"
                shutil.copytree(dest_dir, prev_backup_dir, dirs_exist_ok=True)
                shutil.rmtree(dest_dir)
            os.replace(tmp_dest, dest_dir)
            journal["state"] = "swapped"
            journal["updated_at"] = time.time()
            _write_journal(cfg, op_id, journal)
            if v3_ctx is not None:
                v3_ctx[1].advance(op_id, "swapped")

            if (dest_dir / "SKILL.md").is_file():
                _save_blob(cfg, (dest_dir / "SKILL.md").read_bytes())

            client = ollama_client or OllamaClient(cfg)
            re_rep, _ = reindex_all(db, client, cfg, force=False)
            journal["state"] = "indexed"
            journal["updated_at"] = time.time()
            _write_journal(cfg, op_id, journal)
            if v3_ctx is not None:
                v3_ctx[1].advance(op_id, "indexed")

            commit_sha: Optional[str] = None
            if ensure_vault_git_repo(vault):
                try:
                    subprocess.run(["git", "add", safe_name], cwd=str(vault), check=True, capture_output=True)
                    res = subprocess.run(
                        ["git", "commit", "-m", f"{row.get('change_type', 'import')}({safe_name}): promoted from {manifest.get('run_id', '')}"],
                        cwd=str(vault),
                        capture_output=True,
                        text=True,
                    )
                    if res.returncode == 0:
                        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(vault), capture_output=True, text=True)
                        commit_sha = rev.stdout.strip() or None
                except Exception:
                    commit_sha = None

            prov = row.get("provenance") or {}
            eff_license = str(prov.get("license") or "UNKNOWN")
            eff_origin = "created" if "create" in str(prov.get("origin_type") or row.get("change_type") or "") else "import"
            db.upsert_skill_provenance(
                skill_name=safe_name,
                origin_type=str(prov.get("origin_type") or row.get("change_type") or "external_acquired"),
                package_sha256=actual_pkg_sha,
                source_id=str(prov.get("source_id") or ""),
                source_url=str(prov.get("source_url") or ""),
                repo=str(prov.get("repo") or ""),
                revision=str(prov.get("revision") or ""),
                path=str(prov.get("path") or "SKILL.md"),
                license_name=eff_license,
                candidate_id=str(prov.get("candidate_id") or ""),
                metadata=prov,
            )

            live_row = db.get_skill(safe_name) or {}
            receipt_sha = _v3_complete_op_with_revision(
                v3_ctx,
                op_id=op_id,
                skill=safe_name,
                version=int(live_row.get("version") or 1),
                pkg_dir=dest_dir,
                state="active",
                origin=eff_origin,
                license_name=eff_license,
                oid=commit_sha,
            )

            adopted_path = Path(staging_dir) / "adopted.json"
            _append_receipt_once(
                adopted_path,
                {
                    "skill_name": safe_name,
                    "adopted_at": time.time(),
                    "package_sha256": actual_pkg_sha,
                    "vault_path": str(dest_dir / "SKILL.md"),
                    "vault_commit": commit_sha,
                    "receipt_sha": receipt_sha,
                },
                "package_sha256",
            )
            journal["state"] = "complete"
            journal["updated_at"] = time.time()
            _write_journal(cfg, op_id, journal)
            _invalidate_v3_catalog_cache(db.db_path)
        except BaseException:
            if tmp_dest.exists():
                shutil.rmtree(tmp_dest, ignore_errors=True)
            if dest_dir.exists():
                shutil.rmtree(dest_dir, ignore_errors=True)
            if prev_backup_dir is not None and prev_backup_dir.exists():
                shutil.copytree(prev_backup_dir, dest_dir, symlinks=False)
            db.restore_skill_row_snapshot(safe_name, before_db_row)
            _restore_checkpoint_scoped(vault, safe_name, checkpoint_oid)
            if v3_ctx is not None:
                try:
                    v3_ctx[1].advance(op_id, "compensated", failure_code="IMPORT_FAILED")
                except Exception:
                    pass
            journal["state"] = "compensated"
            journal["updated_at"] = time.time()
            _write_journal(cfg, op_id, journal)
            raise

    return {
        "adopted": True,
        "skill": safe_name,
        "run_id": manifest.get("run_id", Path(staging_dir).name),
        "vault_path": str(dest_dir / "SKILL.md"),
        "vault_commit": commit_sha,
        "package_sha256": actual_pkg_sha,
        "receipt_sha": receipt_sha,
        "operation_id": op_id,
        "reindexed_total": re_rep.indexed_total,
        "reindexed_changed": re_rep.embedded_new_or_changed,
    }


def archive_skill(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    skill_name: str,
    ollama_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Move a skill folder into the Pre-Archive Room (preserving version identity) and reindex."""
    recover_pending_operations(db, cfg)
    row = db.get_skill(skill_name)
    if not row:
        raise ValueError(f"Skill '{skill_name}' not found in active index.")
    live_path = Path(row["canonical_path"])
    if live_path.is_file():
        _save_blob(cfg, live_path.read_bytes())
    live_dir = live_path.parent
    dest_dir = cfg.pre_archive_path / live_dir.name
    cfg.pre_archive_path.mkdir(parents=True, exist_ok=True)
    if dest_dir.exists():
        raise FileExistsError(f"Pre-archive destination already exists: {dest_dir}")
    shutil.move(str(live_dir), str(dest_dir))
    client = ollama_client or OllamaClient(cfg)
    reindex_all(db, client, cfg, force=False)
    op_id = f"archive-{skill_name}-{time.time_ns()}"
    pkg_sha, _, _ = compute_dir_digests(dest_dir)
    v3_ctx = _v3_begin_op(
        db,
        op_id=op_id,
        skill=skill_name,
        kind="archive",
        target_sha=pkg_sha,
        target_version=int(row.get("version") or 1),
        journal_ref=f"archive:{dest_dir}",
        before_sha=str(row.get("content_hash") or ""),
    )
    receipt_sha = _v3_complete_op_with_revision(
        v3_ctx,
        op_id=op_id,
        skill=skill_name,
        version=int(row.get("version") or 1),
        pkg_dir=dest_dir,
        state="archived",
        origin="legacy",
        oid="pre-archive",
    )
    _invalidate_v3_catalog_cache(db.db_path)
    return {"archived": True, "skill": skill_name, "pre_archive_path": str(dest_dir), "receipt_sha": receipt_sha}


def restore_skill(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    skill_name: str,
    ollama_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Restore a skill folder from the Pre-Archive Room back to the primary skill root."""
    recover_pending_operations(db, cfg)
    room = {r["name"]: r for r in db.list_pre_archive_skills()}
    entry = room.get(skill_name)
    if not entry:
        raise ValueError(f"Skill '{skill_name}' not found in Pre-Archive Room.")
    src_dir = Path(entry["path"]).parent
    primary_root = cfg.resolved_skill_roots[0]
    primary_root.mkdir(parents=True, exist_ok=True)
    dest_dir = primary_root / src_dir.name
    if dest_dir.exists():
        raise FileExistsError(f"Restore destination already exists: {dest_dir}")
    shutil.move(str(src_dir), str(dest_dir))
    client = ollama_client or OllamaClient(cfg)
    reindex_all(db, client, cfg, force=False)
    restored_row = db.get_skill(skill_name) or {}
    op_id = f"restore-{skill_name}-{time.time_ns()}"
    pkg_sha, _, _ = compute_dir_digests(dest_dir)
    v3_ctx = _v3_begin_op(
        db,
        op_id=op_id,
        skill=skill_name,
        kind="restore",
        target_sha=pkg_sha,
        target_version=int(restored_row.get("version") or 1),
        journal_ref=f"restore:{dest_dir}",
    )
    receipt_sha = _v3_complete_op_with_revision(
        v3_ctx,
        op_id=op_id,
        skill=skill_name,
        version=int(restored_row.get("version") or 1),
        pkg_dir=dest_dir,
        state="active",
        origin="legacy",
        oid="restored",
    )
    _invalidate_v3_catalog_cache(db.db_path)
    return {"restored": True, "skill": skill_name, "restored_path": str(dest_dir), "receipt_sha": receipt_sha}


def purge_garbage_skills(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    skill_names: List[str],
    dry_run: bool = True,
    force_protected: bool = False,
    ollama_client: Optional[Any] = None,
    approval_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Permanently delete garbage skill folders ONLY after protected-skill checks & verified git checkpoint."""
    outcomes = db.get_current_version_outcomes()
    prot_lower = build_protected_skill_set(cfg, outcomes)
    core_lower = {p.strip().lower() for p in cfg.protected_skills if p and p.strip()} | {"skillfoundry"}

    targets: List[Dict[str, Any]] = []
    skipped_protected: List[str] = []
    missing: List[str] = []
    for name in skill_names:
        if not force_protected and name.lower() in prot_lower:
            if name.lower() in core_lower:
                skipped_protected.append(f"{name} (protected core)")
            else:
                skipped_protected.append(f"{name} (has worked outcomes)")
            continue
        row = db.get_skill(name)
        if not row:
            missing.append(name)
            continue
        live_path = Path(row["canonical_path"])
        targets.append({"skill": name, "dir": live_path.parent, "path": str(live_path)})

    if dry_run or not targets:
        return {
            "dry_run": True,
            "would_delete_count": len(targets),
            "skills": [t["skill"] for t in targets],
            "skipped_protected": skipped_protected,
            "missing": missing,
        }

    # 1. Mandatory verified pre-cull git checkpoint in Vault (F09: if checkpoint fails, delete ZERO files!)
    if shutil.which("git") is None:
        raise RuntimeError("Cannot cull skills: git is unavailable to create a verified pre-cull checkpoint.")
    vault = cfg.vault_path
    if not ensure_vault_git_repo(vault):
        raise RuntimeError("Cannot cull skills: failed to initialize Vault git checkpoint repository.")

    subprocess.run(["git", "add", "-A"], cwd=str(vault), check=True, capture_output=True)
    status_res = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(vault),
        check=True,
        capture_output=True,
        text=True,
    )
    if status_res.stdout.strip():
        subprocess.run(
            ["git", "commit", "-m", f"checkpoint: pre-cull snapshot before deleting {len(targets)} garbage skills"],
            cwd=str(vault),
            check=True,
            capture_output=True,
            text=True,
        )
    rev = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(vault),
        check=True,
        capture_output=True,
        text=True,
    )
    pre_commit = rev.stdout.strip()
    if not pre_commit:
        raise RuntimeError("Cannot cull skills: failed to verify pre-cull git checkpoint commit.")

    deletion_set_sha = hashlib.sha256(
        ",".join(sorted(str(t["skill"]) for t in targets)).encode("utf-8")
    ).hexdigest()
    verify_human_approval_token(
        op="purge",
        skill_name="batch" if len(targets) != 1 else str(targets[0]["skill"]),
        target_sha=deletion_set_sha,
        approval_token=approval_token,
    )

    # Verify every target's exact SKILL.md bytes are recoverable from pre_commit (or backups_path if outside vault)
    vault_res = vault.resolve()
    for t in targets:
        t_file = Path(t["path"]).resolve()
        if not t_file.is_file():
            raise RuntimeError(f"Cannot cull '{t['skill']}': target SKILL.md missing before checkpoint verification.")
        expected_bytes = t_file.read_bytes()
        _save_blob(cfg, expected_bytes)
        if t_file.is_relative_to(vault_res):
            rel = str(t_file.relative_to(vault_res)).replace("\\", "/")
            show_res = subprocess.run(
                ["git", "show", f"{pre_commit}:{rel}"],
                cwd=str(vault),
                capture_output=True,
            )
            if show_res.returncode != 0 or (
                show_res.stdout != expected_bytes
                and show_res.stdout.replace(b"\r\n", b"\n") != expected_bytes.replace(b"\r\n", b"\n")
            ):
                raise RuntimeError(
                    f"Cannot cull '{t['skill']}': pre-cull git checkpoint {pre_commit} failed byte verification."
                )
        else:
            bdir = cfg.backups_path / "pre-cull" / t["skill"]
            bdir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(t["dir"], bdir, dirs_exist_ok=True)
            if (bdir / "SKILL.md").read_bytes() != expected_bytes:
                raise RuntimeError(f"Cannot cull '{t['skill']}': pre-cull backup copy failed byte verification.")

    def _handle_readonly(func, path_str, _exc):
        try:
            os.chmod(path_str, stat.S_IWRITE)
            func(path_str)
        except OSError:
            pass

    deleted: List[str] = []
    for t in targets:
        folder: Path = t["dir"]
        if not folder.exists():
            continue
        if folder.is_symlink() or (hasattr(folder, "is_junction") and folder.is_junction()):
            folder.unlink()
        elif sys.version_info >= (3, 12):
            shutil.rmtree(folder, onexc=_handle_readonly)
        else:
            shutil.rmtree(folder, onerror=_handle_readonly)
        deleted.append(t["skill"])

    # 2. Commit deletion in Vault git history
    post_commit: Optional[str] = None
    if deleted and (vault / ".git").exists():
        try:
            subprocess.run(["git", "add", "-A"], cwd=str(vault), check=True, capture_output=True)
            res = subprocess.run(
                ["git", "commit", "-m", f"cull: permanently deleted {len(deleted)} garbage skills"],
                cwd=str(vault),
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                rev2 = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(vault), capture_output=True, text=True)
                post_commit = rev2.stdout.strip() or None
        except Exception:
            post_commit = None

    # 3. Immediately prune deleted skills from SQLite + FTS5
    client = ollama_client or OllamaClient(cfg)
    re_rep, _ = reindex_all(db, client, cfg, force=False)
    _invalidate_v3_catalog_cache(db.db_path)

    return {
        "dry_run": False,
        "deleted_count": len(deleted),
        "deleted_skills": deleted,
        "skipped_protected": skipped_protected,
        "missing": missing,
        "pre_cull_commit": pre_commit,
        "post_cull_commit": post_commit,
        "remaining_indexed": re_rep.indexed_total,
    }


def _recover_exact_bytes_for_sha(
    cfg: FoundryConfig,
    *,
    skill_name: str,
    live_path: Path,
    expected_sha: str,
    version_rows: List[Dict[str, Any]],
) -> Optional[bytes]:
    """Locate exact bytes matching expected_sha across blob store, backup paths, and Vault git commit log."""
    # 1. Immutable content-addressed blob archive
    blob = _read_blob(cfg, expected_sha)
    if blob is not None:
        return blob

    # 2. Explicit backup_path annotations in skill_versions summaries
    for v in version_rows:
        summary_str = str(v.get("summary") or "")
        if "|backup=" in summary_str:
            bpath = Path(summary_str.split("|backup=", 1)[1].strip())
            if bpath.is_file():
                cand = bpath.read_bytes()
                if hashlib.sha256(cand).hexdigest() == expected_sha:
                    return cand

    # 3. Scan backup files in staging_path and backups_path
    for root in (cfg.staging_path, cfg.backups_path):
        if not root.exists():
            continue
        for p in root.rglob("*.md"):
            if p.is_file():
                cand = p.read_bytes()
                if hashlib.sha256(cand).hexdigest() == expected_sha:
                    return cand

    # 4. Walk full Vault git history for live_path until matching blob SHA-256 is found
    if (cfg.vault_path / ".git").exists():
        try:
            rel = str(live_path.resolve().relative_to(cfg.vault_path.resolve())).replace("\\", "/")
            log_res = subprocess.run(
                ["git", "log", "--format=%H", "--", rel],
                cwd=str(cfg.vault_path),
                capture_output=True,
                text=True,
            )
            if log_res.returncode == 0:
                for oid in [ln.strip() for ln in log_res.stdout.splitlines() if ln.strip()]:
                    show_res = subprocess.run(
                        ["git", "show", f"{oid}:{rel}"],
                        cwd=str(cfg.vault_path),
                        capture_output=True,
                    )
                    if show_res.returncode == 0 and hashlib.sha256(show_res.stdout).hexdigest() == expected_sha:
                        return show_res.stdout
        except Exception:
            pass

    return None


def rollback_skill(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    skill_name: str,
    target_version: Optional[int] = None,
    confirm: bool = False,
    ollama_client: Optional[Any] = None,
    approval_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Restore a skill to an exact digest-verified prior version via blob/backup/Vault git history, then reindex."""
    if not confirm:
        raise PermissionError("Rollback requires explicit permission (confirm=True).")

    verify_human_approval_token(
        op="rollback",
        skill_name=validate_safe_skill_name(skill_name),
        target_sha=str(target_version if target_version is not None else "latest"),
        approval_token=approval_token,
    )

    recover_pending_operations(db, cfg)
    safe_name = validate_safe_skill_name(skill_name)
    row = db.get_skill(safe_name)
    if not row:
        raise ValueError(f"Skill '{safe_name}' not found in active index.")

    live_path = Path(row["canonical_path"])
    if not live_path.exists():
        raise FileNotFoundError(f"Live skill file missing: {live_path}")

    versions = db.get_skill_versions(safe_name)
    if not versions:
        raise ValueError(f"No prior version history recorded for '{safe_name}'.")

    expected_sha = ""
    if target_version is None:
        expected_sha = str(versions[0].get("baseline_sha256") or "")
    else:
        exact_new = next((v for v in versions if int(v["version"]) == target_version and v.get("new_sha256")), None)
        if exact_new is not None:
            expected_sha = str(exact_new["new_sha256"])
        else:
            from_next = next(
                (v for v in versions if int(v["version"]) == target_version + 1 and v.get("baseline_sha256")),
                None,
            )
            if from_next is not None:
                expected_sha = str(from_next["baseline_sha256"])
            else:
                raise ValueError(f"Version {target_version} not found in history for '{safe_name}'.")

    if not expected_sha:
        raise ValueError(f"Missing expected digest for target version of '{safe_name}'.")

    backup_bytes = _recover_exact_bytes_for_sha(
        cfg,
        skill_name=safe_name,
        live_path=live_path,
        expected_sha=expected_sha,
        version_rows=versions,
    )
    if backup_bytes is None or hashlib.sha256(backup_bytes).hexdigest() != expected_sha:
        raise FileNotFoundError(
            f"Could not locate verified backup or git blob matching digest {expected_sha[:12]} for '{safe_name}' version {target_version}."
        )

    with _vault_write_lock(cfg):
        current_bytes = live_path.read_bytes()
        current_sha = hashlib.sha256(current_bytes).hexdigest()
        restored_sha = hashlib.sha256(backup_bytes).hexdigest()
        _save_blob(cfg, current_bytes)
        _save_blob(cfg, backup_bytes)

        before_db_row = db.get_skill_raw(safe_name)
        checkpoint_oid = _git_head_oid(cfg.vault_path)
        op_id = f"rollback-{safe_name}-{time.time_ns()}"
        journal: Dict[str, Any] = {
            "op_id": op_id,
            "kind": "rollback",
            "skill": safe_name,
            "live_path": str(live_path),
            "before_sha": current_sha,
            "target_sha": restored_sha,
            "before_db_row": before_db_row,
            "checkpoint_oid": checkpoint_oid,
            "state": "prepared",
            "started_at": time.time(),
            "updated_at": time.time(),
        }
        _write_journal(cfg, op_id, journal)
        cur_ver = int((before_db_row or {}).get("version") or 1)
        v3_ctx = _v3_begin_op(
            db,
            op_id=op_id,
            skill=safe_name,
            kind="rollback",
            target_sha=restored_sha,
            target_version=cur_ver + 1,
            journal_ref=str(_operations_dir(cfg) / f"{op_id}.json"),
            before_sha=current_sha,
            checkpoint_oid=checkpoint_oid,
        )

        tmp_path = live_path.parent / f".SKILL.md.rollback.{os.getpid()}"
        receipt_sha: Optional[str] = None
        try:
            tmp_path.write_bytes(backup_bytes)
            os.replace(tmp_path, live_path)
            journal["state"] = "swapped"
            journal["updated_at"] = time.time()
            _write_journal(cfg, op_id, journal)
            if v3_ctx is not None:
                v3_ctx[1].advance(op_id, "swapped")

            client = ollama_client or OllamaClient(cfg)
            re_rep, _ = reindex_all(db, client, cfg, force=False)
            journal["state"] = "indexed"
            journal["updated_at"] = time.time()
            _write_journal(cfg, op_id, journal)
            if v3_ctx is not None:
                v3_ctx[1].advance(op_id, "indexed")

            commit_sha = _git_commit_if_inside_vault(
                live_path,
                cfg.vault_path,
                f"rollback({safe_name}): restored prior version",
            )
            new_ver = db.bump_skill_version(
                skill_name=safe_name,
                change_type="rollback",
                baseline_sha256=current_sha,
                new_sha256=restored_sha,
                summary=f"Rolled back to baseline sha={restored_sha[:12]}",
            )
            prov_row = db.get_skill_provenance(safe_name) or {}
            receipt_sha = _v3_complete_op_with_revision(
                v3_ctx,
                op_id=op_id,
                skill=safe_name,
                version=new_ver,
                pkg_dir=live_path.parent,
                state="active",
                origin="revision",
                license_name=str(prov_row.get("license") or "UNKNOWN"),
                oid=commit_sha,
            )
            journal["state"] = "complete"
            journal["updated_at"] = time.time()
            _write_journal(cfg, op_id, journal)
            _invalidate_v3_catalog_cache(db.db_path)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            restore_tmp = live_path.parent / f".SKILL.md.restore.{os.getpid()}"
            restore_tmp.write_bytes(current_bytes)
            os.replace(restore_tmp, live_path)
            db.restore_skill_row_snapshot(safe_name, before_db_row)
            _restore_checkpoint_scoped(cfg.vault_path, safe_name, checkpoint_oid)
            if v3_ctx is not None:
                try:
                    v3_ctx[1].advance(op_id, "compensated", failure_code="ROLLBACK_FAILED")
                except Exception:
                    pass
            journal["state"] = "compensated"
            journal["updated_at"] = time.time()
            _write_journal(cfg, op_id, journal)
            raise

    return {
        "rolled_back": True,
        "skill": safe_name,
        "new_version": new_ver,
        "restored_sha256": restored_sha,
        "vault_commit": commit_sha,
        "receipt_sha": receipt_sha,
        "operation_id": op_id,
        "reindexed_total": re_rep.indexed_total,
    }


def auto_promote_staged_run(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    run_id: str,
    ollama_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Policy-controlled auto-promotion: promotes ONLY low-risk staged candidates with no review holds."""
    if not cfg.auto_promote_low_risk:
        return {"auto_promoted": [], "skipped": [], "reason": "auto_promote_low_risk is disabled"}

    runs = [r for r in list_staged_runs(cfg) if r["run_id"] == run_id]
    if not runs:
        return {"auto_promoted": [], "skipped": [], "reason": f"Staging run '{run_id}' not found"}

    promoted: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for row in runs[0]["pending_skills"]:
        sname = row["skill_name"]
        if row.get("requires_review"):
            skipped.append({"skill": sname, "reason": "requires_review=true"})
            continue
        prov = row.get("provenance") or {}
        if prov.get("risk_level") in ("medium", "high", "critical"):
            skipped.append({"skill": sname, "reason": f"risk_level={prov.get('risk_level')}"})
            continue
        res = adopt_staged_skill(db, cfg, skill_name=sname, run_id=run_id, ollama_client=ollama_client)
        promoted.append(res)

    return {"auto_promoted": promoted, "skipped": skipped, "run_id": run_id}


def reject_staged_skill(
    cfg: FoundryConfig,
    *,
    skill_name: str,
    run_id: str,
    reason: str = "rejected_by_reviewer",
    reviewer: str = "human",
) -> Dict[str, Any]:
    """Record an explicit rejection receipt for a pending staged proposal (non-destructive audit trail)."""
    runs = [r for r in list_staged_runs(cfg) if r["run_id"] == run_id]
    if not runs:
        raise ValueError(f"Staging run '{run_id}' not found.")
    row = next((x for x in runs[0]["pending_skills"] if x["skill_name"] == skill_name), None)
    if row is None:
        raise ValueError(f"No pending staged proposal for skill '{skill_name}' in run '{run_id}'.")
    stage_dir = Path(runs[0]["staging_dir"])
    rejected_path = stage_dir / "rejected.json"
    sha_val = str(row.get("package_sha256") or row.get("sha256") or "")
    _append_receipt_once(
        rejected_path,
        {
            "skill_name": skill_name,
            "rejected_at": time.time(),
            "reviewer": reviewer,
            "reason": reason[:500],
            "sha256": sha_val,
        },
        "sha256",
    )
    return {
        "rejected": True,
        "skill": skill_name,
        "run_id": run_id,
        "sha256": sha_val,
        "reason": reason[:500],
    }
