"""Phase B Safe Acquisition: quarantine fetch, package inspection, trust policy, and staging."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from skillfoundry.adapters.base import bounded_get_bytes, bounded_get_json
from skillfoundry.adapters.github import _github_headers
from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import parse_skill_file
from skillfoundry.policy import (
    SCRIPT_EXTS,
    PolicyDecision,
    PolicyFinding,
    ensure_contained_path,
    evaluate_package_policy,
    scan_file_content,
    validate_relative_package_path,
    validate_safe_skill_name,
)
from skillfoundry.promoter import promote_staged_package
from skillfoundry.v3.trust import is_immutable_revision, verify_package_trust


@dataclass
class InspectionResult:
    candidate_id: str
    skill_name: str
    quarantine_dir: str
    package_sha256: str
    license_detected: str
    verdict: str  # "ALLOW_STAGE" | "HOLD_REVIEW" | "BLOCK"
    risk_level: str
    allow_auto_promote: bool
    has_scripts: bool
    file_count: int
    total_bytes: int
    files: List[Dict[str, Any]] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    findings: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AcquisitionResult:
    status: str  # "STAGED" | "ACQUIRED" | "PENDING_REVIEW" | "BLOCKED"
    candidate_id: str
    skill_name: str
    verdict: str
    risk_level: str
    package_sha256: str
    license_detected: str
    staging_dir: Optional[str] = None
    run_id: Optional[str] = None
    promoted: bool = False
    vault_path: Optional[str] = None
    vault_commit: Optional[str] = None
    reasons: List[str] = field(default_factory=list)
    findings: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _clear_dir(path: Path) -> None:
    if not path.exists():
        return

    def _ro(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass

    for child in list(path.iterdir()):
        if child.is_symlink() or (hasattr(child, "is_junction") and child.is_junction()):
            child.unlink()
        elif child.is_dir():
            if sys.version_info >= (3, 12):
                shutil.rmtree(child, onexc=_ro)
            else:
                shutil.rmtree(child, onerror=_ro)
        else:
            child.unlink()


def _detect_license_from_text(text: str) -> Optional[str]:
    head = text[:2500]
    if re.search(r"(?i)\bMIT\s+License\b|Permission is hereby granted, free of charge", head):
        return "MIT"
    if re.search(r"(?i)Apache\s+License.*Version\s+2\.0", head, re.DOTALL):
        return "APACHE-2.0"
    if re.search(r"(?i)GNU\s+AFFERO\s+GENERAL\s+PUBLIC\s+LICENSE", head):
        return "AGPL-3.0"
    if re.search(r"(?i)GNU\s+GENERAL\s+PUBLIC\s+LICENSE.*Version\s+3", head, re.DOTALL):
        return "GPL-3.0"
    if re.search(r"(?i)GNU\s+GENERAL\s+PUBLIC\s+LICENSE.*Version\s+2", head, re.DOTALL):
        return "GPL-2.0"
    if re.search(r"(?i)BSD\s+3-Clause|Redistribution and use in source and binary forms", head):
        return "BSD-3-CLAUSE"
    if re.search(r"(?i)ISC\s+License", head):
        return "ISC"
    if re.search(r"(?i)Mozilla\s+Public\s+License.*2\.0", head, re.DOTALL):
        return "MPL-2.0"
    if re.search(r"(?i)proprietary|all\s+rights\s+reserved\.\s+no\s+redistribution", head):
        return "PROPRIETARY"
    return None


def _write_quarantined_files(
    qdir: Path,
    entries: List[Tuple[str, bytes]],
    cfg: FoundryConfig,
) -> List[PolicyFinding]:
    """Validate and write raw (rel_path, bytes) entries strictly inside qdir. Never executes anything."""
    qdir.mkdir(parents=True, exist_ok=True)
    _clear_dir(qdir)

    findings: List[PolicyFinding] = []
    if len(entries) > cfg.acquisition_max_files:
        findings.append(
            PolicyFinding(
                severity="critical",
                code="archive_file_limit",
                detail=f"Package has {len(entries)} files (limit {cfg.acquisition_max_files})",
            )
        )
        return findings

    total_bytes = 0
    seen_lower: set[str] = set()
    for raw_rel, data in entries:
        try:
            safe_rel = validate_relative_package_path(raw_rel, max_depth=cfg.acquisition_max_depth)
        except ValueError as exc:
            findings.append(
                PolicyFinding(severity="critical", code="path_traversal", detail=str(exc), file=str(raw_rel))
            )
            continue

        if safe_rel.lower() in seen_lower:
            findings.append(
                PolicyFinding(
                    severity="high",
                    code="case_collision",
                    detail=f"Case-colliding file path in package: {safe_rel}",
                    file=safe_rel,
                )
            )
            continue
        seen_lower.add(safe_rel.lower())

        if len(data) > cfg.acquisition_max_file_bytes:
            findings.append(
                PolicyFinding(
                    severity="high",
                    code="file_size_limit",
                    detail=f"File {safe_rel} ({len(data)} bytes) exceeds {cfg.acquisition_max_file_bytes} byte cap",
                    file=safe_rel,
                )
            )
            continue

        total_bytes += len(data)
        if total_bytes > cfg.acquisition_max_total_bytes:
            findings.append(
                PolicyFinding(
                    severity="critical",
                    code="archive_size_limit",
                    detail=f"Package total size exceeds {cfg.acquisition_max_total_bytes} byte cap",
                )
            )
            break

        dest = qdir / Path(*safe_rel.split("/"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        ensure_contained_path(qdir, dest)
        dest.write_bytes(data)

    return findings


def _load_local_fixture_entries(
    fixture_dir: Path,
    cfg: FoundryConfig,
) -> Tuple[List[Tuple[str, bytes]], List[PolicyFinding]]:
    """Read a local fixture folder into (rel_path, bytes), immediately catching symlinks/escapes/limits."""
    root = fixture_dir.resolve()
    entries: List[Tuple[str, bytes]] = []
    pre_findings: List[PolicyFinding] = []

    if not root.exists() or not root.is_dir():
        pre_findings.append(
            PolicyFinding(severity="critical", code="missing_fixture", detail=f"Fixture dir not found: {fixture_dir}")
        )
        return entries, pre_findings

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        # Check directory symlinks/junctions before recursing
        safe_dirs: List[str] = []
        for d in sorted(dirnames):
            cand_dir = dp / d
            if cand_dir.is_symlink() or (hasattr(cand_dir, "is_junction") and cand_dir.is_junction()):
                pre_findings.append(
                    PolicyFinding(
                        severity="critical",
                        code="unsafe_symlink",
                        detail=f"Symlink/junction directory blocked in package: {d}",
                        file=d,
                    )
                )
            else:
                safe_dirs.append(d)
        dirnames[:] = safe_dirs

        for fn in sorted(filenames):
            fpath = dp / fn
            rel = str(fpath.relative_to(root)).replace("\\", "/")
            if fpath.is_symlink():
                pre_findings.append(
                    PolicyFinding(
                        severity="critical",
                        code="unsafe_symlink",
                        detail=f"Symlink file blocked in package: {rel}",
                        file=rel,
                    )
                )
                continue
            try:
                ensure_contained_path(root, fpath)
                entries.append((rel, fpath.read_bytes()))
            except Exception as exc:
                pre_findings.append(
                    PolicyFinding(severity="critical", code="path_traversal", detail=str(exc), file=rel)
                )

    return entries, pre_findings


def _fetch_github_candidate_entries(
    cand: Dict[str, Any],
    cfg: FoundryConfig,
) -> Tuple[List[Tuple[str, bytes]], List[PolicyFinding]]:
    """Read-only bounded fetch of a GitHub skill package folder at its pinned revision."""
    repo = str(cand.get("repo") or "").strip()
    revision = str(cand.get("revision") or "main").strip()
    skill_md_path = str(cand.get("path") or "SKILL.md").strip().lstrip("/")
    headers = _github_headers()

    entries: List[Tuple[str, bytes]] = []
    findings: List[PolicyFinding] = []

    if not repo or "/" not in repo:
        # Single-file fallback if download_url is present
        dl = str(cand.get("download_url") or "")
        if not dl:
            findings.append(PolicyFinding(severity="critical", code="missing_source", detail="Candidate lacks repo/download_url"))
            return entries, findings
        raw = bounded_get_bytes(dl, timeout_s=cfg.discovery_timeout_s, max_bytes=cfg.acquisition_max_file_bytes, headers=headers)
        entries.append(("SKILL.md", raw))
        return entries, findings

    # Enumerate only files within the skill's directory prefix from the pinned tree
    prefix = str(Path(skill_md_path).parent).replace("\\", "/")
    if prefix in (".", ""):
        prefix = ""
    else:
        prefix = prefix.rstrip("/") + "/"

    tree_data = bounded_get_json(
        f"https://api.github.com/repos/{repo}/git/trees/{revision}",
        timeout_s=cfg.discovery_timeout_s,
        max_bytes=cfg.discovery_max_response_bytes,
        headers=headers,
        params={"recursive": "1"},
    )
    pinned_sha = str(tree_data.get("sha") or revision)
    blobs: List[Tuple[str, str]] = []
    for item in tree_data.get("tree") or []:
        if not isinstance(item, dict) or item.get("type") != "blob":
            continue
        p = str(item.get("path") or "")
        if prefix:
            if not p.startswith(prefix):
                continue
            rel = p[len(prefix) :]
        else:
            # Root-level skill: fetch only SKILL.md + root LICENSE* to avoid pulling a whole repo
            if p == "SKILL.md" or p.upper().startswith("LICENSE"):
                rel = p
            else:
                continue
        blobs.append((rel, p))

    if len(blobs) > cfg.acquisition_max_files:
        findings.append(
            PolicyFinding(
                severity="critical",
                code="archive_file_limit",
                detail=f"Remote skill folder has {len(blobs)} files (limit {cfg.acquisition_max_files})",
            )
        )
        return entries, findings

    total = 0
    for rel, full_path in blobs:
        raw_url = f"https://raw.githubusercontent.com/{repo}/{pinned_sha}/{full_path}"
        data = bounded_get_bytes(
            raw_url,
            timeout_s=cfg.discovery_timeout_s,
            max_bytes=cfg.acquisition_max_file_bytes,
            headers=headers,
        )
        total += len(data)
        if total > cfg.acquisition_max_total_bytes:
            findings.append(
                PolicyFinding(
                    severity="critical",
                    code="archive_size_limit",
                    detail=f"Remote package exceeded {cfg.acquisition_max_total_bytes} byte limit",
                )
            )
            break
        entries.append((rel, data))

    return entries, findings


def compute_package_sha256(file_entries: List[Tuple[str, bytes]]) -> str:
    h = hashlib.sha256()
    for rel, data in sorted(file_entries, key=lambda x: x[0]):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(data)
        h.update(b"\0")
    return h.hexdigest()


def inspect_candidate(
    db: FoundryDB,
    cfg: FoundryConfig,
    candidate_id: str,
    *,
    local_dir: Optional[Path] = None,
    raw_entries: Optional[List[Tuple[str, bytes]]] = None,
    fetch_if_needed: bool = True,
    license_hint: Optional[str] = None,
    source_meta: Optional[Dict[str, Any]] = None,
) -> InspectionResult:
    """Quarantine and thoroughly inspect a candidate package before staging or promotion."""
    cand = db.get_external_candidate(candidate_id)
    if cand is None:
        if local_dir is None and raw_entries is None:
            raise ValueError(f"External candidate '{candidate_id}' not found in database.")
        meta = source_meta or {}
        cand = {
            "id": candidate_id,
            "source_id": str(meta.get("source_id") or "local_fixture"),
            "adapter": str(meta.get("adapter") or "local_fixture"),
            "name": str(meta.get("name") or (local_dir.name if local_dir else candidate_id)),
            "description": str(meta.get("description") or ""),
            "repo": str(meta.get("repo") or ""),
            "revision": str(meta.get("revision") or "local"),
            "path": str(meta.get("path") or "SKILL.md"),
            "source_url": str(meta.get("source_url") or f"fixture://{candidate_id}"),
            "download_url": "",
            "license": str(license_hint or meta.get("license") or "UNKNOWN"),
            "stars": int(meta.get("stars") or 0),
            "status": "quarantined",
        }
        candidate_id = db.upsert_external_candidate(cand)
        cand["id"] = candidate_id

    safe_cid = re.sub(r"[^A-Za-z0-9._-]", "_", candidate_id)[:64]
    qdir = cfg.quarantine_path / safe_cid

    pre_findings: List[PolicyFinding] = []
    entries: List[Tuple[str, bytes]] = []

    if raw_entries is not None:
        entries = list(raw_entries)
    elif local_dir is not None:
        entries, pre_findings = _load_local_fixture_entries(Path(local_dir), cfg)
    elif fetch_if_needed:
        if cfg.discovery_offline:
            pre_findings.append(
                PolicyFinding(
                    severity="high",
                    code="offline_mode",
                    detail="Cannot fetch remote candidate while discovery_offline=true",
                )
            )
        else:
            entries, pre_findings = _fetch_github_candidate_entries(cand, cfg)
    elif qdir.exists():
        entries, pre_findings = _load_local_fixture_entries(qdir, cfg)

    write_findings = _write_quarantined_files(qdir, entries, cfg)
    findings: List[PolicyFinding] = pre_findings + write_findings

    # Inspect all materialized quarantined files
    materialized: List[Tuple[str, bytes]] = []
    file_rows: List[Dict[str, Any]] = []
    has_scripts = False
    license_detected = str(license_hint or cand.get("license") or "UNKNOWN").strip() or "UNKNOWN"

    if qdir.exists():
        for fpath in sorted(qdir.rglob("*")):
            if not fpath.is_file():
                continue
            rel = str(fpath.relative_to(qdir)).replace("\\", "/")
            data = fpath.read_bytes()
            materialized.append((rel, data))
            file_rows.append(
                {
                    "path": rel,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
            if Path(rel).suffix.lower() in SCRIPT_EXTS:
                has_scripts = True
            findings.extend(scan_file_content(rel, data))

            # Inspect bundled LICENSE* files to resolve UNKNOWN repo license
            if Path(rel).name.upper().startswith("LICENSE"):
                det = _detect_license_from_text(data.decode("utf-8", errors="replace"))
                if det:
                    license_detected = det

    skill_md_path = qdir / "SKILL.md"
    skill_name = str(cand.get("name") or safe_cid)
    if not skill_md_path.exists():
        findings.append(
            PolicyFinding(
                severity="critical",
                code="missing_skill_md",
                detail="Quarantined package does not contain a root SKILL.md",
            )
        )
    else:
        parsed = parse_skill_file(skill_md_path)
        skill_name = parsed.name
        try:
            validate_safe_skill_name(skill_name)
        except ValueError as exc:
            findings.append(PolicyFinding(severity="critical", code="unsafe_skill_name", detail=str(exc)))
        for lf in parsed.lint_findings:
            if lf.get("severity") == "high":
                findings.append(
                    PolicyFinding(
                        severity="high",
                        code=str(lf.get("code") or "lint_high"),
                        detail=str(lf.get("detail") or ""),
                        file="SKILL.md",
                    )
                )
        # Check optional frontmatter license line if still UNKNOWN
        if license_detected.upper() == "UNKNOWN":
            fm_lic = re.search(r"(?im)^license\s*:\s*([A-Za-z0-9._-]+)", parsed.raw_text[:1000])
            if fm_lic:
                license_detected = fm_lic.group(1).strip().upper()

    pkg_sha = compute_package_sha256(materialized)

    # Duplicate / idempotency detection (by active Vault name OR identical package_sha256)
    dup_reason: Optional[str] = None
    existing_vault = db.get_skill(skill_name)
    if existing_vault is not None:
        dup_reason = f"Skill '{skill_name}' already exists in local Vault ({existing_vault['canonical_path']})"
    else:
        existing_prov = db.find_provenance_by_hash(pkg_sha)
        if existing_prov is not None:
            dup_reason = f"Identical package content (sha256={pkg_sha[:12]}) already imported as '{existing_prov['skill_name']}'"

    # Strict v3 supply-chain trust verification in quarantine before staging
    raw_rev = str(cand.get("revision") or "").strip()
    trust_rev = raw_rev if is_immutable_revision(raw_rev) else f"sha256:{pkg_sha}"
    has_immutable_prov = is_immutable_revision(trust_rev)
    has_dep_failure = any(getattr(f, "code", "") == "unresolved_dependency" for f in findings)
    trust_res = verify_package_trust(
        skill=skill_name,
        revision=trust_rev,
        package_sha=pkg_sha,
        observed_sha=pkg_sha,
        package_dir=qdir if qdir.exists() else None,
        license_name=license_detected,
        allowed_licenses=cfg.acquisition_allowed_licenses,
        blocked_licenses=cfg.acquisition_blocked_licenses,
        quarantined=True,
        provenance_verified=has_immutable_prov,
        dependencies_passed=not has_dep_failure,
        sandbox_passed=not has_scripts,
        cfg=cfg,
    )
    if not trust_res.eligible_for_review:
        for issue in trust_res.issues:
            if trust_res.reason in ("sandbox", "provenance") or issue.startswith("Broken relative reference in SKILL.md:"):
                sev = "low" if issue.startswith("Broken relative reference in SKILL.md:") else "medium"
            else:
                sev = "high"
            # Preserve structural/security findings as high severity even when mixed with sandbox holds
            if trust_res.reason == "security" and not issue.startswith("Broken relative reference in SKILL.md:") and "sandbox" not in issue.lower():
                sev = "high"
            findings.append(
                PolicyFinding(
                    severity=sev,
                    code=f"trust_{trust_res.reason}",
                    detail=issue,
                )
            )

    decision: PolicyDecision = evaluate_package_policy(
        cfg,
        findings=findings,
        license_detected=license_detected,
        has_scripts=has_scripts,
        duplicate_reason=dup_reason,
    )

    db.record_inspection_report(
        candidate_id=candidate_id,
        package_sha256=pkg_sha,
        verdict=decision.verdict,
        risk_level=decision.risk_level,
        findings=decision.findings,
        files=file_rows,
        license_detected=license_detected,
    )
    new_status = "blocked" if decision.verdict == "BLOCK" else "inspected"
    db.update_external_candidate_status(
        candidate_id,
        new_status,
        content_fingerprint=pkg_sha,
        license_detected=license_detected,
    )

    return InspectionResult(
        candidate_id=candidate_id,
        skill_name=skill_name,
        quarantine_dir=str(qdir),
        package_sha256=pkg_sha,
        license_detected=license_detected,
        verdict=decision.verdict,
        risk_level=decision.risk_level,
        allow_auto_promote=decision.allow_auto_promote,
        has_scripts=has_scripts,
        file_count=len(file_rows),
        total_bytes=sum(int(r["bytes"]) for r in file_rows),
        files=file_rows,
        reasons=decision.reasons,
        findings=decision.findings,
    )


def acquire_candidate(
    db: FoundryDB,
    cfg: FoundryConfig,
    candidate_id: str,
    *,
    local_dir: Optional[Path] = None,
    raw_entries: Optional[List[Tuple[str, bytes]]] = None,
    promote: bool = False,
    allow_review_override: bool = False,
    license_hint: Optional[str] = None,
    source_meta: Optional[Dict[str, Any]] = None,
    ollama_client: Optional[Any] = None,
) -> AcquisitionResult:
    """Quarantine -> Inspect -> Policy Gate -> Stage -> (optional) Transactional Promote & Reindex."""
    insp = inspect_candidate(
        db,
        cfg,
        candidate_id,
        local_dir=local_dir,
        raw_entries=raw_entries,
        fetch_if_needed=True,
        license_hint=license_hint,
        source_meta=source_meta,
    )

    if insp.verdict == "BLOCK":
        return AcquisitionResult(
            status="BLOCKED",
            candidate_id=insp.candidate_id,
            skill_name=insp.skill_name,
            verdict=insp.verdict,
            risk_level=insp.risk_level,
            package_sha256=insp.package_sha256,
            license_detected=insp.license_detected,
            reasons=insp.reasons,
            findings=insp.findings,
        )

    # Stage validated package with immutable per-file SHA-256 pins + PROVENANCE.json
    cand = db.get_external_candidate(insp.candidate_id) or {}
    uniq = hashlib.sha256(f"{insp.candidate_id}|{time.time_ns()}|{os.getpid()}".encode("utf-8")).hexdigest()[:8]
    run_id = time.strftime("acquire-%Y%m%d-%H%M%S") + f"-{uniq}"
    stage_dir = cfg.staging_path / run_id
    pkg_stage_dir = stage_dir / "packages" / insp.skill_name
    pkg_stage_dir.mkdir(parents=True, exist_ok=True)

    qdir = Path(insp.quarantine_dir)
    for frow in insp.files:
        rel = frow["path"]
        src_file = ensure_contained_path(qdir, qdir / Path(*rel.split("/")))
        dst_file = ensure_contained_path(pkg_stage_dir, pkg_stage_dir / Path(*rel.split("/")))
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)

    provenance_doc = {
        "skill_name": insp.skill_name,
        "origin_type": "external_acquired",
        "candidate_id": insp.candidate_id,
        "source_id": cand.get("source_id", ""),
        "source_url": cand.get("source_url", ""),
        "repo": cand.get("repo", ""),
        "revision": cand.get("revision", ""),
        "path": cand.get("path", ""),
        "license": insp.license_detected,
        "package_sha256": insp.package_sha256,
        "verdict": insp.verdict,
        "risk_level": insp.risk_level,
        "staged_at": time.time(),
    }
    (stage_dir / f"PROVENANCE.{insp.skill_name}.json").write_text(
        json.dumps(provenance_doc, indent=2) + "\n", encoding="utf-8"
    )

    requires_review = insp.verdict == "HOLD_REVIEW"
    skill_md_row = next((f for f in insp.files if f["path"] == "SKILL.md"), {})
    manifest = {
        "schema": "skillfoundry-staging",
        "schema_version": 2,
        "kind": "acquire_package",
        "run_id": run_id,
        "created_at": time.time(),
        "skills": [
            {
                "skill_name": insp.skill_name,
                "change_type": "acquire_package",
                "package_dir": f"packages/{insp.skill_name}",
                "proposed_file": f"packages/{insp.skill_name}/SKILL.md",
                "live_skill_path": str(cfg.vault_path / insp.skill_name / "SKILL.md"),
                "sha256": skill_md_row.get("sha256", ""),
                "live_sha256": "",
                "package_sha256": insp.package_sha256,
                "files": insp.files,
                "provenance": provenance_doc,
                "requires_review": requires_review,
                "reason": "; ".join(insp.reasons),
            }
        ],
    }
    (stage_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    db.update_external_candidate_status(insp.candidate_id, "staged")

    if not promote:
        return AcquisitionResult(
            status="PENDING_REVIEW" if requires_review else "STAGED",
            candidate_id=insp.candidate_id,
            skill_name=insp.skill_name,
            verdict=insp.verdict,
            risk_level=insp.risk_level,
            package_sha256=insp.package_sha256,
            license_detected=insp.license_detected,
            staging_dir=str(stage_dir),
            run_id=run_id,
            promoted=False,
            reasons=insp.reasons,
            findings=insp.findings,
        )

    if requires_review and not allow_review_override:
        return AcquisitionResult(
            status="PENDING_REVIEW",
            candidate_id=insp.candidate_id,
            skill_name=insp.skill_name,
            verdict=insp.verdict,
            risk_level=insp.risk_level,
            package_sha256=insp.package_sha256,
            license_detected=insp.license_detected,
            staging_dir=str(stage_dir),
            run_id=run_id,
            promoted=False,
            reasons=insp.reasons + ["Held in staging: explicit review override required to promote HOLD_REVIEW candidate."],
            findings=insp.findings,
        )

    recorded_val = db.get_latest_validation_for_sha(insp.skill_name, insp.package_sha256)
    if recorded_val is None or int(recorded_val.get("passed", 0)) != 1:
        val_reason = (
            "Held in staging: missing passing validation evidence for exact package digest."
            if recorded_val is None
            else "Held in staging: recorded validation evidence for exact package digest did not pass."
        )
        return AcquisitionResult(
            status="PENDING_REVIEW",
            candidate_id=insp.candidate_id,
            skill_name=insp.skill_name,
            verdict=insp.verdict,
            risk_level=insp.risk_level,
            package_sha256=insp.package_sha256,
            license_detected=insp.license_detected,
            staging_dir=str(stage_dir),
            run_id=run_id,
            promoted=False,
            reasons=insp.reasons + [val_reason],
            findings=insp.findings,
        )

    promo = promote_staged_package(
        db,
        cfg,
        staging_dir=stage_dir,
        skill_name=insp.skill_name,
        ollama_client=ollama_client,
    )
    db.update_external_candidate_status(insp.candidate_id, "acquired")

    return AcquisitionResult(
        status="ACQUIRED",
        candidate_id=insp.candidate_id,
        skill_name=insp.skill_name,
        verdict=insp.verdict,
        risk_level=insp.risk_level,
        package_sha256=insp.package_sha256,
        license_detected=insp.license_detected,
        staging_dir=str(stage_dir),
        run_id=run_id,
        promoted=True,
        vault_path=promo["vault_path"],
        vault_commit=promo.get("vault_commit"),
        reasons=insp.reasons,
        findings=insp.findings,
    )
