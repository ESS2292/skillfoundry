"""Phase D (U05 Selective Discovery & U08 Rich Missing-Skill Creation)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from skillfoundry.adapters.local_dir import LocalDirectoryDiscoveryAdapter
from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.discovery import sanitize_discovery_query
from skillfoundry.indexer import parse_skill_file
from skillfoundry.policy import (
    ensure_contained_path,
    scan_file_content,
    validate_relative_package_path,
    validate_safe_skill_name,
)
from skillfoundry.semver_docs import append_changelog_text, generate_skill_card_md
from skillfoundry.v3.composer import compose_skill_sequence
from skillfoundry.v3.decompose import extract_capability_tokens
from skillfoundry.v3.identity import (
    build_and_validate_manifest,
    compute_package_digests,
    parse_markdown_sections,
)
from skillfoundry.v3.ranking import rank_eligible_candidates
from skillfoundry.v3.trust import verify_package_trust

_HARDCODED_ABS_PATH_RE = re.compile(r"(?i)(?:[A-Z]:\\Users\\|/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/)")
_REF_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def selective_discover_v3(
    *,
    intent: str,
    mandatory: Sequence[str],
    catalog: Sequence[Dict[str, Any]],
    discovery_allowed: bool,
    offline: bool,
    approved_sources: Sequence[str],
    registry_entries: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """U05: Local-first selective discovery prioritizing capability usefulness over star popularity."""
    mand = [str(m).strip() for m in mandatory if str(m).strip()]
    mand_low = {m.lower() for m in mand}

    # 1. Local-first check: never access any registry when active local skills satisfy mandatory needs
    if catalog:
        if len(mand) <= 1:
            local_res = rank_eligible_candidates(catalog, mandatory=mand, budget=8000)
            if local_res["action"] == "select" and local_res["skills"]:
                return {
                    "action": "select",
                    "skills": local_res["skills"],
                    "candidates": [],
                    "registry_reads": 0,
                    "sanitized_query": "",
                }
        else:
            comp_res = compose_skill_sequence(catalog, mandatory=mand, budget=8000)
            if comp_res["action"] in ("select", "compose") and comp_res["skills"]:
                return {
                    "action": comp_res["action"],
                    "skills": comp_res["skills"],
                    "candidates": [],
                    "registry_reads": 0,
                    "sanitized_query": "",
                }

    # 2. Policy & offline guard
    if not discovery_allowed or offline:
        return {
            "action": "abstain",
            "skills": [],
            "candidates": [],
            "registry_reads": 0,
            "reason": "offline" if offline else "discovery_disabled",
        }

    sanitized, redactions = sanitize_discovery_query(intent)
    if len(sanitized) < 2 and not mand:
        return {
            "action": "abstain",
            "skills": [],
            "candidates": [],
            "registry_reads": 0,
            "redactions": redactions,
            "reason": "empty_sanitized_query",
        }

    approved_set = {str(s).strip() for s in approved_sources if str(s).strip()}
    if not approved_set:
        return {
            "action": "abstain",
            "skills": [],
            "candidates": [],
            "registry_reads": 0,
            "reason": "no_approved_sources",
        }

    # Count distinct approved source lookups performed
    registry_reads = len(approved_set)
    q_toks = set(extract_capability_tokens(f"{sanitized} {' '.join(mand)}"))
    active_names = {str(x.get("skill") or x.get("name")).lower() for x in catalog}

    scored_candidates: List[Tuple[float, str]] = []
    for entry in registry_entries:
        src = str(entry.get("source") or entry.get("source_id") or "")
        if src not in approved_set:
            continue
        sname = str(entry.get("skill") or entry.get("name") or "").strip()
        if not sname or sname.lower() in active_names:
            continue

        provides = {str(p).strip().lower() for p in (entry.get("provides") or entry.get("capabilities") or [])}
        desc = str(entry.get("description") or "")
        entry_toks = provides | set(extract_capability_tokens(f"{sname} {desc}"))

        if mand_low:
            cov_hits = len(mand_low & provides) if provides else len(mand_low & entry_toks)
            if cov_hits == 0:
                continue
            usefulness = cov_hits / len(mand_low)
        else:
            overlap = len(q_toks & entry_toks)
            if q_toks and overlap == 0:
                continue
            usefulness = overlap / max(1, len(q_toks))

        stars = max(0, int(entry.get("stars") or 0))
        pop_bonus = min(1.0, math.log1p(stars) / 12.0)
        # Usefulness (88%) strictly dominates popularity (12%)
        total_score = 0.88 * usefulness + 0.12 * pop_bonus
        scored_candidates.append((total_score, sname))

    scored_candidates.sort(key=lambda x: (-x[0], x[1]))
    winner_names = [name for _, name in scored_candidates]
    return {
        "action": "pending" if winner_names else "abstain",
        "skills": [],
        "candidates": winner_names,
        "registry_reads": registry_reads,
        "sanitized_query": sanitized,
        "redactions": redactions,
    }


def create_rich_skill_package_v3(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    intent: str,
    skill_name: str,
    creation_allowed: bool = True,
    catalog: Sequence[Dict[str, Any]] = (),
    package_files: Optional[Dict[str, str]] = None,
    requirements: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """U08: Validate & stage a rich multi-file skill package (SKILL.md, references/*, tests/cases.json, v3 manifest). Never auto-activates."""
    if not creation_allowed:
        return {
            "status": "rejected",
            "active": False,
            "reason": "creation_disabled",
            "stage_writes": 0,
        }

    try:
        safe_name = validate_safe_skill_name(skill_name)
    except ValueError:
        return {
            "status": "rejected",
            "active": False,
            "reason": "unsafe_skill_name",
            "stage_writes": 0,
        }

    existing_names = {str(x.get("skill") or x.get("name")).lower() for x in catalog} | {
        s["name"].lower() for s in db.list_all_skills(include_embeddings=False)
    }
    if safe_name.lower() in existing_names:
        return {
            "status": "rejected",
            "active": False,
            "reason": "duplicate_skill",
            "stage_writes": 0,
        }

    # Build rich multi-file package if caller did not supply explicit package_files
    if package_files is None:
        reqs = list(requirements or [f"Execute {intent} step-by-step and verify every output."])
        steps_md = "\n".join(f"{i}. {r}" for i, r in enumerate(reqs, start=1))
        package_files = {
            "SKILL.md": (
                f"---\nname: {safe_name}\n"
                f"description: \"Execute and verify {intent.strip().rstrip('.')}. Do not use for unrelated tasks.\"\n---\n"
                f"# When to use\nUse for: {intent.strip()}. Never fabricate unverified data. See [checklist](references/checklist.md).\n"
                f"# Steps\n{steps_md}\n"
                f"# Verification\n- Check every output field against input constraints and report omissions.\n"
            ),
            "references/checklist.md": f"# Verification Checklist for {safe_name}\n- Confirm preconditions and edge cases.\n",
            "tests/cases.json": json.dumps(
                [{"id": "case-1", "intent": intent, "check": "Must verify outputs without fabricating data."}],
                indent=2,
            ),
        }

    if "SKILL.md" not in package_files:
        return {
            "status": "rejected",
            "active": False,
            "reason": "missing_skill_md",
            "stage_writes": 0,
        }

    # Pre-validate all in-memory package paths, payloads, portability, references, and test cases BEFORE writing to staging!
    normalized_entries: List[Tuple[str, bytes]] = []
    rel_map: Dict[str, str] = {}
    for raw_rel, text_val in package_files.items():
        try:
            safe_rel = validate_relative_package_path(raw_rel, max_depth=cfg.acquisition_max_depth)
        except ValueError:
            return {
                "status": "rejected",
                "active": False,
                "reason": "invalid_path",
                "stage_writes": 0,
            }
        raw_bytes = text_val.encode("utf-8") if isinstance(text_val, str) else bytes(text_val)
        for pf in scan_file_content(safe_rel, raw_bytes):
            if pf.severity in ("critical", "high"):
                return {
                    "status": "rejected",
                    "active": False,
                    "reason": f"security:{pf.code}",
                    "stage_writes": 0,
                }
        decoded = raw_bytes.decode("utf-8", errors="replace")
        if _HARDCODED_ABS_PATH_RE.search(decoded):
            return {
                "status": "rejected",
                "active": False,
                "reason": "non_portable_path",
                "stage_writes": 0,
            }
        rel_map[safe_rel] = decoded
        normalized_entries.append((safe_rel, raw_bytes))

    skill_md_text = rel_map["SKILL.md"]
    # Check relative markdown links inside SKILL.md exist in rel_map
    for target in _REF_LINK_RE.findall(skill_md_text):
        t = target.strip().split("#")[0].replace("\\", "/").lstrip("./")
        if not t or "://" in t or t.startswith("mailto:"):
            continue
        if t not in rel_map:
            return {
                "status": "rejected",
                "active": False,
                "reason": "missing_reference",
                "stage_writes": 0,
            }

    if "tests/cases.json" in rel_map:
        try:
            parsed_cases = json.loads(rel_map["tests/cases.json"])
            if not isinstance(parsed_cases, list) or not parsed_cases:
                raise ValueError("tests/cases.json must be a non-empty JSON list")
        except Exception:
            return {
                "status": "rejected",
                "active": False,
                "reason": "invalid_tests",
                "stage_writes": 0,
            }

    # Attach generated SKILL_CARD.md and initial semver 1.0.0 CHANGELOG.md if not already supplied
    if "SKILL_CARD.md" not in rel_map:
        card_text = generate_skill_card_md(
            skill_md_text,
            skill_name=safe_name,
            semver="1.0.0",
            package_files=list(rel_map.keys()) + ["SKILL_CARD.md", "CHANGELOG.md"],
        )
        rel_map["SKILL_CARD.md"] = card_text
        normalized_entries.append(("SKILL_CARD.md", card_text.encode("utf-8")))
    if "CHANGELOG.md" not in rel_map:
        cl_text = append_changelog_text(
            "",
            skill_name=safe_name,
            semver_after="1.0.0",
            bump_type="minor",
            change_type="create_skill_v3",
            summary=f"Created rich v3 skill package for '{intent[:120]}'",
        )
        rel_map["CHANGELOG.md"] = cl_text
        normalized_entries.append(("CHANGELOG.md", cl_text.encode("utf-8")))

    pkg_sha, entry_sha, files_meta = compute_package_digests(normalized_entries)
    sections = parse_markdown_sections(skill_md_text)
    v3_manifest = build_and_validate_manifest(
        skill=safe_name,
        version=1,
        entry_sha=entry_sha,
        package_sha=pkg_sha,
        files=files_meta,
        sections=sections,
        origin="created",
        source_revision=f"sha256:{pkg_sha}",
        license_name="MIT",
        capabilities=extract_capability_tokens(f"{safe_name} {intent}"),
    )

    # Quarantine-first trust & security verification before staging
    uniq = hashlib.sha256(f"{safe_name}|{pkg_sha}|{time.time_ns()}|{os.getpid()}".encode("utf-8")).hexdigest()[:8]
    run_id = time.strftime("create-v3-%Y%m%d-%H%M%S") + f"-{uniq}"
    q_dir = cfg.quarantine_path / run_id / safe_name
    q_dir.mkdir(parents=True, exist_ok=True)
    for safe_rel, raw_bytes in normalized_entries:
        q_dst = ensure_contained_path(q_dir, q_dir / Path(*safe_rel.split("/")))
        q_dst.parent.mkdir(parents=True, exist_ok=True)
        q_dst.write_bytes(raw_bytes)

    trust_res = verify_package_trust(
        skill=safe_name,
        revision=f"sha256:{pkg_sha}",
        package_sha=pkg_sha,
        observed_sha=pkg_sha,
        package_dir=q_dir,
        license_name="MIT",
        allowed_licenses=cfg.acquisition_allowed_licenses,
        blocked_licenses=cfg.acquisition_blocked_licenses,
        quarantined=True,
        provenance_verified=True,
        dependencies_passed=True,
        sandbox_passed=True,
        cfg=cfg,
    )
    if not trust_res.eligible_for_review:
        return {
            "status": "rejected",
            "active": False,
            "reason": f"trust:{trust_res.reason}",
            "issues": trust_res.issues,
            "stage_writes": 0,
        }

    # Materialize verified candidate strictly into staging (active=False, live_writes=0)
    stage_dir = cfg.staging_path / run_id
    pkg_dir = stage_dir / "packages" / safe_name
    pkg_dir.mkdir(parents=True, exist_ok=True)

    for safe_rel, raw_bytes in normalized_entries:
        dst = ensure_contained_path(pkg_dir, pkg_dir / Path(*safe_rel.split("/")))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw_bytes)

    (stage_dir / "v3.manifest.json").write_text(
        json.dumps(v3_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    staging_manifest = {
        "schema": "skillfoundry-staging",
        "schema_version": 3,
        "kind": "create_skill_v3",
        "run_id": run_id,
        "created_at": time.time(),
        "skills": [
            {
                "skill_name": safe_name,
                "change_type": "create_skill",
                "package_dir": f"packages/{safe_name}",
                "proposed_file": f"packages/{safe_name}/SKILL.md",
                "live_skill_path": str(cfg.vault_path / safe_name / "SKILL.md"),
                "sha256": entry_sha,
                "live_sha256": "",
                "package_sha256": pkg_sha,
                "files": files_meta,
                "v3_manifest": v3_manifest,
                "requires_review": True,
                "reason": f"Created rich v3 skill package for '{intent[:120]}'",
            }
        ],
    }
    (stage_dir / "manifest.json").write_text(json.dumps(staging_manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "status": "staged",
        "active": False,
        "skill": safe_name,
        "run_id": run_id,
        "staging_dir": str(stage_dir),
        "package_sha": pkg_sha,
        "manifest": v3_manifest,
        "stage_writes": 1,
    }
