"""Phase C Skill Creation: local/harness-backed authoring, deterministic validation, and staging."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.judge import _extract_json_object
from skillfoundry.policy import ensure_contained_path, scan_file_content, validate_safe_skill_name
from skillfoundry.promoter import promote_staged_package
from skillfoundry.semver_docs import append_changelog_text, generate_skill_card_md
from skillfoundry.v3.identity import compute_dir_digests
from skillfoundry.v3.trust import verify_package_trust
from skillfoundry.validation import ValidationReport, validate_skill_package


class CreatorClient(Protocol):
    def embed(self, text: str, *, model: Optional[str] = None, keep_alive: Optional[str] = None) -> List[float]: ...
    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        keep_alive: Optional[str] = None,
        timeout_s: Optional[float] = None,
        json_mode: bool = False,
    ) -> str: ...


@dataclass
class CreationResult:
    status: str  # "STAGED" | "CREATED" | "VALIDATION_FAILED"
    skill_name: str
    run_id: str
    staging_dir: str
    passed: bool
    promoted: bool
    baseline_score: float
    candidate_score: float
    delta_score: float
    validation: Dict[str, Any]
    vault_path: Optional[str] = None
    vault_commit: Optional[str] = None
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _slugify_name(intent: str, explicit_name: Optional[str]) -> str:
    if explicit_name:
        return validate_safe_skill_name(explicit_name.strip().lower().replace(" ", "-"))
    tokens = re.findall(r"[a-z0-9]+", intent.lower())
    stop = {"a", "an", "the", "for", "with", "and", "to", "of", "in", "on", "create", "build", "make", "skill"}
    core = [t for t in tokens if t not in stop][:4] or tokens[:3] or ["custom", "skill"]
    return validate_safe_skill_name("-".join(core))


def _render_deterministic_skill_md(
    skill_name: str,
    intent: str,
    requirements: List[str],
    constraints: List[str],
) -> str:
    reqs = requirements or [f"Execute `{skill_name}` tasks accurately for: {intent}"]
    cons = constraints or ["Verify all outputs before claiming completion", "Do not hardcode machine-specific paths or secrets"]
    desc = f"Use when tasked with {intent.strip().rstrip('.')}. Do NOT use for unrelated domains."
    if len(desc) > 220:
        desc = desc[:217].rsplit(" ", 1)[0] + "."
    req_bullets = "\n".join(f"{i}. {r}" for i, r in enumerate(reqs, start=1))
    con_bullets = "\n".join(f"- {c}" for c in cons)
    return (
        f"---\n"
        f"name: {skill_name}\n"
        f"description: {json.dumps(desc)}\n"
        f"---\n\n"
        f"# {skill_name.replace('-', ' ').title()}\n\n"
        f"## When to Use\n"
        f"- Use when: {intent.strip()}\n"
        f"- Do NOT use for unrelated domains or general chat.\n\n"
        f"## Workflow\n"
        f"{req_bullets}\n\n"
        f"## Guardrails & Verification\n"
        f"{con_bullets}\n"
        f"- Verify output against concrete acceptance criteria and report edge-case failures clearly.\n"
    )


def _author_skill_with_client(
    client: Optional[CreatorClient],
    cfg: FoundryConfig,
    skill_name: str,
    intent: str,
    requirements: List[str],
    constraints: List[str],
    reference_notes: str,
) -> tuple[str, List[str]]:
    """Use local LLM/harness to author SKILL.md + independent eval prompts, with deterministic fallback."""
    if client is not None:
        prompt = (
            "Author a concise, high-signal agent SKILL.md in Anthropic skill format.\n"
            "Rules:\n"
            "1. YAML frontmatter MUST have `name` and a quoted sharp `description` with a 'Do NOT use for...' boundary.\n"
            "2. Body MUST have `## When to Use`, numbered `## Workflow` steps, and `## Guardrails & Verification`.\n"
            "3. Never include hardcoded user paths, secrets, or shell-install one-liners.\n"
            'Return ONLY JSON: {"skill_md": "<full markdown>", "eval_prompts": ["<test 1>", "<test 2>", "<test 3>"]}\n\n'
            f"Skill name: {skill_name}\n"
            f"Goal: {intent}\n"
            f"Requirements: {json.dumps(requirements)}\n"
            f"Constraints: {json.dumps(constraints)}\n"
            f"Trusted notes: {reference_notes[:1200]}"
        )
        try:
            raw = client.chat(
                [
                    {"role": "system", "content": "You author clean, portable, verifiable SKILL.md files. Output strict JSON."},
                    {"role": "user", "content": prompt},
                ],
                model=cfg.judge_model,
                keep_alive="0",
                timeout_s=cfg.judge_timeout_s,
                json_mode=True,
            )
            obj = _extract_json_object(raw)
            md = str(obj.get("skill_md") or "").strip()
            prompts = [str(p).strip() for p in (obj.get("eval_prompts") or []) if str(p).strip()]
            if md.startswith("---") and len(md) > 120:
                return md + ("\n" if not md.endswith("\n") else ""), prompts
        except Exception:
            pass

    md = _render_deterministic_skill_md(skill_name, intent, requirements, constraints)
    prompts = [
        f"Perform {intent} following all required steps.",
        f"Handle edge cases and verification for {intent}.",
    ]
    return md, prompts


def create_skill(
    db: FoundryDB,
    cfg: FoundryConfig,
    intent: str,
    *,
    skill_name: Optional[str] = None,
    requirements: Optional[List[str]] = None,
    constraints: Optional[List[str]] = None,
    reference_notes: str = "",
    client: Optional[CreatorClient] = None,
    override_skill_md: Optional[str] = None,
    run_behavioral: bool = False,
    promote: bool = False,
    ollama_client: Optional[Any] = None,
) -> CreationResult:
    """Author a new skill package in staging, validate it against baseline, and optionally promote if passed."""
    sname = _slugify_name(intent, skill_name)
    reqs = list(requirements or [])
    cons = list(constraints or [])

    if override_skill_md is not None:
        skill_md_text = override_skill_md
        eval_prompts = [f"Apply {sname} to {intent}."]
    else:
        skill_md_text, eval_prompts = _author_skill_with_client(
            client, cfg, sname, intent, reqs, cons, reference_notes
        )

    uniq = hashlib.sha256(f"{sname}|{time.time_ns()}|{os.getpid()}".encode("utf-8")).hexdigest()[:8]
    run_id = time.strftime("create-%Y%m%d-%H%M%S") + f"-{uniq}"

    # 1. Materialize & scan strictly in QUARANTINE first (never stage unverified content!)
    q_pkg_dir = cfg.quarantine_path / run_id / sname
    q_pkg_dir.mkdir(parents=True, exist_ok=True)
    q_skill_md = q_pkg_dir / "SKILL.md"
    q_skill_md.write_text(skill_md_text, encoding="utf-8")

    # Generate concise human-readable SKILL_CARD.md and initial semver 1.0.0 CHANGELOG.md
    card_md = generate_skill_card_md(
        skill_md_text,
        skill_name=sname,
        semver="1.0.0",
        package_files=["SKILL.md", "SKILL_CARD.md", "CHANGELOG.md"],
    )
    (q_pkg_dir / "SKILL_CARD.md").write_text(card_md, encoding="utf-8")
    init_sha = hashlib.sha256(q_skill_md.read_bytes()).hexdigest()
    changelog_md = append_changelog_text(
        "",
        skill_name=sname,
        semver_after="1.0.0",
        bump_type="minor",
        change_type="create_skill",
        summary=f"Initial skill creation for: {intent[:200]}",
        sha256=init_sha,
    )
    (q_pkg_dir / "CHANGELOG.md").write_text(changelog_md, encoding="utf-8")

    # Quarantine security & trust verification gate before staging
    q_pkg_sha, _, q_files_meta = compute_dir_digests(q_pkg_dir)
    trust_res = verify_package_trust(
        skill=sname,
        revision=f"sha256:{q_pkg_sha}",
        package_sha=q_pkg_sha,
        observed_sha=q_pkg_sha,
        package_dir=q_pkg_dir,
        license_name="MIT",
        allowed_licenses=cfg.acquisition_allowed_licenses,
        blocked_licenses=cfg.acquisition_blocked_licenses,
        quarantined=True,
        provenance_verified=True,
        dependencies_passed=True,
        sandbox_passed=True,
        cfg=cfg,
    )

    # Validate before copying to staging / promotion! Failed candidates NEVER activate or get a staging manifest.
    val: ValidationReport = validate_skill_package(
        db,
        cfg,
        q_pkg_dir,
        target_type="created",
        client=client,
        run_behavioral=run_behavioral,
        eval_prompts=eval_prompts,
    )
    if not trust_res.eligible_for_review:
        val.passed = False
        val.security_ok = False
        for issue in trust_res.issues:
            if issue not in val.issues:
                val.issues.append(f"[quarantine:{trust_res.reason}] {issue}")

    stage_dir = cfg.staging_path / run_id
    skill_bytes = q_skill_md.read_bytes()
    skill_sha = hashlib.sha256(skill_bytes).hexdigest()
    provenance_doc = {
        "skill_name": val.target_name or sname,
        "origin_type": "locally_created",
        "intent": intent,
        "license": "MIT",
        "semver": "1.0.0",
        "package_sha256": val.package_sha256,
        "validation_passed": val.passed,
        "baseline_score": val.baseline_score,
        "candidate_score": val.candidate_score,
        "created_at": time.time(),
    }

    if val.passed:
        pkg_dir = stage_dir / "packages" / sname
        pkg_dir.mkdir(parents=True, exist_ok=True)
        for fmeta in q_files_meta:
            rel = fmeta["path"]
            src_f = ensure_contained_path(q_pkg_dir, q_pkg_dir / Path(*rel.split("/")))
            dst_f = ensure_contained_path(pkg_dir, pkg_dir / Path(*rel.split("/")))
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)

        (stage_dir / f"PROVENANCE.{val.target_name}.json").write_text(
            json.dumps(provenance_doc, indent=2) + "\n", encoding="utf-8"
        )
        manifest = {
            "schema": "skillfoundry-staging",
            "schema_version": 2,
            "kind": "create_skill",
            "run_id": run_id,
            "created_at": time.time(),
            "skills": [
                {
                    "skill_name": val.target_name,
                    "change_type": "create_skill",
                    "package_dir": f"packages/{sname}",
                    "proposed_file": f"packages/{sname}/SKILL.md",
                    "live_skill_path": str(cfg.vault_path / val.target_name / "SKILL.md"),
                    "sha256": skill_sha,
                    "live_sha256": "",
                    "package_sha256": val.package_sha256,
                    "semver_after": "1.0.0",
                    "bump_type": "minor",
                    "files": q_files_meta,
                    "provenance": provenance_doc,
                    "requires_review": False,
                    "reason": f"Created & validated (baseline={val.baseline_score:.2f} -> candidate={val.candidate_score:.2f})",
                }
            ],
        }
        (stage_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if not val.passed:
        return CreationResult(
            status="VALIDATION_FAILED",
            skill_name=val.target_name or sname,
            run_id=run_id,
            staging_dir=str(stage_dir),
            passed=False,
            promoted=False,
            baseline_score=val.baseline_score,
            candidate_score=val.candidate_score,
            delta_score=val.delta_score,
            validation=val.to_dict(),
            issues=val.issues,
        )

    if not promote:
        return CreationResult(
            status="STAGED",
            skill_name=val.target_name,
            run_id=run_id,
            staging_dir=str(stage_dir),
            passed=True,
            promoted=False,
            baseline_score=val.baseline_score,
            candidate_score=val.candidate_score,
            delta_score=val.delta_score,
            validation=val.to_dict(),
        )

    # Independent human approval is required for live vault installation (Revision 5 / Section 2).
    # Automated creation always stops at staging even when promote=True.
    return CreationResult(
        status="PENDING_REVIEW",
        skill_name=val.target_name,
        run_id=run_id,
        staging_dir=str(stage_dir),
        passed=True,
        promoted=False,
        baseline_score=val.baseline_score,
        candidate_score=val.candidate_score,
        delta_score=val.delta_score,
        validation=val.to_dict(),
        issues=["Held in staging: independent human approval is required before installing into the live vault."],
    )
