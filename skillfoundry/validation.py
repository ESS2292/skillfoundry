"""Phase C Deterministic Package Validation & Baseline Comparison."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import parse_skill_file
from skillfoundry.judge import _extract_json_object
from skillfoundry.policy import (
    SCRIPT_EXTS,
    ensure_contained_path,
    scan_file_content,
    validate_relative_package_path,
    validate_safe_skill_name,
)
from skillfoundry.retrieval import cosine_similarity
from skillfoundry.sandbox import pack_skill_for_context, run_sandbox_suite

_HARDCODED_ABS_PATH_RE = re.compile(r"(?i)(?:[A-Z]:\\Users\\|/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/)")
_REF_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


class ValidationLLMClient(Protocol):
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
class ValidationReport:
    target_name: str
    target_type: str  # "package" | "created" | "revised"
    package_sha256: str
    passed: bool
    schema_ok: bool
    security_ok: bool
    portability_ok: bool
    redundancy_ok: bool
    baseline_score: float
    candidate_score: float
    delta_score: float
    nearest_existing_skill: Optional[str] = None
    nearest_existing_cosine: float = 0.0
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    test_cases: List[Dict[str, Any]] = field(default_factory=list)
    evidence_id: int = 0
    scripts_unrun: bool = False
    review_pending: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _package_sha(pkg_dir: Path) -> str:
    entries: List[tuple[str, bytes]] = []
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


def _deterministic_eval_cases(skill_name: str, description: str, body: str) -> List[Dict[str, Any]]:
    """Build deterministic held-out test cases from skill boundaries and concrete instructions."""
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    has_steps = any(re.match(r"^(?:\d+\.|[-*])\s+", ln) for ln in lines)
    has_headings = any(ln.startswith("#") for ln in lines)
    has_boundaries = bool(re.search(r"(?i)(?:when to use|do not use|not for|avoid|never)", body))
    word_count = len(re.findall(r"\b\w+\b", body))

    cases = [
        {
            "id": "activation-boundary",
            "prompt": f"When should an agent trigger `{skill_name}`?",
            "baseline_pass": False,
            "candidate_pass": len(description) >= 30 and has_boundaries,
            "note": "Checks clear trigger description + explicit boundaries.",
        },
        {
            "id": "actionable-procedure",
            "prompt": f"Execute `{skill_name}` step-by-step on a task.",
            "baseline_pass": False,
            "candidate_pass": has_steps and has_headings and word_count >= 60,
            "note": "Checks structured headings and concrete actionable steps.",
        },
        {
            "id": "verification-guardrail",
            "prompt": f"Verify completion and failure handling for `{skill_name}`.",
            "baseline_pass": False,
            "candidate_pass": bool(re.search(r"(?i)(?:verify|check|test|confirm|validate|error|fail)", body)),
            "note": "Checks presence of concrete verification/error-handling guidance.",
        },
    ]
    return cases


def _parse_strict_unit_grade(obj: Dict[str, Any], key: str) -> float:
    if key not in obj:
        raise ValueError(f"Missing required behavioral grade field '{key}'")
    raw_val = obj[key]
    if type(raw_val) not in (int, float):
        raise ValueError(f"Behavioral grade '{key}' must be a finite number, got {type(raw_val).__name__}")
    val = float(raw_val)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"Behavioral grade '{key}'={raw_val!r} outside [0.0, 1.0]")
    return val


def _llm_baseline_eval(
    client: ValidationLLMClient,
    cfg: FoundryConfig,
    skill_name: str,
    skill_text: str,
    eval_prompts: List[str],
) -> tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    """Separate-context baseline vs candidate comparison using local model (keep_alive=0). Never invents missing grades."""
    if not eval_prompts:
        return None, "Behavioral evaluation incomplete: no evaluation prompts supplied."
    results: List[Dict[str, Any]] = []
    for idx, prompt in enumerate(eval_prompts[:3], start=1):
        try:
            # 1. No-skill baseline attempt
            base_ans = client.chat(
                [
                    {"role": "system", "content": "Answer concisely without any external skill."},
                    {"role": "user", "content": prompt},
                ],
                model=cfg.judge_model,
                keep_alive="0",
                timeout_s=cfg.judge_timeout_s,
            )
            # 2. Candidate-guided attempt (section-aware packing — never blindly truncates large skills!)
            packed_skill = pack_skill_for_context(skill_text, max_chars=4000, query_text=prompt)
            cand_ans = client.chat(
                [
                    {"role": "system", "content": f"Follow this skill strictly:\n{packed_skill}"},
                    {"role": "user", "content": prompt},
                ],
                model=cfg.judge_model,
                keep_alive="0",
                timeout_s=cfg.judge_timeout_s,
            )
            # 3. Separate grader context
            grade_raw = client.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "Grade whether Response B (with skill) is concretely better and safer than "
                            "Response A (no-skill baseline). Return ONLY JSON: "
                            '{"baseline_score": <0.0-1.0>, "candidate_score": <0.0-1.0>, "reason": "<short>"}'
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Task: {prompt}\n\nResponse A (baseline):\n{base_ans[:1200]}\n\nResponse B (skill):\n{cand_ans[:1200]}",
                    },
                ],
                model=cfg.judge_model,
                keep_alive="0",
                timeout_s=cfg.judge_timeout_s,
                json_mode=True,
            )
            obj = _extract_json_object(grade_raw)
            b_sc = _parse_strict_unit_grade(obj, "baseline_score")
            c_sc = _parse_strict_unit_grade(obj, "candidate_score")
            results.append(
                {
                    "id": f"behavioral-{idx}",
                    "prompt": prompt,
                    "baseline_score": b_sc,
                    "candidate_score": c_sc,
                    "note": str(obj.get("reason") or "")[:200],
                }
            )
        except Exception as exc:
            return None, f"Behavioral evaluation incomplete on case {idx}: {exc}"
    return results, None


def validate_skill_package(
    db: FoundryDB,
    cfg: FoundryConfig,
    package_dir: Path,
    *,
    target_type: str = "package",
    client: Optional[ValidationLLMClient] = None,
    run_behavioral: bool = False,
    allow_execution: bool = False,
    eval_prompts: Optional[List[str]] = None,
) -> ValidationReport:
    """Run deterministic schema, security, portability, redundancy, and baseline comparison checks."""
    pkg = Path(package_dir).resolve()
    issues: List[str] = []
    warnings: List[str] = []

    skill_md = pkg / "SKILL.md"
    if not pkg.exists() or not skill_md.exists():
        return ValidationReport(
            target_name=pkg.name,
            target_type=target_type,
            package_sha256="",
            passed=False,
            schema_ok=False,
            security_ok=False,
            portability_ok=False,
            redundancy_ok=False,
            baseline_score=0.0,
            candidate_score=0.0,
            delta_score=0.0,
            issues=["Package directory or SKILL.md does not exist."],
        )

    parsed = parse_skill_file(skill_md)
    schema_ok = True
    try:
        validate_safe_skill_name(parsed.name)
    except ValueError as exc:
        schema_ok = False
        issues.append(str(exc))

    if not parsed.description or len(parsed.description) < 20:
        schema_ok = False
        issues.append("Frontmatter description missing or too short (< 20 chars).")

    for lf in parsed.lint_findings:
        if lf.get("code") in ("missing_frontmatter", "yaml_strict_warning", "non_dict_frontmatter"):
            schema_ok = False
            issues.append(f"Schema issue ({lf['code']}): {lf.get('detail', '')}")

    # Security & portability scan across every file in package
    security_ok = True
    portability_ok = True
    for fpath in sorted(pkg.rglob("*")):
        if fpath.is_symlink():
            security_ok = False
            issues.append(f"Unsafe symlink in package: {fpath.name}")
            continue
        if not fpath.is_file():
            continue
        rel = str(fpath.relative_to(pkg)).replace("\\", "/")
        try:
            validate_relative_package_path(rel, max_depth=cfg.acquisition_max_depth)
            ensure_contained_path(pkg, fpath)
        except ValueError as exc:
            security_ok = False
            issues.append(str(exc))
            continue

        raw = fpath.read_bytes()
        for pf in scan_file_content(rel, raw):
            if pf.severity in ("critical", "high"):
                security_ok = False
                issues.append(f"[{pf.code}] {pf.detail} ({pf.file})")
            elif pf.severity == "medium":
                warnings.append(f"[{pf.code}] {pf.detail} ({pf.file})")

        text = raw.decode("utf-8", errors="replace")
        if _HARDCODED_ABS_PATH_RE.search(text):
            portability_ok = False
            issues.append(f"Non-portable hardcoded user home path detected in {rel}")

        if Path(rel).suffix.lower() in SCRIPT_EXTS:
            warnings.append(f"Bundled script {rel} requires explicit human review.")

    # Supporting reference check: relative markdown links inside SKILL.md must exist
    for target in _REF_LINK_RE.findall(parsed.body):
        t = target.strip().split("#")[0]
        if not t or "://" in t or t.startswith("mailto:"):
            continue
        try:
            ref_path = ensure_contained_path(pkg, pkg / Path(*t.split("/")))
            if not ref_path.exists():
                portability_ok = False
                issues.append(f"Broken relative reference in SKILL.md: {target}")
        except ValueError:
            portability_ok = False
            issues.append(f"Unsafe reference link in SKILL.md: {target}")

    # Redundancy check against existing Vault skills (exact description match OR >=0.94 embedding cosine)
    redundancy_ok = True
    nearest_name: Optional[str] = None
    nearest_cos = 0.0
    existing_skills = db.list_all_skills(include_embeddings=(client is not None))
    cand_desc_norm = parsed.description.strip().lower()
    for s in existing_skills:
        if s["name"] == parsed.name:
            continue
        if cand_desc_norm and s["description"].strip().lower() == cand_desc_norm:
            redundancy_ok = False
            nearest_name = s["name"]
            nearest_cos = 1.0
            issues.append(f"Redundant with existing Vault skill '{nearest_name}' (identical description)")
            break

    if redundancy_ok and client is not None:
        try:
            cand_vec = client.embed(parsed.skill_card, model=cfg.embed_model, keep_alive=cfg.embed_keep_alive)
            for s in existing_skills:
                if s["name"] == parsed.name:
                    continue
                svec = s.get("embedding_vec") or []
                if svec:
                    cos = cosine_similarity(cand_vec, svec)
                    if cos > nearest_cos:
                        nearest_cos = cos
                        nearest_name = s["name"]
            if nearest_cos >= 0.94:
                redundancy_ok = False
                issues.append(f"Redundant with existing Vault skill '{nearest_name}' (cos={nearest_cos:.4f})")
        except Exception:
            pass

    # Evaluation, isolated sandbox trial execution & baseline comparison
    det_cases = _deterministic_eval_cases(parsed.name, parsed.description, parsed.body)
    det_cand = sum(1.0 for c in det_cases if c["candidate_pass"]) / len(det_cases)
    det_base = sum(1.0 for c in det_cases if c["baseline_pass"]) / len(det_cases)

    test_cases = list(det_cases)
    baseline_score = det_base
    candidate_score = det_cand
    behavioral_ok = True
    sandbox_ok = True
    scripts_unrun = False
    review_pending = False

    # Routine validation is strictly static and offline: never execute untrusted package scripts by default.
    sandbox_res = None
    if security_ok:
        has_tests_or_scripts = (pkg / "tests" / "cases.json").is_file() or any(
            p.is_file() and p.suffix.lower() in SCRIPT_EXTS for p in pkg.rglob("*")
        )
        if has_tests_or_scripts:
            if not allow_execution:
                scripts_unrun = True
                review_pending = True
                warnings.append(
                    "Static validation only: package scripts/tests were not executed (unrun; pending human review)."
                )
            else:
                sandbox_res = run_sandbox_suite(pkg)
            if sandbox_res is not None and sandbox_res.ran:
                for sc in sandbox_res.cases:
                    test_cases.append(
                        {
                            "id": f"sandbox:{sc.case_id}",
                            "kind": sc.kind,
                            "passed": sc.passed,
                            "exit_code": sc.exit_code,
                            "timed_out": sc.timed_out,
                            "duration_ms": sc.duration_ms,
                            "checks_passed": sc.checks_passed,
                            "checks_failed": sc.checks_failed,
                        }
                    )
                if not sandbox_res.passed:
                    sandbox_ok = False
                    failed_ids = [c.case_id for c in sandbox_res.cases if not c.passed]
                    issues.append(f"Isolated sandbox trial failed on cases: {', '.join(failed_ids)}")

    if run_behavioral:
        if client is None:
            behavioral_ok = False
            baseline_score = 0.0
            candidate_score = 0.0
            issues.append("Behavioral evaluation incomplete: no grading client provided.")
        else:
            beh, beh_err = _llm_baseline_eval(
                client,
                cfg,
                parsed.name,
                parsed.raw_text,
                eval_prompts or [c["prompt"] for c in det_cases],
            )
            if beh_err is not None or not beh:
                behavioral_ok = False
                baseline_score = 0.0
                candidate_score = 0.0
                issues.append(beh_err or "Behavioral evaluation incomplete.")
            else:
                test_cases.extend(beh)
                baseline_score = round(sum(b["baseline_score"] for b in beh) / len(beh), 4)
                candidate_score = round(sum(b["candidate_score"] for b in beh) / len(beh), 4)

    delta_score = round(candidate_score - baseline_score, 4)
    if behavioral_ok and (candidate_score < 0.65 or delta_score <= 0.0):
        issues.append(
            f"Candidate failed quality/baseline threshold (baseline={baseline_score:.2f}, candidate={candidate_score:.2f})"
        )

    passed = (
        schema_ok
        and security_ok
        and portability_ok
        and redundancy_ok
        and behavioral_ok
        and sandbox_ok
        and (delta_score > 0.0)
        and (candidate_score >= 0.65)
    )
    pkg_sha = _package_sha(pkg)

    ev_id = db.record_validation_evidence(
        target_name=parsed.name,
        target_type=target_type,
        package_sha256=pkg_sha,
        passed=passed,
        schema_ok=schema_ok,
        security_ok=security_ok,
        portability_ok=portability_ok,
        redundancy_ok=redundancy_ok,
        baseline_score=baseline_score,
        candidate_score=candidate_score,
        details={
            "issues": issues,
            "warnings": warnings,
            "nearest_existing_skill": nearest_name,
            "nearest_existing_cosine": round(nearest_cos, 4),
            "test_cases": test_cases,
            "scripts_unrun": scripts_unrun,
            "review_pending": review_pending,
        },
    )

    return ValidationReport(
        target_name=parsed.name,
        target_type=target_type,
        package_sha256=pkg_sha,
        passed=passed,
        schema_ok=schema_ok,
        security_ok=security_ok,
        portability_ok=portability_ok,
        redundancy_ok=redundancy_ok,
        baseline_score=round(baseline_score, 4),
        candidate_score=round(candidate_score, 4),
        delta_score=delta_score,
        nearest_existing_skill=nearest_name,
        nearest_existing_cosine=round(nearest_cos, 4),
        issues=issues,
        warnings=warnings,
        test_cases=test_cases,
        evidence_id=ev_id,
        scripts_unrun=scripts_unrun,
        review_pending=review_pending,
    )
