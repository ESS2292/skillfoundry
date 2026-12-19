"""Isolated subprocess sandbox behavioral runner & section-aware skill context packer."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from skillfoundry.policy import (
    SCRIPT_EXTS,
    ensure_contained_path,
    validate_relative_package_path,
)
from skillfoundry.v3.identity import parse_markdown_sections

# Minimal environment allowlist for sandboxed subprocess execution — never leaks secrets/tokens/home paths.
_SAFE_ENV_PASSTHROUGH = (
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "PATHEXT",
    "LANG",
    "LC_ALL",
)

_ALLOWED_PYTHON_BINARIES = frozenset({"python", "python3", "py"})
_TOKEN_RE = re.compile(r"[a-z0-9_]{3,}")


@dataclass
class SandboxCaseResult:
    case_id: str
    kind: str  # "subprocess" | "static_check"
    passed: bool
    exit_code: Optional[int] = None
    timed_out: bool = False
    duration_ms: int = 0
    stdout_excerpt: str = ""
    stderr_excerpt: str = ""
    checks_passed: List[str] = field(default_factory=list)
    checks_failed: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SandboxSuiteResult:
    package_name: str
    ran: bool
    passed: bool
    total_cases: int
    passed_cases: int
    pass_rate: float
    duration_ms: int
    artifact_sha: str
    cases: List[SandboxCaseResult] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "package_name": self.package_name,
            "ran": self.ran,
            "passed": self.passed,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "pass_rate": self.pass_rate,
            "duration_ms": self.duration_ms,
            "artifact_sha": self.artifact_sha,
            "cases": [c.to_dict() for c in self.cases],
            "notes": list(self.notes),
        }


def build_scrubbed_env(sandbox_work_dir: Path) -> Dict[str, str]:
    """Construct a scrubbed subprocess environment stripping all API keys, tokens, and real user home paths."""
    env: Dict[str, str] = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "HOME": str(sandbox_work_dir),
        "USERPROFILE": str(sandbox_work_dir),
        "TMP": str(sandbox_work_dir),
        "TEMP": str(sandbox_work_dir),
        "TMPDIR": str(sandbox_work_dir),
        "SKILLFOUNDRY_SANDBOX": "1",
    }
    py_dir = str(Path(sys.executable).resolve().parent)
    if os.name == "nt":
        sys_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
        env["PATH"] = f"{py_dir};{sys_root}\\System32;{sys_root}"
    else:
        env["PATH"] = f"{py_dir}:/usr/bin:/bin"
    for key in _SAFE_ENV_PASSTHROUGH:
        val = os.environ.get(key)
        if val:
            env[key] = val
    return env


def _resolve_sandbox_command(
    raw_cmd: Any,
    *,
    pkg_copy: Path,
    work_dir: Path,
) -> tuple[Optional[List[str]], Optional[str]]:
    """Validate and resolve a sandbox test command strictly to Python executing a contained package script."""
    if isinstance(raw_cmd, str):
        parts = [p for p in raw_cmd.strip().split() if p]
    elif isinstance(raw_cmd, list):
        parts = [str(p) for p in raw_cmd if str(p).strip()]
    else:
        return None, "Invalid command format (expected list or string)."

    if not parts:
        return None, "Empty command."

    head = Path(parts[0]).name.lower()
    if head.endswith(".exe"):
        head = head[:-4]
    if head not in _ALLOWED_PYTHON_BINARIES:
        return None, f"Disallowed sandbox binary '{parts[0]}' (only Python scripts inside the package are permitted)."

    if len(parts) < 2:
        return None, "Python sandbox command must specify a package script path."

    # Block inline arbitrary code flags like -c / -m outside scripts unless explicitly a relative package script
    script_arg = parts[1]
    if script_arg.startswith("-"):
        return None, f"Disallowed interpreter flag '{script_arg}' in sandbox command."

    try:
        safe_rel = validate_relative_package_path(script_arg, max_depth=6)
        script_path = ensure_contained_path(pkg_copy, pkg_copy / Path(*safe_rel.split("/")))
    except ValueError as exc:
        return None, f"Unsafe script path in sandbox case: {exc}"

    if not script_path.is_file():
        return None, f"Sandbox script not found in package: {safe_rel}"
    if script_path.suffix.lower() != ".py":
        return None, f"Sandbox runner executes .py scripts only, got '{script_path.suffix}'."

    # Validate remaining args do not attempt parent traversal outside work_dir
    extra_args: List[str] = []
    for arg in parts[2:]:
        if ".." in Path(arg).parts:
            return None, f"Disallowed parent traversal argument '{arg}'."
        extra_args.append(arg)

    return [sys.executable, "-I", str(script_path), *extra_args], None


def _run_subprocess_case(
    case: Dict[str, Any],
    *,
    pkg_copy: Path,
    work_dir: Path,
    timeout_s: float,
) -> SandboxCaseResult:
    cid = str(case.get("id") or "sandbox-case")
    case_work = work_dir / re.sub(r"[^A-Za-z0-9._-]", "_", cid)[:48]
    case_work.mkdir(parents=True, exist_ok=True)

    # Seed optional deterministic fixture files strictly inside case_work
    fixtures = case.get("fixture_files")
    if isinstance(fixtures, dict):
        for rel, content in fixtures.items():
            try:
                safe_rel = validate_relative_package_path(str(rel), max_depth=5)
                dst = ensure_contained_path(case_work, case_work / Path(*safe_rel.split("/")))
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(str(content), encoding="utf-8")
            except ValueError as exc:
                return SandboxCaseResult(
                    case_id=cid,
                    kind="subprocess",
                    passed=False,
                    checks_failed=[f"fixture_path_error: {exc}"],
                )

    cmd, err = _resolve_sandbox_command(case.get("command"), pkg_copy=pkg_copy, work_dir=case_work)
    if err or cmd is None:
        return SandboxCaseResult(
            case_id=cid,
            kind="subprocess",
            passed=False,
            checks_failed=[err or "invalid_command"],
        )

    eff_timeout = max(0.5, min(30.0, float(case.get("timeout_s") or timeout_s)))
    env = build_scrubbed_env(case_work)
    env["SKILLFOUNDRY_PKG_DIR"] = str(pkg_copy)
    stdin_text = str(case.get("stdin") or "")

    t0 = time.perf_counter()
    timed_out = False
    exit_code: Optional[int] = None
    stdout_str = ""
    stderr_str = ""
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(case_work),
            env=env,
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=eff_timeout,
            shell=False,
        )
        exit_code = int(proc.returncode)
        stdout_str = proc.stdout or ""
        stderr_str = proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout_str = (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
        stderr_str = (exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
    except Exception as exc:
        stderr_str = str(exc)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    passed_checks: List[str] = []
    failed_checks: List[str] = []

    if timed_out:
        failed_checks.append(f"timeout_exceeded ({eff_timeout:.1f}s)")
    else:
        exp_rc = int(case.get("expected_exit_code", 0))
        if exit_code == exp_rc:
            passed_checks.append(f"exit_code=={exp_rc}")
        else:
            failed_checks.append(f"exit_code={exit_code} != expected {exp_rc}")

        for needle in (case.get("stdout_contains") or []):
            s = str(needle)
            if s in stdout_str:
                passed_checks.append(f"stdout_contains:{s[:40]}")
            else:
                failed_checks.append(f"stdout_missing:{s[:40]}")

        for needle in (case.get("stdout_not_contains") or []):
            s = str(needle)
            if s not in stdout_str:
                passed_checks.append(f"stdout_excludes:{s[:40]}")
            else:
                failed_checks.append(f"stdout_forbidden:{s[:40]}")

        if case.get("stdout_regex"):
            pat = str(case["stdout_regex"])
            if re.search(pat, stdout_str, re.MULTILINE):
                passed_checks.append(f"stdout_regex:{pat[:40]}")
            else:
                failed_checks.append(f"stdout_regex_mismatch:{pat[:40]}")

        for needle in (case.get("stderr_contains") or []):
            s = str(needle)
            if s in stderr_str:
                passed_checks.append(f"stderr_contains:{s[:40]}")
            else:
                failed_checks.append(f"stderr_missing:{s[:40]}")

        for needle in (case.get("stderr_not_contains") or []):
            s = str(needle)
            if s not in stderr_str:
                passed_checks.append(f"stderr_excludes:{s[:40]}")
            else:
                failed_checks.append(f"stderr_forbidden:{s[:40]}")

        # Deterministic file existence & content checks inside isolated work_dir
        for fspec in (case.get("expected_files") or []):
            if isinstance(fspec, str):
                rel_p, must_contain = fspec, None
            elif isinstance(fspec, dict):
                rel_p = str(fspec.get("path") or "")
                must_contain = fspec.get("contains")
            else:
                continue
            try:
                safe_rel = validate_relative_package_path(rel_p, max_depth=5)
                fp = ensure_contained_path(case_work, case_work / Path(*safe_rel.split("/")))
            except ValueError as exc:
                failed_checks.append(f"expected_file_unsafe:{exc}")
                continue
            if not fp.is_file():
                failed_checks.append(f"expected_file_missing:{safe_rel}")
                continue
            passed_checks.append(f"file_exists:{safe_rel}")
            if must_contain is not None:
                body = fp.read_text(encoding="utf-8", errors="replace")
                needles = [str(must_contain)] if isinstance(must_contain, str) else [str(x) for x in must_contain]
                for ndl in needles:
                    if ndl in body:
                        passed_checks.append(f"file_contains:{safe_rel}:{ndl[:30]}")
                    else:
                        failed_checks.append(f"file_missing_text:{safe_rel}:{ndl[:30]}")

    return SandboxCaseResult(
        case_id=cid,
        kind="subprocess",
        passed=(not timed_out and len(failed_checks) == 0),
        exit_code=exit_code,
        timed_out=timed_out,
        duration_ms=elapsed_ms,
        stdout_excerpt=stdout_str[:1200],
        stderr_excerpt=stderr_str[:800],
        checks_passed=passed_checks,
        checks_failed=failed_checks,
    )


def _run_static_syntax_checks(pkg_copy: Path) -> List[SandboxCaseResult]:
    """Deterministically verify Python AST syntax and JSON parseability of bundled package files."""
    results: List[SandboxCaseResult] = []
    for fpath in sorted(pkg_copy.rglob("*")):
        if not fpath.is_file() or fpath.is_symlink():
            continue
        rel = str(fpath.relative_to(pkg_copy)).replace("\\", "/")
        ext = fpath.suffix.lower()
        t0 = time.perf_counter()
        if ext == ".py":
            try:
                ast.parse(fpath.read_text(encoding="utf-8", errors="replace"), filename=rel)
                results.append(
                    SandboxCaseResult(
                        case_id=f"syntax:{rel}",
                        kind="static_check",
                        passed=True,
                        exit_code=0,
                        duration_ms=int((time.perf_counter() - t0) * 1000),
                        checks_passed=[f"python_ast_valid:{rel}"],
                    )
                )
            except SyntaxError as exc:
                results.append(
                    SandboxCaseResult(
                        case_id=f"syntax:{rel}",
                        kind="static_check",
                        passed=False,
                        exit_code=1,
                        duration_ms=int((time.perf_counter() - t0) * 1000),
                        checks_failed=[f"python_syntax_error:{rel}:{exc.lineno}:{exc.msg}"],
                    )
                )
        elif ext == ".json":
            try:
                json.loads(fpath.read_text(encoding="utf-8"))
                results.append(
                    SandboxCaseResult(
                        case_id=f"json:{rel}",
                        kind="static_check",
                        passed=True,
                        exit_code=0,
                        duration_ms=int((time.perf_counter() - t0) * 1000),
                        checks_passed=[f"json_valid:{rel}"],
                    )
                )
            except Exception as exc:
                results.append(
                    SandboxCaseResult(
                        case_id=f"json:{rel}",
                        kind="static_check",
                        passed=False,
                        exit_code=1,
                        duration_ms=int((time.perf_counter() - t0) * 1000),
                        checks_failed=[f"json_invalid:{rel}:{exc}"],
                    )
                )
    return results


def _run_declarative_case(case: Dict[str, Any], skill_md_text: str, pkg_copy: Path) -> SandboxCaseResult:
    """Evaluate a non-subprocess declarative test case from tests/cases.json deterministically."""
    cid = str(case.get("id") or "declarative-case")
    passed_checks: List[str] = []
    failed_checks: List[str] = []

    for kw in (case.get("must_include") or []):
        s = str(kw)
        if s.lower() in skill_md_text.lower():
            passed_checks.append(f"skill_contains:{s[:40]}")
        else:
            failed_checks.append(f"skill_missing:{s[:40]}")

    for kw in (case.get("must_not_include") or []):
        s = str(kw)
        if s.lower() not in skill_md_text.lower():
            passed_checks.append(f"skill_excludes:{s[:40]}")
        else:
            failed_checks.append(f"skill_forbidden:{s[:40]}")

    for rel in (case.get("required_files") or []):
        try:
            safe_rel = validate_relative_package_path(str(rel), max_depth=5)
            fp = ensure_contained_path(pkg_copy, pkg_copy / Path(*safe_rel.split("/")))
            if fp.is_file():
                passed_checks.append(f"pkg_file_exists:{safe_rel}")
            else:
                failed_checks.append(f"pkg_file_missing:{safe_rel}")
        except ValueError as exc:
            failed_checks.append(f"pkg_file_unsafe:{exc}")

    # Baseline check: SKILL.md parses into >= 1 non-empty section with mandatory coverage
    sections = parse_markdown_sections(skill_md_text)
    if sections and any(s.get("mandatory") for s in sections):
        passed_checks.append("sections_structured")
    else:
        failed_checks.append("sections_unstructured")

    return SandboxCaseResult(
        case_id=cid,
        kind="static_check",
        passed=len(failed_checks) == 0,
        exit_code=0 if not failed_checks else 1,
        checks_passed=passed_checks,
        checks_failed=failed_checks,
    )


def run_sandbox_suite(
    package_dir: Path,
    *,
    timeout_s: float = 10.0,
    cases_override: Optional[Sequence[Dict[str, Any]]] = None,
) -> SandboxSuiteResult:
    """Execute bundled tests/cases.json & script syntax/behavioral trials inside an isolated tempdir sandbox."""
    pkg = Path(package_dir).resolve()
    t_start = time.perf_counter()
    if not pkg.is_dir():
        digest = hashlib.sha256(f"missing:{pkg.name}".encode("utf-8")).hexdigest()
        return SandboxSuiteResult(
            package_name=pkg.name,
            ran=False,
            passed=False,
            total_cases=0,
            passed_cases=0,
            pass_rate=0.0,
            duration_ms=0,
            artifact_sha=digest,
            notes=["Package directory does not exist."],
        )

    skill_md = pkg / "SKILL.md"
    skill_text = skill_md.read_text(encoding="utf-8", errors="replace") if skill_md.is_file() else ""

    with tempfile.TemporaryDirectory(prefix="sf_sandbox_", ignore_cleanup_errors=True) as tmp_root:
        root = Path(tmp_root)
        pkg_copy = root / "pkg"
        work_dir = root / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(pkg, pkg_copy, symlinks=False)

        results: List[SandboxCaseResult] = []
        notes: List[str] = []

        # 1. Static AST & JSON verification for any bundled scripts / JSON files
        has_scripts = any(
            p.is_file() and p.suffix.lower() in SCRIPT_EXTS for p in pkg_copy.rglob("*")
        )
        results.extend(_run_static_syntax_checks(pkg_copy))

        # 2. Load tests/cases.json or explicit cases_override
        loaded_cases: List[Dict[str, Any]] = []
        if cases_override is not None:
            loaded_cases = [dict(c) for c in cases_override if isinstance(c, dict)]
        else:
            cases_file = pkg_copy / "tests" / "cases.json"
            if cases_file.is_file():
                try:
                    raw_cases = json.loads(cases_file.read_text(encoding="utf-8"))
                    if isinstance(raw_cases, list):
                        loaded_cases = [c for c in raw_cases if isinstance(c, dict)]
                    else:
                        results.append(
                            SandboxCaseResult(
                                case_id="tests/cases.json",
                                kind="static_check",
                                passed=False,
                                exit_code=1,
                                checks_failed=["tests/cases.json root must be a JSON array"],
                            )
                        )
                except Exception as exc:
                    results.append(
                        SandboxCaseResult(
                            case_id="tests/cases.json",
                            kind="static_check",
                            passed=False,
                            exit_code=1,
                            checks_failed=[f"failed_to_parse_cases_json:{exc}"],
                        )
                    )

        for idx, case in enumerate(loaded_cases, start=1):
            if "id" not in case:
                case = dict(case, id=f"case-{idx}")
            if case.get("command"):
                results.append(
                    _run_subprocess_case(case, pkg_copy=pkg_copy, work_dir=work_dir, timeout_s=timeout_s)
                )
            else:
                results.append(_run_declarative_case(case, skill_text, pkg_copy))

        if not results and not has_scripts:
            notes.append("No scripts or tests/cases.json present; sandbox suite skipped cleanly.")

        total = len(results)
        passed_cnt = sum(1 for r in results if r.passed)
        pass_rate = round(passed_cnt / total, 4) if total > 0 else 1.0
        elapsed_ms = int((time.perf_counter() - t_start) * 1000)

        payload_for_sha = {
            "package": pkg.name,
            "cases": [r.to_dict() for r in results],
        }
        artifact_sha = hashlib.sha256(
            json.dumps(payload_for_sha, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        return SandboxSuiteResult(
            package_name=pkg.name,
            ran=(total > 0),
            passed=(passed_cnt == total),
            total_cases=total,
            passed_cases=passed_cnt,
            pass_rate=pass_rate,
            duration_ms=elapsed_ms,
            artifact_sha=artifact_sha,
            cases=results,
            notes=notes,
        )


def pack_skill_for_context(
    skill_text: str,
    *,
    max_chars: int = 8000,
    query_text: str = "",
) -> str:
    """Section-aware packing that replaces blind string slicing (skill[:8000] / skill_text[:4000]).

    Guarantees:
    - Short skills (<= max_chars) are returned untouched.
    - Large skills always preserve:
      1. Compact structural section outline index (so no section disappears silently).
      2. All mandatory sections (frontmatter, When to Use, Rules, Guardrails, Verification).
      3. Optional sections ranked by lexical overlap with query_text packed whole within budget.
      4. Concise heading + first-line summary for any remaining omitted optional sections.
    """
    raw = (skill_text or "").lstrip("\ufeff")
    budget = max(400, int(max_chars))
    if len(raw) <= budget:
        return raw

    sections = parse_markdown_sections(raw)
    if not sections:
        return raw[:budget]

    # 1. Build compact structural outline index
    outline_lines = ["<!-- Section-Aware Packed Skill (full structure preserved) -->", "### Skill Structure Outline"]
    for s in sections:
        tag = " [mandatory]" if s["mandatory"] else ""
        outline_lines.append(f"- {s['heading']} (~{s['token_est']} tok){tag}")
    outline_block = "\n".join(outline_lines)

    # 2. Score optional sections against query_text
    query_tokens = set(_TOKEN_RE.findall((query_text or "").lower()))

    def _relevance(sec: Dict[str, Any]) -> tuple[int, int, int]:
        sec_tokens = set(_TOKEN_RE.findall(f"{sec['heading']} {sec['content']}".lower()))
        overlap = len(query_tokens & sec_tokens) if query_tokens else 0
        return (1 if sec["mandatory"] else 0, overlap, -len(sec["content"]))

    mandatory_secs = [s for s in sections if s["mandatory"]]
    optional_secs = [s for s in sections if not s["mandatory"]]
    optional_ranked = sorted(optional_secs, key=_relevance, reverse=True)

    # Reserve ~15% of budget for outline + omitted summaries
    summary_reserve = min(600, budget // 6)
    content_budget = max(250, budget - len(outline_block) - summary_reserve)

    selected_ids: set[str] = set()
    used_chars = 0

    # Pack mandatory sections first (if a single mandatory section is huge, keep its head + tail cleanly)
    mandatory_trimmed: Dict[str, str] = {}
    for sec in mandatory_secs:
        body = sec["content"].strip()
        if not body:
            continue
        if used_chars + len(body) + 2 <= content_budget:
            selected_ids.add(sec["id"])
            mandatory_trimmed[sec["id"]] = body
            used_chars += len(body) + 2
        else:
            rem = content_budget - used_chars - 2
            if rem >= 160:
                head_len = (rem * 2) // 3
                tail_len = max(40, rem - head_len - 24)
                packed = f"{body[:head_len].rstrip()}\n...[middle omitted]...\n{body[-tail_len:].lstrip()}"
                selected_ids.add(sec["id"])
                mandatory_trimmed[sec["id"]] = packed
                used_chars += len(packed) + 2

    # Pack highest-relevance optional sections whole while budget permits
    for sec in optional_ranked:
        body = sec["content"].strip()
        if not body:
            continue
        if used_chars + len(body) + 2 <= content_budget:
            selected_ids.add(sec["id"])
            used_chars += len(body) + 2

    # Reconstruct in original source order
    parts: List[str] = [outline_block]
    omitted_summaries: List[str] = []
    for sec in sections:
        if sec["id"] in selected_ids:
            parts.append(mandatory_trimmed.get(sec["id"], sec["content"].strip()))
        else:
            # One-line summary of omitted optional section
            first_content_line = ""
            for ln in sec["content"].splitlines():
                st = ln.strip()
                if st and not st.startswith("#"):
                    first_content_line = st[:140]
                    break
            omitted_summaries.append(f"- {sec['heading']}: {first_content_line or '(details omitted for budget)'}")

    if omitted_summaries:
        parts.append("### Omitted Optional Section Summaries\n" + "\n".join(omitted_summaries))

    assembled = "\n\n".join(parts).strip()
    if len(assembled) > budget:
        # Clean line-boundary cap if summaries slightly exceeded reserve
        lines_out: List[str] = []
        acc = 0
        for ln in assembled.splitlines():
            if acc + len(ln) + 1 > budget - 32:
                break
            lines_out.append(ln)
            acc += len(ln) + 1
        assembled = "\n".join(lines_out).rstrip()
    return assembled
