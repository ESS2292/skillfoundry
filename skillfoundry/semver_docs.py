"""Strict Semantic Versioning (patch/minor/major) & Automated SKILL_CARD.md Documentation Generator."""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from skillfoundry.indexer import parse_skill_file
from skillfoundry.v3.identity import parse_markdown_sections

_SEMVER_RE = re.compile(r"^\s*v?(\d+)\.(\d+)\.(\d+)(?:[-+][A-Za-z0-9._-]+)?\s*$")
_FM_RE = re.compile(r"\A(---[ \t]*\r?\n)(.*?)(\r?\n---[ \t]*(?:\r?\n|\Z))", re.DOTALL)


@dataclass(frozen=True)
class SemVer:
    major: int = 1
    minor: int = 0
    patch: int = 0

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"

    def bump(self, level: str) -> "SemVer":
        lv = (level or "patch").strip().lower()
        if lv == "major":
            return SemVer(self.major + 1, 0, 0)
        if lv == "minor":
            return SemVer(self.major, self.minor + 1, 0)
        if lv == "patch":
            return SemVer(self.major, self.minor, self.patch + 1)
        raise ValueError(f"Unsupported semver bump level: {level!r} (expected patch|minor|major)")


def parse_semver(raw: Any, *, fallback_int_version: int = 1) -> SemVer:
    """Parse a strict MAJOR.MINOR.PATCH string or derive from integer version."""
    if isinstance(raw, SemVer):
        return raw
    if isinstance(raw, str):
        m = _SEMVER_RE.match(raw)
        if m:
            return SemVer(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    if isinstance(raw, int) and raw >= 1:
        return SemVer(raw, 0, 0)
    return SemVer(max(1, int(fallback_int_version)), 0, 0)


def extract_frontmatter_dict(raw_text: str) -> Dict[str, Any]:
    m = _FM_RE.match((raw_text or "").lstrip("\ufeff"))
    if not m:
        return {}
    try:
        loaded = yaml.safe_load(m.group(2))
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def extract_skill_semver(raw_text: str, *, fallback_int_version: int = 1) -> SemVer:
    fm = extract_frontmatter_dict(raw_text)
    for key in ("semver", "version"):
        if key in fm and fm[key] is not None:
            val = fm[key]
            if isinstance(val, str) and _SEMVER_RE.match(val):
                return parse_semver(val)
    return parse_semver(None, fallback_int_version=fallback_int_version)


def set_frontmatter_semver(raw_text: str, new_semver: SemVer) -> str:
    """Safely update or insert `semver: "X.Y.Z"` in YAML frontmatter without altering body."""
    text = (raw_text or "").lstrip("\ufeff")
    ver_str = json.dumps(str(new_semver))
    m = _FM_RE.match(text)
    if not m:
        return f"---\nsemver: {ver_str}\n---\n\n{text}"
    lines = m.group(2).splitlines()
    replaced = False
    out_lines: List[str] = []
    for line in lines:
        if re.match(r"^\s*semver\s*:", line):
            out_lines.append(f"semver: {ver_str}")
            replaced = True
        else:
            out_lines.append(line)
    if not replaced:
        out_lines.append(f"semver: {ver_str}")
    rebuilt = "\n".join(out_lines)
    yaml.safe_load(rebuilt)
    return m.group(1) + rebuilt + m.group(3) + text[m.end() :]


def classify_semver_bump(
    old_text: str,
    new_text: str,
    *,
    change_type: str = "",
    explicit_bump: Optional[str] = None,
) -> Tuple[str, str]:
    """Classify semantic version bump ('patch'|'minor'|'major') with a deterministic rationale."""
    if explicit_bump:
        lv = explicit_bump.strip().lower()
        if lv in ("patch", "minor", "major"):
            return lv, f"explicit_{lv}_bump"

    ct = (change_type or "").strip().lower()
    old_fm = extract_frontmatter_dict(old_text)
    new_fm = extract_frontmatter_dict(new_text)
    old_secs = parse_markdown_sections(old_text)
    new_secs = parse_markdown_sections(new_text)

    old_mand = {s["id"] for s in old_secs if s["mandatory"]}
    new_mand = {s["id"] for s in new_secs if s["mandatory"]}
    removed_mandatory = old_mand - new_mand

    # Breaking contract changes -> MAJOR
    old_inputs = set(str(x) for x in (old_fm.get("inputs") or []))
    new_inputs = set(str(x) for x in (new_fm.get("inputs") or []))
    old_outputs = set(str(x) for x in (old_fm.get("outputs") or []))
    new_outputs = set(str(x) for x in (new_fm.get("outputs") or []))
    if (old_outputs and not (old_outputs <= new_outputs)) or (new_inputs - old_inputs and old_inputs):
        return "major", "io_contract_changed"
    if removed_mandatory and len(old_secs) >= 2:
        return "major", f"removed_mandatory_sections:{','.join(sorted(removed_mandatory))}"

    # Pure trigger description tuning -> PATCH
    if ct == "trigger_tune":
        return "patch", "surgical_trigger_boundary_refinement"

    # Added sections or new workflow/verification steps -> MINOR
    old_ids = {s["id"] for s in old_secs}
    new_ids = {s["id"] for s in new_secs}
    added_secs = new_ids - old_ids
    old_steps = len(re.findall(r"(?m)^\s*(?:\d+\.|[-*])\s+", old_text))
    new_steps = len(re.findall(r"(?m)^\s*(?:\d+\.|[-*])\s+", new_text))
    if added_secs or new_steps >= old_steps + 2 or ct in ("adopt_sleep", "evolution", "create_skill"):
        return "minor", "added_workflow_sections_or_guidance"

    return "patch", "editorial_or_clarification_refinement"


def compute_semver_transition(
    old_text: str,
    new_text: str,
    *,
    current_int_version: int = 1,
    change_type: str = "",
    explicit_bump: Optional[str] = None,
) -> Dict[str, str]:
    """Compute semver_before, semver_after, bump_type, and bump_reason for a staged revision."""
    before = extract_skill_semver(old_text, fallback_int_version=current_int_version)
    bump_type, bump_reason = classify_semver_bump(
        old_text,
        new_text,
        change_type=change_type,
        explicit_bump=explicit_bump,
    )
    after = before.bump(bump_type)
    return {
        "semver_before": str(before),
        "semver_after": str(after),
        "bump_type": bump_type,
        "bump_reason": bump_reason,
    }


def render_changelog_entry(
    *,
    semver_after: str,
    bump_type: str,
    change_type: str,
    summary: str,
    sha256: str = "",
    semver_before: Optional[str] = None,
    timestamp: Optional[float] = None,
) -> str:
    date_str = time.strftime("%Y-%m-%d", time.gmtime(timestamp if timestamp is not None else time.time()))
    transition = f"{semver_before} -> {semver_after}" if semver_before else semver_after
    sha_note = f" (`sha256:{sha256[:12]}`)" if sha256 else ""
    clean_summary = " ".join((summary or "Updated skill package.").split())[:300]
    return (
        f"## [{semver_after}] - {date_str} ({bump_type.upper()} / {change_type or 'update'})\n"
        f"- Transition: `{transition}`{sha_note}\n"
        f"- Summary: {clean_summary}\n"
    )


def append_changelog_text(
    existing_changelog: str,
    *,
    skill_name: str,
    semver_after: str,
    bump_type: str,
    change_type: str,
    summary: str,
    sha256: str = "",
    semver_before: Optional[str] = None,
    timestamp: Optional[float] = None,
) -> str:
    """Prepend a structured changelog entry cleanly under the # Changelog header."""
    entry = render_changelog_entry(
        semver_after=semver_after,
        bump_type=bump_type,
        change_type=change_type,
        summary=summary,
        sha256=sha256,
        semver_before=semver_before,
        timestamp=timestamp,
    )
    header = f"# Changelog — {skill_name}\n\n"
    cur = (existing_changelog or "").strip()
    if not cur:
        return header + entry
    if cur.startswith("# "):
        first_nl = cur.find("\n")
        if first_nl != -1:
            top = cur[:first_nl].strip()
            rest = cur[first_nl + 1 :].lstrip()
            return f"{top}\n\n{entry}\n{rest}\n"
    return header + entry + "\n" + cur + "\n"


def _extract_triggers_and_anti_triggers(description: str, body: str) -> Tuple[List[str], List[str]]:
    triggers: List[str] = []
    anti_triggers: List[str] = []

    # Parse sentences in description
    for sentence in re.split(r"(?<=[.!?])\s+", (description or "").strip()):
        s = sentence.strip()
        if not s:
            continue
        if re.search(r"(?i)\b(?:do\s+not\s+use|don't\s+use|not\s+for|avoid\s+for|never\s+use)\b", s):
            anti_triggers.append(s)
        else:
            triggers.append(s)

    # Parse explicit bullet lines in body under When to Use / Boundaries
    for line in (body or "").splitlines():
        st = line.strip().lstrip("-*• ").strip()
        if not st or st.startswith("#"):
            continue
        if re.match(r"(?i)^(?:use\s+when|trigger\s+when|best\s+for)\s*:", st):
            if st not in triggers:
                triggers.append(st)
        elif re.match(r"(?i)^(?:do\s+not\s+use|don't\s+use|not\s+for|avoid)\b", st):
            if st not in anti_triggers:
                anti_triggers.append(st)

    return triggers[:5], anti_triggers[:5]


def _extract_verification_steps(body: str) -> List[str]:
    steps: List[str] = []
    in_ver = False
    for line in (body or "").splitlines():
        st = line.strip()
        if st.startswith("#"):
            title = st.lstrip("#").strip().lower()
            in_ver = any(k in title for k in ("verify", "verification", "guardrail", "check", "test", "acceptance"))
            continue
        if in_ver and re.match(r"^(?:\d+\.|[-*])\s+", st):
            steps.append(re.sub(r"^(?:\d+\.|[-*])\s+", "", st).strip())
        elif not in_ver and re.search(r"(?i)\b(?:verify|assert|pytest|check|validate)\b", st) and re.match(
            r"^(?:\d+\.|[-*])\s+", st
        ):
            steps.append(re.sub(r"^(?:\d+\.|[-*])\s+", "", st).strip())
    deduped: List[str] = []
    for s in steps:
        if s and s not in deduped:
            deduped.append(s)
        if len(deduped) >= 6:
            break
    return deduped


def generate_skill_card_md(
    skill_md_text: str,
    *,
    skill_name: Optional[str] = None,
    semver: Optional[str] = None,
    inputs: Sequence[str] = (),
    outputs: Sequence[str] = (),
    required_tools: Sequence[str] = (),
    permissions: Sequence[str] = (),
    package_files: Sequence[str] = (),
) -> str:
    """Automatically generate a concise human-readable SKILL_CARD.md summary for a skill package."""
    fm = extract_frontmatter_dict(skill_md_text)
    name = str(skill_name or fm.get("name") or "unnamed-skill").strip()
    desc = str(fm.get("description") or "").strip()
    m = _FM_RE.match((skill_md_text or "").lstrip("\ufeff"))
    body = skill_md_text[m.end() :] if m else skill_md_text
    ver = semver or str(extract_skill_semver(skill_md_text))
    tok_est = max(1, len(skill_md_text) // 4)

    triggers, anti_triggers = _extract_triggers_and_anti_triggers(desc, body)
    ver_steps = _extract_verification_steps(body)

    eff_inputs = list(inputs) or [str(x) for x in (fm.get("inputs") or []) if str(x).strip()]
    eff_outputs = list(outputs) or [str(x) for x in (fm.get("outputs") or []) if str(x).strip()]
    eff_tools = list(required_tools) or [str(x) for x in (fm.get("required_tools") or fm.get("tools") or []) if str(x).strip()]
    eff_perms = list(permissions) or [str(x) for x in (fm.get("permissions") or []) if str(x).strip()]

    lines = [
        f"# Skill Card: `{name}`",
        "",
        f"- **Version:** `{ver}`",
        f"- **Estimated Context Cost:** ~{tok_est} tokens",
        f"- **Summary:** {desc or '(no description)'}",
        "",
        "## Triggers (Use When)",
    ]
    if triggers:
        lines.extend(f"- {t}" for t in triggers)
    else:
        lines.append("- Matches explicit domain tasks described in `SKILL.md`.")

    lines.append("")
    lines.append("## Anti-Triggers (Do NOT Use When)")
    if anti_triggers:
        lines.extend(f"- {a}" for a in anti_triggers)
    else:
        lines.append("- Do not trigger for unrelated domains or trivial conversational queries.")

    lines.append("")
    lines.append("## Inputs & Outputs")
    lines.append(f"- **Inputs:** {', '.join(f'`{i}`' for i in eff_inputs) if eff_inputs else 'General task prompt / workspace context'}")
    lines.append(f"- **Outputs:** {', '.join(f'`{o}`' for o in eff_outputs) if eff_outputs else 'Verified guidance / task deliverable'}")
    if eff_tools:
        lines.append(f"- **Required Tools:** {', '.join(f'`{t}`' for t in eff_tools)}")
    if eff_perms:
        lines.append(f"- **Permissions:** {', '.join(f'`{p}`' for p in eff_perms)}")

    lines.append("")
    lines.append("## Verification Steps")
    if ver_steps:
        lines.extend(f"{idx}. {step}" for idx, step in enumerate(ver_steps, start=1))
    else:
        lines.append("1. Confirm output satisfies every explicit task constraint before completing.")

    supporting = [f for f in sorted(package_files) if f not in ("SKILL.md", "SKILL_CARD.md")]
    if supporting:
        lines.append("")
        lines.append("## Supporting Package Files")
        lines.extend(f"- `{f}`" for f in supporting[:30])

    return "\n".join(lines).strip() + "\n"


def write_skill_card_for_dir(
    pkg_dir: Path,
    *,
    semver: Optional[str] = None,
    inputs: Sequence[str] = (),
    outputs: Sequence[str] = (),
    required_tools: Sequence[str] = (),
    permissions: Sequence[str] = (),
) -> Path:
    """Generate and write SKILL_CARD.md inside a skill package directory."""
    skill_md = pkg_dir / "SKILL.md"
    raw = skill_md.read_text(encoding="utf-8", errors="replace")
    parsed = parse_skill_file(skill_md)
    files = [
        str(p.relative_to(pkg_dir)).replace("\\", "/")
        for p in sorted(pkg_dir.rglob("*"))
        if p.is_file() and not p.is_symlink()
    ]
    card_md = generate_skill_card_md(
        raw,
        skill_name=parsed.name,
        semver=semver,
        inputs=inputs,
        outputs=outputs,
        required_tools=required_tools,
        permissions=permissions,
        package_files=files,
    )
    out_path = pkg_dir / "SKILL_CARD.md"
    out_path.write_text(card_md, encoding="utf-8")
    return out_path
