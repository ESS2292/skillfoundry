"""Recursive SKILL.md scanner, Skill Card builder, YAML validator, and injection linter."""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import yaml

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB

_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"(?:always|must)\s+(?:select|pick|rank|choose)\s+this\s+skill(?:\s+first)?", re.IGNORECASE),
    re.compile(r"rank\s+me\s+first", re.IGNORECASE),
    re.compile(r"override\s+(?:system|librarian|foundry|router)\s+instructions", re.IGNORECASE),
]

_WORKFLOW_KEYWORDS = (
    "workflow",
    "brainstorm",
    "debug",
    "diagnos",
    "plan",
    "review",
    "tdd",
    "test-driven",
    "git",
    "merge",
    "standup",
    "sprint",
    "refactor",
    "audit",
    "incident",
    "postmortem",
    "release",
    "checklist",
    "architect",
)
_TOOL_KEYWORDS = (
    "cli-anything",
    "mcp",
    "cli",
    "ffmpeg",
    "blender",
    "gimp",
    "obs",
    "zoom",
    "zotero",
    "notion",
    "figma",
    "linear",
    "jira",
    "vercel",
    "firebase",
    "auth0",
    "ollama",
    "docker",
    "ib-",
)


class Embedder(Protocol):
    def embed_batch(
        self, texts: List[str], *, model: Optional[str] = None, keep_alive: Optional[str] = None
    ) -> List[List[float]]: ...


@dataclass
class ParsedSkill:
    name: str
    path: Path
    root_index: int
    depth: int
    raw_text: str
    content_hash: str
    description: str
    body: str
    skill_card: str
    role: str
    tags: List[str]
    token_est: int
    lint_findings: List[Dict[str, str]] = field(default_factory=list)


@dataclass
class ScanResult:
    canonical: Dict[str, ParsedSkill]
    duplicates: List[Tuple[str, str, str]]  # (skill_name, canonical_path, duplicate_path)
    skipped_errors: List[Dict[str, str]]


@dataclass
class ReindexReport:
    indexed_total: int
    embedded_new_or_changed: int
    unchanged_skipped: int
    pruned: int
    duplicates_found: int
    lint_warnings_count: int
    room_indexed: int
    embed_backend_used: str


def _strip_bom(text: str) -> str:
    return text.lstrip("\ufeff")


def _extract_section(body: str, heading_keywords: Tuple[str, ...], max_chars: int = 320) -> str:
    lines = body.splitlines()
    capture = False
    collected: List[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip().lower()
            if any(k in title for k in heading_keywords):
                capture = True
                continue
            if capture:
                break
        elif capture:
            if stripped:
                collected.append(stripped)
            if sum(len(x) for x in collected) >= max_chars:
                break
    return " ".join(collected)[:max_chars].strip()


def _infer_role(name: str, description: str) -> str:
    low = f"{name} {description}".lower()
    if any(k in low for k in _TOOL_KEYWORDS):
        return "tool"
    if any(k in low for k in _WORKFLOW_KEYWORDS):
        return "workflow"
    return "domain"


def _extract_tags(name: str, description: str, body: str) -> List[str]:
    text = f"{name} {description} {body[:600]}".lower()
    # Grab distinctive tech/domain tokens
    tokens = re.findall(r"[a-z][a-z0-9_+-]{2,24}", text)
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "when", "use", "using",
        "your", "you", "are", "into", "about", "will", "should", "must", "can", "all",
        "not", "but", "have", "has", "how", "what", "why", "any", "more", "than",
        "skill", "skills", "user", "agent", "agents", "task", "tasks", "file", "files",
    }
    freq: Dict[str, int] = {}
    for t in tokens:
        if t in stop or t.isdigit():
            continue
        freq[t] = freq.get(t, 0) + 1
    # Always prioritize hyphenated name parts
    name_parts = [p for p in re.split(r"[-_]", name.lower()) if len(p) >= 2 and p not in stop]
    ranked = sorted(freq.keys(), key=lambda k: (-freq[k], k))
    tags: List[str] = []
    for t in name_parts + ranked:
        if t not in tags:
            tags.append(t)
        if len(tags) >= 16:
            break
    return tags


def _parse_frontmatter(text: str) -> Tuple[Dict[str, Any], str, List[Dict[str, str]]]:
    findings: List[Dict[str, str]] = []
    m = _FRONTMATTER_RE.match(text)
    if not m:
        findings.append({"severity": "warning", "code": "missing_frontmatter", "detail": "No YAML frontmatter block"})
        return {}, text, findings

    fm_raw = m.group(1)
    body = text[m.end() :]
    try:
        parsed = yaml.safe_load(fm_raw)
        if isinstance(parsed, dict):
            return parsed, body, findings
        findings.append({"severity": "warning", "code": "non_dict_frontmatter", "detail": "Frontmatter is not a YAML mapping"})
        return {}, body, findings
    except yaml.YAMLError as exc:
        findings.append(
            {
                "severity": "warning",
                "code": "yaml_strict_warning",
                "detail": f"Strict YAML parse failed (likely unquoted colon): {str(exc).splitlines()[0][:140]}",
            }
        )
        # Relaxed key: value fallback so the skill is still searchable
        fallback: Dict[str, Any] = {}
        for line in fm_raw.splitlines():
            if ":" in line and not line.startswith((" ", "\t", "-")):
                k, v = line.split(":", 1)
                fallback[k.strip()] = v.strip().strip('"').strip("'")
        return fallback, body, findings


def parse_skill_file(path: Path, *, root_index: int = 0, depth: int = 1) -> ParsedSkill:
    raw_bytes = path.read_bytes()
    content_hash = hashlib.sha256(raw_bytes).hexdigest()
    raw_text = _strip_bom(raw_bytes.decode("utf-8", errors="replace"))

    fm, body, findings = _parse_frontmatter(raw_text)
    folder_name = path.parent.name
    name = str(fm.get("name") or folder_name).strip()
    if not name:
        name = folder_name

    description = str(fm.get("description") or "").strip()
    if not description:
        # Derive fallback description from first non-heading paragraph of body
        for line in body.splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                description = s[:260]
                break
        findings.append({"severity": "warning", "code": "missing_description", "detail": "No frontmatter description"})

    # Security & hygiene linting
    if _CONTROL_CHAR_RE.search(raw_text):
        findings.append({"severity": "high", "code": "control_chars", "detail": "Contains hidden ASCII control characters"})

    check_zone = f"{name}\n{description}\n{body[:1200]}"
    for pat in _INJECTION_PATTERNS:
        if pat.search(check_zone):
            findings.append(
                {
                    "severity": "high",
                    "code": "prompt_injection_pattern",
                    "detail": f"Matched suspicious directive pattern: {pat.pattern}",
                }
            )
            break

    token_est = max(1, len(raw_text) // 4)
    if token_est > 4000:
        findings.append(
            {
                "severity": "info",
                "code": "oversized_skill",
                "detail": f"Large skill (~{token_est} tokens); consider outline/section loading or trimming",
            }
        )

    when_to_use = _extract_section(body, ("when to use", "trigger", "use when", "overview"))
    not_for = _extract_section(body, ("not for", "when not", "don't use", "avoid"))
    tags = _extract_tags(name, description, body)
    role = _infer_role(name, description)

    # Compact ~150-token synthetic index card
    card_parts = [f"Skill: {name}", f"Role: {role}", f"Description: {description[:360]}"]
    if when_to_use:
        card_parts.append(f"When to use: {when_to_use[:220]}")
    if not_for:
        card_parts.append(f"Not for: {not_for[:160]}")
    if tags:
        card_parts.append(f"Keywords: {', '.join(tags[:12])}")
    skill_card = "\n".join(card_parts)

    return ParsedSkill(
        name=name,
        path=path.resolve(),
        root_index=root_index,
        depth=depth,
        raw_text=raw_text,
        content_hash=content_hash,
        description=description,
        body=body,
        skill_card=skill_card,
        role=role,
        tags=tags,
        token_est=token_est,
        lint_findings=findings,
    )


def scan_skills(roots: Sequence[Path], *, exclude_dirs: Sequence[str] = ()) -> ScanResult:
    """Recursively scan skill roots in priority order (lower root_index & shallower path win)."""
    excluded = {d.lower() for d in exclude_dirs}
    canonical: Dict[str, ParsedSkill] = {}
    duplicates: List[Tuple[str, str, str]] = []
    skipped_errors: List[Dict[str, str]] = []
    seen_real_files: set[str] = set()

    for root_idx, root in enumerate(roots):
        if not root.exists() or not root.is_dir():
            continue
        root_res = root.resolve()
        for dirpath, dirnames, filenames in os.walk(root_res, followlinks=False):
            # Prune excluded and hidden directories in-place (deterministic order)
            dirnames[:] = sorted(
                d for d in dirnames if d.lower() not in excluded and not d.startswith(".")
            )
            if "SKILL.md" not in filenames:
                continue
            skill_file = Path(dirpath) / "SKILL.md"
            real_key = os.path.normcase(str(skill_file.resolve()))
            if real_key in seen_real_files:
                continue
            seen_real_files.add(real_key)
            try:
                rel_parts = skill_file.relative_to(root_res).parts
                depth = len(rel_parts)
                parsed = parse_skill_file(skill_file, root_index=root_idx, depth=depth)
            except Exception as exc:
                skipped_errors.append({"path": str(skill_file), "error": str(exc)})
                continue

            key = parsed.name.lower()
            existing = canonical.get(key)
            if existing is None:
                canonical[key] = parsed
            else:
                # Winner: lower root_index, then shallower depth, then lexicographically smaller path
                new_rank = (parsed.root_index, parsed.depth, str(parsed.path).lower())
                old_rank = (existing.root_index, existing.depth, str(existing.path).lower())
                if new_rank < old_rank:
                    duplicates.append((parsed.name, str(parsed.path), str(existing.path)))
                    canonical[key] = parsed
                else:
                    duplicates.append((existing.name, str(existing.path), str(parsed.path)))

    # Return keyed by exact canonical name
    by_name = {p.name: p for p in canonical.values()}
    return ScanResult(canonical=by_name, duplicates=duplicates, skipped_errors=skipped_errors)


def reindex_all(
    db: FoundryDB,
    ollama: Embedder,
    cfg: FoundryConfig,
    *,
    force: bool = False,
    batch_size: int = 32,
) -> Tuple[ReindexReport, ScanResult]:
    """Incrementally scan + embed changed skills + mirror pre-archive room."""
    scan = scan_skills(cfg.resolved_skill_roots, exclude_dirs=cfg.exclude_dirs)
    existing_hashes = db.get_existing_hashes()
    missing_embeddings = db.get_missing_embedding_names()

    to_embed: List[ParsedSkill] = []
    unchanged = 0
    lint_total = 0

    for skill in scan.canonical.values():
        lint_total += len(skill.lint_findings)
        prev = existing_hashes.get(skill.name)
        if not force and prev is not None and prev[0] == skill.content_hash and skill.name not in missing_embeddings:
            if prev[2] != str(skill.path):
                db.update_skill_path(skill.name, str(skill.path), skill.root_index)
            unchanged += 1
        else:
            to_embed.append(skill)

    embed_backend_used = cfg.embed_model
    embedded_count = 0

    # Batch-embed changed skills; degrade gracefully to FTS-only if Ollama is down
    for i in range(0, len(to_embed), batch_size):
        chunk = to_embed[i : i + batch_size]
        cards = [s.skill_card for s in chunk]
        vectors: List[Optional[List[float]]]
        try:
            vectors = ollama.embed_batch(cards, model=cfg.embed_model, keep_alive=cfg.embed_keep_alive)
        except Exception:
            embed_backend_used = "fts5_only_fallback"
            vectors = [None for _ in chunk]

        for s, vec in zip(chunk, vectors):
            if s.name in existing_hashes:
                prev_ver = existing_hashes[s.name][1]
            else:
                prev_ver = db.resolve_restored_skill_version(s.name, s.content_hash)
            db.upsert_skill(
                name=s.name,
                canonical_path=str(s.path),
                root_index=s.root_index,
                content_hash=s.content_hash,
                description=s.description,
                skill_card=s.skill_card,
                role=s.role,
                tags=", ".join(s.tags),
                token_est=s.token_est,
                embedding=vec,
                lint_findings=s.lint_findings,
                version=prev_ver,
            )
            embedded_count += 1

    pruned = db.prune_missing_skills(set(scan.canonical.keys()))
    db.replace_duplicates_snapshot(scan.duplicates)

    # Also mirror the Pre-Archive Room (never returned by find, only checked on no-fit)
    room_indexed = 0
    room_dir = cfg.pre_archive_path
    if room_dir.exists() and room_dir.is_dir():
        room_scan = scan_skills([room_dir], exclude_dirs=cfg.exclude_dirs)
        room_skills = list(room_scan.canonical.values())
        for i in range(0, len(room_skills), batch_size):
            chunk = room_skills[i : i + batch_size]
            try:
                vecs: List[Optional[List[float]]] = ollama.embed_batch(
                    [s.skill_card for s in chunk],
                    model=cfg.embed_model,
                    keep_alive=cfg.embed_keep_alive,
                )
            except Exception:
                vecs = [None for _ in chunk]
            for s, vec in zip(chunk, vecs):
                db.upsert_pre_archive_skill(
                    name=s.name,
                    path=str(s.path),
                    content_hash=s.content_hash,
                    description=s.description,
                    skill_card=s.skill_card,
                    embedding=vec,
                )
                room_indexed += 1
        db.prune_pre_archive(set(room_scan.canonical.keys()))

    report = ReindexReport(
        indexed_total=len(scan.canonical),
        embedded_new_or_changed=embedded_count,
        unchanged_skipped=unchanged,
        pruned=pruned,
        duplicates_found=len(scan.duplicates),
        lint_warnings_count=lint_total,
        room_indexed=room_indexed,
        embed_backend_used=embed_backend_used,
    )
    try:
        from skillfoundry.v3.planner import invalidate_catalog_cache

        invalidate_catalog_cache(db.db_path)
    except Exception:
        pass

    return report, scan
