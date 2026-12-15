"""Canonical JSON digests, section extraction, and Draft 2020-12 v3 manifest validation."""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from jsonschema import Draft202012Validator

_CONTRACTS_DIR = Path(__file__).resolve().parent / "contracts"
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
_MANDATORY_HEADING_KEYWORDS = (
    "when to use",
    "boundary",
    "boundaries",
    "rule",
    "rules",
    "policy",
    "guardrail",
    "guardrails",
    "verify",
    "verification",
    "check",
    "checks",
    "constraint",
    "constraints",
    "safety",
    "security",
    "do not",
    "never",
)


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 canonical JSON encoding (sorted keys, compact separators, finite numbers only)."""
    return json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(obj: Any) -> str:
    """64-character lowercase SHA-256 hex digest of canonical JSON."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


@lru_cache(maxsize=4)
def _manifest_validator() -> Draft202012Validator:
    raw = (_CONTRACTS_DIR / "v3.manifest.schema.json").read_text(encoding="utf-8")
    schema = json.loads(raw)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


@lru_cache(maxsize=4)
def load_tool_schemas() -> Dict[str, Dict[str, Any]]:
    raw = (_CONTRACTS_DIR / "v3.tools.json").read_text(encoding="utf-8")
    data = json.loads(raw)
    for spec in data.values():
        Draft202012Validator.check_schema(spec["input"])
        Draft202012Validator.check_schema(spec["output"])
    return data


def sanitize_identifier(raw: str, fallback: str = "section") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", (raw or "").strip().lower()).strip("-._")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"{fallback}-{cleaned}".strip("-._")
    if not _SAFE_ID_RE.match(cleaned):
        cleaned = fallback
    return cleaned[:128]


def compute_package_digests(entries: Sequence[Tuple[str, bytes]]) -> Tuple[str, str, List[Dict[str, Any]]]:
    """Compute canonical (package_sha, entry_sha, files_list) from (posix_rel_path, raw_bytes) pairs."""
    normalized: List[Tuple[str, bytes]] = []
    for rel, data in entries:
        norm_rel = str(rel).replace("\\", "/").lstrip("/")
        normalized.append((norm_rel, bytes(data)))
    normalized.sort(key=lambda x: x[0])

    h = hashlib.sha256()
    entry_sha = ""
    files_list: List[Dict[str, Any]] = []
    for rel, data in normalized:
        fsha = hashlib.sha256(data).hexdigest()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(data)
        h.update(b"\0")
        if rel == "SKILL.md":
            entry_sha = fsha
        files_list.append({"path": rel, "bytes": len(data), "sha256": fsha})

    pkg_sha = h.hexdigest()
    if not entry_sha and files_list:
        entry_sha = files_list[0]["sha256"]
    return pkg_sha, entry_sha, files_list


def compute_dir_digests(pkg_dir: Path) -> Tuple[str, str, List[Dict[str, Any]]]:
    """Scan a skill directory (or single SKILL.md parent) into canonical package digests."""
    entries: List[Tuple[str, bytes]] = []
    if pkg_dir.is_file():
        entries.append(("SKILL.md", pkg_dir.read_bytes()))
    elif pkg_dir.is_dir():
        for p in pkg_dir.rglob("*"):
            if p.is_file() and not p.is_symlink():
                rel = str(p.relative_to(pkg_dir)).replace("\\", "/")
                if rel.startswith(".git/"):
                    continue
                entries.append((rel, p.read_bytes()))
    return compute_package_digests(entries)


def parse_markdown_sections(raw_text: str) -> List[Dict[str, Any]]:
    """Parse SKILL.md into ordered sections with stable IDs, mandatory flags, token estimates, and text."""
    text = (raw_text or "").lstrip("\ufeff")
    body = text
    fm_block = ""
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            fm_block = f"---{parts[1]}---\n"
            body = parts[2]

    raw_sections: List[Tuple[str, List[str]]] = []
    current_heading = ""
    current_lines: List[str] = []

    for line in body.splitlines():
        m = re.match(r"^(#{1,4})\s+(.+?)\s*$", line.strip())
        if m:
            if current_heading or any(ln.strip() for ln in current_lines):
                raw_sections.append((current_heading or "Overview", current_lines))
            current_heading = m.group(2).strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_heading or any(ln.strip() for ln in current_lines):
        raw_sections.append((current_heading or "Instructions", current_lines))

    if not raw_sections:
        raw_sections = [("Instructions", [body])]

    sections: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    fm_tokens = max(1, len(fm_block) // 4) if fm_block else 0

    for idx, (heading, lines) in enumerate(raw_sections):
        base_id = sanitize_identifier(heading, fallback=f"sec-{idx + 1}")
        sec_id = base_id
        suffix = 2
        while sec_id in seen_ids:
            sec_id = f"{base_id[:110]}-{suffix}"
            suffix += 1
        seen_ids.add(sec_id)

        sec_text = "\n".join(lines).strip()
        tok = max(1, len(sec_text) // 4)
        if idx == 0:
            tok += fm_tokens
        low_head = heading.lower()
        is_mandatory = (
            len(raw_sections) == 1
            or idx == 0
            or any(kw in low_head for kw in _MANDATORY_HEADING_KEYWORDS)
        )
        sections.append(
            {
                "id": sec_id,
                "heading": heading[:128] or "Section",
                "mandatory": bool(is_mandatory),
                "token_est": max(1, int(tok)),
                "content": (fm_block + "\n" + sec_text).strip() if (idx == 0 and fm_block) else sec_text,
            }
        )

    if not any(s["mandatory"] for s in sections):
        sections[0]["mandatory"] = True
    return sections


def validate_manifest(manifest: Dict[str, Any]) -> None:
    """Raise jsonschema.ValidationError if manifest violates contracts/v3.manifest.schema.json."""
    _manifest_validator().validate(manifest)


def build_and_validate_manifest(
    *,
    skill: str,
    version: int,
    entry_sha: str,
    package_sha: str,
    files: Sequence[Dict[str, Any]],
    sections: Sequence[Dict[str, Any]],
    origin: str = "legacy",
    source_revision: str = "local",
    license_name: str = "UNKNOWN",
    permissions: Optional[Sequence[str]] = None,
    required_tools: Optional[Sequence[str]] = None,
    profiles: Optional[Sequence[str]] = None,
    capabilities: Optional[Sequence[str]] = None,
    inputs: Optional[Sequence[str]] = None,
    outputs: Optional[Sequence[str]] = None,
    edges: Optional[Sequence[Dict[str, Any]]] = None,
    suite_sha: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct and validate a canonical v3 skill package manifest."""
    clean_sections = [
        {
            "id": sanitize_identifier(str(s["id"])),
            "heading": str(s["heading"])[:128] or "Section",
            "mandatory": bool(s["mandatory"]),
            "token_est": max(1, int(s["token_est"])),
        }
        for s in sections
    ]
    if not clean_sections:
        clean_sections = [{"id": "instructions", "heading": "Instructions", "mandatory": True, "token_est": 1}]

    def _uniq_ids(vals: Optional[Sequence[str]]) -> List[str]:
        out: List[str] = []
        for v in vals or []:
            sv = sanitize_identifier(str(v), fallback="cap")
            if sv and sv not in out:
                out.append(sv)
            if len(out) >= 64:
                break
        return out

    clean_edges: List[Dict[str, Any]] = []
    seen_edges: set[Tuple[str, str, int]] = set()
    for e in edges or []:
        rel = str(e["relation"])
        peer = str(e["skill"])[:200]
        pver = max(1, int(e.get("version", 1)))
        ek = (rel, peer, pver)
        if peer == skill or ek in seen_edges:
            continue
        seen_edges.add(ek)
        clean_edges.append(
            {
                "relation": rel,
                "skill": peer,
                "version": pver,
                "inputs": _uniq_ids(e.get("inputs")),
                "outputs": _uniq_ids(e.get("outputs")),
            }
        )

    manifest: Dict[str, Any] = {
        "schema": 3,
        "skill": str(skill)[:200],
        "version": max(1, int(version)),
        "entry_sha": str(entry_sha).lower(),
        "package_sha": str(package_sha).lower(),
        "origin": origin if origin in ("legacy", "import", "created", "revision") else "legacy",
        "source_revision": (str(source_revision or "local").strip() or "local")[:128],
        "license": (str(license_name or "UNKNOWN").strip() or "UNKNOWN")[:128],
        "permissions": _uniq_ids(permissions),
        "required_tools": _uniq_ids(required_tools),
        "profiles": _uniq_ids(profiles),
        "capabilities": _uniq_ids(capabilities),
        "inputs": _uniq_ids(inputs),
        "outputs": _uniq_ids(outputs),
        "sections": clean_sections[:128],
        "edges": clean_edges[:64],
        "files": [
            {"path": str(f["path"])[:512], "bytes": max(0, int(f["bytes"])), "sha256": str(f["sha256"]).lower()}
            for f in files
        ][:4096],
        "suite_sha": str(suite_sha).lower() if suite_sha else None,
    }
    validate_manifest(manifest)
    return manifest
