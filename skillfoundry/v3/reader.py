"""U16: Progressive context loading, multi-file & multimodal package inspection, and foundry_read_v3 execution."""
from __future__ import annotations

import json
import mimetypes
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.policy import ensure_contained_path, validate_relative_package_path
from skillfoundry.v3.identity import (
    compute_dir_digests,
    parse_markdown_sections,
    sanitize_identifier,
)
from skillfoundry.v3.store import V3Error, V3Store

_MULTIMODAL_KINDS: Dict[str, Tuple[str, str]] = {
    ".png": ("image", "image/png"),
    ".jpg": ("image", "image/jpeg"),
    ".jpeg": ("image", "image/jpeg"),
    ".gif": ("image", "image/gif"),
    ".webp": ("image", "image/webp"),
    ".svg": ("image", "image/svg+xml"),
    ".pdf": ("pdf", "application/pdf"),
    ".mp3": ("audio", "audio/mpeg"),
    ".wav": ("audio", "audio/wav"),
    ".ogg": ("audio", "audio/ogg"),
    ".m4a": ("audio", "audio/mp4"),
    ".mp4": ("video", "video/mp4"),
    ".webm": ("video", "video/webm"),
}

_BINARY_MULTIMODAL_EXTS = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".mp3", ".wav", ".ogg", ".m4a", ".mp4", ".webm"}
)


def _probe_image_dimensions(ext: str, raw: bytes) -> Optional[Tuple[int, int]]:
    """Safely parse PNG/GIF/JPEG/WEBP pixel dimensions using pure stdlib without executing decoders."""
    try:
        if ext == ".png" and len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", raw[16:24])
            return int(w), int(h)
        if ext == ".gif" and len(raw) >= 10 and raw[:6] in (b"GIF87a", b"GIF89a"):
            w, h = struct.unpack("<HH", raw[6:10])
            return int(w), int(h)
        if ext in (".jpg", ".jpeg") and len(raw) >= 4 and raw[:2] == b"\xff\xd8":
            i = 2
            while i + 9 < len(raw):
                if raw[i] != 0xFF:
                    break
                marker = raw[i + 1]
                if marker in (0xC0, 0xC1, 0xC2):
                    h, w = struct.unpack(">HH", raw[i + 5 : i + 9])
                    return int(w), int(h)
                seg_len = struct.unpack(">H", raw[i + 2 : i + 4])[0]
                if seg_len < 2:
                    break
                i += 2 + seg_len
        if ext == ".webp" and len(raw) >= 30 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            chunk = raw[12:16]
            if chunk == b"VP8X" and len(raw) >= 30:
                w = 1 + int.from_bytes(raw[24:27], "little")
                h = 1 + int.from_bytes(raw[27:30], "little")
                return w, h
    except Exception:
        return None
    return None


def inspect_package_supporting_files(pkg_root: Path, files_meta: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Categorize supporting files in a multi-file skill package (references, templates, scripts, multimodal assets, other)."""
    groups: Dict[str, List[Dict[str, Any]]] = {
        "references": [],
        "templates": [],
        "scripts": [],
        "assets": [],
        "other": [],
    }
    for frow in sorted(files_meta, key=lambda x: str(x["path"])):
        rel = str(frow["path"]).replace("\\", "/")
        if rel == "SKILL.md":
            continue
        ext = Path(rel).suffix.lower()
        mm = _MULTIMODAL_KINDS.get(ext)
        entry: Dict[str, Any] = {
            "path": rel,
            "bytes": int(frow.get("bytes", 0)),
            "sha256": str(frow.get("sha256", "")),
            "token_est": max(1, int(frow.get("bytes", 0)) // 4) if ext not in _BINARY_MULTIMODAL_EXTS else 32,
        }
        if mm is not None:
            kind, media_type = mm
            entry["multimodal"] = True
            entry["asset_kind"] = kind
            entry["media_type"] = media_type
            fpath = pkg_root / Path(*rel.split("/"))
            if kind == "image" and ext != ".svg" and fpath.is_file() and not fpath.is_symlink():
                dims = _probe_image_dimensions(ext, fpath.read_bytes()[:65536])
                if dims is not None:
                    entry["width"], entry["height"] = dims
        else:
            entry["multimodal"] = False
            guessed, _ = mimetypes.guess_type(rel)
            entry["media_type"] = guessed or "text/plain"

        top = rel.split("/", 1)[0].lower() if "/" in rel else ""
        if entry["multimodal"] or top in ("assets", "media", "images", "diagrams"):
            groups["assets"].append(entry)
        elif top == "references":
            groups["references"].append(entry)
        elif top == "templates":
            groups["templates"].append(entry)
        elif top == "scripts":
            groups["scripts"].append(entry)
        else:
            groups["other"].append(entry)
    return groups


def _verify_no_symlink_traversal(base_dir: Path, target_path: Path) -> None:
    """Reject symlinks/junctions anywhere along the relative path inside base_dir."""
    base_res = base_dir.resolve()
    rel = target_path.relative_to(base_dir)
    cur = base_dir
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink() or (hasattr(cur, "is_junction") and cur.is_junction()):
            raise V3Error("UNAUTHORIZED", f"Symlink path blocked inside skill package: '{part}'.")
    ensure_contained_path(base_res, target_path)


def select_sections_within_budget(
    sections: Sequence[Dict[str, Any]],
    *,
    required_sections: Sequence[str] = (),
    requested_sections: Sequence[str] = (),
    budget: int,
    approved: bool = True,
) -> Dict[str, Any]:
    """Preserve source order, include all required + requested sections without truncation, or block cleanly on budget shortfall."""
    if not approved:
        return {
            "action": "block",
            "loaded_sections": [],
            "cost": 0,
            "truncated": False,
            "mandatory_included": False,
            "reason": "unapproved",
        }
    req_set = {str(s) for s in required_sections}
    want_set = {str(s) for s in requested_sections}

    known_ids = {str(s["id"]) for s in sections}
    if not (req_set <= known_ids):
        return {
            "action": "block",
            "loaded_sections": [],
            "cost": 0,
            "truncated": False,
            "mandatory_included": False,
            "reason": "missing_required_section",
        }

    must_have_ids: set[str] = set()
    for s in sections:
        sid = str(s["id"])
        if sid in req_set or sid in want_set or bool(s.get("mandatory", False)):
            must_have_ids.add(sid)

    must_cost = sum(int(s.get("tokens", s.get("token_est", 0))) for s in sections if str(s["id"]) in must_have_ids)
    if must_cost > int(budget):
        return {
            "action": "block",
            "loaded_sections": [],
            "cost": 0,
            "truncated": False,
            "mandatory_included": False,
            "reason": "budget",
        }

    include_optional = len(want_set) == 0 and len(req_set) == 0
    loaded_ids: List[str] = []
    running_cost = must_cost
    for s in sections:
        sid = str(s["id"])
        stok = int(s.get("tokens", s.get("token_est", 0)))
        if sid in must_have_ids:
            loaded_ids.append(sid)
        elif include_optional and (running_cost + stok <= int(budget)):
            loaded_ids.append(sid)
            running_cost += stok

    partial = len(loaded_ids) < len(sections)
    return {
        "action": "ok",
        "loaded_sections": loaded_ids,
        "cost": running_cost,
        "truncated": False,
        "partial": partial,
        "mandatory_included": True,
        "reason": "ok",
    }


def _read_verified_package_file(
    *,
    db: FoundryDB,
    cfg: FoundryConfig,
    drec: Dict[str, Any],
    skill: str,
    version: int,
    package_sha: str,
    pkg_root: Path,
    files_meta: Sequence[Dict[str, Any]],
    file_req: str,
    remaining_tokens: int,
    request_id: str,
) -> Dict[str, Any]:
    """Safely read a digest-verified relative file inside a multi-file/multimodal skill package."""
    try:
        safe_rel = validate_relative_package_path(file_req, max_depth=cfg.acquisition_max_depth)
    except ValueError as exc:
        raise V3Error("UNAUTHORIZED", f"Unsafe package file path '{file_req}': {exc}") from exc

    verified_map = {str(f["path"]).replace("\\", "/"): f for f in files_meta}
    if safe_rel not in verified_map:
        raise V3Error("NOT_FOUND", f"File '{safe_rel}' not found in verified package manifest for '{skill}'.")

    target_path = pkg_root / Path(*safe_rel.split("/"))
    try:
        _verify_no_symlink_traversal(pkg_root, target_path)
    except ValueError as exc:
        raise V3Error("UNAUTHORIZED", f"Package path escape blocked: {exc}") from exc

    if not target_path.is_file():
        raise V3Error("NOT_FOUND", f"Package file '{safe_rel}' is missing on disk.")

    raw_bytes = target_path.read_bytes()
    ext = target_path.suffix.lower()
    fmeta = verified_map[safe_rel]

    if ext in _BINARY_MULTIMODAL_EXTS:
        kind, media_type = _MULTIMODAL_KINDS.get(ext, ("binary", "application/octet-stream"))
        asset_manifest: Dict[str, Any] = {
            "skill": skill,
            "file": safe_rel,
            "asset_kind": kind,
            "media_type": media_type,
            "bytes": len(raw_bytes),
            "sha256": str(fmeta.get("sha256") or ""),
            "package_sha": package_sha,
        }
        if kind == "image":
            dims = _probe_image_dimensions(ext, raw_bytes[:65536])
            if dims is not None:
                asset_manifest["width"] = dims[0]
                asset_manifest["height"] = dims[1]
        content = json.dumps(asset_manifest, indent=2, sort_keys=True)
        tok = max(1, len(content) // 4)
        if tok > remaining_tokens:
            raise V3Error("INCOMPLETE", f"Asset metadata (~{tok} tokens) exceeds remaining_tokens={remaining_tokens}.")
        db.log_fetch(skill_name=skill, mode="section", query_id=drec.get("query_id"))
        return {
            "ok": True,
            "request_id": request_id,
            "data": {
                "skill": skill,
                "version": version,
                "package_sha": package_sha,
                "content": content,
                "tokens": tok,
                "partial": True,
                "mandatory_included": False,
            },
        }

    text_content = raw_bytes.decode("utf-8", errors="replace").lstrip("\ufeff")
    tok = max(1, len(text_content) // 4)
    if tok > remaining_tokens:
        raise V3Error("INCOMPLETE", f"Package file '{safe_rel}' (~{tok} tokens) exceeds remaining_tokens={remaining_tokens}.")
    if len(text_content) > 120000:
        raise V3Error("INCOMPLETE", f"Package file '{safe_rel}' exceeds maximum response size.")
    db.log_fetch(skill_name=skill, mode="section", query_id=drec.get("query_id"))
    return {
        "ok": True,
        "request_id": request_id,
        "data": {
            "skill": skill,
            "version": version,
            "package_sha": package_sha,
            "content": text_content or "(empty file)",
            "tokens": tok,
            "partial": safe_rel != "SKILL.md",
            "mandatory_included": safe_rel == "SKILL.md",
        },
    }


def build_skill_outline_markdown(
    *,
    skill: str,
    version: int,
    parsed_secs: Sequence[Dict[str, Any]],
    pkg_root: Optional[Path] = None,
    files_meta: Sequence[Dict[str, Any]] = (),
) -> str:
    """Build deterministic markdown outline listing SKILL.md sections and supporting multi-file/multimodal assets."""
    outline_lines = [f"# {skill} (v{version})"]
    for s in parsed_secs:
        tag = " [mandatory]" if s.get("mandatory") else ""
        outline_lines.append(f"- `{s['id']}`: {s['heading']} (~{s['token_est']} tokens){tag}")

    if pkg_root is not None and files_meta:
        grouped = inspect_package_supporting_files(pkg_root, files_meta)
        if any(grouped.values()):
            outline_lines.append("")
            outline_lines.append("## Supporting Files")
            for cat_key, label in (
                ("references", "References"),
                ("templates", "Templates"),
                ("scripts", "Scripts"),
                ("assets", "Multimodal Assets"),
                ("other", "Other Files"),
            ):
                entries = grouped[cat_key]
                if not entries:
                    continue
                outline_lines.append(f"### {label}")
                for item in entries:
                    if item.get("multimodal"):
                        dim_str = (
                            f", {item['width']}x{item['height']}"
                            if ("width" in item and "height" in item)
                            else ""
                        )
                        outline_lines.append(
                            f"- `{item['path']}` [{item['asset_kind']}: {item['media_type']}, {item['bytes']} bytes{dim_str}]"
                        )
                    else:
                        outline_lines.append(
                            f"- `{item['path']}` (~{item['token_est']} tokens, {item['bytes']} bytes)"
                        )
    return "\n".join(outline_lines)


def execute_read_v3(
    db: FoundryDB,
    store: V3Store,
    cfg: FoundryConfig,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute foundry_read_v3 verifying decision_id, workspace, skill, version, package_sha, and remaining_tokens."""
    request_id = str(params["request_id"])
    workspace = str(params["workspace"])
    decision_id = str(params["decision_id"])
    skill = str(params["skill"])
    version = int(params["version"])
    package_sha = str(params["package_sha"]).lower()
    mode = str(params["mode"])
    section_req = params.get("section")
    file_req = params.get("file")
    remaining_tokens = int(params["remaining_tokens"])

    drec = store.get_decision_with_items(decision_id)
    if drec is None:
        raise V3Error("NOT_FOUND", f"Decision '{decision_id}' not found.")
    if str(drec["workspace"]) != workspace:
        raise V3Error("UNAUTHORIZED", f"Decision '{decision_id}' belongs to another workspace.")

    chosen_item = next(
        (it for it in drec["items"] if str(it["skill"]) == skill and int(it["chosen"]) == 1),
        None,
    )
    if chosen_item is None:
        raise V3Error("UNAUTHORIZED", f"Skill '{skill}' was not approved in decision '{decision_id}'.")
    if int(chosen_item["version"]) != version or str(chosen_item["package_sha"]).lower() != package_sha:
        raise V3Error("STALE", f"Requested identity ({skill}@{version}) does not match decision '{decision_id}'.")

    head = store.get_head(skill)
    if head is None or str(head["state"]) != "active":
        raise V3Error("STALE", f"Skill '{skill}' is no longer active.")
    if int(head["version"]) != version or str(head["package_sha"]).lower() != package_sha:
        raise V3Error("STALE", f"Active version/digest of '{skill}' changed since planning.")

    row = db.get_skill(skill)
    skill_path = Path(row["canonical_path"]) if row else Path(str(head["object_ref"]))
    if not skill_path.is_file():
        raise V3Error("NOT_FOUND", f"Skill file on disk not found for '{skill}'.")

    pkg_root = skill_path.parent
    disk_pkg_sha, _, disk_files = compute_dir_digests(pkg_root)
    if disk_pkg_sha.lower() != package_sha:
        raise V3Error("STALE", f"On-disk package digest drifted for '{skill}'.")

    # Supporting file read mode (path-traversal & symlink proof)
    if mode == "file" or file_req:
        if not file_req:
            raise V3Error("INVALID", "file parameter is required when mode='file'.")
        return _read_verified_package_file(
            db=db,
            cfg=cfg,
            drec=drec,
            skill=skill,
            version=version,
            package_sha=package_sha,
            pkg_root=pkg_root,
            files_meta=disk_files,
            file_req=str(file_req),
            remaining_tokens=remaining_tokens,
            request_id=request_id,
        )

    raw_text = skill_path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
    parsed_secs = parse_markdown_sections(raw_text)

    if mode == "outline":
        # Check persistent prefetched outline cache in sf3_cache before rebuilding
        from skillfoundry.v3.flags import compute_policy_sha
        from skillfoundry.v3.performance import build_outline_cache_key

        cache_key = build_outline_cache_key(skill, version, package_sha)
        pol_sha = str(drec.get("policy_sha") or compute_policy_sha(cfg))
        cat_sha = str(drec.get("catalog_sha") or "")
        cached_outline = (
            store.cache_get(
                namespace="section",
                scope=workspace,
                key=cache_key,
                policy_sha=pol_sha,
                catalog_sha=cat_sha,
            )
            if cat_sha
            else None
        )
        if isinstance(cached_outline, dict) and isinstance(cached_outline.get("outline"), str):
            content = cached_outline["outline"]
        else:
            content = build_skill_outline_markdown(
                skill=skill,
                version=version,
                parsed_secs=parsed_secs,
                pkg_root=pkg_root,
                files_meta=disk_files,
            )
            if cat_sha:
                store.cache_put(
                    namespace="section",
                    scope=workspace,
                    key=cache_key,
                    policy_sha=pol_sha,
                    catalog_sha=cat_sha,
                    value={"skill": skill, "version": version, "package_sha": package_sha, "outline": content},
                    ttl_s=600,
                    max_entries=256,
                )
        tok = max(1, len(content) // 4)
        if tok > remaining_tokens:
            raise V3Error("INCOMPLETE", f"Outline (~{tok} tokens) exceeds remaining_tokens={remaining_tokens}.")
        db.log_fetch(skill_name=skill, mode="outline", query_id=drec.get("query_id"))
        return {
            "ok": True,
            "request_id": request_id,
            "data": {
                "skill": skill,
                "version": version,
                "package_sha": package_sha,
                "content": content,
                "tokens": tok,
                "partial": True,
                "mandatory_included": False,
            },
        }

    if mode == "section":
        if not section_req:
            raise V3Error("INVALID", "section parameter is required when mode='section'.")
        target_id = sanitize_identifier(str(section_req))
        if not any(s["id"] == target_id or target_id in s["id"] for s in parsed_secs):
            raise V3Error("NOT_FOUND", f"Section '{section_req}' not found in '{skill}'.")
        matched_ids = [s["id"] for s in parsed_secs if s["id"] == target_id or target_id in s["id"]][:1]
        sel = select_sections_within_budget(
            [{"id": s["id"], "tokens": s["token_est"], "mandatory": s["mandatory"]} for s in parsed_secs],
            requested_sections=matched_ids,
            budget=remaining_tokens,
            approved=True,
        )
        if sel["action"] != "ok":
            raise V3Error("INCOMPLETE", f"Mandatory + requested sections exceed remaining_tokens={remaining_tokens}.")
        loaded_set = set(sel["loaded_sections"])
        chunks = [s["content"] for s in parsed_secs if s["id"] in loaded_set and s["content"]]
        content = "\n\n".join(chunks).strip() or raw_text[:400]
        db.log_fetch(skill_name=skill, mode="section", query_id=drec.get("query_id"))
        return {
            "ok": True,
            "request_id": request_id,
            "data": {
                "skill": skill,
                "version": version,
                "package_sha": package_sha,
                "content": content[:120000],
                "tokens": int(sel["cost"]),
                "partial": bool(sel["partial"]),
                "mandatory_included": True,
            },
        }

    # mode == "full" (progressively drops non-mandatory bloat if full body exceeds remaining_tokens)
    full_tok = max(1, len(raw_text) // 4)
    if full_tok <= remaining_tokens and len(raw_text) <= 120000:
        db.log_fetch(skill_name=skill, mode="full", query_id=drec.get("query_id"))
        return {
            "ok": True,
            "request_id": request_id,
            "data": {
                "skill": skill,
                "version": version,
                "package_sha": package_sha,
                "content": raw_text,
                "tokens": full_tok,
                "partial": False,
                "mandatory_included": True,
            },
        }

    sel = select_sections_within_budget(
        [{"id": s["id"], "tokens": s["token_est"], "mandatory": s["mandatory"]} for s in parsed_secs],
        budget=remaining_tokens,
        approved=True,
    )
    if sel["action"] != "ok":
        raise V3Error("INCOMPLETE", f"Mandatory sections of '{skill}' exceed remaining_tokens={remaining_tokens}.")
    loaded_set = set(sel["loaded_sections"])
    content = "\n\n".join(s["content"] for s in parsed_secs if s["id"] in loaded_set and s["content"]).strip()
    db.log_fetch(skill_name=skill, mode="section", query_id=drec.get("query_id"))
    return {
        "ok": True,
        "request_id": request_id,
        "data": {
            "skill": skill,
            "version": version,
            "package_sha": package_sha,
            "content": content[:120000],
            "tokens": int(sel["cost"]),
            "partial": True,
            "mandatory_included": True,
        },
    }
