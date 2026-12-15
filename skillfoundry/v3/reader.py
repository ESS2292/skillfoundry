"""U16: Progressive context loading & token optimization + foundry_read_v3 execution."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.v3.identity import canonical_sha256, compute_dir_digests, parse_markdown_sections, sanitize_identifier
from skillfoundry.v3.store import V3Error, V3Store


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

    # Check if all explicitly required/requested section IDs exist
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

    # Preserve exact source order; include optional sections only if caller requested 'full' (no explicit request filter) and budget permits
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

    disk_pkg_sha, _, _ = compute_dir_digests(skill_path.parent)
    if disk_pkg_sha.lower() != package_sha:
        raise V3Error("STALE", f"On-disk package digest drifted for '{skill}'.")

    raw_text = skill_path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
    parsed_secs = parse_markdown_sections(raw_text)

    if mode == "outline":
        outline_lines = [f"# {skill} (v{version})"]
        for s in parsed_secs:
            tag = " [mandatory]" if s["mandatory"] else ""
            outline_lines.append(f"- `{s['id']}`: {s['heading']} (~{s['token_est']} tokens){tag}")
        content = "\n".join(outline_lines)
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

    # mode == "full" (still progressively drops non-mandatory bloat if full body exceeds remaining_tokens!)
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
