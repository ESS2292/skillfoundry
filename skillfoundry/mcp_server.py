"""FastMCP stdio server for SkillFoundry (consolidated 17-tool MCP surface)."""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from skillfoundry.acquisition import acquire_candidate, inspect_candidate
from skillfoundry.auditor import render_audit_markdown, run_audit
from skillfoundry.bridge import run_foundry_sleep
from skillfoundry.composition import compose_skills
from skillfoundry.config import FoundryConfig
from skillfoundry.creator import create_skill
from skillfoundry.db import FoundryDB
from skillfoundry.discovery import discover_skills
from skillfoundry.extraction import extract_lesson
from skillfoundry.indexer import reindex_all
from skillfoundry.ollama_client import OllamaClient
from skillfoundry.promoter import (
    adopt_staged_skill,
    auto_promote_staged_run,
    list_staged_runs,
    purge_garbage_skills,
    reject_staged_skill,
    rollback_skill,
)
from skillfoundry.resolver import resolve_task
from skillfoundry.retrieval import brainstorm_skills, find_skills
from skillfoundry.scorer import render_quality_markdown, score_all_skills
from skillfoundry.v3.services import (
    service_evaluate_v3,
    service_metrics_v3,
    service_plan_v3,
    service_read_v3,
    service_report_v3,
    service_status_v3,
)
from skillfoundry.validation import validate_skill_package

INSTRUCTIONS = """SkillFoundry mediates between agents and your local skill vault (keeping skills out of context).
- Before any non-trivial task, call foundry_find(intent, project_signals) in plain words (or foundry_plan for multi-step or decision-pinned routing).
- Weigh the ranked candidates and judge reasoning (fit, why, why_not). Follow the suggest line; "No skill fits, carry on" means proceed without a skill.
- Call foundry_get(skill, mode='full'|'outline'|'section'|'file') to read a skill in place. NEVER copy skill files into active agent folders.
- After acting on or rejecting a recommendation, ALWAYS call foundry_report(skill, outcome, note, cause):
    * worked          -> skill was relevant and helped complete the task
    * wrong_match     -> skill surfaced for the wrong task (trigger/description bug)
    * used_and_failed -> right topic, followed it, instructions fell short (SkillOpt evolution target)
- Live vault mutations require explicit gates: use foundry_promote(confirm=true) to approve staged proposals, foundry_rollback(confirm=true) to restore a prior version, and foundry_purge(dry_run=false, confirm=true) to permanently delete garbage skills."""


def _extract_outline(text: str) -> str:
    lines: List[str] = []
    in_fm = False
    for idx, line in enumerate(text.splitlines()):
        s = line.strip()
        if idx == 0 and s == "---":
            in_fm = True
            lines.append(line)
            continue
        if in_fm:
            lines.append(line)
            if s == "---":
                in_fm = False
                lines.append("")
            continue
        if s.startswith("#"):
            lines.append(s)
    return "\n".join(lines).strip()


def _extract_named_section(text: str, section_query: str) -> str:
    q = section_query.strip().lower()
    lines = text.splitlines()
    capture = False
    capture_level = 99
    out: List[str] = []
    for line in lines:
        m = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if m:
            level = len(m.group(1))
            title = m.group(2).strip().lower()
            if not capture and q in title:
                capture = True
                capture_level = level
                out.append(line)
                continue
            if capture and level <= capture_level:
                break
        if capture:
            out.append(line)
    return "\n".join(out).strip()


def _list_sibling_files(skill_path: Path) -> List[str]:
    parent = skill_path.parent
    if not parent.exists():
        return []
    siblings: List[str] = []
    for p in sorted(parent.rglob("*")):
        if p.is_file() and p.resolve() != skill_path.resolve():
            try:
                siblings.append(str(p.relative_to(parent)).replace("\\", "/"))
            except ValueError:
                pass
        if len(siblings) >= 40:
            break
    return siblings


# ── Core testable service functions ──────────────────────────────────────────

def service_find(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    *,
    intent: str,
    k: int = 5,
    project_signals: Optional[List[str]] = None,
    skip_judge: bool = False,
) -> Dict[str, Any]:
    res = find_skills(
        db,
        client,
        cfg,
        intent,
        k=k,
        project_signals=project_signals,
        use_judge=not skip_judge,
    )
    return res.to_dict()


def service_get(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    skill: str,
    mode: Literal["full", "outline", "section"] = "full",
    section: Optional[str] = None,
    query_id: Optional[int] = None,
) -> Dict[str, Any]:
    row = db.get_skill(skill)
    if not row:
        return {"error": f"Skill '{skill}' not found in index. Run foundry_find or foundry_reindex."}
    path = Path(row["canonical_path"])
    if not path.exists():
        return {"error": f"Indexed file missing on disk: {path}. Run foundry_reindex."}

    raw_text = path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
    truncated = False
    if mode == "outline":
        content = _extract_outline(raw_text)
    elif mode == "section":
        if not section:
            return {"error": "Parameter 'section' is required when mode='section'."}
        content = _extract_named_section(raw_text, section)
        if not content:
            return {
                "error": f"Section '{section}' not found in '{skill}'.",
                "available_outline": _extract_outline(raw_text),
            }
    else:
        if len(raw_text) > cfg.max_get_chars:
            content = raw_text[: cfg.max_get_chars] + "\n\n[...truncated at max_get_chars; use mode='section']"
            truncated = True
        else:
            content = raw_text

    db.log_fetch(skill_name=row["name"], mode=mode, query_id=query_id)
    return {
        "name": row["name"],
        "mode": mode,
        "role": row["role"],
        "version": int(row["version"]),
        "token_est": int(row["token_est"]),
        "path": str(path),
        "sibling_files": _list_sibling_files(path),
        "truncated": truncated,
        "content": content,
        "next": "Follow the skill, then call foundry_report(skill, outcome='worked'|'wrong_match'|'used_and_failed', note=...).",
    }


def service_report(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    skill: str,
    outcome: Literal["worked", "wrong_match", "used_and_failed"],
    note: Optional[str] = None,
    failure_type: Optional[Literal["stale_api", "missing_step", "too_rigid", "ambiguous", "other"]] = None,
    intent: Optional[str] = None,
    harness: str = "",
) -> Dict[str, Any]:
    oid = db.log_outcome(
        skill_name=skill,
        outcome=outcome,
        note=note,
        failure_type=failure_type,
        intent=intent,
        harness=harness,
        max_anchors=cfg.golden_anchors_per_skill,
    )
    return {
        "logged": True,
        "outcome_id": oid,
        "skill": skill,
        "outcome": outcome,
        "failure_type": failure_type,
        "harness": harness,
    }


def service_extract(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    *,
    intent: str,
    transcript_or_notes: str,
    harness: str = "",
    skill_name: Optional[str] = None,
    use_llm: bool = False,
) -> Dict[str, Any]:
    res = extract_lesson(
        db,
        client,
        cfg,
        intent=intent,
        transcript_or_notes=transcript_or_notes,
        harness=harness,
        skill_name=skill_name,
        use_llm=use_llm,
    )
    return res.to_dict()


def service_audit(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    include_clusters: bool = True,
    fmt: Literal["markdown", "json"] = "markdown",
) -> str:
    rep = run_audit(db, cfg, include_clusters=include_clusters)
    if fmt == "json":
        return json.dumps(rep.to_dict(), indent=2)
    return render_audit_markdown(rep)


def service_quality(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    fmt: Literal["markdown", "json"] = "markdown",
) -> str:
    rep = score_all_skills(
        db,
        cfg,
        near_dupe_cosine=cfg.garbage_near_dupe_cosine,
        garbage_threshold=cfg.garbage_score_threshold,
    )
    if fmt == "json":
        return json.dumps(rep.to_dict(), indent=2)
    return render_quality_markdown(rep)


def service_stats(db: FoundryDB, cfg: FoundryConfig) -> Dict[str, Any]:
    stats = db.get_summary_stats()
    staged_runs = []
    if cfg.staging_path.exists():
        staged_runs = sorted([p.name for p in cfg.staging_path.iterdir() if p.is_dir()], reverse=True)[:5]
    stats["recent_staged_runs"] = staged_runs
    stats["models"] = {
        "embed": cfg.embed_model,
        "judge": cfg.judge_model if cfg.judge_enabled else "disabled",
        "sleep": f"{cfg.sleep_backend}:{cfg.sleep_model}",
    }
    return stats


def service_reindex(db: FoundryDB, client: Any, cfg: FoundryConfig, *, force: bool = False) -> Dict[str, Any]:
    rep, _ = reindex_all(db, client, cfg, force=force)
    return {
        "indexed_total": rep.indexed_total,
        "embedded_new_or_changed": rep.embedded_new_or_changed,
        "unchanged_skipped": rep.unchanged_skipped,
        "pruned": rep.pruned,
        "duplicates_found": rep.duplicates_found,
        "lint_warnings_count": rep.lint_warnings_count,
        "room_indexed": rep.room_indexed,
        "embed_backend_used": rep.embed_backend_used,
    }


def service_discover(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    *,
    query: str,
    limit: int = 10,
    sources: Optional[List[str]] = None,
    offline: bool = False,
    force_external: bool = False,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    res = discover_skills(
        db,
        client,
        cfg,
        query,
        limit=limit,
        source_ids=sources,
        offline=offline,
        skip_if_local_hit=not force_external,
        force_refresh=force_refresh,
    )
    return res.to_dict()


def service_inspect(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    candidate_id: str,
    local_dir: Optional[str] = None,
    fetch_if_needed: bool = True,
) -> Dict[str, Any]:
    res = inspect_candidate(
        db,
        cfg,
        candidate_id,
        local_dir=Path(local_dir) if local_dir else None,
        fetch_if_needed=fetch_if_needed,
    )
    return res.to_dict()


def service_acquire(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    *,
    candidate_id: str,
    local_dir: Optional[str] = None,
    promote: bool = False,
    allow_review_override: bool = False,
) -> Dict[str, Any]:
    res = acquire_candidate(
        db,
        cfg,
        candidate_id,
        local_dir=Path(local_dir) if local_dir else None,
        promote=promote,
        allow_review_override=allow_review_override,
        ollama_client=client,
    )
    return res.to_dict()


def service_validate(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    *,
    package_dir: str,
    target_type: str = "package",
    run_behavioral: bool = False,
) -> Dict[str, Any]:
    res = validate_skill_package(
        db,
        cfg,
        Path(package_dir),
        target_type=target_type,
        client=client,
        run_behavioral=run_behavioral,
    )
    return res.to_dict()


def service_create(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    *,
    intent: str,
    skill_name: Optional[str] = None,
    requirements: Optional[List[str]] = None,
    constraints: Optional[List[str]] = None,
    reference_notes: str = "",
    run_behavioral: bool = False,
    promote: bool = False,
) -> Dict[str, Any]:
    res = create_skill(
        db,
        cfg,
        intent,
        skill_name=skill_name,
        requirements=requirements,
        constraints=constraints,
        reference_notes=reference_notes,
        client=client,
        run_behavioral=run_behavioral,
        promote=promote,
        ollama_client=client,
    )
    return res.to_dict()


def service_evolve(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    *,
    skills: Optional[List[str]] = None,
    backend_name: Optional[str] = None,
    dry_run: bool = False,
    force: bool = False,
    auto_promote: bool = False,
) -> Dict[str, Any]:
    res = run_foundry_sleep(
        db,
        cfg,
        skills=skills,
        backend_name=backend_name,
        dry_run=dry_run,
        force=force,
        ollama_client=client,
    )
    out = res.to_dict()
    if auto_promote and cfg.auto_promote_low_risk and res.staged_skills:
        out["auto_promotion"] = auto_promote_staged_run(db, cfg, run_id=res.run_id, ollama_client=client)
    return out


def service_promote(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    *,
    skill_name: str,
    run_id: Optional[str] = None,
    action: Literal["approve", "reject"] = "approve",
    reason: str = "rejected_by_reviewer",
    reviewer: str = "human",
    confirm: bool = False,
) -> Dict[str, Any]:
    if not confirm:
        runs = list_staged_runs(cfg)
        if run_id:
            runs = [r for r in runs if r["run_id"] == run_id]
        matches = [
            {"run_id": r["run_id"], "skill_name": row["skill_name"], "status": row.get("status", "pending")}
            for r in runs
            for row in r.get("pending_skills", [])
            if row["skill_name"] == skill_name
        ]
        return {
            "confirmed": False,
            "action": action,
            "skill_name": skill_name,
            "matching_proposals": matches,
            "message": "Preview only. Re-run with confirm=true to apply this staged promotion or rejection.",
        }

    if action == "reject":
        if not run_id:
            return {"error": "Parameter 'run_id' is required when action='reject'."}
        return reject_staged_skill(
            cfg,
            skill_name=skill_name,
            run_id=run_id,
            reason=reason,
            reviewer=reviewer,
        )

    return adopt_staged_skill(
        db,
        cfg,
        skill_name=skill_name,
        run_id=run_id,
        ollama_client=client,
    )


def service_rollback(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    *,
    skill_name: str,
    target_version: Optional[int] = None,
    confirm: bool = False,
) -> Dict[str, Any]:
    return rollback_skill(
        db,
        cfg,
        skill_name=skill_name,
        target_version=target_version,
        confirm=confirm,
        ollama_client=client,
    )


def service_purge(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    *,
    skill_names: List[str],
    dry_run: bool = True,
    force_protected: bool = False,
    confirm: bool = False,
) -> Dict[str, Any]:
    effective_dry_run = dry_run or not confirm
    result = purge_garbage_skills(
        db,
        cfg,
        skill_names=skill_names,
        dry_run=effective_dry_run,
        force_protected=force_protected,
        ollama_client=client,
    )
    if not dry_run and not confirm:
        result["confirm_required"] = True
        result["message"] = "Permanent deletion requires confirm=true; executed dry_run=true preview instead."
    return result


def service_compose(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    *,
    intent: str,
    requirements: Optional[List[str]] = None,
    project_signals: Optional[List[str]] = None,
    max_skills: int = 3,
    token_budget: int = 8000,
    allowed_tools: Optional[List[str]] = None,
    denied_tools: Optional[List[str]] = None,
    allowed_restricted: bool = False,
) -> Dict[str, Any]:
    res = compose_skills(
        db,
        client,
        cfg,
        intent=intent,
        requirements=requirements,
        project_signals=project_signals,
        max_skills=max_skills,
        token_budget=token_budget,
        allowed_tools=allowed_tools,
        denied_tools=denied_tools,
        allowed_restricted=allowed_restricted,
    )
    return res.to_dict()


def service_resolve(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    *,
    intent: str,
    project_signals: Optional[List[str]] = None,
    constraints: Optional[Dict[str, Any]] = None,
    use_judge: bool = True,
) -> Dict[str, Any]:
    res = resolve_task(
        db,
        client,
        cfg,
        intent,
        project_signals=project_signals,
        constraints=constraints,
        use_judge=use_judge,
    )
    return res.to_dict()


# ── FastMCP tool definitions (17 consolidated, verb-first tools) ─────────────

mcp = FastMCP("skillfoundry", instructions=INSTRUCTIONS)


def _runtime() -> tuple[FoundryConfig, FoundryDB, OllamaClient]:
    cfg = FoundryConfig.load()
    db = FoundryDB(cfg.db_file)
    client = OllamaClient(cfg)
    return cfg, db, client


# ── Pydantic input models (100% Field description coverage) ──────────────────

class FindInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    intent: str = Field(
        ...,
        min_length=2,
        max_length=1000,
        description="Plain-language description of the task or exploration topic.",
    )
    mode: Literal["ranked", "brainstorm"] = Field(
        default="ranked",
        description="ranked returns the top matching skills with judge fit reasoning; brainstorm returns a diverse sweep plus 2 random wildcards.",
    )
    k: int = Field(
        default=5,
        ge=1,
        le=12,
        description="Maximum number of skill candidates to return (brainstorm defaults well to 6-12).",
    )
    project_signals: Optional[List[str]] = Field(
        default=None,
        description="Optional stack keywords detected in the workspace (e.g. ['python', 'nextjs', 'windows']). Used only in ranked mode.",
    )
    skip_judge: bool = Field(
        default=False,
        description="Skip the local gemma4:e2b reasoning judge for a faster ranked result. Ignored in brainstorm mode.",
    )


class PlanRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Unique identifier for this requirement within the request (alphanumeric, '.', '_', or '-').",
    )
    text: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Plain-language description of the capability or deliverable required.",
    )
    required: bool = Field(
        ...,
        description="Whether this requirement must be satisfied for the plan to succeed.",
    )
    needs: List[str] = Field(
        ...,
        max_length=64,
        description="IDs of prerequisite requirements that must complete before this requirement.",
    )
    artifacts: List[str] = Field(
        ...,
        max_length=64,
        description="Expected output artifact types produced by this requirement (e.g. ['csv', 'svg']).",
    )


class PlanInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    intent: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Goal or multi-step task to plan, compose, or resolve across skills.",
    )
    mode: Literal["auto", "compose", "resolve", "pinned"] = Field(
        default="auto",
        description="compose builds an ordered skill set; resolve runs Analyze->Recall->Compose->Discover->Acquire->Create; pinned creates a decision-attributed v3 plan; auto uses pinned when request_id and workspace are provided, else compose when requirements are provided, else resolve.",
    )
    project_signals: Optional[List[str]] = Field(
        default=None,
        description="Optional stack keywords detected in the workspace (used in compose and resolve modes).",
    )
    requirements: Optional[List[str]] = Field(
        default=None,
        description="Plain-text requirement strings for compose mode.",
    )
    structured_requirements: Optional[List[PlanRequirement]] = Field(
        default=None,
        max_length=16,
        description="Structured dependency-aware requirements for pinned mode (each with id, text, required, needs, artifacts).",
    )
    constraints: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional policy/budget constraints for resolve mode (offline, requirements, token_budget, allow_discover, allow_create, promote).",
    )
    max_skills: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Maximum number of skills allowed in the resulting plan.",
    )
    token_budget: int = Field(
        default=8000,
        ge=1,
        le=30000,
        description="Maximum total token budget across selected skills and sections.",
    )
    use_judge: bool = Field(
        default=True,
        description="Allow the confidence-gated local gemma4:e2b reasoning judge in resolve mode.",
    )
    request_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Idempotency key required for pinned mode. Replaying the same request_id returns the cached decision without duplicating records.",
    )
    workspace: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Workspace scope identifier required for pinned mode.",
    )
    harness: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Calling agent harness identifier required for pinned mode (e.g. 'claude-code', 'codex').",
    )
    model: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Active model identifier required for pinned mode.",
    )
    allowed_tools: List[str] = Field(
        default_factory=list,
        max_length=64,
        description="Allowlist of tool names permitted in pinned mode (empty means no explicit allowlist filter).",
    )
    denied_tools: List[str] = Field(
        default_factory=list,
        max_length=64,
        description="Denylist of tool names disallowed in pinned mode.",
    )
    offline: bool = Field(
        default=False,
        description="When true in pinned mode, forbid external network discovery.",
    )
    allow_discover: bool = Field(
        default=False,
        description="When true in pinned mode, allow external skill catalog discovery if local vault has no match.",
    )
    allow_create: bool = Field(
        default=False,
        description="When true in pinned mode, allow drafting a new skill candidate when no match exists.",
    )


class GetInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    skill: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Exact skill name returned by foundry_find or foundry_plan.",
    )
    mode: Literal["full", "outline", "section", "file"] = Field(
        default="full",
        description="Load full SKILL.md, heading outline, one named section, or a sibling package file (file requires pinned decision fields).",
    )
    section: Optional[str] = Field(
        default=None,
        max_length=200,
        description="Heading name to extract when mode='section'.",
    )
    file: Optional[str] = Field(
        default=None,
        max_length=256,
        description="Relative path of a sibling file inside the skill package when mode='file'.",
    )
    query_id: Optional[int] = Field(
        default=None,
        description="Optional numeric query_id from foundry_find to link fetch telemetry.",
    )
    request_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Idempotency key for decision-pinned v3 reads.",
    )
    workspace: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Workspace scope identifier for decision-pinned v3 reads.",
    )
    harness: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Calling harness identifier for decision-pinned v3 reads.",
    )
    model: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Active model identifier for decision-pinned v3 reads.",
    )
    decision_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Decision ID from foundry_plan(mode='pinned'). Supplying this enables strict SHA-256 integrity verification.",
    )
    version: Optional[int] = Field(
        default=None,
        ge=1,
        description="Pinned skill version integer required when decision_id is set.",
    )
    package_sha: Optional[str] = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
        description="Expected 64-char lowercase hex SHA-256 digest of the skill package when decision_id is set.",
    )
    remaining_tokens: Optional[int] = Field(
        default=None,
        ge=1,
        le=30000,
        description="Remaining context token budget enforced during decision-pinned progressive reads.",
    )


class ReportInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    skill: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Exact skill name being evaluated.",
    )
    outcome: Literal["worked", "wrong_match", "used_and_failed"] = Field(
        ...,
        description="worked=skill helped complete the task; wrong_match=wrong skill surfaced; used_and_failed=right skill but instructions fell short.",
    )
    note: str = Field(
        default="",
        max_length=1000,
        description="Concise diagnostic note explaining why the skill worked or failed (capped at 500 chars in pinned telemetry mode).",
    )
    failure_type: Optional[Literal["stale_api", "missing_step", "too_rigid", "ambiguous", "other"]] = Field(
        default=None,
        description="Legacy failure category for standard (non-pinned) outcome logging.",
    )
    cause: Optional[
        Literal["retrieval", "instructions", "model", "tool", "dependency", "permission", "environment", "other"]
    ] = Field(
        default=None,
        description="Optional 8-cause root-cause category for pinned v3 failure attribution (auto-diagnosed if omitted).",
    )
    intent: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Original task intent for standard outcome logging (auto-recovered if omitted).",
    )
    harness: str = Field(
        default="",
        max_length=128,
        description="Calling harness identifier (e.g. 'claude-code', 'codex', 'kerr'). Required in pinned mode.",
    )
    request_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Idempotency key for pinned mode. Duplicate request_id with identical payload returns the original result_id without double-counting.",
    )
    workspace: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Workspace scope identifier required in pinned mode.",
    )
    model: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Active model identifier required in pinned mode.",
    )
    decision_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Decision ID from foundry_plan(mode='pinned'). Supplying this with package_sha activates idempotent v3 telemetry and 8-cause diagnosis.",
    )
    version: Optional[int] = Field(
        default=None,
        ge=1,
        description="Pinned skill version integer required in pinned mode.",
    )
    package_sha: Optional[str] = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
        description="64-char lowercase hex SHA-256 package digest required in pinned mode.",
    )
    evidence_ref: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Optional verifiable artifact or test-run reference ID. Marks the outcome as verified for learning eligibility.",
    )
    skill_tokens: int = Field(
        default=0,
        ge=0,
        description="Estimated token count loaded from the skill during execution (pinned mode).",
    )
    latency_ms: int = Field(
        default=0,
        ge=0,
        description="End-to-end execution latency in milliseconds (pinned mode).",
    )


class ExtractInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    intent: str = Field(
        ...,
        min_length=4,
        max_length=500,
        description="Goal or recurring workflow solved in the transcript.",
    )
    transcript_or_notes: str = Field(
        ...,
        min_length=10,
        max_length=8000,
        description="Execution notes or steps to distill; secrets and local paths are automatically redacted.",
    )
    harness: str = Field(
        default="",
        max_length=64,
        description="Source harness identifier (e.g. 'claude-code', 'codex').",
    )
    skill_name: Optional[str] = Field(
        default=None,
        max_length=120,
        description="Optional target kebab-case skill name when merging into or staging a specific skill.",
    )
    use_llm: bool = Field(
        default=False,
        description="When true, distill steps using local gemma4:e2b (keep_alive=0); defaults to deterministic extraction.",
    )


class DiscoverInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    query: str = Field(
        ...,
        min_length=2,
        max_length=500,
        description="Generic capability query (do not include secrets, credentials, or local file paths).",
    )
    limit: int = Field(
        default=10,
        ge=1,
        le=20,
        description="Maximum number of normalized external candidates to return.",
    )
    sources: Optional[List[str]] = Field(
        default=None,
        description="Optional subset of configured external source IDs to search.",
    )
    offline: bool = Field(
        default=False,
        description="Read from the local SQLite discovery cache only; never make network requests.",
    )
    force_external: bool = Field(
        default=False,
        description="Query external sources even if the local vault already contains a strong match.",
    )
    force_refresh: bool = Field(
        default=False,
        description="Bypass the SQLite discovery cache TTL and fetch fresh metadata.",
    )


class InspectInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    candidate_id: Optional[str] = Field(
        default=None,
        min_length=2,
        max_length=128,
        description="External candidate ID from foundry_discover to inspect in quarantine.",
    )
    package_dir: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=500,
        description="Path to a staged or local skill directory to validate deterministically (used when candidate_id is omitted).",
    )
    local_dir: Optional[str] = Field(
        default=None,
        description="Optional local fixture directory to inspect in quarantine alongside candidate_id.",
    )
    fetch_if_needed: bool = Field(
        default=True,
        description="When true, download external candidate files into quarantine if not already cached locally.",
    )
    target_type: Literal["package", "created", "revised"] = Field(
        default="package",
        description="Validation profile to apply when validating package_dir.",
    )
    run_behavioral: bool = Field(
        default=False,
        description="When true with package_dir, also run a local LLM baseline-vs-candidate comparison.",
    )


class AcquireInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    candidate_id: str = Field(
        ...,
        min_length=2,
        max_length=128,
        description="Candidate ID from foundry_discover to quarantine, inspect, and stage.",
    )
    local_dir: Optional[str] = Field(
        default=None,
        description="Optional local fixture directory to acquire instead of fetching remotely.",
    )
    promote: bool = Field(
        default=False,
        description="Promote into the live Vault after staging (requires explicit policy authorization; default stages only).",
    )
    allow_review_override: bool = Field(
        default=False,
        description="Explicit human review override permitting HOLD_REVIEW candidates to proceed to staging.",
    )


class CreateInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    intent: str = Field(
        ...,
        min_length=4,
        max_length=1000,
        description="Capability gap or workflow goal for the new skill.",
    )
    skill_name: Optional[str] = Field(
        default=None,
        max_length=120,
        description="Optional kebab-case skill identifier.",
    )
    requirements: Optional[List[str]] = Field(
        default=None,
        description="Explicit functional requirements the skill must cover.",
    )
    constraints: Optional[List[str]] = Field(
        default=None,
        description="Explicit safety guardrails and operational constraints.",
    )
    reference_notes: str = Field(
        default="",
        max_length=3000,
        description="Trusted reference notes or examples to ground the generated skill.",
    )
    run_behavioral: bool = Field(
        default=False,
        description="Run a local LLM baseline comparison in addition to deterministic validation checks.",
    )
    promote: bool = Field(
        default=False,
        description="Promote into the live Vault after all checks pass (default stages only).",
    )


class EvolveInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    skills: Optional[List[str]] = Field(
        default=None,
        description="Optional list of target skill names to evolve (omitting evaluates eligible skills).",
    )
    backend: Literal["ollama", "mock"] = Field(
        default="ollama",
        description="Optimizer backend used to draft candidate revisions.",
    )
    dry_run: bool = Field(
        default=False,
        description="When true, preview evolution targets without staging revised packages.",
    )
    force: bool = Field(
        default=False,
        description="Force evolution even if cooldown or outcome thresholds are not yet met.",
    )
    auto_promote: bool = Field(
        default=False,
        description="Auto-promote low-risk staged revisions only if config.auto_promote_low_risk=true.",
    )


class EvaluateInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    request_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Idempotency key. Replaying the same request_id returns the existing evaluation_id and state without duplicate queueing.",
    )
    workspace: str = Field(
        ...,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Workspace scope identifier for this evaluation run.",
    )
    harness: str = Field(
        ...,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Calling harness identifier submitting the evaluation.",
    )
    model: str = Field(
        ...,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Model identifier associated with the evaluation request.",
    )
    run_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Staging run identifier containing the candidate package.",
    )
    skill: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Exact skill name under evaluation.",
    )
    candidate_sha: str = Field(
        ...,
        pattern=r"^[a-f0-9]{64}$",
        description="64-char lowercase hex SHA-256 digest of the challenger candidate package.",
    )
    baseline_sha: str = Field(
        ...,
        pattern=r"^[a-f0-9]{64}$",
        description="64-char lowercase hex SHA-256 digest of the incumbent baseline package.",
    )
    suite_sha: str = Field(
        ...,
        pattern=r"^[a-f0-9]{64}$",
        description="64-char lowercase hex SHA-256 digest of the benchmark evaluation suite.",
    )
    profile: str = Field(
        ...,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Benchmark evaluation profile name (e.g. 'default', 'strict').",
    )


class PromoteInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    skill_name: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Exact name of the staged skill proposal to approve or reject.",
    )
    run_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Staging run ID containing the proposal (required when action='reject'; optional disambiguator for action='approve').",
    )
    action: Literal["approve", "reject"] = Field(
        default="approve",
        description="approve installs the SHA-256 verified proposal into the live Vault; reject records a non-destructive rejection receipt.",
    )
    reason: str = Field(
        default="rejected_by_reviewer",
        max_length=500,
        description="Audit reason recorded when action='reject'.",
    )
    reviewer: str = Field(
        default="human",
        max_length=128,
        description="Reviewer identity recorded on the rejection receipt when action='reject'.",
    )
    confirm: bool = Field(
        default=False,
        description="Explicit authorization required to modify the live Vault or write a rejection receipt. When false, returns a preview only.",
    )


class RollbackInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    skill: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Exact name of the live Vault skill to restore.",
    )
    target_version: Optional[int] = Field(
        default=None,
        ge=1,
        description="Specific prior version number to restore (defaults to the most recent prior approved version).",
    )
    confirm: bool = Field(
        default=False,
        description="Explicit authorization required to overwrite the live Vault file and reindex.",
    )


class PurgeInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    skill_names: List[str] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="Exact names of garbage skill folders to preview or permanently delete.",
    )
    dry_run: bool = Field(
        default=True,
        description="When true (default), simulate deletion and report protected/missing skills without removing files.",
    )
    force_protected: bool = Field(
        default=False,
        description="Override protected-skill checks (core skills and skills with worked outcomes). Use with extreme caution.",
    )
    confirm: bool = Field(
        default=False,
        description="Explicit confirmation required alongside dry_run=false to permanently delete skill folders after git checkpointing.",
    )


class AuditInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    view: Literal["audit", "quality"] = Field(
        default="audit",
        description="audit produces the 5-queue digest (duplicates, overlaps, lint, trigger-tuning, gaps); quality scores skills into KEEP, EVOLVE, or GARBAGE purge candidates.",
    )
    include_clusters: bool = Field(
        default=True,
        description="Include near-duplicate similarity clusters in audit view (ignored in quality view).",
    )
    format: Literal["markdown", "json"] = Field(
        default="markdown",
        description="Output format: human-readable markdown or structured json.",
    )


class StatsInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    view: Literal["summary", "metrics", "status"] = Field(
        default="summary",
        description="summary returns vault health, usage, and recent staged runs; metrics queries time-series v3 telemetry; status inspects a specific decision, evaluation, or operation receipt.",
    )
    request_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Request identifier required for metrics and status views.",
    )
    workspace: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Workspace scope identifier required for metrics and status views.",
    )
    harness: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Calling harness identifier required for metrics and status views.",
    )
    model: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Model identifier required for metrics and status views.",
    )
    from_ms: Optional[int] = Field(
        default=None,
        ge=0,
        description="Inclusive start timestamp in epoch milliseconds (required for metrics view).",
    )
    to_ms: Optional[int] = Field(
        default=None,
        ge=0,
        description="Inclusive end timestamp in epoch milliseconds (required for metrics view).",
    )
    group: Literal["skill", "profile", "cause", "day"] = Field(
        default="skill",
        description="Grouping dimension for metrics view.",
    )
    cursor: Optional[str] = Field(
        default=None,
        description="Pagination cursor returned by a previous metrics query.",
    )
    limit: int = Field(
        default=50,
        ge=1,
        le=100,
        description="Maximum rows to return in metrics view (1-100).",
    )
    kind: Optional[Literal["decision", "evaluation", "operation"]] = Field(
        default=None,
        description="Entity kind to inspect in status view.",
    )
    ref: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Decision, evaluation, or operation reference ID to inspect in status view.",
    )


class ReindexInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    force: bool = Field(
        default=False,
        description="When true, re-embed all SKILL.md files even if their content hash has not changed.",
    )


# ── Registered MCP tools (17 tools, zero _v3 suffixes) ───────────────────────

@mcp.tool(
    name="foundry_find",
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
async def foundry_find(params: FindInput) -> str:
    """Search the local skill vault for matching skills or run a diverse ideation sweep.

    Use when: choosing a skill before a non-trivial task (mode='ranked') or exploring adjacent ideas with 2 random wildcards (mode='brainstorm').
    Do not use for: multi-step dependency composition or external web search (use foundry_plan or foundry_discover).
    Side effects: read-only local query; never modifies files or rankings. Repeating identical queries is safe and idempotent.
    """
    cfg, db, client = _runtime()
    if params.mode == "brainstorm":
        data = await asyncio.to_thread(brainstorm_skills, db, client, cfg, params.intent, k=max(2, params.k))
    else:
        data = await asyncio.to_thread(
            service_find,
            db,
            client,
            cfg,
            intent=params.intent,
            k=params.k,
            project_signals=params.project_signals,
            skip_judge=params.skip_judge,
        )
    return json.dumps(data, indent=2)


@mcp.tool(
    name="foundry_plan",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=True,
    ),
)
async def foundry_plan(params: PlanInput) -> str:
    """Plan, compose, or resolve an ordered, budget-bounded set of skills for a task.

    Use when: covering multi-part requirements (mode='compose'), running the full Analyze->Recall->Compose->Discover->Acquire->Create pipeline (mode='resolve'), or issuing a decision-attributed v3 plan (mode='pinned').
    Do not use for: quick single-skill lookup in the local vault (use foundry_find).
    Side effects: mode='compose' is read-only; mode='resolve' may discover/stage candidates if enabled in constraints; mode='pinned' records a decision row in SQLite (replaying the same request_id returns the cached decision without duplicating records).
    """
    cfg, db, client = _runtime()
    mode = params.mode
    if mode == "auto":
        if params.request_id and params.workspace:
            mode = "pinned"
        elif params.requirements:
            mode = "compose"
        else:
            mode = "resolve"

    nested = dict(params.constraints or {})
    allowed_constraint_keys = {
        "offline",
        "allow_discover",
        "allow_acquire",
        "allow_create",
        "promote",
        "allow_review_override",
        "token_budget",
        "max_skills",
        "min_local_confidence",
        "allowed_tools",
        "denied_tools",
        "requirements",
    }
    unknown_keys = sorted(str(k) for k in nested.keys() if k not in allowed_constraint_keys)
    if unknown_keys:
        return json.dumps(
            {"error": f"Unknown constraints field(s): {', '.join(unknown_keys)}."},
            indent=2,
        )
    merged_constraints = dict(nested)
    # Strictest policy always wins across top-level and nested constraints
    merged_constraints["offline"] = bool(params.offline or nested.get("offline", False))
    merged_constraints["allow_discover"] = bool(params.allow_discover and nested.get("allow_discover", True))
    merged_constraints["allow_create"] = bool(params.allow_create and nested.get("allow_create", True))
    nested_budget = nested.get("token_budget")
    merged_constraints["token_budget"] = (
        min(int(params.token_budget), int(nested_budget))
        if nested_budget is not None
        else int(params.token_budget)
    )
    nested_max = nested.get("max_skills")
    merged_constraints["max_skills"] = (
        min(int(params.max_skills), int(nested_max))
        if nested_max is not None
        else int(params.max_skills)
    )
    nested_denied = nested.get("denied_tools")
    if isinstance(nested_denied, str):
        return json.dumps({"error": "Invalid constraints.denied_tools: expected a list of tool names, not a string."}, indent=2)
    nested_allowed_raw = nested.get("allowed_tools")
    if isinstance(nested_allowed_raw, str):
        return json.dumps({"error": "Invalid constraints.allowed_tools: expected a list of tool names, not a string."}, indent=2)
    denied = sorted({str(t).strip().lower() for t in list(nested_denied or []) + list(params.denied_tools or []) if str(t).strip()})
    if denied:
        merged_constraints["denied_tools"] = denied
    has_top_allowed = "allowed_tools" in params.model_fields_set and params.allowed_tools is not None
    has_nested_allowed = "allowed_tools" in nested and nested_allowed_raw is not None
    top_allowed = [str(t).strip().lower() for t in (params.allowed_tools or []) if str(t).strip()]
    nested_allowed = [str(t).strip().lower() for t in (nested_allowed_raw or []) if str(t).strip()]
    if has_top_allowed and has_nested_allowed and (top_allowed or nested_allowed):
        merged_constraints["allowed_tools"] = sorted(set(top_allowed) & set(nested_allowed))
        merged_constraints["allowed_tools_restricted"] = True
    elif top_allowed or nested_allowed:
        merged_constraints["allowed_tools"] = sorted(set(top_allowed or nested_allowed))
        merged_constraints["allowed_tools_restricted"] = True

    if mode == "pinned":
        eff_allowed = list(merged_constraints.get("allowed_tools", []))
        payload = {
            "request_id": params.request_id,
            "workspace": params.workspace,
            "harness": params.harness,
            "model": params.model,
            "intent": params.intent,
            "requirements": [r.model_dump() for r in (params.structured_requirements or [])],
            "allowed_tools": eff_allowed,
            "denied_tools": merged_constraints.get("denied_tools", []),
            "offline": merged_constraints["offline"],
            "allow_discover": merged_constraints["allow_discover"],
            "allow_create": merged_constraints["allow_create"],
            "token_budget": merged_constraints["token_budget"],
            "max_skills": merged_constraints["max_skills"],
        }
        data = await asyncio.to_thread(
            service_plan_v3,
            db,
            client,
            cfg,
            payload,
            force_enable=True,
            use_judge=params.use_judge,
            allowed_restricted=bool(merged_constraints.get("allowed_tools_restricted", False)),
        )
    elif mode == "compose":
        data = await asyncio.to_thread(
            service_compose,
            db,
            client,
            cfg,
            intent=params.intent,
            requirements=params.requirements,
            project_signals=params.project_signals,
            max_skills=merged_constraints["max_skills"],
            token_budget=merged_constraints["token_budget"],
            allowed_tools=merged_constraints.get("allowed_tools"),
            denied_tools=merged_constraints.get("denied_tools"),
            allowed_restricted=bool(merged_constraints.get("allowed_tools_restricted", False)),
        )
    else:
        data = await asyncio.to_thread(
            service_resolve,
            db,
            client,
            cfg,
            intent=params.intent,
            project_signals=params.project_signals,
            constraints=merged_constraints,
            use_judge=params.use_judge,
        )
    return json.dumps(data, indent=2)


@mcp.tool(
    name="foundry_get",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
async def foundry_get(params: GetInput) -> str:
    """Read a skill in place (full text, heading outline, named section, or sibling file) without copying it.

    Use when: loading instructions for a skill chosen via foundry_find or foundry_plan (supply decision_id, version, package_sha, and remaining_tokens for strict SHA-256 integrity checks).
    Do not use for: inspecting unindexed external candidates (use foundry_inspect).
    Side effects: logs a read fetch record in SQLite; never edits live skill files. Safe to retry with the same parameters.
    """
    cfg, db, _ = _runtime()
    if params.decision_id is not None:
        payload = {
            "request_id": params.request_id,
            "workspace": params.workspace,
            "harness": params.harness,
            "model": params.model,
            "decision_id": params.decision_id,
            "skill": params.skill,
            "version": params.version,
            "package_sha": params.package_sha,
            "mode": params.mode,
            "section": params.section,
            "file": params.file,
            "remaining_tokens": params.remaining_tokens,
        }
        data = await asyncio.to_thread(service_read_v3, db, cfg, payload, force_enable=True)
    else:
        legacy_mode: Literal["full", "outline", "section"] = "full" if params.mode == "file" else params.mode
        if params.mode == "file":
            return json.dumps({"error": "mode='file' requires decision_id, version, package_sha, request_id, workspace, harness, model, and remaining_tokens."}, indent=2)
        data = await asyncio.to_thread(
            service_get,
            db,
            cfg,
            skill=params.skill,
            mode=legacy_mode,
            section=params.section,
            query_id=params.query_id,
        )
    return json.dumps(data, indent=2)


@mcp.tool(
    name="foundry_report",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
async def foundry_report(params: ReportInput) -> str:
    """Record a skill execution outcome (worked, wrong_match, or used_and_failed) with optional 8-cause attribution.

    Use when: completing or rejecting a skill recommendation so SkillFoundry can audit quality and stage trigger or instruction fixes.
    Do not use for: distilling reusable workflow steps from raw notes (use foundry_extract).
    Side effects: appends outcome telemetry to SQLite; in pinned mode (decision_id + package_sha set), uses 8-cause diagnosis (retrieval, instructions, model, tool, dependency, permission, environment, other) and may stage a contrastive trigger patch on wrong_match without editing live skills. Replaying the same request_id in pinned mode is idempotent and returns the original result_id.
    """
    cfg, db, _ = _runtime()
    if params.decision_id is not None and params.package_sha is not None:
        payload = {
            "request_id": params.request_id,
            "workspace": params.workspace,
            "harness": params.harness,
            "model": params.model,
            "decision_id": params.decision_id,
            "skill": params.skill,
            "version": params.version,
            "package_sha": params.package_sha,
            "outcome": params.outcome,
            "cause": params.cause,
            "evidence_ref": params.evidence_ref,
            "note": params.note[:500],
            "skill_tokens": params.skill_tokens,
            "latency_ms": params.latency_ms,
        }
        data = await asyncio.to_thread(service_report_v3, db, cfg, payload, force_enable=True)
    else:
        data = await asyncio.to_thread(
            service_report,
            db,
            cfg,
            skill=params.skill,
            outcome=params.outcome,
            note=params.note or None,
            failure_type=params.failure_type,
            intent=params.intent,
            harness=params.harness,
        )
    return json.dumps(data, indent=2)


@mcp.tool(
    name="foundry_extract",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    ),
)
async def foundry_extract(params: ExtractInput) -> str:
    """Extract a redacted, deduplicated workflow lesson from execution notes into staging.

    Use when: capturing newly solved steps or gotchas from a session transcript.
    Do not use for: logging pass/fail outcomes (use foundry_report), authoring a full skill from scratch without a transcript (use foundry_create), or running SkillOpt evolution across existing failures (use foundry_evolve).
    Side effects: redacts secrets/paths and writes a staged candidate or merge proposal; never overwrites live Vault files.
    """
    cfg, db, client = _runtime()
    data = await asyncio.to_thread(
        service_extract,
        db,
        client,
        cfg,
        intent=params.intent,
        transcript_or_notes=params.transcript_or_notes,
        harness=params.harness,
        skill_name=params.skill_name,
        use_llm=params.use_llm,
    )
    return json.dumps(data, indent=2)


@mcp.tool(
    name="foundry_discover",
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
    ),
)
async def foundry_discover(params: DiscoverInput) -> str:
    """Search external public skill catalogs for metadata matching a capability query.

    Use when: foundry_find finds no strong match in the local vault.
    Do not use for: installing or scanning external files (use foundry_inspect then foundry_acquire).
    Side effects: read-only metadata search with local SQLite caching; set offline=true to block all outbound network calls.
    """
    cfg, db, client = _runtime()
    data = await asyncio.to_thread(
        service_discover,
        db,
        client,
        cfg,
        query=params.query,
        limit=params.limit,
        sources=params.sources,
        offline=params.offline,
        force_external=params.force_external,
        force_refresh=params.force_refresh,
    )
    return json.dumps(data, indent=2)


@mcp.tool(
    name="foundry_inspect",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
    ),
)
async def foundry_inspect(params: InspectInput) -> str:
    """Inspect an external candidate in quarantine or validate a local/staged skill directory.

    Use when: auditing schema, path safety, payloads, license, and duplicates for a candidate_id from foundry_discover, or running deterministic validation on a local package_dir.
    Do not use for: staging/installing the candidate into the Vault (use foundry_acquire then foundry_promote).
    Side effects: may fetch external candidate files into the isolated quarantine directory when fetch_if_needed=true; never writes to the live Vault.
    """
    cfg, db, client = _runtime()
    if params.candidate_id:
        data = await asyncio.to_thread(
            service_inspect,
            db,
            cfg,
            candidate_id=params.candidate_id,
            local_dir=params.local_dir,
            fetch_if_needed=params.fetch_if_needed,
        )
    elif params.package_dir:
        data = await asyncio.to_thread(
            service_validate,
            db,
            client,
            cfg,
            package_dir=params.package_dir,
            target_type=params.target_type,
            run_behavioral=params.run_behavioral,
        )
    else:
        data = {"error": "Provide either 'candidate_id' (external quarantine inspection) or 'package_dir' (local package validation)."}
    return json.dumps(data, indent=2)


@mcp.tool(
    name="foundry_acquire",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=True,
    ),
)
async def foundry_acquire(params: AcquireInput) -> str:
    """Stage a validated external skill candidate with provenance and SHA-256 pins.

    Use when: an external candidate passed foundry_inspect and should be staged for review and promotion.
    Do not use for: creating a new local skill from scratch (use foundry_create).
    Side effects: fetches/copies candidate into staging with SHA-256 manifests; promote=false by default and requires policy authorization if set to true. Reversible by rejecting via foundry_promote(action='reject').
    """
    cfg, db, client = _runtime()
    data = await asyncio.to_thread(
        service_acquire,
        db,
        client,
        cfg,
        candidate_id=params.candidate_id,
        local_dir=params.local_dir,
        promote=params.promote,
        allow_review_override=params.allow_review_override,
    )
    return json.dumps(data, indent=2)


@mcp.tool(
    name="foundry_create",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    ),
)
async def foundry_create(params: CreateInput) -> str:
    """Create and validate a new skill package when no local or external match exists.

    Use when: authoring a net-new skill from requirements and reference notes.
    Do not use for: distilling a raw session transcript (use foundry_extract) or revising an existing skill based on failures (use foundry_evolve).
    Side effects: writes a validated candidate into staging; failed candidates never activate. Live Vault promotion occurs only when promote=true and all checks pass.
    """
    cfg, db, client = _runtime()
    data = await asyncio.to_thread(
        service_create,
        db,
        client,
        cfg,
        intent=params.intent,
        skill_name=params.skill_name,
        requirements=params.requirements,
        constraints=params.constraints,
        reference_notes=params.reference_notes,
        run_behavioral=params.run_behavioral,
        promote=params.promote,
    )
    return json.dumps(data, indent=2)


@mcp.tool(
    name="foundry_evolve",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    ),
)
async def foundry_evolve(params: EvolveInput) -> str:
    """Run proactive SkillOpt-Sleep evolution across existing skills and stage passing revisions.

    Use when: improving existing skills that have failures or quality drift, gated by Golden Anchors and no-regression checks.
    Do not use for: creating a brand-new skill (use foundry_create) or extracting a one-off session lesson (use foundry_extract).
    Side effects: writes candidate revisions to staging (skipped when dry_run=true). Auto-promotes only low-risk changes when both auto_promote=true and config.auto_promote_low_risk=true.
    """
    cfg, db, client = _runtime()
    data = await asyncio.to_thread(
        service_evolve,
        db,
        client,
        cfg,
        skills=params.skills,
        backend_name=params.backend,
        dry_run=params.dry_run,
        force=params.force,
        auto_promote=params.auto_promote,
    )
    return json.dumps(data, indent=2)


@mcp.tool(
    name="foundry_evaluate",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
async def foundry_evaluate(params: EvaluateInput) -> str:
    """Enqueue an independent challenger-vs-incumbent benchmark evaluation for a staged candidate.

    Use when: running objective regression and quality benchmarks before promoting a staged skill revision.
    Do not use for: promoting or rejecting the proposal (use foundry_promote) or inspecting evaluation status (use foundry_stats with view='status').
    Side effects: writes a queued evaluation job to SQLite; never promotes candidates automatically. Replaying the same request_id returns the existing evaluation_id idempotently.
    """
    cfg, db, _ = _runtime()
    data = await asyncio.to_thread(service_evaluate_v3, db, cfg, params.model_dump(), force_enable=True)
    return json.dumps(data, indent=2)


@mcp.tool(
    name="foundry_promote",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=False,
    ),
)
async def foundry_promote(params: PromoteInput) -> str:
    """Approve and install, or reject, a pending staged skill proposal.

    Use when: explicitly promoting a verified staged skill into the live Vault (action='approve') or recording a rejection receipt (action='reject').
    Do not use for: restoring an older version of an already-live skill (use foundry_rollback) or deleting live garbage skills (use foundry_purge).
    Side effects: requires confirm=true to act (otherwise previews matching proposals only). Approval backs up the existing file, verifies SHA-256 digests, atomically replaces the live Vault skill, commits to git, and reindexes; reversible via foundry_rollback. Rejection writes an immutable audit receipt without touching live files.
    """
    cfg, db, client = _runtime()
    data = await asyncio.to_thread(
        service_promote,
        db,
        client,
        cfg,
        skill_name=params.skill_name,
        run_id=params.run_id,
        action=params.action,
        reason=params.reason,
        reviewer=params.reviewer,
        confirm=params.confirm,
    )
    return json.dumps(data, indent=2)


@mcp.tool(
    name="foundry_rollback",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
async def foundry_rollback(params: RollbackInput) -> str:
    """Restore an approved prior version of a live Vault skill transactionally and reindex.

    Use when: reverting a promoted skill revision that regressed or behaved unexpectedly.
    Do not use for: rejecting an unpromoted staged proposal (use foundry_promote with action='reject').
    Side effects: overwrites the live Vault skill file with the prior version and reindexes. Requires confirm=true; repeating with the same target_version is idempotent.
    """
    cfg, db, client = _runtime()
    data = await asyncio.to_thread(
        service_rollback,
        db,
        client,
        cfg,
        skill_name=params.skill,
        target_version=params.target_version,
        confirm=params.confirm,
    )
    return json.dumps(data, indent=2)


@mcp.tool(
    name="foundry_purge",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
async def foundry_purge(params: PurgeInput) -> str:
    """Delete low-quality garbage skill folders permanently after protected-skill checks and git checkpointing.

    Use when: removing skills flagged as GARBAGE by foundry_audit(view='quality').
    Do not use for: reverting a skill version (use foundry_rollback) or rejecting a staged proposal (use foundry_promote).
    Side effects: defaults to dry_run=true; permanent deletion requires BOTH dry_run=false AND confirm=true. Protected core skills and skills with worked outcomes are skipped unless force_protected=true. Creates a git checkpoint before deletion, though deleted files are removed from the working Vault.
    """
    cfg, db, client = _runtime()
    data = await asyncio.to_thread(
        service_purge,
        db,
        client,
        cfg,
        skill_names=params.skill_names,
        dry_run=params.dry_run,
        force_protected=params.force_protected,
        confirm=params.confirm,
    )
    return json.dumps(data, indent=2)


@mcp.tool(
    name="foundry_audit",
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
async def foundry_audit(params: AuditInput) -> str:
    """Audit the skill vault for duplicates, overlaps, lint issues, or KEEP/EVOLVE/GARBAGE quality scores.

    Use when: reviewing vault hygiene via the 5-queue digest (view='audit') or identifying purge/evolution candidates (view='quality').
    Do not use for: checking individual decision receipts or time-series token metrics (use foundry_stats).
    Side effects: read-only analysis; never modifies skills or SQLite state. Safe and idempotent to rerun.
    """
    cfg, db, _ = _runtime()
    if params.view == "quality":
        return await asyncio.to_thread(service_quality, db, cfg, fmt=params.format)
    return await asyncio.to_thread(
        service_audit,
        db,
        cfg,
        include_clusters=params.include_clusters,
        fmt=params.format,
    )


@mcp.tool(
    name="foundry_stats",
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
async def foundry_stats(params: StatsInput) -> str:
    """Query vault health stats, workspace time-series metrics, or decision/evaluation/operation receipts.

    Use when: checking overall counts and recent staged runs (view='summary'), analyzing latency/token efficiency over time (view='metrics'), or inspecting a specific decision, evaluation, or operation receipt (view='status').
    Do not use for: duplicate clusters or skill quality grading (use foundry_audit).
    Side effects: read-only SQLite query; never mutates state. Idempotent.
    """
    cfg, db, _ = _runtime()
    if params.view == "metrics":
        payload = {
            "request_id": params.request_id,
            "workspace": params.workspace,
            "harness": params.harness,
            "model": params.model,
            "from_ms": params.from_ms,
            "to_ms": params.to_ms,
            "group": params.group,
            "cursor": params.cursor,
            "limit": params.limit,
        }
        data = await asyncio.to_thread(service_metrics_v3, db, cfg, payload, force_enable=True)
    elif params.view == "status":
        payload = {
            "request_id": params.request_id,
            "workspace": params.workspace,
            "harness": params.harness,
            "model": params.model,
            "kind": params.kind,
            "ref": params.ref,
        }
        data = await asyncio.to_thread(service_status_v3, db, cfg, payload, force_enable=True)
    else:
        data = await asyncio.to_thread(service_stats, db, cfg)
    return json.dumps(data, indent=2)


@mcp.tool(
    name="foundry_reindex",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
async def foundry_reindex(params: ReindexInput) -> str:
    """Rescan skill roots incrementally and re-embed changed SKILL.md files into the local index.

    Use when: skill files were added, edited, or deleted outside SkillFoundry, or after a manual vault update.
    Do not use for: promoting staged proposals (use foundry_promote) or deleting files (use foundry_purge).
    Side effects: updates the local SQLite FTS/embedding index and prunes missing entries; never modifies SKILL.md files on disk. Idempotent.
    """
    cfg, db, client = _runtime()
    data = await asyncio.to_thread(service_reindex, db, client, cfg, force=params.force)
    return json.dumps(data, indent=2)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
