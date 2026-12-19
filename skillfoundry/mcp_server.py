"""FastMCP stdio server for SkillFoundry (read-only skills + append-only telemetry)."""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastmcp import FastMCP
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
from skillfoundry.promoter import auto_promote_staged_run, rollback_skill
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

INSTRUCTIONS = """SkillFoundry mediates between agents and your full skill vault (keeping skills out of context).
- Before any non-trivial task, call foundry_find(intent, project_signals) in plain words.
- Weigh the ranked candidates and judge reasoning (fit, why, why_not). Follow the suggest line; "No skill fits, carry on" means proceed without a skill.
- Call foundry_get(skill, mode='full'|'outline'|'section') to read a skill in place. NEVER copy skill files into active agent folders.
- After acting on or rejecting a recommendation, ALWAYS call foundry_report(skill, outcome, note, failure_type):
    * worked          -> skill was relevant and helped complete the task
    * wrong_match     -> skill surfaced for the wrong task (trigger/description bug)
    * used_and_failed -> right topic, followed it, instructions fell short (SkillOpt evolution target)
- Hard rule: agents read skills and append outcomes only — never edit live skills or rankings directly."""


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


# ── FastMCP tool definitions ──────────────────────────────────────────────────

mcp = FastMCP("skillfoundry", instructions=INSTRUCTIONS)


def _runtime() -> tuple[FoundryConfig, FoundryDB, OllamaClient]:
    cfg = FoundryConfig.load()
    db = FoundryDB(cfg.db_file)
    client = OllamaClient(cfg)
    return cfg, db, client


class FindInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    intent: str = Field(..., min_length=2, max_length=1000, description="Plain-language description of what you are trying to do.")
    k: int = Field(default=5, ge=1, le=12, description="Number of skills to shortlist.")
    project_signals: Optional[List[str]] = Field(
        default=None,
        description="Optional stack keywords detected in workspace (e.g. ['python', 'nextjs', 'windows']).",
    )
    skip_judge: bool = Field(default=False, description="Skip the gemma4:e2b reasoning judge for an instant fast-path result.")


class GetInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    skill: str = Field(..., min_length=1, max_length=200, description="Exact skill name returned by foundry_find.")
    mode: Literal["full", "outline", "section"] = Field(default="full", description="Load full SKILL.md, heading outline, or one section.")
    section: Optional[str] = Field(default=None, max_length=200, description="Heading name to extract when mode='section'.")
    query_id: Optional[int] = Field(default=None, description="Optional query_id from foundry_find.")


class BrainstormInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    intent: str = Field(..., min_length=2, max_length=1000, description="Open-ended topic or exploration goal.")
    k: int = Field(default=6, ge=2, le=12)


class ReportInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    skill: str = Field(..., min_length=1, max_length=200, description="Exact skill name.")
    outcome: Literal["worked", "wrong_match", "used_and_failed"] = Field(
        ...,
        description="worked=helped, wrong_match=wrong skill surfaced, used_and_failed=right skill but instructions fell short.",
    )
    note: Optional[str] = Field(default=None, max_length=1000, description="Concise one-line diagnostic note.")
    failure_type: Optional[Literal["stale_api", "missing_step", "too_rigid", "ambiguous", "other"]] = Field(
        default=None,
        description="Optional structured failure category for used_and_failed or wrong_match.",
    )
    intent: Optional[str] = Field(default=None, max_length=500, description="Task intent (auto-recovered if omitted).")
    harness: str = Field(default="", max_length=64, description="Optional calling harness identifier (e.g. 'claude-code', 'codex', 'kerr').")


@mcp.tool(name="foundry_find")
async def foundry_find(params: FindInput) -> str:
    """Find and reason over the best skills in the vault for a stated intent."""
    cfg, db, client = _runtime()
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


@mcp.tool(name="foundry_get")
async def foundry_get(params: GetInput) -> str:
    """Read a skill in place (full, outline, or specific section) without copying it."""
    cfg, db, _ = _runtime()
    data = await asyncio.to_thread(
        service_get,
        db,
        cfg,
        skill=params.skill,
        mode=params.mode,
        section=params.section,
        query_id=params.query_id,
    )
    return json.dumps(data, indent=2)


@mcp.tool(name="foundry_brainstorm")
async def foundry_brainstorm(params: BrainstormInput) -> str:
    """Wide diverse sweep across the skill vault plus 2 random wildcards for ideation."""
    cfg, db, client = _runtime()
    data = await asyncio.to_thread(brainstorm_skills, db, client, cfg, params.intent, k=params.k)
    return json.dumps(data, indent=2)


@mcp.tool(name="foundry_report")
async def foundry_report(params: ReportInput) -> str:
    """Append a 3-way outcome report (worked | wrong_match | used_and_failed) to drive auditing and SkillOpt evolution."""
    cfg, db, _ = _runtime()
    data = await asyncio.to_thread(
        service_report,
        db,
        cfg,
        skill=params.skill,
        outcome=params.outcome,
        note=params.note,
        failure_type=params.failure_type,
        intent=params.intent,
        harness=params.harness,
    )
    return json.dumps(data, indent=2)


class ExtractInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    intent: str = Field(..., min_length=4, max_length=500, description="Goal or recurring task solved.")
    transcript_or_notes: str = Field(..., min_length=10, max_length=8000, description="Execution notes or steps; secrets/paths are automatically redacted.")
    harness: str = Field(default="", max_length=64, description="Source harness name.")
    skill_name: Optional[str] = Field(default=None, max_length=120)
    use_llm: bool = Field(default=False, description="Optionally distill steps with local gemma4:e2b (keep_alive=0).")


@mcp.tool(name="foundry_extract")
async def foundry_extract(params: ExtractInput) -> str:
    """Extract a redacted, deduplicated workflow lesson and merge with existing skills or stage as a validated candidate."""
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


@mcp.tool(name="foundry_audit")
async def foundry_audit(include_clusters: bool = True, format: Literal["markdown", "json"] = "markdown") -> str:
    """Generate the 5-queue SkillFoundry audit digest (duplicates, overlaps, lint, trigger-tuning, forge, gaps)."""
    cfg, db, _ = _runtime()
    return await asyncio.to_thread(service_audit, db, cfg, include_clusters=include_clusters, fmt=format)


@mcp.tool(name="foundry_quality")
async def foundry_quality(format: Literal["markdown", "json"] = "markdown") -> str:
    """Score all Vault skills into KEEP, proactive EVOLVE, or GARBAGE purge candidates."""
    cfg, db, _ = _runtime()
    return await asyncio.to_thread(service_quality, db, cfg, fmt=format)


@mcp.tool(name="foundry_stats")
async def foundry_stats() -> str:
    """Return compact SkillFoundry health, usage, and staged-proposal stats."""
    cfg, db, _ = _runtime()
    data = await asyncio.to_thread(service_stats, db, cfg)
    return json.dumps(data, indent=2)


class DiscoverInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    query: str = Field(..., min_length=2, max_length=500, description="Generic capability query (no secrets or local paths).")
    limit: int = Field(default=10, ge=1, le=20, description="Maximum normalized external candidates to return.")
    sources: Optional[List[str]] = Field(default=None, description="Optional subset of configured source IDs to query.")
    offline: bool = Field(default=False, description="Read from local discovery cache only; never access network.")
    force_external: bool = Field(default=False, description="Search external sources even if local vault already has a strong match.")
    force_refresh: bool = Field(default=False, description="Bypass SQLite discovery cache TTL.")


@mcp.tool(name="foundry_discover")
async def foundry_discover(params: DiscoverInput) -> str:
    """Search free public skill sources (read-only metadata) when local recall lacks a strong match."""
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


class InspectInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    candidate_id: str = Field(..., min_length=2, max_length=128, description="Candidate ID from foundry_discover (or fixture ID).")
    local_dir: Optional[str] = Field(default=None, description="Optional local fixture directory to inspect in quarantine.")
    fetch_if_needed: bool = Field(default=True, description="Fetch candidate files into quarantine if not yet present.")


class AcquireInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    candidate_id: str = Field(..., min_length=2, max_length=128, description="Candidate ID to quarantine, inspect, and stage.")
    local_dir: Optional[str] = Field(default=None, description="Optional local fixture directory to acquire.")
    promote: bool = Field(default=False, description="Promote into Vault after staging (requires explicit policy authorization; default stages only).")
    allow_review_override: bool = Field(default=False, description="Explicit human review approval for HOLD_REVIEW candidates.")


class ValidateInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    package_dir: str = Field(..., min_length=1, max_length=500, description="Path to staged or local skill directory to validate.")
    target_type: Literal["package", "created", "revised"] = Field(default="package")
    run_behavioral: bool = Field(default=False, description="Also run local LLM baseline-vs-candidate comparison.")


class CreateInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    intent: str = Field(..., min_length=4, max_length=1000, description="Capability gap / goal for the new skill.")
    skill_name: Optional[str] = Field(default=None, max_length=120, description="Optional kebab-case skill name.")
    requirements: Optional[List[str]] = Field(default=None, description="Explicit workflow requirements.")
    constraints: Optional[List[str]] = Field(default=None, description="Explicit guardrails and constraints.")
    reference_notes: str = Field(default="", max_length=3000, description="Trusted reference notes/examples.")
    run_behavioral: bool = Field(default=False, description="Run local LLM baseline comparison in addition to deterministic validation.")
    promote: bool = Field(default=False, description="Promote to Vault after validation passes (default stages only).")


class ComposeInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    intent: str = Field(..., min_length=2, max_length=1000)
    requirements: Optional[List[str]] = Field(default=None, description="Explicit task requirements to cover.")
    project_signals: Optional[List[str]] = Field(default=None)
    max_skills: int = Field(default=3, ge=1, le=5)
    token_budget: int = Field(default=8000, ge=500, le=30000)


class ResolveInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    intent: str = Field(..., min_length=2, max_length=1000, description="Task goal to resolve end-to-end.")
    project_signals: Optional[List[str]] = Field(default=None, description="Optional workspace stack keywords.")
    constraints: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional policy/budget constraints (offline, requirements, token_budget, allow_discover, allow_create, promote).",
    )
    use_judge: bool = Field(default=True, description="Allow confidence-gated local gemma4:e2b reasoning judge.")


@mcp.tool(name="foundry_inspect")
async def foundry_inspect(params: InspectInput) -> str:
    """Quarantine and inspect an external skill candidate (schema, path safety, payloads, license, duplicates)."""
    cfg, db, _ = _runtime()
    data = await asyncio.to_thread(
        service_inspect,
        db,
        cfg,
        candidate_id=params.candidate_id,
        local_dir=params.local_dir,
        fetch_if_needed=params.fetch_if_needed,
    )
    return json.dumps(data, indent=2)


@mcp.tool(name="foundry_acquire")
async def foundry_acquire(params: AcquireInput) -> str:
    """Stage a validated external skill package with provenance and SHA-256 pins; never bypasses inspection/promotion."""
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


@mcp.tool(name="foundry_validate")
async def foundry_validate(params: ValidateInput) -> str:
    """Run deterministic schema, security, portability, redundancy, and baseline comparison checks on a skill package."""
    cfg, db, client = _runtime()
    data = await asyncio.to_thread(
        service_validate,
        db,
        client,
        cfg,
        package_dir=params.package_dir,
        target_type=params.target_type,
        run_behavioral=params.run_behavioral,
    )
    return json.dumps(data, indent=2)


@mcp.tool(name="foundry_create")
async def foundry_create(params: CreateInput) -> str:
    """Author and validate a new skill when discovery yields no match; failed candidates never activate."""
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


class EvolveInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    skills: Optional[List[str]] = Field(default=None, description="Optional target skill names to evolve.")
    backend: Literal["ollama", "mock"] = Field(default="ollama")
    dry_run: bool = Field(default=False)
    force: bool = Field(default=False)
    auto_promote: bool = Field(default=False, description="Only takes effect if config.auto_promote_low_risk=true.")


class RollbackInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    skill: str = Field(..., min_length=1, max_length=200)
    target_version: Optional[int] = Field(default=None, ge=1)
    confirm: bool = Field(default=False, description="Explicit authorization required to roll back live Vault file.")


@mcp.tool(name="foundry_evolve")
async def foundry_evolve(params: EvolveInput) -> str:
    """Run proactive SkillOpt-Sleep evolution (with Golden Anchors + no-regression gate) and stage passing revisions."""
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


@mcp.tool(name="foundry_rollback")
async def foundry_rollback(params: RollbackInput) -> str:
    """Restore an approved prior version of a Vault skill transactionally and reindex (requires confirm=true)."""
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


@mcp.tool(name="foundry_compose")
async def foundry_compose(params: ComposeInput) -> str:
    """Propose an ordered, conflict-free, budget-bounded set of skills covering multi-part requirements."""
    cfg, db, client = _runtime()
    data = await asyncio.to_thread(
        service_compose,
        db,
        client,
        cfg,
        intent=params.intent,
        requirements=params.requirements,
        project_signals=params.project_signals,
        max_skills=params.max_skills,
        token_budget=params.token_budget,
    )
    return json.dumps(data, indent=2)


@mcp.tool(name="foundry_resolve")
async def foundry_resolve(params: ResolveInput) -> str:
    """Unified resolution pipeline: Analyze -> Recall -> Compose -> Discover -> Acquire -> Create."""
    cfg, db, client = _runtime()
    data = await asyncio.to_thread(
        service_resolve,
        db,
        client,
        cfg,
        intent=params.intent,
        project_signals=params.project_signals,
        constraints=params.constraints,
        use_judge=params.use_judge,
    )
    return json.dumps(data, indent=2)


@mcp.tool(name="foundry_reindex")
async def foundry_reindex(force: bool = False) -> str:
    """Incrementally rescan skill roots and re-embed changed SKILL.md files."""
    cfg, db, client = _runtime()
    data = await asyncio.to_thread(service_reindex, db, client, cfg, force=force)
    return json.dumps(data, indent=2)


# ── Additive SkillFoundry 3.0 MCP tools (opt-in via config.v3) ───────────────


class PlanRequirementV3(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    text: str = Field(..., min_length=1, max_length=1000)
    required: bool
    needs: List[str] = Field(..., max_length=64)
    artifacts: List[str] = Field(..., max_length=64)


class PlanInputV3(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    workspace: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    harness: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    model: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    intent: str = Field(..., min_length=1, max_length=1000)
    requirements: List[PlanRequirementV3] = Field(..., max_length=16)
    allowed_tools: List[str] = Field(..., max_length=64)
    denied_tools: List[str] = Field(..., max_length=64)
    offline: bool
    allow_discover: bool
    allow_create: bool
    token_budget: int = Field(..., ge=1, le=30000)
    max_skills: int = Field(..., ge=1, le=5)


class ReadInputV3(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    workspace: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    harness: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    model: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    decision_id: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    skill: str = Field(..., min_length=1, max_length=200)
    version: int = Field(..., ge=1)
    package_sha: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    mode: Literal["full", "outline", "section", "file"]
    section: Optional[str] = Field(...)
    file: Optional[str] = Field(default=None, max_length=256)
    remaining_tokens: int = Field(..., ge=1, le=30000)


class ReportInputV3(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    workspace: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    harness: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    model: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    decision_id: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    skill: str = Field(..., min_length=1, max_length=200)
    version: int = Field(..., ge=1)
    package_sha: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    outcome: Literal["worked", "wrong_match", "used_and_failed"]
    cause: Optional[
        Literal["retrieval", "instructions", "model", "tool", "dependency", "permission", "environment", "other"]
    ] = Field(...)
    evidence_ref: Optional[str] = Field(...)
    note: str = Field(..., max_length=500)
    skill_tokens: int = Field(..., ge=0)
    latency_ms: int = Field(..., ge=0)


class EvaluateInputV3(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    workspace: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    harness: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    model: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    run_id: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    skill: str = Field(..., min_length=1, max_length=200)
    candidate_sha: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    baseline_sha: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    suite_sha: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    profile: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")


class MetricsInputV3(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    workspace: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    harness: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    model: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    from_ms: int = Field(..., ge=0)
    to_ms: int = Field(..., ge=0)
    group: Literal["skill", "profile", "cause", "day"]
    cursor: Optional[str] = Field(...)
    limit: int = Field(..., ge=1, le=100)


class StatusInputV3(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    workspace: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    harness: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    model: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    kind: Literal["decision", "evaluation", "operation"]
    ref: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")


@mcp.tool(name="foundry_plan_v3")
async def foundry_plan_v3(params: PlanInputV3) -> str:
    """SkillFoundry 3.0 unified task decomposition, graph dependency resolution, expected-success ranking, and composition."""
    cfg, db, client = _runtime()
    data = await asyncio.to_thread(service_plan_v3, db, client, cfg, params.model_dump())
    return json.dumps(data, indent=2)


@mcp.tool(name="foundry_read_v3")
async def foundry_read_v3(params: ReadInputV3) -> str:
    """SkillFoundry 3.0 decision-pinned progressive skill reader enforcing mandatory section and digest integrity."""
    cfg, db, _ = _runtime()
    data = await asyncio.to_thread(service_read_v3, db, cfg, params.model_dump())
    return json.dumps(data, indent=2)


@mcp.tool(name="foundry_report_v3")
async def foundry_report_v3(params: ReportInputV3) -> str:
    """SkillFoundry 3.0 decision-attributed, idempotent outcome and 7-cause failure reporter."""
    cfg, db, _ = _runtime()
    data = await asyncio.to_thread(service_report_v3, db, cfg, params.model_dump())
    return json.dumps(data, indent=2)


@mcp.tool(name="foundry_evaluate_v3")
async def foundry_evaluate_v3(params: EvaluateInputV3) -> str:
    """SkillFoundry 3.0 independent challenger-vs-incumbent benchmark evaluation enqueue tool (never auto-promotes)."""
    cfg, db, _ = _runtime()
    data = await asyncio.to_thread(service_evaluate_v3, db, cfg, params.model_dump())
    return json.dumps(data, indent=2)


@mcp.tool(name="foundry_metrics_v3")
async def foundry_metrics_v3(params: MetricsInputV3) -> str:
    """SkillFoundry 3.0 workspace-scoped operating evidence and latency/token efficiency query tool."""
    cfg, db, _ = _runtime()
    data = await asyncio.to_thread(service_metrics_v3, db, cfg, params.model_dump())
    return json.dumps(data, indent=2)


@mcp.tool(name="foundry_status_v3")
async def foundry_status_v3(params: StatusInputV3) -> str:
    """SkillFoundry 3.0 status & receipt inspection for decisions, evaluations, and journaled operations."""
    cfg, db, _ = _runtime()
    data = await asyncio.to_thread(service_status_v3, db, cfg, params.model_dump())
    return json.dumps(data, indent=2)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
