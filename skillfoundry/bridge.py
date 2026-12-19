"""Tier 2 SkillOpt-Sleep Bridge: Proactive Evolution (succeeding OR failing skills) via Microsoft SkillOpt-Sleep."""
from __future__ import annotations

import hashlib
import inspect
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from skillopt_sleep.backend import Backend as SleepBackend
from skillopt_sleep.backend import MockBackend
from skillopt_sleep.config import DEFAULTS as SLEEP_DEFAULTS
from skillopt_sleep.config import SleepConfig
from skillopt_sleep.cycle import run_sleep_cycle as skillopt_run_sleep_cycle
from skillopt_sleep.tasks_file import make_tasks_payload, write_tasks_file
from skillopt_sleep.types import EditRecord, ReplayResult, TaskRecord

from skillfoundry.auditor import run_audit
from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.judge import _extract_json_object
from skillfoundry.ollama_client import OllamaClient
from skillfoundry.sandbox import pack_skill_for_context
from skillfoundry.scorer import score_all_skills
from skillfoundry.semver_docs import (
    compute_semver_transition,
    generate_skill_card_md,
    render_changelog_entry,
)

_TASK_RECORD_FIELDS = set(getattr(TaskRecord, "__dataclass_fields__", {}).keys())
_EDIT_RECORD_FIELDS = set(getattr(EditRecord, "__dataclass_fields__", {}).keys())
_CYCLE_ACCEPTS_BACKEND = "backend" in inspect.signature(skillopt_run_sleep_cycle).parameters


def _make_task_record(**kwargs: Any) -> TaskRecord:
    """Construct a TaskRecord across both PyPI skillopt==0.2.0 and git HEAD."""
    skill_hint = str(kwargs.get("skill_hint") or "")
    filtered = {k: v for k, v in kwargs.items() if k in _TASK_RECORD_FIELDS}
    rec = TaskRecord(**filtered)
    if "skill_hint" not in _TASK_RECORD_FIELDS:
        setattr(rec, "skill_hint", skill_hint)
    return rec


def _make_edit_record(**kwargs: Any) -> EditRecord:
    """Construct an EditRecord across both PyPI skillopt==0.2.0 and git HEAD."""
    filtered = {k: v for k, v in kwargs.items() if k in _EDIT_RECORD_FIELDS}
    rec = EditRecord(**filtered)
    for k, v in kwargs.items():
        if k not in _EDIT_RECORD_FIELDS:
            setattr(rec, k, v)
    return rec


def _replay_soft_score(res: ReplayResult) -> float:
    """Read soft score across ReplayResult variants (.soft_score vs .soft)."""
    return float(getattr(res, "soft_score", getattr(res, "soft", 0.0)))


class OllamaSleepBackend(SleepBackend):
    """Zero-cost local Ollama backend for Microsoft SkillOpt-Sleep (keep_alive='0').

    Evolves skills from BOTH failures (error-driven) AND successes (sharpening,
    distilling bloat, tightening edge cases — SkillOpt's analyst_success path).
    """

    name = "ollama"

    def __init__(self, cfg: FoundryConfig, client: Optional[OllamaClient] = None) -> None:
        self.cfg = cfg
        self.client = client or OllamaClient(cfg)
        self._tokens = 0

    def _call(self, system: str, user: str, *, json_mode: bool = False) -> str:
        out = self.client.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            model=self.cfg.sleep_model,
            keep_alive="0",
            timeout_s=120.0,
            json_mode=json_mode,
            temperature=0.2,
        )
        self._tokens += max(1, (len(system) + len(user) + len(out)) // 4)
        return out

    def attempt(self, task: TaskRecord, skill: str, memory: str, sample_id: int = 0) -> str:
        packed_skill = pack_skill_for_context(
            skill,
            max_chars=8000,
            query_text=f"{task.intent} {task.context_excerpt or ''}",
        )
        system = (
            "You are an AI coding agent executing a user task strictly according to the provided SKILL instructions.\n\n"
            f"=== SKILL ===\n{packed_skill}\n"
        )
        if memory:
            system += f"\n=== MEMORY ===\n{memory[:2000]}\n"
        user = f"Task: {task.intent}\n"
        if task.context_excerpt:
            user += f"Context: {task.context_excerpt}\n"
        return self._call(system, user, json_mode=False)

    def judge(self, task: TaskRecord, response: str) -> Tuple[float, float, str]:
        system = (
            "Score how accurately, concretely, and completely the response satisfies the task and rubric.\n"
            'Return ONLY JSON: {"hard": <0.0-1.0>, "soft": <0.0-1.0>, "rationale": "<one sentence>"}'
        )
        user = (
            f"Task: {task.intent}\n"
            f"Rubric/Expected: {task.reference or task.context_excerpt or 'Follow best practices accurately.'}\n"
            f"Response:\n{response[:4000]}"
        )
        try:
            raw = self._call(system, user, json_mode=True)
            obj = _extract_json_object(raw)
            hard = max(0.0, min(1.0, float(obj.get("hard", 0.5))))
            soft = max(0.0, min(1.0, float(obj.get("soft", hard))))
            rationale = str(obj.get("rationale") or "")[:240]
            return hard, soft, rationale
        except Exception as exc:
            return 0.0, 0.0, f"Judge parse error: {exc}"

    def reflect(
        self,
        failures: List[Tuple[TaskRecord, ReplayResult]],
        successes: List[Tuple[TaskRecord, ReplayResult]],
        skill: str,
        memory: str,
        *,
        edit_budget: int,
        evolve_skill: bool,
        evolve_memory: bool,
    ) -> List[EditRecord]:
        if not evolve_skill or (not failures and not successes):
            return []

        fail_lines = []
        source_ids: List[str] = []
        for t, r in failures[:6]:
            source_ids.append(t.id)
            fail_lines.append(
                f"- [{t.id}] Intent: {t.intent} | Rubric: {t.reference} | Score: {_replay_soft_score(r):.2f} | Rationale: {r.judge_rationale}"
            )
        succ_lines = []
        for t, r in successes[:6]:
            source_ids.append(t.id)
            succ_lines.append(
                f"- [{t.id}] Intent: {t.intent} | Score: {_replay_soft_score(r):.2f} | Rationale: {r.judge_rationale}"
            )

        mode_guidance = (
            "Fix the failures AND tighten vague/bloated sections without regressing passing anchors."
            if failures
            else (
                "All tasks passed — perform proactive SUCCESS-DRIVEN refinement: tighten vague rules, "
                "codify implicit winning heuristics from the passing trajectories, add missing edge-case guardrails, "
                "and trim redundant fluff while preserving every passing behavior."
            )
        )
        system = (
            f"You are a SkillOpt text-space optimizer. {mode_guidance}\n"
            f"Propose at most {edit_budget} concise, high-signal bounded edits to the SKILL document.\n"
            'Return ONLY JSON: {"edits": [{"op": "add"|"replace"|"delete", "content": "<text>", '
            '"anchor": "<exact existing snippet if replace/delete else empty>", "rationale": "<why>"}]}'
        )
        reflect_query = " ".join(t.intent for t, _ in (failures[:6] + successes[:6]))
        packed_skill = pack_skill_for_context(skill, max_chars=8000, query_text=reflect_query)
        user = (
            f"=== CURRENT SKILL ===\n{packed_skill}\n\n"
            f"=== FAILURES ===\n" + ("\n".join(fail_lines) or "(none — proactive refinement mode)") + "\n\n"
            f"=== PASSING TRAJECTORIES (PRESERVE & DISTILL) ===\n" + ("\n".join(succ_lines) or "(none)")
        )
        try:
            raw = self._call(system, user, json_mode=True)
            obj = _extract_json_object(raw)
        except Exception:
            return []

        edits: List[EditRecord] = []
        for item in (obj.get("edits") or [])[:edit_budget]:
            if not isinstance(item, dict):
                continue
            op = str(item.get("op") or "add").strip().lower()
            if op not in ("add", "replace", "delete"):
                op = "add"
            content = str(item.get("content") or "").strip()
            anchor = str(item.get("anchor") or "").strip()
            if op in ("add", "replace") and not content:
                continue
            edits.append(
                _make_edit_record(
                    target="skill",
                    op=op,
                    content=content,
                    anchor=anchor,
                    rationale=str(item.get("rationale") or "")[:240],
                    source_task_ids=list(source_ids),
                )
            )
        return edits

    def tokens_used(self) -> int:
        return self._tokens


@dataclass
class SleepBridgeResult:
    run_id: str
    tasks_file: str
    target_skills: List[str]
    tasks_exported: int
    synthetic_tasks_generated: int
    backend_used: str
    evolve_policy: str
    dry_run: bool
    staging_dir: Optional[str] = None
    staged_skills: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _generate_synthetic_stress_tasks(
    skill_row: Dict[str, Any],
    cfg: FoundryConfig,
    *,
    count: int,
    backend_name: str,
    ollama_client: Optional[OllamaClient] = None,
) -> List[TaskRecord]:
    """Generate realistic stress-test TaskRecords so succeeding/untested skills can proactively evolve."""
    sname = skill_row["name"]
    desc = skill_row.get("description") or sname
    skill_path = Path(skill_row["canonical_path"])
    excerpt = ""
    if skill_path.exists():
        raw_skill_text = skill_path.read_text(encoding="utf-8", errors="replace")
        excerpt = pack_skill_for_context(raw_skill_text, max_chars=3500, query_text=f"{sname} {desc}")

    generated: List[Dict[str, str]] = []
    if backend_name != "mock":
        client = ollama_client or OllamaClient(cfg)
        prompt = (
            f"Create {count} realistic, challenging user tasks that stress-test the skill `{sname}` "
            "(include tricky edge cases, common pitfalls, and verification checks).\n"
            'Return ONLY JSON: {"tasks": [{"intent": "<realistic prompt>", "rubric": "<exact checkable criteria>"}]}\n\n'
            f"Skill description: {desc}\n"
            f"Skill excerpt:\n{pack_skill_for_context(excerpt, max_chars=2500, query_text=desc)}"
        )
        try:
            raw = client.chat(
                [
                    {"role": "system", "content": "Generate concise benchmark stress-test tasks. Output strict JSON only."},
                    {"role": "user", "content": prompt},
                ],
                model=cfg.judge_model,
                keep_alive="0",
                timeout_s=cfg.judge_timeout_s,
                json_mode=True,
            )
            obj = _extract_json_object(raw)
            for item in (obj.get("tasks") or [])[:count]:
                if isinstance(item, dict) and item.get("intent"):
                    generated.append(
                        {
                            "intent": str(item["intent"]).strip()[:400],
                            "rubric": str(item.get("rubric") or "").strip()[:300],
                        }
                    )
        except Exception:
            generated = []

    # Deterministic fallback (used in mock mode or if local LLM unavailable)
    if not generated:
        templates = [
            (f"Apply {sname} to a complex production scenario: {desc[:120]}", f"Must follow {sname} steps concretely and verify output."),
            (f"Handle a tricky edge case while using {sname} ({desc[:100]})", "Must surface assumptions, handle failure modes, and avoid shortcuts."),
            (f"Audit and fix a subtle mistake using {sname}", "Must diagnose root cause before editing and verify with concrete checks."),
            (f"Execute an end-to-end workflow using {sname} under tight constraints", "Must produce minimal, complete, verified result without fluff."),
        ]
        for intent_txt, rubric_txt in templates[:count]:
            generated.append({"intent": intent_txt, "rubric": rubric_txt})

    records: List[TaskRecord] = []
    for idx, item in enumerate(generated):
        records.append(
            _make_task_record(
                id=f"{sname}-synth-{idx + 1}",
                project=str(cfg.home_path),
                intent=item["intent"],
                context_excerpt=f"Proactive stress-test for {sname}",
                outcome="unknown",
                reference_kind="rubric" if item["rubric"] else "none",
                reference=item["rubric"],
                tags=[sname, "proactive_stress"],
                split="train",
                origin="dream",
                skill_hint=sname,
            )
        )
    return records


def _select_evolution_targets(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    explicit_skills: Optional[List[str]],
    policy: str,
) -> List[str]:
    limit = cfg.sleep_max_skills_per_night
    if explicit_skills:
        return list(explicit_skills)[:limit]

    audit = run_audit(db, cfg, include_clusters=False)
    # 1. Always prioritize genuine failures first
    ordered: List[str] = [item["skill"] for item in audit.forge_queue]

    if policy == "failures_only":
        return ordered[:limit]

    # 2. In "all_evolvable" mode: also pick succeeding skills (Pareto winners) & EVOLVE-tier skills,
    #    explicitly skipping GARBAGE skills (those belong to `skillfoundry cull`, not evolution!).
    quality = score_all_skills(
        db,
        cfg,
        near_dupe_cosine=cfg.garbage_near_dupe_cosine,
        garbage_threshold=cfg.garbage_score_threshold,
    )
    garbage_names = {i.skill for i in quality.by_tier("garbage")}

    # Next: active succeeding skills (worked >= 1) — evolve winners to get even sharper!
    outcomes = db.get_current_version_outcomes()
    worked_sorted = sorted(
        (
            (c.get("worked", 0), name)
            for name, c in outcomes.items()
            if c.get("worked", 0) >= 1 and name not in garbage_names and name not in ordered
        ),
        reverse=True,
    )
    for _, name in worked_sorted:
        ordered.append(name)

    # Next: EVOLVE-tier skills (score 40-74) — highest structural improvement headroom
    for item in quality.by_tier("evolve"):
        if item.skill not in ordered and item.skill not in garbage_names:
            ordered.append(item.skill)

    # Finally: KEEP-tier skills (can still be tightened if everything else is done)
    for item in quality.by_tier("keep"):
        if item.skill not in ordered and item.skill not in garbage_names:
            ordered.append(item.skill)

    return ordered[:limit]


def export_tasks_for_sleep(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    skills: Optional[List[str]] = None,
    force: bool = False,
    policy: Optional[str] = None,
    backend_name: Optional[str] = None,
    ollama_client: Optional[OllamaClient] = None,
) -> Tuple[List[TaskRecord], List[str], Path, int]:
    """Convert telemetry + Golden Anchors (+ proactive synthetic stress-tests) into skillopt_sleep.tasks.v1 JSON."""
    eff_policy = policy or cfg.evolve_policy
    eff_backend = backend_name or cfg.sleep_backend
    target_skills = _select_evolution_targets(db, cfg, explicit_skills=skills, policy=eff_policy)

    tasks: List[TaskRecord] = []
    selected_skills: List[str] = []
    synthetic_total = 0

    for sname in target_skills:
        row = db.get_skill(sname)
        if not row:
            continue
        outcomes = db.get_outcomes_for_skill(sname, current_version_only=True)
        failures = [o for o in outcomes if o["outcome"] == "used_and_failed"]
        anchors = db.get_golden_anchors(sname)

        if eff_policy == "failures_only" and not force and len(failures) < cfg.min_failures_for_sleep:
            continue

        selected_skills.append(sname)
        skill_tasks_start = len(tasks)

        # 1. Real logged failures
        for idx, f in enumerate(failures[:12]):
            intent = str(f.get("intent") or f"Apply {sname} accurately")
            note = str(f.get("note") or "")
            ftype = str(f.get("failure_type") or "other")
            split = "val" if (idx % 3 == 2) else "train"
            tasks.append(
                _make_task_record(
                    id=f"{sname}-fail-{idx + 1}",
                    project=str(cfg.home_path),
                    intent=intent,
                    context_excerpt=f"Previous failure ({ftype}): {note}" if note else "",
                    outcome="fail",
                    reference_kind="rubric" if note else "none",
                    reference=f"Avoid prior failure ({ftype}): {note}" if note else "",
                    tags=[sname, ftype, "failure"],
                    split=split,
                    origin="real",
                    skill_hint=sname,
                )
            )

        # 2. Golden Anchors from real 'worked' outcomes (prevents catastrophic forgetting!)
        for idx, a in enumerate(anchors[: cfg.golden_anchors_per_skill]):
            split = "val" if (idx % 2 == 0) else "train"
            tasks.append(
                _make_task_record(
                    id=f"{sname}-anchor-{idx + 1}",
                    project=str(cfg.home_path),
                    intent=str(a["intent"]),
                    context_excerpt=str(a.get("context_note") or ""),
                    outcome="success",
                    reference_kind="rubric" if a.get("context_note") else "none",
                    reference=f"Preserve working behavior: {a['context_note']}" if a.get("context_note") else "",
                    tags=[sname, "golden_anchor"],
                    split=split,
                    origin="real",
                    skill_hint=sname,
                )
            )

        # 3. Proactive stress-test synthesis when a succeeding or untested skill has <4 real tasks
        real_count = len(tasks) - skill_tasks_start
        if eff_policy == "all_evolvable" and real_count < cfg.synthetic_tasks_per_skill:
            needed = max(2, cfg.synthetic_tasks_per_skill - real_count)
            synth = _generate_synthetic_stress_tasks(
                row,
                cfg,
                count=needed,
                backend_name=eff_backend,
                ollama_client=ollama_client,
            )
            tasks.extend(synth)
            synthetic_total += len(synth)

        # Guarantee at least 1 val task ONLY among real observed tasks (dream tasks remain train-only)
        real_skill_tasks = [t for t in tasks if getattr(t, "skill_hint", "") == sname and t.origin == "real"]
        if len(real_skill_tasks) >= 2 and not any(t.split == "val" for t in real_skill_tasks):
            real_skill_tasks[-1].split = "val"

    run_id = time.strftime("sleep-%Y%m%d-%H%M%S")
    tasks_path = cfg.staging_path / f"{run_id}-tasks.json"
    payload = make_tasks_payload(
        tasks,
        project=str(cfg.home_path),
        transcript_source="skillfoundry_proactive_sqlite",
        n_sessions=len(tasks),
    )
    for task_obj, task_dict in zip(tasks, payload.get("tasks") or []):
        hint = getattr(task_obj, "skill_hint", "")
        if hint and "skill_hint" not in task_dict:
            task_dict["skill_hint"] = hint
    payload["reviewed"] = bool(tasks) and synthetic_total == 0 and all(t.origin == "real" for t in tasks)
    write_tasks_file(str(tasks_path), payload)
    return tasks, selected_skills, tasks_path, synthetic_total


def _run_compat_fanout_cycle(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    run_id: str,
    selected_skills: List[str],
    tasks: List[TaskRecord],
    backend_obj: Optional[SleepBackend],
    dry_run: bool,
) -> Tuple[Optional[str], List[Dict[str, Any]], List[str]]:
    """Run multi-skill gated consolidation on PyPI skillopt==0.2.0 via dream_consolidate."""
    from skillopt_sleep.dream import dream_consolidate

    backend = backend_obj or MockBackend()
    staged_rows: List[Dict[str, Any]] = []
    notes: List[str] = []
    report_lines: List[str] = [f"# SkillFoundry Sleep Report ({run_id})", ""]
    sf_stage = cfg.staging_path / run_id

    for sname in selected_skills:
        if cfg.sleep_max_tokens_per_night > 0 and backend.tokens_used() >= cfg.sleep_max_tokens_per_night:
            notes.append(f"Stopped at nightly token budget ({cfg.sleep_max_tokens_per_night}).")
            break
        row = db.get_skill(sname)
        if not row:
            continue
        live_path = Path(row["canonical_path"])
        if not live_path.exists():
            continue
        skill_tasks = [
            t for t in tasks
            if getattr(t, "skill_hint", "") == sname or (t.tags and t.tags[0] == sname)
        ]
        if not skill_tasks:
            continue

        raw_bytes = live_path.read_bytes()
        live_sha = hashlib.sha256(raw_bytes).hexdigest()
        raw_skill = raw_bytes.decode("utf-8", errors="replace")

        res = dream_consolidate(
            backend,
            skill_tasks,
            raw_skill,
            "",
            edit_budget=int(cfg.sleep_edit_budget),
            gate_mode="on",
            evolve_skill=True,
            evolve_memory=False,
        )
        report_lines.append(
            f"- `{sname}`: baseline={res.baseline_score:.3f} -> candidate={res.candidate_score:.3f} "
            f"(gate={res.gate_action}, accepted={res.accepted})"
        )
        if not dry_run and res.accepted and res.new_skill and res.new_skill != raw_skill:
            sf_stage.mkdir(parents=True, exist_ok=True)
            prop_name = f"proposed_SKILL.{sname}.md"
            prop_bytes = res.new_skill.encode("utf-8")
            (sf_stage / prop_name).write_bytes(prop_bytes)
            prop_sha = hashlib.sha256(prop_bytes).hexdigest()
            sv = compute_semver_transition(
                raw_skill,
                res.new_skill,
                current_int_version=int(row.get("version") or 1),
                change_type="adopt_sleep",
            )
            card_name = f"SKILL_CARD.{sname}.md"
            (sf_stage / card_name).write_text(
                generate_skill_card_md(res.new_skill, skill_name=sname, semver=sv["semver_after"]),
                encoding="utf-8",
            )
            cl_entry = render_changelog_entry(
                semver_after=sv["semver_after"],
                semver_before=sv["semver_before"],
                bump_type=sv["bump_type"],
                change_type="adopt_sleep",
                summary=f"Sleep evolution (baseline={res.baseline_score:.3f} -> candidate={res.candidate_score:.3f})",
                sha256=prop_sha,
            )
            staged_rows.append(
                {
                    "skill_name": sname,
                    "change_type": "adopt_sleep",
                    "proposed_file": prop_name,
                    "skill_card_file": card_name,
                    "live_skill_path": str(live_path),
                    "sha256": prop_sha,
                    "live_sha256": live_sha,
                    "semver_before": sv["semver_before"],
                    "semver_after": sv["semver_after"],
                    "bump_type": sv["bump_type"],
                    "changelog_entry": cl_entry,
                    "skillopt_staging_dir": str(sf_stage),
                }
            )

    if staged_rows:
        (sf_stage / "manifest.json").write_text(
            json.dumps(
                {
                    "schema": "skillfoundry-staging",
                    "schema_version": 1,
                    "kind": "sleep_fanout",
                    "run_id": run_id,
                    "created_at": time.time(),
                    "skillopt_staging_dir": str(sf_stage),
                    "skills": staged_rows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (sf_stage / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
        return str(sf_stage), staged_rows, notes

    notes.append("Sleep cycle completed with no staged proposals (gate rejected or dry-run).")
    return None, [], notes


def run_foundry_sleep(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    skills: Optional[List[str]] = None,
    backend_name: Optional[str] = None,
    policy: Optional[str] = None,
    dry_run: bool = False,
    force: bool = False,
    ollama_client: Optional[OllamaClient] = None,
) -> SleepBridgeResult:
    """Run Microsoft SkillOpt-Sleep multi-skill fan-out over evolvable skills (succeeding OR failing)."""
    eff_policy = policy or cfg.evolve_policy
    chosen_backend = backend_name or cfg.sleep_backend
    tasks, selected_skills, tasks_path, synth_count = export_tasks_for_sleep(
        db,
        cfg,
        skills=skills,
        force=force,
        policy=eff_policy,
        backend_name=chosen_backend,
        ollama_client=ollama_client,
    )
    run_id = tasks_path.stem.replace("-tasks", "")

    if not tasks or not selected_skills:
        return SleepBridgeResult(
            run_id=run_id,
            tasks_file=str(tasks_path),
            target_skills=[],
            tasks_exported=0,
            synthetic_tasks_generated=0,
            backend_used=chosen_backend,
            evolve_policy=eff_policy,
            dry_run=dry_run,
            notes=["No eligible evolvable skills found (garbage skills are excluded; run `skillfoundry cull`)."],
        )

    sleep_data = dict(SLEEP_DEFAULTS)
    sleep_data.update(
        {
            "invoked_project": str(cfg.home_path),
            "projects": "invoked",
            "backend": "mock" if chosen_backend == "mock" else chosen_backend,
            "model": cfg.sleep_model,
            "gate_mode": "on",
            "gate_no_regression": bool(cfg.sleep_gate_no_regression),
            "edit_budget": int(cfg.sleep_edit_budget),
            "max_tokens_per_night": int(cfg.sleep_max_tokens_per_night),
            "evolve_memory": False,
            "evolve_skill": True,
            "multi_skill_fanout": True,
            "auto_adopt": False,
            "skill_roots": [str(r) for r in cfg.resolved_skill_roots],
            "progress": False,
        }
    )
    sleep_cfg = SleepConfig(data=sleep_data)

    backend_obj: Optional[SleepBackend] = None
    if chosen_backend == "mock":
        backend_obj = MockBackend()
    elif chosen_backend == "ollama":
        backend_obj = OllamaSleepBackend(cfg, client=ollama_client)

    if not _CYCLE_ACCEPTS_BACKEND:
        staged_dir, staged_rows, notes = _run_compat_fanout_cycle(
            db,
            cfg,
            run_id=run_id,
            selected_skills=selected_skills,
            tasks=tasks,
            backend_obj=backend_obj,
            dry_run=dry_run,
        )
        return SleepBridgeResult(
            run_id=run_id,
            tasks_file=str(tasks_path),
            target_skills=selected_skills,
            tasks_exported=len(tasks),
            synthetic_tasks_generated=synth_count,
            backend_used=chosen_backend,
            evolve_policy=eff_policy,
            dry_run=dry_run,
            staging_dir=staged_dir,
            staged_skills=staged_rows,
            notes=notes,
        )

    outcome = skillopt_run_sleep_cycle(
        sleep_cfg,
        seed_tasks=tasks,
        dry_run=dry_run,
        backend=backend_obj,
    )

    staged_dir: Optional[str] = outcome.staging_dir if getattr(outcome, "staging_dir", None) else None
    staged_rows: List[Dict[str, Any]] = []
    notes: List[str] = []

    if staged_dir and Path(staged_dir).exists():
        sf_stage = cfg.staging_path / run_id
        sf_stage.mkdir(parents=True, exist_ok=True)
        src_manifest_path = Path(staged_dir) / "manifest.json"
        if src_manifest_path.exists():
            src_manifest = json.loads(src_manifest_path.read_text(encoding="utf-8"))
            for row in src_manifest.get("skills") or []:
                prop_src = Path(staged_dir) / row["proposed_file"]
                if not prop_src.exists():
                    continue
                prop_bytes = prop_src.read_bytes()
                (sf_stage / row["proposed_file"]).write_bytes(prop_bytes)
                prop_sha = hashlib.sha256(prop_bytes).hexdigest()
                live_p = Path(row["live_skill_path"])
                old_txt = live_p.read_text(encoding="utf-8", errors="replace") if live_p.is_file() else ""
                new_txt = prop_bytes.decode("utf-8", errors="replace")
                db_row = db.get_skill(row["skill_name"]) or {}
                sv = compute_semver_transition(
                    old_txt,
                    new_txt,
                    current_int_version=int(db_row.get("version") or 1),
                    change_type="adopt_sleep",
                )
                card_name = f"SKILL_CARD.{row['skill_name']}.md"
                (sf_stage / card_name).write_text(
                    generate_skill_card_md(new_txt, skill_name=row["skill_name"], semver=sv["semver_after"]),
                    encoding="utf-8",
                )
                staged_rows.append(
                    {
                        "skill_name": row["skill_name"],
                        "change_type": "adopt_sleep",
                        "proposed_file": row["proposed_file"],
                        "skill_card_file": card_name,
                        "live_skill_path": row["live_skill_path"],
                        "sha256": prop_sha,
                        "live_sha256": row.get("live_sha256", ""),
                        "semver_before": sv["semver_before"],
                        "semver_after": sv["semver_after"],
                        "bump_type": sv["bump_type"],
                        "changelog_entry": render_changelog_entry(
                            semver_after=sv["semver_after"],
                            semver_before=sv["semver_before"],
                            bump_type=sv["bump_type"],
                            change_type="adopt_sleep",
                            summary="SkillOpt-Sleep staged revision",
                            sha256=prop_sha,
                        ),
                        "skillopt_staging_dir": staged_dir,
                    }
                )
            if staged_rows:
                (sf_stage / "manifest.json").write_text(
                    json.dumps(
                        {
                            "schema": "skillfoundry-staging",
                            "schema_version": 1,
                            "kind": "sleep_fanout",
                            "run_id": run_id,
                            "created_at": time.time(),
                            "skillopt_staging_dir": staged_dir,
                            "skills": staged_rows,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            report_md = Path(staged_dir) / "report.md"
            if report_md.exists():
                (sf_stage / "report.md").write_text(report_md.read_text(encoding="utf-8"), encoding="utf-8")
            staged_dir = str(sf_stage)
    else:
        notes.append("Sleep cycle completed with no staged proposals (gate rejected or dry-run).")

    return SleepBridgeResult(
        run_id=run_id,
        tasks_file=str(tasks_path),
        target_skills=selected_skills,
        tasks_exported=len(tasks),
        synthetic_tasks_generated=synth_count,
        backend_used=chosen_backend,
        evolve_policy=eff_policy,
        dry_run=dry_run,
        staging_dir=staged_dir,
        staged_skills=staged_rows,
        notes=notes,
    )
