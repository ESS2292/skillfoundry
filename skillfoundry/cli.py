"""Command-line interface for SkillFoundry."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from skillfoundry.acquisition import acquire_candidate, inspect_candidate
from skillfoundry.auditor import render_audit_markdown, run_audit
from skillfoundry.bridge import run_foundry_sleep
from skillfoundry.composition import compose_skills
from skillfoundry.config import FoundryConfig
from skillfoundry.consolidation import run_cluster_and_playbook_consolidation
from skillfoundry.creator import create_skill
from skillfoundry.dashboard_ui import serve_dashboard
from skillfoundry.db import FoundryDB
from skillfoundry.discovery import discover_skills
from skillfoundry.extraction import extract_lesson
from skillfoundry.harness_sync import sync_harnesses
from skillfoundry.indexer import reindex_all
from skillfoundry.migrator import migrate_to_vault
from skillfoundry.ollama_client import OllamaClient
from skillfoundry.promoter import (
    adopt_staged_skill,
    archive_skill,
    ensure_vault_git_repo,
    purge_garbage_skills,
    render_review_markdown,
    restore_skill,
    rollback_skill,
)
from skillfoundry.retrieval import find_skills
from skillfoundry.resolver import resolve_task
from skillfoundry.scorer import render_quality_markdown, score_all_skills
from skillfoundry.trigger_tuner import tune_triggers
from skillfoundry.v3.eval_worker import process_evaluation_queue
from skillfoundry.v3.graph_enricher import enrich_catalog_graph
from skillfoundry.v3.migrate import backfill_v2_registry
from skillfoundry.v3.store import V3Store
from skillfoundry.validation import validate_skill_package

TASK_NAME = "SkillFoundryNightlySleep"


def _cmd_init(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    cfg.home_path.mkdir(parents=True, exist_ok=True)
    cfg.pre_archive_path.mkdir(parents=True, exist_ok=True)
    cfg.staging_path.mkdir(parents=True, exist_ok=True)
    cfg.backups_path.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(cfg.vault_path)
    cfg_file = cfg.save()
    FoundryDB(cfg.db_file)
    print(f"Initialized SkillFoundry home at {cfg.home_path}")
    print(f"Config written to {cfg_file}")
    print(f"Primary skill roots (priority order): {cfg.skill_roots}")
    return 0


def _cmd_reindex(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    client = OllamaClient(cfg)
    rep, _ = reindex_all(db, client, cfg, force=args.force)
    if args.json:
        print(json.dumps(rep.__dict__, indent=2))
    else:
        print(
            f"Indexed {rep.indexed_total} canonical skills "
            f"(embedded={rep.embedded_new_or_changed}, unchanged={rep.unchanged_skipped}, "
            f"pruned={rep.pruned}, exact_dupes={rep.duplicates_found}, "
            f"lint_warnings={rep.lint_warnings_count}, room={rep.room_indexed}, "
            f"backend={rep.embed_backend_used})"
        )
    return 0


def _cmd_find(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    client = OllamaClient(cfg)
    signals = [s.strip() for s in (args.signals or "").split(",") if s.strip()]
    res = find_skills(
        db,
        client,
        cfg,
        args.intent,
        k=args.k,
        project_signals=signals or None,
        use_judge=not args.no_judge,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(f"Suggest: {res.suggest}")
        print(f"Mode: {res.retrieval_mode} | Judged: {res.judged} ({res.judge_skipped_reason or res.judge_error or 'ok'})")
        for idx, c in enumerate(res.candidates, start=1):
            fit = f" fit={c['judge_fit']}" if "judge_fit" in c else ""
            print(f"  {idx}. {c['name']} [{c['role']}] cos={c['cosine_score']} ~{c['token_est']}tok{fit}")
            if c.get("why"):
                print(f"     why: {c['why']}")
            if c.get("why_not"):
                print(f"     why_not: {c['why_not']}")
    return 0


def _cmd_discover(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    client = OllamaClient(cfg)
    res = discover_skills(
        db,
        client,
        cfg,
        args.query,
        limit=args.limit,
        source_ids=args.source or None,
        offline=args.offline,
        skip_if_local_hit=not args.force_external,
        force_refresh=args.refresh,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(
            f"Status: {res.status} | Network called: {res.network_called} | "
            f"Cache hits: {res.cache_hits} | Redactions: {res.redactions or 'none'}"
        )
        if res.local_match:
            print(f"Local hit (skipped network): `{res.local_match['skill']}` (cos={res.local_match['cosine_score']})")
        for idx, c in enumerate(res.candidates, start=1):
            inv = " [in-vault]" if c.get("already_in_vault") else ""
            print(
                f"  {idx}. {c['name']} ({c['source_id']}) score={c['score']} "
                f"lic={c['license']} stars={c['stars']}{inv}"
            )
            print(f"     {c['source_url']}")
    return 0


def _cmd_inspect(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    res = inspect_candidate(
        db,
        cfg,
        args.candidate_id,
        local_dir=Path(args.local_dir) if args.local_dir else None,
        fetch_if_needed=not args.no_fetch,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.verdict != "BLOCK" else 2


def _cmd_acquire(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    client = OllamaClient(cfg)
    res = acquire_candidate(
        db,
        cfg,
        args.candidate_id,
        local_dir=Path(args.local_dir) if args.local_dir else None,
        promote=args.promote,
        allow_review_override=args.allow_review_override,
        ollama_client=client,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.status != "BLOCKED" else 2


def _cmd_extract(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    client = OllamaClient(cfg)
    notes = Path(args.notes_file).read_text(encoding="utf-8") if args.notes_file else args.notes
    res = extract_lesson(
        db,
        client,
        cfg,
        intent=args.intent,
        transcript_or_notes=notes,
        harness=args.harness,
        skill_name=args.name,
        use_llm=args.use_llm,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0


def _cmd_validate(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    client = OllamaClient(cfg)
    res = validate_skill_package(
        db,
        cfg,
        Path(args.package_dir),
        target_type=args.target_type,
        client=client,
        run_behavioral=args.behavioral,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.passed else 2


def _cmd_compose(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    client = OllamaClient(cfg)
    signals = [s.strip() for s in (args.signals or "").split(",") if s.strip()]
    res = compose_skills(
        db,
        client,
        cfg,
        intent=args.intent,
        requirements=args.req or None,
        project_signals=signals or None,
        max_skills=args.max_skills,
        token_budget=args.budget,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0


def _cmd_resolve(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    client = OllamaClient(cfg)
    signals = [s.strip() for s in (args.signals or "").split(",") if s.strip()]
    constraints: Dict[str, Any] = {
        "offline": args.offline,
        "promote": args.promote,
        "token_budget": args.budget,
    }
    if args.req:
        constraints["requirements"] = list(args.req)
    res = resolve_task(
        db,
        client,
        cfg,
        args.intent,
        project_signals=signals or None,
        constraints=constraints,
        use_judge=not args.no_judge,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.status != "BLOCKED" else 2


def _cmd_create(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    client = OllamaClient(cfg)
    res = create_skill(
        db,
        cfg,
        args.intent,
        skill_name=args.name,
        requirements=args.req or None,
        constraints=args.constraint or None,
        run_behavioral=args.behavioral,
        promote=args.promote,
        client=client,
        ollama_client=client,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.passed else 2


def _cmd_audit(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    rep = run_audit(db, cfg, include_clusters=not args.no_clusters)
    output = json.dumps(rep.to_dict(), indent=2) if args.json else render_audit_markdown(rep)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output, encoding="utf-8")
        print(f"Wrote audit report to {out_path}")
    else:
        print(output)
    return 0


def _cmd_tune_triggers(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    client = OllamaClient(cfg)
    res = tune_triggers(db, client, cfg, skill_names=args.skill or None)
    print(json.dumps(res.to_dict(), indent=2))
    return 0


def _cmd_sleep(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    res = run_foundry_sleep(
        db,
        cfg,
        skills=args.skill or None,
        backend_name=args.backend,
        policy=args.policy,
        dry_run=args.dry_run,
        force=args.force,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0


def _cmd_quality(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    rep = score_all_skills(
        db,
        cfg,
        near_dupe_cosine=cfg.garbage_near_dupe_cosine,
        garbage_threshold=cfg.garbage_score_threshold,
    )
    out = json.dumps(rep.to_dict(), indent=2) if args.json else render_quality_markdown(rep)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(out, encoding="utf-8")
        print(f"Wrote quality report to {p}")
    else:
        print(out)
    return 0


def _cmd_cull(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    if args.skill:
        targets = list(args.skill)
    else:
        rep = score_all_skills(
            db,
            cfg,
            near_dupe_cosine=cfg.garbage_near_dupe_cosine,
            garbage_threshold=args.max_score if args.max_score is not None else cfg.garbage_score_threshold,
        )
        garbage_items = rep.by_tier("garbage")
        if args.only_dupes:
            garbage_items = [i for i in garbage_items if i.duplicate_of is not None]
        elif args.only_stubs:
            garbage_items = [i for i in garbage_items if i.duplicate_of is None]
        targets = [i.skill for i in garbage_items]

    res = purge_garbage_skills(db, cfg, skill_names=targets, dry_run=not args.delete)
    print(json.dumps(res, indent=2))
    if res.get("dry_run"):
        print("\nDry-run only. Pass --delete to create a Vault git checkpoint and permanently delete these skills.")
    return 0


def _cmd_review(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    print(render_review_markdown(cfg, run_id=args.staging))
    return 0


def _cmd_adopt(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    res = adopt_staged_skill(db, cfg, skill_name=args.skill, run_id=args.staging)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_rollback(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    res = rollback_skill(
        db,
        cfg,
        skill_name=args.skill,
        target_version=args.version,
        confirm=args.confirm,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_archive(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    res = archive_skill(db, cfg, skill_name=args.skill)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_restore(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    res = restore_skill(db, cfg, skill_name=args.skill)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_migrate(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    core = [s.strip() for s in (args.core or "").split(",") if s.strip()]
    trim_dirs = [Path(p).expanduser().resolve() for p in (args.trim_dir or [])]
    rep = migrate_to_vault(cfg, core_skills=core, agent_dirs_to_trim=trim_dirs, dry_run=not args.apply)
    print(json.dumps(rep.to_dict(), indent=2))
    if rep.dry_run:
        print("\nDry-run only. Pass --apply to execute backup + Vault migration.")
    return 0


def _cmd_schedule(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    import os

    hhmm = f"{args.hour:02d}:{args.minute:02d}"
    if os.name != "nt":
        posix_script = Path(__file__).resolve().parent.parent / "plugin" / "posix" / "run-sleep.sh"
        print(
            f"Automatic task installation via 'schtasks' is Windows-only.\n"
            f"On Linux/macOS, schedule nightly evolution with cron at {hhmm}:\n"
            f"  {args.minute} {args.hour} * * * \"{posix_script}\"",
            file=sys.stderr,
        )
        return 2
    script = Path(__file__).resolve().parent.parent / "plugin" / "windows" / "run-sleep.ps1"
    cmd = [
        "schtasks",
        "/Create",
        "/F",
        "/SC",
        "DAILY",
        "/TN",
        TASK_NAME,
        "/ST",
        hhmm,
        "/TR",
        f'powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "{script}"',
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stderr or res.stdout, file=sys.stderr)
        return res.returncode
    print(f"Scheduled {TASK_NAME} daily at {hhmm} -> {script}")
    return 0


def _cmd_unschedule(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    import os

    if os.name != "nt":
        print(
            "Automatic task removal via 'schtasks' is Windows-only. Remove the corresponding entry via 'crontab -e' on Linux/macOS.",
            file=sys.stderr,
        )
        return 2
    res = subprocess.run(["schtasks", "/Delete", "/F", "/TN", TASK_NAME], capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stderr or res.stdout, file=sys.stderr)
        return res.returncode
    print(f"Removed Windows scheduled task {TASK_NAME}")
    return 0


def _cmd_migrate_v3(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    rep = backfill_v2_registry(db, cfg)
    print(json.dumps(rep, indent=2))
    return 0


def _cmd_metrics_v3(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    store = V3Store(cfg.db_file)
    rep = store.query_metrics(
        workspace=args.workspace,
        from_ms=args.from_ms,
        to_ms=args.to_ms,
        group=args.group,
        cursor=args.cursor,
        limit=args.limit,
    )
    print(json.dumps(rep, indent=2))
    return 0


def _cmd_status_v3(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    store = V3Store(cfg.db_file)
    rep = store.get_status(kind=args.kind, ref=args.ref, workspace=args.workspace)
    print(json.dumps(rep, indent=2))
    return 0


def _cmd_eval_run(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    store = V3Store(cfg.db_file)
    cases = None
    if args.cases:
        cases = json.loads(Path(args.cases).read_text(encoding="utf-8-sig"))
    rep = process_evaluation_queue(
        db,
        store,
        cfg,
        workspace=args.workspace or None,
        limit=args.limit,
        cases=cases,
        reviewer=args.reviewer,
        stage_approval_reviewer=args.approve_as or None,
    )
    print(json.dumps(rep, indent=2))
    return 0


def _cmd_enrich_graph(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    store = V3Store(cfg.db_file)
    rep = enrich_catalog_graph(
        db,
        store,
        cfg,
        dry_run=args.dry_run,
        similarity_threshold=args.threshold,
    )
    print(json.dumps(rep, indent=2))
    return 0


def _cmd_cluster_consolidate(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    store = V3Store(cfg.db_file)
    rep = run_cluster_and_playbook_consolidation(
        db,
        store,
        cfg,
        threshold=args.threshold,
        min_chain_occurrences=args.min_chain,
        dry_run=args.dry_run,
    )
    print(json.dumps(rep, indent=2))
    return 0


def _cmd_sync_harnesses(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    store = V3Store(cfg.db_file)
    rep = sync_harnesses(
        db,
        store,
        cfg,
        lockfile_path=Path(args.lockfile) if args.lockfile else None,
        hooks_dir=Path(args.hooks_dir) if args.hooks_dir else None,
        config_paths=[Path(p) for p in args.check_config] if args.check_config else None,
        verify_only=args.verify_only,
    )
    print(json.dumps(rep, indent=2))
    if args.verify_only and not rep["lockfile"].get("ok", False):
        return 2
    return 0


def _cmd_dashboard(cfg: FoundryConfig, args: argparse.Namespace) -> int:
    db = FoundryDB(cfg.db_file)
    store = V3Store(cfg.db_file)
    serve_dashboard(
        db,
        store,
        cfg,
        port=args.port,
        workspace=args.workspace,
        read_only=args.read_only,
        open_browser=args.open,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="skillfoundry", description="SkillFoundry CLI")
    p.add_argument("--config", type=str, default=None, help="Path to config.json")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Initialize ~/.skillfoundry home, git vault, and config.json")

    starter = sub.add_parser("starter", help="Export version-matched client templates and sample skills")
    starter.add_argument("directory", type=Path, help="New output directory (never overwrites an existing one)")

    p_re = sub.add_parser("reindex", help="Scan skill roots and embed changed SKILL.md files")
    p_re.add_argument("--force", action="store_true")
    p_re.add_argument("--json", action="store_true")

    p_find = sub.add_parser("find", help="Search and judge best skills for an intent")
    p_find.add_argument("intent", type=str)
    p_find.add_argument("-k", type=int, default=5)
    p_find.add_argument("--signals", type=str, default="", help="Comma-separated project signals")
    p_find.add_argument("--no-judge", action="store_true")
    p_find.add_argument("--json", action="store_true")

    p_disc = sub.add_parser("discover", help="Search free public skill sources (read-only metadata)")
    p_disc.add_argument("query", type=str)
    p_disc.add_argument("-n", "--limit", type=int, default=10)
    p_disc.add_argument("--source", action="append", default=[], help="Filter to specific source ID(s)")
    p_disc.add_argument("--offline", action="store_true", help="Cache-only mode; never touch network")
    p_disc.add_argument("--force-external", action="store_true", help="Query external sources even on strong local match")
    p_disc.add_argument("--refresh", action="store_true", help="Bypass SQLite discovery cache")
    p_disc.add_argument("--json", action="store_true")

    p_insp = sub.add_parser("inspect", help="Quarantine and inspect an external candidate or local fixture")
    p_insp.add_argument("candidate_id", type=str)
    p_insp.add_argument("--local-dir", type=str, default=None, help="Inspect a local fixture folder in quarantine")
    p_insp.add_argument("--no-fetch", action="store_true", help="Do not fetch remote files; inspect existing quarantine")

    p_acq = sub.add_parser("acquire", help="Inspect, stage, and optionally promote a validated skill package")
    p_acq.add_argument("candidate_id", type=str)
    p_acq.add_argument("--local-dir", type=str, default=None, help="Acquire from a local fixture folder")
    p_acq.add_argument("--promote", action="store_true", help="Promote into Vault after passing policy & staging")
    p_acq.add_argument("--allow-review-override", action="store_true", help="Explicitly approve HOLD_REVIEW promotion")

    p_val = sub.add_parser("validate", help="Run deterministic & baseline validation on a skill package")
    p_val.add_argument("package_dir", type=str)
    p_val.add_argument("--target-type", choices=["package", "created", "revised"], default="package")
    p_val.add_argument("--behavioral", action="store_true", help="Run local LLM baseline-vs-candidate comparison")

    p_cr = sub.add_parser("create", help="Author and validate a new skill for a missing capability")
    p_cr.add_argument("intent", type=str)
    p_cr.add_argument("--name", type=str, default=None)
    p_cr.add_argument("--req", action="append", default=[], help="Explicit workflow requirement")
    p_cr.add_argument("--constraint", action="append", default=[], help="Explicit guardrail constraint")
    p_cr.add_argument("--behavioral", action="store_true")
    p_cr.add_argument("--promote", action="store_true", help="Promote into Vault after validation passes")

    p_comp = sub.add_parser("compose", help="Compose a conflict-free, budget-bounded skill set")
    p_comp.add_argument("intent", type=str)
    p_comp.add_argument("--req", action="append", default=[])
    p_comp.add_argument("--signals", type=str, default="")
    p_comp.add_argument("--max-skills", type=int, default=3)
    p_comp.add_argument("--budget", type=int, default=8000)

    p_res = sub.add_parser("resolve", help="Unified resolution: Analyze -> Recall -> Compose -> Discover -> Acquire -> Create")
    p_res.add_argument("intent", type=str)
    p_res.add_argument("--req", action="append", default=[])
    p_res.add_argument("--signals", type=str, default="")
    p_res.add_argument("--budget", type=int, default=8000)
    p_res.add_argument("--offline", action="store_true")
    p_res.add_argument("--no-judge", action="store_true")
    p_res.add_argument("--promote", action="store_true")

    p_ext = sub.add_parser("extract", help="Extract a redacted, deduplicated workflow lesson into staging/evidence")
    p_ext.add_argument("intent", type=str)
    p_ext.add_argument("--notes", type=str, default="", help="Inline workflow notes")
    p_ext.add_argument("--notes-file", type=str, default=None, help="Path to notes/transcript file")
    p_ext.add_argument("--harness", type=str, default="")
    p_ext.add_argument("--name", type=str, default=None)
    p_ext.add_argument("--use-llm", action="store_true")

    p_aud = sub.add_parser("audit", help="Run 5-queue Day-1 static + behavioral audit")
    p_aud.add_argument("--no-clusters", action="store_true")
    p_aud.add_argument("--json", action="store_true")
    p_aud.add_argument("--out", type=str, default=None, help="Write report to file")

    p_tt = sub.add_parser("tune-triggers", help="Tier 1: Local gemma4:e2b description surgery")
    p_tt.add_argument("--skill", action="append", default=[])

    p_sl = sub.add_parser("sleep", help="Tier 2: Run proactive SkillOpt-Sleep evolution (succeeding or failing skills)")
    p_sl.add_argument("--skill", action="append", default=[])
    p_sl.add_argument("--backend", choices=["ollama", "mock", "claude", "codex"], default=None)
    p_sl.add_argument("--policy", choices=["all_evolvable", "failures_only"], default=None)
    p_sl.add_argument("--dry-run", action="store_true")
    p_sl.add_argument("--force", action="store_true")

    p_q = sub.add_parser("quality", help="Score all skills into KEEP, EVOLVE, or GARBAGE tiers")
    p_q.add_argument("--json", action="store_true")
    p_q.add_argument("--out", type=str, default=None)

    p_cull = sub.add_parser("cull", help="Preview or permanently delete GARBAGE skills (git-checkpointed)")
    p_cull.add_argument("--delete", action="store_true", help="Actually delete garbage skills (omit for dry-run)")
    p_cull.add_argument("--only-dupes", action="store_true", help="Only cull inferior near-duplicates")
    p_cull.add_argument("--only-stubs", action="store_true", help="Only cull low-quality stubs/fluff")
    p_cull.add_argument("--skill", action="append", default=[], help="Explicit skill name(s) to delete")
    p_cull.add_argument("--max-score", type=int, default=None, help="Override garbage score ceiling (default 39)")

    p_rev = sub.add_parser("review", help="Inspect pending staged diffs and scores")
    p_rev.add_argument("--staging", type=str, default=None)

    p_ad = sub.add_parser("adopt", help="Transactionally promote a staged skill + auto-reindex")
    p_ad.add_argument("--skill", required=True)
    p_ad.add_argument("--staging", type=str, default=None)

    p_rb = sub.add_parser("rollback", help="Restore an approved prior version of a Vault skill")
    p_rb.add_argument("--skill", required=True)
    p_rb.add_argument("--version", type=int, default=None)
    p_rb.add_argument("--confirm", action="store_true", help="Confirm permission to roll back live skill")

    p_ar = sub.add_parser("archive", help="Move a cold skill to the Pre-Archive Room")
    p_ar.add_argument("--skill", required=True)

    p_rs = sub.add_parser("restore", help="Restore a skill from the Pre-Archive Room")
    p_rs.add_argument("--skill", required=True)

    p_mig = sub.add_parser("migrate", help="Consolidate roots into ~/.skillfoundry/vault (dry-run default)")
    p_mig.add_argument("--core", type=str, default="", help="Comma-separated Pinned Core skills to keep active")
    p_mig.add_argument("--trim-dir", action="append", default=[], help="Agent skills dir to back up and trim")
    p_mig.add_argument("--apply", action="store_true", help="Actually apply migration (omit for dry-run)")

    p_sc = sub.add_parser("schedule", help="Register nightly Windows Task Scheduler sleep run")
    p_sc.add_argument("--hour", type=int, default=3)
    p_sc.add_argument("--minute", type=int, default=15)

    sub.add_parser("unschedule", help="Remove nightly Windows Task Scheduler job")
    sub.add_parser("migrate-v3", help="Apply additive SkillFoundry 3.0 SQLite migrations and backfill v3 registry")

    p_mv3 = sub.add_parser("metrics-v3", help="Query workspace-scoped SkillFoundry 3.0 operating evidence")
    p_mv3.add_argument("--workspace", type=str, default="default")
    p_mv3.add_argument("--from-ms", type=int, default=0)
    p_mv3.add_argument("--to-ms", type=int, default=9999999999999)
    p_mv3.add_argument("--group", choices=["skill", "profile", "cause", "day"], default="skill")
    p_mv3.add_argument("--cursor", type=str, default=None)
    p_mv3.add_argument("--limit", type=int, default=20)

    p_sv3 = sub.add_parser("status-v3", help="Inspect SkillFoundry 3.0 decision, evaluation, or operation status")
    p_sv3.add_argument("--workspace", type=str, default="default")
    p_sv3.add_argument("--kind", choices=["decision", "evaluation", "operation"], required=True)
    p_sv3.add_argument("--ref", type=str, required=True)

    p_ev = sub.add_parser("eval-run", help="Dequeue sf3_evaluations, run blinded paired trials, finalize stats, and stage approvals")
    p_ev.add_argument("--workspace", type=str, default=None)
    p_ev.add_argument("--limit", type=int, default=10)
    p_ev.add_argument("--cases", type=str, default=None, help="Optional JSON file of paired evaluation cases")
    p_ev.add_argument("--reviewer", type=str, default="independent-eval-worker")
    p_ev.add_argument("--approve-as", type=str, default=None, help="Optional human reviewer identity to issue sf3_approvals on pass")
    p_ev.add_argument("--json", action="store_true")

    p_eg = sub.add_parser("enrich-graph", help="Infer required_tools, I/O, permissions, and sf3_edges across active catalog")
    p_eg.add_argument("--dry-run", action="store_true")
    p_eg.add_argument("--threshold", type=float, default=0.88, help="Cosine similarity threshold for alternative edges")
    p_eg.add_argument("--json", action="store_true")

    p_cc = sub.add_parser("cluster-consolidate", help="Stage router-hub drafts for overlap clusters & composite playbooks from recurring chains")
    p_cc.add_argument("--threshold", type=float, default=None, help="Override cosine overlap threshold")
    p_cc.add_argument("--min-chain", type=int, default=2, help="Minimum telemetry occurrences to synthesize a playbook")
    p_cc.add_argument("--dry-run", action="store_true")
    p_cc.add_argument("--json", action="store_true")

    p_sh = sub.add_parser("sync-harnesses", help="Generate/verify active-version lockfile, passive hooks, and MCP config health report")
    p_sh.add_argument("--lockfile", type=str, default=None)
    p_sh.add_argument("--hooks-dir", type=str, default=None)
    p_sh.add_argument("--check-config", action="append", default=[], help="Explicit MCP client config path(s) to audit read-only")
    p_sh.add_argument("--verify-only", action="store_true")
    p_sh.add_argument("--json", action="store_true")

    p_db = sub.add_parser("dashboard", help="Launch 127.0.0.1-only local Governance & Evidence HTTP dashboard")
    p_db.add_argument("--port", type=int, default=8765)
    p_db.add_argument("--workspace", type=str, default="default")
    p_db.add_argument("--read-only", action="store_true", help="Disable all POST governance actions (read-only preview)")
    p_db.add_argument("--open", action="store_true", help="Open local dashboard URL in default browser")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "starter":
        from skillfoundry.starter import export_starter

        try:
            exported = export_starter(args.directory)
        except FileExistsError:
            parser.error(f"starter destination already exists: {args.directory}")
        except OSError as exc:
            parser.error(f"unable to export starter files: {exc}")
        print(f"Exported {len(exported)} starter files to {args.directory}")
        return 0
    cfg = FoundryConfig.load(Path(args.config) if args.config else None)
    dispatch = {
        "init": _cmd_init,
        "reindex": _cmd_reindex,
        "find": _cmd_find,
        "discover": _cmd_discover,
        "inspect": _cmd_inspect,
        "acquire": _cmd_acquire,
        "validate": _cmd_validate,
        "create": _cmd_create,
        "compose": _cmd_compose,
        "resolve": _cmd_resolve,
        "extract": _cmd_extract,
        "audit": _cmd_audit,
        "tune-triggers": _cmd_tune_triggers,
        "sleep": _cmd_sleep,
        "quality": _cmd_quality,
        "cull": _cmd_cull,
        "review": _cmd_review,
        "adopt": _cmd_adopt,
        "rollback": _cmd_rollback,
        "archive": _cmd_archive,
        "restore": _cmd_restore,
        "migrate": _cmd_migrate,
        "schedule": _cmd_schedule,
        "unschedule": _cmd_unschedule,
        "migrate-v3": _cmd_migrate_v3,
        "metrics-v3": _cmd_metrics_v3,
        "status-v3": _cmd_status_v3,
        "eval-run": _cmd_eval_run,
        "enrich-graph": _cmd_enrich_graph,
        "cluster-consolidate": _cmd_cluster_consolidate,
        "sync-harnesses": _cmd_sync_harnesses,
        "dashboard": _cmd_dashboard,
    }
    return dispatch[args.command](cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
