"""Overlap Cluster Hub-and-Spoke Consolidation & Multi-Skill Telemetry Playbook Synthesis."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from skillfoundry.auditor import _find_semantic_clusters
from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.policy import ensure_contained_path, validate_safe_skill_name
from skillfoundry.scorer import build_protected_skill_set
from skillfoundry.semver_docs import append_changelog_text, generate_skill_card_md
from skillfoundry.v3.identity import compute_dir_digests, sanitize_identifier
from skillfoundry.v3.learning import plan_consolidation_v3
from skillfoundry.v3.store import V3Store


def _cluster_slug(skill_names: Sequence[str], suffix: str) -> str:
    tokens: List[str] = []
    for name in skill_names:
        for part in re.split(r"[-_\s]+", name.lower()):
            if len(part) >= 2 and part not in tokens:
                tokens.append(part)
    # Prefer shared tokens appearing in >= 2 members
    part_counts = Counter(
        p for n in skill_names for p in set(re.split(r"[-_\s]+", n.lower())) if len(p) >= 2
    )
    shared = [tok for tok, cnt in part_counts.most_common() if cnt >= 2][:3]
    core = shared or tokens[:3] or ["cluster"]
    raw = "-".join(core) + f"-{suffix}"
    slug = sanitize_identifier(raw, fallback=f"skill-{suffix}")[:64]
    return validate_safe_skill_name(slug)


def propose_cluster_consolidation(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    threshold: Optional[float] = None,
    dry_run: bool = False,
    max_clusters: int = 20,
) -> Dict[str, Any]:
    """Detect high-cosine overlap clusters and stage router-hub drafts WITHOUT deleting specialists."""
    eff_threshold = float(threshold if threshold is not None else cfg.duplicate_cosine_threshold)
    skills = db.list_all_skills(include_embeddings=True)
    by_name = {s["name"]: s for s in skills}
    outcomes = db.get_current_version_outcomes()
    protected = build_protected_skill_set(cfg, outcomes)

    clusters = _find_semantic_clusters(skills, threshold=eff_threshold, max_clusters=max_clusters)
    if not clusters:
        return {
            "dry_run": dry_run,
            "threshold": eff_threshold,
            "clusters_found": 0,
            "staged_routers": [],
            "specialists_deleted": 0,
            "run_id": None,
            "staging_dir": None,
        }

    uniq = hashlib.sha256(f"cluster|{time.time_ns()}|{os.getpid()}".encode("utf-8")).hexdigest()[:8]
    run_id = time.strftime("cluster-%Y%m%d-%H%M%S") + f"-{uniq}"
    stage_dir = cfg.staging_path / run_id

    staged_routers: List[Dict[str, Any]] = []
    manifest_skills: List[Dict[str, Any]] = []

    for idx, cl in enumerate(clusters, start=1):
        members = [m for m in cl["skills"] if m in by_name]
        if len(members) < 2:
            continue

        # Choose the highest-worked / richest member as anchor spoke (specialists are ALWAYS preserved!)
        ranked_members = sorted(
            members,
            key=lambda n: (
                -int(outcomes.get(n, {}).get("worked", 0)),
                -int(by_name[n].get("token_est", 0)),
                n,
            ),
        )
        anchor = ranked_members[0]
        spokes = ranked_members

        # Evaluate specialist retention safety with v3.learning.plan_consolidation_v3
        consolidation_assessments: List[Dict[str, Any]] = []
        for peer in ranked_members[1:]:
            plan_eval = plan_consolidation_v3(
                keep=anchor,
                review=peer,
                cosine=float(cl["max_cosine"]),
                protected=(peer.lower() in protected),
                restore_tested=False,  # Never auto-propose archive without explicit restore verification
                keep_passes=[],
                review_passes=[f"{peer}-specialist-trigger"],
                references_mapped=False,
                reviewed_cases=0,
            )
            consolidation_assessments.append(plan_eval)

        router_name = _cluster_slug(spokes, "router")
        # Avoid colliding with an existing active skill name
        if router_name in by_name:
            router_name = validate_safe_skill_name(f"{router_name}-hub-{idx}"[:64])

        spoke_lines: List[str] = []
        table_lines: List[str] = [
            f"# Routing Table for `{router_name}`",
            "",
            "| Specialist Spoke | Role | When to Route | Tokens |",
            "|---|---|---|---|",
        ]
        for sp in spokes:
            srow = by_name[sp]
            desc_clean = " ".join(str(srow.get("description") or "").split())[:160]
            spoke_lines.append(f"- **`{sp}`**: {desc_clean}")
            table_lines.append(
                f"| `{sp}` | {srow.get('role', 'domain')} | {desc_clean.replace('|', '/')} | ~{srow.get('token_est', 0)} |"
            )

        desc_summary = f"Use when routing between overlapping skills ({', '.join(spokes[:3])}) to select the right specialist. Do NOT use when a single unrelated domain applies."
        if len(desc_summary) > 235:
            desc_summary = desc_summary[:230].rsplit(" ", 1)[0] + "."

        router_md = (
            f"---\n"
            f"name: {router_name}\n"
            f"semver: \"1.0.0\"\n"
            f"description: {json.dumps(desc_summary)}\n"
            f"---\n\n"
            f"# {router_name.replace('-', ' ').title()} (Hub-and-Spoke Router)\n\n"
            f"## When to Use\n"
            f"- Use when an intent matches the overlapping cluster (max cosine `{cl['max_cosine']}`) covering: {', '.join(f'`{s}`' for s in spokes)}.\n"
            f"- Do NOT replace or delete specialist spokes; route cleanly to the best specialist and load only what is needed.\n"
            f"- See [routing table](references/routing-table.md) for detailed specialist boundaries.\n\n"
            f"## Specialist Delegation Workflow\n"
            f"1. Inspect the user's exact deliverable and constraints.\n"
            f"2. Match against the specialist spokes below:\n"
            + "\n".join(f"   {ln}" for ln in spoke_lines)
            + "\n"
            f"3. Load the winning specialist spoke via `foundry_get` (with `decision_id` for pinned reads) rather than duplicating its instructions.\n\n"
            f"## Guardrails & Verification\n"
            f"- Verify the chosen specialist covers every mandatory requirement without conflating neighboring domains.\n"
            f"- Never delete or archive specialist spokes without explicit human review and regression evidence.\n"
        )
        routing_table_md = "\n".join(table_lines) + "\n"
        card_md = generate_skill_card_md(
            router_md,
            skill_name=router_name,
            semver="1.0.0",
            package_files=["SKILL.md", "references/routing-table.md", "SKILL_CARD.md", "CHANGELOG.md"],
        )
        changelog_md = append_changelog_text(
            "",
            skill_name=router_name,
            semver_after="1.0.0",
            bump_type="minor",
            change_type="cluster_consolidation",
            summary=f"Draft router-hub for overlap cluster ({', '.join(spokes)}, cos={cl['max_cosine']}). All specialists retained.",
        )

        entry_summary: Dict[str, Any] = {
            "router_skill": router_name,
            "anchor_spoke": anchor,
            "spokes": spokes,
            "max_cosine": cl["max_cosine"],
            "specialists_retained": True,
            "consolidation_assessments": consolidation_assessments,
        }

        if not dry_run:
            pkg_dir = stage_dir / "packages" / router_name
            (pkg_dir / "references").mkdir(parents=True, exist_ok=True)
            (pkg_dir / "SKILL.md").write_text(router_md, encoding="utf-8")
            (pkg_dir / "references" / "routing-table.md").write_text(routing_table_md, encoding="utf-8")
            (pkg_dir / "SKILL_CARD.md").write_text(card_md, encoding="utf-8")
            (pkg_dir / "CHANGELOG.md").write_text(changelog_md, encoding="utf-8")
            pkg_sha, entry_sha, files_meta = compute_dir_digests(pkg_dir)
            entry_summary["package_sha256"] = pkg_sha
            entry_summary["staging_package_dir"] = str(pkg_dir)
            manifest_skills.append(
                {
                    "skill_name": router_name,
                    "change_type": "cluster_router_draft",
                    "package_dir": f"packages/{router_name}",
                    "proposed_file": f"packages/{router_name}/SKILL.md",
                    "live_skill_path": str(cfg.vault_path / router_name / "SKILL.md"),
                    "sha256": entry_sha,
                    "live_sha256": "",
                    "package_sha256": pkg_sha,
                    "semver_after": "1.0.0",
                    "bump_type": "minor",
                    "files": files_meta,
                    "provenance": {
                        "origin_type": "cluster_consolidation",
                        "license": "MIT",
                        "spokes": spokes,
                        "max_cosine": cl["max_cosine"],
                    },
                    "requires_review": True,
                    "reason": f"Router-hub draft for overlap cluster ({', '.join(spokes)}, cos={cl['max_cosine']}); specialists untouched.",
                }
            )

        staged_routers.append(entry_summary)

    if not dry_run and manifest_skills:
        stage_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema": "skillfoundry-staging",
            "schema_version": 2,
            "kind": "cluster_consolidation",
            "run_id": run_id,
            "created_at": time.time(),
            "skills": manifest_skills,
        }
        (stage_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "dry_run": dry_run,
        "threshold": eff_threshold,
        "clusters_found": len(clusters),
        "staged_routers": staged_routers,
        "specialists_deleted": 0,
        "run_id": run_id if (not dry_run and manifest_skills) else None,
        "staging_dir": str(stage_dir) if (not dry_run and manifest_skills) else None,
    }


def _extract_telemetry_chains(db: FoundryDB, store: V3Store) -> Counter[Tuple[str, ...]]:
    """Mine recurring ordered multi-skill chains from sf3_decisions (compose) and v2 fetch_log sessions."""
    chain_counts: Counter[Tuple[str, ...]] = Counter()

    # 1. Explicit composed plans from sf3_decisions / sf3_items
    for seq in store.list_composed_decision_chains(limit=300):
        deduped = list(dict.fromkeys(seq))
        if len(deduped) >= 2:
            chain_counts[tuple(deduped[:5])] += 1

    # 2. Multi-skill fetch sequences within the same query_id or <= 10 minute session window in fetch_log
    with db._connect() as conn:
        rows = conn.execute(
            "SELECT ts, skill_name, query_id FROM fetch_log ORDER BY ts ASC, id ASC LIMIT 1000"
        ).fetchall()

    cur_seq: List[str] = []
    last_ts: Optional[float] = None
    last_qid: Optional[int] = None

    def _flush(seq: List[str]) -> None:
        uniq_seq = list(dict.fromkeys(seq))
        if len(uniq_seq) >= 2:
            chain_counts[tuple(uniq_seq[:5])] += 1

    for r in rows:
        ts = float(r["ts"])
        sname = str(r["skill_name"])
        qid = r["query_id"]
        same_session = False
        if last_ts is not None:
            if qid is not None and last_qid is not None and qid == last_qid:
                same_session = True
            elif (ts - last_ts) <= 600.0:
                same_session = True
        if same_session:
            if not cur_seq or cur_seq[-1] != sname:
                cur_seq.append(sname)
        else:
            _flush(cur_seq)
            cur_seq = [sname]
        last_ts = ts
        last_qid = qid
    _flush(cur_seq)

    return chain_counts


def synthesize_composite_playbooks(
    db: FoundryDB,
    store: V3Store,
    cfg: FoundryConfig,
    *,
    min_occurrences: int = 2,
    dry_run: bool = False,
    max_playbooks: int = 10,
) -> Dict[str, Any]:
    """Detect recurring multi-skill chains in telemetry and stage draft composite playbooks (never auto-promotes)."""
    chain_counts = _extract_telemetry_chains(db, store)
    recurring = [
        (chain, cnt)
        for chain, cnt in chain_counts.most_common()
        if cnt >= max(2, int(min_occurrences))
    ][:max_playbooks]

    if not recurring:
        return {
            "dry_run": dry_run,
            "min_occurrences": min_occurrences,
            "chains_detected": 0,
            "staged_playbooks": [],
            "run_id": None,
            "staging_dir": None,
        }

    skills_by_name = {s["name"]: s for s in db.list_all_skills(include_embeddings=False)}
    uniq = hashlib.sha256(f"playbook|{time.time_ns()}|{os.getpid()}".encode("utf-8")).hexdigest()[:8]
    run_id = time.strftime("playbook-%Y%m%d-%H%M%S") + f"-{uniq}"
    stage_dir = cfg.staging_path / run_id

    staged_playbooks: List[Dict[str, Any]] = []
    manifest_skills: List[Dict[str, Any]] = []

    for idx, (chain, count) in enumerate(recurring, start=1):
        pb_name = _cluster_slug(chain, "playbook")
        if pb_name in skills_by_name:
            pb_name = validate_safe_skill_name(f"{pb_name}-{idx}"[:64])

        step_lines: List[str] = []
        handoff_lines: List[str] = [
            f"# Handoff Contract for `{pb_name}`",
            "",
            f"Observed **{count}** recurring multi-skill executions across: `{' -> '.join(chain)}`.",
            "",
        ]
        total_est = 0
        for step_num, sname in enumerate(chain, start=1):
            srow = skills_by_name.get(sname) or {}
            sdesc = " ".join(str(srow.get("description") or f"Execute `{sname}`").split())[:180]
            tok = int(srow.get("token_est") or 0)
            total_est += tok
            step_lines.append(f"{step_num}. Run **`{sname}`**: {sdesc}")
            handoff_lines.append(f"## Step {step_num}: `{sname}` (~{tok} tokens)")
            handoff_lines.append(f"- Objective: {sdesc}")
            if step_num > 1:
                handoff_lines.append(f"- Receives verified artifact/context from Step {step_num - 1} (`{chain[step_num - 2]}`).")
            if step_num < len(chain):
                handoff_lines.append(f"- Hands off structured output to Step {step_num + 1} (`{chain[step_num]}`).")
            handoff_lines.append("")

        pb_desc = (
            f"Use when executing the recurring multi-step workflow ({' -> '.join(chain[:3])}). "
            f"Do NOT use when only a single isolated step is needed."
        )
        if len(pb_desc) > 235:
            pb_desc = pb_desc[:230].rsplit(" ", 1)[0] + "."

        pb_md = (
            f"---\n"
            f"name: {pb_name}\n"
            f"semver: \"1.0.0\"\n"
            f"description: {json.dumps(pb_desc)}\n"
            f"---\n\n"
            f"# {pb_name.replace('-', ' ').title()} (Composite Playbook)\n\n"
            f"## When to Use\n"
            f"- Use when a task requires the chained workflow: {' -> '.join(f'`{s}`' for s in chain)} (observed {count}x in telemetry).\n"
            f"- Do NOT use when a single component skill suffices on its own.\n"
            f"- See [handoff contract](references/handoff-contract.md) for inter-step I/O boundaries.\n\n"
            f"## Ordered Workflow\n"
            + "\n".join(step_lines)
            + "\n\n"
            f"## Guardrails & Verification\n"
            f"- Verify each step's artifact contract before advancing to the next skill.\n"
            f"- Combined estimated budget across component skills: ~{total_est} tokens.\n"
        )
        handoff_md = "\n".join(handoff_lines).strip() + "\n"
        card_md = generate_skill_card_md(
            pb_md,
            skill_name=pb_name,
            semver="1.0.0",
            package_files=["SKILL.md", "references/handoff-contract.md", "SKILL_CARD.md", "CHANGELOG.md"],
        )
        changelog_md = append_changelog_text(
            "",
            skill_name=pb_name,
            semver_after="1.0.0",
            bump_type="minor",
            change_type="playbook_synthesis",
            summary=f"Synthesized composite playbook from recurring chain {' -> '.join(chain)} ({count} occurrences).",
        )

        pb_summary: Dict[str, Any] = {
            "playbook_skill": pb_name,
            "chain": list(chain),
            "occurrences": count,
            "combined_token_est": total_est,
        }

        if not dry_run:
            pkg_dir = stage_dir / "packages" / pb_name
            (pkg_dir / "references").mkdir(parents=True, exist_ok=True)
            (pkg_dir / "SKILL.md").write_text(pb_md, encoding="utf-8")
            (pkg_dir / "references" / "handoff-contract.md").write_text(handoff_md, encoding="utf-8")
            (pkg_dir / "SKILL_CARD.md").write_text(card_md, encoding="utf-8")
            (pkg_dir / "CHANGELOG.md").write_text(changelog_md, encoding="utf-8")
            pkg_sha, entry_sha, files_meta = compute_dir_digests(pkg_dir)
            pb_summary["package_sha256"] = pkg_sha
            pb_summary["staging_package_dir"] = str(pkg_dir)
            manifest_skills.append(
                {
                    "skill_name": pb_name,
                    "change_type": "playbook_synthesis",
                    "package_dir": f"packages/{pb_name}",
                    "proposed_file": f"packages/{pb_name}/SKILL.md",
                    "live_skill_path": str(cfg.vault_path / pb_name / "SKILL.md"),
                    "sha256": entry_sha,
                    "live_sha256": "",
                    "package_sha256": pkg_sha,
                    "semver_after": "1.0.0",
                    "bump_type": "minor",
                    "files": files_meta,
                    "provenance": {
                        "origin_type": "playbook_synthesis",
                        "license": "MIT",
                        "chain": list(chain),
                        "occurrences": count,
                    },
                    "requires_review": True,
                    "reason": f"Synthesized composite playbook for {' -> '.join(chain)} ({count}x observed).",
                }
            )

        staged_playbooks.append(pb_summary)

    if not dry_run and manifest_skills:
        stage_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema": "skillfoundry-staging",
            "schema_version": 2,
            "kind": "playbook_synthesis",
            "run_id": run_id,
            "created_at": time.time(),
            "skills": manifest_skills,
        }
        (stage_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "dry_run": dry_run,
        "min_occurrences": min_occurrences,
        "chains_detected": len(recurring),
        "staged_playbooks": staged_playbooks,
        "run_id": run_id if (not dry_run and manifest_skills) else None,
        "staging_dir": str(stage_dir) if (not dry_run and manifest_skills) else None,
    }


def run_cluster_and_playbook_consolidation(
    db: FoundryDB,
    store: V3Store,
    cfg: FoundryConfig,
    *,
    threshold: Optional[float] = None,
    min_chain_occurrences: int = 2,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run both overlap cluster router-hub consolidation and multi-skill playbook synthesis."""
    clusters = propose_cluster_consolidation(db, cfg, threshold=threshold, dry_run=dry_run)
    playbooks = synthesize_composite_playbooks(
        db,
        store,
        cfg,
        min_occurrences=min_chain_occurrences,
        dry_run=dry_run,
    )
    return {
        "dry_run": dry_run,
        "cluster_consolidation": clusters,
        "playbook_synthesis": playbooks,
    }
