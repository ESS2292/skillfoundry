"""Day-1 static auditor (duplicates, cosine overlap clusters, security/YAML lint) + 5-queue behavioral triage."""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB


@dataclass
class AuditReport:
    generated_at: float
    summary: Dict[str, Any]
    exact_duplicates: List[Dict[str, str]] = field(default_factory=list)
    semantic_overlap_clusters: List[Dict[str, Any]] = field(default_factory=list)
    lint_alerts: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    trigger_tuning_queue: List[Dict[str, Any]] = field(default_factory=list)
    forge_queue: List[Dict[str, Any]] = field(default_factory=list)
    cold_skills: List[Dict[str, Any]] = field(default_factory=list)
    gap_clusters: List[Dict[str, Any]] = field(default_factory=list)
    room_misses: List[Dict[str, Any]] = field(default_factory=list)
    pareto_core_candidates: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _find_semantic_clusters(
    skills: List[Dict[str, Any]],
    threshold: float,
    max_clusters: int = 60,
) -> List[Dict[str, Any]]:
    """Fast vectorized pairwise cosine clustering using NumPy + Union-Find."""
    embedded = [s for s in skills if s.get("embedding_vec")]
    if len(embedded) < 2:
        return []

    # Group by dimension just in case mixed dims exist
    dim = len(embedded[0]["embedding_vec"])
    embedded = [s for s in embedded if len(s["embedding_vec"]) == dim]
    if len(embedded) < 2:
        return []

    mat = np.asarray([s["embedding_vec"] for s in embedded], dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms
    sim = mat @ mat.T
    np.fill_diagonal(sim, 0.0)

    n = len(embedded)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pairs = np.argwhere(np.triu(sim, k=1) >= threshold)
    if len(pairs) == 0:
        return []

    pair_scores: Dict[int, float] = {}
    for i, j in pairs:
        ii, jj = int(i), int(j)
        union(ii, jj)

    groups: Dict[int, List[int]] = {}
    for idx in range(n):
        root = find(idx)
        groups.setdefault(root, []).append(idx)

    clusters: List[Dict[str, Any]] = []
    for members in groups.values():
        if len(members) < 2:
            continue
        sub = sim[np.ix_(members, members)]
        max_sim = float(np.max(sub))
        names = sorted(embedded[m]["name"] for m in members)
        clusters.append(
            {
                "skills": names,
                "size": len(names),
                "max_cosine": round(max_sim, 4),
            }
        )

    clusters.sort(key=lambda c: (-c["max_cosine"], -c["size"], c["skills"][0]))
    return clusters[:max_clusters]


def _cluster_gap_intents(intents: List[str], max_clusters: int = 15) -> List[Dict[str, Any]]:
    if not intents:
        return []
    stop = {"the", "and", "for", "with", "that", "this", "from", "into", "how", "help", "need", "want"}

    def tok_set(s: str) -> set[str]:
        return {t for t in re.findall(r"[a-z0-9]{3,}", s.lower()) if t not in stop}

    clusters: List[Tuple[set[str], List[str]]] = []
    for intent in intents:
        ts = tok_set(intent)
        placed = False
        for c_toks, c_items in clusters:
            if ts and c_toks:
                inter = len(ts & c_toks)
                union = len(ts | c_toks)
                if union > 0 and (inter / union) >= 0.30:
                    c_items.append(intent)
                    c_toks.update(ts)
                    placed = True
                    break
        if not placed:
            clusters.append((set(ts), [intent]))

    out = [
        {"count": len(items), "sample_intents": items[:4], "keywords": sorted(toks)[:8]}
        for toks, items in clusters
    ]
    out.sort(key=lambda c: (-c["count"], c["sample_intents"][0]))
    return out[:max_clusters]


def run_audit(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    include_clusters: bool = True,
) -> AuditReport:
    """Compute Day-1 static hygiene + 5-queue behavioral audit from SQLite."""
    now = time.time()
    skills = db.list_all_skills(include_embeddings=include_clusters)
    summary = db.get_summary_stats()
    exact_dupes = db.get_duplicates_snapshot()

    # 1. Lint alerts grouped by severity
    lint_alerts: Dict[str, List[Dict[str, Any]]] = {"high": [], "warning": [], "info": []}
    for s in skills:
        for finding in s.get("lint_findings") or []:
            sev = finding.get("severity", "info")
            lint_alerts.setdefault(sev, []).append(
                {
                    "skill": s["name"],
                    "code": finding.get("code", "unknown"),
                    "detail": finding.get("detail", ""),
                    "path": s["canonical_path"],
                }
            )

    # 2. Semantic overlap clusters
    clusters = (
        _find_semantic_clusters(skills, threshold=cfg.duplicate_cosine_threshold)
        if include_clusters
        else []
    )

    # 3. Behavioral stats (suggests, fetches, current-version outcomes)
    outcomes = db.get_current_version_outcomes()
    with db._connect() as conn:
        suggest_counts = {
            str(r["skill_name"]): (int(r["cnt"]), float(r["last_ts"]))
            for r in conn.execute(
                "SELECT skill_name, COUNT(*) AS cnt, MAX(ts) AS last_ts FROM suggest_log GROUP BY skill_name"
            ).fetchall()
        }
        fetch_counts = {
            str(r["skill_name"]): int(r["cnt"])
            for r in conn.execute(
                "SELECT skill_name, COUNT(*) AS cnt FROM fetch_log GROUP BY skill_name"
            ).fetchall()
        }
        no_fit_rows = conn.execute(
            "SELECT intent, room_match, ts FROM query_log WHERE no_fit = 1 ORDER BY ts DESC LIMIT 100"
        ).fetchall()

    trigger_queue: List[Dict[str, Any]] = []
    forge_queue: List[Dict[str, Any]] = []
    cold_skills: List[Dict[str, Any]] = []
    pareto_candidates: List[Dict[str, Any]] = []

    cold_cutoff = now - (cfg.cold_skill_days * 86400.0)

    for s in skills:
        name = s["name"]
        oc = outcomes.get(name, {"worked": 0, "wrong_match": 0, "used_and_failed": 0})
        worked = oc["worked"]
        wrong = oc["wrong_match"]
        failed = oc["used_and_failed"]
        total_oc = worked + wrong + failed
        s_cnt, s_last = suggest_counts.get(name, (0, 0.0))
        f_cnt = fetch_counts.get(name, 0)

        # Trigger-Tuning Queue: high wrong_match OR suggested >=5 times & never fetched
        wrong_rate = (wrong / total_oc) if total_oc > 0 else 0.0
        if (wrong >= cfg.wrong_match_min_count and wrong_rate >= cfg.wrong_match_min_rate) or (
            s_cnt >= 5 and f_cnt == 0
        ):
            reason = (
                f"wrong_match={wrong}/{total_oc} ({wrong_rate:.0%})"
                if wrong >= cfg.wrong_match_min_count
                else f"suggested {s_cnt}x, fetched 0x (ignored trigger)"
            )
            trigger_queue.append(
                {
                    "skill": name,
                    "wrong_match": wrong,
                    "suggested": s_cnt,
                    "fetched": f_cnt,
                    "reason": reason,
                }
            )

        # Forge Queue (Tier 2 SkillOpt-Sleep): ROI-prioritized genuine execution failures
        if failed >= cfg.min_failures_for_sleep:
            exec_total = worked + failed
            fail_rate = failed / max(1, exec_total)
            recency_w = 1.0 if s_last >= (now - 14 * 86400.0) else 0.6
            impact = round(exec_total * fail_rate * recency_w, 3)
            anchors = len(db.get_golden_anchors(name))
            forge_queue.append(
                {
                    "skill": name,
                    "used_and_failed": failed,
                    "worked": worked,
                    "failure_rate": round(fail_rate, 3),
                    "impact_score": impact,
                    "golden_anchors": anchors,
                }
            )

        # Cold / Pre-Archive candidates
        if s_cnt == 0 or s_last < cold_cutoff:
            cold_skills.append(
                {
                    "skill": name,
                    "suggested_ever": s_cnt,
                    "token_est": int(s["token_est"]),
                }
            )

        # Pareto Core candidates (frequently worked with strong win rate)
        if worked >= 3 and (worked / max(1, worked + failed)) >= 0.70:
            pareto_candidates.append(
                {
                    "skill": name,
                    "worked": worked,
                    "used_and_failed": failed,
                    "win_rate": round(worked / max(1, worked + failed), 3),
                }
            )

    trigger_queue.sort(key=lambda x: (-x["wrong_match"], -x["suggested"], x["skill"]))
    forge_queue.sort(key=lambda x: (-x["impact_score"], -x["used_and_failed"], x["skill"]))
    pareto_candidates.sort(key=lambda x: (-x["worked"], -x["win_rate"], x["skill"]))

    gap_intents = [str(r["intent"]) for r in no_fit_rows]
    gap_clusters = _cluster_gap_intents(gap_intents)
    room_misses = [
        {"intent": str(r["intent"]), "pre_archive_skill": str(r["room_match"])}
        for r in no_fit_rows
        if r["room_match"]
    ]

    return AuditReport(
        generated_at=now,
        summary=summary,
        exact_duplicates=exact_dupes,
        semantic_overlap_clusters=clusters,
        lint_alerts=lint_alerts,
        trigger_tuning_queue=trigger_queue,
        forge_queue=forge_queue,
        cold_skills=cold_skills,
        gap_clusters=gap_clusters,
        room_misses=room_misses,
        pareto_core_candidates=pareto_candidates,
    )


def render_audit_markdown(report: AuditReport, *, max_list: int = 20) -> str:
    s = report.summary
    lines = [
        "# SkillFoundry Audit Report",
        "",
        "## Overview",
        f"- **Indexed canonical skills:** {s['skills_indexed']}",
        f"- **Exact cross-root duplicates:** {len(report.exact_duplicates)}",
        f"- **Semantic overlap clusters:** {len(report.semantic_overlap_clusters)}",
        f"- **Pre-archive room skills:** {s['pre_archive_skills']}",
        f"- **Queries served:** {s['queries_total']} (find: {s['find_queries']})",
        f"- **Outcomes:** worked={s['outcomes']['worked']}, wrong_match={s['outcomes']['wrong_match']}, used_and_failed={s['outcomes']['used_and_failed']}",
        "",
    ]

    high_lint = report.lint_alerts.get("high", [])
    warn_lint = report.lint_alerts.get("warning", [])
    info_lint = report.lint_alerts.get("info", [])
    lines.append("## 1. Security & Hygiene Lint")
    lines.append(f"- High alerts (injection/control chars): **{len(high_lint)}**")
    for item in high_lint[:max_list]:
        lines.append(f"  - `{item['skill']}` [{item['code']}]: {item['detail']}")
    lines.append(f"- Warnings (YAML/missing description): **{len(warn_lint)}**")
    for item in warn_lint[:10]:
        lines.append(f"  - `{item['skill']}` [{item['code']}]: {item['detail']}")
    lines.append(f"- Oversized skills (>4k tokens): **{len(info_lint)}**")
    lines.append("")

    lines.append("## 2. Exact Duplicates & Semantic Overlaps")
    lines.append(f"- **Exact duplicates across roots:** {len(report.exact_duplicates)} (primary root kept canonical)")
    for d in report.exact_duplicates[:10]:
        lines.append(f"  - `{d['skill_name']}`: kept `{d['canonical_path']}` (dupe: `{d['duplicate_path']}`)")
    if len(report.exact_duplicates) > 10:
        lines.append(f"  - *...and {len(report.exact_duplicates) - 10} more exact duplicates*")
    lines.append(f"- **Semantic overlap clusters (cosine >= threshold):** {len(report.semantic_overlap_clusters)}")
    for c in report.semantic_overlap_clusters[:max_list]:
        joined = ", ".join(f"`{n}`" for n in c["skills"])
        lines.append(f"  - (cos={c['max_cosine']}) {joined}")
    lines.append("")

    lines.append("## 3. Trigger-Tuning Queue (Tier 1 — Free Local Description Surgery)")
    if not report.trigger_tuning_queue:
        lines.append("- None yet.")
    else:
        for item in report.trigger_tuning_queue[:max_list]:
            lines.append(f"- `{item['skill']}` — {item['reason']}")
    lines.append("")

    lines.append("## 4. Forge Queue (Tier 2 — SkillOpt-Sleep Candidates, ROI-Sorted)")
    if not report.forge_queue:
        lines.append("- None yet (skills enter once `used_and_failed >= min_failures_for_sleep`).")
    else:
        for item in report.forge_queue[:max_list]:
            lines.append(
                f"- `{item['skill']}` — impact={item['impact_score']}, failed={item['used_and_failed']}, "
                f"worked={item['worked']}, golden_anchors={item['golden_anchors']}"
            )
    lines.append("")

    lines.append("## 5. Skill Gaps, Cold Skills & Pre-Archive Room")
    lines.append(f"- **Cold / never-surfaced skills:** {len(report.cold_skills)}")
    if report.room_misses:
        lines.append(f"- **Pre-archive misses (consider restoring):** {len(report.room_misses)}")
        for rm in report.room_misses[:10]:
            lines.append(f"  - `{rm['pre_archive_skill']}` matched no-fit intent: \"{rm['intent']}\"")
    if report.gap_clusters:
        lines.append("- **Unmatched intent clusters (new skill candidates):**")
        for g in report.gap_clusters[:10]:
            lines.append(f"  - ({g['count']}x) {', '.join(g['keywords'][:5])} — e.g. \"{g['sample_intents'][0]}\"")
    if report.pareto_core_candidates:
        lines.append("")
        lines.append("## Recommended Pinned Core (Pareto Winners)")
        for p in report.pareto_core_candidates[:12]:
            lines.append(f"- `{p['skill']}` (worked={p['worked']}, win_rate={p['win_rate']:.0%})")

    return "\n".join(lines) + "\n"
