"""Hybrid retrieval (Ollama dense + SQLite FTS5 RRF), role-aware MMR, smart recency, and judging."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.judge import ChatClient, JudgeResult, judge_candidates


class RetrievalClient(ChatClient, Protocol):
    def embed(
        self, text: str, *, model: Optional[str] = None, keep_alive: Optional[str] = None
    ) -> List[float]: ...


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _bayesian_adjustment(outcomes: Dict[str, int], cfg: FoundryConfig) -> float:
    worked = outcomes.get("worked", 0)
    failed = outcomes.get("used_and_failed", 0)
    wrong = outcomes.get("wrong_match", 0)
    total = worked + failed + wrong
    if total < cfg.bayesian_min_samples:
        return 0.0
    # Smoothed Beta(2, 2) win rate centered at 0.5
    win_rate = (worked + 2.0) / (total + 4.0)
    # Extra penalty for repeated wrong_match
    wrong_rate = wrong / total
    delta = (win_rate - 0.5) * 2.0 * cfg.bayesian_max_boost - (wrong_rate * 0.03)
    return max(-cfg.bayesian_max_boost, min(cfg.bayesian_max_boost, delta))


def _project_affinity_bonus(skill: Dict[str, Any], signals: Sequence[str]) -> float:
    if not signals:
        return 0.0
    haystack = f"{skill['name']} {skill['tags']} {skill['description']}".lower()
    hits = sum(1 for s in signals if s.strip() and s.strip().lower() in haystack)
    return min(0.06, hits * 0.025)


def _mmr_select(
    pool: List[Dict[str, Any]],
    k: int,
    mmr_lambda: float,
    *,
    role_diversity: bool = True,
) -> List[Dict[str, Any]]:
    if len(pool) <= k:
        return list(pool)

    selected: List[Dict[str, Any]] = []
    remaining = list(pool)

    # Always keep the strongest #1 candidate first
    remaining.sort(key=lambda x: x["adjusted_score"], reverse=True)
    selected.append(remaining.pop(0))

    while len(selected) < k and remaining:
        best_idx = 0
        best_val = -1e9
        selected_roles = {s["role"] for s in selected}

        for idx, cand in enumerate(remaining):
            rel = cand["adjusted_score"]
            max_sim = 0.0
            cvec = cand.get("embedding_vec") or []
            if cvec:
                for sel in selected:
                    svec = sel.get("embedding_vec") or []
                    if svec:
                        sim = cosine_similarity(cvec, svec)
                        if sim > max_sim:
                            max_sim = sim
            val = mmr_lambda * rel - (1.0 - mmr_lambda) * max_sim
            # Gentle bonus for picking complementary role (e.g., domain + workflow)
            if role_diversity and cand["role"] not in selected_roles:
                val += 0.02
            if val > best_val:
                best_val = val
                best_idx = idx
        selected.append(remaining.pop(best_idx))

    return selected


def _check_pre_archive_room(
    db: FoundryDB,
    query_vec: Optional[List[float]],
    cfg: FoundryConfig,
) -> Optional[Dict[str, Any]]:
    if not query_vec:
        return None
    room = db.list_pre_archive_skills()
    if not room:
        return None
    best_name: Optional[str] = None
    best_sim = 0.0
    for item in room:
        vec = item.get("embedding_vec") or []
        if not vec:
            continue
        sim = cosine_similarity(query_vec, vec)
        if sim > best_sim:
            best_sim = sim
            best_name = item["name"]
    if best_name and best_sim >= cfg.room_match_threshold:
        return {"name": best_name, "similarity": round(best_sim, 3)}
    return None


@dataclass
class FindResult:
    query_id: int
    intent: str
    retrieval_mode: str
    judged: bool
    judge_skipped_reason: Optional[str]
    judge_error: Optional[str]
    suggest: str
    suggested_skill: Optional[str]
    candidates: List[Dict[str, Any]]
    room_match: Optional[Dict[str, Any]] = None
    unreported_from_last_task: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "intent": self.intent,
            "retrieval_mode": self.retrieval_mode,
            "judged": self.judged,
            "judge_skipped_reason": self.judge_skipped_reason,
            "judge_error": self.judge_error,
            "suggest": self.suggest,
            "suggested_skill": self.suggested_skill,
            "candidates": self.candidates,
            "room_match": self.room_match,
            "unreported_from_last_task": self.unreported_from_last_task,
        }


def find_skills(
    db: FoundryDB,
    client: RetrievalClient,
    cfg: FoundryConfig,
    intent: str,
    *,
    k: int = 5,
    project_signals: Optional[List[str]] = None,
    use_judge: bool = True,
) -> FindResult:
    """Hybrid RRF + role-aware MMR + smart recency + confidence-gated gemma4:e2b judge."""
    skills = db.list_all_skills(include_embeddings=True)
    if not skills:
        raise RuntimeError("Index is empty. Run `skillfoundry reindex` or `foundry_reindex` first.")

    signals = [s.strip() for s in (project_signals or []) if s and s.strip()]
    query_vec: Optional[List[float]] = None
    retrieval_mode = "hybrid_rrf"
    try:
        query_vec = client.embed(intent, model=cfg.embed_model, keep_alive=cfg.embed_keep_alive)
    except Exception:
        retrieval_mode = "fts5_only_fallback"

    # Dense similarity ranking
    dense_scores: Dict[str, float] = {}
    if query_vec:
        for s in skills:
            vec = s.get("embedding_vec") or []
            dense_scores[s["name"]] = cosine_similarity(query_vec, vec) if vec else 0.0
    dense_ranked = sorted(dense_scores.keys(), key=lambda n: dense_scores[n], reverse=True)
    dense_rank_map = {n: idx for idx, n in enumerate(dense_ranked, start=1)}

    # BM25 FTS5 ranking
    fts_hits = db.fts_search(intent, limit=max(30, k * 6))
    fts_rank_map = {name: idx for idx, (name, _) in enumerate(fts_hits, start=1)}
    fts_score_map = {name: score for name, score in fts_hits}

    recency_counts = db.get_recent_recency_penalties(window=cfg.recency_window)
    outcomes_by_skill = db.get_current_version_outcomes()

    # Build fused candidate pool (top 30 union of dense + FTS)
    candidate_names = set(dense_ranked[:30]) | set(fts_rank_map.keys())
    if not candidate_names:
        candidate_names = {s["name"] for s in skills[: min(20, len(skills))]}

    by_name = {s["name"]: s for s in skills}
    pool: List[Dict[str, Any]] = []
    rrf_k = 60.0

    # Determine raw top-1 so we never hold back the absolute closest match via recency decay
    raw_top_name = dense_ranked[0] if dense_ranked else (fts_hits[0][0] if fts_hits else "")

    for name in candidate_names:
        s = by_name[name]
        d_rank = dense_rank_map.get(name, 200)
        f_rank = fts_rank_map.get(name, 200)
        cos = dense_scores.get(name, 0.0)
        bm25 = fts_score_map.get(name, 0.0)

        if query_vec:
            rrf = (1.0 / (rrf_k + d_rank)) + (0.85 / (rrf_k + f_rank))
            # Scale RRF into comparable 0..1 relevance blended with cosine
            base_rel = 0.65 * max(0.0, cos) + 0.35 * min(1.0, rrf * 32.0)
        else:
            rrf = 1.0 / (rrf_k + f_rank)
            base_rel = min(1.0, rrf * 50.0) if name in fts_rank_map else 0.0

        rec_count = recency_counts.get(name, 0)
        rec_pen = 0.0 if name == raw_top_name else min(0.35, rec_count * cfg.recency_penalty)
        outcomes = outcomes_by_skill.get(name, {"worked": 0, "wrong_match": 0, "used_and_failed": 0})
        bayes = _bayesian_adjustment(outcomes, cfg)
        proj_bonus = _project_affinity_bonus(s, signals)

        adjusted = base_rel + bayes + proj_bonus - rec_pen
        pool.append(
            {
                "name": name,
                "role": s["role"],
                "description": s["description"],
                "token_est": int(s["token_est"]),
                "cosine_score": round(cos, 4),
                "bm25_score": round(bm25, 4),
                "rrf_score": round(rrf, 5),
                "adjusted_score": round(adjusted, 4),
                "outcomes": outcomes,
                "embedding_vec": s.get("embedding_vec") or [],
            }
        )

    shortlist = _mmr_select(pool, k=k, mmr_lambda=cfg.mmr_lambda_find, role_diversity=True)

    # Confidence-gated reasoning judge (gemma4:e2b, keep_alive=0)
    top1_cos = shortlist[0]["cosine_score"] if shortlist else 0.0
    top2_cos = shortlist[1]["cosine_score"] if len(shortlist) > 1 else 0.0
    margin = top1_cos - top2_cos

    judge_res = JudgeResult(used=False)
    if use_judge and cfg.judge_enabled and shortlist:
        if (
            query_vec is not None
            and top1_cos >= cfg.judge_skip_min_cosine
            and margin >= cfg.judge_skip_min_margin
        ):
            judge_res = JudgeResult(used=False, skipped_reason="high_confidence_fast_path")
        else:
            judge_res = judge_candidates(client, cfg, intent, shortlist)
            if judge_res.used and judge_res.evaluations:
                for item in shortlist:
                    ev = judge_res.evaluations.get(item["name"])
                    if ev:
                        item["judge_fit"] = ev.fit
                        item["why"] = ev.why
                        item["why_not"] = ev.why_not
                shortlist.sort(
                    key=lambda x: (
                        x.get("judge_fit", 0.0),
                        x["adjusted_score"],
                    ),
                    reverse=True,
                )
    elif not use_judge or not cfg.judge_enabled:
        judge_res = JudgeResult(used=False, skipped_reason="judge_disabled")

    # Strip internal vector blobs before returning JSON
    clean_candidates: List[Dict[str, Any]] = []
    for item in shortlist:
        clean = {k_: v_ for k_, v_ in item.items() if k_ != "embedding_vec"}
        clean_candidates.append(clean)

    # Determine final suggest line
    suggested_skill: Optional[str] = None
    no_fit = False
    if judge_res.used:
        if judge_res.pick:
            suggested_skill = judge_res.pick
            suggest_line = f"Use `{suggested_skill}` — {judge_res.reason}" if judge_res.reason else f"Use `{suggested_skill}`"
        else:
            no_fit = True
            suggest_line = f"No skill fits, carry on. ({judge_res.reason})" if judge_res.reason else "No skill fits, carry on."
    else:
        if clean_candidates and (
            (query_vec is not None and clean_candidates[0]["cosine_score"] >= 0.55)
            or (query_vec is None and clean_candidates[0]["bm25_score"] > 0.0)
        ):
            suggested_skill = clean_candidates[0]["name"]
            suggest_line = f"Use `{suggested_skill}` (fast-path match; score={clean_candidates[0]['cosine_score']})"
        else:
            no_fit = True
            suggest_line = "No skill fits, carry on."

    room_match = _check_pre_archive_room(db, query_vec, cfg) if no_fit else None
    unreported = db.get_unreported_fetches(limit=3)

    qid = db.log_query_and_suggestions(
        mode="find",
        intent=intent,
        project_signals=signals,
        top_score=float(clean_candidates[0]["adjusted_score"]) if clean_candidates else 0.0,
        judged=judge_res.used,
        suggested_skill=suggested_skill,
        no_fit=no_fit,
        room_match=room_match["name"] if room_match else None,
        suggestions=clean_candidates,
    )

    return FindResult(
        query_id=qid,
        intent=intent,
        retrieval_mode=retrieval_mode,
        judged=judge_res.used,
        judge_skipped_reason=judge_res.skipped_reason,
        judge_error=judge_res.error,
        suggest=suggest_line,
        suggested_skill=suggested_skill,
        candidates=clean_candidates,
        room_match=room_match,
        unreported_from_last_task=unreported,
    )


def brainstorm_skills(
    db: FoundryDB,
    client: RetrievalClient,
    cfg: FoundryConfig,
    intent: str,
    *,
    k: int = 6,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Wide diverse sweep (MMR lambda=0.45) + 2 random wildcards from outside the top pool."""
    skills = db.list_all_skills(include_embeddings=True)
    if not skills:
        raise RuntimeError("Index is empty. Run `skillfoundry reindex` first.")

    query_vec: Optional[List[float]] = None
    try:
        query_vec = client.embed(intent, model=cfg.embed_model, keep_alive=cfg.embed_keep_alive)
    except Exception:
        query_vec = None

    fts_rank_map = {n: idx for idx, (n, _) in enumerate(db.fts_search(intent, limit=40), start=1)}

    pool: List[Dict[str, Any]] = []
    for s in skills:
        cos = cosine_similarity(query_vec, s.get("embedding_vec") or []) if query_vec else 0.0
        f_bonus = 0.25 / (1.0 + fts_rank_map[s["name"]]) if s["name"] in fts_rank_map else 0.0
        pool.append(
            {
                "name": s["name"],
                "role": s["role"],
                "description": s["description"],
                "token_est": int(s["token_est"]),
                "cosine_score": round(cos, 4),
                "rrf_score": round(cos + f_bonus, 4),
                "adjusted_score": round(cos + f_bonus, 4),
                "embedding_vec": s.get("embedding_vec") or [],
                "wildcard": False,
            }
        )

    pool.sort(key=lambda x: x["adjusted_score"], reverse=True)
    core_k = max(1, k - 2)
    selected = _mmr_select(pool[:40], k=core_k, mmr_lambda=cfg.mmr_lambda_brainstorm, role_diversity=True)
    selected_names = {s["name"] for s in selected}

    # Add up to 2 random wildcards outside the top relevant set (not logged to suggest_log)
    outside = [s for s in pool[core_k * 2 :] if s["name"] not in selected_names]
    if len(outside) < 2:
        outside = [s for s in pool if s["name"] not in selected_names]
    rng = random.Random(seed)
    wildcards = rng.sample(outside, min(2, len(outside))) if outside else []
    for w in wildcards:
        w["wildcard"] = True

    combined = []
    for item in selected + wildcards:
        combined.append({k_: v_ for k_, v_ in item.items() if k_ != "embedding_vec"})

    qid = db.log_query_and_suggestions(
        mode="brainstorm",
        intent=intent,
        project_signals=[],
        top_score=float(combined[0]["adjusted_score"]) if combined else 0.0,
        judged=False,
        suggested_skill=None,
        no_fit=False,
        room_match=None,
        suggestions=combined,
    )
    return {"query_id": qid, "intent": intent, "candidates": combined}
