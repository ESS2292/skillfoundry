"""Blind, isolated routing benchmark driver comparing original v2 vs upgraded v3 under equivalent conditions.

Strictly consumes blind exported request JSONL files ({id, intent, requirements, constraints}).
Never reads benchmark/cases.jsonl or acceptable_plans. Copies zero telemetry or outcome rows.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import sqlite3
import tempfile
import time
from typing import Any, Dict, List, Optional

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB, unpack_vector
from skillfoundry.ollama_client import OllamaClient
from skillfoundry.retrieval import find_skills
from skillfoundry.v3.migrate import backfill_v2_registry
from skillfoundry.v3.planner import execute_plan_v3
from skillfoundry.v3.store import V3Store


class NoModel:
    """Offline no-model client matching benchmark/replay_v2.py."""

    def embed(self, *args: Any, **kwargs: Any) -> List[float]:
        raise ConnectionError("Deliberate offline FTS5 profile")

    def chat(self, *args: Any, **kwargs: Any) -> str:
        raise AssertionError("Judge is disabled in offline FTS5 profile")


def get_process_memory_mb() -> Dict[str, float]:
    """Read current RSS and peak RSS on Windows (psapi) or Linux/macOS (resource.getrusage)."""
    import os
    import sys

    if os.name == "nt":
        try:
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            hproc = k32.GetCurrentProcess()
            fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            fn.restype = wintypes.BOOL
            ok = fn(hproc, ctypes.byref(pmc), pmc.cb)
            if ok:
                return {
                    "rss_mb": round(pmc.WorkingSetSize / (1024 * 1024), 2),
                    "peak_rss_mb": round(pmc.PeakWorkingSetSize / (1024 * 1024), 2),
                }
        except Exception:
            pass
    else:
        try:
            import resource

            ru = resource.getrusage(resource.RUSAGE_SELF)
            divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
            peak_mb = round(float(ru.ru_maxrss) / divisor, 2)
            return {"rss_mb": peak_mb, "peak_rss_mb": peak_mb}
        except Exception:
            pass
    return {"rss_mb": 0.0, "peak_rss_mb": 0.0}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, required=True, help="Read-only source foundry.db")
    ap.add_argument("--catalog", type=Path, required=True, help="benchmark/catalog.json for exact catalog check")
    ap.add_argument("--requests", type=Path, required=True, help="Blind exported requests JSONL")
    ap.add_argument("--output", type=Path, required=True, help="New output predictions JSONL")
    ap.add_argument(
        "--profile",
        choices=["v2-fts5", "v2-hybrid", "v3-fts5", "v3-hybrid", "v3-hybrid-judge"],
        required=True,
    )
    ap.add_argument(
        "--use-readonly-paths",
        action="store_true",
        help="Allow backfill_v2_registry to parse section headings read-only from SKILL.md for progressive section sizing",
    )
    ap.add_argument("--stats-out", type=Path, default=None, help="Optional JSON file for memory and wall-time stats")
    args = ap.parse_args(argv)

    catalog = json.loads(args.catalog.read_text(encoding="utf-8-sig"))
    expected = {r["name"]: (r["version"], r["content_hash"]) for r in catalog}
    use_embeddings = args.profile in ("v2-hybrid", "v3-hybrid", "v3-hybrid-judge")
    use_judge = args.profile == "v3-hybrid-judge"

    with tempfile.TemporaryDirectory(prefix="sf_bench_", ignore_cleanup_errors=True) as tmp_dir:
        folder = Path(tmp_dir)
        db_file = folder / "bench_foundry.db"
        cfg = FoundryConfig(
            home_dir=str(folder),
            skill_roots=[],
            db_path=str(db_file),
            discovery_enabled=False,
            judge_enabled=use_judge,
            embed_keep_alive="5m",
            judge_keep_alive="2m",
            v3={"enabled": True, "mode": "active", "cache": False},
            **{k + "_dir": str(folder / k) for k in ("vault", "staging", "quarantine", "backups", "pre_archive", "pinned_core")},
        )
        db = FoundryDB(db_file)

        with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as source:
            source.execute("PRAGMA query_only=ON")
            source.row_factory = sqlite3.Row
            rows = list(
                source.execute(
                    "SELECT name, canonical_path, content_hash, description, skill_card, role, tags, token_est, embedding, dim, version "
                    "FROM skills ORDER BY name"
                )
            )
            actual = {r["name"]: (r["version"], r["content_hash"]) for r in rows}
            if actual != expected:
                raise ValueError(f"Catalog mismatch: expected {len(expected)} skills, got {len(actual)}")

            for r in rows:
                emb_vec = unpack_vector(r["embedding"], int(r["dim"] or 0)) if use_embeddings else None
                cpath = str(r["canonical_path"]) if args.use_readonly_paths else "unused"
                db.upsert_skill(
                    name=r["name"],
                    canonical_path=cpath,
                    root_index=0,
                    content_hash=r["content_hash"],
                    description=r["description"],
                    skill_card=r["skill_card"],
                    role=r["role"],
                    tags=r["tags"],
                    token_est=int(r["token_est"]),
                    embedding=emb_vec,
                    lint_findings=[],
                    version=int(r["version"]),
                )

        store: Optional[V3Store] = None
        if args.profile.startswith("v3-"):
            backfill_v2_registry(db, cfg)
            store = V3Store(db_file)

        client: Any = OllamaClient(cfg) if use_embeddings else NoModel()
        if use_embeddings:
            # Warm up single embedding connection so cold model-load spike doesn't skew trial 1
            client.embed("warmup query", model=cfg.embed_model, keep_alive="5m")

        mem_before = get_process_memory_mb()
        t_wall_start = time.perf_counter()
        trial_count = 0

        with args.output.open("x", encoding="utf-8", newline="\n") as dst:
            for line in args.requests.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if set(r) != {"id", "intent", "constraints", "requirements"}:
                    raise ValueError("Benchmark input must be a blind request export")

                trial_count += 1
                # Isolate each trial completely (no cross-trial history or cache leakage)
                with db._connect() as conn:
                    conn.execute("DELETE FROM suggest_log")
                    conn.execute("DELETE FROM query_log")
                if store is not None:
                    with store._connect() as sconn:
                        sconn.execute("DELETE FROM sf3_items")
                        sconn.execute("DELETE FROM sf3_decisions")
                        sconn.execute("DELETE FROM sf3_cache")

                if args.profile.startswith("v2-"):
                    start = time.perf_counter()
                    f = find_skills(db, client, cfg, r["intent"], k=5, use_judge=False)
                    elapsed = (time.perf_counter() - start) * 1000.0
                    choice = [f.suggested_skill] if f.suggested_skill else []
                    estimate = sum(int(c["token_est"]) for c in f.candidates if c["name"] in choice)
                    pred = {
                        "id": r["id"],
                        "action": "select" if choice else "abstain",
                        "skills": choice,
                        "top3": [c["name"] for c in f.candidates[:3]],
                        "elapsed_ms": round(elapsed, 3),
                        "skill_tokens": int(estimate),
                    }
                else:
                    assert store is not None
                    cons = r["constraints"] or {}
                    structured_reqs = [
                        {"id": f"r{idx + 1}", "text": str(txt), "required": True, "needs": [], "artifacts": []}
                        for idx, txt in enumerate(r["requirements"] or [])
                        if str(txt).strip()
                    ]
                    params = {
                        "request_id": f"bench-{r['id']}",
                        "workspace": "bench-ws",
                        "harness": "antigravity",
                        "model": "gemma4:e2b",
                        "intent": r["intent"],
                        "requirements": structured_reqs,
                        "allowed_tools": list(cons.get("allowed_tools") or []),
                        "denied_tools": list(cons.get("denied_tools") or []),
                        "offline": bool(cons.get("offline", True)),
                        "allow_discover": bool(cons.get("allow_discover", False)),
                        "allow_create": bool(cons.get("allow_create", False)),
                        "token_budget": int(cons.get("token_budget", 8000)),
                        "max_skills": int(cons.get("max_skills", 3)),
                    }
                    start = time.perf_counter()
                    resp = execute_plan_v3(db, store, client, cfg, params, use_judge=use_judge)
                    elapsed = (time.perf_counter() - start) * 1000.0
                    pdata = resp["data"]
                    act = str(pdata["action"])
                    plan_skills = [str(step["skill"]) for step in pdata["plan"]]
                    if act == "pending":
                        act = "abstain"
                        plan_skills = []
                    pred = {
                        "id": r["id"],
                        "action": act,
                        "skills": plan_skills,
                        "top3": list(pdata["top3"])[:3],
                        "elapsed_ms": round(elapsed, 3),
                        "skill_tokens": int(pdata["estimated_tokens"]),
                    }
                dst.write(json.dumps(pred, ensure_ascii=False) + "\n")

        wall_s = round(time.perf_counter() - t_wall_start, 3)
        mem_after = get_process_memory_mb()

        # Release Ollama VRAM immediately on exit to protect 16 GB RAM / RX 580 budget
        if use_embeddings and isinstance(client, OllamaClient):
            try:
                client.embed("unload", model=cfg.embed_model, keep_alive="0")
            except Exception:
                pass

        if args.stats_out:
            args.stats_out.write_text(
                json.dumps(
                    {
                        "profile": args.profile,
                        "use_readonly_paths": bool(args.use_readonly_paths),
                        "trials": trial_count,
                        "wall_seconds": wall_s,
                        "memory_before_mb": mem_before,
                        "memory_after_mb": mem_after,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
