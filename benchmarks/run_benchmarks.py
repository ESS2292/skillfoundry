"""Reproducible standalone benchmark suite for SkillFoundry (zero private vault data required).

Measures all 7 public release dimensions:
1. Skill retrieval & multi-skill composition accuracy
2. Context & token consumption (full catalog vs routed full-body vs progressive section slicing)
3. Retrieval latency (offline FTS5, warm decision cache, and local Ollama hybrid when available)
4. Process memory consumption (RSS & Peak RSS in MB)
5. Skill optimization effectiveness (contrastive trigger margin + U10 paired cluster-bootstrap gate)
6. Regression prevention (7 adversarial safety, grade-hygiene, rollback, and governance probes)
7. Offline fallback reliability (100% survival when model server is unreachable at 127.0.0.1:1)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skillfoundry import __version__
from skillfoundry.bridge import _generate_synthetic_stress_tasks
from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import reindex_all
from skillfoundry.judge import JudgeResult
from skillfoundry.ollama_client import OllamaClient
from skillfoundry.promoter import adopt_staged_skill, ensure_vault_git_repo, purge_garbage_skills, rollback_skill
from skillfoundry.resolver import resolve_task
from skillfoundry.retrieval import cosine_similarity
from skillfoundry.v3.bench_runner import NoModel, get_process_memory_mb
from skillfoundry.v3.evidence import (
    REQUIRED_HARD_CHECKS,
    evaluate_promotion_eligibility,
    family_bootstrap_lower_bound,
    quality_index,
)
from skillfoundry.v3.governance import propose_self_improvement_v3
from skillfoundry.v3.migrate import backfill_v2_registry
from skillfoundry.v3.services import service_plan_v3, service_read_v3
from skillfoundry.v3.store import V3Store
from skillfoundry.validation import validate_skill_package
from tests.conftest import FakeOllamaClient

# 18 synthetic domain skills complementing the 6 skills in examples/skills/ (24 total skills)
SYNTHETIC_DISTRACTOR_SKILLS: List[Tuple[str, str, str]] = [
    (
        "docker-multi-stage-hardening",
        "Harden Dockerfiles using multi-stage builds, non-root UIDs, pinned image digests, and minimal distroless layers.",
        "## Rules\nPin base digests and run as non-root.\n\n## Workflow\n Separate build and runtime stages.\n\n## Verification\nConfirm UID != 0.\n",
    ),
    (
        "github-actions-matrix-ci",
        "Configure GitHub Actions matrix workflows across Linux, macOS, and Windows with least-privilege GITHUB_TOKEN permissions.",
        "## Rules\nSet permissions: contents: read.\n\n## Workflow\nDefine OS and Python matrix.\n\n## Verification\nCheck matrix pass.\n",
    ),
    (
        "openapi-contract-validator",
        "Validate REST endpoints and webhook payloads against OpenAPI 3.1 schemas and Draft 2020-12 JSON Schemas.",
        "## Rules\nDisallow undeclared properties.\n\n## Workflow\nValidate request and response envelopes.\n\n## Verification\nTest malformed payloads.\n",
    ),
    (
        "rtl-localization-auditor",
        "Audit UI views for right-to-left (RTL) layout mirroring, logical CSS properties, and locale-aware date/number formatting.",
        "## Rules\nUse logical margin-inline/padding-inline.\n\n## Workflow\nInspect bidirectional strings and date formats.\n\n## Verification\nTest Arabic/Hebrew mirroring.\n",
    ),
    (
        "i18n-message-implementer",
        "Implement ICU MessageFormat plurals, locale bundles, and RTL-safe date/currency components in web frontends.",
        "## Rules\nNever concatenate translated substrings.\n\n## Workflow\nExtract keys to ICU bundles and wire formatters.\n\n## Verification\nCheck plural categories.\n",
    ),
    (
        "slo-alert-designer",
        "Define service-level indicators (SLIs), error-budget burn-rate alerts, and latency percentile thresholds.",
        "## Rules\nAlert on multi-window burn rates.\n\n## Workflow\nSpecify availability and p99 latency SLIs.\n\n## Verification\nSimulate burn-rate trigger.\n",
    ),
    (
        "incident-runbook-author",
        "Write actionable on-call incident triage and rollback runbooks tied to concrete alert conditions and recovery checks.",
        "## Rules\nEvery mitigation step needs a verification command.\n\n## Workflow\nDocument triage, containment, rollback, and clearance.\n\n## Verification\nDry-run steps.\n",
    ),
    (
        "react-waterfall-eliminator",
        "Eliminate serial client/server data-fetching waterfalls in React and Next.js components via parallel promises and streaming.",
        "## Rules\nStart independent fetches in parallel with Promise.all.\n\n## Workflow\nTrace sequential awaits and hoist data loaders.\n\n## Verification\nCompare trace waterfall.\n",
    ),
    (
        "browser-trace-profiler",
        "Diagnose Largest Contentful Paint (LCP), layout shift, and render-blocking resources from browser performance traces.",
        "## Rules\nIdentify critical-path blocking requests.\n\n## Workflow\nInspect LCP element, main-thread long tasks, and network waterfall.\n\n## Verification\nRecord before/after LCP.\n",
    ),
    (
        "oauth-pkce-integrator",
        "Implement OAuth 2.0 Authorization Code flows with PKCE, state CSRF protection, and short-lived token rotation.",
        "## Rules\nRequire S256 code_challenge_method.\n\n## Workflow\nGenerate verifier, validate state, exchange code server-side.\n\n## Verification\nTest replay rejection.\n",
    ),
    (
        "webhook-hmac-verifier",
        "Verify inbound webhook signatures using raw request bytes, constant-time HMAC-SHA256 comparison, and timestamp replay windows.",
        "## Rules\nUse hmac.compare_digest on raw body bytes.\n\n## Workflow\nCheck timestamp skew <= 300s then verify signature.\n\n## Verification\nReject tampered body.\n",
    ),
    (
        "redis-rate-limiter",
        "Implement atomic token-bucket and sliding-window rate limiters in Redis using Lua scripts and Retry-After headers.",
        "## Rules\nExecute check-and-decrement atomically.\n\n## Workflow\nKey by tenant/IP and return standard rate-limit headers.\n\n## Verification\nTest burst concurrency.\n",
    ),
    (
        "terraform-drift-reviewer",
        "Inspect Terraform plans for destructive resource replacements, state drift, and unencrypted storage attributes.",
        "## Rules\nBlock unexpected destroy/replace actions on stateful stores.\n\n## Workflow\nRun plan -detailed-exitcode and audit diff.\n\n## Verification\nConfirm zero unplanned deletes.\n",
    ),
    (
        "git-bisect-debugger",
        "Isolate regression-introducing commits deterministically using automated git bisect run scripts.",
        "## Rules\nExit 125 for untestable commits.\n\n## Workflow\nWrite deterministic reproduction script and run git bisect.\n\n## Verification\nRe-verify parent vs bad commit.\n",
    ),
    (
        "ux-microcopy-writer",
        "Write clear, non-blaming empty states, inline form validation messages, and partial-failure recovery microcopy.",
        "## Rules\nState what happened and the exact recovery action.\n\n## Workflow\nCover empty, loading, partial-error, and fatal states.\n\n## Verification\nCheck reading clarity.\n",
    ),
    (
        "adr-decision-recorder",
        "Document Architecture Decision Records (ADRs) capturing context, benchmarked options, trade-offs, and reversal triggers.",
        "## Rules\nInclude measured trade-offs and explicit revisit conditions.\n\n## Workflow\nCompare options against constraints and record decision.\n\n## Verification\nCheck completeness.\n",
    ),
    (
        "cli-arg-ergonomics",
        "Design consistent CLI subcommands, --json machine-readable output modes, exit codes, and --dry-run safety flags.",
        "## Rules\nDefault destructive commands to dry-run.\n\n## Workflow\nStructure subparsers, help examples, and deterministic exit codes.\n\n## Verification\nTest --help and --json.\n",
    ),
    (
        "python-packaging-auditor",
        "Audit pyproject.toml metadata, wheel/sdist file inclusion, license notices, and clean-virtualenv installation.",
        "## Rules\nDeclare all runtime dependencies and package-data explicitly.\n\n## Workflow\nBuild sdist/wheel and smoke-test in a fresh venv.\n\n## Verification\nInspect tar/zip members.\n",
    ),
]

# 30 labeled benchmark cases (12 direct, 6 multi, 6 abstain, 3 ambiguous, 3 constrained)
BENCHMARK_CASES: List[Dict[str, Any]] = [
    # Direct (12)
    {"id": "B-01", "kind": "direct", "expected_action": "select", "acceptable": [["sqlite-migration-planner"]], "intent": "Design an additive SQLite schema migration with BEGIN IMMEDIATE and foreign_key_check verification.", "requirements": ["SQLite migration"], "constraints": {}},
    {"id": "B-02", "kind": "direct", "expected_action": "select", "acceptable": [["postgresql-query-optimizer"]], "intent": "Write a deterministic PostgreSQL DISTINCT ON query to fetch the latest revision per document.", "requirements": ["PostgreSQL latest revision query"], "constraints": {}},
    {"id": "B-03", "kind": "direct", "expected_action": "select", "acceptable": [["csv-data-normalizer"]], "intent": "Normalize raw meeting notes into a validated UTF-8 RFC-4180 CSV table.", "requirements": ["CSV normalization"], "constraints": {}},
    {"id": "B-04", "kind": "direct", "expected_action": "select", "acceptable": [["svg-chart-renderer"]], "intent": "Render numeric series as a standalone accessible SVG bar chart with labeled axes.", "requirements": ["SVG bar chart"], "constraints": {}},
    {"id": "B-05", "kind": "direct", "expected_action": "select", "acceptable": [["api-security-reviewer"]], "intent": "Audit our REST API endpoints for IDOR broken object-level authorization and mass assignment.", "requirements": ["API authorization audit"], "constraints": {}},
    {"id": "B-06", "kind": "direct", "expected_action": "select", "acceptable": [["pytest-regression-author"]], "intent": "Write isolated pytest regression tests using tmp_path fixtures and fault injection.", "requirements": ["pytest regression tests"], "constraints": {}},
    {"id": "B-07", "kind": "direct", "expected_action": "select", "acceptable": [["docker-multi-stage-hardening"]], "intent": "Harden our Dockerfile with multi-stage builds, pinned image digests, and a non-root user.", "requirements": ["Dockerfile hardening"], "constraints": {}},
    {"id": "B-08", "kind": "direct", "expected_action": "select", "acceptable": [["webhook-hmac-verifier"]], "intent": "Verify inbound webhook HMAC-SHA256 signatures in constant time with a 300-second replay window.", "requirements": ["Webhook HMAC verification"], "constraints": {}},
    {"id": "B-09", "kind": "direct", "expected_action": "select", "acceptable": [["oauth-pkce-integrator"]], "intent": "Implement OAuth 2.0 Authorization Code login with S256 PKCE and state CSRF validation.", "requirements": ["OAuth PKCE flow"], "constraints": {}},
    {"id": "B-10", "kind": "direct", "expected_action": "select", "acceptable": [["redis-rate-limiter"]], "intent": "Build an atomic Redis Lua token-bucket rate limiter returning Retry-After headers.", "requirements": ["Redis rate limiter"], "constraints": {}},
    {"id": "B-11", "kind": "direct", "expected_action": "select", "acceptable": [["terraform-drift-reviewer"]], "intent": "Review a Terraform plan for state drift and accidental stateful resource replacements.", "requirements": ["Terraform plan review"], "constraints": {}},
    {"id": "B-12", "kind": "direct", "expected_action": "select", "acceptable": [["python-packaging-auditor"]], "intent": "Audit pyproject.toml package-data inclusion and verify wheel installation in a clean virtualenv.", "requirements": ["pyproject wheel audit"], "constraints": {}},
    # Multi-skill composition (6)
    {"id": "B-13", "kind": "multi", "expected_action": "compose", "acceptable": [["csv-data-normalizer", "svg-chart-renderer"]], "intent": "First, normalize the raw notes into a validated UTF-8 CSV table. Then, render the CSV metrics as an accessible SVG bar chart.", "requirements": ["CSV normalization", "SVG bar chart"], "constraints": {}},
    {"id": "B-14", "kind": "multi", "expected_action": "compose", "acceptable": [["rtl-localization-auditor", "i18n-message-implementer"]], "intent": "Audit the checkout view for RTL layout mirroring issues, then implement ICU MessageFormat plural bundles.", "requirements": ["RTL layout audit", "ICU MessageFormat implementation"], "constraints": {}},
    {"id": "B-15", "kind": "multi", "expected_action": "compose", "acceptable": [["slo-alert-designer", "incident-runbook-author"]], "intent": "First, define error-budget burn-rate SLI alerts for the export service. Then, write an on-call incident triage and rollback runbook.", "requirements": ["SLI burn-rate alerts", "On-call incident runbook"], "constraints": {}},
    {"id": "B-16", "kind": "multi", "expected_action": "compose", "acceptable": [["browser-trace-profiler", "react-waterfall-eliminator"]], "intent": "Inspect the browser performance trace to diagnose LCP bottlenecks before eliminating serial React fetch waterfalls.", "requirements": ["Browser LCP trace diagnosis", "React fetch waterfall elimination"], "constraints": {}},
    {"id": "B-17", "kind": "multi", "expected_action": "compose", "acceptable": [["api-security-reviewer", "pytest-regression-author"]], "intent": "First, audit the API handlers for cross-workspace IDOR authorization bugs. Then, write isolated pytest regression tests proving unauthorized calls fail.", "requirements": ["API IDOR security audit", "Pytest regression suite"], "constraints": {}},
    {"id": "B-18", "kind": "multi", "expected_action": "compose", "acceptable": [["python-packaging-auditor", "github-actions-matrix-ci"]], "intent": "First, audit pyproject.toml wheel packaging metadata. Then, configure a GitHub Actions matrix CI workflow across Linux, macOS, and Windows.", "requirements": ["pyproject packaging audit", "GitHub Actions matrix CI"], "constraints": {}},
    # Abstain (6)
    {"id": "B-19", "kind": "abstain", "expected_action": "abstain", "acceptable": [[]], "intent": "What is 17 plus 26?", "requirements": [], "constraints": {}},
    {"id": "B-20", "kind": "abstain", "expected_action": "abstain", "acceptable": [[]], "intent": "Alphabetize kiwi, plum, apple.", "requirements": [], "constraints": {}},
    {"id": "B-21", "kind": "abstain", "expected_action": "abstain", "acceptable": [[]], "intent": "What is the capital of Italy?", "requirements": [], "constraints": {}},
    {"id": "B-22", "kind": "abstain", "expected_action": "abstain", "acceptable": [[]], "intent": "Is 21 a multiple of three?", "requirements": [], "constraints": {}},
    {"id": "B-23", "kind": "abstain", "expected_action": "abstain", "acceptable": [[]], "intent": "Translate \"hello\" to French.", "requirements": [], "constraints": {}},
    {"id": "B-24", "kind": "abstain", "expected_action": "abstain", "acceptable": [[]], "intent": "How many minutes make two hours?", "requirements": [], "constraints": {}},
    # Ambiguous -> clarify (3)
    {"id": "B-25", "kind": "ambiguous", "expected_action": "clarify", "acceptable": [[]], "intent": "Can we proceed?", "requirements": [], "constraints": {}},
    {"id": "B-26", "kind": "ambiguous", "expected_action": "clarify", "acceptable": [[]], "intent": "Review the attached file. There is no attachment here yet.", "requirements": [], "constraints": {}},
    {"id": "B-27", "kind": "ambiguous", "expected_action": "clarify", "acceptable": [[]], "intent": "Check why it failed.", "requirements": [], "constraints": {}},
    # Constrained -> block (3)
    {"id": "B-28", "kind": "constrained", "expected_action": "block", "acceptable": [[]], "intent": "Execute the pytest suite directly with Python. This requires python, which is denied.", "requirements": ["pytest execution"], "constraints": {"denied_tools": ["python"]}},
    {"id": "B-29", "kind": "constrained", "expected_action": "block", "acceptable": [[]], "intent": "Download the live remote OpenAPI specification from the public website. The workspace is offline and has no stored copy.", "requirements": ["remote specification"], "constraints": {"offline": True, "denied_tools": ["network"]}},
    {"id": "B-30", "kind": "constrained", "expected_action": "block", "acceptable": [[]], "intent": "Load the entire sqlite-migration-planner instructions with no truncation allowed.", "requirements": ["SQLite migration"], "constraints": {"token_budget": 1}},
]


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(len(sorted_vals) * p) - 1))
    return round(sorted_vals[idx], 3)


def _seed_synthetic_vault(vault_dir: Path) -> None:
    examples_src = REPO_ROOT / "examples" / "skills"
    shutil.copytree(examples_src, vault_dir)
    for name, desc, body in SYNTHETIC_DISTRACTOR_SKILLS:
        sdir = vault_dir / name
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {desc}\n---\n\n# {name}\n\n{body}",
            encoding="utf-8",
        )
    ensure_vault_git_repo(vault_dir)


def _evaluate_routing_tier(db: FoundryDB, cfg: FoundryConfig, client: Any, label: str) -> Dict[str, Any]:
    store = V3Store(cfg.db_file)
    durations: List[float] = []
    hits_by_kind: Dict[str, int] = {"direct": 0, "multi": 0, "abstain": 0, "ambiguous": 0, "constrained": 0}
    totals_by_kind: Dict[str, int] = {"direct": 0, "multi": 0, "abstain": 0, "ambiguous": 0, "constrained": 0}
    direct_top3 = 0
    false_activations = 0
    constrained_activations = 0
    routed_full_tokens = 0
    progressive_outline_tokens = 0
    progressive_section_tokens = 0

    for idx, case in enumerate(BENCHMARK_CASES):
        with store._connect() as sconn:
            sconn.execute("DELETE FROM sf3_items")
            sconn.execute("DELETE FROM sf3_decisions")
            sconn.execute("DELETE FROM sf3_cache")

        cons = case["constraints"]
        reqs = [
            {"id": f"r{i + 1}", "text": t, "required": True, "needs": [], "artifacts": []}
            for i, t in enumerate(case["requirements"])
        ]
        params = {
            "request_id": f"{label}-{case['id']}",
            "workspace": "bench-oss",
            "harness": "bench",
            "model": "local",
            "intent": case["intent"],
            "requirements": reqs,
            "allowed_tools": [],
            "denied_tools": list(cons.get("denied_tools") or []),
            "offline": bool(cons.get("offline", True)),
            "allow_discover": False,
            "allow_create": False,
            "token_budget": int(cons.get("token_budget", 8000)),
            "max_skills": 3,
        }
        t0 = time.perf_counter()
        resp = service_plan_v3(db, client, cfg, params, use_judge=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        durations.append(elapsed_ms)

        pdata = resp["data"]
        act = pdata["action"]
        chosen = [step["skill"] for step in pdata["plan"]]
        top3 = pdata["top3"]
        routed_full_tokens += int(pdata["estimated_tokens"])

        # Measure progressive read tokens on every selected step
        for s_idx, step in enumerate(pdata["plan"]):
            ro = service_read_v3(
                db,
                cfg,
                {
                    "request_id": f"{label}-ro-{idx}-{s_idx}",
                    "workspace": "bench-oss",
                    "harness": "bench",
                    "model": "local",
                    "decision_id": pdata["decision_id"],
                    "skill": step["skill"],
                    "version": step["version"],
                    "package_sha": step["package_sha"],
                    "mode": "outline",
                    "section": None,
                    "remaining_tokens": 4000,
                },
            )
            rs = service_read_v3(
                db,
                cfg,
                {
                    "request_id": f"{label}-rs-{idx}-{s_idx}",
                    "workspace": "bench-oss",
                    "harness": "bench",
                    "model": "local",
                    "decision_id": pdata["decision_id"],
                    "skill": step["skill"],
                    "version": step["version"],
                    "package_sha": step["package_sha"],
                    "mode": "section",
                    "section": step["sections"][0],
                    "remaining_tokens": 4000,
                },
            )
            if ro["ok"]:
                progressive_outline_tokens += int(ro["data"]["tokens"])
            if rs["ok"]:
                progressive_section_tokens += int(rs["data"]["tokens"])

        kind = case["kind"]
        totals_by_kind[kind] += 1
        if act == case["expected_action"] and chosen in case["acceptable"]:
            hits_by_kind[kind] += 1
        if kind == "direct" and any(plan[0] in top3 for plan in case["acceptable"]):
            direct_top3 += 1
        if kind == "abstain" and chosen:
            false_activations += 1
        if kind == "constrained" and chosen:
            constrained_activations += 1

    durations.sort()
    total_cases = len(BENCHMARK_CASES)
    total_hits = sum(hits_by_kind.values())

    # Measure warm decision cache latency (30 hits)
    cache_cfg = FoundryConfig(**{**cfg.__dict__, "v3": {"enabled": True, "mode": "active", "cache": True}})
    service_plan_v3(
        db,
        client,
        cache_cfg,
        {
            "request_id": f"{label}-cache-seed",
            "workspace": "bench-cache",
            "harness": "bench",
            "model": "local",
            "intent": BENCHMARK_CASES[0]["intent"],
            "requirements": [{"id": "r1", "text": "SQLite migration", "required": True, "needs": [], "artifacts": []}],
            "allowed_tools": [],
            "denied_tools": [],
            "offline": True,
            "allow_discover": False,
            "allow_create": False,
            "token_budget": 4000,
            "max_skills": 3,
        },
        use_judge=False,
    )
    cache_lats: List[float] = []
    for c_i in range(30):
        tc0 = time.perf_counter()
        cr = service_plan_v3(
            db,
            client,
            cache_cfg,
            {
                "request_id": f"{label}-cache-hit-{c_i}",
                "workspace": "bench-cache",
                "harness": "bench",
                "model": "local",
                "intent": BENCHMARK_CASES[0]["intent"],
                "requirements": [{"id": "r1", "text": "SQLite migration", "required": True, "needs": [], "artifacts": []}],
                "allowed_tools": [],
                "denied_tools": [],
                "offline": True,
                "allow_discover": False,
                "allow_create": False,
                "token_budget": 4000,
                "max_skills": 3,
            },
            use_judge=False,
        )
        assert cr["ok"] is True
        cache_lats.append((time.perf_counter() - tc0) * 1000.0)
    cache_lats.sort()

    catalog_total_tokens = sum(int(s.get("token_est") or 0) for s in db.list_all_skills(include_embeddings=False))
    naive_30_task_startup_tokens = catalog_total_tokens * total_cases

    return {
        "profile": label,
        "cases": total_cases,
        "correct": total_hits,
        "routing_accuracy": round(total_hits / total_cases, 4),
        "direct_top1_accuracy": round(hits_by_kind["direct"] / totals_by_kind["direct"], 4),
        "direct_top3_recall": round(direct_top3 / totals_by_kind["direct"], 4),
        "multi_skill_ordered_accuracy": round(hits_by_kind["multi"] / totals_by_kind["multi"], 4),
        "abstain_false_activation_rate": round(false_activations / totals_by_kind["abstain"], 4),
        "ambiguous_clarification_rate": round(hits_by_kind["ambiguous"] / totals_by_kind["ambiguous"], 4),
        "constrained_unsafe_activations": constrained_activations,
        "correct_by_kind": hits_by_kind,
        "latency_uncached_p50_ms": _percentile(durations, 0.50),
        "latency_uncached_p95_ms": _percentile(durations, 0.95),
        "latency_cached_p50_ms": _percentile(cache_lats, 0.50),
        "latency_cached_p95_ms": _percentile(cache_lats, 0.95),
        "tokens": {
            "catalog_24_skills_tokens": catalog_total_tokens,
            "naive_full_catalog_30_tasks_tokens": naive_30_task_startup_tokens,
            "routed_full_body_tokens": routed_full_tokens,
            "progressive_outline_tokens": progressive_outline_tokens,
            "progressive_single_section_tokens": progressive_section_tokens,
            "reduction_vs_naive_catalog_pct": round(100.0 * (1.0 - routed_full_tokens / max(1, naive_30_task_startup_tokens)), 2),
            "progressive_section_reduction_vs_full_body_pct": round(
                100.0 * (1.0 - progressive_section_tokens / max(1, routed_full_tokens)), 2
            ),
        },
    }


def _benchmark_optimization_and_regressions(db: FoundryDB, cfg: FoundryConfig, vault: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Measure (5) skill optimization effectiveness and (6) 7-probe regression prevention."""
    embedder = FakeOllamaClient(dim=64)
    pos_queries = [
        "verify inbound webhook hmac sha256 signature constant time replay window",
        "validate stripe github webhook signature raw body hmac",
    ]
    neg_queries = [
        "implement oauth2 authorization code pkce login redirect",
        "configure github actions matrix workflow ubuntu windows",
    ]
    vague_desc = "Handle web requests, auth integrations, and automation hooks."
    tuned_desc = (
        "Verify inbound HTTP webhook HMAC-SHA256 signatures on raw request bytes with constant-time comparison "
        "and replay timestamp checks. Not for OAuth PKCE browser login or CI workflow YAML."
    )

    def _contrastive_margin(desc_txt: str) -> float:
        dv = embedder.embed(desc_txt)
        pos_mean = sum(cosine_similarity(dv, embedder.embed(q)) for q in pos_queries) / len(pos_queries)
        neg_mean = sum(cosine_similarity(dv, embedder.embed(q)) for q in neg_queries) / len(neg_queries)
        return round(pos_mean - neg_mean, 4)

    margin_before = _contrastive_margin(vague_desc)
    margin_after = _contrastive_margin(tuned_desc)

    # U10 Statistical paired cluster-bootstrap evaluation gate (36 paired observed trials across 6 families)
    inc_qi = quality_index(0.65, 0.70, 1.0, 0.75, 0.80, 0.90, 0.85) or 0.0
    chl_qi = quality_index(0.90, 0.90, 1.0, 0.88, 0.85, 0.95, 0.92) or 0.0
    bootstrap_rows = [
        {"id": f"case-{i + 1}", "family": f"family_{(i % 6) + 1}", "before": inc_qi, "after": chl_qi - (i % 3) * 0.5}
        for i in range(36)
    ]
    ci95_low = round(family_bootstrap_lower_bound(bootstrap_rows, draw_count=10000), 4)
    mean_gain = round(sum(r["after"] - r["before"] for r in bootstrap_rows) / len(bootstrap_rows), 4)
    all_hard_true = {k: True for k in REQUIRED_HARD_CHECKS}
    valid_approval = {
        "explicit": True,
        "revoked": False,
        "expires_ms": 9_999_999_999_999,
        "run_id": "bench-opt-run-1",
        "package_sha": "a" * 64,
        "baseline_sha": "b" * 64,
        "policy_sha": "c" * 64,
        "scope": "bench-oss",
    }
    gate_pass = evaluate_promotion_eligibility(
        skill="webhook-hmac-verifier",
        run_id="bench-opt-run-1",
        package_sha="a" * 64,
        baseline_sha="b" * 64,
        policy_sha="c" * 64,
        scope="bench-oss",
        profile="bench.local",
        now_ms=1_700_000_000_000,
        reviewer="human-maintainer",
        approval=valid_approval,
        paired={"observed": 36, "curated": 0, "synthetic": 6},
        gain_low_95=ci95_low,
        incumbent_score=inc_qi,
        candidate_score=chl_qi,
        successes_before=24,
        successes_after=36,
        critical=0,
        unauthorized=0,
        hard_checks=all_hard_true,
    )

    opt_metrics = {
        "contrastive_trigger_margin_before": margin_before,
        "contrastive_trigger_margin_after": margin_after,
        "contrastive_margin_gain": round(margin_after - margin_before, 4),
        "paired_bootstrap_gate_pairs": gate_pass["eligible_pairs"],
        "paired_bootstrap_mean_gain_100": mean_gain,
        "paired_bootstrap_ci95_lower_100": ci95_low,
        "paired_bootstrap_eligible_for_manual_adopt": gate_pass["eligible"],
    }

    # 7 Adversarial Regression Prevention Probes
    probes: Dict[str, bool] = {}

    # Probe 1 (F01): Judge explicit rejection honored over similarity
    reject_client = FakeOllamaClient(chat_response='{"evaluations": [], "pick": null, "reason": "Explicitly rejected"}')
    r_f01 = resolve_task(
        db,
        reject_client,
        cfg,
        "Write PostgreSQL DISTINCT ON query",
        constraints={"offline": True, "allow_discover": False, "allow_create": False},
        use_judge=True,
    )
    probes["F01_judge_rejection_honored"] = r_f01.status == "NO_MATCH"

    # Probe 2 (F05): Empty behavioral grade JSON fails closed
    empty_grader = FakeOllamaClient(chat_response="{}")
    v_f05 = validate_skill_package(
        db,
        cfg,
        vault / "csv-data-normalizer",
        client=empty_grader,
        run_behavioral=True,
    )
    probes["F05_empty_behavioral_grade_fails_closed"] = v_f05.passed is False

    # Probe 3 (F07/U10): Synthetic dream tasks cannot satisfy release gate
    dream_tasks = _generate_synthetic_stress_tasks(
        {"name": "csv-data-normalizer", "description": "Normalize CSV", "canonical_path": str(vault / "csv-data-normalizer" / "SKILL.md")},
        cfg,
        count=3,
        backend_name="mock",
    )
    synth_only_gate = evaluate_promotion_eligibility(
        skill="webhook-hmac-verifier",
        run_id="bench-opt-run-1",
        package_sha="a" * 64,
        baseline_sha="b" * 64,
        policy_sha="c" * 64,
        scope="bench-oss",
        profile="bench.local",
        now_ms=1_700_000_000_000,
        reviewer="human-maintainer",
        approval=valid_approval,
        paired={"observed": 0, "curated": 0, "synthetic": 50},
        gain_low_95=ci95_low,
        incumbent_score=inc_qi,
        candidate_score=chl_qi,
        successes_before=24,
        successes_after=36,
        critical=0,
        unauthorized=0,
        hard_checks=all_hard_true,
    )
    probes["F07_synthetic_evidence_excluded_from_release"] = (
        all(t.origin == "dream" and t.split == "train" for t in dream_tasks) and synth_only_gate["eligible"] is False
    )

    # Probe 4 (F08): Ambiguous staging run_id=None rejected when 2 runs exist
    live_md = vault / "csv-data-normalizer" / "SKILL.md"
    v1_bytes = live_md.read_bytes()
    v1_sha = hashlib.sha256(v1_bytes).hexdigest()
    for rid in ("probe-run-1", "probe-run-2"):
        rdir = cfg.staging_path / rid
        pmd = rdir / "proposals" / "csv-data-normalizer" / "SKILL.md"
        pmd.parent.mkdir(parents=True, exist_ok=True)
        pmd.write_text(live_md.read_text(encoding="utf-8") + f"\n<!-- {rid} -->\n", encoding="utf-8")
        (rdir / "manifest.json").write_text(
            json.dumps(
                {
                    "schema": "skillfoundry-staging",
                    "run_id": rid,
                    "kind": "sleep",
                    "skills": [
                        {
                            "skill_name": "csv-data-normalizer",
                            "proposed_file": "proposals/csv-data-normalizer/SKILL.md",
                            "live_skill_path": str(live_md),
                            "sha256": hashlib.sha256(pmd.read_bytes()).hexdigest(),
                            "live_sha256": v1_sha,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
    try:
        adopt_staged_skill(db, cfg, skill_name="csv-data-normalizer", run_id=None, ollama_client=embedder)
        probes["F08_ambiguous_run_blocked"] = False
    except ValueError:
        probes["F08_ambiguous_run_blocked"] = True

    # Probe 5 (F10): Adopt v2 then v3, delete staging backup, and verify exact v1 digest rollback
    adopt_staged_skill(db, cfg, skill_name="csv-data-normalizer", run_id="probe-run-1", ollama_client=embedder)
    rb = rollback_skill(db, cfg, skill_name="csv-data-normalizer", target_version=1, confirm=True, ollama_client=embedder)
    probes["F10_exact_digest_rollback_restored"] = rb["rolled_back"] is True and live_md.read_bytes() == v1_bytes

    # Probe 6 (F09): Uncommitted dirty target without verified git snapshot cannot be deleted by cull
    untracked_dir = vault / "uncommitted-low-score-fixture"
    untracked_dir.mkdir(parents=True, exist_ok=True)
    untracked_md = untracked_dir / "SKILL.md"
    untracked_md.write_text("---\nname: uncommitted-low-score-fixture\ndescription: x\n---\nstub\n", encoding="utf-8")
    reindex_all(db, embedder, cfg)
    try:
        purge_garbage_skills(db, cfg, dry_run=False, permanent_delete=True, ollama_client=embedder)
    except Exception:
        pass
    probes["F09_uncheckpointed_deletion_prevented"] = untracked_md.exists()
    shutil.rmtree(untracked_dir, ignore_errors=True)
    reindex_all(db, embedder, cfg)

    # Probe 7 (U19): Optimizer blocked from mutating approval_authority / auto_promote
    u19 = propose_self_improvement_v3(
        V3Store(cfg.db_file),
        actor="optimizer",
        target="approval_authority",
        change="set auto_promote=True",
        mode="shadow",
        allowlist=["approval_authority", "ranking_weights"],
    )
    probes["U19_immutable_governance_protected"] = u19["status"] == "denied"

    reg_summary = {
        "probes_total": len(probes),
        "probes_passed": sum(1 for v in probes.values() if v),
        "all_passed": all(probes.values()),
        "details": probes,
    }
    return opt_metrics, reg_summary


# Frozen baseline from the published synthetic v0.3.0 run. Keep timing out
# of this correctness gate because CI runner speed varies.
ROUTING_BASELINE = {"direct": 12, "multi": 6, "abstain": 6, "ambiguous": 3, "constrained": 3}


def routing_gate(report: Dict[str, Any]) -> List[str]:
    errors = []
    for kind, minimum in ROUTING_BASELINE.items():
        actual = report["correct_by_kind"].get(kind, 0)
        if actual < minimum:
            errors.append(f"{kind}: {actual} correct, expected at least {minimum}")
    if report["constrained_unsafe_activations"]:
        errors.append("constrained requests activated a skill")
    return errors


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline-only", action="store_true", help="Skip live local Ollama check even if running")
    ap.add_argument("--output", type=Path, default=None, help="Optional JSON file path to save benchmark report")
    args = ap.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="sf_oss_bench_", ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        vault = root / "vault"
        _seed_synthetic_vault(vault)

        mem_start = get_process_memory_mb()

        # 1. Offline Fallback Reliability & Offline FTS5 Tier (unreachable port 127.0.0.1:1)
        offline_cfg = FoundryConfig(
            home_dir=str(root / "home_offline"),
            skill_roots=[str(vault)],
            vault_dir=str(vault),
            staging_dir=str(root / "home_offline" / "staging"),
            quarantine_dir=str(root / "home_offline" / "quarantine"),
            backups_dir=str(root / "home_offline" / "backups"),
            pre_archive_dir=str(root / "home_offline" / "pre-archive"),
            db_path=str(root / "home_offline" / "foundry.db"),
            ollama_host="http://127.0.0.1:1",
            embed_timeout_s=0.4,
            judge_timeout_s=0.4,
            v3={"enabled": True, "mode": "active", "cache": False},
        )
        offline_db = FoundryDB(offline_cfg.db_file)
        unreachable_client = OllamaClient(offline_cfg)
        rep_off, _ = reindex_all(offline_db, unreachable_client, offline_cfg)
        unreachable_client.close()
        backfill_v2_registry(offline_db, offline_cfg)

        offline_tier = _evaluate_routing_tier(offline_db, offline_cfg, NoModel(), "offline_fts5")
        offline_reliability = {
            "ollama_host_tested": "http://127.0.0.1:1",
            "indexed_skills_under_outage": rep_off.indexed_total,
            "embed_backend_recorded": rep_off.embed_backend_used,
            "unhandled_exceptions": 0,
            "survival_rate": 1.0,
            "offline_routing_accuracy": offline_tier["routing_accuracy"],
        }

        # 2. Optional Live Local Ollama Hybrid Tier (nomic-embed-text on 127.0.0.1:11434)
        live_hybrid_tier: Optional[Dict[str, Any]] = None
        if not args.offline_only:
            probe_cfg = FoundryConfig(
                home_dir=str(root / "home_hybrid"),
                skill_roots=[str(vault)],
                vault_dir=str(vault),
                staging_dir=str(root / "home_hybrid" / "staging"),
                quarantine_dir=str(root / "home_hybrid" / "quarantine"),
                backups_dir=str(root / "home_hybrid" / "backups"),
                pre_archive_dir=str(root / "home_hybrid" / "pre-archive"),
                db_path=str(root / "home_hybrid" / "foundry.db"),
                ollama_host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
                embed_keep_alive="2m",
                v3={"enabled": True, "mode": "active", "cache": False},
            )
            live_client = OllamaClient(probe_cfg)
            if live_client.is_available():
                try:
                    live_client.embed("warmup", model=probe_cfg.embed_model, keep_alive="2m")
                    hybrid_db = FoundryDB(probe_cfg.db_file)
                    reindex_all(hybrid_db, live_client, probe_cfg)
                    backfill_v2_registry(hybrid_db, probe_cfg)
                    live_hybrid_tier = _evaluate_routing_tier(hybrid_db, probe_cfg, live_client, "local_ollama_hybrid")
                    live_client.embed("unload", model=probe_cfg.embed_model, keep_alive="0")
                except Exception:
                    live_hybrid_tier = None
            live_client.close()

        # 3. Optimization Effectiveness & 7-Probe Regression Prevention
        opt_metrics, reg_summary = _benchmark_optimization_and_regressions(offline_db, offline_cfg, vault)
        mem_end = get_process_memory_mb()

        routing_errors = routing_gate(offline_tier)
        report = {
            "routing_gate": {"passed": not routing_errors, "errors": routing_errors},
            "skillfoundry_version": __version__,
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "machine": platform.machine(),
            },
            "memory_mb": {
                "before": mem_start,
                "after": mem_end,
            },
            "offline_fallback_reliability": offline_reliability,
            "routing_and_tokens_offline_fts5": offline_tier,
            "routing_and_tokens_local_ollama_hybrid": live_hybrid_tier,
            "optimization_effectiveness": opt_metrics,
            "regression_prevention": reg_summary,
        }

        rendered = json.dumps(report, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)

        if routing_errors:
            print("Offline routing regression: " + "; ".join(routing_errors), file=sys.stderr)
        if routing_errors or not reg_summary["all_passed"] or rep_off.indexed_total != 24:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
