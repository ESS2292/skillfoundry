"""Phase C Unified v3 Planner (U01 Decompose + U02 Rank + U03 Graph + U04 Compose + U17 Adaptive Cache & Judge)."""
from __future__ import annotations

import hashlib
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from skillfoundry.acquisition import acquire_candidate
from skillfoundry.config import FoundryConfig
from skillfoundry.creator import create_skill
from skillfoundry.db import FoundryDB
from skillfoundry.discovery import discover_skills
from skillfoundry.judge import judge_candidates
from skillfoundry.retrieval import cosine_similarity
from skillfoundry.v3.composer import compose_skill_sequence
from skillfoundry.v3.decompose import DecomposedTask, SubtaskSpec, decompose_task, extract_capability_tokens
from skillfoundry.v3.expansion import create_rich_skill_package_v3, selective_discover_v3
from skillfoundry.v3.flags import compute_catalog_sha, compute_policy_sha, get_v3_flags
from skillfoundry.v3.graph import resolve_skill_dependencies
from skillfoundry.v3.identity import canonical_sha256, parse_markdown_sections, sanitize_identifier
from skillfoundry.v3.migrate import backfill_v2_registry
from skillfoundry.v3.performance import PersistentQueryCache, prefetch_for_workspace_context
from skillfoundry.v3.ranking import compute_expected_rank_score
from skillfoundry.v3.reader import select_sections_within_budget
from skillfoundry.v3.store import V3Store


_CATALOG_MEM_CACHE: Dict[
    str,
    Tuple[
        Tuple[Any, ...],
        str,
        List[Dict[str, Any]],
        Dict[str, Dict[str, Any]],
        List[Dict[str, Any]],
    ],
] = {}


def invalidate_catalog_cache(db_path: Optional[Path] = None) -> None:
    """Invalidate incremental in-memory catalog & catalog_sha cache on writes/reindexes."""
    _SKILL_TOKEN_CACHE.clear()
    if db_path is None:
        _CATALOG_MEM_CACHE.clear()
    else:
        _CATALOG_MEM_CACHE.pop(str(Path(db_path)), None)


def _load_stamped_catalog_and_skills(
    db: FoundryDB,
    store: V3Store,
    cfg: FoundryConfig,
    ts_ms: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], List[Dict[str, Any]], str]:
    """Load active v3 catalog, unpacked v2 embeddings, graph edges, and incrementally cached catalog_sha."""
    db_key = str(db.db_path)
    with db._connect() as conn:
        s_stamp = conn.execute("SELECT COUNT(*), COALESCE(MAX(updated_at), 0.0), COALESCE(SUM(dim), 0) FROM skills").fetchone()
    with store._connect() as sconn:
        h_stamp = sconn.execute(
            "SELECT COUNT(*), COALESCE(SUM(generation), 0), COALESCE(MAX(updated_ms), 0) FROM sf3_heads WHERE state = 'active'"
        ).fetchone()
        e_stamp = sconn.execute("SELECT COUNT(*) FROM sf3_edges").fetchone()

    if int(h_stamp[0]) == 0 and int(s_stamp[0]) > 0:
        backfill_v2_registry(db, cfg, now_ms=ts_ms)
        with store._connect() as sconn:
            h_stamp = sconn.execute(
                "SELECT COUNT(*), COALESCE(SUM(generation), 0), COALESCE(MAX(updated_ms), 0) FROM sf3_heads WHERE state = 'active'"
            ).fetchone()
            e_stamp = sconn.execute("SELECT COUNT(*) FROM sf3_edges").fetchone()

    stamp = (int(s_stamp[0]), float(s_stamp[1]), int(s_stamp[2]), int(h_stamp[0]), int(h_stamp[1]), int(h_stamp[2]), int(e_stamp[0]))
    cached = _CATALOG_MEM_CACHE.get(db_key)
    if cached is not None and cached[0] == stamp:
        return cached[2], cached[3], cached[4], cached[1]

    active_catalog = store.get_active_catalog()
    skills_by_name = {s["name"]: s for s in db.list_all_skills(include_embeddings=True)}
    edges = store.get_edges_for_catalog()

    # Check persistent SQLite stamped catalog_sha so MCP restarts avoid re-hashing every manifest
    stamp_key = f"catalog_sha:{canonical_sha256({'stamp': list(stamp)})}"
    persisted = store.cache_get(
        namespace="section",
        scope="__catalog_meta__",
        key=stamp_key,
        policy_sha="meta",
        catalog_sha="meta",
        now_ms=ts_ms,
    )
    if isinstance(persisted, dict) and isinstance(persisted.get("catalog_sha"), str) and len(persisted["catalog_sha"]) == 64:
        catalog_sha = persisted["catalog_sha"]
    else:
        catalog_sha = compute_catalog_sha(active_catalog)
        store.cache_put(
            namespace="section",
            scope="__catalog_meta__",
            key=stamp_key,
            policy_sha="meta",
            catalog_sha="meta",
            value={"catalog_sha": catalog_sha, "active_count": len(active_catalog)},
            ttl_s=86400,
            max_entries=64,
            now_ms=ts_ms,
        )

    if len(_CATALOG_MEM_CACHE) > 8:
        _CATALOG_MEM_CACHE.clear()
    _CATALOG_MEM_CACHE[db_key] = (stamp, catalog_sha, active_catalog, skills_by_name, edges)
    return active_catalog, skills_by_name, edges, catalog_sha


_FORMAT_AND_TECH_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "powerpoint": ("pptx", "slides", "presentation", "deck"),
    "pptx": ("powerpoint", "slides", "presentation", "deck"),
    "slide": ("pptx", "slides", "presentation", "deck"),
    "slides": ("pptx", "powerpoint", "presentation", "deck"),
    "deck": ("pptx", "slides", "presentation"),
    "excel": ("xlsx", "spreadsheet", "workbook", "sheet"),
    "xlsx": ("excel", "spreadsheet", "workbook", "sheet"),
    "workbook": ("xlsx", "excel", "spreadsheet"),
    "spreadsheet": ("xlsx", "excel", "workbook"),
    "word": ("docx", "document"),
    "docx": ("word", "document"),
    "pdf": ("pdf", "document", "extract"),
    "postgresql": ("postgres", "sql", "database", "query"),
    "postgres": ("postgresql", "sql", "database"),
    "sql": ("query", "database", "postgres"),
    "matplotlib": ("visualization", "chart", "plot", "python"),
    "seaborn": ("visualization", "chart", "plot", "python"),
    "ga4": ("conversion", "tracking", "analytics", "event", "gtm"),
    "rtl": ("i18n", "localization", "locale", "internationalization"),
    "localization": ("i18n", "locale", "rtl", "internationalization"),
    "locale": ("i18n", "review", "localization", "internationalization"),
    "tla": ("tlaplus", "formal", "specification", "statechart"),
    "rice": ("impact", "estimation", "prioritization", "scoring"),
    "sli": ("slo", "observability", "alert", "monitoring"),
    "slo": ("sli", "observability", "alert", "monitoring"),
    "runbook": ("operational", "procedure", "oncall", "alert", "recovery"),
    "oncall": ("runbook", "operational", "procedure", "alert"),
    "operator": ("runbook", "operational", "procedure", "oncall"),
    "sop": ("operations", "process", "raci", "workflow"),
    "adr": ("architecture", "decision", "architectural", "template"),
    "ingestion": ("pipeline", "etl", "batch", "data"),
    "ingest": ("pipeline", "etl", "batch", "data"),
    "etl": ("pipeline", "ingestion", "batch", "data"),
    "grain": ("schema", "evaluation", "dimensional", "reporting"),
    "backfill": ("migration", "safety", "rollback", "schema"),
    "barcode": ("schema", "design", "entity", "table", "database"),
    "destination": ("schema", "design", "entity", "table", "database"),
    "outlier": ("explore", "dataset", "profile", "quality"),
    "uncertainty": ("statistical", "statistics", "confidence", "distribution"),
    "satisfaction": ("statistical", "survey", "research"),
    "burst": ("load", "modeling", "capacity", "traffic"),
    "canary": ("deployment", "rollout", "fallback", "release"),
    "rollout": ("deployment", "plan", "staged", "release"),
    "preflight": ("deploy", "checklist", "release"),
    "flaky": ("systematic", "debugging", "debug", "reproducible"),
    "microcopy": ("ux", "copy", "message", "inline"),
    "readme": ("documentation", "onboarding", "technical"),
    "handbook": ("documentation", "plan", "onboarding", "diataxis"),
    "milestone": ("roadmap", "update", "reprioritize", "initiative"),
    "monorepo": ("pattern", "analysis", "codebase", "module"),
    "unfamiliar": ("codebase", "context", "module", "architecture"),
    "codebase": ("repository", "workspace", "module", "context"),
    "rag": ("retrieval", "augmented", "chunking", "embedding", "vector"),
    "retrieval": ("rag", "chunking", "embedding", "vector", "architecture"),
    "experiment": ("ab", "testing", "variant", "hypothesis"),
    "transcript": ("synthesis", "themes", "insights", "interview"),
    "abandon": ("cro", "conversion", "funnel", "form"),
    "abandonment": ("cro", "conversion", "funnel", "form"),
    "worksheet": ("lead", "magnet", "emails", "gating"),
    "bundle": ("offer", "pricing", "value", "bonus"),
    "press": ("public", "relations", "media", "reporter"),
    "nonprofit": ("co", "marketing", "partner", "joint"),
    "paint": ("performance", "audit", "vitals", "latency"),
    "fold": ("performance", "optimization", "rendering", "latency"),
    "spike": ("poc", "research", "prototype", "timeboxed"),
    "classifier": ("prompt", "engineering", "llm", "evaluation"),
    "seo": ("search", "audit", "visibility", "keyword"),
    "prd": ("write", "spec", "requirements", "feature"),
    "mvp": ("scoping", "scope", "viable", "minimum"),
}

_SYNTHETIC_STEP_OUT_RE = re.compile(r"(?i)^step[_-]?\d+(?:[_-]?output)?$")

_SKILL_TOKEN_CACHE: Dict[
    Tuple[str, str],
    Tuple[set[str], set[str], List[str], set[str], set[str]],
] = {}

_TRADING_SKILL_RE = re.compile(
    r"(?i)(?:^(?:stockbee|staskh|ibd|trader|manifoldbt|parabolic-short|pair-trade|trade-hypothesis|"
    r"pead-screener|chart-ema|news-reaction-failure|report-stock|"
    r"futures-position|cot-contrarian|uptrend-analyzer|downtrend-duration|scanner-bullish|crypto-|ib-trades|ib-report|ib-create|ib-find)\b|"
    r"\b(?:us\s+stocks?|us\s+equities|ohlcv|for\s+a\s+stock|stock\s+price|earnings\s+dates|eps\s+estimates|"
    r"short\s+trade|backtest|momentum\s+burst|bullish|bearish|futures\s+contracts?|cryptocurrency|on-chain|detector\s+tickets)\b)"
)
_TRADING_QUERY_RE = re.compile(
    r"(?i)\b(?:stocks?|equit(?:y|ies)|trading|trader|trades|ohlcv|tickers?|earnings|eps|portfolio|"
    r"bullish|bearish|breakout|screener|backtest|futures|forex|options|crypto\w*|bitcoin|ethereum|defi|"
    r"candlestick|sharpe|drawdown|hedge|quant|alpha|market\s+cap|short\s+squeeze)\b"
)

_ACCOUNTING_SKILL_NAMES = frozenset(
    {
        "payroll-prep",
        "finance-close-checklist",
        "close-month",
        "month-end-prep",
        "finance-variance-analysis",
        "finance-reconciliation",
    }
)
_ACCOUNTING_QUERY_RE = re.compile(
    r"(?i)\b(?:payroll|wages?|salary|salaries|timesheets?|month-end|close\s+the\s+books|general\s+ledger|"
    r"journal\s+entr(?:y|ies)|accounts?\s+(?:payable|receivable)|balance\s+sheet|income\s+statement|p&l|"
    r"fp&a|budget\s+vs\.?\s+actuals?|financial\s+close|gaap|ifrs|bookkeeping|tax\s+filing)\b"
)

_VIDEO_SKILL_RE = re.compile(r"(?i)^(?:video-creation|video-making|video-interaction-mapper|ketchup-video)$")
_VIDEO_QUERY_RE = re.compile(r"(?i)\b(?:videos?|footage|clips?|mp4|ffmpeg|voiceover|reels?|storyboard|film)\b")

_AGENT_MEMORY_SKILL_NAMES = frozenset(
    {
        "correct",
        "update",
        "import-memory",
        "diagnosing-superpowers",
        "smart-explore",
        "mem-search",
        "knowledge-agent",
        "poteto-help",
        "built-in-browser",
        "file-reading",
    }
)
_AGENT_MEMORY_QUERY_RE = re.compile(
    r"(?i)\b(?:ai-memory|agent\s+memory|persistent\s+memory|accumulated\s+project\s+memory|wiki\s+memory|"
    r"superpowers?|poteto|pstack|built-in\s+browser|claude\s+desktop|refresh\s+memory|mistakes\s+agents)\b"
)

_AUTOPILOT_CONNECTOR_SKILLS = frozenset(
    {
        "report-pack",
        "call-list",
        "ticket-deflector",
        "restock",
    }
)
_AUTOPILOT_QUERY_RE = re.compile(
    r"(?i)\b(?:report\s+pack|recurring\s+report|today['\u2019]s\s+call\s+list|shopify|stripe|paypal|square|forwarded\s+customer\s+email)\b"
)

_SKILL_AUTHOR_QUERY_RE = re.compile(r"(?i)\b(?:skills?|skillfoundry|plugin|cowork\s+plugin)\b")
_REPLICA_QUERY_RE = re.compile(r"(?i)\b(?:replica\w*|clone|copycat|recreate\s+(?:an?\s+)?app)\b")
_CAD_3D_QUERY_RE = re.compile(r"(?i)\b(?:3d|cad|mesh|point\s+clouds?|stl|solidworks|blender|freecad|geometry|gpu\s+shader)\b")
_DELIVERABLE_VERB_RE = re.compile(
    r"(?i)\b(?:plan|design|draft|write|build|create|review|verify|audit|model|estimate|profile|define|"
    r"prepare|inspect|assess|resequence|map|identify|score|organize|compare|query|visualize|extract|document|choose|explore|set|specify|trace|check|isolate|tighten)\b"
)

_EXCEL_QUERY_RE = re.compile(r"(?i)\b(?:excel|xlsx|workbook|spreadsheet)\b")
_EXCEL_SKILL_RE = re.compile(r"(?i)\b(?:xlsx|excel|spreadsheet|workbook)\b")
_WORD_QUERY_RE = re.compile(r"(?i)(?:\bdocx\b|\bword\s+(?:report|document|template|handbook|file|memo|brief|summary)\b)")
_WORD_SKILL_RE = re.compile(r"(?i)\b(?:docx|word\s+document|\.docx)\b")
_PPTX_QUERY_RE = re.compile(r"(?i)\b(?:powerpoint|pptx|slide\s+deck|board\s+slides?|lecture\s+deck|presentation\s+deck)\b")
_PPTX_SKILL_RE = re.compile(r"(?i)\b(?:pptx|potx|powerpoint|slide\s+decks?)\b")
_SQL_QUERY_RE = re.compile(r"(?i)\b(?:sql|postgresql|postgres|sqlite|mysql|bigquery|snowflake)\b")
_SQL_SKILL_RE = re.compile(r"(?i)\b(?:sql|postgresql|postgres|query|queries|database|schema)\b")


def _morph_stems(clean: str) -> List[str]:
    """Generate lightweight deterministic morphological stems so verb/gerund/noun forms align."""
    if clean in ("shipping", "building", "marketing", "accounting", "engineering", "training", "onboarding"):
        return []
    stems: List[str] = []
    if len(clean) >= 5 and clean.endswith("ies"):
        stems.append(clean[:-3] + "y")
    if len(clean) >= 6 and clean.endswith("ing"):
        base = clean[:-3]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] in "bdfglmnprstvz":
            stems.append(base[:-1])
        stems.append(base)
        if not base.endswith(("e", "y", "i")):
            stems.append(base + "e")
    if len(clean) >= 7 and clean.endswith("tion"):
        if clean.endswith("ization") and len(clean) >= 9:
            stems.append(clean[:-7] + "ize")
        elif clean.endswith("ation") and len(clean) >= 8:
            stems.append(clean[:-5] + "e")
            stems.append(clean[:-5])
        elif clean.endswith("estion"):
            stems.append(clean[:-3])
    if len(clean) >= 6 and clean.endswith("er") and not clean.endswith(("eer", "ier", "ver", "ter", "der", "per")):
        base = clean[:-2]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] in "bdfglmnprst":
            stems.append(base[:-1])
        stems.append(base)
    if clean in ("statistical", "statistics", "stats"):
        stems.extend(("statistical", "statistics", "stats"))
    elif clean in ("synthesis", "synthesize", "synthesizing"):
        stems.extend(("synthesis", "synthesize"))
    return [s for s in stems if len(s) >= 3 and s != clean]


def _build_focused_fts_query(query_text: str, subtask: SubtaskSpec, has_explicit_req: bool = False) -> str:
    """Build a stopword-free, stem-and-alias-enriched FTS5 query keeping all original query tokens first."""
    out_prefix = subtask.output if (has_explicit_req and not _SYNTHETIC_STEP_OUT_RE.match(subtask.output or "")) else ""
    base_tokens = extract_capability_tokens(f"{out_prefix} {query_text}".strip())
    primaries: List[str] = []
    expansions: List[str] = []
    for tok in base_tokens:
        clean = re.sub(r"[^a-z0-9_]", "", tok.lower())
        if len(clean) >= 2 and clean not in primaries:
            primaries.append(clean)
        for st in _morph_stems(clean):
            if st not in primaries and st not in expansions:
                expansions.append(st)
        for syn in _FORMAT_AND_TECH_SYNONYMS.get(clean, ()):
            if syn not in primaries and syn not in expansions:
                expansions.append(syn)
    combined: List[str] = list(primaries)
    for ex in expansions:
        if ex not in combined:
            combined.append(ex)
    return " ".join(combined[:24])


def _expanded_token_set(text: str) -> set[str]:
    toks = set(extract_capability_tokens(text))
    extra: set[str] = set()
    for t in toks:
        clean = re.sub(r"[^a-z0-9_]", "", t.lower())
        if clean:
            extra.add(clean)
            extra.update(_morph_stems(clean))
            extra.update(_FORMAT_AND_TECH_SYNONYMS.get(clean, ()))
    return toks | extra


def _domain_specificity_factors(skill_row: Dict[str, Any], query_context: str) -> Tuple[float, float]:
    """Return (coverage_multiplier, profile_multiplier) enforcing vertical preconditions & deliverable alignment."""
    sname = str(skill_row["name"]).lower()
    desc = str(skill_row.get("description") or "")
    skill_header = f"{sname} {desc}"
    q_low = (query_context or "").lower()

    cov_mult = 1.0
    prof_mult = 1.0

    # 1. Closed vertical preconditions: Equities/Trading/Crypto, Accounting/Payroll, and Video Production
    if _TRADING_SKILL_RE.search(skill_header) and not _TRADING_QUERY_RE.search(q_low):
        cov_mult *= 0.12
        prof_mult *= 0.35
    if sname in _ACCOUNTING_SKILL_NAMES and not _ACCOUNTING_QUERY_RE.search(q_low):
        cov_mult *= 0.18
        prof_mult *= 0.40
    if _VIDEO_SKILL_RE.match(sname) and not _VIDEO_QUERY_RE.search(q_low):
        cov_mult *= 0.12
        prof_mult *= 0.35

    # 2. Specific third-party app / vendor wrappers
    if sname.startswith("cli-anything-"):
        app_slug = sname[len("cli-anything-"):].replace("-", " ")
        app_head = app_slug.split()[0] if app_slug else ""
        if "cli-anything" not in q_low and (not app_head or app_head not in q_low):
            cov_mult *= 0.12
            prof_mult *= 0.35
    elif sname.startswith("figma-") and "figma" not in q_low:
        cov_mult *= 0.15
        prof_mult *= 0.40
    elif sname == "3d-cad" and not _CAD_3D_QUERY_RE.search(q_low):
        cov_mult *= 0.15
        prof_mult *= 0.40
    elif sname == "migrate-to-shoehorn" and "shoehorn" not in q_low:
        cov_mult *= 0.12
        prof_mult *= 0.35

    # 3. Meta skill-authoring, internal agent-memory utilities, connected inbox autopilots, app-cloning suite, & passive principles
    if (sname.endswith("-skill") or sname.startswith("skill-")) and not _SKILL_AUTHOR_QUERY_RE.search(q_low):
        cov_mult *= 0.15
        prof_mult *= 0.40
    elif (sname.startswith("ai-memory-") or sname in _AGENT_MEMORY_SKILL_NAMES) and not _AGENT_MEMORY_QUERY_RE.search(q_low):
        cov_mult *= 0.15
        prof_mult *= 0.38
    elif sname in _AUTOPILOT_CONNECTOR_SKILLS and not _AUTOPILOT_QUERY_RE.search(q_low):
        cov_mult *= 0.22
        prof_mult *= 0.45
    elif sname.startswith("replica-") and not _REPLICA_QUERY_RE.search(q_low):
        cov_mult *= 0.22
        prof_mult *= 0.50
    elif sname.startswith("principle-") and _DELIVERABLE_VERB_RE.search(q_low):
        cov_mult *= 0.42
        prof_mult *= 0.65

    # 4. Explicit output artifact format constraints checked against primary skill purpose (name + description)
    if _EXCEL_QUERY_RE.search(q_low):
        if _EXCEL_SKILL_RE.search(skill_header):
            cov_mult *= 1.22
        else:
            cov_mult *= 0.42
            prof_mult *= 0.45
    if _WORD_QUERY_RE.search(q_low):
        if _WORD_SKILL_RE.search(skill_header):
            cov_mult *= 1.22
        else:
            cov_mult *= 0.42
            prof_mult *= 0.45
    if _PPTX_QUERY_RE.search(q_low) and "figma" not in q_low:
        if _PPTX_SKILL_RE.search(skill_header):
            cov_mult *= 1.22
        else:
            cov_mult *= 0.42
            prof_mult *= 0.45
    if _SQL_QUERY_RE.search(q_low):
        if _SQL_SKILL_RE.search(skill_header):
            cov_mult *= 1.15
        else:
            cov_mult *= 0.48
            prof_mult *= 0.55

    return cov_mult, prof_mult


def _get_cached_skill_tokens(
    skill_row: Dict[str, Any],
    manifest: Dict[str, Any],
) -> Tuple[set[str], set[str], List[str], set[str], set[str]]:
    sname = str(skill_row["name"])
    chash = str(skill_row.get("content_hash") or "")
    caps_tuple = tuple(manifest.get("capabilities") or ())
    outs_tuple = tuple(manifest.get("outputs") or ())
    cache_key = (sname, f"{chash}:{len(caps_tuple)}:{len(outs_tuple)}")
    cached = _SKILL_TOKEN_CACHE.get(cache_key)
    if cached is not None:
        return cached

    caps = " ".join(caps_tuple)
    outs = " ".join(outs_tuple)
    name_str = sname.replace("-", " ").replace("_", " ")
    desc_str = str(skill_row.get("description") or "")
    hay = f"{name_str} {desc_str} {skill_row.get('skill_card', '')} {skill_row.get('tags', '')} {caps} {outs}"

    raw_hay_toks = set(extract_capability_tokens(hay))
    hay_toks = _expanded_token_set(hay)
    raw_name_parts = [p for p in re.split(r"[-_\s]+", sname.lower()) if len(p) >= 2]
    name_toks = _expanded_token_set(name_str)
    name_desc_toks = _expanded_token_set(f"{name_str} {desc_str}")

    entry = (raw_hay_toks, hay_toks, raw_name_parts, name_toks, name_desc_toks)
    if len(_SKILL_TOKEN_CACHE) > 4096:
        _SKILL_TOKEN_CACHE.clear()
    _SKILL_TOKEN_CACHE[cache_key] = entry
    return entry


def _subtask_coverage_score(skill_row: Dict[str, Any], manifest: Dict[str, Any], subtask: SubtaskSpec, has_explicit_req: bool) -> float:
    """Proportional, name-and-description-aligned capability coverage in [0.0, 1.0]."""
    raw_req_toks = set(extract_capability_tokens(subtask.text))
    raw_out_toks = set(extract_capability_tokens(subtask.output)) if has_explicit_req else set()
    req_toks = _expanded_token_set(subtask.text)
    out_toks = _expanded_token_set(subtask.output) if has_explicit_req else set()
    if not req_toks and not out_toks:
        return 0.0 if has_explicit_req else 1.0

    raw_hay_toks, hay_toks, raw_name_parts, name_toks, name_desc_toks = _get_cached_skill_tokens(skill_row, manifest)
    if not hay_toks:
        return 0.0

    all_query_toks = req_toks | out_toks
    overlap_all = len(req_toks & hay_toks)
    if overlap_all == 0 and len(out_toks & hay_toks) == 0:
        return 0.0
    # Guard against accidental secondary-synonym false positives when zero direct/stem tokens match
    raw_and_stem_q = raw_req_toks | raw_out_toks | {st for t in (raw_req_toks | raw_out_toks) for st in _morph_stems(t)}
    raw_and_stem_h = raw_hay_toks | {st for t in raw_hay_toks for st in _morph_stems(t)}
    has_direct_or_format_hit = bool(raw_and_stem_q & raw_and_stem_h) or any(
        t in _FORMAT_AND_TECH_SYNONYMS for t in (raw_req_toks | raw_out_toks)
    )
    if not has_direct_or_format_hit:
        return 0.0

    intent_ratio = min(1.0, overlap_all / max(1, min(5, len(req_toks))))
    desc_ratio = min(1.0, len(req_toks & name_desc_toks) / max(1, min(4, len(req_toks))))
    # Normalize by max(2, len(raw_name_parts)) so 1-word generic names ('signup') don't outscore 2-word domain skills ('ux-copy')
    denom = max(2, len(raw_name_parts))
    raw_name_hits = sum(1 for p in raw_name_parts if p in all_query_toks)
    expanded_name_hits = len(all_query_toks & name_toks)
    name_alignment = min(
        1.0,
        0.70 * (raw_name_hits / denom) + 0.30 * min(1.0, expanded_name_hits / denom),
    )

    if out_toks:
        out_ratio = min(1.0, len(out_toks & name_desc_toks) / max(1, min(2, len(out_toks))))
        out_any = min(1.0, len(out_toks & hay_toks) / max(1, min(2, len(out_toks))))
        raw_sc = 0.32 * max(out_ratio, 0.75 * out_any) + 0.40 * desc_ratio + 0.14 * intent_ratio + 0.14 * name_alignment
    else:
        raw_sc = 0.52 * desc_ratio + 0.26 * intent_ratio + 0.22 * name_alignment

    base_cov = min(1.0, 0.35 + 0.65 * raw_sc)
    q_ctx = f"{subtask.text} {subtask.output if has_explicit_req else ''}".strip()
    cov_mult, _ = _domain_specificity_factors(skill_row, q_ctx)
    return round(min(1.0, max(0.0, base_cov * cov_mult)), 4)


def _retrieve_and_rank_for_query(
    query_text: str,
    subtask: SubtaskSpec,
    *,
    has_explicit_req: bool,
    skills_by_name: Dict[str, Dict[str, Any]],
    catalog_by_name: Dict[str, Dict[str, Any]],
    outcomes_by_skill: Dict[str, Dict[str, int]],
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    allowed_tools: set[str],
    denied_tools: set[str],
    model_profile: str,
    token_budget: int,
    no_truncation: bool = False,
    allowed_restricted: bool = False,
) -> Tuple[List[Dict[str, Any]], Optional[List[float]]]:
    """Run hybrid dense + FTS5 retrieval for one subtask and score every candidate with U02 expected-success math."""
    query_vec: Optional[List[float]] = None
    if client is not None and hasattr(client, "embed"):
        try:
            query_vec = client.embed(query_text, model=cfg.embed_model, keep_alive=cfg.embed_keep_alive)
        except Exception:
            query_vec = None

    # Dense scores & 1-based ranks
    dense_scores: Dict[str, float] = {}
    if query_vec is not None:
        for sname, srow in skills_by_name.items():
            if sname not in catalog_by_name:
                continue
            vec = srow.get("embedding_vec") or []
            dense_scores[sname] = cosine_similarity(query_vec, vec) if vec else 0.0
    dense_order = sorted(dense_scores.keys(), key=lambda n: (-dense_scores[n], n))
    dense_ranks = {n: i for i, n in enumerate(dense_order, start=1)}

    # FTS5 BM25 scores & 1-based ranks (using stopword-free high-IDF domain query)
    fts_query = _build_focused_fts_query(query_text, subtask, has_explicit_req=has_explicit_req) or query_text
    fts_hits = db.fts_search(fts_query, limit=80)
    fts_scores = {n: float(sc) for n, sc in fts_hits if n in catalog_by_name}
    fts_order = sorted(fts_scores.keys(), key=lambda n: (-fts_scores[n], n))
    fts_ranks = {n: i for i, n in enumerate(fts_order, start=1)}

    candidate_names = set(dense_order[:60]) | set(fts_ranks.keys())
    if not candidate_names and query_vec is not None:
        candidate_names = set(dense_order[:20])

    ranked: List[Dict[str, Any]] = []
    over_budget_matches: List[Dict[str, Any]] = []

    for sname in candidate_names:
        srow = skills_by_name[sname]
        crec = catalog_by_name[sname]
        manifest = crec["manifest"]

        # Hard tool & profile eligibility checks (union manifest + cached SKILL.md frontmatter)
        from skillfoundry.composition import _skill_required_tools

        req_tools = {str(t).lower() for t in (manifest.get("required_tools") or [])} | _skill_required_tools(srow)
        if req_tools & denied_tools:
            continue
        if (allowed_restricted or allowed_tools) and not (req_tools <= allowed_tools):
            continue
        profiles = [str(p).lower() for p in (manifest.get("profiles") or [])]
        if not profiles or "*" in profiles or "default" in profiles or model_profile.lower() in profiles:
            profile_fit = 1.0
        elif any(p in model_profile.lower() for p in profiles):
            profile_fit = 0.85
        else:
            profile_fit = 0.50

        q_ctx = f"{subtask.text} {subtask.output if has_explicit_req else ''}".strip()
        _, prof_mult = _domain_specificity_factors(srow, q_ctx)
        profile_fit = round(min(1.0, max(0.0, profile_fit * prof_mult)), 4)

        secs = manifest.get("sections") or []
        full_cost = int(srow.get("token_est") or sum(int(s["token_est"]) for s in secs) or 1)
        mand_cost = full_cost
        mand_sections = [str(s["id"]) for s in secs] or ["instructions"]
        if len(secs) >= 2 and not no_truncation:
            mand_only = [s for s in secs if bool(s.get("mandatory"))]
            if mand_only:
                mc = sum(int(s["token_est"]) for s in mand_only)
                if 0 < mc <= token_budget:
                    mand_cost = mc
                    mand_sections = [str(s["id"]) for s in mand_only]

        if full_cost <= token_budget:
            eff_cost = full_cost
            eff_sections = [str(s["id"]) for s in secs] or ["instructions"]
        else:
            # Try progressive mandatory-only section loading when multi-sectioned unless no_truncation was requested
            if len(secs) >= 2 and not no_truncation:
                sel = select_sections_within_budget(
                    [{"id": s["id"], "tokens": s["token_est"], "mandatory": s["mandatory"]} for s in secs],
                    budget=token_budget,
                    approved=True,
                )
                if sel["action"] == "ok":
                    eff_cost = int(sel["cost"])
                    eff_sections = list(sel["loaded_sections"])
                    mand_cost = min(mand_cost, eff_cost)
                else:
                    over_budget_matches.append({"skill": sname, "required_tokens": full_cost})
                    continue
            else:
                over_budget_matches.append({"skill": sname, "required_tokens": full_cost})
                continue

        cov = _subtask_coverage_score(srow, manifest, subtask, has_explicit_req=has_explicit_req)
        if cov <= 0.0 and query_vec is not None and dense_scores.get(sname, 0.0) >= 0.66:
            # Monotonic floor below any lexical match (>= 0.35) so pure semantic synonyms aren't dropped but never invert lexical matches
            cov = 0.25
        if (
            has_explicit_req
            and cov <= 0.0
            and fts_ranks.get(sname, 999) > 15
            and (query_vec is None or dense_scores.get(sname, 0.0) < 0.54)
        ):
            continue

        oc = outcomes_by_skill.get(sname, {"worked": 0, "used_and_failed": 0, "wrong_match": 0})
        wins = max(0, int(oc.get("worked", 0)))
        losses = max(0, int(oc.get("used_and_failed", 0)))
        wrong = max(0, int(oc.get("wrong_match", 0)))
        tot = wins + losses + wrong
        reliability = (wins + 1.0) / (tot + 2.0) if tot > 0 else 0.5

        cos_val = dense_scores.get(sname) if query_vec is not None else None
        d_rank = dense_ranks.get(sname) if query_vec is not None else None
        l_rank = fts_ranks.get(sname)
        if cos_val is None and l_rank is None:
            continue

        rank_sc = compute_expected_rank_score(
            cosine=cos_val,
            dense_rank=d_rank,
            lexical_rank=l_rank,
            coverage=cov,
            wins=wins,
            losses=losses,
            wrong=wrong,
            profile=profile_fit,
            cost=eff_cost,
            budget=max(1, token_budget),
            reliability=reliability,
        )
        ranked.append(
            {
                "skill": sname,
                "version": int(crec["version"]),
                "package_sha": str(crec["package_sha"]),
                "description": str(srow.get("description") or ""),
                "role": str(srow.get("role") or "domain"),
                "token_est": eff_cost,
                "sections": eff_sections,
                "mandatory_cost": mand_cost,
                "mandatory_sections": mand_sections,
                "cosine_score": round(float(cos_val), 4) if cos_val is not None else 0.0,
                "bm25_score": round(fts_scores.get(sname, 0.0), 4),
                "coverage": round(cov, 4),
                "score": round(rank_sc, 6),
                "outcomes": oc,
            }
        )

    ranked.sort(key=lambda r: (-r["score"], -r["coverage"], r["token_est"], r["skill"]))
    return ranked, query_vec


def _passes_single_activation_gate(
    top1: Dict[str, Any],
    *,
    route_min: float,
    has_explicit_reqs: bool,
    has_dense: bool,
    catalog_size: int,
) -> bool:
    """Require genuine lexical/semantic retrieval evidence on large catalogs so out-of-domain queries abstain."""
    if not has_dense:
        return bool(top1["score"] >= 0.46 and top1["coverage"] > 0.0)
    if has_explicit_reqs or catalog_size < 50:
        eff_min = route_min - 0.08
        return bool(top1["score"] >= eff_min and (top1["coverage"] > 0.0 or top1["cosine_score"] >= 0.56))
    min_bm25 = 1.75 * math.log(max(3, catalog_size))
    return bool(
        top1["score"] >= max(0.625, route_min - 0.015)
        and top1["coverage"] >= 0.45
        and (top1["bm25_score"] >= min_bm25 or top1["cosine_score"] >= 0.575)
    )


def execute_plan_v3(
    db: FoundryDB,
    store: V3Store,
    client: Any,
    cfg: FoundryConfig,
    params: Dict[str, Any],
    *,
    use_judge: bool = True,
    allowed_restricted: bool = False,
    now_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute foundry_plan_v3 (U01 -> U03 -> U02 -> U04 -> U17 cache & adaptive judge) and record sf3_decisions."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    request_id = str(params["request_id"])
    workspace = str(params["workspace"])
    harness = str(params["harness"])
    model = str(params["model"])
    intent = str(params["intent"])
    requirements = list(params.get("requirements") or [])
    allowed_tools_list = list(params.get("allowed_tools") or [])
    denied_tools_list = list(params.get("denied_tools") or [])
    offline = bool(params.get("offline", False))
    allow_discover = bool(params.get("allow_discover", False))
    allow_create = bool(params.get("allow_create", False))
    token_budget = int(params.get("token_budget", 8000))
    max_skills = int(params.get("max_skills", 3))

    flags = get_v3_flags(cfg)
    input_payload = {
        "workspace": workspace,
        "harness": harness,
        "model": model,
        "intent": intent,
        "requirements": requirements,
        "allowed_tools": sorted(allowed_tools_list),
        "denied_tools": sorted(denied_tools_list),
        "offline": offline,
        "allow_discover": allow_discover,
        "allow_create": allow_create,
        "token_budget": token_budget,
        "max_skills": max_skills,
    }
    input_sha = canonical_sha256(input_payload)

    # 1. Idempotency / request_id conflict check
    existing_resp = store.get_existing_decision_by_request(workspace, harness, request_id, input_sha)
    if existing_resp is not None:
        return existing_resp

    # 2. Ensure v3 active catalog is synchronized with active v2 index (with stamp-validated incremental catalog_sha cache)
    active_catalog, cached_skills_by_name, cached_edges, catalog_sha = _load_stamped_catalog_and_skills(
        db, store, cfg, ts_ms
    )

    policy_sha = compute_policy_sha(cfg, flags)
    qcache = PersistentQueryCache(
        store,
        default_ttl_s=int(flags.get("cache_ttl_s", 300)),
        max_entries=int(flags.get("cache_entries", 256)),
    )
    decision_id = f"dec-{hashlib.sha256(f'{workspace}|{harness}|{request_id}|{input_sha}'.encode('utf-8')).hexdigest()[:16]}"

    def _finalize(
        *,
        action: str,
        reason: str,
        plan: List[Dict[str, Any]],
        missing: List[str],
        top3: List[str],
        confidence: Optional[float],
        judge_state: str,
        review_ref: Optional[str] = None,
        all_candidates: Sequence[Dict[str, Any]] = (),
        cacheable: bool = True,
    ) -> Dict[str, Any]:
        est_tok = sum(int(p["cost_tokens"]) for p in plan)
        resp = {
            "ok": True,
            "request_id": request_id,
            "data": {
                "decision_id": decision_id,
                "action": action,
                "reason": reason[:1000] or action,
                "plan": plan,
                "missing": [sanitize_identifier(m, fallback="req") for m in missing][:64],
                "top3": list(dict.fromkeys(top3))[:3],
                "estimated_tokens": est_tok,
                "confidence": round(min(1.0, max(0.0, float(confidence))), 4) if confidence is not None else None,
                "judge": judge_state,
                "review_ref": sanitize_identifier(review_ref) if review_ref else None,
                "policy_sha": policy_sha,
                "catalog_sha": catalog_sha,
            },
        }
        items: List[Dict[str, Any]] = []
        chosen_names = {p["skill"] for p in plan}
        seen_item_skills: set[str] = set()
        for p in plan:
            seen_item_skills.add(p["skill"])
            items.append(
                {
                    "skill": p["skill"],
                    "version": p["version"],
                    "package_sha": p["package_sha"],
                    "chosen": True,
                    "cost": p["cost_tokens"],
                }
            )
        for c in all_candidates:
            cs = c["skill"]
            if cs in seen_item_skills or cs not in catalog_by_name:
                continue
            seen_item_skills.add(cs)
            items.append(
                {
                    "skill": cs,
                    "version": int(catalog_by_name[cs]["version"]),
                    "package_sha": str(catalog_by_name[cs]["package_sha"]),
                    "chosen": cs in chosen_names,
                    "cost": int(c.get("token_est", 0)),
                }
            )
            if len(items) >= 8:
                break

        saved = store.record_decision(
            decision_id=decision_id,
            workspace=workspace,
            request_key=request_id,
            input_sha=input_sha,
            actor=harness,
            model=model,
            policy_sha=policy_sha,
            catalog_sha=catalog_sha,
            intent_clean=" ".join(intent.split())[:1000],
            constraints={
                "requirements": requirements,
                "allowed_tools": allowed_tools_list,
                "denied_tools": denied_tools_list,
                "offline": offline,
                "allow_discover": allow_discover,
                "allow_create": allow_create,
                "max_skills": max_skills,
            },
            action=action,
            reason=reason,
            budget=token_budget,
            response=resp,
            items=items,
            now_ms=ts_ms,
        )
        if cacheable and flags.get("cache"):
            qcache.put(
                namespace="decision",
                scope=workspace,
                payload=input_payload,
                policy_sha=policy_sha,
                catalog_sha=catalog_sha,
                value=resp["data"],
                now_ms=ts_ms,
            )
        if flags.get("prefetch") and (plan or all_candidates):
            try:
                prefetch_for_workspace_context(
                    db,
                    store,
                    cfg,
                    workspace=workspace,
                    policy_sha=policy_sha,
                    catalog_sha=catalog_sha,
                    signals=extract_capability_tokens(intent)[:6],
                    candidate_skills=list(plan) + list(all_candidates[:4]),
                    max_items=6,
                    cap_bytes=int(flags.get("prefetch_cap_bytes", 65536)),
                    now_ms=ts_ms,
                )
            except Exception:
                pass
        return saved

    catalog_by_name = {str(r["skill"]): r for r in active_catalog}

    # 3. Decompose task (U01): check constraints, triviality, ambiguity, and ordered subtasks
    decomp: DecomposedTask = decompose_task(
        intent,
        requirements=requirements,
        allowed_tools=allowed_tools_list,
        denied_tools=denied_tools_list,
        offline=offline,
        token_budget=token_budget,
    )

    if decomp.block_reason:
        return _finalize(
            action="block",
            reason=decomp.block_reason,
            plan=[],
            missing=[],
            top3=[],
            confidence=None,
            judge_state="bypassed",
        )

    if decomp.trivial:
        return _finalize(
            action="abstain",
            reason="trivial_no_skill_needed",
            plan=[],
            missing=[],
            top3=[],
            confidence=None,
            judge_state="bypassed",
        )

    if decomp.ambiguity_reason:
        return _finalize(
            action="clarify",
            reason=decomp.ambiguity_reason,
            plan=[],
            missing=[],
            top3=[],
            confidence=None,
            judge_state="bypassed",
        )

    # 4. Check persistent SQLite decision cache when enabled (U17; survives MCP restarts!)
    if flags.get("cache"):
        cached_data = qcache.get(
            namespace="decision",
            scope=workspace,
            payload=input_payload,
            policy_sha=policy_sha,
            catalog_sha=catalog_sha,
            now_ms=ts_ms,
        )
        if isinstance(cached_data, dict):
            return _finalize(
                action=str(cached_data["action"]),
                reason=str(cached_data["reason"]),
                plan=list(cached_data["plan"]),
                missing=list(cached_data["missing"]),
                top3=list(cached_data["top3"]),
                confidence=cached_data.get("confidence"),
                judge_state="bypassed",
                review_ref=cached_data.get("review_ref"),
                cacheable=False,
            )

    skills_by_name = cached_skills_by_name
    outcomes_by_skill = db.get_current_version_outcomes()
    allowed_set = {t.strip().lower() for t in allowed_tools_list if t and t.strip()}
    denied_set = {t.strip().lower() for t in denied_tools_list if t and t.strip()}
    profile_id = f"{harness}.{model}"
    edges = cached_edges
    route_min = float(flags.get("route_min", 0.64))
    has_explicit_reqs = bool(requirements)
    no_truncation = bool(
        re.search(
            r"(?i)\bno\s+truncation\b|\b(?:load|read)\s+the\s+(?:entire|full|complete)\b",
            intent,
        )
    )

    # Build a flat catalog view for graph dependency expansion
    graph_catalog = [
        {
            "skill": sname,
            "version": int(crec["version"]),
            "approved": True,
            "compatible": True,
            "requires": [
                e["skill"] for e in (crec["manifest"].get("edges") or []) if e.get("relation") == "requires"
            ],
            "conflicts": [
                e["skill"] for e in (crec["manifest"].get("edges") or []) if e.get("relation") == "conflicts"
            ],
            "tokens": int(skills_by_name.get(sname, {}).get("token_est") or 1),
        }
        for sname, crec in catalog_by_name.items()
    ]

    # 5. Multi-subtask composition path (U01 + U02 + U03 + U04 joint optimal assignment)
    if decomp.multi_step:
        per_sub_candidates: List[List[Dict[str, Any]]] = []
        missing_reqs: List[str] = []
        overall_top3: List[str] = []
        over_budget_seen = False

        for sub in decomp.subtasks:
            sub_ranked, qvec = _retrieve_and_rank_for_query(
                sub.text,
                sub,
                has_explicit_req=has_explicit_reqs,
                skills_by_name=skills_by_name,
                catalog_by_name=catalog_by_name,
                outcomes_by_skill=outcomes_by_skill,
                db=db,
                client=client,
                cfg=cfg,
                allowed_tools=allowed_set,
                denied_tools=denied_set,
                model_profile=profile_id,
                token_budget=token_budget,
                no_truncation=no_truncation,
                allowed_restricted=allowed_restricted,
            )
            for c in sub_ranked[:2]:
                if c["skill"] not in overall_top3:
                    overall_top3.append(c["skill"])

            if not sub_ranked and any(
                int(s.get("token_est") or 0) > token_budget
                and _subtask_coverage_score(s, catalog_by_name[sn]["manifest"], sub, has_explicit_reqs) > 0
                for sn, s in skills_by_name.items()
                if sn in catalog_by_name
            ):
                over_budget_seen = True

            eff_min = (route_min - 0.12) if qvec is not None else 0.44
            viable = [
                c
                for c in sub_ranked[:8]
                if c["score"] >= eff_min and (c["coverage"] > 0.0 or c["cosine_score"] >= 0.56)
            ]
            if not viable:
                if sub.required:
                    missing_reqs.append(sub.id)
                per_sub_candidates.append([])
            else:
                per_sub_candidates.append(viable)

        if not missing_reqs and all(per_sub_candidates):
            # Joint bounded search (<= 512 states) maximizing total expected score across distinct skills within token_budget
            best_combo: Optional[Tuple[float, int, List[Dict[str, Any]]]] = None
            any_combo_over_budget = False
            states = 0

            def _pack_combo_within_budget(combo: List[Dict[str, Any]]) -> Optional[Tuple[int, List[Dict[str, Any]]]]:
                total_tok = sum(int(c["token_est"]) for c in combo)
                if total_tok <= token_budget:
                    return total_tok, combo
                if no_truncation:
                    return None
                # U16 progressive section packing across multi-skill plans: trim largest optional sections first
                packed = [dict(c) for c in combo]
                for idx_c in sorted(
                    range(len(packed)),
                    key=lambda i: int(packed[i]["token_est"]) - int(packed[i].get("mandatory_cost", packed[i]["token_est"])),
                    reverse=True,
                ):
                    if total_tok <= token_budget:
                        break
                    cur_tok = int(packed[idx_c]["token_est"])
                    m_tok = int(packed[idx_c].get("mandatory_cost", cur_tok))
                    if m_tok < cur_tok:
                        total_tok -= (cur_tok - m_tok)
                        packed[idx_c]["token_est"] = m_tok
                        packed[idx_c]["sections"] = list(packed[idx_c].get("mandatory_sections") or packed[idx_c]["sections"])
                return (total_tok, packed) if total_tok <= token_budget else None

            def _search(step_idx: int, current: List[Dict[str, Any]], used_set: set[str], tok_sum: int, sc_sum: float) -> None:
                nonlocal best_combo, any_combo_over_budget, states
                if states >= 512:
                    return
                if step_idx == len(per_sub_candidates):
                    states += 1
                    packed_res = _pack_combo_within_budget(current)
                    if packed_res is not None:
                        p_tok, p_items = packed_res
                        if best_combo is None or (round(sc_sum, 6), -p_tok) > (round(best_combo[0], 6), -best_combo[1]):
                            best_combo = (sc_sum, p_tok, p_items)
                    else:
                        any_combo_over_budget = True
                    return
                for cand in per_sub_candidates[step_idx]:
                    if cand["skill"] in used_set:
                        continue
                    _search(
                        step_idx + 1,
                        current + [cand],
                        used_set | {cand["skill"]},
                        tok_sum + int(cand["token_est"]),
                        sc_sum + float(cand["score"]),
                    )

            _search(0, [], set(), 0, 0.0)

            chosen_steps: List[Dict[str, Any]] = []
            step_scores: List[float] = []
            if best_combo is not None:
                for c_item, sub in zip(best_combo[2], decomp.subtasks):
                    chosen_steps.append(
                        {
                            "skill": c_item["skill"],
                            "version": c_item["version"],
                            "package_sha": c_item["package_sha"],
                            "step_id": f"s{len(chosen_steps) + 1}",
                            "sections": c_item["sections"],
                            "covers": [sub.id],
                            "after": [f"s{len(chosen_steps)}"] if chosen_steps else [],
                            "cost_tokens": int(c_item["token_est"]),
                        }
                    )
                    step_scores.append(float(c_item["score"]))
            elif any_combo_over_budget:
                over_budget_seen = True
                missing_reqs = [s.id for s in decomp.subtasks if s.required]
            else:
                # Fallback when only 1 single skill in the vault covers all subtasks
                shared = per_sub_candidates[0][0]
                if int(shared["token_est"]) <= token_budget:
                    chosen_steps = [
                        {
                            "skill": shared["skill"],
                            "version": shared["version"],
                            "package_sha": shared["package_sha"],
                            "step_id": "s1",
                            "sections": shared["sections"],
                            "covers": [s.id for s in decomp.subtasks],
                            "after": [],
                            "cost_tokens": int(shared["token_est"]),
                        }
                    ]
                    step_scores = [float(shared["score"])]
                else:
                    over_budget_seen = True
                    missing_reqs = [s.id for s in decomp.subtasks if s.required]
        else:
            chosen_steps = []
            step_scores = []

        if missing_reqs:
            if over_budget_seen:
                return _finalize(
                    action="block",
                    reason="budget",
                    plan=[],
                    missing=missing_reqs,
                    top3=overall_top3,
                    confidence=None,
                    judge_state="bypassed",
                )
            return _finalize(
                action="abstain",
                reason="missing_required_capability",
                plan=[],
                missing=missing_reqs,
                top3=overall_top3,
                confidence=None,
                judge_state="bypassed",
            )

        # Verify graph dependencies, conflicts, max_skills, and total budget across the composed sequence
        chosen_cost_by_skill = {st["skill"]: int(st["cost_tokens"]) for st in chosen_steps}
        effective_graph_catalog = [
            {**g, "tokens": chosen_cost_by_skill.get(str(g["skill"]), int(g["tokens"]))}
            for g in graph_catalog
        ]
        dep_res = resolve_skill_dependencies(
            [st["skill"] for st in chosen_steps],
            effective_graph_catalog,
            edges=edges,
            max_skills=max_skills,
            budget=token_budget,
        )
        if dep_res.action == "block":
            return _finalize(
                action="block",
                reason=dep_res.reason,
                plan=[],
                missing=dep_res.missing,
                top3=overall_top3,
                confidence=None,
                judge_state="bypassed",
            )

        # Verify I/O handoff contracts via v3.composer.compose_skill_sequence whenever chosen skills declare explicit inputs/outputs
        declared_io = any(
            bool((catalog_by_name[sn]["manifest"].get("inputs") or []))
            for sn in dep_res.skills
            if sn in catalog_by_name
        )
        if declared_io and len(dep_res.skills) >= 2:
            step_cov_map = {st["skill"]: list(st.get("covers") or []) for st in chosen_steps}
            composer_items: List[Dict[str, Any]] = []
            mand_ids: List[str] = []
            for idx_s, sn in enumerate(dep_res.skills):
                crec = catalog_by_name[sn]
                m = crec["manifest"]
                cov_ids = step_cov_map.get(sn) or [f"step-{idx_s + 1}"]
                for cid in cov_ids:
                    if cid not in mand_ids:
                        mand_ids.append(cid)
                composer_items.append(
                    {
                        "skill": sn,
                        "approved": True,
                        "compatible": True,
                        "provides": cov_ids,
                        "inputs": list(m.get("inputs") or []),
                        "outputs": list(m.get("outputs") or []),
                        "requires": [e["skill"] for e in (m.get("edges") or []) if e.get("relation") == "requires"],
                        "conflicts": [e["skill"] for e in (m.get("edges") or []) if e.get("relation") == "conflicts"],
                        "tokens": chosen_cost_by_skill.get(sn, int(skills_by_name.get(sn, {}).get("token_est") or 1)),
                    }
                )
            # Supply first skill's explicit inputs as initial user artifacts if present so downstream handoffs are strictly verified
            first_inputs = list(catalog_by_name[dep_res.skills[0]]["manifest"].get("inputs") or [])
            initial_art = first_inputs[0] if len(first_inputs) == 1 else None
            # Only enforce strict handoff block when downstream steps require inputs that are neither initial nor produced upstream
            handoff_res = compose_skill_sequence(
                composer_items,
                mandatory=mand_ids,
                initial_input=initial_art,
                budget=token_budget,
                max_skills=max_skills,
                max_search_states=int(flags.get("max_search_states", 512)),
                edges=edges,
            )
            if handoff_res["action"] == "block" and handoff_res.get("reason") == "handoff":
                # Check if any downstream skill explicitly specifies an input incompatible with upstream outputs
                produced: set[str] = set(first_inputs)
                incompatible_handoff = False
                for sn in dep_res.skills:
                    m = catalog_by_name[sn]["manifest"]
                    req_in = {str(x).lower() for x in (m.get("inputs") or [])}
                    out_set = {str(x).lower() for x in (m.get("outputs") or [])}
                    if req_in and not (req_in <= produced):
                        incompatible_handoff = True
                        break
                    produced |= out_set
                if incompatible_handoff:
                    return _finalize(
                        action="block",
                        reason="handoff",
                        plan=[],
                        missing=missing_reqs,
                        top3=overall_top3,
                        confidence=None,
                        judge_state="bypassed",
                    )
            elif handoff_res["action"] in ("select", "compose") and handoff_res.get("skills"):
                dep_res.skills = list(handoff_res["skills"])

        # Rebuild ordered plan if prerequisite skills were prepended by graph resolution
        by_step_skill = {st["skill"]: st for st in chosen_steps}
        final_plan: List[Dict[str, Any]] = []
        for idx, sname in enumerate(dep_res.skills, start=1):
            if sname in by_step_skill:
                st = dict(by_step_skill[sname])
                st["step_id"] = f"s{idx}"
                st["after"] = [f"s{idx - 1}"] if idx > 1 else []
                final_plan.append(st)
            else:
                crec = catalog_by_name[sname]
                srow = skills_by_name[sname]
                secs = [str(s["id"]) for s in (crec["manifest"].get("sections") or [])] or ["instructions"]
                final_plan.append(
                    {
                        "skill": sname,
                        "version": int(crec["version"]),
                        "package_sha": str(crec["package_sha"]),
                        "step_id": f"s{idx}",
                        "sections": secs,
                        "covers": [],
                        "after": [f"s{idx - 1}"] if idx > 1 else [],
                        "cost_tokens": int(srow.get("token_est") or 1),
                    }
                )

        final_action = "select" if len(final_plan) == 1 else "compose"
        avg_conf = sum(step_scores) / max(1, len(step_scores))
        return _finalize(
            action=final_action,
            reason="composed_sequence" if final_action == "compose" else "covers_requirements",
            plan=final_plan,
            missing=[],
            top3=overall_top3,
            confidence=avg_conf,
            judge_state="bypassed",
        )

    # 6. Single-objective path (U02 + U17 adaptive judge + optional U05/U08 staged fallback)
    sub0 = decomp.subtasks[0]
    query_str = f"{intent} {' '.join(decomp.mandatory_terms)}".strip()
    ranked, qvec = _retrieve_and_rank_for_query(
        query_str,
        sub0,
        has_explicit_req=has_explicit_reqs,
        skills_by_name=skills_by_name,
        catalog_by_name=catalog_by_name,
        outcomes_by_skill=outcomes_by_skill,
        db=db,
        client=client,
        cfg=cfg,
        allowed_tools=allowed_set,
        denied_tools=denied_set,
        model_profile=profile_id,
        token_budget=token_budget,
        no_truncation=no_truncation,
        allowed_restricted=allowed_restricted,
    )
    top3 = [c["skill"] for c in ranked[:3]]

    # Check if budget was the sole reason zero candidates survived
    if not ranked and catalog_by_name:
        any_cov_over_budget = any(
            int(s.get("token_est") or 0) > token_budget
            and _subtask_coverage_score(s, catalog_by_name[sn]["manifest"], sub0, has_explicit_reqs) > 0
            for sn, s in skills_by_name.items()
            if sn in catalog_by_name
        )
        if any_cov_over_budget:
            return _finalize(
                action="block",
                reason="budget",
                plan=[],
                missing=[],
                top3=[],
                confidence=None,
                judge_state="bypassed",
            )

    judge_state = "bypassed"
    winner: Optional[Dict[str, Any]] = None

    if ranked:
        top1 = ranked[0]
        top2 = ranked[1] if len(ranked) > 1 else None
        cos1 = top1["cosine_score"]
        margin = cos1 - (top2["cosine_score"] if top2 else 0.0)
        skip_cos = float(flags.get("judge_skip_cosine", 0.80))
        skip_margin = float(flags.get("judge_skip_margin", 0.14))

        if use_judge and cfg.judge_enabled and client is not None and hasattr(client, "chat"):
            if qvec is not None and cos1 >= skip_cos and margin >= skip_margin:
                judge_state = "bypassed"
                winner = top1
            else:
                shortlist = [
                    {
                        "name": c["skill"],
                        "role": c["role"],
                        "description": c["description"],
                        "outcomes": c["outcomes"],
                    }
                    for c in ranked[: cfg.judge_top_n]
                ]
                jres = judge_candidates(client, cfg, intent, shortlist)
                if jres.used:
                    if jres.pick:
                        judge_state = "picked"
                        winner = next((c for c in ranked if c["skill"] == jres.pick), None)
                    else:
                        judge_state = "rejected"
                        winner = None
                else:
                    judge_state = "unavailable" if jres.error else "bypassed"
                    if _passes_single_activation_gate(
                        top1,
                        route_min=route_min,
                        has_explicit_reqs=has_explicit_reqs,
                        has_dense=(qvec is not None),
                        catalog_size=len(catalog_by_name),
                    ):
                        winner = top1
        else:
            if _passes_single_activation_gate(
                top1,
                route_min=route_min,
                has_explicit_reqs=has_explicit_reqs,
                has_dense=(qvec is not None),
                catalog_size=len(catalog_by_name),
            ):
                winner = top1

    if winner is not None:
        top3 = [winner["skill"], *[s for s in top3 if s != winner["skill"]]][:3]
        effective_single_graph = [
            {**g, "tokens": int(winner["token_est"]) if str(g["skill"]) == winner["skill"] else int(g["tokens"])}
            for g in graph_catalog
        ]
        dep_res = resolve_skill_dependencies(
            [winner["skill"]],
            effective_single_graph,
            edges=edges,
            max_skills=max_skills,
            budget=token_budget,
        )
        if dep_res.action == "block":
            return _finalize(
                action="block",
                reason=dep_res.reason,
                plan=[],
                missing=dep_res.missing,
                top3=top3,
                confidence=None,
                judge_state=judge_state,
                all_candidates=ranked,
            )

        plan_steps: List[Dict[str, Any]] = []
        for idx, sname in enumerate(dep_res.skills, start=1):
            crec = catalog_by_name[sname]
            srow = skills_by_name[sname]
            secs = winner["sections"] if sname == winner["skill"] else (
                [str(s["id"]) for s in (crec["manifest"].get("sections") or [])] or ["instructions"]
            )
            tok = int(winner["token_est"]) if sname == winner["skill"] else int(srow.get("token_est") or 1)
            covers = [sub0.id] if (has_explicit_reqs and sname == winner["skill"]) else []
            plan_steps.append(
                {
                    "skill": sname,
                    "version": int(crec["version"]),
                    "package_sha": str(crec["package_sha"]),
                    "step_id": f"s{idx}",
                    "sections": secs,
                    "covers": covers,
                    "after": [f"s{idx - 1}"] if idx > 1 else [],
                    "cost_tokens": tok,
                }
            )
        act = "select" if len(plan_steps) == 1 else "compose"
        return _finalize(
            action=act,
            reason=f"covers_{sanitize_identifier(sub0.output)}" if has_explicit_reqs else "matched_active_skill",
            plan=plan_steps,
            missing=[],
            top3=top3,
            confidence=winner["score"],
            judge_state=judge_state,
            all_candidates=ranked,
        )

    # 7. Optional stage-only Discovery (U05 via v3.expansion) or Creation (U08 via v3.expansion) -> action='pending'
    missing_list = [sub0.id] if has_explicit_reqs else []
    if allow_discover and not offline:
        dres = discover_skills(db, client, cfg, intent, limit=5, offline=offline, skip_if_local_hit=False)
        eligible_ext = [c for c in dres.candidates if not c.get("already_in_vault")]
        if eligible_ext:
            # Score discovered external candidates via v3.expansion.selective_discover_v3 (usefulness 88% > popularity 12%)
            approved_srcs = [str(c.get("source_id") or "external") for c in eligible_ext]
            reg_entries = [
                {
                    "source": str(c.get("source_id") or "external"),
                    "skill": str(c.get("name") or c.get("id")),
                    "description": str(c.get("description") or ""),
                    "stars": int(c.get("stars") or 0),
                }
                for c in eligible_ext
            ]
            sel_disc = selective_discover_v3(
                intent=intent,
                mandatory=[sub0.output] if has_explicit_reqs else [],
                catalog=[],
                discovery_allowed=True,
                offline=offline,
                approved_sources=approved_srcs,
                registry_entries=reg_entries,
            )
            chosen_ext = eligible_ext[0]
            if sel_disc.get("candidates"):
                top_name = sel_disc["candidates"][0]
                chosen_ext = next(
                    (c for c in eligible_ext if str(c.get("name") or c.get("id")) == top_name),
                    eligible_ext[0],
                )
            acq = acquire_candidate(db, cfg, chosen_ext["id"], promote=False, ollama_client=client)
            if acq.status in ("STAGED", "PENDING_REVIEW") and acq.run_id:
                return _finalize(
                    action="pending",
                    reason=f"staged_external_candidate:{acq.skill_name}",
                    plan=[],
                    missing=missing_list,
                    top3=top3,
                    confidence=None,
                    judge_state=judge_state,
                    review_ref=acq.run_id,
                    all_candidates=ranked,
                )

    if allow_create:
        if flags.get("creation"):
            slug = sanitize_identifier("-".join(extract_capability_tokens(intent)[:4]) or "custom-skill", fallback="custom-skill")
            v3_cr = create_rich_skill_package_v3(
                db,
                cfg,
                intent=intent,
                skill_name=slug,
                creation_allowed=True,
                catalog=active_catalog,
                requirements=[sub0.text] if has_explicit_reqs else None,
            )
            if v3_cr.get("status") == "staged" and v3_cr.get("run_id"):
                return _finalize(
                    action="pending",
                    reason=f"staged_created_v3_candidate:{v3_cr['skill']}",
                    plan=[],
                    missing=missing_list,
                    top3=top3,
                    confidence=None,
                    judge_state=judge_state,
                    review_ref=str(v3_cr["run_id"]),
                    all_candidates=ranked,
                )
        cr = create_skill(
            db,
            cfg,
            intent,
            requirements=[sub0.text] if has_explicit_reqs else None,
            client=None if offline else client,
            promote=False,
            ollama_client=client,
        )
        if cr.status == "STAGED" and cr.run_id:
            return _finalize(
                action="pending",
                reason=f"staged_created_candidate:{cr.skill_name}",
                plan=[],
                missing=missing_list,
                top3=top3,
                confidence=None,
                judge_state=judge_state,
                review_ref=cr.run_id,
                all_candidates=ranked,
            )

    return _finalize(
        action="abstain",
        reason="explicit_judge_rejection" if judge_state == "rejected" else "no_matching_active_skill",
        plan=[],
        missing=missing_list,
        top3=top3,
        confidence=None,
        judge_state=judge_state,
        all_candidates=ranked,
    )
