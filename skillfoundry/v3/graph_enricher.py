"""Automated Dependency Graph Enrichment: infer tools, I/O contracts, permissions, and sf3_edges."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.policy import SCRIPT_EXTS
from skillfoundry.retrieval import cosine_similarity
from skillfoundry.semver_docs import extract_frontmatter_dict
from skillfoundry.v3.identity import build_and_validate_manifest, sanitize_identifier
from skillfoundry.v3.migrate import backfill_v2_registry
from skillfoundry.v3.store import V3Store

_TOOL_PATTERNS: Dict[str, re.Pattern[str]] = {
    "git": re.compile(r"(?i)\bgit\s+(?:status|diff|commit|checkout|branch|worktree|log|merge|rebase|rev-parse)\b"),
    "python": re.compile(r"(?i)\b(?:python3?|pytest|pip|uv|ruff|mypy)\b"),
    "node": re.compile(r"(?i)\b(?:node|npm|npx|pnpm|yarn|bun)\b"),
    "docker": re.compile(r"(?i)\b(?:docker|dockerfile|docker-compose)\b"),
    "sqlite": re.compile(r"(?i)\b(?:sqlite3?|pragma\s+foreign_key_check|fts5)\b"),
    "postgres": re.compile(r"(?i)\b(?:psql|postgresql|pg_dump|explain\s+analyze)\b"),
    "terraform": re.compile(r"(?i)\bterraform\s+(?:plan|apply|state|init)\b"),
    "kubectl": re.compile(r"(?i)\b(?:kubectl|helm|k8s)\b"),
    "curl": re.compile(r"(?i)\b(?:curl|httpx|fetch\()\b"),
    "gh": re.compile(r"(?i)\bgh\s+(?:pr|issue|repo|api)\b"),
    "ffmpeg": re.compile(r"(?i)\bffmpeg\b"),
    "wrangler": re.compile(r"(?i)\b(?:wrangler|cloudflare\s+workers?)\b"),
    "vercel": re.compile(r"(?i)\bvercel\s+(?:deploy|env|dev|sandbox)\b"),
    "firebase": re.compile(r"(?i)\b(?:firebase-tools|firestore\.rules)\b"),
    "ollama": re.compile(r"(?i)\bollama\b"),
}

_INPUT_PATTERNS: Dict[str, re.Pattern[str]] = {
    "sql": re.compile(r"(?i)\b(?:sql\s+query|schema\.sql|ddl|migrations?)\b"),
    "csv": re.compile(r"(?i)\b(?:csv|tsv|tabular\s+data)\b"),
    "json": re.compile(r"(?i)\b(?:json\s+schema|json\s+payload|jsonl)\b"),
    "pdf": re.compile(r"(?i)\b(?:pdf\s+document|extract\s+pdf|\.pdf)\b"),
    "markdown": re.compile(r"(?i)\b(?:markdown|SKILL\.md|README\.md)\b"),
    "codebase": re.compile(r"(?i)\b(?:source\s+code|repository|git\s+diff|pull\s+request|codebase)\b"),
    "openapi": re.compile(r"(?i)\b(?:openapi|swagger|rest\s+api|graphql\s+sdl)\b"),
    "logs": re.compile(r"(?i)\b(?:stack\s+trace|error\s+logs?|telemetry|traceback)\b"),
    "image": re.compile(r"(?i)\b(?:screenshot|mockup|png|jpeg|svg|image\s+asset)\b"),
}

_OUTPUT_PATTERNS: Dict[str, re.Pattern[str]] = {
    "migration": re.compile(r"(?i)\b(?:migration\s+plan|migration\s+script|alter\s+table)\b"),
    "test-suite": re.compile(r"(?i)\b(?:pytest|unit\s+tests?|regression\s+tests?|test\s+suite)\b"),
    "audit-report": re.compile(r"(?i)\b(?:audit\s+report|security\s+review|findings\s+report|checklist)\b"),
    "patch": re.compile(r"(?i)\b(?:patch|unified\s+diff|fix|refactor)\b"),
    "chart": re.compile(r"(?i)\b(?:svg\s+chart|bar\s+chart|line\s+chart|diagram|mermaid)\b"),
    "normalized-data": re.compile(r"(?i)\b(?:normalized\s+csv|clean\s+data|canonical\s+json)\b"),
    "documentation": re.compile(r"(?i)\b(?:documentation|runbook|changelog|adr|spec)\b"),
    "deck": re.compile(r"(?i)\b(?:pptx|slides?|presentation\s+deck)\b"),
}

_PERM_PATTERNS: Dict[str, re.Pattern[str]] = {
    "fs.read": re.compile(r"(?i)\b(?:read\s+files?|inspect\s+files?|scan\s+directory|parse\s+file)\b"),
    "fs.write": re.compile(r"(?i)\b(?:write\s+files?|edit\s+files?|create\s+file|modify\s+code|patch)\b"),
    "shell.exec": re.compile(r"(?i)\b(?:run\s+command|execute\s+script|shell|bash|powershell|pytest|subprocess)\b"),
    "network.http": re.compile(r"(?i)\b(?:http\s+request|api\s+endpoint|fetch\s+url|webhook|github\s+api)\b"),
    "git.write": re.compile(r"(?i)\b(?:git\s+commit|git\s+push|git\s+merge|create\s+branch)\b"),
    "db.write": re.compile(r"(?i)\b(?:migrate\s+database|insert\s+into|alter\s+table|schema\s+migration)\b"),
}


def _clean_id_list(values: Sequence[Any], *, limit: int = 32) -> List[str]:
    out: List[str] = []
    for v in values:
        sv = sanitize_identifier(str(v), fallback="")
        if sv and sv not in out:
            out.append(sv)
        if len(out) >= limit:
            break
    return out


def _as_list(val: Any) -> List[str]:
    if isinstance(val, str):
        return [p.strip() for p in re.split(r"[,;\s]+", val) if p.strip()]
    if isinstance(val, (list, tuple, set)):
        return [str(x).strip() for x in val if str(x).strip()]
    return []


def infer_skill_metadata(
    skill_name: str,
    raw_text: str,
    *,
    package_dir: Optional[Path] = None,
    existing_manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[str]]:
    """Deterministically infer required_tools, inputs, outputs, and permissions from frontmatter + body + files."""
    fm = extract_frontmatter_dict(raw_text)
    manifest = existing_manifest or {}
    text = raw_text or ""

    tools = _as_list(fm.get("required_tools") or fm.get("tools")) + list(manifest.get("required_tools") or [])
    inputs = _as_list(fm.get("inputs")) + list(manifest.get("inputs") or [])
    outputs = _as_list(fm.get("outputs")) + list(manifest.get("outputs") or [])
    perms = _as_list(fm.get("permissions")) + list(manifest.get("permissions") or [])

    for tool_id, pat in _TOOL_PATTERNS.items():
        if pat.search(text):
            tools.append(tool_id)
    for inp_id, pat in _INPUT_PATTERNS.items():
        if pat.search(text):
            inputs.append(inp_id)
    for out_id, pat in _OUTPUT_PATTERNS.items():
        if pat.search(text):
            outputs.append(out_id)
    for perm_id, pat in _PERM_PATTERNS.items():
        if pat.search(text):
            perms.append(perm_id)

    if package_dir is not None and package_dir.is_dir():
        for p in package_dir.rglob("*"):
            if p.is_file() and not p.is_symlink():
                if p.suffix.lower() in SCRIPT_EXTS:
                    perms.append("shell.exec")
                    if p.suffix.lower() == ".py":
                        tools.append("python")

    return {
        "required_tools": _clean_id_list(tools),
        "inputs": _clean_id_list(inputs),
        "outputs": _clean_id_list(outputs),
        "permissions": _clean_id_list(perms),
    }


def _detect_explicit_edges(
    skill_name: str,
    raw_text: str,
    active_names: Dict[str, int],
) -> List[Tuple[str, str, Dict[str, Any]]]:
    """Detect requires, conflicts, and alternative edges from frontmatter and body cross-references."""
    fm = extract_frontmatter_dict(raw_text)
    edges: List[Tuple[str, str, Dict[str, Any]]] = []
    seen: set[Tuple[str, str]] = set()

    def _add(relation: str, peer_raw: str, source: str) -> None:
        peer = peer_raw.strip()
        if not peer or peer == skill_name or peer not in active_names:
            return
        key = (relation, peer)
        if key not in seen:
            seen.add(key)
            edges.append((relation, peer, {"inferred_from": source}))

    # 1. Explicit frontmatter declarations
    for p in _as_list(fm.get("requires") or fm.get("depends_on") or fm.get("prerequisites")):
        _add("requires", p, "frontmatter")
    for p in _as_list(fm.get("conflicts") or fm.get("conflicts_with") or fm.get("incompatible_with")):
        _add("conflicts", p, "frontmatter")
    for p in _as_list(fm.get("alternatives") or fm.get("alternative_to")):
        _add("alternative", p, "frontmatter")
    for p in _as_list(fm.get("complements")):
        _add("complements", p, "frontmatter")
    for p in _as_list(fm.get("supersedes")):
        _add("supersedes", p, "frontmatter")

_REQ_BODY_RE = re.compile(
    r"(?i)\b(?:requires?\s+(?:the\s+)?skill|depends?\s+on|prerequisite\s*:|run\s+`?([a-z0-9][a-z0-9._-]+)`?\s+first)\s*`?([a-z0-9][a-z0-9._-]+)?`?"
)
_CONF_BODY_RE = re.compile(
    r"(?i)\b(?:conflicts?\s+with|mutually\s+exclusive\s+with|do\s+not\s+(?:combine|use)\s+with)\s+(?:skill\s+)?`?([a-z0-9][a-z0-9._-]+)`?"
)
_ALT_BODY_RE = re.compile(
    r"(?i)\b(?:alternative\s+to|instead\s+of\s+skill|replaces?\s+skill)\s+`?([a-z0-9][a-z0-9._-]+)`?"
)


def _detect_explicit_edges(
    skill_name: str,
    raw_text: str,
    active_names: Dict[str, int],
) -> List[Tuple[str, str, Dict[str, Any]]]:
    """Detect requires, conflicts, and alternative edges from frontmatter and body cross-references."""
    fm = extract_frontmatter_dict(raw_text)
    edges: List[Tuple[str, str, Dict[str, Any]]] = []
    seen: set[Tuple[str, str]] = set()

    def _add(relation: str, peer_raw: str, source: str) -> None:
        peer = peer_raw.strip()
        if not peer or peer == skill_name or peer not in active_names:
            return
        key = (relation, peer)
        if key not in seen:
            seen.add(key)
            edges.append((relation, peer, {"inferred_from": source}))

    # 1. Explicit frontmatter declarations
    for p in _as_list(fm.get("requires") or fm.get("depends_on") or fm.get("prerequisites")):
        _add("requires", p, "frontmatter")
    for p in _as_list(fm.get("conflicts") or fm.get("conflicts_with") or fm.get("incompatible_with")):
        _add("conflicts", p, "frontmatter")
    for p in _as_list(fm.get("alternatives") or fm.get("alternative_to")):
        _add("alternative", p, "frontmatter")
    for p in _as_list(fm.get("complements")):
        _add("complements", p, "frontmatter")
    for p in _as_list(fm.get("supersedes")):
        _add("supersedes", p, "frontmatter")

    # 2. Explicit natural-language cross-references in SKILL.md body
    for m in _REQ_BODY_RE.finditer(raw_text):
        cand = m.group(1) or m.group(2) or ""
        _add("requires", cand, "body_phrase")

    for m in _CONF_BODY_RE.finditer(raw_text):
        _add("conflicts", m.group(1), "body_phrase")

    for m in _ALT_BODY_RE.finditer(raw_text):
        _add("alternative", m.group(1), "body_phrase")

    return edges


def enrich_catalog_graph(
    db: FoundryDB,
    store: V3Store,
    cfg: FoundryConfig,
    *,
    dry_run: bool = False,
    similarity_threshold: float = 0.88,
) -> Dict[str, Any]:
    """Inspect active skill manifests/bodies to infer tools, I/O, permissions, and sf3_edges, persisting via store.upsert_edge()."""
    backfill_v2_registry(db, cfg)
    catalog = store.get_active_catalog()
    skills_by_name = {s["name"]: s for s in db.list_all_skills(include_embeddings=True)}
    active_versions = {str(c["skill"]): int(c["version"]) for c in catalog}

    manifests_updated = 0
    edges_upserted = 0
    edge_counts: Dict[str, int] = {"requires": 0, "conflicts": 0, "alternative": 0, "complements": 0, "supersedes": 0}
    inferred_summary: List[Dict[str, Any]] = []
    pending_edges: List[Tuple[str, int, str, str, int, Optional[Dict[str, Any]]]] = []
    pending_manifests: List[Tuple[str, int, Dict[str, Any]]] = []
    vault_path = Path(str(cfg.vault_dir)).expanduser() if getattr(cfg, "vault_dir", None) else None
    vault_root_resolved = vault_path.resolve() if (vault_path and vault_path.exists()) else vault_path

    raw_texts: Dict[str, str] = {}
    for crec in catalog:
        sname = str(crec["skill"])
        srow = skills_by_name.get(sname) or {}
        cpath = Path(str(srow.get("canonical_path") or crec.get("object_ref") or ""))
        if cpath.is_file():
            raw_texts[sname] = cpath.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
            # Only scan package subdirectories for directory-packaged skills (<pkg>/SKILL.md),
            # never for flat <vault>/<skill>.md files where cpath.parent is the entire vault.
            pkg_dir: Optional[Path] = (
                cpath.parent
                if cpath.name.upper() == "SKILL.MD" and cpath.parent.resolve() != vault_root_resolved
                else None
            )
        else:
            raw_texts[sname] = str(srow.get("skill_card") or srow.get("description") or "")
            pkg_dir = None

        inferred = infer_skill_metadata(
            sname,
            raw_texts[sname],
            package_dir=pkg_dir,
            existing_manifest=crec["manifest"],
        )

        # Collect explicit edges for this skill
        explicit_edges = _detect_explicit_edges(sname, raw_texts[sname], active_versions)

        # Collect semantic alternative edges with high cosine similarity (excluding explicit requires/conflicts peers)
        explicit_peers = {peer for _, peer, _ in explicit_edges}
        svec = srow.get("embedding_vec") or []
        semantic_alts: List[Tuple[str, str, Dict[str, Any]]] = []
        if svec:
            for other_name, other_row in skills_by_name.items():
                if other_name == sname or other_name not in active_versions or other_name in explicit_peers:
                    continue
                ovec = other_row.get("embedding_vec") or []
                if not ovec or len(ovec) != len(svec):
                    continue
                cos = cosine_similarity(svec, ovec)
                if cos >= float(similarity_threshold):
                    semantic_alts.append(
                        (
                            "alternative",
                            other_name,
                            {"inferred_from": "embedding_similarity", "cosine": round(cos, 4)},
                        )
                    )

        all_edges = explicit_edges + semantic_alts
        manifest_edges: List[Dict[str, Any]] = []
        for rel, peer, contract in all_edges:
            pver = active_versions[peer]
            manifest_edges.append(
                {
                    "relation": rel,
                    "skill": peer,
                    "version": pver,
                    "inputs": inferred["inputs"][:8],
                    "outputs": inferred["outputs"][:8],
                }
            )
            edge_counts[rel] = edge_counts.get(rel, 0) + 1
            pending_edges.append((sname, int(crec["version"]), rel, peer, pver, contract))
            edges_upserted += 1

        old_m = crec["manifest"]
        new_manifest = build_and_validate_manifest(
            skill=sname,
            version=int(crec["version"]),
            entry_sha=str(old_m["entry_sha"]),
            package_sha=str(old_m["package_sha"]),
            files=old_m["files"],
            sections=old_m["sections"],
            origin=str(old_m.get("origin") or "legacy"),
            source_revision=str(old_m.get("source_revision") or "local"),
            license_name=str(old_m.get("license") or "UNKNOWN"),
            permissions=inferred["permissions"],
            required_tools=inferred["required_tools"],
            profiles=old_m.get("profiles") or [],
            capabilities=old_m.get("capabilities") or [],
            inputs=inferred["inputs"],
            outputs=inferred["outputs"],
            edges=manifest_edges,
            suite_sha=old_m.get("suite_sha"),
        )
        if new_manifest != old_m:
            pending_manifests.append((sname, int(crec["version"]), new_manifest))

        inferred_summary.append(
            {
                "skill": sname,
                "required_tools": inferred["required_tools"],
                "inputs": inferred["inputs"],
                "outputs": inferred["outputs"],
                "permissions": inferred["permissions"],
                "edge_count": len(all_edges),
            }
        )

    if not dry_run:
        if hasattr(store, "batch_apply_enrichment"):
            manifests_updated = store.batch_apply_enrichment(
                edges=pending_edges,
                manifests=pending_manifests,
            )
        else:
            for s, v, rel, peer, pv, contract in pending_edges:
                store.upsert_edge(skill=s, version=v, relation=rel, peer=peer, peer_version=pv, contract=contract)
            for s, v, nm in pending_manifests:
                if store.update_revision_manifest(skill=s, version=v, manifest=nm):
                    manifests_updated += 1
        # Invalidate planner's cached catalog view so enriched edges/manifests take effect immediately
        try:
            from skillfoundry.v3.planner import invalidate_catalog_cache

            invalidate_catalog_cache(db.db_path)
        except Exception:
            pass

    return {
        "dry_run": dry_run,
        "skills_inspected": len(catalog),
        "manifests_updated": manifests_updated,
        "edges_upserted": edges_upserted,
        "edge_counts": edge_counts,
        "skills": inferred_summary,
    }
