"""SkillFoundry 3.0 additive intelligence, registry, evaluation, and planning modules."""
from __future__ import annotations

from typing import Any

from skillfoundry.v3.flags import DEFAULT_V3_FLAGS, compute_catalog_sha, compute_policy_sha, get_v3_flags
from skillfoundry.v3.identity import (
    build_and_validate_manifest,
    canonical_json_bytes,
    canonical_sha256,
    compute_package_digests,
    parse_markdown_sections,
    validate_manifest,
)
from skillfoundry.v3.migrate import FILES as MIGRATION_FILES
from skillfoundry.v3.migrate import apply as apply_v3_migrations
from skillfoundry.v3.migrate import backfill_v2_registry, ensure_v3_migrated
from skillfoundry.v3.performance import PersistentQueryCache, prefetch_for_workspace_context
from skillfoundry.v3.store import V3ConflictError, V3Error, V3Store


def __getattr__(name: str) -> Any:
    if name in ("process_evaluation_queue", "run_single_evaluation"):
        from skillfoundry.v3 import eval_worker

        return getattr(eval_worker, name)
    if name in ("enrich_catalog_graph", "infer_skill_metadata"):
        from skillfoundry.v3 import graph_enricher

        return getattr(graph_enricher, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "DEFAULT_V3_FLAGS",
    "MIGRATION_FILES",
    "PersistentQueryCache",
    "V3ConflictError",
    "V3Error",
    "V3Store",
    "apply_v3_migrations",
    "backfill_v2_registry",
    "build_and_validate_manifest",
    "canonical_json_bytes",
    "canonical_sha256",
    "compute_catalog_sha",
    "compute_package_digests",
    "compute_policy_sha",
    "enrich_catalog_graph",
    "ensure_v3_migrated",
    "get_v3_flags",
    "infer_skill_metadata",
    "parse_markdown_sections",
    "prefetch_for_workspace_context",
    "process_evaluation_queue",
    "run_single_evaluation",
    "validate_manifest",
]
