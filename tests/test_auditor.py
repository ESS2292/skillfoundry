"""Tests for Day-1 static auditor and 5-queue behavioral triage."""
from __future__ import annotations

from pathlib import Path

from skillfoundry.auditor import render_audit_markdown, run_audit
from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import reindex_all
from tests.conftest import FakeOllamaClient, write_skill


def test_auditor_detects_duplicates_semantic_overlaps_and_queues(tmp_foundry: FoundryConfig) -> None:
    claude = Path(tmp_foundry.skill_roots[0])
    agents = Path(tmp_foundry.skill_roots[1])

    # Exact duplicate across .claude and .agents
    write_skill(
        claude,
        "tdd-guide",
        "---\nname: tdd-guide\ndescription: Test driven development red green refactor workflow\n---\n# TDD\n",
    )
    write_skill(
        agents,
        "tdd-guide",
        "---\nname: tdd-guide\ndescription: Duplicate copy in agents\n---\n# TDD\n",
    )
    # Near-duplicate semantic overlap in same root
    write_skill(
        claude,
        "tdd-classic",
        "---\nname: tdd-classic\ndescription: Test driven development red green refactor workflow\n---\n# TDD Classic\n",
    )
    # Distinct skill that will enter Forge Queue
    write_skill(
        claude,
        "broken-deploy",
        "---\nname: broken-deploy\ndescription: Deploy Kubernetes manifests with helm charts\n---\n# Deploy\n",
    )

    db = FoundryDB(tmp_foundry.db_file)
    reindex_all(db, FakeOllamaClient(), tmp_foundry)

    # Trigger Forge Queue (3 used_and_failed) and Trigger-Tuning Queue (3 wrong_match)
    for i in range(3):
        db.log_outcome(
            skill_name="broken-deploy",
            outcome="used_and_failed",
            failure_type="stale_api",
            intent=f"helm deploy v{i}",
            note="deprecated flag",
        )
        db.log_outcome(
            skill_name="tdd-guide",
            outcome="wrong_match",
            intent=f"edit blender video {i}",
            note="wrong domain",
        )
    db.log_outcome(skill_name="broken-deploy", outcome="worked", intent="helm lint check", note="good")

    report = run_audit(db, tmp_foundry, include_clusters=True)
    assert len(report.exact_duplicates) == 1
    assert any({"tdd-guide", "tdd-classic"} <= set(c["skills"]) for c in report.semantic_overlap_clusters)
    assert any(item["skill"] == "tdd-guide" for item in report.trigger_tuning_queue)
    assert any(item["skill"] == "broken-deploy" for item in report.forge_queue)

    md = render_audit_markdown(report)
    assert "# SkillFoundry Audit Report" in md
    assert "broken-deploy" in md
