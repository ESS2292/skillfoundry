"""Tests for quality scoring (KEEP/EVOLVE/GARBAGE), git-checkpointed culling, and proactive evolution of winning skills."""
from __future__ import annotations

from pathlib import Path

from skillfoundry.bridge import export_tasks_for_sleep, run_foundry_sleep
from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import reindex_all
from skillfoundry.promoter import ensure_vault_git_repo, purge_garbage_skills
from skillfoundry.scorer import render_quality_markdown, score_all_skills
from tests.conftest import FakeOllamaClient, write_skill


def test_scorer_classifies_keep_evolve_and_garbage_and_culls_with_git_checkpoint(tmp_foundry: FoundryConfig) -> None:
    vault = tmp_foundry.vault_path
    tmp_foundry.skill_roots = [str(vault)]
    ensure_vault_git_repo(vault)

    # 1. Strong KEEP skill
    strong_body = (
        "---\n"
        "name: sharp-debugger\n"
        "description: Systematic root-cause debugging workflow with mandatory hypothesis testing and regression checks.\n"
        "---\n"
        "# Sharp Debugger\n\n"
        "## Steps\n"
        + "\n".join(f"{i}. Always verify root cause step {i} with concrete command output before editing code." for i in range(1, 18))
        + "\n\n```bash\npytest -q\n```\n"
    )
    write_skill(vault, "sharp-debugger", strong_body)

    # 2. Redundant near-duplicate of sharp-debugger (should be flagged GARBAGE)
    write_skill(vault, "sharp-sharp-debugger", strong_body.replace("name: sharp-debugger", "name: sharp-sharp-debugger"))

    # 3. Garbage stub with placeholder TODO
    write_skill(
        vault,
        "empty-junk",
        "---\nname: empty-junk\ndescription: misc\n---\nTODO write instructions here coming soon.\n",
    )

    db = FoundryDB(tmp_foundry.db_file)
    fake = FakeOllamaClient()
    reindex_all(db, fake, tmp_foundry)

    rep = score_all_skills(db, tmp_foundry)
    by_name = {i.skill: i for i in rep.items}
    assert by_name["sharp-debugger"].tier == "keep"
    assert by_name["sharp-sharp-debugger"].tier == "garbage"
    assert by_name["sharp-sharp-debugger"].duplicate_of == "sharp-debugger"
    assert by_name["empty-junk"].tier == "garbage"

    md = render_quality_markdown(rep)
    assert "empty-junk" in md

    # Dry-run cull deletes nothing
    garbage_names = [i.skill for i in rep.by_tier("garbage")]
    dry = purge_garbage_skills(db, tmp_foundry, skill_names=garbage_names, dry_run=True, ollama_client=fake)
    assert dry["would_delete_count"] == 2
    assert (vault / "empty-junk").exists()

    # Real cull checkpoints Vault git, deletes both garbage folders, and prunes SQLite
    purged = purge_garbage_skills(db, tmp_foundry, skill_names=garbage_names, dry_run=False, ollama_client=fake)
    assert purged["deleted_count"] == 2
    assert purged["remaining_indexed"] == 1
    assert not (vault / "empty-junk").exists()
    assert not (vault / "sharp-sharp-debugger").exists()
    assert (vault / "sharp-debugger").exists()
    assert purged["post_cull_commit"] is not None


def test_proactive_sleep_evolves_succeeding_skills_and_excludes_garbage(tmp_foundry: FoundryConfig) -> None:
    claude = Path(tmp_foundry.skill_roots[0])
    write_skill(
        claude,
        "working-skill",
        (
            "---\n"
            "name: working-skill\n"
            "description: Write clean SQL migrations with zero-downtime lock safety checks.\n"
            "---\n"
            "# SQL Migrations\n\n"
            "## Rules\n"
            "- Always check lock timeouts before ALTER TABLE.\n"
            "- Backfill in batches.\n"
            "- Verify rollback path.\n"
            "- Test on staging snapshot.\n"
            + "\n".join(f"- Guideline {i}: always inspect query plans before deploying schema changes." for i in range(1, 14))
        ),
    )
    write_skill(
        claude,
        "stub-trash",
        "---\nname: stub-trash\ndescription: x\n---\nTODO\n",
    )

    db = FoundryDB(tmp_foundry.db_file)
    fake = FakeOllamaClient()
    reindex_all(db, fake, tmp_foundry)

    # Succeeding skill with ZERO failures!
    db.log_outcome(skill_name="working-skill", outcome="worked", intent="add nullable index safely", note="no lock")

    # Under default all_evolvable policy, working-skill IS selected (with synthetic stress tests) & stub-trash is EXCLUDED!
    tasks, selected, _, synth_count = export_tasks_for_sleep(
        db, tmp_foundry, policy="all_evolvable", backend_name="mock"
    )
    assert "working-skill" in selected
    assert "stub-trash" not in selected
    assert synth_count >= 2
    assert any("golden_anchor" in t.tags for t in tasks)
    assert any("proactive_stress" in t.tags for t in tasks)

    res = run_foundry_sleep(db, tmp_foundry, backend_name="mock", policy="all_evolvable", dry_run=False)
    assert "working-skill" in res.target_skills
    assert res.synthetic_tasks_generated >= 2
