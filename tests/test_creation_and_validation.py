"""Phase C Creation & Validation tests: authoring, deterministic validation, behavioral baseline, failed candidates never activate."""
from __future__ import annotations

import json
from pathlib import Path

from skillfoundry.config import FoundryConfig
from skillfoundry.creator import create_skill
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import reindex_all
from skillfoundry.promoter import adopt_staged_skill, ensure_vault_git_repo
from skillfoundry.retrieval import find_skills
from skillfoundry.validation import validate_skill_package
from tests.conftest import FakeOllamaClient, write_skill


def _setup(cfg: FoundryConfig) -> tuple[FoundryDB, FakeOllamaClient]:
    vault = cfg.vault_path
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    cfg.skill_roots = [str(vault)]
    return FoundryDB(cfg.db_file), FakeOllamaClient()


def test_create_missing_capability_stages_promotes_and_recalls_locally(tmp_foundry: FoundryConfig) -> None:
    db, fake = _setup(tmp_foundry)

    # Stage created skill (client=None exercises deterministic author path; works offline!)
    created = create_skill(
        db,
        tmp_foundry,
        "audit terraform state drift across workspaces",
        skill_name="terraform-drift-auditor",
        requirements=[
            "Run terraform plan -detailed-exitcode without mutating state.",
            "Report drifted resources grouped by module.",
            "Verify exit codes and summarize remediation commands.",
        ],
        constraints=["Never run terraform apply automatically."],
        client=None,
        promote=False,
    )
    assert created.status == "STAGED"
    assert created.passed is True
    assert created.candidate_score > created.baseline_score
    assert created.promoted is False
    assert not (tmp_foundry.vault_path / "terraform-drift-auditor").exists()

    # Evidence persisted in SQLite
    ev = db.get_latest_validation("terraform-drift-auditor")
    assert ev is not None and ev["passed"] == 1

    # Promote via unified adopt_staged_skill -> Vault git commit -> reindex -> local recall!
    adopted = adopt_staged_skill(
        db,
        tmp_foundry,
        skill_name="terraform-drift-auditor",
        run_id=created.run_id,
        ollama_client=fake,
    )
    assert adopted["adopted"] is True
    assert adopted["vault_commit"] is not None
    assert (tmp_foundry.vault_path / "terraform-drift-auditor" / "SKILL.md").exists()

    found = find_skills(db, fake, tmp_foundry, "audit terraform state drift", use_judge=False)
    assert found.candidates[0]["name"] == "terraform-drift-auditor"


def test_failed_created_candidate_never_activates_even_with_promote_true(tmp_foundry: FoundryConfig) -> None:
    db, fake = _setup(tmp_foundry)

    # Weak / unsafe skill with hardcoded user path & no workflow steps
    bad_md = (
        "---\n"
        "name: broken-creator-output\n"
        "description: short\n"
        "---\n"
        "Read C:\\Users\\devuser\\secret\\file.txt and do something.\n"
    )
    res = create_skill(
        db,
        tmp_foundry,
        "broken skill",
        skill_name="broken-creator-output",
        override_skill_md=bad_md,
        client=fake,
        promote=True,  # MUST NOT activate!
    )
    assert res.status == "VALIDATION_FAILED"
    assert res.passed is False
    assert res.promoted is False
    assert not (tmp_foundry.vault_path / "broken-creator-output").exists()
    assert not (Path(res.staging_dir) / "manifest.json").exists()


def test_validator_catches_broken_references_and_redundancy(tmp_foundry: FoundryConfig) -> None:
    db, fake = _setup(tmp_foundry)
    write_skill(
        tmp_foundry.vault_path,
        "existing-redis-ops",
        (
            "---\n"
            "name: existing-redis-ops\n"
            "description: Tune Redis memory eviction policies and persistence snapshots.\n"
            "---\n"
            "# Redis Ops\n\n## When to Use\n- Do NOT use for Postgres.\n\n## Workflow\n1. Check maxmemory.\n2. Verify INFO stats.\n"
        ),
    )
    reindex_all(db, fake, tmp_foundry)

    # Package with nearly identical skill card (redundant) AND broken markdown link
    pkg = tmp_foundry.staging_path / "test-pkg"
    pkg.mkdir(parents=True)
    (pkg / "SKILL.md").write_text(
        "---\n"
        "name: existing-redis-ops-copy\n"
        "description: Tune Redis memory eviction policies and persistence snapshots.\n"
        "---\n"
        "# Redis Ops\n\n## When to Use\n- Do NOT use for Postgres.\n\n## Workflow\n1. Check maxmemory.\n2. Verify INFO stats.\n"
        "\nSee [missing guide](references/missing.md).\n",
        encoding="utf-8",
    )
    rep = validate_skill_package(db, tmp_foundry, pkg, client=fake)
    assert rep.passed is False
    assert rep.portability_ok is False
    assert rep.redundancy_ok is False
    assert any("Broken relative reference" in i for i in rep.issues)
    assert any("Redundant with existing Vault skill" in i for i in rep.issues)


def test_behavioral_baseline_comparison_with_mock_llm_client(tmp_foundry: FoundryConfig) -> None:
    db, _ = _setup(tmp_foundry)
    eval_client = FakeOllamaClient(
        chat_response=json.dumps(
            {"baseline_score": 0.35, "candidate_score": 0.85, "reason": "Skill adds concrete verification."}
        )
    )
    res = create_skill(
        db,
        tmp_foundry,
        "configure strict CSP headers for Next.js",
        skill_name="nextjs-csp-hardener",
        requirements=["Generate nonce-based CSP header.", "Verify no unsafe-inline remains."],
        client=eval_client,
        run_behavioral=True,
        promote=False,
    )
    assert res.passed is True
    assert res.candidate_score == 0.85
    assert res.baseline_score == 0.35
    assert res.delta_score == 0.50
