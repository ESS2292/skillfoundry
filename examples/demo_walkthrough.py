"""Self-contained, zero-network SkillFoundry 3.0 walkthrough using synthetic example skills."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import reindex_all
from skillfoundry.promoter import adopt_staged_skill, ensure_vault_git_repo, rollback_skill
from skillfoundry.v3.migrate import backfill_v2_registry
from skillfoundry.v3.services import service_plan_v3, service_read_v3, service_report_v3
from tests.conftest import FakeOllamaClient


def main() -> int:
    examples_src = REPO_ROOT / "examples" / "skills"
    with tempfile.TemporaryDirectory(prefix="sf_demo_", ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        vault = root / "vault"
        shutil.copytree(examples_src, vault)
        ensure_vault_git_repo(vault)

        cfg = FoundryConfig(
            home_dir=str(root / "home"),
            skill_roots=[str(vault)],
            vault_dir=str(vault),
            staging_dir=str(root / "home" / "staging"),
            quarantine_dir=str(root / "home" / "quarantine"),
            backups_dir=str(root / "home" / "backups"),
            pre_archive_dir=str(root / "home" / "pre-archive"),
            db_path=str(root / "home" / "foundry.db"),
            v3={"enabled": True, "mode": "active", "cache": True},
        )
        db = FoundryDB(cfg.db_file)
        client = FakeOllamaClient()

        rep, _ = reindex_all(db, client, cfg)
        bf = backfill_v2_registry(db, cfg)

        # 1. Multi-skill composition: normalize CSV -> render SVG chart
        compose_plan = service_plan_v3(
            db,
            client,
            cfg,
            {
                "request_id": "demo-compose-1",
                "workspace": "demo-ws",
                "harness": "cli-demo",
                "model": "local",
                "intent": "First, normalize meeting notes into a clean UTF-8 CSV table. Then, render the CSV table as an accessible SVG bar chart.",
                "requirements": [
                    {"id": "r1", "text": "CSV table normalization", "required": True, "needs": [], "artifacts": ["csv"]},
                    {"id": "r2", "text": "SVG bar chart rendering", "required": True, "needs": ["r1"], "artifacts": ["svg"]},
                ],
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
        assert compose_plan["ok"] is True
        chosen_skills = [step["skill"] for step in compose_plan["data"]["plan"]]
        assert chosen_skills == ["csv-data-normalizer", "svg-chart-renderer"], chosen_skills

        # 2. Progressive section loading: read only 'Rules' section vs full body
        step0 = compose_plan["data"]["plan"][0]
        sec_read = service_read_v3(
            db,
            cfg,
            {
                "request_id": "demo-read-1",
                "workspace": "demo-ws",
                "harness": "cli-demo",
                "model": "local",
                "decision_id": compose_plan["data"]["decision_id"],
                "skill": step0["skill"],
                "version": step0["version"],
                "package_sha": step0["package_sha"],
                "mode": "section",
                "section": "rules",
                "remaining_tokens": 600,
            },
        )
        assert sec_read["ok"] is True
        token_savings_pct = round(100.0 * (1.0 - sec_read["data"]["tokens"] / max(1, step0["cost_tokens"])), 1)

        # 3. Denied-tool safety block
        blocked_plan = service_plan_v3(
            db,
            client,
            cfg,
            {
                "request_id": "demo-block-1",
                "workspace": "demo-ws",
                "harness": "cli-demo",
                "model": "local",
                "intent": "Execute the pytest fixture directly. This requires python, which is denied.",
                "requirements": [{"id": "r1", "text": "pytest execution", "required": True, "needs": [], "artifacts": []}],
                "allowed_tools": [],
                "denied_tools": ["python"],
                "offline": True,
                "allow_discover": False,
                "allow_create": False,
                "token_budget": 2000,
                "max_skills": 2,
            },
            use_judge=False,
        )
        assert blocked_plan["data"]["action"] == "block"

        # 4. Pinned outcome reporting
        rep_v3 = service_report_v3(
            db,
            cfg,
            {
                "request_id": "demo-report-1",
                "workspace": "demo-ws",
                "harness": "cli-demo",
                "model": "local",
                "decision_id": compose_plan["data"]["decision_id"],
                "skill": step0["skill"],
                "version": step0["version"],
                "package_sha": step0["package_sha"],
                "outcome": "worked",
                "cause": None,
                "evidence_ref": "ev-csv-parse-ok",
                "note": "CSV headers and SVG XML validated.",
                "skill_tokens": sec_read["data"]["tokens"],
                "latency_ms": 18,
            },
        )
        assert rep_v3["ok"] is True and rep_v3["data"]["verified"] is True

        # 5. Staged adoption + SHA-256 digest-verified rollback to v1
        live_md = vault / "csv-data-normalizer" / "SKILL.md"
        v1_bytes = live_md.read_bytes()
        v1_sha = hashlib.sha256(v1_bytes).hexdigest()

        run_dir = cfg.staging_path / "demo-run-01"
        prop_md = run_dir / "proposals" / "csv-data-normalizer" / "SKILL.md"
        prop_md.parent.mkdir(parents=True, exist_ok=True)
        prop_md.write_text(
            live_md.read_text(encoding="utf-8") + "\n- Verify trailing newline consistency.\n",
            encoding="utf-8",
        )
        prop_sha = hashlib.sha256(prop_md.read_bytes()).hexdigest()
        (run_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "schema": "skillfoundry-staging",
                    "run_id": "demo-run-01",
                    "kind": "sleep",
                    "skills": [
                        {
                            "skill_name": "csv-data-normalizer",
                            "proposed_file": "proposals/csv-data-normalizer/SKILL.md",
                            "live_skill_path": str(live_md),
                            "sha256": prop_sha,
                            "live_sha256": v1_sha,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        adopted = adopt_staged_skill(db, cfg, skill_name="csv-data-normalizer", run_id="demo-run-01", ollama_client=client)
        assert adopted["new_version"] == 2
        rb = rollback_skill(db, cfg, skill_name="csv-data-normalizer", target_version=1, confirm=True, ollama_client=client)
        assert rb["rolled_back"] is True and live_md.read_bytes() == v1_bytes

        summary = {
            "indexed_example_skills": rep.indexed_total,
            "v3_revisions_backfilled": bf["revisions_added"],
            "composed_sequence": chosen_skills,
            "progressive_section_tokens": sec_read["data"]["tokens"],
            "full_skill_tokens": step0["cost_tokens"],
            "progressive_token_savings_pct": token_savings_pct,
            "denied_tool_action": blocked_plan["data"]["action"],
            "verified_report_logged": rep_v3["data"]["verified"],
            "exact_v1_rollback_verified": live_md.read_bytes() == v1_bytes,
        }
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
