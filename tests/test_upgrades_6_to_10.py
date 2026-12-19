"""Comprehensive tests for SkillFoundry Upgrades 6-10:
6. Strict semantic versioning (patch/minor/major) & automated SKILL_CARD.md documentation generator
7. Predictive workspace skill prefetch & persistent incremental catalog_sha + SQLite query cache
8. Overlap cluster hub-and-spoke consolidation & multi-skill telemetry playbook synthesis
9. Cross-harness state sync, active-version lockfile, passive hooks, & non-destructive MCP config audit
10. Interactive 127.0.0.1-only local Governance & Evidence HTTP dashboard (CSRF + Same-Origin + Digest Pins)
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from skillfoundry.cli import main as cli_main
from skillfoundry.config import FoundryConfig
from skillfoundry.consolidation import (
    propose_cluster_consolidation,
    synthesize_composite_playbooks,
)
from skillfoundry.creator import create_skill
from skillfoundry.dashboard_ui import collect_dashboard_snapshot, create_dashboard_server
from skillfoundry.db import FoundryDB
from skillfoundry.harness_sync import (
    audit_mcp_client_configs,
    generate_lockfile,
    generate_passive_hooks,
    verify_lockfile,
)
from skillfoundry.indexer import reindex_all
from skillfoundry.promoter import adopt_staged_skill, ensure_vault_git_repo, list_staged_runs
from skillfoundry.semver_docs import (
    SemVer,
    append_changelog_text,
    classify_semver_bump,
    compute_semver_transition,
    generate_skill_card_md,
    parse_semver,
)
from skillfoundry.v3 import planner as v3_planner
from skillfoundry.v3.migrate import backfill_v2_registry
from skillfoundry.v3.performance import build_outline_cache_key, prefetch_for_workspace_context
from skillfoundry.v3.services import service_plan_v3, service_read_v3
from skillfoundry.v3.store import V3Store
from tests.conftest import FakeOllamaClient, write_skill


def _setup_v3_vault(tmp_path: Path, extra_v3: dict | None = None) -> tuple[FoundryConfig, FoundryDB, V3Store, FakeOllamaClient]:
    runtime = tmp_path / "runtime"
    vault = runtime / "vault"
    runtime.mkdir(parents=True, exist_ok=True)
    vault.mkdir(parents=True, exist_ok=True)
    ensure_vault_git_repo(vault)
    v3_flags = {"enabled": True, "mode": "active", "cache": True, "prefetch": True}
    if extra_v3:
        v3_flags.update(extra_v3)
    cfg = FoundryConfig(
        home_dir=str(runtime),
        skill_roots=[str(vault)],
        vault_dir=str(vault),
        pre_archive_dir=str(runtime / "pre-archive"),
        quarantine_dir=str(runtime / "quarantine"),
        staging_dir=str(runtime / "staging"),
        backups_dir=str(runtime / "backups"),
        db_path=str(runtime / "foundry.db"),
        pinned_core_dir=str(runtime / "pinned"),
        v3=v3_flags,
    )
    db = FoundryDB(cfg.db_file)
    store = V3Store(cfg.db_file)
    return cfg, db, store, FakeOllamaClient()


def _http_req(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: dict | None = None,
) -> tuple[int, dict[str, str], str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers.items()), resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), err.read().decode("utf-8")


# ── Upgrade 6: Strict SemVer & Automated SKILL_CARD.md Documentation ─────────


def test_upgrade6_semver_classification_changelog_and_auto_skill_card(tmp_path: Path) -> None:
    assert str(parse_semver("1.2.3").bump("patch")) == "1.2.4"
    assert str(parse_semver("1.2.3").bump("minor")) == "1.3.0"
    assert str(parse_semver("1.2.3").bump("major")) == "2.0.0"

    base_md = (
        "---\nname: api-guard\nsemver: \"1.2.0\"\n"
        "description: Audit REST API auth and rate limits. Do NOT use for CSS.\n"
        "inputs: [openapi]\noutputs: [audit-report]\n---\n"
        "# API Guard\n\n## When to Use\n- Use when auditing REST endpoints.\n- Do NOT use for CSS.\n\n"
        "## Workflow\n1. Check auth middleware.\n\n## Verification\n1. Run pytest security tests.\n"
    )
    # Patch: trigger tune
    t_patch = compute_semver_transition(base_md, base_md.replace("CSS", "frontend CSS"), change_type="trigger_tune")
    assert t_patch["bump_type"] == "patch"
    assert t_patch["semver_before"] == "1.2.0" and t_patch["semver_after"] == "1.2.1"

    # Minor: added section
    minor_md = base_md + "\n## Rate Limiting\n1. Enforce sliding window.\n2. Verify 429 headers.\n"
    t_minor = compute_semver_transition(base_md, minor_md, change_type="adopt_sleep")
    assert t_minor["bump_type"] == "minor"
    assert t_minor["semver_after"] == "1.3.0"

    # Major: removed output contract
    major_md = base_md.replace("outputs: [audit-report]", "outputs: [patch]")
    b_level, _ = classify_semver_bump(base_md, major_md)
    assert b_level == "major"

    # SKILL_CARD.md generation
    card = generate_skill_card_md(base_md, package_files=["SKILL.md", "references/auth.md"])
    assert "## Triggers (Use When)" in card
    assert "## Anti-Triggers (Do NOT Use When)" in card
    assert "`openapi`" in card and "`audit-report`" in card
    assert "Run pytest security tests" in card
    assert "references/auth.md" in card

    # Changelog prepend
    cl = append_changelog_text("", skill_name="api-guard", semver_after="1.0.0", bump_type="minor", change_type="create_skill", summary="Init")
    cl2 = append_changelog_text(cl, skill_name="api-guard", semver_after="1.0.1", semver_before="1.0.0", bump_type="patch", change_type="trigger_tune", summary="Tightened trigger")
    assert cl2.index("## [1.0.1]") < cl2.index("## [1.0.0]")

    # End-to-end: create_skill generates SKILL_CARD.md & CHANGELOG.md and promotes cleanly into Vault
    cfg, db, _, fake = _setup_v3_vault(tmp_path)
    cr = create_skill(
        db,
        cfg,
        "validate webhook HMAC signatures in FastAPI",
        skill_name="webhook-hmac-verifier",
        requirements=["Verify X-Signature-256 with hmac.compare_digest.", "Reject expired timestamps."],
        promote=False,
    )
    assert cr.status == "STAGED"
    pkg_stage = Path(cr.staging_dir) / "packages" / "webhook-hmac-verifier"
    assert (pkg_stage / "SKILL_CARD.md").is_file()
    assert (pkg_stage / "CHANGELOG.md").is_file()
    adopted = adopt_staged_skill(db, cfg, skill_name="webhook-hmac-verifier", run_id=cr.run_id, ollama_client=fake)
    assert adopted["adopted"] is True
    assert (cfg.vault_path / "webhook-hmac-verifier" / "SKILL_CARD.md").is_file()
    assert (cfg.vault_path / "webhook-hmac-verifier" / "CHANGELOG.md").is_file()


# ── Upgrade 7: Predictive Prefetch & Persistent Incremental Query Cache ──────


def test_upgrade7_incremental_catalog_sha_persistent_cache_and_workspace_prefetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, db, store, fake = _setup_v3_vault(tmp_path)
    write_skill(
        cfg.vault_path,
        "python-pytest-tdd",
        "---\nname: python-pytest-tdd\ndescription: Write deterministic Python pytest unit tests and fixtures.\n---\n# Pytest TDD\n\n## Workflow\n1. Write failing test.\n",
    )
    write_skill(
        cfg.vault_path,
        "docker-compose-ops",
        "---\nname: docker-compose-ops\ndescription: Configure multi-service Docker Compose containers and healthchecks.\n---\n# Docker Ops\n\n## Workflow\n1. Add healthcheck.\n",
    )
    reindex_all(db, fake, cfg)
    backfill_v2_registry(db, cfg)

    # 1. Incremental catalog_sha cache: compute_catalog_sha is called ONCE, not on subsequent uncached plans!
    v3_planner.invalidate_catalog_cache()
    hash_calls = 0
    orig_compute = v3_planner.compute_catalog_sha

    def _counting_compute(rows):
        nonlocal hash_calls
        hash_calls += 1
        return orig_compute(rows)

    monkeypatch.setattr(v3_planner, "compute_catalog_sha", _counting_compute)

    base_params = {
        "request_id": "req-cache-1",
        "workspace": "ws-perf",
        "harness": "antigravity",
        "model": "local",
        "intent": "Write deterministic Python pytest unit tests",
        "requirements": [],
        "allowed_tools": [],
        "denied_tools": [],
        "offline": True,
        "allow_discover": False,
        "allow_create": False,
        "token_budget": 3000,
        "max_skills": 2,
    }
    r1 = service_plan_v3(db, fake, cfg, base_params, use_judge=False)
    assert r1["ok"] is True
    assert hash_calls == 1
    cat_sha_1 = r1["data"]["catalog_sha"]

    # Second call with a new request_id hits BOTH cached catalog_sha AND persistent decision cache!
    r2 = service_plan_v3(db, fake, cfg, dict(base_params, request_id="req-cache-2"), use_judge=False)
    assert r2["ok"] is True
    assert hash_calls == 1  # Zero re-hashing!
    assert r2["data"]["plan"] == r1["data"]["plan"]

    # Simulate MCP server restart (wipe in-memory cache + fresh V3Store): STILL hits persistent SQLite catalog_sha & query cache!
    v3_planner.invalidate_catalog_cache()
    r3 = service_plan_v3(db, fake, cfg, dict(base_params, request_id="req-cache-after-restart"), use_judge=False)
    assert r3["ok"] is True
    assert hash_calls == 1  # Loaded catalog_sha directly from SQLite sf3_cache!
    assert r3["data"]["catalog_sha"] == cat_sha_1
    assert r3["data"]["plan"] == r1["data"]["plan"]

    # Mutate vault & reindex -> catalog_sha invalidates cleanly!
    write_skill(
        cfg.vault_path,
        "rust-cargo-bench",
        "---\nname: rust-cargo-bench\ndescription: Benchmark Rust crates with criterion.\n---\n# Rust Bench\n",
    )
    reindex_all(db, fake, cfg)
    backfill_v2_registry(db, cfg)
    r4 = service_plan_v3(db, fake, cfg, dict(base_params, request_id="req-cache-post-write"), use_judge=False)
    assert r4["ok"] is True
    assert r4["data"]["catalog_sha"] != cat_sha_1
    assert hash_calls == 2

    # 2. Bounded workspace signal prefetch populates sf3_cache outlines from repo files
    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir()
    (repo_dir / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    (repo_dir / "Dockerfile").write_text("FROM python:3.13-slim\n", encoding="utf-8")

    pf = prefetch_for_workspace_context(
        db,
        V3Store(cfg.db_file),
        cfg,
        workspace="ws-perf",
        policy_sha=r4["data"]["policy_sha"],
        catalog_sha=r4["data"]["catalog_sha"],
        workspace_dir=repo_dir,
        cap_bytes=4096,
    )
    assert "python" in pf["signals"] and "docker" in pf["signals"]
    assert pf["cached_entries"] >= 2
    assert pf["bytes_loaded"] <= 4096

    # Outline read serves cleanly
    step0 = r4["data"]["plan"][0]
    read_out = service_read_v3(
        db,
        cfg,
        {
            "request_id": "req-pf-read",
            "workspace": "ws-perf",
            "harness": "antigravity",
            "model": "local",
            "decision_id": r4["data"]["decision_id"],
            "skill": step0["skill"],
            "version": step0["version"],
            "package_sha": step0["package_sha"],
            "mode": "outline",
            "section": None,
            "remaining_tokens": 1000,
        },
    )
    assert read_out["ok"] is True
    assert step0["skill"] in read_out["data"]["content"]


# ── Upgrade 8: Overlap Cluster Hub-and-Spoke & Playbook Synthesis ────────────


def test_upgrade8_cluster_consolidation_and_multi_skill_playbook_synthesis(tmp_path: Path) -> None:
    cfg, db, store, fake = _setup_v3_vault(tmp_path)

    # Create two highly overlapping specialist skills (near-identical token bag -> high cosine)
    write_skill(
        cfg.vault_path,
        "postgres-query-tuning",
        "---\nname: postgres-query-tuning\ndescription: Optimize slow PostgreSQL SQL queries, composite B-tree indexes, and EXPLAIN ANALYZE plans.\n---\n# Postgres Query Tuning\n1. Run EXPLAIN ANALYZE.\n",
    )
    write_skill(
        cfg.vault_path,
        "postgres-index-advisor",
        "---\nname: postgres-index-advisor\ndescription: Optimize slow PostgreSQL SQL queries, composite B-tree indexes, and EXPLAIN ANALYZE scans.\n---\n# Postgres Index Advisor\n1. Inspect pg_stat_user_indexes.\n",
    )
    write_skill(
        cfg.vault_path,
        "pytest-verifier",
        "---\nname: pytest-verifier\ndescription: Run isolated pytest regression test suites for database changes.\n---\n# Pytest Verifier\n1. Run pytest.\n",
    )
    reindex_all(db, fake, cfg)
    backfill_v2_registry(db, cfg)

    # 1. Cluster consolidation stages router-hub draft WITHOUT deleting specialists
    cl_res = propose_cluster_consolidation(db, cfg, threshold=0.80, dry_run=False)
    assert cl_res["clusters_found"] >= 1
    assert cl_res["specialists_deleted"] == 0
    assert cl_res["run_id"] is not None
    assert len(cl_res["staged_routers"]) >= 1
    router_info = cl_res["staged_routers"][0]
    assert router_info["specialists_retained"] is True
    # Specialists remain active on disk & DB!
    assert (cfg.vault_path / "postgres-query-tuning" / "SKILL.md").is_file()
    assert (cfg.vault_path / "postgres-index-advisor" / "SKILL.md").is_file()
    # Router draft staged with routing-table reference & requires_review=True
    router_pkg = Path(router_info["staging_package_dir"])
    assert (router_pkg / "SKILL.md").is_file()
    assert (router_pkg / "references" / "routing-table.md").is_file()
    assert (router_pkg / "SKILL_CARD.md").is_file()

    # 2. Seed recurring multi-skill chain in fetch_log (2 separate queries fetching postgres-query-tuning -> pytest-verifier)
    q1 = db.log_query_and_suggestions(
        mode="find", intent="tune query and test", project_signals=[], top_score=0.9, judged=False, suggested_skill="postgres-query-tuning", no_fit=False, room_match=None, suggestions=[]
    )
    db.log_fetch(skill_name="postgres-query-tuning", mode="full", query_id=q1)
    db.log_fetch(skill_name="pytest-verifier", mode="full", query_id=q1)

    q2 = db.log_query_and_suggestions(
        mode="find", intent="tune another query and verify", project_signals=[], top_score=0.9, judged=False, suggested_skill="postgres-query-tuning", no_fit=False, room_match=None, suggestions=[]
    )
    db.log_fetch(skill_name="postgres-query-tuning", mode="full", query_id=q2)
    db.log_fetch(skill_name="pytest-verifier", mode="full", query_id=q2)

    # Space timestamps slightly so the two queries count as two separate sessions
    with db._connect() as conn:
        conn.execute("UPDATE fetch_log SET ts = ts - 3600 WHERE query_id = ?", (q1,))

    pb_res = synthesize_composite_playbooks(db, store, cfg, min_occurrences=2, dry_run=False)
    assert pb_res["chains_detected"] >= 1
    assert pb_res["run_id"] is not None
    pb0 = pb_res["staged_playbooks"][0]
    assert pb0["chain"] == ["postgres-query-tuning", "pytest-verifier"]
    assert pb0["occurrences"] >= 2
    assert (Path(pb0["staging_package_dir"]) / "references" / "handoff-contract.md").is_file()

    # CLI smoke test (dry-run)
    cfg_file = cfg.save(tmp_path / "cfg_cc.json")
    assert cli_main(["--config", str(cfg_file), "cluster-consolidate", "--threshold", "0.80", "--dry-run"]) == 0


# ── Upgrade 9: Cross-Harness State Sync & Passive Hook Generator ─────────────


def test_upgrade9_lockfile_passive_hooks_and_non_destructive_mcp_audit(tmp_path: Path) -> None:
    cfg, db, store, fake = _setup_v3_vault(tmp_path)
    skill_md = write_skill(
        cfg.vault_path,
        "git-hygiene",
        "---\nname: git-hygiene\nsemver: \"1.1.0\"\ndescription: Keep git commits atomic and branches clean.\n---\n# Git Hygiene\n",
    )
    reindex_all(db, fake, cfg)
    backfill_v2_registry(db, cfg)

    # 1. Generate & verify active-version lockfile
    lock_path = tmp_path / "skillfoundry.lock.json"
    gen = generate_lockfile(db, store, cfg, output_path=lock_path)
    assert gen["skill_count"] == 1
    assert lock_path.is_file()

    ver_ok = verify_lockfile(db, store, cfg, lockfile_path=lock_path)
    assert ver_ok["ok"] is True
    assert ver_ok["drifted"] == []

    # Mutate live skill -> drift detected cleanly
    skill_md.write_text(
        "---\nname: git-hygiene\nsemver: \"1.2.0\"\ndescription: Updated git commits hygiene guide.\n---\n# Git Hygiene v2\n",
        encoding="utf-8",
    )
    ver_drift = verify_lockfile(db, store, cfg, lockfile_path=lock_path)
    assert ver_drift["ok"] is False
    assert len(ver_drift["drifted"]) == 1
    assert ver_drift["drifted"][0]["skill"] == "git-hygiene"

    # 2. Generate passive hooks & run Python hook script cleanly against isolated config
    hooks_dir = tmp_path / "hooks"
    hooks = generate_passive_hooks(cfg, hooks_dir=hooks_dir)
    assert len(hooks["files"]) == 3
    for fpath in hooks["files"]:
        assert Path(fpath).is_file()

    cfg_file = cfg.save(tmp_path / "cfg_sync.json")
    proc = subprocess.run(
        [
            sys.executable,
            str(hooks_dir / "sf_hook_reporter.py"),
            "--skill",
            "git-hygiene",
            "--outcome",
            "worked",
            "--harness",
            "codex",
            "--intent",
            "clean git commit history",
            "--config",
            str(cfg_file),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0
    outcomes = db.get_outcomes_for_skill("git-hygiene")
    assert any(o["outcome"] == "worked" and o["harness"] == "codex" for o in outcomes)

    # 3. MCP client config health check flags stale skill-librarian WITHOUT modifying files!
    mock_json_cfg = tmp_path / "claude_mcp.json"
    orig_json_content = json.dumps(
        {
            "mcpServers": {
                "skillfoundry": {"command": sys.executable, "args": ["-m", "skillfoundry.mcp_server"]},
                "skill-librarian": {"command": "python", "args": ["-m", "skill_librarian"]},
                "unrelated-tool": {"command": "node", "args": ["server.js"]},
            }
        },
        indent=2,
    )
    mock_json_cfg.write_text(orig_json_content, encoding="utf-8")

    mock_toml_cfg = tmp_path / "codex.toml"
    orig_toml_content = (
        "[mcp_servers.skillfoundry]\ncommand = 'python'\nargs = ['-m', 'skillfoundry.mcp_server']\n\n"
        "[mcp_servers.skill-librarian]\ncommand = 'python'\nargs = ['-m', 'old']\n"
    )
    mock_toml_cfg.write_text(orig_toml_content, encoding="utf-8")

    audit = audit_mcp_client_configs([mock_json_cfg, mock_toml_cfg])
    assert audit["non_destructive"] is True
    assert audit["stale_legacy_count"] == 2
    assert all("skill-librarian" in r["stale_legacy_entries"] for r in audit["results"])
    # Files MUST be 100% untouched byte-for-byte!
    assert mock_json_cfg.read_text(encoding="utf-8") == orig_json_content
    assert mock_toml_cfg.read_text(encoding="utf-8") == orig_toml_content

    # CLI sync-harnesses smoke test
    assert (
        cli_main(
            [
                "--config",
                str(cfg_file),
                "sync-harnesses",
                "--lockfile",
                str(tmp_path / "cli.lock.json"),
                "--hooks-dir",
                str(tmp_path / "cli_hooks"),
                "--check-config",
                str(mock_json_cfg),
            ]
        )
        == 0
    )


# ── Upgrade 10: Interactive 127.0.0.1 Local Governance & Evidence Dashboard ──


def test_upgrade10_dashboard_security_csrf_origin_digest_pins_and_actions(tmp_path: Path) -> None:
    cfg, db, store, fake = _setup_v3_vault(tmp_path)

    # 1. Non-loopback host MUST be rejected immediately
    with pytest.raises(ValueError, match="127.0.0.1-only"):
        create_dashboard_server(db, store, cfg, host="0.0.0.0", port=0)

    # Seed an active skill + a staged skill update + a newly created staged skill
    orig_text = "---\nname: cache-ops\ndescription: Tune cache TTLs.\n---\n# Cache Ops v1\n1. Check hit rate.\n"
    live_md = write_skill(cfg.vault_path, "cache-ops", orig_text)
    reindex_all(db, fake, cfg)
    backfill_v2_registry(db, cfg)
    db.log_outcome(skill_name="cache-ops", outcome="worked", intent="tune cache", note="ok")
    db.log_outcome(skill_name="cache-ops", outcome="wrong_match", intent="draw svg", note="bad")

    # Stage an update for cache-ops (so we can approve + later rollback)
    stage_upd = cfg.staging_path / "dash-upd-1"
    stage_upd.mkdir(parents=True)
    new_text = "---\nname: cache-ops\ndescription: Tune cache TTLs and eviction safely.\n---\n# Cache Ops v2\n1. Check hit rate.\n"
    prop_f = stage_upd / "proposed_SKILL.cache-ops.md"
    prop_f.write_text(new_text, encoding="utf-8")
    prop_sha = hashlib.sha256(prop_f.read_bytes()).hexdigest()
    (stage_upd / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "skillfoundry-staging",
                "schema_version": 2,
                "kind": "trigger_tune",
                "run_id": "dash-upd-1",
                "skills": [
                    {
                        "skill_name": "cache-ops",
                        "change_type": "trigger_tune",
                        "proposed_file": prop_f.name,
                        "live_skill_path": str(live_md),
                        "sha256": prop_sha,
                        "live_sha256": hashlib.sha256(live_md.read_bytes()).hexdigest(),
                        "requires_review": True,
                        "reason": "Tighten cache trigger",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Also stage a created skill to test /api/reject
    cr = create_skill(
        db,
        cfg,
        "lint markdown tables",
        skill_name="md-table-linter",
        requirements=["Check column alignment.", "Verify header separator."],
        promote=False,
    )
    assert cr.status == "STAGED"

    # Spin up local 127.0.0.1 server on ephemeral port 0
    server = create_dashboard_server(
        db, store, cfg, host="127.0.0.1", port=0, workspace="default", read_only=False, ollama_client=fake
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # GET / returns HTML with CSRF token and strict security headers
        st, hdrs, html_body = _http_req(f"{base_url}/")
        assert st == 200
        assert hdrs.get("X-Frame-Options") == "DENY"
        assert hdrs.get("X-Content-Type-Options") == "nosniff"
        assert "SkillFoundry Local Governance" in html_body
        m_csrf = re.search(r'<meta name="sf-csrf" content="([^"]+)"', html_body)
        assert m_csrf is not None
        csrf = m_csrf.group(1)

        # GET /api/snapshot returns full evidence & pending diffs
        st_s, _, snap_raw = _http_req(f"{base_url}/api/snapshot")
        assert st_s == 200
        snap = json.loads(snap_raw)["data"]
        assert snap["overview"]["hit_rate"] == 0.5
        assert snap["overview"]["wrong_match_rate"] == 0.5
        assert len(snap["staged_proposals"]) == 2

        # Security: missing Origin -> 403
        st_no_orig, _, _ = _http_req(
            f"{base_url}/api/approve",
            method="POST",
            headers={"Content-Type": "application/json", "X-SF-CSRF-Token": csrf},
            payload={"run_id": "dash-upd-1", "skill_name": "cache-ops", "expected_sha256": prop_sha},
        )
        assert st_no_orig == 403

        # Security: foreign Origin -> 403
        st_bad_orig, _, _ = _http_req(
            f"{base_url}/api/approve",
            method="POST",
            headers={"Content-Type": "application/json", "Origin": "https://evil.example", "X-SF-CSRF-Token": csrf},
            payload={"run_id": "dash-upd-1", "skill_name": "cache-ops", "expected_sha256": prop_sha},
        )
        assert st_bad_orig == 403

        # Security: bad CSRF -> 403
        st_bad_csrf, _, _ = _http_req(
            f"{base_url}/api/approve",
            method="POST",
            headers={"Content-Type": "application/json", "Origin": base_url, "X-SF-CSRF-Token": "wrong-token"},
            payload={"run_id": "dash-upd-1", "skill_name": "cache-ops", "expected_sha256": prop_sha},
        )
        assert st_bad_csrf == 403

        # Digest pin mismatch -> 409 Conflict (never mutates Vault!)
        st_pin, _, _ = _http_req(
            f"{base_url}/api/approve",
            method="POST",
            headers={"Content-Type": "application/json", "Origin": base_url, "X-SF-CSRF-Token": csrf},
            payload={"run_id": "dash-upd-1", "skill_name": "cache-ops", "expected_sha256": "0" * 64},
        )
        assert st_pin == 409
        assert live_md.read_text(encoding="utf-8") == orig_text

        # Valid digest-pinned Approve -> adopts cleanly into Vault!
        st_ok, _, ok_raw = _http_req(
            f"{base_url}/api/approve",
            method="POST",
            headers={"Content-Type": "application/json", "Origin": base_url, "X-SF-CSRF-Token": csrf},
            payload={"run_id": "dash-upd-1", "skill_name": "cache-ops", "expected_sha256": prop_sha},
        )
        assert st_ok == 200
        assert json.loads(ok_raw)["result"]["adopted"] is True
        assert "Cache Ops v2" in live_md.read_text(encoding="utf-8")

        # Valid digest-pinned Reject on md-table-linter -> dismissed cleanly, Vault untouched!
        md_pin = next(p["digest_pin"] for p in snap["staged_proposals"] if p["skill_name"] == "md-table-linter")
        st_rej, _, rej_raw = _http_req(
            f"{base_url}/api/reject",
            method="POST",
            headers={"Content-Type": "application/json", "Origin": base_url, "X-SF-CSRF-Token": csrf},
            payload={"run_id": cr.run_id, "skill_name": "md-table-linter", "expected_sha256": md_pin, "reason": "not needed"},
        )
        assert st_rej == 200
        assert json.loads(rej_raw)["result"]["rejected"] is True
        assert not (cfg.vault_path / "md-table-linter").exists()
        assert all(p["skill_name"] != "md-table-linter" for r in list_staged_runs(cfg) for p in r["pending_skills"])

        # Valid digest-pinned Rollback restores v1 exact bytes!
        v2_hash = db.get_skill("cache-ops")["content_hash"]
        st_rb, _, rb_raw = _http_req(
            f"{base_url}/api/rollback",
            method="POST",
            headers={"Content-Type": "application/json", "Origin": base_url, "X-SF-CSRF-Token": csrf},
            payload={"skill_name": "cache-ops", "expected_sha256": v2_hash},
        )
        assert st_rb == 200
        assert json.loads(rb_raw)["result"]["rolled_back"] is True
        assert live_md.read_text(encoding="utf-8") == orig_text

        # Valid digest-pinned Archive moves skill to Pre-Archive Room
        v3_hash = db.get_skill("cache-ops")["content_hash"]
        st_ar, _, ar_raw = _http_req(
            f"{base_url}/api/archive",
            method="POST",
            headers={"Content-Type": "application/json", "Origin": base_url, "X-SF-CSRF-Token": csrf},
            payload={"skill_name": "cache-ops", "expected_sha256": v3_hash},
        )
        assert st_ar == 200
        assert json.loads(ar_raw)["result"]["archived"] is True
        assert db.count_skills() == 0
    finally:
        server.shutdown()
        server.server_close()

    # Read-only preview mode blocks ALL POST mutations with 403
    ro_server = create_dashboard_server(
        db, store, cfg, host="127.0.0.1", port=0, workspace="default", read_only=True, ollama_client=fake
    )
    ro_port = ro_server.server_address[1]
    ro_url = f"http://127.0.0.1:{ro_port}"
    t2 = threading.Thread(target=ro_server.serve_forever, daemon=True)
    t2.start()
    try:
        st_ro, _, _ = _http_req(
            f"{ro_url}/api/archive",
            method="POST",
            headers={"Content-Type": "application/json", "Origin": ro_url, "X-SF-CSRF-Token": ro_server.csrf_token},
            payload={"skill_name": "cache-ops", "expected_sha256": "a" * 64},
        )
        assert st_ro == 403
    finally:
        ro_server.shutdown()
        ro_server.server_close()


def test_upgrade10_dashboard_html_escapes_untrusted_text_against_xss(tmp_path: Path) -> None:
    from skillfoundry.dashboard_ui import render_dashboard_html

    cfg, db, store, fake = _setup_v3_vault(tmp_path)
    snap = collect_dashboard_snapshot(db, store, cfg, workspace="default")
    snap["staged_proposals"].append(
        {
            "run_id": "run-xss",
            "kind": "trigger_tune",
            "skill_name": "xss-skill",
            "change_type": "trigger_tune",
            "digest_pin": "a" * 64,
            "reason": "<script>alert('xss')</script>",
            "diff": "+ <img src=x onerror=alert(1)>",
            "requires_review": True,
        }
    )
    rendered = render_dashboard_html(snap, csrf_token="tok-123", read_only=True)
    assert "<script>alert('xss')</script>" not in rendered
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in rendered
    assert "&lt;img src=x onerror=alert(1)&gt;" in rendered

