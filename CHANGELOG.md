# Changelog

All notable changes to SkillFoundry are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.0] - 2026-12-19

### Changed (Breaking MCP Tool Surface Consolidation)
- **17-Tool Verb-First MCP Refactor (`skillfoundry/mcp_server.py`, `consolidation.py`, `v3/services.py`):** Consolidated the 24-tool MCP surface down to 17 distinct verb-first tools, removing all 6 `_v3` tool suffixes and merging overlapping v1/v2/v3 pairs into unified `foundry_find`, `foundry_plan`, `foundry_get`, `foundry_report`, `foundry_inspect`, `foundry_audit`, and `foundry_stats` tools while adding dedicated `foundry_promote` and `foundry_purge` lifecycle tools.
- **100% Nested Schema Documentation & MCP `ToolAnnotations`:** Documented every nested Pydantic parameter field (`129/129`), aligned 8-cause failure attribution descriptions with enum values, and attached explicit `ToolAnnotations` (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) across all 17 tools.

### Added
- **Repository Hero Banner (`docs/assets/skillfoundry-banner.jpg`, `README.md`):** Added official SkillFoundry visual banner and `uvx` / `pipx` quickstart commands.

## [0.4.1] - 2026-12-19

### Added
- **OpenSSF Scorecard Workflow (`.github/workflows/scorecard.yml`):** Automated SHA-pinned OpenSSF Scorecard supply-chain security scanning with SARIF uploads to GitHub Code Scanning and public Scorecard badge reporting.
- **Native Client Verification Receipts (`docs/CLIENT-VERIFICATION.md`):** Documented redacted end-to-end native MCP acceptance receipts (including forced `OLLAMA_HOST=http://127.0.0.1:1` offline FTS5 fallback) for Claude Code `2.1.335` and Google Antigravity `1.6.1`.

### Improved
- **Routing Accuracy, Progressive Multi-Skill Packing & Abstention Calibration (`v3/planner.py`, `v3/decompose.py`, `v3/migrate.py`, `db.py`):** Preserved primary query terms ahead of morphological/domain expansions in 24-slot FTS5 queries, prevented plural-stripping corruption on technical terms ending in `s` (`postgres`, `nextjs`, `kubernetes`, `redis`, `canvas`, `status`), added vertical precondition and deliverable-format alignment (`xlsx`, `docx`, `pptx`, `sql`), enabled U16 progressive mandatory-section packing across multi-skill plans, cached per-skill token sets, and calibrated `ln(N)` IDF-scaled single-skill activation thresholds. On the maintainer 500-task blind evaluation (`300 dev + 200 frozen holdout`), combined accuracy rose from `58.40%` (`292/500`) to `72.00%` (`360/500`; `83.67%` on `dev`, `88.00%` combined top-3 recall, `49.00%` exact multi-skill composition) at `218–221 ms` median latency.
- **Fast Single-Transaction Graph Enrichment & Registry Backfill (`v3/graph_enricher.py`, `v3/migrate.py`, `v3/store.py`):** Avoided recursive directory scans across flat single-file vault entries and batched `sf3_edges` / manifest updates into a single SQLite transaction (`batch_apply_enrichment`).

### Fixed
- **Broken Relative Link Staging Severity (`acquisition.py`):** Classify broken relative markdown links during `acquire_candidate` as low-severity staging warnings so candidate packages stage cleanly while `validate_skill_package` and `adopt` continue to block promotion until portability passes.
- **Windows Scheduled Nightly Runner (`plugin/windows/run-sleep.ps1`, `cli.py`):** Force `PYTHONUTF8=1`, run from repository root, prevent PowerShell 5.1 `$ErrorActionPreference = "Stop"` from aborting on Python stderr warnings during `*>>` log redirection, and register `-WindowStyle Hidden` in `schtasks`.

## [0.4.0] - 2026-12-18

### Added
- **Blinded Paired Evaluation Worker (`skillfoundry/v3/eval_worker.py`, `skillfoundry eval-run`):** Dequeues `sf3_evaluations`, runs blinded paired baseline-vs-candidate trials, persists `sf3_trials`, computes cluster-bootstrap confidence bounds, and stages human-reviewed approvals (`auto_promote` remains disabled).
- **Automated Dependency Graph Enricher (`skillfoundry/v3/graph_enricher.py`, `skillfoundry enrich-graph`):** Infers required tools, I/O artifacts, permission surfaces, and `sf3_edges` (`requires`, `conflicts`, `complements`, `alternative`) across active catalogs.
- **Overlap-Cluster Consolidation & Playbook Synthesis (`skillfoundry/consolidation.py`, `skillfoundry cluster-consolidate`):** Stages non-destructive router-hub drafts for high-overlap clusters and composite playbooks from recurring multi-skill decision chains.
- **Isolated Subprocess Behavioral Sandbox & Context Packer (`skillfoundry/sandbox.py`):** Runs candidate validation fixtures inside isolated subprocess sandboxes and packs section-aware multi-skill context within strict token budgets.
- **Strict SemVer & Automated `SKILL_CARD.md` Documentation (`skillfoundry/semver_docs.py`):** Computes deterministic `patch`/`minor`/`major` semantic version bumps across revisions and generates standardized `SKILL_CARD.md` summaries.
- **Cross-Harness Lockfiles, Passive Hooks & MCP Health Checks (`skillfoundry/harness_sync.py`, `skillfoundry sync-harnesses`):** Generates deterministic `skillfoundry.lock.json` active-version lockfiles, non-blocking passive telemetry hooks (`.sh` / `.ps1`), and strictly read-only MCP client config diagnostics.
- **Local Governance & Evidence Dashboard (`skillfoundry/dashboard_ui.py`, `skillfoundry dashboard`):** Zero-dependency `127.0.0.1`-only local HTTP dashboard with CSRF, Same-Origin, and SHA-256 digest-pinned governance review.

### Fixed
- **Windows UTF-8 BOM Config Loading (`config.py`, `harness_sync.py`, `cli.py`):** Decode user-editable JSON configuration and lockfiles with `utf-8-sig` so files saved with a Windows UTF-8 BOM load without `JSONDecodeError`.

## [0.3.1] - 2026-12-15

- Bundle the canonical entry skill, client templates, and synthetic skills in
  built wheels. Export them with `skillfoundry starter DIRECTORY` without
  editing any client or vault.
- Gate offline routing accuracy by category, save per-job JSON in CI, and smoke
  test the built wheel over MCP stdio.
- Separate public synthetic results from the maintainer-reported larger study
  and document the limits of client verification.

## [0.3.0] - 2026-12-14

### Added
- **SkillFoundry 3.0 Additive SQLite Registry (`skillfoundry/v3/`):** Four atomic migrations (`301_registry.sql` through `304_operations.sql`) adding 14 `sf3_*` tables for immutable package revisions, head pointers, dependency/conflict edges, pinned routing decisions, paired evaluation trials, approvals, write-ahead operations, receipts, caches, and workspace-scoped events.
- **Task Decomposition & Multi-Skill Sequence Composition (`U01`–`U04`):** Preserves short capability tokens (`UI`, `QA`, `AI`, `C#`), detects trivial abstentions, missing-context clarifications, and denied-tool/offline/budget blocks; resolves prerequisite/conflict graphs and composes ordered multi-skill plans (`<= 3` skills) with input/output handoff verification.
- **Expected-Success Ranker & High-IDF FTS5 Expansion (`U02`):** Combines hybrid dense + BM25 retrieval with verified historical outcomes, model/client profile fit, proportional capability coverage, reliability smoothing, and token-budget efficiency.
- **Progressive Context Reader (`U16`, `foundry_read_v3`):** Loads `outline`, targeted `section`, or `full` skill instructions pinned to a `decision_id` and `package_sha`, reducing loaded skill tokens by 72%–87% on multi-section skills while preserving mandatory rules.
- **Independent Multi-Arm Benchmarking & Statistical Release Gate (`U07`, `U10`):** Compares candidates against `no_skill`, `incumbent`, `prior_version`, and `competitor`; requires `>= 30` real observed/curated paired trials, a 10,000-draw cluster-bootstrap 95% lower confidence bound `> 0`, zero critical regressions, and explicit unexpired manual approval.
- **Six Additive Draft 2020-12 Validated MCP Tools:** `foundry_plan_v3`, `foundry_read_v3`, `foundry_report_v3`, `foundry_evaluate_v3`, `foundry_metrics_v3`, and `foundry_status_v3` (opt-in via `config.json` `v3` flags; disabled by default for zero-disruption upgrades).
- **Three Additive CLI Commands:** `migrate-v3`, `metrics-v3`, and `status-v3`.
- **Approved Local Directory Discovery (`U05`):** `LocalDirectoryDiscoveryAdapter` (`skillfoundry/adapters/local_dir.py`) for indexing approved monorepo/local skill collections offline.
- **Controlled Shadow-Only Self-Improvement (`U18`, `U19`):** Workspace-scoped operating evidence dashboard and shadow-mode meta-optimizer with hard-coded immutability boundaries protecting approval authority, trust policy, security rules, and benchmark answers.
- **Open-Source Release Infrastructure:** Portable cross-platform client templates, POSIX `run-sleep.sh` runner, synthetic `examples/skills/` corpus, standalone `benchmarks/` suite, GitHub Actions multi-OS CI, and complete governance documentation.

### Fixed
- **Judge Rejection & Coverage Integrity (`F01`–`F03`):** Resolver now honors explicit judge rejections, preserves 2-character capability requirements, and enforces token budgets across single-skill routes.
- **Discovery Cache Invalidation (`F04`):** Cache keys now hash full canonical source configuration (`repo`, `branch`, revision, and license policy).
- **Strict Behavioral Validation & Evidence Separation (`F05`–`F07`):** Incomplete, empty, or timed-out behavioral grades fail closed instead of falling back to structural lint; legacy unlinked reports never misattribute credit across interleaved queries; synthetic stress tasks are tagged `origin="dream", split="train"` with `reviewed=False`.
- **Transactional Promotion, Crash Recovery & Exact-Digest Rollback (`F08`–`F13`):** Ambiguous `run_id` adoption fails closed; failed package validation blocks promotion; `cull --delete` requires a byte-verified Git snapshot; rollback verifies exact historical SHA-256 digests across content-addressed blobs and full Git history; mid-adoption crashes compensate deterministically; archive/restore preserves monotonic version identity; quality scoring and culling share one unified protection set.
- **Windows IPv6 Loopback Latency (`ollama_client.py`):** Normalizing `localhost` to `127.0.0.1` with persistent HTTP keep-alive connection pooling eliminated 2,050 ms Windows IPv6 TCP SYN fallback delays, cutting routine local hybrid routing median latency to ~200 ms (~79 ms cached).

## [0.2.0] - 2026-12-06

### Added
- Federated read-only GitHub skill discovery (`foundry_discover`) with secret/path query redaction and SQLite caching.
- Quarantine package inspector (`foundry_inspect`) and transactional acquisition (`foundry_acquire`) with SPDX license gates and static hazard scanning.
- Local skill creator (`foundry_create`), structural + behavioral validator (`foundry_validate`), unified task resolver (`foundry_resolve`), and multi-skill composer (`foundry_compose`).
- Redacted workflow/lesson extractor (`foundry_extract`) with deduplication.
- Transactional rollback (`foundry_rollback`) and gated evolution (`foundry_evolve`).

## [0.1.0] - 2026-12-05

### Added
- Initial local-first SkillFoundry engine: recursive `SKILL.md` scanner, compact skill cards, SQLite WAL + FTS5 BM25 + `nomic-embed-text` dense vector RRF + MMR retrieval (`foundry_find`, `foundry_get`, `foundry_brainstorm`).
- Confidence-gated `gemma4:e2b` daytime judge (`keep_alive="0"`), append-only outcome telemetry (`foundry_report`, `foundry_stats`), structural quality scorer (`foundry_quality`), duplicate cluster auditor (`foundry_audit`), contrastive trigger tuner, and `microsoft/SkillOpt` sleep bridge (`qwen2.5-coder:7b`).
