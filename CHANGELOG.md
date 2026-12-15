# Changelog

All notable changes to SkillFoundry are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
