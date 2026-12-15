# SkillFoundry Roadmap

SkillFoundry's mission is to provide a reliable, local-first, zero-mandatory-API-cost skill intelligence layer for AI coding agents — combining out-of-context vault curation, multi-skill composition, supply-chain verification, and statistically gated self-improvement.

## Shipped — `v0.3.0` (Current Release)
- [x] Out-of-context Git-backed Skill Vault + SQLite WAL/FTS5 + dense vector hybrid retrieval (`nomic-embed-text`).
- [x] 18 v1/v2 MCP tools + 6 additive Draft 2020-12 validated `*_v3` MCP tools (24 tools total) and 27 CLI commands.
- [x] Intelligent task decomposition (`U01`), expected-success ranking (`U02`), prerequisite/conflict graph solver (`U03`), and bounded multi-skill composition (`U04`).
- [x] Progressive `outline` / `section` / `full` context loading (`U16`) cutting loaded skill tokens by 72%–87%.
- [x] Quarantine supply-chain inspection (`U06`), SPDX license policy enforcement, prompt-injection linting, and secret/path redaction.
- [x] Write-ahead operation journaling (`sf3_operations`), deterministic crash compensation, content-addressed blob backups, and SHA-256 digest-verified rollback.
- [x] Paired multi-arm benchmarking (`U07`), 10,000-draw cluster-bootstrap statistical release gate (`U10`), and shadow-only recursive self-improvement with immutable governance boundaries (`U19`).

## Near-Term — `v0.4.0` (Cross-Platform Operations & Provenance Attestations)
- [ ] **Native POSIX Schedulers:** Built-in `systemd --user` timer (Linux) and `launchd` plist (macOS) installers in `skillfoundry install-schedule` alongside Windows Task Scheduler (`schtasks`).
- [ ] **Cryptographic Provenance Attestations:** Optional Sigstore / SSH-signature verification on imported external skill manifests (`sf3_revisions`).
- [ ] **Borderline-Only Lightweight Re-Ranker:** Optional sub-500M local ONNX/GGUF cross-encoder tier between deterministic hybrid ranking (~200 ms) and full LLM judging (`gemma4:e2b`) to sharpen out-of-catalog abstention on older GPUs without cold-load latency.

## Mid-Term — `v0.5.0` (Isolated Trial Sandboxes & Team Vault Sync)
- [ ] **Ephemeral Container Trial Runner:** Optional rootless Docker / Podman / Windows Sandbox harness for executing candidate skill verification checks on real code fixtures with network disabled during `SkillOpt` overnight sleep runs.
- [ ] **Read-Only Team Vault Mirrors:** Signed Git-bundle synchronization allowing engineering teams to share curated skill revisions and redacted `sf3_lessons` across machines without a central cloud database.
- [ ] **Interactive Terminal & HTML Evidence Explorer:** Standalone local viewer for `foundry_metrics_v3` paired evaluation distributions, token-efficiency trends, and duplicate consolidation previews.

## Long-Term — `v1.0.0` (Stable v3 Default Cutover)
- [ ] Graduate `v3` tools from opt-in (`mode: "off"` default) to default active profile after multi-platform field validation across MCP clients.
- [ ] Formalize the `v3.manifest.schema.json` specification as a portable open standard for versioned, dependency-aware agent skill packages.
