# SkillFoundry

<p align="center">
  <img src="docs/assets/skillfoundry-banner.jpg" alt="SkillFoundry — Keep agent skills out of context. Route, inspect, and evolve over MCP." width="100%">
</p>

**Local-first skill intelligence, multi-skill composition, supply-chain trust, and validation-gated self-improvement for AI coding agents.**

[![CI](https://github.com/ESS2292/skillfoundry/actions/workflows/ci.yml/badge.svg)](https://github.com/ESS2292/skillfoundry/actions/workflows/ci.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/ESS2292/skillfoundry/badge)](https://scorecard.dev/viewer/?uri=github.com/ESS2292/skillfoundry)
[![PyPI version](https://img.shields.io/pypi/v/skillfoundry.svg)](https://pypi.org/project/skillfoundry/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![MCP Compatible](https://img.shields.io/badge/MCP-FastMCP%20stdio-00A67E.svg)](skillfoundry/mcp_server.py)

---

## Why SkillFoundry?

Modern AI coding agents (Claude Code, Codex, Cursor, GitHub Copilot, Antigravity, Kiro, OpenCode, Kerr, Grok Build) degrade rapidly when hundreds of `SKILL.md` instruction files are dumped directly into their startup context:
- **Context bloat & distraction:** Loading dozens or hundreds of skills burns tens of thousands of prompt tokens before a task even starts.
- **Blind activation:** Simple keyword matchers load irrelevant skills on trivial questions, ignore denied-tool or token-budget constraints, and cannot chain multi-step workflows.
- **Unverified self-editing:** Allowing agents or optimizers to rewrite live skill files without quarantine, behavioral grading, statistical regression gates, and exact-digest rollback introduces supply-chain risk and silent regressions.

**SkillFoundry** solves all three problems locally with **\$0 mandatory paid API cost**:
1. **Out-of-Context Vault:** Keeps your full skill library in a Git-versioned Vault (`~/.skillfoundry/vault`) indexed in SQLite WAL + FTS5 + 768-d dense embeddings (`nomic-embed-text`), exposing compact retrieval and progressive section loading over MCP.
2. **Composable, Constraint-Aware Planning:** Decomposes multi-step tasks, preserves short technical requirements (`UI`, `QA`, `AI`, `C#`), checks prerequisite/conflict graphs, abstains on trivial prompts, clarifies underspecified prompts, and blocks unsafe tool/budget violations.
3. **Quarantined Supply Chain & Statistically Gated Evolution:** Inspects external and generated packages in quarantine (SPDX license allowlists, SHA-256 file pins, symlink/traversal blocks, prompt-injection linting), evolves skills offline via [Microsoft SkillOpt](https://github.com/microsoft/SkillOpt), and requires paired behavioral benchmarks + manual `adopt` approval with exact SHA-256 rollback.

---

## Key Capabilities

- **Hybrid Retrieval & Expected-Success Ranking:** Combines `nomic-embed-text` cosine similarity and stopword-free FTS5 BM25 with verified historical win rates, model/client profile fit, proportional capability coverage, and token-budget efficiency — with automatic offline FTS5 fallback when Ollama is unavailable.
- **Multi-Skill Sequence Composition:** Decomposes sequential intents into ordered subtasks (`<= 3` skills), resolves `requires` / `conflicts` / `alternative` graph edges, and verifies input/output handoffs within a shared token budget.
- **Progressive Context Slicing (72%–87% Token Reduction):** `foundry_read_v3` and `foundry_get` serve `outline` or targeted `section` slices instead of full `SKILL.md` bodies while preserving mandatory rules and verification sections.
- **Quarantine & Supply-Chain Trust:** Static hazard scanning, SPDX license enforcement, secret/path redaction (`sk-*`, `ghp_*`, JWTs, emails, private IPs, home paths), and per-file SHA-256 verification before staging.
- **Decision-Pinned Telemetry & Cross-Agent Learning:** Pins outcomes (`worked`, `wrong_match`, `used_and_failed`) to exact `decision_id` and `package_sha`, classifies 7 failure causes, and extracts redacted, deduplicated lessons scoped by workspace permissions.
- **Crash-Safe Journaling & Exact-Digest Rollback:** Write-ahead operation journals, content-addressed blob backups, byte-verified Git pre-cull snapshots, and SHA-256-verified historical version rollback.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full system diagrams, SQLite schema tables, and scoring formulas.

---

## Supported Platforms & Hardware

| Platform | Core Engine, MCP Server, CLI, Vault & Tests | Scheduled Nightly Maintenance (`install-schedule`) |
| :--- | :---: | :---: |
| **Windows 10 / 11 (x64)** | Supported & Verified | Supported natively via Windows Task Scheduler (`schtasks` + `plugin/windows/run-sleep.ps1`) |
| **Linux (x64 / ARM64)** | Supported via CI | Manual `cron` setup via `plugin/posix/run-sleep.sh` (`install-schedule` prints exact `crontab` line) |
| **macOS 13+ (Apple Silicon / Intel)** | Supported via CI | Manual `cron` / `launchd` setup via `plugin/posix/run-sleep.sh` |
| **Mobile / Browser / WebAssembly** | Unsupported (requires CPython 3.11+, local filesystem, SQLite FTS5, and `git`) | Unsupported |

**Hardware Profile:** Designed to run comfortably on consumer hardware (**16 GB RAM**, ~102 MB Python RSS, 0 MB idle GPU VRAM with `keep_alive="0"`). Works 100% offline without a GPU in deterministic FTS5 mode, or locally with [Ollama](https://ollama.com/) (`nomic-embed-text`, `gemma4:e2b`, `qwen2.5-coder:7b`).

---

## Quickstart

### 1. Install SkillFoundry

Install the [v0.5.0 release from PyPI](https://pypi.org/project/skillfoundry/0.5.0/) in a clean Python 3.11+ virtual environment (or run directly via `uvx` / `pipx`):

```bash
python -m pip install "skillfoundry==0.5.0"
skillfoundry --help
skillfoundry starter ./skillfoundry-starter

# Or run / install in an isolated tool environment:
uvx skillfoundry --help
pipx install skillfoundry
```

The starter command exports version-matched client templates, the entry
`SKILL.md`, and synthetic sample skills into a new directory. It does not change
your client configuration or vault.

For contributors, benchmarks and the synthetic demo, use a source checkout instead:

```bash
git clone https://github.com/ESS2292/skillfoundry.git
cd skillfoundry
python -m venv .venv

# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

*(Optional — for dense semantic embeddings, local ambiguity judging, and overnight SkillOpt evolution):*
```bash
ollama pull nomic-embed-text
ollama pull gemma4:e2b
ollama pull qwen2.5-coder:7b
```

### 2. Try the Zero-Setup Synthetic Demo

Run the included self-contained walkthrough over `examples/skills/` (uses a disposable temporary directory and requires zero network or Ollama setup):

```bash
python examples/demo_walkthrough.py
```

### 3. Initialize Your Local Vault & Index Skills

```bash
skillfoundry init
skillfoundry reindex
skillfoundry find "design additive SQLite migrations with foreign key checks" --no-judge
skillfoundry quality
```

---

## Connecting MCP Clients

See [client verification](docs/CLIENT-VERIFICATION.md) for the installed-wheel
stdio smoke test and the distinction between template and native-client checks.

Template configurations are provided in [`plugin/configs/`](plugin/configs/) for Claude Code, Codex, Cursor, Antigravity, Grok Build, Kerr, Kiro, GitHub Copilot, and OpenCode.

Example `mcp.json` entry (replace `"python"` with the full path to `.venv/bin/python` or `.venv\\Scripts\\python.exe` if installed in a virtual environment):

```json
{
  "mcpServers": {
    "skillfoundry": {
      "command": "python",
      "args": ["-m", "skillfoundry.mcp_server"],
      "env": {
        "OLLAMA_HOST": "http://127.0.0.1:11434",
        "SKILLFOUNDRY_EMBED_MODEL": "nomic-embed-text",
        "SKILLFOUNDRY_JUDGE_MODEL": "gemma4:e2b"
      }
    }
  }
}
```

Install the front-door agent skill from [`plugin/skills/skillfoundry/SKILL.md`](plugin/skills/skillfoundry/SKILL.md) into your client's active skills directory so your agent routes non-trivial tasks through SkillFoundry automatically.

---

## MCP Tools & CLI Reference

### 17 Consolidated Verb-First MCP Tools
All 17 tools carry full MCP `ToolAnnotations` (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) and 100% documented parameter schemas:
- **Routing, Composition & Progressive Reading:** `foundry_find`, `foundry_plan`, `foundry_get`
- **Telemetry & Lesson Extraction:** `foundry_report`, `foundry_extract`
- **Discovery, Quarantine Inspection & Authoring:** `foundry_discover`, `foundry_inspect`, `foundry_acquire`, `foundry_create`
- **Evolution, Benchmarking & Gated Lifecycle:** `foundry_evolve`, `foundry_evaluate`, `foundry_promote`, `foundry_rollback`, `foundry_purge`
- **Auditing, Metrics & Indexing:** `foundry_audit`, `foundry_stats`, `foundry_reindex`

### CLI Commands
```text
skillfoundry starter | init | reindex | find | resolve | compose | discover | inspect | acquire
skillfoundry create | validate | extract | audit | quality | cull | archive | restore
skillfoundry tune-triggers | sleep | review | adopt | rollback
skillfoundry install-schedule | unschedule
skillfoundry migrate | migrate-v3 | metrics-v3 | status-v3
skillfoundry eval-run | enrich-graph | cluster-consolidate | sync-harnesses | dashboard
```

---

## Reproducible Benchmarks

SkillFoundry includes a self-contained, zero-private-data benchmark suite in [`benchmarks/`](benchmarks/) evaluating retrieval accuracy, multi-skill composition, constraint/abstention handling, progressive token savings, latency, memory consumption, optimization gating, regression prevention, and offline fallback reliability:

```bash
python -m benchmarks.run_benchmarks --output benchmarks/latest_results.json
```

The public command runs **30 synthetic tasks**. CI checks each routing category
against the v0.3.0 synthetic baseline and keeps a result artifact for each
platform/Python combination.

The following figures come from a separate **maintainer-reported evaluation**.
Its corpus and raw results are not part of this repository, so the public
benchmark does not reproduce them. On that 500-task evaluation (`300 dev + 200 frozen holdout` across a 673-skill catalog on Windows 11 / 16 GB RAM / AMD RX 580):
- **500-Task Combined Routing Accuracy:** Improved from `16.80%` (`84/500`, v2 offline FTS5), `30.20%` (`151/500`, v2 hybrid), and `58.40%` (`292/500`, v0.4.0 hybrid) to **`72.00%` (`360/500`, v0.4.1 hybrid — `83.67%` [`251/300`] on `dev` and `54.50%` [`109/200`] on unseen-family frozen `holdout`, `4.29x` over v2 FTS5 and `2.38x` over v2 hybrid)** with zero LLM judge calls.
- **Single-Skill Top-3 Recall:** **`88.00%` (`176/200`)** combined across all direct tasks (`95.00%` on `dev`, `77.50%` on frozen `holdout`).
- **Multi-Skill Ordered Composition:** Improved from `0.00%` (`0/100`) in v2 and `31.00%` (`31/100`) in v0.4.0 to **`49.00%` (`49/100`)** exact ordered multi-skill sequences (`60.00%` on `dev`, `32.50%` on frozen `holdout`).
- **Abstention & Constraint Safety:** **`90.00%` (`90/100`)** abstention accuracy on trivial/out-of-domain prompts (`100%` on `dev`, `75.0%` on unseen-family `holdout`), and **`0/50` (`100%` blocked safely)** unsafe activations on denied-tool, offline, and token-budget constrained tasks.
- **Progressive Context Reduction (`foundry_read_v3`):** **`81.4%–87.1%`** token reduction in `outline` mode and **`85.0%`** in single-`section` mode (`72.1%` for `outline + 1 target section`).
- **Latency & Memory:** **`34–79 ms`** median warm cached resolution, **`218–221 ms`** median local hybrid resolution (`nomic-embed-text`), **`~97–102 MB` RSS**, and **`0 MB`** idle judge VRAM (`keep_alive="0"`).

---

## Governance, Security & License

- **License:** [MIT License](LICENSE) — see [NOTICE](NOTICE) for third-party attributions ([Microsoft SkillOpt](https://github.com/microsoft/SkillOpt) and [The Librarian](https://github.com/aka-kika/the-librarian)).
- **Security Policy:** [SECURITY.md](SECURITY.md)
- **Contributing Guide:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Code of Conduct:** [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- **Changelog & Roadmap:** [CHANGELOG.md](CHANGELOG.md) | [ROADMAP.md](ROADMAP.md)

---

## Works well with
- [SkillFoundry](https://github.com/ESS2292/skillfoundry) — Python MCP server for progressive `SKILL.md` discovery, validation, evolution, and outcome tracking.
- [Kerr-OSS](https://github.com/ESS2292/Kerr-OSS) — Local-first multi-model AI agent workspace (Apache-2.0).
- [skyfall](https://github.com/ESS2292/skyfall) — Zero-token Windows desktop & browser automation for Google Antigravity.
