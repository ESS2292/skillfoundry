# Contributing to SkillFoundry

Thank you for contributing to SkillFoundry! SkillFoundry is built around deterministic local-first reliability, strict supply-chain safety, and measurable empirical evidence.

## Development Setup

SkillFoundry requires **Python 3.11+** and `git`. Local LLM features optionally use [Ollama](https://ollama.com/) (`nomic-embed-text`, `gemma4:e2b`, `qwen2.5-coder:7b`), while all automated tests and offline FTS5 workflows run completely without external network or GPU dependencies.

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

## Running Tests & Benchmarks

Always run the full test suite and reproducible benchmark check before opening a pull request:

```bash
# Run all unit, integration, contract, and client-protocol tests
python -m pytest -ra

# Run the standalone synthetic benchmark suite (zero network / zero private vault required)
python -m benchmarks.run_benchmarks

# Run the interactive synthetic walkthrough
python examples/demo_walkthrough.py

# Verify clean wheel and sdist packaging
python -m build
```

## Engineering & Safety Rules

1. **Preserve Public Interfaces:** Existing v1/v2 MCP tools (18 tools), CLI subcommands (24 actions), and SQLite v2 schemas must remain backward-compatible. New capabilities belong behind additive schemas or opt-in `v3` feature flags (`off` by default).
2. **Never Commit Private Data or Machine Paths:**
   - Never commit personal skill vaults, `.db` / `.sqlite` files, `.env` files, API tokens, email addresses, or hardcoded `/Users/<name>` / `C:\Users\<name>` paths.
   - Use `tmp_path` fixtures and synthetic identifiers (`devuser`, `example.invalid`) in tests.
3. **Fail Closed on Trust & Recovery:**
   - Staged packages are untrusted data and must never be executed during inspection, validation, or testing.
   - Missing or malformed behavioral evaluation grades must fail closed (`passed=False`), never fall back to structural lint scores.
   - File mutations and rollbacks must verify exact SHA-256 digests and preserve write-ahead recovery journals.
4. **Honest Evidence:** Never hardcode benchmark answers, branch on test case IDs, or report unmeasured performance multipliers.

## Pull Request Process

1. Fork the repository and create a focused feature/fix branch (`feat/...` or `fix/...`).
2. Add regression tests reproducing any bug before fixing it.
3. Confirm `python -m pytest -ra` and `python -m benchmarks.run_benchmarks` pass on your platform.
4. Complete the checklist in `.github/PULL_REQUEST_TEMPLATE.md`.
