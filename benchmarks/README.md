# SkillFoundry Reproducible Benchmarks

This directory contains a self-contained, zero-private-data benchmark harness (`benchmarks/run_benchmarks.py`) that constructs a 24-skill synthetic Vault in a disposable temporary directory (`examples/skills/` + 18 synthetic domain skills) and evaluates all seven engineering dimensions:

1. **Skill Retrieval & Multi-Skill Composition Accuracy** (30 labeled tasks across `direct`, `multi`, `abstain`, `ambiguous`, and `constrained`).
2. **Context & Token Consumption** (naive full-catalog injection vs routed full-body vs `foundry_read_v3` progressive `outline` and `section` slicing).
3. **Retrieval Latency** (`p50` / `p95` ms across uncached offline FTS5, warm `sf3_cache` decision hits, and local Ollama `nomic-embed-text` hybrid retrieval when running).
4. **Memory Consumption** (process RSS and Peak RSS via Windows `psapi` or POSIX `resource.getrusage`).
5. **Skill Optimization Effectiveness** (contrastive trigger-description margin improvement + 10,000-draw seed-31001 cluster-bootstrap statistical release gate).
6. **Regression Prevention** (7 live adversarial probes covering `F01`, `F05`, `F07`, `F08`, `F09`, `F10`, and `U19`).
7. **Offline Fallback Reliability** (full indexing and routing against an unreachable `http://127.0.0.1:1` model endpoint with zero unhandled exceptions).

## Running Locally

```bash
# Run offline + live local Ollama hybrid benchmark (if Ollama is running on 127.0.0.1:11434)
python -m benchmarks.run_benchmarks

# Force offline-only mode (used in GitHub Actions CI)
python -m benchmarks.run_benchmarks --offline-only
```
