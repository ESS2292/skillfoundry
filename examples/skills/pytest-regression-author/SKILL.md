---
name: pytest-regression-author
description: Author deterministic, isolated pytest unit and regression tests using tmp_path fixtures, fault injection, and exact assertions.
---

# Pytest Regression Author

## When to Use
Use when reproducing defects, testing crash recovery, or verifying CLI/library contracts in Python without external network or global state dependencies.

## When NOT to Use
Do not use for live load-testing against production customer endpoints.

## Rules
1. Isolate every filesystem and SQLite test inside `tmp_path` and override environment variables via `monkeypatch`.
2. Reproduce the bug with a failing test before modifying production code, and never weaken existing assertions to force a pass.
3. Disable external network access in unit suites (`OLLAMA_HOST=http://127.0.0.1:1`) and use deterministic mock clients.

## Workflow
1. Construct minimal synthetic fixtures representing both the happy path and adversarial/corrupted inputs.
2. Inject deterministic faults (timeouts, mid-transaction exceptions, malformed payloads) at boundaries.
3. Assert exact state invariants, return codes, and zero side effects outside `tmp_path`.

## Verification
- Run `python -m pytest -p no:cacheprovider -ra` and confirm deterministic pass across repeated runs.
