## Summary

<!-- Briefly describe what this PR changes and why. Link any related issue (#...). -->

## Verification Checklist

- [ ] `python -m pytest -ra` passes with 0 failures.
- [ ] `python -m benchmarks.run_benchmarks` passes cleanly.
- [ ] Public v1/v2 MCP tool schemas, CLI flags, and SQLite v2 DDL remain backward-compatible.
- [ ] No personal file paths (`/Users/<name>`, `C:\Users\<name>`), private vault skills, `.db` files, or credentials are included.
- [ ] Security & trust invariants hold (no automatic promotion, untrusted packages never executed, missing behavioral grades fail closed).
