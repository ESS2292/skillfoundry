---
name: sqlite-migration-planner
description: Design additive SQLite schema migrations with foreign-key checks, WAL concurrency safety, and atomic rollback transactions.
---

# SQLite Migration Planner

## When to Use
Use this skill when adding tables, columns, or indexes to a local SQLite database while preserving backward compatibility with existing readers and writers.

## When NOT to Use
Do not use for distributed PostgreSQL partitioning or NoSQL document stores.

## Rules
1. Enable `PRAGMA foreign_keys = ON` and `PRAGMA busy_timeout = 15000` before starting migration transactions.
2. Execute schema migrations inside an explicit `BEGIN IMMEDIATE` transaction so concurrent writers cannot interleave partial DDL.
3. Keep migrations additive: never drop or rename active columns in place without a multi-step compatibility window.

## Workflow
1. Create a consistent pre-migration snapshot using the SQLite online backup API (`sqlite3.Connection.backup`).
2. Record normalized SQL SHA-256 checksums in `schema_migrations` alongside each version number.
3. Apply numbered migration scripts in deterministic order and abort if an already-applied version's checksum differs.

## Verification
- Assert `PRAGMA foreign_key_check` returns zero rows.
- Assert `PRAGMA integrity_check` returns `"ok"`.
- Re-run the migration entrypoint a second time and verify `0` new migrations are applied (idempotency).

## Examples
```sql
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS task_receipts (
    id TEXT PRIMARY KEY,
    digest_sha256 TEXT NOT NULL CHECK (length(digest_sha256) = 64),
    created_ms INTEGER NOT NULL
);
COMMIT;
```
