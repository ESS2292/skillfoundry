---
name: postgresql-query-optimizer
description: Write and review deterministic PostgreSQL queries, window functions, composite indexes, and EXPLAIN ANALYZE execution plans.
---

# PostgreSQL Query Optimizer

## When to Use
Use when authoring SQL queries for latest-row-per-group lookups, interval overlap checks, pagination, or diagnosing sequential scans on large PostgreSQL tables.

## When NOT to Use
Do not use for in-memory pandas dataframe filtering or client-side UI sorting.

## Rules
1. Always include a deterministic tie-breaker column (such as primary key ID) in `ORDER BY` and `ROW_NUMBER()` window clauses.
2. Prefer keyset (cursor) pagination over large `OFFSET` scans on high-cardinality tables.
3. Bound result sets explicitly with `LIMIT` unless streaming a batch export cursor.

## Workflow
1. Express latest-record lookups with `DISTINCT ON` or `ROW_NUMBER() OVER (PARTITION BY ... ORDER BY updated_at DESC, id DESC)`.
2. Match composite index column order `(partition_col, sort_col DESC, tie_breaker DESC)` to eliminate sort steps.
3. Inspect `EXPLAIN (ANALYZE, BUFFERS)` output to confirm index-only or index scans over sequential table scans.

## Verification
- Confirm tie-breaking determinism on rows sharing identical timestamps.
- Confirm zero unbounded full-table scans on million-row predicates.

## Examples
```sql
SELECT DISTINCT ON (document_id)
    document_id, revision_id, edited_at
FROM document_revisions
ORDER BY document_id, edited_at DESC, revision_id DESC;
```
