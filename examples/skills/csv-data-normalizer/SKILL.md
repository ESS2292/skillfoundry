---
name: csv-data-normalizer
description: Export, clean, and normalize structured notes or tabular records into validated UTF-8 CSV tables with deterministic headers.
---

# CSV Data Normalizer

## When to Use
Use when converting unstructured meeting notes, JSON records, or raw extracts into clean RFC-4180 compliant CSV files with typed columns.

## When NOT to Use
Do not use for multi-sheet Excel formula workbooks or binary Parquet archives.

## Rules
1. Encode output strictly as UTF-8 without BOM unless an explicit legacy consumer requires UTF-8-SIG.
2. Quote every field containing commas, double quotes, or line breaks via Python's `csv.writer` (`lineterminator="\n"`).
3. Reject or quarantine malformed rows into a structured error report rather than silently dropping records.

## Workflow
1. Define canonical snake_case column headers and expected field types.
2. Normalize whitespace, ISO-8601 dates (`YYYY-MM-DD`), and finite numeric values.
3. Emit the normalized CSV table together with a row-count and rejected-row summary.

## Verification
- Parse the emitted CSV back with `csv.DictReader` and assert header order and exact valid row count.
- Confirm zero NaN/Infinity literals in numeric columns.

## Examples
```python
import csv, sys
writer = csv.DictWriter(sys.stdout, fieldnames=["topic", "duration_minutes"], lineterminator="\n")
writer.writeheader()
writer.writerow({"topic": "Architecture Review", "duration_minutes": 25})
```
