"""Section 1 regression: routine package validation must never execute untrusted package scripts."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.validation import validate_skill_package


def test_section1_validation_never_executes_package_scripts(
    tmp_foundry: FoundryConfig,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Validation must be static and offline: zero subprocess calls even when scripts and tests/cases.json exist."""
    db = FoundryDB(tmp_foundry.db_file)
    pkg = tmp_path / "pkg_with_test"
    (pkg / "scripts").mkdir(parents=True)
    (pkg / "tests").mkdir(parents=True)
    marker = tmp_path / "executed.marker"

    (pkg / "SKILL.md").write_text(
        "---\n"
        "name: static-check-demo\n"
        "description: Format structured notes and verify markdown output safely.\n"
        "---\n"
        "# Static Check Demo\n\n"
        "## When to use\n"
        "Use when formatting notes. Do not use for arbitrary shell execution.\n\n"
        "## Steps\n"
        "1. Parse the input markdown headings and lists.\n"
        "2. Normalize spacing across sections cleanly.\n"
        "3. Verify the resulting markdown renders without errors.\n",
        encoding="utf-8",
    )
    (pkg / "scripts" / "demo.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('RAN')\nprint('ok')\n",
        encoding="utf-8",
    )
    (pkg / "tests" / "cases.json").write_text(
        json.dumps([{"id": "t1", "command": ["python", "scripts/demo.py"], "expect_exit": 0}]),
        encoding="utf-8",
    )

    attempts: list = []

    def _forbid_subprocess(*args, **kwargs):
        attempts.append((args, kwargs))
        raise AssertionError(f"Unexpected subprocess execution during validation: {args!r}")

    monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

    report = validate_skill_package(db, tmp_foundry, pkg, target_type="package", run_behavioral=False)
    assert attempts == [], f"Validation attempted subprocess execution: {attempts}"
    assert not marker.exists(), "Untrusted package script executed during validation!"
    assert any("unrun" in w.lower() or "skipped" in w.lower() or "review" in w.lower() for w in report.warnings)
