"""Hygiene & contract guards: zero duplicate AST definitions and zero legacy MCP tool names in docs/starter."""
from __future__ import annotations

import ast
import asyncio
from collections import defaultdict
from pathlib import Path
import re

from skillfoundry.mcp_server import mcp
from skillfoundry.starter import source_assets

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOL_TOKEN_RE = re.compile(r"\bfoundry_[a-z0-9_]+\b")


def test_no_duplicate_defs_in_production_package() -> None:
    duplicates: list[str] = []
    for path in sorted((REPO_ROOT / "skillfoundry").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        top: dict[str, list[int]] = defaultdict(list)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                top[node.name].append(node.lineno)
            elif isinstance(node, ast.ClassDef):
                methods: dict[str, list[int]] = defaultdict(list)
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        methods[sub.name].append(sub.lineno)
                for name, lines in methods.items():
                    if len(lines) > 1:
                        duplicates.append(f"{path.relative_to(REPO_ROOT)}: {node.name}.{name} lines={lines}")
        for name, lines in top.items():
            if len(lines) > 1:
                duplicates.append(f"{path.relative_to(REPO_ROOT)}: {name} lines={lines}")
    assert not duplicates, "Duplicate definitions found:\n" + "\n".join(duplicates)


def test_docs_and_starter_reference_only_registered_mcp_tools() -> None:
    tools = asyncio.run(mcp.list_tools())
    registered = {t.name for t in tools}
    assert len(registered) == 17

    files_to_check: list[Path] = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "plugin" / "skills" / "skillfoundry" / "SKILL.md",
    ]
    for _, src in source_assets(REPO_ROOT):
        if src.suffix.lower() in {".md", ".json", ".toml"}:
            files_to_check.append(src)

    unknown: list[str] = []
    seen: set[Path] = set()
    for fpath in files_to_check:
        resolved = fpath.resolve()
        if resolved in seen or not fpath.is_file():
            continue
        seen.add(resolved)
        text = fpath.read_text(encoding="utf-8", errors="replace")
        for match in sorted(set(TOOL_TOKEN_RE.findall(text))):
            if match not in registered:
                unknown.append(f"{fpath.relative_to(REPO_ROOT)}: {match}")
    assert not unknown, "Stale/unregistered MCP tool references found:\n" + "\n".join(unknown)
