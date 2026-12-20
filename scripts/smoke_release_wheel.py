"""Run against an installed wheel, with no checkout or user-vault dependency."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from fastmcp import Client
from fastmcp.client.transports import StdioTransport


async def exercise_protocol(env: dict[str, str], cwd: Path) -> None:
    transport = StdioTransport(
        command=sys.executable, args=["-m", "skillfoundry.mcp_server"], env=env, cwd=str(cwd),
    )
    async with Client(transport, timeout=20) as client:
        names = {tool.name for tool in await client.list_tools()}
        assert {"foundry_stats", "foundry_find", "foundry_get"} <= names
        result = await client.call_tool("foundry_stats", {"params": {}})
        assert json.loads(result.content[0].text)["skills_indexed"] >= 1
        found = await client.call_tool("foundry_find", {"params": {
            "intent": "Normalize inconsistent CSV headers and validate column counts",
            "skip_judge": True,
        }})
        selection = json.loads(found.content[0].text)
        assert selection["suggested_skill"] == "csv-data-normalizer", selection
        read = await client.call_tool("foundry_get", {"params": {
            "skill": selection["suggested_skill"], "mode": "outline", "query_id": selection["query_id"],
        }})
        assert "## " in json.loads(read.content[0].text)["content"]
        print(f"Wheel MCP stdio: {len(names)} tools; stats, search, and progressive read passed")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="sf-wheel-") as name:
        root = Path(name)
        kit = root / "starter"
        inherited = {"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "TMPDIR"}
        env = {key: value for key, value in os.environ.items() if key.upper() in inherited}
        env.update({
            "HOME": str(root),
            "USERPROFILE": str(root),
            "PYTHONUTF8": "1",
            "SKILLFOUNDRY_HOME": str(root / "foundry"),
            "SKILLFOUNDRY_DISCOVERY_OFFLINE": "1",
            "SKILLFOUNDRY_SKILLS_DIRS": str(kit / "examples"),
            "OLLAMA_HOST": "http://127.0.0.1:1",
        })
        cli = [sys.executable, "-m", "skillfoundry.cli"]
        subprocess.run(
            [sys.executable, "-c",
             "from importlib.resources import files; "
             "assert files('skillfoundry').joinpath('_starter_assets').is_dir()"],
            env=env, cwd=root, check=True, timeout=30,
        )
        subprocess.run([*cli, "starter", str(kit)], env=env, cwd=root, check=True, timeout=30)
        assert (kit / "SKILL.md").is_file()
        assert (kit / "configs" / "codex.toml").is_file()
        subprocess.run([*cli, "reindex"], env=env, cwd=root, check=True, timeout=30)
        asyncio.run(exercise_protocol(env, root))


if __name__ == "__main__":
    main()
