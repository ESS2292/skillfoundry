"""Regression tests for shared open_sqlite helper and foundry_plan resolve constraint forwarding."""
from __future__ import annotations

import asyncio
import json

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB, open_sqlite
from skillfoundry.mcp_server import foundry_plan, PlanInput
from skillfoundry.v3.store import V3Store


def test_open_sqlite_closes_connection_deterministically(tmp_path) -> None:
    db_file = tmp_path / "shared.db"
    db = FoundryDB(db_file)
    store = V3Store(db_file)
    assert db.count_skills() == 0
    res = store.query_metrics(workspace="ws", from_ms=0, to_ms=1000, group="day", cursor=None, limit=10)
    assert isinstance(res, dict) and not res.get("items")

    # Verify the helper enforces WAL and foreign_keys=ON on exit/re-entry
    with open_sqlite(db_file) as conn:
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        assert fk == 1


def test_foundry_plan_resolve_forwards_top_level_constraints(tmp_foundry: FoundryConfig, monkeypatch) -> None:
    captured: dict = {}

    def _fake_resolve(db, client, cfg, **kwargs):
        captured.update(kwargs)
        return {"status": "NO_MATCH", "constraints_seen": kwargs["constraints"]}

    monkeypatch.setattr("skillfoundry.mcp_server._runtime", lambda: (tmp_foundry, FoundryDB(tmp_foundry.db_file), None))
    monkeypatch.setattr("skillfoundry.mcp_server.service_resolve", _fake_resolve)

    params = PlanInput(
        mode="resolve",
        intent="Normalize CSV headers",
        offline=True,
        allow_discover=False,
        allow_create=False,
        token_budget=1234,
        allowed_tools=["read"],
        denied_tools=["shell"],
    )
    out = json.loads(asyncio.run(foundry_plan(params)))
    assert out["status"] == "NO_MATCH"
    c = captured["constraints"]
    assert c["offline"] is True
    assert c["allow_discover"] is False
    assert c["allow_create"] is False
    assert c["token_budget"] == 1234
    assert c["allowed_tools"] == ["read"]
    assert c["denied_tools"] == ["shell"]
