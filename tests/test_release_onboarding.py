from pathlib import Path

import pytest

from benchmarks.run_benchmarks import ROUTING_BASELINE, routing_gate
from skillfoundry.cli import main
from skillfoundry.config import FoundryConfig
from skillfoundry.starter import source_assets


def test_starter_exports_exact_checkout_assets_without_overwrite(tmp_path):
    out = tmp_path / "starter"
    assert main(["starter", str(out)]) == 0
    root = Path(__file__).resolve().parent.parent
    expected = {name: path.read_bytes() for name, path in source_assets(root)}
    exported = {
        path.relative_to(out).as_posix(): path.read_bytes()
        for path in out.rglob("*") if path.is_file()
    }
    assert exported == expected
    (out / "SKILL.md").write_text("user edited")
    with pytest.raises(SystemExit) as exc:
        main(["starter", str(out)])
    assert exc.value.code == 2
    assert (out / "SKILL.md").read_text() == "user edited"


def test_routing_gate_fails_category_drop_despite_other_scores():
    report = {"correct_by_kind": dict(ROUTING_BASELINE), "constrained_unsafe_activations": 0}
    assert routing_gate(report) == []
    report["correct_by_kind"]["multi"] -= 1
    report["correct_by_kind"]["direct"] += 1
    assert routing_gate(report) == ["multi: 5 correct, expected at least 6"]


def test_routing_gate_fails_missing_category_or_unsafe_activation():
    counts = {name: value for name, value in ROUTING_BASELINE.items() if name != "constrained"}
    report = {"correct_by_kind": counts, "constrained_unsafe_activations": 1}
    errors = routing_gate(report)
    assert len(errors) == 2
    assert "constrained: 0 correct" in errors[0]


def test_config_load_handles_utf8_bom(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_bytes(b'\xef\xbb\xbf{"v3": {"enabled": true, "mode": "active"}, "judge_top_n": 7}\n')
    loaded = FoundryConfig.load(cfg_path)
    assert loaded.v3.get("mode") == "active"
    assert loaded.judge_top_n == 7
