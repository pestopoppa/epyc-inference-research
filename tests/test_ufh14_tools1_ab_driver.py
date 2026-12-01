import importlib.util
import json
from pathlib import Path

import pytest

p = Path(__file__).resolve().parents[1] / "scripts/benchmark/ufh14_tools1_ab_driver.py"
s = importlib.util.spec_from_file_location("drv", p)
drv = importlib.util.module_from_spec(s)
s.loader.exec_module(drv)


def test_dry_run_exit0(capsys):
    assert drv.main(["--dry-run"]) == 0
    assert "PASS" in capsys.readouterr().out


def test_aggregate_threshold(tmp_path):
    drv._fixture(tmp_path)
    agg = drv.aggregate(drv.load_traces(tmp_path))
    assert agg["roles"]["frontdoor"]["allowlist"] == ["read_file"]
    assert agg["roles"]["toolrunner"]["allowlist"] is None


def test_render_empty():
    assert "roles: {}" in drv.render_yaml({"roles": {}})


def test_missing_traces(tmp_path):
    assert drv.load_traces(tmp_path / "nope") == []


def test_paired_stats_empty():
    assert drv.paired_stats([]) == {"n": 0}


def test_live_refused_without_window(tmp_path, monkeypatch):
    monkeypatch.delenv("WINDOW_CONFIRMED", raising=False)
    out = tmp_path / "a.yaml"
    rc = drv.main(["--ab", "--traces", str(tmp_path), "--allowlist-out", str(out)])
    assert rc == 2


def test_live_no_http_without_window(tmp_path, monkeypatch):
    monkeypatch.delenv("WINDOW_CONFIRMED", raising=False)
    monkeypatch.setattr(drv, "_post", lambda *a, **k: pytest.fail("HTTP attempted"))
    drv.main(["--ab", "--traces", str(tmp_path), "--allowlist-out", str(tmp_path / "x.yaml")])


def test_ab_with_stub(monkeypatch):
    def fake(ep, payload, timeout=0):
        n = len(payload["tools"])
        return {"usage": {"prompt_tokens": 10 * n},
                "choices": [{"message": {"tool_calls": [{"function": {"name": "a"}}]}}]}
    monkeypatch.setattr(drv, "_post", fake)
    tools = [{"function": {"name": "a"}}, {"function": {"name": "b"}}]
    r = drv.run_ab("x", [{"id": 1, "role": "r", "messages": [], "expected_tool": "a"}],
                   tools, {"r": ["a"]})
    assert r["stats"]["prompt_token_delta"] == -10
    assert r["stats"]["accuracy_cap"] == 1
    json.dumps(r)
