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


def _aa(n, flips, arm="base"):
    a = {str(i): 1 for i in range(n)}
    b = {str(i): int(i >= flips) for i in range(n)}
    return [{"arm": arm, "results": a}, {"arm": arm, "results": b}]


def _pairs(n, lost=0, delta=-10):
    return [{"task": i, "base": {"prompt_tokens": 100, "correct": 1, "tool_ok": 1},
             "cap": {"prompt_tokens": 100 + delta, "correct": int(i >= lost), "tool_ok": 1}}
            for i in range(n)]


def test_aa_discordance():
    assert drv.aa_discordance(_aa(20, 2))["d"] == pytest.approx(0.1)
    three = _aa(20, 2) + _aa(20, 2)[:1]
    cal = drv.aa_discordance(three)
    assert cal["d"] == pytest.approx(0.2 / 3) and cal["flipped_any"] == 2


@pytest.mark.parametrize("runs", [[], _aa(10, 1)[:1], _aa(10, 1)[:1] + _aa(10, 1, "cap")[1:],
                                  _aa(10, 1)[:1] + _aa(11, 1)[1:]])
def test_aa_discordance_rejects(runs):
    with pytest.raises(ValueError):
        drv.aa_discordance(runs)


def test_exact_power_floor():
    for mde, floor in ((0.10, 80), (0.05, 340)):
        exact = drv.exact_n_min(0.10, mde)
        assert drv.mcnemar_power(exact, 0.10, mde) >= 0.8 > drv.mcnemar_power(exact - 1, 0.10, mde)
        assert drv.required_n(0.10, mde) == floor
    assert (drv.exact_n_min(0.10, 0.10), drv.exact_n_min(0.10, 0.05)) == (78, 337)
    assert drv._crit(5) == -1 and drv._crit(6) == 0


def test_gate_underpowered_and_powered():
    low = drv.gate_verdict(_pairs(79), _aa(79, 8), 0.10)
    assert low["verdict"] == "INSUFFICIENT_POWER" and low["status"] == "UNDERPOWERED"
    assert low["n"] == 79 and low["n_min"] >= 80 and low["d"] == pytest.approx(8 / 79)
    assert drv.gate_verdict(_pairs(100), _aa(100, 10), 0.10)["verdict"] == "GO"
    assert drv.gate_verdict(_pairs(100, lost=15), _aa(100, 10), 0.10)["verdict"] == "DROP"
    assert drv.gate_verdict(_pairs(100, delta=0), _aa(100, 10), 0.10)["verdict"] == "DROP"


@pytest.mark.parametrize("runs", [[], _aa(400, 40)[:1], _aa(399, 40)])
def test_gate_missing_calibration(runs):
    g = drv.gate_verdict(_pairs(400), runs, 0.10)
    assert g["verdict"] == "INSUFFICIENT_POWER" and g["n"] == 400 and g["reason"]


def test_main_ab_fails_closed_without_aa(tmp_path, monkeypatch):
    monkeypatch.setenv("WINDOW_CONFIRMED", "1")
    monkeypatch.setattr(drv, "run_ab", lambda *a: {"pairs": _pairs(3), "stats": {}})
    (tmp_path / "t.json").write_text("[]")
    rc = drv.main(["--ab", "--traces", str(tmp_path), "--allowlist-out", str(tmp_path / "a.yaml"),
                   "--tasks", str(tmp_path / "t.json"), "--tools", str(tmp_path / "t.json"),
                   "--report-out", str(tmp_path / "r.json")])
    assert rc == 3
    assert json.loads((tmp_path / "r.json").read_text())["gate"]["verdict"] == "INSUFFICIENT_POWER"
