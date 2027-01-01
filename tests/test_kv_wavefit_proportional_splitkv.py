import importlib.util
import os
import sys
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "kv_wavefit_proportional_splitkv.py"
_spec = importlib.util.spec_from_file_location("kv_wavefit_proportional_splitkv", _P)
m = importlib.util.module_from_spec(_spec)
sys.modules["kv_wavefit_proportional_splitkv"] = m
_spec.loader.exec_module(m)


def test_port_guards():
    for p in (8070, 8083, 8198, 8102, 8099, 8000, 9000, 18400, 18299):
        with pytest.raises(m.SafetyError):
            m.assert_experimental_port(p)
    assert m.assert_experimental_port(18300) == 18300
    assert m.assert_experimental_port(18399) == 18399


def test_live_needs_confirm():
    with pytest.raises(m.SafetyError):
        m.require_live_confirmation(False)
    m.require_live_confirmation(True)


def test_production_lexical():
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path(m.PRODUCTION_ROOT + "/x/y")


def test_production_child_symlink(tmp_path, monkeypatch):
    prod = tmp_path / "production"
    target = tmp_path / "real_kernel"
    target.mkdir()
    prod.mkdir()
    (prod / "child").symlink_to(target)
    monkeypatch.setattr(m, "PRODUCTION_ROOT", str(prod))
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path(target / "f")
    ok = tmp_path / "other"
    ok.mkdir()
    m.assert_experimental_path(ok)


def test_cli_rejects_live_without_confirm(tmp_path):
    assert m.main(["--live", "--bin-dir", str(tmp_path), "--model", "x", "--port", "18300",
                   "--out", str(tmp_path / "o.json")]) == 2


GOOD_WF = """
// wave budgets 1 2 3 4 6 8
int P_max = search(lo, hi); // binary search over waves
if (cost < best * 0.015) {}
"""
GOOD_COMMON = 'static int on = getenv("GGML_HIP_FATTN_WAVEFIT") ? 1 : 0; getenv("GGML_HIP_FATTN_WAVEFIT_INPLACE");'
GOOD_VEC = "atomicAdd(...);"


def _tree(tmp_path, wf=GOOD_WF, common=GOOD_COMMON, vec=GOOD_VEC):
    d = tmp_path / "ggml/src/ggml-cuda"
    d.mkdir(parents=True)
    (d / "fattn-wavefit.h").write_text(wf)
    (d / "fattn-common.cuh").write_text(common)
    (d / "fattn-vec.cuh").write_text(vec)
    return tmp_path


def test_audit_pass(tmp_path):
    r = m.audit_wavefit_tree(_tree(tmp_path))
    assert r["pass"], r


def test_audit_fail(tmp_path):
    r = m.audit_wavefit_tree(_tree(tmp_path, wf="", common="", vec=""))
    assert not r["pass"] and len(r["failed"]) == 5


def test_planner_mixed_batch():
    lens = [512, 1024, 8192, 65536]
    tiles = [n // 64 for n in lens]
    r = m.wavefit_plan_reference(tiles, 1, 2)
    ch = r["chosen"]
    assert ch["waves"] in m.WAVE_BUDGETS
    assert ch["ctas"] <= ch["waves"] * 104 * 2
    s = ch["splits"]
    assert s == sorted(s)  # proportional: longer sequence never gets fewer splits
    assert all(1 <= x <= t for x, t in zip(s, tiles))
    best = min(c["crit"] for c in r["candidates"])
    assert ch["crit"] <= best * 1.015
    assert ch["ctas"] == min(c["ctas"] for c in r["candidates"] if c["crit"] <= best * 1.015)


def test_planner_empty():
    with pytest.raises(ValueError):
        m.wavefit_plan_reference([], 1, 2)


def test_abba():
    b = [{"latency_ms": 10.0, "bw_gbs": 500, "tokens": "a"}] * 2
    c = [{"latency_ms": 9.0, "bw_gbs": 550, "tokens": "a"}] * 2
    assert m.evaluate_wavefit_abba(True, b, c)["verdict"] == "GO"
    assert m.evaluate_wavefit_abba(False, b, c)["verdict"] == "DROP"
    bad = [{"latency_ms": 9.0, "bw_gbs": 550, "tokens": "q"}] * 2
    assert m.evaluate_wavefit_abba(True, b, bad)["verdict"] == "DROP"
    slow = [{"latency_ms": 11.0, "bw_gbs": 450, "tokens": "a"}] * 2
    assert m.evaluate_wavefit_abba(True, b, slow)["verdict"] == "DROP"


@pytest.mark.skipif(not os.environ.get("LLAMA_WAVEFIT_SRC"), reason="no live tree")
def test_live_tree():
    assert m.audit_wavefit_tree(os.environ["LLAMA_WAVEFIT_SRC"])["pass"]
