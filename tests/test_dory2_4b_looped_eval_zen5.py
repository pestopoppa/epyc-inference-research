"""Offline tests for run_dory2_eval_zen5."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/benchmark/dory2_4b_looped_eval"))
import run_dory2_eval_zen5 as z


def test_matrix():
    assert len(z.matrix()) == 3 * 4 * 2
    assert z.ENV["HIP_VISIBLE_DEVICES"] == "-1"


def test_numa_pinning():
    assert z.NUMA[:2] == ["numactl", "--interleave=2,3"]
    assert z.NUMA[-1] == "48-95"
    assert z.THREADS == 48


def test_overrides():
    o = z.overrides(3, "last_loop")
    assert "dory2.num_loops=int:3" in o
    assert "dory2.recurrent_kv_cache_mode=str:last_loop" in o


def test_round_and_pii():
    assert z.rnd({"a": [1.23456789]}) == {"a": [1.234568]}
    z.serialize({"x": 1.5})
    with pytest.raises(ValueError):
        z.serialize({"x": "1" * 13})


def test_parse_tbo():
    text = "key_size=64 head_size=32, OK\nkey_size=64 head_size=32, FAIL\n5/6 tests passed"
    r = z.parse_tbo(text)
    assert (r["passed"], r["total"], r["rect_cases"], r["rect_pass"]) == (5, 6, 2, 1)


def test_thermal_gate(monkeypatch):
    monkeypatch.setattr(z, "k10temp_c", lambda: 80.0)
    with pytest.raises(RuntimeError):
        z.thermal_gate()
    monkeypatch.setattr(z, "k10temp_c", lambda: 60.0)
    assert z.thermal_gate() == 60.0


def test_gpu_lib_detection(monkeypatch):
    monkeypatch.setattr(z.sp, "check_output", lambda *a, **k: "libamdhip64.so => x\nlibc.so")
    assert z.gpu_libs("x") == ["libamdhip64"]


def test_binaries_ok():
    good = {n: {"exists": True, "gpu_libs": []} for n in ("llama-bench", "test-backend-ops")}
    assert z.binaries_ok(good)
    bad = dict(good, **{"llama-bench": {"exists": True, "gpu_libs": ["libcuda"]}})
    assert not z.binaries_ok(bad)


def test_frontier_and_compare():
    rows = [
        {"q": "a", "k": 1, "mode": "m", "x": 1, "y": 1},
        {"q": "b", "k": 1, "mode": "m", "x": 2, "y": 2},
    ]
    assert z.frontier(rows, ["x", "y"]) == [("b", 1, "m")]
    zen = [{"q": "a", "k": 1, "mode": "m", "tg128": 10.0, "pp512": 100.0}]
    mi = {"benchmarks": [{"q": "a", "k": 1, "mode": "m", "tg128": 50.0, "pp512": 1000.0}]}
    r = z.compare_devices(zen, mi)[0]
    assert r["tg128_mi210_over_zen5"] == 5.0
    assert r["pp512_mi210_over_zen5"] == 10.0


def test_s1_import():
    s1 = z.load_s1()
    assert len(s1.ITEMS) == 12
    assert s1.PARITY_TEXT.startswith("A train")
