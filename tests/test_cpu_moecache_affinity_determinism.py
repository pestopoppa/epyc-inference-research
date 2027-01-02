import importlib.util
from pathlib import Path

import pytest

_p = Path(__file__).resolve().parents[1] / "scripts/benchmarks/cpu_moecache_affinity_nps4_sweep.py"
_s = importlib.util.spec_from_file_location("nps4_sweep", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)


def test_mask_parsing():
    assert m.parse_cpu_mask("0xf") == {0, 1, 2, 3}
    assert m.parse_cpu_mask("0-2,8,10-11") == {0, 1, 2, 8, 10, 11}
    with pytest.raises(ValueError):
        m.parse_cpu_mask("")
    with pytest.raises(ValueError):
        m.parse_cpu_mask("5-2")


def test_strict_cpu_cap():
    assert m.build_affinity_mask_plan("0xff", True, 16)["effective_threads"] == 8
    assert m.build_affinity_mask_plan("0xff", False, 16)["effective_threads"] == 16


def test_env_max_threads_cap():
    p = m.build_affinity_mask_plan("0xffff", True, 16, max_threads=4)
    assert p["effective_threads"] == 4 and p["capped_by"] == ["max_threads"]


def test_readback():
    assert m.verify_affinity_readback({0, 1}, {1: {0}, 2: {1}})["pass"]
    r = m.verify_affinity_readback({0, 1}, {1: {0}, 2: {5}})
    assert not r["pass"] and r["violations"][0]["thread"] == 2


@pytest.mark.parametrize("toks,tagged,want", [
    ([True, True], True, "decode"), ([False, True], True, "batch"),
    ([False, False], True, "batch"), ([], True, "batch"), ([True, True], False, "batch")])
def test_batch_routing(toks, tagged, want):
    assert m.classify_speculative_batch_pool(toks, tagged) == want


def test_avg_rows_integer_division():
    assert m.select_tiled_mmid_avg_rows(8, 16, 128, 2) == (1, False)
    assert m.select_tiled_mmid_avg_rows(8, 32, 128, 2) == (2, True)


def test_avg_rows_permutation_invariant():
    # At fixed tensor shape (n_expert_used, n_tokens, n_expert), avg_rows depends
    # solely on total routed assignments and is invariant to per-expert skew.
    base = m.select_tiled_mmid_avg_rows(8, 32, 128, 2)
    assert base == (2, True)
    # Different routing distributions over 128 experts summing to 8*32=256 routed rows
    # all map to the identical shape-level selection rule.
    skewed_hist = [256] + [0] * 127
    uniform_hist = [2] * 128
    assert sum(skewed_hist) == sum(uniform_hist) == 8 * 32
    for hist in (skewed_hist, uniform_hist):
        assert m.select_tiled_mmid_avg_rows(sum(hist) // 32, 32, len(hist), 2) == base
    assert m.select_tiled_mmid_avg_rows(8, 64, 128, 2) == m.select_tiled_mmid_avg_rows(64, 8, 128, 2)


def test_determinism_gate():
    ok = [{"divergent": False, "T": 16, "cost_ms": 2.0}] * 24
    assert m.evaluate_cross_slot_determinism_pairs(ok)["pass"]
    bad = ok[:23] + [{"divergent": True}]
    r = m.evaluate_cross_slot_determinism_pairs(bad)
    assert not r["pass"] and r["summary"] == "1/24"
    assert not m.evaluate_cross_slot_determinism_pairs(ok[:23])["pass"]


def test_short_prompt_table():
    r = m.evaluate_cross_slot_determinism_pairs(
        [{"divergent": False, "T": t, "cost_ms": 1.0} for t in (16, 32, 64, 128)])
    assert [x["T"] for x in r["short_prompt_cost"]] == [16, 32, 64, 128]
    assert r["short_prompt_cost"][0]["mean_cost_ms"] == 1.0


def test_sweep_plan():
    plan = m.build_nps4_cold_expert_sweep_plan()
    assert len(plan["commands"]) == 8
    assert "LLAMA_MOE_CACHE_CPU_MAX_THREADS=4 " in plan["commands"][0]["cmd"]
    assert "numactl --membind=2,3" in plan["commands"][0]["cmd"]
    with pytest.raises(ValueError):
        m.build_nps4_cold_expert_sweep_plan(caps=(4, 64))
    with pytest.raises(ValueError):
        m.build_nps4_cold_expert_sweep_plan(caps=(48,))


def test_pareto_knee():
    rows = [{"cap": 4, "latency_ms": 100, "throughput_tps": 10},
            {"cap": 8, "latency_ms": 60, "throughput_tps": 30},
            {"cap": 16, "latency_ms": 50, "throughput_tps": 38},
            {"cap": 24, "latency_ms": 48, "throughput_tps": 39},
            {"cap": 48, "latency_ms": 40, "throughput_tps": 60}]
    r = m.summarize_latency_throughput_curve(rows)
    assert r["optimal_cap"] in (8, 16, 24) and r["optimal_cap"] != 48
    assert m.summarize_latency_throughput_curve([])["optimal_cap"] is None


def test_cli_dry_run(capsys):
    assert m.main(["--dry-run"]) == 0
    assert "s2_v152_moecache_affinity_20270102" in capsys.readouterr().out
