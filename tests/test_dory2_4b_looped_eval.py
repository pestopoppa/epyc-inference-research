"""Offline checks for measurements, including honest reporting of failed gates."""

import json
import sys
from itertools import pairwise, product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "data" / "2026-12-25" / "dory2_4b_looped_eval"
sys.path.insert(0, str(ROOT))
import run_dory2_eval_mi210 as ev


@pytest.fixture(scope="module")
def data():
    return json.loads((ROOT / ev.RECEIPT).read_text())


def test_placement_and_artifacts(data):
    patch = (ROOT / "dory2_rocm_rect_gdn.patch").read_text()
    assert patch.count("diff --git") == 1 and "ggml-backend.cpp" in patch
    assert any(
        line.startswith("+") and 'strcmp(name, "ROCm")' in line for line in patch.splitlines()
    )
    assert data["license"] == "OpenMDW-1.1"
    assert data["commit"].startswith("957aeb2e5")
    assert (
        data["models"]["BF16"]["sha256"]
        == "9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17"
    )
    assert [data["models"][q]["bytes"] for q in ev.QUANTS] == [
        8243634912,
        4386262048,
        2693942304,
    ]
    for item in data["models"].values():
        assert len(bytes.fromhex(item["sha256"])) == 32
    assert data["tbo"]["before"]["rect_deferred"] == 9
    t = data["tbo"]["after"]
    assert t["passed"] == t["total"] == 109
    assert (t["rect_pass"], t["rect_deferred"], t["kda_unsupported"]) == (9, 0, 5)
    assert data["splits"]["before"] == {"1": [48], "4": [114]}
    assert len(data["splits"]["after"]) == 8
    assert all(set(v) == {2} for v in data["splits"]["after"].values())


def test_cpu_parity(data):
    assert [x["k"] for x in data["cpu_parity"]] == [1, 4]
    for row in data["cpu_parity"]:
        pairs = row["pairs"]
        assert len(pairs) == 13 and all(
            p["gpu"] == p["cpu"] and p["cpu"] for p in pairs[1:]
        )
        assert row["exact_sequences"] == sum(p["cpu"] == p["gpu"] for p in pairs)
        assert row["all_equal"] == (row["exact_sequences"] == len(pairs))
    assert data["verdict"]["cpu_exact"] == all(
        r["all_equal"] for r in data["cpu_parity"]
    )


def test_kestrel(data):
    runs = {(a["k"], a["mode"]): a for a in data["kestrel"]}
    assert set(runs) == set(product(range(1, 5), ev.MODES))
    prefix = [r["id"] for r in runs[1, "per_loop"]["rows"]]
    assert len(prefix) == 22
    for (k, m), r in runs.items():
        rows = r["rows"]
        assert r["vocab"] == 131072 and [x["id"] for x in rows] == prefix
        assert r["bit_exact"] == all(x["different"] == 0 for x in rows)
        assert all(
            0 <= x["different"] <= r["vocab"] and 0 <= x["mae"] <= x["max_abs"]
            for x in rows
        )
        assert r["top1_matches"] == sum(x["cached"] == x["full"] for x in rows)
        assert r["tie_safe"] == all(x["regret"] <= 1e-5 for x in rows)
        if m == "per_loop":
            assert r["tie_safe"] and r["top1_matches"] == len(prefix)
        elif k > 1:
            assert r["mae"] > runs[k, "per_loop"]["mae"]
    assert data["verdict"]["per_loop_bit_exact"] == all(
        runs[k, "per_loop"]["bit_exact"] for k in range(1, 5)
    )


@pytest.mark.parametrize("matches", range(4))
def test_self_spec_loop_controller(matches):
    c = ev.SelfSpecLoopController(42)
    marks = c.draft(3)
    assert marks["input"] == marks["scratch"] == 45
    assert all(marks[key] == 42 for key in ("recurrent", "output", "gdp", "conv"))
    with pytest.raises(ValueError):
        c.draft(1)
    with pytest.raises(ValueError):
        c.verify(4)
    result = c.verify(matches)
    assert result["verify_tokens"] == 4 and result["truncate_input"] == 42 + matches
    assert set(result["committed"].values()) == {43 + matches}
    c.draft(2)
    assert c.rollback() == result["committed"]
    with pytest.raises(ValueError):
        c.verify(0)


def test_adaptation():
    c = ev.SelfSpecLoopController()
    for rate, expected in [(0.55, 3), (0.54, 2), (0.85, 2), (0.86, 3)]:
        c.adapt(rate)
        assert c.length == expected
    with pytest.raises(ValueError):
        c.adapt(1.1)


def test_thermal_and_monotonicity(data):
    rows = {(r["q"], r["k"], r["mode"]): r for r in data["benchmarks"]}
    assert set(rows) == set(product(ev.QUANTS, range(1, 5), ev.MODES))
    for r in rows.values():
        assert sum(g["pass"] for g in r["gates"]) == 2
        assert all(
            g["pass"] == (g["hbm"] <= 62 and g["sclk"] == 1700) for g in r["gates"]
        )
        assert r["peak_vram_bytes"] == max(g["vram"] for g in r["thermal"] + r["gates"])
        assert [(x["n_prompt"], x["n_gen"]) for x in r["results"]] == [
            (512, 0),
            (0, 128),
        ]
        assert all(
            len(x["samples_ts"]) == 3 and min(x["samples_ts"]) > 0 for x in r["results"]
        )
    for q, m, metric in product(ev.QUANTS, ev.MODES, ["pp512", "tg128"]):
        v = [rows[q, k, m][metric] for k in range(1, 5)]
        assert all(a > b for a, b in pairwise(v))
    assert all(g[-1]["pass"] for g in data["probe_gates"].values())
    assert data["speed_frontier"] == [
        list(x)
        for x in ev.frontier(data["benchmarks"], ["pp512", "tg128", "negative_vram"])
    ]


def test_eval_and_cost(data):
    for name in ["eval", "direct_eval"]:
        assert len(data[name]) == 10
        for r in data[name]:
            assert len(r["items"]) == 12
            assert r["solved"] == sum(ev.grade(i, i["expected"]) for i in r["items"])
            assert r["accuracy"] == r["solved"] / 12
            assert r["wall_ms"] == pytest.approx(sum(i["ms"] for i in r["items"]))
            assert r["ms_per_solved"] == pytest.approx(r["wall_ms"] / r["solved"])
            assert r["tokens"] == sum(len(i["ids"]) - int(i["eog"]) for i in r["items"])
    for s in data["self_spec"]:
        assert len(s["hits"]) == 12 and len(s["verify4_ms_samples"]) == 8
        assert s["teacher_forced_top1"] == sum(map(sum, s["hits"])) / sum(
            map(len, s["hits"])
        )
        assert s["estimated_step_ms"] == pytest.approx(
            3 * s["k1_ms"] + 110 / 124 * s["verify4_ms"]
        )
        assert s["rollback_budget_ms"] == pytest.approx(
            s["mean_committed"] * s["k4_ms"] - s["estimated_step_ms"]
        )
    assert data["state"]["k4_bytes"] == 56 * (
        data["state"]["conv_bytes_per_layer"] + data["state"]["gdp_bytes_per_layer"]
    )


def test_full_sequence_and_replay(data):
    assert len(data["one_shot_prefill"]) == 8
    for run, reference in zip(data["one_shot_prefill"], data["kestrel"], strict=True):
        assert (run["k"], run["mode"]) == (reference["k"], reference["mode"])
        assert len(run["replay_exact"]) == len(reference["rows"])
        assert all(run["replay_exact"])
        for x, y in zip(run["rows"], reference["rows"], strict=True):
            assert (x["id"], x["cached"]) == (y["id"], y["cached"])
        assert run["tie_safe"] == all(x["regret"] <= 1e-5 for x in run["rows"])
        assert run["top1_matches"] == sum(x["cached"] == x["full"] for x in run["rows"])
        assert run["bit_exact"] == all(x["different"] == 0 for x in run["rows"])
    # The receipt must surface any mismatch in either prefill comparison.
    safe = all(
        r["tie_safe"]
        for r in data["one_shot_prefill"] + data["kestrel"]
        if r["mode"] == "per_loop"
    )
    assert data["verdict"]["per_loop_tie_safe"] == safe
    if not safe:
        assert "Hold" in data["verdict"]["decision"]


def test_quality_frontier(data):
    keys = {tuple(x) for x in data["quality_frontier"]}
    assert keys
    for r in data["eval"]:
        dominated = any(
            s["accuracy"] >= r["accuracy"]
            and s["wall_ms"] <= r["wall_ms"]
            and (s["accuracy"] > r["accuracy"] or s["wall_ms"] < r["wall_ms"])
            for s in data["eval"]
        )
        assert ((r["q"], r["k"], r["mode"]) in keys) == (not dominated)
