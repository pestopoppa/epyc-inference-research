import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.kernel_rnd.runbook import ddmin_bisect as dd  # noqa: E402
from scripts.kernel_rnd.runbook import gap_budget as gb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LIVE = Path("/mnt/raid0/llm/tmp/kernel-lever-ledger/stage4b")
RECEIPT = ROOT / "data/kernel-runbook-calibration-20261206/stage3_tier2_stage4b_live_receipt.json"
BW_FLOOR_US = 3139.0732288  # m_step Qwen4 Q8_0, ctx 1024, conservative ceiling
live_only = pytest.mark.skipif(not LIVE.is_dir(), reason="stage4b live evidence absent")


def _witness(**fired):
    return {"schema": "epyc.ggml.lever_witness.v1",
            "levers": [{"id": i, "key": k, "enabled": n > 0, "fired_count": n}
                       for i, (k, n) in enumerate(fired.items())]}


def test_witness_string_key_beats_integer_id(tmp_path):
    data = _witness(g1_piggyback_gemv=160, g6_rope_powf_hoist=0)
    path = tmp_path / "w.json"
    path.write_text(json.dumps(data))
    for source in (data, path):
        assert dd.check_witness(["g1_piggyback_gemv"], source) == ([], [])
        assert dd.check_witness(["g1_piggyback_gemv", "g6_rope_powf_hoist"], source)[0] == [
            "g6_rope_powf_hoist"]


@pytest.mark.parametrize("field", ["id", "name"])
def test_witness_legacy_fields(field):
    assert dd.check_witness(["G1"], {"levers": [{field: "G1", "fired_count": 1}]}) == ([], [])


def _capture(tmp_path, wall_us, boundary="argmax_f32_stage2"):
    rows, clock = [], 1000

    def add(name, us, gap_us=0):
        nonlocal clock
        start = clock + gap_us * 1000
        clock = start + us * 1000
        rows.append((name, start, clock))

    def step(mul_us, n_mul=8):
        for _ in range(n_mul):
            add("mul_mat", mul_us)
        add("cpy_scalar", 100, gap_us=5)
        add(boundary, 100)

    step(5000, 40)  # load + prefill
    for mul_us in (100, 110, 120):
        step(mul_us)
    step(900, 30)  # outlier kernel count
    add("mul_mat", 7)  # trailing partial step
    trace, bench = tmp_path / "t.csv", tmp_path / "b.json"
    with trace.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Kernel_Name", "Start_Timestamp", "End_Timestamp"])
        writer.writerows(reversed(rows))
    bench.write_text(json.dumps([{"n_prompt": 512, "n_gen": 0, "avg_ts": 1.0},
                                 {"n_prompt": 0, "n_gen": 64, "avg_ts": 1e6 / wall_us}]))
    return trace, bench


@pytest.mark.parametrize("boundary", ["argmax_f32_stage2", "argmax_other"])
def test_dual_capture_steady_medians(tmp_path, boundary):
    trace, bench = _capture(tmp_path, 1150, boundary)
    out = gb.load_rocprofv3_dual_capture(trace, bench, 400.0)
    meta = out["provenance"]
    assert (meta["segmented_steps"], meta["steady_steps"], meta["n_launches"]) == (5, 3, 10)
    assert meta["t_kernel_sum_us"] == 1080
    assert meta["t_copy_recomp_us"] == pytest.approx(100)
    assert meta["t_graph_off_span_us"] == 1085
    assert out["t_launch_us"] == 5
    assert out["t_host_bubble_us"] == pytest.approx(65)
    assert out["valid"] and out["reconciliation_err_pct"] == pytest.approx(0, abs=1e-9)


def test_dual_capture_clamps_negative_bubble_and_reports_error(tmp_path):
    out = gb.load_rocprofv3_dual_capture(*_capture(tmp_path, 1065), 400.0)
    assert out["t_host_bubble_us"] == 0
    assert out["reconciliation_err_pct"] == pytest.approx(20 / 1065 * 100)
    assert out["valid"]
    # Larger overshoot still trips the existing 3% gate.
    assert not gb.load_rocprofv3_dual_capture(*_capture(tmp_path, 900), 400.0)["valid"]


def test_dual_capture_cli(tmp_path, capsys):
    trace, bench = _capture(tmp_path, 1150)
    args = ["--lane", "gpu", "--rocprofv3-csv", str(trace), "--wall-bench-json", str(bench),
            "--bw-floor-us", "400"]
    assert gb.main(args) == 0
    assert json.loads(capsys.readouterr().out)["provenance"]["steady_steps"] == 3
    with pytest.raises(SystemExit):
        gb.main(args[:4] + ["--bw-floor-us", "400"])


@live_only
def test_live_dual_capture():
    trace = next((LIVE / "rocprof_qwen4").glob("*_kernel_trace.csv"))
    out = gb.load_rocprofv3_dual_capture(trace, LIVE / "gpu_dual_wall_graph_on.json", BW_FLOOR_US)
    assert out["valid"] and out["reconciliation_err_pct"] <= 15.0
    assert out["provenance"]["n_launches"] == 503
    assert out["provenance"]["steady_steps"] == 16


@live_only
@pytest.mark.parametrize("lane,active,disabled", [
    ("gpu", ["g1_piggyback_gemv", "g1_norm_rope_setrows", "g1_gdn_sublayer",
             "g3_moe_early_act_stage", "g5_graph_fast_reuse", "g6_rope_powf_hoist"],
     ["g5_graph_fast_reuse", "g6_rope_powf_hoist"]),
    ("cpu", ["c1_avx512_zmm_repack", "c2_barrier_elision", "c3_hc_gdn_fuse"],
     ["c2_barrier_elision", "c3_hc_gdn_fuse"]),
])
def test_live_witnesses(lane, active, disabled):
    assert dd.check_witness(active, LIVE / f"{lane}_witness_on.json") == ([], [])
    assert dd.check_witness(active, LIVE / f"{lane}_witness_off.json")[0] == sorted(disabled)


def test_receipt_self_hash_and_sources():
    receipt = json.loads(RECEIPT.read_text())
    assert gb.self_hash(receipt)["self_sha256"] == receipt["self_sha256"]
    if LIVE.is_dir():
        for name, digest in receipt["sha256"].items():
            assert hashlib.sha256((LIVE / name).read_bytes()).hexdigest() == digest
