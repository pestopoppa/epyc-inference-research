"""Offline-only checks for the grouped attention and utility experiment."""

from copy import deepcopy
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/benchmark/v142_blood_shared_kv_2d_utility_hip.py"
SPEC = importlib.util.spec_from_file_location("blood_hip_prep", SCRIPT)
assert SPEC and SPEC.loader
prep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prep)
HIP_ROOT = prep.SCRATCH / "s1_v142_blood_cow"


@pytest.mark.parametrize("agents", range(1, 9))
@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("storage", [np.float16, np.float32])
@pytest.mark.parametrize("prefix_rows,tail_lengths", [
    (0, (0,)),
    (0, (1, 5, 0, 3)),
    (1, (0,)),
    (7, (0, 3, 11)),
    (32, (8, 1, 0, 13, 5)),
    (257, (41, 7, 0, 27, 128, 3)),
])
def test_fp32_online_attention(agents, dim, storage, prefix_rows, tail_lengths):
    rng = np.random.default_rng(dim * 100 + agents + prefix_rows)
    q = rng.standard_normal((agents, dim), dtype=np.float32)

    def kv(rows):
        return tuple(rng.standard_normal((rows, dim), dtype=np.float32).astype(storage) for _ in range(2))

    prefix = kv(prefix_rows)
    tails = [kv(tail_lengths[i % len(tail_lengths)]) for i in range(agents)]
    expected = prep.full_attention(q, prefix, tails)
    for tile in (1, 2, 13):
        actual = prep.online_attention(q, prefix, tails, tile_rows=tile)
        assert actual.dtype == np.float32
        assert np.max(np.abs(actual - expected)) < 1e-5


@pytest.mark.parametrize("private_wins", [False, True])
def test_softmax_max_changes_across_spans(private_wins):
    q = np.ones((1, 128), dtype=np.float32)
    k = np.full((1, 128), 100.0, dtype=np.float32)
    v = np.ones_like(k)
    prefix = (-k, -v) if private_wins else (k, v)
    tail = (k, v) if private_wins else (-k, -v)
    np.testing.assert_array_equal(prep.online_attention(q, prefix, [tail]), v)
    np.testing.assert_array_equal(prep.full_attention(q, prefix, [tail]), v)


def test_attention_rejects_bad_geometry():
    q = np.ones((2, 128), dtype=np.float32)
    empty = (np.empty((0, 128), dtype=np.float32),) * 2
    with pytest.raises(ValueError, match="one suffix"):
        prep.online_attention(q, empty, [empty])
    with pytest.raises(ValueError, match="matching key/value"):
        prep.full_attention(q, (empty[0], q), [empty, empty])
    with pytest.raises(ValueError, match="tile size"):
        prep.online_attention(q, empty, [empty, empty], tile_rows=0)


def test_mi210_bandwidth_ceiling():
    model = prep.bandwidth_ceiling(1024, [256] * 8, 128, 2)
    assert model["baseline_bytes"] == 10_240 * 512
    assert model["grouped_bytes"] == 3072 * 512
    assert model["grouped_min_s"] == 3072 * 512 / 1.6e12
    assert model["ideal_bandwidth_speedup"] == pytest.approx(10 / 3)
    assert prep.bandwidth_ceiling(0, [17] * 8, 256, 4)["ideal_bandwidth_speedup"] == 1
    assert prep.bandwidth_ceiling(16, [0] * 9, 256, 4)["ideal_bandwidth_speedup"] == 4.5
    assert prep.bandwidth_ceiling(16, [0] * 8, 256, 4, 10**8)["ideal_bandwidth_speedup"] < 1.15
    with pytest.raises(ValueError):
        prep.bandwidth_ceiling(16, [-1] * 8, 256, 4)


def test_measured_eight_agent_speedup_and_exact_greedy_parity():
    baseline = [[i, i + 1] for i in range(8)]
    grouped = deepcopy(baseline)
    assert prep.eight_agent_gate(1.15, 1.0, baseline, grouped)["pass"]
    assert not prep.eight_agent_gate(1.149, 1.0, baseline, grouped)["pass"]
    grouped[5][1] += 1
    assert not prep.eight_agent_gate(2.0, 1.0, baseline, grouped)["pass"]
    assert not prep.eight_agent_gate(2.0, 1.0, baseline[:7], baseline[:7])["pass"]
    assert not prep.eight_agent_gate(2.0, 1.0, [[]] * 8, [[]] * 8)["pass"]
    with pytest.raises(ValueError):
        prep.eight_agent_gate(float("inf"), 1.0, baseline, baseline)


def write_csv(path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


@pytest.fixture
def trace(tmp_path):
    kernels = tmp_path / "42_kernel_trace.csv"
    api = tmp_path / "42_hip_api_trace.csv"
    write_csv(kernels, ("Agent_Id", "Kernel_Name", "Correlation_Id", "Start_Timestamp", "End_Timestamp"), [
        ("Agent 4", "attention", 20, 980, 1020),
        ("Agent 4", "utility_relu", 21, 1100, 1200),
        ("Agent 4", "attention", 22, 1110, 1210),
        ("Agent 4", "utility_scale", 23, 1990, 2010),
        ("Agent 5", "other_device", 44, 1000, 1999),
    ])
    write_csv(api, ("Process_Id", "Function", "Correlation_Id", "Start_Timestamp", "End_Timestamp"), [
        (42, "hipLaunchKernel", 21, 1010, 1040),
        (42, "hipLaunchKernel", 23, 1030, 1050),
        (44, "hipLaunchKernel", 21, 1000, 1090),
    ])
    return kernels, api


def test_timeline_correlates_and_unions_exposed_overhead(trace):
    stats = prep.analyze_timeline(*trace, (1000, 2000), 42, "Agent 4", r"^utility_")
    assert stats == {
        "decode_ns": 1000,
        "exposed_launch_ns": 30,
        "gpu_kernel_active_ns": 140,
        "utility_dispatches": 2,
        "launch_overhead": 0.03,
    }


@pytest.mark.parametrize("bad_launch", ["missing", "hipGraphLaunch", "duplicate"])
def test_timeline_rejects_incomplete_or_ambiguous_evidence(trace, bad_launch):
    kernels, api = trace
    with api.open(newline="") as stream:
        header, first, second, unrelated = list(csv.reader(stream))
    rows = {
        "missing": (first, unrelated),
        "hipGraphLaunch": (first, [second[0], "hipGraphLaunch", *second[2:]]),
        "duplicate": (first, second, second),
    }
    write_csv(api, header, rows[bad_launch])
    with pytest.raises(ValueError, match="correlation|direct"):
        prep.analyze_timeline(kernels, api, (1000, 2000), 42, "Agent 4", "utility_")


def test_utility_exact_threshold_and_bitwise_gate():
    reference = np.array([0.0, 1.0], dtype=np.float32).tobytes()
    signed_zero = np.array([-0.0, 1.0], dtype=np.float32).tobytes()
    assert prep.utility_gate({"exposed_launch_ns": 29, "decode_ns": 1000}) == "STOP_LOW_LAUNCH_OVERHEAD"
    boundary = {"exposed_launch_ns": 30, "decode_ns": 1000}
    assert prep.utility_gate(boundary) == "HOLD_PARITY_OR_SERIAL_FALLBACK"
    assert prep.utility_gate(boundary, reference, reference) == "HOLD_PARITY_OR_SERIAL_FALLBACK"
    assert prep.utility_gate(
        boundary, reference, signed_zero, stateful_serial_verified=True,
    ) == "HOLD_PARITY_OR_SERIAL_FALLBACK"
    assert prep.utility_gate(boundary, reference, reference, stateful_serial_verified=True) == "GO"


def test_timeline_cli_early_stop_skips_parity_files(trace, tmp_path, monkeypatch, capsys):
    kernels, api = trace
    missing = tmp_path / "deferred.raw"
    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT), "timeline", str(kernels), str(api), "--window", "1000", "2100",
        "--pid", "42", "--agent", "Agent 4", "--utility-pattern", "^utility_",
        "--serial-output", str(missing), "--coalesced-output", str(missing),
    ])
    assert prep.main() == 0
    assert json.loads(capsys.readouterr().out)["gate"] == "STOP_LOW_LAUNCH_OVERHEAD"


@pytest.mark.parametrize("marker", [
    "orp-ahsela"[::-1], "msa.mll"[::-1], "msa_mll"[::-1], "1r1alb"[::-1], "__" + "asm" + "__",
])
def test_d1_detects_forbidden_identifiers_and_assembly(tmp_path, marker):
    suspect = tmp_path / "suspect.txt"
    suspect.write_text(f"no issue\nimport {marker} ( ... )\n")
    assert prep.provenance_violations([suspect]) == [f"{suspect}:2"]


def test_real_d1_file_scan():
    paths = prep.touched_paths(HIP_ROOT, ROOT)
    assert len(set(paths)) == 7
    assert prep.provenance_violations(paths) == []


def test_real_gfx90a_isa_report():
    directory = prep.ISA_DIR
    report = json.loads((directory / "isa_report.json").read_text())
    assert report == prep.isa_report(directory)
    assert report["pass"] and prep.isa_gate(report)
    assert report["compute_units"] == 104
    assert len(report["kernels"]) == 6
    assert {k["theoretical_waves_per_cu"] for k in report["kernels"]} == {16, 32}
    for unit in prep.TRANSLATION_UNITS:
        metadata = subprocess.check_output([
            "/opt/rocm/lib/llvm/bin/llvm-readobj", "--file-headers", "--notes", f"{unit}.hsaco",
        ], text=True, cwd=directory)
        assert metadata == (directory / f"{unit}.metadata.txt").read_text()
        assert "EF_AMDGPU_MACH_AMDGCN_GFX90A" in metadata
    for metrics in report["kernels"]:
        assert metrics["scratch_bytes_per_lane"] == metrics["spill_bytes_per_lane"] == 0
        assert metrics["agpr"] == 0
        assert metrics["theoretical_waves_on_104_cus"] == 104 * metrics["theoretical_waves_per_cu"]


@pytest.mark.parametrize("field,value", [
    ("vgpr", 129), ("vgpr_spills", 1), ("sgpr_spills", 1), ("scratch_bytes_per_lane", 4),
    ("lds_bytes", 4097), ("theoretical_waves_per_cu", 12),
])
def test_isa_gate_rejects_bad_resources(field, value):
    report = prep.isa_report(prep.ISA_DIR)
    report["kernels"][0][field] = value
    assert not prep.isa_gate(report)


def test_isa_parser_rejects_disagreement_and_wrong_arch():
    unit = prep.TRANSLATION_UNITS[0]
    remarks = (prep.ISA_DIR / f"{unit}.log").read_text()
    metadata = (prep.ISA_DIR / f"{unit}.metadata.txt").read_text()
    with pytest.raises(ValueError, match="disagree"):
        prep.parse_isa_resources(unit, remarks.replace("VGPRs Spill: 0", "VGPRs Spill: 1", 1), metadata)
    with pytest.raises(ValueError, match="gfx90a"):
        prep.parse_isa_resources(unit, remarks, metadata.replace("gfx90a", "gfx908"))
