"""Offline and dry-run acceptance for the MMID/AIMD research harness."""

import json
import shlex
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import cpu_mmid_inactive_skip_aimd_prefetch as harness


def test_aimd_initial_budget_floors_and_additive_increase_caps():
    controller = harness.AIMDController()
    assert controller.safety == 0.95
    assert controller.budget(100, 10) == 9
    assert controller.budget(20, 19) == 1
    assert controller.budget(0, 10) == 0
    for safety in (0.96, 0.97, 0.98, 0.99, 1.0, 1.0):
        controller.observe(False)
        assert controller.safety == safety
    assert controller.budget(100, 10) == 10


def test_aimd_overrun_floor_and_recovery():
    controller = harness.AIMDController()
    controller.observe(True)
    assert controller.safety == 0.76
    controller.observe(True)
    assert controller.safety == 0.608
    for _ in range(30):
        controller.observe(True)
    assert controller.safety == 0.2
    assert controller.budget(100, 10) == 2
    for _ in range(80):
        controller.observe(False)
    assert controller.safety == 1.0


@pytest.mark.parametrize("window,cost", [(-1, 1), (1, 0), (1, -1), (float("inf"), 1), (1, float("nan"))])
def test_aimd_invalid_estimates(window, cost):
    with pytest.raises(ValueError):
        harness.AIMDController().budget(window, cost)


def test_trace_determinism_candidate_limit_and_exact_deadline():
    steps = [
        harness.TraceStep(100, 10, 20, 89, 10),
        harness.TraceStep(100, 10, 3, 30, 10),
        harness.TraceStep(100, 10, 0, 0, 10),
    ]
    replay = harness.simulate_trace(steps)
    assert replay == harness.simulate_trace(steps)
    assert [row["budget"] for row in replay] == [9, 7, 7]
    assert [row["issued"] for row in replay] == [9, 3, 0]
    assert [row["overrun"] for row in replay] == [True, False, False]
    assert [row["safety_after"] for row in replay] == [0.76, 0.77, 0.78]


@pytest.mark.parametrize("total,sizes", [
    (0, []), (1, [1]), (512 * 1024**2, [512 * 1024**2]),
    (2 * 512 * 1024**2 + 17, [512 * 1024**2, 512 * 1024**2, 17]),
])
def test_staging_bounds(total, sizes):
    chunks = harness.plan_staging_chunks(total, 3, "copy-0")
    assert [chunk.size for chunk in chunks] == sizes
    assert [chunk.offset for chunk in chunks] == [sum(sizes[:i]) for i in range(len(sizes))]
    assert all(chunk.node == 3 and chunk.owner == "copy-0" for chunk in chunks)
    harness.verify_single_owner(chunks, total, 3, "copy-0")


@pytest.mark.parametrize("field,value,message", [
    ("owner", "copy-1", "ownership"), ("node", 2, "locality"),
    ("offset", 1, "gap"), ("size", 0, "bounds"),
    ("size", 512 * 1024**2 + 1, "bounds"),
])
def test_staging_rejects_bad_chunks(field, value, message):
    chunks = harness.plan_staging_chunks(4, 3, "copy-0")
    corrupt = [replace(chunks[0], **{field: value})]
    with pytest.raises(ValueError, match=message):
        harness.verify_single_owner(corrupt, 4, 3, "copy-0")


def test_staging_rejects_duplicate_same_owner_and_missing_tail():
    chunks = harness.plan_staging_chunks(8, 2, "copy-0")
    with pytest.raises(ValueError, match="overlap"):
        harness.verify_single_owner(chunks * 2, 8, 2, "copy-0")
    with pytest.raises(ValueError, match="cover"):
        harness.verify_single_owner(chunks, 9, 2, "copy-0")


@pytest.mark.parametrize("node", [-1, 4, True])
def test_staging_rejects_invalid_nps4_node(node):
    with pytest.raises(ValueError, match="NPS4"):
        harness.plan_staging_chunks(8, node, "copy-0")


def test_mmid_conversion_ownership_guard():
    ids = [-1, 5, -1, 2]
    assert harness.conversion_mask(ids, 4, skip_inactive=False) == (True,) * 4
    assert harness.conversion_mask(ids, 4, skip_inactive=True) == (False, True, False, True)
    assert harness.conversion_mask(ids, 2, skip_inactive=True) == (True, True)
    assert harness.conversion_mask([-1, -1], 2, skip_inactive=True) == (False, False)
    with pytest.raises(ValueError, match="route IDs"):
        harness.conversion_mask([-2, 0], 2, skip_inactive=True)


@pytest.mark.parametrize("time,passed", [(98, True), (97, True), (98.001, False), (102, False)])
def test_mmid_masked_savings_threshold(time, passed):
    logits = struct.pack("<2f", 0.0, -3.0)
    result = harness.mmid_op_time_gate([-1, 4], 2, 100, time, logits, logits)
    assert result["passed"] is passed
    assert result["logits_bitwise_equal"]
    assert result["skipped_conversion_rows"] == 1


@pytest.mark.parametrize("ids,rows", [([0, 4], 2), ([-1, 4], 1)])
def test_mmid_rejects_ineligible_regimes(ids, rows):
    result = harness.mmid_op_time_gate(ids, rows, 100, 70, b"logits", b"logits")
    assert not result["passed"]
    assert not result["eligible_masked_regime"]


@pytest.mark.parametrize("candidate", [struct.pack("<f", -0.0), b"", b"\0"])
def test_mmid_rejects_any_raw_logit_drift(candidate):
    result = harness.mmid_op_time_gate([-1, 4], 2, 100, 30, struct.pack("<f", 0.0), candidate)
    assert not result["passed"]
    assert not result["logits_bitwise_equal"]


@pytest.mark.parametrize("local,passed", [(22, True), (22.1, True), (21.999, False), (18, False)])
def test_h2d_relative_bandwidth_threshold(local, passed):
    result = harness.h2d_bandwidth_gate(20, local)
    assert result["passed"] is passed
    assert result["bandwidth_gain_pct"] == pytest.approx((local / 20 - 1) * 100)


@pytest.mark.parametrize("baseline,local", [(0, 2), (1, float("inf")), (1, -1)])
def test_h2d_rejects_invalid_measurements(baseline, local):
    with pytest.raises(ValueError):
        harness.h2d_bandwidth_gate(baseline, local)


def abba(a1, b1, b2, a2):
    return [harness.TPOTSample(arm, time, b"\x00\x01") for arm, time in
            zip(harness.ABBA, (a1, b1, b2, a2))]


def test_tpot_uses_paired_block_reductions_and_exact_threshold():
    blocks = [abba(9, 9.6, 9.8, 11), abba(20, 19, 19, 20), abba(100, 101, 101, 100)]
    result = harness.tpot_gate(blocks, cache_bytes=1, expert_bytes=4)
    assert result["passed"]
    assert result["paired_reductions_pct"] == [3, 5, -1]
    assert result["median_paired_reduction_pct"] == 3
    blocks[0][1] = replace(blocks[0][1], tpot_ms=9.601)
    assert not harness.tpot_gate(blocks, cache_bytes=1, expert_bytes=4)["passed"]


@pytest.mark.parametrize("output", [b"\x00\x02", b"", b"\x00\x01\n"])
def test_tpot_rejects_drift_anywhere(output):
    blocks = [abba(10, 9, 9, 10) for _ in range(3)]
    blocks[2][3] = replace(blocks[2][3], greedy_output=output)
    result = harness.tpot_gate(blocks, cache_bytes=1, expert_bytes=4)
    assert not result["passed"]
    assert not result["greedy_bitwise_equal"]


def test_tpot_requires_three_ordered_blocks_and_constrained_cache():
    block = abba(10, 9, 9, 10)
    for blocks in [[block] * 2, [block] * 4, [block, block, block[:-1]],
                   [block, block, [block[1], block[0], *block[2:]]]]:
        with pytest.raises(ValueError, match="three complete"):
            harness.tpot_gate(blocks, cache_bytes=1, expert_bytes=4)
    for cache, footprint in [(0, 4), (4, 4), (5, 4), (True, 4)]:
        with pytest.raises(ValueError, match="device cache"):
            harness.tpot_gate([block] * 3, cache_bytes=cache, expert_bytes=footprint)


def test_tpot_rejects_nonpositive_latency():
    with pytest.raises(ValueError):
        harness.tpot_gate([abba(10, 0, 9, 10)] * 3, cache_bytes=1, expert_bytes=4)


def test_cool_48t_abba_command_generation():
    runs = harness.build_48t_plan()
    assert [(run.block, run.slot, run.arm) for run in runs] == [
        (block, slot, arm) for block in (1, 2, 3)
        for slot, arm in enumerate(("A", "B", "B", "A"), 1)
    ]
    for run in runs:
        directory = harness.PRODUCTION if run.arm == "A" else harness.EXPERIMENTAL
        assert run.argv[:6] == (
            "numactl", "--cpunodebind=2,3", "--interleave=2,3", "taskset", "-c", "48-95",
        )
        assert run.argv[6] == str(directory / "llama-cli")
        assert run.bench_binary == str(directory / "llama-bench")
        assert run.argv[run.argv.index("-t") + 1] == "48"
        assert run.argv[run.argv.index("-tb") + 1] == "48"
        assert "96" not in run.argv and "0-95" not in run.argv
        assert run.argv[run.argv.index("--device") + 1] == "none"
        assert run.argv[run.argv.index("-ngl") + 1] == "0"
        assert run.env["HIP_VISIBLE_DEVICES"] == "-1"
        assert run.env["GGML_CPU_MMID_SKIP_INACTIVE"] == ("0" if run.arm == "A" else "1")


def test_experimental_only_toggle_controls_binary(tmp_path):
    runs = harness.build_48t_plan(experimental=tmp_path, experimental_baseline=True)
    assert {run.argv[6] for run in runs} == {str(tmp_path / "llama-cli")}
    assert [run.env["GGML_CPU_MMID_SKIP_INACTIVE"] for run in runs] == list("0110") * 3


@pytest.mark.parametrize("mode", ["offline", "bench-48t"])
def test_dry_run_never_launches_or_writes(mode, monkeypatch, capsys, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run attempted live execution")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(harness, "run_48t", forbidden)
    out = tmp_path / "result.json"
    assert harness.main(["--mode", mode, "--dry-run", "--out", str(out)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["dry_run"] and len(result["runs"]) == 12
    assert not out.exists()


def test_offline_receipt_is_compact_deterministic_and_synthetic(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("offline attempted live execution")

    monkeypatch.setattr(subprocess, "run", forbidden)
    out = tmp_path / "offline.json"
    assert harness.main(["--mode", "offline", "--out", str(out)]) == 0
    first = out.read_bytes()
    assert harness.main(["--mode", "offline", "--out", str(out)]) == 0
    assert first == out.read_bytes()
    result = json.loads(first)
    assert result["status"] == harness.STATUS
    assert result["evidence"] == "synthetic_only"
    assert all(result["negative_controls"].values())
    assert all(gate["passed"] for gate in result["synthetic_gates"].values())
    assert set(result["native_gates"].values()) == {"pending"}
    assert result["cool_48t"]["runs_96t"] == 0
    assert len(first) < 100_000


def test_live_screen_uses_one_region_claim_and_preserves_receipt(tmp_path, monkeypatch):
    model = tmp_path / "model.gguf"
    model.touch()
    production = tmp_path / "prod"
    experimental = tmp_path / "exp"
    for directory in (production, experimental):
        directory.mkdir()
        for name in ("llama-cli", "llama-bench"):
            binary = directory / name
            binary.write_bytes(b"ELF stub")
            binary.chmod(0o755)
    backend = experimental / "libggml-cpu.so"
    backend.write_bytes(harness.MMID_SWITCH.encode() + b"\0")
    monkeypatch.setattr(harness, "_thermal_readings", lambda: {"Tctl": 52.0})
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        assert argv[:3] == [harness.REGION_LOCK, "run", "--cpu-list"]
        assert argv[3] == "48-95"
        assert kwargs["stdin"] == subprocess.DEVNULL
        commands = [shlex.split(line) for line in argv[-1].splitlines() if line.startswith("env ")]
        assert len(commands) == 12
        for line in commands:
            Path(line[-3]).write_bytes(b"greedy output\n")
            Path(line[-1]).write_text("mock timing")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    plan = harness.build_48t_plan(model, experimental, production)
    out = tmp_path / "screen.json"
    assert harness.run_48t(plan, model, out) == 0
    assert len(calls) == 1
    receipt = json.loads(out.read_text())
    assert receipt["status"] == "CPU_48T_SCREEN_PASS"
    assert len(receipt["samples"]) == 12
    assert receipt["greedy_stdout_bitwise_equal"]
    assert {row["stderr"] for row in receipt["samples"]} == {"mock timing"}
    backend.unlink()
    with pytest.raises(ValueError, match=harness.MMID_SWITCH):
        harness.run_48t(plan, model, out)
    assert len(calls) == 1
