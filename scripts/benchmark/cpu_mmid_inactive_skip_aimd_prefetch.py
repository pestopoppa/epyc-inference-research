#!/usr/bin/env python3
"""Offline MMID, staging and AIMD oracles plus a CPU-only Cool-48T ABBA screen."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import struct
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from statistics import median

TASK = "CPU-MMID-INACTIVE-SKIP-AND-AIMD-PREFETCH-1"
STATUS = "OFFLINE_HARNESS_AND_ORACLES_READY_AWAITING_POST_AUTOPILOT_48T"
ROOT = Path(__file__).resolve().parents[2]
OFFLINE_OUT = ROOT / "data/c26-campaign-20261130" / f"{TASK}-OFFLINE.json"
EXPERIMENTAL = Path("/mnt/raid0/llm/tmp/llama_build_mmid_aimd/bin")
PRODUCTION = Path("/mnt/raid0/llm/kernels/production/cpu")
MODEL = Path("/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf")
REGION_LOCK = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock"
PROMPT = "Explain why mixture-of-experts models concentrate token mass on the top routed experts:"
CPU_LIST = "48-95"
PIN = ("numactl", "--cpunodebind=2,3", "--interleave=2,3", "taskset", "-c", CPU_LIST)
CPU_ENV = {
    "HIP_VISIBLE_DEVICES": "-1",
    "ROCR_VISIBLE_DEVICES": "",
    "CUDA_VISIBLE_DEVICES": "-1",
    "OMP_DYNAMIC": "FALSE",
    "OMP_NUM_THREADS": "48",
    "LC_ALL": "C",
    "NO_COLOR": "1",
}
ABBA = ("A", "B", "B", "A")
BLOCKS = 3
MAX_CHUNK_BYTES = 512 * 1024**2
MMID_SWITCH = "GGML_CPU_MMID_SKIP_INACTIVE"


def _quantity(value: int | float, *, allow_zero: bool = False) -> Fraction:
    # Preserve decimal boundary values in floor and percentage comparisons.
    if type(value) not in (int, float):
        raise ValueError("expected a finite numeric quantity")
    result = Fraction(str(value))
    if result < 0 or (result == 0 and not allow_zero):
        raise ValueError("expected a positive quantity (or zero where allowed)")
    return result


class AIMDController:
    def __init__(self) -> None:
        self._safety = Fraction("0.95")

    @property
    def safety(self) -> float:
        return float(self._safety)

    def budget(self, window_us: float, copy_us: float) -> int:
        return int(self._safety * _quantity(window_us, allow_zero=True) / _quantity(copy_us))

    def observe(self, overrun: bool) -> None:
        if overrun:
            self._safety = max(Fraction("0.2"), self._safety * Fraction("0.8"))
        else:
            self._safety = min(Fraction(1), self._safety + Fraction("0.01"))


@dataclass(frozen=True)
class TraceStep:
    window_us: float  # estimated window after demand copies
    copy_us: float  # estimated per-expert transfer time
    candidates: int
    actual_window_us: float
    actual_copy_us: float


def simulate_trace(trace: list[TraceStep]) -> list[dict]:
    """Replay FIFO prefetch work in each demand-adjusted window."""
    controller = AIMDController()
    replay = []
    for step in trace:
        if type(step.candidates) is not int or step.candidates < 0:
            raise ValueError("expected a nonnegative candidate count")
        before = controller.safety
        budget = controller.budget(step.window_us, step.copy_us)
        issued = min(budget, step.candidates)
        actual_window = _quantity(step.actual_window_us, allow_zero=True)
        spent = issued * _quantity(step.actual_copy_us)
        overrun = spent > actual_window
        controller.observe(overrun)
        replay.append({
            "budget": budget, "issued": issued, "copy_us": float(spent),
            "overrun": overrun, "safety_before": before, "safety_after": controller.safety,
        })
    return replay


@dataclass(frozen=True)
class StagingChunk:
    offset: int
    size: int
    node: int
    owner: str


def _validate_arena(total: int, node: int, owner: str) -> None:
    if type(total) is not int or total < 0:
        raise ValueError("expected a nonnegative arena size")
    if type(node) is not int or node not in range(4):
        raise ValueError("expected an NPS4 node in 0..3")
    if not isinstance(owner, str) or not owner.strip():
        raise ValueError("expected one named arena owner")


def plan_staging_chunks(total: int, node: int, owner: str) -> list[StagingChunk]:
    """Describe hipHostMalloc requests local to the device's supplied NUMA node."""
    _validate_arena(total, node, owner)
    return [
        StagingChunk(offset, min(MAX_CHUNK_BYTES, total - offset), node, owner)
        for offset in range(0, total, MAX_CHUNK_BYTES)
    ]


def verify_single_owner(chunks: list[StagingChunk], total: int, node: int, owner: str) -> None:
    """Require one owner and a disjoint, complete byte range in its target node."""
    _validate_arena(total, node, owner)
    end = 0
    for chunk in sorted(chunks, key=lambda chunk: chunk.offset):
        if type(chunk.node) is not int or chunk.node != node or chunk.owner != owner:
            raise ValueError("staging chunk violates node locality or single ownership")
        if type(chunk.size) is not int or not 0 < chunk.size <= MAX_CHUNK_BYTES:
            raise ValueError("staging chunk exceeds allocation bounds")
        if type(chunk.offset) is not int or chunk.offset != end:
            raise ValueError("staging chunks overlap or leave a gap")
        end += chunk.size
    if end != total:
        raise ValueError("staging chunks do not cover the arena")


def h2d_bandwidth_gate(interleaved_gbps: float, node_local_gbps: float) -> dict:
    baseline, candidate = _quantity(interleaved_gbps), _quantity(node_local_gbps)
    gain = (candidate - baseline) / baseline
    return {"passed": gain >= Fraction("0.10"), "bandwidth_gain_pct": float(100 * gain)}


def conversion_mask(ids: list[int], ne11: int, *, skip_inactive: bool) -> tuple[bool, ...]:
    """Model the #35105 per-route conversion guard for one token's rows."""
    if type(ne11) is not int or not 0 < ne11 <= len(ids) or len(ids) % ne11:
        raise ValueError("activation rows must evenly cover the route IDs")
    if any(type(expert) is not int or expert < -1 for expert in ids):
        raise ValueError("route IDs must be -1 or nonnegative")
    if skip_inactive and ne11 == len(ids):
        return tuple(expert != -1 for expert in ids)
    return (True,) * ne11


def _same_bytes(reference: bytes, candidate: bytes) -> bool:
    return type(reference) is bytes and type(candidate) is bytes and bool(reference) and reference == candidate


def mmid_op_time_gate(
    ids: list[int], ne11: int, baseline_us: float, candidate_us: float,
    baseline_logits: bytes, candidate_logits: bytes,
) -> dict:
    mask = conversion_mask(ids, ne11, skip_inactive=True)
    masked = not all(mask)
    baseline, candidate = _quantity(baseline_us), _quantity(candidate_us)
    saving = (baseline - candidate) / baseline
    parity = _same_bytes(baseline_logits, candidate_logits)
    return {
        "passed": masked and parity and saving >= Fraction("0.02"),
        "eligible_masked_regime": masked,
        "skipped_conversion_rows": mask.count(False),
        "logits_bitwise_equal": parity,
        "op_time_saving_pct": float(100 * saving),
    }


@dataclass(frozen=True)
class TPOTSample:
    arm: str
    tpot_ms: float
    greedy_output: bytes


def tpot_gate(
    blocks: list[list[TPOTSample]], *, cache_bytes: int, expert_bytes: int,
) -> dict:
    """Compare mean A/B within each ABBA block, then median paired reduction.

    All 12 outputs must match byte for byte for the same greedy workload.
    Cache and expert sizes are effective values for the same arms and workload.
    """
    if (type(cache_bytes) is not int or type(expert_bytes) is not int
            or not 0 < cache_bytes < expert_bytes):
        raise ValueError("a positive device cache smaller than the expert footprint is required")
    if len(blocks) != BLOCKS or any(tuple(s.arm for s in block) != ABBA for block in blocks):
        raise ValueError("exactly three complete A/B/B/A blocks are required")
    reference = blocks[0][0].greedy_output
    parity = all(_same_bytes(reference, s.greedy_output) for block in blocks for s in block)
    paired = []
    for block in blocks:
        a1, b1, b2, a2 = (_quantity(sample.tpot_ms) for sample in block)
        paired.append(1 - (b1 + b2) / (a1 + a2))
    reduction = median(paired)
    return {
        "passed": parity and reduction >= Fraction("0.03"),
        "greedy_bitwise_equal": parity,
        "paired_reductions_pct": [float(100 * value) for value in paired],
        "median_paired_reduction_pct": float(100 * reduction),
    }


@dataclass(frozen=True)
class Run:
    block: int
    slot: int
    arm: str
    bench_binary: str
    argv: tuple[str, ...]
    env: dict[str, str]


def build_48t_plan(
    model: Path = MODEL, experimental: Path = EXPERIMENTAL, production: Path = PRODUCTION,
    *, experimental_baseline: bool = False,
) -> list[Run]:
    baseline = experimental if experimental_baseline else production
    runs = []
    for block in range(1, BLOCKS + 1):
        for slot, arm in enumerate(ABBA, 1):
            directory = (baseline if arm == "A" else experimental).absolute()
            argv = (
                *PIN, str(directory / "llama-cli"), "-m", str(model.resolve()),
                "-t", "48", "-tb", "48", "--device", "none", "-ngl", "0",
                "-c", "1024", "-p", PROMPT, "-n", "64", "--ignore-eos",
                "--temp", "0", "--top-k", "1", "-s", "42",
                "--no-conversation", "--simple-io", "--no-display-prompt", "--no-warmup",
            )
            env = {
                **CPU_ENV, MMID_SWITCH: str(int(arm == "B")),
                "LD_LIBRARY_PATH": str(directory),
            }
            runs.append(Run(block, slot, arm, str(directory / "llama-bench"), argv, env))
    return runs


def _thermal_readings() -> dict[str, float]:
    readings = {}
    for sensor in Path("/sys/class/hwmon").glob("hwmon*"):
        if (sensor / "name").read_text().strip() == "k10temp":
            for reading in sensor.glob("temp*_input"):
                readings[str(reading)] = int(reading.read_text()) / 1000
    if not readings or max(readings.values()) > 75:
        raise RuntimeError(f"Cool-48T requires k10temp readings at or below 75 C: {readings}")
    return readings


def run_48t(plan: list[Run], model: Path, out: Path) -> int:
    """Hold the CPU region across the screen and retain each command's raw logs."""
    if not model.is_file():
        raise ValueError(f"model file missing: {model}")
    binaries = {Path(path) for run in plan for path in (run.argv[len(PIN)], run.bench_binary)}
    for binary in sorted(binaries):
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError(f"binary missing or nonexecutable: {binary}")
    candidate_cli = Path(next(run.argv[len(PIN)] for run in plan if run.arm == "B"))
    candidate_backend = sorted({p.resolve() for p in candidate_cli.parent.glob("libggml-cpu*.so*")})
    if not any(MMID_SWITCH.encode() + b"\0" in path.read_bytes()
               for path in (candidate_cli, *candidate_backend) if path.is_file()):
        raise ValueError(f"experimental CPU binary or backend must advertise {MMID_SWITCH}")
    before = _thermal_readings()
    # Preflight k10temp inside the region claim before every child. Each child
    # runs under both NUMA and exact logical-CPU affinity, even with no tty.
    thermal = shlex.join((
        sys.executable, "-B", "-c",
        "import runpy; "
        f"print(runpy.run_path({str(Path(__file__).resolve())!r})['_thermal_readings']())",
    ))
    with tempfile.TemporaryDirectory(prefix="mmid-48t-") as logs:
        files = []
        commands = ["ulimit -c 0"]
        for run in plan:
            stem = Path(logs) / f"{run.block}-{run.slot}-{run.arm}"
            stdout, stderr = stem.with_suffix(".out"), stem.with_suffix(".err")
            files.append((stdout, stderr))
            command = shlex.join(("env", *[f"{k}={v}" for k, v in run.env.items()], *run.argv))
            commands.append(f"{thermal} >&2")
            commands.append(f"{command} > {shlex.quote(str(stdout))} 2> {shlex.quote(str(stderr))}")
        commands.append(f"{thermal} >&2")
        result = subprocess.run(
            [REGION_LOCK, "run", "--cpu-list", CPU_LIST, "--role", "bench-mmid",
             "--tag", TASK, "--", "bash", "-ec", "\n".join(commands)],
            stdin=subprocess.DEVNULL, check=False,
        )
        samples = []
        outputs = []
        for run, (stdout, stderr) in zip(plan, files):
            if stdout.exists():
                payload = stdout.read_bytes()
                outputs.append(payload)
                samples.append({
                    **asdict(run), "stdout_hex": payload.hex(),
                    "stdout_sha256": hashlib.sha256(payload).hexdigest(),
                    "stderr": stderr.read_text(errors="replace") if stderr.exists() else "",
                })
    passed = (result.returncode == 0 and len(outputs) == len(plan)
              and all(_same_bytes(outputs[0], output) for output in outputs))
    report = {
        "task_id": TASK, "status": "CPU_48T_SCREEN_PASS" if passed else "CPU_48T_SCREEN_FAIL",
        "region_child_rc": result.returncode, "k10temp_pre_c": before,
        "greedy_stdout_bitwise_equal": passed, "samples": samples,
        "native_gates": "AWAITING_MASKED_LOGITS_OP_TIMES_AND_DEVICE_WITNESSES",
    }
    out.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if passed else 1


def offline_receipt(plan: list[Run]) -> dict:
    steps = [TraceStep(100, 10, 10, 75, 10), TraceStep(100, 10, 10, 100, 10)]
    trace = simulate_trace(steps)
    chunks = plan_staging_chunks(MAX_CHUNK_BYTES + 4096, 2, "device-0-copy-stream")
    verify_single_owner(chunks, MAX_CHUNK_BYTES + 4096, 2, "device-0-copy-stream")
    logits = struct.pack("<3f", 1.5, 0.0, -2.0)
    samples = [TPOTSample(arm, 10 if arm == "A" else 9.7, b"greedy") for arm in ABBA]
    h2d = h2d_bandwidth_gate(20, 22)
    mmid = mmid_op_time_gate([4, -1, 7], 3, 100, 98, logits, logits)
    tpot = tpot_gate([samples] * BLOCKS, cache_bytes=1, expert_bytes=4)
    if not (h2d["passed"] and mmid["passed"] and tpot["passed"]
            and trace[0]["overrun"] and trace[1]["safety_after"] == 0.77):
        raise RuntimeError("offline positive controls failed")
    negative = {
        "subthreshold_h2d_rejected": not h2d_bandwidth_gate(20, 21)["passed"],
        "logit_sign_bit_drift_rejected": not mmid_op_time_gate(
            [4, -1, 7], 3, 100, 98, logits, struct.pack("<3f", 1.5, -0.0, -2.0),
        )["passed"],
        "greedy_drift_rejected": not tpot_gate(
            [samples, samples, [*samples[:-1], replace(samples[-1], greedy_output=b"drift")]],
            cache_bytes=1, expert_bytes=4,
        )["passed"],
    }
    if not all(negative.values()):
        raise RuntimeError("offline negative controls failed")
    return {
        "task_id": TASK, "status": STATUS, "evidence": "synthetic_only",
        "native_gates": {"mmid": "pending", "h2d": "pending", "tpot": "pending"},
        "aimd_trace": trace, "staging_chunks": [asdict(chunk) for chunk in chunks],
        "synthetic_gates": {"h2d": h2d, "mmid": mmid, "tpot": tpot},
        "negative_controls": negative,
        "cool_48t": {
            "cpu_list": CPU_LIST, "nodes": [2, 3], "threads": 48, "runs_96t": 0,
            "sequence": [run.arm for run in plan], "block_count": BLOCKS,
            "arms": {run.arm: asdict(run) for run in plan[:2]},
            "experimental_binaries_present": all(
                Path(path).is_file() for path in (plan[1].argv[len(PIN)], plan[1].bench_binary)
            ),
            "execution": "llama-cli CPU parity screen; llama-bench paths recorded for provenance",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("offline", "bench-48t"))
    parser.add_argument("--dry-run", action="store_true", help="print plan without launching anything")
    parser.add_argument("--experimental-bin", type=Path, default=EXPERIMENTAL)
    parser.add_argument("--production-bin", type=Path, default=PRODUCTION)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--experimental-baseline", action="store_true",
                        help="use experimental with skip=0 as the A arm")
    parser.add_argument("--out", type=Path, help="receipt path; required for a live screen")
    args = parser.parse_args(argv)
    plan = build_48t_plan(
        args.model, args.experimental_bin, args.production_bin,
        experimental_baseline=args.experimental_baseline,
    )
    if args.dry_run:
        print(json.dumps({"task_id": TASK, "dry_run": True, "runs": list(map(asdict, plan))}, indent=2))
        return 0
    if args.mode == "offline":
        receipt = offline_receipt(plan)
        (args.out or OFFLINE_OUT).write_text(json.dumps(receipt, indent=2) + "\n")
        print(receipt["status"])
        return 0
    if args.out is None:
        parser.error("--mode bench-48t requires --out for the live receipt")
    try:
        return run_48t(plan, args.model, args.out)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
