#!/usr/bin/env python3
"""Run the CPU leg of TERNARY-T3P5-ZEN5-GFX90A-SCREEN-1."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

from run_ternary_t3p5_screen import COOL_CPUS, Refusal, parse_cpus, run_reasoning_guard, validate

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "llama-ternary/build-cpu"
BIN = BUILD / "bin"
STEM = "Qwen3.8-Flash-Next-UD-IQ4_XS"
MODEL = Path("/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS") / (
    STEM + "-00001-of-00003.gguf"
)
SCREEN = "TERNARY-T3P5-ZEN5-GFX90A-SCREEN-1"
RECEIPT = Path("/mnt/raid0/llm/tmp/s2_v141_live_screens") / (SCREEN + "-CPU-48T.json")
CPU_SPEC = "48-95"
BIND = ["numactl", "--cpunodebind=2,3", "--interleave=2,3", "taskset", "-c", CPU_SPEC]
TEMPERATURE_LIMIT = 75.0
TESTS = ("test-fork-vec-dot", "test-fork-repack", "test-fork-p5-4-t3-7")
WEIGHT_BYTES_PER_ROW = {"p5_4": 20 * 42, "t3_7": 20 * 30, "iq4_xs": 10 * 136}
ROUTED_PARAMS = (
    "type_a={quant},type_b=f32,n_mats=128,n_used=8,b=0,m=640,n={tokens},k=2560,"
    "m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0"
)
TIER_PARAMS = "type_lo=t3_7,type_hi=p5_4,n_exp=512,n_used=16,m=640,n=1,k=2560,glu=1"
DENSE_FILTER = r"^type_a=(p5_4|t3_7|iq4_xs),type_b=f32,"
PERF_FILTER = (
    "^(" + ROUTED_PARAMS.format(quant="(p5_4|t3_7|iq4_xs)", tokens="(1|16)")
    + "|" + TIER_PARAMS + ")$"
)
GPU_LIB = re.compile(r"hip|rocm|cuda|amdgpu|hsa|libamd_comgr|ggml-(?:vulkan|metal|sycl|opencl)",
                     re.IGNORECASE)
SCOPE = [
    "TernaryNet/T-Qwen3.8-Flash-Next-GGUF (37.81 GB) is not locally staged. "
    "Live T3_7/P5_4 model tok/s and real long-reasoning evaluation are blocked.",
    "The gfx90a MMQ audit is in GFX90A_TILE_MAP.md. The GPU leg belongs to S1.",
]


def run(args, **overrides):
    env = dict(os.environ, HIP_VISIBLE_DEVICES="-1", LC_ALL="C", **overrides)
    return subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True)


def checked(args, **env):
    result = run(args, **env)
    if result.returncode:
        raise Refusal(f"{Path(args[0]).name} exited with status {result.returncode}")
    return result


def topology():
    for node, expected in ((2, set(range(48, 72))), (3, set(range(72, 96)))):
        cpus = parse_cpus(Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip())
        if cpus & COOL_CPUS != expected:
            raise Refusal("CPUs 48–95 do not map to the expected NUMA nodes")


def temperature():
    values = []
    for name in Path("/sys/class/hwmon").glob("hwmon*/name"):
        if name.read_text().strip() == "k10temp":
            values.extend(int(p.read_text()) / 1000 for p in name.parent.glob("temp*_input"))
    if not values:
        raise Refusal("no k10temp readings available")
    return max(values)


def guard_canaries():
    rows = [
        {"prompt_id": pid, "max_tokens": cap, "reasoning_tokens": depth,
         "text": "x", "correct": True, "stop_reason": "stop"}
        for pid, cap, depth in (("s", 8192, 1000), ("m", 32768, 5000),
                                 ("e", 65536, 10000), ("d", 262144, 30000))
    ]
    with tempfile.TemporaryDirectory() as work:
        ref, clean, collapse = (Path(work) / f"{name}.jsonl" for name in ("ref", "clean", "collapse"))
        for path, records in ((ref, rows), (clean, rows),
                              (collapse, [dict(row, correct=False) for row in rows])):
            path.write_text("".join(json.dumps(row) + "\n" for row in records))
        good = run_reasoning_guard(clean, ref)
        bad = run_reasoning_guard(collapse, ref)
    return {
        "source": "EIR origin/main scripts/benchmark/quant_loopchk.py",
        "clean": good["verdict"],
        "canary": bad["verdict"],
        "collapse_detected": bad["reason"] == "stratified_reasoning_collapse",
        "pass": good["verdict"] == "ACCEPT" and bad["verdict"] == "REJECT"
        and bad["reason"] == "stratified_reasoning_collapse",
    }


def linkage():
    checks = {}
    for name in (*TESTS, "test-backend-ops", "llama-bench"):
        out = checked(["ldd", BIN / name]).stdout
        checks[name] = {"gpu_library_hits": len(GPU_LIB.findall(out)),
                        "unresolved": out.count("=> not found")}
    return checks


def correctness():
    checks = {}
    for name in TESTS:
        result = run([BIN / name])
        summary = re.search(r"^(OK|FAIL): (\d+) / (\d+) cases pass$", result.stdout, re.M)
        if name == "test-fork-p5-4-t3-7":
            summary = re.search(r"^(OK|FAIL): (\d+) checks, (\d+) failed$", result.stdout, re.M)
        passed = total = 0
        if summary:
            first, second = map(int, summary.groups()[1:])
            if name == "test-fork-p5-4-t3-7":
                total, passed = first, first - second
            else:
                passed, total = first, second
        checks[name] = {"passed": passed, "total": total, "exit_code": result.returncode,
                        "pass": bool(summary and summary[1] == "OK" and total > 0
                                     and passed == total and result.returncode == 0)}
    return checks


def positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("nonpositive or nonfinite benchmark metric")
    return value


def routed_perf():
    result = checked(
        [BIN / "test-backend-ops", "perf", "-b", "CPU", "-o", "MUL_MAT_ID,QWEN4_TIER_GLU",
         "-p", PERF_FILTER, "--output", "sql"],
        TEST_ARG_HARDWARE_CONCURRENCY="96", TEST_ARG_T3P5_COOL48="1",
    )
    # SQL output exposes time, FLOP/s and bandwidth together. Parse the fields as data.
    rows = {}
    for columns, values in re.findall(
        r"^INSERT INTO test_backend_ops \(([^\n]+)\) VALUES \(([^\n]+)\);$", result.stdout, re.M
    ):
        fields = re.fullmatch(r"'[^']*'(?:, '[^']*')*", values)
        if fields is None:
            raise ValueError("invalid test-backend-ops SQL row")
        row = dict(zip(columns.split(", "), re.findall(r"'([^']*)'", values), strict=True))
        key = (row["op_name"], row["op_params"])
        if row["backend_name"] != "CPU" or row["test_mode"] != "perf" or key in rows:
            raise ValueError("unexpected backend perf row")
        rows[key] = row

    comparisons = []
    for tokens in (1, 16):
        metrics = {}
        for quant, bytes_per_row in WEIGHT_BYTES_PER_ROW.items():
            row = rows["MUL_MAT_ID", ROUTED_PARAMS.format(quant=quant, tokens=tokens)]
            if row["supported"] != "1" or row["passed"] != "1":
                raise Refusal("matched MUL_MAT_ID perf case failed or was unsupported")
            us = positive(row["time_us"])
            metrics[quant] = {
                "us": us,
                "gflops": positive(row["flops"]) / 1e9,
                "gb_s": bytes_per_row * 640 * tokens * 8 / (us * 1000),
                "weight_path": "CPU native" if quant == "iq4_xs" else "CPU_REPACK AVX-512 VNNI",
            }
        comparisons.append({
            "m": 640, "k": 2560, "tokens": tokens, "experts": 128, "top_k": 8, "metrics": metrics,
            "p5_4_over_iq4_xs_speedup": metrics["iq4_xs"]["us"] / metrics["p5_4"]["us"],
            "t3_7_over_iq4_xs_speedup": metrics["iq4_xs"]["us"] / metrics["t3_7"]["us"],
        })
    row = rows["QWEN4_TIER_GLU", TIER_PARAMS]
    tier = {"params": TIER_PARAMS, "supported": row["supported"] == "1"}
    if tier["supported"]:
        if row["passed"] != "1":
            raise Refusal("QWEN4_TIER_GLU perf failed")
        us = positive(row["time_us"])
        tier.update(us=us, gflops=4 * 640 * 2560 * 16 / (us * 1000),
                    gb_s=positive(row["bandwidth_gb_s"]) * 2**30 / 1e9,
                    gflops_basis="gate and up matmul only",
                    gb_s_basis="test-backend-ops nominal graph bytes")
    return {"routed_gb_s_basis": "effective selected weight bytes, including repeat expert reads",
            "mul_mat_id": comparisons, "qwen4_tier_glu": tier}


def bench(lazy, load_mode):
    result = checked([
        BIN / "llama-bench", "-m", MODEL, "--offline", "--device", "none",
        "-t", "48", "-ngl", "0", "-p", "128", "-n", "32", "-r", "3", "-o", "json",
        "--lazy-mode", lazy, "--load-mode", load_mode, "--verbose", "--progress",
    ])
    if re.search(r"failed to mlock|mlock not supported", result.stderr, re.I):
        raise Refusal("llama-bench reported an mlock failure")
    lazy_count = len(re.findall(r"tensor per_layer_token_embd\.weight .*lazy read enabled", result.stderr))
    if bool(lazy_count) != (lazy == "on") or "warmup generation run" not in result.stderr:
        raise Refusal("llama-bench did not confirm the requested lazy mode and generation warmup")
    tests = {}
    for row in json.loads(result.stdout):
        if (row["n_threads"], row["n_gpu_layers"], row["lazy_mode"], row["load_mode"]) != (
            48, 0, lazy, load_mode
        ):
            raise ValueError("llama-bench returned unexpected settings")
        shape = (row["n_prompt"], row["n_gen"])
        samples = row["samples_ns"]
        if shape not in {(128, 0), (0, 32)} or shape in tests or len(samples) != 3:
            raise ValueError("llama-bench returned unexpected tests or samples")
        tests[shape] = statistics.mean(sum(shape) * 1e9 / positive(ns) for ns in samples)
    return {"prompt_tok_s": tests[128, 0], "decode_tok_s": tests[0, 32],
            "lazy_tensors_logged": lazy_count, "load_mode": load_mode}


def rounded(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return value


def live(receipt):
    stage = "preflight"
    try:
        topology()
        if os.sched_getaffinity(0) != COOL_CPUS:
            raise Refusal("live runner requires exactly CPUs 48–95")
        receipt["k10temp_before_c"] = temperature()
        if receipt["k10temp_before_c"] > TEMPERATURE_LIMIT:
            raise Refusal("k10temp exceeds 75 C")
        for i in (1, 2, 3):
            shard = MODEL.with_name(f"{STEM}-{i:05d}-of-00003.gguf")
            with shard.open("rb") as file:
                if file.read(4) != b"GGUF":
                    raise Refusal("an expected model shard is invalid")

        stage = "reasoning_guard"
        receipt[stage] = guard_canaries()
        if not receipt[stage]["pass"]:
            raise Refusal("reasoning guard canaries failed")

        stage = "cpu_backend_build"
        checked(["cmake", "--build", BUILD, "--target", "test-backend-ops", "--parallel", "2"])
        stage = "linkage"
        receipt[stage] = linkage()
        if any(result["gpu_library_hits"] or result["unresolved"] for result in receipt[stage].values()):
            raise Refusal("GPU or unresolved runtime dependencies detected")
        stage = "correctness"
        receipt[stage] = correctness()
        if not all(result["pass"] for result in receipt[stage].values()):
            raise Refusal("CPU correctness check failed")
        stage = "expert_perf"
        receipt[stage] = routed_perf()

        stage = "lazy_mode"
        lazy = {}
        receipt[stage] = lazy
        lazy["ram_pinned"] = bench("off", "mmap+mlock")
        lazy["warm"] = bench("on", "mmap")
        pinned = lazy["ram_pinned"]["decode_tok_s"]
        lazy["ud_iq4_xs_cool48_decode_tok_s"] = pinned
        lazy["warm_decode_delta_pct"] = 100 * (lazy["warm"]["decode_tok_s"] - pinned) / pinned
        prompt = lazy["ram_pinned"]["prompt_tok_s"]
        lazy["warm_prompt_delta_pct"] = 100 * (lazy["warm"]["prompt_tok_s"] - prompt) / prompt
        lazy["within_2_pct"] = abs(lazy["warm_decode_delta_pct"]) <= 2
        if not lazy["within_2_pct"]:
            raise Refusal("warm decode delta exceeded 2%")
    except (Refusal, ValueError, OSError, KeyError, KeyboardInterrupt) as error:
        # Keep host paths, raw logs, and untrusted model metadata out of the receipt.
        receipt["failed_stage"] = stage
        receipt["failure"] = str(error) if isinstance(error, Refusal) else type(error).__name__
    finally:
        try:
            receipt["k10temp_after_c"] = temperature()
            receipt["thermal_pass"] = (
                receipt.get("k10temp_before_c", math.inf) <= TEMPERATURE_LIMIT
                and receipt["k10temp_after_c"] <= TEMPERATURE_LIMIT
            )
        except (OSError, ValueError, Refusal):
            receipt["thermal_pass"] = False
        receipt["status"] = "PASS" if receipt["thermal_pass"] and "failure" not in receipt else "FAIL"
        RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=RECEIPT.parent, delete=False) as file:
            tmp = Path(file.name)
        try:
            tmp.write_text(json.dumps(rounded(receipt), indent=2, allow_nan=False) + "\n")
            tmp.replace(RECEIPT)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"{receipt['status']} {RECEIPT}")
    return 0 if receipt["status"] == "PASS" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="48T")
    parser.add_argument("--threads", type=int, default=48)
    parser.add_argument("--cpus", default=CPU_SPEC)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        cpus = parse_cpus(args.cpus)
        validate(args.mode, args.threads, cpus)
        if args.mode.upper() not in {"48T", "COOL-48T"} or args.threads != 48 or cpus != COOL_CPUS:
            raise Refusal("exactly Cool-48T and CPUs 48–95 are required")
    except (Refusal, ValueError) as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2

    os.environ["HIP_VISIBLE_DEVICES"] = "-1"
    receipt = {"screen": SCREEN, "mode": "Cool-48T", "threads": 48, "cpus": CPU_SPEC,
               "numa_nodes": [2, 3], "hip_visible_devices": "-1", "pii_hits": 0, "scope": SCOPE}
    if args.dry_run:
        print(json.dumps({**receipt, "dry_run": True, "binding": BIND,
                          "perf_params_filter": PERF_FILTER, "mul_mat_type_filter": DENSE_FILTER,
                          "reasoning_guard": guard_canaries()}))
        return 0

    # Always enter through numactl, even when the caller already has the desired CPU affinity.
    command = [*BIND, sys.executable, "-c",
               "import sys; from run_ternary_t3p5_live_48t import live; "
               "sys.exit(live(" + repr(receipt) + "))"]
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
