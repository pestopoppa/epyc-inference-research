#!/usr/bin/env python3
"""Offline ISA audit and post-AutoPilot MI210 benchmark gate.

--plan emits the versioned adapter request. A live adapter reads it on stdin
and returns one JSON object on stdout. See gate_live for the response
contract. Timings are synchronized device latencies in microseconds. The
adapter applies cpb_environment per run in a fresh process, captures kernel
symbols, compares identical inputs, and emits hex-encoded tensor bytes. Dense
MMVQ sweeps use the current eight-row kernel limit. The runner holds the MI210
region lock across the A/A and ABBA sequence and all other probes.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import statistics
import subprocess
from pathlib import Path

ID = "V142-SLEEK-GDN-TILE-AND-TUNDRA-KV-AB-1"
ISA = Path("/mnt/raid0/llm/tmp/s1_v142_sleek_isa/isa_report.json")
REGION_LOCK = Path("/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock")
DTYPES = {"FP16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34), "Q4_0": (32, 18)}
RESOURCE_FIELDS = {
    "VGPRs": "vgpr",
    "AGPRs": "agpr",
    "SGPRs": "sgpr",
    "LDS Size [bytes/block]": "lds_bytes",
    "ScratchSize [bytes/lane]": "scratch_bytes_per_lane",
    "VGPRs Spill": "vgpr_spills",
    "SGPRs Spill": "sgpr_spills",
    "Occupancy [waves/SIMD]": "waves_per_simd",
    "Dynamic Stack": "dynamic_stack",
}
ROWS_SYMBOL = re.compile(
    r"_Z13gdn_rows_cudaILi(64|128)ELb([01])E(f|14__hip_bfloat16)Lb([01])E(?:Li(16|32)E)?Ev\S+"
)
REMARK = re.compile(r"remark:\s+(.+): (\S+) \[-Rpass-analysis=kernel-resource-usage\]$")


def read_int(value: int, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"expected integer >= {minimum}, got {value!r}")
    return value


def positive_number(value: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"expected positive finite number, got {value!r}")
    return value


def isa_gate(row: dict) -> bool:
    for key in RESOURCE_FIELDS.values():
        if key != "dynamic_stack":
            read_int(row[key], 1 if key in ("vgpr", "sgpr", "waves_per_simd") else 0)
    if type(row["dynamic_stack"]) is not bool:
        raise ValueError("invalid dynamic stack field")
    return (
        row["vgpr"] <= 64
        and not row["dynamic_stack"]
        and not any(row[key] for key in ("scratch_bytes_per_lane", "vgpr_spills", "sgpr_spills"))
    )


def parse_rows_isa(log: str, *, legacy: bool = False) -> list[dict]:
    """Parse clang's per-function resource remarks for the single-target gfx90a build."""
    rows: dict[str, dict] = {}
    row = None
    for line in log.splitlines():
        match = REMARK.search(line)
        if not match:
            continue
        name, value = match.groups()
        if name == "Function Name":
            row = None
            if not value.startswith("_Z13gdn_rows_cuda"):
                continue
            symbol = ROWS_SYMBOL.fullmatch(value)
            if symbol is None or value in rows:
                raise ValueError(f"unrecognized or duplicate rows kernel {value}")
            sv, keep, dtype, tree, cpb = symbol.groups()
            if (cpb is None) != legacy:
                raise ValueError(f"unexpected tiling signature in {value}")
            row = rows[value] = {
                "symbol": value,
                "s_v": int(sv),
                "state_dtype": "F32" if dtype == "f" else "BF16",
                "mode": "tree" if tree == "1" else "snapshots" if keep == "1" else "linear",
                "cpb": int(cpb or 32),
            }
        elif row is not None and name in RESOURCE_FIELDS:
            key = RESOURCE_FIELDS[name]
            if key in row:
                raise ValueError(f"duplicate resource field {key}")
            row[key] = {"True": True, "False": False}[value] if key == "dynamic_stack" else int(value)

    expected = set(itertools.product((32,) if legacy else (16, 32), (64, 128),
                                     ("F32", "BF16"), ("tree", "snapshots", "linear")))
    actual = {(r["cpb"], r["s_v"], r["state_dtype"], r["mode"]) for r in rows.values()}
    if expected != actual or len(rows) != len(expected):
        raise ValueError("incomplete or duplicate rows specialization coverage")
    for row in rows.values():
        missing = set(RESOURCE_FIELDS.values()) - row.keys()
        if missing:
            raise ValueError(f"missing compiler metrics: {', '.join(sorted(missing))}")
        row["passes"] = isa_gate(row)
        row["threads_per_workgroup"] = row["cpb"] * 16
        row["waves_per_cu"] = 4 * row["waves_per_simd"]  # Four SIMD units per CDNA2 CU.
        row["waves_device_capacity"] = 104 * row["waves_per_cu"]
    return sorted(rows.values(), key=lambda r: (r["cpb"], r["s_v"], r["state_dtype"], r["mode"]))


def row_bytes(dtype: str, columns: int) -> int:
    if not isinstance(dtype, str) or dtype not in DTYPES:
        raise ValueError(f"unsupported dtype {dtype!r}")
    block, size = DTYPES[dtype]
    columns = read_int(columns)
    if columns % block:
        raise ValueError(f"{dtype} rows require a multiple of {block} elements")
    return columns // block * size


def kv_bytes(k_dtype: str, v_dtype: str, *, layers: int, kv_heads: int, k_dim: int,
             v_dim: int, context_per_slot: int, slots: int, token_alignment: int = 1) -> int:
    """Packed K+V bytes with per-slot token padding, excluding non-KV and allocator overhead."""
    alignment = read_int(token_alignment)
    tokens = ((read_int(context_per_slot) + alignment - 1) // alignment) * alignment
    return (read_int(layers) * read_int(kv_heads) * read_int(slots) * tokens
            * (row_bytes(k_dtype, k_dim) + row_bytes(v_dtype, v_dim)))


def hex_payload(value: str) -> bytes:
    if not isinstance(value, str) or not value:
        raise ValueError("expected nonempty hex payload")
    payload = bytes.fromhex(value)
    if len(payload) * 2 != len(value):
        raise ValueError("hex payload contains whitespace")
    return payload


def verify_snapshot(expected: dict, snapshot: dict) -> bytes:
    """Validate metadata and packed payload before exposing any bytes to a reload caller."""
    if set(expected) != {"tag", "dtype", "shape"} or set(snapshot) != {*expected, "payload_hex"}:
        raise ValueError("invalid snapshot fields")
    if not isinstance(expected["tag"], str) or not expected["tag"]:
        raise ValueError("snapshot tag is required")
    for header in (expected, snapshot):
        shape = header["shape"]
        if not isinstance(shape, list) or not shape:
            raise ValueError("snapshot shape is required")
        size = math.prod(read_int(dim) for dim in shape[:-1]) * row_bytes(header["dtype"], shape[-1])
    if any(snapshot[key] != value for key, value in expected.items()):
        raise ValueError("snapshot tag, dtype or shape mismatch")
    payload = hex_payload(snapshot["payload_hex"])
    if len(payload) != size:
        raise ValueError("invalid snapshot payload length")
    return payload


def bit_exact(reference: dict, candidate: dict) -> bool:
    """Compare every named tensor's raw bytes, preserving sign bits and NaN payloads."""
    return bool(reference) and reference.keys() == candidate.keys() and all(
        hex_payload(reference[name]) == hex_payload(candidate[name]) for name in reference
    )


def baseline_stable(samples: list[float], max_spread: float = 0.02) -> bool:
    if len(samples) < 3:
        return False
    values = [positive_number(sample) for sample in samples]
    return (max(values) - min(values)) / statistics.median(values) <= max_spread


def dispatch_sweep(rows: list[dict], widths: list[int]) -> dict:
    """Compare matched GEMMs and choose the first contiguous, invariant MMQ suffix."""
    if [read_int(row["m"]) for row in rows] != widths or widths != sorted(set(widths)) or not widths:
        raise ValueError("sweep width coverage mismatch")
    results = []
    for row in rows:
        eligible = {}
        for route in ("mmvq", "mmq"):
            arm = row[route]
            if arm["observed_dispatch"] != route or len(arm["latency_us"]) < 3:
                raise ValueError(f"missing route witness or repeats for {route}")
            elapsed = statistics.median(positive_number(x) for x in arm["latency_us"])
            if set(arm["output"]) != {"output"} or set(row["serial_reference"]) != {"output"}:
                raise ValueError("missing quantized GEMM output")
            eligible[route] = (elapsed, bit_exact(row["serial_reference"], arm["output"]))
        mq, mv = eligible["mmq"], eligible["mmvq"]
        results.append({"m": row["m"], "mmq_median_us": mq[0], "mmvq_median_us": mv[0],
                        "mmq_invariant": mq[1], "mmvq_invariant": mv[1],
                        "mmq_wins": mq[1] and mq[0] < mv[0]})
    last_loss = max((i for i, row in enumerate(results) if not row["mmq_wins"]), default=-1)
    threshold = widths[last_loss + 1] if last_loss + 1 < len(widths) else None
    return {"mmq_min_m": threshold, "rows": results,
            "policy_invariant": all(row["mmvq_invariant"] if threshold is None or row["m"] < threshold
                                    else row["mmq_invariant"] for row in results)}


def projection_layout(backend: str, hidden: int, intermediate: int, dtypes: dict) -> dict:
    """Independent packed gate/up/down layouts within one expert."""
    if backend not in ("hip", "cpu") or set(dtypes) != {"gate", "up", "down"}:
        raise ValueError("invalid projection backend or roles")
    offset, projections = 0, {}
    hidden, intermediate = read_int(hidden), read_int(intermediate)
    for role, rows, columns in (("gate", intermediate, hidden), ("up", intermediate, hidden),
                                ("down", hidden, intermediate)):
        dtype = dtypes[role]
        stride = row_bytes(dtype, columns)
        projections[role] = {"dtype": dtype, "shape": [rows, columns],
                             "row_bytes": stride, "offset_bytes": offset}
        offset += rows * stride
    return {"backend": backend, "contract": "symmetric" if dtypes["gate"] == dtypes["up"] else "asymmetric",
            "projections": projections, "expert_bytes": offset}


def benchmark_plan() -> dict:
    # Separate storage quantization comparisons from same-format reload parity.
    kv = []
    for dtype, context, slots in itertools.product(DTYPES, (32768, 131072), (1, 4)):
        geometry = {"layers": 12, "kv_heads": 4, "k_dim": 128, "v_dim": 128,
                    "context_per_slot": context, "slots": slots, "token_alignment": 256}
        kv.append({"dtype": dtype, "geometry": geometry, "estimated_kv_bytes": kv_bytes(dtype, dtype, **geometry)})
    return {
        "schema": ID + "/v1", "device": {"arch": "gfx90a", "compute_units": 104},
        "gdn": {
            "workload": {"s_v": 64, "state_dtype": "F32", "mode": "linear", "heads": 48,
                         "sequences": 1, "tokens": 1},
            "environment": {"GGML_HIP_GDN_ROWS": "1", "GGML_HIP_GDN_FUSED": "0",
                            "GGML_HIP_GDN_ROWS_MIN": "1", "GGML_HIP_GDN_ROWS_MAX": "16"},
            "cpb_environment": {"32": None, "16": "16"},  # null means remove GGML_HIP_GDN_ROWS_CPB
            "order_cpb": [32] * 4 + [32, 16, 16, 32] * 3,
        },
        "dispatch": {"widths": list(range(1, 9)), "quant": "Q4_0", "op": "MUL_MAT", "n": 2048, "k": 4096},
        "kv": kv,
        "snapshots": [{"tag": f"kv-v1/{role}", "dtype": dtype, "shape": [2, 128]}
                      for dtype, role in itertools.product(DTYPES, ("key", "value"))],
        "projections": [
            projection_layout(backend, 2560, 512, dtypes)
            for backend, dtypes in itertools.product(
                ("hip", "cpu"), ({"gate": "Q8_0", "up": "Q4_0", "down": "Q8_0"},
                                 {"gate": "Q8_0", "up": "Q8_0", "down": "Q8_0"}))
        ],
        "policy": {"aa_max_relative_spread": 0.02, "gdn_min_speedup": 0.02, "parity_max_bits": 0},
    }


def audit_rows(report: dict) -> list[dict]:
    if report["compile_exit_code"] != 0:
        raise ValueError("ISA build did not complete successfully")
    if report["arch"] != "gfx90a" or report["compute_units"] != 104:
        raise ValueError("ISA target mismatch")
    rows = parse_rows_isa(report["rows_compiler_remarks"])
    if rows != report["rows"]:
        raise ValueError("ISA metrics disagree with compiler remarks")
    return rows


def gate_live(plan: dict, evidence: dict, rows: list[dict]) -> dict:
    if evidence["schema"] != plan["schema"] or evidence["device"] != plan["device"]:
        raise ValueError("live evidence target or schema mismatch")
    # Echo the actual profiled GDN workload and retain route symbols on every run.
    gdn = evidence["gdn"]
    workload = plan["gdn"]["workload"]
    runs = gdn["runs"]
    if gdn["workload"] != workload or [read_int(run["cpb"]) for run in runs] != plan["gdn"]["order_cpb"]:
        raise ValueError("GDN workload or sequence mismatch")
    variants = {row["cpb"]: row for row in rows if all(
        row[key] == workload[key] for key in ("s_v", "state_dtype", "mode")
    )}
    isa_ok = set(variants) == {16, 32} and all(isa_gate(v) for v in variants.values())
    route_ok = all(run["observed_symbol"] == variants[run["cpb"]]["symbol"] for run in runs)
    times = [positive_number(run["latency_us"]) for run in runs]
    reference = runs[0]["tensors"]
    column_bytes = (4 if workload["state_dtype"] == "F32" else 2) * workload["s_v"]
    head_count = workload["heads"] * workload["sequences"]
    tensor_sizes = {"output": column_bytes * head_count * workload["tokens"],
                    "state": column_bytes * head_count * workload["s_v"]}
    parity = reference.keys() == tensor_sizes.keys() and all(
        len(hex_payload(reference[name])) == size for name, size in tensor_sizes.items()
    ) and all(
        bit_exact(reference, run["tensors"]) for run in runs
    )
    abba_baseline = [t for run, t in zip(runs[4:], times[4:], strict=True) if run["cpb"] == 32]
    abba_candidate = [t for run, t in zip(runs[4:], times[4:], strict=True) if run["cpb"] == 16]
    paired_speedups = [
        statistics.median(times[i:i + 4:3]) / statistics.median(times[i + 1:i + 3]) - 1
        for i in range(4, len(times), 4)
    ]
    aa_ok = baseline_stable(times[:4] + abba_baseline, plan["policy"]["aa_max_relative_spread"])
    baseline_median = statistics.median(abba_baseline)
    candidate_median = statistics.median(abba_candidate)
    speedup = statistics.median(paired_speedups)
    if not all(map(math.isfinite, paired_speedups)):
        raise ValueError("nonfinite paired speedup")

    if evidence["dispatch"]["workload"] != plan["dispatch"]:
        raise ValueError("dispatch workload mismatch")
    dispatch = dispatch_sweep(evidence["dispatch"]["rows"], plan["dispatch"]["widths"])
    telemetry = []
    for case, sample in zip(plan["kv"], evidence["kv"], strict=True):
        if sample["case"] != case or sample["observed_k_dtype"] != case["dtype"] or (
            sample["observed_v_dtype"] != case["dtype"]
        ):
            raise ValueError("KV telemetry case or dtype mismatch")
        if (sample["filled_context_per_slot"], sample["active_slots"]) != (
            case["geometry"]["context_per_slot"], case["geometry"]["slots"]
        ):
            raise ValueError("KV telemetry context or concurrency mismatch")
        before = read_int(sample["device_vram_before_bytes"], 0)
        filled = read_int(sample["device_vram_filled_bytes"])
        peak = read_int(sample["device_vram_peak_bytes"])
        allocated = read_int(sample["engine_kv_allocated_bytes"])
        if not before < filled <= peak or allocated < case["estimated_kv_bytes"]:
            raise ValueError("inconsistent KV memory counters")
        telemetry.append({**sample, "device_vram_delta_bytes": filled - before})

    for expected, result in zip(plan["snapshots"], evidence["snapshots"], strict=True):
        if verify_snapshot(expected, result["saved"]) != verify_snapshot(expected, result["reloaded"]):
            raise ValueError("snapshot reload changed packed bits")
    for expected, result in zip(plan["projections"], evidence["projections"], strict=True):
        dispatch_witness = result["observed_dispatch"]
        if (result["observed_layout"] != expected or set(dispatch_witness) != {"gate", "up", "down"}
                or not all(isinstance(route, str) and route.strip() for route in dispatch_witness.values())):
            raise ValueError("projection dispatch or layout mismatch")
        if set(result["reference"]) != {"output"} or not bit_exact(result["reference"], result["actual"]):
            raise ValueError("projection output mismatch against same-backend reference")

    checks = {"isa": isa_ok, "gdn_route": route_ok, "aa_stable": aa_ok, "zero_bit_parity": parity,
              "gdn_speedup": speedup >= plan["policy"]["gdn_min_speedup"] and min(paired_speedups) > 0,
              "dispatch_crossover": dispatch["mmq_min_m"] is not None and dispatch["policy_invariant"],
              "kv_telemetry": True, "snapshot_reload": True, "projection_dispatch": True}
    return {"checks": checks, "gdn_speedup": speedup, "gdn_pair_speedups": paired_speedups,
            "gdn_baseline_median_us": baseline_median, "gdn_candidate_median_us": candidate_median,
            "dispatch": dispatch, "kv_telemetry": telemetry,
            "decision": "PROMOTE" if all(checks.values()) else "DROP"}


def evaluate_live(plan: dict, evidence: dict, rows: list[dict]) -> dict:
    """Validate the adapter result, emitting DROP even for malformed or missing evidence."""
    try:
        return gate_live(plan, evidence, rows)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        return {"decision": "DROP", "error": str(exc)}


def parse_json(text: str) -> dict:
    def object_fields(items: list[tuple]) -> dict:
        fields = dict(items)
        if len(fields) != len(items):
            raise ValueError("duplicate JSON field")
        return fields

    def finite_number(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"nonfinite JSON value {token}")
        return value

    return json.loads(text, object_pairs_hook=object_fields, parse_float=finite_number,
                      parse_constant=finite_number)


def live_evidence(adapter: list[str], plan: dict) -> dict:
    executable, *arguments = adapter
    if "/" in executable:
        executable = str(Path(executable).resolve())
    command = [str(REGION_LOCK), "run", "--slot", "mi210-run", "--pin",
               "--gpu-quiet", "exclusive", "--", "timeout", "--kill-after=30s", "4h", executable, *arguments]
    proc = subprocess.run(command, input=json.dumps(plan), text=True, capture_output=True,
                          env={**os.environ, "HIP_VISIBLE_DEVICES": "0"}, check=True)
    return parse_json(proc.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--plan", action="store_true", help="emit the offline adapter request")
    source.add_argument("--evidence", type=Path, help="evaluate an existing adapter JSON file offline")
    source.add_argument("--live-post-autopilot", nargs=argparse.REMAINDER, metavar="ADAPTER",
                        help="run the instrumented adapter under the exclusive lock after AutoPilot")
    parser.add_argument("--isa", type=Path, default=ISA)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    plan = benchmark_plan()
    status = 0
    if args.plan:
        result = plan
    else:
        try:
            rows = audit_rows(parse_json(args.isa.read_text()))
            if args.live_post_autopilot is not None or args.evidence:
                if args.live_post_autopilot == []:
                    parser.error("--live-post-autopilot requires an adapter command")
                evidence = (parse_json(args.evidence.read_text()) if args.evidence
                            else live_evidence(args.live_post_autopilot, plan))
                result = {"plan": plan, "evidence": evidence, **evaluate_live(plan, evidence, rows)}
                status = int(result["decision"] == "DROP")
            else:
                result = {
                    "rows": rows,
                    "all_specializations_pass": {
                        cpb: all(row["passes"] for row in rows if row["cpb"] == cpb) for cpb in (16, 32)
                    },
                    "live_mi210_ab_status": "DEFERRED_POST_AUTOPILOT",
                }
        except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
            result = {"decision": "DROP", "error": str(exc)}
            status = 1
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(output)
    else:
        print(output, end="")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
