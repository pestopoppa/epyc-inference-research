#!/usr/bin/env python3
"""CPU-only V142 preparation. Trace inputs must come from a later authorized run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

SCRATCH = Path("/mnt/raid0/llm/tmp")
ISA_DIR = SCRATCH / "s1_v142_blood_isa"
RECEIPT = Path("data/2026-12-29/v142-blood-shared-kv-and-2d-utility-hip-1/offline_isa_and_prep_receipt.json")
SCRIPT = Path("scripts/benchmark/v142_blood_shared_kv_2d_utility_hip.py")
TEST = Path("tests/test_v142_blood_shared_kv_2d_utility_hip.py")
TRANSLATION_UNITS = ("blood-shared-kv-wave64", "utility-2d-coalesce")
COMPUTE_UNITS = 104
HBM_BYTES_PER_S = 1.6e12
SIMDS_PER_CU = 4
LDS_PER_CU = 64 * 1024
MAX_WAVES_PER_SIMD = 8
MIN_SPEEDUP = 1.15
# Adding launch backlog to API durations would credit unrelated idle time.
DIRECT_LAUNCH = re.compile(r"(?:hip(?:Ext)?LaunchKernel(?:_spt)?|hip(?:Ext)?ModuleLaunchKernel(?:Ex)?)")


def _attention_inputs(queries, prefix, suffixes):
    q = np.asarray(queries, dtype=np.float32)
    if q.ndim != 2 or not (1 <= q.shape[0] <= 8 and q.shape[1] in (128, 256)):
        raise ValueError("Expected 1..8 query rows of width 128 or 256")
    if len(suffixes) != len(q) or not np.isfinite(q).all():
        raise ValueError("Expected finite queries and one suffix per query")

    def kv_pair(pair):
        k, v = (np.asarray(array, dtype=np.float32) for array in pair)
        if k.ndim != 2 or k.shape != v.shape or k.shape[1] != q.shape[1]:
            raise ValueError("Expected matching key/value row shapes")
        if not (np.isfinite(k).all() and np.isfinite(v).all()):
            raise ValueError("Expected finite key/value rows")
        return k, v

    return q, kv_pair(prefix), [kv_pair(pair) for pair in suffixes]


def online_attention(queries, prefix, suffixes, tile_rows=2):
    """Stream tiles through FP32 max, sum and unnormalized output state."""
    queries, prefix, suffixes = _attention_inputs(queries, prefix, suffixes)
    if type(tile_rows) is not int or tile_rows < 1:
        raise ValueError("Expected a positive integer tile size")
    scale = np.float32(1 / math.sqrt(queries.shape[1]))
    output = np.zeros_like(queries)
    for agent, (query, suffix) in enumerate(zip(queries, suffixes, strict=True)):
        maximum = np.float32(-np.inf)
        total = np.float32(0)
        numerator = output[agent]
        for keys, values in (prefix, suffix):
            for start in range(0, len(keys), tile_rows):
                stop = start + tile_rows
                logits = (keys[start:stop] @ query) * scale
                next_max = np.maximum(maximum, logits.max())
                retain = np.exp(maximum - next_max)
                weights = np.exp(logits - next_max)
                numerator *= retain
                numerator += weights @ values[start:stop]
                total = retain * total + weights.sum(dtype=np.float32)
                maximum = next_max
        if total:
            numerator /= total
    return output


def full_attention(queries, prefix, suffixes):
    """Materialize each concatenated sequence and apply one FP32 softmax."""
    queries, (prefix_k, prefix_v), suffixes = _attention_inputs(queries, prefix, suffixes)
    scale = np.float32(1 / math.sqrt(queries.shape[1]))
    output = np.zeros_like(queries)
    for agent, (query, (tail_k, tail_v)) in enumerate(zip(queries, suffixes, strict=True)):
        keys = np.concatenate((prefix_k, tail_k))
        values = np.concatenate((prefix_v, tail_v))
        if len(keys):
            scores = (keys @ query) * scale
            weights = np.exp(scores - scores.max())
            output[agent] = (weights / weights.sum(dtype=np.float32)) @ values
    return output


def bandwidth_ceiling(prefix_rows, suffix_rows: Sequence[int], head_dim, kv_bytes, other_bytes=0):
    """One head, up to 8 agents per group, cold KV reads and ideal HBM traffic.

    other_bytes is common traffic per step, such as weights and Q/output. Times
    are bandwidth-only lower bounds and the ratio assumes equal HBM efficiency.
    Source: AMD Instinct MI210 Accelerator specifications.
    """
    if not suffix_rows or any(
        type(n) is not int or n < 0 for n in (prefix_rows, other_bytes, *suffix_rows)
    ) or head_dim not in (128, 256) or kv_bytes not in (2, 4):
        raise ValueError("Invalid bandwidth model geometry")
    agents = len(suffix_rows)
    groups = (agents + 7) // 8
    tail = sum(suffix_rows)
    row_bytes = 2 * head_dim * kv_bytes
    baseline = (agents * prefix_rows + tail) * row_bytes + other_bytes
    grouped = (groups * prefix_rows + tail) * row_bytes + other_bytes
    return {
        "baseline_bytes": baseline,
        "grouped_bytes": grouped,
        "baseline_min_s": baseline / HBM_BYTES_PER_S,
        "grouped_min_s": grouped / HBM_BYTES_PER_S,
        "ideal_bandwidth_speedup": baseline / grouped if grouped else 1.0,
    }


def eight_agent_gate(baseline_s, grouped_s, baseline_tokens, grouped_tokens):
    """Times cover the same decode work against standard multi-slot execution."""
    if not all(math.isfinite(t) and t > 0 for t in (baseline_s, grouped_s)):
        raise ValueError("Expected positive finite elapsed times")
    parity = (
        len(baseline_tokens) == len(grouped_tokens) == 8
        and all(
            len(a) > 0 and tuple(a) == tuple(b) and all(type(token) is int and token >= 0 for token in (*a, *b))
            for a, b in zip(baseline_tokens, grouped_tokens, strict=True)
        )
    )
    speedup = baseline_s / grouped_s
    return {"speedup": speedup, "greedy_parity": parity, "pass": speedup >= MIN_SPEEDUP and parity}


def _merge_intervals(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _span(row):
    start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
    if not 0 <= start < end:
        raise ValueError("Invalid rocprofv3 event timestamps")
    return start, end


def analyze_timeline(kernel_csv, hip_api_csv, window, pid, agent, utility_pattern):
    """Use one process/device's rocprofv3 CSVs and a monotonic decode window.

    Exposed launch overhead is the union of correlated utility HIP API time
    before dispatch, minus overlap with any kernel on the selected device.
    Queue delays and generic GPU idle gaps are excluded. This gate requires
    direct launches with complete correlation for the selected utility kernels.
    """
    begin, finish = window
    if not (0 <= begin < finish and pid > 0 and agent and utility_pattern):
        raise ValueError("Expected an explicit process, device, utility pattern and decode window")
    pattern = re.compile(utility_pattern)
    busy = []
    utility = {}
    kernel_csv = Path(kernel_csv)
    with kernel_csv.open(newline="") as stream:
        for row in csv.DictReader(stream):
            # Kernel CSVs may omit Process_Id, with the PID in the file name.
            owner = row.get("Process_Id") or kernel_csv.name.split("_", 1)[0]
            if int(owner) != pid or row["Agent_Id"] != agent:
                continue
            start, end = _span(row)
            if start >= finish or end <= begin:
                continue
            busy.append((max(start, begin), min(end, finish)))
            if not pattern.search(row["Kernel_Name"]):
                continue
            correlation = int(row["Correlation_Id"])
            if correlation <= 0 or correlation in utility:
                raise ValueError("Missing or repeated utility dispatch correlation")
            utility[correlation] = start
    if not utility:
        raise ValueError("No matching utility dispatches in the decode window")

    launches = {}
    with Path(hip_api_csv).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["Process_Id"]) != pid:
                continue
            correlation = int(row["Correlation_Id"])
            if correlation not in utility:
                continue
            if correlation in launches or not DIRECT_LAUNCH.fullmatch(row["Function"]):
                raise ValueError("Expected one direct HIP API launch per utility dispatch")
            start, end = _span(row)
            if start >= utility[correlation]:
                raise ValueError("HIP API start must precede its device dispatch")
            launches[correlation] = (max(begin, start), min(finish, end, utility[correlation]))
    if set(launches) != set(utility):
        raise ValueError("Missing HIP API launch correlation")

    gpu = _merge_intervals(busy)
    exposed = 0
    busy_index = 0
    for start, end in _merge_intervals(span for span in launches.values() if span[0] < span[1]):
        exposed += end - start
        while busy_index < len(gpu) and gpu[busy_index][0] < end:
            gpu_start, gpu_end = gpu[busy_index]
            exposed -= max(0, min(end, gpu_end) - max(start, gpu_start))
            if gpu_end >= end:
                break
            busy_index += 1
    wall = finish - begin
    return {
        "decode_ns": wall,
        "utility_dispatches": len(utility),
        "gpu_kernel_active_ns": sum(end - start for start, end in gpu),
        "exposed_launch_ns": exposed,
        "launch_overhead": exposed / wall,
    }


def utility_gate(timeline, serial_outputs=None, coalesced_outputs=None, *, stateful_serial_verified=False):
    """Require raw output bytes and observed serial fallback before permitting GO."""
    launch_ns, wall_ns = timeline["exposed_launch_ns"], timeline["decode_ns"]
    if not (type(launch_ns) is type(wall_ns) is int and 0 <= launch_ns <= wall_ns and wall_ns > 0):
        raise ValueError("Invalid launch/decode measurements")
    if 100 * launch_ns < 3 * wall_ns:
        return "STOP_LOW_LAUNCH_OVERHEAD"
    if (
        not isinstance(serial_outputs, bytes)
        or not serial_outputs
        or not isinstance(coalesced_outputs, bytes)
        or serial_outputs != coalesced_outputs
        or stateful_serial_verified is not True
    ):
        return "HOLD_PARITY_OR_SERIAL_FALLBACK"
    return "GO"


def provenance_violations(paths):
    """Scan all supplied text for excluded project identifiers and inline assembly."""
    # Reverse the names here so the scanner can check its own source and fixtures.
    excluded = [name[::-1] for name in ("orp-ahsela", "msa.mll", "msa_mll", "msa-mll", "msamll", "orp_ahsela", "1r1alb")]
    assembly = "msa"[::-1]
    forbidden = re.compile(
        "|".join(map(re.escape, excluded)) +
        rf"|\b(?:__)?{assembly}(?:__)?(?:\s+(?:volatile|__volatile__))?\s*\(",
        re.I,
    )
    violations = []
    for path in map(Path, paths):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if forbidden.search(line):
                violations.append(f"{path}:{number}")
    return violations


REMARK_FIELDS = {
    "VGPRs": "vgpr",
    "AGPRs": "agpr",
    "SGPRs": "sgpr_remark",
    "ScratchSize [bytes/lane]": "scratch_bytes_per_lane",
    "VGPRs Spill": "vgpr_spills",
    "SGPRs Spill": "sgpr_spills",
    "LDS Size [bytes/block]": "lds_bytes",
    "Occupancy [waves/SIMD]": "compiler_waves_per_simd",
}
METADATA_FIELDS = {
    "vgpr_count": "vgpr",
    "agpr_count": "agpr",
    "sgpr_count": "sgpr",
    "private_segment_fixed_size": "scratch_bytes_per_lane",
    "vgpr_spill_count": "vgpr_spills",
    "sgpr_spill_count": "sgpr_spills",
    "group_segment_fixed_size": "lds_bytes",
    "wavefront_size": "wavefront_size",
    "max_flat_workgroup_size": "max_flat_workgroup_size",
}


def _parse_remarks(raw):
    kernels = {}
    current = None
    for line in raw.splitlines():
        match = re.search(r"remark:\s+(.*) \[-Rpass-analysis=kernel-resource-usage\]", line)
        if not match:
            continue
        key, value = match[1].split(": ", 1)
        if key == "Function Name":
            if value in kernels:
                raise ValueError(f"Duplicate compiler remark for {value}")
            current = kernels.setdefault(value, {})
        elif key in REMARK_FIELDS:
            if current is None or REMARK_FIELDS[key] in current:
                raise ValueError(f"Unexpected compiler resource field {key}")
            current[REMARK_FIELDS[key]] = int(value)
    return kernels


def _parse_metadata(raw):
    if not re.search(r"^amdhsa\.target:\s+amdgcn-amd-amdhsa--gfx90a(?:[:\s]|$)", raw, re.M):
        raise ValueError("Expected gfx90a code-object metadata")
    kernels = {}
    for entry in re.split(r"^  - \.", raw, flags=re.M)[1:]:
        fields = dict(re.findall(r"^(?:    \.)?(\w+):[ \t]+(\S+)[ \t]*$", entry, flags=re.M))
        name = fields.get("name")
        if not name or name in kernels:
            raise ValueError("Missing or repeated code-object kernel name")
        if fields.get("uses_dynamic_stack") != "false":
            raise ValueError(f"Unexpected dynamic stack for {name}")
        try:
            kernels[name] = {field: int(fields[key]) for key, field in METADATA_FIELDS.items()}
        except KeyError as exc:
            raise ValueError(f"Incomplete code-object metadata for {name}") from exc
    return kernels


def _variant(translation_unit, symbol):
    if translation_unit == TRANSLATION_UNITS[0]:
        variant = re.search(r"blood_shared_kv_wave64ILi(128|256)E(6__half|f)E", symbol)
        if variant:
            return f"shared_kv_hd{variant[1]}_{'f32' if variant[2] == 'f' else 'f16'}"
    elif translation_unit == TRANSLATION_UNITS[1]:
        variant = re.search(r"utility_2d_(?:affine|rms)_f32", symbol)
        if variant:
            return variant[0]
    raise ValueError(f"Unexpected kernel {symbol} in {translation_unit}")


def parse_isa_resources(translation_unit, remarks, metadata):
    """Match compiler remarks to ELF code-object metadata by kernel symbol."""
    resource = _parse_remarks(remarks)
    objects = _parse_metadata(metadata)
    if not objects or objects.keys() != resource.keys():
        raise ValueError("Compiler remarks and code-object kernel lists differ")
    kernels = []
    for symbol, values in objects.items():
        remark = resource[symbol]
        if set(remark) != set(REMARK_FIELDS.values()) or values["sgpr"] != remark["sgpr_remark"]:
            raise ValueError(f"Incomplete or inconsistent compiler remarks for {symbol}")
        if any(values[key] != remark[key] for key in values.keys() & remark.keys()):
            raise ValueError(f"Compiler remarks disagree with code-object metadata for {symbol}")
        if values["wavefront_size"] != 64 or values["max_flat_workgroup_size"] != 64:
            raise ValueError(f"Expected a single wave64 workgroup for {symbol}")
        # A one-wave group consumes its entire static LDS allocation.
        waves_per_cu = min(
            SIMDS_PER_CU * remark["compiler_waves_per_simd"],
            LDS_PER_CU // values["lds_bytes"] if values["lds_bytes"] else SIMDS_PER_CU * MAX_WAVES_PER_SIMD,
        )
        kernels.append({
            "name": _variant(translation_unit, symbol), "symbol": symbol, "translation_unit": translation_unit,
            **values, "compiler_waves_per_simd": remark["compiler_waves_per_simd"],
            "spill_bytes_per_lane": 0 if values["vgpr_spills"] == values["sgpr_spills"] == 0 else None,
            "theoretical_waves_per_cu": waves_per_cu,
            "theoretical_waves_on_104_cus": waves_per_cu * COMPUTE_UNITS,
            "theoretical_occupancy": waves_per_cu / (SIMDS_PER_CU * MAX_WAVES_PER_SIMD),
        })
    return kernels


def isa_gate(report):
    expected = {
        *(f"shared_kv_hd{dim}_{dtype}" for dim in (128, 256) for dtype in ("f16", "f32")),
        "utility_2d_affine_f32", "utility_2d_rms_f32",
    }
    kernels = report["kernels"]
    if report["target"] != "gfx90a" or len(kernels) != len(expected) or {k["name"] for k in kernels} != expected:
        return False

    def in_budget(k):
        shared = k["name"].startswith("shared_kv_")
        return (
            k["vgpr_spills"] == k["sgpr_spills"] == k["spill_bytes_per_lane"] == k["scratch_bytes_per_lane"] == 0
            and 0 < k["vgpr"] + k["agpr"] <= (128 if shared else 32)
            and 0 <= k["lds_bytes"] <= (4096 if shared else 0)
            and k["theoretical_waves_per_cu"] >= (16 if shared else 32)
        )

    return all(map(in_budget, kernels))


def isa_report(directory):
    kernels = []
    code_objects = {}
    for unit in TRANSLATION_UNITS:
        path = directory / f"{unit}.hsaco"
        payload = path.read_bytes()
        if not payload.startswith(b"\x7fELF"):
            raise ValueError(f"Missing ELF code object in {path}")
        code_objects[path.name] = hashlib.blake2b(payload, digest_size=16).hexdigest()
        kernels.extend(parse_isa_resources(
            unit, (directory / f"{unit}.log").read_text(),
            (directory / f"{unit}.metadata.txt").read_text(),
        ))
    report = {
        "target": "gfx90a", "accelerator": "MI210", "compute_units": COMPUTE_UNITS,
        "wavefront_size": 64, "simds_per_cu": SIMDS_PER_CU, "max_waves_per_simd": MAX_WAVES_PER_SIMD,
        "code_object_blake2b_128": code_objects, "kernels": kernels,
    }
    report["pass"] = isa_gate(report)
    return report


def touched_paths(hip_root, eir_root):
    return [
        *(hip_root / f"ggml/src/ggml-cuda/{unit}.{ext}" for unit in TRANSLATION_UNITS for ext in ("cu", "cuh")),
        *(eir_root / path for path in (SCRIPT, TEST, RECEIPT)),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    isa = subcommands.add_parser("isa", help="Write an ISA report from local compiler and code-object evidence")
    isa.add_argument("--directory", type=Path, default=ISA_DIR)
    trace = subcommands.add_parser("timeline", help="Analyze rocprofv3 CSVs and check the utility early-stop gate")
    trace.add_argument("kernel_csv", type=Path)
    trace.add_argument("hip_api_csv", type=Path)
    trace.add_argument("--window", nargs=2, type=int, required=True, metavar=("START_NS", "END_NS"))
    trace.add_argument("--pid", type=int, required=True)
    trace.add_argument("--agent", required=True)
    trace.add_argument("--utility-pattern", required=True, help="Regex for eligible baseline kernels")
    trace.add_argument("--serial-output", type=Path, help="Raw reference output bytes")
    trace.add_argument("--coalesced-output", type=Path, help="Raw experimental output bytes")
    trace.add_argument("--stateful-serial-verified", action="store_true", help="Attest observed serial fallback")
    args = parser.parse_args()
    if args.command == "isa":
        report = isa_report(args.directory)
        (args.directory / "isa_report.json").write_text(json.dumps(report, indent=2) + "\n")
        return int(not report["pass"])
    timeline = analyze_timeline(
        args.kernel_csv, args.hip_api_csv, args.window, args.pid, args.agent, args.utility_pattern,
    )
    gate = utility_gate(timeline)
    if gate != "STOP_LOW_LAUNCH_OVERHEAD":
        gate = utility_gate(
            timeline,
            args.serial_output.read_bytes() if args.serial_output else None,
            args.coalesced_output.read_bytes() if args.coalesced_output else None,
            stateful_serial_verified=args.stateful_serial_verified,
        )
    print(json.dumps({**timeline, "gate": gate}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
