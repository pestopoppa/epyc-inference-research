"""Non-overlapping wall-time gap budget and the Stage-2 calibrated skip/prune rules."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
from pathlib import Path

from . import self_hash
from .m_step import MI210

SCHEMA = "epyc.runbook.gap_budget.v1"
ASSAY_TAX_SCHEMA = "epyc.runbook.gap_budget.assay_tax.v1"
ASSAY_MIN_SITE_COVERAGE = 0.80
ASSAY_MAX_SLOWDOWN_RATIO = 1.25
DEPENDENCY_FP_KEYS = ("shape", "cache", "concurrency", "dtype", "graph")
BUCKETS = ("t_bw_floor_us", "t_bw_ineff_us", "t_launch_us", "t_sync_barrier_us",
           "t_copy_recomp_us", "t_host_bubble_us")
MAX_RECON_PCT = 3.0
DIMM_LIMIT_C = 80.0
THROUGHPUT_REWRITES = {"G2", "C1"}  # Rule 1 prunes only these.
COPY_RE = re.compile(r"cpy|copy|cont|dup|convert|recomp", re.I)
SYNC_RE = re.compile(r"barrier|sync", re.I)


def load_attribution(path: Path, prompt_tokens: int | None = None) -> list[dict]:
    """Kernel rows from a rocprof v1 timestamp CSV, summary JSON or receipt.json."""
    path = Path(path)
    if path.suffix == ".csv":
        grouped: dict[str, list[float]] = {}
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                name = row.get("Kernel_Name") or row.get("KernelName")
                start = row.get("Start_Timestamp") or row.get("BeginNs")
                end = row.get("End_Timestamp") or row.get("EndNs")
                if not name or start is None or end is None or float(end) < float(start):
                    raise ValueError("bad rocprof timestamp row")
                grouped.setdefault(name, []).append(float(end) - float(start))
        return [{"family": k, "dispatches": len(v), "device_duration_ns_total": sum(v)}
                for k, v in grouped.items()]
    data = json.loads(path.read_text())
    if "profiles" in data:
        if data.get("status") != "passed":
            raise ValueError("attribution receipt did not pass")
        picked = [p for p in data["profiles"]
                  if prompt_tokens is None or p.get("prompt_tokens") == prompt_tokens]
        if len(picked) != 1:
            raise ValueError("select exactly one profile with prompt_tokens")
        data = picked[0]["attribution"]
    return data["families"]


def _demangle(names: list[str]) -> list[str] | None:
    try:
        out = subprocess.run(["c++filt"], input="\n".join(names) + "\n", capture_output=True,
                             text=True, check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return None
    return out if len(out) == len(names) else None


def _symbol(name: str) -> str:
    return re.sub(r"\s*\[clone [^\]]*\]|\.kd$", "", name).strip()


def load_s1_gpu_profile(dir_or_files, resources_path: Path | None = None) -> dict:
    """s1-q4-fuse steady-step audit: step_metrics, kernel_totals, optional ledger/CSV.

    Accepts the audit directory or a list of those files. The capture is a rocprof kernel
    trace: no host timeline exists, so host bubble is reported as unmeasured.
    """
    if isinstance(dir_or_files, (str, Path)):
        files = {p.name: p for p in Path(dir_or_files).iterdir()}
    else:
        files = {Path(p).name: Path(p) for p in dir_or_files}
    for required in ("step_metrics.json", "kernel_totals.json"):
        if required not in files:
            raise ValueError(f"missing {required}")
    step = json.loads(files["step_metrics.json"].read_text())
    totals = json.loads(files["kernel_totals.json"].read_text())  # name -> [count, us]
    busy = sum(us for _, us in totals.values())
    dispatches = sum(n for n, _ in totals.values())
    if dispatches != step["dispatches"] or abs(busy - step["gpu_us"]) > 1e-3 * step["gpu_us"]:
        raise ValueError("kernel_totals disagrees with step_metrics")
    meta = {"source": "s1_gpu_audit", "dispatches": dispatches, "host_bubble_measured": False,
            "timing_basis": "rocprof kernel trace (not a Graph-ON host timing)"}
    if "dispatch_ledger.json" in files:
        ledger = json.loads(files["dispatch_ledger.json"].read_text())
        if any(row["kernel"] not in totals for row in ledger):
            raise ValueError("dispatch_ledger names a kernel absent from kernel_totals")
        meta["ledger_rows"] = len(ledger)
    if "steady_step.csv" in files:
        rows = load_attribution(files["steady_step.csv"])
        if {r["family"]: r["dispatches"] for r in rows} != {k: v[0] for k, v in totals.items()}:
            raise ValueError("steady_step.csv disagrees with kernel_totals")
        meta["csv_checked"] = True
    timing = {"t_wall_us": (step["end"] - step["start"]) / 1e3, "gpu_busy_us": busy,
              "launch_us": sum(g for g in step["gaps_ns"] if g > 0) / 1e3,
              "host_bubble_us": 0.0}
    families = [{"family": k, "dispatches": n, "device_duration_ns_total": us * 1e3}
                for k, (n, us) in totals.items()]
    resources = None
    if resources_path:
        records = json.loads(Path(resources_path).read_text())["kernels"]
        demangled = _demangle([r["name"] for r in records])
        wanted = {_symbol(k): k for k in totals}
        joined = [{**r, "name": wanted[_symbol(d)], "mangled": r["name"]}
                  for r, d in zip(records, demangled or []) if _symbol(d) in wanted]
        resources = {"kernels": joined}
        hit = {r["name"] for r in joined}
        meta.update(resources_path=str(resources_path), demangler_ok=demangled is not None,
                    resources_matched=len(hit), resources_unmatched=sorted(set(totals) - hit),
                    resources_matched_time_pct=100.0 * sum(totals[k][1] for k in hit) / busy)
    return {"timing": timing, "families": families, "resources": resources, "meta": meta}


def load_q38p_cpu_profile(receipt_path: Path, mode: str = "plain") -> dict:
    """Q38P pathrow receipt: per-eval path rows from the profiled (kind P) visits.

    Wall is the receipt's headline eval_wall_ms; buckets come from the visits, so the
    reconciliation compares two reductions. Time outside the three path rows has no bytes.
    """
    data = json.loads(Path(receipt_path).read_text())
    if mode not in ("plain", "mtp"):
        raise ValueError(f"unknown mode: {mode}")
    summary = data["summary"][mode]
    visits = [v for v in data["visits"][mode] if v["kind"] == "P"]
    if not visits:
        raise ValueError("no profiled visits")
    if not summary.get("recon_pass_3pct"):
        raise ValueError("receipt failed its own 3% reconciliation")

    def med(fn):
        return statistics.median(fn(v) for v in visits)

    nodes, barrier, path_wall = [], 0.0, 0.0
    for path in visits[0]["paths"]:
        compute = med(lambda v: v["paths"][path]["compute_ms"]) * 1e3
        wall = med(lambda v: v["paths"][path]["wall_ms"]) * 1e3
        nodes.append({"name": path, "op": "MUL_MAT_ID" if "mat_id" in path else "MUL_MAT",
                      "time_us": compute, "bytes": med(lambda v: v["paths"][path]["bytes"]),
                      "count": med(lambda v: v["paths"][path]["count"])})
        barrier += wall - compute
        path_wall += wall
    node_wall = med(lambda v: v["evals_summary"]["node_wall_us"] / v["evals_summary"]["n_evals"])
    nodes.append({"name": "other_nodes", "op": "OTHER", "time_us": node_wall - path_wall})
    profile = {"t_wall_us": summary["eval_wall_ms"] * 1e3, "nodes": nodes,
               "barrier_us": barrier, "host_us": 0.0, "launch_us": 0.0}
    gap = med(lambda v: v["evals_summary"]["gap_us"] / v["evals_summary"]["n_evals"])
    return {"profile": profile, "read_sum_gbps": data["readbw"]["median_gbs"],
            "peak_dimm_c": None,  # not recorded in the receipt
            "meta": {"source": "q38p_receipt", "mode": mode, "era": data.get("era"),
                     "profiled_visits": len(visits), "inter_eval_gap_us": gap}}


def load_rocprofv3_dual_capture(rocprof_csv: Path, wall_bench_json: Path, bw_floor_us: float,
                                b_sust: float = MI210["conservative"]) -> dict:
    """Gap budget from a rocprofv3 kernel trace plus a separate Graph-ON llama-bench wall.

    Steps end at argmax_f32_stage2 (else any argmax kernel). The first segment (load and
    prefill) is dropped, then steps within +/-20% of the median kernel count are kept.
    """
    with Path(rocprof_csv).open(newline="") as handle:
        rows = [(int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"])
                for r in csv.DictReader(handle)]
    if any(end < start for start, end, _ in rows):
        raise ValueError("bad rocprof timestamp row")
    rows.sort()
    boundary = next((b for b in ("argmax_f32_stage2", "argmax")
                     if any(b in name for *_, name in rows)), None)
    if boundary is None:
        raise ValueError("no decode-step boundary kernel in trace")
    steps, current = [], []
    for row in rows:
        current.append(row)
        if boundary in row[2]:
            steps.append(current)
            current = []
    post = steps[1:]
    if not post:
        raise ValueError("no post-warmup decode steps")
    mid = statistics.median(len(s) for s in post)
    steady = [s for s in post if abs(len(s) - mid) <= 0.2 * mid]
    if not steady:
        raise ValueError("no steady decode steps")

    kern, launch, copy, span, per_name = [], [], [], [], []
    for step in steady:
        names: dict[str, list] = {}
        busy_end, gaps = step[0][0], 0
        for start, end, name in step:
            gaps += max(0, start - busy_end)
            busy_end = max(busy_end, end)
            item = names.setdefault(name, [0, 0])
            item[0] += 1
            item[1] += end - start
        per_name.append(names)
        kern.append(sum(ns for _, ns in names.values()) / 1e3)
        copy.append(sum(ns for n, (_, ns) in names.items()
                        if COPY_RE.search(n) and not SYNC_RE.search(n)) / 1e3)
        launch.append(gaps / 1e3)
        span.append((busy_end - step[0][0]) / 1e3)
    families = []
    for name in sorted({n for names in per_name for n in names}):
        count, ns = (statistics.median(x.get(name, (0, 0))[i] for x in per_name) for i in (0, 1))
        families.append({"family": name, "dispatches": count, "device_duration_ns_total": ns})

    bench = next((r for r in json.loads(Path(wall_bench_json).read_text())
                  if r.get("n_gen", 0) > 0 and not r.get("n_prompt")), None)
    if bench is None or bench.get("avg_ts", 0) <= 0:
        raise ValueError("no decode row in wall bench JSON")
    wall = 1e6 / bench["avg_ts"]
    t_kern, t_launch = statistics.median(kern), statistics.median(launch)
    # Trace overhead can push kernel time slightly past the untraced wall: clamp, never hide.
    timing = {"t_wall_us": wall, "gpu_busy_us": t_kern, "launch_us": t_launch,
              "host_bubble_us": max(0.0, wall - t_kern - t_launch)}
    result = reduce_gpu(timing, families, bw_floor_us=bw_floor_us)
    meta = {"source": "rocprofv3_dual_capture", "boundary_kernel": boundary,
            "segmented_steps": len(steps), "steady_steps": len(steady),
            "n_launches": statistics.median(len(s) for s in steady),
            "t_kernel_sum_us": t_kern, "t_copy_recomp_us": statistics.median(copy),
            "t_graph_off_span_us": statistics.median(span), "t_wall_us": wall,
            "kernel_minus_wall_us": t_kern - wall, "b_sust_gbps": b_sust,
            "wall_n_depth": bench.get("n_depth"), "wall_build": bench.get("build_commit")}
    return self_hash({**result, "provenance": meta})


def _finish(buckets: dict, wall: float, errors: list[str], extra: dict) -> dict:
    unattributed = wall - sum(buckets.values())
    err_pct = abs(unattributed) / wall * 100.0
    if err_pct > MAX_RECON_PCT:
        errors.append(f"reconciliation error {err_pct:.2f}% > {MAX_RECON_PCT}%")
    return self_hash({"schema": SCHEMA, "t_wall_us": wall, **buckets,
                      "unattributed_us": unattributed, "reconciliation_err_pct": err_pct,
                      "valid": not errors, "errors": errors, **extra})


def reduce_gpu(timing: dict, families: list[dict], resources: dict | None = None,
               bw_floor_us: float | None = None) -> dict:
    """Scale instrumented kernel time onto Graph-ON gpu_busy_us (shares only)."""
    wall, busy = float(timing["t_wall_us"]), float(timing["gpu_busy_us"])
    total_ns = sum(f["device_duration_ns_total"] for f in families)
    if wall <= 0 or busy < 0 or total_ns <= 0:
        raise ValueError("non-positive wall or kernel time")
    floor = bw_floor_us if bw_floor_us is not None else timing.get("bw_floor_us")
    if floor is None:
        raise ValueError("bw_floor_us is required (see m_step.compute_roofline)")
    res = (resources or {}).get("kernels", [])
    kernels, copy, sync = [], 0.0, 0.0
    for f in families:
        name = f["family"]
        t = busy * f["device_duration_ns_total"] / total_ns
        if SYNC_RE.search(name):
            sync += t
        elif COPY_RE.search(name):
            copy += t
        kernels.append({"name": name, "time_us": t, "dispatch_count": f.get("dispatches"),
                        "resources": [r for r in res if name in r.get("name", "")]})
    compute = busy - copy - sync
    errors = []
    if floor > compute * 1.05:
        errors.append("bw floor exceeds measured compute time (impossible bytes or timing)")
    floor_used = min(float(floor), compute)
    host, extra_sync = float(timing["host_bubble_us"]), float(timing.get("sync_barrier_us", 0.0))
    derived = timing.get("launch_us") is None
    # Derived launch is the wall residual, so reconciliation cannot catch under-attribution.
    launch = max(0.0, wall - busy - host - extra_sync) if derived else float(timing["launch_us"])
    buckets = dict(zip(BUCKETS, (
        floor_used, compute - floor_used, launch, sync + extra_sync, copy, host)))
    return _finish(buckets, wall, errors, {"lane": "mi210", "kernels": kernels,
                                           "graph_breaks": timing.get("graph_breaks"),
                                           "launch_derived": derived})


def reduce_cpu(profile: dict, read_sum_gbps: float, peak_dimm_c: float | None,
               allow_missing_thermal: bool = False) -> dict:
    """profile: {t_wall_us, nodes:[{name, op, time_us, bytes}], barrier_us, host_us, launch_us}."""
    wall = float(profile["t_wall_us"])
    if wall <= 0 or read_sum_gbps <= 0:
        raise ValueError("non-positive wall or read-sum")
    errors, warnings = [], []
    if peak_dimm_c is None and allow_missing_thermal:
        warnings.append("thermal_not_recorded_offline_replay")
    elif peak_dimm_c is None or not math.isfinite(peak_dimm_c):
        errors.append("peak DIMM temperature missing")
    elif peak_dimm_c >= DIMM_LIMIT_C:
        errors.append(f"peak DIMM {peak_dimm_c} C >= {DIMM_LIMIT_C} C")
    kernels, copy, compute, moved = [], 0.0, 0.0, 0.0
    for node in profile["nodes"]:
        t = float(node["time_us"])
        nbytes = node.get("bytes")
        if COPY_RE.search(node.get("op", "")):
            copy += t
        else:
            compute += t
            moved += nbytes or 0
        kernels.append({"name": node["name"], "time_us": t,
                        "dispatch_count": node.get("count", 1),
                        "achieved_gbps": nbytes / t / 1e3 if nbytes and t > 0 else None})
    floor = moved / (read_sum_gbps * 1e9) * 1e6
    if floor > compute * 1.05:
        errors.append("bw floor exceeds measured compute time")
    floor = min(floor, compute)
    buckets = dict(zip(BUCKETS, (
        floor, compute - floor, float(profile.get("launch_us", 0.0)),
        float(profile.get("barrier_us", 0.0)), copy, float(profile.get("host_us", 0.0)))))
    return _finish(buckets, wall, errors, {"lane": "cpu", "kernels": kernels,
                                           "read_sum_gbps": read_sum_gbps,
                                           "peak_dimm_c": peak_dimm_c, "warnings": warnings})


def check_g2_resources(before_res: dict, after_res: dict) -> dict:
    """Rule 4. Accepts KernelResource.to_dict() records."""
    if after_res.get("compile_error") or after_res.get("linkage_error"):
        return {"status": "HARD_REJECT_COMPILE_OR_LINK", "hard": True}
    if after_res.get("vgpr_spill", 0) > 0 or after_res.get("sgpr_spill", 0) > 0:
        return {"status": "HARD_REJECT_SPILL", "hard": True}
    if after_res.get("uses_dynamic_stack") or after_res.get("dynamic_stack", 0):
        return {"status": "HARD_REJECT_DYNAMIC_STACK", "hard": True}
    key = "max_waves_per_simd_gfx90a"
    if key in before_res and key in after_res and after_res[key] < before_res[key]:
        return {"status": "ADVISORY_WARN_OCC_DROP", "hard": False}
    return {"status": "PASS", "hard": False}


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _finite(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            number = math.inf
        if math.isfinite(number) and (not positive or number > 0):
            return number
    requirement = "finite and positive" if positive else "finite"
    raise ValueError(f"{name} must be {requirement}")


def _nonnegative(value: object, name: str) -> float:
    number = _finite(value, name)
    if number < 0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _sum_finite(values: list[float], name: str) -> float:
    try:
        return math.fsum(values)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the finite range") from exc


def compute_null_site_potential(t_base_tok_s: float, t_null_tok_s: float) -> dict:
    """Estimate the serving-time share removed by null ablation."""
    base = _finite(t_base_tok_s, "t_base_tok_s", positive=True)
    null = _finite(t_null_tok_s, "t_null_tok_s", positive=True)
    potential = _finite(null / base - 1.0, "potential")
    return {"t_base_tok_s": base, "t_null_tok_s": null, "potential": potential,
            "potential_pct": _finite(potential * 100.0, "potential_pct"),
            "time_fraction": 1.0 - base / null if potential > 0 else 0.0,
            "non_positive_potential": potential <= 0.0}


def compute_wrapper_integration_tax(baseline_us: float, wrapped_baseline_us: float) -> dict:
    """Measure the cost of wrapping the existing operator."""
    base = _finite(baseline_us, "baseline_us", positive=True)
    wrapped = _finite(wrapped_baseline_us, "wrapped_baseline_us", positive=True)
    ratio = _finite(wrapped / base, "tax_ratio", positive=True)
    return {"baseline_us": base, "wrapped_baseline_us": wrapped, "tax_us": wrapped - base,
            "tax_ratio": ratio, "tax_pct": _finite((ratio - 1.0) * 100.0, "tax_pct")}


def _interval_us(event: dict) -> tuple[float, float]:
    if not isinstance(event, dict):
        raise ValueError("timestamp interval must be an object")
    us = ("start_us", "end_us")
    ns = ("start_ns", "end_ns")
    keys, scale = (us, 1.0) if any(k in event for k in us) else (ns, 1e3)
    if not all(k in event for k in keys) or (keys == us and any(k in event for k in ns)):
        raise ValueError("timestamp interval requires a single start/end unit pair")
    start = _nonnegative(event[keys[0]], keys[0])
    end = _nonnegative(event[keys[1]], keys[1])
    if end < start:
        raise ValueError("timestamp interval ends before it starts")
    return start / scale, end / scale


def _merge_intervals(intervals: list[tuple[float, float]]) -> dict:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    union = _sum_finite([end - start for start, end in merged], "union_us")
    busy = _sum_finite([end - start for start, end in intervals], "summed_busy_us")
    return {"union_us": union, "summed_busy_us": busy, "overlap_us": max(0.0, busy - union),
            "n_intervals": len(intervals), "merged_intervals": merged}


def compute_union_time_intervals(events: list[dict], *, group_key: str | None = None) -> dict:
    """Measure elapsed union time and dispatch busy time on a common timeline."""
    if not isinstance(events, list):
        raise ValueError("events must be a list of timestamp intervals")
    intervals = [_interval_us(event) for event in events]
    result = _merge_intervals(intervals)
    union = result["union_us"]
    result["overlap_ratio"] = _finite(result["summed_busy_us"] / union if union else 1.0,
                                      "overlap_ratio")
    if group_key is not None:
        groups: dict[str | int | float | bool, list[tuple[float, float]]] = {}
        for event, interval in zip(events, intervals):
            group = event.get(group_key)
            if not isinstance(group, (str, int, float, bool)) or (
                isinstance(group, float) and not math.isfinite(group)
            ):
                raise ValueError(f"interval requires a scalar {group_key}")
            groups.setdefault(group, []).append(interval)
        by_group = {group: _merge_intervals(rows) for group, rows in groups.items()}
        result["by_group"] = by_group
        result["sum_of_group_unions_us"] = _sum_finite(
            [row["union_us"] for row in by_group.values()], "sum_of_group_unions_us")
    return result


def load_timestamp_intervals(csv_path: Path) -> list[dict]:
    """Load rocprof dispatch timestamps in microseconds, labeled by kernel family."""
    events = []
    with Path(csv_path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            family = row.get("Kernel_Name") or row.get("KernelName")
            start = row.get("Start_Timestamp") or row.get("BeginNs")
            end = row.get("End_Timestamp") or row.get("EndNs")
            count = row.get("Row_Count") or row.get("row_count")
            try:
                if not family or not family.strip() or start is None or end is None:
                    raise ValueError("missing kernel name or timestamp")
                start_us, end_us = _interval_us({"start_ns": float(start), "end_ns": float(end)})
                event = {"family": family, "start_us": start_us, "end_us": end_us}
                if count:
                    event["row_count"] = _row_count(int(count))
            except ValueError as exc:
                raise ValueError(f"invalid rocprof row {reader.line_num}: {exc}") from exc
            events.append(event)
    return events


def _row_count(value: object) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("row_count must be a positive integer")
    return value


def _profile_group_timing(
    group: list[dict], total_site_union_us: float | None,
) -> tuple[float, list[tuple[float, float]], bool]:
    """Return untimestamped time, raw intervals, and whether the time is unitless."""
    explicit = {_nonnegative(w["group_union_us"], "group_union_us")
                for w in group if "group_union_us" in w}
    if len(explicit) > 1:
        raise ValueError("group_union_us must agree within a row count")
    intervals: list[tuple[float, float]] = []
    scalar_times, weights = [], []
    for workload in group:
        if "intervals" in workload:
            events = workload["intervals"]
            if not isinstance(events, list):
                raise ValueError("workload intervals must be a list")
            intervals.extend(_interval_us(event) for event in events)
        elif "profile_union_us" in workload:
            scalar_times.append(_nonnegative(workload["profile_union_us"], "profile_union_us"))
        elif "profile_weight" in workload:
            weights.append(_nonnegative(workload["profile_weight"], "profile_weight"))
        elif not explicit:
            raise ValueError("workload requires profile evidence")
    if all("intervals" in w for w in group):
        return 0.0, intervals, False
    if explicit:
        return explicit.pop(), [], False
    if weights:
        share = _sum_finite(weights, "group profile weight")
        if total_site_union_us is None:
            if scalar_times or any("intervals" in w for w in group):
                raise ValueError("mixing relative profile weights with times requires total_site_union_us")
            return share, [], True
        # With a site denominator, profile weights represent fractions of the site.
        scalar_times.append(_finite(share * total_site_union_us, "weighted profile time"))
    # Each untimestamped measurement represents a distinct site sub-interval.
    return _sum_finite(scalar_times, "group untimestamped time"), intervals, False


def compute_profile_weighted_speedup(
    workloads: list[dict], *, total_site_union_us: float | None = None,
    min_coverage: float = ASSAY_MIN_SITE_COVERAGE,
    max_slowdown_ratio: float = ASSAY_MAX_SLOWDOWN_RATIO,
) -> dict:
    """Weight row counts by profile share and split each share equally across workloads."""
    min_coverage = _nonnegative(min_coverage, "min_coverage")
    if min_coverage > 1.0:
        raise ValueError("min_coverage must be at most 1")
    max_slowdown_ratio = _finite(max_slowdown_ratio, "max_slowdown_ratio", positive=True)
    if total_site_union_us is not None:
        total_site_union_us = _finite(total_site_union_us, "total_site_union_us", positive=True)
    if not isinstance(workloads, list):
        raise ValueError("workloads must be a list")
    ratios = {}
    groups: dict[int, list[dict]] = {}
    violations = []
    for workload in workloads:
        if not isinstance(workload, dict):
            raise ValueError("workload must be an object")
        ident = workload.get("id")
        if not isinstance(ident, str) or not ident.strip() or ident in ratios:
            raise ValueError("workload id must be a unique non-empty string")
        count = _row_count(workload.get("row_count"))
        ref = _finite(workload.get("ref_us"), "ref_us", positive=True)
        cand = _finite(workload.get("cand_us"), "cand_us", positive=True)
        ratio = ratios[ident] = _finite(cand / ref, "workload time ratio", positive=True)
        groups.setdefault(count, []).append(workload)
        if ratio > max_slowdown_ratio:
            violations.append({"id": ident, "row_count": count, "ratio": ratio,
                               "max_slowdown_ratio": max_slowdown_ratio})

    shares, scalar_times, intervals = {}, [], []
    weight_units = set()
    for count, group in groups.items():
        scalar, timestamps, unitless = _profile_group_timing(group, total_site_union_us)
        weight_units.add(unitless)
        shares[count] = _sum_finite([scalar, _merge_intervals(timestamps)["union_us"]],
                                    "group union")
        scalar_times.append(scalar)
        intervals.extend(timestamps)
    if len(weight_units) > 1:
        raise ValueError("mixing relative profile weights with times requires total_site_union_us")

    weight_total = _sum_finite(list(shares.values()), "row group weight total")
    covered = _sum_finite([*scalar_times, _merge_intervals(intervals)["union_us"]],
                          "covered_union_us")
    coverage = covered / total_site_union_us if total_site_union_us else float(covered > 0)
    if coverage > 1.001:
        raise ValueError("covered_union_us exceeds total_site_union_us")
    weights = {w["id"]: (shares[count] / weight_total / len(group) if weight_total else 0.0)
               for count, group in groups.items() for w in group}
    # With no measured share there is no weighted speedup to claim.
    ratio = (_sum_finite([weight * ratios[ident] for ident, weight in weights.items()],
                         "weighted_time_ratio") if weight_total else 1.0)
    return {"weighted_time_ratio": ratio,
            "speedup": _finite(1.0 / _finite(ratio, "weighted_time_ratio", positive=True), "speedup"),
            "workload_weights": weights, "n_workloads": len(workloads), "n_row_groups": len(groups),
            "covered_union_us": covered, "total_site_union_us": total_site_union_us,
            "total_site_union_unbounded": total_site_union_us is None, "coverage_ratio": coverage,
            "coverage_ok": coverage >= min_coverage, "slowdown_violations": violations,
            "n_slowdown_violations": len(violations), "slowdown_guard_ok": not violations,
            "worst_slowdown_ratio": max(ratios.values(), default=None)}


def _fingerprint_json(value: object) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("fingerprint values must be finite JSON data") from exc


def normalize_dependency_fingerprint(fp: dict) -> dict:
    """Extract the required operating-point dependencies for transfer calibration."""
    if not isinstance(fp, dict):
        raise ValueError("dependency fingerprint must be an object")
    normalized = {}
    for key in DEPENDENCY_FP_KEYS:
        value = fp.get(key)
        if value is None or (isinstance(value, str) and not value.strip()) or (
            isinstance(value, (list, tuple, dict)) and not value
        ):
            raise ValueError(f"dependency fingerprint requires {key}")
        normalized[key] = value
    return json.loads(_fingerprint_json(normalized))


def fingerprint_sha256(fp: dict) -> str:
    """Hash the normalized dependencies as canonical JSON."""
    return hashlib.sha256(_fingerprint_json(normalize_dependency_fingerprint(fp)).encode()).hexdigest()


def compute_transfer_factor(observed_e2e_gain: float, predicted_ideal_gain: float) -> float:
    """Measure how much of a predicted serving gain transferred to end-to-end execution."""
    observed = _finite(observed_e2e_gain, "observed_e2e_gain")
    predicted = _finite(predicted_ideal_gain, "predicted_ideal_gain", positive=True)
    return _finite(observed / predicted, "transfer_factor")


def resolve_transfer_factor(
    current_fingerprint: dict, observations: list[dict], *,
    default_uncalibrated: float = 1.0, require_confirming_observation: bool = True,
) -> dict:
    """Calibrate against matching observations in oldest-to-newest input order."""
    current = normalize_dependency_fingerprint(current_fingerprint)
    default = _finite(default_uncalibrated, "default_uncalibrated")
    if not isinstance(observations, list) or type(require_confirming_observation) is not bool:
        raise ValueError("observations must be a list and require_confirming_observation a boolean")
    matched, invalidated = [], []
    for observation in observations:
        if not isinstance(observation, dict):
            raise ValueError("transfer observation must be an object")
        previous = normalize_dependency_fingerprint(observation.get("fingerprint"))
        factor = _finite(observation.get("transfer_factor"), "transfer_factor")
        confirmed = observation.get("confirmed", True)
        label = observation.get("label")
        if type(confirmed) is not bool or (label is not None and not isinstance(label, str)):
            raise ValueError("observation requires boolean confirmed and an optional string label")
        record = {"fingerprint": previous, "transfer_factor": factor, "confirmed": confirmed,
                  "label": label}
        changed = [key for key in DEPENDENCY_FP_KEYS
                   if _fingerprint_json(previous[key]) != _fingerprint_json(current[key])]
        if changed:
            invalidated.append({**record, "changed_keys": changed})
        elif confirmed or not require_confirming_observation:
            matched.append(record)
    status = ("CALIBRATED" if matched else "UNVALIDATED_FINGERPRINT_CHANGED" if invalidated
              else "UNVALIDATED_NO_OBSERVATION")
    factor = statistics.median([obs["transfer_factor"] for obs in matched]) if matched else default
    return {"transfer_factor": _finite(factor, "median transfer_factor"), "calibrated": bool(matched),
            "status": status, "fingerprint": current, "fingerprint_sha256": fingerprint_sha256(current),
            "n_matching_observations": len(matched), "latest_observation": matched[-1] if matched else None,
            "invalidated_observations": invalidated}


def _serving_gain(site_fraction: float, time_ratio: float) -> float:
    # Algebraically equivalent to 1 / (1 - f * (1 - ratio)) - 1.
    saved = site_fraction * (1.0 - time_ratio)
    denom = _finite((1.0 - site_fraction) + site_fraction * time_ratio,
                    "serving gain denominator", positive=True)
    return _finite(saved / denom, "serving gain")


def score_integration_tax_objective(spec: dict) -> dict:
    """Evaluate the Assay integration-tax objective and hash its deterministic receipt."""
    if not isinstance(spec, dict):
        raise ValueError("Assay tax spec must be an object")
    site_id = spec.get("site_id")
    if not isinstance(site_id, str) or not site_id.strip():
        raise ValueError("site_id must be a non-empty string")
    ablation = spec.get("null_ablation")
    if not isinstance(ablation, dict):
        raise ValueError("null_ablation must be an object")
    null_site = compute_null_site_potential(ablation.get("t_base_tok_s"), ablation.get("t_null_tok_s"))
    wrapper = {"tax_ratio": 1.0, "measured": False}
    if "wrapper_tax" in spec:
        timings = spec["wrapper_tax"]
        if not isinstance(timings, dict):
            raise ValueError("wrapper_tax must be an object")
        wrapper = {**compute_wrapper_integration_tax(timings.get("baseline_us"),
                                                     timings.get("wrapped_baseline_us")),
                   "measured": True}
    total = spec.get("total_site_union_us")
    if "site_intervals" in spec:
        if total is not None:
            raise ValueError("provide either total_site_union_us or site_intervals")
        events = spec["site_intervals"]
        if not isinstance(events, list):
            raise ValueError("site_intervals must be a list")
        total = compute_union_time_intervals([
            {"start_us": event[0], "end_us": event[1]}
            if isinstance(event, (list, tuple)) and len(event) == 2 else event
            for event in events
        ])["union_us"]
    speedup = compute_profile_weighted_speedup(
        spec.get("workloads"), total_site_union_us=total,
        min_coverage=spec.get("min_coverage", ASSAY_MIN_SITE_COVERAGE),
        max_slowdown_ratio=spec.get("max_slowdown_ratio", ASSAY_MAX_SLOWDOWN_RATIO))
    require_calibrated = spec.get("require_calibrated_transfer", False)
    if type(require_calibrated) is not bool:
        raise ValueError("require_calibrated_transfer must be a boolean")
    transfer = resolve_transfer_factor(spec.get("dependency_fingerprint"),
                                       spec.get("transfer_observations", []))
    fraction = null_site["time_fraction"]
    raw_ratio = speedup["weighted_time_ratio"]
    net_ratio = _finite(raw_ratio * wrapper["tax_ratio"], "time ratio after tax", positive=True)
    effective_speedup = _finite(1.0 / net_ratio, "effective_speedup_after_tax")
    ideal = _serving_gain(fraction, raw_ratio)
    adjusted = _serving_gain(fraction, net_ratio)
    reachable = _finite(transfer["transfer_factor"] * adjusted, "reachable_serving_gain")
    if not speedup["slowdown_guard_ok"]:
        verdict = "REJECT_SLOWDOWN_GUARD"
    elif null_site["non_positive_potential"] or adjusted <= 0.0:
        verdict = "REJECT_TAX_SWAMPED"
    elif not speedup["coverage_ok"]:
        verdict = "HOLD_COVERAGE"
    elif require_calibrated and not transfer["calibrated"]:
        verdict = "HOLD_STALE_TRANSFER"
    else:
        verdict = "PASS"
    return self_hash({"schema": ASSAY_TAX_SCHEMA, "site_id": site_id, "null_site": null_site,
                      "wrapper_tax": wrapper, "wrapper_tax_measured": wrapper["measured"],
                      "speedup": speedup, "transfer": transfer, "verdict": verdict,
                      "admissible": verdict == "PASS", "ideal_serving_gain": ideal,
                      "effective_speedup_after_tax": effective_speedup,
                      "tax_adjusted_serving_gain": adjusted, "reachable_serving_gain": reachable,
                      "tax_drag_pct": _finite((ideal - adjusted) * 100.0, "tax_drag_pct")})


def _score(budget: dict | None, cand: dict, b_sust: float | None) -> tuple[str, list[str]]:
    basis = cand.get("target_effect_basis") or cand.get("basis")
    if not _is_number(cand.get("target_effect_pct")) or not basis:
        return "HARD_REJECT_MISSING_TARGET_EFFECT", []
    lever, notes = str(cand.get("lever", "")).upper(), []
    if cand.get("compile_error"):
        return "HARD_REJECT_COMPILE_OR_LINK", notes
    if lever == "G2" and "resources_after" in cand:
        res = check_g2_resources(cand.get("resources_before", {}), cand["resources_after"])
        if res["hard"]:
            return res["status"], notes
        if res["status"] != "PASS":
            notes.append(res["status"])
    if cand.get("dispatch_count") == 0 or cand.get("copy_bytes") == 0:
        return "HARD_PRUNE_G1_ALREADY_ELIDED", notes
    # A budget that failed reconciliation or thermals is not a profile.
    budget = budget if budget and budget.get("valid") else None
    if lever in THROUGHPUT_REWRITES and cand.get("achieved_gbps") is not None:
        ceiling = b_sust or (budget or {}).get("read_sum_gbps")
        if ceiling is None and lever == "G2":
            ceiling = MI210["conservative"]
        if ceiling is None:
            notes.append("RULE1_SKIPPED_NO_CPU_CEILING")
        elif cand["achieved_gbps"] >= 0.85 * ceiling:
            return "HARD_PRUNE_HBM_SATURATED", notes
    if cand.get("is_bugfix") or (lever == "G5" and cand.get("graph_unblock")):
        return "PASS", notes
    chain_us = None
    if budget:
        chain_us = cand.get("chain_time_us")
        names = cand.get("chain_kernels")
        if chain_us is None and names:
            times = {k["name"]: k["time_us"] for k in budget["kernels"]}
            if all(n in times for n in names):  # a partial chain would understate share
                chain_us = sum(times[n] for n in names)
    if chain_us is None:
        return "PASS_NO_PROFILE", notes
    share = (chain_us + cand.get("host_bubble_us", 0.0)) / budget["t_wall_us"] * 100.0
    notes.append(f"chain_share_pct={share:.3f}")
    if share < 1.0:
        return "HARD_PRUNE_SHARE_FLOOR", notes
    return ("LOW_PRIORITY_STACK_ONLY" if share < 2.0 else "PASS"), notes


def score_candidates(gap_budget: dict | None, candidates: list[dict],
                     b_sust_override: float | None = None) -> list[dict]:
    out = []
    for cand in candidates:
        status, notes = _score(gap_budget, cand, b_sust_override)
        hard = status.startswith("HARD_")
        extra = {}
        if "assay_tax" in cand:
            assay = score_integration_tax_objective(cand["assay_tax"])
            extra["assay_tax_result"] = assay
            if not hard and assay["verdict"].startswith("REJECT_"):
                status, hard = assay["verdict"], True
        out.append({"id": cand.get("id"), "lever": cand.get("lever"), "status": status,
                    "hard_pruned": hard, "notes": notes,
                    "advisory_status": None if hard else "ADVISORY_ONLY", **extra})
    return out


def check_gpu_thermal(hbm_temp_c: float | None, start_max_c: float = 72.0,
                      void_c: float = 90.0, allow_missing: bool = False) -> dict:
    if hbm_temp_c is None:
        status, ok = "MISSING_THERMAL", allow_missing
    elif not _is_number(hbm_temp_c) or hbm_temp_c >= void_c:
        status, ok = "VOID_THERMAL", False
    elif hbm_temp_c > start_max_c:
        status, ok = "WARN_WARM_START", True
    else:
        status, ok = "OK", True
    return {"ok": ok, "status": status, "hbm_temp_c": hbm_temp_c,
            "warning": status if ok and status != "OK" else None}


def detect_fallback_kernels(rocprof_csv: Path, share_floor_pct: float = 1.0) -> dict:
    durations = {}
    with Path(rocprof_csv).open(newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["Kernel_Name"]
            duration = (float(row["Duration_Ns"]) if "Duration_Ns" in row else
                        float(row["End_Timestamp"]) - float(row["Start_Timestamp"]))
            if not math.isfinite(duration) or duration < 0:
                raise ValueError("invalid kernel duration")
            durations[name] = durations.get(name, 0) + duration
    total = sum(durations.values())
    flagged = [{"name": name, "duration_ns": duration, "share_pct": duration / total * 100}
               for name, duration in sorted(durations.items()) if total
               and re.search(r"oracle|generic|fallback|dense_fallback", name, re.I)
               and duration / total * 100 > share_floor_pct]
    return {"flagged": flagged, "has_fallback": bool(flagged)}


def check_graph_reuse(base_reuses: int, cand_reuses: int, max_drop_pct: float = 5.0,
                      work_saved_pct: float = 0.0) -> dict:
    if min(base_reuses, cand_reuses) < 0:
        raise ValueError("reuse counts must be non-negative")
    drop = max(0.0, (base_reuses - cand_reuses) / base_reuses * 100) if base_reuses else 0.0
    ok = drop <= max_drop_pct or work_saved_pct >= drop
    return {"ok": ok, "drop_pct": drop,
            "status": "OK" if ok else "DF2-CONFIDENCE-TRUNC"}


def reconcile_critical_path(wall_us: float, stages: list[dict],
                            max_recon_pct: float = 15.0) -> dict:
    if not _is_number(wall_us) or wall_us <= 0:
        raise ValueError("wall_us must be finite and positive")
    intervals = []
    for stage in stages:
        start, end = stage["start_us"], stage["end_us"]
        if not (_is_number(start) and _is_number(end)) or start < 0 or end < start:
            raise ValueError("invalid stage interval")
        intervals.append((start, end))
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    union = sum(end - start for start, end in merged)
    err = abs(union - wall_us) / wall_us * 100
    ok = err <= max_recon_pct
    return {"ok": ok, "valid": ok, "critical_path_us": union,
            "summed_busy_us": sum(end - start for start, end in intervals),
            "reconciliation_err_pct": err, "merged_intervals": merged}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lane", choices=["gpu", "cpu"])
    ap.add_argument("--s1-audit-dir", type=Path, help="s1-q4-fuse GPU audit directory")
    ap.add_argument("--q38p-receipt", type=Path, help="Q38P CPU pathrow receipt")
    ap.add_argument("--mode", choices=["plain", "mtp"], default="plain")
    ap.add_argument("--rocprofv3-csv", type=Path, help="rocprofv3 kernel_trace.csv")
    ap.add_argument("--wall-bench-json", type=Path, help="Graph-ON llama-bench JSON")
    ap.add_argument("--timing", type=Path,
                    help="gpu: Graph-ON step timing JSON; cpu: node-profile JSON")
    ap.add_argument("--attribution", type=Path)
    ap.add_argument("--prompt-tokens", type=int)
    ap.add_argument("--resources", type=Path)
    ap.add_argument("--bw-floor-us", type=float)
    ap.add_argument("--read-sum-gbps", type=float)
    ap.add_argument("--peak-dimm-c", type=float)
    ap.add_argument("--hbm-temp-c", type=float)
    ap.add_argument("--allow-missing-thermal", action="store_true",
                    help="allow replay without a recorded temperature")
    ap.add_argument("--candidates", type=Path)
    ap.add_argument("--b-sust", type=float)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--assay-tax-spec", type=Path, help="evaluate an Assay integration-tax spec JSON")
    a = ap.parse_args(argv)
    if a.assay_tax_spec:
        try:
            result = score_integration_tax_objective(json.loads(a.assay_tax_spec.read_text()))
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        return _write_result(result, a.out, result["admissible"])
    real = a.s1_audit_dir or a.q38p_receipt
    if a.s1_audit_dir and a.q38p_receipt:
        ap.error("--s1-audit-dir and --q38p-receipt are exclusive")
    dual = a.rocprofv3_csv or a.wall_bench_json
    if dual:
        if not (a.rocprofv3_csv and a.wall_bench_json):
            ap.error("--rocprofv3-csv and --wall-bench-json go together")
        if a.lane != "gpu":
            ap.error("the rocprofv3 dual capture needs --lane gpu")
        if real or a.timing or a.attribution or a.resources:
            ap.error("the rocprofv3 dual capture takes no other capture inputs")
        if a.bw_floor_us is None:
            ap.error("--bw-floor-us is required (see m_step --gguf)")
    if real:
        if a.timing or a.attribution:
            ap.error("--timing/--attribution cannot be combined with a real-capture adapter")
        if a.lane and a.lane != ("gpu" if a.s1_audit_dir else "cpu"):
            ap.error("--lane contradicts the capture")
    elif not dual and not (a.lane and a.timing):
        ap.error("--lane and --timing are required")
    if dual:
        result = load_rocprofv3_dual_capture(a.rocprofv3_csv, a.wall_bench_json, a.bw_floor_us,
                                             a.b_sust or MI210["conservative"])
    elif a.s1_audit_dir:
        if a.bw_floor_us is None:
            ap.error("--bw-floor-us is required (see m_step --gguf)")
        cap = load_s1_gpu_profile(a.s1_audit_dir, a.resources)
        result = reduce_gpu(cap["timing"], cap["families"], cap["resources"], a.bw_floor_us)
        result = self_hash({**result, "provenance": cap["meta"]})
    elif a.q38p_receipt:
        cap = load_q38p_cpu_profile(a.q38p_receipt, a.mode)
        result = reduce_cpu(cap["profile"], a.read_sum_gbps or cap["read_sum_gbps"],
                            a.peak_dimm_c, a.allow_missing_thermal)
        result = self_hash({**result, "provenance": cap["meta"]})
    elif a.lane == "gpu":
        timing = json.loads(a.timing.read_text())
        if not a.attribution:
            ap.error("--attribution is required for the gpu lane")
        resources = json.loads(a.resources.read_text()) if a.resources else None
        result = reduce_gpu(timing, load_attribution(a.attribution, a.prompt_tokens),
                            resources, a.bw_floor_us)
    else:
        timing = json.loads(a.timing.read_text())
        if a.read_sum_gbps is None:
            ap.error("--read-sum-gbps is required for the cpu lane")
        result = reduce_cpu(timing, a.read_sum_gbps, a.peak_dimm_c)
    if a.lane == "gpu" or a.s1_audit_dir:
        # Preserve the historical file-only dual-capture replay interface.
        thermal = check_gpu_thermal(a.hbm_temp_c, allow_missing=bool(
            a.allow_missing_thermal or a.s1_audit_dir or dual))
        result = self_hash({**result, "thermal": thermal,
                            "valid": result["valid"] and thermal["ok"]})
    if a.candidates:
        scores = score_candidates(result, json.loads(a.candidates.read_text()), a.b_sust)
        result = self_hash({**result, "candidate_scores": scores})
    return _write_result(result, a.out, result["valid"])


def _write_result(result: dict, out: Path | None, ok: bool) -> int:
    text = json.dumps(result, indent=2)
    if out:
        out.write_text(text + "\n")
    print(text)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
