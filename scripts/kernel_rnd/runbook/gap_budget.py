"""Non-overlapping wall-time gap budget and the Stage-2 calibrated skip/prune rules."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import subprocess
from pathlib import Path

from . import self_hash
from .m_step import MI210

SCHEMA = "epyc.runbook.gap_budget.v1"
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
        out.append({"id": cand.get("id"), "lever": cand.get("lever"), "status": status,
                    "hard_pruned": hard, "notes": notes,
                    "advisory_status": None if hard else "ADVISORY_ONLY"})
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
    a = ap.parse_args(argv)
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
    text = json.dumps(result, indent=2)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
