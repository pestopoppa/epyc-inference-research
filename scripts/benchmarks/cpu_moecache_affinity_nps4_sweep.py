#!/usr/bin/env python3
"""CPU-MOECACHE-AFFINITY-AND-AVGROWS-MMID-1 offline helpers + Cool-48T NPS4 sweep planner.

Pure Python; no GPU imports; no side effects on import.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

SHORT_PROMPT_T = (16, 32, 64, 128)


def parse_cpu_mask(mask: str) -> set[int]:
    """Parse '0xff', 'ff', or range list '0-3,8,10-11' into a CPU set."""
    s = mask.strip().lower()
    if not s:
        raise ValueError("empty cpu mask")
    if s.startswith("0x") or (re.fullmatch(r"[0-9a-f]+", s) and re.search(r"[a-f]", s)):
        val = int(s, 16)
        return {i for i in range(val.bit_length()) if (val >> i) & 1}
    cpus: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            if hi < lo:
                raise ValueError(f"bad range {part!r}")
            cpus.update(range(lo, hi + 1))
        else:
            cpus.add(int(part))
    return cpus


def build_affinity_mask_plan(cpumask_hex: str, strict_cpu: bool,
                             requested_threads: int, max_threads: int = 0) -> dict:
    cpus = parse_cpu_mask(cpumask_hex)
    cap = requested_threads
    reasons = []
    if max_threads > 0 and cap > max_threads:
        cap = max_threads
        reasons.append("max_threads")
    if strict_cpu and cpus and cap > len(cpus):
        cap = len(cpus)
        reasons.append("strict_cpu_popcount")
    return {"cpus": sorted(cpus), "popcount": len(cpus), "strict_cpu": strict_cpu,
            "requested_threads": requested_threads, "max_threads": max_threads,
            "effective_threads": cap, "capped_by": reasons}


def verify_affinity_readback(expected_cpus, observed_thread_masks) -> dict:
    """observed_thread_masks: {thread_id: iterable of cpus}."""
    exp = set(expected_cpus)
    violations = []
    for tid, obs in observed_thread_masks.items():
        extra = sorted(set(obs) - exp)
        if extra or not set(obs):
            violations.append({"thread": tid, "outside": extra, "empty": not set(obs)})
    return {"pass": not violations, "violations": violations,
            "threads_checked": len(observed_thread_masks)}


def classify_speculative_batch_pool(token_is_generated: list[bool], tagged: bool = True) -> str:
    return "decode" if tagged and len(token_is_generated) > 0 and all(token_is_generated) else "batch"


def select_tiled_mmid_avg_rows(n_expert_used: int, n_tokens: int, n_expert: int,
                               tile_threshold: int) -> tuple[int, bool]:
    if n_expert <= 0:
        raise ValueError("n_expert must be > 0")
    avg = (n_expert_used * n_tokens) // n_expert
    return avg, avg >= tile_threshold


def evaluate_cross_slot_determinism_pairs(pairs: list[dict], required: int = 24) -> dict:
    """Each pair: {'divergent': bool, optional 'T', 'cost_ms'}. Gate: exactly `required` pairs, 0 divergent."""
    div = sum(1 for p in pairs if p.get("divergent"))
    table = []
    for t in SHORT_PROMPT_T:
        costs = [p["cost_ms"] for p in pairs if p.get("T") == t and "cost_ms" in p]
        table.append({"T": t, "n": len(costs),
                      "mean_cost_ms": sum(costs) / len(costs) if costs else None})
    return {"n_pairs": len(pairs), "divergent": div, "summary": f"{div}/{len(pairs)}",
            "pass": len(pairs) == required and div == 0, "short_prompt_cost": table}


def build_nps4_cold_expert_sweep_plan(total_cores: int = 48, numa_nodes: tuple[int, ...] = (2, 3),
                                      caps: tuple[int, ...] = (4, 8, 12, 16, 20, 24, 32, 48),
                                      cpu_start: int = 0, binary: str = "llama-server") -> dict:
    if total_cores <= 0:
        raise ValueError("total_cores must be > 0")
    bad = [c for c in caps if c <= 0 or c > total_cores]
    if bad:
        raise ValueError(f"caps exceed total_cores={total_cores} or non-positive: {bad}")
    if not any(c < total_cores for c in caps):
        raise ValueError("need at least one sub-total cap")
    nodes = ",".join(str(n) for n in numa_nodes)
    cpus = f"{cpu_start}-{cpu_start + total_cores - 1}"
    cmds = [{"cap": c, "cmd": (f"LLAMA_MOE_CACHE_CPU_MAX_THREADS={c} numactl --membind={nodes} "
                               f"taskset -c {cpus} {binary} -t {c}")} for c in sorted(set(caps))]
    return {"total_cores": total_cores, "numa_nodes": list(numa_nodes), "cpus": cpus, "commands": cmds}


def summarize_latency_throughput_curve(rows: list[dict], total_cores: int = 48) -> dict:
    """rows: {'cap','latency_ms','throughput_tps'}. Knee = Pareto point (cap<total) farthest from chord."""
    pts = [r for r in rows if r["cap"] < total_cores]
    if not pts:
        return {"optimal_cap": None, "pareto": []}
    front = [p for p in pts if not any(
        q is not p and q["latency_ms"] <= p["latency_ms"] and q["throughput_tps"] >= p["throughput_tps"]
        and (q["latency_ms"] < p["latency_ms"] or q["throughput_tps"] > p["throughput_tps"]) for q in pts)]
    front.sort(key=lambda p: p["latency_ms"])
    if len(front) <= 2:
        best = max(front, key=lambda p: p["throughput_tps"] / p["latency_ms"])
    else:
        (x0, y0), (x1, y1) = ((front[0]["latency_ms"], front[0]["throughput_tps"]),
                              (front[-1]["latency_ms"], front[-1]["throughput_tps"]))
        dx, dy = x1 - x0, y1 - y0

        def dist(p):
            return abs(dy * (p["latency_ms"] - x0) - dx * (p["throughput_tps"] - y0))
        best = max(front, key=dist)
    return {"optimal_cap": best["cap"], "pareto": [p["cap"] for p in front]}


def parse_cpp_test_output(text: str) -> dict:
    passed = len(re.findall(r"\b(?:PASS|OK|passed)\b", text))
    failed = len(re.findall(r"\b(?:FAIL|FAILED|ERROR)\b", text))
    return {"passed": passed, "failed": failed, "ok": failed == 0 and passed > 0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parse-cpp-test-output")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    receipt = {"schema": "cpu_moecache_affinity_v152", "out_dir": "data/s2_v152_moecache_affinity_20270102/"}
    if a.parse_cpp_test_output:
        with open(a.parse_cpp_test_output, encoding="utf-8", errors="replace") as f:
            receipt["cpp_tests"] = parse_cpp_test_output(f.read())
    if a.dry_run or not a.parse_cpp_test_output:
        receipt["sweep_plan"] = build_nps4_cold_expert_sweep_plan()
        receipt["dry_run"] = True
    json.dump(receipt, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
