#!/usr/bin/env python3
"""Top-20 staged levers runner: AP-72, EV-16, CF-3c, DCP-6, TD-33, BEP-2.

--dry-run: offline synthetic fixtures, no network/GPU/inference, exit 0.
Live mode requires WINDOW_CONFIRMED=1 (else rc=2) and consumes a measurements
JSON ({lever: {metric: value}}) produced by the live window; verdicts are
computed against each box's declared threshold.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "c26-campaign-20261130"
READY_JSON = DATA / "TOP20-STAGED-LEVERS-READY-PREP.json"
SELF = "scripts/benchmark/top20_staged_levers_runner.py"

# metric -> (op, bound); ops: ge, le, eq
LEVERS = {
    "AP-72": {
        "receipt": "AP72-SPEED-CEILINGS-C27R5-SYNC.json", "bucket": "Live-Stack-Required",
        "desc": "C27-r5/E22 speed-ceiling table vs measured paired decode tps",
        "thresholds": {"measured_over_ceiling_max": ("le", 1.05), "measured_over_ceiling_min": ("ge", 0.50),
                       "models_covered": ("ge", 8)},
        "fixture": {"measured_over_ceiling_max": 0.97, "measured_over_ceiling_min": 0.71, "models_covered": 8},
    },
    "EV-16": {
        "receipt": "EV16-JUDGE-VALIDITY-GATE.json", "bucket": "Live-Stack-Required",
        "desc": "judge validity gate on live judge outputs (balanced accuracy, parse validity)",
        "thresholds": {"balanced_accuracy": ("ge", 0.80), "valid_parse_rate": ("ge", 0.95)},
        "fixture": {"balanced_accuracy": 0.88, "valid_parse_rate": 0.99},
    },
    "CF-3c": {
        "receipt": "CF3C-COMPACTION-TELEMETRY-SINK.json", "bucket": "Live-Stack-Required",
        "desc": "CompactionQualityMonitor on real telemetry (detection vs false alarm)",
        "thresholds": {"degradation_detect_rate": ("ge", 0.80), "false_alarm_rate": ("le", 0.10),
                       "telemetry_rows": ("ge", 50)},
        "fixture": {"degradation_detect_rate": 0.9, "false_alarm_rate": 0.04, "telemetry_rows": 120},
    },
    "DCP-6": {
        "receipt": "DCP6-SEED-TELEMETRY-PREP.json", "bucket": "Live-Stack-Required",
        "desc": "budget-bounded pre-assembly vs reactive discovery on delegation-heavy workload",
        "thresholds": {"prefill_token_delta_pct": ("le", 0.0), "latency_delta_pct": ("le", 0.0),
                       "quality_delta": ("ge", 0.0), "hallucinated_file_ref_delta": ("le", 0),
                       "contamination_failures": ("le", 0)},
        "fixture": {"prefill_token_delta_pct": -22.0, "latency_delta_pct": -9.5, "quality_delta": 0.01,
                    "hallucinated_file_ref_delta": 0, "contamination_failures": 0},
    },
    "TD-33": {
        "receipt": "CM5-HANDLES-AND-TD33-AFFINITY.json", "bucket": "Live-Stack-Required",
        "desc": "cache_affinity_bonus + session stickiness: cache-hit lift without quality loss",
        "thresholds": {"cache_hit_lift_pct": ("ge", 0.0), "role_switch_rate": ("le", 0.15),
                       "quality_delta": ("ge", -0.005)},
        "fixture": {"cache_hit_lift_pct": 12.0, "role_switch_rate": 0.08, "quality_delta": 0.0},
    },
    "BEP-2": {
        "receipt": "BEP2-DCP6-GATES-NONINF.json", "bucket": "CPU-24T-Node",
        "desc": "CPU latency A/B: batch-edit mode vs interleaved legacy structured patchset",
        "thresholds": {"latency_ratio_batch_over_legacy": ("le", 1.0), "success_rate_delta": ("ge", 0.0)},
        "fixture": {"latency_ratio_batch_over_legacy": 0.81, "success_rate_delta": 0.0},
    },
}
ORDER = list(LEVERS)
PIN = "nice -n 19 taskset -c 84-87"


def _cmp(op: str, value: float, bound: float) -> bool:
    return {"ge": value >= bound, "le": value <= bound, "eq": value == bound}[op]


def verdict(lever: str, metrics: dict) -> dict:
    checks, ok = {}, True
    for name, (op, bound) in LEVERS[lever]["thresholds"].items():
        v = metrics.get(name)
        passed = isinstance(v, (int, float)) and not isinstance(v, bool) and _cmp(op, v, bound)
        checks[name] = {"value": v, "op": op, "bound": bound, "pass": passed}
        ok = ok and passed
    return {"lever": lever, "verdict": "PASS" if ok else "FAIL", "checks": checks}


def prerequisites(lever: str) -> dict:
    p = DATA / LEVERS[lever]["receipt"]
    return {"receipt": str(p), "present": p.is_file()}


def command(lever: str) -> str:
    return (f"WINDOW_CONFIRMED=1 {PIN} python3 {SELF} --lever {lever} "
            f"--measurements <window-measurements.json> --out <verdict.json>")


def select(lever: str) -> list[str]:
    return ORDER if lever == "all" else [lever]


def build_ready_prep() -> dict:
    return {
        "schema": "epyc.top20_staged_levers_ready_prep.v1",
        "runner": SELF,
        "dry_run_command": f"{PIN} python3 {SELF} --lever all --dry-run",
        "live_gate": "WINDOW_CONFIRMED=1 required; rc=2 otherwise",
        "skipped": ["GPU-27B-SKINNY-SPLITK-DETERMINISM-1 (touches mmq-q8-skinny.cu; parallel kernel session)"],
        "boxes": [
            {"box_id": lv, "bucket": LEVERS[lv]["bucket"], "description": LEVERS[lv]["desc"],
             "receipt": LEVERS[lv]["receipt"], "prerequisites": prerequisites(lv),
             "thresholds": {k: {"op": o, "bound": b} for k, (o, b) in LEVERS[lv]["thresholds"].items()},
             "ready_to_run_command": command(lv), "status": "READY-TO-RUN"}
            for lv in ORDER
        ],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lever", default="all", choices=[*ORDER, "all"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--measurements", help="JSON {lever: {metric: value}} from the live window")
    ap.add_argument("--out", help="write result JSON here")
    ap.add_argument("--emit-ready-prep", action="store_true", help=f"write {READY_JSON}")
    a = ap.parse_args(argv)

    if a.emit_ready_prep:
        READY_JSON.write_text(json.dumps(build_ready_prep(), indent=2) + "\n")
        print(f"wrote {READY_JSON}")
        return 0
    levers = select(a.lever)
    if a.dry_run:
        res = [{**verdict(lv, LEVERS[lv]["fixture"]), "prereq": prerequisites(lv), "mode": "dry-run"} for lv in levers]
        rc = 0
    else:
        if os.environ.get("WINDOW_CONFIRMED") != "1":
            print("refusing live run: WINDOW_CONFIRMED=1 not set", file=sys.stderr)
            return 2
        if not a.measurements:
            print("live run needs --measurements", file=sys.stderr)
            return 3
        data = json.loads(Path(a.measurements).read_text())
        res = []
        for lv in levers:
            pre = prerequisites(lv)
            r = verdict(lv, data.get(lv, {}))
            if not pre["present"]:
                r["verdict"] = "FAIL"
            res.append({**r, "prereq": pre, "mode": "live"})
        rc = 0 if all(r["verdict"] == "PASS" for r in res) else 1
    out = {"schema": "epyc.top20_staged_levers_result.v1", "results": res}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({r["lever"]: r["verdict"] for r in res}))
    return rc


if __name__ == "__main__":
    sys.exit(main())
