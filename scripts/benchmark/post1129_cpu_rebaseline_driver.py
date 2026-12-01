#!/usr/bin/env python3
"""POST1129-CPU-REBASELINE driver: E22 (DDR5-5600) CPU re-baseline plan/launcher.

Arms: 96T local first-touch, 96T numactl --interleave=all, 48T half, 24T quarter.
Live runs require WINDOW_CONFIRMED=1 and a passing preflight_membw.sh. --dry-run is synthetic.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

EXPERIMENT = "E22-cpu-membw-ddr5-5600-20261129"
PREFLIGHT = "/workspace/scripts/session/preflight_membw.sh"
MIN_SOCKET_GBS = 420.0
MAX_DIMM_C = 80.0
MODELS = {
    "Q38FN": "UD-IQ4_XS",
    "Qwen3.6-35B-A3B": "Q8_0",
    "Qwen3-VL-30B": "default",
}
ARMS = {
    "96T-local": {"threads": 96, "cpus": "0-95", "prefix": []},
    "96T-interleave": {"threads": 96, "cpus": "0-95", "prefix": ["numactl", "--interleave=all"]},
    "48T-half": {"threads": 48, "cpus": "48-95", "prefix": []},
    "24T-quarter": {"threads": 24, "cpus": "48-71", "prefix": []},
}
DEPTHS = (0, 1024, 8192, 32768)
NOHUGEPAGE = ("0", "1")
OUT_DEFAULT = Path(__file__).resolve().parents[2] / "data/c26-campaign-20261130/POST1129-CPU-REBASELINE-PREP.json"


def build_matrix() -> list[dict]:
    rows = []
    for m, q in MODELS.items():
        for arm, a in ARMS.items():
            for nh in NOHUGEPAGE:
                rows.append({"model": m, "quant": q, "arm": arm, "threads": a["threads"],
                             "GGML_NOHUGEPAGE_PROCESS": nh,
                             "depths": list(DEPTHS) if arm != "24T-quarter" else [0, 8192],
                             "abba_pairs": 3})
    return rows


def command_for(row: dict, bench: str, model_path: str) -> list[str]:
    a = ARMS[row["arm"]]
    return ["env", f"GGML_NOHUGEPAGE_PROCESS={row['GGML_NOHUGEPAGE_PROCESS']}", *a["prefix"],
            "taskset", "-c", a["cpus"], bench, "-m", model_path, "-t", str(a["threads"]),
            "-p", "512", "-n", "128", "-d", ",".join(map(str, row["depths"]))]


def check_live_guard(environ=os.environ) -> None:
    if environ.get("WINDOW_CONFIRMED") != "1":
        raise SystemExit("REFUSED: live execution requires WINDOW_CONFIRMED=1")


def preflight(dry_run: bool) -> dict:
    if dry_run:
        return {"ok": True, "synthetic": True, "socket_gbs": 485.0, "max_dimm_c": 62.0}
    r = subprocess.run(["bash", PREFLIGHT], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"preflight_membw.sh failed (<{MIN_SOCKET_GBS} GB/s or thermal): {r.stderr[-300:]}")
    return {"ok": True, "synthetic": False}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--bench", default="/workspace/repos/epyc-llama/build/bin/llama-bench")
    ap.add_argument("--model-path", action="append", default=[], help="MODEL=PATH")
    args = ap.parse_args(argv)
    if not args.dry_run:
        check_live_guard()
    pf = preflight(args.dry_run)
    paths = dict(s.split("=", 1) for s in args.model_path)
    matrix = build_matrix()
    for r in matrix:
        r["command"] = command_for(r, args.bench, paths.get(r["model"], f"<{r['model']}.gguf>"))
    report = {
        "id": "POST1129-CPU-REBASELINE-PREP", "experiment": EXPERIMENT, "dry_run": args.dry_run,
        "preflight": pf, "preflight_script": PREFLIGHT, "preflight_script_exists": os.path.exists(PREFLIGHT),
        "gates": {"min_socket_gbs": MIN_SOCKET_GBS, "max_dimm_c": MAX_DIMM_C, "nohugepage_gain_keep_pct": 1.5,
                  "repeat_spread_pct": 2.0, "window_confirmed_required": True},
        "arms": list(ARMS), "models": MODELS, "n_rows": len(matrix), "matrix": matrix,
        "live_executed": False,
    }
    if args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"dry-run OK: {len(matrix)} rows -> {args.out}")
        return 0
    print("live matrix validated; execution of rows is left to the operator window runner", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
