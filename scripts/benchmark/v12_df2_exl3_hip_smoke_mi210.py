#!/usr/bin/env python3
"""V12 DF2-EXL3 HIP parity smoke on MI210 (fail-closed).

Runs build-hip-exl3/bin/test-exl3-hip-parity (CPU vs ROCm0, EXL3_4/EXL3M_4, MUL_MAT/MUL_MAT_ID)
under: region-lock run --slot mi210-run --pin --gpu-quiet exclusive -- nice -n 19 taskset -c 16-23
and writes data/c26-campaign-20261130/V12-DF2-EXL3-HIP-PARITY-MI210.json.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REGION_LOCK = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock"
WORKTREE = Path("/mnt/raid0/llm/worktrees-cow/worktrees/s1-df2-exl3-20261204")
BINARY = WORKTREE / "build-hip-exl3/bin/test-exl3-hip-parity"
COMMIT = "eb407b30a"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/c26-campaign-20261130/V12-DF2-EXL3-HIP-PARITY-MI210.json"
PIN = ["nice", "-n", "19", "taskset", "-c", "16-23"]
LOCK = [REGION_LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive", "--"]
EXPECTED_CASES = 16
LINE = re.compile(r"^(\S+)\s+(MUL_MAT(?:_ID)?)\s+M=(\d+)\s+max_abs=(\S+)\s+rel_l2=(\S+)\s+(PASS|FAIL)$")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    cmd = PIN + [str(BINARY)]
    if args.dry_run:
        print("would run:", " ".join(LOCK + [sys.executable, __file__, "--inner"]))
        print("inner cmd:", " ".join(cmd), "| binary exists:", BINARY.exists())
        print("output:", OUT)
        return 0 if BINARY.exists() else 1
    if not args.inner:
        os.execv(REGION_LOCK, LOCK + [sys.executable, __file__, "--inner"])
    env = dict(os.environ, HIP_VISIBLE_DEVICES="0")
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    cases = []
    for ln in p.stdout.splitlines():
        m = LINE.match(ln.strip())
        if m:
            cases.append({"type": m[1], "op": m[2], "M": int(m[3]), "max_abs": float(m[4]),
                          "rel_l2": float(m[5]), "pass": m[6] == "PASS"})
    ok = (p.returncode == 0 and len(cases) == EXPECTED_CASES and all(c["pass"] for c in cases)
          and "SUMMARY" in p.stdout and p.stdout.rstrip().endswith("PASS"))
    result = {"id": "V12-DF2-EXL3-HIP-PARITY-MI210", "commit": COMMIT, "branch": "s1-df2-exl3-20261204",
              "timestamp": datetime.now(timezone.utc).isoformat(), "command": LOCK + cmd,
              "threshold_rel_l2": 3e-3, "rc": p.returncode, "cases": cases,
              "stdout": p.stdout, "stderr": p.stderr[-20000:], "status": "PASS" if ok else "FAIL"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(result["status"], OUT)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
