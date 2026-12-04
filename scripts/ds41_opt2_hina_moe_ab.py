#!/usr/bin/env python3
"""OPT-2 A/B: GGML_CPU_HINA_MOE=0 (stock) vs =1 (HiNa-MoE NUMA-local row dispatch).

The lever only fires on the batch-1 MUL_MAT_ID B3-k slab path (MoE decode, GGML_MMID_SLAB
default on, GGML_IQK off), so the primary metric is tg (decode t/s); pp is reported only as
a no-regression guard. Trials are interleaved (0,1,0,1,...) on 48 threads pinned to NUMA
nodes 2+3 (cores 48-95). Mode 1 is verified live by the "HiNa-MoE: active" log line, which
llama-bench only emits with -v (logs go to stderr; the JSON on stdout is unaffected).

  --dry-run    print the commands without running anything.
  --check      also set GGML_CPU_HINA_MOE_CHECK=1 (exact-once row coverage assert; slower).
"""
import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import time

BANNER = "HiNa-MoE: active"


def run(cmd, dry, env=None):
    print("+", " ".join(shlex.quote(c) for c in cmd), flush=True)
    if dry:
        return None
    return subprocess.run(cmd, env=env, capture_output=True, text=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--bench", default="/mnt/raid0/llm/llama-worktrees/cpu-v12-hina-moe-20261204/build/bin/llama-bench")
    p.add_argument("--model", default="")
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--cores", default="48-95", help="NUMA nodes 2+3 physical cores")
    p.add_argument("--membind", default="2,3")
    p.add_argument("--n-prompt", type=int, default=0, help="0 = decode only (where OPT-2 applies)")
    p.add_argument("--n-gen", type=int, default=128)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--trials", type=int, default=4, help="interleaved trials per mode")
    p.add_argument("--pin", action="store_true", help="also set GGML_CPU_HINA_MOE_PIN=1 in mode 1")
    p.add_argument("--check", action="store_true", help="also set GGML_CPU_HINA_MOE_CHECK=1 in mode 1")
    p.add_argument("--out", default="")
    p.add_argument("extra", nargs="*", help="extra llama-bench args after --")
    a = p.parse_args()
    if not a.model and not a.dry_run:
        p.error("--model is required")

    cmd = ["numactl", f"--physcpubind={a.cores}", f"--membind={a.membind}",
           a.bench, "-m", a.model or "<MODEL.gguf>", "-t", str(a.threads), "-p", str(a.n_prompt),
           "-n", str(a.n_gen), "-r", str(a.reps), "-o", "json", "-v"] + a.extra
    tps = {0: {"pp": [], "tg": []}, 1: {"pp": [], "tg": []}}
    for t in range(a.trials):
        for mode in (0, 1):
            env = dict(os.environ, GGML_CPU_HINA_MOE=str(mode), HIP_VISIBLE_DEVICES="-1")
            env.pop("GGML_IQK", None)  # IQK intercepts MUL_MAT_ID before the HiNa path
            if mode == 1 and a.pin:
                env["GGML_CPU_HINA_MOE_PIN"] = "1"
            if mode == 1 and a.check:
                env["GGML_CPU_HINA_MOE_CHECK"] = "1"
            print(f"# trial {t} GGML_CPU_HINA_MOE={mode}")
            r = run(cmd, a.dry_run, env=env)
            if r is None:
                continue
            if r.returncode:
                sys.exit(f"mode={mode} failed:\n{r.stderr[-2000:]}")
            if (BANNER in r.stderr) != (mode == 1):
                sys.exit(f"mode={mode}: HiNa banner {'missing' if mode else 'unexpected'} "
                         "-- wrong binary, single-node pool, or fail-closed (fragmented/move_pages)?")
            for row in json.loads(r.stdout):
                tps[mode]["pp" if row["n_prompt"] else "tg"].append(row["avg_ts"])
    if a.dry_run:
        return 0

    summary = {}
    for kind in ("pp", "tg"):
        b, c = tps[0][kind], tps[1][kind]
        if b and c:
            mb, mc = statistics.median(b), statistics.median(c)
            summary[kind] = {"hina0_median": mb, "hina1_median": mc, "n": len(b),
                             "hina0_stdev": statistics.pstdev(b), "hina1_stdev": statistics.pstdev(c),
                             "delta_pct": 100.0 * (mc / mb - 1.0)}
    out = json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "args": vars(a),
                      "raw": tps, "summary": summary}, indent=2)
    print(out)
    if a.out:
        with open(a.out, "w") as f:
            f.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
