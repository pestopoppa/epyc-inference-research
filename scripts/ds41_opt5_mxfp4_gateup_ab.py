#!/usr/bin/env python3
"""OPT-5 A/B: fused flat-slab MoE up+gate+clamp+SwiGLU for MXFP4 experts (DS41F #35g).

Finding (2026-12-04): MXFP4 is ALREADY covered by ggml_iqk_try_moe_up_gate_slab ->
iqk_moe_fused_up_gate_rows -> iqk_mxfp4_zmm_up_gate_rows (lockstep AVX-512 ZMM, slab_gran=4),
gated by GGML_IQK_MXFP4_FUSE_UPGATE (default ON). No new GGML_IQK_MXFP4_GATEUP_FUSE env was
added (it would duplicate that gate). The one eligibility dependency is iqk_typeA_supported_rt():
MXFP4 needs GGML_IQK_MXFP4=1 (default OFF) -- without it CPU_REPACK repacks the experts
(extra != NULL) and the whole iqk MXFP4 path, fused slab included, is bypassed.
DS41 graph (up MMID, gate MMID, clamp(up,+-L), clamp(gate,-inf,L), SWIGLU split) matches the
ops_grouped 5-node pattern in ggml_cpu_match_moe_up_gate_clamp.

Arms (both with GGML_IQK_MXFP4=1, interleaved 0,1,0,1,...):
  fuse=0  GGML_IQK_MXFP4_FUSE_UPGATE=0  (separate up/gate MMID + clamps + GLU)
  fuse=1  GGML_IQK_MXFP4_FUSE_UPGATE=1  (fused slab; verified via "[iqk] ACTIVE: fused flat-slab" type=39)
Optional third arm --with-repack-baseline runs GGML_IQK_MXFP4=0 (stock CPU_REPACK).

  --dry-run    print the commands without running anything.
"""

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import time

BANNER = "[iqk] ACTIVE: fused flat-slab MoE up+gate+clamp+SwiGLU (type=39"
DEFAULT_MODEL = "/mnt/raid0/llm/models/DeepSeek-V4.1-Flash-Q4.gguf"
DEFAULT_BENCH = (
    "/mnt/raid0/llm/llama-worktrees/cpu-v12-mxfp4-gateup-fuse-20261204/build/bin/llama-bench"
)


def run(cmd, dry, env_delta):
    envs = " ".join(f"{k}={v}" for k, v in env_delta.items())
    print("+", envs, " ".join(shlex.quote(c) for c in cmd), flush=True)
    if dry:
        return None
    return subprocess.run(cmd, env=dict(os.environ, **env_delta), capture_output=True, text=True)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--bench", default=DEFAULT_BENCH)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--cores", default="48-95", help="NUMA nodes 2+3 physical cores")
    p.add_argument("--membind", default="2,3")
    p.add_argument("--n-prompt", type=int, default=0, help="0 = decode only")
    p.add_argument("--n-gen", type=int, default=128)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--trials", type=int, default=4, help="interleaved trials per arm")
    p.add_argument("--with-repack-baseline", action="store_true")
    p.add_argument("--out", default="")
    p.add_argument("extra", nargs="*", help="extra llama-bench args after --")
    a = p.parse_args()
    if not a.dry_run and not os.path.exists(a.model):
        p.error(f"model not found: {a.model}")

    cmd = [
        "numactl",
        f"--physcpubind={a.cores}",
        f"--membind={a.membind}",
        a.bench,
        "-m",
        a.model,
        "-t",
        str(a.threads),
        "-p",
        str(a.n_prompt),
        "-n",
        str(a.n_gen),
        "-r",
        str(a.reps),
        "-o",
        "json",
    ] + a.extra
    arms = {
        "fuse0": {"GGML_IQK_MXFP4": "1", "GGML_IQK_MXFP4_FUSE_UPGATE": "0"},
        "fuse1": {"GGML_IQK_MXFP4": "1", "GGML_IQK_MXFP4_FUSE_UPGATE": "1"},
    }
    if a.with_repack_baseline:
        arms["repack"] = {"GGML_IQK_MXFP4": "0"}
    tps = {k: {"pp": [], "tg": []} for k in arms}

    for t in range(a.trials):
        for name, env_delta in arms.items():
            print(f"# trial {t} arm={name}")
            r = run(cmd, a.dry_run, env_delta)
            if r is None:
                continue
            if r.returncode:
                sys.exit(f"arm={name} failed:\n{r.stderr[-2000:]}")
            if (BANNER in r.stderr) != (name == "fuse1"):
                state = "missing" if name == "fuse1" else "unexpected"
                sys.exit(f"arm={name}: fused-slab MXFP4 banner {state} -- eligibility gap?")
            for row in json.loads(r.stdout):
                tps[name]["pp" if row["n_prompt"] else "tg"].append(row["avg_ts"])
    if a.dry_run:
        return 0

    summary = {}
    for kind in ("pp", "tg"):
        base = tps["fuse0"][kind]
        if not base:
            continue
        mb = statistics.median(base)
        summary[kind] = {}
        for name in arms:
            v = tps[name][kind]
            if v:
                m = statistics.median(v)
                summary[kind][name] = {
                    "median": m,
                    "stdev": statistics.pstdev(v),
                    "n": len(v),
                    "delta_pct_vs_fuse0": 100.0 * (m / mb - 1.0),
                }
    out = json.dumps(
        {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "args": vars(a), "raw": tps, "summary": summary},
        indent=2,
    )
    print(out)
    if a.out:
        with open(a.out, "w") as f:
            f.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
