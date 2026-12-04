#!/usr/bin/env python3
"""Paired 15-patch DS41 prefill and decode benchmark on 48T Nodes 2+3."""
import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

BENCH = Path("/mnt/raid0/llm/llama-worktrees/cpu-v12-opt13-mqa512-q8-k2tile-20261204/build-opt13-exp/bin/llama-bench")
MODEL = ("/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/"
         "DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf")
MXFP4 = "GGML_IQK_MXFP4"
GATHER = "LLAMA_DSV41_PREFILL_SPARSE_GATHER"
RADIX = "GGML_CPU_TOPK_PREFILL_RADIX"
INDEXER = "GGML_CPU_LIGHTNING_INDEXER_TILED"
INDEXER_F16 = "GGML_CPU_LIGHTNING_INDEXER_F16_TILED"
MQA = "GGML_CPU_MQA512_K2TILE"
MQA_Q8 = "GGML_CPU_MQA512_Q8_K2TILE"
SPLIT = "GGML_CPU_FA_KV_SPLIT64"
PREFETCH = "GGML_IQK_PREFETCH_NTA"
D6 = "GGML_CPU_D6_SMALL_GEMV"
SIBLING = "GGML_CPU_SIBLING_GEMV"
SKIP = "GGML_CPU_FA_SKIP_MASKED_BLOCKS"
KNOBS = (MXFP4, GATHER, RADIX, INDEXER, INDEXER_F16, MQA, MQA_Q8,
         SPLIT, PREFETCH, D6, SIBLING, SKIP)
_BASE = {key: "0" for key in KNOBS}
_BASE[MXFP4] = "1"
_PREFILL = dict(_BASE, **{GATHER: "1", RADIX: "1", INDEXER: "1", INDEXER_F16: "1"})
ARMS = (dict(_BASE), dict(_PREFILL),
        dict(_PREFILL, **{MQA: "1", MQA_Q8: "1", SPLIT: "1", PREFETCH: "4096",
                          D6: "1", SIBLING: "1"}))
ARM_NAMES = ("baseline_iqk", "prefill_opt8_11", "flagship_15patch")
CORES = "48-95"
NODES = "2,3"
THREADS = 48
DEPTHS = (16384, 32768)
CV_GATE_PCT = 4.0
FROZEN_MARKERS = ("v11", "/kernels/production/", "production-consolidated")


def check_binary(path):
    """Refuse frozen v11 / production binaries (path or resolved symlink target)."""
    p = Path(path)
    for s in {str(p), str(p.resolve()) if p.exists() else str(p)}:
        hit = next((m for m in FROZEN_MARKERS if m in s), None)
        if hit:
            raise ValueError(f"refusing frozen binary {path} (marker {hit!r})")
    return str(p)


def make_env(base, arm):
    env = {k: v for k, v in base.items() if k not in KNOBS}
    env.update(ARMS[arm])
    env["HIP_VISIBLE_DEVICES"] = "-1"
    return env


def prefix():
    return ["numactl", f"--cpunodebind={NODES}", f"--interleave={NODES}", "taskset", "-c", CORES]


def bench_cmd(a, depth, kv):
    kv_args = [] if kv == "f16" else ["-ctk", "q8_0", "-ctv", "q8_0"]
    return prefix() + [a.bench, "-m", a.model, "-t", str(THREADS), "-p", str(a.prompt), "-n", str(a.gen),
                       "-d", str(depth), "-r", "1", "-mmp", "0", "-ngl", "0", "-fa", "on", "-o", "json"] + kv_args


def schedule(n_arms, trials):
    return [(t, (i + t) % n_arms) for t in range(trials) for i in range(n_arms)]


def parse_bench(stdout, depth):
    out = {}
    for row in json.loads(stdout):
        if int(row.get("n_depth", depth)) != depth:
            continue
        metric = "pp" if row.get("n_prompt") else "tg"
        if metric in out:
            raise ValueError(f"duplicate {metric} row at depth {depth}")
        out[metric] = float(row["avg_ts"])
    if set(out) != {"pp", "tg"}:
        raise ValueError(f"expected pp+tg rows at depth {depth}, got {sorted(out)}")
    return out


def cv_pct(v):
    if len(v) < 2 or statistics.mean(v) == 0:
        return 0.0
    return 100.0 * statistics.stdev(v) / statistics.mean(v)


def summarize(samples, gate=CV_GATE_PCT):
    """samples: {arm: {depth: {metric: [tps]}}} -> stats with CV gate and delta % vs arm '0'."""
    res = {}
    base = samples.get("0", {})
    for arm, by_depth in samples.items():
        res[arm] = {}
        for depth, mets in by_depth.items():
            res[arm][depth] = {}
            for metric, v in sorted(mets.items()):
                if not v:
                    continue
                st = {"median": statistics.median(v), "n": len(v), "cv_pct": round(cv_pct(v), 3)}
                st["cv_gate"] = st["cv_pct"] <= gate
                b = base.get(depth, {}).get(metric)
                if arm != "0" and b:
                    st["delta_pct"] = round(100.0 * (st["median"] / statistics.median(b) - 1.0), 3)
                    st["base_cv_gate"] = cv_pct(b) <= gate
                res[arm][depth][metric] = st
    gated = all(s["cv_gate"] for d in res.values() for m in d.values() for s in m.values())
    return {"arms": res, "cv_gate_pass": gated}


def show(cmd, env):
    print("+", " ".join(f"{k}={env[k]}" for k in ("HIP_VISIBLE_DEVICES",) + KNOBS if k in env),
          shlex.join(cmd), flush=True)


def run_bench(a, receipt):
    all_samples = {}
    for kv in a.kv_types:
        samples = {str(arm): {str(d): {"pp": [], "tg": []} for d in a.depths}
                   for arm in range(len(ARMS))}
        all_samples[kv] = samples
        for depth in a.depths:
            for trial, arm in schedule(len(ARMS), a.trials):
                env = make_env(os.environ, arm)
                cmd = bench_cmd(a, depth, kv)
                print(f"# kv={kv} depth={depth} trial={trial + 1} arm={ARM_NAMES[arm]}", flush=True)
                show(cmd, env)
                if a.dry_run:
                    continue
                r = subprocess.run(cmd, env=env, capture_output=True, text=True,
                                   timeout=a.timeout, check=False)
                if r.returncode:
                    sys.exit(f"arm {arm} kv {kv} depth {depth} failed rc={r.returncode}:\n{r.stderr[-4000:]}")
                for metric, tps in parse_bench(r.stdout, depth).items():
                    samples[str(arm)][str(depth)][metric].append(tps)
    if not a.dry_run:
        receipt["samples"] = all_samples
        receipt["summary"] = {kv: summarize(samples, a.cv_gate) for kv, samples in all_samples.items()}
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--bench", default=str(BENCH))
    p.add_argument("--model", default=MODEL)
    p.add_argument("--kv-types", nargs="+", choices=("f16", "q8_0"), default=["f16", "q8_0"])
    p.add_argument("--depths", type=int, nargs="+", default=list(DEPTHS))
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--prompt", type=int, default=512)
    p.add_argument("--gen", type=int, default=128)
    p.add_argument("--timeout", type=float, default=7200)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if min(a.depths + [a.trials, a.prompt, a.gen]) <= 0 or a.timeout <= 0:
        p.error("depths, trials, prompt, gen and timeout must be positive")
    if len(set(a.kv_types)) != len(a.kv_types):
        p.error("kv types must be unique")
    if len(set(a.depths)) != len(a.depths):
        p.error("depths must be unique")
    try:
        check_binary(a.bench)
    except ValueError as e:
        p.error(str(e))
    if not a.dry_run:
        for path in (a.bench, a.model):
            if not Path(path).is_file():
                p.error(f"missing file: {path}")
    a.cv_gate = CV_GATE_PCT
    receipt = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": "bench",
               "bench": a.bench, "model": a.model, "threads": THREADS, "cores": CORES,
               "nodes": NODES, "kv_types": a.kv_types, "depths": a.depths, "trials": a.trials,
               "cv_gate_pct": a.cv_gate, "arms": dict(zip(ARM_NAMES, ARMS)), "dry_run": a.dry_run}
    rc = run_bench(a, receipt)
    text = json.dumps(receipt, indent=2)
    if not a.dry_run:
        print(text)
    if a.out:
        a.out.write_text(text + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
