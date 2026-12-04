#!/usr/bin/env python3
"""CPU v12 cherry-pick A/B (worktree cpu-v12-cherrypicks-20261204, base fd0cb69d7).

Paired, ABBA-interleaved env A/B on one binary, pinned to exclusive NUMA nodes 2+3
(cores 48-95, membind 2,3, 48 threads). Ported knobs (all default OFF):

  nta1k   GGML_IQK_PREFETCH_NTA unset  vs =1024   (ak/cpu-nt-weight-stream 325ca8e8e)
  nta4k   GGML_IQK_PREFETCH_NTA unset  vs =4096
  nta16k  GGML_IQK_PREFETCH_NTA unset  vs =16384

Skipped at port time (no knob here): ak/q38fn-mmid-gateup-fuse (superseded by DS41F-C26
#35g fused flat-slab up+gate+SwiGLU already in HEAD), ak-gap2-levers (CUDA/HIP only).

Metric: llama-bench decode tg t/s (higher is better), pp as a no-regression guard.
  --dry-run  print the commands without running anything.
"""

import argparse
import json
import os
import shlex
import statistics
import subprocess
import time

BIN = "/mnt/raid0/llm/llama-worktrees/cpu-v12-cherrypicks-20261204/build/bin"
NTA = "GGML_IQK_PREFETCH_NTA"
CONTROLLED = (NTA,)

PAIRS = {
    "nta1k": ({}, {NTA: "1024"}),
    "nta4k": ({}, {NTA: "4096"}),
    "nta16k": ({}, {NTA: "16384"}),
}
ALLOWED_CORES = set(range(48, 96))


def parse_cores(spec):
    out = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def check_cores(spec):
    cores = parse_cores(spec)
    if not cores or not cores <= ALLOWED_CORES:
        raise ValueError(f"cores {spec!r} must be a non-empty subset of 48-95 (nodes 2+3)")


def parse_kv(items):
    out = {}
    for it in items:
        k, sep, v = it.partition("=")
        if not sep or not k:
            raise ValueError(f"bad KEY=VAL: {it!r}")
        out[k] = v
    return out


def make_env(base, fixed, overrides):
    env = {k: v for k, v in base.items() if k not in CONTROLLED}
    env.update(fixed)
    env.update(overrides)
    env["HIP_VISIBLE_DEVICES"] = "-1"
    return env


def abba(trials):
    order = []
    for t in range(trials):
        order += ["A", "B"] if t % 2 == 0 else ["B", "A"]
    return order


def build_cmd(a):
    return [
        "numactl",
        f"--physcpubind={a.cores}",
        f"--membind={a.membind}",
        os.path.join(a.bin_dir, "llama-bench"),
        "-m",
        a.model or "<MODEL.gguf>",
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


def parse_bench(stdout):
    res = {"pp": [], "tg": []}
    for row in json.loads(stdout):
        res["pp" if row.get("n_prompt") else "tg"].append(float(row["avg_ts"]))
    return res


def summarize(samples):
    out = {}
    for metric in sorted(set(samples["A"]) | set(samples["B"])):
        a, b = samples["A"].get(metric, []), samples["B"].get(metric, [])
        if not a or not b:
            continue
        ma, mb = statistics.median(a), statistics.median(b)
        out[metric] = {
            "A_median": ma,
            "B_median": mb,
            "n": min(len(a), len(b)),
            "A_stdev": statistics.pstdev(a),
            "B_stdev": statistics.pstdev(b),
            "B_gain_pct": 100.0 * (mb / ma - 1.0),
        }
    return out


def run_pair(name, a, cmd, fixed):
    env_a, env_b = PAIRS[name]
    samples = {"A": {}, "B": {}}
    for i, arm in enumerate(abba(a.trials)):
        ov = env_a if arm == "A" else env_b
        tag = " ".join(f"{k}={v}" for k, v in {**fixed, **ov}.items()) or "(baseline)"
        print(f"# {name} step {i} arm {arm}: {tag}", flush=True)
        print("+", " ".join(shlex.quote(c) for c in cmd), flush=True)
        if a.dry_run:
            continue
        r = subprocess.run(cmd, env=make_env(os.environ, fixed, ov), capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{name}/{arm} failed:\n{r.stderr[-2000:]}")
        for k, v in parse_bench(r.stdout).items():
            samples[arm].setdefault(k, []).extend(v)
    return samples


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--bin-dir", default=BIN)
    p.add_argument("--model", default="")
    p.add_argument("--pairs", default=",".join(PAIRS))
    p.add_argument(
        "--env", action="append", default=["GGML_IQK=1"], help="fixed KEY=VAL for both arms"
    )
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--cores", default="48-95")
    p.add_argument("--membind", default="2,3")
    p.add_argument("--n-prompt", type=int, default=0)
    p.add_argument("--n-gen", type=int, default=128)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--out", default="")
    p.add_argument("extra", nargs="*")
    a = p.parse_args(argv)

    pairs = [x for x in a.pairs.split(",") if x]
    bad = [x for x in pairs if x not in PAIRS]
    if bad:
        p.error(f"unknown pairs {bad}; choose from {sorted(PAIRS)}")
    try:
        check_cores(a.cores)
        fixed = parse_kv(a.env)
    except ValueError as e:
        p.error(str(e))
    if set(fixed) & set(CONTROLLED):
        p.error(f"--env may not set controlled knobs {CONTROLLED}")
    if not a.model and not a.dry_run:
        p.error("--model is required unless --dry-run")

    cmd = build_cmd(a)
    result = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "args": vars(a), "pairs": {}}
    for name in pairs:
        samples = run_pair(name, a, cmd, fixed)
        if not a.dry_run:
            result["pairs"][name] = {
                "env": {"fixed": fixed, "A": PAIRS[name][0], "B": PAIRS[name][1]},
                "raw": samples,
                "summary": summarize(samples),
            }
    if a.dry_run:
        return 0
    out = json.dumps(result, indent=2)
    print(out)
    if a.out:
        with open(a.out, "w") as f:
            f.write(out + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
