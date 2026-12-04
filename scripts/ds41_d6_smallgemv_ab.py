#!/usr/bin/env python3
"""D6 small dense GEMV A/B (ds41-verify-20261204/d6_small_gemv_audit.json).

Paired, ABBA-interleaved env A/B on one binary (build-d6-exp), pinned to exclusive
NUMA nodes 2+3 (cores 48-95, membind 2,3). Pairs (A vs B):

  d6     GGML_CPU_D6_SMALL_GEMV=0             vs =1
  zmm2   GGML_CPU_Q8_0_4ROW_ZMM unset (auto)  vs =2 (force 4-row)       [D6=0]
  zmm3   GGML_CPU_Q8_0_4ROW_ZMM unset (auto)  vs =3 (force 2-row)       [D6=0]
  priv   GGML_IQK_PRIV_MAX_ELEMS=0            vs =32768                 [D6=1]

Tools:
  llama-bench       decode tg t/s (higher is better), pp as no-regression guard
  test-backend-ops  `perf -o MUL_MAT` us/run (lower is better)

  --dry-run  print the commands without running anything.
"""

import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time

WT = "/mnt/raid0/llm/llama-worktrees/cpu-v12-d6-smallgemv-20261204/build-d6-exp/bin"
D6 = "GGML_CPU_D6_SMALL_GEMV"
ZMM = "GGML_CPU_Q8_0_4ROW_ZMM"
PRIV = "GGML_IQK_PRIV_MAX_ELEMS"
CONTROLLED = (D6, ZMM, PRIV)

PAIRS = {
    "d6": ({D6: "0"}, {D6: "1"}),
    "zmm2": ({D6: "0"}, {D6: "0", ZMM: "2"}),
    "zmm3": ({D6: "0"}, {D6: "0", ZMM: "3"}),
    "priv": ({D6: "1", PRIV: "0"}, {D6: "1", PRIV: "32768"}),
}
ALLOWED_CORES = set(range(48, 96))
US_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*us/run")


def parse_cores(spec):
    out = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def check_cores(spec):
    cores = parse_cores(spec)
    if not cores or not cores <= ALLOWED_CORES:
        raise ValueError(
            f"cores {spec!r} must be a non-empty subset of 48-95 (exclusive nodes 2+3)"
        )
    return cores


def make_env(base, overrides):
    env = {k: v for k, v in base.items() if k not in CONTROLLED}
    env.update(overrides)
    env["HIP_VISIBLE_DEVICES"] = "-1"
    return env


def abba(trials):
    """Interleaved order: A B B A A B B A ..."""
    order = []
    for t in range(trials):
        order += ["A", "B"] if t % 2 == 0 else ["B", "A"]
    return order


def build_cmd(a):
    pin = ["numactl", f"--physcpubind={a.cores}", f"--membind={a.membind}"]
    if a.tool == "llama-bench":
        return (
            pin
            + [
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
            ]
            + a.extra
        )
    cmd = pin + [os.path.join(a.bin_dir, "test-backend-ops"), "perf", "-o", "MUL_MAT", "-b", "CPU"]
    if a.pattern:
        cmd += ["-p", a.pattern]
    return cmd + a.extra


def parse_bench(stdout):
    res = {"pp": [], "tg": []}
    for row in json.loads(stdout):
        res["pp" if row.get("n_prompt") else "tg"].append(float(row["avg_ts"]))
    return res


def parse_tbo(stdout):
    vals = [float(m) for m in US_RE.findall(stdout)]
    return {"us_total": [sum(vals)] if vals else []}


def summarize(samples, lower_is_better=False):
    out = {}
    for metric in sorted(set(samples["A"]) | set(samples["B"])):
        a, b = samples["A"].get(metric, []), samples["B"].get(metric, [])
        if not a or not b:
            continue
        ma, mb = statistics.median(a), statistics.median(b)
        gain = (ma / mb - 1.0) if lower_is_better else (mb / ma - 1.0)
        out[metric] = {
            "A_median": ma,
            "B_median": mb,
            "n": min(len(a), len(b)),
            "A_stdev": statistics.pstdev(a),
            "B_stdev": statistics.pstdev(b),
            "B_gain_pct": 100.0 * gain,
        }
    return out


def run_pair(name, a, cmd):
    env_a, env_b = PAIRS[name]
    samples = {"A": {}, "B": {}}
    for i, arm in enumerate(abba(a.trials)):
        ov = env_a if arm == "A" else env_b
        tag = " ".join(f"{k}={v}" for k, v in ov.items())
        print(f"# {name} step {i} arm {arm}: {tag}", flush=True)
        print("+", " ".join(shlex.quote(c) for c in cmd), flush=True)
        if a.dry_run:
            continue
        r = subprocess.run(cmd, env=make_env(os.environ, ov), capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{name}/{arm} failed:\n{r.stderr[-2000:]}")
        parsed = parse_bench(r.stdout) if a.tool == "llama-bench" else parse_tbo(r.stdout)
        for k, v in parsed.items():
            samples[arm].setdefault(k, []).extend(v)
    return samples


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--tool", choices=("llama-bench", "test-backend-ops"), default="llama-bench")
    p.add_argument("--bin-dir", default=WT)
    p.add_argument("--model", default="")
    p.add_argument("--pattern", default="", help="test-backend-ops -p filter")
    p.add_argument("--pairs", default="d6,zmm2,zmm3,priv")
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
    except ValueError as e:
        p.error(str(e))
    if a.tool == "llama-bench" and not a.model and not a.dry_run:
        p.error("--model is required for llama-bench")

    cmd = build_cmd(a)
    result = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "args": vars(a), "pairs": {}}
    for name in pairs:
        samples = run_pair(name, a, cmd)
        if not a.dry_run:
            result["pairs"][name] = {
                "env": {"A": PAIRS[name][0], "B": PAIRS[name][1]},
                "raw": samples,
                "summary": summarize(samples, a.tool == "test-backend-ops"),
            }
    if a.dry_run:
        return 0
    out = json.dumps(result, indent=2)
    print(out)
    if a.out:
        with open(a.out, "w") as f:
            f.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
