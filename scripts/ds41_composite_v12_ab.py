#!/usr/bin/env python3
"""Composite cpu-v12 ablation + promotion benchmark (single-lever arms + combined winner).

Runs llama-bench on exclusive 48T NUMA Nodes 2+3:
  HIP_VISIBLE_DEVICES=-1 numactl --cpunodebind=2,3 --interleave=2,3 taskset -c 48-95 llama-bench ...
(fallback: --interleave 1,2,3). Arms are run interleaved per rep (rotated order) to cancel drift.
Receipt (--out) holds per-arm/metric median, CV%, CV<=4% gate, delta % vs baseline, and a
promotion verdict. --dry-run prints commands only. --print-server-cmd prints the llama-server
launch line (same env/pinning) for the chosen arm.
"""
import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

BUILD = Path("/mnt/raid0/llm/llama-worktrees/cpu-v12-composite-20261204/build-composite-exp/bin")
BENCH_BIN = str(BUILD / "llama-bench")
SERVER_BIN = str(BUILD / "llama-server")
DENSE_Q8 = "/mnt/raid0/llm/models/Qwen3-1.7B-Q8_0.gguf"
DS41_MXFP4 = ("/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/"
              "DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf")

MXFP4 = "GGML_IQK_MXFP4"
PRIV = "GGML_IQK_PRIV_MAX_ELEMS"
D6 = "GGML_CPU_D6_SMALL_GEMV"
SIB = "GGML_CPU_SIBLING_GEMV"
CCD = "GGML_CPU_CCD_BARRIER"
HINA = "GGML_CPU_HINA_MOE"
NTA = "GGML_IQK_PREFETCH_NTA"
KNOBS = (MXFP4, PRIV, D6, SIB, CCD, HINA, NTA)

ARMS = {
    "baseline": {},
    "iqk_mxfp4": {MXFP4: "1"},
    "priv_quant": {MXFP4: "1", PRIV: "32768"},
    "d6_small_gemv": {D6: "1"},
    "opt4_sibling": {SIB: "1"},
    "opt3_ccd_barrier": {CCD: "1"},
    "opt2_hina_moe": {HINA: "1"},
    "nta_prefetch": {MXFP4: "1", NTA: "4096"},
    "composite_iqk": {MXFP4: "1", D6: "1", SIB: "1", CCD: "1", NTA: "4096"},
}
INTERLEAVES = ("2,3", "1,2,3")
CORES = "48-95"
CV_GATE_PCT = 4.0


def default_models(exists=os.path.exists):
    return [p for p in (DENSE_Q8, DS41_MXFP4) if exists(p)]


def make_env(base, arm):
    """Strip every inherited lever, then apply the arm's knobs (baseline == all OFF)."""
    env = {k: v for k, v in base.items() if k not in KNOBS}
    env.update(ARMS[arm])
    env["HIP_VISIBLE_DEVICES"] = "-1"
    return env


def prefix(interleave):
    if interleave not in INTERLEAVES:
        raise ValueError(f"interleave must be one of {INTERLEAVES}")
    return ["numactl", "--cpunodebind=2,3", f"--interleave={interleave}", "taskset", "-c", CORES]


def bench_cmd(a, model):
    return prefix(a.interleave) + [a.bench, "-m", model, "-t", str(a.threads), "-p", str(a.n_prompt),
                                   "-n", str(a.n_gen), "-r", "1", "-o", "json"] + a.extra


def server_cmd(a, model):
    return prefix(a.interleave) + [a.server, "-m", model, "-t", str(a.threads), "--host", "127.0.0.1",
                                   "--port", str(a.port)]


def schedule(arms, reps):
    """Rotate arm order each rep so no arm always runs first/last."""
    n = len(arms)
    return [(r, arms[(i + r) % n]) for r in range(reps) for i in range(n)]


def parse_bench(stdout):
    out = {}
    for row in json.loads(stdout):
        out["pp" if row.get("n_prompt") else "tg"] = float(row["avg_ts"])
    return out


def cv_pct(v):
    if len(v) < 2 or statistics.mean(v) == 0:
        return 0.0
    return 100.0 * statistics.stdev(v) / statistics.mean(v)


def summarize(samples, arms, gate=CV_GATE_PCT, min_gain=1.0):
    """samples: {arm: {metric: [tps,...]}} -> per-arm stats + delta vs baseline + verdict."""
    res = {}
    base = samples.get("baseline", {})
    for arm in arms:
        res[arm] = {}
        for metric, v in sorted(samples.get(arm, {}).items()):
            if not v:
                continue
            med = statistics.median(v)
            st = {"median": med, "n": len(v), "cv_pct": round(cv_pct(v), 3)}
            st["cv_gate"] = st["cv_pct"] <= gate
            if arm != "baseline" and base.get(metric):
                bmed = statistics.median(base[metric])
                st["delta_pct"] = round(100.0 * (med / bmed - 1.0), 3)
                st["base_cv_gate"] = cv_pct(base[metric]) <= gate
            res[arm][metric] = st
    for arm, mets in res.items():
        if arm == "baseline" or not mets:
            continue
        gated = all(s["cv_gate"] and s.get("base_cv_gate", False) for s in mets.values())
        deltas = [s.get("delta_pct") for s in mets.values()]
        if not gated or any(d is None for d in deltas):
            verdict = "INCONCLUSIVE"
        elif any(d < -min_gain for d in deltas):
            verdict = "REGRESS"
        elif any(d >= min_gain for d in deltas):
            verdict = "PROMOTE"
        else:
            verdict = "NEUTRAL"
        mets["verdict"] = verdict
    return res


def run(cmd, env, dry):
    print("+", " ".join(f"{k}={env[k]}" for k in ("HIP_VISIBLE_DEVICES",) + KNOBS if k in env),
          " ".join(shlex.quote(c) for c in cmd), flush=True)
    if dry:
        return None
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=7200)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", default=BENCH_BIN)
    p.add_argument("--server", default=SERVER_BIN)
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--interleave", default="2,3", choices=INTERLEAVES)
    p.add_argument("--n-prompt", type=int, default=512)
    p.add_argument("--n-gen", type=int, default=128)
    p.add_argument("--cv-gate", type=float, default=CV_GATE_PCT)
    p.add_argument("--min-gain", type=float, default=1.0, help="|delta%%| for PROMOTE/REGRESS")
    p.add_argument("--out", default="")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--print-server-cmd", metavar="ARM", choices=list(ARMS))
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("extra", nargs="*", help="extra llama-bench args after --")
    a = p.parse_args(argv)

    models = a.models if a.models is not None else default_models()
    if not models:
        p.error("no models found; pass --models")
    arms = ["baseline"] + [x for x in a.arms if x != "baseline"]

    if a.print_server_cmd:
        env = make_env(os.environ, a.print_server_cmd)
        for m in models:
            run(server_cmd(a, m), env, True)
        return 0
    if not a.dry_run:
        for path in [a.bench] + models:
            if not os.path.exists(path):
                p.error(f"missing: {path}")

    receipt = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "bench": a.bench, "interleave": a.interleave,
               "cores": CORES, "threads": a.threads, "reps": a.reps, "cv_gate_pct": a.cv_gate,
               "arms": {k: ARMS[k] for k in arms}, "dry_run": a.dry_run, "models": {}}
    rc = 0
    for m in models:
        samples = {arm: {} for arm in arms}
        for _, arm in schedule(arms, a.reps):
            r = run(bench_cmd(a, m), make_env(os.environ, arm), a.dry_run)
            if r is None:
                continue
            if r.returncode:
                print(f"[{arm}] failed rc={r.returncode}: {r.stderr[-1500:]}", file=sys.stderr)
                rc = 1
                continue
            for metric, tps in parse_bench(r.stdout).items():
                samples[arm].setdefault(metric, []).append(tps)
        receipt["models"][m] = {"samples": samples,
                                "summary": summarize(samples, arms, a.cv_gate, a.min_gain)}
    text = json.dumps(receipt, indent=2)
    if not a.dry_run:
        print(text)
    if a.out:
        Path(a.out).write_text(text)
    return rc


if __name__ == "__main__":
    sys.exit(main())
