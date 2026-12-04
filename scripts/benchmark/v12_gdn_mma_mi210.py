#!/usr/bin/env python3
"""V12-GDN-MMA-MI210: gate the CDNA2 GDN-MMA kernel port (#29353 + #31327) on the s1-postv11-gpu-20261203 build.

Arms: BASE = GGML_CUDA_DISABLE_GDN_MMA=1, MMA = GGML_CUDA_DISABLE_GDN_MMA=0.
  1. ABBA llama-bench (-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -r 3) on Qwen3.8-27B Q8_0 and Qwen3.6-35B-A3B Q8_0.
  2. Greedy parity via llama-server (/completion, temp 0, n_probs 1): 8 prompts x 64 tokens on Qwen3.8-27B.
  3. Receipt -> data/c26-campaign-20261130/V12-GDN-MMA-MI210.json with verdict KEEP_V12 / REGRESS / PARITY_FAIL.
Runs itself under `region-lock run --slot mi210-run --pin --gpu-quiet exclusive`.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock"
WORKTREE = Path("/mnt/raid0/llm/worktrees-cow/worktrees/s1-postv11-gpu-20261203")
BIN_DIR = WORKTREE / "build-hip" / "bin"
OUTPUT = ROOT / "data" / "c26-campaign-20261130" / "V12-GDN-MMA-MI210.json"
# Only Q8_0 35B-A3B on disk is the MTP-bundled GGUF; llama-bench ignores the MTP head unless asked to use it.
MODELS = {
    "Qwen3.8-27B-Q8_0": {"path": "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf", "pp": [512, 2048, 8192]},
    "Qwen3.6-35B-A3B-Q8_0": {"path": "/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf", "pp": [512, 2048]},
}
PARITY_MODEL = "Qwen3.8-27B-Q8_0"
BENCH_ARGS = ["-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-r", "3", "-o", "json"]
SERVER_ARGS = ["-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-c", "4096", "-np", "1", "--no-warmup"]
ARMS = {"BASE": {"GGML_CUDA_DISABLE_GDN_MMA": "1"}, "MMA": {"GGML_CUDA_DISABLE_GDN_MMA": "0"}}
ABBA = ["BASE", "MMA", "MMA", "BASE"]
N_PREDICT = 64
PROMPTS = [
    "Explain how a B-tree keeps itself balanced during insertion.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Summarize the causes of the French Revolution in a short paragraph.",
    "What is the derivative of x^3 * sin(x)? Show the steps.",
    "Translate into Italian: 'The weather is lovely today, let's go for a walk by the lake.'",
    "List five differences between TCP and UDP.",
    "Describe the role of the KV cache in transformer inference.",
    "Write a haiku about a GPU running hot in a quiet datacenter.",
]
REGRESS_PCT = -2.0          # any cell slower than this -> REGRESS
PARITY_MIN_MATCH = 0.95     # token match rate (positions matched before first divergence / total)
PARITY_MAX_LOGPROB = 0.10   # max |dlogprob| over positions with identical prefix


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def save(data):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(OUTPUT)


def rocm_smi():
    out = {"utc": utc()}
    for name, a in (("clocks", ["--showclocks"]), ("temp", ["--showtemp"]), ("power", ["--showpower"]),
                    ("use", ["--showuse"]), ("pids", ["--showpids"])):
        try:
            p = subprocess.run(["rocm-smi", *a, "--json"], capture_output=True, text=True, timeout=30, check=False)
            out[name] = {"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
        except (OSError, subprocess.TimeoutExpired) as exc:
            out[name] = {"error": str(exc)}
    return out


def git_info():
    def g(*a):
        p = subprocess.run(["git", "-C", str(WORKTREE), *a], capture_output=True, text=True, check=False)
        return p.stdout.strip()
    return {"sha": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(g("status", "--porcelain", "--untracked-files=no"))}


def arm_env(arm):
    return {**os.environ, **ARMS[arm], "LD_LIBRARY_PATH": f"{BIN_DIR}:/opt/rocm/lib"}


def bench_cmd(model):
    m = MODELS[model]
    return [str(BIN_DIR / "llama-bench"), "-m", m["path"], "-p", ",".join(map(str, m["pp"])), "-n", "128",
            *BENCH_ARGS]


def server_cmd(port):
    return [str(BIN_DIR / "llama-server"), "-m", MODELS[PARITY_MODEL]["path"], *SERVER_ARGS,
            "--host", "127.0.0.1", "--port", str(port)]


def cell_name(row):
    if row.get("n_gen", 0) and not row.get("n_prompt", 0):
        return f"tg{row['n_gen']}"
    return f"pp{row['n_prompt']}"


def run_bench(model, arm):
    t0 = time.time()
    p = subprocess.run(bench_cmd(model), env=arm_env(arm), capture_output=True, text=True, timeout=7200, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"llama-bench {model}/{arm} rc={p.returncode}: {p.stderr[-2000:]}")
    rows = json.loads(p.stdout)
    return {"arm": arm, "elapsed_s": round(time.time() - t0, 1),
            "cells": {cell_name(r): {"samples_ts": r.get("samples_ts", [r["avg_ts"]]), "avg_ts": r["avg_ts"]}
                      for r in rows},
            "stderr_tail": p.stderr[-1500:]}


def summarize_bench(runs):
    out = {}
    for model, model_runs in runs.items():
        cells = {}
        for r in model_runs:
            for c, v in r["cells"].items():
                cells.setdefault(c, {"BASE": [], "MMA": []})[r["arm"]].extend(v["samples_ts"])
        out[model] = {}
        for c, d in cells.items():
            if not d["BASE"] or not d["MMA"]:
                continue
            b, m = statistics.median(d["BASE"]), statistics.median(d["MMA"])
            out[model][c] = {"base_median_ts": round(b, 3), "mma_median_ts": round(m, 3),
                             "speedup_pct": round(100.0 * (m / b - 1.0), 2), "n": [len(d["BASE"]), len(d["MMA"])]}
    return out


def http(port, path, payload=None, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def greedy_run(arm, port, log_dir):
    log = open(log_dir / f"v12-gdn-mma-server-{arm}.log", "w")  # noqa: SIM115
    proc = subprocess.Popen(server_cmd(port), env=arm_env(arm), stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    try:
        deadline = time.time() + 900
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server ({arm}) exited rc={proc.returncode}")
            try:
                if http(port, "/health", timeout=5).get("status") == "ok":
                    break
            except Exception:  # noqa: BLE001 - not up yet
                pass
            if time.time() > deadline:
                raise RuntimeError(f"llama-server ({arm}) health timeout")
            time.sleep(2)
        res = []
        for pr in PROMPTS:
            r = http(port, "/completion", {"prompt": pr, "n_predict": N_PREDICT, "temperature": 0.0, "top_k": 1,
                                           "seed": 0, "n_probs": 1, "cache_prompt": False, "ignore_eos": True,
                                           "post_sampling_probs": False})
            probs = r.get("completion_probabilities", [])
            res.append({"ids": [p.get("id") for p in probs], "logprobs": [p.get("logprob") for p in probs],
                        "text": r.get("content", "")})
        return res
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        log.close()


def parity_stats(base, mma):
    per, matched, total, max_diff = [], 0, 0, 0.0
    for i, (b, m) in enumerate(zip(base, mma)):
        n = min(len(b["ids"]), len(m["ids"]))
        first_div = next((k for k in range(n) if b["ids"][k] != m["ids"][k]), None)
        upto = n if first_div is None else first_div + 1  # include the divergent position's logprob
        diffs = [abs(b["logprobs"][k] - m["logprobs"][k]) for k in range(upto)
                 if b["logprobs"][k] is not None and m["logprobs"][k] is not None]
        md = max(diffs, default=0.0)
        same = n if first_div is None else first_div
        matched, total, max_diff = matched + same, total + max(len(b["ids"]), len(m["ids"])), max(max_diff, md)
        per.append({"prompt": i, "n": n, "first_divergence": first_div, "max_abs_logprob_diff": round(md, 6),
                    "exact": first_div is None and len(b["ids"]) == len(m["ids"])})
    rate = matched / total if total else 0.0
    return {"token_match_rate": round(rate, 4), "max_abs_logprob_diff": round(max_diff, 6),
            "exact_prompts": sum(p["exact"] for p in per), "n_prompts": len(per), "per_prompt": per,
            "pass": total > 0 and rate >= PARITY_MIN_MATCH and max_diff <= PARITY_MAX_LOGPROB}


def verdict(bench, parity):
    if not parity.get("pass"):
        return "PARITY_FAIL"
    worst = min((c["speedup_pct"] for m in bench.values() for c in m.values()), default=None)
    if worst is None or worst < REGRESS_PCT:
        return "REGRESS"
    return "KEEP_V12"


def preflight():
    checks = {"llama-bench": (BIN_DIR / "llama-bench").is_file(), "llama-server": (BIN_DIR / "llama-server").is_file(),
              "region-lock": os.access(LOCK, os.X_OK)}
    checks.update({m: Path(v["path"]).is_file() for m, v in MODELS.items()})
    return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--port", type=int)
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()

    checks = preflight()
    if args.dry_run:
        print(json.dumps({"preflight": checks, "git": git_info(), "output": str(OUTPUT), "abba": ABBA, "arms": ARMS,
                          "lock": [LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive"],
                          "bench_cmds": {m: bench_cmd(m) for m in MODELS}, "server_cmd": server_cmd("<port>"),
                          "parity": {"prompts": len(PROMPTS), "n_predict": N_PREDICT,
                                     "min_match": PARITY_MIN_MATCH, "max_logprob": PARITY_MAX_LOGPROB},
                          "regress_pct": REGRESS_PCT}, indent=2))
        return 0 if all(checks.values()) else 2
    if not all(checks.values()):
        raise SystemExit(f"preflight failed: {checks}")

    if os.environ.get("V12_GDN_LOCKED") != "1":
        p = subprocess.run([LOCK, "port", "--slot", "mi210-run"], check=True, capture_output=True, text=True)
        ports = re.findall(r"\b\d{4,5}\b", p.stdout)
        if not ports:
            raise RuntimeError(f"cannot parse lock port: {p.stdout}")
        return subprocess.call([LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive", "--",
                                "env", "V12_GDN_LOCKED=1", sys.executable, str(Path(__file__).resolve()),
                                "--port", ports[-1], *sys.argv[1:]])
    if args.port is None:
        raise RuntimeError("locked invocation requires --port")

    data = {"id": "V12-GDN-MMA-MI210", "started": utc(), "git": git_info(),
            "binaries": {b: hashlib.sha256((BIN_DIR / b).read_bytes()).hexdigest()
                         for b in ("llama-bench", "llama-server")},
            "config": {"bench_args": BENCH_ARGS, "server_args": SERVER_ARGS, "arms": ARMS, "abba": ABBA,
                       "models": MODELS, "prompts": PROMPTS, "n_predict": N_PREDICT, "regress_pct": REGRESS_PCT,
                       "parity_min_match": PARITY_MIN_MATCH, "parity_max_logprob": PARITY_MAX_LOGPROB},
            "rocm_smi": {"pre": rocm_smi()}, "bench_runs": {}, "status": "running"}
    save(data)
    try:
        for model in MODELS:
            data["bench_runs"][model] = []
            for arm in ABBA:
                data["bench_runs"][model].append(run_bench(model, arm))
                data["rocm_smi"][f"after_{model}_{len(data['bench_runs'][model])}_{arm}"] = rocm_smi()
                save(data)
        data["bench"] = summarize_bench(data["bench_runs"])
        if args.skip_parity:
            data["parity"] = {"skipped": True, "pass": False}
        else:
            log_dir = OUTPUT.parent / "logs"
            log_dir.mkdir(exist_ok=True)
            outs = {arm: greedy_run(arm, args.port, log_dir) for arm in ("BASE", "MMA")}
            data["parity"] = {**parity_stats(outs["BASE"], outs["MMA"]), "raw": outs}
        data["verdict"] = verdict(data["bench"], data["parity"])
        data["status"] = "complete"
    except Exception as exc:  # noqa: BLE001 - record and re-raise
        data["status"], data["error"] = "error", repr(exc)
        raise
    finally:
        data["rocm_smi"]["post"] = rocm_smi()
        data["finished"] = utc()
        save(data)
    print(json.dumps({"verdict": data["verdict"], "bench": data["bench"],
                      "parity": {k: v for k, v in data["parity"].items() if k not in ("raw", "per_prompt")}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
