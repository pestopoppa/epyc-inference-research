#!/usr/bin/env python3
"""SPEC-PIT.1 pure-GPU MI210 runner: Qwen3.8-27B-Q8_0 plain vs + DFlash2-Q8_0 at T>0.

Reuses the exact PIT/KS statistics of scripts/benchmark/spec_pit_ks_gate.py
(randomized_pit, ks_uniform, ks_two_sample, ALPHA=1e-5). Adds support check
(post-sampler prob > 0 for every emitted token) and a request-level rank chi2
with a permutation over requests. Re-execs itself under
``region-lock run --slot mi210-run --pin --gpu-quiet exclusive``.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spec_pit_ks_gate import ALPHA, ks_two_sample, ks_uniform, randomized_pit  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
REGION_LOCK = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock"
SERVER = "/mnt/raid0/llm/kernels/builds/gpu-20261203-32a68f07a-v11/bin/llama-server"
MODELS = Path("/mnt/raid0/llm/models")
TARGET = MODELS / "Qwen3.8-27B-Q8_0.gguf"
DRAFT = MODELS / "Qwen3.8-27B-DFlash2-Q8_0.gguf"
OUT = REPO / "data/c26-campaign-20261130/SPEC-PIT-1-MI210.json"
CKPT = REPO / "data/c26-campaign-20261130/.spec-pit-1-mi210-ckpt"
CELLS = [(1.0, 1.0), (1.0, 0.95), (4.0, 0.95)]
ENV = {"HIP_VISIBLE_DEVICES": "0", "LLAMA_KV_HEAD_MAJOR": "1", "GGML_HIP_I8PC": "1"}
COMMON = ["-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "4",
          "-c", "32768", "--kv-unified", "--no-mmap", "--device", "ROCm0"]
SPEC = ["-md", str(DRAFT), "-ngld", "99", "--device-draft", "ROCm0",
        "--spec-type", "draft-dflash", "--spec-draft-n-max", "7"]
PROMPT = "Continue this story: Once upon a time"
RANK_BINS = (0, 1, 2, 4, 8)  # bins [0],[1],[2,3],[4,7],[8,inf)
RANK_ALPHA = 1e-3
# v11 /completion always runs common_chat_parse on the final text (server-task.h update());
# no CLI flag/request field skips it. At high T the content-only parser can reject output
# (HTTP 500 "does not match the expected Content-only format"). Retry, then log + skip.
PARSE_ERR = "does not match the expected"
MAX_RETRY = 2


def server_cmd(arm, port):
    return [SERVER, "-m", str(TARGET), *COMMON, *(SPEC if arm == "spec" else []),
            "--host", "127.0.0.1", "--port", str(port)]


def rocm_smi():
    try:
        return subprocess.run(["rocm-smi", "--showuse", "--showmemuse", "--showpower",
                               "--showtemp", "--showclocks", "--json"], capture_output=True,
                              text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return f"rocm-smi unavailable: {exc}"


def post(url, payload, timeout):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_ready(base, proc, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2)
    raise RuntimeError("llama-server not ready")


def token_rank(rec):
    if "rank" in rec:
        return int(rec["rank"])
    p = rec.get("prob", rec.get("pit_tie", rec.get("pit_prob")))
    return sum(1 for t in rec.get("top_probs", []) if t.get("prob", 0) > p)


def pit_pair(rec):
    """v11 contract: pit_less (mass strictly below) / pit_tie (tie mass); legacy fallback."""
    lo = rec.get("pit_less", rec.get("sum_smaller_probs"))
    tie = rec.get("pit_tie", rec.get("pit_prob"))
    return [lo, tie]


def request(base, arm, t, top_p, seed, max_tokens, timeout):
    payload = {"prompt": PROMPT, "n_predict": max_tokens, "temperature": t, "top_p": top_p,
               "top_k": 0, "min_p": 0.0, "n_probs": 16, "post_sampling_probs": True,
               "pit_probs": True, "seed": seed, "cache_prompt": False, "stream": False,
               "ignore_eos": True}
    t0 = time.time()
    body = post(base + "/completion", payload, timeout)
    wall = time.time() - t0
    recs = body.get("completion_probabilities") or []
    tim = body.get("timings", {})
    return {"seed": seed, "wall_s": wall, "n_tok": len(recs),
            "predicted_n": tim.get("predicted_n"), "predicted_per_second":
            tim.get("predicted_per_second"),
            "draft_n": tim.get("draft_n"), "draft_n_accepted": tim.get("draft_n_accepted"),
            "pit": [pit_pair(r) for r in recs],
            "rank": [token_rank(r) for r in recs],
            "missing_probs": sum(1 for r in recs if None in pit_pair(r))}


def request_retry(base, arm, t, top_p, seed, max_tokens, timeout):
    """Bounded retry on server 500; chat-parse rejections become a logged error row."""
    for attempt in range(MAX_RETRY + 1):
        try:
            return request(base, arm, t, top_p, seed, max_tokens, timeout)
        except urllib.error.HTTPError as exc:
            msg = exc.read().decode(errors="replace")
            if exc.code != 500:
                raise
            if PARSE_ERR in msg or attempt == MAX_RETRY:
                return {"seed": seed, "error": f"HTTP {exc.code}: {msg}", "attempts": attempt + 1}
            time.sleep(1)


def failfast(arm, row):
    if not row["n_tok"] or row["missing_probs"]:
        raise SystemExit(f"FAILFAST {arm}: PIT probs missing ({row['missing_probs']}/{row['n_tok']})")
    if arm == "spec" and row["draft_n_accepted"] is None:
        raise SystemExit("FAILFAST spec: draft_n_accepted is None (speculation inactive)")


def run_arm(arm, port, args):
    base = f"http://127.0.0.1:{port}"
    log = open(CKPT / f"server-{arm}.log", "a")
    proc = subprocess.Popen(server_cmd(arm, port), env={**os.environ, **ENV},
                            stdout=log, stderr=subprocess.STDOUT)
    smi = {"pre": rocm_smi()}
    try:
        wait_ready(base, proc)
        for ci, (t, p) in enumerate(CELLS):
            path = CKPT / f"{arm}-c{ci}.jsonl"
            done = {json.loads(x)["seed"] for x in path.open()} if path.exists() else set()
            seeds = [args.seed + i for i in range(args.n_traj) if args.seed + i not in done]
            if ci == 0 and not done and seeds:
                row = request(base, arm, t, p, seeds[0], args.max_tokens, args.timeout)
                failfast(arm, row)
                path.open("a").write(json.dumps(row) + "\n")
                seeds = seeds[1:]
            errpath = CKPT / f"{arm}-c{ci}.errors.jsonl"
            skip = {json.loads(x)["seed"] for x in errpath.open()} if errpath.exists() else set()
            seeds = [s for s in seeds if s not in skip]
            with ThreadPoolExecutor(4) as ex, path.open("a") as fh, errpath.open("a") as eh:
                futs = {ex.submit(request_retry, base, arm, t, p, s, args.max_tokens,
                                  args.timeout): s for s in seeds}
                try:
                    for f in as_completed(futs):
                        row = f.result()
                        out = eh if "error" in row else fh
                        out.write(json.dumps(row) + "\n")
                        out.flush()
                        if "error" in row:
                            print(f"WARN {arm} c{ci} seed={row['seed']}: {row['error'][:160]}",
                                  file=sys.stderr)
                except BaseException:
                    ex.shutdown(wait=False, cancel_futures=True)
                    raise
            smi[f"cell{ci}"] = rocm_smi()
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
    return smi


def rank_hist(ranks):
    return np.bincount(np.digitize(ranks, RANK_BINS[1:]), minlength=len(RANK_BINS))


def chi2(a, b):
    keep = (a + b) > 0
    a, b = a[keep], b[keep]
    tot = a + b
    exp_a = tot * a.sum() / tot.sum()
    exp_b = tot * b.sum() / tot.sum()
    return float((((a - exp_a) ** 2 / exp_a) + ((b - exp_b) ** 2 / exp_b)).sum())


def rank_perm(plain, spec, rng, n_perm=2000):
    hists = [rank_hist(r["rank"]) for r in plain + spec]
    h = np.array(hists)
    lab = np.array([0] * len(plain) + [1] * len(spec))
    obs = chi2(h[lab == 0].sum(0), h[lab == 1].sum(0))
    ge = 0
    for _ in range(n_perm):
        q = rng.permutation(lab)
        ge += chi2(h[q == 0].sum(0), h[q == 1].sum(0)) >= obs
    p = (ge + 1) / (n_perm + 1)
    return {"chi2": obs, "perm_p": p, "n_perm": n_perm,
            "verdict": "PASS" if p >= RANK_ALPHA else "FAIL"}


def pit_draws(rows, rng):
    recs = [{"sum_smaller_probs": a, "pit_prob": b} for r in rows for a, b in r["pit"]]
    return randomized_pit(recs, rng)


def support(rows):
    return sum(1 for r in rows for _, b in r["pit"] if b is None or b <= 0)


def tok_s(rows):
    toks = sum(r["predicted_n"] or r["n_tok"] for r in rows)
    pps = [r["predicted_per_second"] for r in rows if r["predicted_per_second"]]
    return {"tokens": toks, "mean_req_tok_s": float(np.mean(pps)) if pps else None,
            "sum_wall_s": sum(r["wall_s"] for r in rows)}


def analyze(rows_by, args, smi, rng):
    cells = []
    for ci, (t, p) in enumerate(CELLS):
        pl, sp = rows_by["plain"][ci], rows_by["spec"][ci]
        n_d = sum(r["draft_n"] or 0 for r in sp)
        n_a = sum(r["draft_n_accepted"] or 0 for r in sp)
        dp, ds = pit_draws(pl, rng), pit_draws(sp, rng)
        sv = {"plain": support(pl), "spec": support(sp)}
        c = {"temperature": t, "top_p": p, "n_traj": [len(pl), len(sp)],
             "ks_plain_uniform": ks_uniform(dp), "ks_spec_uniform": ks_uniform(ds),
             "ks_two_sample": ks_two_sample(dp, ds), "support_violations": sv,
             "rank_request_level": rank_perm(pl, sp, rng),
             "draft_acceptance": {"n_drafted": n_d, "n_accepted": n_a,
                                  "rate": n_a / n_d if n_d else None},
             "tok_s": {"plain": tok_s(pl), "spec": tok_s(sp)}}
        ok = (c["ks_two_sample"]["ks_p"] > ALPHA and c["ks_spec_uniform"]["ks_p"] > ALPHA
              and sv["spec"] == 0 and c["rank_request_level"]["verdict"] == "PASS")
        c["verdict"] = "PASS" if ok else "FAIL"
        cells.append(c)
    return {"id": "SPEC-PIT-1-MI210", "server": SERVER, "target": str(TARGET),
            "draft": str(DRAFT), "env": ENV, "common_args": COMMON, "spec_args": SPEC,
            "n_traj": args.n_traj, "max_tokens": args.max_tokens, "alpha_ks": ALPHA,
            "alpha_rank": RANK_ALPHA, "cells": cells, "rocm_smi": smi,
            "verdict": "PASS" if all(c["verdict"] == "PASS" for c in cells) else "FAIL"}


def load_rows():
    return {arm: [[json.loads(x) for x in (CKPT / f"{arm}-c{ci}.jsonl").open()]
                  for ci in range(len(CELLS))] for arm in ("plain", "spec")}


def dry_rows(args, rng):
    probs = np.array([0.1, 0.2, 0.3, 0.4])
    lower = np.concatenate(([0.0], np.cumsum(probs)[:-1]))
    out = {}
    for arm in ("plain", "spec"):
        out[arm] = []
        for _ in CELLS:
            rows = []
            for s in range(args.n_traj):
                idx = rng.choice(4, size=args.max_tokens, p=probs)
                rows.append({"seed": s, "wall_s": 1.0, "n_tok": len(idx), "predicted_n": len(idx),
                             "predicted_per_second": 20.0, "draft_n": 70 if arm == "spec" else None,
                             "draft_n_accepted": 30 if arm == "spec" else None,
                             "pit": [[lower[i], probs[i]] for i in idx],
                             "rank": [3 - int(i) for i in idx], "missing_probs": 0})
            out[arm].append(rows)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-traj", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=91000)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--dry-run", action="store_true", help="synthetic fixture, no GPU/server")
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    if args.dry_run:
        args.n_traj, args.max_tokens = min(args.n_traj, 16), min(args.max_tokens, 64)
        res = analyze(dry_rows(args, rng), args, {"dry": True}, rng)
        res["mode"] = "dry-run"
        print("server cmd (spec):", shlex.join(server_cmd("spec", 0)))
        print(json.dumps({"verdict": res["verdict"], "cells": [
            {k: c[k] for k in ("temperature", "top_p", "verdict")} | {
                "ks2_p": c["ks_two_sample"]["ks_p"], "rank_p": c["rank_request_level"]["perm_p"]}
            for c in res["cells"]]}, indent=1))
        return 0 if res["verdict"] == "PASS" else 1
    if not args.inner:
        port = subprocess.run([REGION_LOCK, "port", "--slot", "mi210-run"], check=True,
                              capture_output=True, text=True).stdout.strip()
        cmd = [REGION_LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive",
               "--", sys.executable, __file__, "--inner", "--port", port,
               "--n-traj", str(args.n_traj), "--max-tokens", str(args.max_tokens),
               "--seed", str(args.seed), "--timeout", str(args.timeout)]
        return subprocess.call(cmd)
    CKPT.mkdir(parents=True, exist_ok=True)
    smi = {arm: run_arm(arm, args.port, args) for arm in ("plain", "spec")}
    res = analyze(load_rows(), args, smi, rng)
    OUT.write_text(json.dumps(res, indent=1, allow_nan=False))
    print(json.dumps({"verdict": res["verdict"], "out": str(OUT)}))
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
