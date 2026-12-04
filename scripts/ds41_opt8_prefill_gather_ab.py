#!/usr/bin/env python3
"""OPT-8 DS41F CSA2 prefill sparse-gather: 3-arm paired A/B + greedy-logit parity on 48T Nodes 2+3.

Arms (all GGML_IQK_MXFP4=1):
  0 stock   : no FA skip/split, no sparse gather
  1 opt7    : GGML_CPU_FA_SKIP_MASKED_BLOCKS=1 + GGML_CPU_FA_KV_SPLIT64=1
  2 opt8    : LLAMA_DSV41_PREFILL_SPARSE_GATHER=1 + GGML_CPU_FA_KV_SPLIT64=1
Pinning: HIP_VISIBLE_DEVICES=-1 numactl --cpunodebind=2,3 --interleave=2,3 taskset -c 48-95.
Bench: llama-bench prefill (pp) + decode (tg) per depth (default 16384, 32768), arms interleaved
with rotated order per trial. Receipt (--out): per-arm/depth/metric median, CV%, CV<=4% gate,
delta % vs Arm 0. --parity: one llama-server per arm (port 18400-18499, date_string=2026-12-04),
greedy decode, exact token + top-logprob comparison vs Arm 0. --dry-run prints commands only.
Refuses any frozen v11 / production binary.
"""
import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path("/mnt/raid0/llm/llama-worktrees/cpu-v12-opt8-csa2-prefill-gather-20261204")
BENCH = ROOT / "build-opt8-exp/bin/llama-bench"
SERVER = ROOT / "build-opt8-exp/bin/llama-server"
MODEL = ("/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/"
         "DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf")
MXFP4 = "GGML_IQK_MXFP4"
GATHER = "LLAMA_DSV41_PREFILL_SPARSE_GATHER"
SKIP = "GGML_CPU_FA_SKIP_MASKED_BLOCKS"
SPLIT = "GGML_CPU_FA_KV_SPLIT64"
KNOBS = (MXFP4, GATHER, SKIP, SPLIT)
ARMS = (
    {MXFP4: "1", GATHER: "0", SKIP: "0", SPLIT: "0"},
    {MXFP4: "1", GATHER: "0", SKIP: "1", SPLIT: "1"},
    {MXFP4: "1", GATHER: "1", SKIP: "0", SPLIT: "1"},
)
ARM_NAMES = ("stock", "opt7_skip_split64", "opt8_gather_split64")
CORES = "48-95"
NODES = "2,3"
THREADS = 48
DEPTHS = (16384, 32768)
CV_GATE_PCT = 4.0
PORT_MIN, PORT_MAX = 18400, 18499
DATE_STRING = "2026-12-04"
FROZEN_MARKERS = ("v11", "/kernels/production/", "production-consolidated")


def check_binary(path):
    """Refuse frozen v11 / production binaries (path or resolved symlink target)."""
    p = Path(path)
    for s in {str(p), str(p.resolve()) if p.exists() else str(p)}:
        hit = next((m for m in FROZEN_MARKERS if m in s), None)
        if hit:
            raise ValueError(f"refusing frozen binary {path} (marker {hit!r})")
    return str(p)


def check_port(port):
    if not PORT_MIN <= int(port) <= PORT_MAX:
        raise ValueError(f"port {port} outside {PORT_MIN}-{PORT_MAX}")
    return int(port)


def make_env(base, arm):
    env = {k: v for k, v in base.items() if k not in KNOBS}
    env.update(ARMS[arm])
    env["HIP_VISIBLE_DEVICES"] = "-1"
    return env


def prefix():
    return ["numactl", f"--cpunodebind={NODES}", f"--interleave={NODES}", "taskset", "-c", CORES]


def bench_cmd(a, depth):
    return prefix() + [a.bench, "-m", a.model, "-t", str(THREADS), "-p", str(a.prompt), "-n", str(a.gen),
                       "-d", str(depth), "-r", "1", "-mmp", "0", "-ngl", "0", "-fa", "on", "-o", "json"]


def server_cmd(a, port):
    return prefix() + [a.server, "-m", a.model, "-t", str(THREADS), "-ngl", "0", "-fa", "on",
                       "-c", str(a.ctx), "--host", "127.0.0.1", "--port", str(port), "--no-mmap"]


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


def parity_prompt(words):
    filler = " ".join(f"item{i % 97} alpha beta gamma." for i in range(max(words // 4, 1)))
    return (f"Context: {filler}\n\nQuestion: list the first five prime numbers and explain "
            "in one sentence why 1 is not prime.")


def parity_request(prompt, n_predict, top_n):
    return {"messages": [{"role": "user", "content": prompt}], "max_tokens": n_predict,
            "temperature": 0.0, "top_k": 1, "seed": 0, "cache_prompt": False,
            "logprobs": True, "top_logprobs": top_n,
            "chat_template_kwargs": {"date_string": DATE_STRING}}


def extract_tokens(resp):
    content = resp["choices"][0]["logprobs"]["content"]
    return [{"token": c["token"], "top": [t["token"] for t in c.get("top_logprobs", [])],
             "logprob": c.get("logprob")} for c in content]


def compare_parity(results, atol):
    """results: {arm: [token dicts]} -> exact-token verdict vs arm '0' + max |logprob| delta."""
    base = results["0"]
    out = {}
    for arm, toks in results.items():
        if arm == "0":
            continue
        first = next((i for i, (x, y) in enumerate(zip(base, toks)) if x["token"] != y["token"]), None)
        if first is None and len(base) != len(toks):
            first = min(len(base), len(toks))
        top_eq = all(x["top"] == y["top"] for x, y in zip(base, toks))
        lp = [abs(x["logprob"] - y["logprob"]) for x, y in zip(base, toks)
              if x["logprob"] is not None and y["logprob"] is not None]
        max_lp = max(lp, default=0.0)
        out[arm] = {"exact_tokens": first is None, "first_divergence": first, "top_ids_equal": top_eq,
                    "max_abs_logprob_delta": max_lp, "pass": first is None and max_lp <= atol}
    return out


def _post(url, body, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _wait_health(port, proc, timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(5)
    raise TimeoutError(f"llama-server not healthy in {timeout}s")


def run_parity(a, receipt):
    body = parity_request(parity_prompt(a.parity_words), a.parity_tokens, a.parity_top)
    results = {}
    for arm in range(len(ARMS)):
        env = make_env(os.environ, arm)
        cmd = server_cmd(a, a.port)
        show(cmd, env)
        if a.dry_run:
            continue
        log = Path(a.log_dir) / f"opt8-parity-arm{arm}.log"
        with open(log, "w") as lf:
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            _wait_health(a.port, proc)
            resp = _post(f"http://127.0.0.1:{a.port}/v1/chat/completions", body, a.timeout)
            results[str(arm)] = extract_tokens(resp)
        finally:
            proc.terminate()
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    if a.dry_run:
        return 0
    verdict = compare_parity(results, a.logprob_atol)
    receipt["parity"] = {"date_string": DATE_STRING, "port": a.port, "n_predict": a.parity_tokens,
                         "verdict": verdict, "tokens": {k: [t["token"] for t in v] for k, v in results.items()}}
    return 0 if all(v["pass"] for v in verdict.values()) else 3


def run_bench(a, receipt):
    samples = {str(arm): {str(d): {"pp": [], "tg": []} for d in a.depths} for arm in range(len(ARMS))}
    for depth in a.depths:
        for trial, arm in schedule(len(ARMS), a.trials):
            env = make_env(os.environ, arm)
            cmd = bench_cmd(a, depth)
            print(f"# depth={depth} trial={trial + 1} arm={arm}({ARM_NAMES[arm]})", flush=True)
            show(cmd, env)
            if a.dry_run:
                continue
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout, check=False)
            if r.returncode:
                sys.exit(f"arm {arm} depth {depth} failed rc={r.returncode}:\n{r.stderr[-4000:]}")
            for metric, tps in parse_bench(r.stdout, depth).items():
                samples[str(arm)][str(depth)][metric].append(tps)
    if not a.dry_run:
        receipt["samples"] = samples
        receipt["summary"] = summarize(samples, a.cv_gate)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--bench", default=str(BENCH))
    p.add_argument("--server", default=str(SERVER))
    p.add_argument("--model", default=MODEL)
    p.add_argument("--depths", type=int, nargs="+", default=list(DEPTHS))
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--prompt", type=int, default=512)
    p.add_argument("--gen", type=int, default=128)
    p.add_argument("--cv-gate", type=float, default=CV_GATE_PCT)
    p.add_argument("--timeout", type=float, default=7200)
    p.add_argument("--out", type=Path)
    p.add_argument("--parity", action="store_true", help="run greedy parity instead of llama-bench")
    p.add_argument("--port", type=int, default=18408)
    p.add_argument("--ctx", type=int, default=40960)
    p.add_argument("--parity-words", type=int, default=12000, help="filler words (~long-context prompt)")
    p.add_argument("--parity-tokens", type=int, default=64)
    p.add_argument("--parity-top", type=int, default=5)
    p.add_argument("--logprob-atol", type=float, default=1e-3)
    p.add_argument("--log-dir", default="/tmp")
    a = p.parse_args(argv)
    if min(a.depths + [a.trials, a.prompt, a.gen, a.parity_tokens]) <= 0:
        p.error("depths, trials, prompt, gen and parity-tokens must be positive")
    try:
        check_binary(a.server if a.parity else a.bench)
        check_port(a.port)
    except ValueError as e:
        p.error(str(e))
    if not a.dry_run:
        for path in (a.server if a.parity else a.bench, a.model):
            if not Path(path).is_file():
                p.error(f"missing file: {path}")
    receipt = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": "parity" if a.parity else "bench",
               "bench": a.bench, "server": a.server, "model": a.model, "threads": THREADS,
               "cores": CORES, "nodes": NODES, "depths": a.depths, "trials": a.trials,
               "cv_gate_pct": a.cv_gate, "arms": dict(zip(ARM_NAMES, ARMS)), "dry_run": a.dry_run}
    rc = run_parity(a, receipt) if a.parity else run_bench(a, receipt)
    text = json.dumps(receipt, indent=2)
    if not a.dry_run:
        print(text)
    if a.out:
        a.out.write_text(text + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
