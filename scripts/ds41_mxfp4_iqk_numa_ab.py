#!/usr/bin/env python3
"""DS41F paired A/B: GGML_IQK_MXFP4 (CPU_REPACK bypass) x NUMA interleave, 48T on Nodes 2+3.

Tree: /mnt/raid0/llm/llama-worktrees/cpu-v12-ds41-verify-20261204 (fd0cb69d7).
Audit: data/ds41-verify-20261204/ds41f_mxfp4_bw_roofline_audit.json.
build-cpu-exp has no llama-bench, so each trial starts llama-server, waits for /health,
issues --requests decode requests to /completion, and records timings.predicted_per_second.

Arms (interleaved A,B,C,D,A,B,... per trial):
  A  GGML_IQK_MXFP4=0                              --interleave=1,2,3  (stock CPU_REPACK)
  B  GGML_IQK_MXFP4=1                              --interleave=1,2,3
  C  GGML_IQK_MXFP4=1                              --interleave=2,3    (100% local weights)
  D  GGML_IQK_MXFP4=1 GGML_IQK_PRIV_MAX_ELEMS=32768 --interleave=2,3

Note: arm A may not fit (mmap 501.6 GB + ~276 GiB repack) -- failures are recorded, not fatal.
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
import urllib.request

TREE = "/mnt/raid0/llm/llama-worktrees/cpu-v12-ds41-verify-20261204"
DEFAULT_SERVER = f"{TREE}/build-cpu-exp/bin/llama-server"
DEFAULT_MODEL = (
    "/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/"
    "DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf"
)
ARMS = {
    "A": ({"GGML_IQK_MXFP4": "0"}, "1,2,3"),
    "B": ({"GGML_IQK_MXFP4": "1"}, "1,2,3"),
    "C": ({"GGML_IQK_MXFP4": "1"}, "2,3"),
    "D": ({"GGML_IQK_MXFP4": "1", "GGML_IQK_PRIV_MAX_ELEMS": "32768"}, "2,3"),
}
PROMPT = "Explain, step by step, how a CPU memory controller schedules DRAM requests."


def build_cmd(a, interleave):
    return [
        "numactl",
        f"--physcpubind={a.cores}",
        f"--interleave={interleave}",
        a.server,
        "-m",
        a.model,
        "-t",
        str(a.threads),
        "-tb",
        str(a.threads),
        "-c",
        str(a.ctx),
        "--host",
        "127.0.0.1",
        "--port",
        str(a.port),
        "-np",
        "1",
        "--no-warmup",
    ]


def post(url, payload, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_health(a, proc):
    t0 = time.time()
    while time.time() - t0 < a.load_timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(5)
    return False


def run_trial(a, arm, trial):
    env_delta, interleave = ARMS[arm]
    cmd = build_cmd(a, interleave)
    envs = " ".join(f"{k}={v}" for k, v in env_delta.items())
    print(
        f"# trial={trial} arm={arm}\n+ {envs} {' '.join(shlex.quote(c) for c in cmd)}", flush=True
    )
    if a.dry_run:
        return None
    log_path = os.path.join(a.log_dir, f"arm{arm}_t{trial}.log")
    rec = {"arm": arm, "trial": trial, "env": env_delta, "interleave": interleave, "log": log_path}
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, env=dict(os.environ, **env_delta), stdout=log, stderr=log)
        try:
            if not wait_health(a, proc):
                rec["error"] = f"server not healthy (rc={proc.poll()})"
                return rec
            tps = []
            for _ in range(a.requests):
                r = post(
                    f"http://127.0.0.1:{a.port}/completion",
                    {
                        "prompt": PROMPT,
                        "n_predict": a.n_gen,
                        "temperature": 0,
                        "cache_prompt": False,
                    },
                    a.req_timeout,
                )
                tps.append(r["timings"]["predicted_per_second"])
            rec["tg_tps"] = tps
            rec["tg_median"] = statistics.median(tps)
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    with open(log_path) as f:
        rec["iqk_banners"] = sorted({ln.strip() for ln in f if ln.startswith("[iqk]")})
    print(json.dumps({k: rec.get(k) for k in ("arm", "trial", "tg_median", "error")}), flush=True)
    return rec


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--server", default=DEFAULT_SERVER)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--cores", default="48-95", help="Nodes 2+3 physical cores")
    p.add_argument("--arms", default="ABCD")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--requests", type=int, default=3, help="decode requests per server start")
    p.add_argument("--n-gen", type=int, default=128)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--port", type=int, default=18411)
    p.add_argument("--load-timeout", type=int, default=3600)
    p.add_argument("--req-timeout", type=int, default=1800)
    p.add_argument("--log-dir", default="/tmp/ds41_mxfp4_iqk_numa_ab")
    p.add_argument("--out", default="")
    a = p.parse_args()

    bad = [x for x in a.arms if x not in ARMS]
    if bad:
        sys.exit(f"unknown arms: {bad}")
    if not a.dry_run:
        for path in (a.server, a.model):
            if not os.path.exists(path):
                sys.exit(f"missing: {path}")
        os.makedirs(a.log_dir, exist_ok=True)

    results = []
    for t in range(a.trials):
        for arm in a.arms:
            rec = run_trial(a, arm, t)
            if rec:
                results.append(rec)
    if a.dry_run:
        return

    summary = {}
    for arm in a.arms:
        meds = [r["tg_median"] for r in results if r["arm"] == arm and "tg_median" in r]
        summary[arm] = {"n": len(meds), "tg_median": statistics.median(meds) if meds else None}
    for arm in a.arms:
        base, cur = summary.get("B", {}).get("tg_median"), summary[arm]["tg_median"]
        if base and cur:
            summary[arm]["vs_B_pct"] = round(100 * (cur / base - 1), 2)
    out = {
        "tree": TREE,
        "model": a.model,
        "threads": a.threads,
        "cores": a.cores,
        "summary": summary,
        "results": results,
    }
    print(json.dumps(summary, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
