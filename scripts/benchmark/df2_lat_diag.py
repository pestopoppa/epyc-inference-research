#!/usr/bin/env python3
"""DF2-LAT: zero-training lattice-headroom probe for the DFlash2 selector (speculative-decoding.md DF2-LAT).

Runs llama-server (27B Q8_0 + DFlash2 Q8_0, n-max 7, np 1, temp 0, 1024-token cap) with
LLAMA_DF2_LAT_DUMP=<jsonl> (hook in src/models/dflash.cpp) on 12 dev prompts (DF2-4 olympiadbench) and
>=36 disjoint agentic holdout turns, then scores offline, exact at temp 0:
  arm A  unary argmax per slot
  arm B  the live prefix-first walk (must reproduce server draft_n_accepted on EVERY request, else VOID)
  arm C  oracle: verifier token accepted whenever it is in the slot's top-16 / 8 / 4
  per-slot top-k coverage.
tau = mean(accepted + 1) per draft step.  H = (tau_C16 - tau_B) / tau_B.
Rule: H >= 0.25 on dev AND holdout AND holdout bootstrap(1000) 95% lower bound >= 0.15 -> GO (open trained-selector
port); holdout H < 0.10 -> NO-GO (close); otherwise MONITOR.

Prompt files: JSONL, one object per line with "prompt" (raw text) or "messages" (chat; templated by the server).
Re-execs itself under: region-lock run --slot mi210-run --pin --gpu-quiet exclusive -- taskset -c 16-23 nice -n 19.
--analyze-only <run_dir> rescores an existing run without the GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

RESEARCH = Path("/mnt/raid0/llm/epyc-inference-research")
REGION_LOCK = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock"
DEF_BIN = "/mnt/raid0/llm/worktrees-cow/worktrees/s1-postv11-gpu-20261203/build-hip/bin"
DEF_TARGET = "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"
DEF_DRAFT = "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf"
DEF_OUT = RESEARCH / "data/c26-campaign-20261130/DF2-LAT-MI210.json"
N_MAX = 7
KS = (16, 8, 4)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_prompts(path: str) -> list[dict]:
    rows = [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]
    for r in rows:
        if "prompt" not in r and "messages" not in r:
            raise SystemExit(f"{path}: row lacks 'prompt'/'messages': {list(r)[:5]}")
    return rows


def post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_health(base: str, proc: subprocess.Popen, limit: float = 900.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        if proc.poll() is not None:
            raise SystemExit(f"llama-server exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise SystemExit("llama-server health timeout")


def run_server(a, run_dir: Path) -> None:
    dump = run_dir / "lattice.jsonl"
    dump.unlink(missing_ok=True)
    env = dict(os.environ, LLAMA_DF2_LAT_DUMP=str(dump), HIP_VISIBLE_DEVICES="0",
               LLAMA_KV_HEAD_MAJOR="1", GGML_HIP_I8PC="1")
    argv = [str(Path(a.bin_dir) / "llama-server"), "-m", a.target, "-md", a.draft, "-ngl", "99", "-ngld", "99",
            "--spec-type", "draft-dflash", "--spec-draft-n-max", str(N_MAX), "-ctk", "q8_0", "-ctv", "q8_0",
            "--device", "ROCm0", "--device-draft", "ROCm0", "-np", "1", "-c", str(a.ctx), "--host", "127.0.0.1",
            "--port", str(a.port), "--temp", "0", "--seed", "42", "-fa", "on"] + a.extra_arg
    (run_dir / "argv.json").write_text(json.dumps({"argv": argv, "env": {"LLAMA_DF2_LAT_DUMP": str(dump)}}))
    base = f"http://127.0.0.1:{a.port}"
    with open(run_dir / "server.log", "w") as log:
        proc = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_health(base, proc)
            reqs = open(run_dir / "requests.jsonl", "w")
            for split, path in (("dev", a.dev_prompts), ("holdout", a.holdout_prompts)):
                for i, p in enumerate(load_prompts(path)):
                    prompt = p.get("prompt")
                    if prompt is None:
                        prompt = post(base + "/apply-template", {"messages": p["messages"]}, a.timeout)["prompt"]
                    off0 = dump.stat().st_size if dump.exists() else 0
                    body = {"prompt": prompt, "n_predict": a.max_tokens, "temperature": 0.0, "top_k": 1,
                            "seed": 42, "cache_prompt": False, "return_tokens": True, "stream": False}
                    row = {"split": split, "idx": i, "id": p.get("id", f"{split}-{i}")}
                    try:
                        r = post(base + "/completion", body, a.timeout)
                        row.update(tokens=r.get("tokens", []), timings=r.get("timings", {}), error=None)
                    except Exception as e:  # full denominator: failures are recorded, not dropped
                        row.update(tokens=[], timings={}, error=repr(e))
                    time.sleep(0.2)
                    row.update(off0=off0, off1=dump.stat().st_size if dump.exists() else 0)
                    reqs.write(json.dumps(row) + "\n")
                    reqs.flush()
                    print(f"[{split} {i}] n={len(row['tokens'])} acc={row['timings'].get('draft_n_accepted')} "
                          f"dump_bytes={row['off1'] - row['off0']} err={row['error']}", flush=True)
                    if split == "dev" and i == 0 and (row["timings"].get("draft_n_accepted") is None or row["off1"] <= row["off0"]):
                        raise SystemExit("DF2-LAT fail-fast: request 0 produced no drafts or no lattice dump bytes")
            reqs.close()
        finally:
            proc.terminate()
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()


def prefix_len(pred_ok) -> int:
    n = 0
    for ok in pred_ok:
        if not ok:
            break
        n += 1
    return n


def score_request(steps: list[dict], gen: list[int], n_predict: int) -> dict:
    """Replay the live trajectory. Each step's anchor is the last committed token; verifier = next tokens.
    The server clamps the draft to n_predict - n_decoded - 1 (the last token of the budget is always the
    verifier's sample), but the lattice dump records the full n_max draft, so the window is clamped here too."""
    p, resync = 0, 0
    out = {"n": 0, "A": 0, "B": 0, **{f"C{k}": 0 for k in KS},
           "cov": {k: [0] * N_MAX for k in KS}, "cov_n": [0] * N_MAX}
    for st in steps:
        if p >= len(gen):
            break  # trailing draft computed after the last token
        if gen[p] != st["anchor"]:
            q = next((j for j in range(p, len(gen)) if gen[j] == st["anchor"]), None)
            if q is None:
                resync += 1
                continue
            resync += 1
            p = q
        ver = gen[p + 1:p + 1 + max(0, min(N_MAX, n_predict - (p + 1) - 1))]
        if not ver:
            break
        slots = st["slots"][:len(ver)]
        chosen = st["chosen"][:len(ver)]
        unary_pick = [s["ids"][max(range(len(s["unary"])), key=lambda k, s=s: (s["unary"][k], -k))] for s in slots]
        acc_b = prefix_len(c == v for c, v in zip(chosen, ver))
        out["n"] += 1
        out["B"] += acc_b + 1
        out["A"] += prefix_len(c == v for c, v in zip(unary_pick, ver)) + 1
        for k in KS:
            out[f"C{k}"] += prefix_len(v in s["ids"][:k] for s, v in zip(slots, ver)) + 1
            for i, (s, v) in enumerate(zip(slots, ver)):
                out["cov"][k][i] += v in s["ids"][:k]
        for i in range(len(slots)):
            out["cov_n"][i] += 1
        out.setdefault("acc_b_sum", 0)
        out["acc_b_sum"] += acc_b
        p += acc_b + 1
    out["resync"] = resync
    out.setdefault("acc_b_sum", 0)
    return out


def h_of(rows: list[dict]) -> float:
    n = sum(r["n"] for r in rows)
    if n == 0:
        return float("nan")
    tb = sum(r["B"] for r in rows) / n
    tc = sum(r["C16"] for r in rows) / n
    return (tc - tb) / tb


def bootstrap(rows: list[dict], reps: int, seed: int = 20261203) -> tuple[float, float]:
    rng = random.Random(seed)
    hs = sorted(h_of([rows[rng.randrange(len(rows))] for _ in rows]) for _ in range(reps))
    return hs[int(0.025 * reps)], hs[min(reps - 1, int(0.975 * reps))]


def analyze(run_dir: Path, out_path: Path, reps: int, n_predict: int = 1024) -> dict:
    data = (run_dir / "lattice.jsonl").read_bytes()
    reqs = [json.loads(ln) for ln in (run_dir / "requests.jsonl").read_text().splitlines() if ln.strip()]
    per, void_reasons = [], []
    for rq in reqs:
        steps = [json.loads(ln) for ln in data[rq["off0"]:rq["off1"]].decode().splitlines() if ln.strip()]
        sc = score_request(steps, rq["tokens"], n_predict)
        srv = rq["timings"].get("draft_n_accepted")
        parity = srv is not None and int(srv) == sc["acc_b_sum"] and rq["error"] is None
        if not parity:
            void_reasons.append({"id": rq["id"], "server_accepted": srv, "replay_accepted": sc["acc_b_sum"],
                                 "error": rq["error"], "resync": sc["resync"]})
        per.append({"split": rq["split"], "id": rq["id"], "parity": parity, **sc})
    res = {}
    for split in ("dev", "holdout"):
        rows = [r for r in per if r["split"] == split and r["n"] > 0]
        n = sum(r["n"] for r in rows) or 1
        lo, hi = bootstrap(rows, reps) if rows else (float("nan"), float("nan"))
        cov_n = [sum(r["cov_n"][i] for r in rows) or 1 for i in range(N_MAX)]
        res[split] = {"requests": len([r for r in per if r["split"] == split]), "scored": len(rows), "steps": n,
                      "tau_A": sum(r["A"] for r in rows) / n, "tau_B": sum(r["B"] for r in rows) / n,
                      **{f"tau_C{k}": sum(r[f"C{k}"] for r in rows) / n for k in KS},
                      "H": h_of(rows), "H_boot95": [lo, hi],
                      "coverage": {str(k): [sum(r["cov"][k][i] for r in rows) / cov_n[i] for i in range(N_MAX)]
                                   for k in KS}}
    hd, hh, lb = res["dev"]["H"], res["holdout"]["H"], res["holdout"]["H_boot95"][0]
    if void_reasons:
        verdict = "VOID"
    elif hd >= 0.25 and hh >= 0.25 and lb >= 0.15:
        verdict = "GO"
    elif hh < 0.10:
        verdict = "NO-GO"
    else:
        verdict = "MONITOR"
    doc = {"schema": "df2-lat-v1", "updated_at": now(), "run_dir": str(run_dir),
           "H_definition": "H = (tau_C16 - tau_B) / tau_B, tau = mean(accepted+1) per draft step, n_max=7",
           "rule": "GO if H>=0.25 dev&holdout and holdout boot95 LB>=0.15; NO-GO if holdout H<0.10; else MONITOR; "
                   "VOID if arm B fails server accepted-count parity on any request",
           "bootstrap_reps": reps, "verdict": verdict, "results": res, "parity_failures": void_reasons,
           "per_request": [{k: v for k, v in r.items() if k != "cov"} for r in per]}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(out_path)
    print(f"VERDICT {verdict}: H_dev={hd:.3f} H_holdout={hh:.3f} LB95={lb:.3f} -> {out_path}")
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", default=DEF_BIN)
    ap.add_argument("--target", default=DEF_TARGET)
    ap.add_argument("--draft", default=DEF_DRAFT)
    ap.add_argument("--dev-prompts", help="JSONL, 12 DF2-4 olympiadbench prompts")
    ap.add_argument("--holdout-prompts", help="JSONL, >=36 disjoint agentic replay turns")
    ap.add_argument("--run-dir", default=f"/mnt/raid0/llm/tmp/df2-lat-{datetime.now():%Y%m%d-%H%M%S}")
    ap.add_argument("--out", default=str(DEF_OUT))
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--extra-arg", action="append", default=[], help="extra llama-server arg (repeatable)")
    ap.add_argument("--analyze-only", metavar="RUN_DIR")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.analyze_only:
        analyze(Path(a.analyze_only), Path(a.out), a.bootstrap, a.max_tokens)
        return
    if not (a.dev_prompts and a.holdout_prompts):
        ap.error("--dev-prompts and --holdout-prompts are required")
    nd, nh = len(load_prompts(a.dev_prompts)), len(load_prompts(a.holdout_prompts))
    if nd != 12 or nh < 36:
        ap.error(f"DF2-LAT needs 12 dev and >=36 holdout prompts (got {nd}/{nh})")
    if not a.inner and not a.no_lock:
        cmd = [REGION_LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive", "--",
               "taskset", "-c", "16-23", "nice", "-n", "19", sys.executable, os.path.abspath(__file__),
               *sys.argv[1:], "--inner", "--run-dir", a.run_dir]
        os.execv(REGION_LOCK, cmd)
    run_dir = Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    run_server(a, run_dir)
    analyze(run_dir, Path(a.out), a.bootstrap, a.max_tokens)


if __name__ == "__main__":
    main()
