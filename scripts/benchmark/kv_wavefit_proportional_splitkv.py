#!/usr/bin/env python3
"""KV-WAVEFIT-PROPORTIONAL-SPLITKV-1: static audit, WaveFit planner reference, ABBA evaluator.

--offline-preflight is zero-GPU. --live requires --confirm-mi210-unlocked.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

PRODUCTION_ROOT = "/mnt/raid0/llm/kernels/production"
LIVE_PORTS = frozenset({8070, 8083, 8198, 8102, 8099, 8000, 9000})
PORT_RANGE = range(18300, 18400)


class SafetyError(RuntimeError):
    pass


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def _production_roots() -> list[str]:
    roots = [PRODUCTION_ROOT, os.path.realpath(PRODUCTION_ROOT)]
    try:
        for ent in os.scandir(PRODUCTION_ROOT):
            roots.append(os.path.realpath(ent.path))
    except OSError:
        pass
    return sorted(set(roots))


def assert_experimental_path(path) -> str:
    raw = os.fspath(path)
    lex = os.path.abspath(raw)
    real = os.path.realpath(raw)
    for cand in (lex, real):
        for root in _production_roots():
            if _under(cand, root):
                raise SafetyError(f"refusing production path: {raw} -> {cand}")
    return real


def assert_experimental_port(port) -> int:
    p = int(port)
    if p in LIVE_PORTS:
        raise SafetyError(f"refusing live port {p}")
    if p not in PORT_RANGE:
        raise SafetyError(f"port {p} outside 18300..18399")
    return p


def require_live_confirmation(confirm: bool) -> None:
    if not confirm:
        raise SafetyError("--live requires --confirm-mi210-unlocked")


def _read(repo: Path, rel: str) -> str:
    try:
        return (repo / rel).read_text(errors="replace")
    except OSError:
        return ""


def _run(cmd, env_extra=None, timeout=3600):
    env = dict(os.environ)
    env.update(env_extra or {})
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, check=False)
    return p.returncode, p.stdout + p.stderr

WAVE_BUDGETS = (1, 2, 3, 4, 6, 8)
MIN_CTA_TOL = 0.015


def audit_wavefit_tree(repo_dir) -> dict:
    repo = Path(repo_dir)
    d = "ggml/src/ggml-cuda/"
    wf = _read(repo, d + "fattn-wavefit.h")
    common = _read(repo, d + "fattn-common.cuh")
    vec = _read(repo, d + "fattn-vec.cuh")
    allt = "\n".join((wf, common, vec))
    checks = {
        "p_max_binary_search": bool(re.search(r"P_max|p_max", wf)) and bool(re.search(r"\blo\b[^;]*\bhi\b|binary", wf, re.I)),
        "wave_budgets": all(re.search(rf"\b{b}\b", wf) for b in WAVE_BUDGETS) and bool(re.search(r"wave", wf, re.I)),
        "min_cta_tiebreak": bool(re.search(r"0\.015|1\.5\s*%|tie_pct\s*=\s*1\.5", wf)),
        "env_default_off": bool(re.search(r"GGML_HIP_FATTN_WAVEFIT", allt)) and bool(
            re.search(r"GGML_HIP_FATTN_WAVEFIT\"?\)?[^}]*(?:\?|==|!=|atoi|getenv)", allt, re.S)),
        "inplace_atomic_merge": "GGML_HIP_FATTN_WAVEFIT_INPLACE" in allt and "atomic" in allt.lower(),
    }
    return {"checks": checks, "pass": all(checks.values()),
            "failed": sorted(k for k, v in checks.items() if not v)}


def _ceil_div(a, b):
    return -(-a // b)


def wavefit_plan_reference(seq_ntiles_kv, ntiles_per_seq, max_blocks_per_sm, nsm=104) -> dict:
    """Pick wave budget W in WAVE_BUDGETS; total CTAs <= W*nsm*max_blocks_per_sm.

    P_max (max splits per sequence) found by binary search; splits are allocated
    proportionally to KV tiles. Among budgets, choose the fewest CTAs unless a
    larger budget saves >1.5% of the CTA-weighted critical path... (min-CTA tie-break:
    any candidate within 1.5% of the best critical path picks the smallest CTA count).
    """
    n = len(seq_ntiles_kv)
    if n == 0:
        raise ValueError("empty batch")
    tiles = [max(1, int(t)) for t in seq_ntiles_kv]
    per_sm = max(1, int(max_blocks_per_sm))

    def alloc(budget_ctas, pmax):
        tot = sum(tiles)
        return [max(1, min(pmax, t, int(budget_ctas * t / tot))) for t in tiles]

    def crit(splits):
        return max(_ceil_div(t, s) for t, s in zip(tiles, splits))

    cands = []
    for w in WAVE_BUDGETS:
        budget = w * nsm * per_sm
        lo, hi = 1, max(tiles)
        while lo < hi:  # binary search largest P_max whose total CTAs fit the budget
            mid = (lo + hi + 1) // 2
            if sum(alloc(budget, mid)) * max(1, ntiles_per_seq) <= budget:
                lo = mid
            else:
                hi = mid - 1
        p_max = lo
        splits = alloc(budget, p_max)
        ctas = sum(splits) * max(1, ntiles_per_seq)
        if ctas > budget:
            splits, ctas = [1] * n, n * max(1, ntiles_per_seq)
        cands.append({"waves": w, "p_max": p_max, "splits": splits, "ctas": ctas, "crit": crit(splits)})
    best_crit = min(c["crit"] for c in cands)
    ok = [c for c in cands if c["crit"] <= best_crit * (1.0 + MIN_CTA_TOL)]
    chosen = min(ok, key=lambda c: (c["ctas"], c["waves"]))
    return {"chosen": chosen, "candidates": cands}


def evaluate_wavefit_abba(tbo_passed, baseline_runs, candidate_runs) -> dict:
    """Runs: dicts {latency_ms, bw_gbs, tokens, kld(optional)}. GO needs TBO 100%, parity, latency not worse."""
    if not baseline_runs or len(baseline_runs) != len(candidate_runs):
        return {"verdict": "DROP", "reason": "empty or unpaired runs"}
    if not tbo_passed:
        return {"verdict": "DROP", "reason": "FLASH_ATTN_EXT TBO not 100% pass"}
    pairs = list(zip(baseline_runs, candidate_runs))
    exact = [b.get("tokens") is not None and b.get("tokens") == c.get("tokens") for b, c in pairs]
    match_pct = 100.0 * sum(exact) / len(exact)
    dlat = [100.0 * (b["latency_ms"] - c["latency_ms"]) / b["latency_ms"] for b, c in pairs]
    dbw = [c["bw_gbs"] - b["bw_gbs"] for b, c in pairs]
    res = {"pairs": len(pairs), "greedy_match_pct": match_pct, "latency_gain_pct": dlat,
           "latency_gain_pct_mean": sum(dlat) / len(dlat), "bw_delta_gbs": dbw,
           "bw_delta_gbs_mean": sum(dbw) / len(dbw)}
    if match_pct < 100.0:
        res.update(verdict="DROP", reason="greedy/KLD parity failure")
    elif res["latency_gain_pct_mean"] < 0.0:
        res.update(verdict="DROP", reason="latency regression")
    else:
        res.update(verdict="GO", reason="TBO pass, parity, latency not worse")
    return res


def _wait_health(port: int, proc: subprocess.Popen, timeout_s: int = 300) -> None:
    import time
    import urllib.request

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise TimeoutError(f"llama-server on port {port} not healthy in {timeout_s}s")


def _post_completion(port: int, prompt: str, n_predict: int = 32) -> dict:
    import urllib.request

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        json.dumps({
            "prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
            "top_k": 1, "seed": 1, "cache_prompt": False,
        }).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def _mixed_prompt(n_tokens: int) -> str:
    unit = "Alpha beta gamma delta epsilon record 91. "
    return "Doc:\n" + unit * max(8, n_tokens // 9) + "\nReply with the record number:"


def run_live(bin_dir, model, port, out) -> dict:
    import concurrent.futures

    bd = assert_experimental_path(bin_dir)
    assert_experimental_path(model)
    assert_experimental_port(port)
    rc, txt = _run([os.path.join(bd, "test-backend-ops"), "-o", "FLASH_ATTN_EXT"])
    tbo = rc == 0 and "FAIL" not in txt
    mixed_lens = [512, 1024, 8192, 32768]
    prompts = [_mixed_prompt(n) for n in mixed_lens]
    base, cand = [], []
    for order in ("AB", "BA"):
        for arm in order:
            val = "0" if arm == "A" else "1"
            env = {**os.environ, "GGML_HIP_FATTN_WAVEFIT": val}
            cmd = [
                os.path.join(bd, "llama-server"), "--host", "127.0.0.1", "--port", str(port),
                "-m", model, "-ngl", "99", "-c", "65536", "--parallel", "4",
                "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
            ]
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                _wait_health(port, proc)
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    resps = list(ex.map(lambda p: _post_completion(port, p, 32), prompts))
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            pred_ms = [float(r.get("timings", {}).get("predicted_per_token_ms", 0.0)) for r in resps]
            mean_ms = sum(pred_ms) / max(len(pred_ms), 1)
            run = {
                "latency_ms": mean_ms,
                "bw_gbs": (1000.0 / mean_ms) if mean_ms > 0 else 0.0,
                "tokens": [r.get("content", "") for r in resps],
                "rc": proc.returncode,
                "port": port,
                "mixed_lens": mixed_lens,
            }
            (base if arm == "A" else cand).append(run)
    return evaluate_wavefit_abba(tbo, base, cand)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline-preflight", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--confirm-mi210-unlocked", action="store_true")
    ap.add_argument("--llama-src")
    ap.add_argument("--bin-dir")
    ap.add_argument("--model")
    ap.add_argument("--port", type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        out = assert_experimental_path(a.out)
        if a.live:
            require_live_confirmation(a.confirm_mi210_unlocked)
            if not (a.bin_dir and a.model and a.port):
                raise SafetyError("--live needs --bin-dir, --model, --port")
            res = run_live(a.bin_dir, a.model, a.port, out)
        elif a.offline_preflight:
            if not a.llama_src:
                raise SafetyError("--offline-preflight needs --llama-src")
            res = audit_wavefit_tree(assert_experimental_path(a.llama_src))
        else:
            raise SafetyError("choose --offline-preflight or --live")
    except SafetyError as e:
        print(f"SAFETY: {e}", file=sys.stderr)
        return 2
    Path(out).write_text(json.dumps(res, indent=2))
    return 0 if res.get("pass", res.get("verdict") == "GO") else 1


if __name__ == "__main__":
    sys.exit(main())
