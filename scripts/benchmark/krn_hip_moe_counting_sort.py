#!/usr/bin/env python3
"""KRN-HIP-MOE-COUNTING-SORT-1: static audit, reference sort, ABBA evaluator.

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


def audit_counting_sort_tree(repo_dir) -> dict:
    repo = Path(repo_dir)
    hdr = _read(repo, "ggml/src/ggml-cuda/mmid-counting-sort.h")
    cu = _read(repo, "ggml/src/ggml-cuda/ggml-cuda.cu")
    both = hdr + "\n" + cu
    checks = {
        "two_pass_counting_sort": "expert_offsets" in both and "tokens_per_expert" in both,
        "assert_expert_bound": bool(re.search(r"GGML_ASSERT\s*\([^;]*(?:expert_to_use|id)[^;]*<[^;]*\)", both)),
        "skip_negative_one": bool(re.search(r"(?:<\s*0|>=\s*0|==\s*-1)", hdr)) and "-1" in hdr + cu,
        "env_toggle": "GGML_HIP_MOE_COUNTING_SORT" in both,
    }
    return {"checks": checks, "pass": all(checks.values()),
            "failed": sorted(k for k, v in checks.items() if not v)}


def naive_sort_reference(ids_2d, n_experts, ne11):
    out = []
    for e in range(n_experts):
        rows = []
        for t, row in enumerate(ids_2d):
            for k, eid in enumerate(row):
                if eid == e:
                    rows.append((t, k, k % ne11))
        out.append(rows)
    return out


def counting_sort_reference(ids_2d, n_experts, ne11) -> dict:
    """Two-pass O(T*k + E) counting sort; -1 slots are skipped."""
    tokens_per_expert = [0] * n_experts
    for row in ids_2d:
        for eid in row:
            if eid == -1:
                continue
            if not 0 <= eid < n_experts:
                raise ValueError(f"expert id {eid} out of range [0,{n_experts})")
            tokens_per_expert[eid] += 1
    expert_offsets = [0] * (n_experts + 1)
    for e in range(n_experts):
        expert_offsets[e + 1] = expert_offsets[e] + tokens_per_expert[e]
    cursor = list(expert_offsets[:n_experts])
    sorted_rows = [None] * expert_offsets[n_experts]
    for t, row in enumerate(ids_2d):
        for k, eid in enumerate(row):
            if eid == -1:
                continue
            sorted_rows[cursor[eid]] = (t, k, k % ne11)
            cursor[eid] += 1
    per_expert = [sorted_rows[expert_offsets[e]:expert_offsets[e + 1]] for e in range(n_experts)]
    return {"tokens_per_expert": tokens_per_expert, "expert_offsets": expert_offsets,
            "sorted": sorted_rows, "per_expert": per_expert,
            "matches_naive": per_expert == naive_sort_reference(ids_2d, n_experts, ne11)}


def evaluate_counting_sort_abba(tbo_passed, baseline_runs, candidate_runs) -> dict:
    """Runs: dicts {tok_s, tokens}. GO requires 100% TBO, 100% greedy match, speedup >= 0%."""
    if not baseline_runs or len(baseline_runs) != len(candidate_runs):
        return {"verdict": "DROP", "reason": "empty or unpaired runs"}
    if not tbo_passed:
        return {"verdict": "DROP", "reason": "MUL_MAT_ID TBO not 100% pass"}
    pairs = list(zip(baseline_runs, candidate_runs))
    exact = [b.get("tokens") is not None and b.get("tokens") == c.get("tokens") for b, c in pairs]
    match_pct = 100.0 * sum(exact) / len(exact)
    speedups = [100.0 * (c["tok_s"] / b["tok_s"] - 1.0) for b, c in pairs]
    mean = sum(speedups) / len(speedups)
    res = {"pairs": len(pairs), "greedy_match_pct": match_pct, "speedup_pct": speedups,
           "speedup_pct_mean": mean}
    if match_pct < 100.0:
        res.update(verdict="DROP", reason="greedy token mismatch")
    elif mean < 0.0:
        res.update(verdict="DROP", reason="regression")
    else:
        res.update(verdict="GO", reason="TBO pass, exact tokens, no regression")
    return res


def _parse_bench_tps(text: str) -> float:
    try:
        rows = json.loads(text)
        if isinstance(rows, list) and rows:
            tg = [r for r in rows if int(r.get("n_gen", 0)) > 0]
            pick = tg[-1] if tg else rows[-1]
            return float(pick.get("avg_ts", 0.0))
    except Exception:
        pass
    m = re.findall(r"([0-9.]+)\s*±\s*[0-9.]+", text) or re.findall(r"tg\d+\s*\|\s*([0-9.]+)", text)
    return float(m[-1]) if m else 0.0


def run_live(bin_dir, model, out) -> dict:
    bd = assert_experimental_path(bin_dir)
    assert_experimental_path(model)
    rc, txt = _run([os.path.join(bd, "test-backend-ops"), "-o", "MUL_MAT_ID"])
    tbo = rc == 0 and "FAIL" not in txt
    base, cand = [], []
    prompt = "Explain why counting sort runs in O(n + k) time in one concise paragraph."
    for order in ("AB", "BA"):
        for arm in order:
            val = "0" if arm == "A" else "1"
            rc_b, txt_b = _run(
                [os.path.join(bd, "llama-bench"), "-m", model, "-p", "512", "-n", "64", "-r", "3", "-o", "json"],
                {"GGML_HIP_MOE_COUNTING_SORT": val},
            )
            rc_g, txt_g = _run(
                [
                    os.path.join(bd, "llama-cli"), "-m", model, "-ngl", "99",
                    "-p", prompt, "-n", "32", "--temp", "0", "--top-k", "1", "-s", "1",
                    "--no-display-prompt", "--single-turn",
                ],
                {"GGML_HIP_MOE_COUNTING_SORT": val},
            )
            run = {
                "tok_s": _parse_bench_tps(txt_b),
                "tokens": txt_g.strip() if rc_g == 0 else None,
                "rc": rc_b,
                "greedy_rc": rc_g,
            }
            (base if arm == "A" else cand).append(run)
    return evaluate_counting_sort_abba(tbo, base, cand)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline-preflight", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--confirm-mi210-unlocked", action="store_true")
    ap.add_argument("--llama-src")
    ap.add_argument("--bin-dir")
    ap.add_argument("--model")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        out = assert_experimental_path(a.out)
        if a.live:
            require_live_confirmation(a.confirm_mi210_unlocked)
            if not (a.bin_dir and a.model):
                raise SafetyError("--live needs --bin-dir and --model")
            res = run_live(a.bin_dir, a.model, out)
        elif a.offline_preflight:
            if not a.llama_src:
                raise SafetyError("--offline-preflight needs --llama-src")
            res = audit_counting_sort_tree(assert_experimental_path(a.llama_src))
        else:
            raise SafetyError("choose --offline-preflight or --live")
    except SafetyError as e:
        print(f"SAFETY: {e}", file=sys.stderr)
        return 2
    Path(out).write_text(json.dumps(res, indent=2))
    return 0 if res.get("pass", res.get("verdict") == "GO") else 1


if __name__ == "__main__":
    sys.exit(main())
