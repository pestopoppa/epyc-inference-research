#!/usr/bin/env python3
"""QSA-GVR-SELF-SAMPLE-TOPK-1 CPU leg: AVX-512 256-bin Top-K bench driver + LiteDSA 16-query KV-union replay."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

K = 2048


def load_scores(path, n):
    return np.fromfile(path, dtype=np.float32).reshape(-1, n)


def topk_set(row, k=K):
    """Index set of the k largest entries; ties broken by lowest index (set-level replay)."""
    return np.argsort(-row, kind="stable")[:k]


def union_stats(rows, k=K, group=16):
    """Per group of consecutive rows: |U|/k, dedup factor group*k/|U|, DRAM read reduction vs independent gather."""
    ratios = []
    for s in range(0, len(rows) - group + 1, group):
        u = np.unique(np.concatenate([topk_set(r, k) for r in rows[s:s + group]]))
        ratios.append(len(u) / k)
    r = np.asarray(ratios)
    if r.size == 0:
        return None
    return {
        "groups": int(r.size),
        "union_over_k_mean": round(float(r.mean()), 4),
        "union_over_k_min": round(float(r.min()), 4),
        "union_over_k_max": round(float(r.max()), 4),
        "dedup_factor_mean": round(float(group / r.mean()), 4),
        "dram_read_reduction_pct": round(float(100 * (1 - r.mean() / group)), 3),
    }


def run_bench(bench, path, n, rows, stride, reps):
    out = subprocess.run([bench, str(path), str(rows), str(n), str(K), str(stride), str(reps)],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", default="/mnt/raid0/llm/tmp/qsa_gvr_score_dumps")
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    res = {"k": K, "dumps": {}, "cases": []}
    for ctx in ("ctx32k", "ctx256k"):
        d = Path(a.dumps) / ctx
        for layer in (3, 39):
            for step in (0, 3, 7):
                p = next(d.glob(f"indexer_score_tokens-{layer}_step{step:03d}_r2048_c*.bin"))
                n = int(re.search(r"_c(\d+)\.bin", p.name).group(1))
                sc = load_scores(p, n)
                sha = hashlib.sha256(sc.tobytes()).hexdigest()[:12]
                res["dumps"][f"{ctx}/L{layer}/s{step}"] = {"n": n, "sha12": sha, "nan": int(np.isnan(sc).sum()),
                                                            "finite_frac": round(float(np.isfinite(sc).mean()), 4)}
                b = run_bench(a.bench, p, n, a.rows, 2048 // a.rows, a.reps)
                b["speedup_hist256_vs_legacy"] = round(b["us_row_legacy"] / b["us_row_hist256"], 4)
                b["speedup_radix11_vs_legacy"] = round(b["us_row_legacy"] / b["us_row_radix11"], 4)
                sel = sc[2048 - 16 * 16:]  # last 256 rows = 16 groups of 16 consecutive queries
                lit = union_stats(list(sel))
                res["cases"].append({"ctx": ctx, "layer": layer, "step": step, "n": n, "bench": b, "litedsa": lit})
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
