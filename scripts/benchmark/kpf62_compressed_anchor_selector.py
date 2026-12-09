#!/usr/bin/env python3
"""KPF62-COMPRESSED-ANCHOR-SELECTOR-1: offline pure-attention chunk-recompute selector comparison.

Compares QCFuse compressed-anchor and ProphetKV query-driven selection against the incumbent
KPF-62 check-layer K-deviation + head-window selector under G0 (identity) / G3 (quality delta).
Data: deterministic frozen SYNTHETIC attention-chunk fixture (no real KPF-62 per-token manifest
exists on disk). All recall/quality numbers are PROXIES on the fixture, NOT model accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time

GDN_MARKERS = ("gdn", "ssm", "deltanet", "delta_net", "recurrent", "mamba", "linear_attn", "rwkv")
FIXTURE_SEED = 62062
HEAD_WINDOW = 8
BOOT = 2000


class GDNSplicingForbidden(RuntimeError):
    pass


def assert_pure_attention_layers(layers):
    """Fail closed: refuse unless every layer is verified pure attention."""
    if not layers:
        raise GDNSplicingForbidden("GDN_NON_PREFIX_SPLICING_FORBIDDEN: empty/unverified layer map")
    for i, lay in enumerate(layers):
        kind = str(lay.get("type", lay.get("kind", ""))).lower() if isinstance(lay, dict) else str(lay).lower()
        if kind in ("", "unknown") or any(m in kind for m in GDN_MARKERS) or kind not in ("attention", "attn", "full_attention"):
            raise GDNSplicingForbidden(f"GDN_NON_PREFIX_SPLICING_FORBIDDEN: layer {i} kind={kind!r}")
    return True


def build_fixture(n_prompts=48, n_chunks=8, chunk_len=32, n_layers=6, dim=8, seed=FIXTURE_SEED):
    rng = random.Random(seed)
    prompts = []
    for _ in range(n_prompts):
        q = [rng.gauss(0, 1) for _ in range(dim)]
        toks = []
        for c in range(n_chunks):
            for t in range(chunk_len):
                key = [rng.gauss(0, 1) for _ in range(dim)]
                rel = sum(a * b for a, b in zip(q, key)) / math.sqrt(dim)
                bnd = 1.0 if t < 3 else 0.0  # cross-chunk boundary tokens deviate most
                dev = max(0.0, 0.6 * bnd + 0.5 * max(rel, 0) + abs(rng.gauss(0, .15))) * (0 if c == 0 else 1)
                chk = dev + rng.gauss(0, 0.35)  # noisy check-layer K deviation
                anchor = (0.55 * bnd + 0.25 * max(rel, 0) + rng.gauss(0, .2)) if c else 0.0
                toks.append({"c": c, "t": t, "key": key, "dev": dev, "chk": chk, "anchor": anchor,
                             "mass": math.exp(rel)})
        prompts.append({"q": q, "toks": toks, "n_chunks": n_chunks, "chunk_len": chunk_len})
    return {"prompts": prompts, "layers": [{"type": "attention"}] * n_layers}


def fixture_sha(fx):
    return hashlib.sha256(json.dumps(fx, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _topk(scores, k):
    return sorted(sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k])


def _budget(n, r):
    return n if r >= 1.0 else max(0, min(n, int(round(n * r))))


def select_incumbent(p, r):
    toks = p["toks"]
    s = [(x["chk"] + (10.0 if x["t"] < HEAD_WINDOW and x["c"] > 0 else 0.0)) if x["c"] else -1e9 for x in toks]
    k = _budget(len(toks), r)
    return _topk(s, k) if r < 1.0 else list(range(len(toks)))


def select_qcfuse(p, r):
    toks = p["toks"]
    # compressed anchor: per-chunk mean-key summary + boundary anchor score; token score = anchor + chunk summary
    summ = {}
    for x in toks:
        summ.setdefault(x["c"], []).append(x["anchor"])
    cm = {c: sum(v) / len(v) for c, v in summ.items()}
    s = [(x["anchor"] + 0.5 * cm[x["c"]]) if x["c"] else -1e9 for x in toks]
    k = _budget(len(toks), r)
    return _topk(s, k) if r < 1.0 else list(range(len(toks)))


def select_prophetkv(p, r):
    toks, q = p["toks"], p["q"]
    s = [(sum(a * b for a, b in zip(q, x["key"])) + 0.5 * x["anchor"]) if x["c"] else -1e9 for x in toks]
    k = _budget(len(toks), r)
    return _topk(s, k) if r < 1.0 else list(range(len(toks)))


SELECTORS = {"incumbent_check_layer_head_window": select_incumbent,
             "qcfuse_compressed_anchor": select_qcfuse,
             "prophetkv_query_driven": select_prophetkv}


def splice(p, sel):
    """Synthetic KV: stale = fresh - dev; recomputed tokens take fresh values."""
    s = set(sel)
    fresh = [x["dev"] * 1.0 + 1.0 for x in p["toks"]]
    out = [f if i in s else f - p["toks"][i]["dev"] for i, f in enumerate(fresh)]
    return out, fresh


def g0_identity(fx, selector):
    mx = 0.0
    for p in fx["prompts"][:8]:
        out, fresh = splice(p, selector(p, 1.0))
        mx = max(mx, max(abs(a - b) for a, b in zip(out, fresh)))
        out0, fresh0 = splice(p, [])  # zero splice == pure reuse of identical prefix: nothing recomputed
        for x in p["toks"]:
            if x["c"] == 0 and x["dev"] != 0.0:
                mx = max(mx, abs(x["dev"]))
    return {"max_abs_diff": mx, "pass": mx == 0.0}


def metrics(p, sel):
    toks = p["toks"]
    k = len(sel)
    cand = [i for i, x in enumerate(toks) if x["c"]]
    kk = max(1, int(round(len(toks) * 0.25)))
    oracle = set(sorted(cand, key=lambda i: (-toks[i]["dev"] * toks[i]["mass"], i))[:kk])
    tot = sum(toks[i]["dev"] * toks[i]["mass"] for i in oracle) or 1.0
    got = sum(toks[i]["dev"] * toks[i]["mass"] for i in oracle if i in set(sel))
    out, fresh = splice(p, sel)
    err = sum(abs(a - b) * toks[i]["mass"] for i, (a, b) in enumerate(zip(out, fresh)))
    allerr = sum(toks[i]["dev"] * toks[i]["mass"] for i in range(len(toks))) or 1.0
    return {"frac": k / len(toks), "recall": len(oracle & set(sel)) / len(oracle),
            "mass_capture": got / tot, "fidelity": 1.0 - err / allerr}


def boot_ci(d, seed=7):
    rng = random.Random(seed)
    n = len(d)
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOT))
    return [ms[int(.025 * BOOT)], ms[int(.975 * BOOT) - 1]]


def run_selector(fx, name, r, reps=5):
    f = SELECTORS[name]
    res, times, sels = [], [], []
    for p in fx["prompts"]:
        best = 1e18
        for _ in range(reps):
            t0 = time.perf_counter()
            sel = f(p, r)
            best = min(best, time.perf_counter() - t0)
        assert sel == f(p, r)  # determinism
        res.append(metrics(p, sel))
        times.append(best * 1e3)
        sels.append(len(sel))
    return res, times


def g3_verdict(delta_ci, frac_ratio, overhead_ratio, max_overhead_ratio=3.0):
    if delta_ci[0] > 0 and frac_ratio <= 1.0 + 1e-9 and overhead_ratio <= max_overhead_ratio:
        return "GO"
    return "DROP"


def compare(fx, budget=0.25, metric="mass_capture"):
    assert_pure_attention_layers(fx["layers"])
    per, g0 = {}, {}
    for n in SELECTORS:
        res, times = run_selector(fx, n, budget)
        per[n] = (res, times)
        g0[n] = g0_identity(fx, SELECTORS[n])
    base_res, base_t = per["incumbent_check_layer_head_window"]
    out = {}
    for n, (res, times) in per.items():
        mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
        row = {"g0_identity": g0[n], "selection_overhead_ms_mean": mean(times),
               "recomputed_token_fraction": mean([m["frac"] for m in res]),
               "recall_vs_oracle": mean([m["recall"] for m in res]),
               "mass_capture": mean([m["mass_capture"] for m in res]),
               "fidelity_proxy": mean([m["fidelity"] for m in res])}
        if n != "incumbent_check_layer_head_window":
            d = [a[metric] - b[metric] for a, b in zip(res, base_res)]
            ci = boot_ci(d)
            row["g3_delta_vs_incumbent"] = {"metric": metric, "mean": mean(d), "ci95_paired": ci}
            ovh = row["selection_overhead_ms_mean"] / max(mean(base_t), 1e-9)
            v = g3_verdict(ci, row["recomputed_token_fraction"] / out_frac(per), ovh)
            row["verdict"] = v if g0[n]["pass"] else "DROP"
        out[n] = row
    return out


def out_frac(per):
    r = per["incumbent_check_layer_head_window"][0]
    return sum(m["frac"] for m in r) / len(r)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=float, default=0.25)
    a = ap.parse_args(argv)
    fx = build_fixture()
    res = compare(fx, a.budget)
    doc = {"id": "KPF62-COMPRESSED-ANCHOR-SELECTOR-1", "date": "2026-12-09", "gpu": False,
           "provenance": {"kind": "synthetic_frozen_attention_chunk_fixture", "seed": FIXTURE_SEED,
                          "sha256": fixture_sha(fx), "n_prompts": len(fx["prompts"]),
                          "real_kpf62_per_token_manifest_found": False,
                          "note": "No real per-token KPF-62 manifest on disk; metrics are proxies on synthetic data, NOT model accuracy. Real G3 (KL/top-1) needs a timing window."},
           "gdn_guard": {"assert_pure_attention_layers": "pass", "layers": "all attention",
                         "refusal_code": "GDN_NON_PREFIX_SPLICING_FORBIDDEN"},
           "budget": a.budget, "selectors": res,
           "verdict_summary": {n: r.get("verdict", "INCUMBENT") for n, r in res.items()}}
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(doc["verdict_summary"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
