#!/usr/bin/env python3
"""Live end-to-end MI210 Q8_0 verification for KVC-GATESIGHT-FUSED-EXTRACT-1.

Exercises the native in-context GDN capture + `POST /slots/0?action=compact` with
`{"selector": "gatesight", "keep_ratio": 0.5, "keep_first": 8}` (ZERO external keep-list
or offline feature dump!):
  1. 60-item ea_pool_60items.json retrieval parity (full vs native selector="gatesight" @ keep=0.5),
     measuring strict/lenient hit counts, teacher-forced top-20 KL, n_evicted, and live gatesight_score_ms.
  2. Live 32k (32,768 tok) and 60k (60,000 tok) paired full vs gatesight@0.5 decode tok/s (tg64),
     teacher-forced top-20 KL over 64 continuation tokens, and live gatesight_score_ms.
"""
import argparse
import hashlib
import json
import math
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, "/mnt/raid0/llm/epyc-inference-research/scripts/benchmark")
from niah_scorer import score_lenient, score_strict  # noqa: E402

POOL = Path("/mnt/raid0/llm/tmp/s1_ea_pool_screen/ea_pool_60items.json")
PREFIX_32K = Path("/mnt/raid0/llm/tmp/s2_gatesight_prep/prefixes/prefix_32k_mixed.txt")
PREFIX_16K = Path("/mnt/raid0/llm/tmp/s2_gatesight_prep/prefixes/prefix_16k_lookup.txt")
PREFIX_8K = Path("/mnt/raid0/llm/tmp/s2_gatesight_prep/prefixes/prefix_8k_niah.txt")


class Http:
    def __init__(self, base, timeout=600):
        self.base = base.rstrip("/")
        self.timeout = timeout

    def post(self, path, body):
        req = urllib.request.Request(
            f"{self.base}/{path.lstrip('/')}",
            data=json.dumps(body, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def get(self, path):
        with urllib.request.urlopen(f"{self.base}/{path.lstrip('/')}", timeout=self.timeout) as r:
            return json.loads(r.read())


def topk_kl(ref_logp, test_logp):
    toks = sorted(set(ref_logp) & set(test_logp))
    if not toks:
        return float("nan")
    r = np.array([ref_logp[t] for t in toks], dtype=np.float64)
    t = np.array([test_logp[t] for t in toks], dtype=np.float64)
    r = np.exp(r - r.max())
    r /= r.sum()
    t = np.exp(t - t.max())
    t /= t.sum()
    return float((r * (np.log(r + 1e-30) - np.log(t + 1e-30))).sum())


def steps_of(resp):
    cp = resp["completion_probabilities"]
    return [int(e["id"]) for e in cp], [{int(t["id"]): float(t["logprob"]) for t in e["top_logprobs"]} for e in cp]


def sampling(**kw):
    return dict(temperature=0.0, seed=42, cache_prompt=True, id_slot=0, **kw)


def teacher_forced_kl(http, prompt_ids, answer_ids, ref_steps, n_probs=20):
    kls = []
    for t in range(len(answer_ids)):
        r = http.post(
            "completion",
            {
                "prompt": prompt_ids + answer_ids[:t],
                "n_predict": 1,
                "n_probs": n_probs,
                "post_sampling_probs": False,
                **sampling(),
            },
        )
        kls.append(topk_kl(ref_steps[t], steps_of(r)[1][0]))
    return kls


def run_60_items(http, limit=60, keep=0.5, keep_first=8):
    raw = POOL.read_bytes()
    pool_sha = hashlib.sha256(raw).hexdigest()
    parsed = json.loads(raw)
    items = (parsed["items"] if isinstance(parsed, dict) else parsed)[:limit]
    rows = []
    for idx, it in enumerate(items):
        ids = http.post("tokenize", {"content": it["prefix"], "add_special": False, "parse_special": True})["tokens"]
        suffix = http.post("tokenize", {"content": it["suffix"], "add_special": False, "parse_special": True})["tokens"]
        # 1) Full baseline
        http.post("slots/0?action=erase", {})
        ref = http.post(
            "completion",
            {"prompt": ids + suffix, "n_predict": 48, "n_probs": 20, "post_sampling_probs": False, **sampling()},
        )
        ans, ref_steps = steps_of(ref)
        full_strict = bool(score_strict(ref["content"], it["expected"]))
        full_lenient = bool(score_lenient(ref["content"], it["expected"]))

        # 2) Native fused selector="gatesight" greedy
        http.post("slots/0?action=erase", {})
        http.post("completion", {"prompt": ids, "n_predict": 1, **sampling()})
        cr = http.post("slots/0?action=compact", {"selector": "gatesight", "keep_ratio": keep, "keep_first": keep_first})
        gs_resp = http.post("completion", {"prompt": ids + suffix, "n_predict": 48, **sampling()})
        gs_strict = bool(score_strict(gs_resp["content"], it["expected"]))
        gs_lenient = bool(score_lenient(gs_resp["content"], it["expected"]))

        # 3) Native fused selector="gatesight" teacher-forced top-20 KL
        http.post("slots/0?action=erase", {})
        http.post("completion", {"prompt": ids, "n_predict": 1, **sampling()})
        cr2 = http.post("slots/0?action=compact", {"selector": "gatesight", "keep_ratio": keep, "keep_first": keep_first})
        kls = teacher_forced_kl(http, ids + suffix, ans, ref_steps)
        kl_mean = float(np.nanmean(kls)) if kls else float("nan")

        row = {
            "id": it["id"],
            "kind": it["kind"],
            "n_tok": len(ids),
            "full_strict": full_strict,
            "full_lenient": full_lenient,
            "full_response": ref["content"],
            "gs_strict": gs_strict,
            "gs_lenient": gs_lenient,
            "gs_response": gs_resp["content"],
            "n_evicted": cr.get("n_evicted"),
            "gatesight_score_ms": cr.get("gatesight_score_ms"),
            "gatesight_score_ms_tf": cr2.get("gatesight_score_ms"),
            "kl_mean": kl_mean,
            "n_answer_tokens": len(ans),
        }
        rows.append(row)
        if idx == 0:
            print(f"SMOKE0 {it['id']}: n_evicted={row['n_evicted']} score_ms={row['gatesight_score_ms']} "
                  f"full={full_strict} gs={gs_strict} kl={kl_mean:.6g}", flush=True)
            if not row["n_evicted"] or row["n_evicted"] <= 0:
                raise RuntimeError(f"SMOKE0 failed: n_evicted={row['n_evicted']} cr={cr}")
        if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
            print(
                f"PROGRESS {idx+1}/{len(items)}: full={sum(r['full_strict'] for r in rows)}/{len(rows)} "
                f"gs={sum(r['gs_strict'] for r in rows)}/{len(rows)} "
                f"kl_mean={statistics.mean(r['kl_mean'] for r in rows if math.isfinite(r['kl_mean'])):.6f}",
                flush=True,
            )

    score_ms = [r["gatesight_score_ms"] for r in rows if r["gatesight_score_ms"] is not None]
    by_kind = {}
    for k in ("niah", "lookup", "binding"):
        sub = [r for r in rows if r["kind"] == k]
        by_kind[k] = {
            "n": len(sub),
            "full_strict": sum(r["full_strict"] for r in sub),
            "gs_strict": sum(r["gs_strict"] for r in sub),
            "gs_lenient": sum(r["gs_lenient"] for r in sub),
            "kl_mean": float(np.mean([r["kl_mean"] for r in sub])),
        }
    return {
        "pool_sha256": pool_sha,
        "n_items": len(rows),
        "keep_ratio": keep,
        "keep_first": keep_first,
        "full_strict": sum(r["full_strict"] for r in rows),
        "full_lenient": sum(r["full_lenient"] for r in rows),
        "gs_strict": sum(r["gs_strict"] for r in rows),
        "gs_lenient": sum(r["gs_lenient"] for r in rows),
        "kl_mean": float(np.mean([r["kl_mean"] for r in rows if math.isfinite(r["kl_mean"])])),
        "gatesight_score_ms_p50": statistics.median(score_ms) if score_ms else None,
        "gatesight_score_ms_max": max(score_ms) if score_ms else None,
        "by_kind": by_kind,
        "rows": rows,
    }


def run_long_ctx(http, lengths=(32768, 60000), keep=0.5, keep_first=8, tg_n=64):
    big_text = "\n\n".join([PREFIX_32K.read_text(), PREFIX_16K.read_text(), PREFIX_8K.read_text(), PREFIX_8K.read_text()])
    all_ids = http.post("tokenize", {"content": big_text, "add_special": False, "parse_special": True})["tokens"]
    q_ids = http.post(
        "tokenize",
        {"content": "\n\nSummarize the key technical details above concisely:\n", "add_special": False, "parse_special": True},
    )["tokens"]
    results = []
    for L in lengths:
        if len(all_ids) < L:
            raise RuntimeError(f"need {L} tokens, only got {len(all_ids)}")
        ids = all_ids[:L]
        # Full baseline
        http.post("slots/0?action=erase", {})
        t0 = time.perf_counter()
        ref = http.post(
            "completion",
            {"prompt": ids + q_ids, "n_predict": tg_n, "n_probs": 20, "post_sampling_probs": False, "ignore_eos": True, **sampling()},
        )
        full_wall = time.perf_counter() - t0
        ans, ref_steps = steps_of(ref)
        full_tm = ref.get("timings", {})

        # Native fused gatesight@0.5 decode timing
        http.post("slots/0?action=erase", {})
        http.post("completion", {"prompt": ids, "n_predict": 1, **sampling()})
        t_c0 = time.perf_counter()
        cr = http.post("slots/0?action=compact", {"selector": "gatesight", "keep_ratio": keep, "keep_first": keep_first})
        compact_wall_ms = (time.perf_counter() - t_c0) * 1000.0
        gs_gen = http.post("completion", {"prompt": ids + q_ids, "n_predict": tg_n, "ignore_eos": True, **sampling()})
        gs_tm = gs_gen.get("timings", {})

        # Native fused gatesight@0.5 teacher-forced top-20 KL over the 64 reference continuation tokens
        http.post("slots/0?action=erase", {})
        http.post("completion", {"prompt": ids, "n_predict": 1, **sampling()})
        cr2 = http.post("slots/0?action=compact", {"selector": "gatesight", "keep_ratio": keep, "keep_first": keep_first})
        kls = teacher_forced_kl(http, ids + q_ids, ans, ref_steps)
        rec = {
            "n_tok": L,
            "keep_ratio": keep,
            "n_evicted": cr.get("n_evicted"),
            "gatesight_score_ms": cr.get("gatesight_score_ms"),
            "gatesight_score_ms_rep2": cr2.get("gatesight_score_ms"),
            "compact_http_wall_ms": compact_wall_ms,
            "full_tg_tps": full_tm.get("predicted_per_second"),
            "gs_tg_tps": gs_tm.get("predicted_per_second"),
            "tg_speedup": (gs_tm.get("predicted_per_second", 0) / full_tm.get("predicted_per_second", 1))
            if full_tm.get("predicted_per_second")
            else None,
            "full_pp_tps": full_tm.get("prompt_per_second"),
            "full_wall_s": full_wall,
            "tf_kl_mean_64tok": float(np.nanmean(kls)),
            "tf_kl_p50_64tok": float(np.nanmedian(kls)),
            "n_ref_tokens": len(ans),
        }
        print("LONG_CTX:", json.dumps(rec), flush=True)
        results.append(rec)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:18315")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--long-only", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    http = Http(args.server)
    props = http.get("props")
    t0 = time.perf_counter()
    res60 = None if args.long_only else run_60_items(http, limit=args.limit, keep=0.5, keep_first=8)
    long_res = run_long_ctx(http, lengths=(32768, 60000), keep=0.5, keep_first=8, tg_n=64)
    out = {
        "task": "KVC-GATESIGHT-FUSED-EXTRACT-1",
        "server_build": props.get("build_info"),
        "model_path": props.get("model_path"),
        "wall_s": time.perf_counter() - t0,
        "pool_60": res60,
        "long_context": long_res,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"DONE wall_s={out['wall_s']:.1f} long_n={len(long_res)}")


if __name__ == "__main__":
    main()
