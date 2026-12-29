#!/usr/bin/env python3
"""v14.2 GPU promotion gate: greedy parity vs v14.1 + DFlash2-ON 32k/60k paired GateSight check."""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path

import numpy as np

PREFIX_32K = Path("/mnt/raid0/llm/tmp/s2_gatesight_prep/prefixes/prefix_32k_mixed.txt")
PREFIX_16K = Path("/mnt/raid0/llm/tmp/s2_gatesight_prep/prefixes/prefix_16k_lookup.txt")
PREFIX_8K = Path("/mnt/raid0/llm/tmp/s2_gatesight_prep/prefixes/prefix_8k_niah.txt")

PARITY_PROMPTS = [
    "Write a concise Python function implementing binary search on a sorted list:\n```python\n",
    "Explain why NUMA-aware thread pinning reduces tail latency on dual-socket EPYC servers:\n",
    "Compute the sum of the first 25 prime numbers step by step:\n",
    "Given an array of integers nums and an integer target, return indices of two numbers adding up to target:\n",
    "Summarize the architectural differences between Gated DeltaNet layers and full softmax attention layers:\n",
    "Translate into Italian: 'The server passed all latency and accuracy verification gates without regressions.'\n",
    "List five common causes of non-determinism in GPU matrix multiplication kernels:\n",
    "Write a SQL query to find the top 3 departments by average salary excluding contractors:\n",
]


class Http:
    def __init__(self, base: str, timeout: int = 600):
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(self, path: str, body: dict):
        req = urllib.request.Request(
            f"{self.base}/{path.lstrip('/')}",
            data=json.dumps(body, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"},
        )
        with self.opener.open(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def get(self, path: str):
        with self.opener.open(f"{self.base}/{path.lstrip('/')}", timeout=self.timeout) as r:
            return json.loads(r.read())


def topk_kl(ref_logp: dict[int, float], test_logp: dict[int, float]) -> float:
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


def steps_of(resp: dict):
    cp = resp["completion_probabilities"]
    return [int(e["id"]) for e in cp], [
        {int(t["id"]): float(t["logprob"]) for t in e["top_logprobs"]} for e in cp
    ]


def sampling(**kw):
    return dict(temperature=0.0, seed=42, cache_prompt=True, id_slot=0, **kw)


def capture_parity(http: Http, n_predict: int = 64) -> dict:
    rows = []
    for idx, prompt in enumerate(PARITY_PROMPTS):
        http.post("slots/0?action=erase", {})
        resp = http.post(
            "completion",
            {"prompt": prompt, "n_predict": n_predict, "ignore_eos": True, "return_tokens": True, **sampling()},
        )
        toks = resp.get("tokens") or http.post(
            "tokenize", {"content": resp.get("content", ""), "add_special": False, "parse_special": True}
        )["tokens"]
        tm = resp.get("timings", {})
        rows.append(
            {
                "idx": idx,
                "content": resp.get("content", ""),
                "tokens": toks,
                "n_tokens": len(toks),
                "tps": tm.get("predicted_per_second"),
                "draft_n": tm.get("draft_n"),
                "draft_n_accepted": tm.get("draft_n_accepted"),
            }
        )
    return {"n_prompts": len(rows), "n_predict": n_predict, "rows": rows}


def compare_parity(ref: dict, cand: dict) -> dict:
    matched_toks = 0
    total_toks = 0
    exact_prompts = 0
    diffs = []
    for r, c in zip(ref["rows"], cand["rows"], strict=True):
        rt, ct = r["tokens"], c["tokens"]
        n = max(len(rt), len(ct))
        total_toks += n
        m = sum(1 for a, b in zip(rt, ct) if a == b)
        matched_toks += m
        if rt == ct and r["content"] == c["content"]:
            exact_prompts += 1
        else:
            diffs.append({"idx": r["idx"], "ref_len": len(rt), "cand_len": len(ct), "matched": m})
    return {
        "exact_prompts": exact_prompts,
        "total_prompts": len(ref["rows"]),
        "matched_tokens": matched_toks,
        "total_tokens": total_toks,
        "token_match_rate": matched_toks / total_toks if total_toks else 1.0,
        "diffs": diffs,
    }


def teacher_forced_kl(http: Http, prompt_ids: list[int], answer_ids: list[int], ref_steps, n_probs: int = 20):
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


def run_dflash2_longctx(http: Http, lengths=(32768, 60000), keep: float = 0.5, keep_first: int = 8, tg_n: int = 128, reps: int = 2):
    big_text = f"{PREFIX_32K.read_text()}\n\n{PREFIX_16K.read_text()}\n\n{PREFIX_8K.read_text()}\n\n{PREFIX_8K.read_text()}"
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
        # 1) Pure DFlash2 speed passes (NO n_probs so speculative decoding runs at full native speed!)
        full_tps, gs_tps, score_ms_list, full_acc, gs_acc = [], [], [], [], []
        n_evicted = None
        compact_wall_list = []
        for _ in range(reps):
            http.post("slots/0?action=erase", {})
            fg = http.post("completion", {"prompt": ids + q_ids, "n_predict": tg_n, "ignore_eos": True, **sampling()})
            ftm = fg.get("timings", {})
            full_tps.append(ftm.get("predicted_per_second"))
            if ftm.get("draft_n"):
                full_acc.append(ftm.get("draft_n_accepted", 0) / ftm["draft_n"])

            http.post("slots/0?action=erase", {})
            http.post("completion", {"prompt": ids, "n_predict": 1, **sampling()})
            t0 = time.perf_counter()
            cr = http.post("slots/0?action=compact", {"selector": "gatesight", "keep_ratio": keep, "keep_first": keep_first})
            compact_wall_list.append((time.perf_counter() - t0) * 1000.0)
            n_evicted = cr.get("n_evicted")
            if cr.get("gatesight_score_ms") is not None:
                score_ms_list.append(cr["gatesight_score_ms"])
            gg = http.post("completion", {"prompt": ids + q_ids, "n_predict": tg_n, "ignore_eos": True, **sampling()})
            gtm = gg.get("timings", {})
            gs_tps.append(gtm.get("predicted_per_second"))
            if gtm.get("draft_n"):
                gs_acc.append(gtm.get("draft_n_accepted", 0) / gtm["draft_n"])

        # 2) Teacher-forced top-20 KL over 64 tokens (with n_probs=20)
        http.post("slots/0?action=erase", {})
        ref = http.post(
            "completion",
            {"prompt": ids + q_ids, "n_predict": 64, "n_probs": 20, "post_sampling_probs": False, "ignore_eos": True, **sampling()},
        )
        ans, ref_steps = steps_of(ref)
        http.post("slots/0?action=erase", {})
        http.post("completion", {"prompt": ids, "n_predict": 1, **sampling()})
        http.post("slots/0?action=compact", {"selector": "gatesight", "keep_ratio": keep, "keep_first": keep_first})
        kls = teacher_forced_kl(http, ids + q_ids, ans, ref_steps)

        fm = statistics.mean(full_tps)
        gm = statistics.mean(gs_tps)
        rec = {
            "n_tok": L,
            "keep_ratio": keep,
            "tg_n": tg_n,
            "reps": reps,
            "n_evicted": n_evicted,
            "gatesight_score_ms_mean": round(statistics.mean(score_ms_list), 2) if score_ms_list else None,
            "gatesight_score_ms_runs": [round(x, 2) for x in score_ms_list],
            "compact_http_wall_ms_mean": round(statistics.mean(compact_wall_list), 2),
            "full_dflash2_tg_tps_mean": round(fm, 3),
            "full_dflash2_tg_tps_runs": [round(x, 3) for x in full_tps],
            "gs_dflash2_tg_tps_mean": round(gm, 3),
            "gs_dflash2_tg_tps_runs": [round(x, 3) for x in gs_tps],
            "dflash2_tg_speedup_x": round(gm / fm, 4) if fm else None,
            "dflash2_tg_pct_delta": round(((gm / fm) - 1.0) * 100.0, 2) if fm else None,
            "full_draft_accept_mean": round(statistics.mean(full_acc), 4) if full_acc else None,
            "gs_draft_accept_mean": round(statistics.mean(gs_acc), 4) if gs_acc else None,
            "tf_kl_mean_64tok": float(np.nanmean(kls)),
            "tf_kl_p50_64tok": float(np.nanmedian(kls)),
            "n_ref_tokens": len(ans),
        }
        print("DFLASH2_LONGCTX:", json.dumps(rec), flush=True)
        results.append(rec)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--mode", choices=["capture-parity", "gate"], required=True)
    ap.add_argument("--ref-parity", help="JSON captured from v14.1")
    ap.add_argument("--tg-n", type=int, default=128)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    http = Http(args.server)
    props = http.get("props")
    if args.mode == "capture-parity":
        res = {"server_build": props.get("build_info"), "model_path": props.get("model_path"), "parity": capture_parity(http)}
    else:
        cand_parity = capture_parity(http)
        parity_cmp = compare_parity(json.loads(Path(args.ref_parity).read_text())["parity"], cand_parity) if args.ref_parity else None
        long_res = run_dflash2_longctx(http, lengths=(32768, 60000), tg_n=args.tg_n, reps=args.reps)
        res = {
            "server_build": props.get("build_info"),
            "model_path": props.get("model_path"),
            "parity_vs_v14_1": parity_cmp,
            "dflash2_long_context": long_res,
        }
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"WROTE {args.out}")


if __name__ == "__main__":
    main()
