#!/usr/bin/env python3
"""SPEC-CONF.1 step 1 -- DFlash2 proxy-confidence reliability probe (MI210 capture).

Spec (handoffs/active/speculative-decoding.md, SPEC-CONF.1): per draft position, AUC of
  (a) position prior, (b) CAFE-3 per-position EMA, (c) selector top-1 prob, (d) cumulative
product of top-1 probs, against realized acceptance. PASS iff (c) or (d) beats BOTH priors
by AUC >= 0.05, else decline (stop-on-futility, no step 2).

Offline mode (default, ZERO GPU): replays the LLAMA_DF2_LAT_DUMP capture
(requests.jsonl + lattice.jsonl). Verifier accepted length per step is reconstructed exactly
from the greedy (temp 0) output: accepted = longest prefix of `chosen` matching the
emitted tokens after the anchor; the next anchor is the bonus token.

Extra diagnostics (not gating): top1-top2 logit margin, top-16 entropy, chosen
unary+pair path score, prefix mean prob, Spearman rho vs accepted length, step-level
AUROC for low-accept steps, decile reliability/ECE, oracle-free cross-request
verify-budget simulation.

Live mode (--live) only prints the capture plan (region-lock mi210-run); step 1 does not
need live probes when a lattice dump exists.

Deviations from spec, recorded in the receipt: capture is MI210 HIP np1 (spec: CPU
CAFE-3 R4 build, np4); top-1 prob is a softmax over the 16 dumped unary logits.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

CAP = Path("/mnt/raid0/llm/tmp/df2-lat-20261203-221523")
OUT = Path(__file__).resolve().parents[2] / "data/c26-campaign-20261130/SPEC-CONF-1-MI210.json"
AUC_MARGIN = 0.05
EMA_ALPHA = 0.05  # CAFE-3 per-position acceptance EMA


def softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


def auc(scores: list[float], labels: list[int]) -> float:
    """Mann-Whitney AUROC with average ranks for ties."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    npos = sum(labels)
    nneg = len(labels) - npos
    if not npos or not nneg:
        return float("nan")
    rsum = sum(r for r, y in zip(ranks, labels) if y)
    return (rsum - npos * (npos + 1) / 2) / (npos * nneg)


def rankdata(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = rankdata(a), rankdata(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra))
    vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return cov / (va * vb) if va and vb else float("nan")


def reliability(p: list[float], y: list[int], nbins: int = 10) -> tuple[float, list[dict]]:
    """Equal-count (decile) reliability bins + ECE."""
    idx = sorted(range(len(p)), key=lambda i: p[i])
    bins, ece = [], 0.0
    for b in range(nbins):
        sl = idx[b * len(idx) // nbins:(b + 1) * len(idx) // nbins]
        if not sl:
            continue
        conf = sum(p[i] for i in sl) / len(sl)
        acc = sum(y[i] for i in sl) / len(sl)
        ece += len(sl) / len(p) * abs(conf - acc)
        bins.append({"bin": b, "n": len(sl), "mean_conf": round(conf, 4), "accept_rate": round(acc, 4)})
    return ece, bins


def load_steps(cap: Path) -> tuple[list[dict], dict]:
    reqs = [json.loads(line) for line in (cap / "requests.jsonl").open()]
    steps, anchor_mismatch = [], 0
    with (cap / "lattice.jsonl").open("rb") as f:
        for r in reqs:
            f.seek(r["off0"])
            recs = [json.loads(x) for x in f.read(r["off1"] - r["off0"]).splitlines() if x.strip()]
            toks, p = r["tokens"], 0
            for rec in recs:
                if p >= len(toks) or toks[p] != rec["anchor"]:
                    anchor_mismatch += 1
                    break
                ch = rec["chosen"]
                acc = 0
                while acc < len(ch) and p + 1 + acc < len(toks) and toks[p + 1 + acc] == ch[acc]:
                    acc += 1
                truncated = p + 1 + acc >= len(toks)  # end-of-generation clips the label
                steps.append({"req": r["id"], "step": rec["step"], "slots": rec["slots"],
                              "chosen": ch, "accepted": acc, "truncated": truncated})
                p += acc + 1
    return steps, {"requests": len(reqs), "anchor_mismatch_requests": anchor_mismatch}


def step_features(s: dict) -> list[dict]:
    out, prev_i, cum, psum = [], None, 1.0, 0.0
    for k, (slot, tok) in enumerate(zip(s["slots"], s["chosen"])):
        ids, un = slot["ids"], slot["unary"]
        pr = softmax(un)
        ci = ids.index(tok) if tok in ids else 0
        srt = sorted(un, reverse=True)
        top1 = max(pr)
        cum *= pr[ci]
        psum += pr[ci]
        pair = slot["scores"][prev_i * 16 + ci] if prev_i is not None and len(slot["scores"]) == 256 else 0.0
        out.append({"pos": k, "top1": top1, "p_chosen": pr[ci], "cum": cum,
                    "margin": srt[0] - srt[1] if len(srt) > 1 else 0.0,
                    "neg_entropy": sum(q * math.log(q) for q in pr if q > 0),
                    "path": un[ci] + pair, "prefix_mean": psum / (k + 1),
                    "label": int(k < s["accepted"])})
        prev_i = ci
    return out


def analyze(steps: list[dict]) -> dict:
    rows, ema = [], {}
    for s in steps:
        if s["truncated"]:
            continue
        feats = step_features(s)
        for f in feats:  # EMA feature uses only history (causal), then update
            f["ema"] = ema.get(f["pos"], 0.5)
        for f in feats:
            ema[f["pos"]] = (1 - EMA_ALPHA) * ema.get(f["pos"], 0.5) + EMA_ALPHA * f["label"]
        s["feats"] = feats
        rows.extend(feats)
    y = [r["label"] for r in rows]
    a = {k: auc([(-r["pos"] if k == "pos" else r[k]) for r in rows], y)
         for k in ("pos", "ema", "top1", "cum", "p_chosen", "margin", "neg_entropy", "path", "prefix_mean")}
    best_prior = max(a["pos"], a["ema"])
    cand = max(a["top1"], a["cum"])
    verdict = "PASS" if cand - best_prior >= AUC_MARGIN else "DECLINE"

    used = [s for s in steps if "feats" in s]
    acc = [s["accepted"] for s in used]
    rho = {k: spearman([s["feats"][0][k] for s in used], acc) for k in ("top1", "margin", "neg_entropy")}
    rho["cum_sum"] = spearman([sum(f["cum"] for f in s["feats"]) for s in used], acc)
    rho["path_sum"] = spearman([sum(f["path"] for f in s["feats"]) for s in used], acc)
    rho["prefix_mean_last"] = spearman([s["feats"][-1]["prefix_mean"] for s in used], acc)
    low = [int(x <= 1) for x in acc]
    low_auc = {k: auc([-sum(f["cum"] for f in s["feats"]) if k == "cum_sum" else -s["feats"][0][k]
                       for s in used], low) for k in ("cum_sum", "top1", "margin")}
    ece, bins = reliability([r["cum"] for r in rows], y)

    # Cross-request verify budget: same total drafted positions as n-max 7 / 4 baselines,
    # globally re-allocated by cumulative score (rank-and-cut across all steps).
    allpos = sorted(((f["cum"], f["label"]) for r in used for f in r["feats"]), reverse=True)
    budget = {}
    for nmax in (4, 7):
        fixed = [f for r in used for f in r["feats"] if f["pos"] < nmax]
        B = len(fixed)
        budget[f"nmax{nmax}"] = {
            "verify_positions": B, "accepted_fixed": sum(f["label"] for f in fixed),
            "accepted_rank_cut": sum(lbl for _, lbl in allpos[:B]),
        }
        budget[f"nmax{nmax}"]["gain"] = round(
            budget[f"nmax{nmax}"]["accepted_rank_cut"] / max(1, budget[f"nmax{nmax}"]["accepted_fixed"]) - 1, 4)

    return {
        "verdict": verdict,
        "rule": f"max(AUC top1, AUC cum) - max(AUC pos, AUC ema) >= {AUC_MARGIN}",
        "auc_table": {k: round(v, 4) for k, v in a.items()},
        "auc_delta_vs_best_prior": round(cand - best_prior, 4),
        "n_positions": len(rows), "n_steps": len(used),
        "n_steps_truncated_excluded": sum(s["truncated"] for s in steps),
        "mean_accepted": round(sum(acc) / len(acc), 4),
        "spearman_vs_accepted": {k: round(v, 4) for k, v in rho.items()},
        "auroc_low_accept_step_le1": {k: round(v, 4) for k, v in low_auc.items()},
        "ece_cum_deciles": round(ece, 4), "reliability_bins_cum": bins,
        "verify_budget_sim_note": "cum is non-increasing within a step, so a global cut keeps "
                                  "prefixes; per-step cost/latency not modeled (accept-count only)",
        "verify_budget_sim": budget,
        "step2": "not run: requires step-1 PASS AND CAFE-2 np4 T(max)/T(min) >= 1.25, plus live np4 A/B",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--capture", type=Path, default=CAP)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dry-run", action="store_true", help="validate inputs, write nothing")
    ap.add_argument("--live", action="store_true", help="print MI210 live capture plan only")
    a = ap.parse_args()
    if a.live:
        print("region-lock run --slot mi210-run --pin --gpu-quiet exclusive -- \\\n"
              "  env LLAMA_DF2_LAT_DUMP=<dir>/lattice.jsonl llama-server -m Qwen3.8-27B-Q8_0.gguf "
              "-md Qwen3.8-27B-DFlash2-Q8_0.gguf -ngl 99 -ngld 99 --spec-type draft-dflash "
              "--spec-draft-n-max 7 -np 4 --temp 0 -fa on\n(then rerun this script with --capture <dir>)")
        return 0
    for fn in ("requests.jsonl", "lattice.jsonl"):
        if not (a.capture / fn).exists():
            print(f"missing {a.capture / fn}", file=sys.stderr)
            return 2
    steps, meta = load_steps(a.capture)
    if a.dry_run:
        print(json.dumps({"dry_run": True, **meta, "steps": len(steps)}))
        return 0
    res = analyze(steps)
    receipt = {
        "id": "SPEC-CONF-1-MI210", "task": "SPEC-CONF.1 step 1", "gpu_used": False,
        "capture": str(a.capture), "capture_argv": json.loads((a.capture / "argv.json").read_text()),
        **meta,
        "deviations": ["MI210 HIP np1 capture (spec: CPU CAFE-3 R4 np4)",
                       "top-1 prob = softmax over 16 dumped unary logits",
                       f"CAFE-3 EMA emulated causally, alpha={EMA_ALPHA}, init 0.5"],
        **res,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("verdict", "auc_table", "auc_delta_vs_best_prior",
                                              "n_steps", "mean_accepted", "verify_budget_sim")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
