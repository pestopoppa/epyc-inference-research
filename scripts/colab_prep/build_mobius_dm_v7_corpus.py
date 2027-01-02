#!/usr/bin/env python3
"""Build the MOBIUS DM v7 corpus (real disk outcomes, QID-disjoint splits, zero T4:holdout leakage)."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROLES = ["worker_fast", "frontdoor", "coder_escalation", "architect_general"]
T = Path("/mnt/raid0/llm/tmp")
_SEEN: dict = {}
HOLDOUT_SUMMARY = T / "s4_dm_lora_v6_stage/bundle_root/dataset/summary.json"
HARDNEG = T / "s4_dm_lora_v6_stage/bundle_root/dataset/dm_counterfactual_v6_hardneg_val.jsonl"
POOL = Path("/mnt/raid0/llm/epyc-inference-research/benchmarks/prompts/question_pool.jsonl")
T4DEV = Path("/mnt/raid0/llm/data/eval/t4_live_work_v1/t4_v1.2.jsonl")
JOURNALS = [T / f"autopilot-e23-runtime/orchestration/autopilot_journal_{i}.jsonl" for i in (1, 2)]
SOLO_GLOBS = {
    "worker_fast": ["lfm25_solo_battery_20261223/run-vl4ediz3/t*/question_results.*.jsonl"],
    "frontdoor": ["solo_battery_sidecars/qwen4_20270101/run-loigrr7b/t*/question_results.*.jsonl"],
    "coder_escalation": [
        "solo_battery_sidecars/orcarouter_27b_20270101/run-crdhq3ch/t*/question_results.*.jsonl",
        "solo_battery_sidecars/orcarouter_27b_v15_t4_20270101/run-yxqzavuu/t4/question_results.*.jsonl",
    ],
    "architect_general": [
        "solo_battery_sidecars/ds41f_strat1of3_20261226/**/question_results.*.jsonl",
        "solo_battery_sidecars/ds41f_strat1of3_t3t4_20261227/**/question_results.*.jsonl",
        "solo_battery_sidecars/ds41f_v15_t4_20270102/run-4e_kk__2/t4/question_results.*.jsonl",
    ],
}
JOURNAL_MIN_TS = "2026-12-23"
ROUTE_OF = {"worker_fast": "simple_worker", "frontdoor": "simple_worker",
            "coder_escalation": "hard_code_math", "architect_general": "architect_consult"}
MAX_PROMPT, MAX_ANSWER = 6000, 3500
TRUNC = "\n...[truncated]...\n"


def truncate_prompt(s: str) -> str:
    return s if len(s) <= MAX_PROMPT else s[:3500] + TRUNC + s[-2200:]


def truncate_answer(s: str) -> str:
    return s if len(s) <= MAX_ANSWER else s[:2000] + TRUNC + s[-1200:]


def cost_bucket(tokens: float) -> str:
    if tokens <= 128:
        return "short"
    if tokens <= 512:
        return "med"
    if tokens <= 1536:
        return "long"
    return "xlong"


def norm_tier(x) -> str:
    s = str(x or "").upper()
    for t in ("T1", "T2", "T3", "T4"):
        if s.startswith(t):
            return t
    if s in ("1", "2", "3"):
        return "T" + s
    return "OTHER"


def load_holdout() -> set[str]:
    return set(json.loads(HOLDOUT_SUMMARY.read_text())["t4_holdout_qids"])


def read_jsonl(p):
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def load_solo(base: Path = T):
    """Return {(qid, role): [obs]} and {(qid)->tier}; obs has answer text."""
    obs = defaultdict(list)
    tiers = {}
    skipped_err = 0
    global _SEEN
    _SEEN = defaultdict(set)
    for role, globs in SOLO_GLOBS.items():
        for g in globs:
            for p in sorted(glob.glob(str(base / g), recursive=True)):
                label = norm_tier(Path(p).name.split("question_results.")[1])
                for r in read_jsonl(p):
                    if r.get("row_type") != "question_result":
                        continue
                    res = r.get("result") or {}
                    qid = res.get("question_id")
                    if not qid or "correct" not in res:
                        continue
                    ans = r.get("answer") or ""
                    _SEEN[role].add(qid)
                    if ans.startswith("[ERROR"):
                        skipped_err += 1
                        continue
                    if label != "OTHER":
                        tiers.setdefault(qid, label)
                    obs[(qid, role)].append({
                        "correct": bool(res["correct"]), "tokens": res.get("tokens_generated"),
                        "latency_ms": res.get("latency_ms"), "answer": ans, "suite": res.get("suite"),
                        "src": "solo"})
    return obs, tiers, skipped_err


def load_journal_obs(obs, paths=JOURNALS):
    for p in paths:
        for j in read_jsonl(p):
            if str(j.get("timestamp", "")) < JOURNAL_MIN_TS:
                continue
            for q in (j.get("eval_details") or {}).get("question_results") or []:
                role, qid = q.get("route"), q.get("question_id")
                if role in ROLES and qid and "correct" in q:
                    obs[(qid, role)].append({
                        "correct": bool(q["correct"]), "tokens": q.get("tokens_generated"),
                        "latency_ms": q.get("latency_ms"), "answer": None, "suite": q.get("suite"),
                        "src": "journal"})


def _med(vals):
    v = [x for x in vals if isinstance(x, (int, float))]
    return float(statistics.median(v)) if v else None


def aggregate(obs_list):
    n = len(obs_list)
    pr = sum(o["correct"] for o in obs_list) / n
    solo = [o for o in obs_list if o["src"] == "solo"]
    ans = solo[-1] if solo else None
    return {"pass_rate": pr, "n_obs": n, "majority_pass": "yes" if pr >= 0.5 else "no",
            "median_tokens": _med([o["tokens"] for o in obs_list]),
            "median_latency_ms": _med([o["latency_ms"] for o in obs_list]),
            "answer": ans["answer"] if ans else None,
            "answer_correct": ans["correct"] if ans else None,
            "answer_tokens": ans["tokens"] if ans else None}


def load_prompts(need: set[str]):
    prompts, pool_tier, pool_suite = {}, {}, {}
    for r in read_jsonl(POOL):
        qid = r.get("id")
        if qid in need and r.get("prompt"):
            prompts[qid] = r["prompt"]
            pool_tier[qid] = norm_tier(r.get("tier"))
            pool_suite[qid] = r.get("suite")
    for r in read_jsonl(T4DEV):
        qid = r.get("id") or r.get("question_id") or r.get("task_id")
        p = r.get("prompt") or r.get("question")
        if qid in need and p:
            prompts[qid] = p
            pool_tier[qid] = "T4"
            pool_suite[qid] = r.get("suite") or r.get("archetype") or "t4"
    return prompts, pool_tier, pool_suite


def stratified_split(qids, strata_of, seed=42, frac=(0.70, 0.15, 0.15), paired_frac=(0.45, 0.25, 0.30)):
    by = defaultdict(list)
    for q in sorted(qids):
        by[strata_of[q]].append(q)
    rng = random.Random(seed)
    out = {"train": [], "calib": [], "val": []}
    for key in sorted(by):
        g = by[key]
        rng.shuffle(g)
        n = len(g)
        f = paired_frac if key[1] else frac
        nc, nv = round(n * f[1]), round(n * f[2])
        if n >= 3:
            nc, nv = max(nc, 1), max(nv, 1)
        out["calib"] += g[:nc]
        out["val"] += g[nc:nc + nv]
        out["train"] += g[nc + nv:]
    return out


def build_rows(qid, tier, suite, prompt, aggs):
    """All edge rows for one QID. aggs: {role: aggregate}."""
    req = truncate_prompt(prompt)
    base = {"request": req, "prompt_chars": len(prompt), "tier_hint": tier}
    meta = {"observed_models": sorted(aggs, key=ROLES.index), "n_models_observed": len(aggs),
            "cost_tokens": {m: a["median_tokens"] for m, a in aggs.items() if a["median_tokens"] is not None},
            "latency_ms": {m: a["median_latency_ms"] for m, a in aggs.items() if a["median_latency_ms"] is not None}}

    def mk(edge, feats, labels):
        return {"edge": edge, "task_id": qid, "tier": tier, "suite": suite,
                "features": {**base, **feats}, "labels": labels, "metadata": meta}

    rows = []
    lab = {}
    for m, a in aggs.items():
        lab[f"cap_{m}"] = a["majority_pass"]
        if a["median_tokens"] is not None:
            lab[f"cost_{m}"] = cost_bucket(a["median_tokens"])
    if "worker_fast" in aggs:
        lab["fast_worker_gate"] = aggs["worker_fast"]["majority_pass"]
    if len(aggs) >= 2:
        passing = [m for m in ROLES if m in aggs and aggs[m]["majority_pass"] == "yes"]
        if passing:
            lab["route_tier"] = ROUTE_OF[passing[0]]
        elif len(aggs) >= 3:
            lab["route_tier"] = "uncertain"
    rows.append(mk("pre_routing_cap_cost", {}, lab))

    fd = aggs.get("frontdoor")
    if fd and fd["answer"] is not None:
        ok = fd["answer_correct"]
        lbl = {"verdict_correct": "yes" if ok else "no", "post_frontdoor": "accept" if ok else "escalate"}
        for m in ("coder_escalation", "architect_general"):
            if m in aggs:
                lbl[f"rescue_{m}"] = aggs[m]["majority_pass"]
        rows.append(mk("post_frontdoor", {
            "executing_role": "frontdoor", "frontdoor_answer": truncate_answer(fd["answer"]),
            "frontdoor_tokens": int(fd["answer_tokens"] or 0)}, lbl))
    for m in ("coder_escalation", "architect_general"):
        a = aggs.get(m)
        if a and a["answer"] is not None:
            ok = a["answer_correct"]
            lbl = {"verdict_correct": "yes" if ok else "no",
                   "post_specialist": "accept" if ok else "reinvestigate"}
            if m == "coder_escalation" and "architect_general" in aggs:
                lbl["rescue_architect_general"] = aggs["architect_general"]["majority_pass"]
            rows.append(mk("post_specialist", {
                "executing_role": m, "specialist_answer": truncate_answer(a["answer"]),
                "specialist_tokens": int(a["answer_tokens"] or 0)}, lbl))
    return rows


def cost_bucket_medians(train_rows):
    tok = defaultdict(lambda: defaultdict(list))
    seen = set()
    for r in train_rows:
        if r["edge"] != "pre_routing_cap_cost" or r["task_id"] in seen:
            continue
        seen.add(r["task_id"])
        for m, t in r["metadata"]["cost_tokens"].items():
            tok[m][cost_bucket(t)].append(t)
    return {m: {b: (float(statistics.median(v)) if v else None)
                for b, v in ((b, tok[m].get(b, [])) for b in ("short", "med", "long", "xlong"))}
            for m in ROLES}


def scrub_hardneg(src, dst, holdout):
    kept = dropped = 0
    with open(dst, "w") as f:
        for r in read_jsonl(src):
            md = r.get("metadata") or {}
            if md.get("question_id") in holdout or r.get("task_id", "").split(":")[0] in holdout:
                dropped += 1
                continue
            for k in ("oracle_role", "specialist_role", "role_attribution"):
                md.pop(k, None)
                r.pop(k, None)
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
            kept += 1
    return kept, dropped


def write_jsonl(path, rows):
    with open(path, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def paired_record(qid, tier, suite, pchars, aggs):
    return {"task_id": qid, "tier": tier, "suite": suite, "prompt_chars": pchars,
            "outcomes": {m: {"pass": 1 if a["majority_pass"] == "yes" else 0, "pass_rate": a["pass_rate"],
                             "tokens": a["median_tokens"], "latency_ms": a["median_latency_ms"]}
                         for m, a in aggs.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/raid0/llm/tmp/s4_mobius_v7_work/dataset_v7")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    holdout = load_holdout()
    assert len(holdout) == 60

    obs, solo_tier, skipped_err = load_solo()
    # verify holdout == LFM T4-all minus Qwen4 T4-dev
    lfm_t4 = {q for q in _SEEN["worker_fast"] if q.startswith("t4_")}
    q4_t4 = {q for q in _SEEN["frontdoor"] if q.startswith("t4_")}
    holdout_check = {"lfm_t4_minus_qwen4_dev": len(lfm_t4 - q4_t4),
                     "equals_holdout": (lfm_t4 - q4_t4) == holdout}
    load_journal_obs(obs)
    obs = {k: v for k, v in obs.items() if k[0] not in holdout}

    qids = {q for q, _ in obs}
    prompts, pool_tier, pool_suite = load_prompts(qids)
    per_q = defaultdict(dict)
    suites = {}
    for (q, r), lst in obs.items():
        per_q[q][r] = aggregate(lst)
        suites.setdefault(q, next((o["suite"] for o in lst if o.get("suite")), None))
    no_prompt = [q for q in per_q if q not in prompts]
    per_q = {q: v for q, v in per_q.items() if q in prompts}

    tier_of = {q: (solo_tier.get(q) or pool_tier.get(q) or ("T4" if q.startswith("t4_") else "OTHER"))
               for q in per_q}
    suite_of = {q: suites.get(q) or pool_suite.get(q) or "unknown" for q in per_q}
    paired = {q for q, v in per_q.items() if all(m in v for m in ROLES)}
    strata = {q: (tier_of[q], q in paired) for q in per_q}
    split = stratified_split(list(per_q), strata, seed=a.seed)
    sets = {k: set(v) for k, v in split.items()}
    assert not (sets["train"] & sets["calib"] or sets["train"] & sets["val"] or sets["calib"] & sets["val"])
    assert not any(s & holdout for s in sets.values())

    rows = {k: [] for k in split}
    for k, ql in split.items():
        for q in sorted(ql):
            rows[k] += build_rows(q, tier_of[q], suite_of[q], prompts[q], per_q[q])
    for k, v in rows.items():
        write_jsonl(out / f"{k}.jsonl", v)
    for k in ("calib", "val"):
        write_jsonl(out / f"{k}_paired_4way.jsonl", [
            paired_record(q, tier_of[q], suite_of[q], len(prompts[q]), per_q[q])
            for q in sorted(sets[k] & paired)])
    hk, hd = scrub_hardneg(HARDNEG, out / "hardneg_val.jsonl", holdout)

    summary = {
        "seed": a.seed, "t4_holdout_qids_count": len(holdout), "holdout_check": holdout_check,
        "t4_holdout_overlap": sum(len(s & holdout) for s in sets.values()),
        "qids": {k: len(v) for k, v in split.items()},
        "paired_4way_qids": {k: len(sets[k] & paired) for k in split},
        "rows_by_edge": {k: dict(Counter(r["edge"] for r in v)) for k, v in rows.items()},
        "qids_by_tier": {k: dict(Counter(tier_of[q] for q in v)) for k, v in sets.items()},
        "qids_dropped_no_prompt": len(no_prompt), "solo_error_rows_skipped": skipped_err,
        "hardneg_val": {"kept": hk, "dropped_holdout": hd},
        "cost_buckets": {"short": "<=128", "med": "129-512", "long": "513-1536", "xlong": ">1536"},
        "cost_bucket_medians": cost_bucket_medians(rows["train"]),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    with open(out / "SHA256SUMS", "w") as f:
        for p in sorted(out.iterdir()):
            if p.name != "SHA256SUMS":
                f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
    print(json.dumps({k: summary[k] for k in ("qids", "paired_4way_qids", "rows_by_edge", "holdout_check",
                                               "t4_holdout_overlap", "qids_dropped_no_prompt")}, indent=1))


if __name__ == "__main__":
    main()
