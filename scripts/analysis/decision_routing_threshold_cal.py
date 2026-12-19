#!/usr/bin/env python3
"""Offline decision-model routing threshold calibration (read-only, no GPU, no servers).

Task-agnostic only: features are model confidence, uncertainty, disagreement, latency,
route role and outcome. The benchmark/suite label carried by the eval logs is never read.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

RUNTIME = Path("/mnt/raid0/llm/tmp/autopilot-e23-runtime")
JOURNAL = RUNTIME / "orchestration/autopilot_journal_1.jsonl"
DISPATCH = [RUNTIME / "logs/dispatch/dispatch.jsonl.1", RUNTIME / "logs/dispatch/dispatch.jsonl"]
SERVING = RUNTIME / "logs/serving_calls/serving_calls.jsonl"
PROGRESS = [RUNTIME / f"logs/progress/2026-12-{d}.jsonl" for d in (17, 18, 19)]
SHADOW = Path("/mnt/raid0/llm/views/epyc-orchestrator-main/data/trace/uncertainty_shadow.jsonl")
TRIAL_RANGE = (1703, 1738)
SEED = 20261219
N_BOOT = 1000
TAUS = [round(0.40 + 0.05 * i, 2) for i in range(12)]  # 0.40 .. 0.95
DISAGREE_MARGINS = [0.10, 0.20, 0.30, 0.50]
COVERAGE_FLOOR = 0.60
MIN_ACCEPTED = 100
ROLES = ("frontdoor", "coder_escalation", "architect_general")
ROLE_ALIAS = {"architect": "architect_general", "architect_general": "architect_general",
              "frontdoor": "frontdoor", "coder_escalation": "coder_escalation"}
CACHE_PORT = 8074
CONF_SOURCE = "completion_probabilities_geomean"  # other sources (binary proxies) are not comparable


def r6(x):
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, dict):
        return {str(k): r6(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r6(v) for v in x]
    return x


# ---------------------------------------------------------------- loaders
def _jsonl(path, tail=None):
    try:
        fh = open(path, encoding="utf-8", errors="replace")
    except OSError:
        return
    with fh:
        for line in fh:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def load_journal(path=JOURNAL, lo=TRIAL_RANGE[0], hi=TRIAL_RANGE[1]):
    trials = []
    for r in _jsonl(path):
        tid = r.get("trial_id")
        if isinstance(tid, int) and lo <= tid <= hi:
            trials.append(r)
    trials.sort(key=lambda r: r["trial_id"])
    return trials


def trial_summary(t):
    ed = t.get("eval_details") or {}
    return {"trial_id": t["trial_id"], "timestamp": t.get("timestamp"), "action_type": t.get("action_type"),
            "quality": t.get("quality"), "speed": t.get("speed"), "cost": t.get("cost"),
            "reliability": t.get("reliability"), "pareto_status": t.get("pareto_status"),
            "n_questions": len(ed.get("question_results") or []),
            "routing_distribution": ed.get("routing_distribution"),
            "config_type": (t.get("config_snapshot") or {}).get("type"),
            "config_surface": (t.get("config_snapshot") or {}).get("surface")}


def last_cached_dispatch_ts(paths=DISPATCH, port=CACHE_PORT):
    """Latest dispatch end-time on `port` with cached_prompt_tokens > 0 (poisoned prefix-cache hit)."""
    last, n_cached, n_total = None, 0, 0
    for p in paths:
        for r in _jsonl(p):
            if ((r.get("instance") or {}).get("port")) != port:
                continue
            n_total += 1
            if (r.get("cached_prompt_tokens") or 0) > 0:
                n_cached += 1
                ts = r.get("ts_end") or r.get("ts_dispatch")
                if ts and (last is None or ts > last):
                    last = ts
    return last, n_cached, n_total


def classify_regime(trials, boundary_ts):
    """pre_BP if the trial's eval window (prev trial end .. own end) overlaps a cache_n>0 dispatch."""
    out, prev = {}, None
    for t in trials:
        ts = t.get("timestamp") or ""
        start = prev if prev is not None else ts
        if boundary_ts is None:
            out[t["trial_id"]] = "unknown"
        else:
            out[t["trial_id"]] = "pre_BP_cache_poisoned" if start <= boundary_ts else "post_BP_clean"
        prev = ts
    return out


def extract_questions(trials, regimes):
    """Task-agnostic per-question rows; suite/benchmark labels are deliberately not read."""
    rows = []
    for t in trials:
        for i, q in enumerate((t.get("eval_details") or {}).get("question_results") or []):
            role = ROLE_ALIAS.get(q.get("route"), "unknown" if q.get("route") else None)
            rows.append({"order": (t["trial_id"], i), "trial_id": t["trial_id"], "regime": regimes[t["trial_id"]],
                         "role": role, "correct": bool(q.get("correct")),
                         "wall_s": (q.get("latency_ms") / 1000.0) if isinstance(q.get("latency_ms"), (int, float)) else None,
                         "conf": q.get("confidence") if isinstance(q.get("confidence"), (int, float))
                         and q.get("confidence_source") == CONF_SOURCE else None,
                         "conf_src": q.get("confidence_source"),
                         "disagree": q.get("elephant_disagreement") if isinstance(q.get("elephant_disagreement"), (int, float)) else None,
                         "tokens": q.get("tokens_generated")})
    return rows


def load_shadow(path=SHADOW):
    return [r for r in _jsonl(path) if "uncertainty_score" in r]


def schema_audit():
    audit = {}
    last, n_cached, n_total = last_cached_dispatch_ts()
    ports = {}
    wall = {}
    for p in DISPATCH:
        for r in _jsonl(p):
            port = (r.get("instance") or {}).get("port")
            ports[str(port)] = ports.get(str(port), 0) + 1
            role = r.get("role")
            if role is not None and r.get("service_ms") is not None:
                wall.setdefault(str(role), []).append(r["service_ms"] / 1000.0)
    audit["dispatch"] = {"ports": ports, "has_8197": "8197" in ports, "has_8198": "8198" in ports,
                         "fields": ["role", "service_ms", "cached_prompt_tokens", "prompt_tokens", "outcome", "ts_end"],
                         "role_service_s": {k: _lat(np.array(v)) for k, v in sorted(wall.items()) if len(v) >= 20},
                         "port_8074_cached_hits": n_cached, "port_8074_total": n_total,
                         "last_8074_cached_ts": last}
    n8197 = n8198 = nsv = 0
    for r in _jsonl(SERVING):
        nsv += 1
        s = json.dumps((r.get("caller") or {}).get("port")) + json.dumps(r.get("provenance", {}).get("port"))
        n8197 += "8197" in s
        n8198 += "8198" in s
    audit["serving_calls"] = {"rows_current_file": nsv, "rows_port_8197": n8197, "rows_port_8198": n8198,
                              "note": "per-call timing/phase telemetry; no confidence or logprob field"}
    hits = {"8197": 0, "8198": 0, "logprob": 0}
    nprog = 0
    for p in PROGRESS:
        try:
            with open(p, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    nprog += 1
                    if "8197" in line and re.search(r"[:/\"]8197\b", line):
                        hits["8197"] += 1
                    if "8198" in line and re.search(r"[:/\"]8198\b", line):
                        hits["8198"] += 1
                    if "logprob" in line:
                        hits["logprob"] += 1
        except OSError:
            pass
    audit["progress"] = {"rows_scanned": nprog, "port_mentions": hits,
                         "note": "event stream (q_value_updated etc); no per-question confidence/outcome pairing"}
    return audit


# ---------------------------------------------------------------- stats
def _lat(a):
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return {"n": 0, "p50": None, "mean": None, "p95": None}
    return {"n": int(a.size), "p50": r6(np.percentile(a, 50)), "mean": r6(a.mean()), "p95": r6(np.percentile(a, 95))}


def time_split(rows, frac=0.6):
    """Whole-trial time-ordered split: calibration trials strictly precede held-out trials."""
    rows = sorted(rows, key=lambda r: r["order"])
    tids = sorted({r["trial_id"] for r in rows})
    total, acc, cut = len(rows), 0, None
    for tid in tids:
        acc += sum(1 for r in rows if r["trial_id"] == tid)
        if acc >= frac * total:
            cut = tid
            break
    if cut is None or cut == tids[-1] and len(tids) > 1:
        cut = tids[-2] if len(tids) > 1 else tids[0]
    cal = [r for r in rows if r["trial_id"] <= cut]
    held = [r for r in rows if r["trial_id"] > cut]
    return cal, held, cut


def paired_bootstrap(fn, n, n_boot=N_BOOT, seed=SEED):
    """fn(idx)->scalar statistic on resampled row indices; returns point estimate and 95% CI."""
    rng = np.random.default_rng(seed)
    point = fn(np.arange(n))
    if n == 0:
        return {"point": None, "lo": None, "hi": None, "n_boot": 0}
    vals = np.array([fn(rng.integers(0, n, n)) for _ in range(n_boot)], dtype=float)
    vals = vals[np.isfinite(vals)]
    lo, hi = (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals.size else (None, None)
    return {"point": r6(point), "lo": r6(lo), "hi": r6(hi), "n_boot": int(vals.size)}


def escalate_mask(conf, disagree, tau, override=False, margin=0.3):
    """True => defer/escalate. KnowLine: conf < tau. Elephant override: disagreement > margin."""
    esc = np.asarray(conf, dtype=float) < tau
    if override and disagree is not None:
        d = np.asarray(disagree, dtype=float)
        esc = esc | (np.isfinite(d) & (d > margin))
    return esc


def sweep(conf, correct, wall, taus=TAUS, disagree=None, override=False, margin=0.3):
    conf, correct, wall = (np.asarray(x, dtype=float) for x in (conf, correct, wall))
    out = []
    for tau in taus:
        esc = escalate_mask(conf, disagree, tau, override, margin)
        acc = ~esc
        n_acc = int(acc.sum())
        out.append({"tau": tau, "override_on_disagree": bool(override), "margin": margin if override else None,
                    "coverage": r6(acc.mean()) if conf.size else None, "escalation_rate": r6(esc.mean()) if conf.size else None,
                    "n_accepted": n_acc,
                    "pass_rate_accepted": r6(correct[acc].mean()) if n_acc else None,
                    "wall_mean_accepted_s": r6(wall[acc].mean()) if n_acc else None})
    return out


def pareto_front(points, keys=("pass_rate_accepted", "wall_mean_accepted_s")):
    """Non-dominated set: maximise keys[0], minimise keys[1]."""
    pts = [p for p in points if p.get(keys[0]) is not None and p.get(keys[1]) is not None]
    front = []
    for p in pts:
        dom = any(q is not p and q[keys[0]] >= p[keys[0]] and q[keys[1]] <= p[keys[1]]
                  and (q[keys[0]] > p[keys[0]] or q[keys[1]] < p[keys[1]]) for q in pts)
        if not dom:
            front.append(p)
    return sorted(front, key=lambda p: p[keys[1]])


def select_tau(points, floor=COVERAGE_FLOOR, min_n=MIN_ACCEPTED):
    ok = [p for p in points if p["coverage"] is not None and p["coverage"] >= floor and p["n_accepted"] >= min_n]
    front = pareto_front(ok)
    if not front:
        return None
    return sorted(front, key=lambda p: (-p["pass_rate_accepted"], p["wall_mean_accepted_s"], p["tau"]))[0]


def eval_heldout(held, tau, override=False, margin=0.3, n_boot=N_BOOT):
    conf = np.array([r["conf"] for r in held], dtype=float)
    cor = np.array([r["correct"] for r in held], dtype=float)
    wall = np.array([r["wall_s"] for r in held], dtype=float)
    dis = np.array([np.nan if r["disagree"] is None else r["disagree"] for r in held], dtype=float)
    esc = escalate_mask(conf, dis if np.isfinite(dis).any() else None, tau, override, margin)
    acc = ~esc

    def d_pass(idx):
        a = acc[idx]
        return cor[idx][a].mean() - cor[idx].mean() if a.any() else np.nan

    def d_wall(idx):
        a = acc[idx]
        return wall[idx][a].mean() - wall[idx].mean() if a.any() else np.nan

    res = {"tau": tau, "n": len(held), "coverage": r6(acc.mean()), "escalation_rate": r6(esc.mean()),
           "baseline_pass_rate": r6(cor.mean()), "accepted_pass_rate": r6(cor[acc].mean()) if acc.any() else None,
           "delta_pass_vs_accept_all": paired_bootstrap(d_pass, len(held), n_boot),
           "delta_wall_s_vs_accept_all": paired_bootstrap(d_wall, len(held), n_boot),
           "wall_accepted": _lat(wall[acc]), "wall_all": _lat(wall), "by_role": {}, "role_mix_all": {}, "role_mix_accepted": {}}
    roles = np.array([r["role"] or "unknown" for r in held])
    for role in sorted(set(roles)):
        m = roles == role
        ma = m & acc
        res["role_mix_all"][role] = r6(m.mean())
        res["role_mix_accepted"][role] = r6(ma.sum() / max(acc.sum(), 1))
        res["by_role"][role] = {"n": int(m.sum()), "pass_rate": r6(cor[m].mean()),
                                "pass_ci95": _role_ci(cor[m], n_boot),
                                "wall": _lat(wall[m]), "escalation_rate": r6(esc[m].mean()),
                                "n_accepted": int(ma.sum()),
                                "accepted_pass_rate": r6(cor[ma].mean()) if ma.any() else None}
    return res


def _role_ci(c, n_boot):
    return paired_bootstrap(lambda idx: c[idx].mean(), len(c), n_boot)


def shadow_sweep(rows, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8)):
    """Decision-model side only (no outcome field): defer-rate vs uncertainty threshold, time-ordered split."""
    rows = sorted(rows, key=lambda r: r["ts"])
    k = int(0.6 * len(rows))
    cal, held = rows[:k], rows[k:]

    def summ(rs):
        u = np.array([r["uncertainty_score"] for r in rs], dtype=float)
        out = {"n": len(rs), "uncertainty": _lat(u),
               "source_mix": _mix([r.get("decision_source") for r in rs])}
        out["sweep"] = [{"thr": t, "defer_rate": r6((u >= t).mean())} for t in thresholds]
        out["role_mix"] = _mix([ROLE_ALIAS.get((r.get("chosen_action") or "none").split(":")[0],
                                               (r.get("chosen_action") or "none").split(":")[0]) for r in rs])
        return out

    return {"calibration": summ(cal), "held_out": summ(held), "cal_end_ts": cal[-1]["ts"] if cal else None,
            "held_start_ts": held[0]["ts"] if held else None,
            "fields_present": ["uncertainty_score", "q_robust_confidence", "q_topk", "chosen_action", "decision_source",
                               "uncertainty_components"],
            "fields_absent": ["outcome/pass", "wall_s", "request_id (null)", "elephant_disagreement", "knowline_confidence"]}


def _mix(vals):
    n = max(len(vals), 1)
    keys = sorted({str(v) for v in vals})
    return {k: r6(sum(1 for v in vals if str(v) == k) / n) for k in keys}


def regime_table(rows):
    out = {}
    for reg in sorted({r["regime"] for r in rows}):
        rs = [r for r in rows if r["regime"] == reg]
        d = {"n_questions": len(rs), "trials": sorted({r["trial_id"] for r in rs}),
             "pass_rate": r6(np.mean([r["correct"] for r in rs])),
             "wall": _lat([r["wall_s"] for r in rs if r["wall_s"] is not None]), "by_role": {}}
        for role in sorted({r["role"] or "unknown" for r in rs}):
            x = [r for r in rs if (r["role"] or "unknown") == role]
            d["by_role"][role] = {"n": len(x), "pass_rate": r6(np.mean([r["correct"] for r in x])),
                                  "wall_mean_s": r6(np.mean([r["wall_s"] for r in x if r["wall_s"] is not None]))}
        out[reg] = d
    return out


# ---------------------------------------------------------------- main
def build():
    trials = load_journal()
    boundary, _, _ = last_cached_dispatch_ts()
    regimes = classify_regime(trials, boundary)
    rows = extract_questions(trials, regimes)
    clean = [r for r in rows if r["regime"] == "post_BP_clean"]
    scored = [r for r in clean if r["conf"] is not None and r["wall_s"] is not None]
    cal, held, cut = time_split(scored)
    cal_pts = sweep([r["conf"] for r in cal], [r["correct"] for r in cal], [r["wall_s"] for r in cal])
    front = pareto_front(cal_pts)
    pick = select_tau(cal_pts)
    n_dis = sum(r["disagree"] is not None for r in rows)
    out = {"schema": "decision_routing_threshold_cal.v1", "seed": SEED, "n_boot": N_BOOT,
           "trial_range": list(TRIAL_RANGE), "trials": [trial_summary(t) for t in trials],
           "regime_boundary": {"rule": "pre_BP_cache_poisoned if trial eval window starts at/before last dispatch with "
                                       "cached_prompt_tokens>0 on :8074; derived from dispatch log, not hardcoded",
                               "last_8074_cached_dispatch_ts": boundary,
                               "trial_regimes": {str(k): v for k, v in regimes.items()}},
           "regime_table": regime_table(rows), "schema_audit": schema_audit(),
           "field_availability": {"questions_total": len(rows), "with_confidence": sum(r["conf"] is not None for r in rows),
                                  "confidence_sources": sorted({r["conf_src"] for r in rows if r["conf_src"]}),
                                  "with_wall_s": sum(r["wall_s"] is not None for r in rows),
                                  "with_role": sum(r["role"] is not None for r in rows),
                                  "with_elephant_8197_disagreement": n_dis,
                                  "with_knowline_8198_confidence": 0,
                                  "note": "confidence is completion_probabilities_geomean of the serving model, used as the "
                                          "KnowLine-confidence PROXY; no :8197/:8198 raw margins exist in T1703..T1738"},
           "split": {"calibration_trials_max": cut, "n_calibration": len(cal), "n_held_out": len(held),
                     "leakage_free": bool(not cal or not held or max(r["trial_id"] for r in cal) < min(r["trial_id"] for r in held))},
           "knowline_sweep_calibration": cal_pts, "pareto_calibration": front, "selected": pick,
           "elephant_override": {"status": "NOT_EVALUABLE_ON_REAL_DATA" if n_dis == 0 else "EVALUATED",
                                 "reason": "no per-question :8197 disagreement field logged" if n_dis == 0 else ""}}
    if pick and held:
        out["held_out_selected"] = eval_heldout(held, pick["tau"])
        out["held_out_sweep"] = sweep([r["conf"] for r in held], [r["correct"] for r in held], [r["wall_s"] for r in held])
        out["pareto_held_out"] = pareto_front(out["held_out_sweep"])
    if n_dis:
        dis = [r["disagree"] for r in cal]
        out["elephant_sweep_calibration"] = {str(m): sweep([r["conf"] for r in cal], [r["correct"] for r in cal],
                                                          [r["wall_s"] for r in cal], disagree=dis, override=True, margin=m)
                                             for m in DISAGREE_MARGINS}
    out["decision_model_shadow"] = shadow_sweep(load_shadow())
    out["recommendations"] = recommend(out)
    return out


def recommend(o):
    rec = []
    p = o.get("selected")
    h = o.get("held_out_selected")
    if p and h:
        d = h["delta_pass_vs_accept_all"]
        sig = d["lo"] is not None and d["lo"] > 0
        rec.append(f"KnowLine-proxy tau={p['tau']} (calibration, coverage floor {COVERAGE_FLOOR}); held-out pass delta "
                   f"{d['point']} CI [{d['lo']}, {d['hi']}] -> {'significant' if sig else 'NOT significant: keep as shadow guardrail only'}")
    rec.append("Caveat: accepted-vs-all deltas are selective-prediction contrasts on logged routes (confident answers are "
               "easier/shorter); no counterfactual outcome exists for escalated queries, so this is not a causal routing gain.")
    rec.append("Calibrate ONLY on post_BP_clean trials; exclude pre_BP_cache_poisoned rows from train_routing_models.")
    rec.append("Log per question: knowline_8198_conf, elephant_8197_disagreement_margin, both raw logprob summaries, "
               "escalation_decision, cache_n for :8074, and request_id joinable to uncertainty_shadow rows.")
    rec.append("Do not enable Elephant override_on_disagree until margins are logged; offline engine is ready and tested.")
    rec.append("uncertainty_shadow lacks outcome/wall fields, so it can calibrate defer-rate only, not quality.")
    return rec


def to_md(o):
    L = ["# Decision-model routing threshold calibration", "",
         f"Schema `{o['schema']}`; seed {o['seed']}; bootstrap {o['n_boot']}; offline, read-only, task-agnostic.", "",
         "## Schema honesty", ""]
    fa = o["field_availability"]
    L += [f"- Questions parsed (T1703..T1738): {fa['questions_total']}; with confidence: {fa['with_confidence']} "
          f"(source {fa['confidence_sources']}); with wall time: {fa['with_wall_s']}; with role: {fa['with_role']}",
          f"- :8197 disagreement per question: {fa['with_elephant_8197_disagreement']}; :8198 confidence per question: "
          f"{fa['with_knowline_8198_confidence']} (absent, not fabricated)", f"- {fa['note']}",
          f"- Dispatch ports seen: {o['schema_audit']['dispatch']['ports']}",
          f"- Serving-calls :8197/:8198 rows: {o['schema_audit']['serving_calls']['rows_port_8197']}/"
          f"{o['schema_audit']['serving_calls']['rows_port_8198']}",
          f"- Progress stream port mentions: {o['schema_audit']['progress']['port_mentions']}", "",
          "## Pre-BP vs post-BP regime", "",
          f"Boundary (last :8074 dispatch with cached tokens): `{o['regime_boundary']['last_8074_cached_dispatch_ts']}`", "",
          "| regime | trials | n | pass | wall mean s | wall p95 s |", "|---|---|---|---|---|---|"]
    for k, v in o["regime_table"].items():
        L.append(f"| {k} | {len(v['trials'])} | {v['n_questions']} | {v['pass_rate']} | {v['wall']['mean']} | {v['wall']['p95']} |")
    L += ["", "## KnowLine-proxy confidence sweep (calibration split, clean only)", "",
          f"Split: calibration trials <= {o['split']['calibration_trials_max']} (n={o['split']['n_calibration']}), "
          f"held-out n={o['split']['n_held_out']}, leakage-free={o['split']['leakage_free']}", "",
          "| tau | coverage | esc rate | pass (accepted) | wall mean s |", "|---|---|---|---|---|"]
    for p in o["knowline_sweep_calibration"]:
        L.append(f"| {p['tau']} | {p['coverage']} | {p['escalation_rate']} | {p['pass_rate_accepted']} | {p['wall_mean_accepted_s']} |")
    L += ["", f"Pareto taus: {[p['tau'] for p in o['pareto_calibration']]}; selected: {o['selected'] and o['selected']['tau']}", ""]
    h = o.get("held_out_selected")
    if h:
        L += ["## Held-out evaluation", "", f"tau={h['tau']} n={h['n']} coverage={h['coverage']} escalation={h['escalation_rate']}",
              f"- pass accepted {h['accepted_pass_rate']} vs all {h['baseline_pass_rate']}; paired delta "
              f"{h['delta_pass_vs_accept_all']}", f"- wall delta {h['delta_wall_s_vs_accept_all']}",
              f"- wall accepted {h['wall_accepted']}; all {h['wall_all']}", f"- role mix all {h['role_mix_all']}; accepted {h['role_mix_accepted']}", "",
              "| role | n | pass | pass CI | wall p50 | wall mean | wall p95 | esc |", "|---|---|---|---|---|---|---|---|"]
        for role, v in h["by_role"].items():
            L.append(f"| {role} | {v['n']} | {v['pass_rate']} | [{v['pass_ci95']['lo']}, {v['pass_ci95']['hi']}] | "
                     f"{v['wall']['p50']} | {v['wall']['mean']} | {v['wall']['p95']} | {v['escalation_rate']} |")
    L += ["", "## Elephant override", "", f"{o['elephant_override']['status']}: {o['elephant_override']['reason']}", "",
          "## Decision-model shadow (defer rate only)", ""]
    for name in ("calibration", "held_out"):
        s = o["decision_model_shadow"][name]
        L.append(f"- {name}: n={s['n']} uncertainty {s['uncertainty']} role mix {s['role_mix']}")
    L += ["", "## Recommendations", ""] + [f"- {x}" for x in o["recommendations"]]
    return "\n".join(L) + "\n"


def sanitize(text):
    return re.sub(r"\d{12,19}", lambda m: "#" * len(m.group(0)), text)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--output-md", required=True)
    a = ap.parse_args(argv)
    o = r6(build())
    Path(a.output_json).write_text(sanitize(json.dumps(o, indent=1, sort_keys=True)) + "\n")
    Path(a.output_md).write_text(sanitize(to_md(o)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
