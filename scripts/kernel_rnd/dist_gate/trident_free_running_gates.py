#!/usr/bin/env python3
"""TRIDENT drafter-promotion gates T1-T6 (SPEC-TRIDENT-FREE-RUNNING-GATES-1).

Pure Python (stdlib only), deterministic, no inference. Verdicts: PASS / FAIL / INCONCLUSIVE.

Payload (JSON) layout::

  {"boots": [{"boot": "b0",
              "natural": {"baseline": ARM, "candidate": ARM},   # primary: thinking on, natural EOS
              "forced":  {"baseline": ARM, "candidate": ARM}},  # optional secondary diagnostic
             ...],
   "hygiene": {"baseline": H, "candidate": H},
   "paired":  [{"id": "p0", "baseline": true, "candidate": false}, ...],
   "batch_sweep": {"1": {"baseline_step_ms":, "candidate_step_ms":, "baseline_accl":, "candidate_accl":}, ...},
   "d2h": {"syncs_per_round": 1.0, "host_sync_latency_share": 0.02}}

ARM = {"enable_thinking": bool, "ignore_eos": bool, "tokens": N, "accl": x, "step_ms": x}
      wall_time_ms = tokens / accl * step_ms ; effective tok/s = 1000 * accl / step_ms.
H   = {"n": N, "unclosed_think": k, "cap_hits": k, "stutter_loops": k}  or  {"texts": [str, ...], "cap_hits": k}
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from typing import List, Optional

PASS, FAIL, INCONCLUSIVE = "PASS", "FAIL", "INCONCLUSIVE"

# Documented thresholds. Changing these changes gate verdicts.
THRESHOLDS = {
    "min_boots": 3,                    # T1/T2: independent server boots required
    "min_natural_tps_gain": 0.02,      # T1/T2: natural-EOS effective tok/s gain required (+2%)
    "forced_gain_flag": 0.05,          # T1: forced ignore_eos gain that makes a flat natural result a false positive
    "natural_flat_tol": 0.01,          # T1/T2: natural gain <= this counts as flat
    "min_wall_gain": 0.02,             # T2: wall-time reduction required (ratio <= 0.98)
    "tol_unclosed_think": 0.005,       # T3: allowed rate increase vs baseline
    "tol_cap_hits": 0.01,
    "tol_stutter": 0.005,
    "stutter_min_repeats": 4,          # T3: consecutive repeats of a 2-gram that count as a loop
    "alpha": 0.05,                     # T4
    "power": 0.80,
    "min_pairs": 20,                   # T4: fewer paired prompts -> INCONCLUSIVE
    "max_mde_pp": 5.0,                 # T4: MDE above this is underpowered
    "strict_power": False,             # T4: underpowered -> INCONCLUSIVE when True
    "required_batches": (1, 2, 4),     # T5
    "step_ms_tol": 0.03,               # T5: allowed candidate step_ms increase vs baseline
    "min_speedup": 1.0,                # T5: speedup must exceed this at each B
    "max_d2h_syncs_per_round": 1.0,    # T6
    "max_host_sync_share": 0.10,       # T6 (optional field)
    "min_beta_lambda_ratio": 0.30,     # DPO guard
}


def _th(thresholds: Optional[dict]) -> dict:
    t = dict(THRESHOLDS)
    t.update(thresholds or {})
    return t


def _v(verdict: str, reasons: List[str], **extra) -> dict:
    return {"verdict": verdict, "reasons": reasons, **extra}


def wall_time_ms(arm: dict) -> float:
    return arm["tokens"] / arm["accl"] * arm["step_ms"]


def eff_tps(arm: dict) -> float:
    return 1000.0 * arm["accl"] / arm["step_ms"]


def _med(xs):
    return statistics.median(xs)


# ---------------------------------------------------------------- T1
def gate_t1_natural_eos_accl(boots: List[dict], thresholds: Optional[dict] = None) -> dict:
    t = _th(thresholds)
    if not boots:
        return _v(INCONCLUSIVE, ["no paired traces"])
    for b in boots:
        for side in ("baseline", "candidate"):
            arm = (b.get("natural") or {}).get(side)
            if arm is None:
                return _v(INCONCLUSIVE, [f"boot {b.get('boot')}: missing natural.{side}"])
            if arm.get("enable_thinking") is None or arm.get("ignore_eos") is None:
                return _v(INCONCLUSIVE, [f"boot {b.get('boot')}: enable_thinking/ignore_eos not recorded"])
            if arm["enable_thinking"] is not True or arm["ignore_eos"] is not False:
                return _v(FAIL, [f"boot {b.get('boot')}: primary trace must have enable_thinking=True and "
                                 f"ignore_eos=False ({side})"])
    accl_r = _med([b["natural"]["candidate"]["accl"] / b["natural"]["baseline"]["accl"] for b in boots])
    tps_r = _med([eff_tps(b["natural"]["candidate"]) / eff_tps(b["natural"]["baseline"]) for b in boots])
    nat_gain = tps_r - 1.0
    out = {"natural_accl_ratio": accl_r, "natural_tps_gain": nat_gain, "forced_tps_gain": None,
           "forced_decode_false_positive": False}
    forced = [b["forced"] for b in boots if b.get("forced")]
    if forced:
        out["forced_tps_gain"] = _med([eff_tps(f["candidate"]) / eff_tps(f["baseline"]) for f in forced]) - 1.0
        if out["forced_tps_gain"] >= t["forced_gain_flag"] and nat_gain <= t["natural_flat_tol"]:
            out["forced_decode_false_positive"] = True
            return _v(FAIL, [f"forced_decode_false_positive: ignore_eos {out['forced_tps_gain']:+.1%} but "
                             f"natural-EOS {nat_gain:+.1%}"], **out)
    if nat_gain < t["min_natural_tps_gain"] or accl_r < 1.0:
        return _v(FAIL, [f"natural-EOS gain {nat_gain:+.1%} (accL ratio {accl_r:.3f}) below required "
                         f"{t['min_natural_tps_gain']:+.1%}"], **out)
    return _v(PASS, [f"natural-EOS tok/s {nat_gain:+.1%}, accL x{accl_r:.3f}"], **out)


# ---------------------------------------------------------------- T2
def gate_t2_decomposed_wall_time(boots: List[dict], thresholds: Optional[dict] = None) -> dict:
    t = _th(thresholds)
    if len(boots) < t["min_boots"]:
        return _v(INCONCLUSIVE, [f"{len(boots)} boots < {t['min_boots']} required"])
    rows = []
    for b in boots:
        nat = b.get("natural") or {}
        base, cand = nat.get("baseline"), nat.get("candidate")
        if base is None or cand is None:
            return _v(INCONCLUSIVE, [f"boot {b.get('boot')}: missing natural baseline/candidate"])
        rows.append({"tokens": cand["tokens"] / base["tokens"], "accl": cand["accl"] / base["accl"],
                     "step_ms": cand["step_ms"] / base["step_ms"],
                     "wall": wall_time_ms(cand) / wall_time_ms(base),
                     "tps": eff_tps(cand) / eff_tps(base)})
    med = {k: _med([r[k] for r in rows]) for k in rows[0]}
    mean_wall = statistics.fmean(r["wall"] for r in rows)
    out = {"median": med, "mean_wall_ratio": mean_wall, "boots": len(rows)}
    tps_gain = med["tps"] - 1.0
    wall_gain = 1.0 - med["wall"]
    if wall_gain > 0 and tps_gain <= t["natural_flat_tol"]:
        why = "shorter token_count" if med["tokens"] < 1.0 else "step_ms overhead cancels accL gain"
        return _v(FAIL, [f"illusory speedup: wall {-wall_gain:+.1%} but effective tok/s {tps_gain:+.1%} ({why})"], **out)
    if med["accl"] > 1.0 and med["step_ms"] > med["accl"] and tps_gain < 0:
        return _v(FAIL, ["step_ms overhead cancels accL gain"], **out)
    if wall_gain < t["min_wall_gain"] or tps_gain < t["min_natural_tps_gain"]:
        return _v(FAIL, [f"wall {-wall_gain:+.1%}, tok/s {tps_gain:+.1%} below required gains"], **out)
    return _v(PASS, [f"median wall {-wall_gain:+.1%}, tok/s {tps_gain:+.1%} over {len(rows)} boots"], **out)


# ---------------------------------------------------------------- T3
def count_2gram_stutter(text: str, min_repeats: int = 4) -> int:
    """Number of runs where one whitespace-token 2-gram repeats >= min_repeats times consecutively."""
    w = text.split()
    runs, i = 0, 0
    while i + 1 < len(w):
        j = i
        while j + 3 < len(w) and w[j + 2] == w[i] and w[j + 3] == w[i + 1]:
            j += 2
        reps = (j - i) // 2 + 1
        if reps >= min_repeats:
            runs += 1
            i = j + 2
        else:
            i += 1
    return runs


def _hyg(h: dict, minrep: int) -> dict:
    if "texts" in h:
        texts = h["texts"]
        return {"n": len(texts),
                "unclosed_think": sum(1 for s in texts if s.count("<think>") > s.count("</think>")),
                "cap_hits": h.get("cap_hits", 0),
                "stutter_loops": sum(count_2gram_stutter(s, minrep) for s in texts)}
    return {k: h.get(k, 0) for k in ("n", "unclosed_think", "cap_hits", "stutter_loops")}


def gate_t3_hygiene_counters(hygiene: dict, thresholds: Optional[dict] = None) -> dict:
    t = _th(thresholds)
    try:
        base = _hyg(hygiene["baseline"], t["stutter_min_repeats"])
        cand = _hyg(hygiene["candidate"], t["stutter_min_repeats"])
    except KeyError:
        return _v(INCONCLUSIVE, ["hygiene baseline/candidate missing"])
    if base["n"] <= 0 or cand["n"] <= 0:
        return _v(INCONCLUSIVE, ["empty hygiene sample"])
    fails, rates = [], {}
    for key, tol in (("unclosed_think", "tol_unclosed_think"), ("cap_hits", "tol_cap_hits"),
                     ("stutter_loops", "tol_stutter")):
        rb, rc = base[key] / base["n"], cand[key] / cand["n"]
        rates[key] = {"baseline": rb, "candidate": rc, "baseline_count": base[key], "candidate_count": cand[key]}
        if rc > rb + t[tol]:
            fails.append(f"{key} rate {rb:.3f} -> {rc:.3f} exceeds tolerance {t[tol]}")
    return _v(FAIL if fails else PASS, fails or ["hygiene counters within tolerance"], rates=rates)


# ---------------------------------------------------------------- T4
def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if n <= 1000:
        tail = math.ldexp(sum(math.comb(n, i) for i in range(k + 1)), -n)
    else:
        log2 = math.log(2.0)
        lg_n1 = math.lgamma(n + 1)
        tail = sum(math.exp(lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * log2)
                   for i in range(k + 1))
    return min(1.0, 2.0 * tail)


def _z(p: float) -> float:
    from statistics import NormalDist
    return NormalDist().inv_cdf(p)


def mde_pp(n: int, discordant_rate: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Minimum detectable paired accuracy difference (percentage points), normal approximation."""
    if n <= 0:
        return float("inf")
    return (_z(1 - alpha / 2) + _z(power)) * math.sqrt(discordant_rate / n) * 100.0


def gate_t4_paired_mcnemar_power(paired: List[dict], thresholds: Optional[dict] = None) -> dict:
    t = _th(thresholds)
    n = len(paired)
    b = sum(1 for r in paired if r["baseline"] and not r["candidate"])
    c = sum(1 for r in paired if not r["baseline"] and r["candidate"])
    p = mcnemar_exact_p(b, c)
    delta = (c - b) / n * 100.0 if n else 0.0
    mde = mde_pp(n, (b + c) / n if n else 0.0, t["alpha"], t["power"])
    stmt = (f"N={n}, discordant b={b} c={c}; MDE {mde:.2f}pp at alpha={t['alpha']}, power={t['power']}; "
            f"observed delta {delta:+.2f}pp (p={p:.4f})")
    out = {"p_value": p, "discordant_b": b, "discordant_c": c, "delta_pp": delta, "mde_pp": mde,
           "power_statement": stmt, "n": n}
    if n < t["min_pairs"]:
        return _v(INCONCLUSIVE, [f"N={n} < {t['min_pairs']} paired prompts", stmt], **out)
    if p < t["alpha"] and delta < 0:
        return _v(FAIL, [f"significant accuracy regression: {stmt}"], **out)
    if t["strict_power"] and mde > t["max_mde_pp"]:
        return _v(INCONCLUSIVE, [f"underpowered: {stmt}"], **out)
    return _v(PASS, [stmt], **out)


# ---------------------------------------------------------------- T5
def gate_t5_batch_step_ms_sweep(sweep: dict, thresholds: Optional[dict] = None) -> dict:
    t = _th(thresholds)
    sweep = {int(k): v for k, v in (sweep or {}).items()}
    missing = [B for B in t["required_batches"] if B not in sweep]
    if missing:
        return _v(INCONCLUSIVE, [f"missing required batch sizes {missing}"])
    fails, per = [], {}
    for B in t["required_batches"]:
        r = sweep[B]
        step_r = r["candidate_step_ms"] / r["baseline_step_ms"]
        speed = (r["candidate_accl"] / r["candidate_step_ms"]) / (r["baseline_accl"] / r["baseline_step_ms"])
        per[B] = {"step_ms_ratio": step_r, "speedup": speed}
        if step_r > 1.0 + t["step_ms_tol"]:
            fails.append(f"B={B}: step_ms regressed x{step_r:.3f}")
        if speed <= t["min_speedup"]:
            fails.append(f"B={B}: speedup {speed:.3f} not > {t['min_speedup']}")
    return _v(FAIL if fails else PASS, fails or ["step_ms and speedup hold at B in {1,2,4}"], per_batch=per)


# ---------------------------------------------------------------- T6
def gate_t6_d2h_sync_budget(d2h: dict, thresholds: Optional[dict] = None) -> dict:
    t = _th(thresholds)
    if not d2h or d2h.get("syncs_per_round") is None:
        return _v(INCONCLUSIVE, ["no rocprof D2H sync count"])
    s = d2h["syncs_per_round"]
    if s > t["max_d2h_syncs_per_round"]:
        return _v(FAIL, [f"{s} D2H syncs/round > {t['max_d2h_syncs_per_round']}"], syncs_per_round=s)
    share = d2h.get("host_sync_latency_share")
    if share is not None and share > t["max_host_sync_share"]:
        return _v(FAIL, [f"host-sync latency share {share:.1%} > {t['max_host_sync_share']:.0%}"], syncs_per_round=s)
    return _v(PASS, [f"{s} D2H syncs/round within budget"], syncs_per_round=s)


# ---------------------------------------------------------------- DPO guard
def dpo_beta_lambda_guard(beta: float, lam: float, thresholds: Optional[dict] = None) -> dict:
    """Flag skewed beta/lambda (e.g. 0.20/0.80 = 0.25) that co-inflates shared-prefix loops."""
    t = _th(thresholds)
    if lam <= 0:
        return _v(FAIL, ["lambda must be > 0"], ratio=None)
    ratio = beta / lam
    if ratio <= t["min_beta_lambda_ratio"]:
        return _v(FAIL, [f"beta/lambda={ratio:.3f} <= {t['min_beta_lambda_ratio']}: loop-inflation risk"], ratio=ratio)
    return _v(PASS, [f"beta/lambda={ratio:.3f} balanced"], ratio=ratio)


# ---------------------------------------------------------------- aggregate
def evaluate_trident_gates(payload: dict, thresholds: Optional[dict] = None) -> dict:
    boots = payload.get("boots", [])
    gates = {
        "T1": gate_t1_natural_eos_accl(boots, thresholds),
        "T2": gate_t2_decomposed_wall_time(boots, thresholds),
        "T3": gate_t3_hygiene_counters(payload.get("hygiene") or {}, thresholds),
        "T4": gate_t4_paired_mcnemar_power(payload.get("paired", []), thresholds),
        "T5": gate_t5_batch_step_ms_sweep(payload.get("batch_sweep"), thresholds),
        "T6": gate_t6_d2h_sync_budget(payload.get("d2h"), thresholds),
    }
    vs = [g["verdict"] for g in gates.values()]
    overall = FAIL if FAIL in vs else INCONCLUSIVE if INCONCLUSIVE in vs else PASS
    out = {"verdict": overall, "gates": gates,
           "reasons": [f"{k}: {g['verdict']}: {g['reasons'][0]}" for k, g in gates.items() if g["verdict"] != PASS]}
    if "dpo" in payload:
        out["dpo_guard"] = dpo_beta_lambda_guard(payload["dpo"]["beta"], payload["dpo"]["lambda"], thresholds)
        if out["dpo_guard"]["verdict"] == FAIL:
            out["verdict"] = FAIL
            out["reasons"].append("DPO: " + out["dpo_guard"]["reasons"][0])
    return out


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: trident_free_running_gates.py <paired_traces.json>", file=sys.stderr)
        return 2
    with open(argv[0]) as f:
        res = evaluate_trident_gates(json.load(f))
    print(json.dumps(res, indent=2, default=str))
    return {PASS: 0, FAIL: 1}.get(res["verdict"], 3)


if __name__ == "__main__":
    sys.exit(main())
