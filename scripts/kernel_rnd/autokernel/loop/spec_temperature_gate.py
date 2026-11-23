"""A speculative-decoding / acceptance lever is not KEEP or DROP on greedy evidence alone.

Pure decision (AK-TEMP-AXIS-4). Greedy evidence parked tree drafting while sampled trees accept
7-11% more tokens per verify at the served temperature (DICE replay, research 03c100462), and
at T > 0 the correctness criterion is a DISTRIBUTION, not token identity. So a lever's evidence
must carry

  1. a measured arm at the production-weighted served temperature (`production_temperature`), and
  2. for every sampled (T > 0) arm, a SPEC-PIT.1 distribution result against no-draft.

Greedy identity (T = 0) remains a separate reproducibility check. For each sampled
arm, spec_pit contains a SPEC-PIT.1 entry with temperature, top_p, top_k, exact_path, against="no-draft",
arm and ref as lists of requests (each request a list of PIT/rank records), and selection
"all" (both capture every position) or "match_keys" (paired requests with co-captured keys).
The sampler fields must match the sampling arm. Summaries alone are not distribution evidence.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

if __package__.startswith("scripts."):
    from scripts.kernel_rnd.dist_gate import spec_dist_gate
else:
    from dist_gate import spec_dist_gate

from . import sampling_axis

GATE_ID = "spec.served_temperature"
PIT_GATE_ID = "SPEC-PIT.1"


def production_temperature(served: Iterable[float], weights: Mapping[float, float] | None = None) -> float:
    """The production-weighted served temperature: the heaviest served T. With no measured
    weights that is :8083 direct traffic (30 of 32 /slots snapshots), i.e. 1.0."""
    served = tuple(served)
    if weights:
        usable = {t: w for t, w in weights.items() if t in served and w > 0}
        if usable:
            return max(sorted(usable), key=lambda t: usable[t])
    return sampling_axis.DIRECT_8083_TEMPERATURE


def applies(result: Mapping[str, Any]) -> bool:
    """A RESULT is a spec-decode/acceptance lever when it says so or its own text does."""
    return bool(result.get("spec_decode") is True or sampling_axis.is_spec_decode(result))


def _pit_check(arm: Mapping[str, Any], results: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    t = arm["temperature"]
    base = {"gate": PIT_GATE_ID, "temperature": t}
    mine = [r for r in results if isinstance(r, Mapping) and r.get("gate") == PIT_GATE_ID
            and isinstance(r.get("temperature"), (int, float)) and not isinstance(r["temperature"], bool)
            and math.isclose(r["temperature"], t)
            and all(r.get(k) == arm.get(k) for k in ("top_p", "top_k", "exact_path"))]
    if not mine:
        return {**base, "passed": False, "verdict": "INCONCLUSIVE", "why": f"no {PIT_GATE_ID} records at T={t:g}"}
    r = mine[-1]
    if r.get("against") != "no-draft" or r.get("selection") not in ("all", "match_keys"):
        return {**base, "passed": False, "verdict": "INCONCLUSIVE", "why": "no no-draft reference or selection matching"}
    try:
        candidate, ref = r["arm"], r["ref"]
        if not all(isinstance(qs, list) and qs and all(isinstance(q, list) for q in qs)
                   for qs in (candidate, ref)):
            raise ValueError("arm and reference must be lists of requests")
        for qs in (candidate, ref):
            for q in qs:
                for rec in q:
                    if not isinstance(rec, Mapping):
                        raise ValueError("invalid PIT record")
                    if "pit_less" in rec:
                        less, tie, rank = rec["pit_less"], rec["pit_tie"], rec["rank"]
                        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                                   for x in (less, tie)) or not isinstance(rank, int) or isinstance(rank, bool) or (rank < 0 and less >= 0):
                            raise ValueError("invalid PIT masses or rank")
                        if less >= 0 and (tie <= 0 or less + tie > 1.000001):
                            raise ValueError("invalid PIT masses")
                    else:
                        probs, token = rec["probs"], rec["token"]
                        if not isinstance(probs, Mapping) or not probs or not all(
                            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0
                            for x in probs.values()) or not math.isclose(sum(probs.values()), 1.0, abs_tol=1e-6):
                            raise ValueError("invalid target probabilities")
                        hash(token)
                    if r["selection"] == "match_keys":
                        hash(rec["key"])
        # A short or out-of-support reference cannot calibrate the instrument.
        ref_values, ref_oos = spec_dist_gate.pit_values(ref)
        if ref_oos or len(ref_values) < spec_dist_gate.THRESHOLDS["min_tokens"]:
            raise ValueError("reference PIT records insufficient or out of support")
        result = spec_dist_gate.gate(candidate, ref, match_keys=r["selection"] == "match_keys")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return {**base, "passed": False, "verdict": "INCONCLUSIVE", "why": f"invalid or missing PIT/rank records: {exc}"}
    verdict = result["verdict"]
    return {**base, "passed": verdict == "PASS", "verdict": verdict, "distribution": result,
            "why": f"{PIT_GATE_ID} {verdict}: " + ("; ".join(result["reasons"]) or "distribution passed")}


def decide(sampling: Any, pit_results: Iterable[Mapping[str, Any]] | None, served: Iterable[float], *,
           weights: Mapping[float, float] | None = None) -> dict[str, Any]:
    """{ok, gate, reason, checks}: ok False means the lever cannot be KEEP or DROP yet."""
    served = tuple(served)
    # An offline projection is not evidence of a run: only measured arms satisfy this gate.
    arms = [a for a in sampling_axis.arms(sampling) if a.get("kind") != "projection"]
    checks: list[dict[str, Any]] = []
    target = production_temperature(served, weights)
    if not arms:
        return {"ok": False, "gate": GATE_ID, "checks": checks,
                "reason": "evidence sampling is unknown: no served-temperature arm can be shown"}
    if not any(math.isclose(a["temperature"], target) for a in arms):
        have = sorted({a["temperature"] for a in arms})
        return {"ok": False, "gate": GATE_ID, "checks": checks,
                "reason": f"no arm at the production-weighted served temperature T={target:g} (evidence at {have})"}
    checks.append({"gate": GATE_ID, "temperature": target, "passed": True, "why": "served-T arm present"})
    results = list(pit_results or ())
    for a in arms:
        if a["temperature"] > 0:
            checks.append(_pit_check(a, results))
    failed = [c for c in checks if not c["passed"]]
    if failed:
        return {"ok": False, "gate": PIT_GATE_ID, "checks": checks, "reason": "; ".join(c["why"] for c in failed)}
    return {"ok": True, "gate": GATE_ID, "checks": checks, "reason": "served-T arm and distribution gate passed"}
