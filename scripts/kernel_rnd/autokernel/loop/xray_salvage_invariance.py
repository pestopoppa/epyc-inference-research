"""AK-XRAY-SALVAGE-AND-INVARIANCE-GATES-1: pure-stdlib verification state machine.

Grounded in cuda-xray@17c1d2f59 (SALVAGE_CANDIDATE, control variance, KL policy),
ColabFold-CUDA (batch-invariant contraction sweep) and Tundra 167c53d1/707f71c9
(window-bound receipts, provenance digests). CPU-only; never touches a device.
Order of evaluation: receipt -> integer parity -> FP typed -> CONTROL_VARIANCE -> speedup.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics as st
import struct
from collections.abc import Callable, Sequence
from typing import Any

MAX_KL = 0.001
CONTROL_CV_MAX = 0.015
CONTROL_SPREAD_MAX = 0.02
SALVAGE_STANDALONE_GAIN = 0.10
SALVAGE_E2E_GAIN = 0.05
PROMOTE_MIN_SPEEDUP = 0.03
SWEEP_T = (2, 3, 4, 6, 7, 8, 15, 16)
PROVENANCE_KEYS = ("product_digest", "engine_digest", "binary_digest")
COUNTER_KEYS = ("window_start_ns", "window_end_ns", "telemetry_samples_in_window",
                "telemetry_samples_total")

PROMOTE = "PROMOTE_ELIGIBLE"
SALVAGE = "SALVAGE_CANDIDATE"
CONTROL_ABORT = "CONTROL_VARIANCE_ABORT"
REJECT = "REJECT"
RECEIPT_INVALID = "RECEIPT_INVALID"
NO_GAIN = "NO_SPEEDUP"


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def parse_json_log(text: Any) -> tuple[Any, str | None]:
    """Fail-closed JSON parse: (obj, None) or (None, reason). Truncated/malformed/non-object -> reason."""
    if not isinstance(text, (str, bytes)) or not text.strip():
        return None, "empty_or_non_text"
    try:
        obj = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    except (ValueError, UnicodeDecodeError) as e:
        return None, f"malformed_json:{type(e).__name__}"
    if not isinstance(obj, dict):
        return None, "not_an_object"
    return obj, None


def evaluate_integer_parity(ref: Sequence[Any], cand: Sequence[Any]) -> dict[str, Any]:
    """Exact parity for indices/argmax/expert IDs: any drift or non-int -> fail."""
    if len(ref) != len(cand):
        return {"ok": False, "drift": max(len(ref), len(cand)), "reason": "length_mismatch"}
    if not all(_is_int(v) for v in list(ref) + list(cand)):
        return {"ok": False, "drift": -1, "reason": "non_integer_values"}
    drift = sum(1 for a, b in zip(ref, cand) if a != b)
    return {"ok": drift == 0, "drift": drift, "reason": None if drift == 0 else "integer_drift"}


def evaluate_fp_policy(kl: Any, outputs: Sequence[float], *, tail: Sequence[float] = (),
                       poison: float | None = None, max_kl: float = MAX_KL) -> dict[str, Any]:
    """Typed FP gate: KL<=max_kl plus finite/poison/tail checks. Never used for integers."""
    reasons: list[str] = []
    if isinstance(kl, bool) or not isinstance(kl, (int, float)) or not math.isfinite(kl) or kl < 0:
        reasons.append("kl_invalid")
    elif kl > max_kl:
        reasons.append("kl_exceeds")
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in outputs):
        reasons.append("nonfinite_output")
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in tail):
        reasons.append("nonfinite_tail")
    if poison is not None and any(v == poison for v in list(outputs) + list(tail)):
        reasons.append("poison_survived")
    return {"ok": not reasons, "reasons": reasons}


def evaluate_control_variance(control: Sequence[float], *, cv_max: float = CONTROL_CV_MAX,
                              spread_max: float = CONTROL_SPREAD_MAX) -> dict[str, Any]:
    """Control self-variance: CV and (max-min)/mean. Fewer than 3 or bad samples -> unstable."""
    vals = list(control)
    if len(vals) < 3 or any(not isinstance(v, (int, float)) or isinstance(v, bool)
                            or not math.isfinite(v) or v <= 0 for v in vals):
        return {"stable": False, "reason": "insufficient_or_invalid_control"}
    mean = st.fmean(vals)
    cv = st.stdev(vals) / mean
    spread = (max(vals) - min(vals)) / mean
    return {"stable": cv <= cv_max and spread <= spread_max, "cv": cv, "spread": spread,
            "reason": None if cv <= cv_max and spread <= spread_max else "control_noisy"}


def validate_receipt(receipt: Any, held_back_oracle_sha256: str | None = None,
                     expected_provenance: dict[str, str] | None = None) -> list[str]:
    """Window-bound counters, e2e wall, immutable oracle hash, three distinct provenance digests."""
    if not isinstance(receipt, dict):
        return ["receipt_not_object"]
    errs: list[str] = []
    for k in COUNTER_KEYS:
        if not _is_int(receipt.get(k)) or receipt[k] < 0:
            errs.append(f"counter_missing_or_invalid:{k}")
    if not errs:
        if receipt["window_end_ns"] <= receipt["window_start_ns"]:
            errs.append("window_inverted")
        if receipt["telemetry_samples_in_window"] > receipt["telemetry_samples_total"]:
            errs.append("window_counter_exceeds_total")
        if receipt["telemetry_samples_in_window"] != receipt["telemetry_samples_total"]:
            errs.append("telemetry_outside_window")
    wall = receipt.get("app_wall_seconds")
    if isinstance(wall, bool) or not isinstance(wall, (int, float)) or not math.isfinite(wall) or wall <= 0:
        errs.append("app_wall_missing_or_invalid")
    oracle = receipt.get("oracle_sha256")
    if not isinstance(oracle, str) or len(oracle) != 64:
        errs.append("oracle_hash_missing")
    elif held_back_oracle_sha256 is not None and oracle != held_back_oracle_sha256:
        errs.append("oracle_hash_mismatch")
    prov = receipt.get("provenance")
    if not isinstance(prov, dict) or any(not isinstance(prov.get(k), str) or not prov.get(k)
                                         for k in PROVENANCE_KEYS):
        errs.append("provenance_missing")
    else:
        if len({prov[k] for k in PROVENANCE_KEYS}) != len(PROVENANCE_KEYS):
            errs.append("provenance_digests_not_distinct")
        if expected_provenance is not None and any(prov[k] != expected_provenance.get(k)
                                                   for k in PROVENANCE_KEYS):
            errs.append("provenance_mismatch")
    return errs


def decide(*, receipt: Any, int_ref: Sequence[int], int_cand: Sequence[int], kl: Any,
           fp_outputs: Sequence[float], fp_tail: Sequence[float] = (), poison: float | None = None,
           control: Sequence[float], candidate: Sequence[float], oracle_sha256: str | None = None,
           expected_provenance: dict[str, str] | None = None,
           e2e_gain: float = 0.0, higher_is_better: bool = True) -> dict[str, Any]:
    """State machine. Failed numerics + big speed => SALVAGE_CANDIDATE (non-promoting, auto_promote False).
    CONTROL_VARIANCE is evaluated strictly before any speedup is computed."""
    out: dict[str, Any] = {"auto_promote": False, "state": REJECT, "reasons": []}
    errs = validate_receipt(receipt, oracle_sha256, expected_provenance)
    if errs:
        out.update(state=RECEIPT_INVALID, reasons=errs)
        return out
    ip = evaluate_integer_parity(int_ref, int_cand)
    fp = evaluate_fp_policy(kl, fp_outputs, tail=fp_tail, poison=poison)
    out["integer_parity"], out["fp_policy"] = ip, fp
    ctrl = evaluate_control_variance(control)
    out["control_variance"] = ctrl
    if not ctrl["stable"]:
        out.update(state=CONTROL_ABORT, reasons=[ctrl["reason"]])
        return out  # abort before speedup verdict: speedup not computed
    cm, km = st.median(control), st.median(candidate) if len(candidate) else float("nan")
    if not math.isfinite(km) or cm <= 0:
        out.update(reasons=["candidate_invalid"])
        return out
    speedup = (km / cm - 1.0) if higher_is_better else (cm / km - 1.0)
    out["speedup"] = speedup
    numerics_ok = ip["ok"] and fp["ok"]
    if not numerics_ok:
        out["reasons"] = ([ip["reason"]] if not ip["ok"] else []) + fp["reasons"]
        if speedup >= SALVAGE_STANDALONE_GAIN or e2e_gain >= SALVAGE_E2E_GAIN:
            out["state"] = SALVAGE
        return out
    if speedup < PROMOTE_MIN_SPEEDUP:
        out.update(state=NO_GAIN, reasons=["speedup_below_threshold"])
        return out
    out.update(state=PROMOTE, auto_promote=True)
    return out


def may_auto_promote(decision: dict[str, Any]) -> bool:
    """Single promotion chokepoint: only PROMOTE_ELIGIBLE; SALVAGE_CANDIDATE is always blocked."""
    return decision.get("state") == PROMOTE and decision.get("auto_promote") is True


# ---- batch-invariant contraction determinism sweep -------------------------------------
def _bits(x: float) -> bytes:
    return struct.pack("<d", x)


def reference_contract(row: Sequence[float], t: int) -> float:
    """Batch-invariant contraction: fixed left-to-right order independent of batch size t."""
    acc = 0.0
    for v in row:
        acc += v
    return acc


def make_sweep_rows(k: int = 64, seed: int = 20261229) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.choice((1e8, -1e8, 1.0, 1e-8, 0.1)) * rng.random() for _ in range(k)] for _ in range(16)]


def batch_invariance_sweep(contract: Callable[[Sequence[float], int], float],
                           ts: Sequence[int] = SWEEP_T) -> dict[str, Any]:
    """Bitwise-compare contract(row, T) to the reference for each T (hidden/residual/Q8-tail rows)."""
    rows = make_sweep_rows()
    bad = []
    for t in ts:
        for i, row in enumerate(rows[:t]):
            if _bits(contract(row, t)) != _bits(reference_contract(row, t)):
                bad.append(t)
                break
    return {"ok": not bad, "failed_t": bad, "swept_t": list(ts)}


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
