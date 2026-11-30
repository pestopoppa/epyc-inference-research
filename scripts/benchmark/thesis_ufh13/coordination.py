"""Organizing Intelligence coordination metrics and Prop. 6 confound notes for UFH-13.

Implements five non-gating diagnostic metrics from Imas, Koh, Legg (2026), *Organizing
Intelligence* (``arXiv:2611.05417v1``), alongside the frozen OP-66 UFH-13 decision rule:

1. ``Delta_L_mosaic`` — Mosaic Complementarity Lift (Section 2.2, Prop. 4(ii)):
   ``Acc(Oracle(A0, A1)) - max(Acc(A0), Acc(A1))``.
2. ``eta_coord`` — Coordination Realization Efficiency:
   ``(Acc(A2) - Acc(A1)) / (Acc(Oracle(A0, A1)) - Acc(A1))``, using canonical ``arms.py``
   identities (``A1`` = frontdoor alone, ``A0`` = consultant alone, ``A2`` = orchestrator).
3. ``a_lambda`` — Cost-Adjusted Best Average Product (Props. 4–5):
   ``a(lambda) = Correct / (DevSec_frontdoor + c * DevSec_consultant)`` per arm plus the
   concavity/convexity curvature check against the linear chord between solo arms.
4. ``Delta_y_star`` — Net Coordination Yield (Prop. 7):
   ``TP_catch_rate * V_defect - FP_reject_rate * C_rework - C_review_dev_sec``.
5. ``gamma_hat`` — Sublinear Multi-Agent Scaling Exponent (Prop. 3, Section 8):
   OLS fit of ``log Q(m) = log A + gamma_hat * log m`` over explicit fanout arms when
   present, or over effective team size ``m_A1 -> m_A2`` on standard 3-arm UFH-13 runs,
   compared against the Ord (2026) empirical band ``[0.48, 0.68]``.

None of these diagnostics alter the frozen OP-66 UFH-13 decision rule (``X=0.75, Y=0.50``).
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

from .suite import SUITES, Item

COORD_METRICS_SCHEMA = "ufh13-coord-metrics/v1"
ORD_2026_GAMMA_BAND = (0.48, 0.68)
PRE_ARCHSWAP_Q_STORE_DATE = "2026-09-24"
ARCHSWAP_DATE = "2026-09-28"

_FANOUT_SUFFIX_RE = re.compile(r"(?:^|[_-])m(\d+)$")


def prop6_confound_note(
    *,
    q_store_retrained: bool = False,
    q_store_newest_date: str = PRE_ARCHSWAP_Q_STORE_DATE,
    archswap_date: str = ARCHSWAP_DATE,
) -> dict[str, Any]:
    """Structured Proposition 6 pre-ARCHSWAP confound annotation for manifests and scores."""
    if q_store_retrained:
        return {
            "id": "prop6_pre_archswap_q_store",
            "proposition": "Proposition 6",
            "paper": "Imas, Koh, Legg (2026), Organizing Intelligence, arXiv:2611.05417v1 (§6.3, pp. 45-46)",
            "applies_to_arm": "A2",
            "q_store_newest_date": q_store_newest_date,
            "archswap_date": archswap_date,
            "status": "cleared_post_archswap_retrain",
            "mechanism": "reorganization_term_captured_post_archswap",
            "non_gating": True,
            "note": (
                f"A2 escalation Q-values were retrained post-ARCHSWAP ({q_store_newest_date} >= "
                f"{archswap_date}); Organizing Intelligence Proposition 6 fixed-firm confound "
                "is cleared for this run."
            ),
        }
    return {
        "id": "prop6_pre_archswap_q_store",
        "proposition": "Proposition 6",
        "paper": "Imas, Koh, Legg (2026), Organizing Intelligence, arXiv:2611.05417v1 (§6.3, pp. 45-46)",
        "applies_to_arm": "A2",
        "q_store_newest_date": q_store_newest_date,
        "archswap_date": archswap_date,
        "status": "declared_confound",
        "mechanism": "fixed_firm_technology_evaluation_missing_reorganization_term",
        "non_gating": True,
        "note": (
            f"A2 escalation Q-values (store newest {q_store_newest_date}) were learned on the "
            f"pre-ARCHSWAP stack before architect_general swapped to Flash-Next on {archswap_date}. "
            "Per Organizing Intelligence Proposition 6 (dw_i/dtheta = technology + reorganization), "
            "evaluating an un-retrained router after a model swap is a fixed-firm technology "
            "evaluation missing the reorganization term, which can reverse the sign of A2's gain; "
            "a null or negative A2 result on stale Q-values cannot refute A2 post-retraining."
        ),
    }


PROP6_PRE_ARCHSWAP_CONFOUND: dict[str, Any] = prop6_confound_note()


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if math.isnan(val) or math.isinf(val):
        return None
    return val


def extract_frontdoor_device_seconds(row: Mapping[str, Any]) -> float | None:
    """Return frontdoor / non-consultant device-seconds for one record, or None if unmeasured."""
    explicit = _num(row.get("frontdoor_device_seconds"))
    if explicit is not None:
        return 0.0 if -1e-9 < explicit < 0.0 else explicit
    non_cons = _num(row.get("non_consultant_device_seconds"))
    if non_cons is not None:
        return 0.0 if -1e-9 < non_cons < 0.0 else non_cons
    req = _num(row.get("request_device_seconds"))
    cons = _num(row.get("consultant_device_seconds"))
    if req is not None and cons is not None:
        diff = req - cons
        return 0.0 if -1e-9 < diff < 0.0 else diff
    return None


def extract_effective_agents(row: Mapping[str, Any]) -> float:
    """Return participating agent/copy multiplicity ``m`` for one record."""
    for key in ("fanout_m", "n_agents", "agent_count"):
        val = _num(row.get(key))
        if val is not None and val > 0:
            return val
    to_roles = [str(r) for r in (row.get("escalation_to_roles") or []) if r]
    extra = len(set(to_roles))
    if row.get("escalation_fired"):
        extra = max(extra, 1)
    return float(1 + extra)


def _parse_fanout_m_from_arm(arm: str) -> float | None:
    match = _FANOUT_SUFFIX_RE.search(arm)
    if not match:
        return None
    val = int(match.group(1))
    return float(val) if val > 0 else None


def fit_gamma_hat(
    points: Sequence[tuple[float, float]],
    *,
    basis: str = "explicit_points_ols",
) -> dict[str, Any]:
    """Fit ``log Q(m) = log A + gamma_hat * log m`` via OLS over ``(m, Q(m))`` pairs.

    Requires at least two points with ``m > 0``, ``Q(m) > 0``, and non-zero variance in
    ``log m``. Returns ``gamma_hat = None`` with a reason string when underdetermined.
    """
    cleaned: list[tuple[float, float]] = []
    skipped: list[dict[str, Any]] = []
    for raw_m, raw_q in points:
        m = _num(raw_m)
        q = _num(raw_q)
        if m is None or q is None or m <= 0.0 or q <= 0.0:
            skipped.append({"m": raw_m, "q": raw_q})
            continue
        cleaned.append((m, q))

    base: dict[str, Any] = {
        "basis": basis,
        "points": [{"m": m, "Q": q} for m, q in cleaned],
        "skipped_points": skipped,
        "gamma_hat": None,
        "intercept_log_A": None,
        "A": None,
        "r_squared": None,
        "regime": None,
        "ord_2026_band": list(ORD_2026_GAMMA_BAND),
        "vs_ord_2026_band": None,
        "reason": None,
    }
    if len(cleaned) < 2:
        base["reason"] = "fewer_than_two_positive_points"
        return base

    xs = [math.log(m) for m, _ in cleaned]
    ys = [math.log(q) for _, q in cleaned]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    s_xx = sum((x - mean_x) ** 2 for x in xs)
    if s_xx <= 1e-15:
        base["reason"] = "insufficient_distinct_m"
        return base

    s_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    s_yy = sum((y - mean_y) ** 2 for y in ys)
    gamma = s_xy / s_xx
    intercept = mean_y - gamma * mean_x
    a_hat = math.exp(intercept)
    if s_yy <= 1e-15:
        r2 = 1.0 if abs(gamma) <= 1e-12 else 0.0
    else:
        r2 = min(1.0, max(0.0, (s_xy * s_xy) / (s_xx * s_yy)))

    if gamma < 0.0:
        regime = "destructive"
    elif abs(gamma - 1.0) <= 1e-9:
        regime = "linear"
    elif gamma < 1.0:
        regime = "sublinear"
    else:
        regime = "supercooperative"

    lo_band, hi_band = ORD_2026_GAMMA_BAND
    if gamma < lo_band:
        vs_ord = "below_ord_band"
    elif gamma <= hi_band:
        vs_ord = "within_ord_band"
    elif gamma < 1.0:
        vs_ord = "above_ord_band_subcritical"
    else:
        vs_ord = "supercritical"

    base.update(
        {
            "gamma_hat": gamma,
            "intercept_log_A": intercept,
            "A": a_hat,
            "r_squared": r2,
            "regime": regime,
            "vs_ord_2026_band": vs_ord,
        }
    )
    return base


def compute_delta_y_star(
    *,
    tp_catch: int,
    fp_reject: int,
    n_items: int,
    review_dev_sec_total: float | None,
    v_defect: float = 1.0,
    c_rework: float = 1.0,
    dev_sec_cost_weight: float | None = 0.0,
    dev_sec_cost_weight_source: str = "explicit",
    review_dev_sec_basis: str = "explicit",
    escalated_items: int | None = None,
) -> dict[str, Any]:
    """Compute Proposition 7 net coordination yield ``Delta_y_star``.

    ``Delta_y_star = TP_catch_rate * V_defect - FP_reject_rate * C_rework - C_review_dev_sec``
    where ``C_review_dev_sec = dev_sec_cost_weight * (review_dev_sec_total / n_items)``.
    """
    if n_items <= 0:
        return {
            "TP_catch": tp_catch,
            "FP_reject": fp_reject,
            "n_items": n_items,
            "Delta_y_star": None,
            "Delta_y_star_total": None,
            "positive_coordination_yield": None,
        }
    tp_rate = tp_catch / n_items
    fp_rate = fp_reject / n_items
    net_fixes = tp_catch - fp_reject
    net_yield_per_100 = 100.0 * net_fixes / n_items
    review_per_item = (
        review_dev_sec_total / n_items if review_dev_sec_total is not None else None
    )

    c_review: float | None = None
    c_review_total: float | None = None
    delta_y: float | None = None
    delta_y_total: float | None = None
    if review_per_item is not None and dev_sec_cost_weight is not None:
        c_review = dev_sec_cost_weight * review_per_item
        c_review_total = dev_sec_cost_weight * review_dev_sec_total
        delta_y = tp_rate * v_defect - fp_rate * c_rework - c_review
        delta_y_total = delta_y * n_items

    return {
        "n_items": n_items,
        "TP_catch": tp_catch,
        "TP_catch_rate": tp_rate,
        "FP_reject": fp_reject,
        "FP_reject_rate": fp_rate,
        "net_fixes": net_fixes,
        "net_yield_per_100": net_yield_per_100,
        "escalated_items": escalated_items,
        "V_defect": v_defect,
        "C_rework": c_rework,
        "review_dev_sec_total": review_dev_sec_total,
        "review_dev_sec_per_item": review_per_item,
        "review_dev_sec_basis": review_dev_sec_basis,
        "dev_sec_cost_weight": dev_sec_cost_weight,
        "dev_sec_cost_weight_source": dev_sec_cost_weight_source,
        "C_review_dev_sec": c_review,
        "C_review_dev_sec_total": c_review_total,
        "Delta_y_star": delta_y,
        "Delta_y_star_total": delta_y_total,
        "positive_coordination_yield": (delta_y > 0.0) if delta_y is not None else None,
    }


def _mosaic_and_eta_slice(
    c0: Sequence[int], c1: Sequence[int], c2: Sequence[int], idx: Sequence[int]
) -> dict[str, Any]:
    m = len(idx)
    if m == 0:
        return {
            "n_items": 0,
            "oracle_accuracy": None,
            "best_solo_accuracy": None,
            "best_solo_arm": None,
            "Delta_L_mosaic": None,
            "eta_coord": None,
            "coordination_gap": None,
            "A2_minus_best_solo": None,
            "mosaic_realization_over_best_solo": None,
        }
    q0 = sum(c0[i] for i in idx) / m
    q1 = sum(c1[i] for i in idx) / m
    q2 = sum(c2[i] for i in idx) / m
    oracle_hits = sum(1 for i in idx if c0[i] or c1[i])
    oracle_acc = oracle_hits / m
    best_solo_arm = "A0" if q0 >= q1 else "A1"
    best_solo_acc = q0 if q0 >= q1 else q1
    delta_l_mosaic = oracle_acc - best_solo_acc

    # Canonical arms.py baseline: A1 = frontdoor alone (uncoordinated baseline), A2 = orchestrator.
    denom = oracle_acc - q1
    eta_coord = (q2 - q1) / denom if denom > 0.0 else None
    coord_gap = oracle_acc - q2
    a2_minus_best_solo = q2 - best_solo_acc
    mosaic_realization = (
        a2_minus_best_solo / delta_l_mosaic if delta_l_mosaic > 0.0 else None
    )

    return {
        "n_items": m,
        "oracle_accuracy": oracle_acc,
        "best_solo_accuracy": best_solo_acc,
        "best_solo_arm": best_solo_arm,
        "Delta_L_mosaic": delta_l_mosaic,
        "eta_coord": eta_coord,
        "coordination_gap": coord_gap,
        "A2_minus_best_solo": a2_minus_best_solo,
        "mosaic_realization_over_best_solo": mosaic_realization,
    }


def _sum_if_all_measured(values: Sequence[float | None]) -> float | None:
    if not values or any(v is None for v in values):
        return None
    return float(sum(v for v in values if v is not None))


def compute_coordination_metrics(
    items: Sequence[Item],
    table: Mapping[str, Any],
    *,
    consultant_cost_weight: float = 1.0,
    v_defect: float = 1.0,
    c_rework: float = 1.0,
    dev_sec_cost_weight: float | None = None,
    fanout_arms: Sequence[str] = (),
    fanout_points: Sequence[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Compute all five Organizing Intelligence coordination metrics from a UFH-13 table."""
    if consultant_cost_weight <= 0.0:
        raise ValueError("consultant_cost_weight must be strictly positive")

    arms = table["arms"]
    n = len(items)
    all_idx = list(range(n))
    strata = {suite: [i for i, it in enumerate(items) if it.suite == suite] for suite in SUITES}
    strata = {k: v for k, v in strata.items() if v}

    c0: list[int] = arms["A0"]["correct"]
    c1: list[int] = arms["A1"]["correct"]
    c2: list[int] = arms["A2"]["correct"]

    # 1 & 2. Delta_L_mosaic and eta_coord (pooled + by_suite).
    pooled_me = _mosaic_and_eta_slice(c0, c1, c2, all_idx)
    by_suite_me = {s: _mosaic_and_eta_slice(c0, c1, c2, idx) for s, idx in strata.items()}

    a0_only = sum(1 for i in all_idx if c0[i] and not c1[i])
    a1_only = sum(1 for i in all_idx if c1[i] and not c0[i])
    both_ok = sum(1 for i in all_idx if c0[i] and c1[i])
    neither_ok = sum(1 for i in all_idx if not c0[i] and not c1[i])

    delta_l_block = {
        "Delta_L_mosaic": pooled_me["Delta_L_mosaic"],
        "oracle_accuracy": pooled_me["oracle_accuracy"],
        "best_solo_accuracy": pooled_me["best_solo_accuracy"],
        "best_solo_arm": pooled_me["best_solo_arm"],
        "a0_only_correct": a0_only,
        "a1_only_correct": a1_only,
        "both_correct": both_ok,
        "neither_correct": neither_ok,
        "by_suite": {
            s: {
                "Delta_L_mosaic": d["Delta_L_mosaic"],
                "oracle_accuracy": d["oracle_accuracy"],
                "best_solo_accuracy": d["best_solo_accuracy"],
                "best_solo_arm": d["best_solo_arm"],
            }
            for s, d in by_suite_me.items()
        },
    }

    eta_coord_block = {
        "eta_coord": pooled_me["eta_coord"],
        "baseline_arm": "A1",
        "consultant_arm": "A0",
        "orchestrator_arm": "A2",
        "coordination_gap": pooled_me["coordination_gap"],
        "A2_minus_best_solo": pooled_me["A2_minus_best_solo"],
        "mosaic_realization_over_best_solo": pooled_me["mosaic_realization_over_best_solo"],
        "by_suite": {
            s: {
                "eta_coord": d["eta_coord"],
                "coordination_gap": d["coordination_gap"],
                "A2_minus_best_solo": d["A2_minus_best_solo"],
                "mosaic_realization_over_best_solo": d["mosaic_realization_over_best_solo"],
            }
            for s, d in by_suite_me.items()
        },
    }

    # 3. a(lambda) = Correct / (DevSec_frontdoor + c * DevSec_consultant) + Prop. 4/5 curvature.
    a_by_arm: dict[str, dict[str, Any]] = {}
    for arm in ("A0", "A1", "A2"):
        cons_ds = _sum_if_all_measured(arms[arm]["cost"])
        fd_ds = _sum_if_all_measured(arms[arm].get("frontdoor_cost") or [])
        correct_count = sum(arms[arm]["correct"])
        fired_flags = arms[arm].get("escalation_fired") or []
        esc_share = (sum(1 for f in fired_flags if f) / n) if n else None

        total_ds: float | None = None
        weighted_ds: float | None = None
        lam: float | None = None
        a_val: float | None = None
        if cons_ds is not None and fd_ds is not None:
            total_ds = fd_ds + cons_ds
            weighted_ds = fd_ds + consultant_cost_weight * cons_ds
            lam = (cons_ds / total_ds) if total_ds > 0.0 else None
            a_val = (correct_count / weighted_ds) if weighted_ds > 0.0 else None

        a_by_arm[arm] = {
            "lambda": lam,
            "escalation_share": esc_share,
            "correct_count": correct_count,
            "frontdoor_device_seconds": fd_ds,
            "consultant_device_seconds": cons_ds,
            "total_device_seconds": total_ds,
            "weighted_device_seconds": weighted_ds,
            "a": a_val,
        }

    lam0, lam1, lam2 = (a_by_arm[a]["lambda"] for a in ("A0", "A1", "A2"))
    a0_val, a1_val, a2_val = (a_by_arm[a]["a"] for a in ("A0", "A1", "A2"))
    chord_at_a2: float | None = None
    concavity_excess: float | None = None
    curvature: str | None = None
    mixed_beats_chord: bool | None = None
    mixed_dominates_solo: bool | None = None

    if (
        lam0 is not None
        and lam1 is not None
        and lam2 is not None
        and a0_val is not None
        and a1_val is not None
        and a2_val is not None
    ):
        mixed_dominates_solo = a2_val > max(a0_val, a1_val)
        if lam1 < lam2 < lam0:
            t = (lam2 - lam1) / (lam0 - lam1)
            chord_at_a2 = (1.0 - t) * a1_val + t * a0_val
            concavity_excess = a2_val - chord_at_a2
            if concavity_excess > 1e-12:
                curvature = "concave"
                mixed_beats_chord = True
            elif concavity_excess < -1e-12:
                curvature = "convex"
                mixed_beats_chord = False
            else:
                curvature = "linear"
                mixed_beats_chord = False

    a_lambda_block = {
        "consultant_cost_weight": consultant_cost_weight,
        "unit": "correct_per_weighted_device_second",
        "by_arm": a_by_arm,
        "chord_at_A2": chord_at_a2,
        "concavity_excess": concavity_excess,
        "curvature": curvature,
        "mixed_beats_chord": mixed_beats_chord,
        "mixed_dominates_solo": mixed_dominates_solo,
    }

    # 4. Proposition 7 Delta_y_star (pooled + by_suite).
    q0 = sum(c0) / n if n else 0.0
    q1 = sum(c1) / n if n else 0.0
    a0_cons_total = a_by_arm["A0"]["consultant_device_seconds"]
    a1_total_ds = a_by_arm["A1"]["total_device_seconds"]
    a2_total_ds = a_by_arm["A2"]["total_device_seconds"]
    a2_cons_total = a_by_arm["A2"]["consultant_device_seconds"]

    if a1_total_ds is not None and a2_total_ds is not None:
        review_ds_total: float | None = a2_total_ds - a1_total_ds
        review_ds_basis = "incremental_total_device_seconds"
    elif a2_cons_total is not None:
        review_ds_total = a2_cons_total
        review_ds_basis = "a2_consultant_device_seconds"
    else:
        review_ds_total = None
        review_ds_basis = "unmeasured"

    if dev_sec_cost_weight is not None:
        resolved_w: float | None = float(dev_sec_cost_weight)
        w_source = "explicit"
    elif a0_cons_total is not None and a0_cons_total > 0.0 and n > 0:
        mean_a0_ds = a0_cons_total / n
        if (q0 - q1) > 0.0:
            resolved_w = ((q0 - q1) * v_defect) / mean_a0_ds
            w_source = "marginal_consultant_shadow_price"
        elif q0 > 0.0:
            resolved_w = (q0 * v_defect) / mean_a0_ds
            w_source = "consultant_average_product"
        else:
            resolved_w = 0.0
            w_source = "zero_baseline_accuracy"
    else:
        resolved_w = None
        w_source = "unmeasured_a0_cost"

    tp_catch = sum(1 for i in all_idx if c1[i] == 0 and c2[i] == 1)
    fp_reject = sum(1 for i in all_idx if c1[i] == 1 and c2[i] == 0)
    a2_fired = arms["A2"].get("escalation_fired") or []
    esc_count = sum(1 for f in a2_fired if f)

    delta_y_star_block = compute_delta_y_star(
        tp_catch=tp_catch,
        fp_reject=fp_reject,
        n_items=n,
        review_dev_sec_total=review_ds_total,
        v_defect=v_defect,
        c_rework=c_rework,
        dev_sec_cost_weight=resolved_w,
        dev_sec_cost_weight_source=w_source,
        review_dev_sec_basis=review_ds_basis,
        escalated_items=esc_count,
    )

    # Per-suite Delta_y_star breakdown.
    a1_fd_list = arms["A1"].get("frontdoor_cost") or []
    a1_c_list = arms["A1"]["cost"]
    a2_fd_list = arms["A2"].get("frontdoor_cost") or []
    a2_c_list = arms["A2"]["cost"]
    delta_y_by_suite: dict[str, dict[str, Any]] = {}
    for s, idx in strata.items():
        s_tp = sum(1 for i in idx if c1[i] == 0 and c2[i] == 1)
        s_fp = sum(1 for i in idx if c1[i] == 1 and c2[i] == 0)
        s_esc = sum(1 for i in idx if i < len(a2_fired) and a2_fired[i])
        if review_ds_basis == "incremental_total_device_seconds":
            s_rev_ds: float | None = sum(
                (a2_fd_list[i] + a2_c_list[i]) - (a1_fd_list[i] + a1_c_list[i]) for i in idx
            )
        elif review_ds_basis == "a2_consultant_device_seconds":
            s_rev_ds = sum(a2_c_list[i] for i in idx)
        else:
            s_rev_ds = None
        delta_y_by_suite[s] = compute_delta_y_star(
            tp_catch=s_tp,
            fp_reject=s_fp,
            n_items=len(idx),
            review_dev_sec_total=s_rev_ds,
            v_defect=v_defect,
            c_rework=c_rework,
            dev_sec_cost_weight=resolved_w,
            dev_sec_cost_weight_source=w_source,
            review_dev_sec_basis=review_ds_basis,
            escalated_items=s_esc,
        )
    delta_y_star_block["by_suite"] = delta_y_by_suite

    # 5. Proposition 3 / Section 8 gamma_hat scaling exponent.
    fanout_table = table.get("fanout_arms") or {}
    if fanout_points is not None:
        gamma_hat_block = fit_gamma_hat(fanout_points, basis="explicit_points_ols")
    elif fanout_arms and fanout_table:
        pts: list[tuple[float, float]] = []
        for farm in fanout_arms:
            if farm not in fanout_table:
                continue
            fdata = fanout_table[farm]
            eff = fdata.get("effective_agents") or []
            parsed_m = _parse_fanout_m_from_arm(farm)
            if eff and any(x != 1.0 for x in eff):
                m_val = sum(eff) / len(eff)
            elif parsed_m is not None:
                m_val = parsed_m
            elif eff:
                m_val = sum(eff) / len(eff)
            else:
                continue
            q_val = sum(fdata["correct"]) / n if n else 0.0
            pts.append((m_val, q_val))
        pts.sort(key=lambda pair: pair[0])
        gamma_hat_block = fit_gamma_hat(pts, basis="explicit_fanout_arms_ols")
    else:
        eff1 = arms["A1"].get("effective_agents") or [1.0] * n
        eff2 = arms["A2"].get("effective_agents") or [1.0] * n
        m1 = sum(eff1) / len(eff1) if eff1 else 1.0
        m2 = sum(eff2) / len(eff2) if eff2 else 1.0
        q2 = sum(c2) / n if n else 0.0
        gamma_hat_block = fit_gamma_hat(
            [(m1, q1), (m2, q2)],
            basis="a1_to_a2_effective_team_size",
        )

    return {
        "schema": COORD_METRICS_SCHEMA,
        "gating": False,
        "note": (
            "Non-gating Organizing Intelligence (arXiv:2611.05417v1) coordination diagnostics; "
            "frozen OP-66 UFH-13 decision rule is unchanged."
        ),
        "Delta_L_mosaic": delta_l_block,
        "eta_coord": eta_coord_block,
        "a_lambda": a_lambda_block,
        "Delta_y_star": delta_y_star_block,
        "gamma_hat": gamma_hat_block,
    }
