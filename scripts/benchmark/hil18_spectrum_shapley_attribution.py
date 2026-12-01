#!/usr/bin/env python3
"""HIL-18 / HIL-18b: Offline Spectrum Across-Run Attribution & Role-Ablation Shapley Credit.

Complements ``epyc-orchestrator/src/trace/spectrum.py`` and
``epyc-orchestrator/src/trace/spectrum_replay.py`` (which handle single-task
Kulczynski2 ranking and live/SQLite replay) by providing two offline analysis
engines without duplicating live replay plumbing:

1. **Across-run Spectrum Fault Localization (``compute_spectrum_ranking``)**:
   Computes Ochiai, Tarantula, and DStar (D^2) suspiciousness scores (plus
   Kulczynski2 reference) across ``N`` labelled trace runs grouped by
   ``(role, step_type)`` (and marginal ``step_type`` / ``role`` tables), with
   deterministic tie-breaking and nonparametric bootstrap 95% confidence intervals.

2. **Exact & Monte-Carlo Role-Ablation Shapley Credit (``compute_role_shapley_credit``)**:
   Computes exact Shapley values ``phi_i`` over all ``2^|R|`` coalitions for
   ``|R| <= 8`` roles and seeded permutation Monte-Carlo estimates for ``|R| > 8``,
   measuring both marginal pass-rate contribution ``v(S U {i}) - v(S)`` and
   marginal token-cost contribution ``c(S U {i}) - c(S)`` alongside cost-adjusted
   efficiency ``phi_pass_i / max(1, phi_tok_i)``. Verifies the Shapley efficiency,
   symmetry, and null-player axioms mathematically and fails closed with
   ``INCOMPLETE_COALITION_TABLE`` whenever required coalition measurements are absent.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
import itertools
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np

SCHEMA_VERSION = "epyc.hil18_spectrum_shapley_attribution.v1"
DEFAULT_SEED = 20261201
DEFAULT_BOOTSTRAP_SAMPLES = 500
DEFAULT_MC_SAMPLES = 2000
EXACT_SHAPLEY_MAX_ROLES = 8
AXIOM_TOL = 1e-9

CANONICAL_STEP_TYPES: tuple[str, ...] = (
    "tool_call",
    "reasoning",
    "delegation",
    "synthesis",
    "verification",
    "compaction",
)
CANONICAL_ROLES: tuple[str, ...] = (
    "frontdoor",
    "coder_escalation",
    "architect_critic",
    "worker_general",
)
SPECTRUM_METRICS: tuple[str, ...] = ("ochiai", "tarantula", "dstar")

STATUS_OK = "OK"
STATUS_INCOMPLETE_COALITION_TABLE = "INCOMPLETE_COALITION_TABLE"
STATUS_NO_LABELLED_TRACES = "NO_LABELLED_TRACES"

_KIND_TO_STEP_TYPE: dict[str, str] = {
    "tool_call": "tool_call",
    "tool": "tool_call",
    "final": "synthesis",
    "answer": "synthesis",
    "message": "reasoning",
    "thought": "reasoning",
    "delegate": "delegation",
    "verify": "verification",
    "compact": "compaction",
}


class IncompleteCoalitionTableError(ValueError):
    """Raised on fail-closed refusal when required coalition measurements are absent."""


# ---------------------------------------------------------------------------
# SBFL suspiciousness formulas
# ---------------------------------------------------------------------------


def ochiai_score(ef: int, nf: int, ep: int) -> float:
    """Compute Ochiai suspiciousness: ef / sqrt((ef + nf) * (ef + ep))."""
    if ef <= 0 or (ef + nf) <= 0 or (ef + ep) <= 0:
        return 0.0
    return float(ef) / math.sqrt((ef + nf) * (ef + ep))


def tarantula_score(ef: int, nf: int, ep: int, np_: int) -> float:
    """Compute Tarantula suspiciousness: fail_ratio / (fail_ratio + pass_ratio)."""
    if ef <= 0 or (ef + nf) <= 0:
        return 0.0
    fail_ratio = ef / (ef + nf)
    pass_ratio = (ep / (ep + np_)) if (ep + np_) > 0 else 0.0
    denom = fail_ratio + pass_ratio
    return float(fail_ratio / denom) if denom > 0.0 else 0.0


def dstar_score(ef: int, nf: int, ep: int, *, star: int = 2) -> float:
    """Compute DStar (D^star, default star=2): ef^star / (ep + nf).

    When ``ef > 0`` and ``ep + nf == 0`` (element appears in every failed run and
    no passed run), substitutes denominator ``0.5`` so the score stays finite,
    strictly exceeds ``ef^star / 1``, and serializes cleanly in strict JSON.
    """
    if ef <= 0:
        return 0.0
    denom = ep + nf
    if denom == 0:
        return float((ef**star) / 0.5)
    return float((ef**star) / denom)


def kulczynski2_score(ef: int, nf: int, ep: int) -> float:
    """Compute Kulczynski2 score matching ``src/trace/spectrum.py``."""
    if ef <= 0 or (ef + nf) <= 0 or (ef + ep) <= 0:
        return 0.0
    return 0.5 * ((ef / (ef + nf)) + (ef / (ef + ep)))


# ---------------------------------------------------------------------------
# Trace normalization & across-run Spectrum Fault Localization
# ---------------------------------------------------------------------------


def _extract_outcome(trace: Mapping[str, Any]) -> str | None:
    raw = trace.get("outcome")
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in ("pass", "passed", "ok", "success", "true"):
            return "pass"
        if norm in ("fail", "failed", "failure", "error", "false"):
            return "fail"
        if norm in ("unknown", "none", ""):
            return None
    if "passed" in trace and isinstance(trace["passed"], bool):
        return "pass" if trace["passed"] else "fail"
    if "pass" in trace and isinstance(trace["pass"], bool):
        return "pass" if trace["pass"] else "fail"
    return None


def _normalize_step_type(step: Mapping[str, Any]) -> str:
    raw = step.get("step_type") or step.get("type")
    if isinstance(raw, str) and raw.strip():
        norm = raw.strip().lower()
        return _KIND_TO_STEP_TYPE.get(norm, norm)
    kind = step.get("kind")
    if isinstance(kind, str) and kind.strip():
        norm = kind.strip().lower()
        return _KIND_TO_STEP_TYPE.get(norm, norm)
    return "unknown"


def _normalize_role(step: Mapping[str, Any], trace_role: str | None) -> str:
    raw = step.get("role") or trace_role
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return "unknown"


def _vectorized_sbfl_scores(
    ef: np.ndarray,
    nf: np.ndarray,
    ep: np.ndarray,
    np_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Ochiai, Tarantula, and D^2 over bootstrap/point count arrays."""
    ef_f = ef.astype(np.float64)
    nf_f = nf.astype(np.float64)
    ep_f = ep.astype(np.float64)
    np_f = np_arr.astype(np.float64)

    total_fail = ef_f + nf_f
    total_pass = ep_f + np_f

    # Ochiai
    och_denom = np.sqrt(total_fail * (ef_f + ep_f))
    och = np.where((ef_f > 0.0) & (och_denom > 0.0), ef_f / np.where(och_denom > 0.0, och_denom, 1.0), 0.0)

    # Tarantula
    fail_ratio = np.where(total_fail > 0.0, ef_f / np.where(total_fail > 0.0, total_fail, 1.0), 0.0)
    pass_ratio = np.where(total_pass > 0.0, ep_f / np.where(total_pass > 0.0, total_pass, 1.0), 0.0)
    tar_denom = fail_ratio + pass_ratio
    tar = np.where((ef_f > 0.0) & (tar_denom > 0.0), fail_ratio / np.where(tar_denom > 0.0, tar_denom, 1.0), 0.0)

    # DStar (D^2)
    ds_denom = ep_f + nf_f
    safe_ds_denom = np.where(ds_denom > 0.0, ds_denom, 0.5)
    dstar = np.where(ef_f > 0.0, (ef_f * ef_f) / safe_ds_denom, 0.0)

    return och, tar, dstar


def _rank_group(
    run_elements: list[set[tuple[str, ...]]],
    run_is_fail: np.ndarray,
    *,
    key_fields: tuple[str, ...],
    metric: str,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    keys = sorted({k for elem_set in run_elements for k in elem_set})
    if not keys:
        return []

    n_runs = len(run_elements)
    n_keys = len(keys)
    total_fail = int(run_is_fail.sum())
    total_pass = n_runs - total_fail

    presence = np.zeros((n_runs, n_keys), dtype=np.int64)
    key_index = {k: idx for idx, k in enumerate(keys)}
    for r_idx, elem_set in enumerate(run_elements):
        for k in elem_set:
            presence[r_idx, key_index[k]] = 1

    fail_vec = run_is_fail.astype(np.int64)
    pass_vec = 1 - fail_vec

    ef_arr = fail_vec @ presence
    ep_arr = pass_vec @ presence
    nf_arr = total_fail - ef_arr
    np_arr = total_pass - ep_arr

    # Bootstrap distribution across runs
    if n_bootstrap > 0 and n_runs > 0:
        boot_och = np.empty((n_bootstrap, n_keys), dtype=np.float64)
        boot_tar = np.empty((n_bootstrap, n_keys), dtype=np.float64)
        boot_dst = np.empty((n_bootstrap, n_keys), dtype=np.float64)
        chunk_size = 250
        for start in range(0, n_bootstrap, chunk_size):
            end = min(n_bootstrap, start + chunk_size)
            bsz = end - start
            idx = rng.integers(0, n_runs, size=(bsz, n_runs))
            b_fail = fail_vec[idx]  # (bsz, n_runs)
            b_pass = 1 - b_fail
            b_pres = presence[idx]  # (bsz, n_runs, n_keys)
            b_ef = np.einsum("bi,bik->bk", b_fail, b_pres)
            b_ep = np.einsum("bi,bik->bk", b_pass, b_pres)
            b_total_fail = b_fail.sum(axis=1, keepdims=True)
            b_total_pass = b_pass.sum(axis=1, keepdims=True)
            b_nf = b_total_fail - b_ef
            b_np = b_total_pass - b_ep
            och_c, tar_c, dst_c = _vectorized_sbfl_scores(b_ef, b_nf, b_ep, b_np)
            boot_och[start:end] = och_c
            boot_tar[start:end] = tar_c
            boot_dst[start:end] = dst_c
        och_ci = np.percentile(boot_och, [2.5, 97.5], axis=0)
        tar_ci = np.percentile(boot_tar, [2.5, 97.5], axis=0)
        dst_ci = np.percentile(boot_dst, [2.5, 97.5], axis=0)
    else:
        och_ci = tar_ci = dst_ci = None

    rows: list[dict[str, Any]] = []
    for j, k in enumerate(keys):
        ef = int(ef_arr[j])
        nf = int(nf_arr[j])
        ep = int(ep_arr[j])
        np_val = int(np_arr[j])
        och = ochiai_score(ef, nf, ep)
        tar = tarantula_score(ef, nf, ep, np_val)
        dst = dstar_score(ef, nf, ep)
        k2 = kulczynski2_score(ef, nf, ep)

        row: dict[str, Any] = {}
        for field_name, field_val in zip(key_fields, k):
            row[field_name] = field_val
        row.update(
            {
                "ef": ef,
                "nf": nf,
                "ep": ep,
                "np": np_val,
                "ochiai": och,
                "ochiai_ci95": [float(och_ci[0, j]), float(och_ci[1, j])] if och_ci is not None else [och, och],
                "tarantula": tar,
                "tarantula_ci95": [float(tar_ci[0, j]), float(tar_ci[1, j])] if tar_ci is not None else [tar, tar],
                "dstar": dst,
                "dstar_zero_denom": bool(ef > 0 and (ep + nf) == 0),
                "dstar_ci95": [float(dst_ci[0, j]), float(dst_ci[1, j])] if dst_ci is not None else [dst, dst],
                "kulczynski2": k2,
            }
        )
        rows.append(row)

    rows.sort(
        key=lambda r: (
            -r[metric],
            -r["dstar"],
            -r["tarantula"],
            -r["ochiai"],
            -r["ef"],
            r["ep"],
            tuple(r[f] for f in key_fields),
        )
    )
    for rank_idx, row in enumerate(rows, start=1):
        row["rank"] = rank_idx
    return rows


def compute_spectrum_ranking(
    traces: Sequence[Mapping[str, Any]],
    *,
    metric: str = "ochiai",
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute across-run SBFL rankings (Ochiai, Tarantula, DStar) with bootstrap 95% CIs.

    Groups step observations across ``N`` labelled runs by ``(role, step_type)``
    as well as marginal ``step_type`` and ``role`` views. Traces whose outcome
    cannot be determined (neither pass nor fail) are excluded from counts and
    reported under ``n_excluded_unknown``.
    """
    if metric not in SPECTRUM_METRICS:
        raise ValueError(f"Unsupported spectrum metric {metric!r}; expected one of {SPECTRUM_METRICS}")
    if n_bootstrap < 0:
        raise ValueError("n_bootstrap must be >= 0")

    labelled_pairs: list[set[tuple[str, ...]]] = []
    labelled_step_types: list[set[tuple[str, ...]]] = []
    labelled_roles: list[set[tuple[str, ...]]] = []
    outcomes_fail: list[int] = []
    tasks_seen: set[str] = set()
    observed_step_types: set[str] = set()
    observed_roles: set[str] = set()
    n_excluded_unknown = 0

    for trace in traces:
        outcome = _extract_outcome(trace)
        if outcome is None:
            n_excluded_unknown += 1
            continue
        task_key = str(trace.get("task_key") or "unknown")
        tasks_seen.add(task_key)
        trace_role = trace.get("role")
        trace_role_str = str(trace_role).strip() if isinstance(trace_role, str) and trace_role.strip() else None

        pair_set: set[tuple[str, ...]] = set()
        st_set: set[tuple[str, ...]] = set()
        role_set: set[tuple[str, ...]] = set()
        for step in trace.get("steps") or ():
            if not isinstance(step, Mapping):
                continue
            role = _normalize_role(step, trace_role_str)
            step_type = _normalize_step_type(step)
            pair_set.add((role, step_type))
            st_set.add((step_type,))
            role_set.add((role,))
            observed_roles.add(role)
            observed_step_types.add(step_type)

        labelled_pairs.append(pair_set)
        labelled_step_types.append(st_set)
        labelled_roles.append(role_set)
        outcomes_fail.append(1 if outcome == "fail" else 0)

    n_labelled = len(labelled_pairs)
    n_fail = int(sum(outcomes_fail))
    n_pass = n_labelled - n_fail

    if n_labelled == 0:
        return {
            "status": STATUS_NO_LABELLED_TRACES,
            "metric": metric,
            "n_input_traces": len(traces),
            "n_runs": 0,
            "n_fail": 0,
            "n_pass": 0,
            "n_excluded_unknown": n_excluded_unknown,
            "n_tasks": 0,
            "n_bootstrap": n_bootstrap,
            "seed": seed,
            "rankings": [],
            "by_step_type": [],
            "by_role": [],
        }

    run_is_fail = np.asarray(outcomes_fail, dtype=np.int64)
    rng = np.random.default_rng(seed)

    rankings = _rank_group(
        labelled_pairs,
        run_is_fail,
        key_fields=("role", "step_type"),
        metric=metric,
        n_bootstrap=n_bootstrap,
        rng=rng,
    )
    by_step_type = _rank_group(
        labelled_step_types,
        run_is_fail,
        key_fields=("step_type",),
        metric=metric,
        n_bootstrap=n_bootstrap,
        rng=rng,
    )
    by_role = _rank_group(
        labelled_roles,
        run_is_fail,
        key_fields=("role",),
        metric=metric,
        n_bootstrap=n_bootstrap,
        rng=rng,
    )

    return {
        "status": STATUS_OK,
        "metric": metric,
        "n_input_traces": len(traces),
        "n_runs": n_labelled,
        "n_fail": n_fail,
        "n_pass": n_pass,
        "pass_rate": n_pass / n_labelled,
        "n_excluded_unknown": n_excluded_unknown,
        "n_tasks": len(tasks_seen),
        "observed_roles": sorted(observed_roles),
        "observed_step_types": sorted(observed_step_types),
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "rankings": rankings,
        "by_step_type": by_step_type,
        "by_role": by_role,
    }


# ---------------------------------------------------------------------------
# Role-Ablation Shapley Credit & Axiom Verification
# ---------------------------------------------------------------------------


def _parse_coalition_key(raw_key: Any, valid_roles: set[str]) -> frozenset[str]:
    if isinstance(raw_key, (frozenset, set, list, tuple)):
        members = [str(x).strip() for x in raw_key if str(x).strip()]
    elif isinstance(raw_key, str):
        s = raw_key.strip()
        if s in ("", "∅", "empty", "none", "NONE", "[]"):
            members = []
        else:
            sep = "|" if "|" in s and "," not in s else ","
            members = [part.strip() for part in s.split(sep) if part.strip()]
    else:
        raise ValueError(f"Unsupported coalition key type: {type(raw_key).__name__}")

    unknown = sorted(set(members) - valid_roles)
    if unknown:
        raise ValueError(f"Coalition references unknown roles not in R: {unknown}")
    return frozenset(members)


def _extract_coalition_values(entry: Any) -> tuple[float, float]:
    if isinstance(entry, (tuple, list)) and len(entry) == 2:
        raw_pass, raw_tok = entry[0], entry[1]
    elif isinstance(entry, Mapping):
        if "pass_rate" not in entry:
            raise ValueError("Coalition entry missing required 'pass_rate'")
        raw_pass = entry["pass_rate"]
        if "tokens" in entry:
            raw_tok = entry["tokens"]
        elif "token_cost" in entry:
            raw_tok = entry["token_cost"]
        elif "avg_tokens" in entry:
            raw_tok = entry["avg_tokens"]
        elif "mean_tokens" in entry:
            raw_tok = entry["mean_tokens"]
        else:
            raise ValueError("Coalition entry missing required token cost ('tokens' / 'token_cost')")
    else:
        raise ValueError(f"Unsupported coalition entry type: {type(entry).__name__}")

    if isinstance(raw_pass, bool) or not isinstance(raw_pass, (int, float)) or not math.isfinite(float(raw_pass)):
        raise ValueError(f"Invalid non-finite/bool pass_rate: {raw_pass!r}")
    if isinstance(raw_tok, bool) or not isinstance(raw_tok, (int, float)) or not math.isfinite(float(raw_tok)):
        raise ValueError(f"Invalid non-finite/bool token cost: {raw_tok!r}")
    pass_val = float(raw_pass)
    tok_val = float(raw_tok)
    if tok_val < 0.0:
        raise ValueError(f"Coalition token cost must be >= 0, got {tok_val}")
    return pass_val, tok_val


def _normalize_coalition_table(
    roles: Sequence[str],
    coalitions: Mapping[Any, Any] | Sequence[Mapping[str, Any]] | None,
) -> dict[frozenset[str], tuple[float, float]]:
    valid_roles = set(roles)
    table: dict[frozenset[str], tuple[float, float]] = {}
    if coalitions is None:
        return table

    if isinstance(coalitions, Mapping):
        items: Iterable[tuple[Any, Any]] = coalitions.items()
    elif isinstance(coalitions, Sequence) and not isinstance(coalitions, (str, bytes)):
        parsed_items: list[tuple[Any, Any]] = []
        for idx, entry in enumerate(coalitions):
            if not isinstance(entry, Mapping):
                raise ValueError(f"Coalition list element {idx} must be a mapping")
            raw_members = entry.get("roles", entry.get("subset", entry.get("members")))
            if raw_members is None:
                raise ValueError(f"Coalition list element {idx} missing 'roles'/'subset'")
            parsed_items.append((raw_members, entry))
        items = parsed_items
    else:
        raise ValueError("coalitions must be a mapping or sequence of coalition entries")

    for raw_key, raw_val in items:
        if raw_val is None:
            continue
        if isinstance(raw_val, Mapping) and raw_val.get("pass_rate") is None:
            # Explicit null measurement -> treat as absent so exact mode fails closed
            continue
        subset = _parse_coalition_key(raw_key, valid_roles)
        vals = _extract_coalition_values(raw_val)
        if subset in table and table[subset] != vals:
            raise ValueError(f"Conflicting duplicate coalition measurements for {sorted(subset)}")
        table[subset] = vals
    return table


def verify_shapley_axioms(
    roles: Sequence[str],
    phi_pass: Mapping[str, float],
    phi_tokens: Mapping[str, float],
    table: Mapping[frozenset[str], tuple[float, float]],
    *,
    exact_table_complete: bool,
    tol: float = AXIOM_TOL,
) -> dict[str, Any]:
    """Verify Shapley efficiency, symmetry, and null-player axioms mathematically."""
    empty_key = frozenset()
    full_key = frozenset(roles)
    v_empty, c_empty = table[empty_key]
    v_full, c_full = table[full_key]

    sum_pass = float(sum(phi_pass[r] for r in roles))
    sum_tok = float(sum(phi_tokens[r] for r in roles))
    expected_pass_delta = v_full - v_empty
    expected_tok_delta = c_full - c_empty

    eff_pass_err = abs(sum_pass - expected_pass_delta)
    eff_tok_err = abs(sum_tok - expected_tok_delta)
    tok_tol = max(tol, 1e-12 * max(1.0, abs(expected_tok_delta)))

    result: dict[str, Any] = {
        "tolerance": tol,
        "v_empty": v_empty,
        "v_full": v_full,
        "expected_pass_delta": expected_pass_delta,
        "sum_phi_pass": sum_pass,
        "efficiency_pass_error": eff_pass_err,
        "efficiency_pass_ok": bool(eff_pass_err <= tol),
        "c_empty": c_empty,
        "c_full": c_full,
        "expected_tokens_delta": expected_tok_delta,
        "sum_phi_tokens": sum_tok,
        "efficiency_tokens_error": eff_tok_err,
        "efficiency_tokens_ok": bool(eff_tok_err <= tok_tol),
        "exhaustive_symmetry_null_checked": bool(exact_table_complete),
    }

    if not exact_table_complete:
        result.update(
            {
                "symmetric_pairs_pass": [],
                "symmetry_pass_ok": None,
                "null_players_pass": [],
                "null_player_pass_ok": None,
                "symmetric_pairs_tokens": [],
                "symmetry_tokens_ok": None,
                "null_players_tokens": [],
                "null_player_tokens_ok": None,
            }
        )
        return result

    ordered = list(roles)
    n = len(ordered)
    role_idx = {r: i for i, r in enumerate(ordered)}
    v_arr = [0.0] * (1 << n)
    c_arr = [0.0] * (1 << n)
    for mask in range(1 << n):
        subset = frozenset(ordered[i] for i in range(n) if (mask & (1 << i)))
        v_arr[mask], c_arr[mask] = table[subset]

    # Symmetry axiom check
    sym_pairs_pass: list[list[str]] = []
    sym_pairs_tok: list[list[str]] = []
    max_sym_diff_pass = 0.0
    max_sym_diff_tok = 0.0
    sym_pass_ok = True
    sym_tok_ok = True

    for i in range(n):
        for j in range(i + 1, n):
            ri, rj = ordered[i], ordered[j]
            bi, bj = 1 << i, 1 << j
            is_sym_v = True
            is_sym_c = True
            for mask in range(1 << n):
                if (mask & bi) or (mask & bj):
                    continue
                if abs(v_arr[mask | bi] - v_arr[mask | bj]) > tol:
                    is_sym_v = False
                if abs(c_arr[mask | bi] - c_arr[mask | bj]) > tok_tol:
                    is_sym_c = False
                if not is_sym_v and not is_sym_c:
                    break
            if is_sym_v:
                sym_pairs_pass.append([ri, rj])
                diff = abs(phi_pass[ri] - phi_pass[rj])
                max_sym_diff_pass = max(max_sym_diff_pass, diff)
                if diff > tol:
                    sym_pass_ok = False
            if is_sym_c:
                sym_pairs_tok.append([ri, rj])
                diff_c = abs(phi_tokens[ri] - phi_tokens[rj])
                max_sym_diff_tok = max(max_sym_diff_tok, diff_c)
                if diff_c > tok_tol:
                    sym_tok_ok = False

    # Null-player axiom check
    null_pass: list[str] = []
    null_tok: list[str] = []
    max_null_pass = 0.0
    max_null_tok = 0.0
    null_pass_ok = True
    null_tok_ok = True

    for r in ordered:
        bi = 1 << role_idx[r]
        is_null_v = True
        is_null_c = True
        for mask in range(1 << n):
            if mask & bi:
                continue
            if abs(v_arr[mask | bi] - v_arr[mask]) > tol:
                is_null_v = False
            if abs(c_arr[mask | bi] - c_arr[mask]) > tok_tol:
                is_null_c = False
            if not is_null_v and not is_null_c:
                break
        if is_null_v:
            null_pass.append(r)
            abs_phi = abs(phi_pass[r])
            max_null_pass = max(max_null_pass, abs_phi)
            if abs_phi > tol:
                null_pass_ok = False
        if is_null_c:
            null_tok.append(r)
            abs_phi_c = abs(phi_tokens[r])
            max_null_tok = max(max_null_tok, abs_phi_c)
            if abs_phi_c > tok_tol:
                null_tok_ok = False

    result.update(
        {
            "symmetric_pairs_pass": sym_pairs_pass,
            "max_symmetry_diff_pass": max_sym_diff_pass,
            "symmetry_pass_ok": sym_pass_ok,
            "null_players_pass": null_pass,
            "max_null_player_abs_pass": max_null_pass,
            "null_player_pass_ok": null_pass_ok,
            "symmetric_pairs_tokens": sym_pairs_tok,
            "max_symmetry_diff_tokens": max_sym_diff_tok,
            "symmetry_tokens_ok": sym_tok_ok,
            "null_players_tokens": null_tok,
            "max_null_player_abs_tokens": max_null_tok,
            "null_player_tokens_ok": null_tok_ok,
        }
    )
    return result


def compute_role_shapley_credit(
    roles: Sequence[str],
    coalitions: Mapping[Any, Any] | Sequence[Mapping[str, Any]] | None = None,
    *,
    coalition_fn: Callable[[frozenset[str]], Any] | None = None,
    mode: str = "auto",
    mc_samples: int = DEFAULT_MC_SAMPLES,
    seed: int = DEFAULT_SEED,
    tol: float = AXIOM_TOL,
    raise_on_incomplete: bool = False,
) -> dict[str, Any]:
    """Compute exact (|R| <= 8) or permutation Monte-Carlo (|R| > 8) Role-Ablation Shapley credit.

    Measures marginal pass-rate contribution ``v(S U {i}) - v(S)`` and marginal
    token-cost contribution ``c(S U {i}) - c(S)``, plus cost-adjusted efficiency
    ``phi_pass_i / max(1, phi_tok_i)``. Fails closed with
    ``INCOMPLETE_COALITION_TABLE`` if any required coalition measurement is missing.
    """
    ordered_roles = [str(r).strip() for r in roles]
    if not ordered_roles or any(not r for r in ordered_roles):
        raise ValueError("roles must be a non-empty sequence of non-empty role names")
    if len(set(ordered_roles)) != len(ordered_roles):
        raise ValueError("roles must not contain duplicates")
    if mode not in ("auto", "exact", "monte_carlo"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'auto', 'exact', or 'monte_carlo'")
    if mc_samples < 1:
        raise ValueError("mc_samples must be >= 1")

    n = len(ordered_roles)
    resolved_mode = ("exact" if n <= EXACT_SHAPLEY_MAX_ROLES else "monte_carlo") if mode == "auto" else mode
    table = _normalize_coalition_table(ordered_roles, coalitions)

    def _incomplete_response(missing_subsets: list[frozenset[str]], reason: str) -> dict[str, Any]:
        sorted_missing = sorted(missing_subsets, key=lambda s: (len(s), sorted(s)))
        if raise_on_incomplete:
            preview = ", ".join(str(sorted(s)) for s in sorted_missing[:6])
            raise IncompleteCoalitionTableError(
                f"{STATUS_INCOMPLETE_COALITION_TABLE}: {reason} (missing={len(sorted_missing)}: {preview})"
            )
        return {
            "status": STATUS_INCOMPLETE_COALITION_TABLE,
            "reason": reason,
            "mode": resolved_mode,
            "n_roles": n,
            "expected_coalitions": (1 << n) if resolved_mode == "exact" else None,
            "observed_coalitions": len(table),
            "missing_count": len(sorted_missing),
            "missing_coalitions": [sorted(s) for s in sorted_missing[:64]],
            "roles": [],
            "by_role": {},
            "axioms": None,
        }

    def _lookup(subset: frozenset[str]) -> tuple[float, float] | None:
        if subset in table:
            return table[subset]
        if coalition_fn is not None:
            val = _extract_coalition_values(coalition_fn(subset))
            table[subset] = val
            return val
        return None

    phi_pass: dict[str, float] = {r: 0.0 for r in ordered_roles}
    phi_tokens: dict[str, float] = {r: 0.0 for r in ordered_roles}
    mc_se_pass: dict[str, float | None] = {r: None for r in ordered_roles}
    mc_se_tokens: dict[str, float | None] = {r: None for r in ordered_roles}

    if resolved_mode == "exact":
        all_subsets: list[frozenset[str]] = []
        missing: list[frozenset[str]] = []
        for k in range(n + 1):
            for combo in itertools.combinations(ordered_roles, k):
                sub = frozenset(combo)
                all_subsets.append(sub)
                if _lookup(sub) is None:
                    missing.append(sub)
        if missing:
            return _incomplete_response(
                missing,
                f"Exact Shapley requires all {1 << n} coalitions for |R|={n}; missing {len(missing)}.",
            )

        v_arr = [0.0] * (1 << n)
        c_arr = [0.0] * (1 << n)
        for mask in range(1 << n):
            sub = frozenset(ordered_roles[i] for i in range(n) if (mask & (1 << i)))
            v_arr[mask], c_arr[mask] = table[sub]

        fact = [math.factorial(k) for k in range(n + 1)]
        denom = float(fact[n])
        weights = [(fact[k] * fact[n - k - 1]) / denom for k in range(n)]

        for i, role in enumerate(ordered_roles):
            bit = 1 << i
            acc_v = 0.0
            acc_c = 0.0
            for mask in range(1 << n):
                if mask & bit:
                    continue
                k = mask.bit_count()
                w = weights[k]
                acc_v += w * (v_arr[mask | bit] - v_arr[mask])
                acc_c += w * (c_arr[mask | bit] - c_arr[mask])
            phi_pass[role] = acc_v
            phi_tokens[role] = acc_c
        exact_table_complete = True
    else:
        # Monte-Carlo permutation sampling
        missing_endpoints = [s for s in (frozenset(), frozenset(ordered_roles)) if _lookup(s) is None]
        if missing_endpoints:
            return _incomplete_response(
                missing_endpoints,
                "Monte-Carlo Shapley requires empty and grand coalitions for efficiency verification.",
            )

        py_rng = random.Random(seed)
        sum_v = {r: 0.0 for r in ordered_roles}
        sum_sq_v = {r: 0.0 for r in ordered_roles}
        sum_c = {r: 0.0 for r in ordered_roles}
        sum_sq_c = {r: 0.0 for r in ordered_roles}

        perm = list(ordered_roles)
        for _ in range(mc_samples):
            py_rng.shuffle(perm)
            cur = frozenset()
            v_prev, c_prev = table[cur]
            for role in perm:
                nxt = cur | {role}
                got = _lookup(nxt)
                if got is None:
                    return _incomplete_response(
                        [nxt],
                        "Monte-Carlo permutation encountered an unmeasured coalition.",
                    )
                v_nxt, c_nxt = got
                dv = v_nxt - v_prev
                dc = c_nxt - c_prev
                sum_v[role] += dv
                sum_sq_v[role] += dv * dv
                sum_c[role] += dc
                sum_sq_c[role] += dc * dc
                cur = nxt
                v_prev, c_prev = v_nxt, c_nxt

        inv_m = 1.0 / mc_samples
        for role in ordered_roles:
            mean_v = sum_v[role] * inv_m
            mean_c = sum_c[role] * inv_m
            phi_pass[role] = mean_v
            phi_tokens[role] = mean_c
            if mc_samples > 1:
                var_v = max(0.0, (sum_sq_v[role] - mc_samples * mean_v * mean_v) / (mc_samples - 1))
                var_c = max(0.0, (sum_sq_c[role] - mc_samples * mean_c * mean_c) / (mc_samples - 1))
                mc_se_pass[role] = math.sqrt(var_v * inv_m)
                mc_se_tokens[role] = math.sqrt(var_c * inv_m)
            else:
                mc_se_pass[role] = 0.0
                mc_se_tokens[role] = 0.0

        exact_table_complete = (n <= EXACT_SHAPLEY_MAX_ROLES) and (len(table) == (1 << n))

    axioms = verify_shapley_axioms(
        ordered_roles,
        phi_pass,
        phi_tokens,
        table,
        exact_table_complete=exact_table_complete,
        tol=tol,
    )

    grand_pass_delta = axioms["expected_pass_delta"]
    role_rows: list[dict[str, Any]] = []
    by_role: dict[str, dict[str, Any]] = {}
    for role in ordered_roles:
        p_val = phi_pass[role]
        t_val = phi_tokens[role]
        eff = p_val / max(1.0, t_val)
        eff_per_1k = 1000.0 * eff
        share = (p_val / grand_pass_delta) if abs(grand_pass_delta) > tol else 0.0
        row: dict[str, Any] = {
            "role": role,
            "phi_pass": p_val,
            "phi_tokens": t_val,
            "cost_adjusted_efficiency": eff,
            "pass_gain_per_1k_tokens": eff_per_1k,
            "pass_contribution_share": share,
        }
        if resolved_mode == "monte_carlo":
            row["mc_se_pass"] = mc_se_pass[role]
            row["mc_se_tokens"] = mc_se_tokens[role]
        role_rows.append(row)

    role_rows.sort(
        key=lambda r: (
            -r["phi_pass"],
            -r["cost_adjusted_efficiency"],
            r["phi_tokens"],
            r["role"],
        )
    )
    for rank_idx, row in enumerate(role_rows, start=1):
        row["rank"] = rank_idx
        by_role[row["role"]] = row

    return {
        "status": STATUS_OK,
        "mode": resolved_mode,
        "n_roles": n,
        "n_coalitions_evaluated": len(table),
        "mc_samples": mc_samples if resolved_mode == "monte_carlo" else None,
        "seed": seed if resolved_mode == "monte_carlo" else None,
        "roles": role_rows,
        "by_role": by_role,
        "axioms": axioms,
    }


# ---------------------------------------------------------------------------
# Synthetic dry-run fixture & file loaders
# ---------------------------------------------------------------------------


def build_synthetic_dry_run_inputs(
    *,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, Any]], list[str], dict[frozenset[str], dict[str, float]]]:
    """Deterministic multi-role synthetic trace cohort + 4-role coalition table."""
    rng = random.Random(seed)
    traces: list[dict[str, Any]] = []

    # 4 tasks x 12 replays = 48 labelled runs covering all 6 canonical step_types
    # and 4 canonical roles, with an injected fault cluster on
    # (coder_escalation, tool_call) and (frontdoor, compaction).
    for task_idx in range(4):
        task_key = f"hil18-syn-task-{task_idx}"
        for rep_idx in range(12):
            is_fail = (rep_idx % 2 == 1) if task_idx < 3 else (rep_idx < 5)
            steps: list[dict[str, Any]] = [
                {"role": "frontdoor", "step_type": "reasoning", "ok": True},
                {"role": "frontdoor", "step_type": "delegation", "ok": True},
                {"role": "worker_general", "step_type": "tool_call", "ok": True},
            ]
            if is_fail:
                if rng.random() < 0.88:
                    steps.append({"role": "coder_escalation", "step_type": "tool_call", "ok": False})
                if rng.random() < 0.72:
                    steps.append({"role": "frontdoor", "step_type": "compaction", "ok": False})
                steps.append({"role": "architect_critic", "step_type": "verification", "ok": False})
            else:
                steps.append({"role": "coder_escalation", "step_type": "reasoning", "ok": True})
                steps.append({"role": "architect_critic", "step_type": "verification", "ok": True})
                steps.append({"role": "frontdoor", "step_type": "synthesis", "ok": True})

            traces.append(
                {
                    "run_id": f"{task_key}-r{rep_idx:02d}",
                    "task_key": task_key,
                    "outcome": "fail" if is_fail else "pass",
                    "steps": steps,
                }
            )

    roles = list(CANONICAL_ROLES)
    # Complete 2^4 = 16 coalition measurements with realistic role synergies & token costs
    raw_coalitions: dict[frozenset[str], dict[str, float]] = {
        frozenset(): {"pass_rate": 0.05, "tokens": 250.0},
        frozenset({"frontdoor"}): {"pass_rate": 0.28, "tokens": 900.0},
        frozenset({"coder_escalation"}): {"pass_rate": 0.34, "tokens": 1350.0},
        frozenset({"architect_critic"}): {"pass_rate": 0.14, "tokens": 1100.0},
        frozenset({"worker_general"}): {"pass_rate": 0.12, "tokens": 600.0},
        frozenset({"frontdoor", "coder_escalation"}): {"pass_rate": 0.62, "tokens": 2050.0},
        frozenset({"frontdoor", "architect_critic"}): {"pass_rate": 0.41, "tokens": 1850.0},
        frozenset({"frontdoor", "worker_general"}): {"pass_rate": 0.36, "tokens": 1400.0},
        frozenset({"coder_escalation", "architect_critic"}): {"pass_rate": 0.50, "tokens": 2300.0},
        frozenset({"coder_escalation", "worker_general"}): {"pass_rate": 0.44, "tokens": 1800.0},
        frozenset({"architect_critic", "worker_general"}): {"pass_rate": 0.22, "tokens": 1550.0},
        frozenset({"frontdoor", "coder_escalation", "architect_critic"}): {"pass_rate": 0.78, "tokens": 2950.0},
        frozenset({"frontdoor", "coder_escalation", "worker_general"}): {"pass_rate": 0.70, "tokens": 2450.0},
        frozenset({"frontdoor", "architect_critic", "worker_general"}): {"pass_rate": 0.49, "tokens": 2250.0},
        frozenset({"coder_escalation", "architect_critic", "worker_general"}): {"pass_rate": 0.58, "tokens": 2700.0},
        frozenset({"frontdoor", "coder_escalation", "architect_critic", "worker_general"}): {
            "pass_rate": 0.84,
            "tokens": 3350.0,
        },
    }
    return traces, roles, raw_coalitions


def load_traces_jsonl(path: Path) -> list[dict[str, Any]]:
    traces: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, Mapping):
            raise ValueError(f"Expected JSON object at {path}:{line_no}")
        traces.append(dict(obj))
    return traces


def load_coalitions_json(path: Path) -> tuple[list[str], Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected JSON object in {path}")
    if "coalitions" not in raw:
        raise ValueError(f"Missing 'coalitions' key in {path}")
    coalitions = raw["coalitions"]
    if "roles" in raw and isinstance(raw["roles"], Sequence) and not isinstance(raw["roles"], (str, bytes)):
        roles = [str(r).strip() for r in raw["roles"]]
    else:
        # Infer role universe deterministically if 'roles' omitted
        inferred: set[str] = set()
        if isinstance(coalitions, Mapping):
            for key in coalitions:
                for part in str(key).replace("|", ",").split(","):
                    p = part.strip()
                    if p and p not in ("∅", "empty", "none", "NONE", "[]"):
                        inferred.add(p)
        elif isinstance(coalitions, Sequence):
            for entry in coalitions:
                if isinstance(entry, Mapping):
                    for r in entry.get("roles", entry.get("subset", entry.get("members", []))):
                        if str(r).strip():
                            inferred.add(str(r).strip())
        roles = sorted(inferred)
    return roles, coalitions


# ---------------------------------------------------------------------------
# Serialization hygiene & Markdown report rendering
# ---------------------------------------------------------------------------


def sanitize_json_payload(obj: Any) -> Any:
    """Recursively round floats to <= 6 decimals and reject non-finite values."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered during JSON serialization: {val!r}")
        rounded = round(val, 6)
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_payload(v) for v in obj]
    return obj


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render structured spectrum + Shapley results as a Markdown report."""
    lines: list[str] = [
        "# HIL-18 Spectrum Across-Run Attribution & Role-Ablation Shapley Report",
        "",
        f"- Schema: `{report.get('schema_version', SCHEMA_VERSION)}`",
        f"- Mode: `{report.get('mode', 'analyze')}`",
    ]

    spectrum = report.get("spectrum")
    if isinstance(spectrum, Mapping):
        lines.extend(
            [
                "",
                "## Across-Run Spectrum Fault Localization",
                "",
                (
                    f"- Status: `{spectrum.get('status')}` | Runs: `{spectrum.get('n_runs', 0)}` "
                    f"(fail=`{spectrum.get('n_fail', 0)}`, pass=`{spectrum.get('n_pass', 0)}`, "
                    f"excluded_unknown=`{spectrum.get('n_excluded_unknown', 0)}`) | "
                    f"Primary metric: `{spectrum.get('metric', 'ochiai')}`"
                ),
            ]
        )
        rankings = spectrum.get("rankings") or []
        if rankings:
            lines.extend(
                [
                    "",
                    "| Rank | Role | Step Type | ef | nf | ep | np | Ochiai (95% CI) | Tarantula (95% CI) | DStar D^2 (95% CI) |",
                    "|---:|---|---|---:|---:|---:|---:|---|---|---|",
                ]
            )
            for row in rankings:
                och_ci = row["ochiai_ci95"]
                tar_ci = row["tarantula_ci95"]
                dst_ci = row["dstar_ci95"]
                lines.append(
                    f"| {row['rank']} | {row['role']} | {row['step_type']} | "
                    f"{row['ef']} | {row['nf']} | {row['ep']} | {row['np']} | "
                    f"{row['ochiai']:.4f} [{och_ci[0]:.4f}, {och_ci[1]:.4f}] | "
                    f"{row['tarantula']:.4f} [{tar_ci[0]:.4f}, {tar_ci[1]:.4f}] | "
                    f"{row['dstar']:.4f} [{dst_ci[0]:.4f}, {dst_ci[1]:.4f}] |"
                )

    shapley = report.get("shapley")
    if isinstance(shapley, Mapping):
        lines.extend(
            [
                "",
                "## Role-Ablation Shapley Credit",
                "",
                (
                    f"- Status: `{shapley.get('status')}` | Mode: `{shapley.get('mode')}` | "
                    f"Roles: `{shapley.get('n_roles', 0)}`"
                ),
            ]
        )
        if shapley.get("status") == STATUS_INCOMPLETE_COALITION_TABLE:
            lines.append(
                f"- Fail-closed refusal: `{shapley.get('reason')}` "
                f"(missing_count={shapley.get('missing_count')})"
            )
        else:
            roles_rows = shapley.get("roles") or []
            if roles_rows:
                lines.extend(
                    [
                        "",
                        "| Rank | Role | phi_pass | phi_tokens | Cost-Adj Efficiency (phi_pass / max(1, phi_tok)) | Pass Share |",
                        "|---:|---|---:|---:|---:|---:|",
                    ]
                )
                for row in roles_rows:
                    lines.append(
                        f"| {row['rank']} | {row['role']} | {row['phi_pass']:.6f} | "
                        f"{row['phi_tokens']:.2f} | {row['cost_adjusted_efficiency']:.6f} | "
                        f"{row['pass_contribution_share']:.4f} |"
                    )
            ax = shapley.get("axioms")
            if isinstance(ax, Mapping):
                lines.extend(
                    [
                        "",
                        "### Shapley Axiom Verification",
                        "",
                        (
                            f"- Efficiency (pass): `ok={ax.get('efficiency_pass_ok')}` "
                            f"(sum=`{ax.get('sum_phi_pass'):.6f}`, expected=`{ax.get('expected_pass_delta'):.6f}`, "
                            f"err=`{ax.get('efficiency_pass_error'):.3e}`)"
                        ),
                        (
                            f"- Efficiency (tokens): `ok={ax.get('efficiency_tokens_ok')}` "
                            f"(sum=`{ax.get('sum_phi_tokens'):.4f}`, expected=`{ax.get('expected_tokens_delta'):.4f}`, "
                            f"err=`{ax.get('efficiency_tokens_error'):.3e}`)"
                        ),
                        (
                            f"- Symmetry (pass): `ok={ax.get('symmetry_pass_ok')}`, "
                            f"pairs={ax.get('symmetric_pairs_pass')}"
                        ),
                        (
                            f"- Null-player (pass): `ok={ax.get('null_player_pass_ok')}`, "
                            f"null_players={ax.get('null_players_pass')}"
                        ),
                    ]
                )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI runner
# ---------------------------------------------------------------------------


def run_dry_run(
    *,
    metric: str = "ochiai",
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run deterministic offline synthetic spectrum + exact 4-role Shapley verification."""
    traces, roles, coalitions = build_synthetic_dry_run_inputs(seed=seed)
    spectrum = compute_spectrum_ranking(
        traces,
        metric=metric,
        n_bootstrap=bootstrap_samples,
        seed=seed,
    )
    shapley = compute_role_shapley_credit(
        roles,
        coalitions,
        mode="auto",
        seed=seed,
    )
    ax = shapley.get("axioms") or {}
    if shapley.get("status") != STATUS_OK or not ax.get("efficiency_pass_ok"):
        raise AssertionError(f"Dry-run Shapley verification failed: {shapley}")

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": "dry_run",
        "is_synthetic": True,
        "spectrum": spectrum,
        "shapley": shapley,
    }
    report["markdown_report"] = render_markdown_report(report)
    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HIL-18 / HIL-18b Offline Spectrum Attribution & Role-Ablation Shapley Credit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic synthetic multi-role trace spectrum + 4-role exact Shapley verification.",
    )
    parser.add_argument(
        "--traces-jsonl",
        type=Path,
        default=None,
        help="Path to JSONL trace file for across-run spectrum attribution.",
    )
    parser.add_argument(
        "--coalitions-json",
        type=Path,
        default=None,
        help="Path to JSON coalition ablation table for role Shapley credit.",
    )
    parser.add_argument(
        "--metric",
        choices=SPECTRUM_METRICS,
        default="ochiai",
        help="Primary suspiciousness metric for spectrum ranking.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=DEFAULT_BOOTSTRAP_SAMPLES,
        help="Bootstrap iterations for spectrum 95%% confidence intervals.",
    )
    parser.add_argument(
        "--mc-samples",
        type=int,
        default=DEFAULT_MC_SAMPLES,
        help="Permutation Monte-Carlo samples when |R| > 8 or --mode monte_carlo.",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "exact", "monte_carlo"),
        default="auto",
        help="Shapley computation mode ('auto' selects exact for |R| <= 8, Monte-Carlo for |R| > 8).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument(
        "--output-json",
        "--output",
        dest="output_json",
        type=Path,
        default=None,
        help="Optional path to write sanitized JSON report.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional path to write Markdown ranking report.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown", "both"),
        default="json",
        help="Stdout output format.",
    )
    args = parser.parse_args(argv)
    if args.dry_run and (args.traces_jsonl is not None or args.coalitions_json is not None):
        parser.error("--dry-run cannot be combined with --traces-jsonl or --coalitions-json")
    if not args.dry_run and args.traces_jsonl is None and args.coalitions_json is None:
        parser.error("Provide --dry-run, --traces-jsonl, and/or --coalitions-json")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    exit_code = 0

    if args.dry_run:
        raw_report = run_dry_run(
            metric=args.metric,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
    else:
        raw_report = {
            "schema_version": SCHEMA_VERSION,
            "mode": "analyze",
            "is_synthetic": False,
        }
        if args.traces_jsonl is not None:
            traces = load_traces_jsonl(args.traces_jsonl)
            raw_report["traces_path"] = str(args.traces_jsonl)
            raw_report["spectrum"] = compute_spectrum_ranking(
                traces,
                metric=args.metric,
                n_bootstrap=args.bootstrap_samples,
                seed=args.seed,
            )
        if args.coalitions_json is not None:
            roles, coalitions = load_coalitions_json(args.coalitions_json)
            raw_report["coalitions_path"] = str(args.coalitions_json)
            shapley = compute_role_shapley_credit(
                roles,
                coalitions,
                mode=args.mode,
                mc_samples=args.mc_samples,
                seed=args.seed,
            )
            raw_report["shapley"] = shapley
            if shapley.get("status") == STATUS_INCOMPLETE_COALITION_TABLE:
                exit_code = 2
        raw_report["markdown_report"] = render_markdown_report(raw_report)

    md_text = raw_report["markdown_report"]
    clean_json = sanitize_json_payload(raw_report)
    rendered_json = json.dumps(clean_json, indent=2, sort_keys=True, allow_nan=False) + "\n"

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered_json, encoding="utf-8")
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text, encoding="utf-8")

    if args.format == "json":
        sys.stdout.write(rendered_json)
    elif args.format == "markdown":
        sys.stdout.write(md_text)
    else:
        sys.stdout.write(rendered_json)
        sys.stdout.write("\n---\n\n")
        sys.stdout.write(md_text)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
