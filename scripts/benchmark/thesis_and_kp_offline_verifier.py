#!/usr/bin/env python3
"""Offline statistical, fairness, and contract verifier for UFH-13 & Knowledge Pipelines.

Covers zero-inference offline verification and fail-closed audits across:
1. ``handoffs/active/thesis-experiment-orchestrator-vs-strongest-model.md`` (UFH-13):
   - Open boxes: ``TE-pilot``, ``TE-5``, ``TE-6``, and ``ARCHSWAP-3b`` (A-3 claim sample schema).
   - Paired McNemar test (exact two-sided binomial p-value + continuity-corrected chi2).
   - Stratified paired-bootstrap 95% CI (OP-66 frozen rule: X=0.75, Y=0.50, 10,000 resamples,
     seed 20260927, exact TE-3a(b) verdict precedence).
   - Cost-normalized metrics (consultant/request device-seconds per solved task, cost per net
     recovered task, G/d efficiency ratio; fail-closed None on unmeasured cost).
   - Equal-hardware fairness & run-integrity checks (interleaved blocks of 3, v1_escalation
     flag ON, A0 consultant role pin, pilot isolation, Prop. 6 confound, census/truncation).
   - Read-only on-disk audit of ``thesis_ufh13_manifest`` & ``pilot_pool.json``.
2. ``handoffs/active/knowledge-pipelines.md`` (PIP-04 / PIP02 / AEI-KB-BREADCRUMB-AB):
   - Page-clustered paired bootstrap TEDS contract (ratified 2026-11-10: margin 0.20, 10,000
     resamples, seed 20261110, clustered by page, never naive table-level gating).
   - Fail-closed custody/population eligibility & void July 2026 off-label instrument refusal.
   - ``PIP02-PADDLE-STACK-ENTRY`` pre-entry sequencing & gate audit (v11 freeze required before
     entry, before autopilot relaunch, table regions only -> PaddleOCR-VL, ODL elsewhere).
   - ``AEI-KB-BREADCRUMB-AB`` 2-pt K7 noise-band stop-rule evaluator.
   - Read-only on-disk audit of ``artifacts/compute/pip02-r36-65page-20261108/`` and legacy
     July 2026 ODL/PaddleOCR-VL comparison artifacts.

Zero LLM calls, zero live server calls, zero network downloads. Pure Python stdlib.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "epyc.thesis_and_kp_offline_verifier.v1"
ERA_ID = "E22-cpu-membw-ddr5-5600-20261129"
REPO_ROOT = Path(__file__).resolve().parents[2]
EPYC_ROOT = Path("/workspace")

# ── UFH-13 frozen pre-registration constants (OP-66 / TE-3 / TE-pre-A2) ──────
UFH13_ARM_NAMES = ("A0", "A1", "A2")
UFH13_SUITES = ("mmlu_pro", "gpqa")
UFH13_EXPECTED_COUNTS = {"mmlu_pro": 200, "gpqa": 195}
UFH13_SUITE_SHA256 = "1532906b4a754673937027e73e2023d8eee7ed5d08f084c207a60ac81460adb1"
UFH13_PILOT_POOL_SHA256 = "0898013e86b365d89cf941205e19e3843d4d3cd21f869d4db917496f030aa3c5"
UFH13_OP66_X = 0.75
UFH13_OP66_Y = 0.50
UFH13_BOOT_RESAMPLES = 10_000
UFH13_BOOT_SEED = 20260927
UFH13_GENERATION = {"temperature": 0, "seed": 42, "max_tokens": 16384}
UFH13_CONSULTANT_ROLE = "architect_general"
UFH13_MANIFEST_SCHEMA = "ufh13-run-manifest/v1"
UFH13_RECORD_SCHEMA = "ufh13-thesis-record/v1"
UFH13_PROP6_ID = "prop6_pre_archswap_q_store"
UFH13_PRE_ARCHSWAP_Q_DATE = "2026-09-24"
UFH13_ARCHSWAP_DATE = "2026-09-28"

# ── Knowledge-Pipelines / PIP-02 / AEI-KB constants ──────────────────────────
PIP02_PLAN_SHA256 = "63028e74950ba7250f33cbce13f4f0bdd165bba2a075242db4475c26f645ed68"
PIP02_MARGIN_TEDS = 0.20
PIP02_BOOT_RESAMPLES = 10_000
PIP02_BOOT_SEED = 20261110
PIP02_ELIGIBLE_PAGES = 65
PIP02_EXCLUDED_UNKNOWN_PAGES = 690
PIP02_TOTAL_ENGLISH_PAGES = 755
PIP02_EXPECTED_GT_TABLES = 52
PIP02_EXPECTED_TABLE_PAGES = 10

AEI_KB_K7_NOISE_BAND = 0.02
AEI_KB_EXPECTED_POOL_SIZE = 70

_LONG_DIGIT_RE = re.compile(r"\b[0-9]{12,19}\b")
_BELIEF_TAG_RE = re.compile(r"\[(?:no-)?belief:")
_SHA256_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")
_LETTER_PATTERNS = (
    re.compile(r"(?:^|\n)\s*(?:final\s+)?answer\s*[:\-]\s*\(?([A-J])\)?\b", re.IGNORECASE),
    re.compile(r"\\boxed\{\s*([A-J])\s*\}", re.IGNORECASE),
    re.compile(r"^\s*\(?([A-J])\)?\s*\.?\s*$", re.IGNORECASE),
)


class VerifierError(ValueError):
    """Fail-closed verifier contract error."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and not math.isnan(float(value))
        and not math.isinf(float(value))
    )


def sanitize_floats(obj: Any, decimals: int = 6) -> Any:
    """Recursively round finite floats to at most ``decimals`` decimal places."""
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        rounded = round(obj, decimals)
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(obj, dict):
        return {k: sanitize_floats(v, decimals=decimals) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_floats(v, decimals=decimals) for v in obj]
    return obj


def _count_excess_decimals(obj: Any, max_decimals: int = 6) -> int:
    count = 0
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 1
        text = repr(obj)
        if "e" in text.lower():
            formatted = f"{obj:.12f}".rstrip("0").rstrip(".")
            frac = formatted.split(".")[1] if "." in formatted else ""
            if len(frac) > max_decimals:
                count += 1
        elif "." in text and len(text.split(".")[1]) > max_decimals:
            count += 1
    elif isinstance(obj, dict):
        for v in obj.values():
            count += _count_excess_decimals(v, max_decimals=max_decimals)
    elif isinstance(obj, list):
        for v in obj:
            count += _count_excess_decimals(v, max_decimals=max_decimals)
    return count


def audit_json_hygiene(payload: Mapping[str, Any], *, max_decimals: int = 6) -> dict[str, Any]:
    """Verify receipt hygiene: zero /tmp/, zero 12-19 digit tokens, <=6 decimals, zero belief tags."""
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    tmp_hits = serialized.count("/tmp/")
    digit_hits = len(_LONG_DIGIT_RE.findall(serialized))
    belief_hits = len(_BELIEF_TAG_RE.findall(serialized))
    excess_decimals = _count_excess_decimals(payload, max_decimals=max_decimals)
    pushed_ok = payload.get("pushed") in (None, False)
    hygiene_ok = (
        tmp_hits == 0
        and digit_hits == 0
        and belief_hits == 0
        and excess_decimals == 0
        and pushed_ok
    )
    return {
        "tmp_path_count": tmp_hits,
        "long_digit_token_count": digit_hits,
        "belief_tag_count": belief_hits,
        "excess_decimal_count": excess_decimals,
        "pushed_is_false_or_absent": pushed_ok,
        "hygiene_passed": hygiene_ok,
    }


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    k = (len(sorted_values) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def _extract_letter(text: str) -> str:
    if not text:
        return ""
    for pat in _LETTER_PATTERNS:
        matches = pat.findall(text)
        if matches:
            return matches[-1].upper()
    stripped = text.strip()
    if len(stripped) == 1 and stripped.upper() in "ABCDEFGHIJ":
        return stripped.upper()
    return ""


def _exact_binomial_two_sided(b: int, c: int) -> float:
    """Exact two-sided binomial p-value for McNemar discordant counts (p=0.5)."""
    k = b + c
    if k == 0:
        return 1.0
    m = min(b, c)
    # Use log-space sum to stay numerically stable even for large k.
    log_half_k = -k * math.log(2.0)
    log_fact_k = math.lgamma(k + 1)
    tail = 0.0
    for i in range(m + 1):
        log_prob = log_fact_k - math.lgamma(i + 1) - math.lgamma(k - i + 1) + log_half_k
        tail += math.exp(log_prob)
    return min(1.0, 2.0 * tail)


def paired_mcnemar(
    vec_a: Sequence[int],
    vec_b: Sequence[int],
    *,
    label_a: str = "A",
    label_b: str = "B",
) -> dict[str, Any]:
    """Compute paired McNemar contingency table, exact p-value, and chi2 statistics."""
    if len(vec_a) != len(vec_b):
        raise VerifierError(f"paired vector length mismatch: {len(vec_a)} != {len(vec_b)}")
    n = len(vec_a)
    if n == 0:
        raise VerifierError("cannot compute paired McNemar on empty vectors")
    n11 = n10 = n01 = n00 = 0
    for a, b in zip(vec_a, vec_b):
        if a not in (0, 1) or b not in (0, 1):
            raise VerifierError(f"binary correctness values required, got {(a, b)!r}")
        if a == 1 and b == 1:
            n11 += 1
        elif a == 1 and b == 0:
            n10 += 1
        elif a == 0 and b == 1:
            n01 += 1
        else:
            n00 += 1
    discordant = n10 + n01
    p_exact = _exact_binomial_two_sided(n10, n01)
    diff = abs(n10 - n01)
    chi2_uncorrected = ((n10 - n01) ** 2 / discordant) if discordant > 0 else 0.0
    chi2_corrected = (
        ((diff - 1.0) ** 2 / discordant) if (discordant > 0 and diff > 1.0) else 0.0
    )
    acc_a = (n11 + n10) / n
    acc_b = (n11 + n01) / n
    return {
        "pair": f"{label_a}_vs_{label_b}",
        "n": n,
        "both_correct": n11,
        "a_only_correct": n10,
        "b_only_correct": n01,
        "both_wrong": n00,
        "discordant_total": discordant,
        "accuracy_a": acc_a,
        "accuracy_b": acc_b,
        "accuracy_diff_a_minus_b": acc_a - acc_b,
        "exact_two_sided_p": p_exact,
        "chi2_uncorrected": chi2_uncorrected,
        "chi2_continuity_corrected": chi2_corrected,
        "significant_at_0_05": p_exact < 0.05,
    }


def _record_is_truncated(row: Mapping[str, Any]) -> bool:
    if row.get("truncated") is True:
        return True
    finish = row.get("finish_reason")
    if finish is None:
        finish = row.get("finish")
    return isinstance(finish, str) and finish.strip().lower() == "length"


def verify_thesis_run_fairness(
    items: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    *,
    manifest: Mapping[str, Any] | None = None,
    allow_incomplete: bool = False,
    allow_truncation: bool = False,
    require_interleaved_blocks: bool = True,
) -> dict[str, Any]:
    """Fail-closed verifier for UFH-13 equal-hardware fairness and manifest invariants."""
    violations: list[str] = []
    warnings: list[str] = []

    if not items:
        violations.append("empty_item_suite")

    expected_ids = [str(it["item_id"]) for it in items]
    expected_id_set = set(expected_ids)
    if len(expected_id_set) != len(expected_ids):
        violations.append("duplicate_item_ids_in_suite")

    if manifest is not None:
        if manifest.get("manifest_schema") != UFH13_MANIFEST_SCHEMA:
            violations.append(
                f"manifest_schema_mismatch:{manifest.get('manifest_schema')!r}"
            )
        if manifest.get("pilot") is True:
            violations.append("manifest_is_pilot_cannot_score_against_op66")
        if manifest.get("suite_sha256") != UFH13_SUITE_SHA256:
            violations.append(f"suite_sha256_mismatch:{manifest.get('suite_sha256')!r}")
        gen = manifest.get("generation") or {}
        if gen != UFH13_GENERATION:
            violations.append(f"generation_settings_drift:{gen!r}")
        rule = manifest.get("decision_rule_freeze") or {}
        if (
            rule.get("X") != UFH13_OP66_X
            or rule.get("Y") != UFH13_OP66_Y
            or rule.get("frozen_rule_modified") is not False
            or rule.get("bootstrap_resamples") != UFH13_BOOT_RESAMPLES
            or rule.get("bootstrap_seed") != UFH13_BOOT_SEED
        ):
            violations.append("op66_decision_rule_freeze_violated")
        arms_cfg = manifest.get("arms") or {}
        expected_body = {
            "A0": {"x_force_role": UFH13_CONSULTANT_ROLE, "x_escalation": "off"},
            "A1": {"x_escalation": "off"},
            "A2": {"x_escalation": UFH13_CONSULTANT_ROLE},
        }
        for arm, exp_keys in expected_body.items():
            got = (arms_cfg.get(arm) or {}).get("body_keys")
            if got != exp_keys:
                violations.append(f"arm_body_keys_drift:{arm}")
        transport = manifest.get("transport") or {}
        deviation = manifest.get("transport_deviation") or {}
        if deviation.get("chosen_transport") != transport.get("transport"):
            violations.append("transport_deviation_mismatch")
        if transport.get("transport") == "v1" and deviation.get("deviation_from_prose") is not True:
            violations.append("v1_transport_missing_deviation_flag")
        confounds = manifest.get("confounds") or []
        prop6_ok = any(
            isinstance(c, Mapping) and c.get("id") == UFH13_PROP6_ID
            for c in confounds
        )
        if not prop6_ok:
            violations.append("missing_prop6_pre_archswap_confound")
        if "A2" in arms_cfg and not isinstance(manifest.get("a2_escalation_trigger"), Mapping):
            violations.append("missing_te_pre_a2_escalation_trigger")
        manifest_items = manifest.get("items")
        if isinstance(manifest_items, list) and set(manifest_items) != expected_id_set:
            violations.append("manifest_items_mismatch_suite")

    by_arm_items: dict[str, set[str]] = {arm: set() for arm in UFH13_ARM_NAMES}
    duplicate_count = 0
    pilot_rows = 0
    placeholder_rows = 0
    truncated_rows = 0
    flag_off_rows = 0
    a2_esc_disabled_rows = 0
    a0_role_violations = 0
    unexpected_items = 0
    run_ids: set[str] = set()
    observed_arm_sequence: list[tuple[str, str]] = []

    for row in records:
        if row.get("pilot") is True:
            pilot_rows += 1
            continue
        rid = row.get("run_id")
        if rid is not None:
            run_ids.add(str(rid))
        arm = row.get("arm")
        item_id = row.get("item_id")
        if arm not in UFH13_ARM_NAMES:
            violations.append(f"unexpected_or_missing_arm:{arm!r}")
            continue
        if not isinstance(item_id, str) or item_id not in expected_id_set:
            unexpected_items += 1
            continue
        observed_arm_sequence.append((arm, item_id))
        if item_id in by_arm_items[arm]:
            duplicate_count += 1
        by_arm_items[arm].add(item_id)

        if row.get("placeholder") is True:
            placeholder_rows += 1
        if _record_is_truncated(row):
            truncated_rows += 1
        reasons = row.get("escalation_disabled_reasons") or []
        problems = row.get("cost_problems") or []
        if "flag_off" in reasons or "flag_off" in problems:
            flag_off_rows += 1
        if arm == "A2" and row.get("escalation_enabled") is False:
            a2_esc_disabled_rows += 1
        if arm == "A0":
            served_role = row.get("served_role")
            if served_role is not None and served_role != UFH13_CONSULTANT_ROLE:
                a0_role_violations += 1
            if any(str(p).startswith("a0_served_by_") for p in problems):
                a0_role_violations += 1

    if pilot_rows > 0:
        violations.append(f"pilot_rows_in_scored_run:{pilot_rows}")
    if duplicate_count > 0:
        violations.append(f"duplicate_arm_item_rows:{duplicate_count}")
    if placeholder_rows > 0:
        violations.append(f"placeholder_rows:{placeholder_rows}")
    if unexpected_items > 0:
        violations.append(f"unexpected_item_rows:{unexpected_items}")
    if flag_off_rows > 0:
        violations.append(f"v1_escalation_flag_off:{flag_off_rows}")
    if a2_esc_disabled_rows > 0:
        violations.append(f"a2_escalation_disabled:{a2_esc_disabled_rows}")
    if a0_role_violations > 0:
        violations.append(f"a0_consultant_role_violation:{a0_role_violations}")
    if len(run_ids) > 1:
        violations.append("mixed_run_ids:" + ",".join(sorted(run_ids)))
    if manifest is not None and run_ids and run_ids != {str(manifest.get("run_id"))}:
        violations.append("manifest_run_id_mismatch")

    missing_pairs = sum(len(expected_id_set - by_arm_items[arm]) for arm in UFH13_ARM_NAMES)
    if missing_pairs > 0:
        msg = f"missing_arm_item_records:{missing_pairs}"
        if allow_incomplete:
            warnings.append(msg)
        else:
            violations.append(msg)

    if truncated_rows > 0:
        msg = f"truncated_records:{truncated_rows}"
        if allow_truncation:
            warnings.append(msg)
        else:
            violations.append(msg)

    # Check interleaved block-of-3 order when all 3 arms have full non-empty records.
    interleaved_ok = True
    n_items = len(expected_ids)
    if (
        require_interleaved_blocks
        and n_items >= 2
        and len(observed_arm_sequence) == 3 * n_items
        and missing_pairs == 0
        and duplicate_count == 0
    ):
        for blk_start in range(0, len(observed_arm_sequence), 3):
            block = observed_arm_sequence[blk_start : blk_start + 3]
            block_items = {iid for _, iid in block}
            block_arms = {arm for arm, _ in block}
            if len(block_items) != 1 or block_arms != set(UFH13_ARM_NAMES):
                interleaved_ok = False
                break
        if not interleaved_ok:
            violations.append("non_interleaved_arm_sweep_detected")

    return {
        "schema": "ufh13-fairness-audit/v1",
        "passed": len(violations) == 0,
        "violations": violations,
        "warnings": warnings,
        "n_expected_items": n_items,
        "per_arm_unique_items": {arm: len(by_arm_items[arm]) for arm in UFH13_ARM_NAMES},
        "missing_pairs": missing_pairs,
        "duplicate_count": duplicate_count,
        "truncated_rows": truncated_rows,
        "flag_off_rows": flag_off_rows,
        "a0_role_violations": a0_role_violations,
        "interleaved_blocks_of_3_ok": interleaved_ok,
    }


def compute_cost_normalized_metrics(
    items: Sequence[Mapping[str, Any]],
    by_key: Mapping[tuple[str, str], Mapping[str, Any]],
    correct_by_arm: Mapping[str, list[int]],
) -> dict[str, Any]:
    """Compute consultant and request device-seconds cost-normalized metrics per arm."""
    n = len(items)
    arms_out: dict[str, Any] = {}
    cons_totals: dict[str, float | None] = {}
    req_totals: dict[str, float | None] = {}
    correct_counts: dict[str, int] = {}

    for arm in UFH13_ARM_NAMES:
        c_vec = correct_by_arm[arm]
        n_correct = sum(c_vec)
        correct_counts[arm] = n_correct
        cons_missing = False
        req_missing = False
        cons_sum = 0.0
        req_sum = 0.0
        for item in items:
            row = by_key.get((arm, str(item["item_id"])))
            if row is None:
                cons_missing = True
                req_missing = True
                continue
            cds = row.get("consultant_device_seconds")
            if _is_finite_number(cds) and float(cds) >= 0.0:
                cons_sum += float(cds)
            else:
                cons_missing = True
            rds = row.get("request_device_seconds")
            if _is_finite_number(rds) and float(rds) >= 0.0:
                req_sum += float(rds)
            else:
                req_missing = True

        cons_total = None if cons_missing else cons_sum
        req_total = None if req_missing else req_sum
        cons_totals[arm] = cons_total
        req_totals[arm] = req_total
        arms_out[arm] = {
            "n_items": n,
            "n_correct": n_correct,
            "accuracy": (n_correct / n) if n else None,
            "consultant_device_seconds_total": cons_total,
            "consultant_ds_per_item": (cons_total / n) if (cons_total is not None and n) else None,
            "consultant_ds_per_solved_task": (
                (cons_total / n_correct) if (cons_total is not None and n_correct > 0) else None
            ),
            "request_device_seconds_total": req_total,
            "request_ds_per_solved_task": (
                (req_total / n_correct) if (req_total is not None and n_correct > 0) else None
            ),
        }

    net_recovered = correct_counts["A2"] - correct_counts["A1"]
    ds_a0 = cons_totals["A0"]
    ds_a2 = cons_totals["A2"]
    d_val = (ds_a2 / ds_a0) if (ds_a2 is not None and ds_a0 is not None and ds_a0 > 0.0) else None
    ds_per_net_recovered = (
        (ds_a2 / net_recovered) if (ds_a2 is not None and net_recovered > 0) else None
    )
    ds_saved_vs_a0 = (ds_a0 - ds_a2) if (ds_a0 is not None and ds_a2 is not None) else None

    return {
        "arms": arms_out,
        "d_consultant_cost_fraction": d_val,
        "net_recovered_tasks_a2_minus_a1": net_recovered,
        "consultant_ds_per_net_recovered_task": ds_per_net_recovered,
        "consultant_ds_saved_vs_a0": ds_saved_vs_a0,
    }


def verify_thesis_paired_comparison(
    items: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    *,
    manifest: Mapping[str, Any] | None = None,
    x: float = UFH13_OP66_X,
    y: float = UFH13_OP66_Y,
    resamples: int = UFH13_BOOT_RESAMPLES,
    boot_seed: int = UFH13_BOOT_SEED,
    allow_incomplete: bool = False,
    allow_truncation: bool = False,
    require_interleaved_blocks: bool = True,
) -> dict[str, Any]:
    """Verify UFH-13 paired OP-66 decision rule, McNemar tests, cost-normalized stats, and fairness."""
    if resamples < 1:
        raise VerifierError(f"resamples must be >= 1, got {resamples}")
    fairness = verify_thesis_run_fairness(
        items,
        records,
        manifest=manifest,
        allow_incomplete=allow_incomplete,
        allow_truncation=allow_truncation,
        require_interleaved_blocks=require_interleaved_blocks,
    )
    if not fairness["passed"]:
        raise VerifierError("UFH-13 fairness/integrity guard failed: " + "; ".join(fairness["violations"]))

    by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in records:
        if row.get("pilot") is True:
            continue
        by_key[(str(row["arm"]), str(row["item_id"]))] = row

    correct_by_arm: dict[str, list[int]] = {}
    cost_by_arm: dict[str, list[float | None]] = {}
    for arm in UFH13_ARM_NAMES:
        c_vec: list[int] = []
        k_vec: list[float | None] = []
        for it in items:
            row = by_key.get((arm, str(it["item_id"])))
            if row is None:
                c_vec.append(0)
                k_vec.append(None)
                continue
            status = row.get("status", "?")
            expected = str(it["expected"]).strip().upper()
            ok = status == "ok" and _extract_letter(str(row.get("answer_text") or "")) == expected
            c_vec.append(1 if ok else 0)
            cds = row.get("consultant_device_seconds")
            k_vec.append(float(cds) if (_is_finite_number(cds) and float(cds) >= 0.0) else None)
        correct_by_arm[arm] = c_vec
        cost_by_arm[arm] = k_vec

    n = len(items)
    quantum = 1.0 / n
    strata: dict[str, list[int]] = {}
    for idx, it in enumerate(items):
        suite = str(it.get("suite") or "default")
        strata.setdefault(suite, []).append(idx)

    q = {arm: sum(correct_by_arm[arm]) / n for arm in UFH13_ARM_NAMES}
    gap = q["A0"] - q["A1"]
    g = (q["A2"] - q["A1"]) / gap if gap != 0.0 else None
    a2_minus_a1 = q["A2"] - q["A1"]

    cost_norm = compute_cost_normalized_metrics(items, by_key, correct_by_arm)
    d = cost_norm["d_consultant_cost_fraction"]

    c0, c1, c2 = correct_by_arm["A0"], correct_by_arm["A1"], correct_by_arm["A2"]
    k0, k2 = cost_by_arm["A0"], cost_by_arm["A2"]
    rng = random.Random(boot_seed)
    g_samples: list[float] = []
    gap_samples: list[float] = []
    d_samples: list[float] = []
    a2_a1_samples: list[float] = []
    undefined_g = 0

    strata_values = list(strata.values())
    for _ in range(resamples):
        boot_idx = [
            idx_s[rng.randrange(len(idx_s))]
            for idx_s in strata_values
            for _ in idx_s
        ]
        s0 = sum(c0[i] for i in boot_idx)
        s1 = sum(c1[i] for i in boot_idx)
        s2 = sum(c2[i] for i in boot_idx)
        gap_samples.append((s0 - s1) / n)
        a2_a1_samples.append((s2 - s1) / n)
        if s0 == s1:
            undefined_g += 1
        else:
            g_samples.append((s2 - s1) / (s0 - s1))
        if d is not None:
            den = sum(float(k0[i]) for i in boot_idx)  # type: ignore[arg-type]
            if den > 0.0:
                num = sum(float(k2[i]) for i in boot_idx)  # type: ignore[arg-type]
                d_samples.append(num / den)

    g_samples.sort()
    gap_samples.sort()
    d_samples.sort()
    a2_a1_samples.sort()

    g_ci95 = [_percentile(g_samples, 0.025), _percentile(g_samples, 0.975)] if g_samples else [None, None]
    gap_ci95 = [_percentile(gap_samples, 0.025), _percentile(gap_samples, 0.975)]
    d_ci95 = [_percentile(d_samples, 0.025), _percentile(d_samples, 0.975)] if d_samples else [None, None]
    a2_a1_ci95 = [_percentile(a2_a1_samples, 0.025), _percentile(a2_a1_samples, 0.975)]

    reasons: list[str] = []
    bounded_null_statement: str | None = None
    if a2_minus_a1 < -quantum:
        verdict = "REFUTED"
        reasons.append(f"A2 quality-inferior to A1: Q_A2-Q_A1={a2_minus_a1:.6f} < -{quantum:.6f}")
    elif gap_ci95[0] <= 0.0 <= gap_ci95[1]:
        verdict = "NO GAP"
        reasons.append("paired 95% CI of Q_A0-Q_A1 includes 0")
    elif d is None:
        verdict = "INCONCLUSIVE"
        reasons.append("d unmeasured: consultant_device_seconds missing on A0 or A2")
        bounded_null_statement = (
            "BOUNDED-NULL-1: d unmeasured; verdict withheld pending complete consultant device-seconds."
        )
    elif g is not None and g >= x and d <= y and g_ci95[0] is not None and g_ci95[0] > d:
        verdict = "SUPPORTED"
        reasons.append(f"G={g:.6f}>=X={x}, d={d:.6f}<=Y={y}, G_ci95_lo={g_ci95[0]:.6f}>d")
    elif g_ci95[1] is not None and g_ci95[1] < d:
        verdict = "REFUTED"
        reasons.append(f"G_ci95_hi={g_ci95[1]:.6f} < d={d:.6f}: no better than random escalation")
    else:
        verdict = "INCONCLUSIVE"
        reasons.append("BOUNDED-NULL-1: neither SUPPORTED nor REFUTED criterion satisfied")
        bounded_null_statement = (
            f"BOUNDED-NULL-1: n={n}, G={g}, G_ci95={g_ci95}, d={d}, gap_ci95={gap_ci95}"
        )

    mcnemar = {
        "A2_vs_A1": paired_mcnemar(c2, c1, label_a="A2", label_b="A1"),
        "A0_vs_A1": paired_mcnemar(c0, c1, label_a="A0", label_b="A1"),
        "A0_vs_A2": paired_mcnemar(c0, c2, label_a="A0", label_b="A2"),
    }
    efficiency_ratio = (g / d) if (g is not None and d is not None and d > 0.0) else None

    return {
        "schema": "ufh13-offline-verification/v1",
        "n_items": n,
        "pooled_quantum": quantum,
        "accuracy": q,
        "gap_A0_minus_A1": gap,
        "gap_ci95": gap_ci95,
        "A2_minus_A1": a2_minus_a1,
        "A2_minus_A1_ci95": a2_a1_ci95,
        "G": g,
        "G_ci95": g_ci95,
        "d": d,
        "d_ci95": d_ci95,
        "efficiency_ratio_G_over_d": efficiency_ratio,
        "bootstrap": {
            "resamples": resamples,
            "seed": boot_seed,
            "stratified_by": sorted(strata),
            "g_undefined_resamples": undefined_g,
            "interval": "percentile",
        },
        "rule": {"X": x, "Y": y, "registration": "OP-66"},
        "verdict": verdict,
        "reasons": reasons,
        "bounded_null_statement": bounded_null_statement,
        "mcnemar": mcnemar,
        "cost_normalized": cost_norm,
        "fairness": fairness,
    }


def verify_a3_scout_claim_sample(sample: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an ARCHSWAP-3b A-3 frontdoor scout-stage claim sample record."""
    violations: list[str] = []
    observed = sample.get("scout_stage_observed")
    if observed is not True:
        violations.append("scout_stage_not_observed")
    window_start = str(sample.get("window_start") or "").strip()
    window_end = str(sample.get("window_end") or "").strip()
    if not window_start or not window_end:
        violations.append("missing_observation_window")
    claim_state = str(sample.get("claim_state") or "").strip()
    if not claim_state:
        violations.append("missing_claim_state")
    concurrent_calls = sample.get("concurrent_calls")
    denied = sample.get("contention_denied_count")
    http_503 = sample.get("http_503_count")
    for field_name, val in (
        ("concurrent_calls", concurrent_calls),
        ("contention_denied_count", denied),
        ("http_503_count", http_503),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            violations.append(f"invalid_{field_name}")
    if violations:
        raise VerifierError("ARCHSWAP-3b A-3 claim sample invalid: " + ", ".join(violations))
    total_denials = int(denied) + int(http_503)
    calls = int(concurrent_calls)
    denial_rate = (total_denials / calls) if calls > 0 else 0.0
    label = "no denials" if total_denials == 0 else f"denial_rate={denial_rate:.6f}"
    return {
        "schema": "archswap3b-a3-claim-sample/v1",
        "valid": True,
        "claim_state": claim_state,
        "window_start": window_start,
        "window_end": window_end,
        "concurrent_calls": calls,
        "contention_denied_count": int(denied),
        "http_503_count": int(http_503),
        "total_denials": total_denials,
        "denial_rate": denial_rate,
        "summary_label": label,
    }


def verify_pilot_pool_disjointness(
    pilot_items: Sequence[Mapping[str, Any]],
    suite_items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fail-closed check that TE-pilot items never overlap the frozen 395-item suite."""
    suite_ids = {str(it.get("id") or it.get("item_id")) for it in suite_items}
    suite_prompts = {
        hashlib.sha256(str(it.get("prompt") or "").encode("utf-8")).hexdigest()
        for it in suite_items
    }
    pilot_ids = {str(it.get("id") or it.get("item_id")) for it in pilot_items}
    pilot_prompts = {
        hashlib.sha256(str(it.get("prompt") or "").encode("utf-8")).hexdigest()
        for it in pilot_items
    }
    id_overlap = sorted(pilot_ids & suite_ids)
    prompt_overlap = sorted(pilot_prompts & suite_prompts)
    if id_overlap or prompt_overlap:
        raise VerifierError(
            f"pilot pool overlaps frozen suite: id_overlap={len(id_overlap)}, "
            f"prompt_overlap={len(prompt_overlap)}"
        )
    return {
        "pilot_item_count": len(pilot_items),
        "suite_item_count": len(suite_items),
        "id_overlap_count": 0,
        "prompt_hash_overlap_count": 0,
        "disjoint": True,
    }


# ── Part B: Knowledge Pipelines & PIP02 Offline Verifiers ────────────────────

def _extract_teds_score(
    val: Any,
    key: str,
    arm: str,
    *,
    allow_negative_teds: bool = True,
) -> float:
    raw = val.get("TEDS") if isinstance(val, Mapping) else val
    if not _is_finite_number(raw):
        raise VerifierError(f"non-finite TEDS score for {arm}:{key}: {raw!r}")
    score = float(raw)
    min_bound = -1.0 if allow_negative_teds else 0.0
    if score < min_bound or score > 1.0:
        raise VerifierError(f"out-of-range TEDS score for {arm}:{key}: {score}")
    return score


def verify_pip02_paired_teds(
    odl_per_table: Mapping[str, Any],
    paddle_per_table: Mapping[str, Any],
    *,
    margin: float = PIP02_MARGIN_TEDS,
    resamples: int = PIP02_BOOT_RESAMPLES,
    seed: int = PIP02_BOOT_SEED,
    coverage_meta: Mapping[str, Any] | None = None,
    allow_negative_teds: bool = True,
) -> dict[str, Any]:
    """Verify PIP02 page-clustered paired bootstrap table-TEDS contract (PaddleOCR-VL - ODL)."""
    if not _is_finite_number(margin) or float(margin) <= 0.0:
        raise VerifierError(f"minimum-effect margin must be > 0, got {margin!r}")
    if resamples < 1:
        raise VerifierError(f"resamples must be >= 1, got {resamples}")
    if not odl_per_table or not paddle_per_table:
        raise VerifierError("empty table TEDS mapping refused")
    if set(odl_per_table) != set(paddle_per_table):
        only_odl = sorted(set(odl_per_table) - set(paddle_per_table))[:3]
        only_pad = sorted(set(paddle_per_table) - set(odl_per_table))[:3]
        raise VerifierError(
            f"table key sets differ: only_odl={only_odl}, only_paddle={only_pad}"
        )

    if coverage_meta is not None:
        if coverage_meta.get("full_population_defined") is False:
            raise VerifierError("PIP02 population not fully defined (full_population_defined=False)")
        if coverage_meta.get("source_lineage_verified") is False:
            raise VerifierError("PIP02 source lineage unverified (source_lineage_verified=False)")
        if coverage_meta.get("gate_eligible") is False:
            raise VerifierError("PIP02 run marked gate_eligible=False")
        p_comp = coverage_meta.get("pages_complete")
        p_tot = coverage_meta.get("pages_total")
        if p_comp is not None and p_tot is not None and p_comp != p_tot:
            raise VerifierError(f"incomplete PIP02 page coverage: {p_comp} != {p_tot}")

    keys = sorted(odl_per_table)
    pages: dict[str, list[float]] = {}
    odl_scores: list[float] = []
    paddle_scores: list[float] = []
    all_diffs: list[float] = []
    negative_odl_count = 0
    negative_paddle_count = 0
    for k in keys:
        o_val = _extract_teds_score(
            odl_per_table[k], k, "odl", allow_negative_teds=allow_negative_teds
        )
        p_val = _extract_teds_score(
            paddle_per_table[k], k, "paddle", allow_negative_teds=allow_negative_teds
        )
        if o_val < 0.0:
            negative_odl_count += 1
        if p_val < 0.0:
            negative_paddle_count += 1
        diff = p_val - o_val
        odl_scores.append(o_val)
        paddle_scores.append(p_val)
        all_diffs.append(diff)
        page_key = k.rsplit("_[", 1)[0]
        pages.setdefault(page_key, []).append(diff)

    page_names = sorted(pages)
    page_sums = [sum(pages[p]) for p in page_names]
    page_counts = [len(pages[p]) for p in page_names]
    n_pages = len(page_names)
    n_tables = len(keys)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(resamples):
        total_diff = 0.0
        total_cnt = 0
        for _ in range(n_pages):
            idx = rng.randrange(n_pages)
            total_diff += page_sums[idx]
            total_cnt += page_counts[idx]
        boot_means.append(total_diff / total_cnt)
    boot_means.sort()
    ci95_lower = _percentile(boot_means, 0.025)
    ci95_upper = _percentile(boot_means, 0.975)

    # Diagnostic-only unclustered table-level CI (never used for gating).
    rng_tbl = random.Random(seed)
    tbl_means: list[float] = []
    for _ in range(resamples):
        tbl_means.append(
            sum(all_diffs[rng_tbl.randrange(n_tables)] for _ in range(n_tables)) / n_tables
        )
    tbl_means.sort()
    unclustered_ci95 = [_percentile(tbl_means, 0.025), _percentile(tbl_means, 0.975)]

    verdict = "PADDLE_WINS" if (ci95_lower > 0.0 and ci95_lower >= float(margin)) else "NOT_ESTABLISHED"
    return {
        "schema": "pip02-page-clustered-teds-verification/v1",
        "resampling_unit": "page",
        "seed": seed,
        "resamples": resamples,
        "margin": float(margin),
        "n_tables": n_tables,
        "n_pages": n_pages,
        "negative_teds_counts": {"odl": negative_odl_count, "paddle": negative_paddle_count},
        "paddle_mean_teds": sum(paddle_scores) / n_tables,
        "odl_mean_teds": sum(odl_scores) / n_tables,
        "mean_diff": sum(all_diffs) / n_tables,
        "ci95_lower": ci95_lower,
        "ci95_upper": ci95_upper,
        "boot_mean": sum(boot_means) / len(boot_means),
        "frac_tables_paddle_better": sum(1 for d in all_diffs if d > 0.0) / n_tables,
        "diagnostic_unclustered_ci95": unclustered_ci95,
        "verdict": verdict,
        "scope_if_met": "paddleocr_vl_table_regions_only__odl_unchanged_elsewhere",
    }


def audit_odl_comparison_artifact(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Audit an ODL/PaddleOCR-VL comparison artifact and flag void July 2026 instruments."""
    void_reasons: list[str] = []
    engines: list[str] = []
    table_teds_by_engine: dict[str, float | None] = {}

    if isinstance(payload.get("comparison_rows"), list):
        for row in payload["comparison_rows"]:
            if not isinstance(row, Mapping):
                continue
            eng = str(row.get("engine") or "")
            engines.append(eng)
            metrics = row.get("metrics") or {}
            tf = metrics.get("table_fidelity") if isinstance(metrics, Mapping) else None
            val = tf.get("value") if isinstance(tf, Mapping) else None
            n_val = tf.get("n") if isinstance(tf, Mapping) else None
            table_teds_by_engine[eng] = float(val) if _is_finite_number(val) else None
            if "paddle" in eng.lower() and _is_finite_number(val) and float(val) <= 0.06:
                void_reasons.append(
                    f"void_off_label_full_page_paddle_teds:{eng}={float(val):.6f}"
                )
            if isinstance(tf, Mapping) and n_val == 0:
                void_reasons.append(f"zero_table_denominator_n0:{eng}")
    elif isinstance(payload.get("original_metric_rows"), list):
        for key in ("original_metric_rows", "postprocessed_metric_rows"):
            for row in payload.get(key) or []:
                if not isinstance(row, Mapping):
                    continue
                if row.get("metric_family") == "table_fidelity":
                    eng = str(row.get("engine") or "")
                    engines.append(eng)
                    val = row.get("value")
                    table_teds_by_engine[eng] = float(val) if _is_finite_number(val) else None
                    if "paddle" in eng.lower() and _is_finite_number(val) and float(val) <= 0.06:
                        void_reasons.append(
                            f"void_off_label_full_page_paddle_teds:{eng}={float(val):.6f}"
                        )
                    if row.get("n") == 0:
                        void_reasons.append(f"zero_table_denominator_n0:{eng}")
    else:
        raise VerifierError("unrecognized ODL comparison artifact schema")

    gt_json = str(payload.get("gt_json") or "")
    if "omnidocbench_demo" in gt_json.lower():
        void_reasons.append("demo_subset_non_english_split")

    return {
        "engines": sorted(set(engines)),
        "table_teds_by_engine": table_teds_by_engine,
        "admissible_for_routing": len(void_reasons) == 0,
        "void_instrument_reasons": sorted(set(void_reasons)),
    }


def verify_pip02_paddle_stack_entry(
    *,
    v11_kernel_frozen: bool,
    autopilot_not_yet_relaunched: bool,
    stack_change_package_present: bool,
    operator_signature_present: bool,
    table_region_engine: str,
    non_table_region_engine: str,
) -> dict[str, Any]:
    """Check PIP02-PADDLE-STACK-ENTRY sequencing gates and routing-scope invariants."""
    blocking: list[str] = []
    if not v11_kernel_frozen:
        blocking.append("sequencing_gate:v11_production_kernel_freeze_required_first")
    if not autopilot_not_yet_relaunched:
        blocking.append("sequencing_gate:must_complete_before_autopilot_relaunch")
    if not stack_change_package_present:
        blocking.append("gate_INF83:stack_change_package_missing")
    if not operator_signature_present:
        blocking.append("gate_INF83:operator_signature_missing")
    scope_ok = (
        table_region_engine == "paddleocr_vl"
        and non_table_region_engine == "odl"
    )
    if not scope_ok:
        blocking.append(
            f"scope_violation:expected_table=paddleocr_vl,non_table=odl;got="
            f"{table_region_engine}/{non_table_region_engine}"
        )
    return {
        "schema": "pip02-paddle-stack-entry-audit/v1",
        "entry_ready": len(blocking) == 0,
        "blocking_reasons": blocking,
        "v11_kernel_frozen": v11_kernel_frozen,
        "autopilot_not_yet_relaunched": autopilot_not_yet_relaunched,
        "stack_change_package_present": stack_change_package_present,
        "operator_signature_present": operator_signature_present,
        "routing_scope_valid": scope_ok,
    }


def verify_aei_kb_breadcrumb_ab(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    production_index_unchanged: bool,
    noise_band: float = AEI_KB_K7_NOISE_BAND,
    expected_pool_size: int = AEI_KB_EXPECTED_POOL_SIZE,
    allow_custom_pool_size: bool = False,
) -> dict[str, Any]:
    """Evaluate AEI-KB-BREADCRUMB-AB stop rule (keep iff K7 r@10 > +2pt and in-doc >= 0)."""
    if production_index_unchanged is not True:
        raise VerifierError("production index must remain unchanged (production_index_unchanged=True)")
    if not allow_custom_pool_size and baseline.get("k7_pool_size") != expected_pool_size:
        raise VerifierError(
            f"K7 pool size must be {expected_pool_size}, got {baseline.get('k7_pool_size')!r}"
        )
    if candidate.get("k7_pool_size") != baseline.get("k7_pool_size"):
        raise VerifierError("baseline and candidate K7 pool sizes differ")

    required_keys = ("k7_recall_at_3", "k7_recall_at_5", "k7_recall_at_10", "indoc_recall_at_10")
    for label, rec in (("baseline", baseline), ("candidate", candidate)):
        for key in required_keys:
            if not _is_finite_number(rec.get(key)):
                raise VerifierError(f"{label} missing finite metric {key!r}")

    delta_r10 = float(candidate["k7_recall_at_10"]) - float(baseline["k7_recall_at_10"])
    delta_r3 = float(candidate["k7_recall_at_3"]) - float(baseline["k7_recall_at_3"])
    delta_r5 = float(candidate["k7_recall_at_5"]) - float(baseline["k7_recall_at_5"])
    delta_indoc = float(candidate["indoc_recall_at_10"]) - float(baseline["indoc_recall_at_10"])

    beats_noise = delta_r10 > float(noise_band)
    indoc_non_regression = delta_indoc >= 0.0
    decision = "KEEP" if (beats_noise and indoc_non_regression) else "DROP"
    if decision == "KEEP":
        reason = f"delta_k7_r10={delta_r10:.6f} > noise_band={noise_band:.6f} and indoc_delta={delta_indoc:.6f} >= 0"
    elif not indoc_non_regression:
        reason = f"in-document subset regressed: indoc_delta={delta_indoc:.6f} < 0"
    else:
        reason = f"within 2pt K7 noise band: delta_k7_r10={delta_r10:.6f} <= {noise_band:.6f}"

    return {
        "schema": "aei-kb-breadcrumb-ab-audit/v1",
        "decision": decision,
        "reason": reason,
        "production_index_unchanged": True,
        "k7_pool_size": baseline.get("k7_pool_size"),
        "delta_k7_recall_at_3": delta_r3,
        "delta_k7_recall_at_5": delta_r5,
        "delta_k7_recall_at_10": delta_r10,
        "delta_indoc_recall_at_10": delta_indoc,
        "beats_noise_band": beats_noise,
        "indoc_non_regression": indoc_non_regression,
    }


# ── Read-Only On-Disk Audits ─────────────────────────────────────────────────

def _verify_sha256_sidecar(sidecar_path: Path) -> dict[str, Any]:
    if not sidecar_path.is_file():
        return {"present": False, "verified": False, "checked_files": 0, "mismatches": ["missing"]}
    base_dir = sidecar_path.parent
    checked = 0
    mismatches: list[str] = []
    for raw_line in sidecar_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _SHA256_LINE_RE.match(line)
        if not match:
            mismatches.append(f"malformed_line:{line[:32]}")
            continue
        expected_hex, rel_name = match.groups()
        target = base_dir / rel_name
        if not target.is_file():
            mismatches.append(f"missing_file:{rel_name}")
            continue
        actual_hex = sha256_file(target)
        checked += 1
        if actual_hex != expected_hex:
            mismatches.append(f"sha_mismatch:{rel_name}")
    return {
        "present": True,
        "verified": checked > 0 and len(mismatches) == 0,
        "checked_files": checked,
        "mismatches": mismatches,
    }


def audit_ufh13_on_disk(
    research_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Read-only audit of frozen UFH-13 manifest, suite SHA, and pilot pool disjointness."""
    manifest_dir = research_root / "data/c26-campaign-20261130/thesis_ufh13_manifest"
    manifest_path = manifest_dir / "run_manifest.json"
    freeze_sidecar = manifest_dir / "FROZEN-AT-LAUNCH.sha256"
    suite_sidecar = manifest_dir / "suite_questions.sha256"
    receipt_path = research_root / "data/c26-campaign-20261130/TE3-TEPREA2-MANIFEST-FREEZE.json"
    pilot_pool_path = research_root / "data/ufh13-thesis/pilot_pool.json"
    suite_path = (
        research_root
        / "data/kernel-v8-candidate/quality-gate/run-20260725T204443Z-fullcontract-both-mode/questions.json"
    )

    out: dict[str, Any] = {
        "manifest_dir_present": manifest_dir.is_dir(),
        "freeze_sidecar": _verify_sha256_sidecar(freeze_sidecar),
        "suite_sidecar": _verify_sha256_sidecar(suite_sidecar),
    }
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rule = manifest.get("decision_rule_freeze") or {}
        confounds = manifest.get("confounds") or []
        prop6 = next(
            (c for c in confounds if isinstance(c, Mapping) and c.get("id") == UFH13_PROP6_ID),
            None,
        )
        out["manifest_audit"] = {
            "present": True,
            "run_id": manifest.get("run_id"),
            "manifest_schema": manifest.get("manifest_schema"),
            "suite_sha256_matches_frozen": manifest.get("suite_sha256") == UFH13_SUITE_SHA256,
            "op66_rule_intact": (
                rule.get("X") == UFH13_OP66_X
                and rule.get("Y") == UFH13_OP66_Y
                and rule.get("frozen_rule_modified") is False
            ),
            "prop6_confound_declared": (
                isinstance(prop6, Mapping)
                and prop6.get("q_store_newest_date") == UFH13_PRE_ARCHSWAP_Q_DATE
                and prop6.get("archswap_date") == UFH13_ARCHSWAP_DATE
            ),
            "v1_transport_deviation_recorded": (
                (manifest.get("transport") or {}).get("transport") == "v1"
                and (manifest.get("transport_deviation") or {}).get("deviation_from_prose") is True
            ),
            "a2_trigger_named": isinstance(manifest.get("a2_escalation_trigger"), Mapping),
            "manifest_sha256": sha256_file(manifest_path),
        }
    else:
        out["manifest_audit"] = {"present": False}

    if receipt_path.is_file():
        rcpt = json.loads(receipt_path.read_text(encoding="utf-8"))
        fb = rcpt.get("frozen_bundle") or {}
        out["te3_teprea2_receipt_audit"] = {
            "present": True,
            "schema": rcpt.get("schema"),
            "manifest_sha_matches_disk": (
                fb.get("manifest_sha256") == out["manifest_audit"].get("manifest_sha256")
            ),
        }
    else:
        out["te3_teprea2_receipt_audit"] = {"present": False}

    suite_items: list[dict[str, Any]] = []
    if suite_path.is_file():
        suite_sha = sha256_file(suite_path)
        s_data = json.loads(suite_path.read_text(encoding="utf-8")).get("suites") or {}
        for s_name in UFH13_SUITES:
            for row in s_data.get(s_name) or []:
                suite_items.append(row)
        out["frozen_suite_audit"] = {
            "present": True,
            "sha256_matches_frozen": suite_sha == UFH13_SUITE_SHA256,
            "total_items": len(suite_items),
        }
    else:
        out["frozen_suite_audit"] = {"present": False}

    if pilot_pool_path.is_file():
        pool_sha = sha256_file(pilot_pool_path)
        pool_raw = json.loads(pilot_pool_path.read_text(encoding="utf-8"))
        pool_items = list(pool_raw.get("items") or [])
        disjoint = (
            verify_pilot_pool_disjointness(pool_items, suite_items)
            if suite_items
            else {"disjoint": None, "pilot_item_count": len(pool_items)}
        )
        out["pilot_pool_audit"] = {
            "present": True,
            "sha256_matches_frozen": pool_sha == UFH13_PILOT_POOL_SHA256,
            **disjoint,
        }
    else:
        out["pilot_pool_audit"] = {"present": False}

    return out


def audit_kp_on_disk(
    *,
    research_root: Path = REPO_ROOT,
    epyc_root: Path = EPYC_ROOT,
) -> dict[str, Any]:
    """Read-only audit of PIP02 65-page durable artifacts, July void artifacts, and v11 gate."""
    pip02_dir = epyc_root / "artifacts/compute/pip02-r36-65page-20261108"
    teds_ci_dir = pip02_dir / "teds-ci"
    odl_tbl_path = teds_ci_dir / "odl-Lfinal_quick_match_table_per_table_TEDS.json"
    pad_tbl_path = teds_ci_dir / "paddle-Lfinal_quick_match_table_per_table_TEDS.json"
    ci_res_path = teds_ci_dir / "teds_ci_result.json"
    results_jsonl_path = pip02_dir / "results.jsonl"

    pip02_audit: dict[str, Any] = {
        "artifact_dir_present": pip02_dir.is_dir(),
        "teds_ci_sha256sums": _verify_sha256_sidecar(teds_ci_dir / "SHA256SUMS"),
    }
    if odl_tbl_path.is_file() and pad_tbl_path.is_file():
        odl_tbl = json.loads(odl_tbl_path.read_text(encoding="utf-8"))
        pad_tbl = json.loads(pad_tbl_path.read_text(encoding="utf-8"))
        recomputed = verify_pip02_paired_teds(odl_tbl, pad_tbl)
        recorded = (
            json.loads(ci_res_path.read_text(encoding="utf-8"))
            if ci_res_path.is_file()
            else {}
        )
        pip02_audit["paired_teds_recomputation"] = {
            "n_tables": recomputed["n_tables"],
            "n_pages": recomputed["n_pages"],
            "paddle_mean_teds": recomputed["paddle_mean_teds"],
            "odl_mean_teds": recomputed["odl_mean_teds"],
            "mean_diff": recomputed["mean_diff"],
            "ci95_lower": recomputed["ci95_lower"],
            "ci95_upper": recomputed["ci95_upper"],
            "diagnostic_unclustered_ci95": recomputed["diagnostic_unclustered_ci95"],
            "verdict": recomputed["verdict"],
            "recorded_verdict_matches": recorded.get("verdict") == recomputed["verdict"],
            "recorded_mean_diff_delta": (
                abs(float(recorded["mean_diff"]) - recomputed["mean_diff"])
                if _is_finite_number(recorded.get("mean_diff"))
                else None
            ),
            "recorded_ci95_lower": recorded.get("ci95_lower"),
            "recorded_ci95_upper": recorded.get("ci95_upper"),
        }
    if results_jsonl_path.is_file():
        lines = [ln for ln in results_jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        final_rec = json.loads(lines[-1]) if lines else {}
        pip02_audit["results_jsonl_final"] = {
            "present": True,
            "record_count": len(lines),
            "kind": final_rec.get("kind"),
            "verdict": final_rec.get("verdict"),
            "paired_pages": final_rec.get("paired_pages"),
            "pages_total": final_rec.get("pages_total"),
            "gt_tables": final_rec.get("gt_tables"),
        }

    # Audit July 2026 void off-label artifacts in research_root.
    july_cmp_path = (
        research_root
        / "data/odl_existing_comparison/paddleocr_vl_existing_20260718T035107Z/existing_comparison.json"
    )
    july_post_path = (
        research_root
        / "data/odl_paddleocr_vl_postprocess_rescore_20260717T211432Z/postprocess_rescore_summary.json"
    )
    july_audits: dict[str, Any] = {}
    for label, path in (("july_existing_comparison", july_cmp_path), ("july_postprocess_rescore", july_post_path)):
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            july_audits[label] = {
                "present": True,
                **audit_odl_comparison_artifact(data),
            }
        else:
            july_audits[label] = {"present": False}

    # Check v11 production kernel freeze status for PIP02-PADDLE-STACK-ENTRY.
    op_dir = epyc_root / "artifacts/operator"
    v11_freezes = sorted(p.name for p in op_dir.glob("ratify_v11_final_freeze_*.json")) if op_dir.is_dir() else []
    v10_freeze_present = (op_dir / "ratify_v10_final_freeze_20260922.json").is_file() if op_dir.is_dir() else False
    stack_entry_gate = verify_pip02_paddle_stack_entry(
        v11_kernel_frozen=bool(v11_freezes),
        autopilot_not_yet_relaunched=True,
        stack_change_package_present=False,
        operator_signature_present=False,
        table_region_engine="paddleocr_vl",
        non_table_region_engine="odl",
    )

    return {
        "pip02_65page_audit": pip02_audit,
        "july_void_instruments_audit": july_audits,
        "v11_freeze_artifacts_found": v11_freezes,
        "v10_freeze_present": v10_freeze_present,
        "pip02_paddle_stack_entry_gate": stack_entry_gate,
    }


# ── Synthetic Self-Test Suite ────────────────────────────────────────────────

def _build_synthetic_thesis_case(
    *,
    a0_correct_n: int,
    a1_correct_n: int,
    a2_correct_n: int,
    a0_cost: float = 10.0,
    a2_cost: float | None = 2.0,
    a2_hits_subset_of_a0: bool = True,
    n_mmlu: int = 40,
    n_gpqa: int = 40,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    n = n_mmlu + n_gpqa
    items: list[dict[str, Any]] = []
    for i in range(n_mmlu):
        items.append({"item_id": f"mmlu_pro_law_{i:04d}", "suite": "mmlu_pro", "expected": "A"})
    for i in range(n_gpqa):
        items.append({"item_id": f"gpqa_bio_{i:04d}", "suite": "gpqa", "expected": "B"})

    order = list(range(n))
    random.Random(17).shuffle(order)

    def _perm(count: int) -> list[int]:
        base = [1] * count + [0] * (n - count)
        return [base[j] for j in order]

    vec_a0 = _perm(a0_correct_n)
    vec_a1 = _perm(a1_correct_n)
    if a2_hits_subset_of_a0:
        vec_a2 = _perm(a2_correct_n)
    else:
        # Put A2 hits on items A1 missed first to ensure discordant pattern is distinct.
        vec_a2 = [1 if i < a2_correct_n else 0 for i in range(n)]

    correct_map = {"A0": vec_a0, "A1": vec_a1, "A2": vec_a2}
    records: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        for arm in UFH13_ARM_NAMES:
            ok = correct_map[arm][idx] == 1
            ans = f"ANSWER: {it['expected']}" if ok else "ANSWER: J"
            if arm == "A0":
                cds: float | None = a0_cost
                rds: float | None = a0_cost
            elif arm == "A1":
                cds = 0.0
                rds = 1.0
            else:
                cds = a2_cost
                rds = (a2_cost + 1.0) if a2_cost is not None else None
            records.append(
                {
                    "schema": UFH13_RECORD_SCHEMA,
                    "run_id": "ufh13-selftest",
                    "pilot": False,
                    "arm": arm,
                    "item_id": it["item_id"],
                    "status": "ok",
                    "answer_text": ans,
                    "finish_reason": "stop",
                    "served_role": UFH13_CONSULTANT_ROLE if arm == "A0" else "frontdoor",
                    "escalation_enabled": arm == "A2",
                    "escalation_disabled_reasons": [] if arm == "A2" else ["x_escalation_off"],
                    "consultant_device_seconds": cds,
                    "request_device_seconds": rds,
                    "cost_problems": [],
                }
            )
    return items, records


def run_self_test(
    *,
    research_root: Path = REPO_ROOT,
    epyc_root: Path = EPYC_ROOT,
) -> dict[str, Any]:
    """Run offline synthetic controls + read-only on-disk audits and return hygiene-clean JSON."""
    # 1. UFH-13 synthetic SUPPORTED control
    items_sup, rec_sup = _build_synthetic_thesis_case(
        a0_correct_n=64, a1_correct_n=24, a2_correct_n=60, a0_cost=10.0, a2_cost=2.5
    )
    res_sup = verify_thesis_paired_comparison(items_sup, rec_sup, resamples=1000)
    assert res_sup["verdict"] == "SUPPORTED"

    # 2. UFH-13 synthetic REFUTED (inferior to A1)
    items_inf, rec_inf = _build_synthetic_thesis_case(
        a0_correct_n=60, a1_correct_n=40, a2_correct_n=30, a0_cost=10.0, a2_cost=2.0
    )
    res_inf = verify_thesis_paired_comparison(items_inf, rec_inf, resamples=500)
    assert res_inf["verdict"] == "REFUTED"

    # 3. UFH-13 synthetic NO GAP
    items_ng, rec_ng = _build_synthetic_thesis_case(
        a0_correct_n=40, a1_correct_n=40, a2_correct_n=40, a0_cost=10.0, a2_cost=2.0
    )
    res_ng = verify_thesis_paired_comparison(items_ng, rec_ng, resamples=500)
    assert res_ng["verdict"] == "NO GAP"

    # 4. UFH-13 synthetic INCONCLUSIVE (unmeasured d)
    items_unc, rec_unc = _build_synthetic_thesis_case(
        a0_correct_n=64, a1_correct_n=24, a2_correct_n=60, a0_cost=10.0, a2_cost=None
    )
    res_unc = verify_thesis_paired_comparison(items_unc, rec_unc, resamples=500)
    assert res_unc["verdict"] == "INCONCLUSIVE" and res_unc["d"] is None

    # 4b. UFH-13 synthetic REFUTED (no better than random escalation: G_ci95[1] < d)
    items_rnd, rec_rnd = _build_synthetic_thesis_case(
        a0_correct_n=64, a1_correct_n=24, a2_correct_n=25, a0_cost=10.0, a2_cost=9.0
    )
    res_rnd = verify_thesis_paired_comparison(items_rnd, rec_rnd, resamples=500)
    assert res_rnd["verdict"] == "REFUTED"

    # 4c. UFH-13 synthetic INCONCLUSIVE (BOUNDED-NULL-1: G below X, d above Y, CI overlaps d)
    items_bn, rec_bn = _build_synthetic_thesis_case(
        a0_correct_n=64, a1_correct_n=24, a2_correct_n=48, a0_cost=10.0, a2_cost=6.0
    )
    res_bn = verify_thesis_paired_comparison(items_bn, rec_bn, resamples=500)
    assert res_bn["verdict"] == "INCONCLUSIVE" and res_bn["bounded_null_statement"] is not None

    # 5. ARCHSWAP-3b A-3 claim sample
    a3_sample = verify_a3_scout_claim_sample(
        {
            "scout_stage_observed": True,
            "window_start": "2026-12-01T19:00:00Z",
            "window_end": "2026-12-01T19:02:00Z",
            "claim_state": "held_by_frontdoor_scout",
            "concurrent_calls": 4,
            "contention_denied_count": 0,
            "http_503_count": 0,
        }
    )

    # 6. PIP02 synthetic page-clustered pass & margin fail controls
    odl_pass = {f"p{p:02d}.png_[{t}]": 0.25 for p in range(10) for t in range(4)}
    pad_pass = {f"p{p:02d}.png_[{t}]": 0.90 for p in range(10) for t in range(4)}
    pip02_pass = verify_pip02_paired_teds(odl_pass, pad_pass, resamples=1000)
    assert pip02_pass["verdict"] == "PADDLE_WINS"

    odl_fail = {f"p{p:02d}.png_[{t}]": 0.50 for p in range(10) for t in range(4)}
    pad_fail = {
        f"p{p:02d}.png_[{t}]": (0.95 if p < 6 else 0.30)
        for p in range(10)
        for t in range(4)
    }
    pip02_fail = verify_pip02_paired_teds(odl_fail, pad_fail, resamples=1000)
    assert pip02_fail["verdict"] == "NOT_ESTABLISHED"

    # 7. AEI-KB-BREADCRUMB-AB stop rule controls
    kb_base = {
        "k7_pool_size": 70,
        "k7_recall_at_3": 0.45,
        "k7_recall_at_5": 0.55,
        "k7_recall_at_10": 0.6167,
        "indoc_recall_at_10": 0.70,
    }
    kb_keep = verify_aei_kb_breadcrumb_ab(
        kb_base,
        {**kb_base, "k7_recall_at_10": 0.65, "indoc_recall_at_10": 0.72},
        production_index_unchanged=True,
    )
    kb_drop = verify_aei_kb_breadcrumb_ab(
        kb_base,
        {**kb_base, "k7_recall_at_10": 0.63, "indoc_recall_at_10": 0.71},
        production_index_unchanged=True,
    )
    assert kb_keep["decision"] == "KEEP" and kb_drop["decision"] == "DROP"

    # 8. On-disk read-only audits
    ufh13_disk = audit_ufh13_on_disk(research_root=research_root)
    kp_disk = audit_kp_on_disk(research_root=research_root, epyc_root=epyc_root)

    payload: dict[str, Any] = {
        "receipt_schema": "epyc.c26_campaign_receipt.v1",
        "verifier_version": SCHEMA_VERSION,
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "era": ERA_ID,
        "task_class": "non-inference",
        "live_llama_server_launched": False,
        "gpu_or_cpu_inference_executed": False,
        "gpu_touches": 0,
        "network_downloads_executed": False,
        "pushed": False,
        "handoff_sources": [
            "handoffs/active/thesis-experiment-orchestrator-vs-strongest-model.md",
            "handoffs/active/knowledge-pipelines.md",
        ],
        "box_ids": [
            "TE-pilot",
            "TE-5",
            "TE-6",
            "ARCHSWAP-3b",
            "PIP02-PADDLE-STACK-ENTRY",
            "AEI-KB-BREADCRUMB-AB",
        ],
        "synthetic_checks": {
            "ufh13_supported_verdict": res_sup["verdict"],
            "ufh13_supported_G": res_sup["G"],
            "ufh13_supported_d": res_sup["d"],
            "ufh13_supported_mcnemar_a2_vs_a1_p": res_sup["mcnemar"]["A2_vs_A1"]["exact_two_sided_p"],
            "ufh13_supported_ds_per_solved_a2": res_sup["cost_normalized"]["arms"]["A2"]["consultant_ds_per_solved_task"],
            "ufh13_refuted_inferior_verdict": res_inf["verdict"],
            "ufh13_refuted_random_verdict": res_rnd["verdict"],
            "ufh13_no_gap_verdict": res_ng["verdict"],
            "ufh13_unmeasured_d_verdict": res_unc["verdict"],
            "ufh13_bounded_null_verdict": res_bn["verdict"],
            "archswap3b_a3_summary": a3_sample["summary_label"],
            "pip02_clustered_pass_verdict": pip02_pass["verdict"],
            "pip02_clustered_fail_verdict": pip02_fail["verdict"],
            "aei_kb_keep_decision": kb_keep["decision"],
            "aei_kb_drop_decision": kb_drop["decision"],
            "all_synthetic_checks_passed": True,
        },
        "on_disk_audit": {
            "ufh13": ufh13_disk,
            "knowledge_pipelines": kp_disk,
        },
    }
    payload = sanitize_floats(payload, decimals=6)
    payload["hygiene"] = audit_json_hygiene(payload, max_decimals=6)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run synthetic + read-only on-disk audits")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--research-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--epyc-root", type=Path, default=EPYC_ROOT)
    args = parser.parse_args(argv)

    if not args.self_test:
        parser.error("specify --self-test")

    report = run_self_test(research_root=args.research_root, epyc_root=args.epyc_root)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if not report["hygiene"]["hygiene_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
