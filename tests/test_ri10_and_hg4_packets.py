"""Serial unit tests for RI-10 post-07-23 canary refresh and HG-4 escalation audit protocol."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3

import pytest

from scripts.analysis import hg4_escalation_audit_protocol as hg4
from scripts.analysis import ri10_canary_decision_refresh as ri10

RECEIPT_PATH = Path(
    "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/RI10-AND-HG4-DECISION-PACKETS.json"
)
ORCH_ROOT = Path("/mnt/raid0/llm/epyc-orchestrator")


def _write_progress_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


# ---------------------------------------------------------------------------
# PART 1: RI-10 Post-07-23 Canary Decision Refresh & Unified Acceptance
# ---------------------------------------------------------------------------


def test_ri10_cutoff_filtering_and_insufficient_hold(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs" / "progress"
    # Pre-07-23 records must be excluded completely
    _write_progress_jsonl(
        log_dir / "2026-07-22.jsonl",
        [
            {
                "timestamp": "2026-07-22T23:59:59+00:00",
                "event_type": "routing_decision",
                "task_id": "pre-1",
                "data": {
                    "routing": ["frontdoor"],
                    "factual_risk_band": "high",
                    "factual_risk_mode": "enforce",
                    "risk_gate_action": "enforced",
                },
            }
        ],
    )
    # Post-07-23 records: 3 high-risk with risk_control_disabled + 1 non-canary
    _write_progress_jsonl(
        log_dir / "2026-07-23.jsonl",
        [
            {
                "timestamp": "2026-07-23T06:00:00+00:00",
                "event_type": "routing_decision",
                "task_id": "t-1",
                "data": {
                    "routing": ["worker_vision"],
                    "factual_risk_band": "high",
                    "factual_risk_mode": "shadow",
                    "risk_gate_action": "not_enforced",
                    "risk_gate_reason": "risk_control_disabled",
                    "estimated_cost": 0.01,
                },
            },
            {
                "timestamp": "2026-07-23T06:01:00+00:00",
                "event_type": "task_completed",
                "task_id": "t-1",
                "outcome": "success",
                "outcome_details": "10.0s",
            },
            {
                "timestamp": "2026-07-23T06:02:00+00:00",
                "event_type": "routing_decision",
                "task_id": "t-2",
                "data": {
                    "routing": ["worker_general"],
                    "factual_risk_band": "high",
                    "factual_risk_mode": "enforce",
                    "risk_gate_action": "not_enforced",
                    "risk_gate_reason": "risk_control_disabled",
                    "estimated_cost": 0.002,
                },
            },
            {
                "timestamp": "2026-07-23T06:03:00+00:00",
                "event_type": "task_completed",
                "task_id": "t-2",
                "outcome": "success",
                "outcome_details": "5.0s",
            },
            {
                "timestamp": "2026-07-23T06:04:00+00:00",
                "event_type": "routing_decision",
                "task_id": "t-non-canary",
                "data": {
                    "routing": ["architect_general"],
                    "factual_risk_band": "high",
                    "factual_risk_mode": "shadow",
                },
            },
        ],
    )

    audit = ri10.audit_post_cutoff_progress_logs(log_dir)
    assert audit["routing_decision_total"] == 3
    assert audit["high_risk_canary_cohort"]["total_samples"] == 2
    assert audit["high_risk_canary_cohort"]["arms"]["enforce"]["rows"] == 1
    assert audit["high_risk_canary_cohort"]["arms"]["shadow"]["rows"] == 1
    assert audit["high_risk_canary_cohort"]["arms"]["enforce"]["risk_gate_enforced_count"] == 0

    contract = ri10.evaluate_unified_acceptance(audit)
    assert contract["disposition"] == ri10.DISPOSITION_INSUFFICIENT_HOLD
    assert contract["eg2_reembed_invalidation"]["flag_id"] == "RTG-EG2-1"
    assert contract["eg2_reembed_invalidation"]["invalidation_applies"] is True
    assert set(contract["signals_covered"]) == {"RI-10", "URE-1 (b0e5d8d1)", "RI-15 (EV-CONF-2)"}


def test_ri10_unified_contract_hold_shadow_and_expand_branches() -> None:
    # Build synthetic sufficient cohort (25 enforce + 25 shadow = 50)
    progress_audit = {
        "ure_telemetry_rows": 60,
        "generation_logprob_rows": 60,
        "high_risk_canary_cohort": {
            "total_samples": 50,
            "arms": {
                "enforce": {
                    "rows": 25,
                    "risk_gate_enforced_count": 25,
                    "latency_p95_s": 10.5,
                    "quality_count": 25,
                    "quality_mean": 0.72,
                },
                "shadow": {
                    "rows": 25,
                    "risk_gate_enforced_count": 0,
                    "latency_p95_s": 10.0,
                    "quality_count": 25,
                    "quality_mean": 0.64,
                },
            },
            "comparison": {
                "latency_p95_ratio_enforce_over_shadow": 1.05,
                "estimated_cost_mean_ratio_enforce_over_shadow": 1.02,
                "escalation_task_rate_ratio_enforce_over_shadow": 1.08,
                "plan_review_task_rate_ratio_enforce_over_shadow": 1.10,
            },
        },
    }

    # Case 1: Missing live URE-1 / RI-15 -> HOLD_SHADOW (3-signal unified contract blocks uncoordinated pass)
    hold_res = ri10.evaluate_unified_acceptance(progress_audit)
    assert hold_res["disposition"] == ri10.DISPOSITION_HOLD_SHADOW

    # Case 2: All 3 signals clear -> EXPAND_FRONTDOOR_100 (provisional pre-EG2 if eg2_reembed_completed=False)
    expand_res = ri10.evaluate_unified_acceptance(
        progress_audit,
        ure_evidence={
            "live_window": {
                "rows": 60,
                "calibrated_ece_10bin": 0.04,
                "abstention_precision_lift": 0.05,
                "p95_latency_ratio": 1.01,
            }
        },
        ri15_evidence={
            "paired_rows": 60,
            "joint_lift_over_spec_off_logprob": 0.03,
        },
        eg2_reembed_completed=False,
    )
    assert expand_res["disposition"] == ri10.DISPOSITION_EXPAND_FRONTDOOR_100
    assert expand_res["eg2_reembed_invalidation"]["invalidation_applies"] is True

    # Case 3: Latency regression > 10% -> HOLD_SHADOW even when URE-1 and RI-15 pass
    regressed = json.loads(json.dumps(progress_audit))
    regressed["high_risk_canary_cohort"]["comparison"]["latency_p95_ratio_enforce_over_shadow"] = 1.18
    lat_hold = ri10.evaluate_unified_acceptance(
        regressed,
        ure_evidence={
            "live_window": {
                "rows": 60,
                "calibrated_ece_10bin": 0.04,
                "abstention_precision_lift": 0.05,
                "p95_latency_ratio": 1.01,
            }
        },
        ri15_evidence={"paired_rows": 60, "joint_lift_over_spec_off_logprob": 0.03},
        eg2_reembed_completed=True,
    )
    assert lat_hold["disposition"] == ri10.DISPOSITION_HOLD_SHADOW
    assert lat_hold["eg2_reembed_invalidation"]["invalidation_applies"] is False


def test_ri10_live_orch_logs_audit_honest_counts() -> None:
    if not ORCH_ROOT.exists():
        pytest.skip("epyc-orchestrator directory not present")
    pkt = ri10.generate_ri10_refresh_packet(orch_root=ORCH_ROOT)
    audit = pkt["post0723_progress_audit"]
    assert audit["routing_decision_total"] == 11399
    hr = audit["high_risk_canary_cohort"]
    assert hr["total_samples"] == 3
    assert hr["arms"]["enforce"]["rows"] == 1
    assert hr["arms"]["shadow"]["rows"] == 2
    assert hr["arms"]["enforce"]["risk_gate_enforced_count"] == 0
    assert hr["arms"]["enforce"]["quality_count"] == 0
    assert hr["arms"]["shadow"]["quality_count"] == 0
    assert audit["ure_telemetry_rows"] == 0
    assert audit["generation_logprob_rows"] == 0
    assert (
        pkt["unified_acceptance_contract"]["disposition"]
        == ri10.DISPOSITION_INSUFFICIENT_HOLD
    )
    assert pkt["retained_post0723_stores"]["serving_calls_jsonl"]["factual_risk_or_ure_mentions"] == 0
    assert pkt["retained_post0723_stores"]["usage_provenance_jsonl"]["factual_risk_or_ure_mentions"] == 0


# ---------------------------------------------------------------------------
# PART 2: HG-4 Escalation-Precision Human-Audit Protocol & Power Calculator
# ---------------------------------------------------------------------------


def test_hg4_wilson_and_clopper_pearson_exact_properties() -> None:
    # Boundary k=0 and k=n
    cp0 = hg4.clopper_pearson_interval(0, 20)
    assert cp0[0] == 0.0
    assert 0.10 < cp0[1] < 0.20

    cpn = hg4.clopper_pearson_interval(20, 20)
    assert 0.80 < cpn[0] < 0.90
    assert cpn[1] == 1.0

    w0 = hg4.wilson_interval(0, 20)
    assert w0[0] == 0.0
    assert w0[1] > 0.0

    # Clopper-Pearson is conservatively at least as wide as Wilson for interior k=13, n=20
    w_lo, w_hi = hg4.wilson_interval(13, 20)
    cp_lo, cp_hi = hg4.clopper_pearson_interval(13, 20)
    assert hg4.interval_half_width(cp_lo, cp_hi) >= hg4.interval_half_width(w_lo, w_hi)

    # FPC strictly shrinks half-width when n < N, and gives 0 at n == N
    hw = hg4.interval_half_width(cp_lo, cp_hi)
    fpc_hw = hg4.finite_population_adjusted_half_width(hw, 20, 200)
    assert 0.0 < fpc_hw < hw
    assert hg4.finite_population_adjusted_half_width(hw, 200, 200) == 0.0


def test_hg4_required_sample_size_and_stratification() -> None:
    n_cp = hg4.required_sample_size(0.10, p=0.65, method="clopper_pearson")
    lo, hi = hg4.clopper_pearson_interval(round(0.65 * n_cp), n_cp)
    assert hg4.interval_half_width(lo, hi) <= 0.10
    lo_prev, hi_prev = hg4.clopper_pearson_interval(round(0.65 * (n_cp - 1)), n_cp - 1)
    assert hg4.interval_half_width(lo_prev, hi_prev) > 0.10

    n_w = hg4.required_sample_size(0.10, p=0.65, method="wilson")
    assert n_w <= n_cp

    # Stratified allocation sums cleanly to total_sample_n
    for total in (10, 20, 40, 80, 160):
        alloc = hg4.allocate_stratified_counts(total)
        assert sum(row["n"] for row in alloc) == total
        assert len(alloc) == 3


def test_hg4_breaker_power_and_decision_package() -> None:
    p20 = hg4.circuit_breaker_power(20, pinned_fpr=0.02, alternative_fpr=0.10)["power"]
    p80 = hg4.circuit_breaker_power(80, pinned_fpr=0.02, alternative_fpr=0.10)["power"]
    p160 = hg4.circuit_breaker_power(160, pinned_fpr=0.02, alternative_fpr=0.10)["power"]
    assert 0.0 < p20 < p80 < p160 <= 1.0
    assert p80 >= 0.85

    # Read-only package generation on synthetic minimal orch_root
    pkg = hg4.build_hg4_decision_package(orch_root=ORCH_ROOT if ORCH_ROOT.exists() else Path("/nonexistent"))
    assert set(pkg["sampling_cadence_grid_nominal"].keys()) == {"5pct", "10pct", "20pct"}
    for rate_key in ("5pct", "10pct", "20pct"):
        assert set(pkg["sampling_cadence_grid_nominal"][rate_key].keys()) == {"weekly", "biweekly"}

    odp = pkg["operator_decision_package"]
    assert odp["recommended_option_id"] == "OPTION_B_BALANCED_10PCT_WEEKLY"
    assert len(odp["options"]) == 3
    assert sum(1 for o in odp["options"] if o["recommended"]) == 1
    opt_a, opt_b, opt_c = odp["options"]
    assert opt_a["operator_time_budget_weekly_minutes"] < opt_b["operator_time_budget_weekly_minutes"]
    assert opt_b["operator_time_budget_weekly_minutes"] < opt_c["operator_time_budget_weekly_minutes"]


def test_hg4_read_only_sqlite_helper(tmp_path: Path) -> None:
    db = tmp_path / "data" / "trace" / "review_ledger.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE review_ledger (decision TEXT)")
    conn.executemany("INSERT INTO review_ledger VALUES (?)", [("approve",), ("drop",), ("drop",)])
    conn.commit()
    conn.close()

    res = hg4.read_empirical_review_escalation_baseline(tmp_path)
    assert res["review_ledger_sqlite"]["rows"] == 3
    assert res["review_ledger_sqlite"]["decisions"] == {"approve": 1, "drop": 2}


def test_durable_receipt_hygiene_if_present() -> None:
    if not RECEIPT_PATH.exists():
        pytest.skip("Receipt not yet generated")
    raw = RECEIPT_PATH.read_text(encoding="utf-8")
    assert "/tmp/" not in raw
    assert not re.search(r"(?<![A-Za-z0-9_])\d{12,19}(?![A-Za-z0-9_])", raw)
    data = json.loads(raw)
    assert data["ri10_refresh"]["unified_acceptance_contract"]["disposition"] == (
        ri10.DISPOSITION_INSUFFICIENT_HOLD
    )
    assert data["hg4_audit_protocol"]["operator_decision_package"]["recommended_option_id"] == (
        "OPTION_B_BALANCED_10PCT_WEEKLY"
    )
