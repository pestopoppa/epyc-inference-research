"""Offline unit tests for UFH-13 & Knowledge-Pipelines contract/statistical verifier.

Zero inference, zero live server calls, zero network calls.
Covers every OP-66 decision rule branch, McNemar exact + chi2 math, cost-normalized
efficiency metrics, equal-hardware fairness invariants, ARCHSWAP-3b A-3 claim sample,
PIP02 page-clustered paired bootstrap TEDS contract, void-instrument refusal,
PIP02-PADDLE-STACK-ENTRY sequencing gates, AEI-KB-BREADCRUMB-AB stop rule, on-disk
read-only audits, and receipt JSON hygiene.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

from scripts.benchmark import thesis_and_kp_offline_verifier as v  # noqa: E402


def _make_manifest(items: list[dict[str, object]], *, run_id: str = "ufh13-test") -> dict[str, object]:
    return {
        "manifest_schema": v.UFH13_MANIFEST_SCHEMA,
        "run_id": run_id,
        "pilot": False,
        "suite_sha256": v.UFH13_SUITE_SHA256,
        "generation": dict(v.UFH13_GENERATION),
        "decision_rule_freeze": {
            "X": v.UFH13_OP66_X,
            "Y": v.UFH13_OP66_Y,
            "bootstrap_resamples": v.UFH13_BOOT_RESAMPLES,
            "bootstrap_seed": v.UFH13_BOOT_SEED,
            "frozen_rule_modified": False,
        },
        "arms": {
            "A0": {"body_keys": {"x_force_role": v.UFH13_CONSULTANT_ROLE, "x_escalation": "off"}},
            "A1": {"body_keys": {"x_escalation": "off"}},
            "A2": {"body_keys": {"x_escalation": v.UFH13_CONSULTANT_ROLE}},
        },
        "transport": {"transport": "v1"},
        "transport_deviation": {"chosen_transport": "v1", "deviation_from_prose": True},
        "confounds": [{"id": v.UFH13_PROP6_ID, "status": "declared_confound"}],
        "a2_escalation_trigger": {"arm": "A2", "trigger_name": "quality_escalation"},
        "items": [it["item_id"] for it in items],
    }


# ── Part A: UFH-13 McNemar, Cost-Normalized, OP-66, and Fairness Tests ───────

def test_paired_mcnemar_exact_and_edge_cases() -> None:
    # 24 discordant pairs: 20 A-only, 4 B-only, 10 both right, 6 both wrong -> n=40.
    vec_a = [1] * 10 + [1] * 20 + [0] * 4 + [0] * 6
    vec_b = [1] * 10 + [0] * 20 + [1] * 4 + [0] * 6
    res = v.paired_mcnemar(vec_a, vec_b, label_a="A2", label_b="A1")
    expected_p = min(
        1.0,
        2.0 * sum(math.comb(24, i) for i in range(5)) * (0.5 ** 24),
    )
    assert res["discordant_total"] == 24
    assert res["a_only_correct"] == 20
    assert res["b_only_correct"] == 4
    assert math.isclose(res["exact_two_sided_p"], expected_p, rel_tol=1e-9)
    assert res["significant_at_0_05"] is True
    assert math.isclose(res["chi2_continuity_corrected"], ((16 - 1) ** 2) / 24.0)

    # Zero discordant pairs -> p=1.0, chi2=0.0
    ident = [1, 0, 1, 0]
    res_zero = v.paired_mcnemar(ident, ident)
    assert res_zero["exact_two_sided_p"] == 1.0
    assert res_zero["chi2_uncorrected"] == 0.0
    assert res_zero["significant_at_0_05"] is False

    # Large discordant count (>250) stays finite in log-space without OverflowError.
    big_a = [1] * 220 + [0] * 40
    big_b = [0] * 220 + [1] * 40
    res_big = v.paired_mcnemar(big_a, big_b)
    assert 0.0 <= res_big["exact_two_sided_p"] < 1e-6


def test_ufh13_all_op66_verdict_branches_and_cost_metrics() -> None:
    # 1. SUPPORTED: G=0.90 >= 0.75, d=0.25 <= 0.50, G_ci95[0] > d
    items, recs = v._build_synthetic_thesis_case(
        a0_correct_n=64, a1_correct_n=24, a2_correct_n=60, a0_cost=10.0, a2_cost=2.5
    )
    manifest = _make_manifest(items, run_id="ufh13-selftest")
    out = v.verify_thesis_paired_comparison(items, recs, manifest=manifest, resamples=1000)
    assert out["verdict"] == "SUPPORTED"
    assert math.isclose(out["G"], 0.90)
    assert math.isclose(out["d"], 0.25)
    assert out["G_ci95"][0] > out["d"]
    assert math.isclose(out["efficiency_ratio_G_over_d"], 3.6)
    assert math.isclose(out["cost_normalized"]["arms"]["A2"]["consultant_ds_per_solved_task"], 200.0 / 60.0)
    assert math.isclose(out["cost_normalized"]["consultant_ds_per_net_recovered_task"], 200.0 / 36.0)
    assert out["mcnemar"]["A2_vs_A1"]["significant_at_0_05"] is True

    # 2. REFUTED (A2 inferior to A1: Q_A2 - Q_A1 < -1/n)
    items_inf, recs_inf = v._build_synthetic_thesis_case(
        a0_correct_n=60, a1_correct_n=40, a2_correct_n=30, a0_cost=10.0, a2_cost=2.0
    )
    out_inf = v.verify_thesis_paired_comparison(items_inf, recs_inf, resamples=500)
    assert out_inf["verdict"] == "REFUTED"
    assert "inferior" in out_inf["reasons"][0]

    # 3. NO GAP (gap_ci95 includes 0.0)
    items_ng, recs_ng = v._build_synthetic_thesis_case(
        a0_correct_n=40, a1_correct_n=40, a2_correct_n=40, a0_cost=10.0, a2_cost=2.0
    )
    out_ng = v.verify_thesis_paired_comparison(items_ng, recs_ng, resamples=500)
    assert out_ng["verdict"] == "NO GAP"
    assert out_ng["G"] is None

    # 4. INCONCLUSIVE (missing consultant_device_seconds -> fail closed, never zero-imputed)
    items_unc, recs_unc = v._build_synthetic_thesis_case(
        a0_correct_n=64, a1_correct_n=24, a2_correct_n=60, a0_cost=10.0, a2_cost=None
    )
    out_unc = v.verify_thesis_paired_comparison(items_unc, recs_unc, resamples=500)
    assert out_unc["verdict"] == "INCONCLUSIVE"
    assert out_unc["d"] is None
    assert out_unc["cost_normalized"]["arms"]["A2"]["consultant_ds_per_solved_task"] is None

    # 5. REFUTED (G upper bound < d: no better than random escalation)
    items_rnd, recs_rnd = v._build_synthetic_thesis_case(
        a0_correct_n=64, a1_correct_n=24, a2_correct_n=25, a0_cost=10.0, a2_cost=9.0
    )
    out_rnd = v.verify_thesis_paired_comparison(items_rnd, recs_rnd, resamples=500)
    assert out_rnd["verdict"] == "REFUTED"
    assert out_rnd["G_ci95"][1] < out_rnd["d"]

    # 6. INCONCLUSIVE (BOUNDED-NULL-1)
    items_bn, recs_bn = v._build_synthetic_thesis_case(
        a0_correct_n=64, a1_correct_n=24, a2_correct_n=48, a0_cost=10.0, a2_cost=6.0
    )
    out_bn = v.verify_thesis_paired_comparison(items_bn, recs_bn, resamples=500)
    assert out_bn["verdict"] == "INCONCLUSIVE"
    assert out_bn["bounded_null_statement"] is not None


def test_ufh13_fairness_fail_closed_controls() -> None:
    items, recs = v._build_synthetic_thesis_case(
        a0_correct_n=30, a1_correct_n=10, a2_correct_n=25, n_mmlu=20, n_gpqa=20
    )
    manifest = _make_manifest(items, run_id="ufh13-selftest")

    # Non-interleaved arm-by-arm sweep must fail closed.
    sweep_recs = sorted(recs, key=lambda r: str(r["arm"]))
    with pytest.raises(v.VerifierError, match="non_interleaved_arm_sweep_detected"):
        v.verify_thesis_paired_comparison(items, sweep_recs, resamples=100)

    # flag_off on any record must fail closed.
    flag_off = [dict(r) for r in recs]
    flag_off[0]["escalation_disabled_reasons"] = ["flag_off"]
    with pytest.raises(v.VerifierError, match="v1_escalation_flag_off"):
        v.verify_thesis_paired_comparison(items, flag_off, resamples=100)

    # A0 served by wrong role must fail closed.
    wrong_a0 = [dict(r) for r in recs]
    wrong_a0[0]["served_role"] = "frontdoor"
    with pytest.raises(v.VerifierError, match="a0_consultant_role_violation"):
        v.verify_thesis_paired_comparison(items, wrong_a0, resamples=100)

    # Truncated record (finish_reason == "length") fails closed unless waived.
    trunc = [dict(r) for r in recs]
    trunc[2]["finish_reason"] = "length"
    with pytest.raises(v.VerifierError, match="truncated_records"):
        v.verify_thesis_paired_comparison(items, trunc, resamples=100)
    waived = v.verify_thesis_paired_comparison(items, trunc, resamples=100, allow_truncation=True)
    assert waived["fairness"]["truncated_rows"] == 1
    assert any("truncated_records" in w for w in waived["fairness"]["warnings"])

    # Pilot row in scored run fails closed.
    pilot_leak = list(recs) + [{**recs[0], "pilot": True}]
    with pytest.raises(v.VerifierError, match="pilot_rows_in_scored_run"):
        v.verify_thesis_paired_comparison(items, pilot_leak, resamples=100)

    # Tampered OP-66 rule or missing Prop. 6 confound in manifest fails closed.
    bad_manifest = json.loads(json.dumps(manifest))
    bad_manifest["decision_rule_freeze"]["X"] = 0.5
    bad_manifest["confounds"] = []
    with pytest.raises(v.VerifierError, match="op66_decision_rule_freeze_violated"):
        v.verify_thesis_paired_comparison(items, recs, manifest=bad_manifest, resamples=100)


def test_archswap3b_and_pilot_pool_disjointness() -> None:
    clean = v.verify_a3_scout_claim_sample(
        {
            "scout_stage_observed": True,
            "window_start": "2026-12-01T18:00:00Z",
            "window_end": "2026-12-01T18:03:00Z",
            "claim_state": "held_by_frontdoor_scout",
            "concurrent_calls": 5,
            "contention_denied_count": 0,
            "http_503_count": 0,
        }
    )
    assert clean["denial_rate"] == 0.0
    assert clean["summary_label"] == "no denials"

    with_denials = v.verify_a3_scout_claim_sample(
        {
            "scout_stage_observed": True,
            "window_start": "2026-12-01T18:00:00Z",
            "window_end": "2026-12-01T18:03:00Z",
            "claim_state": "held_by_frontdoor_scout",
            "concurrent_calls": 10,
            "contention_denied_count": 1,
            "http_503_count": 1,
        }
    )
    assert math.isclose(with_denials["denial_rate"], 0.2)

    with pytest.raises(v.VerifierError, match="scout_stage_not_observed"):
        v.verify_a3_scout_claim_sample({"scout_stage_observed": False})

    # Pilot disjointness check rejects overlapping prompt hash even under a different ID.
    suite = [{"id": "s1", "prompt": "What is 2+2?"}]
    pilot_bad = [{"id": "p1", "prompt": "What is 2+2?"}]
    with pytest.raises(v.VerifierError, match="pilot pool overlaps frozen suite"):
        v.verify_pilot_pool_disjointness(pilot_bad, suite)


# ── Part B: Knowledge Pipelines / PIP02 / AEI-KB Tests ───────────────────────

def test_pip02_page_clustered_bootstrap_and_fail_closed_controls() -> None:
    # 10 pages, 4 tables/page; strong positive effect everywhere -> PADDLE_WINS
    odl = {f"pg{p:02d}.png_[{t}]": {"TEDS": 0.25} for p in range(10) for t in range(4)}
    pad = {f"pg{p:02d}.png_[{t}]": {"TEDS": 0.90} for p in range(10) for t in range(4)}
    res_win = v.verify_pip02_paired_teds(odl, pad, resamples=1000)
    assert res_win["verdict"] == "PADDLE_WINS"
    assert res_win["n_pages"] == 10
    assert res_win["n_tables"] == 40
    assert res_win["ci95_lower"] > 0.20

    # Clustered vs unclustered divergence: 6 pages gain +0.45, 4 pages lose -0.20 ->
    # page-clustered CI95 lower bound drops below 0.20 (NOT_ESTABLISHED) even though mean_diff=0.19/close.
    odl_mix = {f"pg{p:02d}.png_[{t}]": 0.50 for p in range(10) for t in range(6)}
    pad_mix = {f"pg{p:02d}.png_[{t}]": (0.95 if p < 7 else 0.20) for p in range(10) for t in range(6)}
    res_mix = v.verify_pip02_paired_teds(odl_mix, pad_mix, resamples=1000)
    assert res_mix["mean_diff"] > 0.20
    assert res_mix["ci95_lower"] < 0.20
    assert res_mix["verdict"] == "NOT_ESTABLISHED"
    assert res_mix["diagnostic_unclustered_ci95"][0] > res_mix["ci95_lower"]

    # Mismatched key sets fail closed.
    with pytest.raises(v.VerifierError, match="table key sets differ"):
        v.verify_pip02_paired_teds({"a_[0]": 0.5}, {"b_[0]": 0.9})

    # Non-gate-eligible / partial population fails closed.
    with pytest.raises(v.VerifierError, match="full_population_defined=False"):
        v.verify_pip02_paired_teds(
            odl,
            pad,
            coverage_meta={"full_population_defined": False, "gate_eligible": False},
        )

    # Strict non-negative TEDS mode rejects negative OmniDocBench values, while default allows [-1, 1].
    with pytest.raises(v.VerifierError, match="out-of-range TEDS score"):
        v.verify_pip02_paired_teds({"a_[0]": -0.05}, {"a_[0]": 0.9}, allow_negative_teds=False)
    neg_ok = v.verify_pip02_paired_teds({"a_[0]": -0.05}, {"a_[0]": 0.9}, resamples=20)
    assert neg_ok["negative_teds_counts"] == {"odl": 1, "paddle": 0}


def test_pip02_stack_entry_and_void_instrument_and_aei_kb() -> None:
    blocked = v.verify_pip02_paddle_stack_entry(
        v11_kernel_frozen=False,
        autopilot_not_yet_relaunched=True,
        stack_change_package_present=False,
        operator_signature_present=False,
        table_region_engine="paddleocr_vl",
        non_table_region_engine="odl",
    )
    assert blocked["entry_ready"] is False
    assert "sequencing_gate:v11_production_kernel_freeze_required_first" in blocked["blocking_reasons"]

    bad_scope = v.verify_pip02_paddle_stack_entry(
        v11_kernel_frozen=True,
        autopilot_not_yet_relaunched=True,
        stack_change_package_present=True,
        operator_signature_present=True,
        table_region_engine="paddleocr_vl",
        non_table_region_engine="paddleocr_vl",
    )
    assert bad_scope["entry_ready"] is False
    assert bad_scope["routing_scope_valid"] is False

    ready = v.verify_pip02_paddle_stack_entry(
        v11_kernel_frozen=True,
        autopilot_not_yet_relaunched=True,
        stack_change_package_present=True,
        operator_signature_present=True,
        table_region_engine="paddleocr_vl",
        non_table_region_engine="odl",
    )
    assert ready["entry_ready"] is True

    # Void July 2026 artifact rejection
    void_audit = v.audit_odl_comparison_artifact(
        {
            "gt_json": "/data/omnidocbench_demo/OmniDocBench_demo.json",
            "comparison_rows": [
                {"engine": "paddleocr_vl_default", "metrics": {"table_fidelity": {"value": 0.0, "n": 0}}}
            ],
        }
    )
    assert void_audit["admissible_for_routing"] is False

    # AEI-KB-BREADCRUMB-AB stop rule
    base = {
        "k7_pool_size": 70,
        "k7_recall_at_3": 0.45,
        "k7_recall_at_5": 0.55,
        "k7_recall_at_10": 0.6167,
        "indoc_recall_at_10": 0.70,
    }
    assert v.verify_aei_kb_breadcrumb_ab(
        base, {**base, "k7_recall_at_10": 0.65}, production_index_unchanged=True
    )["decision"] == "KEEP"
    assert v.verify_aei_kb_breadcrumb_ab(
        base, {**base, "k7_recall_at_10": 0.635}, production_index_unchanged=True
    )["decision"] == "DROP"
    assert v.verify_aei_kb_breadcrumb_ab(
        base, {**base, "k7_recall_at_10": 0.68, "indoc_recall_at_10": 0.69}, production_index_unchanged=True
    )["decision"] == "DROP"
    with pytest.raises(v.VerifierError, match="production index must remain unchanged"):
        v.verify_aei_kb_breadcrumb_ab(base, base, production_index_unchanged=False)


# ── Part C: On-Disk Read-Only Audit & --self-test CLI Hygiene ────────────────

def test_self_test_cli_and_on_disk_audits_and_hygiene() -> None:
    proc = subprocess.run(
        [sys.executable, str(WORKTREE_ROOT / "scripts/benchmark/thesis_and_kp_offline_verifier.py"), "--self-test"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["pushed"] is False
    assert payload["live_llama_server_launched"] is False
    assert payload["gpu_or_cpu_inference_executed"] is False
    assert payload["hygiene"]["hygiene_passed"] is True
    assert payload["hygiene"]["tmp_path_count"] == 0
    assert payload["hygiene"]["long_digit_token_count"] == 0
    assert payload["hygiene"]["excess_decimal_count"] == 0
    assert payload["hygiene"]["belief_tag_count"] == 0

    ufh = payload["on_disk_audit"]["ufh13"]
    assert ufh["manifest_audit"]["suite_sha256_matches_frozen"] is True
    assert ufh["manifest_audit"]["op66_rule_intact"] is True
    assert ufh["manifest_audit"]["prop6_confound_declared"] is True
    assert ufh["freeze_sidecar"]["verified"] is True
    assert ufh["suite_sidecar"]["verified"] is True
    assert ufh["pilot_pool_audit"]["disjoint"] is True

    kp = payload["on_disk_audit"]["knowledge_pipelines"]
    assert kp["pip02_65page_audit"]["teds_ci_sha256sums"]["verified"] is True
    assert kp["pip02_65page_audit"]["paired_teds_recomputation"]["verdict"] == "PADDLE_WINS"
    assert kp["pip02_65page_audit"]["paired_teds_recomputation"]["recorded_verdict_matches"] is True
    assert kp["pip02_paddle_stack_entry_gate"]["entry_ready"] is False
    assert kp["july_void_instruments_audit"]["july_existing_comparison"]["admissible_for_routing"] is False
    assert kp["july_void_instruments_audit"]["july_postprocess_rescore"]["admissible_for_routing"] is False
