"""Unit and CLI hygiene tests for EV-14a & EV-14b/14b' resolution band gate."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import pytest

_BENCH_DIR = Path(__file__).resolve().parents[1] / "scripts" / "benchmark"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import ev14_resolution_band_gate as mod  # noqa: E402


def test_mad_wilson_bootstrap_and_quantum_math():
    vals = [1.0, 1.5, 2.0, 2.0, 2.5, 3.0]
    med, raw_mad, sigma_mad = mod.compute_mad(vals)
    assert math.isclose(med, 2.0, rel_tol=1e-12)
    assert math.isclose(raw_mad, 0.5, rel_tol=1e-12)
    assert math.isclose(sigma_mad, 0.5 * 1.4826, rel_tol=1e-12)

    # Wilson SE floor remains strictly positive even at p=1.0 and p=0.0 boundary saturation
    w_mid = mod.compute_wilson_se_floor(1.5, 5)
    w_sat = mod.compute_wilson_se_floor(3.0, 5)
    w_zero = mod.compute_wilson_se_floor(0.0, 5)
    assert w_mid > w_sat > 0.0
    assert math.isclose(w_sat, w_zero, rel_tol=1e-12)

    # Sample-size threshold follows 3.0 / k_q floored at 0.1, or 0.2 when k_q unknown
    assert math.isclose(mod.compute_sample_size_threshold(2), 1.5, rel_tol=1e-12)
    assert math.isclose(mod.compute_sample_size_threshold(50), 0.1, rel_tol=1e-12)
    assert math.isclose(mod.compute_sample_size_threshold(None), 0.2, rel_tol=1e-12)

    # Bootstrap determinism
    b1 = mod.compute_bootstrap_floors(vals, n_boot=300, seed=99)
    b2 = mod.compute_bootstrap_floors(vals, n_boot=300, seed=99)
    assert b1 == b2
    assert b1["bootstrap_se_floor"] > 0.0
    assert b1["bootstrap_mean_ci_95"][0] <= 2.0 <= b1["bootstrap_mean_ci_95"][1]


def test_mad_collapse_protected_by_floors():
    # 8/10 repeats at 3.0, 2/10 at 1.5 on a 2-question suite -> MAD collapses to 0.0
    band = mod.compute_suite_resolution_band(
        "agentic", [3.0] * 8 + [1.5] * 2, [2] * 10, n_boot=300, seed=7
    )
    assert band.n_runs == 10
    assert band.support_status == mod.SuiteSupportStatus.SUFFICIENT
    assert band.sufficient_for_band is True
    assert band.mad == 0.0
    assert band.sigma_mad == 0.0
    assert band.mad_collapsed is True
    assert band.sample_std > 0.6
    assert band.wilson_se_floor > 0.0
    assert band.bootstrap_se_floor > 0.0
    assert band.effective_sigma >= band.sample_std
    assert band.sample_size_threshold == 1.5
    assert band.resolution_band_half_width >= 1.5


def test_symmetric_vs_asymmetric_ev14b_prime_boundaries():
    sym_bounds = mod.compute_gate_bounds(
        effective_sigma=0.4,
        sample_size_threshold=0.6,
        baseline_quality=2.0,
        config=mod.GateAsymmetryConfig(
            asymmetric_mode=False,
            baseline_is_pinned_scalar=False,
            candidate_reliability=0.90,
        ),
    )
    assert math.isclose(sym_bounds.upper_bound, 0.8, rel_tol=1e-6)
    assert math.isclose(sym_bounds.lower_bound, 0.8, rel_tol=1e-6)
    assert sym_bounds.pin_variance_inflation == 0.0
    assert sym_bounds.zero_fill_allowance == 0.0
    assert sym_bounds.unlucky_draw_allowance == 0.0

    asym_bounds = mod.compute_gate_bounds(
        effective_sigma=0.4,
        sample_size_threshold=0.6,
        baseline_quality=2.0,
        config=mod.GateAsymmetryConfig(
            asymmetric_mode=True,
            baseline_is_pinned_scalar=True,
            candidate_reliability=0.90,
        ),
    )
    # Pinned-scalar baseline widens sigma_delta by sqrt(2), plus zero-fill (0.2) + unlucky-draw (0.1)
    assert asym_bounds.pin_variance_inflation > 0.15
    assert math.isclose(asym_bounds.zero_fill_allowance, 0.2, rel_tol=1e-6)
    assert math.isclose(asym_bounds.unlucky_draw_allowance, 0.1, rel_tol=1e-6)
    assert asym_bounds.lower_bound > asym_bounds.upper_bound

    # Partial zero-fill / unlucky draw (-1.10) false-FAILs symmetrically, INCONCLUSIVE asymmetrically
    sym_dec = mod.decide_three_state_gate(
        suite="hotpotqa",
        candidate_quality=1.0,
        baseline_quality=2.1,
        effective_sigma=0.4,
        sample_size_threshold=0.6,
        config=mod.GateAsymmetryConfig(
            asymmetric_mode=False,
            baseline_is_pinned_scalar=False,
            candidate_reliability=0.88,
            baseline_n=10,
        ),
    )
    asym_dec = mod.decide_three_state_gate(
        suite="hotpotqa",
        candidate_quality=1.0,
        baseline_quality=2.1,
        effective_sigma=0.4,
        sample_size_threshold=0.6,
        config=mod.GateAsymmetryConfig(
            asymmetric_mode=True,
            baseline_is_pinned_scalar=True,
            candidate_reliability=0.88,
            baseline_n=10,
        ),
    )
    assert sym_dec.verdict == mod.GateVerdict.FAIL
    assert asym_dec.verdict == mod.GateVerdict.INCONCLUSIVE_BAND
    assert asym_dec.would_false_fail_if_symmetric is True
    assert "ev14b_prime_prevented_symmetric_false_fail" in asym_dec.reasons

    # Paired replicates (K=3, M=3) eliminate single-shot unlucky-draw allowance & shrink bounds
    paired_k3 = mod.compute_gate_bounds(
        effective_sigma=0.4,
        sample_size_threshold=0.6,
        baseline_quality=2.0,
        config=mod.GateAsymmetryConfig(
            asymmetric_mode=True,
            baseline_is_pinned_scalar=True,
            candidate_replicates=3,
            baseline_replicates=3,
            candidate_reliability=1.0,
        ),
    )
    assert paired_k3.unlucky_draw_allowance == 0.0
    assert paired_k3.upper_bound < asym_bounds.upper_bound
    assert paired_k3.lower_bound < asym_bounds.lower_bound


def test_infra_failed_count_triggers_zero_fill_asymmetry():
    # 1 infra-failed question out of 8 -> effective_reliability = 0.875 >= 0.80 -> zero-fill allowance
    bounds = mod.compute_gate_bounds(
        effective_sigma=0.3,
        sample_size_threshold=0.375,
        baseline_quality=2.4,
        config=mod.GateAsymmetryConfig(
            asymmetric_mode=True,
            baseline_is_pinned_scalar=True,
            candidate_reliability=1.0,
            candidate_infra_failed_count=1,
            candidate_n=8,
        ),
    )
    assert math.isclose(bounds.effective_reliability, 0.875, rel_tol=1e-6)
    assert math.isclose(bounds.zero_fill_allowance, 0.3, rel_tol=1e-6)


def test_three_state_classification_and_aggregate_rollup():
    cfg = mod.GateAsymmetryConfig(baseline_n=10, candidate_reliability=1.0)
    # Positive sub-band (+0.4) -> INCONCLUSIVE_BAND (never promotes noise)
    inc_pos = mod.decide_three_state_gate(
        suite="s1",
        candidate_quality=2.4,
        baseline_quality=2.0,
        effective_sigma=0.4,
        sample_size_threshold=0.6,
        config=cfg,
    )
    assert inc_pos.verdict == mod.GateVerdict.INCONCLUSIVE_BAND
    assert "positive_sub_band_delta_not_promoted" in inc_pos.reasons

    # Negative sub-band (-0.4) -> INCONCLUSIVE_BAND (never false-reverts)
    inc_neg = mod.decide_three_state_gate(
        suite="s2",
        candidate_quality=1.6,
        baseline_quality=2.0,
        effective_sigma=0.4,
        sample_size_threshold=0.6,
        config=cfg,
    )
    assert inc_neg.verdict == mod.GateVerdict.INCONCLUSIVE_BAND
    assert "negative_sub_band_delta_not_reverted" in inc_neg.reasons

    # Large improvement -> PASS
    passed = mod.decide_three_state_gate(
        suite="s3",
        candidate_quality=3.0,
        baseline_quality=1.4,
        effective_sigma=0.4,
        sample_size_threshold=0.6,
        config=cfg,
    )
    assert passed.verdict == mod.GateVerdict.PASS

    # Large regression -> FAIL
    failed = mod.decide_three_state_gate(
        suite="s4",
        candidate_quality=0.2,
        baseline_quality=2.5,
        effective_sigma=0.4,
        sample_size_threshold=0.6,
        config=cfg,
    )
    assert failed.verdict == mod.GateVerdict.FAIL

    # Aggregate with one failing suite -> FAIL even if aggregate delta is positive
    agg_fail = mod.decide_aggregate_gate(
        aggregate_candidate_quality=2.2,
        aggregate_baseline_quality=1.7,
        aggregate_sigma=0.1,
        aggregate_threshold=0.06,
        suite_decisions=[passed, failed],
        config=cfg,
    )
    assert agg_fail.verdict == mod.GateVerdict.FAIL
    assert agg_fail.failing_suites == ("s4",)

    # Aggregate with sub-band delta and no failing suite -> INCONCLUSIVE_BAND
    agg_inc = mod.decide_aggregate_gate(
        aggregate_candidate_quality=1.85,
        aggregate_baseline_quality=1.80,
        aggregate_sigma=0.1,
        aggregate_threshold=0.06,
        suite_decisions=[passed, inc_pos],
        config=cfg,
    )
    assert agg_inc.verdict == mod.GateVerdict.INCONCLUSIVE_BAND

    # Aggregate exceeding upper band with no failing suite -> PASS
    agg_pass = mod.decide_aggregate_gate(
        aggregate_candidate_quality=2.40,
        aggregate_baseline_quality=1.80,
        aggregate_sigma=0.1,
        aggregate_threshold=0.06,
        suite_decisions=[passed, inc_pos],
        config=cfg,
    )
    assert agg_pass.verdict == mod.GateVerdict.PASS


def test_degenerate_and_small_n_handling():
    with pytest.raises(ValueError):
        mod.compute_mad([])
    with pytest.raises(ValueError):
        mod.compute_mad([float("nan")])
    with pytest.raises(ValueError):
        mod.compute_bootstrap_floors([])

    # Empty suite -> NO_DATA
    empty_band = mod.compute_suite_resolution_band("empty", [])
    assert empty_band.support_status == mod.SuiteSupportStatus.NO_DATA
    assert empty_band.sufficient_for_band is False

    # Single run -> INSUFFICIENT_SINGLE_RUN (honest, never fabricates empirical spread)
    single_band = mod.compute_suite_resolution_band("single", [1.5], [2])
    assert single_band.support_status == mod.SuiteSupportStatus.INSUFFICIENT_SINGLE_RUN
    assert single_band.sufficient_for_band is False
    assert single_band.sample_std == 0.0
    assert single_band.mad == 0.0
    assert single_band.wilson_se_floor > 0.0

    # Sparse repeats (3 < 10) -> SPARSE_LOW_REPEATS
    sparse_band = mod.compute_suite_resolution_band("sparse", [1.5, 3.0, 1.5], [2, 2, 2])
    assert sparse_band.support_status == mod.SuiteSupportStatus.SPARSE_LOW_REPEATS
    assert sparse_band.sufficient_for_band is False

    # Sparse baseline guard (baseline_n=2 < 5) demotes drop to advisory INCONCLUSIVE_BAND
    sparse_base_dec = mod.decide_three_state_gate(
        suite="tiny_base",
        candidate_quality=0.0,
        baseline_quality=2.5,
        effective_sigma=0.3,
        sample_size_threshold=0.6,
        config=mod.GateAsymmetryConfig(baseline_n=2, candidate_reliability=1.0),
    )
    assert sparse_base_dec.verdict == mod.GateVerdict.INCONCLUSIVE_BAND
    assert sparse_base_dec.sparse_baseline_advisory is True

    # Reliability below floor -> INCONCLUSIVE_BAND retry even with perfect 3.0 score
    rel_low = mod.decide_three_state_gate(
        suite="infra_broken",
        candidate_quality=3.0,
        baseline_quality=1.0,
        effective_sigma=0.2,
        sample_size_threshold=0.3,
        config=mod.GateAsymmetryConfig(candidate_reliability=0.72, baseline_n=10),
    )
    assert rel_low.verdict == mod.GateVerdict.INCONCLUSIVE_BAND
    assert rel_low.recommended_action == "retry_unmeasured_or_infra_blocked"

    # Missing baseline -> INCONCLUSIVE_BAND
    no_base = mod.decide_three_state_gate(
        suite="new_suite",
        candidate_quality=2.5,
        baseline_quality=None,
        effective_sigma=0.2,
        sample_size_threshold=0.3,
    )
    assert no_base.verdict == mod.GateVerdict.INCONCLUSIVE_BAND
    assert "missing_baseline_reference" in no_base.reasons

    # Non-finite quality -> fail-closed FAIL
    nan_dec = mod.decide_three_state_gate(
        suite="broken",
        candidate_quality=float("nan"),
        baseline_quality=2.0,
        effective_sigma=0.2,
        sample_size_threshold=0.3,
    )
    assert nan_dec.verdict == mod.GateVerdict.FAIL


def test_analyze_disk_honest_on_missing_paths(tmp_path: Path):
    missing_dir = tmp_path / "no_journals"
    missing_state = tmp_path / "no_state.json"
    missing_cal = tmp_path / "no_cal.jsonl"
    rc = mod.main(
        [
            "--analyze-disk",
            "--journal-dir",
            str(missing_dir),
            "--state-path",
            str(missing_state),
            "--calibration-jsonl",
            str(missing_cal),
        ]
    )
    assert rc == 2


def test_cli_self_test_and_hygiene(capsys: pytest.CaptureFixture[str]):
    rc = mod.main(["--self-test"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "/tmp/" not in captured
    assert re.findall(r"(?<![0-9])[0-9]{12,19}(?![0-9])", captured) == []
    assert "[belief:" not in captured.lower()
    assert "[no-belief:" not in captured.lower()

    parsed = json.loads(captured)
    assert parsed["schema_version"] == mod.SCHEMA_VERSION
    assert parsed["mode"] == "self_test"
    assert parsed["verdict"] == "PASS"
    assert parsed["hygiene_violations"] == 0
    assert mod.validate_receipt_hygiene(parsed) == []


def test_real_disk_artifacts_when_present():
    if not mod.DEFAULT_JOURNAL_DIR.is_dir():
        pytest.skip("epyc-orchestrator orchestration directory not present")
    report = mod.analyze_disk_artifacts(n_boot=200, seed=42)
    assert report["sources_present"] is True
    assert report["calibration_2026_08_28_honest_status"] == "INSUFFICIENT_SINGLE_RUN"
    sb50 = report["strata"]["unchanged_seed_batch_n50"]
    assert sb50["n_rows"] == 37
    assert sb50["n_sufficient_suites"] == 20
    assert mod.validate_receipt_hygiene(report) == []
