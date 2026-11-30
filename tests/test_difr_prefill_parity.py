"""Unit tests for Token-DiFR prefill parity & speculative diagnostics (EVAL-DIFR-PREFILL-PARITY-1)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.benchmark import difr_prefill_parity as difr  # noqa: E402

FIXTURE_DIR = _REPO_ROOT / "tests" / "fixtures" / "difr_prefill_parity"
FIXTURE_NPZ = FIXTURE_DIR / "synthetic_logit_fixtures.npz"
FIXTURE_MANIFEST = FIXTURE_DIR / "manifest.json"


# ---------------------------------------------------------------------------
# 1. Saved logit fixtures: 4-bit quant & MoE routing-bug detection at AUC >= 0.99
# ---------------------------------------------------------------------------


def test_saved_logit_fixture_manifest_integrity():
    assert FIXTURE_NPZ.is_file(), f"Missing saved logit fixture: {FIXTURE_NPZ}"
    assert FIXTURE_MANIFEST.is_file(), f"Missing fixture manifest: {FIXTURE_MANIFEST}"
    manifest = json.loads(FIXTURE_MANIFEST.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(FIXTURE_NPZ.read_bytes()).hexdigest()
    assert actual_sha == manifest["npz_sha256"]
    assert FIXTURE_NPZ.stat().st_size < 1_000_000


def test_saved_fixture_4bit_quant_and_moe_routing_bug_detection_auc_ge_099():
    res = difr.evaluate_saved_fixture_suite(FIXTURE_NPZ)

    # Honest null calibration captures realistic benign near-tie nondeterminism
    cal = res["calibration"]
    assert cal["n_honest_tokens"] == 12_000
    assert 0.95 < cal["exact_match_rate"] < 1.0  # Binary exact match is < 100%!
    assert cal["p99_9"] > 0.0
    assert cal["tail_floor_p99_99"] >= cal["p99_9"]
    assert cal["tail_cap_p99_999"] >= cal["tail_floor_p99_99"]

    # Held-out honest sequences classify predominantly as BENIGN_NEAR_TIE (not false alarms)
    hon = res["honest_eval"]
    assert hon["mean_exact_match_rate"] < 0.995
    assert hon["classifications"].get("BENIGN_NEAR_TIE", 0) >= 27

    # 1. Synthetic 4-bit quantization detection: AUC >= 0.99 via single-pass Token-DiFR
    q4_roc = res["q4_quant"]["mean_clipped_p99_9_roc"]
    assert q4_roc["auc"] >= 0.99
    assert q4_roc["tpr_at_1pct_fpr"] >= 0.95
    assert res["q4_quant"]["mean_complementary_kld_nats"] > 0.005

    # 2. Rare 1% MoE routing-bug detection: tail-pooled p99.99 achieves AUC >= 0.99
    #    and decisively outperforms binary P-PARITY-1 exact-match detection!
    moe_tail = res["moe_routing_bug"]["tail_pooled_p99_99_roc"]
    moe_exact = res["moe_routing_bug"]["exact_match_binary_roc"]
    assert moe_tail["auc"] >= 0.99
    assert moe_tail["tpr_at_1pct_fpr"] >= 0.95
    assert moe_tail["auc"] > moe_exact["auc"] + 0.05
    assert moe_tail["tpr_at_1pct_fpr"] > moe_exact["tpr_at_1pct_fpr"] + 0.30


def test_saved_fixture_speculative_accept_reject_bonus_diagnostics():
    res = difr.evaluate_saved_fixture_suite(FIXTURE_NPZ)
    spec = res["speculative_verification"]

    # Honest Leviathan/Chen {Accept, Reject, Bonus} sequences have ZERO invalid rejects
    assert spec["honest_zero_support_reject_total"] == 0
    # Buggy Reject resampling lands heavily on q <= p zero-support region
    assert spec["reject_bug_zero_support_reject_total"] > 100
    assert spec["reject_bug_auc"]["auc"] >= 0.99
    assert spec["reject_bug_auc"]["tpr_at_1pct_fpr"] >= 0.95
    # Buggy Bonus KV-cache off-by-one shift caught cleanly at AUC >= 0.99
    assert spec["bonus_bug_auc"]["auc"] >= 0.99
    assert spec["bonus_bug_auc"]["tpr_at_1pct_fpr"] >= 0.95


# ---------------------------------------------------------------------------
# 2. Core Token-DiFR math, clipping, tail pooling, Gumbel, IPT-DiFR
# ---------------------------------------------------------------------------


def test_greedy_token_difr_margin_and_top_k_top_p_out_of_nucleus():
    ref_logits = np.array(
        [
            [5.0, 4.9999, 1.0, 0.0],  # near-tie between 0 and 1
            [4.0, 1.0, 0.5, -2.0],    # clear argmax 0
            [3.0, 2.0, 1.0, -5.0],    # argmax 0, token 3 excluded by top_k=2
        ],
        dtype=np.float64,
    )
    claimed = np.array([1, 0, 3], dtype=np.int64)

    margins = difr.compute_greedy_token_difr_margins(ref_logits, claimed)
    assert margins[0] == pytest.approx(1e-4, abs=1e-9)
    assert margins[1] == 0.0
    assert margins[2] == pytest.approx(8.0, abs=1e-9)

    # With top_k=2, claimed token 3 is out-of-nucleus -> +inf prior to winsorization
    margins_tk = difr.compute_greedy_token_difr_margins(ref_logits, claimed, top_k=2)
    assert np.isinf(margins_tk[2])
    assert margins_tk[0] == pytest.approx(1e-4, abs=1e-9)

    # Calibration excludes +inf from percentiles, then clips +inf to delta_max
    cal = difr.calibrate_honest_null(
        [np.array([0.0, 0.0, 0.01, 0.05, np.inf]), np.array([0.0, 0.0, 0.02, 0.04])]
    )
    assert cal.n_inf_excluded == 1
    assert np.isfinite(cal.p99_9)
    assert difr.pool_mean_clipped(margins_tk, delta_max=cal.delta_max_systematic) <= cal.delta_max_systematic


def test_tail_pooled_p99_99_zeroes_below_floor_and_clips_at_cap():
    margins = np.array([0.0, 0.02, 0.14, 0.15, 0.50, 4.0, np.inf])
    out = difr.pool_tail_p99_99(margins, tail_floor=0.15, tail_cap=0.20)
    # 0.0, 0.02, 0.14 zeroed; 0.15 kept; 0.50, 4.0, +inf clipped to 0.20
    expected_mean = (0.15 + 0.20 + 0.20 + 0.20) / 7.0
    assert out["tail_pooled_score"] == pytest.approx(expected_mean, abs=1e-12)
    assert out["tail_outlier_count"] == 4
    assert out["tail_outlier_rate"] == pytest.approx(4 / 7, abs=1e-12)

    # When tail_floor == 0.0 (deterministic null), exact zero matches must still be zeroed!
    out_zero = difr.pool_tail_p99_99(np.array([0.0, 0.0, 0.0, 0.5]), tail_floor=0.0, tail_cap=1.0)
    assert out_zero["tail_outlier_count"] == 1
    assert out_zero["tail_pooled_score"] == pytest.approx(0.125, abs=1e-12)


def test_gumbel_and_ipt_difr_samplers():
    rng = np.random.default_rng(99)
    logits = rng.normal(0.0, 2.0, size=(50, 20))

    # Gumbel-Max with matched seed yields exact 0.0 margins
    seed = 777
    u = np.random.default_rng(seed).uniform(1e-12, 1.0 - 1e-12, size=logits.shape)
    gumbel = -np.log(-np.log(u))
    t_val = 0.8
    matched_tokens = np.argmax(logits + t_val * gumbel, axis=1)
    m_synced = difr.compute_gumbel_token_difr_margins(
        logits, matched_tokens, temperature=t_val, seed=seed
    )
    assert np.all(m_synced == 0.0)

    # Wrong seed produces large positive margins
    m_wrong_seed = difr.compute_gumbel_token_difr_margins(
        logits, matched_tokens, temperature=t_val, seed=seed + 1
    )
    assert float(np.mean(m_wrong_seed)) > 0.3

    # Temperature 0 matches greedy exactly
    greedy_toks = np.argmax(logits, axis=1)
    assert np.allclose(
        difr.compute_gumbel_token_difr_margins(logits, greedy_toks, temperature=0.0, seed=1),
        difr.compute_greedy_token_difr_margins(logits, greedy_toks),
    )

    # Token-IPT-DiFR (llama.cpp inverse-CDF sampler) prefers true IPT draw over shifted tokens
    probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs /= np.sum(probs, axis=1, keepdims=True)
    cdf = np.cumsum(probs, axis=1)
    cdf[:, -1] = 1.0
    u_draws = rng.uniform(0.0, 1.0, size=logits.shape[0])
    ipt_true = np.array([int(np.searchsorted(cdf[i], u_draws[i], side="right")) for i in range(logits.shape[0])])
    ipt_true = np.clip(ipt_true, 0, logits.shape[1] - 1)
    ipt_wrong = (ipt_true + 1) % logits.shape[1]

    ll_true = difr.compute_ipt_difr_log_likelihood(logits, ipt_true, uniform_draws=u_draws, sigma_cdf=1e-3)
    ll_wrong = difr.compute_ipt_difr_log_likelihood(logits, ipt_wrong, uniform_draws=u_draws, sigma_cdf=1e-3)
    assert float(np.mean(ll_true)) > float(np.mean(ll_wrong)) + 5.0


# ---------------------------------------------------------------------------
# 3. Speculative {Accept, Reject, Bonus} greedy, MC noise model, and fail-closed checks
# ---------------------------------------------------------------------------


def test_speculative_verify_greedy_and_p_cal_mapping_and_mc_model():
    # Controlled 6-token sequence covering Accept, Reject, Bonus in greedy mode
    target_logits = np.array(
        [
            [5.0, 1.0, 0.0, 0.0],  # Accept (both agree on 0)
            [0.0, 5.0, 1.0, 0.0],  # Accept (both agree on 1)
            [0.0, 0.0, 6.0, 1.0],  # Reject (draft picked 0, target picks 2 -> q[2] > p[2])
            [5.0, 0.5, 0.0, 0.0],  # Bonus (target picks 0)
            [0.0, 5.0, 0.0, 0.5],  # Accept (both agree on 1)
            [0.0, 0.0, 0.0, 6.0],  # Bonus (target picks 3)
        ],
        dtype=np.float64,
    )
    draft_logits = np.array(
        [
            [4.5, 1.0, 0.0, 0.0],
            [0.0, 4.5, 1.0, 0.0],
            [5.5, 0.0, 0.0, 0.0],  # Draft disagrees strongly at pos 2
            [1.0, 2.0, 0.0, 0.0],  # Draft unused at Bonus
            [0.0, 4.8, 0.0, 0.2],
            [2.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    modes = difr.modes_from_p_cal_sentinels(
        draft_accepted=[True, True, False, False, True, False],
        bonus_flags=[False, False, False, True, False, True],
    )
    assert modes == ["Accept", "Accept", "Reject", "Bonus", "Accept", "Bonus"]

    honest_tokens = np.array([0, 1, 2, 0, 1, 3], dtype=np.int64)
    rep_ok = difr.verify_speculative_prefill(
        target_logits, draft_logits, honest_tokens, modes,
        greedy=True, temperature=0.0, mc_samples=16, sigma_target=0.03, sigma_draft=0.03, seed=5,
    )
    assert rep_ok.verdict == "PASS_SPEC_PARITY"
    assert rep_ok.zero_support_reject_count == 0
    assert rep_ok.p_cal_draft_accepted_count == 3
    assert "mc_noise_model" in rep_ok.per_mode_stats

    # Corrupt Reject token to emit draft's rejected token 0 (q[0] < p[0] -> zero support!)
    bad_rej_tokens = np.array([0, 1, 0, 0, 1, 3], dtype=np.int64)
    rep_bad_rej = difr.verify_speculative_prefill(
        target_logits, draft_logits, bad_rej_tokens, modes, greedy=True, temperature=0.0
    )
    assert rep_bad_rej.zero_support_reject_count == 1
    assert rep_bad_rej.verdict == "REJECT_RESIDUAL_ANOMALY"
    assert rep_bad_rej.combined_anomaly_score > rep_ok.combined_anomaly_score + 5.0

    # Corrupt Bonus tokens to wrong positions -> BONUS_DRIFT_ANOMALY
    bad_bon_tokens = np.array([0, 1, 2, 3, 1, 0], dtype=np.int64)
    rep_bad_bon = difr.verify_speculative_prefill(
        target_logits, draft_logits, bad_bon_tokens, modes, greedy=True, temperature=0.0
    )
    assert rep_bad_bon.verdict == "BONUS_DRIFT_ANOMALY"
    assert rep_bad_bon.per_mode_stats["Bonus"]["bonus_divergence_count"] == 2


def test_fail_closed_validation_and_cli_smoke(tmp_path):
    logits = np.array([[1.0, 2.0], [3.0, 1.0]])
    tokens = np.array([1, 0])

    with pytest.raises(ValueError, match="invalid speculative modes"):
        difr.verify_speculative_prefill(logits, logits, tokens, ["Accept", "BogusMode"])

    with pytest.raises(ValueError, match="NaN"):
        difr.compute_greedy_token_difr_margins(np.array([[np.nan, 1.0]]), np.array([0]))

    with pytest.raises(ValueError, match="out of range"):
        difr.compute_greedy_token_difr_margins(logits, np.array([0, 99]))

    out_json = tmp_path / "difr_eval.json"
    rc = difr.main(["eval-fixture", "--fixture", str(FIXTURE_NPZ), "--out", str(out_json)])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["q4_quant"]["mean_clipped_p99_9_roc"]["auc"] >= 0.99
    assert payload["moe_routing_bug"]["tail_pooled_p99_99_roc"]["auc"] >= 0.99
