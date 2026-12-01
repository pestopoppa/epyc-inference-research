#!/usr/bin/env python3
"""Tests for AKX-QD-NICHE-ARCHIVE-1 clean-room MAP-Elites qualification archive."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTOKERNEL_DIR = REPO_ROOT / "scripts" / "kernel_rnd" / "autokernel"
if str(AUTOKERNEL_DIR) not in sys.path:
    sys.path.insert(0, str(AUTOKERNEL_DIR))

import qd_niche_archive as qd  # noqa: E402


def _make_rounds(
    baselines: list[float],
    candidates: list[float],
    unit_ids: list[str] | None = None,
    base_shas: list[str] | None = None,
    cand_shas: list[str] | None = None,
    higher_is_better: bool = True,
) -> tuple[qd.RoundObservation, ...]:
    units = unit_ids or [f"unit_{i + 1}" for i in range(len(baselines))]
    return tuple(
        qd.RoundObservation(
            round_id=i + 1,
            baseline_value=b,
            candidate_value=c,
            statistical_unit_id=u,
            baseline_sha=base_shas[i] if base_shas else None,
            candidate_sha=cand_shas[i] if cand_shas else None,
            higher_is_better=higher_is_better,
        )
        for i, (b, c, u) in enumerate(zip(baselines, candidates, units))
    )


def test_niche_separation_and_validation() -> None:
    archive = qd.QDNicheArchive()
    n_mi210_short = qd.NicheKey("MI210", "qwen38-27b", "d0", "Q8_0", 1)
    n_mi210_long = qd.NicheKey("MI210", "qwen38-27b", "d32k", "Q8_0", 1)
    n_zen5_short = qd.NicheKey("Zen5-48T", "q38fn", "d1k", "UD-IQ4_XS", 1)
    n_zen5_np4 = qd.NicheKey("Zen5-48T", "q38fn", "d32k", "UD-IQ4_XS", 4)

    for idx, niche in enumerate((n_mi210_short, n_mi210_long, n_zen5_short, n_zen5_np4), start=1):
        sub = qd.CandidateSubmission(
            candidate_id=f"cand-{idx}",
            niche=niche,
            rounds=_make_rounds(
                [100.0, 100.2, 99.8],
                [105.0, 105.2, 104.8],
                base_shas=["aaa", "bbb", "ccc"],
                cand_shas=["aaa", "bbb", "ccc"],
            ),
            quality=qd.QualityEvidence(bit_exact=True),
        )
        dec = archive.submit(sub)
        assert dec.admitted is True
        assert dec.quality_mode == "bit_exact"

    assert len(archive.elites) == 4
    regime = archive.summary_by_regime()
    assert regime["hardware_x_context_counts"] == {
        "MI210::long": 1,
        "MI210::short": 1,
        "Zen5::long": 1,
        "Zen5::short": 1,
    }

    with pytest.raises(ValueError):
        qd.NicheKey("", "w", "d0", "Q8_0", 1)
    with pytest.raises(ValueError):
        qd.NicheKey("MI210", "w", "d0", "Q8_0", 0)
    with pytest.raises(ValueError):
        qd.RoundObservation(1, 0.0, 1.0, "u1")


def test_quality_gate_bit_exact_kld_nan_and_sha_override() -> None:
    niche = qd.NicheKey("MI210", "qwen38-27b", "d4k", "Q8_0", 1)
    rounds = _make_rounds([50.0, 50.1, 49.9], [55.0, 55.1, 54.9])

    # Default max_kld=0.0005 rejects kld=0.002, whereas configurable max_kld=0.003 admits it.
    strict_archive = qd.QDNicheArchive(max_kld=0.0005)
    dec_reject = strict_archive.submit(
        qd.CandidateSubmission(
            candidate_id="kld-0002",
            niche=niche,
            rounds=rounds,
            quality=qd.QualityEvidence(bit_exact=False, kld=0.002),
        )
    )
    assert dec_reject.admitted is False
    assert dec_reject.status == "rejected_quality"

    relaxed_archive = qd.QDNicheArchive(max_kld=0.003)
    dec_accept = relaxed_archive.submit(
        qd.CandidateSubmission(
            candidate_id="kld-0002",
            niche=niche,
            rounds=rounds,
            quality=qd.QualityEvidence(bit_exact=False, kld=0.002),
        )
    )
    assert dec_accept.admitted is True
    assert dec_accept.quality_mode == "kld<=0.003"

    # KLD above 0.003 still rejected, NaN rejected, missing evidence rejected, SHA mismatch overrides bit_exact=True.
    for bad_cid, bad_rounds, bad_q in (
        ("kld-0004", rounds, qd.QualityEvidence(bit_exact=False, kld=0.004)),
        ("has-nan", rounds, qd.QualityEvidence(bit_exact=True, kld=0.0, has_nan=True)),
        ("tbo-fail", rounds, qd.QualityEvidence(bit_exact=True, tbo_passed=False)),
        ("missing-q", rounds, qd.QualityEvidence(bit_exact=None, kld=None)),
        (
            "sha-mismatch-override",
            _make_rounds(
                [50.0, 50.0, 50.0],
                [55.0, 55.0, 55.0],
                base_shas=["a", "b", "c"],
                cand_shas=["a", "DIFF", "c"],
            ),
            qd.QualityEvidence(bit_exact=True),
        ),
    ):
        d = strict_archive.submit(
            qd.CandidateSubmission(
                candidate_id=bad_cid,
                niche=niche,
                rounds=bad_rounds,
                quality=bad_q,
            )
        )
        assert d.admitted is False, bad_cid
        assert d.status == "rejected_quality", bad_cid

    assert strict_archive.global_denominator()["rejected_quality"] == 6


def test_insufficient_rounds_and_spread_threshold_and_lower_is_better() -> None:
    archive = qd.QDNicheArchive()
    niche = qd.NicheKey("Zen5-48T", "q38fn", "d32k", "UD-IQ4_XS", 1)

    # < 3 rounds rejected
    dec_2 = archive.submit(
        qd.CandidateSubmission(
            candidate_id="two-rounds",
            niche=niche,
            rounds=_make_rounds([20.0, 20.0], [25.0, 25.0]),
            quality=qd.QualityEvidence(bit_exact=True),
        )
    )
    assert dec_2.admitted is False
    assert dec_2.status == "rejected_insufficient_rounds"

    # Spread = 1.5% => threshold = max(1%, 3.0%) = 3.0%. Gain = +2.5% must be rejected!
    dec_noisy = archive.submit(
        qd.CandidateSubmission(
            candidate_id="noisy-2.5pct",
            niche=niche,
            rounds=_make_rounds([99.25, 100.0, 100.75], [101.73, 102.50, 103.27]),
            quality=qd.QualityEvidence(bit_exact=True),
        )
    )
    assert dec_noisy.admitted is False
    assert dec_noisy.status == "rejected_spread"
    assert dec_noisy.required_threshold == pytest.approx(0.03, rel=1e-3)

    # Spread = 0.2% => threshold = max(1%, 0.4%) = 1.0%. Gain = +1.2% clears threshold!
    dec_clean = archive.submit(
        qd.CandidateSubmission(
            candidate_id="clean-1.2pct",
            niche=niche,
            rounds=_make_rounds([99.9, 100.0, 100.1], [101.1, 101.2, 101.3]),
            quality=qd.QualityEvidence(bit_exact=True),
        )
    )
    assert dec_clean.admitted is True
    assert archive.elites[niche].candidate_id == "clean-1.2pct"

    # Lower-is-better metric (TTFT) in its own niche
    niche_ttft = qd.NicheKey("MI210", "qwen38-27b-ttft", "d16k", "Q8_0", 1)
    dec_ttft = archive.submit(
        qd.CandidateSubmission(
            candidate_id="kpf-ttft",
            niche=niche_ttft,
            rounds=_make_rounds(
                [10.0, 10.1, 9.9, 10.05],
                [0.2, 0.21, 0.19, 0.205],
                higher_is_better=False,
            ),
            quality=qd.QualityEvidence(bit_exact=True),
            metric_name="ttft_s",
            higher_is_better=False,
        )
    )
    assert dec_ttft.admitted is True
    assert dec_ttft.median_gain is not None and dec_ttft.median_gain > 0.97


def test_statistical_unit_id_cluster_collapse_prevents_replication_inflation() -> None:
    archive = qd.QDNicheArchive()
    niche = qd.NicheKey("Zen5-24T", "qwen36-35b-a3b", "d1k", "Q8_0", 1)

    # 8 observations across only 2 distinct statistical_unit_id values -> collapses to 2 clusters -> rejected!
    dec_cloned = archive.submit(
        qd.CandidateSubmission(
            candidate_id="cloned-2-units",
            niche=niche,
            rounds=_make_rounds(
                [10.0] * 8,
                [15.0] * 8,
                unit_ids=["uA", "uA", "uA", "uA", "uB", "uB", "uB", "uB"],
            ),
            quality=qd.QualityEvidence(bit_exact=True),
        )
    )
    assert dec_cloned.admitted is False
    assert dec_cloned.status == "rejected_insufficient_rounds"
    assert dec_cloned.raw_observations == 8
    assert dec_cloned.collapsed_clusters == 2

    # Skewed repetition: u1 repeated 5x with +10% gain, while u2 and u3 appear once with 0% gain.
    # Uncollapsed median would falsely report +10%; collapsed cluster median is 0% -> rejected!
    dec_skewed = archive.submit(
        qd.CandidateSubmission(
            candidate_id="skewed-repeat-u1",
            niche=niche,
            rounds=_make_rounds(
                [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
                [110.0, 110.0, 110.0, 110.0, 110.0, 100.0, 100.0],
                unit_ids=["u1", "u1", "u1", "u1", "u1", "u2", "u3"],
            ),
            quality=qd.QualityEvidence(bit_exact=True),
        )
    )
    assert dec_skewed.admitted is False
    assert dec_skewed.status == "rejected_spread"
    assert dec_skewed.collapsed_clusters == 3
    assert dec_skewed.median_gain == pytest.approx(0.0, abs=1e-9)


def test_non_winner_holdout_audit_and_incumbent_displacement() -> None:
    archive = qd.QDNicheArchive(strict_non_winner_holdout=True)
    niche = qd.NicheKey("MI210", "qwen38-27b", "d4k", "Q8_0+DF2", 4)

    # Non-winner carrying holdout evaluation triggers NonWinnerHoldoutError in strict mode
    with pytest.raises(qd.NonWinnerHoldoutError):
        archive.submit(
            qd.CandidateSubmission(
                candidate_id="leaky-non-winner",
                niche=niche,
                rounds=_make_rounds([50.0, 50.0, 50.0], [50.1, 50.1, 50.1]),
                quality=qd.QualityEvidence(bit_exact=True),
                holdout=qd.HoldoutEvaluation(
                    suite_id="holdout_s1",
                    statistical_unit_ids=("h1", "h2"),
                    passed=True,
                ),
            )
        )

    # Disjoint winner admitted cleanly, then displaced by a stronger winner
    d_w1 = archive.submit(
        qd.CandidateSubmission(
            candidate_id="winner-1",
            niche=niche,
            rounds=_make_rounds([100.0, 100.1, 99.9], [104.0, 104.1, 103.9]),
            quality=qd.QualityEvidence(bit_exact=True),
        )
    )
    assert d_w1.admitted is True

    # Winner holdout verification succeeds on disjoint units, fails on overlapping units or non-winner
    assert (
        archive.verify_winner_holdout(
            niche,
            "winner-1",
            qd.HoldoutEvaluation("holdout_v1", ("h10", "h11"), passed=True),
        )
        is True
    )
    with pytest.raises(qd.NonWinnerHoldoutError):
        archive.verify_winner_holdout(
            niche,
            "winner-1",
            qd.HoldoutEvaluation("holdout_overlap", ("unit_1", "h12"), passed=True),
        )
    with pytest.raises(qd.NonWinnerHoldoutError):
        archive.verify_winner_holdout(
            niche,
            "not-the-winner",
            qd.HoldoutEvaluation("holdout_bad", ("h20",), passed=True),
        )

    # Displace winner-1 with winner-2 (+15% over winner-1)
    d_w2 = archive.submit(
        qd.CandidateSubmission(
            candidate_id="winner-2",
            niche=niche,
            rounds=_make_rounds([100.0, 100.1, 99.9], [120.0, 120.1, 119.9]),
            quality=qd.QualityEvidence(bit_exact=True),
        )
    )
    assert d_w2.admitted is True
    assert archive.elites[niche].candidate_id == "winner-2"

    holdout_reasons = [e.rejection_reason for e in archive.non_winner_holdout[niche]]
    assert "displaced_by_new_elite" in holdout_reasons
    assert "rejected_non_winner_holdout" in holdout_reasons
    denom = archive.global_denominator()
    assert denom["non_winner_holdout_violations"] >= 2


def test_cross_metric_incumbent_guard_does_not_overwrite_higher_gain() -> None:
    archive = qd.QDNicheArchive()
    niche = qd.NicheKey("Zen5-24T", "knowline4b", "d0", "Q8_0", 1)

    d1 = archive.submit(
        qd.CandidateSubmission(
            candidate_id="tg128-big-win",
            niche=niche,
            rounds=_make_rounds([8.2, 8.6, 7.9], [19.3, 20.8, 21.0]),
            quality=qd.QualityEvidence(bit_exact=True),
            metric_name="tg128",
        )
    )
    d2 = archive.submit(
        qd.CandidateSubmission(
            candidate_id="pp512-small-win",
            niche=niche,
            rounds=_make_rounds([279.0, 278.0, 278.5], [296.0, 293.0, 289.4]),
            quality=qd.QualityEvidence(bit_exact=True),
            metric_name="pp512",
        )
    )
    assert d1.admitted is True
    assert d2.admitted is False
    assert archive.elites[niche].candidate_id == "tg128-big-win"


def test_replay_retained_c26_campaign_directory() -> None:
    data_dir = REPO_ROOT / "data" / "c26-campaign-20261130"
    assert data_dir.is_dir()

    report = qd.replay_campaign_directory(data_dir)
    assert report["schema"] == qd.SCHEMA_VERSION
    assert report["clean_room_attestation"]["clean_room_verified"] is True
    assert report["clean_room_attestation"]["agpl_code_copied"] is False
    assert report["clean_room_attestation"]["codegraff_source_bytes_copied"] == 0

    g = report["global_denominator"]
    assert g["total_candidates"] >= 100
    assert (
        g["admitted"]
        + g["rejected_quality"]
        + g["rejected_spread"]
        + g["rejected_insufficient_rounds"]
        + g["rejected_non_winner_holdout"]
        == g["total_candidates"]
    )
    assert g["non_winner_holdout_violations"] == 0

    by_hw = report["regime_highlights"]["by_hardware"]
    assert "MI210" in by_hw and len(by_hw["MI210"]) >= 3
    assert "Zen5" in by_hw and len(by_hw["Zen5"]) >= 1

    by_ctx = report["regime_highlights"]["by_context_regime"]
    assert "short" in by_ctx and len(by_ctx["short"]) >= 3
    assert "long" in by_ctx and len(by_ctx["long"]) >= 1

    # Ensure long-context Zen5 niches were audited and held out under strict QD rules
    audited = report["regime_highlights"]["audited_by_hardware_x_context"]
    assert audited["Zen5::long"]["candidates"] >= 5
    assert audited["MI210::long"]["admitted"] >= 1

    serialized = json.dumps(report)
    assert "/tmp/" not in serialized
