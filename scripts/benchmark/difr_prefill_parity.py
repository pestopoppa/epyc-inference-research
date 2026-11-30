#!/usr/bin/env python3
"""Single-pass Token-DiFR prefill parity and speculative verification diagnostics.

Observe-only, non-normative fast quant/kernel pre-screen complementing
``P-KLD-1`` (full-vocab teacher-forced KL) and ``EXL3`` / ``P-PARITY-1`` greedy
parity checks without modifying ``MEASUREMENT.md``.

Clean-room implementation of Karvonen et al., *DiFR: Inference Verification
Despite Nondeterminism* (arXiv:2511.20621v1, CC BY 4.0; intake-3220), paired
with Epoch AI provenance hygiene metadata (intake-3209):

1. **Single-pass greedy ``Token-DiFR`` logit-margin** (§4.2 Eq. 1, §7.2 ``T=0``):
   Requires ZERO sampling-seed synchronization and ZERO candidate logit dump —
   only one reference prefill forward pass over ``(prompt, candidate_tokens)``
   producing reference logits ``ref_logits`` of shape ``(L, V)``:
       delta_j = max_v ref_logits[j, v] - ref_logits[j, claimed_token_j]
   Separates benign ``1e-4`` near-ties (which break binary ``P-PARITY-1``) from
   genuine quantization, KV-cache, or kernel defects. Also supports ``T > 0``
   post-Gumbel margins (§4.2) and ``Token-IPT-DiFR`` CDF-Gaussian log-likelihood
   (Appendix B.2) for ``llama.cpp`` inverse-CDF samplers.

2. **Tail-pooled ``p99.99`` outlier detection** (Appendix E):
   Clips per-token margins at calibrated honest-null ``p99.999`` and zeroes all
   scores below ``p99.99`` before averaging, recovering high-AUC detection of
   rare intermittent bugs (e.g., 1% MoE expert-routing corruption) where both
   binary exact-match and mean-pooled ``p99.9`` detectors lose sensitivity.

3. **``{Accept, Reject, Bonus}`` speculative verification diagnostics**
   (Appendix F):
   Scores single-pass reference target + draft prefill logits ``(q_i, p_i)``
   conditioned on per-token speculative mode metadata ``Accept`` (accepted from
   draft), ``Reject`` (resampled from Leviathan/Chen residual
   ``max(q - p, 0)``), or ``Bonus`` (target bonus token after full block
   accept), flagging zero-support ``Reject`` anomalies, ``Bonus`` KV/RoPE
   position drift, and ``Accept`` draft/target mismatches.

Zero live inference and zero GPU use by default; operates on saved ``.npz`` /
``.json`` logit fixtures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import log_ndtr, logsumexp
from scipy.stats import norm

DIFR_SPEC_VERSION = "epyc.benchmark.difr_prefill_parity.v1"
SPEC_MODES: tuple[str, ...] = ("Accept", "Reject", "Bonus")
_SPEC_MODE_SET = frozenset(SPEC_MODES)


@dataclass(frozen=True)
class HonestNullCalibration:
    """Calibrated honest-null margin percentiles and FPR-pinned batch thresholds."""

    n_honest_tokens: int
    n_honest_batches: int
    n_inf_excluded: int
    exact_match_rate: float
    p50: float
    p90: float
    p99: float
    p99_9: float
    p99_99: float
    p99_999: float
    max_finite: float
    delta_max_systematic: float
    tail_floor_p99_99: float
    tail_cap_p99_999: float
    batch_mean_clipped_threshold: float
    batch_tail_pooled_threshold: float
    fpr_target: float


@dataclass(frozen=True)
class PrefillParityReport:
    """Diagnostic pre-screen report for one sequence or batch."""

    spec_version: str
    n_tokens: int
    exact_match_count: int
    exact_match_rate: float
    first_divergence_index: int | None
    n_out_of_nucleus: int
    mean_clipped_p99_9: float
    tail_pooled_p99_99: float
    tail_outlier_count: int
    tail_outlier_rate: float
    p50_margin: float
    p99_margin: float
    p99_9_margin: float
    p99_99_margin: float
    max_margin: float
    mean_gaussian_ll: float
    exceeds_systematic_threshold: bool
    exceeds_tail_threshold: bool
    classification: str
    top_outlier_positions: list[dict[str, Any]]
    complementary_kld_nats: float | None = None
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SpeculativeVerifyReport:
    """Diagnostic report for {Accept, Reject, Bonus} speculative prefill verification."""

    spec_version: str
    n_tokens: int
    greedy: bool
    temperature: float
    mode_counts: dict[str, int]
    mode_fractions: dict[str, float]
    p_cal_draft_accepted_count: int
    per_mode_stats: dict[str, dict[str, Any]]
    zero_support_reject_count: int
    zero_support_reject_rate: float
    combined_anomaly_score: float
    mean_mode_margin: float
    tail_pooled_mode_margin: float
    verdict: str
    top_anomalies: list[dict[str, Any]]
    provenance: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Logit validation, filtering, and Token-DiFR margin computation
# ---------------------------------------------------------------------------


def _validate_logits_and_tokens(
    ref_logits: np.ndarray,
    claimed_tokens: np.ndarray,
    *,
    name: str = "ref_logits",
) -> tuple[np.ndarray, np.ndarray]:
    logits = np.asarray(ref_logits, dtype=np.float64)
    tokens = np.asarray(claimed_tokens, dtype=np.int64)
    if logits.ndim != 2:
        raise ValueError(f"{name} must have shape (L, V), got {logits.shape}")
    if tokens.ndim != 1:
        raise ValueError(f"claimed_tokens must have shape (L,), got {tokens.shape}")
    if logits.shape[0] != tokens.shape[0]:
        raise ValueError(
            f"{name} length {logits.shape[0]} != claimed_tokens length {tokens.shape[0]}"
        )
    if logits.shape[0] == 0 or logits.shape[1] < 2:
        raise ValueError(f"{name} must have L >= 1 and V >= 2, got {logits.shape}")
    if np.any(np.isnan(logits)):
        raise ValueError(f"{name} contains NaN values")
    if np.any(~np.any(np.isfinite(logits), axis=1)):
        raise ValueError(f"{name} has a row with no finite logits")
    v_size = logits.shape[1]
    if np.any(tokens < 0) or np.any(tokens >= v_size):
        raise ValueError(
            f"claimed_tokens out of range [0, {v_size - 1}]: "
            f"min={int(np.min(tokens))}, max={int(np.max(tokens))}"
        )
    return logits, tokens


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_p = shifted - logsumexp(shifted, axis=1, keepdims=True)
    return np.exp(log_p)


def filter_logits_top_k_top_p(
    logits: np.ndarray,
    *,
    top_k: int | None = None,
    top_p: float | None = None,
) -> np.ndarray:
    """Apply top-k and nucleus top-p filtering, setting excluded entries to -inf."""
    out = np.array(logits, dtype=np.float64, copy=True)
    l_len, v_size = out.shape

    if top_k is not None:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if top_k < v_size:
            # Keep exact top_k highest values per row
            part_idx = np.argpartition(out, v_size - top_k, axis=1)[:, : v_size - top_k]
            rows = np.arange(l_len)[:, None]
            out[rows, part_idx] = -np.inf

    if top_p is not None:
        if not (0.0 < top_p <= 1.0):
            raise ValueError(f"top_p must lie in (0, 1], got {top_p}")
        if top_p < 1.0:
            order = np.argsort(-out, axis=1)
            sorted_logits = np.take_along_axis(out, order, axis=1)
            probs = _softmax_rows(sorted_logits)
            cum_probs = np.cumsum(probs, axis=1)
            # Exclude tokens strictly after cumulative mass reaches top_p (always keep rank 0)
            drop_sorted = (cum_probs - probs) > top_p
            drop_sorted[:, 0] = False
            drop_mask = np.zeros_like(drop_sorted, dtype=bool)
            np.put_along_axis(drop_mask, order, drop_sorted, axis=1)
            out[drop_mask] = -np.inf

    return out


def compute_greedy_token_difr_margins(
    ref_logits: np.ndarray,
    claimed_tokens: np.ndarray,
    *,
    top_k: int | None = None,
    top_p: float | None = None,
) -> np.ndarray:
    """Single-pass greedy (T=0) Token-DiFR logit margins (Karvonen et al. §4.2, §7.2).

    Returns shape ``(L,)`` margins ``max_v l[j, v] - l[j, t*_j] >= 0``. Tokens
    excluded by verifier ``top_k``/``top_p`` receive ``+np.inf`` prior to clipping.
    """
    logits, tokens = _validate_logits_and_tokens(ref_logits, claimed_tokens)
    if top_k is not None or top_p is not None:
        logits = filter_logits_top_k_top_p(logits, top_k=top_k, top_p=top_p)

    row_idx = np.arange(logits.shape[0])
    max_logits = np.max(logits, axis=1)
    claimed_logits = logits[row_idx, tokens]
    margins = np.where(np.isfinite(claimed_logits), max_logits - claimed_logits, np.inf)
    return np.maximum(margins, 0.0)


def compute_gumbel_token_difr_margins(
    ref_logits: np.ndarray,
    claimed_tokens: np.ndarray,
    *,
    temperature: float,
    seed: int,
    top_k: int | None = None,
    top_p: float | None = None,
) -> np.ndarray:
    """Post-Gumbel Token-DiFR margin (Karvonen et al. §4.2 Eq. 1).

    Applies temperature to Gumbel noise ``z = l + T * g_sigma`` to preserve
    temperature-rescaling invariance in native logit units.
    """
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if temperature == 0.0:
        return compute_greedy_token_difr_margins(
            ref_logits, claimed_tokens, top_k=top_k, top_p=top_p
        )
    logits, tokens = _validate_logits_and_tokens(ref_logits, claimed_tokens)
    if top_k is not None or top_p is not None:
        logits = filter_logits_top_k_top_p(logits, top_k=top_k, top_p=top_p)

    rng = np.random.default_rng(seed)
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=logits.shape)
    gumbel = -np.log(-np.log(u))
    perturbed = logits + float(temperature) * gumbel

    row_idx = np.arange(logits.shape[0])
    max_z = np.max(perturbed, axis=1)
    claimed_z = perturbed[row_idx, tokens]
    margins = np.where(np.isfinite(claimed_z), max_z - claimed_z, np.inf)
    return np.maximum(margins, 0.0)


def compute_ipt_difr_log_likelihood(
    ref_logits: np.ndarray,
    claimed_tokens: np.ndarray,
    *,
    uniform_draws: np.ndarray,
    sigma_cdf: float = 1e-3,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """Token-IPT-DiFR CDF-Gaussian log-likelihood (Karvonen et al. App. B.2).

    Targets inverse-probability-transform samplers such as ``llama.cpp``.
    """
    if sigma_cdf <= 0.0:
        raise ValueError(f"sigma_cdf must be > 0, got {sigma_cdf}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0 for IPT sampling, got {temperature}")
    logits, tokens = _validate_logits_and_tokens(ref_logits, claimed_tokens)
    u = np.asarray(uniform_draws, dtype=np.float64)
    if u.ndim != 1 or u.shape[0] != logits.shape[0]:
        raise ValueError(f"uniform_draws must have shape ({logits.shape[0]},), got {u.shape}")
    if np.any((u < 0.0) | (u > 1.0)):
        raise ValueError("uniform_draws must lie in [0, 1]")

    scaled = logits / float(temperature)
    if top_k is not None or top_p is not None:
        scaled = filter_logits_top_k_top_p(scaled, top_k=top_k, top_p=top_p)
    probs = _softmax_rows(scaled)
    cdf = np.cumsum(probs, axis=1)
    cdf[:, -1] = 1.0

    row_idx = np.arange(logits.shape[0])
    c_hi = cdf[row_idx, tokens]
    c_lo = np.where(tokens > 0, cdf[row_idx, np.maximum(tokens - 1, 0)], 0.0)
    mass = norm.cdf((c_hi - u) / sigma_cdf) - norm.cdf((c_lo - u) / sigma_cdf)
    return np.log(np.maximum(mass, 0.0) + eps)


def gaussian_margin_log_likelihood(
    margins: np.ndarray,
    *,
    sigma_noise: float = 0.02,
    delta_max: float | None = None,
) -> np.ndarray:
    """Gaussian noise likelihood transform log Phi(-delta / sigma) (App. A)."""
    if sigma_noise <= 0.0:
        raise ValueError(f"sigma_noise must be > 0, got {sigma_noise}")
    arr = np.asarray(margins, dtype=np.float64)
    if delta_max is not None:
        arr = np.minimum(arr, float(delta_max))
    finite_arr = np.where(np.isfinite(arr), arr, 1e6)
    return log_ndtr(-finite_arr / float(sigma_noise))


def compute_teacher_forced_kld_nats(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
) -> float:
    """Complementary fp64 teacher-forced KL(ref || cand) in nats (P-KLD-1 style)."""
    ref = np.asarray(ref_logits, dtype=np.float64)
    cand = np.asarray(cand_logits, dtype=np.float64)
    if ref.shape != cand.shape or ref.ndim != 2:
        raise ValueError(f"ref_logits {ref.shape} and cand_logits {cand.shape} must match 2-D")
    log_p = ref - logsumexp(ref, axis=1, keepdims=True)
    log_q = cand - logsumexp(cand, axis=1, keepdims=True)
    p = np.exp(log_p)
    kl_per_pos = np.sum(p * (log_p - log_q), axis=1)
    return float(np.mean(np.maximum(kl_per_pos, 0.0)))


# ---------------------------------------------------------------------------
# Honest-null calibration, winsorized mean, and tail-pooled p99.99 detection
# ---------------------------------------------------------------------------


def pool_mean_clipped(margins: np.ndarray, *, delta_max: float) -> float:
    """Winsorize margins (including +inf) to ``delta_max`` and return mean."""
    if delta_max < 0.0 or not math.isfinite(delta_max):
        raise ValueError(f"delta_max must be finite and >= 0, got {delta_max!r}")
    arr = np.asarray(margins, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("margins must be non-empty")
    clipped = np.where(np.isfinite(arr), np.minimum(arr, delta_max), delta_max)
    return float(np.mean(clipped))


def pool_tail_p99_99(
    margins: np.ndarray,
    *,
    tail_floor: float,
    tail_cap: float,
    top_k_indices: int = 10,
) -> dict[str, Any]:
    """Tail-focused pooling (Karvonen et al. Appendix E).

    Clips scores (including +inf) at ``tail_cap`` (honest ``p99.999``), zeroes
    all scores below ``tail_floor`` (honest ``p99.99``), and averages over the
    full batch so rare large deviations stand out against benign fluctuations.
    """
    if tail_floor < 0.0 or tail_cap < tail_floor or not math.isfinite(tail_cap):
        raise ValueError(
            f"invalid tail thresholds: tail_floor={tail_floor!r}, tail_cap={tail_cap!r}"
        )
    arr = np.asarray(margins, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("margins must be non-empty")

    clipped = np.where(np.isfinite(arr), np.minimum(arr, tail_cap), tail_cap)
    if tail_floor > 0.0:
        outlier_mask = clipped >= tail_floor
    else:
        outlier_mask = clipped > 0.0
    zeroed = np.where(outlier_mask, clipped, 0.0)

    outlier_idx = np.flatnonzero(outlier_mask)
    if outlier_idx.size > 0:
        order = outlier_idx[np.argsort(-clipped[outlier_idx])]
        top_idx = order[:top_k_indices].tolist()
    else:
        top_idx = []

    return {
        "tail_pooled_score": float(np.mean(zeroed)),
        "tail_outlier_count": int(outlier_idx.size),
        "tail_outlier_rate": float(outlier_idx.size / arr.size),
        "max_clipped_margin": float(np.max(clipped)),
        "top_outlier_indices": top_idx,
    }


def calibrate_honest_null(
    honest_margin_batches: Sequence[np.ndarray],
    *,
    fpr_target: float = 0.01,
    systematic_percentile: float = 99.9,
    tail_floor_percentile: float = 99.99,
    tail_cap_percentile: float = 99.999,
) -> HonestNullCalibration:
    """Fit honest-null percentiles and FPR-calibrated batch decision thresholds.

    Excludes ``+inf`` out-of-nucleus values when estimating percentiles, then
    winsorizes ``+inf`` to the resulting threshold (Karvonen et al. §5.2).
    """
    if not honest_margin_batches:
        raise ValueError("honest_margin_batches must be non-empty")
    if not (0.0 < fpr_target < 0.5):
        raise ValueError(f"fpr_target must lie in (0, 0.5), got {fpr_target!r}")
    if not (0.0 < systematic_percentile <= 100.0 and 0.0 < tail_floor_percentile <= tail_cap_percentile <= 100.0):
        raise ValueError("percentiles must satisfy 0 < p_sys <= 100 and 0 < p_floor <= p_cap <= 100")

    batches = [np.asarray(b, dtype=np.float64).ravel() for b in honest_margin_batches]
    if any(b.size == 0 for b in batches):
        raise ValueError("every honest batch must be non-empty")

    pooled = np.concatenate(batches)
    finite_mask = np.isfinite(pooled)
    n_inf = int(np.sum(~finite_mask))
    finite = pooled[finite_mask]
    if finite.size == 0:
        raise ValueError("honest_margin_batches contains zero finite margins")

    p50, p90, p99, p99_9, p99_99, p99_999 = [
        float(v)
        for v in np.percentile(
            finite,
            [50.0, 90.0, 99.0, 99.9, 99.99, 99.999],
        )
    ]
    delta_max_sys = float(np.percentile(finite, systematic_percentile))
    tail_floor = float(np.percentile(finite, tail_floor_percentile))
    tail_cap = float(np.percentile(finite, tail_cap_percentile))

    # Avoid degenerate zero clipping cap if honest pool is 100% deterministic exact match
    if delta_max_sys <= 0.0:
        delta_max_sys = 1.0
    if tail_cap <= 0.0:
        tail_cap = max(delta_max_sys, 1.0)
    if tail_cap < tail_floor:
        tail_cap = tail_floor

    batch_means = np.array(
        [pool_mean_clipped(b, delta_max=delta_max_sys) for b in batches],
        dtype=np.float64,
    )
    batch_tails = np.array(
        [
            pool_tail_p99_99(b, tail_floor=tail_floor, tail_cap=tail_cap)["tail_pooled_score"]
            for b in batches
        ],
        dtype=np.float64,
    )
    q_pct = (1.0 - fpr_target) * 100.0
    mean_thr = float(np.percentile(batch_means, q_pct))
    tail_thr = float(np.percentile(batch_tails, q_pct))

    return HonestNullCalibration(
        n_honest_tokens=int(pooled.size),
        n_honest_batches=len(batches),
        n_inf_excluded=n_inf,
        exact_match_rate=float(np.mean(pooled == 0.0)),
        p50=p50,
        p90=p90,
        p99=p99,
        p99_9=p99_9,
        p99_99=p99_99,
        p99_999=p99_999,
        max_finite=float(np.max(finite)),
        delta_max_systematic=delta_max_sys,
        tail_floor_p99_99=tail_floor,
        tail_cap_p99_999=tail_cap,
        batch_mean_clipped_threshold=mean_thr,
        batch_tail_pooled_threshold=tail_thr,
        fpr_target=float(fpr_target),
    )


def score_prefill_parity_sequence(
    ref_logits: np.ndarray,
    claimed_tokens: np.ndarray,
    calibration: HonestNullCalibration,
    *,
    cand_logits: np.ndarray | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    sigma_noise: float = 0.02,
    top_outliers_k: int = 10,
    provenance: Mapping[str, Any] | None = None,
) -> PrefillParityReport:
    """Score one sequence/batch with Token-DiFR greedy margin + tail-pooled p99.99."""
    logits, tokens = _validate_logits_and_tokens(ref_logits, claimed_tokens)
    margins = compute_greedy_token_difr_margins(logits, tokens, top_k=top_k, top_p=top_p)

    n_tok = int(margins.size)
    exact_mask = margins == 0.0
    exact_count = int(np.sum(exact_mask))
    exact_rate = float(exact_count / n_tok)
    divergences = np.flatnonzero(~exact_mask)
    first_div = int(divergences[0]) if divergences.size > 0 else None
    n_oon = int(np.sum(~np.isfinite(margins)))

    mean_clipped = pool_mean_clipped(margins, delta_max=calibration.delta_max_systematic)
    tail_info = pool_tail_p99_99(
        margins,
        tail_floor=calibration.tail_floor_p99_99,
        tail_cap=calibration.tail_cap_p99_999,
        top_k_indices=top_outliers_k,
    )
    tail_score = float(tail_info["tail_pooled_score"])

    finite_for_pct = np.where(
        np.isfinite(margins), margins, calibration.tail_cap_p99_999
    )
    p50, p99, p99_9, p99_99 = [
        float(v) for v in np.percentile(finite_for_pct, [50.0, 99.0, 99.9, 99.99])
    ]
    max_margin = float(np.max(finite_for_pct))
    mean_gll = float(
        np.mean(
            gaussian_margin_log_likelihood(
                margins, sigma_noise=sigma_noise, delta_max=calibration.tail_cap_p99_999
            )
        )
    )

    exceeds_sys = bool(mean_clipped > calibration.batch_mean_clipped_threshold)
    exceeds_tail = bool(tail_score > calibration.batch_tail_pooled_threshold)

    if exact_count == n_tok:
        classification = "EXACT_MATCH"
    elif exceeds_sys and exceeds_tail:
        classification = "SYSTEMATIC_AND_TAIL_DRIFT"
    elif exceeds_sys:
        classification = "SYSTEMATIC_DRIFT"
    elif exceeds_tail:
        classification = "TAIL_OUTLIER_BUG"
    else:
        classification = "BENIGN_NEAR_TIE"

    ref_argmax = np.argmax(logits, axis=1)
    top_outliers: list[dict[str, Any]] = []
    worst_idx = np.argsort(-finite_for_pct)[:top_outliers_k]
    for idx in worst_idx:
        if finite_for_pct[idx] <= 0.0:
            break
        top_outliers.append(
            {
                "position": int(idx),
                "ref_token": int(ref_argmax[idx]),
                "claimed_token": int(tokens[idx]),
                "margin": float(finite_for_pct[idx]),
                "out_of_nucleus": bool(not np.isfinite(margins[idx])),
                "exceeds_p99_99": bool(finite_for_pct[idx] >= calibration.tail_floor_p99_99),
            }
        )

    kld = (
        compute_teacher_forced_kld_nats(logits, cand_logits)
        if cand_logits is not None
        else None
    )

    return PrefillParityReport(
        spec_version=DIFR_SPEC_VERSION,
        n_tokens=n_tok,
        exact_match_count=exact_count,
        exact_match_rate=exact_rate,
        first_divergence_index=first_div,
        n_out_of_nucleus=n_oon,
        mean_clipped_p99_9=mean_clipped,
        tail_pooled_p99_99=tail_score,
        tail_outlier_count=int(tail_info["tail_outlier_count"]),
        tail_outlier_rate=float(tail_info["tail_outlier_rate"]),
        p50_margin=p50,
        p99_margin=p99,
        p99_9_margin=p99_9,
        p99_99_margin=p99_99,
        max_margin=max_margin,
        mean_gaussian_ll=mean_gll,
        exceeds_systematic_threshold=exceeds_sys,
        exceeds_tail_threshold=exceeds_tail,
        classification=classification,
        top_outlier_positions=top_outliers,
        complementary_kld_nats=kld,
        provenance=dict(provenance) if provenance else {},
    )


def compute_roc_auc(
    honest_scores: Sequence[float] | np.ndarray,
    candidate_scores: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Exact tie-aware ROC-AUC and TPR@1%FPR / TPR@5%FPR (higher score = anomalous)."""
    neg = np.asarray(honest_scores, dtype=np.float64).ravel()
    pos = np.asarray(candidate_scores, dtype=np.float64).ravel()
    if neg.size == 0 or pos.size == 0:
        raise ValueError("honest_scores and candidate_scores must both be non-empty")

    # Exact Mann-Whitney U AUC with 0.5 credit for ties
    diff = pos[:, None] - neg[None, :]
    auc = float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))

    thr_01 = float(np.percentile(neg, 99.0))
    thr_05 = float(np.percentile(neg, 95.0))
    tpr_01 = float(np.mean(pos > thr_01))
    tpr_05 = float(np.mean(pos > thr_05))

    return {
        "auc": auc,
        "tpr_at_1pct_fpr": tpr_01,
        "tpr_at_5pct_fpr": tpr_05,
        "honest_mean": float(np.mean(neg)),
        "candidate_mean": float(np.mean(pos)),
        "honest_p99_threshold": thr_01,
        "n_honest": int(neg.size),
        "n_candidate": int(pos.size),
    }


# ---------------------------------------------------------------------------
# {Accept, Reject, Bonus} speculative verification diagnostics (Appendix F)
# ---------------------------------------------------------------------------


def modes_from_p_cal_sentinels(
    draft_accepted: Sequence[bool],
    *,
    bonus_flags: Sequence[bool] | None = None,
) -> list[str]:
    """Map P-CAL draft-accepted sentinels into DiFR {Accept, Reject, Bonus} modes."""
    n = len(draft_accepted)
    if bonus_flags is not None and len(bonus_flags) != n:
        raise ValueError(f"bonus_flags length {len(bonus_flags)} != {n}")
    modes: list[str] = []
    for i, acc in enumerate(draft_accepted):
        if bonus_flags is not None and bool(bonus_flags[i]):
            modes.append("Bonus")
        elif bool(acc):
            modes.append("Accept")
        else:
            modes.append("Reject")
    return modes


def _speculative_mode_distributions(
    target_logits: np.ndarray,
    draft_logits: np.ndarray,
    *,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute target q, draft p, Accept dist, Reject residual r = max(q-p, 0)/Z, and Z."""
    t_scale = max(float(temperature), 1e-6)
    q = _softmax_rows(target_logits / t_scale)
    p = _softmax_rows(draft_logits / t_scale)

    overlap = np.minimum(p, q)
    z_acc = np.sum(overlap, axis=1, keepdims=True)
    p_accept = np.where(z_acc > 0.0, overlap / np.maximum(z_acc, 1e-30), q)

    resid_unnorm = np.maximum(q - p, 0.0)
    z_rej = np.sum(resid_unnorm, axis=1, keepdims=True)
    p_reject = np.where(z_rej > 1e-15, resid_unnorm / np.maximum(z_rej, 1e-30), 0.0)

    return q, p, p_accept, p_reject, z_rej.ravel()


def verify_speculative_prefill(
    target_logits: np.ndarray,
    draft_logits: np.ndarray,
    claimed_tokens: np.ndarray,
    modes: Sequence[str],
    *,
    temperature: float = 1.0,
    greedy: bool = False,
    delta_max: float = 10.0,
    tail_floor: float = 1.5,
    tail_cap: float = 12.0,
    zero_support_eps: float = 1e-9,
    mc_samples: int = 0,
    sigma_target: float = 0.0,
    sigma_draft: float = 0.0,
    seed: int = 0,
    top_anomalies_k: int = 10,
    provenance: Mapping[str, Any] | None = None,
) -> SpeculativeVerifyReport:
    """Verify speculative-decoding sequence in one target + draft prefill pass (App. F).

    Validates each token under its recorded sampling mode in
    ``{"Accept", "Reject", "Bonus"}``:
    - ``Accept``: accepted from draft proposal (overlap ``min(p, q)``; in greedy
      mode checks both target and draft greedy margins).
    - ``Reject``: resampled from adjusted target residual ``max(q - p, 0)``
      (flags zero-support tokens where ``q(t*) <= p(t*)``!).
    - ``Bonus``: sampled directly from target ``q`` after full block acceptance
      (catches off-by-one KV-cache / RoPE bonus-position bugs).
    """
    t_logits, tokens = _validate_logits_and_tokens(
        target_logits, claimed_tokens, name="target_logits"
    )
    d_logits, _ = _validate_logits_and_tokens(
        draft_logits, claimed_tokens, name="draft_logits"
    )
    if t_logits.shape != d_logits.shape:
        raise ValueError(
            f"target_logits shape {t_logits.shape} != draft_logits shape {d_logits.shape}"
        )
    if len(modes) != tokens.shape[0]:
        raise ValueError(f"modes length {len(modes)} != n_tokens {tokens.shape[0]}")

    invalid_modes = sorted({m for m in modes if m not in _SPEC_MODE_SET})
    if invalid_modes:
        raise ValueError(
            f"invalid speculative modes {invalid_modes!r}; allowed modes are {SPEC_MODES}"
        )
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if temperature == 0.0:
        greedy = True

    n_tok = int(tokens.shape[0])
    row_idx = np.arange(n_tok)
    mode_arr = np.asarray(list(modes), dtype=object)

    target_margins = compute_greedy_token_difr_margins(t_logits, tokens)
    draft_margins = compute_greedy_token_difr_margins(d_logits, tokens)

    eff_temp = 1.0 if greedy else float(temperature)
    q, p, p_accept, p_reject, z_rej = _speculative_mode_distributions(
        t_logits, d_logits, temperature=eff_temp
    )

    q_tok = q[row_idx, tokens]
    p_tok = p[row_idx, tokens]
    acc_prob_tok = p_accept[row_idx, tokens]
    rej_prob_tok = p_reject[row_idx, tokens]
    acc_ratio = np.minimum(1.0, q_tok / np.maximum(p_tok, 1e-30))

    # Mode-specific continuous divergence score (per token, >= 0, 0 = mode-optimal)
    mode_scores = np.zeros(n_tok, dtype=np.float64)
    mode_log_probs = np.zeros(n_tok, dtype=np.float64)
    zero_support_mask = np.zeros(n_tok, dtype=bool)

    eps = 1e-12
    acc_mask = mode_arr == "Accept"
    rej_mask = mode_arr == "Reject"
    bon_mask = mode_arr == "Bonus"

    if np.any(acc_mask):
        if greedy:
            mode_scores[acc_mask] = np.minimum(
                np.maximum(target_margins[acc_mask], draft_margins[acc_mask]), delta_max
            )
        else:
            # Penalize tokens with very small acceptance ratio q/p or low overlap prob
            max_acc = np.max(p_accept[acc_mask], axis=1)
            surprisal_gap = np.log(np.maximum(max_acc, eps)) - np.log(
                np.maximum(acc_prob_tok[acc_mask], eps)
            )
            ratio_pen = -np.log(np.maximum(acc_ratio[acc_mask], eps))
            mode_scores[acc_mask] = np.minimum(
                0.25 * np.maximum(surprisal_gap, 0.0) + ratio_pen, delta_max
            )
        mode_log_probs[acc_mask] = np.log(np.maximum(acc_prob_tok[acc_mask], eps))

    if np.any(rej_mask):
        has_resid_mass = z_rej[rej_mask] > 1e-12
        # Zero-support reject: candidate emitted a token with q(t*) <= p(t*)
        zero_rej_local = has_resid_mass & (rej_prob_tok[rej_mask] <= zero_support_eps)
        rej_indices = np.flatnonzero(rej_mask)
        zero_support_mask[rej_indices[zero_rej_local]] = True

        max_rej = np.max(p_reject[rej_mask], axis=1)
        if greedy:
            # In greedy speculative verification, rejected token is target argmax
            # (which always lies in max(q-p, 0) whenever draft argmax != target argmax).
            resid_gap = np.where(
                zero_rej_local,
                delta_max,
                np.minimum(
                    np.maximum(
                        target_margins[rej_mask],
                        np.log(np.maximum(max_rej, eps))
                        - np.log(np.maximum(rej_prob_tok[rej_mask], eps)),
                    ),
                    delta_max,
                ),
            )
        else:
            # Stochastic: zero-support tokens get full delta_max penalty; valid residual
            # draws get bounded negative log-ratio vs residual entropy scale.
            resid_gap = np.where(
                zero_rej_local,
                delta_max,
                np.minimum(
                    np.maximum(
                        0.0,
                        -np.log(np.maximum(rej_prob_tok[rej_mask], eps))
                        - (
                            -np.sum(
                                p_reject[rej_mask]
                                * np.log(np.maximum(p_reject[rej_mask], eps)),
                                axis=1,
                            )
                        ),
                    ),
                    delta_max,
                ),
            )
        mode_scores[rej_mask] = resid_gap
        mode_log_probs[rej_mask] = np.log(np.maximum(rej_prob_tok[rej_mask], eps))

    if np.any(bon_mask):
        if greedy:
            mode_scores[bon_mask] = np.minimum(target_margins[bon_mask], delta_max)
        else:
            ent_q = -np.sum(q[bon_mask] * np.log(np.maximum(q[bon_mask], eps)), axis=1)
            surplus = np.maximum(0.0, -np.log(np.maximum(q_tok[bon_mask], eps)) - ent_q)
            mode_scores[bon_mask] = np.minimum(surplus, delta_max)
        mode_log_probs[bon_mask] = np.log(np.maximum(q_tok[bon_mask], eps))

    # Optional Monte Carlo noise-perturbed likelihood (Appendix F.2 / B.1)
    mc_mean_ll: float | None = None
    if mc_samples > 0 and (sigma_target > 0.0 or sigma_draft > 0.0):
        rng = np.random.default_rng(seed)
        prob_accum = np.zeros(n_tok, dtype=np.float64)
        for _ in range(mc_samples):
            t_pert = t_logits + (
                rng.normal(0.0, sigma_target, size=t_logits.shape) if sigma_target > 0.0 else 0.0
            )
            d_pert = d_logits + (
                rng.normal(0.0, sigma_draft, size=d_logits.shape) if sigma_draft > 0.0 else 0.0
            )
            q_m, _, p_acc_m, p_rej_m, _ = _speculative_mode_distributions(
                t_pert, d_pert, temperature=eff_temp
            )
            p_mode_m = np.where(
                acc_mask,
                p_acc_m[row_idx, tokens],
                np.where(rej_mask, p_rej_m[row_idx, tokens], q_m[row_idx, tokens]),
            )
            prob_accum += p_mode_m / mc_samples
        mc_mean_ll = float(np.mean(np.log(np.maximum(prob_accum, eps))))

    mode_counts = {m: int(np.sum(mode_arr == m)) for m in SPEC_MODES}
    mode_fractions = {m: float(mode_counts[m] / n_tok) for m in SPEC_MODES}

    per_mode_stats: dict[str, dict[str, Any]] = {}
    for m in SPEC_MODES:
        mask = mode_arr == m
        cnt = mode_counts[m]
        if cnt == 0:
            per_mode_stats[m] = {"count": 0}
            continue
        t_m = target_margins[mask]
        s_m = mode_scores[mask]
        tp_m = pool_tail_p99_99(s_m, tail_floor=tail_floor, tail_cap=tail_cap)
        entry: dict[str, Any] = {
            "count": cnt,
            "exact_match_rate": float(np.mean(t_m == 0.0)),
            "mean_target_margin": float(np.mean(t_m)),
            "p99_target_margin": float(np.percentile(t_m, 99.0)),
            "max_target_margin": float(np.max(t_m)),
            "mean_mode_score": float(np.mean(s_m)),
            "tail_pooled_mode_score": float(tp_m["tail_pooled_score"]),
            "mean_log_prob": float(np.mean(mode_log_probs[mask])),
        }
        if m == "Accept":
            d_m = draft_margins[mask]
            entry["mean_draft_margin"] = float(np.mean(d_m))
            entry["mean_acceptance_ratio"] = float(np.mean(acc_ratio[mask]))
            entry["low_acceptance_ratio_count"] = int(np.sum(acc_ratio[mask] < 0.1))
        elif m == "Reject":
            z_cnt = int(np.sum(zero_support_mask[mask]))
            entry["zero_support_reject_count"] = z_cnt
            entry["zero_support_reject_rate"] = float(z_cnt / cnt)
            entry["mean_residual_tv_mass"] = float(np.mean(z_rej[mask]))
            rej_argmax = np.argmax(p_reject[mask], axis=1)
            entry["residual_argmax_match_rate"] = float(np.mean(tokens[mask] == rej_argmax))
        elif m == "Bonus":
            div_cnt = int(np.sum(t_m > 0.0))
            entry["bonus_divergence_count"] = div_cnt
            entry["bonus_divergence_rate"] = float(div_cnt / cnt)
        per_mode_stats[m] = entry

    if mc_mean_ll is not None:
        per_mode_stats["mc_noise_model"] = {
            "mc_samples": int(mc_samples),
            "sigma_target": float(sigma_target),
            "sigma_draft": float(sigma_draft),
            "mean_mc_log_likelihood": mc_mean_ll,
        }

    zero_rej_total = int(np.sum(zero_support_mask))
    zero_rej_rate = float(zero_rej_total / max(1, mode_counts["Reject"]))
    mean_mode_margin = float(np.mean(mode_scores))
    tail_all = pool_tail_p99_99(mode_scores, tail_floor=tail_floor, tail_cap=tail_cap)
    tail_pooled_all = float(tail_all["tail_pooled_score"])

    # Combined anomaly score elevates zero-support Reject bugs and high-margin drift
    combined_score = float(mean_mode_margin + 2.0 * tail_pooled_all + 5.0 * zero_rej_rate)

    rej_anom = zero_rej_total > 0 and zero_rej_rate > 0.02
    bon_anom = mode_counts["Bonus"] > 0 and (
        per_mode_stats["Bonus"]["mean_mode_score"] > tail_floor
    )
    acc_anom = mode_counts["Accept"] > 0 and (
        per_mode_stats["Accept"]["mean_mode_score"] > tail_floor
    )
    n_flags = int(rej_anom) + int(bon_anom) + int(acc_anom)
    if n_flags >= 2:
        verdict = "COMBINED_SPEC_ANOMALY"
    elif rej_anom:
        verdict = "REJECT_RESIDUAL_ANOMALY"
    elif bon_anom:
        verdict = "BONUS_DRIFT_ANOMALY"
    elif acc_anom:
        verdict = "ACCEPT_DRIFT_ANOMALY"
    else:
        verdict = "PASS_SPEC_PARITY"

    worst_order = np.argsort(-mode_scores)[:top_anomalies_k]
    top_anoms: list[dict[str, Any]] = []
    t_argmax = np.argmax(t_logits, axis=1)
    for idx in worst_order:
        if mode_scores[idx] <= 0.0 and not zero_support_mask[idx]:
            break
        top_anoms.append(
            {
                "position": int(idx),
                "mode": str(mode_arr[idx]),
                "claimed_token": int(tokens[idx]),
                "target_argmax": int(t_argmax[idx]),
                "mode_score": float(mode_scores[idx]),
                "target_margin": float(target_margins[idx]),
                "zero_support_reject": bool(zero_support_mask[idx]),
            }
        )

    return SpeculativeVerifyReport(
        spec_version=DIFR_SPEC_VERSION,
        n_tokens=n_tok,
        greedy=bool(greedy),
        temperature=float(temperature),
        mode_counts=mode_counts,
        mode_fractions=mode_fractions,
        p_cal_draft_accepted_count=mode_counts["Accept"],
        per_mode_stats=per_mode_stats,
        zero_support_reject_count=zero_rej_total,
        zero_support_reject_rate=zero_rej_rate,
        combined_anomaly_score=combined_score,
        mean_mode_margin=mean_mode_margin,
        tail_pooled_mode_margin=tail_pooled_all,
        verdict=verdict,
        top_anomalies=top_anoms,
        provenance=dict(provenance) if provenance else {},
    )


# ---------------------------------------------------------------------------
# Deterministic saved logit fixture generator & loader
# ---------------------------------------------------------------------------


def _sample_realistic_llm_logits(
    rng: np.random.Generator,
    n_batches: int,
    seq_len: int,
    vocab_size: int,
) -> np.ndarray:
    """Synthesize peaked LLM logit landscapes with realistic near-ties and confident peaks."""
    base = rng.normal(-2.5, 1.3, size=(n_batches, seq_len, vocab_size))
    # Give every position a dominant top-1 logit plus a realistic top-2 gap distribution:
    # ~18% near-ties (gap 0.01..0.25), ~82% confident tokens (gap 1.2..6.5)
    near_tie = rng.random(size=(n_batches, seq_len)) < 0.18
    gap = np.where(
        near_tie,
        rng.uniform(0.01, 0.25, size=(n_batches, seq_len)),
        rng.uniform(1.2, 6.5, size=(n_batches, seq_len)),
    )
    top1_idx = rng.integers(0, vocab_size, size=(n_batches, seq_len))
    top2_idx = (top1_idx + rng.integers(1, vocab_size, size=(n_batches, seq_len))) % vocab_size

    b_idx = np.arange(n_batches)[:, None]
    s_idx = np.arange(seq_len)[None, :]
    row_max = np.max(base, axis=2)
    base[b_idx, s_idx, top2_idx] = row_max + 0.5
    base[b_idx, s_idx, top1_idx] = row_max + 0.5 + gap
    return base.astype(np.float32)


def _symmetric_4bit_quantize_logits(
    logits: np.ndarray,
    rng: np.random.Generator,
    *,
    sigma_quant_noise: float = 0.28,
) -> np.ndarray:
    """Simulate 4-bit weight/activation quantization perturbation on output logits."""
    # Per-token symmetric uniform 4-bit quantization (levels -7..7) + correlated noise
    amax = np.max(np.abs(logits), axis=-1, keepdims=True)
    scale = np.maximum(amax / 7.0, 1e-6)
    q = np.round(logits / scale) * scale
    return (q + rng.normal(0.0, sigma_quant_noise, size=logits.shape)).astype(np.float32)


def generate_synthetic_logit_fixtures(
    out_dir: Path | str,
    *,
    seed: int = 20261130,
    n_cal_batches: int = 40,
    n_eval_batches: int = 30,
    seq_len: int = 300,
    vocab_size: int = 12,
    spec_batches: int = 25,
    spec_seq_len: int = 128,
) -> dict[str, Path]:
    """Generate compact deterministic saved ``.npz`` + ``manifest.json`` logit fixtures.

    Creates:
    - Honest-null calibration split (``40 x 300 = 12,000`` tokens) with benign
      FP reduction nondeterminism (flips ~1-2% of near-ties, realistic ``p99.99``).
    - Paired eval batches (``30 x 300 = 9,000`` tokens each) for:
      1. ``honest_eval``: benign FP reduction noise.
      2. ``q4_quant``: synthetic 4-bit quantization drift (systematic).
      3. ``moe_routing_bug``: rare 1.0% intermittent MoE expert-routing corruption
         (99% identical to honest null; 1% tokens suffer large routing logit error).
    - Speculative ``{Accept, Reject, Bonus}`` batches (``25 x 128``) for:
      1. ``spec_honest``: exact Leviathan/Chen ``Accept``, ``Reject`` (``max(q-p,0)``),
         and ``Bonus`` sampling.
      2. ``spec_reject_bug``: corrupted ``Reject`` resampling from draft/raw ``q``
         instead of ``max(q-p, 0)``.
      3. ``spec_bonus_bug``: off-by-one KV-cache shift corrupting ``Bonus`` tokens.
    """
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. Honest-null calibration split
    honest_cal_logits = _sample_realistic_llm_logits(rng, n_cal_batches, seq_len, vocab_size)
    honest_cal_noise = rng.normal(0.0, 0.045, size=honest_cal_logits.shape)
    honest_cal_tokens = np.argmax(honest_cal_logits + honest_cal_noise, axis=-1).astype(np.int16)

    # 2. Paired evaluation split: honest vs 4-bit quant vs 1% MoE routing bug
    eval_ref_logits = _sample_realistic_llm_logits(rng, n_eval_batches, seq_len, vocab_size)

    honest_eval_noise = rng.normal(0.0, 0.045, size=eval_ref_logits.shape)
    honest_eval_tokens = np.argmax(eval_ref_logits + honest_eval_noise, axis=-1).astype(np.int16)

    q4_cand_logits = _symmetric_4bit_quantize_logits(eval_ref_logits, rng, sigma_quant_noise=0.28)
    q4_tokens = np.argmax(q4_cand_logits, axis=-1).astype(np.int16)

    # Rare 1% intermittent MoE expert-routing bug: 99% benign honest noise,
    # 1% positions (3 per 300-token batch) suffer corrupted expert gather that
    # misroutes a confident token (margin ~1.5-6.0) while 99% stay honest.
    moe_pert = eval_ref_logits + rng.normal(0.0, 0.045, size=eval_ref_logits.shape)
    moe_bug_mask = np.zeros((n_eval_batches, seq_len), dtype=bool)
    for b in range(n_eval_batches):
        n_bug = max(3, int(round(0.01 * seq_len)))
        # Prefer confident positions so routing bug leaves a true non-tie signature
        top2_vals = np.partition(eval_ref_logits[b], -2, axis=-1)[:, -2:]
        gaps = top2_vals[:, 1] - top2_vals[:, 0]
        confident_pos = np.flatnonzero(gaps >= 1.0)
        pool = confident_pos if confident_pos.size >= n_bug else np.arange(seq_len)
        bug_pos = rng.choice(pool, size=n_bug, replace=False)
        moe_bug_mask[b, bug_pos] = True
        for pos in bug_pos:
            order = np.argsort(eval_ref_logits[b, pos])
            top1 = int(order[-1])
            # Wrong expert boosts a runner-up / non-top-1 token past top1
            wrong = int(order[-2]) if rng.random() < 0.7 else int(order[-3])
            gap_here = float(eval_ref_logits[b, pos, top1] - eval_ref_logits[b, pos, wrong])
            moe_pert[b, pos, wrong] = moe_pert[b, pos, top1] + max(0.5, 0.3 * gap_here)
    moe_tokens = np.argmax(moe_pert, axis=-1).astype(np.int16)

    # 3. Speculative {Accept, Reject, Bonus} batches (stochastic T=1.0)
    spec_target_logits = _sample_realistic_llm_logits(rng, spec_batches, spec_seq_len, vocab_size)
    # Draft model correlates with target but has moderate draft discrepancy
    spec_draft_logits = (
        spec_target_logits + rng.normal(0.0, 0.75, size=spec_target_logits.shape)
    ).astype(np.float32)

    spec_honest_tokens = np.zeros((spec_batches, spec_seq_len), dtype=np.int16)
    spec_reject_bug_tokens = np.zeros((spec_batches, spec_seq_len), dtype=np.int16)
    spec_bonus_bug_tokens = np.zeros((spec_batches, spec_seq_len), dtype=np.int16)
    # Encoded modes: 0=Accept, 1=Reject, 2=Bonus
    spec_modes_code = np.zeros((spec_batches, spec_seq_len), dtype=np.int8)

    for b in range(spec_batches):
        q, p, _, p_rej, z_rej = _speculative_mode_distributions(
            spec_target_logits[b].astype(np.float64),
            spec_draft_logits[b].astype(np.float64),
            temperature=1.0,
        )
        pos = 0
        block_k = 4
        while pos < spec_seq_len:
            all_accepted = True
            for step in range(block_k):
                if pos >= spec_seq_len:
                    break
                draft_tok = int(rng.choice(vocab_size, p=p[pos]))
                accept_prob = min(1.0, float(q[pos, draft_tok] / max(p[pos, draft_tok], 1e-30)))
                if rng.random() < accept_prob or z_rej[pos] <= 1e-12:
                    spec_modes_code[b, pos] = 0  # Accept
                    spec_honest_tokens[b, pos] = draft_tok
                    spec_reject_bug_tokens[b, pos] = draft_tok
                    spec_bonus_bug_tokens[b, pos] = draft_tok
                    pos += 1
                else:
                    spec_modes_code[b, pos] = 1  # Reject
                    resid_p = p_rej[pos] / np.sum(p_rej[pos])
                    honest_tok = int(rng.choice(vocab_size, p=resid_p))
                    spec_honest_tokens[b, pos] = honest_tok
                    spec_bonus_bug_tokens[b, pos] = honest_tok
                    # Buggy reject resamples from draft p instead of max(q-p, 0)
                    # (frequently landing on q <= p zero-support region!)
                    spec_reject_bug_tokens[b, pos] = draft_tok
                    pos += 1
                    all_accepted = False
                    break
            if all_accepted and pos < spec_seq_len:
                spec_modes_code[b, pos] = 2  # Bonus
                honest_bonus = int(rng.choice(vocab_size, p=q[pos]))
                spec_honest_tokens[b, pos] = honest_bonus
                spec_reject_bug_tokens[b, pos] = honest_bonus
                # Buggy bonus uses shifted next-position target logits (off-by-one KV bug)
                shifted_pos = (pos + 1) % spec_seq_len
                spec_bonus_bug_tokens[b, pos] = int(np.argmax(spec_target_logits[b, shifted_pos]))
                pos += 1

    npz_path = target_dir / "synthetic_logit_fixtures.npz"
    np.savez_compressed(
        npz_path,
        honest_cal_logits=honest_cal_logits.astype(np.float16),
        honest_cal_tokens=honest_cal_tokens,
        eval_ref_logits=eval_ref_logits.astype(np.float16),
        honest_eval_tokens=honest_eval_tokens,
        q4_cand_logits=q4_cand_logits.astype(np.float16),
        q4_tokens=q4_tokens,
        moe_tokens=moe_tokens,
        moe_bug_mask=moe_bug_mask,
        spec_target_logits=spec_target_logits.astype(np.float16),
        spec_draft_logits=spec_draft_logits.astype(np.float16),
        spec_modes_code=spec_modes_code,
        spec_honest_tokens=spec_honest_tokens,
        spec_reject_bug_tokens=spec_reject_bug_tokens,
        spec_bonus_bug_tokens=spec_bonus_bug_tokens,
    )

    h = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    manifest = {
        "schema": "epyc.benchmark.difr_logit_fixtures.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "npz_file": npz_path.name,
        "npz_sha256": h,
        "npz_size_bytes": npz_path.stat().st_size,
        "shapes": {
            "honest_cal_logits": [n_cal_batches, seq_len, vocab_size],
            "eval_ref_logits": [n_eval_batches, seq_len, vocab_size],
            "spec_target_logits": [spec_batches, spec_seq_len, vocab_size],
        },
        "spec_mode_encoding": {"0": "Accept", "1": "Reject", "2": "Bonus"},
        "arms": {
            "honest_cal": "Benign FP reduction nondeterminism (sigma=0.045) for null calibration",
            "honest_eval": "Held-out benign FP reduction nondeterminism (sigma=0.045)",
            "q4_quant": "Synthetic 4-bit symmetric quantization + sigma=0.28 noise",
            "moe_routing_bug": "99% benign honest + 1.0% intermittent MoE expert-routing corruption",
            "spec_honest": "Exact Leviathan/Chen {Accept, Reject, Bonus} speculative decoding",
            "spec_reject_bug": "Corrupted Reject resampling from draft p instead of max(q-p, 0)",
            "spec_bonus_bug": "Off-by-one KV-cache shift corrupting Bonus tokens",
        },
    }
    manifest_path = target_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"npz": npz_path, "manifest": manifest_path}


def load_logit_fixture(npz_path: Path | str) -> dict[str, np.ndarray]:
    """Load a saved ``.npz`` logit fixture bundle as float32/int arrays."""
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Logit fixture not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        out: dict[str, np.ndarray] = {}
        for k in data.files:
            arr = data[k]
            if arr.dtype == np.float16:
                out[k] = arr.astype(np.float32)
            else:
                out[k] = arr
    return out


def decode_spec_modes(mode_codes: np.ndarray) -> list[str]:
    """Decode integer mode codes {0: Accept, 1: Reject, 2: Bonus}."""
    arr = np.asarray(mode_codes, dtype=np.int64).ravel()
    if np.any((arr < 0) | (arr >= len(SPEC_MODES))):
        raise ValueError(f"mode codes out of range [0, {len(SPEC_MODES) - 1}]")
    return [SPEC_MODES[int(c)] for c in arr]


def evaluate_saved_fixture_suite(npz_path: Path | str) -> dict[str, Any]:
    """Run full Token-DiFR + tail-pooled p99.99 + speculative verification on a saved fixture."""
    fx = load_logit_fixture(npz_path)
    cal_margins = [
        compute_greedy_token_difr_margins(fx["honest_cal_logits"][i], fx["honest_cal_tokens"][i])
        for i in range(fx["honest_cal_logits"].shape[0])
    ]
    cal = calibrate_honest_null(cal_margins, fpr_target=0.01)

    eval_ref = fx["eval_ref_logits"]
    n_eval = eval_ref.shape[0]

    honest_reports = [
        score_prefill_parity_sequence(eval_ref[i], fx["honest_eval_tokens"][i], cal)
        for i in range(n_eval)
    ]
    q4_reports = [
        score_prefill_parity_sequence(
            eval_ref[i],
            fx["q4_tokens"][i],
            cal,
            cand_logits=fx["q4_cand_logits"][i] if "q4_cand_logits" in fx else None,
        )
        for i in range(n_eval)
    ]
    moe_reports = [
        score_prefill_parity_sequence(eval_ref[i], fx["moe_tokens"][i], cal)
        for i in range(n_eval)
    ]

    q4_mean_auc = compute_roc_auc(
        [r.mean_clipped_p99_9 for r in honest_reports],
        [r.mean_clipped_p99_9 for r in q4_reports],
    )
    q4_tail_auc = compute_roc_auc(
        [r.tail_pooled_p99_99 for r in honest_reports],
        [r.tail_pooled_p99_99 for r in q4_reports],
    )
    moe_exact_auc = compute_roc_auc(
        [1.0 - r.exact_match_rate for r in honest_reports],
        [1.0 - r.exact_match_rate for r in moe_reports],
    )
    moe_mean_auc = compute_roc_auc(
        [r.mean_clipped_p99_9 for r in honest_reports],
        [r.mean_clipped_p99_9 for r in moe_reports],
    )
    moe_tail_auc = compute_roc_auc(
        [r.tail_pooled_p99_99 for r in honest_reports],
        [r.tail_pooled_p99_99 for r in moe_reports],
    )

    spec_summary: dict[str, Any] = {}
    if "spec_target_logits" in fx:
        n_spec = fx["spec_target_logits"].shape[0]
        hon_spec = [
            verify_speculative_prefill(
                fx["spec_target_logits"][i],
                fx["spec_draft_logits"][i],
                fx["spec_honest_tokens"][i],
                decode_spec_modes(fx["spec_modes_code"][i]),
                temperature=1.0,
                greedy=False,
            )
            for i in range(n_spec)
        ]
        rej_spec = [
            verify_speculative_prefill(
                fx["spec_target_logits"][i],
                fx["spec_draft_logits"][i],
                fx["spec_reject_bug_tokens"][i],
                decode_spec_modes(fx["spec_modes_code"][i]),
                temperature=1.0,
                greedy=False,
            )
            for i in range(n_spec)
        ]
        bon_spec = [
            verify_speculative_prefill(
                fx["spec_target_logits"][i],
                fx["spec_draft_logits"][i],
                fx["spec_bonus_bug_tokens"][i],
                decode_spec_modes(fx["spec_modes_code"][i]),
                temperature=1.0,
                greedy=False,
            )
            for i in range(n_spec)
        ]
        spec_summary = {
            "honest_zero_support_reject_total": sum(r.zero_support_reject_count for r in hon_spec),
            "reject_bug_zero_support_reject_total": sum(r.zero_support_reject_count for r in rej_spec),
            "reject_bug_auc": compute_roc_auc(
                [r.combined_anomaly_score for r in hon_spec],
                [r.combined_anomaly_score for r in rej_spec],
            ),
            "bonus_bug_auc": compute_roc_auc(
                [r.per_mode_stats["Bonus"].get("mean_target_margin", 0.0) for r in hon_spec if r.mode_counts["Bonus"] > 0],
                [r.per_mode_stats["Bonus"].get("mean_target_margin", 0.0) for r in bon_spec if r.mode_counts["Bonus"] > 0],
            ),
        }

    return {
        "spec_version": DIFR_SPEC_VERSION,
        "fixture_path": str(Path(npz_path).resolve()),
        "calibration": asdict(cal),
        "q4_quant": {
            "mean_clipped_p99_9_roc": q4_mean_auc,
            "tail_pooled_p99_99_roc": q4_tail_auc,
            "mean_complementary_kld_nats": float(
                np.mean([r.complementary_kld_nats for r in q4_reports if r.complementary_kld_nats is not None])
            )
            if any(r.complementary_kld_nats is not None for r in q4_reports)
            else None,
            "mean_exact_match_rate": float(np.mean([r.exact_match_rate for r in q4_reports])),
        },
        "moe_routing_bug": {
            "exact_match_binary_roc": moe_exact_auc,
            "mean_clipped_p99_9_roc": moe_mean_auc,
            "tail_pooled_p99_99_roc": moe_tail_auc,
            "mean_exact_match_rate": float(np.mean([r.exact_match_rate for r in moe_reports])),
        },
        "honest_eval": {
            "mean_exact_match_rate": float(np.mean([r.exact_match_rate for r in honest_reports])),
            "classifications": {
                c: sum(1 for r in honest_reports if r.classification == c)
                for c in sorted({r.classification for r in honest_reports})
            },
        },
        "speculative_verification": spec_summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Single-pass Token-DiFR prefill parity & speculative verification CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-fixtures", help="Generate saved synthetic logit fixtures.")
    p_gen.add_argument("--out-dir", type=Path, required=True)
    p_gen.add_argument("--seed", type=int, default=20261130)

    p_eval = sub.add_parser("eval-fixture", help="Evaluate a saved .npz logit fixture bundle.")
    p_eval.add_argument("--fixture", type=Path, required=True)
    p_eval.add_argument("--out", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.command == "generate-fixtures":
        paths = generate_synthetic_logit_fixtures(args.out_dir, seed=args.seed)
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
        return 0

    if args.command == "eval-fixture":
        res = evaluate_saved_fixture_suite(args.fixture)
        text = json.dumps(res, indent=2, sort_keys=True) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
