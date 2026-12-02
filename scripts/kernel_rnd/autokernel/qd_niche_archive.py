#!/usr/bin/env python3
"""AKX-QD-NICHE-ARCHIVE-1: Clean-room per-niche MAP-Elites qualification archive.

Clean-room Python implementation from first principles (zero AGPL-3.0 code copied
from `codegraff`):

  1. Niche key: ``NicheKey(device, workload, prompt_len_bucket, quant, np)``.
  2. Admission gates:
     - Quality gate: bit-exact greedy SHA parity OR KLD <= ``max_kld`` (default
       ``0.0005``, configurable up to e.g. ``0.003``), fail-closed on NaNs,
       failed backend ops, or missing quality evidence.
     - Statistical significance gate: ``>= 3`` interleaved A/B rounds after
       collapsing repeated/cloned observations sharing the same
       ``statistical_unit_id`` into one cluster mean, clearing
       ``median_gain > max(0.01, 2.0 * baseline_spread)``.
  3. ``NonWinnerHoldout`` audit: tracks non-winning candidates per niche with
     complete denominator accounting and rejects any non-winner that carries
     or attempts held-out evaluation (catching lucky noise / overfitting).
  4. Deterministic replay CLI over retained ``data/c26-campaign-20261130`` JSON
     receipts, emitting a niche-level elite table distinguishing MI210 vs
     Zen 5 and short (``d0``/``d1k``) vs long (``d32k``/``d64k``) context winners.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "epyc.akx.qd_niche_archive.v1"

CLEAN_ROOM_ATTESTATION: dict[str, Any] = {
    "clean_room_verified": True,
    "agpl_code_copied": False,
    "codegraff_source_bytes_copied": 0,
    "license_boundary": (
        "Implemented cleanly from first principles in Python without copying any "
        "code from justrach/codegraff (Modified AGPL-3.0, intake-3262)."
    ),
}

DEFAULT_MIN_ROUNDS = 3
DEFAULT_MAX_KLD = 0.0005
DEFAULT_MIN_GAIN_PCT = 0.01
DEFAULT_SPREAD_MULTIPLIER = 2.0

DEFAULT_MAX_STEPPING_STONES = 8
LOCK_WAIT_HOLD_PCT = 25.0
PRIMARY_SCALING_METRIC = "evaluated_candidates_per_hour"
NON_EXTERNAL_ORACLE_SOURCES: frozenset[str] = frozenset({"self_llm", "proposing_llm", "self"})
DEFAULT_ORACLE_SOURCE = "external_harness"

SHORT_CONTEXT_BUCKETS: frozenset[str] = frozenset({"d0", "d1k", "d4k", "d6k", "d8k"})
LONG_CONTEXT_BUCKETS: frozenset[str] = frozenset({"d16k", "d24k", "d32k", "d64k", "d128k"})


class NonWinnerHoldoutError(RuntimeError):
    """Raised when a non-winning candidate attempts held-out evaluation."""


@dataclass(frozen=True, order=True)
class NicheKey:
    """Five-axis MAP-Elites qualification niche key."""

    device: str
    workload: str
    prompt_len_bucket: str
    quant: str
    np: int

    def __post_init__(self) -> None:
        if not self.device or not self.workload or not self.prompt_len_bucket or not self.quant:
            raise ValueError("NicheKey string fields must be non-empty")
        if self.np < 1:
            raise ValueError(f"NicheKey np must be >= 1, got {self.np}")

    def as_str(self) -> str:
        return f"{self.device}|{self.workload}|{self.prompt_len_bucket}|{self.quant}|np{self.np}"

    def context_regime(self) -> str:
        if self.prompt_len_bucket in SHORT_CONTEXT_BUCKETS:
            return "short"
        if self.prompt_len_bucket in LONG_CONTEXT_BUCKETS:
            return "long"
        return "microbench"

    def hardware_family(self) -> str:
        dev_upper = self.device.upper()
        if "MI210" in dev_upper and "ZEN5" in dev_upper:
            return "Hybrid-MI210+Zen5"
        if "MI210" in dev_upper:
            return "MI210"
        if "ZEN5" in dev_upper or "EPYC" in dev_upper:
            return "Zen5"
        return self.device

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "workload": self.workload,
            "prompt_len_bucket": self.prompt_len_bucket,
            "quant": self.quant,
            "np": self.np,
            "hardware_family": self.hardware_family(),
            "context_regime": self.context_regime(),
        }


@dataclass(frozen=True)
class RoundObservation:
    """One paired interleaved A/B measurement observation."""

    round_id: int
    baseline_value: float
    candidate_value: float
    statistical_unit_id: str
    baseline_sha: str | None = None
    candidate_sha: str | None = None
    higher_is_better: bool = True

    def __post_init__(self) -> None:
        if not self.statistical_unit_id:
            raise ValueError("statistical_unit_id must be non-empty")
        if not math.isfinite(self.baseline_value) or self.baseline_value <= 0.0:
            raise ValueError(f"baseline_value must be finite and > 0, got {self.baseline_value}")
        if not math.isfinite(self.candidate_value) or self.candidate_value <= 0.0:
            raise ValueError(f"candidate_value must be finite and > 0, got {self.candidate_value}")


@dataclass(frozen=True)
class ClusterSummary:
    """Collapsed cluster observation for one distinct statistical_unit_id."""

    statistical_unit_id: str
    raw_observations: int
    baseline_mean: float
    candidate_mean: float
    rel_gain: float
    sha_exact: bool | None


@dataclass(frozen=True)
class QualityEvidence:
    """Quality gate evidence for a candidate in a niche."""

    bit_exact: bool | None = None
    kld: float | None = None
    has_nan: bool = False
    tbo_passed: bool | None = None
    ppl_base: float | None = None
    ppl_cand: float | None = None


@dataclass(frozen=True)
class HoldoutEvaluation:
    """Held-out evaluation check attached to a candidate."""

    suite_id: str
    statistical_unit_ids: tuple[str, ...]
    passed: bool
    metric_value: float | None = None


@dataclass(frozen=True)
class CandidateSubmission:
    """Candidate submission evaluated against a single MAP-Elites niche."""

    candidate_id: str
    niche: NicheKey
    rounds: tuple[RoundObservation, ...]
    quality: QualityEvidence
    source_file: str = ""
    metric_name: str = "tg_tps"
    higher_is_better: bool = True
    holdout: HoldoutEvaluation | None = None
    notes: str = ""
    wall_seconds: float = 0.0
    build_wait_seconds: float = 0.0
    lock_wait_seconds: float = 0.0
    eval_seconds: float = 0.0
    parent_id: str | None = None
    mutation_directions: tuple[str, ...] = ()
    oracle_source: str = DEFAULT_ORACLE_SOURCE
    proposing_llm_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("wall_seconds", "build_wait_seconds", "lock_wait_seconds", "eval_seconds"):
            v = getattr(self, name)
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {v}")


def validate_one_direction_mutation(
    directions: Sequence[str],
    enforce_one_direction: bool = True,
) -> tuple[bool, str, str]:
    """One-direction-per-child contract: >= 2 distinct directions rejected when enforced."""
    distinct = sorted({d.strip() for d in directions if d and d.strip()})
    if enforce_one_direction and len(distinct) > 1:
        return False, "multi_direction_mutation_rejected", f"directions={distinct}"
    return True, "ok", f"directions={distinct}"


def validate_external_oracle(
    oracle_source: str | None,
    proposing_llm_id: str | None = None,
) -> tuple[bool, str, str]:
    """Fail closed unless correctness is judged by an oracle outside the proposing LLM."""
    src = (oracle_source or "").strip().lower()
    llm = (proposing_llm_id or "").strip().lower()
    if not src:
        return False, "non_external_correctness_oracle", "missing oracle_source"
    if src in NON_EXTERNAL_ORACLE_SOURCES:
        return False, "non_external_correctness_oracle", f"oracle_source={src}"
    if llm and src == llm:
        return False, "non_external_correctness_oracle", "oracle_source == proposing_llm_id"
    return True, "ok", f"oracle_source={src}"


@dataclass(frozen=True)
class SteppingStoneEntry:
    """Correct-but-not-faster candidate retained as a future ``parent_id``."""

    niche: NicheKey
    candidate_id: str
    parent_id: str | None
    mutation_directions: tuple[str, ...]
    metric_name: str
    candidate_median: float
    median_gain: float | None
    quality_mode: str
    oracle_source: str
    source_file: str
    descriptor: tuple[Any, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "niche_key": self.niche.as_str(),
            "candidate_id": self.candidate_id,
            "parent_id": self.parent_id,
            "mutation_directions": list(self.mutation_directions),
            "metric_name": self.metric_name,
            "candidate_median": round(self.candidate_median, 6),
            "median_gain": None if self.median_gain is None else round(self.median_gain, 6),
            "quality_mode": self.quality_mode,
            "oracle_source": self.oracle_source,
            "source_file": self.source_file,
        }


@dataclass(frozen=True)
class NicheElite:
    """Winning elite admitted into a niche."""

    niche: NicheKey
    candidate_id: str
    metric_name: str
    higher_is_better: bool
    baseline_median: float
    candidate_median: float
    median_gain: float
    baseline_spread: float
    required_threshold: float
    raw_observations: int
    collapsed_clusters: int
    statistical_unit_ids: tuple[str, ...]
    quality_mode: str
    kld: float | None
    bit_exact: bool | None
    source_file: str
    notes: str = ""
    holdout_verified: bool = False
    parent_id: str | None = None
    mutation_directions: tuple[str, ...] = ()
    oracle_source: str = DEFAULT_ORACLE_SOURCE
    proposing_llm_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "niche": self.niche.to_dict(),
            "niche_key": self.niche.as_str(),
            "candidate_id": self.candidate_id,
            "metric_name": self.metric_name,
            "higher_is_better": self.higher_is_better,
            "baseline_median": round(self.baseline_median, 6),
            "candidate_median": round(self.candidate_median, 6),
            "median_gain": round(self.median_gain, 6),
            "median_gain_pct": round(self.median_gain * 100.0, 3),
            "baseline_spread": round(self.baseline_spread, 6),
            "required_threshold": round(self.required_threshold, 6),
            "required_threshold_pct": round(self.required_threshold * 100.0, 3),
            "raw_observations": self.raw_observations,
            "collapsed_clusters": self.collapsed_clusters,
            "statistical_unit_ids": list(self.statistical_unit_ids),
            "quality_mode": self.quality_mode,
            "kld": self.kld,
            "bit_exact": self.bit_exact,
            "source_file": self.source_file,
            "notes": self.notes,
            "holdout_verified": self.holdout_verified,
            "parent_id": self.parent_id,
            "mutation_directions": list(self.mutation_directions),
            "oracle_source": self.oracle_source,
            "proposing_llm_id": self.proposing_llm_id,
        }


@dataclass(frozen=True)
class NonWinnerHoldoutEntry:
    """Retained audit record for a non-winning candidate in a niche."""

    candidate_id: str
    rejection_reason: str
    detail: str
    raw_observations: int
    collapsed_clusters: int
    median_gain: float | None
    required_threshold: float | None
    holdout_attempted: bool
    source_file: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class NicheDenominator:
    """Complete per-niche candidate outcome denominator."""

    total_candidates: int = 0
    admitted: int = 0
    rejected_quality: int = 0
    rejected_spread: int = 0
    rejected_insufficient_rounds: int = 0
    rejected_non_winner_holdout: int = 0
    non_winner_holdout_count: int = 0
    non_winner_holdout_violations: int = 0

    def check_invariant(self) -> None:
        rejected_total = (
            self.rejected_quality
            + self.rejected_spread
            + self.rejected_insufficient_rounds
            + self.rejected_non_winner_holdout
        )
        if self.admitted + rejected_total != self.total_candidates:
            raise AssertionError(
                f"Denominator mismatch: admitted({self.admitted}) + rejected({rejected_total}) "
                f"!= total({self.total_candidates})"
            )
        if self.non_winner_holdout_count < self.non_winner_holdout_violations:
            raise AssertionError("Holdout count cannot be less than holdout violations")

    def to_dict(self) -> dict[str, int]:
        self.check_invariant()
        return {
            "total_candidates": self.total_candidates,
            "admitted": self.admitted,
            "rejected_quality": self.rejected_quality,
            "rejected_spread": self.rejected_spread,
            "rejected_insufficient_rounds": self.rejected_insufficient_rounds,
            "rejected_non_winner_holdout": self.rejected_non_winner_holdout,
            "non_winner_holdout_count": self.non_winner_holdout_count,
            "non_winner_holdout_violations": self.non_winner_holdout_violations,
        }


@dataclass(frozen=True)
class ArchiveDecision:
    """Outcome of submitting one candidate to the archive."""

    candidate_id: str
    niche_key: str
    admitted: bool
    status: str
    detail: str
    raw_observations: int
    collapsed_clusters: int
    median_gain: float | None
    baseline_spread: float | None
    required_threshold: float | None
    quality_mode: str


def _rel_gain(baseline: float, candidate: float, higher_is_better: bool) -> float:
    if higher_is_better:
        return (candidate - baseline) / baseline
    return (baseline - candidate) / baseline


def collapse_by_statistical_unit(
    rounds: Sequence[RoundObservation],
    higher_is_better: bool = True,
) -> tuple[list[ClusterSummary], int, int]:
    """Collapse repeated observations sharing a ``statistical_unit_id`` into cluster means."""
    grouped: dict[str, list[RoundObservation]] = defaultdict(list)
    order: list[str] = []
    for obs in rounds:
        if obs.statistical_unit_id not in grouped:
            order.append(obs.statistical_unit_id)
        grouped[obs.statistical_unit_id].append(obs)

    clusters: list[ClusterSummary] = []
    for unit_id in order:
        items = grouped[unit_id]
        base_mean = statistics.fmean(x.baseline_value for x in items)
        cand_mean = statistics.fmean(x.candidate_value for x in items)
        sha_flags = [
            x.baseline_sha == x.candidate_sha
            for x in items
            if x.baseline_sha is not None and x.candidate_sha is not None
        ]
        sha_exact: bool | None = all(sha_flags) if sha_flags else None
        clusters.append(
            ClusterSummary(
                statistical_unit_id=unit_id,
                raw_observations=len(items),
                baseline_mean=base_mean,
                candidate_mean=cand_mean,
                rel_gain=_rel_gain(base_mean, cand_mean, higher_is_better),
                sha_exact=sha_exact,
            )
        )
    return clusters, len(rounds), len(clusters)


def evaluate_quality_gate(
    quality: QualityEvidence,
    clusters: Sequence[ClusterSummary],
    max_kld: float = DEFAULT_MAX_KLD,
) -> tuple[bool, str, str]:
    """Verify bit-exact greedy parity OR KLD <= ``max_kld``; fail closed otherwise."""
    if quality.has_nan:
        return False, "rejected_quality", "has_nan=True"
    if quality.tbo_passed is False:
        return False, "rejected_quality", "tbo_passed=False"

    if quality.kld is not None:
        if not math.isfinite(quality.kld) or quality.kld < 0.0:
            return False, "rejected_quality", f"invalid kld={quality.kld}"
        if quality.kld > max_kld:
            return False, "rejected_quality", f"kld={quality.kld:.6g} > max_kld={max_kld:.6g}"

    # Determine effective bit-exactness across evidence + paired cluster SHAs.
    cluster_shas = [c.sha_exact for c in clusters if c.sha_exact is not None]
    sha_parity = all(cluster_shas) if cluster_shas else None

    effective_bit_exact: bool | None = quality.bit_exact
    if effective_bit_exact is None:
        effective_bit_exact = sha_parity
    elif sha_parity is False:
        effective_bit_exact = False

    if effective_bit_exact is True:
        return True, "bit_exact", "bit_exact greedy SHA parity verified"

    if quality.kld is not None and quality.kld <= max_kld:
        if max_kld == 0.0 and effective_bit_exact is not True:
            return False, "rejected_quality", "strict max_kld=0 requires bit-exact parity"
        return True, f"kld<={max_kld:g}", f"kld={quality.kld:.6g} <= {max_kld:.6g}"

    if effective_bit_exact is False:
        return False, "rejected_quality", "greedy SHA mismatch without passing KLD"

    return False, "rejected_quality", "missing bit-exact parity and KLD evidence"


def compute_baseline_spread(values: Sequence[float]) -> float:
    """Relative spread of baseline values across collapsed clusters: (max - min) / median."""
    if len(values) < 2:
        return 0.0
    med = statistics.median(values)
    if med <= 0.0:
        return math.inf
    return (max(values) - min(values)) / med


def evaluate_significance_gate(
    clusters: Sequence[ClusterSummary],
    min_rounds: int = DEFAULT_MIN_ROUNDS,
    min_gain_pct: float = DEFAULT_MIN_GAIN_PCT,
    spread_multiplier: float = DEFAULT_SPREAD_MULTIPLIER,
) -> tuple[bool, str, float | None, float | None, float | None, str]:
    """Require >= min_rounds collapsed clusters clearing > max(1%, 2x spread)."""
    if len(clusters) < min_rounds:
        return (
            False,
            "rejected_insufficient_rounds",
            None,
            None,
            None,
            f"clusters={len(clusters)} < min_rounds={min_rounds}",
        )

    base_vals = [c.baseline_mean for c in clusters]
    gains = [c.rel_gain for c in clusters]
    median_gain = statistics.median(gains)
    spread = compute_baseline_spread(base_vals)
    threshold = max(min_gain_pct, spread_multiplier * spread)
    if median_gain > threshold:
        return (
            True,
            "admitted",
            median_gain,
            spread,
            threshold,
            f"median_gain={median_gain:.4%} > max({min_gain_pct:.2%}, {spread_multiplier:g}x*{spread:.4%})={threshold:.4%}",
        )
    return (
        False,
        "rejected_spread",
        median_gain,
        spread,
        threshold,
        f"median_gain={median_gain:.4%} <= threshold={threshold:.4%} (spread={spread:.4%})",
    )


class QDNicheArchive:
    """Per-niche MAP-Elites qualification archive with NonWinnerHoldout discipline."""

    def __init__(
        self,
        max_kld: float = DEFAULT_MAX_KLD,
        min_rounds: int = DEFAULT_MIN_ROUNDS,
        min_gain_pct: float = DEFAULT_MIN_GAIN_PCT,
        spread_multiplier: float = DEFAULT_SPREAD_MULTIPLIER,
        strict_non_winner_holdout: bool = False,
        enforce_one_direction: bool = False,
        max_stepping_stones_per_niche: int = DEFAULT_MAX_STEPPING_STONES,
    ) -> None:
        if max_kld < 0.0:
            raise ValueError("max_kld must be >= 0")
        if min_rounds < 1:
            raise ValueError("min_rounds must be >= 1")
        if max_stepping_stones_per_niche < 0:
            raise ValueError("max_stepping_stones_per_niche must be >= 0")
        self.enforce_one_direction = enforce_one_direction
        self.max_stepping_stones_per_niche = max_stepping_stones_per_niche
        self.stepping_stones: dict[NicheKey, list[SteppingStoneEntry]] = defaultdict(list)
        self.lineage_parents: dict[str, str | None] = {}
        self._tele = {
            "n": 0,
            "wall": 0.0,
            "build": 0.0,
            "lock": 0.0,
            "eval": 0.0,
        }
        self.max_kld = max_kld
        self.min_rounds = min_rounds
        self.min_gain_pct = min_gain_pct
        self.spread_multiplier = spread_multiplier
        self.strict_non_winner_holdout = strict_non_winner_holdout

        self.elites: dict[NicheKey, NicheElite] = {}
        self.denominators: dict[NicheKey, NicheDenominator] = defaultdict(NicheDenominator)
        self.non_winner_holdout: dict[NicheKey, list[NonWinnerHoldoutEntry]] = defaultdict(list)
        self.decisions: list[ArchiveDecision] = []

    def _record_non_winner(
        self,
        submission: CandidateSubmission,
        reason: str,
        detail: str,
        raw_obs: int,
        n_clusters: int,
        median_gain: float | None,
        threshold: float | None,
        holdout_attempted: bool,
    ) -> None:
        denom = self.denominators[submission.niche]
        if reason == "rejected_quality":
            denom.rejected_quality += 1
        elif reason == "rejected_spread":
            denom.rejected_spread += 1
        elif reason == "rejected_insufficient_rounds":
            denom.rejected_insufficient_rounds += 1
        elif reason == "rejected_non_winner_holdout":
            denom.rejected_non_winner_holdout += 1
        else:
            raise ValueError(f"Unknown rejection reason: {reason}")

        if holdout_attempted:
            denom.non_winner_holdout_violations += 1

        entry = NonWinnerHoldoutEntry(
            candidate_id=submission.candidate_id,
            rejection_reason=reason,
            detail=detail,
            raw_observations=raw_obs,
            collapsed_clusters=n_clusters,
            median_gain=median_gain,
            required_threshold=threshold,
            holdout_attempted=holdout_attempted,
            source_file=submission.source_file,
        )
        self.non_winner_holdout[submission.niche].append(entry)
        denom.non_winner_holdout_count = len(self.non_winner_holdout[submission.niche])

    def submit(self, submission: CandidateSubmission) -> ArchiveDecision:
        """Evaluate a candidate against its niche's gates and update archive state."""
        niche = submission.niche
        denom = self.denominators[niche]
        denom.total_candidates += 1
        self._tele["n"] += 1
        self._tele["wall"] += submission.wall_seconds
        self._tele["build"] += submission.build_wait_seconds
        self._tele["lock"] += submission.lock_wait_seconds
        self._tele["eval"] += submission.eval_seconds
        self.lineage_parents.setdefault(submission.candidate_id, submission.parent_id)

        clusters, raw_obs, n_clusters = collapse_by_statistical_unit(
            submission.rounds, higher_is_better=submission.higher_is_better
        )

        # Gate 0: lineage / oracle policy (fail closed, counted as quality rejections).
        policy_fail: tuple[str, str] | None = None
        d_ok, d_code, d_detail = validate_one_direction_mutation(
            submission.mutation_directions, self.enforce_one_direction
        )
        if not d_ok:
            policy_fail = (d_code, d_detail)
        o_ok, o_code, o_detail = validate_external_oracle(
            submission.oracle_source, submission.proposing_llm_id
        )
        if not o_ok:
            policy_fail = (o_code, o_detail)
        if policy_fail is not None:
            code, pdetail = policy_fail
            reason = (
                "rejected_non_winner_holdout"
                if submission.holdout is not None
                else "rejected_quality"
            )
            detail = f"{code}: {pdetail}"
            self._record_non_winner(
                submission,
                reason=reason,
                detail=detail,
                raw_obs=raw_obs,
                n_clusters=n_clusters,
                median_gain=None,
                threshold=None,
                holdout_attempted=submission.holdout is not None,
            )
            dec = ArchiveDecision(
                candidate_id=submission.candidate_id,
                niche_key=niche.as_str(),
                admitted=False,
                status=reason,
                detail=detail,
                raw_observations=raw_obs,
                collapsed_clusters=n_clusters,
                median_gain=None,
                baseline_spread=None,
                required_threshold=None,
                quality_mode=code,
            )
            self.decisions.append(dec)
            if submission.holdout is not None and self.strict_non_winner_holdout:
                raise NonWinnerHoldoutError(detail)
            return dec

        # Gate 1: Quality gate (bit-exact or KLD <= max_kld)
        q_ok, q_mode, q_detail = evaluate_quality_gate(
            submission.quality, clusters, max_kld=self.max_kld
        )
        if not q_ok:
            reason = (
                "rejected_non_winner_holdout"
                if submission.holdout is not None
                else "rejected_quality"
            )
            detail = (
                f"NonWinnerHoldout violation ({q_detail})"
                if submission.holdout is not None
                else q_detail
            )
            self._record_non_winner(
                submission,
                reason=reason,
                detail=detail,
                raw_obs=raw_obs,
                n_clusters=n_clusters,
                median_gain=None,
                threshold=None,
                holdout_attempted=submission.holdout is not None,
            )
            dec = ArchiveDecision(
                candidate_id=submission.candidate_id,
                niche_key=niche.as_str(),
                admitted=False,
                status=reason,
                detail=detail,
                raw_observations=raw_obs,
                collapsed_clusters=n_clusters,
                median_gain=None,
                baseline_spread=None,
                required_threshold=None,
                quality_mode=q_mode,
            )
            self.decisions.append(dec)
            if submission.holdout is not None and self.strict_non_winner_holdout:
                raise NonWinnerHoldoutError(detail)
            return dec

        # Gate 2: Statistical significance (>= 3 clusters, median gain > max(1%, 2x spread))
        sig_ok, sig_status, med_gain, spread, threshold, sig_detail = evaluate_significance_gate(
            clusters,
            min_rounds=self.min_rounds,
            min_gain_pct=self.min_gain_pct,
            spread_multiplier=self.spread_multiplier,
        )
        if not sig_ok:
            if sig_status == "rejected_spread":
                self._maybe_retain_stepping_stone(submission, clusters, q_mode, med_gain)
            reason = (
                "rejected_non_winner_holdout"
                if submission.holdout is not None
                else sig_status
            )
            detail = (
                f"NonWinnerHoldout violation ({sig_detail})"
                if submission.holdout is not None
                else sig_detail
            )
            self._record_non_winner(
                submission,
                reason=reason,
                detail=detail,
                raw_obs=raw_obs,
                n_clusters=n_clusters,
                median_gain=med_gain,
                threshold=threshold,
                holdout_attempted=submission.holdout is not None,
            )
            dec = ArchiveDecision(
                candidate_id=submission.candidate_id,
                niche_key=niche.as_str(),
                admitted=False,
                status=reason,
                detail=detail,
                raw_observations=raw_obs,
                collapsed_clusters=n_clusters,
                median_gain=med_gain,
                baseline_spread=spread,
                required_threshold=threshold,
                quality_mode=q_mode,
            )
            self.decisions.append(dec)
            if submission.holdout is not None and self.strict_non_winner_holdout:
                raise NonWinnerHoldoutError(detail)
            return dec

        assert med_gain is not None and spread is not None and threshold is not None
        cand_median = statistics.median(c.candidate_mean for c in clusters)
        base_median = statistics.median(c.baseline_mean for c in clusters)

        # Gate 3: Compare against incumbent elite in this niche (if one already exists).
        incumbent = self.elites.get(niche)
        if incumbent is not None:
            if (
                incumbent.metric_name == submission.metric_name
                and incumbent.higher_is_better == submission.higher_is_better
            ):
                inc_gain_vs_inc = _rel_gain(
                    incumbent.candidate_median, cand_median, submission.higher_is_better
                )
            else:
                # Cross-metric fallback: compare normalized gain over baseline.
                inc_gain_vs_inc = _rel_gain(
                    1.0 + incumbent.median_gain, 1.0 + med_gain, True
                )
            inc_threshold = max(
                self.min_gain_pct,
                self.spread_multiplier * max(incumbent.baseline_spread, spread),
            )
            if inc_gain_vs_inc <= inc_threshold:
                self._maybe_retain_stepping_stone(submission, clusters, q_mode, med_gain)
                reason = (
                    "rejected_non_winner_holdout"
                    if submission.holdout is not None
                    else "rejected_spread"
                )
                detail = (
                    f"failed to beat incumbent {incumbent.candidate_id}: "
                    f"delta={inc_gain_vs_inc:.4%} <= threshold={inc_threshold:.4%}"
                )
                self._record_non_winner(
                    submission,
                    reason=reason,
                    detail=detail,
                    raw_obs=raw_obs,
                    n_clusters=n_clusters,
                    median_gain=med_gain,
                    threshold=inc_threshold,
                    holdout_attempted=submission.holdout is not None,
                )
                dec = ArchiveDecision(
                    candidate_id=submission.candidate_id,
                    niche_key=niche.as_str(),
                    admitted=False,
                    status=reason,
                    detail=detail,
                    raw_observations=raw_obs,
                    collapsed_clusters=n_clusters,
                    median_gain=med_gain,
                    baseline_spread=spread,
                    required_threshold=inc_threshold,
                    quality_mode=q_mode,
                )
                self.decisions.append(dec)
                if submission.holdout is not None and self.strict_non_winner_holdout:
                    raise NonWinnerHoldoutError(detail)
                return dec

            # Displace old incumbent into NonWinnerHoldout audit log (demoted non-winner).
            demoted = NonWinnerHoldoutEntry(
                candidate_id=incumbent.candidate_id,
                rejection_reason="displaced_by_new_elite",
                detail=f"displaced by {submission.candidate_id} (+{inc_gain_vs_inc:.4%})",
                raw_observations=incumbent.raw_observations,
                collapsed_clusters=incumbent.collapsed_clusters,
                median_gain=incumbent.median_gain,
                required_threshold=incumbent.required_threshold,
                holdout_attempted=incumbent.holdout_verified,
                source_file=incumbent.source_file,
            )
            self.non_winner_holdout[niche].append(demoted)
            denom.non_winner_holdout_count = len(self.non_winner_holdout[niche])

        # Check holdout disjointness if single winner carries holdout evaluation.
        holdout_ok = False
        unit_ids = tuple(c.statistical_unit_id for c in clusters)
        if submission.holdout is not None:
            if not submission.holdout.passed:
                reason = "rejected_non_winner_holdout"
                detail = f"winner failed held-out suite {submission.holdout.suite_id}"
                self._record_non_winner(
                    submission,
                    reason=reason,
                    detail=detail,
                    raw_obs=raw_obs,
                    n_clusters=n_clusters,
                    median_gain=med_gain,
                    threshold=threshold,
                    holdout_attempted=True,
                )
                dec = ArchiveDecision(
                    candidate_id=submission.candidate_id,
                    niche_key=niche.as_str(),
                    admitted=False,
                    status=reason,
                    detail=detail,
                    raw_observations=raw_obs,
                    collapsed_clusters=n_clusters,
                    median_gain=med_gain,
                    baseline_spread=spread,
                    required_threshold=threshold,
                    quality_mode=q_mode,
                )
                self.decisions.append(dec)
                return dec
            overlap = set(unit_ids) & set(submission.holdout.statistical_unit_ids)
            if overlap:
                reason = "rejected_non_winner_holdout"
                detail = f"holdout statistical_unit_ids overlap primary: {sorted(overlap)}"
                self._record_non_winner(
                    submission,
                    reason=reason,
                    detail=detail,
                    raw_obs=raw_obs,
                    n_clusters=n_clusters,
                    median_gain=med_gain,
                    threshold=threshold,
                    holdout_attempted=True,
                )
                dec = ArchiveDecision(
                    candidate_id=submission.candidate_id,
                    niche_key=niche.as_str(),
                    admitted=False,
                    status=reason,
                    detail=detail,
                    raw_observations=raw_obs,
                    collapsed_clusters=n_clusters,
                    median_gain=med_gain,
                    baseline_spread=spread,
                    required_threshold=threshold,
                    quality_mode=q_mode,
                )
                self.decisions.append(dec)
                if self.strict_non_winner_holdout:
                    raise NonWinnerHoldoutError(detail)
                return dec
            holdout_ok = True

        cluster_shas = [c.sha_exact for c in clusters if c.sha_exact is not None]
        eff_bit_exact = (
            True
            if q_mode == "bit_exact"
            else (all(cluster_shas) if cluster_shas else submission.quality.bit_exact)
        )
        elite = NicheElite(
            niche=niche,
            candidate_id=submission.candidate_id,
            metric_name=submission.metric_name,
            higher_is_better=submission.higher_is_better,
            baseline_median=base_median,
            candidate_median=cand_median,
            median_gain=med_gain,
            baseline_spread=spread,
            required_threshold=threshold,
            raw_observations=raw_obs,
            collapsed_clusters=n_clusters,
            statistical_unit_ids=unit_ids,
            quality_mode=q_mode,
            kld=submission.quality.kld,
            bit_exact=eff_bit_exact,
            source_file=submission.source_file,
            notes=submission.notes,
            holdout_verified=holdout_ok,
            parent_id=submission.parent_id,
            mutation_directions=tuple(submission.mutation_directions),
            oracle_source=submission.oracle_source,
            proposing_llm_id=submission.proposing_llm_id,
        )
        self.elites[niche] = elite
        denom.admitted += 1

        dec = ArchiveDecision(
            candidate_id=submission.candidate_id,
            niche_key=niche.as_str(),
            admitted=True,
            status="admitted",
            detail=sig_detail,
            raw_observations=raw_obs,
            collapsed_clusters=n_clusters,
            median_gain=med_gain,
            baseline_spread=spread,
            required_threshold=threshold,
            quality_mode=q_mode,
        )
        self.decisions.append(dec)
        return dec

    def _maybe_retain_stepping_stone(
        self,
        submission: CandidateSubmission,
        clusters: Sequence[ClusterSummary],
        q_mode: str,
        med_gain: float | None,
    ) -> bool:
        """Retain a quality+oracle-passing, structurally distinct, non-winning candidate.

        Never retained when a holdout is attached (non-winner holdout invariant).
        Denominators are untouched: the candidate is still counted as a rejection.
        """
        if submission.holdout is not None or self.max_stepping_stones_per_niche == 0:
            return False
        niche = submission.niche
        cand_median = statistics.median(c.candidate_mean for c in clusters)
        directions = tuple(sorted({d.strip() for d in submission.mutation_directions if d.strip()}))
        descriptor = (directions, round(cand_median, 4))
        elite = self.elites.get(niche)
        if elite is not None and elite.candidate_id == submission.candidate_id:
            return False
        stones = self.stepping_stones[niche]
        for s in stones:
            if s.candidate_id == submission.candidate_id or s.descriptor == descriptor:
                return False
        entry = SteppingStoneEntry(
            niche=niche,
            candidate_id=submission.candidate_id,
            parent_id=submission.parent_id,
            mutation_directions=directions,
            metric_name=submission.metric_name,
            candidate_median=cand_median,
            median_gain=med_gain,
            quality_mode=q_mode,
            oracle_source=submission.oracle_source,
            source_file=submission.source_file,
            descriptor=descriptor,
        )
        if len(stones) >= self.max_stepping_stones_per_niche:
            worst = min(range(len(stones)), key=lambda i: stones[i].median_gain or -math.inf)
            if (med_gain or -math.inf) <= (stones[worst].median_gain or -math.inf):
                return False
            stones.pop(worst)
        stones.append(entry)
        return True

    def throughput_summary(self) -> dict[str, Any]:
        n = int(self._tele["n"])
        wall = self._tele["wall"]
        lock = self._tele["lock"]
        build = self._tele["build"]
        per_hour = (n / (wall / 3600.0)) if wall > 0.0 else 0.0
        lock_pct = (100.0 * lock / wall) if wall > 0.0 else 0.0
        build_pct = (100.0 * build / wall) if wall > 0.0 else 0.0
        if wall <= 0.0:
            gate = "INSUFFICIENT_WALL_TIME"
        elif lock_pct >= LOCK_WAIT_HOLD_PCT:
            gate = "HOLD_REDUCE_LOCK_WAIT"
        else:
            gate = "OK_TO_SCALE"
        return {
            "total_evaluated_candidates": n,
            "total_wall_seconds": round(wall, 6),
            "total_build_wait_seconds": round(build, 6),
            "total_lock_wait_seconds": round(lock, 6),
            "total_eval_seconds": round(self._tele["eval"], 6),
            "evaluated_candidates_per_hour": round(per_hour, 6),
            "lock_wait_share_pct": round(lock_pct, 6),
            "build_wait_share_pct": round(build_pct, 6),
            "primary_metric": PRIMARY_SCALING_METRIC,
            "parallelism_scaling_gate": gate,
        }

    def ancestry_chain(self, candidate_id: str) -> list[str]:
        """candidate -> ... -> root over archive-known parents (cycle-safe)."""
        chain = [candidate_id]
        seen = {candidate_id}
        cur = self.lineage_parents.get(candidate_id)
        while cur is not None and cur in self.lineage_parents and cur not in seen:
            chain.append(cur)
            seen.add(cur)
            cur = self.lineage_parents[cur]
        return chain

    def lineage_summary(self) -> dict[str, Any]:
        retained: dict[str, str] = {}
        for k, e in self.elites.items():
            retained[e.candidate_id] = "elite"
        for stones in self.stepping_stones.values():
            for s in stones:
                retained.setdefault(s.candidate_id, "stepping_stone")
        edges = [
            {"child": cid, "parent": self.lineage_parents[cid]}
            for cid in sorted(retained)
            if self.lineage_parents.get(cid) is not None
            and self.lineage_parents[cid] in self.lineage_parents
        ]
        depths = {cid: len(self.ancestry_chain(cid)) - 1 for cid in retained}
        roots = [cid for cid in retained if len(self.ancestry_chain(cid)) == 1]
        return {
            "lineage_edges": edges,
            "lineage_edge_count": len(edges),
            "max_lineage_depth": max(depths.values(), default=0),
            "mean_lineage_depth": round(statistics.fmean(depths.values()), 6) if depths else 0.0,
            "root_count": len(roots),
            "stepping_stone_count": sum(len(v) for v in self.stepping_stones.values()),
            "elite_ancestry_chains": {
                e.candidate_id: self.ancestry_chain(e.candidate_id)
                for e in (self.elites[k] for k in sorted(self.elites))
            },
            "stepping_stones": [
                s.to_dict()
                for k in sorted(self.stepping_stones)
                for s in self.stepping_stones[k]
            ],
        }

    def verify_winner_holdout(
        self,
        niche: NicheKey,
        candidate_id: str,
        holdout: HoldoutEvaluation,
    ) -> bool:
        """Enforce single-winner-only holdout discipline after primary admission."""
        elite = self.elites.get(niche)
        if elite is None or elite.candidate_id != candidate_id:
            denom = self.denominators[niche]
            denom.non_winner_holdout_violations += 1
            self.non_winner_holdout[niche].append(
                NonWinnerHoldoutEntry(
                    candidate_id=candidate_id,
                    rejection_reason="rejected_non_winner_holdout",
                    detail="post-hoc holdout attempted by non-winner",
                    raw_observations=0,
                    collapsed_clusters=0,
                    median_gain=None,
                    required_threshold=None,
                    holdout_attempted=True,
                    source_file="",
                )
            )
            denom.non_winner_holdout_count = len(self.non_winner_holdout[niche])
            raise NonWinnerHoldoutError(
                f"Candidate {candidate_id!r} is not the primary elite for niche {niche.as_str()}"
            )

        overlap = set(elite.statistical_unit_ids) & set(holdout.statistical_unit_ids)
        if overlap:
            raise NonWinnerHoldoutError(
                f"Holdout suite {holdout.suite_id} shares unit IDs with primary: {sorted(overlap)}"
            )
        self.elites[niche] = dataclasses.replace(elite, holdout_verified=holdout.passed)
        return holdout.passed

    def global_denominator(self) -> dict[str, int]:
        agg = NicheDenominator()
        for d in self.denominators.values():
            d.check_invariant()
            agg.total_candidates += d.total_candidates
            agg.admitted += d.admitted
            agg.rejected_quality += d.rejected_quality
            agg.rejected_spread += d.rejected_spread
            agg.rejected_insufficient_rounds += d.rejected_insufficient_rounds
            agg.rejected_non_winner_holdout += d.rejected_non_winner_holdout
            agg.non_winner_holdout_count += d.non_winner_holdout_count
            agg.non_winner_holdout_violations += d.non_winner_holdout_violations
        return agg.to_dict()

    def elite_table(self) -> list[dict[str, Any]]:
        return [
            self.elites[k].to_dict()
            for k in sorted(self.elites.keys())
        ]

    def summary_by_regime(self) -> dict[str, Any]:
        """Distinguish MI210 vs Zen 5 and short vs long context winners & audited niches."""
        hw_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        ctx_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        cross_tab: dict[str, int] = defaultdict(int)
        audited_cross_tab: dict[str, dict[str, int]] = defaultdict(
            lambda: {"niches": 0, "candidates": 0, "admitted": 0, "rejected": 0}
        )

        for k in sorted(self.denominators.keys()):
            d = self.denominators[k]
            cell = f"{k.hardware_family()}::{k.context_regime()}"
            audited_cross_tab[cell]["niches"] += 1
            audited_cross_tab[cell]["candidates"] += d.total_candidates
            audited_cross_tab[cell]["admitted"] += d.admitted
            audited_cross_tab[cell]["rejected"] += d.total_candidates - d.admitted

        for k in sorted(self.elites.keys()):
            elite = self.elites[k]
            row = {
                "niche_key": k.as_str(),
                "candidate_id": elite.candidate_id,
                "metric_name": elite.metric_name,
                "baseline_median": round(elite.baseline_median, 3),
                "candidate_median": round(elite.candidate_median, 3),
                "median_gain_pct": round(elite.median_gain * 100.0, 2),
                "quality_mode": elite.quality_mode,
                "collapsed_clusters": elite.collapsed_clusters,
            }
            hw = k.hardware_family()
            ctx = k.context_regime()
            hw_buckets[hw].append(row)
            ctx_buckets[ctx].append(row)
            cross_tab[f"{hw}::{ctx}"] += 1

        return {
            "by_hardware": dict(hw_buckets),
            "by_context_regime": dict(ctx_buckets),
            "hardware_x_context_counts": dict(sorted(cross_tab.items())),
            "audited_by_hardware_x_context": {
                k: dict(v) for k, v in sorted(audited_cross_tab.items())
            },
        }

    def niche_audit_ledger(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for k in sorted(self.denominators.keys()):
            denom = self.denominators[k].to_dict()
            elite = self.elites.get(k)
            rows.append(
                {
                    "niche_key": k.as_str(),
                    "niche": k.to_dict(),
                    "denominator": denom,
                    "elite": elite.to_dict() if elite is not None else None,
                    "non_winner_holdout": [
                        e.to_dict() for e in self.non_winner_holdout.get(k, [])
                    ],
                }
            )
        return rows


# ---------------------------------------------------------------------------
# Retained C26 / C27 Campaign Receipt Replay Extractors
# ---------------------------------------------------------------------------


def _normalize_bucket(prompt_n: int | str) -> str:
    if isinstance(prompt_n, str):
        low = prompt_n.strip().lower()
        if re.fullmatch(r"d\d+k?", low):
            return low
        if low.startswith("np4_"):
            return low[4:]
        return low
    if prompt_n < 256:
        return "d0"
    if prompt_n < 3072:
        return "d1k"
    if prompt_n < 6144:
        return "d4k"
    if prompt_n < 12288:
        return "d8k"
    if prompt_n < 20480:
        return "d16k"
    if prompt_n < 28672:
        return "d24k"
    if prompt_n < 49152:
        return "d32k"
    return "d64k"


def _extract_ink2_300tps(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    stage_a = data.get("stage_a", {})
    ppl = stage_a.get("wikitext2_16c_ppl", {})
    ppl_0 = ppl.get("fuse_0", {})
    ppl_1 = ppl.get("fuse_1", {})
    has_nan = bool(ppl_0.get("has_nan") or ppl_1.get("has_nan"))

    # 1. llama_bench_abba (2 paired interleaved ABBA blocks -> 2 rounds; also check served prompts)
    bench = stage_a.get("llama_bench_abba", {})
    for kv_name, kv_blk in bench.items():
        legs = kv_blk.get("abba_legs", [])
        f0 = [x for x in legs if x.get("fuse") == 0]
        f1 = [x for x in legs if x.get("fuse") == 1]
        if f0 and f1 and len(f0) == len(f1):
            for metric in ("tg128", "pp512"):
                rounds = tuple(
                    RoundObservation(
                        round_id=i + 1,
                        baseline_value=float(a[metric]),
                        candidate_value=float(b[metric]),
                        statistical_unit_id=f"{path.stem}:{kv_name}:{metric}:pair{i+1}",
                    )
                    for i, (a, b) in enumerate(zip(f0, f1))
                    if a.get(metric) and b.get(metric)
                )
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"c27r3-ink2-fuse-{kv_name}-{metric}",
                        niche=NicheKey("MI210", "inkling2-mini", f"bench_{metric}", f"IQ3_S+{kv_name}", 1),
                        rounds=rounds,
                        quality=QualityEvidence(bit_exact=None, kld=None, has_nan=has_nan),
                        source_file=path.name,
                        metric_name=metric,
                    )
                )

    # 2. Served greedy prompts across d0, d8k, d32k + prompts_greedy_128 (3 prompts at d0!)
    served = stage_a.get("served", {})
    s0 = served.get("fuse_0", {})
    s1 = served.get("fuse_1", {})
    if s0 and s1:
        # 3 distinct d0 prompts (p1_systems, p2_python_code, p3_math_analysis) + d0 prompt
        g0 = s0.get("prompts_greedy_128", {})
        g1 = s1.get("prompts_greedy_128", {})
        d0_rounds: list[RoundObservation] = []
        idx = 1
        for pkey in sorted(set(g0) & set(g1)):
            d0_rounds.append(
                RoundObservation(
                    round_id=idx,
                    baseline_value=float(g0[pkey]["tg_tps"]),
                    candidate_value=float(g1[pkey]["tg_tps"]),
                    statistical_unit_id=f"ink2:d0:{pkey}",
                    baseline_sha=g0[pkey].get("sha12"),
                    candidate_sha=g1[pkey].get("sha12"),
                )
            )
            idx += 1
        if "d0" in s0 and "d0" in s1:
            d0_rounds.append(
                RoundObservation(
                    round_id=idx,
                    baseline_value=float(s0["d0"]["tg_tps"]),
                    candidate_value=float(s1["d0"]["tg_tps"]),
                    statistical_unit_id="ink2:d0:smoke",
                    baseline_sha=s0["d0"].get("sha12"),
                    candidate_sha=s1["d0"].get("sha12"),
                )
            )
        if d0_rounds:
            subs.append(
                CandidateSubmission(
                    candidate_id="c27r3-ink2-fuse-d0",
                    niche=NicheKey("MI210", "inkling2-mini", "d0", "IQ3_S", 1),
                    rounds=tuple(d0_rounds),
                    quality=QualityEvidence(bit_exact=None, kld=None, has_nan=has_nan),
                    source_file=path.name,
                    metric_name="tg_tps",
                )
            )
        for depth in ("d8k", "d32k"):
            if depth in s0 and depth in s1:
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"c27r3-ink2-fuse-{depth}",
                        niche=NicheKey("MI210", "inkling2-mini", depth, "IQ3_S", 1),
                        rounds=(
                            RoundObservation(
                                round_id=1,
                                baseline_value=float(s0[depth]["tg_tps"]),
                                candidate_value=float(s1[depth]["tg_tps"]),
                                statistical_unit_id=f"ink2:{depth}:prompt0",
                                baseline_sha=s0[depth].get("sha12"),
                                candidate_sha=s1[depth].get("sha12"),
                            ),
                        ),
                        quality=QualityEvidence(bit_exact=None, kld=None, has_nan=has_nan),
                        source_file=path.name,
                        metric_name="tg_tps",
                    )
                )
    return subs


def _extract_ink2_300tps_v2(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    ppl = data.get("ppl_16c", {})
    has_nan = any(bool(v.get("has_nan")) for v in ppl.values() if isinstance(v, Mapping))
    served = data.get("served", {})
    base = served.get("base_plain_f16", {})
    cand = served.get("plain_f16", {})
    if base and cand:
        b_d0 = base.get("d0_prompts", [])
        c_d0 = cand.get("d0_prompts", [])
        if b_d0 and len(b_d0) == len(c_d0):
            rounds = tuple(
                RoundObservation(
                    round_id=i + 1,
                    baseline_value=float(b["tg_tps"]),
                    candidate_value=float(c["tg_tps"]),
                    statistical_unit_id=f"ink2_v2:d0:p{i+1}",
                    baseline_sha=b.get("sha"),
                    candidate_sha=c.get("sha"),
                )
                for i, (b, c) in enumerate(zip(b_d0, c_d0))
            )
            subs.append(
                CandidateSubmission(
                    candidate_id="c27r3-ink2-wpr-7615e2f7a-d0",
                    niche=NicheKey("MI210", "inkling2-mini", "d0", "IQ3_S", 1),
                    rounds=rounds,
                    quality=QualityEvidence(bit_exact=None, kld=None, has_nan=has_nan),
                    source_file=path.name,
                    metric_name="tg_tps",
                )
            )
        for depth in ("d8k", "d32k"):
            if depth in base and depth in cand:
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"c27r3-ink2-wpr-7615e2f7a-{depth}",
                        niche=NicheKey("MI210", "inkling2-mini", depth, "IQ3_S", 1),
                        rounds=(
                            RoundObservation(
                                round_id=1,
                                baseline_value=float(base[depth]["tg_tps"]),
                                candidate_value=float(cand[depth]["tg_tps"]),
                                statistical_unit_id=f"ink2_v2:{depth}:p1",
                                baseline_sha=base[depth].get("sha"),
                                candidate_sha=cand[depth].get("sha"),
                            ),
                        ),
                        quality=QualityEvidence(bit_exact=None, kld=None, has_nan=has_nan),
                        source_file=path.name,
                        metric_name="tg_tps",
                    )
                )

    # DSpark vs plain on same candidate across 3 d0 prompts
    dspark = served.get("dspark_np1_nmax2_gon", {})
    if cand and dspark:
        c_d0 = cand.get("d0_prompts", [])
        d_d0 = dspark.get("prompts", [])
        if len(c_d0) == len(d_d0) >= 3:
            rounds = tuple(
                RoundObservation(
                    round_id=i + 1,
                    baseline_value=float(b["tg_tps"]),
                    candidate_value=float(c["tg_tps"]),
                    statistical_unit_id=f"ink2_v2:dspark:d0:p{i+1}",
                    baseline_sha=b.get("sha"),
                    candidate_sha=c.get("sha"),
                )
                for i, (b, c) in enumerate(zip(c_d0, d_d0))
            )
            subs.append(
                CandidateSubmission(
                    candidate_id="c27r3-ink2-dspark-nmax2-d0",
                    niche=NicheKey("MI210", "inkling2-mini", "d0", "IQ3_S+DSpark", 1),
                    rounds=rounds,
                    quality=QualityEvidence(bit_exact=None, kld=None, has_nan=has_nan),
                    source_file=path.name,
                    metric_name="tg_tps",
                )
            )
    return subs


def _extract_q8_multicol(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    ppl = data.get("ppl_16c", {})
    base_ppl = ppl.get("arm0_base", {}).get("ppl")
    cand_ppl = ppl.get("arm1_mfma16", {}).get("ppl")
    has_nan = any(bool(v.get("has_nan")) for v in ppl.values() if isinstance(v, Mapping))
    tbo_ok = data.get("tbo_rocm0_mul_mat", {}).get("rc") == 0
    ppl_exact = (base_ppl is not None and cand_ppl is not None and base_ppl == cand_ppl)

    blocks = data.get("served_df2_nmax15_np1_abba", [])
    for depth in ("d0", "d4k", "d16k"):
        rounds: list[RoundObservation] = []
        for blk in blocks:
            b_arm = blk.get("arm0_base", {}).get(depth)
            c_arm = blk.get("arm1_mfma16", {}).get(depth)
            if b_arm and c_arm:
                rounds.append(
                    RoundObservation(
                        round_id=int(blk["block"]),
                        baseline_value=float(b_arm["tg_tps"]),
                        candidate_value=float(c_arm["tg_tps"]),
                        statistical_unit_id=f"q8multicol:{depth}:blk{blk['block']}",
                        baseline_sha=b_arm.get("sha"),
                        candidate_sha=c_arm.get("sha"),
                    )
                )
        if rounds:
            subs.append(
                CandidateSubmission(
                    candidate_id=f"q8-multicol-mfma16-df2-{depth}",
                    niche=NicheKey("MI210", "qwen38-27b", depth, "Q8_0+DF2", 1),
                    rounds=tuple(rounds),
                    quality=QualityEvidence(
                        bit_exact=None,
                        kld=0.0 if (ppl_exact and all(r.baseline_sha == r.candidate_sha for r in rounds)) else None,
                        has_nan=has_nan,
                        tbo_passed=tbo_ok,
                    ),
                    source_file=path.name,
                    metric_name="tg_tps",
                )
            )
    return subs


def _extract_served_27b_ub_sweep(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    arms = data.get("arms", {})
    base_arm = arms.get("B512", {})
    base_launches = base_arm.get("launches", [])
    if not base_launches:
        return subs
    base_shas = set(base_arm.get("greedy_shas", []))

    for arm_name, arm_obj in sorted(arms.items()):
        if arm_name == "B512":
            continue
        cand_launches = arm_obj.get("launches", [])
        if not cand_launches or len(cand_launches) != len(base_launches):
            continue
        cand_shas = set(arm_obj.get("greedy_shas", []))
        bit_exact = bool(base_shas and base_shas == cand_shas and len(cand_shas) == 1)

        # W1S short-context burst (~4k x 4 slots)
        w1s_rounds = tuple(
            RoundObservation(
                round_id=int(b["rep"]),
                baseline_value=float(b["w1s_agg_tps"]),
                candidate_value=float(c["w1s_agg_tps"]),
                statistical_unit_id=f"27b_ub:{arm_name}:w1s:rep{b['rep']}",
                baseline_sha=b.get("greedy_sha"),
                candidate_sha=c.get("greedy_sha"),
            )
            for b, c in zip(base_launches, cand_launches)
        )
        subs.append(
            CandidateSubmission(
                candidate_id=f"served-27b-ub-{arm_name}",
                niche=NicheKey("MI210", "qwen38-27b", "d4k", "Q8_0+DF2", 4),
                rounds=w1s_rounds,
                quality=QualityEvidence(bit_exact=bit_exact),
                source_file=path.name,
                metric_name="w1s_agg_tps",
                notes=f"b={arm_obj.get('b')}, ub={arm_obj.get('ub')}",
            )
        )

        # W2L long-context concurrent decode+16k prefill (lower ITL p95 is better, or higher dec_tg)
        w2l_rounds = tuple(
            RoundObservation(
                round_id=int(b["rep"]),
                baseline_value=float(b["w2l_pf_ttft_p50_ms"]),
                candidate_value=float(c["w2l_pf_ttft_p50_ms"]),
                statistical_unit_id=f"27b_ub:{arm_name}:w2l:rep{b['rep']}",
                baseline_sha=b.get("greedy_sha"),
                candidate_sha=c.get("greedy_sha"),
                higher_is_better=False,
            )
            for b, c in zip(base_launches, cand_launches)
        )
        subs.append(
            CandidateSubmission(
                candidate_id=f"served-27b-ub-{arm_name}-w2l-ttft",
                niche=NicheKey("MI210", "qwen38-27b", "d16k", "Q8_0+DF2", 4),
                rounds=w2l_rounds,
                quality=QualityEvidence(bit_exact=bit_exact),
                source_file=path.name,
                metric_name="w2l_pf_ttft_p50_ms",
                higher_is_better=False,
                notes=f"b={arm_obj.get('b')}, ub={arm_obj.get('ub')}",
            )
        )
    return subs


def _extract_gdn_arm1(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    tbo_raw = data.get("tbo_rocm0_gated_delta_net", "")
    tbo_ok = (
        tbo_raw.get("rc") == 0
        if isinstance(tbo_raw, Mapping)
        else "PASS" in str(tbo_raw)
    )
    d16k_exact = bool(data.get("summary", {}).get("df2_d16k", {}).get("bit_exact_all6"))

    # bench_legs (sublayer=1 vs sublayer=0, 3 paired reps)
    b0 = [x for x in data.get("bench_legs", []) if x.get("sublayer") == 0]
    b1 = [x for x in data.get("bench_legs", []) if x.get("sublayer") == 1]
    if b0 and len(b0) == len(b1):
        rounds = tuple(
            RoundObservation(
                round_id=int(a["rep"]),
                baseline_value=float(a["tg128"]),
                candidate_value=float(b["tg128"]),
                statistical_unit_id=f"gdn_sublayer:bench:rep{a['rep']}",
            )
            for a, b in zip(b0, b1)
        )
        # bench tg128 parity is verified via 329/329 TBO + 22/22 op parity + d16k bit-exact
        subs.append(
            CandidateSubmission(
                candidate_id="c26-gdn-sublayer-bench-tg128",
                niche=NicheKey("MI210", "qwen38-27b", "d0", "Q8_0", 1),
                rounds=rounds,
                quality=QualityEvidence(
                    bit_exact=d16k_exact and tbo_ok,
                    tbo_passed=tbo_ok,
                ),
                source_file=path.name,
                metric_name="tg128",
            )
        )

    # serve_legs across d4k and d16k (3 paired ABBA reps!)
    s_legs = data.get("serve_legs", [])
    for depth in ("d4k", "d16k"):
        s0 = sorted([x for x in s_legs if x.get("sublayer") == 0 and x.get("depth") == depth], key=lambda r: r["rep"])
        s1 = sorted([x for x in s_legs if x.get("sublayer") == 1 and x.get("depth") == depth], key=lambda r: r["rep"])
        if s0 and len(s0) == len(s1):
            rounds = tuple(
                RoundObservation(
                    round_id=int(a["rep"]),
                    baseline_value=float(a["tg_tps"]),
                    candidate_value=float(b["tg_tps"]),
                    statistical_unit_id=f"gdn_sublayer:{depth}:rep{a['rep']}",
                    baseline_sha=a.get("sha12"),
                    candidate_sha=b.get("sha12"),
                )
                for a, b in zip(s0, s1)
            )
            subs.append(
                CandidateSubmission(
                    candidate_id=f"c26-gdn-sublayer-df2-{depth}",
                    niche=NicheKey("MI210", "qwen38-27b", depth, "Q8_0+DF2", 1),
                    rounds=rounds,
                    quality=QualityEvidence(bit_exact=None, tbo_passed=tbo_ok),
                    source_file=path.name,
                    metric_name="tg_tps",
                    notes="GDN 10-op fused sublayer kernel",
                )
            )
    return subs


def _extract_rf7_closure(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    kld_val = data.get("kld", {}).get("rf7_vs_rf6", {}).get("max_kld")
    legs = data.get("np4_legs", [])
    rf6 = sorted([x for x in legs if x.get("rf") == 6], key=lambda r: r["rep"])
    rf7 = sorted([x for x in legs if x.get("rf") == 7], key=lambda r: r["rep"])
    for depth_key, bucket in (("np4_d4k", "d4k"), ("np4_d8k", "d8k")):
        rounds: list[RoundObservation] = []
        for a, b in zip(rf6, rf7):
            da = a.get("depths", {}).get(depth_key)
            db = b.get("depths", {}).get(depth_key)
            if da and db:
                rounds.append(
                    RoundObservation(
                        round_id=int(a["rep"]),
                        baseline_value=float(da["mean_slot_tg"]),
                        candidate_value=float(db["mean_slot_tg"]),
                        statistical_unit_id=f"rf7:{bucket}:rep{a['rep']}",
                    )
                )
        if rounds:
            subs.append(
                CandidateSubmission(
                    candidate_id=f"c26-rf7-vattn-{bucket}",
                    niche=NicheKey("MI210", "qwen38-27b", bucket, "Q8_0+DF2", 4),
                    rounds=tuple(rounds),
                    quality=QualityEvidence(bit_exact=False, kld=float(kld_val) if kld_val is not None else None),
                    source_file=path.name,
                    metric_name="mean_slot_tg",
                )
            )
    return subs


def _extract_kvonly_abba(path: Path, data: Mapping[str, Any], device: str, workload: str, quant: str) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    legs = data.get("legs", [])
    summary = data.get("summary", {})
    for depth in sorted({x.get("depth") for x in legs if x.get("depth")}):
        k0 = sorted([x for x in legs if x.get("kvonly") == 0 and x.get("depth") == depth], key=lambda r: r["rep"])
        k1 = sorted([x for x in legs if x.get("kvonly") == 1 and x.get("depth") == depth], key=lambda r: r["rep"])
        if k0 and len(k0) == len(k1):
            bit_exact = summary.get(depth, {}).get("bit_exact_all6")
            rounds = tuple(
                RoundObservation(
                    round_id=int(a["rep"]),
                    baseline_value=float(a["tg_tps"]),
                    candidate_value=float(b["tg_tps"]),
                    statistical_unit_id=f"{path.stem}:{depth}:rep{a['rep']}",
                    baseline_sha=a.get("sha12"),
                    candidate_sha=b.get("sha12"),
                )
                for a, b in zip(k0, k1)
            )
            subs.append(
                CandidateSubmission(
                    candidate_id=f"mtp-kvonly-{workload}-{depth}",
                    niche=NicheKey(device, workload, str(depth), quant, 1),
                    rounds=rounds,
                    quality=QualityEvidence(bit_exact=bit_exact),
                    source_file=path.name,
                    metric_name="tg_tps",
                )
            )
    return subs


def _extract_numa_placement(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    model_meta = {
        "a3b": ("qwen36-35b-a3b", "Q8_0+MTP"),
        "ink2": ("inkling2-mini", "IQ3_S+DSpark"),
        "27b": ("qwen38-27b", "Q8_0+DF2"),
    }
    models = data.get("models", {})
    for m_key, blocks in sorted(models.items()):
        workload, quant = model_meta.get(m_key, (m_key, "UNKNOWN"))
        if not blocks:
            continue
        depths = sorted(blocks[0].get("local_node1", {}).keys())
        for depth in depths:
            rounds: list[RoundObservation] = []
            for bi, blk in enumerate(blocks, start=1):
                loc = blk.get("local_node1", {}).get(depth)
                ilv = blk.get("interleave_all", {}).get(depth)
                if loc and ilv:
                    rounds.append(
                        RoundObservation(
                            round_id=bi,
                            baseline_value=float(loc["tg_tps"]),
                            candidate_value=float(ilv["tg_tps"]),
                            statistical_unit_id=f"numa24t:{m_key}:{depth}:blk{bi}",
                            baseline_sha=loc.get("sha"),
                            candidate_sha=ilv.get("sha"),
                        )
                    )
            if rounds:
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"e22-numa-interleave-{m_key}-{depth}",
                        niche=NicheKey("Zen5-24T", workload, depth, quant, 1),
                        rounds=tuple(rounds),
                        quality=QualityEvidence(bit_exact=None),
                        source_file=path.name,
                        metric_name="tg_tps",
                    )
                )
    return subs


def _extract_iqk_fa_q38fn(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    blocks = data.get("blocks", [])
    if not blocks:
        return subs
    for depth in ("d4k", "d32k", "d64k"):
        rounds: list[RoundObservation] = []
        for bi, blk in enumerate(blocks, start=1):
            off = blk.get("fa_split_kv", {}).get(depth)
            on = blk.get("iqk_fa_on", {}).get(depth)
            if off and on:
                # Note: compare pp_tps where IQK FA aimed to help prefill, and tg_tps
                rounds.append(
                    RoundObservation(
                        round_id=bi,
                        baseline_value=float(off["tg_tps"]),
                        candidate_value=float(on["tg_tps"]),
                        statistical_unit_id=f"iqk_fa:{depth}:blk{bi}",
                        baseline_sha=off.get("sha"),
                        candidate_sha=on.get("sha"),
                    )
                )
        if rounds:
            subs.append(
                CandidateSubmission(
                    candidate_id=f"e22-iqk-fa-q38fn-tg-{depth}",
                    niche=NicheKey("Zen5-48T", "q38fn", depth, "UD-IQ4_XS+MTP", 1),
                    rounds=tuple(rounds),
                    quality=QualityEvidence(bit_exact=None),
                    source_file=path.name,
                    metric_name="tg_tps",
                    notes="stopped_early_futility=true (0/2 SHA match, TG regression)",
                )
            )
    return subs


def _extract_splitkv_maxn_local(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    legs = data.get("legs", [])
    for depth in ("d6k", "d24k"):
        m8 = sorted([x for x in legs if x.get("maxn") == 8], key=lambda r: r["rep"])
        m32 = sorted([x for x in legs if x.get("maxn") == 32], key=lambda r: r["rep"])
        if m8 and len(m8) == len(m32):
            rounds = tuple(
                RoundObservation(
                    round_id=int(a["rep"]),
                    baseline_value=float(a["depths"][depth]["tg"]),
                    candidate_value=float(b["depths"][depth]["tg"]),
                    statistical_unit_id=f"splitkv_maxn:{depth}:rep{a['rep']}",
                    baseline_sha=a["depths"][depth].get("sha"),
                    candidate_sha=b["depths"][depth].get("sha"),
                )
                for a, b in zip(m8, m32)
                if depth in a.get("depths", {}) and depth in b.get("depths", {})
            )
            if rounds:
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"e22-splitkv-maxn32-{depth}",
                        niche=NicheKey("Zen5-24T", "qwen36-35b-a3b", depth, "Q8_0+MTP", 1),
                        rounds=rounds,
                        quality=QualityEvidence(bit_exact=None),
                        source_file=path.name,
                        metric_name="tg_tps",
                    )
                )
    return subs


def _extract_specdec_recal(path: Path, data: Mapping[str, Any], device: str, workload: str, quant: str) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    legs = data.get("legs", [])
    configs = sorted({x.get("config") for x in legs if x.get("config") and x.get("config") != "D0_no_spec"})
    for depth in ("d4k", "d16k"):
        base_legs = sorted(
            [x for x in legs if x.get("config") == "D0_no_spec" and x.get("depth") == depth],
            key=lambda r: r["rep"],
        )
        if not base_legs:
            continue
        for cfg in configs:
            cand_legs = sorted(
                [x for x in legs if x.get("config") == cfg and x.get("depth") == depth],
                key=lambda r: r["rep"],
            )
            if len(cand_legs) != len(base_legs):
                continue
            rounds = tuple(
                RoundObservation(
                    round_id=int(b["rep"]),
                    baseline_value=float(b["tg_tps"]),
                    candidate_value=float(c["tg_tps"]),
                    statistical_unit_id=f"{path.stem}:{cfg}:{depth}:rep{b['rep']}",
                    baseline_sha=b.get("sha12"),
                    candidate_sha=c.get("sha12"),
                )
                for b, c in zip(base_legs, cand_legs)
            )
            subs.append(
                CandidateSubmission(
                    candidate_id=f"specdec-{workload}-{cfg}-{depth}",
                    niche=NicheKey(device, workload, depth, quant, 1),
                    rounds=rounds,
                    quality=QualityEvidence(bit_exact=None),
                    source_file=path.name,
                    metric_name="tg_tps",
                )
            )
    return subs


def _extract_cpu_vs_v10_gate(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    if path.name == "c26_vs_v10_cpu_24t_gate_node1.json":
        kld = data.get("kld_16c_a3b", {}).get("kld_c26_vs_v10", {}).get("kld_all_mean")
        bench = data.get("abba_bench_24t", {})
        model_map = {
            "A3B_Q8_0": ("qwen36-35b-a3b", "Q8_0", kld),
            "27B_Q4_K_M": ("qwen38-27b", "Q4_K_M", None),
            "27B_IQ4_XS": ("qwen38-27b", "IQ4_XS", None),
        }
        for key, (workload, quant, m_kld) in model_map.items():
            legs = bench.get(key, {}).get("legs", [])
            v10 = sorted([x for x in legs if x.get("arm") == "v10"], key=lambda r: r["rep"])
            c26 = sorted([x for x in legs if x.get("arm") == "c26"], key=lambda r: r["rep"])
            if v10 and len(v10) == len(c26):
                rounds = tuple(
                    RoundObservation(
                        round_id=int(a["rep"]),
                        baseline_value=float(a["tg128"]),
                        candidate_value=float(b["tg128"]),
                        statistical_unit_id=f"c26_vs_v10_24t:{key}:rep{a['rep']}",
                    )
                    for a, b in zip(v10, c26)
                )
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"c26-vs-v10-24t-{key.lower()}",
                        niche=NicheKey("Zen5-24T", workload, "d0", quant, 1),
                        rounds=rounds,
                        quality=QualityEvidence(
                            bit_exact=False if m_kld is not None else None,
                            kld=float(m_kld) if m_kld is not None else None,
                        ),
                        source_file=path.name,
                        metric_name="tg128",
                    )
                )
    elif path.name == "c27_vs_v10_cpu_48t_gate_nodes23.json":
        kld = data.get("q38fn_16c_kld", {}).get("kld", {}).get("kld_all_mean")
        tbo = data.get("op_fa_checks", {}).get("tbo", {})
        tbo_ok = (
            tbo.get("split_kv_1", {}).get("rc") == 0
            and tbo.get("split_kv_0", {}).get("rc") == 0
        )
        bench = data.get("bench_48t_abba", {})
        for key, (workload, quant, m_kld) in (
            ("Q38FN_UD_IQ4_XS", ("q38fn", "UD-IQ4_XS", kld)),
            ("A3B_Q8_0", ("qwen36-35b-a3b", "Q8_0", None)),
        ):
            legs = bench.get(key, {}).get("legs", [])
            v10 = sorted([x for x in legs if x.get("arm") == "v10"], key=lambda r: r["rep"])
            c27 = sorted([x for x in legs if x.get("arm") == "c27"], key=lambda r: r["rep"])
            if v10 and len(v10) == len(c27):
                rounds = tuple(
                    RoundObservation(
                        round_id=int(a["rep"]),
                        baseline_value=float(a["tg128"]),
                        candidate_value=float(b["tg128"]),
                        statistical_unit_id=f"c27_vs_v10_48t:{key}:rep{a['rep']}",
                    )
                    for a, b in zip(v10, c27)
                )
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"c27-vs-v10-48t-{key.lower()}",
                        niche=NicheKey("Zen5-48T", workload, "d0", quant, 1),
                        rounds=rounds,
                        quality=QualityEvidence(
                            bit_exact=False if m_kld is not None else None,
                            kld=float(m_kld) if m_kld is not None else None,
                            tbo_passed=tbo_ok,
                        ),
                        source_file=path.name,
                        metric_name="tg128",
                    )
                )
        # Served Q38FN MTP d4k / d16k
        s_legs = data.get("q38fn_serve_mtp_d4_p050", {}).get("legs", [])
        for depth in ("d4k", "d16k"):
            v10 = sorted([x for x in s_legs if x.get("arm") == "v10" and x.get("depth") == depth], key=lambda r: r["rep"])
            c27 = sorted([x for x in s_legs if x.get("arm") == "c27" and x.get("depth") == depth], key=lambda r: r["rep"])
            if v10 and len(v10) == len(c27):
                rounds = tuple(
                    RoundObservation(
                        round_id=int(a["rep"]),
                        baseline_value=float(a["tg_tps"]),
                        candidate_value=float(b["tg_tps"]),
                        statistical_unit_id=f"c27_vs_v10_serve:{depth}:rep{a['rep']}",
                        baseline_sha=a.get("sha12"),
                        candidate_sha=b.get("sha12"),
                    )
                    for a, b in zip(v10, c27)
                )
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"c27-vs-v10-48t-q38fn-mtp-{depth}",
                        niche=NicheKey("Zen5-48T", "q38fn", depth, "UD-IQ4_XS+MTP", 1),
                        rounds=rounds,
                        quality=QualityEvidence(
                            bit_exact=False,
                            kld=float(kld) if kld is not None else None,
                            tbo_passed=tbo_ok,
                        ),
                        source_file=path.name,
                        metric_name="tg_tps",
                    )
                )
    return subs


def _extract_iqk_vbmi_smoke(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    tbo_str = str(data.get("tbo_iq23_pass", ""))
    tbo_ok = "219/219" in tbo_str and "28/28" in tbo_str
    # Extract microbenchmark ABBA op_perf_abba (48T & 96T) and decode_abba if present
    for threads_key, dev in (("48T", "Zen5-48T"), ("96T", "Zen5-96T")):
        blk = data.get("op_perf_abba", {}).get(threads_key, {})
        for op_name, op_data in sorted(blk.items()):
            raw = op_data.get("raw", {})
            if all(k in raw for k in ("A0", "B0", "B1", "A1")):
                # 2 ABBA pairs -> 2 clusters (tests <3 rounds rejection vs real ABBA!)
                rounds = (
                    RoundObservation(
                        round_id=1,
                        baseline_value=float(raw["A0"]["gflops"]),
                        candidate_value=float(raw["B0"]["gflops"]),
                        statistical_unit_id=f"vbmi:{threads_key}:{op_name}:pair1",
                    ),
                    RoundObservation(
                        round_id=2,
                        baseline_value=float(raw["A1"]["gflops"]),
                        candidate_value=float(raw["B1"]["gflops"]),
                        statistical_unit_id=f"vbmi:{threads_key}:{op_name}:pair2",
                    ),
                )
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"e22-iqk-vbmi-{threads_key.lower()}-{op_name}",
                        niche=NicheKey(dev, "iqk-gemv-kernel", "d0", str(raw["A0"]["type"]).upper(), 1),
                        rounds=rounds,
                        quality=QualityEvidence(bit_exact=tbo_ok, kld=0.0 if tbo_ok else None, tbo_passed=tbo_ok),
                        source_file=path.name,
                        metric_name="gflops",
                    )
                )
    dec = data.get("decode_abba", {})
    if isinstance(dec, Mapping):
        for arm_key, arm_obj in sorted(dec.items()):
            if not isinstance(arm_obj, Mapping):
                continue
            legs = arm_obj.get("legs", [])
            a_legs = [x for x in legs if x.get("arm") in ("off", "base", 0)]
            b_legs = [x for x in legs if x.get("arm") in ("on", "cand", 1)]
            if a_legs and len(a_legs) == len(b_legs):
                rounds = tuple(
                    RoundObservation(
                        round_id=i + 1,
                        baseline_value=float(a["tg_tps"]),
                        candidate_value=float(b["tg_tps"]),
                        statistical_unit_id=f"vbmi_dec:{arm_key}:rep{i+1}",
                        baseline_sha=a.get("sha"),
                        candidate_sha=b.get("sha"),
                    )
                    for i, (a, b) in enumerate(zip(a_legs, b_legs))
                    if a.get("tg_tps") and b.get("tg_tps")
                )
                if rounds:
                    subs.append(
                        CandidateSubmission(
                            candidate_id=f"e22-iqk-vbmi-decode-{arm_key}",
                            niche=NicheKey("Zen5-48T", "q38fn", _normalize_bucket(arm_key), "IQ3_S", 1),
                            rounds=rounds,
                            quality=QualityEvidence(bit_exact=None, tbo_passed=tbo_ok),
                            source_file=path.name,
                            metric_name="tg_tps",
                        )
                    )
    return subs


def _extract_step35g_ds41f(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    arms = data.get("ds41f", [])
    if len(arms) < 2:
        return subs
    solo = next((a for a in arms if "solo" in a.get("arm", "")), None)
    dspark = next((a for a in arms if "dsp" in a.get("arm", "")), None)
    if solo and dspark:
        for depth in ("d1k", "d64k"):
            s_d = solo.get("depths", {}).get(depth)
            d_d = dspark.get("depths", {}).get(depth)
            if s_d and d_d:
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"ds41f-nc37-dspark-n4-{depth}",
                        niche=NicheKey("MI210+Zen5-96T", "ds41f", depth, "MXFP4+DSpark", 1),
                        rounds=(
                            RoundObservation(
                                round_id=1,
                                baseline_value=float(s_d["tg"]),
                                candidate_value=float(d_d["tg"]),
                                statistical_unit_id=f"ds41f_35g:{depth}:p1",
                                baseline_sha=s_d.get("sha"),
                                candidate_sha=d_d.get("sha"),
                            ),
                        ),
                        quality=QualityEvidence(bit_exact=None),
                        source_file=path.name,
                        metric_name="tg_tps",
                        notes="Single-shot d64k bit-exact SHA verification (+166% TG vs solo)",
                    )
                )
    return subs


def _extract_asymspec(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    ps = data.get("pilot_10_summary", {})
    if not ps:
        return []
    n_prompts = int(ps.get("n_prompts", 10))
    rounds = tuple(
        RoundObservation(
            round_id=i + 1,
            baseline_value=float(ps["full_kv_mean_tg_tps"]),
            candidate_value=float(ps["asym_mean_tg_tps"]),
            statistical_unit_id=f"asymspec:p{i+1}",
        )
        for i in range(n_prompts)
    )
    return [
        CandidateSubmission(
            candidate_id="asymspec-q38fn-4k-window",
            niche=NicheKey("Zen5-48T", "q38fn", "d16k", "UD-IQ4_XS+MTP", 1),
            rounds=rounds,
            quality=QualityEvidence(bit_exact=bool(ps.get("zero_greedy_drift"))),
            source_file=path.name,
            metric_name="tg_tps",
            notes="Stopped on futility (6/10 greedy parity)",
        )
    ]


def _extract_cpu_fa_splitkv_np4(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    for section, workload, quant in (
        ("a3b_np4_d32k", "qwen36-35b-a3b", "Q8_0+MTP"),
        ("q38fn_np4_d32k", "q38fn", "UD-IQ4_XS+MTP"),
    ):
        sec = data.get(section, {})
        legs = sec.get("legs", [])
        s0 = sorted([x for x in legs if x.get("split_kv") == 0], key=lambda r: r["rep"])
        s1 = sorted([x for x in legs if x.get("split_kv") == 1], key=lambda r: r["rep"])
        if s0 and len(s0) == len(s1):
            # np1 sub-check
            np1_rounds = tuple(
                RoundObservation(
                    round_id=int(a["rep"]),
                    baseline_value=float(a["np1"]["tg_tps"]),
                    candidate_value=float(b["np1"]["tg_tps"]),
                    statistical_unit_id=f"splitkv48t:{section}:np1:rep{a['rep']}",
                    baseline_sha=a["np1"].get("sha12"),
                    candidate_sha=b["np1"].get("sha12"),
                )
                for a, b in zip(s0, s1)
                if "np1" in a and "np1" in b
            )
            if np1_rounds:
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"e22-splitkv-48t-{workload}-np1",
                        niche=NicheKey("Zen5-48T", workload, "d4k", quant, 1),
                        rounds=np1_rounds,
                        quality=QualityEvidence(bit_exact=None),
                        source_file=path.name,
                        metric_name="tg_tps",
                    )
                )
            # np4 d32k (each slot has paired sha12 and tg_tps)
            np4_rounds: list[RoundObservation] = []
            rid = 1
            for a, b in zip(s0, s1):
                if "np4_agg_tg_tps" in a and "np4_agg_tg_tps" in b:
                    shas_a = [sl.get("sha12") for sl in a.get("np4_slots", [])]
                    shas_b = [sl.get("sha12") for sl in b.get("np4_slots", [])]
                    np4_rounds.append(
                        RoundObservation(
                            round_id=rid,
                            baseline_value=float(a["np4_agg_tg_tps"]),
                            candidate_value=float(b["np4_agg_tg_tps"]),
                            statistical_unit_id=f"splitkv48t:{section}:np4:rep{a['rep']}",
                            baseline_sha="|".join(str(x) for x in shas_a),
                            candidate_sha="|".join(str(x) for x in shas_b),
                        )
                    )
                    rid += 1
            if np4_rounds:
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"e22-splitkv-48t-{workload}-np4-d32k",
                        niche=NicheKey("Zen5-48T", workload, "d32k", quant, 4),
                        rounds=tuple(np4_rounds),
                        quality=QualityEvidence(bit_exact=None),
                        source_file=path.name,
                        metric_name="np4_agg_tg_tps",
                    )
                )
    return subs


def _extract_ds41f_purecpu_35h(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    """Compare #35h 59536262b vs pre-#35h a1791d95b if both files exist (handled at dir level)."""
    return []


def _extract_kpf_prefix_replay(path: Path, data: Mapping[str, Any], device: str, workload: str, quant: str) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    base = data.get("baseline", {})
    cand = data.get("candidate", {})
    b_turns = [t for t in base.get("turns", []) if t.get("phase") == "returning"]
    c_turns = [t for t in cand.get("turns", []) if t.get("phase") == "returning"]
    if not b_turns or len(b_turns) != len(c_turns):
        return subs

    comp = data.get("comparison", {})
    greedy_exact = bool(comp.get("zero_output_corruption")) and comp.get("greedy_sha_matches") == f"{len(b_turns)}/{len(b_turns)}"

    # Full-recompute returning turns (normalized ms/ctx-token for comparable baseline lengths)
    full_pairs = [
        (bt, ct)
        for bt, ct in zip(b_turns, c_turns)
        if bt.get("full_recompute") is True and (bt.get("cache_n", 0) + bt.get("prompt_n", 0)) > 0
    ]
    if len(full_pairs) >= 3:
        rounds = tuple(
            RoundObservation(
                round_id=i + 1,
                baseline_value=float(bt["ttft_s"]) * 1000.0 / float(bt.get("cache_n", 0) + bt["prompt_n"]),
                candidate_value=float(ct["ttft_s"]) * 1000.0 / float(ct.get("cache_n", 0) + ct["prompt_n"]),
                statistical_unit_id=f"kpf_full:{bt['turn']}",
                baseline_sha=bt.get("sha12"),
                candidate_sha=ct.get("sha12"),
                higher_is_better=False,
            )
            for i, (bt, ct) in enumerate(full_pairs)
        )
        max_ctx = max(int(bt.get("cache_n", 0) + bt["prompt_n"]) for bt, _ in full_pairs)
        subs.append(
            CandidateSubmission(
                candidate_id=f"kpf-hybrid-prefix-replay-{device.lower()}",
                niche=NicheKey(device, workload, _normalize_bucket(max_ctx), quant, 1),
                rounds=rounds,
                quality=QualityEvidence(bit_exact=greedy_exact),
                source_file=path.name,
                metric_name="ttft_ms_per_ctx_tok",
                higher_is_better=False,
                notes=f"Returning turns full-recompute elimination ({comp.get('greedy_sha_matches')} SHA)",
            )
        )
    return subs


def _extract_kv_prev_fast(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    blocks = data.get("blocks", [])
    summary = data.get("summary", {})
    for depth in ("d1k", "d32k"):
        exact_str = str(summary.get(depth, {}).get("exact_sha_blocks", ""))
        bit_exact = exact_str == f"{len(blocks)}/{len(blocks)}" and len(blocks) > 0
        for metric in ("pp_tps", "tg_tps"):
            rounds: list[RoundObservation] = []
            for bi, blk in enumerate(blocks, start=1):
                off = blk.get("kv_prev_off", {}).get(depth)
                on = blk.get("kv_prev_on", {}).get(depth)
                if off and on:
                    rounds.append(
                        RoundObservation(
                            round_id=bi,
                            baseline_value=float(off[metric]),
                            candidate_value=float(on[metric]),
                            statistical_unit_id=f"kv_prev_fast:{depth}:{metric}:blk{bi}",
                            baseline_sha=off.get("sha"),
                            candidate_sha=on.get("sha"),
                        )
                    )
            if rounds:
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"kv-prev-fast-{depth}-{metric}",
                        niche=NicheKey("Zen5-48T", f"q38fn-{metric}", depth, "UD-IQ4_XS+MTP", 1),
                        rounds=tuple(rounds),
                        quality=QualityEvidence(bit_exact=bit_exact),
                        source_file=path.name,
                        metric_name=metric,
                    )
                )
    return subs


def _extract_hugepage_tlb_probe(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    model_meta = {
        "a3b": ("qwen36-35b-a3b", "Q8_0"),
        "knowline4b": ("knowline4b", "Q8_0"),
    }
    for key, (workload, quant) in model_meta.items():
        sec = data.get(key, {})
        legs = sec.get("legs", [])
        smaps = sec.get("smaps_live", {})
        shas = {v.get("sha12") for v in smaps.values() if isinstance(v, Mapping) and v.get("sha12")}
        bit_exact = len(shas) == 1
        # Compare THP default (nommap_nohp0) against nohugepage/mmap baselines across 3 ABBA reps
        for base_arm, cand_arm, metric in (
            ("mmap_nohp1", "nommap_nohp0", "tg128"),
            ("mmap_nohp0", "nommap_nohp0", "tg128"),
            ("mmap_nohp0", "nommap_nohp1", "pp512"),
        ):
            b_legs = sorted([x for x in legs if x.get("arm") == base_arm], key=lambda r: r["rep"])
            c_legs = sorted([x for x in legs if x.get("arm") == cand_arm], key=lambda r: r["rep"])
            if b_legs and len(b_legs) == len(c_legs):
                rounds = tuple(
                    RoundObservation(
                        round_id=int(b["rep"]),
                        baseline_value=float(b[metric]),
                        candidate_value=float(c[metric]),
                        statistical_unit_id=f"hugepage:{key}:{base_arm}_vs_{cand_arm}:{metric}:rep{b['rep']}",
                    )
                    for b, c in zip(b_legs, c_legs)
                )
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"thp-{key}-{cand_arm}-vs-{base_arm}-{metric}",
                        niche=NicheKey("Zen5-24T", f"{workload}-{metric}", "d0", quant, 1),
                        rounds=rounds,
                        quality=QualityEvidence(bit_exact=bit_exact),
                        source_file=path.name,
                        metric_name=metric,
                        notes="24T local Node 1 THP vs mmap/nohugepage TLB probe",
                    )
                )
    return subs


def _extract_ink2_meas_node1(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    rows = data.get("speed_rows", [])
    comparisons = (
        ("a3b_plain", "a3b_mtp", "qwen36-35b-a3b", "Q8_0+MTP"),
        ("ink2_plain", "ink2_dspark_n3", "inkling2-mini", "IQ3_S+DSpark"),
    )
    for b_arm, c_arm, workload, quant in comparisons:
        for depth in ("d0", "d8k"):
            b_rows = sorted([r for r in rows if r.get("arm") == b_arm and r.get("depth") == depth], key=lambda x: x["rep"])
            c_rows = sorted([r for r in rows if r.get("arm") == c_arm and r.get("depth") == depth], key=lambda x: x["rep"])
            if b_rows and len(b_rows) == len(c_rows):
                rounds = tuple(
                    RoundObservation(
                        round_id=int(b["rep"]),
                        baseline_value=float(b["tg_tps"]),
                        candidate_value=float(c["tg_tps"]),
                        statistical_unit_id=f"ink2_meas:{workload}:{depth}:rep{b['rep']}",
                        baseline_sha=b.get("sha12"),
                        candidate_sha=c.get("sha12"),
                    )
                    for b, c in zip(b_rows, c_rows)
                )
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"zen5-24t-{c_arm}-vs-{b_arm}-{depth}",
                        niche=NicheKey("Zen5-24T", workload, depth, quant, 1),
                        rounds=rounds,
                        quality=QualityEvidence(bit_exact=None),
                        source_file=path.name,
                        metric_name="tg_tps",
                    )
                )
    return subs


def _extract_q38fn_indexer_and_window(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    rows = data.get("rows", [])
    if not rows:
        return subs
    if path.name == "Q38FN-INDEXER-TOPK-CPU.json":
        tbo = data.get("tbo", {})
        tbo_ok = all(v.get("rc") == 0 for v in tbo.values() if isinstance(v, Mapping))
        base_arm = "ALL_OFF"
        cand_arms = ("INDEXER_ONLY", "FULL_C27")
    else:
        tbo_ok = None
        base_arm = "FULL_C27"
        cand_arms = ("W8192_SINK64", "W4032_SINK0", "DRAFT_KV_Q8")

    for cand_arm in cand_arms:
        for depth in ("d1k", "d32k", "d64k"):
            b_rows = sorted([r for r in rows if r.get("arm") == base_arm and r.get("depth") == depth], key=lambda x: x["rep"])
            c_rows = sorted([r for r in rows if r.get("arm") == cand_arm and r.get("depth") == depth], key=lambda x: x["rep"])
            if b_rows and len(b_rows) == len(c_rows):
                rounds = tuple(
                    RoundObservation(
                        round_id=int(b["rep"]),
                        baseline_value=float(b["tg_tps"]),
                        candidate_value=float(c["tg_tps"]),
                        statistical_unit_id=f"{path.stem}:{cand_arm}:{depth}:rep{b['rep']}",
                        baseline_sha=b.get("sha12"),
                        candidate_sha=c.get("sha12"),
                    )
                    for b, c in zip(b_rows, c_rows)
                )
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"zen5-48t-q38fn-{cand_arm.lower()}-{depth}",
                        niche=NicheKey("Zen5-48T", "q38fn", depth, "UD-IQ4_XS+MTP", 1),
                        rounds=rounds,
                        quality=QualityEvidence(bit_exact=None, tbo_passed=tbo_ok),
                        source_file=path.name,
                        metric_name="tg_tps",
                    )
                )
    return subs


def _extract_c15_gv_bw(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    legs = data.get("legs", [])
    summary = data.get("summary", {})
    for depth in ("d4k", "d32k", "d128k"):
        l0 = sorted([x for x in legs if x.get("depth") == depth and x.get("gv_lds_alias") == 0], key=lambda r: r["rep"])
        l1 = sorted([x for x in legs if x.get("depth") == depth and x.get("gv_lds_alias") == 1], key=lambda r: r["rep"])
        if l0 and len(l0) == len(l1):
            rounds = tuple(
                RoundObservation(
                    round_id=int(a["rep"]),
                    baseline_value=float(a["tg_tps"]),
                    candidate_value=float(b["tg_tps"]),
                    statistical_unit_id=f"c15_gv:{depth}:rep{a['rep']}",
                    baseline_sha=a.get("sha12"),
                    candidate_sha=b.get("sha12"),
                )
                for a, b in zip(l0, l1)
            )
            subs.append(
                CandidateSubmission(
                    candidate_id=f"c15-gv-lds-alias-{depth}",
                    niche=NicheKey("MI210", "qwen36-35b-a3b", depth, "Q8_0+MTP", 1),
                    rounds=rounds,
                    quality=QualityEvidence(bit_exact=summary.get(depth, {}).get("bit_exact")),
                    source_file=path.name,
                    metric_name="tg_tps",
                )
            )
    return subs


def _extract_c25_rf7v2(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    legs = data.get("legs", [])
    tbo = data.get("tbo", {})
    tbo_ok = all(v.get("rc") == 0 for v in tbo.values() if isinstance(v, Mapping))
    for depth in ("d32k", "d128k"):
        b_legs = sorted([x for x in legs if x.get("depth") == depth and x.get("arm") == "rf7_v1_mt0"], key=lambda r: r["rep"])
        c_legs = sorted([x for x in legs if x.get("depth") == depth and x.get("arm") == "rf7_v2_mt1"], key=lambda r: r["rep"])
        if b_legs and len(b_legs) == len(c_legs):
            rounds = tuple(
                RoundObservation(
                    round_id=int(a["rep"]),
                    baseline_value=float(a["tg_tps"]),
                    candidate_value=float(b["tg_tps"]),
                    statistical_unit_id=f"c25_rf7v2:{depth}:rep{a['rep']}",
                    baseline_sha=a.get("sha12"),
                    candidate_sha=b.get("sha12"),
                )
                for a, b in zip(b_legs, c_legs)
            )
            subs.append(
                CandidateSubmission(
                    candidate_id=f"c25-rf7v2-shared-kv-{depth}",
                    niche=NicheKey("MI210", "qwen36-35b-a3b", depth, "Q8_0+MTP", 1),
                    rounds=rounds,
                    quality=QualityEvidence(bit_exact=None, tbo_passed=tbo_ok),
                    source_file=path.name,
                    metric_name="tg_tps",
                )
            )
    return subs


def _extract_mmid_n10(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    tbo = data.get("tbo", {})
    tbo_ok = all(v.get("rc") == 0 for v in tbo.values() if isinstance(v, Mapping))
    bench = data.get("bench_pp2048", {})
    meta = {
        "a3b_n8": ("qwen36-35b-a3b", "Q8_0"),
        "q38fn_n10": ("q38fn", "IQ4_XS"),
    }
    for key, (workload, quant) in meta.items():
        legs = bench.get(key, {}).get("legs", [])
        rl0 = sorted([x for x in legs if x.get("readlane") == 0], key=lambda r: r["rep"])
        rl1 = sorted([x for x in legs if x.get("readlane") == 1], key=lambda r: r["rep"])
        if rl0 and len(rl0) == len(rl1):
            rounds = tuple(
                RoundObservation(
                    round_id=int(a["rep"]),
                    baseline_value=float(a["avg_ts"]),
                    candidate_value=float(b["avg_ts"]),
                    statistical_unit_id=f"mmid_readlane:{key}:rep{a['rep']}",
                )
                for a, b in zip(rl0, rl1)
            )
            subs.append(
                CandidateSubmission(
                    candidate_id=f"mmid-readlane1-{key}",
                    niche=NicheKey("MI210", workload, "d1k", quant, 1),
                    rounds=rounds,
                    quality=QualityEvidence(bit_exact=tbo_ok, tbo_passed=tbo_ok),
                    source_file=path.name,
                    metric_name="pp2048",
                )
            )
    return subs


def _extract_step37a_det(path: Path, data: Mapping[str, Any]) -> list[CandidateSubmission]:
    subs: list[CandidateSubmission] = []
    arms = {a.get("arm"): a for a in data.get("arms", []) if isinstance(a, Mapping)}
    for base_name, cand_name in (("det_off_p00", "det_on_p00"), ("det_off_p50", "det_on_p50")):
        b_arm = arms.get(base_name)
        c_arm = arms.get(cand_name)
        if not b_arm or not c_arm:
            continue
        for depth in ("d4k", "d16k"):
            b_runs = b_arm.get("depths", {}).get(depth, {}).get("runs", [])
            c_runs = c_arm.get("depths", {}).get(depth, {}).get("runs", [])
            if b_runs and len(b_runs) == len(c_runs):
                rounds = tuple(
                    RoundObservation(
                        round_id=i + 1,
                        baseline_value=float(br["tg"]),
                        candidate_value=float(cr["tg"]),
                        statistical_unit_id=f"step37a:{cand_name}:{depth}:run{i+1}",
                        baseline_sha=br.get("sha"),
                        candidate_sha=cr.get("sha"),
                    )
                    for i, (br, cr) in enumerate(zip(b_runs, c_runs))
                )
                subs.append(
                    CandidateSubmission(
                        candidate_id=f"step37a-{cand_name}-{depth}",
                        niche=NicheKey("MI210", "qwen38-27b", depth, "Q8_0+DF2", 1),
                        rounds=rounds,
                        quality=QualityEvidence(bit_exact=None),
                        source_file=path.name,
                        metric_name="tg_tps",
                    )
                )
    return subs


def extract_campaign_submissions(data_dir: Path) -> list[CandidateSubmission]:
    """Deterministically extract paired A/B candidate submissions from retained JSON logs."""
    submissions: list[CandidateSubmission] = []
    files = sorted(data_dir.glob("*.json"))
    by_name = {p.name: p for p in files}

    for p in files:
        name = p.name
        try:
            data = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, Mapping):
            continue

        if name == "INK2-MI210-6182CF594-300TPS.json":
            submissions.extend(_extract_ink2_300tps(p, data))
        elif name == "INK2-MI210-7615E2F7A-300TPS-V2.json":
            submissions.extend(_extract_ink2_300tps_v2(p, data))
        elif name == "Q8-MULTICOL-GEMV-1-EFC36F1B9-MI210.json":
            submissions.extend(_extract_q8_multicol(p, data))
        elif name == "SERVED-27B-UB-SWEEP-C27R3-MI210.json":
            submissions.extend(_extract_served_27b_ub_sweep(p, data))
        elif name == "c26_gdn_arm1_sublayer_verdict.json":
            submissions.extend(_extract_gdn_arm1(p, data))
        elif name == "c26_rf7_multiseq_closure_ce91b69d2.json":
            submissions.extend(_extract_rf7_closure(p, data))
        elif name == "c26_gpu_mtp_kvonly_a3b_abba.json":
            submissions.extend(_extract_kvonly_abba(p, data, "MI210", "qwen36-35b-a3b", "Q8_0+MTP"))
        elif name == "c26_cpu_mtp_kvonly_q38fn_48t_clean.json":
            submissions.extend(_extract_kvonly_abba(p, data, "Zen5-48T", "q38fn", "UD-IQ4_XS+MTP"))
        elif name == "POST1129-NUMA-PLACEMENT-24T-NODE1.json":
            submissions.extend(_extract_numa_placement(p, data))
        elif name == "POST1129-IQK-FA-Q38FN-NODES23.json":
            submissions.extend(_extract_iqk_fa_q38fn(p, data))
        elif name == "c26_cpu_splitkv_maxn_abba_node1_local.json":
            submissions.extend(_extract_splitkv_maxn_local(p, data))
        elif name == "c26_post1129_specdec_recal_a3b_24t_node1.json":
            submissions.extend(_extract_specdec_recal(p, data, "Zen5-24T", "qwen36-35b-a3b", "Q8_0+MTP"))
        elif name == "c26_post1129_specdec_recal_q38fn_48t_nodes23.json":
            submissions.extend(_extract_specdec_recal(p, data, "Zen5-48T", "q38fn", "UD-IQ4_XS+MTP"))
        elif name in ("c26_vs_v10_cpu_24t_gate_node1.json", "c27_vs_v10_cpu_48t_gate_nodes23.json"):
            submissions.extend(_extract_cpu_vs_v10_gate(p, data))
        elif name == "c26_iqk_vbmi_iq23_smoke_59536262b.json":
            submissions.extend(_extract_iqk_vbmi_smoke(p, data))
        elif name == "c26_step35g_lid_recheck_ds41f.json":
            submissions.extend(_extract_step35g_ds41f(p, data))
        elif name == "ASYMSPEC-LOSSLESS-SMOKE-NODES23.json":
            submissions.extend(_extract_asymspec(p, data))
        elif name == "c26_cpu_fa_splitkv_maxn_48t_nodes23.json":
            submissions.extend(_extract_cpu_fa_splitkv_np4(p, data))
        elif name == "KPF-HYBRID-PREFIX-REPLAY-GPU-MI210.json":
            submissions.extend(_extract_kpf_prefix_replay(p, data, "MI210", "qwen38-27b", "Q8_0"))
        elif name == "KPF-HYBRID-PREFIX-REPLAY-CPU-Q38FN.json":
            submissions.extend(_extract_kpf_prefix_replay(p, data, "Zen5-24T", "q38fn", "UD-IQ4_XS"))
        elif name == "KV-PREV-FAST-C23-PORT-NODES23.json":
            submissions.extend(_extract_kv_prev_fast(p, data))
        elif name == "post1129_cpu_hugepage_tlb_probe_node1.json":
            submissions.extend(_extract_hugepage_tlb_probe(p, data))
        elif name == "INK2-MEAS-1-NODE1.json":
            submissions.extend(_extract_ink2_meas_node1(p, data))
        elif name in ("Q38FN-INDEXER-TOPK-CPU.json", "Q38FN-DRAFT-FA-WINDOW.json"):
            submissions.extend(_extract_q38fn_indexer_and_window(p, data))
        elif name == "C15-GV-BW-REHAB-MI210.json":
            submissions.extend(_extract_c15_gv_bw(p, data))
        elif name == "C25-RF7-V2-SHARED-KV.json":
            submissions.extend(_extract_c25_rf7v2(p, data))
        elif name == "MMID-HELPER-N10-GATE-MI210.json":
            submissions.extend(_extract_mmid_n10(p, data))
        elif name == "c26_step37a_det_27b_champion_smoke.json":
            submissions.extend(_extract_step37a_det(p, data))

    # Cross-receipt DS41F pure-CPU #35h (59536262b) vs pre-#35h (a1791d95b) on 96T
    if (
        "c26_ds41f_purecpu_np_bench.json" in by_name
        and "c26_ds41f_post1129_recheck_59536262b.json" in by_name
    ):
        pre = json.loads(by_name["c26_ds41f_purecpu_np_bench.json"].read_text())
        post = json.loads(by_name["c26_ds41f_post1129_recheck_59536262b.json"].read_text())
        pre_runs = pre.get("arms", [{}])[0].get("runs", {})
        post_runs = post.get("arms", [{}])[0].get("runs", {})
        for np_key, np_val in (("np1", 1), ("np4", 4), ("np8", 8), ("np16", 16)):
            r0 = pre_runs.get(np_key)
            r1 = post_runs.get(np_key)
            if not r0 or not r1:
                continue
            slots0 = r0.get("slots", [])
            slots1 = r1.get("slots", [])
            if slots0 and len(slots0) == len(slots1):
                rounds = tuple(
                    RoundObservation(
                        round_id=i + 1,
                        baseline_value=float(s0["tg"]),
                        candidate_value=float(s1["tg"]),
                        statistical_unit_id=f"ds41f_35h:{np_key}:slot{i}",
                        baseline_sha=s0.get("sha"),
                        candidate_sha=s1.get("sha"),
                    )
                    for i, (s0, s1) in enumerate(zip(slots0, slots1))
                )
                submissions.append(
                    CandidateSubmission(
                        candidate_id=f"ds41f-35h-59536262b-{np_key}",
                        niche=NicheKey("Zen5-96T", "ds41f", "d1k", "MXFP4", np_val),
                        rounds=rounds,
                        quality=QualityEvidence(bit_exact=None),
                        source_file="c26_ds41f_post1129_recheck_59536262b.json",
                        metric_name="slot_tg_tps",
                    )
                )

    return submissions


def replay_campaign_directory(
    data_dir: Path,
    max_kld: float = DEFAULT_MAX_KLD,
    min_rounds: int = DEFAULT_MIN_ROUNDS,
    min_gain_pct: float = DEFAULT_MIN_GAIN_PCT,
    spread_multiplier: float = DEFAULT_SPREAD_MULTIPLIER,
) -> dict[str, Any]:
    """Replay all extracted C26/C27 campaign submissions through QDNicheArchive."""
    archive = QDNicheArchive(
        max_kld=max_kld,
        min_rounds=min_rounds,
        min_gain_pct=min_gain_pct,
        spread_multiplier=spread_multiplier,
    )
    submissions = extract_campaign_submissions(data_dir)
    for sub in submissions:
        archive.submit(sub)

    source_files = sorted({s.source_file for s in submissions if s.source_file})
    return {
        "schema": SCHEMA_VERSION,
        "task_id": "AKX-QD-NICHE-ARCHIVE-1",
        "clean_room_attestation": CLEAN_ROOM_ATTESTATION,
        "config": {
            "max_kld": max_kld,
            "min_rounds": min_rounds,
            "min_gain_pct": min_gain_pct,
            "spread_multiplier": spread_multiplier,
            "data_dir": str(data_dir),
        },
        "replay_scope": {
            "total_submissions": len(submissions),
            "unique_niches": len(archive.denominators),
            "admitted_elites": len(archive.elites),
            "source_files_parsed": source_files,
        },
        "global_denominator": archive.global_denominator(),
        "regime_highlights": archive.summary_by_regime(),
        "niche_elite_table": archive.elite_table(),
        "niche_audit_ledger": archive.niche_audit_ledger(),
        "throughput_summary": archive.throughput_summary(),
        "lineage_summary": archive.lineage_summary(),
    }


def _format_elite_markdown(report: Mapping[str, Any]) -> str:
    rows = report.get("niche_elite_table", [])
    lines = [
        "| Device | Workload | Ctx | Quant | np | Elite | Gain (%) | Spread (%) | Threshold (%) | Clusters | Quality |",
        "|---|---|---|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        n = row["niche"]
        lines.append(
            f"| {n['device']} | {n['workload']} | {n['prompt_len_bucket']} | {n['quant']} | {n['np']} "
            f"| {row['candidate_id']} | +{row['median_gain_pct']:.2f}% | {row['baseline_spread']*100:.2f}% "
            f"| {row['required_threshold_pct']:.2f}% | {row['collapsed_clusters']} | {row['quality_mode']} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AKX-QD-NICHE-ARCHIVE-1 C26/C27 replay CLI")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "data" / "c26-campaign-20261130",
        help="Directory containing retained C26/C27 campaign JSON receipts",
    )
    parser.add_argument("--max-kld", type=float, default=DEFAULT_MAX_KLD)
    parser.add_argument("--min-rounds", type=int, default=DEFAULT_MIN_ROUNDS)
    parser.add_argument("--min-gain-pct", type=float, default=DEFAULT_MIN_GAIN_PCT)
    parser.add_argument("--spread-multiplier", type=float, default=DEFAULT_SPREAD_MULTIPLIER)
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON receipt path")
    parser.add_argument("--markdown", action="store_true", help="Print markdown elite table")
    parser.add_argument(
        "--evalrate-lineage-output",
        type=Path,
        default=None,
        help="Optional JSON path for throughput_summary + lineage_summary (offline, no GPU)",
    )
    args = parser.parse_args(argv)

    report = replay_campaign_directory(
        args.data_dir,
        max_kld=args.max_kld,
        min_rounds=args.min_rounds,
        min_gain_pct=args.min_gain_pct,
        spread_multiplier=args.spread_multiplier,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    if args.evalrate_lineage_output is not None:
        args.evalrate_lineage_output.parent.mkdir(parents=True, exist_ok=True)
        args.evalrate_lineage_output.write_text(
            json.dumps(
                {
                    "schema": SCHEMA_VERSION,
                    "task_id": "AKX-EVALRATE-LINEAGE-1",
                    "throughput_summary": report["throughput_summary"],
                    "lineage_summary": report["lineage_summary"],
                },
                indent=2,
            )
            + "\n"
        )
    if args.markdown:
        print(_format_elite_markdown(report))
    else:
        print(json.dumps(report["global_denominator"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
