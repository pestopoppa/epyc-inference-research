#!/usr/bin/env python3
"""Offline AP-DGM-SEL parent-selection algorithms, diversity metrics, and journal replay.

Implements the non-inference offline algorithm and read-only journal-replay slice
for AP-DGM-SEL (Darwin-Godel Machine parent selection with performance x
inverse-descendant-count exploration weighting), alongside HGM clade Beta Thompson
sampling, greedy-best (score-only argmax), and uniform-archive baselines.

Zero inference, zero live server calls, and zero mutations to external logs or
handoffs. Historical journals lacking prospective eligible-parent menus or paired
continuations are reported honestly as ``not_evaluable`` for causal continuation
while still surfacing exact read-only lineage and child-concentration diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

CONTRACT_VERSION = "epyc.ap_dgm_sel_replay.v1"
ERA_ID = "E22-cpu-membw-ddr5-5600-20261129"
MAX_FLOAT_DECIMALS = 6

DEFAULT_JOURNAL_PATHS: tuple[Path, ...] = (
    Path("/workspace/repos/epyc-orchestrator/orchestration/autopilot_journal.jsonl"),
    Path("/workspace/repos/epyc-orchestrator/orchestration/autopilot_journal_1.jsonl"),
)

VALID_STATUSES = ("scored", "failure", "invalid", "abstention")

_LONG_DIGIT_RE = re.compile(r"(?<![0-9a-fA-F])\d{12,19}(?![0-9a-fA-F])")
_RAW_LONG_DIGIT_RE = re.compile(r"(?<!\d)\d{12,19}(?!\d)")
_VIDYA_BELIEF_RE = re.compile(r"\[(?:no-)?belief\s*:", re.IGNORECASE)


class SelectionError(ValueError):
    """Fail-closed error raised on invalid archives, parameters, or replay inputs."""


@dataclass(frozen=True)
class Candidate:
    """Single archive candidate evaluated for parent selection."""

    candidate_id: str
    score: float
    n_children: int = 0
    branch_id: str = ""
    valid: bool = True
    status: str = "scored"
    descendant_outcomes: tuple[float, ...] = ()
    species: str = ""
    timestamp: str = ""

    def effective_branch(self) -> str:
        return self.branch_id or self.candidate_id


@dataclass(frozen=True)
class DGMConfig:
    """Predeclared hyperparameters for DGM transformed-score x inverse-child weighting."""

    lam: float = 8.0
    alpha: float = 1.0
    kappa: float = 1.0
    center_mode: str = "median"  # "median" | "mean" | "fixed"
    fixed_center: float = 0.5
    mad_normalize: bool = False
    seed: int = 42


@dataclass(frozen=True)
class HGMConfig:
    """Predeclared hyperparameters for HGM clade Beta Thompson sampling."""

    prior_alpha: float = 1.0
    prior_beta: float = 1.0
    seed: int = 42


# ---------------------------------------------------------------------------
# Hygiene & deterministic hashing utilities
# ---------------------------------------------------------------------------


def round_floats(obj: Any, ndigits: int = MAX_FLOAT_DECIMALS) -> Any:
    """Recursively round finite floats to <= ndigits decimals and normalize -0.0."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise SelectionError(f"Non-finite float encountered during serialization: {obj!r}")
        rounded = round(obj, ndigits)
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(obj, dict):
        return {str(k): round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(item, ndigits) for item in obj]
    if isinstance(obj, tuple):
        return [round_floats(item, ndigits) for item in obj]
    return obj


def check_json_hygiene(payload: Any) -> list[str]:
    """Validate receipt cleanliness: no /tmp/, no 12-19 digit tokens, no belief tags, <=6dp."""
    violations: list[str] = []

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, bool):
            return
        if isinstance(node, float):
            if not math.isfinite(node):
                violations.append(f"non_finite_float:{path}")
            elif abs(node - round(node, MAX_FLOAT_DECIMALS)) > 1e-12:
                violations.append(f"float_exceeds_{MAX_FLOAT_DECIMALS}_decimals:{path}={node!r}")
        elif isinstance(node, dict):
            for k, v in node.items():
                _walk(v, f"{path}.{k}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")

    _walk(payload, "$")
    serialized = json.dumps(payload, sort_keys=True)
    if "/tmp/" in serialized:
        violations.append("forbidden_tmp_path")
    if _VIDYA_BELIEF_RE.search(serialized):
        violations.append("forbidden_vidya_belief_tag")
    if _LONG_DIGIT_RE.findall(serialized) or _RAW_LONG_DIGIT_RE.findall(serialized):
        # Allow pure 64-hex sha256 strings only if not matching decimal runs outside hex;
        # check decimal tokens on non-sha256 fields strictly.
        if _LONG_DIGIT_RE.findall(serialized):
            violations.append("contains_12_to_19_digit_token")
        else:
            # Verify raw match did not occur outside 64-char hex strings.
            def _check_strings(node: Any, path: str) -> None:
                if isinstance(node, str):
                    is_hex64 = len(node) == 64 and all(c in "0123456789abcdefABCDEF" for c in node)
                    if not is_hex64 and _RAW_LONG_DIGIT_RE.search(node):
                        violations.append(f"contains_12_to_19_digit_token:{path}")
                elif isinstance(node, (int,)) and not isinstance(node, bool):
                    if 10**11 <= abs(node) < 10**19:
                        violations.append(f"contains_12_to_19_digit_int:{path}")
                elif isinstance(node, dict):
                    for k, v in node.items():
                        _check_strings(v, f"{path}.{k}")
                elif isinstance(node, (list, tuple)):
                    for idx, item in enumerate(node):
                        _check_strings(item, f"{path}[{idx}]")

            _check_strings(payload, "$")
    return sorted(set(violations))


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _derive_seed(base_seed: int, step_key: str, policy: str) -> int:
    digest = hashlib.sha256(_canonical_bytes([base_seed, step_key, policy])).hexdigest()
    return int(digest[:16], 16)


# ---------------------------------------------------------------------------
# Validation & core probability / selection math
# ---------------------------------------------------------------------------


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SelectionError(f"{name} must be numeric, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise SelectionError(f"{name} must be finite, got {val!r}")
    return fval


def _require_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise SelectionError(f"{name} must be an integer, got {type(val).__name__}")
    if val < 0:
        raise SelectionError(f"{name} must be >= 0, got {val}")
    return val


def validate_candidates(candidates: Sequence[Candidate]) -> list[Candidate]:
    """Validate candidate archive fail-closed; return valid eligible candidates."""
    if not candidates:
        raise SelectionError("Archive cannot be empty.")
    seen_ids: set[str] = set()
    eligible: list[Candidate] = []
    for c in candidates:
        if not isinstance(c.candidate_id, str) or not c.candidate_id:
            raise SelectionError("Every candidate must have a non-empty string candidate_id.")
        if c.candidate_id in seen_ids:
            raise SelectionError(f"Duplicate candidate_id in archive: {c.candidate_id!r}")
        seen_ids.add(c.candidate_id)
        _require_finite_float(c.score, f"candidate[{c.candidate_id}].score")
        _require_nonneg_int(c.n_children, f"candidate[{c.candidate_id}].n_children")
        if c.status not in VALID_STATUSES:
            raise SelectionError(
                f"candidate[{c.candidate_id}].status={c.status!r} not in {VALID_STATUSES}"
            )
        for idx, out_val in enumerate(c.descendant_outcomes):
            fv = _require_finite_float(
                out_val, f"candidate[{c.candidate_id}].descendant_outcomes[{idx}]"
            )
            if not 0.0 <= fv <= 1.0:
                raise SelectionError(
                    f"candidate[{c.candidate_id}].descendant_outcomes[{idx}] must be in [0, 1]"
                )
        if c.valid and c.status == "scored":
            eligible.append(c)
    if not eligible:
        raise SelectionError("Archive has zero valid/scored eligible candidates.")
    return sorted(eligible, key=lambda item: item.candidate_id)


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _sigmoid(z: float) -> float:
    clamped = max(-700.0, min(700.0, z))
    return 1.0 / (1.0 + math.exp(-clamped))


def compute_dgm_weights(
    candidates: Sequence[Candidate],
    config: DGMConfig = DGMConfig(),
) -> dict[str, float]:
    """Compute DGM weights: w_i = sigmoid(lam * (score_i - center) / scale) / (1 + alpha * n_i)^kappa.

    Cold-start semantics: ``n_children == 0`` gives denominator ``1.0``.
    Invalid/non-scored candidates receive weight ``0.0`` while remaining validated.
    """
    _require_finite_float(config.lam, "config.lam")
    if config.lam <= 0.0:
        raise SelectionError(f"config.lam must be > 0, got {config.lam}")
    _require_finite_float(config.alpha, "config.alpha")
    if config.alpha < 0.0:
        raise SelectionError(f"config.alpha must be >= 0, got {config.alpha}")
    _require_finite_float(config.kappa, "config.kappa")
    if config.kappa < 0.0:
        raise SelectionError(f"config.kappa must be >= 0, got {config.kappa}")
    _require_finite_float(config.fixed_center, "config.fixed_center")
    if config.center_mode not in ("median", "mean", "fixed"):
        raise SelectionError(f"Invalid center_mode: {config.center_mode!r}")

    eligible = validate_candidates(candidates)
    scores = [float(c.score) for c in eligible]
    if config.center_mode == "median":
        center = _median(scores)
    elif config.center_mode == "mean":
        center = sum(scores) / len(scores)
    else:
        center = float(config.fixed_center)

    if config.mad_normalize:
        med = _median(scores)
        mad = _median([abs(s - med) for s in scores])
        scale = max(mad, 1e-6)
    else:
        scale = 1.0

    weights: dict[str, float] = {c.candidate_id: 0.0 for c in candidates}
    total_mass = 0.0
    for c in eligible:
        z = config.lam * (float(c.score) - center) / scale
        perf_term = _sigmoid(z)
        inv_child_term = 1.0 / ((1.0 + config.alpha * float(c.n_children)) ** config.kappa)
        w = perf_term * inv_child_term
        if not math.isfinite(w) or w <= 0.0:
            raise SelectionError(f"Non-positive DGM weight for {c.candidate_id}: {w!r}")
        weights[c.candidate_id] = w
        total_mass += w

    if total_mass <= 0.0 or not math.isfinite(total_mass):
        raise SelectionError("DGM weights produced zero positive sampling mass.")
    return weights


def weights_to_probabilities(weights: dict[str, float]) -> dict[str, float]:
    """Normalize nonnegative weights into a probability distribution summing to 1.0."""
    if not weights:
        raise SelectionError("Cannot normalize empty weight mapping.")
    total = sum(weights.values())
    if total <= 0.0 or not math.isfinite(total):
        raise SelectionError(f"Total weight mass must be finite and > 0, got {total!r}")
    return {cid: float(w) / total for cid, w in sorted(weights.items())}


def _categorical_draw(probs: dict[str, float], seed: int) -> str:
    ordered = sorted(probs.items())
    total = sum(p for _, p in ordered)
    if total <= 0.0 or not math.isfinite(total):
        raise SelectionError("Categorical draw requires positive finite probability mass.")
    target = random.Random(seed).random() * total
    for cid, p in ordered:
        if p <= 0.0:
            continue
        target -= p
        if target < 0.0:
            return cid
    for cid, p in reversed(ordered):
        if p > 0.0:
            return cid
    raise SelectionError("No candidate with positive probability in categorical draw.")


def select_parent(
    candidates: Sequence[Candidate],
    *,
    policy: str = "dgm_sigmoid_inv_child",
    seed: int = 42,
    step_key: str = "step_0",
    dgm_config: DGMConfig | None = None,
    hgm_config: HGMConfig | None = None,
) -> tuple[str, dict[str, float]]:
    """Select one parent candidate and return ``(selected_id, probability_distribution)``."""
    eligible = validate_candidates(candidates)
    all_ids = sorted(c.candidate_id for c in candidates)

    if policy == "greedy_best":
        winner = min(eligible, key=lambda c: (-float(c.score), c.candidate_id)).candidate_id
        probs = {cid: (1.0 if cid == winner else 0.0) for cid in all_ids}
        return winner, probs

    if policy == "uniform_archive":
        p_val = 1.0 / len(eligible)
        eligible_set = {c.candidate_id for c in eligible}
        probs = {cid: (p_val if cid in eligible_set else 0.0) for cid in all_ids}
        draw_seed = _derive_seed(seed, step_key, policy)
        return _categorical_draw(probs, draw_seed), probs

    if policy in ("dgm_sigmoid_inv_child", "dgm_mad", "dgm_power"):
        cfg = dgm_config or DGMConfig(seed=seed)
        if policy == "dgm_mad" and dgm_config is None:
            cfg = DGMConfig(lam=3.0, alpha=1.0, kappa=1.0, center_mode="median", mad_normalize=True, seed=seed)
        elif policy == "dgm_power" and dgm_config is None:
            cfg = DGMConfig(lam=8.0, alpha=1.0, kappa=1.5, center_mode="median", mad_normalize=False, seed=seed)
        weights = compute_dgm_weights(candidates, cfg)
        probs = weights_to_probabilities(weights)
        draw_seed = _derive_seed(cfg.seed if dgm_config is not None else seed, step_key, policy)
        return _categorical_draw(probs, draw_seed), probs

    if policy == "hgm_clade_cmp":
        hcfg = hgm_config or HGMConfig(seed=seed)
        _require_finite_float(hcfg.prior_alpha, "hgm_config.prior_alpha")
        _require_finite_float(hcfg.prior_beta, "hgm_config.prior_beta")
        if hcfg.prior_alpha <= 0.0 or hcfg.prior_beta <= 0.0:
            raise SelectionError("HGM Beta priors must be strictly positive.")
        draw_seed = _derive_seed(hcfg.seed if hgm_config is not None else seed, step_key, policy)
        rng = random.Random(draw_seed)
        samples: list[tuple[str, float]] = []
        means: dict[str, float] = {cid: 0.0 for cid in all_ids}
        for c in eligible:
            vals = c.descendant_outcomes
            alpha_post = hcfg.prior_alpha + sum(vals)
            beta_post = hcfg.prior_beta + sum(1.0 - v for v in vals)
            samples.append((c.candidate_id, rng.betavariate(alpha_post, beta_post)))
            means[c.candidate_id] = alpha_post / (alpha_post + beta_post)
        winner = min(samples, key=lambda pair: (-pair[1], pair[0]))[0]
        # Report normalized posterior mean weights alongside stochastic Thompson winner.
        probs = weights_to_probabilities(means)
        return winner, probs

    raise SelectionError(f"Unknown selection policy: {policy!r}")


# ---------------------------------------------------------------------------
# Archive diversity & concentration metrics
# ---------------------------------------------------------------------------


def compute_distribution_diversity(
    probs: dict[str, float],
    candidates: Sequence[Candidate] | None = None,
) -> dict[str, Any]:
    """Compute ESS, Shannon entropy, normalized entropy, HHI, and top-1 concentration."""
    positive = [p for p in probs.values() if p > 0.0]
    n_total = len(probs)
    n_support = len(positive)
    if n_support == 0:
        raise SelectionError("Distribution has zero positive support.")
    hhi = sum(p * p for p in positive)
    ess = 1.0 / hhi
    entropy = -sum(p * math.log(p) for p in positive)
    max_entropy = math.log(n_total) if n_total > 1 else 0.0
    norm_entropy = (entropy / max_entropy) if max_entropy > 0.0 else 0.0

    # Branch-aggregated entropy if candidates supplied
    branch_coverage_expected = None
    if candidates is not None:
        branch_probs: dict[str, float] = {}
        for c in candidates:
            b = c.effective_branch()
            branch_probs[b] = branch_probs.get(b, 0.0) + probs.get(c.candidate_id, 0.0)
        total_branches = len(branch_probs)
        covered_branches = sum(1 for bp in branch_probs.values() if bp > 1e-9)
        branch_coverage_expected = (covered_branches / total_branches) if total_branches else 0.0

    return round_floats(
        {
            "archive_size": n_total,
            "positive_support": n_support,
            "effective_sample_size": ess,
            "normalized_ess": ess / n_total,
            "shannon_entropy": entropy,
            "normalized_entropy": norm_entropy,
            "herfindahl_index": hhi,
            "top1_probability": max(positive),
            "positive_branch_coverage": branch_coverage_expected,
        }
    )


def compute_empirical_diversity(
    selected_ids: Sequence[str],
    candidates: Sequence[Candidate],
) -> dict[str, Any]:
    """Compute diversity metrics from empirical parent selections over T decisions."""
    if not selected_ids:
        raise SelectionError("Cannot compute empirical diversity over empty selections.")
    id_to_branch = {c.candidate_id: c.effective_branch() for c in candidates}
    total_branches = len(set(id_to_branch.values()))
    counts: dict[str, int] = {}
    branches_seen: set[str] = set()
    for cid in selected_ids:
        counts[cid] = counts.get(cid, 0) + 1
        branches_seen.add(id_to_branch.get(cid, cid))
    n_draws = len(selected_ids)
    emp_probs = {c.candidate_id: counts.get(c.candidate_id, 0) / n_draws for c in candidates}
    base = compute_distribution_diversity(emp_probs, candidates)
    base["selections_total"] = n_draws
    base["distinct_parents_selected"] = len(counts)
    base["distinct_branches_selected"] = len(branches_seen)
    base["total_branches_available"] = total_branches
    base["distinct_branch_coverage"] = (
        len(branches_seen) / total_branches if total_branches > 0 else 0.0
    )
    return round_floats(base)


# ---------------------------------------------------------------------------
# Synthetic multi-modal fitness landscapes & premature-convergence benchmarks
# ---------------------------------------------------------------------------


def build_four_basin_snapshot() -> list[Candidate]:
    """Static 12-candidate 4-peak archive contrasting saturated vs underexplored peaks."""
    return [
        Candidate("peakA_saturated", score=0.90, n_children=12, branch_id="basin_A", descendant_outcomes=(0.8, 0.7, 0.6)),
        Candidate("peakA_sub1", score=0.84, n_children=4, branch_id="basin_A", descendant_outcomes=(0.5, 0.6)),
        Candidate("peakB_fresh", score=0.88, n_children=0, branch_id="basin_B", descendant_outcomes=()),
        Candidate("peakB_sib", score=0.79, n_children=1, branch_id="basin_B", descendant_outcomes=(0.8,)),
        Candidate("peakC_mid", score=0.76, n_children=1, branch_id="basin_C", descendant_outcomes=(0.9, 0.8)),
        Candidate("peakC_leaf", score=0.71, n_children=0, branch_id="basin_C", descendant_outcomes=()),
        Candidate("peakD_low", score=0.58, n_children=0, branch_id="basin_D", descendant_outcomes=()),
        Candidate("peakD_tail", score=0.45, n_children=0, branch_id="basin_D", descendant_outcomes=()),
        Candidate("dist_1", score=0.38, n_children=0, branch_id="basin_E", descendant_outcomes=()),
        Candidate("dist_2", score=0.31, n_children=0, branch_id="basin_F", descendant_outcomes=()),
        Candidate("invalid_fail", score=0.99, n_children=0, branch_id="basin_X", valid=False, status="invalid"),
        Candidate("abstain_row", score=0.95, n_children=0, branch_id="basin_Y", valid=True, status="abstention"),
    ]


def _landscape_child_outcome(branch_id: str, depth: int, child_idx: int) -> tuple[float, float]:
    """Deterministic multi-modal landscape transition returning ``(child_score, clade_signal)``.

    - ``basin_trap``: high initial score (0.82) that saturates quickly (max 0.84) and yields
      declining descendant signals so greedy selection gets trapped.
    - ``basin_stepping``: modest start (0.62) requiring 3 stepping stones to reach the
      global optimum (0.96).
    - ``basin_medium``: moderate plateau peaking at 0.87.
    - ``basin_distractor_*``: low-quality distractor peaks (0.28..0.46) that penalize purely
      uniform exploration.
    """
    if branch_id == "basin_trap":
        # Plateau ceiling at 0.84; repeated expansions plateau or regress.
        if depth == 0 and child_idx == 0:
            return 0.84, 0.55
        score = max(0.72, 0.835 - 0.018 * child_idx - 0.012 * depth)
        return score, 0.35
    if branch_id == "basin_stepping":
        # Stepping-stone climb: depth 0 -> 0.72, depth 1 -> 0.85, depth 2 -> 0.96 (global opt).
        ladder = {
            0: (0.72, 0.78),
            1: (0.85, 0.88),
            2: (0.96, 0.97),
        }
        base_score, sig = ladder.get(depth, (0.96 - 0.005 * child_idx, 0.95))
        jitter = -0.01 * min(child_idx, 3) if depth < 2 else 0.0
        return max(0.50, base_score + jitter), sig
    if branch_id == "basin_medium":
        if depth == 0:
            return 0.78, 0.65
        if depth == 1:
            return 0.87, 0.72
        return max(0.75, 0.86 - 0.01 * child_idx), 0.60
    # Distractor basins stay low-scoring
    return max(0.22, 0.42 - 0.03 * depth - 0.02 * child_idx), 0.20


def simulate_multimodal_trajectory(
    *,
    policy: str,
    seed: int = 42,
    steps: int = 24,
    dgm_config: DGMConfig | None = None,
    hgm_config: HGMConfig | None = None,
) -> dict[str, Any]:
    """Run one deterministic offline multi-step archive rollout on the deceptive landscape."""
    if steps < 1:
        raise SelectionError("steps must be >= 1")

    initial_specs = [
        ("trap_root", 0.82, "basin_trap", 0, (0.65, 0.50)),
        ("medium_root", 0.68, "basin_medium", 0, (0.62,)),
        ("stepping_root", 0.62, "basin_stepping", 0, (0.75,)),
        ("dist_root_1", 0.40, "basin_distractor_1", 0, (0.25,)),
        ("dist_root_2", 0.34, "basin_distractor_2", 0, (0.20,)),
        ("dist_root_3", 0.28, "basin_distractor_3", 0, (0.18,)),
    ]
    nodes: dict[str, dict[str, Any]] = {}
    lineage_ancestors: dict[str, list[str]] = {}
    for cid, score, branch, depth, outcomes in initial_specs:
        nodes[cid] = {
            "candidate_id": cid,
            "score": score,
            "n_children": 0,
            "branch_id": branch,
            "depth": depth,
            "descendant_outcomes": list(outcomes),
        }
        lineage_ancestors[cid] = []

    selected_parents: list[str] = []
    step_ess_values: list[float] = []
    step_entropy_values: list[float] = []

    for step in range(steps):
        archive = [
            Candidate(
                candidate_id=n["candidate_id"],
                score=n["score"],
                n_children=n["n_children"],
                branch_id=n["branch_id"],
                descendant_outcomes=tuple(n["descendant_outcomes"]),
            )
            for n in nodes.values()
        ]
        chosen_id, probs = select_parent(
            archive,
            policy=policy,
            seed=seed,
            step_key=f"traj_{step}",
            dgm_config=dgm_config,
            hgm_config=hgm_config,
        )
        div = compute_distribution_diversity(probs, archive)
        step_ess_values.append(float(div["effective_sample_size"]))
        step_entropy_values.append(float(div["shannon_entropy"]))
        selected_parents.append(chosen_id)

        parent_node = nodes[chosen_id]
        child_idx = int(parent_node["n_children"])
        parent_node["n_children"] = child_idx + 1
        child_depth = int(parent_node["depth"]) + 1
        child_score, clade_signal = _landscape_child_outcome(
            str(parent_node["branch_id"]), int(parent_node["depth"]), child_idx
        )
        child_id = f"step{step:02d}_{parent_node['branch_id']}_d{child_depth}"
        nodes[child_id] = {
            "candidate_id": child_id,
            "score": child_score,
            "n_children": 0,
            "branch_id": parent_node["branch_id"],
            "depth": child_depth,
            "descendant_outcomes": [clade_signal],
        }
        ancestors = [*lineage_ancestors[chosen_id], chosen_id]
        lineage_ancestors[child_id] = ancestors
        for anc_id in ancestors:
            nodes[anc_id]["descendant_outcomes"].append(clade_signal)

    final_archive = [
        Candidate(
            candidate_id=n["candidate_id"],
            score=n["score"],
            n_children=n["n_children"],
            branch_id=n["branch_id"],
            descendant_outcomes=tuple(n["descendant_outcomes"]),
        )
        for n in nodes.values()
    ]
    emp_div = compute_empirical_diversity(selected_parents, final_archive)
    best_score = max(float(n["score"]) for n in nodes.values())
    mean_score = sum(float(n["score"]) for n in nodes.values()) / len(nodes)
    global_opt_found = best_score >= 0.95
    trap_only = all(nodes[pid]["branch_id"] == "basin_trap" for pid in selected_parents)

    return round_floats(
        {
            "policy": policy,
            "seed": seed,
            "steps": steps,
            "final_archive_size": len(nodes),
            "best_score": best_score,
            "mean_archive_score": mean_score,
            "global_optimum_found": global_opt_found,
            "trapped_in_local_optimum": trap_only,
            "distinct_parents_selected": emp_div["distinct_parents_selected"],
            "distinct_branches_selected": emp_div["distinct_branches_selected"],
            "distinct_branch_coverage": emp_div["distinct_branch_coverage"],
            "empirical_ess": emp_div["effective_sample_size"],
            "empirical_shannon_entropy": emp_div["shannon_entropy"],
            "mean_step_ess": sum(step_ess_values) / len(step_ess_values),
            "mean_step_entropy": sum(step_entropy_values) / len(step_entropy_values),
        }
    )


def evaluate_multimodal_suite(
    *,
    seeds: Sequence[int] = tuple(range(100, 120)),
    steps: int = 24,
) -> dict[str, Any]:
    """Compare DGM variants, HGM, greedy_best, and uniform_archive across seeds."""
    policies = (
        "dgm_sigmoid_inv_child",
        "dgm_mad",
        "dgm_power",
        "hgm_clade_cmp",
        "greedy_best",
        "uniform_archive",
    )
    summary: dict[str, Any] = {}
    for policy in policies:
        runs = [simulate_multimodal_trajectory(policy=policy, seed=s, steps=steps) for s in seeds]
        n = len(runs)
        summary[policy] = round_floats(
            {
                "n_seeds": n,
                "steps_per_seed": steps,
                "mean_best_score": sum(r["best_score"] for r in runs) / n,
                "min_best_score": min(r["best_score"] for r in runs),
                "max_best_score": max(r["best_score"] for r in runs),
                "mean_archive_score": sum(r["mean_archive_score"] for r in runs) / n,
                "global_optimum_discovery_rate": sum(1 for r in runs if r["global_optimum_found"]) / n,
                "trap_collapse_rate": sum(1 for r in runs if r["trapped_in_local_optimum"]) / n,
                "mean_distinct_parents": sum(r["distinct_parents_selected"] for r in runs) / n,
                "mean_branch_coverage": sum(r["distinct_branch_coverage"] for r in runs) / n,
                "mean_empirical_ess": sum(r["empirical_ess"] for r in runs) / n,
                "mean_empirical_entropy": sum(r["empirical_shannon_entropy"] for r in runs) / n,
            }
        )
    return summary


# ---------------------------------------------------------------------------
# AP-DGM-SEL paired replay & stop-rule evaluation
# ---------------------------------------------------------------------------


def _evaluate_stop_rule(
    *,
    arm: str,
    agreement_fraction: float,
    heldout_gain_vs_current: float | None,
    arm_holdout_mean: float | None,
    score_only_holdout_mean: float | None,
    time_split_deltas: Sequence[float],
    bootstrap_positive_fraction: float | None,
) -> str:
    if arm == "current":
        return "baseline"
    if agreement_fraction >= 0.95:
        return "choice_agreement_at_least_95pct"
    if heldout_gain_vs_current is None:
        return "missing_scored_paired_continuation"
    if arm not in ("current", "score_only") and score_only_holdout_mean is None:
        return "missing_score_only_control"
    if heldout_gain_vs_current <= 0.0 or (
        arm not in ("current", "score_only")
        and score_only_holdout_mean is not None
        and arm_holdout_mean is not None
        and arm_holdout_mean <= score_only_holdout_mean
    ):
        return "no_heldout_improvement"
    if len(time_split_deltas) < 2 or min(time_split_deltas) < 0.0:
        return "holdout_reversal"
    if bootstrap_positive_fraction is None or bootstrap_positive_fraction < 0.95:
        return "unstable_bootstrap"
    return "bounded_followup_eligible"


def run_paired_replay_decisions(
    decisions: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    bootstrap_reps: int = 500,
) -> dict[str, Any]:
    """Evaluate AP-DGM-SEL stop rules over explicit paired-continuation decisions."""
    if not decisions:
        raise SelectionError("Paired replay requires at least one decision.")

    arms = ("current", "score_only", "uniform_archive", "dgm_sigmoid_inv_child", "hgm_clade_cmp")
    choices: dict[str, dict[str, str]] = {arm: {} for arm in arms}
    status_counts = {st: 0 for st in VALID_STATUSES}
    holdout_decisions = [d for d in decisions if d.get("split") == "holdout"]

    for d in decisions:
        did = str(d["decision_id"])
        candidates = [
            Candidate(
                candidate_id=str(c["candidate_id"]),
                score=float(c["score"]),
                n_children=int(c.get("n_children", c.get("valid_children", 0))),
                branch_id=str(c.get("branch_id", c["candidate_id"])),
                valid=bool(c.get("valid", True)),
                status=str(c.get("status", "scored")),
                descendant_outcomes=tuple(float(v) for v in c.get("descendant_outcomes", ())),
            )
            for c in d["eligible_candidates"]
        ]
        outcomes = d["paired_continuations"]

        for arm in arms:
            if arm == "current":
                chosen = str(d["current_parent"])
            elif arm == "score_only":
                chosen, _ = select_parent(candidates, policy="greedy_best", seed=seed, step_key=did)
            else:
                chosen, _ = select_parent(candidates, policy=arm, seed=seed, step_key=did)
            choices[arm][did] = chosen
            out = outcomes.get(chosen, {"status": "invalid"})
            st = str(out.get("status", "invalid"))
            if st not in status_counts:
                raise SelectionError(f"Unknown outcome status {st!r} for {did}/{chosen}")
            status_counts[st] += 1

    def _holdout_vals(arm: str) -> list[float] | None:
        if not holdout_decisions:
            return None
        vals: list[float] = []
        for d in holdout_decisions:
            out = d["paired_continuations"].get(choices[arm][str(d["decision_id"])], {})
            if out.get("status") != "scored":
                return None
            vals.append(_require_finite_float(out.get("value"), f"{d['decision_id']}.{arm}.value"))
        return vals

    def _holdout_lineage_vals(arm: str) -> list[float] | None:
        if not holdout_decisions:
            return None
        vals: list[float] = []
        for d in holdout_decisions:
            out = d["paired_continuations"].get(choices[arm][str(d["decision_id"])], {})
            if out.get("status") != "scored":
                return None
            lv = out.get("lineage_value", out.get("value"))
            vals.append(_require_finite_float(lv, f"{d['decision_id']}.{arm}.lineage_value"))
        return vals

    base_vals = _holdout_vals("current")
    score_vals = _holdout_vals("score_only")
    base_mean = (sum(base_vals) / len(base_vals)) if base_vals is not None else None
    score_mean = (sum(score_vals) / len(score_vals)) if score_vals is not None else None

    arm_reports: dict[str, Any] = {}
    for arm in arms:
        agree_n = sum(
            1 for d in decisions if choices[arm][str(d["decision_id"])] == choices["current"][str(d["decision_id"])]
        )
        agree_frac = agree_n / len(decisions)
        vals = _holdout_vals(arm)
        lin_vals = _holdout_lineage_vals(arm)
        arm_mean = (sum(vals) / len(vals)) if vals is not None else None
        gain = (arm_mean - base_mean) if (arm_mean is not None and base_mean is not None) else None

        paired_deltas = (
            [a - b for a, b in zip(vals, base_vals)]
            if (vals is not None and base_vals is not None)
            else []
        )
        by_block: dict[str, list[float]] = {}
        by_cluster: dict[str, list[float]] = {}
        for d, delta in zip(holdout_decisions, paired_deltas):
            by_block.setdefault(str(d.get("holdout_block", "b0")), []).append(delta)
            by_cluster.setdefault(str(d.get("parent_cluster_id", "c0")), []).append(delta)
        time_split_deltas = [sum(v) / len(v) for v in by_block.values()]

        clusters = sorted(by_cluster)
        boot_pos: float | None = None
        if len(clusters) >= 2 and bootstrap_reps > 0:
            rng = random.Random(_derive_seed(seed, arm, "cluster_bootstrap"))
            pos = 0
            for _ in range(bootstrap_reps):
                sampled = [val for _ in clusters for val in by_cluster[rng.choice(clusters)]]
                if (sum(sampled) / len(sampled)) > 0.0:
                    pos += 1
            boot_pos = pos / bootstrap_reps

        stop_rule = _evaluate_stop_rule(
            arm=arm,
            agreement_fraction=agree_frac,
            heldout_gain_vs_current=gain,
            arm_holdout_mean=arm_mean,
            score_only_holdout_mean=score_mean,
            time_split_deltas=time_split_deltas,
            bootstrap_positive_fraction=boot_pos,
        )
        arm_reports[arm] = round_floats(
            {
                "agreement_n": agree_n,
                "agreement_denominator": len(decisions),
                "agreement_fraction": agree_frac,
                "holdout_mean": arm_mean,
                "heldout_gain_vs_current": gain,
                "heldout_lineage_mean": (sum(lin_vals) / len(lin_vals)) if lin_vals is not None else None,
                "time_split_blocks": sorted(by_block),
                "time_split_paired_deltas": time_split_deltas,
                "bootstrap_cluster_count": len(clusters),
                "bootstrap_replicates": bootstrap_reps if len(clusters) >= 2 else 0,
                "bootstrap_positive_fraction": boot_pos,
                "stop_rule": stop_rule,
            }
        )

    return round_floats(
        {
            "total_decisions": len(decisions),
            "holdout_decisions": len(holdout_decisions),
            "denominator_counts": {
                "total_arm_decisions": len(decisions) * len(arms),
                **status_counts,
            },
            "arms": arm_reports,
        }
    )


def build_conformance_paired_decisions() -> list[dict[str, Any]]:
    """Build deterministic conformance paired decisions with dev + 2 holdout blocks."""
    specs = [
        # (id, split, block, cluster, current, score_only_val, dgm_val, hgm_val, current_val, uniform_val)
        ("dec_01", "development", "dev", "cl_0", "p_trap", 0.50, 0.72, 0.70, 0.52, 0.45),
        ("dec_02", "development", "dev", "cl_1", "p_trap", 0.52, 0.74, 0.71, 0.51, 0.44),
        ("dec_03", "holdout", "blk_1", "cl_0", "p_trap", 0.55, 0.78, 0.75, 0.53, 0.48),
        ("dec_04", "holdout", "blk_1", "cl_1", "p_trap", 0.54, 0.79, 0.74, 0.52, 0.46),
        ("dec_05", "holdout", "blk_2", "cl_2", "p_trap", 0.56, 0.81, 0.77, 0.54, 0.47),
        ("dec_06", "holdout", "blk_2", "cl_3", "p_trap", 0.55, 0.80, 0.76, 0.53, 0.45),
    ]
    out: list[dict[str, Any]] = []
    for idx, (did, split, blk, clu, cur, s_val, d_val, h_val, c_val, u_val) in enumerate(specs):
        candidates = [
            {
                "candidate_id": "p_trap",
                "score": 0.90,
                "n_children": 14,
                "branch_id": "b_trap",
                "descendant_outcomes": [0.40, 0.45, 0.35],
            },
            {
                "candidate_id": "p_explore",
                "score": 0.86,
                "n_children": 0,
                "branch_id": "b_explore",
                "descendant_outcomes": [0.85, 0.90, 0.88],
            },
            {
                "candidate_id": "p_mid",
                "score": 0.65,
                "n_children": 3,
                "branch_id": "b_mid",
                "descendant_outcomes": [0.60, 0.55],
            },
            {
                "candidate_id": "p_invalid",
                "score": 0.99,
                "n_children": 0,
                "branch_id": "b_bad",
                "valid": False,
                "status": "invalid",
                "descendant_outcomes": [],
            },
        ]
        # Note: include explicit status handling while keeping scored paired continuations
        # on the three valid candidates so holdout mean is well-defined.
        paired = {
            "p_trap": {"status": "scored", "value": c_val if cur == "p_trap" else s_val, "lineage_value": c_val + 0.02},
            "p_explore": {"status": "scored", "value": d_val, "lineage_value": d_val + 0.05},
            "p_mid": {"status": "scored", "value": u_val, "lineage_value": u_val + 0.01},
            "p_invalid": {"status": "invalid", "value": 0.0, "lineage_value": 0.0},
        }
        # Slight variation on dec_03..06 so hgm and dgm remain distinct from greedy
        if idx % 2 == 1:
            paired["p_explore"]["value"] = h_val
        out.append(
            {
                "decision_id": did,
                "split": split,
                "holdout_block": blk,
                "parent_cluster_id": clu,
                "current_parent": cur,
                "eligible_candidates": candidates,
                "paired_continuations": paired,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Read-only AutoPilot journal replay
# ---------------------------------------------------------------------------


def _resolve_row_parent_id(row: dict[str, Any]) -> int | str | None:
    """Resolve explicit-first parent pointer matching AutoPilot JournalEntry precedence."""
    if row.get("parent_id") is not None and not isinstance(row.get("parent_id"), bool):
        return row["parent_id"]
    lineage = row.get("lineage")
    if isinstance(lineage, dict):
        lpid = lineage.get("parent_trial_id")
        if lpid is not None and not isinstance(lpid, bool):
            return lpid
    if row.get("parent_trial") is not None and not isinstance(row.get("parent_trial"), bool):
        return row["parent_trial"]
    return None


def _compute_row_proxy_score(row: dict[str, Any]) -> float:
    """Deterministic scalar proxy score for observe-only journal pool weighting."""
    q = row.get("quality")
    r = row.get("reliability")
    q_val = float(q) if isinstance(q, (int, float)) and not isinstance(q, bool) and math.isfinite(q) else 0.0
    r_val = float(r) if isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(r) else 0.0
    # Combine quality + reliability softly when present; finite deterministic scalar.
    return q_val + 0.5 * r_val


def replay_journal_files(
    journal_paths: Sequence[Path],
    *,
    dgm_config: DGMConfig = DGMConfig(),
    seed: int = 42,
) -> dict[str, Any]:
    """Read-only replay and lineage audit over AutoPilot JSONL journal artifacts.

    Never modifies input files. Explicitly reports ``not_evaluable`` for causal
    continuation when prospective ``lineage.selection_menu`` / ``paired_continuations``
    fields are absent, while still extracting exact parent-pointer resolution,
    child-count concentration, and observe-only DGM weight distributions.
    """
    if not journal_paths:
        raise SelectionError("No journal paths supplied for --replay-journal.")

    per_file: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    for path in journal_paths:
        if not path.is_file():
            raise SelectionError(f"Journal artifact not found: {path}")
        raw_bytes = path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        lines = [line for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
        parsed: list[dict[str, Any]] = []
        malformed = 0
        for line in lines:
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    parsed.append(obj)
                else:
                    malformed += 1
            except json.JSONDecodeError:
                malformed += 1
        all_rows.extend(parsed)
        display_path = path.name if str(path).startswith("/tmp/") else str(path)
        per_file.append(
            {
                "filename": path.name,
                "path": display_path,
                "sha256": sha,
                "bytes": len(raw_bytes),
                "rows": len(parsed),
                "malformed_lines": malformed,
            }
        )

    if not all_rows:
        raise SelectionError("Journal artifacts contained zero valid JSON object rows.")

    # Check if rows carry full prospective paired replay format
    prospective_menu_rows = 0
    prospective_proposal_menu_rows = 0
    paired_continuation_rows = 0
    decoding_id_rows = 0
    holdout_rows = 0

    trial_map: dict[str, dict[str, Any]] = {}
    non_null_trial_ids: set[str] = set()
    anonymous_rows = 0
    parent_edges: list[tuple[str, str]] = []
    unresolved_parent_pointers: list[dict[str, Any]] = []
    root_rows = 0
    status_breakdown: dict[str, int] = {}
    decision_breakdown: dict[str, int] = {}
    species_breakdown: dict[str, int] = {}

    # First pass: collect trial IDs (note autopilot_journal starts at 0 and journal_1 starts at 1000).
    for idx, row in enumerate(all_rows):
        tid = row.get("trial_id")
        if tid is not None and not isinstance(tid, bool):
            tid_str = str(tid)
            trial_map[tid_str] = row
            non_null_trial_ids.add(tid_str)
        else:
            anonymous_rows += 1
            trial_map[f"anon_{idx}"] = row

        lineage = row.get("lineage")
        if isinstance(lineage, dict):
            if "selection_menu" in lineage or isinstance(row.get("eligible_candidates"), list):
                prospective_menu_rows += 1
            if "planner_proposal_menu" in lineage:
                prospective_proposal_menu_rows += 1
            if lineage.get("decoding_id"):
                decoding_id_rows += 1
            if isinstance(lineage.get("holdout"), dict) and lineage["holdout"].get("declared"):
                holdout_rows += 1
        elif isinstance(row.get("eligible_candidates"), list):
            prospective_menu_rows += 1
        if row.get("decoding_id"):
            decoding_id_rows += 1
        if isinstance(row.get("paired_continuations"), dict):
            paired_continuation_rows += 1

        st = str(row.get("outcome_status") or "missing")
        status_breakdown[st] = status_breakdown.get(st, 0) + 1
        dec = str(row.get("keep_revert_decision") or "missing")
        decision_breakdown[dec] = decision_breakdown.get(dec, 0) + 1
        sp = str(row.get("species") or "missing")
        species_breakdown[sp] = species_breakdown.get(sp, 0) + 1

    child_counts: dict[str, int] = {tid: 0 for tid in trial_map}
    for row in all_rows:
        tid = str(row.get("trial_id")) if row.get("trial_id") is not None else None
        pid = _resolve_row_parent_id(row)
        if pid is None:
            root_rows += 1
            continue
        pid_str = str(pid)
        if pid_str in trial_map:
            parent_edges.append((pid_str, tid or "anon"))
            child_counts[pid_str] = child_counts.get(pid_str, 0) + 1
        else:
            unresolved_parent_pointers.append({"trial_id": tid, "missing_parent_id": pid_str})

    # Historical parent selection concentration over observed parent edges
    parents_with_children = {pid: cnt for pid, cnt in child_counts.items() if cnt > 0}
    total_edges = len(parent_edges)
    if total_edges > 0:
        hist_probs = {pid: cnt / total_edges for pid, cnt in parents_with_children.items()}
        hist_div = compute_distribution_diversity(hist_probs)
        max_children = max(parents_with_children.values())
        sorted_children = sorted(parents_with_children.values(), reverse=True)
        top5_share = sum(sorted_children[:5]) / total_edges
    else:
        hist_div = None
        max_children = 0
        top5_share = 0.0

    # Observe-only structural weighting snapshot over ok/valid rows in the combined archive
    archive_candidates: list[Candidate] = []
    for tid, row in sorted(trial_map.items()):
        outcome_status = str(row.get("outcome_status") or "")
        is_valid = outcome_status == "ok" and str(row.get("species") or "") != "(killed)"
        mapped_status = "scored" if is_valid else ("invalid" if outcome_status == "invalid" else "abstention")
        archive_candidates.append(
            Candidate(
                candidate_id=tid,
                score=_compute_row_proxy_score(row),
                n_children=child_counts.get(tid, 0),
                branch_id=str(row.get("species") or tid),
                valid=is_valid,
                status=mapped_status,
                species=str(row.get("species") or ""),
                timestamp=str(row.get("timestamp") or ""),
            )
        )

    observe_only_snapshot: dict[str, Any] = {}
    valid_count = sum(1 for c in archive_candidates if c.valid and c.status == "scored")
    if valid_count > 0:
        for pol in ("dgm_sigmoid_inv_child", "dgm_mad", "greedy_best", "uniform_archive"):
            chosen_id, probs = select_parent(
                archive_candidates,
                policy=pol,
                seed=seed,
                step_key="journal_archive_snapshot",
                dgm_config=dgm_config,
            )
            div = compute_distribution_diversity(probs, archive_candidates)
            observe_only_snapshot[pol] = {
                "selected_trial_id": chosen_id,
                "selected_n_children": child_counts.get(chosen_id, 0),
                "selected_proxy_score": next(
                    c.score for c in archive_candidates if c.candidate_id == chosen_id
                ),
                "diversity": div,
            }

    missing_fields: list[str] = []
    if prospective_menu_rows == 0:
        missing_fields.append("eligible_candidates_or_lineage_selection_menu")
    if paired_continuation_rows == 0:
        missing_fields.append("paired_continuations")
    if decoding_id_rows == 0:
        missing_fields.append("decoding_id")
    if holdout_rows == 0:
        missing_fields.append("predeclared_holdout")

    is_causally_evaluable = not missing_fields
    paired_replay_result = None
    if is_causally_evaluable:
        paired_decisions = [r for r in all_rows if isinstance(r.get("eligible_candidates"), list) and isinstance(r.get("paired_continuations"), dict)]
        if paired_decisions:
            paired_replay_result = run_paired_replay_decisions(paired_decisions, seed=seed)

    result = {
        "schema_version": CONTRACT_VERSION,
        "mode": "replay_journal_readonly",
        "files": per_file,
        "total_rows": len(all_rows),
        "distinct_non_null_trial_ids": len(non_null_trial_ids),
        "rows_without_trial_id": anonymous_rows,
        "archive_nodes_indexed": len(trial_map),
        "root_rows_without_parent": root_rows,
        "resolved_parent_edges": total_edges,
        "unresolved_parent_pointers_count": len(unresolved_parent_pointers),
        "unresolved_parent_pointers_sample": unresolved_parent_pointers[:10],
        "distinct_parents_chosen": len(parents_with_children),
        "max_children_on_single_parent": max_children,
        "top5_parents_edge_share": top5_share,
        "historical_parent_concentration": hist_div,
        "prospective_capture_counts": {
            "selection_menu_rows": prospective_menu_rows,
            "planner_proposal_menu_rows": prospective_proposal_menu_rows,
            "paired_continuation_rows": paired_continuation_rows,
            "decoding_id_rows": decoding_id_rows,
            "declared_holdout_rows": holdout_rows,
        },
        "outcome_status_breakdown": dict(sorted(status_breakdown.items())),
        "keep_revert_breakdown": dict(sorted(decision_breakdown.items())),
        "species_breakdown": dict(sorted(species_breakdown.items())),
        "causal_replay_disposition": "evaluable" if is_causally_evaluable else "not_evaluable",
        "missing_prospective_fields": missing_fields,
        "honest_scope_note": (
            "Prospective menus and paired continuations present."
            if is_causally_evaluable
            else "Historical AutoPilot journals lack eligible_candidates/lineage.selection_menu, "
            "paired_continuations, decoding_id, and predeclared holdout; causal continuation replay is "
            "not_evaluable. Observe-only archive weighting snapshot is structural only."
        ),
        "observe_only_archive_weighting_snapshot": observe_only_snapshot,
        "paired_replay_result": paired_replay_result,
    }
    return round_floats(result)


# ---------------------------------------------------------------------------
# Self-test harness
# ---------------------------------------------------------------------------


def _run_negative_probes() -> dict[str, Any]:
    probes: dict[str, Any] = {}

    def _expect_fail(name: str, fn: Any) -> None:
        try:
            fn()
        except SelectionError as exc:
            probes[name] = {"refused": True, "reason": str(exc)}
        else:
            raise AssertionError(f"Negative probe {name!r} was not refused")

    _expect_fail("empty_archive", lambda: compute_dgm_weights([]))
    _expect_fail(
        "all_invalid_archive",
        lambda: compute_dgm_weights(
            [Candidate("a", score=0.9, valid=False, status="invalid")]
        ),
    )
    _expect_fail(
        "nan_score",
        lambda: compute_dgm_weights([Candidate("a", score=float("nan"))]),
    )
    _expect_fail(
        "negative_children",
        lambda: compute_dgm_weights([Candidate("a", score=0.8, n_children=-1)]),
    )
    _expect_fail(
        "duplicate_candidate_id",
        lambda: compute_dgm_weights(
            [Candidate("a", score=0.8), Candidate("a", score=0.9)]
        ),
    )
    return probes


def run_self_test(*, include_disk_journals: bool = True) -> dict[str, Any]:
    """Run deterministic offline self-tests across snapshots, landscapes, and journals."""
    snapshot = build_four_basin_snapshot()
    snapshot_policies: dict[str, Any] = {}
    for pol in ("dgm_sigmoid_inv_child", "dgm_mad", "dgm_power", "hgm_clade_cmp", "greedy_best", "uniform_archive"):
        chosen, probs = select_parent(snapshot, policy=pol, seed=42, step_key="snap_0")
        snapshot_policies[pol] = {
            "selected_candidate": chosen,
            "diversity": compute_distribution_diversity(probs, snapshot),
            "top_candidates": [
                {"candidate_id": cid, "prob": p}
                for cid, p in sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
            ],
        }

    multimodal_summary = evaluate_multimodal_suite()
    paired_conformance = run_paired_replay_decisions(build_conformance_paired_decisions())
    negative_probes = _run_negative_probes()

    disk_replay: dict[str, Any] | None = None
    existing_journals = [p for p in DEFAULT_JOURNAL_PATHS if p.is_file()]
    if include_disk_journals and existing_journals:
        disk_replay = replay_journal_files(existing_journals)
    elif include_disk_journals:
        disk_replay = {
            "causal_replay_disposition": "not_present_on_disk",
            "checked_paths": [str(p) for p in DEFAULT_JOURNAL_PATHS],
        }

    dgm_mm = multimodal_summary["dgm_sigmoid_inv_child"]
    greedy_mm = multimodal_summary["greedy_best"]
    unif_mm = multimodal_summary["uniform_archive"]

    checks = {
        "dgm_beats_greedy_discovery": (
            dgm_mm["global_optimum_discovery_rate"] > greedy_mm["global_optimum_discovery_rate"]
        ),
        "dgm_avoids_single_parent_collapse": (
            dgm_mm["trap_collapse_rate"] == 0.0 and greedy_mm["trap_collapse_rate"] == 1.0
        ),
        "dgm_beats_uniform_mean_score": (
            dgm_mm["mean_archive_score"] > unif_mm["mean_archive_score"]
        ),
        "dgm_snapshot_exceeds_greedy_ess": (
            snapshot_policies["dgm_sigmoid_inv_child"]["diversity"]["effective_sample_size"]
            > snapshot_policies["greedy_best"]["diversity"]["effective_sample_size"]
        ),
        "paired_conformance_dgm_eligible": (
            paired_conformance["arms"]["dgm_sigmoid_inv_child"]["stop_rule"]
            == "bounded_followup_eligible"
        ),
        "all_negative_probes_refused": all(v["refused"] for v in negative_probes.values()),
    }
    if not all(checks.values()):
        raise SelectionError(f"Self-test invariant failed: {checks}")

    payload = round_floats(
        {
            "contract_version": CONTRACT_VERSION,
            "era": ERA_ID,
            "task_class": "non-inference",
            "self_test_passed": True,
            "checks": checks,
            "snapshot_comparison": snapshot_policies,
            "multimodal_landscape_comparison": multimodal_summary,
            "paired_replay_conformance": paired_conformance,
            "negative_guard_probes": negative_probes,
            "disk_journal_replay": disk_replay,
            "hygiene_violations": [],
        }
    )
    violations = check_json_hygiene(payload)
    if violations:
        raise SelectionError(f"Self-test output failed JSON hygiene: {violations}")
    return payload


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AP-DGM-SEL offline parent-selection algorithm & read-only journal replay"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic offline AP-DGM-SEL verification suite and emit hygiene-clean JSON.",
    )
    mode.add_argument(
        "--replay-journal",
        action="store_true",
        help="Run read-only replay & lineage audit over AutoPilot journal JSONL files.",
    )
    parser.add_argument(
        "--journal",
        action="append",
        type=Path,
        default=None,
        help="Journal JSONL path (repeatable; defaults to orchestrator journals on disk).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--lam", type=float, default=8.0, help="DGM sigmoid slope lambda.")
    parser.add_argument("--alpha", type=float, default=1.0, help="DGM child-count penalty alpha.")
    parser.add_argument("--kappa", type=float, default=1.0, help="DGM child-count exponent kappa.")
    parser.add_argument(
        "--center-mode",
        choices=("median", "mean", "fixed"),
        default="median",
        help="Score centering mode for DGM sigmoid.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path to write hygiene-checked JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.self_test:
            payload = run_self_test(include_disk_journals=True)
        else:
            paths = tuple(args.journal) if args.journal else DEFAULT_JOURNAL_PATHS
            cfg = DGMConfig(
                lam=args.lam,
                alpha=args.alpha,
                kappa=args.kappa,
                center_mode=args.center_mode,
                seed=args.seed,
            )
            payload = replay_journal_files(paths, dgm_config=cfg, seed=args.seed)
            violations = check_json_hygiene(payload)
            if violations:
                raise SelectionError(f"Replay output failed JSON hygiene: {violations}")
    except (SelectionError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 2

    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
