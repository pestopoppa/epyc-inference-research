"""Rank receipt-backed kernel candidates and plan a disjoint Bulk-First wave."""

from __future__ import annotations

import argparse
import json
import math
import posixpath
from collections import defaultdict
from fnmatch import fnmatchcase
from pathlib import Path

from . import self_hash

RUNG_ORDER = ("B0", "B1", "B2", "B3", "B4", "M5")
RUNG_PRIORS = dict(zip(RUNG_ORDER, (0.95, 0.80, 0.55, 0.65, 0.40, 0.10)))
LANE_PATTERNS = {
    # Lifecycle ownership takes precedence over attention's KV prefix.
    "D": ("ggml-cuda.cu", "*host*", "*graph*", "*collective*", "*kv-cache*",
          "*kv_cache*", "*server*", "*all-reduce*", "*all_reduce*", "*rccl*"),
    "A": ("*attention*", "*fattn*", "fa.*", "fa-*", "fa_*", "*flash-attn*", "*flash_attn*",
          "qsa*", "mla*", "*-mla-*", "kv*", "*-kv-*", "ops.cpp"),
    "B": ("*moe*", "*gemv*", "*gemm*", "mmq*", "mmvq*", "*quant*", "exl3*", "*iqk*"),
    "C": ("*recurrent*", "*gdn*", "*gated-delta*", "*gated_delta*", "hc.*", "hc-*",
          "hc_*", "*-hc-*", "*norm*", "*rope*"),
}
SCHEMA = "epyc.runbook.bulk_wave_manifest.v1"


def compute_bps(expected_e2e_gain_pct, rung, regime_weight=1.0, est_eng_hours=1.0,
                est_hw_hours=0.5, affected_share_pct=None) -> dict:
    if rung not in RUNG_PRIORS:
        raise ValueError(f"unknown bulk rung: {rung}")
    if any(not math.isfinite(hours) or hours <= 0 for hours in (est_eng_hours, est_hw_hours)):
        raise ValueError("engineering and hardware hours must be positive and finite")
    effective = expected_e2e_gain_pct
    if affected_share_pct is not None:
        effective = min(effective, affected_share_pct)
    bps = effective * regime_weight * RUNG_PRIORS[rung] / (est_eng_hours + 2.0 * est_hw_hours)
    return {"bps": bps, "effective_gain_pct": effective,
            "clamped_by_share": effective < expected_e2e_gain_pct}


def evaluate_macro_exit_gate(metrics: dict, candidates: list[dict],
                             recent_wave_gains_pct: list[float] | None = None) -> dict:
    recent = recent_wave_gains_pct or []
    headroom = max((candidate["expected_e2e_gain_pct"] for candidate in candidates
                    if candidate["rung"] in RUNG_ORDER[:-1] and not candidate.get("attempted")),
                   default=0.0)
    checks = {
        "fallback_clean": metrics.get("fallback_share_pct", 100.0) <= 1.0,
        "roofline_attained": (
            metrics.get("peer_gap_pct", math.inf) <= 10.0
            or metrics.get("b_sust_pct", 0.0) >= 75.0
            or metrics.get("mfma_compute_pct", 0.0) >= 65.0
        ) and metrics.get("np4_scaling_pct", 0.0) >= 65.0,
        "low_overhead": (metrics.get("host_bubble_pct", math.inf)
                         + metrics.get("copy_recomp_pct", math.inf) <= 8.0
                         and metrics.get("graph_reuse_pct", 0.0) >= 95.0),
        "diminishing_returns": headroom < 5.0 or (
            len(recent) >= 2 and all(gain < 5.0 for gain in recent[-2:])),
    }
    unmet = [name for name, passed in checks.items() if not passed]
    return {"macro_exit_satisfied": not unmet, "m5_unlocked": not unmet,
            "checks": checks, "unmet_reasons": unmet}


def check_m5_circuit_breaker(history: list[dict], max_hw_hours: float = 2.0,
                             max_candidates: int = 20, consecutive_drops_halt: int = 8,
                             marginal_pct: float = 3.0) -> dict:
    hours = []
    count = 0
    streaks = defaultdict(int)
    for row in history:
        if row.get("rung", "M5") != "M5":
            continue
        hours.append(row.get("hw_hours", 0.0))
        count += row.get("candidates_evaluated", 1)
        family = row.get("family")
        if family is None:
            continue
        gain = row.get("measured_pct", row.get("gain_pct", row.get("net_gain_pct", marginal_pct)))
        decision = row.get("decision", row.get("outcome", row.get("status", "KEEP")))
        dropped = (gain is not None and gain < marginal_pct) or decision != "KEEP"
        streaks[family] = streaks[family] + 1 if dropped else 0
    hw_hours = math.fsum(hours)
    return {"hw_hours": hw_hours, "candidates_evaluated": count,
            "family_drop_streaks": dict(streaks),
            "halted_families": sorted(family for family, streak in streaks.items()
                                      if streak >= consecutive_drops_halt),
            "global_halted": hw_hours >= max_hw_hours or count >= max_candidates}


def _normalize_path(path: str) -> str:
    return posixpath.normpath(path.replace("\\", "/"))


def _lane_for_path(path: str) -> str:
    components = path.lower().split("/")
    if "iqk" in components[:-1]:
        return "B"
    for component in reversed(components):
        for lane, patterns in LANE_PATTERNS.items():
            if any(fnmatchcase(component, pattern) for pattern in patterns):
                return lane
    return "X"


def _candidate_lane(candidate: dict, paths: list[str]) -> str:
    if "lane" in candidate:
        lane = candidate["lane"]
        if lane not in (*LANE_PATTERNS, "X"):
            raise ValueError(f"unknown file-surface lane: {lane}")
        return lane
    lanes = {_lane_for_path(path) for path in paths} - {"X"}
    return lanes.pop() if len(lanes) == 1 else "X"


def _glob_tokens(pattern: str) -> list[str]:
    """Split fnmatch syntax into individual consuming tokens and stars."""
    tokens = []
    pos = 0
    while pos < len(pattern):
        end = pos + 1
        if pattern[pos] == "[":
            start = end + (pattern[end:end + 1] == "!")
            start += pattern[start:start + 1] == "]"
            close = pattern.find("]", start)
            if close != -1:
                end = close + 1
        tokens.append(pattern[pos:end])
        pos = end
    return tokens


def _paths_overlap(left: str, right: str) -> bool:
    if left == right:
        return True
    if not any(char in left for char in "*?["):
        return fnmatchcase(left, right) or right.startswith(left + "/")
    if not any(char in right for char in "*?["):
        return fnmatchcase(right, left) or left.startswith(right + "/")

    # Walk the product of both glob matchers. Character classes only change
    # membership at literal/range boundaries, so one character per interval suffices.
    a, b = _glob_tokens(left), _glob_tokens(right)
    boundaries = {1}
    for char in left + right:
        boundaries.add(ord(char))
        if ord(char) < 0x10ffff:
            boundaries.add(ord(char) + 1)
    alphabet = [chr(code) for code in sorted(boundaries) if code]
    pending, visited = [(0, 0)], set()
    while pending:
        i, j = pending.pop()
        if (i, j) in visited:
            continue
        visited.add((i, j))
        if i == len(a) and j == len(b):
            return True
        x = a[i] if i < len(a) else None
        y = b[j] if j < len(b) else None
        if x == "*":
            pending.append((i + 1, j))
        if y == "*":
            pending.append((i, j + 1))
        if x is not None and y is not None and (x, y) != ("*", "*"):
            if any(fnmatchcase(char, x) and fnmatchcase(char, y) for char in alphabet):
                pending.append((i + (x != "*"), j + (y != "*")))
    return False


def partition_disjoint_lanes(candidates: list[dict]) -> dict:
    """Greedily select the highest scores whose file claims can coexist."""
    ranked = sorted(candidates, key=lambda row: (-row.get("bps", row.get("bps_score", 0)), row["id"]))
    selected, deferred = [], []
    lanes = defaultdict(list)
    claimed = {}
    for original in ranked:
        paths = [_normalize_path(path) for path in original.get("files", [])]
        candidate = {**original, "lane": _candidate_lane(original, paths)}
        conflict = next((owner for owner, surfaces in claimed.items()
                         if any(_paths_overlap(path, surface)
                                for path in paths for surface in surfaces)), None)
        if conflict is not None:
            deferred.append({**candidate, "conflicts_with": conflict})
            continue
        claimed[candidate["id"]] = paths
        selected.append(candidate)
        lanes[candidate["lane"]].append(candidate["id"])
    return {"selected_wave": selected, "parallel_lanes": dict(lanes),
            "deferred_conflicts": deferred}


def _fallback_candidates(profile, candidates):
    queue = list(candidates)
    ids = {candidate["id"] for candidate in queue}
    repairs = set()
    for kernel in sorted(profile.get("fallback_kernels", []), key=lambda row: row["name"]):
        share = kernel["share_pct"]
        if share <= 1.0:
            continue
        name = kernel["name"]
        candidate_id = f"fallback:{name}"
        existing = [candidate["id"] for candidate in queue if candidate["rung"] == "B0"
                    and (candidate.get("fallback_kernel", candidate.get("kernel")) == name
                         or candidate["id"] in (name, candidate_id))]
        if existing:
            repairs.update(existing)
            continue
        if candidate_id in ids:
            raise ValueError(f"fallback candidate ID already in use: {candidate_id}")
        queue.append({"id": candidate_id, "fallback_kernel": name, "rung": "B0",
                      "expected_e2e_gain_pct": share, "affected_share_pct": share,
                      "files": kernel.get("files", []), "auto_injected": True})
        repairs.add(candidate_id)
        ids.add(candidate_id)
    return queue, repairs


def _score_candidate(candidate):
    score = compute_bps(candidate["expected_e2e_gain_pct"], candidate["rung"],
                        candidate.get("regime_weight", 1.0), candidate.get("est_eng_hours", 1.0),
                        candidate.get("est_hw_hours", 0.5),
                        candidate.get("affected_share_pct"))
    return {**candidate, **score, "bps_score": score["bps"]}


def plan_bulk_wave(profile: dict, candidates: list[dict], recent_wave_gains_pct=None,
                   m5_history=None, opt_in_m5: bool = False) -> dict:
    queue, repairs = _fallback_candidates(profile, candidates)
    if len({candidate["id"] for candidate in queue}) != len(queue):
        raise ValueError("duplicate bulk candidate IDs")
    open_queue = [_score_candidate(candidate) for candidate in queue if not candidate.get("attempted")]
    metrics = {**profile, **profile.get("metrics", {})}
    fallback_share = max((kernel["share_pct"] for kernel in profile.get("fallback_kernels", [])),
                         default=0.0)
    if fallback_share > 1.0:
        metrics["fallback_share_pct"] = max(metrics.get("fallback_share_pct", 0.0), fallback_share)
    exit_gate = evaluate_macro_exit_gate(metrics, open_queue, recent_wave_gains_pct)
    breaker = check_m5_circuit_breaker(m5_history or [])
    hard_rung = next(
        (rung for rung, threshold in zip(RUNG_ORDER, (5, 5, 10, 10))
         if any(candidate["rung"] == rung and (
             candidate["expected_e2e_gain_pct"] >= threshold or candidate["id"] in repairs)
                for candidate in open_queue)),
        None,
    )
    blocked = []
    if hard_rung:
        eligible = [candidate for candidate in open_queue if candidate["rung"] == hard_rung]
        blocked = sorted(candidate["id"] for candidate in open_queue
                         if RUNG_ORDER.index(candidate["rung"]) > RUNG_ORDER.index(hard_rung))
    elif exit_gate["macro_exit_satisfied"]:
        eligible = [candidate for candidate in open_queue
                    if candidate["rung"] == "M5" and opt_in_m5 and not breaker["global_halted"]
                    and candidate.get("family") not in breaker["halted_families"]]
    else:
        eligible = ([candidate for candidate in open_queue if candidate["rung"] in ("B2", "B3", "B4")]
                    or [candidate for candidate in open_queue if candidate["rung"] in ("B0", "B1")])
    wave = partition_disjoint_lanes(eligible)
    active = wave["selected_wave"][0]["rung"] if wave["selected_wave"] else None
    regime = "M5" if active == "M5" else "BULK"
    if active is None and exit_gate["macro_exit_satisfied"]:
        regime = "FOLD"
    return self_hash({"schema": SCHEMA, "wave_regime": regime, "active_rung": active, **wave,
                      "blocked_by_rung_preemption": blocked, "macro_exit_gate": exit_gate,
                      "m5_breaker": breaker})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--recent-waves", help="comma-separated recent wave gains in percent")
    parser.add_argument("--m5-history", type=Path)
    parser.add_argument("--opt-in-m5", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        recent = [float(value) for value in args.recent_waves.split(",")] if args.recent_waves else None
        history = json.loads(args.m5_history.read_text()) if args.m5_history else None
        manifest = plan_bulk_wave(json.loads(args.profile.read_text()),
                                  json.loads(args.candidates.read_text()), recent, history,
                                  args.opt_in_m5)
        result = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        if args.out:
            args.out.write_text(result)
        else:
            print(result, end="")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
