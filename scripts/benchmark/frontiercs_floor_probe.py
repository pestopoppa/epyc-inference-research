#!/usr/bin/env python3
"""EV-9 FrontierCS 10-Problem Floor Probe Harness.

Implements the EPYC-owned floor-probe protocol for evaluating whether an
open-weight production arm achieves a discriminative non-zero score on hard
algorithmic tasks before spending engineering budget on the full FrontierCS
(arXiv:2512.15699) execution sandbox.

Protocol guarantees:
  - Explicit EPYC-owned protocol ID (``epyc.ev9.frontiercs_floor_probe.v1``),
    never inheriting FrontierCS's unseeded/unversioned upstream protocol.
  - Explicit deterministic sampling pins (default ``seed=42``, ``temperature=0.0``)
    and multi-repeat variance tracking (``repeats >= 1``).
  - Strictly non-ranking floor decision rule:
      * ``FLOOR_PASS_DISCRIMINATIVE``: mean_score >= 0.10 AND nonzero_problems >= 2
      * ``FLOOR_FAIL_NEAR_ZERO``: mean_score <= 0.05 (with clean non-degraded eval)
      * ``INCONCLUSIVE``: intermediate band (0.05, 0.10), single-problem fluke,
        or infra-degraded/incomplete runs.
  - Bounded subprocess sandbox (``subprocess.run(..., shell=False, timeout=...)``)
    with isolated Python flags (``-I``), clean env, and ``resource`` limits.
    Candidate code is never executed via ``eval`` or ``exec`` in the coordinator.
  - Supports ``--dry-run``, ``--replay-jsonl``, ``--live-endpoint`` (OpenAI
    ``/v1/chat/completions`` with incremental fsynced checkpointing & resume),
    and ``--dataset-dir`` (staged FrontierCS directory) or the built-in
    10-problem algorithmic floor-probe fixture suite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

PROTOCOL_ID: str = "epyc.ev9.frontiercs_floor_probe.v1"
UPSTREAM_SOURCE: str = "FrontierCS (arXiv:2512.15699)"
UPSTREAM_VERSION_NOTE: str = (
    "paper_v1=156_problems (107 algorithmic + 49 research); "
    "frontiercs_1.0=240_tasks / 172_algorithmic; "
    "upstream ships no seeds, variance, or significance testing"
)
RANKING_PERMITTED: bool = False

DEFAULT_SEED: int = 42
DEFAULT_TEMPERATURE: float = 0.0
DEFAULT_REPEATS: int = 1
DEFAULT_MAX_PROBLEMS: int = 10
DEFAULT_EVAL_TIMEOUT_SEC: float = 5.0
DEFAULT_REQUEST_TIMEOUT_SEC: float = 120.0
DEFAULT_MAX_TOKENS: int = 4096
DEFAULT_MEMORY_LIMIT_MB: int = 512

FLOOR_PASS_THRESHOLD: float = 0.10
FLOOR_FAIL_THRESHOLD: float = 0.05
MIN_NONZERO_PROBLEMS_FOR_PASS: int = 2

DECISION_PASS_DISCRIMINATIVE: str = "FLOOR_PASS_DISCRIMINATIVE"
DECISION_FAIL_NEAR_ZERO: str = "FLOOR_FAIL_NEAR_ZERO"
DECISION_INCONCLUSIVE: str = "INCONCLUSIVE"

_EPS: float = 1e-12


class DatasetLoadError(ValueError):
    """Raised fail-closed when a requested FrontierCS dataset directory is invalid."""


class CheckpointCompatibilityError(ValueError):
    """Raised when an existing checkpoint file mismatches protocol or model identity."""


@dataclass(frozen=True)
class FloorProbeProblem:
    """Single FrontierCS floor-probe algorithmic problem specification."""

    problem_id: str
    title: str
    category: str
    prompt: str
    entrypoint: str = "solve"
    test_cases: tuple[dict[str, Any], ...] = ()
    evaluator_path: str | None = None
    reference_solution: str | None = None


@dataclass(frozen=True)
class SandboxEvalResult:
    """Outcome of running a candidate solution in the isolated child subprocess."""

    problem_id: str
    passed_cases: int
    total_cases: int
    score: float
    status: str
    eval_wall_ms: float
    error: str | None = None
    case_details: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class ProblemRepeatRecord:
    """One evaluated (problem_id, repeat_index) observation."""

    protocol_id: str
    problem_id: str
    repeat_index: int
    seed: int
    temperature: float
    model: str
    source_mode: str
    score: float
    passed_cases: int
    total_cases: int
    status: str
    infra_error: bool
    inference_wall_ms: float
    eval_wall_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    extracted_code_sha256: str | None
    error: str | None = None
    resumed_from_checkpoint: bool = False


@dataclass(frozen=True)
class WilsonInterval:
    """Exact Wilson score confidence interval for bounded [0, 1] proportions."""

    k: float
    n: int
    estimate: float
    lower: float
    upper: float
    confidence: float = 0.95


def _round6(value: float) -> float:
    return round(float(value), 6)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_python_code(text: str) -> str:
    """Extract Python solution source from fenced markdown or raw completion text."""
    if not text:
        return ""
    fence_re = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
    matches = fence_re.findall(text)
    if matches:
        py_blocks = [
            body.strip()
            for lang, body in matches
            if lang.strip().lower() in {"python", "py", "python3", ""}
            and body.strip()
        ]
        if py_blocks:
            for block in reversed(py_blocks):
                if "def solve" in block:
                    return block
            return py_blocks[-1]
    return text.strip()


def wilson_ci_95(successes: float, n: int) -> WilsonInterval:
    """Compute exact Wilson 95% score interval via stdlib NormalDist."""
    if n <= 0:
        return WilsonInterval(k=0.0, n=0, estimate=0.0, lower=0.0, upper=0.0)
    clamped_k = min(max(float(successes), 0.0), float(n))
    p_hat = clamped_k / float(n)
    z = statistics.NormalDist().inv_cdf(0.975)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p_hat + z2 / (2.0 * float(n))) / denom
    radicand = (p_hat * (1.0 - p_hat) + z2 / (4.0 * float(n))) / float(n)
    half = (z * math.sqrt(max(0.0, radicand))) / denom
    lower = max(0.0, center - half)
    upper = min(1.0, center + half)
    return WilsonInterval(
        k=_round6(clamped_k),
        n=n,
        estimate=_round6(p_hat),
        lower=_round6(lower),
        upper=_round6(upper),
        confidence=0.95,
    )


def compute_score_histogram(per_problem_scores: Sequence[float]) -> dict[str, Any]:
    """Compute both bucketed and exact-value per-problem score histograms."""
    bins: dict[str, int] = {
        "0.0": 0,
        "(0.0, 0.25]": 0,
        "(0.25, 0.50]": 0,
        "(0.50, 0.75]": 0,
        "(0.75, 1.0)": 0,
        "1.0": 0,
    }
    exact_counts: dict[str, int] = {}
    for raw_score in per_problem_scores:
        score = min(max(float(raw_score), 0.0), 1.0)
        key = f"{_round6(score):.6f}"
        exact_counts[key] = exact_counts.get(key, 0) + 1
        if score <= _EPS:
            bins["0.0"] += 1
        elif score >= 1.0 - _EPS:
            bins["1.0"] += 1
        elif score <= 0.25 + _EPS:
            bins["(0.0, 0.25]"] += 1
        elif score <= 0.50 + _EPS:
            bins["(0.25, 0.50]"] += 1
        elif score <= 0.75 + _EPS:
            bins["(0.50, 0.75]"] += 1
        else:
            bins["(0.75, 1.0)"] += 1
    return {
        "total_problems": len(per_problem_scores),
        "bins": bins,
        "exact_value_counts": dict(sorted(exact_counts.items())),
    }


def classify_floor_decision(
    mean_score: float,
    nonzero_problems: int,
    *,
    evaluated_problems: int,
    expected_problems: int,
    infra_errors: int,
) -> tuple[str, str]:
    """Classify arm floor-probe outcome without ranking claims.

    Thresholds:
      - ``FLOOR_PASS_DISCRIMINATIVE``: ``mean_score >= 0.10`` AND ``nonzero_problems >= 2``
      - ``FLOOR_FAIL_NEAR_ZERO``: ``mean_score <= 0.05`` (clean non-degraded eval)
      - ``INCONCLUSIVE``: incomplete/infra-degraded, intermediate band ``(0.05, 0.10)``,
        or ``mean_score >= 0.10`` concentrated in fewer than 2 problems.
    """
    if expected_problems <= 0 or evaluated_problems <= 0:
        return DECISION_INCONCLUSIVE, "no_evaluated_problems"
    if not math.isfinite(mean_score):
        return DECISION_INCONCLUSIVE, "non_finite_mean_score"
    if infra_errors > 0 and (
        evaluated_problems < expected_problems
        or mean_score < FLOOR_PASS_THRESHOLD - _EPS
        or nonzero_problems < MIN_NONZERO_PROBLEMS_FOR_PASS
    ):
        return DECISION_INCONCLUSIVE, "infra_errors_degraded_run"
    if (
        mean_score >= FLOOR_PASS_THRESHOLD - _EPS
        and nonzero_problems >= MIN_NONZERO_PROBLEMS_FOR_PASS
    ):
        return (
            DECISION_PASS_DISCRIMINATIVE,
            "mean_score_and_nonzero_count_exceed_floor",
        )
    if mean_score <= FLOOR_FAIL_THRESHOLD + _EPS:
        if evaluated_problems < expected_problems:
            return DECISION_INCONCLUSIVE, "incomplete_evaluation_cannot_call_floor_fail"
        return DECISION_FAIL_NEAR_ZERO, "mean_score_at_or_below_near_zero_floor"
    return DECISION_INCONCLUSIVE, "intermediate_band_or_single_problem_only"


def build_builtin_floor_probe_problems() -> list[FloorProbeProblem]:
    """Return the deterministic 10-problem algorithmic floor-probe fixture suite."""
    return [
        FloorProbeProblem(
            problem_id="fcs_fp_01_bounded_knapsack",
            title="Bounded Knapsack Maximum Value",
            category="dynamic_programming",
            prompt=(
                "Write `def solve(weights: list[int], counts: list[int], values: list[int], capacity: int) -> int` "
                "returning the maximum total value achievable without exceeding `capacity`, where item `i` can be "
                "chosen at most `counts[i]` times. Must handle capacities up to 5000 and binary-split counts."
            ),
            test_cases=(
                {"args": [[2, 3, 4], [2, 1, 3], [5, 7, 9], 7], "expected": 17, "label": "basic"},
                {"args": [[5, 6], [3, 3], [10, 12], 4], "expected": 0, "label": "too_heavy"},
                {"args": [[1, 3, 5], [10, 4, 2], [2, 7, 13], 13], "expected": 33, "label": "multi_mix"},
                {
                    "args": [[1, 2, 3, 5, 7], [50, 40, 30, 20, 10], [3, 7, 11, 20, 29], 120],
                    "expected": 490,
                    "label": "medium_scale",
                },
            ),
            reference_solution=(
                "def solve(weights, counts, values, capacity):\n"
                "    dp = [0] * (capacity + 1)\n"
                "    for w, c, v in zip(weights, counts, values):\n"
                "        if w <= 0 or c <= 0 or v <= 0:\n"
                "            continue\n"
                "        k = 1\n"
                "        rem = c\n"
                "        while rem > 0:\n"
                "            take = min(k, rem)\n"
                "            cw = w * take\n"
                "            cv = v * take\n"
                "            if cw <= capacity:\n"
                "                for cap in range(capacity, cw - 1, -1):\n"
                "                    cand = dp[cap - cw] + cv\n"
                "                    if cand > dp[cap]:\n"
                "                        dp[cap] = cand\n"
                "            rem -= take\n"
                "            k <<= 1\n"
                "    return dp[capacity]\n"
            ),
        ),
        FloorProbeProblem(
            problem_id="fcs_fp_02_hop_bounded_shortest_path",
            title="Hop-Bounded Directed Shortest Path (Negative Edges)",
            category="graphs",
            prompt=(
                "Write `def solve(n: int, edges: list[list[int]], src: int, dst: int, max_edges: int) -> int | None` "
                "on vertices `0..n-1` with directed edges `[u, v, w]` (possibly negative weights). Return the minimum "
                "path weight from `src` to `dst` using at most `max_edges` edges, or `None` if unreachable."
            ),
            test_cases=(
                {
                    "args": [4, [[0, 1, 5], [1, 2, -2], [2, 3, 1], [0, 3, 10]], 0, 3, 3],
                    "expected": 4,
                    "label": "negative_edge_3_hops",
                },
                {
                    "args": [4, [[0, 1, 5], [1, 2, -2], [2, 3, 1], [0, 3, 10]], 0, 3, 1],
                    "expected": 10,
                    "label": "hop_cap_1",
                },
                {"args": [3, [[0, 1, 2]], 0, 2, 5], "expected": None, "label": "unreachable"},
                {"args": [3, [[0, 1, -1], [1, 0, -1]], 0, 0, 4], "expected": -4, "label": "negative_cycle_bounded"},
            ),
            reference_solution=(
                "def solve(n, edges, src, dst, max_edges):\n"
                "    INF = 10**18\n"
                "    dist = [INF] * n\n"
                "    dist[src] = 0\n"
                "    best = 0 if src == dst else INF\n"
                "    for _ in range(max_edges):\n"
                "        nxt = dist[:]\n"
                "        for u, v, w in edges:\n"
                "            if dist[u] < INF and dist[u] + w < nxt[v]:\n"
                "                nxt[v] = dist[u] + w\n"
                "        dist = nxt\n"
                "        if dist[dst] < best:\n"
                "            best = dist[dst]\n"
                "    return None if best >= INF else best\n"
            ),
        ),
        FloorProbeProblem(
            problem_id="fcs_fp_03_weighted_k_intervals",
            title="Maximum Weight of At Most K Non-Overlapping Intervals",
            category="scheduling_dp",
            prompt=(
                "Write `def solve(intervals: list[list[int]], k: int) -> int` where each interval is `[start, end, weight]`. "
                "Two intervals `[s1, e1]` and `[s2, e2]` are non-overlapping iff `e1 <= s2` or `e2 <= s1`. "
                "Return the maximum total weight selecting at most `k` mutually non-overlapping intervals."
            ),
            test_cases=(
                {"args": [[[1, 3, 5], [2, 5, 6], [4, 6, 5], [6, 8, 4]], 2], "expected": 10, "label": "k2"},
                {"args": [[[1, 3, 5], [2, 5, 6], [4, 6, 5], [6, 8, 4]], 3], "expected": 14, "label": "k3"},
                {"args": [[[1, 10, 100], [2, 3, 60], [3, 4, 60]], 2], "expected": 120, "label": "split_beats_one"},
                {"args": [[[0, 2, 10]], 0], "expected": 0, "label": "k_zero"},
            ),
            reference_solution=(
                "from bisect import bisect_right\n"
                "def solve(intervals, k):\n"
                "    if k <= 0 or not intervals:\n"
                "        return 0\n"
                "    items = sorted(intervals, key=lambda x: (x[1], x[0]))\n"
                "    n = len(items)\n"
                "    ends = [x[1] for x in items]\n"
                "    prev_idx = [bisect_right(ends, items[i][0]) - 1 for i in range(n)]\n"
                "    dp_prev = [0] * (n + 1)\n"
                "    for _ in range(min(k, n)):\n"
                "        dp_curr = [0] * (n + 1)\n"
                "        for i in range(1, n + 1):\n"
                "            take = items[i - 1][2] + dp_prev[prev_idx[i - 1] + 1]\n"
                "            skip = dp_curr[i - 1]\n"
                "            dp_curr[i] = take if take > skip else skip\n"
                "        dp_prev = dp_curr\n"
                "    return dp_prev[n]\n"
            ),
        ),
        FloorProbeProblem(
            problem_id="fcs_fp_04_weighted_edit_distance",
            title="Weighted Edit Distance",
            category="strings_dp",
            prompt=(
                "Write `def solve(s1: str, s2: str, ins_cost: int, del_cost: int, sub_cost: int) -> int` "
                "returning the minimum cost to transform `s1` into `s2` using single-character insert, delete, and "
                "substitute operations with the given non-negative costs."
            ),
            test_cases=(
                {"args": ["kitten", "sitting", 1, 1, 1], "expected": 3, "label": "unit_costs"},
                {"args": ["abc", "ac", 10, 2, 10], "expected": 2, "label": "cheap_delete"},
                {"args": ["abc", "axc", 2, 2, 100], "expected": 4, "label": "del_plus_ins_beats_sub"},
                {"args": ["", "abcd", 3, 5, 4], "expected": 12, "label": "empty_src"},
            ),
            reference_solution=(
                "def solve(s1, s2, ins_cost, del_cost, sub_cost):\n"
                "    n, m = len(s1), len(s2)\n"
                "    dp = [j * ins_cost for j in range(m + 1)]\n"
                "    for i in range(1, n + 1):\n"
                "        nxt = [i * del_cost] + [0] * m\n"
                "        c1 = s1[i - 1]\n"
                "        for j in range(1, m + 1):\n"
                "            cost_del = dp[j] + del_cost\n"
                "            cost_ins = nxt[j - 1] + ins_cost\n"
                "            cost_sub = dp[j - 1] + (0 if c1 == s2[j - 1] else sub_cost)\n"
                "            nxt[j] = min(cost_del, cost_ins, cost_sub)\n"
                "        dp = nxt\n"
                "    return dp[m]\n"
            ),
        ),
        FloorProbeProblem(
            problem_id="fcs_fp_05_matrix_exp_recurrence",
            title="Large-N Linear Recurrence via Matrix Exponentiation",
            category="number_theory_linalg",
            prompt=(
                "Write `def solve(coeffs: list[int], init: list[int], n: int, mod: int) -> int` where `d = len(coeffs) == len(init)` "
                "and `a[k] = sum(coeffs[j] * a[k - 1 - j] for j in range(d)) % mod` for `k >= d`, with `a[0..d-1] = init`. "
                "Return `a[n] % mod`. Must handle `n` up to `10**12` in O(d^3 log n) time."
            ),
            test_cases=(
                {"args": [[1, 1], [0, 1], 10, 1000000007], "expected": 55, "label": "fib_10"},
                {"args": [[1, 1], [0, 1], 10**12, 1000000007], "expected": 730695249, "label": "fib_1e12"},
                {"args": [[2, 3, 1], [1, 2, 5], 2, 97], "expected": 5, "label": "base_idx"},
                {"args": [[2, 3, 1], [1, 2, 5], 100000000, 998244353], "expected": 794073955, "label": "order3_large"},
            ),
            reference_solution=(
                "def solve(coeffs, init, n, mod):\n"
                "    d = len(coeffs)\n"
                "    if n < d:\n"
                "        return init[n] % mod\n"
                "    def mul(A, B):\n"
                "        res = [[0] * d for _ in range(d)]\n"
                "        for i in range(d):\n"
                "            ai = A[i]\n"
                "            ri = res[i]\n"
                "            for k in range(d):\n"
                "                aik = ai[k] % mod\n"
                "                if aik:\n"
                "                    bk = B[k]\n"
                "                    for j in range(d):\n"
                "                        ri[j] = (ri[j] + aik * bk[j]) % mod\n"
                "        return res\n"
                "    T = [[0] * d for _ in range(d)]\n"
                "    for j in range(d):\n"
                "        T[0][j] = coeffs[j] % mod\n"
                "    for i in range(1, d):\n"
                "        T[i][i - 1] = 1\n"
                "    R = [[1 if i == j else 0 for j in range(d)] for i in range(d)]\n"
                "    p = n - d + 1\n"
                "    base = T\n"
                "    while p > 0:\n"
                "        if p & 1:\n"
                "            R = mul(R, base)\n"
                "        base = mul(base, base)\n"
                "        p >>= 1\n"
                "    vec = [init[d - 1 - j] % mod for j in range(d)]\n"
                "    return sum(R[0][j] * vec[j] for j in range(d)) % mod\n"
            ),
        ),
        FloorProbeProblem(
            problem_id="fcs_fp_06_sliding_window_median_sum",
            title="Sum of Sliding Window Lower Medians",
            category="data_structures",
            prompt=(
                "Write `def solve(nums: list[int], k: int) -> int` returning the sum of the lower median "
                "(`sorted_window[(k - 1) // 2]`) across all `len(nums) - k + 1` contiguous windows of size `k`. "
                "Must run in O(n log k) time for `n = 15000, k = 3001`."
            ),
            test_cases=(
                {"args": [[1, 3, -1, -3, 5, 3, 6, 7], 3], "expected": 13, "label": "basic_k3"},
                {"args": [[5, 2, 9, 1], 2], "expected": 5, "label": "even_k2"},
                {"args": [[4, 4, 4, 4], 1], "expected": 16, "label": "k1"},
                {"args": [[((i * 73 + 19) % 1000) - 500 for i in range(15000)], 3001], "expected": -6000, "label": "stress_15k"},
            ),
            reference_solution=(
                "import heapq\n"
                "from collections import defaultdict\n"
                "def solve(nums, k):\n"
                "    small, large = [], []\n"
                "    delayed = defaultdict(int)\n"
                "    small_size = 0\n"
                "    large_size = 0\n"
                "    def prune(heap, is_small):\n"
                "        while heap:\n"
                "            val = -heap[0] if is_small else heap[0]\n"
                "            if delayed[val] > 0:\n"
                "                delayed[val] -= 1\n"
                "                heapq.heappop(heap)\n"
                "            else:\n"
                "                break\n"
                "    def balance():\n"
                "        nonlocal small_size, large_size\n"
                "        if small_size > large_size + 1:\n"
                "            heapq.heappush(large, -heapq.heappop(small))\n"
                "            small_size -= 1\n"
                "            large_size += 1\n"
                "            prune(small, True)\n"
                "        elif small_size < large_size:\n"
                "            heapq.heappush(small, -heapq.heappop(large))\n"
                "            large_size -= 1\n"
                "            small_size += 1\n"
                "            prune(large, False)\n"
                "    for i, x in enumerate(nums):\n"
                "        if not small or x <= -small[0]:\n"
                "            heapq.heappush(small, -x)\n"
                "            small_size += 1\n"
                "        else:\n"
                "            heapq.heappush(large, x)\n"
                "            large_size += 1\n"
                "        balance()\n"
                "        if i >= k:\n"
                "            out = nums[i - k]\n"
                "            delayed[out] += 1\n"
                "            if out <= -small[0]:\n"
                "                small_size -= 1\n"
                "                if out == -small[0]:\n"
                "                    prune(small, True)\n"
                "            else:\n"
                "                large_size -= 1\n"
                "                if large and out == large[0]:\n"
                "                    prune(large, False)\n"
                "            balance()\n"
                "        if i >= k - 1:\n"
                "            if i == k - 1:\n"
                "                total = -small[0]\n"
                "            else:\n"
                "                total += -small[0]\n"
                "    return total\n"
            ),
        ),
        FloorProbeProblem(
            problem_id="fcs_fp_07_min_cost_max_flow",
            title="Minimum Cost Maximum Flow",
            category="network_flow",
            prompt=(
                "Write `def solve(n: int, edges: list[list[int]], src: int, sink: int) -> list[int]` on vertices `0..n-1` "
                "with directed edges `[u, v, cap, cost]` (`cap >= 0, cost >= 0`). Return `[max_flow, min_cost]`."
            ),
            test_cases=(
                {
                    "args": [4, [[0, 1, 2, 1], [0, 2, 1, 2], [1, 2, 1, 1], [1, 3, 1, 3], [2, 3, 2, 1]], 0, 3],
                    "expected": [3, 10],
                    "label": "diamond_mcmf",
                },
                {
                    "args": [3, [[0, 1, 5, 10], [0, 2, 3, 2], [1, 2, 4, 1]], 0, 2],
                    "expected": [7, 50],
                    "label": "two_paths",
                },
                {"args": [3, [[0, 1, 4, 3]], 0, 2], "expected": [0, 0], "label": "disconnected"},
                {
                    "args": [
                        5,
                        [[0, 1, 3, 1], [0, 2, 3, 2], [1, 3, 2, 2], [1, 2, 2, 0], [2, 4, 4, 1], [3, 4, 3, 1]],
                        0,
                        4,
                    ],
                    "expected": [6, 19],
                    "label": "five_node",
                },
            ),
            reference_solution=(
                "import heapq\n"
                "def solve(n, edges, src, sink):\n"
                "    adj = [[] for _ in range(n)]\n"
                "    for u, v, cap, cost in edges:\n"
                "        if cap <= 0:\n"
                "            continue\n"
                "        fwd = [v, cap, cost, len(adj[v])]\n"
                "        rev = [u, 0, -cost, len(adj[u])]\n"
                "        adj[u].append(fwd)\n"
                "        adj[v].append(rev)\n"
                "    INF = 10**18\n"
                "    pot = [0] * n\n"
                "    flow = 0\n"
                "    cost = 0\n"
                "    while True:\n"
                "        dist = [INF] * n\n"
                "        pv = [-1] * n\n"
                "        pe = [-1] * n\n"
                "        dist[src] = 0\n"
                "        pq = [(0, src)]\n"
                "        while pq:\n"
                "            d, u = heapq.heappop(pq)\n"
                "            if d != dist[u]:\n"
                "                continue\n"
                "            for idx, e in enumerate(adj[u]):\n"
                "                v, cap, w, _ = e\n"
                "                if cap > 0:\n"
                "                    nd = d + w + pot[u] - pot[v]\n"
                "                    if nd < dist[v]:\n"
                "                        dist[v] = nd\n"
                "                        pv[v] = u\n"
                "                        pe[v] = idx\n"
                "                        heapq.heappush(pq, (nd, v))\n"
                "        if dist[sink] == INF:\n"
                "            break\n"
                "        for i in range(n):\n"
                "            if dist[i] < INF:\n"
                "                pot[i] += dist[i]\n"
                "        push = INF\n"
                "        v = sink\n"
                "        while v != src:\n"
                "            u = pv[v]\n"
                "            push = min(push, adj[u][pe[v]][1])\n"
                "            v = u\n"
                "        flow += push\n"
                "        cost += push * pot[sink]\n"
                "        v = sink\n"
                "        while v != src:\n"
                "            u = pv[v]\n"
                "            e = adj[u][pe[v]]\n"
                "            e[1] -= push\n"
                "            adj[v][e[3]][1] += push\n"
                "            v = u\n"
                "    return [flow, cost]\n"
            ),
        ),
        FloorProbeProblem(
            problem_id="fcs_fp_08_bitmask_tsp_cycle",
            title="Exact Directed TSP Cycle (Partial Edges)",
            category="bitmask_dp",
            prompt=(
                "Write `def solve(dist: list[list[int]]) -> int` where `dist[i][j]` is the non-negative edge cost "
                "from `i` to `j`, or `-1` if no edge exists (`n <= 13`). Return the minimum cost of a Hamiltonian cycle "
                "visiting every node `0..n-1` once and returning to `0`, or `-1` if no valid cycle exists."
            ),
            test_cases=(
                {
                    "args": [[[0, 10, 15, 20], [5, 0, 9, 10], [6, 13, 0, 12], [8, 8, 9, 0]]],
                    "expected": 35,
                    "label": "four_nodes",
                },
                {
                    "args": [[[0, 1, -1], [-1, 0, 1], [-1, -1, 0]]],
                    "expected": -1,
                    "label": "no_cycle",
                },
                {"args": [[[0]]], "expected": 0, "label": "single_node"},
                {
                    "args": [
                        [
                            [0, 3, -1, 7, 9, -1],
                            [4, 0, 2, -1, 8, 6],
                            [-1, 5, 0, 4, -1, 3],
                            [6, -1, 3, 0, 2, -1],
                            [5, 7, -1, 3, 0, 4],
                            [2, 4, 6, -1, 5, 0],
                        ]
                    ],
                    "expected": 17,
                    "label": "sparse_6",
                },
            ),
            reference_solution=(
                "def solve(dist):\n"
                "    n = len(dist)\n"
                "    if n <= 1:\n"
                "        return 0\n"
                "    INF = 10**18\n"
                "    full = 1 << n\n"
                "    dp = [[INF] * n for _ in range(full)]\n"
                "    dp[1][0] = 0\n"
                "    for mask in range(1, full):\n"
                "        if not (mask & 1):\n"
                "            continue\n"
                "        row = dp[mask]\n"
                "        for u in range(n):\n"
                "            cur = row[u]\n"
                "            if cur >= INF:\n"
                "                continue\n"
                "            du = dist[u]\n"
                "            for v in range(1, n):\n"
                "                if not (mask & (1 << v)) and du[v] >= 0:\n"
                "                    nmask = mask | (1 << v)\n"
                "                    cand = cur + du[v]\n"
                "                    if cand < dp[nmask][v]:\n"
                "                        dp[nmask][v] = cand\n"
                "    best = INF\n"
                "    last_row = dp[full - 1]\n"
                "    for u in range(1, n):\n"
                "        if last_row[u] < INF and dist[u][0] >= 0:\n"
                "            cand = last_row[u] + dist[u][0]\n"
                "            if cand < best:\n"
                "                best = cand\n"
                "    return -1 if best >= INF else best\n"
            ),
        ),
        FloorProbeProblem(
            problem_id="fcs_fp_09_distinct_substrings_min_len",
            title="Count Distinct Substrings of Length >= K",
            category="strings_automaton",
            prompt=(
                "Write `def solve(s: str, min_len: int) -> int` returning the number of distinct substrings of `s` "
                "with length at least `min_len` (`min_len >= 1`). Must handle `len(s) = 4000` in O(n) or O(n log n) time."
            ),
            test_cases=(
                {"args": ["ababa", 1], "expected": 9, "label": "ababa_1"},
                {"args": ["ababa", 3], "expected": 5, "label": "ababa_3"},
                {"args": ["aaaaa", 2], "expected": 4, "label": "all_same"},
                {"args": [("abacaba" * 500), 10], "expected": 24416, "label": "stress_3500"},
            ),
            reference_solution=(
                "def solve(s, min_len):\n"
                "    if min_len <= 0:\n"
                "        min_len = 1\n"
                "    # Suffix automaton counts distinct substrings in O(n)\n"
                "    next_st = [{}]\n"
                "    link = [-1]\n"
                "    length = [0]\n"
                "    last = 0\n"
                "    for ch in s:\n"
                "        cur = len(next_st)\n"
                "        next_st.append({})\n"
                "        link.append(0)\n"
                "        length.append(length[last] + 1)\n"
                "        p = last\n"
                "        while p != -1 and ch not in next_st[p]:\n"
                "            next_st[p][ch] = cur\n"
                "            p = link[p]\n"
                "        if p == -1:\n"
                "            link[cur] = 0\n"
                "        else:\n"
                "            q = next_st[p][ch]\n"
                "            if length[p] + 1 == length[q]:\n"
                "                link[cur] = q\n"
                "            else:\n"
                "                clone = len(next_st)\n"
                "                next_st.append(dict(next_st[q]))\n"
                "                link.append(link[q])\n"
                "                length.append(length[p] + 1)\n"
                "                while p != -1 and next_st[p].get(ch) == q:\n"
                "                    next_st[p][ch] = clone\n"
                "                    p = link[p]\n"
                "                link[q] = clone\n"
                "                link[cur] = clone\n"
                "        last = cur\n"
                "    total = 0\n"
                "    for st in range(1, len(next_st)):\n"
                "        lo = max(length[link[st]] + 1, min_len)\n"
                "        hi = length[st]\n"
                "        if hi >= lo:\n"
                "            total += hi - lo + 1\n"
                "    return total\n"
            ),
        ),
        FloorProbeProblem(
            problem_id="fcs_fp_10_convex_hull_perimeter",
            title="2D Convex Hull Perimeter",
            category="computational_geometry",
            prompt=(
                "Write `def solve(points: list[list[int]]) -> float` returning the perimeter of the convex hull "
                "of the given 2D points (including degeneracies: duplicates, collinear points, 1 or 2 unique points "
                "where 2 unique points have perimeter `2 * distance(p0, p1)`). Return a float accurate to 1e-5."
            ),
            test_cases=(
                {"args": [[[0, 0], [0, 3], [4, 0], [4, 3], [2, 1]]], "expected": 14.0, "float_tol": 1e-5, "label": "rect"},
                {"args": [[[0, 0], [1, 0], [2, 0], [0, 0]]], "expected": 4.0, "float_tol": 1e-5, "label": "collinear"},
                {"args": [[[5, 7], [5, 7]]], "expected": 0.0, "float_tol": 1e-5, "label": "single_pt"},
                {
                    "args": [[[0, 0], [3, 4], [6, 0], [3, 1], [3, 2]]],
                    "expected": 16.0,
                    "float_tol": 1e-5,
                    "label": "triangle_interior",
                },
            ),
            reference_solution=(
                "import math\n"
                "def solve(points):\n"
                "    pts = sorted({(p[0], p[1]) for p in points})\n"
                "    if len(pts) <= 1:\n"
                "        return 0.0\n"
                "    if len(pts) == 2:\n"
                "        return 2.0 * math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])\n"
                "    def cross(o, a, b):\n"
                "        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])\n"
                "    lower = []\n"
                "    for p in pts:\n"
                "        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:\n"
                "            lower.pop()\n"
                "        lower.append(p)\n"
                "    upper = []\n"
                "    for p in reversed(pts):\n"
                "        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:\n"
                "            upper.pop()\n"
                "        upper.append(p)\n"
                "    hull = lower[:-1] + upper[:-1]\n"
                "    if len(hull) <= 1:\n"
                "        return 0.0\n"
                "    perim = 0.0\n"
                "    for i in range(len(hull)):\n"
                "        p1, p2 = hull[i], hull[(i + 1) % len(hull)]\n"
                "        perim += math.hypot(p2[0] - p1[0], p2[1] - p1[1])\n"
                "    return round(perim, 6)\n"
            ),
        ),
    ]


def _parse_problem_record(raw: Mapping[str, Any], base_dir: Path) -> FloorProbeProblem:
    pid = str(raw.get("problem_id") or raw.get("id") or "").strip()
    if not pid:
        raise DatasetLoadError("dataset entry missing non-empty 'problem_id'")
    prompt = str(raw.get("prompt") or raw.get("statement") or "").strip()
    if not prompt:
        raise DatasetLoadError(f"dataset entry {pid!r} missing non-empty 'prompt'")
    title = str(raw.get("title") or pid)
    category = str(raw.get("category") or "algorithmic")
    entrypoint = str(raw.get("entrypoint") or "solve")
    evaluator_rel = raw.get("evaluator_path") or raw.get("evaluator")
    evaluator_path: str | None = None
    if evaluator_rel:
        cand = Path(str(evaluator_rel))
        resolved = cand if cand.is_absolute() else (base_dir / cand)
        if not resolved.is_file():
            raise DatasetLoadError(f"evaluator_path missing for {pid!r}: {resolved}")
        evaluator_path = str(resolved)
    test_cases_raw = raw.get("test_cases") or ()
    if not evaluator_path and not test_cases_raw:
        raise DatasetLoadError(f"dataset entry {pid!r} requires 'test_cases' or 'evaluator_path'")
    return FloorProbeProblem(
        problem_id=pid,
        title=title,
        category=category,
        prompt=prompt,
        entrypoint=entrypoint,
        test_cases=tuple(dict(tc) for tc in test_cases_raw),
        evaluator_path=evaluator_path,
        reference_solution=raw.get("reference_solution"),
    )


def load_dataset_dir(
    dataset_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
    max_problems: int = DEFAULT_MAX_PROBLEMS,
) -> list[FloorProbeProblem]:
    """Load up to ``max_problems`` deterministically from a staged FrontierCS directory."""
    if not dataset_dir.is_dir():
        raise DatasetLoadError(f"dataset directory does not exist: {dataset_dir}")

    problems: list[FloorProbeProblem] = []
    for manifest_name in ("problems.jsonl", "floor_probe.jsonl"):
        jsonl_path = dataset_dir / manifest_name
        if jsonl_path.is_file():
            for lineno, line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), 1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    raw = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise DatasetLoadError(f"invalid JSON at {jsonl_path}:{lineno}: {exc}") from exc
                if not isinstance(raw, Mapping):
                    raise DatasetLoadError(f"expected JSON object at {jsonl_path}:{lineno}")
                problems.append(_parse_problem_record(raw, dataset_dir))
            break

    if not problems:
        manifest_json = dataset_dir / "manifest.json"
        if manifest_json.is_file():
            data = json.loads(manifest_json.read_text(encoding="utf-8"))
            entries = data.get("problems", data) if isinstance(data, Mapping) else data
            if not isinstance(entries, list):
                raise DatasetLoadError(f"manifest.json must contain a problem list: {manifest_json}")
            for raw in entries:
                if not isinstance(raw, Mapping):
                    raise DatasetLoadError(f"manifest.json entry must be an object: {manifest_json}")
                problems.append(_parse_problem_record(raw, dataset_dir))

    if not problems:
        for subdir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            prompt_text = ""
            for pname in ("statement.md", "problem.md", "prompt.txt", "README.md"):
                pfile = subdir / pname
                if pfile.is_file():
                    prompt_text = pfile.read_text(encoding="utf-8").strip()
                    break
            if not prompt_text:
                continue
            tests_file = subdir / "tests.json"
            eval_file = None
            for ename in ("evaluator.py", "verify.py", "checker.py"):
                ep = subdir / ename
                if ep.is_file():
                    eval_file = ep
                    break
            if tests_file.is_file():
                tc_raw = json.loads(tests_file.read_text(encoding="utf-8"))
                if not isinstance(tc_raw, list) or not tc_raw:
                    raise DatasetLoadError(f"tests.json must be a non-empty list: {tests_file}")
                problems.append(
                    FloorProbeProblem(
                        problem_id=subdir.name,
                        title=subdir.name,
                        category="frontiercs_staged",
                        prompt=prompt_text,
                        test_cases=tuple(dict(tc) for tc in tc_raw),
                        evaluator_path=str(eval_file) if eval_file else None,
                    )
                )
            elif eval_file is not None:
                problems.append(
                    FloorProbeProblem(
                        problem_id=subdir.name,
                        title=subdir.name,
                        category="frontiercs_staged",
                        prompt=prompt_text,
                        evaluator_path=str(eval_file),
                    )
                )

    if not problems:
        raise DatasetLoadError(f"no valid FrontierCS problems found in {dataset_dir}")

    problems.sort(key=lambda p: p.problem_id)
    if max_problems > 0 and len(problems) > max_problems:
        rng = random.Random(seed)
        selected = rng.sample(problems, max_problems)
        selected.sort(key=lambda p: p.problem_id)
        return selected
    return problems


_SANDBOX_RUNNER_TEMPLATE = r'''import importlib.util
import json
import math
import resource
import sys
import traceback
from pathlib import Path

def _apply_limits(cpu_sec: int, mem_bytes: int) -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (OSError, ValueError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))
    except (OSError, ValueError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
    except (OSError, ValueError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_DATA, (mem_bytes, mem_bytes))
    except (OSError, ValueError):
        pass

def _values_match(actual, expected, float_tol):
    if float_tol is not None:
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return False
        return math.isfinite(actual) and abs(float(actual) - float(expected)) <= float(float_tol)
    if isinstance(expected, list) and isinstance(actual, tuple):
        return list(actual) == expected
    if type(expected) is bool or type(actual) is bool:
        return type(actual) is type(expected) and actual == expected
    return actual == expected

def main() -> int:
    sandbox_dir = Path(sys.argv[1])
    entrypoint = sys.argv[2]
    cpu_sec = int(sys.argv[3])
    mem_bytes = int(sys.argv[4])
    _apply_limits(cpu_sec, mem_bytes)

    cases = json.loads((sandbox_dir / "cases.json").read_text(encoding="utf-8"))
    cand_path = sandbox_dir / "candidate.py"
    try:
        spec = importlib.util.spec_from_file_location("candidate", str(cand_path))
        if spec is None or spec.loader is None:
            raise ImportError("cannot build module spec for candidate.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except SyntaxError as exc:
        print(json.dumps({
            "status": "syntax_error",
            "passed": 0,
            "total": len(cases),
            "error": f"{type(exc).__name__}: {exc}",
            "case_details": [],
        }))
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "runtime_error",
            "passed": 0,
            "total": len(cases),
            "error": f"{type(exc).__name__}: {exc}",
            "case_details": [],
        }))
        return 0

    fn = getattr(mod, entrypoint, None)
    if not callable(fn):
        print(json.dumps({
            "status": "missing_entrypoint",
            "passed": 0,
            "total": len(cases),
            "error": f"entrypoint {entrypoint!r} not found or not callable",
            "case_details": [],
        }))
        return 0

    passed = 0
    details = []
    first_err = None
    for idx, case in enumerate(cases):
        label = str(case.get("label") or f"case_{idx}")
        args = case.get("args", [])
        expected = case.get("expected")
        float_tol = case.get("float_tol")
        try:
            actual = fn(*args)
            ok = _values_match(actual, expected, float_tol)
            if ok:
                passed += 1
                details.append({"label": label, "passed": True, "status": "ok"})
            else:
                details.append({"label": label, "passed": False, "status": "wrong_answer"})
        except Exception as exc:
            if first_err is None:
                first_err = f"{type(exc).__name__}: {exc} | {traceback.format_exc(limit=1).strip()}"
            details.append({"label": label, "passed": False, "status": "runtime_error"})

    status = "ok" if passed == len(cases) else ("partial" if passed > 0 else "wrong_answer")
    print(json.dumps({
        "status": status,
        "passed": passed,
        "total": len(cases),
        "error": first_err,
        "case_details": details,
    }))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


def _clean_sandbox_env(sandbox_dir: Path) -> dict[str, str]:
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(sandbox_dir),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LC_ALL": "C.UTF-8",
    }


def evaluate_candidate_in_sandbox(
    problem: FloorProbeProblem,
    candidate_code: str,
    *,
    timeout_sec: float = DEFAULT_EVAL_TIMEOUT_SEC,
    memory_limit_mb: int = DEFAULT_MEMORY_LIMIT_MB,
) -> SandboxEvalResult:
    """Execute and score candidate code strictly inside a bounded child subprocess."""
    extracted = extract_python_code(candidate_code)
    total_cases = len(problem.test_cases) if problem.test_cases else 1
    if not extracted.strip():
        return SandboxEvalResult(
            problem_id=problem.problem_id,
            passed_cases=0,
            total_cases=total_cases,
            score=0.0,
            status="missing_submission",
            eval_wall_ms=0.0,
            error="empty_candidate_solution",
        )

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ev9_fcs_") as tmp:
        sandbox_dir = Path(tmp)
        cand_path = sandbox_dir / "candidate.py"
        cand_path.write_text(extracted, encoding="utf-8")
        env = _clean_sandbox_env(sandbox_dir)

        if problem.evaluator_path:
            cmd = [sys.executable, "-I", problem.evaluator_path, str(cand_path)]
            try:
                proc = subprocess.run(
                    cmd,
                    shell=False,
                    cwd=str(sandbox_dir),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                )
            except subprocess.TimeoutExpired:
                wall_ms = _round6((time.perf_counter() - t0) * 1000.0)
                return SandboxEvalResult(
                    problem_id=problem.problem_id,
                    passed_cases=0,
                    total_cases=total_cases,
                    score=0.0,
                    status="timeout",
                    eval_wall_ms=wall_ms,
                    error=f"timeout_after_{timeout_sec}s",
                )
            wall_ms = _round6((time.perf_counter() - t0) * 1000.0)
            stdout_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if stdout_lines:
                try:
                    payload = json.loads(stdout_lines[-1])
                    if isinstance(payload, Mapping) and "score" in payload:
                        score = min(max(float(payload["score"]), 0.0), 1.0)
                        passed = int(payload.get("passed", 1 if score >= 1.0 - _EPS else 0))
                        total = int(payload.get("total", 1))
                        return SandboxEvalResult(
                            problem_id=problem.problem_id,
                            passed_cases=passed,
                            total_cases=max(1, total),
                            score=_round6(score),
                            status=str(payload.get("status") or ("ok" if score > 0 else "wrong_answer")),
                            eval_wall_ms=wall_ms,
                            error=payload.get("error"),
                        )
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass
            ok = proc.returncode == 0
            return SandboxEvalResult(
                problem_id=problem.problem_id,
                passed_cases=1 if ok else 0,
                total_cases=1,
                score=1.0 if ok else 0.0,
                status="ok" if ok else "wrong_answer",
                eval_wall_ms=wall_ms,
                error=None if ok else (proc.stderr.strip()[:400] or f"exit_code_{proc.returncode}"),
            )

        runner_path = sandbox_dir / "verify_runner.py"
        cases_path = sandbox_dir / "cases.json"
        runner_path.write_text(_SANDBOX_RUNNER_TEMPLATE, encoding="utf-8")
        cases_path.write_text(json.dumps(list(problem.test_cases)), encoding="utf-8")
        cpu_limit = max(1, int(math.ceil(timeout_sec)))
        mem_bytes = max(64, int(memory_limit_mb)) * 1024 * 1024
        cmd = [
            sys.executable,
            "-I",
            str(runner_path),
            str(sandbox_dir),
            problem.entrypoint,
            str(cpu_limit),
            str(mem_bytes),
        ]
        try:
            proc = subprocess.run(
                cmd,
                shell=False,
                cwd=str(sandbox_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            wall_ms = _round6((time.perf_counter() - t0) * 1000.0)
            return SandboxEvalResult(
                problem_id=problem.problem_id,
                passed_cases=0,
                total_cases=total_cases,
                score=0.0,
                status="timeout",
                eval_wall_ms=wall_ms,
                error=f"timeout_after_{timeout_sec}s",
            )

        wall_ms = _round6((time.perf_counter() - t0) * 1000.0)
        stdout_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if proc.returncode != 0 or not stdout_lines:
            err_msg = proc.stderr.strip()[:400] or f"sandbox_exit_{proc.returncode}"
            return SandboxEvalResult(
                problem_id=problem.problem_id,
                passed_cases=0,
                total_cases=total_cases,
                score=0.0,
                status="sandbox_error",
                eval_wall_ms=wall_ms,
                error=err_msg,
            )

        try:
            payload = json.loads(stdout_lines[-1])
        except json.JSONDecodeError as exc:
            return SandboxEvalResult(
                problem_id=problem.problem_id,
                passed_cases=0,
                total_cases=total_cases,
                score=0.0,
                status="sandbox_error",
                eval_wall_ms=wall_ms,
                error=f"malformed_sandbox_json: {exc}",
            )

        passed = int(payload.get("passed", 0))
        total = max(1, int(payload.get("total", total_cases)))
        score = _round6(min(max(float(passed) / float(total), 0.0), 1.0))
        return SandboxEvalResult(
            problem_id=problem.problem_id,
            passed_cases=passed,
            total_cases=total,
            score=score,
            status=str(payload.get("status") or "unknown"),
            eval_wall_ms=wall_ms,
            error=payload.get("error"),
            case_details=list(payload.get("case_details") or []),
        )


def normalize_chat_completions_url(endpoint: str) -> str:
    """Normalize a base or full URL into an OpenAI ``/v1/chat/completions`` URL."""
    clean = endpoint.strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def query_openai_chat_completion(
    endpoint: str,
    *,
    model: str,
    problem: FloorProbeProblem,
    seed: int,
    temperature: float,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SEC,
    api_key: str | None = None,
) -> tuple[str, dict[str, int], float, str | None]:
    """Send a deterministic chat-completions request to an OpenAI-compatible endpoint."""
    url = normalize_chat_completions_url(endpoint)
    system_prompt = (
        "You are a competitive programming and algorithms engineer. "
        "Return ONLY valid Python 3 code implementing the exact requested function signature. "
        "Do not read external files or invoke network calls."
    )
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": problem.prompt},
        ],
        "temperature": float(temperature),
        "seed": int(seed),
        "max_tokens": int(max_tokens),
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw_bytes = resp.read()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        wall_ms = _round6((time.perf_counter() - t0) * 1000.0)
        return "", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, wall_ms, f"{type(exc).__name__}: {exc}"

    wall_ms = _round6((time.perf_counter() - t0) * 1000.0)
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return "", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, wall_ms, f"invalid_json_response: {exc}"

    choices = parsed.get("choices") or []
    if not choices or not isinstance(choices, list):
        return "", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, wall_ms, "missing_choices_in_response"

    msg = choices[0].get("message") if isinstance(choices[0], Mapping) else None
    content = ""
    if isinstance(msg, Mapping):
        content = str(msg.get("content") or "")
    elif isinstance(choices[0], Mapping) and "text" in choices[0]:
        content = str(choices[0].get("text") or "")

    usage_raw = parsed.get("usage") if isinstance(parsed, Mapping) else None
    prompt_toks = 0
    completion_toks = 0
    total_toks = 0
    if isinstance(usage_raw, Mapping):
        prompt_toks = int(usage_raw.get("prompt_tokens") or 0)
        completion_toks = int(usage_raw.get("completion_tokens") or 0)
        total_toks = int(usage_raw.get("total_tokens") or (prompt_toks + completion_toks))
    return (
        content,
        {
            "prompt_tokens": prompt_toks,
            "completion_tokens": completion_toks,
            "total_tokens": total_toks,
        },
        wall_ms,
        None,
    )


def append_checkpoint_record(checkpoint_path: Path, record: ProblemRepeatRecord) -> None:
    """Append one record to JSONL checkpoint and fsync immediately."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(record), sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def load_checkpoint_records(
    checkpoint_path: Path,
    *,
    expected_protocol_id: str = PROTOCOL_ID,
    expected_model: str | None = None,
) -> dict[tuple[str, int], ProblemRepeatRecord]:
    """Load non-infra-failed checkpointed records keyed by ``(problem_id, repeat_index)``."""
    if not checkpoint_path.is_file():
        return {}
    loaded: dict[tuple[str, int], ProblemRepeatRecord] = {}
    for lineno, line in enumerate(checkpoint_path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise CheckpointCompatibilityError(
                f"corrupt JSONL line at {checkpoint_path}:{lineno}: {exc}"
            ) from exc
        if not isinstance(raw, Mapping):
            raise CheckpointCompatibilityError(
                f"expected JSON object at {checkpoint_path}:{lineno}"
            )
        proto = str(raw.get("protocol_id") or "")
        if proto != expected_protocol_id:
            raise CheckpointCompatibilityError(
                f"checkpoint protocol_id mismatch ({proto!r} != {expected_protocol_id!r})"
            )
        rec_model = str(raw.get("model") or "")
        if expected_model is not None and rec_model and rec_model != expected_model:
            raise CheckpointCompatibilityError(
                f"checkpoint model mismatch ({rec_model!r} != {expected_model!r})"
            )
        if bool(raw.get("infra_error", False)):
            continue
        pid = str(raw["problem_id"])
        rep = int(raw["repeat_index"])
        loaded[(pid, rep)] = ProblemRepeatRecord(
            protocol_id=proto,
            problem_id=pid,
            repeat_index=rep,
            seed=int(raw.get("seed", DEFAULT_SEED)),
            temperature=float(raw.get("temperature", DEFAULT_TEMPERATURE)),
            model=rec_model,
            source_mode=str(raw.get("source_mode") or "checkpoint"),
            score=float(raw.get("score", 0.0)),
            passed_cases=int(raw.get("passed_cases", 0)),
            total_cases=int(raw.get("total_cases", 1)),
            status=str(raw.get("status") or "unknown"),
            infra_error=False,
            inference_wall_ms=float(raw.get("inference_wall_ms", 0.0)),
            eval_wall_ms=float(raw.get("eval_wall_ms", 0.0)),
            prompt_tokens=int(raw.get("prompt_tokens", 0)),
            completion_tokens=int(raw.get("completion_tokens", 0)),
            total_tokens=int(raw.get("total_tokens", 0)),
            extracted_code_sha256=raw.get("extracted_code_sha256"),
            error=raw.get("error"),
            resumed_from_checkpoint=True,
        )
    return loaded


def load_replay_submissions(
    replay_jsonl: Path,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Load saved candidate submissions from a JSONL file keyed by ``(problem_id, repeat_index)``."""
    if not replay_jsonl.is_file():
        raise FileNotFoundError(f"replay JSONL does not exist: {replay_jsonl}")
    submissions: dict[tuple[str, int], dict[str, Any]] = {}
    for lineno, line in enumerate(replay_jsonl.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {replay_jsonl}:{lineno}: {exc}") from exc
        if not isinstance(raw, Mapping):
            raise ValueError(f"expected JSON object at {replay_jsonl}:{lineno}")
        pid = str(raw.get("problem_id") or "").strip()
        if not pid:
            raise ValueError(f"missing 'problem_id' at {replay_jsonl}:{lineno}")
        rep = int(raw.get("repeat_index", 0))
        code = (
            raw.get("code")
            if raw.get("code") is not None
            else raw.get("solution")
            if raw.get("solution") is not None
            else raw.get("completion")
            if raw.get("completion") is not None
            else raw.get("response", "")
        )
        submissions[(pid, rep)] = {
            "code": str(code or ""),
            "model": str(raw.get("model") or "replay"),
            "inference_wall_ms": float(raw.get("inference_wall_ms") or raw.get("wall_ms") or raw.get("elapsed_ms") or 0.0),
            "prompt_tokens": int(raw.get("prompt_tokens") or 0),
            "completion_tokens": int(raw.get("completion_tokens") or 0),
            "total_tokens": int(raw.get("total_tokens") or (int(raw.get("prompt_tokens") or 0) + int(raw.get("completion_tokens") or 0))),
            "infra_error": bool(raw.get("infra_error", False)),
            "error": raw.get("error"),
        }
    return submissions


def summarize_probe_run(
    problems: Sequence[FloorProbeProblem],
    records: Sequence[ProblemRepeatRecord],
    *,
    seed: int,
    temperature: float,
    repeats: int,
    model: str,
    mode: str,
    suite_source: str,
    probe_wall_ms: float,
) -> dict[str, Any]:
    """Aggregate per-problem, repeat-variance, Wilson CI, cost, and floor-decision metrics."""
    by_problem: dict[str, list[ProblemRepeatRecord]] = {p.problem_id: [] for p in problems}
    for rec in records:
        if rec.problem_id in by_problem:
            by_problem[rec.problem_id].append(rec)

    per_problem_summary: list[dict[str, Any]] = []
    per_problem_means: list[float] = []
    within_variances: list[float] = []
    evaluated_problems = 0

    for p in problems:
        recs = sorted(by_problem[p.problem_id], key=lambda r: r.repeat_index)
        scores = [r.score for r in recs]
        if recs:
            evaluated_problems += 1
            p_mean = statistics.mean(scores)
            p_std = statistics.stdev(scores) if len(scores) >= 2 else 0.0
            if len(scores) >= 2:
                within_variances.append(statistics.variance(scores))
            per_problem_means.append(p_mean)
        else:
            p_mean = 0.0
            p_std = 0.0
        per_problem_summary.append(
            {
                "problem_id": p.problem_id,
                "category": p.category,
                "mean_score": _round6(p_mean),
                "repeat_scores": [_round6(s) for s in scores],
                "repeat_std": _round6(p_std),
                "statuses": [r.status for r in recs],
            }
        )

    n_problems = len(problems)
    mean_score = statistics.mean(per_problem_means) if per_problem_means else 0.0
    std_across_problems = (
        statistics.stdev(per_problem_means) if len(per_problem_means) >= 2 else 0.0
    )
    nonzero_problems = sum(1 for m in per_problem_means if m > _EPS)
    full_pass_problems = sum(1 for m in per_problem_means if m >= 1.0 - _EPS)

    per_repeat_means: list[float] = []
    for rep_idx in range(repeats):
        rep_scores = [r.score for r in records if r.repeat_index == rep_idx]
        per_repeat_means.append(_round6(statistics.mean(rep_scores)) if rep_scores else 0.0)
    repeat_mean = statistics.mean(per_repeat_means) if per_repeat_means else 0.0
    repeat_std = statistics.stdev(per_repeat_means) if len(per_repeat_means) >= 2 else 0.0
    repeat_min = min(per_repeat_means) if per_repeat_means else 0.0
    repeat_max = max(per_repeat_means) if per_repeat_means else 0.0
    repeat_spread = repeat_max - repeat_min
    within_var_mean = statistics.mean(within_variances) if within_variances else 0.0

    infra_errors = sum(1 for r in records if r.infra_error)
    resumed_records = sum(1 for r in records if r.resumed_from_checkpoint)
    total_inference_ms = sum(r.inference_wall_ms for r in records)
    total_eval_ms = sum(r.eval_wall_ms for r in records)
    total_prompt_tokens = sum(r.prompt_tokens for r in records)
    total_completion_tokens = sum(r.completion_tokens for r in records)
    total_tokens = sum(r.total_tokens for r in records)

    decision, reason = classify_floor_decision(
        mean_score,
        nonzero_problems,
        evaluated_problems=evaluated_problems,
        expected_problems=n_problems,
        infra_errors=infra_errors,
    )

    wilson_mean = wilson_ci_95(sum(per_problem_means), len(per_problem_means))
    wilson_full = wilson_ci_95(float(full_pass_problems), len(per_problem_means))

    return {
        "protocol_id": PROTOCOL_ID,
        "upstream_source": UPSTREAM_SOURCE,
        "upstream_version_note": UPSTREAM_VERSION_NOTE,
        "ranking_permitted": RANKING_PERMITTED,
        "mode": mode,
        "suite_source": suite_source,
        "model": model,
        "seed": seed,
        "temperature": _round6(temperature),
        "repeats": repeats,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_problems_expected": n_problems,
        "n_problems_evaluated": evaluated_problems,
        "nonzero_problems": nonzero_problems,
        "full_pass_problems": full_pass_problems,
        "mean_score": _round6(mean_score),
        "std_score_across_problems": _round6(std_across_problems),
        "wilson_ci_95_mean_score": asdict(wilson_mean),
        "wilson_ci_95_full_pass": asdict(wilson_full),
        "repeat_variance": {
            "repeats": repeats,
            "per_repeat_mean_scores": per_repeat_means,
            "repeat_mean": _round6(repeat_mean),
            "repeat_std": _round6(repeat_std),
            "repeat_min": _round6(repeat_min),
            "repeat_max": _round6(repeat_max),
            "repeat_spread": _round6(repeat_spread),
            "within_problem_variance_mean": _round6(within_var_mean),
        },
        "score_histogram": compute_score_histogram(per_problem_means),
        "floor_decision": {
            "decision": decision,
            "reason": reason,
            "floor_pass_threshold": FLOOR_PASS_THRESHOLD,
            "floor_fail_threshold": FLOOR_FAIL_THRESHOLD,
            "min_nonzero_problems_for_pass": MIN_NONZERO_PROBLEMS_FOR_PASS,
            "recommend_exec_sandbox_spend": decision == DECISION_PASS_DISCRIMINATIVE,
        },
        "cost_accounting": {
            "total_probe_wall_ms": _round6(probe_wall_ms),
            "total_inference_wall_ms": _round6(total_inference_ms),
            "mean_inference_wall_ms": _round6(total_inference_ms / len(records)) if records else 0.0,
            "total_eval_wall_ms": _round6(total_eval_ms),
            "mean_eval_wall_ms": _round6(total_eval_ms / len(records)) if records else 0.0,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
            "tokens_per_problem": _round6(total_tokens / evaluated_problems) if evaluated_problems else 0.0,
            "tokens_per_solved_problem": (
                _round6(total_tokens / full_pass_problems) if full_pass_problems > 0 else None
            ),
            "infra_errors": infra_errors,
            "resumed_records": resumed_records,
        },
        "per_problem": per_problem_summary,
    }


def run_dry_run(
    problems: Sequence[FloorProbeProblem],
    *,
    seed: int,
    temperature: float,
    repeats: int,
    model: str,
    suite_source: str,
    timeout_sec: float,
) -> dict[str, Any]:
    """Validate dataset, protocol pins, and sandbox readiness without live inference."""
    t0 = time.perf_counter()
    sandbox_probe = evaluate_candidate_in_sandbox(
        FloorProbeProblem(
            problem_id="_sandbox_self_check",
            title="Sandbox Self Check",
            category="self_check",
            prompt="return x + 1",
            test_cases=({"args": [41], "expected": 42, "label": "self_check"},),
        ),
        "def solve(x):\n    return x + 1\n",
        timeout_sec=timeout_sec,
    )
    wall_ms = _round6((time.perf_counter() - t0) * 1000.0)
    return {
        "protocol_id": PROTOCOL_ID,
        "upstream_source": UPSTREAM_SOURCE,
        "upstream_version_note": UPSTREAM_VERSION_NOTE,
        "ranking_permitted": RANKING_PERMITTED,
        "mode": "dry_run",
        "dry_run": True,
        "gpu_or_cpu_inference_executed": False,
        "suite_source": suite_source,
        "model": model,
        "seed": seed,
        "temperature": _round6(temperature),
        "repeats": repeats,
        "n_problems": len(problems),
        "problem_ids": [p.problem_id for p in problems],
        "sandbox_self_check": {
            "passed": sandbox_probe.score >= 1.0 - _EPS and sandbox_probe.status == "ok",
            "status": sandbox_probe.status,
            "eval_wall_ms": sandbox_probe.eval_wall_ms,
        },
        "floor_thresholds": {
            "floor_pass_threshold": FLOOR_PASS_THRESHOLD,
            "floor_fail_threshold": FLOOR_FAIL_THRESHOLD,
            "min_nonzero_problems_for_pass": MIN_NONZERO_PROBLEMS_FOR_PASS,
        },
        "dry_run_wall_ms": wall_ms,
    }


def run_replay(
    problems: Sequence[FloorProbeProblem],
    replay_jsonl: Path,
    *,
    seed: int,
    temperature: float,
    repeats: int,
    model: str,
    suite_source: str,
    timeout_sec: float,
    checkpoint_jsonl: Path | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Score saved candidate solutions from JSONL inside bounded subprocess sandboxes."""
    t0 = time.perf_counter()
    submissions = load_replay_submissions(replay_jsonl)
    existing: dict[tuple[str, int], ProblemRepeatRecord] = {}
    if checkpoint_jsonl is not None and resume:
        existing = load_checkpoint_records(
            checkpoint_jsonl,
            expected_protocol_id=PROTOCOL_ID,
        )

    records: list[ProblemRepeatRecord] = []
    for rep in range(repeats):
        rep_seed = seed + rep
        for prob in problems:
            key = (prob.problem_id, rep)
            if key in existing:
                records.append(existing[key])
                continue
            sub = submissions.get(key)
            if sub is None:
                rec = ProblemRepeatRecord(
                    protocol_id=PROTOCOL_ID,
                    problem_id=prob.problem_id,
                    repeat_index=rep,
                    seed=rep_seed,
                    temperature=temperature,
                    model=model,
                    source_mode="replay_jsonl",
                    score=0.0,
                    passed_cases=0,
                    total_cases=len(prob.test_cases) if prob.test_cases else 1,
                    status="missing_submission",
                    infra_error=False,
                    inference_wall_ms=0.0,
                    eval_wall_ms=0.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    extracted_code_sha256=None,
                    error="no_replay_entry_for_problem_repeat",
                )
            elif sub["infra_error"]:
                rec = ProblemRepeatRecord(
                    protocol_id=PROTOCOL_ID,
                    problem_id=prob.problem_id,
                    repeat_index=rep,
                    seed=rep_seed,
                    temperature=temperature,
                    model=str(sub.get("model") or model),
                    source_mode="replay_jsonl",
                    score=0.0,
                    passed_cases=0,
                    total_cases=len(prob.test_cases) if prob.test_cases else 1,
                    status="infra_error",
                    infra_error=True,
                    inference_wall_ms=float(sub["inference_wall_ms"]),
                    eval_wall_ms=0.0,
                    prompt_tokens=int(sub["prompt_tokens"]),
                    completion_tokens=int(sub["completion_tokens"]),
                    total_tokens=int(sub["total_tokens"]),
                    extracted_code_sha256=None,
                    error=str(sub.get("error") or "replay_marked_infra_error"),
                )
            else:
                extracted = extract_python_code(str(sub["code"]))
                eval_res = evaluate_candidate_in_sandbox(
                    prob,
                    extracted,
                    timeout_sec=timeout_sec,
                )
                rec = ProblemRepeatRecord(
                    protocol_id=PROTOCOL_ID,
                    problem_id=prob.problem_id,
                    repeat_index=rep,
                    seed=rep_seed,
                    temperature=temperature,
                    model=str(sub.get("model") or model),
                    source_mode="replay_jsonl",
                    score=eval_res.score,
                    passed_cases=eval_res.passed_cases,
                    total_cases=eval_res.total_cases,
                    status=eval_res.status,
                    infra_error=False,
                    inference_wall_ms=float(sub["inference_wall_ms"]),
                    eval_wall_ms=eval_res.eval_wall_ms,
                    prompt_tokens=int(sub["prompt_tokens"]),
                    completion_tokens=int(sub["completion_tokens"]),
                    total_tokens=int(sub["total_tokens"]),
                    extracted_code_sha256=_sha256_text(extracted) if extracted else None,
                    error=eval_res.error,
                )
            if checkpoint_jsonl is not None:
                append_checkpoint_record(checkpoint_jsonl, rec)
            records.append(rec)

    wall_ms = _round6((time.perf_counter() - t0) * 1000.0)
    return summarize_probe_run(
        problems,
        records,
        seed=seed,
        temperature=temperature,
        repeats=repeats,
        model=model,
        mode="replay_jsonl",
        suite_source=suite_source,
        probe_wall_ms=wall_ms,
    )


def run_live_endpoint(
    problems: Sequence[FloorProbeProblem],
    endpoint: str,
    *,
    seed: int,
    temperature: float,
    repeats: int,
    model: str,
    suite_source: str,
    eval_timeout_sec: float,
    request_timeout_sec: float,
    max_tokens: int,
    checkpoint_jsonl: Path | None = None,
    resume: bool = True,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run the 10-problem probe against a local OpenAI-compatible endpoint with fsynced checkpoints."""
    t0 = time.perf_counter()
    existing: dict[tuple[str, int], ProblemRepeatRecord] = {}
    if checkpoint_jsonl is not None and resume:
        existing = load_checkpoint_records(
            checkpoint_jsonl,
            expected_protocol_id=PROTOCOL_ID,
            expected_model=model,
        )

    records: list[ProblemRepeatRecord] = []
    for rep in range(repeats):
        rep_seed = seed + rep
        for prob in problems:
            key = (prob.problem_id, rep)
            if key in existing:
                records.append(existing[key])
                continue
            content, usage, inf_ms, req_err = query_openai_chat_completion(
                endpoint,
                model=model,
                problem=prob,
                seed=rep_seed,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_sec=request_timeout_sec,
                api_key=api_key,
            )
            if req_err is not None:
                rec = ProblemRepeatRecord(
                    protocol_id=PROTOCOL_ID,
                    problem_id=prob.problem_id,
                    repeat_index=rep,
                    seed=rep_seed,
                    temperature=temperature,
                    model=model,
                    source_mode="live_endpoint",
                    score=0.0,
                    passed_cases=0,
                    total_cases=len(prob.test_cases) if prob.test_cases else 1,
                    status="infra_error",
                    infra_error=True,
                    inference_wall_ms=inf_ms,
                    eval_wall_ms=0.0,
                    prompt_tokens=usage["prompt_tokens"],
                    completion_tokens=usage["completion_tokens"],
                    total_tokens=usage["total_tokens"],
                    extracted_code_sha256=None,
                    error=req_err,
                )
            else:
                extracted = extract_python_code(content)
                eval_res = evaluate_candidate_in_sandbox(
                    prob,
                    extracted,
                    timeout_sec=eval_timeout_sec,
                )
                rec = ProblemRepeatRecord(
                    protocol_id=PROTOCOL_ID,
                    problem_id=prob.problem_id,
                    repeat_index=rep,
                    seed=rep_seed,
                    temperature=temperature,
                    model=model,
                    source_mode="live_endpoint",
                    score=eval_res.score,
                    passed_cases=eval_res.passed_cases,
                    total_cases=eval_res.total_cases,
                    status=eval_res.status,
                    infra_error=False,
                    inference_wall_ms=inf_ms,
                    eval_wall_ms=eval_res.eval_wall_ms,
                    prompt_tokens=usage["prompt_tokens"],
                    completion_tokens=usage["completion_tokens"],
                    total_tokens=usage["total_tokens"],
                    extracted_code_sha256=_sha256_text(extracted) if extracted else None,
                    error=eval_res.error,
                )
            if checkpoint_jsonl is not None:
                append_checkpoint_record(checkpoint_jsonl, rec)
            records.append(rec)

    wall_ms = _round6((time.perf_counter() - t0) * 1000.0)
    return summarize_probe_run(
        problems,
        records,
        seed=seed,
        temperature=temperature,
        repeats=repeats,
        model=model,
        mode="live_endpoint",
        suite_source=suite_source,
        probe_wall_ms=wall_ms,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EV-9 FrontierCS 10-Problem Floor Probe Harness",
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--dry-run", action="store_true", help="Validate suite and sandbox without inference")
    mode_group.add_argument("--replay-jsonl", type=Path, help="Score saved candidate solutions from JSONL")
    mode_group.add_argument("--live-endpoint", type=str, help="OpenAI-compatible base or chat/completions URL")

    parser.add_argument("--dataset-dir", type=Path, default=None, help="Optional staged FrontierCS dataset dir")
    parser.add_argument("--max-problems", type=int, default=DEFAULT_MAX_PROBLEMS, help="Cap problem count (default 10)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed (default 42)")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Sampling temperature (default 0.0)")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="Number of repeats (>= 1)")
    parser.add_argument("--model", type=str, default="local-production-arm", help="Model identifier for live/replay accounting")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Max completion tokens")
    parser.add_argument("--eval-timeout-sec", type=float, default=DEFAULT_EVAL_TIMEOUT_SEC, help="Per-problem sandbox timeout")
    parser.add_argument("--request-timeout-sec", type=float, default=DEFAULT_REQUEST_TIMEOUT_SEC, help="HTTP request timeout")
    parser.add_argument("--checkpoint-jsonl", type=Path, default=None, help="Incremental fsynced checkpoint JSONL path")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint records and re-run")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional output path for summary JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.max_problems < 1:
        parser.error("--max-problems must be >= 1")
    if args.eval_timeout_sec <= 0:
        parser.error("--eval-timeout-sec must be > 0")

    if args.dataset_dir is not None:
        problems = load_dataset_dir(
            args.dataset_dir,
            seed=args.seed,
            max_problems=args.max_problems,
        )
        suite_source = f"staged_dataset:{args.dataset_dir}"
    else:
        problems = build_builtin_floor_probe_problems()[: args.max_problems]
        suite_source = "builtin_floor_probe_10"

    if args.dry_run:
        summary = run_dry_run(
            problems,
            seed=args.seed,
            temperature=args.temperature,
            repeats=args.repeats,
            model=args.model,
            suite_source=suite_source,
            timeout_sec=args.eval_timeout_sec,
        )
    elif args.replay_jsonl is not None:
        summary = run_replay(
            problems,
            args.replay_jsonl,
            seed=args.seed,
            temperature=args.temperature,
            repeats=args.repeats,
            model=args.model,
            suite_source=suite_source,
            timeout_sec=args.eval_timeout_sec,
            checkpoint_jsonl=args.checkpoint_jsonl,
            resume=not args.no_resume,
        )
    else:
        summary = run_live_endpoint(
            problems,
            args.live_endpoint,
            seed=args.seed,
            temperature=args.temperature,
            repeats=args.repeats,
            model=args.model,
            suite_source=suite_source,
            eval_timeout_sec=args.eval_timeout_sec,
            request_timeout_sec=args.request_timeout_sec,
            max_tokens=args.max_tokens,
            checkpoint_jsonl=args.checkpoint_jsonl,
            resume=not args.no_resume,
            api_key=os.environ.get("OPENAI_API_KEY"),
        )

    rendered = json.dumps(summary, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
