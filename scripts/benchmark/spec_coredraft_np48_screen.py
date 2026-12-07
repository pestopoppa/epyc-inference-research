#!/usr/bin/env python3
"""SPEC-COREDRAFT-NP48-OFFLINE-SCREEN-1: floor-guarded draft-length router, offline screen.

Solver. For one verification step over B slots, pick integer depths 0 <= d_i <= d_max to maximise

    (B + sum_i sum_{k<=d_i} s_i,k) / T(D),   D = sum_i d_i
    T(D) = max(t_floor, base + spec_overhead * [D > 0] + per_token * D),   t_floor > 0

CoRe-Draft's Algorithm 1 takes an independent argmax per slot, which is not an exact inner solve
once the floor binds (D08 counterexample: it stops at 2.0, the optimum is 2.9). Here T depends on
the allocation only through D and every survival curve is nonincreasing, so:

1. for each D the best reward F(D) is the sum of the D largest marginals (always a legal set of
   prefixes), and F is concave;
2. on D >= 1, T is a maximum of a constant and an affine function, hence convex, so
   F(D) - rho*T(D) is concave and its argmax is the last D whose marginal gain is positive;
3. Dinkelbach with that exact inner solve and T >= t_floor > 0 converges finitely to the optimum
   on D >= 1; the draft-free action D = 0 (no spec overhead) is compared explicitly.

Replay. Receipts are read (never written) as pinned git blobs. Latency and survival are fitted on
train rows only. The retained receipts hold aggregate draft counts, NOT per-step confidences, so
this screens depth routing from calibrated survival; it cannot replay a confidence-driven router.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics
import subprocess
import time
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "epyc.spec_coredraft_np48_screen.v1"
TASK = "SPEC-COREDRAFT-NP48-OFFLINE-SCREEN-1"
GO_THRESHOLD_PCT = 5.0
SOLVER_BUDGET_US = 50.0
SHAPE = "rescaled-shape:"  # label prefix of rows borrowed from another build by scale_to()
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACE_REPO = Path("/mnt/raid0/llm/epyc-inference-research")
DEFAULT_OUT = REPO_ROOT / "data/c26-campaign-20261207" / f"{TASK}.json"

# name -> (commit, path). Pinned so that the replay does not depend on a checkout.
SOURCES = {
    "np_onoff": (
        "cb499e50ecdf1886e6ddef396a236a19c3dac362",
        "data/gpu-mi210/s1_box6_spec_np_onoff_curve_complete_20261206.json",
    ),
    "mi210_depth_np1": (
        "202779725",
        "data/gpu-mi210/s1_box7_10_lmhead_sampler_complete_20261206.json",
    ),
    "spec_conf2": ("f29d91339", "data/c26-campaign-20261130/SPEC-CONF-2-MI210.json"),
    "cpu_conc": (
        "f29d91339",
        "data/c26-campaign-20261130/G2-CONC-V11-32A68F07A-Q38FN-48T.json",
    ),
    "cpu_depth_np1": (
        "f29d91339",
        "data/c26-campaign-20261130/c26_post1129_specdec_recal_q38fn_48t_nodes23.json",
    ),
    "chain109": ("5dd8317fe", "data/cpu-e22/chain109_mtp_depth_sweep_top65k_24t_20261206.json"),
    "chain110": ("14cb4e493", "data/cpu-e22/chain110_qwen4_mtp_pmin_tree_k81k_24t_20261206.json"),
    "chain111": ("fa41b9d7f", "data/cpu_v12_chains/chain111_pmin_fine_sweep.json"),
    "chain112": ("a50f78e10", "data/cpu_v12_chains/chain112_topk_pmin_parity.json"),
    "chain113": ("9edabee81", "data/cpu_v12_chains/chain113_q36_pmin_hi_q4_priv.json"),
}


# ---------------------------------------------------------------- solver


@dataclass(frozen=True)
class StepCost:
    """Floored step latency in ms at fixed batch membership."""

    base: float
    per_token: float
    t_floor: float
    spec_overhead: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.t_floor) and self.t_floor > 0):
            raise ValueError("t_floor must be finite and > 0")
        if not all(math.isfinite(v) for v in (self.base, self.per_token, self.spec_overhead)):
            raise ValueError("latency coefficients must be finite")
        if self.per_token < 0 or self.spec_overhead < 0:
            raise ValueError("per_token and spec_overhead must be >= 0")

    def latency(self, total_draft: float) -> float:
        raw = self.base + self.per_token * total_draft
        if total_draft > 0:
            raw += self.spec_overhead
        return max(self.t_floor, raw)


@dataclass(frozen=True)
class Solution:
    depths: tuple[int, ...]
    ratio: float  # expected tokens per ms
    iterations: int


def solve(survival: Sequence[list[float]], cost: StepCost, d_max: int) -> Solution:
    """Exact floor-guarded Dinkelbach; survival[i][k-1] = P(slot i accepts >= k tokens)."""
    n = len(survival)
    if n == 0 or d_max < 0:
        raise ValueError("need at least one slot and d_max >= 0")
    curves = [c[:d_max] for c in survival]
    neg: list[float] = []  # negated marginals: ascending order == best first
    for c in curves:
        if c and (c != sorted(c, reverse=True) or not (c[0] <= 1.0 and c[-1] >= 0.0)):
            raise ValueError("survival must be nonincreasing within [0, 1]")
        neg += [-s for s in c]
    ratio0 = n / cost.latency(0)
    if not neg:
        return Solution((0,) * n, ratio0, 0)
    neg.sort()
    reward = [float(n)]
    reward += [n - t for t in itertools.accumulate(neg)]
    total = len(neg)
    b, floor = cost.per_token, cost.t_floor
    spec_base = cost.base + cost.spec_overhead
    # Largest D whose raw latency is still at or under the floor: drafting up to here is free.
    if spec_base + b * total <= floor:
        free = total
    elif b > 0:
        free = max(0, min(total, math.floor((floor - spec_base) / b)))
    else:
        free = 0

    best, rho, iterations = 1, reward[1] / max(floor, spec_base + b), 0
    while True:
        iterations += 1
        # Count marginals strictly above rho*b; below the floor, every token costs nothing.
        pick = max(1, free, bisect_left(neg, -rho * b))
        if pick == free and free < total:
            # The token that crosses the floor costs less than b.
            step = max(floor, spec_base + b * (free + 1)) - max(floor, spec_base + b * free)
            if -neg[free] > rho * step:
                pick = free + 1
        value = reward[pick] / max(floor, spec_base + b * pick)
        if value <= rho * (1 + 1e-13):
            if value > rho:
                best, rho = pick, value
            break
        best, rho = pick, value
    if ratio0 >= rho:  # ties go to not drafting
        return Solution((0,) * n, ratio0, iterations)

    threshold = -neg[best - 1]
    depths = [sum(s > threshold for s in c) for c in curves]
    left = best - sum(depths)
    for i, c in enumerate(curves):
        while left and depths[i] < len(c) and c[depths[i]] == threshold:
            depths[i] += 1
            left -= 1
    return Solution(tuple(depths), rho, iterations)


def allocation_ratio(
    survival: Sequence[Sequence[float]], cost: StepCost, depths: Sequence[int]
) -> float:
    gain = sum(sum(c[:d]) for c, d in zip(survival, depths, strict=True))
    return (len(survival) + gain) / cost.latency(sum(depths))


def brute_force(survival: Sequence[Sequence[float]], cost: StepCost, d_max: int) -> Solution:
    """Enumerate every depth vector."""
    ranges = [range(min(d_max, len(c)) + 1) for c in survival]
    best = max(itertools.product(*ranges), key=lambda x: allocation_ratio(survival, cost, x))
    return Solution(best, allocation_ratio(survival, cost, best), 0)


def naive_algorithm1(survival: Sequence[Sequence[float]], cost: StepCost, d_max: int) -> Solution:
    """CoRe-Draft Algorithm 1 (independent argmax on the raw cost); kept to show its failure."""
    rho, iterations = 0.0, 0
    while True:
        iterations += 1
        depths = []
        for c in survival:
            values = [
                sum(c[:d]) - rho * cost.per_token * d for d in range(min(d_max, len(c)) + 1)
            ]
            depths.append(values.index(max(values)))
        reward = len(survival) + sum(sum(c[:d]) for c, d in zip(survival, depths, strict=True))
        latency = cost.latency(sum(depths))
        residual, rho = reward - rho * latency, reward / latency
        if residual <= 1e-6:
            return Solution(tuple(depths), rho, iterations)


def d08_counterexample() -> tuple[list[list[float]], StepCost, int]:
    return [[0.9], [0.9]], StepCost(base=0.1, per_token=0.7, t_floor=1.0), 1


def benchmark_solver(steps: int = 4000, seed: int = 7) -> dict[str, Any]:
    """Per-step wall time for np=8, d_max=7, the largest shape in this screen."""
    rng = np.random.default_rng(seed)
    cases = []
    for _ in range(200):
        qs = rng.uniform(0.3, 0.97, 8)
        curves = [geometric(float(q), 7) for q in qs]
        base = float(rng.uniform(10, 40))
        cases.append(
            (
                curves,
                StepCost(base, float(rng.uniform(0.2, 4)), base * 0.5, float(rng.uniform(0, 30))),
            )
        )
    samples = []
    for i in range(steps):
        curves, cost = cases[i % len(cases)]
        t0 = time.perf_counter_ns()
        solve(curves, cost, 7)
        samples.append((time.perf_counter_ns() - t0) / 1e3)
    p50, p95 = (float(v) for v in np.percentile(samples, [50, 95]))
    return {
        "np": 8,
        "d_max": 7,
        "steps": steps,
        "p50_us": round(p50, 3),
        "p95_us": round(p95, 3),
        "mean_us": round(statistics.fmean(samples), 3),
        "budget_us": SOLVER_BUDGET_US,
        "pass": p95 < SOLVER_BUDGET_US,
    }


# ---------------------------------------------------------------- calibration


@dataclass(frozen=True)
class Row:
    """One measured arm, reduced to batch-step quantities."""

    label: str
    batch: int
    depth: int  # configured maximum draft depth, 0 = speculation off
    p_min: float
    drafted: float  # drafted tokens per slot per round
    accepted: float  # accepted tokens per slot per round
    tps: float  # aggregate decode tok/s
    requests: tuple[str, ...] = ()

    @property
    def step_ms(self) -> float:
        return 1e3 * self.batch * (1 + self.accepted) / self.tps


def make_row(
    label: str,
    batch: int,
    depth: int,
    tokens: float,
    drafted: float | None,
    accepted: float | None,
    tps: float,
    p_min: float = 0.0,
    requests: tuple[str, ...] = (),
) -> Row:
    a = accepted or 0
    rounds = tokens - a  # every round emits one target token plus its accepted drafts
    return Row(label, batch, depth, p_min, (drafted or 0) / rounds, a / rounds, tps, requests)


def geometric(q: float, depth: int) -> list[float]:
    return [q**k for k in range(1, depth + 1)]


def fit_q(rows: Sequence[Row]) -> float:
    """Geometric survival q matching the pooled accepted tokens per round (bisection)."""
    spec = [r for r in rows if r.depth > 0]
    if not spec:
        raise ValueError("no speculative rows to fit survival")
    target = sum(r.accepted for r in spec)

    def expected(q: float) -> float:
        out = 0.0
        for r in spec:
            whole = int(r.drafted)
            out += sum(geometric(q, whole)) + (r.drafted - whole) * q ** (whole + 1)
        return out

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if expected(mid) < target else (lo, mid)
    return lo


@dataclass(frozen=True)
class LatencyModel:
    """T = c0 + c1*B + [spec]*(c2 + c3*B) + c4*D, all coefficients >= 0, floored."""

    coef: tuple[float, ...]
    t_floor: float

    def cost(self, batch: int) -> StepCost:
        c = self.coef
        return StepCost(c[0] + c[1] * batch, c[4], self.t_floor, c[2] + c[3] * batch)

    def predict(self, row: Row) -> float:
        return self.cost(row.batch).latency(row.batch * row.drafted)


def fit_latency(rows: Sequence[Row]) -> LatencyModel:
    """Nonnegative relative-error least squares, exact by enumerating active sets."""
    x = np.array(
        [
            [1, r.batch, r.depth > 0, r.batch * (r.depth > 0), r.batch * r.drafted]
            for r in rows
        ],
        dtype=float,
    )
    y = np.array([r.step_ms for r in rows])
    xw = x / y[:, None]
    best: tuple[float, np.ndarray] | None = None
    for size in range(1, 6):
        for active in itertools.combinations(range(5), size):
            sub = xw[:, active]
            if np.linalg.matrix_rank(sub) < size:
                continue
            sol = np.linalg.lstsq(sub, np.ones(len(y)), rcond=None)[0]
            if (sol < 0).any():
                continue
            sse = float(((sub @ sol - 1) ** 2).sum())
            if best is None or sse < best[0] - 1e-12:
                coef = np.zeros(5)
                coef[list(active)] = sol
                best = (sse, coef)
    if best is None:
        raise ValueError("latency fit failed")
    # Half the fastest observed train step: positive, and below every observed latency.
    return LatencyModel(tuple(float(c) for c in best[1]), 0.5 * float(y.min()))


def mape(model: LatencyModel, rows: Sequence[Row]) -> float:
    return 100 * statistics.fmean(abs(model.predict(r) / r.step_ms - 1) for r in rows)


def scale_to(rows: Sequence[Row], source: Callable[[Row], bool], target_ms: float) -> list[Row]:
    """Rescale another build's depth sweep so its `source` row has step time target_ms.

    Only the relative depth shape is borrowed; the anchor is always a train row.
    """
    factor = target_ms / statistics.fmean(r.step_ms for r in rows if source(r))
    return [replace(r, label=SHAPE + r.label, tps=r.tps / factor) for r in rows]


# ---------------------------------------------------------------- traces


def load_sources(repo: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data, provenance = {}, []
    for name, (commit, path) in SOURCES.items():
        raw = subprocess.run(
            ["git", "-C", str(repo), "show", f"{commit}:{path}"], check=True, capture_output=True
        ).stdout
        data[name] = json.loads(raw)
        provenance.append(
            {
                "name": name,
                "commit": commit,
                "path": path,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    return data, provenance


@dataclass
class Group:
    """One calibration regime: train rows, plus held-out cells keyed by name."""

    name: str
    device: str
    d_max: int
    split: str
    request_disjoint: bool
    train: list[Row]
    holdout: dict[str, list[Row]]
    survival_train: list[Row]
    gating: bool = True
    allow_off: bool = True
    notes: list[str] = field(default_factory=list)


def merge(rows: Sequence[Row], label: str) -> Row:
    """Average repeated runs of one arm."""
    return Row(
        label,
        rows[0].batch,
        rows[0].depth,
        rows[0].p_min,
        statistics.fmean(r.drafted for r in rows),
        statistics.fmean(r.accepted for r in rows),
        statistics.median(r.tps for r in rows),
        rows[0].requests,
    )


def onoff_rows(block: dict[str, Any], depth: int, build: str) -> list[Row]:
    rows = []
    for np_key, cell in block.items():
        arms = cell.get("runs", cell)
        for arm in ("off", "on"):
            runs = arms[arm] if isinstance(arms[arm], list) else [arms[arm]]
            d = depth if arm == "on" else 0
            parts = [
                make_row(
                    "", int(np_key), d, r["pred_tokens"], r["draft_total"],
                    r["draft_accepted"], r["agg_tps"],
                )
                for r in runs
            ]  # fmt: skip
            rows.append(merge(parts, f"{build}/np{np_key}/{'off' if d == 0 else f'fixed_d{d}'}"))
    return rows


def request_row(
    label: str, batch: int, depth: int, p_min: float, requests: Sequence[dict[str, Any]]
) -> Row:
    """Pool per-request server timings from one fully occupied batch."""
    tokens = sum(r["predicted_n"] for r in requests)
    tps = 1e3 * batch * tokens / sum(r["predicted_ms"] for r in requests)
    return make_row(
        label, batch, depth, tokens, sum(r.get("draft_n") or 0 for r in requests),
        sum(r.get("draft_n_accepted") or 0 for r in requests), tps, p_min,
        tuple(r["id"] for r in requests),
    )  # fmt: skip


def onoff_group(
    name: str, d_max: int, base: list[Row], later: list[Row], shape: list[Row], anchor: Row
) -> Group:
    shaped = scale_to(shape, lambda r: r.depth == anchor.depth, anchor.step_ms)
    train = base + [r for r in later if r.batch not in (4, 8)]
    holdout = {
        f"np{b}": [r for r in later if r.batch == b]
        for b in (4, 8)
    }
    return Group(
        name, "MI210", d_max,
        "train = build 97163a1a5 (all np) + build 7c367be77 at np not in {4,8}; "
        "holdout = later build 7c367be77 at np 4/8",
        False, train + shaped, holdout, [r for r in train if r.batch in (4, 8)],
        notes=["same prompts in both builds: build/time-disjoint, not request-disjoint"],
    )  # fmt: skip


def build_groups(data: dict[str, Any]) -> list[Group]:
    groups = []
    models = data["np_onoff"]["models"]

    # MI210 Qwen4-35B-A3B + MTP k=2, with the np1 k=1..3 sweep as depth shape.
    q4_shape = []
    for cell in data["mi210_depth_np1"]["meta"]["cells"]:
        if cell["tag"].startswith("q4_mtp_k") and cell.get("host_requests"):
            runs = [r for r in cell["host_requests"] if r["temp"] == 0.0]
            parts = [
                make_row("", 1, cell["k"], 256, r["draft_n"], r["acc"], r["tps"]) for r in runs
            ]
            q4_shape.append(merge(parts, f"97163a1a5-timing/np1/fixed_d{cell['k']}"))
    for ctx, block in (("2k", "short_ctx_abba"), ("32k", "ctx32k")):
        base = onoff_rows(models["qwen4_mtp_k2_base_97163a1a5"][block], 2, "97163a1a5")
        later = onoff_rows(models["qwen4_mtp_k2_wave32_7c367be77"][block], 2, "7c367be77")
        anchor = next(r for r in base if r.batch == 1 and r.depth == 2)
        groups.append(
            onoff_group(f"mi210_qwen4_mtp_{ctx}", 3, base, later, q4_shape, anchor)
        )

    # MI210 Qwen3.8-27B + DFlash2 k=7, with SPEC-CONF-2 np4 n_max 1/2/4/7 (dev prompts) as shape.
    conf = data["spec_conf2"]
    dev = [
        request_row(
            f"conf2-phase1/np4/fixed_d{k}", 4, int(k), 0.0,
            [r for r in cell["per_request"] if r["id"].startswith("dev12")],
        )
        for k, cell in conf["phase1"].items()
    ]  # fmt: skip
    base = onoff_rows(
        models["qwen38_27b_dflash2_base_97163a1a5"]["short_ctx_abba"], 7, "97163a1a5"
    )
    later = onoff_rows(
        models["qwen38_27b_dflash2_wave32_7c367be77"]["short_ctx_abba"], 7, "7c367be77"
    )
    anchor = next(r for r in base if r.batch == 4 and r.depth == 7)
    groups.append(onoff_group("mi210_27b_dflash2_2k", 7, base, later, dev, anchor))

    held = []
    for arm, depth in (("baseline_nmax4", 4), ("baseline_nmax7", 7)):
        parts = [
            request_row(
                "", 4, depth, 0.0,
                [r for r in p["arms"][arm]["per_request"] if r["id"].startswith("holdout36")],
            )
            for p in conf["pairs"]
        ]  # fmt: skip
        held.append(merge(parts, f"conf2-pairs/np4/fixed_d{depth}"))
    groups.append(
        Group(
            "mi210_27b_dflash2_conf2", "MI210", 7,
            "train = phase-1 dev12-* prompts; holdout = later ABBA pairs, holdout36-* prompts",
            True, dev, {"np4": held}, dev, allow_off=False,
            notes=["no draft-free arm at this shape, so d=0 is not an action here"],
        )
    )  # fmt: skip

    # Zen 5 48T Q38FN + MTP D4,p_min=.50: salted prompts train, np4 batches held out.
    runs = data["cpu_conc"]["runs"]

    def conc(arm: str, batch: int, depth: int, prefix: str = "") -> Row:
        reqs = [
            {"id": r["id"], **r["timings"]}
            for r in runs[arm]["rows"]
            if r["id"].startswith(prefix)
        ]
        kind = "off" if depth == 0 else "pmin0.5_d4"
        return request_row(f"{arm}/{kind}", batch, depth, 0.5 if depth else 0.0, reqs)

    cpu_train = [conc("solo_np1_mtp", 1, 4, "salt_"), conc("solo_np1_nomtp", 1, 0)]
    for n in (2, 3, 5):
        cpu_train += [conc(f"c_np5-mtp_c{n}", n, 4), conc(f"c_np5-nomtp_c{n}", n, 0)]
    legs = [
        leg for leg in data["cpu_depth_np1"]["legs"]
        if leg["depth"] == "d4k" and leg["config"] in ("D2_p0.00", "D4_p0.00", "D4_p0.50")
    ]  # fmt: skip
    cpu_shape = [
        make_row(
            f"recal-ce91b69d2/{leg['config']}/rep{leg['rep']}", 1, leg["draft_max"],
            leg["n_pred"], leg["draft_n"], leg["draft_acc"], leg["tg_tps"], leg["p_min"],
        )
        for leg in legs
    ]  # fmt: skip
    cpu_shape = scale_to(cpu_shape, lambda r: r.p_min == 0.5, cpu_train[0].step_ms)
    groups.append(
        Group(
            "zen5_48t_q38fn_mtp", "Zen5", 4,
            "train = salt_* prompts at 1/2/3/5 slots; holdout = np4 batches of other prompts",
            True, cpu_train + cpu_shape,
            {
                "np4_short": [conc("b1_np4_short", 4, 4)],
                "np4_short12": [conc("b1v2_np4_short12", 4, 4)],
                "np4_long": [conc("b2_np4_long", 4, 4)],
            },
            [r for r in cpu_train if r.depth],
            notes=["np4 speculation-off was not measured; its tok/s is model-anchored"],
        )
    )  # fmt: skip

    groups += chain_groups(data)
    return groups


def chain_groups(data: dict[str, Any]) -> list[Group]:
    """Zen 5 24T chains: np=1 only, so reported as support and never gating."""

    def row(chain: str, r: dict[str, Any]) -> Row:
        d, acc = r["dm"], r["acc_pct"] / 100
        p = r.get("p_min", 0.0)
        # Only p_min=0 arms always draft d tokens; chain receipts keep no draft counts, so the
        # p_min arms contribute their measured tok/s and nothing else.
        return Row(f"{chain}/{r['tag']}", 1, d, p, d, d * acc if p == 0 else 0.0, r["mean_tg"])

    c109 = [row("chain109", r) for r in data["chain109"]["results"] if r["top_k"] == 65536]
    groups = []
    for model, tags in (("qwen4", ("qwen4", "q4_k64k", "d2_k65k", "d3_k65k")),
                        ("qwen36", ("qwen36", "q36_k64k"))):  # fmt: skip
        train = [r for r in c109 if f"/{model}_" in r.label and not r.label.endswith("_p16")]
        later = []
        for chain in ("chain110", "chain111", "chain112", "chain113"):
            for r in data[chain]["results"]:
                if r["tag"].startswith(tags) and not r.get("tree") and not r.get("extra_env"):
                    later.append(row(chain, r))
        groups.append(
            Group(
                f"zen5_24t_{model}_mtp_chains", "Zen5", 4,
                "train = Chain #109 p_min=0 depth sweep; holdout = Chains #110-#113",
                False, train, {"np1": later}, train, gating=False, allow_off=False,
                notes=["np=1 only; chains keep no per-request draft counts; depths 2-4 measured"],
            )
        )  # fmt: skip
    return groups


# ---------------------------------------------------------------- replay


def net_tps(tps: float, tokens_per_step: float, overhead_us: float) -> float:
    """Charge the solver once per batch step."""
    return tokens_per_step / (tokens_per_step / tps + overhead_us * 1e-6)


def pct(new: float, old: float) -> float:
    return 100 * (new / old - 1)


def policy_name(r: Row) -> str:
    if r.depth == 0:
        return "off"
    return f"pmin{r.p_min:g}_d{r.depth}" if r.p_min else f"fixed_d{r.depth}"


def evaluate_cell(
    group: Group, name: str, rows: list[Row], model: LatencyModel, q_train: float, overhead: float
) -> dict[str, Any]:
    batch = rows[0].batch
    cost = model.cost(batch)
    spec = [r for r in rows if r.depth]
    q_hold = fit_q(spec)

    def route(q: float) -> tuple[int, ...]:
        curves = [geometric(q, group.d_max)] * batch
        depths = solve(curves, cost, group.d_max).depths
        if not any(depths) and not group.allow_off:
            # Draft-free is unmeasured here: take the best uniform depth instead.
            d = max(
                range(1, group.d_max + 1),
                key=lambda k: allocation_ratio(curves, cost, [k] * batch),
            )
            return (d,) * batch
        return depths

    def estimate(depths: tuple[int, ...]) -> tuple[float, float, str]:
        """(gross tok/s, tokens/step, basis): measured when the arm exists, else anchored."""
        tokens = batch + sum(sum(geometric(q_hold, d)) for d in depths)
        if len(set(depths)) == 1:
            for r in rows:
                if r.depth == depths[0] and r.p_min == 0:
                    return r.tps, batch * (1 + r.accepted), "measured"
        mean = sum(depths) / batch
        ref = min(spec, key=lambda r: abs(r.drafted - mean))
        ratio = (tokens / cost.latency(sum(depths))) / (
            batch * (1 + ref.accepted) / model.predict(ref)
        )
        return ref.tps * ratio, tokens, f"model-anchored:{policy_name(ref)}"

    incumbents = {policy_name(r): {"tok_s": r.tps, "basis": "measured"} for r in rows}
    if group.allow_off and "off" not in incumbents:
        tps, _, basis = estimate((0,) * batch)
        incumbents["off"] = {"tok_s": tps, "basis": basis}

    # The static incumbent is chosen on train data only: measured where train has this np.
    train_score = {}
    for r in rows:
        same = [
            t.tps for t in group.train
            if (t.batch, t.depth, t.p_min) == (r.batch, r.depth, r.p_min)
            and not t.label.startswith(SHAPE)
        ]  # fmt: skip
        if same:
            train_score[policy_name(r)] = statistics.fmean(same)
    if not train_score:
        pooled = merge([t for t in group.survival_train if t.depth], "")
        ref = spec[0]
        train_score = {
            policy_name(ref): batch * (1 + pooled.accepted) / cost.latency(batch * pooled.drafted),
            "off": batch / cost.latency(0),
        }
    strongest = max(train_score, key=lambda k: train_score[k])
    reference = incumbents[strongest]["tok_s"]

    def score(depths: tuple[int, ...]) -> dict[str, Any]:
        gross, tokens, basis = estimate(depths)
        net = net_tps(gross, tokens, overhead)
        return {
            "depths": list(depths),
            "gross_tok_s": round(gross, 3),
            "net_tok_s": round(net, 3),
            "basis": basis,
            "net_gain_pct": round(pct(net, reference), 3),
        }

    router = score(route(q_train))
    return {
        "group": group.name,
        "device": group.device,
        "cell": name,
        "np": batch,
        "gating": group.gating,
        "q_train": round(q_train, 4),
        "q_holdout": round(q_hold, 4),
        "latency_mape_holdout_pct": round(mape(model, rows), 2),
        "incumbents": {
            k: {
                "tok_s": round(v["tok_s"], 3),
                "basis": v["basis"],
                "router_net_gain_pct": round(pct(router["net_tok_s"], v["tok_s"]), 3),
            }
            for k, v in incumbents.items()
        },
        "strongest_incumbent": strongest,
        "incumbent_selection": "best static policy on train",
        "router": router,
        "net_gain_pct": router["net_gain_pct"],
        # Same router given the held-out survival it could not have known.
        "sensitivity_holdout_survival": score(route(q_hold)),
    }


def evaluate_chain_cell(
    group: Group, rows: list[Row], model: LatencyModel, q: float, overhead: float
) -> dict[str, Any]:
    """np=1 support: router's train-chosen depth against later measured p_min arms."""
    cost = model.cost(1)
    curve = [geometric(q, group.d_max)]
    depth = max((2, 3, 4), key=lambda d: allocation_ratio(curve, cost, [d]))
    # p_min <= .15 left acceptance unchanged in Chain #111 (non-binding), so it serves as p0.
    fixed = [r for r in rows if r.depth == depth and r.p_min <= 0.15]
    best = max(rows, key=lambda r: r.tps)
    gross = statistics.fmean(r.tps for r in fixed)
    net = net_tps(gross, 1 + sum(curve[0][:depth]), overhead)
    return {
        "group": group.name,
        "device": group.device,
        "cell": "np1",
        "np": 1,
        "gating": False,
        "q_train": round(q, 4),
        "router": {
            "depths": [depth], "gross_tok_s": round(gross, 3), "net_tok_s": round(net, 3),
            "basis": "measured:" + ",".join(r.label for r in fixed),
        },
        "strongest_incumbent": best.label,
        "incumbent_selection": "best held-out arm (hindsight; support only)",
        "incumbents": {
            r.label: {"tok_s": r.tps, "basis": "measured",
                      "router_net_gain_pct": round(pct(net, r.tps), 3)}
            for r in rows
        },
        "net_gain_pct": round(pct(net, best.tps), 3),
    }  # fmt: skip


def check_split(group: Group) -> None:
    held = [r for rows in group.holdout.values() for r in rows]
    overlap = {r.label for r in group.train} & {r.label for r in held}
    if overlap:
        raise ValueError(f"{group.name}: rows in both splits: {sorted(overlap)}")
    if group.request_disjoint:
        shared = {i for r in group.train for i in r.requests} & {
            i for r in held for i in r.requests
        }
        if shared:
            raise ValueError(f"{group.name}: requests in both splits: {sorted(shared)}")


def geomean_gain(gains_pct: Sequence[float]) -> float:
    if not gains_pct:
        raise ValueError("no gains to aggregate")
    return 100 * (math.exp(statistics.fmean(math.log1p(g / 100) for g in gains_pct)) - 1)


def decide(net_gain_pct: float, solver_ok: bool = True) -> str:
    """Predeclared rule: GO only at >= +5% net on held-out traces, with the solver in budget."""
    ok = solver_ok and math.isfinite(net_gain_pct) and net_gain_pct >= GO_THRESHOLD_PCT
    return "GO" if ok else "DROP"


def solver_audit(cases: int = 400, seed: int = 11) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    worst, floor_binding, naive_failures = 0.0, 0, 0
    for _ in range(cases):
        n, d_max = int(rng.integers(1, 5)), int(rng.integers(1, 5))
        curves = [np.cumprod(rng.uniform(0.1, 1, d_max)).tolist() for _ in range(n)]
        cost = StepCost(
            float(rng.uniform(-1, 2)), float(rng.uniform(0, 1.5)), float(rng.uniform(0.2, 4)),
            float(rng.choice([0.0, rng.uniform(0, 2)])),
        )  # fmt: skip
        exact = brute_force(curves, cost, d_max).ratio
        got = solve(curves, cost, d_max)
        worst = max(worst, 1 - allocation_ratio(curves, cost, got.depths) / exact)
        floor_binding += cost.base < cost.t_floor
        naive_failures += naive_algorithm1(curves, cost, d_max).ratio < exact * (1 - 1e-9)
    curves, cost, d_max = d08_counterexample()
    guarded = solve(curves, cost, d_max)
    return {
        "random_cases": cases,
        "floor_binding_cases": int(floor_binding),
        "max_relative_suboptimality": worst,
        "naive_algorithm1_suboptimal_cases": int(naive_failures),
        "d08_counterexample": {
            "brute_force_ratio": brute_force(curves, cost, d_max).ratio,
            "guarded_ratio": guarded.ratio,
            "guarded_depths": list(guarded.depths),
            "naive_algorithm1_ratio": naive_algorithm1(curves, cost, d_max).ratio,
        },
        "pass": worst <= 1e-9,
    }


def run_screen(data: dict[str, Any], provenance: list[dict[str, Any]]) -> dict[str, Any]:
    audit, bench = solver_audit(), benchmark_solver()
    overhead = bench["p95_us"]
    cells, fits = [], []
    for group in build_groups(data):
        check_split(group)
        model, q = fit_latency(group.train), fit_q(group.survival_train)
        fits.append(
            {
                "group": group.name,
                "device": group.device,
                "split": group.split,
                "request_disjoint": group.request_disjoint,
                "d_max": group.d_max,
                "coef_ms": dict(
                    zip(
                        ("const", "per_slot", "spec_const", "spec_per_slot", "per_draft_token"),
                        (round(c, 4) for c in model.coef),
                        strict=True,
                    )
                ),
                "t_floor_ms": round(model.t_floor, 4),
                "latency_mape_train_pct": round(mape(model, group.train), 2),
                "train_rows": [r.label for r in group.train],
                "holdout_rows": [r.label for rows in group.holdout.values() for r in rows],
                "notes": group.notes,
            }
        )
        for name, rows in group.holdout.items():
            if group.gating:
                cells.append(evaluate_cell(group, name, rows, model, q, overhead))
            else:
                cells.append(evaluate_chain_cell(group, rows, model, q, overhead))
    gating = [c for c in cells if c["gating"]]
    devices = sorted({c["device"] for c in gating})

    def pooled(cell_gain: Callable[[dict[str, Any]], float], device: str | None = None) -> float:
        picked = [cell_gain(c) for c in gating if device in (None, c["device"])]
        return round(geomean_gain(picked), 3)

    def primary(c: dict[str, Any]) -> float:
        return c["net_gain_pct"]

    def hindsight(c: dict[str, Any]) -> float:
        return c["sensitivity_holdout_survival"]["net_gain_pct"]

    gain = geomean_gain([primary(c) for c in gating])
    solver_ok = audit["pass"] and bench["pass"]
    verdict = decide(gain, solver_ok)
    return {
        "schema": SCHEMA,
        "task": TASK,
        "inference_run": False,
        "rule": {
            "go_threshold_pct": GO_THRESHOLD_PCT,
            "metric": "equal-weight geomean of net tok/s gain over held-out np=4/8 cells, each "
            "against the static policy (off, fixed depth or p_min) that was best on train",
            "solver_overhead_charged_us_per_step": overhead,
        },
        "solver": {"optimality": audit, "latency": bench},
        "sources": provenance,
        "calibration": fits,
        "cells": cells,
        "summary": {
            "net_gain_pct": round(gain, 3),
            "by_device_pct": {d: pooled(primary, d) for d in devices},
            "holdout_survival_sensitivity_pct": pooled(hindsight),
            "holdout_survival_sensitivity_by_device_pct": {
                d: pooled(hindsight, d) for d in devices
            },
            "all_router_choices_uniform": all(
                len(set(c["router"]["depths"])) == 1 for c in gating
            ),
            "gating_cells": len(gating),
            "cells_at_or_above_threshold": [
                f"{c['group']}/{c['cell']}" for c in gating if c["net_gain_pct"] >= GO_THRESHOLD_PCT
            ],
        },
        "verdict": verdict,
        "next_action": "prototype live server hook" if verdict == "GO" else "no live server hook",
        "limitations": [
            "Receipts keep aggregate draft/accept counts, not per-step confidences or per-position "
            "acceptance. A confidence-driven per-step router is NOT tested by this replay.",
            "No Zen 5 np=8 shared-batch speculation trace was found; CPU gating cells are np=4.",
            "Chains #110-#113 are np=1 and only support. #114, #114b, #121 and #123 lack a "
            "p_min=0 depth sweep to calibrate on; the other chains up to #123 are not depth or "
            "p_min sweeps.",
            "No MI210 np=4/8 p_min arm was found in these receipts; MI210 incumbents are off and "
            "fixed depth.",
            "SPEC-NP-ONOFF-CURVE-1 measured only d=0 and one depth per model. Other depths borrow "
            "a rescaled depth shape from another build and are labelled model-anchored.",
            "Survival is fitted per regime, so every slot looks alike and the router picks uniform "
            "depths: any gain here could also be had from a static depth setting.",
            "Bias toward the router on Zen 5: survival fitted on p_min=.50 drafts is inflated, "
            "because p_min already removed the weak drafts. In the np1 recalibration receipt "
            "(d4k) D4,p0 was measured slower than D4,p.50.",
            "The 27B np4 d=4 gain is model-anchored, not measured. SPEC-CONF-2 measured d=4 slower "
            "than d=7 at np4, on prompts with higher acceptance.",
            "The SPEC-CONF-2 holdout latency fit is poor (see latency_mape_holdout_pct): its four "
            "requests run with unrecorded batch occupancy.",
            "The solver is timed in Python on the host; confidence extraction, device sync and "
            "ragged-batch graph costs are not charged.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trace-repo", type=Path, default=DEFAULT_TRACE_REPO)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    receipt = run_screen(*load_sources(args.trace_repo))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    for c in receipt["cells"]:
        print(
            f"{c['group']}/{c['cell']}: router {c['router']['depths']} "
            f"{c['router']['net_tok_s']} tok/s ({c['router']['basis']}) vs "
            f"{c['strongest_incumbent']}: {c['net_gain_pct']:+.2f}%"
        )
    print(json.dumps(receipt["summary"]), receipt["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
