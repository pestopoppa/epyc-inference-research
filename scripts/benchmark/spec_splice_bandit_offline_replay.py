#!/usr/bin/env python3
"""SPEC-SPLICE-AND-BANDIT-OFFLINE-REPLAY-1: zero-inference drafter replay.

Under greedy lossless speculation the committed text equals the target text, so the
number of verify passes a copy drafter needs follows from (context, retained
response) alone. Wall-clock does not: it comes from a linear cost model fitted to a
measured Zen 5 receipt (see CostModel).

Limits that bound every number produced here:
  * tokens are deterministic regex subwords, not the model's BPE tokens;
  * traces are retained benchmark/eval transcripts, not live traffic;
  * "splice" is a clean-room cursor + re-alignment + floor heuristic with a
    span-extension bonus, not the Splice Editor's trained model;
  * learned drafters (MTP, DFlash) cannot be replayed without inference.

The UCB selector follows BanditSpec@4e6dd869 in spirit, with two deliberate
changes: the reward is committed tokens per second (cost-aware), and the
exploration bonus uses per-arm counts (upstream shares one scalar). It uses no
hidden-state probe and no forced warm-up rounds: every pull serves real work.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import random
import re
import statistics
from bisect import bisect_left
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = "data/c26-campaign-20261208/SPEC-SPLICE-AND-BANDIT-OFFLINE-REPLAY-1.json"
CALIBRATION = "data/cpu_v12_unified/2026-12-07_spec_suffix_v5_portable_arm_1_cpu.json"
PRIMARY_FILES = (
    "benchmarks/results/runs/20260430_151713/qwen36_q8_0_baseline.json",
    "benchmarks/results/runs/20260430_151713/qwen36_27b_q8_baseline.json",
)
FRONTDOOR_GLOBS = (
    "benchmarks/results/eval/**/*.json",
    "benchmarks/results/orchestrator/*.json",
)
CODING_SUITES = frozenset({"coder", "debugbench", "livecodebench", "usaco"})
EXCLUDED_SUITES = frozenset({"vl", "speed_test"})
STRATA = ("coding", "research_general")
GO_UPLIFT = 0.03

_PIECE = re.compile(r"\s*(?:[A-Za-z]{1,4}|\d{1,3}|[^\sA-Za-z\d])|\s+")


def tokenize(text: str) -> list[str]:
    """Deterministic, lossless subword split (a proxy for BPE)."""
    return _PIECE.findall(text)


# --------------------------------------------------------------------- drafters


class Drafter:
    """History-only drafter: push() every committed token, draft() on demand."""

    k = 0

    def __init__(self) -> None:
        self.toks: list[str] = []

    def start(self, blocks: list[list[str]]) -> None:
        for block in blocks:
            for tok in block:
                self.push(tok)

    def push(self, tok: str) -> None:
        self.toks.append(tok)

    def draft(self, limit: int) -> list[str]:
        return []


class NoDraft(Drafter):
    pass


class NgramDrafter(Drafter):
    """Prompt lookup: copy what followed the latest earlier occurrence of the last n."""

    def __init__(self, n: int, k: int) -> None:
        super().__init__()
        self.n, self.k = n, k
        self.index: dict[tuple[str, ...], int] = {}

    def push(self, tok: str) -> None:
        # Index the n-gram that ended at the previous token (never the live suffix).
        if len(self.toks) >= self.n:
            self.index[tuple(self.toks[-self.n :])] = len(self.toks)
        self.toks.append(tok)

    def draft(self, limit: int) -> list[str]:
        if len(self.toks) < self.n:
            return []
        at = self.index.get(tuple(self.toks[-self.n :]))
        if at is None:
            return []
        return self.toks[at : at + min(self.k, limit)]


class SuffixAutomatonDrafter(Drafter):
    """Longest earlier-occurring suffix (first occurrence), min_match gate."""

    def __init__(self, k: int, min_match: int = 2) -> None:
        super().__init__()
        self.k, self.min_match = k, min_match
        self.next: list[dict[str, int]] = [{}]
        self.link = [-1]
        self.length = [0]
        self.first = [-1]
        self.last = 0

    def _state(self, nxt: dict[str, int], link: int, length: int, first: int) -> int:
        self.next.append(nxt)
        self.link.append(link)
        self.length.append(length)
        self.first.append(first)
        return len(self.length) - 1

    def push(self, tok: str) -> None:
        pos = len(self.toks)
        self.toks.append(tok)
        cur = self._state({}, 0, self.length[self.last] + 1, pos)
        p = self.last
        while p != -1 and tok not in self.next[p]:
            self.next[p][tok] = cur
            p = self.link[p]
        if p != -1:
            q = self.next[p][tok]
            if self.length[p] + 1 == self.length[q]:
                self.link[cur] = q
            else:
                clone = self._state(
                    dict(self.next[q]), self.link[q], self.length[p] + 1, self.first[q]
                )
                while p != -1 and self.next[p].get(tok) == q:
                    self.next[p][tok] = clone
                    p = self.link[p]
                self.link[q] = self.link[cur] = clone
        self.last = cur

    def draft(self, limit: int) -> list[str]:
        state = self.link[self.last]
        if state <= 0 or self.length[state] < self.min_match:
            return []
        at = self.first[state] + 1
        return self.toks[at : at + min(self.k, limit)]


class SpliceDrafter(Drafter):
    """Copy-span cursor over prompt/context blocks and the generated prefix.

    A confirmed cursor keeps extending (span_bonus). On a miss it re-aligns, first
    at or after the old cursor, and requires `floor` matching tokens to jump
    backwards. Draft length grows with the confirmed span length.
    """

    def __init__(self, k: int = 16, span_bonus: int = 4, floor: int = 3) -> None:
        super().__init__()
        self.k, self.span_bonus, self.floor = k, span_bonus, floor
        self.index: dict[tuple[str, str], list[int]] = {}
        self.cursor: int | None = None  # position predicted to be emitted next
        self.span = 0

    def push(self, tok: str) -> None:
        if self.cursor is not None:
            if self.cursor < len(self.toks) and self.toks[self.cursor] == tok:
                self.cursor += 1
                self.span += 1
            else:
                self.span = 0  # keep the position as the re-alignment floor
        self.toks.append(tok)
        if len(self.toks) >= 2:
            key = (self.toks[-2], self.toks[-1])
            self.index.setdefault(key, []).append(len(self.toks))

    def _backmatch(self, at: int, cap: int = 32) -> int:
        n, size = 0, len(self.toks)
        while n < cap and n < at and self.toks[at - 1 - n] == self.toks[size - 1 - n]:
            n += 1
        return n

    def _align(self) -> tuple[int, int] | None:
        size = len(self.toks)
        if size < 3:
            return None
        hits = self.index.get((self.toks[-2], self.toks[-1]), [])
        end = bisect_left(hits, size)  # drop the live suffix itself
        cands = set(hits[max(0, end - 8) : end])
        old = self.cursor
        if old is not None:
            lo = bisect_left(hits, old, 0, end)
            cands.update(hits[lo : min(end, lo + 4)])
        best: tuple[int, int, int] | None = None
        for at in cands:
            matched = self._backmatch(at)
            if old is not None and at < old and matched < self.floor:
                continue
            forward = old is None or at >= old
            rank = (matched, int(forward), at)
            if best is None or rank > best:
                best = rank
        if old is not None and self.span and old < size:
            ext = (self._backmatch(old) + self.span_bonus, 1, old)
            if best is None or ext > best:
                best = ext
        return None if best is None else (best[2], best[0])

    def draft(self, limit: int) -> list[str]:
        found = self._align()
        if found is None:
            return []
        at, score = found
        if at != self.cursor:
            self.cursor, self.span = at, 0
        width = min(self.k, limit, max(2, 2 * score))
        return self.toks[at : at + width]


# Per-round drafter CPU overhead (ms). The ngram/suffix figures are of the order
# measured for the C++ suffix-v5 unit test (<1 us); splice is deliberately dearer.
ARMS: dict[str, tuple] = {
    "no_draft": (NoDraft, 0.0),
    "ngram_n2_k4": (lambda: NgramDrafter(2, 4), 0.005),
    "ngram_n3_k8": (lambda: NgramDrafter(3, 8), 0.005),
    "ngram_n4_k8": (lambda: NgramDrafter(4, 8), 0.005),
    "ngram_n6_k16": (lambda: NgramDrafter(6, 16), 0.005),
    "suffix_automaton_k16": (lambda: SuffixAutomatonDrafter(16), 0.001),
    "splice_k16": (lambda: SpliceDrafter(16), 0.05),
}


@dataclass(frozen=True)
class CostModel:
    """round_ms = base_ms + per_draft_token_ms * drafted + drafter_overhead_ms."""

    base_ms: float = 42.58
    per_draft_token_ms: float = 6.30

    def round_ms(self, drafted: int, overhead_ms: float) -> float:
        return self.base_ms + self.per_draft_token_ms * drafted + overhead_ms


def fit_cost_model(receipt: dict) -> CostModel:
    """base from the no-draft arm; per-draft-token pooled over the copy arms."""
    arms = receipt["arms"]
    base = arms["none"]["net_predicted_ms"] / arms["none"]["net_predicted_tokens"]
    extra_ms = drafted = 0.0
    for name in ("ngram-simple", "suffix-v5"):
        arm = arms[name]
        rounds = arm["net_predicted_tokens"] - arm["total_draft_accepted"]
        extra_ms += arm["net_predicted_ms"] - rounds * base
        drafted += arm["total_draft_n"]
    return CostModel(round(base, 4), round(extra_ms / drafted, 4))


# ----------------------------------------------------------------------- replay


@dataclass
class ArmResult:
    tokens: int = 0
    wall_ms: float = 0.0
    rounds: int = 0
    drafted_rounds: int = 0
    hit_rounds: int = 0
    drafted: int = 0
    accepted: int = 0

    def add(self, other: "ArmResult") -> None:
        for key, value in asdict(other).items():
            setattr(self, key, getattr(self, key) + value)

    @property
    def tok_s(self) -> float:
        return 1000.0 * self.tokens / self.wall_ms if self.wall_ms else 0.0


def step(
    drafter: Drafter, target: list[str], pos: int, overhead: float, cost: CostModel
) -> ArmResult:
    """One verify pass: accept the matching draft prefix plus one target token."""
    draft = drafter.draft(len(target) - pos - 1)
    accepted = 0
    while accepted < len(draft) and draft[accepted] == target[pos + accepted]:
        accepted += 1
    return ArmResult(
        tokens=accepted + 1,
        wall_ms=cost.round_ms(len(draft), overhead),
        rounds=1,
        drafted_rounds=int(bool(draft)),
        hit_rounds=int(accepted > 0),
        drafted=len(draft),
        accepted=accepted,
    )


def replay(arm: str, blocks: list[list[str]], target: list[str], cost: CostModel) -> ArmResult:
    factory, overhead = ARMS[arm]
    drafter = factory()
    drafter.start(blocks)
    total, pos = ArmResult(), 0
    while pos < len(target):
        one = step(drafter, target, pos, overhead, cost)
        total.add(one)
        for tok in target[pos : pos + one.tokens]:
            drafter.push(tok)
        pos += one.tokens
    return total


# ----------------------------------------------------------------------- bandit


class CostAwareUCB:
    """UCB1 over arms; reward is committed tok/s relative to the no-draft rate."""

    def __init__(self, arms: list[str], base_tok_s: float, c: float = 0.5, seed: int = 0):
        self.arms = list(arms)
        self.base, self.c = base_tok_s, c
        self.tokens = dict.fromkeys(arms, 0.0)
        self.seconds = dict.fromkeys(arms, 0.0)
        self.count = dict.fromkeys(arms, 0)
        self.total = 0
        self.rng = random.Random(seed)
        self.tiebreak = {a: self.rng.random() for a in arms}

    def mean(self, arm: str) -> float:
        # tokens/seconds (not mean of ratios) so long and short pulls weigh by time
        return self.tokens[arm] / self.seconds[arm] / self.base if self.seconds[arm] else 0.0

    def select(self) -> str:
        def index(arm: str) -> tuple[float, float]:
            if not self.count[arm]:
                return math.inf, self.tiebreak[arm]  # optimistic: unseen arm
            bonus = self.c * math.sqrt(math.log(self.total) / self.count[arm])
            return self.mean(arm) + bonus, self.tiebreak[arm]

        return max(self.arms, key=index)

    def update(self, arm: str, tokens: float, seconds: float) -> None:
        self.tokens[arm] += tokens
        self.seconds[arm] += seconds
        self.count[arm] += 1
        self.total += 1


def best_fixed_arm(table: list[dict[str, ArmResult]], arms: list[str]) -> str:
    return min(arms, key=lambda a: (sum(row[a].wall_ms for row in table), a))


def regret(
    table: list[dict[str, ArmResult]], choices: list[str], fixed: str
) -> dict[str, float]:
    """Wall-time regret. Tokens per request are arm-independent, so seconds compare."""
    spent = [row[c].wall_ms for row, c in zip(table, choices, strict=True)]
    oracle = [min(r.wall_ms for r in row.values()) for row in table]
    best = [row[fixed].wall_ms for row in table]
    n = max(1, len(table))
    vs_oracle = (sum(spent) - sum(oracle)) / 1000.0
    vs_fixed = (sum(spent) - sum(best)) / 1000.0
    return {
        "cumulative_regret_vs_oracle_s": vs_oracle,
        "per_step_regret_vs_oracle_s": vs_oracle / n,
        "cumulative_regret_vs_best_fixed_s": vs_fixed,
        "per_step_regret_vs_best_fixed_s": vs_fixed / n,
    }


def run_bandit(
    table: list[dict[str, ArmResult]],
    arms: list[str],
    cost: CostModel,
    seed: int = 0,
    c: float = 0.5,
    switch_ms: float = 0.0,
) -> dict:
    """Request-level selection (what a per-request speculative.type would do)."""
    ucb = CostAwareUCB(arms, 1000.0 / cost.base_ms, c=c, seed=seed)
    choices: list[str] = []
    tokens = wall = 0.0
    switches = 0
    for row in table:
        arm = ucb.select()
        switched = bool(choices) and choices[-1] != arm
        switches += switched
        spent = row[arm].wall_ms + (switch_ms if switched else 0.0)
        ucb.update(arm, row[arm].tokens, spent / 1000.0)
        choices.append(arm)
        tokens += row[arm].tokens
        wall += spent
    fixed = best_fixed_arm(table, arms)
    fixed_wall = sum(row[fixed].wall_ms for row in table)
    base_wall = sum(row["no_draft"].wall_ms for row in table)
    return {
        "tok_s": 1000.0 * tokens / wall,
        "speedup_vs_no_draft": base_wall / wall,
        "uplift_vs_best_fixed": fixed_wall / wall - 1.0,
        "best_fixed_arm": fixed,
        "switches": switches,
        "pulls": {a: choices.count(a) for a in arms},
        **regret(table, choices, fixed),
    }


def run_round_bandit(
    traces: list[dict], cost: CostModel, seed: int = 0, c: float = 0.5
) -> ArmResult:
    """Per-verify-round selection (needs server support that does not exist today)."""
    ucb = CostAwareUCB(list(ARMS), 1000.0 / cost.base_ms, c=c, seed=seed)
    total = ArmResult()
    for trace in traces:
        drafters = {name: factory() for name, (factory, _) in ARMS.items()}
        for drafter in drafters.values():
            drafter.start(trace["blocks"])
        target, pos = trace["target"], 0
        while pos < len(target):
            arm = ucb.select()
            one = step(drafters[arm], target, pos, ARMS[arm][1], cost)
            ucb.update(arm, one.tokens, one.wall_ms / 1000.0)
            total.add(one)
            for tok in target[pos : pos + one.tokens]:
                for drafter in drafters.values():
                    drafter.push(tok)
            pos += one.tokens
    return total


def gate_verdict(
    uplift_vs_best_fixed: float,
    speedup_vs_no_draft: float,
    best_fixed: str,
    threshold: float = GO_UPLIFT,
) -> dict:
    go = uplift_vs_best_fixed >= threshold and speedup_vs_no_draft > 1.0
    return {
        "verdict": "GO" if go else "DROP",
        "rule": f"GO iff UCB uplift vs best fixed >= {threshold:+.0%} and speedup > 1.0x",
        "uplift_vs_best_fixed": uplift_vs_best_fixed,
        "speedup_vs_no_draft": speedup_vs_no_draft,
        "winning_fixed_drafter": best_fixed,
    }


# ----------------------------------------------------------------------- traces


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_trace(trace_id: str, suite: str, prompt: str, response: str) -> dict:
    return {
        "id": trace_id,
        "suite": suite,
        "stratum": "coding" if suite in CODING_SUITES else "research_general",
        "blocks": [tokenize(prompt)],
        "target": tokenize(response),
        "response_chars": len(response),
    }


def load_primary(root: Path) -> tuple[list[dict], list[dict]]:
    traces, sources = [], []
    for rel in PRIMARY_FILES:
        path = root / rel
        data = json.loads(path.read_text())
        found, ratios = [], []
        for suite, questions in sorted(data["results"].items()):
            if suite in EXCLUDED_SUITES:
                continue
            for qid, row in sorted(questions.items()):
                if not (row.get("prompt") and row.get("response")):
                    continue
                trace = make_trace(f"{path.stem}:{suite}:{qid}", suite, row["prompt"], row["response"])
                found.append(trace)
                if row.get("completion_tokens"):
                    ratios.append(len(trace["target"]) / row["completion_tokens"])
        traces += found
        sources.append(
            {
                "path": rel,
                "sha256": sha256_file(path),
                "model_path": data.get("model_path"),
                "traces": count_strata(found),
                "proxy_over_reported_completion_tokens_median": (
                    round(statistics.median(ratios), 3) if ratios else None
                ),
            }
        )
    return traces, sources


def load_frontdoor(root: Path) -> tuple[list[dict], list[dict]]:
    """Frontdoor-role eval answers. Prompts (and some answers) are stored truncated."""
    traces, sources, seen = [], [], set()
    paths = sorted({p for g in FRONTDOOR_GLOBS for p in glob.glob(str(root / g), recursive=True)})
    for name in paths:
        path = Path(name)
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        rows = data.get("results") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            continue
        found = []
        for row in rows:
            suite = row.get("suite")
            if suite in EXCLUDED_SUITES:
                continue
            for role, res in (row.get("role_results") or {}).items():
                prompt, answer = row.get("prompt"), res.get("answer")
                if not role.startswith("frontdoor") or not prompt or len(answer or "") <= 200:
                    continue
                key = (prompt, answer)
                if key in seen:
                    continue
                seen.add(key)
                tid = f"{path.stem}:{suite}:{row.get('question_id')}:{role}"
                found.append(make_trace(tid, suite, prompt, answer))
        if found:
            traces += found
            sources.append(
                {
                    "path": str(path.relative_to(root)),
                    "sha256": sha256_file(path),
                    "traces": count_strata(found),
                }
            )
    return traces, sources


def count_strata(traces: list[dict]) -> dict[str, int]:
    return {s: sum(t["stratum"] == s for t in traces) for s in STRATA}


# --------------------------------------------------------------------- analysis


def arm_report(table: list[dict[str, ArmResult]]) -> dict:
    out = {}
    base_ms = sum(row["no_draft"].wall_ms for row in table)
    for arm in ARMS:
        total = ArmResult()
        for row in table:
            total.add(row[arm])
        out[arm] = {
            "mean_accept_len_per_drafted_round": total.accepted / max(1, total.drafted_rounds),
            "mean_committed_per_round": total.tokens / max(1, total.rounds),
            "hit_rate": total.hit_rounds / max(1, total.rounds),
            "draft_acceptance": total.accepted / max(1, total.drafted),
            "committed_tok_s": total.tok_s,
            "speedup_vs_no_draft": base_ms / total.wall_ms,
        }
    return out


def mixed_orders(traces: list[dict], seeds: int) -> dict[str, list[int]]:
    coding = [i for i, t in enumerate(traces) if t["stratum"] == "coding"]
    other = [i for i, t in enumerate(traces) if t["stratum"] != "coding"]
    woven: list[int] = []
    for i in range(max(len(coding), len(other))):
        woven += coding[i : i + 1] + other[i : i + 1]
    orders = {
        "coding_then_research": coding + other,
        "research_then_coding": other + coding,
        "interleaved": woven,
    }
    for seed in range(seeds):
        order = list(range(len(traces)))
        random.Random(seed).shuffle(order)
        orders[f"shuffle_seed{seed}"] = order
    return orders


def analyse(traces: list[dict], cost: CostModel, seeds: int, full: bool) -> dict:
    arms = list(ARMS)
    table = [{a: replay(a, t["blocks"], t["target"], cost) for a in arms} for t in traces]
    strata = {}
    for stratum in STRATA:
        rows = [r for r, t in zip(table, traces, strict=True) if t["stratum"] == stratum]
        if not rows:
            continue
        run = run_bandit(rows, arms, cost)
        strata[stratum] = {"traces": len(rows), "arms": arm_report(rows), "ucb_request_level": run}

    orders = mixed_orders(traces, seeds)
    runs = {
        name: run_bandit([table[i] for i in order], arms, cost, seed=n)
        for n, (name, order) in enumerate(orders.items())
    }
    uplifts = [r["uplift_vs_best_fixed"] for r in runs.values()]
    speedups = [r["speedup_vs_no_draft"] for r in runs.values()]
    fixed = best_fixed_arm(table, arms)
    fixed_ms = sum(r[fixed].wall_ms for r in table)
    oracle_ms = sum(min(x.wall_ms for x in r.values()) for r in table)
    result = {
        "traces": count_strata(traces),
        "response_proxy_tokens": sum(len(t["target"]) for t in traces),
        "strata": strata,
        "mixed": {
            "arms": arm_report(table),
            "best_fixed_arm": fixed,
            "hindsight_oracle_uplift_vs_best_fixed": fixed_ms / oracle_ms - 1.0,
            "ucb_order_sensitivity": {
                "orders": len(runs),
                "uplift_vs_best_fixed_mean": statistics.fmean(uplifts),
                "uplift_vs_best_fixed_min": min(uplifts),
                "uplift_vs_best_fixed_max": max(uplifts),
                "speedup_vs_no_draft_mean": statistics.fmean(speedups),
            },
            "ucb_named_orders": {k: v for k, v in runs.items() if not k.startswith("shuffle")},
        },
        "gate": gate_verdict(statistics.fmean(uplifts), statistics.fmean(speedups), fixed),
    }
    if not full:
        return result

    # Sensitivities: none of these feed the gate.
    mixed = [table[i] for i in orders["interleaved"]]
    result["sensitivity"] = {
        "exploration_c": {
            str(c): run_bandit(mixed, arms, cost, c=c)["uplift_vs_best_fixed"]
            for c in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
        },
        "switch_overhead_ms": {
            str(ms): run_bandit(mixed, arms, cost, switch_ms=ms)["uplift_vs_best_fixed"]
            for ms in (0.0, 5.0, 50.0, 500.0)
        },
        "stream_repeated_20x_uplift": run_bandit(mixed * 20, arms, cost)["uplift_vs_best_fixed"],
    }
    per_token = {}
    for scale in (0.25, 0.5, 2.0):
        alt = CostModel(cost.base_ms, cost.per_draft_token_ms * scale)
        sub = analyse(traces, alt, seeds=10, full=False)
        per_token[str(scale)] = sub["gate"]
    result["sensitivity"]["per_draft_token_cost_scale"] = per_token
    round_run = run_round_bandit([traces[i] for i in orders["interleaved"]], cost)
    result["sensitivity"]["ucb_per_round_informational"] = {
        "committed_tok_s": round_run.tok_s,
        "uplift_vs_best_fixed": fixed_ms / round_run.wall_ms - 1.0,
        "note": "not implementable via per-request speculative.type",
    }
    return result


def _round(value):
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_round(v) for v in value]
    return value


def build_receipt(root: Path, seeds: int) -> dict:
    cal_path = root / CALIBRATION
    cost = fit_cost_model(json.loads(cal_path.read_text()))
    primary, primary_sources = load_primary(root)
    frontdoor, frontdoor_sources = load_frontdoor(root)
    primary_result = analyse(primary, cost, seeds, full=True)
    frontdoor_result = analyse(frontdoor, cost, seeds, full=False)
    return _round(
        {
            "task_id": "SPEC-SPLICE-AND-BANDIT-OFFLINE-REPLAY-1",
            "schema": "epyc.spec_splice_bandit_offline_replay.v1",
            "evidence_class": "offline simulation; no inference, no GPU",
            "script_sha256": sha256_file(Path(__file__)),
            "verdict": primary_result["gate"],
            "frontdoor_sensitivity_verdict": frontdoor_result["gate"],
            "cost_model": {
                **asdict(cost),
                "drafter_overhead_ms": {a: o for a, (_, o) in ARMS.items()},
                "calibration_path": CALIBRATION,
                "calibration_sha256": sha256_file(cal_path),
                "calibration_scope": "Zen 5 48T Qwen4-35B-A3B Q8_0, 2-turn C++ edit",
            },
            "limitations": [
                "regex subword proxy, not model BPE",
                "retained benchmark/eval transcripts, not live frontdoor traffic",
                "single-turn traces: no multi-turn prior-turn context was found retained",
                "frontdoor cohort prompts are truncated at 200 chars and some answers truncated",
                "splice arm is a clean-room heuristic; MTP/DFlash arms not replayable",
                "wall-clock is modelled, not measured",
            ],
            "inspected_without_response_text": [
                "epyc-orchestrator/logs/progress/*.jsonl (sampled first 100 lines per file)",
                "epyc-orchestrator/logs/serving_calls/*.jsonl (sampled first 100 lines per file)",
                "epyc-orchestrator/logs/inference_tap*.jsonl (no such file)",
            ],
            "cohorts": {
                "primary_qwen36_benchmark": {"sources": primary_sources, **primary_result},
                "frontdoor_eval_sensitivity": {"sources": frontdoor_sources, **frontdoor_result},
            },
        }
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--order-seeds", type=int, default=50)
    args = ap.parse_args(argv)
    receipt = build_receipt(args.repo_root.resolve(), args.order_seeds)
    out = args.output or args.repo_root / DEFAULT_OUTPUT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print(json.dumps(receipt["verdict"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
