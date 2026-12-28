#!/usr/bin/env python3
"""V141-MOE-EXPERT-GROUPING-CLEANROOM-1: MI210 (HIP gfx90a) + Cool-48T (CPU) ABBA benchmark & parity runner.

Clean-room: written from first principles against the MIT llama.cpp MUL_MAT_ID contract in this repo.
No code, kernels, assembly or fixtures from any external project are reused (see PROVENANCE).

Arms: A = GGML_MOE_EXPERT_GROUPING=0 (default, untouched path), B = GGML_MOE_EXPERT_GROUPING=1.
Design: <= 3 balanced ABBA blocks per (target, context, B) cell, contexts {0, 4096}, B in {1,2,3,4,8,16}.
Promotion gate (all must hold, else the lever stays default-OFF):
  * greedy (temp 0) output parity between arms on every target,
  * aggregate decode gain >= 3% with paired 95% CI lower bound > 0,
  * per-slot p99 decode latency regression <= 1% in every cell.
--dry-run executes the full plan/gate pipeline offline on deterministic synthetic samples (no binaries run).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shlex
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

LEVER = "GGML_MOE_EXPERT_GROUPING"
LEVER_DEFAULT = 0
TASK_ID = "V141-MOE-EXPERT-GROUPING-CLEANROOM-1"

PROVENANCE = {
    "task": TASK_ID,
    "license": "MIT (llama.cpp-derived repository code only)",
    "clean_room": True,
    "external_code_reuse": [],
    "external_sources_consulted": [],
    "firewall": "D1/MITNC-1.0: no code, assembly, kernels, fixtures or derivatives from llm.asm",
    "authored_from": [
        "ggml/src/ggml-cuda/ggml-cuda.cu ggml_cuda_mul_mat_id (MIT)",
        "src/llama-moe-topr.h (V141-MOE-TOPR precision-class contract)",
        "src/llama-batch.h needs_batch_threads (V141-TPOOL-NSEQ-GUARD)",
    ],
    "artifacts": [
        "ggml/src/ggml-cuda/moe-expert-group.cuh",
        "tests/test-v141-moe-expert-grouping-hip.cpp",
        "scripts/benchmark/v141_moe_expert_grouping_ab.py",
        "tests/test_v141_moe_expert_grouping_cleanroom.py",
    ],
}

BATCHES = (1, 2, 3, 4, 8, 16)
CONTEXTS = (0, 4096)
MAX_BLOCKS = 3
MIN_GAIN = 0.03
MAX_P99_REGRESSION = 0.01
MIN_ROWS, MAX_ROWS = 3, 16

TARGETS = {
    "mi210": {
        "desc": "MI210 gfx90a wave64 HIP",
        "env": {"HIP_VISIBLE_DEVICES": "0"},
        "prefix": [],
        "extra": ["-ngl", "999"],
    },
    "cool48t": {
        "desc": "Cool-48T EPYC CPU",
        "env": {"HIP_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": ""},
        "prefix": ["taskset", "-c", "0-47"],
        "extra": ["-ngl", "0", "-t", "48"],
    },
}

# ---------------------------------------------------------------------------------------------------------------
# Python mirror of moe-expert-group.cuh (used for offline invariant checks and expected-reuse reporting)
# ---------------------------------------------------------------------------------------------------------------


def eligible(n_rows: int, n_used: int, n_experts: int, contiguous: bool = True, type_supported: bool = True) -> bool:
    return MIN_ROWS <= n_rows <= MAX_ROWS and n_used >= 1 and n_experts >= 1 and contiguous and type_supported


def needs_batch_threads(n_seq_tokens_total: int, n_seqs_unq: int) -> bool:
    """Mirror of llama_ubatch::needs_batch_threads(); grouping must leave it unchanged."""
    return n_seq_tokens_total > n_seqs_unq


@dataclass
class Plan:
    n_rows: int
    n_used: int
    R: int = 0
    U: int = 0
    expert_ids: list[int] = field(default_factory=list)
    expert_class: list[int] = field(default_factory=list)
    expert_offsets: list[int] = field(default_factory=list)
    grouped_to_row: list[int] = field(default_factory=list)
    grouped_to_rank: list[int] = field(default_factory=list)
    row_rank_to_grouped: list[int] = field(default_factory=list)

    @property
    def worthwhile(self) -> bool:
        return self.U > 0 and self.R > self.U

    @property
    def reuse_ratio(self) -> float:
        return self.R / self.U if self.U else 0.0


def build_plan(ids: list[list[int]], n_experts: int, classes: list[list[int]] | None = None) -> Plan | None:
    """Stable expert-keyed bucketing; buckets keyed by (class, expert); None on out-of-range ids."""
    n_rows = len(ids)
    n_used = len(ids[0]) if ids else 0
    routes = []
    for r, row in enumerate(ids):
        for k, e in enumerate(row):
            if e < 0:
                continue
            if e >= n_experts:
                return None
            c = classes[r][k] if classes else 0
            routes.append(((c, e), r, k))
    routes.sort(key=lambda t: (t[0], t[1], t[2]))  # (class, expert) then (row, rank): stable
    p = Plan(n_rows=n_rows, n_used=n_used, R=len(routes))
    p.row_rank_to_grouped = [-1] * (n_rows * n_used)
    prev = None
    for g, (key, r, k) in enumerate(routes):
        if key != prev:
            p.expert_class.append(key[0])
            p.expert_ids.append(key[1])
            p.expert_offsets.append(g)
            prev = key
        p.grouped_to_row.append(r)
        p.grouped_to_rank.append(k)
        p.row_rank_to_grouped[r * n_used + k] = g
    p.U = len(p.expert_ids)
    p.expert_offsets.append(p.R)
    return p


def verify_plan(p: Plan, ids: list[list[int]]) -> bool:
    seen = set()
    for r, row in enumerate(ids):
        for k, e in enumerate(row):
            g = p.row_rank_to_grouped[r * p.n_used + k]
            if e < 0:
                if g != -1:
                    return False
                continue
            if not (0 <= g < p.R) or g in seen or p.grouped_to_row[g] != r or p.grouped_to_rank[g] != k:
                return False
            seen.add(g)
    if len(seen) != p.R or p.expert_offsets[0] != 0 or p.expert_offsets[-1] != p.R:
        return False
    for u in range(p.U):
        lo, hi = p.expert_offsets[u], p.expert_offsets[u + 1]
        if lo >= hi:
            return False
        if any(ids[p.grouped_to_row[g]][p.grouped_to_rank[g]] != p.expert_ids[u] for g in range(lo, hi)):
            return False
    return True


def should_group(ids: list[list[int]], n_experts: int) -> bool:
    if not ids or not eligible(len(ids), len(ids[0]), n_experts):
        return False
    p = build_plan(ids, n_experts)
    return p is not None and p.worthwhile


# ---------------------------------------------------------------------------------------------------------------
# ABBA schedule and promotion gate
# ---------------------------------------------------------------------------------------------------------------


def abba_schedule(n_blocks: int) -> list[tuple[int, str]]:
    if not 1 <= n_blocks <= MAX_BLOCKS:
        raise ValueError(f"n_blocks must be in [1, {MAX_BLOCKS}]")
    return [(b, arm) for b in range(n_blocks) for arm in ("A", "B", "B", "A")]


def cells(targets=tuple(TARGETS), contexts=CONTEXTS, batches=BATCHES):
    return [(t, c, b) for t in targets for c in contexts for b in batches]


# two-sided 95% Student-t critical values
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}


def t95(df: int) -> float:
    if df <= 0:
        return math.inf
    keys = sorted(_T95)
    for k in keys:
        if df <= k:
            return _T95[k]
    return 1.960


def paired_ci(deltas: list[float]) -> tuple[float, float, float]:
    n = len(deltas)
    if n == 0:
        return 0.0, -math.inf, math.inf
    m = statistics.fmean(deltas)
    if n == 1:
        return m, -math.inf, math.inf
    half = t95(n - 1) * statistics.stdev(deltas) / math.sqrt(n)
    return m, m - half, m + half


def p99(xs: list[float]) -> float:
    s = sorted(xs)
    if not s:
        return math.nan
    idx = max(0, math.ceil(0.99 * len(s)) - 1)
    return s[idx]


def block_pairs(samples: list[dict]) -> list[float]:
    """Per (cell, block): relative decode gain (mean B tok/s / mean A tok/s - 1); ABBA cancels linear drift."""
    by = {}
    for s in samples:
        by.setdefault((s["target"], s["ctx"], s["B"], s["block"]), {"A": [], "B": []})[s["arm"]].append(s["tps"])
    out = []
    for arms in by.values():
        if arms["A"] and arms["B"]:
            out.append(statistics.fmean(arms["B"]) / statistics.fmean(arms["A"]) - 1.0)
    return out


def p99_regressions(samples: list[dict]) -> dict[str, float]:
    by = {}
    for s in samples:
        key = f'{s["target"]}/ctx{s["ctx"]}/B{s["B"]}'
        by.setdefault(key, {"A": [], "B": []})[s["arm"]].extend(s["slot_ms"])
    return {k: (p99(v["B"]) / p99(v["A"]) - 1.0) for k, v in by.items() if v["A"] and v["B"]}


def gate(samples: list[dict], parity: dict[str, bool]) -> dict:
    deltas = block_pairs(samples)
    mean, lo, hi = paired_ci(deltas)
    regs = p99_regressions(samples)
    worst = max(regs.values()) if regs else math.inf
    parity_ok = bool(parity) and all(parity.values())
    reasons = []
    if not parity_ok:
        reasons.append("greedy parity mismatch")
    if mean < MIN_GAIN:
        reasons.append(f"aggregate gain {mean:.4f} < {MIN_GAIN}")
    if not lo > 0.0:
        reasons.append(f"paired 95% CI lower bound {lo:.4f} <= 0")
    if worst > MAX_P99_REGRESSION:
        reasons.append(f"per-slot p99 regression {worst:.4f} > {MAX_P99_REGRESSION}")
    promote = not reasons
    return {
        "lever": LEVER,
        "n_pairs": len(deltas),
        "gain_mean": mean,
        "ci95": [lo, hi],
        "p99_worst_regression": worst,
        "p99_regressions": regs,
        "parity": parity,
        "promote": promote,
        "lever_default": 1 if promote else LEVER_DEFAULT,
        "decision": "PROMOTE" if promote else "RETAIN_DEFAULT_OFF",
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------------------------------------------


def arm_env(arm: str, target: str) -> dict[str, str]:
    env = dict(TARGETS[target]["env"])
    env[LEVER] = "1" if arm == "B" else "0"
    return env


def bench_cmd(args, target: str, ctx: int, b: int) -> list[str]:
    t = TARGETS[target]
    return [*t["prefix"], args.bench_bin, "-m", args.model, "-c", str(ctx + args.n_gen + 64), "-npp", str(ctx),
            "-ntg", str(args.n_gen), "-npl", str(b), "-fa", "on", *t["extra"]]


def parity_cmd(args, target: str) -> list[str]:
    t = TARGETS[target]
    return [*t["prefix"], args.cli_bin, "-m", args.model, "-p", args.parity_prompt, "-n", str(args.parity_tokens),
            "--temp", "0", "--seed", "1", "-no-cnv", *t["extra"]]


_TG_RE = re.compile(r"^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|.*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*$")


def parse_batched_bench(text: str) -> float:
    """Return S_TG t/s from llama-batched-bench's markdown table (columns ... T_TG s | S_TG t/s | T s | S t/s)."""
    for line in text.splitlines():
        m = _TG_RE.match(line.strip())
        if m:
            return float(m.group(5))
    raise ValueError("no batched-bench result row")


def run(cmd: list[str], env_over: dict[str, str], timeout: int) -> str:
    env = {**os.environ, **env_over}
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, check=True)
    return res.stdout + res.stderr


def synthetic_sample(rng: random.Random, target: str, ctx: int, b: int, block: int, arm: str, idx: int) -> dict:
    base = (40.0 if target == "mi210" else 12.0) * b / (1.0 + ctx / 32768.0)
    drift = 1.0 - 0.002 * idx
    gain = 0.06 if (arm == "B" and MIN_ROWS <= b <= MAX_ROWS) else 0.0
    tps = base * (1.0 + gain) * drift * (1.0 + rng.gauss(0.0, 0.003))
    per_slot = 1000.0 * b / tps
    slot_ms = [per_slot * (1.0 + abs(rng.gauss(0.0, 0.002))) for _ in range(32)]
    return {"target": target, "ctx": ctx, "B": b, "block": block, "arm": arm, "tps": tps, "slot_ms": slot_ms}


def execute(args) -> dict:
    targets = tuple(args.targets)
    contexts = tuple(args.contexts)
    batches = tuple(args.batches)
    sched = abba_schedule(args.blocks)
    rng = random.Random(args.seed)
    samples: list[dict] = []
    parity: dict[str, bool] = {}
    plan = {"provenance": PROVENANCE, "schedule": sched, "cells": cells(targets, contexts, batches), "commands": []}

    for target in targets:
        if args.dry_run:
            parity[target] = True
        else:
            outs = [run(parity_cmd(args, target), arm_env(a, target), args.timeout) for a in ("A", "B")]
            parity[target] = outs[0].split("\n\n")[0] == outs[1].split("\n\n")[0]
        for idx_cell, (_, ctx, b) in enumerate(cells((target,), contexts, batches)):
            for i, (block, arm) in enumerate(sched):
                cmd = bench_cmd(args, target, ctx, b)
                plan["commands"].append({"env": arm_env(arm, target), "cmd": shlex.join(cmd)})
                if args.dry_run:
                    samples.append(synthetic_sample(rng, target, ctx, b, block, arm, idx_cell * len(sched) + i))
                    continue
                tps = parse_batched_bench(run(cmd, arm_env(arm, target), args.timeout))
                slot_ms = [1000.0 * b / tps]
                samples.append({"target": target, "ctx": ctx, "B": b, "block": block, "arm": arm,
                                "tps": tps, "slot_ms": slot_ms})

    result = gate(samples, parity)
    result["dry_run"] = bool(args.dry_run)
    result["provenance"] = PROVENANCE
    result["n_commands"] = len(plan["commands"])
    if args.out:
        Path(args.out).write_text(json.dumps({"result": result, "plan": plan, "samples": samples}, indent=1))
    return result


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="offline: synthetic samples, no binaries executed")
    ap.add_argument("--model", default="")
    ap.add_argument("--bench-bin", default="llama-batched-bench")
    ap.add_argument("--cli-bin", default="llama-cli")
    ap.add_argument("--targets", nargs="+", default=list(TARGETS), choices=list(TARGETS))
    ap.add_argument("--contexts", nargs="+", type=int, default=list(CONTEXTS))
    ap.add_argument("--batches", nargs="+", type=int, default=list(BATCHES))
    ap.add_argument("--blocks", type=int, default=MAX_BLOCKS)
    ap.add_argument("--n-gen", type=int, default=64)
    ap.add_argument("--parity-prompt", default="The capital of France is")
    ap.add_argument("--parity-tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=141)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if not 1 <= args.blocks <= MAX_BLOCKS:
        ap.error(f"--blocks must be in [1, {MAX_BLOCKS}]")
    if not args.dry_run and not args.model:
        ap.error("--model is required unless --dry-run")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    result = execute(args)
    print(json.dumps({k: v for k, v in result.items() if k != "provenance"}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
