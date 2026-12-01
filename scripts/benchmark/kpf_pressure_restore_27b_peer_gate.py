#!/usr/bin/env python3
"""KPF-PRESSURE-RESTORE-27B-PEER-GATE: paired 27B pressure-restore replay with peer-cost gate.

Brief: handoffs/active/briefs/KPF-PRESSURE-RESTORE-27B-PEER-GATE.md
Lineage: artifacts/analysis/p15-idle-recovery-c22-20261128/{REPORT.md,functional_replay.py,compare_functional.py}

What this harness freezes BEFORE any native candidate output exists:
  * matched return/peer/idle/first/replace request bodies (token-ID prompts, sha256-pinned) for three controls:
      pressure            -- reconstructs native task 68297 (28,363-token return prefix behind a 168,953-token idle
                             slot in a 196,608-cell unified pool): baseline restore fails for capacity;
      no_pressure         -- same return body with a small idle body: restore must fit in both variants;
      draft_load_failure  -- pressure schedule plus an operator-bound draft state-read fault: candidate must keep both
                             blobs and fall back without losing the target state or the returning output;
  * both idle policies (eager idle-save on and off), baseline C22 (ce6fcbbde GPU store) vs candidate
    (ad4f4cae1 three-commit series mapped as libllama-server-impl.so), repeats for calibration;
  * thresholds and stop conditions (THRESHOLDS, sha256 recorded in every receipt).

Reducer: repeat-calibrated return prefix reuse and TTFT, independent return/peer grades, restore and victim-save
target/draft bytes and blocked time (``lb7p:`` load/save lines), peer TTFT and overlapping SSE gaps, and a scoped
CARRY / RETAIN / FUTILITY (or CUSTODY_INCOMPLETE) verdict.  Never changes serving defaults.

Modes:
  --dry-run             synthetic self-test + recorded CPU-fixture replay (functional-first/repeat.json.gz); exit 0.
  --plan                print the frozen live plan (bodies, arms, argv) without launching anything.
  --live                launch the MI210 replay; REFUSED unless WINDOW_CONFIRMED=1 and every binding resolves.
  --reduce RESULT.json  reduce an existing live/recorded result file.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from urllib import request as urlrequest

SCHEMA = "epyc.kpf_pressure_restore_27b_peer_gate.v1"
TASK_ID = "KPF-PRESSURE-RESTORE-27B-PEER-GATE"
P15_DIR = Path("/workspace/artifacts/analysis/p15-idle-recovery-c22-20261128")
RECORDED_RUNS = (P15_DIR / "functional-first.json.gz", P15_DIR / "functional-repeat.json.gz")

VARIANTS = ("baseline", "candidate")
CONTROLS = ("pressure", "no_pressure", "draft_load_failure")
EAGER = (False, True)

BINDINGS = {
    "model": "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf",
    "draft": "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf",
    "chat_template": "/mnt/raid0/llm/models/chat-templates/sha256/"
                     "1443ea9ab4bb0a2663b1002a5d4baad970e9f0b2f42ca4ec12b4683838284551.jinja",
    "baseline_store": "/mnt/raid0/llm/kernels/builds/gpu-20261126-ce6fcbbde-c22-composite",
    "baseline_store_sums_sha256": "a04da4395f920e844cd78dffb3050b5033048283291ffc472864b58f3ed21e26",
    "candidate_source_series": ["8de0f3f22", "7935166ff", "ad4f4cae1"],
    "candidate_impl": None,  # GPU libllama-server-impl.so built from ad4f4cae1 on the C22 GPU store: operator binds
    "draft_fault_env": None,  # e.g. {"LLAMA_TEST_FAIL_DRAFT_STATE_READ": "1"}: operator binds (no hook in C22 today)
    "placement": {"cpus": "184-191", "numactl": "membind=3", "HIP_VISIBLE_DEVICES": "0", "device": "MI210"},
}

# Native reconstruction (REPORT.md: task 68297, historical-census.json).
GEOMETRY = {
    "pressure": {"first": 28_620, "peer": 4_096, "idle": 168_953, "return_suffix": 2, "replace": 0},
    "no_pressure": {"first": 28_620, "peer": 4_096, "idle": 1_024, "return_suffix": 2, "replace": 0},
    "draft_load_failure": {"first": 28_620, "peer": 4_096, "idle": 168_953, "return_suffix": 2, "replace": 0},
}
LIVE_SERVER = {"np": 4, "ctx": 196_608, "cache_ram_mib": 65_536, "peer_n_predict": 512, "return_n_predict": 32,
               "repeats": 3, "seed": 33177, "health_timeout_s": 900, "request_timeout_s": 900}

# Frozen before native candidate outputs. Changing any value changes thresholds_sha256.
THRESHOLDS = {
    "carry_min_reuse_fraction": 0.90,         # candidate pressure return cache_n / first-body tokens
    "futility_max_reuse_gain_fraction": 0.05,  # candidate - baseline reuse fraction at or below => no effect
    "ttft_noise_floor": 0.10,                  # min relative TTFT noise band
    "ttft_noise_multiplier": 2.0,              # band = max(floor, mult * max same-variant relative spread)
    "peer_gap_noise_floor": 0.25,              # min relative peer p99 SSE gap band
    "peer_gap_noise_multiplier": 2.0,
    "peer_gap_abs_slack_ms": 5.0,
    "peer_ttft_noise_floor": 0.10,
    "no_pressure_ttft_max_ratio_over_band": 1.0,  # candidate/baseline no-pressure TTFT must stay within 1+band
    "min_repeats": 3,
    "stop_conditions": [
        "baseline pressure arm never shows a capacity restore failure in any repeat -> FUTILITY (exposure not reproduced)",
        "any return-token mismatch between paired variants -> RETAIN (return grade failure)",
        "server crash, missing lb7p custody or failed cleanup -> CUSTODY_INCOMPLETE",
    ],
}


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


THRESHOLDS_SHA256 = sha256_text(canon(THRESHOLDS))


# ------------------------------------------------------------------------------------------------ frozen bodies
def freeze_bodies(geometry: dict | None = None, scale: float = 1.0) -> dict:
    """Deterministic matched bodies per control. Return = first + suffix (full matching prefix, like task 68297)."""
    geometry = geometry or GEOMETRY
    out = {}
    for control, geo in geometry.items():
        n = {k: max(1, int(v * scale)) if v else 0 for k, v in geo.items()}
        first = [1100 + (i % 50_000) for i in range(n["first"])]
        bodies = {
            "first": first,
            "peer": [60_000 + (i % 40_000) for i in range(n["peer"])],
            "idle": [110_000 + (i % 30_000) for i in range(n["idle"])],
            "return": first + [5900 + i for i in range(n["return_suffix"])],
        }
        if n["replace"]:
            bodies["replace"] = first[: n["first"] * 41 // 100] + list(range(5200, 5220))
        out[control] = {"bodies": bodies,
                        "tokens": {k: len(v) for k, v in bodies.items()},
                        "sha256": {k: sha256_text(canon(v)) for k, v in bodies.items()}}
    return out


def body_manifest(frozen: dict) -> dict:
    return {c: {"tokens": v["tokens"], "sha256": v["sha256"]} for c, v in frozen.items()}


def arm_plan(repeats: int) -> list[dict]:
    """ABBA-ordered paired arms: repeat r visits (baseline, candidate) or reversed on odd r."""
    arms = []
    for rep in range(repeats):
        for control in CONTROLS:
            for eager in EAGER:
                order = VARIANTS if rep % 2 == 0 else tuple(reversed(VARIANTS))
                for variant in order:
                    arms.append({"repeat": rep, "control": control, "eager_idle": eager, "variant": variant,
                                 "name": f"r{rep}-{control}-{variant}-idle{int(eager)}"})
    return arms


# ------------------------------------------------------------------------------------------------ log parsing
LB7P_LOAD = re.compile(r"lb7p: load slot=(?P<slot>-?\d+) .*?found=(?P<found>\d+) n_tok=(?P<n_tok>-?\d+) "
                       r".*?bytes_tgt=(?P<bytes_tgt>\d+) tgt_us=(?P<tgt_us>-?\d+) .*?bytes_dft=(?P<bytes_dft>\d+) "
                       r"dft_us=(?P<dft_us>-?\d+) .*?total_us=(?P<total_us>-?\d+) ok=(?P<ok>\d)")
LB7P_SAVE = re.compile(r"lb7p: save slot=(?P<slot>-?\d+) n_tok=(?P<n_tok>-?\d+) .*?bytes_tgt=(?P<bytes_tgt>\d+) "
                       r"bytes_dft=(?P<bytes_dft>\d+) size_us=(?P<size_us>-?\d+) alloc_us=(?P<alloc_us>-?\d+) "
                       r"tgt_us=(?P<tgt_us>-?\d+) dft_us=(?P<dft_us>-?\d+) ok=(?P<ok>\d)")
LOG_COUNTS = {
    "purges": r"purging slot",
    "pressure_saves": r"idle pressure save:",
    "saved_before_purge": r"idle pressure save: .*saved = 1",
    "restore_retries": r"retrying prompt cache restore",
    "load_failures": r"failed to load prompt from cache",
    "capacity_restore_failures": r"failed to find \d+ available cells in kv cache",
    "eager_saves": r"saving idle slot to prompt cache",
}


def parse_server_log(text: str) -> dict:
    loads = [{k: int(v) for k, v in m.groupdict().items()} for m in LB7P_LOAD.finditer(text)]
    saves = [{k: int(v) for k, v in m.groupdict().items()} for m in LB7P_SAVE.finditer(text)]
    return {
        "forward_log_counts": {k: len(re.findall(p, text)) for k, p in LOG_COUNTS.items()},
        "pressure_save_ms": [float(v) for v in re.findall(r"idle pressure save: .*elapsed = ([\d.]+) ms", text)],
        "lb7p_loads": loads,
        "lb7p_saves": saves,
    }


def transfer_summary(loads: list[dict] | None, saves: list[dict] | None) -> dict:
    """Restore (load) and victim-save bytes/blocked time; None when custody lines are absent."""
    if loads is None and saves is None:
        return {"custody": "absent"}
    loads, saves = loads or [], saves or []
    ok_loads = [x for x in loads if x["ok"] == 1 and x.get("found", 1) == 1]
    ok_saves = [x for x in saves if x["ok"] == 1]
    pos = lambda v: max(v, 0)  # noqa: E731 - -1 marks "not attempted"
    return {
        "custody": "lb7p",
        "restore_attempts": len(loads),
        "restore_ok": len(ok_loads),
        "restore_target_bytes": sum(x["bytes_tgt"] for x in ok_loads),
        "restore_draft_bytes": sum(x["bytes_dft"] for x in ok_loads),
        "restore_blocked_ms": round(sum(pos(x["total_us"]) for x in loads) / 1000, 3),
        "victim_saves": len(saves),
        "victim_save_ok": len(ok_saves),
        "victim_save_target_bytes": sum(x["bytes_tgt"] for x in ok_saves),
        "victim_save_draft_bytes": sum(x["bytes_dft"] for x in ok_saves),
        "victim_save_blocked_ms": round(sum(pos(x["size_us"]) + pos(x["alloc_us"]) + pos(x["tgt_us"])
                                            + pos(x["dft_us"]) for x in saves) / 1000, 3),
    }


# ------------------------------------------------------------------------------------------------ per-arm metrics
def p99(values):
    return sorted(values)[math.ceil(len(values) * 0.99) - 1] if values else None


def peer_overlap_gaps(requests: dict) -> list[float]:
    start, end = requests["return_bounds_monotonic_ns"]
    events = requests["peer"]["events_monotonic_ns"]
    return [(b - a) / 1e6 for a, b in zip(events, events[1:]) if b >= start and a <= end]


def arm_metrics(arm: dict) -> dict:
    """Compact one arm (functional_replay receipt shape, optionally enriched with lb7p lines)."""
    if arm.get("error") or "requests" not in arm:
        return {"error": arm.get("error", "missing requests")}
    req = arm["requests"]
    ret, peer = req["return"], req["peer"]
    first_tokens = req["first"]["prompt_count"]
    gaps = peer_overlap_gaps(req)
    return {
        "cache_n": ret["timings"]["cache_n"],
        "prompt_n": ret["timings"]["prompt_n"],
        "reuse_fraction": ret["timings"]["cache_n"] / first_tokens if first_tokens else 0.0,
        "return_ttft_ms": ret["ttft_ms"],
        "return_tokens": ret["tokens"],
        "peer_tokens": peer["tokens"],
        "peer_ttft_ms": peer.get("ttft_ms"),
        "peer_overlap_gaps": len(gaps),
        "peer_gap_p99_ms": p99(gaps),
        "peer_gap_max_ms": max(gaps) if gaps else None,
        "events": arm.get("forward_log_counts", {}),
        "pressure_save_ms": arm.get("pressure_save_ms", []),
        "transfers": transfer_summary(arm.get("lb7p_loads"), arm.get("lb7p_saves")),
        "cleanup_ok": (arm.get("cleanup") or {}).get("pid_absent", True),
    }


def group_key(control, eager, variant):
    return f"{control}|idle{int(bool(eager))}|{variant}"


def normalize_arms(runs: list[dict], control_map: dict | None = None) -> dict:
    """Group arms across runs/repeats: key -> list of metric dicts. control_map maps fixture scenarios."""
    groups: dict[str, list] = {}
    for run_idx, run in enumerate(runs):
        for arm in run["arms"]:
            control = arm.get("control") or (control_map or {}).get(arm.get("scenario"), arm.get("scenario"))
            if arm.get("layout", "unified") != "unified" or control is None:
                continue
            if "ram_mib" in arm and arm["ram_mib"] == 0:
                continue
            key = group_key(control, arm["eager_idle"], arm["variant"])
            m = arm_metrics(arm)
            m["run"] = run_idx
            groups.setdefault(key, []).append(m)
    return groups


# ------------------------------------------------------------------------------------------------ calibration & verdict
def rel_spread(values: list[float]) -> float:
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return 0.0
    mid = median(vals)
    return (max(vals) - min(vals)) / mid if mid else 0.0


def med(values):
    vals = [v for v in values if v is not None]
    return median(vals) if vals else None


def calibrate(groups: dict, th: dict = THRESHOLDS) -> dict:
    """Same-variant repeat spreads -> noise bands (frozen formula; data only sets the band width)."""
    groups = {k: [m for m in g if "error" not in m] for k, g in groups.items()}
    ttft_sp = [rel_spread([m["return_ttft_ms"] for m in g]) for g in groups.values()]
    gap_sp = [rel_spread([m["peer_gap_p99_ms"] for m in g]) for g in groups.values()]
    pttft_sp = [rel_spread([m["peer_ttft_ms"] for m in g]) for g in groups.values()]
    reps = min((len(g) for g in groups.values()), default=0)
    return {
        "repeats_min": reps,
        "ttft_band": max(th["ttft_noise_floor"], th["ttft_noise_multiplier"] * max(ttft_sp, default=0.0)),
        "peer_gap_band": max(th["peer_gap_noise_floor"], th["peer_gap_noise_multiplier"] * max(gap_sp, default=0.0)),
        "peer_ttft_band": max(th["peer_ttft_noise_floor"], th["ttft_noise_multiplier"] * max(pttft_sp, default=0.0)),
    }


def compare_cell(base: list[dict], cand: list[dict], cal: dict, th: dict = THRESHOLDS) -> dict:
    """Paired comparison for one (control, eager) cell."""
    b_reuse, c_reuse = med([m["reuse_fraction"] for m in base]), med([m["reuse_fraction"] for m in cand])
    b_ttft, c_ttft = med([m["return_ttft_ms"] for m in base]), med([m["return_ttft_ms"] for m in cand])
    b_gap, c_gap = med([m["peer_gap_p99_ms"] for m in base]), med([m["peer_gap_p99_ms"] for m in cand])
    b_pt, c_pt = med([m["peer_ttft_ms"] for m in base]), med([m["peer_ttft_ms"] for m in cand])
    pairs = list(zip(base, cand))
    return_equal = all(b["return_tokens"] == c["return_tokens"] for b, c in pairs) if pairs else None
    peer_equal = sum(b["peer_tokens"] == c["peer_tokens"] for b, c in pairs)
    peer_self = [rel for rel in (base, cand) if len(rel) > 1]
    peer_self_differ = any(rel[0]["peer_tokens"] != r["peer_tokens"] for rel in peer_self for r in rel[1:])
    gap_limit = None if b_gap is None else b_gap * (1 + cal["peer_gap_band"]) + th["peer_gap_abs_slack_ms"]
    gap_ok = True if c_gap is None or gap_limit is None else c_gap <= gap_limit
    pt_ok = True if c_pt is None or b_pt is None else c_pt <= b_pt * (1 + cal["peer_ttft_band"])
    ttft_ratio = (c_ttft / b_ttft) if b_ttft and c_ttft is not None else None
    return {
        "n_pairs": len(pairs),
        "baseline_reuse_fraction": b_reuse, "candidate_reuse_fraction": c_reuse,
        "reuse_gain_fraction": None if b_reuse is None or c_reuse is None else c_reuse - b_reuse,
        "baseline_return_ttft_ms": b_ttft, "candidate_return_ttft_ms": c_ttft, "return_ttft_ratio": ttft_ratio,
        "ttft_improved_beyond_band": ttft_ratio is not None and ttft_ratio < 1 - cal["ttft_band"],
        "ttft_within_band": ttft_ratio is None or ttft_ratio <= 1 + cal["ttft_band"],
        "baseline_peer_gap_p99_ms": b_gap, "candidate_peer_gap_p99_ms": c_gap, "peer_gap_limit_ms": gap_limit,
        "peer_gap_ok": gap_ok,
        "baseline_peer_ttft_ms": b_pt, "candidate_peer_ttft_ms": c_pt, "peer_ttft_ok": pt_ok,
        "return_grade": "PASS" if return_equal else ("FAIL" if return_equal is False else "MISSING"),
        "peer_grade": ("PASS" if peer_equal == len(pairs) else
                       "UNRESOLVED_SELF_NONDETERMINISM" if peer_self_differ else "FAIL"),
        "peer_equal_pairs": peer_equal,
        "baseline_capacity_failures": sum(m["events"].get("capacity_restore_failures", 0) for m in base),
        "candidate_restore_retries": sum(m["events"].get("restore_retries", 0) for m in cand),
        "transfers": {"baseline": [m["transfers"] for m in base], "candidate": [m["transfers"] for m in cand]},
        "max_candidate_peer_gap_ms": max((m["peer_gap_max_ms"] or 0 for m in cand), default=None),
    }


def verdict(groups: dict, th: dict = THRESHOLDS, scope: str = "") -> dict:
    cal = calibrate(groups, th)
    cells, reasons, custody = {}, [], []
    for control in CONTROLS:
        for eager in EAGER:
            base = groups.get(group_key(control, eager, "baseline"), [])
            cand = groups.get(group_key(control, eager, "candidate"), [])
            name = f"{control}|idle{int(eager)}"
            if not base or not cand:
                custody.append(f"{name}: missing arms")
                continue
            errs = [m["error"] for m in base + cand if "error" in m]
            if errs:
                custody.append(f"{name}: arm errors {errs[:2]}")
                continue
            if not all(m["cleanup_ok"] for m in base + cand):
                custody.append(f"{name}: cleanup failed")
            if any(m["transfers"].get("custody") == "absent" for m in base + cand):
                custody.append(f"{name}: lb7p restore/save byte custody absent")
            cells[name] = compare_cell(base, cand, cal, th)

    pressure = [c for k, c in cells.items() if k.startswith("pressure|")]
    nopress = [c for k, c in cells.items() if k.startswith("no_pressure|")]
    draft = [c for k, c in cells.items() if k.startswith("draft_load_failure|")]
    hard_custody = [c for c in custody if "missing arms" in c or "arm errors" in c or "cleanup" in c]
    if cal["repeats_min"] < th["min_repeats"]:
        custody.append(f"repeats {cal['repeats_min']} < min_repeats {th['min_repeats']}")

    if pressure and all(c["baseline_capacity_failures"] == 0 for c in pressure):
        decision = "FUTILITY"
        reasons.append("baseline pressure arms never reproduced a capacity restore failure")
    elif pressure and all((c["reuse_gain_fraction"] or 0) <= th["futility_max_reuse_gain_fraction"] for c in pressure):
        decision = "FUTILITY"
        reasons.append("candidate shows no prefix-reuse gain under pressure")
    elif not pressure or hard_custody:
        decision = "CUSTODY_INCOMPLETE"
        reasons.extend(hard_custody or ["no pressure cells"])
    else:
        carry = True
        for c in pressure:
            if (c["candidate_reuse_fraction"] or 0) < th["carry_min_reuse_fraction"]:
                carry = False
                reasons.append("candidate pressure reuse below carry_min_reuse_fraction")
            if c["return_grade"] != "PASS":
                carry = False
                reasons.append("return grade failed under pressure")
            if not (c["peer_gap_ok"] and c["peer_ttft_ok"]):
                carry = False
                reasons.append("peer SSE gap/TTFT exceeds repeat-calibrated limit under pressure")
            if c["peer_grade"] == "FAIL":
                carry = False
                reasons.append("peer output differs beyond same-variant nondeterminism")
        for c in nopress:
            if not c["ttft_within_band"] or not c["peer_gap_ok"] or c["return_grade"] != "PASS":
                carry = False
                reasons.append("no-pressure control regressed")
        if not draft:
            carry = False
            reasons.append("draft-load-failure control not executed (fault binding absent)")
        for c in draft:
            if c["return_grade"] != "PASS":
                carry = False
                reasons.append("draft-load-failure control lost the returning output")
        if any("custody absent" in c for c in custody):
            carry = False
            reasons.append("restore/victim-save byte custody absent")
        decision = "CARRY" if carry else "RETAIN"
        if carry:
            reasons.append("pressure reuse recovered, peer within calibrated limits, controls clean")
    return {"decision": decision, "scope": scope, "reasons": sorted(set(reasons)), "custody_gaps": custody,
            "calibration": cal, "cells": cells, "thresholds_sha256": THRESHOLDS_SHA256}


# ------------------------------------------------------------------------------------------------ fixtures
def read_json(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def synthetic_arm(control, eager, variant, rep, *, reuse_ok=True, peer_gap_ms=20.0, cap_fail=True,
                  return_equal=True, first=380, lb7p=True):
    """Synthetic functional_replay-shaped arm for self-tests (no inference)."""
    cand = variant == "candidate"
    pressured = control != "no_pressure"
    cache_n = first if (not pressured or (cand and reuse_ok)) else 0
    ttft = 8.0 + rep * 0.2 if cache_n else 80.0 + rep * 0.5
    start = 1_000_000_000
    gap = peer_gap_ms if cand else 20.0
    events = [start + int(i * gap * 1e6) for i in range(40)]
    ret_tokens = list(range(12)) if (return_equal or not cand) else list(range(1, 13))
    arm = {
        "control": control, "eager_idle": eager, "variant": variant, "layout": "unified",
        "requests": {
            "first": {"prompt_count": first},
            "return": {"timings": {"cache_n": cache_n, "prompt_n": first + 2 - cache_n}, "ttft_ms": ttft,
                       "tokens": ret_tokens},
            "peer": {"tokens": list(range(100, 140)), "ttft_ms": 30.0 + rep * 0.1, "events_monotonic_ns": events},
            "return_bounds_monotonic_ns": [events[5], events[30]],
        },
        "forward_log_counts": {"capacity_restore_failures": int(pressured and cap_fail),
                               "restore_retries": int(cand and pressured)},
        "pressure_save_ms": [0.6] if cand and pressured else [],
        "cleanup": {"pid_absent": True},
    }
    if lb7p:
        arm["lb7p_loads"] = [{"slot": 0, "found": 1, "n_tok": first, "bytes_tgt": 1_154_085_244, "tgt_us": 900_000,
                              "bytes_dft": 80_000_000, "dft_us": 70_000, "total_us": 990_000,
                              "ok": int(bool(cache_n))}]
        arm["lb7p_saves"] = ([{"slot": 1, "n_tok": 168_953, "bytes_tgt": 6_800_000_000, "bytes_dft": 470_000_000,
                               "size_us": 100, "alloc_us": 2_000, "tgt_us": 4_000_000, "dft_us": 280_000, "ok": 1}]
                             if cand and pressured else [])
    return arm


def synthetic_runs(**kw) -> list[dict]:
    reps = kw.pop("repeats", 3)
    arms = [synthetic_arm(a["control"], a["eager_idle"], a["variant"], a["repeat"], **kw) for a in arm_plan(reps)]
    return [{"arms": arms}]


def self_test() -> dict:
    cases = {
        "carry": ({}, "CARRY"),
        "peer_regression": ({"peer_gap_ms": 60.0}, "RETAIN"),
        "no_reuse_gain": ({"reuse_ok": False}, "FUTILITY"),
        "exposure_not_reproduced": ({"cap_fail": False}, "FUTILITY"),
        "return_mismatch": ({"return_equal": False}, "RETAIN"),
        "missing_byte_custody": ({"lb7p": False}, "RETAIN"),
    }
    results = {}
    for name, (kw, expected) in cases.items():
        got = verdict(normalize_arms(synthetic_runs(**kw)), scope="synthetic")["decision"]
        results[name] = {"expected": expected, "got": got, "ok": got == expected}
    return results


FIXTURE_CONTROL_MAP = {"retry": "pressure", "purge": "pressure", "heldout_retry": "pressure"}


def recorded_fixture_reduction(paths=RECORDED_RUNS) -> dict:
    """Reduce the P15 CPU-fixture receipts (first + identical-harness repeat) through the same reducer."""
    present = [p for p in paths if p.exists()]
    if not present:
        return {"status": "ABSENT", "paths": [str(p) for p in paths]}
    runs = [read_json(p) for p in present]
    # The 15M CPU fixture covers the 'retry' pressure scenario only; no draft model, no lb7p lines.
    for run in runs:
        run["arms"] = [a for a in run["arms"] if a.get("scenario") == "retry" and a.get("ram_mib") == 64]
    out = verdict(normalize_arms(runs, FIXTURE_CONTROL_MAP),
                  scope="P15 C22 CPU fixture (Stories-15M, 1,024-cell pool, cores 24-27); NOT a 27B decision")
    out["status"] = "REDUCED"
    out["paths"] = [str(p) for p in present]
    out["sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in present}
    return out


# ------------------------------------------------------------------------------------------------ live (gated)
def live_preflight(bindings: dict, environ=None) -> list[str]:
    environ = os.environ if environ is None else environ
    problems = []
    if environ.get("WINDOW_CONFIRMED") != "1":
        problems.append("WINDOW_CONFIRMED=1 not set: live MI210 execution refused")
    for key in ("model", "draft", "chat_template", "baseline_store"):
        if not bindings.get(key) or not Path(bindings[key]).exists():
            problems.append(f"binding {key} missing: {bindings.get(key)}")
    impl = bindings.get("candidate_impl")
    if not impl or not Path(impl).is_file():
        problems.append("candidate_impl unbound: build ad4f4cae1 libllama-server-impl.so on the C22 GPU store first")
    if not bindings.get("draft_fault_env"):
        problems.append("draft_fault_env unbound: draft_load_failure control has no fault hook (would RETAIN)")
    return problems


def live_argv(bindings, port, eager, slot_dir):
    store = Path(bindings["baseline_store"])
    pl = bindings["placement"]
    return ["/usr/bin/numactl", f"--{pl['numactl']}", "--physcpubind=" + pl["cpus"], "--",
            str(store / "bin/llama-server"), "-m", bindings["model"], "--host", "127.0.0.1", "--port", str(port),
            "-np", str(LIVE_SERVER["np"]), "-c", str(LIVE_SERVER["ctx"]), "-t", "8", "-b", "512", "-ub", "512",
            "--flash-attn", "on", "--jinja", "-ctk", "q8_0", "-ctv", "q8_0", "--kv-unified", "--no-mmap",
            "-ngl", "all", "--cache-ram", str(LIVE_SERVER["cache_ram_mib"]), "--ctx-checkpoints", "32",
            "--chat-template-file", bindings["chat_template"],
            "--cache-idle-slots" if eager else "--no-cache-idle-slots",
            "-md", bindings["draft"], "-ngld", "99", "--spec-type", "draft-dflash", "--spec-draft-n-max", "7",
            "--device", "ROCm0", "--device-draft", "ROCm0", "--slot-save-path", str(slot_dir), "-lv", "4"]


def live_env(bindings, variant, control):
    store = Path(bindings["baseline_store"])
    env = dict(os.environ, HIP_VISIBLE_DEVICES=bindings["placement"]["HIP_VISIBLE_DEVICES"])
    lib = [str(store / "bin")]
    if variant == "candidate":
        lib.insert(0, str(Path(bindings["candidate_impl"]).parent))
    env["LD_LIBRARY_PATH"] = ":".join(lib + [env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    if control == "draft_load_failure":
        env.update(bindings["draft_fault_env"] or {})
    return env


def _post(url, body, timeout):
    return urlrequest.urlopen(urlrequest.Request(url, data=json.dumps(body).encode(),
                                                 headers={"Content-Type": "application/json"}), timeout=timeout)


def _completion(url, prompt, count, first_token=None):
    body = {"prompt": prompt, "n_predict": count, "cache_prompt": True, "temperature": 0, "seed": LIVE_SERVER["seed"],
            "stream": True, "ignore_eos": True, "return_tokens": True}
    start, events, tokens, result = time.monotonic_ns(), [], [], None
    with _post(url + "/completion", body, LIVE_SERVER["request_timeout_s"]) as resp:
        for line in resp:
            if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                row = json.loads(line.removeprefix(b"data: "))
                if row.get("stop"):
                    result = row
                if row.get("tokens"):
                    tokens.extend(row["tokens"])
                    events.append(time.monotonic_ns())
                    if first_token is not None:
                        first_token.set()
    if result is None:
        raise RuntimeError("missing terminal event")
    return {"prompt_count": len(prompt), "prompt_sha256": sha256_text(canon(prompt)), "timings": result["timings"],
            "tokens": tokens, "events_monotonic_ns": events, "client_start_monotonic_ns": start,
            "ttft_ms": (events[0] - start) / 1e6 if events else None, "slot": result.get("id_slot")}


def live_replay(url, bodies):
    out = {"first": _completion(url, bodies["first"], 1)}
    first_token = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        peer = pool.submit(_completion, url, bodies["peer"], LIVE_SERVER["peer_n_predict"], first_token)
        if not first_token.wait(LIVE_SERVER["request_timeout_s"]) or peer.done():
            raise RuntimeError("peer not generating at pressure checkpoint")
        out["idle"] = _completion(url, bodies["idle"], 1)
        start = time.monotonic_ns()
        out["return"] = _completion(url, bodies["return"], LIVE_SERVER["return_n_predict"])
        out["return_bounds_monotonic_ns"] = [start, time.monotonic_ns()]
        out["peer"] = peer.result()
    return out


def run_live(bindings, frozen, outdir: Path, repeats: int) -> dict:
    outdir.mkdir(parents=True, exist_ok=False)
    arms = []
    for arm in arm_plan(repeats):
        d = outdir / arm["name"]
        d.mkdir()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        argv = live_argv(bindings, port, arm["eager_idle"], d / "slots")
        (d / "slots").mkdir()
        log = (d / "server.log").open("w")
        proc = subprocess.Popen(argv, env=live_env(bindings, arm["variant"], arm["control"]), stdout=log,
                                stderr=subprocess.STDOUT)
        row = dict(arm, argv=argv, pid=proc.pid)
        try:
            deadline = time.time() + LIVE_SERVER["health_timeout_s"]
            while time.time() < deadline:
                try:
                    with urlrequest.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                        if json.load(r).get("status") == "ok":
                            break
                except OSError:
                    pass
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited rc={proc.returncode}")
                time.sleep(2)
            else:
                raise RuntimeError("health timeout")
            row["requests"] = live_replay(f"http://127.0.0.1:{port}", frozen[arm["control"]]["bodies"])
        except Exception as error:  # noqa: BLE001 - retained as explicit arm outcome
            row["error"] = repr(error)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=30)
            log.close()
            row["cleanup"] = {"returncode": proc.returncode, "pid_absent": not Path(f"/proc/{proc.pid}").exists()}
        row.update(parse_server_log((d / "server.log").read_text(errors="replace")))
        arms.append(row)
        (d / "receipt.json").write_text(json.dumps(row, indent=2) + "\n")
    result = {"schema": SCHEMA, "bindings": bindings, "bodies": body_manifest(frozen), "arms": arms,
              "thresholds": THRESHOLDS, "thresholds_sha256": THRESHOLDS_SHA256}
    (outdir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


# ------------------------------------------------------------------------------------------------ prep receipt
def prep_receipt(dry: dict) -> dict:
    frozen = freeze_bodies()
    plan = arm_plan(LIVE_SERVER["repeats"])
    return {
        "schema": SCHEMA, "task_id": TASK_ID, "status": "PREP_COMPLETE_LIVE_GATED",
        "brief_ref": "handoffs/active/briefs/KPF-PRESSURE-RESTORE-27B-PEER-GATE.md",
        "lineage": [str(P15_DIR / n) for n in ("REPORT.md", "functional_replay.py", "compare_functional.py",
                                                "c22-server-pressure-recovery.patch")],
        "harness": "scripts/benchmark/kpf_pressure_restore_27b_peer_gate.py",
        "tests": "tests/test_kpf_pressure_restore_27b_peer_gate.py",
        "execution_constraints": {"live_inference": False, "gpu": False, "llama_cpp_build": False,
                                  "live_gate": "WINDOW_CONFIRMED=1 + all bindings resolved"},
        "bindings": BINDINGS, "live_server": LIVE_SERVER,
        "frozen_bodies": body_manifest(frozen),
        "arm_plan": {"arms": len(plan), "controls": list(CONTROLS), "eager_idle": [False, True],
                     "variants": list(VARIANTS), "repeats": LIVE_SERVER["repeats"], "order": "ABBA per repeat"},
        "thresholds": THRESHOLDS, "thresholds_sha256": THRESHOLDS_SHA256,
        "verdict_space": ["CARRY", "RETAIN", "FUTILITY", "CUSTODY_INCOMPLETE"],
        "dry_run": dry,
        "live_blockers": live_preflight(BINDINGS, environ={}),
        "non_goals": ["no serving default / kernel / KV-RAM setting / signed C22 decision change"],
        "run_command": ("WINDOW_CONFIRMED=1 python3 scripts/benchmark/kpf_pressure_restore_27b_peer_gate.py --live "
                        "--candidate-impl <ad4f4cae1 GPU libllama-server-impl.so> --draft-fault-env K=V --out <dir>"),
    }


def run_dry() -> dict:
    st = self_test()
    rec = recorded_fixture_reduction()
    compact_rec = {k: rec.get(k) for k in ("status", "scope", "decision", "reasons", "custody_gaps", "calibration",
                                           "paths", "sha256")}
    if rec.get("cells"):
        compact_rec["cells"] = {k: {kk: v[kk] for kk in ("n_pairs", "baseline_reuse_fraction",
                                                         "candidate_reuse_fraction", "return_ttft_ratio",
                                                         "baseline_peer_gap_p99_ms", "candidate_peer_gap_p99_ms",
                                                         "peer_gap_limit_ms", "return_grade", "peer_grade")}
                                for k, v in rec["cells"].items()}
    return {"self_test": st, "self_test_ok": all(v["ok"] for v in st.values()), "recorded_fixture": compact_rec}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--reduce", type=Path)
    ap.add_argument("--emit", type=Path, help="write the prep receipt JSON (dry-run)")
    ap.add_argument("--candidate-impl")
    ap.add_argument("--draft-fault-env", action="append", default=[], help="KEY=VALUE for the draft fault control")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--repeats", type=int, default=LIVE_SERVER["repeats"])
    a = ap.parse_args(argv)

    bindings = dict(BINDINGS)
    if a.candidate_impl:
        bindings["candidate_impl"] = a.candidate_impl
    if a.draft_fault_env:
        bindings["draft_fault_env"] = dict(kv.split("=", 1) for kv in a.draft_fault_env)

    if a.dry_run:
        dry = run_dry()
        receipt = prep_receipt(dry)
        if a.emit:
            a.emit.write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({"self_test_ok": dry["self_test_ok"],
                          "recorded_fixture_decision": dry["recorded_fixture"].get("decision"),
                          "arms": receipt["arm_plan"]["arms"], "thresholds_sha256": THRESHOLDS_SHA256}, indent=2))
        return 0 if dry["self_test_ok"] else 1
    if a.plan:
        print(json.dumps({"bindings": bindings, "bodies": body_manifest(freeze_bodies()),
                          "arms": arm_plan(a.repeats), "argv_example": live_argv(bindings, 0, False, "<slots>"),
                          "blockers": live_preflight(bindings)}, indent=2))
        return 0
    if a.reduce:
        result = read_json(a.reduce)
        print(json.dumps(verdict(normalize_arms([result]), scope="Qwen3.8-27B-Q8_0+DF2 MI210 unified-KV "
                                                               "RAM64GiB eager on/off"), indent=2, default=str))
        return 0
    problems = live_preflight(bindings)
    if problems or not a.out:
        print(json.dumps({"refused": True, "problems": problems + ([] if a.out else ["--out required"])}, indent=2))
        return 3
    result = run_live(bindings, freeze_bodies(), a.out, a.repeats)
    v = verdict(normalize_arms([result]), scope="Qwen3.8-27B-Q8_0+DF2 MI210 unified-KV RAM64GiB eager on/off")
    (a.out / "VERDICT.json").write_text(json.dumps(v, indent=2, default=str) + "\n")
    print(v["decision"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
