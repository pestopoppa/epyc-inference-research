"""Offline OCTA screen. No model loading, kernel dispatch or benchmark execution."""

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from itertools import product

if __package__:
    from scripts.benchmark.quant_loopchk import evaluate_reasoning_accuracy_guard
else:
    from quant_loopchk import evaluate_reasoning_accuracy_guard

ROOT = Path("/mnt/raid0/llm/views/epyc-root-main")
SCREEN = "OCTA-QWEN4-GFX90A-ZEN5-INF80-SCREEN-1"
RULING = "RULING-20270102-009"
BASELINES = ("Q4_K_M", "EXL3-4.00bpw")
MODES = ("plain", "calibrated-blk.40-MTP")
CELLS = tuple(
    f"{metric}/np={np}/{mode}/host-PLE"
    for metric, np, mode in product(("pp512", "tg128"), (1, 4), MODES)
)


class ProvenanceHoldError(RuntimeError):
    """No validated personal-use authorization."""

    verdict = "HOLD"


def verify_octa_provenance_gate(epyc_root=ROOT, personal_use_ruling=None):
    gate = Path(epyc_root).resolve() / "scripts/validate/octa_license_provenance_gate.py"
    cmd = [sys.executable, "-B", str(gate), "--json"]
    if personal_use_ruling is not None:
        if personal_use_ruling != RULING:
            raise ProvenanceHoldError("HOLD: unknown ruling")
        cmd.extend(["--personal-use-ruling", personal_use_ruling])
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            check=True,
            timeout=30,
            env={**os.environ, "HIP_VISIBLE_DEVICES": "-1"},
        )
        data = json.loads(proc.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise ProvenanceHoldError("HOLD: gate unavailable or invalid") from exc
    if (
        personal_use_ruling is None
        or not isinstance(data, dict)
        or "error" in data
        or data.get("screen") != SCREEN
        or data.get("verdict") != "CLEARED"
        or data.get("mode") != "personal-non-commercial"
        or data.get("ruling") != RULING
    ):
        raise ProvenanceHoldError("HOLD: validated personal-use ruling required")
    return data


def run_plan(epyc_root=ROOT, personal_use_ruling=None):
    return {
        "provenance": verify_octa_provenance_gate(epyc_root, personal_use_ruling),
        "schema": "epyc.octa.qwen4_inf80_screen.v1",
        "phase": "phase0_offline_prep",
        "gpu_touched": False,
        "queued_for": "v15.2",
        "requires_external_codec_fixtures": ["E8P12", "QTIP-2.5", "QTIP-3.0"],
        "speed_rule": "all cells positive in all three launches, median ratio >= 1.05",
        "capacity_rule": "greater measured context in all three launches",
        "gpu": {
            "device": "MI210",
            "arch": "gfx90a",
            "wave": 64,
            "dot": "sdot4",
            "variants": ["QTIP-2.5 16 KiB pair-LUT", "256 B Gaussian LDS", "S4_K SWAR"],
            "prefill_nt": 16,
            "hip_graphs": [False, True],
            "device_orders": [[0, 1], [1, 0]],
        },
        "cpu": "Cool-48T nodes 2+3 Zen 5 AVX-512 VNNI/BF16",
        "reference": "same-base Qwen4 Q8_0 full-vocab INF-80",
        "controls": BASELINES,
        "cells": CELLS,
        "paired_launches": 3,
        "order": "ABBA",
        "include_transforms": True,
        "ple": "host",
        "draft": "calibrated QTIP-2.5 blk.40",
    }


def _paired(rows):
    """A is control, B is candidate. Require a positive gain on every launch."""
    if len(rows) != 3:
        raise ValueError("expected three ABBA launches")
    ratios = []
    for row in rows:
        if len(row) != 4 or any(
            type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in row
        ):
            raise ValueError("invalid ABBA measurement")
        a, b, c, d = row
        ratio = (b + c) / (a + d)
        if not math.isfinite(ratio):
            raise ValueError("invalid paired ratio")
        ratios.append(ratio)
    return {"ratios": ratios, "median": statistics.median(ratios), "positive": min(ratios) > 1}


def evaluate_octa_screen_arm(
    *,
    oracle_max_abs_err,
    tol,
    kld,
    ref_records,
    cand_records,
    abba,
    capacity=None,
    personal_use_ruling=None,
    epyc_root=ROOT,
    reference,
    same_base,
    full_vocab,
):
    """Evaluate offline summaries. Capacity rows measure max supported context in tokens."""
    result = run_plan(epyc_root, personal_use_ruling)

    def finish(verdict, reason):
        return {**result, "verdict": verdict, "reason": reason}

    if not (
        type(tol) in (float, int)
        and type(oracle_max_abs_err) in (float, int)
        and math.isfinite(tol)
        and 0 <= oracle_max_abs_err <= tol
    ):
        return finish("FAIL-STOP", "oracle")
    if reference != "Q8_0" or same_base is not True or full_vocab is not True:
        return finish("FAIL-STOP", "invalid INF-80 reference")
    if type(kld) not in (int, float) or not 0 <= kld <= 0.05:
        return finish("FAIL-STOP", "KLD")
    result["kld_status"] = "PASS" if kld <= 0.03 else "REVIEW"
    for records in (ref_records, cand_records):
        if (
            not records
            or any(not isinstance(r, dict) for r in records)
            or len({str(r.get("id")) for r in records if r.get("id") is not None}) != len(records)
        ):
            return finish("FAIL-STOP", "missing or duplicate reasoning IDs")
    guard = evaluate_reasoning_accuracy_guard(ref_records, cand_records)
    result["reasoning"] = guard
    if guard["status"] not in ("PASS", "FLAG") or not guard["n_scored"] == len(ref_records) == len(
        cand_records
    ):
        return finish("FAIL-STOP", "reasoning")
    if guard["status"] == "FLAG" or kld > 0.03:
        return finish("REVIEW", "quality")
    comparisons = result["comparisons"] = {}
    try:
        for baseline in BASELINES:
            speeds = {cell: _paired(abba[baseline][cell]) for cell in CELLS}
            cap = _paired(capacity[baseline]) if capacity is not None else None
            speed_win = all(v["positive"] and v["median"] >= 1.05 for v in speeds.values())
            comparisons[baseline] = {
                "speed": speeds,
                "capacity": cap,
                "win": speed_win or bool(cap and cap["positive"]),
            }
    except (KeyError, TypeError, ValueError, OverflowError):
        return finish("STOP", "incomplete or invalid ABBA")
    if all(v["win"] for v in comparisons.values()):
        return finish("GO", "paired win against both controls")
    return finish("STOP", "insufficient paired gain")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--personal-use-ruling")
    args = parser.parse_args()
    try:
        print(json.dumps(run_plan(personal_use_ruling=args.personal_use_ruling), indent=2))
    except ProvenanceHoldError as exc:
        parser.exit(1, f"{exc}\n")
