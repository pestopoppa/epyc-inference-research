"""Unit tests for KERNEL-GFX90A-KV-ROW-PAD-128B-1 Stage-1/Stage-2 gates, VRAM-slope guard, and receipt."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "gfx90a_kv_row_pad_128b.py"
_SPEC = importlib.util.spec_from_file_location("gfx90a_kv_row_pad_128b", _SCRIPT)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

MIB = _MOD.MIB
attention_gate = _MOD.attention_gate
eligible = _MOD.eligible
slope_result = _MOD.slope_result
union_ns = _MOD.union_ns


@pytest.mark.parametrize("cache_type,width,expected", [
    ("f16", 2048, True),
    ("F16", 4096, True),
    ("f16", 2047, False),
    ("f16", 4095, False),
    ("f16", 8192, False),
    ("q8_0", 2048, False),
    ("q8_0", 4096, False),
    ("q4_0", 2048, False),
    ("q4_0", 4096, False),
])
def test_row_width_eligibility(cache_type, width, expected):
    assert eligible(cache_type, width) is expected


@pytest.mark.parametrize("shares,expected", [
    ({32768: 0.15, 65536: 0.15}, True),
    ({32768: 0.14, 65536: 0.90}, False),
    ({32768: 0.90}, False),
    ({32768: 0.90, 65536: math.nan}, False),
    ({32768: 0.90, 65536: 1.01}, False),
])
def test_attention_share_gate(shares, expected):
    assert attention_gate(shares, 0.15) is expected


def test_overlapping_attention_intervals_count_wall_time_once():
    assert union_ns([(30, 40), (10, 25), (12, 14), (20, 28)]) == 28


@pytest.mark.parametrize("step,passes", [(0, True), (MIB // 64, True), (MIB // 8, False)])
def test_vram_slope_regression(step, passes):
    samples = [32 * MIB + turn * step for turn in range(21)]
    result = slope_result(samples)
    assert result["mib_per_turn"] == pytest.approx(step / MIB)
    assert result["pass"] is passes


def test_vram_peak_detects_pool_growth_even_with_zero_slope():
    samples = [32 * MIB] * 21
    samples[10] += 2 * MIB
    result = slope_result(samples)
    assert result["mib_per_turn"] == 0
    assert not result["pass"]


def test_vram_rejects_missing_turns():
    with pytest.raises(ValueError):
        slope_result([32 * MIB] * 20)


def test_committed_receipt_invariants():
    rec_path = Path(__file__).resolve().parents[1] / "data" / "2026-12-25" / "KERNEL-GFX90A-KV-ROW-PAD-128B-1-MI210.json"
    rec = json.loads(rec_path.read_text())
    assert rec["task_id"] == "KERNEL-GFX90A-KV-ROW-PAD-128B-1"
    assert rec["verdict"] == "NO_KEEP_KV_ROW_PAD_128B__PASS_35807_VRAM_SLOPE_GUARD"
    vram = rec["vram_slope_guard_35807"]
    assert vram["pass"] is True
    assert vram["mib_per_turn"] <= 0.05
    assert vram["peak_growth_mib"] <= 1.0
    assert vram["graph_exec_updates"] == 0
    ex = rec["exactness_and_vram"]
    assert ex["f16_56k_greedy_exact_match"] is True
    assert ex["f16_32k_kvu20_slot_fork_r1_exact"] is True
    assert ex["f16_32k_kvu20_slot_fork_r2_exact"] is True
    assert ex["q8_0_kv_untouched_exact"] is True
    abba = rec["stage2_thermal_controlled_abba"]
    assert abs(abba["depth_32k_hip0"]["decode_delta_pct"]) < 3.0
    assert abs(abba["depth_60k_hip1"]["decode_delta_pct"]) < 3.0
