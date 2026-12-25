"""Unit tests for EXL3-6 stage2_mfma zero-LDS DPP reg_fwht128_row mathematical equivalence & V3 receipt."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def ref_fwht128(x: np.ndarray) -> np.ndarray:
    """Reference 128-point unnormalized FWHT matching exl3.cu fwht128 stage order (64,32,16,8,4,2,1)."""
    v = np.array(x, dtype=np.float32, copy=True)
    for h in (64, 32, 16, 8, 4, 2, 1):
        v2 = v.reshape(-1, 2, h)
        a = v2[:, 0, :] + v2[:, 1, :]
        b = v2[:, 0, :] - v2[:, 1, :]
        v = np.stack([a, b], axis=1).reshape(128)
    return v


def reg_fwht128_row_sim(x: np.ndarray) -> np.ndarray:
    """Simulate 16-lane gfx90a DPP reg_fwht128_row over c[n=0..7][lm=0..15] where col = n*16 + lm."""
    # Shape (8, 16): n in 0..7 in-register per lane, lm in 0..15 across lanes
    c = np.array(x, dtype=np.float32, copy=True).reshape(8, 16)
    # Stages 64, 32, 16 in-register across n=0..7
    for h in (4, 2, 1):
        for n in range(8):
            if not (n & h):
                a = c[n] + c[n + h]
                b = c[n] - c[n + h]
                c[n] = a
                c[n + h] = b
    # Stages 8, 4, 2, 1 via 16-lane DPP xor16<H>
    lanes = np.arange(16)
    for h in (8, 4, 2, 1):
        sign = np.where((lanes & h) != 0, -1.0, 1.0).astype(np.float32)
        partner = c[:, lanes ^ h]
        c = sign * c + partner
    return c.reshape(128)


def test_reg_fwht128_row_matches_reference_exact():
    rng = np.random.default_rng(42)
    for _ in range(32):
        x = rng.standard_normal(128).astype(np.float32)
        got = reg_fwht128_row_sim(x)
        ref = ref_fwht128(x)
        np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-6)
        # Involution property: FWHT(FWHT(x)) / 128 == x
        inv = reg_fwht128_row_sim(got) / 128.0
        np.testing.assert_allclose(inv, x, rtol=1e-5, atol=1e-5)


def test_dpp_xor16_permutations_match_bitwise_xor():
    # Verify the exact AMD CDNA2 DPP control words used in exl3.cu xor16<H>
    lanes = list(range(16))
    # H=1: quad_perm [1,0,3,2]
    assert [((lane & ~3) | [1, 0, 3, 2][lane & 3]) for lane in lanes] == [lane ^ 1 for lane in lanes]
    # H=2: quad_perm [2,3,0,1]
    assert [((lane & ~3) | [2, 3, 0, 1][lane & 3]) for lane in lanes] == [lane ^ 2 for lane in lanes]
    # H=4: half_mirror (l^7) then quad_perm [3,2,1,0] (l^3) -> (l^7)^3 == l^4
    h_mirror = [((lane & ~7) | (7 - (lane & 7))) for lane in lanes]
    h_after = [((x & ~3) | (3 - (x & 3))) for x in h_mirror]
    assert h_after == [lane ^ 4 for lane in lanes]
    # H=8: row_ror:8 within 16-lane row -> (l - 8) % 16 == l ^ 8
    assert [((lane - 8) % 16) for lane in lanes] == [lane ^ 8 for lane in lanes]


def test_committed_v3_receipt_invariants():
    rec_path = Path(__file__).resolve().parents[1] / "data" / "2026-12-25" / "EXL3-6-STAGE2-MFMA-ZERO-LDS-FWHT128-MI210.json"
    rec = json.loads(rec_path.read_text())
    assert rec["verdict"] == "GO_POST_V14_EXPERIMENTAL"
    isa = rec["v1_occupancy_bug_vs_v3_fix"]
    assert isa["v3_all_20_kernels_max_scratch"] == 0
    assert isa["v3_all_20_kernels_max_vgpr_spill"] == 0
    assert isa["v3_all_20_kernels_max_sgpr_spill"] == 0
    assert isa["v3_all_20_kernels_min_occupancy"] == 4
    parity = rec["v3_greedy_parity_and_np4"]["greedy_parity"]
    assert all(parity.values()) and len(parity) == 3
    abba = rec["v3_thermal_controlled_abba"]
    for shape in ("pp256", "pp512", "pp2048", "pp4096"):
        assert abba[shape]["delta_pct"] > 1.0
        assert min(abba[shape]["B1"], abba[shape]["B2"]) > max(abba[shape]["A1"], abba[shape]["A2"])
    assert abs(abba["tg128"]["delta_pct"]) < 0.5
    prof = rec["v3_rocprofv3_pp512"]
    assert prof["dispatches_eliminated"] == 384
    assert math.isclose(prof["net_gpu_ms_saved"], 18.0, abs_tol=0.1)
