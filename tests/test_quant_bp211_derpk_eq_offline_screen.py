import json
from pathlib import Path

import numpy as np
import pytest

from scripts.analysis import quant_bp211_derpk_eq_screen as screen

RECEIPT = (Path(__file__).resolve().parents[1]
           / "data/quant_bp211_derpk_eq_screen_20270101/receipt.json")


@pytest.fixture(scope="module")
def result():
    return screen.screen()


def test_planes_align_and_round_trip_across_pages_and_odd_tail():
    count = 8 * screen.PAGE + 13
    codes = np.random.default_rng(42).integers(0, 16, count, dtype=np.uint8)
    codes[:16] = np.arange(16)
    scales = np.full((count + 31) // 32, 127, dtype=np.uint8)
    packed = screen.pack_expert(codes, scales)
    previous_end = 0
    for name, (offset, payload) in packed.regions.items():
        extent = packed.extent(name)
        assert extent.ctypes.data % 65536 == offset % 65536 == 0
        assert extent.size % 128 == 0
        assert offset >= previous_end
        assert np.all(extent[payload:] == 0)
        previous_end = offset + extent.size
    np.testing.assert_array_equal(packed.payload("scales"), scales)
    assert packed.payload("hi2")[1] == 0x55
    assert packed.payload("mid1")[0] == 0xCC
    assert packed.payload("fine1")[0] == 0xAA
    for bits, mask in ((2, 0xC), (3, 0xE), (4, 0xF)):
        recovered, traffic = screen.recover_expert(packed, bits)
        np.testing.assert_array_equal(recovered, codes & mask)
        assert traffic["h2d_bytes"] == screen.transfer_bytes(count, bits)
    values = screen.reconstruct(codes, scales, 4)
    assert np.signbit(values[8]) and values[8] == 0


def test_derpk_residency_recovery_and_exact_promotion():
    codes = np.arange(16, dtype=np.uint8)
    expert = screen.pack_expert(codes, [127])
    shelf = {"hi2", "scales"}
    low, fast = screen.recover_expert(expert, 2, shelf)
    np.testing.assert_array_equal(low, codes & 0xC)
    assert fast["h2d_bytes"] == 0
    _, balanced = screen.recover_expert(expert, 3, shelf)
    assert balanced["fetched"] == ("mid1",)
    partial = shelf | {"fine1"}
    exact, promoted = screen.recover_expert(expert, 2, partial, promote=True)
    np.testing.assert_array_equal(exact, codes)
    assert promoted["effective_bits"] == 4
    assert promoted["fetched"] == ("mid1",)
    assert promoted["h2d_bytes"] == 128
    assert set(promoted["resident_after"]) == set(expert.regions)
    _, warm = screen.recover_expert(expert, 4, promoted["resident_after"])
    assert warm["h2d_bytes"] == 0
    _, evicted = screen.recover_expert(expert, 4, shelf)
    assert evicted["fetched"] == ("mid1", "fine1")
    assert partial == {"hi2", "fine1", "scales"}


def test_quality_monotonic_on_held_out_fixture(result):
    scores = result["bp211_derpk"]["precision"]
    for key in ("mean_full_vocab_kl_nats", "mean_tv", "cvar_99", "high_margin_flips"):
        assert scores["4"][key] == 0
        assert scores["4"][key] <= scores["3"][key] <= scores["2"][key]
    assert scores["4"]["calibration_alpha"] == 1
    assert scores["2"]["high_margin_positions"] > 0
    assert scores["2"]["cvar_99_positions"] == 2


@pytest.mark.parametrize("live", [31, 32, 33, 63, 64, 65])
def test_max_precision_for_every_active_lane_sharing_materialization(live):
    assert screen.warp_precision([2] * live + [None]) == 2
    assert screen.warp_precision([2] * (live - 1) + [3, None]) == 3
    assert screen.warp_precision([2] * (live - 1) + [4, None]) == 4
    assert screen.warp_precision([None] * 64) is None


def test_pcie_gen4_strict_crossover():
    row = screen.roofline(65536, [2], h2d_gbps=16, launch_us=4.096, exposed_fraction=.5)
    assert row["saved_bytes"] == 16384
    assert row["break_even_saved_bytes"] == 131072
    assert row["exposed_saved_us_per_expert"] == pytest.approx(.512)
    assert row["min_cold_experts_for_strict_win"] == 9
    assert row["net_saved_us_one_expert"] < 0
    assert screen.roofline(65536, [2, 4])["saved_bytes"] == 0
    assert screen.roofline(65536, [None])["full_bytes"] == 0
    assert screen.roofline(65536, [2], exposed_fraction=0)["min_cold_experts_for_strict_win"] is None
    assert screen.roofline(32 * 1024 * 1024, [2])["min_cold_experts_for_strict_win"] == 1


def test_hadamard_and_eq_sliding_window():
    impulse = np.eye(256)[0]
    np.testing.assert_allclose(screen.hadamard(impulse), np.full(256, 1 / 16))
    values = np.random.default_rng(12).normal(size=(3, 256))
    rotated = screen.hadamard(values)
    np.testing.assert_allclose(screen.hadamard(rotated), values, atol=1e-14)
    windows = screen.eq_windows("1101011001" + "0110" + "1101")
    assert windows.tolist() == [0b1101_0110_0101_10, 0b0110_0101_1011_01]
    assert windows[0] & 1023 == windows[1] >> 4
    table = np.zeros_like(screen.eq_table())
    assert table.nbytes == 4096
    table[1023] = [1, 2, 4, 8]
    signed = np.array([(5 << 10) | 1023])
    np.testing.assert_array_equal(screen.eq_lookup(signed, table, 1), [[-1.25, .25, -.25, .25]])
    np.testing.assert_array_equal(screen.eq_lookup(signed, table, 4), [[-1.25, .75, -.5, .375]])


def test_trellis_fit_and_matched_frontier(result):
    lookup = np.arange(16, dtype=float)[:, None]
    fitted = screen.trellis_fit(np.array([2., 9., 7.]), lookup, 4, 2)
    assert fitted.tolist() == [2, 9, 7]
    comparison = result["magnitude_eq"]
    rows = comparison["frontier"]
    eq = [row for row in rows if row["codec"] == "Magnitude EQ"]
    assert len(rows) == 24
    assert [row["tier"] for row in eq] == list(range(1, 9))
    assert [row["table_lookups_per_output"] for row in eq] == [64] * 4 + [128] * 4
    assert all(row["lds_bytes_per_workgroup"] == 4096 for row in eq)
    assert all(row["positions"] == result["inputs"]["positions"] for row in rows)
    assert all(np.isfinite(row["mean_full_vocab_kl_nats"]) for row in rows)
    assert any(row["pareto_frontier"] for row in rows)
    for match in comparison["matched_tensor_budgets"]:
        for baseline in match["lowest_kl_baselines_under_budget"].values():
            if baseline is not None:
                assert baseline["modeled_tensor_bytes"] <= match["tensor_budget_bytes"]


def test_receipt_schema_and_m2_gate(result):
    receipt = json.loads(RECEIPT.read_text())
    assert receipt["schema"] == "quant_bp211_derpk_eq_offline_screen.v1"
    assert receipt["pcie_gen4_roofline"]["kind"] == "analytical"
    assert "synthetic" in receipt["inputs"]["quality"]
    assert receipt["bp211_derpk"]["exact_nibble_recovery"]
    assert receipt["m2_verdicts"] == result["m2_verdicts"] == {
        "bp211_derpk": "HOLD", "magnitude_eq": "HOLD",
    }
    assert len(receipt["magnitude_eq"]["matched_tensor_budgets"]) == 8
    for args, decision in [((False, True, False), "DROP"), ((True, True, True), "GO"),
                           ((True, False, True), "DROP"), ((True, True, False), "HOLD")]:
        invariants, useful, measured = args
        assert screen.m2_verdict(invariants_pass=invariants, useful_candidate=useful,
                                 matched_target_evidence=measured) == decision
