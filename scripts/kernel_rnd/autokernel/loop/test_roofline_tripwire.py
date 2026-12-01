"""Unit tests for AK-ROOFLINE-TRIPWIRE-1 (pre-keep roofline-plausibility tripwire)."""
from __future__ import annotations

import pytest

from .. import roofline_tripwire as rt
from . import gates, keep_screen as ks


def _abba_positive_e2e(effect: float = 4.8) -> dict:
    return {
        "design": "ABBA",
        "same_run": True,
        "effect_pct": effect,
        "floor_pct": 1.0,
        "decisive": True,
    }


def test_loads_updated_1638_mi210_and_cpu_ceilings_from_census():
    ceilings = rt.load_census_ceilings()
    # 2026-11-25 operator update: MI210 ceiling is 1638 GB/s, superseding 1500.
    assert ceilings.gpu_mi210_gbps == pytest.approx(1638.0)
    assert ceilings.gpu_mi210_gbps > 1500.0
    assert ceilings.cpu_quarter_gbps == pytest.approx(129.0)
    assert ceilings.cpu_half_gbps == pytest.approx(259.8)
    assert ceilings.cpu_q0q2_72t_gbps == pytest.approx(387.0)
    assert ceilings.cpu_full_host_gbps == pytest.approx(520.0)
    meta = ceilings.to_metadata_dict()
    assert meta["e22_ddr5_5600_reference"]["full_host_96t_local_gbps"] == pytest.approx(539.3)
    assert meta["e22_ddr5_5600_reference"]["full_host_96t_interleaved_gbps"] == pytest.approx(485.9)


def test_fixture_pair_above_and_below_mi210_ceiling_hold_never_reject():
    below = gates.roofline_plausibility(
        lane="mi210",
        baseline_gbps=1071.0,
        speedup_ratio=1.1069,
    )
    assert below.status == rt.STATUS_PLAUSIBLE
    assert below.hold is False
    assert below.rejected is False
    assert below.requires_recheck == ()
    assert below.ceiling_gbps == pytest.approx(1638.0)
    assert below.achieved_gbps == pytest.approx(1071.0 * 1.1069)

    # Boundary between legacy 1500 and updated 1638: must be PLAUSIBLE under 1638.
    between_1500_and_1638 = gates.roofline_plausibility(
        lane="mi210",
        achieved_gbps=1550.0,
    )
    assert between_1500_and_1638.status == rt.STATUS_PLAUSIBLE
    assert between_1500_and_1638.hold is False

    above = gates.roofline_plausibility(
        lane="mi210",
        baseline_gbps=1071.0,
        speedup_ratio=1.60,
    )
    assert above.status == rt.STATUS_SUSPECT
    assert above.hold is True
    assert above.rejected is False
    assert above.requires_recheck == ("correctness", "residency")
    assert above.achieved_gbps == pytest.approx(1713.6)
    assert above.utilization_ratio > 1.0


def test_fixture_pair_cpu_quarter_half_and_full_host_ceilings():
    q_ok = gates.roofline_plausibility(
        lane="cpu-quarter-24t",
        baseline_gbps=102.5,
        speedup_ratio=1.021,
    )
    assert q_ok.status == rt.STATUS_PLAUSIBLE
    assert q_ok.ceiling_gbps == pytest.approx(129.0)

    q_sus = gates.roofline_plausibility(
        lane="cpu-quarter-24t",
        baseline_gbps=102.5,
        speedup_ratio=1.35,
    )
    assert q_sus.status == rt.STATUS_SUSPECT
    assert q_sus.hold is True
    assert q_sus.rejected is False
    assert q_sus.requires_recheck == ("correctness", "residency")

    half_sus = gates.roofline_plausibility(lane="half-48t", achieved_gbps=280.0)
    assert half_sus.status == rt.STATUS_SUSPECT
    assert half_sus.ceiling_gbps == pytest.approx(259.8)
    assert half_sus.hold is True and half_sus.rejected is False

    full_ok = gates.roofline_plausibility(lane="full-host", achieved_gbps=485.9)
    assert full_ok.status == rt.STATUS_PLAUSIBLE
    assert full_ok.ceiling_gbps == pytest.approx(520.0)

    full_sus = gates.roofline_plausibility(lane="full-host", achieved_gbps=540.0)
    assert full_sus.status == rt.STATUS_SUSPECT
    assert full_sus.hold is True and full_sus.rejected is False


def test_bytes_time_and_tok_s_derivations():
    # Real attn_q-w8 PW2 shape: ~66.85 MB in 54.43 us -> ~1228.2 GB/s (plausible).
    ok = gates.roofline_plausibility(
        lane="gpu",
        bytes_per_op=66_846_720,
        candidate_us=54.4272,
    )
    assert ok.status == rt.STATUS_PLAUSIBLE
    assert ok.derivation == "bytes_over_candidate_us"
    assert ok.achieved_gbps == pytest.approx(1228.1859, rel=1e-3)

    # Synthetic impossible latency: 66.85 MB in 35.0 us -> 1909.9 GB/s > 1638 -> SUSPECT.
    sus = gates.roofline_plausibility(
        lane="gpu",
        bytes_per_op=66_846_720,
        candidate_us=35.0,
    )
    assert sus.status == rt.STATUS_SUSPECT
    assert sus.hold is True and sus.rejected is False

    # Whole-step tok/s derivation (27B Q8_0: 27.02 GB active weights/step).
    step_ok = gates.roofline_plausibility(
        lane="mi210",
        active_bytes_per_step=27.02e9,
        candidate_tok_s=31.31,
        tokens_per_step=1.0,
    )
    assert step_ok.status == rt.STATUS_PLAUSIBLE
    assert step_ok.achieved_gbps == pytest.approx(845.9962, rel=1e-4)

    step_sus = gates.roofline_plausibility(
        lane="mi210",
        active_bytes_per_step=27.02e9,
        candidate_tok_s=65.0,
        tokens_per_step=1.0,
    )
    assert step_sus.status == rt.STATUS_SUSPECT
    assert step_sus.hold is True and step_sus.rejected is False


def test_non_bandwidth_op_is_not_applicable_zero_false_hold():
    res = gates.roofline_plausibility(lane="mi210", speedup_ratio=2.5)
    assert res.status == rt.STATUS_NOT_APPLICABLE
    assert res.hold is False
    assert res.rejected is False


def test_parity_op_lookup_uses_census_roofline_and_baseline():
    ok = gates.roofline_plausibility(
        op_name="verify dense Q8 GEMV/GEMM (q8mf6, V5I)",
        op_path="27b-df2-mi210",
        speedup_ratio=1.10,
    )
    assert ok.status == rt.STATUS_PLAUSIBLE
    assert ok.ceiling_gbps == pytest.approx(1638.0)
    assert ok.baseline_gbps == pytest.approx(1071.0)
    assert ok.achieved_gbps == pytest.approx(1178.1)

    sus = gates.roofline_plausibility(
        op_name="verify dense Q8 GEMV/GEMM (q8mf6, V5I)",
        op_path="27b-df2-mi210",
        speedup_ratio=1.60,
    )
    assert sus.status == rt.STATUS_SUSPECT
    assert sus.hold is True and sus.rejected is False


def test_gates_verdict_and_keep_screen_hold_suspect_never_reject():
    op = {"ratio": 1.60, "decisive": True}
    v_sus = gates.roofline_plausibility_verdict(
        lane="mi210",
        baseline_gbps=1071.0,
        speedup_ratio=1.60,
    )
    assert v_sus.gate == gates.ROOFLINE_PLAUSIBILITY_GATE
    assert v_sus.passed is False
    assert v_sus.reason == rt.STATUS_SUSPECT

    # Wired into keep_screen.op_keep_status: SUSPECT holds even if e2e looks positive,
    # and NEVER rejects (not OP_REFUTED_E2E, rejected=False).
    held = ks.op_keep_status(op, _abba_positive_e2e(6.0), roofline=v_sus)
    assert held["status"] == ks.OP_SUSPECT_ROOFLINE
    assert held["verdict"] == rt.STATUS_SUSPECT
    assert held["hold"] is True
    assert held["rejected"] is False
    assert held["requires_recheck"] == ["correctness", "residency"]

    # Once correctness + residency re-check passes, keep admission proceeds normally.
    released = ks.op_keep_status(op, _abba_positive_e2e(6.0), roofline=v_sus, recheck_passed=True)
    assert released["status"] == ks.OP_CONFIRMED_E2E

    # Plausible verdict allows normal confirmation.
    v_ok = gates.roofline_plausibility_verdict(
        lane="mi210",
        baseline_gbps=1071.0,
        speedup_ratio=1.10,
    )
    assert v_ok.passed is True
    confirmed = ks.op_keep_status({"ratio": 1.10, "decisive": True}, _abba_positive_e2e(4.0), roofline=v_ok)
    assert confirmed["status"] == ks.OP_CONFIRMED_E2E

    # Inline bandwidth fields on `op` also trigger pre-keep SUSPECT hold automatically.
    inline_op = {"ratio": 1.40, "decisive": True, "lane": "cpu-quarter-24t", "baseline_gbps": 102.5}
    inline_held = ks.op_keep_status(inline_op, _abba_positive_e2e(5.0))
    assert inline_held["status"] == ks.OP_SUSPECT_ROOFLINE
    assert inline_held["hold"] is True and inline_held["rejected"] is False

    # Planner queue helpers segregate roofline-held keeps from e2e-pending keeps.
    recs = [
        {"id": "sus-1", "op": inline_op},
        {"id": "ok-pending", "op": {"ratio": 1.10, "decisive": True, "lane": "mi210", "baseline_gbps": 1071.0}},
        {"id": "ok-confirmed", "op": {"ratio": 1.10, "decisive": True}, "e2e": _abba_positive_e2e(4.0)},
    ]
    assert ks.awaiting_roofline_recheck(recs) == ["sus-1"]
    assert ks.awaiting_e2e(recs) == ["ok-pending"]

    # Dedicated pre_keep_roofline_screen helper matches.
    scr = ks.pre_keep_roofline_screen(inline_op)
    assert scr["status"] == rt.STATUS_SUSPECT
    assert scr["hold"] is True and scr["rejected"] is False


def test_roofline_check_invariant_forbids_rejected_true():
    with pytest.raises(ValueError, match="never reject"):
        rt.RooflineCheck(
            status=rt.STATUS_SUSPECT,
            hold=True,
            rejected=True,
            requires_recheck=rt.SUSPECT_REQUIRED_RECHECKS,
            lane="mi210",
            ceiling_gbps=1638.0,
            ceiling_source="census.ceiling_gbps",
            achieved_gbps=1800.0,
            baseline_gbps=1071.0,
            speedup_ratio=1.68,
            utilization_ratio=1.0989,
            derivation="baseline_gbps_times_speedup",
            reason="invalid",
            census_sha256="0" * 64,
        )
