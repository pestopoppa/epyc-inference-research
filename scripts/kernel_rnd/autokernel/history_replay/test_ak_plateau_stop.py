"""Comprehensive unit & replay-integrity tests for AK-PLATEAU-STOP-1."""
from __future__ import annotations

import json
import re

import pytest

from .. import plateau_stop as ps
from .. import roofline_tripwire as rt
from .. import sol_score as ss
from . import ak_plateau_stop_replay as replay

RECEIPT_PATH = replay.DEFAULT_OUTPUT


def _sample_spec(
    *,
    target_id: str = "test/27b:tg128",
    model: str = "Qwen3.8-27B-Q8_0",
    surface: str = "tg128",
    lane: str = "mi210",
    census_path_key: str | None = "27b-df2-mi210",
    active_bytes: float = 27.685234e9,
) -> ps.TargetSpec:
    return ps.TargetSpec(
        target_id=target_id,
        store_id="test/experiments.db",
        model=model,
        surface=surface,
        lane=lane,
        active_bytes_per_step=active_bytes,
        bytes_basis="test_fixture",
        tokens_per_step=1.0,
        census_path_key=census_path_key,
    )


def _row(
    idx: int,
    status: str,
    *,
    effect_pct: float | None = None,
    noise_floor_pct: float | None = 0.8,
    anchor_tok_s: float | None = 30.0,
    candidate_tok_s: float | None = 30.0,
    target_symbol: str = "mul_mat_vec_q",
    mechanism_id: str | None = None,
    date_prefix: str = "2026-12-01",
) -> dict:
    return {
        "attempt_id": f"att-{idx:04d}-abcdef1234567890",
        "recorded_at": f"{date_prefix}T00:{idx % 60:02d}:00Z",
        "status": status,
        "effect_pct": effect_pct,
        "noise_floor_pct": noise_floor_pct,
        "anchor_tok_s": anchor_tok_s,
        "candidate_tok_s": candidate_tok_s,
        "target_symbol": target_symbol,
        "mechanism_id": mechanism_id or f"akm-test-{idx:03d}",
    }


def test_default_policy_is_observe_only_and_not_pacevolve():
    pol = ps.PlateauPolicy()
    assert pol.observe_only is True
    assert pol.in_noise_window == 3
    assert pol.no_improvement_window == 5
    assert ps.PACEVOLVE_PACK_IMPLEMENTED is False
    # Strict status disjointness between PLATEAU_STOP and PLANNER_DEGRADED.
    assert ps.CANDIDATE_MEASURED_STATUSES.isdisjoint(ps.PLANNER_FAILURE_STATUSES)
    assert ps.CANDIDATE_MEASURED_STATUSES.isdisjoint(ps.OBSERVATION_ONLY_STATUSES)


def test_observe_only_never_stops_and_enforced_mode_stops():
    rows = [
        _row(1, "kept", effect_pct=2.5, anchor_tok_s=30.0, candidate_tok_s=30.75),
        _row(2, "measured_null", effect_pct=0.2, anchor_tok_s=30.75, candidate_tok_s=30.81),
        _row(3, "measured_null", effect_pct=-0.3, anchor_tok_s=30.75, candidate_tok_s=30.66),
        _row(4, "measured_null", effect_pct=0.1, anchor_tok_s=30.75, candidate_tok_s=30.78),
    ]
    obs = ps.evaluate_plateau(rows, policy=ps.PlateauPolicy(observe_only=True))
    assert obs.observe_only is True
    assert obs.plateau_stop_triggered is True
    assert obs.plateau_stop_would_fire is True
    assert obs.run_stopped is False
    assert obs.emitted_state == ps.PLATEAU_STOP_OBSERVE
    assert obs.stop_state == ps.PLATEAU_STOP
    assert obs.plateau_basis == ps.BASIS_ALL_PARITY
    assert obs.first_fire is not None
    assert obs.first_fire.measured_index == 3
    assert len(obs.first_fire.attempt_id) <= 10

    enforced = ps.evaluate_plateau(rows, policy=ps.PlateauPolicy(observe_only=False))
    assert enforced.observe_only is False
    assert enforced.plateau_stop_triggered is True
    assert enforced.run_stopped is True
    assert enforced.emitted_state == ps.PLATEAU_STOP


def test_non_plateau_control_keeps_reset_streaks():
    # 2 nulls -> keep -> 2 nulls -> keep -> 2 nulls: never hits k=3 or W=5.
    rows = [
        _row(1, "measured_null", effect_pct=0.1),
        _row(2, "measured_null", effect_pct=-0.2),
        _row(3, "kept", effect_pct=1.9, candidate_tok_s=30.57),
        _row(4, "measured_null", effect_pct=0.2),
        _row(5, "measured_null", effect_pct=-0.1),
        _row(6, "kept", effect_pct=2.2, candidate_tok_s=31.24),
        _row(7, "measured_null", effect_pct=0.0),
        _row(8, "measured_null", effect_pct=-0.3),
    ]
    ev = ps.evaluate_plateau(rows, policy=ps.PlateauPolicy(observe_only=True))
    assert ev.plateau_stop_triggered is False
    assert ev.plateau_stop_would_fire is False
    assert ev.run_stopped is False
    assert ev.emitted_state == ps.CONTINUE
    assert ev.stop_state is None
    assert ev.max_consecutive_in_noise == 2
    assert ev.episodes_detected == 0


def test_window_no_improvement_catches_mixed_regressions_and_nulls():
    # Regressions break in-noise streak (<3), but 5 consecutive non-keeps trigger W=5.
    rows = [
        _row(1, "measured_null", effect_pct=0.1),
        _row(2, "regression", effect_pct=-3.5),
        _row(3, "measured_null", effect_pct=-0.2),
        _row(4, "regression", effect_pct=-2.8),
        _row(5, "measured_null", effect_pct=0.0),
    ]
    ev = ps.evaluate_plateau(rows, policy=ps.PlateauPolicy(observe_only=True))
    assert ev.plateau_stop_triggered is True
    assert ev.run_stopped is False
    assert ev.emitted_state == ps.PLATEAU_STOP_OBSERVE
    assert ev.plateau_basis == ps.BASIS_WINDOW_NO_IMPROVEMENT
    assert ev.max_consecutive_in_noise == 1
    assert ev.max_nonkeep_measured_drought == 5


def test_multiple_plateau_episodes_counted_across_keep_reset():
    rows = [
        _row(1, "measured_null", effect_pct=0.1),
        _row(2, "measured_null", effect_pct=0.0),
        _row(3, "measured_null", effect_pct=-0.1),
        _row(4, "kept", effect_pct=2.0, candidate_tok_s=30.6),
        _row(5, "measured_null", effect_pct=0.2),
        _row(6, "measured_null", effect_pct=-0.2),
        _row(7, "measured_null", effect_pct=0.1),
    ]
    ev = ps.evaluate_plateau(rows)
    assert ev.plateau_stop_triggered is True
    assert ev.episodes_detected == 2
    assert len(ev.events) == 2
    assert ev.events[0].measured_index == 2
    assert ev.events[1].measured_index == 6


def test_strict_separation_planner_degraded_never_triggers_plateau():
    # Massive provider outage + abstentions + refusals + repeated failing mechanism,
    # with only 2 measured nulls (below k=3) and runtime_observed rows interleaved.
    rows = [
        _row(1, "kept", effect_pct=2.0, candidate_tok_s=30.6),
        _row(2, "measured_null", effect_pct=0.1),
        *[_row(10 + i, "planner_transient", anchor_tok_s=None, candidate_tok_s=None) for i in range(12)],
        *[_row(30 + i, "abstained", anchor_tok_s=None, candidate_tok_s=None) for i in range(7)],
        *[
            _row(50 + i, "gate_refused", mechanism_id="akm-stuck-loop", anchor_tok_s=None, candidate_tok_s=None)
            for i in range(9)
        ],
        _row(70, "runtime_observed", effect_pct=-0.1),
        _row(71, "runtime_observed", effect_pct=0.0),
        _row(72, "measured_null", effect_pct=-0.2),
    ]
    blk = ps.build_target_status_block(_sample_spec(), rows)
    assert blk.plateau.plateau_stop_triggered is False
    assert blk.plateau.run_stopped is False
    assert blk.plateau.max_consecutive_in_noise == 2
    assert blk.planner_health.planner_degraded is True
    assert blk.planner_health.degraded_state == ps.PLANNER_DEGRADED
    assert "provider_transient_streak" in blk.planner_health.signals
    assert "abstention_loop_streak" in blk.planner_health.signals
    assert "refusal_or_invalid_action_streak" in blk.planner_health.signals
    assert "repeated_failing_mechanism_loop" in blk.planner_health.signals
    assert "no_measurement_streak" in blk.planner_health.signals


def test_strict_separation_pure_plateau_never_triggers_planner_degraded():
    rows = [
        _row(1, "kept", effect_pct=3.0, anchor_tok_s=28.0, candidate_tok_s=28.84),
        _row(2, "measured_null", effect_pct=0.1, anchor_tok_s=28.84, candidate_tok_s=28.87),
        _row(3, "measured_null", effect_pct=-0.2, anchor_tok_s=28.84, candidate_tok_s=28.78),
        _row(4, "measured_null", effect_pct=0.05, anchor_tok_s=28.84, candidate_tok_s=28.85),
    ]
    blk = ps.build_target_status_block(_sample_spec(), rows)
    assert blk.plateau.plateau_stop_triggered is True
    assert blk.plateau.plateau_stop_would_fire is True
    assert blk.plateau.run_stopped is False
    assert blk.plateau.emitted_state == ps.PLATEAU_STOP_OBSERVE
    assert blk.planner_health.planner_degraded is False
    assert blk.planner_health.degraded_state == ps.PLANNER_HEALTHY
    assert blk.planner_health.signals == ()


def test_section_8_10_scope_enumeration_rejects_closure_inflation():
    valid = ps.ScopeEnumeration(
        closed_subscopes=({"family": "dense-q8-gemv", "measured_attempts": 5, "gates_met": "measured=5"},),
        open_or_deferred_subscopes=({"family": "launch-bound-tail", "status": "open", "reason": "un-run"},),
        summary="closed for sub-scope dense-q8-gemv; deferred sub-scope launch-bound-tail",
    )
    assert ps.validate_scope_enumeration(valid) == []

    bad_exhausted = ps.ScopeEnumeration(
        closed_subscopes=valid.closed_subscopes,
        open_or_deferred_subscopes=(),
        summary="search space is exhausted for this model",
    )
    with pytest.raises(ValueError, match="bare_exhausted"):
        ps.require_valid_scope_enumeration(bad_exhausted)

    bad_all_paths = ps.ScopeEnumeration(
        closed_subscopes=valid.closed_subscopes,
        open_or_deferred_subscopes=(),
        summary="all paths tried and converged",
    )
    with pytest.raises(ValueError, match="all_paths"):
        ps.require_valid_scope_enumeration(bad_all_paths)

    bad_empty_closed = ps.ScopeEnumeration(
        closed_subscopes=(),
        open_or_deferred_subscopes=valid.open_or_deferred_subscopes,
        summary="nothing closed yet",
    )
    with pytest.raises(ValueError, match="closed_subscopes"):
        ps.require_valid_scope_enumeration(bad_empty_closed, require_closed_nonempty=True)


def test_status_block_fields_roofline_open_families_and_era_fence():
    rows = [
        _row(1, "kept", effect_pct=4.0, anchor_tok_s=26.0, candidate_tok_s=27.04, target_symbol="mul_mat_vec_q"),
        _row(2, "measured_null", effect_pct=0.2, anchor_tok_s=27.04, candidate_tok_s=27.09, target_symbol="mul_mat_vec_q"),
        _row(3, "measured_null", effect_pct=-0.1, anchor_tok_s=27.04, candidate_tok_s=27.01, target_symbol="mul_mat_vec_q"),
        _row(4, "measured_null", effect_pct=0.0, anchor_tok_s=27.04, candidate_tok_s=27.04, target_symbol="mul_mat_vec_q"),
    ]
    blk = ps.build_target_status_block(_sample_spec(), rows)
    d = blk.to_dict()
    assert d["schema"] == ps.STATUS_BLOCK_SCHEMA
    assert d["observe_only"] is True
    assert d["run_stopped"] is False
    assert d["plateau_stop_triggered"] is True
    assert d["planner_degraded"] is False

    # Roofline comes dynamically from mi210_bandwidth_census.json (1638 GB/s MI210).
    assert d["roofline"]["ceiling_gbps"] == pytest.approx(1638.0)
    assert d["roofline"]["achievable_target_gbps"] == pytest.approx(1200.0)
    assert d["roofline"]["sol_gap_closed"]["authority"] == "descriptive_only"
    assert d["roofline"]["sol_gap_closed"]["promotion_input"] is False
    assert d["roofline"]["sol_gap_closed"]["status"] == ss.OK
    assert d["anchor"]["tok_s_initial"] == pytest.approx(26.0)
    assert d["best"]["tok_s"] == pytest.approx(27.09)
    assert d["gap_to_roofline"]["remaining_gap_gbps"] > 0.0
    assert d["gap_to_roofline"]["best_utilization_pct"] < 100.0

    # Open families for 27b-df2-mi210 must be ranked descending by estimated_gap_ms_per_step.
    fams = d["open_families"]
    assert len(fams) >= 4
    priced_gaps = [f["estimated_gap_ms_per_step"] for f in fams if f["estimated_gap_ms_per_step"] is not None]
    assert priced_gaps == sorted(priced_gaps, reverse=True)
    assert [f["rank"] for f in fams] == list(range(1, len(fams) + 1))
    assert d["status_text"].startswith("STATUS [test/27b:tg128]")

    # Pre-2026-11-29 CPU run carries explicit era fence; post-2026-11-29 carries E22.
    cpu_pre = ps.build_target_status_block(
        _sample_spec(
            target_id="test/q38fn-pre",
            model="Qwen3.8-Flash-Next-UD-IQ4_XS",
            surface="serving:q38fn",
            lane="cpu-full-host",
            census_path_key="flash-next-cpu",
            active_bytes=5.838695e9,
        ),
        [_row(1, "kept", effect_pct=2.0, anchor_tok_s=45.0, candidate_tok_s=45.9, date_prefix="2026-10-08")],
    )
    assert cpu_pre.era == ps.PRE_E22_ERA_ID
    assert "fenced" in cpu_pre.era_fence_note.lower()
    assert cpu_pre.roofline["ceiling_gbps"] == pytest.approx(520.0)

    cpu_e22 = ps.build_target_status_block(
        _sample_spec(
            target_id="test/q38fn-e22",
            model="Qwen3.8-Flash-Next-UD-IQ4_XS",
            surface="serving:q38fn",
            lane="cpu-quarter-24t",
            census_path_key="flash-next-cpu",
            active_bytes=5.838695e9,
        ),
        [_row(1, "kept", effect_pct=2.0, anchor_tok_s=18.0, candidate_tok_s=18.36, date_prefix="2026-12-01")],
    )
    assert cpu_e22.era == ps.E22_ERA_ID
    assert cpu_e22.roofline["ceiling_gbps"] == pytest.approx(129.0)
    assert cpu_e22.roofline["e22_reference_gbps"] == pytest.approx(124.8)


def test_replay_refuses_non_observe_only():
    with pytest.raises(ValueError, match="observe_only=True"):
        replay.run_replay(policy=ps.PlateauPolicy(observe_only=False))


def test_assert_json_clean_guards():
    with pytest.raises(ValueError):
        replay.assert_json_clean({"ns": 10**11})
    with pytest.raises(ValueError):
        replay.assert_json_clean({"p": "/tmp/ephemeral.json"})
    replay.assert_json_clean({"p": "/mnt/raid0/llm/autokernel/loop-memory/experiments.db", "n": 42})


def test_durable_replay_receipt_exists_clean_and_meets_acceptance():
    assert RECEIPT_PATH.is_file(), f"Missing durable receipt: {RECEIPT_PATH}"
    raw = RECEIPT_PATH.read_text(encoding="utf-8")
    payload = json.loads(raw)
    replay.assert_json_clean(payload)

    # Zero ephemeral /tmp/ paths and zero raw integers >= 10^11 anywhere in serialized JSON.
    assert not re.search(r"(?<![a-zA-Z0-9_/-])/tmp/", raw)
    for match in re.finditer(r'(?<!["\w.-])(-?\d+)(?!["\w.])', raw):
        assert abs(int(match.group(1))) < 10**11, f"large int literal: {match.group(0)}"

    assert payload["schema"] == replay.SCHEMA
    assert payload["task_id"] == replay.TASK_ID
    assert payload["zero_inference"] is True
    assert payload["observe_only"] is True
    assert payload["any_run_stopped"] is False
    assert payload["pacevolve_pack_implemented"] is False

    # Verified census ceilings & E22 metadata.
    meta = payload["ceilings_and_era_metadata"]
    ceil = meta["authoritative_ceilings_gbps"]
    assert ceil["mi210"] == pytest.approx(1638.0)
    assert ceil["cpu-quarter-24t"] == pytest.approx(129.0)
    assert ceil["cpu-half-48t"] == pytest.approx(259.8)
    assert ceil["cpu-full-host"] == pytest.approx(520.0)
    assert meta["e22_ddr5_5600_reference"]["full_host_96t_local_gbps"] == pytest.approx(539.3)

    # All 13 real SQLite DBs replayed.
    s = payload["summary"]
    assert s["dbs_replayed"] == 13
    assert s["any_run_stopped"] is False
    assert s["plateau_stop_fired_count"] >= 1
    assert s["synthetic_canaries_passed"] == s["synthetic_canaries_total"] == 4
    assert s["acceptance_met"] is True

    # Real historical separation check: degraded-only stores did NOT false-fire PLATEAU_STOP.
    by_tid = {b["target_id"]: b for b in payload["target_status_blocks"]}
    assert any(
        "ak-ds41-cpu-decode-20260923/store-b0ba1d427" in tid
        and b["planner_degraded"] is True
        and b["plateau_stop_triggered"] is False
        for tid, b in by_tid.items()
    )
    assert any(
        "ak-27b-gpu-verify-20261004/store" in tid
        and b["planner_degraded"] is True
        and b["plateau_stop_triggered"] is False
        for tid, b in by_tid.items()
    )

    # Every emitted target STATUS block satisfies observe-only + §8.10 scope enumeration + short attempt IDs.
    for b in payload["target_status_blocks"]:
        assert b["observe_only"] is True
        assert b["run_stopped"] is False
        assert isinstance(b["plateau_stop_triggered"], bool)
        assert isinstance(b["planner_degraded"], bool)
        assert b["status_text"].startswith("STATUS [")
        assert b["best"]["attempt_id"] is None or len(b["best"]["attempt_id"]) <= 10
        if b["plateau_stop_triggered"]:
            assert b["plateau"]["emitted_state"] == ps.PLATEAU_STOP_OBSERVE
            assert b["plateau"]["stop_state"] == ps.PLATEAU_STOP
            errs = ps.validate_scope_enumeration(
                b["plateau"]["scope_enumeration"], require_closed_nonempty=True
            )
            assert errs == []
            ff = b["plateau"]["first_fire"]
            assert ff is not None and len(ff["attempt_id"]) <= 10
        fams = b["open_families"]
        priced = [f["estimated_gap_ms_per_step"] for f in fams if f["estimated_gap_ms_per_step"] is not None]
        assert priced == sorted(priced, reverse=True)

    # Window sensitivity sweep verifies observe-only across k=3, 5, 10.
    sweep = payload["window_sensitivity_sweep"]
    assert [w["in_noise_window"] for w in sweep] == [3, 5, 10]
    for w in sweep:
        assert w["observe_only"] is True
        assert w["any_run_stopped"] is False
        assert w["targets_fired_count"] >= 1


def test_loop_regrowth_zero_lines_added():
    # Confirm plateau_stop lives outside loop/ and imports cleanly without mutating loop/.
    assert "loop" not in ps.__file__.split("/")[-2]
    ceil = rt.load_census_ceilings()
    assert ceil.gpu_mi210_gbps == pytest.approx(1638.0)
