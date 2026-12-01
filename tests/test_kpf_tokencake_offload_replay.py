"""Unit tests for scripts/benchmark/kpf_tokencake_offload_replay.py (P10)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "benchmark"))

import kpf_tokencake_offload_replay as replay  # noqa: E402


def test_gdn_slot_state_bytes_uses_kpf_rs1_and_kv_per_token() -> None:
    sz = replay.gdn_slot_state_bytes(16384, checkpoints=1)
    expected = (
        replay.KPF_RS1_CHECKPOINT_BYTES
        + replay.GDN_BASE_STATE_BYTES
        + 16384 * replay.KV_BYTES_PER_TOKEN
    )
    assert sz == expected
    assert replay.KPF_RS1_CHECKPOINT_MIB == pytest.approx(189.650, abs=1e-6)


def test_frozen_log_extraction_and_trace_determinism() -> None:
    prof = replay.extract_frozen_log_profile()
    assert "tool_durations_s" in prof
    assert "run_python_code" in prof["tool_durations_s"]

    t1 = replay.build_frozen_tool_stall_trace(prof, num_episodes=16, turns_per_episode=3)
    t2 = replay.build_frozen_tool_stall_trace(prof, num_episodes=16, turns_per_episode=3)
    assert len(t1) == 16
    assert t1[0].turns == t2[0].turns


def test_tokencake_beats_blind_cache_idle_slots_with_zero_rope_shift() -> None:
    prof = replay.extract_frozen_log_profile()
    trace = replay.build_frozen_tool_stall_trace(
        prof, num_episodes=48, turns_per_episode=4, arrival_rate_eps=0.9
    )
    inc = replay.simulate_offload_policy(trace, policy="blind_cache_idle_slots")
    tc = replay.simulate_offload_policy(
        trace, policy="tokencake_gdn_offload", variance_margin_factor=0.25
    )

    assert tc.can_shift_required is False
    assert tc.rope_shifts_applied == 0
    assert tc.total_pcie_bytes < inc.total_pcie_bytes
    assert tc.d2h_pcie_bytes < inc.d2h_pcie_bytes
    assert tc.rejected_short_stalls > 0
    assert tc.critical_preemptions <= inc.critical_preemptions
    assert tc.p95_latency_s <= inc.p95_latency_s
    assert 0.05 <= tc.final_reserve_ratio <= 0.30


def test_s025_cliff_stress_check_and_a3b_preservation_replay() -> None:
    res = replay.run_replay(num_episodes=32, turns_per_episode=4)
    stress = res["s025_cliff_stress_check"]
    assert set(stress["noise_levels"]) == {"s=0.00", "s=0.10", "s=0.25", "s=0.50"}
    assert stress["cliff_mitigated"] is True
    assert (
        stress["variance_buffered_s025_mistimed_offloads"]
        <= stress["unbuffered_s025_mistimed_offloads"]
    )

    a3b = res["a3b_preservation_exact_path_replay"]
    assert a3b["total_format_fixer_arms"] == 4
    assert a3b["incumbent_strict_passes"] == 0
    assert a3b["exact_agents_bypass_routed"] == 4
    assert a3b["exact_agents_strict_passes"] == 4
    assert a3b["clears_4_of_4"] is True
