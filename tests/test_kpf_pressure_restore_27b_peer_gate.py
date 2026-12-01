"""Tests for scripts/benchmark/kpf_pressure_restore_27b_peer_gate.py (no inference, no GPU)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "kpf_pressure_restore_27b_peer_gate", ROOT / "scripts/benchmark/kpf_pressure_restore_27b_peer_gate.py")
kpf = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = kpf
SPEC.loader.exec_module(kpf)


def decide(**kw):
    return kpf.verdict(kpf.normalize_arms(kpf.synthetic_runs(**kw)), scope="test")


def test_bodies_are_deterministic_and_matched():
    a, b = kpf.freeze_bodies(scale=0.001), kpf.freeze_bodies(scale=0.001)
    assert kpf.body_manifest(a) == kpf.body_manifest(b)
    for control in kpf.CONTROLS:
        bodies = a[control]["bodies"]
        assert bodies["return"][: len(bodies["first"])] == bodies["first"]
    assert a["pressure"]["sha256"]["return"] == a["no_pressure"]["sha256"]["return"]
    assert a["pressure"]["tokens"]["idle"] > a["no_pressure"]["tokens"]["idle"]


def test_full_geometry_reconstructs_task_68297_pressure():
    geo = kpf.GEOMETRY["pressure"]
    need = geo["first"] + geo["return_suffix"] + geo["idle"] + geo["peer"] + kpf.LIVE_SERVER["peer_n_predict"]
    assert need > kpf.LIVE_SERVER["ctx"]  # the pool cannot hold idle + peer + return without pressure
    nop = kpf.GEOMETRY["no_pressure"]
    assert nop["first"] + nop["idle"] + nop["peer"] + kpf.LIVE_SERVER["peer_n_predict"] < kpf.LIVE_SERVER["ctx"]


def test_arm_plan_is_paired_abba_over_all_controls():
    plan = kpf.arm_plan(3)
    assert len(plan) == 3 * 3 * 2 * 2
    assert len({a["name"] for a in plan}) == len(plan)
    assert plan[0]["variant"] == "baseline"
    rep1 = [a for a in plan if a["repeat"] == 1]
    assert rep1[0]["variant"] == "candidate"


def test_thresholds_hash_is_frozen():
    assert kpf.THRESHOLDS_SHA256 == kpf.sha256_text(kpf.canon(kpf.THRESHOLDS))


@pytest.mark.parametrize("kw,expected", [
    ({}, "CARRY"),
    ({"peer_gap_ms": 60.0}, "RETAIN"),
    ({"reuse_ok": False}, "FUTILITY"),
    ({"cap_fail": False}, "FUTILITY"),
    ({"return_equal": False}, "RETAIN"),
    ({"lb7p": False}, "RETAIN"),
])
def test_verdicts(kw, expected):
    assert decide(**kw)["decision"] == expected


def test_too_few_repeats_is_flagged():
    out = decide(repeats=2)
    assert any("min_repeats" in gap for gap in out["custody_gaps"])


def test_missing_draft_control_blocks_carry():
    runs = kpf.synthetic_runs()
    runs[0]["arms"] = [a for a in runs[0]["arms"] if a["control"] != "draft_load_failure"]
    out = kpf.verdict(kpf.normalize_arms(runs))
    assert out["decision"] == "CUSTODY_INCOMPLETE"


def test_arm_error_is_custody_incomplete():
    runs = kpf.synthetic_runs()
    runs[0]["arms"][0] = {**runs[0]["arms"][0], "error": "RuntimeError('boom')"}
    runs[0]["arms"][0].pop("requests")
    assert kpf.verdict(kpf.normalize_arms(runs))["decision"] == "CUSTODY_INCOMPLETE"


def test_lb7p_log_parsing_and_transfer_summary():
    text = "\n".join([
        "srv lb7p: load slot=0 t0_us=1 n_states=3 found=1 n_tok=28622 scan_us=10 bytes_tgt=1154085244 tgt_us=900000 "
        "free_tgt_us=5 bytes_dft=80000000 dft_us=70000 free_dft_us=3 total_us=990000 ok=1",
        "srv lb7p: save slot=1 n_tok=168953 t0_us=2 bytes_tgt=6800000000 bytes_dft=470000000 size_us=100 "
        "alloc_us=2000 tgt_us=4000000 dft_us=280000 ok=1",
        "srv lb7p: save slot=2 n_tok=10 t0_us=3 bytes_tgt=5 bytes_dft=6 size_us=1 alloc_us=1 tgt_us=-1 dft_us=-1 ok=0",
        "idle pressure save: slot = 1, tokens = 168953, saved = 1, elapsed = 4282.10 ms",
        "purging slot 1 with 168953 tokens",
        "failed to find 28622 available cells in kv cache",
    ])
    parsed = kpf.parse_server_log(text)
    assert parsed["forward_log_counts"]["saved_before_purge"] == 1
    assert parsed["forward_log_counts"]["capacity_restore_failures"] == 1
    assert parsed["pressure_save_ms"] == [4282.10]
    summary = kpf.transfer_summary(parsed["lb7p_loads"], parsed["lb7p_saves"])
    assert summary["restore_target_bytes"] == 1_154_085_244
    assert summary["restore_blocked_ms"] == 990.0
    assert summary["victim_saves"] == 2 and summary["victim_save_ok"] == 1
    assert summary["victim_save_target_bytes"] == 6_800_000_000
    assert summary["victim_save_blocked_ms"] == pytest.approx((100 + 2000 + 4_000_000 + 280_000 + 1 + 1) / 1000)
    assert kpf.transfer_summary(None, None) == {"custody": "absent"}


def test_peer_overlap_gaps_only_inside_return_window():
    req = {"return_bounds_monotonic_ns": [3_000_000, 5_000_000],
           "peer": {"events_monotonic_ns": [0, 1_000_000, 2_000_000, 4_000_000, 6_000_000, 9_000_000]}}
    assert kpf.peer_overlap_gaps(req) == [2.0, 2.0]


def test_live_refused_without_window(monkeypatch, capsys):
    monkeypatch.delenv("WINDOW_CONFIRMED", raising=False)
    assert kpf.main(["--live", "--out", "/nonexistent/should-not-be-created"]) == 3
    out = json.loads(capsys.readouterr().out)
    assert out["refused"] and any("WINDOW_CONFIRMED" in p for p in out["problems"])
    assert not Path("/nonexistent/should-not-be-created").exists()


def test_live_refused_with_window_but_unbound_candidate(tmp_path):
    problems = kpf.live_preflight(kpf.BINDINGS, environ={"WINDOW_CONFIRMED": "1"})
    assert not any("WINDOW_CONFIRMED" in p for p in problems)
    assert any("candidate_impl" in p for p in problems)


def test_live_env_maps_candidate_impl_and_fault(tmp_path):
    b = dict(kpf.BINDINGS, candidate_impl=str(tmp_path / "libllama-server-impl.so"), draft_fault_env={"F": "1"})
    env = kpf.live_env(b, "candidate", "draft_load_failure")
    assert env["LD_LIBRARY_PATH"].startswith(str(tmp_path))
    assert env["F"] == "1"
    base_env = kpf.live_env(b, "baseline", "pressure")
    assert base_env.get("F") != "1"
    assert not base_env["LD_LIBRARY_PATH"].startswith(str(tmp_path))
    argv = kpf.live_argv(b, 1234, True, tmp_path)
    assert "--cache-idle-slots" in argv and "--kv-unified" in argv and "membind=3" in " ".join(argv)


def test_dry_run_emits_receipt(tmp_path):
    out = tmp_path / "prep.json"
    assert kpf.main(["--dry-run", "--emit", str(out)]) == 0
    receipt = json.loads(out.read_text())
    assert receipt["task_id"] == kpf.TASK_ID
    assert receipt["dry_run"]["self_test_ok"] is True
    assert receipt["arm_plan"]["arms"] == 36
    assert receipt["execution_constraints"]["live_inference"] is False


@pytest.mark.skipif(not all(p.exists() for p in kpf.RECORDED_RUNS), reason="P15 fixture receipts absent")
def test_recorded_fixture_reproduces_report_reuse():
    rec = kpf.recorded_fixture_reduction()
    cell = rec["cells"]["pressure|idle0"]
    assert cell["baseline_reuse_fraction"] == 0.0 and cell["candidate_reuse_fraction"] == 1.0
    assert cell["return_grade"] == "PASS"
    assert rec["decision"] == "CUSTODY_INCOMPLETE"  # CPU fixture lacks no-pressure/draft controls and byte custody
