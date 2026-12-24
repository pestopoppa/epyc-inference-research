"""Bulk-First planning and Wave-33 receipt tests with recorded measurements."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.kernel_rnd.runbook import bulk_planner as planner
from scripts.kernel_rnd.runbook import bulk_wave_driver as driver
from scripts.kernel_rnd.runbook import self_hash
from scripts.kernel_rnd.runbook.ddmin_bisect import LeverSpec


def candidate(name, rung="B4", gain=5, **fields):
    return {"id": name, "rung": rung, "expected_e2e_gain_pct": gain, **fields}


def macro_metrics(**fields):
    return {"fallback_share_pct": 1, "peer_gap_pct": 10, "np4_scaling_pct": 65,
            "host_bubble_pct": 6, "copy_recomp_pct": 2, "graph_reuse_pct": 95, **fields}


def passing_gates(**fields):
    return {**dict.fromkeys(driver.OFFLINE_GATES, True), **fields}


def observation(**fields):
    return {"fired_count": 1, "fallback_share_pct": 1, "base_reuses": 100, "cand_reuses": 95,
            "kld_passed": True, "vram_within_budget": True, **fields}


def abba(**fields):
    return {"hbm_temp_c": 72, "noisy_incumbent_passed": True, "ratios": [0.995, 1.15],
            "net_gain_pct": 12, "target_effect_pct": 10, **fields}


def ids(rows):
    return [row["id"] for row in rows]


def assert_hash(payload):
    assert len(payload["self_sha256"]) == 64
    assert payload == self_hash(payload)


def test_bps_formula():
    result = planner.compute_bps(20, "B2", 1.5, 2, 1)
    assert result["bps"] == pytest.approx(20 * 1.5 * 0.55 / 4)
    assert result["effective_gain_pct"] == 20
    assert result["clamped_by_share"] is False


@pytest.mark.parametrize("gain,share,clamped", [(20, 7, True), (7, 7, False), (6, 7, False)])
def test_bps_share(gain, share, clamped):
    result = planner.compute_bps(gain, "B0", affected_share_pct=share)
    assert result["bps"] == pytest.approx(min(gain, share) * 0.95 / 2)
    assert result["clamped_by_share"] is clamped


@pytest.mark.parametrize("rung,eng,hw", [("B7", 1, 1), ("B0", 0, 1), ("B0", 1, -1),
                                       ("B0", float("nan"), 1)])
def test_bps_invalid_inputs(rung, eng, hw):
    with pytest.raises(ValueError):
        planner.compute_bps(10, rung, est_eng_hours=eng, est_hw_hours=hw)


@pytest.mark.parametrize("rung,threshold", [("B0", 5), ("B1", 5), ("B2", 10), ("B3", 10)])
def test_hard_rung_preemption(rung, threshold):
    index = planner.RUNG_ORDER.index(rung)
    higher = [candidate(value, value, 0) for value in planner.RUNG_ORDER[:index]]
    lower = [candidate(value, value, 100, est_eng_hours=0.1, est_hw_hours=0.1)
             for value in planner.RUNG_ORDER[index + 1:]]
    result = planner.plan_bulk_wave(macro_metrics(), [*higher, candidate(rung, rung, threshold), *lower],
                                    recent_wave_gains_pct=[1, 1], opt_in_m5=True)
    assert result["active_rung"] == rung
    assert ids(result["selected_wave"]) == [rung]
    assert result["blocked_by_rung_preemption"] == ids(lower)
    assert_hash(result)


def test_fallback_is_synthesized_and_preempts_below_five_percent():
    profile = macro_metrics(fallback_kernels=[
        {"name": "tiny", "share_pct": 1}, {"name": "generic", "share_pct": 1.01}])
    result = planner.plan_bulk_wave(profile, [candidate("later", "B1", 20)])
    assert ids(result["selected_wave"]) == ["fallback:generic"]
    assert result["selected_wave"][0]["auto_injected"]
    assert result["blocked_by_rung_preemption"] == ["later"]
    assert not result["macro_exit_gate"]["checks"]["fallback_clean"]


def test_fallback_reuses_existing_candidate():
    profile = macro_metrics(fallback_kernels=[{"name": "oracle", "share_pct": 2}])
    existing = candidate("repair", "B0", 2, fallback_kernel="oracle")
    result = planner.plan_bulk_wave(profile, [candidate("later", "B1", 20), existing])
    assert ids(result["selected_wave"]) == ["repair"]
    assert result["blocked_by_rung_preemption"] == ["later"]


def test_macro_rungs_rank_by_bps_below_preemption_threshold():
    options = [
        candidate("algorithm", "B2", 9, files=["fattn.cu"]),
        candidate("residency", "B3", 8, est_eng_hours=3, files=["llama-graph.cpp"]),
        candidate("primitive", "B4", 9, est_eng_hours=0.5, est_hw_hours=0.1,
                  files=["mmq.cu"]),
    ]
    first = planner.plan_bulk_wave({}, options)
    assert first == planner.plan_bulk_wave({}, list(reversed(options)))
    assert first["active_rung"] == "B4"
    assert ids(first["selected_wave"]) == ["primitive", "algorithm", "residency"]


@pytest.mark.parametrize("fields,failed", [
    ({"fallback_share_pct": 1.01}, "fallback_clean"),
    ({"peer_gap_pct": 10.01}, "roofline_attained"),
    ({"np4_scaling_pct": 64.99}, "roofline_attained"),
    ({"host_bubble_pct": 6.01}, "low_overhead"),
    ({"graph_reuse_pct": 94.99}, "low_overhead"),
])
def test_macro_gate_fails_each_metric_independently(fields, failed):
    metrics = macro_metrics(**fields)
    result = planner.evaluate_macro_exit_gate(metrics, [])
    assert result["unmet_reasons"] == [failed]
    assert not result["macro_exit_satisfied"]
    m5 = planner.plan_bulk_wave(metrics, [candidate("polish", "M5")], opt_in_m5=True)
    assert m5["selected_wave"] == []


@pytest.mark.parametrize("roof", [{"peer_gap_pct": 10}, {"b_sust_pct": 75}, {"mfma_compute_pct": 65}])
def test_roofline_alternatives(roof):
    result = planner.evaluate_macro_exit_gate(macro_metrics(**({"peer_gap_pct": 100} | roof)), [])
    assert result["macro_exit_satisfied"]


@pytest.mark.parametrize("recent,passed", [([4.99], False), ([4, 5], False),
                                          ([1, 1, 5], False), ([8, 4.99, 4.99], True)])
def test_diminishing_returns_requires_both_recent_waves(recent, passed):
    queue = [candidate("open", "B4", 5), candidate("attempted", "B0", 100, attempted=True)]
    result = planner.evaluate_macro_exit_gate(macro_metrics(), queue, recent)
    assert result["m5_unlocked"] is passed


def test_m5_requires_opt_in_and_diminishing_returns():
    options = [candidate("polish", "M5"), candidate("open", "B4", 5),
               candidate("attempted", "B0", 100, attempted=True)]
    assert planner.plan_bulk_wave(macro_metrics(), options, opt_in_m5=True)["active_rung"] == "B4"
    assert planner.plan_bulk_wave(macro_metrics(), options, [1, 1])["selected_wave"] == []
    result = planner.plan_bulk_wave(macro_metrics(), options, [1, 1], opt_in_m5=True)
    assert result["active_rung"] == "M5"
    assert ids(result["selected_wave"]) == ["polish"]


def test_family_breaker_halts_only_futile_family_and_tracks_trailing_streak():
    history = [{"family": "G1", "decision": "DROP", "measured_pct": 4}] * 8
    history += [{"family": "G2", "decision": "KEEP", "measured_pct": 2}] * 7
    history += [{"family": "G2", "decision": "KEEP", "measured_pct": 3}]
    history += [{"family": "G2", "decision": "DROP", "rung": "B3", "hw_hours": 20}]
    breaker = planner.check_m5_circuit_breaker(history)
    assert breaker["halted_families"] == ["G1"]
    assert breaker["family_drop_streaks"] == {"G1": 8, "G2": 0}
    assert breaker["global_halted"] is False
    result = planner.plan_bulk_wave(macro_metrics(), [
        candidate("blocked", "M5", family="G1"), candidate("allowed", "M5", family="G2")],
        m5_history=history, opt_in_m5=True)
    assert ids(result["selected_wave"]) == ["allowed"]


@pytest.mark.parametrize("hours,count,halted", [(2, 1, True), (0, 20, True), (1.99, 19, False)])
def test_global_breaker_caps(hours, count, halted):
    history = [{"hw_hours": hours, "candidates_evaluated": count}]
    breaker = planner.check_m5_circuit_breaker(history)
    assert (breaker["hw_hours"], breaker["candidates_evaluated"]) == (hours, count)
    assert breaker["global_halted"] is halted
    result = planner.plan_bulk_wave(macro_metrics(), [candidate("polish", "M5")],
                                    m5_history=history, opt_in_m5=True)
    assert bool(result["selected_wave"]) is not halted


def test_fractional_hardware_hours_reach_cap():
    result = planner.check_m5_circuit_breaker([{"hw_hours": 0.2}] * 10)
    assert result["hw_hours"] == 2.0
    assert result["global_halted"]


def test_parallel_lanes_and_conflict_provenance():
    result = planner.partition_disjoint_lanes([
        candidate("quant", bps=5, files=["ggml-cuda/mmq*.cu"]),
        candidate("attention", bps=4, files=["ggml-cuda/fattn.cu"]),
        candidate("recurrent", bps=3, files=["ggml-cuda/gdn-kernel.cu"]),
        candidate("lifecycle", bps=2, files=["src/llama-kv-cache.cpp"]),
        candidate("other", bps=1, files=["new/unknown.c"]),
        candidate("quant-alt", bps=1, lane="A", files=["./ggml-cuda/temp/../mmq.cu"]),
        candidate("attention-alt", files=["ggml-cuda/fattn.cu"]),
    ])
    assert result["parallel_lanes"] == {
        "A": ["attention"], "B": ["quant"], "C": ["recurrent"], "D": ["lifecycle"], "X": ["other"]}
    assert {row["id"]: row["conflicts_with"] for row in result["deferred_conflicts"]} == {
        "quant-alt": "quant", "attention-alt": "attention"}


@pytest.mark.parametrize("second,overlaps", [
    ("ggml-cuda/mmq[0-9]?.cu", True),
    ("ggml-cuda/mmq*.h", False),
    ("ggml-cuda/mmvq*.cu", False),
])
def test_glob_intersection_without_prefix_false_positives(second, overlaps):
    result = planner.partition_disjoint_lanes([
        candidate("first", bps=2, files=["ggml-cuda/mmq*.cu"]),
        candidate("second", bps=1, files=[second]),
    ])
    assert bool(result["deferred_conflicts"]) is overlaps


def test_offline_real_missing_capabilities(tmp_path):
    gates = passing_gates()
    del gates["branch_capabilities"]
    manifest = {"selected_wave": [candidate("bad", lane="A")]}
    result = driver.run_offline_gate_pack(manifest, gates, repo_dir=tmp_path)
    assert not result["ok"]
    assert result["gate_checks"]["branch_capabilities"]["status"] == "CAPABILITY_BLOCKED"
    assert "ggml/src/ggml-lever-registry.def" in result["gate_checks"]["branch_capabilities"]["missing"]
    assert result["rejected_lanes"][0]["failed_candidates"] == {"bad": ["branch_capabilities"]}


@pytest.mark.parametrize("gate", ["spill_gate", "gfx90a_hazard", "hip_contracts"])
def test_failed_offline_gate_blocks_only_its_lane(gate):
    manifest = {"selected_wave": [candidate("bad", lane="A"), candidate("same-lane", lane="A"),
                                  candidate("good", lane="B", levers=["first", "second"])]}
    result = driver.run_offline_gate_pack(manifest, passing_gates(lanes={"A": {gate: False}}))
    assert result["ok"]
    assert result["admitted_levers"] == ["first", "second"]
    assert result["rejected_lanes"][0]["failed_gates"] == [gate]


def test_offline_missing_evidence_and_global_failure_fail_closed():
    manifest = {"selected_wave": [candidate("lever", lane="A", gate_results={"spill_gate": True})]}
    result = driver.run_bulk_wave(manifest, gate_results={"spill_gate": False})
    assert result["next_action"] == "BLOCKED_OFFLINE"
    assert result["stage2"] is None
    assert set(result["stage1"]["rejected_lanes"][0]["failed_gates"]) == set(driver.OFFLINE_GATES)


def test_offline_sprawl_uses_reviewed_baseline(tmp_path):
    src = tmp_path / "ggml" / "src"
    src.mkdir(parents=True)
    (src / "ggml-lever-registry.def").write_text("")
    (src / "unregistered.cu").write_text('getenv("GGML_HIP_LEGACY");')
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(["GGML_HIP_LEGACY"]))
    gates = passing_gates()
    del gates["sprawl_lint"]
    manifest = {"selected_wave": [candidate("lever", lane="A")]}
    rejected = driver.run_offline_gate_pack(manifest, gates, tmp_path)
    admitted = driver.run_offline_gate_pack(manifest, gates, tmp_path, baseline)
    assert rejected["gate_checks"]["sprawl_lint"]["violations"]
    assert admitted["admitted_levers"] == ["lever"]


@pytest.mark.parametrize("patch,reason", [
    ({"fired_count": 0}, "witness_unengaged"),
    ({"fallback_share_pct": 1.01}, "fallback_share_pct"),
    ({"cand_reuses": 94}, "graph_reuse"),
    ({"kld_passed": False}, "kld_failed"),
    ({"dispatch_ladder_edit": True}, "untargeted_canary_failed"),
    ({"vram_within_budget": False}, "vram_over_budget"),
])
def test_stage2_filters_with_exact_zero_rebuild_override(patch, reason):
    result = driver.run_batched_witness_kld_screen(["keep", "drop"], {
        "keep": observation(), "drop": observation(**patch)})
    assert result["surviving_levers"] == ["keep"]
    assert result["dropped_stage2"] == [{"lever": "drop", "reasons": [reason]}]
    assert result["override_spec"] == "disable=drop"
    assert result["rebuilds"] == 0


def test_stage2_witness_schema_and_graph_work_saved_exception():
    result = driver.run_batched_witness_kld_screen(["keep"], {"keep": observation(
        witness={"levers": [{"id": 0, "key": "keep", "fired_count": 1}]},
        graph_reuse={"base_reuses": 100, "cand_reuses": 90, "work_saved_pct": 10},
        dispatch_ladder_edit=True, untargeted_canary_passed=True)})
    assert result["surviving_levers"] == ["keep"]


def test_stage2_dependency_cascade_uses_registry_override():
    specs = [LeverSpec("root", "hip"), LeverSpec("dependent", "hip", depends_on=("root",))]
    result = driver.run_batched_witness_kld_screen(["root", "dependent"], {
        "root": observation(fired_count=0), "dependent": observation()}, specs)
    assert result["surviving_levers"] == []
    assert result["override_spec"] == "disable=root,dependent"
    assert result["dropped_stage2"][-1]["reasons"] == ["disabled_dependency"]


@pytest.mark.parametrize("fields,reason", [
    ({"hbm_temp_c": 94}, "gpu_thermal"),
    ({"hbm_temp_c": 90}, "gpu_thermal"),
    ({"hbm_temp_c": None}, "gpu_thermal"),
    ({"peak_dimm_c": 80}, "cpu_thermal"),
    ({"noisy_incumbent_passed": False}, "noisy_incumbent"),
    ({"ratios": []}, "missing_or_invalid_abba"),
])
def test_stage3_void_never_localizes_or_drops_levers(fields, reason):
    def forbidden_trial(_):
        pytest.fail("invalid measurement reached toggle testing")

    result = driver.run_compound_stack_adjudication(
        ["keep"], None, abba(**fields), test_fn=forbidden_trial, measure_fn=forbidden_trial)
    assert result["status"] == driver.VOID
    assert reason in result["invalid_reasons"]
    assert result["clean_surviving_levers"] == ["keep"]
    assert result["culprit_subset"] == []


def test_stage3_cpu_only_with_valid_dimm_evidence():
    receipt = abba(device="cpu", peak_dimm_c=79)
    del receipt["hbm_temp_c"]
    result = driver.run_compound_stack_adjudication(["keep"], None, receipt)
    assert result["status"] == "PASS"
    assert set(result["thermal_checks"]) == {"cpu"}


def test_stage3_loo_prunes_zero_and_negative_free_riders():
    levers = ["a", "b", "c", "d"]
    specs = [LeverSpec(lever, "hip") for lever in levers]
    without = {"a": 105, "b": 108, "c": 112, "d": 113}

    def measure(subset, *, override_spec):
        removed = (set(levers) - set(subset)).pop()
        assert override_spec == f"disable={removed}"
        return {"decode": without[removed]}

    result = driver.run_compound_stack_adjudication(
        levers, specs, abba(baseline_score={"decode": 100}, stacked_score={"decode": 112},
                            target_regime="decode"), measure_fn=measure)
    assert result["status"] == "PASS"
    assert result["loo"]["pruned_levers"] == ["c", "d"]
    assert result["clean_surviving_levers"] == ["a", "b"]
    assert result["override_spec"] == "disable=c,d"
    assert len(result["trials"]) == 4
    assert result["rebuilds"] == 0


def test_stage3_loo_handles_rounding_in_inferred_stack_score():
    levers = ["a", "b", "c", "d"]
    result = driver.run_compound_stack_adjudication(
        levers, None, abba(), measure_fn=lambda subset: 108 if "d" in subset else 112)
    assert result["loo"]["pruned_levers"] == ["d"]


@pytest.mark.parametrize("fields", [{"ratios": [0.994, 1.3]}, {"net_gain_pct": 9}])
def test_stage3_ddmin_isolates_minimal_interaction(fields):
    levers = ["a", "b", "c", "d"]
    specs = [LeverSpec(lever, "hip") for lever in levers]
    bad_pair = {"b", "d"}

    def fails(subset, *, override_spec):
        assert override_spec == "disable=" + ",".join(lever for lever in levers if lever not in subset)
        return bad_pair.issubset(subset)

    result = driver.run_compound_stack_adjudication(
        levers, specs, abba(**fields), test_fn=fails)
    assert result["status"] == "FAIL"
    assert result["culprit_subset"] == ["b", "d"]
    assert result["clean_surviving_levers"] == ["a", "c"]
    assert result["override_spec"] == "disable=b,d"
    assert result["rebuilds"] == 0


@pytest.mark.parametrize("update,action", [
    ({}, "READY_FOR_ATTEST_FOLD"),
    ({"net_gain_pct": 15}, "REPROFILE_AND_RERANK"),
    ({"hbm_temp_c": 94}, "VOID_RERUN_THERMAL"),
    ({"ratios": [0.994]}, "REPROFILE_AND_RERANK"),
])
def test_run_bulk_wave_receipt_paths(update, action):
    manifest = planner.plan_bulk_wave({}, [candidate("wave", "B1")])
    result = driver.run_bulk_wave(manifest, passing_gates(), {"wave": observation()},
                                  abba_result=abba(**update))
    assert result["next_action"] == action
    assert result["manifest_sha256"] == manifest["self_sha256"]
    assert_hash(result)


def test_run_bulk_wave_rejects_tampered_manifest():
    manifest = planner.plan_bulk_wave({}, [candidate("wave", "B1")])
    manifest["active_rung"] = "M5"
    with pytest.raises(ValueError, match="hash mismatch"):
        driver.run_bulk_wave(manifest)


def test_run_bulk_wave_reprofiles_after_baseline_repair():
    manifest = planner.plan_bulk_wave({}, [candidate("repair", "B0", 8)])
    result = driver.run_bulk_wave(manifest, passing_gates(), {"repair": observation()},
                                  abba_result=abba())
    assert result["next_action"] == "REPROFILE_AND_RERANK"
    assert result["stage4"]["reason"] == "baseline_repair"


def run_cli(module, *args):
    root = Path(__file__).resolve().parents[1]
    command = ["nice", "-n", "19"]
    # Preserve the verification run's core pinning while allowing the suite elsewhere.
    if {22, 23} <= os.sched_getaffinity(0):
        command += ["taskset", "-c", "22-23"]
    return subprocess.run([*command, sys.executable, "-m", module, *map(str, args)], cwd=root,
                          env={**os.environ, "HIP_VISIBLE_DEVICES": "-1"},
                          capture_output=True, text=True, check=True)


def test_planner_and_driver_cli_dry_run(tmp_path):
    profile, queue, manifest_path, receipt_path = [
        tmp_path / name for name in ("profile.json", "queue.json", "manifest.json", "receipt.json")]
    profile.write_text(json.dumps(macro_metrics()))
    queue.write_text(json.dumps([candidate("wave", "B1", 6, files=["ggml-cuda/mmq.cu"])]))
    run_cli("scripts.kernel_rnd.runbook.bulk_planner", "--profile", profile, "--candidates", queue,
            "--recent-waves", "4,4", "--out", manifest_path)
    manifest = json.loads(manifest_path.read_text())
    assert_hash(manifest)
    assert manifest["active_rung"] == "B1"
    manifest["evidence"] = {"gate_results": passing_gates(),
                            "lever_observations": {"wave": observation()}, "abba_result": abba()}
    manifest = self_hash(manifest)
    manifest_path.write_text(json.dumps(manifest))
    run_cli("scripts.kernel_rnd.runbook.bulk_wave_driver", "--manifest", manifest_path, "--dry-run",
            "--out", receipt_path)
    receipt = json.loads(receipt_path.read_text())
    assert_hash(receipt)
    assert receipt["schema"] == driver.SCHEMA
    assert receipt["manifest_sha256"] == manifest["self_sha256"]
    assert receipt["dry_run"] is True
    assert [receipt[f"stage{number}"]["stage"] for number in range(1, 5)] == [1, 2, 3, 4]
    assert receipt["next_action"] == "READY_FOR_ATTEST_FOLD"
