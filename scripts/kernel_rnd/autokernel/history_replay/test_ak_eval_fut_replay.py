"""AK-EVAL-FUT: replay and contract tests (pure offline; zero live inference)."""
from __future__ import annotations

import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from ..loop import bench, comparison_validation, cpu_screen, futility, gates
from ..loop import loop as ak_loop
from ..loop import run as ak_run
from ..loop import serving
from ..loop.test_matched_serving import _floor, _isolated_gpu_exclusion  # noqa: F401
from ..loop.test_resolved_recipe import BUILD, _resolve
from . import ak_eval_fut_replay as mod


def test_assert_json_clean_rejects_large_ints_and_tmp_paths():
    mod.assert_json_clean({"ok": 1, "id": "1791427396", "path": "/mnt/raid0/llm/autokernel"})
    with pytest.raises(ValueError, match="10\\^11"):
        mod.assert_json_clean({"bad": 10**11})
    with pytest.raises(ValueError, match="/tmp/"):
        mod.assert_json_clean({"bad": "/tmp/scratch.json"})


def test_frozen_fixture_replay_reproduces_ge_28pct_and_zero_winners_stopped():
    fixture = json.loads(mod.DEFAULT_FIXTURE.read_text(encoding="utf-8"))
    for group, z in (
        ("ds41_serving", futility.Z_SERVING),
        ("q38fn_serving", futility.Z_SERVING),
        ("gpu_bench_loop_memory", futility.Z_BENCH),
    ):
        res = mod._replay_group(fixture["groups"][group], z=z)
        assert res["saved_frac"] >= mod.MIN_SAVED_FRAC, (group, res)
        assert res["winners_stopped"] == 0, (group, res)
        assert res["passes_28pct_and_zero_winners"] is True

    # GPU bench requires z=3.5; z=2.5 and z=3.0 wrongly stop above-floor GPU winners.
    sweep = {row["z"]: row for row in mod.replay_z_sweep(fixture["groups"]["gpu_bench_loop_memory"])}
    assert sweep[2.5]["winners_stopped"] > 0
    assert sweep[3.0]["winners_stopped"] > 0
    assert sweep[3.5]["winners_stopped"] == 0


@pytest.mark.skipif(
    not mod.DEFAULT_AUTOKERNEL_ROOT.is_dir(),
    reason="historical experiments.db stores not mounted",
)
def test_live_13_db_replay_and_answer_key_cross_check():
    payload = mod.run_replay()
    assert payload["status"] == "DONE"
    assert payload["inference_executed"] is False
    assert payload["stores_scanned"]["total_dbs"] == 13
    assert all(payload["done_when_checks"].values())

    live = payload["replay_live_13_dbs"]
    assert live["ds41_serving"]["saved_frac"] >= 0.28
    assert live["ds41_serving"]["winners_stopped"] == 0
    assert live["q38fn_serving"]["saved_frac"] >= 0.28
    assert live["q38fn_serving"]["winners_stopped"] == 0
    assert live["gpu_bench_loop_memory"]["saved_frac"] >= 0.28
    assert live["gpu_bench_loop_memory"]["winners_stopped"] == 0

    ak = payload["answer_key_cross_check"]
    assert ak["available"] is True
    assert ak["splits"]["all"]["all_above_floor_stopped"] == 0
    assert ak["splits"]["all"]["held_above_floor_stopped"] == 0
    assert ak["splits"]["all"]["failed_stopped"] >= 10
    mod.assert_json_clean(payload)


def test_serving_futile_stop_never_reaches_keep_path_even_positive_and_accumulate(monkeypatch):
    recipe, launch, requests, row, _calls = _floor(monkeypatch)
    floor_pct = float(row["floor_pct"])
    assert floor_pct > 0
    # Choose sigma small enough that a small positive gain (+floor/10) is futile at k=2.
    rule = futility.Rule(sigma_pair_pct=floor_pct / 10.0, bar_pct=floor_pct, z=futility.Z_SERVING)
    small_pos_cand = 10.0 * (1.0 + floor_pct / 1000.0)

    def measure(recipe_, build, port, *, evidence, **kwargs):
        evidence.append(
            {
                "schema": serving.RESIDENCY_SCHEMA,
                "backend": "cpu",
                "status": "not_applicable",
                "window_start": time.time(),
                "window_end": time.time(),
                "samples": 0,
            }
        )
        return small_pos_cand if str(build) == "/candidate" else 10.0

    monkeypatch.setattr(serving, "_measure_once", measure)
    out = serving.compare(
        recipe,
        BUILD,
        Path("/candidate"),
        pairs=5,
        floor_pct=floor_pct,
        floor_unit=serving.CALIBRATION_UNIT,
        floor_record=row,
        instrument=serving.MATCHED_INSTRUMENT,
        anchor_resolved_recipe=launch,
        candidate_resolved_recipe=_resolve(recipe, backend="cpu", build=Path("/candidate")),
        frozen_requests=requests,
        floor_request_digest=serving.request_digest(recipe, requests),
        futility=rule,
    )
    assert out["stop_reason"] == "futility"
    assert out["pairs"] == 5 and out["pairs_run"] == 2
    assert out["effect"] > 0 and out["decisive"] is False
    assert out["measurement_plan"]["stopping"] == futility.STOPPING
    assert serving.comparison_instrument_matches(out, instrument=serving.MATCHED_INSTRUMENT, pairs=5)
    comparison_validation.validate_comparison(out, require_provenance=False)

    comp = ak_run.ServingComparison(out)
    hyp = ak_loop.Hypothesis("srv-fut", "statement", "falsifier", comp.surface, "ggml/src/x.c")
    paths = ("ggml/src/x.c",)
    planner = mock.Mock()
    planner.propose.return_value = hyp
    planner.author.return_value = paths
    critic = cpu_screen.RetainedCritic({"hypothesis": hyp.to_dict(), "paths": list(paths)})
    commit = mock.Mock()

    outcome = ak_loop.iterate(
        planner=planner,
        critic=critic,
        context={},
        measure=lambda _h, _p: comp,
        gate=lambda _h, _p: (True, [gates.Verdict("oracle", True)]),
        commit=commit,
        accumulate_valid_positive=True,
    )
    assert outcome.status == "measured_null"
    assert "FUTILE" in " ".join(outcome.reasons)
    commit.assert_not_called()

    with pytest.raises(ak_loop.RunAborted, match="not decisive"):
        ak_run.refuse_uncalibrated_keep(comp.surface, True, comp)


def test_serving_futility_reschedule_waits_for_complete_pair_2(monkeypatch):
    recipe, launch, requests, row, _calls = _floor(monkeypatch)
    rule = futility.Rule(sigma_pair_pct=0.2, bar_pct=row["floor_pct"], z=futility.Z_SERVING)
    state = {"calls": 0, "failed_once": False}

    def measure(recipe_, build, port, *, evidence, **kwargs):
        state["calls"] += 1
        # Fail once on the 4th launch (2nd arm of pair 2) to exercise reschedule continuation.
        if state["calls"] == 4 and not state["failed_once"]:
            state["failed_once"] = True
            raise serving.MeasurementInvalid("transient invalid arm", {"reason": "transient"})
        evidence.append(
            {
                "schema": serving.RESIDENCY_SCHEMA,
                "backend": "cpu",
                "status": "not_applicable",
                "window_start": time.time(),
                "window_end": time.time(),
                "samples": 0,
            }
        )
        return 8.0 if str(build) == "/candidate" else 10.0

    monkeypatch.setattr(serving, "_measure_once", measure)
    try:
        serving.compare(
            recipe,
            BUILD,
            Path("/candidate"),
            pairs=5,
            floor_pct=row["floor_pct"],
            floor_unit=serving.CALIBRATION_UNIT,
            floor_record=row,
            instrument=serving.MATCHED_INSTRUMENT,
            anchor_resolved_recipe=launch,
            candidate_resolved_recipe=_resolve(recipe, backend="cpu", build=Path("/candidate")),
            frozen_requests=requests,
            floor_request_digest=serving.request_digest(recipe, requests),
            futility=rule,
        )
        pytest.fail("expected MeasurementInvalid on pair 2 arm 2")
    except serving.MeasurementInvalid as exc:
        assert exc.reschedule is not None
        out = exc.reschedule()

    assert out["stop_reason"] == "futility"
    assert out["pairs_run"] == 2 and len(out["anchor_samples"]) == 2
    assert out["decisive"] is False
    assert serving.comparison_instrument_matches(out, instrument=serving.MATCHED_INSTRUMENT, pairs=5)


def test_comparison_instrument_matches_accepts_futility_and_rejects_tampering():
    rule = futility.Rule(sigma_pair_pct=0.8, bar_pct=2.0, z=futility.Z_SERVING)
    plan = serving._matched_plan(5, futility=rule.plan())
    valid = {"schema": "epyc.autokernel.serving_ab.v2", "pairs": 5, "measurement_plan": plan}
    assert serving.comparison_instrument_matches(valid, instrument=serving.MATCHED_INSTRUMENT, pairs=5)

    for bad_plan in (
        {**plan, "stopping": "fixed_pairs"},
        {**plan, "futility": {**plan["futility"], "stop_on_answer": True}},
        {**plan, "futility": {**plan["futility"], "schema": "wrong.schema"}},
        {**plan, "orders": list(reversed(plan["orders"]))},
    ):
        tampered = {**valid, "measurement_plan": bad_plan}
        assert not serving.comparison_instrument_matches(
            tampered, instrument=serving.MATCHED_INSTRUMENT, pairs=5
        )


def test_bench_futile_stop_never_reaches_refuse_uncalibrated_keep_or_iterate():
    rule = futility.Rule(sigma_pair_pct=0.1, bar_pct=1.0, z=futility.Z_BENCH)

    def _run_once(binary, model, **_):
        val = 100.0 if str(binary) == "/a" else 100.1
        return val, {"resident": True, "peak_vram_bytes": 1 << 31, "peak_kfd_processes": 1}

    with mock.patch.object(bench, "run_once", side_effect=_run_once):
        comp = bench.compare(
            bench.Arm("a", Path("/a")),
            bench.Arm("c", Path("/c")),
            Path("/m.gguf"),
            pp=512,
            tg=0,
            pairs=5,
            noise_floor_pct=1.0,
            warmup_pairs=0,
            futility=rule,
        )
    assert comp.stop_reason == "futility" and comp.decisive is False and comp.effect > 0
    with pytest.raises(ak_loop.RunAborted, match="not decisive"):
        ak_run.refuse_uncalibrated_keep("pp512", True, comp)


def test_uncalibrated_surface_never_builds_futility_rule():
    args = SimpleNamespace(
        futility_looks="on",
        futility_z=None,
        futility_min_pairs=2,
        surface="tg128",
        model=Path("/missing.gguf"),
        store=None,
        bench_kv_type=None,
        serving_instrument=serving.MATCHED_INSTRUMENT,
    )
    assert ak_run._futility_rule(args, None, on_bench=True) is None
    assert ak_run._futility_rule(args, 1.5, on_bench=True) is None
    assert ak_run._futility_rule(args, 1.5, record={"anchor_samples": [10.0, 10.0], "candidate_samples": [10.0, 10.0]}) is None


def test_runtime_contracts_helper_all_true():
    contracts = mod.verify_runtime_contracts()
    assert all(contracts.values()), contracts
