"""Prospective process-pair instrument; synthetic rates and tiny HTTP children only."""
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import socket
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from . import archive, bench, claim, cpu_profile, loop, pool, run, serving
from ..loop_test_support.resolved_recipe_fixtures import BUILD, _resolve
from ..loop_test_support.legacy_cpu_serving_fixtures import _requests, _server
from ..loop_test_support.serving_residency_fixtures import _proof, _sampler_class

MODE = {"instrument": serving.MATCHED_INSTRUMENT, "pairs": 5}


@pytest.fixture(autouse=True)
def _isolated_gpu_exclusion(tmp_path, monkeypatch):
    """Synthetic CPU windows must not wait on the host's real MI210 runner."""
    monkeypatch.setattr(claim, "DEVICE_LOCK", tmp_path / "mi210.lock")


def _inputs():
    recipe = serving.Recipe(name="matched", model="/fixture-model", device="none", ngl=0, np=1, temperature=0.6)
    return recipe, _resolve(recipe, backend="cpu"), (("p", b'{"prompt":[1],"n_predict":8}'),)


def _measure(calls):
    def measure(recipe, build, port, *, evidence, **kwargs):
        started = time.time()
        calls.append((str(build), kwargs["frozen_requests"]))
        evidence.append({"schema": serving.RESIDENCY_SCHEMA, "backend": "cpu",
                         "status": "not_applicable", "window_start": started,
                         "window_end": time.time(), "samples": 0})
        return 10 + len(calls) / 1000  # monotone: no modulo discontinuity for the AKX-FLOOR-REMEASURE-1 outlier guard
    return measure


def _floor(monkeypatch):
    recipe, launch, requests = _inputs()
    calls = []
    monkeypatch.setattr(serving, "_measure_once", _measure(calls))
    row = serving.calibrate_floor(recipe, BUILD, samples=24, resolved_recipe=launch,
                                  frozen_requests=requests, **MODE)
    return recipe, launch, requests, row, calls


def test_24_original_pairs_48_launches_replay_five_pair_scalar_and_keep_v1(tmp_path, monkeypatch):
    recipe, launch, requests, row, calls = _floor(monkeypatch)
    assert len(calls) == row["process_launches"] == 48
    assert row["calibration_pairs"] == 24 and row["comparison_pairs"] == 5
    assert row["floor_pct"] == bench.bootstrap_floor(row["anchor_samples"], row["candidate_samples"], ks=(5,))[5]
    assert row["interval"]["level"] == .95 and row["unit"] == "process"
    assert sum(order[0] == "anchor" for order in row["calibration_plan"]["orders"]) == 12
    legacy = serving.write_floor(tmp_path, recipe, {"floor_pct": 7.801, "n": 5,
        "recipe_hash": recipe.recipe_hash, "request_digest": serving.request_digest(recipe, requests)},
        frozen_requests=requests, unit=serving.CALIBRATION_UNIT)
    original = legacy.read_bytes()
    path = serving.write_floor(tmp_path, recipe, row, frozen_requests=requests,
                               unit=serving.CALIBRATION_UNIT, **MODE)
    reading = serving.load_floor(tmp_path, recipe, frozen_requests=requests, **MODE)
    assert reading.row == row and path != legacy and legacy.read_bytes() == original
    assert serving.load_floor(tmp_path, recipe, frozen_requests=requests).floor_pct == 7.801
    out = serving.compare(recipe, BUILD, BUILD, pairs=5, floor_pct=reading.floor_pct,
        floor_unit=reading.unit,
        floor_record=reading.row, instrument=serving.MATCHED_INSTRUMENT,
        anchor_resolved_recipe=launch, candidate_resolved_recipe=launch, frozen_requests=requests,
        floor_request_digest=reading.request_digest)
    assert len(calls) == 58 and out["schema"] == "epyc.autokernel.serving_ab.v2"
    assert out["floor_sha256"] == row["content_sha256"]
    assert out["decisive"] == (abs(out["effect"]) * 100 >= row["floor_pct"])
    assert all(request == requests for _, request in calls)
    assert len(out["launch_membership"]) == 10
    assert out["belief_capture"]["schema"] == "epyc.vidya.legacy_serving_capture.v3"


@pytest.mark.parametrize("change", ["unit", "count", "interval", "sample", "scalar", "recipe"])
def test_incompatible_or_rehashed_changed_floor_refused_before_launch(monkeypatch, change):
    recipe, launch, requests, row, calls = _floor(monkeypatch)
    if change == "unit":
        row["unit"] = "arm"
    elif change == "count":
        row["comparison_pairs"] = 3
    elif change == "interval":
        row["interval"]["high_pct"] += 1
    elif change == "sample":
        row["anchor_samples"] = [value * 2 for value in row["anchor_samples"]]
    elif change == "scalar":
        row["floor_pct"] += 1
    else:
        row["recipe_hash"] = "0" * 64
    row["content_sha256"] = serving._digest({k: v for k, v in row.items() if k != "content_sha256"})
    with pytest.raises(serving.ServingFloorMismatch):
        serving.compare(recipe, BUILD, BUILD, pairs=5, floor_pct=row["floor_pct"], floor_record=row,
            floor_unit=row["unit"],
            instrument=serving.MATCHED_INSTRUMENT, anchor_resolved_recipe=launch,
            candidate_resolved_recipe=launch, frozen_requests=requests,
            floor_request_digest=serving.request_digest(recipe, requests))
    assert len(calls) == 48


def test_ba_invalid_arm_resumes_ordinal_without_repeating_valid_arm(monkeypatch):
    recipe, anchor, requests = _inputs()
    candidate = _resolve(recipe, backend="cpu", build=Path("/candidate"))
    plan = serving._matched_plan(2, seed="1" * 32)
    original_plan = serving._matched_plan
    monkeypatch.setattr(serving, "_matched_plan", lambda n, seed=None: original_plan(n, seed="1" * 32))
    target = next(2 * i + 1 for i, order in enumerate(plan["orders"]) if order[0] == "candidate")
    calls, values = [], []
    def measure(recipe, build, port, *, evidence, **kwargs):
        calls.append("anchor" if build == BUILD else "candidate")
        if len(calls) - 1 == target:
            raise loop.MeasurementInvalid("fixture placement contradiction", {"original": "invalid"})
        evidence.append({"window_start": float(len(calls)), "window_end": float(len(calls)), "status": "unproven"})
        values.append(build)
        return 10.0
    monkeypatch.setattr(serving, "_measure_once", measure)
    with pytest.raises(loop.MeasurementInvalid) as caught:
        run._serving_comparison(lambda: serving.compare(recipe, BUILD, Path("/candidate"), pairs=2,
            floor_pct=None, instrument=serving.MATCHED_INSTRUMENT, anchor_resolved_recipe=anchor,
            candidate_resolved_recipe=candidate, frozen_requests=requests), "fixture")
    assert caught.value.record["failed_ordinal"] == target
    assert caught.value.record["measurement_plan"] == plan
    result = caught.value.reschedule()
    assert isinstance(result, run.ServingComparison) and result.effect == 0
    assert len(values) == 4 and len(calls) == 5
    assert calls == [arm for order in plan["orders"] for arm in order][:target + 1] + \
        [arm for order in plan["orders"] for arm in order][target:]
    assert [row["ordinal"] for row in result.row["launch_membership"]] == list(range(4))


def test_failed_slot_retains_launch_and_matched_comparison_coordinates(monkeypatch):
    recipe, anchor, requests = _inputs()
    candidate = _resolve(recipe, backend="cpu", build=Path("/candidate"))
    calls = []

    def measure(recipe, build, port, *, evidence, **kwargs):
        arm = "anchor" if build == BUILD else "candidate"
        calls.append(arm)
        residency = {"window_start": float(len(calls)),
                     "window_end": float(len(calls)), "status": "unproven"}
        evidence.append(residency)
        if len(calls) == 2:
            raise serving.ServerDied("fixture slot failed", {
                "schema": "epyc.autokernel.serving_observation.v1",
                "process_pid": 123, "requests": [{"slot_index": 0,
                    "error": "TimeoutError: fixture"}], "residency": residency,
                "teardown": "terminated", "failure": "ServerDied: fixture slot failed"})
        return 10.0

    monkeypatch.setattr(serving, "_measure_once", measure)
    with pytest.raises(serving.ServerDied) as caught:
        serving.compare(recipe, BUILD, Path("/candidate"), pairs=2,
            floor_pct=None, instrument=serving.MATCHED_INSTRUMENT,
            anchor_resolved_recipe=anchor, candidate_resolved_recipe=candidate,
            frozen_requests=requests)
    failure = caught.value.record
    assert failure["schema"] == "epyc.autokernel.serving_failed_comparison.v2"
    assert failure["status"] == "bench_failed"
    assert failure["failed_ordinal"] == 1
    assert failure["failed_arm"] == calls[1]
    assert failure["failed_launch"]["requests"][0]["error"] == "TimeoutError: fixture"
    assert sum(map(len, (failure["anchor_raw_samples"],
                        failure["candidate_raw_samples"]))) == 1
    assert len(failure["launch_membership"]) == 1
    assert sum(map(len, (failure["anchor_residency"],
                        failure["candidate_residency"]))) == 2


def test_actual_http_counterbalanced_requests_archive_and_teardown(tmp_path, monkeypatch):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    model = tmp_path / "not-a-model"
    model.write_bytes(b"no inference")
    recipe = serving.Recipe(name="matched-http", model=str(model), device="none", ngl=0,
                            np=2, n_predict=8, cpu_list=None, temperature=0.6)
    anchor, a_log, a_pids = _server(tmp_path / "anchor", recipe, port, 10.0)
    candidate, c_log, c_pids = _server(tmp_path / "candidate", recipe, port, 12.0)
    monkeypatch.setattr(serving.residency, "Sampler", _sampler_class(_proof(peak=0, median=0, kfd=0)))
    requests = _requests()
    row = serving.compare(recipe, Path(anchor.build_dir), Path(candidate.build_dir), pairs=2,
        floor_pct=None, instrument=serving.MATCHED_INSTRUMENT, port=port,
        anchor_resolved_recipe=anchor, candidate_resolved_recipe=candidate, frozen_requests=requests)
    assert row["effect"] == pytest.approx(.2) and row["decisive"] is None
    assert sorted(row["measurement_plan"]["orders"]) == [["anchor", "candidate"], ["candidate", "anchor"]]
    assert len(row["launch_membership"]) == 4
    expected = sorted(body.hex() for _, body in requests) * 4
    for log in (a_log, c_log):
        assert sorted(json.loads(line) for line in log.read_text().splitlines()) == sorted(expected)
    for log in (a_pids, c_pids):
        pids = [int(line) for line in log.read_text().splitlines()]
        assert len(pids) == 2
        for pid in pids:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    attempt = {"status": "measured_null", "mechanism_id": "synthetic-http", "comparison": row}
    archive.record(tmp_path / "memory", attempt, epoch="fixture", recorded_at="2026-09-10T00:00:00Z",
                   campaign_id="synthetic-http")


@pytest.mark.parametrize("allow_synthetic_actors", [True, False])
def test_actual_run_startup_compare_then_floor_reuse(monkeypatch, allow_synthetic_actors):
    from ..loop_test_support import promotion_targets_fixtures as fixtures
    from .test_cpu_screen import _inputs as cpu_inputs
    fixture = fixtures.AnchorKeepFixture()
    fixture.setUp()
    try:
        launch, prompts, options, _ = cpu_inputs(fixture)
        requests = prompts.requests(("glm-fixed2029",), launch.template)
        calls, comparisons = [], []
        real_main = run._main
        actor_reason = "MOCK_ONLY: matched-serving unit fixture replaces planner and critic"
        @contextmanager
        def hold(*_args, **_quiet): yield {"device_id": "synthetic-cpu-claim"}
        def drive(**kwargs):
            measure = kwargs["make_measure"](SimpleNamespace(build_dir=fixture.startup_anchor))
            comparison = measure(SimpleNamespace(runtime_pair=None), ())
            # same_code_tripwire (5412cae12) wraps the native comparison; the wrapper
            # carries the original unchanged.
            assert isinstance(getattr(comparison, "original", comparison), run.ServingComparison)
            assert comparison.row["measurement_plan"]["instrument"] == serving.MATCHED_INSTRUMENT
            assert comparison.row["request_digest"] == serving.request_digest(
                launch.template, requests)
            assert comparison.row["floor_sha256"]
            assert kwargs["build_context"]()["serving_instrument"] == MODE
            comparisons.append(comparison)
            return pool.PoolResult()
        def invoke(argv):
            argv += options + ["--serving-pairs", "5", "--serving-instrument", serving.MATCHED_INSTRUMENT,
                               "--futility-looks", "off", "--no-node-profile"]   # asserts the fixed-pair call count
            if allow_synthetic_actors:
                argv += ["--allow-untested-actor-seats", actor_reason]
            with mock.patch.object(run.claim, "hold_cpu", hold), \
                    mock.patch.object(run.os, "sched_getaffinity", return_value={0, 1}), \
                    mock.patch.object(run.os, "sched_setaffinity"), \
                    mock.patch.object(run.workload_contract, "read_census", return_value=SimpleNamespace(
                        n_embd=1536, dominant_quant="Q5_0", quant_label="Q5_0")), \
                    mock.patch.object(run.workload_contract, "read_split_census", return_value=SimpleNamespace(
                        n_embd=1536, dominant_quant="Q5_0", quant_label="Q5_0")), \
                    mock.patch.object(cpu_profile, "profile_loop", side_effect=cpu_profile.CpuProfileRefused("fixture")), \
                    mock.patch.object(serving, "_measure_once", _measure(calls)), \
                    mock.patch.object(pool, "provision", return_value=[]), \
                    mock.patch.object(pool, "drive", drive):
                with ExitStack() as refused_actions:
                    if not allow_synthetic_actors:
                        for owner, name in ((run.claim, "hold_cpu"), (run.gates, "compiles"),
                                            (pool, "provision"), (pool, "drive")):
                            refused_actions.enter_context(mock.patch.object(
                                owner, name, side_effect=AssertionError(
                                    "unqualified actors must refuse before build/claim/pool")))
                    return real_main(argv)
        with mock.patch.object(run, "main", invoke):
            if not allow_synthetic_actors:
                with pytest.raises(SystemExit, match="2"):
                    fixture._run_one_keep(allow_untested_actors=False)  # aa2143357
                assert (fixture.store / "actor-wire-request.json").is_file()
                assert not (fixture.store / "loop-run.json").exists()
                assert calls == comparisons == []
                return
            assert fixture._run_one_keep()[0] == 0
            gate = json.loads((fixture.store / "loop-run.json").read_text())["actor_wire_gate"]
            assert gate["status"] == "OVERRIDDEN" and gate["override_reason"] == actor_reason
            assert len(calls) == 58
            exact_anchor = run._cpu_arm(launch, fixture.startup_anchor)
            floor_store = run._source_floor_store(
                fixture.store, launch.template, exact_anchor,
                instrument=serving.MATCHED_INSTRUMENT)
            path = serving.floor_path(
                floor_store, launch.template, frozen_requests=requests, **MODE)
            original = path.read_bytes()
            assert fixture._run_one_keep()[0] == 0
            assert len(calls) == 68 and path.read_bytes() == original
        assert len(comparisons) == 2
    finally:
        fixture.doCleanups()


@pytest.mark.parametrize("field,value", [("pairs", None), ("pairs", True), ("pairs", 0),
                                         ("seed", []), ("seed", ""), ("seed", "z" * 32)])
def test_malformed_matched_plan_has_controlled_validation_refusal(field, value):
    from . import surface_validation
    row = {"schema": "epyc.autokernel.serving_ab.v2", "pairs": 5,
           "measurement_plan": serving._matched_plan(5)}
    if field == "pairs":
        row["pairs"] = value
    else:
        row["measurement_plan"][field] = value
    with pytest.raises(surface_validation.SurfaceValidationRefused, match="original serving"):
        surface_validation.classify(row, intended_target=False)


def test_actual_matched_keep_validation_reuse_and_other_target_compare():
    from .test_serial_run import test_actual_cpu_keep_cross_target_then_older_history_uses_latest_source
    real_main = run._main
    compared = []
    original_compare = serving.compare
    def compare(*args, **kwargs):
        if kwargs.get("runtime_pair") is not None:
            # Same-binary runtime observation (run.py runtime_pair branch): floorless,
            # observation-only, never a source keep, so it carries no matched instrument.
            row = original_compare(*args, **kwargs)
            compared.append(row)
            return row
        assert kwargs["instrument"] == serving.MATCHED_INSTRUMENT
        if kwargs["floor_pct"] is None:
            # The promoted-anchor integrity A/A is not a source candidate and
            # deliberately does not consume the pending new-anchor floor.
            assert "floor_record" not in kwargs
            assert kwargs.get("floor_request_digest") is None
        else:
            assert kwargs["floor_record"]["comparison_pairs"] == kwargs["pairs"]
            assert kwargs["floor_request_digest"] == serving.request_digest(
                args[0], kwargs["frozen_requests"])
        row = original_compare(*args, **kwargs)
        compared.append(row)
        return row
    def matched(argv):
        return real_main([*argv, "--serving-instrument", serving.MATCHED_INSTRUMENT,
                          "--cpu-calibrate-serving", "24"])
    # The existing test keeps the exact source/build, reuses its original A/B
    # without another launch, then validates a distinct target under its own floor.
    with mock.patch.object(run, "main", matched), mock.patch.object(serving, "compare", compare):
        test_actual_cpu_keep_cross_target_then_older_history_uses_latest_source(False, False)
    assert compared and all(row["schema"] == "epyc.autokernel.serving_ab.v2" for row in compared)


def test_post_keep_refresh_failure_preserves_keep_and_starts_no_candidate_compare():
    from ..loop_test_support.existing_cpu_run_fixtures import (
        run_five_iteration_cpu_fixture,
    )
    real_main = run._main
    original_calibrate = serving.calibrate_floor
    original_compare = serving.compare
    calibrations, comparisons = [], []

    def calibrate(*args, **kwargs):
        calibrations.append((Path(args[1]), kwargs["samples"],
                             kwargs["resolved_recipe"].execution_digest))
        if len(calibrations) == 2:
            raise RuntimeError("injected promoted-anchor calibration failure")
        return original_calibrate(*args, **kwargs)

    def compare(*args, **kwargs):
        comparisons.append((Path(args[1]), Path(args[2]), kwargs["floor_pct"]))
        return original_compare(*args, **kwargs)

    def matched(argv):
        return real_main([*argv, "--serving-instrument", serving.MATCHED_INSTRUMENT,
                          "--cpu-calibrate-serving", "24", "--no-floor-carry-forward"])

    def expect(result, _measured, _builds, fixture, selected):
        assert [row["status"] for row in result["iterations"]] == [
            "measured_null", "measured_null", "measured_null", "kept", "lane_error"]
        refs = result["continuation"]["experimental_source_keeps"]
        assert len(refs) == 1
        receipt = run.surface_fold.reopen_reference(refs[0])
        assert receipt.floor_request_digest == result["iterations"][3]["comparison"]["request_digest"]
        assert result["continuation"]["current_anchor"]["path"] != str(fixture.startup_anchor)
        old_store = run._source_floor_store(
            fixture.store, selected.template, selected,
            instrument=serving.MATCHED_INSTRUMENT)
        promoted = run._cpu_arm(
            selected, Path(result["continuation"]["current_anchor"]["path"]))
        new_store = run._source_floor_store(
            fixture.store, promoted.template, promoted,
            instrument=serving.MATCHED_INSTRUMENT)
        assert list(old_store.rglob("*.json"))
        assert not list(new_store.rglob("*.json"))

    with mock.patch.object(run, "main", matched), \
            mock.patch.object(serving, "calibrate_floor", calibrate), \
            mock.patch.object(serving, "compare", compare):
        run_five_iteration_cpu_fixture(
            False, profile_observer=cpu_profile.CpuProfileRefused("fixture"),
            enrolled_pair=True, expected_claim_cycles=1, result_expectation=expect)

    assert len(calibrations) == 2
    assert [samples for _build, samples, _digest in calibrations] == [24, 24]
    assert calibrations[0][2] != calibrations[1][2]
    # Four admitted source comparisons, then one uncalibrated integrity guard.
    # The failed refresh occurs before the fifth research candidate can launch.
    assert len(comparisons) == 5
    assert [floor for _a, _c, floor in comparisons].count(None) == 1
