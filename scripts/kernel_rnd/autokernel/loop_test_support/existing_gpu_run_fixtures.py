"""Shared existing gpu run fixtures."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from ..evaluator import devices
from ..execution import device_sampler as ds
from ..loop import campaign, gates, pool, run, serial_run, serving
from ..loop import resolved_recipe as rr
from . import campaign_fixtures as _campaign
from . import glm_frozen_requests_fixtures as _glm_frozen_requests
from . import promotion_targets_fixtures as fixture_module
from . import resolved_recipe_fixtures as _resolved_recipe

_SYNTHETIC_ACTOR_REASON = "MOCK_ONLY: this unit fixture replaces planners and critics"


def _inputs(fixture, *, experimental):
    model = fixture.root / f"{run.bench.MEASURED_FLOOR_MODEL_STEM}.gguf"
    branch = "ak/experimental/gpu-serving" if experimental else run.champion.CANONICAL_BRANCH
    if experimental:
        run._git(fixture.repo, "checkout", "-b", branch)
    recipe = serving.Recipe(name="selected-gpu", model=str(model), np=1, ctx=8192,
                            n_predict=512, temperature=0.0, top_k=1, cpu_list=None)

    def install(build):
        binary_dir = Path(build) / "bin"
        binary_dir.mkdir(parents=True, exist_ok=True)
        for name in ("llama-server", "libggml-hip.so"):
            (binary_dir / name).write_bytes(b"synthetic-not-executed-" + Path(build).name.encode())

    install(fixture.startup_anchor)

    def identity(role, path):
        return rr.ArtifactDigest(role, str(path), hashlib.sha256(path.read_bytes()).hexdigest()).to_dict()

    build = fixture.startup_anchor
    selected = rr.resolve_canonical_launch(
        recipe, build_dir=build, command_argv=recipe.server_argv(build, 18311), topology_prefix=(),
        launch_environment={"LD_LIBRARY_PATH": str(build / "bin")},
        artifact_identities={"model": identity("model", model), "drafter": None,
            "executable": identity("executable", build / "bin/llama-server"),
            "dsos": [identity("dso", build / "bin/libggml-hip.so")]},
        backend="gpu", environment_policy=_resolved_recipe._policy(), port=18311,
        runtime_binary_dir=str(build / "bin"), runtime_ld_paths=(str(build / "bin"),),
        provenance={"export_sha256": "a" * 64, "instance_mode": "full",
                    "source:fixture": "synthetic observations, no hardware"})
    registry = _campaign._registry()
    registry["model"]["model-a"].update(path=str(model), sha256=selected.model.sha256)
    target = _campaign._target("selected", backend="gpu", context=recipe.ctx, concurrency=recipe.np)
    target.update(speculation=selected.capability.speculation, env={})
    resolved = campaign.resolve_manifest(campaign.CampaignManifest.from_dict(
        _campaign._manifest(**{"seeds" if experimental else "production": [target]})),
        registry_snapshot=registry)
    manifest = _glm_frozen_requests._manifest(_glm_frozen_requests._request())
    paths = {"--gpu-serving-launch": ("gpu.json", selected.to_dict()),
             "--frozen-prompts": ("prompts.json", manifest.to_dict()),
             "--resolved-campaign": ("campaign.json", resolved.to_dict())}
    argv = ["--target-id", "selected", "--serving-pairs", "2",
            "--allow-untested-actor-seats", _SYNTHETIC_ACTOR_REASON]
    for flag, (name, body) in paths.items():
        path = fixture.root / name
        path.write_text(json.dumps(body))
        argv += [flag, str(path)]
    if experimental:
        argv += ["--experimental-branch", branch]
    return selected, manifest, resolved, argv, install


def exercise_existing_gpu_pool(
        experimental, calibrate, cor_wins):
    fixture = fixture_module.AnchorKeepFixture()
    fixture.setUp()
    try:
        selected, manifest, resolved, options, install = _inputs(fixture, experimental=experimental)
        requests = manifest.requests(("glm-fixed2029",), selected.template)
        measured, held, bench_calls, calibration_calls, cpu_held, affinities = [], [], [], [], [], []
        original_main, original_calibrate = run._main, serving.calibrate_floor
        real_compare = serving.compare
        comparisons = []
        whole_comparisons = []
        original_whole_rate = [None]

        @contextmanager
        def hold(*, gpu_quiet_path=None):
            assert cpu_held[-1] is True
            held.append(True)
            try:
                yield {"device_id": "synthetic-GPU-claim"}
            finally:
                held.append(False)

        @contextmanager
        def hold_host(cpus):
            assert cpus == "0-1"
            cpu_held.append(True)
            try:
                yield {"device_id": "synthetic-host-claim"}
            finally:
                cpu_held.append(False)

        def observe(recipe, build, port, *, resolved_recipe, frozen_requests, evidence, **kwargs):
            assert held[-1] is True
            assert frozen_requests == requests
            assert resolved_recipe.backend == "gpu"
            resolved_recipe.validate_launch(recipe, build, port)
            assert resolved_recipe.executable.sha256 == hashlib.sha256(
                (Path(build) / "bin/llama-server").read_bytes()).hexdigest()
            measured.append((Path(build), resolved_recipe))
            evidence.append({"schema": serving.RESIDENCY_SCHEMA, "backend": "gpu",
                             "status": "unavailable", "window_start": 1.0, "window_end": 2.0,
                             "reason": "synthetic observation boundary; no hardware sampled"})
            # These are explicitly synthetic rates, not invented GPU residency.
            if Path(build) == fixture.startup_anchor:
                return 10.0
            if Path(build).name == "lane0-build":
                return 11.0
            if original_whole_rate[0] is not None:
                return original_whole_rate[0]
            return 12.0 if cor_wins else 9.0  # promoted and same-source guard both agree

        def calibrate_original(*args, **kwargs):
            calibration_calls.append(kwargs)
            return original_calibrate(*args, **kwargs)

        def compare_original(*args, **kwargs):
            whole = (Path(args[1]) == fixture.startup_anchor
                     and Path(args[2]) == fixture.store / "anchor-gen-002")
            if whole:
                whole_comparisons.append((args, kwargs, None))
                # Both controls retain a positive ORIGINAL whole-bundle screen.
                # The later serving gate is a separate original observation;
                # divergence must not instead trigger the earlier twice-negative
                # interaction rollback (which correctly restores the prior tip).
                original_whole_rate[0] = (12.0 if len(whole_comparisons) == 1 or cor_wins else 9.0)
            try:
                row = real_compare(*args, **kwargs)
            finally:
                original_whole_rate[0] = None
            if whole:
                whole_comparisons[-1] = (args, kwargs, row)
            comparisons.append((args, kwargs, row))
            return row

        def gpu_main(argv):
            base_compile = gates.compiles

            def compile_gpu(*args, **kwargs):
                assert held[-1] is True
                assert dict(kwargs["cmake_defines"])["GGML_HIP"] == "ON"
                assert "llama-server" in kwargs["targets"]
                assert kwargs["cpu_list"] == "0-1" and kwargs["jobs"] <= resolved.resources.build_jobs
                result = base_compile(*args, **kwargs)
                install(args[1])
                return result

            def bench_auxiliary(a, c, model, **kwargs):
                assert not experimental
                assert a.name == "champion_of_record"  # never candidate measurement or guard
                assert kwargs["surface"] == "pp512" and kwargs["noise_floor_pct"] == 99.0
                bench_calls.append((a, c, kwargs))
                return run.bench.Comparison(surface="pp512", anchor_samples=[10.0] * 2,
                    candidate_samples=[11.0] * 2, effect=.1, estimator="median_over_median",
                    pairs=2, noise_floor_pct=99.0, residency={}, calibrated=True)

            argv += options + ["--out", str(fixture.root / "result"),
                               "--accumulate-bench-every-keeps", "1"]
            if calibrate:
                argv += ["--gpu-calibrate-serving", "2"]
            with mock.patch.object(gates, "compiles", compile_gpu), \
                    mock.patch.object(run.claim, "hold", hold), \
                    mock.patch.object(run.claim, "hold_cpu", hold_host), \
                    mock.patch.object(run.os, "sched_getaffinity", return_value={3, 4}), \
                    mock.patch.object(run.os, "sched_setaffinity", side_effect=lambda pid, cpus:
                                      affinities.append((pid, cpus))), \
                    mock.patch.object(run, "noise_floor_pct", return_value=99.0), \
                    mock.patch.object(run.workload_contract, "read_census", return_value=SimpleNamespace(
                        n_embd=1536, dominant_quant="Q5_0", quant_label="Q5_0")), \
                    mock.patch.object(run.workload_contract, "read_split_census", return_value=SimpleNamespace(
                        n_embd=1536, dominant_quant="Q5_0", quant_label="Q5_0")), \
                    mock.patch.object(run.workload_contract, "verify_workload", side_effect=AssertionError(
                        "selected serving is not legacy production K-quant screen")), \
                    mock.patch.object(run.bench, "compare", bench_auxiliary), \
                    mock.patch.object(run.hotspots, "profile", side_effect=AssertionError("wrong profile")), \
                    mock.patch.object(serving, "_measure_once", observe), \
                    mock.patch.object(serving, "calibrate_floor", calibrate_original), \
                    mock.patch.object(serving, "compare", compare_original), \
                    mock.patch.object(pool, "prune_anchor_generations", return_value=pool.PruneReport("complete")):
                rc = original_main(argv)
                receipt = fixture.root / "result/loop-continuation.json"
                prior, _ = serial_run.load_completed(receipt, expected_argv=argv,
                                                     expected_binding=serial_run.input_binding(argv))
                assert "--gpu-serving-launch" in prior["binding"]["documents"]
                assert prior["selected_target"]["scope"] == "gpu_serving_selected_workload"
                before = (len(measured), len(calibration_calls), len(held))
                # Fresh main parses the original receipt, verifies/rebinds the actual
                # retained anchor and reopens the request floor. Dry-run must not
                # rebuild, recalibrate or acquire another claim merely to switch back.
                assert original_main(argv + ["--resume-run", str(receipt), "--dry-run",
                                             "--out", str(fixture.root / "resume")]) == 0
                assert (len(measured), len(calibration_calls), len(held)) == before
                return rc

        with mock.patch.object(run, "main", gpu_main):
            rc, builds, planners, _, log = fixture._run_one_keep()
        assert rc == 0, log
        assert held == [True, False]
        assert cpu_held == [True, False] and affinities == [(0, {0, 1}), (0, {3, 4})]
        # Missing exact request floors prepare automatically; the explicit option
        # remains an override, not a prerequisite for this selected GPU target.
        assert len(calibration_calls) == 1
        assert calibration_calls[0]["samples"] == 2
        result = json.loads((fixture.root / "result/loop-run.json").read_text())
        assert result["actor_wire_gate"]["status"] == "OVERRIDDEN"
        assert result["actor_wire_gate"]["override_reason"] == _SYNTHETIC_ACTOR_REASON
        outcome = result["iterations"][0]
        assert outcome["status"] == "kept"
        row = outcome["comparison"]
        assert "candidate_serving_profile" in row
        capture = row["belief_capture"]
        assert run.serving_beliefs.finish(row, capture["inputs"]) == capture
        assert "belief_capture_error" not in row
        export = fixture.store / "serving-beliefs" / f"{capture['capture_id']}.json"
        assert export.is_file()
        from . import serving_beliefs_fixtures as _serving_beliefs
        with pytest.MonkeyPatch.context() as integration_patch:
            reader = _serving_beliefs._strict_reader(integration_patch, required=False)
            if reader is not None:
                projected, = _serving_beliefs._read_final(reader, export)
                assert reader.project_v2(projected).value == row["candidate_tok_s"]
        assert row["request_digest"] == serving.request_digest(selected.template, requests)
        assert row["noise_floor_pct"] == 0.0  # never bench's 99%
        assert row["pairs"] == result["pairs"] == 2
        assert row["decisive"] is True
        assert row["baseline_scope"] == ("experimental_candidate_not_champion" if experimental
                                         else "canonical_candidate_vs_current_anchor")
        context = planners[0].contexts[0]
        assert "CPU EXPERIMENTAL TARGET" not in context["program"]
        assert context["target"]["scope"] == "selected GPU serving workload"
        assert context["target"]["recipe"]["backend"] == "gpu"
        assert context["target"]["enrollment"] == result["target"] == run.status.read(fixture.store)["target"]
        assert result["target"]["original_target"] == resolved.targets[0].to_dict()
        assert result["target"]["scope"] == "gpu_serving_selected_workload"
        assert run.status.read(fixture.store)["gpu"]["device_seconds_under_load"] is None
        assert not bench_calls  # Selected serving COR uses the original serving instrument.
        # Higher tokens/s is better. The ORIGINAL whole-bundle screen must clear
        # its own bar before this fixture can exercise the later serving gate.
        whole_row = whole_comparisons[0][2]
        assert whole_row["anchor_tok_s"] == 10.0
        assert whole_row["candidate_tok_s"] == 12.0
        assert whole_row["effect"] == pytest.approx(.2)
        assert whole_row["effect_pct"] >= whole_row["noise_floor_pct"]
        assert whole_row["decisive"] is True
        original_bundle = [json.loads(path.read_text()) for path in
                           (fixture.store / "accumulator-comparisons").glob("*.json")]
        initial, = [item for item in original_bundle if item.get("phase") == "initial"]
        # The loop's ServingComparison retains the observation plus these two
        # target-wrapper fields; neither changes the measured rates or effect.
        retained = initial["comparison"]
        assert {key: retained[key] for key in whole_row} == whole_row
        assert set(retained) - set(whole_row) == {"surface", "baseline_scope"}
        assert retained["surface"] == "serving:selected-gpu"
        assert retained["baseline_scope"] == ("experimental_candidate_not_champion" if experimental
                                               else "canonical_candidate_vs_current_anchor")
        assert not [item for item in original_bundle if item.get("outcome") == "interaction_regression"]
        if experimental:
            # Experimental continuations record their COR too (2026-09-26): the next
            # batch resumes the protected serving A-arm, never the relabelled tip.
            cor = result["continuation"]["cor_anchor"]
            assert cor is not None and Path(cor["path"]).is_dir()
            assert len(cor["commit"]) == 40
            assert run._git(fixture.repo, "rev-parse", run.champion.CANONICAL_BRANCH) == fixture.tip
        else:
            # Original whole-COR gate runs separately; a marginal keep never promotes it by itself.
            cor_comparison = comparisons[-1]
            assert cor_comparison[0][1] == fixture.startup_anchor
            assert cor_comparison[0][2] == fixture.store / "anchor-gen-002"
            assert cor_comparison[1]["anchor_resolved_recipe"].build_dir == str(fixture.startup_anchor)
            assert cor_comparison[1]["candidate_resolved_recipe"].build_dir == str(fixture.store / "anchor-gen-002")
            assert cor_comparison[1]["frozen_requests"] == requests
            cor = result["continuation"]["cor_anchor"]
            assert cor["commit"] == (run._git(fixture.repo, "rev-parse", "HEAD") if cor_wins else fixture.tip)
            assert len(whole_comparisons) == 2
            gate_row = cor_comparison[2]
            assert gate_row["anchor_tok_s"] == 10.0
            assert gate_row["candidate_tok_s"] == (12.0 if cor_wins else 9.0)
            assert gate_row["effect"] == pytest.approx(.2 if cor_wins else -.1)
            assert abs(gate_row["effect_pct"]) >= gate_row["noise_floor_pct"]
            assert gate_row["decisive"] is True
        assert len(builds) == 3
        assert measured and all(path.exists() for path, _ in measured)
    finally:
        fixture.doCleanups()


def device_body(*, clock=1700, count=3, offsets=None):
    samples = tuple(ds.TimedDeviceStateSample(float(offset),
        devices.DeviceStateSample(clock, 1200, 100, 60, True))
        for offset in (range(1, count + 1) if offsets is None else offsets))
    receipt = ds.DeviceSamplingReceipt("original-fixture", "ROCm0", "synthetic-device",
        "2026-09-10T00:00:00Z", "2026-09-10T00:00:04Z", 1, 4, ("synthetic-reader",), samples)
    return {"gpu_device": {"receipt": receipt.to_dict(), "error": None,
        "started_monotonic_s": 10, "ended_monotonic_s": 14}}
