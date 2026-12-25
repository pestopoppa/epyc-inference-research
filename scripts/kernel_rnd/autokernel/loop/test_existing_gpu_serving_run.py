"""Existing pool/git/keep owners; all hardware/provider observations are synthetic."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from . import (campaign, legacy_targets, run, scheduling,
               serial_run, serial_scheduling)
from ..loop_test_support.campaign_fixtures import _manifest as _campaign, _registry, _target
from ..loop_test_support import promotion_targets_fixtures as fixture_module
from ..loop_test_support.existing_gpu_run_fixtures import _inputs, exercise_existing_gpu_pool


_REAL_ROCM_CHECK = run.build_recipe.check_rocm_version
@pytest.fixture(autouse=True)
def synthetic_rocm62(monkeypatch):
    """MOCK_ONLY: this module's GPU/build observations already use synthetic fixtures."""
    monkeypatch.setattr(run.build_recipe, "check_rocm_version",
                        lambda: (True, run.build_recipe.ROCM_VERSION_REQUIRED))


@pytest.mark.parametrize("experimental,calibrate,cor_wins", [
    (True, False, False), (True, True, True), (False, True, True), (False, True, False),
])
def test_existing_gpu_pool_uses_selected_requests_and_original_keep_owners(experimental, calibrate, cor_wins):
    exercise_existing_gpu_pool(experimental, calibrate, cor_wins)


@pytest.mark.parametrize("key,value,accepted", [
    ("gpu_ids", ["ROCm0"], True), ("gpu_ids", ["mi210_0"], True),
    ("gpu_ids", ["ROCm1"], False), ("cpu_logical", [], False),
    ("visibility", "0", True), ("visibility", "1", False), ("visibility", "0,1", False),
])
def test_existing_resource_aliases_and_visibility_are_not_relabelled(key, value, accepted):
    body = _campaign()["resources"]
    environment = {}
    if key == "visibility":
        environment["ROCR_VISIBLE_DEVICES"] = value
    else:
        body[key] = value
    resources = campaign.ResourceRequest.from_dict(body)
    if accepted:
        assert legacy_targets.validate_resources(resources, None, backend="gpu",
                                                  environment=environment) == "0-1"
    else:
        with pytest.raises(legacy_targets.TargetSelectionRefused):
            legacy_targets.validate_resources(resources, None, backend="gpu", environment=environment)


def test_selected_host_claim_failure_restores_original_affinity_without_launching():
    fixture = fixture_module.AnchorKeepFixture()
    fixture.setUp()
    try:
        _, _, _, options, _ = _inputs(fixture, experimental=True)
        real_main = run._main
        affinity = []

        def selected_main(argv):
            full_argv = argv + options
            manifest = serial_run._derived_scheduler_manifest(
                [full_argv], Path(serial_run.option(full_argv, "--resolved-campaign")), 1)
            scheduler_state = scheduling.initial_state(manifest.config, manifest.scheduler_id)
            _state, selection, _index = serial_scheduling.select_target(
                manifest, scheduler_state, ("selected",), now=1.0, stage_number=0)
            selection_path = fixture.root / "scheduler-selection.json"
            selection_path.write_text(json.dumps(selection.to_dict()))
            with mock.patch.object(run.os, "sched_getaffinity", return_value={7, 8}), \
                    mock.patch.object(run.os, "sched_setaffinity", side_effect=lambda pid, cpus:
                                      affinity.append((pid, cpus))), \
                    mock.patch.object(run.workload_contract, "read_census", return_value=SimpleNamespace(
                        n_embd=1536, dominant_quant="Q5_0", quant_label="Q5_0")), \
                    mock.patch.object(run.workload_contract, "read_split_census", return_value=SimpleNamespace(
                        n_embd=1536, dominant_quant="Q5_0", quant_label="Q5_0")), \
                    mock.patch.object(run.claim, "hold_cpu", side_effect=run.claim.ClaimRefused("owned region busy")), \
                    mock.patch.object(run.claim, "hold", side_effect=AssertionError("GPU claim after refusal")), \
                    mock.patch.object(run.pool, "provision", side_effect=AssertionError("launch after refusal")):
                return real_main([*full_argv, "--out", str(fixture.store),
                                  "--scheduler-selection", str(selection_path)])

        with mock.patch.object(run, "main", selected_main), pytest.raises(run.claim.ClaimRefused):
            fixture._run_one_keep()
        assert affinity == [(0, {0, 1}), (0, {7, 8})]
        assert run.status.read(fixture.store)["state"] == "failed"
        marker = json.loads((fixture.store / "loop-preclaim-failure.json").read_text())
        assert marker["schema"] == "epyc.autokernel.preclaim_failure.v1"
        recorded_selection = scheduling.Selection.from_dict(json.loads(
            (fixture.root / "scheduler-selection.json").read_text()))
        assert marker["selection_digest"] == recorded_selection.digest
        assert marker["error_type"] == "ClaimRefused"
    finally:
        fixture.doCleanups()


@pytest.mark.parametrize("case", ["unenrolled", "both", "cpu_backend", "missing_requests",
                                  "foreign_model", "foreign_context", "calibration_backend"])
def test_gpu_serving_bad_inputs_refuse_before_startup(case):
    fixture = fixture_module.AnchorKeepFixture()
    fixture.setUp()
    try:
        selected, manifest, _, options, _ = _inputs(fixture, experimental=True)
        argv = ["--worktree", str(fixture.repo), "--anchor-build", str(fixture.startup_anchor),
                "--store", str(fixture.store), *options]
        if case in ("unenrolled", "missing_requests"):
            flag = "--resolved-campaign" if case == "unenrolled" else "--frozen-prompts"
            pos = argv.index(flag)
            del argv[pos:pos + 2]
        elif case == "both":
            argv += ["--cpu-serving-launch", str(fixture.root / "gpu.json")]
        elif case == "cpu_backend":
            argv[argv.index("--gpu-serving-launch")] = "--cpu-serving-launch"
        elif case == "foreign_model":
            argv += ["--model", "/foreign/model"]
        elif case == "calibration_backend":
            argv += ["--cpu-calibrate-serving", "2"]
        else:
            registry = _registry()
            registry["model"]["model-a"].update(path=selected.model.path, sha256=selected.model.sha256)
            resolved = campaign.resolve_manifest(campaign.CampaignManifest.from_dict(_campaign(seeds=[
                _target("selected", backend="gpu", context=4096, concurrency=1)])),
                registry_snapshot=registry)
            (fixture.root / "campaign.json").write_text(json.dumps(resolved.to_dict()))
        with mock.patch.object(run.champion, "verify_startup", side_effect=AssertionError("startup")), \
                pytest.raises(SystemExit) as error:
            run._main(argv)
        assert error.value.code == 2
    finally:
        fixture.doCleanups()


@pytest.mark.parametrize("version", [None, "6.1.0-123"])
def test_gpu_serving_rocm_refusal_precedes_startup(version, tmp_path, monkeypatch, capsys):
    fixture = fixture_module.AnchorKeepFixture()
    fixture.setUp()
    try:
        _, _, _, options, _ = _inputs(fixture, experimental=True)
        version_file = tmp_path / "private-ROCm-version"
        if version is not None:
            version_file.write_text(version)
        monkeypatch.setattr(run.build_recipe, "check_rocm_version",
                            lambda: _REAL_ROCM_CHECK(str(version_file)))
        argv = ["--worktree", str(fixture.repo), "--anchor-build", str(fixture.startup_anchor),
                "--store", str(fixture.store), *options]
        # The existing artifact-only verification precedes this parser check; no
        # hardware claim or execution may begin after the invalid version is seen.
        with mock.patch.object(run.champion, "verify_startup", return_value=fixture.tip), \
                mock.patch.object(run.workload_contract, "read_census", return_value=SimpleNamespace(
                    n_embd=1536, dominant_quant="Q5_0", quant_label="Q5_0")), \
                mock.patch.object(run.workload_contract, "read_split_census", return_value=SimpleNamespace(
                    n_embd=1536, dominant_quant="Q5_0", quant_label="Q5_0")), \
                mock.patch.object(run.gates, "compiles", side_effect=AssertionError("build")), \
                mock.patch.object(run.claim, "hold", side_effect=AssertionError("GPU claim")), \
                mock.patch.object(run.claim, "hold_cpu", side_effect=AssertionError("CPU claim")), \
                mock.patch.object(run.pool, "provision", side_effect=AssertionError("pool startup")), \
                pytest.raises(SystemExit) as error:
            run._main(argv)
        assert error.value.code == 2
        message = capsys.readouterr().err
        assert f"requires ROCm {run.build_recipe.ROCM_VERSION_REQUIRED}" in message
        assert ("host reports unreadable:" if version is None else f"host reports {version}") in message
    finally:
        fixture.doCleanups()


def test_gpu_serving_without_fixture_actor_override_refuses_before_execution(capsys):
    fixture = fixture_module.AnchorKeepFixture()
    fixture.setUp()
    try:
        _, _, _, options, _ = _inputs(fixture, experimental=True)
        position = options.index("--allow-untested-actor-seats")
        del options[position:position + 2]
        argv = ["--worktree", str(fixture.repo), "--anchor-build", str(fixture.startup_anchor),
                "--store", str(fixture.store), *options]
        with mock.patch.object(run.champion, "verify_startup", return_value=fixture.tip), \
                mock.patch.object(run.workload_contract, "read_census", return_value=SimpleNamespace(
                    n_embd=1536, dominant_quant="Q5_0", quant_label="Q5_0")), \
                mock.patch.object(run.workload_contract, "read_split_census", return_value=SimpleNamespace(
                    n_embd=1536, dominant_quant="Q5_0", quant_label="Q5_0")), \
                mock.patch.object(run.gates, "compiles", side_effect=AssertionError("build")), \
                mock.patch.object(run.claim, "hold", side_effect=AssertionError("GPU claim")), \
                mock.patch.object(run.claim, "hold_cpu", side_effect=AssertionError("CPU claim")), \
                mock.patch.object(run.pool, "provision", side_effect=AssertionError("pool startup")), \
                pytest.raises(SystemExit) as error:
            run._main(argv)
        assert error.value.code == 2
        assert "actor wire gate refused: no passing actor wire record" in capsys.readouterr().err
        assert (fixture.store / "actor-wire-request.json").is_file()
        assert not (fixture.store / "loop-run.json").exists()
    finally:
        fixture.doCleanups()


@pytest.mark.parametrize("profile_status", ["observed", "measurement_invalid"])
def test_gpu_profile_diagnostics_preserve_capture_and_numeric_outcome(monkeypatch, profile_status):
    original = run.serving_beliefs.annotate
    retained = []

    def profile(*args, **kwargs):
        if not str(kwargs.get("anchor_commit", "")).startswith("candidate:"):
            raise run.hotspots.ProfileFailed("synthetic startup profile unavailable")
        if profile_status == "measurement_invalid":
            raise run.loop.MeasurementInvalid("synthetic invalid profile", {"fixture": True})
        return {"record": "synthetic-trace", "key": "fixture",
                "launch_weighted": {"status": "fixture", "kernels": []}}, []

    def annotate(row, fields):
        result = original(row, fields)
        if "candidate_serving_profile" in fields:
            retained.append(result)
            assert result["candidate_serving_profile"]["status"] == profile_status
            assert result["belief_capture"]["inputs"] == row["belief_capture"]["inputs"]
            assert {k: result[k] for k in row if k != "belief_capture"} == {
                k: v for k, v in row.items() if k != "belief_capture"}
        return result

    monkeypatch.setattr(run.hotspots, "serving_profile", profile)
    monkeypatch.setattr(run.serving_beliefs, "annotate", annotate)
    test_existing_gpu_pool_uses_selected_requests_and_original_keep_owners(True, False, False)
    assert retained
