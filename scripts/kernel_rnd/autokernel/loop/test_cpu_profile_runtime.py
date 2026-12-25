"""Actual installed CPU producer with synthetic perf/HTTP children; no hardware tests."""
from contextlib import closing
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from . import cpu_profile as cp
from . import resolved_recipe as rr
from . import standalone_inputs as si
from . import measurement_capture as mc
from ..loop_test_support.profile_preparation_runtime_fixtures import _start
from ..loop_test_support.cpu_profile_runtime_fixtures import fixture


def assert_children_gone(events):
    if events.exists():
        for row in events.read_text().splitlines():
            assert not Path(f"/proc/{int(row.split()[1])}").exists(), row


def test_actual_installed_producer_to_settlement_planner_and_restart(tmp_path):
    materialized, registry, target, config, events, request = fixture(tmp_path)
    controller, runtime = _start(materialized, registry)
    try:
        outcome = runtime.tick()
        snapshot = controller.current_verified_profile_result(target)
        assert snapshot is not None, outcome
        assert snapshot["settlement"]["outcome"] == "prerequisite"
        profile = runtime.profile_executor.planner_profiles(time.monotonic())[target]
        assert profile.opportunities == ()
        assert profile.observation_states == ("unknown",)
        assert profile.hotspots and "synthetic_kernel" in profile.hotspots[0]
        with closing(mc.ArtifactStore(Path(config["storage"]))) as store:
            original = cp.reopen_capture(snapshot["profile_event"]["artifact_identity"],
                store=store, config=config, request=request.to_dict())
            sigint_original = copy.deepcopy(cp._plain(original))
            for phase in sigint_original["phases"]:
                for tool in phase["tools"]:
                    tool["returncode"] = -signal.SIGINT
            sigint_artifact = store.write("test-only-normal-sigint", sigint_original)
            cp.reopen_capture(sigint_artifact.to_dict(), store=store, config=config,
                              request=request.to_dict())
            # New content addresses cannot replace any original factual join.
            for changed_fact in ("request", "source", "counter_window", "mapping_device", "response", "raw"):
                altered = copy.deepcopy(cp._plain(original))
                if changed_fact == "request":
                    altered["request_digest"] = "0" * 64
                elif changed_fact == "source":
                    altered["source_closure"]["schema"] = "foreign"
                elif changed_fact == "counter_window":
                    altered["phases"][0]["counter_scope"]["enable_transition"]["sent"] = 1e100
                elif changed_fact == "mapping_device":
                    altered["phases"][0]["target_before"]["loaded_dso_mappings"][0]["artifact"]["dev"] += 1
                elif changed_fact == "response":
                    altered["phases"][0]["response"]["response_hex"] = b'{"stop":false,"timings":{"predicted_n":1}}'.hex()
                else:
                    altered["phases"][0]["script"]["sha256"] = "0" * 64
                forged = store.write("test-only-one-fact:" + changed_fact, altered)
                with pytest.raises(cp.CpuProfileRefused):
                    cp.reopen_capture(forged.to_dict(), store=store, config=config, request=request.to_dict())
        assert len(original["phases"]) == 2
        for phase in original["phases"]:
            record_command = phase["tools"][0]["command"]
            max_size = record_command[record_command.index("--max-size") + 1]
            assert max_size.endswith("B") and max_size[:-1].isdigit()
            controls = phase["counter_scope"]
            assert controls["enable_transition"]["sent"] <= controls["enable_transition"]["acknowledged"] <= phase["response"]["start"]
            assert phase["response"]["end"] <= controls["disable_transition"]["sent"] <= controls["disable_transition"]["acknowledged"]
            assert "not exact request" in controls["scope"]
            assert phase["target_before"]["loaded_dso_mappings"]
            assert phase["target_before"]["loaded_dso_mappings"][0]["observed_path"].endswith(
                "runtime/libggml.so")
            assert phase["target_after"]["argv"] == phase["target_before"]["argv"]
        assert original["processes"]["server"]["ppid"] == original["processes"]["producer"]["pid"]
        assert "not exact CPU cost" in original["limitations"][0]
        before = events.read_text()
    finally:
        runtime.close()
        controller.close()
    assert_children_gone(events)

    # Reconstruct the scheduler from its original immutable startup input.
    restarted = si.materialize(si.StartupManifest.from_dict(materialized.manifest.to_dict()))
    controller, runtime = _start(restarted, registry)
    try:
        assert target in runtime.profile_executor.planner_profiles(time.monotonic())
        assert events.read_text() == before
    finally:
        runtime.close()
        controller.close()


@pytest.mark.parametrize("boundary", ["popen", "identity"])
def test_spawn_failure_keeps_fd_and_direct_child_cleanup_ownership(tmp_path, monkeypatch, boundary):
    _, _, _, config, _, request = fixture(tmp_path)
    created = []
    original_popen = cp.subprocess.Popen
    def launch(*args, **kwargs):
        if boundary == "popen":
            raise OSError("synthetic Popen refusal")
        child = original_popen(*args, **kwargs)
        created.append(child)
        return child
    def identity(pid):
        raise OSError("synthetic identity read refusal")
    with closing(mc.ArtifactStore(Path(config["storage"]))) as store:
        capture = cp.CpuProfileCapture(config=cp.CpuProfileConfig.from_dict(config), request=request.to_dict(), store=store)
        capture.target = {"pid": os.getpid()}
        before = set(os.listdir("/proc/self/fd"))
        monkeypatch.setattr(cp.subprocess, "Popen", launch)
        if boundary == "identity":
            monkeypatch.setattr(cp.wl, "process_identity", identity)
        with pytest.raises((OSError, cp.CpuProfileRefused)):
            capture._spawn("record", "warmup")
        assert not capture.active
        assert set(os.listdir("/proc/self/fd")) == before
        for child in created:
            assert child.poll() is not None
            assert not Path(f"/proc/{child.pid}").exists()


def test_insufficient_aggregate_is_refused_before_any_child(tmp_path):
    _, _, _, config, events, _ = fixture(tmp_path)
    config["budgets"]["max_total_raw_bytes"] = 2 * config["budgets"]["max_raw_file_bytes"]
    with pytest.raises(cp.CpuProfileRefused, match="aggregate"):
        cp.CpuProfileConfig.from_dict(config)
    assert not events.exists()


@pytest.mark.parametrize("failure", ["denied", "bad_ack", "disable_ack", "verbose", "script_stderr", "version"])
def test_tool_failures_retain_failed_terminal_cost_and_cleanup(tmp_path, failure):
    materialized, registry, target, config, events, request = fixture(tmp_path, perf_failure=failure)
    controller, runtime = _start(materialized, registry)
    try:
        runtime.tick()
        assert controller.current_verified_profile_result(target) is None
        assert not runtime.profile_executor.planner_profiles(time.monotonic())
        assert not controller._actor_profile_execution_reservations
        assert len(controller._actor_profile_execution_settlements) == 1
        held, terminal = next(iter(controller._actor_profile_execution_settlements.values()))
        assert terminal.return_code != 0
        assert held.ended_at > held.started_at
    finally:
        runtime.close()
        controller.close()
    assert_children_gone(events)


@pytest.mark.parametrize("failure", ["json", "http", "truncated"])
def test_bad_http_cannot_publish_profile(tmp_path, failure):
    materialized, registry, target, config, events, request = fixture(tmp_path, server_failure=failure)
    controller, runtime = _start(materialized, registry)
    try:
        runtime.tick()
        assert controller.current_verified_profile_result(target) is None
    finally:
        runtime.close()
        controller.close()
    assert_children_gone(events)


def test_natural_eos_is_completed_full_request_not_fixed_generated_length(tmp_path):
    materialized, registry, target, config, events, request = fixture(tmp_path, server_failure="eos")
    controller, runtime = _start(materialized, registry)
    try:
        runtime.tick()
        snapshot = controller.current_verified_profile_result(target)
        assert snapshot is not None
        with closing(mc.ArtifactStore(Path(config["storage"]))) as store:
            original = cp.reopen_capture(snapshot["profile_event"]["artifact_identity"],
                store=store, config=config, request=request.to_dict())
        assert [phase["observed_predicted_n"] for phase in original["phases"]] == [1, 1]
        requested = rr.resolved_recipe_from_dict(config["resolved_recipe"]).template.n_predict
        assert requested > 1
        assert [json.loads(bytes.fromhex(phase["response"]["request_hex"]))["n_predict"]
                for phase in original["phases"]] == [requested, requested]
    finally:
        runtime.close()
        controller.close()
    assert_children_gone(events)


def test_installed_entry_pins_repo_before_foreign_pythonpath(tmp_path):
    """Import the actual entry without executing a profile or model request."""
    foreign = tmp_path / "foreign"
    package = foreign / "scripts/lib"
    package.mkdir(parents=True)
    # Mirror the actual canonical clone: scripts is a namespace package.
    (package / "__init__.py").write_text("")
    (package / "canonical_recipe.py").write_text(
        "raise AssertionError('foreign canonical recipe imported')\n")
    root = Path(cp.__file__).resolve().parents[4]
    entry = root / "scripts/benchmark/run_autokernel_cpu_profile.py"
    code = ("import runpy,sys; runpy.run_path(sys.argv[1],run_name='import_only'); "
            "from autokernel.evaluator import recipes; "
            "print(recipes.canonical_recipe.__file__)")
    environment = dict(os.environ, PYTHONPATH=str(foreign), PYTHONDONTWRITEBYTECODE="1")
    completed = subprocess.run([sys.executable, "-c", code, str(entry)],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    assert Path(completed.stdout.strip()).resolve() == root / "scripts/lib/canonical_recipe.py"
