"""Tiny child program for hermetic serial owner tests."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest import mock

import pytest

from ..loop import run, scheduling, source_loo
from ..loop import serial_run as sr
from ..loop import serial_scheduling as ss
from . import existing_cpu_run_fixtures as cpu_fixture
from . import legacy_targets_fixtures as _legacy_targets
from . import promotion_targets_fixtures as promotion_fixture

CHILD = r'''
import json
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace
from scripts.kernel_rnd.autokernel.loop import serial_run as sr, campaign_cli, legacy_targets
argv = sys.argv[1:]
out = Path(sr.option(argv, "--out"))
target_id = sr.option(argv, "--target-id")
root = out.parents[1]
with (root / "seen.jsonl").open("a") as f:
    f.write(json.dumps({"argv": argv, "pid": __import__('os').getpid()}) + "\n")
mode = (root / "mode").read_text() if (root / "mode").exists() else "good"
if mode == "noisy":
    sys.stdout.write("s" * (sr.MAX_SERIAL_CHILD_LOG_BYTES_PER_STREAM + 17))
    sys.stderr.write("e" * (sr.MAX_SERIAL_CHILD_LOG_BYTES_PER_STREAM + 29))
if mode == "missing":
    sys.exit(0)
if mode == "fail":
    sys.exit(3)
stopped = [False]
signal.signal(signal.SIGTERM, lambda *_args: stopped.__setitem__(0, True))
if mode in {"wait", "stop"}:
    (out / "ready").touch()
    if mode == "stop":
        (root / "STOP").touch()
    until = time.monotonic() + 10
    while not stopped[0] and time.monotonic() < until:
        time.sleep(.01)
resolved = campaign_cli.load_previous(Path(sr.option(argv, "--resolved-campaign")))
cpu = sr.option(argv, "--cpu-serving-launch") is not None
selected = legacy_targets.select_target(resolved, target_id, cpu_serving=cpu)
identity = {"campaign_id": resolved.campaign_id, "request_id": resolved.request_id,
            "manifest_digest": resolved.manifest_digest, "selected_id": target_id,
            "scope": "cpu_serving_selected_workload" if cpu else "legacy_gpu_screen",
            "original_target": selected.to_dict()}
held = None
selection_path = sr.option(argv, "--scheduler-selection")
if selection_path and mode == "original_cost":
    # Actual original private flock/PID/interval writer, no hardware or measurement.
    import fcntl
    from scripts.kernel_rnd.autokernel.loop import claim, scheduling
    from scripts.kernel_rnd.autokernel.loop.measurement_capture import ArtifactStore
    selection = scheduling.Selection.from_dict(json.loads(Path(selection_path).read_text()))
    with (root / "fixture-cost.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        owner = claim.HeldCpuClaim({"device_id": "cpu", "cpu_list": "0"},
            [root / "fixture-cost.lock"],
            region_fraction=selection.proposal.estimated_claims.physical_region_fraction,
            affinity=("0",))
        try:
            time.sleep(.02)
        finally:
            owner._closing()
            fcntl.flock(lock, fcntl.LOCK_UN)
            owner._released_now()
    store = ArtifactStore(out / "held-claim-artifacts")
    try:
        artifact = claim.publish_intervals(store, selection, [owner], target=identity)
    finally:
        store.close()
    held = {"schema": sr.HELD_REFERENCE_SCHEMA, "selection_digest": selection.digest,
            "evidence": artifact.to_dict()}
elif selection_path:
    from scripts.kernel_rnd.autokernel.loop import scheduling, serial_scheduling as ss
    from scripts.kernel_rnd.autokernel.loop.measurement_capture import ArtifactStore
    selection = scheduling.Selection.from_dict(json.loads(Path(selection_path).read_text()))
    if mode == "fail_preclaim":
        (out / "loop-preclaim-failure.json").write_text(json.dumps({
            "schema": "epyc.autokernel.preclaim_failure.v1",
            "selection_digest": selection.digest, "target": identity,
            "error_type": "ClaimRefused"}))
        sys.exit(3)
    proposal = selection.proposal
    def observation(pid, suffix):
        inode = sum(map(ord, suffix))
        return {"observed_at": 1.0, "started_monotonic_s": 1.0,
                "ended_monotonic_s": 1.1, "owner_pid": pid, "error": None,
                "status": "held", "locks": [{"path": "/locks/" + suffix,
                "device": 1, "inode": inode, "path_unchanged": True,
                "owners": [{"pid": pid, "kernel_row": "original"}],
                "same_holder": True}]}
    def component(device, start, end, fraction, suffix, gpu):
        pid = __import__('os').getpid()
        domain = {"kind": "direct_loop", "clock": "monotonic", "pid": pid,
                  "boot_id": "fixture-boot", "process_start_ticks": 1, "error": None}
        opened = observation(pid, suffix)
        inode = opened["locks"][0]["inode"]
        return {"context_id": ss._digest({"domain": domain, "started_at": start,
                                          "locks": opened["locks"]}),
                "domain": domain, "ownership_generation": 1, "allocation_generation": 1,
                "started_at": start, "ended_at": end, "device_id": device,
                "physical_claim_ids": [f"fixture-boot:flock:1:{inode}"],
                "physical_region_fraction": fraction, "gpu_device_ids": gpu,
                "memory_reservation_bytes": proposal.estimated_claims.memory_reservation_bytes,
                "affinity_cores": ["0"], "open": opened,
                "close": observation(pid, suffix), "released": True}
    base = float(int(out.name.rsplit("-", 1)[-1]) * 100)
    components = [component("cpu", base + 1.0, base + 4.0,
                            proposal.estimated_claims.physical_region_fraction,
                            "cpu", [])]
    if proposal.backend == "gpu":
        components[0]["ended_at"] = base + 6.0
        components.append(component(proposal.estimated_claims.gpu_devices[0], base + 2.0,
                                    base + 5.0,
                                    0.0, "gpu", list(proposal.estimated_claims.gpu_devices)))
    store = ArtifactStore(out / "held-claim-artifacts")
    try:
        artifact = store.write("direct-held-intervals", {
            "schema": ss.INTERVAL_SCHEMA, "selection": selection.to_dict(),
            "selection_digest": selection.digest, "target": identity,
            "components": components}).to_dict()
    finally:
        store.close()
    held = {"schema": ss.REFERENCE_SCHEMA, "selection_digest": selection.digest,
            "evidence": artifact}
    if mode == "fail_postclaim_publish":
        sys.exit(3)
    if mode == "fail_held":
        (out / "loop-held-claims.json").write_text(json.dumps(held))
        sys.exit(3)
    if mode == "gpu_missing_zero" and target_id == "gpu":
        (out / "loop-held-claims.json").write_text(json.dumps(held))
        sys.exit(0)
result_only_failure = mode == "gpu_result_only_failure" and target_id == "gpu"
lane_failure = mode == "lane_error"
science_abstention = mode == "abstained"
count = 0 if stopped[0] else int(sr.option(argv, "--iterations"))
prior = sr.option(argv, "--resume-run")
anchor = Path(sr.option(argv, "--anchor-build"))
if prior:
    original, _ = sr.load_resume(Path(prior), argv)
    anchor = Path(original["current_anchor"]["path"])
row = sr.continuation(argv=argv, binding=sr.input_binding(argv),
    terminal="stopped" if stopped[0] else "complete",
    worktree=sr.option(argv, "--worktree"),
    branch=sr.option(argv, "--experimental-branch") if cpu else sr.champion.CANONICAL_BRANCH,
    model=selected.execution.model.path, selected_target=identity,
    anchor_build=anchor, anchor_commit="a" * 40,
    cor_build=None if cpu else anchor, cor_commit=None if cpu else "a" * 40,
    iterations_requested=int(sr.option(argv, "--iterations")),
    outcomes=[SimpleNamespace(status="bench_failed") for _ in range(count)]
    if result_only_failure else
    [SimpleNamespace(status="lane_error") for _ in range(count)]
    if lane_failure else
    [SimpleNamespace(status="abstained") for _ in range(count)]
    if science_abstention else
    [SimpleNamespace(status="measured_null") for _ in range(count)],
    **({"runtime_recipe_reference": {"locator": "runtime-selection-fixture",
       "sha256": "b" * 64, "verified": True}}
       if mode == "runtime_ref" and cpu else {}),
    **({"cpu_screen": {"scope": sr.option(argv, "--cpu-screen-scope"),
       "full_execution_digest": "c" * 64,
       "measured_execution_digest": "d" * 64, "candidate": None}}
       if cpu and sr.option(argv, "--cpu-screen-scope") else {}),
    **({"held_claim_evidence": held} if held else {}))
if result_only_failure:
    (out / "loop-run.json").write_text(json.dumps({
        "schema": "epyc.autokernel.loop_run.v1",
        "epoch": "e" * 64, "anchor_commit": "a" * 40,
        "surface": "serving:fixture", "pairs": 5, "noise_floor_pct": 1.0,
        "elapsed_s": 1.0, "workers": 1,
        "iterations": [{"status": "bench_failed", "turn_recorded_at":
                        "2026-09-10T00:00:00Z", "reason": "GPU setup failed"}],
        "phase_seconds": {"setup": 1.0}, "phase_seconds_are_lane_seconds": True,
        "pool": {"workers": 1, "wall_seconds": 1.0, "tail_seconds": 1.0,
                 "tail_fraction": 1.0, "superseded": 0},
        "continuation": row,
        "target": identity,
        "runtime_preparation": {"status": "fixture"},
        "launch_snapshot": "f" * 64, "floor_request_digest": "d" * 64,
        **({"held_claim_evidence": held} if held else {}),
    }))
    sys.exit(3)  # Crash/failure after the full result, before the routing receipt.
(out / "loop-run.json").write_text(json.dumps({"fixture": "not measurement evidence"}))
if mode == "wrong_args":
    row["input_argv"].append("--forged")
    row["input_argv_sha256"] = sr._digest(row["input_argv"])
(out / "loop-continuation.json").write_text(json.dumps(row))
'''


_PUBLIC_RUN_MAIN = run.main


def _inputs(tmp_path, monkeypatch, *, mode="good", rounds=2):
    state = tmp_path / "router"
    state.mkdir()
    (state / "mode").write_text(mode)
    child = tmp_path / "child.py"
    child.write_text(CHILD)
    monkeypatch.setattr(sr, "_child_command", lambda argv: [sr.sys.executable, str(child), *argv])
    # Source imports remain pinned to the tested checkout, not ambient installations.
    repo_root = Path(sr.__file__).resolve().parents[4]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        (str(repo_root), str(repo_root / "scripts/kernel_rnd"))))
    files = []
    for backend in ("cpu", "gpu"):
        target_root = tmp_path / backend
        target_root.mkdir()
        resolved, launch = _legacy_targets._resolved(backend=backend, seed=backend == "cpu",
                                     changes={"target_id": backend})
        argv = _legacy_targets._argv(target_root, resolved, launch, cpu=backend == "cpu")
        argv[argv.index("--target-id") + 1] = backend
        argv.remove("--dry-run")
        argv += ["--worker-root", str(target_root / "workers"),
                 "--worker-build-root", str(target_root / "builds")]
        if backend == "cpu":
            argv += ["--cpu-calibrate-serving", "5"]
        path = target_root / "args.json"
        path.write_text(json.dumps(argv))
        files += ["--target-args", str(path)]
    return state, [*files, "--batch-iterations", "1", "--rounds", str(rounds),
                   "--state-dir", str(state),
                   "--retention-hard-floor-free-gb", "0",
                   "--retention-trigger-free-gb", "0",
                   "--retention-target-free-gb", "0"]


def _scheduled(tmp_path, argv):
    from . import scheduling_fixtures
    target_files = [Path(argv[index + 1]) for index, value in enumerate(argv)
                    if value == "--target-args"]
    targets = [json.loads(path.read_text()) for path in target_files]
    bindings = sr._scheduler_bindings(targets)
    rows = {}
    for selected_id, binding in bindings.items():
        backend = binding["backend"]
        rows[selected_id] = scheduling_fixtures.proposal(
            selected_id, backend=backend, target=binding["target_revision"],
            alias=binding["alias_identity"],
            claims=scheduling_fixtures.vector(fraction=0.5,
                          gpus=("mi210_0",) if backend == "gpu" else (), memory=0))
        rows[selected_id]["eligibility_ref"] = binding["eligibility_ref"]
    manifest = {"schema": ss.MANIFEST_SCHEMA, "scheduler_id": "serial-integration",
                "config": scheduling_fixtures.config(noncoverage_slots=2,
                                 capacity=scheduling_fixtures.vector(gpus=("mi210_0",), memory=10000)),
                "targets": rows}
    path = tmp_path / "scheduler.json"
    path.write_text(json.dumps(manifest))
    return [*argv, "--scheduler-manifest", str(path)]


def exercise_existing_run_cor_resume():
    fixture = promotion_fixture.AnchorKeepFixture()
    fixture.setUp()
    try:
        real_main = run._main

        def original_main(argv):
            return real_main([*argv, "--allow-untested-actor-seats", "synthetic fixture actors"])
        batch = [0]
        first = fixture.root / "batch0"
        second = fixture.root / "batch1"
        starts = []
        real_startup = run.champion.verify_startup

        def startup(**kwargs):
            starts.append(kwargs["anchor_build"])
            return real_startup(**kwargs)

        def invoke(argv):
            out = first if batch[0] == 0 else second
            extra = [] if batch[0] == 0 else ["--resume-run", str(first / "loop-continuation.json")]
            return original_main([*argv, "--out", str(out), *extra])

        with mock.patch.object(run, "main", invoke), \
                mock.patch.object(run.champion, "verify_startup", startup):
            rc, _calls, _planners, _scratch, log = fixture._run_one_keep()
            assert rc == 0, log
            original, _ = sr.load_completed(first / "loop-continuation.json")
            assert original["current_anchor"]["path"] != str(fixture.startup_anchor)
            assert original["cor_anchor"] == {"path": str(fixture.startup_anchor), "commit": fixture.tip}
            # Ordinary restart must not silently point the old COR at the new tip.
            def missing_cor(argv):
                argv = list(argv)
                argv[argv.index("--anchor-build") + 1] = original["current_anchor"]["path"]
                return original_main(argv)

            with mock.patch.object(run, "main", missing_cor), \
                    pytest.raises(run.champion.StartupRefused, match="original --cor-build"):
                fixture._run_one_keep()
            # Existing ancestor acceptance is insufficient for an exact COR join.
            with pytest.raises(sr.SerialRefused, match="exact recorded arm"):
                sr.verify_exact_anchor(fixture.startup_anchor, fixture.repo,
                                       original["current_anchor"]["commit"])
            sr.verify_exact_anchor(fixture.startup_anchor, fixture.repo, fixture.tip[:12])
            batch[0] = 1
            rc, calls, _planners, _scratch, log = fixture._run_one_keep()
            assert rc == 0, log
        assert starts[-1] == Path(original["current_anchor"]["path"])
        assert all(call["dest"] != Path(original["current_anchor"]["path"]) for call in calls)
        resumed, _ = sr.load_completed(second / "loop-continuation.json")
        assert resumed["cor_anchor"] == original["cor_anchor"]
        assert Path(original["cor_anchor"]["path"]).exists()
    finally:
        fixture.doCleanups()


def exercise_cpu_keep_cross_target(
        validation_failure, cross_worktree):
    # Run through a caller-patched `run.main` (e.g. test_matched_serving's instrument wrapper),
    # else the native in-process seam (daed7b39f).
    original_main = run._main if run.main is _PUBLIC_RUN_MAIN else run.main
    observed = []

    def exercise(argv):
        assert original_main(argv) == 0
        first = Path(sr.option(argv, "--out"))
        first_row, first_sha = sr.load_completed(first / "loop-continuation.json")
        assert first_row["selected_target"]["selected_id"] == "target-a"
        source_keeps = (first_row.get("source_lineage_keeps")
                        or first_row.get("experimental_source_keeps"))
        assert isinstance(source_keeps, list) and len(source_keeps) == 1
        origin_receipt = run.surface_fold.reopen_reference(
            source_keeps[0])
        origin_capture_id = origin_receipt.comparison["belief_capture"]["capture_id"]
        origin_export = (Path(sr.option(argv, "--store")) / "serving-beliefs"
                         / f"{origin_capture_id}.json")
        assert origin_export.is_file()
        origin_export_bytes = origin_export.read_bytes()

        second = first.parent / "target-b"
        target_b = list(argv)
        target_b[target_b.index("--target-id") + 1] = "target-b"
        target_b[target_b.index("--store") + 1] = str(first.parent / "store-b")
        if cross_worktree:
            target_b_tree = first.parent / "target-b-tree"
            target_b_branch = "ak/experimental/cpu-target-b"
            run._git(Path(first_row["worktree"]), "worktree", "add", "-b",
                     target_b_branch, str(target_b_tree), origin_receipt.parent_commit)
            assert run._git(target_b_tree, "branch", "--show-current") == target_b_branch
            target_b[target_b.index("--worktree") + 1] = str(target_b_tree)
            target_b[target_b.index("--experimental-branch") + 1] = target_b_branch
        target_b += ["--source-anchor-continuation", str(first / "loop-continuation.json"),
                     "--source-anchor-sha256", first_sha, "--validate-source-continuation",
                     "--iterations", "1", "--out", str(second)]
        scheduler_manifest = sr._derived_scheduler_manifest(
            (target_b,), Path(sr.option(target_b, "--resolved-campaign")), 1)
        scheduler_state = scheduling.initial_state(
            scheduler_manifest.config, scheduler_manifest.scheduler_id)
        _state, validation_selection, _index = ss.select_target(
            scheduler_manifest, scheduler_state, ("target-b",), now=1,
            stage_number=0, validation_ids=frozenset({"target-b"}))
        selection_path = first.parent / "target-b-validation-selection.json"
        selection_path.write_text(json.dumps(validation_selection.to_dict()))
        assert original_main([*target_b, "--scheduler-selection", str(selection_path),
                              "--out", str(first.parent / "target-b-dry"), "--dry-run"]) == 0
        observer = run.serving._measure_once
        observer_state = dict(zip(observer.__code__.co_freevars,
                                  (cell.cell_contents for cell in observer.__closure__)))
        held_rows = observer_state["held"]
        @contextmanager
        def validation_hold(cpu_list, **_quiet):
            assert cpu_list == "0-95"
            assert held_rows[-1] is False
            held_rows[-1] = True
            try:
                yield {"device_id": "cpu", "regions": ["q0", "q1", "q2", "q3"]}
            finally:
                held_rows[-1] = False

        if not validation_failure:
            origin = first.parent / "target-a-origin-validation"
            origin_argv = [*argv, "--resume-run", str(first / "loop-continuation.json"),
                "--source-anchor-continuation", str(first / "loop-continuation.json"),
                "--source-anchor-sha256", first_sha, "--validate-source-continuation",
                "--iterations", "1", "--out", str(origin)]
            replayed_exports = []
            with mock.patch.object(run.claim, "hold_cpu", validation_hold), \
                    mock.patch.object(run.serving, "compare",
                                      side_effect=AssertionError("exact keep must be reused")), \
                    mock.patch.object(run.serving, "calibrate_floor",
                                      side_effect=AssertionError("exact keep must not recalibrate")), \
                    mock.patch.object(run.serving_beliefs.PlannerFeedback, "exported",
                                      lambda _self, path: replayed_exports.append(Path(path))):
                assert original_main(origin_argv) == 0
            assert replayed_exports == [origin_export]
            assert origin_export.read_bytes() == origin_export_bytes
            origin_row, _sha = sr.load_completed(origin / "loop-continuation.json")
            origin_validation = run.surface_validation.reopen_reference(
                origin_row["source_validation"])
            assert origin_validation["intended_target"] is True
            assert origin_validation["disposition"] == "passed"

        validation_result = (mock.patch.object(
            run.serving, "compare", side_effect=run.loop.MeasurementInvalid(
                "synthetic invalid target comparison", {"status": "measurement_invalid"}))
            if validation_failure is True else nullcontext())
        original_compile = run.gates.compiles

        def validation_compile(*args, **kwargs):
            if Path(args[1]).name == "whole-source-candidate-build":
                return run.gates.Verdict("compile", False, "synthetic target recipe refusal")
            return original_compile(*args, **kwargs)

        gate_result = (mock.patch.object(run.gates, "compiles", validation_compile)
                       if validation_failure == "gate" else nullcontext())
        original_oracle = run.gates.op_correctness
        validation_oracles = []

        def validation_oracle(build, **kwargs):
            if Path(build).name == "whole-source-candidate-build":
                validation_oracles.append((Path(build), kwargs))
                return run.gates.Verdict("correctness", True, "synthetic target oracle")
            return original_oracle(build, **kwargs)

        oracle_result = (mock.patch.object(run.gates, "op_correctness", validation_oracle)
                         if cross_worktree else nullcontext())
        validation_exports = []
        with mock.patch.object(run.claim, "hold_cpu", validation_hold), validation_result, \
                gate_result, oracle_result, \
                mock.patch.object(run.gates, "check_cpu_gdn_reference",
                                  return_value=run.gates.Verdict(
                                      "reference_comparison", True, "synthetic fixture")), \
                mock.patch.object(run.serving_beliefs.PlannerFeedback, "exported",
                                  lambda _self, path: validation_exports.append(Path(path))):
            assert original_main(target_b) == 0
        second_row, second_sha = sr.load_completed(second / "loop-continuation.json")
        assert second_row["selected_target"]["selected_id"] == "target-b"
        # A validation stage consumes the propagated source without authoring
        # another candidate; ordinary research can continue in later stages.
        if cross_worktree:
            assert second_row["current_anchor"]["commit"] == origin_receipt.parent_commit
            assert second_row["current_anchor"] != first_row["current_anchor"]
        else:
            assert second_row["current_anchor"] == first_row["current_anchor"]
        validation = run.surface_validation.reopen_reference(second_row["source_validation"])
        assert validation["target"]["selected_id"] == "target-b"
        if not cross_worktree:
            assert validation["candidate_anchor"] == first_row["current_anchor"]
        assert validation["original_anchor"]["commit"] != validation["source_commit"]
        assert validation["disposition"] == ("pending" if validation_failure else "passed")
        assert validation["source_keep_ids"]
        if validation_failure:
            assert validation_exports == []
        else:
            assert len(validation_exports) == 1
            assert validation_exports[0].is_file()
            assert validation_exports[0] != origin_export
        if cross_worktree:
            candidate_build = second / "whole-source-candidate-build"
            assert validation["candidate_anchor"] == {
                "path": str(candidate_build.resolve()),
                "commit": first_row["current_anchor"]["commit"]}
            if validation_failure == "gate":
                assert validation["recipe_execution_digest"] is None
                assert validation["failure"]["type"] == "target_recipe_gate_refused"
                assert validation_oracles == []
            else:
                assert candidate_build.is_dir()
                assert validation_oracles[0][0] == candidate_build
                assert validation_oracles[0][1]["backend"] == "CPU"
                authored = first.parent / "target-b-shared-author"
                authored_argv = [*target_b[:target_b.index("--source-anchor-continuation")],
                    "--resume-run", str(second / "loop-continuation.json"),
                    "--source-anchor-continuation", str(first / "loop-continuation.json"),
                    "--source-anchor-sha256", first_sha, "--iterations", "4",
                    "--out", str(authored)]
                assert original_main(authored_argv) == 0
                authored_row, authored_sha = sr.load_completed(
                    authored / "loop-continuation.json")
                assert run._git(Path(first_row["worktree"]), "merge-base", "--is-ancestor",
                                first_row["current_anchor"]["commit"],
                                authored_row["current_anchor"]["commit"]) == ""
                assert authored_row["worktree"] == str(target_b_tree.resolve())
                b_next = first.parent / "target-b-shared-resume"
                assert original_main([*target_b[:target_b.index(
                    "--source-anchor-continuation")], "--resume-run",
                    str(authored / "loop-continuation.json"),
                    "--source-anchor-continuation",
                    str(authored / "loop-continuation.json"), "--source-anchor-sha256",
                    authored_sha, "--iterations", "1", "--out", str(b_next),
                    "--dry-run"]) == 0
                a_validation = first.parent / "target-a-shared-validation"
                a_validation_argv = list(argv)
                a_validation_argv[a_validation_argv.index("--anchor-build") + 1] = \
                    first_row["current_anchor"]["path"]
                assert original_main([*a_validation_argv, "--resume-run",
                    str(first / "loop-continuation.json"),
                    "--source-anchor-continuation",
                    str(authored / "loop-continuation.json"), "--source-anchor-sha256",
                    authored_sha, "--validate-source-continuation", "--iterations", "1",
                    "--out", str(a_validation)]) == 0
                a_validation_row, _a_validation_sha = sr.load_completed(
                    a_validation / "loop-continuation.json")
                assert run.surface_validation.reopen_reference(
                    a_validation_row["source_validation"])["disposition"] == "passed"
                loo_references = []
                for name, disposition in (("loo", "neutral"),
                                          ("rebaseline", "passed")):
                    path = first.parent / f"{name}-result.json"
                    raw = json.dumps({"operation": name, "disposition": disposition,
                        "deletion_authorized": False,
                        "target": first_row["selected_target"],
                        "assembled_commit": authored_row["current_anchor"]["commit"]},
                                     sort_keys=True).encode() + b"\n"
                    path.write_bytes(raw)
                    loo_references.append({"path": str(path),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "disposition": disposition})
                loo_calls = []
                def execute_loo(**kwargs):
                    assert held_rows[-1] is True
                    loo_calls.append(kwargs)
                    return {"loo": [loo_references[0]],
                            "rebaseline": loo_references[1]}
                a_loo = first.parent / "target-a-source-loo"
                with mock.patch.object(source_loo, "execute_surface",
                                       side_effect=execute_loo), \
                        mock.patch.object(run.serving, "compare",
                            side_effect=AssertionError("exact validation must not remeasure")), \
                        mock.patch.object(run.gates, "compiles",
                            side_effect=AssertionError("exact validation must not rebuild")):
                    assert original_main([*a_validation_argv, "--resume-run",
                        str(a_validation / "loop-continuation.json"),
                        "--source-anchor-continuation",
                        str(authored / "loop-continuation.json"), "--source-anchor-sha256",
                        authored_sha, "--validate-source-continuation",
                        "--validate-source-loo", "--iterations", "1",
                        "--out", str(a_loo)]) == 0
                a_loo_row, _a_loo_sha = sr.load_completed(
                    a_loo / "loop-continuation.json")
                assert len(loo_calls) == 1, run.surface_validation.reopen_reference(
                    a_loo_row["source_validation"])
                assert a_loo_row["source_loo"] == {
                    "loo": [loo_references[0]], "rebaseline": loo_references[1]}
                a_resume = first.parent / "target-a-shared-resume"
                assert original_main([*argv, "--resume-run",
                    str(a_loo / "loop-continuation.json"),
                    "--source-anchor-continuation",
                    str(authored / "loop-continuation.json"), "--source-anchor-sha256",
                    authored_sha, "--iterations", "1", "--out", str(a_resume)]) == 0
                a_resume_row, _a_resume_sha = sr.load_completed(
                    a_resume / "loop-continuation.json")
                assert run._git(Path(first_row["worktree"]), "merge-base", "--is-ancestor",
                                authored_row["current_anchor"]["commit"],
                                a_resume_row["current_anchor"]["commit"]) == ""
                assert a_resume_row["selected_target"]["selected_id"] == "target-a"
                assert a_resume_row["worktree"] == first_row["worktree"]
                observed.append((first_row, a_resume_row))
                return 0
            # A newer keep can advance the live producer checkout without making
            # this immutable target-B verdict unreadable.
            newer = first.parent / "target-a-newer-source"
            assert original_main([*argv, "--resume-run",
                                  str(first / "loop-continuation.json"),
                                  "--out", str(newer)]) == 0
            newer_row, newer_sha = sr.load_completed(
                newer / "loop-continuation.json")
            reopened, reopened_sha = sr.load_completed(
                second / "loop-continuation.json")
            assert reopened == second_row and reopened_sha == second_sha
            # A target-local branch fork remains retained but cannot replace the
            # one forward shared-source pointer.
            (target_b_tree / "kernel.c").write_text("target-b divergent keep\n")
            run._git(target_b_tree, "add", "kernel.c")
            run._git(target_b_tree, "-c", "user.email=t@t", "-c", "user.name=t",
                     "commit", "-m", "target B divergent keep")
            divergent_commit = run._git(target_b_tree, "rev-parse", "HEAD")
            source_key = sr._source_owner_key(target_b)
            legacy_key = sr._digest({
                "worktree": str(Path(newer_row["worktree"]).resolve()),
                "branch": newer_row["branch"]})
            legacy_state = {"source_results": {legacy_key: {
                "path": str(newer / "loop-continuation.json"), "sha256": newer_sha}}}
            assert sr._source_result(legacy_state, target_b) == {
                "path": str(newer / "loop-continuation.json"), "sha256": newer_sha}
            assert legacy_state["source_results"][source_key]["sha256"] == newer_sha
            source_state = {"source_results": {source_key: {
                "path": str(newer / "loop-continuation.json"), "sha256": newer_sha}}}
            sr._remember_source_result(source_state, {
                "experimental_source_keeps": [{"retained": True}],
                "current_anchor": {"commit": divergent_commit}}, target_b,
                {"path": "/retained/target-b", "sha256": "f" * 64})
            assert source_state["source_results"][source_key]["sha256"] == newer_sha
            assert newer_row["current_anchor"]["commit"] != divergent_commit
            observed.append((first_row, second_row))
            return 0
        if validation_failure:
            retry = first.parent / "target-b-validation-retry"
            target_b_retry = list(argv)
            target_b_retry[target_b_retry.index("--target-id") + 1] = "target-b"
            target_b_retry[target_b_retry.index("--store") + 1] = str(first.parent / "store-b")
            target_b_retry += ["--resume-run", str(second / "loop-continuation.json"),
                "--source-anchor-continuation", str(second / "loop-continuation.json"),
                "--source-anchor-sha256", second_sha, "--validate-source-continuation",
                "--iterations", "1", "--out", str(retry)]
            with mock.patch.object(run.claim, "hold_cpu", validation_hold):
                assert original_main(target_b_retry) == 0
            retry_row, retry_sha = sr.load_completed(retry / "loop-continuation.json")
            retry_validation = run.surface_validation.reopen_reference(
                retry_row["source_validation"])
            assert retry_validation["disposition"] == "passed"
            assert retry_validation["original_anchor"] == validation["original_anchor"]
            second, second_row, second_sha = retry, retry_row, retry_sha

        # A completed validation verdict does not turn the target into a blocked
        # validation worker.  Its next ordinary child can continue source research.
        research = first.parent / "target-b-research"
        target_b_research = list(argv)
        target_b_research[target_b_research.index("--target-id") + 1] = "target-b"
        target_b_research[target_b_research.index("--store") + 1] = str(first.parent / "store-b")
        target_b_research += ["--resume-run", str(second / "loop-continuation.json"),
                              "--out", str(research)]
        assert original_main(target_b_research) == 0
        research_row, research_sha = sr.load_completed(research / "loop-continuation.json")
        assert research_row["current_anchor"] != second_row["current_anchor"]

        # A keeps its own request/history receipt while consuming B's newer exact
        # source/build.  Dry-run proves startup/rebinding without another proposal.
        third = first.parent / "target-a-resumed"
        target_a = [*argv, "--resume-run", str(first / "loop-continuation.json"),
                    "--source-anchor-continuation", str(research / "loop-continuation.json"),
                    "--source-anchor-sha256", research_sha,
                    "--validate-source-continuation", "--iterations", "1",
                    "--out", str(third), "--dry-run"]
        target_a[target_a.index("--anchor-build") + 1] = \
            first_row["current_anchor"]["path"]
        starts = []
        real_startup = run.champion.verify_startup

        def startup(**kwargs):
            starts.append(kwargs["anchor_build"])
            return real_startup(**kwargs)

        with mock.patch.object(run.champion, "verify_startup", startup):
            assert original_main(target_a) == 0
        assert starts == [Path(research_row["current_anchor"]["path"])]
        observed.append((first_row, second_row))
        return 0

    with mock.patch.object(run, "main", exercise):
        cpu_fixture.run_five_iteration_cpu_fixture(
            False, enrolled_pair=True,
            expected_claim_cycles=5 if cross_worktree and not validation_failure else 2)
    assert len(observed) == 1
