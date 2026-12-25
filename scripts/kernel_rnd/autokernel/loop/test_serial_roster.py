"""Generated enrolled inputs reach the existing owner; no hardware or builds."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import textwrap
from types import SimpleNamespace

import pytest

from . import actor_wire_gate, campaign, claim, legacy_targets, run, serial_roster, serial_run as sr, resolved_recipe as rr
from ..loop_test_support.campaign_fixtures import _manifest, _registry, _target
from .test_glm_frozen_requests import _recipe, _manifest as _prompts, _request
from .test_legacy_targets import _forbid_execution
from ..loop_test_support.resolved_recipe_fixtures import _artifacts, _policy
from .test_serial_run import CHILD


def _confine_fixture_child(tmp_path, monkeypatch):
    """Keep simulated owner children inside the test runner's actual CPU claim."""
    wrapper = tmp_path / "taskset-within-test-affinity"
    wrapper.write_text(textwrap.dedent(f"""\
        #!{os.sys.executable}
        import os, sys
        args = sys.argv[1:]
        if len(args) < 3 or args[0] != "-c":
            raise SystemExit(64)
        requested = set()
        for part in args[1].split(","):
            bounds = part.split("-", 1)
            requested.update(range(int(bounds[0]), int(bounds[-1]) + 1))
        effective = sorted(os.sched_getaffinity(0) & requested)
        if not effective:
            raise SystemExit(70)
        os.sched_setaffinity(0, effective)
        os.execv(args[2], args[2:])
    """))
    wrapper.chmod(0o755)
    real_which = shutil.which
    monkeypatch.setattr(sr.shutil, "which",
                        lambda name: str(wrapper) if name == "taskset" else real_which(name))


def _inputs(tmp_path, *, backends=("cpu", "gpu"), unowned=False, missing=False,
            experimental_gpu=False, cpu_logical=None):
    registry, production, seeds, owners = _registry(), [], [], {}
    for index, backend in enumerate(backends):
        name = f"{backend}-{index}"
        root = tmp_path / name
        root.mkdir()
        build = root / "original-build"
        template = replace(_recipe(), model=str(tmp_path / "fixture-model"))
        if backend == "gpu":
            # Keep the declared virtual footprint stable across narrow test
            # owners. The taskset shim confines actual children to the owner's
            # affinity; claim width must not change the scheduler fixture.
            template = replace(template, device="ROCm0", ngl=99)
        command = template.server_argv(build, 18311)[3:]
        template = rr.canonical_recipe_projection(name=template.name, command_argv=command,
            topology_prefix=["taskset", "-c", template.cpu_list], n_predict=512,
            temperature=0.0, top_k=1)
        launch = rr.resolve_canonical_launch(template, build_dir=build, command_argv=command,
            topology_prefix=["taskset", "-c", template.cpu_list],
            launch_environment={"LD_LIBRARY_PATH": str(build / "bin")},
            artifact_identities=_artifacts(template, build=build), backend=backend,
            environment_policy=_policy(), port=18311, runtime_binary_dir=str(build / "bin"),
            runtime_ld_paths=(str(build / "bin"),),
            provenance={"export_sha256": "a" * 64, "instance_mode": "full", "source:fixture": "b" * 64})
        recipe_path, prompt_path = root / "launch.json", root / "prompts.json"
        recipe_path.write_text(json.dumps(launch.to_dict()))
        prompt_path.write_text(json.dumps(_prompts(_request()).to_dict()))
        registry["recipe"][name] = {**registry["recipe"]["recipe-a"], "ref": name,
            "path": str(recipe_path), "sha256": hashlib.sha256(recipe_path.read_bytes()).hexdigest()}
        registry["model"]["model-a"].update(path=launch.model.path, sha256=launch.model.sha256)
        target = _target(name, backend=backend, recipe=name, context=template.ctx, concurrency=template.np)
        target.update(speculation=launch.capability.speculation,
                      env={k: v for k, v in launch.launch_env if k != "LD_LIBRARY_PATH"})
        (seeds if backend == "cpu" or experimental_gpu else production).append(target)
        owners[name] = {"worktree": str(root / "source"), "anchor_build": str(build),
            "branch": ("ak/experimental/roster" if backend == "cpu" or experimental_gpu
                       else sr.champion.CANONICAL_BRANCH),
            "frozen_prompts": str(prompt_path), "calibrate_serving": 24 if backend == "cpu" else 2}
    if unowned:
        production.append(_target("unowned", model="model-b"))
    if missing:
        seeds.append(_target("offdisk", model="missing-model"))
    declaration = _manifest(production=production, seeds=seeds)
    declared_cpus = list(range(192)) if cpu_logical is None else list(cpu_logical)
    declaration["resources"].update(cpu_logical=declared_cpus, gpu_ids=[claim.DEVICE_ID])
    resolved = campaign.resolve_manifest(
        campaign.CampaignManifest.from_dict(declaration),
        registry_snapshot=registry)
    resolved_path, owned_path = tmp_path / "resolved.json", tmp_path / "owned.json"
    resolved_path.write_text(json.dumps(resolved.to_dict()))
    owned_path.write_text(json.dumps(owners))
    state = tmp_path / "router"
    argv = ["--resolved-campaign", str(resolved_path), "--owned-targets", str(owned_path),
            "--state-dir", str(state), "--batch-iterations", "1", "--rounds", "2",
            # These children only write tiny synthetic receipts; retention policy
            # is covered independently, and must not depend on host disk use.
            "--retention-hard-floor-free-gb", "0",
            "--retention-trigger-free-gb", "0",
            "--retention-target-free-gb", "0"]
    return resolved, owners, argv


def _build(argv):
    return serial_roster.build_targets(Path(sr.option(argv, "--resolved-campaign")),
        Path(sr.option(argv, "--owned-targets")),
        target_root=Path(sr.option(argv, "--state-dir")) / "targets")


def test_ready_production_and_candidate_roster_preserves_original_inputs(tmp_path):
    resolved, owners, argv = _inputs(tmp_path, unowned=True, missing=True)
    targets, skipped, cpus = _build(argv)
    assert cpus == tuple(range(192))
    assert len(targets) == 2
    assert {tuple(row["target_ids"]): row["reason"] for row in skipped} == {
        ("unowned",): "no owned source/anchor/request inputs",
        ("offdisk",): "missing_artifact: model:missing"}
    for args in targets:
        alias = sr.option(args, "--target-id")
        original = next(t for t in resolved.targets if alias in t.target_ids)
        backend = original.execution.backend
        assert sr.option(args, "--model") == original.execution.model.path
        assert sr.option(args, f"--{backend}-serving-launch") == original.execution.recipe.path
        assert sr.option(args, "--anchor-build") == owners[alias]["anchor_build"]
        assert sr.option(args, "--frozen-prompts") == owners[alias]["frozen_prompts"]
        assert sr.option(args, "--store").endswith(sr._digest(original.to_dict()) + "/store")
        assert sr.input_binding(args)["documents"][f"--{backend}-serving-launch"] == original.execution.recipe.sha256
        assert sr.option(args, "--planner-model") == dict(resolved.actors)["planner"]
    assert not (tmp_path / "router").exists()


@pytest.mark.usefixtures("real_store_guard")
def test_lane_serving_preflight_accepts_native_roster_inputs_and_blocks_mismatched_store(
        tmp_path, monkeypatch, capsys):
    from . import lane_targets

    resolved, owners, roster_argv = _inputs(tmp_path)
    targets, _skipped, _cpus = _build(roster_argv)
    alias = sr.option(targets[0], "--target-id")
    target = next(row for row in resolved.targets if alias in row.target_ids)
    # Lane targets require canonical launch paths. serial_roster's ordinary producer
    # may derive them from enrolled recipes when owners omit the optional fields.
    for owned_alias, owner in owners.items():
        enrolled = next(row for row in resolved.targets if owned_alias in row.target_ids)
        owner["launch"] = enrolled.execution.recipe.path
    owned_path = Path(sr.option(roster_argv, "--owned-targets"))
    owned_path.write_text(json.dumps(owners))
    targets, _skipped, _cpus = _build(roster_argv)
    child = next(row for row in targets if sr.option(row, "--target-id") == alias)
    target_digest = sr._digest(target.to_dict())
    lane_file = tmp_path / "lane-targets.json"
    peer = next(row for row in resolved.targets if row.target_ids[0] != alias)
    lane_file.write_text(json.dumps({
        "schema": lane_targets.SCHEMA,
        "lanes": {
            "lane0": {"target_id": peer.target_ids[0], "owned_targets": str(owned_path),
                      "exclusive_paths": ["src/models/peer*.cpp"],
                      "as_peer_floor_file": None, "as_peer_max_regression_pct": 2.0},
            "lane1": {"target_id": alias, "owned_targets": str(owned_path),
                      "exclusive_paths": ["src/models/owned*.cpp"],
                      "as_peer_floor_file": None, "as_peer_max_regression_pct": 2.0},
        }}))
    binding = lane_targets.resolve(lane_file, "lane1", target_id=alias, workers=1, lock=False,
                                   require_selected_owner=True)
    try:
        lane_targets.validate_run_inputs(
            binding,
            launch=Path(sr.option(child, "--cpu-serving-launch")
                        or sr.option(child, "--gpu-serving-launch")),
            frozen_prompts=Path(sr.option(child, "--frozen-prompts")),
            worktree=Path(sr.option(child, "--worktree")),
            anchor_build=Path(sr.option(child, "--anchor-build")),
            store=Path(sr.option(child, "--store")),
            branch=owners[alias]["branch"], store_target_digest=target_digest)
    finally:
        binding.release()

    from . import champion_reanchor
    common_path = tmp_path / "common-lane-args.json"
    common_path.write_text(json.dumps(["--lane-targets", str(lane_file), "--lane", "lane1"]))
    reanchor_out = tmp_path / "reanchor-output"
    old_launch = rr.CanonicalResolvedRecipe.from_dict(
        json.loads(Path(owners[alias]["launch"]).read_text()))
    owner_anchor = str(Path(owners[alias]["anchor_build"]).parent / "reanchored-build")
    new_binary_dir = str(Path(owner_anchor) / "bin")
    new_command = list(old_launch.command_argv)
    new_command[0] = str(Path(new_binary_dir) / "llama-server")
    new_environment = dict(old_launch.launch_env)
    new_environment["LD_LIBRARY_PATH"] = new_binary_dir
    rebound_launch = rr.resolve_canonical_launch(
        old_launch.template, build_dir=owner_anchor, command_argv=new_command,
        topology_prefix=old_launch.topology_prefix, launch_environment=new_environment,
        artifact_identities=_artifacts(old_launch.template, build=Path(owner_anchor)),
        backend=old_launch.backend, environment_policy=old_launch.environment_policy,
        port=old_launch.port, runtime_binary_dir=new_binary_dir,
        runtime_ld_paths=(new_binary_dir,), provenance=dict(old_launch.provenance))
    rebound_launch_path = tmp_path / "rebound-launch.json"
    rebound_launch_path.write_text(json.dumps(rebound_launch.to_dict()))
    relaunch = champion_reanchor.launch_paths(
        anchor_build=owner_anchor,
        run_argv_additions=["--anchor-build", owner_anchor,
                            "--new-anchor-epoch", "d" * 40],
        floor_action="reuse",
        launch={"resolved_campaign": str(sr.option(roster_argv, "--resolved-campaign")),
                "owned_targets": str(owned_path), "alias": alias,
                "target_root": str(Path(sr.option(roster_argv, "--state-dir")) / "targets"),
                "common_args": str(common_path), "state_dir": str(tmp_path / "router"),
                "iterations": 1, "rebound_launch": str(rebound_launch_path)},
        out_dir=reanchor_out)
    direct_argv = relaunch["direct_run_py"]["argv"]
    rebound_lane_file = Path(sr.option(direct_argv, "--lane-targets"))
    assert rebound_lane_file == reanchor_out / "lane-targets.reanchor.json"
    original_binding = json.loads(lane_file.read_text())
    copied_binding = json.loads(rebound_lane_file.read_text())
    assert copied_binding["lanes"]["lane0"] == original_binding["lanes"]["lane0"]
    assert copied_binding["lanes"]["lane1"]["owned_targets"] == str(
        reanchor_out / "owned-targets.reanchor.json")
    rebound = lane_targets.resolve(rebound_lane_file, "lane1", target_id=alias,
                                   workers=1, lock=False, require_selected_owner=True)
    try:
        lane_targets.validate_run_inputs(
            rebound,
            launch=Path(sr.option(direct_argv, "--cpu-serving-launch")
                        or sr.option(direct_argv, "--gpu-serving-launch")),
            frozen_prompts=Path(sr.option(direct_argv, "--frozen-prompts")),
            worktree=Path(sr.option(direct_argv, "--worktree")),
            anchor_build=Path(sr.option(direct_argv, "--anchor-build")),
            store=Path(sr.option(direct_argv, "--store")),
            branch=owners[alias]["branch"], store_target_digest=target_digest)
    finally:
        rebound.release()

    reached_capture = False

    def capture_must_not_run(_path):
        nonlocal reached_capture
        reached_capture = True
        raise AssertionError("startup reached store capture before lane refusal")

    monkeypatch.setattr(run.kernel_coverage, "enable_capture", capture_must_not_run)
    with pytest.raises(SystemExit):
        run.main([*child, "--lane-targets", str(lane_file), "--lane", "lane1",
                  "--workers", "1", "--dry-run", "--store", str(tmp_path / "wrong-store")])
    assert not reached_capture
    assert not (tmp_path / "wrong-store").exists()
    serving_flag = f"--{target.execution.backend}-serving-launch"
    with pytest.raises(SystemExit):
        run.main([*child, "--lane-targets", str(lane_file), "--lane", "lane1",
                  "--workers", "1", "--dry-run",
                  serving_flag, str(tmp_path / "stale-launch.json"),
                  "--new-anchor-epoch", "e" * 40])
    assert "canonical launch mismatch" in capsys.readouterr().err
    assert not reached_capture


def _assert_stdout_actor_wire_request(tmp_path, output):
    from . import actor_wire_gate

    files = [path for path in (tmp_path / "router").rglob("*") if path.is_file()]
    assert files == []
    requests = []
    for line in output.splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            requests.append(row)
    request = next(row for row in requests if row.get("schema") == actor_wire_gate.SCHEMA)
    assert request["schema"] == actor_wire_gate.SCHEMA
    assert request["seats"]
    assert request["actor_config_digest"] == actor_wire_gate.digest(request["seats"])


def _wire_gate_not_under_test(monkeypatch):
    """Dry-run now evaluates the live actor-wire gate (0fe366b53) and refuses without a PASS
    record or an override; these tests are about the roster reaching the owner, not that gate
    (test_actor_wire_gate and test_dry_run_live_gates own it)."""
    monkeypatch.setattr(actor_wire_gate, "evaluate", lambda *_a, **_k: {"status": "OVERRIDDEN"})
    # Likewise the accumulator-recovery refusal (a production GPU lane needs bundle state).
    monkeypatch.setattr(run, "_accumulator_startup_refusal", lambda *_a, **_k: None)


@pytest.mark.parametrize("backend,experimental", [("cpu", True), ("gpu", False), ("gpu", True)])
def test_generated_dry_run_reaches_actual_owner_without_side_effects(
        tmp_path, monkeypatch, capsys, backend, experimental):
    _, owners, argv = _inputs(tmp_path, backends=(backend,), unowned=True,
                             experimental_gpu=experimental)
    _forbid_execution(monkeypatch)
    _wire_gate_not_under_test(monkeypatch)
    starts = []
    monkeypatch.setattr(run.champion, "verify_startup", lambda **kw: starts.append(kw) or "a" * 40)
    monkeypatch.setattr(run, "_git", lambda *_a: "a" * 40)
    monkeypatch.setattr(run.workload_contract, "read_census",
        lambda *_a: SimpleNamespace(n_embd=4096, dominant_quant="Q4_K", quant_label="Q4_K"))
    monkeypatch.setattr(run.workload_contract, "read_split_census",
        lambda *_a: SimpleNamespace(n_embd=4096, dominant_quant="Q4_K", quant_label="Q4_K"))
    backend_for = run.actors.backend_for
    monkeypatch.setattr(run.actors, "backend_for",
                        lambda model, effort: replace(backend_for(model, effort), binary="/nonexistent/fixture-cli"))
    assert sr._main(argv + ["--dry-run"]) == 0
    assert len(starts) == 1 and starts[0]["experimental_identity"] is experimental
    assert starts[0]["anchor_build"] == Path(owners[f"{backend}-0"]["anchor_build"])
    output = capsys.readouterr().out
    assert "no owned source/anchor/request inputs" in output
    _assert_stdout_actor_wire_request(tmp_path, output)


def test_resolved_campaign_refuses_batched_scheduled_child_before_launch(tmp_path, monkeypatch, capsys):
    # Several targets: a longer stage would distort the scheduler's apportionment, so a
    # batched child stays refused (the single-target roster below is admitted).
    _, _, argv = _inputs(tmp_path, backends=("cpu", "gpu"))
    argv[argv.index("--batch-iterations") + 1] = "2"
    _forbid_execution(monkeypatch)
    with pytest.raises(SystemExit) as caught:
        sr._main(argv + ["--dry-run"])
    assert caught.value.code == 2
    err = capsys.readouterr().err
    assert "scheduled serial mode requires one iteration per child" in err
    assert "exactly one target (it has 2)" in err
    assert not (tmp_path / "router").exists()


def test_single_target_derived_schedule_admits_a_batched_child_and_scales_its_bound(
        tmp_path, monkeypatch, capsys):
    resolved, _, argv = _inputs(tmp_path, backends=("cpu",))
    argv[argv.index("--batch-iterations") + 1] = "2"
    _forbid_execution(monkeypatch)
    monkeypatch.setattr(run, "main", lambda child: 0 if "--dry-run" in child else
                        pytest.fail("a dry run launched a child"))
    assert sr._main(argv + ["--dry-run"]) == 0
    out = capsys.readouterr().out
    printed = json.JSONDecoder().raw_decode(out)[0]
    one = (3 * resolved.resources.build_timeout_s + 8 * resolved.resources.stage_timeout_s)
    assert printed["scheduler"]["config"]["max_stage_seconds"] == 2 * one
    assert not (tmp_path / "router").exists()
    # One iteration per child derives the historical manifest byte for byte.
    targets, _, _ = _build(argv)
    targets = [sr._validate_target_args(row, owner_anchor_waiver=True) for row in targets]
    resolved_path = Path(sr.option(argv, "--resolved-campaign"))
    assert (sr._derived_scheduler_manifest(targets, resolved_path, 2).to_dict()
            == sr._derived_scheduler_manifest(targets, resolved_path, 2,
                                              batch_iterations=1).to_dict())
    assert sr._derived_scheduler_manifest(targets, resolved_path, 2).config.max_stage_seconds == one


def test_batched_schedule_refuses_an_explicit_manifest_and_a_pending_screen_seed(
        tmp_path, monkeypatch, capsys):
    assert sr._scheduled_batch_refusal(batch_iterations=1, explicit_manifest=True,
                                       targets=[[], []]) is None
    assert "explicit --scheduler-manifest" in sr._scheduled_batch_refusal(
        batch_iterations=2, explicit_manifest=True, targets=[[]])
    assert sr._scheduled_batch_refusal(batch_iterations=3, explicit_manifest=False,
                                       targets=[[]]) is None
    # A seed carrying a reduced-screen candidate owes its one-candidate confirmation.
    _, _, argv = _inputs(tmp_path, backends=("cpu",))
    argv[argv.index("--batch-iterations") + 1] = "2"
    seed = tmp_path / "seed" / "loop-continuation.json"
    _forbid_execution(monkeypatch)
    monkeypatch.setattr(sr, "_initial_continuation", lambda path, targets: {
        "target_index": 0, "path": str(path), "sha256": "0" * 64})
    monkeypatch.setattr(sr, "load_completed", lambda path, **_kw: (
        {"cpu_screen": {"candidate": {"hypothesis": {}}}}, "0" * 64))
    with pytest.raises(SystemExit) as caught:
        sr._main(argv + ["--initial-continuation", str(seed), "--dry-run"])
    assert caught.value.code == 2
    assert "pending CPU-screen candidate" in capsys.readouterr().err


def test_single_target_batched_schedule_drives_children_and_accounts_each_stage(
        tmp_path, monkeypatch):
    _, _, argv = _inputs(tmp_path, backends=("cpu",))
    argv[argv.index("--batch-iterations") + 1] = "2"
    child = tmp_path / "tiny.py"
    child.write_text(CHILD)
    monkeypatch.setattr(sr, "_child_command", lambda args: [sr.sys.executable, str(child), *args])
    _confine_fixture_child(tmp_path, monkeypatch)
    here = Path(sr.__file__).resolve()
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(here.parents[4]), str(here.parents[2]))))
    assert sr._main(argv) == 0
    state_dir = tmp_path / "router"
    seen = [json.loads(line)["argv"] for line in (state_dir / "seen.jsonl").read_text().splitlines()]
    assert len(seen) == 2 and all(sr.option(row, "--iterations") == "2" for row in seen)
    assert all(sr.option(row, "--scheduler-selection") for row in seen)
    state = json.loads((state_dir / "serial-state.json").read_text())
    assert state["batch_iterations"] == 2 and state["next_batch"] == 2
    scheduler = state["scheduler_state"]
    assert scheduler["campaign_attempts"] == 2 and not scheduler["successor_fences"]
    assert {row["outcome"] for row in scheduler["accounted_receipts"]} == {"valid_comparison"}
    for number in range(2):
        body, _sha = sr.load_completed(
            state_dir / "batches" / f"batch-{number:06d}" / "loop-continuation.json")
        assert body["iterations_completed"] == 2 and body["outcome_counts"] == {"measured_null": 2}
    # A completed restart replays nothing.
    assert sr._main(argv) == 0
    assert len((state_dir / "seen.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize(("experimental_gpu", "first_seed"),
                         [(False, None), (True, "cpu"), (True, "gpu")])
def test_generated_roster_drives_actual_children_and_completed_restart(
        tmp_path, monkeypatch, experimental_gpu, first_seed):
    owned_cpus = sorted(os.sched_getaffinity(0))
    # Preserve the campaign's full virtual CPU geometry. The fixture taskset shim
    # confines tiny children to this runner's narrower native CPU claim.
    # Target IDs include recipe paths. Exercise both genuine seed-ID orderings
    # without replacing the production scheduler or changing its tie-break rule.
    for attempt in range(128):
        inputs = tmp_path / f"seed-order-{attempt}"
        inputs.mkdir()
        resolved, _, argv = _inputs(inputs, experimental_gpu=experimental_gpu)
        ordered = sorted(resolved.targets, key=lambda row: sr._digest(row.to_dict()))
        if first_seed is None or ordered[0].execution.backend == first_seed:
            break
    else:
        pytest.fail("could not construct the requested enrolled seed ordering")

    derived_manifest = sr._derived_scheduler_manifest

    def fixture_manifest(*args, **kwargs):
        manifest = derived_manifest(*args, **kwargs)
        body = manifest.to_dict()
        # CHILD publishes synthetic CPU=3s/GPU=5s held-stage intervals. Use those
        # honest fixture estimates from admission, rather than a 12,600s build
        # bound that drops to 3s only for whichever random seed executes first.
        for proposal in body["targets"].values():
            proposal["estimated_duration_seconds"] = 3.0 if proposal["backend"] == "cpu" else 5.0
        return type(manifest).from_dict(body)

    monkeypatch.setattr(sr, "_derived_scheduler_manifest", fixture_manifest)
    child = tmp_path / "tiny.py"
    child.write_text(CHILD.replace('"pid": __import__(\'os\').getpid()',
        '"pid": __import__(\'os\').getpid(), "affinity": sorted(__import__(\'os\').sched_getaffinity(0))')
        .replace('selected = legacy_targets',
                 'gpu = sr.option(argv, "--gpu-serving-launch") is not None\n'
                 'experimental = cpu or (gpu and sr.option(argv, "--experimental-branch") is not None)\n'
                 'selected = legacy_targets')
        .replace('if cpu else "legacy_gpu_screen"',
                 'if cpu else "gpu_serving_selected_workload" if gpu else "legacy_gpu_screen"')
        .replace('if cpu else sr.champion.CANONICAL_BRANCH', 'if experimental else sr.champion.CANONICAL_BRANCH')
        .replace('None if cpu else anchor', 'None if experimental else anchor')
        .replace('None if cpu else "a" * 40', 'None if experimental else "a" * 40'))
    monkeypatch.setattr(sr, "_child_command", lambda args: [sr.sys.executable, str(child), *args])
    _confine_fixture_child(tmp_path, monkeypatch)
    here = Path(sr.__file__).resolve()
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(here.parents[4]), str(here.parents[2]))))
    assert sr._main(argv) == 0
    state = Path(sr.option(argv, "--state-dir"))
    seen = [json.loads(line) for line in (state / "seen.jsonl").read_text().splitlines()]
    # Distinct recipe artifacts keep these as two distinct enrolled targets.
    assert len(seen) == 4
    assert all(set(row["affinity"]) == set(owned_cpus) for row in seen)
    assert {sr.option(row["argv"], "--target-id") for row in seen} == {"cpu-0", "gpu-1"}
    if first_seed is not None:
        assert sr.option(seen[0]["argv"], "--target-id").startswith(first_seed + "-")
    settled = json.loads((state / "serial-state.json").read_text())["scheduler_state"]
    assert settled["campaign_attempts"] == 4
    for number in range(4):
        selection = json.loads((state / "batches" / f"batch-{number:06d}"
                                / "scheduler-selection.json").read_text())
        proposal = selection["proposal"]
        receipts = [row for row in settled["receipts"]
                    if row["proposal_id"] == proposal["proposal_id"]]
        assert receipts
        held_seconds = max(row["ended_at"] for row in receipts) - min(row["started_at"] for row in receipts)
        assert held_seconds == proposal["estimated_duration_seconds"] == (3.0 if proposal["backend"] == "cpu" else 5.0)
    resumed = [row for row in seen if sr.option(row["argv"], "--resume-run")]
    assert resumed
    for row in resumed:
        assert sr.option(row["argv"], "--cpu-calibrate-serving") is None
        assert sr.option(row["argv"], "--gpu-calibrate-serving") is None
    assert sr._main(argv) == 0
    assert len((state / "seen.jsonl").read_text().splitlines()) == 4


def test_multiple_cpu_targets_serialize_one_owned_source_without_fabricating_shared_keep(
        tmp_path, monkeypatch):
    _, owners, argv = _inputs(tmp_path, backends=("cpu", "cpu"))
    owners["cpu-1"]["worktree"] = owners["cpu-0"]["worktree"]
    owners["cpu-1"]["branch"] = owners["cpu-0"]["branch"]
    Path(sr.option(argv, "--owned-targets")).write_text(json.dumps(owners))
    child = tmp_path / "tiny.py"
    child.write_text(CHILD)
    monkeypatch.setattr(sr, "_child_command", lambda args: [sr.sys.executable, str(child), *args])
    _confine_fixture_child(tmp_path, monkeypatch)
    here = Path(sr.__file__).resolve()
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(here.parents[4]), str(here.parents[2]))))
    assert sr._main(argv) == 0
    seen = [json.loads(line)["argv"] for line in (
        tmp_path / "router" / "seen.jsonl").read_text().splitlines()]
    assert len(seen) == 4
    for number, row in enumerate(seen[1:], start=1):
        # Cost-informed selection need not alternate seed targets. With only
        # measured nulls, the selected target resumes its own latest result;
        # no cross-target source continuation may be fabricated without a keep.
        reference = (sr.option(row, "--source-anchor-continuation")
                     or sr.option(row, "--resume-run"))
        assert reference.endswith(f"batch-{number - 1:06d}/loop-continuation.json")
    state = json.loads((tmp_path / "router/serial-state.json").read_text())
    assert state["source_results"] == {}
    assert all(sr.option(row, "--source-anchor-continuation") is None for row in seen)


def test_identical_owned_aliases_schedule_once_and_missing_ownership_is_not_success(tmp_path):
    resolved, owners, argv = _inputs(tmp_path, backends=("cpu",))
    first = resolved.targets[0]
    resolved = replace(resolved, targets=(replace(first, target_ids=first.target_ids + ("alias",)),))
    owners["alias"] = owners[first.target_ids[0]]
    Path(sr.option(argv, "--resolved-campaign")).write_text(json.dumps(resolved.to_dict()))
    Path(sr.option(argv, "--owned-targets")).write_text(json.dumps(owners))
    targets, skipped, _cpus = _build(argv)
    assert len(targets) == 1 and not skipped
    assert sr.option(targets[0], "--target-id") == first.target_ids[0]
    Path(sr.option(argv, "--owned-targets")).write_text("{}")
    with pytest.raises(sr.SerialRefused, match="1–64"):
        _build(argv)


def test_explicit_unverified_anchor_waiver_reaches_existing_owner_only(tmp_path):
    _resolved, owners, argv = _inputs(tmp_path, backends=("cpu",))
    owners["cpu-0"]["allow_unverified_anchor"] = True
    Path(sr.option(argv, "--owned-targets")).write_text(json.dumps(owners))
    targets, _skipped, _cpus = _build(argv)
    assert "--allow-unverified-anchor" in targets[0]
    owners["cpu-0"]["allow_unverified_anchor"] = "yes"
    Path(sr.option(argv, "--owned-targets")).write_text(json.dumps(owners))
    with pytest.raises(sr.SerialRefused, match="must be boolean"):
        _build(argv)


def test_owned_focus_symbols_reach_the_child_as_belief_ranking_only(tmp_path):
    """Belief redesign §7.5: owned-targets `focus_symbols` -> `--belief-focus-symbol` (sorted,
    de-duplicated); absent -> the child argv is unchanged; never a resume identity."""
    _resolved, owners, argv = _inputs(tmp_path, backends=("cpu",))
    (before,), _skipped, _cpus = _build(argv)
    assert "--belief-focus-symbol" not in before
    owners["cpu-0"]["focus_symbols"] = ["mul_mat_q", "ggml_iqk_try_mul_mat_id", "mul_mat_q"]
    Path(sr.option(argv, "--owned-targets")).write_text(json.dumps(owners))
    (after,), _skipped, _cpus = _build(argv)
    pairs = [after[i + 1] for i, arg in enumerate(after) if arg == "--belief-focus-symbol"]
    assert pairs == ["ggml_iqk_try_mul_mat_id", "mul_mat_q"]
    assert sr.resume_binding(after) == sr.resume_binding(before)
    for bad in ("mul_mat_q", [], ["two words"], [""], ["x"] * 65):
        owners["cpu-0"]["focus_symbols"] = bad
        Path(sr.option(argv, "--owned-targets")).write_text(json.dumps(owners))
        with pytest.raises(sr.SerialRefused, match="focus"):
            _build(argv)


def test_actual_target_args_dry_run_refuses_calibration_before_owner(tmp_path, monkeypatch):
    _, _, argv = _inputs(tmp_path, backends=("cpu",))
    targets, _, _ = _build(argv)
    args_path = tmp_path / "args.json"
    args_path.write_text(json.dumps(targets[0] + ["--calibrate-surface=5"]))
    monkeypatch.setattr(run, "main", lambda *_a: pytest.fail("calibration reached owner"))
    with pytest.raises(SystemExit) as caught:
        sr._main(["--target-args", str(args_path), "--batch-iterations", "1",
                 "--state-dir", str(tmp_path / "state"), "--dry-run"])
    assert caught.value.code == 2


@pytest.mark.parametrize("field,value", [("cpu_logical", [190, 191]), ("gpu_ids", ["unowned-gpu"])])
def test_roster_rejects_launch_outside_declared_resources(tmp_path, field, value):
    resolved, _, argv = _inputs(tmp_path)
    resolved = replace(resolved, resources=replace(resolved.resources, **{field: tuple(value)}))
    Path(sr.option(argv, "--resolved-campaign")).write_text(json.dumps(resolved.to_dict()))
    with pytest.raises(legacy_targets.TargetSelectionRefused, match="resources|installed ROCm0"):
        _build(argv)


@pytest.mark.parametrize("case", ["unknown_alias", "alias_conflict", "recipe_changed", "anchor_changed",
                                 "requests_changed", "foreign_common", "overlap", "production_branch"])
def test_invalid_generated_inputs_refuse_before_launch(tmp_path, monkeypatch, case):
    resolved, owners, argv = _inputs(tmp_path, backends=("cpu", "cpu"))
    path = Path(sr.option(argv, "--owned-targets"))
    if case == "unknown_alias":
        owners["foreign"] = owners.pop("cpu-0")
    elif case == "alias_conflict":
        first = resolved.targets[0]
        resolved = replace(resolved, targets=(replace(first, target_ids=first.target_ids + ("alias",)),
                                              *resolved.targets[1:]))
        Path(sr.option(argv, "--resolved-campaign")).write_text(json.dumps(resolved.to_dict()))
        owners["alias"] = {**owners[first.target_ids[0]], "branch": "ak/other"}
    elif case == "recipe_changed":
        Path(resolved.targets[0].execution.recipe.path).write_text("{}")
    elif case == "anchor_changed":
        owners["cpu-0"]["anchor_build"] = "/different-original"
    elif case == "requests_changed":
        request = _request()
        request["n_predict"] = 1
        Path(owners["cpu-0"]["frozen_prompts"]).write_text(json.dumps(_prompts(request).to_dict()))
    elif case == "foreign_common":
        common = tmp_path / "common.json"
        common.write_text(json.dumps(["--model", "/foreign-model"]))
        argv += ["--common-args", str(common)]
    elif case == "overlap":
        owners["cpu-1"]["worktree"] = str(Path(owners["cpu-0"]["worktree"]) / "nested")
    elif case == "production_branch":
        owners["cpu-0"]["branch"] = "production-consolidated-v9"
    path.write_text(json.dumps(owners))
    monkeypatch.setattr(sr, "_drive", lambda *_a, **_kw: pytest.fail("invalid roster reached launch"))
    with pytest.raises(SystemExit) as caught:
        sr._main(argv)
    assert caught.value.code == 2
    assert not (tmp_path / "router").exists()


def test_a_validation_stage_stays_one_iteration_under_a_batched_schedule(tmp_path):
    original = ["--target-id", "t", "--worktree", str(tmp_path / "source")]
    ordinary = sr._batch_argv(original, None, 2, tmp_path / "b0")
    assert sr.option(ordinary, "--iterations") == "2"
    for flags in ({"validate_source": True}, {"validate_loo": True}):
        staged = sr._batch_argv(original, None, 2, tmp_path / "b1", **flags)
        assert sr.option(staged, "--iterations") == "1"
    # Batch size 1: the historical argv whatever the stage.
    assert sr._batch_argv(original, None, 1, tmp_path / "b2") == \
        sr._batch_argv(original, None, 1, tmp_path / "b2", validate_source=True)


def test_common_args_admit_the_longctx_surface_and_lane_binding(tmp_path):
    """The long-context surface is keep POLICY like the lane binding (serial_run.
    LONGCTX_SURFACE_FLAGS: resume_binding excludes it so turning it on at a batch
    boundary carries the lineage). The common-args admission list must accept it too,
    or the only way to opt in -- the shared common args -- refuses at startup."""
    _resolved, _owners, argv = _inputs(tmp_path, backends=("cpu",))
    common = tmp_path / "common.json"
    common.write_text(json.dumps(["--workers", "1", "--longctx-surface", "/x/spec.json",
                                  "--lane-targets", "/x/lt.json", "--lane", "lane0"]))
    targets, _skipped, _cpus = serial_roster.build_targets(
        Path(sr.option(argv, "--resolved-campaign")), Path(sr.option(argv, "--owned-targets")),
        target_root=Path(sr.option(argv, "--state-dir")) / "targets", common_path=common)
    assert sr.option(targets[0], "--longctx-surface") == "/x/spec.json"
    assert sr.option(targets[0], "--lane") == "lane0"


def test_keep_policy_flags_are_shared_policy_not_resume_identity():
    """27B GPU slot 6b: keep dimensions and the GPU claim posture ride the common argv and
    never orphan a continuation (serial_run.KEEP_POLICY_FLAGS)."""
    base = ["--target-id", "gpu-0", "--model", "/m.gguf"]
    extra = ["--keep-dimensions", "short_decode,capacity", "--keep-capacity-limit-gib", "62",
             "--gpu-cpu-region-claim", "off", "--longctx-surface", "/s.json"]
    assert sr.resume_binding(base + extra) == sr.resume_binding(base)


@pytest.mark.parametrize("sandbox,equals", [(None, False), ("off", False),
                                           ("on", False), ("off", True), ("on", True)])
def test_shared_author_sandbox_reaches_owner_parser_with_default_unchanged(
        tmp_path, monkeypatch, capsys, sandbox, equals):
    """Admission must preserve the owner's explicit value and historical default."""
    import argparse

    _, _, argv = _inputs(tmp_path, backends=("cpu",))
    common = tmp_path / "common.json"
    option = ([] if sandbox is None else
              [f"--actor-author-sandbox={sandbox}"] if equals else
              ["--actor-author-sandbox", sandbox])
    common.write_text(json.dumps(option))
    _forbid_execution(monkeypatch)
    _wire_gate_not_under_test(monkeypatch)
    monkeypatch.setattr(run.champion, "verify_startup", lambda **_kw: "a" * 40)
    monkeypatch.setattr(run, "_git", lambda *_a: "a" * 40)
    monkeypatch.setattr(run.workload_contract, "read_census",
                        lambda *_a: SimpleNamespace(n_embd=4096, dominant_quant="Q4_K", quant_label="Q4_K"))
    monkeypatch.setattr(run.workload_contract, "read_split_census",
                        lambda *_a: SimpleNamespace(n_embd=4096, dominant_quant="Q4_K", quant_label="Q4_K"))
    backend_for = run.actors.backend_for
    monkeypatch.setattr(run.actors, "backend_for",
                        lambda model, effort: replace(backend_for(model, effort), binary="/nonexistent/fixture-cli"))
    parsed = []
    original_parse = argparse.ArgumentParser.parse_args

    def capture_owner_parse(parser, *args, **kwargs):
        result = original_parse(parser, *args, **kwargs)
        if hasattr(result, "actor_author_sandbox"):
            parsed.append(result)
        return result

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture_owner_parse)
    assert sr._main([*argv, "--common-args", str(common), "--dry-run"]) == 0
    assert len(parsed) == 1
    assert parsed[0].actor_author_sandbox == (sandbox or "on")
    assert run._actor_sandbox(parsed[0]) == {"author_sandbox": sandbox != "off"}
    _assert_stdout_actor_wire_request(tmp_path, capsys.readouterr().out)


def test_author_sandbox_is_actor_provenance_not_target_or_resume_identity(tmp_path):
    _, _, argv = _inputs(tmp_path, backends=("cpu",))
    targets, _, _ = _build(argv)
    base = targets[0]
    off = [*base, "--actor-author-sandbox", "off"]
    on = [*base, "--actor-author-sandbox", "on"]
    assert sr.input_binding(off) != sr.input_binding(on)
    assert sr.resume_binding(off) == sr.resume_binding(on) == sr.resume_binding(base)
    assert sr._selected_identity(off) == sr._selected_identity(on)
    assert sr._scheduler_bindings([off]) == sr._scheduler_bindings([on])


@pytest.mark.parametrize("extra", [["--actor-author-sandbox-unknown", "off"],
                                   ["--actor-author-sandbox"]])
def test_shared_author_sandbox_does_not_admit_unknown_or_missing_option(
        tmp_path, monkeypatch, extra):
    _, _, argv = _inputs(tmp_path, backends=("cpu",))
    common = tmp_path / "common.json"
    common.write_text(json.dumps(extra))
    _forbid_execution(monkeypatch)
    with pytest.raises(SystemExit) as refused:
        sr._main([*argv, "--common-args", str(common), "--dry-run"])
    assert refused.value.code == 2
    assert not (tmp_path / "router").exists()


@pytest.mark.parametrize("sandbox", ["off", "on"])
def test_shared_author_sandbox_reaches_real_authenticated_control_startup(
        tmp_path, monkeypatch, sandbox):
    from . import serial_control
    from .test_serial_control import _http

    _, _, argv = _inputs(tmp_path, backends=("cpu",))
    argv[argv.index("--rounds") + 1] = "1"
    common = tmp_path / "common.json"
    common.write_text(json.dumps(["--actor-author-sandbox", sandbox]))
    child = tmp_path / "tiny.py"
    child.write_text(CHILD)
    monkeypatch.setattr(sr, "_child_command", lambda args: [sr.sys.executable, str(child), *args])
    _confine_fixture_child(tmp_path, monkeypatch)
    here = Path(sr.__file__).resolve()
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(here.parents[4]), str(here.parents[2]))))
    monkeypatch.setenv("AUTOKERNEL_CONTROL_TOKEN", "fixture-token")
    original_start = serial_control.SerialHTTPService.start
    snapshots = []

    def start_and_read(service):
        original_start(service)
        snapshots.append(_http(f"http://127.0.0.1:{service.server.server_address[1]}"))

    monkeypatch.setattr(serial_control.SerialHTTPService, "start", start_and_read)
    assert sr._main([*argv, "--common-args", str(common),
                    "--control-listen", "127.0.0.1:0",
                    "--control-origin", "http://localhost:8100"]) == 0
    assert len(snapshots) == 1 and snapshots[0]["owner_id"]
    seen = json.loads((tmp_path / "router" / "seen.jsonl").read_text())
    assert sr.option(seen["argv"], "--actor-author-sandbox") == sandbox
    pointer = Path(os.environ["AUTOKERNEL_CURRENT_SERIAL_RUN_POINTER"])
    published = json.loads(pointer.read_text())
    assert published["state_dir"] == str((tmp_path / "router").resolve())
    assert published["phase"] == "complete"
