"""Serial roster enrollment and synthetic child confinement fixtures."""

import hashlib
import json
import os
import shutil
import textwrap
from dataclasses import replace
from pathlib import Path

from ..loop import (
    campaign,
    claim,
    serial_roster,
)
from ..loop import (
    resolved_recipe as rr,
)
from ..loop import (
    serial_run as sr,
)
from . import campaign_fixtures as _campaign
from . import glm_frozen_requests_fixtures as _glm_frozen_requests
from . import resolved_recipe_fixtures as _resolved_recipe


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
    registry, production, seeds, owners = _campaign._registry(), [], [], {}
    for index, backend in enumerate(backends):
        name = f"{backend}-{index}"
        root = tmp_path / name
        root.mkdir()
        build = root / "original-build"
        template = replace(_glm_frozen_requests._recipe(), model=str(tmp_path / "fixture-model"))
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
            artifact_identities=_resolved_recipe._artifacts(template, build=build), backend=backend,
            environment_policy=_resolved_recipe._policy(), port=18311, runtime_binary_dir=str(build / "bin"),
            runtime_ld_paths=(str(build / "bin"),),
            provenance={"export_sha256": "a" * 64, "instance_mode": "full", "source:fixture": "b" * 64})
        recipe_path, prompt_path = root / "launch.json", root / "prompts.json"
        recipe_path.write_text(json.dumps(launch.to_dict()))
        prompt_path.write_text(json.dumps(_glm_frozen_requests._manifest(_glm_frozen_requests._request()).to_dict()))
        registry["recipe"][name] = {**registry["recipe"]["recipe-a"], "ref": name,
            "path": str(recipe_path), "sha256": hashlib.sha256(recipe_path.read_bytes()).hexdigest()}
        registry["model"]["model-a"].update(path=launch.model.path, sha256=launch.model.sha256)
        target = _campaign._target(name, backend=backend, recipe=name, context=template.ctx, concurrency=template.np)
        target.update(speculation=launch.capability.speculation,
                      env={k: v for k, v in launch.launch_env if k != "LD_LIBRARY_PATH"})
        (seeds if backend == "cpu" or experimental_gpu else production).append(target)
        owners[name] = {"worktree": str(root / "source"), "anchor_build": str(build),
            "branch": ("ak/experimental/roster" if backend == "cpu" or experimental_gpu
                       else sr.champion.CANONICAL_BRANCH),
            "frozen_prompts": str(prompt_path), "calibrate_serving": 24 if backend == "cpu" else 2}
    if unowned:
        production.append(_campaign._target("unowned", model="model-b"))
    if missing:
        seeds.append(_campaign._target("offdisk", model="missing-model"))
    declaration = _campaign._manifest(production=production, seeds=seeds)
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
