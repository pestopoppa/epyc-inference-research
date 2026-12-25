"""Shared fixtures for cpu screen tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..loop import campaign, run
from ..loop import resolved_recipe as rr
from . import campaign_fixtures as _campaign
from . import glm_frozen_requests_fixtures as _glm_frozen_requests


def _inputs(fixture):
    _, source = _glm_frozen_requests._canonical_launch(18311)
    model = fixture.root / f"{run.bench.MEASURED_FLOOR_MODEL_STEM}.gguf"
    branch = "ak/experimental/reduced-source"
    run._git(fixture.repo, "checkout", "-b", branch)

    def install(build):
        directory = Path(build) / "bin"
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("llama-server", "libggml-cpu.so"):
            (directory / name).write_bytes(b"synthetic-not-executed-" + Path(build).name.encode())

    install(fixture.startup_anchor)
    command = list(source.command_argv)
    command[0] = str(fixture.startup_anchor / "bin/llama-server")
    command[command.index("-m") + 1] = str(model)
    template = rr.canonical_recipe_projection(name="cpu-common-screen", command_argv=command,
        topology_prefix=source.topology_prefix, n_predict=512, temperature=0.0, top_k=1)

    def identity(role, path):
        return rr.ArtifactDigest(role, str(path), hashlib.sha256(path.read_bytes()).hexdigest()).to_dict()

    build = fixture.startup_anchor
    launch = rr.resolve_canonical_launch(template, build_dir=build, command_argv=command,
        topology_prefix=source.topology_prefix, launch_environment={"LD_LIBRARY_PATH": str(build / "bin")},
        artifact_identities={"model": identity("model", model), "drafter": None,
            "executable": identity("executable", build / "bin/llama-server"),
            "dsos": [identity("dso", build / "bin/libggml-cpu.so")]},
        backend="cpu", environment_policy=source.environment_policy, port=18311,
        runtime_binary_dir=str(build / "bin"), runtime_ld_paths=(str(build / "bin"),),
        provenance=dict(source.provenance))
    registry = _campaign._registry()
    registry["model"]["model-a"].update(path=str(model), sha256=launch.model.sha256)
    target = _campaign._target("selected", backend="cpu", context=template.ctx, concurrency=template.np)
    target.update(speculation=launch.capability.speculation, env={})
    declaration = _campaign._manifest(seeds=[target], production=[])
    declaration["resources"].update(cpu_logical=list(range(96)), gpu_ids=[])
    resolved = campaign.resolve_manifest(campaign.CampaignManifest.from_dict(declaration),
                                         registry_snapshot=registry)
    prompts = _glm_frozen_requests._manifest(_glm_frozen_requests._request())
    options = ["--target-id", "selected", "--experimental-branch", branch, "--serving-pairs", "2",
               "--no-node-profile"]
    for flag, name, body in (("--cpu-serving-launch", "cpu.json", launch.to_dict()),
                             ("--frozen-prompts", "prompts.json", prompts.to_dict()),
                             ("--resolved-campaign", "campaign.json", resolved.to_dict())):
        path = fixture.root / name
        path.write_text(json.dumps(body))
        options += [flag, str(path)]
    return launch, prompts, options, install
