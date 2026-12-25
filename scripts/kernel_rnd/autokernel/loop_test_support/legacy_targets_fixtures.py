"""Fail-fast guards for selection-only legacy target tests."""

import json

import pytest

from ..loop import campaign, campaign_cli, run
from . import campaign_fixtures as _campaign
from . import glm_frozen_requests_fixtures as _glm_frozen_requests


def _forbid_execution(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("selection reached execution or a provider")
    for module, names in ((run.claim, ("hold", "hold_cpu")),
                          (run.pool, ("provision", "drive")),
                          (run.gates, ("compiles", "op_correctness")),
                          (run.actors, ("AgentPlanner", "AgentCritic"))):
        for name in names:
            monkeypatch.setattr(module, name, forbidden)


def _resolved(*, backend="cpu", seed=False, changes=None, missing=False):
    _, launch = _glm_frozen_requests._canonical_launch(18311)
    row = _campaign._target("selected", backend=backend, context=launch.template.ctx,
                  concurrency=launch.template.np)
    row.update(speculation=launch.capability.speculation,
               env={key: value for key, value in launch.launch_env if key != "LD_LIBRARY_PATH"})
    row.update(changes or {})
    registry = _campaign._registry()
    registry["model"]["model-a"].update(path=launch.model.path, sha256=launch.model.sha256)
    if missing:
        del registry["model"]["model-a"]
    declaration = _campaign._manifest(**{"seeds" if seed else "production": [row]})
    declaration["resources"]["cpu_logical"] = list(range(96))
    resolved = campaign.resolve_manifest(campaign.CampaignManifest.from_dict(declaration),
                                         registry_snapshot=registry)
    return resolved, launch


def _argv(tmp_path, resolved, launch, *, cpu, envelope=False):
    path = tmp_path / "resolved.json"
    body = campaign_cli.build_output(resolved, verify_artifacts=False) if envelope else resolved.to_dict()
    path.write_text(json.dumps(body))
    argv = ["--worktree", str(tmp_path / "source"), "--anchor-build", launch.build_dir,
            "--store", str(tmp_path / "store"), "--resolved-campaign", str(path),
            "--target-id", "selected", "--dry-run"]
    if cpu:
        recipe_path, prompts_path = tmp_path / "launch.json", tmp_path / "prompts.json"
        recipe_path.write_text(json.dumps(launch.to_dict()))
        prompts_path.write_text(json.dumps(_glm_frozen_requests._manifest(_glm_frozen_requests._request()).to_dict()))
        argv += ["--cpu-serving-launch", str(recipe_path), "--frozen-prompts", str(prompts_path),
                 "--experimental-branch", "ak/experimental/connector"]
    return argv
