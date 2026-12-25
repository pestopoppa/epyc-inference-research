"""Shared source build execution fixtures."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import stat
import subprocess
from dataclasses import replace
from pathlib import Path

from ..execution import worktree
from ..loop import (
    profile_preparation,
    scheduling,
    standalone_inputs,
    target_profile_execution,
    unified_driver,
)
from . import actor_preparation_fixtures as _actor_preparation
from . import profile_preparation_runtime_fixtures as _profile_preparation_runtime
from . import standalone_inputs_fixtures as _standalone_inputs
from . import unified_planner_fixtures as _unified_planner


class _ProfileActorBuildProvider(_profile_preparation_runtime.SyntheticSelectedProfileProvider):
    """Profile metadata author plus the unchanged generic held-receipt path."""

    def close_held_receipt(self, **request):
        if request["request"].request_id in self.requests:
            return super().close_held_receipt(**request)
        trusted = _standalone_inputs.FullHeldProvider.close_held_receipt(self, **request)
        binding = request["request"].accounting_binding
        if binding is None:
            return trusted
        # AKU-07k: a real provider authors the receipt with the request binding identity.
        return replace(trusted, receipt=replace(
            trusted.receipt, proposal_id=binding.proposal_id, backend=binding.backend,
            stage_class=binding.scheduler_stage_class))


def _plan(tmp_path: Path) -> worktree.BuildPlan:
    source = tmp_path / "source"
    actor = tmp_path / "actor"
    source.mkdir()
    actor.mkdir()
    return worktree.BuildPlan(
        worktree.SandboxPath.create(source, sandbox_root=tmp_path, production_trees=()),
        worktree.SandboxPath.create(tmp_path / "build", sandbox_root=tmp_path,
                                    production_trees=()),
        worktree.SandboxPath.create(actor, sandbox_root=tmp_path, production_trees=()),
        worktree.BuildParallelism(1), targets=("fixture",),
        cmake_defines=(("FIXTURE", "ON"),), cmake="/usr/bin/cmake")


def _git(tmp_path: Path, *, shadow_marker: Path | None = None):
    repo_path = tmp_path / "repo"
    repo_path.mkdir()
    subprocess.run(("git", "init", "-q", str(repo_path)), check=True)
    subprocess.run(("git", "-C", str(repo_path), "config", "user.email", "fixture@example"),
                   check=True)
    subprocess.run(("git", "-C", str(repo_path), "config", "user.name", "fixture"),
                   check=True)
    (repo_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\nproject(fixture C)\n"
        "add_executable(fixture main.c)\n", encoding="utf-8")
    (repo_path / "main.c").write_text("int main(void){return 0;}\n", encoding="utf-8")
    if shadow_marker is not None:
        shadow = repo_path / "autokernel" / "loop"
        shadow.mkdir(parents=True)
        (shadow.parent / "__init__.py").write_text("", encoding="utf-8")
        (shadow / "__init__.py").write_text("", encoding="utf-8")
        (shadow / "source_build_entrypoint.py").write_text(
            "from pathlib import Path\n"
            f"Path({str(shadow_marker)!r}).write_text('shadow imported')\n"
            "raise RuntimeError('actor source shadow was imported')\n",
            encoding="utf-8")
    subprocess.run(("git", "-C", str(repo_path), "add", "."), check=True)
    subprocess.run(("git", "-C", str(repo_path), "commit", "-q", "-m", "fixture"),
                   check=True)
    repo = worktree.GitRepo(repo_path)
    head = repo.head_commit()
    destination = worktree.SandboxPath.create(
        tmp_path / "snapshot", sandbox_root=tmp_path, production_trees=())
    snapshot = repo.add_worktree(destination, head, detach=True)
    return repo, snapshot, head


def _profiled_build_runtime(tmp_path: Path, *, source_revision: str,
                            build_plan: worktree.BuildPlan):
    materialized, _registry, target, old_binding, counter, original_profile = \
        _profile_preparation_runtime._fixture(tmp_path, selected_provider=True)
    actor_binary = tmp_path / "tiny-build-actor"
    build_advice = {
        "build_system": "cmake",
        "configured_options": [
            f"-D{name}={value}" for name, value in build_plan.effective_defines],
        "artifact_expectations": "owner must verify output",
    }
    actor_binary.write_text(
        "#!/usr/bin/env python3\nimport json,sys\np=sys.argv[-1]\n"
        "if 'Review this proposed preparation' in p:\n"
        " print(json.dumps({'accepted':True,'reason':'reviewed'}))\n"
        f"else:\n print(json.dumps({build_advice!r}))\n")
    actor_binary.chmod(actor_binary.stat().st_mode | stat.S_IXUSR)
    actor_profiles = {item.profile_id: item for item in (
        _actor_preparation._profile("actor-planner", "planner", actor_binary),
        _actor_preparation._profile("actor-critic", "critic", actor_binary),
    )}

    resolved_path = Path(materialized.manifest.driver_config.resolved_campaign_path)
    resolved = json.loads(resolved_path.read_text())
    resolved["campaign_id"] = "ak-profile-actor-build"
    resolved["actors"] = {"planner": "actor-planner", "critic": "actor-critic"}
    resolved["fallbacks"] = {"planner": [], "critic": []}
    source_name = next(iter(resolved["source_refs"]))
    source_ref = f"production-source:{source_name}:{source_revision}"
    resolved["source_refs"][source_name] = source_ref
    resolved["source_snapshot"][source_name]["ref"] = source_ref
    resolved_path.write_text(json.dumps(resolved))

    target_row = materialized.resolved.targets[0]
    allocation = scheduling.ResourceVector(1.0, (), 0)
    build_opportunity = _unified_planner.opportunity(
        kind="build_recipe", target=target_row, allocation=allocation.digest)
    profile_row = copy.deepcopy(original_profile)
    profile_row["opportunities"] = [build_opportunity]
    loaded = dict(old_binding.mechanism.loaded_identity)
    output = {
        "schema": target_profile_execution.PROFILE_OUTPUT_SCHEMA,
        "profile_content": profile_row, "loaded_identity": loaded,
        "artifact_identity": {"kind": "tiny-fixture", "sha256": "a" * 64},
        "measurement_carrier": {
            "schema": "epyc.autokernel.profile_measurement_carrier.v1",
            "profile_source_id": target_profile_execution.PROFILE_SOURCE_ID,
            "validation_source_id": target_profile_execution.VALIDATION_SOURCE_ID,
            "run_id": "source-build-profile", "profile_claim_tuple": {"fixture": True},
            "validation_claim_tuple": {"fixture": True},
        },
    }
    profiler = old_binding.mechanism.binary
    profiler.write_text(
        "#!/usr/bin/env python3\nfrom pathlib import Path\nimport json,sys\n"
        f"p=Path({str(counter)!r});p.write_text((p.read_text() if p.exists() else '')+'x')\n"
        f"print({json.dumps(output)!r})\n")
    profiler.chmod(profiler.stat().st_mode | stat.S_IXUSR)
    mechanism = target_profile_execution.ProfileMechanism(
        "tiny-profile", profiler, hashlib.sha256(profiler.read_bytes()).hexdigest(),
        tmp_path, {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}, loaded,
        2.0, 1.0, 65536)
    binding = profile_preparation.InstalledProfileMechanismBinding(mechanism, 120.0)
    request = next(iter(materialized.inputs.profile_requests.values())).to_dict()
    request["profile_contract"]["adapter_digest"] = binding.adapter_digest
    request = unified_driver.ProfilePreparationRequest.from_dict(request)
    document = materialized.manifest.to_dict()
    scheduler_config = scheduling.SchedulerConfig.from_dict(
        document["driver_config"]["scheduler_config"]
        | {"config_id": resolved["campaign_id"]})
    document["driver_config"]["scheduler_config"] = scheduler_config.to_dict()
    document["driver_config"]["scheduler_state"] = scheduling.initial_state(
        scheduler_config, resolved["campaign_id"]).to_dict()
    document["driver_config"]["profile_requests"] = {target: request.to_dict()}
    document["actor_identities"] = {"build_recipe": actor_profiles["actor-planner"].to_dict()}
    document["manifest_digest"] = standalone_inputs._digest({
        key: value for key, value in document.items() if key != "manifest_digest"})
    materialized = standalone_inputs.materialize(
        standalone_inputs.StartupManifest.from_dict(document))
    provider = _ProfileActorBuildProvider(tmp_path / "containers", {target: request})
    installed = profile_preparation.InstalledProfilePreparationBinding({target: binding})
    registry = standalone_inputs.ProviderRegistry({
        "fixture-lifecycle": standalone_inputs.ProviderBinding(
            lifecycle_provider=provider),
        "fixture-readiness": standalone_inputs.ProviderBinding(
            readiness_check=lambda: (True, None)),
    }, evidence_verifiers={"fixture-evidence": _standalone_inputs._verifier()},
        profile_bindings={"tiny-profile": installed})
    return materialized, registry, target, actor_profiles
