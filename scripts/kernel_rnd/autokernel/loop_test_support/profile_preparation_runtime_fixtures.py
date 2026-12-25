"""Shared profile preparation runtime test fixtures."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import stat
from types import SimpleNamespace

from ..loop import planned_serving, scheduling
from ..loop import profile_preparation as pp
from ..loop import standalone_inputs as si
from ..loop import target_profile_execution as tp
from ..loop import unified_driver as ud
from ..loop import worker_lifecycle as wl
from . import campaign_control_fixtures as _campaign_control
from . import standalone_inputs_fixtures as _standalone_inputs
from . import unified_driver_fixtures as _unified_driver
from . import unified_planner_fixtures as _unified_planner


class SyntheticSelectedProfileProvider(_standalone_inputs.FullHeldProvider):
    """Test-only original author of selected metadata; no hardware authority."""

    def __init__(self, root, requests):
        super().__init__(root)
        self.requests = {"profile-" + pp.state.digest(item.to_dict())[:24]: item
                         for item in requests.values()}

    def close_held_receipt(self, *, authorization, request, worker_id,
                           worker_generation, container_identity,
                           lifecycle_started_at, released_at, deadline):
        del container_identity, deadline
        original = self.requests[request.request_id]
        proposal = original.stage_proposal
        assert json.loads(request.argv[1]) == original.to_dict()
        receipt = scheduling.HeldClaimReceipt(
            f"synthetic-profile:{worker_id}:{worker_generation}", proposal.proposal_id,
            proposal.backend, proposal.stage_class, lifecycle_started_at, released_at,
            worker_generation, authorization.grant.generation,
            (f"synthetic-profile-claim:{authorization.container_id}",),
            0.5, (), 0, ("0",), {proposal.proposal_id: 1.0})
        return wl.TrustedHeldClaimReceipt(
            request.request_id, request.plan_digest, worker_id, worker_generation,
            authorization.grant.grant_id, authorization.grant.generation,
            authorization.container_id, authorization.grant.clock_domain,
            lifecycle_started_at, released_at, receipt)


def _fixture(tmp_path, *, malformed=None, return_code=0, selected_provider=False, backend="cpu",
             fail_from=None):
    document = _standalone_inputs._document(tmp_path)
    if backend == "gpu":
        recipe = _unified_planner.canonical_recipe(backend="gpu")
        seed, _, resolved, resolved_target, digest = _unified_driver.runtime_driver(git_source=True, recipe=recipe)
        (tmp_path / "resolved.json").write_text(json.dumps(resolved.to_dict()))
        document["driver_config"].update({
            "runtime_anchors": {digest: _unified_planner.runtime_anchor(resolved_target, recipe, tmp_path)},
            "profiles": {key: value.to_dict() for key, value in seed.profiles.items()},
            "runtime_dimensions": {}, "experiment_plans": {}, "execution_inputs": {}})
        document["manifest_digest"] = si._digest({key: value for key, value in document.items()
                                                 if key != "manifest_digest"})
    target, profile = next(iter(document["driver_config"]["profiles"].items()))
    profile = copy.deepcopy(profile)
    profile["opportunities"] = []
    initial = si.materialize(si.StartupManifest.from_dict(document))
    recipe = initial.inputs.runtime_anchors.recipes[target]
    arm = planned_serving.arm_identity(recipe.template, recipe)
    loaded = {"target_revision_digest": target, "model_digest": arm["model_digest"],
              "quantization": profile["quant"], "recipe_digest": recipe.snapshot_digest,
              "executable_digest": arm["executable_digest"], "dso_digest": arm["dso_set_digest"]}
    output = {"schema": tp.PROFILE_OUTPUT_SCHEMA, "profile_content": profile,
              "loaded_identity": loaded, "artifact_identity": {"kind": "tiny-fixture", "sha256": "a" * 64},
              "measurement_carrier": {"schema": "epyc.autokernel.profile_measurement_carrier.v1",
                  "profile_source_id": tp.PROFILE_SOURCE_ID, "validation_source_id": tp.VALIDATION_SOURCE_ID,
                  "run_id": "synthetic-profile-fixture", "profile_claim_tuple": {"fixture": True},
                  "validation_claim_tuple": {"fixture": True}}}
    if malformed:
        output[malformed[0]] = malformed[1]
    counter = tmp_path / "launch-count"
    profiler = tmp_path / "tiny-profiler"
    profiler.write_text("#!/usr/bin/env python3\nfrom pathlib import Path\nimport json,sys\n"
        "request=json.loads(sys.argv[1])\n"
        f"assert request['target_revision_digest']=={target!r}\n"
        f"p=Path({str(counter)!r});n=len(p.read_text()) if p.exists() else 0\n"
        f"p.write_text((p.read_text() if p.exists() else '')+'x')\n"
        + (f"if n>={fail_from}: print('not-json'); raise SystemExit(1)\n" if fail_from is not None else "") +
        f"print({json.dumps(output)!r})\nraise SystemExit({return_code})\n")
    profiler.chmod(profiler.stat().st_mode | stat.S_IXUSR)
    mechanism = tp.ProfileMechanism("tiny-profile", profiler,
        hashlib.sha256(profiler.read_bytes()).hexdigest(), tmp_path,
        {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}, loaded, 2.0, 1.0, 65536)
    binding = pp.InstalledProfileMechanismBinding(mechanism, 120.0)
    stage = scheduling.StageProposal(
        proposal_id=f"profile:installed:{backend}", submitted_at=1.0, backend=recipe.backend,
        target_revision=target, alias_identity=initial.resolved.targets[0].workload_signature,
        frontier_id=target, production_frontier=True, seed_id=None,
        stage_class="prerequisite", estimated_duration_seconds=3.0,
        estimated_claims=scheduling.ResourceVector(1.0, (), 0), eligible=True,
        eligibility_ref="1" * 64, reservation_kind=None, full_region=True,
        compatibility_authority_refs=(), safe_chunking_declared=False)
    request = ud.ProfilePreparationRequest.from_dict({"schema": ud.PROFILE_REQUEST_SCHEMA,
        "target_revision_digest": target, "stage_proposal": stage.to_dict(),
        "profile_contract": {"schema": ud.PROFILE_CONTRACT_SCHEMA,
                             "adapter_id": "tiny-profile", "adapter_digest": binding.adapter_digest}})
    document["driver_config"]["profiles"] = {}
    document["driver_config"]["profile_requests"] = {target: request.to_dict()}
    document["manifest_digest"] = si._digest({key: value for key, value in document.items()
                                              if key != "manifest_digest"})
    materialized = si.materialize(si.StartupManifest.from_dict(document))
    containers = tmp_path / "containers"
    containers.mkdir()
    provider = (SyntheticSelectedProfileProvider(containers, {target: request})
                if selected_provider else _standalone_inputs.FullHeldProvider(containers))
    installed = pp.InstalledProfilePreparationBinding({target: binding})
    registry = si.ProviderRegistry({
        "fixture-lifecycle": si.ProviderBinding(lifecycle_provider=provider),
        "fixture-readiness": si.ProviderBinding(readiness_check=lambda: (True, None))},
        evidence_verifiers={"fixture-evidence": _standalone_inputs._verifier()},
        profile_bindings={"tiny-profile": installed})
    return materialized, registry, target, binding, counter, profile


def _start(materialized, registry):
    report = materialized.preflight(registry)
    assert report["status"] == "ready", report
    config = materialized.manifest.driver_config
    controller, runtime = si.runtime_factory(materialized, registry)(materialized.resolved,
        SimpleNamespace(store=config.store_path, config_generation=config.config_generation,
                        snapshot_version=3))
    controller.apply_command(_campaign_control._command(materialized.resolved, "resume", "resume", 0))
    assert runtime.recover().status == "recovered"
    return controller, runtime


def _unresolved_settlement(controller, monkeypatch):
    """Make the settlement transaction unresolvable AFTER the original publication.

    AKU-07k (768249e16) verifies every provider receipt against the request's accounting
    binding before the lifecycle retains it, so a provider whose receipt is not for the
    selected proposal can no longer publish at all. The retained-output / unsettled state
    these tests exercise is reached with the original (selected) provider and a settlement
    that cannot resolve, which is the real remaining way to be published-but-unsettled."""
    def refuse(_request):
        raise RuntimeError("fixture: settlement verifier unavailable")
    # The owner pins the controller's bound methods (_selected_implementation), so the fault
    # goes in the controller's own trusted settlement-verifier seam, not a method patch.
    monkeypatch.setattr(controller, "_driver_settlement_validator", refuse)
