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

from pathlib import Path
import time
import pytest
from .. import journal
from ..loop import actor_preparation_state as state
from ..loop import campaign_control, target_profile_execution as execution
from ..loop import unified_driver, worker_lifecycle
from . import worker_lifecycle_fixtures as _worker_lifecycle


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


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def profile_output(loaded, run_id="profile-run-1"):
    return {
        "schema": execution.PROFILE_OUTPUT_SCHEMA,
        "profile_content": {"hotspots": [{"symbol": "kernel_x", "samples": 8}]},
        "loaded_identity": loaded,
        "artifact_identity": {"kind": "profile-json", "sha256": "5" * 64},
        "measurement_carrier": {
            "schema": "epyc.autokernel.profile_measurement_carrier.v1",
            "profile_source_id": execution.PROFILE_SOURCE_ID,
            "validation_source_id": execution.VALIDATION_SOURCE_ID,
            "run_id": run_id,
            "profile_claim_tuple": {"claim_id": "profile-claim-1"},
            "validation_claim_tuple": {"claim_id": "validation-claim-1"},
        },
    }


def selected_profile_owner(tmp_path: Path, *, return_code: int = 0, stdout: str | None = None,
                           register: bool = True):
    """One driver-issued selected profile transition on a real v3 controller."""
    driver, _fixture_engine, enrolled, target, target_digest = _unified_driver.runtime_driver()
    base_config, _ = _unified_planner.scheduler()
    config = scheduling.SchedulerConfig.from_dict(
        base_config.to_dict() | {"config_id": enrolled.campaign_id})
    initial = scheduling.initial_state(config, enrolled.campaign_id)
    engine = scheduling.SchedulerEngine(config, initial)
    driver.scheduler = engine
    cost = scheduling.ResourceVector(1.0, (), 0)
    stage = scheduling.StageProposal(
        proposal_id="profile:actual", submitted_at=1, backend="cpu",
        target_revision=target_digest, alias_identity=target.workload_signature,
        frontier_id=target_digest, production_frontier=True, seed_id=None,
        stage_class="prerequisite", estimated_duration_seconds=10,
        estimated_claims=cost, eligible=True, eligibility_ref="2" * 64,
        reservation_kind=None, full_region=True,
        compatibility_authority_refs=(), safe_chunking_declared=False)
    driver.profiles = {}
    driver.profile_requests = {target_digest: unified_driver.ProfilePreparationRequest.from_dict({
        "schema": unified_driver.PROFILE_REQUEST_SCHEMA,
        "target_revision_digest": target_digest, "stage_proposal": stage.to_dict(),
        "profile_contract": {"schema": unified_driver.PROFILE_CONTRACT_SCHEMA,
                             "adapter_id": "fixture-profile", "adapter_digest": "9" * 64}})}
    containers = tmp_path / "containers"
    containers.mkdir()
    provider = _worker_lifecycle.ReceiptProvider(containers)
    store = tmp_path / "store"
    controller = campaign_control.CampaignController(
        enrolled, store, snapshot_version=3, scheduler_engine=engine,
        lifecycle_provider=provider, readiness_check=lambda: (True, None))
    controller.__enter__()
    controller.apply_command(_campaign_control._command(enrolled, "resume", "resume", 0))
    driver.controller = controller
    issued = driver.tick(now=1)
    selected = driver.materialize_profile(issued)
    loaded = {
        "target_revision_digest": target_digest, "model_digest": "1" * 64,
        "quantization": "fixture", "recipe_digest": "2" * 64,
        "executable_digest": "3" * 64, "dso_digest": "4" * 64}
    output = profile_output(loaded)
    body = json.dumps(output) if stdout is None else stdout
    profiler = tmp_path / "fake-profiler"
    profiler.write_text(
        "#!/usr/bin/env python3\nprint(" + repr(body) + ")\nraise SystemExit("
        + str(return_code) + ")\n")
    profiler.chmod(profiler.stat().st_mode | stat.S_IXUSR)
    mechanism = execution.ProfileMechanism(
        "fixture-profile", profiler, _sha(profiler), tmp_path,
        {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}, loaded, 1.0, 0.5, 4096)
    producer = execution.TargetProfileExecution(controller=controller, mechanism=mechanism)
    if register:
        controller.register_target_profile_producer(producer)
    return SimpleNamespace(
        driver=driver, controller=controller, issued=issued, selected=selected,
        producer=producer, mechanism=mechanism, loaded=loaded, output=output,
        target=target_digest, store=store, provider=provider, enrolled=enrolled,
        config=config, initial=initial, engine=engine)


def prepare_selected(owner, producer=None, *, selected_work="selected"):
    now = time.monotonic()
    work = owner.selected
    return (producer or owner.producer).prepare(
        profile_request=work.profile_request.to_dict(), catalog_id=work.catalog_id,
        transition_id=work.transition_id, stage_plan_digest=work.stage_plan_digest,
        clock_domain=worker_lifecycle.monotonic_clock_domain(),
        verified_at=now, valid_until=now + 30.0,
        selected_work=work if selected_work == "selected" else selected_work)


def _journal_rows(owner):
    return journal.Journal(str(owner.store / "journal"),
                           campaign_id=owner.enrolled.campaign_id).read_all()


def _held_events(owner):
    return [row.payload for row in _journal_rows(owner)
            if row.kind == journal.KIND_WORKER_LIFECYCLE
            and row.payload["event"] == "OWNED_HELD_RECEIPT_RETAINED"]


def _assert_spent_without_profile(owner):
    controller = owner.controller
    assert not controller._actor_profile_execution_reservations
    held, terminal = next(iter(controller._actor_profile_execution_settlements.values()))
    [retained] = _held_events(owner)
    assert retained["request_id"] == terminal.request_id
    assert held.to_dict() == retained["data"]["receipt"]
    assert held.ended_at - held.started_at > 0
    assert held.proposal_id == owner.selected.selection.proposal.proposal_id
    assert not any(row.kind == journal.KIND_ACTOR_PREPARATION
                   and row.payload["event"] == "PROFILE_VERIFIED" for row in _journal_rows(owner))


def exercise_owned_profiler(tmp_path, return_code):
    owner = selected_profile_owner(tmp_path, return_code=return_code)
    controller = owner.controller
    if return_code:
        with pytest.raises(execution.ProfileExecutionRefused,
                           match="terminal was not successful"):
            prepare_selected(owner)
        _assert_spent_without_profile(owner)
        controller.close()
        return
    receipt = prepare_selected(owner)
    assert not controller._actor_profile_execution_reservations
    assert len(_held_events(owner)) == 1
    assert controller.verified_target_profile(
        request={"unused": "actor request"}, request_digest="9" * 64,
        stage_plan_digest="0" * 64, campaign_digest=controller.config_digest,
        target_revision_digest=owner.target, now=time.monotonic(),
        clock_domain=worker_lifecycle.monotonic_clock_domain()) == receipt
    assert receipt.target_profile_digest == state.digest({
        "profile_content": owner.output["profile_content"], "loaded_identity": owner.loaded,
        "artifact_identity": owner.output["artifact_identity"]})
    [published] = [row.payload for row in _journal_rows(owner)
                   if row.kind == journal.KIND_ACTOR_PREPARATION]
    assert published["event"] == "PROFILE_VERIFIED"
    assert published["catalog_id"] == owner.selected.catalog_id
    assert published["transition_id"] == owner.selected.transition_id
    controller.close()
    with campaign_control.CampaignController(
            owner.enrolled, owner.store, snapshot_version=3,
            scheduler_engine=scheduling.SchedulerEngine(owner.config, owner.initial),
            readiness_check=lambda: (True, None)) as recovered:
        replayed = recovered.current_actor_profile(owner.target)
        assert replayed is not None
        assert replayed.target_profile_digest == receipt.target_profile_digest
