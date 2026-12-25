from __future__ import annotations

import json
import hashlib
import tempfile
from pathlib import Path
from ..loop import planned_serving, scheduling, scoped_evidence as evidence
from ..loop import unified_driver as driver
from ..loop import unified_planner as planner
from . import unified_planner_fixtures as _planner_fixtures  # patched via module attrs

from contextlib import contextmanager
import time
from ..loop import campaign, campaign_control, experiment_plan as ep, measurement_capture as mc
from ..loop import planned_serving as ps, scoped_evidence, serving
from . import experiment_plan_fixtures as _experiment_plan
from . import unified_planner_fixtures as _unified_planner


class FakeController:
    def __init__(self, campaign_id: str, config_digest: str, *, available: bool = True,
                 uncertain_once: bool = False, scheduler_engine=None):
        self.campaign_id = campaign_id
        self.config_digest = config_digest
        self.available = available
        self.uncertain_once = uncertain_once
        self.records = {}
        self.receipts = {}
        self.scheduler = scheduler_engine

    def unified_driver_readiness(self):
        return {"schema": driver.READINESS_SCHEMA, "campaign_id": self.campaign_id,
                "config_digest": self.config_digest, "config_generation": 1,
                "supervisor_incarnation": 1, "control_revision": 0,
                "admission_open": self.available, "provider_available": self.available,
                "reason": "ready" if self.available else "trusted provider unavailable",
                "scheduler_projection_digest": self.scheduler.operational_projection(
                ).projection_digest}

    def unified_driver_transaction(self, value):
        catalog_id = value["catalog_id"]
        prior = self.records.get(catalog_id)
        if prior is not None and prior != value:
            raise AssertionError("conflicting retry")
        if prior is not None:
            return self.receipts[catalog_id] | {"status": "duplicate"}
        assert value["scheduler_projection_digest"] == self.scheduler.operational_projection(
        ).projection_digest
        stages = [scheduling.StageProposal.from_dict(item)
                  for item in value["stage_proposals"]]
        preview = self.scheduler.preview_selection(stages, now=value["observed_at"])
        assert preview.selection.status == "selected"
        self.records[catalog_id] = value
        self.scheduler.apply_preview(preview)
        transition_id = driver._digest({"catalog_id": catalog_id,
                                        "selection": preview.selection.to_dict()})
        receipt = {"schema": driver.TRANSACTION_RECEIPT_SCHEMA,
                   "catalog_id": catalog_id, "transition_id": transition_id,
                   "status": "accepted", "selection": preview.selection.to_dict()}
        self.receipts[catalog_id] = receipt
        if self.uncertain_once:
            self.uncertain_once = False
            raise OSError("reply lost after append")
        return receipt


def _prompt_manifest(recipe):
    prompts = []
    for prompt_id in ("p1", "p2"):
        body = json.dumps({"cache_prompt": False, "n_predict": recipe.template.n_predict,
                           "prompt": prompt_id, "temperature": recipe.template.temperature,
                           "top_k": recipe.template.top_k, "top_p": recipe.template.top_p},
                          sort_keys=True, separators=(",", ":")).encode()
        prompts.append({"prompt_id": prompt_id, "prompt": prompt_id,
                        "n_predict": recipe.template.n_predict,
                        "temperature": recipe.template.temperature,
                        "top_p": recipe.template.top_p, "top_k": recipe.template.top_k,
                        "cache_prompt": False,
                        "request_digest": hashlib.sha256(body).hexdigest()})
    body = {"schema": planned_serving.PROMPT_SCHEMA, "version": "fixture-v1",
            "prompts": prompts}
    return planned_serving.FrozenPromptManifest.from_dict(
        {**body, "digest": driver._digest(body)})


def runtime_driver(*, controller=None, git_source=False, with_execution_input=True,
                   recipe=None):
    supplied_recipe = recipe is not None
    recipe = _planner_fixtures.canonical_recipe() if recipe is None else recipe
    enrolled = (_planner_fixtures.campaign_for_recipe(
        recipe, model_path=recipe.model.path, model_sha=recipe.model.sha256)
        if supplied_recipe else _planner_fixtures.campaign_for_recipe(recipe))
    if git_source:
        revision = "a" * 40
        row = enrolled.to_dict()
        ref = f"production-source:kernel:{revision}"
        row["source_refs"] = {"kernel": ref}
        row["source_snapshot"]["kernel"]["ref"] = ref
        enrolled = driver.campaign.ResolvedCampaign.from_dict(row)
    target = enrolled.targets[0]
    digest = planner._target_digest(target)
    with tempfile.TemporaryDirectory(prefix="_runtime_driver_anchor_") as anchor_dir:
        anchors = _planner_fixtures.prepared(enrolled, {digest: _planner_fixtures.runtime_anchor(target, recipe, Path(anchor_dir))})
    pair = planner.enumerate_runtime_dimensions(anchors.recipes[digest], [_planner_fixtures.dimension()])[0]
    _, engine = _planner_fixtures.scheduler()
    if controller is None:
        controller = FakeController(
            enrolled.campaign_id, driver.campaign_control.resolved_config_digest(enrolled),
            scheduler_engine=engine)
    elif controller.scheduler is None:
        controller.scheduler = engine
    instance = driver.UnifiedCampaignDriver(
        resolved_campaign=enrolled,
        controller=controller,
        scheduler_engine=engine,
        profiles={digest: _planner_fixtures.profile(target, pair=pair)},
        evidence_index=evidence.EvidenceIndex((), current_epoch="epoch-1"),
        runtime_anchors=anchors,
        runtime_dimensions={digest: [_planner_fixtures.dimension()]},
        experiment_plans={"opp-runtime_recipe:threads-4-8": _planner_fixtures.experiment(pair, digest)},
        profile_requests={},
        actor_identities={"source": {"build": "1" * 64},
                          "build_recipe": {"build": "2" * 64}},
        native_artifact_sink_ref="native:capture",
        execution_inputs=({digest: driver.ExecutionInput(
            digest, _prompt_manifest(recipe), 30.0, 2.0, "planned-serving/v1")}
            if with_execution_input else {}))
    return instance, engine, enrolled, target, digest


@contextmanager
def _stack(tmp_path, *, version, backend="cpu", instrument_id_override=None,
           wrong_model=False):
    recipe = _unified_planner.canonical_recipe(backend=backend)
    campaign_row = _unified_planner.campaign_for_recipe(recipe).to_dict()
    source_ref = "production-source:kernel:" + "a" * 40
    campaign_row["source_refs"] = {"kernel": source_ref}
    campaign_row["source_snapshot"]["kernel"]["ref"] = source_ref
    resolved = campaign.ResolvedCampaign.from_dict(campaign_row)
    target = resolved.targets[0]
    digest = planner._target_digest(target)
    anchors = planner.prepare_runtime_anchors(
        resolved, {digest: _unified_planner.runtime_anchor(target, recipe, tmp_path)})
    pair = planner.enumerate_runtime_dimensions(anchors.recipes[digest], [_unified_planner.dimension()])[0]
    scheduler_config, _ = _unified_planner.scheduler(backend)
    scheduler_config = scheduling.SchedulerConfig.from_dict(
        scheduler_config.to_dict() | {"config_id": resolved.campaign_id})
    engine = scheduling.SchedulerEngine(
        scheduler_config, scheduling.initial_state(scheduler_config, resolved.campaign_id))
    store_path = tmp_path / "controller"
    store_path.mkdir(mode=0o700)
    loaded = None
    if version == 2:
        from ..loop import observation_binding as ob
        store = mc.ArtifactStore(store_path / "unified-native-artifacts")
        try:
            loaded = ob.seal_loaded_instrument(
                store=store, measurement_callable=serving._measure_once,
                fence_clock=time.monotonic, serving_timer=time.time).to_dict()
        finally:
            store.close()
    identity_kwargs = {} if loaded is None else {"loaded_instrument": loaded}
    # Construct startup configuration in the requested version before planning.
    plan_row = {
        **_experiment_plan.plan_dict(instrument="serving", unit="process"),
        "schema": ep.PLAN_SCHEMA if version == 1 else ep.PLAN_SCHEMA_V2,
        "campaign_id": resolved.campaign_id, "target_revision": digest,
        "metric": "aggregate_tok_s", "changed_factors": ["threads"],
        "required_witnesses": ["native-capture-v1"],
        "anchor_identity": ps.arm_identity(pair.anchor.template, pair.anchor,
                                           **identity_kwargs),
        "candidate_identity": ps.arm_identity(pair.candidate.template, pair.candidate,
                                              **identity_kwargs),
        **({} if loaded is None else {"loaded_instrument": loaded}),
    }
    if wrong_model:
        plan_row["anchor_identity"]["model_digest"] = "f" * 64
    plan = ep.ExperimentPlan.from_dict(plan_row)
    instrument_id = ("planned-serving/v1" if loaded is None
                     else loaded["identity_sha256"])
    if instrument_id_override is not None:
        instrument_id = instrument_id_override
    with campaign_control.CampaignController(
            resolved, store_path, snapshot_version=3, scheduler_engine=engine,
            readiness_check=lambda: (True, None)) as controller:
        instance = driver.UnifiedCampaignDriver(
            resolved_campaign=resolved, controller=controller, scheduler_engine=engine,
            profiles={digest: _unified_planner.profile(target, backend=backend, pair=pair)},
            evidence_index=scoped_evidence.EvidenceIndex((), current_epoch="epoch-1"),
            runtime_anchors=anchors, runtime_dimensions={digest: [_unified_planner.dimension()]},
            experiment_plans={"opp-runtime_recipe:threads-4-8": plan},
            profile_requests={}, actor_identities={}, native_artifact_sink_ref="native:capture",
            execution_inputs={digest: driver.ExecutionInput(
                digest, _prompt_manifest(recipe), 30.0, 2.0, instrument_id)},
        )
        payload_digest = campaign_control.command_digest(
            operation="resume", payload={}, campaign_id=resolved.campaign_id,
            config_generation=1)
        controller.apply_command({
            "schema": campaign_control.COMMAND_SCHEMA,
            "campaign_id": resolved.campaign_id, "config_generation": 1,
            "request_id": "resume-version-test", "operation": "resume", "payload": {},
            "payload_digest": payload_digest, "expected_control_revision": 0,
        })
        yield instance, engine, plan, pair, loaded
