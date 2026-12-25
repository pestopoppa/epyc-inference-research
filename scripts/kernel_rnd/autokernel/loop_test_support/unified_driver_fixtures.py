from __future__ import annotations

import json
import hashlib
import tempfile
from pathlib import Path
from ..loop import planned_serving, scheduling, scoped_evidence as evidence
from ..loop import unified_driver as driver
from ..loop import unified_planner as planner
from . import unified_planner_fixtures as _planner_fixtures  # patched via module attrs
from .unified_planner_fixtures import (
    dimension,
    prepared,
    profile,
    runtime_anchor,
    scheduler,
)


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
        anchors = prepared(enrolled, {digest: runtime_anchor(target, recipe, Path(anchor_dir))})
    pair = planner.enumerate_runtime_dimensions(anchors.recipes[digest], [dimension()])[0]
    _, engine = scheduler()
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
        profiles={digest: profile(target, pair=pair)},
        evidence_index=evidence.EvidenceIndex((), current_epoch="epoch-1"),
        runtime_anchors=anchors,
        runtime_dimensions={digest: [dimension()]},
        experiment_plans={"opp-runtime_recipe:threads-4-8": _planner_fixtures.experiment(pair, digest)},
        profile_requests={},
        actor_identities={"source": {"build": "1" * 64},
                          "build_recipe": {"build": "2" * 64}},
        native_artifact_sink_ref="native:capture",
        execution_inputs=({digest: driver.ExecutionInput(
            digest, _prompt_manifest(recipe), 30.0, 2.0, "planned-serving/v1")}
            if with_execution_input else {}))
    return instance, engine, enrolled, target, digest
