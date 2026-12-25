from __future__ import annotations

import hashlib
import json

import pytest

from . import campaign, planned_serving, scheduling, scoped_evidence as evidence
from . import unified_planner as planner
from .resolved_recipe import (CanonicalResolvedRecipe)
from ..loop_test_support.unified_planner_fixtures import (
    campaign_for_recipe,
    canonical_recipe,
    dimension,
    experiment,
    opportunity,
    prepared,
    profile,
    resolved_campaign,
    runtime_anchor,
    scheduler,
)




























def run(tmp_path, *, backend="cpu", include_missing=False, source_actor=None, build_actor=None,
        stop=lambda: False, stage_handler=None):
    anchor = canonical_recipe(backend=backend)
    enrolled = campaign_for_recipe(anchor, include_missing=include_missing)
    ready = next(row for row in enrolled.targets if row.status == "ready")
    digest = planner._target_digest(ready)
    _, engine = scheduler(backend)
    anchors = prepared(enrolled, {digest: runtime_anchor(ready, anchor, tmp_path)})
    pair = planner.enumerate_runtime_dimensions(anchors.recipes[digest], [dimension()])[0]
    return planner.plan_iteration(
        resolved_campaign=enrolled, profiles={digest: profile(ready, backend=backend, pair=pair)},
        evidence_index=evidence.EvidenceIndex((), current_epoch="epoch-1"),
        runtime_anchors=anchors,
        runtime_dimensions={digest: [dimension()]},
        source_actor=source_actor or (lambda *_: (_ for _ in ()).throw(AssertionError())),
        build_actor=build_actor or (lambda *_: (_ for _ in ()).throw(AssertionError())),
        scheduler_engine=engine,
        experiment_plans={"opp-runtime_recipe:threads-4-8": experiment(pair, digest)},
        now=1.0, native_artifact_sink_ref="native:capture",
        stage_handler=stage_handler, stop_requested=stop)


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_runtime_sweep_revalidates_canonical_recipe_skips_actors_and_dispatches_advice(backend, tmp_path):
    recorded = []
    result = run(tmp_path, backend=backend, stage_handler=recorded.append)
    assert len(result.proposals) == 1
    assert result.proposals[0].kind == "runtime_recipe"
    assert result.selection.status == "selected"
    assert recorded == [result.dispatch]
    assert result.dispatch.execution_authorized is False
    assert result.dispatch.proposal["experiment_plan_digest"]
    assert result.dispatch.proposal["native_artifact_sink_ref"] == "native:capture"
    assert result.dispatch.experiment_intent["proposal_digest"] == result.proposals[0].digest
    assert result.dispatch.experiment_intent["experiment_plan_digest"] == \
        result.dispatch.proposal["experiment_plan_digest"]
    assert result.dispatch.experiment_intent["arm_scalars_are_gain_evidence"] is False


def test_legacy_digest_only_serving_plan_is_not_execution_ready(tmp_path):
    anchor = canonical_recipe()
    enrolled = campaign_for_recipe(anchor)
    target = enrolled.targets[0]
    target_digest = planner._target_digest(target)
    anchors = prepared(enrolled, {target_digest: runtime_anchor(target, anchor, tmp_path)})
    pair = planner.enumerate_runtime_dimensions(anchors.recipes[target_digest], [dimension()])[0]
    raw_plan = experiment(pair, target_digest)
    raw_plan["anchor_identity"] = {"execution_digest": pair.anchor.execution_digest}
    raw_plan["candidate_identity"] = {"execution_digest": pair.candidate.execution_digest}
    _, engine = scheduler()
    with pytest.raises(planner.PlanningRefused, match="arm identities"):
        planner.plan_iteration(
            resolved_campaign=enrolled,
            profiles={target_digest: profile(target, pair=pair)},
            evidence_index=evidence.EvidenceIndex((), current_epoch="epoch-1"),
            runtime_anchors=anchors, runtime_dimensions={target_digest: [dimension()]},
            source_actor=None, build_actor=None, scheduler_engine=engine,
            experiment_plans={"opp-runtime_recipe:threads-4-8": raw_plan}, now=1,
            native_artifact_sink_ref="native:capture")


def test_planner_arm_identity_is_exact_planned_serving_identity():
    recipe = canonical_recipe(backend="gpu")
    assert dict(planner.serving_arm_identity(recipe)) == planned_serving.arm_identity(
        recipe.template, recipe)


def test_threads_and_cpu_list_are_concrete_validated_dimensions_and_env_refuses_scoped():
    base = canonical_recipe()
    pairs = planner.enumerate_runtime_dimensions(base, [
        dimension(),
        dimension("cpu_list", "0-3", "4-7", "numa-placement"),
    ])
    assert [pair.dimension.dimension_id for pair in pairs] == [
        "numa-placement", "threads-4-8"]
    assert all(pair.anchor.executable == pair.candidate.executable for pair in pairs)
    env_base = canonical_recipe(policy_keys=("KNOB", "OMP_PROC_BIND"),
                                launch_extra={"OMP_PROC_BIND": "close"})
    env_pairs = planner.enumerate_runtime_dimensions(env_base, [
        dimension("env", {"key": "KNOB", "value": None},
                  {"key": "KNOB", "value": "1"}, "set-knob")])
    assert dict(env_pairs[0].candidate.launch_env)["KNOB"] == "1"
    assert dict(env_pairs[0].candidate.launch_env)["OMP_PROC_BIND"] == "close"
    unset = planner.enumerate_runtime_dimensions(env_pairs[0].candidate, [
        dimension("env", {"key": "KNOB", "value": "1"},
                  {"key": "KNOB", "value": None}, "unset-knob")])
    assert "KNOB" in unset[0].candidate.absent_environment
    with pytest.raises(planner.PlanningRefused, match="unsupported"):
        planner.enumerate_runtime_dimensions(base, [
            dimension("env", {"key": "UNKNOWN", "value": None},
                      {"key": "UNKNOWN", "value": "1"}, "unknown")])
    numa = canonical_recipe(numa_policy="--membind=0")
    numa_pairs = planner.enumerate_runtime_dimensions(numa, [
        dimension("numa_policy", "--membind=0", "--interleave=0", "numa-policy")])
    assert numa_pairs[0].candidate.topology_prefix[1] == "--interleave=0"
    without_tb = planner.enumerate_runtime_dimensions(
        canonical_recipe(background_threads=False), [dimension()])
    assert "-tb" not in without_tb[0].candidate.command_argv


def test_noop_multifactor_and_tampered_arm_are_refused():
    with pytest.raises(planner.PlanningRefused, match="no-op"):
        planner.RuntimeDimension.from_dict(dimension(candidate=4))
    raw = opportunity()
    raw["changed_factors"] = ["threads", "env:KNOB"]
    with pytest.raises(planner.PlanningRefused, match="one exact factor"):
        planner.Opportunity.from_dict(raw)
    pair = planner.enumerate_runtime_dimensions(canonical_recipe(), [dimension()])[0]
    bad = pair.to_dict()
    bad["candidate"]["execution_digest"] = "0" * 64
    with pytest.raises(planner.PlanningRefused, match="invalid"):
        planner.RuntimeArmPair.from_dict(bad)


def test_missing_optional_target_and_missing_profile_do_not_block_ready_peer(tmp_path):
    result = run(tmp_path, include_missing=True)
    assert result.selection.status == "selected"
    assert any(row["status"] == "prerequisite" for row in result.dispositions)


def test_quant_scope_is_exact_and_not_transferred():
    enrolled = resolved_campaign()
    target = enrolled.targets[0]
    bad_profile = profile(target, quant="Q4_K", opportunities=[opportunity(quant="Q8_0")])
    normalized = planner.TargetProfile.from_dict(bad_profile)
    digest = planner._target_digest(target)
    _, engine = scheduler()
    result = planner.plan_iteration(
        resolved_campaign=enrolled, profiles={digest: normalized},
        evidence_index=evidence.EvidenceIndex((), current_epoch="epoch-1"),
        runtime_anchors=prepared(enrolled),
        runtime_dimensions={digest: [dimension()]},
        source_actor=lambda *_: pytest.fail("must not author"),
        build_actor=lambda *_: pytest.fail("must not build"),
        scheduler_engine=engine, experiment_plans={}, now=1,
        native_artifact_sink_ref="native:capture")
    assert not result.proposals
    assert result.dispositions[0]["status"] == "claim_scope_mismatch"


def test_stop_before_next_target_or_stage_handler_preserves_no_execution(tmp_path):
    calls = 0
    def stop():
        nonlocal calls
        calls += 1
        return True
    result = run(tmp_path, stop=stop, stage_handler=lambda _: pytest.fail("must not dispatch"))
    assert not result.proposals
    assert result.selection is None
    assert result.scheduler_state is None
    assert result.dispatch is None


def test_direct_object_revalidation_rejects_nonfinite_duration():
    raw = opportunity()
    raw["estimated_duration_seconds"] = float("nan")
    with pytest.raises(planner.PlanningRefused, match="finite"):
        planner.Opportunity.from_dict(raw)


@pytest.mark.parametrize("kind", ["source", "build_recipe"])
def test_source_and_build_route_only_their_actor_as_pending_plan_prerequisite(kind):
    enrolled = resolved_campaign()
    target = enrolled.targets[0]
    digest = planner._target_digest(target)
    base_profile = profile(target)
    allocation = scheduling.ResourceVector.from_dict(base_profile["resource_cost"]).digest
    opp = planner.Opportunity.from_dict(opportunity(
        kind=kind, target=target, allocation=allocation))
    calls = []

    def actor(prompt, conflicts, snapshot):
        calls.append((kind, prompt, conflicts))
        return {
            "schema": planner.PROPOSAL_SCHEMA, "proposal_id": f"proposal-{kind}",
            "target_revision_digest": digest, "backend": "cpu",
            "parent_identity": {"target_ids": ["prod"], "target_revision": 1},
            "control_identity": dict(opp.claim_key.control_identity),
            "intervention_identity": dict(opp.claim_key.intervention_identity),
            "kind": kind, "mechanism_id": opp.mechanism_id,
            "estimand": opp.estimand, "metric": opp.metric,
            "metric_direction": opp.metric_direction,
            "effect_question": dict(opp.effect_question),
            "changed_factors": list(opp.changed_factors),
            "instrument": opp.instrument, "unit": opp.unit,
            "required_witnesses": list(opp.required_witnesses),
            "stage_class": opp.stage_class,
            "estimated_duration_seconds": opp.estimated_duration_seconds,
            "experiment_plan_digest": None, "native_artifact_sink_ref": "native:capture",
            "runtime_pair": None, "claim_key": opp.claim_key.to_dict(),
            "evidence_snapshot": snapshot.to_dict(),
        }

    _, engine = scheduler()
    result = planner.plan_iteration(
        resolved_campaign=enrolled,
        profiles={digest: profile(target, opportunities=[opp.to_dict()])},
        evidence_index=evidence.EvidenceIndex((), current_epoch="epoch-1"),
        runtime_anchors=prepared(enrolled), runtime_dimensions={},
        source_actor=actor if kind == "source" else lambda *_: pytest.fail("wrong actor"),
        build_actor=actor if kind == "build_recipe" else lambda *_: pytest.fail("wrong actor"),
        scheduler_engine=engine, experiment_plans={}, now=1,
        native_artifact_sink_ref="native:capture")
    assert len(calls) == 1
    assert result.stage_proposals[0].stage_class == "prerequisite"
    assert result.stage_proposals[0].frontier_id == digest
    assert result.dispatch.experiment_intent["experiment_plan_digest"] is None
    assert result.dispatch.execution_authorized is False
    if kind == "source":
        def forged_plan_actor(*args):
            payload = actor(*args)
            payload["experiment_plan_digest"] = "1" * 64
            return payload
        _, second_engine = scheduler()
        with pytest.raises(planner.PlanningRefused, match="cannot claim a final"):
            planner.plan_iteration(
                resolved_campaign=enrolled,
                profiles={digest: profile(target, opportunities=[opp.to_dict()])},
                evidence_index=evidence.EvidenceIndex((), current_epoch="epoch-1"),
                runtime_anchors=prepared(enrolled), runtime_dimensions={},
                source_actor=forged_plan_actor,
                build_actor=lambda *_: pytest.fail("wrong actor"),
                scheduler_engine=second_engine, experiment_plans={}, now=1,
                native_artifact_sink_ref="native:capture")


def test_missing_final_plan_is_retained_as_pending_and_never_dispatched(tmp_path):
    anchor = canonical_recipe()
    enrolled = campaign_for_recipe(anchor)
    target = enrolled.targets[0]
    digest = planner._target_digest(target)
    anchors = prepared(enrolled, {digest: runtime_anchor(target, anchor, tmp_path)})
    pair = planner.enumerate_runtime_dimensions(anchors.recipes[digest], [dimension()])[0]
    _, engine = scheduler()
    result = planner.plan_iteration(
        resolved_campaign=enrolled, profiles={digest: profile(target, pair=pair)},
        evidence_index=evidence.EvidenceIndex((), current_epoch="epoch-1"),
        runtime_anchors=anchors,
        runtime_dimensions={digest: [dimension()]},
        source_actor=lambda *_: pytest.fail("no source actor"),
        build_actor=lambda *_: pytest.fail("no build actor"), scheduler_engine=engine,
        experiment_plans={}, now=1, native_artifact_sink_ref="native:capture")
    assert not result.proposals and result.dispatch is None
    assert result.dispositions[0]["status"] == "pending_experiment_plan"


def test_projection_outage_blocks_reuse_support_not_fresh_runtime_hypothesis(tmp_path):
    anchor = canonical_recipe()
    enrolled = campaign_for_recipe(anchor)
    target = enrolled.targets[0]
    digest = planner._target_digest(target)
    anchors = prepared(enrolled, {digest: runtime_anchor(target, anchor, tmp_path)})
    pair = planner.enumerate_runtime_dimensions(anchors.recipes[digest], [dimension()])[0]
    _, engine = scheduler()
    result = planner.plan_iteration(
        resolved_campaign=enrolled, profiles={digest: profile(target, pair=pair)},
        evidence_index=evidence.EvidenceIndex(
            (), current_epoch="epoch-1", projection_available=False),
        runtime_anchors=anchors,
        runtime_dimensions={digest: [dimension()]},
        source_actor=lambda *_: pytest.fail("no source actor"),
        build_actor=lambda *_: pytest.fail("no build actor"), scheduler_engine=engine,
        experiment_plans={"opp-runtime_recipe:threads-4-8": experiment(pair, digest)},
        now=1, native_artifact_sink_ref="native:capture")
    assert result.selection.status == "selected"
    assert result.proposals[0].evidence_snapshot["retrieval_complete"] is False
    assert result.proposals[0].evidence_snapshot["supported_for_intended_use"] is False


def test_runtime_dimension_nested_values_are_immutable():
    source = dimension("env", {"key": "KNOB", "value": None},
                       {"key": "KNOB", "value": "1"}, "env")
    loaded = planner.RuntimeDimension.from_dict(source)
    source["candidate"]["value"] = "2"
    assert loaded.candidate["value"] == "1"
    with pytest.raises(TypeError):
        loaded.candidate["value"] = "3"


def test_validated_quarter_export_provenance_is_preserved_not_relabelled_full(tmp_path):
    recipe = canonical_recipe(instance_mode="quarter")
    enrolled = campaign_for_recipe(recipe)
    target = enrolled.targets[0]
    digest = planner._target_digest(target)
    rebound = prepared(enrolled, {digest: runtime_anchor(target, recipe, tmp_path)}).recipes[digest]
    assert dict(rebound.provenance)["instance_mode"] == "quarter"


@pytest.mark.parametrize(("campaign_kwargs", "wrong_recipe_pin"), [
    ({"model_digit": "2"}, False), ({"build_digit": "3"}, False),
    ({}, True), ({"context": 256}, False), ({"concurrency": 2}, False),
    ({"target_env": {"KNOB": "1"}}, False),
])
def test_runtime_anchor_must_match_every_enrolled_execution_binding(
        campaign_kwargs, wrong_recipe_pin, tmp_path):
    canonical = canonical_recipe()
    enrolled = campaign_for_recipe(canonical, **campaign_kwargs)
    target = enrolled.targets[0]
    digest = planner._target_digest(target)
    # The validated export still differs in one enrolled identity and must be refused.
    anchor_binding = runtime_anchor(target, canonical, tmp_path)
    if wrong_recipe_pin:
        anchor_binding["production_export"]["targets"][0]["artifacts"][-1]["sha256"] = "4" * 64
        anchor_binding["production_export"]["export_sha256"] = hashlib.sha256(json.dumps(
            {key: value for key, value in anchor_binding["production_export"].items()
             if key != "export_sha256"}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with pytest.raises(planner.PlanningRefused):
        prepared(enrolled, {digest: anchor_binding})


def test_prepared_anchors_cannot_be_reused_for_changed_campaign(tmp_path):
    canonical = canonical_recipe()
    first = campaign_for_recipe(canonical)
    target = first.targets[0]
    digest = planner._target_digest(target)
    cached = prepared(first, {digest: runtime_anchor(target, canonical, tmp_path)})
    changed = resolved_campaign(
        campaign_id="unified-test", request_id="request-2",
        recipe_sha=target.execution.recipe.sha256)
    _, engine = scheduler()
    with pytest.raises(planner.PlanningRefused, match="differ from resolved campaign"):
        planner.plan_iteration(
            resolved_campaign=changed, profiles={},
            evidence_index=evidence.EvidenceIndex((), current_epoch="epoch-1"),
            runtime_anchors=cached, runtime_dimensions={},
            source_actor=lambda *_: pytest.fail("must not author"),
            build_actor=lambda *_: pytest.fail("must not build"),
            scheduler_engine=engine, experiment_plans={}, now=1,
            native_artifact_sink_ref="native:capture")

    # A moved resolved artifact retains the same source manifest digest, but is
    # still a different frozen campaign and cannot reuse the prepared capability.
    moved = resolved_campaign(
        build_digit="3", recipe_sha=target.execution.recipe.sha256)
    assert moved.manifest_digest == first.manifest_digest
    _, moved_engine = scheduler()
    with pytest.raises(planner.PlanningRefused, match="differ from resolved campaign"):
        planner.plan_iteration(
            resolved_campaign=moved, profiles={},
            evidence_index=evidence.EvidenceIndex((), current_epoch="epoch-1"),
            runtime_anchors=cached, runtime_dimensions={},
            source_actor=lambda *_: pytest.fail("must not author"),
            build_actor=lambda *_: pytest.fail("must not build"),
            scheduler_engine=moved_engine, experiment_plans={}, now=1,
            native_artifact_sink_ref="native:capture")


def test_local_seed_sidecar_is_prepared_but_runtime_stays_prerequisite(tmp_path):
    canonical = canonical_recipe()
    sidecar = tmp_path / "local-recipe.json"
    raw = json.dumps(canonical.to_dict(), sort_keys=True, separators=(",", ":"))
    sidecar.write_text(raw)
    digest_value = hashlib.sha256(raw.encode()).hexdigest()
    enrolled = resolved_campaign(
        as_seed=True, recipe_sha=digest_value, recipe_path=sidecar,
        build_ref="local:future:executable", model_path="/models/model.gguf",
        build_path="/build/bin/llama-server")
    target = enrolled.targets[0]
    target_digest = planner._target_digest(target)
    prepared_local = prepared(enrolled, {target_digest: {
        "schema": planner.LOCAL_ANCHOR_SCHEMA,
        "target_revision_digest": target_digest,
        "recipe_sidecar_path": str(sidecar.resolve()),
        "recipe_sidecar_sha256": digest_value,
    }})
    assert prepared_local.recipes[target_digest].execution_digest == canonical.execution_digest
    assert prepared_local.runtime_prerequisites[target_digest] == (
        "local_artifact_byte_verification_required",
        "local_first_launch_correctness_required",
    )
    pair = planner.enumerate_runtime_dimensions(canonical, [dimension()])[0]
    _, engine = scheduler()
    result = planner.plan_iteration(
        resolved_campaign=enrolled,
        profiles={target_digest: profile(target, pair=pair)},
        evidence_index=evidence.EvidenceIndex((), current_epoch="epoch-1"),
        runtime_anchors=prepared_local, runtime_dimensions={target_digest: [dimension()]},
        source_actor=None, build_actor=None, scheduler_engine=engine,
        experiment_plans={"opp-runtime_recipe:threads-4-8": experiment(
            pair, target_digest)}, now=1, native_artifact_sink_ref="native:capture",
        defer_actor_preparation=True)
    assert result.selection.status == "complete"
    assert any(row["status"] == "runtime_prerequisite" for row in result.dispositions)


def test_local_recipe_sidecar_is_bounded_and_symlinks_refuse(tmp_path):
    enrolled = resolved_campaign(as_seed=True)
    target = enrolled.targets[0]
    digest_value = planner._target_digest(target)
    oversized = tmp_path / "oversized.json"
    oversized.write_bytes(b"x" * (planner._MAX_LOCAL_RECIPE_BYTES + 1))
    oversized_sha = hashlib.sha256(oversized.read_bytes()).hexdigest()
    with pytest.raises(planner.PlanningRefused, match="regular non-symlink"):
        prepared(enrolled, {digest_value: {
            "schema": planner.LOCAL_ANCHOR_SCHEMA,
            "target_revision_digest": digest_value,
            "recipe_sidecar_path": str(oversized),
            "recipe_sidecar_sha256": oversized_sha,
        }})
    target_file = tmp_path / "recipe.json"
    target_file.write_text("{}")
    link = tmp_path / "recipe-link.json"
    link.symlink_to(target_file)
    with pytest.raises(planner.PlanningRefused, match="cannot read"):
        prepared(enrolled, {digest_value: {
            "schema": planner.LOCAL_ANCHOR_SCHEMA,
            "target_revision_digest": digest_value,
            "recipe_sidecar_path": str(link),
            "recipe_sidecar_sha256": hashlib.sha256(b"{}").hexdigest(),
        }})


def test_deferred_actor_enumeration_calls_no_actor_before_scheduler_selection():
    enrolled = resolved_campaign()
    target = enrolled.targets[0]
    digest_value = planner._target_digest(target)
    raw_profile = profile(target)
    raw_profile["opportunities"] = [opportunity(
        kind="source", target=target,
        allocation=scheduling.ResourceVector.from_dict(
            raw_profile["resource_cost"]).digest)]
    _, engine = scheduler()
    before = engine.export_state()
    enumerated = planner.plan_iteration(
        resolved_campaign=enrolled, profiles={digest_value: raw_profile},
        evidence_index=evidence.EvidenceIndex((), current_epoch="epoch-1"),
        runtime_anchors=prepared(enrolled), runtime_dimensions={},
        source_actor=lambda *_: pytest.fail("actor must be worker-owned"),
        build_actor=lambda *_: pytest.fail("actor must be worker-owned"),
        scheduler_engine=engine, experiment_plans={}, now=1,
        native_artifact_sink_ref="native:capture",
        defer_actor_preparation=True, issue_selection=False,
        actor_identities={"source": {"build": "1" * 64}})
    assert engine.export_state() == before
    assert len(enumerated.actor_preparations) == 1
    request = enumerated.actor_preparations[0]
    assert request.actor_kind == "source"
    selected = engine.select_stage(enumerated.stage_proposals, now=1)
    dispatch = planner.materialize_selection(enumerated, selected)
    assert dispatch.proposal["proposal_id"] == request.proposal.proposal_id
    assert dispatch.experiment_intent["status"] == "pending_plan_preparation"


@pytest.mark.parametrize("field", ["target", "model", "workload", "mechanism"])
def test_unrelated_claim_scope_or_mechanism_never_reaches_runtime_adapter(field, tmp_path):
    canonical = canonical_recipe()
    enrolled = campaign_for_recipe(canonical)
    target = enrolled.targets[0]
    digest = planner._target_digest(target)
    pair = planner.enumerate_runtime_dimensions(canonical, [dimension()])[0]
    raw = opportunity(
        target=target, pair=pair,
        allocation=scheduling.ResourceVector.from_dict(profile(target)["resource_cost"]).digest)
    if field == "mechanism":
        raw["claim_key"]["mechanism_identity"]["id"] = "unrelated"
    else:
        raw["claim_key"]["target_scope"][field] = "unrelated"
    prof = profile(target, opportunities=[raw])
    _, engine = scheduler()
    result = planner.plan_iteration(
        resolved_campaign=enrolled, profiles={digest: prof},
        evidence_index=evidence.EvidenceIndex((), current_epoch="epoch-1"),
        runtime_anchors=prepared(enrolled, {digest: runtime_anchor(target, canonical, tmp_path)}),
        runtime_dimensions={digest: [dimension()]},
        source_actor=lambda *_: pytest.fail("must not author"),
        build_actor=lambda *_: pytest.fail("must not build"), scheduler_engine=engine,
        experiment_plans={}, now=1, native_artifact_sink_ref="native:capture")
    assert not result.proposals
    assert result.dispositions[0]["status"] == "claim_scope_mismatch"


def test_one_sealed_production_export_plans_distinct_cpu_and_gpu_frontiers(
        tmp_path, monkeypatch):
    from .production_enrollment import (manifest_from_export,
                                        registry_snapshot_from_export,
                                        resolve_exported_recipes)
    from ..loop_test_support.production_enrollment_fixtures import (
        _campaign_config,
        _export,
        _policy,
        _seal_recipe_artifacts,
    )

    cpu = _export(tmp_path / "cpu", compatible=True, backend="cpu")
    gpu = _export(tmp_path / "gpu", compatible=True, backend="gpu")
    gpu_target = gpu["targets"][0]
    gpu_target.update(target_id="gpu@8070", primary_role="gpu",
                      aliases=[], obligations=["gpu"])
    cpu["targets"].append(gpu_target)
    cpu["disposition"]["ready"] = 2
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    _seal_recipe_artifacts(cpu, bundle)
    config = _campaign_config()
    config["resources"]["gpu_ids"] = ["ROCm0"]
    manifest = manifest_from_export(cpu, campaign_config=config)
    enrolled = campaign.resolve_manifest(
        manifest, registry_snapshot=registry_snapshot_from_export(cpu))
    resolved_rows = resolve_exported_recipes(cpu, environment_policy=_policy())
    recipes = {row["target_id"]: CanonicalResolvedRecipe.from_dict(row["resolved_recipe"])
               for row in resolved_rows["targets"]}
    profiles = {}
    anchors = {}
    dimensions = {}
    plans = {}
    for target in enrolled.targets:
        target_id = target.target_ids[0]
        recipe = recipes[target_id]
        digest = planner._target_digest(target)
        dim_id = f"threads-{target_id}"
        dim = dimension("threads", recipe.template.threads,
                        recipe.template.threads + 1, dim_id)
        pair = planner.enumerate_runtime_dimensions(recipe, [dim])[0]
        resource = scheduling.ResourceVector(
            1.0, ("ROCm0",) if target.execution.backend == "gpu" else (), 0)
        opp = opportunity(
            backend=target.execution.backend, pair=pair, target=target,
            allocation=resource.digest)
        opp["opportunity_id"] = f"opp-{target_id}"
        opp["runtime_dimension_ids"] = [dim_id]
        profiles[digest] = profile(
            target, backend=target.execution.backend, pair=pair, opportunities=[opp])
        anchors[digest] = {
            "schema": planner.ANCHOR_SCHEMA, "target_revision_digest": digest,
            "target_id": target_id, "production_export": cpu,
            "environment_policy": _policy(),
        }
        dimensions[digest] = [dim]
        plans[f"opp-{target_id}:{dim_id}"] = experiment(
            pair, digest, campaign_id=enrolled.campaign_id)
    vector = scheduling.ResourceVector(1.0, ("ROCm0",), 0)
    scheduler_config = scheduling.SchedulerConfig(
        config_id="both", max_stage_seconds=60, noncoverage_slots=0,
        reservation_slots={}, reservation_shares={}, campaign_attempt_cap=10,
        campaign_charged_seconds_cap=600, seed_attempt_cap=3,
        seed_charged_seconds_cap=180, capacity=vector, weights_source="fixed",
        apportionment_rule="coverage-first", adaptive_rule_id=None)
    engine = scheduling.SchedulerEngine(
        scheduler_config, scheduling.initial_state(scheduler_config, "both"))
    from . import production_enrollment as enrollment_module
    actual_resolver = enrollment_module.resolve_exported_recipes
    preparation_calls = 0

    def counted_resolver(*args, **kwargs):
        nonlocal preparation_calls
        preparation_calls += 1
        return actual_resolver(*args, **kwargs)

    monkeypatch.setattr(enrollment_module, "resolve_exported_recipes", counted_resolver)
    prepared_anchors = prepared(enrolled, anchors)
    assert preparation_calls == 1
    monkeypatch.setattr(enrollment_module, "load_export",
                        lambda *_args, **_kwargs: pytest.fail("hot path rescanned export"))
    monkeypatch.setattr(enrollment_module, "resolve_exported_recipes",
                        lambda *_args, **_kwargs: pytest.fail("hot path rederived recipes"))
    result = planner.plan_iteration(
        resolved_campaign=enrolled, profiles=profiles,
        evidence_index=evidence.EvidenceIndex((), current_epoch="epoch-1"),
        runtime_anchors=prepared_anchors, runtime_dimensions=dimensions,
        source_actor=lambda *_: pytest.fail("no source actor"),
        build_actor=lambda *_: pytest.fail("no build actor"), scheduler_engine=engine,
        experiment_plans=plans, now=1, native_artifact_sink_ref="native:capture")
    assert {row.backend for row in result.proposals} == {"cpu", "gpu"}, result.dispositions
    assert len({row.target_revision_digest for row in result.proposals}) == 2
    assert len({row.proposal_id for row in result.proposals}) == 2
    assert {row.frontier_id for row in result.stage_proposals} == {
        row.target_revision_digest for row in result.proposals}
    again = planner.plan_iteration(
        resolved_campaign=enrolled, profiles=profiles,
        evidence_index=evidence.EvidenceIndex((), current_epoch="epoch-1"),
        runtime_anchors=prepared_anchors, runtime_dimensions=dimensions,
        source_actor=lambda *_: pytest.fail("no source actor"),
        build_actor=lambda *_: pytest.fail("no build actor"), scheduler_engine=engine,
        experiment_plans=plans, now=2, native_artifact_sink_ref="native:capture")
    assert len(again.proposals) == 2
