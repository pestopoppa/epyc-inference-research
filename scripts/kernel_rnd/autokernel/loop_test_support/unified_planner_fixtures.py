from __future__ import annotations

from pathlib import Path
import hashlib
import json
from ..loop import campaign, scheduling, scoped_evidence as evidence, serving
from ..loop import unified_planner as planner
from ..loop.resolved_recipe import (
    ARTIFACT_SCHEMA,
    ENVIRONMENT_POLICY_SCHEMA,
    CanonicalResolvedRecipe,
    resolve_canonical_launch,
)
from . import experiment_plan_fixtures as _experiment_plan_fixtures


def artifact(kind: str, ref: str, digit: str) -> dict:
    return {"schema": campaign.ARTIFACT_SCHEMA, "kind": kind, "ref": ref,
            "path": f"/artifact/{kind}/{ref}", "sha256": digit * 64}


def resolved_campaign(*, backend="cpu", include_missing=False, model_digit="a",
                      build_digit="b", recipe_digit="d", context=128,
                      concurrency=1, target_env=None, recipe_sha=None,
                      campaign_id="unified-test", request_id="request-1",
                      as_seed=False, recipe_path=None, build_ref="production:test:executable",
                      model_path=None, build_path=None, model_sha=None):
    def target(target_id, model="model"):
        return {"schema": campaign.TARGET_SCHEMA, "request_id": request_id,
                "target_id": target_id, "backend": backend, "model_ref": model,
                "build_ref": build_ref,
                "recipe_ref": "production:test:recipe", "baseline_ref": "base",
                "context": context, "concurrency": concurrency,
                "speculation": "none", "env": target_env or {},
                "metric": "aggregate_tok_s", "metric_direction": "higher",
                "roles": [target_id], "required_obligations": [target_id]}
    targets = [target("prod")]
    if include_missing:
        targets.append(target("future", "missing-model"))
    raw = {"schema": campaign.MANIFEST_SCHEMA, "campaign_id": campaign_id,
           "request_id": request_id, "source_snapshot": {"kernel": "source"},
           "resources": {"schema": campaign.RESOURCE_SCHEMA, "cpu_logical": [0, 1],
                         "gpu_ids": ["ROCm0"] if backend == "gpu" else [],
                         "stage_timeout_s": 60, "build_timeout_s": 60,
                         "build_jobs": 1, "max_builds": 1},
           "objective_ref": "objective", "actors": {"planner": "offline"},
           "fallbacks": {"planner": []},
           "production": [] if as_seed else targets,
           "seeds": targets if as_seed else []}
    registry = {"source": {"source": artifact("source", "source", "1")},
                "model": {"model": artifact("model", "model", model_digit)},
                "build": {build_ref: artifact("build", build_ref, build_digit),
                          "base": artifact("build", "base", "4")},
                "recipe": {"production:test:recipe": artifact(
                    "recipe", "production:test:recipe", recipe_digit)}}
    if recipe_sha is not None:
        registry["recipe"]["production:test:recipe"]["sha256"] = recipe_sha
    if recipe_path is not None:
        registry["recipe"]["production:test:recipe"]["path"] = str(recipe_path)
    if model_path is not None:
        registry["model"]["model"]["path"] = str(model_path)
    if model_sha is not None:
        registry["model"]["model"]["sha256"] = model_sha
    if build_path is not None:
        registry["build"][build_ref]["path"] = str(build_path)
    return campaign.resolve_manifest(campaign.CampaignManifest.from_dict(raw),
                                     registry_snapshot=registry)


def canonical_recipe(*, backend="cpu", threads=4, policy_keys=(), launch_extra=None,
                     numa_policy=None, background_threads=True,
                     instance_mode="full", model_path="/models/model.gguf",
                     model_sha256="a" * 64) -> CanonicalResolvedRecipe:
    root = Path("/build")
    template = serving.Recipe(temperature=0.6,
        name=f"{backend}-recipe", model=model_path,
        device="none" if backend == "cpu" else "ROCm0",
        ngl=0 if backend == "cpu" else 99, cpu_list="0-3", threads=threads,
        np=1, ctx=128)
    full = template.server_argv(root, 8000)
    if not background_threads:
        offset = full.index("-tb")
        del full[offset:offset + 2]
    policy = {"schema": ENVIRONMENT_POLICY_SCHEMA, "version": "test-policy-v1",
              "measurement_keys": list(policy_keys),
              "allowed_inherit_keys": [],
              "witnesses": {key: "runtime_set" for key in policy_keys}}
    launch = template.server_env(root, base={})
    launch.update(launch_extra or {})
    artifacts = {
        "model": {"schema": ARTIFACT_SCHEMA, "role": "model",
                  "path": template.model, "sha256": model_sha256},
        "drafter": None,
        "executable": {"schema": ARTIFACT_SCHEMA, "role": "executable",
                       "path": "/build/bin/llama-server", "sha256": "b" * 64},
        "dsos": [{"schema": ARTIFACT_SCHEMA, "role": "dso",
                  "path": "/build/bin/libggml.so", "sha256": "c" * 64}],
    }
    prefix = full[:3]
    if numa_policy is not None:
        prefix = ["numactl", numa_policy, "--", *prefix]
    return resolve_canonical_launch(
        template, build_dir=root, topology_prefix=prefix, command_argv=full[3:],
        launch_environment=launch,
        artifact_identities=artifacts, backend=backend, environment_policy=policy,
        port=8000, runtime_binary_dir="/build/bin", runtime_ld_paths=["/build/bin"],
        provenance={"export_sha256": "d" * 64, "instance_mode": instance_mode,
                    "source:launcher": "e" * 64})


def dimension(kind="threads", anchor=4, candidate=8, ident="threads-4-8"):
    return {"schema": planner.DIMENSION_SCHEMA, "dimension_id": ident, "kind": kind,
            "anchor": anchor, "candidate": candidate,
            "authority_ref": "runtime-registry:v1"}


def claim(backend="cpu", quant="Q8_0", pair=None, target=None, allocation=None):
    target_id = target.target_ids[0] if target else "prod"
    model = target.execution.model.sha256 if target else "a" * 64
    workload = target.workload_signature if target else "0" * 64
    return evidence.ClaimKey.from_dict({
        "schema": evidence.CLAIM_KEY_SCHEMA,
        "target_scope": {"target": target_id, "backend": backend, "model": model,
                         "quant": quant, "workload": workload,
                         "allocation": allocation or "0" * 64},
        "control_identity": (dict(planner.serving_arm_identity(pair.anchor))
                             if pair else {"recipe": "anchor"}),
        "intervention_identity": (dict(planner.serving_arm_identity(pair.candidate))
                                  if pair else {"recipe": "candidate"}),
        "mechanism_identity": {"id": "threads"}, "estimand": "level",
        "metric": "aggregate_tok_s", "metric_direction": "higher",
        "effect_question": {"kind": "absolute_effect_bound", "bound": 1.0,
                            "unit": "percent"},
        "dependency_identities": {"recipe": "f" * 64}})


def opportunity(*, backend="cpu", kind="runtime_recipe", quant="Q8_0", pair=None,
                target=None, allocation=None):
    return {"schema": planner.OPPORTUNITY_SCHEMA, "opportunity_id": f"opp-{kind}",
            "kind": kind, "mechanism_id": "threads", "estimand": "level",
            "metric": "aggregate_tok_s", "metric_direction": "higher",
            "effect_question": {"kind": "absolute_effect_bound", "bound": 1.0,
                                "unit": "percent"},
            "changed_factors": ["threads"], "instrument": "serving",
            "unit": "process", "required_witnesses": ["native-capture-v1"],
            "stage_class": "search", "estimated_duration_seconds": 10,
            "runtime_dimension_ids": (["threads-4-8"] if kind == "runtime_recipe" else []),
            "claim_key": claim(backend, quant, pair, target, allocation).to_dict()}


def profile(target, *, backend="cpu", opportunities=None, quant="Q8_0", pair=None):
    resource = {"schema": scheduling.VECTOR_SCHEMA,
                "physical_region_fraction": 1.0,
                "gpu_devices": ["ROCm0"] if backend == "gpu" else [],
                "memory_reservation_bytes": 0}
    allocation = scheduling.ResourceVector.from_dict(resource).digest
    return {"schema": planner.PROFILE_SCHEMA,
            "target_revision_digest": planner._target_digest(target), "freshness": "fresh",
            "quant": quant, "hotspots": ["small-op-overhead"],
            "observation_states": ["unknown"], "kept_scope": [],
            "resource_cost": resource,
            "opportunities": opportunities or [opportunity(backend=backend, quant=quant,
                                                             pair=pair, target=target,
                                                             allocation=allocation)]}


def recipe_artifact_json(recipe):
    artifacts = []
    for use, item in (("model", recipe.model), ("drafter", recipe.drafter),
                      ("executable", recipe.executable)):
        if item is not None:
            artifacts.append({"use": use, "path": item.path, "sha256": item.sha256})
    artifacts.extend({"use": "dso", "path": item.path, "sha256": item.sha256}
                     for item in recipe.dsos)
    launch = {
        "backend": recipe.backend, "port": recipe.port,
        "numa_instance": "test", "command_argv": list(recipe.command_argv),
        "environment": dict(recipe.launch_env),
        "environment_unsets": list(recipe.absent_environment),
        "workload": {"context": str(recipe.template.ctx),
                     "np": str(recipe.template.np),
                     "threads": str(recipe.template.threads)},
        "topology": {"argv_prefix": list(recipe.topology_prefix)},
        "runtime_requirements": {"binary_dir": recipe.runtime_binary_dir,
                                 "ld_library_path": list(recipe.runtime_ld_paths)},
        "source_revisions": {}, "source_revision_kinds": {},
        "speculation": recipe.capability.speculation,
    }
    return json.dumps({"schema": "autokernel-production-launch-recipe/v1",
                       "launch": launch,
                       "artifacts": sorted(artifacts,
                                           key=lambda row: (row["use"], row["path"]))},
                      sort_keys=True, separators=(",", ":"))


def campaign_for_recipe(recipe, **kwargs):
    raw = recipe_artifact_json(recipe)
    return resolved_campaign(backend=recipe.backend,
                             recipe_sha=hashlib.sha256(raw.encode()).hexdigest(), **kwargs)


def runtime_anchor(target, recipe, tmp_path):
    raw = recipe_artifact_json(recipe)
    root = tmp_path / f"anchor-{target.target_ids[0]}"
    root.mkdir(parents=True, exist_ok=True)
    sidecar = root / "recipe.json"
    sidecar.write_text(raw)
    artifact = json.loads(raw)
    launch = artifact["launch"]
    export_target = {
        "target_id": target.target_ids[0], "status": "ready", "reasons": [],
        "argv": list(recipe.argv), "aliases": [],
        "obligations": list(target.required_obligations),
        "primary_role": target.target_ids[0], "optional_seed": False,
        **launch,
        "artifacts": artifact["artifacts"] + [{"use": "recipe", "path": str(sidecar),
                                                "sha256": hashlib.sha256(raw.encode()).hexdigest()}],
    }
    export = {"schema": "autokernel-production-enrollment/v1",
              "context": {"sources": [{"name": "test", "path": "/source/test.py",
                                          "sha256": "e" * 64, "revision": "rev"}],
                          "instance_mode": dict(recipe.provenance)["instance_mode"]},
              "targets": [export_target],
              "disposition": {"ready": 1, "waiting_artifact": 0, "unsupported": 0}}
    export["export_sha256"] = hashlib.sha256(json.dumps(
        export, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"schema": planner.ANCHOR_SCHEMA,
            "target_revision_digest": planner._target_digest(target),
            "target_id": target.target_ids[0], "production_export": export,
            "environment_policy": recipe.environment_policy.to_dict()}


def prepared(enrolled, anchors=None):
    return planner.prepare_runtime_anchors(enrolled, anchors or {})


def scheduler(backend="cpu"):
    vector = scheduling.ResourceVector(1.0, ("ROCm0",) if backend == "gpu" else (), 0)
    config = scheduling.SchedulerConfig(
        config_id="test", max_stage_seconds=60, noncoverage_slots=0,
        reservation_slots={}, reservation_shares={}, campaign_attempt_cap=10,
        campaign_charged_seconds_cap=600, seed_attempt_cap=3,
        seed_charged_seconds_cap=180, capacity=vector,
        weights_source="fixed", apportionment_rule="coverage-first",
        adaptive_rule_id=None)
    state = scheduling.initial_state(config, "test-scheduler")
    return config, scheduling.SchedulerEngine(config, state)


def experiment(pair, target_digest, campaign_id="unified-test"):
    raw = _experiment_plan_fixtures.plan_dict(instrument="serving", unit="process")
    raw.update(campaign_id=campaign_id, target_revision=target_digest,
               metric="aggregate_tok_s", changed_factors=["threads"],
               required_witnesses=["native-capture-v1"],
               anchor_identity=dict(planner.serving_arm_identity(pair.anchor)),
               candidate_identity=dict(planner.serving_arm_identity(pair.candidate)))
    return raw
