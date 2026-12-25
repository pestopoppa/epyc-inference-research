"""Shared fixtures for native parent evidence tests."""

from __future__ import annotations

import time

from ..loop import experiment_plan as ep
from ..loop import lifecycle_observation as lo
from ..loop import measurement_capture as mc
from ..loop import native_parent_evidence as npe
from ..loop import observation_binding as ob
from ..loop import planned_serving as ps
from ..loop import serving
from ..loop import worker_lifecycle as wl
from . import experiment_plan_fixtures as _experiment_plan
from . import lifecycle_observation_fixtures as _lifecycle_observation
from . import planned_serving_fixtures as _planned_serving
from . import resolved_recipe_fixtures as _resolved_recipe


def _case(tmp_path, *, capture=True, thp="0", required=(), status_field="THP_enabled",
          capture_label="health"):
    probe, proc, _pressure, _vram, _kfd, container = _lifecycle_observation._fixture(tmp_path)
    _lifecycle_observation._write_process(proc, 101, start=100, ticks=1)
    status_path = proc / "101" / "status"
    if thp is not None:
        status_path.write_text(status_path.read_text() + f"{status_field}:\t{thp}\n")
    store = mc.ArtifactStore(tmp_path / "artifacts")
    instrument = ob.seal_loaded_instrument(store=store, measurement_callable=serving._measure_once,
                                          fence_clock=time.monotonic, serving_timer=time.time)
    template = serving.Recipe(name="fixture-cpu", model="/fixture-model", np=2,
        device="none", ngl=0, cpu_list="0", env={"THP_CONTROL": "off"},
        env_readback=({"env": "THP_CONTROL", "field": status_field, "expect": "0"},), temperature=0.6)
    recipe = _resolved_recipe._resolve(template, backend="cpu", policy=_resolved_recipe._policy("THP_CONTROL", witness="recipe_readback"))
    prompts = _planned_serving._prompts(template)
    plan_body = _experiment_plan.plan_dict(n=1, instrument="serving", unit="process")
    identity = ps.arm_identity(template, recipe, loaded_instrument=instrument.to_dict())
    plan_body.update(schema=ep.PLAN_SCHEMA_V2, loaded_instrument=instrument.to_dict(),
        metric="aggregate_tok_s", anchor_identity=identity, candidate_identity=identity,
        required_witnesses=["identity", "placement", "runtime_readback", *required])
    plan = ep.ExperimentPlan.from_dict(plan_body)
    unit = plan.expected_units[0]
    binding = ob.ObservationUnitBinding.from_dict(ob.ObservationUnitBinding(
        "fixture-obs", unit.unit_id, unit.process_id, "fence-1", "fixture-monotonic", "boot-fixture",
        {"worker_id": "worker-1", "worker_incarnation": 2, "grant_id": "grant-1",
         "grant_generation": 3, "container_identity": container}, "container-1", "fixture-claim",
        {"logical_cpus": [0], "gpu_devices": []},
        {"logical_cpus": [0], "numa_nodes": [0], "thp_mode": "madvise"},
        (status_field,), (), 10.0, 11.0, _lifecycle_observation._budgets(), instrument).to_dict())
    fence = ps.StageFence("fence-1", unit.unit_id, unit.process_id, "lineage-1", "grant-1",
        "container-1", binding.clock_domain, time.monotonic() + 60,
        "supervisor-1", 1, 1, "worker-1", 2)
    event = {"schema": wl.EVENT_SCHEMA, "event": "OWNED_DESCENDANT_CAPTURED",
        "campaign_id": plan.campaign_id, "config_digest": "a" * 64, "config_generation": 1,
        "supervisor_id": "supervisor-1", "supervisor_incarnation": 1,
        "worker_id": "worker-1", "worker_generation": 2, "request_id": "request-1",
        "plan_digest": plan.digest, "lineage_id": "lineage-1", "stage_id": "stage-1",
        "grant_id": "grant-1", "grant_generation": 3, "container_id": "container-1",
        "control_revision": 1, "occurred_at": ps._utc_now(), "data": {
            "role": "planned-serving-server", "unit_id": unit.unit_id,
            "process_generation_id": unit.process_id, "fence_id": "fence-1",
            "process": {"pid": 101, "start_ticks": 100, "boot_id": "boot-fixture"},
            "container_identity": container, "binding_digest": binding.to_dict()["binding_digest"]}}
    claim = {"schema": wl.ACTIVE_OBSERVATION_CLAIM_SCHEMA, "grant_id": "grant-1",
        "grant_generation": 3, "container_id": "container-1",
        "held_claim": ob._plain(binding.held_claim), "active_claim_ref": binding.active_claim_ref}
    claim["claim_digest"] = wl._digest(claim)
    session_context = {"schema": lo.CONTEXT_SCHEMA, "observation_id": binding.observation_id,
        "backend": "cpu", "instrument_identity_digest": instrument.identity_sha256,
        "recipe_identity_digest": recipe.execution_digest, "clock_domain": binding.clock_domain,
        "cadence_s": binding.cadence_s, "gap_limit_s": binding.gap_limit_s,
        "boot_id": binding.boot_id, "worker_binding": ob._plain(binding.worker_binding),
        "requested_effective_state": ob._plain(binding.requested_effective_state),
        "held_claim": ob._plain(binding.held_claim), "runtime_witness_keys": [status_field],
        "required_gpu_dsos": [], "budgets": ob._plain(binding.budgets)}

    def resolver(pid):
        assert pid == 101
        event["occurred_at"] = ps._utc_now()
        return {**event["data"]["process"], "worker_binding": ob._plain(binding.worker_binding),
                "binding_ref": wl._digest(event)}

    session = lo.ObservationSession(session_context, probe=probe, owned_identity_resolver=resolver)
    session.start()
    try:
        session.phase("load")
        session.attach_target(101)
        context = npe.ParentUnitContext(plan, unit.unit_id, recipe, prompts, fence, binding,
                                        event, claim, "parent-nonce", template=template)
        producer = npe.NativeUnitEvidenceProducer(store=store, context=context, runtime_probe=probe)
        for phase in ("placement", "health", "warmup", "measurement"):
            session.phase(phase)
            if phase == "health" and capture:
                producer.capture_runtime_readback(phase=capture_label)
        session.checkpoint("measurement_end")
        session.phase("teardown")
    finally:
        record = session.finish()
    reference = ob.seal_observation(store=store, binding=binding, record=record)
    requests = [{"phase": "measurement", "slot_index": index,
                 "prompt_id": item.prompt_id, "request_sha256": item.request_digest,
                 "predicted_n": template.n_predict, "predicted_per_second": 10.0,
                 "terminal": True, "error": None} for index, item in enumerate(prompts.prompts)]
    selected = {"schema": "epyc.autokernel.serving_observation.v1", "process_pid": 101,
        "requests": requests, "residency": {"status": "not_applicable"},
        "teardown": "terminated", "failure": None}
    native = {"schema": ps.ARTIFACT_SCHEMA_V2, "kind": "native_observation",
        "plan_digest": plan.digest, "unit_id": unit.unit_id, "arm": unit.arm,
        "process_generation_id": unit.process_id, "lineage_id": fence.lineage_id,
        "fence_id": fence.fence_id, "grant_id": fence.grant_id, "container_id": fence.container_id,
        "worker_identity": {key: getattr(fence, key) for key in ("supervisor_id",
            "supervisor_incarnation", "config_generation", "worker_id", "worker_incarnation")},
        "observed_started_at": record["started_at"], "observed_ended_at": record["ended_at"],
        "prompt_manifest_digest": prompts.digest,
        "comparison_identities": {"anchor": identity, "candidate": identity},
        "observations": [selected], "selected_observation": selected, "value": 20.0,
        "error": None, "lifecycle_observation": reference.to_dict()}
    case = {"store": store, "context": context, "producer": producer, "observation": record,
            "native": native, "proc": proc, "event": event, "claim": claim}
    _seal(case)
    return case


def _seal(case, *, reseal_observation=False):
    if reseal_observation:
        record = case["observation"]
        record["intervals"], _ = lo._intervals(record["samples"],
            set(record["held_claim"]["physical_cpus"]), record["gap_limit_s"])
        record["content_sha256"] = wl._digest({key: value for key, value in record.items()
                                              if key != "content_sha256"})
        reference = ob.seal_observation(store=case["store"], binding=case["context"].binding, record=record)
        case["native"]["lifecycle_observation"] = reference.to_dict()
    native = case["native"]
    native["artifact_digest"] = wl._digest({key: value for key, value in native.items()
                                           if key != "artifact_digest"})
    ref = case["store"].write(f"raw:{native['artifact_digest']}", native)
    case["request"] = npe.completion_request(case["context"], ref)


def _result(case):
    result = case["producer"].evaluate(case["request"])
    receipt = ob._plain(case["store"].read(result.receipt.locator, result.receipt.sha256))
    return result, receipt
