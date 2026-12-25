"""Shared fixtures for validation consumer tests."""

from __future__ import annotations

from dataclasses import replace

from .. import schemas
from ..loop import campaign_control as control
from ..loop import candidate_manifest as cm
from ..loop import candidate_transactions as ct
from ..loop import experiment_plan as ep
from ..loop import measurement_capture as mc
from ..loop import native_capture_control as nc
from ..loop import planned_serving as ps
from ..loop import validation_consumer as vc
from . import campaign_control_fixtures as _campaign_control
from . import candidate_manifest_fixtures as _candidate_manifest
from . import candidate_transactions_fixtures as _candidate_transactions
from . import experiment_plan_fixtures as _experiment_plan
from . import measurement_capture_fixtures as _measurement_capture
from . import native_capture_control_fixtures as _native_capture_control
from . import planned_serving_fixtures as _planned_serving

from contextlib import contextmanager
import hashlib
from types import SimpleNamespace
import pytest
from ..loop import feed_runtime as feed
from ..loop import observation_binding as ob
from ..loop import validation_claim_receipt as cr
from ..loop import validation_projection_source as current
from ..loop import validation_semantic_adapter as sa
from . import evidence_feed_fixtures as _evidence_feed


def _calibration() -> ep.CalibrationReceipt:
    value = _experiment_plan.receipt_dict(unit="process")
    value["metric"] = "aggregate_tok_s"
    return ep.CalibrationReceipt.from_dict(value)


def _produce(controller, tmp_path, calibration, *, lineage="lineage-1",
             capture_store=None, partial=False, plan_updates=None):
    at, ct_recipe, anchor, candidate = _planned_serving._recipes()
    helper = replace(anchor.dsos[0], path="/build/bin/libhelper.so", sha256="e" * 64)
    def with_helper(recipe):
        provisional = replace(
            recipe, dsos=recipe.dsos + (helper,), snapshot_digest="0" * 64,
            execution_digest="0" * 64)
        return replace(
            provisional, snapshot_digest=schemas.content_hash(provisional._snapshot_dict()),
            execution_digest=schemas.content_hash(provisional._normalized_execution_dict()))

    anchor = with_helper(anchor)
    candidate = with_helper(candidate)
    plan_row = _planned_serving._plan(at, ct_recipe, anchor, candidate).to_dict()
    plan_row.update({
        "campaign_id": controller.resolved.campaign_id,
        "target_revision": "production-target-v1",
        "category": "OPTIMUM", "phase": "release",
        "record_class": "registered_claim", "intended_use": "validate_production",
        "calibration_ref": calibration.digest, "unit": "process",
    })
    plan_row.update(plan_updates or {})
    plan = ep.ExperimentPlan.from_dict(plan_row)
    context_row = _measurement_capture._context(at, ct_recipe, anchor, candidate).to_dict()
    context_row.update({
        "campaign_id": controller.resolved.campaign_id,
        "config_digest": controller.config_digest,
        "config_generation": controller.config_generation,
        "supervisor_incarnation": controller.supervisor_incarnation,
        "lineage_id": lineage,
    })
    context = mc.CaptureContext.from_dict(context_row)
    capture_store = capture_store or mc.ArtifactStore(tmp_path / "native")
    payloads = {}
    sink = mc.NativeMeasurementSink(
        context=context, store=capture_store,
        capture_transaction=lambda measurement_id, payload:
        payloads.setdefault(measurement_id, payload) or {"record_id": measurement_id})
    ticks = iter(("2026-09-09T00:00:00Z", "2026-09-09T00:00:01Z",
                  "2026-09-09T00:00:02Z", "2026-09-09T00:00:03Z"))
    ps.run_planned_comparison(
        plan, anchor_template=at, candidate_template=ct_recipe,
        anchor_recipe=anchor, candidate_recipe=candidate,
        prompts=_planned_serving._prompts(at), stage_provider=_native_capture_control._Provider(context), artifact_sink=sink,
        lineage_id=context.lineage_id, clock=lambda: 1.0,
        wall_clock=lambda: next(ticks), measure=_planned_serving._measure([], partial=partial))
    validator = nc.NativeCaptureValidator(
        binding=_native_capture_control._binding(context), store=capture_store,
        fence_provider=lambda _measurement_id, actual: _native_capture_control._fence(actual))
    by_arm = {payload["carrier"]["arm"]: (measurement_id, payload)
              for measurement_id, payload in payloads.items()}
    return plan, by_arm, validator, capture_store, {
        "anchor": anchor.dsos, "candidate": candidate.dsos}


def _matching_manifest(plan, *, candidate, keep_count=1, target_backend="cpu",
                       arm_dsos=None, dso_mutation=None):
    raw = _candidate_manifest._manifest(manifest_id="candidate" if candidate else "comparator")
    identity = dict(plan.candidate_identity if candidate else plan.anchor_identity)
    raw["builds"][0]["executable"]["sha256"] = identity["executable_digest"]
    raw["builds"][0]["dsos"] = [item.to_dict() for item in arm_dsos]
    if dso_mutation == "missing":
        raw["builds"][0]["dsos"] = raw["builds"][0]["dsos"][:-1]
    elif dso_mutation == "changed":
        raw["builds"][0]["dsos"][0]["sha256"] = "f" * 64
    elif dso_mutation == "extra":
        extra = dict(raw["builds"][0]["dsos"][0])
        extra.update(path="/fixture/libextra.so", sha256="e" * 64)
        raw["builds"][0]["dsos"].append(extra)
    build = cm.BuildIdentity.from_dict(raw["builds"][0])
    target = raw["targets"][0]
    target.update({
        "backend": target_backend, "build_execution_digest": build.execution_digest,
        "resolved_recipe_execution_digest": identity["resolved_execution_digest"],
        "resolved_recipe_snapshot_digest": identity["resolved_snapshot_digest"],
        "model_digest": identity["model_digest"], "drafter_digest": identity["drafter_digest"],
        "workload_digest": identity["workload_digest"],
    })
    raw["keeps"] = []
    if candidate:
        prior = "7" * 64
        for index in range(keep_count):
            current = (identity["resolved_execution_digest"] if index == keep_count - 1
                       else f"{index + 1:x}" * 64)
            raw["keeps"].append({
                "schema": cm.KEEP_SCHEMA, "request_id": f"keep-request-{index}",
                "keep_id": f"keep-{index}", "parent_manifest_digest": "0" * 64,
                "kind": "runtime", "changes": [{"schema": cm.CHANGE_SCHEMA,
                    "field_id": "runtime:recipe", "previous_digest": prior,
                    "current_digest": current}], "affected_scopes": [identity["backend"]],
                "dependencies": []})
            prior = current
    return cm.CandidateManifest.from_dict(raw)


def _candidate_chain(plan, count, *, target_backend="cpu", dsos, dso_mutation=None):
    base = _matching_manifest(
        plan, candidate=False, target_backend=target_backend,
        arm_dsos=dsos["anchor"], dso_mutation=dso_mutation)
    chain, previous = [], base
    final_recipe = dict(plan.candidate_identity)["resolved_execution_digest"]
    for index in range(count):
        current = final_recipe if index == count - 1 else f"{index + 1:x}" * 64
        current_snapshot = (dict(plan.candidate_identity)["resolved_snapshot_digest"]
                            if index == count - 1 else f"{index + 5:x}" * 64)
        raw = previous.to_dict()
        raw["manifest_id"] = f"candidate-{index}"
        raw["parent_manifest_digest"] = previous.manifest_digest
        raw["targets"][0]["resolved_recipe_execution_digest"] = current
        raw["targets"][0]["resolved_recipe_snapshot_digest"] = current_snapshot
        raw["keeps"].append({
            "schema": cm.KEEP_SCHEMA, "request_id": f"keep-request-{index}",
            "keep_id": f"keep-{index}", "parent_manifest_digest": previous.manifest_digest,
            "kind": "runtime", "changes": [
                {"schema": cm.CHANGE_SCHEMA, "field_id": "runtime:recipe",
                 "previous_digest": previous.targets[0].resolved_recipe_execution_digest,
                 "current_digest": current},
                {"schema": cm.CHANGE_SCHEMA, "field_id": "runtime:snapshot",
                 "previous_digest": previous.targets[0].resolved_recipe_snapshot_digest,
                 "current_digest": current_snapshot}], "affected_scopes": ["cpu"],
            "dependencies": []})
        previous = cm.CandidateManifest.from_dict(raw)
        chain.append(previous)
    return base, chain


def _row(plan, candidate, comparator, *, backend="cpu"):
    ca, an = candidate.targets[0], comparator.targets[0]
    row = cm.ValidationRow.from_dict({
        "schema": cm.ROW_SCHEMA, "row_id": f"production-{backend}",
        "row_kind": "production", "required": True,
        "target_revision_digest": ca.target_revision_digest,
        "control_target_revision_digest": an.target_revision_digest, "backend": backend,
        "candidate_build_digest": ca.build_execution_digest,
        "control_build_digest": an.build_execution_digest, "model_digest": ca.model_digest,
        "drafter_digest": ca.drafter_digest, "category": "OPTIMUM",
        "control_recipe_digest": an.resolved_recipe_execution_digest,
        "candidate_recipe_digest": ca.resolved_recipe_execution_digest,
        "instrument_digest": "c" * 64, "protocol_id": plan.protocol_ref,
        "objective_digest": "d" * 64, "workload_digest": ca.workload_digest,
        "exact_candidate_required": True})
    direct = cm.RequiredRowSet("production-v1", (row,))
    return row, cm.RequiredRowSet.from_dict(direct.to_dict())


def _consumer(tmp_path, *, authority=False, keep_count=1, cadence=0,
              target_backend="cpu", fixture_authority=True, dso_mutation=None):
    service = tmp_path / "service"
    controller = control.CampaignController(_campaign_control._resolved(), service)
    controller.__enter__()
    calibration = _calibration()
    plan, captures, validator, capture_store, dsos = _produce(
        controller, tmp_path, calibration)
    comparator, chain = _candidate_chain(
        plan, keep_count, target_backend=target_backend, dsos=dsos,
        dso_mutation=dso_mutation)
    candidate = chain[-1]
    row, row_set = _row(plan, candidate, comparator)
    verifier_id = "fixture-owner/v1"
    verifiers = {verifier_id: (lambda *_args: True, lambda *_args: True)} if authority else {}
    manager = ct.CandidateTransactions(controller, git_backend=_candidate_transactions.FakeGitBackend(),
                                       verifiers=verifiers)
    manager.initialize(request_id="init", state=_candidate_manifest._state(comparator), manifest=comparator)
    for index, item in enumerate(chain):
        manager.integrate(
            request_id=f"integrate-{index}", previous=comparator if index == 0 else chain[index - 1],
            candidate=item, threshold_signal=(cadence < 4 and index == len(chain) - 1))
    authorities = {}
    if authority:
        authorities["fixture"] = vc.RegisteredSemanticAuthority(
            "fixture-owner/v1", verifier_id,
            lambda _plan, _evidence: vc.SemanticDecision(
                "Witnessed", "Attested", "validate_production", True),
            fixture_only=fixture_authority)
    evidence_store = mc.ArtifactStore(tmp_path / "validation-evidence")
    consumer = vc.ValidationConsumer(
        transactions=manager, native_validator=validator, evidence_store=evidence_store,
        semantic_authorities=authorities,
        registered_estimators={"median.v1": lambda receipt: receipt.value},
        calibration_rule_id="fixture-calibration/v1",
        calibration_rule=lambda _receipt, _plan: True)
    return (controller, consumer, candidate, comparator, row, row_set, plan,
            captures, calibration, capture_store, evidence_store)


def _evidence(row, captures, calibration):
    anchor_id, anchor = captures["anchor"]
    candidate_id, candidate = captures["candidate"]
    return vc.NativeRowEvidence(row.row_id, anchor_id, anchor, candidate_id, candidate,
                                calibration)


@pytest.fixture(scope="module")
def real(actual_final, tmp_path_factory):
    controller, _, native = actual_final
    root = _evidence_feed._root_repo()
    source = mc.ArtifactStore(controller / "unified-native-artifacts")
    receipts = mc.ArtifactStore(tmp_path_factory.mktemp("current-semantic-receipts"))
    events = {event["payload"]["carrier"]["arm"]: event for event in native
              if event["payload"]["schema"] == current.CAPTURE_SCHEMA}
    assert set(events) == {"anchor", "candidate"}
    instrument = events["anchor"]["payload"]["carrier"]["loaded_instrument"]["artifact"]
    original = mc._plain(source.read(instrument["locator"], instrument["sha256"]))
    expected = original["used_constants"]["producer_source_closure"]
    # Final-receipt semantics own the seven-file v2 closure independently of
    # the feed's current v3 profile projection closure.
    pins = {path: hashlib.sha256((root / path).read_bytes()).hexdigest()
            for path in feed.ROOT_SOURCES_V2}
    closure = sa.ProjectionSourceClosure("80f4f60b5de46825b0e2488bced4a085bd8f58ad", pins, expected)
    projection = sa.PinnedRootProjection(root, source_closure=closure)
    refs, bodies = {}, {}
    for arm, event in events.items():
        artifact = source.write("original-semantic-source-event", event)
        refs[arm] = projection.produce_receipt(source_store=source, source_locator=artifact.locator,
            source_sha256=artifact.sha256, receipt_store=receipts)
        bodies[arm] = projection.reopen_receipt(reference=refs[arm], source_store=source,
                                              receipt_store=receipts)
    view = events["anchor"]["payload"]["carrier"]["admissible_view"]
    pair = cr.ClaimGradeReceiptPairReference(refs["anchor"], refs["candidate"],
        events["anchor"]["record_id"], events["candidate"]["record_id"], view["view_digest"])
    try:
        yield {"root": root, "source": source, "receipts": receipts, "closure": closure,
            "projection": projection, "pair": pair, "bodies": bodies, "events": events,
            "controller": controller}
    finally:
        source.close()
        receipts.close()


def _shaped(real, plan, view, warrant):
    def measured(body):
        return ob._freeze(ob._plain(body) | {"projection": {"status": "measurement",
            "source_grade": "Witnessed", "trace_grade": "Attested"}})
    return sa.ReopenedClaimReceiptPair(plan, view, measured(real["bodies"]["anchor"]),
        measured(real["bodies"]["candidate"]), {}, {}, warrant)


@contextmanager
def _qualified_service(real, tmp_path, monkeypatch, *, use="validate"):
    """Planned-serving plan/view/calibration (hermetic) + actual receipt pair relabelled onto it."""
    producer = control.CampaignController(_campaign_control._resolved(), tmp_path / "producer-service")
    producer.__enter__()
    calibration = _calibration()
    try:
        plan, captures, _validator, capture_store, dsos = _produce(
            producer, tmp_path, calibration, plan_updates={"intended_use": use})
        capture_store.close()
    finally:
        producer.close()
    value = vc.plan_view(captures["candidate"][1]["carrier"])
    view = ep.AdmissibleUnitView(**{k: v for k, v in value.items() if k != "selected_rows"},
        selected_rows=tuple(ep.RawUnit.from_dict(item) for item in value["selected_rows"]))
    shaped = _shaped(real, plan, view, current.ProducerProvenance(True, ()))
    monkeypatch.setattr(sa.RegisteredClaimGradeVerifier, "reopen_pair", lambda _self, _pair: shaped)
    comparator, chain = _candidate_chain(plan, 1, dsos=dsos)
    production, rows = _row(plan, chain[-1], comparator)
    yield SimpleNamespace(plan=plan, calibration=calibration, comparator=comparator,
                          candidate=chain[-1], production=production, rows=rows, git=_candidate_transactions.FakeGitBackend())
