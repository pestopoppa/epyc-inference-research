"""Hermetic integration tests for the candidate validation consumer."""
from __future__ import annotations

from dataclasses import replace
import json

import pytest

from . import candidate_manifest as cm
from . import experiment_plan as ep
from . import measurement_capture as mc
from . import validation_consumer as vc
from ..loop_test_support.validation_consumer_fixtures import _consumer, _evidence, _produce


def _reseal(store, receipt, bundle):
    stored = store.write("candidate-validation-row", bundle)
    return replace(
        receipt, native_evidence_ref=stored.locator,
        native_evidence_digest=stored.sha256)


def _native_closures(consumer, captures):
    result = {}
    for arm in ("anchor", "candidate"):
        measurement_id, payload = captures[arm]
        result[arm] = consumer._native_closure(
            consumer.native_validator.validate(measurement_id, payload), payload)
    return result


def _append_runtime(previous):
    raw = previous.to_dict()
    raw["manifest_id"] = "newer-tip"
    raw["parent_manifest_digest"] = previous.manifest_digest
    old_recipe = raw["targets"][0]["resolved_recipe_execution_digest"]
    old_snapshot = raw["targets"][0]["resolved_recipe_snapshot_digest"]
    raw["targets"][0]["resolved_recipe_execution_digest"] = "e" * 64
    raw["targets"][0]["resolved_recipe_snapshot_digest"] = "f" * 64
    raw["keeps"].append({
        "schema": cm.KEEP_SCHEMA, "request_id": "newer-request", "keep_id": "newer",
        "parent_manifest_digest": previous.manifest_digest, "kind": "runtime",
        "changes": [
            {"schema": cm.CHANGE_SCHEMA, "field_id": "runtime:recipe",
             "previous_digest": old_recipe, "current_digest": "e" * 64},
            {"schema": cm.CHANGE_SCHEMA, "field_id": "runtime:snapshot",
             "previous_digest": old_snapshot, "current_digest": "f" * 64}],
        "affected_scopes": ["cpu"], "dependencies": []})
    return cm.CandidateManifest.from_dict(raw)


def test_default_authority_unavailable_records_exact_debt_and_real_transaction(tmp_path):
    values = _consumer(tmp_path, authority=False, keep_count=4, cadence=4)
    controller, consumer, candidate, comparator, row, rows, _, captures, calibration, *stores = values
    try:
        assembly = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        retried = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        assert retried.batch == assembly.batch
        assert assembly.trigger == "cadence"
        assert any("identifiable_loo" in item for item in assembly.debt[0].prerequisites)
        state = consumer.record_native_row(
            request_id="row", assembly=assembly, candidate=candidate,
            comparator=comparator, evidence=_evidence(row, captures, calibration))
        assert state.status == "prerequisite_missing"
        assert "registered_semantic_authority" in state.reason
        consumer.complete(request_id="complete", assembly=assembly)
        snapshot = consumer.transactions.inspect()["state"]
        assert snapshot["keeps_since_gate"] == 4  # refused-before-start is not attempted
        assert assembly.batch.batch_id in snapshot["validation_debt"]
    finally:
        stores[0].close()
        stores[1].close()
        controller.close()


def test_fixture_owner_exercises_record_complete_and_advance_with_native_artifact(tmp_path):
    values = _consumer(tmp_path, authority=True)
    controller, consumer, candidate, comparator, row, rows, _, captures, calibration, *stores = values
    try:
        assembly = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        recorded = consumer.record_native_row(
            request_id="row", assembly=assembly, candidate=candidate,
            comparator=comparator, evidence=_evidence(row, captures, calibration),
            authority_id="fixture")
        assert recorded.status == "passed" and recorded.receipt is not None
        assert consumer.record_native_row(
            request_id="row", assembly=assembly, candidate=candidate,
            comparator=comparator, evidence=_evidence(row, captures, calibration),
            authority_id="fixture") == recorded
        captures.clear()  # the durable closure, not caller memory, must be sufficient
        reopened = consumer.reopen_row(recorded.receipt)
        assert reopened["native"]["anchor"]["measurement_id"]
        assert reopened["native"]["candidate"]["raw_artifacts"]
        assert reopened["calibration"]["plan_reference"] == calibration.digest
        consumer.complete(request_id="complete", assembly=assembly)
        plan = assembly.loo_plans["keep-0"]
        result = cm.LOOResult.from_dict({
            "schema": cm.LOO_RESULT_SCHEMA, "plan_digest": plan.plan_digest,
            "candidate_manifest_digest": candidate.manifest_digest, "keep_id": "keep-0",
            "derived_manifest_digest": plan.derived_manifest_digest,
            "row_set_digest": rows.row_set_digest,
            "receipt_digests": [recorded.receipt.native_evidence_digest],
            "disposition": "neutral", "evidence_digest": "2" * 64,
            "deletion_authorized": False})
        advanced = consumer.advance(
            request_id="advance", assembly=assembly, candidate=candidate,
            comparator=comparator, authority_id="fixture", loo_results={"keep-0": result})
        assert advanced["validated_candidate"] == candidate.manifest_digest
        assert advanced["validation_debt"] == []
    finally:
        stores[0].close()
        stores[1].close()
        controller.close()


@pytest.mark.parametrize("field,value", [
    ("batch_id", "different-batch"),
    ("row_id", "different-row"),
    ("candidate_manifest_digest", "9" * 64),
    ("comparator_manifest_digest", "8" * 64),
    ("row_set_digest", "7" * 64),
])
def test_reopen_binds_every_receipt_identity_field(tmp_path, field, value):
    values = _consumer(tmp_path, authority=True)
    controller, consumer, candidate, comparator, row, rows, _, captures, calibration, *stores = values
    try:
        assembly = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        recorded = consumer.record_native_row(
            request_id="row", assembly=assembly, candidate=candidate,
            comparator=comparator, evidence=_evidence(row, captures, calibration),
            authority_id="fixture")
        assert consumer.reopen_row(recorded.receipt)
        with pytest.raises(vc.ValidationConsumerError):
            consumer.reopen_row(replace(recorded.receipt, **{field: value}))
    finally:
        stores[0].close()
        stores[1].close()
        controller.close()


@pytest.mark.parametrize("damage", [
    "batch", "row_semantics", "plan_digest", "native_arm", "native_lineage",
    "calibration", "semantic_decision",
])
def test_reopen_closed_validator_refuses_forged_bundle_fields(tmp_path, damage):
    values = _consumer(tmp_path, authority=True)
    controller, consumer, candidate, comparator, row, rows, _, captures, calibration, *stores = values
    try:
        assembly = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        recorded = consumer.record_native_row(
            request_id="row", assembly=assembly, candidate=candidate,
            comparator=comparator, evidence=_evidence(row, captures, calibration),
            authority_id="fixture")
        bundle = json.loads(json.dumps(mc._plain(consumer.reopen_row(recorded.receipt))))
        if damage == "batch":
            bundle["batch"]["batch_id"] = "forged-batch"
        elif damage == "row_semantics":
            bundle["row"]["protocol_id"] = "forged-protocol/v1"
        elif damage == "plan_digest":
            bundle["plan_digest"] = "9" * 64
        elif damage == "native_arm":
            bundle["native"]["anchor"]["payload"]["carrier"]["arm"] = "candidate"
        elif damage == "native_lineage":
            bundle["native"]["candidate"]["payload"]["carrier"]["lineage_id"] = "other"
        elif damage == "calibration":
            bundle["calibration"]["plan_reference"] = "8" * 64
        else:
            bundle["semantic_decision"]["permitted"] = False
        forged = _reseal(stores[1], recorded.receipt, bundle)
        with pytest.raises(vc.ValidationConsumerError):
            consumer.reopen_row(forged)
    finally:
        stores[0].close()
        stores[1].close()
        controller.close()


def test_reopen_refuses_valid_diagnostic_native_pair(tmp_path):
    values = _consumer(tmp_path, authority=True)
    controller, consumer, candidate, comparator, row, rows, _, captures, calibration, *stores = values
    try:
        assembly = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        recorded = consumer.record_native_row(
            request_id="row", assembly=assembly, candidate=candidate,
            comparator=comparator, evidence=_evidence(row, captures, calibration),
            authority_id="fixture")
        bundle = json.loads(json.dumps(mc._plain(consumer.reopen_row(recorded.receipt))))
        diagnostic_plan, diagnostic, _, _, _ = _produce(
            controller, tmp_path, calibration, capture_store=stores[0],
            plan_updates={"unit": "session"})
        bundle["native"] = _native_closures(consumer, diagnostic)
        bundle["plan_digest"] = diagnostic_plan.digest
        forged = _reseal(stores[1], recorded.receipt, bundle)
        with pytest.raises(vc.ValidationConsumerError, match="diagnostic"):
            consumer.reopen_row(forged)
    finally:
        stores[0].close()
        stores[1].close()
        controller.close()


def test_reopen_refuses_structurally_ineligible_measurement_pair(tmp_path):
    values = _consumer(tmp_path, authority=True)
    controller, consumer, candidate, comparator, row, rows, _, captures, calibration, *stores = values
    try:
        assembly = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        recorded = consumer.record_native_row(
            request_id="row", assembly=assembly, candidate=candidate,
            comparator=comparator, evidence=_evidence(row, captures, calibration),
            authority_id="fixture")
        bundle = json.loads(json.dumps(mc._plain(consumer.reopen_row(recorded.receipt))))
        refused_plan, refused, _, _, _ = _produce(
            controller, tmp_path, calibration, capture_store=stores[0],
            plan_updates={"record_class": "observation", "phase": "observation"})
        bundle["native"] = _native_closures(consumer, refused)
        bundle["plan_digest"] = refused_plan.digest
        forged = _reseal(stores[1], recorded.receipt, bundle)
        with pytest.raises(vc.ValidationConsumerError, match="structurally ineligible"):
            consumer.reopen_row(forged)
    finally:
        stores[0].close()
        stores[1].close()
        controller.close()


@pytest.mark.parametrize("mutation", ["missing", "changed", "extra"])
def test_full_dso_set_mismatch_is_structural_debt_even_with_callback(tmp_path, mutation):
    values = _consumer(tmp_path, authority=True, dso_mutation=mutation)
    controller, consumer, candidate, comparator, row, rows, _, captures, calibration, *stores = values
    try:
        assembly = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        state = consumer.record_native_row(
            request_id="row", assembly=assembly, candidate=candidate,
            comparator=comparator, evidence=_evidence(row, captures, calibration),
            authority_id="fixture")
        assert state.status == "prerequisite_missing"
        assert "measured_artifact_identity_mismatch" in state.reason
    finally:
        stores[0].close()
        stores[1].close()
        controller.close()


def test_nonfixture_callback_cannot_fill_unknown_instrument_identity(tmp_path):
    values = _consumer(tmp_path, authority=True, fixture_authority=False)
    controller, consumer, candidate, comparator, row, rows, _, captures, calibration, *stores = values
    try:
        assembly = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        state = consumer.record_native_row(
            request_id="row", assembly=assembly, candidate=candidate,
            comparator=comparator, evidence=_evidence(row, captures, calibration),
            authority_id="fixture")
        assert state.status == "prerequisite_missing"
        assert "instrument_identity_unknown" in state.reason
    finally:
        stores[0].close()
        stores[1].close()
        controller.close()


@pytest.mark.parametrize("damage", [
    "missing_bundle", "replaced_bundle", "missing_carrier", "replaced_raw"])
def test_reopen_refuses_missing_or_replaced_native_refs(tmp_path, damage):
    values = _consumer(tmp_path, authority=True)
    controller, consumer, candidate, comparator, row, rows, _, captures, calibration, *stores = values
    try:
        assembly = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        recorded = consumer.record_native_row(
            request_id="row", assembly=assembly, candidate=candidate,
            comparator=comparator, evidence=_evidence(row, captures, calibration),
            authority_id="fixture")
        bundle = consumer.reopen_row(recorded.receipt)
        anchor = bundle["native"]["anchor"]
        if damage == "missing_bundle":
            damaged = stores[1].root / recorded.receipt.native_evidence_ref
            damaged.unlink()
        elif damage == "replaced_bundle":
            damaged = stores[1].root / recorded.receipt.native_evidence_ref
            damaged.write_bytes(b"{}")
        elif damage == "missing_carrier":
            damaged = stores[0].root / anchor["carrier_artifact"]["locator"]
            damaged.unlink()
        else:
            damaged = stores[0].root / anchor["raw_artifacts"][0]["stored"]["locator"]
            damaged.write_bytes(b"{}")
        with pytest.raises(vc.ValidationConsumerError,
                           match="cannot be (reopened|revalidated)"):
            consumer.reopen_row(recorded.receipt)
    finally:
        stores[0].close()
        stores[1].close()
        controller.close()


@pytest.mark.parametrize("damage", ["closed", "replaced"])
def test_reopen_refuses_closed_or_replaced_evidence_store(tmp_path, damage):
    values = _consumer(tmp_path, authority=True)
    controller, consumer, candidate, comparator, row, rows, _, captures, calibration, *stores = values
    try:
        assembly = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        recorded = consumer.record_native_row(
            request_id="row", assembly=assembly, candidate=candidate,
            comparator=comparator, evidence=_evidence(row, captures, calibration),
            authority_id="fixture")
        if damage == "closed":
            stores[1].close()
        else:
            stores[1].root.rename(tmp_path / "original-validation-evidence")
            stores[1].root.mkdir(mode=0o700)
        with pytest.raises(vc.ValidationConsumerError, match="cannot be reopened"):
            consumer.reopen_row(recorded.receipt)
    finally:
        stores[0].close()
        stores[1].close()
        controller.close()


def test_new_integration_tip_after_completed_batch_refuses_advancement(tmp_path):
    values = _consumer(tmp_path, authority=True)
    controller, consumer, candidate, comparator, row, rows, _, captures, calibration, *stores = values
    try:
        assembly = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        consumer.record_native_row(
            request_id="row", assembly=assembly, candidate=candidate,
            comparator=comparator, evidence=_evidence(row, captures, calibration),
            authority_id="fixture")
        consumer.complete(request_id="complete", assembly=assembly)
        newer = _append_runtime(candidate)
        consumer.transactions.integrate(
            request_id="newer", previous=candidate, candidate=newer)
        with pytest.raises(vc.ValidationConsumerError, match="changed before advancement"):
            consumer.advance(
                request_id="advance", assembly=assembly, candidate=candidate,
                comparator=comparator, authority_id="fixture", loo_results={})
    finally:
        stores[0].close()
        stores[1].close()
        controller.close()


def test_caller_cannot_swap_manifest_or_forge_active_assembly(tmp_path):
    values = _consumer(tmp_path, authority=True)
    controller, consumer, candidate, comparator, row, rows, _, captures, calibration, *stores = values
    try:
        assembly = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        alternate = _append_runtime(candidate)
        with pytest.raises(vc.ValidationConsumerError, match="candidate/comparator/row-set"):
            consumer.record_native_row(
                request_id="alternate", assembly=assembly, candidate=alternate,
                comparator=comparator, evidence=_evidence(row, captures, calibration),
                authority_id="fixture")
        forged_batch = replace(assembly.batch, candidate_manifest_digest="0" * 64)
        forged = replace(assembly, batch=forged_batch)
        with pytest.raises(vc.ValidationConsumerError, match="differs from active"):
            consumer.record_native_row(
                request_id="forged", assembly=forged, candidate=candidate,
                comparator=comparator, evidence=_evidence(row, captures, calibration),
                authority_id="fixture")
        assert all(item.status == "pending" for item in
                   cm.CandidateState.from_dict(
                       consumer.transactions.inspect()["state"]).active_batches[0].rows)
    finally:
        stores[0].close()
        stores[1].close()
        controller.close()


def test_separately_valid_lineages_cannot_form_one_row_pair(tmp_path):
    values = _consumer(tmp_path, authority=True)
    controller, consumer, candidate, comparator, row, rows, _, captures, calibration, *stores = values
    try:
        assembly = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        _, other, _, _, _ = _produce(
            controller, tmp_path, calibration, lineage="lineage-2",
            capture_store=stores[0])
        anchor_id, anchor = captures["anchor"]
        candidate_id, candidate_payload = other["candidate"]
        mixed = vc.NativeRowEvidence(
            row.row_id, anchor_id, anchor, candidate_id, candidate_payload, calibration)
        with pytest.raises(vc.ValidationConsumerError, match="comparison lineage"):
            consumer.record_native_row(
                request_id="mixed", assembly=assembly, candidate=candidate,
                comparator=comparator, evidence=mixed, authority_id="fixture")
    finally:
        stores[0].close()
        stores[1].close()
        controller.close()


def test_required_cpu_pass_gpu_missing_and_optional_seed_pending(tmp_path):
    values = _consumer(tmp_path, authority=True, target_backend="both")
    controller, consumer, candidate, comparator, cpu, _, _, captures, calibration, *stores = values
    gpu = replace(cpu, row_id="production-gpu", backend="gpu")
    seed = replace(cpu, row_id="optional-seed", row_kind="seed", required=False,
                   category="CANDIDATE")
    direct = cm.RequiredRowSet(
        "cpu-gpu-seed-v1", tuple(sorted((cpu, gpu, seed), key=lambda item: item.row_id)))
    rows = cm.RequiredRowSet.from_dict(direct.to_dict())
    try:
        assembly = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        passed = consumer.record_native_row(
            request_id="cpu", assembly=assembly, candidate=candidate,
            comparator=comparator, evidence=_evidence(cpu, captures, calibration),
            authority_id="fixture")
        assert passed.status == "passed"
        with pytest.raises(cm.TransitionError, match="pending/running required"):
            consumer.complete(request_id="too-soon", assembly=assembly)
        missing_gpu = consumer.record_native_row(
            request_id="gpu", assembly=assembly, candidate=candidate,
            comparator=comparator, evidence=_evidence(gpu, captures, calibration),
            authority_id="fixture")
        assert missing_gpu.status == "prerequisite_missing"
        completed = consumer.complete(request_id="complete", assembly=assembly)
        assert {item.row_id: item.status for item in completed.rows} == {
            "production-cpu": "passed", "production-gpu": "prerequisite_missing",
            "optional-seed": "pending"}
        with pytest.raises(cm.TransitionError, match="production-gpu.*not passed"):
            consumer.advance(
                request_id="advance", assembly=assembly, candidate=candidate,
                comparator=comparator, authority_id="fixture", loo_results={})
    finally:
        stores[0].close()
        stores[1].close()
        controller.close()


@pytest.mark.parametrize("mutation", ["unit", "instrument", "backend"])
def test_wrong_calibration_instrument_or_backend_cannot_pass(tmp_path, mutation):
    values = _consumer(tmp_path, authority=True)
    controller, consumer, candidate, comparator, row, rows, _, captures, calibration, *stores = values
    try:
        assembly = consumer.assemble_due_batch(
            request_id="start", candidate=candidate, comparator=comparator, row_set=rows)
        if mutation == "unit":
            raw = calibration.to_dict()
            raw["unit"] = "session"
            calibration = ep.CalibrationReceipt.from_dict(raw)
        elif mutation == "instrument":
            bad = replace(row, instrument_digest="f" * 64)
            direct = cm.RequiredRowSet("bad", (bad,))
            rows = cm.RequiredRowSet.from_dict(direct.to_dict())
            # The frozen row set itself cannot be swapped at record time.
        else:
            bad = replace(row, backend="gpu")
            direct = cm.RequiredRowSet("bad", (bad,))
            rows = cm.RequiredRowSet.from_dict(direct.to_dict())
        if mutation == "unit":
            state = consumer.record_native_row(
                request_id="row", assembly=assembly, candidate=candidate, comparator=comparator,
                evidence=_evidence(row, captures, calibration), authority_id="fixture")
            assert state.status == "prerequisite_missing" and "calibration" in state.reason
        else:
            with pytest.raises(cm.TransitionError, match="row set does not match"):
                consumer.transactions.record_row(
                    request_id="wrong", batch_id=assembly.batch.batch_id, row_set=rows,
                    row_state=cm.ValidationRowState(bad.row_id, "failed", mutation, None))
    finally:
        stores[0].close()
        stores[1].close()
        controller.close()
