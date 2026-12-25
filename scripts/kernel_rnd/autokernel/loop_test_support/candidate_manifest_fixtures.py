"""Candidate lineage and validation batch fixtures."""

from __future__ import annotations

from ..loop import candidate_manifest as cm
from ..loop import resolved_recipe as rr


def _h(char: str) -> str:
    return char * 64


def _artifact(role: str, path: str, char: str) -> dict:
    return {"schema": rr.ARTIFACT_SCHEMA, "role": role, "path": path, "sha256": _h(char)}


def _source(*, commit="1" * 40, tree="2" * 40, object_format="sha1") -> dict:
    return {"schema": cm.SOURCE_SCHEMA, "repo_id": "research", "path": "/repo",
            "object_format": object_format, "commit": commit, "tree": tree}


def _target(*, recipe="7", revision="6", backend="gpu", workload="8", build_digest="") -> dict:
    return {"schema": cm.TARGET_SCHEMA, "target_id": f"target-{revision}",
            "target_revision_digest": _h(revision),
            "backend": backend, "build_execution_digest": build_digest,
            "resolved_recipe_execution_digest": _h(recipe),
            "resolved_recipe_snapshot_digest": _h("9"), "model_digest": _h("a"),
            "drafter_digest": None, "workload_digest": _h(workload),
            "production_required": True}


def _change(field: str, previous: str, current: str) -> dict:
    return {"schema": cm.CHANGE_SCHEMA, "field_id": field,
            "previous_digest": _h(previous), "current_digest": _h(current)}


def _keep(keep_id: str, parent: str, *, request=None, kind="runtime", previous="7",
          current="b", field="runtime:recipe", dependencies=()) -> dict:
    return {"schema": cm.KEEP_SCHEMA, "request_id": request or f"request-{keep_id}",
            "keep_id": keep_id, "parent_manifest_digest": parent, "kind": kind,
            "changes": [_change(field, previous, current)], "affected_scopes": ["gpu"],
            "dependencies": list(dependencies)}


def _manifest(*, parent="0", recipe="7", sources=None, keeps=(), manifest_id="candidate"):
    sources = sources or [_source()]
    parsed_sources = tuple(cm.SourceIdentity.from_dict(item) for item in sources)
    source_digest = cm.source_set_digest(parsed_sources)
    build = {"schema": cm.BUILD_SCHEMA, "build_id": "default",
             "build_recipe_digest": _h("3"),
             "source_set_digest": source_digest,
             "executable": _artifact("executable", "/build/bin/llama-server", "4"),
             "dsos": [_artifact("dso", "/build/bin/libggml.so", "5")]}
    return {"schema": cm.CANDIDATE_SCHEMA, "manifest_id": manifest_id,
            "parent_manifest_digest": _h(parent), "production_ref_digest": _h("f"),
            "sources": sources, "builds": [build],
            "targets": [_target(recipe=recipe,
                                 build_digest=cm.BuildIdentity.from_dict(build).execution_digest)],
            "keeps": list(keeps), "dependency_digest": _h("e")}


def _base() -> cm.CandidateManifest:
    return cm.CandidateManifest.from_dict(_manifest())


def _next(previous: cm.CandidateManifest, index: int, *, field="runtime:recipe",
          dependencies=()) -> cm.CandidateManifest:
    digit = "abcdef"[index]
    keep = _keep(f"k{index}", previous.manifest_digest, previous=(
        previous.targets[0].resolved_recipe_execution_digest[0]), current=digit,
        field=field, dependencies=dependencies)
    raw = _manifest(parent=previous.manifest_digest[0], recipe=digit,
                    keeps=[item.to_dict() for item in previous.keeps] + [keep],
                    manifest_id=f"candidate-{index}")
    raw["parent_manifest_digest"] = previous.manifest_digest
    raw["targets"][0]["backend"] = previous.targets[0].backend
    return cm.CandidateManifest.from_dict(raw)


def _row(row_id: str, candidate: cm.CandidateManifest, comparator: cm.CandidateManifest,
         *, backend="gpu", required=True, row_kind="production") -> cm.ValidationRow:
    target = candidate.targets[0]
    control = comparator.targets[0]
    return cm.ValidationRow.from_dict({
        "schema": cm.ROW_SCHEMA, "row_id": row_id, "row_kind": row_kind,
        "required": required, "target_revision_digest": target.target_revision_digest,
        "control_target_revision_digest": control.target_revision_digest,
        "backend": backend, "candidate_build_digest": target.build_execution_digest,
        "control_build_digest": control.build_execution_digest,
        "model_digest": target.model_digest, "drafter_digest": target.drafter_digest,
        "category": "OPTIMUM" if required else "CANDIDATE",
        "control_recipe_digest": control.resolved_recipe_execution_digest,
        "candidate_recipe_digest": target.resolved_recipe_execution_digest,
        "instrument_digest": _h("c"), "protocol_id": "P-TEST",
        "objective_digest": _h("d"), "workload_digest": target.workload_digest,
        "exact_candidate_required": True})


def _row_set(rows) -> cm.RequiredRowSet:
    direct = cm.RequiredRowSet("rows-v1", tuple(rows))
    return cm.RequiredRowSet.from_dict(direct.to_dict())


def _receipt(batch, row_id) -> cm.RowReceipt:
    return cm.RowReceipt.from_dict({
        "schema": cm.RECEIPT_SCHEMA, "batch_id": batch.batch_id,
        "candidate_manifest_digest": batch.candidate_manifest_digest,
        "comparator_manifest_digest": batch.comparator_manifest_digest,
        "row_set_digest": batch.row_set_digest, "row_id": row_id,
        "native_evidence_ref": f"evidence/{row_id}", "native_evidence_digest": _h("1"),
        "intended_use": "validate", "use_disposition": "permitted"})


def _loo_kwargs(candidate, row_set):
    plans, results = {}, {}
    base = _base()
    if candidate.targets[0].backend != base.targets[0].backend:
        raw = base.to_dict()
        raw["targets"][0]["backend"] = candidate.targets[0].backend
        base = cm.CandidateManifest.from_dict(raw)
    for keep in candidate.keeps:
        plan = cm.plan_loo(candidate, keep.keep_id,
                           treatment_resolver=lambda _candidate, _keep: base)
        plans[keep.keep_id] = plan
        results[keep.keep_id] = cm.LOOResult.from_dict({
            "schema": cm.LOO_RESULT_SCHEMA, "plan_digest": plan.plan_digest,
            "candidate_manifest_digest": candidate.manifest_digest,
            "keep_id": keep.keep_id, "derived_manifest_digest": plan.derived_manifest_digest,
            "row_set_digest": row_set.row_set_digest, "receipt_digests": [_h("1")],
            "disposition": "neutral", "evidence_digest": _h("2"),
            "deletion_authorized": False})
    return {"loo_plans": plans, "loo_results": results,
            "loo_verifier": lambda *_: True}


def _batch(candidate, comparator, rows, *, predecessor=None, states=None, batch_id="batch-1"):
    row_set = _row_set(rows)
    states = states or [cm.ValidationRowState(row.row_id, "pending", None, None) for row in rows]
    batch = cm.ValidationBatch(batch_id, candidate.manifest_digest, comparator.manifest_digest,
                               row_set.row_set_digest, predecessor, candidate.manifest_digest,
                               0, 0, tuple(item.keep_id for item in candidate.keeps),
                               tuple(row.row_id for row in rows if row.required),
                               tuple(states))
    return batch.validated(), row_set


def _state(base, *, cadence=0, validated=None, summaries=()):
    return cm.CandidateState.from_dict({
        "schema": cm.STATE_SCHEMA, "production_ref_digest": base.production_ref_digest,
        "integration_tip": base.manifest_digest, "validated_candidate": validated,
        "keeps_since_gate": cadence, "validation_debt": [], "active_batches": [],
        "threshold_generation": 0, "covered_threshold_generation": 0,
        "completed_batches": [], "integrated_requests": {},
        "outstanding_summary_refs": list(summaries), "stale_summary_refs": []})
