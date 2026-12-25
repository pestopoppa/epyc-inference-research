"""Shared evidence feed test fixtures."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from .. import journal as journal_module
from ..loop import measurement_capture as capture
from ..loop import scoped_evidence as evidence

from ..loop import scoped_evidence as E
from ..loop import validation_claim_receipt as cr
from . import scoped_evidence_fixtures as _scoped_evidence
import subprocess
import sys


def _root_repo() -> Path:
    configured = os.environ.get("EPYC_ROOT_REPO")
    candidates = [Path(configured)] if configured else []
    research = Path(__file__).resolve().parents[4]
    candidates.extend([
        research.parent / research.name.replace("-research-", "-root-"),
        Path("/workspace"),
    ])
    for candidate in candidates:
        if (candidate / "scripts/vidya/adapters/autokernel_unified_arm.py").is_file():
            return candidate.resolve()
    pytest.skip("paired epyc-root checkout is unavailable")


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def _write(root, name, value):
    path = root / name
    path.write_text(json.dumps(value, indent=2, sort_keys=True))
    path.chmod(0o600)
    return {"locator": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "verified": True}


def _carrier_fixture(root: Path, *, status="measurement"):
    """Exact parity fixture for measurement_capture v1; cross-repo test guards drift."""
    prompt_body = {"prompt": "exact", "n_predict": 8, "temperature": 0.0,
                   "top_p": 1.0, "top_k": 0, "cache_prompt": False}
    request_sha = hashlib.sha256(json.dumps(prompt_body, sort_keys=True,
                                            separators=(",", ":")).encode()).hexdigest()
    prompt = {"prompt_id": "p1", **prompt_body, "request_digest": request_sha}
    manifest_body = {"schema": "epyc.autokernel.frozen_prompt_manifest.v1",
                     "version": "v1", "prompts": [prompt]}
    manifest = {**manifest_body, "digest": _hash(manifest_body)}
    identity = {"backend": "cpu", "template_hash": "1" * 64,
                "resolved_execution_digest": "2" * 64,
                "resolved_snapshot_digest": "3" * 64, "workload_digest": "4" * 64,
                "model_digest": "5" * 64, "drafter_digest": None,
                "executable_digest": "6" * 64, "dso_set_digest": "7" * 64}
    identities = {"anchor": identity, "candidate": dict(identity, template_hash="8" * 64)}
    units = [{"unit_id": "a1", "arm": "anchor", "process_id": "proc-a",
              "expected_prompt_ids": ["p1"], "order_index": 0, "pair_id": None},
             {"unit_id": "c1", "arm": "candidate", "process_id": "proc-c",
              "expected_prompt_ids": ["p1"], "order_index": 1, "pair_id": None}]
    plan = {"schema": "epyc.autokernel.experiment_plan.v1", "plan_id": "plan-1",
            "campaign_id": "campaign-1", "category": "CANDIDATE", "phase": "discovery",
            "target_revision": "revision-1", "epoch": "epoch-1",
            "instrument_class": "serving", "comparison_kind": "mechanism",
            "estimand": "level", "changed_factors": ["factor-a"],
            "record_class": "discovery_screen", "intended_use": "explore",
            "protocol_ref": "P-test", "protocol_status": "ratified",
            "metric": "aggregate_tok_s", "metric_direction": "higher",
            "estimator_id": "median.v1", "unit": "process",
            "stopping": {"kind": "fixed_n", "n_per_arm": 1, "paired": False},
            "expected_units": units, "anchor_identity": identities["anchor"],
            "candidate_identity": identities["candidate"],
            "required_witnesses": ["identity", "teardown"], "calibration_ref": None,
            "policy_snapshot": {"reference": "MEASUREMENT.md@FLOOR-UNIT-1",
                                "digest": "9" * 64},
            "continuation_allowed": False}
    plan_digest = _hash(plan)
    worker = {"supervisor_id": "supervisor-1", "supervisor_incarnation": 2,
              "config_generation": 3, "worker_id": "worker-1", "worker_incarnation": 4}
    request = {"phase": "measurement", "slot_index": 0, "prompt_id": "p1",
               "request_sha256": request_sha, "predicted_n": 8,
               "predicted_per_second": 10.0, "terminal": True, "error": None}
    observation = {"schema": "epyc.autokernel.serving_observation.v1",
                   "process_pid": 123, "requests": [request],
                   "residency": {"status": "not_applicable"},
                   "teardown": "terminated", "failure": None}
    native_body = {"schema": "epyc.autokernel.planned_serving_artifact.v1",
                   "kind": "native_observation", "plan_digest": plan_digest,
                   "unit_id": "a1", "arm": "anchor", "process_generation_id": "proc-a",
                   "lineage_id": "lineage-1", "fence_id": "f-a1",
                   "comparison_identities": identities,
                   "grant_id": "grant-1", "container_id": "container-1",
                   "worker_identity": worker,
                   "observed_started_at": "2026-09-09T00:00:00Z",
                   "observed_ended_at": "2026-09-09T00:00:01Z",
                   "prompt_manifest_digest": manifest["digest"],
                   "observations": [observation], "selected_observation": observation,
                   "value": 10.0, "error": None}
    native = {**native_body, "artifact_digest": _hash(native_body)}
    witnesses = {name: {"status": "pass", "ref": f"{name}:a1"}
                 for name in ("identity", "teardown", "contention", "placement")}
    attempt_body = {"schema": "epyc.autokernel.planned_serving_artifact.v1",
                    "kind": "completed_attempt", "plan_digest": plan_digest,
                    "unit_id": "a1", "arm": "anchor", "process_generation_id": "proc-a",
                    "lineage_id": "lineage-1", "fence_id": "f-a1",
                    "comparison_identities": identities,
                    "grant_id": "grant-1", "container_id": "container-1",
                    "worker_identity": worker,
                    "observed_started_at": "2026-09-09T00:00:00Z",
                    "observed_ended_at": "2026-09-09T00:00:01Z",
                    "prompt_manifest_digest": manifest["digest"], "prompt_ids": ["p1"],
                    "native_observation_digest": native["artifact_digest"],
                    "stage_witnesses": witnesses, "terminal": True, "value": 10.0,
                    "provider_recorded_screen": "clean", "recorded_screen": "clean",
                    "reason": None}
    attempt = {**attempt_body, "artifact_digest": _hash(attempt_body)}
    stored_native = _write(root, "raw-native.json", native)
    stored_attempt = _write(root, "raw-attempt.json", attempt)
    selected = {"schema": "epyc.autokernel.raw_unit.v1", "plan_digest": plan_digest,
                "unit_id": "a1", "arm": "anchor", "process_id": "proc-a",
                "prompt_ids": ["p1"], "value": 10.0, "observed_order_index": 0,
                "terminal": True, "recorded_screen": "clean", "reason": None,
                "witnesses": witnesses, "artifact_digest": attempt["artifact_digest"]}
    peer = {"schema": "epyc.autokernel.raw_unit.v1", "plan_digest": plan_digest,
            "unit_id": "c1", "arm": "candidate", "process_id": "proc-c",
            "prompt_ids": ["p1"], "value": 10.0, "observed_order_index": 1,
            "terminal": True, "recorded_screen": "clean", "reason": None,
            "witnesses": {name: {"status": "pass", "ref": f"{name}:c1"}
                          for name in ("identity", "teardown", "contention", "placement")},
            "artifact_digest": "0" * 64}
    view_body = {"schema": "epyc.autokernel.admissible_unit_view.v1",
                 "plan_digest": plan_digest, "selected_rows": [selected, peer],
                 "independent_n": {"anchor": 1, "candidate": 1}, "complete": True,
                 "missing_expected_units": [], "rejection_reasons": {}}
    view = {**view_body, "view_digest": _hash(view_body)}
    measurement_id = _hash({"producer": capture.PRODUCER_ID, "plan_digest": plan_digest,
                            "lineage_id": "lineage-1", "arm": "anchor"})
    body = {"schema": capture.CAPTURE_SCHEMA, "producer": capture.PRODUCER_ID,
            "measurement_id": measurement_id, "arm": "anchor",
            "arm_locator": f"planned-serving:{plan_digest}:lineage-1:anchor",
            "plan": plan, "prompt_manifest": manifest,
            "prompt_manifest_digest": manifest["digest"], "lineage_id": "lineage-1",
            "comparison_identities": identities,
            "source_identity": {"source_revision": "a" * 40,
                                "model_sha256": "5" * 64, "build_sha256": "6" * 64,
                                "recipe_hash": "1" * 64},
            "capture_context": {"campaign_id": "campaign-1", "config_digest": "a" * 64,
                                "supervisor_id": "supervisor-1",
                                "supervisor_incarnation": 2, "config_generation": 3,
                                "worker_id": "worker-1", "worker_incarnation": 4,
                                "grant_id": "grant-1", "container_id": "container-1",
                                "lineage_id": "lineage-1",
                                "instrument_id": "planned-serving/v1",
                                "protocol_id": "P-test", "protocol_status": "ratified",
                                "source_identities": {
                                    "anchor": {"source_revision": "a" * 40,
                                               "model_sha256": "5" * 64,
                                               "build_sha256": "6" * 64,
                                               "recipe_hash": "1" * 64},
                                    "candidate": {"source_revision": "b" * 40,
                                                  "model_sha256": "5" * 64,
                                                  "build_sha256": "6" * 64,
                                                  "recipe_hash": "8" * 64}}},
            "admissible_view": view,
            "raw_artifacts": [{"document": native, "stored": stored_native},
                              {"document": attempt, "stored": stored_attempt}],
            "environment_verdicts": [{"unit_id": "a1",
                "contention": {"verdict": "clean", "ref": "contention:a1"},
                "placement": {"verdict": "proven", "ref": "placement:a1"},
                "residency": {"verdict": "not_applicable", "ref": None}}],
            "status": status, "diagnostic_reason": None if status == "measurement" else "x",
            "measurement": ({"metric": "aggregate_tok_s", "value": 10.0,
                             "unit": "t/s", "independent_unit": "process",
                             "direction": "higher", "independent_n": 1,
                             "reps_basis": "scored independent process launches",
                             "per_launch_values": [10.0]} if status == "measurement" else None),
            "claim": "anchor aggregate_tok_s for frozen plan plan-1",
            "category": "CANDIDATE", "phase": "discovery",
            "record_class": "discovery_screen", "intended_use": "explore",
            "protocol_id": "P-test", "protocol_status": "ratified",
            "instrument_id": "planned-serving/v1",
            "interval": {"start": "2026-09-09T00:00:00Z",
                         "end": "2026-09-09T00:00:01Z"}}
    return {**body, "carrier_digest": _hash(body)}


def _native_event(source_root: Path, corpus_root: Path,
                  *, status="measurement"):
    carrier = _carrier_fixture(corpus_root, status=status)
    stored = _write(corpus_root, "sealed-carrier.json", carrier)
    journal = journal_module.Journal(str(source_root), campaign_id="campaign-1")
    journal.initialize()
    journal.append(
        journal_module.KIND_PLANNED_SERVING_ARM_CAPTURED,
        {"schema": "epyc.autokernel.unified_arm_capture.v1",
         "measurement_id": carrier["measurement_id"],
         "carrier": carrier, "artifact": stored},
        record_id=carrier["measurement_id"],
    )
    return journal, carrier


def _prospective_fixture_finding(dependency: str = "dep:a"):
    """Trusted in-process stand-in for the not-yet-authored producer receipt."""
    digest = "a" * 64
    other = "b" * 64

    def project(_tuple, grade, row, frontier):
        claim = evidence.ClaimKey.from_dict({
            "schema": evidence.CLAIM_KEY_SCHEMA,
            "target_scope": {"target": dependency, "backend": "llama_cpu",
                             "model": "m", "quant": "q8", "workload": "decode",
                             "allocation": "cores0-47"},
            "control_identity": {"recipe": "anchor", "digest": digest},
            "intervention_identity": {"recipe": "candidate", "digest": other},
            "mechanism_identity": {"name": "fixture", "implementation_digest": digest},
            "estimand": "level", "metric": "aggregate_tok_s",
            "metric_direction": "higher",
            "effect_question": {"kind": "absolute_effect_bound", "bound": 2.0,
                                "unit": "percent"},
            "dependency_identities": {dependency: digest},
        })
        return evidence.Finding.from_dict({
            "schema": evidence.FINDING_SCHEMA, "finding_id": f"finding:{row.event_id}",
            "source": {"schema": evidence.SOURCE_REF_SCHEMA,
                       "event_id": row.event_id, "artifact_digest": digest,
                       "locator": f"journal:{row.seq}"},
            "claim_key": claim.to_dict(), "conclusion": "positive", "value": 3.0,
            "tested_scope": dict(claim.target_scope),
            "tested_question": dict(claim.effect_question),
            "raw_grade": {"Q": grade[0], "T": grade[1]}, "epoch": "epoch-1",
            "record_class": "strict_search",
            "dependency_generations": {dependency: 0},
            "intended_use_disposition": {"intended_use": "screen_out",
                                           "disposition": "certificate_candidate"},
            "authority_reference": "prospective-fixture-receipt", "frontier": frontier,
        })
    return project


def _sha(label):
    return hashlib.sha256(label.encode()).hexdigest()


def _pair(candidate_measurement_id):
    def ref(arm):  # labelled fixture claim-grade receipt references
        return cr.ClaimGradeReceiptReference(f"fixture-{arm}", f"fixture-{arm}.json", _sha(arm))
    return cr.ClaimGradeReceiptPairReference(ref("anchor"), ref("candidate"), _sha("anchor-m"),
                                             candidate_measurement_id, _sha("view"))


def _register(journal, candidate_measurement_id, claim=None):
    return journal.register(claim_key=claim or E.ClaimKey.from_dict(_scoped_evidence.claim_dict()),
                            pair=_pair(candidate_measurement_id), estimator_id="paired_median.v1",
                            record_class="strict_search", intended_use="screen_out",
                            fixture_only=True)


@pytest.fixture(scope="module")
def actual_final(tmp_path_factory):
    # Run the published producer fixture from this exact tested package root,
    # isolated from loader/cache monkeypatches. It uses tiny owned HTTP children
    # and synthetic device facts; it never requests hardware/model authority.
    research = Path(__file__).resolve().parents[4]
    case_root = tmp_path_factory.mktemp("feed-final-source") / "pytest"
    environment = dict(os.environ, PYTHONPATH=str(research / "scripts/kernel_rnd"))
    completed = subprocess.run([sys.executable, "-m", "pytest", "-q",
        str((Path(__file__).parent.parent / "loop" / "test_native_final_trial.py")),
        "-k", "actual_child_http_original_issuer_final_pair_capture_and_restart",
        "--basetemp", str(case_root)], cwd=research, env=environment,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180, check=False)
    assert completed.returncode == 0, completed.stdout
    controller = case_root / "test_actual_child_http_origina0/controller"
    events = [json.loads(line) for line in (controller / "journal/events.jsonl").read_text().splitlines()]
    native = [event for event in events if event["kind"] == "PLANNED_SERVING_ARM_CAPTURED"]
    assert len(native) == 4
    assert sum(event["payload"]["schema"].endswith(".v3") for event in native) == 2
    return controller, events, native
