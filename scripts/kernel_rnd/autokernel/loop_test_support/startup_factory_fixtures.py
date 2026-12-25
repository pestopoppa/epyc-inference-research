"""Shared fixtures for startup factory tests."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

from ..loop import campaign, campaign_cli, scoped_evidence
from ..loop import startup_factory as factory
from . import production_enrollment_fixtures as _production_enrollment
from . import unified_planner_fixtures as _unified_planner


def pin(path: Path, value: dict) -> dict:
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    path.write_bytes(raw)
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def request_for(tmp_path: Path, *, backend: str = "cpu", missing_candidate: bool = False,
                include_candidate: bool = True) -> dict:
    export = _production_enrollment._seal_recipe_artifacts(_production_enrollment._export(tmp_path, backend=backend), tmp_path)
    export_pin = pin(tmp_path / "production-export.json", export)
    recipe = _unified_planner.canonical_recipe(backend=backend)
    recipe_pin = pin(tmp_path / "local-candidate-recipe.json", recipe.to_dict())
    artifacts = {}
    for kind, role in (("model", recipe.model), ("build", recipe.executable)):
        ref = "local:candidate:" + kind
        artifacts[kind] = {ref: {"schema": campaign.ARTIFACT_SCHEMA, "kind": kind,
            "ref": ref, "path": role.path, "sha256": role.sha256}}
    artifacts["recipe"] = {"local:candidate:recipe": {
        "schema": campaign.ARTIFACT_SCHEMA, "kind": "recipe", "ref": "local:candidate:recipe",
        "path": recipe_pin["path"], "sha256": recipe_pin["sha256"]}}
    config = _production_enrollment._campaign_config(backend)
    config["local_seeds"] = {"targets": [{
        "schema": campaign.TARGET_SCHEMA, "request_id": config["request_id"], "target_id": "candidate",
        "backend": backend, "model_ref": "local:candidate:model", "build_ref": "local:candidate:build",
        "recipe_ref": "local:candidate:recipe", "context": recipe.template.ctx,
        "concurrency": recipe.template.np, "speculation": "none",
        "env": {key: value for key, value in recipe.launch_env if key != "LD_LIBRARY_PATH"},
        "metric": "aggregate_tok_s", "metric_direction": "higher", "roles": ["candidate"],
        "required_obligations": []}], "artifacts": artifacts}
    if missing_candidate:
        artifacts["model"] = {}
    if not include_candidate:
        del config["local_seeds"]
    config_pin = pin(tmp_path / "campaign-config.json", config)
    resolved_path = tmp_path / "campaign-resolved.json"
    assert campaign_cli.main(["--production-enrollment", export_pin["path"],
        "--production-campaign-config", config_pin["path"], "--out", str(resolved_path)]) == 0
    resolved_pin = {"path": str(resolved_path),
                    "sha256": hashlib.sha256(resolved_path.read_bytes()).hexdigest()}
    configuration, _ = _unified_planner.scheduler(backend)
    configuration = replace(configuration, config_id="production-test")
    evidence = scoped_evidence.EvidenceIndex((), current_epoch="explicit-fixture-epoch",
                                           projection_available=False)
    return {
        "schema": factory.REQUEST_SCHEMA, "resolved_export": resolved_pin,
        "production_export": export_pin, "candidate_target_ids": ["candidate"] if include_candidate else [],
        "store_path": str(tmp_path / "campaign-store"), "config_generation": 1,
        "scheduler_config": configuration.to_dict(), "scheduler_state": None,
        "environment_policy": _production_enrollment._policy(), "targets": {}, "target_defaults": {backend: {
            "profile": None, "profile_request": {
                "adapter_id": "explicit-profiler-v1", "adapter_digest": "a" * 64,
                "estimated_duration_seconds": 5, "estimated_claims": configuration.capacity.to_dict(),
                "submitted_at": 1}, "execution": None, "runtime_dimensions": []}},
        "experiment_plans": {}, "evidence_index": pin(tmp_path / "evidence.json", evidence.to_dict()),
        "actor_identities": {}, "providers": {"lifecycle": "unavailable-explicit-lifecycle",
            "readiness": "unavailable-explicit-readiness", "evidence_verifier": "unavailable-explicit-verifier"},
        "native_artifact_sink_ref": "explicit-native-artifact-sink",
        "dry_run_runner": {"python": sys.executable,
                           "pythonpath": str(Path(factory.__file__).resolve().parents[2])},
    }
