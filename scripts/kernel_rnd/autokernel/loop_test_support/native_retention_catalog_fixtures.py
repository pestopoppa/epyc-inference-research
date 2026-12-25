"""Shared fixtures for native retention catalog tests."""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import replace
from pathlib import Path

from ..loop import (
    campaign_control,
    candidate_transactions,
    native_model_preparation,
    scheduling,
    worker_lifecycle,
)
from ..loop import native_retention_catalog as catalog
from . import candidate_transactions_fixtures as _candidate_transactions
from . import unified_planner_fixtures as _unified_planner


def _seed(*, shared=False, manifest_path=None, artifact_root=None):
    recipe = _unified_planner.canonical_recipe()
    resolved = _unified_planner.campaign_for_recipe(recipe)
    if shared:
        target = resolved.targets[0]
        resolved = replace(resolved, targets=(target, replace(
            target, target_ids=("alias",), revision=target.revision + 1,
            spec_digests=("9" * 64,))))
    with tempfile.TemporaryDirectory(prefix="_seed_anchor_") as anchor_dir:
        anchor_tmp_path = Path(anchor_dir)
        anchors = _unified_planner.prepared(resolved, {
            catalog._digest(target.to_dict()): _unified_planner.runtime_anchor(target, recipe, anchor_tmp_path)
            for target in resolved.targets})
    preparations = {}
    for target_digest, recipe in anchors.recipes.items():
        inventory = {"model_id": recipe.model.path,
                     "model_manifest": str(manifest_path or "/models/manifest.json"),
                     "model_manifest_sha256": "7" * 64,
                     "model_sha256": "8" * 64}
        if manifest_path is not None:
            inventory["model_manifest_sha256"] = hashlib.sha256(
                manifest_path.read_bytes()).hexdigest()
            inventory["model_id"] = json.loads(
                manifest_path.read_text(encoding="utf-8"))["model_path"]
        body = {
            "schema": "epyc.autokernel.scheduled_model_preparation.v1",
            "target_revision_digest": target_digest,
            "recipe_execution_digest": recipe.execution_digest,
            "entry_path": recipe.model.path, "entry_sha256": recipe.model.sha256,
            "inventory_identity": inventory,
        }
        preparations[target_digest] = {recipe.execution_digest:
            native_model_preparation.ScheduledModelPreparation.from_dict(
                body | {"preparation_digest": worker_lifecycle._digest(body)})}
    return resolved, anchors, catalog.build_seed(
        resolved, anchors, config_digest=campaign_control.resolved_config_digest(resolved),
        model_preparations=preparations, artifact_root=artifact_root)


def _controller(resolved, store, *, lifecycle_provider=None):
    config, _engine = _unified_planner.scheduler()
    config = scheduling.SchedulerConfig.from_dict(
        config.to_dict() | {"config_id": resolved.campaign_id})
    engine = scheduling.SchedulerEngine(
        config, scheduling.initial_state(config, resolved.campaign_id))
    return campaign_control.CampaignController(
        resolved, store, snapshot_version=3, scheduler_engine=engine,
        lifecycle_provider=lifecycle_provider)


def _preparations(seed):
    result = {}
    for row in seed.model_inventories:
        result.setdefault(row["target_revision_digest"], {})[
            row["recipe_execution_digest"]] = row
    return result


def _complete_controller(tmp_path, monkeypatch, *, artifact_root=True):
    """Fixture campaign whose every owner class can register a complete record."""
    manifest_path = tmp_path / "inventory.json"
    manifest_path.write_text(json.dumps({
        "schema": "epyc.autokernel.model_identity.v1", "model_path": "/models",
        "files": [{"path": "model.gguf", "sha256": _unified_planner.canonical_recipe().model.sha256}],
    }, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    artifact_root = tmp_path / "artifacts" if artifact_root else None
    resolved, anchors, seed = _seed(manifest_path=manifest_path, artifact_root=artifact_root)
    monkeypatch.setattr(catalog.storage, "hash_tree_manifest", lambda _path: "d" * 64)
    controller = _controller(resolved, tmp_path / "service")
    controller.__enter__()
    controller.install_native_retention_catalog(
        seed, runtime_anchors=anchors, model_preparations=_preparations(seed),
        artifact_root=artifact_root)
    manager = candidate_transactions.CandidateTransactions(
        controller, git_backend=_candidate_transactions.FakeGitBackend())
    return resolved, anchors, seed, controller, manager
