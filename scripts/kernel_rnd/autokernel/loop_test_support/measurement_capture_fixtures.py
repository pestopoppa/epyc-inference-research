"""Shared fixtures for measurement capture tests."""

from __future__ import annotations

from ..loop import measurement_capture as mc


def _context(at, ct, anchor, candidate):
    return mc.CaptureContext.from_dict({
        "campaign_id": "camp-1", "config_digest": "c" * 64,
        "supervisor_id": "supervisor-1", "supervisor_incarnation": 2,
        "config_generation": 3, "worker_id": "worker-1", "worker_incarnation": 4,
        "grant_id": "grant-1", "container_id": "container-1",
        "lineage_id": "lineage-1", "instrument_id": "planned-serving/v1",
        "protocol_id": "P-test", "protocol_status": "ratified",
        "source_identities": {
            "anchor": {"source_revision": "a" * 40,
                       "model_sha256": anchor.model.sha256,
                       "build_sha256": anchor.executable.sha256,
                       "recipe_hash": at.recipe_hash},
            "candidate": {"source_revision": "b" * 40,
                          "model_sha256": candidate.model.sha256,
                          "build_sha256": candidate.executable.sha256,
                          "recipe_hash": ct.recipe_hash}}})
