"""Shared unified worker test fixtures."""
from __future__ import annotations

import hashlib
import json
import os

from .. import schemas
from ..loop import planned_serving as ps


def _measure(template, build_dir, port, **kwargs):
    prompt_id, body = kwargs["frozen_requests"][0]
    kwargs["observation"].append({
        "schema": "epyc.autokernel.serving_observation.v1", "process_pid": os.getpid(),
        "requests": [{"phase": "measurement", "slot_index": 0,
            "prompt_id": prompt_id, "request_sha256": hashlib.sha256(body).hexdigest(),
            "predicted_n": template.n_predict, "predicted_per_second": 10.0,
            "terminal": True, "error": None}],
        "residency": {"status": "mocked"}, "teardown": "terminated", "failure": None})
    return 10.0


def _prompt(template):
    body = {"prompt": "one frozen prompt", "n_predict": template.n_predict,
            "temperature": template.temperature, "top_p": template.top_p,
            "top_k": template.top_k, "cache_prompt": False}
    request = {"prompt_id": "p1", **body,
               "request_digest": hashlib.sha256(json.dumps(
                   body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
    manifest = {"schema": ps.PROMPT_SCHEMA, "version": "worker-test-v1",
                "prompts": [request]}
    return ps.FrozenPromptManifest.from_dict(
        {**manifest, "digest": schemas.content_hash(manifest)})
