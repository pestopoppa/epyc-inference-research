"""Stage 3 runbook tools: M_step/roofline, gap budget and G0 classification."""

from __future__ import annotations

import hashlib
import json


def self_hash(payload: dict) -> dict:
    """Return payload with `self_sha256` over its canonical JSON (hash field excluded)."""
    body = {k: v for k, v in payload.items() if k != "self_sha256"}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**body, "self_sha256": hashlib.sha256(blob.encode()).hexdigest()}
