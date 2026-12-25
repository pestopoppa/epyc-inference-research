from __future__ import annotations

import hashlib
import os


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
