"""Regression tests for controller receipt encoding and atomic writes."""

import hashlib

import pytest

from . import _durable
from . import hip_authoring_arm
from . import hip_decision_grade
from . import hip_decision_grade_worker
from . import loop_experiment_beliefs
from . import loop_experiment_prefilter
from . import loop_experiment_runner
from . import loop_experiments
from . import loop_scaffold_runner


@pytest.mark.parametrize("digest", [
    hip_authoring_arm._canonical_sha256,
    hip_decision_grade._canonical_sha256,
    loop_experiment_beliefs._digest,
    loop_experiment_prefilter._digest,
    loop_experiment_runner._digest,
    loop_experiments._digest,
    loop_scaffold_runner._digest,
])
def test_existing_controller_digest_encoding(digest):
    payload = {"z": [1, True, None], "é": "雪"}
    encoded = br'{"z":[1,true,null],"\u00e9":"\u96ea"}'
    assert digest(payload) == hashlib.sha256(encoded).hexdigest()


def test_atomic_json_preserves_receipt_bytes(tmp_path):
    path = tmp_path / "subdir" / "receipt.json"
    assert hip_authoring_arm._atomic_json(path, {"z": 1, "é": "雪"}) == path
    assert path.read_bytes() == b'{\n  "z": 1,\n  "\\u00e9": "\\u96ea"\n}\n'
    worker_path = tmp_path / "worker.json"
    hip_decision_grade_worker._atomic_json(worker_path, {"z": 1, "é": "雪"})
    assert worker_path.read_bytes() == path.read_bytes()
    with pytest.raises(loop_experiment_prefilter.PrefilterError, match="new absolute file"):
        loop_experiment_prefilter._atomic_json(path, {"z": 2})


def test_failed_replace_preserves_destination_and_cleans_temp(tmp_path, monkeypatch):
    path = tmp_path / "receipt.json"
    path.write_bytes(b"existing")

    def fail_replace(source, destination):
        assert source.read_bytes() == b"replacement"
        assert destination == path
        raise OSError("injected replace failure")

    with monkeypatch.context() as patch:
        patch.setattr(_durable.os, "replace", fail_replace)
        with pytest.raises(OSError, match="injected replace failure"):
            _durable.atomic_write(path, b"replacement")

    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"existing"
    _durable.atomic_write(path, b"retried")
    assert path.read_bytes() == b"retried"
