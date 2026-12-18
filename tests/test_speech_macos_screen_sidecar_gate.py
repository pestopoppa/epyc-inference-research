import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analysis/speech_macos_screen_sidecar_gate.py"
spec = importlib.util.spec_from_file_location("screen_gate", SCRIPT)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def test_manifest_freeze():
    events, _ = gate.synthetic_fixture()
    assert gate.freeze_manifest(events)["sha256"] == gate.freeze_manifest(copy.deepcopy(events))["sha256"]
    for mutate in (lambda e: e.pop(), lambda e: e[0].update(timestamp_after=0),
                   lambda e: e[0].update(id=e[1]["id"]),
                   lambda e: e[0].update(before_sha256="bad")):
        bad = copy.deepcopy(events)
        mutate(bad)
        with pytest.raises(ValueError):
            gate.freeze_manifest(bad)
    for event in events:
        event["critical"] = False
    with pytest.raises(ValueError):
        gate.freeze_manifest(events)


@pytest.mark.parametrize("values,expected", [
    ((0, .30, 100, 512), "PASS"), ((1, .30, 100, 512), "DROP"),
    ((0, .29, 100, 512), "DROP"), ((0, .30, 100.1, 512), "DROP"),
    ((0, .30, 100, 512.1), "DROP"), ((0, float("nan"), 1, 1), "DROP"),
])
def test_gate(values, expected):
    assert gate.decision_gate(*values) == expected


def test_records_failures_and_abstentions():
    events, frames = gate.synthetic_fixture()
    del frames[events[200]["id"]]
    result = gate.evaluate(events, frames)
    failed = result["records"][200]
    assert failed["failure"] and failed["invoke_vlm"] and failed["abstentions"]
    assert result["records"][0]["features"]["embedding_distance"] is None
    assert "text_annotations_unavailable" in result["records"][0]["abstentions"]
    assert len(result["records"]) == 1200


def test_synthetic_smoke(tmp_path):
    output = tmp_path / "receipt.json"
    subprocess.run([sys.executable, str(SCRIPT), "--synthetic-smoke", "--out", str(output)], check=True)
    result = json.loads(output.read_text())
    assert result["status"] == gate.STATUS
    assert result["dataset_kind"] == "synthetic_fixture_only"
    assert result["real_mac_dataset_present"] is False
    assert result["manifest"]["counts"] == {"calibration": 200, "held_out": 1000}
    assert len(result["sample_records"]) == 2
