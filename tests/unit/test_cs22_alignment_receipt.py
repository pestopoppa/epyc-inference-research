import json
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "data/cs22-alignment-20261224/CS22_ALIGNMENT_INTEGRATE_RECEIPT.json"


def _r():
    return json.loads(R.read_text())


def test_schema_and_safety_flags():
    r = _r()
    assert r["item"] == "CS22-ALIGNMENT-INTEGRATE"
    assert r["inference_run"] is False
    assert r["frozen_trees_touched"] is False


def test_blocked_verdict_consistent():
    r = _r()
    assert r["verdict"] == "BLOCKED_INPUTS_MISSING"
    assert r["integration_attempted"] is False
    fx = r["fix_identity"]
    assert fx["patch_path"] is None and fx["commit_sha"] is None
    assert r["cpu_offline_integration"]["status"] == "NOT_ATTEMPTED"
    assert len(r["remaining_gates"]) >= 3


def test_repo_shas_are_full_hex():
    r = _r()
    for k in ("whisper.cpp", "qwentts.cpp", "receipt_repo"):
        h = r["repos"][k]["head"]
        assert len(h) == 40 and int(h, 16) >= 0
    assert len(r["context_artifacts"]["parity_result_sha256"]) == 64
