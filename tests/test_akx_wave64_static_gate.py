import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "akx_gate", ROOT / "scripts/benchmark/akx_wave64_static_gate.py"
)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def test_corpus_size_and_labels():
    ids = [f["id"] for f in gate.FIXTURES]
    assert len(ids) == len(set(ids)) >= 24
    assert sum(f["hazard"] in gate.RULES for f in gate.FIXTURES) >= 12
    assert sum(f["hazard"] is None for f in gate.FIXTURES) >= 12
    for f in gate.FIXTURES:
        if f["hazard"]:
            assert f["lang"] in gate.RULES[f["hazard"]][1], f["id"]


def test_confusion_arithmetic():
    m = gate.confusion(
        [("a", True, True), ("b", True, False), ("c", False, True), ("d", False, False),
         ("e", False, False)]
    )
    assert (m["tp"], m["fp"], m["tn"], m["fn"], m["n"]) == (1, 1, 2, 1, 5)
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["false_alarm_rate"] == pytest.approx(1 / 3)
    assert m["missed_hazards"] == ["b"]
    assert gate.confusion([("a", False, False)])["precision"] is None


def test_rule_denominators_and_verdicts():
    per_rule, overall = gate.score()
    for rid, m in per_rule.items():
        scoped = [f for f in gate.FIXTURES if f["lang"] in m["scope"]]
        assert m["tp"] + m["fp"] + m["tn"] + m["fn"] == len(scoped)
        assert m["tp"] + m["fn"] == sum(f["hazard"] == rid for f in scoped)
        clean = not m["fp"] and not m["fn"] and m["tp"] >= gate.MIN_TP
        assert m["verdict"] == ("GO" if clean else "HOLD")
    assert overall["n"] == len(gate.FIXTURES)


@pytest.fixture
def artifacts(tmp_path):
    files = {"base.src": b"old", "base.o": b"OLD", "new.src": b"new", "new.o": b"NEW",
             "run.o": b"NEW"}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    sha = gate.sha256_file
    witness = {
        "emitted_source_sha256": sha(tmp_path / "new.src"),
        "build_input_sha256": sha(tmp_path / "new.src"),
        "compiled_sha256": sha(tmp_path / "new.o"),
        "baseline_source_sha256": sha(tmp_path / "base.src"),
        "baseline_compiled_sha256": sha(tmp_path / "base.o"),
        "declared_settings": ["-t 48"],
        "launch_argv": ["llama-bench", "-t", "48"],
    }
    return tmp_path, witness


def verify(d, witness, source="new.src", compiled="new.o", dispatched="run.o"):
    return gate.verify_dispatch_witness(witness, d / source, d / compiled, d / dispatched)


def test_witness_pass(artifacts):
    result = verify(*artifacts)
    assert result["ok"] and result["failures"] == []


@pytest.mark.parametrize("name", ["new.src", "new.o", "run.o"])
def test_witness_detects_tamper(artifacts, name):
    d, witness = artifacts
    (d / name).write_bytes(b"tampered")
    assert not verify(d, witness)["ok"]


def test_witness_fails_closed(artifacts):
    d, witness = artifacts
    assert "silent_fallback_binary_unmodified" in verify(d, witness, dispatched="base.o")["failures"]
    unmodified = {**witness, "emitted_source_sha256": witness["baseline_source_sha256"],
                  "build_input_sha256": witness["baseline_source_sha256"]}
    assert "silent_fallback_source_unmodified" in verify(d, unmodified, "base.src")["failures"]
    assert not verify(d, witness, dispatched="absent.o")["ok"]
    assert not verify(d, {})["ok"]
    assert not verify(d, {**witness, "launch_argv": ["llama-bench", "-t", "4"]})["ok"]


def test_receipt_schema_and_hook_rejection():
    receipt = json.loads(gate.RECEIPT.read_text())
    assert receipt["task"] == gate.TASK
    assert receipt["permissive_bash_hook_policy"] == "REJECTED"
    assert receipt["permissive_bash_hook_reason"]
    assert receipt["shell_hooks_installed"] == 0
    assert receipt["blocking_rules_enabled"] == []
    assert receipt["dispatch_witness_selftest"]["status"] == "PASS"
    # receipt must be current with the code
    per_rule, overall = gate.score()
    assert receipt["rules"] == per_rule and receipt["overall"] == overall
    fresh = gate.build_receipt()
    assert set(receipt) == set(fresh)
    assert receipt["corpus"] == fresh["corpus"]
