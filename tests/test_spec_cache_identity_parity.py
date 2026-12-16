import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/analysis/spec_cache_identity_parity.py"
spec = importlib.util.spec_from_file_location("spec_cache_identity_parity", PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize("fields,changed", [
    (("batch_len",), ("other", 1024, 1, "q8")),
    (("source_id",), ("source", 2048, 1, "q8")),
    (("source_id", "dim", "batch_len"), ("source", 1024, 1, "q4")),
    (("source_id", "dim", "quant_dtype"), ("source", 1024, 2, "q8")),
])
def test_incomplete_keys_collide(fields, changed):
    assert module.cache_trace(fields, [("source", 1024, 1, "q8"), changed])


def test_joint_key_distinguishes_all_fields():
    requests = [("source", 1024, 1, "q8"), ("other", 1024, 1, "q8"),
                ("source", 2048, 1, "q8"), ("source", 1024, 2, "q8"),
                ("source", 1024, 1, "q4"), ("source", 1024, 1, "q8")]
    assert not module.cache_trace(("source_id", "dim", "batch_len", "quant_dtype"), requests)


@pytest.mark.parametrize("drift,expected", [(None, []), ("logit", ["logits"]),
    ("state", ["logits", "recurrent", "kv"])])
def test_verify_parity_and_planted_drift(drift, expected):
    tokens = [0, -2, 4, 1, -3, 5, 2, 7]
    assert module.differences(module.run_sequence(tokens, 1), module.run_sequence(tokens, 4, drift)) == expected


def test_chunk_and_fresh_process_parity():
    tokens = list(range(33))
    assert not module.differences(module.run_sequence(tokens, 2), module.run_sequence(tokens, 32))
    first = module.fresh_result()
    assert not module.differences(first, module.fresh_result())
    assert module.differences(first, module.fresh_result("logit")) == ["logits"]


def test_corpus_has_individual_passing_verdicts():
    result = module.corpus()
    assert len(result["cases"]) == 9
    assert all(case["verdict"] == "pass" for case in result["cases"])
    assert result["verdict"] == "pass"
