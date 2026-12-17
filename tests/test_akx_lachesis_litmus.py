import copy
import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/analysis/akx_lachesis_litmus_and_sentryward.py"
spec = importlib.util.spec_from_file_location("akx_litmus", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def receipt():
    return {
        "autonomous_search_loop_status": "HARD_HELD",
        "hyperloom_arms": {
            name: {"artifact_sha256": str(i) * 64, "configuration_sha256": str(i + 3) * 64,
                   "measurement_id": f"measurement-{i}"}
            for i, name in enumerate(m.ARMS, 1)
        },
        "lachesis": {"compiled_artifact_sha256": "a" * 64,
                     "theorem_or_model_revision": "revision-1",
                     "modified_vs_original_status": "modified", "numeric_domain": "fp32"},
    }


def test_valid_receipt():
    assert m.validate_receipt(receipt()) == []


@pytest.mark.parametrize("field", ["artifact_sha256", "configuration_sha256", "measurement_id"])
def test_aliased_arms_fail(field):
    r = receipt()
    r["hyperloom_arms"]["final_minus_kernel"][field] = r["hyperloom_arms"]["final"][field]
    assert any("alias" in e for e in m.validate_receipt(r))


@pytest.mark.parametrize("change", ["missing_arm", "extra_arm", "invalid_digest", "missing_id", "bad_arm", "unheld"])
def test_invalid_receipts(change):
    r = receipt()
    arms = r["hyperloom_arms"]
    if change == "missing_arm":
        del arms["stock"]
    elif change == "extra_arm":
        arms["other"] = {}
    elif change == "invalid_digest":
        arms["stock"]["artifact_sha256"] = "abc"
    elif change == "missing_id":
        del arms["stock"]["measurement_id"]
    elif change == "bad_arm":
        arms["stock"] = None
    else:
        r["autonomous_search_loop_status"] = "ACTIVE"
    assert m.validate_receipt(r)


@pytest.mark.parametrize("key", ["compiled_artifact_sha256", "theorem_or_model_revision",
                                  "modified_vs_original_status", "numeric_domain"])
def test_lachesis_required(key):
    r = receipt()
    r["lachesis"][key] = ""
    assert any(key in e for e in m.validate_receipt(r))


def test_lachesis_invalid_status():
    r = receipt()
    r["lachesis"]["modified_vs_original_status"] = "unknown"
    assert m.validate_receipt(r)


@pytest.mark.parametrize("kind", ["publication", "lds_reuse"])
def test_litmus_positive_and_each_event_is_required(kind):
    fixture = m.FIXTURES[kind]
    assert m.verify_litmus(kind, fixture)["status"] == "PASS"
    for thread, events in fixture.items():
        for index in range(len(events)):
            weakened = copy.deepcopy(fixture)
            weakened[thread].pop(index)
            assert m.verify_litmus(kind, weakened)["status"] == "FAIL"


def test_litmus_unknown_and_reordered():
    assert m.verify_litmus("unknown", {})["status"] == "UNSUPPORTED"
    fixture = copy.deepcopy(m.FIXTURES["publication"])
    fixture["producer"].reverse()
    assert m.verify_litmus("publication", fixture)["status"] == "FAIL"
    assert m.verify_litmus("publication", {})["status"] == "FAIL"


@pytest.mark.parametrize("concept,expected", [("async_copy_complete", "s_waitcnt"),
    ("shared_memory_complete", "s_waitcnt"), ("workgroup_barrier", "s_barrier"),
    ("issue_spacing", "issue_spacing")])
def test_adapter_mappings(concept, expected):
    result = m.adapt_event({"concept": concept, "cycles": 2}, "HARD_HELD")
    assert result["status"] == "MAPPED_ADVISORY"
    assert result["gfx90a_event"] == expected


def test_adapter_unsupported_and_guard():
    assert m.adapt_event({"concept": "cp.async.bulk"}, "HARD_HELD")["reason"] == "unmapped_ptx_construct"
    assert m.adapt_event({}, "HARD_HELD")["reason"] == "malformed_event"
    assert m.adapt_event({"concept": "issue_spacing", "cycles": True}, "HARD_HELD")["status"] == "UNSUPPORTED"
    assert m.adapt_event({"concept": "workgroup_barrier"}, "ACTIVE")["status"] == "REJECTED"


def test_report_negative_controls():
    report = m.make_report()
    assert report["autonomous_search_loop_status"] == "HARD_HELD"
    assert all(v["positive"]["status"] == "PASS" and v["weakened"]["status"] == "FAIL"
               for v in report["litmus"].values())
