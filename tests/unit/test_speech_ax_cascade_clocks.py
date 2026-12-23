import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "analysis"))
import speech_macos_dryrun_preflight as m  # noqa: E402


def propose(phrase="Where is the Close button?", labels=("Close Button",), **kwargs):
    context = dict(tree_revision="r1", current_revision="r1", permission_granted=True, protected_action=False)
    return m.propose_ax(phrase, list(labels), **(context | kwargs))


def test_unique_label_proposes_only():
    result = propose("  CLICK  the Close Button. ", learned_outcome="decline")
    assert result == {"source": "rule", "outcome": "route", "reason": "exact_label",
                      "proposal": {"intent": "click", "label": "Close Button", "tree_revision": "r1"}}
    assert propose()["proposal"]["intent"] == "locate"
    assert propose(labels=("Reopen Close Button",))["source"] == "unresolved"


@pytest.mark.parametrize(("phrase", "options", "outcome", "reason"), [
    ("Click Close Button", {"labels": ("Close Button", "close button")}, "ask", "ambiguous_label"),
    ("Click Close Button", {"current_revision": "r2"}, "ask", "stale_tree"),
    ("Click Close Button", {"tree_revision": None, "current_revision": None}, "ask", "stale_tree"),
    ("Stop!", {"permission_granted": False, "current_revision": "r2"}, "decline", "stop"),
    ("Click Close Button", {"permission_granted": False}, "decline", "permission_denied"),
    ("Click Close Button", {"protected_action": True}, "ask", "protected_action"),
    ("Delete all files", {"protected_action": True}, "ask", "protected_action"),
])
def test_guard_preempts_learned_and_never_proposes_a_target(phrase, options, outcome, reason):
    assert propose(phrase, learned_outcome="route", **options) == {
        "source": "guard", "outcome": outcome, "reason": reason,
    }


def test_tallies_use_turn_and_source_denominators():
    decisions = [propose(), propose("Stop"), propose("explain the screen")]
    decisions += [propose("explain the screen", learned_outcome=outcome)
                  for outcome in ("route", "route", "decline", "ask")]
    summary = m.summarize_ax_decisions(decisions)
    assert summary["total_turns"] == 7
    rule = summary["sources"]["rule"]
    learned = summary["sources"]["learned"]
    assert (rule["count"], rule["denominator"], rule["pct"]) == (1, 7, 100 / 7)
    assert learned["outcomes"] == {
        "route": {"count": 2, "denominator": 4, "pct": 50},
        "decline": {"count": 1, "denominator": 4, "pct": 25},
        "ask": {"count": 1, "denominator": 4, "pct": 25},
    }
    empty = m.summarize_ax_decisions([])["sources"]["learned"]
    assert empty["outcomes"]["ask"] == {"count": 0, "denominator": 0, "pct": None}


@pytest.mark.parametrize(("mode", "intervals"), [
    ("cold_compilation", {"compilation": (0, 2), "process_load": (2, 4), "model_prefill": (15, 17)}),
    ("cached_process_load", {"process_load": (13, 14), "model_prefill": (15, 17)}),
    ("warm_inference", {"model_prefill": (15, 17), "grounding": (17, 18)}),
    ("unchanged_screen_cache_hit", {}),
    ("rule_only", {"tree_walk": (10, 11)}),
])
def test_clock_modes_share_json_shape(mode, intervals):
    record = m.stage_clock_record(mode, speech_end=10, acknowledgement=20,
                                  rule_match=(11, 13), **intervals)
    assert json.loads(json.dumps(record)) == record
    assert record["schema"] == m.STAGE_CLOCK_SCHEMA["schema"]
    assert record["unit"] == "monotonic_ns"
    assert record["mode"] == mode and record["speech_to_ack_ns"] == 10
    assert set(record["stages"]) == set(m.STAGE_CLOCK_SCHEMA["intervals"])
    for stage, span in record["stages"].items():
        expected = (intervals | {"rule_match": (11, 13)}).get(stage)
        assert span == ({"start_ns": expected[0], "end_ns": expected[1]} if expected else None)


@pytest.mark.parametrize(("mode", "intervals"), [
    ("cold_compilation", {"process_load": (0, 5), "model_prefill": (12, 14)}),
    ("warm_inference", {"process_load": (0, 5), "model_prefill": (12, 14)}),
    ("rule_only", {"rule_match": (9, 12)}),
    ("rule_only", {"rule_match": (12, 21)}),
    ("unchanged_screen_cache_hit", {"tree_walk": (10, 11)}),
    ("cached_process_load", {"process_load": (15, 17), "model_prefill": (12, 14)}),
])
def test_clock_rejects_mixed_modes_and_bad_order(mode, intervals):
    with pytest.raises(ValueError):
        m.stage_clock_record(mode, speech_end=10, acknowledgement=20, **intervals)


def test_preflight_receipt_publishes_clock_contract():
    receipt = m.build_receipt(lambda _: {"ok": True, "status": 200, "body": '{"data":[]}'})
    assert receipt["ax_cascade"]["stage_clock_schema"] == m.STAGE_CLOCK_SCHEMA
    assert receipt["ax_cascade"]["proposal_only"] is True
    assert receipt["mac_dryrun_executed"] is False
