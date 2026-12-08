"""Synthetic offline equivalents of UFH14-A4a replay and extra controls.

No retained wire, server, or external reference artifact is needed.
"""

import copy
import importlib.util
from pathlib import Path

import pytest

_SOURCE = Path(__file__).resolve().parents[1] / "scripts/harness/ds41_c95/proxy3.py"
_SPEC = importlib.util.spec_from_file_location("ds41_c95_proxy3_a4a", _SOURCE)
proxy3 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(proxy3)

PREFIX = "Task: preserve this exact opening.\n"
SUFFIX = "\nFinish with this exact ending."
MARKER = "…42 tokens truncated…"


def original():
    return {
        "id": "task-original",
        "type": "message",
        "role": "user",
        "status": "completed",
        "content": [{"type": "input_text", "text": PREFIX + "hidden material " * 40 + SUFFIX}],
    }


def candidate(parts=3):
    item = original()
    texts = [PREFIX, MARKER, SUFFIX] if parts == 3 else [PREFIX + MARKER + SUFFIX]
    item["content"] = [{"type": "input_text", "text": text} for text in texts]
    return item


def body(item):
    return {
        "prompt_cache_key": "offline-session",
        "instructions": "Stable instructions",
        "input": [
            {"type": "message", "role": "developer", "content": "Stable developer"},
            item,
        ],
        "tools": [{"type": "function", "name": "inspect", "parameters": {"type": "object"}}],
        "parallel_tool_calls": False,
    }


@pytest.mark.parametrize("parts", [1, 3])
def test_exact_restoration_match(parts):
    old, new = original(), candidate(parts)
    before = copy.deepcopy((old, new))
    assert proxy3._middle_truncated_task_match(old, new)
    assert (old, new) == before


# Covers the six replay mutations and all malformed/empty/metadata extra controls.
@pytest.mark.parametrize(
    "target,key,value",
    [
        (0, "text", "X" + PREFIX[1:]),
        (2, "text", SUFFIX[:-1] + "X"),
        (1, "detail", "changed"),
        (1, "text", "ordinary omitted text"),
        (None, "role", "assistant"),
        (0, "text", PREFIX + "…3 tokens truncated…"),
        (1, "text", "…0 tokens truncated…"),
        (1, "text", "…01 tokens truncated…"),
        (1, "text", "…2 token truncated…"),
        (1, "text", "…2 tokens truncated…\n"),
        (1, "text", "...2 tokens truncated..."),
        (1, "text", "extra…2 tokens truncated…"),
        (0, "text", ""),
        (2, "text", ""),
        (0, "text", None),
        (1, "text", 42),
        (2, "text", ["suffix"]),
        (2, "format", "plain"),
        (None, "status", "incomplete"),
        (None, "extra", True),
        (0, "type", "output_text"),
        (1, "type", "image"),
        (2, "type", "output_text"),
    ],
)
def test_tamper_refused_by_matcher_and_transform(target, key, value):
    bad = candidate()
    (bad if target is None else bad["content"][target])[key] = value
    assert not proxy3._middle_truncated_task_match(original(), bad)
    xf = proxy3.Transformer(pin_task=True)
    xf.transform(body(original()), "/v1/responses")
    wire = body(bad)
    restored, record = xf.transform(wire, "/v1/responses")
    assert restored == wire
    assert "task_pin" not in record


@pytest.mark.parametrize("parts", [1, 3])
@pytest.mark.parametrize("marker", ["…0 tokens truncated…", "…01 tokens truncated…", "bad"])
def test_invalid_marker_in_either_representation(parts, marker):
    new = candidate(parts)
    for part in new["content"]:
        part["text"] = part["text"].replace(MARKER, marker)
    assert not proxy3._middle_truncated_task_match(original(), new)


@pytest.mark.parametrize("content", [None, "text", {}, [], [None], [1, 2, 3], [{}, {}], [{}, {}, {}, {}]])
def test_invalid_content_shapes(content):
    new = candidate()
    new["content"] = content
    assert not proxy3._middle_truncated_task_match(original(), new)


@pytest.mark.parametrize("count", [2, 4])
def test_text_parts_wrong_count(count):
    new = candidate()
    new["content"] = [{"type": "input_text", "text": PREFIX + MARKER + SUFFIX}] * count
    assert not proxy3._middle_truncated_task_match(original(), new)


@pytest.mark.parametrize("old", [None, [], {}, {"content": []}, {"content": [{"type": "input_text", "text": None}]}])
def test_invalid_original(old):
    assert not proxy3._middle_truncated_task_match(old, candidate())


def test_equal_text_and_non_dict_candidate():
    assert not proxy3._middle_truncated_task_match(original(), original())
    assert not proxy3._middle_truncated_task_match(original(), None)


def test_part_metadata_must_match_every_part_including_ids():
    old, new = original(), candidate()
    old["content"][0].update(detail={"format": "plain"}, id="part-id")
    for part in new["content"]:
        part.update(detail={"format": "plain"}, id="part-id")
    assert proxy3._middle_truncated_task_match(old, new)
    for index in range(3):
        bad = copy.deepcopy(new)
        bad["content"][index]["id"] = "changed"
        assert not proxy3._middle_truncated_task_match(old, bad)


def test_volatile_item_id_ignored():
    new = candidate()
    new["id"] = "different-volatile-id"
    assert proxy3._middle_truncated_task_match(original(), new)
    xf = proxy3.Transformer(pin_task=True)
    xf.transform(body(original()), "/v1/responses")
    restored, record = xf.transform(body(new), "/v1/responses")
    assert restored["input"][1] == original()
    assert record["task_pin"]["mode"] == "restored-truncated"


def test_original_markers_depend_on_surviving_spans():
    old = original()
    old["content"][0]["text"] += " …3 tokens truncated…"
    assert not proxy3._middle_truncated_task_match(old, candidate())
    old["content"][0]["text"] = PREFIX + "hidden …3 tokens truncated… middle" + SUFFIX
    assert proxy3._middle_truncated_task_match(old, candidate())
    new = candidate()
    new["content"][0]["text"] += "…3 tokens truncated…"
    assert not proxy3._middle_truncated_task_match(old, new)


def test_surviving_spans_must_leave_an_actual_gap():
    old = original()
    old["content"][0]["text"] = PREFIX + SUFFIX
    assert not proxy3._middle_truncated_task_match(old, candidate())


@pytest.mark.parametrize("ambiguity", ["duplicate", "different_ids", "known_originals", "same_id_tamper"])
def test_ambiguity_refuses_without_wire_mutation(ambiguity):
    xf = proxy3.Transformer(pin_task=True)
    first = body(original())
    xf.transform(first, "/v1/responses")
    wire = body(candidate())
    if ambiguity == "known_originals":
        other = original()
        other["content"][0]["text"] = PREFIX + "different hidden material" + SUFFIX
        xf.session(first).last_tool_body["input"].append(other)
    else:
        other = candidate()
        if ambiguity == "different_ids":
            other["id"] = "another-id"
        elif ambiguity == "same_id_tamper":
            other["role"] = "assistant"
        wire["input"].append(other)
    before = copy.deepcopy(wire)
    restored, record = xf.transform(wire, "/v1/responses")
    assert restored == before == wire
    assert "task_pin" not in record


@pytest.mark.parametrize("parts", [1, 3])
@pytest.mark.parametrize("pin_task", [False, True])
def test_compaction_and_follow_on_wire_restoration(parts, pin_task):
    xf = proxy3.Transformer(keep_prefix=True, pin_task=pin_task)
    first = body(original())
    xf.transform(first, "/v1/responses")
    compact = body(candidate(parts))
    compact["tools"] = []
    compact["client_metadata"] = {"x-codex-turn-metadata": '{"request_kind":"compaction"}'}
    compact_before = copy.deepcopy(compact)
    restored, record = xf.transform(compact, "/v1/responses")
    assert compact == compact_before
    assert record["compaction"]["rewritten"] is pin_task
    if pin_task:
        assert restored["input"][1] == original()
        assert restored["tools"] == first["tools"]
        assert restored["tool_choice"] == "none"
        assert restored["parallel_tool_calls"] is False
        assert record["task_pin"]["mode"] == "restored-truncated"
        assert record["task_pin"]["chars_before"] == len(PREFIX + MARKER + SUFFIX)
        assert record["task_pin"]["chars_after"] == len(original()["content"][0]["text"])
    else:
        assert restored == compact
        assert "task_pin" not in record
    follow = body(candidate(parts))
    restored, record = xf.transform(follow, "/v1/responses")
    assert restored["input"][1] == (original() if pin_task else candidate(parts))
    assert ("task_pin" in record) is pin_task
    if pin_task:
        assert record["task_pin"]["mode"] == "restored-truncated"


def test_already_present_task_no_pin():
    xf = proxy3.Transformer(pin_task=True)
    xf.transform(body(original()), "/v1/responses")
    restored, record = xf.transform(body(original()), "/v1/responses")
    assert restored == body(original())
    assert "task_pin" not in record


@pytest.mark.parametrize("api", ["chat", "other"])
def test_non_responses_pin_pass_through(api):
    xf = proxy3.Transformer(pin_task=True)
    xf.transform(body(original()), "/v1/responses")
    wire = {"messages": [candidate()], "tools": [{}]} if api == "chat" else {"input": "plain"}
    restored, record = xf.transform(wire, "/v1/chat/completions")
    assert restored == wire
    assert "task_pin" not in record


def test_non_model_path_pass_through():
    xf = proxy3.Transformer(pin_task=True)
    wire = body(candidate())
    restored, record = xf.transform(wire, "/health")
    assert restored == wire
    assert record == {}
    assert xf.sessions == {}
