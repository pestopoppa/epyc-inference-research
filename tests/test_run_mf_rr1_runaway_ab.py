import json
from argparse import Namespace

import httpx
import pytest

import run_mf_rr1_runaway_ab as runner


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def item(item_id="one", suite="aime25"):
    return {
        "id": item_id, "suite": suite, "prompt": "Compute 6 × 7.", "expected": "42",
        "scoring_method": "exact_match", "scoring_config": {"extract_patterns": [r"ANSWER:\s*(\d+)"]},
    }


def response(content="", reason="length", **message):
    return {
        "choices": [{"message": {"content": content, **message}, "finish_reason": reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 15},
    }


@pytest.mark.parametrize(
    ("arm", "primary", "expected_retry"),
    [
        ("A", response(reasoning_content="unfinished thought"), False),
        ("B", response(reasoning_content="I might CALL(tool) next"), True),
        ("B", response('FINAL("42")'), False),
        ("B", response(tool_calls=[{"id": "tool"}]), False),
        ("B", response('CALL("tool")'), False),
        ("B", response("not finished", None), False),
        ("B", response("not finished", "max_tokens"), False),
    ],
)
def test_retry_contract(arm, primary, expected_retry):
    calls = []

    def send(payload):
        calls.append(payload)
        return primary if len(calls) == 1 else response('FINAL("42")', "stop")

    question = item()
    payload = runner.make_payload(question, "model", 512, 7)
    result = runner.trial(question, arm, payload, send)
    assert result["retry_triggered"] is expected_retry
    assert len(calls) == 1 + expected_retry
    assert "chat_template_kwargs" not in calls[0]
    assert result["completion_tokens"] == 15 * len(calls)
    if expected_retry:
        assert calls[1] == payload | {
            "chat_template_kwargs": {"enable_thinking": False}, "stop": ["\n```\n"],
            "messages": [{"role": "user", "content": question["prompt"] + runner.RETRY_SUFFIX}],
        }
        assert result["retry_rescued"] and result["correct"]
        assert result["primary_cutoff_without_code"] and not result["cutoff_without_code"]


@pytest.mark.parametrize("fails", [True, False])
def test_retry_is_one_shot_and_preserves_primary_on_error(fails):
    calls = []

    def send(payload):
        calls.append(payload)
        if fails and len(calls) == 2:
            raise httpx.ReadTimeout("fake")
        return response("unfinished thought")

    question = item()
    result = runner.trial(question, "B", runner.make_payload(question, "model", 512, 7), send)
    assert len(calls) == 2
    assert bool(result["retry_error"]) is fails
    assert result["completion_tokens"] == (None if fails else 30)
    assert result["cutoff_without_code"] and not result["retry_rescued"]


def test_census_handles_legacy_and_missing_output(tmp_path):
    base = tmp_path / "data/bep_sandbox"
    bad = {"raw_output": "unfinished thought", "finish_reason": "length"}
    write_jsonl(base / "valid/traces/task.jsonl", [
        bad,
        {"raw_output": "unfinished thought", "max_tokens": 16, "completion_tokens": 16},
        {"raw_output": "unfinished thought"},
        {"raw_output": 'FINAL("done")'},
        {"raw_output": "", "finish_reason": "length", "tool_calls": [{"id": "tool"}]},
    ])
    for run in ("INVALID-bad", "dryrun-stub"):
        write_jsonl(base / run / "traces/task.jsonl", [bad])
    write_jsonl(tmp_path / "logs/serving_calls/serving_calls.jsonl", [
        {"dispatched": True, "outcome": "ok", "result": {"completion_reason": "length"}},
        {"dispatched": True, "outcome": "ok", "result": {"completion_reason": "stop"}},
        {"dispatched": False, "result": {"completion_reason": "length"}},
    ])
    result = runner.census(tmp_path)
    assert (result["numerator"], result["denominator"], result["observed_turns"]) == (2, 5, 7)
    assert result["cutoff_without_code_rate"] == 0.4
    assert result["sources"]["serving_calls"]["cutoff_action_unknown"] == 1


def test_seeded_selection_is_independent_of_pool_order(tmp_path):
    path = tmp_path / "pool.jsonl"
    entries = [item(f"a{i}") for i in range(10)] + [
        item(f"cruxeval_output_{i}", "cruxeval") for i in range(10)
    ]
    write_jsonl(path, entries)
    first = runner.select_items(path, 8, 77)
    write_jsonl(path, reversed(entries))
    assert runner.select_items(path, 8, 77) == first
    assert sum(q["suite"] == "aime25" for q in first) == 4


def test_dry_run_resume_mcnemar_and_forbidden_endpoint(tmp_path, monkeypatch):
    pool = tmp_path / "pool.jsonl"
    write_jsonl(pool, [item()])
    monkeypatch.setattr(runner, "POOL", pool)
    args = Namespace(
        url="http://127.0.0.1:8074/v1/chat/completions", model="model",
        max_tokens=512, seed=7, timeout=1, n_items=1, dry_run=True,
        checkpoint=tmp_path / "checkpoint.jsonl",
    )
    dry = runner.evaluation(args)
    assert dry["planned_trials"] == 2 and not dry["trials"] and not args.checkpoint.exists()
    assert dry["accuracy_off"] is None
    args.dry_run = False
    with pytest.raises(ValueError, match="prohibited"):
        runner.evaluation(args)
    args.url = "http://127.0.0.1:1/v1/chat/completions"
    requests = []
    real_client = httpx.Client

    def fake_backend(request):
        payload = json.loads(request.content)
        requests.append(payload)
        reply = response('FINAL("42")', "stop") if "chat_template_kwargs" in payload else response()
        return httpx.Response(200, json=reply)

    def fake_client(**kwargs):
        return real_client(transport=httpx.MockTransport(fake_backend), **kwargs)

    monkeypatch.setattr(runner.httpx, "Client", fake_client)
    live = runner.evaluation(args)
    assert len(requests) == 3
    assert live["accuracy_off"] == 0 and live["accuracy_on"] == 1
    assert live["mcnemar"]["on_only_correct"] == 1
    assert live["mcnemar"]["exact_two_sided_p"] == 1
    checkpoint = args.checkpoint.read_bytes()
    assert runner.evaluation(args) == live
    assert len(requests) == 3 and args.checkpoint.read_bytes() == checkpoint
    args.seed = 8
    with pytest.raises(ValueError, match="different evaluation"):
        runner.evaluation(args)
