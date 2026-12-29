import argparse
import asyncio
import json

import pytest

from scripts.eval import run_md9_minddr_ab as runner


def args_for(**overrides):
    options = {
        "url": runner.DEFAULT_URL,
        "model": runner.DEFAULT_MODEL,
        "searxng_url": runner.DEFAULT_SEARXNG,
        "timeout": 300,
        "dry_run": True,
        "checkpoint": None,
    }
    return argparse.Namespace(**(options | overrides))


def test_load_sentinel():
    items = runner.load_sentinel()
    assert len({item["id"] for item in items}) == 20
    assert all(item["prompt"] and item["expected_contains"] for item in items)


def test_dry_run_real_graph(monkeypatch, capsys):
    original = runner.run_minddr
    calls = []

    async def track_graph(prompt, deps):
        calls.append(deps)
        return await original(prompt, deps)

    monkeypatch.setattr(runner, "run_minddr", track_graph)
    report = asyncio.run(runner.run(args_for()))
    assert report["schema"] == "epyc.eval.md9_minddr_ab.v1"
    assert len(calls) == 40
    for normal, rubric in zip(calls[::2], calls[1::2], strict=True):
        assert rubric.planning_prompt.startswith(runner.RUBRIC)
        assert rubric.report_prompt.startswith(runner.RUBRIC)
        assert normal.deep_search_prompt == rubric.deep_search_prompt
        assert not normal.planning_prompt.startswith(runner.RUBRIC)
    for arm, rows in report["results"].items():
        assert len(rows) == 20
        baseline = arm == "baseline"
        for row in rows:
            assert row["deep_research_mode"] == int(not baseline)
            assert row["tokens"] == (10 if baseline else 50)
            assert row["tool_calls"] == len(row["search_trajectory"]) == (0 if baseline else 3)
            assert row["all_matched"] is not baseline
            assert row["wall_s"] >= 0
            assert all(event["status_code"] == 200 and event["results"]
                       for event in row["search_trajectory"])
    assert capsys.readouterr().err.splitlines() == [
        f"MD-9 {index}/20 items complete" for index in (5, 10, 15, 20)
    ]


def test_score_literal_case_insensitive():
    assert runner.score("A [C++] answer", ["[c++]", "answer", "missing"]) == {
        "all_matched": False,
        "fraction_matched": 2 / 3,
    }
    assert runner.score("A [C++] answer", ["[c++]", "ANSWER"]) == {
        "all_matched": True,
        "fraction_matched": 1.0,
    }


@pytest.mark.parametrize(
    ("wins", "base_calls", "arm_calls", "passes"),
    [(1, 0, 0, True), (1, 0, 1, False), (1, 1, 2, True), (1, 1, 3, False), (0, 0, 0, False)],
)
def test_gate(wins, base_calls, arm_calls, passes):
    baseline = [{"id": i, "all_matched": False, "tool_calls": base_calls} for i in range(20)]
    treatment = [{"id": i, "all_matched": i < wins, "tool_calls": arm_calls} for i in range(20)]
    result = runner.compare(baseline, treatment[::-1])
    assert result["delta_pp"] == 5 * wins
    assert result["mcnemar"] == {"wins": wins, "losses": 0, "exact_p_value": 1.0}
    assert result["gate_pass"] is passes


def test_checkpoint_resume_after_interruption(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.jsonl"
    args = args_for(checkpoint=checkpoint)
    evaluate = runner.evaluate_arm
    first_key = None

    async def interrupt(item, arm, *rest):
        nonlocal first_key
        if first_key:
            raise TimeoutError("interrupted")
        first_key = arm, item["id"]
        return await evaluate(item, arm, *rest)

    monkeypatch.setattr(runner, "evaluate_arm", interrupt)
    with pytest.raises(TimeoutError, match="interrupted"):
        asyncio.run(runner.run(args))
    completed = checkpoint.read_bytes()
    first_result = json.loads(completed)["result"]
    with checkpoint.open("ab") as stream:
        stream.write(b'{"torn":')

    async def resume(item, arm, *rest):
        assert (arm, item["id"]) != first_key
        return await evaluate(item, arm, *rest)

    monkeypatch.setattr(runner, "evaluate_arm", resume)
    report = asyncio.run(runner.run(args))
    assert report["results"]["baseline"][0] == first_result
    persisted = checkpoint.read_bytes()
    assert persisted.startswith(completed + b'{"torn":\n')
    assert sum(len(rows) for rows in report["results"].values()) == 60

    async def unexpected(*_args):
        pytest.fail("A completed arm was rerun")

    monkeypatch.setattr(runner, "evaluate_arm", unexpected)
    assert asyncio.run(runner.run(args)) == report
    assert checkpoint.read_bytes() == persisted
