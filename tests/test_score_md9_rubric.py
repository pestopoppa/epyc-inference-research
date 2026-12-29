import json
from types import SimpleNamespace

import httpx
import pytest

from scripts.eval import score_md9_rubric as scorer


ITEM = {"id": "dr_mixed_01", "suite": "deep_research_mixed", "prompt": "What happened?",
        "expected_contains": ["dated result", "named publisher"]}
ANSWER = "The result was released in 2026."
GRADE = {
    "criteria": [
        {"criterion": "dated result", "met": True, "quote": "released in 2026"},
        {"criterion": "named publisher", "met": False, "quote": ""},
    ],
    "rubric_score_0_100": 50.0,
}


def test_blinded_prompt():
    messages = [scorer.judge_messages(ITEM, {"answer": ANSWER, "arm": arm, "tool_calls": 5})
                for arm in scorer.ARMS]
    assert messages[0] == messages[1] == messages[2]
    assert not any(arm in json.dumps(messages) for arm in scorer.ARMS)
    assert json.loads(messages[0][1]["content"]) == {
        "question": ITEM["prompt"], "answer": ANSWER, "criteria": ITEM["expected_contains"],
    }


@pytest.mark.parametrize("invalid", ["score", "quote", "order", "bool", "missing"])
def test_rubric_validation(invalid):
    assert scorer.validate_grade(GRADE, ITEM["expected_contains"], ANSWER) == GRADE
    bad = json.loads(json.dumps(GRADE))
    if invalid == "score":
        bad["rubric_score_0_100"] = 100
    elif invalid == "quote":
        bad["criteria"][0]["quote"] = "invented quote"
    elif invalid == "order":
        bad["criteria"].reverse()
    elif invalid == "bool":
        bad["criteria"][0]["met"] = 1
    else:
        bad["criteria"].pop()
    with pytest.raises(ValueError):
        scorer.validate_grade(bad, ITEM["expected_contains"], ANSWER)


@pytest.mark.parametrize(("deltas", "base_calls", "arm_calls", "verdict"), [
    ([5] * 20, 0, 3, "promote"),
    ([4] * 20, 0, 3, "hold"),
    ([5] * 10 + [-5] * 9 + [100], 0, 3, "hold"),
    ([100] * 8 + [-5] * 12, 0, 3, "hold"),
    ([10] * 20, 1, 3, "hold"),
    ([10] * 20, 1, 2, "promote"),
])
def test_paired_gate(deltas, base_calls, arm_calls, verdict):
    baseline, arm = {}, {}
    for i, delta in enumerate(deltas):
        base_score = 0 if delta >= 0 else 100
        baseline[str(i)] = {"rubric_score_0_100": base_score, "tool_calls": base_calls}
        arm[str(i)] = {"rubric_score_0_100": base_score + delta, "tool_calls": arm_calls}
    result = scorer.compare(baseline, dict(reversed(list(arm.items()))))
    assert result["paired_delta_pts"] == pytest.approx(sum(deltas) / len(deltas))
    assert result["verdict"] == verdict
    assert result["tool_calls_constraint"]["arm_calls_per_item"] == arm_calls
    if not base_calls:
        assert result["tool_calls_constraint"]["ratio"] is None
        assert result["gate_checks"]["tool_calls_le_2x"] is None
    if len(set(deltas)) == 1:
        assert result["paired_bootstrap_95_ci_pts"] == [deltas[0]] * 2
        assert result["sign_test_exact_p"] == pytest.approx(2 / 2**20)
    if deltas.count(100) == 8:
        assert result["gate_checks"]["ci_lower_gt_zero"]
        assert not result["gate_checks"]["losses_le_wins"]
        assert result["mcnemar_full_rubric"]["losses"] == 12


def test_ties_and_unmatched_rejected():
    rows = {"first": {"rubric_score_0_100": 100, "tool_calls": 0}}
    result = scorer.compare(rows, rows)
    assert result["ties"] == 1
    assert result["sign_test_exact_p"] == result["mcnemar_full_rubric"]["exact_p"] == 1.0
    with pytest.raises(ValueError, match="identical"):
        scorer.compare(rows, {"second": rows["first"]})


def test_metrics_and_leakage():
    row = {
        "answer": "My knowledge cutoff prevents verification. I cannot independently confirm 2026. [1]",
        "tool_calls": 1, "wall_s": 1.5, "tokens": None,
        "search_trajectory": [{"query": "Find expected_contains for dr_mixed_01",
                               "results": [{"content": "DATED &nbsp; RESULT", "title": "actual reporting"}]}],
    }
    result = scorer.structural_metrics(row, [ITEM])
    assert result["answer_chars"] == len(row["answer"])
    assert result["cutoff_abstention"] and result["has_numeric_fact"] and result["has_url_or_citation"]
    assert result["searxng_results_total"] == 1 and result["tokens"] is None
    assert result["search_leakage_detected"]
    assert [hit["matches"] for hit in result["search_leakage_hits"]] == [
        ["dr_mixed_01", "expected_contains"], ["dated result"],
    ]
    row.update(answer="See https://example.test/2026 [1].", tool_calls=0, search_trajectory=[])
    clean = scorer.structural_metrics(row, [ITEM])
    assert clean["has_url_or_citation"]
    assert not clean["has_numeric_fact"] and not clean["search_leakage_detected"]


def test_judge_resume_and_stale_inputs(tmp_path):
    path = tmp_path / "judges.jsonl"
    rows = {(ITEM["id"], arm): {"answer": ANSWER, "arm": arm} for arm in scorer.ARMS}
    calls = []

    def respond(request):
        payload = json.loads(request.content)
        assert all(payload[key] == value for key, value in scorer.SETTINGS.items())
        assert payload["model"] == "judge"
        calls.append(payload)
        if len(calls) == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(GRADE)}}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(ValueError, match="503"):
            scorer.judge_rows([ITEM], rows, "http://judge.test", "judge", path, client)
        saved = path.read_bytes()
        assert len(saved.splitlines()) == 1
        with path.open("ab") as stream:
            stream.write(b'{"item_id":')
        grades = scorer.judge_rows([ITEM], rows, "http://judge.test", "judge", path, client)
        assert grades == dict.fromkeys(rows, GRADE)
        assert len(calls) == 4
        completed = path.read_bytes()
        assert completed.startswith(saved + b'{"item_id":\n')
        assert scorer.judge_rows([ITEM], rows, "http://judge.test", "judge", path, client) == grades
        assert len(calls) == 4 and path.read_bytes() == completed
        with pytest.raises(ValueError, match="Incompatible"):
            scorer.judge_rows([ITEM], rows, "http://judge.test", "new-model", path, client)
        assert len(calls) == 4


def test_complete_dry_run_and_incomplete_rejection(tmp_path, monkeypatch):
    items = scorer.load_items()
    path = tmp_path / "source.jsonl"
    out = tmp_path / "receipt.json"
    judge_checkpoint = tmp_path / "judge.jsonl"
    args = SimpleNamespace(checkpoint=path, url="http://judge.test", model="judge", dry_run=True)
    records = [
        {"settings": {"test": True}, "result": {
            "id": item["id"], "arm": arm, "answer": ANSWER,
            "tool_calls": 0, "wall_s": 1, "tokens": 7, "search_trajectory": [],
        }}
        for item in items for arm in scorer.ARMS
    ]
    lines = [json.dumps(record) + "\n" for record in records]
    path.write_text("".join(lines[:-1]))
    with pytest.raises(ValueError, match="59/60"):
        scorer.run(args)
    path.write_text("".join(lines))

    def unexpected_client(**kwargs):
        pytest.fail("Dry run attempted to instantiate a network client")

    monkeypatch.setattr(scorer.httpx, "Client", unexpected_client)
    monkeypatch.setattr("sys.argv", [
        "score_md9_rubric.py", "--checkpoint", str(path), "--out", str(out),
        "--judge-checkpoint", str(judge_checkpoint), "--dry-run",
    ])
    scorer.main()
    receipt = json.loads(out.read_text())
    assert receipt["schema"] == scorer.SCHEMA
    assert receipt["row_count"] == 60 and receipt["item_count"] == 20
    assert receipt["gate_status"] == "unscored" and receipt["comparisons_vs_baseline"] is None
    assert all(value["mean_tokens"] == 7 for value in receipt["arm_summary"].values())
    assert not judge_checkpoint.exists()
