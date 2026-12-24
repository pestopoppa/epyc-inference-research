"""Zero-compute checks for the local BEAM judge and CJ-18b receipts."""

import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))

import judge_beam_run as jbr
import score_beam_run
from beam_scoring import (
    BEAM_ABILITIES,
    BEAMFoldError,
    JUDGE_IDENTITY_FIELDS,
    build_nugget_judge_prompt,
)
from test_judge_beam_run import _index, _payload


def test_local_cli_repoints_all_abilities_and_preserves_receipt(tmp_path, monkeypatch):
    index = _index(tmp_path)
    assert {p["scoring_config"]["ability"] for p in index.values()} == set(BEAM_ABILITIES)
    payload = _payload(index)
    payload["model_path"] = "/models/Qwen3.6-reader.gguf"
    for row in payload["results"]["beam"].values():
        row["provenance"] = {"context_mode": "full"}
    result = tmp_path / "reader.json"
    result.write_text(json.dumps(payload))
    judged = tmp_path / "judged.json"
    calls = []

    def post(url, *, json, timeout):
        calls.append((url, json, timeout))
        return httpx.Response(200, request=httpx.Request("POST", url),
                              json={"choices": [{"message": {"content": '{"score": 0.5}'}}]})

    monkeypatch.setattr(httpx, "post", post)
    model = "qwen-local-judge"
    url = "http://127.0.0.1:19091"
    argv = [str(result), "--out-json", str(judged), "--data-dir", str(tmp_path / "data"),
            "--judge-model", "Qwen3.6-Judge-Q8",
            "--model-name", model, "--model-url", f"{url}/v1/", "--timeout", "12"]
    assert jbr.main(argv) == 0

    expected = [(p["scoring_config"]["probing_question"], item)
                for _, p in sorted(index.items()) for item in p["scoring_config"]["nuggets"]]
    assert len(calls) == len(expected)
    for (target, request, timeout), (question, rubric) in zip(calls, expected, strict=True):
        assert target == f"{url}/v1/chat/completions"
        assert request["model"] == model
        assert timeout == 12
        content = request["messages"][0]["content"]
        assert f"QUESTION (what the user asked): {question}\n" in content
        assert f"RUBRIC CRITERION (what to check): {rubric}\n" in content

    calls.clear()
    assert jbr.main(argv) == 0
    with pytest.raises(BEAMFoldError, match="incompatible judge identity"):
        jbr.main([*argv, "--model-name", "gemma-other"])
    with pytest.raises(BEAMFoldError, match="incompatible judge identity"):
        jbr.main([*argv, "--model-url", "http://127.0.0.1:19092"])
    assert not calls

    receipt = tmp_path / "beam_run_receipt.json"
    receipt.write_text(json.dumps({"arm": "full"}))
    scored = tmp_path / "score" / "scored.json"
    monkeypatch.setattr(sys, "argv", ["score_beam_run", str(judged), "--out-json", str(scored)])
    assert score_beam_run.main() == 0
    artifacts = [json.loads(judged.read_text()), json.loads(scored.read_text())["summary"],
                 json.loads(scored.with_name(receipt.name).read_text())]
    for artifact in artifacts:
        assert {k: artifact[k] for k in JUDGE_IDENTITY_FIELDS} == {
            "judge_family": "qwen", "judge_model": "Qwen3.6-Judge-Q8", "judge_url": url,
        }
        affinity = artifact["judge_arm_affinity"]["full"]
        assert affinity["arm_family"] == "qwen"
        assert affinity["same_family_overlap"] is True
        assert affinity["judge_arm_capa"]["capa"] is None

    other_url = "http://127.0.0.1:19092"
    assert jbr.main([*argv, "--out-json", str(tmp_path / "other.json"),
                     "--model-url", other_url, "--model-name", "gemma-local",
                     "--judge-model", "Gemma-Judge-Q8"]) == 0
    assert len(calls) == len(expected)
    assert {(target, request["model"]) for target, request, _ in calls} == {
        (f"{other_url}/v1/chat/completions", "gemma-local"),
    }


def test_prompt_interpolates_question_and_rubric_literally():
    question = "What does <rubric_item> mean?"
    rubric = "Explains <llm_response> as a placeholder."
    prompt = build_nugget_judge_prompt(question, rubric, "Answer")
    assert f"QUESTION (what the user asked): {question}\n" in prompt
    assert f"RUBRIC CRITERION (what to check): {rubric}\n" in prompt


@pytest.mark.parametrize("question", [None, "", "  "])
def test_missing_question_is_unjudged_without_a_judge_call(question):
    index = {"q": {"id": "q", "scoring_config": {
        "ability": "summarization", "nuggets": ["rubric"], "probing_question": question,
    }}}

    def unexpected_call(_):
        pytest.fail("judge called with no probing question")

    payload = _payload(index)
    assert jbr.estimate_judge_calls(payload, index, {})["judge_calls"] == 0
    judged = jbr.judge_run(payload, index, judge_for=lambda _: unexpected_call)
    assert judged["records"] == []
    assert judged["unjudged"][0]["reason"] == "invalid_scoring_config"
