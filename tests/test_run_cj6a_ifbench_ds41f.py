import io
import json
from unittest.mock import Mock, patch

import pytest

import run_cj6a_ifbench_ds41f as runner


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture(scope="module")
def corpus():
    return runner.ifbench_fixture.load_corpus(runner.CORPUS)


def test_pinned_corpus_and_tamper_rejection(corpus, tmp_path):
    raw = runner.CORPUS.read_bytes()
    assert runner.ifbench_fixture.digest(raw) == (
        "d2ada7da94a38cfe406351614c4e686846ed2da6d1b339db95fa5ead19554a4a"
    )
    assert len(corpus) == 300
    assert sum(len(row["instruction_id_list"]) for row in corpus) == 344
    assert len({item for row in corpus for item in row["instruction_id_list"]}) == 58
    tampered = tmp_path / "tampered.jsonl"
    tampered.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="pinned official commit"):
        runner.ifbench_fixture.load_corpus(tampered)


def test_request_payload():
    body = b'{"choices":[{"message":{"content":"answer"}}]}'
    with patch.object(runner, "urlopen", return_value=io.BytesIO(body)) as send:
        assert runner.request_response("http://mock.invalid/chat", "DS41F-1214",
                                       "exact prompt\n", 300) == "answer"
    (request,), kwargs = send.call_args
    assert request.full_url == "http://mock.invalid/chat"
    assert request.get_method() == "POST"
    assert request.get_header("Content-type") == "application/json"
    assert kwargs == {"timeout": 300}
    assert json.loads(request.data) == {
        "model": "DS41F-1214", "messages": [{"role": "user", "content": "exact prompt\n"}],
        "temperature": 0.0, "seed": 20261031, "max_tokens": 4096,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def test_checkpoint_crash_and_resume(corpus, tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.jsonl"
    args = ["--checkpoint", str(checkpoint), "--out", str(tmp_path / "receipt.json"),
            "--url", "http://mock.invalid/chat", "--limit", "3", "--concurrency", "1"]
    complete = Mock(side_effect=["first"])
    monkeypatch.setattr(runner, "request_response", complete)
    first_trial = [*args, "--limit", "1"]
    assert runner.main(first_trial) == 0
    complete.side_effect = [KeyboardInterrupt(), KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        runner.main(args)
    rows = read_jsonl(checkpoint)
    assert [(row["key"], row["response"]) for row in rows] == [(str(corpus[0]["key"]), "first")]
    original = checkpoint.read_bytes()
    checkpoint.write_bytes(original + b'{"key":')
    torn = checkpoint.read_bytes()

    complete.reset_mock(side_effect=True)
    complete.side_effect = ["second", "third"]
    assert runner.main(args) == 0
    assert [call.args[2] for call in complete.call_args_list] == [
        corpus[1]["prompt"], corpus[2]["prompt"],
    ]
    assert checkpoint.read_bytes().startswith(torn)
    finished = checkpoint.read_bytes()
    complete.reset_mock(side_effect=True)
    assert runner.main(args) == 0
    complete.assert_not_called()
    assert checkpoint.read_bytes() == finished


def test_dry_run_receipt_and_progress(corpus, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "request_response", Mock(side_effect=AssertionError))
    receipt_path = tmp_path / "mock.json"
    assert runner.main(["--dry-run", "--limit", "11", "--out", str(receipt_path)]) == 0
    receipt = json.loads(receipt_path.read_text())
    assert receipt["schema"] == "epyc.benchmarks.cj6a_ifbench_ds41f.v1"
    assert receipt["generation"]["dry_run"] is True
    assert (receipt["captured"], receipt["errors"], receipt["scores"]) == (11, 0, None)
    stderr = capsys.readouterr().err
    assert "10/11 elapsed_s=" in stderr
    assert "11/11 elapsed_s=" in stderr
    assert stderr.count("errors=0") == 2

    assert runner.main(["--dry-run", "--score-mock", "--limit", "3",
                        "--out", str(receipt_path)]) == 0
    receipt = json.loads(receipt_path.read_text())
    assert receipt["scored_prompts"] == 3
    assert set(receipt["scores"]) == {
        "prompt_strict", "instruction_strict", "prompt_loose", "instruction_loose",
    }
    assert all(0 <= score <= 1 for score in receipt["scores"].values())
    assert read_jsonl(tmp_path / "mock.responses.jsonl") == [
        {"prompt": row["prompt"], "response": f"IFBench mock response for key {row['key']}."}
        for row in corpus[:3]
    ]


def test_full_exact_join(corpus, tmp_path, monkeypatch):
    run_eval = Mock()
    run_eval.return_value.stdout = (
        "/tmp/mock-eval_results_strict.jsonl Accuracy Scores:\n"
        "prompt-level: 0.25\ninstruction-level: 0.5\n"
        "/tmp/mock-eval_results_loose.jsonl Accuracy Scores:\n"
        "prompt-level: 0.75\ninstruction-level: 1.0\n"
    )
    monkeypatch.setattr(runner.subprocess, "run", run_eval)
    out = tmp_path / "full.json"
    assert runner.main(["--dry-run", "--out", str(out)]) == 0
    assert read_jsonl(tmp_path / "full.responses.jsonl") == [
        {"prompt": row["prompt"], "response": f"IFBench mock response for key {row['key']}."}
        for row in corpus
    ]
    command = run_eval.call_args.args[0]
    assert command[command.index("--input_data") + 1] == str(runner.CORPUS)
    assert run_eval.call_args.kwargs["env"]["NLTK_DATA"] == str(runner.NLTK_DATA)
    assert json.loads(out.read_text())["scores"] == {
        "prompt_strict": 0.25, "instruction_strict": 0.5,
        "prompt_loose": 0.75, "instruction_loose": 1.0,
    }


@pytest.mark.parametrize("change", ["normalized", "missing", "duplicate", "extra"])
def test_join_rejects_prompt_mismatch(corpus, change):
    responses = [{"prompt": row["prompt"], "response": ""} for row in reversed(corpus)]
    if change == "normalized":
        responses[0]["prompt"] += "\n"
    elif change == "missing":
        responses.pop()
    elif change == "duplicate":
        responses[-1] = responses[0]
    else:
        responses.append({"prompt": "not a corpus prompt", "response": ""})
    with pytest.raises(ValueError, match="equal corpus exactly"):
        runner.ifbench_fixture.exact_response_join(corpus, responses)
