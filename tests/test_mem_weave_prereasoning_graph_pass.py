import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

from scripts.colab_prep import colab_mem_weave_prereasoning_graph_pass as graph


@pytest.mark.parametrize("size", [50, 64, 200])
def test_dataset_invariants(size):
    tasks = graph.build_dataset(3, size, seed=7)
    assert graph.validate_dataset(tasks) == graph.build_dataset(3, size, seed=7)
    assert tasks != graph.build_dataset(3, size, seed=8)
    for task in tasks:
        snippets = task["snippets"]
        assert size == len(snippets)
        by_id = {item["id"]: item["text"] for item in snippets}
        assert len(by_id) == size
        build, channel = task["answer"].split()
        assert sum("signed production release" in text and build in text
                   for text in by_id.values()) == 2
        assert any("draft, approval pending" in text for text in by_id.values())
        signed = next(text for text in by_id.values() if "signed routing amendment" in text)
        assert f"route to {channel}" in signed
        dependency = by_id[signed.rsplit(" requires ", 1)[1][:-1]]
        assert "do not route" in dependency
        superseded = by_id[dependency.rsplit(" supersedes ", 1)[1][:-1]]
        assert "initially routes to" in superseded
        assert superseded[:10] < dependency[:10]
        assert list(by_id.values()) != sorted(by_id.values())


@pytest.mark.parametrize("size", [49, 201])
def test_invalid_snippet_bounds(size):
    with pytest.raises(ValueError, match="50–200"):
        graph.build_dataset(1, size)
    tasks = graph.build_dataset(1, 200)
    tasks[0]["snippets"] = tasks[0]["snippets"][:size] if size < 50 else [
        *tasks[0]["snippets"], {"id": "extra", "text": "additional record"}
    ]
    with pytest.raises(ValueError, match="50–200"):
        graph.validate_dataset(tasks)


def test_validate_dataset_rejects_duplicate_ids():
    tasks = graph.build_dataset(1, 50)
    snippets = tasks[0]["snippets"]
    snippets[1]["id"] = snippets[0]["id"]
    with pytest.raises(ValueError, match="unique"):
        graph.validate_dataset(tasks)


def test_lexical_header_matches_identical_prompt_context():
    snippets = [
        {"id": "S001", "text": "2025-01-03 operations: route build 456 to amber. ref S002"},
        {"id": "S002", "text": "2025-01-01 operations: route build 456 to amber."},
        {"id": "S003", "text": "2025-01-04 operations: do not route build 456 to amber; supersedes S002"},
        {"id": "S004", "text": "2025-01-01 operations: route build 456 to amber."},
    ]
    header = graph.lexical_header(snippets)
    assert header == graph.lexical_header(snippets)
    assert "duplicate: S002>S004" in header
    assert "conflict:" in header and "S003" in header
    assert "earliest to latest: S002 S004 S001 S003" in header
    assert "S003 supersedes S002" in header
    assert "S001 ref S002" in header
    task = {"question": "Which channel?", "snippets": snippets}
    raw = graph.prompt_for(task, "")
    annotated = graph.prompt_for(task, header)
    assert annotated.split("Project records:")[1] == raw.split("Project records:")[1]
    assert header not in raw and header in annotated


def test_weave_graph_direction_cap_and_missing_pairs():
    snippets = [{"id": f"S{i:03d}"} for i in range(10)]
    same = np.full((10, 10), 0.9)
    order = np.full((10, 10), np.nan)
    stance = np.zeros((10, 10))
    same[2, 3] = 0.5
    order[2, 0] = 0.87
    stance[0, 1] = -0.8
    stance[2, 3] = 0.7
    lines = graph.serialize_weave_graph(snippets, same, order, stance).splitlines()
    assert len(lines[1].split()[1:]) == graph.EDGE_LIMIT
    assert lines[1].startswith("duplicate: S000>S001")
    assert lines[2:] == ["prerequisite/earlier: S002>S000", "conflict: S000>S001", "links: S002>S003"]
    with pytest.raises(ValueError, match="square"):
        graph.serialize_weave_graph(snippets, same[:3], order, stance)


def test_adapter_uses_one_fast_call_per_verb():
    class FakeWeave:
        def __init__(self):
            self.calls = []

        def same(self, texts, rule, *, mode):
            self.calls.append(("same", texts, rule, mode))
            return {"probs": np.array([[1.0, 0.1], [0.1, 1.0]])}

        def order(self, texts, rule, *, mode):
            self.calls.append(("order", texts, rule, mode))
            return {"matrix": [[0.5, 0.2], [0.8, 0.5]], "curl_ratio": 0.0}

        def stance(self, texts, rule, *, mode):
            self.calls.append(("stance", texts, rule, mode))
            return {"matrix": [[[1, 0, 0], [0.1, 0.8, 0.1]], [[0.1, 0.8, 0.1], [1, 0, 0]]]}

    backend = FakeWeave()
    snippets = [{"id": "a", "text": "x"}, {"id": "b", "text": "y"}]
    header = graph.weave_header(graph.WeaveAdapter(backend), snippets)
    assert "prerequisite/earlier: b>a" in header
    assert "conflict: a>b" in header
    assert backend.calls == [
        ("same", ["[a] x", "[b] y"], graph.RULE_SAME, "fast"),
        ("order", ["[a] x", "[b] y"], graph.RULE_ORDER, "fast"),
        ("stance", ["[a] x", "[b] y"], graph.RULE_STANCE, "fast"),
    ]


@pytest.mark.parametrize(("text", "answer", "spans"), [
    (" 456 amber ", "456 amber", []),
    ("<think>one two</think>\n456 amber", "456 amber", ["one two"]),
    ("one two</think>\n456 amber", "456 amber", ["one two"]),
    ("<think>budget exhausted", "", ["budget exhausted"]),
    ("<think>a</think><think>b</think>456 amber", "456 amber", ["a", "b"]),
    ("<think></think>456 amber", "456 amber", [""]),
])
def test_reasoning_parser(text, answer, spans):
    assert graph.parse_reasoning(text) == (answer, spans)


@pytest.mark.parametrize(("ids", "prefilled", "count"), [
    ([10, 4, 5, 11, 6], False, 2),
    ([4, 5, 11, 6], False, 2),
    ([4, 5], True, 2),
    ([10, 4, 5], False, 2),
    ([10, 11, 6], False, 0),
    ([6], False, 0),
])
def test_reasoning_token_counts(ids, prefilled, count):
    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert add_special_tokens is False
            return {"<think>": [10], "</think>": [11]}[text]

    assert graph.count_reasoning_tokens(ids, Tokenizer(), "", prefilled) == count


def test_paired_statistics():
    assert graph.paired_bootstrap([1] * 8, [0] * 8) == [1, 1]
    assert graph.paired_bootstrap([0, 1, 1], [0, 1, 1]) == [0, 0]
    assert graph.paired_bootstrap([1, 0], [0, 1]) == [-1, 1]
    assert graph.mcnemar_exact([1] * 6, [0] * 6) == {
        "weave_only_correct": 6, "baseline_only_correct": 0, "p_value": 0.03125,
    }
    assert graph.mcnemar_exact([1, 0, 1], [0, 1, 1])["p_value"] == 1
    assert graph.mcnemar_exact([1, 0], [1, 0])["p_value"] == 1
    assert graph.token_f1("amber amber", "456 AMBER") == 0.5
    with pytest.raises(ValueError, match="aligned"):
        graph.mcnemar_exact([1, 0], [1])
    with pytest.raises(ValueError, match="equally sized"):
        graph.paired_bootstrap([1, 0], [1])


def test_decision_requires_both_baselines():
    wins = {
        "exact_match": {"paired_bootstrap_ci95": [0.1, 0.7]},
        "mcnemar_exact": {"p_value": 0.01},
    }
    tiers = {"frontdoor": {"comparisons_weave_vs": dict.fromkeys(graph.ARMS[:2], wins)}}
    assert graph.decide(tiers, False)["verdict"] == "GO"
    assert graph.decide(tiers, True)["verdict"] == "DROP"
    tiers["frontdoor"]["comparisons_weave_vs"]["raw"] = {
        **wins, "mcnemar_exact": {"p_value": 0.02},
    }
    assert graph.decide(tiers, False)["verdict"] == "DROP"


@pytest.mark.parametrize("external_dataset", [False, True])
def test_dry_run_cli(tmp_path, external_dataset):
    output = tmp_path / "receipt"
    archive = tmp_path / "receipt.tar.gz"
    cli_args = ["--n-tasks", "3", "--n-snippets", "50"]
    if external_dataset:
        dataset = tmp_path / "dataset.json"
        dataset.write_text(json.dumps({"tasks": graph.build_dataset(3, 50)}))
        cli_args = ["--dataset", str(dataset)]
    subprocess.run(
        [sys.executable, str(Path(graph.__file__)), "--dry-run", *cli_args, "--batch-size", "2",
         "--out-dir", str(output), "--out-tar", str(archive)],
        env={**os.environ, "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True, capture_output=True, text=True,
    )
    receipt_bytes = (output / "eval_receipt.json").read_bytes()
    receipt = json.loads(receipt_bytes)
    manifest = f"{hashlib.sha256(receipt_bytes).hexdigest()}  eval_receipt.json\n"
    assert (output / "SHA256SUMS").read_text() == manifest
    with tarfile.open(fileobj=io.BytesIO(archive.read_bytes()), mode="r:gz") as tar:
        assert tar.getnames() == ["eval_receipt.json", "SHA256SUMS"]
        assert tar.extractfile("eval_receipt.json").read() == receipt_bytes
        assert tar.extractfile("SHA256SUMS").read().decode() == manifest
    assert receipt["bootstrap_resamples"] == 2000
    assert receipt["decision"]["verdict"] == "DROP"
    assert receipt["dry_run"] is True
    assert receipt["license_governance"] == graph.LICENSE
    assert set(receipt["snippet_counts"].values()) == {50}
    assert set(receipt["tiers"]) == {"worker_fast", "frontdoor"}
    for evaluation in receipt["tiers"].values():
        assert set(evaluation["arms"]) == set(graph.ARMS)
        for arm in graph.ARMS:
            rows = evaluation["paired_rows"][arm]
            assert [row["task_id"] for row in rows] == [f"heldout-{i:03d}" for i in (1, 2, 3)]
            for row in rows:
                assert row["reasoning_tokens"] > 0
                assert row["total_output_tokens"] > row["reasoning_tokens"]
                assert row["inference_seconds"] > 0
                assert row["preprocessing_seconds"] > 0
                assert row["e2e_seconds"] == row["preprocessing_seconds"] + row["inference_seconds"]
        for comparison in evaluation["comparisons_weave_vs"].values():
            assert comparison["exact_match"]["paired_bootstrap_ci95"] == [0, 0]
            assert comparison["mcnemar_exact"]["p_value"] == 1
