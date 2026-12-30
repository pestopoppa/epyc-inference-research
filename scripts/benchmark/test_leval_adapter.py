"""Regression tests for document-to-question expansion in L-Eval."""

import json

import long_context_adapters as lca


def test_leval_expands_aligned_questions_before_sampling(tmp_path, monkeypatch):
    monkeypatch.setattr(lca, "EVAL_DIR", tmp_path)
    base = tmp_path / "leval"
    base.mkdir()
    context = "c" * 9990
    (base / "coursera.jsonl").write_text(json.dumps({
        "input": context,
        "instructions": ["Pick two.", "What is the final answer?"],
        "outputs": [["A", "C"], "B, D"],
    }))
    (base / "tpo.jsonl").write_text(json.dumps({
        "input": "Passage",
        "instructions": ["Unpaired?", "Missing answer?"],
        "outputs": ["A"],
    }))
    (base / "meeting_summ.jsonl").write_text(json.dumps({
        "instructions": "Summarize.",
        "output": "Summary",
    }))

    adapter = lca.LEvalAdapter()
    questions = adapter.extract_all()
    assert adapter.total_available == len(questions) == 3
    assert [q["id"] for q in questions] == [
        "leval_coursera_0_0", "leval_coursera_0_1", "leval_meeting_summ_2",
    ]
    first, second, summary = questions
    assert first["prompt"] == f"{context}\n\nPick two."
    assert json.loads(first["expected"]) == ["A", "C"]
    assert second["prompt"] == f"{context}\n\nWhat is the final answer?"
    assert second["expected"] == "B, D"
    assert (first["tier"], second["tier"]) == (1, 2)
    assert first["scoring_method"] == second["scoring_method"] == "exact_match"
    assert summary["expected"] == "Summary"
    assert summary["scoring_method"] == "llm_judge"
    assert adapter.dropped_by_reason == {"tpo:unaligned_questions_and_answers": 1}
    assert adapter.sample(2, seed=10) == lca.LEvalAdapter().sample(2, seed=10)
    assert {q["tier"] for q in adapter.sample(2, stratify=True)} == {1, 2}
