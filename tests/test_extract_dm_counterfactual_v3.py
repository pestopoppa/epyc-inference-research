import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/colab_prep"))

import colab_dm_counterfactual_v3_lora as colab  # noqa: E402
import extract_dm_counterfactual_v3 as extraction  # noqa: E402


def observation_row(qid, role, correct, seconds, history=None, answer="candidate"):
    return {"elapsed_s": seconds, "answer": answer,
            "result": {"question_id": qid, "route": role, "correct": correct,
                       "details": {"role_history": history}}}


def test_specialist_rescues_rank_by_correctness_attribution_then_cost():
    qid = "test"
    coder, architect = "coder_escalation", "architect_general"
    fast = {qid: observation_row(qid, "worker_fast", False, 1)}
    frontdoor = {qid: observation_row(qid, "frontdoor", False, 2)}
    observations = [
        observation_row(qid, coder, False, 1, [coder]),
        observation_row(qid, coder, True, 9, ["frontdoor", coder]),
        observation_row(qid, coder, True, 7, ["frontdoor", coder]),
        observation_row(qid, coder, True, 7, ["frontdoor", coder], answer="older tie"),
        observation_row(qid, coder, True, 3, ["frontdoor", architect]),
        observation_row(qid, architect, True, 4, ["frontdoor", architect]),
        observation_row(qid, architect, True, 8, [architect]),
        observation_row(qid, architect, True, 6),
    ]
    outcomes, latest = extraction.get_role_rows(
        fast, frontdoor, [{qid: row} for row in observations], set(),
    )[qid]
    assert outcomes[coder] == extraction.Outcome(True, 7, "candidate", attribution="stack_escalated")
    assert outcomes[architect] == extraction.Outcome(
        True, 6, "candidate", attribution="stack_single_role",
    )
    assert latest.cost_s == 1


@pytest.mark.parametrize("completion", ["valid", "missing", "partial", "wrong_partition"])
def test_partitioned_sidecars_require_complete_batches(tmp_path, completion):
    path = tmp_path / "sidecar.jsonl"
    metadata = {"label": "T4:dev", "eval_batch_id": "batch"}
    requested = 2 if completion == "partial" else 1
    result = observation_row("q", "coder_escalation", True, 1)
    rows = [
        {**metadata, "row_type": "batch_start", "requested_n": requested},
        {**metadata, **result, "row_type": "question_result"},
    ]
    if completion != "missing":
        rows.append({**metadata, "row_type": "batch_complete", "complete": True,
                     "requested_n": requested, "completed_n": 1})
    if completion == "wrong_partition":
        rows[-1]["label"] = "T4:all"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    if completion == "valid":
        assert extraction.sidecar(path, 4)["q"]["result"] == result["result"]
    else:
        with pytest.raises(ValueError, match="Incomplete"):
            extraction.sidecar(path, 4)


@pytest.fixture
def release(tmp_path):
    ids = [f"q{i:03}" for i in range(179)]
    raw = "".join(json.dumps({"task_id": qid, "archetype": "synthetic"}) + "\n"
                  for qid in ids).encode()
    dataset, manifest = tmp_path / "release.jsonl", tmp_path / "manifest.json"
    dataset.write_bytes(raw)
    manifest.write_text(json.dumps({"jsonl_sha256": hashlib.sha256(raw).hexdigest(),
                                    "n_tasks": len(ids), "task_ids": ids}))
    index, holdout = extraction.load_t4(dataset, manifest)
    assert holdout == set(ids[::3])
    assert len(holdout) == 60
    return index, holdout


def test_exact_holdout_excluded_before_join_and_rejected_by_audit(release):
    index, holdout = release
    fast, frontdoor, stack = (
        {qid: observation_row(qid, role, True, 1) for qid in index}
        for role in ("worker_fast", "frontdoor", "coder_escalation")
    )
    assert extraction.get_role_rows(fast, frontdoor, [stack], holdout, allowed=index).keys() == (
        index.keys() - holdout
    )
    leaked = [{"metadata": {"question_id": qid}} for qid in holdout]
    with pytest.raises(ValueError, match="T4 holdout leak: 60 QIDs"):
        extraction.audit_splits({"train": [], "val": leaked}, holdout)
    with pytest.raises(ValueError, match="Train and val share QIDs"):
        extraction.audit_splits({"train": leaked, "val": leaked}, holdout)


@pytest.mark.parametrize("leak", [False, True])
def test_colab_dry_run_renders_every_row(tmp_path, release, monkeypatch, leak):
    index, holdout = release
    dev = sorted(index.keys() - holdout)
    outcomes = {
        "worker_fast": extraction.Outcome(False, 1),
        "frontdoor": extraction.Outcome(False, 2, "frontdoor answer", 10),
        "coder_escalation": extraction.Outcome(True, 3, "rescued answer", 20, "stack_escalated"),
        "architect_general": extraction.Outcome(False, 4, "specialist answer"),
    }
    summary = {"t4_holdout_qids": sorted(holdout), "t4_holdout_overlap": 0, "sha256": {}}
    expected = []
    for split, ids in (("train", dev[:1]), ("val", sorted(holdout) if leak else dev[1:2])):
        path = tmp_path / f"{extraction.PREFIX}_{split}.jsonl"
        rows = [{**row, "split": split} for qid in ids
                for row in extraction.build_examples(qid, 4, {"request": "Test"}, outcomes, 0.002)]
        expected.extend((row["edge"], row["features"], row["labels"]) for row in rows)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        summary["sha256"][path.name] = colab.cc.sha256_file(path)
    (tmp_path / "summary.json").write_text(json.dumps(summary))

    render = colab.transition.render_native_knowline_example
    rendered = []

    def track(edge, features, labels, *, questions):
        prefix, keys = render(edge, features, labels, questions=questions)
        assert "Test" in prefix
        assert len(keys) == len(colab.QUESTIONS[edge])
        assert all(key in "ABCD" and len(key) == 1 for _, key in keys)
        rendered.append((edge, features, labels))
        return prefix, keys

    monkeypatch.setattr(colab.transition, "render_native_knowline_example", track)
    out = tmp_path / "output"
    args = ["--dry-run", "--dataset-dir", str(tmp_path), "--out-dir", str(out),
            "--drive-ckpt-dir", str(tmp_path / "unused")]
    if leak:
        with pytest.raises(ValueError, match="T4 holdout leak: 60 QIDs"):
            colab.main(args)
        assert not out.exists()
    else:
        colab.main(args)
        assert rendered == expected
        plan = json.loads((out / "dm_lora_plan.json").read_text())
        assert (plan["epochs"], plan["max_steps"], plan["learning_rate"]) == (3, -1, 2e-4)
        assert plan["adapters"]["multitask"]["gguf"].endswith(
            "KnowLine-4B-Gen5.5-dm-counterfactual-v3-r16-f16.gguf",
        )
        assert summary["sha256"].items() <= plan["dataset_sha256"].items()
