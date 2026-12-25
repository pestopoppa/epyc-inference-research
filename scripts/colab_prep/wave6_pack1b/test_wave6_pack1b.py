import json
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

import remote_wave6_pack1b as remote
import run_wave6_pack1b as runner


@pytest.fixture
def work(tmp_path, monkeypatch):
    for name, body in runner.load_bundle(runner.BUNDLE).items():
        (tmp_path / name).write_bytes(body)
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


class FakeClient:
    def __init__(self, model):
        self.model = model

    def complete(self, prompt, cap, grammar=None):
        if grammar == remote.NUGGET_GRAMMAR:
            text = '{"score":0.5,"reason":"Partially supported"}'
        elif grammar == remote.AUDIT_GRAMMAR:
            text = '{"claims":2,"unsupported":1}'
        elif prompt.startswith("Extract only"):
            text = "[T0001] budget tracking\n[T9999] fabricated evidence"
        else:
            text = "Budget tracking [T0001]."
        return {"text": text, "seconds": 1, "finish_reason": "stop",
                "usage": {"prompt_tokens": 25, "completion_tokens": 10}}

    def tokens(self, text):
        return len(text.split())


def test_dry_run_and_bundle_integrity():
    result = subprocess.run([sys.executable, "-B", str(runner.ROOT / "run_wave6_pack1b.py"),
                             "--dry-run"], check=True, capture_output=True, text=True)
    stats = json.loads(result.stdout)
    assert stats["box_order"] == ["CJ-17", "UTM-V4", "M-12a"]
    assert stats["cj17_answers"] == 120
    assert stats["utm_v4_questions"] == 60
    assert stats["utm_v4_trials"] == 360
    assert stats["m12a_pairs"] == 686
    files = runner.load_bundle(runner.BUNDLE)
    assert files["remote_wave6_pack1b.py"] == Path(remote.__file__).read_bytes()
    assert files["run_wave6_pack1b.py"] == Path(runner.__file__).read_bytes()
    assert stats["tulving_jsonl_bytes"] < 2_000_000
    with pytest.raises(ValueError, match="digest"):
        runner.verify_files(files | {"cj17.jsonl": files["cj17.jsonl"] + b"\n"})


def test_cj_parser_and_affinity(work):
    rows = runner.read_rows(work / "cj17.jsonl")
    qwen, calls = remote.judge_nuggets(FakeClient(remote.QWEN), rows[0], rows[0]["answer"])
    assert qwen == [0.5] * len(rows[0]["gemma"]) == [0.5] * len(calls)
    metrics = remote.agreement_with_ci([
        {"id": "p1", "qwen": [1, 0.5], "gemma": [1, 0]},
        {"id": "p2", "qwen": [0, 1], "gemma": [0, 1]},
    ], resamples=30)
    assert metrics["exact_criterion_agreement"] == .75
    assert metrics["exact_answer_agreement"] == .5
    assert metrics["cohen_kappa"] == pytest.approx(.6)
    assert metrics["capa"] is None
    assert metrics["bootstrap_question_clusters"] == 2


def test_cj_run_and_resume(work, monkeypatch):
    reference = remote.agreement_with_ci
    monkeypatch.setattr(remote, "agreement_with_ci", lambda rows: reference(rows, resamples=5))
    cp = remote.Checkpoint(work / "cj_checkpoint.jsonl", {})
    remote.run_cj(work, work, FakeClient(remote.QWEN), cp)
    remote.run_cj(work, work, None, cp)
    result = json.loads((work / "cj17_summary.json").read_text())
    assert result["overall"]["answers"] == 120
    assert result["overall"]["bootstrap_question_clusters"] == 40
    assert "same Qwen model" in result["caveat"]


def test_utm_audit_and_citations():
    assert remote.parse_audit('{"claims":3,"unsupported":1}')["unsupported"] == 1
    for invalid in ('{"claims":1,"unsupported":2}', '{"claims":true,"unsupported":0}', '[]'):
        with pytest.raises(ValueError):
            remote.parse_audit(invalid)
    raw = [{"id": "T0001", "role": "user", "text": "first second third fourth fifth"}]
    selected = remote.budget_evidence(raw, 4, FakeClient(remote.QWEN).tokens)
    assert selected[0]["text"].strip() == "first second"
    assert remote.retain_cited_evidence("[T9999] bad\n[T0001] good", {"T0001"}, 4,
                                        FakeClient(remote.QWEN).tokens) == "[T0001] good"
    assert remote.citation_metrics("[T0001] [T0001] [T0002]", raw, "[T0001]") == {
        "citations": 2, "recoverable_citations": 1, "reader_visible_citations": 1}


def test_utm_trials_and_separate_family_judge(work):
    rows = runner.read_rows(work / "utm_v4.jsonl")
    turns = runner.read_rows(work / "beam_turns.jsonl")
    sample = [next(row for row in rows if row["ability"] == ability) | {"conversation": "tiny"}
              for ability in runner.CORE]
    fake_turns = [{"conversation": "tiny", "turns": [
        {"id": "T0001", "role": "user", "text": "Budget tracking."}]}]
    assert len(turns) > 12
    (work / "utm_v4.jsonl").write_bytes(runner.jsonl(sample))
    (work / "beam_turns.jsonl").write_bytes(runner.jsonl(fake_turns))
    candidates = remote.Checkpoint(work / "candidates.jsonl", {})
    judged = remote.Checkpoint(work / "judged.jsonl", {})
    remote.run_utm_candidates(work, FakeClient(remote.QWEN), candidates)
    remote.run_utm_candidates(work, None, candidates)
    assert len(candidates.done) == 30
    with pytest.raises(ValueError, match="separate-family"):
        remote.run_utm_judge(work, FakeClient(remote.QWEN), candidates, judged)
    remote.run_utm_judge(work, FakeClient(remote.GEMMA), candidates, judged)
    result = json.loads((work / "utm_v4_summary.json").read_text())
    for cell in result["cells"].values():
        assert cell["no_distiller"]["citation_recoverability"] == 1
        assert cell["distiller"]["unsupported_claim_rate"] == .5
        assert cell["distiller"]["quality"] == .5
        assert cell["distiller"]["mean_completion_tokens"] == 20
        assert cell["distiller"]["mean_seconds"] == 2


def test_tulving_parser_and_scorer(work):
    from score_tulving_run import chronological_tau_detail
    from tulving_episodic_adapter import TulvingEpisodicAdapter

    header, *rows = runner.read_rows(work / "tulving_200ch.jsonl")
    item = next(row for row in rows if row["hits"])
    assert remote.tulving_prompt(item, header, "none") == item["prompt"]
    assert remote.tulving_prompt(item, header, "retrieved").startswith("Retrieved book excerpts:\nChapter ")
    prompt = {"metadata": {"ground_truth_items": ["Paris", "Rome", "Cairo"]}}
    assert TulvingEpisodicAdapter.compute_f1_for_result("- Paris\n- Rome\n- Cairo", prompt)["f1"] == 1
    assert chronological_tau_detail("- Paris\n- Rome", prompt)["tau"] == 0
    assert chronological_tau_detail("- Cairo\n- Rome\n- Paris", prompt)["tau"] == -1


def test_tulving_full_cohort_resume(work):
    cp = remote.Checkpoint(work / "tulving_checkpoint.jsonl", {})
    remote.run_m12a(work, work, FakeClient(remote.QWEN), cp)
    assert len(cp.done) == 1372
    remote.run_m12a(work, work, None, cp)
    result = json.loads((work / "m12a_summary.json").read_text())
    assert result["pairs"] == 686
    for arm, details in result["arms"].items():
        summary = details["summary"]
        assert summary["context_mode_by_prompt"] == {arm: 686}
        assert summary["missing_ground_truth"] == 0
        assert summary["simple_recall_bin_basis"] == "nb_events"
        assert -1 <= summary["chronological_tau"] <= 1


def test_torn_checkpoint_and_atomic_pack(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    path = out / "checkpoint.jsonl"
    cp = remote.Checkpoint(path, {"box": "test"})
    cp.save("one", {"score": 1})
    with path.open("ab") as stream:
        stream.write(b'{"unfinished":')
    cp = remote.Checkpoint(path, {"box": "test"})
    assert cp.done == {"one": {"score": 1}}
    cp.save("two", {"score": 0})
    assert len(remote.Checkpoint(path, {"box": "test"}).done) == 2
    with pytest.raises(ValueError, match="manifest mismatch"):
        remote.Checkpoint(path, {"box": "other"})
    target = tmp_path / "output.tar.gz"
    remote.pack_now(out, target)
    before = target.read_bytes()
    (out / "summary.json").write_text("{}")
    remote.pack_now(out, target)
    assert before != target.read_bytes()
    with tarfile.open(target) as tar:
        assert set(tar.getnames()) == {"checkpoint.jsonl", "summary.json"}
