import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "scripts/colab_prep/colab_dm_transition_lora.py"
EVAL = ROOT / "scripts/colab_prep/eval_dm_transition_lora_ab.py"
EDGES = ("ingress", "post_frontdoor", "phase_a", "post_specialist")
spec = importlib.util.spec_from_file_location("dm_eval", EVAL)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def test_dry_run_and_local_guard(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "readiness_summary.json").write_text(json.dumps({"ready": True}))
    for edge in EDGES:
        (dataset / edge).mkdir()
        for split in ("train", "val", "test"):
            (dataset / edge / f"{split}.jsonl").write_text(json.dumps({'edge': edge, 'features': {}, 'labels': {'decision': 'accept'}}) + '\n')
    out = tmp_path / "out"
    args = [sys.executable, str(TRAIN), "--dataset-dir", str(dataset), "--out-dir", str(out),
            "--drive-ckpt-dir", str(tmp_path / "drive")]
    env = dict(os.environ)
    env.pop("COLAB_RELEASE_TAG", None)
    result = subprocess.run(args + ["--dry-run"], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    plan = json.loads((out / "dm_lora_plan.json").read_text())
    assert plan["mask_loss_assistant_only"] is True
    assert plan["prompt_format"] == "native_knowline"
    assert plan["skip_gguf_export"] is False
    assert plan["adapters"]["multitask"]["config"]["r"] == 8
    assert all(plan["adapters"][edge]["config"]["r"] == 4 for edge in EDGES)
    assert len(plan["dataset_sha256"]) == 13
    assert plan["llama_server"]["per_transition"].count("--lora") == 4
    assert plan["llama_server"]["multitask"].count("--lora") == 1
    assert "convert_lora_to_gguf.py" in plan["adapters"]["ingress"]["export_command"][1]
    result = subprocess.run(args + ["--dry-run", "--skip-gguf-export", "--prompt-format", "json_chat"],
                            capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    updated = json.loads((out / "dm_lora_plan.json").read_text())
    assert updated["skip_gguf_export"] is True
    assert updated["prompt_format"] == "json_chat"
    result = subprocess.run(args + ["--smoke-resume"], capture_output=True, text=True, env=env)
    assert result.returncode != 0 and "not a Colab runtime" in result.stderr


def predictions(fixed, latency):
    a, b = {}, {}
    for i in range(400):
        edge = EDGES[i // 100]
        label = "a" if i % 2 == 0 else "b"
        wrong = "b" if label == "a" else "a"
        row = {"task_id": str(i), "edge": edge, "y_true": label,
               "y_pred": wrong if i < 40 else label, "thinking_true": "low",
               "thinking_pred": "low", "thinking_probs": {"low": .8, "high": .2},
               "latency_ms": 10.0}
        key = (edge, str(i))
        a[key] = row
        b[key] = dict(row, y_pred=label if i < fixed else row["y_pred"], latency_ms=10 + latency)
    return a, b


@pytest.mark.parametrize("fixed,latency,verdict,delta", [
    (14, 1.2, "GO_PER_TRANSITION", 3.5),
    (4, 1.2, "STOP_PREFER_MULTITASK_LORA", 1.0),
    (16, 8.0, "STOP_PREFER_MULTITASK_LORA", 4.0),
])
def test_gate(fixed, latency, verdict, delta):
    a, b = predictions(fixed, latency)
    result = evaluation.compare(a, b, bootstrap_samples=30)
    assert result["verdict"] == verdict
    assert result["overall"]["delta_macro_f1_pp"] == pytest.approx(delta)
    assert result["overall"]["delta_p95_latency_ms"] == pytest.approx(latency)
    assert bool(result["failing_gate_reasons"]) == verdict.startswith("STOP")
    assert result == evaluation.compare(a, b, bootstrap_samples=30)


def test_alignment_and_cli(tmp_path):
    a, b = predictions(14, 1.2)
    b.pop(next(iter(b)))
    with pytest.raises(ValueError, match="alignment"):
        evaluation.compare(a, b, bootstrap_samples=2)
    a, b = predictions(14, 1.2)
    paths = [tmp_path / "a.jsonl", tmp_path / "b.jsonl"]
    for path, data in zip(paths, (a, b)):
        path.write_text("".join(json.dumps(row) + "\n" for row in data.values()))
    result = subprocess.run([sys.executable, str(EVAL), "--baseline", str(paths[0]), "--treatment",
                             str(paths[1]), "--bootstrap-samples", "5"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["verdict"] == "GO_PER_TRANSITION"


def test_mask_and_self_agreement(tmp_path):
    import numpy as np
    sys.path.insert(0, str(TRAIN.parent))
    import colab_dm_transition_lora as training
    import gbdt_self_agreement_escalation as gbdt

    assert training.mask_prompt_labels([1, 2, 3, 4], 2) == [-100, -100, 3, 4]
    high = [{"answer": "same", "tokens": 10, "latency_ms": 4} for _ in range(4)]
    low = [{"answer": str(i), "tokens": 10, "latency_ms": 4} for i in range(4)]
    features = gbdt.extract_24_self_agreement_features(high)
    assert len(features) == 24 and all(isinstance(v, float) and np.isfinite(v) for v in features.values())
    x = [gbdt.extract_24_self_agreement_features(s) for s in [high, low] * 10]
    y = [0, 1] * 10
    model = gbdt.SelfAgreementGBDT().fit(x, y)
    probabilities = model.predict_proba(x)[:, 1]
    auc = np.mean([a > b for a in probabilities[1::2] for b in probabilities[::2]])
    assert auc > .90
    path = tmp_path / "model.json"
    model.save(path)
    assert np.allclose(model.predict_proba(x), gbdt.SelfAgreementGBDT.load(path).predict_proba(x))


@pytest.mark.parametrize("edge", EDGES)
def test_native_render_and_mask(edge):
    sys.path.insert(0, str(TRAIN.parent))
    import colab_dm_transition_lora as training

    questions = training.QUESTIONS[edge]
    labels = {q[0]: q[2][-1] for q in questions}
    prefix, pairs = training.render_native_knowline_example(edge, {"z": None, "a": 1}, labels)
    assert "STATE:\n{\"a\":1}\n\nQUESTION SEQUENCE:\n" in prefix
    for q, (cue, key) in zip(questions, pairs):
        qid, _, options = q[0], q[1], q[2]
        assert cue == f"\n{qid}: "
        assert key == "ABCD"[len(options) - 1]
        for i, option in enumerate(options):
            assert f"{'ABCD'[i]} = {option}" in prefix
            assert training.invert_key_to_label(edge, qid, "ABCD"[i]) == option
    ids, masked = training.encode_native_knowline_tokens([1, 2], [([3, 4], [5]), ([6, 7], [8])])
    assert ids == [1, 2, 3, 4, 5, 6, 7, 8]
    assert masked == [-100, -100, -100, -100, 5, -100, -100, 8]
    assert training.encode_native_knowline_tokens([1], [([2], [3])], False)[1] == [1, 2, 3]


def test_unified_prediction_files(tmp_path):
    a, b = predictions(14, 1.2)
    loaded = []
    for i, data in enumerate((a, b)):
        path = tmp_path / f"{i}.jsonl"
        rows = []
        for row in data.values():
            rows.append({"edge": row["edge"], "task_id": row["task_id"], "split": "test",
                         "group_key": row["task_id"], "gold": row["y_true"], "pred": row["y_pred"],
                         "thinking_gold": None, "thinking_pred": None, "latency_ms": row["latency_ms"]})
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        loaded.append(evaluation.load(path))
    result = evaluation.compare(*loaded, bootstrap_samples=5)
    assert result["verdict"] == "GO_PER_TRANSITION"
    assert result["overall"]["baseline"]["thinking_tier_ece"] is None
