import json
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_q38fn_coder_colab as runner


def gguf_string(text):
    return struct.pack("<Q", len(text)) + text.encode()


def write_header(path, metadata, tensors):
    data = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, value in metadata.items():
        data += gguf_string(key)
        if isinstance(value, str):
            data += struct.pack("<I", 8) + gguf_string(value)
        else:
            data += struct.pack("<II", 4, value)
    for name, dims, kind in tensors:
        data += gguf_string(name) + struct.pack("<I", len(dims))
        data += struct.pack("<" + "Q" * len(dims) + "IQ", *dims, kind, 0)
    path.write_bytes(data)


@pytest.fixture
def split(tmp_path):
    core, host = tmp_path / "core.gguf", tmp_path / "host.gguf"
    tensors = [(f"blk.{layer}.ffn_{part}_exps.weight", (64, 32, 256), kind)
               for layer in range(48) for part, kind in (("gate", 17), ("up", 17), ("down", 42))]
    metadata = {"general.architecture": "qwen4exp", "qwen4exp.expert_count": 256,
                "qwen4exp.expert_used_count": 10, "qwen4exp.block_count": 48,
                "split.no": 0, "split.count": 2, "split.tensors.count": len(tensors) + 1}
    write_header(core, metadata, tensors)
    write_header(host, {"split.no": 1, "split.count": 2}, [("per_layer_token_embd.weight", (32, 10), 20)])
    return core, host, metadata, tensors


def test_split_expert_and_host_census(split):
    core, host, _, _ = split
    report = runner.inspect_model(core, host, 256)
    assert report["core_type_counts"] == {"IQ2_XS": 96, "Q2_0": 48}
    assert report["host_type_counts"] == {"IQ4_NL": 1}
    assert len(report["expert_types_by_layer"]) == 48
    with pytest.raises(ValueError, match="expert count"):
        runner.inspect_model(core, host, 512)


def test_wrong_expert_tensor_dim_rejected(split):
    core, host, metadata, tensors = split
    tensors[0] = (tensors[0][0], (64, 32, 512), 17)
    write_header(core, metadata, tensors)
    with pytest.raises(ValueError, match="Wrong expert dimension"):
        runner.inspect_model(core, host, 256)


def test_bad_host_tensor_type_rejected(split):
    core, host, _, _ = split
    write_header(host, {"split.no": 1, "split.count": 2}, [("per_layer_token_embd.weight", (32, 10), 30)])
    with pytest.raises(ValueError, match="n-gram tensor"):
        runner.inspect_model(core, host, 256)


def test_pinned_split_names_and_sizes():
    assert runner.shard_name("IQ1_M", 2) == "IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf"
    assert runner.NGRAM_BYTES == 28_800_138_432
    assert runner.ARMS["pruned"]["core_bytes"] + runner.NGRAM_BYTES == 58_408_584_928


@pytest.mark.parametrize(("kld", "equal", "passed"), [
    (0.0, True, True), (0.0, False, False), (1e-8, True, False),
    (1e-4, False, False), (1.01e-4, False, False), (math.nan, True, False),
])
def test_aa_admission_rejects_all_nonzero_noise(kld, equal, passed):
    assert runner.aa_pass(kld, equal) is passed


def test_full_vocab_kld_retains_the_tail():
    np = pytest.importorskip("numpy")
    p = np.array([[0, -1, -2]], dtype=np.float32)
    q = np.array([[0, -1, -3]], dtype=np.float32)
    expected = math.exp(-2) / (1 + math.exp(-1) + math.exp(-2)) + math.log(
        (1 + math.exp(-1) + math.exp(-3)) / (1 + math.exp(-1) + math.exp(-2)))
    assert runner.kld_rows(p, p).tolist() == [0.0]
    assert runner.kld_rows(p, q).tolist() == pytest.approx([expected])


def test_alternating_reloads_drop_before_publishing_ab(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    order = []
    vocab = 3

    def fake_run(command, **_):
        order.append(command[4])
        logits = np.zeros((runner.WINDOW, vocab), dtype="<f4")
        if len(order) == 3:
            logits[:, 0] = 0.01
        ids = np.zeros(runner.WINDOW + 1, dtype="<i4")
        (Path(command[5]) / "0.bin").write_bytes(
            struct.pack("<ii", vocab, len(ids)) + ids.tobytes() + logits.tobytes())

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    receipt = {}
    args = SimpleNamespace(gpu_layers=0, threads=1, timeout=1)
    with pytest.raises(ValueError, match="A/A failed"):
        runner.distribution_screen("probe", {"unpruned": "A", "pruned": "B"},
                                   {"stdlib": {"path": "corpus.py"}}, tmp_path, args, receipt)
    assert order == ["A", "B", "A", "B"]
    assert 0 < receipt["aa"]["unpruned"]["max_kld"] < runner.AA_CEILING
    assert "mean_kld" not in receipt


def test_task_scores_and_pair_denominator():
    assert runner.score("mmlu", {"answer": 2}, " C.", None)
    assert not runner.score("mmlu", {"answer": 2}, "B or C", None)
    assert runner.score("gsm8k", {"answer": "work\n#### 1,024"}, "#### 1024.0", None)
    assert not runner.score("gsm8k", {"answer": "#### 3"}, "3", None)
    items = [{"suite": "mmlu", "row": i, "unpruned": {"passed": a}, "pruned": {"passed": b}}
             for i, (a, b) in enumerate(((True, False), (False, True), (True, True)))]
    scores = runner.summarize(items, {"mmlu"}, 3)
    assert scores == {"n": 3, "unpruned_passed": 2, "pruned_passed": 2, "lost": 1, "gained": 1,
                      "net_losses": 0, "accuracy_delta": 0.0}
    with pytest.raises(ValueError, match="Incomplete paired"):
        runner.summarize(items[:-1], {"mmlu"}, 3)


def test_verdict_threshold_boundaries():
    assert runner.decision(0.10, {"net_losses": 1}, {"net_losses": 3}) == ("GO", [])
    verdict, reasons = runner.decision(0.1001, {"net_losses": 2}, {"net_losses": 4})
    assert verdict == "DROP"
    assert len(reasons) == 3


def test_failing_run_emits_drop_receipt(monkeypatch, tmp_path):
    def fail(_):
        raise RuntimeError("fixture failure")

    monkeypatch.setattr(runner, "load_tasks", fail)
    monkeypatch.setattr(sys, "argv", ["runner", "--work-dir", str(tmp_path)])
    assert runner.main() == 1
    receipt = json.loads((tmp_path / runner.RECEIPT).read_text())
    assert receipt["verdict"] == "DROP"
    assert receipt["status"] == "incomplete"
    assert receipt["reasons"] == ["RuntimeError: fixture failure"]
