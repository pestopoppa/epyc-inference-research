import ast
import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

PREP = Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
sys.path.insert(0, str(PREP))

import colab_common as cc  # noqa: E402
import colab_qsa_softmax_pool_indexer as qsa  # noqa: E402
import colab_selector_fit as sf  # noqa: E402
import validate_colab_package as val  # noqa: E402

NAME = "colab_qsa_softmax_pool_indexer"


def manifest():
    return json.loads((PREP / "manifests" / f"{NAME}.manifest.json").read_text())


def test_stdlib_only_at_import():
    tree = ast.parse((PREP / f"{NAME}.py").read_text())
    top = {(a.name if isinstance(n, ast.Import) else n.module or "").split(".")[0]
           for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert not top & {"torch", "numpy", "safetensors", "transformers"}
    assert val.validate_script(PREP / f"{NAME}.py") == []


@pytest.mark.parametrize("layers", [
    list(qsa.QSA_LAYERS[:-1]), [*qsa.QSA_LAYERS[:-1], 4], [*qsa.QSA_LAYERS, 3],
    [*qsa.QSA_LAYERS[:-1], 3], [*qsa.QSA_LAYERS[:-1], "39"]])
def test_layer_scope_fails_closed(layers):
    with pytest.raises(cc.GateError):
        qsa.verify_qsa_layer_scope(layers)
    assert qsa.verify_qsa_layer_scope(reversed(qsa.QSA_LAYERS)) == qsa.QSA_LAYERS


def test_zero_init_equals_mean_pool():
    torch = pytest.importorskip("torch")
    m = qsa.QSASoftmaxPoolIndexer(128)
    k = torch.randn(64, 128, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(m(3, k), qsa.mean_pool_keys(k), atol=1e-6)
    with pytest.raises(cc.GateError):
        m(4, k)
    with pytest.raises(cc.GateError):
        m(3, k[:62])


def test_q8_0_fake_quant():
    torch = pytest.importorskip("torch")
    x = torch.randn(7, 128, generator=torch.Generator().manual_seed(1))
    q = qsa.fake_quant_q8_0(x)
    assert q.shape == x.shape and not torch.equal(q, x)
    blk = x.reshape(7, 4, 32)
    assert ((q.reshape(7, 4, 32) - blk).abs().amax(-1) <= blk.abs().amax(-1) / 127 / 2 + 1e-6).all()
    assert torch.equal(qsa.fake_quant_q8_0(torch.zeros(2, 64)), torch.zeros(2, 64))
    m = qsa.QSASoftmaxPoolIndexer(128)
    assert torch.equal(m(3, x[:4].repeat(2, 1), "Q8_0"), qsa.fake_quant_q8_0(qsa.mean_pool_keys(x[:4].repeat(2, 1))))
    with pytest.raises(cc.GateError):
        m(3, x[:4], "FP4")


def make_captures(torch, n=2, nq=4, t=64, d=128):
    g = torch.Generator().manual_seed(2)
    return [{"q": {il: torch.randn(4, nq, d, generator=g) for il in qsa.QSA_LAYERS},
             "k": {il: torch.randn(t, d, generator=g) for il in qsa.QSA_LAYERS}} for _ in range(n)]


def small_manifest():
    m = manifest()
    m["pooler"] |= {"topk_blocks": 4, "lr": 0.01}
    return m


def test_interrupt_at_10_resume_bit_exact_and_export(tmp_path):
    torch = pytest.importorskip("torch")
    m, caps = small_manifest(), make_captures(torch)
    full = qsa.train_qsa_pool_with_checkpoints(caps, tmp_path / "a", m, total_steps=20)
    assert qsa.train_qsa_pool_with_checkpoints(caps, tmp_path / "b", m, total_steps=10)["trainer"].layer_cursor == 0
    torch.manual_seed(999)
    done = qsa.train_qsa_pool_with_checkpoints(caps, tmp_path / "b", m, total_steps=20)
    assert done["status"] == "COMPLETE"
    diffs = [(a - b).abs().max().item() for a, b in zip(full["trainer"].model.state_dict().values(),
                                                        done["trainer"].model.state_dict().values())]
    assert max(diffs) == 0.0
    assert done["trainer"].model.weights["3_probe"].abs().sum() > 0   # actually trained
    out = tmp_path / "b" / "export"
    f = out / qsa.EXPORT_NAME
    assert f.read_bytes() == (tmp_path / "a" / "export" / qsa.EXPORT_NAME).read_bytes()
    header, _ = sf.read_safetensors_header(f)
    assert len(header) == 20 and header["blk.3.indexer.pool_probe.weight"]["shape"] == [128]
    assert header["blk.39.indexer.pool_res.weight"]["shape"] == [128, 128]
    assert (out / "SHA256SUMS").read_text() == f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {qsa.EXPORT_NAME}\n"
    assert cc.sha256_file(f) in (out / "SHA256SUMS").read_text()


def test_resume_rejects_changed_captures(tmp_path):
    torch = pytest.importorskip("torch")
    m, caps = small_manifest(), make_captures(torch)
    qsa.train_qsa_pool_with_checkpoints(caps, tmp_path, m, total_steps=10)
    with pytest.raises(cc.GateError):
        qsa.train_qsa_pool_with_checkpoints(make_captures(torch, n=3), tmp_path, m, total_steps=20)


def test_loss_decreases_and_recall():
    torch = pytest.importorskip("torch")
    q, k = make_captures(torch, 1)[0]["q"][3], make_captures(torch, 1)[0]["k"][3]
    teacher = qsa.teacher_block_scores(q, k)
    student = qsa.block_scores(q, qsa.mean_pool_keys(k))
    assert qsa.topk_block_recall(teacher, teacher, 4) == 1.0
    assert qsa.softmax_pool_distill_loss(student, teacher, 4).item() > 0
    assert qsa.softmax_pool_distill_loss(teacher, teacher, 4).item() < 1e-6


def row(drop=0.0, base=0.0):
    return {"recall_unpooled": 0.9, "recall_pooled": 0.9 - drop, "mk_unpooled": 0.8, "mk_pooled": 0.8 - drop}


def good_metrics():
    base = {"recall_pooled": 0.8, "mk_pooled": 0.7}
    return {"heldout": True, "context_range": [32768, 65536], "fp16": row(0.01), "q8_0": row(0.02),
            "mean_pool_baseline": {"fp16": base, "q8_0": base}}


def test_gate_boundaries():
    assert qsa.evaluate_qsa_pool_gate(good_metrics()) == {"decision": "GO", "failed": []}
    r = good_metrics()
    r["fp16"] = row(0.0201)
    assert qsa.evaluate_qsa_pool_gate(r)["failed"] == ["fp16:recall_drop", "fp16:mk_drop"]
    r = good_metrics()
    r["q8_0"]["mk_pooled"] = 0.7
    assert qsa.evaluate_qsa_pool_gate(r)["failed"] == ["q8_0:mk_drop"]
    r = good_metrics()
    r["mean_pool_baseline"]["fp16"]["recall_pooled"] = 0.9
    assert "fp16:worse_than_mean_pool_recall" in qsa.evaluate_qsa_pool_gate(r)["failed"]
    for key in ("fp16", "q8_0", "mean_pool_baseline", "heldout", "context_range"):
        r = good_metrics()
        del r[key]
        assert qsa.evaluate_qsa_pool_gate(r)["decision"] == "DROP", key
    r = good_metrics()
    r["fp16"]["mk_pooled"] = float("nan")
    assert qsa.evaluate_qsa_pool_gate(r)["decision"] == "DROP"
    assert qsa.evaluate_qsa_pool_gate({})["decision"] == "DROP"
    with pytest.raises(cc.GateError):
        qsa.evaluate_qsa_pool_gate(good_metrics(), {"max_topk_recall_drop": 0.05})


@pytest.mark.parametrize("path,bad", [
    (("non_goals", "base_weights_frozen"), False), (("non_goals", "train_2layer_lookahead"), True),
    (("non_goals", "key_quant_dtype"), "FP4"), (("budget_g4h", "ceiling_g4h"), 6.5),
    (("budget_g4h", "min"), 1), (("geometry", "indexer_budget"), 1024),
    (("target", "model_id"), "Qwen/Qwen3.8-27B"), (("local_validation", "max_topk_recall_drop"), 0.03),
    (("local_validation", "max_mk_retrieval_drop"), 0.03), (("pooler", "probe_init"), "randn"),
    (("export", "sha256"), False)])
def test_validator_catches_violations(path, bad):
    m = manifest()
    assert val.validate_manifest(m) == []
    m = copy.deepcopy(m)
    m[path[0]][path[1]] = bad
    assert val.validate_manifest(m)


def test_validator_rejects_bad_layers_and_package_passes():
    m = manifest()
    m["layers"] = [*qsa.QSA_LAYERS[:-1], 4]
    assert val.validate_manifest(m)
    assert val.validate_all() == []
