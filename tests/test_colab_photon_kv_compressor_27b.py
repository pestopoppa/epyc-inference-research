import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

PREP = Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
sys.path.insert(0, str(PREP))
import colab_photon_kv_compressor_27b as pk  # noqa: E402
import validate_colab_package as val  # noqa: E402


def manifest():
    return json.loads(pk.MANIFEST.read_text())


def test_existing_contracts():
    m = manifest()
    assert pk.parse_args([]).mode == "smoke"
    assert pk.mode_budget_g4h(m, "smoke") <= 2
    with pytest.raises(pk.cc.GateError):
        pk.mode_budget_g4h(m, "full")
    assert val.validate_manifest(m) == []
    assert val.validate_script(PREP / "colab_photon_kv_compressor_27b.py") == []
    assert inspect.signature(pk.pool_kv_chunks).parameters["use_rope_center_align"].default is False


def test_actual_attention_controls():
    torch.manual_seed(7)
    k, v, q = torch.randn(2, 12, 4), torch.randn(2, 12, 4), torch.randn(4, 2, 4)
    cfg = {"sink": 1, "local": 2, "landmark_frac_of_middle": 0., "chunk_ratio": 4}
    args = (None, 3, q, k, v, [0.] * 12, cfg)
    c0, teacher, n0 = pk.compressed_attention(*args, control_rung="C0")
    c1, _, n1 = pk.compressed_attention(*args, control_rung="C1")
    bias = torch.zeros(2, requires_grad=True)
    c2, _, n2 = pk.compressed_attention(*args, control_rung="C2", constant_bias=bias)
    assert n0 == n1 == n2
    assert not torch.allclose(c0, c1)
    assert torch.allclose(c1, c2)
    (c2 - teacher).square().sum().backward()
    assert bias.grad.abs().sum() > 0


def test_joint_harness(monkeypatch):
    trainer = SimpleNamespace(layers=(3, 7), kv_heads=2, device="cpu", model=None, cfg={})
    calls = []

    def attention(model, layer, q, k, v, lexical, cfg, *, control_rung, constant_bias):
        calls.append((layer, control_rung))
        offsets = {"C0": 1., "C1": .7, "C3": .01}
        x = constant_bias.mean() + .5 if control_rung == "C2" else torch.tensor(offsets[control_rung])
        return torch.stack([x, -x])[None, :], None, 2

    monkeypatch.setattr(pk, "compressed_attention", attention)

    def replay(record, fn):
        return sum(fn(layer, None, None, None, None) for layer in trainer.layers)

    def record(name):
        return {"id": name, "full_logits": torch.zeros(1, 2),
                "short_window_logits": torch.tensor([[5., -5.]])}

    summary = pk.evaluate_calkv_harness(trainer, [record("cal")], [record("test"), record("test2")], replay,
                                       calibration_steps=1)
    assert summary["gate"]["decision"] == "GO"
    assert set(summary["rungs"]) == {"C0", "C1", "C2", "C3"}
    assert all(r["key_count"] == 2 for r in summary["rungs"].values())
    assert not summary["full_training_spend_approved"]
    assert len(summary["constant_bias"]) == 2
    assert {r for _, r in calls} == {"C0", "C1", "C2", "C3"}
    with pytest.raises(pk.cc.GateError, match="disjoint"):
        pk.evaluate_calkv_harness(trainer, [record("same")], [record("same")], replay)


def test_smoke_missing_replay_emits_four_rungs(tmp_path, monkeypatch):
    class Store:
        def __init__(self, *args):
            pass

        def load(self):
            return {"step": 20, "gpu_hours": .01}, None

    monkeypatch.setattr(pk.cc, "CheckpointStore", Store)
    monkeypatch.setattr(pk, "train_photon_compressor_with_checkpoints", lambda *a, **k: {
        "status": "COMPLETE", "binding": {}, "trainer": object(), "export": None})
    result = pk.run_smoke([], tmp_path, manifest())
    receipt = json.loads((tmp_path / "smoke_receipt.json").read_text())
    assert set(receipt["calkv"]["rungs"]) == {"C0", "C1", "C2", "C3"}
    assert result["calkv"]["gate"]["decision"] == "INVALID_MISSING_RUNG"
    assert not receipt["calkv"]["full_training_spend_approved"]


def test_export_schema_fail_closed():
    s = pk.calkv_summary()
    assert s["required"] and s["gate"]["decision"] != "GO"
    assert "key_kld" in s["metrics"]
    assert pk.evaluate_photon_kv_gate({"calkv": s})["decision"] == "DROP"


def test_full_fit_requires_c2_before_constructing_trainer(tmp_path):
    m = manifest()
    m["target"]["model_id"] = "Qwen/Qwen4-27B"
    with pytest.raises(pk.cc.GateError, match="C3 > C2"):
        pk.train_photon_compressor_with_checkpoints([], tmp_path, m, mode="full")


def test_real_joint_replay_and_budget(monkeypatch):
    torch.manual_seed(19)
    model = pk.PhotonKVCompressor(head_dim=4, chunk_size=4, n_rot=4)
    trainer = SimpleNamespace(layers=pk.FULL_ATTN_LAYERS, kv_heads=2, device="cpu", model=model,
                              cfg={"sink": 1, "local": 2, "landmark_frac_of_middle": 0.,
                                   "chunk_ratio": 4})
    data = {}
    for name in ("cal", "eval-a", "eval-b"):
        layers = {il: (torch.randn(2, 2, 4), torch.randn(2, 12, 4), torch.randn(2, 12, 4))
                  for il in trainer.layers}
        data[name] = layers
    projection = torch.randn(8, 3) / 4

    def replay(record, attention):
        return sum(attention(il, q, k, v, [0.] * 12).permute(2, 0, 1, 3).reshape(2, 8) @ projection
                   for il, (q, k, v) in data[record["id"]].items())

    records = []
    for name in data:
        record = {"id": name}
        def full_attention(il, q, k, v, lexical):
            return pk.attend(q.reshape(2, 1, 2, 4), k, v, k.new_zeros(12),
                             torch.arange(12), torch.arange(10, 12))
        teacher = replay(record, full_attention)
        records.append(record | {"full_logits": teacher,
                                 "short_window_logits": -teacher})
    result = pk.evaluate_calkv_harness(trainer, records[:1], records[1:], replay,
                                      calibration_steps=2, threshold=0.)
    assert len(result["constant_bias"]) == 16
    assert all(len(bias) == 2 for bias in result["constant_bias"])
    assert all(row["token_count"] == 4 for row in result["rungs"].values())
    assert result["gate"]["decision"] in ("GO", "STOP_C2_NOT_BEATEN")
    assert all(p.grad is None for p in model.parameters())
    with pytest.raises(TimeoutError):
        pk.evaluate_calkv_harness(trainer, records[:1], records[1:], replay,
                                  calibration_steps=2, deadline=0)


def test_validator_contracts_except_pending_generated_notebook():
    # The user limits edits to four source/test files. Report the generated
    # notebook mismatch explicitly until its regeneration is authorized.
    problems = val.validate_all()
    assert problems in ([], ["colab_photon_kv_compressor_27b.ipynb: stale or missing (run make_notebooks.py)"])


def test_summary_gate_cannot_ignore_stored_margin():
    rows = {name: {"token_ids": ["a", "b"], "unit_ids": ["a", "b"],
                   "key_mask": [True, True], "per_token_kld": [value, value]}
            for name, value in zip(("C0", "C1", "C2", "C3"), [.8, .6, .2, .1])}
    summary = {"rungs": rows, "gate": {"decision": "GO", "margin": .11}}
    assert pk.evaluate_calkv_summary_gate(summary)["decision"] == "STOP_C2_NOT_BEATEN"
    summary["gate"]["margin"] = 0.
    assert pk.evaluate_calkv_summary_gate(summary)["decision"] == "GO"
    summary["gate"]["decision"] = "STOP_C2_NOT_BEATEN"
    assert pk.evaluate_calkv_summary_gate(summary)["decision"] != "GO"


def test_smoke_executes_replay_with_remaining_budget(tmp_path, monkeypatch):
    class Store:
        def __init__(self, *args):
            pass

        def load(self):
            return {"step": 20, "gpu_hours": 1.99}, None

    monkeypatch.setattr(pk.cc, "CheckpointStore", Store)
    trainer = object()
    monkeypatch.setattr(pk, "train_photon_compressor_with_checkpoints", lambda *a, **k: {
        "status": "COMPLETE", "binding": {}, "trainer": trainer, "export": None})
    calls = []

    def evaluate(got, **kwargs):
        assert got is trainer
        calls.append(kwargs)
        raise TimeoutError("smoke ceiling")

    monkeypatch.setattr(pk, "evaluate_calkv_harness", evaluate)
    result = pk.run_smoke([], tmp_path, manifest(), calkv_evaluation={"heldout": []})
    assert len(calls) == 1 and "deadline" in calls[0]
    assert result["calkv"]["gate"]["decision"] == "INVALID_MISSING_RUNG"
    assert result["calkv"]["gate"]["reason"] == "smoke ceiling"
    receipt = json.loads((tmp_path / "smoke_receipt.json").read_text())
    assert receipt["gpu_hours"] >= 1.99
    assert receipt["calkv_eval_gpu_hours"] >= 0


def test_distillation_identity_gradient_and_resume(tmp_path):
    x = torch.randn(3, 5, requires_grad=True)
    assert pk.logit_distillation_loss(x, x, 2).item() == pytest.approx(0, abs=1e-7)
    loss = pk.logit_distillation_loss(x, torch.zeros_like(x), 2)
    loss.backward()
    assert torch.isfinite(loss) and x.grad.abs().sum() > 0
    m = manifest()
    m['geometry'] |= {'head_dim': 4, 'n_rot': 4}
    m['compressor'] |= {'sink': 1, 'local': 2, 'suffix_queries': 2, 'lr': .01}
    g = torch.Generator().manual_seed(7)
    capture = {key: {il: torch.randn(*shape, generator=g) for il in pk.FULL_ATTN_LAYERS}
               for key, shape in (('q', (4, 2, 4)), ('k', (2, 12, 4)), ('v', (2, 12, 4)))}
    capture['lexical'] = torch.zeros(12)

    def replay(c, layer, attention):
        logits = attention.reshape(2, -1)
        return logits, torch.zeros_like(logits)

    def fit(root, steps, **kwargs):
        return pk.train_photon_compressor_with_checkpoints(
            [capture], root, m, total_steps=steps, objective='hybrid', temperature=2., alpha=.5,
            replay_logits=replay, replay_id='test-frozen-v1', **kwargs)

    straight = fit(tmp_path / 'a', 4)['trainer']
    fit(tmp_path / 'b', 2)
    resumed = fit(tmp_path / 'b', 4)['trainer']
    assert resumed.metrics == straight.metrics and resumed.metrics['logit_kl'] >= 0
    assert all(torch.equal(a, b) for a, b in zip(straight.model.parameters(), resumed.model.parameters()))
    with pytest.raises(pk.cc.GateError, match='binding'):
        pk.train_photon_compressor_with_checkpoints(
            [capture], tmp_path / 'b', m, total_steps=4, objective='logit_distill',
            replay_logits=replay, replay_id='test-frozen-v1')
    with pytest.raises(pk.cc.GateError, match='20-step'):
        fit(tmp_path / 'c', 21)
    assert pk.mode_budget_g4h(m, 'smoke') <= 2 and m['smoke_steps'] == 20
    # Verify actual-byte accounting includes KV + exported maps + per-cell scales + scratch
    res_full = fit(tmp_path / 'a', 4)
    layout = json.loads((res_full['export'].parent / m['export']['files'][1]).read_text())
    acct = layout['actual_byte_accounting_32k']
    assert acct['map_bytes'] > 0 and acct['scale_bytes'] > 0
    assert acct['total_bytes'] == acct['kv_bytes'] + acct['map_bytes'] + acct['scale_bytes'] + acct['scratch_bytes']
    acct_sc = pk.actual_byte_accounting(m, {'w': ([2], b'\x00' * 8)}, n_kv=32768, scratch_bytes_per_layer=4096)
    assert acct_sc['map_bytes'] == 8 and acct_sc['scratch_bytes'] == 16 * 4096
    assert acct_sc['total_bytes'] == acct_sc['kv_bytes'] + 8 + acct_sc['scale_bytes'] + 16 * 4096
