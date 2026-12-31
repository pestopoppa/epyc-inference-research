"""CPU tests for synthetic mode, real checkpoint adapters, and GGUF export."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import pytest
import torch

_P = Path(__file__).resolve().parents[1] / "scripts/colab_prep/colab_bifocal_anchor_residual_df2.py"
_spec = importlib.util.spec_from_file_location("bifocal_df2", _P)
M = importlib.util.module_from_spec(_spec)
sys.modules["bifocal_df2"] = M
_spec.loader.exec_module(M)


def _models(seed=0, vocab=4096):
    d = M.SyntheticBifocalDrafter(vocab=vocab, seed=seed)
    return d, M.BifocalAnchorResidual(d.n_kv, d.group, d.d, d.hidden, d.scale)


def _cfg(**kw):
    c = {"seed": 0, "lr": 3e-3, "batch": 2, "eval_n": 2, "B": 16, "T_short": 1100, "T_long": 2700, "near": 2048,
         "far": 496, "stride": 4, "kl_w": 1.0, "cu_per_hour": 1.0}
    c.update(kw)
    return c


def test_step0_identity_parity():
    d, r = _models()
    b = M.make_batch(0, 0, 2, 2700, 16, d.vocab, True)
    base, nfar = M.forward_logits(d, None, b)
    new, nfar2 = M.forward_logits(d, r, b)
    assert nfar == 0 and nfar2 == 496
    assert torch.equal(base, new)                       # exact, not approximate
    assert torch.count_nonzero(r.res_out) == 0
    assert torch.equal(r.k_adapter, torch.eye(r.d).repeat(r.n_kv, 1, 1))
    ev = M.evaluate(d, r, _cfg(), 1)
    assert ev["long"]["kld"] == 0.0 and ev["short"]["kld"] == 0.0


def test_bf16_enforced():
    assert M.DTYPE == torch.bfloat16
    with pytest.raises(ValueError):
        M.require_bf16(torch.float16)
    d, _ = _models()
    assert d.E.dtype == torch.bfloat16 and d.head_w.dtype == torch.bfloat16
    assert not any(p.requires_grad for p in d.parameters())


def test_far_slot_selection_and_stride():
    mass = torch.rand(4096)
    idx = M.select_far_slots(mass, 2048, 496)
    assert len(idx) == 496 and len(set(idx.tolist())) == 496 and int(idx.max()) < 4096 - 2048
    assert torch.equal(idx, torch.sort(idx).values)
    top = set(torch.topk(mass[:2048], 496).indices.tolist())
    assert set(idx.tolist()) == top
    assert len(M.select_far_slots(torch.rand(2100), 2048, 496)) == 52      # fewer far positions than slots
    assert len(M.select_far_slots(torch.rand(1500), 2048, 496)) == 0       # short context: no far slots
    sel = M.FarSlotSelector()
    assert (sel.near_window, sel.far_slots, sel.stride) == (2048, 496, 4)
    calls = []
    for step in range(12):
        sel.update(step, lambda: (calls.append(1), torch.rand(4096))[1])
    assert sel.refreshes == 3 == len(calls)                                # steps 0, 4, 8 only


def test_far_branch_uses_far_not_near_positions():
    d, r = _models()
    b = M.make_batch(3, 0, 1, 2700, 16, d.vocab, True)
    k, _ = d.kv(b["ctx"])
    q = d.E[b["ctx"][0, -4:]].reshape(4, -1)
    mass = M.attention_mass(q, k[0].reshape(2700, -1), d.scale, spread=16)
    idx = M.select_far_slots(mass, 2048, 496)
    p = int((b["ctx"][0] == b["tgt"][0, 0]).nonzero()[0])                 # span start in the far region
    assert p < 2700 - 2048 and all(int(i) < 2700 - 2048 for i in idx)
    assert p in set(idx.tolist())


def test_assistant_token_masking():
    d, r = _models()
    b = M.make_batch(0, 0, 4, 1100, 16, d.vocab, False)
    assert not b["mask"].all() and b["mask"][:, 0].all()
    lg, _ = M.forward_logits(d, r, b)
    l1, n1 = M.masked_ce(lg, b["tgt"], b["mask"])
    t2 = b["tgt"].clone()
    t2[~b["mask"]] = (t2[~b["mask"]] + 1) % d.vocab                      # corrupt non-assistant targets only
    l2, n2 = M.masked_ce(lg, t2, b["mask"])
    assert n1 == n2 == int(b["mask"].sum()) and torch.allclose(l1, l2)
    cfg = _cfg()
    h = M.train(d, r, cfg, 2, log=None)
    assert all(x["assistant_tokens"] > 0 for x in h)


def test_training_improves_long_only_and_freezes_base():
    d, r = _models()
    before = copy.deepcopy(d.state_dict())
    cfg = _cfg(lr=1e-2)
    pre = M.evaluate(d, r, cfg, 2)
    hist = M.train(d, r, cfg, 25, log=None)
    post = M.evaluate(d, r, cfg, 2)
    assert all(torch.equal(before[k], v) for k, v in d.state_dict().items())
    assert post["long"]["AL_B16"] > pre["long"]["AL_B16"]
    assert post["short"]["AL_B16"] >= pre["short"]["AL_B16"] - 1.0
    assert torch.count_nonzero(r.res_out) > 0 and all(h["cu_est"] >= 0 and h["wall_s"] >= 0 for h in hist)


def test_checkpoint_resume_bit_parity(tmp_path):
    cfg = _cfg()
    d, r1 = _models()
    M.train(d, r1, cfg, 6, log=None)
    d, r2 = _models()
    o2 = M.make_opt(r2, cfg["lr"])
    M.train(d, r2, cfg, 6, o2, 0, tmp_path, ckpt_every=3, log=None, stop_at=3)
    assert (tmp_path / "ckpt.pt").exists()
    d, r3 = _models()
    o3 = M.make_opt(r3, cfg["lr"])
    start = M.load_ckpt(tmp_path / "ckpt.pt", r3, o3)
    assert start == 3
    M.train(d, r3, cfg, 6, o3, start, tmp_path, ckpt_every=3, log=None)
    for a, b in zip(r1.parameters(), r3.parameters()):
        assert torch.equal(a, b)


def test_smoke_gate_paired_receipt_gguf_and_sha(tmp_path):
    out = tmp_path / "out"
    rc = M.main(["--smoke", "--out-dir", str(out), "--drive-dir", str(tmp_path / "drive"),
                 "--out-tar", str(tmp_path / "o.tar.gz")])
    assert rc == 0
    rec = json.loads((out / "eval_receipt.json").read_text())
    assert rec["smoke_gate"] == "20/10 passed" and rec["steps"] == 20 and rec["eval_steps"] == 10
    assert rec["step0_identity"] is True and rec["dtype"] == "bfloat16" and rec["target_weights_frozen"]
    for side in ("pre", "post"):
        for ctx in ("short", "long"):
            for k in ("AL_B8", "AL_B16", "rate_B8", "rate_B16", "kld"):
                assert k in rec[side][ctx]
    assert rec["post"]["long"]["T"] > 2048 > rec["post"]["short"]["T"]
    assert rec["post"]["long"]["AL_B16"] > rec["pre"]["long"]["AL_B16"]
    assert rec["post"]["long"]["kld"] > 0.0 and rec["cu_est"] >= 0 and rec["wall_s"] > 0
    g = out / "bifocal_drafter.gguf"
    raw = g.read_bytes()
    assert raw[:4] == b"GGUF" and int.from_bytes(raw[4:8], "little") == 3
    assert int.from_bytes(raw[8:16], "little") == 2 == rec["gguf_header"]["n_tensors"]
    assert b"bifocal.anchor.res_out" in raw and b"bifocal.far_slots" in raw
    sums = dict(reversed(line.split("  ")) for line in (out / "SHA256SUMS").read_text().splitlines())
    assert hashlib.sha256(raw).hexdigest() == sums["bifocal_drafter.gguf"]
    assert "eval_receipt.json" in sums
    with tarfile.open(tmp_path / "o.tar.gz") as t:
        assert {"bifocal_drafter.gguf", "SHA256SUMS", "eval_receipt.json"} <= set(t.getnames())
    # tamper detection
    g.write_bytes(raw + b"x")
    with pytest.raises(AssertionError):
        M.verify_sha256sums(out)


def test_cli_rejects_real_without_sources():
    with pytest.raises(SystemExit):
        M.main(["--mode", "real"])


def test_gguf_export_without_external_reader(tmp_path, monkeypatch):
    _, residual = _models()
    monkeypatch.setitem(sys.modules, "gguf", None)
    M.export_all(tmp_path, residual, {})
    receipt = json.loads((tmp_path / "eval_receipt.json").read_text())
    assert receipt["gguf_reader"] == "builtin"


@pytest.fixture
def local_qwen(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=8192, pad_token_id=0, eos_token_id=2,
    )
    torch.manual_seed(73)
    model = transformers.Qwen3ForCausalLM(config)
    root = tmp_path / "target"
    model.save_pretrained(root)

    class Tokenizer:
        @staticmethod
        def apply_chat_template(messages, **kwargs):
            return "user " + messages[0]["content"] + " assistant "

        @staticmethod
        def encode(text, **kwargs):
            return [3 + sum(word.encode()) % 124 for word in text.split()]

        @staticmethod
        def get_vocab():
            return {str(i): i for i in range(128)}

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tokenizer())
    return root


def _real_cli(tmp_path):
    return ["--mode", "real", "--device", "cpu", "--t-short", "96", "--t-long", "2304",
            "--batch", "1", "--eval-n", "1", "--steps", "1", "--eval-steps", "1",
            "--far-slots", "12", "--cache-dir", str(tmp_path / "weights")]


def test_real_hf_capture_train_export_and_replay(local_qwen, tmp_path):
    capture = tmp_path / "captures"
    out = tmp_path / "out"
    cli = _real_cli(tmp_path)
    assert M.main(cli + ["--target-model", str(local_qwen), "--capture-dir", str(capture),
                         "--out-dir", str(out)]) == 0
    receipt = json.loads((out / "eval_receipt.json").read_text())
    assert receipt["step0_identity"]
    assert receipt["target_layer"] == 1
    assert receipt["assistant_tokens_total"] == 32
    assert receipt["post"]["short"]["kld"] == 0
    assert receipt["post"]["long"]["kld"] > 0
    assert "teacher_kld" in receipt["post"]["long"]
    saved = torch.load(next((capture / "train" / "long").glob("*.pt")), weights_only=True)
    assert saved["k"].shape == saved["v"].shape == (2304, 2, 8)
    assert saved["q"].shape == (7, 4, 8)
    assert saved["k"].dtype == saved["teacher"].dtype == torch.bfloat16
    assert saved["teacher"].shape == (16, 128)
    assert saved["teacher"].std() > 0 and not torch.equal(saved["k"], saved["v"])
    gguf = pytest.importorskip("gguf")
    assert receipt["gguf_reader"] == "gguf.GGUFReader"
    parsed = gguf.GGUFReader(str(out / "bifocal_drafter.gguf"))
    assert [t.name for t in parsed.tensors] == ["bifocal.anchor.k_adapter", "bifocal.anchor.res_out"]
    assert all(t.tensor_type == gguf.GGMLQuantizationType.BF16 for t in parsed.tensors)
    replay = tmp_path / "replay"
    assert M.main(cli + ["--shards-dir", str(capture), "--out-dir", str(replay)]) == 0
    assert (out / "bifocal_drafter.gguf").read_bytes() == (replay / "bifocal_drafter.gguf").read_bytes()


@pytest.mark.parametrize("source", ["hf", "gguf"])
def test_real_df2_checkpoint_with_live_qwen_target(source, local_qwen, tmp_path, monkeypatch):
    import dataclasses

    monkeypatch.syspath_prepend(str(_P.parent))
    adapter = importlib.import_module("df2_colab_trainer")
    adapter.df2_dir()
    from df2_model import DF2Config, DF2Drafter
    from safetensors.torch import save_file

    cfg = DF2Config(hidden_size=32, target_hidden_size=32, intermediate_size=64,
                    num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                    target_layer_ids=[0], vocab_size=128, mask_token_id=127, selector_rank=8,
                    selector_top_k=8)
    torch.manual_seed(19)
    core = DF2Drafter(cfg, torch.zeros(128, 32), torch.zeros(128, 32))
    if source == "gguf":
        pytest.importorskip("gguf")
        path = tmp_path / "draft.gguf"
        adapter.write_drafter_gguf(core, path)
    else:
        path = tmp_path / "draft"
        path.mkdir()
        config = dataclasses.asdict(cfg)
        config["dflash_config"] = config.copy()
        (path / "config.json").write_text(json.dumps(config))
        save_file(core.state_dict(), path / "model.safetensors")

    original_build = M.build_real
    seen = {}

    def inspect_models(args):
        d, residual = original_build(args)
        seen.update(drafter=d, residual=copy.deepcopy(residual), config=M.default_cfg(args))
        return d, residual

    monkeypatch.setattr(M, "build_real", inspect_models)
    out = tmp_path / "out"
    capture = tmp_path / "captures"
    args = ["--target-model", str(local_qwen), f"--drafter-{source}", str(path),
            "--out-dir", str(out), "--capture-dir", str(capture)]
    assert M.main(_real_cli(tmp_path) + args) == 0
    d, residual = seen["drafter"], seen["residual"]
    assert not any(p.requires_grad for p in d.parameters())
    assert d.core.model.fc.weight.dtype == torch.bfloat16
    assert torch.equal(d.core.model.fc.weight, core.model.fc.weight.bfloat16())
    batch = M.batch_for(d, seen["config"], 10_000, True, evaluation=True)
    for width in (8, 16):
        base, picks = d.decode_block(None, batch, width, 2048, 12, 4)
        same, new_picks = d.decode_block(residual, batch, width, 2048, 12, 4)
        assert base.shape == (1, width, 128)
        assert torch.equal(base, same) and torch.equal(picks, new_picks)
