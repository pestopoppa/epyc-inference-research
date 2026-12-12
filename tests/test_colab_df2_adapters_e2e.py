"""End-to-end CPU tests for the shipped Colab DFlash2 adapter (scripts/colab_prep/df2_colab_trainer.py).

Real PyTorch everywhere (tiny 4-stream Hyper-Connection target, real DF2Drafter forwards/backwards/optimizer);
the only monkeypatches are the Colab guard (cc.require_colab) and VM uptime for the two main() runs.
"""
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("yaml")
pytest.importorskip("safetensors")

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "scripts" / "colab_prep"
DF2 = ROOT / "scripts" / "speculative" / "dflash2_ft"
for p in (PREP, DF2):
    sys.path.insert(0, str(p))

import colab_common as cc  # noqa: E402
import colab_df2_block16_sweep as b16  # noqa: E402
import colab_selector_fit as sf  # noqa: E402
import df2_colab_trainer as dct  # noqa: E402
import df2_dump_format  # noqa: E402
from model_profile import load_model_profile  # noqa: E402

torch.set_num_threads(2)
V, H, S, L = 256, 64, 4, 4
TAPS = [0, 1, 2]
TINY = ["target.num_layers=4", f"target.hidden_size={H}", f"target.vocab_size={V}", "target.target_layer_ids=[0, 1, 2]",
        "target.mask_token_id=250", "target.pad_token_id=251", "target.eos_token_id=252",
        f"drafter.hidden_size={H}", "drafter.intermediate_size=128", "drafter.num_hidden_layers=2",
        "drafter.num_attention_heads=4", "drafter.num_key_value_heads=2", "drafter.head_dim=16",
        "drafter.selector_rank=32"]
TRAIN = {"lr": 3e-3, "grad_accum": 2, "anchors_per_record": 8, "warmup_steps": 2, "eval_anchors": 16,
         "seed": 11}


# ---------------------------------------------------------------------------------- tiny HC target
class TinyHCLayer(torch.nn.Module):
    """Causal 4-stream Hyper-Connection block: attention input = streams mixed by `attn_mix`."""

    def __init__(self, g):
        super().__init__()
        self.attn_mix = torch.nn.Parameter(torch.softmax(torch.randn(S, generator=g) * 2, 0))
        self.out_mix = torch.nn.Parameter(torch.randn(S, generator=g))
        self.lin = torch.nn.Linear(H, H)
        with torch.no_grad():
            self.lin.weight.copy_(torch.randn(H, H, generator=g) / H ** 0.5)
            self.lin.bias.zero_()

    def forward(self, x):                                  # [B, T, S, H]
        h = torch.einsum("btsh,s->bth", x, self.attn_mix)
        h = h.cumsum(1) / torch.arange(1, h.shape[1] + 1, dtype=h.dtype)[None, :, None]   # causal context
        y = torch.tanh(self.lin(h))
        return x + y[:, :, None, :] * self.out_mix[None, None, :, None]


class TinyTarget(torch.nn.Module):
    def __init__(self, seed=0, mixer=True):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(V, H)
        self.model.layers = torch.nn.ModuleList([TinyHCLayer(g) for _ in range(L)])
        self.model.norm = torch.nn.LayerNorm(H)
        self.lm_head = torch.nn.Linear(H, V, bias=False)
        with torch.no_grad():
            self.model.embed_tokens.weight.copy_(torch.randn(V, H, generator=g))
            self.lm_head.weight.copy_(torch.randn(V, H, generator=g) / H ** 0.5)
        if not mixer:
            for layer in self.model.layers:
                del layer.attn_mix
                layer.register_buffer("w", torch.full((S,), 1.0 / S))
                layer.forward = lambda x, layer=layer: TinyHCLayer.forward(
                    SimpleNamespace(attn_mix=layer.w, lin=layer.lin, out_mix=layer.out_mix), x)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids):
        x = self.model.embed_tokens(input_ids)[:, :, None, :].expand(-1, -1, S, -1).contiguous()
        for layer in self.model.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(x.mean(-2))))


def make_tiny_target():
    """module:factory spec target for the main() runs."""
    return TinyTarget(seed=0)


def prompts(n, seed, completion=None, length=10):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        p = {"id": f"p{i}", "prompt_tokens": [rng.randrange(0, 240) for _ in range(length)]}
        if completion is not None:
            p["completion_tokens"] = list(completion)
        out.append(p)
    return out


def manifest(name):
    return json.loads((PREP / "manifests" / f"{name}.manifest.json").read_text())


def trainer(data_manifest, target, **kw):
    kw = {"phase": 1, "profile_overrides": TINY, "init_dir": "synthetic", "data_manifest": data_manifest,
          "frozen": target, "device": "cpu", "total_steps": 20, "train": TRAIN, "resume_smoke_steps": 4} | kw
    return dct.make_block16_trainer(manifest("colab_df2_block16_sweep"), **kw)


@pytest.fixture(scope="module")
def captured(tmp_path_factory):
    root = tmp_path_factory.mktemp("cap")
    target = TinyTarget(seed=0)
    info = dct.capture_target_features_to_shard(target, prompts(6, 1), TAPS, root / "data" / "shard-00000",
                                                tap_source="attn_mix", hc_streams=S, max_new_tokens=24,
                                                hidden_size=H)
    return target, info


# ---------------------------------------------------------------------------------- (a) profile
def test_qwen4_35b_a3b_profile_geometry():
    p = load_model_profile(str(DF2 / "model_profile.yaml"), "qwen4_35b_a3b")
    t, d = p.target, p.drafter
    assert (t["num_layers"], t["hidden_size"], t["vocab_size"], t["hc_streams"]) == (40, 2048, 248320, 4)
    assert t["target_layer_ids"] == [19, 23, 27, 31, 35] and p.tap_layer_input_ids() == [20, 24, 28, 32, 36]
    assert (p.tap_source, t["target_feature"]) == ("attn_mix", "hc_mixed")
    assert (t["mask_token_id"], t["pad_token_id"], t["eos_token_id"]) == (248077, 248044, 248046)
    assert t["target_gguf"].endswith("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
    assert d["warm_start_from"] == "RadixArk/Qwen4-35B-A3B-Dflash2" and d["gguf_tensor_count"] == 81
    assert d["reference_gguf"].endswith("Qwen4-35B-A3B-DFlash2-BF16.gguf")
    c = p.to_df2_config()
    assert (c.hidden_size, c.intermediate_size, c.num_hidden_layers, c.num_attention_heads,
            c.num_key_value_heads, c.head_dim) == (2048, 6144, 5, 16, 2, 128)
    assert (c.rope_theta, c.rms_norm_eps, c.sliding_window, c.block_size) == (1e7, 1e-6, 2048, 16)
    assert (c.conv_kernel_size, c.conv_group_size, c.selector_rank, c.selector_top_k) == (2, 16, 256, 16)
    assert (c.target_hidden_size, c.mask_token_id, c.vocab_size) == (2048, 248077, 248320)
    assert dct.profile_name_for("Qwen/Qwen4-35B-A3B") == "qwen4_35b_a3b"
    for bad in (["target.tap_source=bogus"], ["target.target_feature=hc_mean"], ["target.hc_streams=1"]):
        with pytest.raises(ValueError):
            load_model_profile(str(DF2 / "model_profile.yaml"), "qwen4_35b_a3b", overrides=bad)
    for name in ("qwen38_27b", "qwen38_flash_next", "qwen4_27b"):   # untouched
        load_model_profile(str(DF2 / "model_profile.yaml"), name)


def test_profile_matches_reference_gguf_when_present():
    ref = Path(load_model_profile(str(DF2 / "model_profile.yaml"), "qwen4_35b_a3b").drafter["reference_gguf"])
    gguf = pytest.importorskip("gguf")
    if not ref.exists():
        pytest.skip("reference GGUF not on this host")
    import gguf_to_hf
    r = gguf.GGUFReader(str(ref))
    cfg = gguf_to_hf.config_from_gguf(r, 16)
    prof = load_model_profile(str(DF2 / "model_profile.yaml"), "qwen4_35b_a3b")
    c = prof.to_df2_config()
    assert len(r.tensors) == 81
    assert cfg["dflash_config"]["target_layer_ids"] == c.target_layer_ids
    assert (cfg["hidden_size"], cfg["intermediate_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"],
            cfg["vocab_size"], cfg["target_hidden_size"]) == (2048, 6144, 16, 2, 248320, 2048)
    assert r.fields["dflash.target_feature"].contents() == "hc_mixed"


# ---------------------------------------------------------------------------------- (b) capture + exact resume
def test_capture_shard_attn_mix_and_fail_closed(captured, tmp_path):
    target, info = captured
    assert df2_dump_format.check(info["shard_dir"]) == []
    assert info["tap_source_used"] == ["attn_mix"] and info["n_records"] == 6
    man = json.loads(Path(info["shard_dir"], "manifest.json").read_text())
    assert man["taps"] == [1, 2, 3] and man["n_embd"] == H and man["has_final"] and "sha256" in man
    dm = json.loads(Path(info["data_manifest"]).read_text())
    assert dm["format"] == dct.DATA_MANIFEST_FORMAT and dm["shards"] == ["shard-00000"]
    # attn_mix uses the consuming layer's stream mix, which differs from the stream mean
    mean = dct.capture_target_features_to_shard(target, prompts(6, 1), TAPS, tmp_path / "m" / "shard-00000",
                                                tap_source="mean", hc_streams=S, max_new_tokens=24, hidden_size=H)
    a = df2_dump_format.Shard(info["shard_dir"]).record(0)
    b = df2_dump_format.Shard(mean["shard_dir"]).record(0)
    assert (a["tokens"] == b["tokens"]).all() and not (a["feats"] == b["feats"]).all()
    # tap feature equals a hand-computed mix of layer-1 input streams with layer-1's attn_mix
    ids = torch.tensor([a["tokens"].tolist()])
    with torch.no_grad():
        x = target.model.embed_tokens(ids)[:, :, None, :].expand(-1, -1, S, -1)
        x = target.model.layers[0](x)
        want = torch.einsum("btsh,s->bth", x, target.model.layers[1].attn_mix)[0]
    got = torch.from_numpy(a["feats"][:, :H])
    assert torch.allclose(got, want, atol=2e-2, rtol=1e-2)
    with pytest.raises(cc.GateError, match="attn_mix"):
        dct.capture_target_features_to_shard(TinyTarget(mixer=False), prompts(1, 1), TAPS, tmp_path / "x" / "s",
                                             tap_source="attn_mix", hc_streams=S, max_new_tokens=4, hidden_size=H)


def test_trainer_20_step_resume_bit_identical(captured, tmp_path):
    target, info = captured
    a = trainer(info["data_manifest"], target)
    assert cc.run_session(a, cc.CheckpointStore(tmp_path / "a", {}), 20, 1e9) == "COMPLETE"
    b = trainer(info["data_manifest"], target)
    store = cc.CheckpointStore(tmp_path / "b", {"data": "x"})
    cc.run_session(b, store, 10, 1e9)
    torch.manual_seed(999)
    random.seed(999)
    c = trainer(info["data_manifest"], target)
    assert cc.run_session(c, store, 20, 1e9) == "COMPLETE"
    assert len(a._loss_log) == 20 and len(c._loss_log) == 10
    assert a._loss_log[10:] == c._loss_log                       # steps 11-20, bit-identical floats
    assert a._loss_log[:10] == b._loss_log
    sa, sc = a.model.state_dict(), c.model.state_dict()
    assert all(torch.equal(sa[k], sc[k]) for k in sa)
    assert a.state_blobs()["optimizer"] == c.state_blobs()["optimizer"]
    cur_a, cur_c = json.loads(a.state_blobs()["data_cursor"]), json.loads(c.state_blobs()["data_cursor"])
    for k in ("step", "epoch", "cursor_idx", "record_order", "data_rng", "curriculum_rng"):
        assert cur_a[k] == cur_c[k]
    assert len(set(a._loss_log)) > 1 and all(map(lambda x: x == x, a._loss_log))
    assert set(a.state_blobs()) == set(cc.STATE_KEYS) - {"rng"}


def test_speczip_shards_train(captured, tmp_path):
    pytest.importorskip("speczip_codec")
    target, info = captured
    try:
        df2_dump_format.compress_shard_to_speczip(info["shard_dir"], str(tmp_path / "shard-00000"))
    except Exception as exc:  # noqa: BLE001 -- codec cannot fit this tiny shard
        pytest.skip(f"speczip codec fit unavailable on tiny data: {exc}")
    assert df2_dump_format.check(str(tmp_path / "shard-00000")) == []
    for direct in (False, True):
        t = trainer(str(tmp_path), target, train=TRAIN | {"speczip_direct": direct})
        out = [t.train_step() for _ in range(3)]
        assert all(abs(o["loss"]) < float("inf") for o in out)


# ---------------------------------------------------------------------------------- (c) evaluate + GGUF export
def test_evaluate_and_gguf_export(captured, tmp_path):
    gguf = pytest.importorskip("gguf")
    import gguf_to_hf
    import verify_drafter_gguf
    target, info = captured
    t = trainer(info["data_manifest"], target)
    for _ in range(6):
        t.train_step()
    metrics = t.evaluate()
    for k in ("finite_loss", "resume_smoke_pass", "peak_vram_frac", "slots_1_7_acceptance_drop",
              "accepted_per_round_ratio_b16_over_b8", "projected_full_g4h"):
        assert k in metrics, k
    assert metrics["finite_loss"] is True and metrics["resume_smoke_pass"] is True
    assert 0 < metrics["peak_vram_frac"] <= 1 and metrics["projected_full_g4h"] > 0
    assert len(metrics["slots_1_7_acceptance_b16"]) == 7 and metrics["e0"]["n_rounds"] > 0
    decision, failed = b16.decide(metrics, manifest("colab_df2_block16_sweep")["phase1"]["go_gate"])
    assert decision in ("GO", "DROP") and set(failed) <= {"slots_1_7", "accepted_per_round"}
    json.dumps(metrics)
    m = manifest("colab_df2_block16_sweep")
    for quant in ("BF16", "Q8_0"):
        path = Path(t.export_gguf(tmp_path / f"df2-block16-{quant}.gguf", quant=quant))
        meta = cc.read_gguf_metadata(path)
        cc.require_block16(meta)
        assert meta["general.architecture"] == "dflash" and meta["dflash.target_feature"] == "hc_mixed"
        assert verify_drafter_gguf.check(str(path), 16, None) == []
        receipt = json.loads(cc.export_contract(path, m).read_text())
        assert receipt["sha256"] == cc.sha256_file(path)
        r = gguf.GGUFReader(str(path))
        assert len(r.tensors) == 6 + 15 * 2
        assert [int(x) for x in r.fields["dflash.target_layers"].contents()] == [1, 2, 3]
        hf = json.loads((tmp_path / f"df2-block16-{quant}-hf" / "config.json").read_text())
        assert hf["dflash_config"]["block_size"] == 16
    # BF16 GGUF -> gguf_to_hf -> same bf16 tensors as the trained model
    out = tmp_path / "rt"
    assert gguf_to_hf.main([str(tmp_path / "df2-block16-BF16.gguf"), str(out)]) == 0
    from safetensors.torch import load_file
    back = load_file(str(out / "model.safetensors"))
    sd = t.model.state_dict()
    assert set(back) == set(sd)
    assert all(torch.equal(back[k], sd[k].to(torch.bfloat16)) for k in sd)
    assert json.loads((out / "config.json").read_text())["dflash_config"]["block_size"] == 16


def test_gguf_fallback_writer_without_gguf(captured, tmp_path, monkeypatch):
    target, info = captured
    t = trainer(info["data_manifest"], target)
    monkeypatch.setitem(sys.modules, "gguf", None)              # simulate a runtime without gguf-py
    path = tmp_path / "fb.gguf"
    got = dct.write_drafter_gguf(t.model, path, profile=t.profile, block_size=16, quant="Q8_0")
    assert got["writer"] == "fallback" and got["quant"] == "BF16"
    assert dct.verify_exported_gguf(path, 16, n_layers=2)["n_tensors"] == 36
    monkeypatch.delitem(sys.modules, "gguf")
    gguf = pytest.importorskip("gguf")
    import verify_drafter_gguf
    assert verify_drafter_gguf.check(str(path), 16, None) == []
    r = gguf.GGUFReader(str(path))
    by = {x.name: x for x in r.tensors}
    import gguf_to_hf
    sd = t.model.state_dict()
    w = torch.from_numpy(gguf_to_hf.tensor_f32(by["blk.1.ffn_down.weight"]).copy())
    assert torch.equal(w.to(torch.bfloat16), sd["model.layers.1.mlp.down_proj.weight"].to(torch.bfloat16))


# ---------------------------------------------------------------------------------- (d) selector lattice + parity
def _drafter_dir(target, tmp_path):
    import train_df2
    prof = dct.load_profile("qwen4_35b_a3b", TINY)
    c = dct.config_for(prof, None, None, 8)
    emb, out = dct.load_frozen_embeddings(target, c.vocab_size, c.hidden_size)
    model = dct.build_drafter(c, None, emb, out, random_init_seed=3)
    d = tmp_path / "drafter-hf"
    d.mkdir()
    train_df2.save_hf(model, {"model": {"init_dir": str(tmp_path / "none")}}, str(d))
    return d


def test_selector_capture_parity_and_resume(tmp_path):
    target = TinyTarget(seed=0)
    ddir = _drafter_dir(target, tmp_path)
    drafter = dct.load_drafter(ddir, target, profile_name="qwen4_35b_a3b", block_size=8, profile_overrides=TINY)
    geo = dct.capture_selector_lattice_and_parity(target, drafter, prompts(4, 2), TAPS, tmp_path / "lat.pt",
                                                  tmp_path / "par.jsonl", block_size=8, top_k=16,
                                                  tap_source="attn_mix", hc_streams=S, max_new_tokens=20,
                                                  hidden_size=H, max_anchors_per_prompt=12)
    assert geo["parity_mismatches"] == 0 and geo["n_parity"] == geo["n_lattice"] > 0
    pre = sf.verify_candidate_lattice_preflight(geo, "qwen4_35b_a3b")
    assert pre["passed"] and pre["selector_top_k"] == 16
    assert sf.verify_candidate_lattice_preflight(sf.drafter_geometry(ddir), "qwen4_35b_a3b")["passed"]
    records = [json.loads(ln) for ln in (tmp_path / "par.jsonl").read_text().splitlines()]
    assert sf.verify_offline_server_parity(records)["mismatches"] == 0
    lat = torch.load(tmp_path / "lat.pt", weights_only=True)
    n = geo["n_lattice"]
    assert tuple(lat["hidden"].shape) == (n, 7, H) and tuple(lat["cand"].shape) == (n, 7, 16)
    assert tuple(lat["unary"].shape) == (n, 7, 16) and tuple(lat["anchor_token"].shape) == (n,)
    # parity records reflect the real target verify: live count equals the replayed draft/target prefix match
    assert any(r["live_accepted_count"] < 7 for r in records)
    base = sf.load_base_selector(ddir)
    m = manifest("colab_selector_fit")

    def fit(root, steps):
        return sf.train_selector_with_checkpoints(base, lat, records, root, m, total_steps=steps)

    assert fit(tmp_path / "a", 20)["status"] == "COMPLETE"
    assert fit(tmp_path / "b", 10)["status"] == "COMPLETE"
    resumed = fit(tmp_path / "b", 20)
    assert resumed["status"] == "COMPLETE"
    sa = (tmp_path / "a" / "export" / "selector.safetensors").read_bytes()
    sb = (tmp_path / "b" / "export" / "selector.safetensors").read_bytes()
    assert sa == sb
    tampered = [dict(records[0], live_accepted_count=records[0]["live_accepted_count"] + 1)] + records[1:]
    with pytest.raises(cc.GateError, match="parity"):
        sf.train_selector_with_checkpoints(base, lat, tampered, tmp_path / "c", m, total_steps=2)


# ---------------------------------------------------------------------------------- (e) main() end to end
def test_block16_main_phase1_go_phase2_export(tmp_path, monkeypatch):
    pytest.importorskip("gguf")
    monkeypatch.setattr(cc, "require_colab", lambda env=None: "TinyCPU, 0 MiB")
    monkeypatch.setattr(cc, "vm_uptime_s", lambda: 0.0)           # fresh Colab VM (this host's uptime is days)
    root = tmp_path / "run"
    rows = prompts(5, 3, completion=[7] * 40, length=8)               # replay: target continuation is constant
    pfile = tmp_path / "prompts.jsonl"
    pfile.write_text("".join(json.dumps(r) + "\n" for r in rows))
    kwargs = json.dumps({"profile_overrides": TINY, "init_dir": "synthetic", "resume_smoke_steps": 4,
                         "train": TRAIN | {"lr": 1e-2, "grad_accum": 1, "anchors_per_record": 16}})
    common = ["--drive-root", str(root), "--device", "cpu", "--trainer-kwargs", kwargs,
              "--target-model", "test_colab_df2_adapters_e2e:make_tiny_target"]
    with pytest.raises(cc.GateError, match="Phase 1"):
        b16.main(["--phase", "2", "--total-steps", "4"] + common)
    assert b16.main(["--phase", "1", "--total-steps", "40", "--capture-prompts", str(pfile)] + common) == 0
    receipt = json.loads((root / "phase1_decision.json").read_text())
    assert receipt["metrics"]["resume_smoke_pass"] is True and receipt["metrics"]["finite_loss"] is True
    assert receipt["decision"] == "GO", receipt["failed"]
    assert receipt["metrics"]["accepted_per_round_ratio_b16_over_b8"] > 1.0
    dm = json.loads((root / "data" / "data_manifest.json").read_text())
    assert dm["val_shards"] == ["val-00000"] and dm["tap_source"] == ["attn_mix"]
    assert b16.main(["--phase", "2", "--total-steps", "4"] + common) == 0      # reuses <root>/data
    gguf = root / "df2-block16-Q8_0.gguf"
    assert cc.read_gguf_metadata(gguf)["dflash.block_size"] == 16
    assert (root / "df2-block16-Q8_0.gguf.sha256").exists() and (root / "df2-block16-Q8_0.gguf.validation.json").exists()
    import verify_drafter_gguf
    assert verify_drafter_gguf.check(str(gguf), 16, None) == []


def test_selector_main_auto_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "require_colab", lambda env=None: "TinyCPU, 0 MiB")
    monkeypatch.setattr(cc, "vm_uptime_s", lambda: 0.0)           # fresh Colab VM (this host's uptime is days)
    ddir = _drafter_dir(TinyTarget(seed=0), tmp_path)
    pfile = tmp_path / "prompts.jsonl"
    pfile.write_text("".join(json.dumps(r) + "\n" for r in prompts(3, 4)))
    root = tmp_path / "sel"
    argv = ["--drafter-id", str(ddir), "--target-model", "test_colab_df2_adapters_e2e:make_tiny_target",
            "--capture-prompts", str(pfile), "--drive-root", str(root), "--device", "cpu", "--total-steps", "6",
            "--max-new-tokens", "16"] + [x for o in TINY for x in ("--profile-override", o)]
    assert sf.main(argv) == 0
    cap = json.loads((root / "capture" / "capture.json").read_text())
    assert cap["parity_mismatches"] == 0 and cap["selector_top_k"] == 16
    assert (root / "export" / "selector.safetensors").exists() and (root / "export" / "SHA256SUMS").exists()
    with pytest.raises(cc.GateError, match="capture-prompts"):
        sf.main(["--drafter-id", str(ddir), "--drive-root", str(tmp_path / "z"), "--device", "cpu"])
    with pytest.raises(cc.GateError, match="legacy 27B"):
        sf.main(["--drafter-id", "z-lab/Qwen3.8-27B-DFlash2", "--capture-prompts", str(pfile)])
