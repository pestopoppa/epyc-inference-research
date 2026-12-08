import copy
import json
import py_compile
import random
import struct
import sys
from pathlib import Path

import pytest

PREP = Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
sys.path.insert(0, str(PREP))

import colab_common as cc  # noqa: E402
import colab_df2_block16_sweep as b16  # noqa: E402
import colab_df2_ft1_qwen4_realign as ft1  # noqa: E402
import colab_flashhead_qwen4_cluster_fit as fh  # noqa: E402
import colab_selector_fit as sf  # noqa: E402
import make_notebooks  # noqa: E402
import validate_colab_package as val  # noqa: E402


def manifest(name):
    return json.loads((PREP / "manifests" / f"{name}.manifest.json").read_text())


def test_packages_validate_and_compile(tmp_path):
    assert val.validate_all() == []
    for p in PREP.glob("*.py"):
        py_compile.compile(str(p), cfile=str(tmp_path / (p.name + "c")), doraise=True)


def test_validator_rejects_broken_manifests():
    m = copy.deepcopy(manifest("colab_df2_block16_sweep"))
    del m["export"]["metadata"]["dflash.block_size"]
    assert val.validate_manifest(m)
    m = copy.deepcopy(manifest("colab_df2_ft1_qwen4_realign"))
    m["target"]["model_id"] = "Qwen/Qwen3.8-27B"
    m["checkpoint"]["session_stop_h"] = 24
    assert len(val.validate_manifest(m)) == 2


def test_qwen4_enforced():
    ft1.preflight(ft1.parse_args([]))
    legacy = ["--target-id", "Qwen/Qwen3.8-27B"]
    with pytest.raises(cc.GateError, match="legacy 27B"):
        ft1.preflight(ft1.parse_args(legacy))
    ft1.preflight(ft1.parse_args(legacy + ["--allow-legacy-27b"]))
    with pytest.raises(cc.GateError):
        cc.check_target(["Qwen/Qwen3.6-35B-A3B"])
    with pytest.raises(cc.GateError, match="P1"):
        ft1.preflight(ft1.parse_args(["--drafter", "mtp_1207"]))


def test_no_local_execution():
    with pytest.raises(cc.GateError):
        cc.require_colab(env={})


def gguf_bytes(block):
    kvs = b""
    if block is not None:
        key = b"dflash.block_size"
        kvs = struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, block)
    return b"GGUF" + struct.pack("<IQQ", 3, 0, int(block is not None)) + kvs


@pytest.mark.parametrize("block", [None, 8, 16])
def test_block16_export_guard(tmp_path, block):
    path = tmp_path / "x.gguf"
    path.write_bytes(gguf_bytes(block))
    m = manifest("colab_df2_block16_sweep")
    if block != 16:
        with pytest.raises(cc.GateError):
            cc.export_contract(path, m)
        return
    receipt = json.loads(cc.export_contract(path, m).read_text())
    assert [r["device"] for r in receipt["receipts"]] == ["MI210", "ZEN5"]
    assert receipt["sha256"] == cc.sha256_file(path)


def test_go_gate(tmp_path):
    gate = manifest("colab_df2_block16_sweep")["phase1"]["go_gate"]
    good = {"finite_loss": True, "resume_smoke_pass": True, "peak_vram_frac": 0.6,
            "slots_1_7_acceptance_drop": 0.01, "accepted_per_round_ratio_b16_over_b8": 1.1,
            "projected_full_g4h": 24}
    assert b16.decide(good, gate) == ("GO", [])
    assert b16.decide({}, gate)[0] == "DROP"
    assert b16.decide(good | {"projected_full_g4h": 40}, gate)[0] == "DROP"
    with pytest.raises(cc.GateError):
        b16.read_decision(tmp_path)
    (tmp_path / "phase1_decision.json").write_text(json.dumps({"decision": "GO", "metrics": {}}))
    with pytest.raises(cc.GateError):
        b16.read_decision(tmp_path)


class Toy:
    def __init__(self):
        self.w, self.cursor = 0.0, 0

    def train_step(self):
        self.w += random.random()
        self.cursor += 1
        return {"epoch": self.cursor // 8, "loss": self.w, "val_kl": 1 / self.cursor}

    def state_blobs(self):
        blobs = {k: b"-" for k in cc.STATE_KEYS if k != "rng"}
        return blobs | {"model": repr(self.w).encode(), "data_cursor": str(self.cursor).encode()}

    def load_blobs(self, b):
        self.w, self.cursor = float(b["model"]), int(b["data_cursor"])


def test_checkpoint_resume_round_trip(tmp_path):
    random.seed(7)
    straight = Toy()
    assert cc.run_session(straight, cc.CheckpointStore(tmp_path / "a", {}), 20, 16) == "COMPLETE"
    random.seed(7)
    store = cc.CheckpointStore(tmp_path / "b", {"data": "x"})
    cc.run_session(Toy(), store, 10, 16)
    random.seed(999)
    resumed = Toy()
    cc.run_session(resumed, store, 20, 16)
    assert (resumed.w, resumed.cursor) == (straight.w, straight.cursor)
    progress, _ = store.load()
    assert progress["step"] == 20 and progress["epoch"] == 2 and progress["best_val_kl"] == 1 / 20
    with pytest.raises(cc.GateError, match="binding"):
        cc.CheckpointStore(tmp_path / "b", {"data": "y"}).load()
    (tmp_path / "b" / store.latest() / "model.bin").write_bytes(b"corrupt")
    with pytest.raises(cc.GateError, match="sha256"):
        store.load()


def test_wall_clock_stop_and_periodic_saves(tmp_path):
    now = [0.0]

    class Slow(Toy):
        def train_step(self):
            now[0] += 1700
            return super().train_step()

    saves = []
    store = cc.CheckpointStore(tmp_path, {}, sync_hook=saves.append)
    status = cc.run_session(Slow(), store, 1000, 100, clock=lambda: now[0])
    assert status == "SESSION_STOP" and now[0] < cc.SESSION_STOP_H * 3600
    assert len(saves) > 30 and len(list(tmp_path.glob("gen-*"))) == 2


FLASH = "colab_flashhead_qwen4_cluster_fit"


def test_flashhead_package_valid(tmp_path):
    m = manifest(FLASH)
    assert val.validate_manifest(m) == []
    py_compile.compile(str(PREP / f"{FLASH}.py"), cfile=str(tmp_path / "f.pyc"), doraise=True)
    nb = json.loads((PREP / f"{FLASH}.ipynb").read_text())
    assert nb["nbformat"] == 4 and nb == make_notebooks.to_notebook((PREP / f"{FLASH}.py").read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "cell", "exec")
    assert fh.bytes_per_pos(m["cluster"], 2048) == m["cluster"]["screen"]["bytes_per_pos"]


def test_flashhead_rejects_fp32_c15520():
    m = manifest(FLASH)
    m["cluster"] |= {"centroid_dtype": "fp32", "n_clusters": 15520, "block_size": 16}
    assert any("15520" in e for e in val.validate_manifest(m))
    assert val.validate_manifest(m, allow_fp32_c15520=True) == []
    for key, bad in (("centroid_dtype", "fp32"), ("n_clusters", 15520), ("block_size", 16), ("probe_k", 256)):
        broken = manifest(FLASH)
        broken["cluster"][key] = bad
        assert val.validate_manifest(broken), key
    for section, key, bad in (("provenance", "sha256", "0" * 64), ("gate", "min_top1_margin", 0),
                              ("checkpoint", "session_stop_h", 24)):
        broken = manifest(FLASH)
        broken[section][key] = bad
        assert val.validate_manifest(broken), key


def test_flashhead_go_drop_gate():
    gate = manifest(FLASH)["gate"]
    good = {"flash": {"top1": 0.983, "high_id_top1": 0.94, "multilingual_top1": 0.97},
            "svd": {"top1": 0.9717, "high_id_top1": 0.9276, "multilingual_top1": 0.9624},
            "n_vectors": 1600, "n_prompts": 24, "heldout_disjoint_from_screen": True,
            "bytes_per_pos": 51575104}
    assert fh.decide(good, gate) == ("GO", [])
    for top1 in (0.9717, 0.96, 0.9730):   # tie, worse, not clearly better
        assert fh.decide(good | {"flash": good["flash"] | {"top1": top1}}, gate) == ("DROP", ["top1"])
    assert fh.decide(good | {"bytes_per_pos": 127_000_000}, gate) == ("DROP", ["size"])
    screen_multi = good["flash"] | {"multilingual_top1": 0.9543}
    assert fh.decide(good | {"flash": screen_multi}, gate) == ("DROP", ["multilingual_top1"])
    assert fh.decide(good | {"heldout_disjoint_from_screen": False}, gate)[0] == "DROP"
    assert fh.decide({}, gate)[0] == "DROP"


def test_flashhead_resume_and_export(tmp_path):
    """Torch-free stand-in for ClusterFit: same state keys through the 24h store, then the export."""
    class Fit(Toy):
        def train_step(self):
            return super().train_step() | {"val_kl": None}

    random.seed(3)
    straight = Fit()
    cc.run_session(straight, cc.CheckpointStore(tmp_path / "a", {}), 20, 2)
    random.seed(3)
    store = cc.CheckpointStore(tmp_path / "b", {"weights": "x"})
    cc.run_session(Fit(), store, 10, 2)
    random.seed(11)
    resumed = Fit()
    assert cc.run_session(resumed, store, 20, 2) == "COMPLETE"
    assert (resumed.w, resumed.cursor) == (straight.w, straight.cursor)
    m = manifest(FLASH)
    files = {n: n.encode() for n in m["export"]["files"]}
    receipt = json.loads(fh.export_artifacts(tmp_path / "x", files, m, {"decision": "DROP"}).read_text())
    for name, digest in receipt["sha256"].items():
        assert cc.sha256_file(tmp_path / "x" / name) == digest
    with pytest.raises(cc.GateError):
        fh.export_artifacts(tmp_path / "y", {}, m, {"decision": "GO"})


def test_flashhead_real_fit_resume(tmp_path):
    torch = pytest.importorskip("torch")
    cfg = manifest(FLASH)["cluster"] | {"n_clusters": 8, "block_size": 4, "probe_k": 8}
    w = torch.randn(32, 16, generator=torch.Generator().manual_seed(1))
    straight = fh.ClusterFit(w, cfg)
    cc.run_session(straight, cc.CheckpointStore(tmp_path / "a", {}), 4, 2)
    store = cc.CheckpointStore(tmp_path / "b", {})
    cc.run_session(fh.ClusterFit(w, cfg), store, 2, 2)
    resumed = fh.ClusterFit(w, cfg)
    cc.run_session(resumed, store, 4, 2)
    q, scales, index = resumed.artifacts()
    assert torch.equal(index, straight.artifacts()[2]) and q.dtype == torch.int8
    assert sorted(index.flatten().tolist()) == list(range(32))
    base = {"rank": 16, "shortlist": 32}
    got = fh.evaluate(w, w[:5], ["multilingual"] * 5, q, scales, index, cfg, base)
    assert got["flash"]["top1"] == got["svd"]["top1"] == 1.0


SELECTOR = "colab_selector_fit"


def test_selector_package_valid():
    assert val.validate_all() == []
    assert len(list((PREP / "manifests").glob("*.manifest.json"))) == 4
    assert len(make_notebooks.SCRIPTS) == 4 and f"{SELECTOR}.py" in make_notebooks.SCRIPTS
    for script in make_notebooks.SCRIPTS:
        assert val.validate_script(PREP / script) == []
        assert (PREP / script).with_suffix(".ipynb").read_text() == make_notebooks.render(script)
    for cell in json.loads((PREP / f"{SELECTOR}.ipynb").read_text())["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "cell", "exec")


@pytest.mark.parametrize("section,key,bad", [
    ("parity_gate", "max_mismatches", 1), ("selector", "top_k", 8),
    ("local_validation", "heldout_acceptance_delta_min", 0.01), ("local_validation", "decode_speedup_min", 1.04),
    ("local_validation", "prefill_ratio_min", 0.97), ("local_validation", "inside_aa_band", False),
    ("budget_g4h", "ceiling_g4h", 13), ("export", "sha256", False), ("grounding", "lb95", 0.3),
    ("target", "preflight_lattice_check", {})])
def test_selector_validator_catches_violations(section, key, bad):
    m = manifest(SELECTOR)
    assert val.validate_selector_fit(m) == []
    m[section][key] = bad
    assert val.validate_selector_fit(m) and val.validate_manifest(m)


def geometry(**kw):
    return {"selector_top_k": 16, "selector_rank": 256, "vocab_size": 248320, "hidden_size": 2048,
            "has_candidate_selector": True, "tensor_names": list(sf.TENSORS)} | kw


def test_selector_lattice_preflight():
    for target, hidden in (("qwen4_35b_a3b", 2048), ("qwen38_27b_dflash2", 5120)):
        assert sf.verify_candidate_lattice_preflight(geometry(hidden_size=hidden), target)["passed"]
    for bad in ({"selector_top_k": 8}, {"selector_top_k": None}, {"has_candidate_selector": False},
                {"selector_rank": 0}, {"vocab_size": 0}, {"hidden_size": None},
                {"tensor_names": list(sf.TENSORS[:2])}):
        with pytest.raises(cc.GateError, match="--target qwen38_27b_dflash2"):
            sf.verify_candidate_lattice_preflight(geometry(**bad), "qwen4_35b_a3b")
    with pytest.raises(cc.GateError):
        sf.verify_candidate_lattice_preflight({}, "qwen38_27b_dflash2")
    assert sf.parse_args([]).target == "qwen4_35b_a3b"


PARITY = [{"draft_tokens": [1, 2, 3], "target_tokens": [1, 2, 9], "live_accepted_count": 2},
          {"selected_tokens": [4, 5], "target_tokens": [4, 5], "live_accepted_count": 2}]


def test_selector_parity_gate(tmp_path):
    assert sf.verify_offline_server_parity(PARITY) == {
        "passed": True, "total_steps": 2, "mismatches": 0, "first_mismatch": None}
    off = [PARITY[0], PARITY[1] | {"live_accepted_count": 1}]
    for bad in (off, [], [{"draft_tokens": [1], "target_tokens": [1]}]):
        with pytest.raises(cc.GateError):
            sf.verify_offline_server_parity(bad)
        with pytest.raises(cc.GateError):   # nothing is fitted or written before the gate
            sf.train_selector_with_checkpoints({}, {}, bad, tmp_path / "r", manifest(SELECTOR))
    assert not (tmp_path / "r").exists()


def selector_receipt():
    row = {"acceptance_delta": 0.02, "decode_ratio": 1.05, "prefill_ratio": 0.98, "kld_mean": 0.005,
           "inside_aa_band": True, "abba_cycles": 3}
    return {"parity_mismatches": 0, "receipts": [row | {"device": d} for d in ("MI210", "ZEN5")]}


def test_selector_go_drop_gate():
    assert sf.evaluate_selector_fit_gate(selector_receipt()) == {"decision": "GO", "failed": []}
    assert sf.evaluate_selector_fit_gate(selector_receipt() | {"parity_mismatches": 1})["decision"] == "DROP"
    for device in (0, 1):
        for key, bad in (("acceptance_delta", 0.019), ("decode_ratio", 1.049), ("prefill_ratio", 0.979),
                         ("kld_mean", 0.006), ("inside_aa_band", False), ("abba_cycles", 2),
                         ("decode_ratio", None), ("decode_ratio", float("inf"))):
            r = selector_receipt()
            r["receipts"][device][key] = bad
            got = sf.evaluate_selector_fit_gate(r)
            assert got["decision"] == "DROP" and got["failed"] == [f"{r['receipts'][device]['device']}:{key}"]
    r = selector_receipt()
    r["receipts"].pop()
    assert sf.evaluate_selector_fit_gate(r)["failed"] == ["ZEN5:receipt"]
    assert sf.evaluate_selector_fit_gate({})["decision"] == "DROP"


def test_selector_safetensors_writer(tmp_path):
    path = tmp_path / "x.safetensors"
    path.write_bytes(sf.safetensors_bytes({"b": ([1], b"\1\0\0\0"), "a": ([2], bytes(8))}))
    header, base = sf.read_safetensors_header(path)
    assert header["b"]["data_offsets"] == [8, 12] and base % 8 == 0
    assert path.read_bytes()[base + 8:] == b"\1\0\0\0"
    with pytest.raises(cc.GateError):
        sf.safetensors_bytes({"a": ([2], bytes(4))})


def synthetic_selector(torch, vocab=64, rank=8, hidden=12, n=24, slots=7):
    g = torch.Generator().manual_seed(5)
    base = {name: torch.randn(shape, generator=g) * 0.1
            for name, shape in zip(sf.TENSORS, ((vocab, rank), (vocab, rank), (rank, hidden)))}
    # ids stay below 48 so rows 48.. must come back untouched
    cand = torch.stack([torch.randperm(48, generator=g)[:16] for _ in range(n * slots)]).reshape(n, slots, 16)
    lattice = {"hidden": torch.randn(n, slots, hidden, generator=g), "cand": cand,
               "unary": torch.randn(n, slots, 16, generator=g), "anchor_token": cand[:, 0, 0],
               "labels": cand[..., 3].clone(), "valid": torch.ones(n, slots, dtype=torch.bool)}
    return base, lattice


def test_selector_resume_tamper_and_export(tmp_path):
    torch = pytest.importorskip("torch")
    base, lattice = synthetic_selector(torch)
    m = manifest(SELECTOR)
    m["selector"] |= {"batch_size": 5, "lr": 0.01}

    def fit(root, steps, lat=lattice):
        return sf.train_selector_with_checkpoints(base, lat, PARITY, root, m, total_steps=steps)

    straight = fit(tmp_path / "a", 20)
    fit(tmp_path / "b", 10)
    torch.manual_seed(999)
    resumed = fit(tmp_path / "b", 20)
    assert resumed["status"] == "COMPLETE" and resumed["head"].epoch > 0
    out = tmp_path / "b" / "export"
    assert (out / "selector.safetensors").read_bytes() == (tmp_path / "a/export/selector.safetensors").read_bytes()
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert cc.sha256_file(out / name) == digest
    layout = json.loads((out / "projection_layout.json").read_text())
    assert layout["top_k"] == 16 and layout["tensors"][sf.TENSORS[2]] == [8, 12]
    receipt = json.loads(straight["export"].read_text())
    assert [r["device"] for r in receipt["receipts"]] == ["MI210", "ZEN5"]
    assert sf.evaluate_selector_fit_gate(receipt)["decision"] == "DROP"   # unfilled template
    exported = sf.load_base_selector(out)
    for name in sf.TENSORS[:2]:
        assert torch.equal(exported[name][48:], base[name][48:])
        assert not torch.equal(exported[name], base[name])
    with pytest.raises(cc.GateError, match="binding"):
        fit(tmp_path / "b", 20, lattice | {"unary": lattice["unary"] + 1})
    store = tmp_path / "b" / "ckpt"
    assert len(list(store.glob("gen-*"))) == 2
    (store / (store / "LATEST").read_text() / "candidate_vocab_map.bin").write_bytes(b"corrupt")
    with pytest.raises(cc.GateError, match="sha256"):
        fit(tmp_path / "b", 30)


def test_selector_loss_matches_df2_model(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(PREP.parent / "speculative" / "dflash2_ft"))
    import df2_model

    c = df2_model.DF2Config(hidden_size=12, vocab_size=64, selector_rank=8, target_layer_ids=[0])
    base, _ = synthetic_selector(torch)
    g = torch.Generator().manual_seed(9)
    head_w = torch.randn(64, 12, generator=g)
    tiny = df2_model.DF2Config(**(c.__dict__ | {"intermediate_size": 16, "num_hidden_layers": 1,
                                                  "num_attention_heads": 2, "num_key_value_heads": 1,
                                                  "head_dim": 8, "target_hidden_size": 12,
                                                  "conv_group_size": 4, "mask_token_id": 0}))
    model = df2_model.DF2Drafter(tiny, torch.randn(64, 12, generator=g), head_w)
    model.load_state_dict(base, strict=False)
    h = torch.randn(3, 8, 12, generator=g)
    monkeypatch.setattr(model, "forward", lambda *a, **k: h)
    tokens = torch.randint(0, 64, (30,), generator=g)
    anchors = torch.tensor([0, 9, 18])
    lab = tokens[anchors[:, None] + torch.arange(1, 8)]
    unary, cand = model.logits(h[:, 1:]).topk(16, -1)
    lab[:, ::2] = cand[:, ::2, 5]          # guarantee some labels sit inside the lattice
    tokens[anchors[:, None] + torch.arange(1, 8)] = lab
    _, stats = model.loss(torch.zeros(30, 12), tokens, anchors, 8, gamma=7.0)
    lattice = {"hidden": h[:, 1:], "cand": cand, "unary": unary, "anchor_token": tokens[anchors],
               "labels": lab, "valid": torch.ones(3, 7, dtype=torch.bool)}
    head = sf.SelectorHead(base, lattice, manifest(SELECTOR)["selector"])
    assert head.loss(torch.arange(3)).item() == pytest.approx(stats["selector"], rel=1e-5)
