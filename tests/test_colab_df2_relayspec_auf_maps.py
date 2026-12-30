import hashlib
import json
import sys
import tarfile
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"))
import colab_df2_relayspec_auf_maps as M

H = 8


def test_identity_forward_exact():
    m = M.RelaySpecPerTapMaps(H)
    x = torch.randn(3, 5 * H)
    assert (m(x) - x).abs().max().item() == 0.0


def test_identity_fold_equals_fc():
    fc = torch.randn(H, 5 * H)
    m = M.RelaySpecPerTapMaps(H)
    assert (m.fold_into_fc(fc) - fc).abs().max().item() == 0.0


def test_only_five_maps_trainable():
    d = M.DummyDrafter(H, 16, 4)
    m = M.RelaySpecPerTapMaps(H)
    M.freeze_backbone_train_maps(d, m)
    assert not any(p.requires_grad for p in d.parameters())
    assert sum(p.requires_grad for p in m.parameters()) == 5


def test_freeze_assert_catches_extra():
    d = M.DummyDrafter(H, 16, 4)
    m = M.RelaySpecPerTapMaps(H)
    m.extra = torch.nn.Parameter(torch.zeros(1))
    with pytest.raises(AssertionError):
        M.freeze_backbone_train_maps(d, m)


def _logits_for(preds, V=5):
    out = torch.zeros(*preds.shape, V)
    out.scatter_(-1, preds[..., None], 5.0)
    return out


def test_auf_mask_middle_mismatch():
    t = torch.tensor([[1, 2, 3, 4]])
    _, al, ak, mask = M.auf_loss(_logits_for(torch.tensor([[1, 2, 0, 4]])), t)
    assert mask.tolist() == [[True, True, True, False]]
    assert al == 2.0
    assert ak.tolist()[:3] == [1.0, 1.0, 0.0]


def test_auf_all_match():
    t = torch.tensor([[1, 2, 3, 4]])
    _, al, _, mask = M.auf_loss(_logits_for(t), t)
    assert mask.all() and al == 4.0


def test_auf_pos0_mismatch():
    t = torch.tensor([[1, 2, 3, 4]])
    _, al, _, mask = M.auf_loss(_logits_for(torch.tensor([[0, 2, 3, 4]])), t)
    assert mask.tolist() == [[True, False, False, False]] and al == 0.0


def test_auf_valid_mask():
    t = torch.tensor([[1, 2, 3, 4]])
    v = torch.tensor([[True, True, False, False]])
    _, _, _, mask = M.auf_loss(_logits_for(torch.tensor([[1, 0, 0, 0]])), t, v)
    assert mask.tolist() == [[True, True, False, False]]


def test_fold_parity_after_perturbation():
    torch.manual_seed(0)
    m = M.RelaySpecPerTapMaps(H)
    with torch.no_grad():
        for w in m.W:
            w += 0.1 * torch.randn_like(w)
    fc = torch.randn(H, 5 * H)
    assert m.verify_fold_parity(fc, torch.randn(10, 5 * H)) <= 1e-4


def test_drift_metrics_and_rank():
    m = M.RelaySpecPerTapMaps(H)
    with torch.no_grad():
        m.W[1][0, 0] += 3.0
        m.W[2] += torch.outer(torch.ones(H), torch.ones(H)) * 0.1
    d = m.identity_drift_metrics()
    assert d["frob"][0] == 0.0 and d["eff_rank"][0] == 0
    assert d["frob"][1] == pytest.approx(3.0) and d["max_abs"][1] == pytest.approx(3.0) and d["eff_rank"][1] == 1
    assert d["eff_rank"][2] == 1


def test_gradients_only_reach_maps():
    d = M.DummyDrafter(H, 16, 4)
    m = M.RelaySpecPerTapMaps(H)
    M.freeze_backbone_train_maps(d, m)
    loss, *_ = M.auf_loss(d(m(torch.randn(6, 5 * H))), torch.randint(0, 16, (6, 4)))
    loss.backward()
    assert all(w.grad is not None for w in m.W) and d.fc.weight.grad is None


def test_dry_run_cli(tmp_path):
    out, tar = tmp_path / "o", tmp_path / "o.tar.gz"
    assert M.main(["--dry-run", "--out-dir", str(out), "--out-tar", str(tar)]) == 0
    for f in ("relayspec_maps.safetensors", "fc_merged.safetensors", "eval_receipt.json", "SHA256SUMS"):
        assert (out / f).exists()
    for line in (out / "SHA256SUMS").read_text().splitlines():
        h, n = line.split("  ")
        assert hashlib.sha256((out / n).read_bytes()).hexdigest() == h
    r = json.loads((out / "eval_receipt.json").read_text())
    assert r["fold_parity_max_abs_diff"] <= 1e-4
    assert r["relayspec"]["AL_B16"] >= r["unadapted"]["AL_B16"]
    with tarfile.open(tar) as t:
        assert "SHA256SUMS" in t.getnames()
    assert tar.stat().st_size < 60 * 2**20


def test_dry_run_summary_line(tmp_path, capsys):
    M.main(["--dry-run", "--out-dir", str(tmp_path / "o"), "--out-tar", str(tmp_path / "o.tgz")])
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("[summary] "))
    assert "AL_B16_post" in json.loads(line[10:])


@pytest.mark.parametrize("capture", [False, True])
def test_real_setup_shard_load_and_capture(monkeypatch, tmp_path, capture):
    from types import SimpleNamespace
    root = tmp_path
    manifest = root / "data_manifest.json"
    if not capture:
        manifest.touch()
    seen = []

    class Core(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.fc = torch.nn.Linear(5 * H, H, bias=False)
            self.head = torch.nn.Linear(H, 64, bias=False)
            self.config = SimpleNamespace(target_layer_ids=list(range(5)), target_hidden_size=H)

        def forward(self, feats, tokens, anchors, block):
            h = torch.tanh(self.model.fc(feats))[anchors, None]
            return h.expand(-1, block, -1)

        def logits(self, h):
            return self.head(h)

    core = Core()

    def read_manifest(path):
        return {"train": ["tr"] if path == manifest else [], "val": ["va"]}

    def capture_prompts(target, prompts, out, profile, *, device):
        seen.append("capture")
        manifest.touch()
        return {}

    shards = [SimpleNamespace(taps=list(range(1, 6)), n_embd=H, records=[{"id": i}]) for i in ("a", "b")]
    def rec(_s, _r):
        return {"loss_start": 3, "tokens": list(range(40)), "feats": torch.randn(40, 5 * H)}
    records = SimpleNamespace(shards=shards, train=[(0, 0)], val=[(1, 0)], get=rec)
    adapter = SimpleNamespace(
        read_data_manifest=read_manifest, capture_from_prompts=capture_prompts,
        load_or_capture_warm_start=lambda src, out, *, block_size: seen.append("warm") or src,
        load_drafter=lambda *a, **k: seen.append("load") or core, _Records=lambda *a: records)
    monkeypatch.setitem(sys.modules, "df2_colab_trainer", adapter)
    args = SimpleNamespace(shards_dir=root, prompts=root / "p.jsonl", drafter="d", target_model="t", device="cpu",
                           anchors_per_record=4, max_records=2, trainer_dir=None, save_shards_dir=None,
                           steps=5, lr=1e-2, batch=4, max_runtime_sec=60, out_dir=str(root / "o"), out_tar=None)
    drafter, maps, train, val = M.real_setup(args)
    assert seen == (["capture"] if capture else []) + ["warm", "load"]
    assert train["targets"].shape == (4, 16)
    r = M.run(drafter, maps, train, val, args, log=lambda *_: None)
    assert all(not p.requires_grad for p in core.parameters())
    assert r["fold_parity_max_abs_diff"] <= 1e-4
    assert set(r["relayspec"]) >= {"AL_B8", "AL_B16", "A_k_B16"}
    assert (root / "o" / "relayspec_maps.safetensors").exists()
