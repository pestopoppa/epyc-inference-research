"""CPU-only contracts for the Qwen4-35B-A3B Colab G4 compatibility fixes (no downloads, no real models)."""
import struct
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

PREP = Path(__file__).resolve().parents[1] / "scripts/colab_prep"
sys.path.insert(0, str(PREP))
import colab_selector_fit as sel  # noqa: E402
import colab_tsuki_qwen4_smoke as ts  # noqa: E402
import df2_colab_trainer as dct  # noqa: E402
import tsuki_colab_capture as tcc  # noqa: E402

HIDDEN = 4
LAYER_TYPES = ["indexed_attention" if i % 4 == 3 else "linear_attention" for i in range(40)]


class HyperConn(nn.Module):
    def forward(self, x):
        return x + 1.0, "hyper", "weights"


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_hyper_connection = HyperConn()
        self.proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, x):
        mixed, _, _ = self.attn_hyper_connection(x)
        return self.proj(mixed)


class Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Layer(), Layer(), Layer()])
        self.hyper_connection_mixer = nn.Identity()

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.hyper_connection_mixer(x)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Inner()

    def forward(self, input_ids):
        return self.model(input_ids.float().unsqueeze(-1).expand(*input_ids.shape, HIDDEN))


def test_tap_capture_enabled_only_inside_run():
    model = Tiny()
    cap = dct._TapCapture(model, [0], "attn_mix", 1, include_final=True)
    assert cap.enabled is False
    with torch.no_grad():
        model(torch.tensor([[1, 2]]))
    assert cap.feats == {} and cap.final is None
    feats, final, _ = cap.run(model, torch.tensor([[1, 2]]))
    assert cap.enabled is False
    assert "attn_mix" in cap.used
    assert feats.device.type == "cpu" and feats.shape == (2, HIDDEN)
    assert final is not None and final.device.type == "cpu"
    cap.close()


def test_move_module_except_skips_ngram_with_empty_prefix():
    class Ngram(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = nn.Parameter(torch.zeros(2, 2, device="meta"))

    class Ple(nn.Module):
        def __init__(self):
            super().__init__()
            self.ngram_embedding = Ngram()
            self.proj = nn.Linear(2, 2, bias=False)
            self.register_buffer("scale", torch.ones(2))

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(2, 2), nn.Module()])
            self.layers[1].ple = nn.Module()
            self.layers[1].ple.ple_embedding = Ple()
            self.register_buffer("rope", torch.ones(2))

    root = Root()
    skip = {"layers.1.ple.ple_embedding.ngram_embedding"}
    dct._move_module_except(root, "meta", skip)
    ple = root.layers[1].ple.ple_embedding
    assert ple.ngram_embedding.table.device.type == "meta"
    for t in (root.layers[0].weight, ple.proj.weight, ple.scale, root.rope):
        assert t.device.type == "meta"
    root2 = Root()
    root2.layers[1].ple.ple_embedding.ngram_embedding.table = nn.Parameter(torch.zeros(2, 2))
    dct._move_module_except(root2, "meta", {"layers.1.ple.ple_embedding.ngram_embedding"})
    assert root2.layers[1].ple.ple_embedding.ngram_embedding.table.device.type == "cpu"


def test_norm_paths_include_hyper_connection_mixer():
    for path in ("model.hyper_connection_mixer", "hyper_connection_mixer",
                 "model.language_model.hyper_connection_mixer", "language_model.model.hyper_connection_mixer"):
        assert path in dct.NORM_PATHS


def test_load_base_selector_accepts_unprefixed_names(tmp_path):
    values = {"candidate_selector.predecessor_codebook": ([2, 2], struct.pack("<4f", 1, 2, 3, 4)),
              "candidate_selector.successor_codebook": ([2, 2], struct.pack("<4f", 5, 6, 7, 8)),
              "candidate_selector.hidden_projection.weight": ([2, 1], struct.pack("<2f", 9, 10))}
    (tmp_path / "m.safetensors").write_bytes(sel.safetensors_bytes(values))
    out = sel.load_base_selector(tmp_path)
    assert set(out) == set(sel.TENSORS)
    assert out[sel.PREFIX + "successor_codebook"].flatten().tolist() == [5, 6, 7, 8]


def test_projection_names_accept_indexed_attention():
    for names in (ts.projection_names(LAYER_TYPES), tcc.projection_names_for(LAYER_TYPES)):
        assert names[2 * 3] == "model.layers.3.self_attn.o_proj.weight"
        assert names[0] == "model.layers.0.linear_attn.out_proj.weight"
        assert len(names) == 80
    small = tcc.projection_names_for(["indexed_attention", "linear_attention"], allow_small_model=True)
    assert small[0] == "model.layers.0.self_attn.o_proj.weight"
    assert small[2] == "model.layers.1.linear_attn.out_proj.weight"


def test_projection_names_reject_unknown_kinds():
    bad = LAYER_TYPES[:-1] + ["sliding_attention"]
    with pytest.raises(ValueError):
        ts.projection_names(bad)
    with pytest.raises(ValueError):
        tcc.projection_names_for(["sliding_attention"], allow_small_model=True)
