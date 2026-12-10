"""Offline unit tests for the INF-50 DMTP premise replay (synthetic data, no network, no model files)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import inf50_dmtp_premise_replay as m  # noqa: E402

CONVERTER = '@ModelBase.register("DFlashDraftModel", "DFlash2DraftModel")\nclass DFlashModel: pass\n'


def stock_header() -> dict:
    names = list(m._TOP) + [f"layers.{i}.{s}" for i in range(5) for s in m._LAYER]
    return {n: {"dtype": "BF16", "shape": [4, 4]} for n in names}


def dmtp_header(h=5120, rank=256) -> dict:
    out = stock_header()
    out["mtp_prefix_conditioner.down.weight"] = {"dtype": "BF16", "shape": [rank, h]}
    out["mtp_prefix_conditioner.up.weight"] = {"dtype": "BF16", "shape": [h, rank]}
    return out


def dmtp_config() -> dict:
    return {
        "architectures": [m.LOWRANK_ARCH], "hidden_size": 5120, "num_hidden_layers": 5,
        "sliding_window": None, "use_sliding_window": False, "layer_types": ["full_attention"] * 5,
        "dflash_config": {
            "mtp_t1_residual_type": "low_rank_linear", "mtp_prefix_activation": "none",
            "mtp_prefix_injection": "add_to_t1_input_embedding", "mtp_t1_input_slot": 1,
            "input_layout": ["A", "T1"] + ["MASK"] * 6, "known_prefix_tokens": 2, "block_size": 8,
            "mtp_hidden_index_relative_to_T1": -2, "swa_window_size": 2048,
            "draft_layer_context_windows": [2048] * 5, "dflash_proposal_token_count": 6,
            "mtp_proposal_token_count": 1, "mtp_prefix_rank": 256,
        },
    }


def test_tensor_mapping_is_81_and_unique():
    mapped = [m.hf_to_gguf(n) for n in stock_header()]
    assert len(mapped) == 81 and None not in mapped and len(set(mapped)) == 81
    assert m.hf_to_gguf("mtp_prefix_conditioner.down.weight") is None


def test_header_diff_reports_two_extra_tensors():
    d = m.diff_headers(stock_header(), dmtp_header())
    assert (d["matching"], d["cand_count"], len(d["only_cand"]), d["only_stock"]) == (81, 83, 2, [])


def test_converter_rejects_arch_and_conditioner_and_drops_swa():
    a = m.converter_audit(dmtp_header(), dmtp_config(), CONVERTER)
    assert not a["arch_registered"] and not a["loads_unmodified"] and not a["stock_converter_emits_swa"]
    assert len(a["unmapped_tensors"]) == 2


def test_lowrank_contract():
    ok = m.validate_lowrank_export(dmtp_header(), dmtp_config())
    assert ok["valid"] and ok["reference_main_missing_fields"] == ["block_attention"]
    bad = dmtp_config()
    bad["dflash_config"]["mtp_prefix_activation"] = "silu"
    res = m.validate_lowrank_export(dmtp_header(rank=128), bad)
    assert not res["valid"] and len(res["errors"]) == 3


def test_conditioner_touches_only_slot_one_and_is_scale_invariant():
    rng = np.random.default_rng(0)
    down, up = rng.normal(size=(3, 8)), rng.normal(size=(8, 3))
    blocks, h = rng.normal(size=(2, 8, 8)).astype(np.float32), rng.normal(size=(2, 8))
    out = m.apply_conditioner(blocks, h, down, up)
    keep = [0, 2, 3, 4, 5, 6, 7]
    np.testing.assert_array_equal(out[:, keep], blocks[:, keep])
    unit = h / np.sqrt((h**2).mean(-1, keepdims=True) + 1e-6)
    np.testing.assert_allclose(out[:, 1] - blocks[:, 1], unit @ down.T @ up.T, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(m.residual(h * 100, down, up), m.residual(h, down, up), rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError):
        m.apply_conditioner(blocks[:, :7], h, down, up)


def test_spectrum_matches_dense_svd():
    rng = np.random.default_rng(1)
    down, up = rng.normal(size=(4, 20)), rng.normal(size=(20, 4))
    np.testing.assert_allclose(m.singular_spectrum(down, up), np.linalg.svd(up @ down, compute_uv=False)[:4])
    s = m.spectrum_summary(m.singular_spectrum(down, up))
    assert s["rank"] == 4 and s["k90"] <= s["k99"] <= 4 and s["fro"] == pytest.approx(np.linalg.norm(up @ down))


def test_window_and_license_gate():
    cfg, stock = dmtp_config(), {"sliding_window": 2048}
    g = m.window_license_gate(cfg, stock, 2048, ["dmtp"], "# card\n", ["README.md"])
    assert g["window_conflict"] and g["required_gguf_sliding_window"] == 2048
    assert g["license_gate"] == "BLOCK_UNSTATED"
    g = m.window_license_gate(cfg, stock, 2048, ["license:apache-2.0"], "", [])
    assert g["license_gate"] == "PASS" and g["license_tag"] == "apache-2.0"


def test_verdict_and_layout_dependency():
    audit = {"loads_unmodified": False}
    v = m.verdicts({"license_gate": "BLOCK_UNSTATED"}, audit, acceptance_run=False)
    assert v["qwen38_27b_dmtp_minimal_port"]["gate"] == "HOLD"
    assert len(v["qwen38_27b_dmtp_minimal_port"]["blockers"]) == 2
    assert v["qwen4_35b_dmtp_graph_port"]["gate"] == "HOLD"
    assert m.verdicts({"license_gate": "PASS"}, audit, True)["qwen38_27b_dmtp_minimal_port"]["gate"] == "GO"
    assert m.LAYOUT_DEPENDENCY["affects"] == ["COLAB-DF2-BLOCK16-SWEEP-1", "COLAB-SELECTOR-FIT-1"]


def test_zero_centered_hidden_norm_is_detected():
    stock = np.linspace(0.5, 1.1, 32)
    cfg = dmtp_config()
    assert not m.hidden_norm_encoding(cfg, stock, stock * 1.01)["converter_must_add_one"]
    cfg["hidden_norm_zero_centered_gamma"] = True
    res = m.hidden_norm_encoding(cfg, stock, stock - 1)
    assert res["converter_must_add_one"] and res["rel_l2_after_plus_one"] == pytest.approx(0, abs=1e-12)
