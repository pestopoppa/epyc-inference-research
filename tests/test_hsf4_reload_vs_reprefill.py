import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "hsf4", ROOT / "scripts/benchmark/hsf4_reload_vs_reprefill.py")
hsf4 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hsf4)
RECEIPT = ROOT / "data/c26-campaign-20261207/HSF-4-RELOAD-VS-REPREFILL.json"


def test_kv_bytes_full_vs_hybrid():
    full = hsf4.kv_bytes_per_token(40, 2, 256, "fp16")
    hybrid = hsf4.kv_bytes_per_token(10, 2, 256, "fp16")
    assert (full, hybrid) == (81920, 20480)
    assert hsf4.kv_bytes_per_token(10, 2, 256, "q8_0") == 10880


def test_architecture_counts_hybrid_layers_and_active_experts():
    meta = {"general.architecture": "x", "x.block_count": 5, "x.nextn_predict_layers": 1,
            "x.expert_count": 4, "x.expert_used_count": 1, "x.attention.head_count": 2,
            "x.attention.head_count_kv": 1, "x.embedding_length": 8,
            "x.attention.key_length": 4}
    tensors = [("token_embd.weight", [8, 100]), ("blk.3.attn_k.weight", [8, 4]),
               ("blk.4.attn_k.weight", [8, 4]), ("blk.0.ffn_up_exps.weight", [8, 8, 4]),
               *[(f"blk.{i}.ssm_out.weight", [8, 8]) for i in range(3)]]
    arch = hsf4.architecture(meta, tensors)
    assert (arch["n_layers"], arch["n_full_attention_layers"], arch["n_recurrent_layers"]) == (4, 1, 3)
    assert arch["full_attention_fraction"] == 0.25
    assert arch["n_active_params"] == 32 + 64 + 3 * 64


def test_crossover_math():
    kv, flops = 20000.0, 5e9
    assert hsf4.gb_per_pflop(kv, flops) == pytest.approx(4.0)
    out = hsf4.crossover(kv, flops, 28.0, state_bytes=28e6, prefill_tok_s=1000.0)
    assert out["effective_prefill_tflops_crossover"] == pytest.approx(7000.0)
    # At the crossover rate, per-token prefill time equals per-token reload time.
    assert flops / 7000e12 == pytest.approx(kv / 28e9)
    assert out["context_per_append_breakeven"] == pytest.approx(1400.0)
    c = out["min_context_tokens_for_reload"]
    assert (28e6 + c * kv) / 28e9 == pytest.approx(c / 1000.0)
    assert hsf4.crossover(kv, flops, 28.0, prefill_tok_s=2e6)["reload_wins"] is False


def test_attention_window_caps_flops():
    assert hsf4.attention_flops_per_token(1, 1, 1, 8192, window=2095) == 4 * 2095


def test_alpha_and_ceiling_monotone():
    rows = hsf4.alpha_table([10, 1024, 3000, 9000, 20000, 100000], rho=1.6)
    for key in ("alpha_requests", "alpha_uncached_tokens", "ceiling_requests",
                "ceiling_uncached_tokens"):
        values = [r[key] for r in rows]
        assert values == sorted(values)
    assert rows[0]["alpha_requests"] == pytest.approx(1 / 6)  # strictly below B
    assert rows[0]["ceiling_requests"] == pytest.approx(1 / 6 * (1 - 1 / 1.6))
    assert hsf4.alpha_table([1], rho=None)[0]["ceiling_requests"] is None
    assert hsf4.summarize([], 1.6, "s")["status"] == "insufficient_log_coverage"


def test_fixture_urls_are_rejected():
    assert hsf4.is_production_url("http://localhost:8083")
    for url in ("http://test:8080", "http://usage.invalid", "http://127.0.0.1:18973", None):
        assert not hsf4.is_production_url(url)


def test_receipt_integrity():
    data = json.loads(RECEIPT.read_text())
    assert data["schema"] == hsf4.SCHEMA and data["inference_run"] is False
    assert len(data["models"]) == 4
    for model in data["models"]:
        assert set(model["quants"]) == {"fp16", "q8_0"}
        # Computed KV size must agree with the registry's declared figure.
        for declared in model["registry_kv_bytes_per_token"].values():
            for dtype, quant in (("f16", "fp16"), ("q8_0", "q8_0")):
                assert model["quants"][quant]["kv_bytes_per_token"] == declared[dtype]
        for row in model["quants"].values():
            assert row["gb_per_pflop"] == pytest.approx(hsf4.gb_per_pflop(
                row["kv_bytes_per_token"], row["append_prefill_flops_per_token"]))
    tables = list(data["uncached_length_by_server"].values())
    for role in data["uncached_length_by_role"].values():
        tables += [role[k] for k in ("serving_call_v1", "dispatch_v1", "dispatch_v1_chars_div_4")]
    for table in tables:
        if table["n"] == 0:
            assert table["status"] == "insufficient_log_coverage"
        else:
            assert [c["B"] for c in table["cuts"]] == list(hsf4.CUTS)
            shares = [c["alpha_requests"] for c in table["cuts"]]
            assert shares == sorted(shares)
