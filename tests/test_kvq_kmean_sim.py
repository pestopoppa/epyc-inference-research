"""Unit and end-to-end tests for scripts/benchmark/kvq_kmean_sim.py (KVQ-KMEAN-SIM-1 + M5)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

from scripts.benchmark import kvq_kmean_sim as sim  # noqa: E402
from scripts.kernel_rnd import gvfattn_q4kv_oracle as oracle  # noqa: E402


def _scalar_ggml_quantize_dequantize_q4_0_ref(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Literal scalar C-reference translation of ``ggml-quants.c:113-148,459-477``."""
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    assert arr.size % 32 == 0
    nb = arr.size // 32
    raw = np.zeros((nb, 18), dtype=np.uint8)
    deq = np.zeros(arr.size, dtype=np.float32)

    for i in range(nb):
        amax = np.float32(0.0)
        vmax = np.float32(0.0)
        for j in range(32):
            v = arr[i * 32 + j]
            av = np.float32(abs(float(v)))
            if float(amax) < float(av):
                amax = av
                vmax = v
        d = np.float32(float(vmax) / -8.0)
        inv_d = np.float32(1.0 / float(d)) if float(d) != 0.0 else np.float32(0.0)
        d_f16 = np.float16(d)
        raw[i, :2] = np.frombuffer(d_f16.tobytes(), dtype=np.uint8)
        d_deq = np.float32(d_f16)

        for j in range(16):
            x0 = float(np.float32(arr[i * 32 + j]) * inv_d)
            x1 = float(np.float32(arr[i * 32 + 16 + j]) * inv_d)
            xi0 = min(15, int(math.trunc(x0 + 8.5)))
            xi1 = min(15, int(math.trunc(x1 + 8.5)))
            xi0 = max(0, xi0)
            xi1 = max(0, xi1)
            raw[i, 2 + j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4)
            deq[i * 32 + j] = np.float32((xi0 - 8) * float(d_deq))
            deq[i * 32 + 16 + j] = np.float32((xi1 - 8) * float(d_deq))

    return raw, deq


def test_q4_0_quantization_exact_ggml_parity() -> None:
    """Verify exact bit-level parity with ``ggml-quants.c:quantize_row_q4_0_ref``."""
    b0 = np.zeros(32, dtype=np.float32)  # zero block -> d = 0, nibbles = 8 (-0)

    b1 = np.linspace(-3.0, 2.5, 32, dtype=np.float32)
    b1[5] = -16.0  # negative maximum -> d = +2.0, codes cover -8..7
    b1[6] = 16.0  # tie on |v|=16.0 -> strict '<' keeps index 5 (-16.0), clamps +8 to +7 (15)

    b2 = np.linspace(-1.0, 1.0, 32, dtype=np.float32)
    b2[20] = 8.0  # positive maximum -> d = -1.0, +8 -> 0 (-8), -8 -> 15 (+7)

    rng = np.random.default_rng(12345)
    b3 = rng.normal(0.0, 3.5, size=64).astype(np.float32)

    vec = np.concatenate([b0, b1, b2, b3])
    expected_raw, expected_deq = _scalar_ggml_quantize_dequantize_q4_0_ref(vec)

    got_raw = oracle.quantize_row_q4_0_ref(vec)
    got_deq = sim.q4_0_quantize_dequantize(vec)

    np.testing.assert_array_equal(got_raw, expected_raw)
    np.testing.assert_array_equal(got_deq, expected_deq)

    # Zero block specifically produces all zeros
    np.testing.assert_array_equal(got_deq[:32], np.zeros(32, dtype=np.float32))
    # Verify nibble range stays within signed -8..7
    lo = (got_raw[:, 2:] & 0x0F).astype(np.int32) - 8
    hi = (got_raw[:, 2:] >> 4).astype(np.int32) - 8
    assert int(lo.min()) >= -8 and int(lo.max()) <= 7
    assert int(hi.min()) >= -8 and int(hi.max()) <= 7


def test_fwht_orthogonality_dot_product_invariance() -> None:
    """Verify ``Q R^T (K R^T)^T == Q K^T`` to ``< 1e-5`` before quantization."""
    for head_dim in (64, 128, 256):
        checks = sim.verify_fwht_orthogonality(head_dim=head_dim, seed=head_dim)
        assert checks["max_dot_product_error"] < 1e-5
        assert checks["max_hadamard_orthogonality_error"] < 1e-12

    # Also verify float32 causal attention KL between (Q, K) and (Q R^T, K R^T) is ~0
    rng = np.random.default_rng(77)
    q = rng.normal(size=(24, 8, 128)).astype(np.float32)
    k = rng.normal(size=(24, 2, 128)).astype(np.float32)
    q_rot = sim.fwht_blocks(q, block_size=128).astype(np.float32)
    k_rot = sim.fwht_blocks(k, block_size=128).astype(np.float32)
    kl = sim.compute_causal_gqa_kl(q, k, k_rot, q_arm=q_rot)
    assert kl < 1e-10


def test_planted_high_mean_energy_triggers_static_mean_subtraction() -> None:
    """Planted >40% mean-energy channel triggers static mean subtraction and cuts KL >50%."""
    by_layer = sim.generate_synthetic_kq_dataset(
        seed=9001,
        layer_ids=(3, 7, 11, 15),
        n_prompts=10,
        seq_len=36,
        n_head_q=8,
        n_head_kv=2,
        head_dim=128,
        mean_offset_std=2.0,
        layer3_outlier_scale=1.0,
        token_noise_std=0.6,
    )
    res = sim.evaluate_simulation(by_layer, source_mode="unit_planted_mean")

    assert res["mean_energy_share_distribution"]["mean"] > 0.40
    assert res["aggregate_arms"]["static_mean_removal_q4_0"]["kl_reduction_vs_plain"] > 0.50
    assert res["verdicts"]["implement_static_mean_subtraction"] is True
    assert res["verdicts"]["m5_first_full_attn_layer_override_triggered"] is False

    for layer_entry in res["per_layer"]:
        details = layer_entry["static_mean_removal_details"]
        assert details["held_out_available"] is True
        assert details["q_mu_fold_max_logit_diff"] < 1e-5


def test_isotropic_zero_mean_negative_control() -> None:
    """Zero-mean isotropic keys do not trigger static mean subtraction or M5."""
    by_layer = sim.generate_synthetic_kq_dataset(
        seed=9002,
        layer_ids=(3, 7, 11, 15),
        n_prompts=10,
        seq_len=32,
        n_head_q=8,
        n_head_kv=2,
        head_dim=128,
        mean_offset_std=0.0,
        layer3_outlier_scale=1.0,
        token_noise_std=1.0,
    )
    res = sim.evaluate_simulation(by_layer, source_mode="unit_isotropic")
    assert res["mean_energy_share_distribution"]["mean"] < 0.15
    assert res["verdicts"]["implement_static_mean_subtraction"] is False
    assert res["verdicts"]["m5_first_full_attn_layer_override_triggered"] is False


def test_planted_layer3_outlier_triggers_m5_override() -> None:
    """Planted >=2x median KL on layer 3 triggers Monitor M5."""
    by_layer = sim.generate_synthetic_kq_dataset(
        seed=9003,
        layer_ids=(3, 7, 11, 15),
        n_prompts=8,
        seq_len=36,
        n_head_q=8,
        n_head_kv=2,
        head_dim=128,
        mean_offset_std=0.2,
        layer3_outlier_scale=4.5,
        token_noise_std=0.7,
    )
    res = sim.evaluate_simulation(by_layer, source_mode="unit_m5_outlier")
    m5 = res["m5_monitor"]
    assert m5["first_full_attn_layer_id"] == 3
    assert m5["ratio_first_to_median"] >= 2.0
    assert m5["triggered"] is True
    assert res["verdicts"]["m5_first_full_attn_layer_override_triggered"] is True


def test_keys_selective_rotation_and_first4_sinks_arms() -> None:
    """Verify FWHT helps sparse outlier channels and first4_exact helps sink tokens."""
    rng = np.random.default_rng(4242)
    prompts_rot: list[sim.PromptKQ] = []
    prompts_sink: list[sim.PromptKQ] = []
    for p_id in range(6):
        q = rng.normal(0.0, 0.8, size=(32, 4, 128)).astype(np.float32)

        # Dynamic per-token outlier in channel 0 (changes sign/value per token -> rotation helps)
        k_out = rng.normal(0.0, 0.35, size=(32, 2, 128)).astype(np.float32)
        k_out[:, :, 0] = rng.normal(0.0, 12.0, size=(32, 2)).astype(np.float32)
        prompts_rot.append(sim.PromptKQ(layer_id=3, prompt_id=p_id, q=q, k=k_out))

        # Huge attention sink magnitude in first 4 tokens only
        k_sink = rng.normal(0.0, 0.5, size=(32, 2, 128)).astype(np.float32)
        k_sink[:4, :, :] *= 10.0
        prompts_sink.append(sim.PromptKQ(layer_id=3, prompt_id=p_id, q=q, k=k_sink))

    res_rot = sim.evaluate_simulation({3: prompts_rot}, source_mode="unit_sparse_outlier")
    assert res_rot["aggregate_arms"]["keys_selective_rot_q4_0"]["kl_reduction_vs_plain"] >= 0.30
    assert res_rot["verdicts"]["keep_selective_rotation"] is True

    res_sink = sim.evaluate_simulation({3: prompts_sink}, source_mode="unit_sink")
    assert res_sink["aggregate_arms"]["first4_exact_q4_0"]["kl_reduction_vs_plain"] > 0.25


def test_dump_dir_discovery_npy_and_f32_json_parity(tmp_path: Path) -> None:
    """Verify auto-discovery and exact metric parity across .npy and .f32+.json dump layouts."""
    by_layer = sim.generate_synthetic_kq_dataset(
        seed=555,
        layer_ids=(3, 7),
        n_prompts=4,
        seq_len=20,
        n_head_q=4,
        n_head_kv=2,
        head_dim=64,
        mean_offset_std=1.0,
        layer3_outlier_scale=1.0,
    )

    npy_dir = tmp_path / "dump_npy"
    f32_dir = tmp_path / "dump_f32"
    npy_dir.mkdir()
    f32_dir.mkdir()

    for layer_id, plist in by_layer.items():
        for p in plist:
            # .npy layout: layer_03/prompt_00_Q.npy
            layer_sub = npy_dir / f"layer_{layer_id:02d}"
            layer_sub.mkdir(exist_ok=True)
            np.save(layer_sub / f"prompt_{p.prompt_id:02d}_Q.npy", p.q)
            np.save(layer_sub / f"prompt_{p.prompt_id:02d}_K.npy", p.k)

            # .f32 + .json layout with ggml `ne` ordering and H,T,D transpose test on prompt 0
            q_path = f32_dir / f"p{p.prompt_id:02d}_l{layer_id:02d}_q.f32"
            k_path = f32_dir / f"p{p.prompt_id:02d}_l{layer_id:02d}_k.f32"
            if p.prompt_id == 0:
                q_htd = np.transpose(p.q, (1, 0, 2)).astype(np.float32)
                q_htd.tofile(q_path)
                q_meta = {
                    "layer_id": layer_id,
                    "prompt_id": p.prompt_id,
                    "role": "Q",
                    "shape": list(q_htd.shape),
                    "layout": "H,T,D",
                    "dtype": "float32",
                }
            else:
                p.q.astype(np.float32).tofile(q_path)
                q_meta = {
                    "layer_id": layer_id,
                    "prompt_id": p.prompt_id,
                    "role": "Q",
                    "ne": [p.q.shape[2], p.q.shape[1], p.q.shape[0], 1],
                    "dtype": "float32",
                }
            p.k.astype(np.float32).tofile(k_path)
            k_meta = {
                "layer_id": layer_id,
                "prompt_id": p.prompt_id,
                "role": "K",
                "ne": [p.k.shape[2], p.k.shape[1], p.k.shape[0], 1],
                "dtype": "float32",
            }
            q_path.with_suffix(".json").write_text(json.dumps(q_meta), encoding="utf-8")
            k_path.with_suffix(".json").write_text(json.dumps(k_meta), encoding="utf-8")

    loaded_npy = sim.discover_and_load_dump(npy_dir)
    loaded_f32 = sim.discover_and_load_dump(f32_dir)

    res_npy = sim.evaluate_simulation(loaded_npy, source_mode="dump_dir")
    res_f32 = sim.evaluate_simulation(loaded_f32, source_mode="dump_dir")

    assert res_npy["layer_ids"] == [3, 7]
    assert res_f32["layer_ids"] == [3, 7]
    for arm in sim.ARM_ORDER:
        assert math.isclose(
            res_npy["aggregate_arms"][arm]["mean_kl"],
            res_f32["aggregate_arms"][arm]["mean_kl"],
            rel_tol=0.0,
            abs_tol=1e-12,
        )


def _check_max_float_decimals(obj: object, max_decimals: int = 6) -> None:
    if isinstance(obj, float):
        assert round(obj, max_decimals) == obj
    elif isinstance(obj, dict):
        for val in obj.values():
            _check_max_float_decimals(val, max_decimals=max_decimals)
    elif isinstance(obj, list):
        for val in obj:
            _check_max_float_decimals(val, max_decimals=max_decimals)


def test_dump_discovery_errors_and_validation(tmp_path: Path) -> None:
    """Verify clear validation errors on missing dir, unpaired Q/K, and non-multiple-of-32 dims."""
    with pytest.raises(FileNotFoundError):
        sim.discover_and_load_dump(tmp_path / "does_not_exist")

    bad_dir = tmp_path / "unpaired"
    bad_dir.mkdir()
    np.save(bad_dir / "layer_03_prompt_00_Q.npy", np.zeros((8, 4, 64), dtype=np.float32))
    with pytest.raises(ValueError, match="missing K"):
        sim.discover_and_load_dump(bad_dir)

    with pytest.raises(ValueError, match="divisible by QK4_0=32"):
        sim.q4_0_quantize_dequantize(np.zeros((4, 48), dtype=np.float32))


def test_synthetic_smoke_cli_end_to_end_and_hygiene(tmp_path: Path) -> None:
    """Run ``--synthetic-smoke`` CLI end-to-end and verify clean, valid JSON output."""
    out_path = tmp_path / "kvq_kmean_smoke.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(WORKTREE_ROOT / "scripts" / "benchmark" / "kvq_kmean_sim.py"),
            "--synthetic-smoke",
            "--out",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert "RuntimeWarning" not in proc.stderr

    raw = out_path.read_text(encoding="utf-8")
    assert "/tmp/" not in raw
    assert not re.search(r"\b[0-9]{12,19}\b", raw)

    data = json.loads(raw)
    assert data["schema_version"] == sim.SCHEMA_VERSION
    assert data["task_id"] == sim.TASK_ID
    assert data["source_mode"] == "synthetic_smoke"
    assert data["layer_ids"] == [3, 7, 11, 15]
    assert data["verdicts"]["implement_static_mean_subtraction"] is True
    assert data["verdicts"]["m5_first_full_attn_layer_override_triggered"] is True
    assert data["fwht_orthogonality_check"]["max_dot_product_error"] < 1e-5
    _check_max_float_decimals(data, max_decimals=6)


def test_wave5_kvq_dump_hdt_metadata_jsonl_and_min_tokens(tmp_path: Path) -> None:
    """Verify llama-kvq-dump.cpp (n_head, head_dim, n_tokens) metadata.jsonl loading and min_tokens filter."""
    dump_dir = tmp_path / "w5_dump"
    dump_dir.mkdir()
    rng = np.random.default_rng(314)
    # Prompt 0: short 2-token stub (should be skipped when min_tokens=16)
    q_stub = rng.normal(size=(8, 64, 2)).astype(np.float32)
    k_stub = rng.normal(size=(2, 64, 2)).astype(np.float32)
    # Prompt 1: 24-token prefill in (n_head, head_dim, n_tokens) C-order
    q_full = rng.normal(size=(8, 64, 24)).astype(np.float32)
    k_full = rng.normal(size=(2, 64, 24)).astype(np.float32)

    np.save(dump_dir / "prompt_0000_layer_0003_Q.npy", q_stub)
    np.save(dump_dir / "prompt_0000_layer_0003_K.npy", k_stub)
    np.save(dump_dir / "prompt_0001_layer_0003_Q.npy", q_full)
    np.save(dump_dir / "prompt_0001_layer_0003_K.npy", k_full)

    meta_rows = [
        {"prompt_idx": 0, "layer": 3, "kind": "Q", "file": "prompt_0000_layer_0003_Q.npy", "shape": [8, 64, 2]},
        {"prompt_idx": 0, "layer": 3, "kind": "K", "file": "prompt_0000_layer_0003_K.npy", "shape": [2, 64, 2]},
        {"prompt_idx": 1, "layer": 3, "kind": "Q", "file": "prompt_0001_layer_0003_Q.npy", "shape": [8, 64, 24]},
        {"prompt_idx": 1, "layer": 3, "kind": "K", "file": "prompt_0001_layer_0003_K.npy", "shape": [2, 64, 24]},
    ]
    (dump_dir / "metadata.jsonl").write_text(
        "\n".join(json.dumps(r) for r in meta_rows) + "\n", encoding="utf-8"
    )

    all_loaded = sim.discover_and_load_dump(dump_dir, min_tokens=1)
    assert len(all_loaded[3]) == 2
    assert all_loaded[3][0].q.shape == (2, 8, 64)
    assert all_loaded[3][0].k.shape == (2, 2, 64)

    filtered = sim.discover_and_load_dump(dump_dir, min_tokens=16)
    assert len(filtered[3]) == 1
    assert filtered[3][0].prompt_id == 1
    assert filtered[3][0].q.shape == (24, 8, 64)
    assert filtered[3][0].k.shape == (24, 2, 64)
    np.testing.assert_allclose(filtered[3][0].k, np.transpose(k_full, (2, 0, 1)))
