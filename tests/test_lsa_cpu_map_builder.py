"""Tests for scripts/benchmark/lsa_cpu_map_builder.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

from scripts.benchmark import lsa_cpu_map_builder as builder  # noqa: E402

DISTILLED_MAP_PATH = Path(
    "/mnt/raid0/llm/tmp/rope-ctx-assessment/lsa-screen-20261103/native-map-validation-r2/distilled.lsamap"
)
PCA_MAP_PATH = Path(
    "/mnt/raid0/llm/tmp/rope-ctx-assessment/lsa-screen-20261103/native-map-validation-r2/pca.lsamap"
)


def test_inspect_real_on_disk_distilled_and_pca_lsamap() -> None:
    """Verify inspect_lsamap parses real on-disk distilled.lsamap (Qwen3.8-27B, 24/4/256)."""
    info = builder.inspect_lsamap(DISTILLED_MAP_PATH)
    assert info["magic"] == "LSAMAP1"
    assert info["version"] == 1
    assert info["model_id"] == "Qwen3.8-27B"
    assert info["map_id"] == "released-distilled"
    assert info["q_heads"] == 24
    assert info["kv_heads"] == 4
    assert info["head_dim"] == 256
    assert info["rope_dim"] == 64
    assert info["idx_dim"] == 64
    assert info["rows"] == 4 * (256 - 64)
    assert info["n_layers"] == 16
    assert info["layers"] == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63]
    assert info["sha256_valid"] is True
    assert info["wq_equals_wk"] is False

    if PCA_MAP_PATH.is_file():
        pca_info = builder.inspect_lsamap(PCA_MAP_PATH)
        assert pca_info["model_id"] == "Qwen3.8-27B"
        assert pca_info["map_id"] == "released-pca"
        assert pca_info["sha256_valid"] is True
        assert pca_info["wq_equals_wk"] is True
        assert pca_info["max_orthonormal_err"] < 5e-3


@pytest.mark.parametrize(
    ("preset_key", "expected_q", "expected_kv", "expected_d", "expected_layers"),
    [
        ("35b_a3b", 16, 2, 256, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]),
        ("q38fn_125b", 24, 2, 256, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]),
    ],
)
def test_build_orthogonal_lsamap_presets_exact_binary_roundtrip(
    tmp_path: Path,
    preset_key: str,
    expected_q: int,
    expected_kv: int,
    expected_d: int,
    expected_layers: list[int],
) -> None:
    """Verify 35b_a3b and q38fn_125b orthogonal maps match llama-lsa-cpu.cpp LSAMAP1 layout."""
    preset = builder.PRESETS[preset_key]
    out_a = tmp_path / f"{preset_key}_a.lsamap"
    out_b = tmp_path / f"{preset_key}_b.lsamap"

    info_a = builder.build_orthogonal_lsamap(
        model_id=preset.model_id,
        q_heads=preset.q_heads,
        kv_heads=preset.kv_heads,
        head_dim=preset.head_dim,
        rope_dim=preset.rope_dim,
        idx_dim=preset.idx_dim,
        layers=preset.layers,
        out_path=out_a,
        seed=42,
    )
    builder.build_orthogonal_lsamap(
        model_id=preset.model_id,
        q_heads=preset.q_heads,
        kv_heads=preset.kv_heads,
        head_dim=preset.head_dim,
        rope_dim=preset.rope_dim,
        idx_dim=preset.idx_dim,
        layers=preset.layers,
        out_path=out_b,
        seed=42,
    )
    assert out_a.read_bytes() == out_b.read_bytes()

    inspected = builder.inspect_lsamap(out_a)
    assert inspected == info_a
    assert inspected["model_id"] == preset.model_id
    assert inspected["q_heads"] == expected_q
    assert inspected["kv_heads"] == expected_kv
    assert inspected["head_dim"] == expected_d
    assert inspected["rope_dim"] == 64
    assert inspected["idx_dim"] == 64
    assert inspected["layers"] == expected_layers
    assert inspected["sha256_valid"] is True
    assert inspected["wq_equals_wk"] is True
    assert inspected["max_orthonormal_err"] < 1e-2

    raw = out_a.read_bytes()
    magic, ver, qh, kvh, hd, rope, idx, nl, mlen, ilen, _, pay_sha = struct.unpack_from("<8s9I32s32s", raw, 0)
    assert magic == b"LSAMAP1\x00"
    assert ver == 1
    assert (qh, kvh, hd, rope, idx, nl) == (expected_q, expected_kv, expected_d, 64, 64, len(expected_layers))
    rows = expected_kv * (expected_d - 64)
    expected_total = 108 + mlen + ilen + nl * (4 + rows * 64 * 2 * 2)
    assert len(raw) == expected_total
    assert hashlib.sha256(raw[108:]).digest() == pay_sha

    _, weights = builder.load_lsamap_weights(out_a)
    assert set(weights.keys()) == set(expected_layers)
    eye = np.eye(64, dtype=np.float32)
    for layer in expected_layers:
        wq, wk = weights[layer]
        assert wq.shape == (rows, 64)
        np.testing.assert_array_equal(wq, wk)
        np.testing.assert_allclose(wq.T @ wq, eye, atol=1e-2)

    # Distinct layers receive distinct projections
    assert not np.array_equal(weights[expected_layers[0]][0], weights[expected_layers[1]][0])


def test_build_pca_lsamap_from_kv_dump_orthonormal_and_subspace(tmp_path: Path) -> None:
    """Verify build_pca_lsamap_from_kv_dump on synthetic (H, D, T) .npy dumps."""
    dump_dir = tmp_path / "kvq_dump"
    dump_dir.mkdir()

    q_heads, kv_heads, head_dim, rope_dim, idx_dim = 16, 2, 256, 64, 64
    layers = [3, 7]
    rows = kv_heads * (head_dim - rope_dim)  # 384
    rng = np.random.default_rng(123)

    # Plant an exact 64D orthonormal subspace per layer in the RoPE-free coordinates
    planted_bases: dict[int, np.ndarray] = {}
    meta_rows: list[str] = []
    for layer in layers:
        q_orth, _ = np.linalg.qr(rng.standard_normal((rows, idx_dim)), mode="reduced")
        planted_bases[layer] = q_orth
        for prompt_idx, n_tok in enumerate((96, 80)):
            latent = rng.normal(0.0, 5.0, size=(n_tok, idx_dim))
            k_ropefree = (latent @ q_orth.T) + rng.normal(0.0, 0.01, size=(n_tok, rows))
            k_suffix = k_ropefree.reshape((n_tok, kv_heads, head_dim - rope_dim)).transpose((1, 2, 0))
            k_prefix = rng.normal(0.0, 20.0, size=(kv_heads, rope_dim, n_tok))
            k_full = np.concatenate([k_prefix, k_suffix], axis=1).astype(np.float32)

            # Q repeats/splits across GQA group so group-sum equals latent signal
            group = q_heads // kv_heads
            q_suffix = np.repeat(k_suffix[:, None, :, :] / float(group), group, axis=1).reshape(
                (q_heads, head_dim - rope_dim, n_tok)
            )
            q_prefix = rng.normal(0.0, 20.0, size=(q_heads, rope_dim, n_tok))
            q_full = np.concatenate([q_prefix, q_suffix], axis=1).astype(np.float32)

            k_name = f"prompt_{prompt_idx:04d}_layer_{layer:04d}_K.npy"
            q_name = f"prompt_{prompt_idx:04d}_layer_{layer:04d}_Q.npy"
            np.save(dump_dir / k_name, k_full)
            np.save(dump_dir / q_name, q_full)
            meta_rows.append(
                json.dumps({"prompt_idx": prompt_idx, "layer": layer, "kind": "K", "file": k_name, "shape": list(k_full.shape)})
            )
            meta_rows.append(
                json.dumps({"prompt_idx": prompt_idx, "layer": layer, "kind": "Q", "file": q_name, "shape": list(q_full.shape)})
            )

    (dump_dir / "metadata.jsonl").write_text("\n".join(meta_rows) + "\n", encoding="utf-8")

    out_path = tmp_path / "pca_35b.lsamap"
    info = builder.build_pca_lsamap_from_kv_dump(
        dump_dir=dump_dir,
        model_id="Qwen3.6-35B-A3B-MTP-Q8_0",
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
        idx_dim=idx_dim,
        layers=layers,
        out_path=out_path,
    )
    assert info["sha256_valid"] is True
    assert info["layers"] == layers
    assert info["wq_equals_wk"] is True
    assert info["max_orthonormal_err"] < 1e-2

    _, weights = builder.load_lsamap_weights(out_path)
    eye = np.eye(idx_dim, dtype=np.float32)
    for layer in layers:
        wq, wk = weights[layer]
        assert wq.shape == (rows, idx_dim)
        np.testing.assert_array_equal(wq, wk)
        # Orthonormal basis rows of W^T (columns of W)
        np.testing.assert_allclose(wq.T @ wq, eye, atol=1e-2)
        # Recovered PCA subspace matches planted 64D subspace (singular values of U_true^T W ~ 1)
        svals = np.linalg.svd(planted_bases[layer].T @ wq.astype(np.float64), compute_uv=False)
        assert float(svals.min()) > 0.99

    # Also verify filename-only discovery (without metadata.jsonl) produces identical output
    (dump_dir / "metadata.jsonl").unlink()
    out_nometa = tmp_path / "pca_35b_nometa.lsamap"
    builder.build_pca_lsamap_from_kv_dump(
        dump_dir=dump_dir,
        model_id="Qwen3.6-35B-A3B-MTP-Q8_0",
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
        idx_dim=idx_dim,
        layers=layers,
        out_path=out_nometa,
    )
    assert out_path.read_bytes() == out_nometa.read_bytes()


def test_inspect_lsamap_rejects_corrupted_payload_and_trailing_bytes(tmp_path: Path) -> None:
    """Verify SHA-256 tamper detection and malformed payload rejection."""
    out = tmp_path / "valid.lsamap"
    builder.build_orthogonal_lsamap(
        model_id="test-model",
        q_heads=16,
        kv_heads=2,
        head_dim=256,
        rope_dim=64,
        idx_dim=64,
        layers=[3],
        out_path=out,
        seed=7,
    )
    raw = bytearray(out.read_bytes())

    tampered = tmp_path / "tampered.lsamap"
    bad_bytes = bytearray(raw)
    bad_bytes[-1] ^= 0x01
    tampered.write_bytes(bytes(bad_bytes))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        builder.inspect_lsamap(tampered)

    trailing = tmp_path / "trailing.lsamap"
    trailing_payload = raw[108:] + b"\x00"
    trailing_hdr = bytearray(raw[:108])
    trailing_hdr[76:108] = hashlib.sha256(trailing_payload).digest()
    trailing.write_bytes(bytes(trailing_hdr) + trailing_payload)
    with pytest.raises(ValueError, match="payload size mismatch"):
        builder.inspect_lsamap(trailing)


def test_cli_build_ortho_build_pca_and_inspect(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify CLI entrypoints --build-ortho, --build-pca, and --inspect."""
    ortho_out = tmp_path / "cli_q38fn.lsamap"
    assert builder.main(["--build-ortho", "--preset", "q38fn_125b", "--out", str(ortho_out), "--seed", "11"]) == 0
    built_json = json.loads(capsys.readouterr().out)
    assert built_json["model_id"] == "Qwen3.8-Flash-Next-UD-IQ4_XS"
    assert built_json["n_layers"] == 12
    assert built_json["sha256_valid"] is True

    assert builder.main(["--inspect", str(ortho_out)]) == 0
    inspected_json = json.loads(capsys.readouterr().out)
    assert inspected_json["payload_sha256"] == built_json["payload_sha256"]

    # Minimal synthetic K-only dump for --build-pca CLI
    dump_dir = tmp_path / "cli_dump"
    dump_dir.mkdir()
    rng = np.random.default_rng(9)
    for layer in builder.PRESETS["35b_a3b"].layers:
        arr = rng.standard_normal((2, 256, 32)).astype(np.float32)
        np.save(dump_dir / f"prompt_0000_layer_{layer:04d}_K.npy", arr)

    pca_out = tmp_path / "cli_pca_35b.lsamap"
    assert builder.main(["--build-pca", "--preset", "35b_a3b", "--dump-dir", str(dump_dir), "--out", str(pca_out)]) == 0
    pca_json = json.loads(capsys.readouterr().out)
    assert pca_json["model_id"] == "Qwen3.6-35B-A3B-MTP-Q8_0"
    assert pca_json["n_layers"] == 10
    assert pca_json["sha256_valid"] is True
    assert pca_json["max_orthonormal_err"] < 1e-2
