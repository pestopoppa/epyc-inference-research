"""Unit tests for scripts/models/gguf_surgical_tensor_requant.py."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from scripts.models.gguf_surgical_tensor_requant import (
    GGML_TYPE_Q2_0,
    GGML_TYPE_Q4_0,
    GGUF_MAGIC,
    GgmlLib,
    align_up,
    exact_q2_0_to_q4_0,
    ggml_tensor_nbytes,
    parse_gguf_header,
    surgical_requantize_gguf,
)

C27R2_LIBGGML_BASE = Path(
    "/mnt/raid0/llm/kernels/builds/cpu-20261201-16ba80e29-c27r2/bin/libggml-base.so"
)


def _find_libggml_base() -> Path | None:
    if C27R2_LIBGGML_BASE.exists():
        return C27R2_LIBGGML_BASE
    candidates = sorted(
        Path("/mnt/raid0/llm/kernels/builds").glob("cpu-*-c27*/bin/libggml-base.so"),
        reverse=True,
    )
    return candidates[0] if candidates else None


def _make_random_q2_0_blocks(n_blocks: int, seed: int = 42) -> bytes:
    rng = np.random.default_rng(seed)
    scales = rng.uniform(-2.0, 2.0, size=(n_blocks,)).astype(np.float16).view(np.uint8).reshape(n_blocks, 2)
    qs = rng.integers(0, 256, size=(n_blocks, 16), dtype=np.uint8)
    raw = np.concatenate([scales, qs], axis=1)
    return raw.tobytes()


def _ref_dequant_q2_0(raw_bytes: bytes) -> np.ndarray:
    n_blocks = len(raw_bytes) // 18
    raw = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 18)
    d = raw[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(n_blocks, 1)
    qs = raw[:, 2:18]
    out = np.empty((n_blocks, 64), dtype=np.float32)
    for j in range(64):
        q = ((qs[:, j // 4] >> ((j % 4) * 2)) & 0x03).astype(np.int32) - 1
        out[:, j] = q.astype(np.float32) * d[:, 0]
    return out.reshape(-1)


def _ref_dequant_q4_0(raw_bytes: bytes) -> np.ndarray:
    n_blocks = len(raw_bytes) // 18
    raw = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 18)
    d = raw[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(n_blocks, 1)
    qs = raw[:, 2:18]
    out = np.empty((n_blocks, 32), dtype=np.float32)
    for j in range(16):
        x0 = (qs[:, j] & 0x0F).astype(np.int32) - 8
        x1 = (qs[:, j] >> 4).astype(np.int32) - 8
        out[:, j] = x0.astype(np.float32) * d[:, 0]
        out[:, j + 16] = x1.astype(np.float32) * d[:, 0]
    return out.reshape(-1)


def _write_synthetic_gguf(
    path: Path,
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    alignment: int = 32,
) -> None:
    kv_parts = []
    # general.architecture = "inkling2_loop"
    for k, v in [("general.architecture", "inkling2_loop"), ("general.name", "synthetic-test")]:
        kb = k.encode("utf-8")
        vb = v.encode("utf-8")
        kv_parts.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb)
    # general.alignment = alignment (u32)
    ak = b"general.alignment"
    kv_parts.append(struct.pack("<Q", len(ak)) + ak + struct.pack("<II", 4, alignment))
    kv_blob = b"".join(kv_parts)

    offsets = []
    cur = 0
    for _, _, _, payload in tensors:
        offsets.append(cur)
        cur = align_up(cur + len(payload), alignment)

    tinfo_parts = []
    for (name, dims, ttype, _), off in zip(tensors, offsets, strict=True):
        nb = name.encode("utf-8")
        tinfo_parts.append(
            struct.pack("<Q", len(nb))
            + nb
            + struct.pack("<I", len(dims))
            + struct.pack(f"<{len(dims)}Q", *dims)
            + struct.pack("<IQ", ttype, off)
        )

    header = (
        GGUF_MAGIC
        + struct.pack("<IQQ", 3, len(tensors), 3)
        + kv_blob
        + b"".join(tinfo_parts)
    )
    data_start = align_up(len(header), alignment)
    with path.open("wb") as fp:
        fp.write(header)
        fp.write(b"\x00" * (data_start - len(header)))
        for idx, (_, _, _, payload) in enumerate(tensors):
            assert fp.tell() == data_start + offsets[idx]
            fp.write(payload)
            if idx + 1 < len(tensors):
                pad = (data_start + offsets[idx + 1]) - fp.tell()
                fp.write(b"\x00" * pad)


def test_exact_q2_0_to_q4_0_bit_exact_including_subnormals() -> None:
    # Include normal, zero, negative, and subnormal FP16 scales plus all 4 2-bit patterns.
    scales_u16 = np.array([0x0000, 0x0001, 0x03FF, 0x3C00, 0xBC00, 0x5123], dtype=np.uint16)
    blocks = []
    rng = np.random.default_rng(123)
    for s in scales_u16:
        sb = struct.pack("<H", int(s))
        qs = rng.integers(0, 256, size=(16,), dtype=np.uint8).tobytes()
        blocks.append(sb + qs)
    src = b"".join(blocks) + _make_random_q2_0_blocks(64, seed=7)

    dst = exact_q2_0_to_q4_0(src)
    assert len(dst) == 2 * len(src)

    f_q2 = _ref_dequant_q2_0(src)
    f_q4 = _ref_dequant_q4_0(dst)
    assert np.array_equal(f_q2, f_q4)

    lib_path = _find_libggml_base()
    if lib_path is not None:
        lib = GgmlLib(lib_path)
        n_blocks = len(src) // 18
        c_q2 = lib.dequantize_rows(GGML_TYPE_Q2_0, src, 64, n_blocks)
        c_q4 = lib.dequantize_rows(GGML_TYPE_Q4_0, dst, 64, n_blocks)
        assert np.array_equal(c_q2, c_q4)
        assert np.array_equal(c_q2.reshape(-1), f_q2)


def test_surgical_requantize_preserves_untouched_tensors_byte_for_byte(tmp_path: Path) -> None:
    src_path = tmp_path / "in.gguf"
    dst_path = tmp_path / "out.gguf"

    # 3 untouched tensors (F32, BF16, IQ4_NL) + 2 Q2_0 tensors (ne0=128 divisible by 64 & 32).
    f32_payload = np.arange(32, dtype=np.float32).tobytes()
    bf16_payload = np.arange(64, dtype=np.uint16).tobytes()
    iq4_nl_payload = bytes(range(18 * 4))  # (128,) = 4 blocks * 18 bytes
    q2_a = _make_random_q2_0_blocks(18 * 4, seed=11)  # dims=(1152, 2, 2) -> 18 blocks/row * 4 rows
    q2_b = _make_random_q2_0_blocks(2 * 3, seed=22)   # dims=(128, 3)

    tensors = [
        ("output_norm.weight", (32,), 0, f32_payload),
        ("blk.0.ffn_down_exps.weight", (1152, 2, 2), GGML_TYPE_Q2_0, q2_a),
        ("token_embd.weight", (64,), 30, bf16_payload),
        ("blk.1.ffn_down_exps.weight", (128, 3), GGML_TYPE_Q2_0, q2_b),
        ("blk.2.ffn_down_exps.weight", (128,), 20, iq4_nl_payload),
    ]
    _write_synthetic_gguf(src_path, tensors, alignment=32)

    lib_path = _find_libggml_base()
    report = surgical_requantize_gguf(
        src_path,
        dst_path,
        to_type=GGML_TYPE_Q4_0,
        from_type=GGML_TYPE_Q2_0,
        mode="exact",
        libggml_base=lib_path,
        verify_rows=-1,
        verify_untouched_sha256=True,
    )

    assert report["total_tensors"] == 5
    assert report["converted_tensor_count"] == 2
    assert report["untouched_tensor_count"] == 3
    assert report["untouched_byte_for_byte_verified"] is True

    out_hdr = parse_gguf_header(dst_path)
    out_by_name = {t.name: t for t in out_hdr.tensors}
    assert out_by_name["blk.0.ffn_down_exps.weight"].ttype == GGML_TYPE_Q4_0
    assert out_by_name["blk.1.ffn_down_exps.weight"].ttype == GGML_TYPE_Q4_0
    assert out_by_name["blk.2.ffn_down_exps.weight"].ttype == 20

    with dst_path.open("rb") as fp:
        for name, expected_bytes in [
            ("output_norm.weight", f32_payload),
            ("token_embd.weight", bf16_payload),
            ("blk.2.ffn_down_exps.weight", iq4_nl_payload),
        ]:
            t = out_by_name[name]
            fp.seek(out_hdr.data_start + t.offset)
            assert fp.read(t.nbytes) == expected_bytes

    if lib_path is not None:
        for rec in report["converted_tensors"]:
            assert rec["max_abs_err"] == 0.0
            assert rec["rmse"] == 0.0


def test_surgical_requantize_ggml_mode_iq4_nl(tmp_path: Path) -> None:
    lib_path = _find_libggml_base()
    if lib_path is None:
        pytest.skip("libggml-base.so not available")

    src_path = tmp_path / "in_iq4.gguf"
    dst_path = tmp_path / "out_iq4.gguf"
    q2_payload = _make_random_q2_0_blocks(18 * 2, seed=99)  # (1152, 2)
    f32_payload = np.linspace(-1.0, 1.0, 16, dtype=np.float32).tobytes()
    _write_synthetic_gguf(
        src_path,
        [
            ("norm.weight", (16,), 0, f32_payload),
            ("blk.0.ffn_down_exps.weight", (1152, 2), GGML_TYPE_Q2_0, q2_payload),
        ],
    )

    report = surgical_requantize_gguf(
        src_path,
        dst_path,
        to_type=20,  # IQ4_NL
        from_type=GGML_TYPE_Q2_0,
        mode="ggml",
        libggml_base=lib_path,
        verify_rows=-1,
    )
    assert report["converted_tensor_count"] == 1
    assert report["untouched_byte_for_byte_verified"] is True
    rec = report["converted_tensors"][0]
    assert rec["dst_type"] == "IQ4_NL"
    assert rec["conversion_mode"] == "ggml_f32_requant"
    assert rec["rmse"] is not None and rec["rmse"] < 0.15


def test_rejects_kquant_target_for_ne0_1152(tmp_path: Path) -> None:
    src_path = tmp_path / "in_1152.gguf"
    dst_path = tmp_path / "out_1152.gguf"
    q2_payload = _make_random_q2_0_blocks(18, seed=3)
    _write_synthetic_gguf(
        src_path,
        [("blk.0.ffn_down_exps.weight", (1152, 1), GGML_TYPE_Q2_0, q2_payload)],
    )
    with pytest.raises(ValueError, match="not divisible by block size 256"):
        surgical_requantize_gguf(
            src_path,
            dst_path,
            to_type=12,  # Q4_K requires ne0 % 256 == 0
            from_type=GGML_TYPE_Q2_0,
            dry_run=True,
        )


def test_ggml_tensor_nbytes_matches_inkling_shape() -> None:
    assert ggml_tensor_nbytes((1152, 2304, 128), GGML_TYPE_Q2_0) == 95_551_488
    assert ggml_tensor_nbytes((1152, 2304, 128), GGML_TYPE_Q4_0) == 191_102_976
