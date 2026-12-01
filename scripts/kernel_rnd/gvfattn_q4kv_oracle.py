"""NumPy MFMA 16x16x16 lane-map oracle for q4_0 KV GQA-verify attention (AK-GVFATTN-Q4KV-DESIGN).

Models and verifies (CPU-only, zero GPU execution):
1. Stock ``block_q4_0`` binary layout and exact ``dequantize_row_q4_0`` matching
   ``ggml/src/ggml-common.h:194-198`` and ``ggml/src/ggml-quants.c:459-477``.
2. CDNA2 (gfx90a) ``v_mfma_f32_16x16x16f16`` wave64 lane-to-element maps
   (``fattn-gqa-verify.cu:16-19``):
     - A[i, k]  : i = l % 16,          k = 4 * (l // 16) + 0..3
     - B[k, j]  : j = l % 16,          k = 4 * (l // 16) + 0..3
     - D[i, j]  : i = 4 * (l // 16) + 0..3, j = l % 16
3. Stock ``block_q4_0`` K fragment map: one 32-bit dword per lane per 32-dim block
   (bytes ``qs[4*kq .. 4*kq+3]``) feeds BOTH ``k_half = 0`` (low nibbles) and
   ``k_half = 1`` (high nibbles) with zero write-time permutation and zero cross-lane
   shuffles.
4. Token-contiguous ``V^T`` packing: transposes ``qs[key][j]`` across 16 keys so lane
   ``l = 16*kq + li`` loads one 32-bit dword of 4 consecutive tokens' bytes for dims
   ``32*b + li`` (low nibbles) and ``32*b + 16 + li`` (high nibbles), plus 4 broadcast
   ``fp16`` token scales ``d_v[4*kq .. 4*kq+3]``.
5. Bit-exact IEEE-754 ``float16`` magic-number nibble decode (``0x64006400`` trick)
   with both natural ``[0, 1, 2, 3]`` and zero-shuffle ``[0, 2, 1, 3]`` lane orders.
6. Swapped-operand ``S^T = K @ Q^T``, register-resident ``P^T`` bijection into
   ``O^T = V^T @ P^T`` (eliminating ``sP`` and one intra-chunk barrier).
7. Analytical geometry (``R = gqa * n_q``, ``ntiles = ceil(R/16)``), LDS byte budgets,
   FOSCAR affine-folding break-even (``g = 2 * h_q``), and byte-floor ratio metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

QK4_0 = 32
QK8_0 = 32
BLOCK_Q4_0_BYTES = 18  # 2 B ggml_half d + 16 B uint8 qs[16]
BLOCK_Q8_0_BYTES = 34  # 2 B ggml_half d + 32 B int8  qs[32]
MFMA_M = 16
MFMA_N = 16
MFMA_K = 16
WAVE_SIZE = 64
GV_MAX_NQ = 16
GV_MIN_WAVES = 4
GV_D = 256


# ---------------------------------------------------------------------------
# 1. Stock ggml block_q4_0 packing & exact dequantize_row_q4_0
# ---------------------------------------------------------------------------


def pack_block_q4_0(scales_f16: np.ndarray, nibbles: np.ndarray) -> np.ndarray:
    """Pack ``(scales_f16, nibbles)`` into raw ``block_q4_0`` bytes.

    Parameters
    ----------
    scales_f16:
        ``float16`` array of shape ``(..., n_blocks)``.
    nibbles:
        Unsigned 4-bit integer codes in ``[0, 15]`` of shape ``(..., n_blocks, 32)``.
        Element ``j in 0..15`` goes into the low nibble of ``qs[j]`` and element
        ``j + 16`` goes into the high nibble of ``qs[j]`` (``ggml-quants.c:469-475``).

    Returns
    -------
    np.ndarray
        ``uint8`` array of shape ``(..., n_blocks, 18)``.
    """
    scales = np.asarray(scales_f16, dtype=np.float16)
    q = np.asarray(nibbles, dtype=np.uint8)
    if q.shape[-1] != QK4_0:
        raise ValueError(f"Expected last dim {QK4_0}, got {q.shape[-1]}")
    if q.shape[:-1] != scales.shape:
        raise ValueError(f"Shape mismatch: scales {scales.shape} vs nibbles {q.shape}")
    if int(q.max()) > 15:
        raise ValueError("q4_0 nibbles must be in [0, 15]")

    prefix = scales.shape
    out = np.empty((*prefix, BLOCK_Q4_0_BYTES), dtype=np.uint8)
    d_bytes = np.ascontiguousarray(scales).view(np.uint8).reshape((*prefix, 2))
    out[..., :2] = d_bytes
    lo = q[..., : QK4_0 // 2] & np.uint8(0x0F)
    hi = q[..., QK4_0 // 2 :] & np.uint8(0x0F)
    out[..., 2:] = lo | (hi << np.uint8(4))
    return out


def quantize_row_q4_0_ref(x: np.ndarray) -> np.ndarray:
    """Reference symmetric ``q4_0`` quantizer matching ``ggml-quants.c:quantize_row_q4_0_ref``."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.shape[-1] % QK4_0 != 0:
        raise ValueError(f"Last dim {arr.shape[-1]} must be a multiple of {QK4_0}")
    n_blocks = arr.shape[-1] // QK4_0
    blocks = arr.reshape((*arr.shape[:-1], n_blocks, QK4_0))

    # Signed max-abs element determines d = max_signed / -8.0f (matching ggml)
    abs_blocks = np.abs(blocks)
    argmax = np.argmax(abs_blocks, axis=-1, keepdims=True)
    max_signed = np.take_along_axis(blocks, argmax, axis=-1)[..., 0]
    d_f32 = max_signed / np.float32(-8.0)
    id_f32 = np.where(d_f32 != 0.0, np.float32(1.0) / d_f32, np.float32(0.0))

    # ggml uses truncating cast after +8.5f clamped to [0, 15]
    scaled = blocks * id_f32[..., None] + np.float32(8.5)
    nibbles = np.clip(np.trunc(scaled), 0.0, 15.0).astype(np.uint8)
    return pack_block_q4_0(d_f32.astype(np.float16), nibbles)


def dequantize_row_q4_0(raw_blocks: np.ndarray) -> np.ndarray:
    """Exact NumPy equivalent of ``ggml/src/ggml-quants.c:459-477`` ``dequantize_row_q4_0``.

    Parameters
    ----------
    raw_blocks:
        ``uint8`` array of shape ``(..., n_blocks, 18)``.

    Returns
    -------
    np.ndarray
        ``float32`` array of shape ``(..., n_blocks * 32)``.
    """
    raw = np.asarray(raw_blocks, dtype=np.uint8)
    if raw.shape[-1] != BLOCK_Q4_0_BYTES:
        raise ValueError(f"Expected {BLOCK_Q4_0_BYTES} bytes/block, got {raw.shape[-1]}")

    prefix = raw.shape[:-1]  # (..., n_blocks)
    d_f16 = np.ascontiguousarray(raw[..., :2]).view(np.float16).reshape(prefix)
    d_f32 = d_f16.astype(np.float32)[..., None]
    qs = raw[..., 2:]  # (..., n_blocks, 16)

    x0 = (qs & np.uint8(0x0F)).astype(np.int32) - 8
    x1 = (qs >> np.uint8(4)).astype(np.int32) - 8

    y = np.empty((*prefix, QK4_0), dtype=np.float32)
    y[..., : QK4_0 // 2] = x0.astype(np.float32) * d_f32
    y[..., QK4_0 // 2 :] = x1.astype(np.float32) * d_f32
    return y.reshape((*prefix[:-1], prefix[-1] * QK4_0))


# ---------------------------------------------------------------------------
# 2. gfx90a v_mfma_f32_16x16x16f16 lane maps and fragment emulator
# ---------------------------------------------------------------------------


def mfma_lane_coords() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(lane, li, kq)`` arrays for a CDNA2 wave64."""
    lanes = np.arange(WAVE_SIZE, dtype=np.int32)
    return lanes, lanes % 16, lanes // 16


def mfma_a_coords() -> tuple[np.ndarray, np.ndarray]:
    """Return ``(i, k)`` index arrays of shape ``(64, 4)`` for ``A[i, k]``."""
    _, li, kq = mfma_lane_coords()
    t = np.arange(4, dtype=np.int32)[None, :]
    i = np.broadcast_to(li[:, None], (WAVE_SIZE, 4)).copy()
    k = 4 * kq[:, None] + t
    flat = (i * MFMA_K + k).reshape(-1)
    assert np.array_equal(np.sort(flat), np.arange(MFMA_M * MFMA_K))
    return i, k


def mfma_b_coords() -> tuple[np.ndarray, np.ndarray]:
    """Return ``(k, j)`` index arrays of shape ``(64, 4)`` for ``B[k, j]``."""
    _, li, kq = mfma_lane_coords()
    t = np.arange(4, dtype=np.int32)[None, :]
    k = 4 * kq[:, None] + t
    j = np.broadcast_to(li[:, None], (WAVE_SIZE, 4)).copy()
    flat = (k * MFMA_N + j).reshape(-1)
    assert np.array_equal(np.sort(flat), np.arange(MFMA_K * MFMA_N))
    return k, j


def mfma_d_coords() -> tuple[np.ndarray, np.ndarray]:
    """Return ``(i, j)`` index arrays of shape ``(64, 4)`` for ``D[i, j]``."""
    _, li, kq = mfma_lane_coords()
    v = np.arange(4, dtype=np.int32)[None, :]
    i = 4 * kq[:, None] + v
    j = np.broadcast_to(li[:, None], (WAVE_SIZE, 4)).copy()
    flat = (i * MFMA_N + j).reshape(-1)
    assert np.array_equal(np.sort(flat), np.arange(MFMA_M * MFMA_N))
    return i, j


def verify_swapped_p_register_bijection() -> bool:
    """Prove ``S^T = K @ Q^T`` accumulator ``D`` equals ``O^T = V^T @ P^T`` operand ``B``.

    In ``S^T = K @ Q^T``, ``D`` has shape ``[16 keys, 16 rows]`` with lane ``l`` owning
    ``(key = 4*kq + v, row = li)``. In ``O^T = V^T @ P^T``, ``B = P^T`` has shape
    ``[16 keys, 16 rows]`` with lane ``l`` owning ``(key = 4*kq + t, row = li)``.
    The coordinates match identically for every ``(lane, elem)`` — zero shuffles,
    zero LDS round-trip for ``P``.
    """
    d_key, d_row = mfma_d_coords()
    b_key, b_row = mfma_b_coords()
    return bool(np.array_equal(d_key, b_key) and np.array_equal(d_row, b_row))


def load_mfma_a_fragment(mat_16x16: np.ndarray) -> np.ndarray:
    """Pack a ``(16, 16)`` matrix into wave64 MFMA ``A`` fragments of shape ``(64, 4)``."""
    i, k = mfma_a_coords()
    return mat_16x16[i, k]


def load_mfma_b_fragment(mat_16x16: np.ndarray) -> np.ndarray:
    """Pack a ``(16, 16)`` matrix into wave64 MFMA ``B`` fragments of shape ``(64, 4)``."""
    k, j = mfma_b_coords()
    return mat_16x16[k, j]


def store_mfma_a_fragment(frags_64x4: np.ndarray) -> np.ndarray:
    """Unpack wave64 MFMA ``A`` fragments ``(64, 4)`` into a ``(16, 16)`` matrix."""
    i, k = mfma_a_coords()
    out = np.empty((MFMA_M, MFMA_K), dtype=frags_64x4.dtype)
    out[i, k] = frags_64x4
    return out


def store_mfma_d_fragment(frags_64x4: np.ndarray) -> np.ndarray:
    """Unpack wave64 MFMA ``D`` fragments ``(64, 4)`` into a ``(16, 16)`` matrix."""
    i, j = mfma_d_coords()
    out = np.empty((MFMA_M, MFMA_N), dtype=frags_64x4.dtype)
    out[i, j] = frags_64x4
    return out


def mfma_16x16x16_f16_emulate(
    a_frags: np.ndarray,
    b_frags: np.ndarray,
    c_frags: np.ndarray | None = None,
) -> np.ndarray:
    """Emulate ``v_mfma_f32_16x16x16f16(A, B, C)`` on wave64 fragments.

    ``a_frags`` and ``b_frags`` have shape ``(64, 4)`` (``float16``); ``c_frags`` has
    shape ``(64, 4)`` (``float32``). Returns ``d_frags`` of shape ``(64, 4)`` (``float32``).
    """
    a_f16 = np.asarray(a_frags, dtype=np.float16)
    b_f16 = np.asarray(b_frags, dtype=np.float16)
    if a_f16.shape != (WAVE_SIZE, 4) or b_f16.shape != (WAVE_SIZE, 4):
        raise ValueError(f"Expected (64, 4) fragments, got A={a_f16.shape}, B={b_f16.shape}")

    a_mat = store_mfma_a_fragment(a_f16).astype(np.float32)
    bk, bj = mfma_b_coords()
    b_mat = np.empty((MFMA_K, MFMA_N), dtype=np.float32)
    b_mat[bk, bj] = b_f16.astype(np.float32)

    prod = a_mat @ b_mat
    di, dj = mfma_d_coords()
    d_frags = prod[di, dj].astype(np.float32)
    if c_frags is not None:
        d_frags = (d_frags + np.asarray(c_frags, dtype=np.float32)).astype(np.float32)
    return d_frags


# ---------------------------------------------------------------------------
# 3. Bit-exact magic-number packed-f16 decode (0x64006400)
# ---------------------------------------------------------------------------


def decode_dword_q4_0_magic_f16(
    w_u32: np.ndarray,
    d_f16: np.ndarray,
    *,
    pair_order_0213: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode one 32-bit dword of 4 packed ``block_q4_0`` bytes via the ``0x64006400`` trick.

    Given ``w = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)``:
      - ``(w & 0x000F000F) | 0x64006400`` -> ``f16x2(1024 + lo(b0), 1024 + lo(b2))``
      - ``((w >> 8) & 0x000F000F) | 0x64006400`` -> ``f16x2(1024 + lo(b1), 1024 + lo(b3))``
      - ``(w & 0x00F000F0) | 0x64006400`` -> ``f16x2(1024 + 16*hi(b0), 1024 + 16*hi(b2))``
      - ``((w >> 8) & 0x00F000F0) | 0x64006400`` -> ``f16x2(1024 + 16*hi(b1), 1024 + 16*hi(b3))``

    Centering in ``float16`` BEFORE multiplying by ``d``:
      - low nibbles : ``v_pk_add_f16(x, -1032.0)`` -> exact ``c - 8``
      - high nibbles: ``v_pk_fma_f16(x, 1/16, -72.0)`` -> exact ``c - 8``

    Parameters
    ----------
    w_u32:
        ``uint32`` array of shape ``(...)``.
    d_f16:
        ``float16`` scale array of shape ``(...)`` (1 shared scale for K) or
        ``(..., 4)`` (4 per-token scales for V).
    pair_order_0213:
        If ``True``, return elements in zero-shuffle ``[e0, e2, e1, e3]`` order
        (matches the two ``half2`` words produced directly by ``v_and_or_b32`` without
        any ``v_perm_b32``, assuming the paired MFMA operand is pre-permuted ``[0, 2, 1, 3]``).
        If ``False``, return natural ``[e0, e1, e2, e3]`` order.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(lo_f16, hi_f16)`` each of shape ``(..., 4)``, ``float16``.
    """
    w = np.asarray(w_u32, dtype=np.uint32)
    w8 = w >> np.uint32(8)

    # Low nibbles: bytes (0, 2) and (1, 3) as little-endian uint16 pairs -> float16
    lo_02_u32 = (w & np.uint32(0x000F000F)) | np.uint32(0x64006400)
    lo_13_u32 = (w8 & np.uint32(0x000F000F)) | np.uint32(0x64006400)

    lo_02 = np.ascontiguousarray(lo_02_u32).view(np.float16).reshape((*w.shape, 2))
    lo_13 = np.ascontiguousarray(lo_13_u32).view(np.float16).reshape((*w.shape, 2))
    lo_02 = lo_02 - np.float16(1032.0)
    lo_13 = lo_13 - np.float16(1032.0)

    # High nibbles: bytes (0, 2) and (1, 3) -> 1024 + 16*c -> (1024 + 16*c)*(1/16) - 72 = c - 8
    hi_02_u32 = (w & np.uint32(0x00F000F0)) | np.uint32(0x64006400)
    hi_13_u32 = (w8 & np.uint32(0x00F000F0)) | np.uint32(0x64006400)

    hi_02 = np.ascontiguousarray(hi_02_u32).view(np.float16).reshape((*w.shape, 2))
    hi_13 = np.ascontiguousarray(hi_13_u32).view(np.float16).reshape((*w.shape, 2))
    hi_02 = hi_02 * np.float16(0.0625) - np.float16(72.0)
    hi_13 = hi_13 * np.float16(0.0625) - np.float16(72.0)

    if pair_order_0213:
        lo_c = np.concatenate([lo_02, lo_13], axis=-1)
        hi_c = np.concatenate([hi_02, hi_13], axis=-1)
    else:
        lo_c = np.stack([lo_02[..., 0], lo_13[..., 0], lo_02[..., 1], lo_13[..., 1]], axis=-1)
        hi_c = np.stack([hi_02[..., 0], hi_13[..., 0], hi_02[..., 1], hi_13[..., 1]], axis=-1)

    d = np.asarray(d_f16, dtype=np.float16)
    if d.shape == w.shape:
        d_bcast = d[..., None]
    elif d.shape == (*w.shape, 4):
        d_bcast = d[..., [0, 2, 1, 3]] if pair_order_0213 else d
    else:
        raise ValueError(f"Scale shape {d.shape} incompatible with w shape {w.shape}")

    return (lo_c * d_bcast).astype(np.float16), (hi_c * d_bcast).astype(np.float16)


# ---------------------------------------------------------------------------
# 4. K-side stock block_q4_0 -> MFMA 16x16x16 lane map (1 dword / lane)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KQ4LaneMap:
    """Explicit lane-to-(key, dim, byte, shift) mapping for stock ``block_q4_0`` K."""

    head_dim: int
    n_blocks: int
    key: np.ndarray  # (n_blocks, 2, 64, 4)
    dim: np.ndarray  # (n_blocks, 2, 64, 4)
    qs_byte: np.ndarray  # (n_blocks, 2, 64, 4) byte index within block.qs[0..15]
    bit_shift: np.ndarray  # (n_blocks, 2, 64, 4) 0 for k_half=0, 4 for k_half=1
    dword_byte_start: np.ndarray  # (64,) = 4 * kq (one contiguous 4-byte dword per lane!)
    aos_qs_mod4: np.ndarray  # (n_blocks,) byte offset (18*b + 2) % 4 in stock AoS layout


def k_q4_0_lane_map(head_dim: int = GV_D) -> KQ4LaneMap:
    """Construct and coverage-assert the stock ``block_q4_0`` K -> MFMA 16x16x16 lane map.

    For a 16-key x ``head_dim`` tile (``n_blocks = head_dim // 32`` blocks per key):
    lane ``l = 16*kq + li`` reads ONE 32-bit dword ``qs[4*kq .. 4*kq + 3]`` of key ``li``'s
    stock ``block_q4_0``; its low nibbles supply ``k_half = 0`` (dims ``32*b + 4*kq + 0..3``)
    and its high nibbles supply ``k_half = 1`` (dims ``32*b + 16 + 4*kq + 0..3``).
    """
    if head_dim % QK4_0 != 0:
        raise ValueError(f"head_dim={head_dim} must be a multiple of {QK4_0}")
    n_blocks = head_dim // QK4_0
    _, li, kq = mfma_lane_coords()
    t = np.arange(4, dtype=np.int32)[None, :]

    key = np.empty((n_blocks, 2, WAVE_SIZE, 4), dtype=np.int32)
    dim = np.empty((n_blocks, 2, WAVE_SIZE, 4), dtype=np.int32)
    qs_byte = np.empty((n_blocks, 2, WAVE_SIZE, 4), dtype=np.int32)
    bit_shift = np.empty((n_blocks, 2, WAVE_SIZE, 4), dtype=np.int32)

    for b in range(n_blocks):
        for kh in range(2):
            key[b, kh] = li[:, None]
            dim[b, kh] = b * QK4_0 + kh * (QK4_0 // 2) + 4 * kq[:, None] + t
            qs_byte[b, kh] = 4 * kq[:, None] + t
            bit_shift[b, kh] = kh * 4

    # Coverage assertion: every (key, dim) in [0..15] x [0..head_dim-1] covered exactly once
    flat = (key * head_dim + dim).reshape(-1)
    assert np.array_equal(np.sort(flat), np.arange(MFMA_M * head_dim)), (
        "K lane map must cover each (key, dim) exactly once"
    )
    # Contiguity assertion: both k_half=0 and k_half=1 read the exact same 4 bytes 4*kq..4*kq+3
    assert np.array_equal(qs_byte[:, 0], qs_byte[:, 1])

    aos_qs_mod4 = np.array([(b * BLOCK_Q4_0_BYTES + 2) % 4 for b in range(n_blocks)], dtype=np.int32)
    return KQ4LaneMap(
        head_dim=head_dim,
        n_blocks=n_blocks,
        key=key,
        dim=dim,
        qs_byte=qs_byte,
        bit_shift=bit_shift,
        dword_byte_start=4 * kq,
        aos_qs_mod4=aos_qs_mod4,
    )


def decode_k_tile_q4_0_to_mfma(
    raw_k_tile: np.ndarray,
    *,
    dtype: str = "f32",
    magic_f16: bool = False,
    pair_order_0213: bool = False,
) -> np.ndarray:
    """Decode a 16-key stock ``block_q4_0`` K tile directly into MFMA fragments (1 dword/lane).

    Parameters
    ----------
    raw_k_tile:
        ``uint8`` array of shape ``(16, n_blocks, 18)``.
    dtype:
        ``"f32"`` (bit-exact vs ``dequantize_row_q4_0``) or ``"f16"`` (MFMA operand dtype).
    magic_f16:
        If ``True`` (requires ``dtype="f16"``), use the exact ``0x64006400`` packed-f16
        instruction sequence.
    pair_order_0213:
        If ``True`` (with ``magic_f16=True``), emit fragments in ``[0, 2, 1, 3]`` order.

    Returns
    -------
    np.ndarray
        Fragments of shape ``(n_blocks, 2, 64, 4)`` where axis 1 is ``k_half in {0, 1}``.
    """
    raw = np.asarray(raw_k_tile, dtype=np.uint8)
    if raw.ndim != 3 or raw.shape[0] != MFMA_M or raw.shape[2] != BLOCK_Q4_0_BYTES:
        raise ValueError(f"Expected (16, n_blocks, 18), got {raw.shape}")
    if magic_f16 and dtype != "f16":
        raise ValueError("magic_f16=True requires dtype='f16'")

    n_blocks = raw.shape[1]
    _, li, kq = mfma_lane_coords()

    # Extract scale d (16, n_blocks) and view qs (16, n_blocks, 16) as 4 uint32 dwords/block
    d_f16 = np.ascontiguousarray(raw[:, :, :2]).view(np.float16).reshape((MFMA_M, n_blocks))
    qs_u32 = np.ascontiguousarray(raw[:, :, 2:]).view(np.uint32).reshape((MFMA_M, n_blocks, 4))

    # Each lane l=(li, kq) loads ONE uint32 dword and ONE fp16 scale per block b
    # Transpose to (n_blocks, 64) for clean per-block iteration
    w_lane = qs_u32[li, :, kq].T  # (n_blocks, 64) uint32
    d_lane = d_f16[li, :].T  # (n_blocks, 64) float16

    if magic_f16:
        lo_f16, hi_f16 = decode_dword_q4_0_magic_f16(
            w_lane, d_lane, pair_order_0213=pair_order_0213
        )
        return np.stack([lo_f16, hi_f16], axis=1)

    # Exact integer nibble extraction from the single loaded dword w_lane
    shifts = np.array([0, 8, 16, 24], dtype=np.uint32)[None, None, :]
    bytes_4 = (w_lane[..., None] >> shifts) & np.uint32(0xFF)
    n_lo = (bytes_4 & np.uint32(0x0F)).astype(np.int32) - 8
    n_hi = (bytes_4 >> np.uint32(4)).astype(np.int32) - 8
    d_f32 = d_lane.astype(np.float32)[..., None]

    lo_f32 = n_lo.astype(np.float32) * d_f32
    hi_f32 = n_hi.astype(np.float32) * d_f32
    out = np.stack([lo_f32, hi_f32], axis=1)  # (n_blocks, 2, 64, 4)
    if dtype == "f16":
        return out.astype(np.float16)
    if dtype == "f32":
        return out
    raise ValueError(f"Unsupported dtype={dtype!r}")


def reassemble_k_from_mfma(
    k_frags: np.ndarray,
    *,
    pair_order_0213: bool = False,
) -> np.ndarray:
    """Reassemble K MFMA fragments ``(n_blocks, 2, 64, 4)`` into ``(16, head_dim)``."""
    n_blocks = k_frags.shape[0]
    head_dim = n_blocks * QK4_0
    frags = k_frags[..., [0, 2, 1, 3]] if pair_order_0213 else k_frags
    out = np.empty((MFMA_M, head_dim), dtype=frags.dtype)
    for b in range(n_blocks):
        for kh in range(2):
            d0 = b * QK4_0 + kh * (QK4_0 // 2)
            out[:, d0 : d0 + 16] = store_mfma_a_fragment(frags[b, kh])
    return out


# ---------------------------------------------------------------------------
# 5. V-side token-contiguous V^T packing -> MFMA 16x16x16 lane map
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VQ4TokenContiguousMap:
    """Explicit lane-to-(token, dim, shift) mapping for token-contiguous ``V^T``."""

    head_dim: int
    n_blocks: int
    tok: np.ndarray  # (n_blocks, 2, 64, 4)
    dim: np.ndarray  # (n_blocks, 2, 64, 4)
    bit_shift: np.ndarray  # (n_blocks, 2, 64, 4) 0 for low half (dim%32 < 16), 4 for high half


def v_q4_0_token_contiguous_perm(head_dim: int = GV_D) -> VQ4TokenContiguousMap:
    """Construct and coverage-assert the token-contiguous ``V^T`` MFMA 16x16x16 lane map.

    In swapped ``O^T = V^T @ P^T`` (or unswapped ``O = P @ V``), each lane ``l = 16*kq + li``
    needs 4 consecutive tokens ``tok = 4*kq + 0..3`` for dim ``32*b + li`` (``d_half = 0``,
    low nibbles) and for dim ``32*b + 16 + li`` (``d_half = 1``, high nibbles).

    Asserts exact bijection: every ``(token, dim)`` in ``[0..15] x [0..head_dim-1]`` is
    covered exactly once.
    """
    if head_dim % QK4_0 != 0:
        raise ValueError(f"head_dim={head_dim} must be a multiple of {QK4_0}")
    n_blocks = head_dim // QK4_0
    _, li, kq = mfma_lane_coords()
    t = np.arange(4, dtype=np.int32)[None, :]

    tok = np.empty((n_blocks, 2, WAVE_SIZE, 4), dtype=np.int32)
    dim = np.empty((n_blocks, 2, WAVE_SIZE, 4), dtype=np.int32)
    bit_shift = np.empty((n_blocks, 2, WAVE_SIZE, 4), dtype=np.int32)

    for b in range(n_blocks):
        for dh in range(2):
            tok[b, dh] = 4 * kq[:, None] + t
            dim[b, dh] = b * QK4_0 + dh * (QK4_0 // 2) + li[:, None]
            bit_shift[b, dh] = dh * 4

    flat = (tok * head_dim + dim).reshape(-1)
    assert np.array_equal(np.sort(flat), np.arange(MFMA_K * head_dim)), (
        "V^T lane map must cover each (token, dim) exactly once"
    )
    return VQ4TokenContiguousMap(
        head_dim=head_dim,
        n_blocks=n_blocks,
        tok=tok,
        dim=dim,
        bit_shift=bit_shift,
    )


def pack_v_q4_0_token_contiguous(raw_v_tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Repack 16 tokens of stock ``block_q4_0`` V into token-contiguous SoA LDS layout.

    Parameters
    ----------
    raw_v_tile:
        ``uint8`` array of shape ``(16, n_blocks, 18)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        - ``vq_words``: ``uint32`` array of shape ``(n_blocks, 16, 4)`` indexed by
          ``[b, j=li, kq]``. Each dword holds 4 consecutive tokens' bytes
          ``(qs[4*kq+0][li], qs[4*kq+1][li], qs[4*kq+2][li], qs[4*kq+3][li])``.
        - ``vd_scales``: ``float16`` array of shape ``(n_blocks, 4, 4)`` indexed by
          ``[b, kq, t=0..3]``, holding the 4 token scales ``d_v[4*kq+t, b]`` broadcast
          across all 16 lanes ``li = 0..15``.
    """
    raw = np.asarray(raw_v_tile, dtype=np.uint8)
    if raw.ndim != 3 or raw.shape[0] != MFMA_K or raw.shape[2] != BLOCK_Q4_0_BYTES:
        raise ValueError(f"Expected (16, n_blocks, 18), got {raw.shape}")
    n_blocks = raw.shape[1]

    # Scales: (16, n_blocks) -> (n_blocks, 4, 4) [b, kq, t]
    d_f16 = np.ascontiguousarray(raw[:, :, :2]).view(np.float16).reshape((MFMA_K, n_blocks))
    vd_scales = np.ascontiguousarray(d_f16.T.reshape((n_blocks, 4, 4)))

    # Nibble bytes: (16 keys, n_blocks, 16 j) -> transpose to (n_blocks, 16 j, 16 keys)
    qs = raw[:, :, 2:]  # (16, n_blocks, 16)
    qs_t = np.ascontiguousarray(np.transpose(qs, (1, 2, 0)))  # (n_blocks, 16, 16)
    vq_words = qs_t.view(np.uint32).reshape((n_blocks, 16, 4))
    return vq_words, vd_scales


def decode_v_tile_q4_0_to_mfma(
    vq_words: np.ndarray,
    vd_scales: np.ndarray,
    *,
    dtype: str = "f32",
    magic_f16: bool = False,
    pair_order_0213: bool = False,
) -> np.ndarray:
    """Decode token-contiguous ``V^T`` LDS layout into MFMA ``A`` fragments ``(n_blocks, 2, 64, 4)``.

    Lane ``l = 16*kq + li`` reads ONE 32-bit dword ``vq_words[b, li, kq]`` and ONE
    4-element broadcast scale vector ``vd_scales[b, kq]``, producing BOTH ``d_half = 0``
    (dims ``32*b + li``) and ``d_half = 1`` (dims ``32*b + 16 + li``) fragments.
    """
    if magic_f16 and dtype != "f16":
        raise ValueError("magic_f16=True requires dtype='f16'")

    _, li, kq = mfma_lane_coords()
    w_lane = vq_words[:, li, kq]  # (n_blocks, 64) uint32
    d_lane = vd_scales[:, kq, :]  # (n_blocks, 64, 4) float16

    if magic_f16:
        lo_f16, hi_f16 = decode_dword_q4_0_magic_f16(
            w_lane, d_lane, pair_order_0213=pair_order_0213
        )
        return np.stack([lo_f16, hi_f16], axis=1)

    shifts = np.array([0, 8, 16, 24], dtype=np.uint32)[None, None, :]
    bytes_4 = (w_lane[..., None] >> shifts) & np.uint32(0xFF)
    n_lo = (bytes_4 & np.uint32(0x0F)).astype(np.int32) - 8
    n_hi = (bytes_4 >> np.uint32(4)).astype(np.int32) - 8
    d_f32 = d_lane.astype(np.float32)

    lo_f32 = n_lo.astype(np.float32) * d_f32
    hi_f32 = n_hi.astype(np.float32) * d_f32
    out = np.stack([lo_f32, hi_f32], axis=1)  # (n_blocks, 2, 64, 4)
    if dtype == "f16":
        return out.astype(np.float16)
    if dtype == "f32":
        return out
    raise ValueError(f"Unsupported dtype={dtype!r}")


def reassemble_v_from_mfma(
    vt_frags: np.ndarray,
    *,
    pair_order_0213: bool = False,
) -> np.ndarray:
    """Reassemble ``V^T`` MFMA ``A`` fragments ``(n_blocks, 2, 64, 4)`` into ``V`` ``(16, head_dim)``."""
    n_blocks = vt_frags.shape[0]
    head_dim = n_blocks * QK4_0
    frags = vt_frags[..., [0, 2, 1, 3]] if pair_order_0213 else vt_frags
    vt = np.empty((head_dim, MFMA_K), dtype=frags.dtype)
    for b in range(n_blocks):
        for dh in range(2):
            d0 = b * QK4_0 + dh * (QK4_0 // 2)
            vt[d0 : d0 + 16, :] = store_mfma_a_fragment(frags[b, dh])
    return np.ascontiguousarray(vt.T)


# ---------------------------------------------------------------------------
# 6. End-to-end swapped-operand q4_0 MFMA attention oracle (P stays in VGPRs)
# ---------------------------------------------------------------------------


def gv_swapped_q4kv_attention_oracle(
    q_rows: np.ndarray,
    raw_k: np.ndarray,
    raw_v: np.ndarray,
    scale: float,
    *,
    pair_order_0213: bool = True,
) -> np.ndarray:
    """Run full swapped-operand MFMA attention with register-direct q4_0 decode & P in registers.

    Computes ``S^T = K @ Q^T`` and ``O^T = V^T @ P^T`` in 16-key chunks using
    ``v_mfma_f32_16x16x16f16`` emulation, with online softmax reductions strictly across
    ``kq = 0..3`` (keeping ``P^T`` in wave64 registers without any LDS round-trip).

    Parameters
    ----------
    q_rows:
        ``float16`` or ``float32`` query matrix of shape ``(R, D)`` (padded to ``16 * ntiles``).
    raw_k, raw_v:
        ``uint8`` stock ``block_q4_0`` arrays of shape ``(n_kv, D // 32, 18)``, ``n_kv % 16 == 0``.
    scale:
        Softmax scaling factor (typically ``1 / sqrt(D)``).
    pair_order_0213:
        Use zero-shuffle ``[0, 2, 1, 3]`` magic-f16 order by pre-permuting ``Q^T`` fragments
        and ``P^T`` fragments once in registers.

    Returns
    -------
    np.ndarray
        Attention output of shape ``(R, D)``, ``float32``.
    """
    q = np.asarray(q_rows, dtype=np.float16)
    r_orig, head_dim = q.shape
    n_kv, n_blocks, bsz = raw_k.shape
    if bsz != BLOCK_Q4_0_BYTES or n_blocks * QK4_0 != head_dim:
        raise ValueError("Incompatible K/Q dimensions")
    if n_kv % MFMA_M != 0:
        raise ValueError(f"n_kv={n_kv} must be a multiple of {MFMA_M}")

    ntiles = (r_orig + MFMA_N - 1) // MFMA_N
    r_pad = ntiles * MFMA_N
    q_pad = np.zeros((r_pad, head_dim), dtype=np.float16)
    q_pad[:r_orig] = q

    # Preload Q^T B-fragments once per N-tile: (ntiles, n_blocks, 2, 64, 4)
    qt_frags = np.empty((ntiles, n_blocks, 2, WAVE_SIZE, 4), dtype=np.float16)
    for nt in range(ntiles):
        qt_tile = q_pad[nt * 16 : (nt + 1) * 16, :].T  # (D, 16)
        for b in range(n_blocks):
            for kh in range(2):
                d0 = b * QK4_0 + kh * 16
                frag = load_mfma_b_fragment(qt_tile[d0 : d0 + 16, :])
                if pair_order_0213:
                    frag = frag[:, [0, 2, 1, 3]]
                qt_frags[nt, b, kh] = frag

    # Running online-softmax state per N-tile (one scalar per row li=0..15, replicated across kq)
    m_run = np.full((ntiles, 16), -np.inf, dtype=np.float32)
    l_run = np.zeros((ntiles, 16), dtype=np.float32)
    # O^T accumulators: (ntiles, n_blocks, 2, 64, 4) f32
    ot_acc = np.zeros((ntiles, n_blocks, 2, WAVE_SIZE, 4), dtype=np.float32)

    _, li, _ = mfma_lane_coords()

    for k0 in range(0, n_kv, MFMA_M):
        # Decode 16-key K tile ONCE and reuse across all ntiles!
        k_frags = decode_k_tile_q4_0_to_mfma(
            raw_k[k0 : k0 + 16],
            dtype="f16",
            magic_f16=True,
            pair_order_0213=pair_order_0213,
        )
        # Pack & decode 16-key V^T tile ONCE and reuse across all ntiles!
        vq_words, vd_scales = pack_v_q4_0_token_contiguous(raw_v[k0 : k0 + 16])
        vt_frags = decode_v_tile_q4_0_to_mfma(
            vq_words,
            vd_scales,
            dtype="f16",
            magic_f16=True,
            pair_order_0213=pair_order_0213,
        )

        for nt in range(ntiles):
            # Step 1: S^T = K @ Q^T, shape (64, 4) f32: D[key=4kq+v, row=li]
            st_frag = np.zeros((WAVE_SIZE, 4), dtype=np.float32)
            for b in range(n_blocks):
                for kh in range(2):
                    st_frag = mfma_16x16x16_f16_emulate(
                        k_frags[b, kh], qt_frags[nt, b, kh], st_frag
                    )
            st_frag = st_frag * np.float32(scale)

            # Step 2: Online softmax strictly across kq=0..3 + v=0..3 (per row li=0..15)
            # Reshape (64, 4) -> (4 kq, 16 li, 4 v) -> max over (kq, v) gives (16 li,)
            st_3d = st_frag.reshape((4, 16, 4))
            chunk_max = np.max(st_3d, axis=(0, 2))
            m_new = np.maximum(m_run[nt], chunk_max)
            alpha = np.where(np.isneginf(m_run[nt]), np.float32(0.0), np.exp(m_run[nt] - m_new))

            p_3d = np.exp(st_3d - m_new[None, :, None]).astype(np.float32)
            chunk_sum = np.sum(p_3d, axis=(0, 2))
            l_run[nt] = l_run[nt] * alpha + chunk_sum
            m_run[nt] = m_new

            # P^T stays in registers! D[4*kq+v, li] == B[4*kq+t, li] (verified bijection!)
            pt_frag = p_3d.reshape((WAVE_SIZE, 4)).astype(np.float16)
            if pair_order_0213:
                pt_frag = pt_frag[:, [0, 2, 1, 3]]

            # Rescale O^T accumulators by alpha[li] (each lane's j=li is a single row!)
            ot_acc[nt] *= alpha[li][None, None, :, None]

            # Step 3: O^T += V^T @ P^T
            for b in range(n_blocks):
                for dh in range(2):
                    ot_acc[nt, b, dh] = mfma_16x16x16_f16_emulate(
                        vt_frags[b, dh], pt_frag, ot_acc[nt, b, dh]
                    )

    # Unpack O^T -> O (R, D) and normalize by l_run
    out = np.empty((r_pad, head_dim), dtype=np.float32)
    for nt in range(ntiles):
        ot_mat = np.empty((head_dim, 16), dtype=np.float32)
        for b in range(n_blocks):
            for dh in range(2):
                d0 = b * QK4_0 + dh * 16
                ot_mat[d0 : d0 + 16, :] = store_mfma_d_fragment(ot_acc[nt, b, dh])
        out[nt * 16 : (nt + 1) * 16, :] = (ot_mat / l_run[nt][None, :]).T
    return out[:r_orig]


# ---------------------------------------------------------------------------
# 7. Geometry, LDS sizing, FOSCAR break-even, and byte-floor metrics
# ---------------------------------------------------------------------------


def gv_smem_bytes_5141da459(nwaves: int, kc: int = 32, head_dim: int = GV_D) -> dict[str, int]:
    """Exact LDS byte breakdown matching ``fattn-gqa-verify.cu:122-125`` at ``5141da459``."""
    kstr = head_dim + 8
    vtstr = kc + 8
    pstr = kc + 8
    s_k = 2 * kc * kstr
    s_vt = 2 * head_dim * vtstr
    s_p = 2 * nwaves * 16 * pstr
    s_mask = 4 * GV_MAX_NQ * kc
    return {
        "sK": s_k,
        "sVt": s_vt,
        "kv_f16_total": s_k + s_vt,
        "sP": s_p,
        "smask": s_mask,
        "total": s_k + s_vt + s_p + s_mask,
    }


def gv_smem_bytes_q4_staged(kc: int = 32, head_dim: int = GV_D, *, pad_stride_bytes: int = 0) -> dict[str, int]:
    """LDS byte breakdown when staging raw ``q4_0`` codes (swapped operands, no ``sP``)."""
    n_blocks = head_dim // QK4_0
    # Unpadded raw q4_0 codes + scales: 18 B per block
    s_kq = kc * n_blocks * (16 + pad_stride_bytes)
    s_kd = kc * n_blocks * 2
    s_vtq = n_blocks * 16 * (kc + pad_stride_bytes)
    s_vtd = n_blocks * kc * 2
    s_mask = 4 * GV_MAX_NQ * kc
    return {
        "sKq": s_kq,
        "sKd": s_kd,
        "sVtq": s_vtq,
        "sVtd": s_vtd,
        "kv_q4_total": s_kq + s_kd + s_vtq + s_vtd,
        "sP": 0,
        "smask": s_mask,
        "total": s_kq + s_kd + s_vtq + s_vtd + s_mask,
    }


def gv_tile_geometry(
    gqa: int,
    n_q: int,
    *,
    head_dim: int = GV_D,
    kc: int = 32,
    min_waves: int = GV_MIN_WAVES,
) -> dict[str, int | float | bool]:
    """Exact ``fattn-gqa-verify.cu:881-888`` row, tile, wave, and register geometry."""
    r = gqa * n_q
    ntiles = (r + 15) // 16
    nwaves = max(ntiles, min_waves)
    useful_frac = r / (16.0 * ntiles)
    ot_acc_regs_single_wave = (head_dim // 16) * ntiles * 4
    return {
        "gqa": gqa,
        "n_q": n_q,
        "R": r,
        "ntiles": ntiles,
        "nwaves": nwaves,
        "idle_waves": nwaves - ntiles,
        "useful_row_fraction": round(useful_frac, 4),
        "lds_cut_eligible": nwaves == min_waves,
        "smem_5141da459_kc32_bytes": gv_smem_bytes_5141da459(nwaves, kc, head_dim)["total"],
        "ot_acc_regs_if_single_wave_loops_ntiles": ot_acc_regs_single_wave,
        "ot_acc_regs_if_one_tile_per_wave": (head_dim // 16) * 4,
    }


def foscar_folding_analysis(R: int, g: int = QK4_0) -> dict[str, float | int]:
    """Exact FOSCAR scalar and gfx90a MFMA-tile op counts per stored value at row count ``R``.

    In FOSCAR (arXiv 2611.09722, Eq. 3/4):
      - Per-value affine reconstruction: 1 fused scale+offset op per value (reused across
        all ``R`` query rows); on gfx90a packed-f16, ``v_pk_mul_f16`` is 0.50 VALU/value
        (or 1.00 VALU/value counting ``v_pk_add_f16`` centering).
      - General affine acc-fold (scale + offset kept): ``2 * R / g`` scalar ops/value,
        breaking even with per-value reconstruction (``1.0``) at ``g = 2 * R`` (``R = g / 2 = 16``
        for ``g = 32``; at ``n_q = 1``, ``R = h_q`` gives ``g = 2 * h_q``).
      - Symmetric centered ``q4_0`` acc-fold (offset ``-8`` absorbed into centering):
        ``R / g`` scalar ops/value (break-even ``R = g = 32`` in scalar accounting), OR on
        gfx90a 16-row MFMA tiles ``4 * ceil(R / 16) / 8 = 0.50 * ceil(R / 16)`` f32 FMAs
        per decoded value vs ``0.50`` packed-f16 ``v_pk_mul_f16`` (ties at ``N_tiles = 1``,
        strictly loses at ``N_tiles >= 2`` i.e. ``R >= 17``!).
    """
    ntiles = math.ceil(R / 16)
    return {
        "R": R,
        "g": g,
        "N_tiles": ntiles,
        "scalar_per_value_ops": 1.0,
        "scalar_acc_fold_affine_ops": (2.0 * R) / g,
        "scalar_acc_fold_symmetric_ops": float(R) / g,
        "scalar_breakeven_R_affine": g / 2.0,
        "scalar_breakeven_R_symmetric": float(g),
        "mfma_per_value_scale_valu": 0.5,
        "mfma_acc_fold_symmetric_scale_valu": 0.5 * ntiles,
        "mfma_acc_fold_affine_scale_valu": 1.0 * ntiles,
    }


def byte_floor_ratio(us_q4: float, us_q8: float) -> float:
    """Compute ``us_q4 / (us_q8 * (18 / 34))`` (intake-2880 U1 byte-floor metric)."""
    if us_q8 <= 0.0:
        raise ValueError("us_q8 must be positive")
    return us_q4 / (us_q8 * (BLOCK_Q4_0_BYTES / BLOCK_Q8_0_BYTES))
