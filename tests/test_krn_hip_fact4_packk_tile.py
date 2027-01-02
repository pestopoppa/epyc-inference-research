"""Unit tests for KRN-HIP-FACT4-PACKK-AND-ADAPTIVE-TILE-1 (CPU only)."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

_p = pathlib.Path(__file__).resolve().parents[1] / "scripts/kernel_rnd/autokernel/akx_fact4_packk_adaptive_tile.py"
_s = importlib.util.spec_from_file_location("akx_fact4", _p)
m = importlib.util.module_from_spec(_s)
sys.modules["akx_fact4"] = m
_s.loader.exec_module(m)


@pytest.mark.parametrize("fmt", ["fp16", "bf16"])
def test_all_bytes_all_zero_points_exact(fmt):
    bytes_ = np.arange(256, dtype=np.uint32)
    for zp in range(16):
        lo, hi = m.decode_corrected(bytes_, zp, fmt)
        elo, ehi = m.unpack_byte(bytes_)
        assert np.array_equal(lo, elo.astype(np.float32) - zp)
        assert np.array_equal(hi, ehi.astype(np.float32) - zp)


def test_bias_bases():
    assert m.biased_nibble(np.arange(16), "fp16").tolist() == [1024.0 + i for i in range(16)]
    assert m.biased_nibble(np.arange(16), "bf16").tolist() == [128.0 + i for i in range(16)]


def test_zero_point_column_parity_not_k_parity():
    zp = np.array([1, 2, 3, 4], np.uint8)
    pk = m.pack_zero_points(zp)
    assert [m.unpack_zero_point(pk, c) for c in range(4)] == [1, 2, 3, 4]


@pytest.mark.parametrize("group", [64, 128])
def test_cancellation_eager_vs_deferred(group):
    r = m.run_cancellation(group)
    assert r["eager"] == r["reference"] == 2.0**-18
    assert r["deferred_fp16"] == 0.0 and r["deferred_bf16"] == 0.0


def test_random_group_both_paths_close():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(128).astype(np.float32)
    q = rng.integers(0, 16, 128)
    e = m.group_dot_eager(a, q, 7, 0.5)
    d = m.group_dot_deferred(a, q, 7, 0.5)
    assert abs(float(e) - float(d)) < 0.5


def test_packk_interleave_order():
    rng = np.random.default_rng(1)
    k = rng.integers(0, 16, 64).astype(np.uint8)
    packed = (k[0::2] | (k[1::2] << 4)).astype(np.uint8)
    assert np.array_equal(m.interleave_packk(packed), k)


def _d(**kw):
    base = dict(K=256, group=128, row_stride_bytes=128, base_offset_bytes=0)
    base.update(kw)
    return m.packk_dispatch(**base)


def test_packk_dispatch_guards():
    assert _d().eligible and _d(group=64).eligible
    assert _d(group=32).reason == "group-not-64-128"
    assert _d(K=192, group=128).reason == "partial-group-K"
    assert _d(k_valid=200).reason == "k-tail-padded"
    assert _d(row_stride_bytes=129).reason == "odd-or-unaligned-row-stride"
    assert _d(row_stride_bytes=64).reason == "stride-smaller-than-packed-extent"
    assert _d(base_offset_bytes=8).reason == "misaligned-base-offset"
    assert _d(inner_stride=2).reason == "non-unit-inner-stride"
    assert not _d().eligible or _d().path == "packk"


def test_second_projection_differs_in_k():
    p1 = dict(K=256, group=128, row_stride_bytes=128)
    p2 = dict(K=192, group=128, row_stride_bytes=96)
    d1, d2 = m.packk_dispatch_both(p1, p2)
    assert d1.eligible and not d2.eligible and d2.path == "generic"


def test_adaptive_tile_halving_to_floor():
    assert m.m_tile_ladder(64) == [16, 32, 64]
    assert m.m_tile_ladder(128) == [16, 32, 64, 128]
    assert m.adaptive_m_tile(63) == 64
    assert m.adaptive_m_tile(31) == 32
    assert m.adaptive_m_tile(0) == 16
    assert m.adaptive_m_tile(15) == 16
    assert m.adaptive_m_tile(16) == 32
    assert m.adaptive_m_tile(5, configured=64) == 64
    with pytest.raises(ValueError):
        m.adaptive_m_tile(64)
    with pytest.raises(ValueError):
        m.m_tile_ladder(8)


@pytest.mark.parametrize("fmt", ["exl3_trellis_mcg", "exl3_mul1", "exl3"])
def test_exl3_negative_control(fmt):
    with pytest.raises(ValueError):
        m.affine_dispatch(fmt)
    assert not m.packk_dispatch(K=256, group=128, row_stride_bytes=128, fmt=fmt).eligible
    assert m.affine_dispatch("awq_int4_affine") == "affine_nibble"
