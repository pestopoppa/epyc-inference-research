import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import llvq_cpu_codec as L  # noqa: E402

GGUF = "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf"


def test_golay_weight_distribution():
    wd = np.bincount(L.CODEWORDS.sum(1), minlength=25)
    assert wd[[0, 8, 12, 16, 24]].tolist() == [1, 759, 2576, 759, 1]
    assert wd.sum() == 4096
    assert not ((L.CODEWORDS @ L.H.T) % 2).any()


def test_known_leech_minimal_vectors_and_rejects():
    v = np.zeros(24, dtype=np.int64)
    v[0], v[1] = 4, 4
    assert L.is_leech(v) and (v @ v) == 32
    o = np.zeros(24, dtype=np.int64)
    o[np.flatnonzero(L.CODEWORDS[np.argmax(L.CODEWORDS.sum(1) == 8)])] = 2
    assert L.is_leech(o) and (o @ o) == 32
    t = np.ones(24, dtype=np.int64)
    t[0] = -3
    assert L.is_leech(t) and (t @ t) == 32
    bad = v.copy()
    bad[0] = 2
    assert not L.is_leech(bad)
    assert not L.is_leech(np.array([2] * 4 + [0] * 20))  # norm 16, not codeword


def test_all_encoded_points_are_leech():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(1200, 24)) * rng.uniform(0.5, 3, size=(1200, 1))
    idx, lat = L.encode_blocks(y, topk=4)
    assert all(L.is_leech(v) for v in lat)
    assert all((v @ v == 0) or (v @ v >= 32) for v in lat)
    assert max(idx) < (1 << L.IDX_BITS)
    assert all(L.lattice_to_index(L.index_to_lattice(i)) == i for i in idx)
    assert all((L.index_to_lattice(i) == v).all() for i, v in zip(idx, lat))


def test_random_index_decode_is_leech():
    rng = np.random.default_rng(3)
    for _ in range(300):
        i = int(rng.integers(0, 1 << 13)) | (int(rng.integers(0, 3 ** 21)) << 13)
        assert L.is_leech(L.index_to_lattice(i))


def test_pack_roundtrip_1000():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(1024, 24)) * 2
    idx, lat = L.encode_blocks(y, topk=4)
    back = L.unpack48(L.pack48(idx))
    assert back == idx
    dec = np.stack([L.index_to_lattice(i) for i in back])
    assert (dec != lat).sum() == 0


def test_effective_bpw():
    assert L.IDX_BITS / L.DIM == 2.0
    assert L.effective_bpw(1) == pytest.approx(2.0 + 16 / 24)
    assert L.effective_bpw(17) == pytest.approx(2.0 + 16 / 408)
    assert L.effective_bpw(17) < L.REFERENCE_BPW["IQ2_XXS"]
    assert L.REFERENCE_BPW["IQ2_XS"] > L.REFERENCE_BPW["IQ2_XXS"] > L.REFERENCE_BPW["EXL3_2bpw"]


def test_fused_vs_decoded_dot_synthetic():
    rng = np.random.default_rng(5)
    gb, cols = 4, 24 * 4 * 3
    worst = 0.0
    for _ in range(6):
        row = (rng.normal(size=cols) * 0.02).astype(np.float32)
        p, s = L.quantize_row(row, gb, rms_grid=np.array([1.5, 2.5]))
        d = L.decode_row(p, s, gb)
        x = rng.normal(size=cols).astype(np.float32)
        worst = max(worst, abs(L.fused_dot(x, p, s, gb) - float(x @ d)))
        assert (L.decode_row(L.pack48(L.unpack48(p)), s, gb) == d).all()
    assert worst <= 1e-5


@pytest.mark.skipif(not Path(GGUF).exists(), reason="real GGUF absent")
def test_real_slice_roundtrip_and_dot():
    gb = 17
    w = L.load_real_slice(GGUF, "blk.0.ffn_gate_exps.weight", 2, 24 * gb * 2)
    rng = np.random.default_rng(2)
    for row in w:
        p, s = L.quantize_row(row, gb, rms_grid=np.array([2.0, 2.5]))
        d = L.decode_row(p, s, gb)
        assert (L.decode_row(L.pack48(L.unpack48(p)), s, gb) == d).all()
        x = rng.normal(size=row.size).astype(np.float32)
        assert abs(L.fused_dot(x, p, s, gb) - float(x @ d)) <= 1e-5
        assert L.snr_db(row, d) > 3.0
