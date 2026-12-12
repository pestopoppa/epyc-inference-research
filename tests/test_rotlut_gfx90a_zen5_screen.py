"""Deterministic tests for ROTLUT-GFX90A-ZEN5-MATH-SCREEN-1 (synthetic data; no model needed)."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("rls", REPO / "scripts/benchmark/rotlut_gfx90a_zen5_screen.py")
rls = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rls)


def test_hadamard_orthogonal_exact():
    h = rls.hadamard(256)
    assert np.array_equal(h @ h.T, 256 * np.eye(256, dtype=np.int64))


def test_fwht_matches_matrix_and_involution():
    x = np.random.default_rng(0).standard_normal((3, 256))
    y = rls.fwht(x)
    assert np.allclose(y, x @ rls.hadamard(256).T / 16.0, atol=1e-12)
    assert np.allclose(rls.fwht(y), x, atol=1e-12)
    xi = np.random.default_rng(1).integers(-1000, 1000, (2, 256))
    assert np.array_equal(rls.fwht(rls.fwht(xi, False), False), 256 * xi)
    assert np.isclose(np.linalg.norm(y), np.linalg.norm(x))


def _fmts(w):
    return [rls.quant_rotlut(w, 3), rls.quant_rotlut(w, 4), rls.quant_rotlut(w, 5), rls.quant_iq4xs(w),
            rls.quant_q4k(w)]


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ missing")
def test_k32_fold_exact_integer_parity(tmp_path):
    rng = np.random.default_rng(7)
    r, k, t = 64, 512, 3
    w = (rng.standard_normal((r, k)) * 0.02).astype(np.float32)
    x = rls.proxy_acts(k, t, 3)
    exe = rls.build_cpp(tmp_path / "mb")
    for fq in _fmts(w):
        xin = rls.rot_blocks(x).astype(np.float32) if fq["rotated"] else x
        xq, da, bs = rls.quant_act(xin)
        ii, im = rls.int_k32(fq, xq, bs)
        ynp = rls.fold_f32(fq, ii, im, da)
        rls.write_bin(tmp_path / "m.bin", fq, xq, da, bs, x)
        j, ys, yv = rls.run_cpp(exe, tmp_path / "m.bin", tmp_path / "y.bin", t, r, 2, 1)
        assert j["k32_int_max_abs"] == 0
        assert j["y_max_abs"] == 0.0
        assert np.array_equal(ys, ynp) and np.array_equal(yv, ynp)


def test_baseline_packing_matches_ggml_dequant():
    import sys

    sys.path.insert(0, rls.GGUF_PY)
    gguf = pytest.importorskip("gguf")
    w = (np.random.default_rng(5).standard_normal((8, 512)) * 0.03).astype(np.float32)
    for fq, tt in ((rls.quant_iq4xs(w), gguf.GGMLQuantizationType.IQ4_XS),
                   (rls.quant_q4k(w), gguf.GGMLQuantizationType.Q4_K)):
        g = gguf.quants.dequantize(fq["ggml_bytes"].reshape(8, -1), tt).astype(np.float64)
        assert np.abs(g - fq["deq_rot"]).max() == 0.0


def test_receipt_schema():
    p = rls.RECEIPT
    if not p.exists():
        pytest.skip("receipt not generated")
    r = json.loads(p.read_text())
    assert r["task"] == "ROTLUT-GFX90A-ZEN5-MATH-SCREEN-1"
    assert r["verdict"]["decision"] in ("KEEP", "DROP")
    assert r["verdict"]["llama_cpp_changes"] == 0
    assert {"gfx90a_wave64", "gfx1151_wave32"} <= set(r["gfx90a_budget"])
    for m in r["results"].values():
        assert set(m["formats"]) == {"rotlut3", "rotlut4", "rotlut5", "iq4xs", "q4k"}
        for f in m["formats"].values():
            assert f["k32_int_max_abs"] == 0 and f["cpp_vs_numpy_y_max_abs"] == 0.0
            for key in ("out_nmse", "kl_proxy", "bpw_stored"):
                assert isinstance(f[key], float)
            assert {"ns_per_row", "GBps", "GFLOPs"} <= set(f["zen5"])
