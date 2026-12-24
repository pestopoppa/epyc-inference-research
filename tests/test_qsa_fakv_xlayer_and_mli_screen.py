"""Deterministic CPU-only tests for the FAKV x-layer and QSA-MLI overlap offline screens."""
import importlib.util
import json
import math
import struct
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/analysis/qsa_fakv_xlayer_mli_screen.py'
SPEC = importlib.util.spec_from_file_location('qsa_fakv_mli', SCRIPT)
screen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(screen)
RECEIPT = Path(__file__).resolve().parents[1] / 'data/qsa-fakv-mli-screen-20261224/screen_receipt.json'


def _window(m, t, h, d, fn):
    return [[[[fn(li, ti, hi, di) for di in range(d)] for hi in range(h)] for ti in range(t)] for li in range(m)]


# ------------------------------------------------------------------------------- (a) FAKV
def test_gram_retention_known_spectra():
    assert screen.rank1_retention_from_gram([[4 + 0j, 0j], [0j, 1 + 0j]]) == pytest.approx(0.8)
    assert screen.rank1_retention_from_gram([[1 + 0j, 1j], [-1j, 1 + 0j]]) == pytest.approx(1.0)
    assert screen.rank1_retention_from_gram([[0j]]) == 0.0


def test_exact_shared_rank1_latent_retains_everything():
    # every (layer, head) column is a complex-gain multiple of one per-token latent -> retention 1
    def fn(li, ti, hi, di):
        p, imag = di % 2, di >= 2
        z = complex(math.cos(ti + p), math.sin(0.3 * ti - p)) * complex(1 + li, 0.5 * hi - p)
        return z.imag if imag else z.real
    win = _window(4, 12, 2, 4, fn)
    for hp in (False, True):
        assert all(r == pytest.approx(1.0, abs=1e-9) for r in screen.window_plane_retention_py(win, hp))


def test_orthogonal_columns_give_one_over_n_and_head_preserving_m1_is_trivial():
    # column c is active only on tokens with t % n == c -> orthogonal equal-energy columns
    n_l, n_h = 2, 2
    def fn(li, ti, hi, di):
        return 1.0 if ti % (n_l * n_h) == li * n_h + hi else 0.0
    win = _window(n_l, 8, n_h, 4, fn)
    assert all(r == pytest.approx(0.25) for r in screen.window_plane_retention_py(win, False))
    assert all(r == pytest.approx(0.5) for r in screen.window_plane_retention_py(win, True))
    assert all(r == pytest.approx(1.0) for r in screen.window_plane_retention_py(win[:1], True))


def test_synthetic_calibration_tracks_snr_theory_and_is_deterministic():
    rows = screen.run_fakv_synthetic(seed=0)
    assert rows == screen.run_fakv_synthetic(seed=0)
    for row in rows:
        assert abs(row['retention'] - row['expected_approx']) < 0.06, row
    by = {(r['snr'], r['M']): r['retention'] for r in rows}
    assert by[(9.0, 1)] > by[(1.0, 1)] > by[(0.25, 1)]
    assert by[(0.25, 1)] > by[(0.25, 4)]


def test_fakv_gate_logic():
    def real(ret, rec):
        return {'cases': {'p0': {'windows': {'2': {'head_preserving_mean_retention': ret}},
                                 'head_preserving_page_recall': {'2': {'worst_head_recall_at_128_pages': rec}}}}}
    assert screen.fakv_gate(real(0.85, 0.95))['verdict'] == 'GO'
    assert screen.fakv_gate(real(0.68, 0.95))['verdict'] == 'NO-GO'
    assert screen.fakv_gate(real(0.85, 0.47))['verdict'] == 'NO-GO'


def test_numpy_fast_path_matches_reference():
    np = pytest.importorskip('numpy')
    win = screen.synthetic_window(2, 40, 2, 6, 1.0, seed=3)
    for hp in (False, True):
        ref = screen.window_plane_retention_py(win, hp)
        fast = screen.window_plane_retention_np(np.asarray(win), hp)
        assert np.allclose(fast, ref, atol=1e-5)
    rec = screen.rank1_reconstruct_np(np.asarray(win[:1]), head_preserving=True)
    assert np.allclose(rec, np.asarray(win[:1]), atol=1e-4)   # M=1 head-preserving is lossless


# ------------------------------------------------------------------------------- (b) MLI
def _write_trace(path, rows):
    with open(path, 'wb') as f:
        for layer, idx in rows:
            f.write(struct.pack(f'<ii{len(idx)}i', layer, len(idx), *idx))


def test_parse_and_overlap_exact(tmp_path):
    # 2 steps x 3 layers, k=4; sink {0}, local tail ends at 100+step
    steps = [
        {3: [0, 10, 11, 100], 7: [0, 10, 12, 100], 11: [0, 20, 21, 100]},
        {3: [0, 10, 11, 101], 7: [0, 10, 11, 101], 11: [0, 10, 30, 101]},
    ]
    p = tmp_path / 't.bin'
    _write_trace(p, [(layer, s[layer]) for s in steps for layer in (3, 7, 11)])
    order, per_layer = screen.parse_topk_trace(p)
    assert order == [3, 7, 11] and all(len(v) == 2 for v in per_layer.values())
    ov = screen.mli_overlap(order, per_layer)
    # step0: J(3,7)=3/5, J(7,11)=2/6 ; step1: J=1, J(7,11)=3/5
    assert ov['raw']['mean_depth1_jaccard'] == pytest.approx(round((0.6 + 1 / 3 + 1 + 0.6) / 4, 4))
    assert ov['raw']['mean_depth1_recall'] == pytest.approx(round((0.75 + 0.5 + 1 + 0.75) / 4, 4))
    assert ov['raw']['mean_depth2_jaccard'] == pytest.approx(round((2 / 6 + 0.6) / 2, 4))
    # prev-step same layer: L3 3/5 ; L7 {0,10,12,100} vs {0,10,11,101}=2/6 ; L11 1/7
    assert ov['raw']['mean_prev_step_same_layer_jaccard'] == pytest.approx(round((0.6 + 1 / 3 + 1 / 7) / 3, 4))
    assert ov['k'] == 4 and ov['steps'] == 2


def test_forced_region_and_content_only():
    sets = [frozenset({0, 1, 50, 98, 99, 100}), frozenset({0, 1, 2, 60, 99, 100})]
    assert screen.forced_region(sets) == frozenset({0, 1, 99, 100})
    order, per_layer = [3, 7], {3: [sets[0]], 7: [sets[1]]}
    ov = screen.mli_overlap(order, per_layer)
    assert ov['content_only']['mean_depth1_jaccard'] == 0.0
    assert ov['raw']['mean_depth1_jaccard'] == pytest.approx(round(4 / 8, 4))


def test_corrupt_trace_rejected(tmp_path):
    p = tmp_path / 'bad.bin'
    p.write_bytes(struct.pack('<iii', 3, 5, 1))
    with pytest.raises(ValueError):
        screen.parse_topk_trace(p)


def test_mli_gate_threshold():
    def res(a, b):
        return {c: {'overlap': {'raw': {'mean_depth1_jaccard': v}, 'content_only': {'mean_depth1_jaccard': v}}}
                for c, v in (('32k', a), ('130k', b))}
    assert screen.mli_gate(res(0.40, 0.26))['verdict'] == 'GO'
    assert screen.mli_gate(res(0.40, 0.2599))['verdict'] == 'NO-GO'


def test_main_skip_real_writes_compact_receipt(tmp_path):
    rows = [(layer, [0, layer, 50 + s, 90 + s]) for s in range(3) for layer in (3, 7)]
    _write_trace(tmp_path / 'a.bin', rows)
    _write_trace(tmp_path / 'b.bin', rows)
    orig = dict(screen.TRACE_FILES)
    screen.TRACE_FILES.clear()
    screen.TRACE_FILES.update({'32k': 'a.bin', '130k': 'b.bin'})
    try:
        out = tmp_path / 'r.json'
        assert screen.main(['--out', str(out), '--trace-dir', str(tmp_path), '--skip-fakv-real']) == 0
    finally:
        screen.TRACE_FILES.clear()
        screen.TRACE_FILES.update(orig)
    r = json.loads(out.read_text())
    assert r['screen_a_fakv']['gate']['verdict'] == 'NO-GO' and r['gpu'] is False
    assert r['screen_b_mli']['gate']['verdict'] in ('GO', 'NO-GO')
    assert out.stat().st_size < 100_000


def test_committed_receipt_is_compact_and_consistent():
    if not RECEIPT.is_file():
        pytest.skip('receipt not generated')
    assert RECEIPT.stat().st_size < 100_000
    r = json.loads(RECEIPT.read_text())
    assert r['screen_b_mli']['gate']['verdict'] == 'GO'
    assert r['screen_a_fakv']['gate']['verdict'] == 'NO-GO'
    assert all(m['sha256sums_match'] is True for m in r['screen_a_fakv']['real']['manifest'])
