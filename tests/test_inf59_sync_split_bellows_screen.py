"""Numerical, causal, codec and gate checks independent of 32K artifacts."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location('inf59', Path(__file__).parents[1] / 'scripts/benchmark/inf59_sync_split_bellows_screen.py')
screen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(screen)


def test_partial_rope_roundtrip_and_known_phase():
    rng = np.random.default_rng(59)
    x = rng.normal(size=(4, 17, 256)).astype(np.float32)
    pos = np.arange(32751, 32768)
    y = screen.rope(x, pos)
    np.testing.assert_array_equal(y[..., 64:], x[..., 64:])
    np.testing.assert_allclose(screen.rope(y, pos, True), x, atol=6e-7)
    basis = np.zeros((1, 1, 256), np.float32)
    basis[..., 0] = 1
    y = screen.rope(basis, [1])
    assert y[0, 0, 0] == pytest.approx(np.cos(1))
    assert y[0, 0, 32] == pytest.approx(np.sin(1))


def test_complex_band_regression_recovers_phase_and_real_dims():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(4, 500, 256)).astype(np.float32)
    a = np.ones((4, 256), np.complex64)*2
    a[:, :32] = 0.3+0.7j
    y = screen.band_apply(x, a, True)
    fit = screen.band_fit(x, y, True)
    np.testing.assert_allclose(screen.band_apply(x, fit, True), y, atol=1e-5)
    # Scalar complex per-band maps must commute with RoPE.
    np.testing.assert_allclose(screen.rope(y, np.arange(500)), screen.band_apply(screen.rope(x, np.arange(500)), a, True), atol=2e-6)


@pytest.mark.parametrize('split', [0, 1, 13, 27])
def test_exact_merge_extreme_logits_empty_and_masked(split):
    rng = np.random.default_rng(6)
    z = rng.normal(size=(5, 27))*1000
    z[0] = -np.inf
    v = rng.normal(size=(27, 8))
    dense = screen.softmax(z) @ v
    merged = screen.merge(screen.partial(z[:, :split], v[:split]), screen.partial(z[:, split:], v[split:]))
    np.testing.assert_allclose(merged, dense, atol=1e-12)
    assert np.all(merged[0] == 0)


def test_causality_and_gqa_output_geometry():
    q = np.ones((2, 4))
    k = np.ones((3, 4))
    v = np.array([[1.]*4, [2.]*4, [1e9]*4])
    o, z = screen.output(q, k, v, np.arange(3), np.array([0, 1]))
    np.testing.assert_allclose(o, [[1.]*4, [1.5]*4])
    assert np.isneginf(z[:, 2]).all()


def test_physical_packed_bytes_scales_and_zero_blocks():
    x = np.zeros((4, 11, 256), np.float32)
    packed = screen.pack4(x)
    assert sum(a.nbytes for a in packed) == 4*11*144
    np.testing.assert_array_equal(screen.unpack4(packed, x.shape), x)
    rng = np.random.default_rng(0)
    x = rng.normal(size=x.shape).astype(np.float32)
    reconstructed, size = screen.codec(x)
    assert size == 4*11*144
    assert np.linalg.norm(x-reconstructed)/np.linalg.norm(x) < .12


def test_all_arms_identical_physical_allocation():
    ledger = screen.accounting(32768)
    assert len({x['physical_bytes'] for x in ledger.values()}) == 1
    assert ledger['C3']['map_bytes'] > ledger['C2']['map_bytes'] > 0
    assert ledger['C3']['cells'] < ledger['C1']['cells']
    for row in ledger.values():
        assert row['physical_bytes'] == sum(row[k] for k in ('exact_bytes', 'map_bytes', 'packed_kv_bytes', 'metadata_bytes', 'padding_bytes'))


def test_photon_counts_partial_cells_and_c3_zero_up():
    rng = np.random.default_rng(0)
    k = rng.normal(size=(4, 600, 256)).astype(np.float32)
    v = k.copy()
    c0 = screen.photon(k, v, 7, 'C0')
    c1 = screen.photon(k, v, 7, 'C1')
    c3 = screen.photon(k, v, 7, 'C3')
    assert np.all(c0[3] == 0)
    assert np.exp(c1[3][64:-512]).sum() == pytest.approx(24)
    assert np.all(np.diff(c1[2]) > 0)
    for a, b in zip(c1, c3):
        np.testing.assert_array_equal(a, b)


def test_stop_rule_exact_boundary_both_holdouts():
    def rows(wins):
        return [dict(layer=layer_id, arms={'consensus': {'output_kl': .7 if i < wins else .7001}, **{c: {'output_kl': 1.} for c in ('C0', 'C1', 'C2', 'C3')}}) for i, layer_id in enumerate(screen.LAYERS) for _ in range(2)]
    assert screen.verdict(rows(11))['verdict'] == 'DROP'
    assert screen.verdict(rows(12))['verdict'] == 'GO'
    rr = rows(12)
    rr[0]['arms']['consensus']['output_kl'] = 1.
    assert screen.verdict(rr)['verdict'] == 'DROP'


def test_kl_definition_and_identity():
    ref = np.array([[0., 1., 2.]])
    assert screen.metrics(ref, ref)['output_kl'] == 0
    assert screen.metrics(ref, ref+10)['output_kl'] < 1e-14
    assert screen.metrics(ref, -ref)['output_kl'] > 0


def test_covariance_consensus_recovers_cross_layer_phase():
    rng = np.random.default_rng(59)
    x = rng.normal(size=(4, 200, 256)).astype(np.float32)
    arrays = []
    for phase in (1., 1j, -1., -1j):
        a = np.ones((4, 256), np.complex64)
        a[:, :32] = phase
        arrays.append(screen.band_apply(x, a, True))
    weights = screen.consensus_weights(arrays, True)
    latent = screen.encode(arrays, weights, True)
    for target in arrays:
        decode = screen.band_fit(latent, target, True)
        np.testing.assert_allclose(screen.band_apply(latent, decode, True), target, atol=6e-6)
    # Plain averaging loses the rotary signal for these phases.
    assert np.max(abs(np.mean(arrays, axis=0)[..., :64])) < 1e-6


def test_latency_units_dual_links_and_no_unmeasured_go():
    cfg = dict(layer_types=['full_attention']*10, num_key_value_heads=2, num_attention_heads=16)
    model = screen.latency_model(cfg)
    assert model['verdict'] == 'DROP'
    assert model['measured_token_slack_ms'] is None
    assert len(model['rows']) == 128
    r = model['rows'][0]
    assert r['key_scan_bytes'] == 16*4*(32768-64-512)*256*2
    assert r['kv_transfer_bytes'] == 16*4*512*256*4
    assert r['h2d_ms'] == pytest.approx(r['kv_transfer_bytes']/(2*28.9e6))
    assert r['launch_sync_ms'] == .64
    assert r['required_token_slack_ms'] == pytest.approx(sum(r[k] for k in ('search_lower_bound_ms', 'h2d_ms', 'd2h_ms', 'launch_sync_ms')))
