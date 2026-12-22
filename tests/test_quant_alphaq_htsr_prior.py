import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    'prior', Path(__file__).resolve().parents[1] / 'scripts/analysis/quant_alphaq_htsr_prior.py'
)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


def test_hill_pareto_accuracy():
    rng = np.random.default_rng(4)
    values = 1 + rng.pareto(2, 100000)
    fit = prior.hill_estimator(values)
    assert fit['alpha'] == pytest.approx(3, abs=0.08)
    assert fit['ks_distance'] < 0.03


def test_heavy_tail_vs_marchenko_pastur():
    rng = np.random.default_rng(12)
    heavy = np.diag(np.sqrt(1 + rng.pareto(1.2, 256)))
    random = rng.normal(size=(256, 256)) / 16
    h = prior.hill_estimator(np.linalg.svd(heavy, compute_uv=False) ** 2)
    mp = prior.hill_estimator(np.linalg.svd(random, compute_uv=False) ** 2)
    assert h['alpha'] < mp['alpha']
    assert h['alpha'] == pytest.approx(2.2, abs=0.5)


def test_farms_deterministic():
    matrix = np.arange(512 * 600).reshape(512, 600)
    sample = prior.farms(matrix, seed=42)
    assert sample.shape == (256, 256)
    np.testing.assert_array_equal(sample, prior.farms(matrix, seed=42))
    assert not np.array_equal(sample, prior.farms(matrix, seed=43))


def test_q8_dequantizer_parity():
    from gguf.quants import dequantize
    rng = np.random.default_rng(7)
    data = rng.integers(0, 256, size=(8, 34), dtype=np.uint8)
    data[:, :2] = np.full(8, 0.125, dtype='<f2').view(np.uint8).reshape(8, 2)
    expected = dequantize(data, prior.gguf.GGMLQuantizationType.Q8_0)
    np.testing.assert_array_equal(prior.dequantize_q8_0(data), expected.ravel())


def test_spearman():
    assert prior.correlation([1, 2, 3, 4], [8, 6, 4, 2])['rho'] == pytest.approx(-1)


def test_floor_diagnostic():
    fit = prior.hill_estimator(np.r_[0, np.arange(1, 20)])
    assert fit['floored_count'] == 1
    assert fit['eigenvalue_floor'] > 0


def test_imatrix_loader_and_spearman(tmp_path):
    path = tmp_path / 'imatrix.json'
    path.write_text(json.dumps({'format': 'imatrix_sumsq_v1', 'tensors': {
        'blk.0.ffn_down_exps.weight': {'n_expert': 4, 'ncols': 2,
                                      'ncall': [2, 4, 2, 0],
                                      'sum_sq': [[2, 2], [8, 8], [6, 6], [0, 0]]}}}))
    records = [{'tensor': 'blk.0.ffn_down_exps.weight', 'expert': i,
                'fit': {'alpha': a}} for i, a in enumerate([3, 2, 1, 4])]
    records.append({'tensor': 'missing', 'expert': 0, 'fit': {'alpha': 5}})
    status, result = prior.imatrix_correlation(records, path)
    assert status == 'MATCHED'
    assert result['rho'] == pytest.approx(-1)
    assert result['pvalue'] == pytest.approx(0)
    assert result['n_matched'] == 3


def test_imatrix_missing_fails_closed():
    assert prior.imatrix_correlation([]) == ('MISSING_MATCHING_IMATRIX', None)
