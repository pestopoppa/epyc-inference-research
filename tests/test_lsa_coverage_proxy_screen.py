import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('screen', Path(__file__).parents[1] / 'scripts/analysis/lsa_coverage_proxy_screen.py')
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)


def test_coverage_exact_and_stable():
    x = np.array([[1000., 999., 998.], [-1000., -1001., -1002.]])
    c = screen.coverage(screen.lse(x[:, :2]), screen.lse(x))
    np.testing.assert_allclose(c, (1 + np.exp(-1)) / (1 + np.exp(-1) + np.exp(-2)))
    assert np.all((c > 0) & (c <= 1))
    with pytest.raises(ValueError):
        screen.coverage(2, 1)


def test_auroc_ties_and_direction():
    assert screen.auroc([0, 1, 0, 1], [0, 1, 1, 1]) == 0.75
    assert screen.auroc([1, 1], [0, 1]) is None


def test_flat_tail_false_accept_stress():
    # Scorer stays overconfident while unselected true-attention tail grows.
    proxy = np.array([0.99, 0.99, 0.99])
    errors = 1 - np.array([0.99, 0.8, 0.4])
    rates = [screen.metrics(proxy[:i], errors[:i], 0.1, (0.95,))['thresholds']['0.95']['bad_fraction_among_accepted'] for i in (1, 2, 3)]
    assert rates == [0, 0.5, 2 / 3]


def test_timing():
    result = screen.timing(n=128, heads=2, repeats=3)
    assert result['full_score_pass_median_ns'] > 0
    assert result['overhead_percent'] > 0


def test_missing_fails_closed(tmp_path):
    result = screen.inspect([tmp_path / 'absent'])
    assert result['verdict'] == 'BLOCKED_MISSING_HEAD_LOGITS'
    assert not result['compatible']
