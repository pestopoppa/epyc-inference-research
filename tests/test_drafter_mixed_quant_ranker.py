import itertools

import numpy as np

from scripts.benchmark.drafter_mixed_quant_ranker import composite, knapsack, manifest_line, metrics


def test_metrics_and_composite():
    a = np.array([1.0, -2.0, 3.0])
    assert np.allclose(metrics(a, a), 0, atol=1e-14)
    assert np.all(metrics(a, a + 0.2) >= 0)
    assert np.allclose(composite([[1, 0, 0], [0, 2, 4]]), [0.6, 0.4])


def test_knapsack_exact():
    costs, values, budget = [6, 5, 5], [10, 9, 9], 10
    chosen = knapsack(costs, values, budget)
    best = max(sum(values[i] for i in s) for n in range(4)
               for s in itertools.combinations(range(3), n) if sum(costs[i] for i in s) <= budget)
    assert sum(costs[i] for i in chosen) <= budget
    assert sum(values[i] for i in chosen) == best == 18


def test_manifest():
    assert manifest_line("blk.0.attn_q.weight", "Q8_0") == r"^blk\.0\.attn_q\.weight$=q8_0"
