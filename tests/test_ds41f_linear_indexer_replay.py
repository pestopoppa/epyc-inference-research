import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import ds41f_linear_indexer_replay as m  # noqa: E402


def small():
    return m.synth(3000, 3, 8, 32, 0)


def test_fold_identity_without_relu():
    keys, q, w = small()
    full = np.stack([(keys @ q[t].T) @ w[t] for t in range(3)])
    assert np.allclose(full, m.linear_scores(keys, q, w), rtol=1e-3, atol=1e-2)


def test_refined_full_pool_is_exact():
    keys, q, w = small()
    ex = m.exact_scores(keys, q, w)
    lin = m.linear_scores(keys, q, w)
    sel = m.refined_topk(keys, q, w, lin, 3000, 256)
    assert m.recall(sel, m.topk_idx(ex, 256)) == 1.0


def test_refined_ge_direct_recall():
    keys, q, w = small()
    ex = m.exact_scores(keys, q, w)
    ref = m.topk_idx(ex, 256)
    lin = m.linear_scores(keys, q, w)
    assert m.recall(m.refined_topk(keys, q, w, lin, 1024, 256), ref) >= m.recall(m.topk_idx(lin, 256), ref)


def test_pivot_g1_refine_exact_and_misa_allheads():
    keys, q, w = small()
    ref = m.topk_idx(m.exact_scores(keys, q, w), 128)
    assert m.recall(m.pivot_select(keys, q, w, 128, g=1, c=3000), ref) == 1.0
    assert m.recall(m.misa_select(keys, q, w, 128, n_act=8, block=1024), ref) == 1.0


def test_metrics_and_flops():
    x = np.arange(10.0)
    assert abs(m.spearman(x, x) - 1.0) < 1e-9
    e, lin = m.flops(131072, 32, 128, 2048)
    assert e / lin > 1.0
    assert m.pii_ok("1.5 2026") and not m.pii_ok("1" * 13)


def test_geometry_has_keys():
    g = m.read_geometry("/nonexistent.gguf")
    assert g["n_head"] == 32 and g["head_dim"] == 128
