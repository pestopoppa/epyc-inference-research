import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import inf59_authority_tier_and_socket as m  # noqa: E402


@pytest.mark.parametrize("protected,demoted", [
    ([10], []), ([], [10]), ([-1], []), ([], [-3]), ([1, 1], []), ([], [2, 2]), ([4], [4]),
    (None, []), ([], None), ([1.0], []), ([True], []),
])
def test_bad_offsets_fail_closed(protected, demoted):
    with pytest.raises(m.AuthorityOffsetError):
        m.tier_keep_set(np.arange(10.0), 5, protected, demoted)


@pytest.mark.parametrize("spans", [None, [(0, 11)], [(-1, 2)], [(3, 3)], [(0, 4), (3, 6)], [(0, 2), (0, 2)], [(1,)]])
def test_bad_spans_fail_closed(spans):
    with pytest.raises(m.AuthorityOffsetError):
        m.spans_to_indices(spans, 10)


def test_budget_and_nan():
    with pytest.raises(m.InfeasibleBudgetError):
        m.tier_keep_set(np.zeros(8), 2, [0, 1, 2], [])
    with pytest.raises(m.InfeasibleBudgetError):
        m.tier_keep_set(np.zeros(8), 9, [], [])
    with pytest.raises(ValueError):
        m.tier_keep_set(np.array([0.0, np.nan]), 1, [], [])


def test_tier_order_and_position_sorted():
    s = np.array([9, 8, 7, 6, 5, 4, 3, 2.0])
    assert m.tier_keep_set(s, 4, [7, 5], [0]).tolist() == [1, 2, 5, 7]
    # demoted tokens only fill the budget once eligible tokens run out
    assert m.tier_keep_set(s, 3, [7], [0, 1, 2, 3, 4, 5]).tolist() == [0, 6, 7]
    assert m.tier_keep_set(np.zeros(6), 3, [], []).tolist() == [0, 1, 2]


def test_batched_mask_matches_scalar_rule():
    rng = np.random.default_rng(1)
    z = rng.integers(0, 4, (7, 40)).astype(np.float32)  # many ties
    p, d = [3, 30], list(range(10, 25))
    labels = m.authority_labels(40, p, d)
    for k in (2, 9, 26, 40):
        mask = m.tiered_keep_mask(z, k, labels)
        for row, scores in zip(mask, z):
            assert np.flatnonzero(row).tolist() == m.tier_keep_set(scores, k, p, d).tolist()


def test_pooling_splits_at_boundaries():
    labels = m.authority_labels(16, [3, 4, 5], [9, 10])
    cid = m.boundary_safe_chunks(labels, 8)
    m.assert_authority_pure(cid, labels)
    assert cid.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 4, 5, 5, 5, 5, 5]
    x = labels.astype(np.float32)[:, None]
    mean, size = m.pool_mean(x, cid, labels)
    assert set(mean[:, 0].tolist()) <= {0.0, 1.0, 2.0}  # nothing blended
    assert size.sum() == 16


def test_pooling_guard_refuses_mixed_pool():
    labels = m.authority_labels(8, [2], [])
    naive = np.arange(8) // 4
    with pytest.raises(m.AuthorityOffsetError):
        m.assert_authority_pure(naive, labels)
    with pytest.raises(m.AuthorityOffsetError):
        m.pool_mean(np.ones((8, 2), np.float32), naive, labels)


def test_span_edges_separate_equal_tier_origins():
    labels = m.authority_labels(8, range(8), [])
    assert m.boundary_safe_chunks(labels, 8, [3]).tolist() == [0, 0, 0, 1, 1, 1, 1, 1]


def _toy(T=512, d=32):
    rng = np.random.default_rng(2)
    return rng.standard_normal((T, d)).astype(np.float32), rng.standard_normal((T, d)).astype(np.float32)


def test_socket_matches_explicit_corner_softmax():
    K, V = _toy(64)
    sock = m.SocketIndex(K, V, planes=4, tables=3)
    q = _toy(5)[0]
    u = sock.projections(q)
    corners = np.array([[1 if r >> (3 - i) & 1 else -1 for i in range(4)] for r in range(16)])
    logit = u @ corners.T / 0.4
    prob = np.exp(logit) / np.exp(logit).sum(-1, keepdims=True)
    np.testing.assert_allclose(sock.bucket_probs(u, 0.4), prob, rtol=1e-5)
    bucket = (np.einsum("tpd,jd->jtp", sock.W, K) > 0) @ (1 << np.arange(4)[::-1])
    want = prob[:, np.arange(3), bucket].sum(-1) * np.linalg.norm(V, axis=1)
    np.testing.assert_allclose(sock.scores(q, 0.4), want, rtol=1e-5)


def test_socket_matched_budget_beats_random():
    K, _ = _toy()
    V = np.ones_like(K)  # equal value norms: selection is driven by key collisions only
    q = K[:8] * 3
    sock = m.SocketIndex(K, V, planes=6, tables=60)
    k = 64
    keep = m.tiered_keep_mask(sock.scores(q, 0.4), k, m.authority_labels(len(K), [], []))
    assert (keep.sum(1) == k).all()
    top = np.argsort(-(q @ K.T), axis=1)[:, :k]
    assert np.take_along_axis(keep, top, 1).mean() > 3 * k / len(K)
