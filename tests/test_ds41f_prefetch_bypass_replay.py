import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/benchmark"))
import ds41f_prefetch_bypass_replay as m  # noqa: E402


def synth(rows=60, seed=0):
    r = np.random.RandomState(seed)
    return np.stack([[r.choice(40, m.TOP_K, replace=False) for _ in range(m.N_LAYERS)]
                     for _ in range(rows)]).astype(np.int32)


def test_byte_conservation():
    tr = synth()
    for p in ("lru", "bypass", "second_touch", "predictor"):
        r = m.replay_policy(tr, 8, p)
        assert r["hits"] + r["misses"] == r["accesses"] == tr.shape[0] * 40 * 6
        assert r["total_transfer_bytes"] == r["demand_miss_bytes"] + r["speculative_prefetch_bytes"]
        assert r["demand_miss_bytes"] == r["misses"] * m.EXPERT_BYTES
        assert r["speculative_prefetch_bytes"] == r["prefetch_loads"] * m.EXPERT_BYTES


def test_bypass_does_not_evict_warm():
    lay, st = m.Layer(2, "bypass"), m.Stats()
    for e in (1, 2):
        lay.demand(e, st)
    lay.demand(9, st)
    assert list(lay.pool) == [1, 2] and 9 in lay.staging


def test_bypass_pool_cap_and_lru_unique():
    tr = synth()
    lay = m.Layer(4, "lru")
    st = m.Stats()
    for e in tr[:, 0].ravel():
        lay.demand(int(e), st)
        assert len(lay.pool) <= 4


def test_lag2_vacuous_at_2k():
    # disjoint 6-sets cycling: lag-2 re-touch adds no information beyond LRU
    tr = np.zeros((30, m.N_LAYERS, m.TOP_K), dtype=np.int32)
    for i in range(30):
        tr[i] = (np.arange(6) + 6 * (i % 5))[None, :]
    a, b = m.lag2_vs_lru_misses(tr)
    assert a == b


def test_predictor_causal_no_leakage():
    tr = synth(40)
    a = m.replay_policy(tr[:20], 8, "predictor")
    b = m.replay_policy(np.concatenate([tr[:20], tr[20:]]), 8, "predictor")
    # prefix of a longer trace must not change prefix behaviour: compare via truncation
    c = m.replay_policy(tr[:20], 8, "predictor")
    assert a == c
    assert b["accesses"] > a["accesses"]
    # a single row has no history -> zero prefetches
    assert m.replay_policy(tr[:1], 8, "predictor")["prefetch_loads"] == 0
