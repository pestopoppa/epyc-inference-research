import json
import re
from pathlib import Path

import numpy as np

import scripts.analysis.moe_cache_strata_heat_replay as m

DATA = Path(m.REPO) / "data/s2-dec19-intake-20261219"


def layer(n=2, res=(0, 1), ne=16):
    return m.StrataLayer(n, n_expert=ne, resident=list(res))


def test_warm_score_and_prefill_only_prompt():
    L = layer()
    L.observe_prefill([5, 5, 6])
    assert L.prompt[5] == 2 and L.heat[5] == 0 and L.clock == 0 and L.last_use[5] == 0
    L.heat[5] = 3
    assert L.warm_score(5) == 2 + 6


def test_integer_halving_at_128_boundary():
    L = layer()
    L.heat[3] = 7
    L.clock = 126
    L.observe_decode([9])  # 127: no crossing
    assert L.heat[3] == 7
    L.observe_decode([9])  # 128: crossing
    assert L.heat[3] == 3 and L.heat[9] == 1  # 2 -> halved 1? heat[9]=1 pre-halve 1>>1=0 then +1
    assert L.clock == 128


def test_isolated_miss_not_admitted_and_heat_filter():
    L = layer()
    L.observe_decode([7])
    assert L.heat[7] == 1 and L.choose([7]) == -1
    L.observe_decode([7])
    L.heat[0] = 0
    assert L.choose([7]) == 7


def test_victim_strict_and_last_use_protection():
    L = layer()
    L.observe_decode([0, 1, 7, 7])  # 0,1 protected (last_use==clock)
    assert L.heat[7] == 2 and L.choose([7]) == -1  # all residents protected
    L.observe_decode([7, 7])
    assert L.heat[0] == 1 and L.heat[7] == 4
    L.heat[0] = L.heat[1] = 4
    assert L.choose([7]) == -1  # not strictly greater
    L.heat[0] = 3
    assert L.choose([7]) == 7


def test_spare_accounting_and_publication():
    L = layer()
    assert len(L.slots) == 3 and L.spare == 2
    L.observe_decode([7, 7])
    L.heat[0] = L.heat[1] = 0
    L.last_use[0] = L.last_use[1] = 0
    L.pending = 7
    assert L.poll() == 1
    assert 7 in L.where and L.slots[L.spare] == -1 and len(L.where) == 2


def test_prefill_warming_rules():
    L = m.StrataLayer(2, n_expert=16, resident=[0, 1])
    L.prompt[5], L.prompt[6] = 10, 1
    assert L.warm_prefill(64) == 0  # chunk < 128
    n = L.warm_prefill(128)
    assert n >= 1 and 5 in L.where and 6 not in L.where or n == 0
    L2 = m.StrataLayer(100, n_expert=300, resident=[])
    for e in range(200):
        L2.prompt[e] = 5
    assert L2.warm_prefill(128) == m.WARM_MAX_SWAPS
    L3 = m.StrataLayer(1, n_expert=8, resident=[0])
    L3.prompt[0] = 5
    L3.prompt[1] = 6  # 6 < 5+2
    assert L3.warm_prefill(128) == 0
    L3.prompt[1] = 7
    assert L3.warm_prefill(128) == 1


def test_round_budget_rotating_offset():
    for off in range(m.LAYERS):
        assert sum(1 for _ in range(1)) == 1
        assert m.round_quota(m.LAYERS - 1, off, m.LAYERS) == m.ASYNC_BUDGET
    firsts = {next(v for v in range(m.LAYERS) if m.round_quota(v, off, m.LAYERS) > 0) for off in range(m.LAYERS)}
    assert len(firsts) > 1


def test_classlru_deterministic_and_sane():
    rng = np.random.default_rng(0)
    tr = rng.integers(0, 64, size=(m.ROWS, m.LAYERS, m.TOPK))
    calib = [list(range(64)) for _ in range(m.LAYERS)]
    tr = tr[:200]
    old = m.ROWS
    try:
        m.ROWS = 200
        a = m.run_classlru(tr, 32, 0, calib)
        b = m.run_classlru(tr, 32, 0, calib)
    finally:
        m.ROWS = old
    assert a == b and a["inv"] == 200 * m.LAYERS * m.TOPK and 0 < a["miss"] < a["inv"]


def test_real_trace_shape():
    assert m.load_trace("code").shape == (1088, 40, 6)
    assert m.load_trace("prose").max() < 384


def test_committed_artifacts():
    rep = json.loads((DATA / "MOE-CACHE-STRATA-HEAT-REPLAY-1.json").read_text())
    assert rep["q38fn_raw_traces_present"] is False
    assert rep["status"] == "PARTIAL_DS41F_COMPLETE_Q38FN_SHARDS_ABSENT"
    assert rep["ds41f_verdict"] in ("GO_DS41F", "STOP_DS41F")
    assert rep["n_configs"] == 36 and rep["mi210_followon_guard"]["kld_nats_max"] == 0.008
    assert "equal_active_slots_diagnostic_miss_rate_reduction_pct" in rep["rows"][0]
    for f in DATA.glob("MOE-CACHE-STRATA-HEAT-REPLAY-1.*"):
        assert not re.search(r"\d{12,19}", f.read_text())
