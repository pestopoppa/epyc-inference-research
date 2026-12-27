import json
import os
import random
import shutil
import tempfile

import pytest

import kv_hkv_stagger_layerwise_fadv as m

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture
def d():
    p = tempfile.mkdtemp(dir=HERE)
    yield p
    shutil.rmtree(p, ignore_errors=True)


def test_alignment_and_roundtrip(d):
    payload = os.urandom(3 * m.PAGE + 123)
    info = m.spill_session(os.path.join(d, "s.kv"), payload)
    assert m.PAGE == 4096 and info["aligned_len"] % m.PAGE == 0
    assert os.path.getsize(os.path.join(d, "s.kv")) == info["aligned_len"]
    assert m.restore_session(os.path.join(d, "s.kv")) == payload
    assert not [f for f in os.listdir(d) if f.startswith(".spill.")]


def test_syscalls_executed(d, monkeypatch):
    calls = []
    for n in ("fdatasync", "posix_fadvise"):
        orig = getattr(os, n)
        monkeypatch.setattr(os, n, lambda *a, _o=orig, _n=n: (calls.append((_n, a)), _o(*a))[1])
    info = m.spill_session(os.path.join(d, "s.kv"), b"x" * 10000)
    names = [c[0] for c in calls]
    assert names == ["fdatasync", "posix_fadvise"]
    a = calls[1][1]
    assert a[1] == 0 and a[2] == info["aligned_len"] and a[3] == os.POSIX_FADV_DONTNEED


def test_page_cache_evicted(d):
    path = os.path.join(d, "big.kv")
    m.spill_session(path, os.urandom(8 << 20))
    assert m.resident_fraction(path) < 0.10
    with open(path, "rb") as f:  # warm cache; helper must see residency
        f.read()
    assert m.resident_fraction(path) > 0.5
    m.restore_session(path)
    assert m.resident_fraction(path) < 0.10


def test_corruption_detected(d):
    p = os.path.join(d, "s.kv")
    m.spill_session(p, b"hello" * 100)
    with open(p, "r+b") as f:
        f.seek(m.HDR.size + 3)
        f.write(b"Z")
    with pytest.raises(ValueError):
        m.restore_session(p)


def test_stagger_le_1_layer_and_staleness():
    L = 12
    ix = m.StaggeredIndexer(L, stride=2, k=4, sink=2, recent=4)
    rng = random.Random(1)
    for t in range(5 * L):
        n = 64 + t
        sel = ix.decode_step([[rng.random() for _ in range(n)] for _ in range(L)], n)
        for s in sel:
            assert {0, 1} <= set(s) and set(range(n - 4, n)) <= set(s)
    assert ix.max_per_step == 1
    assert ix.max_staleness <= L


def test_no_sync_spike():
    st = m.simulate_stall(10, 200, staggered=True)
    sy = m.simulate_stall(10, 200, staggered=False)
    assert st["max_layers_per_step"] == 1 and sy["max_layers_per_step"] == 10
    assert st["max_stall_ms"] < sy["max_stall_ms"]


@pytest.mark.parametrize("cpus,thr", [({0, 1}, 48), (set(range(96)), 96), ({40, 50}, 48), (set(range(48, 96)), 96)])
def test_hard_refusal(cpus, thr):
    with pytest.raises(m.HardRefusal):
        m.paired_tail_harness(cpus, thr)


def test_cool48_staged_only():
    out = m.paired_tail_harness(set(range(48, 96)), 48, a_lat=[1] * 98 + [8, 8], b_lat=[1] * 98 + [2, 2])
    assert out["mode"] == "staged" and out["meets_30pct"]
    with pytest.raises(m.HardRefusal):
        m.paired_tail_harness(set(range(48, 96)), 48, live=True)


def test_needle_gate_deterministic():
    g1, g2 = m.needle_gate(), m.needle_gate()
    assert g1 == g2
    for r in g1["rows"]:
        assert r["layerwise"]["hits"] == 8
        assert r["regression"] == (r["streaming"]["hits"] < 8)
    assert g1["promotion_blocked"] == any(r["regression"] for r in g1["rows"])
    assert [r["n_tokens"] for r in g1["rows"]] == [131072, 262144]
    with pytest.raises(m.HardRefusal):
        m.live_needle_gate("http://x")


def test_non_goals():
    with pytest.raises(m.NonGoalRefusal):
        m.refuse_nvme_primary_l4("nvme_primary")
    with pytest.raises(m.NonGoalRefusal):
        m.refuse_qbox_pruning(128, True)
    m.refuse_qbox_pruning(64, True)


def test_float_rounding_and_pii():
    g = json.dumps(m.needle_gate()) + json.dumps(m.simulate_stall(8, 50))
    for x in __import__("re").findall(r"\d+\.\d+", g):
        assert len(x.split(".")[1]) <= 6
    assert m.pii_hits(g) == 0
    assert m.pii_hits("a" + "@" + "b.com") == 1
