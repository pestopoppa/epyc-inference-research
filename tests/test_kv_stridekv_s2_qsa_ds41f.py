import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import kv_stridekv_ds41f_cpu as m  # noqa: E402


def test_schedule_periodicity():
    assert m.stride_schedule(6, 2) == [True, False, True, False, True, False]
    assert all(m.stride_schedule(5, 1))


def test_recent_window_preserved():
    n, recent = 1000, 32
    w = m.merge_window(np.array([1, 2, 3]), n, recent)
    assert set(range(n - recent, n)) <= set(w.tolist())
    r = m.run(2, 512, 16, 4, 16, 8, 2, 0, "stride")
    for step in r["wins"]:
        for idx, _ in step:
            assert set(range(504, 512)) <= set(idx.tolist())


@pytest.mark.parametrize("b", [1, 4, 8, 16])
def test_batch_sharing_and_reuse(b):
    r = m.run(b, 512, 16, 4, 16, 8, 2, 1, "stride")
    assert r["retrievals"] == 2  # t=0,2 only
    for t, step in enumerate(r["wins"]):
        assert all(np.array_equal(step[0][0], x[0]) for x in step)
        if t % 2 == 1:
            assert np.array_equal(step[0][0], r["wins"][t - 1][0][0])


@pytest.mark.parametrize("b", [1, 4, 8, 16])
def test_s1_md5_exact_b_any(b):
    # s=1, B=1 is exactly stock; B>1 shared window is expected to differ -> only B=1 asserts equality
    c = m.cell(b, 1024, 16, 4, 32, 8, 1, 3)
    assert c["md5_equal"] and c["md5_stock"] == c["md5_mod"]
    assert c["flops_mod"] <= c["flops_stock"]


def test_s2_halves_retrievals():
    c = m.cell(1, 1024, 16, 6, 32, 8, 2, 3)
    assert c["selection_ops_saved"] == 3
    assert abs(c["flop_saved_frac"] - 0.5) < 1e-9


def test_gate_logic():
    assert m.gate(0.05, 0.0)["pass"]
    assert not m.gate(0.049, 0.0)["pass"]
    assert not m.gate(0.5, 1e-6)["pass"]


def test_dry_run_cli():
    assert m.main(["--dry-run"]) == 0
