import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import qsa_cpu_hist_litedsa_screen as m  # noqa: E402


def test_topk_set_size_and_ties():
    row = np.array([1, 5, 5, 5, 2], dtype=np.float32)
    assert list(m.topk_set(row, 2)) == [1, 2]


def test_union_identical_rows_dedups_fully():
    rows = [np.arange(100, dtype=np.float32)] * 16
    s = m.union_stats(rows, k=10)
    assert s["union_over_k_mean"] == 1.0 and s["dedup_factor_mean"] == 16.0
    assert s["dram_read_reduction_pct"] == 93.75


def test_union_disjoint_rows_no_dedup():
    rows = []
    for q in range(16):
        r = np.zeros(160, dtype=np.float32)
        r[q * 10:(q + 1) * 10] = 1
        rows.append(r)
    s = m.union_stats(rows, k=10)
    assert s["union_over_k_mean"] == 16.0 and s["dram_read_reduction_pct"] == 0.0
