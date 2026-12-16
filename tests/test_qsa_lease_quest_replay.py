import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/benchmark/qsa_lease_quest_replay.py'
spec = importlib.util.spec_from_file_location('replay', SCRIPT)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def test_lease_random_soundness_and_weight_drift():
    rng = np.random.default_rng(42)
    certified = 0
    for _ in range(500):
        keys = rng.normal(size=(30, 5))
        q0 = rng.normal(size=(3, 5))
        q1 = q0 + rng.normal(scale=0.005, size=q0.shape)
        w0 = rng.normal(size=3)
        w1 = w0 + rng.normal(scale=0.002, size=3)
        selected = np.argsort(r.scores(q0, keys, w0))[-5:]
        ok, envelope, threshold = r.lease_certificate(q0, q1, keys, w0, w1, selected)
        omitted = np.setdiff1d(np.arange(len(keys)), selected)
        assert np.max(r.scores(q1, keys, w1)[omitted]) <= envelope + 1e-12
        if ok:
            certified += 1
            assert np.max(r.scores(q1, keys, w1)[omitted]) < threshold
    assert certified > 0
    assert r.lease_fraction([True] * 2 + [False] * 8)['verdict'] == 'DROP'
    assert r.lease_fraction([True] * 3 + [False] * 7)['verdict'] == 'GO'
    assert r.lease_fraction([])['fraction'] is None


def test_page_bounds_mask_and_partial():
    rng = np.random.default_rng(1)
    keys = rng.normal(size=(13, 7))
    q = rng.normal(size=7)
    mask = np.array([True] * 10 + [False] * 3)
    bounds = r.page_bounds(q, keys, 4, mask)
    for i in np.flatnonzero(mask):
        assert bounds[i // 4] >= keys[i] @ q - 1e-12
    assert bounds[-1] == -np.inf


def test_screen_controls_and_budgets():
    rng = np.random.default_rng(9)
    keys = rng.normal(size=(15, 4))
    values = rng.normal(size=(15, 3))
    q = rng.normal(size=4)
    mask = np.arange(15) < 13
    table = r.screen(q, keys, values, rng.normal(size=15), rng.normal(size=15), 4, 9, mask, sink=1, window=2)
    for name in ('qsa', 'lsa', 'quest'):
        row = table[name]
        assert row['retrieved_tokens'] <= 9
        assert {0, 11, 12} <= set(row['selected_tokens'])
        assert all(i < 13 for i in row['selected_tokens'])
        assert 0 <= row['topk_recall'] <= 1
        assert 0 <= row['attention_mass_recall'] <= 1 + 1e-12
        assert row['output_l2_error'] >= 0
        assert row['kv_bytes'] == row['retrieved_tokens'] * 56
    assert table['dense']['output_l2_error'] == 0
    assert table['quest']['metadata_bytes'] == 4 * 2 * 4 * 4
    with pytest.raises(ValueError):
        r.screen(q, keys, values, np.zeros(15), np.zeros(15), 4, 2, mask, sink=1, window=2)


def test_cli_receipt(tmp_path):
    trace = tmp_path / 'traces'
    trace.mkdir()
    row = np.zeros(2053, dtype='<i4')
    row[:2] = [3, 2051]
    row.tofile(trace / 'sample.bin')
    output = tmp_path / 'receipt.json'
    subprocess.run([sys.executable, str(SCRIPT), '--traces', str(trace), '--output', str(output)], check=True)
    receipt = json.loads(output.read_text())
    assert receipt['schema'] == 'epyc.qsa_lease_quest_offline_screen.v1'
    assert receipt['verdict'] == 'PARTIAL_BLOCKED'
    assert receipt['DATA_COVERAGE']['files'][0]['records'] == 1
    assert receipt['DATA_COVERAGE']['lease']['32768']['certified_fraction'] is None
