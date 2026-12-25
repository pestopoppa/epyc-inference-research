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


def test_mi210_indexer_and_kv_blocks():
    with np.load(Path(__file__).with_name("mi210_sample.npz")) as sample:
        np.testing.assert_allclose(
            r.scores(sample["q"], sample["pooled"], r.WEIGHTS),
            sample["live"],
            atol=1e-4,
        )
        for tag in ("K", "V"):
            buf = sample[tag.lower()]
            scale = float(buf[:2].view("<f2")[0])
            assert scale != 0
            x = r.dequant(buf, tag)[0]
            for i in range(32):
                if tag == "K":
                    value = int(buf[2 + i].view("i1"))
                else:
                    value = ((int(buf[2 + i % 16]) >> (4 * (i // 16))) & 15) - 8
                assert x[i] == scale * value


@pytest.mark.parametrize("size", [4096, 4129])
def test_vector_screen_matches_canonical(size):
    rng = np.random.default_rng(42)
    k, v = (rng.standard_normal((size, 256), dtype="f") for _ in range(2))
    q = rng.standard_normal(256, dtype="f") / 16
    index = rng.standard_normal((size + 3) // 4, dtype="f").repeat(4)[:size]
    for p, budget, table in r.live_screen(q, k, v, index, budgets=(1024, 2048)):
        ref = r.screen(
            q,
            k,
            v,
            index,
            k @ q,
            p,
            budget,
            np.ones(size, bool),
            sink=4,
            window=128,
            bytes_per_token=r.KV_BYTES,
        )
        r.compare_reference(table, ref)


def test_real_receipt():
    result = json.loads((Path(__file__).resolve().parents[1] / "data" / "2026-12-25" / r.RECEIPT).read_text())
    assert result["status"] == "COMPLETE"
    assert result["lease_verdict"] in ("GO", "DROP")
    assert result["quest_verdict"] in ("GO", "DROP")
    for depth in r.DEPTHS:
        d = result["depths"][str(depth)]
        assert d["preflight_hbm_c"] <= 62
        assert [x[1] for x in d["decode_step_past_token"]] == list(
            range(depth, depth + 16)
        )
        assert len(d["alignment"]) == 10
        assert d["minimum_match"] >= 0.99
        for layer in r.LAYERS:
            assert len(d["alignment"][str(layer)]) == 16
            data = d["layers"][str(layer)]
            assert len(data["pairs"]) == 41
            for lag in (1, 2, 4):
                pairs = [p for p in data["pairs"] if p["lag"] == lag]
                assert len(pairs) == 16 - lag
                assert all(x["certified"] == (x["margin"] < 0) for x in pairs)
                assert data["lease"][str(lag)]["fraction"] == np.mean(
                    [x["certified"] for x in pairs]
                )
            assert ("quest" in data) == (layer in r.ATTN)
        assert len(d["attention_samples"]) == 4 * 2 * 3 * 3 * 3
        assert r.quest_summary(d["attention_samples"]) == d["quest"]
        for row in d["attention_samples"]:
            for name, metrics in row["table"].items():
                assert metrics["kv_bytes"] == metrics["retrieved_tokens"] * 416
                assert metrics["metadata_bytes"] >= 0
                if name != "dense":
                    assert metrics["retrieved_tokens"] <= row["budget"]
        assert len(d["raw_files"]) >= 16 * (10 * 5 + 4 * 3)
        assert all(len(v["sha256"]) == 64 for v in d["raw_files"].values())
