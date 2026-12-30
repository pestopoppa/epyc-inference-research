import json

import numpy as np

from scripts.benchmark import krn_les_ds41f_lookahead_prefill_split as study


def test_conditional_prediction_ignores_target():
    train = np.array([[[0], [2]], [[1], [3]], [[1], [3]]])
    test = np.array([[[0], [0]], [[1], [0]], [[2], [0]]])
    ranks = study.predict(train, test, 4)
    assert ranks[:, 0, 0].tolist() == [2, 3, 3]
    test[:, 1] = 3
    np.testing.assert_array_equal(study.predict(train, test, 4), ranks)


def test_cache_policies_and_atomic_probe():
    stream = [[0], [0], [1], [2], [0]]
    assert study.cache_hits(stream, 2) == (1, 0)
    assert study.cache_hits(stream, 2, "lfu") == (2, 0)
    assert study.cache_hits([[0, 1], [2, 0]], 2) == (1, 0)
    assert study.cache_hits([[0, 1], [2, 0]], 2, forecasts=np.array([[0], [2]])) == (2, 2)


def test_gate():
    assert study.gate(0.75, 200, True) == "PASS"
    assert study.gate(0.74999, 200, True) == "FAIL"
    assert study.gate(1, 199, True) == study.gate(1, 200, False) == "UNVERIFIED"


def test_split_service_and_reuse():
    hot = np.array([True, False, False])
    a, b, c = [
        study.split(np.array(counts), hot, n)
        for n, counts in [(1, [1, 1, 0]), (2, [2, 2, 0]), (3, [3, 2, 1])]
    ]
    assert a["unique"] == b["unique"] == 2 and c["unique"] == 3
    for key in ("gather", "join", "split", "pcie"):
        assert a[key] < b[key] < c[key]
    assert (
        a["legacy_layer_us"]
        == b["legacy_layer_us"]
        == study.base.layer_us(1, 1, 0, study.base.PRICING)
    )
    assert (
        c["split"]
        == c["gather"]
        + max(c["cpu"], c["launch"] + c["gpu"] + c["pcie"], c["shared_ddr"])
        + c["join"]
    )
    assert study.split(np.array([0, 2, 0]), hot, 2)["launch"] == 0


def test_half_step_detector_and_zero_block():
    x = np.zeros((1, 32), dtype=np.float32)
    np.testing.assert_array_equal(study.quant(x), x)
    x[0, :4] = [127, 0.49, -0.49, 2]
    y = x.copy()
    y[0, 1:4] = [0.51, -0.51, 3]
    assert study.boundary(x, y) == (2, 2, 3)


def test_sustained_crossing():
    assert study.crossover([3] * 4, [1, 3, 2, 1]) == 3
    assert study.crossover([1, 1], [0, 2]) is None
    assert study.crossover([2, 3], [1, 1]) == 1


def test_receipt_consistency():
    path = study.OUT / (study.TASK + ".json")
    assert path.stat().st_size < 500000
    r = json.loads(path.read_text())
    a = r["decode"]
    assert a["gate"] == "UNVERIFIED" and a["hidden_recall"] is None
    assert a["rates"]["hits_24"] == a["totals"]["hits_24"] / 30720
    recalls = [a["rates"][f"recall_{m}"] for m in study.WIDTHS]
    assert recalls == sorted(recalls)
    for cell in r["micro"]["cells"].values():
        rows = np.array(cell["ns"])
        assert rows.shape == (64, 6)
        assert study.crossover(rows[:, 1], rows[:, 4]) == cell["sustained_N"]
    q = r["tails"]
    assert np.isclose(np.percentile(q["rms_rel"], 99), q["p99"])
    assert max(q["max_abs_per_token"]) == q["max_abs"]
