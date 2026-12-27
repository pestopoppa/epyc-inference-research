import json
import os
import subprocess
import sys

import numpy as np
import pytest

from pathlib import Path

_MOD_DIR = Path(__file__).resolve().parents[1] / 'scripts/benchmark/subcuber_gfx90a'
if str(_MOD_DIR) not in sys.path:
    sys.path.insert(0, str(_MOD_DIR))
import bench_v141_subcuber_gfx90a_fp16_prefill as bench  # noqa: E402
import subcuber_winograd_ref as ref  # noqa: E402


@pytest.mark.parametrize("m,n,k", [(128, 128, 128), (130, 70, 42), (256, 32, 128)])
def test_identity(m, n, k):
    assert ref.eligible(m, n, k)
    rng = np.random.default_rng(42)
    a, b = rng.standard_normal((m, k)), rng.standard_normal((k, n))
    assert np.max(np.abs(ref.low_fusion(a, b, "fp64") - a @ b)) <= 1e-11


def test_precision():
    data = ref.canary(8192)
    assert data["max_abs_err"] < data["naive_err"]
    assert data["max_abs_err"] <= 0.01
    # Cancellation in S2. Half rounding loses the unit before subtracting 2048.
    a = np.zeros((128, 2), dtype=np.float16)
    a[:, 0] = 2048
    a[64:, 1] = 1
    b = np.array([[0, 0], [0, 1]], dtype=np.float16)
    expected = ref.cubic(a, b)
    np.testing.assert_array_equal(ref.low_fusion(a, b), expected)
    assert np.max(np.abs(ref.low_fusion(a, b, "naive") - expected)) == 1


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 12, 16),
        (126, 12, 16),
        (127, 12, 16),
        (129, 12, 16),
        (128, 13, 16),
        (128, 12, 17),
    ],
)
def test_cubic_only(m, n, k, monkeypatch):
    assert not ref.eligible(m, n, k)
    monkeypatch.setattr(ref, "quadrants", lambda x: pytest.fail("unexpected split"))
    rng = np.random.default_rng(5)
    a, b = [rng.standard_normal(shape).astype(np.float16) for shape in ((m, k), (k, n))]
    np.testing.assert_array_equal(ref.low_fusion(a, b), a.astype("f") @ b.astype("f"))


def test_model():
    assert len(set(ref.SHAPES)) == 6
    for m, n, k in ref.SHAPES:
        row = ref.model(m, n, k)
        assert row["gemm_flops"] * 8 == 7 * row["cubic_flops"]
        assert row["fused_sum_bytes"] == 4 * (m * k + n * k) + 11 * m * n


@pytest.mark.parametrize(
    "pct,err,decision",
    [
        (1.999, 0, "STOP_SCREEN_CUTOFF"),
        (2, 0, "HOLD_FUTILITY"),
        (2.999, 0, "HOLD_FUTILITY"),
        (3, 0.01, "PROMOTE_V141"),
        (4, 0.011, "STOP_NUMERICAL"),
        (4, np.nan, "STOP_NUMERICAL"),
        (np.inf, 0, "STOP_SCREEN_CUTOFF"),
    ],
)
def test_gate(pct, err, decision):
    assert bench.evaluate_gate(pct, err) == decision


def test_static():
    report = bench.static_check()
    assert len(set(report["kernels"])) == 6
    assert report["vgpr_spills"] == report["hazard_violations"] == 0


def test_dry_run():
    stdout = subprocess.check_output(
        [sys.executable, bench.__file__, "--dry-run"],
        env=dict(os.environ, HIP_VISIBLE_DEVICES="-1"),
        text=True,
    )
    data = json.loads(stdout)
    assert data == json.loads((bench.ROOT / "dry_run_receipt.json").read_text())
    assert data["box_id"] == "V141-SUBCUBER-GFX90A-FP16-PREFILL-1"
    assert data["dry_run"] and "measurements" not in data
    assert all(
        c["max_abs_err"] <= 0.01 and c["fp64_identity"] <= 1e-11
        for c in data["canaries"]
    )


def test_live_mi210_receipt():
    receipt_path = (
        Path(__file__).resolve().parents[1]
        / "data/2026-12-27/v141_subcuber_gfx90a_fp16_prefill/V141-SUBCUBER-GFX90A-FP16-PREFILL-1-MI210.json"
    )
    doc = json.loads(receipt_path.read_text())
    assert doc["box_id"] == "V141-SUBCUBER-GFX90A-FP16-PREFILL-1"
    assert doc["dry_run"] is False
    assert doc["static"]["hazard_violations"] == 0
    assert doc["static"]["vgpr_spills"] == 0
    by_shape = {(r["M"], r["N"], r["K"]): r for r in doc["measurements"]}
    assert len(by_shape) == 6
    assert all(0 <= r["max_abs_err"] <= 0.01 for r in doc["measurements"])
    assert by_shape[(8192, 8192, 8192)]["gate"] == "PROMOTE_V141"
    assert by_shape[(8192, 8192, 8192)]["speedup_pct"] >= 3.0
    assert by_shape[(4096, 13824, 5120)]["gate"] == "STOP_SCREEN_CUTOFF"
