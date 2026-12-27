import os
import subprocess
import sys

import numpy as np
import pytest

from inf50_qknorm_batch_invariance import (
    COOL_CPUS,
    SERVER,
    SHAPES,
    GreedyFixture,
    activations,
    assert_batch_invariance,
    assert_bitwise,
    assert_greedy_parity,
    greedy_tokens,
    live_plan,
    reduction_canary,
    rms_norm,
    subprocess_norm,
)


@pytest.mark.parametrize("seed", [50, 2718], ids=["frozen", "held-out"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda shape: shape.family)
@pytest.mark.parametrize("kind", ["Q", "K"])
def test_activation_batches(seed, shape, kind):
    rows, weights = activations(shape, kind, seed)
    assert rows.shape == (16, shape.q_heads if kind == "Q" else shape.k_heads, shape.width)
    assert rows.dtype == np.float32
    assert_batch_invariance(rows, weights)


def test_reduction_order_canary():
    rows, weights = reduction_canary()
    assert_batch_invariance(rows, weights)
    with pytest.raises(AssertionError, match=r"B=2.*ULP=1, max_abs=[1-9]"):
        assert_batch_invariance(rows, weights, perturb_reduction_order=True)


def test_bitwise_check_distinguishes_signed_zeros():
    with pytest.raises(AssertionError, match=r"00000000/80000000.*ULP=1"):
        assert_bitwise(np.array([0], np.float32), np.array([-0.0], np.float32), "zeros")


def test_vector_tail():
    rows = np.random.default_rng(42).standard_normal((16, 2, 73), dtype=np.float32)
    weights = np.ones(73, dtype=np.float32)
    assert_batch_invariance(rows, weights)
    expected = rows / np.sqrt(np.mean(rows.astype(np.float64) ** 2, axis=-1, keepdims=True) + 1e-6)
    np.testing.assert_allclose(rms_norm(rows, weights), expected, atol=1e-7, rtol=2e-7)


@pytest.mark.parametrize("seed", [50, 2718], ids=["frozen", "held-out"])
def test_greedy_parity(seed):
    fixture = GreedyFixture.from_seed(seed)
    baseline = greedy_tokens(fixture, 1)
    assert len(baseline) == 128
    assert len(set(baseline)) > 1
    assert_greedy_parity(fixture)


def test_late_greedy_divergence():
    with pytest.raises(AssertionError, match=r"B=4, token=128:"):
        assert_greedy_parity(GreedyFixture.from_seed(50), diverge_at=127)


@pytest.mark.parametrize("spec_type", ["mtp", "dflash"])
def test_cool_live_dry_run(spec_type, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run attempted to start a subprocess")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    plan = live_plan(
        dry_run=True, threads=48, cpus=COOL_CPUS, model="target.gguf",
        spec_type=spec_type, draft_model="draft.gguf" if spec_type == "dflash" else None,
    )
    assert plan["request"] == {
        "n_predict": 128, "temperature": 0.0, "ignore_eos": True, "return_tokens": True,
    }
    assert [run["verification_rows"] for run in plan["runs"]] == [1, 4, 8, 16]
    for run in plan["runs"]:
        argv = run["argv"]
        assert argv[:8] == ["env", "HIP_VISIBLE_DEVICES=-1", "nice", "-n", "19",
                            "taskset", "-c", "48-95"]
        assert argv[8] == SERVER
        assert argv[argv.index("--spec-type") + 1] == (
            "none" if run["verification_rows"] == 1 else f"draft-{spec_type}"
        )
        if run["verification_rows"] > 1:
            assert int(argv[argv.index("--spec-draft-n-max") + 1]) + 1 == run["verification_rows"]


@pytest.mark.parametrize(("threads", "cpus", "dry_run"), [
    (96, range(96), True),
    (96, COOL_CPUS, True),
    (48, range(48), True),
    (48, {28, 29}, True),
    (48, range(48, 95), True),
    (48, COOL_CPUS, False),
])
def test_live_refusal(threads, cpus, dry_run):
    with pytest.raises(ValueError, match="REFUSED"):
        live_plan(dry_run=dry_run, threads=threads, cpus=cpus, model="model", spec_type="mtp")


def test_subprocess_protocol(monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "-1")
    if os.sched_getaffinity(0) != {28, 29}:
        pytest.skip("subprocess fixture requires prep CPU mask")
    rows = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
    weights = np.ones(3, dtype=np.float32)
    child = (
        "import sys; b,h,w=map(int, sys.argv[1:4]); "
        "assert sys.argv[4] == '0.000001'; "
        "data=sys.stdin.buffer.read(); assert len(data)==(1+b*h)*w*4; "
        "sys.stdout.buffer.write(data[w*4:])"
    )
    actual = subprocess_norm([sys.executable, "-c", child], rows, weights)
    assert_bitwise(rows, actual, "driver round trip")
