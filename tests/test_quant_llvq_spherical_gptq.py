import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
from quant_llvq_spherical_gptq import (
    BLOCK, codebook, experiment, hadamard, quantize, reset_shells,
)


def test_hadamard_orthogonality():
    h = hadamard(32)
    np.testing.assert_allclose(h.T @ h, np.eye(32), atol=1e-14)


def test_equal_bpw_accounting():
    result = experiment()
    assert (result["accounting"]["shape_index_bits"] + result["accounting"]["gain_bits"]) / BLOCK == 2
    assert result["accounting"]["effective_bpw"] == 2
    assert codebook().shape == (256, BLOCK)
    assert len(result["arms"]) == 4


def test_feedback_improves_over_rtn():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(32, 32)) * .2
    x = rng.normal(size=(32, 32)) @ rng.normal(size=(32, 256))
    rtn = quantize(w, x, feedback=False)
    gptq = quantize(w, x)
    assert np.linalg.norm((w - gptq) @ x) < np.linalg.norm((w - rtn) @ x)


def test_reset_shell_invariant():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(32, 7))
    radii = rng.uniform(.1, 3, size=(4, 7))
    reset = reset_shells(x, radii)
    np.testing.assert_allclose(np.linalg.norm(reset.reshape(-1, BLOCK, 7), axis=1), radii)


def test_ablation_deterministic():
    assert experiment() == experiment()
