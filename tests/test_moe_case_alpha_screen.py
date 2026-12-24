import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import moe_case_alpha_screen as m  # noqa: E402


def _q8(vals, scale):
    q = np.array(vals, np.int8)
    return np.concatenate([np.array([scale], np.float16).view(np.uint8), q.view(np.uint8)])


def test_q8_norm_exact():
    e0 = _q8([1] * 32, 0.5)
    e1 = _q8([2] * 32, 1.0)
    got = m.q8_0_expert_sqnorm(np.concatenate([e0, e1]), 2)
    assert np.allclose(got, [32 * 0.25, 32 * 4.0])


def test_uniform_norms_no_flip():
    r = m.rank_flip(np.ones(64), 4, 1.5, 500, 0)
    assert r["set_flip_rate"] == 0.0
    assert m.dispersion(np.ones(8))["cv"] == 0.0


def test_dispersed_norms_flip():
    n = np.linspace(0.2, 3.0, 64)
    assert m.rank_flip(n, 4, 1.0, 500, 0)["set_flip_rate"] > 0.3
