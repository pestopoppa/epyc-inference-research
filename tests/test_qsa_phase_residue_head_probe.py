import importlib.util
import pathlib

import numpy as np

spec = importlib.util.spec_from_file_location(
    "probe", pathlib.Path(__file__).parent.parent / "scripts/analysis/qsa_phase_residue_head_probe.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_chi_square_uniform_and_biased():
    assert not m.chi_square_uniform(np.array([100, 100, 100, 100]))["reject_uniform"]
    assert m.chi_square_uniform(np.array([400, 0, 0, 0]))["reject_uniform"]


def test_block_constant():
    s = np.repeat(np.arange(8.0), 4)[None]
    assert m.block_constant_fraction(s) == 1.0
    s[0, 1] += 1
    assert m.block_constant_fraction(s) < 1.0


def test_head_mass_full_selection_is_one():
    rng = np.random.default_rng(0)
    q, k = rng.normal(size=(3, 2, 8)), rng.normal(size=(10, 8))
    pos = np.array([20, 30, 39])
    sel = [np.arange(p // 4 + 1) for p in pos]
    assert np.allclose(m.head_mass(q, k, sel, pos), 1.0)


def test_plan_and_compare():
    assert m.plan_probe("dsv41", 32768)["mod"] == 8
    assert len(m.plan_probe("qwen4", 32768)["cases"]) == 4
    out = m.compare_compact({"0": [1, 1], "1": [0, 0]}, {"0": [1, 1], "1": [1, 0]})
    assert out["delta_compact0"] == 1.0 and out["delta_compact1_minus_0"][1] == 0.5


def test_pii_and_recurrence():
    assert m.pii_clean("1234") and not m.pii_clean("1" * 14)
    sel = np.tile(np.arange(16), (20, 1))
    assert m.recurrence(sel, 4)["mean_jaccard"] == 1.0
