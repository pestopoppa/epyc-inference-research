"""Statistical and CLI checks for the SPEC-PIT.1 gate."""
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts.benchmark import spec_pit_ks_gate as gate


def test_exact_distance_and_adjusted_probability():
    out = gate.ks_uniform([0.1, 0.2, 0.3, 0.4])
    assert out["ks_d"] == pytest.approx(0.6)
    lam = (2 + 0.12 + 0.11 / 2) * 0.6
    expected = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam)
                       for k in range(1, 101))
    assert out["ks_p"] == pytest.approx(expected, abs=1e-14)
    assert gate.kolmogorov_pvalue(0, 10) == 1


def test_uniform_shift_and_skew():
    uniform = (np.arange(8192) + 0.5) / 8192
    out = gate.ks_uniform(uniform)
    assert out["ks_d"] == pytest.approx(0.5 / 8192)
    assert out["ks_p"] > 0.99
    for biased in (0.25 + 0.75 * uniform, uniform**2):
        out = gate.ks_uniform(biased)
        assert out["ks_p"] <= 1e-5
        assert out["verdict"] == "FAIL"


def test_discrete_ties_randomized_pit():
    rng = np.random.default_rng(77)
    probs = np.array([0.05, 0.15, 0.3, 0.5])
    lower = np.r_[0, np.cumsum(probs)[:-1]]
    indices = rng.choice(4, size=8192, p=probs)
    rows = [{"sum_smaller_probs": lower[i], "pit_prob": probs[i]} for i in indices]
    assert gate.ks_uniform(gate.randomized_pit(rows, rng))["ks_p"] > 0.01


def test_biased_sampler():
    out = gate.dry_fixture()
    assert out["biased"]["ks_p"] <= 1e-5
    assert out["biased"]["verdict"] == "FAIL"
    assert out["unbiased"]["ks_p"] > 0.05


def test_two_sample_ties():
    assert gate.ks_two_sample([0, 0, 1], [0, 0, 1])["ks_d"] == 0
    out = gate.ks_two_sample(np.zeros(100), np.ones(100))
    assert out["ks_d"] == 1
    assert out["ks_p"] <= 1e-5


@pytest.mark.parametrize("values", [[], [float("nan")], [-0.1], [1.1]])
def test_invalid_uniform_samples(values):
    with pytest.raises(ValueError):
        gate.ks_uniform(values)


def test_missing_diagnostics():
    with pytest.raises(KeyError):
        gate.randomized_pit([{}], np.random.default_rng(1))


def test_dry_fixture_cli():
    script = Path(gate.__file__)
    process = subprocess.run(
        ["nice", "-n", "19", "taskset", "-c", "24-31", sys.executable,
         "-B", str(script), "--dry-fixture"],
        capture_output=True, text=True, check=True,
    )
    out = json.loads(process.stdout)
    assert out["mode"] == "dry-fixture"
    assert out["alpha"] == 1e-5
    assert out["verdict"] == "PASS"
    for name in ("unbiased", "biased"):
        assert set(out[name]) == {"n", "ks_d", "ks_p", "verdict"}
        assert out[name]["n"] == 128 * 64
        assert 0 <= out[name]["ks_d"] <= 1
        assert 0 <= out[name]["ks_p"] <= 1


def test_compare_captures(tmp_path):
    paths = [tmp_path / "plain.json", tmp_path / "spec.json"]
    for path, values in zip(paths, [[0.0] * 100, [1.0] * 100]):
        path.write_text(json.dumps({"results": [
            {"temperature": 1, "top_p": 0.95, "pit_values": values}]}))
    assert gate.compare(paths)["verdict"] == "FAIL"
