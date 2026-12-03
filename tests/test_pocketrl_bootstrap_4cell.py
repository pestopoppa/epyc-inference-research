import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.benchmark.pocketrl_bootstrap_4cell import analyze, pass_at_k  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark/pocketrl_bootstrap_4cell.py"


def rows():
    return [{"id": str(i), "base_a": [0, 0], "base_b": [0, 1],
             "tuned_a": [0, 1], "tuned_b": [1, 1]} for i in range(3)]


def test_exactness_and_monotonicity():
    assert [pass_at_k([0, 0, 1, 1], k) for k in (1, 2, 3, 4)] == [0.5, 5 / 6, 1, 1]
    result = analyze(rows(), resamples=40)
    assert result["intervals"]["interaction"]["estimate"] == 0
    assert result["discordant_mass"]["checkpoint_a"] == {"gain": 0.5, "loss": 0, "net": 0.5}


def test_determinism_and_degenerate():
    for method in ("bca", "percentile"):
        a = analyze(rows(), resamples=40, method=method)
        assert a == analyze(rows(), resamples=40, method=method)
        assert a["intervals"]["tuned_b"]["low"] == a["intervals"]["tuned_b"]["high"] == 1
    with pytest.raises(ValueError):
        analyze(rows(), k=3)


def test_cli(tmp_path):
    path = tmp_path / "input.json"
    path.write_text(json.dumps({"rows": rows()}))
    result = subprocess.run([sys.executable, str(SCRIPT), str(path), "--resamples", "40"],
                            check=True, capture_output=True, text=True)
    assert json.loads(result.stdout) == analyze(rows(), resamples=40)
