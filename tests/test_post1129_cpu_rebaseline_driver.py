import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark/post1129_cpu_rebaseline_driver.py"
spec = importlib.util.spec_from_file_location("post1129_cpu_rebaseline_driver", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_dry_run_exit0(tmp_path):
    out = tmp_path / "o.json"
    assert mod.main(["--dry-run", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["live_executed"] is False


def test_live_refused_without_window(monkeypatch):
    monkeypatch.delenv("WINDOW_CONFIRMED", raising=False)
    with pytest.raises(SystemExit) as e:
        mod.main([])
    assert "WINDOW_CONFIRMED" in str(e.value)


def test_cli_dry_run(tmp_path):
    r = subprocess.run([sys.executable, str(SCRIPT), "--dry-run", "--out", str(tmp_path / "x.json")])
    assert r.returncode == 0


def test_matrix_arms_and_models():
    m = mod.build_matrix()
    assert {r["arm"] for r in m} == {"96T-local", "96T-interleave", "48T-half", "24T-quarter"}
    assert len(m) == 3 * 4 * 2
    assert any("--interleave=all" in mod.command_for(r, "b", "p") for r in m)
