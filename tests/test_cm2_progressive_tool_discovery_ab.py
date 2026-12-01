import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark/cm2_progressive_tool_discovery_ab.py"
spec = importlib.util.spec_from_file_location("cm2_progressive_tool_discovery_ab", SCRIPT)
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


def test_savings_positive_and_recall():
    t = mod.synthetic_catalog(60)
    r = mod.benchmark(t, mod.default_queries(t))
    assert r["token_savings_pct"] > 50
    assert r["recall_at_k"] >= 0.8
