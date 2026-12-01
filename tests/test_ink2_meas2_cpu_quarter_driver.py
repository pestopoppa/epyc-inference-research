import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark/ink2_meas2_cpu_quarter_driver.py"
spec = importlib.util.spec_from_file_location("ink2_meas2_cpu_quarter_driver", SCRIPT)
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


def test_audit_detects_files(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x/Inkling-2-Mini-AD-IQ4_XS.gguf").write_bytes(b"1234")
    a = mod.audit_disk(tmp_path)
    assert a["AD-IQ4_XS"]["present"] and not a["AD-IQ3_S"]["present"] and not a["IQ4_NL"]["present"]
    assert a["AD-IQ4_XS"]["bytes"] == 4
