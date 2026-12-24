"""Smoke-test both the documented CLI and the serial child module spelling."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("cwd_depth, module", [
    (2, "autokernel.loop.run"),
    (4, "scripts.kernel_rnd.autokernel.loop.run"),
])
def test_run_help_without_pythonpath(monkeypatch, cwd_depth, module):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    result = subprocess.run(
        [sys.executable, "-u", "-m", module, "--help"],
        cwd=Path(__file__).resolve().parents[cwd_depth],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--worktree" in result.stdout
    assert result.stderr == ""
