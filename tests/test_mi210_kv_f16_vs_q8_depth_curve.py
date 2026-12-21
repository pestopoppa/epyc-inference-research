import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/benchmark/mi210_kv_f16_vs_q8_depth_curve.py"
spec = importlib.util.spec_from_file_location("curve", PATH)
curve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(curve)


def records():
    return [{"depth": depth, "kv_type": kv, "status": "ok", "slots_completed": 4,
             "kv_cells_per_slot": depth, "vram_peak_mib": 64000,
             "decode_tps": 110 if kv == "f16" else 100}
            for depth in (65536, 131072) for kv in curve.TYPES]


def test_decision_threshold():
    assert curve.decision(records()) == "KEEP"
    rows = records()
    rows[0]["decode_tps"] = 109.9
    assert curve.decision(rows) == "NO_KEEP"


@pytest.mark.parametrize("field,value", [("status", "gpu_fault"), ("status", "oom"),
    ("slots_completed", 3), ("kv_cells_per_slot", 1), ("vram_peak_mib", 65537),
    ("decode_tps", float("nan"))])
def test_decision_fail_closed(field, value):
    rows = records()
    rows[-1][field] = value
    assert curve.decision(rows) == "NO_KEEP"


def test_missing_or_duplicate_pair():
    rows = records()
    assert curve.decision(rows[:-1]) == "NO_KEEP"
    assert curve.decision(rows + rows[:1]) == "NO_KEEP"


@pytest.mark.parametrize("k,v", [("q4_1", "q4_1"), ("q8_0", "q4_1"), ("f16", "q8_0")])
def test_reject_unsupported_kv(k, v):
    with pytest.raises(ValueError):
        curve.build_command("server", "model", k, v, 8192, 18070)


@pytest.mark.parametrize("message,timeout,expected", [("GPU memory fault", False, "gpu_fault"),
    ("out of memory", False, "oom"), ("", True, "timeout"), ("bad", False, "failure"),
    ("GPU fault out of memory", True, "gpu_fault")])
def test_classification(message, timeout, expected):
    assert curve.classify(message, timeout) == expected


def test_idle_gate_never_launches():
    args = SimpleNamespace(binary="server", model="model", port=18070, device=0)
    with patch.object(curve, "vram_mib", return_value=512), patch.object(curve.subprocess, "Popen") as popen:
        assert curve.run_cell(args, "f16", 8192)["status"] == "vram_busy"
        popen.assert_not_called()


def test_dry_run_no_gpu(capsys):
    with patch.object(curve, "vram_mib", side_effect=AssertionError), patch.object(curve.subprocess, "Popen", side_effect=AssertionError):
        assert curve.main(["--binary", "server", "--model", "model", "--dry-run"]) == 0
    assert capsys.readouterr().out.count('"-ngl"') == 8


def test_cli_rejects_mixed():
    with pytest.raises(SystemExit):
        curve.main(["--binary", "s", "--model", "m", "--kv-k", "q8_0", "--kv-v", "f16", "--dry-run"])
