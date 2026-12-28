import importlib.util
import json
import os
from pathlib import Path

import pytest
import torch

os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "pxscreen", ROOT / "scripts/benchmark/pixrenderer_mi210_rocm62_screen.py")
px = importlib.util.module_from_spec(spec)
spec.loader.exec_module(px)

MANIFEST = Path("/mnt/raid0/llm/venvs/pixrenderer-rocm62/rocm62_dependency_manifest.json")


@pytest.mark.skipif(not MANIFEST.exists(), reason="manifest absent")
def test_manifest_schema_and_reconciliation():
    m = json.loads(MANIFEST.read_text())
    for k in ("host_rocm_version", "wheel_inventory", "installed", "ldd_libtorch_hip",
              "abi_note", "pixrenderer"):
        assert k in m
    inv = m["wheel_inventory"]
    assert "torch-2.5.1+rocm6.2" in inv["rocm6.2"]["cp312"]
    assert "torch-2.6.0+rocm6.2.4" in inv["rocm6.2.4"]["cp312"]
    assert m["host_rocm_version"].startswith("6.2.0")
    assert m["installed"]["torch"] == "2.6.0+rocm6.2.4"
    assert m["pixrenderer"]["commit"] == px.PIXRENDERER_COMMIT
    assert m["ldd_libtorch_hip"]["has_not_found"] is False


def test_torch_hip_abi_and_no_gpu():
    assert torch.version.hip
    assert not torch.cuda.is_available()


@pytest.mark.parametrize("name", list(px.PHASE_A_OPS))
def test_phase_a_op_cpu(name):
    out = px.PHASE_A_OPS[name]("cpu", torch.float32)
    assert out


def test_phase_a_specifics():
    assert px.op_sdpa("cpu", torch.float32)["finite"]
    c = px.op_conv("cpu", torch.float32)
    assert c["conv3d"][0] == 1 and c["finite"]
    assert px.op_grid_sample("cpu", torch.bfloat16)["identity_maxerr"] < 1e-4
    b = px.op_bf16_fp32("cpu", torch.float32)
    assert b["tf_weight"] == "torch.bfloat16" and b["readout_weight"] == "torch.float32"
    r = px.op_complex_rotary("cpu", torch.float32)
    assert r["table_dtype"] == "torch.complex128" and r["norm_preserved"]


def test_rotary_growth_crosses_doubling():
    out = px.op_rotary_growth("cpu", torch.float32)
    assert out["growths"] == [16, 32, 64]
    assert out["monotone"]


def test_run_phase_a_cpu_ok():
    assert px.run_phase_a("cpu")["ok"]


def test_phase_a_halts_on_first_failure(monkeypatch):
    def boom(d, t):
        raise NotImplementedError("op not implemented for HIP")
    monkeypatch.setitem(px.PHASE_A_OPS, "conv2d_conv3d", boom)
    r = px.run_phase_a("cpu")
    assert not r["ok"] and r["halted_on"] == "conv2d_conv3d"
    assert "grid_sample" not in r["ops"]


def test_stream_memory_shape_and_budget():
    assert px.stream_memory_shape() == [1, 24, (1 + 6 + 24) * 880, 128]
    assert px.stream_memory_shape(3, 4) == [1, 24, (1 + 6 + 14) * 880, 128]
    assert px.stream_memory_bytes(3, 4) < px.stream_memory_bytes(3, 9)
    assert px.stream_memory_bytes() / 2**30 < 64


def _clips(preserved=12, lat=(5.0, 2.5, 2.5), boundary=(1, 1)):
    return [{"split": "calib" if i < 6 else "held_out", "boundary_9": boundary[0],
             "boundary_12": boundary[1], "block_latency_s": list(lat),
             "preserved": i < 6 or (i - 6) < preserved, "peak_hbm_gb": 30.0}
            for i in range(18)]


def test_screen_pass():
    v = px.evaluate_screen(_clips(), 600)
    assert v["pass"] and v["preserved"] == 12 and v["worst_steady_block_s"] == 2.5


def test_preserve_gate_boundary():
    assert px.evaluate_screen(_clips(preserved=10), 1)["pass"]
    assert not px.evaluate_screen(_clips(preserved=9), 1)["pass"]


def test_latency_gate_excludes_cold_block():
    assert px.evaluate_screen(_clips(lat=(9.0, 3.0)), 1)["pass_latency"]
    assert not px.evaluate_screen(_clips(lat=(9.0, 3.1)), 1)["pass_latency"]


def test_boundary_count_gate():
    assert not px.evaluate_screen(_clips(boundary=(0, 1)), 1)["pass_boundary"]


def test_watchdog_budget_and_halts():
    assert not px.evaluate_screen(_clips(), px.GPU_BUDGET_S + 1)["pass"]
    assert not px.evaluate_screen(_clips(), 1, halted="oom")["pass"]
    assert px.classify_halt(NotImplementedError("x")) == "unsupported_op"
    assert px.classify_halt(RuntimeError("HIP out of memory")) == "oom"
    assert px.classify_halt(ValueError("z")) == "error"


def test_dry_run_receipt_no_gpu(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert px.main(["--dry-run", "--run-gpu-screen", "--device", "cuda", "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["gpu_executed"] is False and "phase_b" not in r
    assert r["protocol"]["budget_gpu_min"] == 30
    assert r["commit"] == px.PIXRENDERER_COMMIT


def test_cpu_only_never_runs_phase_b(tmp_path):
    out = tmp_path / "r.json"
    px.main(["--cpu-only", "--run-gpu-screen", "--out", str(out)])
    assert "phase_b" not in json.loads(out.read_text())
