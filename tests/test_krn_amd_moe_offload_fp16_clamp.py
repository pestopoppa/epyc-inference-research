import itertools
import json
import math
import shutil
import struct
from types import SimpleNamespace

import pytest

from scripts.benchmark import krn_amd_moe_offload_fp16_clamp as harness


@pytest.mark.parametrize("x", [-1e6, -70000, -65504, -1.25, -0.0, 0.0, 2, 65504, 70000, 1e6])
def test_half(x):
    y = harness.clamp_fp16(x)
    half = struct.unpack("e", struct.pack("e", y))[0]
    assert math.isfinite(half)
    assert half == math.copysign(min(abs(x), 65504), x)
    assert math.copysign(1, y) == math.copysign(1, x)
    assert math.isnan(harness.clamp_fp16(math.nan))


def test_split_and_route():
    for order in itertools.permutations(enumerate([2**25, -(2**25), 3])):
        assert harness.split_k(order) == 3
    with pytest.raises(ValueError):
        harness.split_k([(0, 1), (0, 2)])
    assert harness.route([0, 1, 3, 4, 16]) == ["cpu"] * 3 + ["gpu"] * 2
    assert harness.route([4, 5], 5) == ["cpu", "gpu"]


def test_ports():
    for port in harness.LIVE_PORTS | {18299, 18400, 0, 18300.1}:
        with pytest.raises(ValueError):
            harness.assert_experimental_port(port)
    for port in range(18300, 18400):
        assert harness.assert_experimental_port(port) == port


def test_paths(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        harness.assert_experimental_path("/mnt/raid0/llm/kernels/production/bin")
    prod = tmp_path / "production"
    prod.mkdir()
    monkeypatch.setattr(harness, "PRODUCTION", prod)
    outside = tmp_path / "safe"
    outside.mkdir()
    (prod / "escape").symlink_to(outside)
    (outside / "nested").symlink_to(prod)
    (outside / "llama-bench").symlink_to(prod / "bench")
    for path in (
        prod / "escape",
        outside / "nested/report",
        outside / "nested/escape/file",
        outside / "llama-bench",
    ):
        with pytest.raises(ValueError, match="production"):
            harness.assert_experimental_path(path)
    with pytest.raises(ValueError, match="production"):
        harness.run_live(outside, tmp_path, 18300, True)


def test_audit(tmp_path):
    rel = "ggml/src/ggml-cuda"
    folder = tmp_path / rel
    folder.mkdir(parents=True)
    for name in harness.HEADERS:
        shutil.copyfile(harness.SOURCE / rel / name, folder / name)
    assert harness.audit_headers(tmp_path) == harness.HEADERS
    for name in harness.HEADERS:
        path = folder / name
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="unreviewed"):
            harness.audit_headers(tmp_path)
        path.write_bytes(original)


def test_stages(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        assert kwargs["check"] and cmd[0] == str(tmp_path / "llama-bench")
        arm = kwargs["env"]["GGML_HIP_FP16_CLAMP"]
        calls.append(arm)
        return SimpleNamespace(
            stdout=json.dumps([{"avg_ts": 10 + int(arm), "gpu_info": "MI210", "n_gpu_layers": 99}])
        )

    monkeypatch.setattr(harness.subprocess, "run", fake_run)
    model = tmp_path / "model.gguf"
    model.touch()
    (tmp_path / "llama-bench").touch()
    offline = tmp_path / "offline.json"
    assert harness.main(["--offline-preflight", "--out", str(offline)]) == 0
    assert json.loads(offline.read_text())["offline_preflight"] == "passed"
    out = tmp_path / "live.json"
    args = ["--live", "--bin-dir", str(tmp_path), "--model", str(model), "--out", str(out)]
    with pytest.raises(SystemExit):
        harness.main(args)
    assert not calls and not out.exists()
    assert harness.main(args + ["--confirm-mi210-unlocked"]) == 0
    assert calls == list("0110")
    result = json.loads(out.read_text())
    assert result["clamp_speed_ratio"] == 1.1
    assert [r["arm"] for r in result["runs"]] == list("ABBA")


def test_reject_cpu_result(tmp_path, monkeypatch):
    (tmp_path / "llama-bench").touch()
    model = tmp_path / "model.gguf"
    model.touch()
    monkeypatch.setattr(
        harness.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout='[{"avg_ts": 1}]')
    )
    with pytest.raises(ValueError, match="MI210"):
        harness.run_live(tmp_path, model, 18300, True)
