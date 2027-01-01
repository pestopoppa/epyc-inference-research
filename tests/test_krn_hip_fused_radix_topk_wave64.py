import importlib.util
import os
import random
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts/benchmark/krn_hip_fused_radix_topk_wave64.py"
_s = importlib.util.spec_from_file_location("krt", _P)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)


def mk(tmp_path, files):
    for rel, txt in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
    return tmp_path


def test_guards(tmp_path):
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path("/mnt/raid0/llm/kernels/production/x")
    link = tmp_path / "lnk"
    link.symlink_to("/mnt/raid0/llm/kernels/production")
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path(link / "y")
    assert m.assert_experimental_path(tmp_path)
    for p in (8070, 8083, 8198, 8102, 8099, 8000, 9000, 18299, 18400):
        with pytest.raises(m.SafetyError):
            m.assert_experimental_port(p)
    assert m.assert_experimental_port(18300) == 18300
    assert m.assert_experimental_port(18399) == 18399
    with pytest.raises(m.SafetyError):
        m.require_live_confirmation(False)


def test_live_needs_confirmation():
    assert m.main(["--live"]) == 2


GOOD = {
    "ggml/src/ggml-cuda/topk-radix-wave64.h":
        "// 8 KiB LDS: 2048 bins, 8192 bytes\n// passes 11 11 10\nfloat4 v;\n"
        "// wave64 suffix scan\n// exact-bin early exit\n// lowest column tie-break\n",
    "ggml/src/ggml-cuda/top-k.cu":
        'static bool fused = getenv("GGML_HIP_TOPK_RADIX_FUSED") != nullptr; // default off\n',
}


def test_audit(tmp_path):
    a = m.audit_radix_topk_tree(mk(tmp_path, GOOD))
    assert a["pass"], a["failed"]
    bad = dict(GOOD)
    bad["ggml/src/ggml-cuda/topk-radix-wave64.h"] = "float4 v;\n"
    assert not m.audit_radix_topk_tree(mk(tmp_path / "b", bad))["pass"]
    assert not m.audit_radix_topk_tree(tmp_path / "none")["pass"]


def test_ordered_u32_monotone():
    vals = [-1e30, -2.0, -1e-30, 0.0, 1e-30, 1.5, 3e30]
    keys = [m.float_to_ordered_u32(v) for v in vals]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert m.float_to_ordered_u32(-0.0) == m.float_to_ordered_u32(0.0)


def test_radix_topk_edge_cases():
    rows = [[-1.0, -0.0, 0.0, 2.5, 2.5, -3.0, 2.5, 7.0], [-5.0] * 6, [0.0, -0.0, 0.0, -0.0]]
    for k in (1, 2, 3, 4):
        assert m.verify_radix_topk(rows, k)["pass"]
    assert [c for c, _ in m.radix_topk([2.5, 2.5, 2.5, 1.0], 2)] == [0, 1]


def test_radix_topk_random():
    rng = random.Random(7)
    rows = [[rng.choice([-1.0, -0.0, 0.0, 2.5, rng.uniform(-9, 9)]) for _ in range(257)]
            for _ in range(40)]
    for k in (1, 7, 64, 257):
        assert m.verify_radix_topk(rows, k)["pass"]


def test_abba_evaluator():
    on = [{"latency_us": 50.0, "vram_mib": 100.0}] * 2
    off = [{"latency_us": 80.0, "vram_mib": 100.0}] * 2
    assert m.evaluate_abba(off, on)["verdict"] == "GO"
    assert m.evaluate_abba(on, off)["verdict"] == "NO-GO"
    big = [{"latency_us": 50.0, "vram_mib": 500.0}] * 2
    assert m.evaluate_abba(off, big)["verdict"] == "NO-GO"
    assert m.evaluate_abba([], on)["verdict"] == "NO-GO"
    assert m.parse_perf_us("1 x 12.5 us/run  3 x 9.0 us/run") == 9.0


def test_offline_preflight_cli(tmp_path):
    mk(tmp_path, GOOD)
    assert m.main(["--offline-preflight", "--llama-src", str(tmp_path)]) == 0


@pytest.mark.skipif(not os.environ.get("LLAMA_RADIX_TOPK_SRC"), reason="live tree not set")
def test_live_tree():
    assert m.audit_radix_topk_tree(os.environ["LLAMA_RADIX_TOPK_SRC"])["pass"]
