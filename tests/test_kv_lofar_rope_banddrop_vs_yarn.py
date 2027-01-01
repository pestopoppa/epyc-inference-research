import importlib.util
import json
import math
import os
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts/benchmark/kv_lofar_rope_banddrop_vs_yarn.py"
_s = importlib.util.spec_from_file_location("kv_lofar", _P)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)

GOOD = {
    "ggml/src/ggml-cuda/rope-lofar.h": "// GGML_HIP_ROPE_LOFAR default off\nint n_sink; int near_window;\n"
                                        "void far_field_band_drop();\n",
    "ggml/src/ggml-cuda/rope.cu": "if (getenv(\"GGML_HIP_ROPE_LOFAR\")) {}\n",
}


def mk(root, skip=None):
    for rel, txt in GOOD.items():
        if rel == skip:
            continue
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
    return root


def test_guards(tmp_path, monkeypatch):
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path("/mnt/raid0/llm/kernels/production")
    for p in (8070, 8083, 8198, 8102, 8099, 8000, 9000, 18400):
        with pytest.raises(m.SafetyError):
            m.assert_experimental_port(p)
    assert m.assert_experimental_port(18300) == 18300
    with pytest.raises(m.SafetyError):
        m.require_live_confirmation(False)
    prod = tmp_path / "production"
    (prod / "v").mkdir(parents=True)
    monkeypatch.setattr(m, "PRODUCTION_ROOT", str(prod))
    (tmp_path / "l").symlink_to(prod / "v")
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path(tmp_path / "l")


def test_audit(tmp_path):
    assert m.audit_lofar_tree(mk(tmp_path))["pass"]
    bad = tmp_path / "bad"
    mk(bad)
    (bad / "ggml/src/ggml-cuda/rope.cu").write_text("#define GGML_HIP_ROPE_LOFAR 1\n")
    r = m.audit_lofar_tree(bad)
    assert not r["pass"] and "default_off" in r["failed"]
    e = tmp_path / "e"
    mk(e, skip="ggml/src/ggml-cuda/rope.cu")
    assert "headers_present" in m.audit_lofar_tree(e)["failed"]


def test_band_drop_selection():
    f = m.rope_freqs(128, 10000.0)
    drop = m.dropped_bands(f, 4096.0)
    assert 0 < sum(drop) < 64
    assert drop == sorted(drop)  # low-frequency (long-wavelength) tail only
    assert not drop[0] and drop[-1]


def test_gain_identity_sink_near_far():
    drop = [False, True, True]
    assert m.band_gain(10**6, 0, drop, 4, 512) == [1.0] * 3  # sink
    assert m.band_gain(512, 100, drop, 4, 512) == [1.0] * 3  # near boundary
    assert m.band_gain(513, 100, drop, 4, 512) == [1.0, 0.0, 0.0]


def test_zero_drift_sink_near_exact_far():
    r = m.verify_lofar_math()
    assert r["sink_drift"] == 0.0 and r["near_drift"] == 0.0
    assert r["far_selective_exact"] and r["far_changed"] and r["ok"]


def test_yarn_perturbs_near_unlike_lofar():
    r = m.verify_lofar_math()
    assert r["yarn_near_drift"] > 0.0
    f = m.rope_freqs(128, 10000.0)
    y = m.yarn_freqs(128, 10000.0, 4096, 4.0)
    assert y[0] == f[0] and y[-1] == pytest.approx(f[-1] / 4.0)
    assert all(a <= b + 1e-18 for a, b in zip(y, f))


def test_sink_calibration():
    r = m.verify_sink_calibration()
    assert r["ok"] and abs(r["target_mass"] - r["calibrated_mass"]) < 1e-12
    assert m.sink_calibration_offset([1.0, 1.0], [1.0, 1.0], 2) == 0.0


def test_kld():
    p = {"a": math.log(0.7), "b": math.log(0.3)}
    assert m.kld_topk(p, p) == pytest.approx(0.0, abs=1e-12)
    assert m.kld_topk(p, {"a": math.log(0.5), "b": math.log(0.5)}) > 0


def test_evaluate():
    y = [{"retrieved": 1.0}]
    assert m.evaluate_lofar_vs_yarn(y, [{"retrieved": 1.0, "kld_vs_yarn": 0.01}])["verdict"] == "GO"
    assert m.evaluate_lofar_vs_yarn(y, [{"retrieved": 0.0}])["reason"] == "retrieval regression"
    assert m.evaluate_lofar_vs_yarn(y, [{"retrieved": 1.0, "kld_vs_yarn": 1.0}])["reason"] == "KLD above gate"
    assert m.evaluate_lofar_vs_yarn([], [])["verdict"] == "NO-GO"


def test_cli(tmp_path):
    out = tmp_path / "o.json"
    assert m.main(["--offline-preflight", "--llama-src", str(mk(tmp_path / "t")), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["gpu_used"] is False
    assert m.main(["--offline-preflight"]) == 0
    assert m.main(["--live", "--port", "18300"]) == 2
    assert m.main(["--live", "--confirm-mi210-unlocked", "--port", "8083"]) == 2
    assert m.main(["--live", "--confirm-mi210-unlocked", "--port", "18300"]) == 2  # no binary


@pytest.mark.skipif(not os.environ.get("LLAMA_LOFAR_GPU_SRC"), reason="LLAMA_LOFAR_GPU_SRC unset")
def test_live_tree_audit():
    r = m.audit_lofar_tree(os.environ["LLAMA_LOFAR_GPU_SRC"])
    assert r["pass"], r["failed"]
