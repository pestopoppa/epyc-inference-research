import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"))
import colab_common as cc  # noqa: E402
import colab_df2_block16_sweep as b16  # noqa: E402
import dfusion_slotmix_arm as arm  # noqa: E402


def test_identity_parity_exact_zero():
    rng = np.random.default_rng(0)
    assert arm.identity_parity_np(rng.standard_normal((16, 8)).astype("float32"),
                                  rng.standard_normal((8, 32)).astype("float32")) == 0.0


def test_gate_update_nonzero_grad():
    rng = np.random.default_rng(0)
    h, w = rng.standard_normal((16, 8)), rng.standard_normal((8, 32))
    p = arm.init_params_np(16)
    tgt = rng.standard_normal((16, 32))
    f = lambda g: float(((arm.slotmix_np(h, p["slotmix.mix"], g) @ w - tgt) ** 2).mean())  # noqa: E731
    grad = (f(1e-4) - f(-1e-4)) / 2e-4
    assert abs(grad) > 1e-6 and f(0.0) != f(-1e-3 * np.sign(grad))


def test_torch_slotmix_grad_if_available():
    torch = pytest.importorskip("torch")
    m = arm.make_slotmix_module(16)
    h = torch.randn(2, 16, 8)
    assert torch.equal(m(h), h)
    m(h).sum().backward()
    assert m.gate.grad is not None and float(m.gate.grad.abs()) > 0


def test_prechecks_json_and_gate(tmp_path):
    out = tmp_path / "checks.json"
    assert arm.main(["--dfusion-checks", str(out), "--workdir", str(tmp_path)]) == 0
    checks = json.loads(out.read_text())
    b16.dfusion_gate(checks)
    assert checks["identity_max_abs_diff"] == 0.0
    checks["load_ok"] = False
    with pytest.raises(cc.GateError):
        b16.dfusion_gate(checks)


def test_cap_enforced():
    assert arm.enforce_cap() == 1.0
    assert arm.enforce_cap(0.5) == 0.5
    with pytest.raises(cc.GateError):
        arm.enforce_cap(1.01)
    with pytest.raises(cc.GateError):
        arm.enforce_cap(0.0)


def test_block_size_consistency(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"block_size": 8, "dflash_config": {"block_size": 16}}))
    with pytest.raises(cc.GateError, match="top_level"):
        arm.check_hf_block_size_consistency(tmp_path, 16)
    (tmp_path / "config.json").write_text(json.dumps({"block_size": 16, "dflash_config": {"block_size": 16}}))
    assert arm.check_hf_block_size_consistency(tmp_path, 16)["consistent"]
