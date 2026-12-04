import importlib.util
import json
import math
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "ds41_verify_p6_mi210_hybrid.py"
_spec = importlib.util.spec_from_file_location("ds41_p6_mi210", _P)
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def test_cli_defaults_and_overrides():
    a = m.parse_args([])
    assert a.port == 18360 and a.binary == m.BINARY and not a.dry_run and a.date == "2026-12-04"
    a = m.parse_args(["--dry-run", "--port", "18365", "--binary", "/tmp/x/llama-server", "--reps", "3"])
    assert a.dry_run and a.port == 18365 and a.reps == 3 and str(a.binary) == "/tmp/x/llama-server"
    assert "s1-postv11-gpu-20261203/build-hip" in str(m.BINARY)


def test_production_binary_refused():
    with pytest.raises(ValueError, match="production"):
        m.check_binary(Path("/mnt/raid0/llm/kernels/production/gpu/llama-server"))
    with pytest.raises(ValueError):
        m.main(["--dry-run", "--binary", "/mnt/raid0/llm/kernels/production/cpu/bin/llama-server"])


@pytest.mark.parametrize("port", [18359, 18370, 18412])
def test_port_band(port):
    with pytest.raises(ValueError):
        m.check_port(port)


def test_partition_flags():
    c = m.build_server_cmd(depth=4, ctx_tokens=1024)
    assert c[:8] == ["region-lock", "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive", "--"]
    assert "HIP_VISIBLE_DEVICES=0" in c and ["taskset", "-c", "0-15"] == c[c.index("taskset"):c.index("taskset") + 3]
    assert c[c.index("-t") + 1] == "16" and c[c.index("-ncmoe") + 1] == "37"
    assert c[c.index("--spec-draft-n-max") + 1] == "4"
    assert any(x.startswith("LLAMA_DSPARK_SPECFIT_COSTS=0:") for x in c)
    kw = json.loads(c[c.index("--chat-template-kwargs") + 1])
    assert kw == {"date_string": "04 Dec 2026", "datetime": "Dec 04 2026"}
    ns = m.build_server_cmd(depth=None, ctx_tokens=32768)
    assert "-md" not in ns and not any("SPECFIT" in x for x in ns)
    m.validate_cmd(ns, m.DEFAULT_PORT)


def _arm(mean, cv_ok=True):
    return {"mean": mean, "cv_ok": cv_ok}


def _sweep(spec_mean, cv_ok=True):
    return {ctx: {"nospec": _arm(10.0), **{f"d{d}": _arm(spec_mean, cv_ok) for d in m.DEPTHS}} for ctx in m.CONTEXTS}


def test_stop_on_futility():
    assert m.futility_verdict(_sweep(9.0))["verdict"] == "STOP_ON_FUTILITY"
    s = _sweep(9.0)
    s["d32k"]["d2"] = _arm(11.0)
    v = m.futility_verdict(s)
    assert v["verdict"] == "CONTINUE" and v["best"] == {"ctx": "d32k", "arm": "d2", "speedup": pytest.approx(1.1)}
    assert m.futility_verdict(_sweep(9.0, cv_ok=False))["verdict"] == "INCONCLUSIVE_CV_GATE"
    assert m.summarize([10, 10, 10])["cv_ok"] and not m.summarize([5, 10, 15])["cv_ok"]


def test_conf1_math():
    p, y = [0.9, 0.1, 0.8, 0.3], [1, 0, 0, 1]
    assert m.brier(p, y) == pytest.approx((0.01 + 0.01 + 0.64 + 0.49) / 4)
    assert m.log_loss([0.5] * 4, y) == pytest.approx(math.log(2))
    assert m.mean_entropy([0.5]) == pytest.approx(math.log(2))
    assert m.regret([0.9, 0.1], [0, 1], 0.5) == pytest.approx(0.5)
    rounds = m.synthetic_rounds(600)
    s = m.conf1_summary(rounds)
    assert s["status"] == "OK" and 0.5 < s["temperature"] < 2.0 and s["log_loss_scaled"] <= s["log_loss"] + 1e-9
    assert m.conf1_summary(rounds[:499])["status"] == "INSUFFICIENT_ROUNDS"
    rounds[0]["censored"] = True
    assert m.conf1_summary(rounds)["status"] == "REJECTED_CENSORED_ROUNDS"


def test_dry_run(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert m.main(["--dry-run", "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    m.validate_receipt(doc)
    assert doc["status"] == "DRY_RUN_OK" and doc["conf1"]["status"] == "OK"
    assert sum(len(v) for v in doc["commands"].values()) == 12
    assert json.loads(capsys.readouterr().out)["content_sha256"] == doc["content_sha256"]
    doc["port"] = 18361
    with pytest.raises(ValueError, match="sha256"):
        m.validate_receipt(doc)
    assert m.RECEIPT.name == "DS41-VERIFY-0-LIVE-COST-CALIB-1-MI210-HYBRID.json"
