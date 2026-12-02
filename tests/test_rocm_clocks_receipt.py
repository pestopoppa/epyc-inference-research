import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name, rel):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rc = _load("rocm_clocks_receipt", "scripts/utils/rocm_clocks_receipt.py")
pf = _load("preflight_canonical", "scripts/preflight_canonical.py")

SAMPLE = {
    "card0": {
        "Temperature (Sensor edge) (C)": "40.0",
        "Temperature (Sensor junction) (C)": "48.0",
        "Temperature (Sensor memory) (C)": "54.0",
        "Temperature (Sensor HBM 0) (C)": "50.0",
        "Temperature (Sensor HBM 1) (C)": "49.0",
        "Temperature (Sensor HBM 2) (C)": "49.0",
        "Temperature (Sensor HBM 3) (C)": "54.0",
        "fclk clock speed:": "(400Mhz)",
        "mclk clock speed:": "(1600Mhz)",
        "sclk clock speed:": "(1700Mhz)",
        "socclk clock speed:": "(1090Mhz)",
        "Max Graphics Package Power (W)": "300.0",
        "Average Graphics Package Power (W)": "176.0",
    }
}


def snap(**kw):
    d = copy.deepcopy(SAMPLE)
    base = rc.parse_rocm_smi_json(d)
    for k, v in kw.items():
        setattr(base, k, v)
    return base


def test_parse_real_sample():
    s = rc.parse_rocm_smi_json(json.dumps(SAMPLE))
    assert (s.mclk_mhz, s.sclk_mhz, s.power_cap_w) == (1600.0, 1700.0, 300.0)
    assert (s.temp_junction_c, s.temp_memory_c) == (48.0, 54.0)
    assert s.avg_power_w == 176.0 and s.temp_edge_c == 40.0


def test_parse_variants_and_hbm_fallback():
    d = copy.deepcopy(SAMPLE)
    d["card0"]["mclk clock speed:"] = "1600 MHz"
    d["card0"]["sclk clock speed:"] = "1700"
    del d["card0"]["Temperature (Sensor memory) (C)"]
    s = rc.parse_rocm_smi_json(d)
    assert s.mclk_mhz == 1600.0 and s.sclk_mhz == 1700.0 and s.temp_memory_c == 54.0


@pytest.mark.parametrize(
    "key,name",
    [
        ("mclk clock speed:", "mclk_mhz"),
        ("sclk clock speed:", "sclk_mhz"),
        ("Max Graphics Package Power (W)", "power_cap_w"),
        ("Temperature (Sensor junction) (C)", "temp_junction_c"),
    ],
)
def test_missing_field_fails_closed(key, name):
    d = copy.deepcopy(SAMPLE)
    del d["card0"][key]
    with pytest.raises(rc.RocmClocksError, match=name):
        rc.parse_rocm_smi_json(d)


def test_missing_memory_temp_and_nonfinite():
    d = copy.deepcopy(SAMPLE)
    for k in [k for k in d["card0"] if "memory" in k or "HBM" in k]:
        del d["card0"][k]
    with pytest.raises(rc.RocmClocksError, match="temp_memory_c"):
        rc.parse_rocm_smi_json(d)
    d = copy.deepcopy(SAMPLE)
    d["card0"]["sclk clock speed:"] = "N/A"
    with pytest.raises(rc.RocmClocksError, match="sclk_mhz"):
        rc.parse_rocm_smi_json(d)


def test_missing_card_and_malformed_json():
    with pytest.raises(rc.RocmClocksError):
        rc.parse_rocm_smi_json(SAMPLE, card="card9")
    with pytest.raises(rc.RocmClocksError):
        rc.parse_rocm_smi_json("{not json")


def test_evaluate_unthrottled():
    ev = rc.evaluate_bracketing_clocks(snap(), snap())
    assert ev["schema"] == "epyc.rocm_clocks_receipt.v1"
    assert ev["throttled"] is False and ev["throttle_reasons"] == []
    assert ev["deltas"]["mclk_mhz_delta"] == 0.0


@pytest.mark.parametrize(
    "pre_kw,post_kw,reason",
    [
        ({}, {"mclk_mhz": 1540.0}, "mclk_below_mi210_spec"),
        ({}, {"power_cap_w": 280.0}, "power_cap_below_mi210_spec"),
        ({}, {"temp_junction_c": 95.0}, "junction_temp_throttling"),
        ({}, {"temp_memory_c": 96.0}, "memory_temp_throttling"),
        ({}, {"mclk_mhz": 1500.0}, "mclk_dropped_during_run"),
        ({}, {"power_cap_w": 270.0}, "power_cap_dropped_during_run"),
    ],
)
def test_evaluate_flags(pre_kw, post_kw, reason):
    ev = rc.evaluate_bracketing_clocks(snap(**pre_kw), snap(**post_kw))
    assert ev["throttled"] is True
    assert reason in ev["throttle_reasons"]


def test_sclk_active_and_drop():
    ev = rc.evaluate_bracketing_clocks(snap(), snap(sclk_mhz=1400.0), active_check=True)
    assert "sclk_below_mi210_spec" in ev["throttle_reasons"]
    ev = rc.evaluate_bracketing_clocks(snap(sclk_mhz=300.0), snap(sclk_mhz=300.0))
    assert not ev["throttled"]


def test_attach():
    r = rc.attach_rocm_clocks_to_receipt({"a": 1}, snap(), snap())
    assert r["a"] == 1 and r["rocm_clocks"]["throttled"] is False


def _cp(rc_code, out="", err=""):
    return subprocess.CompletedProcess(rc.ROCM_SMI_CMD, rc_code, out, err)


def test_capture_runner():
    seen = {}

    def runner(cmd, **kw):
        seen["cmd"] = cmd
        return _cp(0, json.dumps(SAMPLE))

    s = rc.capture_rocm_clocks(runner=runner)
    assert s.mclk_mhz == 1600.0
    assert seen["cmd"] == rc.ROCM_SMI_CMD


def test_capture_fail_closed():
    with pytest.raises(rc.RocmClocksError):
        rc.capture_rocm_clocks(runner=lambda *a, **k: _cp(1, "", "boom"))
    with pytest.raises(rc.RocmClocksError):
        rc.capture_rocm_clocks(runner=lambda *a, **k: _cp(0, "garbage"))

    def to(*a, **k):
        raise subprocess.TimeoutExpired("rocm-smi", 5)

    with pytest.raises(rc.RocmClocksError):
        rc.capture_rocm_clocks(runner=to)


def test_gate_pass_and_fail():
    ok = pf.gate_rocm_clocks(capture=lambda card: snap())
    assert ok.name == "rocm_clocks" and ok.passed
    bad = pf.gate_rocm_clocks(capture=lambda card: snap(temp_junction_c=97.0))
    assert not bad.passed and "junction_temp_throttling" in bad.detail

    def boom(card):
        raise rc.RocmClocksError("nope")

    assert not pf.gate_rocm_clocks(capture=boom).passed


def test_cli_dry_run(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "capture_rocm_clocks", lambda card="card0": snap())
    out = tmp_path / "r.json"
    assert rc.main(["--dry-run-receipt", "--output", str(out)]) == 0
    assert json.loads(out.read_text())["throttled"] is False
