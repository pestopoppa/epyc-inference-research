import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import ds41f_1214_gap_prep as m  # noqa: E402


def test_numa_parity():
    a, b = m.build_command("48T"), m.build_command("96T")
    assert "--interleave=2,3" in a and a[a.index("taskset") + 2] == "48-95"
    assert "--interleave=all" in b and b[b.index("taskset") + 2] == "0-95"
    assert a[a.index("-t") + 1] == a[a.index("-tb") + 1] == "48"
    assert b[b.index("-t") + 1] == b[b.index("-tb") + 1] == "96"
    for c in (a, b):
        assert "--cpunodebind" not in c
        assert c.index("numactl") < c.index("taskset")
        assert "8074" not in c and c[c.index("-ctk") + 1] == "q8_0"
    man = m.arm_manifest("96T")
    assert man["requires_region_lock"] and man["requires_preflight_membw_min_socket_gbs"] == 420.0
    with pytest.raises(ValueError):
        m.build_command("24T")


def _ok(v=60.0):
    return {k: v for k in m.DIMMS}


def test_thermal():
    s = _ok()
    s["C"] = 80.0
    assert m.evaluate_dimm_thermal_guard(s, "96T")["status"] == "ABORT_THERMAL_STOP"
    s["C"] = 79.9
    assert m.evaluate_dimm_thermal_guard(s, "96T")["ok"]
    assert m.evaluate_dimm_thermal_guard(None, "96T")["status"] == "BLOCKED_NO_DIMM_SENSORS"
    assert m.evaluate_dimm_thermal_guard({"A": 50}, "96T")["status"] == "BLOCKED_NO_DIMM_SENSORS"
    assert m.evaluate_dimm_thermal_guard(None, "96T", external_thermal_log=True)["ok"]
    assert m.evaluate_dimm_thermal_guard({"A": 85.0}, "96T")["status"] == "ABORT_THERMAL_STOP"


def test_dspark_guard():
    r = m.validate_dspark_drafter("1214", m.DSPARK_1017)
    assert not r["ok"] and "REJECT" in r["reason"]
    assert m.validate_dspark_drafter("1214", "/x/DeepSeek-V4.1-Flash-1214-DSpark.gguf")["ok"]
    assert not m.validate_dspark_drafter("1214", "/x/plain.gguf")["ok"]
    assert not m.validate_dspark_drafter("1214", "")["ok"]
    assert not m.historical_1017_context()["usable_as_1214_performance"]


def test_accounting():
    assert m.whole_run_wall_aggregate_tps(1024, 1024 / 26.14) == pytest.approx(26.14)
    assert m.steady_overlap_tps(843, 10) == pytest.approx(84.3)
    assert m.sum_slot_tps([3.25] * 16) == pytest.approx(52.0)
    assert m.detect_convention_gap(84.30, 26.14)["mismatch"]
    assert m.detect_rate_mismatch(854, 8, 123.1)["implied_per_user"] == 106.75
    assert m.detect_rate_mismatch(854, 8, 123.1)["mismatch"]
    assert not m.detect_rate_mismatch(854, 8, 106.75)["mismatch"]
    t = m.np_table()
    assert [r["np"] for r in t] == [1, 2, 4, 8, 16]
    assert all(r["total_c"] == r["np"] * 65536 and r["kv_k"] == "q8_0" for r in t)


def test_maxcrush():
    c = m.maxcrush_capacity()
    assert (c["backbone_gib"], c["w_43L_mtp_1m_mla_gib"], c["host_engram_ram_gib"]) == (91.47, 94.02, 24.32)
    assert c["exceeds_single_mi210_64gib"] is True
    assert c["dual_mi210_no_xgmi_pcie_accounting_required"] is True
    assert c["nominal_96gb_in_gib"] < 94.02


def test_exo_quarantine():
    cl = m.exo_claims()
    assert m.validate_exo_quarantine(cl)["ok"]
    cl[0]["claim_anchors"] = ["x"]
    assert not m.validate_exo_quarantine(cl)["ok"]
    with pytest.raises(PermissionError):
        m.promote_to_baseline(m.exo_claims()[0])


def test_cli(tmp_path):
    j, d = tmp_path / "a.json", tmp_path / "a.md"
    assert m.main(["--out-json", str(j), "--out-maxcrush-md", str(d)]) == 0
    p = json.loads(j.read_text())
    assert p["live_server_contacted"] is False and p["offline"]
    assert "94.02" in d.read_text() and "QUARANTINED_STAGE1_UNVERIFIED" in d.read_text()
