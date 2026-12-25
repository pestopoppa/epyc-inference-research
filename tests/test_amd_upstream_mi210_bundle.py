"""Bundle checks for the AMD upstream MI210 campaign receipt (2026-12-25)."""
from __future__ import annotations

import json
import math
import re
import socket
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "data" / "2026-12-25" / "amd_upstream_mi210_campaign"
RECEIPT = ROOT / "AMD-UPSTREAM-MI210-CAMPAIGN-20261225.json"
GATE_C = 62.0
DEPTHS = ("32768", "65536", "131072")


@pytest.fixture(scope="module")
def rc() -> dict:
    return json.loads(RECEIPT.read_text())


def _ci_ok(s: dict) -> None:
    assert s["n"] >= 5
    assert len(s["ci95"]) == 2 and all(math.isfinite(x) for x in s["ci95"])
    assert s["ci95"][0] <= s["mean"] <= s["ci95"][1]
    assert math.isclose(s["ci95"][1] - s["mean"], s["ci95_half"], rel_tol=1e-9)


def test_receipt_schema(rc):
    for k in ("id", "date", "scope", "protocol", "inventory", "part1_R1", "part2_bundle", "part3_G1", "pins"):
        assert k in rc, k
    assert rc["id"] == "AMD-UPSTREAM-MI210-CAMPAIGN-20261225"
    assert rc["protocol"]["thermal_gate_hbm_max_c"] == GATE_C
    assert rc["protocol"]["gpu_cpu_affinity"] == "4-7"


def test_part1_n5_ci95_and_thermal(rc):
    s = rc["part1_R1"]["summary"]
    cells = [s["C2"][d] for d in DEPTHS] + [s["C6"]["131072"]]
    for c in cells:
        for arm in "AB":
            _ci_ok(c[arm]["tg32"])
            assert len(c[arm]["tg32_ts"]) >= 5
            assert max(c[arm]["pre_hbm_max_c"]) <= GATE_C
            # sustained-load clock/power recorded per rep (Sampler); MI210 is power-capped (~300 W) under
            # this load, so sclk sits below the 1700 MHz max and is reported, not gated
            assert all(0 < x <= 1700.0 for x in c[arm]["run_sclk_median_mhz"])
            assert all(0 < w <= 300.0 for w in c[arm]["run_power_peak_w"])
        assert len(c["welch_diff_ci95"]) == 2
    assert s["C6"]["131072"]["B"]["env_or_cfg"]["ctv"] == "q4_0"


def test_c4_n5_thermal(rc):
    c4 = rc["part1_R1"]["C4_fattn"]
    keys = [k for k in c4 if k.startswith("kv")]
    assert {f"kv{kv}_nq{nq}" for kv in (65536, 131072) for nq in (1, 4, 5)} <= set(keys)
    for k in keys:
        _ci_ok(c4[k]["us_per_run"])
        assert max(c4[k]["pre_hbm_max_c"]) <= GATE_C


def test_inventory_two_mi210(rc):
    inv = rc["inventory"]
    assert inv["rocminfo_gpu_agents"]["out"].strip() == "2"
    devs = [ln for ln in inv["hip_all_devmap"]["out"].splitlines() if "gfx90a" in ln]
    assert len(devs) == 2
    assert inv["hip_visible_1_devmap"]["out"].count("gfx90a") == 1
    assert "0000:23:00.0" in inv["hip_visible_1_devmap"]["out"]
    assert inv["rocm_version"]["out"].startswith("6.2")
    assert "perf_event_paranoid" in inv and "rocprofv3_counters" in inv


def test_h_pilot_bottom_up_arithmetic(rc):
    t = rc["part2_bundle"]["tcell"]
    walls = [c["wall_s"] for c in t["cells"]]
    assert len(walls) >= 5
    t_cell = sum(walls) / len(walls)
    assert math.isclose(t_cell, t["T_cell_mean_s"], rel_tol=1e-12)
    h_build = rc["part2_bundle"]["build"]["H_build_wall_s"] / 3600
    assert math.isclose(t["H_build_h"], h_build, rel_tol=1e-12)
    expect = (78 * 16 * t_cell) / 3600 + h_build
    assert math.isclose(t["H_pilot_h"], expect, rel_tol=1e-12)
    assert t["H_pilot_formula"] == "H_pilot = (78 * 16 * T_cell) / 3600 + H_build"
    assert all(c["pre_hbm_max_c"] <= GATE_C for c in t["cells"])


BAD = [r"/mnt/raid0", r"/home/", r"/root/", r"/Users/", r"ghp_[A-Za-z0-9]{8,}", r"hf_[A-Za-z0-9]{8,}",
       r"(?i)api[_-]?key\s*=", r"(?i)password\s*=", r"(?i)authorization:", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}"]


@pytest.mark.parametrize("name", ["run_abba.sh", "PINS.json"])
def test_hygiene(name):
    txt = (ROOT / name).read_text()
    for pat in BAD:
        assert not re.search(pat, txt), (name, pat)
    host = socket.gethostname()
    assert host and host not in txt


def test_run_abba_syntax():
    import subprocess
    assert subprocess.run(["bash", "-n", str(ROOT / "run_abba.sh")], check=False).returncode == 0


@pytest.mark.parametrize("diff", ["g1_set_rows_compat_dd099a6bf.diff", "g1_set_rows_upstream_head.diff"])
def test_g1_diff_touches_only_set_rows(diff):
    txt = (ROOT / diff).read_text()
    files = re.findall(r"^diff --git a/(\S+) b/(\S+)$", txt, re.MULTILINE)
    assert files == [("ggml/src/ggml-cuda/set-rows.cu", "ggml/src/ggml-cuda/set-rows.cu")]


def test_g1_test_backend_ops_pass(rc):
    g0 = rc["part3_G1"]["g0"]
    for arm in ("base", "g1"):
        assert g0[arm]["rc"] == 0
        assert g0[arm]["all_pass"] is True
        assert g0[arm]["passed"] == g0[arm]["total"] > 0
        assert g0[arm]["n_fail_lines"] == 0
        assert g0[arm]["pre_hbm_max_c"] <= GATE_C


def test_g1_abba_bit_exact(rc):
    ab = rc["part3_G1"]["abba"]
    assert ab["all_bit_exact"] is True
    gates = {s["gate_on"] for s in ab["shapes"]}
    assert gates == {True, False}  # both <= 6144 and > 6144 block regimes covered
    for s in ab["shapes"]:
        assert s["bit_exact"] and len(s["dst_sha256"]) == 1
        assert s["n_per_arm"] >= 8  # ABBA x4
        _ci_ok(s["W64_us"])
        _ci_ok(s["G1_us"])
        assert s["pre_hbm_max_c_max"] <= GATE_C
        assert all(math.isfinite(w) for w in s["pre_power_w_range"])


def test_pins(rc):
    pins = json.loads((ROOT / "PINS.json").read_text())
    assert pins == rc["pins"]
    assert pins["arch"] == "gfx90a" and pins["rocm"].startswith("6.2")
    assert re.fullmatch(r"[0-9a-f]{40}", pins["llama_cpp_head_at_campaign"])


@pytest.mark.parametrize("png", ["fig1_mi210_kv_head_major_v14_n5.png",
                                 "fig2_mi210_q8q8_vs_q8q4_and_bw_ceiling.png"])
def test_png_magic(png):
    data = (ROOT / png).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 10_000
