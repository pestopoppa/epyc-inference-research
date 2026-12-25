"""Pytest: Z1/Z2 MXFP4 Zen 5 candidates are 0-ULP vs v14@3be46ad2a and pass objdump register audits."""

from __future__ import annotations

import numpy as np
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "astra_z1z2_mxfp4"))
import verify_z1z2 as v


@pytest.fixture(scope="module")
def lib():
    return v.load_lib()


@pytest.fixture(scope="module")
def report():
    v.build()
    return v.audit()


def test_e8m0_all_codes_covered():
    assert v.e8m0_codes_covered() == 256


@pytest.mark.parametrize("variant", v.Z1_VARIANTS)
def test_z1_bit_exact(lib, variant):
    assert v.sweep_z1(lib, variant) == []


@pytest.mark.parametrize(("base", "opt", "ny"), v.Z2_PAIRS)
def test_z2_bit_exact(lib, base, opt, ny):
    assert v.sweep_z2(lib, base, opt, ny) == []


@pytest.mark.parametrize("variant", v.Z1_VARIANTS)
@pytest.mark.parametrize("q_mode", ["rand", "wrap"])
def test_z1_fp64_oracle(lib, variant, q_mode):
    r = v.oracle_z1(lib, variant, np.random.default_rng(11), q_mode=q_mode)
    assert r["verdict"] == "PASS", r
    assert r["candidate_errors"] == r["eager_baseline_errors"]


@pytest.mark.parametrize(("base", "opt", "ny"), v.Z2_PAIRS)
def test_z2_fp64_oracle(lib, base, opt, ny):
    r = v.oracle_z2(lib, base, opt, ny, np.random.default_rng(12), q_mode="wrap")
    assert r["verdict"] == "PASS", r
    assert r["candidate_errors"] == r["eager_baseline_errors"]


def test_negative_control_broken_lut_caught(lib):
    assert v.sweep_z1(lib, "z1_negctl_up_gate_ny1")
    r = v.oracle_z1(lib, "z1_negctl_up_gate_ny1", np.random.default_rng(13))
    assert r["verdict"] == "FAIL" and r["exceeded_metrics"]


def test_negative_control_one_ulp_perturbation_caught(lib):
    rng = np.random.default_rng(14)
    xu, *_ = v.make_weights(rng, 32, 8)
    xg, *_ = v.make_weights(rng, 32, 8)
    y, *_ = v.make_acts(rng, 1, 8)
    base = v.run_z1(lib, "z1_base_up_gate_ny1", 8, xu, xg, y, 32, 7.0)
    bad = base.copy()
    bad[5] = np.nextafter(bad[5], np.float32(np.inf))
    assert v.bits_equal(base, bad) == 1


def test_integer_lemmas():
    res = v.integer_lemmas()
    for k in ("vpermb_index", "sign_bit", "neg_wrap_int8"):
        assert res[k]["verdict"] == "PASS" and res[k]["coverage"] == "exhaustive", res[k]
    assert res["negctl_broken_lut"]["verdict"] == "FAIL"


def test_objdump_baseline_has_lambda_reloads(report):
    inner = report["z1_base"]["inner"]
    assert inner["const_reloads"] > 0 and inner["gpr_mem_loads"] > 0


@pytest.mark.parametrize("key", ["z1_1a", "z1_1ab"])
def test_objdump_1a_reloads_and_spills_vanish(report, key):
    inner = report[key]["inner"]
    assert inner["const_reloads"] == 0
    assert inner["gpr_mem_loads"] == 0
    assert inner["zmm_spills"] == 0


def test_objdump_1a_keeps_vpandd_vpshufb(report):
    inner = report["z1_1a"]["inner"]
    assert inner["vpermb"] == 0 and inner["vpandd"] > 0 and inner["vpshufb"] > 0


@pytest.mark.parametrize("key", ["z1_1b", "z1_1ab", "z2_opt_ny4", "z2_opt_ny8"])
def test_objdump_vpermb_replaces_vpandd(report, key):
    inner = report[key]["inner"]
    assert inner["vpermb"] > 0 and inner["vpandd"] == 0 and inner["vpshufb"] == 0


@pytest.mark.parametrize("key", ["z2_opt_ny4", "z2_opt_ny8"])
def test_objdump_z2_inner_loop_zero_spills(report, key):
    assert report[key]["inner"]["zmm_spills"] == 0
