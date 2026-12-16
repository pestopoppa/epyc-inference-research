import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


g = _load("scripts/analysis/gfx90a_hazard_gate.py", "g90a")
static = _load("scripts/benchmark/akx_wave64_static_gate.py", "akx_static")


@pytest.mark.parametrize("f", g.ISA_FIXTURES, ids=lambda f: f["id"])
def test_isa_fixtures(f):
    r = g.audit(f["isa"])
    assert r["status"] == f["expect"]
    if f["rule"]:
        assert f["rule"] in {x["rule"] for x in r["findings"]}


def test_spacing_boundary_5ws():
    base = "v_readlane_b32 s8, v0, 0\n{}global_load_dword v1, v2, s[8:9]\n"
    assert g.audit(base.format("s_nop 3\n"))["status"] == "HAZARDS"
    assert g.audit(base.format("s_nop 4\n"))["status"] == "OK"


def test_dgemm_boundary_2ws():
    t = "v_add_u32 v10, v1, v2\nv_mfma_f64_16x16x4f64 v[20:23], v[0:1], v[2:3], v[20:23]\n{}global_load_dword v5, v10, s[0:1]\n"
    assert g.audit(t.format(""))["status"] == "HAZARDS"
    assert g.audit(t.format("s_nop 1\n"))["status"] == "OK"


def test_waitcnt_nonzero_is_not_completion():
    t = "s_load_dword s6, s[0:1], 0x0\ns_waitcnt lgkmcnt(1)\ns_mov_b32 s7, s6\n"
    assert g.audit(t)["status"] == "HAZARDS"


def test_cfg_branch_join_is_conservative():
    t = ("s_load_dword s6, s[0:1], 0x0\ns_cbranch_scc1 skip\ns_waitcnt lgkmcnt(0)\n"
         "skip:\ns_mov_b32 s7, s6\ns_endpgm\n")
    assert g.audit(t)["status"] == "HAZARDS"


def test_cfg_backedge_edges_counted():
    r = g.audit("loop:\ns_add_u32 s1, s1, 1\ns_cbranch_scc1 loop\ns_endpgm\n")
    assert r["status"] == "OK" and r["cfg"]["edges"] >= 2


def test_descriptor_and_nan():
    assert g.compare_descriptor_bytes(b"ab", b"ab")["ok"]
    assert not g.compare_descriptor_bytes(b"ab", b"aX")["ok"]
    assert not g.compare_descriptor_bytes(b"ab", b"a")["ok"]
    assert g.check_outputs_finite([1.0, 2.0])["ok"]
    assert g.check_outputs_finite([float("inf")])["nan_or_inf_indices"] == [0]


GOOD = {"direction": "d", "parent_rev": "abcdef1", "measured_bottleneck": "b",
        "counter_availability": {"SQ_WAVES": True}, "falsifier": "f", "loop_held": True}


def test_meako_valid_and_missing_fields():
    assert g.validate_meako_receipt(GOOD)["ok"]
    for k in g.MEAKO_REQUIRED:
        bad = {x: v for x, v in GOOD.items() if x != k}
        assert f"missing:{k}" in g.validate_meako_receipt(bad)["errors"]


def test_meako_loop_must_be_held_and_megaverify_separate():
    assert g.LOOP_HELD is True
    assert "loop_not_held" in g.validate_meako_receipt({**GOOD, "loop_held": False})["errors"]
    assert not g.validate_meako_receipt({**GOOD, "megaverify_hip": {}})["ok"]
    assert not g.validate_meako_receipt({**GOOD, "parent_rev": "zz"})["ok"]


def test_receipt_and_hook():
    r = g.build_receipt()
    assert r["all_fixtures_pass"] and r["loop_held"] is True
    assert r["meako_selftest"]["valid"]["ok"] and not r["meako_selftest"]["missing_falsifier"]["ok"]
    hook = static.gfx90a_hazard_advisory()
    assert hook["advisory"] and not hook["blocking"] and hook["loop_held"]


def test_stored_receipt_current():
    import json
    stored = json.loads(g.RECEIPT.read_text())
    assert stored == json.loads(json.dumps(g.build_receipt()))
