import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import ftlc_zen5_avx512_diag_probe as p  # noqa: E402

GOOD = json.dumps({"kind": "generic", "severity": "error", "file": "t.c", "line": 4, "col": 5, "message": "m", "notes": [], "fixits": []})
WARN = json.dumps({"kind": "generic", "severity": "warning", "file": "t.c", "line": 1, "col": 1, "message": "w", "flag": "-Wall"})


@pytest.mark.parametrize("name", list(p.DIAG_FIXTURES))
def test_diag_fixtures_defined(name):
    src, flags, want = p.DIAG_FIXTURES[name]
    assert src and isinstance(flags, list) and want in (0, 1, 2)


@pytest.mark.parametrize("code,text", [(0, WARN + "\n"), (1, GOOD + "\n" + WARN + "\n"), (0, ""),
                                       (1, GOOD + "\n" + json.dumps({"fix_summary": {"fixed": 1}}) + "\n")])
def test_jsonl_accepted_on_0_1(code, text):
    r = p.parse_diagnostics(text, code)
    assert r["ok"] and r["mode"] == "jsonl"


@pytest.mark.parametrize("code", [0, 1])
@pytest.mark.parametrize("text", ["t.c:1:1: error: plain\n", GOOD + "\n{broken\n", "[1,2]\n", json.dumps({"kind": "x"}) + "\n"])
def test_malformed_rejected_on_0_1(code, text):
    assert not p.parse_diagnostics(text, code)["ok"]


@pytest.mark.parametrize("code", [2, 4])
def test_plaintext_preserved_on_2_4(code):
    r = p.parse_diagnostics("ftlc: bad option\nsecond line\n", code)
    assert r["ok"] and r["mode"] == "plaintext" and "bad option" in r["text"]


def test_unexpected_exit():
    assert not p.parse_diagnostics("", 3)["ok"]


def test_diff_opt_fixtures():
    assert len(p.DIFF_FIXTURES) == 3
    assert p.parse_diagnostics(GOOD + "\n", 1)["ok"]
    assert p.parse_diagnostics("", 0)["ok"]
    assert p.parse_diagnostics("ftlc: --diff-opt needs a file\n", 2)["mode"] == "plaintext"


def test_disasm_classifier():
    txt = "  1:\tvfmadd231ps %zmm1,%zmm2,%zmm3\n  2:\tvpdpbusd %ymm1,%ymm2,%ymm3\n  3:\tvdpbf16ps %zmm1,%zmm2,%zmm3\n  4:\tvmovups (%rax),%zmm0{%k1}{z}\n"
    c = p.classify_disasm(txt)
    assert c["vfmadd"] == 1 and c["vpdpbusd"] == 1 and c["vdpbf16ps"] == 1 and c["zmm"] >= 4 and c["ymm"] == 3 and c["kreg"] == 1


def test_isa_check_pass_and_fail():
    assert p.isa_check("k6_bf16_dot", "vdpbf16ps %zmm1,%zmm2,%zmm3")["ok"]
    r = p.isa_check("k6_bf16_dot", "vfmadd231ps %zmm1,%zmm2,%zmm3")
    assert not r["ok"] and r["missing"]
    assert not p.isa_check("k1_avx2_fma_dot", "vfmadd231ps %zmm1,%zmm2,%zmm3")["ok"]  # unexpected zmm


def test_parity():
    assert p.check_parity(1.0, 1.0004, 1e-3)["ok"]
    assert not p.check_parity(1.0, 1.1, 1e-3)["ok"]
    assert not p.check_parity(float("nan"), 1.0, 1.0)["ok"]
    assert p.check_parity(5.0, 5.0, 0.0) == {"ok": True, "max_abs_err": 0.0}
    assert p.parse_run_output('{"kernel":"k","out":1.5,"ref":1.5,"max_abs_err":0}\n')["out"] == 1.5


def _matrix(ok=True, bad=None):
    return {k: {"ftlc": {"ok": ok and k != bad}} for k in p.KERNELS}


def test_gate_verdicts():
    assert p.gate_verdict(_matrix(), 0.5) == "GO_FASTER_LOOP"
    assert p.gate_verdict(_matrix(), 1.2) == "STOP_CLEANLY_SPEED_GATE"
    assert p.gate_verdict(_matrix(), None) == "STOP_CLEANLY_SPEED_GATE"
    m = _matrix(bad="k5_vnni_q8_dot")
    assert p.gate_verdict(m, 0.1) == "STOP_CLEANLY_ISA_OR_SEMANTIC_GAP"
    assert p.first_failure(m) == "k5_vnni_q8_dot"
    assert p.first_failure(_matrix()) is None
    assert len(p.KERNELS) == 8
