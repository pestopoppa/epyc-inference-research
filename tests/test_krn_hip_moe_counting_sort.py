import importlib.util
import os
import sys
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "krn_hip_moe_counting_sort.py"
_spec = importlib.util.spec_from_file_location("krn_hip_moe_counting_sort", _P)
m = importlib.util.module_from_spec(_spec)
sys.modules["krn_hip_moe_counting_sort"] = m
_spec.loader.exec_module(m)


def test_port_guards():
    for p in (8070, 8083, 8198, 8102, 8099, 8000, 9000, 18400, 18299):
        with pytest.raises(m.SafetyError):
            m.assert_experimental_port(p)
    assert m.assert_experimental_port(18300) == 18300
    assert m.assert_experimental_port(18399) == 18399


def test_live_needs_confirm():
    with pytest.raises(m.SafetyError):
        m.require_live_confirmation(False)
    m.require_live_confirmation(True)


def test_production_lexical():
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path(m.PRODUCTION_ROOT + "/x/y")


def test_production_child_symlink(tmp_path, monkeypatch):
    prod = tmp_path / "production"
    target = tmp_path / "real_kernel"
    target.mkdir()
    prod.mkdir()
    (prod / "child").symlink_to(target)
    monkeypatch.setattr(m, "PRODUCTION_ROOT", str(prod))
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path(target / "f")
    ok = tmp_path / "other"
    ok.mkdir()
    m.assert_experimental_path(ok)


def test_cli_rejects_live_without_confirm(tmp_path):
    assert m.main(["--live", "--bin-dir", str(tmp_path), "--model", "x",
                   "--out", str(tmp_path / "o.json")]) == 2


GOOD_H = """
// mmid-counting-sort
GGML_ASSERT(expert_to_use < n_experts);
if (id < 0) continue;  // -1 skipped
expert_offsets[e+1] = expert_offsets[e] + tokens_per_expert[e];
"""
GOOD_CU = 'getenv("GGML_HIP_MOE_COUNTING_SORT"); // -1'


def _tree(tmp_path, h=GOOD_H, cu=GOOD_CU):
    d = tmp_path / "ggml/src/ggml-cuda"
    d.mkdir(parents=True)
    (d / "mmid-counting-sort.h").write_text(h)
    (d / "ggml-cuda.cu").write_text(cu)
    return tmp_path


def test_audit_pass(tmp_path):
    r = m.audit_counting_sort_tree(_tree(tmp_path))
    assert r["pass"], r


def test_audit_fail(tmp_path):
    r = m.audit_counting_sort_tree(_tree(tmp_path, h="nothing", cu=""))
    assert not r["pass"] and len(r["failed"]) == 4


def test_audit_missing_env(tmp_path):
    r = m.audit_counting_sort_tree(_tree(tmp_path, cu="-1"))
    assert "env_toggle" in r["failed"]


def test_reference_duplicates_and_skips():
    ids = [[0, 0, -1], [2, -1, 2], [1, 0, 2], [-1, -1, -1]]
    r = m.counting_sort_reference(ids, 3, 2)
    assert r["matches_naive"]
    assert r["tokens_per_expert"] == [3, 1, 3]
    assert r["expert_offsets"] == [0, 3, 4, 7]
    assert len(r["sorted"]) == 7


def test_reference_bound():
    with pytest.raises(ValueError):
        m.counting_sort_reference([[5]], 3, 1)


def test_abba():
    b = [{"tok_s": 100, "tokens": "a"}] * 2
    c = [{"tok_s": 105, "tokens": "a"}] * 2
    assert m.evaluate_counting_sort_abba(True, b, c)["verdict"] == "GO"
    assert m.evaluate_counting_sort_abba(False, b, c)["verdict"] == "DROP"
    assert m.evaluate_counting_sort_abba(True, b, [{"tok_s": 105, "tokens": "z"}] * 2)["verdict"] == "DROP"
    assert m.evaluate_counting_sort_abba(True, b, [{"tok_s": 90, "tokens": "a"}] * 2)["verdict"] == "DROP"
    assert m.evaluate_counting_sort_abba(True, [], [])["verdict"] == "DROP"


@pytest.mark.skipif(not os.environ.get("LLAMA_COUNTING_SORT_SRC"), reason="no live tree")
def test_live_tree():
    assert m.audit_counting_sort_tree(os.environ["LLAMA_COUNTING_SORT_SRC"])["pass"]
