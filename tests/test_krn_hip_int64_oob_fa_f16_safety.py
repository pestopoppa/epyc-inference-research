import importlib.util
import os
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts/benchmark/krn_hip_int64_oob_fa_f16_safety.py"
_s = importlib.util.spec_from_file_location("kis", _P)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)


def mk(tmp_path, files):
    for rel, txt in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
    return tmp_path


def test_guards(tmp_path):
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path("/mnt/raid0/llm/kernels/production/x")
    link = tmp_path / "lnk"
    link.symlink_to("/mnt/raid0/llm/kernels/production")
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path(link / "y")
    assert m.assert_experimental_path(tmp_path)
    for p in (8070, 8083, 8198, 8102, 8099, 8000, 9000, 18299, 18400):
        with pytest.raises(m.SafetyError):
            m.assert_experimental_port(p)
    assert m.assert_experimental_port(18300) == 18300
    assert m.assert_experimental_port(18399) == 18399
    with pytest.raises(m.SafetyError):
        m.require_live_confirmation(False)


def test_live_needs_confirmation():
    assert m.main(["--live"]) == 2


GOOD = {
    "ggml/src/ggml-cuda/mmvq.cu": "int64_t off;\n",
    "ggml/src/ggml-cuda/mmq.cuh": "int64_t off;\n",
    "ggml/src/ggml-cuda/mmf.cuh": "int64_t off;\n",
    "ggml/src/ggml-cuda/mmvf.cu": "int64_t off;\n",
    "ggml/src/ggml-cuda/mmq.cu": "// src1_q8_1 GGML_PAD rows\nif (ne11 < 8) { pad }\n",
    "ggml/src/ggml-cuda/fattn-common.cuh": "#define FATTN_KQ_SUM_LIMIT 1\nfattn_limit_KQ_sum\n",
    "ggml/src/ggml-cuda/fattn-tile.cuh": "VKQ_batch\n",
    "ggml/src/ggml-cuda/fattn-mma-f16.cuh": "fattn_limit_KQ_sum\n",
}


def test_audit_pass_and_fail(tmp_path):
    a = m.audit_int64_fa_safety_tree(mk(tmp_path, GOOD))
    assert a["pass"], a["failed"]
    bad = dict(GOOD)
    bad["ggml/src/ggml-cuda/mmvq.cu"] = "int off;\n"
    b = m.audit_int64_fa_safety_tree(mk(tmp_path / "b", bad))
    assert not b["pass"] and "int64_widening_mmvq.cu" in b["failed"]
    assert not m.audit_int64_fa_safety_tree(tmp_path / "empty")["pass"]


def test_int64_offset():
    r = m.verify_int64_expert_offset(256, 2**24)
    assert r["int32_overflows"] and r["int32_corrupt"]
    s = m.verify_int64_expert_offset(8, 1000)
    assert not s["int32_overflows"] and not s["int32_corrupt"]


def test_lt8_padding():
    assert m.padded_rows(1) == 8 and m.padded_rows(9) == 16
    assert m.verify_lt8_row_padding(3, 8)["ok"]
    assert not m.verify_lt8_row_padding(3, 3)["ok"]


def test_fp16_rescale():
    r = m.verify_fp16_rescale_stability()
    assert r["rescaled_all_stable"] and r["naive_fails_long"]
    assert [x["rescaled"]["T"] for x in r["rows"]][0] == 4096


def test_evaluators():
    assert m.parse_backend_ops("OK\nOK")["pass"]
    assert not m.parse_backend_ops("OK\nFAIL")["pass"]
    assert m.evaluate_zero_regression([100], [99])["verdict"] == "GO"
    assert m.evaluate_zero_regression([100], [90])["verdict"] == "NO-GO"
    assert m.evaluate_zero_regression([], [1])["verdict"] == "NO-GO"


def test_offline_preflight_cli(tmp_path):
    mk(tmp_path, GOOD)
    out = tmp_path / "r.json"
    assert m.main(["--offline-preflight", "--llama-src", str(tmp_path), "--out", str(out)]) == 0
    assert out.exists()


@pytest.mark.skipif(not os.environ.get("LLAMA_INT64_SAFETY_SRC"), reason="live tree not set")
def test_live_tree():
    assert m.audit_int64_fa_safety_tree(os.environ["LLAMA_INT64_SAFETY_SRC"])["pass"]
