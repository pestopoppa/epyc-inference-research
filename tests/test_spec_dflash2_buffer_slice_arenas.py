import importlib.util
import json
import os
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts/benchmark/spec_dflash2_buffer_slice_arenas.py"
_s = importlib.util.spec_from_file_location("sdbsa", _P)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)

FILES = {
    "src/llama-graph.h": "bool is_reserve = false;\n",
    "src/models/dflash.cpp": "bool is_draft_block; inp_out_ids slice; template<bool e> graph<true> LLM_GRAPH_TYPE_ENCODER\n"
                             "LLAMA_DFLASH_ARENA_STATS inject_reuses draft_reuses\n",
    "src/models/dflash-dspark41.cpp": "is_draft_block inp_out_ids\n",
    "src/models/dflash-inkling2.cpp": "is_draft_block inp_out_ids\n",
    "src/llama-context.cpp": "void llama_context::sched_reserve() {\n  if (is_draft_block) {} // dflash\n}\n",
    "src/llama-model.cpp": "bool llama_model_has_encoder(const llama_model * model) {\n"
                           "    switch (model->arch) {\n        case LLM_ARCH_DFLASH: return true;\n"
                           "        default: return false;\n    }\n}\n",
    "common/common.h": "bool spec_draft_full_block = false;\nstd::string spec_draft_adaptive = \"none\";\n"
                       "std::string draft_bifocal_gguf;\n",
    "tools/server/server-prefill-budget.h": "budget = total - pb_decode_ms;\n",
}


def mk(tmp_path, **over):
    files = dict(FILES)
    files.update(over)
    for rel, txt in files.items():
        if txt is None:
            continue
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
    return tmp_path


def test_path_guard_lexical_and_symlink(tmp_path):
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path("/mnt/raid0/llm/kernels/production/x/../y")
    link = tmp_path / "lnk"
    link.symlink_to(m.PRODUCTION_ROOT)
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path(link / "anything")
    assert m.assert_experimental_path(tmp_path / "ok")


def test_port_guard():
    for p in (8070, 8083, 8198, 8102, 8099, 8000, 9000, 18299, 18400):
        with pytest.raises(m.SafetyError):
            m.assert_experimental_port(p)
    assert m.assert_experimental_port(18300) == 18300
    assert m.assert_experimental_port(18399) == 18399


def test_live_requires_confirm(tmp_path):
    assert m.main(["--live", "--port", "18300", "--binary", str(tmp_path / "b")]) == 2
    with pytest.raises(m.SafetyError):
        m.require_live_confirmation(False)


def test_audit_pass(tmp_path):
    r = m.audit_llama_cpp_tree(mk(tmp_path))
    assert r["pass"], r["failed"]


@pytest.mark.parametrize("over,key", [
    ({"src/llama-model.cpp": "bool llama_model_has_encoder(const llama_model * m) { return false; }\n"},
     "llama_model_has_encoder_dflash"),
    ({"src/models/dflash.cpp": "is_draft_block LLAMA_DFLASH_ARENA_STATS inject_reuses draft_reuses graph<true>\n",
      "src/models/dflash-dspark41.cpp": "is_draft_block\n", "src/models/dflash-inkling2.cpp": "is_draft_block\n"},
     "inp_out_ids_slicing"),
    ({"common/common.h": FILES["common/common.h"].replace("= false", "= true", 1)}, "full_block_default_off"),
    ({"tools/server/server-prefill-budget.h": "x\n"}, "prefill_budget_pb_decode_ms"),
    ({"src/llama-graph.h": "\n"}, "is_reserve_in_graph_h"),
])
def test_audit_negative(tmp_path, over, key):
    r = m.audit_llama_cpp_tree(mk(tmp_path, **over))
    assert not r["pass"] and key in r["failed"]


def test_parse_stats():
    s = m.parse_dflash_arena_stats(
        "draft_reserve_mib=120.5 inject_calls=100 inject_reuses=50 inject_rebuilds=50 "
        "draft_calls=200 draft_reuses=198 draft_rebuilds=2")
    assert s["draft_reserve_mib"] == 120.5
    assert s["inject_reuse_pct"] == 50.0 and s["draft_reuse_pct"] == 99.0
    assert s["child_scheduler_arena_recommended"]
    assert m.parse_dflash_arena_stats("")["draft_calls"] == 0


def _runs(tok, res, toks):
    return [{"ctx": c, "tok_s": tok, "reserve_mib": res, "tokens": toks} for c in (16384, 65536)]


def test_abba():
    ok = m.evaluate_abba_d16k_d64k(_runs(50, 200, [1, 2]), _runs(51, 100, [1, 2]))
    assert ok["verdict"] == "GO" and ok["reserve_mib_reduction_mean"] == 100
    bad = m.evaluate_abba_d16k_d64k(_runs(50, 200, [1, 2]), _runs(60, 100, [1, 3]))
    assert bad["verdict"] == "NO-GO" and bad["greedy_exact_match_pct"] == 0.0
    assert m.evaluate_abba_d16k_d64k([], [])["verdict"] == "NO-GO"


def test_tundra_parity():
    r = m.verify_tundra_adaptive_width_parity()
    assert r["parity"], r["mismatches"]


def test_cli_offline_preflight(tmp_path):
    src = mk(tmp_path / "src")
    out = tmp_path / "o.json"
    assert m.main(["--offline-preflight", "--llama-src", str(src), "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["ok"] and d["gpu_used"] is False


@pytest.mark.skipif(not os.environ.get("LLAMA_V1424_SRC"), reason="LLAMA_V1424_SRC unset")
def test_real_tree():
    r = m.audit_llama_cpp_tree(os.environ["LLAMA_V1424_SRC"])
    assert "checks" in r
