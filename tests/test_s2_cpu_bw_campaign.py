"""Unit tests for scripts/benchmark/s2_cpu_bw_campaign.py (dry-run / parsers / math)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "s2_cpu_bw_campaign",
    Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "s2_cpu_bw_campaign.py",
)
m = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(m)  # type: ignore[union-attr]

COMPLETION_ERR = """
llama_print_timings:        load time =    1234.50 ms
common_perf_print: prompt eval time =  300000.00 ms / 30918 tokens (    9.70 ms per token,   103.06 tokens per second)
common_perf_print:        eval time =    3200.00 ms /    63 runs   (   50.79 ms per token,    19.69 tokens per second)
llama_kv_cache: LSA-CPU: index-key cache on 10 layers (90.00 MiB)
[GGML_CPU_FA_SPARSE_TOPK] engaged k=2048
"""


def test_sha12():
    assert m.sha12("abc") == hashlib.sha256(b"abc").hexdigest()[:12]
    assert len(m.sha12("")) == 12


def test_parse_completion():
    r = m.parse_completion_output("hello world", COMPLETION_ERR)
    assert r["pp_tps"] == pytest.approx(103.06)
    assert r["tg_tps"] == pytest.approx(19.69)
    assert r["prompt_n"] == 30918 and r["gen_n"] == 63
    assert r["load_ms"] == pytest.approx(1234.5)
    assert r["sha12"] == m.sha12("hello world")
    assert len(r["engagement"]) == 2


def test_parse_completion_missing():
    r = m.parse_completion_output("x", "nothing")
    assert r["pp_tps"] is None and r["tg_tps"] is None and r["engagement"] == []


def test_parse_bench_json():
    txt = json.dumps([
        {"n_prompt": 512, "n_gen": 0, "n_depth": 0, "avg_ts": 100.5},
        {"n_prompt": 0, "n_gen": 64, "n_depth": 0, "avg_ts": 20.25},
    ])
    rows = m.parse_bench_output(txt)
    assert [(r["test"], r["tps"]) for r in rows] == [("pp512", 100.5), ("tg64", 20.25)]


def test_parse_bench_markdown():
    md = (
        "| model | size | params | backend | threads | test | t/s |\n"
        "| --- | ---: | ---: | --- | ---: | --: | ---: |\n"
        "| qwen | 1 GiB | 1 B | CPU | 48 | pp512 | 99.10 ± 0.5 |\n"
        "| qwen | 1 GiB | 1 B | CPU | 48 | tg64 @ d4096 | 18.00 ± 0.1 |\n"
    )
    rows = m.parse_bench_output(md)
    assert rows[0]["test"] == "pp512" and rows[0]["tps"] == 99.1
    assert rows[1]["test"] == "tg64" and rows[1]["n_depth"] == 4096


def test_abba_order():
    assert m.abba_order(["A", "B"]) == ["A", "B", "B", "A"]
    assert m.abba_order(["A", "B", "C"]) == ["A", "B", "C", "C", "B", "A"]


def test_ratio_and_verdict():
    assert m.ratio(3.0, 2.0) == 1.5
    assert m.ratio(None, 2.0) is None and m.ratio(1.0, 0) is None
    runs = [{"arm": "B", "sha12": "x"}, {"arm": "C", "sha12": "x"}, {"arm": "A", "sha12": "y"}]
    assert m.bit_exact(runs, "B", "C")
    assert m.verdict_for(True) == "PASS"
    runs[1]["sha12"] = "z"
    assert not m.bit_exact(runs, "B", "C")
    assert m.verdict_for(False) == "FAIL_DRIFT"
    assert not m.bit_exact([{"arm": "B", "sha12": None}, {"arm": "C", "sha12": None}], "B", "C")


def test_prompt_deterministic(tmp_path):
    assert m.make_prompt(2000) == m.make_prompt(2000)
    assert len(m.make_prompt(4000)) > len(m.make_prompt(1000))
    f = tmp_path / "p.txt"
    f.write_text("custom")
    assert m.make_prompt(10, str(f)) == "custom"


def _dry(tmp_path, capsys, *argv):
    rc = m.main([*argv, "--model", "/m/model.gguf", "--bin-dir", "/bin/x",
                 "--out", str(tmp_path / "o.json"), "--dry-run"])
    cap = capsys.readouterr()
    assert rc == 0
    return json.loads(cap.out), cap.err


def test_dry_lsa(tmp_path, capsys):
    doc, err = _dry(tmp_path, capsys, "lsa-iqk-abba", "--map", "/m/x.lsamap")
    assert doc["era"] == m.ERA and doc["schema"] == m.SCHEMA and doc["verdict"] == "DRY_RUN"
    assert [r["arm"] for r in doc["arms"]] == [
        "A_iqk_only", "B_lsa_no_iqk", "C_lsa_native_iqk",
        "C_lsa_native_iqk", "B_lsa_no_iqk", "A_iqk_only"]
    b = doc["arms"][1]
    assert b["env"]["LD_LIBRARY_PATH"] == "/bin/x" and b["env"]["HIP_VISIBLE_DEVICES"] == "-1"
    assert b["env"]["LLAMA_LSA_CPU"] == "1" and b["env"]["LLAMA_LSA_CPU_MAP"] == "/m/x.lsamap"
    assert doc["arms"][0]["env"]["LLAMA_LSA_CPU"] == "0"
    assert b["cmd"][:4] == ["numactl", "--cpunodebind=2,3", "--interleave=2,3", "/bin/x/llama-completion"]
    assert b["cmd"][b["cmd"].index("--cpu-iqk-fa") + 1] == "off"
    assert doc["arms"][0]["cmd"][doc["arms"][0]["cmd"].index("--cpu-iqk-fa") + 1] == "on"
    assert "--temp" in b["cmd"] and "42" in b["cmd"] and "48" in b["cmd"]
    assert "llama-completion" in err


def test_dry_q38fn(tmp_path, capsys):
    doc, _ = _dry(tmp_path, capsys, "q38fn-sparse-abba", "--kv-type", "q8_0",
                  "--mtp-model", "/m/mtp.gguf", "--depth", "65536")
    assert [r["arm"] for r in doc["arms"]] == ["A_topk0", "B_topk1", "B_topk1", "A_topk0"]
    assert doc["arms"][1]["env"]["GGML_CPU_FA_SPARSE_TOPK"] == "1"
    assert doc["arms"][0]["env"]["GGML_CPU_FA_SPARSE_TOPK"] == "0"
    cmd = doc["arms"][0]["cmd"]
    assert cmd[cmd.index("-ctk") + 1] == "q8_0" and cmd[cmd.index("-md") + 1] == "/m/mtp.gguf"
    assert cmd[cmd.index("--draft-max") + 1] == "5"
    assert cmd[cmd.index("--cpu-iqk-fa") + 1] == "on"
    assert doc["arms"][0]["env"]["HIP_VISIBLE_DEVICES"] == "-1"


def test_dry_q8(tmp_path, capsys):
    doc, _ = _dry(tmp_path, capsys, "q8-gemv-abba", "--depth", "4096", "--threads", "96",
                  "--numactl-args=--interleave=all", "--parity")
    assert [r["arm"] for r in doc["arms"]] == ["A_zmm0", "B_zmm1", "B_zmm1", "A_zmm0"]
    c = doc["arms"][1]
    assert c["env"]["GGML_CPU_Q8_0_4ROW_ZMM"] == "1" and c["env"]["LD_LIBRARY_PATH"] == "/bin/x"
    assert c["cmd"][:3] == ["numactl", "--interleave=all", "/bin/x/llama-bench"]
    assert c["cmd"][c["cmd"].index("-t") + 1] == "96"
    assert c["cmd"][c["cmd"].index("-d") + 1] == "4096"
    assert c["cmd"][c["cmd"].index("-p") + 1] == "512" and c["cmd"][c["cmd"].index("-n") + 1] == "64"
    assert len(doc["parity_runs"]) == 4


def test_dry_numa(tmp_path, capsys):
    doc, _ = _dry(tmp_path, capsys, "numa-sweep")
    names = [p["placement"] for p in doc["placements"]]
    assert names == list(m.NUMA_PLACEMENTS) and len(names) == 6
    by = {p["placement"]: p for p in doc["placements"]}
    assert by["interleave_all_mmap"]["cmd"][by["interleave_all_mmap"]["cmd"].index("-mmp") + 1] == "1"
    assert by["interleave_all_nommap"]["cmd"][by["interleave_all_nommap"]["cmd"].index("-mmp") + 1] == "0"
    assert "--no-mmap" not in by["interleave_all_nommap"]["cmd"]
    assert by["membind_23_nommap"]["cmd"][:2] == ["numactl", "--membind=2,3"]
    assert by["local_firsttouch_nommap"]["cmd"][0] == "/bin/x/llama-bench"
    assert "distribute" in by["numa_distribute_nommap"]["cmd"]
    assert by["interleave_23_nommap"]["env"]["HIP_VISIBLE_DEVICES"] == "-1"


def test_arm_stats_and_maxrss():
    st = m.arm_stats([1.0, 3.0, None])
    assert st["mean"] == 2.0 and st["n"] == 2 and st["stdev"] == pytest.approx(2 ** 0.5)
    assert m.arm_stats([5.0])["stdev"] is None
    assert m.parse_maxrss_kb("x\nMAXRSS_KB=12345\n") == 12345
    assert m.parse_maxrss_kb("nothing") is None


def test_parse_configs():
    assert m.parse_configs("bare, iqk_mxfp4") == ["bare", "iqk_mxfp4"]
    with pytest.raises(Exception):
        m.parse_configs("bogus")


def test_dry_q38fn_depth_topk(tmp_path, capsys):
    doc, _ = _dry(tmp_path, capsys, "q38fn-depth-topk-abba", "--kv-type", "q8_0", "--parity")
    assert doc["reps"] == 3 and doc["n_predict"] == 32 and doc["depth"] == 32768
    assert [r["arm"] for r in doc["arms"][:6]] == [
        "A_base", "B_topk", "C_topk_select", "C_topk_select", "B_topk", "A_base"]
    assert len(doc["arms"]) == 18 and len(doc["parity_runs"]) == 3
    c = doc["arms"][2]
    assert c["env"]["GGML_CPU_FA_SPARSE_TOPK"] == "1" and c["env"]["GGML_CPU_TOPK_SELECT"] == "1"
    assert doc["arms"][0]["env"]["GGML_CPU_FA_SPARSE_TOPK"] == "0"
    assert c["cmd"][c["cmd"].index("-d") + 1] == "32768"
    assert c["cmd"][c["cmd"].index("-ctk") + 1] == "q8_0"
    pc = doc["parity_runs"][0]["cmd"]
    assert "--ignore-eos" in pc and "-no-cnv" in pc
    assert doc["summary"]["C_vs_A_tg_ratio"] is None and "parity_ok" in doc["summary"]


def test_dry_ds41(tmp_path, capsys):
    doc, _ = _dry(tmp_path, capsys, "ds41-bw-sweep", "--reps", "2",
                  "--configs", "bare,iqk_mxfp4_priv,iqk_mxfp4_all")
    assert [r["config"] for r in doc["runs"]] == ["bare", "iqk_mxfp4_priv", "iqk_mxfp4_all"] * 2
    assert doc["runs"][0]["env"]["GGML_IQK"] == "0"
    assert doc["runs"][1]["env"]["GGML_IQK_PRIV_MAX_ELEMS"] == "4096"
    assert doc["runs"][2]["env"]["GGML_CPU_HC_FUSE"] == "1"
    cmd = doc["runs"][0]["cmd"]
    assert cmd[cmd.index("-p") + 1] == "512" and cmd[cmd.index("-n") + 1] == "64"
    assert "maxrss_kb" in doc["runs"][0] and "elapsed_s" in doc["runs"][0]
    assert doc["summary"]["baseline"] == "bare" and doc["verdict"] == "DRY_RUN"


def test_ds41_default_configs(tmp_path, capsys):
    doc, _ = _dry(tmp_path, capsys, "ds41-bw-sweep")
    assert doc["configs"] == ["iqk_mxfp4", "iqk_mxfp4_hcfuse", "iqk_mxfp4_all"] and doc["reps"] == 3
