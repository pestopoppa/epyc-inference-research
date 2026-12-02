"""Unit tests for scripts/benchmark/s2_numa_and_mtp_sweep.py (dry-run / parsers / proc)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "s2_numa_and_mtp_sweep",
    Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "s2_numa_and_mtp_sweep.py",
)
m = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(m)  # type: ignore[union-attr]


def _dry(tmp_path, capsys, *argv):
    rc = m.main([*argv, "--bin-dir", "/bin/x", "--model", "/m/model.gguf",
                 "--out", str(tmp_path / "o.json"), "--dry-run"])
    cap = capsys.readouterr()
    assert rc == 0
    return json.loads(cap.out), cap.err


def test_parse_smaps_and_numa():
    smaps = (
        "55555-7ffff ---p 00000000 00:00 0 [rollup]\n"
        "Rss:              489000000 kB\n"
        "RssFile:          480000000 kB\n"
        "RssAnon:            9000000 kB\n"
        "AnonHugePages:            0 kB\n"
        "FilePmdMapped:    475000000 kB\n"
    )
    d = m.parse_smaps_rollup(smaps)
    assert d["Rss_kb"] == 489000000
    assert d["RssFile_kb"] == 480000000
    assert d["RssAnon_kb"] == 9000000
    assert d["FilePmdMapped_kb"] == 475000000

    nmaps = "7f00 default N0=100 N1=200\n7f01 interleave:0-3 N0=50 N2=300 N3=300\n"
    assert m.parse_numa_maps(nmaps) == {"N0": 150, "N1": 200, "N2": 300, "N3": 300}

    hw = "node 0 free: 123456 MB\nnode 1 free: 234567 MB\nnode 2 free: 125000 MB\nnode 3 free: 200000 MB\n"
    assert m.parse_numactl_free(hw)["node2_free_mb"] == 125000


def test_parse_server_completion():
    r = m.parse_server_completion({
        "content": "hello",
        "timings": {
            "prompt_n": 32768, "predicted_n": 64,
            "prompt_per_second": 210.5, "predicted_per_second": 25.0,
            "draft_n": 80, "draft_n_accepted": 50,
        },
    })
    assert r["pp_tps"] == pytest.approx(210.5)
    assert r["tg_tps"] == pytest.approx(25.0)
    assert r["tpot_ms"] == pytest.approx(40.0)
    assert r["draft_n_accepted"] == 50
    assert r["sha12"] == m.sha12("hello")


def test_expand_model_shards(tmp_path):
    for i in (1, 2, 3):
        (tmp_path / f"foo-0000{i}-of-00003.gguf").write_bytes(b"x")
    shards = m.expand_model_shards(str(tmp_path / "foo-00001-of-00003.gguf"))
    assert len(shards) == 3
    ev = m.evict_file_cache([str(tmp_path / "foo-00001-of-00003.gguf")], dry_run=True)
    assert ev["files"] == 3


def test_dry_numa_topology(tmp_path, capsys):
    doc, _ = _dry(tmp_path, capsys, "numa-topology",
                  "--placements", "96t_interleave_all_nommap_close", "48t_nodes23_interleave_all_close",
                  "--concurrent", "concurrent_2x48t",
                  "--env", "GGML_IQK_MXFP4=1")
    assert doc["verdict"] == "DRY_RUN" and doc["topology"] == "POST1129-NUMA-TOPOLOGY"
    assert len(doc["single_runs"]) == 2
    r0 = doc["single_runs"][0]
    assert "-mmp" in r0["cmd"] and "--no-mmap" not in r0["cmd"]
    assert r0["env"]["OMP_PROC_BIND"] == "close" and r0["env"]["GGML_IQK_MXFP4"] == "1"
    assert len(doc["concurrent_runs"]) == 1 and len(doc["concurrent_runs"][0]["workers"]) == 2


def test_dry_ds41_smaps_depth(tmp_path, capsys):
    doc, _ = _dry(tmp_path, capsys, "ds41-smaps-depth", "--threads", "96",
                  "--noomp-bin-dir", "/bin/noomp", "--depths", "8192", "--kv-types", "f16", "q8_0")
    names = [r["case"] for r in doc["runs"]]
    assert names == [
        "mmap_iqk_mxfp4_d0", "nommap_iqk_mxfp4_d0", "mmap_noomp_p100_d0",
        "mmap_iqk_mxfp4_d8192_f16", "mmap_iqk_mxfp4_d8192_q8_0",
    ]
    assert doc["runs"][0]["env"]["GGML_IQK_MXFP4"] == "1"
    assert "--poll" in doc["runs"][2]["cmd"]


def test_dry_q38fn_mtp_abba(tmp_path, capsys):
    doc, _ = _dry(tmp_path, capsys, "q38fn-mtp-abba", "--depth", "65536",
                  "--mtp-model", "/m/mtp.gguf", "--port", "18456")
    assert [r["arm"] for r in doc["arms"]] == [
        "A_base", "B_topk", "C_topk_select", "C_topk_select", "B_topk", "A_base",
    ]
    c = doc["arms"][2]
    assert c["env"]["GGML_CPU_FA_SPARSE_TOPK"] == "1" and c["env"]["GGML_CPU_TOPK_SELECT"] == "1"
    assert c["env"]["LLAMA_MTP_DRAFT_FA_SPLIT_KV"] == "1"
    assert "--spec-type" in c["cmd"] and "draft-mtp" in c["cmd"] and "18456" in c["cmd"]


def test_dry_wrap8_abba(tmp_path, capsys):
    doc, _ = _dry(tmp_path, capsys, "wrap8-abba", "--blocks", "5")
    assert len(doc["blocks"]) == 5
    r0 = doc["blocks"][0]["runs"]
    assert [r["arm"] for r in r0] == ["A_off", "B_static1", "B_static1", "A_off"]
    assert r0[1]["env"]["GGML_STATIC_CHUNKS"] == "1"
    assert r0[0]["cmd"][r0[0]["cmd"].index("-p") + 1] == "512,2048"
