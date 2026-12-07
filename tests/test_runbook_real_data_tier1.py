import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.kernel_rnd.runbook import g0_classifier as g0  # noqa: E402
from scripts.kernel_rnd.runbook import gap_budget as gb  # noqa: E402
from scripts.kernel_rnd.runbook import gguf_reader as gr  # noqa: E402
from scripts.kernel_rnd.runbook import m_step as ms  # noqa: E402

MODELS = Path("/mnt/raid0/llm/models")
Q4 = MODELS / "ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"
Q36 = MODELS / "Qwen3.6-35B-A3B-MTP-Q8_0.gguf"
Q38 = MODELS / "Qwen3.8-27B-Q8_0.gguf"
AUDIT = Path("/mnt/raid0/llm/tmp/s1-q4-fuse/wave31_g_t4_gpu_audit")
RES = Path("/mnt/raid0/llm/kernels/builds/gpu-20261202-a8ae93177-c27r15/resources.json")
Q38P = Path("/mnt/raid0/llm/epyc-inference-research/data/c26-campaign-20261130/"
            "Q38P-1-POST1129-48T-NODES23.json")


def _s(text):
    return struct.pack("<Q", len(text)) + text.encode()


def _kv(key, value):
    if isinstance(value, str):
        return _s(key) + struct.pack("<I", 8) + _s(value)
    if isinstance(value, list):
        body = b"".join(_s(v) for v in value)
        return _s(key) + struct.pack("<IIQ", 9, 8, len(value)) + body
    return _s(key) + struct.pack("<II", 4, value)


def _gguf(path, kvs, tensors, version=3):
    blob = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kvs))
    blob += b"".join(_kv(k, v) for k, v in kvs.items())
    for name, dims, ttype in tensors:
        blob += _s(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, ttype, 0)
    path.write_bytes(blob)  # no tensor data at all: the reader must not need it
    return path


KVS = {"general.architecture": "toy", "general.name": "toy", "toy.embedding_length": 64,
       "toy.attention.head_count": 4, "toy.attention.head_count_kv": 2,
       "toy.expert_count": 8, "toy.expert_used_count": 2, "toy.ssm.inner_size": 32,
       "toy.ssm.state_size": 16, "tokenizer.ggml.tokens": ["a", "bb"]}
TENSORS = [("token_embd.weight", [64, 10], 8), ("output.weight", [64, 10], 8),
           ("blk.0.ssm_beta.weight", [64, 32], 8), ("blk.0.ffn_up_exps.weight", [64, 32, 8], 8),
           ("blk.1.attn_q.weight", [64, 64], 8), ("blk.1.indexer.q_proj.weight", [64, 8], 30),
           ("blk.1.hc_attn_up.weight", [8, 64], 8), ("blk.1.ffn_up.weight", [64, 32], 8),
           ("blk.2.nextn.eh_proj.weight", [64, 64], 8)]


@pytest.mark.parametrize("version", [2, 3])
def test_synthetic_gguf(tmp_path, version):
    spec = gr.load_model_spec(_gguf(tmp_path / "t.gguf", KVS, TENSORS, version))
    assert spec["motifs"] == ["gdn", "moe", "sparse_qsa", "hyper_connections", "dense_ffn", "mtp"]
    assert (spec["n_layers"], spec["n_attn_layers"], spec["n_recurrent_layers"]) == (2, 1, 1)
    assert spec["quants"] == ["Q8_0"] and spec["head_dim"] == 16
    assert spec["approx_moe_expert_bytes"] == 64 * 32 * 8 * 34 / 32
    assert spec["expert_params_per_layer"] == 64 * 32
    step = ms.compute_m_step(gr.to_m_step_spec(spec))
    assert step["moe_weight_bytes"] == 2 * 64 * 32 * 34 / 32


def test_split_and_bad_files(tmp_path):
    first = _gguf(tmp_path / "m-00001-of-00002.gguf",
                  {**KVS, "split.count": 2, "split.no": 0, "split.tensors.count": 9}, [])
    _gguf(tmp_path / "m-00002-of-00002.gguf", {"split.no": 1}, TENSORS)
    assert gr.load_model_spec(first)["n_layers"] == 2
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(first.read_bytes()[:40])
    with pytest.raises(ValueError):
        gr.read_gguf(bad)


def test_gguf_clis(tmp_path, capsys):
    path = str(_gguf(tmp_path / "t.gguf", KVS, TENSORS))
    assert g0.main(["--gguf", path, "--levers", "C5"]) == 0
    assert "d128k" in json.loads(capsys.readouterr().out)["g4a_depth_policy"]["depths"]
    assert ms.main(["--gguf", path, "--batch", "4"]) == 0
    assert "conservative" in json.loads(capsys.readouterr().out)["ceilings"]


def _audit(root, gpu_us=30.0):
    (root / "step_metrics.json").write_text(json.dumps(
        {"dispatches": 2, "start": 0, "end": 31000, "gpu_us": gpu_us, "gaps_ns": [1000]}))
    (root / "kernel_totals.json").write_text(json.dumps({"k(int)": [1, 20.0], "cpy": [1, 10.0]}))
    res = root / "resources.json"
    res.write_text(json.dumps({"kernels": [{"name": "_Z1ki", "vgpr_spill": 0,
                                            "max_waves_per_simd_gfx90a": 4}]}))
    return res


def test_s1_adapter_and_cli(tmp_path, capsys):
    res = _audit(tmp_path)
    cap = gb.load_s1_gpu_profile(tmp_path, res)
    out = gb.reduce_gpu(cap["timing"], cap["families"], cap["resources"], 5.0)
    assert out["valid"] and out["reconciliation_err_pct"] == pytest.approx(0)
    assert out["t_launch_us"] == 1 and out["t_copy_recomp_us"] == 10
    assert out["kernels"][0]["resources"][0]["max_waves_per_simd_gfx90a"] == 4
    assert gb.main(["--s1-audit-dir", str(tmp_path), "--bw-floor-us", "5"]) == 0
    capsys.readouterr()
    _audit(tmp_path, gpu_us=99.0)
    with pytest.raises(ValueError):
        gb.load_s1_gpu_profile(tmp_path)


def test_q38p_adapter_and_cli(tmp_path, capsys):
    visit = {"kind": "P", "evals_summary": {"node_wall_us": 2000, "n_evals": 2, "gap_us": 10},
             "paths": {"dense_mul_mat": {"compute_ms": 0.6, "wall_ms": 0.7, "bytes": 1e8,
                                         "count": 1}}}
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"readbw": {"median_gbs": 250}, "visits": {"plain": [visit]},
                                "summary": {"plain": {"eval_wall_ms": 1.01,
                                                      "recon_pass_3pct": True}}}))
    cap = gb.load_q38p_cpu_profile(path)
    assert cap["peak_dimm_c"] is None
    out = gb.reduce_cpu(cap["profile"], 250, 60.0)
    assert out["valid"] and out["t_sync_barrier_us"] == pytest.approx(100)
    # The receipt has no DIMM temperature, so the CLI must not call it valid.
    assert gb.main(["--q38p-receipt", str(path)]) == 2
    assert "DIMM" in capsys.readouterr().out
    assert gb.main(["--q38p-receipt", str(path), "--allow-missing-thermal"]) == 0
    assert "thermal_not_recorded_offline_replay" in capsys.readouterr().out
    assert gb.main(["--q38p-receipt", str(path), "--allow-missing-thermal",
                    "--peak-dimm-c", "80"]) == 2
    capsys.readouterr()


@pytest.mark.skipif(not all(p.exists() for p in (Q4, Q36, Q38)), reason="host GGUFs absent")
def test_real_ggufs():
    q4, q36, q38 = (gr.load_model_spec(p) for p in (Q4, Q36, Q38))
    assert {"gdn", "sparse_qsa", "hyper_connections", "moe"} == set(q4["motifs"])
    assert {"gdn", "gqa", "moe", "mtp"} == set(q36["motifs"])
    assert {"gdn", "gqa", "dense_ffn", "mtp"} == set(q38["motifs"])
    assert [s["n_layers"] for s in (q4, q36, q38)] == [40, 40, 64]


@pytest.mark.skipif(not (AUDIT.exists() and RES.exists() and Q38P.exists()),
                    reason="host captures absent")
def test_real_captures():
    cap = gb.load_s1_gpu_profile(AUDIT, RES)
    out = gb.reduce_gpu(cap["timing"], cap["families"], cap["resources"], 5000.0)
    assert out["reconciliation_err_pct"] <= 3 and cap["meta"]["resources_matched"] > 0
    for mode in ("plain", "mtp"):
        cpu = gb.load_q38p_cpu_profile(Q38P, mode)
        res = gb.reduce_cpu(cpu["profile"], cpu["read_sum_gbps"], None)
        assert res["reconciliation_err_pct"] <= 3
