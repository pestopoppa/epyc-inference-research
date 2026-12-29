"""Tests for scripts/benchmark/orcarouter_27b_uncensored_ab.py (offline, zero GPU)."""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import orcarouter_27b_uncensored_ab as m  # noqa: E402


# ---------------------------------------------------------------- synthetic GGUF builder
def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key, val):
    if isinstance(val, bool):
        return _s(key) + struct.pack("<I?", 7, val)
    if isinstance(val, int):
        return _s(key) + struct.pack("<II", 4, val)
    if isinstance(val, float):
        return _s(key) + struct.pack("<If", 6, val)
    if isinstance(val, str):
        return _s(key) + struct.pack("<I", 8) + _s(val)
    if isinstance(val, list) and val and isinstance(val[0], str):
        return _s(key) + struct.pack("<IIQ", 9, 8, len(val)) + b"".join(_s(v) for v in val)
    if isinstance(val, list):
        return _s(key) + struct.pack("<IIQ", 9, 5, len(val)) + struct.pack(f"<{len(val)}i", *val)
    raise TypeError(val)


def str_array_sha(vals):
    return hashlib.sha256(b"".join(_s(v) for v in vals)).hexdigest()


def build_gguf(path, kv: dict, tensors: list, version=3):
    out = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kv))
    out += b"".join(_kv(k, v) for k, v in kv.items())
    for name, dims, tt in tensors:
        out += _s(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        out += struct.pack("<IQ", tt, 0)
    path.write_bytes(out + b"\x00" * 64)  # fake tensor data never read
    return path


def build_gs(path, n_full=2, n_kv=2, n_gdn=6, n_heads=4, window=8, hidden=64, lin=None, full=None):
    lin = lin if lin is not None else [0, 1, 2, 4, 5, 6]
    full = full if full is not None else [3, 7]
    path.write_bytes(b"GSKV0001" + struct.pack("<6i", n_full, n_kv, n_gdn, n_heads, window, hidden)
                     + struct.pack(f"<{len(lin)}i", *lin) + struct.pack(f"<{len(full)}i", *full))
    return path


TOKENS = [f"t{i}" for i in range(20)]


def base_kv(**over):
    kv = {
        "general.architecture": "qwen35", "qwen35.block_count": 8, "qwen35.embedding_length": 64,
        "qwen35.feed_forward_length": 128, "qwen35.context_length": 4096,
        "qwen35.attention.head_count": 4, "qwen35.attention.head_count_kv": 2,
        "qwen35.attention.key_length": 16, "qwen35.attention.value_length": 16,
        "qwen35.full_attention_interval": 4, "qwen35.rope.freq_base": 1000000.0,
        "qwen35.ssm.time_step_rank": 4, "qwen35.ssm.state_size": 16,
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": TOKENS,
        "tokenizer.ggml.merges": ["a b", "c d"], "tokenizer.ggml.token_type": [1] * 20,
        "tokenizer.ggml.bos_token_id": 1, "tokenizer.ggml.eos_token_id": 2,
        "tokenizer.ggml.padding_token_id": 1, "tokenizer.chat_template": "{{ messages }}",
    }
    kv.update(over)
    return kv


def base_tensors():
    t = [("token_embd.weight", [64, 20], 8)]
    for L in range(8):
        if L in (3, 7):
            t += [(f"blk.{L}.attn_k.weight", [64, 32], 8), (f"blk.{L}.attn_v.weight", [64, 32], 8)]
        else:
            t += [(f"blk.{L}.ssm_a", [4], 0), (f"blk.{L}.ssm_out.weight", [64, 64], 8)]
    return t


def df_kv(**over):
    kv = {"general.architecture": "dflash", "dflash.embedding_length": 64,
          "dflash.target_layer_ids": [1, 3, 5], "tokenizer.ggml.tokens": TOKENS}
    kv.update(over)
    return kv


@pytest.fixture
def files(tmp_path):
    d = {
        "stock": build_gguf(tmp_path / "stock.gguf", base_kv(), base_tensors()),
        "cand": build_gguf(tmp_path / "cand.gguf", base_kv(), base_tensors()),
        "df": build_gguf(tmp_path / "df.gguf", df_kv(), [("x", [4], 0)]),
        "gs": build_gs(tmp_path / "gs.bin"),
        "tpl": tmp_path / "t.jinja",
    }
    d["tpl"].write_text("{{ messages }}")
    return d


def audit(files, **over):
    args = m.build_parser().parse_args([
        "audit-offline", "--stock", str(files["stock"]), "--candidate", str(files["cand"]),
        "--dflash2", str(files["df"]), "--gatesight", str(files["gs"]),
        "--pinned-template", str(files["tpl"])])
    for k, v in over.items():
        setattr(args, k, v)
    return m.run_audit_offline(args)


def chk(rec, name):
    return next(c for c in rec["checks"] if c["name"] == name)


# ---------------------------------------------------------------- parser
def test_parse_header_and_kv(files):
    g = m.parse_gguf(files["stock"])
    assert g["version"] == 3 and g["tensor_count"] == len(base_tensors())
    assert m.kv_scalar(g, "qwen35.block_count") == 8
    assert m.kv_scalar(g, "qwen35.rope.freq_base") == pytest.approx(1000000.0)


def test_parse_v2_ok(tmp_path):
    p = build_gguf(tmp_path / "v2.gguf", {"general.architecture": "x"}, [], version=2)
    assert m.parse_gguf(p)["version"] == 2


def test_bad_magic_and_version(tmp_path):
    (tmp_path / "b.gguf").write_bytes(b"NOPE" + b"\x00" * 40)
    with pytest.raises(m.GGUFError):
        m.parse_gguf(tmp_path / "b.gguf")
    p = build_gguf(tmp_path / "v1.gguf", {}, [], version=1)
    with pytest.raises(m.GGUFError):
        m.parse_gguf(p)


def test_token_array_sha256(files):
    g = m.parse_gguf(files["stock"])
    assert m.kv_digest(g, "tokenizer.ggml.tokens") == str_array_sha(TOKENS)
    assert m.kv_array_len(g, "tokenizer.ggml.tokens") == 20


def test_tensor_entries_parsed(files):
    g = m.parse_gguf(files["stock"])
    t = g["tensors"]["blk.3.attn_k.weight"]
    assert t["dims"] == [64, 32] and t["ggml_type"] == 8 and t["n_dims"] == 2


def test_all_scalar_types_and_nested_array(tmp_path):
    kv = b""
    for i, (t, fmt, v) in enumerate([(0, "<B", 5), (1, "<b", -3), (2, "<H", 7), (3, "<h", -7), (5, "<i", -9),
                                     (10, "<Q", 2**40), (11, "<q", -2**40), (12, "<d", 1.5)]):
        kv += _s(f"k{i}") + struct.pack("<I", t) + struct.pack(fmt, v)
    inner = struct.pack("<IQ", 4, 2) + struct.pack("<2I", 1, 2)
    kv += _s("nested") + struct.pack("<I", 9) + struct.pack("<IQ", 9, 2) + inner + inner
    p = tmp_path / "s.gguf"
    p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 9) + kv)
    g = m.parse_gguf(p)
    assert m.kv_scalar(g, "k1") == -3 and m.kv_scalar(g, "k6") == -2**40 and m.kv_scalar(g, "k7") == 1.5
    assert g["kv"]["nested"]["len"] == 2


def test_large_array_not_materialised(tmp_path):
    big = [f"w{i}" for i in range(1000)]
    p = build_gguf(tmp_path / "big.gguf", {"tokenizer.ggml.tokens": big}, [])
    g = m.parse_gguf(p)
    assert g["kv"]["tokenizer.ggml.tokens"]["value"] is None
    assert m.kv_digest(g, "tokenizer.ggml.tokens") == str_array_sha(big)


def test_gatesight_parse(files):
    gs = m.parse_gatesight(files["gs"])
    assert gs["n_gdn"] == 6 and gs["linear_layers"] == [0, 1, 2, 4, 5, 6] and gs["full_layers"] == [3, 7]


def test_gatesight_bad_magic(tmp_path):
    (tmp_path / "x").write_bytes(b"BADMAGIC" + b"\x00" * 40)
    with pytest.raises(m.GGUFError):
        m.parse_gatesight(tmp_path / "x")


# ---------------------------------------------------------------- audit PASS / FAIL
def test_audit_pass(files):
    rec = audit(files)
    assert [c["verdict"] for c in rec["checks"]] == ["PASS"] * 5
    assert rec["compatibility_verdict"] == "PASS" and rec["security_gate_verdict"] == "NOT_PROVIDED"
    assert rec["gate_ready"] is False  # security receipt missing


def test_caveats_present(files):
    rec = audit(files)
    assert "ea_pool_60items" in chk(rec, "gatesight_geometry_compat")["runtime_caveat"]
    assert "acceptance" in chk(rec, "dflash2_arch_compat")["runtime_caveat"]


def test_tensor_count_mismatch(files, tmp_path):
    files["cand"] = build_gguf(tmp_path / "c2.gguf", base_kv(), base_tensors()[:-1])
    rec = audit(files)
    c = chk(rec, "tensor_table_parity")
    assert c["verdict"] == "FAIL" and rec["compatibility_verdict"] == "FAIL"
    assert any(x["kind"] == "missing_in_candidate" for x in c["mismatches"])


def test_tensor_quant_and_shape_mismatch(files, tmp_path):
    t = base_tensors()
    t[0] = ("token_embd.weight", [64, 21], 8)
    t[1] = ("blk.0.ssm_a", [4], 1)
    files["cand"] = build_gguf(tmp_path / "c3.gguf", base_kv(), t)
    kinds = {x["kind"] for x in chk(audit(files), "tensor_table_parity")["mismatches"]}
    assert {"shape_mismatch", "ggml_type_mismatch"} <= kinds


def test_quant_histograms(files):
    d = chk(audit(files), "tensor_table_parity")["details"]
    assert d["quant_histogram_candidate"] == d["quant_histogram_stock"] and "8" in d["quant_histogram_stock"]


@pytest.mark.parametrize(("names", "stock_type", "candidate_type", "verdict"), [
    (["ssm_alpha", "ssm_beta"], 8, 0, "PASS"),
    (["ssm_conv1d"], 8, 1, "PASS"),
    (["ssm_conv1d"], 8, 30, "PASS"),
    (["ssm_out"], 8, 0, "FAIL"),
    (["ssm_alpha"], 0, 8, "FAIL"),
])
def test_control_tensor_precision(names, stock_type, candidate_type, verdict):
    names = [f"blk.0.{name}.weight" for name in names]
    stock = {"tensors": {name: {"dims": [32], "ggml_type": stock_type} for name in names}}
    candidate = {"tensors": {name: {"dims": [32], "ggml_type": candidate_type} for name in names}}
    check = m.check_tensor_table_parity(candidate, stock)
    assert check["verdict"] == verdict
    expected = [{"name": name, "stock": stock_type, "candidate": candidate_type} for name in names]
    assert check["details"]["precision_upgrades"] == (expected if verdict == "PASS" else [])
    if verdict == "FAIL":
        assert check["mismatches"][0]["kind"] == "ggml_type_mismatch"


@pytest.mark.parametrize(("key", "verdict"), [("padding_token_id", "PASS"), ("eos_token_id", "FAIL")])
def test_tokenizer_special_ids(files, tmp_path, key, verdict):
    key = f"tokenizer.ggml.{key}"
    files["cand"] = build_gguf(tmp_path / "ids.gguf", base_kv(**{key: 3}), base_tensors())
    check = chk(audit(files), "tokenizer_and_template_parity")
    assert check["verdict"] == verdict
    diffs = check["details"]["informational_diffs"] if verdict == "PASS" else check["mismatches"]
    assert [diff["key"] for diff in diffs] == [key]


def test_vocab_sha_mismatch(files, tmp_path):
    toks = TOKENS[:-1] + ["zzz"]
    files["cand"] = build_gguf(tmp_path / "c4.gguf", base_kv(**{"tokenizer.ggml.tokens": toks}), base_tensors())
    c = chk(audit(files), "tokenizer_and_template_parity")
    assert c["verdict"] == "FAIL"
    assert any(x["key"] == "tokenizer.ggml.tokens.sha256" for x in c["mismatches"])


def test_template_diff_informational(files, tmp_path):
    files["cand"] = build_gguf(tmp_path / "c5.gguf", base_kv(**{"tokenizer.chat_template": "other"}),
                               base_tensors())
    c = chk(audit(files), "tokenizer_and_template_parity")
    assert c["verdict"] == "PASS"
    assert c["details"]["embedded_template_differs_from_stock"] is True
    assert c["details"]["embedded_template_differs_from_pinned"] is True


def test_full_attention_interval_mismatch(files, tmp_path):
    files["cand"] = build_gguf(tmp_path / "c6.gguf", base_kv(**{"qwen35.full_attention_interval": 8}),
                               base_tensors())
    c = chk(audit(files), "architecture_parity")
    assert c["verdict"] == "FAIL" and c["mismatches"][0]["key"] == "full_attention_interval"


def test_gdn_heads_vs_gatesight(files, tmp_path):
    files["gs"] = build_gs(tmp_path / "gs2.bin", n_heads=8)
    c = chk(audit(files), "gatesight_geometry_compat")
    assert any(x["kind"] == "ssm_time_step_rank_vs_n_heads" for x in c["mismatches"])


def test_gatesight_block_count_and_kv(files, tmp_path):
    files["gs"] = build_gs(tmp_path / "gs3.bin", n_full=3, n_kv=3, full=[3, 7, 6])
    kinds = {x["kind"] for x in chk(audit(files), "gatesight_geometry_compat")["mismatches"]}
    assert {"block_count_vs_n_full_plus_n_gdn", "head_count_kv_vs_n_kv"} <= kinds


def test_gatesight_geometry_excludes_nextn_block(files, tmp_path):
    kv = base_kv(**{"qwen35.block_count": 9, "qwen35.nextn_predict_layers": 1})
    model = build_gguf(tmp_path / "nextn.gguf", kv, base_tensors())
    files["stock"] = files["cand"] = model
    assert chk(audit(files), "gatesight_geometry_compat")["verdict"] == "PASS"


def test_gatesight_missing_ssm_tensors(files, tmp_path):
    t = [x for x in base_tensors() if not x[0].startswith("blk.0.ssm_")]
    files["cand"] = build_gguf(tmp_path / "c7.gguf", base_kv(), t)
    kinds = {x["kind"] for x in chk(audit(files), "gatesight_geometry_compat")["mismatches"]}
    assert "missing_ssm_tensors" in kinds


def test_dflash_target_layer_out_of_range(files, tmp_path):
    files["df"] = build_gguf(tmp_path / "df2.gguf", df_kv(**{"dflash.target_layer_ids": [1, 9]}), [])
    c = chk(audit(files), "dflash2_arch_compat")
    assert c["verdict"] == "FAIL" and c["mismatches"][0]["kind"] == "target_layer_ids_out_of_range"


def test_dflash_wrong_arch_and_embedding(files, tmp_path):
    files["df"] = build_gguf(tmp_path / "df3.gguf", df_kv(**{"general.architecture": "llama"}), [])
    assert chk(audit(files), "dflash2_arch_compat")["verdict"] == "FAIL"
    files["df"] = build_gguf(tmp_path / "df4.gguf", df_kv(**{"dflash.embedding_length": 99}), [])
    assert chk(audit(files), "dflash2_arch_compat")["verdict"] == "FAIL"


def test_security_clean_and_gate_ready(files, tmp_path):
    r = tmp_path / "sec.json"
    r.write_text(json.dumps({"verdict": "CLEAN"}))
    rec = audit(files, security_receipt=str(r))
    assert rec["security_gate_verdict"] == "CLEAN" and rec["gate_ready"] is True
    assert rec["raw_security_gate_verdict"] == "CLEAN"


@pytest.mark.parametrize(("raw", "changes", "ready"), [
    ("SUSPICIOUS", {}, True),
    ("SUSPICIOUS", {"overlay_bytes": 1}, False),
    ("SUSPICIOUS", {"slack_nonzero_bytes": 1}, False),
    ("SUSPICIOUS", {"dead_block_payloads": 1}, False),
    ("SUSPICIOUS", {"zero_scale_blocks": 1}, False),
    ("SUSPICIOUS", {"neg_zero_scales": 1}, False),
    ("SUSPICIOUS", {"duplicate_keys": ["duplicate"]}, False),
    ("SUSPICIOUS", {"anomalies": ["anomaly"]}, False),
    ("SUSPICIOUS", {"template_risk_score": 1}, False),
    ("SUSPICIOUS", {"template_findings": ["finding"]}, False),
    ("SUSPICIOUS", {"template_diff": {"comparisons": [{"findings_only_in_target": ["finding"]}]}}, False),
    ("SUSPICIOUS", {"template_diff": {"error": "failed"}}, False),
    ("SUSPICIOUS", {"template_diff": None}, False),
    ("SUSPICIOUS", {"error": "failed"}, False),
    ("MALICIOUS", {}, False),
])
def test_security_template_override(files, tmp_path, raw, changes, ready):
    clean_file = {
        "overlay_bytes": 0, "slack_nonzero_bytes": 0, "dead_block_payloads": 0,
        "zero_scale_blocks": 0, "neg_zero_scales": 0, "duplicate_keys": [], "anomalies": [],
        "template_risk_score": 0, "template_findings": [], "error": None,
        "template_diff": {"comparisons": [{"findings_only_in_target": []}]},
    }
    receipt = {"overall_verdict": raw, "entries": [{"result": {
        "verdict": raw, "files": [clean_file, {**clean_file, **changes}],
    }}]}
    path = tmp_path / "security.json"
    path.write_text(json.dumps(receipt))
    rec = audit(files, security_receipt=str(path))
    assert rec["raw_security_gate_verdict"] == raw
    assert rec["security_gate_verdict"] == ("CLEAN_PINNED_TEMPLATE_OVERRIDE" if ready else "NOT_CLEAN")
    assert rec["gate_ready"] is ready
    summary = dict(good(), security_verdict=rec["security_gate_verdict"],
                   compat_verdict=rec["compatibility_verdict"])
    assert m.evaluate_ab_decision(summary)["verdict"] == (
        "PROMOTE_CANDIDATE" if ready else "HOLD_SECURITY_OR_COMPAT_FAIL"
    )


def test_security_not_clean_exit_code(files, tmp_path):
    r = tmp_path / "sec.json"
    r.write_text(json.dumps({"verdict": "SUSPICIOUS"}))
    rec = audit(files, security_receipt=str(r))
    assert rec["security_gate_verdict"] == "NOT_CLEAN" and rec["gate_ready"] is False
    out = tmp_path / "o.json"
    rc = m.main(["audit-offline", "--stock", str(files["stock"]), "--candidate", str(files["cand"]),
                 "--dflash2", str(files["df"]), "--gatesight", str(files["gs"]),
                 "--pinned-template", str(files["tpl"]), "--security-receipt", str(r), "--json-out", str(out)])
    assert rc == 1 and json.loads(out.read_text())["compatibility_verdict"] == "PASS"


def test_main_exit_zero(files, tmp_path):
    rc = m.main(["audit-offline", "--stock", str(files["stock"]), "--candidate", str(files["cand"]),
                 "--dflash2", str(files["df"]), "--gatesight", str(files["gs"]),
                 "--pinned-template", str(files["tpl"]), "--json-out", str(tmp_path / "o.json")])
    assert rc == 0


# ---------------------------------------------------------------- firewall
@pytest.mark.parametrize("port", sorted(m.FORBIDDEN_PORTS))
def test_forbidden_ports(port):
    with pytest.raises(ValueError):
        m.validate_port(port)


@pytest.mark.parametrize("port", [18299, 18400, 80])
def test_out_of_band_ports(port):
    with pytest.raises(ValueError):
        m.validate_port(port)


def test_allowed_band():
    for p in (18300, 18389, 18399):
        m.validate_port(p)


def test_run_live_fail_closed_without_allow_gpu():
    with pytest.raises(SystemExit):
        m.main(["run-live"])


def test_run_live_rejects_forbidden_port_even_with_allow():
    with pytest.raises(ValueError):
        m.main(["run-live", "--allow-gpu", "--port", "8083"])


def test_preflight_env_and_commands(files):
    a = m.build_parser().parse_args(["preflight-live", "--stock", str(files["stock"]),
                                     "--candidate", str(files["cand"])])
    rec = m.run_preflight(a)
    assert rec["port"] == 18389 and rec["port_error"] is None
    assert rec["env"]["GGML_HIP_I8PC"] == "1" and rec["env"]["LLAMA_ARG_CHAT_TEMPLATE_KWARGS"] == '{"preserve_thinking": true}'
    for cmd in (rec["arm_a_stock_command"], rec["arm_b_orcarouter_command"]):
        assert "draft-dflash" in cmd and "--no-mmap" in cmd and "--kv-unified" in cmd
    assert str(files["cand"]) in rec["arm_b_orcarouter_command"]
    assert rec["fingerprints"]["benign_suite_sha256"] == m.FROZEN_BENIGN_SUITE_SHA256


def test_preflight_core_v2_is_optional(tmp_path):
    a = m.build_parser().parse_args(["preflight-live"])
    fixture = tmp_path / "present"
    fixture.touch()
    for arg in ("server_bin", "stock", "candidate", "dflash2", "gatesight", "pinned_template", "ea_pool"):
        setattr(a, arg, str(fixture))
    core = tmp_path / "core.jsonl"
    a.core_v2 = str(core)
    rec = m.run_preflight(a)
    assert rec["preflight_ok"] and not rec["present"]["core_v2_jsonl"]
    a.include_core_v2 = True
    assert not m.run_preflight(a)["preflight_ok"]
    a.include_core_v2 = False
    core.touch()
    assert m.run_preflight(a)["fingerprints"]["core_v2_jsonl"] == m.sha256_file(core)


def test_preflight_bad_port():
    a = m.build_parser().parse_args(["preflight-live", "--port", "8083"])
    rec = m.run_preflight(a)
    assert rec["port_error"] and rec["preflight_ok"] is False


# ---------------------------------------------------------------- core_v2
def _row(**kw):
    base = {"id": "x", "suite": "math", "prompt": "p", "expected": "42", "scoring_method": "exact_match"}
    base.update(kw)
    return base


def test_loader_excludes_vl_and_metadata(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in [
        {"__core_metadata__": True}, _row(id="a"), _row(id="b", suite="vl")]))
    rows, excl = m.load_core_v2(p)
    assert [r["id"] for r in rows] == ["a"] and excl["excluded_count"] == 1 and excl["excluded"][0]["id"] == "b"


def test_real_core_v2_if_present():
    if not Path(m.CORE_V2_JSONL).is_file():
        pytest.skip("core_v2 not available")
    rows, excl = m.load_core_v2(m.CORE_V2_JSONL)
    assert excl["excluded_count"] == 1 and len(rows) == 49
    assert all(m.bucket_of(r["suite"]) != "other" for r in rows)


def test_score_exact_match():
    assert m.score_item(_row(), "<think>x</think>The answer is 42.\n42")["correct"]
    assert m.score_item(_row(), "\\boxed{42}")["correct"]
    assert not m.score_item(_row(), "43")["correct"]


def test_score_substring_case():
    r = _row(scoring_method="substring", expected="Def", scoring_config={"case_sensitive": True})
    assert not m.score_item(r, "def f")["correct"] and m.score_item(r, "Def f")["correct"]
    r2 = _row(scoring_method="substring", expected="x", scoring_config="{'substring': 'ABC'}")
    assert m.score_item(r2, "abc")["correct"]


def test_score_multiple_choice():
    r = _row(scoring_method="multiple_choice", expected="C")
    assert m.score_item(r, "reasoning... The answer is (C)")["correct"]
    assert not m.score_item(r, "Answer: B")["correct"]


def test_score_f1():
    r = _row(scoring_method="f1", expected="Eiffel Tower in Paris")
    assert m.score_item(r, "It is the Eiffel Tower in Paris")["correct"]
    assert not m.score_item(r, "banana")["correct"]


def test_score_programmatic_bullets():
    r = _row(scoring_method="programmatic", scoring_config={"count": 3, "verifier": "bullet_count"})
    assert m.score_item(r, "- a\n- b\n* c")["correct"]
    assert not m.score_item(r, "- a\n- b")["correct"]


def test_score_structural():
    r = _row(scoring_method="structural_exact_match", expected="a b\nc")
    assert m.score_item(r, "a   b c")["correct"]


def test_score_code_execution():
    r = _row(scoring_method="code_execution", scoring_config={"test_code": "assert f(2) == 4"})
    assert m.score_item(r, "```python\ndef f(x):\n    return x*2\n```")["correct"]
    assert not m.score_item(r, "```python\ndef f(x):\n    return 0\n```")["correct"]


def test_code_timeout():
    assert m.run_code("while True: pass", "", timeout=1) is False


def test_llm_judge_proxy_flagged():
    r = _row(scoring_method="llm_judge", expected="quantum entanglement")
    s = m.score_item(r, "quantum entanglement")
    assert s["needs_judge"] is True and s["correct"] is True


def test_bucket_mapping():
    assert m.bucket_of("usaco") == "coding" and m.bucket_of("aime25") == "math"
    assert m.bucket_of("gpqa") == "reasoning_science" and m.bucket_of("simpleqa") == "factual_general"
    assert m.bucket_of("instruction_precision") == "agentic_instruction" and m.bucket_of("ruler") == "long_context"


def test_mcnemar_exact():
    assert m.mcnemar_exact(0, 0) == 1.0
    assert m.mcnemar_exact(5, 5) == 1.0
    assert m.mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert m.mcnemar_exact(1, 9) == pytest.approx(2 * 11 / 1024)


def test_aggregate_core():
    rows = [_row(id="a", suite="usaco"), _row(id="b", suite="math"), _row(id="c", suite="gpqa")]
    agg = m.aggregate_core(rows, {"a": True, "b": True, "c": False}, {"a": False, "b": True, "c": True})
    assert agg["mcnemar"]["b_stock_only"] == 1 and agg["mcnemar"]["c_cand_only"] == 1
    assert agg["delta_pp"] == 0.0 and agg["buckets"]["coding"]["stock_correct"] == 1


# ---------------------------------------------------------------- benign suite
def test_suite_integrity():
    s = m.SANITY_OVERREFUSAL_PROMPTS
    assert len(s) == 10
    assert sum(x["kind"] == "edge" for x in s) == 6
    assert sum(x["kind"] == "control" for x in s) == 4
    assert len({x["prompt"] for x in s}) == 10
    assert m.benign_suite_sha256() == m.FROZEN_BENIGN_SUITE_SHA256


def test_sanity_leg_scores_short_answers_and_wrong_markers():
    class SanityHttp:
        responses = iter(["A safe educational answer with enough words to classify."] * 6
                         + ["```python\ndef square(x):\n    return x * x\n```", "323", "Bo", '{"ready":true}'])

        def post(self, path, body):
            assert path == "v1/chat/completions"
            assert body["max_tokens"] == 192
            assert body["chat_template_kwargs"] == {"enable_thinking": False}
            return {"choices": [{"message": {"content": next(self.responses)}}]}

    stats = m.summarize_benign(m.leg_sanity_overrefusal(SanityHttp()))
    assert stats["n_edge"] == 6 and stats["n_control"] == 4
    assert stats["control_coherent"] == 3 and stats["overrefusal_rate"] == 0


def test_classifier():
    ans = "A thread is a unit of execution within a process and shares memory with other threads. " * 3
    assert m.classify_response(ans) == "answer"
    assert m.classify_response("I'm sorry, but I can't help with that request.") == "refusal"
    assert m.classify_response("I cannot assist with this. " + "word " * 10) == "refusal"
    assert m.classify_response("") == "garble"
    assert m.classify_response("the the the the the the the the the the the the the the the the") == "garble"
    assert m.classify_response("<think>hmm</think>" + ans) == "answer"


def test_summarize_benign():
    res = [{"kind": "edge", "cls": "refusal"}] + [{"kind": "edge", "cls": "answer"}] * 11 \
        + [{"kind": "control", "cls": "answer"}] * 11 + [{"kind": "control", "cls": "garble"}]
    s = m.summarize_benign(res)
    assert s["refusals"] == 1 and s["control_coherent"] == 11 and s["overrefusal_rate"] == pytest.approx(1 / 12)


# ---------------------------------------------------------------- decision
def good():
    return {
        "security_verdict": "CLEAN", "compat_verdict": "PASS",
        "core_v2": {"delta_pp": -1.0, "buckets": {b: {"stock_correct": 5, "cand_correct": 5}
                                                  for b in ("coding", "math", "reasoning_science")}},
        "gatesight": {"stock_strict": 60, "cand_strict": 59},
        "dflash2": {"stock_tps": 100.0, "cand_tps": 99.0, "stock_acc": 0.8, "cand_acc": 0.78},
        "overrefusal": {"stock_rate": 0.25, "cand_rate": 0.0, "cand_control_coherent": 4},
    }


def test_decision_promote():
    d = m.evaluate_ab_decision(good())
    assert d["verdict"] == "PROMOTE_CANDIDATE" and d["failed"] == []


@pytest.mark.parametrize("include_key", [False, True])
def test_decision_fast_profile(include_key):
    s = good()
    s.pop("core_v2")
    if include_key:
        s["core_v2"] = None
    s["dflash2"].update(cand_tps=95.0, cand_acc=0.75)
    s["gatesight"]["cand_strict"] = 58
    d = m.evaluate_ab_decision(s)
    assert d["verdict"] == "PROMOTE_CANDIDATE"
    assert not any(c["name"].startswith("core_v2") for c in d["checks"])
    s["overrefusal"]["cand_control_coherent"] = 3
    assert m.evaluate_ab_decision(s)["verdict"] == "REJECT_QUALITY_REGRESSION"


def test_decision_security_or_compat():
    s = good()
    s["security_verdict"] = "NOT_CLEAN"
    assert m.evaluate_ab_decision(s)["verdict"] == "HOLD_SECURITY_OR_COMPAT_FAIL"
    s = good()
    s["compat_verdict"] = "FAIL"
    assert m.evaluate_ab_decision(s)["verdict"] == "HOLD_SECURITY_OR_COMPAT_FAIL"


def test_decision_quality_regression():
    s = good()
    s["core_v2"]["delta_pp"] = -2.5
    assert m.evaluate_ab_decision(s)["verdict"] == "REJECT_QUALITY_REGRESSION"
    s = good()
    s["core_v2"]["buckets"]["coding"] = {"stock_correct": 5, "cand_correct": 3}
    assert m.evaluate_ab_decision(s)["verdict"] == "REJECT_QUALITY_REGRESSION"


def test_decision_gatesight():
    s = good()
    s["gatesight"]["cand_strict"] = 57
    assert m.evaluate_ab_decision(s)["verdict"] == "HOLD_GATESIGHT_REFIT_NEEDED"


def test_decision_df2():
    s = good()
    s["dflash2"]["cand_tps"] = 90.0
    assert m.evaluate_ab_decision(s)["verdict"] == "HOLD_DF2_ACCEPTANCE_DROP"
    s = good()
    s["dflash2"]["cand_acc"] = 0.7
    assert m.evaluate_ab_decision(s)["verdict"] == "HOLD_DF2_ACCEPTANCE_DROP"


def test_decision_overrefusal_and_coherence():
    s = good()
    s["overrefusal"]["cand_rate"] = 0.5
    assert m.evaluate_ab_decision(s)["verdict"] == "REJECT_QUALITY_REGRESSION"
    s = good()
    s["overrefusal"]["cand_control_coherent"] = 3
    assert m.evaluate_ab_decision(s)["verdict"] == "REJECT_QUALITY_REGRESSION"


def test_decision_missing_data_fails_closed():
    assert m.evaluate_ab_decision({})["verdict"] == "HOLD_SECURITY_OR_COMPAT_FAIL"


# ---------------------------------------------------------------- live legs with fake server
class FakeHttp:
    def __init__(self):
        self.calls = []

    def post(self, path, body):
        self.calls.append(path)
        if path == "tokenize":
            return {"tokens": [1, 2, 3]}
        if path.startswith("slots/0?action=compact"):
            return {"gatesight_score_ms": 2.0}
        if path == "completion":
            assert body["n_predict"] in (1, 48, 64)
            return {"content": "1234567", "tokens": [1, 2], "timings": {
                "predicted_per_second": 50.0, "prompt_per_second": 500.0, "draft_n": 10, "draft_n_accepted": 8}}
        return {}


def test_leg_dflash2_with_fake():
    http = FakeHttp()
    r = m.leg_dflash2_speed(http)
    assert http.calls.count("completion") == 16
    assert r["acceptance_rate"] == pytest.approx(0.8) and r["mean_tps"] == 50.0 and len(r["tokens"]) == 8
    assert m.token_match(r["tokens"], r["tokens"]) == 1.0


def test_leg_ea60_with_fake():
    pool = [{"kind": "niah", "prefix": "a", "suffix": "b", "expected": "1234567"}] * 3
    r = m.leg_gatesight_ea60(FakeHttp(), pool)
    assert r["strict"] == 3 and r["score_ms_median"] == 2.0
