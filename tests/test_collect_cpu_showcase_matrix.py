"""Tests for scripts/benchmark/collect_cpu_showcase_matrix.py."""

from __future__ import annotations

import copy
import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "collect_cpu_showcase_matrix.py"
_spec = importlib.util.spec_from_file_location("collect_cpu_showcase_matrix", SCRIPT)
m = importlib.util.module_from_spec(_spec)
sys.modules["collect_cpu_showcase_matrix"] = m
_spec.loader.exec_module(m)

REAL_CATALOG = m.CATALOG_PATH
needs_catalog = pytest.mark.skipif(not REAL_CATALOG.exists(), reason="real catalog.json absent")


def word_count(text: str) -> int:
    return len(text.split())


def full_receipt(spec, tier="48t", base=10.0):
    cells = {}
    for np_, label, depth in spec.grid:
        v = base + np_ * 3 + depth / 65536
        if np_ == 1:
            cells[m.cell_key(np_, label)] = {
                "np": 1, "value": v, "decode_tps": v, "pp_tps": 400.0 - depth / 1024,
                "prompt_n": depth, "cache_n": 0}
        else:
            cells[m.cell_key(np_, label)] = {
                "np": np_, "value": v * 1.5, "steady_sum_tps": v * 1.5,
                "overlap_s": 4.0, "overlap_toks": 300}
    return {"card_id": spec.card_id, "tier": tier, "receipt_id": "TEST-RECEIPT", "cells": cells}


def load_card(card_id):
    cat = json.loads(REAL_CATALOG.read_text())
    return cat, next(c for c in cat["scoreboard"] if c["id"] == card_id)


# ----------------------------------------------------------------- registry
def test_registry_grids():
    assert set(m.MODELS) == {"cpu-qwen36-35b-a3b", "cpu-qwen38-flash-next",
                             "cpu-qwen3-vl-30b", "cpu-deepseek-v41-flash"}
    assert len(m.MODELS["cpu-qwen36-35b-a3b"].grid) == 16
    for k in ("cpu-qwen38-flash-next", "cpu-qwen3-vl-30b", "cpu-deepseek-v41-flash"):
        assert len(m.MODELS[k].grid) == 12
    assert [d for _, d in m.DEPTHS] == [1024, 32768, 65536, 131072]
    assert m.MODELS["cpu-qwen3-vl-30b"].preview_show_np4 is False
    assert m.MODELS["cpu-qwen36-35b-a3b"].is_gdn and not m.MODELS["cpu-qwen3-vl-30b"].is_gdn


def test_server_cmd_placement():
    cmd = m.build_server_cmd(m.MODELS["cpu-qwen36-35b-a3b"], "48t", 9000)
    assert cmd[:6] == ["taskset", "-c", "48-95", "numactl", "--cpunodebind=2,3", "--interleave=2,3"]
    assert cmd[cmd.index("-t") + 1] == "48"
    assert "--checkpoint-after-gen" in cmd and cmd[cmd.index("-np") + 1] == "8"
    ds = m.build_server_cmd(m.MODELS["cpu-deepseek-v41-flash"], "48t", 9000)
    assert "--interleave=1,2,3" in ds and "--cpunodebind=2,3" in ds
    full = m.build_server_cmd(m.MODELS["cpu-qwen3-vl-30b"], "96t", 9000)
    assert "--interleave=all" in full and full[full.index("-t") + 1] == "96"


# ----------------------------------------------------------------- env
def test_env_sanitization():
    base = {"LD_LIBRARY_PATH": "/opt/rocm/lib", "LLAMA_ARG_THREADS": "7",
            "LLAMA_ARG_CTX_SIZE": "1", "PATH": "/usr/bin", "HOME": "/h"}
    env = m.canonical_cpu_env(base, m.MODELS["cpu-deepseek-v41-flash"].extra_env)
    assert not any(k.startswith("LLAMA_ARG_") for k in env)
    assert env["LD_LIBRARY_PATH"] == "/usr/lib/llvm-20/lib"
    assert env["HIP_VISIBLE_DEVICES"] == "-1" and env["GGML_IQK"] == "1"
    assert env["GGML_NOHUGEPAGE_PROCESS"] == "1"
    assert (env["OMP_PROC_BIND"], env["OMP_PLACES"], env["OMP_WAIT_POLICY"]) == ("close", "cores", "active")
    assert env["LLAMA_DSV41_ZERO_CONCAT"] == "0" and env["GGML_IQK_MXFP4"] == "1"
    assert env["PATH"] == "/usr/bin"
    assert base["LD_LIBRARY_PATH"] == "/opt/rocm/lib"  # not mutated


# ----------------------------------------------------------------- prefix chains
def test_monotonic_prefix_chain_calibration():
    depths = [50, 400, 900, 2000]
    for slot in range(4):
        chain = m.PrefixChain(slot)
        ks = m.calibrate_chain(chain, depths, word_count)
        assert ks == sorted(ks)
        bodies = [chain.prefix(k) for k in ks]
        assert m.is_prefix_chain(bodies)
        for d, k, b in zip(depths, ks, bodies):
            assert word_count(b) <= d < word_count(chain.prefix(k + 1))  # exact max fit


def test_slots_are_distinct_and_deterministic():
    a0, a0b, a1 = m.PrefixChain(0).prefix(20), m.PrefixChain(0).prefix(20), m.PrefixChain(1).prefix(20)
    assert a0 == a0b and a0 != a1 and not a1.startswith(a0[:30])


def test_is_prefix_chain_rejects_non_prefix():
    assert not m.is_prefix_chain(["abc", "abd", "abdef"])
    assert not m.is_prefix_chain(["abc", "abc"])


# ----------------------------------------------------------------- SSE & overlap
def test_parse_sse_events():
    lines = [
        (1.0, b'data: {"content": "a", "tokens": [1]}\n'),
        (1.0, b"\n"),
        (1.1, b'data: {"content": "bc", "tokens": [2, 3]}\n'),
        (1.2, 'data: {"content": "", "stop": true, "timings": {"cache_n": 5, "predicted_per_second": 9.5}}'),
    ]
    ev, tm = m.parse_sse_events(lines)
    assert ev == [(1.0, 1), (1.1, 2)]
    assert tm["cache_n"] == 5


def test_overlap_math():
    s1 = [(0.0 + 0.1 * i, 1) for i in range(51)]   # 0.0 .. 5.0
    s2 = [(1.0 + 0.1 * i, 1) for i in range(51)]   # 1.0 .. 6.0
    st = m.compute_overlap([s1, s2])
    assert st["overlap_s"] == pytest.approx(4.0)
    # tokens in (1.0, 5.0]: s1 -> 40, s2 -> 40
    assert st["overlap_toks"] == 80
    assert st["steady_sum_tps"] == pytest.approx(20.0)
    assert not m.overlap_gate_ok(st)  # 80 < 100


def test_overlap_degenerate():
    assert m.compute_overlap([[(0, 1)], []])["overlap_toks"] == 0
    assert m.compute_overlap([[(0, 1), (1, 1)], [(2, 1), (3, 1)]])["steady_sum_tps"] == 0.0


def test_retry_triggers_with_double_npredict():
    calls = []

    def fire(n):
        calls.append(n)
        return ({"overlap_s": 1.5, "overlap_toks": 60} if len(calls) == 1
                else {"overlap_s": 3.0, "overlap_toks": 150})

    stats, used = m.run_conc_with_retry(fire, 128)
    assert calls == [128, 256] and used == 256
    assert stats["attempts"] == 2 and stats["first_attempt"]["overlap_s"] == 1.5


def test_no_retry_when_gate_passes():
    calls = []
    stats, used = m.run_conc_with_retry(lambda n: calls.append(n) or {"overlap_s": 2.0, "overlap_toks": 100}, 128)
    assert calls == [128] and used == 128 and stats["attempts"] == 1


def test_cache_warning():
    assert m.cache_warning(1024, [0, 0], True) is None
    assert m.cache_warning(32768, [32000, 31000], True) is None
    w = m.cache_warning(65536, [1000, 65000], True)
    assert w and "GDN" in w


# ----------------------------------------------------------------- contention
def test_contention_detection():
    assert m.is_contending_server(["numactl", "--interleave=all", "llama-server"])
    assert m.is_contending_server(["/x/llama-server", "-m", "a"], "7f0 interleave:0-3 file=x")
    assert not m.is_contending_server(["/x/llama-server"], "7f0 interleave:2-3")
    assert not m.is_contending_server(["python", "--interleave=all"])


def test_contention_guard_exit_and_wait():
    with pytest.raises(SystemExit):
        m.contention_guard(False, finder=lambda: [(1, "llama-server --interleave=all")])
    seq = [[(1, "x")], [(1, "x")], []]
    sleeps, logs = [], []
    m.contention_guard(True, finder=lambda: seq.pop(0), sleep=sleeps.append, log=logs.append)
    assert sleeps == [30.0, 30.0] and len(logs) == 2


# ----------------------------------------------------------------- validation
@pytest.mark.parametrize("card_id", list(m.MODELS))
def test_full_receipt_validates(card_id):
    spec = m.MODELS[card_id]
    m.validate_receipt_complete(full_receipt(spec), spec)


@pytest.mark.parametrize("label", ["d64k", "d128k"])
def test_rejects_missing_depth(label):
    spec = m.MODELS["cpu-qwen38-flash-next"]
    r = full_receipt(spec)
    for np_ in spec.np_list:
        del r["cells"][m.cell_key(np_, label)]
    with pytest.raises(m.ReceiptIncompleteError, match=label):
        m.validate_receipt_complete(r, spec)


def test_rejects_short_overlap_and_zero_values():
    spec = m.MODELS["cpu-qwen36-35b-a3b"]
    r = full_receipt(spec)
    r["cells"]["np8@d32k"]["overlap_s"] = 1.9
    with pytest.raises(m.ReceiptIncompleteError, match="np8@d32k: overlap_s"):
        m.validate_receipt_complete(r, spec)
    r = full_receipt(spec)
    r["cells"]["np4@Short"]["overlap_toks"] = 99
    with pytest.raises(m.ReceiptIncompleteError, match="overlap_toks"):
        m.validate_receipt_complete(r, spec)
    r = full_receipt(spec)
    r["cells"]["np1@d128k"]["pp_tps"] = 0
    with pytest.raises(m.ReceiptIncompleteError, match="pp_tps"):
        m.validate_receipt_complete(r, spec)
    r = full_receipt(spec)
    r["cells"]["np2@d64k"]["value"] = True
    with pytest.raises(m.ReceiptIncompleteError):
        m.validate_receipt_complete(r, spec)


def test_rejects_wrong_card():
    spec = m.MODELS["cpu-qwen36-35b-a3b"]
    r = full_receipt(m.MODELS["cpu-qwen3-vl-30b"])
    with pytest.raises(m.ReceiptIncompleteError, match="card_id"):
        m.validate_receipt_complete(r, spec)


# ----------------------------------------------------------------- catalog patch
@needs_catalog
@pytest.mark.parametrize("card_id", list(m.MODELS))
def test_card_patch_against_real_catalog(card_id):
    spec = m.MODELS[card_id]
    cat, card = load_card(card_id)
    before = copy.deepcopy(card)
    r = full_receipt(spec)
    patched = m.build_catalog_card_patch(card, r, spec)
    assert card == before  # pure
    assert set(before) <= set(patched)
    assert set(patched) - set(before) <= {"preview_pp", "preview_np1", "preview_np4"}
    mx = patched["ctx_np_matrix"]
    assert set(mx) == set(before["ctx_np_matrix"])  # schema keys unchanged
    assert mx["columns"] == ["Short", "d32k", "d64k", "d128k"]
    assert mx["row_axis"] == "Concurrency (np)" and mx["col_axis"] == "Active Context Depth"
    assert [row["row"] for row in mx["rows"]][0] == "np=1 (single)"
    assert len(mx["rows"]) == len(spec.np_list)
    for row in mx["rows"]:
        assert len(row["cells"]) == 4
        for c in row["cells"]:
            assert set(c) == {"value", "num", "sub"} and c["num"] > 0
    # prior 96T / NUMA depth_points preserved verbatim
    for dp in before["depth_points"]:
        assert dp in patched["depth_points"]
    assert any(dp["label"].startswith(m.DEPTH_POINT_PREFIX) for dp in patched["depth_points"])
    assert patched["notes"].startswith(before["notes"])
    p1 = r["cells"]["np1@d32k"]
    assert patched["preview_np1"] == f"{p1['value']:,.1f} t/s"
    assert patched["preview_pp"] == f"{p1['pp_tps']:,.0f} t/s"
    if spec.preview_show_np4:
        assert patched["preview_np4"] == f"{r['cells']['np4@d32k']['value']:,.1f} t/s"
    else:
        assert patched["preview_np4"] == "—"


@needs_catalog
def test_card_patch_idempotent_and_matches_gpu_layout():
    spec = m.MODELS["cpu-qwen36-35b-a3b"]
    cat, card = load_card(spec.card_id)
    once = m.build_catalog_card_patch(card, full_receipt(spec), spec)
    twice = m.build_catalog_card_patch(once, full_receipt(spec, base=20.0), spec)
    gen = [d for d in twice["depth_points"] if d["label"].startswith(m.DEPTH_POINT_PREFIX)]
    assert len(gen) == len(spec.np_list)
    assert twice["notes"].count(m.NOTES_MARKER) == 1
    gpu = next(c for c in cat["scoreboard"] if c["id"] == "gpu-qwen36-35b-a3b")
    g, c = gpu["ctx_np_matrix"], twice["ctx_np_matrix"]
    assert (g["row_axis"], g["col_axis"], g["columns"]) == (c["row_axis"], c["col_axis"], c["columns"])
    assert g["rows"][0]["row"] == c["rows"][0]["row"]


@needs_catalog
def test_card_patch_refuses_partial():
    spec = m.MODELS["cpu-deepseek-v41-flash"]
    _, card = load_card(spec.card_id)
    r = full_receipt(spec)
    del r["cells"]["np4@d128k"]
    with pytest.raises(m.ReceiptIncompleteError):
        m.build_catalog_card_patch(card, r, spec)


@needs_catalog
def test_sync_catalog_writes_both_and_preserves_format(tmp_path):
    src = tmp_path / "catalog.json"
    mirror = tmp_path / "mirror" / "catalog.json"
    src.write_text(REAL_CATALOG.read_text())
    receipts = {k: full_receipt(m.MODELS[k]) for k in ("cpu-qwen3-vl-30b", "cpu-qwen38-flash-next")}
    now = dt.datetime(2026, 12, 3, 12, 0, tzinfo=dt.timezone.utc)
    m.sync_catalog(receipts, src, mirror, now=now)
    text = src.read_text()
    assert text == mirror.read_text()
    cat = json.loads(text)
    assert m.dump_catalog(cat) == text and cat["schema"] == "amd-ai-lab.catalog.v2"
    assert cat["generated_at"] == "2026-12-03T12:00:00+00:00"
    orig = json.loads(REAL_CATALOG.read_text())
    for a, b in zip(orig["scoreboard"], cat["scoreboard"]):
        if a["id"] not in receipts:
            assert a == b
    assert orig["records"] == cat["records"]


def test_dry_run_cli(capsys, tmp_path):
    assert m.main(["--model", "all", "--dry-run", "--receipt-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.count("llama-server") == 4 and "LLAMA_DSV41_ZERO_CONCAT=0" in out
