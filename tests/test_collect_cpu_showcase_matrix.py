"""Tests for scripts/benchmark/collect_cpu_showcase_matrix.py."""

from __future__ import annotations

import copy
import re
import dataclasses
import datetime as dt
import importlib.util
import json
import sys
import threading
import time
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


def full_receipt(spec, tier="48t", base=10.0, mode=None):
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
    return {"card_id": spec.card_id, "tier": tier, "receipt_id": "TEST-RECEIPT",
            "serving_mode": mode or spec.serving_mode, "cells": cells}


RETIRED_CARDS = {"cpu-qwen36-35b-a3b", "cpu-inkling2-mini"}
RETIRED_TEMPLATE = "cpu-qwen38-flash-next"


def load_card(card_id):
    cat = json.loads(REAL_CATALOG.read_text())
    by_id = {c["id"]: c for c in cat["scoreboard"]}
    if card_id in by_id:
        return cat, by_id[card_id]
    # Retired from the live catalog: use an active CPU v14 card as a schema
    # template (re-id'd) so sync-catalog patch coverage stays hermetic.
    assert card_id in RETIRED_CARDS, card_id
    card = copy.deepcopy(by_id[RETIRED_TEMPLATE])
    card["id"] = card_id
    return cat, card


# ----------------------------------------------------------------- registry
def test_registry_grids():
    assert set(m.MODELS) == {"cpu-qwen36-35b-a3b", "cpu-qwen38-flash-next",
                             "cpu-qwen3-vl-30b", "cpu-inkling2-mini",
                             "cpu-deepseek-v41-flash"}
    assert len(m.MODELS["cpu-qwen36-35b-a3b"].grid) == 16
    for k in ("cpu-qwen38-flash-next", "cpu-qwen3-vl-30b", "cpu-inkling2-mini",
              "cpu-deepseek-v41-flash"):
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
    assert "--no-kv-unified" in ds and "--kv-unified" not in ds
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
def parse_np(label):
    """Mirror of epyc-web app.js parseNpFromRowLabel()."""
    mt = re.search(r"\bnp\s*=\s*(\d+)", str(label or ""), re.I)
    return max(1, int(mt.group(1))) if mt else 1


def _pp(x):
    return f"{x:,.1f} t/s" if x < 200 else f"{x:,.0f} t/s"


def assert_s1_parity(card, r, spec):
    cells = r["cells"]
    mx = card["ctx_np_matrix"]
    assert all(row["row"].startswith(f"np={n} (") for row, n in zip(mx["rows"], spec.np_list))
    pbc = mx["prefill_by_col"]
    assert [c["sub"] for c in pbc] == ["Short (1k)", "32k ctx", "64k ctx", "128k ctx"]
    for c, col in zip(pbc, mx["columns"]):
        assert set(c) == {"num", "sub"} and c["num"] > 0
        assert c["num"] == round(cells[f"np1@{col}"]["pp_tps"], 1)
    p1 = cells["np1@d32k"]
    assert card["preview_pp"] == _pp(p1["pp_tps"])
    assert card["preview_np1"] == card["headline_value"] == f"{p1['value']:,.1f} t/s"
    if spec.preview_show_np4:
        assert card["preview_np4"] == f"{cells['np4@d32k']['value']:,.1f} t/s"
    else:
        assert card["preview_np4"] == "—"
    assert card["prefill_display"] == " · ".join(
        f"{_pp(cells[f'np1@{d}']['pp_tps'])} ({d})" for d in ("d32k", "d64k", "d128k"))
    assert set(card["single_stream"]) == {"value"} and card["single_stream"]["value"]
    assert set(card["concurrent"]) == {"label", "value"}
    note = mx["metric_note"]
    assert note.startswith("Production v11 (32a68f07a) ")
    assert "GGML_NOHUGEPAGE_PROCESS=1" in note and "q8_0 KV" in note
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
    assert set(patched) - set(before) <= {
        "preview_pp", "preview_np1", "preview_np4", "prefill_display", "headline_value",
        "single_stream", "concurrent"}
    mx = patched["ctx_np_matrix"]
    # canonical schema keys; stale extras from other column schemes (e.g. a
    # short/8k/32k prefill_by_col) are dropped with the rebuilt matrix
    assert set(mx) == {"row_axis", "col_axis", "metric_note", "columns", "rows", "prefill_by_col"}
    assert mx["columns"] == ["Short", "d32k", "d64k", "d128k"]
    multi = spec.serving_mode == m.MULTI_INSTANCE
    assert mx["row_axis"] == ("Concurrency (np · NUMA)" if multi else "Concurrency (np)")
    assert mx["col_axis"] == "Active Context Depth"
    first = "np=1 (1×48T · 2-node)" if multi else "np=1 (1×48T)"
    assert [row["row"] for row in mx["rows"]][0] == first
    assert [parse_np(row["row"]) for row in mx["rows"]] == list(spec.np_list)
    assert_s1_parity(patched, r, spec)
    assert len(mx["rows"]) == len(spec.np_list)
    for row in mx["rows"]:
        assert len(row["cells"]) == 4
        for c in row["cells"]:
            assert set(c) == {"value", "num", "sub"} and c["num"] > 0
    # prior non-matrix 96T / NUMA depth_points preserved verbatim
    for dp in before["depth_points"]:
        if not dp["label"].startswith(m.DEPTH_POINT_PREFIX):
            assert dp in patched["depth_points"]
    assert any(dp["label"].startswith(m.DEPTH_POINT_PREFIX) for dp in patched["depth_points"])
    base_notes = before["notes"].split(m.NOTES_MARKER)[0].rstrip(" ·|\n")
    if base_notes:
        assert patched["notes"].startswith(base_notes)


@needs_catalog
def test_card_patch_idempotent_and_matches_gpu_layout():
    spec = m.MODELS["cpu-qwen38-flash-next"]
    cat, card = load_card(spec.card_id)
    once = m.build_catalog_card_patch(card, full_receipt(spec, mode=m.SINGLE_SERVER), spec)
    twice = m.build_catalog_card_patch(
        once, full_receipt(spec, base=20.0, mode=m.SINGLE_SERVER), spec)
    gen = [d for d in twice["depth_points"] if d["label"].startswith(m.DEPTH_POINT_PREFIX)]
    assert len(gen) == len(spec.np_list)
    assert twice["notes"].count(f" | {m.NOTES_MARKER}") == 1  # segment, not receipt filenames
    gpu = next(c for c in cat["scoreboard"] if c["id"] == "gpu-qwen38-flash-next")
    g, c = gpu["ctx_np_matrix"], twice["ctx_np_matrix"]
    assert (g["row_axis"], g["col_axis"]) == (c["row_axis"], c["col_axis"])
    # live GPU card may extend deeper (d256k+); CPU columns must be its exact prefix
    assert c["columns"] == g["columns"][:len(c["columns"])]
    assert set(g) <= set(c)  # S1 matrix keys incl. prefill_by_col
    assert [set(x) for x in g["prefill_by_col"]][:len(c["prefill_by_col"])] == [
        set(x) for x in c["prefill_by_col"]]
    assert parse_np(g["rows"][0]["row"]) == parse_np(c["rows"][0]["row"]) == 1
    for k in ("preview_pp", "preview_np1", "preview_np4", "prefill_display", "headline_value",
              "single_stream", "concurrent"):
        assert type(gpu[k]) is type(twice[k])
    assert set(gpu["concurrent"]) == set(twice["concurrent"]) == {"label", "value"}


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
    # multi-instance: one cmd per instance per np group; DS41F single-server
    assert out.count("llama-server") == 15 + 7 + 7 + 7 + 1 and "LLAMA_DSV41_ZERO_CONCAT=0" in out
    assert "--membind=2" in out and "--port 18417" in out
    assert out.count("-MI.json") == 4


def test_dry_run_cli_single_server_override(capsys, tmp_path):
    assert m.main(["--model", "all", "--dry-run", "--serving-mode", "single-server",
                   "--receipt-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.count("llama-server") == 5 and "-MI.json" not in out


# ----------------------------------------------------------------- serving mode & placements
def test_serving_mode_defaults_and_override():
    for k in ("cpu-qwen36-35b-a3b", "cpu-qwen38-flash-next", "cpu-qwen3-vl-30b"):
        assert m.MODELS[k].serving_mode == m.MULTI_INSTANCE
        assert m.resolve_serving_mode(m.MODELS[k], "single-server") == m.SINGLE_SERVER
    ds = m.MODELS["cpu-deepseek-v41-flash"]
    assert ds.serving_mode == m.SINGLE_SERVER
    assert m.resolve_serving_mode(ds) == m.SINGLE_SERVER
    with pytest.raises(ValueError, match="NUMA node"):
        m.resolve_serving_mode(ds, "multi-instance")
    with pytest.raises(ValueError):
        dataclasses.replace(ds, serving_mode="bogus")
    with pytest.raises(SystemExit):
        m.main(["--model", "cpu-deepseek-v41-flash", "--serving-mode", "multi-instance",
                "--dry-run"])


T = m.Tier
PLACEMENTS = {
    ("48t", 1): [T("48t", 48, "2,3", "2,3", "48-95")],
    ("48t", 2): [T("24t-n2", 24, "2", "2", "48-71"), T("24t-n3", 24, "3", "3", "72-95")],
    ("48t", 4): [T("12t-n2a", 12, "2", "2", "48-59"), T("12t-n2b", 12, "2", "2", "60-71"),
                 T("12t-n3a", 12, "3", "3", "72-83"), T("12t-n3b", 12, "3", "3", "84-95")],
    ("96t", 1): [T("96t", 96, "0,1,2,3", "all", "0-95")],
    ("96t", 2): [T("48t-n01", 48, "0,1", "0,1", "0-47"), T("48t-n23", 48, "2,3", "2,3", "48-95")],
    ("96t", 4): [T("24t-n0", 24, "0", "0", "0-23"), T("24t-n1", 24, "1", "1", "24-47"),
                 T("24t-n2", 24, "2", "2", "48-71"), T("24t-n3", 24, "3", "3", "72-95")],
    ("24t", 1): [T("24t", 24, "1", "1", "24-47")],
    ("24t", 2): [T("12t-n1a", 12, "1", "1", "24-35"), T("12t-n1b", 12, "1", "1", "36-47")],
}


@pytest.mark.parametrize("key", list(PLACEMENTS))
def test_instance_placements_exact(key):
    assert m.instance_placements(*key) == PLACEMENTS[key]


def test_instance_placements_slices():
    p8 = m.instance_placements("48t", 8)
    assert [p.taskset for p in p8] == ["48-53", "54-59", "60-65", "66-71",
                                       "72-77", "78-83", "84-89", "90-95"]
    assert [p.interleave for p in p8] == ["2"] * 4 + ["3"] * 4
    assert all(p.threads == 6 and p.cpunodebind == p.interleave for p in p8)
    p96 = m.instance_placements("96t", 8)
    assert [p.threads for p in p96] == [12] * 8
    assert [p.interleave for p in p96] == ["0", "0", "1", "1", "2", "2", "3", "3"]
    assert p96[-1].taskset == "84-95"
    p24 = m.instance_placements("24t", 4)
    assert [p.taskset for p in p24] == ["24-29", "30-35", "36-41", "42-47"]
    assert all(p.interleave == "1" for p in p24)
    # no core overlap and full coverage for every (tier, np)
    for tier, lo, hi in (("48t", 48, 95), ("96t", 0, 95), ("24t", 24, 47)):
        for n in (1, 2, 4, 8):
            cores = []
            for p in m.instance_placements(tier, n):
                a, b = map(int, p.taskset.split("-"))
                assert b - a + 1 == p.threads
                cores += range(a, b + 1)
            assert sorted(cores) == list(range(lo, hi + 1))
    with pytest.raises(ValueError):
        m.instance_placements("96t", 3)


def test_numactl_membind_vs_interleave():
    assert m.numactl_args(T("x", 24, "2", "2", "48-71")) == [
        "numactl", "--cpunodebind=2", "--membind=2"]
    assert m.numactl_args(T("x", 48, "2,3", "2,3", "48-95"))[-1] == "--interleave=2,3"
    assert m.numactl_args(m.TIERS["96t"])[-1] == "--interleave=all"


def test_instance_flag_rewrite():
    spec = m.MODELS["cpu-qwen36-35b-a3b"]
    f = m.instance_flags(spec.flags)
    assert f[f.index("-np") + 1] == "1" and f.count("-np") == 1
    assert f[f.index("-c") + 1] == "135168" and f.count("-c") == 1
    assert "--no-kv-unified" in f and "--kv-unified" not in f
    assert f.count("--no-cache-idle-slots") == 1
    assert f[f.index("--cache-ram") + 1] == "0" and f.count("--cache-ram") == 1
    for keep in ("--spec-type", "draft-mtp", "-fa", "--checkpoint-after-gen", "--ctx-checkpoints"):
        assert keep in f
    for k, v in (("-ctk", "q8_0"), ("-ctv", "q8_0"), ("-b", "2048"), ("-ub", "2048"),
                 ("--spec-draft-n-max", "4"), ("--checkpoint-min-step", "4096")):
        assert f[f.index(k) + 1] == v
    cmds = m.build_instance_cmds(spec, "48t", 4, 9000)
    assert [c[c.index("--port") + 1] for c in cmds] == ["9000", "9001", "9002", "9003"]
    assert [c[2] for c in cmds] == ["48-59", "60-71", "72-83", "84-95"]
    assert [c[c.index("-t") + 1] for c in cmds] == ["12"] * 4
    assert cmds[2][3:6] == ["numactl", "--cpunodebind=3", "--membind=3"]
    one = m.build_instance_cmds(spec, "48t", 1, 9000)[0]
    assert "--interleave=2,3" in one and one[one.index("-t") + 1] == "48"


def test_receipt_path_and_mode_mismatch(tmp_path):
    spec = m.MODELS["cpu-qwen3-vl-30b"]
    mi = m.receipt_path_for(spec.card_id, "48t", tmp_path, m.MULTI_INSTANCE)
    ss = m.receipt_path_for(spec.card_id, "48t", tmp_path)
    assert mi.name.endswith("-48T-MI.json") and ss.name.endswith("-48T.json")
    r = m.load_or_init_receipt(mi, spec, "48t", m.MULTI_INSTANCE)
    assert r["serving_mode"] == m.MULTI_INSTANCE
    assert [p["taskset"] for p in r["placement"]["2"]] == ["48-71", "72-95"]
    assert len(r["server_cmd"]["4"]) == 4
    legacy = {"card_id": spec.card_id, "tier": "48t", "cells": {}}  # pre-serving_mode
    ss.write_text(json.dumps(legacy))
    assert m.load_or_init_receipt(ss, spec, "48t", m.SINGLE_SERVER)["cells"] == {}
    with pytest.raises(ValueError, match="single-server"):
        m.load_or_init_receipt(ss, spec, "48t", m.MULTI_INSTANCE)


# ----------------------------------------------------------------- collectors (mock servers)
SMALL_DEPTHS = (("Short", 64), ("d32k", 400), ("d64k", 800), ("d128k", 1600))


class Tracker:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = self.peak = 0


class FakeServer:
    """Word-tokenizer llama-server: per-slot prefix cache + synthetic SSE timing."""

    def __init__(self, tracker=None, dt=0.05, forget=False):
        self.cache: dict[int, list[str]] = {}
        self.tracker = tracker or Tracker()
        self.dt, self.forget = dt, forget
        self.calls: list[tuple[str, dict]] = []

    def count_tokens(self, text):
        return word_count(text)

    def _complete(self, body):
        words = body["prompt"].split()
        old = [] if self.forget else self.cache.get(body["id_slot"], [])
        common = 0
        for a, b in zip(old, words):
            if a != b:
                break
            common += 1
        self.cache[body["id_slot"]] = words
        return {"prompt_n": len(words) - common, "cache_n": common, "prompt_per_second": 500.0,
                "predicted_per_second": 20.0, "predicted_n": body["n_predict"]}

    def post(self, path, body):
        assert path == "/completion" and body["n_predict"] == 1 and body["cache_prompt"]
        tr = self.tracker
        with tr.lock:
            tr.active += 1
            tr.peak = max(tr.peak, tr.active)
        time.sleep(0.03)
        with tr.lock:
            tr.active -= 1
        self.calls.append(("warm", body))
        return {"timings": self._complete(body)}

    def stream(self, body, start=None):
        if start is not None:
            start.wait(timeout=10)  # all np streams must be in flight together
        assert body["stream"] and body["ignore_eos"] and body["temperature"] == 0.0
        assert body["prompt"].endswith(m.GEN_SUFFIX)
        self.calls.append(("stream", body))
        events = [(1000.0 + self.dt * k, 1) for k in range(body["n_predict"])]
        return {"t_send": 0.0, "events": events, "timings": self._complete(body)}


def small_spec(card_id="cpu-qwen36-35b-a3b"):
    return dataclasses.replace(m.MODELS[card_id], depths=SMALL_DEPTHS)


@pytest.fixture
def cache_check_small(monkeypatch):
    monkeypatch.setattr(m, "CACHE_CHECK_MIN_DEPTH", 100)


def make_launcher(tracker, launches, stops, **kw):
    fleets = {}

    def launcher(np_):
        launches.append(np_)
        fleets[np_] = [FakeServer(tracker, **kw) for _ in range(np_)]
        return fleets[np_], lambda: stops.append(np_)
    return launcher, fleets


def test_multi_instance_run_full_matrix(tmp_path, cache_check_small):
    spec = small_spec()
    path = tmp_path / "r-MI.json"
    receipt = m.load_or_init_receipt(path, spec, "48t", m.MULTI_INSTANCE)
    tracker, launches, stops = Tracker(), [], []
    launcher, fleets = make_launcher(tracker, launches, stops)
    saved = []
    c = m.MultiInstanceCollector(spec, launcher, receipt, path, log=lambda _: None)
    orig_save = c.save
    c.save = lambda: (orig_save(), saved.append(len(receipt["cells"])))
    c.run()
    assert launches == [1, 2, 4, 8] and stops == [1, 2, 4, 8]
    m.validate_receipt_complete(receipt, spec)
    assert json.loads(path.read_text())["cells"] == receipt["cells"]
    # receipt saved after every cell (cell counts 1..16 all observed)
    assert set(range(1, 17)) <= set(saved)
    assert tracker.peak >= 2  # warm ran in parallel across instances
    for np_, fleet in fleets.items():
        for i, srv in enumerate(fleet):
            assert all(b["id_slot"] == 0 for _, b in srv.calls)
            prompts = [b["prompt"] for kind, b in srv.calls if kind == "warm"]
            # each instance i warms its own chain body(i, depth) monotonically
            assert all(p.startswith(f"[slot {i} ") for p in prompts)
            assert all(b.startswith(a) for a, b in zip(prompts, prompts[1:]))
    c8 = receipt["cells"]["np8@d128k"]
    assert c8["instances"] == 8 and c8["serving_mode"] == m.MULTI_INSTANCE
    assert min(c8["cache_n"]) >= 0.85 * 1600 and c8["overlap_toks"] == 8 * 127
    assert receipt["cells"]["np1@d64k"]["pp_tps"] == 500.0


def test_multi_instance_skips_valid_groups(tmp_path, cache_check_small):
    spec = small_spec("cpu-qwen3-vl-30b")
    receipt = full_receipt(spec, mode=m.MULTI_INSTANCE)
    del receipt["cells"]["np2@d64k"]
    launches, stops = [], []
    launcher, fleets = make_launcher(Tracker(), launches, stops)
    m.MultiInstanceCollector(spec, launcher, receipt, tmp_path / "r.json", log=lambda _: None).run()
    assert launches == [2] and stops == [2]
    calls = [k for s in fleets[2] for k, _ in s.calls]
    assert calls.count("stream") == 2  # only np2@d64k measured
    m.validate_receipt_complete(receipt, spec)


def test_multi_instance_retry_at_2x(tmp_path, cache_check_small):
    spec = dataclasses.replace(small_spec("cpu-qwen3-vl-30b"), np_list=(2,))
    receipt = {"card_id": spec.card_id, "cells": {}}
    launcher, fleets = make_launcher(Tracker(), [], [], dt=0.01)  # 128 toks -> 1.27 s
    m.MultiInstanceCollector(spec, launcher, receipt, tmp_path / "r.json", log=lambda _: None).run()
    cell = receipt["cells"]["np2@Short"]
    assert cell["attempts"] == 2 and cell["n_predict"] == 256 and cell["gate_pass"]
    assert receipt["cells"]["np2@d128k"]["n_predict"] == 256  # adaptive budget kept


def test_multi_instance_stops_on_error(tmp_path):
    spec = dataclasses.replace(small_spec("cpu-qwen3-vl-30b"), np_list=(2,))
    stops = []

    def launcher(np_):
        bad = FakeServer()
        bad.stream = lambda body, start=None: (_ for _ in ()).throw(OSError("boom"))
        return [FakeServer(), bad], lambda: stops.append(np_)
    with pytest.raises(RuntimeError, match="stream failed"):
        m.MultiInstanceCollector(spec, launcher, {"card_id": spec.card_id, "cells": {}},
                                 tmp_path / "r.json", log=lambda _: None).run()
    assert stops == [2]


def test_prefill_collision_is_hard_rejected(tmp_path, cache_check_small):
    spec = dataclasses.replace(small_spec("cpu-qwen3-vl-30b"), np_list=(1, 2))
    receipt = {"card_id": spec.card_id, "cells": {}}
    launcher, _ = make_launcher(Tracker(), [], [], forget=True)  # cache never reused
    logs = []
    m.MultiInstanceCollector(spec, launcher, receipt, tmp_path / "r.json", log=logs.append).run()
    cell = receipt["cells"]["np2@d32k"]
    assert cell["cache_n"] == [0, 0] and "warning" in cell
    assert any("prefill collision" in p for p in m.cell_problems(cell, 2))
    assert not m.cell_problems(receipt["cells"]["np2@Short"], 2)  # below check depth
    with pytest.raises(m.ReceiptIncompleteError, match="prefill collision"):
        m.validate_receipt_complete(receipt, spec)


def test_cell_problems_min_cache_n_uses_min_not_mean():
    cell = {"value": 50.0, "overlap_s": 4.0, "overlap_toks": 400, "depth": 32768,
            "cache_n": [32700, 32700, 32700, 1000]}  # mean 24775 but one slot collided
    assert any("min_cache_n=1000" in p for p in m.cell_problems(cell, 4))
    cell["cache_n"] = [32700] * 4
    assert m.cell_problems(cell, 4) == []


def test_single_server_collector_still_works(tmp_path, cache_check_small):
    spec = dataclasses.replace(small_spec("cpu-deepseek-v41-flash"))
    srv = FakeServer()
    receipt = {"card_id": spec.card_id, "cells": {}}
    m.Collector(spec, srv, receipt, tmp_path / "r.json", log=lambda _: None).run()
    m.validate_receipt_complete(receipt, spec)
    slots = {b["id_slot"] for _, b in srv.calls}
    assert slots == {0, 1, 2, 3}  # one server, distinct pinned slots
    for _, b in srv.calls:
        assert b["prompt"].startswith(f"[slot {b['id_slot']} ")


# ----------------------------------------------------------------- multi-instance catalog
def mi_card(card_id):
    return {"id": card_id, "ctx_np_matrix": {}, "depth_points": [{"label": "96T", "value": "x"}],
            "notes": "prior notes"}


@pytest.mark.parametrize("tier,labels", [
    ("48t", ["np=1 (1×48T · 2-node)", "np=2 (2×24T · NUMA-local)", "np=4 (4×12T · NUMA-local)",
             "np=8 (8×6T · NUMA-local)"]),
    ("96t", ["np=1 (1×96T · full)", "np=2 (2×48T · halves)", "np=4 (4×24T · quad-local)",
             "np=8 (8×12T · quad-local)"]),
])
def test_multi_instance_catalog_rows(tier, labels):
    spec = m.MODELS["cpu-qwen36-35b-a3b"]
    r = full_receipt(spec, tier=tier)
    card = m.build_catalog_card_patch(mi_card(spec.card_id), r, spec)
    mx = card["ctx_np_matrix"]
    assert [row["row"] for row in mx["rows"]] == labels
    assert mx["columns"] == ["Short", "d32k", "d64k", "d128k"]
    assert "multi-instance" in mx["metric_note"]
    assert all(len(row["cells"]) == 4 for row in mx["rows"])
    assert mx["row_axis"] == "Concurrency (np · NUMA)"
    assert [parse_np(x) for x in labels] == list(spec.np_list)
    assert mx["rows"][1]["cells"][1]["sub"].endswith(labels[1].split("(")[1].split(" ")[0])
    assert_s1_parity(card, r, spec)
    assert {"label": "96T", "value": "x"} in card["depth_points"]
    assert card["notes"].startswith("prior notes | " + m.NOTES_MARKER)
    again = m.build_catalog_card_patch(card, r, spec)
    assert again["notes"].count(m.NOTES_MARKER) == 1
    assert len(again["depth_points"]) == 1 + len(spec.np_list)


def test_single_server_catalog_rows_unchanged():
    spec = m.MODELS["cpu-deepseek-v41-flash"]
    card = m.build_catalog_card_patch(mi_card(spec.card_id), full_receipt(spec), spec)
    assert [r["row"] for r in card["ctx_np_matrix"]["rows"]] == [
        "np=1 (1×48T)", "np=2 (2 slots · 48T)", "np=4 (4 slots · 48T)"]
    assert card["ctx_np_matrix"]["row_axis"] == "Concurrency (np)"
    assert "single-server" in card["ctx_np_matrix"]["metric_note"]
    assert "MXFP4" in card["ctx_np_matrix"]["metric_note"]
    vl = m.MODELS["cpu-qwen3-vl-30b"]
    vcard = m.build_catalog_card_patch(mi_card(vl.card_id), full_receipt(vl, tier="24t"), vl)
    assert [r["row"] for r in vcard["ctx_np_matrix"]["rows"]] == [
        "np=1 (1×24T · local)", "np=2 (2×12T · local)", "np=4 (4×6T · local)"]
    assert vcard["preview_np4"] == "—"


# ----------------------------------------------------------------- spec panel
def _panel_cell(vals, np_=1):
    st = m.panel_stats(vals)
    doms = [d for d, _ in m.spec_panel(len(vals))]
    runs = [{"panel_idx": i, "domain": d, "decode_tps": v, "prompt_tps": 400.0}
            for i, (d, v) in enumerate(zip(doms, vals))]
    c = {"np": np_, "value": st["decode_tps_median"], "decode_tps": st["decode_tps_median"],
         "pp_tps": 400.0, "overlap_s": 4.0, "overlap_toks": 300, "panel_runs": runs,
         "spec_panel_size": len(vals), "spec_panel_domains": doms,
         "spec_panel_aggregation": "median", **st}
    return c


def test_panel_default_legacy_compatible():
    spec = m.MODELS["cpu-qwen38-flash-next"]
    r = full_receipt(spec)
    assert "spec_panel_size" not in r["cells"][m.cell_key(1, spec.depths[0][0])]
    m.validate_receipt_complete(r, spec)
    r["cells"][m.cell_key(1, spec.depths[0][0])]["spec_panel_size"] = 1
    m.validate_receipt_complete(r, spec)
    assert m.Collector(spec, None, r, Path("x")).panel == []


def test_panel_three_domains_and_cycle():
    assert [d for d, _ in m.spec_panel(3)] == ["code", "structured", "prose"]
    assert [d for d, _ in m.spec_panel(4)][3] == "code"
    for bad in (0, -1):
        with pytest.raises(ValueError):
            m.spec_panel(bad)


def test_panel_collector_median_resilient_to_dip(tmp_path):
    spec = m.MODELS["cpu-qwen38-flash-next"]
    vals = iter([201.8, 110.7, 295.0])
    seen = []
    col = m.Collector(spec, None, {"cells": {}}, tmp_path / "r.json", spec_panel_size=3,
                      log=lambda *_: None)

    def fake_once(label, depth):
        seen.append(col.suffix)
        v = next(vals)
        return {"np": 1, "depth": depth, "value": v, "decode_tps": v, "pp_tps": 400.0}

    col._run_np1_once = fake_once
    cell = col.run_np1("d32k", 32768)
    assert len(set(seen)) == 3 and col.suffix == m.GEN_SUFFIX
    assert [r["domain"] for r in cell["panel_runs"]] == ["code", "structured", "prose"]
    assert cell["decode_tps"] == cell["value"] == cell["decode_tps_median"] == 201.8
    assert cell["decode_tps_min"] == 110.7 and cell["decode_tps_max"] == 295.0
    assert cell["decode_tps_spread"] == pytest.approx(184.3)
    assert cell["decode_tps_mean"] == pytest.approx((201.8 + 110.7 + 295.0) / 3)
    assert cell["spec_panel_size"] == 3 and cell["spec_panel_aggregation"] == "median"
    spec_r = full_receipt(spec)
    spec_r["cells"][m.cell_key(1, "d32k")] = cell
    m.validate_receipt_complete(spec_r, spec)


def test_panel_receipt_validates_and_rejects_bad():
    spec = m.MODELS["cpu-qwen38-flash-next"]
    label = spec.depths[0][0]
    key = m.cell_key(1, label)

    def with_cell(c):
        r = full_receipt(spec)
        r["cells"][key] = c
        return r

    m.validate_receipt_complete(with_cell(_panel_cell([201.8, 110.7, 295.0])), spec)
    c = _panel_cell([201.8, 110.7, 295.0])
    c["panel_runs"].pop()
    with pytest.raises(m.ReceiptIncompleteError, match="panel_runs"):
        m.validate_receipt_complete(with_cell(c), spec)
    c = _panel_cell([201.8, 110.7, 295.0])
    c["decode_tps_spread"] = 1.0
    with pytest.raises(m.ReceiptIncompleteError, match="spread"):
        m.validate_receipt_complete(with_cell(c), spec)
    c = _panel_cell([201.8, 110.7, 295.0])
    c["panel_runs"][1]["decode_tps"] = float("nan")
    with pytest.raises(m.ReceiptIncompleteError, match="decode_tps"):
        m.validate_receipt_complete(with_cell(c), spec)


@pytest.mark.parametrize("n", ["0", "-2"])
def test_cli_rejects_bad_spec_panel(n, tmp_path):
    with pytest.raises(SystemExit):
        m.main(["--model", "all", "--dry-run", "--spec-panel", n,
                "--receipt-dir", str(tmp_path)])
