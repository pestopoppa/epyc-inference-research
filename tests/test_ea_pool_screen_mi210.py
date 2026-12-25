import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

DEST = Path(__file__).resolve().parents[1] / "data" / "2026-12-25" / "ea_pool_screen_mi210"
sys.path.insert(0, str(DEST))
import run_ea_pool_screen_mi210 as screen

@pytest.fixture(autouse=True)
def _chdir_dest(monkeypatch):
    monkeypatch.chdir(DEST)


def test_manifest():
    assert (
        screen.sha(screen.MAN)
        == "b339748f0c4d21850f19103a8aaca8721f3c529ba5437855bdd803fdfcca24fd"
    )
    items = json.loads(screen.MAN.read_text())
    assert Counter(t["kind"] for t in items) == {
        "niah": 20,
        "lookup": 20,
        "binding": 20,
    }
    assert len({t["id"] for t in items}) == len({t["expected"] for t in items}) == 60
    for t in items:
        assert 4000 <= t["n"] <= 6000
        assert t["prefix"].count(t["expected"]) == 1
        assert re.fullmatch(r"[0-9]{7}", t["expected"])
        assert t["expected"] not in t["suffix"]
        if t["kind"] == "niah":
            assert (
                abs(
                    t["prefix"].index(t["expected"]) / len(t["prefix"])
                    - (0.1 + 0.8 * int(t["id"][-2:]) / 19)
                )
                < 0.01
            )
        if t["kind"] == "lookup":
            assert t["prefix"].count("Registry entry:") == 7
            assert (
                re.search(r"key ([0-9a-f-]{36})", t["suffix"])[1]
                + " -> "
                + t["expected"]
                in t["prefix"]
            )
        if t["kind"] == "binding":
            (a, value), (b, alias) = re.findall(
                r"Variable assignment: (\w+) = (\w+)", t["prefix"]
            )
            assert a == alias and value == t["expected"] and b in t["suffix"]


def test_patch():
    patch = screen.PATCH.read_text()
    assert set(re.findall(r"^\+\+\+ b/(.+)$", patch, re.MULTILINE)) == {
        "src/llama-kv-compress.cpp",
        "src/llama-kv-compress.h",
        "tools/server/server-task.h",
        "tools/server/server-context.cpp",
    }
    assert not re.search(
        r"^\+.*[ \t]$|^\+(<<<<<<<|=======|>>>>>>>)", patch, re.MULTILINE
    )
    for phrase in (
        "hp.n_head_kv(il)",
        "hp.n_rot(il)",
        "n_recent",
        "pool_kernel",
        "chunk_size",
        "rand_seed",
        "-INFINITY",
        "!llama_memory_seq_rm",
        "mask_only",
    ):
        assert phrase in patch
    assert {
        "pool_kernel",
        "chunk_size",
        "rand_seed",
        "rand_span",
        "random",
        "ea_mask_only",
    } <= set((DEST / "proof.txt").read_text().split())


@pytest.mark.parametrize("full", [54, 57, 60])
def test_threshold(full):
    assert screen.decision(full - 3, full) == "KEEP"
    assert screen.decision(full - 4, full) == "DROP"


def test_verdict():
    scores = {a: 5 for a in screen.ARMS}
    scores["FULL"] = 60
    assert screen.verdict(scores) == "inconclusive"
    assert screen.verdict({**scores, "P15": 57}) == "scoring"
    assert screen.verdict({**scores, "NOEVICT_MASK": 57}) == "mechanics"
    assert screen.verdict({**scores, "RS": 45, "NOEVICT_MASK": 57}) != "mechanics"


def test_complete():
    receipt = json.loads(screen.RECEIPT.read_text())
    assert receipt == screen.receipt()
    table = receipt["table"]
    assert set(table) == {
        "FULL",
        "E1",
        "P7",
        "P15",
        "P63",
        "R32",
        "CE10",
        "RT",
        "RS",
        "NOEVICT_MASK",
    }
    full = table["FULL"]["1.0"]
    assert full["correct"] >= 54
    passed = set()
    for arm in screen.ARMS:
        row = table[arm]
        keep = row["0.8"]["correct"] >= full["correct"] - 3
        assert row["decision"] == ("KEEP" if keep else "DROP")
        assert ("0.5" in row) == keep
        if keep:
            passed.add(arm)
        for k in ("0.8", "0.5") if keep else ("0.8",):
            data = row[k]
            assert data["n"] == 60 and set(data["items"]) == set(full["items"])
            assert (
                data["correct"]
                == sum(data["items"].values())
                == sum(data["by_probe"].values())
            )
            assert data["n_masked" if arm == "NOEVICT_MASK" else "n_evicted"]["min"] > 0
    assert receipt["matching_sets"] == 60
    assert receipt["m3"]["triggered"] == (len(passed) >= 2)
    if len(passed) >= 2:
        assert len(receipt["m3"]["measurements"]) == 8


def test_raw_evidence():
    items = {t["id"]: t for t in json.loads(screen.MAN.read_text())}
    rows = screen.records()
    assert len(rows) >= 600
    for r in rows:
        t = items[r["id"]]
        if r["arm"] == "FULL":
            assert r["n_evicted"] == r["n_masked"] == 0
            continue
        p = r["params"]
        assert p["rand_seed"] == 42 and p["keep_ratio"] == r["keep"]
        assert screen.ARMS[r["arm"]].items() <= p.items()
        assert r["compact"]["pos_max_after"] == t["n"] - 1
        assert r["compact"]["am_beta_env"] and not r["compact"]["compact_positions"]
        end = 8
        for a, b in r["excluded"]:
            assert end <= a < b <= t["n"] - p["keep_last"]
            end = b
        assert r["n_evicted"] == r["compact"]["n_evicted"]
        assert r["n_masked"] == r["compact"]["n_beta_set"]
        assert r["timings"]["cache_n"] == t["n"]


def test_digit_spans():
    spans = (DEST / "value_spans.json")
    assert (
        screen.sha(spans)
        == "7474393f07a906825b7a352db837b4ee96b10b3ef429ca007344e3a14d9803dc"
    )
    positions = json.loads(spans.read_text())
    for item in json.loads(screen.MAN.read_text()):
        start, end = positions[item["id"]]
        assert end - start == 7 and 8 <= start < end <= item["n"]
