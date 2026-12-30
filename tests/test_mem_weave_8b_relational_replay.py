import hashlib
import json
import sqlite3
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "scripts" / "colab_prep"
DATA_DIR = ROOT / "data" / "s4-mem-weave-8b-relational-replay-1"
sys.path.insert(0, str(HERE))
import build_frozen_memrl_rooms as B
import colab_mem_weave_8b_relational_replay as W

ROOMS = json.loads((DATA_DIR / "frozen_memrl_skillbank_rooms.json").read_text())


def test_builder_readonly_uri():
    con = sqlite3.connect(f"file:{B.DB}?mode=ro", uri=True)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("create table zz(x)")
    assert con.execute("select count(*) from strategies").fetchone()[0] == 1431
    con.close()


def test_builder_deterministic_and_sha():
    obj = B.build()
    d = {**ROOMS}
    sha = d.pop("sha256")
    assert hashlib.sha256(B.canonical(obj).encode()).hexdigest() == sha
    assert B.canonical(obj) == B.canonical(d)


def test_room_shapes():
    assert len(ROOMS["candidate_rooms"]) == 20 and len(ROOMS["adjudication_rooms"]) == 16
    for r in ROOMS["candidate_rooms"]:
        assert 8 <= len(r["items"]) <= 16
        for it in r["items"]:
            assert it["modality"] == "text" and 0 <= it["q_value"] <= 1.0 + 1e-9 and it["item_id"] and it["text"]
    for r in ROOMS["adjudication_rooms"]:
        assert 8 <= len(r["items"]) <= 12
        labels = [p["label"] for p in r["pairs"]]
        assert labels.count("duplicate") == 2 and labels.count("conflict") == 1
        for p in r["pairs"]:
            assert p["i"] < p["j"] < len(r["items"])


def test_no_dev_heldout_leakage():
    ents = {s: set() for s in ("dev", "heldout")}
    texts = {s: set() for s in ents}
    for r in ROOMS["adjudication_rooms"]:
        ents[r["split"]] |= set(r["entity_ids"])
        texts[r["split"]] |= {it["text"] for it in r["items"]}
    assert ents["dev"] and ents["heldout"]
    assert not ents["dev"] & ents["heldout"] and not texts["dev"] & texts["heldout"]


def test_ground_truth_pair_semantics():
    for r in ROOMS["adjudication_rooms"]:
        for p in r["pairs"]:
            a, b = r["items"][p["i"]], r["items"][p["j"]]
            if p["label"] == "duplicate":
                assert a["item_id"].split("#")[0] == b["item_id"].split("#")[0]
            else:
                assert "do not" in (a["text"] + b["text"]).lower()


def test_pair_coverage_and_unmatched():
    P = np.eye(5)
    assert W.pair_coverage(P) == (10, 10, 0)
    P2 = P.copy()
    P2[0, 1] = np.nan
    P2[1, 2] = 1.7
    assert W.pair_coverage(P2) == (10, 8, 2)


def test_symmetry_and_skew_errors_dummy():
    d = W.DummyWeave()
    t = [it["text"] for it in ROOMS["adjudication_rooms"][0]["items"]]
    P = d.same(t)
    assert np.abs(P - P.T).max() == 0
    O_mat = d.order(t)["matrix"]
    assert np.abs(O_mat + O_mat.T - 1).max() < 1e-9


def test_align_inverse_permutation():
    d = W.DummyWeave()
    t = [it["text"] for it in ROOMS["adjudication_rooms"][1]["items"]]
    perm = list(np.random.default_rng(1).permutation(len(t)))
    P = d.same(t)
    P2 = W.align(d.same([t[i] for i in perm]), perm)
    assert np.allclose(P, P2)
    # naive (unaligned) comparison would differ -> alignment is meaningful
    assert not np.allclose(P, d.same([t[i] for i in perm]))
    inv = W.invariance(d, t, "fast", W.run_room(d, t, "fast"), 3)
    assert max(inv["same_diff"]) < 1e-12 and inv["flips"] == 0


def test_cycle_counter_exact():
    n = 5
    trans = np.array([[0.5 if i == j else (0.9 if i < j else 0.1) for j in range(n)] for i in range(n)])
    assert W.count_3cycles(trans) == 0 and W.cycle_rate(trans) == 0.0
    c = np.array([[0.5, 0.9, 0.1], [0.1, 0.5, 0.9], [0.9, 0.1, 0.5]])
    assert W.count_3cycles(c) == 1 and W.cycle_rate(c) == 1.0
    assert W.count_3cycles(c.T) == 1


def test_prf_and_baseline_vs_perfect():
    rooms = ROOMS["adjudication_rooms"]
    gold_d = {r["room_id"]: {(p["i"], p["j"]) for p in r["pairs"] if p["label"] == "duplicate"} for r in rooms}
    gold_c = {r["room_id"]: {(p["i"], p["j"]) for p in r["pairs"] if p["label"] == "conflict"} for r in rooms}
    assert W.f1_over_rooms(rooms, gold_d, "duplicate")["f1"] == 1.0
    assert W.f1_joint(rooms, gold_d, gold_c)["f1"] == 1.0
    assert W.f1_over_rooms(rooms, {k: set() for k in gold_d}, "duplicate")["f1"] == 0.0
    b = W.evaluate_baseline(ROOMS)
    assert 0 <= b["heldout"]["duplicate"]["f1"] <= 1 and 0 <= b["dev"]["conflict"]["f1"] <= 1


def test_q_preservation_in_selection():
    items = [{"q_value": q} for q in (0.9, 0.8, 0.7, 0.2)]
    snap = [dict(i) for i in items]
    sel = W.select_dedup(items, {(0, 1)}, 3)
    assert sel == [0, 2, 3] and items == snap
    room = {"room_id": "x", "items": items, "pairs": [{"i": 0, "j": 1, "label": "duplicate"}]}
    st = W.selection_stats([room], {"x": {(0, 1)}}, k=3)
    assert st["gold_dup_pairs_left_in_selection"] == 0 and 0 < st["q_retained_ratio"] <= 1.0


def test_verdict_boundaries():
    ok = {"dup_f1": 0.65, "conf_f1": 0.65, "base_dup": 0.6, "base_conf": 0.6, "flip": 0.05, "cyc": 0.05, "unmatched": 0}
    assert W.verdict(**ok)["verdict"] == "GO"
    assert W.verdict(**{**ok, "dup_f1": 0.649})["verdict"] == "DROP"
    assert W.verdict(**{**ok, "conf_f1": 0.64})["verdict"] == "DROP"
    assert W.verdict(**{**ok, "flip": 0.051})["verdict"] == "DROP"
    assert W.verdict(**{**ok, "cyc": 0.06})["verdict"] == "DROP"
    v = W.verdict(**{**ok, "unmatched": 1})
    assert v["verdict"] == "DROP" and "unmatched" in v["reasons"][0]


def test_dry_run_cli_end_to_end(tmp_path):
    out, tar = tmp_path / "o", tmp_path / "o.tar.gz"
    p = subprocess.run([sys.executable, str(HERE / "colab_mem_weave_8b_relational_replay.py"), "--dry-run",
                        "--out-dir", str(out), "--out-tar", str(tar)], capture_output=True, text=True, timeout=60, check=False)
    assert p.returncode == 0, p.stderr
    line = next(ln for ln in p.stdout.splitlines() if ln.startswith("[summary] "))
    assert json.loads(line[10:])["verdict"] in ("GO", "DROP")
    rec = json.loads((out / "eval_receipt.json").read_text())
    assert rec["license_governance"]["license"] == "CC-BY-NC-4.0"
    for m in ("fast", "deep"):
        assert rec["weave"][m]["coverage"]["coverage_ratio"] == 1.0
        assert rec["weave"][m]["coverage"]["unmatched_output_count"] == 0
    for ln in (out / "SHA256SUMS").read_text().splitlines():
        h, n = ln.split("  ")
        assert hashlib.sha256((out / n).read_bytes()).hexdigest() == h
    with tarfile.open(tar) as t:
        assert set(t.getnames()) == {"eval_receipt.json", "SHA256SUMS"}
