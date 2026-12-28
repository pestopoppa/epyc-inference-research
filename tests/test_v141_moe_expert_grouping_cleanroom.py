"""V141-MOE-EXPERT-GROUPING-CLEANROOM-1: offline tests (provenance, bucketing/scatter invariants, gates, dry-run)."""
import json
import random
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/benchmark/v141_moe_expert_grouping_ab.py"
sys.path.insert(0, str(SCRIPT.parent))

import v141_moe_expert_grouping_ab as ab  # noqa: E402

HIP_SRC = Path("/mnt/raid0/llm/builds/v14.1-moe-expert-grouping-cleanroom-hip-src")
BATCHES = (1, 2, 3, 4, 8, 16)


def rand_ids(rng, b, k, n_experts, pool, unset=0.0):
    rows = []
    for _ in range(b):
        experts = rng.sample(range(0, n_experts, n_experts // pool), k)  # duplicate-free top-k
        rows.append([-1 if rng.random() < unset else e for e in experts])
    return rows


# ---------------------------------------------------------------- provenance


def test_provenance_metadata_clean_room():
    p = ab.PROVENANCE
    assert p["clean_room"] is True
    assert p["external_code_reuse"] == [] and p["external_sources_consulted"] == []
    assert "llm.asm" in p["firewall"] and "MITNC" in p["firewall"]
    assert all("llm.asm" not in a for a in p["authored_from"] + p["artifacts"])
    assert ab.LEVER == "GGML_MOE_EXPERT_GROUPING" and ab.LEVER_DEFAULT == 0


@pytest.mark.parametrize("path", [SCRIPT, Path(__file__)])
def test_no_external_source_references(path):
    text = path.read_text()
    assert ("alesha" + "-pro") not in text  # no upstream author/repo pointer
    assert not re.search(r"(github\.com|https?://)\S*llm\.asm", text)
    assert not re.search(r"^\s*(import|from)\s+llm", text, re.M)


@pytest.mark.skipif(not HIP_SRC.exists(), reason="HIP source tree not present")
def test_hip_artifacts_registered_and_clean():
    hdr = (HIP_SRC / "ggml/src/ggml-cuda/moe-expert-group.cuh").read_text()
    assert "Clean-room" in hdr and ("alesha" + "-pro") not in hdr
    reg = (HIP_SRC / "ggml/src/ggml-lever-registry.def").read_text()
    line = next(x for x in reg.splitlines() if '"GGML_MOE_EXPERT_GROUPING"' in x)
    assert ', 0, "Hybrid",' in line
    cu = (HIP_SRC / "ggml/src/ggml-cuda/ggml-cuda.cu").read_text()
    assert 'getenv("GGML_MOE_EXPERT_GROUPING")' in cu
    cm = (HIP_SRC / "tests/CMakeLists.txt").read_text()
    i = cm.index("test-qwen4-dflash-tap-source.cpp")
    assert cm.index("test-v141-moe-expert-grouping-hip.cpp") > i


# ---------------------------------------------------------------- bucketing + inverse scatter


@pytest.mark.parametrize("b", BATCHES)
@pytest.mark.parametrize("pool,unset", [(4, 0.0), (16, 0.0), (16, 0.25), (64, 0.0)])
def test_bijection_and_scatter(b, pool, unset):
    rng = random.Random(b * 131 + pool)
    ids = rand_ids(rng, b, 4, 64, pool, unset)
    p = ab.build_plan(ids, 64)
    assert p is not None and ab.verify_plan(p, ids)
    assert p.R == sum(e >= 0 for row in ids for e in row)
    assert p.U == len({e for row in ids for e in row if e >= 0})
    assert p.expert_ids == sorted(p.expert_ids)
    # gather -> per-expert op -> scatter reproduces ungrouped outputs exactly, -1 slots are zero
    x = [[rng.uniform(-1, 1) for _ in range(8)] for _ in range(b)]
    w = {e: [rng.uniform(-1, 1) for _ in range(8)] for e in range(64)}
    ref = [[sum(a * c for a, c in zip(w[e], x[r])) if e >= 0 else 0.0 for e in row] for r, row in enumerate(ids)]
    grouped = [0.0] * p.R
    for u in range(p.U):
        for g in range(p.expert_offsets[u], p.expert_offsets[u + 1]):
            grouped[g] = sum(a * c for a, c in zip(w[p.expert_ids[u]], x[p.grouped_to_row[g]]))
    out = [[grouped[p.row_rank_to_grouped[r * 4 + k]] if p.row_rank_to_grouped[r * 4 + k] >= 0 else 0.0
            for k in range(4)] for r in range(b)]
    assert all(abs(out[r][k] - ref[r][k]) <= 1e-6 for r in range(b) for k in range(4))
    if b < 3:
        assert not ab.should_group(ids, 64)


def test_fallbacks():
    assert not ab.eligible(1, 4, 64) and not ab.eligible(2, 4, 64) and not ab.eligible(17, 4, 64)
    assert all(ab.eligible(b, 4, 64) for b in (3, 4, 8, 16))
    assert not ab.eligible(8, 0, 64) and not ab.eligible(8, 4, 0) and not ab.eligible(8, 4, 64, contiguous=False)
    zero_overlap = [[0, 1], [2, 3], [4, 5], [6, 7]]
    p = ab.build_plan(zero_overlap, 8)
    assert p.R == p.U == 8 and not p.worthwhile and not ab.should_group(zero_overlap, 8)
    assert ab.build_plan([[0, 9], [1, 2], [3, 4]], 8) is None
    assert ab.should_group([[0, 1], [0, 2], [1, 3]], 8)


def test_contraction_no_stale_entries():
    rng = random.Random(7)
    for b in (16, 5, 3):
        ids = rand_ids(rng, b, 4, 32, 8, 0.1)
        p = ab.build_plan(ids, 32)
        assert len(p.row_rank_to_grouped) == b * 4 and len(p.grouped_to_row) == p.R
        assert ab.verify_plan(p, ids)


# ---------------------------------------------------------------- MOE-TOPR + TPOOL preservation


def test_moe_topr_classes_never_merged():
    ids = [[5, 7, 9, 11], [5, 7, 9, 11], [9, 7, 5, 11]]
    classes = [[0, 0, 1, 1]] * 3  # top-r = 2 ranks high (class 0), rest low (class 1)
    p = ab.build_plan(ids, 16, classes)
    assert ab.verify_plan(p, ids)
    for u in range(p.U):
        for g in range(p.expert_offsets[u], p.expert_offsets[u + 1]):
            assert classes[p.grouped_to_row[g]][p.grouped_to_rank[g]] == p.expert_class[u]
    keys = list(zip(p.expert_class, p.expert_ids))
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert (0, 5) in keys and (1, 5) in keys  # same expert, distinct classes -> distinct buckets
    # router tie/rank order preserved inside a bucket
    for u in range(p.U):
        span = [(p.grouped_to_row[g], p.grouped_to_rank[g]) for g in range(p.expert_offsets[u], p.expert_offsets[u + 1])]
        assert span == sorted(span)


@pytest.mark.parametrize("total,unq,expect", [(8, 8, False), (9, 8, True), (1, 1, False), (16, 3, True)])
def test_tpool_needs_batch_threads_mirror(total, unq, expect):
    assert ab.needs_batch_threads(total, unq) is expect


@pytest.mark.skipif(not HIP_SRC.exists(), reason="HIP source tree not present")
def test_tpool_predicate_matches_source():
    src = (HIP_SRC / "src/llama-batch.h").read_text()
    assert "return n_seq_tokens_total > n_seqs_unq;" in src


# ---------------------------------------------------------------- ABBA + gates


def test_abba_schedule():
    s = ab.abba_schedule(3)
    assert [a for _, a in s] == list("ABBA" * 3) and len(s) == 12
    for n in (0, 4):
        with pytest.raises(ValueError):
            ab.abba_schedule(n)
    with pytest.raises(SystemExit):
        ab.parse_args(["--dry-run", "--blocks", "4"])
    assert len(ab.cells()) == 2 * 2 * 6


def mk(arm, tps, block=0, b=4, slot=None):
    return {"target": "mi210", "ctx": 0, "B": b, "block": block, "arm": arm, "tps": tps,
            "slot_ms": slot or [1000.0 * b / tps] * 4}


def samples_with_gain(gain, blocks=3):
    out = []
    for blk in range(blocks):
        for arm in "ABBA":
            tps = 100.0 * (1 + (gain if arm == "B" else 0)) * (1 + 0.001 * blk)
            out.append(mk(arm, tps, blk))
    return out


def test_gate_promotes_on_clear_gain():
    r = ab.gate(samples_with_gain(0.05), {"mi210": True})
    assert r["promote"] and r["decision"] == "PROMOTE" and r["ci95"][0] > 0 and r["lever_default"] == 1


def test_gate_retains_off_below_threshold():
    r = ab.gate(samples_with_gain(0.02), {"mi210": True})
    assert not r["promote"] and r["lever_default"] == 0 and r["decision"] == "RETAIN_DEFAULT_OFF"


def test_gate_retains_off_on_parity_failure():
    r = ab.gate(samples_with_gain(0.05), {"mi210": True, "cool48t": False})
    assert not r["promote"] and any("parity" in x for x in r["reasons"])


def test_gate_p99_guard():
    s = samples_with_gain(0.05)
    for x in s:
        if x["arm"] == "B":
            x["slot_ms"] = [10.0, 10.0, 10.0, 50.0]  # tail blow-up
        else:
            x["slot_ms"] = [10.0, 10.0, 10.0, 40.0]
    r = ab.gate(s, {"mi210": True})
    assert not r["promote"] and r["p99_worst_regression"] > 0.01


def test_gate_ci_must_exclude_zero():
    s = []
    for blk, g in enumerate((0.30, -0.20, 0.01)):
        for arm in "ABBA":
            s.append(mk(arm, 100.0 * (1 + (g if arm == "B" else 0)), blk))
    r = ab.gate(s, {"mi210": True})
    assert r["gain_mean"] >= 0.03 and r["ci95"][0] <= 0 and not r["promote"]


def test_p99_and_t95():
    assert ab.p99(list(range(1, 101))) == 99
    assert ab.t95(2) == pytest.approx(4.303) and ab.t95(1000) == pytest.approx(1.96)


def test_parse_batched_bench():
    txt = ("|    PP |     TG |    B |   N_KV |   T_PP s | S_PP t/s |   T_TG s | S_TG t/s |      T s |    S t/s |\n"
           "|-------|--------|------|--------|----------|----------|----------|----------|----------|----------|\n"
           "|     0 |     64 |    4 |    256 |    0.000 |     0.00 |    2.000 |   128.00 |    2.000 |   128.00 |\n")
    assert ab.parse_batched_bench(txt) == pytest.approx(128.0)
    with pytest.raises(ValueError):
        ab.parse_batched_bench("nothing")


# ---------------------------------------------------------------- dry run


def test_dry_run_end_to_end(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert ab.main(["--dry-run", "--out", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)
    data = json.loads(out.read_text())
    r = data["result"]
    assert r["dry_run"] and printed["decision"] == r["decision"]
    assert r["n_commands"] == 2 * 2 * 6 * 12 and r["n_pairs"] == 2 * 2 * 6 * 3
    assert all(c["env"]["GGML_MOE_EXPERT_GROUPING"] in ("0", "1") for c in data["plan"]["commands"])
    cool = [c for c in data["plan"]["commands"] if c["env"].get("HIP_VISIBLE_DEVICES") == "-1"]
    assert cool and all("taskset" in c["cmd"] for c in cool)
    assert r["provenance"]["external_code_reuse"] == []
    assert r["promote"] is True  # synthetic +6% on B in [3,16]


def test_live_requires_model():
    with pytest.raises(SystemExit):
        ab.parse_args([])
