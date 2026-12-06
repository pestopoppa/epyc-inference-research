"""EXL3-SAGE-KHIST-FIXTURE-1: SAGE-REXL3 Qwen4 K histogram through the EXL3-5 mixed-K contract.

Contract mirrored from llama.cpp (EXL3-CPU-DESIGN.md s.1, llama-model-loader.cpp): types
EXL3_1..8 (mul1) / EXL3M_1..8 (mcg); K is per tensor and read from the trellis shape
(n_halfwords = 16*K, K in 1..8); trellis bytes == k*n*K/8.
"""
import json
from collections import Counter
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "exl3_sage_qwen4_khist_fixture.json"
SUPPORTED_K = range(1, 9)
SUPPORTED_CODEBOOKS = {"mul1", "mcg"}
FAMILIES = ("shared_expert", "routed_experts", "gdn", "qsa", "mtp", "other")


@pytest.fixture(scope="module")
def fx():
    return json.loads(FIXTURE.read_text())


def load_mixed_k(pack):
    """Per-tensor EXL3 type resolution: (codebook, K) from metadata only; raises on unsupported."""
    unsupported = []
    for t in pack["tensors"]:
        nhw = t["shape"][-1]
        k = nhw // 16
        if nhw % 16 or k not in SUPPORTED_K or t["codebook"] not in SUPPORTED_CODEBOOKS:
            unsupported.append((t["name"], k, t["codebook"]))
    return unsupported


def test_both_packs_present(fx):
    assert set(fx["packs"]) == {"4.65", "3.27"}
    for p in fx["packs"].values():
        assert not any("ngram" in s for s in p["shards"])


@pytest.mark.parametrize("tag", ["4.65", "3.27"])
def test_zero_unsupported_k(fx, tag):
    assert load_mixed_k(fx["packs"][tag]) == []
    assert {t["K"] for t in fx["packs"][tag]["tensors"]} <= set(SUPPORTED_K)


@pytest.mark.parametrize("tag", ["4.65", "3.27"])
def test_tensor_records_consistent(fx, tag):
    for t in fx["packs"][tag]["tensors"]:
        assert t["K"] == t["shape"][-1] // 16
        a, b, c = t["shape"]
        assert t["bytes"] == a * b * c * 2  # I16 words == k*n*K/8
        assert t["family"] in FAMILIES


@pytest.mark.parametrize("tag", ["4.65", "3.27"])
def test_family_sums_and_hists(fx, tag):
    p, s = fx["packs"][tag], fx["summary"][tag]
    for f in FAMILIES:
        ts = [t for t in p["tensors"] if t["family"] == f]
        assert s["family_bytes"][f] == sum(t["bytes"] for t in ts)
        assert s["family_k_hist"][f] == {
            str(k): v for k, v in sorted(Counter(t["K"] for t in ts).items())}
    assert sum(s["family_bytes"].values()) == sum(t["bytes"] for t in p["tensors"])
    assert sum(s["total_k_hist"].values()) == len(p["tensors"])


def test_same_tensor_set_and_diff(fx):
    a = {t["name"]: t for t in fx["packs"]["4.65"]["tensors"]}
    b = {t["name"]: t for t in fx["packs"]["3.27"]["tensors"]}
    assert a.keys() == b.keys()
    assert all(a[n]["shape"][:2] == b[n]["shape"][:2] for n in a)
    for f, d in fx["diff_4.65_minus_3.27"].items():
        assert d["bytes_delta"] == d["bytes_4.65"] - d["bytes_3.27"]
        assert d["bytes_4.65"] == fx["summary"]["4.65"]["family_bytes"][f]
        assert d["bytes_3.27"] == fx["summary"]["3.27"]["family_bytes"][f]
    # the bigger pack never has fewer bytes in any family
    assert all(d["bytes_delta"] >= 0 for d in fx["diff_4.65_minus_3.27"].values())


@pytest.mark.parametrize("tag", ["4.65", "3.27"])
def test_routed_expert_k_listing(fx, tag):
    s = fx["summary"][tag]
    per = s["routed_per_expert_k"]
    assert len(per) == 40 or len(per) > 0
    n_routed = sum(len(e) * 3 for e in per.values())
    assert n_routed == fx["summary"][tag]["family_count"]["routed_experts"] - sum(
        1 for t in fx["packs"][tag]["tensors"]
        if t["family"] == "routed_experts" and ".mlp.experts." not in t["name"])
    # explicit finding (prior for MOE-TOPR-CORRECTION-KLD-PROBE-1): routed experts DO get
    # different K, both inside a layer and across layers.
    assert s["routed_k_varies_within_layer"] is True
    assert s["routed_k_varies_across_layers"] is True
    assert len({k for e in per.values() for pk in e.values() for k in pk.values()}) >= 2
