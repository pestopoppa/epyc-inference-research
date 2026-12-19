"""Tests for ROUTE-VPTERNLOGD-MICROCLASSIFIER-PROTO-1 (offline prototype)."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/analysis/vpternlogd_microclassifier.py"
JSON_RECEIPT = ROOT / "data/s2-dec19-intake-20261219/ROUTE-VPTERNLOGD-MICROCLASSIFIER-PROTO-1.json"
MD_RECEIPT = JSON_RECEIPT.with_suffix(".md")
BUILD_DIR = "/mnt/raid0/llm/tmp/s2-dec19-vpternlogd/tests"

spec = importlib.util.spec_from_file_location("vpternlogd_microclassifier", SCRIPT)
vm = importlib.util.module_from_spec(spec)
sys.modules["vpternlogd_microclassifier"] = vm
spec.loader.exec_module(vm)

HAS_AVX512 = "avx512f" in Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else False
needs_avx512 = pytest.mark.skipif(not HAS_AVX512, reason="AVX-512 required")


# ------------------------------ export_imm8 ------------------------------ #
def test_export_imm8_strict_greater_than_zero():
    assert vm.export_imm8([0.0] * 8) == 0
    assert vm.export_imm8([-0.0] * 8) == 0
    assert vm.export_imm8([1e-9] * 8) == 0xFF
    assert vm.export_imm8([float("nan")] * 8) == 0
    assert vm.export_imm8([-1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0]) == (1 << 2) | (1 << 7)


def test_export_imm8_rejects_wrong_length():
    with pytest.raises(ValueError):
        vm.export_imm8([1.0] * 7)


def test_identity_immediates_and_wire_mapping():
    def imm_of(fn):
        th = [1.0 if fn((m >> 2) & 1, (m >> 1) & 1, m & 1) else -1.0 for m in range(8)]
        return vm.export_imm8(th)

    assert imm_of(lambda a, b, c: a) == 0xF0 == vm.IDENTITY_IMM["a"]
    assert imm_of(lambda a, b, c: b) == 0xCC == vm.IDENTITY_IMM["b"]
    assert imm_of(lambda a, b, c: c) == 0xAA == vm.IDENTITY_IMM["c"]
    # every opcode round-trips and evaluates with index 4a+2b+c
    for imm in range(256):
        assert vm.export_imm8(vm.theta_from_imm(imm)) == imm
    with pytest.raises(ValueError):
        vm.theta_from_imm(256)


def test_reference_gate_uses_4a_2b_c_indexing():
    # one gate network: wires a=0, b=1, c=2, imm 0x0A -> only (a,b,c)=(0,0,1) idx 1 and (0,1,1) idx 3
    net = vm.build_network(3, 1, 1, 1, 1, 1, "direct", seed=1)
    layer = net.branches[0][0]
    layer.wa[:], layer.wb[:], layer.wc[:] = 0, 1, 2
    layer.theta = vm.theta_from_imm(0b00001010)[None, :]
    s = np.arange(8)
    bits = np.stack([(s >> 2) & 1, (s >> 1) & 1, s & 1]).astype(np.uint8)
    out = vm.forward_bits(net, bits)[0]
    assert out.tolist() == [(0b00001010 >> m) & 1 for m in range(8)]


# --------------------------- layers.py defect fixes ---------------------------- #
def test_defect1_direct_depth1_outputs_match_classes_times_votes():
    net = vm.build_network(12, 2, 1, 9, 3, 2, "direct", seed=3)  # width 9 != 3*2
    for layers in net.branches:
        assert len(layers) == 1 and layers[0].n_gates == 6
        assert layers[0].theta.shape == (6, 8)
    assert net.n_out == 12
    votes = vm.votes_from_out(net, vm.forward_bits(net, np.zeros((12, 5), np.uint8)))
    assert votes.shape == (5, 3)


def test_defect1_matching_width_and_deeper_net_unchanged():
    net = vm.build_network(12, 1, 3, 9, 3, 2, "direct", seed=3)
    assert [layer.n_gates for layer in net.branches[0]] == [9, 9, 6]


def test_defect2_indirect_clipped_stride_uses_effective_k():
    net = vm.build_network(16, 3, 2, 8, 2, 2, "indirect", k_in=8, active_pool=[0, 5, 9, 11], seed=4)
    assert net.k_eff == 4
    assert len(net.gather) == 3 * 4
    assert set(net.gather.tolist()) <= {0, 5, 9, 11}
    for b, layers in enumerate(net.branches):
        for w in (layers[0].wa, layers[0].wb, layers[0].wc):
            assert w.min() >= b * 4 and w.max() < (b + 1) * 4  # never b * 8
    # unclipped case still strides by k_in
    net2 = vm.build_network(16, 2, 2, 8, 2, 2, "indirect", k_in=3, active_pool=list(range(10)), seed=4)
    assert net2.k_eff == 3 and len(net2.gather) == 6
    assert net2.branches[1][0].wa.min() >= 3


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_inputs=0), dict(num_branches=0), dict(depth=0), dict(width=-1),
        dict(num_classes=0), dict(votes_per_class=0), dict(n_inputs=2), dict(mode="bogus"),
        dict(mode="indirect", k_in=4, active_pool=[0, 99]),
        dict(mode="indirect", k_in=4, active_pool=[1, 1, 2, 3]),
        dict(mode="indirect", k_in=4, active_pool=[0, 1]),
        dict(mode="indirect", k_in=0, active_pool=[0, 1, 2]),
        dict(mode="indirect", k_in=4, active_pool=None),
    ],
)
def test_invalid_dims_and_wires_raise(kwargs):
    base = dict(n_inputs=12, num_branches=1, depth=2, width=8, num_classes=2, votes_per_class=2, mode="direct")
    base.update(kwargs)
    with pytest.raises(ValueError):
        vm.build_network(**base)


def test_validate_network_rejects_bad_wires():
    net = vm.build_network(12, 1, 2, 8, 2, 2, "direct", seed=0)
    net.branches[0][0].wa[0] = 99
    with pytest.raises(ValueError):
        vm.validate_network(net)
    net = vm.build_network(12, 1, 2, 8, 2, 2, "direct", seed=0)
    net.branches[0][1].wb[0] = net.branches[0][1].wa[0]
    with pytest.raises(ValueError):
        vm.validate_network(net)


# ------------------------------ fallback logic ------------------------------ #
def test_decide_ties_keep_earlier_class_and_margin():
    v = np.array([[3, 3, 1], [1, 4, 2], [0, 0, 0]], dtype=np.int32)
    pred, margin = vm.decide(v)
    assert pred.tolist() == [0, 1, 0]
    assert margin.tolist() == [0, 2, 0]


def test_margin_fallback_behavior():
    pred = np.array([0, 1, 2, 1])
    margin = np.array([0, 1, 5, 2])
    inc = np.array([3, 3, 3, 3])
    hyb, used = vm.apply_margin_fallback(pred, margin, inc, 2)
    assert hyb.tolist() == [3, 3, 2, 1]
    assert used.tolist() == [False, False, True, True]
    # threshold 0 never falls back
    assert vm.apply_margin_fallback(pred, margin, inc, 0)[0].tolist() == pred.tolist()


def test_calibration_picks_threshold_improving_hybrid():
    pred = np.array([0, 0, 0, 0, 1, 1])
    margin = np.array([0, 0, 5, 5, 0, 5])
    y = np.array([1, 1, 0, 0, 0, 1])  # low-margin net answers wrong, incumbent right
    inc = y.copy()
    thr, acc = vm.calibrate_margin_threshold(pred, margin, inc, y)
    assert thr == 1 and acc == 1.0


def test_encoder_strict_gt_and_eq():
    x = np.array([[0, 1.0], [1, 2.0], [1, 3.0]], dtype=np.float32)
    enc = vm.fit_encoder(x, cat_cols=(0,), min_cat=1)
    bits = enc.encode(x)
    for j in range(enc.n_bits):
        f, k, t = enc.feat[j], enc.kind[j], enc.thr[j]
        exp = (x[:, f] == t) if k == 1 else (x[:, f] > t)
        assert bits[j].tolist() == exp.astype(int).tolist()


# ------------------------- compiled Zen 5 kernels ------------------------- #
@pytest.fixture(scope="module")
def exhaustive_kernels():
    out = {}
    for name, net in vm.build_exhaustive_networks(12).items():
        out[name] = (net, vm.compile_avx512_kernel(net, f"t_{name}", BUILD_DIR))
    return out


@needs_avx512
def test_codegen_emits_ternarylogic_intrinsics():
    net = vm.build_exhaustive_networks(12)["indirect_clipped"]
    src = vm.generate_c_source(net)
    assert "_mm512_ternarylogic_epi32" in src and "immintrin.h" in src


@needs_avx512
def test_compiled_kernel_has_vpternlogd_and_text_within_l1i(exhaustive_kernels):
    for _name, (_net, k) in exhaustive_kernels.items():
        assert k.inspect["vpternlogd_insn_count"] > 0
        assert 0 < k.inspect["text_bytes"] <= vm.L1I_BUDGET_BYTES
        assert k.so_path.parent == Path(BUILD_DIR) and k.so_path.suffix == ".so"


@needs_avx512
@pytest.mark.parametrize("name", ["multilayer_direct", "depth1_direct_width_mismatch", "indirect_clipped"])
def test_exhaustive_truth_table_parity_4096(exhaustive_kernels, name):
    net, k = exhaustive_kernels[name]
    res = vm.exhaustive_parity(net, k, 12)
    assert res["inputs"] == 4096
    assert res["mismatched_samples"] == 0 and res["mismatched_output_bits"] == 0
    assert res["parity_pct"] == 100.0
    assert res["distinct_imm8_used"] == 256  # every 3-input opcode exercised


@needs_avx512
def test_kernel_matches_reference_on_random_nets_and_single_sample():
    rng = np.random.default_rng(0)
    net = vm.build_network(20, 3, 3, 24, 4, 3, "direct", seed=11)
    x = rng.random((700, 6), dtype=np.float32)
    enc = vm.fit_encoder(x, cat_cols=(), max_thr=3)
    net = vm.build_network(enc.n_bits, 3, 3, 24, 4, 3, "direct", seed=11)
    k = vm.compile_avx512_kernel(net, "t_route_small", BUILD_DIR, enc)
    ref_votes = vm.votes_from_out(net, vm.forward_bits(net, enc.encode(x)))
    ref_pred, ref_margin = vm.decide(ref_votes)
    v, p, m = k.route_batch(x)
    assert (v == ref_votes).all() and (p == ref_pred).all() and (m == ref_margin).all()
    for i in range(0, 700, 7):
        r = k.route_one(x[i])
        assert (r[:4] == ref_votes[i]).all() and r[4] == ref_pred[i] and r[5] == ref_margin[i]


# ------------------------------ gate + receipts ------------------------------ #
def test_gate_verdict_logic():
    ok = vm.evaluate_gate(100.0, 0, 20000, 500, 1.0, 0.9, 0.85)
    assert ok["verdict"] == "GO_SHADOW"
    assert vm.evaluate_gate(99.9, 0, 20000, 500, 1.0, 0.9, 0.85)["verdict"] == "STOP"
    assert vm.evaluate_gate(100.0, 1, 20000, 500, 1.0, 0.9, 0.85)["verdict"] == "STOP"
    assert vm.evaluate_gate(100.0, 0, 40000, 500, 1.0, 0.9, 0.85)["verdict"] == "STOP"
    assert vm.evaluate_gate(100.0, 0, 20000, 0, 1.0, 0.9, 0.85)["verdict"] == "STOP"
    assert vm.evaluate_gate(100.0, 0, 20000, 500, 5.0, 0.9, 0.85)["verdict"] == "STOP"
    assert vm.evaluate_gate(100.0, 0, 20000, 500, 1.0, 0.8, 0.85)["verdict"] == "STOP"


def test_safe_hex_avoids_pii_digit_runs():
    h = "a" * 5 + "1" * 14 + "b" * 45
    assert vm.PII_RUN.search(h) and not vm.PII_RUN.search(vm.safe_hex(h))


@pytest.mark.skipif(not JSON_RECEIPT.exists(), reason="receipt not generated yet")
def test_committed_receipt_schema_and_no_pii_runs():
    r = json.loads(JSON_RECEIPT.read_text())
    for key in ("task_id", "verdict", "gate_checks", "dataset", "incumbents", "microclassifier",
                "binary", "exhaustive_parity", "heldout_parity", "latency", "note_speech_gate"):
        assert key in r
    assert r["task_id"] == vm.TASK_ID and r["verdict"] in ("GO_SHADOW", "STOP")
    assert r["verdict"] == ("GO_SHADOW" if all(r["gate_checks"].values()) else "STOP")
    assert r["dataset"]["path"].endswith("uncertainty_shadow.jsonl") and r["dataset"]["rows"] > 0
    assert r["dataset"]["train_rows"] + r["dataset"]["calibration_rows"] + r["dataset"]["heldout_rows"] == r["dataset"]["rows"]
    assert r["binary"]["vpternlogd_insn_count"] > 0 and r["binary"]["text_bytes"] <= 32768
    assert r["exhaustive_parity"]["exhaustive_parity_pct"] == 100.0
    assert r["exhaustive_parity"]["distinct_imm8_covered_over_all_nets"] == 256
    assert r["heldout_parity"]["batch_path_mismatches"] == 0 and r["heldout_parity"]["single_path_mismatches"] == 0
    assert r["latency"]["iters"] >= 10000
    assert r["latency"]["pinned_cpus"] in ([26], [27], [28])
    text = JSON_RECEIPT.read_text()
    assert not re.search(r"\d{12,19}", text)
    assert not re.search(r"\d+\.\d{7,}", text)  # floats rounded to <= 6 decimals


@pytest.mark.skipif(not MD_RECEIPT.exists(), reason="receipt not generated yet")
def test_committed_markdown_receipt():
    md = MD_RECEIPT.read_text()
    assert vm.TASK_ID in md and re.search(r"Verdict: (GO_SHADOW|STOP)", md)
    assert "SPEECH-MACOS-SCREEN-SIDECAR-GATE-1" in md
    assert not re.search(r"\d{12,19}", md)
    assert ".so" not in str(JSON_RECEIPT)
