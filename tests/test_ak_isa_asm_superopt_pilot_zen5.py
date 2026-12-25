"""Offline acceptance suite for AK-ISA-ASM-SUPEROPT-PILOT-1 (no 48T benchmark is run here)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

TEST_DIR = Path(__file__).resolve().parent
HERE = TEST_DIR.parent / "scripts/benchmark/ak_isa_asm_superopt_pilot"
sys.path.insert(0, str(HERE))

import run_ak_isa_asm_superopt_pilot as pilot  # noqa: E402

VALID = [c for c in pilot.CANDIDATE_POOL if not c.negative_control]
NEGATIVE = [c for c in pilot.CANDIDATE_POOL if c.negative_control]
SMOKE_CPUS = "28-31"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return pilot.build(tmp_path_factory.mktemp("zen5_superopt_build"))


@pytest.fixture(scope="module")
def lib(built):
    return pilot.Zen5Lib(built[0])


@pytest.fixture(scope="module")
def oracle():
    return pilot.load_oracle()


@pytest.fixture(scope="module")
def summary(built):
    return pilot.run_verification(built[0])


# ---------------------------------------------------------------- layout / registry

def test_block_layouts_match_ggml(lib):
    assert lib.sizeof(0) == pilot.IQ4_DT.itemsize == 136
    assert lib.sizeof(1) == pilot.Q8K_DT.itemsize == 292
    assert lib.sizeof(2) == pilot.Q1_DT.itemsize == 40
    assert lib.sizeof(3) == pilot.Q80_DT.itemsize == 34


def test_registry_contains_all_baselines_and_candidates(lib):
    iq4 = lib.kernels(pilot.TARGET_IQ4)
    q1 = lib.kernels(pilot.TARGET_Q1)
    for name in ("iq4_xs_ref_avx2", "iq4_xs_ref_opt188", "iq4_xs_scalar"):
        assert name in iq4
    assert "q1_0_ref_avx512_c" in q1
    for cand in pilot.CANDIDATE_POOL:
        assert cand.name in (iq4 if cand.target == pilot.TARGET_IQ4 else q1)
    with pytest.raises(KeyError):
        lib.index(pilot.TARGET_IQ4, "nope")


def test_unsigned_lut_is_kvalues_plus_128():
    assert np.array_equal(pilot.LUT_U8.astype(np.int64) - 128, pilot.KVALUES_IQ4NL)
    assert pilot.LUT_U8.min() >= 1 and pilot.LUT_U8.max() <= 241


# ---------------------------------------------------------------- gate 1: exhaustive 16-bit

def test_fp16_reference_matches_numpy_except_snan():
    words = np.arange(65536, dtype=np.uint16)
    ref = pilot.fp16_to_fp32_bits_ref(words)
    npy = words.view(np.float16).astype(np.float32).view(np.uint32)
    exp, frac = (words >> 10) & 0x1F, words & 0x3FF
    snan = (exp == 31) & (frac != 0) & ((frac & 0x200) == 0)
    assert np.array_equal(ref[~snan], npy[~snan])
    assert np.all(ref[snan] & 0x400000)


def test_fp16_vcvtph2ps_exhaustive(lib):
    words = np.arange(65536, dtype=np.uint16)
    assert np.array_equal(lib.fp16_to_fp32_bits(words), pilot.fp16_to_fp32_bits_ref(words))


def test_exhaustive_gate_pass_and_negative_controls(oracle, lib):
    gate = pilot.gate_exhaustive_16bit(oracle, lib)
    checks = gate["checks"]
    assert gate["verdict"] == "PASS" and gate["negative_controls_rejected"]
    for key in ("fp16_to_fp32_hi16", "fp16_to_fp32_lo16", "iq4_unpack_lo_nibbles", "iq4_unpack_hi_nibbles"):
        assert checks[key]["verdict"] == "PASS" and checks[key]["mismatches"] == 0
        assert checks[key]["count"] == 65536
    assert checks["q1_signmask"]["verdict"] == "PASS" and checks["q1_signmask"]["mismatches"] == 0
    bad = checks["iq4_unpack_neg_control_hi_nibbles"]
    assert bad["verdict"] == "FAIL" and bad["mismatches"] > 0 and bad["first_counterexample"]
    assert checks["q1_signmask_neg_control"]["verdict"] == "FAIL"
    assert checks["q1_signmask_neg_control"]["first_counterexample"]


def test_q1_signdot_one_hot_extracts_each_sign(lib):
    masks = np.arange(65536, dtype=np.uint16)
    for lane in range(16):
        q = np.zeros(16, dtype=np.int8)
        q[lane] = 1
        expected = ((masks.astype(np.int64) >> lane) & 1) * 2 - 1
        assert np.array_equal(lib.q1_signdot16(masks, q), expected)


# ---------------------------------------------------------------- gate 2: loop contracts

def test_loop_contract_lemmas(oracle):
    gate = pilot.gate_loop_contracts(oracle)
    lem = gate["lemmas"]
    assert gate["verdict"] == "PASS"
    assert lem["iq4_unsigned_shift"]["verdict"] == "PASS"
    assert lem["iq4_unsigned_shift"]["checked_vectors"] == 16 * 256
    assert lem["q1_bitmask"]["verdict"] == "PASS"
    assert lem["q1_bitmask"]["checked_vectors"] == 2 * 256
    assert lem["iq4_int32_headroom"]["verdict"] == "PASS"
    for neg in ("iq4_neg_control_no_compensation", "q1_neg_control_no_bias"):
        assert lem[neg]["verdict"] == "FAIL" and lem[neg]["counterexample"]
    assert lem["trip_count_violation"]["verdict"] == "FAIL"
    assert lem["aliasing_violation"]["verdict"] == "FAIL"


def test_headroom_lemma_detects_overflow(oracle):
    contract = oracle.KernelEquivalenceContract(bit_width=16, signed=True, overflow="no_overflow", alignment=1,
                                                non_aliasing=True, loop_bounds=(0, 1))
    lemma = oracle.BitVectorRewriteLemma(("u", "q"), ("mul", "u", "q"), ("mul", "q", "u"),
                                         ((300,), (-128, 127)))
    assert oracle.verify_integer_loop_contract(contract, lemma, trip_count=0)["verdict"] == "FAIL"


# ---------------------------------------------------------------- gate 3: disassembly audit

@pytest.mark.parametrize("cand", pilot.CANDIDATE_POOL, ids=lambda c: c.name)
def test_disassembly_no_spills_and_zmm_vnni(built, cand):
    res = pilot.audit_zen5_disassembly(built[0], cand.name + "_isum")
    assert res["verdict"] == "PASS", res
    assert res["stack_refs"] == 0 and res["vpdpbusd_zmm"] >= 4
    assert res["vpdpbusd_zmm"] == res["vpdpbusd_total"]


SYNTH_OK = """
00001000 <k>:
    1000:\tvmovdqu32 ymm2,YMMWORD PTR [rdi+0x8]
    1006:\tvpdpbusd zmm3,zmm2,ZMMWORD PTR [rsi+0x4]
    100c:\tdec    rcx
    100f:\tjne    1000 <k>
    1011:\tret
"""


def test_audit_parser_accepts_clean_loop():
    assert pilot.audit_disassembly_text(SYNTH_OK)["verdict"] == "PASS"


def test_audit_parser_rejects_spill():
    text = SYNTH_OK.replace("    100c:\tdec    rcx", "    100c:\tvmovdqu64 ZMMWORD PTR [rsp+0x40],zmm3")
    res = pilot.audit_disassembly_text(text)
    assert res["verdict"] == "FAIL" and "spill" in res["reason"]


def test_audit_parser_rejects_ymm_fallback_and_missing_loop():
    res = pilot.audit_disassembly_text(SYNTH_OK.replace("zmm3,zmm2,ZMMWORD", "ymm3,ymm2,YMMWORD"))
    assert res["verdict"] == "FAIL" and "ZMM" in res["reason"]
    assert pilot.audit_disassembly_text(SYNTH_OK.replace("jne    1000", "jne    2000"))["verdict"] == "FAIL"


# ---------------------------------------------------------------- gate 4: exactness + oracle

@pytest.mark.parametrize("cand", VALID, ids=lambda c: c.name)
@pytest.mark.parametrize("M,nb", [(1, 1), (3, 2), (2, 3), (5, 17), (4, 20)])
def test_candidates_bit_exact_every_block(lib, cand, M, nb):
    for q8_min in (-127, -128):
        W, y = pilot.make_data(cand.target, 100 + nb, M, nb, q8_min)
        exact = pilot.isum_ref(cand.target, W, y, M, nb)
        got = lib.matvec_isum(cand.target, cand.name, W, y, M, nb)
        assert np.array_equal(got, exact)
        scalar = lib.matvec_isum(cand.target, pilot.SCALAR[cand.target], W, y, M, nb)
        assert np.array_equal(scalar, exact)


@pytest.mark.parametrize("cand", VALID, ids=lambda c: c.name)
def test_candidates_zero_drift_vs_baselines(lib, cand):
    M, nb = 16, 16
    W, y = pilot.make_data(cand.target, 9, M, nb)
    got = lib.matvec_isum(cand.target, cand.name, W, y, M, nb)
    for base in pilot.BASELINES[cand.target]:
        assert np.array_equal(got, lib.matvec_isum(cand.target, base, W, y, M, nb)), base


def test_baseline_int8_min_hazard_is_documented(lib):
    """Upstream AVX2/opt188 sign tricks are exact only on the q8 quantizer domain [-127, 127]."""
    W, y = pilot.make_iq4_data(3, 4, 4, q8_min=-128)
    y["qs"][:] = -128
    y["bsums"] = y["qs"].astype(np.int32).reshape(4, 16, 16).sum(-1).astype(np.int16)
    exact = pilot.iq4_isum_ref(W, y, 4, 4)
    assert np.array_equal(lib.matvec_isum(0, "iq4_xs_asm_v1_vnni", W, y, 4, 4), exact)
    assert np.array_equal(lib.matvec_isum(0, "iq4_xs_asm_v2_unroll2", W, y, 4, 4), exact)
    assert not np.array_equal(lib.matvec_isum(0, "iq4_xs_ref_opt188", W, y, 4, 4), exact)


@pytest.mark.parametrize("cand", NEGATIVE, ids=lambda c: c.name)
def test_negative_controls_produce_counterexample(lib, cand):
    W, y = pilot.make_data(cand.target, 11, 4, 4)
    exact = pilot.isum_ref(cand.target, W, y, 4, 4)
    rep = pilot.drift_report(lib, cand.target, cand.name, W, y, 4, 4, exact)
    assert rep["mismatches"] > 0
    ce = rep["first_counterexample"]
    assert ce["reference"] != ce["candidate"]


@pytest.mark.parametrize("cand", pilot.CANDIDATE_POOL, ids=lambda c: c.name)
def test_fp64_oracle_ceiling(oracle, lib, cand):
    res = pilot.candidate_numeric_gate(oracle, lib, cand)
    assert res["M"] == 64 and res["K"] == 4096
    if cand.negative_control:
        assert res["verdict"] == "FAIL" and not res["zero_int32_drift"]
        assert all(c["verdict"] == "FAIL" for c in res["fp64_ceiling"].values())
    else:
        assert res["verdict"] == "PASS" and res["zero_int32_drift"]
        for ceil in res["fp64_ceiling"].values():
            assert ceil["verdict"] == "PASS" and ceil["exceeded_metrics"] == []


def test_iq4_candidate_is_correctly_rounded_fp64_epilogue(lib):
    W, y, nb, _exact, inputs, reference = pilot.oracle_problem(pilot.TARGET_IQ4, 8, 4096)
    ref = reference(*inputs).astype(np.float32)
    got = lib.matvec(pilot.TARGET_IQ4, "iq4_xs_asm_v2_unroll2", W, y, 8, nb)
    assert np.array_equal(got, ref)


def test_q1_candidate_float_bit_identical_to_baseline(lib):
    W, y = pilot.make_q1_data(12, 32, 16)
    a = lib.matvec(pilot.TARGET_Q1, "q1_0_ref_avx512_c", W, y, 32, 16)
    b = lib.matvec(pilot.TARGET_Q1, "q1_0_asm_v1_vnni", W, y, 32, 16)
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))


# ---------------------------------------------------------------- gate 5: canaries

@pytest.mark.parametrize("cand", pilot.CANDIDATE_POOL, ids=lambda c: c.name)
def test_canary_and_nan_prefill(lib, cand):
    res = pilot.candidate_canary_gate(lib, cand.name, cand.target)
    assert res["verdict"] == "PASS", res


def test_canary_detects_clobber():
    buf = pilot.canary_buffer(8)
    assert pilot.canary_intact(buf, 8)
    assert np.all(buf[16:24] == pilot.NAN_FILL)
    buf[24] = 0
    assert not pilot.canary_intact(buf, 8)


def test_guarded_copy_preserves_data():
    arr = np.arange(1000, dtype=np.int32)
    g = pilot.guarded_copy(arr)
    assert np.array_equal(g, arr)


# ---------------------------------------------------------------- search + end-to-end

def test_untrusted_search_is_bounded_and_deterministic():
    assert len(pilot.untrusted_search(2, seed=1)) == 2
    assert pilot.untrusted_search(3, seed=7) == pilot.untrusted_search(3, seed=7)
    assert set(pilot.untrusted_search(99)) == set(pilot.CANDIDATE_POOL)
    assert pilot.untrusted_search(0) == []


def test_run_verification_end_to_end(summary):
    assert summary["verdict"] == "PASS" and summary["layout_ok"]
    assert sorted(summary["accepted"]) == sorted(c.name for c in VALID)
    assert sorted(summary["rejected"]) == sorted(c.name for c in NEGATIVE)
    assert summary["negative_controls_rejected"] and summary["valid_candidates_accepted"]
    for rep in summary["candidates"]:
        if rep["negative_control"]:
            assert rep["counterexample"] is not None


def test_verify_only_cli_writes_pii_clean_summary(built, tmp_path):
    proc = subprocess.run([sys.executable, str(HERE / "run_ak_isa_asm_superopt_pilot.py"), "--verify-only",
                           "--out-dir", str(tmp_path)], check=False, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip().splitlines()[-1])["verdict"] == "PASS"
    text = (tmp_path / pilot.VERIFY_JSON).read_text()
    assert json.loads(text)["verdict"] == "PASS"
    assert pilot.pii_findings(text) == []


def test_cli_requires_mode():
    with pytest.raises(SystemExit):
        pilot.parse_args([])
    assert pilot.parse_args(["--bench"]).cpus == "48-95"


# ---------------------------------------------------------------- bench plumbing (no 48T run)

def test_bench_binary_smoke_single_and_four_core(built):
    bench = built[1]
    for threads in (1, 4):
        row = pilot.run_abba(bench, pilot.TARGET_IQ4, "iq4_xs_ref_opt188", "iq4_xs_asm_v2_unroll2",
                             M=32, K=1024, threads=threads, cpus=SMOKE_CPUS, rounds=1, reps=2)
        assert row["isum_drift"] == 0 and row["threads"] == threads and row["a_median_ns"] > 0
    row = pilot.run_abba(bench, pilot.TARGET_Q1, "q1_0_ref_avx512_c", "q1_0_asm_v1_vnni",
                         M=33, K=1280, threads=1, cpus=SMOKE_CPUS, rounds=1, reps=2)
    assert row["isum_drift"] == 0


def test_bench_binary_detects_neg_control_drift(built):
    row = pilot.run_abba(built[1], pilot.TARGET_Q1, "q1_0_ref_avx512_c", "q1_0_asm_neg_control_buggy",
                         M=8, K=512, threads=1, cpus=SMOKE_CPUS, rounds=1, reps=1)
    assert row["isum_drift"] > 0


def test_go_verdict_logic():
    def row(t, b, s, d=0):
        return {"target": t, "b": b, "paired_speedup": s, "median_speedup": s, "isum_drift": d}
    rows = [row("iq4_xs", "v1", 1.10), row("iq4_xs", "v1", 1.06), row("q1_0", "q", 1.02)]
    v = pilot.go_verdict(rows, verified=True)
    assert v["verdict"] == "GO" and v["per_target"]["iq4_xs"]["verdict"] == "GO"
    assert v["per_target"]["q1_0"]["verdict"] == "NO_GO"
    assert pilot.go_verdict(rows, verified=False)["verdict"] == "NO_GO"
    assert pilot.go_verdict([row("iq4_xs", "v1", 2.0, d=1)], verified=True)["verdict"] == "NO_GO"


def test_thermal_reader_and_gate(tmp_path):
    node = tmp_path / "hwmon3"
    node.mkdir()
    (node / "name").write_text("k10temp\n")
    (node / "temp1_input").write_text("61250\n")
    other = tmp_path / "hwmon0"
    other.mkdir()
    (other / "name").write_text("nvme\n")
    (other / "temp1_input").write_text("99000\n")
    assert pilot.read_k10temp(tmp_path) == pytest.approx(61.25)
    assert pilot.wait_for_thermal(75.0, 0, reader=lambda: 61.0)["ok"]
    assert not pilot.wait_for_thermal(75.0, 0, poll_s=0, reader=lambda: 90.0)["ok"]


def test_perf_csv_parser():
    text = "123,,cycles,1,100.00,,\n<not supported>,,LLC-loads,0,0.00,,\n456,,instructions,1,100.00,,\n"
    c = pilot.parse_perf_csv(text)
    assert c["cycles"] == 123.0 and c["instructions"] == 456.0 and c["LLC-loads"] is None


# ---------------------------------------------------------------- PII + provenance

def test_pii_detector_and_compaction(tmp_path):
    bare = int("1" * 12)
    assert pilot.pii_findings(json.dumps({"x": bare}))
    clean = pilot.compact({"x": bare, "f": 0.123456789, "big": float(bare) * 3, "ok": 42})
    assert pilot.pii_findings(json.dumps(clean)) == []
    assert clean["ok"] == 42
    with pytest.raises(ValueError):
        pilot.dump_json({"x": "id-" + "7" * 13}, tmp_path / "r.json")


def test_receipt_shape_is_pii_clean(summary, tmp_path):
    rows = [{"shape": "smoke", "target": "iq4_xs", "a": "iq4_xs_ref_opt188", "b": "iq4_xs_asm_v1_vnni",
             "paired_speedup": 1.07, "median_speedup": 1.08, "isum_drift": 0, "a_median_ns": 1.0e5,
             "b_median_ns": 9.3e4}]
    receipt = {"schema": pilot.SCHEMA, "decision": pilot.go_verdict(rows, True), "abba": rows,
               "verification": pilot.summarize_verification(summary)}
    text = pilot.dump_json(receipt, tmp_path / pilot.RECEIPT_JSON)
    assert pilot.pii_findings(text) == []
    assert json.loads(text)["decision"]["verdict"] == "GO"


@pytest.mark.parametrize("name", ["zen5_asm_kernels.c", "zen5_asm_kernels.h", "run_ak_isa_asm_superopt_pilot.py",
                                  "test_ak_isa_asm_superopt_pilot_zen5.py"])
def test_sources_have_no_long_digit_runs_or_foreign_provenance(name):
    text = (TEST_DIR / name if (TEST_DIR / name).exists() else HERE / name).read_text()
    assert pilot.pii_findings(text) == []
    banned = ("llm" + ".asm", "ale" + "sha")
    assert not any(b in text.lower() for b in banned)
