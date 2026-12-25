import json
from dataclasses import replace

import numpy as np
import pytest

from scripts.analysis.ak_nocompiler_cert_fp64_oracle import (
    BitVectorRewriteLemma,
    KernelEquivalenceContract,
    emit_accumulator_precision_receipt,
    evaluate_fp64_oracle_ceiling,
    round_fp32_to_bf16_bits,
    verify_exhaustive_16bit,
    verify_integer_loop_contract,
)


@pytest.mark.parametrize("format,fraction_bits", [("bf16", 7), ("fp16", 10)])
def test_exhaustive_categories(format, fraction_bits):
    report = verify_exhaustive_16bit(format, np.copy, np.copy)
    fraction_count = 1 << fraction_bits
    assert report["verdict"] == "PASS"
    assert report["count"] == 65536
    assert {name: row["count"] for name, row in report["categories"].items()} == {
        "normal": 65536 - 4 * fraction_count,
        "subnormal": 2 * (fraction_count - 1),
        "+zero": 1, "-zero": 1, "+inf": 1, "-inf": 1,
        "qnan": fraction_count, "snan": fraction_count - 2,
    }
    assert all(row["mismatches"] == 0 for row in report["categories"].values())


def test_r7_fixed_operand_catches_one_ulp_rounding_defect():
    # 2**-8 puts the sum with 1 exactly halfway to the next BF16.
    def add(words):
        with np.errstate(invalid="ignore"):
            return (words.astype(np.uint32) << 16).view(np.float32) + np.float32(2**-8)

    def reference(words):
        bits = add(words).view(np.uint32)
        high = (bits >> 16).astype(np.uint16)
        low = bits & 0xFFFF
        increment = (low > 0x8000) | ((low == 0x8000) & ((high & 1) != 0))
        return np.where(np.isnan(bits.view(np.float32)), high | 0x40, high + increment)

    def candidate(words):
        result = round_fp32_to_bf16_bits(add(words))
        result[words == 0x3F80] += 1
        return result

    assert verify_exhaustive_16bit("bf16", reference,
                                    lambda words: round_fp32_to_bf16_bits(add(words)))["verdict"] == "PASS"
    report = verify_exhaustive_16bit("bf16", reference, candidate)
    assert report["verdict"] == "FAIL"
    assert report["mismatches"] == report["categories"]["normal"]["mismatches"] == 1
    assert report["worst_ulp"] == 1
    assert report["worst_abs_error"] == 2**-7
    assert report["first_counterexample"] == {
        "input": 0x3F80, "reference": 0x3F80, "candidate": 0x3F81,
    }


def test_exhaustive_detects_signed_zero_and_nan_payload_changes():
    def candidate(words):
        words[0x8000] = 0
        words[0x7C01] = 0x7E01
        return words

    report = verify_exhaustive_16bit("fp16", np.copy, candidate)
    assert report["verdict"] == "FAIL"
    assert report["categories"]["-zero"]["mismatches"] == 1
    assert report["categories"]["snan"]["nonfinite_mismatches"] == 1


def contract(**changes):
    return replace(KernelEquivalenceContract(
        bit_width=4, signed=True, overflow="no_overflow",
        alignment=16, non_aliasing=True, loop_bounds=(0, 64), loop_multiple=4,
    ), **changes)


def test_integer_rewrite_and_contract_preconditions():
    lemma = BitVectorRewriteLemma(("x",), ("add", "x", "x"), ("mul", "x", 2))
    options = {"trip_count": 16, "regions": ((0, 32), (32, 32))}
    report = verify_integer_loop_contract(contract(overflow="wrap"), lemma, **options)
    assert (report["verdict"], report["coverage"], report["checked_vectors"]) == ("PASS", "exhaustive", 16)

    bounded = replace(lemma, domains=(range(-4, 4),))
    report = verify_integer_loop_contract(contract(), bounded, **options)
    assert (report["verdict"], report["coverage"], report["checked_vectors"]) == ("PASS", "explicit_domains", 8)
    for invalid in (
        {"trip_count": 15}, {"trip_count": 68}, {"regions": ((1, 16),)},
        {"regions": ((0, 32), (16, 32))},
    ):
        result = verify_integer_loop_contract(contract(), bounded, **(options | invalid))
        assert result["verdict"] == "FAIL"
        assert result["checked_vectors"] == 0


@pytest.mark.parametrize(("expression", "domains", "reason"), [
    (("sub", ("add", "x", 1), 1), ((7,),), "signed overflow"),
    (("div", "x", 0), ((1,),), "division by zero"),
    (("shl", "x", "x"), ((4,),), "shift count outside word width"),
    (("shl", "x", 1), ((-1,),), "negative signed left shift"),
    (("rem", "x", -1), ((-8,),), "signed overflow"),
])
def test_integer_undefined_intermediate_fails_closed(expression, domains, reason):
    lemma = BitVectorRewriteLemma(("x",), "x", expression, domains)
    report = verify_integer_loop_contract(contract(), lemma, trip_count=4)
    assert report["verdict"] == "FAIL"
    assert report["reason"] == reason
    assert report["counterexample"]["side"] == "candidate"
    assert report["counterexample"]["inputs"] == {"x": domains[0][0]}


def test_integer_boundary_scope_and_budget():
    lemma = BitVectorRewriteLemma(("x",), "x", ("or", "x", 0))
    assert verify_integer_loop_contract(contract(bit_width=64), lemma, trip_count=0)["coverage"] == "boundary"
    assert verify_integer_loop_contract(contract(), lemma, trip_count=0, max_vectors=15)["verdict"] == "FAIL"


def test_oracle_ceiling():
    data = np.array([1.0, 2**-24], dtype=np.float32)
    baseline = data.sum()
    better = 1.0 + 2**-24
    worse = 1.0 - 2**-23

    def reference(x):
        assert x.dtype == np.float64
        return np.sum(x)

    passed = evaluate_fp64_oracle_ceiling(reference, (data,), baseline, better)
    assert passed["verdict"] == "PASS"
    assert passed["eager_baseline_errors"] == {
        "max_abs": 2**-24, "rmse": 2**-24, "max_rel": 2**-24 / better, "max_ulp": 2**28,
    }
    assert all(value == 0 for value in passed["candidate_errors"].values())
    failed = evaluate_fp64_oracle_ceiling(reference, (data,), baseline, worse, tol=0.1)
    assert failed["verdict"] == "FAIL"
    assert set(failed["exceeded_metrics"]) == {"max_abs", "rmse", "max_rel", "max_ulp"}
    assert evaluate_fp64_oracle_ceiling(reference, (data,), baseline, baseline)["verdict"] == "PASS"
    assert evaluate_fp64_oracle_ceiling(reference, (data,), better, baseline, tol=1.0)["verdict"] == "FAIL"


def test_oracle_exact_ulp_ceiling_and_invalid_outputs():
    ref = np.float64(1)
    next_value = np.nextafter(ref, np.inf)
    next_next = np.nextafter(next_value, np.inf)

    def identity(value):
        return value

    assert evaluate_fp64_oracle_ceiling(
        identity, (ref,), next_value, next_next, tol=1.0,
    )["verdict"] == "PASS"
    for baseline, candidate in ((ref, [1.0]), (np.inf, ref), (ref, np.nan)):
        report = evaluate_fp64_oracle_ceiling(identity, (ref,), baseline, candidate)
        assert report["verdict"] == "FAIL"
        assert "reason" in report


def test_accumulator_precision_receipt():
    report = emit_accumulator_precision_receipt((3, 30, 300))
    assert report["schema"] == "epyc.ak_accumulator_precision_receipt.v1"
    assert report["verdict"] == "PASS"
    assert report["accumulator_provenance"]["declared_precision"] == "fp32"
    assert report["accumulator_provenance"]["rounding"] == "nearest_even_per_add"
    for operation in ("reduction", "dot_product"):
        rows = [row for row in report["rows"] if row["operation"] == operation]
        assert [row["length"] for row in rows] == [3, 30, 300]
        for row in rows:
            assert row["absolute_error"]["fp32"] == 0
            assert row["sum_abs_terms"] > row["fp64_reference"] > 0
            assert row["drift_from_fp32"]["fp16"] < 0
            assert row["drift_from_fp32"]["bf16"] < 0
        assert rows[-1]["absolute_error"]["fp16"] > rows[0]["absolute_error"]["fp16"]
    assert emit_accumulator_precision_receipt((3, 30), accumulator_precision="fp16")["verdict"] == "FAIL"
    assert json.loads(json.dumps(report, allow_nan=False)) == report
