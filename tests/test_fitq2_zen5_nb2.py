import os
import re

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "fitq2_zen5"))
import run_fitq2_nb2_audit as A


@pytest.fixture(scope="module", autouse=True)
def built():
    A.build()


def test_nb2_zero_zmm_stack_spills():
    sp = A.spill_counts()
    assert sp["fq3_gemv_nb2"]["zmm_stack_refs"] == 0
    assert sp["fq3_gemv_nb2_acc"]["zmm_stack_refs"] == 0
    assert sp["fq3_gemv_nb2"]["vpdpbusd"] > 0  # the kernel really is the VNNI loop
    assert sp["fq3_gemv_nb4"]["zmm_stack_refs"] > 0  # baseline spills, so the gate is meaningful


def test_no_gpu_libs():
    assert A.gpu_libs() == []


@pytest.mark.parametrize("shape", A.SHAPES)
def test_bit_exact_parity(shape):
    p = A.verify(*shape)
    assert p["nb4_eq_oracle"] and p["nb2_eq_oracle"] and p["nb2_eq_nb4"]
    assert p["nb4_y_bitexact"] and p["nb2_y_bitexact"]


def test_odd_tile_tail_covered():
    assert any((n // 16) % 2 for n, _, _ in A.SHAPES)


def test_temp_gate_readable():
    assert 0 < A.temp_c() < 120


def test_receipt_pii_and_rounding():
    if not os.path.exists(A.RECEIPT):
        pytest.skip("receipt not generated yet (--run not executed)")
    with open(A.RECEIPT) as fh:
        txt = fh.read()
    assert "/home" not in txt and os.environ.get("USER", "\0") not in txt and "@" not in txt
    for num in re.findall(r"\d+\.(\d+)", txt):
        assert len(num) <= 6


def test_round_policy():
    assert re.fullmatch(r"\d+\.\d{1,6}", str(round(1.23456789, 6)))
