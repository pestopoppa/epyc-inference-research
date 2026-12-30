from dataclasses import replace
from datetime import datetime, timedelta, timezone
from math import nan
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.kernel_rnd.assay_contracts.assessment import (
    Attempt,
    Exposure,
    Outcome,
    ProofCustody,
    RequestedItem,
    VerifiedLowering,
    assessment_receipt,
    canonical_digest,
)
from scripts.kernel_rnd.assay_contracts.boundaries import boundary_table, boundary_table_digest

FREEZE = datetime(2026, 12, 30, tzinfo=timezone.utc)
BINARY, SCORER, REFERENCE, EVIDENCE = (canonical_digest(i) for i in range(4))
ITEMS = tuple(
    RequestedItem(item, target, canonical_digest({"input": item}))
    for item, target in (("x", "a"), ("y", "a"), ("z", "a"), ("w", "b"))
)
PROOF = ProofCustody(
    BINARY, ("-O2", "-fno-fast-math"), (REFERENCE,),
    (VerifiedLowering("right-aligned causal indexing", EVIDENCE),),
)


def receipt(**changes):
    inputs = {
        "build_frozen_at": FREEZE,
        "dev_pool_exposure": (
            Exposure("dev", ITEMS[1].request_sha256, FREEZE + timedelta(seconds=1)),
            Exposure("dev", ITEMS[0].request_sha256, FREEZE - timedelta(seconds=1)),
        ),
        "requested": ITEMS,
        "scorer_sha256": SCORER,
        "binary_sha256": BINARY,
        "attempts": (
            Attempt("x", 1, Outcome.FAIL), Attempt("y", 1, Outcome.TIMEOUT),
            Attempt("x", 2, Outcome.PASS), Attempt("w", 1, Outcome.PASS),
        ),
        "proof": PROOF,
    }
    return assessment_receipt(**(inputs | changes))


def test_exact_lineage_and_time_order():
    lineage = receipt()["lineage"]
    assert lineage["build_frozen_at"] == "2026-12-30T00:00:00+00:00"
    assert lineage["binary_sha256"] == BINARY
    assert lineage["scorer_sha256"] == SCORER
    assert [row["request_sha256"] for row in lineage["requested"]] == [
        item.request_sha256 for item in ITEMS
    ]
    before, after = lineage["dev_pool_exposure"]
    assert before["observed_at"] < lineage["build_frozen_at"] < after["observed_at"]
    assert before["request_sha256"] == ITEMS[0].request_sha256


def test_target_macro_shares_include_timeout_and_missing_item():
    record = receipt()
    assert record["targets"]["a"] == {
        "requested": 3, "first_attempt_pass": 0, "eventual_pass": 1, "unattempted": 1,
        "first_attempt_success_share": 0, "eventual_success_share": 1 / 3,
    }
    assert record["first_attempt_pass"] == 1
    assert record["eventual_pass"] == 2
    assert record["target_clustered_success_share"] == {
        "first_attempt_success_share": 0.5, "eventual_success_share": (1 / 3 + 1) / 2,
    }


@pytest.mark.parametrize("changes", [
    {"attempts": (Attempt("missing", 1, Outcome.ERROR),)},
    {"attempts": (Attempt("x", 2, Outcome.ERROR),)},
    {"requested": (ITEMS[0], ITEMS[0])},
    {"build_frozen_at": FREEZE.replace(tzinfo=None)},
    {"binary_sha256": REFERENCE},
])
def test_bad_lineage_rejected(changes):
    with pytest.raises(ValueError):
        receipt(**changes)


@pytest.mark.parametrize("changes", [
    {"scorer_sha256": REFERENCE},
    {"requested": (replace(ITEMS[0], request_sha256=REFERENCE), *ITEMS[1:])},
    {"dev_pool_exposure": ()},
    {"proof": replace(PROOF, compiler_flags=PROOF.compiler_flags[::-1])},
    {"proof": replace(PROOF, reference_sha256=(BINARY,))},
    {"proof": replace(PROOF, verified_lowering=(replace(
        PROOF.verified_lowering[0], verification_sha256=BINARY,
    ),))},
])
def test_custody_binding_changes_with_evidence(changes):
    baseline = receipt()["proof_custody"]
    assert receipt(**changes)["proof_custody"]["binding_sha256"] != baseline["binding_sha256"]


def test_tail_and_prime_reductions_detect_truncation():
    for case in boundary_table()[:2]:
        rows, columns = case.shape
        data = [case.inputs[row * columns:(row + 1) * columns] for row in range(rows)]
        assert case.matches(tuple(sum(row) for row in data))
        assert not case.matches(tuple(sum(row[:-2]) for row in data))
        assert not case.matches((nan,) * rows)
    assert [case.shape for case in boundary_table()[:2]] == [(5, 2050), (7, 103)]


def test_causal_and_rotary_edge_shapes():
    mask, rotary = boundary_table()[2:]
    assert mask.expected == (
        1, 1, 1, 0, 0,
        1, 1, 1, 1, 0,
        1, 1, 1, 1, 1,
    )
    assert not mask.matches((0.0, *mask.expected[1:]))
    assert rotary.expected[:2] == (1, 0)
    assert not rotary.matches((*rotary.expected[:6], *rotary.expected[:2], *rotary.expected[8:]))
    assert rotary.matches(tuple(value + 1e-8 for value in rotary.expected))


def test_table_digest_is_canonical_and_binds_tolerance():
    table = boundary_table()
    digest = boundary_table_digest(table)
    assert digest == boundary_table_digest(boundary_table())
    assert digest == boundary_table_digest(table[::-1])
    assert digest != boundary_table_digest((replace(table[0], absolute_tolerance=0), *table[1:]))
    with pytest.raises(ValueError, match="unique"):
        boundary_table_digest((*table, table[0]))
