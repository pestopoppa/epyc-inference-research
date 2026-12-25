"""DS41-C69: carried-forward lineage serving floor (operator directive 2026-09-28).

Synthetic rates only: `serving._measure_once` is replaced, no server is launched.
"""
from __future__ import annotations

from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import time

import pytest

from ..controller import experiments
from . import anchor, claim, run, serving
from ..loop_test_support.resolved_recipe_fixtures import BUILD, _artifacts, _resolve

MODE = {"instrument": serving.MATCHED_INSTRUMENT, "pairs": 5}
TIP = "a1faab471e83be12398fc4da57a4c7a7e3f75d77"
OLD = "00d118d44b0000000000000000000000000000aa"
REQUESTS = (("p", b'{"prompt":[1],"n_predict":8}'),)


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(claim, "DEVICE_LOCK", tmp_path / "mi210.lock")
    calls = []

    def measure(recipe, build, port, *, evidence, **kwargs):
        calls.append(str(build))
        now = time.time()
        evidence.append({"schema": serving.RESIDENCY_SCHEMA, "backend": "cpu",
                         "status": "not_applicable", "window_start": now,
                         "window_end": now, "samples": 0})
        return 10 + len(calls) / 1000  # monotone: no modulo discontinuity for the AKX-FLOOR-REMEASURE-1 outlier guard
    monkeypatch.setattr(serving, "_measure_once", measure)
    return calls


def _recipe(name="matched", np=1):
    return serving.Recipe(name=name, model="/fixture-model", device="none", ngl=0, np=np, temperature=0.6)


def _launch(recipe, build):
    """A resolved CPU launch whose executable/DSO digests are distinct per build: a
    source treatment moves the execution identity and nothing else in the frame."""
    import hashlib
    artifacts = _artifacts(recipe, build=Path(build))
    marker = hashlib.sha256(str(build).encode()).hexdigest()
    artifacts["executable"]["sha256"] = marker
    artifacts["dsos"][0]["sha256"] = marker
    return _resolve(recipe, backend="cpu", build=Path(build), artifacts=artifacts)


def _calibrated(store, recipe, build):
    """Calibrate and file one immutable floor under `build`'s execution identity."""
    launch = _launch(recipe, build)
    row = serving.calibrate_floor(recipe, Path(build), samples=24, resolved_recipe=launch,
                                  frozen_requests=REQUESTS, **MODE)
    floor_store = run._source_floor_store(store, recipe, launch,
                                          instrument=serving.MATCHED_INSTRUMENT)
    path = run._write_new_source_floor(floor_store, recipe, launch, row,
                                       frozen_requests=REQUESTS,
                                       instrument=serving.MATCHED_INSTRUMENT, pairs=5)
    return launch, json.loads(Path(path).read_text()), Path(path)


def _iso(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")


def _aa(store, recipe, *, effect_pct, recorded_at, commit=TIP, excursion=False,
        passed=True, recipe_hash=None):
    """File one anchor-guard verdict exactly as `run.verify_anchor` does."""
    comparison = {"schema": "epyc.autokernel.serving_ab.v2", "pairs": 5,
                  "recipe_hash": recipe_hash or recipe.recipe_hash,
                  "request_digest": serving.request_digest(recipe, REQUESTS),
                  "measurement_plan": serving._matched_plan(5), "effect_pct": effect_pct}
    verdict = anchor.AnchorVerdict(
        passed=passed, champion_commit=commit, anchor="/store/anchor-gen-004",
        effect_pct=effect_pct, noise_floor_pct=5.525,
        surface="serving:" + recipe.name, pairs=5,
        detail=f"fixture A/A {effect_pct:+.3f}% at {recorded_at}", excursion=excursion,
        evidence={"comparison": comparison})
    with experiments.ExperimentStore(store) as memory:
        assert memory.record(verdict.to_attempt(), epoch="fixture-epoch",
                             recorded_at=recorded_at, campaign_id="ak-loop")


def _select(store, recipe, launch, **kwargs):
    kwargs.setdefault("anchor_commits", (TIP,))
    return run._select_source_floor(store, recipe, launch, frozen_requests=REQUESTS,
                                    instrument=serving.MATCHED_INSTRUMENT, pairs=5, **kwargs)


def _later(row, seconds=60):
    return _iso(row["residency"]["window_end"] + seconds)


def test_carry_admitted_on_same_recipe_with_fresh_in_floor_aa_and_compare_admits_it(tmp_path):
    recipe = _recipe()
    _parent, row, parent_path = _calibrated(tmp_path, recipe, "/parent")
    _aa(tmp_path, recipe, effect_pct=-row["floor_pct"] / 2, recorded_at=_later(row))
    tip = _launch(recipe, BUILD)
    floor_store, reading, carry = _select(tmp_path, recipe, tip)

    assert reading.provenance == run.FLOOR_CARRY_PROVENANCE == "carried_forward"
    assert reading.row == row and reading.floor_pct == row["floor_pct"]
    assert reading.path == parent_path
    assert run._gate_floor(reading) == (row["floor_pct"], serving.UNIT_PROCESS)
    assert carry["schema"] == run.FLOOR_CARRY_SCHEMA
    assert carry["parent_floor_path"] == str(parent_path)
    assert carry["parent_content_sha256"] == row["content_sha256"]
    assert carry["parent_execution_digest"] == _parent.execution_digest
    import hashlib
    assert carry["parent_floor_sha256"] == hashlib.sha256(parent_path.read_bytes()).hexdigest()
    assert carry["aa_status"] == "anchor_verified" and carry["aa_attempt_id"]
    assert carry["anchor_execution_digest"] == tip.execution_digest
    # Read-only: nothing is filed under the tip's own identity directory.
    assert floor_store == run._source_floor_store(tmp_path, recipe, tip,
                                                  instrument=serving.MATCHED_INSTRUMENT)
    assert not floor_store.exists()

    # serving.compare admits the carried floor under the same frame revalidation it
    # applies to the COR fallback: the tip arm as anchor, a new source build as candidate.
    out = serving.compare(recipe, BUILD, Path("/candidate"), pairs=5,
                          floor_pct=reading.floor_pct, floor_unit=reading.unit,
                          floor_record=reading.row, instrument=serving.MATCHED_INSTRUMENT,
                          anchor_resolved_recipe=tip,
                          candidate_resolved_recipe=_launch(recipe, "/candidate"),
                          frozen_requests=REQUESTS,
                          floor_request_digest=reading.request_digest)
    assert out["floor_sha256"] == row["content_sha256"]
    assert out["decisive"] == (abs(out["effect"]) * 100 >= row["floor_pct"])


def test_aa_outside_the_carried_floor_counts_as_an_excursion(tmp_path):
    """DS41-C79: an above-floor row is ONE excursion whatever its guard status -- a lone
    one admits the carry, a second refuses it."""
    recipe = _recipe()
    _parent, row, _path = _calibrated(tmp_path, recipe, "/parent")
    _aa(tmp_path, recipe, effect_pct=row["floor_pct"] + 0.5, recorded_at=_later(row))
    _store, reading, carry = _select(tmp_path, recipe, _launch(recipe, BUILD))
    assert reading.provenance == run.FLOOR_CARRY_PROVENANCE and carry["aa_excursions"] == 1
    _aa(tmp_path, recipe, effect_pct=-(row["floor_pct"] + 0.5), recorded_at=_later(row, 90))
    _store, reading, carry = _select(tmp_path, recipe, _launch(recipe, BUILD))
    assert reading.floor_pct is None and reading.provenance == "absent" and carry is None


def test_single_excursion_is_admitted(tmp_path):
    """DS41-C79, operator 2026-09-30: one excursion is a single sample (the live
    2026-09-29 case: a hash-proven -2.145% A/A against a 1.876% floor)."""
    recipe = _recipe()
    _parent, row, parent_path = _calibrated(tmp_path, recipe, "/parent")
    _aa(tmp_path, recipe, effect_pct=-(row["floor_pct"] + 0.3), recorded_at=_later(row),
        excursion=True)
    _store, reading, carry = _select(tmp_path, recipe, _launch(recipe, BUILD))
    assert reading.provenance == run.FLOOR_CARRY_PROVENANCE
    assert reading.path == parent_path and reading.floor_pct == row["floor_pct"]
    assert carry["aa_status"] == "anchor_guard_excursion"
    assert carry["aa_rows_considered"] == 1 and carry["aa_excursions"] == 1


def test_two_excursions_refuse(tmp_path):
    """DS41-C79: two above-floor A/As on the current anchor persist -- refuse."""
    recipe = _recipe()
    _parent, row, _path = _calibrated(tmp_path, recipe, "/parent")
    _aa(tmp_path, recipe, effect_pct=row["floor_pct"] + 1, recorded_at=_later(row, 60),
        excursion=True)
    _aa(tmp_path, recipe, effect_pct=-(row["floor_pct"] + 1), recorded_at=_later(row, 120),
        excursion=True)
    carried, reason = run._carry_forward_floor(
        tmp_path, recipe, _launch(recipe, BUILD), frozen_requests=REQUESTS,
        instrument=serving.MATCHED_INSTRUMENT, pairs=5, anchor_commits=(TIP,))
    assert carried is None and "two excursions refuse" in reason and "DS41-C79" in reason
    _store, reading, carry = _select(tmp_path, recipe, _launch(recipe, BUILD))
    assert reading.floor_pct is None and reading.provenance == "absent" and carry is None


def test_one_excursion_among_in_floor_rows_is_admitted(tmp_path):
    recipe = _recipe()
    _parent, row, parent_path = _calibrated(tmp_path, recipe, "/parent")
    _aa(tmp_path, recipe, effect_pct=0.0, recorded_at=_later(row, 60))
    _aa(tmp_path, recipe, effect_pct=row["floor_pct"] + 1, recorded_at=_later(row, 120),
        excursion=True)
    _aa(tmp_path, recipe, effect_pct=-row["floor_pct"] / 2, recorded_at=_later(row, 180))
    _store, reading, carry = _select(tmp_path, recipe, _launch(recipe, BUILD))
    assert reading.provenance == run.FLOOR_CARRY_PROVENANCE and reading.path == parent_path
    assert carry["aa_rows_considered"] == 3 and carry["aa_excursions"] == 1
    # The newest row is still the one the carry record names.
    assert carry["aa_status"] == "anchor_verified"
    assert carry["aa_effect_pct"] == pytest.approx(-row["floor_pct"] / 2)


def test_a_failed_guard_row_still_refuses_outright(tmp_path):
    """C79 relaxes the noise rule only: an `anchor_mismatch` (the run-ending verdict)
    is no usable A/A sample and refuses on its own, even inside the floor."""
    recipe = _recipe()
    _parent, row, _path = _calibrated(tmp_path, recipe, "/parent")
    _aa(tmp_path, recipe, effect_pct=0.0, recorded_at=_later(row, 60))
    _aa(tmp_path, recipe, effect_pct=0.0, recorded_at=_later(row, 120), passed=False)
    _store, reading, carry = _select(tmp_path, recipe, _launch(recipe, BUILD))
    assert reading.floor_pct is None and carry is None


def test_no_aa_newer_than_the_floor_still_carries(tmp_path):
    """DS41-C87, operator 2026-09-30: an absent A/A on the new anchor is not a
    contradiction; refusing it recalibrated every fresh anchor generation (~2.7 h)."""
    recipe = _recipe()
    _parent, row, _path = _calibrated(tmp_path, recipe, "/parent")
    _aa(tmp_path, recipe, effect_pct=0.0, recorded_at=_later(row, -3600))
    _store, reading, carry = _select(tmp_path, recipe, _launch(recipe, BUILD))
    assert reading.floor_pct == row["floor_pct"]
    assert carry["aa_rows_considered"] == 0 and carry["aa_attempt_id"] is None
    assert carry["aa_effect_pct"] is None and carry["aa_excursions"] == 0
    # ... but no experiment store at all is still refused.
    (tmp_path / "experiments.db").unlink()
    for side in ("experiments.db-wal", "experiments.db-shm"):
        (tmp_path / side).unlink(missing_ok=True)
    assert _select(tmp_path, recipe, _launch(recipe, BUILD))[1].floor_pct is None


def test_aas_for_another_commit_or_recipe_are_not_evidence(tmp_path):
    """They neither support nor contradict this anchor's carry (DS41-C87: absent
    evidence carries); two above-floor ones for ANOTHER commit must not refuse it."""
    recipe = _recipe()
    _parent, row, _path = _calibrated(tmp_path, recipe, "/parent")
    far = row["floor_pct"] * 3
    _aa(tmp_path, recipe, effect_pct=far, recorded_at=_later(row), commit=OLD)
    _aa(tmp_path, recipe, effect_pct=far, recorded_at=_later(row, 90),
        recipe_hash="f" * 64)
    _store, reading, carry = _select(tmp_path, recipe, _launch(recipe, BUILD))
    assert reading.floor_pct == row["floor_pct"] and carry["aa_rows_considered"] == 0


def test_refused_across_a_runtime_recipe_hash_change(tmp_path):
    before = _recipe()
    after = serving.Recipe(name="matched", model="/fixture-model", device="none", ngl=0,
                           np=1, threads=4, temperature=0.6)  # an adopted runtime recipe (cpu-half)
    assert after.recipe_hash != before.recipe_hash
    _parent, row, parent_path = _calibrated(tmp_path, before, "/parent")
    _aa(tmp_path, before, effect_pct=0.0, recorded_at=_later(row))
    _aa(tmp_path, after, effect_pct=0.0, recorded_at=_later(row, 90))
    tip_after = _launch(after, BUILD)
    # No lineage under the new recipe hash: nothing to carry.
    _store, reading, carry = _select(tmp_path, after, tip_after)
    assert reading.floor_pct is None and carry is None
    # A pre-adoption floor copied under the new hash is still refused on its sealed identity.
    smuggled = (tmp_path / "runtime-source-floors" / after.recipe_hash
                / parent_path.parent.name / serving.floor_path(
                    Path(), after, frozen_requests=REQUESTS, **MODE).name)
    smuggled.parent.mkdir(parents=True)
    smuggled.write_bytes(parent_path.read_bytes())
    _store, reading, carry = _select(tmp_path, after, tip_after)
    assert reading.floor_pct is None and carry is None


def test_refused_for_a_non_matched_instrument(tmp_path):
    recipe = _recipe()
    _parent, row, _path = _calibrated(tmp_path, recipe, "/parent")
    _aa(tmp_path, recipe, effect_pct=0.0, recorded_at=_later(row))
    tip = _launch(recipe, BUILD)
    carried, reason = run._carry_forward_floor(
        tmp_path, recipe, tip, frozen_requests=REQUESTS,
        instrument=serving.LEGACY_INSTRUMENT, pairs=5, anchor_commits=(TIP,))
    assert carried is None and "matched instrument" in reason
    _store, reading, carry = run._select_source_floor(
        tmp_path, recipe, tip, frozen_requests=REQUESTS,
        instrument=serving.LEGACY_INSTRUMENT, pairs=5, anchor_commits=(TIP,))
    assert reading.floor_pct is None and carry is None


def test_only_the_newest_lineage_floor_is_considered(tmp_path):
    recipe = _recipe()
    _older, older_row, _p1 = _calibrated(tmp_path, recipe, "/older")
    _newer, newer_row, newer_path = _calibrated(tmp_path, recipe, "/newer")
    assert newer_row["residency"]["window_end"] >= older_row["residency"]["window_end"]
    _aa(tmp_path, recipe, effect_pct=0.0, recorded_at=_later(newer_row))
    _store, reading, carry = _select(tmp_path, recipe, _launch(recipe, BUILD))
    assert reading.path == newer_path and carry["parent_floor_path"] == str(newer_path)


def test_ordinary_exact_floor_path_is_unchanged(tmp_path):
    recipe = _recipe()
    _parent, row, _path = _calibrated(tmp_path, recipe, "/parent")
    _aa(tmp_path, recipe, effect_pct=0.0, recorded_at=_later(row))
    tip, exact_row, exact_path = _calibrated(tmp_path, recipe, BUILD)
    _store, reading, carry = _select(tmp_path, recipe, tip)
    assert reading.provenance == "verified" and carry is None
    assert reading.path == exact_path and reading.row == exact_row
    assert run._load_source_floor(tmp_path, recipe, tip, frozen_requests=REQUESTS,
                                  instrument=serving.MATCHED_INSTRUMENT,
                                  pairs=5)[1].row == reading.row


def test_cor_floor_still_precedes_the_carry(tmp_path, monkeypatch):
    recipe = _recipe()
    _parent, row, _path = _calibrated(tmp_path, recipe, "/parent")
    _aa(tmp_path, recipe, effect_pct=0.0, recorded_at=_later(row))
    cor, cor_row, cor_path = _calibrated(tmp_path, recipe, "/cor")
    monkeypatch.setattr(run, "_cpu_arm", lambda _launch, build: cor)
    _store, reading, carry = _select(tmp_path, recipe, _launch(recipe, BUILD),
                                     cor_build=Path("/cor"))
    assert reading.provenance == "verified" and carry is None and reading.path == cor_path


def test_flag_disables_the_carry(tmp_path):
    recipe = _recipe()
    _parent, row, _path = _calibrated(tmp_path, recipe, "/parent")
    _aa(tmp_path, recipe, effect_pct=0.0, recorded_at=_later(row))
    _store, reading, carry = _select(tmp_path, recipe, _launch(recipe, BUILD),
                                     carry_forward=False)
    assert reading.floor_pct is None and reading.provenance == "absent" and carry is None
    # Both floor-selection sites in the loop honour the CLI escape hatch.
    source = inspect.getsource(run._main)
    assert source.count("carry_forward=args.floor_carry_forward") == 2


def test_cli_exposes_the_escape_hatch(capsys):
    with pytest.raises(SystemExit):
        run.main(["--help"])
    assert "--no-floor-carry-forward" in capsys.readouterr().out


# ---------------------------------------------------------------------------------
# AKX-FLOOR-REMEASURE-1 (B): a floor SEALED WITHOUT the outlier guard and >3x the
# lineage's own previous sealed matched floor must not carry -- remeasure instead.
# ---------------------------------------------------------------------------------

def _sealed_without_guard(row):
    """Simulate a floor sealed BEFORE `serving._apply_outlier_guard` existed (or by its
    old, MAD-driven v1 semantics): no proof it ever screened its A/A pairs on
    independent evidence, resealed so it still validates."""
    row = dict(row)
    row["outlier_guard"] = {
        "schema": "epyc.autokernel.serving_floor_outlier_guard.v1", "applied": False,
        "note": "fixture: floor sealed before the evidence-based outlier guard existed"}
    row["suspect"] = False
    row["content_sha256"] = serving._digest(
        {k: v for k, v in row.items() if k not in {"content_sha256", "conditions"}})
    return row


def _sealed_suspect(row):
    """Simulate a floor the (v2, evidence-based) guard itself marked `suspect`: an
    unexplained MAD-outlier pair was kept, not dropped, and the row says so."""
    row = dict(row)
    row["suspect"] = True
    row["outlier_guard"] = dict(row["outlier_guard"], suspect=True,
                                unexplained_outliers=[{"pair_index": 0, "effect_pct": 9.9,
                                                       "anchor_tok_s": 10.0,
                                                       "candidate_tok_s": 11.0}])
    row["content_sha256"] = serving._digest(
        {k: v for k, v in row.items() if k not in {"content_sha256", "conditions"}})
    return row


def _contaminated_calibration(tmp_path, recipe, build):
    """A REAL matched calibration with a uniform ~10% anchor/candidate gap on every
    pair -- a genuinely higher floor, not a MAD outlier (every pair sees the same gap,
    so the guard itself finds nothing to flag). Standing in for a host that was
    degraded for the WHOLE calibration, which `_apply_outlier_guard`'s persistence
    bound already refuses outright -- this fixture isolates the >3x carry check from
    that other refusal path."""
    from unittest import mock

    # `calibrate_floor`'s matched branch launches the SAME recipe/build_dir for both
    # labels (it is an A/A on ONE build) -- nothing in the call signature says which
    # label is running. Counting calls and alternating low/high reproduces the same
    # ~10% gap on every pair regardless of which label lands on which side.
    calls = []

    def big_gap_measure(recipe, build_dir, port, *, evidence, **kwargs):
        now = time.time()
        evidence.append({"schema": serving.RESIDENCY_SCHEMA, "backend": "cpu",
                         "status": "not_applicable", "window_start": now,
                         "window_end": now, "samples": 0})
        calls.append(1)
        return 10.0 if len(calls) % 2 else 11.0

    launch = _launch(recipe, build)
    with mock.patch.object(serving, "_measure_once", big_gap_measure):
        row = serving.calibrate_floor(recipe, Path(build), samples=24,
                                      resolved_recipe=launch, frozen_requests=REQUESTS,
                                      **MODE)
    assert row["outlier_guard"]["applied"] is True
    assert not row["outlier_guard"]["initial_evidence_pair_indices"]
    assert row["suspect"] is False
    floor_store = run._source_floor_store(tmp_path, recipe, launch,
                                          instrument=serving.MATCHED_INSTRUMENT)
    return launch, row, floor_store


def test_unguarded_floor_more_than_3x_previous_sealed_floor_refuses_the_carry(tmp_path):
    recipe = _recipe()
    _parent, prev_row, _prev_path = _calibrated(tmp_path, recipe, "/parent")
    assert prev_row["outlier_guard"]["applied"] is True

    contaminated_launch, contaminated_row, floor_store = _contaminated_calibration(
        tmp_path, recipe, "/contaminated")
    assert contaminated_row["floor_pct"] > 3 * prev_row["floor_pct"]
    unguarded_row = _sealed_without_guard(contaminated_row)
    run._write_new_source_floor(floor_store, recipe, contaminated_launch, unguarded_row,
                               frozen_requests=REQUESTS,
                               instrument=serving.MATCHED_INSTRUMENT, pairs=5)

    tip = _launch(recipe, BUILD)
    carried, reason = run._carry_forward_floor(
        tmp_path, recipe, tip, frozen_requests=REQUESTS,
        instrument=serving.MATCHED_INSTRUMENT, pairs=5, anchor_commits=(TIP,))
    assert carried is None
    assert "outlier guard" in reason and ">3x" in reason

    _store, reading, carry = _select(tmp_path, recipe, tip)
    assert reading.floor_pct is None and reading.provenance == "absent" and carry is None


def test_guarded_floor_more_than_3x_previous_still_carries_on_fresh_aa(tmp_path):
    """The >3x rule gates on the ABSENCE of the guard, not on the ratio alone: a floor
    that genuinely ran the guard (`applied: True`) carries as before, on the strength
    of its own fresh anchor-guard A/A -- exactly the pre-existing DS41-C69/C79/C87
    semantics this change must not disturb."""
    recipe = _recipe()
    _parent, prev_row, _prev_path = _calibrated(tmp_path, recipe, "/parent")
    contaminated_launch, contaminated_row, floor_store = _contaminated_calibration(
        tmp_path, recipe, "/contaminated")
    assert contaminated_row["floor_pct"] > 3 * prev_row["floor_pct"]
    guarded_path = run._write_new_source_floor(
        floor_store, recipe, contaminated_launch, contaminated_row,
        frozen_requests=REQUESTS, instrument=serving.MATCHED_INSTRUMENT, pairs=5)
    _aa(tmp_path, recipe, effect_pct=-contaminated_row["floor_pct"] / 2,
        recorded_at=_later(contaminated_row))

    tip = _launch(recipe, BUILD)
    carried, carry = run._carry_forward_floor(
        tmp_path, recipe, tip, frozen_requests=REQUESTS,
        instrument=serving.MATCHED_INSTRUMENT, pairs=5, anchor_commits=(TIP,))
    assert carried is not None and carried.path == guarded_path
    assert carry["floor_pct"] == contaminated_row["floor_pct"]


def test_a_floor_sealed_by_the_old_v1_mad_driven_guard_does_not_count_as_guarded(tmp_path):
    """B's guard check requires v2 EVIDENCE-BASED semantics, not merely `applied:
    True` -- a v1 (MAD-driven, selection-biased) guard record is treated the same as
    no guard at all."""
    recipe = _recipe()
    _parent, prev_row, _prev_path = _calibrated(tmp_path, recipe, "/parent")
    contaminated_launch, contaminated_row, floor_store = _contaminated_calibration(
        tmp_path, recipe, "/contaminated")
    assert contaminated_row["floor_pct"] > 3 * prev_row["floor_pct"]
    v1_row = dict(contaminated_row)
    v1_row["outlier_guard"] = {
        "schema": "epyc.autokernel.serving_floor_outlier_guard.v1", "applied": True}
    v1_row["content_sha256"] = serving._digest(
        {k: v for k, v in v1_row.items() if k not in {"content_sha256", "conditions"}})
    run._write_new_source_floor(floor_store, recipe, contaminated_launch, v1_row,
                               frozen_requests=REQUESTS,
                               instrument=serving.MATCHED_INSTRUMENT, pairs=5)

    tip = _launch(recipe, BUILD)
    carried, reason = run._carry_forward_floor(
        tmp_path, recipe, tip, frozen_requests=REQUESTS,
        instrument=serving.MATCHED_INSTRUMENT, pairs=5, anchor_commits=(TIP,))
    assert carried is None and "outlier guard" in reason and ">3x" in reason


def test_a_suspect_floor_refuses_the_carry_regardless_of_ratio(tmp_path):
    """A floor the guard itself marked `suspect` (an unexplained MAD-outlier pair kept,
    not dropped) never carries -- independent of the >3x ratio check, and even when it
    otherwise has fresh admitting A/A evidence."""
    recipe = _recipe()
    _parent, row, _path = _calibrated(tmp_path, recipe, "/parent")
    suspect_row = _sealed_suspect(row)
    floor_store = run._source_floor_store(tmp_path, recipe, _parent,
                                          instrument=serving.MATCHED_INSTRUMENT)
    # Overwrite the identity floor `_calibrated` already wrote with the suspect version
    # (same identity, same content except the suspect flag -- a floor record may be
    # amended by its own writer in this fixture; production floors are immutable once
    # written, but the test only needs ONE sealed, suspect, validating row on disk).
    target = serving.floor_path(floor_store, recipe, frozen_requests=REQUESTS, **MODE)
    target.unlink()
    run._write_new_source_floor(floor_store, recipe, _parent, suspect_row,
                               frozen_requests=REQUESTS,
                               instrument=serving.MATCHED_INSTRUMENT, pairs=5)
    _aa(tmp_path, recipe, effect_pct=-row["floor_pct"] / 2, recorded_at=_later(row))

    tip = _launch(recipe, BUILD)
    carried, reason = run._carry_forward_floor(
        tmp_path, recipe, tip, frozen_requests=REQUESTS,
        instrument=serving.MATCHED_INSTRUMENT, pairs=5, anchor_commits=(TIP,))
    assert carried is None and "suspect" in reason

    _store, reading, carry = _select(tmp_path, recipe, tip)
    assert reading.floor_pct is None and reading.provenance == "absent" and carry is None


# ---------------------------------------------------------------------------------
# AKX-FLOOR-REMEASURE-1 (C): a one-shot REMEASURE_REQUEST.json forces the matched
# floor absent -- bypassing even an admissible carry -- for exactly one calibration.
# Consumption is RACE-SAFE: selection ATOMICALLY CLAIMS the request
# (`REMEASURE_REQUEST.json` -> `REMEASURE_REQUEST.claimed-<utc>-<pid>.json`) and the
# claim is carried through to the write (by PID, not by a threaded Path -- see
# `run._find_claimed_remeasure_request`).
# ---------------------------------------------------------------------------------

def _drop_remeasure_request(tmp_path, recipe, **extra):
    path = run._remeasure_request_path(tmp_path, recipe)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"requested_by": "operator", **extra}), encoding="utf-8")
    return path


def _force_fresh_floor(tmp_path, recipe, launch, build):
    """What `ensure_source_floor` does once `_select_source_floor` reports the floor
    absent (which, for the matched instrument, has already ATOMICALLY CLAIMED any
    pending request): calibrate, write, and consume the claim -- the exact sequence
    AKX-FLOOR-REMEASURE-1 (C) hooks into."""
    row = serving.calibrate_floor(recipe, Path(build), samples=24, resolved_recipe=launch,
                                  frozen_requests=REQUESTS, **MODE)
    floor_store = run._source_floor_store(tmp_path, recipe, launch,
                                          instrument=serving.MATCHED_INSTRUMENT)
    written = run._write_new_source_floor(floor_store, recipe, launch, row,
                                          frozen_requests=REQUESTS,
                                          instrument=serving.MATCHED_INSTRUMENT, pairs=5)
    done = run.consume_remeasure_request(tmp_path, recipe, new_floor_path=written)
    return row, written, done


def test_remeasure_request_location_matches_the_documented_store_path(tmp_path):
    recipe = _recipe()
    expected = (tmp_path / "runtime-source-floors" / recipe.recipe_hash
               / "REMEASURE_REQUEST.json")
    assert run._remeasure_request_path(tmp_path, recipe) == expected


def test_remeasure_request_forces_absent_bypassing_an_admissible_carry(tmp_path):
    recipe = _recipe()
    _parent, row, parent_path = _calibrated(tmp_path, recipe, "/parent")
    _aa(tmp_path, recipe, effect_pct=-row["floor_pct"] / 2, recorded_at=_later(row))
    tip = _launch(recipe, BUILD)

    # Without a pending request the carry is admitted (same as every other test above).
    _store, reading, carry = _select(tmp_path, recipe, tip)
    assert reading.provenance == run.FLOOR_CARRY_PROVENANCE and reading.path == parent_path

    request_path = _drop_remeasure_request(tmp_path, recipe)
    floor_store, reading, carry = _select(tmp_path, recipe, tip)
    assert reading.floor_pct is None and reading.provenance == "absent" and carry is None
    # Selection CLAIMS it atomically: the original name is gone, a claimed-* file
    # carrying this process's PID stands in its place.
    assert not request_path.exists()
    claimed = run._find_claimed_remeasure_request(tmp_path, recipe)
    assert claimed is not None and claimed.name.startswith("REMEASURE_REQUEST.claimed-")
    assert claimed.name.endswith(f"-{os.getpid()}.json")

    row, written, done = _force_fresh_floor(tmp_path, recipe, tip, BUILD)
    assert not claimed.exists()
    assert done is not None and done.name.startswith("REMEASURE_REQUEST.done-")
    assert done.parent == request_path.parent
    recorded = json.loads(done.read_text())
    assert recorded["requested_by"] == "operator"
    assert recorded["new_floor_path"] == str(written)
    assert "consumed_at" in recorded

    # The lane now reads the freshly forced, verified exact floor -- not the carry.
    _store, reading, carry = _select(tmp_path, recipe, tip)
    assert reading.provenance == "verified" and reading.path == written and carry is None


def test_remeasure_request_consumed_exactly_once(tmp_path):
    recipe = _recipe()
    tip = _launch(recipe, BUILD)
    _drop_remeasure_request(tmp_path, recipe)
    _store, reading, _carry = _select(tmp_path, recipe, tip)
    assert reading.floor_pct is None

    _row, written, done = _force_fresh_floor(tmp_path, recipe, tip, BUILD)
    assert done is not None

    # A second attempt to consume (e.g. a racing second caller in the same keep) is a
    # clean no-op: nothing is claimed any more, so nothing is renamed or overwritten.
    again = run.consume_remeasure_request(tmp_path, recipe, new_floor_path=written)
    assert again is None
    assert len(list(done.parent.glob("REMEASURE_REQUEST.done-*.json"))) == 1

    # And a later keep with no new request pending reads the already-forced floor
    # without touching the done-file or re-forcing anything.
    _store, reading, carry = _select(tmp_path, recipe, tip)
    assert reading.provenance == "verified" and carry is None


def test_malformed_remeasure_request_still_forces_absent_and_is_consumed(tmp_path):
    """An operator dropping `touch REMEASURE_REQUEST.json` (empty file) must still
    work -- the trigger is PRESENCE, not well-formed content."""
    recipe = _recipe()
    tip = _launch(recipe, BUILD)
    request_path = run._remeasure_request_path(tmp_path, recipe)
    request_path.parent.mkdir(parents=True, exist_ok=True)
    request_path.write_text("", encoding="utf-8")
    _store, reading, _carry = _select(tmp_path, recipe, tip)
    assert reading.floor_pct is None
    _row, _written, done = _force_fresh_floor(tmp_path, recipe, tip, BUILD)
    assert done is not None and not request_path.exists()


def test_remeasure_request_is_scoped_to_its_own_recipe_hash(tmp_path):
    recipe_a = _recipe(name="matched-a")
    recipe_b = _recipe(name="matched-b")
    assert recipe_a.recipe_hash != recipe_b.recipe_hash
    _drop_remeasure_request(tmp_path, recipe_a)
    claimed_a = run._claim_remeasure_request(tmp_path, recipe_a)
    assert claimed_a is not None
    assert run._claim_remeasure_request(tmp_path, recipe_b) is None


def test_a_late_request_arriving_after_the_claim_survives_untouched(tmp_path):
    """A request dropped WHILE an earlier one is already claimed (in flight) is not
    touched by that earlier claim's own consume/fail -- it stands ready to be claimed
    by the NEXT selection, i.e. it triggers the next re-measure."""
    recipe = _recipe()
    tip = _launch(recipe, BUILD)
    pending = _drop_remeasure_request(tmp_path, recipe, requested_by="operator-1")
    claimed = run._claim_remeasure_request(tmp_path, recipe)
    assert claimed is not None and not pending.exists()

    # A second, LATER request arrives while the first is still being processed.
    late = _drop_remeasure_request(tmp_path, recipe, requested_by="operator-2")
    assert late.exists()

    # The in-flight claim finishes successfully; it must not disturb the late request.
    _row = serving.calibrate_floor(recipe, BUILD, samples=24, resolved_recipe=tip,
                                   frozen_requests=REQUESTS, **MODE)
    floor_store = run._source_floor_store(tmp_path, recipe, tip,
                                          instrument=serving.MATCHED_INSTRUMENT)
    written = run._write_new_source_floor(floor_store, recipe, tip, _row,
                                          frozen_requests=REQUESTS,
                                          instrument=serving.MATCHED_INSTRUMENT, pairs=5)
    done = run.consume_remeasure_request(tmp_path, recipe, new_floor_path=written)
    assert done is not None and json.loads(done.read_text())["requested_by"] == "operator-1"
    assert late.exists() and json.loads(late.read_text())["requested_by"] == "operator-2"

    # The late request is what the NEXT selection claims.
    next_claim = run._claim_remeasure_request(tmp_path, recipe)
    assert next_claim is not None and not late.exists()
    assert json.loads(next_claim.read_text())["requested_by"] == "operator-2"


def test_a_failed_calibration_restores_the_request_to_pending(tmp_path):
    recipe = _recipe()
    pending = _drop_remeasure_request(tmp_path, recipe)
    claimed = run._claim_remeasure_request(tmp_path, recipe)
    assert claimed is not None and not pending.exists()
    original = json.loads(claimed.read_text())

    restored = run.fail_remeasure_request(tmp_path, recipe)
    assert restored == pending and pending.is_file()
    assert json.loads(pending.read_text()) == original
    assert not claimed.exists()
    assert run._find_claimed_remeasure_request(tmp_path, recipe) is None

    # A no-op when nothing is claimed.
    assert run.fail_remeasure_request(tmp_path, recipe) is None


def test_a_failed_calibration_with_a_newer_request_retires_the_stale_claim(tmp_path):
    """If a NEWER request has already been dropped by the time the claimed one fails,
    restoring the claim verbatim would clobber the newer one -- so the stale claim is
    retired as `.failed-<utc>.json` instead, and the newer request is left to be
    claimed next."""
    recipe = _recipe()
    _drop_remeasure_request(tmp_path, recipe, requested_by="operator-1")
    claimed = run._claim_remeasure_request(tmp_path, recipe)
    assert claimed is not None

    newer = _drop_remeasure_request(tmp_path, recipe, requested_by="operator-2")
    failed = run.fail_remeasure_request(tmp_path, recipe)
    assert failed is not None and failed.name.startswith("REMEASURE_REQUEST.failed-")
    assert json.loads(failed.read_text())["requested_by"] == "operator-1"
    assert "failed_at" in json.loads(failed.read_text())
    assert newer.is_file() and json.loads(newer.read_text())["requested_by"] == "operator-2"
    assert not claimed.exists()


def test_a_request_arriving_exactly_between_the_restore_check_and_write_is_not_clobbered(
        tmp_path, monkeypatch):
    """The restore is `os.link` (create-if-absent), not a presence check followed by a
    separate rename -- there is no window for a race to land IN. This drives a newer
    request into existence from INSIDE the monkeypatched `os.link` call itself, so it
    appears at the most adversarial possible instant, and confirms the real `os.link`
    would raise `FileExistsError` for it exactly as this fixture does -- the newer
    request is never clobbered either way."""
    recipe = _recipe()
    _drop_remeasure_request(tmp_path, recipe, requested_by="operator-1")
    claimed = run._claim_remeasure_request(tmp_path, recipe)
    assert claimed is not None

    real_link = run.os.link
    landed = []

    def racing_link(source, target, *args, **kwargs):
        # Simulate a second process's `_claim_remeasure_request` dropping (someone
        # else's fresh request lands as THIS instruction executes, before our own
        # restore's link would otherwise have created it).
        if not landed:
            landed.append(True)
            Path(target).write_text(
                json.dumps({"requested_by": "operator-2"}), encoding="utf-8")
        return real_link(source, target, *args, **kwargs)

    monkeypatch.setattr(run.os, "link", racing_link)
    failed = run.fail_remeasure_request(tmp_path, recipe)

    assert failed is not None and failed.name.startswith("REMEASURE_REQUEST.failed-")
    assert json.loads(failed.read_text())["requested_by"] == "operator-1"
    pending = run._remeasure_request_path(tmp_path, recipe)
    assert pending.is_file()
    assert json.loads(pending.read_text())["requested_by"] == "operator-2"
    assert not claimed.exists()


def test_two_concurrent_claimers_exactly_one_wins(tmp_path):
    recipe = _recipe()
    _drop_remeasure_request(tmp_path, recipe)
    first = run._claim_remeasure_request(tmp_path, recipe)
    second = run._claim_remeasure_request(tmp_path, recipe)
    assert first is not None
    assert second is None  # "proceed as if no request exists" -- the first claimer won
    assert first.is_file()
    assert len(list(first.parent.glob("REMEASURE_REQUEST.claimed-*.json"))) == 1


def test_claim_lost_race_filenotfounderror_proceeds_as_if_no_request_exists(tmp_path, monkeypatch):
    """`FileNotFoundError` from `os.rename` means a CONCURRENT CLAIMER already
    renamed the source away -- the only case where losing the race is the right
    reading. Proceed as if nothing is pending, never raise out of selection."""
    recipe = _recipe()
    tip = _launch(recipe, BUILD)
    pending = _drop_remeasure_request(tmp_path, recipe)

    def raising_rename(*_args, **_kwargs):
        raise FileNotFoundError("fixture: source already claimed by someone else")

    monkeypatch.setattr(run.os, "rename", raising_rename)
    assert run._claim_remeasure_request(tmp_path, recipe) is None
    assert pending.is_file()  # untouched by the failed rename attempt

    monkeypatch.undo()
    _store, reading, carry = _select(tmp_path, recipe, tip)
    assert reading.floor_pct is None  # the still-pending request claims normally next


def test_claim_other_oserror_raises_rather_than_silently_skipping(tmp_path, monkeypatch):
    """Any `os.rename` failure OTHER than `FileNotFoundError` (permissions, I/O, a
    full disk) is NOT a lost race -- the request is still sitting there, unclaimed.
    Silently treating it as "no request" would leave an outstanding operator ask
    permanently un-actioned with no signal anything went wrong, so this raises."""
    recipe = _recipe()
    pending = _drop_remeasure_request(tmp_path, recipe)

    def raising_rename(*_args, **_kwargs):
        raise PermissionError("fixture: rename blocked by a permissions fault")

    monkeypatch.setattr(run.os, "rename", raising_rename)
    with pytest.raises(run.RemeasureClaimFailed) as caught:
        run._claim_remeasure_request(tmp_path, recipe)
    assert "PermissionError" in str(caught.value)
    assert recipe.recipe_hash[:12] in str(caught.value)
    assert pending.is_file()  # the request was never silently dropped


# ---------------------------------------------------------------------------------
# DS41-W-32 (DS41-C92, operator decision 2026-11-02): after an anchor advance,
# prefer a valid, clean carried lineage floor over a contaminated/wider, suspect,
# or unguarded COR exact floor.
# ---------------------------------------------------------------------------------

def _calibrated_gap(store: Path, recipe, build: str, *, gap_frac: float,
                    window_end: float, suspect: bool = False, guarded: bool = True):
    """Calibrate a replay-valid matched floor whose real pair spread yields ~gap_frac."""
    from unittest import mock
    calls = []

    def gap_measure(_recipe, _build_dir, _port, *, evidence, **_kwargs):
        calls.append(1)
        evidence.append({"schema": serving.RESIDENCY_SCHEMA, "backend": "cpu",
                         "status": "not_applicable", "window_start": window_end - 1.0,
                         "window_end": window_end, "samples": 0})
        idx = len(calls) - 1
        pair_idx, side = divmod(idx, 2)
        hi = 10.0 * (1.0 + gap_frac)
        return (10.0 if side == 0 else hi) if pair_idx % 2 == 0 else (hi if side == 0 else 10.0)

    launch = _launch(recipe, build)
    with mock.patch.object(serving, "_measure_once", gap_measure):
        row = serving.calibrate_floor(recipe, Path(build), samples=24,
                                      resolved_recipe=launch, frozen_requests=REQUESTS,
                                      **MODE)
    row = dict(row)
    row["residency"] = {**row["residency"], "window_end": window_end}
    row["suspect"] = suspect
    if guarded:
        row["outlier_guard"] = {
            **row["outlier_guard"],
            "schema": serving.OUTLIER_GUARD_SCHEMA_V2,
            "semantics": serving.OUTLIER_GUARD_EVIDENCE_BASED,
            "applied": True,
            "suspect": suspect,
        }
    else:
        row["outlier_guard"] = {
            "schema": "epyc.autokernel.serving_floor_outlier_guard.v1",
            "applied": True,
        }
    row["content_sha256"] = serving._digest(
        {k: v for k, v in row.items() if k not in {"content_sha256", "conditions"}})
    path = _write_custom_floor(store, recipe, launch, row)
    return launch, json.loads(path.read_text()), path


def _write_custom_floor(store: Path, recipe, launch, row: dict) -> Path:
    floor_store = run._source_floor_store(store, recipe, launch,
                                          instrument=serving.MATCHED_INSTRUMENT)
    target = serving.floor_path(floor_store, recipe, frozen_requests=REQUESTS, **MODE)
    if target.exists():
        target.unlink()
    return Path(run._write_new_source_floor(
        floor_store, recipe, launch, row,
        frozen_requests=REQUESTS, instrument=serving.MATCHED_INSTRUMENT, pairs=5))


def test_c92_prefers_clean_carried_floor_over_contaminated_wider_cor_floor_after_anchor_advance(
        tmp_path, monkeypatch, capsys):
    """DS41-C92 (operator 2026-11-02): COR exact floor ~4.533% (contaminated/wider) vs
    ~1.876% clean carried lineage floor -> carried floor wins after anchor advance."""
    recipe = _recipe()
    cor, cor_row, _cor_path = _calibrated_gap(
        tmp_path, recipe, "/cor", gap_frac=0.04533, window_end=1000.0, suspect=False, guarded=True)
    _parent, clean_row, clean_path = _calibrated_gap(
        tmp_path, recipe, "/parent", gap_frac=0.01876, window_end=2000.0, suspect=False, guarded=True)
    assert cor_row["floor_pct"] > 4.0 and clean_row["floor_pct"] < 2.5
    _aa(tmp_path, recipe, effect_pct=-0.8, recorded_at=_iso(2060.0))

    tip = _launch(recipe, BUILD)
    monkeypatch.setattr(run, "_cpu_arm", lambda _launch, build: cor)
    _store, reading, carry = _select(tmp_path, recipe, tip, cor_build=Path("/cor"))

    assert reading.provenance == run.FLOOR_CARRY_PROVENANCE
    assert reading.floor_pct == clean_row["floor_pct"]
    assert reading.path == clean_path
    assert carry is not None and carry["floor_pct"] == clean_row["floor_pct"]
    assert "DS41-C92" in capsys.readouterr().out


@pytest.mark.parametrize("cor_kwargs", [
    {"gap_frac": 0.04533, "window_end": 3000.0, "suspect": True, "guarded": True},
    {"gap_frac": 0.01500, "window_end": 3000.0, "suspect": True, "guarded": True},
    {"gap_frac": 0.01500, "window_end": 3000.0, "suspect": False, "guarded": False},
])
def test_c92_prefers_clean_carried_floor_over_suspect_or_unguarded_cor_floor(
        tmp_path, monkeypatch, cor_kwargs):
    """Even if COR's floor is newer or nominally tighter, a suspect or unguarded COR
    floor loses to a clean v2-guarded carried lineage floor after an anchor advance."""
    recipe = _recipe()
    _parent, clean_row, clean_path = _calibrated_gap(
        tmp_path, recipe, "/parent", gap_frac=0.01876, window_end=2000.0, suspect=False, guarded=True)
    cor, _cor_row, _ = _calibrated_gap(tmp_path, recipe, "/cor", **cor_kwargs)
    _aa(tmp_path, recipe, effect_pct=-0.5, recorded_at=_iso(3060.0))

    tip = _launch(recipe, BUILD)
    monkeypatch.setattr(run, "_cpu_arm", lambda _launch, build: cor)
    _store, reading, carry = _select(tmp_path, recipe, tip, cor_build=Path("/cor"))

    assert reading.provenance == run.FLOOR_CARRY_PROVENANCE
    assert reading.floor_pct == clean_row["floor_pct"]
    assert reading.path == clean_path
    assert carry is not None and carry["parent_floor_path"] == str(clean_path)
