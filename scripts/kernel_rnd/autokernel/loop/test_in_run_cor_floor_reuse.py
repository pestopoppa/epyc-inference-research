"""Tests for DS41-W-24 (DS41-C50): in-run keep reuses COR arm's verified matched floor."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time

import pytest

from . import claim, run, serving
from ..loop_test_support.resolved_recipe_fixtures import _artifacts, _resolve

MODE = {"instrument": serving.MATCHED_INSTRUMENT, "pairs": 5}
REQUESTS = (("p", b'{"prompt":[1],"n_predict":8}'),)


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(claim, "DEVICE_LOCK", tmp_path / "mi210.lock")
    calls = []

    def measure(recipe, build, port, *, evidence, **kwargs):
        calls.append(str(build))
        now = time.time()
        evidence.append(
            {
                "schema": serving.RESIDENCY_SCHEMA,
                "backend": "cpu",
                "status": "not_applicable",
                "window_start": now,
                "window_end": now,
                "samples": 0,
            }
        )
        return 10.0 + len(calls) / 1000.0

    monkeypatch.setattr(serving, "_measure_once", measure)
    return calls


def _recipe(name="matched", np=1, temperature=0.6):
    return serving.Recipe(
        name=name, model="/fixture-model", device="none", ngl=0, np=np, temperature=temperature
    )


def _launch(recipe, build: Path):
    artifacts = _artifacts(recipe, build=Path(build))
    marker = hashlib.sha256(str(build).encode()).hexdigest()
    artifacts["executable"]["sha256"] = marker
    artifacts["dsos"][0]["sha256"] = marker
    return _resolve(recipe, backend="cpu", build=Path(build), artifacts=artifacts)


def _calibrate_and_file(store: Path, recipe: serving.Recipe, build: Path):
    launch = _launch(recipe, build)
    row = serving.calibrate_floor(
        recipe,
        Path(build),
        samples=serving.MATCHED_CALIBRATION_PAIRS,
        resolved_recipe=launch,
        frozen_requests=REQUESTS,
        **MODE,
    )
    floor_store = run._source_floor_store(
        store, recipe, launch, instrument=serving.MATCHED_INSTRUMENT
    )
    path = run._write_new_source_floor(
        floor_store,
        recipe,
        launch,
        row,
        frozen_requests=REQUESTS,
        instrument=serving.MATCHED_INSTRUMENT,
        pairs=MODE["pairs"],
    )
    return launch, json.loads(Path(path).read_text()), Path(path)


def _run_ensure_source_floor(
    *,
    store: Path,
    recipe: serving.Recipe,
    anchor_recipe,
    tip_build: Path,
    cor_build,
    calibrate_calls: list,
    carry_forward: bool = False,
):
    applied = []
    refresh = [True]
    prep = {}
    args = SimpleNamespace(
        store=store,
        serving_instrument=serving.MATCHED_INSTRUMENT,
        serving_pairs=MODE["pairs"],
        floor_carry_forward=carry_forward,
        cor_build=None,
    )

    def apply_source_floor(reading, carry):
        applied.append((reading, carry))

    def fake_calibrate(*c_args, **c_kwargs):
        calibrate_calls.append((c_args, c_kwargs))
        return serving.calibrate_floor(*c_args, **c_kwargs)

    run._ensure_source_floor(
        anchor_recipe,
        tip_build,
        apply_source_floor=apply_source_floor,
        source_floor_refresh=lambda: refresh,
        args=lambda: args,
        serving_recipe=lambda: recipe,
        frozen_requests=lambda: REQUESTS,
        current_anchor_commit=lambda: ["tip-commit-001"],
        measured_serving_calibrate=lambda: fake_calibrate,
        source_instrument=lambda: {"instrument": serving.MATCHED_INSTRUMENT, "pairs": MODE["pairs"]},
        direct_launch=lambda: anchor_recipe,
        runtime_preparation=lambda: prep,
        cor_build=lambda: cor_build,
    )
    return applied, refresh, prep


def test_in_run_keep_reuses_verified_cor_floor_with_zero_recalibrations(tmp_path, monkeypatch, _isolated):
    """After an in-run keep, _ensure_source_floor reuses COR's verified matched floor (0 recal launches)."""
    recipe = _recipe()
    cor_build = tmp_path / "cor-gen-000"
    tip_build = tmp_path / "anchor-gen-001"
    cand_build = tmp_path / "cand-002"

    cor_launch, cor_row, cor_path = _calibrate_and_file(tmp_path, recipe, cor_build)
    tip_launch = _launch(recipe, tip_build)
    cand_launch = _launch(recipe, cand_build)
    launches_at_calibrate_done = len(_isolated)

    def fake_cpu_arm(original, build, *, extra_env=None):
        p = Path(build)
        if p == cor_build:
            return cor_launch
        if p == tip_build:
            return tip_launch
        return _launch(recipe, p)

    monkeypatch.setattr(run, "_cpu_arm", fake_cpu_arm)

    calibrate_calls = []
    # Keep carry_forward=False to prove reuse comes strictly from the COR floor path, not carry-forward.
    applied, refresh, prep = _run_ensure_source_floor(
        store=tmp_path,
        recipe=recipe,
        anchor_recipe=tip_launch,
        tip_build=tip_build,
        cor_build=[cor_build],
        calibrate_calls=calibrate_calls,
        carry_forward=False,
    )

    assert calibrate_calls == []
    assert len(_isolated) == launches_at_calibrate_done  # 0 recalibration launches!
    assert refresh == [False]
    assert len(applied) == 1
    reading, carry = applied[0]
    assert carry is None
    assert reading.provenance == "verified"
    assert reading.path == cor_path
    assert reading.row == cor_row
    assert reading.floor_pct == cor_row["floor_pct"]
    assert prep["source_comparison_floor"] == str(cor_path)
    # Nothing copied into tip's own immutable floor directory.
    tip_floor_store = run._source_floor_store(
        tmp_path, recipe, tip_launch, instrument=serving.MATCHED_INSTRUMENT
    )
    assert not tip_floor_store.exists()

    # Downstream serving.compare admits the reused COR floor for tip vs candidate.
    out = serving.compare(
        recipe,
        tip_build,
        cand_build,
        pairs=MODE["pairs"],
        floor_pct=reading.floor_pct,
        floor_unit=reading.unit,
        floor_record=reading.row,
        instrument=serving.MATCHED_INSTRUMENT,
        anchor_resolved_recipe=tip_launch,
        candidate_resolved_recipe=cand_launch,
        frozen_requests=REQUESTS,
        floor_request_digest=reading.request_digest,
    )
    assert out["floor_sha256"] == cor_row["content_sha256"]


def test_in_run_keep_recalibrates_when_cor_floor_is_absent(tmp_path, monkeypatch, _isolated):
    """When COR has no floor on disk, _ensure_source_floor fails closed into 24-pair recalibration."""
    recipe = _recipe()
    cor_build = tmp_path / "cor-gen-000"
    tip_build = tmp_path / "anchor-gen-001"
    cor_launch = _launch(recipe, cor_build)
    tip_launch = _launch(recipe, tip_build)

    monkeypatch.setattr(
        run,
        "_cpu_arm",
        lambda _orig, build, *, extra_env=None: cor_launch if Path(build) == cor_build else tip_launch,
    )

    calibrate_calls = []
    applied, refresh, prep = _run_ensure_source_floor(
        store=tmp_path,
        recipe=recipe,
        anchor_recipe=tip_launch,
        tip_build=tip_build,
        cor_build=[cor_build],
        calibrate_calls=calibrate_calls,
        carry_forward=False,
    )

    assert len(calibrate_calls) == 1
    assert calibrate_calls[0][1]["samples"] == serving.MATCHED_CALIBRATION_PAIRS
    assert len(_isolated) == 2 * serving.MATCHED_CALIBRATION_PAIRS  # 48 calibration launches ran
    assert refresh == [False]
    reading, carry = applied[0]
    assert carry is None
    assert reading.provenance == "verified"
    assert Path(prep["source_comparison_floor"]).is_file()


def test_in_run_keep_recalibrates_when_cor_floor_is_mismatched_or_invalid(
    tmp_path, monkeypatch, _isolated
):
    """Mismatched/tampered/wrong-recipe/corrupt COR floor must NOT be reused and must recalibrate."""
    recipe = _recipe(name="matched", np=1, temperature=0.6)
    other_recipe = _recipe(name="matched", np=1, temperature=0.8)
    cor_build = tmp_path / "cor-gen-000"
    tip_build = tmp_path / "anchor-gen-001"

    # Case 1: COR floor calibrated under a DIFFERENT recipe_hash (e.g. after runtime-recipe keep).
    _other_cor_launch, _other_row, _other_path = _calibrate_and_file(tmp_path, other_recipe, cor_build)
    cor_launch = _launch(recipe, cor_build)
    tip_launch = _launch(recipe, tip_build)
    monkeypatch.setattr(
        run,
        "_cpu_arm",
        lambda _orig, build, *, extra_env=None: cor_launch if Path(build) == cor_build else tip_launch,
    )

    calibrate_calls = []
    _run_ensure_source_floor(
        store=tmp_path,
        recipe=recipe,
        anchor_recipe=tip_launch,
        tip_build=tip_build,
        cor_build=[cor_build],
        calibrate_calls=calibrate_calls,
        carry_forward=False,
    )
    assert len(calibrate_calls) == 1

    # Case 2: COR floor exists under current recipe_hash, but its sealed row is mismatched/tampered.
    store2 = tmp_path / "store2"
    cor_launch2, cor_row2, cor_path2 = _calibrate_and_file(store2, recipe, cor_build)
    tampered = dict(cor_row2)
    tampered["baseline_resolved_recipe"] = {
        **cor_row2["baseline_resolved_recipe"],
        "execution_digest": "0" * 64,
    }
    cor_path2.write_text(json.dumps(tampered), encoding="utf-8")

    calibrate_calls2 = []
    applied2, refresh2, _prep2 = _run_ensure_source_floor(
        store=store2,
        recipe=recipe,
        anchor_recipe=tip_launch,
        tip_build=tip_build,
        cor_build=[cor_build],
        calibrate_calls=calibrate_calls2,
        carry_forward=False,
    )
    assert len(calibrate_calls2) == 1
    assert refresh2 == [False]
    assert applied2[0][0].provenance == "verified"

    # Case 3: COR floor path points to a legacy/corrupt JSON without valid matched unit/schema.
    store3 = tmp_path / "store3"
    _cor_launch3, _cor_row3, cor_path3 = _calibrate_and_file(store3, recipe, cor_build)
    cor_path3.write_text("{corrupt-json", encoding="utf-8")

    calibrate_calls3 = []
    _run_ensure_source_floor(
        store=store3,
        recipe=recipe,
        anchor_recipe=tip_launch,
        tip_build=tip_build,
        cor_build=[cor_build],
        calibrate_calls=calibrate_calls3,
        carry_forward=False,
    )
    assert len(calibrate_calls3) == 1


def test_in_run_keep_recalibrates_when_cor_build_is_unavailable(tmp_path, monkeypatch, _isolated):
    """If _cpu_arm fails for cor_build (e.g. missing binary), fail closed into recalibration."""
    recipe = _recipe()
    cor_build = tmp_path / "missing-cor"
    tip_build = tmp_path / "anchor-gen-001"
    tip_launch = _launch(recipe, tip_build)

    def failing_cpu_arm(_orig, build, *, extra_env=None):
        if Path(build) == cor_build:
            raise FileNotFoundError(f"missing binary in {build}")
        return tip_launch

    monkeypatch.setattr(run, "_cpu_arm", failing_cpu_arm)

    calibrate_calls = []
    applied, refresh, _prep = _run_ensure_source_floor(
        store=tmp_path,
        recipe=recipe,
        anchor_recipe=tip_launch,
        tip_build=tip_build,
        cor_build=[cor_build],
        calibrate_calls=calibrate_calls,
        carry_forward=False,
    )
    assert len(calibrate_calls) == 1
    assert refresh == [False]
    assert applied[0][0].provenance == "verified"
