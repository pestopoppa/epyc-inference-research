"""Shared matched serving fixtures."""

from __future__ import annotations

import time

import pytest

from ..loop import claim, serving
from . import resolved_recipe_fixtures as _resolved_recipe

MODE = {"instrument": serving.MATCHED_INSTRUMENT, "pairs": 5}


@pytest.fixture(autouse=True)
def _isolated_gpu_exclusion(tmp_path, monkeypatch):
    """Synthetic CPU windows must not wait on the host's real MI210 runner."""
    monkeypatch.setattr(claim, "DEVICE_LOCK", tmp_path / "mi210.lock")


def _inputs():
    recipe = serving.Recipe(name="matched", model="/fixture-model", device="none", ngl=0, np=1, temperature=0.6)
    return recipe, _resolved_recipe._resolve(recipe, backend="cpu"), (("p", b'{"prompt":[1],"n_predict":8}'),)


def _measure(calls):
    def measure(recipe, build, port, *, evidence, **kwargs):
        started = time.time()
        calls.append((str(build), kwargs["frozen_requests"]))
        evidence.append({"schema": serving.RESIDENCY_SCHEMA, "backend": "cpu",
                         "status": "not_applicable", "window_start": started,
                         "window_end": time.time(), "samples": 0})
        return 10 + len(calls) / 1000  # monotone: no modulo discontinuity for the AKX-FLOOR-REMEASURE-1 outlier guard
    return measure


def _floor(monkeypatch):
    recipe, launch, requests = _inputs()
    calls = []
    monkeypatch.setattr(serving, "_measure_once", _measure(calls))
    row = serving.calibrate_floor(recipe, _resolved_recipe.BUILD, samples=24, resolved_recipe=launch,
                                  frozen_requests=requests, **MODE)
    return recipe, launch, requests, row, calls
