"""Shared serving outlier guard fixtures."""

from __future__ import annotations

from ..loop import serving
from . import resolved_recipe_fixtures as _resolved_recipe

MODE = {"instrument": serving.MATCHED_INSTRUMENT, "pairs": 5}


REQUESTS = (("p", b'{"prompt":[1],"n_predict":8}'),)


def _inputs():
    recipe = serving.Recipe(name="outlier-guard", model="/fixture-model", device="none",
                            ngl=0, np=1, temperature=0.6)
    return recipe, _resolved_recipe._resolve(recipe, backend="cpu")


def _residency(idx, *, degraded):
    record = {"schema": serving.RESIDENCY_SCHEMA, "backend": "cpu",
             "status": "not_applicable", "window_start": float(idx),
             "window_end": float(idx), "samples": 0}
    if degraded:
        record["measurement_validity"] = {"status": "invalid",
                                          "failed_conditions": ["cpu_lifecycle"]}
    return record
