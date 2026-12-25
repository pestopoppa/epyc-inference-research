"""Shared anchor fixtures."""

from __future__ import annotations

import statistics as st

from autokernel.loop import bench
from autokernel.loop import run as run_mod

FLOOR = run_mod.noise_floor_pct("pp512", 5,
                                f"{bench.MEASURED_FLOOR_MODEL_STEM}.gguf")


CHAMPION = "5ad3e36d" + "0" * 32


def _comparison(effect_pct, *, anchor_samples=None, candidate_samples=None,
                pairs=5, surface="pp512", drift=False):
    """A `Comparison` whose `effect` is COMPUTED from its own samples.

    The fixture therefore cannot lie about its own number -- if the samples do not
    produce the effect a test names, the test's assertion on `effect_pct` fails before
    anything about the guard is exercised.
    """
    left = list(anchor_samples or [100.0] * 9)
    right = list(candidate_samples
                 or [100.0 * (1 + effect_pct / 100.0)] * 9)
    return bench.Comparison(
        surface=surface, anchor_samples=left, candidate_samples=right,
        effect=st.median(right) / st.median(left) - 1.0,
        estimator="median_over_median", pairs=pairs, noise_floor_pct=FLOOR,
        residency={"invocations": 2 * pairs, "resident": 2 * pairs},
        anchor_drift_pct=bench.drift_pct(left) if drift else 0.0,
        candidate_drift_pct=bench.drift_pct(right) if drift else 0.0)
