"""Shared production fixtures."""

from __future__ import annotations

import json
from pathlib import Path

from autokernel.loop import bench, gates, production

SEEDS = Path(__file__).resolve().parent.parent / "loop" / "seeds"


PUBLISHED = json.loads(
    (SEEDS / "champion-vs-production.published.json").read_text(encoding="utf-8"))


MEASURED = json.loads(
    (SEEDS / "champion-vs-production.measurement.json").read_text(encoding="utf-8"))


CHAMPION = MEASURED["champion_commit"]


V9 = PUBLISHED["baseline"]["commit"]


V9_LABEL = PUBLISHED["baseline"]["label"]


def _resolve():
    return V9, V9_LABEL


def _comparison(surface: str = "tg128") -> bench.Comparison:
    """The REAL comparison dataclass over the REAL measured samples."""
    row = MEASURED["surfaces"][surface]
    return bench.Comparison(
        surface=row["surface"], anchor_samples=list(row["anchor_samples"]),
        candidate_samples=list(row["candidate_samples"]), effect=row["effect"],
        estimator=row["estimator"], pairs=row["pairs"],
        noise_floor_pct=row["noise_floor_pct"], residency=dict(row["residency"]),
        device_seconds=row["device_seconds"],
        anchor_drift_pct=row["anchor_drift_pct"],
        candidate_drift_pct=row["candidate_drift_pct"])


def _built(dest) -> gates.Verdict:
    (Path(dest) / "bin").mkdir(parents=True, exist_ok=True)
    (Path(dest) / "bin" / "llama-bench").write_text("elf", encoding="utf-8")
    return gates.Verdict("compile", True)


def _warm_baseline(root: Path) -> Path:
    """A cache in the state the verified prebuilt is in: binary present, no stamp."""
    base = root / "v9-build"
    _built(base)
    return base


def _refresh(store: Path, base: Path, *, champion=CHAMPION, surface="tg128",
             compare=None, build_baseline=None, champion_build=None,
             resolve=_resolve, note=None):
    return production.refresh(
        store=store, champion_commit=champion,
        champion_build=champion_build or (store / "anchor-gen-001"),
        baseline_build=base, build_baseline=build_baseline, resolve=resolve,
        compare=compare or (lambda _b, _c: _comparison(surface)), note=note)
