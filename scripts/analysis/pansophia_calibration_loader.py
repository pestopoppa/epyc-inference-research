"""Adapt caller-provided local Pansophia rows for personal non-commercial use."""

import json
from collections.abc import Collection, Iterable, Iterator, Mapping
from pathlib import Path

PROVENANCE_TABLE = (
    Path(__file__).resolve().parents[2]
    / "data/quant_companion_tail_metrics_20261231/pansophia_provenance_table.json"
)
BLENDS = frozenset({"balanced", "multilingual"})
SIZES_MB = frozenset({1, 5, 10, 25, 50, 100})


def calibration_config(blend: str, size_mb: int) -> str:
    """Return the release config name for either supported calibration blend."""
    if blend not in BLENDS or type(size_mb) is not int or size_mb not in SIZES_MB:
        raise ValueError("expected balanced or multilingual and a released integer size in MB")
    return f"{blend}-{size_mb}mb"


def load_calibration_prompts(
    rows: Iterable[Mapping[str, object]],
    *,
    blend: str,
    size_mb: int,
    config: str,
    split: str,
    approved_sources: Collection[str],
    text_field: str = "text",
) -> Iterator[str]:
    """Yield prompts from locally decoded rows and caller-supplied export metadata.

    Supply the release config and split of the local export. Row config and
    split columns describe upstream sources. The caller verifies source terms
    and retains applicable attribution before listing an approved source.
    """
    if config != calibration_config(blend, size_mb) or split != "train":
        raise ValueError("local export must match the requested calibration config and train split")
    if text_field not in {"text", "text_chatml"}:
        raise ValueError("expected text or text_chatml")
    table = json.loads(PROVENANCE_TABLE.read_text(encoding="utf-8"))
    known = {entry["source"] for entry in table["sources"]}
    approved = frozenset(approved_sources)
    if not approved or not approved <= known:
        raise ValueError("approved_sources must list known, locally reviewed sources")
    for row in rows:
        source = row.get("source")
        if not isinstance(source, str) or source not in known:
            raise ValueError("unknown or missing Pansophia row source")
        if source in approved:
            prompt = row.get(text_field)
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"missing or blank {text_field} for {source}")
            yield prompt
