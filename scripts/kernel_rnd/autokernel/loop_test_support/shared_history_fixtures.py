"""Shared shared history fixtures."""

from __future__ import annotations

from ..controller import experiments


def _record(root, index=0, **changes):
    attempt = {"mechanism_id": f"mechanism-{index}", "status": "measured_null",
        "statement": "reduce redundant unpacking", "falsifier": "no reduction in loads",
        "target_surface": "ggml/src/ggml-cpu/ops.cpp", "target_symbol": "unpack",
        "reason": "original window was cold; do not treat as settled refutation",
        "effect_fraction": 0.123456789, "exact_attribution_effect_fraction": 0.234567891,
        "target_runtime_effect_fraction": 0.345678912,
        "research_scope": {"model": {"path": "/original/model.gguf", "sha256": "a" * 64},
            "quant": "Q4_K", "backend": "cpu", "measurement_surface": "serving-np1",
            "recipe": {"original_threads": 96}, "request_digest": "b" * 64}}
    attempt.update(changes)
    with experiments.ExperimentStore(root) as store:
        store.record(attempt, epoch="original-epoch", recorded_at=f"2026-09-10T01:{index:02}:00Z",
                     campaign_id="original-campaign")
    return attempt
