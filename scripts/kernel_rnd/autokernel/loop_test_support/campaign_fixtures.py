from __future__ import annotations

from ..loop import campaign


def _artifact(kind: str, ref: str, digit: str = "a") -> dict:
    return {"schema": campaign.ARTIFACT_SCHEMA, "kind": kind, "ref": ref,
            "path": f"/artifacts/{kind}/{ref}", "sha256": digit * 64}


def _target(target_id: str, *, request_id: str = "request-1", backend: str = "gpu",
            model: str = "model-a", build: str = "build-a", recipe: str = "recipe-a",
            baseline: str | None = "production-v9", roles=("candidate",),
            obligations=("gpu-serving",), context: int = 16384,
            concurrency: int = 4) -> dict:
    row = {"schema": campaign.TARGET_SCHEMA, "request_id": request_id,
           "target_id": target_id, "backend": backend, "model_ref": model,
           "build_ref": build, "recipe_ref": recipe, "context": context,
           "concurrency": concurrency, "speculation": "self_draft", "env": {"KNOB": "1"},
           "metric": "aggregate_tok_s", "metric_direction": "higher",
           "roles": list(roles), "required_obligations": list(obligations)}
    if baseline is not None:
        row["baseline_ref"] = baseline
    return row


def _manifest(*, request_id: str = "request-1", production=None, seeds=None) -> dict:
    return {"schema": campaign.MANIFEST_SCHEMA, "campaign_id": "unified-ak-test",
            "request_id": request_id, "source_snapshot": {"kernel": "ef81196d5",
                                                            "recipes": "1d9733f1"},
            "resources": {"schema": campaign.RESOURCE_SCHEMA,
                          "cpu_logical": [0, 1], "gpu_ids": ["ROCm0"],
                          "stage_timeout_s": 900, "build_timeout_s": 1800,
                          "build_jobs": 8, "max_builds": 2},
            "objective_ref": "objective/aggregate-throughput-v1",
            "actors": {"planner": "gpt-5.6-sol", "critic": "fable-5.1"},
            "fallbacks": {"planner": ["gpt-5.5"], "critic": []},
            "production": production if production is not None else [],
            "seeds": seeds if seeds is not None else []}


def _registry(*, baseline_digit: str = "d") -> dict:
    return {"source": {"ef81196d5": _artifact("source", "ef81196d5", "1"),
                       "1d9733f1": _artifact("source", "1d9733f1", "2")},
            "model": {"model-a": _artifact("model", "model-a", "a"),
                      "model-b": _artifact("model", "model-b", "b")},
            "build": {"build-a": _artifact("build", "build-a", "c"),
                      "production-v9": _artifact("build", "production-v9", baseline_digit)},
            "recipe": {"recipe-a": _artifact("recipe", "recipe-a", "e")}}
