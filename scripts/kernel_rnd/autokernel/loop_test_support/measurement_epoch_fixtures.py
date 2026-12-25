"""Shared measurement epoch fixtures."""

from __future__ import annotations

from autokernel.loop import archive, campaign, run, serving

from . import campaign_fixtures as tc

RECIPE = {"name": "native-cpu", "flags": ["-O3"]}


EXEC = "a" * 64


REQUESTS = "b" * 64


def _resolved(*, model: str = "model-a", **actors) -> campaign.ResolvedCampaign:
    raw = tc._manifest(production=[tc._target("prod", model=model)])
    raw["actors"].update(actors)
    raw["fallbacks"] = {role: raw["fallbacks"].get(role, []) for role in raw["actors"]}
    manifest = campaign.CampaignManifest.from_dict(raw)
    return campaign.resolve_manifest(manifest, registry_snapshot=tc._registry())


def _epochs(resolved, *, anchor="c" * 40, execution=EXEC, requests=REQUESTS, pairs=5,
            target=None):
    """(full epoch, measurement epoch) exactly as run.py derives them."""
    target = target if target is not None else resolved.targets[0]
    inputs = {"cpu_execution_digest": execution, "frozen_prompt_digest": requests,
              "enrolled_manifest_digest": resolved.manifest_digest,
              "enrolled_target_digest": campaign._digest(target.to_dict()),
              "serving_instrument": {"version": serving.MATCHED_INSTRUMENT, "pairs": pairs}}
    full = archive.epoch_for(anchor_commit=anchor, build_recipe=RECIPE, host_state=inputs)
    measured = archive.epoch_for(anchor_commit=anchor, build_recipe=RECIPE,
                                 host_state=run.measurement_epoch_inputs(inputs, resolved))
    return full, measured
