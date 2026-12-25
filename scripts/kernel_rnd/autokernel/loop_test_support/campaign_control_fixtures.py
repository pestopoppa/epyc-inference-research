from __future__ import annotations

from ..loop import campaign, campaign_control as control
from . import campaign_fixtures as _campaign_fixtures


def _resolved(campaign_id="unified-ak-test"):
    raw = _campaign_fixtures._manifest(production=[_campaign_fixtures._target("prod")])
    raw["campaign_id"] = campaign_id
    return campaign.resolve_manifest(campaign.CampaignManifest.from_dict(raw),
                                     registry_snapshot=_campaign_fixtures._registry())


def _command(resolved, request_id, operation, revision, generation=1):
    digest = control.command_digest(operation=operation, payload={},
                                    campaign_id=resolved.campaign_id,
                                    config_generation=generation)
    return {"schema": control.COMMAND_SCHEMA, "campaign_id": resolved.campaign_id,
            "config_generation": generation, "request_id": request_id,
            "operation": operation, "payload": {}, "payload_digest": digest,
            "expected_control_revision": revision}
