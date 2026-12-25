from __future__ import annotations

from ..loop import experiment_plan as E

P = "b" * 64


def plan_dict(*, phase="confirmation", record_class="strict_search",
              intended_use="rank", n=2, paired=True, unit="session",
              instrument="bench", category="CANDIDATE", epoch="epoch-1",
              metric_direction="higher", calibration_ref=None):
    units = []
    for pair in range(n):
        for arm in ("anchor", "candidate"):
            index = len(units)
            units.append({"unit_id": f"{arm}-{pair}", "arm": arm,
                          "process_id": f"proc-{index}",
                          "expected_prompt_ids": ["p1", "p2"],
                          "order_index": index,
                          "pair_id": pair if paired else None})
    return {
        "schema": E.PLAN_SCHEMA, "plan_id": "plan-1", "campaign_id": "camp-1",
        "target_revision": "revision-1", "epoch": epoch,
        "instrument_class": instrument, "category": category, "phase": phase,
        "protocol_ref": "P-AK-SEARCH-1-A2" if phase == "discovery" else "P-test",
        "protocol_status": "ratified", "record_class": record_class,
        "intended_use": intended_use, "comparison_kind": "mechanism",
        "estimand": "level", "metric": "tokens_per_second",
        "metric_direction": metric_direction, "estimator_id": "median.v1",
        "unit": unit, "changed_factors": ["factor-a"],
        "anchor_identity": {"source": "anchor", "recipe": [1, 2]},
        "candidate_identity": {"source": "candidate", "recipe": [1, 3]},
        "expected_units": units,
        "stopping": {"kind": "fixed_n", "n_per_arm": n, "paired": paired},
        "required_witnesses": ["identity"],
        "calibration_ref": calibration_ref,
        "policy_snapshot": {"reference": "MEASUREMENT.md@FLOOR-UNIT-1",
                            "digest": P},
        "continuation_allowed": False,
    }


def _v2_plan_dict():
    source = plan_dict(instrument="serving")
    instrument = {"schema": "epyc.autokernel.loaded_serving_instrument_reference.v1",
                  "identity_sha256": "c" * 64, "configuration_complete": False,
                  "artifact": {"locator": "instrument.json", "sha256": "d" * 64,
                               "verified": True}}
    from autokernel import schemas
    instrument["reference_digest"] = schemas.content_hash(instrument)
    source["schema"] = E.PLAN_SCHEMA_V2
    source["loaded_instrument"] = instrument
    for arm in ("anchor_identity", "candidate_identity"):
        source[arm] |= {"schema": "epyc.autokernel.serving_arm_identity.v2",
                        "instrument_identity_sha256": "c" * 64,
                        "instrument_configuration_complete": False}
    return source


H = "a" * 64


def raw_dict(plan, unit_id, *, terminal=True, prompt_ids=None, screen="clean",
             reason=None, witnesses=None, value=10.0):
    spec = next(unit for unit in plan.expected_units if unit.unit_id == unit_id)
    return {"schema": E.UNIT_SCHEMA, "plan_digest": plan.digest,
            "unit_id": unit_id, "arm": spec.arm, "process_id": spec.process_id,
            "prompt_ids": list(prompt_ids or spec.expected_prompt_ids),
            "terminal": terminal, "value": value,
            "witnesses": witnesses or {"identity": {"status": "pass", "ref": "artifact:id"}},
            "recorded_screen": screen, "reason": reason,
            "artifact_digest": H, "observed_order_index": spec.order_index}


def complete_rows(plan):
    return tuple(E.RawUnit.from_dict(raw_dict(plan, unit.unit_id))
                 for unit in plan.expected_units)


def receipt_dict(*, unit="session", n=24, lower=1.0, upper=2.0,
                 confidence=.95):
    return {"schema": E.CALIBRATION_SCHEMA,
            "unit": unit, "harness": "harness.v1", "n": n,
            "interval": {"lower": lower, "upper": upper,
                         "confidence": confidence, "method_ref": "bootstrap.v1"},
            "estimator_id": "median.v1", "metric": "tokens_per_second",
            "value": 1.5, "anchor_identity": {"source": "anchor"},
            "candidate_identity": {"source": "candidate"},
            "raw_sample_digest": H,
            "unit_ids": [f"cal-{i}" for i in range(n)],
            "contention_model": {"neighbors": "none"},
            "host_state": {"host": "test"},
            "policy_ref": {"reference": "MEASUREMENT.md@FLOOR-UNIT-1",
                           "digest": P}}
