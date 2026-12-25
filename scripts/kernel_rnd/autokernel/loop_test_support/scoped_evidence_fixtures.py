"""Shared fixtures for scoped evidence tests."""

from __future__ import annotations

from ..loop import scoped_evidence as E

H = "a" * 64


H2 = "b" * 64


def scope(*, target="cpu", backend="llama_cpu", model="m", quant="q8",
          workload="decode", allocation="cores0-47"):
    return {"target": target, "backend": backend, "model": model, "quant": quant,
            "workload": workload, "allocation": allocation}


def claim_dict(*, target_scope=None, bound=2.0, dependencies=None,
               mechanism_digest=H):
    return {"schema": E.CLAIM_KEY_SCHEMA, "target_scope": target_scope or scope(),
            "control_identity": {"recipe": "anchor", "digest": H},
            "intervention_identity": {"recipe": "candidate", "digest": H2},
            "mechanism_identity": {"name": "thp", "implementation_digest": mechanism_digest},
            "estimand": "level", "metric": "tokens_per_second",
            "metric_direction": "higher",
            "effect_question": {"kind": "absolute_effect_bound", "bound": bound,
                                "unit": "percent"},
            "dependency_identities": dependencies or {"recipe:cpu": H}}


def finding_dict(claim, number, *, conclusion="positive", value=1.0,
                 epoch="epoch-1", frontier=None, raw_grade=None):
    return {"schema": E.FINDING_SCHEMA, "finding_id": f"finding-{number}",
            "source": {"schema": E.SOURCE_REF_SCHEMA, "event_id": f"event-{number}",
                       "artifact_digest": H, "locator": f"journal:{number}"},
            "claim_key": claim.to_dict(), "conclusion": conclusion, "value": value,
            "tested_scope": dict(claim.target_scope),
            "tested_question": dict(claim.effect_question),
            "raw_grade": raw_grade if raw_grade is not None else {"Q": "Witnessed", "T": "Attested"},
            "epoch": epoch, "record_class": "strict_search",
            "dependency_generations": {dep: 0 for dep in claim.dependency_identities},
            "intended_use_disposition": {"intended_use": "screen_out",
                                         "disposition": "certificate_candidate"},
            "authority_reference": "opaque-grade-ref", "frontier": number if frontier is None else frontier}


def finding(claim, number, **kwargs):
    return E.Finding.from_dict(finding_dict(claim, number, **kwargs))


def invalidation(event_id="inv-1", dependency="recipe:cpu", generation=1, frontier=100):
    return {"schema": E.INVALIDATION_SCHEMA, "event_id": event_id,
            "dependency_id": dependency, "generation": generation,
            "kind": "retraction", "frontier": frontier}


def trusted_index(findings, invalidations=(), **kwargs):
    return E.EvidenceIndex(
        findings, invalidations, current_epoch=kwargs.pop("current_epoch", "epoch-1"),
        scope_verifier=kwargs.pop("scope_verifier", lambda *_: True),
        use_verifier=kwargs.pop("use_verifier", lambda *_: True),
        result_verifier=kwargs.pop("result_verifier", lambda *_: True),
        support_rule_identity=kwargs.pop(
            "support_rule_identity", "test:registered-support:v1"), **kwargs)
