"""Shared fixtures extracted from test_controls.py (no test-to-test imports)."""
from __future__ import annotations

import contextlib
import dataclasses
import tempfile
import unittest
from pathlib import Path

from .. import schemas, storage
from . import api, controls
from . import statistics as ak_statistics

_HERE = str(Path(__file__).resolve().parent)
_COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _sha(seed: str) -> str:
    return schemas.content_hash({"seed": seed})


def _anchor(seed: str = "anchor") -> api.AnchorIdentity:
    return api.AnchorIdentity(
        source_commit=_COMMIT,
        binary_sha256=_sha(f"{seed}-binary"),
        linkage_sha256=_sha(f"{seed}-linkage"),
        measurement_event_ids=("ake-anchor-001",),
    )


def _gate(gate_id: str, gate_class: str, outcome: str = schemas.PASS,
          *, requires_anchor: bool = False) -> api.GateResult:
    return api.GateResult(
        gate_id=gate_id, gate_class=gate_class,
        check=schemas.Check(outcome, () if outcome == schemas.PASS else ("fixture",)),
        requires_anchor=requires_anchor)


def _effect(value: float, *, e_value: float = 100.0, threshold: float = 20.0,
            mde: float = 0.05, noise_floor: float = 0.02, blocks: int = 10,
            stratum: str = api.STRATUM_SELECTION,
            direction: str = "higher_better") -> api.EffectEstimate:
    return api.EffectEstimate(
        metric="decode_tps", metric_direction=direction, value=value,
        e_value=e_value, threshold=threshold, mde=mde, noise_floor=noise_floor,
        paired_blocks=blocks, stratum=stratum,
        raw_samples=(1.0, 2.0, 3.0), raw_samples_ref="ev-raw-001")


def _search_grade(satisfied: bool = True, failed: tuple = ()) -> api.SearchGradeResult:
    return api.SearchGradeResult(
        satisfied=satisfied,
        evaluated=tuple(c.id for c in api.SEARCH_GRADE_CONJUNCTS),
        failed=failed, not_applicable=(),
        reasons=tuple((cid, ("fixture",)) for cid in failed))


def _void_scan(*reasons: str) -> api.VoidScan:
    findings = tuple(
        api.VoidFinding(reason=reason, protocol_phrase=api.VOID_REASON_PHRASES[reason],
                        outcome=schemas.FAIL, detail=("fixture",))
        for reason in reasons)
    return api.VoidScan(findings=findings, evaluated=api.VOID_REASONS, not_applicable=())


def _verdict(*, tier: str = "T1", gates: tuple = (),
             effect=None, anchor=None, voids: tuple = (),
             search_satisfied: bool = True) -> api.Verdict:
    """Build a real `api.Verdict` through the only constructor that exists."""
    return api.compute_verdict(
        tier=tier,
        gates=gates or (_gate("g-correct", api.GATE_CORRECTNESS),),
        void_scan=_void_scan(*voids),
        search_grade=_search_grade(search_satisfied),
        anchor=_anchor() if anchor is None else anchor,
        effect=effect,
    )


def _cadence(**kwargs) -> controls.AACadence:
    defaults = {"every_n_windows": 5, "every_n_seconds": 3600.0,
                "declared_at": "2026-08-03T00:00:00Z"}
    defaults.update(kwargs)
    return controls.AACadence(**defaults)


def _rotation(**kwargs) -> controls.SeedRotationSchedule:
    defaults = {"rotate_every_windows": 10, "declared_at": "2026-08-03T00:00:00Z"}
    defaults.update(kwargs)
    return controls.SeedRotationSchedule(**defaults)


def _declaration(**kwargs) -> controls.HistoricalWinReplayDeclaration:
    defaults = {
        "win_id": "iqk-prefill-port",
        "backend": "llama_cpu",
        "phase": "prefill",
        "reference_direction": "higher_better",
        "reference_band": controls.ReferenceBand(low=0.30, high=0.45),
        "evidence_locator": "/repo/data/ak-x/iqk.json",
        "durability_class": "carried_in_git",
    }
    defaults.update(kwargs)
    return controls.HistoricalWinReplayDeclaration(**defaults)


def _bundle(**kwargs) -> controls.ControlBundle:
    defaults = {
        "pinned_definitions_digest": controls.CONTROL_DEFINITIONS_DIGEST,
        "aa_cadence": _cadence(),
        "seed_rotation": _rotation(),
        "historical_win_replays": (_declaration(),),
        "source_label": "evaluator-bundle@fixture",
    }
    defaults.update(kwargs)
    return controls.resolve_control_bundle(**defaults)


def _escalation(decision: str = controls.OPERATOR_DECISION_PROCEED_ON_FOUR,
                **kwargs) -> controls.OperatorEscalation:
    defaults = {
        "escalation_ref": "op-esc-2026-08-03-01",
        "raised_at": "2026-08-03T09:00:00Z",
        "decision": decision,
    }
    if decision != controls.OPERATOR_DECISION_PENDING:
        defaults["decided_at"] = "2026-08-03T10:00:00Z"
        defaults["decided_by"] = "operator"
    defaults.update(kwargs)
    return controls.OperatorEscalation(**defaults)


def _available(declaration=None) -> controls.HistoricalWinResolution:
    declaration = declaration or _declaration()
    return controls.HistoricalWinResolution(
        backend=declaration.backend, available=True, declaration=declaration,
        durability_outcome=schemas.PASS,
        check=schemas.Check(schemas.PASS, ("fixture: resolves in-repo",)))


def _unavailable(reason: str = "no entry for this backend",
                 outcome: str = schemas.FAIL) -> controls.HistoricalWinResolution:
    return controls.HistoricalWinResolution(
        backend="llama_cpu", available=False, declaration=None,
        marker=controls.HISTORICAL_REPLAY_UNAVAILABLE,
        check=schemas.Check(outcome, (reason,)))


def _context(**kwargs) -> controls.ControlContext:
    defaults = {
        "campaign_id": "ak-llama_cpu-fixture-20260803",
        "backend": "llama_cpu",
        "phase": "prefill",
        "cell_class": "microbench",
        "window_id": "win-001",
        "historical": _available(),
        "neutral_dispersion": schemas.Check(schemas.PASS, ("fixture",)),
    }
    defaults.update(kwargs)
    return controls.ControlContext(**defaults)


class _FixtureRunner:
    """A fixture, and named one. Runs nothing; hands back prepared observations."""

    runner_id = "ak3-test-fixture-runner/v1"

    def __init__(self, observations: dict):
        self._observations = dict(observations)
        self.calls = []

    def run_control(self, definition, context):
        self.calls.append((definition.control_id, context.window_id))
        try:
            return self._observations[definition.control_id]
        except KeyError:
            raise AssertionError(
                f"fixture runner has no observation for {definition.control_id!r}") from None


def _passing_observation(control_id: str) -> controls.ControlObservation:
    """A control result that satisfies that control's requirement. Built per
    control from a REAL verdict, never from a hand-stamped PASS."""
    if control_id == controls.CONTROL_POSITIVE:
        return controls.ControlObservation(
            control_id=control_id, ran=True,
            verdict=_verdict(tier="T1", effect=_effect(0.30)))
    if control_id == controls.CONTROL_NEUTRAL:
        return controls.ControlObservation(
            control_id=control_id, ran=True, verdict=_verdict(effect=_effect(0.001)),
            abs_effects=(0.001, 0.002))
    if control_id == controls.CONTROL_DEGRADED_NEGATIVE:
        return controls.ControlObservation(
            control_id=control_id, ran=True,
            verdict=_verdict(
                gates=(_gate("g-correct", api.GATE_CORRECTNESS, schemas.FAIL),),
                effect=_effect(0.90)))
    if control_id == controls.CONTROL_AA:
        return controls.ControlObservation(
            control_id=control_id, ran=True, verdict=_verdict(effect=_effect(0.001)),
            abs_effects=(0.001, 0.002))
    return controls.ControlObservation(
        control_id=control_id, ran=True,
        verdict=_verdict(tier="T2", effect=_effect(0.36)), promoted=True,
        observed_magnitude=0.36, observed_direction="higher_better")


def _other_observations(exclude: str) -> tuple:
    return tuple(_passing_observation(cid) for cid in controls.CONTROL_IDS
                 if cid != exclude)


def _all_observations() -> tuple:
    return tuple(_passing_observation(cid) for cid in controls.CONTROL_IDS)


@contextlib.contextmanager
def _rebound_definitions(definitions: tuple):
    """Rebind the module's control definitions, and always put them back."""
    original = controls.CONTROL_DEFINITIONS
    controls.CONTROL_DEFINITIONS = definitions
    try:
        yield
    finally:
        controls.CONTROL_DEFINITIONS = original


# =============================================================================
# The definitions and the hash-pinned bundle
# =============================================================================

__all__ = ['Path', '_COMMIT', '_FixtureRunner', '_HERE', '_all_observations', '_anchor', '_available', '_bundle', '_cadence', '_context', '_declaration', '_effect', '_escalation', '_gate', '_other_observations', '_passing_observation', '_rebound_definitions', '_rotation', '_search_grade', '_sha', '_unavailable', '_verdict', '_void_scan', 'ak_statistics', 'api', 'contextlib', 'controls', 'dataclasses', 'schemas', 'storage', 'tempfile', 'unittest']
