"""Shared fixtures for runtime admission tests."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ..evaluator import api, controls
from ..evaluator import statistics as st
from ..evaluator._controls_fixtures import _available, _passing_observation
from ..loop import (
    gates,
    serving,
)
from ..loop import measurement_capture as mc
from ..loop import native_server_response as response
from ..loop import resolved_recipe as rr
from ..loop import runtime_admission as admission
from ..loop import runtime_calibration as rc
from ..loop import runtime_window as rw
from ..loop.unified_planner import RuntimeDimension, enumerate_runtime_dimensions
from . import glm_frozen_requests_fixtures as _glm_frozen_requests
from . import resolved_recipe_fixtures as _resolved_recipe
from . import runtime_calibration_fixtures as _runtime_calibration
from . import runtime_evaluator_fixtures as _runtime_evaluator
from . import runtime_treatment_fixtures as _runtime_treatment
from . import serving_preparation_fixtures as _serving_preparation

_LAUNCHES = []


_FAIL_ONCE = []


def fixture_measure(template, build, port, *, response_capture, observation, frozen_requests,
                    resolved_recipe, observation_session):
    # Top-level fixture callable: no hidden closure substituted into the original
    # response producer's prospectively checked callable configuration.
    _LAUNCHES.append(resolved_recipe.execution_digest)
    rate = 50 if dict(resolved_recipe.launch_env)["GGML_IQK"] == "0" else 100
    if template.threads != serving.Recipe.__dataclass_fields__["threads"].default:
        rate *= 2
    rows, start = [], time.monotonic()
    for phase in response.PHASES:
        for slot, (name, raw) in enumerate(frozen_requests):
            request = json.loads(raw)
            payload = json.dumps({"stop": True, "content": "x" * request["n_predict"],
                "tokens": [11] * request["n_predict"], "timings": {
                    "predicted_n": request["n_predict"], "predicted_per_second": rate}}).encode()
            begin, end = time.monotonic(), time.monotonic()
            rows.append(response.RawServerResponse(phase, slot, name, raw, payload, begin, end, None))
    receipt = response_capture.seal(rows, process_pid=os.getpid(),
        request_started_monotonic_s=start, request_ended_monotonic_s=time.monotonic())
    observation.append({"server_responses": receipt, "process_pid": os.getpid(),
        "residency": {"window_start": start, "window_end": time.monotonic(),
                      "backend": "cpu", "status": "not_applicable"}})
    observation_session.finish()
    if _FAIL_ONCE and template.threads != serving.Recipe.__dataclass_fields__["threads"].default:
        _FAIL_ONCE.pop()
        observation_session.finish()
        from ..loop.loop import MeasurementInvalid
        raise MeasurementInvalid("synthetic terminal invalid arm after owned teardown", {"fixture": True})
    return rate


def installed_fixture(tmp_path, monkeypatch, *, campaign_id="ak-calibration-fixture"):
    pair, _, _ = _runtime_treatment._fixture(tmp_path)
    old = pair.anchor
    template = replace(old.template, np=1, temperature=0.0, top_k=1)
    anchor = rr.resolve_canonical_launch(template, build_dir=old.build_dir,
        command_argv=template.server_argv(Path(old.build_dir), old.port), topology_prefix=(),
        launch_environment={**dict(old.launch_env), "GGML_IQK": "1"},
        artifact_identities={"model": old.model.to_dict(), "drafter": None,
            "executable": old.executable.to_dict(), "dsos": [row.to_dict() for row in old.dsos]},
        backend="cpu", environment_policy=_resolved_recipe._policy("GGML_IQK"), port=old.port,
        runtime_binary_dir=old.runtime_binary_dir, runtime_ld_paths=old.runtime_ld_paths,
        provenance=dict(old.provenance))
    pair = enumerate_runtime_dimensions(anchor, (RuntimeDimension("threads", "threads",
        anchor.template.threads, anchor.template.threads + 1, "fixture original treatment"),))[0]
    prompts = _glm_frozen_requests._manifest({"prompt": [1, 2, 3], "n_predict": 8, "temperature": 0.0,
        "top_k": 1, "seed": 42, "cache_prompt": False, "ignore_eos": True,
        "return_tokens": True, "stream": False})
    declared = _serving_preparation.statistics()
    declared = replace(declared, commitment=st.StoppingRuleCommitment.commit(
        declared.stopping_rule, campaign_id=campaign_id,
        committed_at=declared.commitment.committed_at))
    def collect(frame):
        result = frame.store.write("fixture-numeric-calibration", {"frame": frame.identity})
        frame.solution = result.to_dict()
        frame._checkpoint()
        return result
    def reopen(frame, reference):
        assert frame.store.read(reference.locator, reference.sha256)["frame"] == frame.identity
        base = 50 if dict(frame.pairs["aa"].anchor.launch_env).get("GGML_IQK") == "0" else 100
        inputs = _runtime_evaluator.make_inputs(cell_class="serving", stopping_rule=declared.stopping_rule,
            aa_blocks=_runtime_evaluator.make_blocks(200, effect=0, noise=.01, seed=1, base=base),
            neutral_blocks=_runtime_evaluator.make_blocks(200, effect=0, noise=.01, seed=2, base=base),
            anchor_calibration_values=tuple(base + .1 * (n % 5 - 2) for n in range(200)))
        return st.solve_calibration(inputs)
    def boundaries(config, held, *, marker):
        return {"snapshot": {"marker": marker}, "claim": held.observe(), "fixture": "not host health"}
    def attest(window, rows, reduction, panel, anchor, raw_ref):
        return _runtime_evaluator.window(anchor_at_open=anchor, anchor_at_close=anchor,
            stopping_rule_id=window.statistical.stopping_rule.rule_id,
            order_seed=window.statistical.campaign_seed, raw_evidence_ref=raw_ref,
            **panel, **reduction.window_checks)
    def historical(**kwargs):
        body = {"fixture": "separate historical T2", "campaign": kwargs["campaign_id"], "index": kwargs["window_index"]}
        ref = kwargs["store"].write("fixture-historical", body)
        if kwargs["reference"] is not None:
            assert kwargs["reference"] == ref.to_dict()
        return _available(), _passing_observation(controls.CONTROL_HISTORICAL_WIN_REPLAY), ref
    counter = []
    monkeypatch.setattr(sys.modules[__name__], "_LAUNCHES", counter)
    monkeypatch.setattr(rc.DirectCalibration, "collect", collect)
    monkeypatch.setattr(rc.DirectCalibration, "reopen", reopen)
    monkeypatch.setattr(rc.DirectCalibration, "validity", lambda self:
        admission.schemas.Check(admission.schemas.PASS, ("synthetic host fixture, not hardware health",)))
    monkeypatch.setattr(rw, "boundary", boundaries)
    monkeypatch.setattr(rw, "launch_health", lambda *a, **k:
        admission.schemas.Check(admission.schemas.PASS, ("synthetic host fixture",)))
    monkeypatch.setattr(admission, "_window_checks", attest)
    monkeypatch.setattr(gates, "op_correctness", lambda *a, **k: gates.Verdict("correctness", True, "synthetic oracle"))
    monkeypatch.setattr(serving, "_measure_once", fixture_measure)
    historical_fixture = SimpleNamespace(run_or_reopen=historical)
    monkeypatch.setitem(sys.modules, "autokernel.loop.direct_historical_control", historical_fixture)
    monkeypatch.setattr(sys.modules["autokernel.loop"], "direct_historical_control",
                        historical_fixture, raising=False)
    store = mc.ArtifactStore(tmp_path / "captures")
    worktree = Path(__file__).resolve().parents[4]
    commit = __import__("subprocess").check_output(["git", "-C", str(worktree), "rev-parse", "HEAD"], text=True).strip()
    def owner(holder):
        return admission.RuntimeAdmission(store=store, held_claim=holder,
            campaign_id=campaign_id, epoch="fixture", original=anchor,
            prompts=prompts, statistical=declared, host_state={"fixture": "not host health"},
            worktree=worktree, source_commit=commit)
    return pair, store, counter, owner


def exercise_measured_negative_panel(tmp_path, monkeypatch):
    pair, store, counter, make_owner = installed_fixture(tmp_path, monkeypatch)
    original = admission.DirectGates.run_gates
    def broken_negative(self, request):
        result = original(self, request)
        # Deliberately defective fixture instrument: fails to catch wrong work.
        # The harness must detect its actual bad verdict and prevent retention.
        if any(row[2] == "candidate" and row[3]["recipe"]["template"]["n_predict"] <
               json.loads(self.original_prompts.prompts[0].body)["n_predict"] for row in self.rows):
            return (api.GateResult("fixture_missed_wrong_work", api.GATE_CORRECTNESS,
                                  admission.schemas.Check(admission.schemas.PASS)),)
        return result
    monkeypatch.setattr(admission.DirectGates, "run_gates", broken_negative)
    try:
        with _runtime_calibration.original_claim(tmp_path / "private.lock") as holder:
            owner = make_owner(holder)
            row = owner.compare(pair)
            assert row["decisive"] is None
            assert row["control_panel"]["may_rank"] is False
            with pytest.raises(admission.ControlPanelRefused, match="lacks original admission"):
                owner.retain(row, pair.anchor)
            assert owner.selected() == pair.anchor
            assert counter
    finally:
        store.close()
