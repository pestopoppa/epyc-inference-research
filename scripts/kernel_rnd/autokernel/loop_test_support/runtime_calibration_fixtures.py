"""Shared fixtures for runtime calibration tests."""

from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager

import pytest

from ..loop import claim
from ..loop import measurement_capture as mc
from ..loop import runtime_calibration as calibration
from . import planned_serving_fixtures as _planned_serving
from . import runtime_treatment_fixtures as _runtime_treatment
from . import serving_preparation_fixtures as _serving_preparation


@contextmanager
def original_claim(path):
    # Real kernel flock on a private fixture file, not a physical CPU reservation.
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = claim.HeldCpuClaim({"device_id": "cpu", "cpu_list": "0",
                                     "regions": ["fixture"]}, [path])
        try:
            yield receipt
        finally:
            receipt._closing()


def exercise_original_calibration_reopen(tmp_path, monkeypatch):
    # Actual tiny HTTP transport, explicitly synthetic host admission. Its
    # sub-second requests cannot claim two real under-load host samples.
    monkeypatch.setattr(calibration.runtime_window, "launch_health",
        lambda *a, **k: calibration.schemas.Check(calibration.schemas.PASS, ("synthetic host fixture",)))
    pair, requests_log, pids = _runtime_treatment._fixture(tmp_path)
    prompts = _planned_serving._prompts(pair.anchor.template)
    store = mc.ArtifactStore(tmp_path / "captures")
    try:
        neutral = calibration.neutral_material(store=store, anchor=pair.anchor)
        assert neutral.anchor.execution_digest == neutral.candidate.execution_digest
        assert neutral.anchor.snapshot_digest != neutral.candidate.snapshot_digest
        assert calibration.neutral_material(store=store, anchor=pair.anchor) == neutral
        declared = _serving_preparation.statistics()  # Two fixture blocks cannot claim a full calibration.
        def open_frame(holder):
            return calibration.DirectCalibration(store=store, held_claim=holder,
                campaign_id="calibration-campaign", epoch="original", anchor=pair.anchor,
                neutral=neutral, prompts=prompts, statistical=declared,
                host_state={"scope": "fixture host identity, not health PASS"})
        with original_claim(tmp_path / "private.lock") as holder:
            session = open_frame(holder)
            observe, calls = holder.observe, []
            def interrupted():
                calls.append(True)
                if len(calls) == 5:
                    raise RuntimeError("fixture interruption between original launches")
                return observe()
            monkeypatch.setattr(holder, "observe", interrupted)
            with pytest.raises(RuntimeError, match="between original"):
                session.collect()
            monkeypatch.setattr(holder, "observe", observe)
            assert len(session.launches) == 2 and session.pending is None
            first = list(session.launches)
        assert len(pids.read_text().splitlines()) == 2
        with original_claim(tmp_path / "private.lock") as holder:
            recovered = open_frame(holder)
            assert recovered.launches == first
            result = recovered.collect()
            assert recovered.launches[:2] == first
            solve = recovered.reopen(result)
            assert not solve.accepted
            assert len(recovered.launches) == 8
        assert len(pids.read_text().splitlines()) == 8
        assert len(requests_log.read_text().splitlines()) == 32
        with original_claim(tmp_path / "private.lock") as holder:
            completed = open_frame(holder)
            assert completed.collect() == result
        assert len(pids.read_text().splitlines()) == 8
        # Rehashing a substituted numeric summary cannot replace original HTTP.
        original_ref = completed.launches[0]["artifact"]
        original = dict(store.read(original_ref["locator"], original_ref["sha256"]))
        original["value"] += 1
        changed = store.write("direct-calibration-launch", original)
        altered = [{**completed.launches[0], "artifact": changed.to_dict()},
                   *completed.launches[1:]]
        with pytest.raises(calibration.RuntimeCalibrationRefused, match="original HTTP rates"):
            completed._material(altered)
        with monkeypatch.context() as patch:
            patch.setattr(calibration, "_solve", lambda *args: None)
            with pytest.raises(calibration.RuntimeCalibrationRefused, match="source moved"):
                completed.reopen(result)
        # An unresolved original launch can never be turned into another launch.
        state = json.loads((store.root / completed.state_name).read_text())
        state["solution"] = None
        state["pending"] = {"original_launch": "no completed boundary"}
        from ..loop import status
        status.write_json(store.root, completed.state_name, state)
        with original_claim(tmp_path / "private.lock") as holder:
            from ..loop.loop import RunAborted
            with pytest.raises(RunAborted, match="cleanup unresolved; no fallback measurement"):
                open_frame(holder)
        assert len(pids.read_text().splitlines()) == 8
    finally:
        store.close()
