"""Hermetic original-control ownership and replay, never inference/measurements."""
from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from . import direct_historical_control as owner
from .measurement_capture import ArtifactStore
from ..loop_test_support.direct_historical_control_fixtures import held, synthetic_execution


def invoke(store, claim, **kwargs):
    return owner.run_or_reopen(store=store, held_claim=claim,
        campaign_id=kwargs.pop("campaign_id", "ak-test-historical-original"), window_index=0, **kwargs)


def forbidden(*args, **kwargs):
    pytest.fail("replay attempted original launch/write/live observation")


def test_available_history_missing_execution_is_retained_not_backend_unavailable(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "artifacts")
    monkeypatch.setattr(owner.lc, "INSTRUMENT_BINARY", tmp_path / "absent" / "llama-bench")
    with held(tmp_path) as claim:
        resolution, observation, ref = invoke(store, claim)
        assert resolution.available
        assert not observation.ran
        assert "missing" in observation.could_not_run_reason
        assert observation.evidence_ref
        monkeypatch.setattr(owner, "_collect", forbidden)
        # Preserve the original source identity here: the reader compares it,
        # and changing the callable above intentionally changes that identity.
        original = owner._read(store, owner.NAMESPACE, ref.to_dict())
        declaration = owner._read(store, "direct-historical-declaration", original["declaration"])
        monkeypatch.setattr(owner, "source_identity", lambda: declaration["source"])
        monkeypatch.setattr(ArtifactStore, "write", forbidden)
        monkeypatch.setattr(claim, "observe", forbidden)
        fresh = ArtifactStore(store.root)
        reopened = invoke(fresh, claim, reference=ref.to_dict())
        assert reopened[0] == resolution
        assert reopened[1].to_dict() == observation.to_dict()
        assert reopened[2] == ref
        monkeypatch.undo()


def test_missing_caller_reference_reopens_original_result_without_reissuing(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "artifacts")
    monkeypatch.setattr(owner.lc, "INSTRUMENT_BINARY", tmp_path / "absent" / "llama-bench")
    with held(tmp_path) as claim:
        original = invoke(store, claim)
        assert invoke(store, claim)[2] == original[2]
        assert len(list(store.root.glob("historical-control-*"))) == 1


def test_nonprefix_historical_campaign_is_receipt_bound_and_blank_refused(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "artifacts")
    monkeypatch.setattr(owner.lc, "INSTRUMENT_BINARY", tmp_path / "absent" / "llama-bench")
    with held(tmp_path) as claim:
        _, _, ref = invoke(store, claim, campaign_id="glm-5.3-flash-runtime")
        assert invoke(store, claim, campaign_id="glm-5.3-flash-runtime",
                      reference=ref.to_dict())[2] == ref
        with pytest.raises(owner.HistoricalControlRefused, match="campaign"):
            invoke(store, claim, campaign_id="other-runtime", reference=ref.to_dict())
        with pytest.raises(owner.HistoricalControlRefused, match="campaign identity"):
            invoke(store, claim, campaign_id=" ")


@pytest.mark.parametrize("change", ["campaign", "window", "frame", "source"])
def test_original_reference_cannot_relabel_identity(tmp_path, monkeypatch, change):
    store = ArtifactStore(tmp_path / "artifacts")
    monkeypatch.setattr(owner.lc, "INSTRUMENT_BINARY", tmp_path / "absent" / "llama-bench")
    with held(tmp_path) as claim:
        _, _, ref = invoke(store, claim)
        args = dict(store=store, held_claim=claim, campaign_id="ak-test-historical-original",
                    window_index=0, reference=ref.to_dict())
        if change == "campaign":
            args["campaign_id"] = "ak-foreign"
        elif change == "window":
            args["window_index"] = 1
        elif change == "frame":
            monkeypatch.setattr(owner.lc, "PROMPT_TOKENS", 2048)
        else:
            monkeypatch.setattr(owner, "source_identity", lambda: {"foreign": True})
        with pytest.raises(owner.HistoricalControlRefused):
            owner.run_or_reopen(**args)


def test_actual_rule_commitment_precedes_measurement_and_reopens_without_commit(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "artifacts")
    rule = owner.lc._control_stopping_rule()
    declaration = {"control_campaign_id": "ak-test-historical-rule"}
    reference = owner._stopping_commitment(store, declaration, rule)
    measured_at = datetime.now(timezone.utc).isoformat()
    monkeypatch.setattr(owner.st.StoppingRuleCommitment, "commit", forbidden)
    monkeypatch.setattr(ArtifactStore, "write", forbidden)
    value = owner._stopping_commitment(store, declaration, rule,
        reference=reference.to_dict(), measured_at=measured_at)
    assert value.verify(rule).outcome == "PASS"
    assert value.committed_at <= measured_at
    with pytest.raises(owner.HistoricalControlRefused, match="before measurement"):
        owner._stopping_commitment(store, declaration, rule,
            reference=reference.to_dict(), measured_at="2020-01-01T00:00:00+00:00")


def test_deadline_refuses_before_any_launch(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "artifacts")
    monkeypatch.setattr(owner.lc, "_measure", forbidden)
    with held(tmp_path) as claim:
        resolution, observation, _ = invoke(store, claim, deadline_monotonic_s=0.0)
        assert resolution.available and not observation.ran
        assert "budget exhausted" in observation.could_not_run_reason


def test_smaller_original_claim_is_explicit_not_run_not_smaller_control(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "artifacts")
    monkeypatch.setattr(owner.lc, "_measure", forbidden)
    with held(tmp_path, cpu_list="0") as claim:
        resolution, observation, _ = invoke(store, claim)
        assert resolution.available and not observation.ran
        assert "CPU footprint 0-95 is not covered" in observation.could_not_run_reason


def test_original_synthetic_processes_calibration_tiers_and_pure_reopen(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "artifacts")
    calls = synthetic_execution(tmp_path, monkeypatch)
    with held(tmp_path) as claim:
        resolution, observation, ref = invoke(store, claim)
        assert observation.ran, observation.could_not_run_reason
        assert calls == ["aa_calibration", "neutral_calibration", "historical_win_replay"]
        assert observation.promoted, observation.verdict.to_dict()
        result = owner._read(store, owner.NAMESPACE, ref.to_dict())
        assert [row["tier"] for row in result["tier_evaluations"]] == ["T0", "T1", "T2"]
        monkeypatch.setattr(owner.lc, "_measure", forbidden)
        monkeypatch.setattr(owner.tp, "SubprocessRunner", forbidden)
        monkeypatch.setattr(ArtifactStore, "write", forbidden)
        monkeypatch.setattr(claim, "observe", forbidden)
        reopened = invoke(ArtifactStore(store.root), claim, reference=ref.to_dict())
        assert reopened[0] == resolution and reopened[1].to_dict() == observation.to_dict()
        assert reopened[2] == ref
        monkeypatch.undo()


def test_failed_original_t0_stops_before_performance(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "artifacts")
    calls = synthetic_execution(tmp_path, monkeypatch, failed_op=True)
    with held(tmp_path) as claim:
        resolution, observation, _ = invoke(store, claim)
        assert resolution.available and not observation.ran
        assert "T0 failed" in observation.could_not_run_reason
        assert not calls


def test_undrained_original_process_is_not_retryable_control_failure(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "artifacts")
    calls = synthetic_execution(tmp_path, monkeypatch, escaped=True)
    with held(tmp_path) as claim:
        with pytest.raises(owner.tp.ProcessEscaped):
            invoke(store, claim)
        assert not calls


def test_native_measurement_failure_cannot_be_treated_as_safe_retry(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "artifacts")
    synthetic_execution(tmp_path, monkeypatch)
    def failed_measure(**kwargs):
        raise RuntimeError("original native raw refusal: owned child may still be live")
    monkeypatch.setattr(owner.lc, "_measure", failed_measure)
    with held(tmp_path) as claim:
        with pytest.raises(RuntimeError, match="owned child may still be live"):
            invoke(store, claim)


@pytest.mark.parametrize("change", ["raw", "anchor", "arm"])
def test_original_raw_and_build_joins_refuse_changed_material(tmp_path, monkeypatch, change):
    store = ArtifactStore(tmp_path / "artifacts")
    synthetic_execution(tmp_path, monkeypatch)
    with held(tmp_path) as claim:
        _, observation, reference = invoke(store, claim)
        assert observation.promoted
        result = owner._read(store, owner.NAMESPACE, reference.to_dict())
        declaration = owner._read(store, "direct-historical-declaration", result["declaration"])
        material = owner._read(store, "direct-historical-material", result["material"])
        path = Path(declaration["root"]) / "raw" / "historical_win_replay.json"
        raw = json.loads(path.read_text())
        if change == "raw":
            raw["blocks"][0]["paired_block"][8][0] *= 2
        elif change == "anchor":
            raw["anchor_identity"]["binary_sha256"] = "9" * 64
        else:
            raw["candidate_receipt"]["binary_sha256"] = "9" * 64
        path.write_text(json.dumps(raw))
        # Original receipt catches changed bytes. Rebinding a copied material
        # to a new CAS object still cannot change the original instrument join.
        if change != "raw":
            material["raw"]["historical_win_replay"] = store.write("direct-historical-microbench", raw).to_dict()
        with pytest.raises(owner.HistoricalControlRefused, match="raw"):
            owner._compose(store, declaration, material, "synthetic-mutated-material")


def test_aku07x_historical_band_never_transfers_to_another_model(tmp_path, monkeypatch):
    """(d) the Qwen pp512 frame keeps its own band; GLM (any other model) is refused."""
    assert owner.reference_band(owner.lc.MODEL) == owner.controls.ReferenceBand(.03, .60)
    glm = Path("/fixture/models/GLM-5.3-Flash-GGUF/GLM-5.3-Flash-Q4_K_M.gguf")  # never opened
    with pytest.raises(owner.HistoricalBandTransferRefused, match="not GLM"):
        owner.reference_band(glm)
    store = ArtifactStore(tmp_path / "artifacts")
    monkeypatch.setattr(owner.lc, "INSTRUMENT_BINARY", tmp_path / "absent" / "llama-bench")
    try:
        with held(tmp_path) as claim:
            _resolution, _observation, ref = invoke(store, claim)  # own original Qwen frame
            monkeypatch.setattr(owner.lc, "MODEL", glm)
            with pytest.raises(owner.HistoricalBandTransferRefused):
                invoke(store, claim, campaign_id="glm-5.3-flash-runtime")
            with pytest.raises(owner.HistoricalBandTransferRefused):
                invoke(store, claim, reference=ref.to_dict())  # no receipt relabeling
        assert len(list(store.root.glob("historical-control-*"))) == 1
    finally:
        store.close()
