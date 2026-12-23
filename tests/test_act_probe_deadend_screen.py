import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import act_probe_deadend_screen as m  # noqa: E402


def _pregen(n=1200, d=32, signal=1.5, seed=0):
    r = np.random.default_rng(seed)
    y = r.integers(0, 2, n)
    X = r.standard_normal((n, d))
    X[:, :4] += signal * (y[:, None] - 0.5)
    weak = 0.3 * (y - 0.5) + r.standard_normal(n)  # weak text baselines, orthogonal noise
    return X, y, weak, weak + 0.1 * r.standard_normal(n)


def test_auroc_basics():
    assert m.auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert m.auroc([0, 1, 0, 1], [1, 1, 1, 1]) == 0.5


def test_gate_a_passes_with_signal_and_controls_fail():
    X, y, kl, eg2 = _pregen()
    r = m.pregen_screen(X, y, kl, eg2, n_shuf=5)
    assert r["pass"], r
    assert r["kl"]["matched_norm_lift"] < 0.02 and r["kl"]["shuffled_lift_median"] < 0.02


def test_gate_a_drops_on_pure_noise():
    X, y, kl, eg2 = _pregen(signal=0.0)
    assert not m.pregen_screen(X, y, kl, eg2, n_shuf=5)["pass"]


def _deadend(T=800, d=24, signal=2.0, seed=1):
    r = np.random.default_rng(seed)
    yt = r.integers(0, 2, T)
    tr, tu, xs, en = [], [], [], []
    for t in range(T):
        n = 6
        for k in range(1, n + 1):
            x = r.standard_normal(d)
            if yt[t] and k >= 2:
                x[:3] += signal
            tr.append(t)
            tu.append(k)
            xs.append(x)
            en.append(r.standard_normal())
    return np.array(xs), np.array(tr), np.array(tu), yt, np.array(en)


def _metadata(labels):
    outcomes = np.where(labels, "failure", "success").astype("U11")
    return outcomes, np.full(len(labels), "expected result observed")


def test_gate_b_passes_with_signal():
    X, tr, tu, yt, en = _deadend()
    r = m.deadend_screen(X, tr, tu, en, *_metadata(yt), n_shuf=5)
    assert r["pass"], r
    assert r["false_abort"] <= 0.10 and r["turns_saved_mean"] >= 2


def test_gate_b_drops_without_signal():
    X, tr, tu, yt, en = _deadend(signal=0.0)
    assert not m.deadend_screen(X, tr, tu, en, *_metadata(yt), n_shuf=5)["pass"]


def test_procrustes_recovers_rotation():
    r = np.random.default_rng(2)
    Xs = r.standard_normal((200, 16))
    Q, _ = np.linalg.qr(r.standard_normal((16, 16)))
    R, _ = m.procrustes(Xs, Xs @ Q)
    assert np.allclose(R, Q, atol=1e-6)


def test_gate_c_cross_dim_rotation():
    X, y, _, eg2 = _pregen(n=1000, d=24)
    r = np.random.default_rng(3)
    Q, _ = np.linalg.qr(r.standard_normal((24, 24)))
    Xs = (X @ Q)[:, :24] + 0.05 * r.standard_normal((1000, 24))
    res = m.translatent_screen(Xs, X, y, eg2, n_shuf=5)
    assert res["pass"], res
    assert res["random_rotation_lift"] < 0.02


def test_blocked_receipt_when_captures_absent(tmp_path):
    out = tmp_path / "o.json"
    m.main(["--captures", str(tmp_path / "nope"), "--out", str(out)])
    receipt = json.loads(out.read_text())
    assert receipt["verdict"] == "BLOCKED_MISSING_RESIDUAL_CAPTURES"
    assert receipt["missing_capture_files"] == list(m.REQUIRED)
    assert receipt["live_claims"] is False
    assert "results" not in receipt


def test_capture_pipeline_quarantines_rows_before_split(tmp_path, monkeypatch):
    X, y, kl, eg2 = _pregen(n=800)
    np.savez(tmp_path / "pregen.npz", X=X, y=y, kl=kl, eg2=eg2)
    np.savez(tmp_path / "translatent.npz", Xs=X, Xt=X, y=y, eg2=eg2)
    Xd, tr, tu, yt, en = _deadend()
    outcomes, predicates = _metadata(yt)
    outcomes[:2] = ["infra_error", "timeout"]
    Xd[tr < 2] = np.nan  # Quarantined rows must never reach fitting or evaluation.
    np.savez(tmp_path / "deadend.npz", X=Xd, traj=tr, turn=tu, entropy=en,
             verifier_outcome=outcomes, success_predicate=predicates)
    split_idx = m.split_idx
    split_groups = []

    def record_split(n, seed=0, frac=0.5, groups=None):
        if groups is not None:
            split_groups.append(groups.copy())
        return split_idx(n, seed, frac, groups)

    monkeypatch.setattr(m, "split_idx", record_split)
    res, miss = m.run_captures(tmp_path)
    assert not miss and set(res) == {"a", "b", "c"}
    assert len(split_groups) == 1
    np.testing.assert_array_equal(split_groups[0], tr[tr >= 2])
    assert res["b"]["verifier_outcome_counts"]["infra_error"] == 1
    assert res["b"]["verifier_outcome_counts"]["timeout"] == 1


@pytest.mark.parametrize(("outcome", "label"), [
    ("success", 0), ("failure", 1), ("infra_error", None), ("timeout", None),
])
def test_verifier_outcome_label_transition(outcome, label):
    result = m.VerifierResult(m.VerifierOutcome(outcome), "artifact passes validation")
    assert result.deadend_label == label
    mask, labels, counts = m.verified_trajectories([0, 0], [outcome], [result.success_predicate])
    assert mask.tolist() == [label is not None] * 2
    assert labels.tolist() == [-1 if label is None else label]
    assert counts[outcome] == 1 and sum(counts.values()) == 1


@pytest.mark.parametrize("predicate", ["", " \t", None])
@pytest.mark.parametrize("outcome", list(m.VerifierOutcome))
def test_predicate_required_for_every_outcome(outcome, predicate):
    with pytest.raises(m.InvalidVerifierCapture, match="nonempty"):
        m.VerifierResult(outcome, predicate)


@pytest.mark.parametrize("outcome", ["SUCCESS", "crash", ""])
def test_unknown_outcome_rejected(outcome):
    with pytest.raises(m.InvalidVerifierCapture, match="trajectory 0"):
        m.verified_trajectories([0], [outcome], ["required artifact"])


def test_quarantine_only_blocks_before_scoring():
    result = m.deadend_screen([[0], [0]], [0, 1], [2, 2], [0, 0],
                              ["infra_error", "timeout"], ["required artifact"] * 2)
    assert result == {
        "gate": "b", "pass": False, "status": "BLOCKED_INSUFFICIENT_VERIFIED_TRAJECTORIES",
        "verifier_outcome_counts": {"success": 0, "failure": 0, "infra_error": 1, "timeout": 1},
    }


@pytest.mark.parametrize("metadata", [
    {"y_traj": [0]},
    {"verifier_outcome": ["success"], "success_predicate": [" "]},
])
def test_unverified_capture_writes_blocked_receipt(tmp_path, metadata):
    for name in ("pregen.npz", "translatent.npz"):
        np.savez(tmp_path / name)
    np.savez(tmp_path / "deadend.npz", X=[[0]], traj=[0], turn=[2], entropy=[0], **metadata)
    out = tmp_path / "receipt.json"
    m.main(["--captures", str(tmp_path), "--out", str(out)])
    receipt = json.loads(out.read_text())
    assert receipt["verdict"] == "BLOCKED_INVALID_VERIFIER_CAPTURE"
    assert "results" not in receipt
