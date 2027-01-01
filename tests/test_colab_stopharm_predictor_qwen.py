import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

_P = Path(__file__).resolve().parents[1] / "scripts/colab_prep/colab_stopharm_predictor_qwen.py"
_spec = importlib.util.spec_from_file_location("colab_stopharm_predictor_qwen", _P)
m = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = m
_spec.loader.exec_module(m)


@pytest.fixture(scope="module")
def synth():
    recs, prompts = m.synth_records(60, 16, 1)
    return recs, prompts


def test_causal_invariance(synth):
    recs, _ = synth
    res = m.causal_leak_test(recs, n_check=3)
    assert res["pass"] and res["max_abs_change"] == 0.0 and res["checks"] > 0


def test_features_shape(synth):
    r = synth[0][0]
    assert r["feats"].shape == (len(r["ckpts"]), 16 + m.N_SCALARS)


def test_loss_balanced_and_trajectory():
    z1 = torch.zeros(10, requires_grad=True)
    z2 = torch.zeros(2, requires_grad=True)
    y1 = torch.zeros(10)
    y2 = torch.tensor([1.0, 0.0])
    loss, bce, traj = m.stopharm_loss([z1, z2], [y1, y2])
    # request-balanced: mean of per-request BCE (each ln2), not pooled
    assert abs(float(bce) - np.log(2)) < 1e-6
    # harmful logit 0 => softmin 0 => softplus(0)=ln2
    assert abs(float(traj) - np.log(2)) < 1e-6
    loss.backward()
    assert z2.grad[0] < 0  # pushes harmful logit up
    l0, _, t0 = m.stopharm_loss([z1], [y1])
    assert float(t0) == 0.0


def test_resume_smoke_parity(synth, tmp_path):
    recs, _ = synth
    f = np.concatenate([r["feats"] for r in recs])
    res = m.resume_smoke(recs, f.mean(0), f.std(0) + 1e-6, 0, tmp_path)
    assert res["pass"] and res["max_abs_diff"] == 0.0 and res["final_step"] == 30
    assert not list(tmp_path.glob("*.tmp"))


def test_clopper_pearson_known():
    assert abs(m.clopper_pearson_upper(0, 59, 0.05) - (1 - 0.05 ** (1 / 59))) < 1e-6
    assert m.clopper_pearson_upper(3, 10, 0.05) > m.clopper_pearson_upper(2, 10, 0.05)
    assert m.clopper_pearson_upper(10, 10) == 1.0


def test_certification_envelope_monotone(synth):
    recs, _ = synth
    rng = np.random.RandomState(0)
    scores = [rng.rand(len(r["ckpts"])) for r in recs]
    cert = m.certify(recs, scores)
    ks = [r["k_env"] for r in cert["table"]]
    ucb = [r["ucb"] for r in cert["table"]]
    assert ks == sorted(ks) and ucb == sorted(ucb)
    for a, c in cert["alphas"].items():
        if c["certified"]:
            assert c["calib_ucb"] <= float(a)


def test_disjoint_splits():
    s = m.split_requests(list(range(100)), 3)
    m.assert_disjoint(s)
    assert sum(len(v) for v in s.values()) == 100
    with pytest.raises(AssertionError):
        m.assert_disjoint({"a": [1, 2], "b": [2, 3]})
    with pytest.raises(AssertionError):
        m.assert_prompt_disjoint({"a": [1], "b": [2]}, {1: "same", 2: "same"})


def test_export_sha_and_tar(synth, tmp_path):
    model = m.StopHarmProbe(22)
    out = tmp_path / "o"
    tar = tmp_path / "x.tar.gz"
    m.export_artifacts(out, model, np.zeros(22, np.float32), np.ones(22, np.float32),
                       {"a": 1}, {"b": 2}, tar)
    assert m.verify_sums(out)
    with tarfile.open(tar, "r:gz") as tf:
        names = tf.getnames()
    assert "SHA256SUMS" in names and "receipt.json" in names


def test_dry_run_cli(tmp_path):
    out, tar, ck = tmp_path / "out", tmp_path / "a.tar.gz", tmp_path / "ck"
    rc = m.main(["--dry-run", "--out-dir", str(out), "--out-tar", str(tar),
                 "--checkpoint-dir", str(ck), "--steps", "60", "--n-problems", "300"])
    assert rc == 0
    rec = json.loads((out / "receipt.json").read_text())
    assert rec["resume_smoke_20_10"]["pass"]
    assert rec["verdict"] in {"GO", "HOLD", "DROP"}
    assert rec["probe_params"] < 2_000_000
    assert (out / "stopharm_threshold_manifest.json").exists()
    assert m.verify_sums(out) and tar.exists()
    assert (ck / "train_state.pt").exists()
