import json

import numpy as np
import pytest
import torch

from scripts.benchmark import eval_latent_geom_decomp_probe as probe


def diagonal(*scales):
    a = np.diag(scales).astype(float)
    return np.vstack([a, -a])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_spectrum(dtype):
    m, u = probe.decompose(diagonal(3, 2, 1) + 42, dtype=dtype)
    assert u.dtype == dtype
    np.testing.assert_allclose(m["s"], np.sqrt([18, 8, 2]), rtol=1e-6)
    np.testing.assert_allclose(m["eigenvalues"], [18, 8, 2], rtol=1e-6)
    assert m["rho_1"] == pytest.approx(9 / 14)
    assert m["gap_ratio"] == pytest.approx(5 / 14)
    assert m["lambda_ratio"] == pytest.approx(18 / (8 + 1e-12))
    assert m["rank"] == 3 and m["residual_rank"] == 2
    p = np.array([9, 4, 1]) / 14
    q = np.array([0.8, 0.2])
    assert m["k_star"] == pytest.approx(np.exp(-p @ np.log(p)))
    assert m["k_eff_res"] == pytest.approx(np.exp(-q @ np.log(q)))
    assert m["h_res_normalized"] == pytest.approx(-q @ np.log(q) / np.log(2))


def test_views_anchor_and_short():
    x = probe.views([[[0, 0], [2, 0]], [[1, 0], [3, 0]], [[0, 99]]])
    np.testing.assert_equal(x["pooled"], [[1, 0], [2, 0], [0, 99]])
    np.testing.assert_equal(x["final_token"], [[2, 0], [3, 0], [0, 99]])
    for h in x.values():
        m, u = probe.decompose(h, exclude_anchor=True)
        assert m["short_chain"] and m["main_only"] and m["t"] == 2
        assert abs(u[0]) == pytest.approx(1)
        assert abs(probe.decompose(h)[1][0]) < 0.1
        assert m["k_eff_res"] == 0 and m["h_res"] is None
    with pytest.raises(ValueError):
        probe.views([[]])


@pytest.mark.parametrize(
    "h,status",
    [
        (np.zeros((0, 3)), "short_chain"),
        ([[1]], "short_chain"),
        (np.full((6, 2), 0.1), "degenerate"),
        ([[1], [np.inf]], "nonfinite_input"),
        ([[np.nan], [3]], "nonfinite_input"),
        ([[1e200], [-1e200]], "nonfinite_denominator"),
        ([[1e-200], [-1e-200]], "underflow"),
        (diagonal(1, 1), "near_tie"),
        (diagonal(1.00001, 1), "near_tie"),
    ],
)
def test_unavailable(h, status):
    m, u = probe.decompose(h)
    assert m["status"] == status and not m["eligible"] and u is None
    assert m["local"] is None
    json.dumps(m, allow_nan=False)


def test_local_and_line_symmetry():
    h = np.array([[0, 0], [3, 4], [3, 4], [2, 4]], float)
    u = np.array([1.0, 0.0])
    m = probe.local(h, u)
    assert m == probe.local(h, -u)
    assert m["steps"][0] == dict(parallel=3, orthogonal=4, ratio=0.8, pivot="unlabelled")
    assert m["steps"][1]["ratio"] is None and m["zero_steps"] == 1
    assert m["mean_ratio"] == pytest.approx(0.4)
    assert probe.compare(u, -u) == dict(abs_cos=1, projector_fro=0)
    v = np.array([0.6, 0.8])
    assert probe.compare(u, v)["projector_fro"] == pytest.approx(
        np.linalg.norm(np.outer(u, u) - np.outer(v, v))
    )
    assert probe.compare(None, v) is None
    m, _ = probe.decompose(diagonal(2, 1))
    assert m["k_eff_res"] == 1 and m["h_res_normalized"] is None


def test_controls_and_order():
    c = probe.controls()
    assert c["template"]["within"] > 0.95 and c["template"]["between"] < 0.2
    assert c["pivot_mean_ratio"]["transition"] > c["pivot_mean_ratio"]["inference"]
    bins = c["trajectory"]["local"]["deciles_high_first"]
    assert len(bins) == 10 and bins[0]["pivots"] == {"transition": 2}
    assert c["filler"]["abs_cos"] <= 0.20
    assert c["arithmetic_error"]["abs_cos"] >= 0.84
    p = c["permutation"]
    assert p["max_eigen_delta"] < 1e-9 and abs(p["original"] - p["shuffled"]) > 0.5
    assert p["ratio_before"] != pytest.approx(p["ratio_after"])


def test_projected_kl_and_gradient():
    teacher = torch.tensor(diagonal(3, 2, 1), requires_grad=True)
    student = torch.tensor(diagonal(2, 3, 1), requires_grad=True)
    m = probe.speckl(student, teacher)
    assert m["loss"].item() == 0
    q = np.array([9, 2.5, 2.5]) / 14
    expected = q @ np.log(q / (np.array([4, 9, 1]) / 14))
    assert m["raw"].item() == pytest.approx(expected)
    assert m["student_mass"].item() == pytest.approx(4 / 14)
    loss = probe.speckl(student, teacher, 0.25)["loss"]
    loss.backward()
    assert teacher.grad is None and student.grad.norm() > 0
    assert torch.autograd.gradcheck(lambda z: probe.speckl(z, teacher, 0.25)["loss"], (student,))
    uniform = torch.tensor(diagonal(3, np.sqrt(2.5), np.sqrt(2.5)))
    assert probe.speckl(uniform, teacher)["raw"].item() == pytest.approx(0, abs=1e-12)


def test_main_only_and_invalid_loss():
    teacher = torch.tensor([[1.0, 0.0], [0.0, 0.0], [-1.0, 0.0]])
    student = torch.tensor([[1.0, 1.0], [-1.0, -1.0]], requires_grad=True)
    m = probe.speckl(student, teacher, 1.0)
    assert m["main_only"] and m["residual"] == 0
    assert m["loss"].item() == pytest.approx(np.log(2))
    m["loss"].backward()
    assert torch.isfinite(student.grad).all()
    with pytest.raises(ValueError, match="variance"):
        probe.speckl(student * 0, teacher)
    with pytest.raises(ValueError, match="near_tie"):
        probe.speckl(student, torch.tensor(diagonal(1, 1)))


def test_receipt():
    path = probe.OUT / f"{probe.TASK}.json"
    assert path.stat().st_size < 500000
    r = json.loads(path.read_text())
    json.dumps(r, allow_nan=False)
    assert r["task"] == probe.TASK and r["schema"] == 1 and r["diagnostic_only"]
    assert r["speckl_beta"] == 0 and r["trace_inventory"]["gaps"]
    assert len(r["trace_inventory"]["sha256"]) == 6
    real = r["real"]
    assert len(real["arc_message_end"]) == 12 and real["turn_count"] == 1983
    for layer in ("10", "19", "28", "37"):
        assert real["qwen4_final_token_by_turn"][layer]["counts"] == {"short_chain": 193, "ok": 351}
    assert real["example"]["agreement"]["abs_cos"] > 0.999
    assert real["example"]["permutation"]["max_eigen_delta"] < 1e-8
    assert r["controls"]["filler"] == pytest.approx(probe.controls()["filler"])


def test_svd_sign_flip(monkeypatch):
    h = diagonal(4, 3, 1)
    original = np.linalg.svd
    m, axis = probe.decompose(h)

    def flipped(*args, **kwargs):
        left, s, right = original(*args, **kwargs)
        return -left, s, -right

    monkeypatch.setattr(np.linalg, "svd", flipped)
    other, opposite = probe.decompose(h)
    np.testing.assert_equal(axis, -opposite)
    assert m == other


def test_fp32_large_finite_steps():
    m, _ = probe.decompose([[-1e19], [1e19]], dtype=np.float32)
    assert m["local"]["steps"][0]["ratio"] == 0
    json.dumps(m, allow_nan=False)
