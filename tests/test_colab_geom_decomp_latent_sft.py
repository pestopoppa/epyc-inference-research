import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"))
import colab_geom_decomp_latent_sft as gd


def test_normalize_separate_seed():
    assert gd.normalize_launcher_argv(["torchrun", "---seed", "42"]) == [
        "torchrun", "--seed", "42",
    ]


def test_normalize_inline_seed_without_other_rewrites():
    assert gd.normalize_launcher_argv(["---seed=42", "---seedling", "$MODEL"]) == [
        "--seed=42", "---seedling", "$MODEL",
    ]


@pytest.mark.parametrize("spelling", ["$PROJECT_ROOT", "${PROJECT_ROOT}"])
def test_normalize_cot_config(spelling):
    root = Path(__file__).parent
    argv = ["gd/train_cot.py", "--deepspeed", f"{spelling}/CODI/configs/deepspeed_zero3_bf16.json"]
    assert gd.normalize_launcher_argv(argv, root)[-1] == str(root / gd.CONFIG)
    assert gd.normalize_launcher_argv(["--deepspeed=" + gd.CONFIG], root) == [
        f"--deepspeed={root / gd.CONFIG}",
    ]


def test_reject_unresolved_config():
    with pytest.raises(ValueError, match="Unresolved"):
        gd.normalize_launcher_argv(["--deepspeed", "$(touch marker)"])
    with pytest.raises(ValueError, match="requires"):
        gd.normalize_launcher_argv(["--deepspeed"])


def test_centered_svd_decomposition_preserves_variance_in_fp32():
    teacher = torch.tensor([[[7, 2, 0], [1, 2, 0], [4, 3, 0], [4, 1, 0]]], dtype=torch.bfloat16)
    student = torch.tensor([[[1, 0, 0], [2, 1, 0], [0, 0, 1]]], dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        centered, basis, spectrum = gd.principal_subspace(teacher, 1)
        z = gd.center(student)
        main, residual = gd.split_student(z, basis)
    assert centered.dtype == basis.dtype == spectrum.dtype == main.dtype == residual.dtype == torch.float32
    torch.testing.assert_close(centered.mean(dim=1), torch.zeros(1, 3))
    torch.testing.assert_close(spectrum, torch.tensor([[18.0, 2.0, 0.0]]))
    torch.testing.assert_close(residual @ basis, torch.zeros_like(main), atol=1e-6, rtol=0)
    torch.testing.assert_close(main @ basis.transpose(-1, -2) + residual, z)
    torch.testing.assert_close(main.square().sum() + residual.square().sum(), z.square().sum())


def test_uniform_residual_target_and_nonzero_exponent():
    eigs = torch.tensor([9.0, 1.0, 4.0])
    torch.testing.assert_close(gd.residual_target(eigs), torch.full((3,), 1 / 3))
    torch.testing.assert_close(gd.residual_target(eigs, 0.5), torch.tensor([0.5, 1 / 6, 1 / 3]))


@pytest.mark.parametrize("residual_amplitude", [0.0, 1.0])
def test_main_only_fallback_for_residual_rank_zero_or_one(residual_amplitude):
    teacher = torch.tensor([[[-2., 0, 0], [2., 0, 0], [0., 0, 0]]], requires_grad=True)
    student = torch.tensor([[[-2., 0, 0], [2., 0, 0], [0., residual_amplitude, 0]]], requires_grad=True)
    principal, orthogonal, rows = gd.geometric_losses(teacher, student)
    assert rows[0]["main_only"]
    assert rows[0]["residual_rank"] == int(residual_amplitude)
    assert gd.summarize_spectra(rows)["main_only_fallback_rate"] == 1
    assert orthogonal.item() == 0
    (principal + orthogonal).backward()
    assert torch.isfinite(student.grad).all()
    assert teacher.grad is None


def test_spectral_kl_matches_analytic_components():
    teacher = torch.tensor([[[4., 0, 0], [-4., 0, 0], [0., 2., 0], [0., -2., 0],
                             [0., 0, 1.], [0., 0, -1.]]], requires_grad=True)
    student = torch.tensor([[[2., 0, 0], [-2., 0, 0], [0., 2., 0], [0., -2., 0],
                             [0., 0, 1.], [0., 0, -1.]]], requires_grad=True)
    principal, orthogonal, stats = gd.geometric_losses(teacher, student)
    assert stats[0]["residual_rank"] == 2
    assert not stats[0]["main_only"]
    t = torch.tensor([32 / 42, 10 / 42])
    s = torch.tensor([8 / 18, 10 / 18])
    expected_main = (t * (t / s).log()).sum()
    expected_orth = (torch.tensor([0.5 / 0.8, 0.5 / 0.2]).log() * 0.5).sum()
    torch.testing.assert_close(principal, expected_main)
    torch.testing.assert_close(orthogonal, expected_orth)
    _, matched_orth, _ = gd.geometric_losses(teacher, student, speckl_beta=1.0)
    assert matched_orth.item() == pytest.approx(0.0, abs=1e-6)
    (principal + orthogonal).backward()
    assert torch.isfinite(student.grad).all() and student.grad.abs().sum() > 0
    assert teacher.grad is None


def test_spectral_denominators_include_ineligible_pairs():
    teacher = torch.zeros(3, 3, 4)
    student = torch.zeros(3, 6, 4)
    student[2, 0, 0] = float("nan")
    principal, orthogonal, rows = gd.geometric_losses(teacher, student, teacher_lengths=[1, 3, 3])
    assert principal.item() == orthogonal.item() == 0
    summary = gd.summarize_spectra(rows)
    assert summary["total_count"] == 3
    assert summary["short_chain_count"] == summary["invalid_count"] == summary["nonfinite_count"] == 1
    assert summary["effective_rank_count"] == 2
    assert summary["main_only_denominator"] == 0
    assert summary["main_only_fallback_rate"] is None


@pytest.mark.parametrize(("arm", "expected"), [
    ("answer_distill", 2), ("principal_only", 2.75), ("orthogonal_only", 4.5),
    ("combined_l_gd", 5.25),
])
def test_arm_loss_routes_exact_component_sum(arm, expected):
    assert gd.arm_loss(arm, *map(torch.tensor, (2.0, 3.0, 5.0)), 0.25, 0.5).item() == expected


@pytest.mark.parametrize(("prediction", "reference", "match"), [
    (r"The result is \boxed{42}.", "42", True),
    (r"\boxed{\frac{3}{4}}", "0.75", True),
    ("−1,250", "-1250.0", True),
    ("Answer: -3 / 2", "-1.50", True),
    (r"First \boxed{1}, then \boxed{2}", "2", True),
    (r"\boxed{\frac{3}{4}", "0.75", False),
    (r"\boxed{42", "42", False),
    ("42/", "42", False),
    ("3/0", "0", False),
    ("1,2", "12", False),
    ("Answer: 4.2e1", "42", True),
    (r"\boxed{2\sqrt{3}}", r"2 \sqrt{3}", True),
])
def test_deterministic_verifier(prediction, reference, match):
    assert gd.verify_math(prediction, reference) is match


def test_paired_bootstrap_is_reproducible_and_paired():
    assert gd.paired_bootstrap([1, 0, 1], [1, 0, 1]) == {"delta": 0.0, "ci95": [0.0, 0.0]}
    assert gd.paired_bootstrap([1] * 8, [0] * 8) == {"delta": 1.0, "ci95": [1.0, 1.0]}
    result = gd.paired_bootstrap([1, 0, 1, 1], [0, 1, 1, 1], seed=9)
    assert result == gd.paired_bootstrap([1, 0, 1, 1], [0, 1, 1, 1], seed=9)
    assert result["delta"] == 0
    assert result["ci95"][0] < 0 < result["ci95"][1]
    with pytest.raises(ValueError, match="aligned"):
        gd.paired_bootstrap([1], [1, 0])


def test_effective_rank_and_explained_variance():
    flat = gd.spectral_diagnostics(torch.tensor([2., 2., 2., 2., 0.]))
    assert flat == pytest.approx({"effective_rank": 4, "top_1_evr": 0.25, "top_3_evr": 0.75})
    rank_one = gd.spectral_diagnostics(torch.tensor([10., 0., 0.]))
    assert rank_one == {"effective_rank": 1, "top_1_evr": 1, "top_3_evr": 1}
    assert gd.spectral_diagnostics(torch.zeros(5))["effective_rank"] == 0


def test_dry_splits_are_fixed_and_disjoint():
    training, evaluation, source = gd.load_items(True, 42)
    assert gd.load_items(True, 42) == (training, evaluation, source)
    assert len({item.key for item in training + evaluation["MATH"] + evaluation["NuminaMath-CoT"]}) == 24


def test_offline_dataset_fallback_keeps_full_heldout_and_disjoint_splits(monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)
    training, evaluation, source = gd.load_items(False, 42)
    assert len(training) == 360
    assert {name: len(items) for name, items in evaluation.items()} == {
        "MATH": 100, "NuminaMath-CoT": 100,
    }
    keys = [item.key for item in training + evaluation["MATH"] + evaluation["NuminaMath-CoT"]]
    assert len(set(keys)) == len(keys)
    assert sum(record["fallback_items"] for record in source.values()) == 560
    assert gd.load_items(False, 42) == (training, evaluation, source)


def test_adapter_arms_reinitialize_identically_and_leave_base_frozen():
    model = gd.LatentModel(SimpleNamespace(dry_run=True))
    with model.fresh_adapters(77) as (params, adapters):
        original = [param.detach().clone() for param in params]
        assert adapters[0].down.out_features == 16
        assert all(not param.requires_grad for param in adapters[0].base.parameters())
        with torch.no_grad():
            params[0].fill_(123)
    assert all(not param.requires_grad for param in model.base.parameters())
    with model.fresh_adapters(77) as (params, _):
        for param, expected in zip(params, original, strict=True):
            torch.testing.assert_close(param, expected, rtol=0, atol=0)


def test_dry_run_cli_exports_verified_compact_receipt():
    root = Path(__file__).parent
    with tempfile.TemporaryDirectory(dir=root) as work:
        out = Path(work) / "report"
        archive = Path(work) / "compact.tar.gz"
        result = subprocess.run(
            [sys.executable, "-B", str(Path(gd.__file__).resolve()),
             "--dry-run", "--out-dir", str(out), "--out-tar", str(archive)],
            check=True, capture_output=True, text=True, timeout=5,
        )
        line, = [line for line in result.stdout.splitlines() if line.startswith("[summary] ")]
        summary = json.loads(line.removeprefix("[summary] "))
        receipt_bytes = (out / "eval_receipt.json").read_bytes()
        checksums = (out / "SHA256SUMS").read_text()
        assert checksums == hashlib.sha256(receipt_bytes).hexdigest() + "  eval_receipt.json\n"
        assert summary["sha256"] == checksums.split()[0]
        receipt = json.loads(receipt_bytes)
        assert receipt["elapsed_sec"] < 5
        assert receipt["dry_run"] is True and receipt["latent_steps"] == 6
        assert receipt["model_id"] == "synthetic-2-layer-D64"
        assert set(receipt["arms"]) == set(summary["pass_at_1"]) == set(gd.ARMS)
        assert receipt["upstream_provenance"]["commit"] == "040ffd907ba6"
        records = receipt["upstream_provenance"]["author_records"]
        assert [records[k] for k in ("answer_distill", "GD", "Latent-LM", "total")] == [15, 16, 13, 78]
        assert receipt["upstream_provenance"]["answer_distill_discrepancy_percent"] == {
            "paper_v2": 19.23, "project_page": 17.95,
        }
        for arm, result in receipt["arms"].items():
            assert result["train_tokens"] == receipt["train_tokens"] > 0
            assert result["steps"] == 2
            assert set(result["evaluation"]) == {"MATH", "NuminaMath-CoT"}
            diagnostics = result["spectral_diagnostics"]
            assert diagnostics["total_count"] == 12
            assert diagnostics["effective_rank_count"] == 12
            assert 0 < diagnostics["mean_effective_rank"] <= 6
            assert 0 <= diagnostics["main_only_fallback_rate"] <= 1
            for name, score in result["evaluation"].items():
                assert score["total"] == len(score["outcomes"]) == 6
                assert score["pass_at_1"] == sum(score["outcomes"]) / 6
                assert score["pass_at_1"] == summary["pass_at_1"][arm][name]
                low, high = score["vs_answer_distill"]["ci95"]
                assert -1 <= low <= high <= 1
                if arm == "answer_distill":
                    assert low == high == 0
        with tarfile.open(archive, "r:gz") as tar:
            assert set(tar.getnames()) == {"eval_receipt.json", "SHA256SUMS"}
            assert tar.extractfile("eval_receipt.json").read() == receipt_bytes
            assert tar.extractfile("SHA256SUMS").read() == checksums.encode()
        assert archive.stat().st_size < 32_000
