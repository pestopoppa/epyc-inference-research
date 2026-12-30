import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"))
import colab_arc_ffn_routing_probe as probe


def test_uniform_routing():
    stats, raw, relative, distance = probe.routing_stats(np.full(4, 0.25))
    angles = np.arange(3) * np.pi / 4
    np.testing.assert_allclose(stats, [0.25, 1, 0, np.sin(angles).mean(),
                                       np.cos(angles).mean()], atol=1e-10)
    assert raw == pytest.approx(np.log(4))
    assert (relative, distance) == (0, 3)


def test_one_hot_routing():
    stats, raw, relative, distance = probe.routing_stats([0, 0, 0, 1])
    angles = np.array([3, 0, 1]) * np.pi / 4
    np.testing.assert_allclose(stats, [1, 0, 0.25, np.sin(angles).mean(),
                                       np.cos(angles).mean()])
    assert raw == 0
    assert (relative, distance) == (7, 0)


def test_single_valid_token():
    stats, raw, relative, distance = probe.routing_stats([1])
    np.testing.assert_array_equal(stats, [1, 0, 0, 0, 1])
    assert (raw, relative, distance) == (0, 0, 3)


@pytest.mark.parametrize(("source", "expected"), [(0, 3), (1, 2), (60, 1), (149, 0)])
def test_peak_distance_buckets(source, expected):
    alpha = np.eye(150)[source]
    assert probe.routing_stats(alpha)[3] == expected


def test_effective_rank_identity_and_rank_one():
    matrices = torch.stack((torch.eye(5), torch.ones(5, 5), torch.zeros(5, 5)))
    torch.testing.assert_close(probe.effective_rank(matrices), torch.tensor([5., 1., 0.]))


@pytest.mark.parametrize("bits", [4, 8])
def test_quantization_grid_shape_and_error(bits):
    row = torch.linspace(-1, 1, 1025)
    weight = torch.stack((row, 9 * row, torch.zeros_like(row)))
    quantized = probe.fake_quantize(weight, bits)
    limit = (1 << (bits - 1)) - 1
    assert quantized.shape == weight.shape
    assert quantized.dtype == weight.dtype
    for original, result in zip(weight[:2], quantized[:2]):
        scale = original.abs().max() / limit
        assert torch.unique(result).numel() == 2 * limit + 1
        assert (original - result).abs().max() <= scale / 2 + 1e-6
        torch.testing.assert_close(result / scale, (result / scale).round())
    assert torch.count_nonzero(quantized[2]) == 0


def test_ridge_recovers_linear_relationship():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(180, 6))
    targets = x @ rng.normal(size=(6, 3)) + np.array([2, -7, 3])
    predicted = probe.ridge_predict(x[:120], targets[:120], x[120:])
    assert min(probe.r_squared(targets[120:], predicted)) > 0.99


def test_dual_ridge_matches_direct_solution():
    rng = np.random.default_rng(11)
    x, val = rng.normal(size=(9, 20)), rng.normal(size=(5, 20))
    targets = rng.normal(size=(9, 2))
    center, scale = x.mean(axis=0), x.std(axis=0)
    standardized = (x - center) / scale
    coefficient = np.linalg.solve(standardized.T @ standardized + np.eye(20),
                                  standardized.T @ (targets - targets.mean(axis=0)))
    expected = (val - center) / scale @ coefficient + targets.mean(axis=0)
    np.testing.assert_allclose(probe.ridge_predict(x, targets, val), expected)


def test_classifier_and_prompt_disjoint_split():
    ids = np.repeat(np.arange(32), 4)
    x = np.tile([[-2, 0], [-1, 0], [1, 0], [2, 0]], (32, 1))
    labels = np.where(x[:, 0] > 0, 7, 2)
    train, val = probe.prompt_split(ids)
    assert not set(ids[train]) & set(ids[val])
    assert np.all(train ^ val)
    assert len(set(ids[val])) == 8
    np.testing.assert_array_equal(probe.prompt_split(ids)[1], val)
    np.testing.assert_array_equal(probe.linear_classify(x[train], labels[train], x[val]),
                                  labels[val])


def test_routing_recovers_dominant_source_from_value_collisions():
    values = np.array([[1., 0., 1., 0.], [0., 2., 0., 2.]])
    alpha = np.array([[0.55, 0.15, 0.10, 0.20], [0.10, 0.15, 0.55, 0.20]])
    # Build paired perturbations in the intersection of ker(V) and sum-zero directions.
    np.testing.assert_allclose(values @ (alpha[0] - alpha[1]), 0, atol=1e-15)
    assert (alpha[0] - alpha[1]).sum() == pytest.approx(0)
    ids = np.repeat(np.arange(12), 2)
    routing, _, labels, _ = probe.routing_stats(np.tile(alpha, (12, 1)))
    y = np.tile(alpha @ values.T, (12, 1))
    np.testing.assert_array_equal(y[::2], y[1::2])
    train, val = probe.prompt_split(ids)
    augmented = np.column_stack((y, routing))
    baseline = np.mean(probe.linear_classify(y[train], labels[train], y[val]) == labels[val])
    recovered = np.mean(probe.linear_classify(augmented[train], labels[train],
                                               augmented[val]) == labels[val])
    assert baseline == 0.5
    assert recovered == 1


def test_calibration_and_default_layers():
    passages = probe.calibration_corpus()
    assert passages == probe.calibration_corpus()
    assert len(set(passages)) == 32
    assert all(len(passage.split()) > 1024 for passage in passages)
    assert probe.select_layers(36) == [2, 9, 17, 25, 33]


def test_dry_run_cli():
    script = Path(probe.__file__).resolve()
    with tempfile.TemporaryDirectory(dir=script.parent) as temp:
        output = Path(temp) / "output"
        bundle = Path(temp) / "bundle.tar.gz"
        result = subprocess.run(
            [sys.executable, str(script), "--dry-run", "--checkpoint", "must-not-load",
             "--out-dir", str(output), "--out-tar", str(bundle)],
            capture_output=True, text=True, timeout=5, check=True,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
        summary, = [line.removeprefix("[summary] ") for line in result.stdout.splitlines()
                    if line.startswith("[summary] ")]
        assert json.loads(summary)["table_rows"] == 24
        receipt_bytes = (output / "eval_receipt.json").read_bytes()
        manifest = (output / "SHA256SUMS").read_bytes()
        assert manifest.decode() == f"{hashlib.sha256(receipt_bytes).hexdigest()}  eval_receipt.json\n"
        with tarfile.open(bundle, "r:gz") as archive:
            assert archive.getnames() == ["eval_receipt.json", "SHA256SUMS"]
            assert archive.extractfile("eval_receipt.json").read() == receipt_bytes
            assert archive.extractfile("SHA256SUMS").read() == manifest
        assert bundle.stat().st_size < 100_000

    receipt = json.loads(receipt_bytes)
    assert receipt["checkpoint"] == "dummy"
    tables = receipt["tables"]
    assert {(row["layer"], row["seq_len"], row["precision"]) for row in tables} == {
        (layer, length, precision) for layer in range(4) for length in (32, 64)
        for precision in probe.PRECISIONS
    }
    for row in tables:
        assert not set(row["train_prompt_ids"]) & set(row["validation_prompt_ids"])
        assert len(row["heads"]) == 4
        assert 1 <= row["effective_rank"] <= 16
        assert set(row["r2"]) == {"y", "h"}
        assert set(row["r2"]["y"]) == {*probe.ROUTING_NAMES, "raw_entropy"}
        assert set(row["accuracy"]) == {"relative_position", "peak_source_distance"}
        for scores in row["accuracy"].values():
            expected = (scores["y_plus_r"] - scores["y"]) / max(1e-6, 1 - scores["y"])
            assert scores["recovery_fraction"] == pytest.approx(expected)
            assert 0 <= scores["y_plus_r_without_sparsity"] <= 1
