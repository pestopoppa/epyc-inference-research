"""Offline-only checks for the Spatial PHOTON attention and evaluation harness."""

from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts/benchmark"))
from odl_bench import paddleocr_vl, spatial_photon_patch_grouping as photon

IMAGE_ROOT = REPO_ROOT / "benchmarks/images/vl"


def golden(q, k, v):
    scores = (q @ k.swapaxes(-1, -2)) / np.sqrt(q.shape[-1]).astype(q.dtype)
    exp = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    return (exp / exp.sum(axis=-1, keepdims=True)) @ v


def patches(grid, dtype=np.float32):
    rng = np.random.default_rng(42)
    n = grid[0] * grid[1]
    return tuple(rng.normal(size=(2, n, dim)).astype(dtype) for dim in (8, 8, 5))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dense_is_bit_exact(dtype):
    grid = (8, 8)
    q, k, v = patches(grid, dtype)
    result = photon.group_attention(q, k, v, grid)
    expected = golden(q, k, v)
    assert np.max(np.abs(result.output - expected)) == 0.0
    assert result.output.tobytes() == expected.tobytes()
    assert result.effective_tokens == 64


@pytest.mark.parametrize("grid", [(12, 12), (9, 17), (16, 5)], ids=["ocr", "ui", "chart"])
def test_grouped_rectangles_preserve_all_queries_and_reduce_tokens(grid):
    qkv = patches(grid, np.float16)
    config = photon.PatchGroupingConfig(mode="spatial_photon", cluster_stride=3, cluster_budget=8)
    result = photon.group_attention(*qkv, grid, config)
    repeated = photon.group_attention(*(x.copy() for x in qkv), grid, config)
    assert result.output.shape == qkv[-1].shape and result.output.dtype == qkv[-1].dtype
    assert np.isfinite(result.output).all()
    assert result.effective_tokens < grid[0] * grid[1] / 2
    assert result.output.tobytes() == repeated.output.tobytes()
    assert result.score_pairs == repeated.score_pairs
    dense = photon.group_attention(*qkv, grid)
    assert not np.array_equal(result.output, dense.output)
    for retain_all in (replace(config, relevance_ratio=1), replace(config, radius=max(grid))):
        full = photon.group_attention(*qkv, grid, retain_all)
        assert full.output.tobytes() == dense.output.tobytes()
        assert full.score_pairs == dense.score_pairs


def test_relevance_promotes_distant_detail_and_converges():
    grid = (4, 8)
    q = np.ones((32, 1))
    k = np.zeros_like(q)
    v = np.zeros_like(q)
    k[-1] = 4
    v[-1] = 7
    dense = golden(q, k, v)
    config = photon.PatchGroupingConfig(mode="spatial_photon", radius=0, cluster_stride=4)
    results = [
        photon.group_attention(q, k, v, grid, replace(config, relevance_ratio=ratio))
        for ratio in (0, 0.04, 0.25, 0.5, 1)
    ]
    errors = [np.max(np.abs(result.output - dense)) for result in results]
    assert np.all(np.diff(errors) <= 4 * np.finfo(np.float64).eps * dense.max())
    assert errors[0] > 1 and errors[-1] == 0
    counts = [result.score_pairs for result in results]
    assert counts == sorted(counts) and counts[0] < counts[-1]


def test_near_patches_and_relevance_weighted_far_summary():
    q = np.ones((6, 1))
    k = np.array([[0.], [1.], [1.], [2.], [9.], [0.]])
    v = np.array([[0.], [3.], [2.], [4.], [6.], [8.]])
    config = photon.PatchGroupingConfig(
        mode="spatial_photon", radius=0, cluster_stride=2, relevance_ratio=0.25,
    )
    result = photon.group_attention(q, k, v, (1, 6), config)
    # First query tile keeps 0,1. Tile (4,5) ranks highest and promotes patch 4,
    # leaving patch 5 exact. Patches 2,3 merge with weights 2:3 and log(2) bias.
    scores = np.exp([0, 1, 9, 0, 1.6]) * [1, 1, 1, 1, 2]
    expected = (scores @ [0, 3, 6, 8, 3.2]) / scores.sum()
    np.testing.assert_allclose(result.output[:2, 0], [expected, expected], rtol=1e-14)
    assert result.score_pairs < 36


@pytest.mark.parametrize("change", [{"mode": "bad"}, {"radius": -1}, {"cluster_budget": 0},
                                    {"cluster_stride": 0}, {"relevance_ratio": float("nan")}])
def test_invalid_grouping_config(change):
    with pytest.raises(ValueError):
        photon.PatchGroupingConfig(**change)


@pytest.fixture(scope="module")
def manifest():
    return photon.load_frozen_manifest()


def test_frozen_manifest_round_trip(manifest):
    verified = photon.validate_manifest(IMAGE_ROOT, manifest)
    assert len(verified) == 24
    cases = tuple(image.case for image in manifest.images)
    assert Counter((case.category, case.split) for case in cases) == {
        (category, split): 4 for category in ("ocr", "ui", "chart") for split in ("dev", "held_out")
    }
    assert photon.build_manifest(IMAGE_ROOT, reversed(cases)) == manifest
    assert photon.FrozenManifest.from_json(asdict(manifest)) == manifest
    # Verify a generated UI fixture has a decodable, full-size PNG payload.
    image = verified["ui-01"]
    width, height = struct.unpack_from(">II", image, 16)
    size, tag = struct.unpack_from(">I4s", image, 33)
    assert tag == b"IDAT"
    assert len(zlib.decompress(image[41:41 + size])) == height * (1 + width * 3)


def test_manifest_fails_closed_for_missing_corrupt_or_swapped_input(manifest, tmp_path):
    with pytest.raises(FileNotFoundError):
        photon.validate_manifest(tmp_path, manifest)
    image = manifest.images[0]
    target = tmp_path / image.case.source
    target.parent.mkdir(parents=True)
    target.write_bytes((IMAGE_ROOT / image.case.source).read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        photon.validate_manifest(tmp_path, manifest)
    with pytest.raises(ValueError, match="invalid PNG chunks"):
        photon.build_manifest(tmp_path, (row.case for row in manifest.images))
    with pytest.raises(ValueError, match="lock mismatch"):
        changed = replace(image, case=replace(image.case, answers=("wrong",)))
        photon.validate_manifest(IMAGE_ROOT, replace(manifest, images=(changed, *manifest.images[1:])))
    with pytest.raises(ValueError, match="24 total"):
        photon.build_manifest(IMAGE_ROOT, (row.case for row in manifest.images[:-1]))
    with pytest.raises(ValueError, match="unique"):
        photon.build_manifest(
            IMAGE_ROOT, (image.case, image.case, *(row.case for row in manifest.images[2:])),
        )


def observations(manifest):
    dense = [photon.Observation(row.case.id, (20., 21., 200.), row.case.answers[0])
             for row in manifest.images]
    spatial = [replace(row, encoder_ms=(10., 10.5, 11.)) for row in dense]
    return dense, spatial


def test_gate_go_and_fujitsu_reference(manifest):
    dense, spatial = observations(manifest)
    comparison = photon.compare_benchmark(manifest, dense, spatial)
    assert comparison.verdict == "GO" and comparison.recommend_gfx90a_wave64_port
    assert comparison.silent_regressions == ()
    assert comparison.fujitsu_epyc_reference_speedup == 9.7
    assert comparison.held_out_fraction_of_reference == pytest.approx(2 / 9.7)
    assert {row.speedup for row in comparison.groups} == {2}
    assert {row.accuracy_drop_pp for row in comparison.groups} == {0}
    assert photon.compare_benchmark(manifest, dense, dense).verdict == "NO-GO"


def test_gate_blocks_loss_and_regressions_even_when_offset_by_gains(manifest):
    dense, spatial = observations(manifest)
    spatial[0] = replace(spatial[0], answer="wrong answer")
    result = photon.compare_benchmark(manifest, dense, spatial)
    assert result.verdict == "NO-GO" and not result.recommend_gfx90a_wave64_port
    assert result.groups[0].accuracy_drop_pp > 1
    assert result.silent_regressions == (spatial[0].image_id,)
    dense[1] = replace(dense[1], answer="wrong answer")
    result = photon.compare_benchmark(manifest, dense, spatial)
    assert result.groups[0].accuracy_drop_pp == 0
    assert result.verdict == "NO-GO" and result.silent_regressions == (spatial[0].image_id,)


def test_small_character_loss_still_counts_as_silent_regression(manifest):
    dense, spatial = observations(manifest)
    index = next(i for i, row in enumerate(spatial) if row.image_id == "ocr-0713")
    spatial[index] = replace(spatial[index], answer=spatial[index].answer[:-1])
    result = photon.compare_benchmark(manifest, dense, spatial)
    assert 0 < result.groups[0].accuracy_drop_pp < 1
    assert result.failures == ("per-image accuracy regressions",)
    assert result.verdict == "NO-GO"


def test_gate_rejects_missing_or_invalid_measurements(manifest):
    dense, spatial = observations(manifest)
    with pytest.raises(ValueError, match="one observation"):
        photon.compare_benchmark(manifest, dense, spatial[:-1])
    broken = replace(spatial[0], encoder_ms=(float("nan"),))
    with pytest.raises(ValueError, match="positive finite"):
        photon.compare_benchmark(manifest, dense, [broken, *spatial[1:]])


def test_paddle_dense_bypasses_grouping_and_spatial_opts_in(monkeypatch):
    cfg = paddleocr_vl.PaddleOcrVlConfig()
    producer = paddleocr_vl.PaddleOcrVlProducer(cfg)
    grid = (9, 13)
    qkv = patches(grid)
    expected = golden(*qkv)
    original = photon.group_attention
    calls = []

    def spy(q, k, v, patch_grid, config, **kwargs):
        calls.append((patch_grid, config.mode))
        return original(q, k, v, patch_grid, config, **kwargs)

    monkeypatch.setattr(paddleocr_vl, "group_attention", spy)
    assert producer.vision_attention(*qkv, grid, dense=lambda *_args: expected) is expected
    assert calls == []
    argv = paddleocr_vl.build_server_argv(cfg)
    assert not any("spatial_photon" in arg for arg in argv)

    config = photon.PatchGroupingConfig(mode="spatial_photon")
    spatial = paddleocr_vl.PaddleOcrVlProducer(replace(cfg, patch_grouping=config))
    output = spatial.vision_attention(*qkv, grid)
    assert calls == [(grid, "spatial_photon")]
    np.testing.assert_array_equal(output, original(*qkv, grid, config).output)
    with pytest.raises(ValueError, match="offline CPU vision-tower callback"):
        spatial.validate_inputs()
    with pytest.raises(ValueError, match="offline CPU vision-tower callback"):
        paddleocr_vl.build_server_argv(spatial.config)


def test_offline_runner_pairs_same_frozen_inputs_and_times_only_encoder(manifest, monkeypatch):
    config = photon.PatchGroupingConfig(mode="spatial_photon")
    producer = paddleocr_vl.PaddleOcrVlProducer(paddleocr_vl.PaddleOcrVlConfig(patch_grouping=config))
    grid = (7, 11)
    qkv = patches(grid)
    expected = golden(*qkv)
    modes = []
    time_ns = 0

    def prepare(data):
        nonlocal time_ns
        time_ns += 100_000_000
        return data

    def encode(data, hook):
        nonlocal time_ns
        assert data.startswith(b"\x89PNG")
        output = hook(*qkv, grid, dense=lambda *_args: expected)
        dense = output is expected
        modes.append(dense)
        time_ns += 20_000_000 if dense else 10_000_000
        return output

    answers = {row.case.prompt: row.case.answers[0] for row in manifest.images}
    # OCR questions may repeat across images. Consume answers in manifest order.
    scored = iter(row.case.answers[0] for row in manifest.images for _ in range(2))

    def decode(encoded, prompt):
        nonlocal time_ns
        assert encoded.shape == expected.shape and prompt in answers
        time_ns += 200_000_000
        return next(scored)

    monkeypatch.setattr(photon.time, "perf_counter_ns", lambda: time_ns)
    result = producer.run_offline_vision_benchmark(
        IMAGE_ROOT, manifest, prepare=prepare, encode=encode, decode=decode, repeats=2,
    )
    assert result.verdict == "GO"
    assert {row.encoder_ms for row in result.dense} == {(20., 20.)}
    assert {row.encoder_ms for row in result.spatial} == {(10., 10.)}
    assert modes[:12] == [True, False, True, False, False, True,
                          True, False, False, True, True, False]
    assert len(modes) == 24 * 6


def test_offline_runner_rejects_an_encoder_that_ignores_hook(manifest):
    with pytest.raises(ValueError, match="did not call"):
        photon.run_benchmark(
            IMAGE_ROOT, manifest, lambda data: data, lambda data, _hook: data,
            lambda _encoded, _prompt: "", dense=golden, spatial=golden,
        )
