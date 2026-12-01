"""Unit tests for scripts/benchmark/rope_extrap_analyzer.py."""

from __future__ import annotations

import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark import rope_extrap_analyzer as rea  # noqa: E402


def _qwen38_hparams(n_ctx_train: int = 32768) -> rea.RopeHParams:
    return rea.RopeHParams(
        architecture="qwen35",
        model_name="Qwen3.8-27B",
        freq_base=10_000_000.0,
        rope_dimension_count=64,
        head_dim=256,
        head_count=24,
        head_count_kv=4,
        block_count=65,
        nextn_predict_layers=1,
        full_attention_interval=4,
        full_attention_layers=16,
        context_length=262144,
        n_ctx_train=n_ctx_train,
        rope_dimension_sections=(11, 11, 10, 0),
        source="unit-test",
    )


def _write_synthetic_gguf(path: Path, kv: dict[str, object]) -> None:
    """Create a minimal valid GGUF v3 header with KV metadata (no tensors)."""
    buf = bytearray()
    buf.extend(rea.GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", 3, 0, len(kv)))
    for key, val in kv.items():
        kbytes = key.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kbytes)))
        buf.extend(kbytes)
        if isinstance(val, bool):
            buf.extend(struct.pack("<I?", rea.GGUF_TYPE_BOOL, val))
        elif isinstance(val, int):
            buf.extend(struct.pack("<II", rea.GGUF_TYPE_UINT32, val))
        elif isinstance(val, float):
            buf.extend(struct.pack("<If", rea.GGUF_TYPE_FLOAT32, val))
        elif isinstance(val, str):
            vbytes = val.encode("utf-8")
            buf.extend(struct.pack("<IQ", rea.GGUF_TYPE_STRING, len(vbytes)))
            buf.extend(vbytes)
        elif isinstance(val, list):
            buf.extend(struct.pack("<IIQ", rea.GGUF_TYPE_ARRAY, rea.GGUF_TYPE_INT32, len(val)))
            for item in val:
                buf.extend(struct.pack("<i", int(item)))
        else:
            raise TypeError(f"Unsupported synthetic type: {type(val)}")
    path.write_bytes(bytes(buf))


def test_yarn_exact_parity_with_llama_cpp_corr_dims() -> None:
    """Verify exact YaRN corr_dims, ramp, and inv_freq/freq_factors vs llama.cpp."""
    hp = _qwen38_hparams(n_ctx_train=32768)

    # Independent reference calculation matching ggml.c ggml_rope_yarn_corr_dims
    expected_low = math.floor(64 * math.log(32768 / (32.0 * 2.0 * math.pi)) / (2.0 * math.log(1e7)))
    expected_high = math.ceil(64 * math.log(32768 / (1.0 * 2.0 * math.pi)) / (2.0 * math.log(1e7)))
    low, high = rea.ggml_rope_yarn_corr_dims(64, 32768, 10_000_000.0, 32.0, 1.0)
    assert low == float(expected_low) == 10.0
    assert high == float(expected_high) == 17.0

    # Target == n_ctx_train => exact identity
    yarn_32k = rea.schedule_yarn(hp, 32768)
    assert np.allclose(yarn_32k.freq_factors, 1.0)
    assert yarn_32k.mscale == pytest.approx(1.0)

    # Check 128K (scale=4) and 256K (scale=8) against ggml rope_yarn theta formula
    inv_nat = rea.native_inv_freq(64, 10_000_000.0)
    for target_ctx, scale in ((65536, 2.0), (131072, 4.0), (262144, 8.0)):
        sched = rea.schedule_yarn(hp, target_ctx)
        assert sched.mscale == pytest.approx(1.0 + 0.1 * math.log(scale), rel=1e-7)
        freq_scale = 1.0 / scale
        for d in range(hp.n_pairs):
            i0 = 2 * d
            y = (d - low) / max(0.001, high - low)
            ramp_mix = 1.0 - min(1.0, max(0.0, y))
            expected_eff_inv_freq = inv_nat[d] * (freq_scale * (1.0 - ramp_mix) + ramp_mix)
            actual_eff_inv_freq = inv_nat[d] / float(sched.freq_factors[d])
            assert actual_eff_inv_freq == pytest.approx(expected_eff_inv_freq, rel=1e-6)
            if d <= int(low):
                assert sched.freq_factors[d] == pytest.approx(1.0, abs=1e-7)
            if d >= int(high):
                assert sched.freq_factors[d] == pytest.approx(scale, rel=1e-6)
            # Also confirm ggml_rope_yarn_ramp agrees on i0 = 2*d
            assert rea.ggml_rope_yarn_ramp(low, high, i0) == pytest.approx(ramp_mix)


def test_native_identity_and_zero_phase_distortion() -> None:
    """Native RoPE must have freq_factors == 1.0 and 0.0 phase error <= 32K."""
    hp = _qwen38_hparams(n_ctx_train=32768)
    for target_ctx in (32768, 131072, 262144):
        nat = rea.schedule_native(hp, target_ctx)
        assert np.array_equal(nat.freq_factors, np.ones(32, dtype=np.float32))
        assert nat.mscale == 1.0
        phase = rea.evaluate_in_window_phase_distortion(hp, nat)
        assert phase["max_phase_error_rad"] == 0.0
        assert phase["mean_phase_error_rad"] == 0.0
        assert phase["rms_phase_error_rad"] == 0.0
        for band_stats in phase["bands"].values():
            assert band_stats["max_abs_rad"] == 0.0
            assert band_stats["mean_abs_rad"] == 0.0


def test_gali_zero_in_window_phase_distortion_and_smooth_beyond() -> None:
    """GALI must produce exact 0.0 phase distortion for pos < L_train and compress beyond."""
    hp = _qwen38_hparams(n_ctx_train=32768)
    for target_ctx in (131072, 262144):
        gali = rea.schedule_gali(hp, target_ctx)
        assert gali.requires_position_id_hook is True

        # Dense sweep inside [0, L_train)
        in_win_pos = np.array([0, 1, 17, 512, 4096, 16384, 32766, 32767], dtype=np.int64)
        eff_in = rea.gali_effective_positions(in_win_pos, hp.n_ctx_train, gali.gali_beyond_budget)
        assert np.array_equal(eff_in, in_win_pos.astype(np.float64))

        phase = rea.evaluate_in_window_phase_distortion(hp, gali, positions=in_win_pos)
        assert phase["max_phase_error_rad"] == 0.0
        assert phase["mean_phase_error_rad"] == 0.0

        # Beyond-window positions [L_train, L_target) must be strictly monotonic & compressed
        beyond_pos = np.linspace(32767, target_ctx - 1, num=100, dtype=np.int64)
        eff_beyond = rea.gali_effective_positions(beyond_pos, hp.n_ctx_train, gali.gali_beyond_budget)
        assert eff_beyond[0] == 32767.0
        assert np.all(np.diff(eff_beyond) > 0.0)
        assert eff_beyond[-1] < float(target_ctx - 1)


def test_dpe_monotonicity_smoothness_and_wavelength_coverage() -> None:
    """Dimension-Wise PE must be monotonic, smoother than YaRN, and cover 128K/256K."""
    hp = _qwen38_hparams(n_ctx_train=32768)
    for target_ctx in (131072, 262144):
        dpe = rea.schedule_dpe(hp, target_ctx)
        yarn = rea.schedule_yarn(hp, target_ctx)

        # Monotonically non-decreasing across all 32 frequency pairs
        assert np.all(np.diff(dpe.freq_factors) >= -1e-7)
        assert float(dpe.freq_factors[0]) == pytest.approx(1.0)
        assert float(dpe.freq_factors[-1]) == pytest.approx(float(target_ctx) / 32768.0)

        cov_dpe = rea.evaluate_wavelength_coverage(hp, dpe)
        cov_yarn = rea.evaluate_wavelength_coverage(hp, yarn)
        assert cov_dpe["is_monotonic_non_decreasing"] is True
        assert cov_dpe["critical_coverage_fraction"] == pytest.approx(1.0)
        assert cov_dpe["min_critical_wavelength"] >= float(target_ctx)

        # Smooth raised-cosine log-ramp eliminates YaRN's sharp curvature kink
        assert cov_dpe["max_second_diff_log_ff"] < cov_yarn["max_second_diff_log_ff"]


def test_retrieval_band_coverage_and_lower_in_window_distortion() -> None:
    """Retrieval-band rescale preserves wavelength coverage with lower low-band distortion."""
    hp = _qwen38_hparams(n_ctx_train=32768)
    for target_ctx in (131072, 262144):
        rb = rea.schedule_retrieval_band(hp, target_ctx)
        yarn = rea.schedule_yarn(hp, target_ctx)

        cov_rb = rea.evaluate_wavelength_coverage(hp, rb)
        assert cov_rb["critical_coverage_fraction"] == pytest.approx(1.0)
        assert cov_rb["min_critical_wavelength"] >= float(target_ctx)

        # AdaRoPE per-KV-head matrix shape matches head_count_kv x n_pairs
        assert rb.per_head_factors is not None
        assert rb.per_head_factors.shape == (hp.head_count_kv, hp.n_pairs)
        assert rb.per_head_factors.dtype == np.float32

        # Low-frequency band preserves native wavelengths > target_ctx without over-compression
        phase_rb = rea.evaluate_in_window_phase_distortion(hp, rb)
        phase_yarn = rea.evaluate_in_window_phase_distortion(hp, yarn)
        assert (
            phase_rb["bands"]["low_freq"]["mean_abs_rad"]
            < phase_yarn["bands"]["low_freq"]["mean_abs_rad"]
        )


def test_freq_factors_f32_and_gguf_serialization_roundtrip(tmp_path: Path) -> None:
    """Roundtrip float32 raw binary and GGUF v3 `rope_freqs.weight` tensors."""
    hp = _qwen38_hparams(n_ctx_train=32768)
    dpe = rea.schedule_dpe(hp, 262144)

    f32_path = tmp_path / "dpe_256k.f32"
    sha_f32 = rea.export_rope_freqs_f32(f32_path, dpe.freq_factors)
    assert f32_path.stat().st_size == hp.n_pairs * 4
    loaded_f32 = rea.read_rope_freqs_f32(f32_path, n_pairs=hp.n_pairs)
    assert loaded_f32.dtype == np.float32
    assert np.array_equal(loaded_f32, dpe.freq_factors)
    assert len(sha_f32) == 64

    gguf_path = tmp_path / "dpe_256k.gguf"
    sha_gguf = rea.export_rope_freqs_gguf(
        gguf_path,
        dpe.freq_factors,
        metadata={"rope_extrap.arm": "dpe", "rope_extrap.target_ctx": 262144},
    )
    assert len(sha_gguf) == 64
    kv, tensors = rea.read_rope_freqs_gguf(gguf_path)
    assert kv["rope_extrap.arm"] == "dpe"
    assert kv["rope_extrap.target_ctx"] == 262144
    assert "rope_freqs.weight" in tensors
    assert tensors["rope_freqs.weight"].dtype == np.float32
    assert np.array_equal(tensors["rope_freqs.weight"], dpe.freq_factors)


def test_synthetic_gguf_hparams_reader_and_cli_json_out(tmp_path: Path) -> None:
    """Verify GGUF header parsing and CLI --json-out + --export-dir hygiene."""
    gguf_file = tmp_path / "synthetic_qwen35.gguf"
    _write_synthetic_gguf(
        gguf_file,
        {
            "general.architecture": "qwen35",
            "general.name": "Qwen3.8-27B-Synth",
            "qwen35.block_count": 65,
            "qwen35.nextn_predict_layers": 1,
            "qwen35.full_attention_interval": 4,
            "qwen35.context_length": 262144,
            "qwen35.attention.head_count": 24,
            "qwen35.attention.head_count_kv": 4,
            "qwen35.attention.key_length": 256,
            "qwen35.rope.dimension_count": 64,
            "qwen35.rope.freq_base": 10_000_000.0,
            "qwen35.rope.dimension_sections": [11, 11, 10, 0],
        },
    )
    hp = rea.load_rope_hparams_from_gguf(gguf_file, n_ctx_train=32768)
    assert hp.architecture == "qwen35"
    assert hp.freq_base == pytest.approx(10_000_000.0)
    assert hp.rope_dimension_count == 64
    assert hp.head_dim == 256
    assert hp.full_attention_layers == 16
    assert hp.context_length == 262144
    assert hp.n_ctx_train == 32768
    assert hp.rope_dimension_sections == (11, 11, 10, 0)

    json_out = tmp_path / "analysis.json"
    export_dir = tmp_path / "exports"
    rc = rea.main(
        [
            "--no-gguf",
            "--n-ctx-train",
            "32768",
            "--targets",
            "32768",
            "131072",
            "262144",
            "--json-out",
            str(json_out),
            "--export-dir",
            str(export_dir),
        ]
    )
    assert rc == 0
    raw = json_out.read_text(encoding="utf-8")

    rea.validate_output_hygiene(raw)
    assert "/tmp/" not in raw.replace("/mnt/raid0/llm/tmp/", "")
    assert not re.search(r"\b[0-9]{12,19}\b", raw)
    assert not re.search(r"\d+\.\d{7,}", raw)
    assert "[belief:" not in raw

    parsed = json.loads(raw)
    assert parsed["schema"] == "epyc.rope_extrap_smoke1_freq_analysis.v1"
    assert parsed["model_metadata"]["full_attention_layers"] == 16
    assert len(parsed["target_analyses"]) == 3
    assert len(parsed["yarn_scale_sweep"]) == 3
    assert len(parsed["invocation_plan"]["arms"]) == 15

    # Check exported .f32 and .gguf files exist and roundtrip
    for ctx in (32768, 131072, 262144):
        for arm in ("native", "yarn", "dpe", "gali", "retrieval_band"):
            assert (export_dir / f"{arm}_ctx{ctx}_rope_freqs.f32").exists()
            assert (export_dir / f"{arm}_ctx{ctx}_rope_freqs.gguf").exists()
