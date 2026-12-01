"""Host unit tests for EXL3-3a offline oracle-envelope & GEMV/MFMA proposition split."""

from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path

import pytest

from scripts.kernel_rnd.exl3 import contract, evidence, oracle
from scripts.kernel_rnd.exl3_gfx90a import oracle_envelope as oe

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_ROOT = REPO_ROOT / "scripts/kernel_rnd/exl3/fixtures"
ARCHIVE_EXL3_ROOT = Path(
    "/mnt/raid0/llm/archive/scratch-evidence-20261125/x0-27b-quants/results/exl3"
)

REAL_FIXTURES = (
    ("real-mul1-k3", 9, -0.0198266, -0.0198101),
    ("real-mul1-k4", 10, -0.00216186, -0.00217858),
    ("real-mcg-k4", 8, 0.076071, 0.076089),
)


@pytest.mark.parametrize("fixture_name,fail_idx,expected_g,actual_mfma", REAL_FIXTURES)
def test_gemv_exact_fp32_envelope_passes_real_fixtures(
    fixture_name: str,
    fail_idx: int,
    expected_g: float,
    actual_mfma: float,
) -> None:
    """Canonical GEMV output passes both abs=1e-5/rel=1e-4 and exact 0.0 checks."""
    manifest_path = FIXTURES_ROOT / fixture_name / "manifest.json"
    manifest, payload = contract.load(manifest_path)
    fixture = contract.read_json(manifest_path.parent / "fixture.json")
    gemm_out = [
        val
        for row in oracle.gemm(
            manifest, payload, fixture["matrix_id"], fixture["activations"]
        )
        for val in row
    ]
    ref = oe.compute_fixture_references(manifest_path, contract_root=REPO_ROOT)

    assert ref.golden[fail_idx] == pytest.approx(expected_g, abs=1e-7)
    res_strict = oe.evaluate_gemv_envelope(gemm_out, ref.golden, require_exact=True)
    assert res_strict["status"] == "pass"
    assert res_strict["exact_match"] is True
    assert res_strict["max_abs_err"] == 0.0

    res_tol = oe.evaluate_gemv_envelope(gemm_out, ref.golden, require_exact=False)
    assert res_tol["status"] == "pass"
    assert res_tol["max_abs_err"] == 0.0

    # Archived 2026-10-03 GEMV binary output (if present on host) is also bit-exact.
    arch_gemv = (
        ARCHIVE_EXL3_ROOT
        / f"exl3-3-{fixture_name}-20261003T151909Z"
        / "operator-output.gemv.f32"
    )
    if arch_gemv.is_file():
        gemv_vec = oe.read_f32_vector(arch_gemv)
        arch_res = oe.evaluate_gemv_envelope(gemv_vec, ref.golden, require_exact=True)
        assert arch_res["status"] == "pass"
        assert arch_res["exact_match"] is True

    # Confirm the recorded Oct 3 MFMA value failed the strict GEMV tolerance.
    bad_gemv = list(ref.golden)
    bad_gemv[fail_idx] = actual_mfma
    fail_res = oe.evaluate_gemv_envelope(bad_gemv, ref.golden, require_exact=False)
    assert fail_res["status"] == "fail"
    assert fail_res["first_fail_index"] == fail_idx


def test_gemv_envelope_rejects_nonfinite_and_shape_mismatch() -> None:
    ref = oe.compute_fixture_references(
        FIXTURES_ROOT / "real-mul1-k3/manifest.json", contract_root=REPO_ROOT
    )
    short_res = oe.evaluate_gemv_envelope(ref.golden[:-1], ref.golden)
    assert short_res["status"] == "fail"
    assert "shape_mismatch" in short_res["reason"]

    nan_vec = list(ref.golden)
    nan_vec[5] = math.nan
    nan_res = oe.evaluate_gemv_envelope(nan_vec, ref.golden)
    assert nan_res["status"] == "fail"
    assert nan_res["reason"] == "nonfinite"
    assert nan_res["first_fail_index"] == 5


@pytest.mark.parametrize("fixture_name,fail_idx,expected_g,actual_mfma", REAL_FIXTURES)
def test_mfma_fp16_input_envelope_bound_and_oct3_replay(
    fixture_name: str,
    fail_idx: int,
    expected_g: float,
    actual_mfma: float,
) -> None:
    """MFMA bound math explains Oct 3 residuals via FP16-FTZ (< 1e-6 oracle)."""
    manifest_path = FIXTURES_ROOT / fixture_name / "manifest.json"
    ref = oe.compute_fixture_references(manifest_path, contract_root=REPO_ROOT)

    assert ref.x_subnormal_count == 0
    assert ref.w_subnormal_count > 0

    # Point replay of exact recorded Oct 3 discrepancy vector.
    pt = oe.evaluate_mfma_point(actual_mfma, ref, fail_idx)
    assert pt["status"] == "pass"
    assert pt["golden"] == pytest.approx(expected_g, abs=1e-7)
    # Without FTZ, fp16_no_ftz equals golden (activations & W already binary16);
    # with gfx90a subnormal FTZ (< 2^-14), fp16_ftz reproduces Oct 3 actual to < 1e-7.
    assert abs(pt["fp16_no_ftz"] - pt["golden"]) == 0.0
    assert pt["abs_err_vs_fp16_ftz"] < 1e-6
    assert pt["abs_err_vs_golden"] <= pt["analytical_bound"]
    assert pt["bound_margin"] > 0.0

    # Full-vector evaluation of the FP16-FTZ reference passes cleanly.
    full_res = oe.evaluate_mfma_envelope(ref.fp16_ftz, ref, c_in=1)
    assert full_res["status"] == "pass"
    assert full_res["max_abs_err_vs_fp16_ftz"] == 0.0
    assert 0.0 < full_res["max_analytical_bound_ratio"] < 0.25
    assert full_res["max_kern_summand_rel"] < full_res["parity_ceiling_summand_rel"]
    assert full_res["rms_pass"] is True


@pytest.mark.parametrize("fixture_name,_idx,_g,_a", REAL_FIXTURES)
def test_mfma_envelope_rejects_planted_bitflip_and_lane_swap_fail_closed(
    fixture_name: str,
    _idx: int,
    _g: float,
    _a: float,
) -> None:
    """Planted trellis bit-flip, wrong lane map, >1e-3 error, and NaN all fail closed."""
    manifest_path = FIXTURES_ROOT / fixture_name / "manifest.json"
    manifest, payload = contract.load(manifest_path)
    fixture = contract.read_json(manifest_path.parent / "fixture.json")
    ref = oe.compute_fixture_references(manifest_path, contract_root=REPO_ROOT)

    # 1) Planted single-bit flip in packed trellis word 0 (trellis[0] ^= 0x40).
    bad_payload = dict(payload)
    tb = bytearray(payload["trellis.bin"])
    tb[0] ^= 0x40
    bad_payload["trellis.bin"] = bytes(tb)
    bad_manifest = copy.deepcopy(manifest)
    bad_manifest["matrices"][0]["tensors"]["trellis"]["sha256"] = contract.sha(
        bad_payload["trellis.bin"]
    )
    bad_manifest["artifact_sha256"] = contract.digest(
        {k: v for k, v in bad_manifest.items() if k != "artifact_sha256"}
    )
    _, w_bad, vectors_bad = oracle.reconstruct(
        bad_manifest, bad_payload, fixture["matrix_id"]
    )
    y_bitflip = _eval_ftz_matvec(
        w_bad, fixture["activations"], vectors_bad["bias"]
    )
    res_bitflip = oe.evaluate_mfma_envelope(y_bitflip, ref, c_in=1)
    assert res_bitflip["status"] == "fail"
    assert res_bitflip["bound_fail_count"] > 0

    # 2) Planted wrong lane map: swap adjacent output columns (c ^ 1).
    _, w_orig, vectors_orig = oracle.reconstruct(
        manifest, payload, fixture["matrix_id"]
    )
    w_swapped = [
        [w_orig[r][c ^ 1] for c in range(ref.outputs)] for r in range(ref.inputs)
    ]
    bias_orig = vectors_orig["bias"]
    bias_swapped = (
        [bias_orig[c ^ 1] for c in range(ref.outputs)] if bias_orig else None
    )
    y_laneswap = _eval_ftz_matvec(w_swapped, fixture["activations"], bias_swapped)
    res_laneswap = oe.evaluate_mfma_envelope(y_laneswap, ref, c_in=1)
    assert res_laneswap["status"] == "fail"
    assert res_laneswap["max_abs_err_vs_golden"] > 0.1
    assert res_laneswap["bound_fail_count"] > 0

    # 3) Explicit > 1e-3 error injection fails both analytical bound and oracle.
    y_gross = list(ref.fp16_ftz)
    y_gross[0] += 1.5e-3
    res_gross = oe.evaluate_mfma_envelope(y_gross, ref, c_in=1)
    assert res_gross["status"] == "fail"
    assert res_gross["reason"] == "analytical_bound_exceeded"
    assert res_gross["first_bound_fail_index"] == 0

    # 4) Systematic RMS drift (small constant bias below element ceiling) fails RMS guard.
    y_sys = [v + 9.0e-5 for v in ref.fp16_ftz]
    res_sys = oe.evaluate_mfma_envelope(
        y_sys, ref, c_in=1, check_fp16_oracle=False
    )
    assert res_sys["status"] == "fail"
    assert res_sys["rms_pass"] is False

    # 5) Non-finite output fails closed.
    y_inf = list(ref.fp16_ftz)
    y_inf[7] = math.inf
    res_inf = oe.evaluate_mfma_envelope(y_inf, ref, c_in=1)
    assert res_inf["status"] == "fail"
    assert res_inf["reason"] == "nonfinite"


def _eval_ftz_matvec(
    weights: list[list[float]],
    activations: list[list[float]],
    bias: list[float] | None,
) -> list[float]:
    out: list[float] = []
    inputs = len(activations[0])
    outputs = len(weights[0])
    for x_row in activations:
        for c in range(outputs):
            acc = 0.0
            for r in range(inputs):
                acc = oe.f32(acc + oe.f32(oe.ftz16(weights[r][c]) * oe.ftz16(x_row[r])))
            out.append(oe.f32(acc + (bias[c] if bias else 0.0)))
    return out


def test_split_propositions_preserve_gemv_pass_independently_of_mfma(
    tmp_path: Path,
) -> None:
    """GEMV pass is sealed independently and never masked when MFMA fails."""
    manifest_path = FIXTURES_ROOT / "real-mul1-k3/manifest.json"
    ref = oe.compute_fixture_references(manifest_path, contract_root=REPO_ROOT)

    gemv_vec = list(ref.golden)
    bad_mfma_vec = list(ref.fp16_ftz)
    bad_mfma_vec[9] += 5.0e-3

    report = oe.evaluate_split_propositions(
        manifest_path,
        gemv_output=gemv_vec,
        mfma_output=bad_mfma_vec,
        gemv_require_exact=True,
        contract_root=REPO_ROOT,
    )
    assert report["propositions"][oe.GEMV_PROPOSITION_ID]["status"] == "pass"
    assert report["propositions"][oe.MFMA_PROPOSITION_ID]["status"] == "fail"

    # Seal distinct `epyc.exl3.verifier.v1` rows into a temporary directory.
    gemv_bin = tmp_path / "operator-output.gemv.f32"
    mfma_bin = tmp_path / "operator-output.mfma.f32"
    _write_f32(gemv_bin, gemv_vec)
    _write_f32(mfma_bin, bad_mfma_vec)

    fixture_json = manifest_path.parent / "fixture.json"
    fixture_sha = evidence.file_hash(fixture_json)
    reads = [{"path": str(fixture_json.resolve()), "sha256": fixture_sha}]

    def ident(name: str, text: str) -> dict[str, str]:
        return {"id": name, "sha256": hashlib.sha256(text.encode()).hexdigest()}

    base_fields = {
        "schema": evidence.VERIFIER,
        "run_id": "test-split-seal-1",
        "date": "2026-12-01T00:00:00+00:00",
        "category": "CANDIDATE",
        "protocol_id": "",
        "protocol_eligible": False,
        "arm": "standalone_gfx90a",
        "comparator": "portable_fp32_oracle",
        "backend": "gfx90a_rocm62",
        "checker": {
            "id": "exl3_gfx90a_harness/v1",
            "path": str(fixture_json.resolve()),
            "sha256": fixture_sha,
        },
        "fixture_sha256": fixture_sha,
        "read_set": reads,
        "read_set_sha256": evidence.digest(reads),
        "identities": {
            "model": ident("standalone_no_model_inference", "real-mul1-k3"),
            "artifact": ident("real-mul1-k3", "artifact"),
            "source": ident("exl3_gfx90a", "source"),
            "binary": ident("test_runtime", "binary"),
            "library": ident("HIP_and_host_dependencies", "libs"),
            "toolchain": ident("rocm62", "clang"),
            "hardware": ident("gfx90a", "mi210"),
            "residency": ident("offline_unit_test", "host"),
        },
    }

    sealed = oe.seal_split_propositions(
        evidence,
        tmp_path,
        base_fields,
        manifest_path,
        gemv_output_path=gemv_bin,
        mfma_output_path=mfma_bin,
        gemv_require_exact=True,
        contract_root=REPO_ROOT,
    )
    assert set(sealed) == {oe.GEMV_PROPOSITION_ID, oe.MFMA_PROPOSITION_ID}
    assert sealed[oe.GEMV_PROPOSITION_ID]["verdict"] == "pass"
    assert sealed[oe.MFMA_PROPOSITION_ID]["verdict"] == "fail"
    assert sealed[oe.GEMV_PROPOSITION_ID]["row_id"] != sealed[oe.MFMA_PROPOSITION_ID]["row_id"]
    # Validate sealed rows on disk via evidence.validate(reopen=True).
    evidence.validate(sealed[oe.GEMV_PROPOSITION_ID])
    evidence.validate(sealed[oe.MFMA_PROPOSITION_ID])

    # Also test partial run (GEMV wrote output, MFMA failed before writing .mfma.f32).
    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    _write_f32(partial_dir / "operator-output.gemv.f32", gemv_vec)
    sealed_partial = oe.seal_split_propositions(
        evidence,
        partial_dir,
        dict(base_fields, run_id="test-split-seal-partial"),
        manifest_path,
        gemv_output_path=partial_dir / "operator-output.gemv.f32",
        mfma_output_path=partial_dir / "operator-output.mfma.f32",
        mfma_failed_reason="FAIL: simulated pre-write MFMA failure",
        contract_root=REPO_ROOT,
    )
    assert sealed_partial[oe.GEMV_PROPOSITION_ID]["verdict"] == "pass"
    assert sealed_partial[oe.MFMA_PROPOSITION_ID]["verdict"] == "fail"


def _write_f32(path: Path, values: list[float]) -> None:
    import struct

    path.write_bytes(struct.pack(f"<{len(values)}f", *values))
