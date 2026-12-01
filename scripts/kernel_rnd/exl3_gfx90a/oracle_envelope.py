#!/usr/bin/env python3
"""Offline oracle-envelope verifier and GEMV/MFMA proposition splitter for EXL3-3a.

Separates two distinct numerical propositions on canonical EXL3 fixtures:
1. `gemv_exact_fp32_envelope`: Wave64 decode GEMV (`Compute::wave64_gemv`) accumulates
   in ascending FP32 FMA order with no FP16 operand cast or subnormal FTZ, preserving
   the strict canonical FP32 envelope (`abs=1e-5, rel=1e-4`, and bit-exact `0.0`).
2. `mfma_fp16_input_envelope`: gfx90a `v_mfma_f32_16x16x16f16` (`Compute::mfma_prefill`)
   quantizes both inputs `(W, x)` to IEEE binary16 (`u_fp16 = 2^-11`) and flushes
   binary16 subnormals (`0 < |v| < 2^-14`) to zero before FP32 accumulation. Its
   acceptance envelope is dimension-aware (`K`-scaled) against summand magnitude
   `S_mag = sum |w_i * x_i|` plus exact subnormal FTZ contribution, paired with a
   host FP16-input (FTZ-aware) oracle cross-check (`< 1e-6`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any, Sequence

U_FP16 = 2.0 ** -11
U_FP32 = 2.0 ** -24
FP16_MIN_NORMAL = 2.0 ** -14

GEMV_PROPOSITION_ID = "gemv_exact_fp32_envelope"
MFMA_PROPOSITION_ID = "mfma_fp16_input_envelope"

GEMV_ABS_TOL = 1e-5
GEMV_REL_TOL = 1e-4
MFMA_FP16_ORACLE_ABS_TOL = 1e-6
MFMA_RMS_FACTOR = 3.0


def _ensure_contract_root(contract_root: Path | None = None) -> None:
    root = (contract_root or Path(__file__).resolve().parents[3]).resolve()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def f32(value: float) -> float:
    """Round a Python float to IEEE binary32 RNE."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f16(value: float) -> float:
    """Round a Python float to IEEE binary16 RNE."""
    return struct.unpack("<e", struct.pack("<e", value))[0]


def ftz16(value: float) -> float:
    """Round to IEEE binary16 RNE and apply gfx90a MFMA subnormal FTZ (< 2^-14)."""
    half_val = f16(value)
    return 0.0 if abs(half_val) < FP16_MIN_NORMAL else half_val


def read_f32_vector(path: Path) -> list[float]:
    """Read a flat little-endian float32 binary vector."""
    raw = Path(path).read_bytes()
    if len(raw) % 4 != 0:
        raise ValueError(f"float32 output length not divisible by 4: {path}")
    count = len(raw) // 4
    return list(struct.unpack(f"<{count}f", raw))


@dataclass(frozen=True)
class FixtureReference:
    """Canonical FP32, FP16-input, and analytical bound arrays for a fixture."""

    fixture_name: str
    artifact_sha256: str
    codebook: str
    k_bits: int
    tokens: int
    inputs: int
    outputs: int
    golden: list[float]
    fp16_no_ftz: list[float]
    fp16_ftz: list[float]
    comp_fp16_out: list[float]
    s_mag: list[float]
    ftz_bound: list[float]
    l2_cs_bound: list[float]
    sqrtk_l2_bound: list[float]
    w_subnormal_count: int
    x_subnormal_count: int


def compute_fixture_references(
    manifest_path: Path, *, contract_root: Path | None = None
) -> FixtureReference:
    """Compute canonical FP32, FP16-input, FTZ-aware FP16, and error bounds."""
    _ensure_contract_root(contract_root)
    from scripts.kernel_rnd.exl3 import contract, oracle

    manifest_path = Path(manifest_path).resolve()
    manifest, payload = contract.load(manifest_path)
    fixture = contract.read_json(manifest_path.parent / "fixture.json")
    matrix_id = fixture["matrix_id"]
    mat_meta = next(m for m in manifest["matrices"] if m["id"] == matrix_id)
    _, weights, vectors = oracle.reconstruct(manifest, payload, matrix_id)

    activations = fixture["activations"]
    golden_rows = fixture["reference"]["operator_outputs"]
    tokens = len(activations)
    inputs = mat_meta["shape"][0]
    outputs = mat_meta["shape"][1]
    bias = vectors["bias"]

    w_subnormals = sum(
        1
        for r in range(inputs)
        for c in range(outputs)
        if 0.0 < abs(f16(weights[r][c])) < FP16_MIN_NORMAL
    )
    x_subnormals = sum(
        1
        for t in range(tokens)
        for r in range(inputs)
        if 0.0 < abs(f16(activations[t][r])) < FP16_MIN_NORMAL
    )

    golden: list[float] = []
    fp16_no_ftz: list[float] = []
    fp16_ftz: list[float] = []
    comp_fp16_out: list[float] = []
    s_mag_all: list[float] = []
    ftz_bound_all: list[float] = []
    l2_cs_all: list[float] = []
    sqrtk_l2_all: list[float] = []

    col_w_l2 = [
        math.sqrt(sum(weights[r][c] * weights[r][c] for r in range(inputs)))
        for c in range(outputs)
    ]

    for t in range(tokens):
        x_row = activations[t]
        x_l2 = math.sqrt(sum(v * v for v in x_row))
        for c in range(outputs):
            golden.append(golden_rows[t][c])
            acc_no_ftz = 0.0
            acc_ftz = 0.0
            s_mag = 0.0
            ftz_b = 0.0
            for r in range(inputs):
                w_val = weights[r][c]
                x_val = x_row[r]
                w16 = f16(w_val)
                x16 = f16(x_val)
                acc_no_ftz = f32(acc_no_ftz + f32(w16 * x16))
                wf = ftz16(w_val)
                xf = ftz16(x_val)
                acc_ftz = f32(acc_ftz + f32(wf * xf))
                prod_mag = abs(w_val * x_val)
                s_mag += prod_mag
                if (0.0 < abs(w16) < FP16_MIN_NORMAL) or (
                    0.0 < abs(x16) < FP16_MIN_NORMAL
                ):
                    ftz_b += prod_mag
            b_val = bias[c] if bias else 0.0
            comp_raw = f16(acc_no_ftz) if abs(acc_no_ftz) <= 65504.0 else acc_no_ftz
            fp16_no_ftz.append(f32(acc_no_ftz + b_val))
            fp16_ftz.append(f32(acc_ftz + b_val))
            comp_fp16_out.append(f32(comp_raw + b_val))
            s_mag_all.append(s_mag)
            ftz_bound_all.append(ftz_b)
            l2_cs = U_FP16 * col_w_l2[c] * x_l2
            l2_cs_all.append(l2_cs)
            sqrtk_l2_all.append(math.sqrt(inputs) * l2_cs)

    return FixtureReference(
        fixture_name=manifest_path.parent.name,
        artifact_sha256=manifest["artifact_sha256"],
        codebook=mat_meta["codebook"],
        k_bits=mat_meta["K"],
        tokens=tokens,
        inputs=inputs,
        outputs=outputs,
        golden=golden,
        fp16_no_ftz=fp16_no_ftz,
        fp16_ftz=fp16_ftz,
        comp_fp16_out=comp_fp16_out,
        s_mag=s_mag_all,
        ftz_bound=ftz_bound_all,
        l2_cs_bound=l2_cs_all,
        sqrtk_l2_bound=sqrtk_l2_all,
        w_subnormal_count=w_subnormals,
        x_subnormal_count=x_subnormals,
    )


def evaluate_gemv_envelope(
    actual: Sequence[float],
    golden: Sequence[float],
    *,
    abs_tol: float = GEMV_ABS_TOL,
    rel_tol: float = GEMV_REL_TOL,
    require_exact: bool = False,
) -> dict[str, Any]:
    """Evaluate `gemv_exact_fp32_envelope` against canonical FP32 golden."""
    if len(actual) != len(golden):
        return {
            "proposition": GEMV_PROPOSITION_ID,
            "status": "fail",
            "reason": f"shape_mismatch: actual={len(actual)} expected={len(golden)}",
            "count": len(golden),
            "abs_tol": 0.0 if require_exact else abs_tol,
            "rel_tol": 0.0 if require_exact else rel_tol,
        }

    eff_abs = 0.0 if require_exact else abs_tol
    eff_rel = 0.0 if require_exact else rel_tol
    max_abs_err = 0.0
    max_rel_err = 0.0
    worst_idx = 0
    first_fail_idx: int | None = None
    fail_count = 0
    all_finite = True

    for idx, (got, want) in enumerate(zip(actual, golden)):
        if not (math.isfinite(got) and math.isfinite(want)):
            all_finite = False
            if first_fail_idx is None:
                first_fail_idx = idx
            fail_count += 1
            continue
        err = abs(got - want)
        if err > max_abs_err:
            max_abs_err = err
            worst_idx = idx
        rel = err / abs(want) if want != 0.0 else (0.0 if err == 0.0 else math.inf)
        if rel > max_rel_err:
            max_rel_err = rel
        tol = eff_abs + eff_rel * abs(want)
        if err > tol:
            if first_fail_idx is None:
                first_fail_idx = idx
            fail_count += 1

    passed = all_finite and fail_count == 0
    return {
        "proposition": GEMV_PROPOSITION_ID,
        "status": "pass" if passed else "fail",
        "reason": "ok"
        if passed
        else ("nonfinite" if not all_finite else "tolerance_exceeded"),
        "count": len(golden),
        "all_finite": all_finite,
        "exact_match": all_finite and max_abs_err == 0.0,
        "require_exact": require_exact,
        "abs_tol": eff_abs,
        "rel_tol": eff_rel,
        "max_abs_err": max_abs_err,
        "max_rel_err": max_rel_err,
        "worst_index": worst_idx,
        "first_fail_index": first_fail_idx,
        "fail_count": fail_count,
    }


def evaluate_mfma_envelope(
    actual: Sequence[float],
    ref: FixtureReference,
    *,
    c_in: int = 1,
    check_fp16_oracle: bool = True,
    fp16_oracle_abs_tol: float = MFMA_FP16_ORACLE_ABS_TOL,
    rms_factor: float = MFMA_RMS_FACTOR,
) -> dict[str, Any]:
    """Evaluate `mfma_fp16_input_envelope` with analytical bound & FP16 oracle."""
    n = len(ref.golden)
    if len(actual) != n:
        return {
            "proposition": MFMA_PROPOSITION_ID,
            "status": "fail",
            "reason": f"shape_mismatch: actual={len(actual)} expected={n}",
            "count": n,
        }
    if c_in not in (0, 1, 2):
        raise ValueError(f"c_in must be 0, 1, or 2; got {c_in}")

    parity_ceiling = c_in * U_FP16 + ref.inputs * U_FP32
    max_abs_vs_golden = 0.0
    max_abs_vs_fp16_no_ftz = 0.0
    max_abs_vs_fp16_ftz = 0.0
    max_bound_ratio = 0.0
    max_kern_rel = 0.0
    max_l2_cs_ratio = 0.0
    max_sqrtk_l2_ratio = 0.0
    worst_idx = 0
    first_bound_fail: int | None = None
    first_oracle_fail: int | None = None
    bound_fail_count = 0
    oracle_fail_count = 0
    all_finite = True
    se_kern = 0.0
    se_comp = 0.0

    for idx in range(n):
        got = actual[idx]
        want = ref.golden[idx]
        if not (math.isfinite(got) and math.isfinite(want)):
            all_finite = False
            if first_bound_fail is None:
                first_bound_fail = idx
            bound_fail_count += 1
            continue

        err_g = abs(got - want)
        err_no_ftz = abs(got - ref.fp16_no_ftz[idx])
        err_ftz = abs(got - ref.fp16_ftz[idx])
        s_mag = ref.s_mag[idx]
        denom = s_mag if s_mag > 0.0 else 1.0
        anal_bound = parity_ceiling * s_mag + ref.ftz_bound[idx]
        oracle_bound = fp16_oracle_abs_tol + ref.inputs * U_FP32 * s_mag

        if err_g > max_abs_vs_golden:
            max_abs_vs_golden = err_g
            worst_idx = idx
        max_abs_vs_fp16_no_ftz = max(max_abs_vs_fp16_no_ftz, err_no_ftz)
        max_abs_vs_fp16_ftz = max(max_abs_vs_fp16_ftz, err_ftz)

        kern_rel = err_g / denom
        comp_rel = abs(ref.comp_fp16_out[idx] - want) / denom
        max_kern_rel = max(max_kern_rel, kern_rel)
        se_kern += kern_rel * kern_rel
        se_comp += comp_rel * comp_rel

        b_ratio = err_g / anal_bound if anal_bound > 0.0 else (0.0 if err_g == 0.0 else math.inf)
        max_bound_ratio = max(max_bound_ratio, b_ratio)
        if ref.l2_cs_bound[idx] > 0.0:
            max_l2_cs_ratio = max(max_l2_cs_ratio, err_g / ref.l2_cs_bound[idx])
            max_sqrtk_l2_ratio = max(
                max_sqrtk_l2_ratio, err_g / ref.sqrtk_l2_bound[idx]
            )

        if err_g > anal_bound:
            if first_bound_fail is None:
                first_bound_fail = idx
            bound_fail_count += 1
        if check_fp16_oracle and err_ftz > oracle_bound:
            if first_oracle_fail is None:
                first_oracle_fail = idx
            oracle_fail_count += 1

    rms_kern = math.sqrt(se_kern / max(n, 1))
    rms_comp = math.sqrt(se_comp / max(n, 1))
    rms_pass = True if rms_comp == 0.0 else (rms_kern <= rms_factor * rms_comp)

    bound_pass = all_finite and bound_fail_count == 0 and rms_pass
    oracle_pass = all_finite and (not check_fp16_oracle or oracle_fail_count == 0)
    passed = bound_pass and oracle_pass

    if not all_finite:
        reason = "nonfinite"
    elif bound_fail_count > 0:
        reason = "analytical_bound_exceeded"
    elif not rms_pass:
        reason = "systematic_rms_exceeded"
    elif check_fp16_oracle and oracle_fail_count > 0:
        reason = "fp16_ftz_oracle_exceeded"
    else:
        reason = "ok"

    return {
        "proposition": MFMA_PROPOSITION_ID,
        "status": "pass" if passed else "fail",
        "reason": reason,
        "count": n,
        "k_dim": ref.inputs,
        "c_in": c_in,
        "all_finite": all_finite,
        "u_fp16": U_FP16,
        "u_fp32": U_FP32,
        "fp16_min_normal": FP16_MIN_NORMAL,
        "parity_ceiling_summand_rel": parity_ceiling,
        "max_abs_err_vs_golden": max_abs_vs_golden,
        "max_abs_err_vs_fp16_no_ftz": max_abs_vs_fp16_no_ftz,
        "max_abs_err_vs_fp16_ftz": max_abs_vs_fp16_ftz,
        "max_analytical_bound_ratio": max_bound_ratio,
        "max_kern_summand_rel": max_kern_rel,
        "max_l2_cs_ratio": max_l2_cs_ratio,
        "max_sqrtk_l2_ratio": max_sqrtk_l2_ratio,
        "rms_kern": rms_kern,
        "rms_comp": rms_comp,
        "rms_factor": rms_factor,
        "rms_pass": rms_pass,
        "check_fp16_oracle": check_fp16_oracle,
        "fp16_oracle_abs_tol": fp16_oracle_abs_tol,
        "worst_index": worst_idx,
        "first_bound_fail_index": first_bound_fail,
        "bound_fail_count": bound_fail_count,
        "first_oracle_fail_index": first_oracle_fail,
        "oracle_fail_count": oracle_fail_count,
    }


def evaluate_mfma_point(
    actual_value: float,
    ref: FixtureReference,
    index: int,
    *,
    c_in: int = 1,
    fp16_oracle_abs_tol: float = MFMA_FP16_ORACLE_ABS_TOL,
) -> dict[str, Any]:
    """Evaluate one recorded discrepancy index against the MFMA analytical bound & FTZ oracle."""
    if not 0 <= index < len(ref.golden):
        raise IndexError(f"index {index} out of range [0, {len(ref.golden)})")
    want = ref.golden[index]
    s_mag = ref.s_mag[index]
    ftz_b = ref.ftz_bound[index]
    parity_ceiling = c_in * U_FP16 + ref.inputs * U_FP32
    anal_bound = parity_ceiling * s_mag + ftz_b
    err_g = abs(actual_value - want)
    err_ftz = abs(actual_value - ref.fp16_ftz[index])
    oracle_bound = fp16_oracle_abs_tol + ref.inputs * U_FP32 * s_mag
    # Recorded 2026-10-03 stderr printed 6 significant digits (e.g. -0.0198101);
    # allow float text formatting rounding (<= 1e-6) on text-only discrepancy checks.
    text_oracle_tol = max(oracle_bound, 1e-6)
    passed = (
        math.isfinite(actual_value)
        and err_g <= anal_bound
        and err_ftz <= text_oracle_tol
    )
    return {
        "proposition": MFMA_PROPOSITION_ID,
        "mode": "point_replay",
        "index": index,
        "status": "pass" if passed else "fail",
        "actual": actual_value,
        "golden": want,
        "fp16_no_ftz": ref.fp16_no_ftz[index],
        "fp16_ftz": ref.fp16_ftz[index],
        "abs_err_vs_golden": err_g,
        "abs_err_vs_fp16_ftz": err_ftz,
        "s_mag": s_mag,
        "ftz_bound": ftz_b,
        "analytical_bound": anal_bound,
        "bound_margin": anal_bound - err_g,
        "bound_ratio": err_g / anal_bound if anal_bound > 0.0 else 0.0,
        "sqrtk_l2_bound": ref.sqrtk_l2_bound[index],
        "l2_cs_bound": ref.l2_cs_bound[index],
    }


def evaluate_split_propositions(
    manifest_path: Path,
    *,
    gemv_output: Sequence[float] | Path | None = None,
    mfma_output: Sequence[float] | Path | None = None,
    gemv_require_exact: bool = False,
    mfma_c_in: int = 1,
    contract_root: Path | None = None,
) -> dict[str, Any]:
    """Evaluate GEMV and MFMA as independent, non-masking propositions."""
    ref = compute_fixture_references(manifest_path, contract_root=contract_root)

    gemv_vec = (
        read_f32_vector(gemv_output)
        if isinstance(gemv_output, (str, Path))
        else gemv_output
    )
    mfma_vec = (
        read_f32_vector(mfma_output)
        if isinstance(mfma_output, (str, Path))
        else mfma_output
    )

    propositions: dict[str, Any] = {}
    if gemv_vec is not None:
        propositions[GEMV_PROPOSITION_ID] = evaluate_gemv_envelope(
            gemv_vec, ref.golden, require_exact=gemv_require_exact
        )
    if mfma_vec is not None:
        propositions[MFMA_PROPOSITION_ID] = evaluate_mfma_envelope(
            mfma_vec, ref, c_in=mfma_c_in
        )

    return {
        "schema": "epyc.exl3.split_envelope_report.v1",
        "fixture": ref.fixture_name,
        "artifact_sha256": ref.artifact_sha256,
        "codebook": ref.codebook,
        "K": ref.k_bits,
        "shape": [ref.tokens, ref.inputs, ref.outputs],
        "w_subnormal_count": ref.w_subnormal_count,
        "x_subnormal_count": ref.x_subnormal_count,
        "propositions": propositions,
    }


def seal_split_propositions(
    evidence_mod: Any,
    out_dir: Path,
    base_fields: dict[str, Any],
    manifest_path: Path,
    *,
    gemv_output_path: Path | None = None,
    mfma_output_path: Path | None = None,
    gemv_require_exact: bool = False,
    mfma_failed_reason: str | None = None,
    contract_root: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Seal independent `gemv_exact_fp32_envelope` and `mfma_fp16_input_envelope` rows."""
    gemv_arg = (
        gemv_output_path
        if gemv_output_path is not None and Path(gemv_output_path).is_file()
        else None
    )
    mfma_arg = (
        mfma_output_path
        if mfma_output_path is not None and Path(mfma_output_path).is_file()
        else None
    )
    report = evaluate_split_propositions(
        manifest_path,
        gemv_output=gemv_arg,
        mfma_output=mfma_arg,
        gemv_require_exact=gemv_require_exact,
        contract_root=contract_root,
    )
    if mfma_arg is None and mfma_failed_reason is not None:
        report["propositions"][MFMA_PROPOSITION_ID] = {
            "proposition": MFMA_PROPOSITION_ID,
            "status": "fail",
            "reason": mfma_failed_reason,
        }

    out_dir = Path(out_dir).resolve()
    eval_path = out_dir / "split-envelope-report.json"
    eval_path.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    eval_sha = evidence_mod.file_hash(eval_path)

    sealed: dict[str, dict[str, Any]] = {}
    specs = [
        (
            GEMV_PROPOSITION_ID,
            "wave64_gemv_materialized_fp32",
            "canonical_fp32_fma_oracle",
            gemv_arg,
            f"Wave64 GEMV output on {report['fixture']} satisfies {GEMV_PROPOSITION_ID} (abs={GEMV_ABS_TOL}, rel={GEMV_REL_TOL})",
        ),
        (
            MFMA_PROPOSITION_ID,
            "mfma_prefill_fp16_input_fp32_acc",
            "fp16_ftz_aware_k_scaled_oracle",
            mfma_arg,
            f"gfx90a MFMA prefill output on {report['fixture']} satisfies {MFMA_PROPOSITION_ID} (K-scaled summand + FTZ bound and FP16-FTZ oracle)",
        ),
    ]
    for prop_id, path_name, comparator, vec_path, proposition_text in specs:
        prop_result = report["propositions"].get(prop_id)
        if prop_result is None:
            continue
        reads = [dict(entry) for entry in base_fields["read_set"]]
        existing_paths = {entry["path"] for entry in reads}
        extra_files: list[tuple[str, str]] = [(str(eval_path), eval_sha)]
        if vec_path is not None:
            vec_resolved = Path(vec_path).resolve()
            extra_files.insert(
                0, (str(vec_resolved), evidence_mod.file_hash(vec_resolved))
            )
        for extra_path, extra_sha in extra_files:
            if extra_path not in existing_paths:
                reads.append({"path": extra_path, "sha256": extra_sha})
                existing_paths.add(extra_path)
        fields = dict(base_fields)
        fields.update(
            fixture=report["fixture"],
            path=path_name,
            comparator=comparator,
            decided_proposition=proposition_text,
            claim=proposition_text,
            verdict=prop_result["status"],
            read_set=reads,
            read_set_sha256=evidence_mod.digest(reads),
            identities={k: dict(v) for k, v in base_fields["identities"].items()},
        )
        fields["identities"]["artifact"] = {
            "id": report["artifact_sha256"],
            "sha256": hashlib.sha256(
                json.dumps(prop_result, sort_keys=True).encode()
            ).hexdigest(),
        }
        row = evidence_mod.write(out_dir / "native", fields)
        evidence_mod.project(row)
        sealed[prop_id] = row
    return sealed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract-root", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gemv-f32", type=Path, default=None)
    parser.add_argument("--mfma-f32", type=Path, default=None)
    parser.add_argument("--gemv-require-exact", action="store_true")
    parser.add_argument("--mfma-c-in", type=int, default=1, choices=(0, 1, 2))
    args = parser.parse_args()

    report = evaluate_split_propositions(
        args.manifest,
        gemv_output=args.gemv_f32,
        mfma_output=args.mfma_f32,
        gemv_require_exact=args.gemv_require_exact,
        mfma_c_in=args.mfma_c_in,
        contract_root=args.contract_root,
    )
    print(json.dumps(report, sort_keys=True, indent=2))
    statuses = [p["status"] for p in report["propositions"].values()]
    raise SystemExit(0 if statuses and all(s == "pass" for s in statuses) else 1)


if __name__ == "__main__":
    main()
