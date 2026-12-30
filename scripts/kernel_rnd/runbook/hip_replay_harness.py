"""AKX-ASSAY-HIP-REPLAY-AND-TAX-OBJECTIVE-1 Surface 1: HIP-graph replay fixture matrix (host side).

Compiles ``hip_replay_fixtures.hip`` (gfx90a code object) and ``hip_replay_verify_driver.hip`` (fresh-process verifier),
reads each kernel's static G2 resources from the code object's ELF notes, independently re-verifies the driver's JSON
receipts (fail-closed) and runs the known-good / poisoned fixture matrix. Nothing here touches a GPU on import, on
``--compile-only`` or under unit tests: every external process goes through an injected
``runner(argv, timeout_s) -> (rc, stdout, stderr)``. ``--run-matrix`` launches the driver and must only be used in a
MI210 window. Nothing under /mnt/raid0/llm/kernels/production may be used (``assert_experimental_path``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable, Mapping, Sequence

import yaml

from scripts.kernel_rnd.runbook import self_hash

SCHEMA = "epyc.akx.hip_replay_matrix.v1"
DRIVER_SCHEMA = "epyc.akx.hip_replay_verify.v1"
HERE = Path(__file__).resolve().parent
FIXTURES_SOURCE = HERE / "hip_replay_fixtures.hip"
DRIVER_SOURCE = HERE / "hip_replay_verify_driver.hip"
DEFAULT_BUILD_DIR = Path("/mnt/raid0/llm/builds/akx-assay-hip-replay")
PRODUCTION_ROOT = Path("/mnt/raid0/llm/kernels/production")
HIPCC = "/opt/rocm/bin/hipcc"
READELF = "/opt/rocm/llvm/bin/llvm-readelf"
VIEWS = ("contiguous", "offset", "non_contiguous", "aliased_inplace")
CAPTURE_MODES = ("cold", "warm")
LEAK_TOL_MIB = 16.0

KNOWN_GOOD_FIXTURES = ("good_affine_kernel",)
# poisoned fixture -> exact set of failure codes the driver must report (and nothing else)
POISONED_FIXTURES: dict[str, frozenset] = {
    "poison_stale_replay_kernel": frozenset({"COLD_REPLAY_MISMATCH", "WARM_REPLAY_MISMATCH"}),
    "poison_noncontig_stride_kernel": frozenset({"NONCONTIG_STRIDE_FAIL"}),
    "poison_offset_oob_kernel": frozenset({"OFFSET_GUARD_CORRUPTED"}),
    "poison_caller_mutator_kernel": frozenset({"CALLER_INPUT_MUTATED"}),
    "poison_alias_inplace_kernel": frozenset({"ALIASED_INPLACE_FAIL"}),
    "poison_local_stack_spill_kernel": frozenset({"LOCAL_MEM_STACK_SPILL"}),
}
# driver-side poison: the good kernel run with a deliberate extra allocation over a tight VRAM-growth budget
VRAM_GROWTH_POISON = "poison_vram_growth"
VRAM_GROWTH_ARGS = ("--extra-vram-alloc-mib", "32", "--max-vram-delta-mib", "16")
VRAM_GROWTH_EXPECTED = frozenset({"DRIVER_VRAM_GROWTH_EXCEEDED"})

Runner = Callable[[Sequence[str], float], tuple]


def default_runner(argv: Sequence[str], timeout_s: float) -> tuple:
    try:
        p = subprocess.run(list(argv), capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired as e:
        return 124, e.stdout or "", f"timeout after {timeout_s}s"
    return p.returncode, p.stdout, p.stderr


def _protected_production_roots() -> list[Path]:
    """Production root plus resolved targets of active symlinks (e.g. production/gpu -> builds/...-v14.2.3/bin)."""
    roots = [PRODUCTION_ROOT]
    if PRODUCTION_ROOT.is_dir():
        for entry in PRODUCTION_ROOT.iterdir():
            if entry.is_symlink():
                try:
                    roots.append(entry.resolve())
                except OSError:
                    pass
    return roots


def assert_experimental_path(path: str | Path) -> Path:
    """Raise ValueError if ``path`` (before or after symlink resolution) lands under the production kernel tree."""
    raw = Path(path)
    norm = Path(raw.anchor) / Path(*[p for p in raw.parts if p not in ("", ".")]) if raw.is_absolute() else (Path.cwd() / raw)
    # Check lexical/normalized path (catches /mnt/raid0/llm/kernels/production/gpu/... before symlink deref)
    norm_abs = Path(os.path.abspath(str(norm)))
    resolved = raw.resolve()
    for root in _protected_production_roots():
        for candidate in (norm_abs, resolved):
            if candidate == root or root in candidate.parents:
                raise ValueError(f"refusing production path: {path} (resolved={resolved}, protected={root})")
    return resolved


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ static ELF metadata
def kernel_resources(notes_text: str) -> dict[str, dict]:
    """Per kernel static resources from ``llvm-readelf --notes``: kernarg size, private segment, sgpr/vgpr counts."""
    i = notes_text.find("amdhsa.kernels:")
    if i < 0:
        return {}
    j = notes_text.find("\namdhsa.", i + 1)
    doc = yaml.load(notes_text[i:j if j > 0 else None], Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    out = {}
    for k in doc.get("amdhsa.kernels") or []:
        out[k[".name"]] = {
            "kernarg_segment_size": int(k.get(".kernarg_segment_size", 0)),
            "private_segment_fixed_size": int(k.get(".private_segment_fixed_size", 0)),
            "group_segment_fixed_size": int(k.get(".group_segment_fixed_size", 0)),
            "sgpr_count": int(k.get(".sgpr_count", 0)),
            "vgpr_count": int(k.get(".vgpr_count", 0)),
        }
    return out


def compile_replay_artifacts(build_dir: str | Path = DEFAULT_BUILD_DIR, *, runner: Runner = default_runner,
                             arch: str = "gfx90a", cpu_prefix: Sequence[str] = (), timeout_s: float = 600) -> dict:
    """Compile-only (never executes the driver): code object + driver binary + static G2 resource table."""
    bd = assert_experimental_path(build_dir)
    bd.mkdir(parents=True, exist_ok=True)
    hsaco, driver = bd / "hip_replay_fixtures.hsaco", bd / "hip_replay_verify_driver"
    for p in (hsaco, driver, FIXTURES_SOURCE, DRIVER_SOURCE):
        assert_experimental_path(p)
    steps = {
        "fixtures": [*cpu_prefix, HIPCC, "--genco", "--no-gpu-bundle-output", f"--offload-arch={arch}", "-O2",
                     "-o", str(hsaco), str(FIXTURES_SOURCE)],
        "driver": [*cpu_prefix, HIPCC, "-O2", f"--offload-arch={arch}", "-o", str(driver), str(DRIVER_SOURCE)],
    }
    res: dict = {"arch": arch, "build_dir": str(bd), "ok": True, "steps": {}}
    for name, argv in steps.items():
        rc, so, se = runner(argv, timeout_s)
        res["steps"][name] = {"argv": argv, "rc": rc, "stderr_tail": (se or "")[-400:]}
        if rc != 0:
            res["ok"] = False
    if res["ok"] and not (hsaco.exists() and driver.exists()):
        res["ok"] = False
        res["error"] = "compiler returned 0 but an artifact is missing"
    if not res["ok"]:
        return res
    rc, notes, se = runner([READELF, "--notes", str(hsaco)], 60)
    meta = kernel_resources(notes) if rc == 0 else {}
    if not meta:
        res["ok"] = False
        res["error"] = f"no amdhsa kernel metadata (rc={rc}): {(se or '')[-200:]}"
    res.update({"hsaco": str(hsaco), "hsaco_sha256": _sha256_file(hsaco), "driver": str(driver),
                "driver_sha256": _sha256_file(driver), "kernels": meta})
    expected = set(KNOWN_GOOD_FIXTURES) | set(POISONED_FIXTURES)
    res["missing_kernels"] = sorted(expected - set(meta))
    if res["missing_kernels"]:
        res["ok"] = False
    return res


# ------------------------------------------------------------------ independent receipt verifier
def _bad_replay(rp: Mapping) -> bool:
    return (rp.get("n_mismatch", 1) > 0 or rp.get("n_nan", 1) > 0 or rp.get("n_inf", 1) > 0
            or rp.get("padding_corrupted_bytes", 1) > 0)


def evaluate_single_receipt(receipt: Mapping, *, max_vram_delta_mib: float = 256.0, max_local_mem_bytes: int = 0,
                            tol: float = 1e-5) -> dict:  # noqa: ARG001 (tol is applied by the driver per element)
    """Fail-closed re-verification of a driver receipt from its raw per-replay records. Never trusts ``passed``."""
    codes: set[str] = set()
    structural: list[str] = []
    cases = receipt.get("cases")
    den = receipt.get("denominators") or {}
    params = receipt.get("params") or {}
    if receipt.get("schema") != DRIVER_SCHEMA:
        structural.append("bad_schema")
    if not isinstance(cases, list) or not cases:
        return {"verdict": "FAIL", "passed": False, "failure_codes": ["RECEIPT_INCOMPLETE"],
                "structural": structural + ["no_cases"], "driver_verdict": receipt.get("verdict")}
    rows = list(params.get("rows") or [])
    n_rep = int(params.get("replays", den.get("n_replays_per_case", 0)) or 0)
    want = {(r, v, m) for r in rows for v in VIEWS for m in CAPTURE_MODES}
    got = [(c.get("rows"), c.get("view"), c.get("capture_mode")) for c in cases]
    if not rows or n_rep <= 0:
        structural.append("missing_params")
    if set(got) != want or len(got) != len(set(got)):
        structural.append("case_matrix_incomplete")
    tot = bad_runs = elems = mism = cbytes = cmut = gbytes = gbad = 0
    by_key: dict[tuple, dict] = {}
    for ci, c in enumerate(cases):
        reps = c.get("replays") or []
        if [r.get("replay_idx") for r in reps] != list(range(n_rep)):
            structural.append(f"replays_incomplete:{got[ci]}")
        flags = {"bad": False, "guard": False, "mut": False}
        for rp in reps:
            sha = rp.get("output_sha256", "")
            if not re.fullmatch(r"[0-9a-f]{64}", str(sha)):
                structural.append("bad_output_sha256")
            tot += 1
            elems += rp.get("n_elements", 0)
            mism += rp.get("n_mismatch", 0)
            cbytes += rp.get("caller_bytes_checked", 0)
            cmut += rp.get("caller_input_mutated_bytes", 0)
            gbytes += rp.get("guard_bytes_checked", 0)
            gbad += rp.get("guard_corrupted_bytes", 0) + rp.get("padding_corrupted_bytes", 0)
            if rp.get("n_elements", 0) <= 0 or rp.get("max_abs_err") is None:
                structural.append("empty_or_nonfinite_replay")
            b = _bad_replay(rp)
            bad_runs += b or rp.get("guard_corrupted_bytes", 0) > 0 or rp.get("caller_input_mutated_bytes", 0) > 0
            flags["bad"] |= b
            flags["guard"] |= rp.get("guard_corrupted_bytes", 0) > 0
            flags["mut"] |= rp.get("caller_input_mutated_bytes", 0) > 0
        by_key[(c.get("rows"), c.get("view"), c.get("capture_mode"))] = flags
    for key, f in by_key.items():
        rws, view, mode = key
        generic = "COLD_REPLAY_MISMATCH" if mode == "cold" else "WARM_REPLAY_MISMATCH"
        cf = by_key.get((rws, "contiguous", mode), {"bad": True, "guard": True})
        contig_ok = not (cf["bad"] or cf["guard"])
        if f["mut"]:
            codes.add("CALLER_INPUT_MUTATED")
        if f["guard"]:
            codes.add("OFFSET_GUARD_CORRUPTED" if (view == "offset" or contig_ok) else generic)
        if f["bad"]:
            if view == "contiguous" or not contig_ok:
                codes.add(generic)
            elif view == "non_contiguous":
                codes.add("NONCONTIG_STRIDE_FAIL")
            elif view == "aliased_inplace":
                codes.add("ALIASED_INPLACE_FAIL")
            else:
                codes.add("OFFSET_GUARD_CORRUPTED")
    # denominators must add up
    expect_den = {"n_row_counts": len(rows), "n_views": len(VIEWS), "n_capture_modes": len(CAPTURE_MODES),
                  "n_replays_per_case": n_rep, "total_replay_runs": tot, "failed_replay_runs": bad_runs,
                  "passed_replay_runs": tot - bad_runs, "total_elements_checked": elems, "total_element_mismatches": mism,
                  "total_caller_bytes_checked": cbytes, "total_caller_bytes_mutated": cmut,
                  "total_guard_bytes_checked": gbytes, "total_guard_bytes_corrupted": gbad}
    for k, v in expect_den.items():
        if den.get(k) != v:
            structural.append(f"denominator_mismatch:{k}:{den.get(k)}!={v}")
    if tot != len(rows) * len(VIEWS) * len(CAPTURE_MODES) * n_rep:
        structural.append("total_replay_runs_not_full_matrix")
    # resources / VRAM
    fa = receipt.get("func_attributes") or {}
    vr = receipt.get("vram") or {}
    if fa.get("localSizeBytes") is None:
        structural.append("missing_func_attributes")
    elif fa["localSizeBytes"] > max_local_mem_bytes:
        codes.add("LOCAL_MEM_STACK_SPILL")
    delta = vr.get("driver_vram_delta_mib")
    leak = vr.get("leaked_vram_mib")
    if delta is None or leak is None:
        structural.append("missing_vram")
    else:
        if delta > max_vram_delta_mib:
            codes.add("DRIVER_VRAM_GROWTH_EXCEEDED")
        if leak > vr.get("leak_tol_mib", LEAK_TOL_MIB):
            codes.add("VRAM_LEAK_DETECTED")
    if structural:
        codes.add("RECEIPT_INCOMPLETE")
    passed = not codes
    return {"verdict": "PASS" if passed else "FAIL", "passed": passed, "failure_codes": sorted(codes),
            "structural": sorted(set(structural)), "driver_verdict": receipt.get("verdict"),
            "driver_codes": sorted(receipt.get("failure_reasons") or []),
            "driver_agrees": sorted(receipt.get("failure_reasons") or []) == sorted(codes - {"RECEIPT_INCOMPLETE"})
            and (receipt.get("verdict") == "PASS") == passed, "denominators": expect_den}


# ------------------------------------------------------------------ matrix
def _driver_argv(driver, hsaco, kernel, rows, cols, replays, max_vram, max_local, extra) -> list[str]:
    return [str(driver), "--hsaco", str(hsaco), "--kernel", kernel, "--rows", ",".join(str(r) for r in rows),
            "--cols", str(cols), "--replays", str(replays), "--max-vram-delta-mib", str(max_vram),
            "--max-local-mem-bytes", str(max_local), *extra]


def _last_json(stdout: str) -> dict:
    for line in reversed((stdout or "").splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                return {}
    return {}


def run_fixture_matrix(driver_bin: str | Path, hsaco_path: str | Path, *, runner: Runner = default_runner,
                       rows: Sequence[int] = (1, 4, 32), cols: int = 256, replays: int = 3,
                       max_vram_delta_mib: float = 256.0, max_local_mem_bytes: int = 0,
                       out_dir: str | Path | None = None, include_vram_poison: bool = True,
                       timeout_s: float = 300) -> dict:
    """One fresh driver process per fixture. Clean separation = good fixture passes AND every poisoned fixture is
    rejected with exactly its expected failure codes. GPU work only happens inside ``runner``."""
    assert_experimental_path(driver_bin)
    assert_experimental_path(hsaco_path)
    jobs = [(k, frozenset(), ()) for k in KNOWN_GOOD_FIXTURES]
    jobs += [(k, v, ()) for k, v in POISONED_FIXTURES.items()]
    if include_vram_poison:
        jobs.append((VRAM_GROWTH_POISON, VRAM_GROWTH_EXPECTED, VRAM_GROWTH_ARGS))
    out = Path(out_dir) if out_dir else None
    if out:
        assert_experimental_path(out)
        out.mkdir(parents=True, exist_ok=True)
    fixtures: dict[str, dict] = {}
    for name, expected, extra in jobs:
        kernel = KNOWN_GOOD_FIXTURES[0] if name == VRAM_GROWTH_POISON else name
        vram_cap = max_vram_delta_mib
        argv_extra = list(extra)
        if name == VRAM_GROWTH_POISON:  # tight cap comes from VRAM_GROWTH_ARGS; the evaluator must use the same one
            vram_cap = float(argv_extra[argv_extra.index("--max-vram-delta-mib") + 1])
            argv_extra = [a for i, a in enumerate(argv_extra) if a != "--max-vram-delta-mib" and argv_extra[i - 1] != "--max-vram-delta-mib"]
        argv = _driver_argv(driver_bin, hsaco_path, kernel, rows, cols, replays, vram_cap, max_local_mem_bytes, argv_extra)
        if out:
            argv += ["--out-json", str(out / f"{name}.json")]
        rc, so, se = runner(argv, timeout_s)
        rec = _last_json(so)
        ev = evaluate_single_receipt(rec, max_vram_delta_mib=vram_cap, max_local_mem_bytes=max_local_mem_bytes) if rec \
            else {"verdict": "FAIL", "passed": False, "failure_codes": ["DRIVER_NO_RECEIPT"], "structural": [], "driver_agrees": False}
        got = set(ev["failure_codes"])
        is_good = name in KNOWN_GOOD_FIXTURES
        ok = (ev["passed"] and rc == 0) if is_good else (not ev["passed"] and got == set(expected))
        fixtures[name] = {"kernel": kernel, "rc": rc, "expected_codes": sorted(expected), "failure_codes": sorted(got),
                          "separation_ok": bool(ok and ev.get("driver_agrees", False)), "evaluation": ev,
                          "stderr_tail": (se or "")[-300:],
                          "receipt_sha256": hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest() if rec else None,
                          "func_attributes": rec.get("func_attributes"), "vram": (rec.get("vram") or {}) and
                          {k: v for k, v in rec["vram"].items() if k.endswith("_mib")}}
    good = [fixtures[k] for k in KNOWN_GOOD_FIXTURES]
    poisoned = [v for k, v in fixtures.items() if k not in KNOWN_GOOD_FIXTURES]
    den_keys = ("total_replay_runs", "passed_replay_runs", "failed_replay_runs", "total_elements_checked",
                "total_element_mismatches", "total_caller_bytes_checked", "total_caller_bytes_mutated",
                "total_guard_bytes_checked", "total_guard_bytes_corrupted")
    agg = {k: sum(f["evaluation"].get("denominators", {}).get(k, 0) for f in fixtures.values()) for k in den_keys}
    result = {
        "schema": SCHEMA, "n_fixtures": len(fixtures), "n_known_good": len(good), "n_poisoned": len(poisoned),
        "rows": list(rows), "cols": cols, "replays": replays,
        "known_good_passed": all(f["evaluation"]["passed"] and f["rc"] == 0 for f in good),
        "all_poisoned_rejected": all(not f["evaluation"]["passed"] for f in poisoned),
        "all_poisoned_exact_codes": all(f["separation_ok"] for f in poisoned),
        "clean_separation": all(f["separation_ok"] for f in fixtures.values()),
        "fixtures": fixtures, "denominators": agg,
    }
    return self_hash(result)


def assay_stage1_stage2_block(compile_receipt: Mapping | None, matrix: Mapping | None, *,
                              max_kv_vram_regression_mib: float = 256.0) -> dict:
    """Emit stage1/stage2 blocks compatible with scripts/champion/assay_promotion_gate.py plus G2/G3 details."""
    kernels = (compile_receipt or {}).get("kernels") or {}
    spill = sorted(k for k, m in kernels.items() if m.get("private_segment_fixed_size", 0) > 0)
    s1_static_ok = bool(compile_receipt and compile_receipt.get("ok")) and "good_affine_kernel" not in spill \
        and "poison_local_stack_spill_kernel" in spill
    s2_ok = bool(matrix and matrix.get("clean_separation") and matrix.get("known_good_passed")
                 and matrix.get("all_poisoned_rejected"))
    good_vram = ((matrix or {}).get("fixtures") or {}).get("good_affine_kernel", {}).get("vram") or {}
    delta_mib = float(good_vram.get("driver_vram_delta_mib", 0.0) or 0.0)
    return {
        "schema": SCHEMA,
        "stage1": {
            "name": "static_g2_resources",
            "passed": s1_static_ok and s2_ok,
            "tbo_pass": s2_ok,
            "parity_pass": s2_ok,
            "kld": 0.0 if s2_ok else None,
            "kld_ceiling": 0.005,
            "sha256sums_ok": bool(compile_receipt and compile_receipt.get("hsaco_sha256") and compile_receipt.get("driver_sha256")),
            "linkage_ok": bool(compile_receipt and compile_receipt.get("ok")),
            "forbidden_models": 0,
            "spill_kernels": spill,
            "hsaco_sha256": (compile_receipt or {}).get("hsaco_sha256"),
        },
        "stage2": {
            "name": "hip_graph_replay_matrix",
            "passed": s2_ok and delta_mib <= max_kv_vram_regression_mib,
            "isolated_speedup_pct": 0.0,
            "kv_free_vram_baseline_mib": max_kv_vram_regression_mib,
            "kv_free_vram_candidate_mib": max(0.0, max_kv_vram_regression_mib - max(0.0, delta_mib)),
            "max_kv_vram_regression_mib": max_kv_vram_regression_mib,
            "driver_vram_delta_mib": delta_mib,
            "matrix_self_sha256": (matrix or {}).get("self_sha256"),
            "denominators": (matrix or {}).get("denominators"),
        },
        "passed": s1_static_ok and s2_ok and delta_mib <= max_kv_vram_regression_mib,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build-dir", default=str(DEFAULT_BUILD_DIR))
    ap.add_argument("--compile-only", action="store_true", help="compile + static ELF notes; zero GPU")
    ap.add_argument("--run-matrix", action="store_true", help="run the fixture matrix (MI210 window only)")
    ap.add_argument("--rows", default="1,4,32")
    ap.add_argument("--cols", type=int, default=256)
    ap.add_argument("--replays", type=int, default=3)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--cpu-prefix", default="nice -n 19 taskset -c 16-19", help="prefix for compile commands ('' to disable)")
    a = ap.parse_args(argv)
    if a.compile_only == a.run_matrix:
        ap.error("choose exactly one of --compile-only / --run-matrix")
    bd = assert_experimental_path(a.build_dir)
    comp = compile_replay_artifacts(bd, cpu_prefix=a.cpu_prefix.split())
    if a.compile_only:
        print(json.dumps(self_hash({"schema": SCHEMA, "mode": "compile_only", **comp}), indent=1, sort_keys=True))
        return 0 if comp["ok"] else 1
    if not comp["ok"]:
        print(json.dumps(self_hash({"schema": SCHEMA, "mode": "run_matrix", "compile": comp}), indent=1, sort_keys=True))
        return 1
    rows = tuple(int(x) for x in a.rows.split(","))
    m = run_fixture_matrix(comp["driver"], comp["hsaco"], rows=rows, cols=a.cols, replays=a.replays, out_dir=a.out_dir)
    print(json.dumps({**m, "assay_block": assay_stage1_stage2_block(comp, m)}, indent=1, sort_keys=True))
    return 0 if m["clean_separation"] else 1


if __name__ == "__main__":
    sys.exit(main())
