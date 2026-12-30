"""CPU-only tests for AKX-ASSAY-HIP-REPLAY-AND-TAX-OBJECTIVE-1 (HIP replay harness + Assay tax objective).

No GPU / HIP runtime is ever touched: the driver is replaced by a deterministic fake ``runner`` and the hsaco is only
inspected statically with llvm-readelf.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import pytest

from scripts.kernel_rnd.runbook import gap_budget as gb
from scripts.kernel_rnd.runbook import hip_replay_harness as hh
from scripts.kernel_rnd.runbook import self_hash

BUILD = Path("/mnt/raid0/llm/builds/akx-assay-hip-replay")
HSACO = BUILD / "hip_replay_fixtures.hsaco"
ROWS = (1, 4, 32)
REPLAYS = 3
N_RUNS = len(ROWS) * len(hh.VIEWS) * len(hh.CAPTURE_MODES) * REPLAYS  # 72


# ------------------------------------------------------------------ fake driver
def _finalize(rc: dict) -> dict:
    """Recompute denominators from the raw per-replay records (as an honest driver would)."""
    tot = bad = elems = mism = cb = cm = gb_ = gc = 0
    for c in rc["cases"]:
        for r in c["replays"]:
            tot += 1
            elems += r["n_elements"]
            mism += r["n_mismatch"]
            cb += r["caller_bytes_checked"]
            cm += r["caller_input_mutated_bytes"]
            gb_ += r["guard_bytes_checked"]
            gc += r["guard_corrupted_bytes"] + r["padding_corrupted_bytes"]
            bad += hh._bad_replay(r) or r["guard_corrupted_bytes"] > 0 or r["caller_input_mutated_bytes"] > 0
    rc["denominators"] = {
        "n_row_counts": len(rc["params"]["rows"]), "n_views": len(hh.VIEWS), "n_capture_modes": len(hh.CAPTURE_MODES),
        "n_replays_per_case": rc["params"]["replays"], "total_replay_runs": tot, "failed_replay_runs": bad,
        "passed_replay_runs": tot - bad, "total_elements_checked": elems, "total_element_mismatches": mism,
        "total_caller_bytes_checked": cb, "total_caller_bytes_mutated": cm,
        "total_guard_bytes_checked": gb_, "total_guard_bytes_corrupted": gc}
    return rc


def make_receipt(*, rows=ROWS, replays=REPLAYS, mutate=None, local=0, delta=2.0, leak=0.0, codes=(), verdict=None):
    cases = []
    for r in rows:
        for v in hh.VIEWS:
            for m in hh.CAPTURE_MODES:
                reps = []
                for i in range(replays):
                    rp = {"replay_idx": i, "output_sha256": hashlib.sha256(f"{r}{v}{m}{i}".encode()).hexdigest(),
                          "n_elements": 256 * r, "n_mismatch": 0, "n_nan": 0, "n_inf": 0, "max_abs_err": 0.0,
                          "padding_corrupted_bytes": 0, "caller_bytes_checked": 1024, "caller_input_mutated_bytes": 0,
                          "guard_bytes_checked": 64, "guard_corrupted_bytes": 0}
                    if mutate:
                        mutate(rp, r, v, m, i)
                    reps.append(rp)
                cases.append({"rows": r, "view": v, "capture_mode": m, "replays": reps})
    rc = {"schema": hh.DRIVER_SCHEMA, "params": {"rows": list(rows), "replays": replays}, "cases": cases,
          "func_attributes": {"localSizeBytes": local},
          "vram": {"driver_vram_delta_mib": delta, "leaked_vram_mib": leak, "leak_tol_mib": 16.0},
          "failure_reasons": sorted(codes), "verdict": verdict or ("FAIL" if codes else "PASS")}
    return _finalize(rc)


def _mut_for(kernel):
    def stale(rp, r, v, m, i):
        rp["n_mismatch"] = 1

    def noncontig(rp, r, v, m, i):
        if v == "non_contiguous":
            rp["n_mismatch"] = 1

    def offset(rp, r, v, m, i):
        if v == "offset":
            rp["guard_corrupted_bytes"] = 4

    def mutator(rp, r, v, m, i):
        if v == "contiguous":
            rp["caller_input_mutated_bytes"] = 4

    def alias(rp, r, v, m, i):
        if v == "aliased_inplace":
            rp["n_mismatch"] = 1

    return {"poison_stale_replay_kernel": stale, "poison_noncontig_stride_kernel": noncontig,
            "poison_offset_oob_kernel": offset, "poison_caller_mutator_kernel": mutator,
            "poison_alias_inplace_kernel": alias}.get(kernel)


def fake_driver_output(argv) -> str:
    kernel = argv[argv.index("--kernel") + 1]
    rows = tuple(int(x) for x in argv[argv.index("--rows") + 1].split(","))
    replays = int(argv[argv.index("--replays") + 1])
    extra = float(argv[argv.index("--extra-vram-alloc-mib") + 1]) if "--extra-vram-alloc-mib" in argv else 0.0
    cap = float(argv[argv.index("--max-vram-delta-mib") + 1])
    codes = set(hh.POISONED_FIXTURES.get(kernel, ()))
    if extra and 2.0 + extra > cap:
        codes.add("DRIVER_VRAM_GROWTH_EXCEEDED")
    rc = make_receipt(rows=rows, replays=replays, mutate=_mut_for(kernel), local=4096 if "spill" in kernel else 0,
                      delta=2.0 + extra, codes=codes)
    return "banner\n" + json.dumps(rc) + "\n"


def good_runner(argv, timeout_s):
    return 0, fake_driver_output(argv), ""


def run_matrix(runner=good_runner, **kw):
    return hh.run_fixture_matrix(BUILD / "hip_replay_verify_driver", HSACO, runner=runner, **kw)


# ------------------------------------------------------------------ Surface 1
def test_assert_experimental_path_blocks_production(tmp_path):
    for bad in ("/mnt/raid0/llm/kernels/production", "/mnt/raid0/llm/kernels/production/nonexistent/llama-server"):
        with pytest.raises(ValueError):
            hh.assert_experimental_path(bad)
    link = tmp_path / "link"
    link.symlink_to("/mnt/raid0/llm/kernels/production")
    with pytest.raises(ValueError):
        hh.assert_experimental_path(link)
    with pytest.raises(ValueError):
        hh.assert_experimental_path(link / "llama-server")
    ok = hh.assert_experimental_path("/mnt/raid0/llm/builds/akx-assay-hip-replay/x.hsaco")
    assert str(ok).endswith("akx-assay-hip-replay/x.hsaco")
    with pytest.raises(ValueError):
        hh.run_fixture_matrix("/mnt/raid0/llm/kernels/production/d", HSACO, runner=good_runner)


def test_assert_experimental_path_blocks_production_gpu_symlink_dir():
    with pytest.raises(ValueError):
        hh.assert_experimental_path("/mnt/raid0/llm/kernels/production/gpu/llama-server")
    prod_gpu = Path("/mnt/raid0/llm/kernels/production/gpu")
    if prod_gpu.is_symlink():
        with pytest.raises(ValueError):
            hh.assert_experimental_path(prod_gpu.resolve() / "llama-server")


def test_compiled_gfx90a_hsaco_static_elf_metadata():
    if not HSACO.exists() or not os.path.exists(hh.READELF):
        pytest.skip("hsaco or llvm-readelf not available")
    p = subprocess.run([hh.READELF, "--notes", str(HSACO)], capture_output=True, text=True, timeout=60, check=False)
    assert p.returncode == 0
    meta = hh.kernel_resources(p.stdout)
    expected = set(hh.KNOWN_GOOD_FIXTURES) | set(hh.POISONED_FIXTURES)
    assert len(expected) == 7
    assert expected <= set(meta)
    assert meta["good_affine_kernel"]["private_segment_fixed_size"] == 0
    assert meta["poison_local_stack_spill_kernel"]["private_segment_fixed_size"] >= 4096


def test_kernel_resources_parser_unit():
    assert hh.kernel_resources("nothing here") == {}
    notes = ("amdhsa.kernels:\n  - .name: k\n    .private_segment_fixed_size: 8\n    .sgpr_count: 10\n"
             "    .vgpr_count: 4\n    .kernarg_segment_size: 16\n    .group_segment_fixed_size: 0\namdhsa.version:\n  - 1\n")
    assert hh.kernel_resources(notes)["k"] == {"kernarg_segment_size": 16, "private_segment_fixed_size": 8,
                                               "group_segment_fixed_size": 0, "sgpr_count": 10, "vgpr_count": 4}


def test_evaluate_single_receipt_known_good_and_tampering():
    rc = make_receipt()
    assert len({r["output_sha256"] for c in rc["cases"] for r in c["replays"]}) == N_RUNS == 72
    ev = hh.evaluate_single_receipt(rc)
    assert ev["verdict"] == "PASS" and ev["passed"] and ev["driver_agrees"] is True
    assert ev["failure_codes"] == [] and ev["structural"] == []
    d = ev["denominators"]
    assert d["total_replay_runs"] == 72 and d["passed_replay_runs"] == 72 and d["failed_replay_runs"] == 0
    assert d["total_elements_checked"] == 256 * sum(ROWS) * len(hh.VIEWS) * len(hh.CAPTURE_MODES) * REPLAYS
    assert d["total_caller_bytes_checked"] == 1024 * 72 and d["total_guard_bytes_checked"] == 64 * 72

    def incomplete(r, marker):
        assert not r["passed"] and "RECEIPT_INCOMPLETE" in r["failure_codes"]
        assert any(marker in s for s in r["structural"]), r["structural"]

    bad = copy.deepcopy(rc)
    bad["schema"] = "nope"
    incomplete(hh.evaluate_single_receipt(bad), "bad_schema")

    bad = copy.deepcopy(rc)
    del bad["cases"][5]
    incomplete(hh.evaluate_single_receipt(bad), "case_matrix_incomplete")

    bad = copy.deepcopy(rc)
    bad["cases"].append(copy.deepcopy(bad["cases"][0]))
    incomplete(hh.evaluate_single_receipt(bad), "case_matrix_incomplete")

    bad = copy.deepcopy(rc)
    bad["cases"][0]["replays"].pop()
    incomplete(hh.evaluate_single_receipt(bad), "replays_incomplete")

    for sha in ("zz" * 32, "AB" * 32, "ab" * 31, ""):
        bad = copy.deepcopy(rc)
        bad["cases"][0]["replays"][0]["output_sha256"] = sha
        incomplete(hh.evaluate_single_receipt(bad), "bad_output_sha256")

    bad = copy.deepcopy(rc)
    bad["denominators"]["passed_replay_runs"] = 71
    incomplete(hh.evaluate_single_receipt(bad), "denominator_mismatch:passed_replay_runs")

    bad = copy.deepcopy(rc)
    bad["cases"] = []
    r = hh.evaluate_single_receipt(bad)
    assert not r["passed"] and r["failure_codes"] == ["RECEIPT_INCOMPLETE"]
    r = hh.evaluate_single_receipt({})
    assert not r["passed"] and r["failure_codes"] == ["RECEIPT_INCOMPLETE"]

    # missing resource / vram sections
    bad = copy.deepcopy(rc)
    bad["func_attributes"] = {}
    incomplete(hh.evaluate_single_receipt(bad), "missing_func_attributes")
    bad = copy.deepcopy(rc)
    bad["vram"] = {}
    incomplete(hh.evaluate_single_receipt(bad), "missing_vram")


@pytest.mark.parametrize("label,kw,code", [
    ("n_mismatch", {"mutate": lambda rp, r, v, m, i: rp.update(n_mismatch=1) if (r, v, m, i) == (1, "contiguous", "cold", 0) else None},
     "COLD_REPLAY_MISMATCH"),
    ("caller_mutated", {"mutate": lambda rp, r, v, m, i: rp.update(caller_input_mutated_bytes=4) if (r, v, m, i) == (4, "contiguous", "warm", 1) else None},
     "CALLER_INPUT_MUTATED"),
    ("local_mem", {"local": 4096}, "LOCAL_MEM_STACK_SPILL"),
    ("vram_delta", {"delta": 300.0}, "DRIVER_VRAM_GROWTH_EXCEEDED"),
    ("vram_leak", {"leak": 32.0}, "VRAM_LEAK_DETECTED"),
])
def test_evaluate_single_receipt_rejects_lying_driver(label, kw, code):
    liar = make_receipt(codes=(), verdict="PASS", **kw)  # honest denominators, but driver claims PASS
    ev = hh.evaluate_single_receipt(liar)
    assert ev["passed"] is False and ev["verdict"] == "FAIL"
    assert ev["driver_agrees"] is False and ev["driver_verdict"] == "PASS"
    assert ev["failure_codes"] == [code], (label, ev["failure_codes"], ev["structural"])
    assert ev["structural"] == []


def test_run_fixture_matrix_clean_separation_all_poisoned_classes(tmp_path):
    calls = []

    def runner(argv, t):
        calls.append(list(argv))
        return good_runner(argv, t)

    m = run_matrix(runner=runner)
    assert len(calls) == 8
    assert all(a[0].endswith("hip_replay_verify_driver") for a in calls)
    assert m["schema"] == hh.SCHEMA and m["n_fixtures"] == 8 and m["n_known_good"] == 1 and m["n_poisoned"] == 7
    assert m["clean_separation"] is True and m["known_good_passed"] is True
    assert m["all_poisoned_rejected"] is True and m["all_poisoned_exact_codes"] is True
    fx = m["fixtures"]
    assert set(fx) == {"good_affine_kernel", *hh.POISONED_FIXTURES, hh.VRAM_GROWTH_POISON}
    assert fx["good_affine_kernel"]["failure_codes"] == [] and fx["good_affine_kernel"]["evaluation"]["passed"]
    for name, codes in hh.POISONED_FIXTURES.items():
        assert fx[name]["failure_codes"] == sorted(codes), name
        assert fx[name]["expected_codes"] == sorted(codes)
        assert fx[name]["separation_ok"] is True and fx[name]["evaluation"]["driver_agrees"] is True
        assert fx[name]["evaluation"]["structural"] == []
    assert fx[hh.VRAM_GROWTH_POISON]["failure_codes"] == ["DRIVER_VRAM_GROWTH_EXCEEDED"]
    assert fx[hh.VRAM_GROWTH_POISON]["kernel"] == "good_affine_kernel"
    vg = calls[-1]
    assert vg[vg.index("--extra-vram-alloc-mib") + 1] == "32" and vg[vg.index("--max-vram-delta-mib") + 1] == "16.0"
    assert vg.count("--max-vram-delta-mib") == 1
    # aggregate denominators = exact sums over the 8 fixtures
    agg = m["denominators"]
    assert agg["total_replay_runs"] == 8 * 72 == 576
    assert agg["passed_replay_runs"] + agg["failed_replay_runs"] == 576
    for k, v in agg.items():
        assert v == sum(f["evaluation"]["denominators"][k] for f in fx.values()), k
    assert fx["good_affine_kernel"]["evaluation"]["denominators"]["passed_replay_runs"] == 72
    assert fx["poison_stale_replay_kernel"]["evaluation"]["denominators"]["failed_replay_runs"] == 72
    assert fx["poison_local_stack_spill_kernel"]["func_attributes"]["localSizeBytes"] >= 4096
    # determinism + hash
    m2 = run_matrix()
    assert m["self_sha256"] == m2["self_sha256"] == self_hash(m)["self_sha256"]


def test_run_fixture_matrix_without_vram_poison():
    m = run_matrix(include_vram_poison=False)
    assert m["n_fixtures"] == 7 and m["clean_separation"] is True
    assert m["denominators"]["total_replay_runs"] == 7 * 72


def test_run_fixture_matrix_detects_broken_poison_or_driver_crash():
    def passing_poison(argv, t):  # poisoned kernel falsely passes
        kernel = argv[argv.index("--kernel") + 1]
        if kernel == "poison_offset_oob_kernel":
            return 0, json.dumps(make_receipt()) + "\n", ""
        return good_runner(argv, t)

    m = run_matrix(runner=passing_poison)
    assert m["clean_separation"] is False and m["all_poisoned_rejected"] is False
    assert m["known_good_passed"] is True
    assert m["fixtures"]["poison_offset_oob_kernel"]["separation_ok"] is False

    def crash(argv, t):
        if argv[argv.index("--kernel") + 1] == "poison_alias_inplace_kernel":
            return 3, "", "hip error"
        return good_runner(argv, t)

    m = run_matrix(runner=crash)
    f = m["fixtures"]["poison_alias_inplace_kernel"]
    assert f["failure_codes"] == ["DRIVER_NO_RECEIPT"] and f["rc"] == 3 and f["receipt_sha256"] is None
    assert m["clean_separation"] is False and m["all_poisoned_exact_codes"] is False
    assert m["all_poisoned_rejected"] is True

    def good_crash(argv, t):
        return (3, "", "boom") if argv[argv.index("--kernel") + 1] == "good_affine_kernel" and "--extra-vram-alloc-mib" not in argv \
            else good_runner(argv, t)

    m = run_matrix(runner=good_crash)
    assert m["known_good_passed"] is False and m["clean_separation"] is False

    def good_nonzero_rc(argv, t):
        rc, so, se = good_runner(argv, t)
        return (1, so, se) if argv[argv.index("--kernel") + 1] == "good_affine_kernel" else (rc, so, se)

    assert run_matrix(runner=good_nonzero_rc)["clean_separation"] is False


def test_compile_replay_artifacts_failure_paths_use_runner_only(tmp_path):
    with pytest.raises(ValueError):
        hh.compile_replay_artifacts("/mnt/raid0/llm/kernels/production/x", runner=lambda a, t: (0, "", ""))
    # compiler fails -> ok False, no execution of anything else
    seen = []

    def fail(argv, t):
        seen.append(argv)
        return 1, "", "err"

    # build dir under the production-free build root but never created by us: use the real build dir (mkdir exist_ok)
    res = hh.compile_replay_artifacts(BUILD, runner=fail)
    assert res["ok"] is False and len(seen) == 2 and all(a[0] == hh.HIPCC for a in seen)


def _compile_receipt(spill_good=0, spill_poison=4096):
    ks = {k: {"private_segment_fixed_size": 0} for k in (*hh.KNOWN_GOOD_FIXTURES, *hh.POISONED_FIXTURES)}
    ks["good_affine_kernel"]["private_segment_fixed_size"] = spill_good
    ks["poison_local_stack_spill_kernel"]["private_segment_fixed_size"] = spill_poison
    return {"ok": True, "kernels": ks, "hsaco_sha256": "a" * 64, "driver_sha256": "b" * 64}


def test_assay_stage1_stage2_block_compatible_with_promotion_gate():
    comp, m = _compile_receipt(), run_matrix()
    b = hh.assay_stage1_stage2_block(comp, m)
    s1, s2 = b["stage1"], b["stage2"]
    assert b["passed"] is True and s1["passed"] is True and s2["passed"] is True
    assert s1["tbo_pass"] is True and s1["parity_pass"] is True
    assert s1["kld"] == 0.0 and s1["kld"] <= s1["kld_ceiling"]
    assert s1["sha256sums_ok"] is True and s1["linkage_ok"] is True and s1["forbidden_models"] == 0
    assert s1["spill_kernels"] == ["poison_local_stack_spill_kernel"]
    assert s2["max_kv_vram_regression_mib"] == 256.0
    assert s2["kv_free_vram_baseline_mib"] == 256.0
    assert s2["kv_free_vram_candidate_mib"] == 256.0 - s2["driver_vram_delta_mib"] == 254.0
    assert s2["matrix_self_sha256"] == m["self_sha256"] and s2["denominators"] == m["denominators"]

    # VRAM regression bigger than allowed
    b = hh.assay_stage1_stage2_block(comp, m, max_kv_vram_regression_mib=1.0)
    assert b["stage2"]["passed"] is False and b["passed"] is False
    assert b["stage2"]["kv_free_vram_candidate_mib"] == 0.0
    # matrix without clean separation
    def passing_poison(argv, t):
        if argv[argv.index("--kernel") + 1] == "poison_offset_oob_kernel":
            return 0, json.dumps(make_receipt()) + "\n", ""
        return good_runner(argv, t)
    bad = run_matrix(runner=passing_poison)
    b = hh.assay_stage1_stage2_block(comp, bad)
    assert b["stage1"]["tbo_pass"] is False and b["stage1"]["kld"] is None and b["passed"] is False
    # static G2: spill-free poison or a spilling good kernel or failed compile
    assert hh.assay_stage1_stage2_block(_compile_receipt(spill_poison=0), m)["passed"] is False
    assert hh.assay_stage1_stage2_block(_compile_receipt(spill_good=64), m)["stage1"]["passed"] is False
    b = hh.assay_stage1_stage2_block(None, None)
    assert b["passed"] is False and b["stage1"]["sha256sums_ok"] is False and b["stage1"]["linkage_ok"] is False


# ------------------------------------------------------------------ Surface 2
def test_null_site_potential_and_time_fraction():
    r = gb.compute_null_site_potential(100.0, 125.0)
    assert r["potential"] == pytest.approx(0.25) and r["potential_pct"] == pytest.approx(25.0)
    assert r["time_fraction"] == pytest.approx(1 - 1 / (1 + r["potential"])) == pytest.approx(0.2)
    assert r["non_positive_potential"] is False
    for null in (100.0, 90.0):
        r = gb.compute_null_site_potential(100.0, null)
        assert r["non_positive_potential"] is True and r["time_fraction"] == 0.0
        assert r["potential"] <= 0.0
    for args in ((0, 1), (1, 0), (-1, 1), (1, -1), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1), (None, 1)):
        with pytest.raises(ValueError):
            gb.compute_null_site_potential(*args)


def test_wrapper_integration_tax():
    r = gb.compute_wrapper_integration_tax(100.0, 123.0)
    assert r["tax_ratio"] == pytest.approx(1.23) and r["tax_pct"] == pytest.approx(23.0)
    assert r["tax_us"] == pytest.approx(23.0)
    assert gb.compute_wrapper_integration_tax(100, 100)["tax_pct"] == 0.0
    assert gb.compute_wrapper_integration_tax(100, 90)["tax_pct"] == pytest.approx(-10.0)
    for args in ((0, 1), (1, 0), (-5, 1), (1, math.nan), (None, 1), (True, 1)):
        with pytest.raises(ValueError):
            gb.compute_wrapper_integration_tax(*args)


def _assay_intervals():
    # summed busy 50+50+34+21 = 155 us, true union [0, 94] = 94 us
    return [{"start_us": 0, "end_us": 50, "row_count": 1}, {"start_us": 30, "end_us": 80, "row_count": 1},
            {"start_ns": 60000, "end_ns": 94000, "row_count": 32}, {"start_us": 73, "end_us": 94, "row_count": 32}]


def test_union_time_intervals_reproduces_assay_155_to_94_us(tmp_path):
    r = gb.compute_union_time_intervals(_assay_intervals())
    assert r["summed_busy_us"] == pytest.approx(155.0) and r["union_us"] == pytest.approx(94.0)
    assert r["overlap_us"] == pytest.approx(61.0) and r["n_intervals"] == 4
    assert r["overlap_ratio"] == pytest.approx(155 / 94) and r["merged_intervals"] == [[0.0, 94.0]]
    g = gb.compute_union_time_intervals(_assay_intervals(), group_key="row_count")
    assert g["by_group"][1]["union_us"] == pytest.approx(80.0) and g["by_group"][1]["summed_busy_us"] == pytest.approx(100.0)
    assert g["by_group"][32]["union_us"] == pytest.approx(34.0) and g["by_group"][32]["summed_busy_us"] == pytest.approx(55.0)
    assert g["sum_of_group_unions_us"] == pytest.approx(114.0)
    # disjoint intervals -> no overlap; empty list
    d = gb.compute_union_time_intervals([{"start_us": 0, "end_us": 1}, {"start_us": 2, "end_us": 4}])
    assert d["union_us"] == 3.0 and d["overlap_us"] == 0.0
    # rocprof CSV
    csv_path = tmp_path / "rocprof.csv"
    csv_path.write_text("Kernel_Name,Start_Timestamp,End_Timestamp,Row_Count\n"
                        "k_a,0,50000,1\nk_b,30000,80000,1\nk_c,60000,94000,32\nk_d,73000,94000,32\n")
    ev = gb.load_timestamp_intervals(csv_path)
    assert [e["family"] for e in ev] == ["k_a", "k_b", "k_c", "k_d"] and ev[2]["row_count"] == 32
    r2 = gb.compute_union_time_intervals(ev, group_key="row_count")
    assert r2["summed_busy_us"] == pytest.approx(155.0) and r2["union_us"] == pytest.approx(94.0)
    assert r2["overlap_us"] == pytest.approx(61.0) and r2["sum_of_group_unions_us"] == pytest.approx(114.0)
    # invalid inputs
    for bad in ([{"start_us": 5, "end_us": 1}], [{"start_us": 0, "end_ns": 5}], [{"start_us": -1, "end_us": 1}], [{"x": 1}], [3]):
        with pytest.raises(ValueError):
            gb.compute_union_time_intervals(bad)
    with pytest.raises(ValueError):
        gb.compute_union_time_intervals("nope")
    with pytest.raises(ValueError):
        gb.compute_union_time_intervals([{"start_us": 0, "end_us": 1}], group_key="row_count")
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("Kernel_Name,Start_Timestamp,End_Timestamp\n,0,1\n")
    with pytest.raises(ValueError):
        gb.load_timestamp_intervals(bad_csv)


def _wl(ident, rc, cand, union, ref=100.0):
    return {"id": ident, "row_count": rc, "ref_us": ref, "cand_us": cand, "group_union_us": union}


def _workloads(c1=80.0, c4=90.0, c32=70.0):
    return [_wl("r1", 1, c1, 30.0), _wl("r4", 4, c4, 30.0), _wl("r32", 32, c32, 40.0)]


def test_profile_weighted_speedup_equal_within_row_count_and_guards():
    # two workloads at row_count=1 share that group's profile time equally
    wl = [_wl("a", 1, 80.0, 60.0), _wl("b", 1, 100.0, 60.0), _wl("c", 32, 50.0, 40.0)]
    r = gb.compute_profile_weighted_speedup(wl, total_site_union_us=100.0)
    assert r["workload_weights"] == pytest.approx({"a": 0.3, "b": 0.3, "c": 0.4})
    assert r["weighted_time_ratio"] == pytest.approx(0.3 * 0.8 + 0.3 * 1.0 + 0.4 * 0.5) == pytest.approx(0.74)
    assert r["speedup"] == pytest.approx(1 / r["weighted_time_ratio"])
    assert r["n_workloads"] == 3 and r["n_row_groups"] == 2 and r["coverage_ratio"] == pytest.approx(1.0)
    assert r["coverage_ok"] and r["slowdown_guard_ok"] and r["worst_slowdown_ratio"] == pytest.approx(1.0)
    # coverage guard
    assert gb.compute_profile_weighted_speedup(wl, total_site_union_us=125.0)["coverage_ok"] is True  # 0.80 exactly
    low = gb.compute_profile_weighted_speedup(wl, total_site_union_us=126.0)
    assert low["coverage_ok"] is False and low["coverage_ratio"] < 0.80
    assert gb.compute_profile_weighted_speedup(wl, total_site_union_us=126.0, min_coverage=0.5)["coverage_ok"] is True
    with pytest.raises(ValueError):
        gb.compute_profile_weighted_speedup(wl, total_site_union_us=90.0)  # covered > total
    # slowdown guard: one workload at 1.26x despite a >1.3x weighted speedup
    wl = [_wl("a", 1, 20.0, 60.0), _wl("b", 1, 126.0, 60.0), _wl("c", 32, 20.0, 40.0)]
    r = gb.compute_profile_weighted_speedup(wl, total_site_union_us=100.0)
    assert r["speedup"] > 1.3 and r["slowdown_guard_ok"] is False
    assert r["n_slowdown_violations"] == 1 and [v["id"] for v in r["slowdown_violations"]] == ["b"]
    assert r["slowdown_violations"][0]["ratio"] == pytest.approx(1.26)
    wl[1]["cand_us"] = 125.0  # exactly 1.25x is tolerated
    assert gb.compute_profile_weighted_speedup(wl, total_site_union_us=100.0)["slowdown_guard_ok"] is True
    # invalid inputs
    for bad in ([_wl("a", 1, 80, 10), _wl("a", 1, 80, 10)], [_wl("", 1, 80, 10)], [_wl("a", 0, 80, 10)],
                [_wl("a", True, 80, 10)], [_wl("a", 1, 0, 10)], [{"id": "a", "row_count": 1, "ref_us": 1, "cand_us": 1}],
                [_wl("a", 1, 80, 10), _wl("b", 1, 80, 11)], "x"):
        with pytest.raises(ValueError):
            gb.compute_profile_weighted_speedup(bad, total_site_union_us=100.0)
    with pytest.raises(ValueError):
        gb.compute_profile_weighted_speedup(wl, total_site_union_us=100.0, min_coverage=1.5)


FP = {"shape": "rows_1_4_32", "cache": "kv_f16", "concurrency": 1, "dtype": "bf16", "graph": "hip_graph"}


def test_dependency_keyed_transfer_factor_calibration_and_invalidation():
    assert gb.compute_transfer_factor(0.31, 0.5) == pytest.approx(0.62)
    assert gb.compute_transfer_factor(0.34, 0.5) == pytest.approx(0.68)
    assert gb.compute_transfer_factor(0.069, 0.1) == pytest.approx(0.69)
    for args in ((0.1, 0.0), (0.1, -1), (math.nan, 1), (0.1, None)):
        with pytest.raises(ValueError):
            gb.compute_transfer_factor(*args)
    assert gb.normalize_dependency_fingerprint({**FP, "extra": 1}) == FP
    for k in gb.DEPENDENCY_FP_KEYS:
        with pytest.raises(ValueError):
            gb.normalize_dependency_fingerprint({kk: v for kk, v in FP.items() if kk != k})
    with pytest.raises(ValueError):
        gb.normalize_dependency_fingerprint({**FP, "shape": " "})
    with pytest.raises(ValueError):
        gb.normalize_dependency_fingerprint([])
    obs = [{"fingerprint": FP, "transfer_factor": f, "label": f"t{i}"} for i, f in enumerate((0.62, 0.68, 0.69))]
    ok = gb.resolve_transfer_factor(FP, obs)
    assert ok["status"] == "CALIBRATED" and ok["calibrated"] is True and ok["transfer_factor"] == pytest.approx(0.68)
    assert ok["n_matching_observations"] == 3 and ok["latest_observation"]["label"] == "t2"
    assert ok["fingerprint_sha256"] == gb.fingerprint_sha256(FP) and ok["invalidated_observations"] == []
    # unconfirmed observation ignored by default
    assert gb.resolve_transfer_factor(FP, [{"fingerprint": FP, "transfer_factor": 0.5, "confirmed": False}])["status"] \
        == "UNVALIDATED_NO_OBSERVATION"
    assert gb.resolve_transfer_factor(FP, [])["transfer_factor"] == 1.0
    # any changed dimension invalidates
    conc = gb.resolve_transfer_factor({**FP, "concurrency": 4}, obs)
    assert conc["status"] == "UNVALIDATED_FINGERPRINT_CHANGED" and conc["calibrated"] is False
    assert conc["transfer_factor"] == 1.0 and conc["n_matching_observations"] == 0
    assert all(o["changed_keys"] == ["concurrency"] for o in conc["invalidated_observations"])
    both = gb.resolve_transfer_factor({**FP, "cache": "kv_q8", "graph": "eager"}, obs)
    assert both["status"] == "UNVALIDATED_FINGERPRINT_CHANGED"
    assert both["invalidated_observations"][0]["changed_keys"] == ["cache", "graph"]
    for key, val in (("shape", "rows_1"), ("dtype", "f16")):
        r = gb.resolve_transfer_factor({**FP, key: val}, obs)
        assert r["status"] == "UNVALIDATED_FINGERPRINT_CHANGED" and r["invalidated_observations"][0]["changed_keys"] == [key]
    # a matching observation survives alongside an invalidated one
    mixed = gb.resolve_transfer_factor(FP, [{"fingerprint": {**FP, "dtype": "f16"}, "transfer_factor": 0.1},
                                            {"fingerprint": FP, "transfer_factor": 0.7}])
    assert mixed["status"] == "CALIBRATED" and mixed["transfer_factor"] == 0.7
    assert len(mixed["invalidated_observations"]) == 1
    with pytest.raises(ValueError):
        gb.resolve_transfer_factor(FP, [{"fingerprint": FP, "transfer_factor": 0.5, "confirmed": "yes"}])
    with pytest.raises(ValueError):
        gb.resolve_transfer_factor({**FP, "graph": None}, obs)


def _g(f, s):
    return 1.0 / (1.0 - f * (1.0 - 1.0 / s)) - 1.0


def _spec(**over):
    s = {"site_id": "akx_site", "null_ablation": {"t_base_tok_s": 100.0, "t_null_tok_s": 125.0},
         "workloads": _workloads(), "total_site_union_us": 100.0, "dependency_fingerprint": FP}
    s.update(over)
    return s


def test_score_integration_tax_objective_verdict_priority_and_tax_swamp():
    f = 0.2
    base = gb.score_integration_tax_objective(_spec())
    ratio = 0.3 * 0.8 + 0.3 * 0.9 + 0.4 * 0.7
    assert base["schema"] == gb.ASSAY_TAX_SCHEMA and base["verdict"] == "PASS" and base["admissible"] is True
    assert base["wrapper_tax_measured"] is False and base["tax_drag_pct"] == pytest.approx(0.0)
    assert base["ideal_serving_gain"] == pytest.approx(_g(f, 1 / ratio)) == pytest.approx(base["tax_adjusted_serving_gain"])
    assert base["transfer"]["status"] == "UNVALIDATED_NO_OBSERVATION" and base["reachable_serving_gain"] == pytest.approx(
        base["ideal_serving_gain"])
    assert base["self_sha256"] == self_hash(base)["self_sha256"]

    # wrapper tax drag + transfer-scaled reachable gain
    obs = [{"fingerprint": FP, "transfer_factor": 0.62}, {"fingerprint": FP, "transfer_factor": 0.68},
           {"fingerprint": FP, "transfer_factor": 0.69}]
    t = gb.score_integration_tax_objective(_spec(wrapper_tax={"baseline_us": 100.0, "wrapped_baseline_us": 123.0},
                                                 transfer_observations=obs, require_calibrated_transfer=True))
    net = ratio * 1.23
    assert t["wrapper_tax"]["tax_ratio"] == pytest.approx(1.23) and t["wrapper_tax"]["tax_pct"] == pytest.approx(23.0)
    assert t["wrapper_tax_measured"] is True
    assert t["effective_speedup_after_tax"] == pytest.approx(1 / net)
    assert t["tax_adjusted_serving_gain"] == pytest.approx(_g(f, 1 / net))
    assert t["tax_adjusted_serving_gain"] < t["ideal_serving_gain"]
    assert t["reachable_serving_gain"] == pytest.approx(0.68 * t["tax_adjusted_serving_gain"])
    assert t["tax_drag_pct"] == pytest.approx((t["ideal_serving_gain"] - t["tax_adjusted_serving_gain"]) * 100)
    assert t["verdict"] == "PASS" and t["transfer"]["status"] == "CALIBRATED"

    # Table S2.T1: 1.15x faster kernel, 23% wrapper tax -> swamped
    swamp = _spec(workloads=[_wl("only", 1, 100.0, 50.0, ref=115.0)], total_site_union_us=None,
                  wrapper_tax={"baseline_us": 100.0, "wrapped_baseline_us": 123.0})
    s = gb.score_integration_tax_objective(swamp)
    assert s["ideal_serving_gain"] > 0 and s["effective_speedup_after_tax"] < 1 and s["tax_adjusted_serving_gain"] < 0
    assert s["verdict"] == "REJECT_TAX_SWAMPED" and s["admissible"] is False
    assert s["speedup"]["total_site_union_unbounded"] is True

    # non-positive null potential
    npz = gb.score_integration_tax_objective(_spec(null_ablation={"t_base_tok_s": 100.0, "t_null_tok_s": 100.0}))
    assert npz["verdict"] == "REJECT_TAX_SWAMPED" and npz["ideal_serving_gain"] == 0.0

    # priority: slowdown > swamp > coverage > stale transfer > pass
    slow = _spec(workloads=_workloads(c4=126.0), wrapper_tax={"baseline_us": 100.0, "wrapped_baseline_us": 150.0},
                 total_site_union_us=500.0, require_calibrated_transfer=True)
    assert gb.score_integration_tax_objective(slow)["verdict"] == "REJECT_SLOWDOWN_GUARD"
    sw_cov = _spec(workloads=_workloads(), wrapper_tax={"baseline_us": 100.0, "wrapped_baseline_us": 150.0},
                   total_site_union_us=500.0, require_calibrated_transfer=True)
    assert gb.score_integration_tax_objective(sw_cov)["verdict"] == "REJECT_TAX_SWAMPED"
    cov = _spec(total_site_union_us=500.0, require_calibrated_transfer=True)
    r = gb.score_integration_tax_objective(cov)
    assert r["verdict"] == "HOLD_COVERAGE" and r["admissible"] is False
    stale = gb.score_integration_tax_objective(_spec(require_calibrated_transfer=True))
    assert stale["verdict"] == "HOLD_STALE_TRANSFER"
    changed = gb.score_integration_tax_objective(_spec(
        require_calibrated_transfer=True, transfer_observations=[{"fingerprint": {**FP, "concurrency": 8}, "transfer_factor": 0.7}]))
    assert changed["verdict"] == "HOLD_STALE_TRANSFER" and changed["transfer"]["status"] == "UNVALIDATED_FINGERPRINT_CHANGED"
    assert gb.score_integration_tax_objective(_spec(transfer_observations=obs, require_calibrated_transfer=True))["verdict"] == "PASS"

    # site_intervals auto union (100 us) equals explicit total
    auto = gb.score_integration_tax_objective({k: v for k, v in _spec().items() if k != "total_site_union_us"}
                                              | {"site_intervals": [[0, 60], {"start_us": 40, "end_us": 100}]})
    assert auto["speedup"]["total_site_union_us"] == pytest.approx(100.0) and auto["self_sha256"] != ""
    assert auto["speedup"]["coverage_ratio"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        gb.score_integration_tax_objective(_spec(site_intervals=[[0, 100]]))
    # malformed specs
    for bad in ([], _spec(site_id=""), _spec(null_ablation=None), _spec(require_calibrated_transfer="yes"),
                _spec(wrapper_tax=[]), _spec(dependency_fingerprint=None)):
        with pytest.raises(ValueError):
            gb.score_integration_tax_objective(bad)


def _swamp_spec():
    return _spec(workloads=[_wl("only", 1, 100.0, 50.0, ref=115.0)], total_site_union_us=None,
                 wrapper_tax={"baseline_us": 100.0, "wrapped_baseline_us": 123.0})


def test_score_candidates_integration_and_cli_assay_tax_spec(tmp_path, capsys):
    legacy = {"id": "legacy", "lever": "G1", "target_effect_pct": 5.0, "basis": "x"}
    ok = {**legacy, "id": "ok", "assay_tax": _spec()}
    swamped = {**legacy, "id": "swamped", "assay_tax": _swamp_spec()}
    held = {**legacy, "id": "held", "assay_tax": _spec(total_site_union_us=500.0)}
    missing = {"id": "missing", "lever": "G1", "assay_tax": _swamp_spec()}
    out = {r["id"]: r for r in gb.score_candidates(None, [legacy, ok, swamped, held, missing])}
    assert "assay_tax_result" not in out["legacy"] and out["legacy"]["status"] == "PASS_NO_PROFILE"
    assert out["legacy"]["hard_pruned"] is False
    assert out["ok"]["assay_tax_result"]["verdict"] == "PASS" and out["ok"]["status"] == "PASS_NO_PROFILE"
    assert out["ok"]["hard_pruned"] is False and out["ok"]["advisory_status"] == "ADVISORY_ONLY"
    assert out["swamped"]["status"] == "REJECT_TAX_SWAMPED" and out["swamped"]["hard_pruned"] is True
    assert out["swamped"]["advisory_status"] is None
    assert out["held"]["assay_tax_result"]["verdict"] == "HOLD_COVERAGE" and out["held"]["hard_pruned"] is False
    assert out["held"]["status"] == "PASS_NO_PROFILE"
    assert out["missing"]["status"] == "HARD_REJECT_MISSING_TARGET_EFFECT"  # existing hard prune wins
    assert out["missing"]["assay_tax_result"]["verdict"] == "REJECT_TAX_SWAMPED"

    def cli(spec, name):
        p, o = tmp_path / f"{name}.json", tmp_path / f"{name}.out.json"
        p.write_text(json.dumps(spec))
        rc = gb.main(["--assay-tax-spec", str(p), "--out", str(o)])
        capsys.readouterr()
        return rc, json.loads(o.read_text())

    rc, res = cli(_spec(), "pass")
    assert rc == 0 and res["verdict"] == "PASS" and res["self_sha256"] == self_hash(res)["self_sha256"]
    rc, res = cli(_swamp_spec(), "swamp")
    assert rc == 2 and res["verdict"] == "REJECT_TAX_SWAMPED"
    rc, res = cli(_spec(total_site_union_us=500.0), "cov")
    assert rc == 2 and res["verdict"] == "HOLD_COVERAGE"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"site_id": ""}))
    with pytest.raises(SystemExit):
        gb.main(["--assay-tax-spec", str(bad)])
    capsys.readouterr()
