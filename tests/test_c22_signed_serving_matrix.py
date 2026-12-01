"""Tests for scripts/benchmark/c22_signed_serving_matrix.py (offline only, no inference)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


c22 = _load("c22_signed_serving_matrix", "scripts/benchmark/c22_signed_serving_matrix.py")
ndm = _load("ndm_for_c22_tests", "scripts/benchmark/np_ctx_depth_matrix.py")

CONFIG = json.loads(c22.CONFIG.read_text())
PLAN = json.loads(c22.PLAN.read_text())


@pytest.fixture(scope="module")
def universe():
    return c22.expected_universe(CONFIG, PLAN)


def seal(row):
    body = {k: v for k, v in row.items() if k != "row_sha256"}
    body["schema"] = c22.ROW_SCHEMA
    body["row_sha256"] = hashlib.sha256(c22.canon(body).encode()).hexdigest()
    return body


def measured_row(cell, **over):
    row = {"server": cell["server"], "run_sha256": "r", "kind": cell["kind"], "arm": cell["arm"], "np": cell["np"],
           "depth": cell["depth"], "block": cell["block"], "store": cell["store"],
           "store_manifest_sha256": cell["store_manifest_sha256"], "kv_mode": cell["kv_mode"],
           "n_predict": cell["n_predict"], "status": "MEASURED", "min_decode_s": 75,
           "runtime": {"during": [{"pid": 1}]}, "decode_tok_s_aggregate": 50.0}
    row.update(over)
    return seal(row)


def write_capture(tmp_path, rows, name="cap"):
    d = tmp_path / name
    d.mkdir()
    (d / "capture.jsonl").write_text("".join(c22.canon(r) + "\n" for r in rows))
    return tmp_path


def test_signed_counts_reconcile(universe):
    counts = c22.reconcile_counts(universe)
    assert counts["matches_signed_plan"], counts["mismatches"]
    assert counts["eligible_shapes_per_arm"] == 99
    assert counts["grid_cells"] == 297 and counts["aa_np1_cells"] == 25
    assert counts["resolution_visits"] == 40 and counts["timed_cells"] == 362
    assert counts["shapes_per_server"]["27b_gpu"] == 19


def test_capacity_skip_is_27b_np8_100k(universe):
    shapes = {(s["server"], s["np"], s["depth"], s["status"]) for s in universe["capacity_skips"]}
    assert shapes == {("27b_gpu", 8, "100k", "SKIPPED_CAPACITY")}


def test_universe_matches_driver_launch_recipes(universe):
    """Every (kind, arm, np, depth, block) the native driver would run is in our universe and vice versa."""
    driver = set()
    plans = {p["server"]: p for p in PLAN["servers"]}
    for server in CONFIG["servers"]:
        for arm, launch, _length, kind, block in ndm.launch_recipes(server, plans[server["id"]],
                                                                     CONFIG["grid"]["n_predict"],
                                                                     CONFIG["grid"]["margin"]):
            depths = launch["depths"]
            for depth in depths:
                driver.add(c22.cell_id(kind, server["id"], arm, launch["np"], depth, block))
    assert driver == set(universe["cells"])


def test_block_order_matches_driver():
    arms = ["INCUMBENT", "INCUMBENT2", "C21", "C22"]
    for b in range(10):
        assert c22.block_order(arms, b) == ndm.block_order(arms, b)


def test_server_n_predict_matches_driver():
    for server in CONFIG["servers"]:
        assert c22.server_n_predict(server, 64) == ndm.server_n_predict(server, 64)


def test_dry_run_has_all_cells_remaining_in_resource_order(tmp_path):
    out = tmp_path / "prep.json"
    assert c22.main(["--dry-run", "--emit", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["evidence"]["remaining"] == 362 and r["evidence"]["reused_measured"] == 0
    stages = [s["stage"] for s in r["remaining_manifest"]]
    assert stages[0] == "a3b_gpu_resolution"
    assert stages.index("27b_gpu_grid") < stages.index("a3b_cpu_grid")
    assert sum(s["n_cells"] for s in r["remaining_manifest"]) == 362
    assert r["execution_constraints"]["live_inference"] is False


def test_reconcile_reuses_matching_scope_only(tmp_path, universe):
    cells = universe["cells"]
    good = cells[c22.cell_id("grid", "27b_gpu", "C22", 1, "1k")]
    wrong_store = cells[c22.cell_id("grid", "27b_gpu", "C21", 1, "8k")]
    no_residency = cells[c22.cell_id("grid", "a3b_gpu", "C22", 2, "1k")]
    short = cells[c22.cell_id("grid", "a3b_cpu", "C22", 1, "1k")]
    stopped = cells[c22.cell_id("grid", "q38fn_cpu", "C22", 8, "100k")]
    tampered = measured_row(cells[c22.cell_id("grid", "vl30b_cpu", "C22", 1, "1k")])
    tampered["decode_tok_s_aggregate"] = 999.0
    rows = [measured_row(good), measured_row(wrong_store, store="/other/store"),
            measured_row(no_residency, runtime={"during": []}), measured_row(short, min_decode_s=10),
            measured_row(stopped, status="STOPPED_STEP_CAP"), tampered,
            {"schema": "other.v1", "x": 1}]
    roots = [write_capture(tmp_path, rows)]
    ev = c22.reconcile_evidence(universe, c22.find_captures(roots), CONFIG)
    assert set(ev["reused_measured"]) == {c22.cell_id("grid", "27b_gpu", "C22", 1, "1k")}
    assert set(ev["explicit_outcomes"]) == {c22.cell_id("grid", "q38fn_cpu", "C22", 8, "100k")}
    reasons = " | ".join(r["reason"] for r in ev["rejected_rows"])
    assert "store" in reasons and "residency" in reasons and "min_decode_s" in reasons and "seal" in reasons
    assert len(ev["remaining_ids"]) == 360


def test_out_of_universe_and_duplicate_rows_rejected(tmp_path, universe):
    good = universe["cells"][c22.cell_id("grid", "27b_gpu", "C22", 1, "1k")]
    outside = measured_row(good, np=8, depth="100k")
    roots = [write_capture(tmp_path, [measured_row(good), measured_row(good, decode_tok_s_aggregate=51.0), outside])]
    ev = c22.reconcile_evidence(universe, c22.find_captures(roots), CONFIG)
    assert len(ev["reused_measured"]) == 1
    reasons = [r["reason"] for r in ev["rejected_rows"]]
    assert any("duplicate" in x for x in reasons) and any("outside" in x for x in reasons)


def test_reconcile_existing_cli_with_fixture_root(tmp_path, universe):
    good = universe["cells"][c22.cell_id("repeat", "a3b_gpu", "C22", 4, "1k", 0)]
    root = write_capture(tmp_path, [measured_row(good)])
    out = tmp_path / "r.json"
    assert c22.main(["--reconcile-existing", "--evidence-root", str(root), "--emit", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["evidence"]["reused_measured"] == 1 and r["evidence"]["remaining"] == 361
    assert r["remaining_manifest"][0]["n_cells"] == 39


@pytest.mark.parametrize("ratios,expected", [
    ({"INCUMBENT2": 1.0, "C21": 0.958, "C22": 0.966}, "C22_SLOWER"),
    ({"INCUMBENT2": 1.028, "C21": 0.958, "C22": 0.966}, "FUTILITY_HARNESS_AA"),
    ({"INCUMBENT2": 1.0, "C21": 1.0, "C22": 1.05}, "C22_FASTER"),
    ({"INCUMBENT2": 1.0, "C21": 1.0, "C22": 1.0}, "NO_DIFFERENCE_RESOLVED"),
])
def test_paired_resolution_verdicts(ratios, expected):
    assert c22.paired_resolution(c22.synthetic_resolution_rows(ratios))["verdict"] == expected


def test_paired_resolution_equals_driver_resolve():
    rows = c22.synthetic_resolution_rows({"INCUMBENT2": 1.01, "C21": 0.96, "C22": 0.97}, jitter=0.01)
    ours = c22.paired_resolution(rows, 4, "1k", look=5, aa_max=0.02)
    theirs = ndm.resolve(rows, 4, "1k", "decode_tok_s_aggregate", "INCUMBENT", "INCUMBENT2", 5, 0.02)
    for key in ("blocks", "aa_ok", "futility_look"):
        assert ours[key] == theirs[key]
    for arm, v in theirs["arms"].items():
        assert ours["arms"][arm]["ratio"] == pytest.approx(v["ratio"])
        assert ours["arms"][arm]["ci95"] == pytest.approx(v["ci95"])


def test_self_test_passes():
    assert all(v["ok"] for v in c22.self_test().values())
