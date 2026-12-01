"""Unit & integration tests for AKPL-P0 tail timing instrumentation and estimate-from-history."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from autokernel.history_replay import akpl_p0_estimate_from_history as p0

REPO_ROOT = Path(__file__).resolve().parents[4]
WORKSPACE_ROOT = Path("/workspace")
DATA_DIR = REPO_ROOT / "data" / "c26-campaign-20261130"
LIVE_ESTIMATE_TABLE = DATA_DIR / "akpl_p0_estimate_table.json"
LIVE_RECEIPT = DATA_DIR / "AKPL-P0.json"
LIVE_D9_PATCH = DATA_DIR / "akpl_p0_row_scaffold_d9_pending.patch"
ROW_SCAFFOLD_PATH = WORKSPACE_ROOT / ".claude" / "skills" / "row-owner-loop" / "scripts" / "row_scaffold.py"


def _load_row_scaffold():
    spec = importlib.util.spec_from_file_location("row_scaffold_live_p0", ROW_SCAFFOLD_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. TailTimingRecorder & attach_tail_timing
# ---------------------------------------------------------------------------


def test_tail_timing_recorder_records_all_stages_and_lock_wait():
    ticks = iter([10.0, 10.0, 15.5, 15.5, 22.0, 22.0, 30.0, 30.0, 34.0, 34.0, 37.5, 37.5, 50.0, 50.0])
    rec = p0.TailTimingRecorder(lane="lane0", iteration_id="iter-1", clock=lambda: next(ticks))
    with rec.stage("author"):
        pass
    with rec.lock_wait("serialized_tail"):
        pass
    with rec.stage("build"):
        pass
    with rec.stage("correctness"):
        pass
    with rec.stage("attribution"):
        pass
    with rec.stage("bench"):
        pass
    d = rec.to_dict(outcome="kept")
    assert d["schema"] == p0.TAIL_TIMING_SCHEMA
    assert d["lane"] == "lane0"
    assert d["iteration_id"] == "iter-1"
    assert d["outcome"] == "kept"
    assert d["died_at"] is None
    assert d["stages_s"]["author"] == 5.5
    assert d["lock_wait_s"] == 6.5
    assert d["stages_s"]["build"] == 8.0
    assert d["stages_s"]["correctness"] == 4.0
    assert d["stages_s"]["attribution"] == 3.5
    assert d["stages_s"]["bench"] == 12.5
    assert d["tail_held_s"] == 28.0
    assert d["total_s"] == 40.0
    assert len(d["events"]) == 6


def test_tail_timing_recorder_zero_behavior_change_on_exception_and_clock_rollback():
    ticks = iter([100.0, 105.0, 102.0, 102.0])  # rollback clamped to 0.0
    rec = p0.TailTimingRecorder(clock=lambda: next(ticks))
    with pytest.raises(RuntimeError, match="boom"):
        with rec.stage("correctness"):
            raise RuntimeError("boom")
    d = rec.to_dict(outcome="gate_refused")
    assert d["died_at"] == "correctness_error"
    assert d["stages_s"]["correctness"] == 0.0
    assert d["events"][0]["ok"] is False
    assert d["events"][0]["error"] == "RuntimeError"


def test_attach_tail_timing_preserves_existing_keys_and_atomic_file_merge(tmp_path):
    rec = p0.TailTimingRecorder(clock=lambda: 0.0)
    rec.record_stage("build", 12.345)
    rec.record_stage("timing", 45.678)
    rec.record_lock_wait(9.5)

    orig = {"verdict": "PASS", "metrics": {"tok_s": 88.2}, "nested": [1, 2, 3]}
    merged = p0.attach_tail_timing(orig, rec, outcome="kept")
    assert "tail_timing" not in orig  # non-mutating
    assert merged["verdict"] == "PASS"
    assert merged["metrics"] == {"tok_s": 88.2}
    assert merged["nested"] == [1, 2, 3]
    assert merged["tail_timing"]["stages_s"]["build"] == 12.345
    assert merged["tail_timing"]["stages_s"]["timing"] == 45.678
    assert merged["tail_timing"]["lock_wait_s"] == 9.5

    rfile = tmp_path / "out" / "RESULT.json"
    rfile.parent.mkdir(parents=True)
    rfile.write_text(json.dumps(orig), encoding="utf-8")
    p0.write_result_with_tail_timing(rfile, rec, outcome="kept")
    reloaded = json.loads(rfile.read_text(encoding="utf-8"))
    assert reloaded["verdict"] == "PASS"
    assert reloaded["tail_timing"]["lock_wait_s"] == 9.5


def test_attach_tail_timing_fails_closed_on_corrupt_inputs():
    rec = p0.TailTimingRecorder(clock=lambda: 0.0)
    with pytest.raises(TypeError):
        p0.attach_tail_timing(["not", "a", "dict"], rec)  # type: ignore[arg-type]
    bad_nan = {
        "schema": p0.TAIL_TIMING_SCHEMA,
        "stages_s": {"build": float("nan")},
        "lock_wait_s": 0.0,
        "tail_held_s": 0.0,
        "total_s": 0.0,
    }
    with pytest.raises(ValueError):
        p0.attach_tail_timing({}, bad_nan)
    bad_neg = {
        "schema": p0.TAIL_TIMING_SCHEMA,
        "stages_s": {"build": 1.0},
        "lock_wait_s": -0.5,
        "tail_held_s": 1.0,
        "total_s": 1.0,
    }
    with pytest.raises(ValueError):
        p0.attach_tail_timing({}, bad_neg)
    bad_schema = {"schema": "wrong.v0", "stages_s": {}, "lock_wait_s": 0.0, "tail_held_s": 0.0, "total_s": 0.0}
    with pytest.raises(ValueError):
        p0.attach_tail_timing({}, bad_schema)


# ---------------------------------------------------------------------------
# 2. Exact Percentile Math, p75 * 1.25, and > 1.5x Overrun Classification
# ---------------------------------------------------------------------------


def test_percentile_nearest_rank_and_recommendation_math():
    assert p0.percentile_nearest_rank([], 0.50) is None
    assert p0.percentile_nearest_rank([42.0], 0.75) == 42.0
    assert p0.percentile_nearest_rank([100, 200, 300, 400], 0.50) == 200.0
    assert p0.percentile_nearest_rank([100, 200, 300, 400], 0.75) == 300.0
    assert p0.percentile_nearest_rank([100, 200, 300, 400], 0.90) == 400.0
    vals_10 = [float(i * 10) for i in range(1, 11)]
    assert p0.percentile_nearest_rank(vals_10, 0.50) == 50.0
    assert p0.percentile_nearest_rank(vals_10, 0.75) == 80.0
    assert p0.percentile_nearest_rank(vals_10, 0.90) == 90.0
    assert p0.recommended_estimate_s(300.0) == 375
    assert p0.recommended_estimate_s(101.0) == math.ceil(101.0 * 1.25)
    assert p0.overrun_threshold_s(375) == 563
    assert p0.recommended_estimate_s(0.0) is None
    assert p0.recommended_estimate_s(float("nan")) is None
    with pytest.raises(ValueError):
        p0.percentile_nearest_rank([1.0], 1.5)


def test_overrun_classifier_boundary_and_fail_closed():
    within = p0.classify_overrun(149.9, 100.0)
    assert within["valid"] is True and within["overrun_flag"] is False
    exact_boundary = p0.classify_overrun(150.0, 100.0)
    assert exact_boundary["valid"] is True and exact_boundary["overrun_flag"] is False
    over = p0.classify_overrun(150.1, 100.0)
    assert over["valid"] is True and over["overrun_flag"] is True and over["overrun_ratio"] == 1.501
    for bad_w, bad_e in (
        (None, 100.0),
        (100.0, None),
        (100.0, 0.0),
        (-1.0, 100.0),
        (float("nan"), 100.0),
        (100.0, float("inf")),
        (True, 100.0),
    ):
        res = p0.classify_overrun(bad_w, bad_e)
        assert res["valid"] is False and res["overrun_flag"] is False


# ---------------------------------------------------------------------------
# 3. Estimate-From-History Compiler (Withdrawn Manifests, Fail-Closed Corrupt)
# ---------------------------------------------------------------------------


def _mk_flag_row(
    flags: Path,
    rid: str,
    wall_s: int,
    *,
    rc: str = "0",
    reason: str = "complete",
    est: int | None = None,
    withdrawn: bool = False,
    unit_key: str | None = None,
    units: int | None = None,
    filed: dict | None = None,
    corrupt_manifest: bool = False,
):
    (flags / "grants").mkdir(parents=True, exist_ok=True)
    (flags / "ready" / ".withdrawn").mkdir(parents=True, exist_ok=True)
    (flags / "filing-done").mkdir(parents=True, exist_ok=True)
    end = f"2026-11-20T{10 + wall_s // 3600:02d}:{(wall_s // 60) % 60:02d}:{wall_s % 60:02d}Z"
    lines = [f"rc={rc} time={end} reason={reason}", "started=2026-11-20T10:00:00Z"]
    if est is not None:
        lines.append(f"estimated_wall_s={est}")
    (flags / "grants" / f"{rid}.ended").write_text("\n".join(lines) + "\n", encoding="utf-8")

    man_dir = (flags / "ready" / ".withdrawn") if withdrawn else (flags / "ready")
    if corrupt_manifest:
        (man_dir / f"{rid}.json").write_text("{corrupt json", encoding="utf-8")
    else:
        man: dict = {"id": rid}
        if est is not None:
            man["estimate_s"] = est
        if unit_key is not None:
            man["unit_key"] = unit_key
        if unit_key and units:
            rp = flags / f"{rid}.jsonl"
            rp.write_text(
                "".join(json.dumps({unit_key: f"u{i}"}) + "\n" for i in range(units))
                + json.dumps({unit_key: "smoke-0", "mode": "smoke"})
                + "\n"
                + "{corrupt line\n",
                encoding="utf-8",
            )
            man["result_path"] = str(rp)
        (man_dir / f"{rid}.json").write_text(json.dumps(man), encoding="utf-8")
    if filed is not None:
        (flags / "filing-done" / f"{rid}.verdict.json").write_text(json.dumps(filed), encoding="utf-8")


def test_scan_compute_flags_withdrawn_normalization_and_corrupt_rows(tmp_path):
    # 3 usable runs across revision tags + 1 withdrawn manifest
    _mk_flag_row(tmp_path, "ak-demo-cpu-20261120", 100, est=100, unit_key="unit_id", units=10)
    _mk_flag_row(tmp_path, "ak-demo-cpu-r2-20261121", 200, est=100, withdrawn=True, unit_key="unit_id", units=10)
    _mk_flag_row(tmp_path, "ak-demo-cpu-r3-20261122", 300, est=250, unit_key="unit_id", units=10)
    # Excluded rows: non-zero rc, dry_run, compute_burned=False, corrupt manifest (still safe via ended)
    _mk_flag_row(tmp_path, "ak-demo-cpu-20261123", 9000, rc="75", reason="hard-end", est=1000)
    _mk_flag_row(tmp_path, "ak-demo-cpu-20261124", 9000, filed={"dry_run": True})
    _mk_flag_row(tmp_path, "ak-demo-cpu-20261125", 9000, filed={"compute_burned": False})
    _mk_flag_row(tmp_path, "small-fam-20261120", 50, corrupt_manifest=True)

    recs, stats = p0.scan_compute_flags(tmp_path)
    assert stats["manifest_withdrawn"] == 1
    assert stats["usable_runs"] == 4  # 3 ak-demo-cpu + 1 small-fam
    tbl = p0.compile_estimate_table(recs, source_stats=stats)
    assert tbl["schema"] == p0.ESTIMATE_TABLE_SCHEMA
    assert p0.check_json_hygiene(tbl) == []

    fam = tbl["families"]["ak-demo-cpu"]
    assert fam["n"] == 3
    assert fam["p50_s"] == 200.0
    assert fam["p75_s"] == 300.0
    assert fam["recommended_estimate_s"] == 375
    assert fam["overrun_threshold_s"] == 563
    assert fam["per_unit_n"] == 3
    assert fam["per_unit_p75_s"] == 30.0
    assert fam["overruns_declared"] == 1  # r2 had wall=200 > 1.5*100
    assert tbl["families"]["small-fam"]["recommended_estimate_s"] is None  # < 3 samples

    # Lookup by exact alias, normalized family, unit_key fallback, and unit scaling
    s_fam = p0.suggest_estimate_from_table(tbl, "ak-demo-cpu-r9-20261130")
    assert s_fam is not None and s_fam["estimate_s"] == 375 and s_fam["overrun_threshold_s"] == 563
    s_scaled = p0.suggest_estimate_from_table(tbl, "ak-demo-cpu-20261130", units=4)
    assert s_scaled is not None and s_scaled["estimate_s"] == 150
    s_uk = p0.suggest_estimate_from_table(tbl, "brand-new-family-20261130", unit_key="unit_id", units=5)
    assert s_uk is not None and s_uk["source_kind"] == "unit_key" and s_uk["estimate_s"] == math.ceil(5 * 30.0 * 1.25)
    # Fail-closed on unknown family / corrupt table
    assert p0.suggest_estimate_from_table(tbl, "brand-new-family-20261130") is None
    assert p0.suggest_estimate_from_table({"schema": "bad"}, "ak-demo-cpu-20261130") is None


# ---------------------------------------------------------------------------
# 4. Empirical Stage-Timing Scanners (Synthetic Fixtures)
# ---------------------------------------------------------------------------


def test_synthetic_native_cpu_window_and_loop_run_scanners(tmp_path):
    # Native experiments.db
    sdir = tmp_path / "proof-synthetic"
    sdir.mkdir()
    conn = sqlite3.connect(sdir / "experiments.db")
    conn.execute("CREATE TABLE experiments (status TEXT, recorded_at TEXT, payload TEXT)")
    native_payload = {
        "tail_path_timing": {
            "actor": [{"stage": "propose", "duration_s": 20.0}, {"stage": "author", "duration_s": 30.0}],
            "tail_sessions": [
                {
                    "wait_s": 5.0,
                    "held_s": 100.0,
                    "stages": [
                        {"stage": "gate", "build_s": 40.0, "correctness_s": 20.0},
                        {"stage": "measure", "duration_s": 40.0},
                    ],
                }
            ],
            "total_s": 155.0,
            "outcome": "kept",
            "died_at": None,
        }
    }
    conn.execute("INSERT INTO experiments VALUES (?, ?, ?)", ("kept", "2026-11-12T00:00:00Z", json.dumps(native_payload)))
    conn.execute("INSERT INTO experiments VALUES (?, ?, ?)", ("kept", "2026-11-12T00:01:00Z", "{bad"))
    conn.commit()
    conn.close()
    nat = p0.scan_native_tail_timing(tmp_path)
    assert nat["n_iterations"] == 1 and nat["n_tail_sessions"] == 1
    assert nat["iterations"][0]["build_s"] == 40.0 and nat["iterations"][0]["lock_wait_s"] == 5.0

    # Synthetic cpu-window events (TTL=120s)
    evts = [
        {"owner_pid": 100, "seq": 1, "campaign": "c1", "phase": "planner", "loop_holds_claim": False, "expires_at": "2026-10-05T12:02:00Z"},
        {"owner_pid": 100, "seq": 2, "campaign": "c1", "phase": "author", "loop_holds_claim": False, "expires_at": "2026-10-05T12:02:30Z"},
        {"owner_pid": 100, "seq": 3, "campaign": "c1", "phase": "build_and_measure", "loop_holds_claim": False, "expires_at": "2026-10-05T12:03:10Z"},
        {"owner_pid": 100, "seq": 4, "campaign": "c1", "phase": "build_and_measure", "loop_holds_claim": True, "expires_at": "2026-10-05T12:04:10Z"},
        {"owner_pid": 100, "seq": 5, "campaign": "c1", "phase": "exited", "loop_holds_claim": False, "expires_at": "2026-10-05T12:05:10Z"},
    ]
    (tmp_path / "cpu-window.events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in evts) + "\nnot-json\n", encoding="utf-8"
    )
    cw = p0.scan_cpu_window_iterations(tmp_path)
    assert cw["n_iterations"] == 1 and cw["events_corrupt"] == 1
    it0 = cw["iterations"][0]
    assert it0["propose_s"] == 30.0
    assert it0["author_s"] == 40.0
    assert it0["lock_wait_s"] == 60.0
    assert it0["tail_held_s"] == 180.0  # 12:02:10 -> 12:05:10 (exited uses expire_now=True)

    # Synthetic loop-run.json (W=7 multi-worker)
    lr_dir = tmp_path / "loop-memory" / "run99"
    lr_dir.mkdir(parents=True)
    lr = {
        "workers": 7,
        "pool": {"workers": 7, "wall_seconds": 1000.0, "tail_seconds": 900.0, "superseded": 2},
        "phase_seconds": {
            "proposing a hypothesis": 2000.0,
            "authoring the patch": 1000.0,
            "building and gating": 3300.0,
            "measuring A/B on the device": 700.0,
        },
        "iterations": [{"status": "kept"}] * 40,
    }
    (lr_dir / "loop-run.json").write_text(json.dumps(lr), encoding="utf-8")
    lrs = p0.scan_loop_runs(tmp_path)
    c = lrs["cohorts"]["loop-memory__w7"]
    assert c["n_iterations"] == 40
    assert c["lock_wait_adj_lane_s"] == 3100.0  # 3300 + 700 - 900
    assert c["lock_wait_adj_share_of_lane"] == round(3100.0 / 7000.0, 4)
    assert c["amdahl_tail_split_ceiling_x"] == round(900.0 / 700.0, 3)


# ---------------------------------------------------------------------------
# 5. row_scaffold.py Live Consumption Integration
# ---------------------------------------------------------------------------


def test_row_scaffold_consumes_compiled_estimate_table_and_overrun_flag(tmp_path):
    assert LIVE_ESTIMATE_TABLE.is_file(), "compile akpl_p0_estimate_table.json first"
    rs = _load_row_scaffold()
    tbl = json.loads(LIVE_ESTIMATE_TABLE.read_text(encoding="utf-8"))

    # Pick a real estimable family from the live compiled table
    fam_name, fam_bucket = next(
        (k, v) for k, v in sorted(tbl["families"].items()) if v["n"] >= 3 and v["recommended_estimate_s"]
    )
    hf = tmp_path / "h.md"
    hf.write_text(
        f"- [ ] **AKPL-P0-TEST** test box. model: Qwen 27B. stop-on futility. est {fam_bucket['recommended_estimate_s']} s\n",
        encoding="utf-8",
    )

    # 1. Scaffold via --estimate-table (family lookup)
    rid = f"{fam_name}-20261201"
    rc = rs.main(
        [
            "new",
            rid,
            "--handoff",
            str(hf),
            "--box",
            "AKPL-P0-TEST",
            "--lane",
            "cpu",
            "--regions",
            "0-23",
            "--threads",
            "24",
            "--model",
            "model: Qwen 27B",
            "--root",
            str(tmp_path),
            "--estimate-table",
            str(LIVE_ESTIMATE_TABLE),
            "--futility",
            "stop on no gain",
        ]
    )
    assert rc == 0
    row_dir = tmp_path / rid
    spec = json.loads((row_dir / "spec.json").read_text(encoding="utf-8"))
    assert spec["estimate_s"] == fam_bucket["recommended_estimate_s"]
    assert spec["overrun_threshold_s"] == fam_bucket["overrun_threshold_s"]
    assert spec["overrun_factor"] == 1.5
    assert spec["estimate_source"] == f"estimate_table:family:{fam_name}"
    assert rs.lint(str(row_dir), str(hf)) == []

    # 2. Scaffold via --estimate-table with --unit-key fallback + --units scaling
    uk_bucket = tbl["by_unit_key"]["unit_id"]
    expected_scaled = math.ceil(4 * uk_bucket["per_unit_p75_s"] * 1.25)
    hf2 = tmp_path / "h2.md"
    hf2.write_text(
        f"- [ ] **AKPL-P0-UK** test uk. model: A3B. stop-on answer. est {expected_scaled} s\n",
        encoding="utf-8",
    )
    rid_uk = "brand-new-akpl-p0-family-20261201"
    rc2 = rs.main(
        [
            "new",
            rid_uk,
            "--handoff",
            str(hf2),
            "--box",
            "AKPL-P0-UK",
            "--lane",
            "cpu",
            "--regions",
            "0-23",
            "--threads",
            "24",
            "--units",
            "4",
            "--unit-key",
            "unit_id",
            "--model",
            "model: A3B",
            "--root",
            str(tmp_path),
            "--estimate-table",
            str(LIVE_ESTIMATE_TABLE),
            "--futility",
            "stop on no gain",
        ]
    )
    assert rc2 == 0
    spec2 = json.loads((tmp_path / rid_uk / "spec.json").read_text(encoding="utf-8"))
    assert spec2["estimate_s"] == expected_scaled
    assert spec2["overrun_threshold_s"] == math.ceil(expected_scaled * 1.5)
    assert spec2["estimate_source"] == "estimate_table:unit_key:unit_id"
    assert spec2["unit_key"] == "unit_id"
    assert rs.lint(str(tmp_path / rid_uk), str(hf2)) == []

    # 3. Unknown family without eligible unit_key -> refused cleanly, no directory left
    rid_miss = "totally-unknown-xyz-20261201"
    rc3 = rs.main(
        [
            "new",
            rid_miss,
            "--handoff",
            str(hf2),
            "--box",
            "AKPL-P0-UK",
            "--lane",
            "cpu",
            "--regions",
            "0-23",
            "--threads",
            "24",
            "--model",
            "model: A3B",
            "--root",
            str(tmp_path),
            "--estimate-table",
            str(LIVE_ESTIMATE_TABLE),
            "--futility",
            "stop on no gain",
        ]
    )
    assert rc3 == 1
    assert not (tmp_path / rid_miss).exists()

    # 4. --check-overrun CLI + Python helper
    assert rs.classify_overrun(200.0, 100.0)["overrun_flag"] is True
    assert rs.main(["--check-overrun", "150", "100"]) == 0
    assert rs.main(["--check-overrun", "151", "100"]) == 1
    assert rs.main(["--check-overrun", "notnum", "100"]) == 2


# ---------------------------------------------------------------------------
# 6. Live Compiled Artifacts, Hygiene, and D9 Patch Verification
# ---------------------------------------------------------------------------


def test_live_estimate_table_receipt_hygiene_and_d9_patch():
    assert LIVE_ESTIMATE_TABLE.is_file()
    assert LIVE_RECEIPT.is_file()
    assert LIVE_D9_PATCH.is_file()

    tbl_txt = LIVE_ESTIMATE_TABLE.read_text(encoding="utf-8")
    rec_txt = LIVE_RECEIPT.read_text(encoding="utf-8")
    assert "/tmp/" not in tbl_txt
    assert "/tmp/" not in rec_txt

    tbl = json.loads(tbl_txt)
    rec = json.loads(rec_txt)
    assert p0.check_json_hygiene(tbl) == []
    assert p0.check_json_hygiene(rec) == []

    # Live compiled table invariants
    assert tbl["schema"] == p0.ESTIMATE_TABLE_SCHEMA
    assert tbl["summary"]["usable_runs"] >= 1000
    assert tbl["summary"]["families_estimable_ge_min"] >= 50
    assert tbl["summary"]["unit_keys_estimable_ge_min"] >= 10
    assert "unit_id" in tbl["by_unit_key"] and tbl["by_unit_key"]["unit_id"]["n"] >= 100

    # Live receipt invariants: >= 30 real iterations of stage timings verified
    assert rec["schema"] == p0.RECEIPT_SCHEMA
    iters = rec["ak_tail_split_go_no_go"]["iteration_counts"]
    assert iters["meets_30_iteration_threshold"] is True
    assert iters["tier2_cpu_window_per_iteration"] >= 30
    assert iters["tier3_loop_run_single_iteration"] >= 30
    assert iters["tier3_loop_run_all_iterations"] >= 30
    assert rec["inference_executed"] is False

    # D9 patch applies cleanly against /workspace HEAD without touching scripts/coordination/**
    chk = subprocess.run(
        ["git", "-C", str(WORKSPACE_ROOT), "apply", "--check", str(LIVE_D9_PATCH)],
        capture_output=True,
        text=True,
    )
    assert chk.returncode == 0, chk.stderr

    # Verify scripts/coordination/rowflow/ files remain clean in git
    diff = subprocess.run(
        [
            "git",
            "-C",
            str(WORKSPACE_ROOT),
            "diff",
            "--name-only",
            "--",
            "scripts/coordination/rowflow/estimate_history.py",
            "scripts/coordination/rowflow/mk_ak_row.py",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert diff.stdout.strip() == ""
    assert sys.version_info >= (3, 10)
