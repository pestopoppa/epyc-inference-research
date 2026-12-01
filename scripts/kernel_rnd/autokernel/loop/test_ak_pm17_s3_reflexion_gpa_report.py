"""AK-PM-17-S3: offline tests reporting reflexion diagnosis_accuracy beside GPA estimate-vs-achieved."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace as NS

from scripts.kernel_rnd.autokernel import c4_rule_telemetry as c4
from scripts.kernel_rnd.autokernel.loop import loop, reflexion, status


def _cmp(effect: float, decisive: bool, floor: float = 0.5):
    return NS(effect=effect, noise_floor_pct=floor, decisive=decisive)


def _attempt_with_expected(direction: str, min_effect: float | None, effect: float,
                           decisive: bool, *, row_status: str = "kept") -> dict:
    hyp = loop.Hypothesis(
        mechanism_id="akm-test",
        statement="test statement",
        falsifier="test falsifier",
        target_surface="ggml/src/ggml-cuda/mmq.cu",
        target_symbol="mmq_kernel",
        expected_outcome={"direction": direction, "min_effect_fraction": min_effect},
    )
    cmp_obj = loop.bench.Comparison(
        surface="tg128",
        anchor_samples=[100.0],
        candidate_samples=[100.0 * (1.0 + effect)],
        effect=effect,
        estimator="median_over_median",
        pairs=5,
        noise_floor_pct=0.5,
        residency={"invocations": 1, "resident": 1},
    )
    if not decisive:
        # Ensure Outcome.to_attempt preserves decisive=False when inside floor
        cmp_obj = loop.bench.Comparison(
            surface="tg128",
            anchor_samples=[100.0],
            candidate_samples=[100.0 * (1.0 + effect)],
            effect=effect,
            estimator="median_over_median",
            pairs=5,
            noise_floor_pct=5.0,
            residency={"invocations": 1, "resident": 1},
        )
    return loop.Outcome(row_status, hyp, comparison=cmp_obj).to_attempt()


def test_combined_report_side_by_side_from_reflexion_and_c4_fold():
    rows = [
        _attempt_with_expected("improve", 0.02, 0.05, True, row_status="kept"),
        _attempt_with_expected("improve", 0.05, 0.02, True, row_status="kept"),
        {"status": "measured_null", "reflexion": reflexion.build(_cmp(0.0, False), "measured_null")},
        {"status": "legacy_no_reflexion"},
    ]
    records = [
        *c4.records_for_run("r1", "t1", ["rule-a", "rule-b"], {"rule-a": 2.0}, 2.2),
        *c4.records_for_run("r1", "t2", ["rule-a", "rule-b"], {"rule-a": 1.8, "rule-b": 1.1}, 1.2),
    ]
    report = reflexion.diagnosis_and_estimate_report(rows, c4_records=records)

    assert report["schema"] == reflexion.REPORT_SCHEMA
    diag = report["diagnosis_accuracy"]
    assert diag["rows"] == 3
    assert diag["known"] == 2
    assert diag["correct"] == 1
    assert diag["accuracy"] == 0.5
    assert abs(diag["coverage"] - (2.0 / 3.0)) < 1e-9

    est = report["estimate_vs_achieved"]
    assert est["status"] == "present"
    assert est["n"] == 3
    expected_errs = [abs(2.0 - 2.2) / 2.2, abs(1.8 - 1.2) / 1.2, abs(1.1 - 1.2) / 1.2]
    assert abs(est["mean_rel_error"] - (sum(expected_errs) / 3)) < 1e-9
    assert abs(est["worst_rel_error"] - max(expected_errs)) < 1e-9
    assert "rule-a" in est["rules"]
    assert "rule-b" in est["rules"]

    rendered = reflexion.format_report(report)
    assert "diagnosis_accuracy: 50.0%" in rendered
    assert "estimate_vs_achieved [present]" in rendered


def test_backward_compatibility_when_fields_absent_or_undeclared():
    # Legacy rows without reflexion + no C4 telemetry: never invent 0 declared or fake rates.
    report_empty = reflexion.diagnosis_and_estimate_report([{"status": "kept"}, {"status": "abstained"}])
    assert report_empty["diagnosis_accuracy"] == {
        "rows": 0, "known": 0, "correct": 0, "accuracy": None, "coverage": None,
    }
    assert report_empty["estimate_vs_achieved"]["status"] == "absent"
    assert report_empty["estimate_vs_achieved"]["n"] == 0
    assert report_empty["estimate_vs_achieved"]["mean_rel_error"] is None
    assert report_empty["estimate_vs_achieved"]["worst_rel_error"] is None

    # Reflexion rows with undeclared expected_outcome -> coverage=0.0, accuracy=None
    undeclared_rows = [
        {"reflexion": reflexion.build(_cmp(0.03, True), "kept")},
        {"reflexion": reflexion.build(_cmp(0.0, False), "measured_null")},
    ]
    # C4 records where downstream_speedup is None (failed run) -> status="empty", n=0
    unmeasured_c4 = c4.records_for_run("r1", "t1", ["rule-a"], {"rule-a": 1.5}, None)
    report_undeclared = reflexion.diagnosis_and_estimate_report(
        undeclared_rows, c4_records=unmeasured_c4)
    assert report_undeclared["diagnosis_accuracy"] == {
        "rows": 2, "known": 0, "correct": 0, "accuracy": None, "coverage": 0.0,
    }
    assert report_undeclared["estimate_vs_achieved"]["status"] == "empty"
    assert report_undeclared["estimate_vs_achieved"]["n"] == 0
    assert report_undeclared["estimate_vs_achieved"]["mean_rel_error"] is None
    assert report_undeclared["estimate_vs_achieved"]["worst_rel_error"] is None


def test_malformed_c4_telemetry_is_observe_only_and_never_raises(tmp_path: Path):
    bad_jsonl = tmp_path / "c4-rule-telemetry.jsonl"
    bad_jsonl.write_text("{corrupt json\n", encoding="utf-8")

    rows = [_attempt_with_expected("improve", 0.01, 0.04, True)]
    report = reflexion.diagnosis_and_estimate_report(rows, c4_telemetry_paths=[bad_jsonl])

    assert report["diagnosis_accuracy"]["accuracy"] == 1.0
    assert report["estimate_vs_achieved"]["status"] == "error"
    assert report["estimate_vs_achieved"]["n"] == 0
    assert report["estimate_vs_achieved"]["mean_rel_error"] is None
    assert "TelemetryError" in report["estimate_vs_achieved"]["error"]


def test_status_write_reports_reflexion_gpa_and_autodiscovers_c4_jsonl(tmp_path: Path):
    store = tmp_path / "store"
    store.mkdir()
    c4_path = store / "c4-rule-telemetry.jsonl"
    recs = c4.records_for_run("run-1", "task-1", ["rule-a"], {"rule-a": 1.4}, 1.2)
    c4.append_records(c4_path, recs)

    outcomes = [
        _attempt_with_expected("improve", 0.02, 0.04, True),
        _attempt_with_expected("no_change", None, 0.001, False, row_status="measured_null"),
    ]
    status.write(
        store,
        state="complete",
        epoch="e" * 64,
        campaign_id="ak-loop",
        anchor_commit="a" * 40,
        surface="tg128",
        pairs=5,
        noise_floor_pct=0.5,
        outcomes=outcomes,
    )
    body = status.read(store)
    assert body is not None
    rg = body["reflexion_gpa"]
    assert rg["schema"] == reflexion.REPORT_SCHEMA
    assert rg["diagnosis_accuracy"] == {
        "rows": 2, "known": 2, "correct": 2, "accuracy": 1.0, "coverage": 1.0,
    }
    est = rg["estimate_vs_achieved"]
    assert est["status"] == "present"
    assert est["n"] == 1
    assert abs(est["mean_rel_error"] - (abs(1.4 - 1.2) / 1.2)) < 1e-9
    assert abs(est["worst_rel_error"] - (abs(1.4 - 1.2) / 1.2)) < 1e-9


def test_cli_reports_from_experiments_db_and_c4_jsonl(tmp_path: Path, capsys):
    store = tmp_path / "store"
    store.mkdir()
    db_path = store / "experiments.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE experiments (payload TEXT)")
    attempt = _attempt_with_expected("improve", 0.01, 0.05, True)
    conn.execute("INSERT INTO experiments (payload) VALUES (?)", (json.dumps(attempt),))
    conn.execute("INSERT INTO experiments (payload) VALUES (?)", (json.dumps({"status": "legacy"}),))
    conn.commit()
    conn.close()

    c4_path = store / "c4-rule-telemetry.jsonl"
    c4.append_records(c4_path, c4.records_for_run("r", "t", ["r1"], {"r1": 1.5}, 1.5))

    rc = reflexion.main([str(store), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["diagnosis_accuracy"] == {
        "rows": 1, "known": 1, "correct": 1, "accuracy": 1.0, "coverage": 1.0,
    }
    assert out["estimate_vs_achieved"]["status"] == "present"
    assert out["estimate_vs_achieved"]["worst_rel_error"] == 0.0
