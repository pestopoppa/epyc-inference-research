"""Unit tests for DEPTH-ENV-1 envelope assembly and TD-32 post-E18 omega sweep."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = RESEARCH_ROOT / "scripts" / "analysis"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

import depth_env_1_envelope as env_mod  # noqa: E402
import td32_post_e18_omega_sweep as td32_mod  # noqa: E402

STANDALONE_12_TO_19_DIGITS_RE = re.compile(r"(?<![0-9A-Za-z_.-])[0-9]{12,19}(?![0-9A-Za-z_.-])")


def _assert_receipt_hygiene(path: Path) -> dict:
    assert path.exists(), f"Missing receipt: {path}"
    raw = path.read_text(encoding="utf-8")
    assert "/tmp/" not in raw, f"Found forbidden /tmp/ substring in {path}"
    matches = STANDALONE_12_TO_19_DIGITS_RE.findall(raw)
    assert not matches, f"Found standalone 12-19 digit strings in {path}: {matches[:5]}"
    return json.loads(raw)


def test_depth_env_1_assemble_and_era_separation() -> None:
    payload = env_mod.assemble_envelope(RESEARCH_ROOT)
    assert payload["schema"] == "epyc.depth_env_1_envelope.v1"
    assert payload["task_id"] == "DEPTH-ENV-1"
    assert payload["target_depths"] == ["1k", "16k", "32k", "48k", "64k", "128k"]

    rows = payload["rows"]
    row_ids = {r["row_id"] for r in rows}
    assert "q38fn-cpu-48t-e22-c27r3" in row_ids
    assert "q38fn-cpu-96t-e22" in row_ids
    assert "q38fn-cpu-48t-prereset" in row_ids
    assert "a3b-cpu-24t-e22" in row_ids
    assert "a3b-cpu-48t-e22" in row_ids
    assert "27b-q8-mi210-e22" in row_ids
    assert "q38fn-hybrid-mi210-16t-e22" in row_ids

    for row in rows:
        row_era = row["era"]
        for depth in env_mod.TARGET_DEPTHS:
            cell = row["cells"][depth]
            assert cell["era"] == row_era
            if cell["status"] in (env_mod.UNMEASURED_E22, env_mod.UNMEASURED_PRE_RESET):
                assert cell["pp_tps"] is None
                assert cell["tg_tps"] is None
                assert cell["source_commit"] is None
                assert cell["binary_id"] is None
                assert cell["source_receipt"] is None
            else:
                assert cell["source_commit"]
                assert cell["binary_id"]
                assert cell["source_receipt"]
                assert (cell["pp_tps"] is not None) or (cell["tg_tps"] is not None)

    # Specifically confirm unmeasured E22 cells are never fabricated
    q38fn_e22 = next(r for r in rows if r["row_id"] == "q38fn-cpu-48t-e22-c27r3")
    assert q38fn_e22["cells"]["48k"]["status"] == env_mod.UNMEASURED_E22
    assert q38fn_e22["cells"]["128k"]["status"] == env_mod.UNMEASURED_E22
    assert q38fn_e22["cells"]["32k"]["tg_tps"] == 18.01
    assert q38fn_e22["cells"]["64k"]["tg_tps"] == 18.02

    # Pre-reset 128k lives only in its explicitly labeled pre-reset row
    q38fn_pre = next(r for r in rows if r["row_id"] == "q38fn-cpu-48t-prereset")
    assert q38fn_pre["era"] == env_mod.PRE_RESET_ERA
    assert q38fn_pre["cells"]["128k"]["status"] == "MEASURED"
    assert q38fn_pre["cells"]["128k"]["source_commit"] == "b0ba1d427"

    md = payload["markdown_table"]
    assert "| Model | Topology | Era |" in md
    assert "UNMEASURED_E22" in md
    assert "flag change" not in md.lower()


def test_depth_env_1_receipt_hygiene() -> None:
    receipt_path = RESEARCH_ROOT / "data" / "c26-campaign-20261130" / "DEPTH-ENV-1-ENVELOPE.json"
    doc = _assert_receipt_hygiene(receipt_path)
    assert doc["summary"]["row_count"] >= 10
    assert doc["summary"]["e22_unmeasured_cells"] > 0
    assert doc["summary"]["e22_measured_cells"] > 0


def test_td32_parse_utc_subsecond_boundary() -> None:
    boundary = td32_mod.parse_utc(td32_mod.E18_BOUNDARY_ISO)
    after_subsec = td32_mod.parse_utc("2026-09-24T10:02:39.500000+00:00")
    equal_ts = td32_mod.parse_utc("2026-09-24T10:02:39+00:00")
    before_ts = td32_mod.parse_utc("2026-09-24T10:02:38.999999+00:00")
    assert boundary is not None and after_subsec is not None
    assert after_subsec > boundary
    assert equal_ts == boundary
    assert before_ts < boundary


def test_td32_duration_normalized_cost() -> None:
    assert td32_mod.duration_normalized_cost(1.5, p50_s=2.0, p90_s=12.0) == 0.0
    assert td32_mod.duration_normalized_cost(2.0, p50_s=2.0, p90_s=12.0) == 0.0
    assert abs(td32_mod.duration_normalized_cost(7.0, p50_s=2.0, p90_s=12.0) - 0.5) < 1e-9
    assert td32_mod.duration_normalized_cost(15.0, p50_s=2.0, p90_s=12.0) == 1.0
    assert td32_mod.duration_normalized_cost(5.0, p50_s=5.0, p90_s=5.0) == 0.0


def _create_synthetic_episodic_db(
    db_path: Path,
    *,
    n_post_e18_routing: int,
    n_post_e18_retired: int = 2,
    n_pre_e18_routing: int = 5,
    n_legacy_routing: int = 4,
) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE memories (
                id TEXT PRIMARY KEY,
                embedding_idx INTEGER NOT NULL,
                action TEXT NOT NULL,
                action_type TEXT NOT NULL,
                context TEXT NOT NULL,
                outcome TEXT,
                q_value REAL DEFAULT 0.5,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                update_count INTEGER DEFAULT 0,
                model_id TEXT,
                assigned_role TEXT,
                sub_decision TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE memories_appendonly_legacy (
                id TEXT PRIMARY KEY,
                embedding_idx INTEGER NOT NULL,
                action TEXT NOT NULL,
                action_type TEXT NOT NULL,
                context TEXT NOT NULL,
                outcome TEXT,
                q_value REAL DEFAULT 0.5,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                update_count INTEGER DEFAULT 0
            )
            """
        )
        idx = 0
        for i in range(n_pre_e18_routing):
            conn.execute(
                "INSERT INTO memories VALUES (?, ?, 'frontdoor', 'routing', '{}', 'success', 0.8, ?, ?, 1, NULL, NULL, NULL)",
                (f"pre-{i}", idx, "2026-09-20T00:00:00+00:00", "2026-09-20T00:00:00+00:00"),
            )
            idx += 1
        for i in range(n_post_e18_routing):
            action = "frontdoor:repl" if i % 2 == 0 else "architect_critic"
            conn.execute(
                "INSERT INTO memories VALUES (?, ?, ?, 'routing', '{}', 'success', ?, ?, ?, 1, NULL, NULL, NULL)",
                (
                    f"post-{i}",
                    idx,
                    action,
                    0.75 + 0.002 * (i % 20),
                    "2026-10-01T12:00:00+00:00",
                    "2026-10-01T12:00:00+00:00",
                ),
            )
            idx += 1
        for i in range(n_post_e18_retired):
            conn.execute(
                "INSERT INTO memories VALUES (?, ?, 'architect_coding', 'routing', '{}', 'success', 0.9, ?, ?, 1, NULL, NULL, NULL)",
                (f"retired-{i}", idx, "2026-10-01T12:00:00+00:00", "2026-10-01T12:00:00+00:00"),
            )
            idx += 1
        for i in range(n_legacy_routing):
            conn.execute(
                "INSERT INTO memories_appendonly_legacy VALUES (?, ?, 'worker_general', 'routing', '{}', 'success', 0.9, ?, ?, 0)",
                (f"leg-{i}", i, "2026-07-22T00:00:00+00:00", "2026-07-22T00:00:00+00:00"),
            )
        conn.commit()
    finally:
        conn.close()


def test_td32_stop_on_futility_and_complete_branches(tmp_path: Path) -> None:
    small_db = tmp_path / "small.db"
    _create_synthetic_episodic_db(small_db, n_post_e18_routing=44)
    small_report = td32_mod.build_td32_report(db_path=small_db, orch_root=tmp_path)
    assert small_report["verdict"] == "STOP_FUTILITY_INSUFFICIENT_POST_E18_ROWS"
    assert small_report["post_e18_sweep"]["executed"] is False
    audit = small_report["episodic_db_audit"]
    assert audit["post_e18_qualifying_routing_rows"] == 44
    assert audit["post_e18_excluded_nonlineup_routing_rows"] == 2
    assert audit["pre_e18_excluded_rows_all_tables"] == 9
    assert len(small_report["synthetic_control"]["sweeps"]) == 5

    large_db = tmp_path / "large.db"
    _create_synthetic_episodic_db(large_db, n_post_e18_routing=55)
    large_report = td32_mod.build_td32_report(db_path=large_db, orch_root=tmp_path)
    assert large_report["verdict"] == "COMPLETE"
    assert large_report["post_e18_sweep"]["executed"] is True
    assert len(large_report["post_e18_sweep"]["sweeps"]) == 5


def test_td32_synthetic_control_monotonicity() -> None:
    baselines = td32_mod.load_rtg_dur_1_baselines(td32_mod.DEFAULT_ORCH_ROOT)
    syn = td32_mod.build_synthetic_control(baselines)
    sweeps = syn["sweeps"]
    assert [s["omega_perf"] for s in sweeps] == [0.0, 0.25, 0.5, 0.75, 1.0]
    # Quality and normalized cost should shift monotonically upward from omega=0 to omega=1
    assert sweeps[0]["mean_q"] < sweeps[-1]["mean_q"]
    assert sweeps[0]["mean_normalized_cost"] < sweeps[-1]["mean_normalized_cost"]
    assert any(s["pareto_frontier"] for s in sweeps)


def test_td32_live_receipt_and_hygiene() -> None:
    receipt_path = RESEARCH_ROOT / "data" / "c26-campaign-20261130" / "TD-32-POST-E18-OMEGA-SWEEP.json"
    doc = _assert_receipt_hygiene(receipt_path)
    assert doc["verdict"] == "STOP_FUTILITY_INSUFFICIENT_POST_E18_ROWS"
    assert doc["episodic_db_audit"]["post_e18_qualifying_routing_rows"] == 44
    assert doc["episodic_db_audit"]["total_rows_all_tables"] == 745433
    assert doc["episodic_db_audit"]["pre_e18_excluded_rows_all_tables"] == 745310
    assert doc["post_e18_sweep"]["executed"] is False
    assert doc["reference_controls_pre_e18"]["eligible_decisions"] > 0
