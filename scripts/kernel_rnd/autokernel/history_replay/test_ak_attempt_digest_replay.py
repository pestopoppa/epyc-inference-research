"""Unit tests for AK-ATTEMPT-DIGEST-1 offline journal replay."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from . import ak_attempt_digest_replay as r


def _init_db(db_path: Path, rows: list[tuple]) -> None:
    con = sqlite3.connect(db_path)
    con.execute(
        """
        CREATE TABLE experiments (
            attempt_id TEXT PRIMARY KEY,
            recorded_at TEXT NOT NULL,
            campaign_id TEXT NOT NULL,
            deployment TEXT,
            epoch_sha256 TEXT NOT NULL,
            hypothesis_id TEXT,
            mechanism_id TEXT,
            target_surface TEXT,
            target_symbol TEXT,
            statement TEXT,
            falsifier TEXT,
            status TEXT NOT NULL,
            effect_fraction REAL,
            exact_effect REAL,
            target_effect REAL,
            refusal_reason TEXT,
            result_sha256 TEXT,
            payload TEXT NOT NULL
        )
        """
    )
    for idx, (ep, ts, aid, mech, st, stmt, rsn) in enumerate(rows):
        con.execute(
            "INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                aid, ts, "ak-loop", "dep", ep, f"h{idx}", mech,
                "ggml.cu", "sym", stmt, "fals", st, 0.001, None, None, rsn, None, "{}",
            ),
        )
    con.commit()
    con.close()


def test_replay_measures_real_bundles_and_respects_budget(tmp_path: Path) -> None:
    ak_root = tmp_path / "ak"
    lm = ak_root / "loop-memory"
    lm.mkdir(parents=True)
    rows = []
    for i in range(22):
        st = "regression" if i % 2 == 0 else "measured_null"
        rsn = "regression on A/B" if st == "regression" else None
        rows.append((
            "ep1",
            f"2026-10-01T00:{i:02d}:00Z",
            f"a-{i:03d}",
            f"akm-mech-{i:02d}",
            st,
            f"Attempt {i} testing vector width adjustment for decode path",
            rsn,
        ))
    _init_db(lm / "experiments.db", rows)

    res = r.run_replay(ak_root=ak_root)
    assert res["task_id"] == "AK-ATTEMPT-DIGEST-1"
    assert res["journal_digest"]["iterations_replayed"] == 22
    cmp_ = res["comparison"]
    assert cmp_["attempts_visible_after"] > cmp_["attempts_visible_before"]
    assert cmp_["attempts_visible_after_max"] == 21
    assert cmp_["growth_pct"] <= 10.0
    assert res["invariants"]["budget_met"] is True
    assert res["invariants"]["digest_sentence_violations"] == 0
    assert res["invariants"]["missing_attempt_files"] == 0

    out_path = tmp_path / "out.json"
    assert r.main(["--autokernel-root", str(ak_root), "--out", str(out_path)]) == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["comparison"] == cmp_
