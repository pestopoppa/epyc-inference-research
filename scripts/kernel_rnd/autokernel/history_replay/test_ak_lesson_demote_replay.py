"""Unit tests for AK-LESSON-DEMOTE-1 offline journal replay."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from . import ak_lesson_demote_replay as r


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
                "ggml.cu", "sym", stmt, "fals", st, None, None, None, rsn, None, "{}",
            ),
        )
    con.commit()
    con.close()


def test_gate_backed_negatives_never_demoted_and_reproposals_tracked(tmp_path: Path) -> None:
    ak_root = tmp_path / "ak"
    lm = ak_root / "loop-memory"
    lm.mkdir(parents=True)
    (lm / "journal").mkdir()
    (lm / "journal" / "events.jsonl").write_text("", encoding="utf-8")
    (lm / "inbox").mkdir()
    (lm / "inbox" / "01-seed.md").write_text("# seed\nNever repeat akm-seed-neg.\n", encoding="utf-8")

    repo_ak = tmp_path / "repo_ak"
    (repo_ak / "loop" / "seeds").mkdir(parents=True)
    (repo_ak / "loop" / "program.md").write_text("# strategy\n", encoding="utf-8")
    (repo_ak / "loop" / "seeds" / "negatives.json").write_text(
        json.dumps({"records": [{"mechanism_id": "akm-seed-neg", "op_family": "x", "device": "gpu", "shape_class": {"n": 1}}]}),
        encoding="utf-8",
    )

    # Epoch with:
    # 0: gate-backed measured_null (must NEVER be demoted)
    # 1: prose refusal on akm-prose-1 (demotable after 5 unused steps)
    # 2..6: 5 unrelated iterations (akm-other-*) -> akm-prose-1 gets demoted at step 6
    # 7: re-proposal of akm-prose-1 -> counts as false_demotion_reproposal under unused_5!
    rows = [
        ("ep1", "2026-10-01T00:00:00Z", "a0", "akm-gate-neg", "measured_null", "gate neg", "measured null"),
        ("ep1", "2026-10-01T00:01:00Z", "a1", "akm-prose-1", "refused_at_formation", "prose lesson 1", "refused prose"),
    ]
    for i in range(2, 7):
        rows.append(
            ("ep1", f"2026-10-01T00:0{i}:00Z", f"a{i}", f"akm-other-{i}", "abstained", f"other {i}", f"abstained {i}")
        )
    rows.append(
        ("ep1", "2026-10-01T00:07:00Z", "a7", "akm-prose-1", "kept", "reproposed prose 1", "")
    )
    _init_db(lm / "experiments.db", rows)

    res1 = r.run_replay(ak_root=ak_root, repo_autokernel=repo_ak)
    res2 = r.run_replay(ak_root=ak_root, repo_autokernel=repo_ak)
    assert res1 == res2  # deterministic
    assert res1["gate_backed_negative_protection"]["gate_backed_negatives_demoted_any_arm"] == 0
    assert res1["explicit_lesson_audit"]["sufficient_explicit_lesson_retrieval_history"] is False
    assert res1["acceptance_rule"]["verdict"] == "NO-GO"

    arms = {a["arm_id"]: a for a in res1["proxy_bundle_replay"]["arms"]}
    assert arms["unused_5"]["bundle_chars_saved_total"] > 0
    assert arms["unused_5"]["false_demotion_reproposals"] == 1
    assert arms["unused_5"]["proposal_keep_rate_absent"]["keeps"] == 1
    assert arms["unused_5"]["proposal_keep_rate_absent"]["total"] == 1
    # utility_gated(n=2, beta=0.0) never demotes a lesson retrieved 0 times -> 0 chars saved
    assert arms["utility_gated_n2_beta0.0"]["bundle_chars_saved_total"] == 0
    assert arms["utility_gated_n2_beta0.0"]["false_demotion_reproposals"] == 0


def test_utility_gated_demotes_repeated_low_utility_prose(tmp_path: Path) -> None:
    ak_root = tmp_path / "ak"
    lm = ak_root / "loop-memory"
    lm.mkdir(parents=True)
    repo_ak = tmp_path / "repo_ak"
    (repo_ak / "loop" / "seeds").mkdir(parents=True)
    (repo_ak / "loop" / "program.md").write_text("# strategy\n", encoding="utf-8")
    (repo_ak / "loop" / "seeds" / "negatives.json").write_text(json.dumps({"records": []}), encoding="utf-8")

    # a0 creates prose for akm-x; a1 and a2 also match akm-x and fail (2 uses, 0 keeps -> keep-rate 0.0 <= 0.0)
    # -> utility_gated(n=2, beta=0.0) demotes a0 after a2; a3 saves chars and triggers 1 reproposal.
    rows = [
        ("ep1", "2026-10-01T00:00:00Z", "a0", "akm-x", "refused_at_formation", "x0", "refused x0"),
        ("ep1", "2026-10-01T00:01:00Z", "a1", "akm-x", "patch_rejected", "x1", "patch rejected"),
        ("ep1", "2026-10-01T00:02:00Z", "a2", "akm-x", "abstained", "x2", "abstained"),
        ("ep1", "2026-10-01T00:03:00Z", "a3", "akm-x", "abstained", "x3", "abstained"),
    ]
    _init_db(lm / "experiments.db", rows)

    res = r.run_replay(ak_root=ak_root, repo_autokernel=repo_ak)
    arms = {a["arm_id"]: a for a in res["proxy_bundle_replay"]["arms"]}
    assert arms["utility_gated_n2_beta0.0"]["demotions_triggered"] >= 1
    assert arms["utility_gated_n2_beta0.0"]["bundle_chars_saved_total"] > 0
    assert arms["utility_gated_n2_beta0.0"]["false_demotion_reproposals"] == 1
