"""Unit tests for history_replay.ak_keep_timing_report (synthetic store fixture)."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3

from autokernel.history_replay import ak_keep_timing_report as ktr


def _touch(path: Path, ts: float, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    os.utime(path, (ts, ts))


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def test_native_scan_and_forensic_reconstruction_on_fixture(tmp_path: Path):
    store = tmp_path / "campaigns" / "ak-ds41-cpu-decode-20260923" / "store"
    store.mkdir(parents=True)
    head = "a" * 40
    t0 = 1_760_000_000.0
    _touch(store / "codegen" / f"{head}.llama_cpu.deadbeef.json", t0, "{}")
    _touch(store / "cpu-profiles" / "cap.json", t0 + 250.0, json.dumps({
        "schema": "epyc.autokernel.loop_cpu_profile_capture.v1",
        "phases": [{}, {"samples": {"symbol_periods": [
            {"dso": "libggml-cpu.so", "symbol": "ggml_vec_dot_q4_K_q8_K", "period": 900},
        ]}}],
    }))
    _touch(store / "node-profiles" / "np.json", t0 + 500.0, json.dumps({
        "schema": "epyc.autokernel.loop_node_profile.v1",
        "cache_key": {"anchor_commit": head},
    }))
    db = sqlite3.connect(store / "experiments.db")
    db.execute(
        "CREATE TABLE experiments (attempt_id TEXT, recorded_at TEXT, status TEXT, "
        "mechanism_id TEXT, payload TEXT)"
    )
    db.execute(
        "INSERT INTO experiments VALUES (?,?,?,?,?)",
        ("g1", _iso(t0 + 110.0), "anchor_verified", "anchor-aa-guard", json.dumps({
            "status": "anchor_verified",
            "anchor_guard": {
                "champion_commit": head,
                "aa_skipped": "previous A/A passed 20 min ago",
                "pairs": 0,
            },
        })),
    )
    db.execute(
        "INSERT INTO experiments VALUES (?,?,?,?,?)",
        ("k1", _iso(t0 + 505.0), "kept", "akm-test", json.dumps({
            "status": "kept",
            "champion_head": head,
        })),
    )
    db.commit()
    db.close()

    native = ktr.scan_native_keep_timing(tmp_path)
    assert native["stores_scanned"] == 1
    assert native["total_kept_rows"] == 1
    assert native["aggregate_summary"]["keeps_timed"] == 0
    assert native["aggregate_summary"]["keeps_untimed"] == 1

    forensic = ktr.reconstruct_store_keep_timing(store, label="ds41-main")
    assert forensic["reconstructed_keeps"] == 1
    stages = forensic["keep_timing_summarize"]["stages"]
    assert stages["anchor_build_and_guard_digest"]["median_s"] == 110.0
    assert stages["anchor_guard_aa"]["skipped"] == 1
    assert stages["reprofile_cpu"]["median_s"] == 140.0
    assert stages["node_reprofile"]["median_s"] == 250.0
    assert stages["post_reprofile_tail_and_commit"]["median_s"] == 5.0
