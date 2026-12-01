#!/usr/bin/env python3
"""AK-EVAL-KEEPTIME: offline keep-path timing reader & retrospective gate replay.

Read-only tool over AutoKernel campaign stores (``experiments.db`` + sidecars):

1. **Tier 1 (Native ``keep_path_timing``):** runs ``keep_timing.read_store`` +
   ``keep_timing.summarize`` across every ``experiments.db`` under the autokernel
   root, reporting exact timed vs untimed keep counts and schema provenance.
2. **Tier 2 (Forensic sidecar + DB timestamp reconstruction):** because
   ``keep_timing.py`` landed (``2fd17033f``, 2026-11-07) after the last real
   kept row across all 13 stores (2026-10-08), reconstructs per-stage wall
   durations for every real source keep from immutable commit-linked DB rows
   (``anchor_verified`` / ``anchor_guard_excursion``, ``champion_vs_production``,
   ``kept``) and store sidecars (``codegen/``, ``cpu-profiles/``,
   ``node-profiles/``, ``accumulator-comparisons/``, ``serving/bundle-*.json``),
   projects them into ``keep_timing.SCHEMA`` payloads, and aggregates them via
   ``keep_timing.summarize``.
3. **Retrospective ``reprofile_gate`` replay:** evaluates the hardened
   ``autokernel.reprofile_gate.evaluate`` against every retained real CPU keep
   ``.patch`` diff and its immediately preceding ``cpu-profiles`` top-12
   hotspot inventory, quantifying exact skip/reprofile splits and reprofile wall
   savings.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import statistics
import sys
from typing import Any

from .. import reprofile_gate
from ..loop import keep_timing

DEFAULT_AUTOKERNEL_ROOT = Path("/mnt/raid0/llm/autokernel")

STORE_LABELS = {
    "campaigns/ak-ds41-cpu-decode-20260923/store": "ds41-main",
    "campaigns/ak-ds41-cpu-decode-20260923/store-b0ba1d427": "ds41-b0ba",
    "campaigns/ak-q38fn-cpu-decode-20261003/store-b0ba1d427": "q38fn-b0ba",
    "loop-memory": "gpu-loop-memory",
}


def _parse_iso(ts: str | None) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _iso_from_ts(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="milliseconds")


def _stage_rec(name: str, t0: float, t1: float, **extra: Any) -> dict[str, Any]:
    dur = max(0.0, round(t1 - t0, 3))
    return {
        "stage": name,
        "started_at": _iso_from_ts(t0),
        "ended_at": _iso_from_ts(t1),
        "duration_s": dur,
        **{k: v for k, v in extra.items() if v is not None},
    }


def _skip_rec(name: str, t0: float, reason: str, **extra: Any) -> dict[str, Any]:
    iso = _iso_from_ts(t0)
    return {
        "stage": name,
        "skipped": True,
        "reason": reason,
        "started_at": iso,
        "ended_at": iso,
        "duration_s": 0.0,
        **{k: v for k, v in extra.items() if v is not None},
    }


def scan_native_keep_timing(root: Path = DEFAULT_AUTOKERNEL_ROOT) -> dict[str, Any]:
    """Run ``keep_timing.read_store`` + ``keep_timing.summarize`` on every DB under root."""
    dbs = sorted(Path(root).rglob("experiments.db"))
    stores_out: list[dict[str, Any]] = []
    all_payloads: list[dict[str, Any] | None] = []
    total_rows = 0
    total_kept = 0
    total_aborted_with_timing = 0
    latest_kept_at: str | None = None

    for db in dbs:
        store_dir = db.parent
        rel = str(store_dir.relative_to(root))
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "experiments" not in tables:
                continue
            row_count = int(conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0])
            status_counts = dict(
                conn.execute(
                    "SELECT status, COUNT(*) FROM experiments GROUP BY status"
                ).fetchall()
            )
            max_kept = conn.execute(
                "SELECT MAX(recorded_at) FROM experiments WHERE status = 'kept'"
            ).fetchone()[0]
            aborted_timed = int(
                conn.execute(
                    "SELECT COUNT(*) FROM experiments "
                    "WHERE status = 'run_aborted' AND payload LIKE '%keep_path_timing%'"
                ).fetchone()[0]
            )
        finally:
            conn.close()

        payloads = keep_timing.read_store(store_dir)
        summary = keep_timing.summarize(payloads)
        all_payloads.extend(payloads)
        total_rows += row_count
        total_kept += int(status_counts.get("kept", 0))
        total_aborted_with_timing += aborted_timed
        if max_kept and (latest_kept_at is None or max_kept > latest_kept_at):
            latest_kept_at = max_kept

        stores_out.append({
            "label": STORE_LABELS.get(rel, rel),
            "store_dir": str(store_dir),
            "total_rows": row_count,
            "kept_rows": int(status_counts.get("kept", 0)),
            "anchor_verified_rows": int(status_counts.get("anchor_verified", 0)),
            "anchor_guard_excursion_rows": int(
                status_counts.get("anchor_guard_excursion", 0)
            ),
            "champion_vs_production_rows": int(
                status_counts.get("champion_vs_production", 0)
            ),
            "run_aborted_rows": int(status_counts.get("run_aborted", 0)),
            "run_aborted_with_keep_timing": aborted_timed,
            "latest_kept_at": max_kept,
            "keep_timing_summary": summary,
        })

    return {
        "stores_scanned": len(stores_out),
        "total_experiment_rows": total_rows,
        "total_kept_rows": total_kept,
        "latest_kept_at_utc": latest_kept_at,
        "run_aborted_with_keep_timing": total_aborted_with_timing,
        "aggregate_summary": keep_timing.summarize(all_payloads),
        "stores": stores_out,
    }


def measure_unpruned_clean_builds(root: Path = DEFAULT_AUTOKERNEL_ROOT) -> list[dict[str, Any]]:
    """Measure exact clean anchor build wall time on surviving unpruned anchor dirs."""
    rows: list[dict[str, Any]] = []
    for rel, label in STORE_LABELS.items():
        store = Path(root) / rel
        if not store.is_dir():
            continue
        for gen_dir in sorted(store.glob("anchor-gen-*")):
            if gen_dir.name.endswith("-prof") or not gen_dir.is_dir():
                continue
            cache = gen_dir / "CMakeCache.txt"
            bins = [
                gen_dir / "bin" / name
                for name in ("llama-server", "llama-bench")
                if (gen_dir / "bin" / name).is_file()
            ]
            if cache.is_file() and bins:
                t0 = cache.stat().st_mtime
                t1 = max(b.stat().st_mtime for b in bins)
                if t1 >= t0:
                    rows.append({
                        "store_label": label,
                        "anchor_gen": gen_dir.name,
                        "duration_s": round(t1 - t0, 3),
                        "started_at": _iso_from_ts(t0),
                        "ended_at": _iso_from_ts(t1),
                    })
    return rows


def reconstruct_store_keep_timing(
    store_dir: Path,
    *,
    label: str,
) -> dict[str, Any]:
    """Reconstruct per-stage keep-path timing from real DB rows and store sidecars."""
    db = Path(store_dir) / "experiments.db"
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        all_rows = conn.execute(
            "SELECT rowid, recorded_at, status, mechanism_id, payload "
            "FROM experiments ORDER BY rowid"
        ).fetchall()
    finally:
        conn.close()

    codegen_by_head: dict[str, float] = {}
    if (store_dir / "codegen").is_dir():
        for f in (store_dir / "codegen").glob("*.json"):
            codegen_by_head[f.name.split(".", 1)[0]] = f.stat().st_mtime

    cprof_mtimes: list[float] = []
    if (store_dir / "cpu-profiles").is_dir():
        cprof_mtimes = sorted(
            f.stat().st_mtime for f in (store_dir / "cpu-profiles").glob("*.json")
        )

    nprof_by_head: dict[str, list[float]] = {}
    if (store_dir / "node-profiles").is_dir():
        for f in (store_dir / "node-profiles").glob("*.json"):
            try:
                doc = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            ck = doc.get("cache_key") if isinstance(doc.get("cache_key"), dict) else {}
            commit = ck.get("anchor_commit") or doc.get("anchor_commit")
            if isinstance(commit, str) and commit:
                nprof_by_head.setdefault(commit, []).append(f.stat().st_mtime)
        for vals in nprof_by_head.values():
            vals.sort()

    accum_by_h12: dict[str, list[float]] = {}
    if (store_dir / "accumulator-comparisons").is_dir():
        for f in (store_dir / "accumulator-comparisons").glob("*.json"):
            h12 = f.name.split("-", 1)[0]
            accum_by_h12.setdefault(h12, []).append(f.stat().st_mtime)
        for vals in accum_by_h12.values():
            vals.sort()

    sbundle_by_h12: dict[str, float] = {}
    if (store_dir / "serving").is_dir():
        for f in (store_dir / "serving").glob("bundle-*.json"):
            sbundle_by_h12[f.stem.removeprefix("bundle-")] = f.stat().st_mtime

    guards: list[dict[str, Any]] = []
    cvps: list[tuple[int, float]] = []
    for rid, rec_at, st, _mech, raw in all_rows:
        ts = _parse_iso(rec_at)
        if ts is None:
            continue
        if st in ("anchor_verified", "anchor_guard_excursion"):
            p = json.loads(raw)
            ag = p.get("anchor_guard") or {}
            guards.append({
                "rowid": rid,
                "ts": ts,
                "status": st,
                "commit": ag.get("champion_commit"),
                "aa_skipped": bool(ag.get("aa_skipped")),
                "aa_skip_reason": ag.get("aa_skipped") if isinstance(ag.get("aa_skipped"), str) else None,
                "pairs": ag.get("pairs"),
                "device_seconds": (ag.get("comparison") or {}).get("device_seconds"),
            })
        elif st == "champion_vs_production":
            cvps.append((rid, ts))

    projected_payloads: list[dict[str, Any]] = []
    keep_records: list[dict[str, Any]] = []
    runtime_keeps = 0
    source_keeps = 0

    for rid, rec_at, st, mech, raw in all_rows:
        if st != "kept":
            continue
        p = json.loads(raw)
        head = p.get("champion_head") or ""
        if p.get("runtime_pair") is not None or not head:
            runtime_keeps += 1
            projected_payloads.append({"status": "kept"})
            continue
        source_keeps += 1
        h12 = head[:12]
        t_kept = _parse_iso(rec_at)
        t_cg = codegen_by_head.get(head)

        # Match guard by exact commit first, else immediately preceding row inside [t_cg, t_kept].
        g_hits = [g for g in guards if g["commit"] == head and g["rowid"] < rid]
        if not g_hits and t_cg is not None and t_kept is not None:
            g_hits = [
                g
                for g in guards
                if g["rowid"] == rid - 1 and t_cg <= g["ts"] <= t_kept
            ]
        g = g_hits[-1] if g_hits else None
        t_guard = g["ts"] if g else None

        stages: list[dict[str, Any]] = []
        cursor: float | None = None

        if t_cg is not None and t_guard is not None and t_guard >= t_cg:
            if g["aa_skipped"]:
                stages.append(
                    _stage_rec(
                        "anchor_build_and_guard_digest",
                        t_cg,
                        t_guard,
                        commit=head,
                    )
                )
                stages.append(
                    _skip_rec(
                        "anchor_guard_aa",
                        t_guard,
                        g["aa_skip_reason"] or "aa_window_skip",
                        commit=head,
                    )
                )
            else:
                stages.append(
                    _stage_rec(
                        "anchor_build_guard_and_aa",
                        t_cg,
                        t_guard,
                        commit=head,
                        pairs=g["pairs"],
                    )
                )
            cursor = t_guard
        elif g is not None and g["device_seconds"] is not None and t_guard is not None:
            # GPU loop-memory: anchor_guard A/A device_seconds recorded directly in DB row.
            dev_s = float(g["device_seconds"])
            stages.append(
                _stage_rec(
                    "anchor_guard_aa_device_s",
                    t_guard - dev_s,
                    t_guard,
                    commit=head,
                    pairs=g["pairs"],
                )
            )
            cursor = t_guard
        elif t_guard is not None:
            cursor = t_guard

        if cursor is not None and t_kept is not None and t_kept >= cursor:
            # GPU headline row (champion_vs_production) between guard and kept.
            cvp_hits = [
                cts for crid, cts in cvps if crid < rid and cursor <= cts <= t_kept
            ]
            if cvp_hits:
                t_cvp = cvp_hits[-1]
                stages.append(_stage_rec("headline", cursor, t_cvp, commit=head))
                cursor = t_cvp

            # CPU perf capture (reprofile_cpu) + instrumented sibling (node_reprofile / longctx_reprofile).
            # Match by champion_head, falling back to anchor_guard commit when cross-target sync rebased HEAD.
            nprof_candidates = nprof_by_head.get(head, [])
            if not nprof_candidates and g and g.get("commit"):
                nprof_candidates = nprof_by_head.get(g["commit"], [])
            nprofs = [t for t in nprof_candidates if cursor <= t <= t_kept]
            if nprofs:
                t_np0 = nprofs[0]
                cprofs_primary = [t for t in cprof_mtimes if cursor <= t <= t_np0]
                if cprofs_primary:
                    t_cp0 = max(cprofs_primary)
                    stages.append(_stage_rec("reprofile_cpu", cursor, t_cp0, commit=head))
                    stages.append(_stage_rec("node_reprofile", t_cp0, t_np0, commit=head))
                else:
                    stages.append(_stage_rec("reprofile_primary", cursor, t_np0, commit=head))
                cursor = t_np0
                if len(nprofs) >= 2:
                    t_np_last = nprofs[-1]
                    stages.append(
                        _stage_rec("longctx_reprofile", cursor, t_np_last, commit=head)
                    )
                    cursor = t_np_last

            # Accumulator initial comparison + bundle serving promotion gate.
            accum_candidates = accum_by_h12.get(h12, [])
            if not accum_candidates and g and g.get("commit"):
                accum_candidates = accum_by_h12.get(g["commit"][:12], [])
            accums = [t for t in accum_candidates if cursor <= t <= t_kept]
            if accums:
                t_acc = accums[-1]
                stages.append(
                    _stage_rec("accumulate_initial_compare", cursor, t_acc, commit=head)
                )
                cursor = t_acc
            sb = sbundle_by_h12.get(h12)
            if sb is None and g and g.get("commit"):
                sb = sbundle_by_h12.get(g["commit"][:12])
            if sb is not None and cursor <= sb <= t_kept:
                stages.append(
                    _stage_rec("accumulate_serving_bundle_gate", cursor, sb, commit=head)
                )
                cursor = sb

            # Final tail between last milestone and kept row commit.
            tail_name = (
                "reprofile_and_post_headline"
                if label == "gpu-loop-memory"
                else "post_reprofile_tail_and_commit"
            )
            stages.append(_stage_rec(tail_name, cursor, t_kept, commit=head))

        if stages:
            t_start = t_cg if (t_cg is not None and t_kept is not None and t_kept >= t_cg) else (
                (t_guard - float(g["device_seconds"]))
                if (g is not None and g["device_seconds"] is not None and t_guard is not None)
                else t_guard
            )
            total_s = (
                round(t_kept - t_start, 3)
                if (t_start is not None and t_kept is not None and t_kept >= t_start)
                else round(sum(float(s.get("duration_s") or 0.0) for s in stages), 3)
            )
            timing_obj = {
                "schema": keep_timing.SCHEMA,
                "authority": "forensic_sidecar_reconstruction",
                "head": head,
                "started_at": _iso_from_ts(t_start),
                "ended_at": rec_at,
                "total_s": total_s,
                "stages": stages,
                "duplicate_builds": [],
            }
            projected_payloads.append({"status": "kept", keep_timing.FIELD: timing_obj})
            keep_records.append({
                "rowid": rid,
                "head": h12,
                "mechanism_id": mech,
                "recorded_at": rec_at,
                "aa_skipped": bool(g["aa_skipped"]) if g else None,
                "total_s": total_s,
                "stages_s": {
                    s["stage"]: (None if s.get("skipped") else s["duration_s"])
                    for s in stages
                },
            })
        else:
            projected_payloads.append({"status": "kept"})

    summary = keep_timing.summarize(projected_payloads)
    return {
        "label": label,
        "store_dir": str(store_dir),
        "source_keeps": source_keeps,
        "runtime_keeps": runtime_keeps,
        "reconstructed_keeps": summary["keeps_timed"],
        "unreconstructed_keeps": summary["keeps_untimed"],
        "keep_timing_summarize": summary,
        "keeps": keep_records,
    }


def replay_reprofile_gate_on_real_keeps(
    root: Path = DEFAULT_AUTOKERNEL_ROOT,
) -> dict[str, Any]:
    """Replay hardened ``reprofile_gate.evaluate`` over retained real CPU keep diffs."""
    cpu_stores = [
        ("ds41-main", Path(root) / "campaigns/ak-ds41-cpu-decode-20260923/store"),
        ("ds41-b0ba", Path(root) / "campaigns/ak-ds41-cpu-decode-20260923/store-b0ba1d427"),
        ("q38fn-b0ba", Path(root) / "campaigns/ak-q38fn-cpu-decode-20261003/store-b0ba1d427"),
    ]
    rows_out: list[dict[str, Any]] = []
    by_store: dict[str, dict[str, Any]] = {}

    for label, store in cpu_stores:
        if not (store / "experiments.db").is_file():
            continue
        forensic = reconstruct_store_keep_timing(store, label=label)
        reprof_s_by_h12: dict[str, float] = {}
        for rec in forensic["keeps"]:
            st = rec["stages_s"]
            r_sum = sum(
                float(st[k])
                for k in ("reprofile_cpu", "node_reprofile", "reprofile_primary", "longctx_reprofile")
                if isinstance(st.get(k), (int, float))
            )
            if r_sum > 0:
                reprof_s_by_h12[rec["head"]] = round(r_sum, 3)

        by_head: dict[str, Path] = {}
        if (store / "fold-receipts").is_dir():
            for fr in (store / "fold-receipts").glob("*.json"):
                try:
                    d = json.loads(fr.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if d.get("kept_commit") and d.get("patch_path"):
                    by_head[d["kept_commit"]] = Path(d["patch_path"])

        captures: list[tuple[float, list[dict[str, Any]]]] = []
        if (store / "cpu-profiles").is_dir():
            for f in (store / "cpu-profiles").glob("*.json"):
                try:
                    d = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if d.get("schema") == "epyc.autokernel.loop_cpu_profile_capture.v1":
                    measured = d["phases"][1]["samples"]
                    top12 = sorted(
                        measured["symbol_periods"],
                        key=lambda r: (-r["period"], r["dso"], r["symbol"]),
                    )[:12]
                    captures.append((f.stat().st_mtime, top12))
            captures.sort(key=lambda x: x[0])

        conn = sqlite3.connect(f"file:{store / 'experiments.db'}?mode=ro", uri=True)
        try:
            kept = conn.execute(
                "SELECT rowid, mechanism_id, recorded_at, payload "
                "FROM experiments WHERE status = 'kept' ORDER BY rowid"
            ).fetchall()
        finally:
            conn.close()

        n_eval = n_skip = n_run = 0
        saved_s = 0.0
        total_reprof_s = 0.0
        for rid, mech, rec_at, raw in kept:
            p = json.loads(raw)
            head = p.get("champion_head")
            if not head or head not in by_head or not by_head[head].is_file():
                continue
            diff = by_head[head].read_text(encoding="utf-8", errors="replace")
            cg = list((store / "codegen").glob(f"{head}*")) if (store / "codegen").is_dir() else []
            t_ref = cg[0].stat().st_mtime if cg else (_parse_iso(rec_at) or 0.0)
            prior = [c for c in captures if c[0] < t_ref]
            hotspots = prior[-1][1] if prior else []
            dec = reprofile_gate.evaluate(diff, hotspots)
            h12 = head[:12]
            reprof_s = reprof_s_by_h12.get(h12)
            n_eval += 1
            if reprof_s is not None:
                total_reprof_s += reprof_s
            if dec.skip:
                n_skip += 1
                if reprof_s is not None:
                    saved_s += reprof_s
            else:
                n_run += 1
            rows_out.append({
                "store": label,
                "rowid": rid,
                "head": h12,
                "mechanism_id": mech,
                "decision": "skip" if dec.skip else "reprofile",
                "reason_code": dec.reason_code,
                "changed_paths": list(dec.changed_paths),
                "matched_symbols": list(dec.matched_symbols),
                "measured_reprofile_s": reprof_s,
            })

        by_store[label] = {
            "evaluated_keeps": n_eval,
            "skipped_disjoint": n_skip,
            "reprofiled_overlap": n_run,
            "skip_rate_pct": round(100.0 * n_skip / n_eval, 1) if n_eval else 0.0,
            "measured_reprofile_total_s": round(total_reprof_s, 3),
            "reprofile_wall_saved_s": round(saved_s, 3),
            "reprofile_wall_saved_pct": (
                round(100.0 * saved_s / total_reprof_s, 1) if total_reprof_s > 0 else 0.0
            ),
        }

    tot_eval = sum(v["evaluated_keeps"] for v in by_store.values())
    tot_skip = sum(v["skipped_disjoint"] for v in by_store.values())
    tot_run = sum(v["reprofiled_overlap"] for v in by_store.values())
    tot_reprof = sum(v["measured_reprofile_total_s"] for v in by_store.values())
    tot_saved = sum(v["reprofile_wall_saved_s"] for v in by_store.values())
    return {
        "evaluated_keeps": tot_eval,
        "skipped_disjoint": tot_skip,
        "reprofiled_overlap": tot_run,
        "skip_rate_pct": round(100.0 * tot_skip / tot_eval, 1) if tot_eval else 0.0,
        "measured_reprofile_total_s": round(tot_reprof, 3),
        "reprofile_wall_saved_s": round(tot_saved, 3),
        "reprofile_wall_saved_pct": (
            round(100.0 * tot_saved / tot_reprof, 1) if tot_reprof > 0 else 0.0
        ),
        "by_store": by_store,
        "keeps": rows_out,
    }


def build_report(root: Path = DEFAULT_AUTOKERNEL_ROOT) -> dict[str, Any]:
    """Build complete Tier 1 + Tier 2 keep-path timing and gate-replay report."""
    native = scan_native_keep_timing(root)
    clean_builds = measure_unpruned_clean_builds(root)
    forensic_stores: dict[str, Any] = {}
    for rel, label in STORE_LABELS.items():
        store = Path(root) / rel
        if (store / "experiments.db").is_file():
            forensic_stores[label] = reconstruct_store_keep_timing(store, label=label)
    replay = replay_reprofile_gate_on_real_keeps(root)
    clean_med = (
        round(statistics.median(r["duration_s"] for r in clean_builds), 3)
        if clean_builds
        else None
    )
    return {
        "native_keep_timing_scan": native,
        "unpruned_clean_builds": {
            "count": len(clean_builds),
            "median_s": clean_med,
            "builds": clean_builds,
        },
        "forensic_keep_path_breakdown": forensic_stores,
        "retrospective_reprofile_gate_replay": replay,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AK-EVAL-KEEPTIME read-only keep-path timing & gate replay report."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_AUTOKERNEL_ROOT,
        help="AutoKernel root holding campaign stores",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON to stdout")
    args = parser.parse_args(argv)
    report = build_report(args.root)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        nat = report["native_keep_timing_scan"]
        print(
            f"Native keep_timing.summarize across {nat['stores_scanned']} stores: "
            f"keeps_timed={nat['aggregate_summary']['keeps_timed']}, "
            f"keeps_untimed={nat['aggregate_summary']['keeps_untimed']}"
        )
        for label, fs in report["forensic_keep_path_breakdown"].items():
            s = fs["keep_timing_summarize"]
            print(
                f"  Forensic {label}: reconstructed={s['keeps_timed']}, "
                f"wall={s['keep_total_s'] / 3600:.2f}h"
            )
            for st_name, st in sorted(s["stages"].items(), key=lambda kv: -kv[1]["total_s"]):
                print(
                    f"    {st_name:34s} n={st['n']:<3d} med={st['median_s']}s "
                    f"total={st['total_s'] / 60:.1f}m skipped={st['skipped']}"
                )
        rep = report["retrospective_reprofile_gate_replay"]
        print(
            f"Retrospective reprofile_gate replay: {rep['skipped_disjoint']}/{rep['evaluated_keeps']} "
            f"skipped ({rep['skip_rate_pct']}%), saved {rep['reprofile_wall_saved_s'] / 60:.1f} min "
            f"({rep['reprofile_wall_saved_pct']}%)"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
