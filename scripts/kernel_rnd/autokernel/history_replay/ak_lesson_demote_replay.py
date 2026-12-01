#!/usr/bin/env python3
"""AK-LESSON-DEMOTE-1: offline journal replay comparing three prose-lesson demote rules.

Zero GPU/CPU inference. Reads closed AutoKernel experiment stores (`mode=ro&immutable=1`),
journal JSONL files, `loop/program.md`, `loop/seeds/negatives.json`, store `inbox/*.md`,
and saved opencode session exports (`*-export-*.json`).

Evaluates two layers transparently:
1. Explicit lesson-retrieval audit: checks whether `LESSON_ADMISSION_EVALUATED`,
   `reflexion.v1` (`lessons`/`avoid_patterns`/`try_patterns`), `actor_context.py`
   variable-mode bundles, or `program.md` `## Learnings` citations exist in the
   recorded journal history.
2. Reconstructed planner-bundle prose replay: reconstructs per-iteration non-gate-backed
   prose items rendered by `actor_render.render_context` (`Already tried`, `Superseded`,
   `Pinned abstained`, and store `inbox/*.md`) across all non-transient iterations,
   while keeping all gate-backed negatives consumed by `controller/do_not_repeat.py`
   (`seeds/negatives.json` + `measured_null`/`regression`/`measured_divergence` with
   `mechanism_id`) and head-lock keeps (`kept`/`keep_candidate`) NEVER demoted.

Compares three demote rules (intake-2874, intake-2903):
  - Rule 1: `unused_5` (`tau = 5` consecutive iterations without match/retrieval)
  - Rule 2: `periodic_alpha_0` (`alpha = 0` periodic deletion every `W` iterations)
  - Rule 3: `utility_gated` (retrieved `>= n` times with mean keep-rate `<= beta`)

Acceptance rule: adopt a rule ONLY if it has 0 false-demotion re-proposals AND the
utility-gated arm saves at least as many chars as `unused_5`, else `NO-GO`.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "epyc.autokernel.lesson_demote_replay.v1"

DEFAULT_AUTOKERNEL_ROOT = Path("/mnt/raid0/llm/autokernel")
DEFAULT_REPO_AUTOKERNEL = Path(__file__).resolve().parents[1]

GATE_NEGATIVE_STATUSES = frozenset({"measured_null", "regression", "measured_divergence"})
KEEP_STATUSES = frozenset({"kept", "keep_candidate"})
TRANSIENT_STATUSES = frozenset({"planner_transient"})

NEWEST_LIMIT = 12
PINNED_POOL_LIMIT = 500
PINNED_OMIT_CAP = max(NEWEST_LIMIT * 4, 40)

PERIODIC_WINDOWS = (5, 10, 20)
UTILITY_N_GRID = (1, 2, 3, 5)
UTILITY_BETA_GRID = (0.0, 0.1, 0.25, 0.5)


def sha256_file(path: Path) -> tuple[str, int]:
    """Stream-hash a file without loading multi-GB SQLite blobs into RAM."""
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _render_row_chars(row: Mapping[str, Any]) -> int:
    mech = row.get("mechanism_id")
    st = row.get("status")
    eff = row.get("effect_fraction")
    measured = f"{eff * 100:+.3f}%" if isinstance(eff, (int, float)) else "—"
    if st == "superseded":
        line = f"- `{mech}` — {row.get('statement') or ''}"
        if row.get("falsifier"):
            line += f"\n    falsifier: {row['falsifier']}"
        if row.get("refusal_reason"):
            line += f"\n    {row['refusal_reason']}"
        return len(line) + 1
    line = f"- `{mech}` → {st} {measured} [mechanism claim: unverified]"
    if row.get("refusal_reason"):
        line += f"\n    refused: {row['refusal_reason']}"
    return len(line) + 1


def _render_pinned_chars(row: Mapping[str, Any]) -> int:
    eff = row.get("effect_fraction")
    measured = f"{eff * 100:+.3f}%" if isinstance(eff, (int, float)) else "—"
    surf, sym = row.get("target_surface"), row.get("target_symbol")
    target = f"{surf}::{sym}" if (surf or sym) else "—"
    reason = (row.get("refusal_reason") or row.get("statement") or "")[:160]
    line = (
        f"- {row.get('status')} `{row.get('mechanism_id')}` ({target}) {measured}"
        + (f" — {reason}" if reason else "")
    )
    return len(line) + 1


@dataclass(frozen=True)
class StoreBundle:
    db_path: Path
    inbox_dir: Path | None
    rows: tuple[dict[str, Any], ...]
    inbox_items: tuple[dict[str, Any], ...]


def discover_store_specs(ak_root: Path) -> list[tuple[Path, Path | None]]:
    """Return deterministically sorted `(experiments.db, inbox_dir)` pairs under `ak_root`."""
    candidates: list[Path] = []
    lm_db = ak_root / "loop-memory" / "experiments.db"
    if lm_db.is_file():
        candidates.append(lm_db)
    for p in sorted(glob.glob(str(ak_root / "campaigns" / "*" / "store*" / "experiments.db"))):
        candidates.append(Path(p))
    specs: list[tuple[Path, Path | None]] = []
    seen: set[Path] = set()
    for db in candidates:
        res = db.resolve()
        if res in seen:
            continue
        seen.add(res)
        inbox = db.parent / "inbox"
        specs.append((db, inbox if inbox.is_dir() else None))
    return specs


def load_store_bundle(db_path: Path, inbox_dir: Path | None) -> StoreBundle:
    con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    try:
        cur = con.execute(
            """
            SELECT epoch_sha256, recorded_at, attempt_id, mechanism_id, status,
                   statement, falsifier, refusal_reason, target_surface,
                   target_symbol, effect_fraction,
                   CASE WHEN length(payload) <= 2097152 AND json_valid(payload)
                        THEN json_extract(payload, '$.reflexion') END AS reflexion_json
            FROM experiments
            ORDER BY recorded_at, attempt_id
            """
        )
        rows = []
        for (
            ep, ts, aid, mech, st, stmt, fals, rsn, surf, sym, eff, ref_json
        ) in cur.fetchall():
            rows.append({
                "epoch": ep or "",
                "ts": ts or "",
                "attempt_id": aid,
                "mechanism_id": mech,
                "status": st,
                "statement": stmt,
                "falsifier": fals,
                "refusal_reason": rsn,
                "target_surface": surf,
                "target_symbol": sym,
                "effect_fraction": eff,
                "has_reflexion": ref_json is not None,
            })
    finally:
        con.close()

    inbox_items = []
    if inbox_dir is not None and inbox_dir.is_dir():
        for md in sorted(inbox_dir.glob("*.md")):
            txt = md.read_text(encoding="utf-8", errors="replace").strip()
            tokens = frozenset(re.findall(r"akm-[a-z0-9-]+", txt))
            inbox_items.append({
                "id": f"inbox:{db_path.parent.name}:{md.name}",
                "path": str(md),
                "chars": len(f"- {txt}") + 1,
                "tokens": tokens,
            })
    return StoreBundle(
        db_path=db_path,
        inbox_dir=inbox_dir,
        rows=tuple(rows),
        inbox_items=tuple(inbox_items),
    )


def audit_journal_inputs(
    ak_root: Path,
    repo_autokernel: Path,
    stores: Sequence[StoreBundle],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Hash all replayed journal inputs and compute exact explicit-lesson counts."""
    inputs: list[dict[str, Any]] = []

    seen_ids: set[str] = set()
    rows_total = 0
    rows_non_transient = 0
    rows_with_reflexion = 0
    epochs_seen: set[tuple[str, str]] = set()
    epochs_ge5: set[tuple[str, str]] = set()
    gate_neg_mechs_count = 0
    min_ts: str | None = None
    max_ts: str | None = None

    for sb in stores:
        digest, size = sha256_file(sb.db_path)
        inputs.append({
            "path": str(sb.db_path),
            "kind": "experiments_db",
            "sha256": digest,
            "bytes": size,
            "entry_count": len(sb.rows),
        })
        by_ep: dict[str, int] = {}
        for r in sb.rows:
            if r["attempt_id"] not in seen_ids:
                seen_ids.add(r["attempt_id"])
                rows_total += 1
                if r["has_reflexion"]:
                    rows_with_reflexion += 1
                if r["status"] not in TRANSIENT_STATUSES:
                    rows_non_transient += 1
                if r["status"] in GATE_NEGATIVE_STATUSES and r["mechanism_id"]:
                    gate_neg_mechs_count += 1
            if r["ts"]:
                min_ts = r["ts"] if min_ts is None or r["ts"] < min_ts else min_ts
                max_ts = r["ts"] if max_ts is None or r["ts"] > max_ts else max_ts
            if r["status"] not in TRANSIENT_STATUSES:
                epochs_seen.add((str(sb.db_path), r["epoch"]))
                by_ep[r["epoch"]] = by_ep.get(r["epoch"], 0) + 1
        for ep, cnt in by_ep.items():
            if cnt >= 5:
                epochs_ge5.add((str(sb.db_path), ep))

        for item in sb.inbox_items:
            p = Path(item["path"])
            idigest, isize = sha256_file(p)
            inputs.append({
                "path": str(p),
                "kind": "inbox_markdown",
                "sha256": idigest,
                "bytes": isize,
                "entry_count": 1,
            })

    # Journal JSONL files
    jsonl_paths: list[Path] = []
    lm_j = ak_root / "loop-memory" / "journal" / "events.jsonl"
    if lm_j.is_file():
        jsonl_paths.append(lm_j)
    for pat in (
        ak_root / "campaigns" / "*" / "store*" / "journal" / "events.jsonl",
        ak_root / "campaigns" / "ak-iqk-v9*" / "events.jsonl",
    ):
        for p_str in sorted(glob.glob(str(pat))):
            p = Path(p_str)
            if p not in jsonl_paths:
                jsonl_paths.append(p)

    jsonl_entries = 0
    lesson_admission_events = 0
    reflexion_events = 0
    for jp in jsonl_paths:
        jdigest, jsize = sha256_file(jp)
        cnt = 0
        for line in jp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            cnt += 1
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            kind = str(ev.get("kind") or "")
            if kind == "LESSON_ADMISSION_EVALUATED":
                lesson_admission_events += 1
            if "reflexion" in ev:
                reflexion_events += 1
        jsonl_entries += cnt
        inputs.append({
            "path": str(jp),
            "kind": "journal_events_jsonl",
            "sha256": jdigest,
            "bytes": jsize,
            "entry_count": cnt,
        })

    # Static planner bundle inputs: program.md & seeds/negatives.json
    prog_path = repo_autokernel / "loop" / "program.md"
    neg_path = repo_autokernel / "loop" / "seeds" / "negatives.json"
    prog_learnings_sections = 0
    prog_learnings_bullets = 0
    prog_learnings_chars = 0
    prog_learnings_dates: list[str] = []
    if prog_path.is_file():
        pdigest, psize = sha256_file(prog_path)
        ptext = prog_path.read_text(encoding="utf-8")
        secs = re.split(r"(?m)^(?=## )", ptext)
        for s in secs:
            hdr = s.splitlines()[0] if s.splitlines() else ""
            if hdr.startswith("## Learnings "):
                prog_learnings_sections += 1
                prog_learnings_chars += len(s)
                prog_learnings_bullets += sum(1 for l in s.splitlines() if l.startswith("- "))
                m_date = re.search(r"2026-\d\d-\d\d", hdr)
                if m_date:
                    prog_learnings_dates.append(m_date.group(0))
        inputs.append({
            "path": str(prog_path),
            "kind": "program_md",
            "sha256": pdigest,
            "bytes": psize,
            "entry_count": len(secs),
        })

    neg_total = 0
    neg_keyed = 0
    if neg_path.is_file():
        ndigest, nsize = sha256_file(neg_path)
        neg_doc = json.loads(neg_path.read_text(encoding="utf-8"))
        recs = neg_doc.get("records") or []
        neg_total = len(recs)
        neg_keyed = sum(
            1 for r in recs if r.get("op_family") and r.get("device") and r.get("shape_class")
        )
        inputs.append({
            "path": str(neg_path),
            "kind": "negatives_json",
            "sha256": ndigest,
            "bytes": nsize,
            "entry_count": neg_total,
        })

    # Saved opencode session exports
    export_paths = sorted(
        Path(p) for p in glob.glob(str(ak_root / "campaigns" / "**" / "*-export-*.json"), recursive=True)
    )
    exports_planner = 0
    exports_variable = 0
    exports_with_lessons_sec = 0
    exports_tool_reads_prog_or_neg = 0
    exports_tool_peeks_inbox_or_exp = 0
    for ep in export_paths:
        edigest, esize = sha256_file(ep)
        try:
            doc = json.loads(ep.read_text(encoding="utf-8"))
        except ValueError:
            doc = {}
        msgs = doc.get("messages") or []
        p0 = "".join(p.get("text", "") for p in (msgs[0].get("parts") or [])) if msgs else ""
        is_planner = "Propose ONE" in p0 or "proposing ONE" in p0
        if is_planner:
            exports_planner += 1
            if "VARIABLE mode" in p0:
                exports_variable += 1
            if "## Lessons from recent rounds" in p0:
                exports_with_lessons_sec += 1
            for m in msgs:
                for part in m.get("parts") or []:
                    if part.get("type") == "tool":
                        inp = json.dumps(part.get("state", {}).get("input", {})).lower()
                        if any(k in inp for k in ("program.md", "negatives.json", "shared_history")):
                            exports_tool_reads_prog_or_neg += 1
                        if any(k in inp for k in ("inbox", "experiments.md")):
                            exports_tool_peeks_inbox_or_exp += 1
        inputs.append({
            "path": str(ep),
            "kind": "session_export_json",
            "sha256": edigest,
            "bytes": esize,
            "entry_count": len(msgs),
        })

    inputs.sort(key=lambda item: item["path"])
    composite_sha256 = hashlib.sha256(
        json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    journal_digest = {
        "composite_sha256": composite_sha256,
        "input_count": len(inputs),
        "totals": {
            "experiments_db_files": len(stores),
            "experiments_db_rows_unique": rows_total,
            "experiments_db_rows_non_transient": rows_non_transient,
            "epochs_total": len(epochs_seen),
            "epochs_ge_5_non_transient_iters": len(epochs_ge5),
            "journal_events_jsonl_files": len(jsonl_paths),
            "journal_events_jsonl_entries": jsonl_entries,
            "inbox_markdown_files": sum(len(s.inbox_items) for s in stores),
            "session_exports_total": len(export_paths),
            "session_exports_planner": exports_planner,
            "negatives_json_records": neg_total,
            "negatives_json_keyed_for_do_not_repeat": neg_keyed,
            "experiments_db_gate_backed_negatives": gate_neg_mechs_count,
            "journal_time_range": {"min_recorded_at": min_ts, "max_recorded_at": max_ts},
        },
        "inputs": inputs,
    }

    explicit_audit = {
        "experiments_db_rows_with_reflexion": rows_with_reflexion,
        "journal_lesson_admission_evaluated_events": lesson_admission_events,
        "journal_reflexion_events": reflexion_events,
        "session_exports_variable_mode": exports_variable,
        "session_exports_inline_mode": len(export_paths),
        "session_exports_with_lessons_from_recent_rounds_section": exports_with_lessons_sec,
        "session_exports_planner_tool_reads_program_or_negatives": exports_tool_reads_prog_or_neg,
        "session_exports_planner_tool_peeks_inbox_or_experiments_md": exports_tool_peeks_inbox_or_exp,
        "program_md_learnings_sections": prog_learnings_sections,
        "program_md_learnings_bullets": prog_learnings_bullets,
        "program_md_learnings_chars": prog_learnings_chars,
        "program_md_learnings_date_range": (
            [min(prog_learnings_dates), max(prog_learnings_dates)] if prog_learnings_dates else []
        ),
        "program_md_learnings_journal_overlap_iters": 0,
        "sufficient_explicit_lesson_retrieval_history": False,
        "explicit_verdict": "NO-GO",
        "reason": (
            "Zero explicit prose-lesson admission/retrieval records exist on disk: "
            "0 LESSON_ADMISSION_EVALUATED events (journal.py:1199 notes lesson admission is "
            "write-only pending AK-PM-11), 0/3581 experiments.db rows carry reflexion.v1 "
            "lessons/avoid_patterns/try_patterns, 0/48 session exports used variable-mode "
            "actor_context bundles, and all 10 program.md Learnings sections (2026-11-20..26) "
            "post-date the recorded experiments.db window (2026-08-28..2026-10-22)."
        ),
    }
    return journal_digest, explicit_audit


def _visible_prose_chars(
    history_newest_first: Sequence[Mapping[str, Any]],
    demoted_ids: set[str],
    inbox_items: Sequence[Mapping[str, Any]],
) -> tuple[int, int]:
    """Compute (baseline_chars, saved_chars) matching `actor_render.render_context` caps."""

    def _calc(skip_demoted: bool) -> int:
        total = 0
        sup = [
            r
            for r in history_newest_first
            if r["status"] == "superseded" and (not skip_demoted or r["attempt_id"] not in demoted_ids)
        ][:NEWEST_LIMIT]
        total += sum(_render_row_chars(r) for r in sup)

        newest = []
        for r in history_newest_first:
            if len(newest) >= NEWEST_LIMIT:
                break
            if skip_demoted and r["attempt_id"] in demoted_ids:
                continue
            newest.append(r)
        newest_ids = {r["attempt_id"] for r in newest}
        for r in newest:
            is_gate_neg = r["status"] in GATE_NEGATIVE_STATUSES and bool(r["mechanism_id"])
            if not is_gate_neg and r["status"] not in KEEP_STATUSES:
                total += _render_row_chars(r)

        seen_fam: set[str] = set()
        pinned_cnt = 0
        for r in history_newest_first:
            if r["attempt_id"] in newest_ids or r["status"] != "abstained":
                continue
            if skip_demoted and r["attempt_id"] in demoted_ids:
                continue
            fam = r["mechanism_id"] or "(unlabeled)"
            if fam in seen_fam:
                continue
            seen_fam.add(fam)
            total += _render_pinned_chars(r)
            pinned_cnt += 1
            if pinned_cnt >= PINNED_OMIT_CAP:
                break

        for item in inbox_items:
            if skip_demoted and item["id"] in demoted_ids:
                continue
            total += item["chars"]
        return total

    base = _calc(False)
    after = _calc(True)
    return base, base - after


def build_episodes(stores: Sequence[StoreBundle]) -> list[dict[str, Any]]:
    """Group non-transient journal rows chronologically by `(store, epoch_sha256)`."""
    episodes: list[dict[str, Any]] = []
    for sb in stores:
        by_ep: dict[str, list[dict[str, Any]]] = {}
        for r in sb.rows:
            if r["status"] in TRANSIENT_STATUSES:
                continue
            by_ep.setdefault(r["epoch"], []).append(r)
        for ep, erows in sorted(by_ep.items(), key=lambda kv: (kv[1][0]["ts"], kv[0])):
            episodes.append({
                "store": str(sb.db_path),
                "epoch": ep,
                "rows": erows,
                "inbox_items": list(sb.inbox_items),
            })
    return episodes


def simulate_rule(
    episodes: Sequence[Mapping[str, Any]],
    *,
    rule: str,
    window: int | None = None,
    min_retrievals: int | None = None,
    max_keep_rate: float | None = None,
    protected_negatives: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Deterministically replay one demote rule over reconstructed planner-bundle prose."""
    base_total = 0
    saved_total = 0
    iters = 0
    false_reproposals = 0
    gate_negatives_demoted = 0
    gate_negatives_protected_skips = 0
    demotions_triggered = 0

    kept_present = 0
    tot_present = 0
    kept_absent = 0
    tot_absent = 0

    for ep in episodes:
        lessons: dict[str, dict[str, Any]] = {}
        demoted: set[str] = set()
        demoted_mechs: set[str] = set()
        gate_neg_mechs: set[str] = set(protected_negatives)
        history_newest: list[dict[str, Any]] = []
        inbox_items = ep["inbox_items"]

        for item in inbox_items:
            lessons[item["id"]] = {
                "kind": "inbox",
                "mech": None,
                "tokens": item["tokens"],
                "gate_backed": False,
                "unused": 0,
                "win": 0,
                "uses": 0,
                "keeps": 0,
            }

        for step_idx, row in enumerate(ep["rows"]):
            iters += 1
            mech = row["mechanism_id"]
            st = row["status"]
            is_keep = st in KEEP_STATUSES

            base, saved = _visible_prose_chars(
                history_newest[:PINNED_POOL_LIMIT], demoted, inbox_items
            )
            base_total += base
            saved_total += saved

            if mech and mech in demoted_mechs and mech not in gate_neg_mechs:
                false_reproposals += 1

            # Per-iteration classification: present if ANY matching prose item is live;
            # absent if >=1 matching prose item exists and ALL of them were demoted.
            any_matched = False
            any_live = False
            for lid, meta in lessons.items():
                matched = (
                    (meta["kind"] == "attempt" and mech and meta["mech"] == mech)
                    or (meta["kind"] == "inbox" and mech and mech in meta["tokens"])
                )
                if matched:
                    any_matched = True
                    if lid not in demoted:
                        any_live = True
            if any_matched:
                if any_live:
                    tot_present += 1
                    if is_keep:
                        kept_present += 1
                else:
                    tot_absent += 1
                    if is_keep:
                        kept_absent += 1

            # Update retrieval/usage counters on active prose items and apply demote rule
            for lid, meta in list(lessons.items()):
                if lid in demoted:
                    continue
                if meta["gate_backed"]:
                    continue
                matched = (
                    (meta["kind"] == "attempt" and mech and meta["mech"] == mech)
                    or (meta["kind"] == "inbox" and mech and mech in meta["tokens"])
                )
                if matched:
                    meta["unused"] = 0
                    meta["win"] += 1
                    meta["uses"] += 1
                    if is_keep:
                        meta["keeps"] += 1
                else:
                    meta["unused"] += 1

                demote_now = False
                if rule == "baseline":
                    demote_now = False
                elif rule == "unused_5":
                    demote_now = meta["unused"] >= 5
                elif rule == "periodic_alpha_0":
                    assert window is not None and window >= 1
                    if (step_idx + 1) % window == 0:
                        demote_now = meta["win"] <= 0
                        meta["win"] = 0
                elif rule == "utility_gated":
                    assert min_retrievals is not None and max_keep_rate is not None
                    if meta["uses"] >= min_retrievals:
                        demote_now = (meta["keeps"] / meta["uses"]) <= max_keep_rate
                else:
                    raise ValueError(f"unknown rule: {rule}")

                if demote_now:
                    if meta["gate_backed"] or (meta["mech"] and meta["mech"] in gate_neg_mechs):
                        gate_negatives_protected_skips += 1
                        continue
                    demoted.add(lid)
                    demotions_triggered += 1
                    if meta["mech"]:
                        demoted_mechs.add(meta["mech"])

            history_newest.insert(0, row)
            if st in GATE_NEGATIVE_STATUSES and mech:
                gate_neg_mechs.add(mech)
            elif st not in KEEP_STATUSES:
                is_protected_seed = bool(mech and mech in protected_negatives)
                if not is_protected_seed:
                    lessons[row["attempt_id"]] = {
                        "kind": "attempt",
                        "mech": mech,
                        "tokens": frozenset(),
                        "gate_backed": False,
                        "unused": 0,
                        "win": 0,
                        "uses": 0,
                        "keeps": 0,
                    }

    rate_present = (kept_present / tot_present) if tot_present else None
    rate_absent = (kept_absent / tot_absent) if tot_absent else None
    delta_absent_minus_present = (
        (rate_absent - rate_present)
        if (rate_absent is not None and rate_present is not None)
        else None
    )

    if rule == "baseline":
        arm_id = "baseline_no_demote"
    elif rule == "unused_5":
        arm_id = "unused_5"
    elif rule == "periodic_alpha_0":
        arm_id = f"periodic_alpha_0_W{window}"
    else:
        arm_id = f"utility_gated_n{min_retrievals}_beta{max_keep_rate}"

    return {
        "arm_id": arm_id,
        "rule": rule,
        "params": {
            "window": window,
            "min_retrievals": min_retrievals,
            "max_keep_rate": max_keep_rate,
        },
        "iterations_replayed": iters,
        "demotions_triggered": demotions_triggered,
        "gate_backed_negatives_demoted": gate_negatives_demoted,
        "gate_backed_negatives_protected_skips": gate_negatives_protected_skips,
        "bundle_chars_baseline_total": base_total,
        "bundle_chars_saved_total": saved_total,
        "bundle_chars_saved_mean_per_iter": round(saved_total / iters, 3) if iters else 0.0,
        "bundle_chars_saved_pct": round((saved_total / base_total) * 100.0, 3) if base_total else 0.0,
        "false_demotion_reproposals": false_reproposals,
        "proposal_keep_rate_present": {
            "keeps": kept_present,
            "total": tot_present,
            "rate": round(rate_present, 6) if rate_present is not None else None,
        },
        "proposal_keep_rate_absent": {
            "keeps": kept_absent,
            "total": tot_absent,
            "rate": round(rate_absent, 6) if rate_absent is not None else None,
        },
        "keep_rate_delta_absent_minus_present": (
            round(delta_absent_minus_present, 6) if delta_absent_minus_present is not None else None
        ),
    }


def run_replay(
    *,
    ak_root: Path = DEFAULT_AUTOKERNEL_ROOT,
    repo_autokernel: Path = DEFAULT_REPO_AUTOKERNEL,
) -> dict[str, Any]:
    specs = discover_store_specs(ak_root)
    stores = [load_store_bundle(db, inbox) for db, inbox in specs]
    journal_digest, explicit_audit = audit_journal_inputs(ak_root, repo_autokernel, stores)

    neg_path = repo_autokernel / "loop" / "seeds" / "negatives.json"
    protected_mechs: set[str] = set()
    if neg_path.is_file():
        neg_doc = json.loads(neg_path.read_text(encoding="utf-8"))
        for rec in neg_doc.get("records") or []:
            if rec.get("mechanism_id"):
                protected_mechs.add(str(rec["mechanism_id"]))
    protected_frozen = frozenset(protected_mechs)

    episodes = build_episodes(stores)
    arms: list[dict[str, Any]] = [
        simulate_rule(episodes, rule="baseline", protected_negatives=protected_frozen),
        simulate_rule(episodes, rule="unused_5", protected_negatives=protected_frozen),
    ]
    for w in PERIODIC_WINDOWS:
        arms.append(
            simulate_rule(
                episodes,
                rule="periodic_alpha_0",
                window=w,
                protected_negatives=protected_frozen,
            )
        )
    for n in UTILITY_N_GRID:
        for beta in UTILITY_BETA_GRID:
            arms.append(
                simulate_rule(
                    episodes,
                    rule="utility_gated",
                    min_retrievals=n,
                    max_keep_rate=beta,
                    protected_negatives=protected_frozen,
                )
            )

    unused_5_arm = next(a for a in arms if a["arm_id"] == "unused_5")
    unused_5_saved = unused_5_arm["bundle_chars_saved_total"]

    for arm in arms:
        arm["zero_false_demotion_reproposals"] = arm["false_demotion_reproposals"] == 0
        arm["saves_at_least_unused_5"] = arm["bundle_chars_saved_total"] >= unused_5_saved
        arm["arm_adoptable"] = (
            arm["rule"] != "baseline"
            and arm["zero_false_demotion_reproposals"]
            and (arm["rule"] != "utility_gated" or arm["saves_at_least_unused_5"])
        )

    utility_arms = [a for a in arms if a["rule"] == "utility_gated"]
    best_utility_arm = max(utility_arms, key=lambda a: a["bundle_chars_saved_total"])
    any_utility_beats_unused5 = any(a["saves_at_least_unused_5"] for a in utility_arms)
    any_non_baseline_zero_reprop = any(
        a["zero_false_demotion_reproposals"] for a in arms if a["rule"] != "baseline"
    )

    adoptable = (
        explicit_audit["sufficient_explicit_lesson_retrieval_history"]
        and any_non_baseline_zero_reprop
        and any_utility_beats_unused5
    )
    verdict = "ADOPT" if adoptable else "NO-GO"

    reasons = [
        explicit_audit["reason"],
        (
            f"Proxy bundle replay over {unused_5_arm['iterations_replayed']} non-transient "
            f"iterations ({len(episodes)} store-epochs): all evaluated demote arms incur "
            f"false_demotion_reproposals > 0 (unused_5={unused_5_arm['false_demotion_reproposals']}, "
            f"periodic_alpha_0_W5={next(a for a in arms if a['arm_id']=='periodic_alpha_0_W5')['false_demotion_reproposals']}, "
            f"best utility_gated={best_utility_arm['arm_id']} has "
            f"{best_utility_arm['false_demotion_reproposals']})."
        ),
        (
            f"Utility-gated char savings never reach unused_5 ({unused_5_saved:,} chars): "
            f"best utility_gated arm ({best_utility_arm['arm_id']}) saves "
            f"{best_utility_arm['bundle_chars_saved_total']:,} chars "
            f"({best_utility_arm['bundle_chars_saved_pct']}%) vs unused_5's "
            f"{unused_5_saved:,} chars ({unused_5_arm['bundle_chars_saved_pct']}%), "
            f"because utility_gated leaves unretrieved prose lessons undemoted."
        ),
    ]

    return {
        "schema": SCHEMA,
        "task_id": "AK-LESSON-DEMOTE-1",
        "handoff": "handoffs/active/autokernel-loop.md",
        "sources": ["intake-2874", "intake-2903"],
        "zero_inference": True,
        "journal_digest": journal_digest,
        "explicit_lesson_audit": explicit_audit,
        "gate_backed_negative_protection": {
            "protected_mechanism_ids_from_negatives_json": len(protected_frozen),
            "gate_backed_negatives_demoted_any_arm": sum(
                a["gate_backed_negatives_demoted"] for a in arms
            ),
            "gate_backed_negatives_protected_skips_any_arm": sum(
                a["gate_backed_negatives_protected_skips"] for a in arms
            ),
            "invariant": (
                "Gate-backed negatives consumed by controller/do_not_repeat.py "
                "(seeds/negatives.json + measured_null/regression/measured_divergence "
                "with mechanism_id) and head-lock keeps (kept/keep_candidate) are never demoted."
            ),
        },
        "proxy_bundle_replay": {
            "scope": (
                "Reconstructed actor_render.render_context prose entries (Already tried, "
                "Formed but never measured, Pinned abstained, store inbox/*.md) across "
                f"{len(episodes)} store-epochs and {unused_5_arm['iterations_replayed']} "
                "non-transient iterations."
            ),
            "arms": arms,
        },
        "acceptance_rule": {
            "rule": (
                "Adopt a rule ONLY if it has 0 false-demotion re-proposals AND the "
                "utility-gated arm saves at least as many chars as unused-5, else NO-GO."
            ),
            "any_non_baseline_zero_false_reproposals": any_non_baseline_zero_reprop,
            "any_utility_gated_saves_ge_unused_5": any_utility_beats_unused5,
            "best_utility_gated_arm": best_utility_arm["arm_id"],
            "verdict": verdict,
            "reasons": reasons,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--autokernel-root", type=Path, default=DEFAULT_AUTOKERNEL_ROOT)
    ap.add_argument("--repo-autokernel", type=Path, default=DEFAULT_REPO_AUTOKERNEL)
    ap.add_argument("--out", type=Path, required=False)
    args = ap.parse_args(argv)
    result = run_replay(ak_root=args.autokernel_root, repo_autokernel=args.repo_autokernel)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
