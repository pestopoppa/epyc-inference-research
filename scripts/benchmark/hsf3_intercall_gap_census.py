#!/usr/bin/env python3
"""HSF-3: per-session inter-call gap census from existing logs (read-only, no inference).

Gap = next enqueue - previous completion for the same session key. A session is
"qualified" when it yields at least one non-negative gap. A class (or class/role
cell) with fewer than MIN_SESSIONS qualified sessions is deferred and publishes
no percentiles, curve or replicate statistics.

The return-within-T curve is over observed gaps only: a session's last call has
no recorded return, so this is P(gap <= T | a next call was observed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

SCHEMA = "epyc.hsf3.intercall_gap_census.v1"
MIN_SESSIONS = 50
HORIZONS = {"3m": 180, "1h": 3600, "24h": 86400, "72h": 259200, "7d": 604800}
CLASSES = ("opencode_v1", "chat_repl", "autopilot")
PRODUCTION_PORTS = range(8000, 10000)

ORCH = Path("/mnt/raid0/llm/epyc-orchestrator")
ARCHIVE = Path("/mnt/raid0/llm/archive/scratch-evidence-20261125")
TAP_ROOTS = (Path("/mnt/raid0/llm/tmp"), ORCH / "logs", ORCH / "data", ARCHIVE)
TAP_DEPTH = 5
OUT = Path(__file__).resolve().parents[2] / "data/c26-campaign-20261207/HSF-3-INTERCALL-GAP-CENSUS.json"


def parse_ts(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()


def session_hash(session_id: str) -> str:
    """Same key as the orchestrator dispatch ledger."""
    return hashlib.sha256(session_id.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def session_gaps(calls: Iterable[dict]) -> tuple[list[tuple[float, str]], int]:
    """Return ([(gap_s, role of the completed call)], overlapping_pairs)."""
    ordered = sorted(calls, key=lambda c: c["enqueue"])
    gaps, negative = [], 0
    for prev, nxt in zip(ordered, ordered[1:]):
        if prev["completion"] is None:
            continue
        gap = nxt["enqueue"] - prev["completion"]
        if gap < 0:
            negative += 1
        else:
            gaps.append((gap, prev["role"]))
    return gaps, negative


def stats(gaps: list[float]) -> dict:
    n = len(gaps)
    return {
        "n_gaps": n,
        **{f"p{q}_s": percentile(gaps, q) for q in (50, 90, 99)},
        "return_within": {
            k: (sum(g <= t for g in gaps) / n if n else None) for k, t in HORIZONS.items()
        },
    }


def summarize(sessions: list[tuple[float, list[float]]]) -> dict:
    """Summarize qualified sessions given as (first_enqueue, gaps)."""
    ordered = sorted(sessions, key=lambda s: s[0])
    half = len(ordered) // 2
    windows = {"early": ordered[:half], "late": ordered[half:]}
    gaps = [g for _, gs in ordered for g in gs]
    ok = len(ordered) >= MIN_SESSIONS
    out: dict[str, Any] = {
        "status": "measured" if ok else "deferred_insufficient_n",
        "qualified_sessions": len(ordered),
        "n_qualified_sessions": len(ordered),
    }
    blank = {"p50_s": None, "p90_s": None, "p99_s": None, "return_within": None}
    out.update(stats(gaps) if ok else {"n_gaps": len(gaps), **blank})
    out["replicate"] = {}
    for name, window in windows.items():
        wg = [g for _, gs in window for g in gs]
        row = {"sessions": len(window)}
        row.update(stats(wg) if ok else {"n_gaps": len(wg), **blank})
        out["replicate"][name] = row
    return out


def census(calls: Iterable[dict], extra_classes: tuple[str, ...] = ()) -> dict:
    """Calls: {client_class, key, request_id, role, enqueue, completion}."""
    by_class: dict[str, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    unkeyed: Counter = Counter()
    for i, c in enumerate(calls):
        if not c["key"] or c["enqueue"] is None:
            unkeyed[c["client_class"]] += 1
            continue
        # one row per (session, request): the same call may appear in two sources
        by_class[c["client_class"]][c["key"]][c["request_id"] or f"row{i}"] = c
    result = {}
    for cls in sorted(set(CLASSES) | set(extra_classes) | set(by_class) | set(unkeyed)):
        sessions, roles, negative = [], defaultdict(list), 0
        role_negative: Counter = Counter()
        role_keys: dict[str, set] = defaultdict(set)
        for key, rows in by_class.get(cls, {}).items():
            for row in rows.values():
                role_keys[row["role"]].add(key)
            gaps, neg = session_gaps(rows.values())
            negative += neg
            ordered_rows = sorted(rows.values(), key=lambda r: r["enqueue"])
            for prev, nxt in zip(ordered_rows, ordered_rows[1:]):
                if prev["completion"] is not None and nxt["enqueue"] < prev["completion"]:
                    role_negative[prev["role"]] += 1
            if not gaps:
                continue
            first = min(r["enqueue"] for r in rows.values())
            sessions.append((first, [g for g, _ in gaps]))
            per_role = defaultdict(list)
            for gap, role in gaps:
                per_role[role].append(gap)
            for role, gs in per_role.items():
                roles[role].append((first, gs))
        result[cls] = {
            "total_sessions": len(by_class.get(cls, {})),
            "calls_without_session_key_or_enqueue": unkeyed[cls],
            "overlapping_pairs_excluded": negative,
            "n_overlaps_skipped": negative,
            **summarize(sessions),
            "per_role": {
                role: {"total_sessions": len(keys), "n_overlaps_skipped": role_negative[role],
                       **summarize(roles.get(role, []))}
                for role, keys in sorted(role_keys.items())
            },
        }
    return result


def is_production(row: dict) -> bool:
    url = (row.get("instance") or {}).get("backend_url")
    if not url:
        return False
    parts = urlsplit(url)
    return parts.hostname in ("localhost", "127.0.0.1") and parts.port in PRODUCTION_PORTS


def dispatch_class(client_class: str | None) -> str:
    if client_class == "v1_client" or (client_class or "").startswith("external:opencode"):
        return "opencode_v1"
    if client_class == "campaign":
        return "autopilot"
    return f"unmapped:{client_class}"


def jsonl(path: Path, bad: Counter) -> Iterable[dict]:
    with path.open(errors="replace") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except ValueError:
                bad["malformed_lines"] += 1
                continue
            if isinstance(row, dict):
                yield row


def read_dispatch(path: Path) -> tuple[list[dict], dict]:
    calls, c = [], Counter()
    for row in jsonl(path, c):
        if row.get("kind") != "dispatch":
            continue
        key = (row.get("session") or {}).get("key")
        c["dispatch_rows"] += 1
        c["rows_with_session_key"] += bool(key)
        call = {
            "client_class": dispatch_class((row.get("client") or {}).get("class")),
            "key": key,
            "request_id": row.get("request_id"),
            "role": row.get("role") or "unrecorded",
            "enqueue": parse_ts(row.get("ts_arrival")),
            "completion": parse_ts(row.get("ts_end")) if row.get("completion_observed") else None,
            "production": is_production(row),
        }
        c["non_production_backend_rows"] += not call["production"]
        calls.append(call)
    return calls, dict(c)


def read_serving_calls(path: Path) -> tuple[list[dict], dict]:
    calls, counts = [], Counter()
    for row in jsonl(path, counts):
        if row.get("schema") != "epyc.orchestrator.serving_call.v1":
            continue
        caller = row.get("caller") or {}
        sid = row.get("x_session_id") or caller.get("x_session_id")
        basis = "x_session_id" if sid else "caller.task_id"
        sid = sid or caller.get("task_id")
        source = row.get("source") or caller.get("source")
        cls = source if source in ("autopilot", "benchmark") else "chat_repl"
        counts["records"] += 1
        counts[f"session_key_basis:{basis}" if sid else "missing_session_key"] += 1
        calls.append({
            "client_class": cls, "key": f"{basis}:{sid}" if sid else None,
            "request_id": row.get("record_id"), "role": row.get("role")
            or caller.get("role") or "unrecorded", "enqueue": parse_ts(row.get("ts_start")),
            "completion": parse_ts(row.get("ts_end")), "production": True,
        })
    return calls, dict(counts)


def read_tap_events(path: Path) -> tuple[list[dict], dict]:
    reqs: dict[str, dict] = {}
    c: Counter = Counter()
    for row in jsonl(path, c):
        event, rid = row.get("event"), row.get("request_id")
        if event not in ("start", "end") or not rid:
            continue
        call = reqs.setdefault(rid, {
            "client_class": "opencode_v1", "key": None, "request_id": rid,
            "role": row.get("role") or "unrecorded", "enqueue": None, "completion": None,
            "production": True,
        })
        sid = (row.get("request_keys") or {}).get("x_session_id")
        if sid:
            call["key"] = session_hash(str(sid))
        ts = parse_ts(row.get("ts_epoch", row.get("ts")))
        call["enqueue" if event == "start" else "completion"] = ts
    c["requests"] = len(reqs)
    c["requests_with_x_session_id"] = sum(bool(r["key"]) for r in reqs.values())
    # a request without a session id cannot be attributed to any client class
    return [r for r in reqs.values() if r["key"]], dict(c)


def read_tap_text(path: Path) -> tuple[list[dict], dict]:
    c: Counter = Counter()
    with path.open(errors="replace") as fh:
        for line in fh:
            if re.match(r"\[\d{4}-\d\d-\d\d [\d:]+\] ROLE=", line):
                c["request_headers"] += 1
                c["headers_with_session_key"] += bool(re.search(r"\bSESSION(_ID)?=", line))
    return [], dict(c)


def read_progress(path: Path) -> tuple[list[dict], dict]:
    """Progress rows are keyed by task_id (one per request), not by session."""
    c: Counter = Counter()
    keys = set()
    for row in jsonl(path, c):
        c["rows"] += 1
        data = row.get("data") or {}
        sid = data.get("session_id") or row.get("session_id")
        if sid:
            keys.add(session_hash(str(sid)))
            c[f"session_keyed:{row.get('event_type')}"] += 1
    return [], {**c, "distinct_session_keys": len(keys), "session_key_hashes": sorted(keys)}


def read_sqlite(path: Path) -> tuple[list[dict], dict]:
    wal = Path(f"{path}-wal")
    flags = "mode=ro" if wal.exists() and wal.stat().st_size else "mode=ro&immutable=1"
    con = sqlite3.connect(f"file:{path}?{flags}", uri=True)
    calls: list[dict] = []
    info: dict[str, Any] = {"tables": {}}
    try:
        names = [r[0] for r in con.execute(
            "select name from sqlite_master where type='table' and sql not like 'CREATE VIRTUAL%'")]
        for name in names:
            cols = [r[1] for r in con.execute(f'pragma table_info("{name}")')]
            entry = {"rows": con.execute(f'select count(*) from "{name}"').fetchone()[0]}
            if "session_id" in cols:
                entry["distinct_session_ids"] = con.execute(
                    f'select count(distinct session_id) from "{name}"').fetchone()[0]
            info["tables"][name] = entry
        if "session_messages" in names:
            pending: dict[str, dict] = {}
            for sid, turn, role, created, updated in con.execute(
                    "select session_id, turn_id, role, created_at, updated_at "
                    "from session_messages order by id"):
                turn_key = f"{sid}:{turn}"
                call = pending.setdefault(turn_key, {
                    "client_class": "chat_repl", "key": session_hash(str(sid)),
                    "request_id": turn_key, "role": "unrecorded", "enqueue": None,
                    "completion": None, "production": True,
                })
                if role == "user":
                    call["enqueue"] = parse_ts(created)
                elif role == "assistant":
                    call["completion"] = parse_ts(updated or created)
            calls = list(pending.values())
    except sqlite3.Error as exc:
        info["error"] = str(exc)
    finally:
        con.close()
    return calls, info


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_taps(roots: Iterable[Path]) -> list[tuple[str, Path]]:
    found = {}
    for root in roots:
        for base, dirs, files in os.walk(root):
            if len(Path(base).relative_to(root).parts) >= TAP_DEPTH:
                dirs.clear()
            for name in files:
                path = Path(base) / name
                if name.endswith((".lock", ".py", ".pyc", ".sh", ".json")):
                    continue
                if any(fnmatch(name, p) for p in
                       ("*tap*events*.jsonl*", "*.log.events.jsonl*")) or (
                           Path(base).name == "tap" and fnmatch(name, "*.events.jsonl*")):
                    found[path] = "inference_tap_events"
                elif name.startswith("inference_tap.log"):
                    found[path] = "inference_tap_text"
    return [(kind, path) for path, kind in sorted(found.items())]


def default_sources() -> list[tuple[str, Path]]:
    sources = find_taps(TAP_ROOTS)
    sources += [("dispatch_ledger", p) for p in sorted(ORCH.glob("logs/dispatch/dispatch.jsonl*"))
                if p.suffix != ".lock"]
    sources += [("progress_log", p) for p in sorted(ORCH.glob("logs/progress/*.jsonl"))]
    sqlite_paths = sorted(ORCH.glob("data/trace/*.sqlite"))
    memory = ORCH / "orchestration/repl_memory"
    sqlite_paths += sorted(memory.glob("sessions/*.db"))
    sqlite_paths += sorted(ARCHIVE.glob("cal-1025/ufh12-reqb/copy/*/sessions.db"))
    return sources + [("sqlite", p) for p in sqlite_paths]


READERS = {
    "serving_calls": read_serving_calls,
    "dispatch_ledger": read_dispatch,
    "inference_tap_events": read_tap_events,
    "inference_tap_text": read_tap_text,
    "progress_log": read_progress,
    "sqlite": read_sqlite,
}


def build_receipt(sources: list[tuple[str, Path]], serving_calls: bool = False) -> dict:
    scanned, calls, progress_keys = [], [], set()
    for kind, path in sources:
        before = path.stat()
        digest = sha256_file(path)
        rows, info = READERS[kind](path)
        after = path.stat()
        progress_keys.update(info.pop("session_key_hashes", []))
        calls += rows
        scanned.append({
            "kind": kind, "path": str(path), "bytes": before.st_size, "sha256": digest,
            "stable_during_scan": (before.st_size, before.st_mtime_ns)
            == (after.st_size, after.st_mtime_ns),
            "pricing": info,
        })
    production = [c for c in calls if c["production"]]
    receipt = {
        "schema": SCHEMA,
        "item": "HSF-3",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inference_calls": 0,
        "min_qualified_sessions": MIN_SESSIONS,
        "horizons_s": HORIZONS,
        "method": {
            "gap": "next ts_enqueue - previous ts_completion, same session key, negatives excluded",
            "return_within": "share of observed gaps <= T; sessions that never return are not seen",
            "replicate": "qualified sessions split in half by first enqueue time",
            "population": "classes uses localhost backends on ports 8000-9999; "
                          "all_rows_including_non_production is for source pricing only",
            "class_mapping": "opencode_v1 = derived v1_client/external:opencode or tap "
                             "x_session_id (not proof the client was OpenCode); "
                             "autopilot = campaign workload; chat_repl = session_messages",
        },
        "classes": census(production, ("benchmark",) if serving_calls else ()),
        "all_rows_including_non_production": {
            name: {k: row[k] for k in ("total_sessions", "qualified_sessions", "n_gaps", "status")}
            for name, row in census(calls).items()
        },
        "progress_log_distinct_session_keys": len(progress_keys),
        "scanned_sources": scanned,
    }
    if serving_calls:
        receipt["session_key_basis"] = "caller.task_id"
        receipt["method"].update({
            "gap": "next ts_start - previous ts_end, same session key, negatives excluded",
            "population": "serving_call.v1 records; no backend filtering",
            "class_mapping": "source autopilot or benchmark; all other sources chat_repl; "
                             "opencode_v1 unavailable",
            "session_key": "x_session_id when present, otherwise caller.task_id "
                           "(episode scoped, not cross-episode)",
        })
    return receipt


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--serving-calls-path", type=Path, default=None)
    args = parser.parse_args(argv)
    sources = ([('serving_calls', args.serving_calls_path)] if args.serving_calls_path
               else default_sources())
    receipt = build_receipt(sources, serving_calls=args.serving_calls_path is not None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    for name, row in receipt["classes"].items():
        print(name, row["status"], f"sessions={row['total_sessions']}",
              f"qualified={row['qualified_sessions']}", f"gaps={row['n_gaps']}")
    print("all_rows", json.dumps(receipt["all_rows_including_non_production"]))
    print("sources", dict(Counter(s["kind"] for s in receipt["scanned_sources"])),
          "unstable", sum(not s["stable_during_scan"] for s in receipt["scanned_sources"]))


if __name__ == "__main__":
    main()
