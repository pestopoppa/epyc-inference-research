#!/usr/bin/env python3
"""Summarize Claude Code usage journals without exporting conversation content."""
import argparse
import datetime as dt
import json
import math
from collections import defaultdict
from pathlib import Path

FIELDS = ("cache_read_input_tokens", "cache_creation_input_tokens", "input_tokens", "output_tokens")


def quantities(rows):
    totals = [sum(row["usage"][i] for row in rows) for i in range(4)]
    read, creation, uncached, output = totals
    inputs = read + creation + uncached
    return {"messages": len(rows), "cache_read": read, "cache_creation": creation,
            "uncached_input": uncached, "output": output, "total_input": inputs,
            "total_tokens": inputs + output, "h": read / inputs if inputs else None,
            "cache_creation_share": creation / inputs if inputs else None,
            "uncached_input_share": uncached / inputs if inputs else None,
            "input_output_ratio": inputs / output if output else None}


def buckets(rows, count=10):
    n = len(rows)
    return [] if not n else [
        rows[i * (n // min(count, n)) + min(i, n % min(count, n)):
             (i + 1) * (n // min(count, n)) + min(i + 1, n % min(count, n))]
        for i in range(min(count, n))]


def comparison(first, last):
    a, b = quantities(first)["h"], quantities(last)["h"]
    return {"first_h": a, "last_h": b, "delta_h": b - a if a is not None and b is not None else None}


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * p
    lo = math.floor(pos)
    return values[lo] + (values[math.ceil(pos)] - values[lo]) * (pos - lo)


def scan(root):
    files = sorted(root.rglob("*.jsonl"))
    records, counters = {}, defaultdict(int, {key: 0 for key in ("lines", "malformed_lines", "non_object_lines", "non_assistant_lines", "assistant_without_usage", "invalid_usage_lines", "missing_identity_lines", "invalid_timestamp_lines", "duplicate_usage_lines", "valid_usage_lines")})
    for path in files:
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line_no, line in enumerate(stream, 1):
                counters["lines"] += 1
                try:
                    obj = json.loads(line)
                except (ValueError, UnicodeError):
                    counters["malformed_lines"] += 1
                    continue
                if not isinstance(obj, dict):
                    counters["non_object_lines"] += 1
                    continue
                if obj.get("type") != "assistant" or not isinstance(obj.get("message"), dict):
                    counters["non_assistant_lines"] += 1
                    continue
                msg = obj["message"]
                usage = msg.get("usage")
                if not isinstance(usage, dict):
                    counters["assistant_without_usage"] += 1
                    continue
                vals = [usage.get(k, 0) for k in FIELDS]
                if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in vals):
                    counters["invalid_usage_lines"] += 1
                    continue
                ident = msg.get("id") or obj.get("requestId")
                if not ident:
                    counters["missing_identity_lines"] += 1
                    continue
                try:
                    stamp = dt.datetime.fromisoformat(obj["timestamp"].replace("Z", "+00:00"))
                    if stamp.tzinfo is None:
                        raise ValueError("missing timezone")
                    stamp = stamp.astimezone(dt.timezone.utc)
                except (KeyError, ValueError, TypeError, AttributeError):
                    counters["invalid_timestamp_lines"] += 1
                    continue
                # Message IDs identify streaming chunks; request ID is a fallback only.
                key = ("message", ident) if msg.get("id") else ("request", ident)
                if key in records:
                    counters["duplicate_usage_lines"] += 1
                records[key] = {"usage": vals, "timestamp": stamp.isoformat(),
                                "session": obj.get("sessionId") or str(path.relative_to(root)),
                                "order": line_no}
                counters["valid_usage_lines"] += 1
    rows = sorted(records.values(), key=lambda r: (r["timestamp"], r["order"]))
    sessions, calendar = defaultdict(list), {k: defaultdict(list) for k in ("date", "week", "month")}
    for row in rows:
        sessions[row["session"]].append(row)
        date = dt.datetime.fromisoformat(row["timestamp"]).date()
        for kind, key in (("date", date.isoformat()), ("week", (date - dt.timedelta(days=date.weekday())).isoformat()), ("month", date.isoformat()[:7])):
            calendar[kind][key].append(row)
    session_results = []
    for session, items in sorted(sessions.items()):
        parts = buckets(items)
        midpoint = len(items) // 2
        half = comparison(items[:midpoint], items[midpoint:]) if midpoint else comparison([], [])
        ends = comparison(parts[0], parts[-1]) if len(parts) > 1 else comparison([], [])
        q = quantities(items)
        session_results.append({"session": session, "first_timestamp": items[0]["timestamp"],
                                "last_timestamp": items[-1]["timestamp"], "totals": q,
                                "tokens_per_turn": q["total_tokens"] / len(items),
                                "first_vs_second_half": half, "first_vs_last_bucket": ends,
                                "buckets": [{"first_timestamp": p[0]["timestamp"], "last_timestamp": p[-1]["timestamp"], **quantities(p)} for p in parts]})
    def trajectory(field):
        values = [s[field]["delta_h"] for s in session_results if s[field]["delta_h"] is not None]
        up = sum(v > 0 for v in values)
        return {"comparable_sessions": len(values), "increasing_sessions": up,
                "increasing_pct": 100 * up / len(values) if values else None,
                "unchanged_sessions": sum(v == 0 for v in values)}
    intensities = [s["totals"]["total_tokens"] for s in session_results]
    per_turn = [s["tokens_per_turn"] for s in session_results]
    return {"methodology": {"deduplication": "Global message.id, requestId fallback; last valid row in sorted file and line order wins", "turn": "one deduplicated assistant message with usage", "buckets": "up to ten nearly equal message-count buckets, chronological UTC", "week": "UTC Monday start", "percentile": "linear interpolation", "scope": str(root)},
            "provenance": {"files_scanned": len(files), "deduplicated_messages": len(rows), "first_timestamp": rows[0]["timestamp"] if rows else None, "last_timestamp": rows[-1]["timestamp"] if rows else None, **dict(counters)},
            "eq4_status": "COMPLETE", "overall": quantities(rows),
            "calendar": {kind: {k: quantities(v) for k, v in sorted(groups.items())} for kind, groups in calendar.items()},
            "session_intensity": {"sessions": len(session_results), "tokens_per_session_median": percentile(intensities, .5), "tokens_per_session_p90": percentile(intensities, .9), "tokens_per_turn_median": percentile(per_turn, .5), "tokens_per_turn_p90": percentile(per_turn, .9)},
            "trajectory": {"first_vs_second_half": trajectory("first_vs_second_half"), "first_vs_last_bucket": trajectory("first_vs_last_bucket")},
            "definition_1": {"status": "NOT EVALUABLE", "verdict": None, "reason": "Journals do not establish a release-to-comparable-completed-task join with total task tokens and fixed-judge quality scores; session cache trajectories alone cannot evaluate Definition 1."}, "sessions": session_results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/home/node/.claude/projects"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(scan(args.root), separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
