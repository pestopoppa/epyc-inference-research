#!/usr/bin/env python3
"""RI-25 fold-replay audit (zero inference, read-only over orchestrator logs).

Classifies per-role fold candidacy from real RI-25a delegation records
(schema epyc.ri25.delegation_record.v1). Fails closed: with fewer than
MIN_RECORDS real records a role is INSUFFICIENT_REPLAYABLE_RECORDS.
Never fabricates records; legacy logs are only mined for observability counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCHEMA = "epyc.ri25.delegation_record.v1"
CAP = 4000
MIN_RECORDS = 30
TRUNC_MAX = 0.05
REASK_MAX = 0.10
CORE_ROLES = ("worker_math", "worker_general", "worker_summarize")
DELEG_KEYS = ("delegate", "worker_math", "worker_general", "worker_summarize")


def classify(n: int, ctx: int, trunc: int, reask: int) -> str:
    """Fail-closed verdict for one role."""
    if n < MIN_RECORDS:
        return "INSUFFICIENT_REPLAYABLE_RECORDS"
    if ctx > 0 or trunc / n > TRUNC_MAX or reask / n > REASK_MAX:
        return "DO_NOT_FOLD"
    return "SAFE_FOLD_CANDIDATE"


def role_table(records: list[dict]) -> dict[str, dict]:
    calls = [r for r in records if r.get("schema") == SCHEMA and r.get("record_type") == "delegation_call"]
    reasked: set[str] = set()
    for r in records:
        if r.get("schema") == SCHEMA and r.get("record_type") == "caller_followup":
            f = r.get("caller_followup_event") or {}
            if f.get("is_reask") and f.get("linked_record_id"):
                reasked.add(f["linked_record_id"])
    for r in calls:
        f = r.get("caller_followup_event") or {}
        if isinstance(f, dict) and f.get("is_reask") and r.get("previous_call_id_for_role"):
            reasked.add(r["previous_call_id_for_role"])
    roles = list(CORE_ROLES) + sorted({r["target_role"] for r in calls} - set(CORE_ROLES))
    out = {}
    for role in roles:
        rs = [r for r in calls if r["target_role"] == role]
        n = len(rs)
        ctx = sum(1 for r in rs if r.get("persona") or r.get("schema_validation") or r.get("parallel") or r.get("handoff_truncated"))
        tr = sum(1 for r in rs if r.get("handoff_truncated") or r.get("context_full_chars", 0) > CAP)
        ra = sum(1 for r in rs if r["record_id"] in reasked)
        out[role] = {
            "total_records": n, "role_context_required": ctx, "truncated_4000": tr,
            "truncation_rate": tr / n if n else None,
            "caller_reask": ra, "caller_reask_rate": ra / n if n else None,
            "verdict": classify(n, ctx, tr, ra),
        }
    return out


def load_real_records(paths: list[Path]) -> list[dict]:
    recs = []
    for p in paths:
        for line in p.read_text(errors="replace").splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict) and d.get("schema") == SCHEMA:
                recs.append(d)
    return recs


def mine_legacy(path: Path) -> dict:
    """Count legacy delegation-looking events; they carry no cap/re-ask fields."""
    total = hits = 0
    roles: dict[str, int] = {}
    for line in path.open(errors="replace"):
        total += 1
        low = line.lower()
        if not any(k in low for k in DELEG_KEYS):
            continue
        try:
            json.loads(line)
        except ValueError:
            continue
        hits += 1
        for k in ("worker_math", "worker_general", "worker_summarize"):
            if k in low:
                roles[k] = roles.get(k, 0) + 1
    return {"lines": total, "delegation_keyword_lines": hits, "role_mentions": roles}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="*", default=[])
    ap.add_argument("--legacy", nargs="*", default=[])
    ap.add_argument("--output")
    a = ap.parse_args(argv)
    recs = load_real_records([Path(p) for p in a.records])
    rep = {
        "schema": "epyc.ri25.fold_replay_audit.v1",
        "real_ri25a_records": len(recs),
        "roles": role_table(recs),
        "legacy_logs": {p: mine_legacy(Path(p)) for p in a.legacy},
        "legacy_truncation_observable": False,
        "legacy_reask_observable": False,
    }
    txt = json.dumps(rep, indent=2, sort_keys=True)
    if a.output:
        Path(a.output).write_text(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
