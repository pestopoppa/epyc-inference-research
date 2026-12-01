#!/usr/bin/env python3
"""AKX-ALL-32 prep: per-lane cross_lane/<lane>.json job runner around the landed emitter."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = ("lane", "candidate_commit", "anchor_commit", "metrics")


def _gate():
    sys.path.insert(0, str(ROOT / "scripts" / "kernel_rnd"))
    from autokernel.loop import cross_lane_gate  # noqa: PLC0415
    return cross_lane_gate


def load_job(path):
    job = json.loads(Path(path).read_text())
    miss = [k for k in REQUIRED if k not in job]
    if miss:
        raise ValueError(f"job missing fields: {miss}")
    if not (job.get("model_id") or job.get("model_path")):
        raise ValueError("job needs model_id or model_path")
    return job


def validate(job, gate=None):
    """Build evidence without writing; returns (doc, lane_verdict)."""
    gate = gate or _gate()
    doc = gate.build_lane_evidence(
        lane=job["lane"], candidate_commit=job["candidate_commit"], anchor_commit=job["anchor_commit"],
        metrics=job["metrics"], model_id=job.get("model_id"), model_path=job.get("model_path"),
        allow_failing=True)
    return doc, gate.lane_verdict(doc, candidate_commit=job["candidate_commit"])


def target_path(store, lane):
    return Path(store) / "cross_lane" / f"{lane}.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", required=True, help="JSON: lane, candidate_commit, anchor_commit, metrics, model_id")
    ap.add_argument("--store", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    job = load_job(a.job)
    doc, verdict = validate(job)
    tgt = target_path(a.store, doc["lane"])
    if a.dry_run:
        print(json.dumps({"lane": doc["lane"], "target": str(tgt), "admissible": verdict.admissible,
                          "reasons": list(verdict.reasons), "written": False}))
        return 0
    if os.environ.get("WINDOW_CONFIRMED") != "1":
        print("REFUSED: live emission requires WINDOW_CONFIRMED=1", file=sys.stderr)
        return 2
    path = _gate().emit_lane_evidence(
        store=a.store, lane=job["lane"], candidate_commit=job["candidate_commit"],
        anchor_commit=job["anchor_commit"], metrics=job["metrics"],
        model_id=job.get("model_id"), model_path=job.get("model_path"))
    print(json.dumps({"written": str(path)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
