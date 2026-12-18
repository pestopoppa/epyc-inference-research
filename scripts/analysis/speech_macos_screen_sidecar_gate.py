#!/usr/bin/env python3
"""Offline, CPU-only screen transition sidecar gate."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import time
from pathlib import Path

import numpy as np

STATUS = "OFFLINE_HARNESS_READY_AWAITING_MAC_TRANSITIONS"


def freeze_manifest(events):
    """Validate and hash canonical manifest metadata, including frame content hashes."""
    if not isinstance(events, list) or len(events) != 1200:
        raise ValueError("manifest must contain exactly 1200 transitions")
    ids = set()
    counts = {"calibration": 0, "held_out": 0}
    critical = 0
    for event in events:
        if not isinstance(event, dict) or event.get("split") not in counts:
            raise ValueError("invalid event or split")
        identifier = event.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError("event IDs must be unique nonempty strings")
        ids.add(identifier)
        counts[event["split"]] += 1
        if not isinstance(event.get("critical"), bool):
            raise ValueError("critical label must be boolean")
        critical += event["critical"]
        start, end = event.get("timestamp_before"), event.get("timestamp_after")
        if (isinstance(start, bool) or isinstance(end, bool)
                or not isinstance(start, (int, float)) or not isinstance(end, (int, float))
                or not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start):
            raise ValueError("invalid transition timestamps")
        for key in ("before_sha256", "after_sha256"):
            value = event.get(key)
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("invalid frame digest")
    if counts != {"calibration": 200, "held_out": 1000} or critical < 200:
        raise ValueError("invalid split or critical count")
    payload = json.dumps(events, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {"sha256": hashlib.sha256(payload).hexdigest(), "counts": counts, "critical_events": critical}


def features(before, after, before_text=None, after_text=None, embedding_hook=None):
    a, b = np.asarray(before, dtype=np.float64), np.asarray(after, dtype=np.float64)
    if a.ndim != 2 or a.shape != b.shape or min(a.shape) < 9 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("frames must be finite matching grayscale arrays of at least 9x9")
    delta = np.abs(a - b) / 255.0
    tiles = [np.any(tile > 0) for row in np.array_split(delta, 4, axis=0)
             for tile in np.array_split(row, 4, axis=1)]
    # Fixed nearest-neighbour sampling makes the hashes deterministic and dependency-free.
    def sample(x, h, w):
        return x[np.ix_(np.linspace(0, x.shape[0] - 1, h).astype(int),
                        np.linspace(0, x.shape[1] - 1, w).astype(int))]
    da, db = sample(a, 8, 9), sample(b, 8, 9)
    dhash = np.mean((da[:, 1:] > da[:, :-1]) != (db[:, 1:] > db[:, :-1]))
    # Low-frequency DCT coefficients implement pHash without external image libraries.
    n = 32
    grid = np.arange(n)
    basis = np.cos(np.pi * (2 * grid[None, :] + 1) * np.arange(8)[:, None] / (2 * n))
    def phash(x):
        coeff = basis @ sample(x, n, n) @ basis.T
        return coeff.ravel()[1:] > np.median(coeff.ravel()[1:])
    pa, pb = phash(a), phash(b)
    result = {"pixel_l1": float(delta.mean()), "pixel_l2": float(np.sqrt(np.mean(delta ** 2))),
              "changed_tile_ratio": float(np.mean(tiles)), "dhash_distance": float(dhash),
              "phash_distance": float(np.mean(pa != pb))}
    if before_text is None or after_text is None:
        result.update(text_jaccard_distance=None, text_token_delta=None)
    else:
        x, y = set(before_text.lower().split()), set(after_text.lower().split())
        result.update(text_jaccard_distance=1 - len(x & y) / len(x | y) if x | y else 0.0,
                      text_token_delta=len(x ^ y))
    result["embedding_distance"] = None
    result["embedding_abstention"] = "weights_or_hook_unavailable"
    if embedding_hook is not None:
        try:
            x, y = (np.asarray(v, dtype=float).ravel() for v in embedding_hook(before, after))
            denom = np.linalg.norm(x) * np.linalg.norm(y)
            if x.shape != y.shape or not denom or not np.isfinite(denom):
                raise ValueError("invalid embeddings")
            result["embedding_distance"] = float(np.clip(1 - np.dot(x, y) / denom, 0, 2))
            result["embedding_abstention"] = None
        except Exception as exc:  # noqa: BLE001
            result["embedding_abstention"] = f"embedding_unavailable: {type(exc).__name__}"
    return result


def decision_gate(added_critical_misses, vlm_call_reduction, p95_latency_ms, peak_rss_mib):
    values = (added_critical_misses, vlm_call_reduction, p95_latency_ms, peak_rss_mib)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        return "DROP"
    return ("PASS" if added_critical_misses == 0 and 0.30 <= vlm_call_reduction <= 1
            and 0 <= p95_latency_ms <= 100 and 0 <= peak_rss_mib <= 512 else "DROP")


def evaluate(events, frames, embedding_hook=None):
    frozen = freeze_manifest(events)
    records = []
    for event in events:
        start = time.perf_counter_ns()
        record = {"id": event["id"], "split": event["split"], "critical": event["critical"]}
        try:
            before, after = frames[event["id"]]
            for frame, key in ((before, "before_sha256"), (after, "after_sha256")):
                if hashlib.sha256(np.asarray(frame).tobytes()).hexdigest() != event[key]:
                    raise ValueError("frame digest mismatch")
            f = features(before, after, event.get("before_text"), event.get("after_text"), embedding_hook)
            record.update(features=f, score=max(f["pixel_l1"], f["dhash_distance"],
                                                 f["phash_distance"], f["text_jaccard_distance"] or 0,
                                                 f["embedding_distance"] or 0), failure=None,
                          abstentions=[f["embedding_abstention"]] if f["embedding_abstention"] else [])
            if f["text_jaccard_distance"] is None:
                record["abstentions"].append("text_annotations_unavailable")
        except Exception as exc:  # noqa: BLE001
            record.update(score=None, failure=f"{type(exc).__name__}: {exc}", abstentions=["sidecar_failure"])
        record["latency_ms"] = (time.perf_counter_ns() - start) / 1e6
        records.append(record)
    cal = [r for r in records if r["split"] == "calibration"]
    critical_scores = [r["score"] for r in cal if r["critical"] and r["score"] is not None]
    # A failure always invokes the anchor; no calibration criticals means no evidence to suppress it.
    threshold = min(critical_scores) if critical_scores else None
    for r in records:
        r["invoke_vlm"] = threshold is None or r["score"] is None or r["score"] >= threshold
    held = [r for r in records if r["split"] == "held_out"]
    misses = sum(r["critical"] and not r["invoke_vlm"] for r in held)
    reduction = sum(not r["invoke_vlm"] for r in held) / len(held)
    p95 = float(np.percentile([r["latency_ms"] for r in held], 95))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 if os.uname().sysname != "Darwin" else 1024 * 1024)
    return {"manifest": frozen, "threshold": threshold, "added_critical_misses": misses,
            "vlm_call_reduction": reduction, "p95_latency_ms": p95, "peak_rss_mib": rss,
            "decision": decision_gate(misses, reduction, p95, rss), "records": records}


def synthetic_fixture():
    events, frames = [], {}
    base = np.zeros((32, 32), dtype=np.uint8)
    for i in range(1200):
        critical = i % 4 == 0
        after = base.copy()
        if critical:
            after[8:24, 8:24] = 255
        identifier = f"synthetic-{i:04d}"
        events.append({"id": identifier, "split": "calibration" if i < 200 else "held_out",
                       "critical": critical, "timestamp_before": i * 2, "timestamp_after": i * 2 + 1,
                       "before_sha256": hashlib.sha256(base.tobytes()).hexdigest(),
                       "after_sha256": hashlib.sha256(after.tobytes()).hexdigest()})
        frames[identifier] = (base, after)
    return events, frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-smoke", action="store_true", required=True)
    parser.add_argument("--out", default="data/c26-campaign-20261218/SPEECH-MACOS-SCREEN-SIDECAR-GATE-1.json")
    args = parser.parse_args()
    result = evaluate(*synthetic_fixture())
    records = result.pop("records")
    result.update(id="SPEECH-MACOS-SCREEN-SIDECAR-GATE-1", status=STATUS,
                  dataset_kind="synthetic_fixture_only", real_mac_dataset_present=False,
                  cpu_affinity_count=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                  failures=sum(bool(r["failure"]) for r in records),
                  abstentions=sum(bool(r["abstentions"]) for r in records), sample_records=records[:2])
    Path(args.out).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{STATUS}: synthetic decision {result['decision']}")


if __name__ == "__main__":
    main()
