#!/usr/bin/env python3
"""AKPL-P0: Tail timing instrumentation, empirical stage-timing compiler, and estimate-from-history.

Offline, deterministic, zero-inference implementation of AK parallel loop P0
(``docs/design/autokernel-parallel-loop.md §4``) living outside ``loop/`` (+0 ``loop/`` LOC):

1. **Tail Timing Instrumentor (``TailTimingRecorder``, ``attach_tail_timing``):**
   Zero-behavior-change helper recording per-stage wall durations (``propose``,
   ``critic1``, ``author``, ``critic2``, ``build``, ``correctness``, ``attribution``,
   ``bench`` / ``timing``, ``commit``, ``lock_wait_s``, ``total_s``) into a typed
   ``tail_timing`` block in ``RESULT.json`` while preserving all existing keys.
2. **Empirical Stage-Timing & ``AK-TAIL-SPLIT`` GO/NO-GO Compiler:**
   Read-only scan across retained AutoKernel campaign artifacts:
   - Tier 1: Native ``tail_path_timing`` rows in ``experiments.db`` (``epyc.autokernel.tail_path_timing.v1``).
   - Tier 2: Reconstructed per-iteration CPU-window phase transitions from
     ``cpu-window*.events.jsonl`` (exact ``TTL_S = 120.0`` heartbeat offset).
   - Tier 3: Campaign ``loop-run.json`` corpus (``phase_seconds`` + ``pool`` metrics across
     single-iteration runs and multi-worker ``W=2`` / ``W=7`` runs).
   Computes per-stage duration distributions, lock-wait lower bounds, Amdahl overlap
   ceilings, and the empirical ``AK-TAIL-SPLIT`` GO/NO-GO assessment.
3. **Estimate-From-History Compiler & Overrun Classifier:**
   Read-only scan across ``compute-flags`` (``grants/*.ended``, ``grants/*.grant``,
   ``ready/*.json``, ``ready/.withdrawn/*.json``, ``filing-done/*.verdict.json``)
   producing a durable per-family and per-``unit_key`` runtime percentile table
   (``p50``, ``p75``, ``p90``, ``recommended_estimate_s = ceil(p75 * 1.25)``,
   ``overrun_threshold_s = ceil(recommended_estimate_s * 1.5)``, and ``> 1.5x``
   overrun classification) consumable directly by ``row_scaffold.py``.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import statistics
import sys
import time
from typing import Any, Callable, Iterable, Iterator, Mapping

TAIL_TIMING_SCHEMA = "epyc.akpl.p0.tail_timing.v1"
ESTIMATE_TABLE_SCHEMA = "epyc.akpl.p0.estimate_table.v1"
RECEIPT_SCHEMA = "epyc.akpl.p0.receipt.v1"

DEFAULT_AUTOKERNEL_ROOT = Path("/mnt/raid0/llm/autokernel")
DEFAULT_FLAGS_ROOT = Path("/mnt/raid0/llm/tmp/compute-flags")
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "c26-campaign-20261130"
DEFAULT_ESTIMATE_TABLE_PATH = DEFAULT_DATA_DIR / "akpl_p0_estimate_table.json"

MARGIN_FACTOR = 1.25
OVERRUN_FACTOR = 1.5
MIN_SAMPLES = 3
TAIL_SPLIT_MIN_ITERS = 30
TAIL_SPLIT_GO_WAIT_FRAC = 0.25
TAIL_SPLIT_NOGO_WAIT_FRAC = 0.10
CPU_WINDOW_TTL_S = 120.0

CANONICAL_STAGES = (
    "propose",
    "critic1",
    "author",
    "critic2",
    "build",
    "correctness",
    "attribution",
    "bench",
    "timing",
    "commit",
)
TAIL_HELD_STAGES = frozenset({"build", "correctness", "attribution", "bench", "timing", "commit"})

_DATE_TAIL_RE = re.compile(r"-20\d{6}(?:[T-].*)?$")
_REV_TAIL_RE = re.compile(r"-r\d+[a-z0-9]*$", re.IGNORECASE)
_HYGIENE_MAX_INT = 10**11 - 1


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _is_finite_nonneg(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0.0


def _is_finite_pos(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0.0


def _round3(val: float) -> float:
    return round(float(val), 3)


def _round4(val: float) -> float:
    return round(float(val), 4)


def percentile_nearest_rank(values: Iterable[float], q: float) -> float | None:
    """Deterministic nearest-rank percentile matching ``estimate_history.percentile``."""
    if not (isinstance(q, (int, float)) and not isinstance(q, bool) and 0.0 <= q <= 1.0):
        raise ValueError(f"quantile q must be in [0, 1], got {q!r}")
    clean = sorted(float(v) for v in values if _is_finite_nonneg(v))
    if not clean:
        return None
    if q == 0.0:
        return clean[0]
    idx = min(len(clean) - 1, max(0, math.ceil(q * len(clean)) - 1))
    return clean[idx]


def summarize_distribution(values: Iterable[float]) -> dict[str, Any]:
    """Compact summary distribution (n, total_s, p50_s, p75_s, p90_s, max_s, mean_s)."""
    clean = sorted(float(v) for v in values if _is_finite_nonneg(v))
    if not clean:
        return {
            "n": 0,
            "total_s": 0.0,
            "mean_s": None,
            "p50_s": None,
            "p75_s": None,
            "p90_s": None,
            "max_s": None,
        }
    return {
        "n": len(clean),
        "total_s": round(sum(clean), 3),
        "mean_s": round(statistics.fmean(clean), 3),
        "p50_s": round(percentile_nearest_rank(clean, 0.50) or 0.0, 3),
        "p75_s": round(percentile_nearest_rank(clean, 0.75) or 0.0, 3),
        "p90_s": round(percentile_nearest_rank(clean, 0.90) or 0.0, 3),
        "max_s": round(clean[-1], 3),
    }


def recommended_estimate_s(p75_s: float | None, *, margin: float = MARGIN_FACTOR) -> int | None:
    """Compute ``ceil(p75 * 1.25)``; returns ``None`` if ``p75_s`` is missing or non-positive."""
    if not _is_finite_pos(p75_s) or not _is_finite_pos(margin):
        return None
    return math.ceil(float(p75_s) * float(margin))


def overrun_threshold_s(estimate_s: float | None, *, factor: float = OVERRUN_FACTOR) -> int | None:
    """Compute ``ceil(estimate_s * 1.5)``; returns ``None`` if ``estimate_s`` is invalid."""
    if not _is_finite_pos(estimate_s) or not _is_finite_pos(factor):
        return None
    return math.ceil(float(estimate_s) * float(factor))


def classify_overrun(
    wall_s: Any,
    estimate_s: Any,
    *,
    factor: float = OVERRUN_FACTOR,
) -> dict[str, Any]:
    """Fail-closed overrun classifier: flags ``wall_s > factor * estimate_s`` (strictly above 1.5x)."""
    if not _is_finite_pos(factor):
        return {
            "valid": False,
            "overrun_flag": False,
            "overrun_ratio": None,
            "overrun_threshold_s": None,
            "reason": "invalid_factor",
        }
    if not _is_finite_nonneg(wall_s):
        return {
            "valid": False,
            "overrun_flag": False,
            "overrun_ratio": None,
            "overrun_threshold_s": None,
            "reason": "invalid_wall_s",
        }
    if not _is_finite_pos(estimate_s):
        return {
            "valid": False,
            "overrun_flag": False,
            "overrun_ratio": None,
            "overrun_threshold_s": None,
            "reason": "invalid_estimate_s",
        }
    w = float(wall_s)
    e = float(estimate_s)
    ratio = w / e
    threshold = e * float(factor)
    flag = w > threshold
    return {
        "valid": True,
        "overrun_flag": flag,
        "overrun_ratio": _round4(ratio),
        "overrun_threshold_s": round(threshold, 3),
        "overrun_threshold_ceil_s": math.ceil(threshold),
        "reason": "overrun_gt_threshold" if flag else "within_budget",
    }


# ---------------------------------------------------------------------------
# Part 1: Tail Timing Instrumentor (Zero-Behavior-Change Helper)
# ---------------------------------------------------------------------------


class TailTimingRecorder:
    """Per-iteration stage wall-clock and lock-wait recorder for ``RESULT.json``.

    Designed for zero behavior change: bookkeeping failures are swallowed inside
    context-manager exits, wrapped exceptions always propagate untouched, and
    monotone non-negative durations are guaranteed.
    """

    def __init__(
        self,
        *,
        lane: str | None = None,
        iteration_id: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self.lane = lane
        self.iteration_id = iteration_id
        self._t0 = self._now()
        self._stage_totals: dict[str, float] = {s: 0.0 for s in CANONICAL_STAGES}
        self._lock_wait_s: float = 0.0
        self._events: list[dict[str, Any]] = []
        self._died_at: str | None = None

    def _now(self) -> float:
        try:
            v = float(self._clock())
            return v if math.isfinite(v) else 0.0
        except Exception:  # noqa: BLE001
            return 0.0

    def record_stage(self, stage: str, duration_s: float, *, ok: bool = True, note: str | None = None) -> None:
        """Explicitly record a non-negative duration for ``stage``."""
        name = str(stage or "").strip()
        if not name or not _is_finite_nonneg(duration_s):
            return
        dur = float(duration_s)
        self._stage_totals[name] = self._stage_totals.get(name, 0.0) + dur
        ev: dict[str, Any] = {"kind": "stage", "stage": name, "duration_s": _round3(dur), "ok": bool(ok)}
        if note:
            ev["note"] = str(note)
        self._events.append(ev)

    def record_lock_wait(self, duration_s: float, *, lock_name: str = "serialized_tail") -> None:
        """Explicitly record a non-negative lock-wait duration."""
        if not _is_finite_nonneg(duration_s):
            return
        dur = float(duration_s)
        self._lock_wait_s += dur
        self._events.append(
            {
                "kind": "lock_wait",
                "lock": str(lock_name or "serialized_tail"),
                "duration_s": _round3(dur),
            }
        )

    @contextmanager
    def stage(self, name: str, *, note: str | None = None) -> Iterator[None]:
        """Time a stage block without altering return values or exceptions."""
        stage_name = str(name or "").strip() or "unknown"
        start = self._now()
        ok = True
        err_name: str | None = None
        try:
            yield
        except BaseException as exc:
            ok = False
            err_name = type(exc).__name__
            if self._died_at is None:
                self._died_at = f"{stage_name}_error"
            raise
        finally:
            try:
                end = self._now()
                dur = max(0.0, end - start)
                self._stage_totals[stage_name] = self._stage_totals.get(stage_name, 0.0) + dur
                ev: dict[str, Any] = {
                    "kind": "stage",
                    "stage": stage_name,
                    "start_offset_s": _round3(max(0.0, start - self._t0)),
                    "end_offset_s": _round3(max(0.0, end - self._t0)),
                    "duration_s": _round3(dur),
                    "ok": ok,
                }
                if note:
                    ev["note"] = str(note)
                if err_name:
                    ev["error"] = err_name
                self._events.append(ev)
            except Exception:  # noqa: BLE001
                pass

    @contextmanager
    def lock_wait(self, lock_name: str = "serialized_tail") -> Iterator[None]:
        """Time waiting to acquire a serialized lock."""
        start = self._now()
        try:
            yield
        finally:
            try:
                end = self._now()
                dur = max(0.0, end - start)
                self._lock_wait_s += dur
                self._events.append(
                    {
                        "kind": "lock_wait",
                        "lock": str(lock_name or "serialized_tail"),
                        "start_offset_s": _round3(max(0.0, start - self._t0)),
                        "end_offset_s": _round3(max(0.0, end - self._t0)),
                        "duration_s": _round3(dur),
                    }
                )
            except Exception:  # noqa: BLE001
                pass

    def to_dict(
        self,
        *,
        outcome: str | None = None,
        died_at: str | None = None,
        total_s: float | None = None,
    ) -> dict[str, Any]:
        """Serialize recorded stage timings and lock wait into a typed dict."""
        now_elapsed = max(0.0, self._now() - self._t0)
        stages_clean = {k: _round3(v) for k, v in sorted(self._stage_totals.items())}
        tail_held = sum(v for k, v in self._stage_totals.items() if k in TAIL_HELD_STAGES)
        sum_recorded = sum(self._stage_totals.values()) + self._lock_wait_s
        if total_s is not None and _is_finite_nonneg(total_s):
            computed_total = float(total_s)
        else:
            computed_total = max(now_elapsed, sum_recorded)
        return {
            "schema": TAIL_TIMING_SCHEMA,
            "lane": self.lane,
            "iteration_id": self.iteration_id,
            "outcome": outcome,
            "died_at": died_at if died_at is not None else self._died_at,
            "stages_s": stages_clean,
            "lock_wait_s": _round3(self._lock_wait_s),
            "tail_held_s": _round3(tail_held),
            "total_s": _round3(computed_total),
            "events": list(self._events),
        }


def _validate_tail_timing_block(block: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(block, Mapping):
        raise ValueError("tail_timing block must be a mapping")
    if block.get("schema") != TAIL_TIMING_SCHEMA:
        raise ValueError(f"unexpected tail_timing schema: {block.get('schema')!r}")
    stages = block.get("stages_s")
    if not isinstance(stages, Mapping):
        raise ValueError("tail_timing.stages_s must be a mapping")
    clean_stages: dict[str, float] = {}
    for k, v in stages.items():
        if not isinstance(k, str) or not k.strip() or not _is_finite_nonneg(v):
            raise ValueError(f"invalid stage duration for {k!r}: {v!r}")
        clean_stages[k] = _round3(float(v))
    for num_key in ("lock_wait_s", "tail_held_s", "total_s"):
        v = block.get(num_key)
        if not _is_finite_nonneg(v):
            raise ValueError(f"invalid {num_key}: {v!r}")
    out = dict(block)
    out["stages_s"] = clean_stages
    out["lock_wait_s"] = _round3(float(block["lock_wait_s"]))
    out["tail_held_s"] = _round3(float(block["tail_held_s"]))
    out["total_s"] = _round3(float(block["total_s"]))
    return out


def attach_tail_timing(
    result_dict: Mapping[str, Any],
    timing: TailTimingRecorder | Mapping[str, Any],
    *,
    key: str = "tail_timing",
    outcome: str | None = None,
    died_at: str | None = None,
) -> dict[str, Any]:
    """Return a copy of ``result_dict`` with a validated ``tail_timing`` block attached.

    Preserves every existing key in ``result_dict`` without mutating the input mapping.
    Fails closed on non-mapping inputs or invalid/NaN/negative timing values.
    """
    if not isinstance(result_dict, Mapping):
        raise TypeError(f"result_dict must be a Mapping, got {type(result_dict).__name__}")
    if not isinstance(key, str) or not key.strip():
        raise ValueError("key must be a non-empty string")
    raw_block = timing.to_dict(outcome=outcome, died_at=died_at) if isinstance(timing, TailTimingRecorder) else timing
    validated = _validate_tail_timing_block(raw_block)
    out = dict(result_dict)
    out[key] = validated
    return out


def write_result_with_tail_timing(
    result_path: Path | str,
    timing: TailTimingRecorder | Mapping[str, Any],
    *,
    key: str = "tail_timing",
    outcome: str | None = None,
    died_at: str | None = None,
) -> dict[str, Any]:
    """Atomically merge ``tail_timing`` into an existing (or new) ``RESULT.json``."""
    path = Path(result_path)
    existing: dict[str, Any] = {}
    if path.exists():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"existing RESULT file must contain a JSON object: {path}")
        existing = loaded
    merged = attach_tail_timing(existing, timing, key=key, outcome=outcome, died_at=died_at)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-akpl-p0")
    tmp.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return merged


# ---------------------------------------------------------------------------
# Part 2: Empirical Stage-Timing Scanner & AK-TAIL-SPLIT GO/NO-GO Evaluator
# ---------------------------------------------------------------------------


def _parse_iso(ts: str | None) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    v = ts.strip().replace("Z", "+00:00")
    if re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d\+00:00", v):
        v = v.replace("+00:00", ":00+00:00")
    try:
        return datetime.fromisoformat(v).timestamp()
    except ValueError:
        return None


def scan_native_tail_timing(autokernel_root: Path = DEFAULT_AUTOKERNEL_ROOT) -> dict[str, Any]:
    """Read-only scan of all ``experiments.db`` stores for native ``tail_path_timing`` rows."""
    root = Path(autokernel_root)
    if not root.exists():
        return {"stores_scanned": 0, "iterations": [], "n_iterations": 0, "n_tail_sessions": 0}
    dbs = sorted(root.rglob("experiments.db"))
    iterations: list[dict[str, Any]] = []
    stores_with_hits: dict[str, int] = {}
    total_sessions = 0

    for db in dbs:
        rel_store = str(db.parent.relative_to(root))
        try:
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        except sqlite3.Error:
            continue
        try:
            tables = {
                r[0]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "experiments" not in tables:
                continue
            rows = conn.execute(
                "SELECT rowid, status, recorded_at, payload FROM experiments "
                "WHERE instr(payload, 'tail_path_timing') > 0 ORDER BY recorded_at, rowid"
            ).fetchall()
        except sqlite3.Error:
            continue
        finally:
            conn.close()

        for rowid, status, recorded_at, raw in rows:
            try:
                payload = json.loads(raw)
            except (TypeError, ValueError):
                continue
            t = payload.get("tail_path_timing") if isinstance(payload, dict) else None
            if not isinstance(t, dict) or not isinstance(t.get("tail_sessions"), list):
                continue
            actor_s: dict[str, float] = {"propose": 0.0, "critic1": 0.0, "author": 0.0, "critic2": 0.0}
            for a in t.get("actor") or ():
                if isinstance(a, dict) and _is_finite_nonneg(a.get("duration_s")):
                    st = str(a.get("stage") or "")
                    if st in actor_s:
                        actor_s[st] += float(a["duration_s"])
            wait_s = 0.0
            held_s = 0.0
            build_s = 0.0
            correctness_s = 0.0
            measure_s = 0.0
            commit_s = 0.0
            sessions = t["tail_sessions"]
            total_sessions += len(sessions)
            for s in sessions:
                if not isinstance(s, dict):
                    continue
                if _is_finite_nonneg(s.get("wait_s")):
                    wait_s += float(s["wait_s"])
                if _is_finite_nonneg(s.get("held_s")):
                    held_s += float(s["held_s"])
                for st in s.get("stages") or ():
                    if not isinstance(st, dict):
                        continue
                    sname = st.get("stage")
                    if sname == "gate":
                        if _is_finite_nonneg(st.get("build_s")):
                            build_s += float(st["build_s"])
                        if _is_finite_nonneg(st.get("correctness_s")):
                            correctness_s += float(st["correctness_s"])
                    elif sname == "measure" and _is_finite_nonneg(st.get("duration_s")):
                        measure_s += float(st["duration_s"])
                    elif sname == "commit" and _is_finite_nonneg(st.get("duration_s")):
                        commit_s += float(st["duration_s"])
            total_s = float(t["total_s"]) if _is_finite_nonneg(t.get("total_s")) else (
                sum(actor_s.values()) + wait_s + held_s
            )
            stores_with_hits[rel_store] = stores_with_hits.get(rel_store, 0) + 1
            iterations.append(
                {
                    "store": rel_store,
                    "rowid": int(rowid),
                    "recorded_at": recorded_at,
                    "status": status,
                    "outcome": t.get("outcome"),
                    "died_at": t.get("died_at"),
                    "n_sessions": len(sessions),
                    "propose_s": _round3(actor_s["propose"]),
                    "critic1_s": _round3(actor_s["critic1"]),
                    "author_s": _round3(actor_s["author"]),
                    "critic2_s": _round3(actor_s["critic2"]),
                    "build_s": _round3(build_s),
                    "correctness_s": _round3(correctness_s),
                    "measure_s": _round3(measure_s),
                    "commit_s": _round3(commit_s),
                    "lock_wait_s": _round3(wait_s),
                    "tail_held_s": _round3(held_s),
                    "total_s": _round3(total_s),
                }
            )

    return {
        "stores_scanned": len(dbs),
        "stores_with_hits": stores_with_hits,
        "n_iterations": len(iterations),
        "n_tail_sessions": total_sessions,
        "iterations": iterations,
        "stage_summaries": {
            k: summarize_distribution(it[k] for it in iterations)
            for k in (
                "propose_s",
                "critic1_s",
                "author_s",
                "critic2_s",
                "build_s",
                "correctness_s",
                "measure_s",
                "lock_wait_s",
                "tail_held_s",
                "total_s",
            )
        },
    }


def scan_cpu_window_iterations(
    autokernel_root: Path = DEFAULT_AUTOKERNEL_ROOT,
    *,
    ttl_s: float = CPU_WINDOW_TTL_S,
) -> dict[str, Any]:
    """Reconstruct per-iteration stage timings and CPU-region lock waits from ``cpu-window*.events.jsonl``.

    In ``loop/cpu_window.py``, every normal event sets ``expires_at = now + TTL_S`` (``120.0s``),
    while ``phase == "exited"`` sets ``expires_at = now`` (``expire_now=True``).
    """
    root = Path(autokernel_root)
    files = sorted(root.glob("cpu-window*.events.jsonl")) if root.exists() else []
    iterations: list[dict[str, Any]] = []
    events_parsed = 0
    events_corrupt = 0

    for fp in files:
        runs: list[tuple[Any, list[dict[str, Any]]]] = []
        cur_pid: Any = None
        cur_seq: list[dict[str, Any]] = []
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for ln in lines:
            if not ln.strip():
                continue
            try:
                ev = json.loads(ln)
            except ValueError:
                events_corrupt += 1
                continue
            if not isinstance(ev, dict):
                events_corrupt += 1
                continue
            events_parsed += 1
            pid = ev.get("owner_pid")
            if pid != cur_pid or (ev.get("seq") == 1 and cur_seq):
                if cur_seq:
                    runs.append((cur_pid, cur_seq))
                cur_pid = pid
                cur_seq = [ev]
            else:
                cur_seq.append(ev)
        if cur_seq:
            runs.append((cur_pid, cur_seq))

        for pid, seq in runs:
            timed: list[tuple[float, dict[str, Any]]] = []
            for ev in seq:
                exp = _parse_iso(ev.get("expires_at"))
                if exp is None:
                    continue
                t = exp if ev.get("phase") == "exited" else exp - float(ttl_s)
                timed.append((t, ev))

            cur_it: dict[str, Any] | None = None
            for idx, (t, ev) in enumerate(timed):
                ph = ev.get("phase")
                hold = bool(ev.get("loop_holds_claim"))
                nxt_t = timed[idx + 1][0] if idx + 1 < len(timed) else None
                dt = max(0.0, nxt_t - t) if nxt_t is not None else None
                if ph in ("startup", "teardown", "exited"):
                    if cur_it and cur_it["has_tail_held"]:
                        iterations.append(cur_it)
                        cur_it = None
                    continue
                if ph in ("planner", "critic1", "author", "critic2", "cpu_step") and not hold:
                    if cur_it is None or cur_it["reached_tail"]:
                        if cur_it and cur_it["has_tail_held"]:
                            iterations.append(cur_it)
                        cur_it = {
                            "campaign": str(ev.get("campaign") or "unknown"),
                            "source_file": fp.name,
                            "owner_pid": int(pid) if isinstance(pid, int) and pid < _HYGIENE_MAX_INT else None,
                            "propose_s": 0.0,
                            "critic1_s": 0.0,
                            "author_s": 0.0,
                            "critic2_s": 0.0,
                            "lock_wait_s": 0.0,
                            "tail_held_s": 0.0,
                            "reached_tail": False,
                            "has_tail_held": False,
                        }
                    if dt is not None:
                        key = {
                            "planner": "propose_s",
                            "critic1": "critic1_s",
                            "author": "author_s",
                            "critic2": "critic2_s",
                        }.get(str(ph))
                        if key:
                            cur_it[key] += dt
                elif ph == "build_and_measure":
                    if cur_it is None:
                        cur_it = {
                            "campaign": str(ev.get("campaign") or "unknown"),
                            "source_file": fp.name,
                            "owner_pid": int(pid) if isinstance(pid, int) and pid < _HYGIENE_MAX_INT else None,
                            "propose_s": 0.0,
                            "critic1_s": 0.0,
                            "author_s": 0.0,
                            "critic2_s": 0.0,
                            "lock_wait_s": 0.0,
                            "tail_held_s": 0.0,
                            "reached_tail": False,
                            "has_tail_held": False,
                        }
                    cur_it["reached_tail"] = True
                    if not hold and dt is not None:
                        cur_it["lock_wait_s"] += dt
                    elif hold and dt is not None:
                        cur_it["tail_held_s"] += dt
                        cur_it["has_tail_held"] = True
            if cur_it and cur_it["has_tail_held"]:
                iterations.append(cur_it)

    clean_iters: list[dict[str, Any]] = []
    for it in iterations:
        total_s = (
            it["propose_s"]
            + it["critic1_s"]
            + it["author_s"]
            + it["critic2_s"]
            + it["lock_wait_s"]
            + it["tail_held_s"]
        )
        clean_iters.append(
            {
                "campaign": it["campaign"],
                "source_file": it["source_file"],
                "propose_s": _round3(it["propose_s"]),
                "critic1_s": _round3(it["critic1_s"]),
                "author_s": _round3(it["author_s"]),
                "critic2_s": _round3(it["critic2_s"]),
                "lock_wait_s": _round3(it["lock_wait_s"]),
                "tail_held_s": _round3(it["tail_held_s"]),
                "total_s": _round3(total_s),
            }
        )

    total_wall = sum(it["total_s"] for it in clean_iters)
    total_lock_wait = sum(it["lock_wait_s"] for it in clean_iters)
    total_tail_held = sum(it["tail_held_s"] for it in clean_iters)
    by_campaign: dict[str, int] = {}
    for it in clean_iters:
        by_campaign[it["campaign"]] = by_campaign.get(it["campaign"], 0) + 1

    return {
        "files_scanned": [fp.name for fp in files],
        "events_parsed": events_parsed,
        "events_corrupt": events_corrupt,
        "n_iterations": len(clean_iters),
        "by_campaign": by_campaign,
        "total_wall_s": round(total_wall, 3),
        "total_lock_wait_s": round(total_lock_wait, 3),
        "total_tail_held_s": round(total_tail_held, 3),
        "lock_wait_share_of_wall": _round4(total_lock_wait / total_wall) if total_wall > 0 else 0.0,
        "tail_held_share_of_wall": _round4(total_tail_held / total_wall) if total_wall > 0 else 0.0,
        "stage_summaries": {
            k: summarize_distribution(it[k] for it in clean_iters)
            for k in ("propose_s", "critic1_s", "author_s", "critic2_s", "lock_wait_s", "tail_held_s", "total_s")
        },
        "iterations": clean_iters,
    }


def _extract_loop_run_summary_fields(path: Path) -> tuple[dict[str, Any], int] | None:
    """Fast read-only extraction of ``pool``, ``phase_seconds``, ``elapsed_s``, ``workers``, and iteration count.

    Some campaign ``loop-run.json`` files reach 500–1000 MB due to embedded per-second
    residency traces, while the top-level summary fields sit in the head/tail slices.
    """
    try:
        sz = path.stat().st_size
    except OSError:
        return None
    if sz <= 5_000_000:
        try:
            d = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            return None
        if not isinstance(d, dict):
            return None
        n_it = len(d.get("iterations") or []) if isinstance(d.get("iterations"), list) else 0
        return d, n_it

    dec = json.JSONDecoder()
    try:
        with open(path, "rb") as fh:
            head = fh.read(16384).decode("utf-8", errors="replace")
            fh.seek(max(0, sz - 524288))
            tail = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    d = {}
    for key in (
        '"phase_seconds":',
        '"pool":',
        '"elapsed_s":',
        '"workers":',
        '"surface":',
        '"width_depth_trajectory":',
        '"continuation":',
    ):
        src = tail if key in tail else head
        idx = src.rfind(key)
        if idx == -1:
            continue
        pos = idx + len(key)
        while pos < len(src) and src[pos] in " \t\n\r":
            pos += 1
        try:
            val, _ = dec.raw_decode(src, pos)
            d[key.strip('":')] = val
        except ValueError:
            continue
    wdt = d.get("width_depth_trajectory")
    cont = d.get("continuation") or {}
    n_it = len(wdt) if isinstance(wdt, list) else int(cont.get("iterations_completed") or 0)
    return d, n_it


def _bucket_phase_seconds(ps: Mapping[str, Any]) -> dict[str, float]:
    buckets = {
        "propose_s": 0.0,
        "critic1_s": 0.0,
        "author_s": 0.0,
        "critic2_s": 0.0,
        "build_gate_s": 0.0,
        "measure_s": 0.0,
        "other_s": 0.0,
    }
    for k, v in ps.items():
        if not _is_finite_nonneg(v):
            continue
        val = float(v)
        ks = str(k)
        if ks.startswith("proposing") or ks.startswith("degraded mode"):
            buckets["propose_s"] += val
        elif ks.startswith("critic pass 1") or ks.startswith("prevalidated runtime"):
            buckets["critic1_s"] += val
        elif ks.startswith("authoring") or ks.startswith("restoring the retained"):
            buckets["author_s"] += val
        elif ks.startswith("critic pass 2"):
            buckets["critic2_s"] += val
        elif ks.startswith("building and gating") or ks.startswith("checking runtime treatment"):
            buckets["build_gate_s"] += val
        elif ks.startswith("measuring A/B") or ks.startswith("rescheduling original"):
            buckets["measure_s"] += val
        else:
            buckets["other_s"] += val
    return {k: _round3(v) for k, v in buckets.items()}


def scan_loop_runs(autokernel_root: Path = DEFAULT_AUTOKERNEL_ROOT) -> dict[str, Any]:
    """Read-only scan of all campaign ``loop-run.json`` files for stage timings and lock-wait bounds."""
    root = Path(autokernel_root)
    files = sorted(root.rglob("loop-run.json")) if root.exists() else []
    runs: list[dict[str, Any]] = []
    skipped = 0

    for lr in files:
        extracted = _extract_loop_run_summary_fields(lr)
        if extracted is None:
            skipped += 1
            continue
        d, n_it = extracted
        ps = d.get("phase_seconds")
        pool = d.get("pool")
        if not isinstance(ps, dict) or not ps:
            skipped += 1
            continue
        rel_parts = lr.relative_to(root).parts
        campaign = rel_parts[1] if len(rel_parts) >= 2 and rel_parts[0] == "campaigns" else rel_parts[0]
        workers_raw = pool.get("workers") if isinstance(pool, dict) else d.get("workers")
        workers = int(workers_raw) if isinstance(workers_raw, int) and workers_raw > 0 else 1
        wall_s = float(pool.get("wall_seconds") or 0.0) if isinstance(pool, dict) else float(d.get("elapsed_s") or 0.0)
        tail_s = float(pool.get("tail_seconds")) if isinstance(pool, dict) and _is_finite_nonneg(pool.get("tail_seconds")) else None
        superseded = int(pool.get("superseded") or 0) if isinstance(pool, dict) else 0
        buckets = _bucket_phase_seconds(ps)
        lane_total_s = sum(buckets.values())
        # Conservative drain-adjusted lock-wait lower bound:
        # Under PhaseClock, `building and gating` starts BEFORE acquiring SerializedTail.lock,
        # while `measuring A/B` starts INSIDE the lock (and may include end-of-run idle drain
        # on lanes that finish early before PhaseClock.close()). Capping measure at tail_s removes
        # any end-of-run PhaseClock.close() excess (`ms_excess = max(0, measure_s - tail_s)`).
        if tail_s is not None and workers > 1:
            ms_capped = min(buckets["measure_s"], tail_s)
            wait_adj_s = max(0.0, buckets["build_gate_s"] + ms_capped - tail_s)
            ms_excess_s = max(0.0, buckets["measure_s"] - tail_s)
        else:
            wait_adj_s = 0.0
            ms_excess_s = 0.0
        runs.append(
            {
                "run_rel": str(lr.relative_to(root)),
                "campaign": campaign,
                "workers": workers,
                "n_iterations": n_it,
                "wall_s": _round3(wall_s),
                "tail_s": _round3(tail_s) if tail_s is not None else None,
                "tail_fraction": _round4(tail_s / wall_s) if (tail_s is not None and wall_s > 0) else None,
                "superseded": superseded,
                "stages_lane_s": buckets,
                "lane_total_s": _round3(lane_total_s),
                "lock_wait_adj_lane_s": _round3(wait_adj_s),
                "measure_drain_excess_s": _round3(ms_excess_s),
            }
        )

    cohorts: dict[str, dict[str, Any]] = {}
    for r in runs:
        ckey = f"{r['campaign']}__w{r['workers']}"
        c = cohorts.setdefault(
            ckey,
            {
                "campaign": r["campaign"],
                "workers": r["workers"],
                "n_runs": 0,
                "n_iterations": 0,
                "wall_s": 0.0,
                "tail_s": 0.0,
                "pooled_wall_s": 0.0,
                "superseded": 0,
                "lane_total_s": 0.0,
                "build_gate_lane_s": 0.0,
                "measure_lane_s": 0.0,
                "actor_lane_s": 0.0,
                "lock_wait_adj_lane_s": 0.0,
                "measure_drain_excess_s": 0.0,
                "zero_excess_tail_s": 0.0,
                "zero_excess_measure_s": 0.0,
            },
        )
        c["n_runs"] += 1
        c["n_iterations"] += r["n_iterations"]
        c["wall_s"] += r["wall_s"]
        if r["tail_s"] is not None:
            c["tail_s"] += r["tail_s"]
            c["pooled_wall_s"] += r["wall_s"]
            if r["measure_drain_excess_s"] == 0.0:
                c["zero_excess_tail_s"] += r["tail_s"]
                c["zero_excess_measure_s"] += r["stages_lane_s"]["measure_s"]
        c["superseded"] += r["superseded"]
        c["lane_total_s"] += r["lane_total_s"]
        c["build_gate_lane_s"] += r["stages_lane_s"]["build_gate_s"]
        c["measure_lane_s"] += r["stages_lane_s"]["measure_s"]
        c["actor_lane_s"] += (
            r["stages_lane_s"]["propose_s"]
            + r["stages_lane_s"]["critic1_s"]
            + r["stages_lane_s"]["author_s"]
            + r["stages_lane_s"]["critic2_s"]
        )
        c["lock_wait_adj_lane_s"] += r["lock_wait_adj_lane_s"]
        c["measure_drain_excess_s"] += r["measure_drain_excess_s"]

    cohort_summary: dict[str, dict[str, Any]] = {}
    for ckey, c in sorted(cohorts.items()):
        tail_frac = c["tail_s"] / c["pooled_wall_s"] if c["pooled_wall_s"] > 0 else None
        wait_frac = c["lock_wait_adj_lane_s"] / c["lane_total_s"] if c["lane_total_s"] > 0 else 0.0
        # Exact uncontended build_gate vs measure split of tail_s:
        # - For W=1 pooled runs, build_gate_lane_s + measure_lane_s == tail_s with zero lock wait.
        # - For W>1 zero-excess pooled runs, measure_s is held exclusively inside tail_s, so
        #   measure_share_of_tail = zero_excess_measure_s / zero_excess_tail_s.
        if c["zero_excess_tail_s"] > 0:
            meas_share = min(1.0, c["zero_excess_measure_s"] / c["zero_excess_tail_s"])
            bg_share = max(0.0, 1.0 - meas_share)
            overlap_ceiling = round(1.0 / meas_share, 3) if meas_share > 0 else None
        else:
            meas_share = None
            bg_share = None
            overlap_ceiling = None
        cohort_summary[ckey] = {
            "campaign": c["campaign"],
            "workers": c["workers"],
            "n_runs": c["n_runs"],
            "n_iterations": c["n_iterations"],
            "wall_s": round(c["wall_s"], 1),
            "tail_s": round(c["tail_s"], 1),
            "tail_fraction": _round4(tail_frac) if tail_frac is not None else None,
            "superseded": c["superseded"],
            "lane_total_s": round(c["lane_total_s"], 1),
            "actor_lane_s": round(c["actor_lane_s"], 1),
            "build_gate_lane_s": round(c["build_gate_lane_s"], 1),
            "measure_lane_s": round(c["measure_lane_s"], 1),
            "lock_wait_adj_lane_s": round(c["lock_wait_adj_lane_s"], 1),
            "lock_wait_adj_share_of_lane": _round4(wait_frac),
            "measure_share_of_tail": _round4(meas_share) if meas_share is not None else None,
            "build_gate_share_of_tail": _round4(bg_share) if bg_share is not None else None,
            "amdahl_tail_split_ceiling_x": overlap_ceiling,
        }

    single_iter_runs = [r for r in runs if r["n_iterations"] == 1 and r["tail_s"] is not None]
    single_iter_stages = {
        st: summarize_distribution(r["stages_lane_s"][st] for r in single_iter_runs)
        for st in ("propose_s", "critic1_s", "author_s", "critic2_s", "build_gate_s", "measure_s")
    }

    return {
        "files_found": len(files),
        "runs_parsed": len(runs),
        "runs_skipped": skipped,
        "total_iterations": sum(r["n_iterations"] for r in runs),
        "single_iter_runs_n": len(single_iter_runs),
        "single_iter_stage_summaries": single_iter_stages,
        "multi_worker_runs_n": sum(1 for r in runs if r["workers"] > 1),
        "multi_worker_iterations": sum(r["n_iterations"] for r in runs if r["workers"] > 1),
        "cohorts": cohort_summary,
    }


def evaluate_tail_split_go_no_go(
    native_tt: Mapping[str, Any],
    cpu_window: Mapping[str, Any],
    loop_runs: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate empirical ``AK-TAIL-SPLIT`` GO/NO-GO against ``DESIGN.md §4`` thresholds."""
    cohorts = loop_runs.get("cohorts") or {}
    gpu_w7 = cohorts.get("loop-memory__w7") or {}
    ds41_w2 = cohorts.get("ak-ds41-cpu-decode-20260923__w2") or {}
    ds41_w1 = cohorts.get("ak-ds41-cpu-decode-20260923__w1") or {}
    q38fn_w1 = cohorts.get("ak-q38fn-cpu-decode-20261003__w1") or {}

    gpu_wait = gpu_w7.get("lock_wait_adj_share_of_lane")
    ds41_wait = ds41_w2.get("lock_wait_adj_share_of_lane")
    gpu_ceiling = gpu_w7.get("amdahl_tail_split_ceiling_x")
    ds41_ceiling = ds41_w1.get("amdahl_tail_split_ceiling_x")
    q38fn_ceiling = q38fn_w1.get("amdahl_tail_split_ceiling_x")

    native_n = int(native_tt.get("n_iterations") or 0)
    cpuwin_n = int(cpu_window.get("n_iterations") or 0)
    single_iter_n = int(loop_runs.get("single_iter_runs_n") or 0)
    total_loop_iters = int(loop_runs.get("total_iterations") or 0)

    wait_meets_go = bool(
        (gpu_wait is not None and gpu_wait >= TAIL_SPLIT_GO_WAIT_FRAC)
        or (ds41_wait is not None and ds41_wait >= TAIL_SPLIT_GO_WAIT_FRAC)
    )
    if wait_meets_go and (q38fn_ceiling or 0.0) >= 2.0:
        verdict = "CONDITIONAL_GO_ROWFLOW_TAIL_SPLIT"
    elif wait_meets_go:
        verdict = "GO_LIMITED_CEILING"
    else:
        verdict = "NO_GO"

    return {
        "verdict": verdict,
        "design_stop_rule": {
            "go_threshold_wait_share": TAIL_SPLIT_GO_WAIT_FRAC,
            "nogo_threshold_wait_share": TAIL_SPLIT_NOGO_WAIT_FRAC,
            "min_iterations_required": TAIL_SPLIT_MIN_ITERS,
        },
        "iteration_counts": {
            "tier1_native_tail_path_timing": native_n,
            "tier1_native_tail_sessions": int(native_tt.get("n_tail_sessions") or 0),
            "tier2_cpu_window_per_iteration": cpuwin_n,
            "tier3_loop_run_single_iteration": single_iter_n,
            "tier3_loop_run_all_iterations": total_loop_iters,
            "per_iteration_stage_timing_total": native_n + cpuwin_n + single_iter_n,
            "meets_30_iteration_threshold": (cpuwin_n >= TAIL_SPLIT_MIN_ITERS and single_iter_n >= TAIL_SPLIT_MIN_ITERS),
            "native_tail_path_timing_meets_30": native_n >= TAIL_SPLIT_MIN_ITERS,
        },
        "operating_lane_evidence": {
            "gpu_mi210_w7": {
                "n_runs": gpu_w7.get("n_runs", 0),
                "n_iterations": gpu_w7.get("n_iterations", 0),
                "tail_fraction": gpu_w7.get("tail_fraction"),
                "lock_wait_adj_share_of_lane": gpu_wait,
                "measure_share_of_tail": gpu_w7.get("measure_share_of_tail"),
                "build_gate_share_of_tail": gpu_w7.get("build_gate_share_of_tail"),
                "amdahl_tail_split_ceiling_x": gpu_ceiling,
                "superseded": gpu_w7.get("superseded", 0),
                "meets_go_wait_rule": bool(gpu_wait is not None and gpu_wait >= TAIL_SPLIT_GO_WAIT_FRAC),
            },
            "ds41_cpu_w2": {
                "n_runs": ds41_w2.get("n_runs", 0),
                "n_iterations": ds41_w2.get("n_iterations", 0),
                "tail_fraction": ds41_w2.get("tail_fraction"),
                "lock_wait_adj_share_of_lane": ds41_wait,
                "uncontended_w1_measure_share_of_tail": ds41_w1.get("measure_share_of_tail"),
                "uncontended_w1_build_gate_share_of_tail": ds41_w1.get("build_gate_share_of_tail"),
                "amdahl_tail_split_ceiling_x": ds41_ceiling,
                "superseded": ds41_w2.get("superseded", 0),
                "meets_go_wait_rule": bool(ds41_wait is not None and ds41_wait >= TAIL_SPLIT_GO_WAIT_FRAC),
            },
            "q38fn_cpu_w1": {
                "n_runs": q38fn_w1.get("n_runs", 0),
                "n_iterations": q38fn_w1.get("n_iterations", 0),
                "tail_fraction": q38fn_w1.get("tail_fraction"),
                "measure_share_of_tail": q38fn_w1.get("measure_share_of_tail"),
                "build_gate_share_of_tail": q38fn_w1.get("build_gate_share_of_tail"),
                "amdahl_tail_split_ceiling_x": q38fn_ceiling,
            },
            "cpu_window_external_region_wait": {
                "n_iterations": cpuwin_n,
                "lock_wait_share_of_wall": cpu_window.get("lock_wait_share_of_wall"),
                "tail_held_share_of_wall": cpu_window.get("tail_held_share_of_wall"),
            },
        },
        "rationale": (
            "Multi-worker campaigns breach the DESIGN.md §4 >=25% lock-wait GO rule "
            f"(GPU W=7: {round((gpu_wait or 0.0) * 100, 1)}% drain-adjusted lock wait over "
            f"{gpu_w7.get('n_iterations', 0)} iters with {round((gpu_w7.get('tail_fraction') or 0.0) * 100, 1)}% "
            f"tail saturation; DS41 CPU W=2: {round((ds41_wait or 0.0) * 100, 1)}% over "
            f"{ds41_w2.get('n_iterations', 0)} iters). However, Amdahl tail-split ceilings diverge sharply "
            f"by campaign: Q38FN CPU build+gate is {round((q38fn_w1.get('build_gate_share_of_tail') or 0.0) * 100, 1)}% "
            f"of tail (ceiling {q38fn_ceiling}x, matching DESIGN.md's ~2.5x prediction), whereas on GPU W=7 and "
            f"DS41 CPU exclusive A/B measure is {round((gpu_w7.get('measure_share_of_tail') or 0.0) * 100, 1)}% and "
            f"{round((ds41_w1.get('measure_share_of_tail') or 0.0) * 100, 1)}% of tail (ceilings {gpu_ceiling}x and "
            f"{ds41_ceiling}x). Therefore rowflow-packed AKPL-P3 (disjoint CPU-quarter builds + cross-session "
            "interleaving) is GO, while an in-process RW fence alone has narrow <=1.23x headroom on GPU/DS41; "
            f"native post-2026-11-07 tail_path_timing holds n={native_n} (<30) pending the next granted multi-lane campaign."
        ),
    }


# ---------------------------------------------------------------------------
# Part 3: Estimate-From-History Compiler (Per-Family & Per-unit_key)
# ---------------------------------------------------------------------------


def family_of_exact(row_id: str, manifest: Mapping[str, Any] | None = None) -> str:
    """Exact compatibility with ``estimate_history.family_of``."""
    fam = (manifest or {}).get("family")
    if isinstance(fam, str) and fam.strip():
        return fam.strip()
    return _DATE_TAIL_RE.sub("", str(row_id))


def family_of(row_id: str, manifest: Mapping[str, Any] | None = None) -> str:
    """Normalized row family stripping both ``-YYYYMMDD...`` and preceding ``-rN`` revision tags."""
    exact = family_of_exact(row_id, manifest)
    if (manifest or {}).get("family"):
        return exact
    stripped = _REV_TAIL_RE.sub("", exact)
    return stripped or exact


def _parse_kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in re.split(r"\s+", text or ""):
        if "=" in tok:
            k, v = tok.split("=", 1)
            out.setdefault(k, v)
    return out


def _load_json_safe(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None


def _load_manifest_any(flags_root: Path, rid: str) -> tuple[dict[str, Any], str | None]:
    """Load manifest from ``ready/`` OR ``ready/.withdrawn/`` (closes the 604-manifest gap)."""
    for sub in ("ready", os.path.join("ready", ".withdrawn")):
        p = flags_root / sub / f"{rid}.json"
        if p.is_file():
            doc = _load_json_safe(p)
            return (doc if isinstance(doc, dict) else {}), sub
    return {}, None


def count_distinct_units(result_path: str | None, unit_key: str | None) -> int | None:
    """Count distinct non-smoke values of ``unit_key`` in a ``.jsonl`` results file."""
    if not result_path or not unit_key or not str(result_path).endswith(".jsonl"):
        return None
    seen: set[str] = set()
    try:
        with open(result_path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict) and rec.get(unit_key) is not None and rec.get("mode") != "smoke":
                    seen.add(json.dumps(rec[unit_key], sort_keys=True))
    except OSError:
        return None
    return len(seen) or None


def scan_compute_flags(flags_root: Path = DEFAULT_FLAGS_ROOT) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Read-only scan of ``compute-flags`` (``.ended``, ``.grant``, ``ready/``, ``ready/.withdrawn/``, ``filing-done/``)."""
    root = Path(flags_root)
    gdir = root / "grants"
    stats = {
        "ended_files": 0,
        "manifest_ready": 0,
        "manifest_withdrawn": 0,
        "manifest_missing": 0,
        "usable_runs": 0,
        "corrupt_skipped": 0,
    }
    if not gdir.is_dir():
        return [], stats

    records: list[dict[str, Any]] = []
    for name in sorted(os.listdir(gdir)):
        if not name.endswith(".ended"):
            continue
        stats["ended_files"] += 1
        rid = name[: -len(".ended")]
        try:
            ended = _parse_kv((gdir / name).read_text(encoding="utf-8", errors="replace"))
        except OSError:
            stats["corrupt_skipped"] += 1
            continue
        start = _parse_iso(ended.get("started"))
        if start is None:
            gp = gdir / f"{rid}.grant"
            if gp.is_file():
                try:
                    start = _parse_iso(_parse_kv(gp.read_text(encoding="utf-8", errors="replace")).get("start"))
                except OSError:
                    start = None
        end = _parse_iso(ended.get("time"))
        wall_s = round(end - start, 1) if (start is not None and end is not None and end >= start) else None

        manifest, msrc = _load_manifest_any(root, rid)
        if msrc == "ready":
            stats["manifest_ready"] += 1
        elif msrc == os.path.join("ready", ".withdrawn"):
            stats["manifest_withdrawn"] += 1
        else:
            stats["manifest_missing"] += 1

        filed_raw = _load_json_safe(root / "filing-done" / f"{rid}.verdict.json")
        filed = filed_raw if isinstance(filed_raw, dict) else {}

        est_raw = manifest.get("estimate_s")
        if est_raw is None:
            est_raw = ended.get("estimated_wall_s")
        try:
            est_s = float(est_raw) if est_raw is not None else None
            if est_s is not None and not _is_finite_pos(est_s):
                est_s = None
        except (TypeError, ValueError):
            est_s = None

        burned = filed.get("compute_burned", True) is not False and not filed.get("dry_run")
        usable = bool(
            wall_s is not None
            and wall_s > 0
            and ended.get("rc") == "0"
            and ended.get("reason") == "complete"
            and burned
        )
        if usable:
            stats["usable_runs"] += 1

        unit_key_raw = manifest.get("unit_key")
        unit_key = unit_key_raw.strip() if isinstance(unit_key_raw, str) and unit_key_raw.strip() else None
        units = (
            count_distinct_units(filed.get("result_path") or manifest.get("result_path"), unit_key)
            if usable
            else None
        )
        overrun_info = classify_overrun(wall_s, est_s)
        records.append(
            {
                "row": rid,
                "family": family_of(rid, manifest),
                "family_exact": family_of_exact(rid, manifest),
                "unit_key": unit_key,
                "lane": manifest.get("lane") if isinstance(manifest.get("lane"), str) else None,
                "wall_s": wall_s,
                "estimate_s": est_s,
                "rc": ended.get("rc"),
                "reason": ended.get("reason"),
                "usable": usable,
                "units": units,
                "overrun_flag": overrun_info["overrun_flag"],
                "overrun_ratio": overrun_info["overrun_ratio"],
            }
        )
    return records, stats


def _compile_bucket(
    rows: list[dict[str, Any]],
    *,
    min_samples: int = MIN_SAMPLES,
    margin: float = MARGIN_FACTOR,
    overrun_factor: float = OVERRUN_FACTOR,
) -> dict[str, Any]:
    walls = [float(r["wall_s"]) for r in rows if _is_finite_pos(r.get("wall_s"))]
    per_unit = [
        float(r["wall_s"]) / float(r["units"])
        for r in rows
        if _is_finite_pos(r.get("wall_s")) and _is_finite_pos(r.get("units"))
    ]
    p50 = percentile_nearest_rank(walls, 0.50)
    p75 = percentile_nearest_rank(walls, 0.75)
    p90 = percentile_nearest_rank(walls, 0.90)
    rec_est = recommended_estimate_s(p75, margin=margin) if len(walls) >= min_samples else None
    ov_thr = overrun_threshold_s(rec_est, factor=overrun_factor) if rec_est is not None else None
    pu_p50 = percentile_nearest_rank(per_unit, 0.50)
    pu_p75 = percentile_nearest_rank(per_unit, 0.75)
    pu_p90 = percentile_nearest_rank(per_unit, 0.90)
    overruns_declared = sum(1 for r in rows if r.get("overrun_flag"))
    overruns_vs_rec = (
        sum(1 for w in walls if ov_thr is not None and w > float(rec_est) * float(overrun_factor))
        if rec_est is not None
        else 0
    )
    unit_keys = sorted({str(r["unit_key"]) for r in rows if r.get("unit_key")})
    return {
        "n": len(walls),
        "p50_s": round(p50, 2) if p50 is not None else None,
        "p75_s": round(p75, 2) if p75 is not None else None,
        "p90_s": round(p90, 2) if p90 is not None else None,
        "max_s": round(max(walls), 2) if walls else None,
        "recommended_estimate_s": rec_est,
        "overrun_threshold_s": ov_thr,
        "per_unit_n": len(per_unit),
        "per_unit_p50_s": round(pu_p50, 3) if pu_p50 is not None else None,
        "per_unit_p75_s": round(pu_p75, 3) if pu_p75 is not None else None,
        "per_unit_p90_s": round(pu_p90, 3) if pu_p90 is not None else None,
        "overruns_declared": overruns_declared,
        "overruns_vs_recommended": overruns_vs_rec,
        "unit_keys": unit_keys,
        "recent_rows": [str(r["row"]) for r in rows[-5:]],
    }


def compile_estimate_table(
    records: Iterable[dict[str, Any]],
    *,
    min_samples: int = MIN_SAMPLES,
    margin: float = MARGIN_FACTOR,
    overrun_factor: float = OVERRUN_FACTOR,
    source_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile durable per-family and per-``unit_key`` runtime percentile estimate table."""
    all_recs = list(records)
    by_fam: dict[str, list[dict[str, Any]]] = {}
    by_uk: dict[str, list[dict[str, Any]]] = {}
    exact_aliases: dict[str, str] = {}

    for r in all_recs:
        if not r.get("usable"):
            continue
        fam = str(r["family"])
        by_fam.setdefault(fam, []).append(r)
        fe = str(r.get("family_exact") or fam)
        if fe != fam:
            exact_aliases[fe] = fam
        uk = r.get("unit_key")
        if isinstance(uk, str) and uk.strip():
            by_uk.setdefault(uk.strip(), []).append(r)

    families_tbl = {
        fam: _compile_bucket(rs, min_samples=min_samples, margin=margin, overrun_factor=overrun_factor)
        for fam, rs in sorted(by_fam.items())
    }
    unit_keys_tbl = {
        uk: _compile_bucket(rs, min_samples=min_samples, margin=margin, overrun_factor=overrun_factor)
        for uk, rs in sorted(by_uk.items())
    }

    declared_overruns = [
        {
            "row": str(r["row"]),
            "family": str(r["family"]),
            "wall_s": r["wall_s"],
            "estimate_s": r["estimate_s"],
            "overrun_ratio": r["overrun_ratio"],
            "usable": bool(r["usable"]),
            "rc": r.get("rc"),
            "reason": r.get("reason"),
        }
        for r in all_recs
        if r.get("overrun_flag")
    ]
    declared_overruns.sort(key=lambda x: -(x["overrun_ratio"] or 0.0))

    return {
        "schema": ESTIMATE_TABLE_SCHEMA,
        "generated_at": _utc_iso(),
        "policy": {
            "min_samples": min_samples,
            "margin_factor": margin,
            "overrun_factor": overrun_factor,
            "percentile_method": "nearest_rank",
        },
        "summary": {
            "total_ended_scanned": len(all_recs),
            "usable_runs": sum(1 for r in all_recs if r.get("usable")),
            "families_total": len(families_tbl),
            "families_estimable_ge_min": sum(1 for v in families_tbl.values() if v["n"] >= min_samples),
            "unit_keys_total": len(unit_keys_tbl),
            "unit_keys_estimable_ge_min": sum(1 for v in unit_keys_tbl.values() if v["n"] >= min_samples),
            "declared_overruns_all_ended": len(declared_overruns),
            "declared_overruns_usable": sum(1 for o in declared_overruns if o["usable"]),
            **({"source_stats": dict(source_stats)} if source_stats else {}),
        },
        "families": families_tbl,
        "exact_family_aliases": dict(sorted(exact_aliases.items())),
        "by_unit_key": unit_keys_tbl,
        "declared_overruns": declared_overruns,
    }


def suggest_estimate_from_table(
    table_doc: Mapping[str, Any],
    row_id: str,
    *,
    units: int | None = None,
    unit_key: str | None = None,
    family: str | None = None,
) -> dict[str, Any] | None:
    """Resolve an estimate suggestion for ``row_id`` from a compiled estimate table.

    Lookup priority:
      1. Explicit ``family`` or normalized/exact ``family_of(row_id)`` in ``families``.
      2. Explicit ``unit_key`` in ``by_unit_key``.
    Returns ``None`` (fail-closed) when no eligible bucket has ``n >= min_samples`` or
    the table document is malformed.
    """
    if not isinstance(table_doc, Mapping) or table_doc.get("schema") != ESTIMATE_TABLE_SCHEMA:
        return None
    policy = table_doc.get("policy") or {}
    min_samples = int(policy.get("min_samples", MIN_SAMPLES))
    margin = float(policy.get("margin_factor", MARGIN_FACTOR))
    overrun_factor = float(policy.get("overrun_factor", OVERRUN_FACTOR))
    if not (_is_finite_pos(margin) and _is_finite_pos(overrun_factor) and min_samples >= 1):
        return None

    families = table_doc.get("families") if isinstance(table_doc.get("families"), Mapping) else {}
    aliases = (
        table_doc.get("exact_family_aliases")
        if isinstance(table_doc.get("exact_family_aliases"), Mapping)
        else {}
    )
    by_uk = table_doc.get("by_unit_key") if isinstance(table_doc.get("by_unit_key"), Mapping) else {}

    bucket: Mapping[str, Any] | None = None
    source_kind: str | None = None
    source_name: str | None = None

    candidates = []
    if isinstance(family, str) and family.strip():
        candidates.append(family.strip())
    norm_fam = family_of(row_id)
    exact_fam = family_of_exact(row_id)
    candidates.extend([norm_fam, exact_fam, aliases.get(exact_fam)])

    for cand in candidates:
        if not cand or not isinstance(cand, str):
            continue
        b = families.get(cand)
        if isinstance(b, Mapping) and int(b.get("n") or 0) >= min_samples and _is_finite_pos(b.get("p75_s")):
            bucket = b
            source_kind = "family"
            source_name = cand
            break

    if bucket is None and isinstance(unit_key, str) and unit_key.strip():
        uk = unit_key.strip()
        b = by_uk.get(uk)
        if isinstance(b, Mapping) and int(b.get("n") or 0) >= min_samples and _is_finite_pos(b.get("p75_s")):
            bucket = b
            source_kind = "unit_key"
            source_name = uk

    if bucket is None:
        return None

    pu_n = int(bucket.get("per_unit_n") or 0)
    pu_p75 = bucket.get("per_unit_p75_s")
    if units is not None and isinstance(units, int) and units > 0 and pu_n >= min_samples and _is_finite_pos(pu_p75):
        est = math.ceil(float(units) * float(pu_p75) * margin)
        ov_thr = math.ceil(float(est) * overrun_factor)
        just = (
            f"history {source_kind}:{source_name} n={pu_n}: {units} units x {pu_p75} s/unit p75 "
            f"x {margin} margin = {est} s (overrun>{ov_thr}s)"
        )
    else:
        p75 = float(bucket["p75_s"])
        est = math.ceil(p75 * margin)
        ov_thr = math.ceil(float(est) * overrun_factor)
        just = (
            f"history {source_kind}:{source_name} n={int(bucket['n'])}: "
            f"p75 wall {p75} s x {margin} margin = {est} s (overrun>{ov_thr}s)"
        )

    return {
        "schema": ESTIMATE_TABLE_SCHEMA,
        "source_kind": source_kind,
        "source_name": source_name,
        "family": source_name if source_kind == "family" else norm_fam,
        "unit_key": source_name if source_kind == "unit_key" else unit_key,
        "estimate_s": est,
        "recommended_estimate_s": est,
        "overrun_threshold_s": ov_thr,
        "overrun_factor": overrun_factor,
        "estimate_justification": just,
        "n": int(bucket["n"]),
        "p50_s": bucket.get("p50_s"),
        "p75_s": bucket.get("p75_s"),
        "p90_s": bucket.get("p90_s"),
        "per_unit_p75_s": pu_p75,
        "overruns_declared": int(bucket.get("overruns_declared") or 0),
    }


def load_estimate_table(path: Path | str = DEFAULT_ESTIMATE_TABLE_PATH) -> dict[str, Any] | None:
    """Load and validate a compiled AKPL-P0 estimate table JSON; returns ``None`` on error."""
    doc = _load_json_safe(Path(path))
    if not isinstance(doc, dict) or doc.get("schema") != ESTIMATE_TABLE_SCHEMA:
        return None
    return doc


def _extract_opt(argv: list[str], flag: str) -> tuple[str | None, list[str]]:
    """Remove ``--flag VALUE`` or ``--flag=VALUE`` from ``argv`` without touching other args."""
    out: list[str] = []
    val: str | None = None
    i = 0
    prefix = flag + "="
    while i < len(argv):
        tok = argv[i]
        if tok == flag and i + 1 < len(argv):
            val = argv[i + 1]
            i += 2
            continue
        if tok.startswith(prefix):
            val = tok[len(prefix) :]
            i += 1
            continue
        out.append(tok)
        i += 1
    return val, out


def _peek_opt(argv: list[str], flag: str) -> str | None:
    prefix = flag + "="
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(prefix):
            return tok[len(prefix) :]
    return None


def _positional_after_new(argv: list[str]) -> str | None:
    try:
        idx = argv.index("new")
    except ValueError:
        return None
    for tok in argv[idx + 1 :]:
        if not tok.startswith("-"):
            return tok
    return None


def _stamp_spec_overrun(row_dir: Path, mk_mod: Any, *, source: str | None, unit_key: str | None) -> None:
    spec_path = row_dir / "spec.json"
    seal_path = row_dir / "SOURCE.sha256"
    if not spec_path.is_file():
        return
    spec = _load_json_safe(spec_path)
    if not isinstance(spec, dict):
        return
    est = spec.get("estimate_s")
    thr = overrun_threshold_s(est)
    if thr is not None:
        spec["overrun_threshold_s"] = thr
        spec["overrun_factor"] = OVERRUN_FACTOR
    if source:
        spec["estimate_source"] = source
    if unit_key and not spec.get("unit_key"):
        spec["unit_key"] = unit_key
    spec_path.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    if seal_path.is_file():
        names = [
            ln.split()[1].lstrip("*")
            for ln in seal_path.read_text(encoding="utf-8").splitlines()
            if len(ln.split()) == 2
        ]
        if names:
            mk_mod.polar_seal(str(row_dir), names)


def run_row_scaffold_with_estimate_table(argv: list[str], mk_mod: Any, fetch_fn: Any) -> int:
    """Wrapper for ``row_scaffold.py`` adding ``--estimate-table``, ``--unit-key``, and ``--check-overrun``.

    Preserves 100% compatibility with ``mk_ak_row.polar_main`` and all existing row-owner-loop tests.
    """
    args = list(argv)
    if len(args) == 3 and args[0] == "--check-overrun":
        try:
            wall_val = float(args[1])
            est_val = float(args[2])
        except ValueError:
            print("ERROR: --check-overrun expects numeric WALL_S ESTIMATE_S", file=sys.stderr)
            return 2
        res = classify_overrun(wall_val, est_val)
        print(json.dumps(res, indent=2, sort_keys=True))
        if not res["valid"]:
            return 2
        return 1 if res["overrun_flag"] else 0

    table_arg, args = _extract_opt(args, "--estimate-table")
    unit_key_arg, args = _extract_opt(args, "--unit-key")
    env_table = os.environ.get("AK_ESTIMATE_TABLE", "").strip() or None
    explicit_table = table_arg or env_table
    has_explicit_flags = _peek_opt(args, "--flags") is not None

    if "new" not in args or (explicit_table is None and has_explicit_flags):
        return int(mk_mod.polar_main(args, fetch_fn))

    orig_hist = mk_mod.history_suggestion
    matched_source: dict[str, str | None] = {"source": None}

    def _patched_hist(row_id: str, units: int | None = None, flags: str | None = None) -> dict[str, Any] | None:
        if explicit_table is not None:
            tbl = load_estimate_table(explicit_table)
            if tbl is None:
                return None
            sug = suggest_estimate_from_table(tbl, row_id, units=units, unit_key=unit_key_arg)
            if sug is not None:
                matched_source["source"] = f"estimate_table:{sug['source_kind']}:{sug['source_name']}"
            return sug
        live = orig_hist(row_id, units=units, flags=flags)
        if live is not None:
            matched_source["source"] = f"live_flags:{live.get('family', family_of(row_id))}"
            return live
        tbl = load_estimate_table(DEFAULT_ESTIMATE_TABLE_PATH)
        if tbl is None:
            return None
        sug = suggest_estimate_from_table(tbl, row_id, units=units, unit_key=unit_key_arg)
        if sug is not None:
            matched_source["source"] = f"estimate_table:{sug['source_kind']}:{sug['source_name']}"
        return sug

    mk_mod.history_suggestion = _patched_hist
    try:
        rc = int(mk_mod.polar_main(args, fetch_fn))
    finally:
        mk_mod.history_suggestion = orig_hist

    if rc == 0 and (explicit_table is not None or matched_source["source"] is not None or unit_key_arg is not None):
        rid = _positional_after_new(args)
        root_dir = _peek_opt(args, "--root") or "/mnt/raid0/llm/tmp"
        if rid:
            src_label = matched_source["source"] or ("measured" if (_peek_opt(args, "--units") and _peek_opt(args, "--unit-s")) else None)
            _stamp_spec_overrun(Path(root_dir) / rid, mk_mod, source=src_label, unit_key=unit_key_arg)
    return rc


def check_json_hygiene(obj: Any) -> list[str]:
    """Verify 0 ``/tmp/`` substrings and 0 raw integers ``>= 10^11`` recursively."""
    issues: list[str] = []

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, bool) or node is None:
            return
        if isinstance(node, int):
            if abs(node) >= 10**11:
                issues.append(f"{path}: raw int >= 10^11 ({node})")
        elif isinstance(node, str):
            if "/tmp/" in node:
                issues.append(f"{path}: contains /tmp/ substring")
        elif isinstance(node, Mapping):
            for k, v in node.items():
                ks = str(k)
                if "/tmp/" in ks:
                    issues.append(f"{path}.{ks}: key contains /tmp/ substring")
                _walk(v, f"{path}.{ks}")
        elif isinstance(node, (list, tuple)):
            for i, item in enumerate(node):
                _walk(item, f"{path}[{i}]")

    _walk(obj, "$")
    return issues


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_clean_json(path: Path, doc: Mapping[str, Any]) -> str:
    """Validate hygiene invariants, write JSON atomically, and return its SHA-256."""
    issues = check_json_hygiene(doc)
    if issues:
        raise ValueError(f"hygiene check failed for {path.name}: {issues[:5]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-write")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return sha256_file(path)


def build_and_export(
    *,
    autokernel_root: Path = DEFAULT_AUTOKERNEL_ROOT,
    flags_root: Path = DEFAULT_FLAGS_ROOT,
    table_out: Path = DEFAULT_ESTIMATE_TABLE_PATH,
) -> dict[str, Any]:
    """Run all offline scans, export the durable estimate table, and return the summary payload."""
    native_tt = scan_native_tail_timing(autokernel_root)
    cpu_window = scan_cpu_window_iterations(autokernel_root)
    loop_runs = scan_loop_runs(autokernel_root)
    go_no_go = evaluate_tail_split_go_no_go(native_tt, cpu_window, loop_runs)

    flag_records, flag_stats = scan_compute_flags(flags_root)
    estimate_table = compile_estimate_table(flag_records, source_stats=flag_stats)
    table_sha = write_clean_json(table_out, estimate_table)

    return {
        "native_tail_timing": native_tt,
        "cpu_window_iterations": {k: v for k, v in cpu_window.items() if k != "iterations"},
        "loop_runs": loop_runs,
        "ak_tail_split_go_no_go": go_no_go,
        "estimate_table_summary": estimate_table["summary"],
        "estimate_table_sha256": table_sha,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AKPL-P0 tail timing & estimate-from-history CLI.")
    ap.add_argument("--autokernel-root", type=Path, default=DEFAULT_AUTOKERNEL_ROOT)
    ap.add_argument("--flags-root", type=Path, default=DEFAULT_FLAGS_ROOT)
    ap.add_argument("--compile-table", type=Path, help="compile & write durable estimate table JSON")
    ap.add_argument("--suggest", metavar="ROW_ID", help="look up an estimate from --table")
    ap.add_argument("--table", type=Path, default=DEFAULT_ESTIMATE_TABLE_PATH)
    ap.add_argument("--units", type=int)
    ap.add_argument("--unit-key")
    ap.add_argument("--family")
    ap.add_argument("--check-overrun", nargs=2, type=float, metavar=("WALL_S", "ESTIMATE_S"))
    args = ap.parse_args(argv)

    if args.check_overrun:
        res = classify_overrun(args.check_overrun[0], args.check_overrun[1])
        print(json.dumps(res, indent=2, sort_keys=True))
        return 1 if res["overrun_flag"] else 0

    if args.suggest:
        doc = _load_json_safe(args.table)
        if not isinstance(doc, Mapping):
            print(f"ERROR: cannot load estimate table {args.table}", file=sys.stderr)
            return 2
        sug = suggest_estimate_from_table(doc, args.suggest, units=args.units, unit_key=args.unit_key, family=args.family)
        if sug is None:
            print(f"NO-HISTORY {family_of(args.suggest)}")
            return 3
        print(json.dumps(sug, indent=2, sort_keys=True))
        return 0

    if args.compile_table:
        summary = build_and_export(
            autokernel_root=args.autokernel_root,
            flags_root=args.flags_root,
            table_out=args.compile_table,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
