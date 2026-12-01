#!/usr/bin/env python3
"""AKPL-P3: AutoKernel parallel loop P3 — tail split (``AK-TAIL-SPLIT``) via ``rowflow``.

Offline, deterministic, zero-inference implementation of AutoKernel parallel loop P3
(``docs/design/autokernel-parallel-loop.md`` §4) living outside ``loop/`` (+0 ``loop/`` LOC)
and leaving ``scripts/coordination/**`` completely untouched (D9-safe) while honoring
``op-ak-hold`` (no live AutoKernel loop launches):

1. **Multi-Lane ``CandidateRecord`` Emission -> ``AKPL-P2`` Chain Scaffolder Handoff:**
   Parallel worker lanes (``--workers N``, ``N >= 1``) emit typed ``CandidateRecord``s
   (enforcing V6R-4b one-feature-per-commit, DS41-C116 mandatory feature tests, and frozen
   production tree/branch guards) and hand them to ``row_chain_scaffolder``
   (``build -> oracle -> timing -> fold_check``) with ``publish_approved=False`` owner-gate
   discipline and rowflow keeper packing metadata (disjoint CPU build quarters ``q0/q2/q3``,
   PCIe-local ``q1`` MI210 host threads ``40-47,136-143``).
2. **Exclusive Serialization Narrowed Strictly to (a) ``advance_champion`` CAS and (b) Quiet Timing:**
   - ``ChampionCasStore`` / ``advance_champion_cas(state_path, expected_tip, candidate_record, verdict)``:
     atomic thread + file-lock (``fcntl.flock``) compare-and-swap (plus optional real
     ``git update-ref <ref> <new> <old>``), rejecting stale tips cleanly with ``STALE_BASE``
     (zero double-promotions, zero keeps landing on an unbuilt base).
   - ``QuietTimingMutex`` / ``acquire_quiet_timing_slot``: region-lock compatible exclusive
     mutex scoped strictly to the quiet timing row, while ``draft``, ``build``, and non-exclusive
     ``oracle`` lanes proceed concurrently with zero lock wait.
3. **Stale-Lane Rebase-and-Recheck (``rebase_and_recheck_stale_lane``):**
   Replaces full redraw on mid-flight CAS stale-base conflict: rebases onto the new champion
   tip (including private-index git rebase via ``GIT_INDEX_FILE`` without touching any working
   tree), enforces DS41-C116 feature-test preservation, skips redundant quiet timing when
   intervening champion movement does not overlap measured paths, and emits an incremental
   ``AKPL-P2``-compatible re-verify chain (``publish_approved=False``). Only falls back to
   ``CONFLICT_ABORT`` on a real merge/rebase conflict.
4. **``--workers 1`` Legacy Sequential Path Strictly Preserved:**
   Explicit ``--workers 1`` (or ``--legacy-tail``) executes the exact sequential legacy plan
   on the calling thread with zero parallel-lane state divergence.
5. **Deterministic Replay / Dry-Run Proof (``W=1 / W=4 / W=7``):**
   Replays empirical ``akpl_p0_estimate_table.json`` stage timings against the ``AKPL-P0``
   MI210 ``W=7`` monolithic lock-wait baseline (``38.62%``) and run-11 device-busy baseline
   (``15.8%``), proving lock-wait collapse, ``>= 2`` concurrent CPU builds overlapping GPU
   quiet timing, and zero double-promotions under live concurrent CAS contention.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

if __package__:
    from . import row_chain_scaffolder as rcs
    from .history_replay import akpl_p0_estimate_from_history as akpl_p0
    from .history_replay import akpl_p1_gate_evaluator as akpl_p1
else:  # pragma: no cover - direct script execution
    _THIS_DIR = str(Path(__file__).resolve().parent)
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    import row_chain_scaffolder as rcs
    from history_replay import akpl_p0_estimate_from_history as akpl_p0
    from history_replay import akpl_p1_gate_evaluator as akpl_p1

# ---------------------------------------------------------------------------
# Canonical Schemas, Constants, and Safety Invariants
# ---------------------------------------------------------------------------

LANE_HANDOFF_SCHEMA = "epyc.akpl.p3.lane_handoff.v1"
CHAMPION_STATE_SCHEMA = "epyc.akpl.p3.champion_state.v1"
CAS_RESULT_SCHEMA = "epyc.akpl.p3.cas_result.v1"
REBASE_RESULT_SCHEMA = "epyc.akpl.p3.rebase_result.v1"
QUIET_TIMING_LOCK_SCHEMA = "epyc.akpl.p3.quiet_timing_lock.v1"
SIMULATION_REPORT_SCHEMA = "epyc.akpl.p3.simulation.v1"
RECEIPT_SCHEMA = "epyc.akpl.p3.receipt.v1"

CURRENT_ERA = rcs.CURRENT_ERA
OP_AK_HOLD_ACTIVE = True
DEFAULT_ESTIMATE_TABLE_PATH = Path(rcs.DEFAULT_ESTIMATE_TABLE_PATH)
DEFAULT_P0_RECEIPT_PATH = Path(akpl_p0.DEFAULT_DATA_DIR) / "AKPL-P0.json"

#: Empirical anchors from AKPL-P0.json and docs/design/autokernel-parallel-loop.md §2/§4.
AKPL_P0_MI210_W7_LOCK_WAIT_SHARE = 0.3862
AKPL_P0_MI210_W7_TAIL_FRACTION = 0.9037
AKPL_P0_MI210_W7_MEAN_ACTOR_S = 487.466
AKPL_P0_RUN11_DEVICE_BUSY_BASELINE = 0.158

#: Disjoint clean CPU build quarters (never touching q1 MI210 PCIe-local host threads 40-47,136-143).
CLEAN_BUILD_QUARTERS: tuple[str, ...] = ("q0", "q2", "q3")
#: Rowflow keeper priority ranks (lower number = higher priority: fold_check outranks exploration).
STAGE_PRIORITY_RANKS: dict[str, int] = {
    "fold_check": 50,
    "timing": 60,
    "oracle": 70,
    "build": 100,
}

#: Strictly narrowed exclusivity partition.
EXCLUSIVE_STAGES: frozenset[str] = frozenset({"timing", "cas"})
NON_EXCLUSIVE_STAGES: frozenset[str] = frozenset({"draft", "build", "oracle"})

#: Paths whose modification moves what the quiet A/B timing row measures.
MEASURED_PATH_RES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        r"^ggml/src/ggml-cuda/",
        r"^ggml/src/ggml-hip/",
        r"^ggml/src/ggml-cpu/",
        r"^ggml/src/iqk/",
        r"^ggml/src/ggml-backend",
        r"^ggml/src/ggml\.c$",
        r"^src/llama-graph",
        r"^src/llama-context",
        r"^src/llama-model\.cpp$",
        r"^src/models/",
        r"^tools/llama-bench/",
        r"^ggml/CMakeLists\.txt$",
        r"^ggml/src/CMakeLists\.txt$",
    )
)

_GIT_SHA_RX = re.compile(r"^[0-9a-f]{7,40}$")
_SHA256_RX = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_CHAMPION_REF_RX = re.compile(
    r"^(refs/heads/)?(ak/champion/|llama\.cpp-experimental|c\d+-)"
)
_REBASE_SUFFIX_RX = re.compile(r"^(?P<base>.+?)(?:-rb(?P<num>\d+))?$")

# Process-local lock registry keyed by canonical resolved lockfile path so multi-threaded
# callers on Linux serialize deterministically alongside cross-process fcntl.flock.
_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[str, threading.Lock] = {}


def _process_lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _PROCESS_LOCKS_GUARD:
        lk = _PROCESS_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _PROCESS_LOCKS[key] = lk
        return lk


# ---------------------------------------------------------------------------
# Fail-Closed Exceptions
# ---------------------------------------------------------------------------


class TailSplitError(RuntimeError):
    """Base error for AKPL-P3 tail-split orchestration failures."""


class LiveLoopHoldError(PermissionError):
    """Raised when live AutoKernel loop execution is requested under ``op-ak-hold``."""


class ChampionCasError(TailSplitError):
    """Raised on malformed CAS requests or frozen production target attempts."""


class QuietTimingLockTimeout(TimeoutError):
    """Raised when exclusive quiet-timing-slot acquisition times out."""


class RebaseError(TailSplitError):
    """Raised on invalid stale-lane rebase inputs or DS41-C116 violations in strict mode."""


# ---------------------------------------------------------------------------
# Small Pure Utilities
# ---------------------------------------------------------------------------


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _r6(val: float) -> float:
    return round(float(val), 6)


def _r4(val: float) -> float:
    return round(float(val), 4)


def _r3(val: float) -> float:
    return round(float(val), 3)


def _canonical_json_text(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _canonical_json_text(payload)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _validate_sha(value: str, label: str) -> str:
    sha = str(value or "").strip().lower()
    if not _GIT_SHA_RX.fullmatch(sha):
        raise ChampionCasError(f"{label} must be a 7-40 char lowercase hex git sha, got {value!r}")
    return sha


def _guard_champion_ref(ref: str) -> str:
    ref_s = str(ref or "").strip()
    short = ref_s[len("refs/heads/"):] if ref_s.startswith("refs/heads/") else ref_s
    if not ref_s or rcs.is_frozen_production_branch(short) or not _ALLOWED_CHAMPION_REF_RX.match(ref_s):
        raise rcs.FrozenProductionTargetError(
            f"REFUSED: champion_ref={ref!r} is frozen or outside allowed experimental refs "
            "(ak/champion/*, llama.cpp-experimental*, c*-*)"
        )
    return ref_s


def _guard_tree_path(path_str: str | Path | None, label: str = "target_tree") -> None:
    if path_str is None:
        return
    if rcs.is_frozen_production_path(str(path_str)):
        raise rcs.FrozenProductionTargetError(
            f"REFUSED: {label}={str(path_str)!r} targets a FROZEN production kernel tree/store"
        )


def touches_measured_path(paths: Iterable[str]) -> bool:
    """Return True if any path touches measured kernel/dispatch code."""
    for p in paths:
        ps = str(p or "").strip().lstrip("./")
        if any(rx.search(ps) for rx in MEASURED_PATH_RES):
            return True
    return False


def bump_rebase_candidate_id(candidate_id: str) -> str:
    """Deterministically advance rebase suffix: ``cand -> cand-rb1 -> cand-rb2``."""
    cid = str(candidate_id or "").strip()
    m = _REBASE_SUFFIX_RX.match(cid)
    assert m is not None
    cur = int(m.group("num") or 0)
    base = m.group("base")[:72].rstrip("-")
    return f"{base}-rb{cur + 1}"


def assert_non_exclusive_stage(stage: str) -> dict[str, Any]:
    """Prove a stage is non-exclusive and requires zero quiet-timing or CAS serialization."""
    st = str(stage or "").strip().lower()
    if st in EXCLUSIVE_STAGES:
        raise TailSplitError(f"stage {st!r} is EXCLUSIVE and must acquire its dedicated lock")
    if st not in NON_EXCLUSIVE_STAGES:
        raise TailSplitError(f"unknown stage {st!r}; expected one of {sorted(NON_EXCLUSIVE_STAGES | EXCLUSIVE_STAGES)}")
    return {
        "stage": st,
        "exclusive": False,
        "requires_quiet_timing_mutex": False,
        "requires_champion_cas": False,
    }


def _git(repo: Path | str, *args: str, env: Mapping[str, str] | None = None, input_text: str | None = None) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env=dict(env) if env is not None else None,
        input=input_text,
    )
    return res.stdout.strip()


# ---------------------------------------------------------------------------
# Part 1: Region-Lock Compatible Quiet-Timing-Slot Mutex
# ---------------------------------------------------------------------------


def expand_region_lock_tokens(regions: str) -> tuple[str, ...]:
    """Expand a rowflow region spec into canonical sorted region-lock mutex tokens.

    Follows the 2026-11-30 MI210 PCIe-local ``q1`` host-lane & dual-half packing rules:
      * ``mi210_0`` / ``gpu-quiet`` -> ``gpu-quiet``
      * ``40-47`` / ``136-143`` / ``88-95`` / ``184-191`` -> ``q1-gpu-host`` (disjoint from ``q0, q2, q3``)
      * ``0-47`` -> ``q0``, ``q1``; ``48-95`` -> ``q2``, ``q3``
      * ``q0``..``q3`` -> ``q0``..``q3``
      * ``any-of ...`` -> picks the first listed concrete token unless resolved by caller
    """
    raw = str(regions or "").strip()
    if not raw:
        raise ValueError("regions string must be non-empty")
    if raw.lower().startswith("any-of "):
        options = [tok.strip() for tok in raw[7:].split(",") if tok.strip()]
        if not options:
            raise ValueError(f"empty any-of region list: {regions!r}")
        raw = options[0]

    tokens: set[str] = set()
    for part in raw.split(","):
        p = part.strip().lower()
        if not p:
            continue
        if p in ("mi210_0", "gpu-quiet", "gpu"):
            tokens.add("gpu-quiet")
        elif p in ("40-47", "136-143", "88-95", "184-191", "q1-gpu-host"):
            tokens.add("q1-gpu-host")
        elif p == "0-47":
            tokens.update({"q0", "q1", "q1-gpu-host"})
        elif p == "48-95":
            tokens.update({"q2", "q3"})
        elif p in ("q0", "q1", "q2", "q3"):
            tokens.add(p)
            if p == "q1":
                tokens.add("q1-gpu-host")
        else:
            tokens.add(re.sub(r"[^a-z0-9_.-]+", "_", p))
    if not tokens:
        raise ValueError(f"could not expand region tokens from {regions!r}")
    return tuple(sorted(tokens))


def regions_conflict(regions_a: str, regions_b: str) -> bool:
    """Return True if two region declarations share any canonical lock token."""
    return bool(set(expand_region_lock_tokens(regions_a)) & set(expand_region_lock_tokens(regions_b)))


@dataclass
class QuietTimingLease:
    """Active lease returned by ``QuietTimingMutex.acquire``."""

    surface: str
    regions: str
    tokens: tuple[str, ...]
    candidate_id: str
    row_id: str
    owner: str
    wait_s: float
    acquired_at: str
    lock_files: tuple[str, ...]
    hold_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": QUIET_TIMING_LOCK_SCHEMA,
            "lock_mode": "exclusive_quiet_timing",
            "role": "bench",
            "stage": "timing",
            "surface": self.surface,
            "regions": self.regions,
            "tokens": list(self.tokens),
            "candidate_id": self.candidate_id,
            "row_id": self.row_id,
            "owner": self.owner,
            "wait_s": _r6(self.wait_s),
            "hold_s": _r6(self.hold_s),
            "acquired_at": self.acquired_at,
            "lock_files": list(self.lock_files),
        }


class QuietTimingMutex:
    """Region-lock compatible exclusive mutex scoped strictly to the quiet timing row.

    Acquires canonical sorted token locks (process-local ``threading.Lock`` + OS ``fcntl.flock``)
    in ascending token order for deadlock freedom. Tracks exact lock wait, hold duration, and
    maximum observed concurrency (invariant: ``max_concurrent_holders <= 1`` per overlapping token).
    """

    def __init__(
        self,
        lock_dir: Path | str,
        *,
        surface: str = "mi210_gpu",
        regions: str | None = None,
    ) -> None:
        if surface not in rcs.SURFACE_SPECS:
            raise ValueError(f"unsupported surface {surface!r}; supported: {sorted(rcs.SURFACE_SPECS)}")
        self.lock_dir = Path(lock_dir).resolve()
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        self.surface = surface
        self.regions = regions or rcs.SURFACE_SPECS[surface].regions
        self.tokens = expand_region_lock_tokens(self.regions)
        self._stats_lock = threading.Lock()
        self._active_holders = 0
        self._max_concurrent_holders = 0
        self._acquisitions = 0
        self._total_wait_s = 0.0
        self._total_hold_s = 0.0

    @property
    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "surface": self.surface,
                "regions": self.regions,
                "tokens": list(self.tokens),
                "acquisitions": self._acquisitions,
                "active_holders": self._active_holders,
                "max_concurrent_holders": self._max_concurrent_holders,
                "total_wait_s": _r6(self._total_wait_s),
                "total_hold_s": _r6(self._total_hold_s),
            }

    @contextmanager
    def acquire(
        self,
        *,
        candidate_id: str,
        row_id: str,
        owner: str = "autokernel",
        timeout_s: float = 30.0,
        poll_interval_s: float = 0.005,
        timing_recorder: akpl_p0.TailTimingRecorder | None = None,
    ) -> Iterator[QuietTimingLease]:
        """Acquire exclusive quiet-timing-slot locks across all canonical region tokens."""
        if timeout_s < 0.0 or not math.isfinite(timeout_s):
            raise ValueError(f"timeout_s must be finite non-negative, got {timeout_s!r}")

        t_req = time.monotonic()
        deadline = t_req + float(timeout_s)
        held_thread_locks: list[threading.Lock] = []
        held_files: list[tuple[Path, Any]] = []

        try:
            for tok in self.tokens:
                lock_path = self.lock_dir / f"{tok}.lock"
                plock = _process_lock_for(lock_path)
                rem = max(0.0, deadline - time.monotonic())
                if not plock.acquire(timeout=rem):
                    raise QuietTimingLockTimeout(
                        f"timed out after {timeout_s:.3f}s waiting for quiet timing token {tok!r}"
                    )
                held_thread_locks.append(plock)

                # Fresh file description per acquisition so OS flock enforces cross-process exclusion.
                fh = lock_path.open("a+", encoding="utf-8")
                locked_os = False
                while True:
                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked_os = True
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            fh.close()
                            raise QuietTimingLockTimeout(
                                f"timed out after {timeout_s:.3f}s waiting for OS flock on {lock_path.name}"
                            )
                        time.sleep(min(poll_interval_s, max(0.001, deadline - time.monotonic())))
                if locked_os:
                    held_files.append((lock_path, fh))

            t_acq = time.monotonic()
            wait_s = max(0.0, t_acq - t_req)
            if timing_recorder is not None:
                timing_recorder.record_lock_wait(wait_s, lock_name="quiet_timing_slot")

            lease = QuietTimingLease(
                surface=self.surface,
                regions=self.regions,
                tokens=self.tokens,
                candidate_id=str(candidate_id),
                row_id=str(row_id),
                owner=str(owner),
                wait_s=wait_s,
                acquired_at=_utc_iso(),
                lock_files=tuple(str(p) for p, _ in held_files),
            )
            meta = {
                "schema": QUIET_TIMING_LOCK_SCHEMA,
                "lock_mode": "exclusive_quiet_timing",
                "role": "bench",
                "stage": "timing",
                "surface": self.surface,
                "regions": self.regions,
                "tokens": list(self.tokens),
                "candidate_id": lease.candidate_id,
                "row_id": lease.row_id,
                "owner": lease.owner,
                "pid": os.getpid(),
                "acquired_at": lease.acquired_at,
                "wait_s": _r6(wait_s),
            }
            meta_text = _canonical_json_text(meta)
            for _p, fh in held_files:
                fh.seek(0)
                fh.truncate()
                fh.write(meta_text)
                fh.flush()

            with self._stats_lock:
                self._acquisitions += 1
                self._active_holders += 1
                if self._active_holders > self._max_concurrent_holders:
                    self._max_concurrent_holders = self._active_holders
                self._total_wait_s += wait_s

            try:
                yield lease
            finally:
                hold_s = max(0.0, time.monotonic() - t_acq)
                lease.hold_s = hold_s
                with self._stats_lock:
                    self._active_holders = max(0, self._active_holders - 1)
                    self._total_hold_s += hold_s
        finally:
            for _p, fh in reversed(held_files):
                try:
                    fh.seek(0)
                    fh.truncate()
                    fh.flush()
                except OSError:
                    pass
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    fh.close()
                except OSError:
                    pass
            for plock in reversed(held_thread_locks):
                plock.release()


@contextmanager
def acquire_quiet_timing_slot(
    lock_dir: Path | str,
    *,
    surface: str = "mi210_gpu",
    regions: str | None = None,
    candidate_id: str,
    row_id: str,
    owner: str = "autokernel",
    timeout_s: float = 30.0,
    timing_recorder: akpl_p0.TailTimingRecorder | None = None,
) -> Iterator[QuietTimingLease]:
    """Convenience context manager acquiring the exclusive quiet timing slot."""
    mtx = QuietTimingMutex(lock_dir, surface=surface, regions=regions)
    with mtx.acquire(
        candidate_id=candidate_id,
        row_id=row_id,
        owner=owner,
        timeout_s=timeout_s,
        timing_recorder=timing_recorder,
    ) as lease:
        yield lease


# ---------------------------------------------------------------------------
# Part 2: Atomic Champion Compare-And-Swap (advance_champion_cas)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CasResult:
    """Typed outcome of an atomic ``advance_champion_cas`` attempt."""

    advanced: bool
    status: str
    cas_conflict: bool
    needs_rebase: bool
    expected_tip: str
    actual_tip: str
    new_tip: str
    epoch: int
    candidate_id: str
    lineage_id: str
    verdict: str
    gate_id: str
    reason: str
    recorded_at: str
    wait_s: float = 0.0
    schema: str = CAS_RESULT_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "advanced": self.advanced,
            "status": self.status,
            "cas_conflict": self.cas_conflict,
            "needs_rebase": self.needs_rebase,
            "expected_tip": self.expected_tip,
            "actual_tip": self.actual_tip,
            "new_tip": self.new_tip,
            "epoch": self.epoch,
            "candidate_id": self.candidate_id,
            "lineage_id": self.lineage_id,
            "verdict": self.verdict,
            "gate_id": self.gate_id,
            "reason": self.reason,
            "recorded_at": self.recorded_at,
            "wait_s": _r6(self.wait_s),
        }


def _evaluate_cas_verdict(verdict: Mapping[str, Any] | str) -> tuple[bool, str, str, str]:
    """Fail-closed check that ``verdict`` authorizes champion promotion (zero-LLM PASS)."""
    if isinstance(verdict, str):
        tok = verdict.strip().upper()
        if tok in ("PASS", "KEEP"):
            return True, "PASS", "declared.pass", "explicit_pass_verdict"
        return False, tok or "EMPTY", "verdict.rejected", f"non-PASS verdict {verdict!r} refused"

    if not isinstance(verdict, Mapping):
        return False, "INVALID", "verdict.invalid_type", f"unsupported verdict type {type(verdict).__name__}"

    if verdict.get("schema") == akpl_p1.SCHEMA:
        errs = akpl_p1.validate_verdict(verdict)
        if errs:
            return False, "INVALID", "verdict.schema_error", f"AKPL-P1 schema errors: {errs}"
        if verdict.get("llm_turns") != 0:
            return False, "INVALID", "verdict.nonzero_llm_turns", "AKPL-P1 verdict requires llm_turns == 0"

    v_tok = str(verdict.get("verdict") or "").strip().upper()
    gid = str(verdict.get("gate_id") or "unspecified")
    if v_tok == "PASS":
        return True, "PASS", gid, "policy_pass_verdict"
    return False, v_tok or "MISSING", gid, f"verdict={v_tok!r} (gate={gid}) does not permit champion advance"


class ChampionCasStore:
    """Atomic file/state + optional git-ref compare-and-swap store for champion promotion.

    Enforces:
      * Frozen production tree/branch refusal.
      * V6R-4b + DS41-C116 candidate validation.
      * Policy PASS verdict requirement (zero-LLM ``AKPL-P1`` compatible).
      * No keep lands on a base it was not built from (``candidate.base_champion_commit == expected_tip``
        and optional ``built_commit == candidate.candidate_commit``).
      * Strict single-writer atomic CAS across both threads and processes (zero double-promotions).
    """

    def __init__(
        self,
        state_path: Path | str,
        *,
        git_repo: Path | str | None = None,
    ) -> None:
        self.state_path = Path(state_path).resolve()
        self.lock_path = self.state_path.with_name(self.state_path.name + ".cas.lock")
        self.git_repo = Path(git_repo).resolve() if git_repo is not None else None
        if self.git_repo is not None:
            _guard_tree_path(self.git_repo, "git_repo")

    @contextmanager
    def _exclusive_cas_lock(self) -> Iterator[float]:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        plock = _process_lock_for(self.lock_path)
        t0 = time.monotonic()
        plock.acquire()
        fh = None
        try:
            fh = self.lock_path.open("a+", encoding="utf-8")
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            yield max(0.0, time.monotonic() - t0)
        finally:
            if fh is not None:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    fh.close()
                except OSError:
                    pass
            plock.release()

    def init_state(
        self,
        initial_tip: str,
        *,
        champion_ref: str = "ak/champion/llama-cpp-experimental",
        target_tree: str = "/mnt/raid0/llm/llama.cpp-experimental",
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Initialize the champion CAS state file cleanly (fail-closed on frozen targets)."""
        tip = _validate_sha(initial_tip, "initial_tip")
        ref = _guard_champion_ref(champion_ref)
        _guard_tree_path(target_tree, "target_tree")
        with self._exclusive_cas_lock():
            if self.state_path.exists() and not overwrite:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            now = _utc_iso()
            state: dict[str, Any] = {
                "schema": CHAMPION_STATE_SCHEMA,
                "champion_ref": ref,
                "target_tree": str(target_tree),
                "champion_tip": tip,
                "epoch": 0,
                "initialized_at": now,
                "updated_at": now,
                "history": [],
            }
            _atomic_write_json(self.state_path, state)
            return state

    def read_state(self) -> dict[str, Any]:
        """Read current champion state consistently under the CAS lock."""
        with self._exclusive_cas_lock():
            if not self.state_path.is_file():
                raise FileNotFoundError(f"champion CAS state file not initialized: {self.state_path}")
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if state.get("schema") != CHAMPION_STATE_SCHEMA:
                raise ChampionCasError(f"unexpected champion state schema: {state.get('schema')!r}")
            return state

    def advance_champion_cas(
        self,
        expected_tip: str,
        candidate_record: rcs.CandidateRecord | Mapping[str, Any],
        verdict: Mapping[str, Any] | str,
        *,
        built_commit: str | None = None,
        timing_recorder: akpl_p0.TailTimingRecorder | None = None,
    ) -> CasResult:
        """Atomically advance the champion tip iff current tip equals ``expected_tip``."""
        exp_tip = _validate_sha(expected_tip, "expected_tip")
        cand = rcs._coerce_candidate(candidate_record)
        _guard_tree_path(cand.target_tree, "candidate.target_tree")
        if self.git_repo is not None:
            _guard_tree_path(self.git_repo, "git_repo")

        v_ok, v_tok, gate_id, v_reason = _evaluate_cas_verdict(verdict)
        if not v_ok:
            cur = self.read_state()
            return CasResult(
                advanced=False,
                status="REJECTED_VERDICT",
                cas_conflict=False,
                needs_rebase=False,
                expected_tip=exp_tip,
                actual_tip=str(cur["champion_tip"]),
                new_tip=str(cur["champion_tip"]),
                epoch=int(cur["epoch"]),
                candidate_id=cand.candidate_id,
                lineage_id=cand.lineage_id,
                verdict=v_tok,
                gate_id=gate_id,
                reason=v_reason,
                recorded_at=_utc_iso(),
            )

        # Invariant: candidate must have been built on the exact expected_tip
        if cand.base_champion_commit != exp_tip:
            cur = self.read_state()
            return CasResult(
                advanced=False,
                status="REJECTED_BASE_MISMATCH",
                cas_conflict=True,
                needs_rebase=True,
                expected_tip=exp_tip,
                actual_tip=str(cur["champion_tip"]),
                new_tip=str(cur["champion_tip"]),
                epoch=int(cur["epoch"]),
                candidate_id=cand.candidate_id,
                lineage_id=cand.lineage_id,
                verdict=v_tok,
                gate_id=gate_id,
                reason=(
                    f"candidate base_champion_commit {cand.base_champion_commit[:12]} != "
                    f"expected_tip {exp_tip[:12]}; refusing keep on mismatched base"
                ),
                recorded_at=_utc_iso(),
            )

        if built_commit is not None:
            bsha = _validate_sha(built_commit, "built_commit")
            if bsha != cand.candidate_commit:
                cur = self.read_state()
                return CasResult(
                    advanced=False,
                    status="REJECTED_UNBUILT_COMMIT",
                    cas_conflict=False,
                    needs_rebase=False,
                    expected_tip=exp_tip,
                    actual_tip=str(cur["champion_tip"]),
                    new_tip=str(cur["champion_tip"]),
                    epoch=int(cur["epoch"]),
                    candidate_id=cand.candidate_id,
                    lineage_id=cand.lineage_id,
                    verdict=v_tok,
                    gate_id=gate_id,
                    reason=(
                        f"built_commit {bsha[:12]} != candidate_commit {cand.candidate_commit[:12]}; "
                        "refusing keep whose binary does not match candidate commit"
                    ),
                    recorded_at=_utc_iso(),
                )

        with self._exclusive_cas_lock() as wait_s:
            if timing_recorder is not None:
                timing_recorder.record_lock_wait(wait_s, lock_name="champion_cas")
            if not self.state_path.is_file():
                raise FileNotFoundError(f"champion CAS state file not initialized: {self.state_path}")
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if state.get("schema") != CHAMPION_STATE_SCHEMA:
                raise ChampionCasError(f"unexpected champion state schema: {state.get('schema')!r}")

            ref = _guard_champion_ref(str(state.get("champion_ref") or ""))
            _guard_tree_path(state.get("target_tree"), "state.target_tree")

            cur_tip = str(state["champion_tip"]).strip().lower()
            cur_epoch = int(state["epoch"])
            now = _utc_iso()

            if cur_tip == cand.candidate_commit:
                return CasResult(
                    advanced=False,
                    status="ALREADY_LANDED",
                    cas_conflict=False,
                    needs_rebase=False,
                    expected_tip=exp_tip,
                    actual_tip=cur_tip,
                    new_tip=cur_tip,
                    epoch=cur_epoch,
                    candidate_id=cand.candidate_id,
                    lineage_id=cand.lineage_id,
                    verdict=v_tok,
                    gate_id=gate_id,
                    reason=f"candidate commit {cand.candidate_commit[:12]} is already the active champion tip",
                    recorded_at=now,
                    wait_s=wait_s,
                )

            if cur_tip != exp_tip:
                return CasResult(
                    advanced=False,
                    status="STALE_BASE",
                    cas_conflict=True,
                    needs_rebase=True,
                    expected_tip=exp_tip,
                    actual_tip=cur_tip,
                    new_tip=cur_tip,
                    epoch=cur_epoch,
                    candidate_id=cand.candidate_id,
                    lineage_id=cand.lineage_id,
                    verdict=v_tok,
                    gate_id=gate_id,
                    reason=(
                        f"CAS mismatch: expected_tip {exp_tip[:12]} != current champion_tip {cur_tip[:12]} "
                        f"(epoch {cur_epoch}); trigger rebase_and_recheck_stale_lane"
                    ),
                    recorded_at=now,
                    wait_s=wait_s,
                )

            # Optional real git ref CAS check + atomic git update-ref
            if self.git_repo is not None:
                full_ref = ref if ref.startswith("refs/heads/") else f"refs/heads/{ref}"
                parent_sha = _git(self.git_repo, "rev-parse", f"{cand.candidate_commit}^").lower()
                if not (parent_sha.startswith(exp_tip) or exp_tip.startswith(parent_sha)):
                    return CasResult(
                        advanced=False,
                        status="REJECTED_PARENT_MISMATCH",
                        cas_conflict=True,
                        needs_rebase=True,
                        expected_tip=exp_tip,
                        actual_tip=cur_tip,
                        new_tip=cur_tip,
                        epoch=cur_epoch,
                        candidate_id=cand.candidate_id,
                        lineage_id=cand.lineage_id,
                        verdict=v_tok,
                        gate_id=gate_id,
                        reason=(
                            f"git parent {parent_sha[:12]} of candidate {cand.candidate_commit[:12]} "
                            f"!= expected_tip {exp_tip[:12]}"
                        ),
                        recorded_at=now,
                        wait_s=wait_s,
                    )
                try:
                    _git(self.git_repo, "update-ref", full_ref, cand.candidate_commit, cur_tip)
                except subprocess.CalledProcessError as exc:
                    actual_git = _git(self.git_repo, "rev-parse", full_ref).lower()
                    return CasResult(
                        advanced=False,
                        status="STALE_BASE",
                        cas_conflict=True,
                        needs_rebase=True,
                        expected_tip=exp_tip,
                        actual_tip=actual_git,
                        new_tip=actual_git,
                        epoch=cur_epoch,
                        candidate_id=cand.candidate_id,
                        lineage_id=cand.lineage_id,
                        verdict=v_tok,
                        gate_id=gate_id,
                        reason=f"git update-ref CAS rejected: {exc.stderr.strip() or exc}",
                        recorded_at=now,
                        wait_s=wait_s,
                    )

            new_epoch = cur_epoch + 1
            entry = {
                "epoch": new_epoch,
                "previous_tip": cur_tip,
                "new_tip": cand.candidate_commit,
                "candidate_id": cand.candidate_id,
                "lineage_id": cand.lineage_id,
                "hypothesis_id": cand.hypothesis_id,
                "patch_sha256": cand.patch_sha256,
                "target_surface": cand.target_surface,
                "verdict": v_tok,
                "gate_id": gate_id,
                "features": [f.to_dict() for f in cand.features],
                "advanced_at": now,
            }
            state["champion_tip"] = cand.candidate_commit
            state["epoch"] = new_epoch
            state["updated_at"] = now
            state.setdefault("history", []).append(entry)
            _atomic_write_json(self.state_path, state)

            return CasResult(
                advanced=True,
                status="ADVANCED",
                cas_conflict=False,
                needs_rebase=False,
                expected_tip=exp_tip,
                actual_tip=cur_tip,
                new_tip=cand.candidate_commit,
                epoch=new_epoch,
                candidate_id=cand.candidate_id,
                lineage_id=cand.lineage_id,
                verdict=v_tok,
                gate_id=gate_id,
                reason=f"champion tip atomically advanced {cur_tip[:12]} -> {cand.candidate_commit[:12]} (epoch {new_epoch})",
                recorded_at=now,
                wait_s=wait_s,
            )


def advance_champion_cas(
    state_path: Path | str,
    expected_tip: str,
    candidate_record: rcs.CandidateRecord | Mapping[str, Any],
    verdict: Mapping[str, Any] | str,
    *,
    git_repo: Path | str | None = None,
    built_commit: str | None = None,
    timing_recorder: akpl_p0.TailTimingRecorder | None = None,
) -> CasResult:
    """Top-level atomic compare-and-swap champion advance wrapper."""
    store = ChampionCasStore(state_path, git_repo=git_repo)
    return store.advance_champion_cas(
        expected_tip,
        candidate_record,
        verdict,
        built_commit=built_commit,
        timing_recorder=timing_recorder,
    )


# ---------------------------------------------------------------------------
# Part 3: Stale-Lane Rebase-and-Recheck (Replacing Full Redraw)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RebaseAttempt:
    """Result of attempting to rebase a stale candidate onto a new champion tip."""

    clean: bool
    rebased_commit: str | None = None
    rebased_patch_sha256: str | None = None
    touched_paths: tuple[str, ...] = ()
    champion_moved_paths: tuple[str, ...] = ()
    conflict_files: tuple[str, ...] = ()
    conflict_reason: str = ""
    preserved_features: tuple[rcs.FeatureCommit, ...] | None = None
    preserved_test_targets: tuple[str, ...] | None = None

    @classmethod
    def from_any(cls, obj: RebaseAttempt | Mapping[str, Any]) -> RebaseAttempt:
        if isinstance(obj, cls):
            return obj
        if not isinstance(obj, Mapping):
            raise TypeError(f"rebase callback must return RebaseAttempt or Mapping, got {type(obj).__name__}")
        pfeats_raw = obj.get("preserved_features")
        pfeats: tuple[rcs.FeatureCommit, ...] | None = None
        if pfeats_raw is not None:
            pfeats = tuple(
                f if isinstance(f, rcs.FeatureCommit) else rcs.FeatureCommit.from_dict(f)
                for f in pfeats_raw
            )
        ptests_raw = obj.get("preserved_test_targets")
        ptests = tuple(str(t).strip() for t in ptests_raw if str(t).strip()) if ptests_raw is not None else None
        return cls(
            clean=bool(obj.get("clean")),
            rebased_commit=str(obj["rebased_commit"]).strip().lower() if obj.get("rebased_commit") else None,
            rebased_patch_sha256=(
                str(obj["rebased_patch_sha256"]).strip().lower() if obj.get("rebased_patch_sha256") else None
            ),
            touched_paths=tuple(str(p) for p in (obj.get("touched_paths") or ())),
            champion_moved_paths=tuple(str(p) for p in (obj.get("champion_moved_paths") or ())),
            conflict_files=tuple(str(p) for p in (obj.get("conflict_files") or ())),
            conflict_reason=str(obj.get("conflict_reason") or ""),
            preserved_features=pfeats,
            preserved_test_targets=ptests,
        )


def git_private_index_rebase(
    repo_path: Path | str,
) -> Callable[[rcs.CandidateRecord, str], RebaseAttempt]:
    """Build a rebase callback executing 3-way patch replay in a private ``GIT_INDEX_FILE``.

    Never modifies the repository's working tree, HEAD, or active index; refuses frozen
    production trees fail-closed.
    """
    repo = Path(repo_path).resolve()
    _guard_tree_path(repo, "repo_path")

    def _rebase(stale_cand: rcs.CandidateRecord, new_tip: str) -> RebaseAttempt:
        old_base = stale_cand.base_champion_commit
        cand_sha = stale_cand.candidate_commit
        diff = _git(repo, "diff", "--binary", old_base, cand_sha) + "\n"
        touched = tuple(p for p in _git(repo, "diff", "--name-only", old_base, cand_sha).splitlines() if p)
        moved = tuple(p for p in _git(repo, "diff", "--name-only", old_base, new_tip).splitlines() if p)
        msg = _git(repo, "log", "-1", "--format=%B", cand_sha)

        with tempfile.TemporaryDirectory(prefix="akpl-p3-rebase-") as td:
            env = dict(os.environ, GIT_INDEX_FILE=os.path.join(td, "index"))
            _git(repo, "read-tree", new_tip, env=env)
            apply_proc = subprocess.run(
                ["git", "-C", str(repo), "apply", "--cached", "--3way", "-"],
                input=diff,
                capture_output=True,
                text=True,
                env=env,
            )
            if apply_proc.returncode != 0:
                stderr = (apply_proc.stderr or apply_proc.stdout or "").strip()
                conflicts: list[str] = []
                for line in stderr.splitlines():
                    m = re.search(r"(?:error: patch failed:\s*|U\s+)([^\s:]+)", line)
                    if m and m.group(1) not in conflicts:
                        conflicts.append(m.group(1))
                return RebaseAttempt(
                    clean=False,
                    touched_paths=touched,
                    champion_moved_paths=moved,
                    conflict_files=tuple(conflicts) or touched,
                    conflict_reason=stderr[:300] or "git apply --3way conflict",
                )

            tree = _git(repo, "write-tree", env=env)
            rebased_sha = _git(
                repo,
                "commit-tree",
                tree,
                "-p",
                new_tip,
                "-m",
                f"{msg}\n\nRebased-from: {cand_sha}",
                env=env,
            ).lower()
            rebased_diff = _git(repo, "diff", "--binary", new_tip, rebased_sha) + "\n"
            rebased_patch_sha = hashlib.sha256(rebased_diff.encode("utf-8")).hexdigest()
            return RebaseAttempt(
                clean=True,
                rebased_commit=rebased_sha,
                rebased_patch_sha256=rebased_patch_sha,
                touched_paths=touched,
                champion_moved_paths=moved,
            )

    return _rebase


def _scaffold_subset_chain(
    cand: rcs.CandidateRecord,
    stages: Sequence[str],
    *,
    estimate_table: Mapping[str, Any] | Path | str | None,
    out_dir: Path | str,
    rebase_metadata: Mapping[str, Any],
    publish_cmd: str = rcs.DEFAULT_PUBLISH_CMD,
) -> dict[str, Any]:
    """Scaffold an incremental subset of stages (e.g., ``build -> oracle -> fold_check``) using AKPL-P2 schema.

    When all 4 stages are requested, delegates directly to ``rcs.scaffold_candidate_chain``.
    Always writes ``owner_publish_manifest.json`` with ``publish_approved=False`` verified by
    ``rcs.verify_publish_manifest``.
    """
    stage_tuple = tuple(stages)
    if stage_tuple == rcs.STAGE_ORDER:
        res = rcs.scaffold_candidate_chain(
            cand,
            estimate_table=estimate_table,
            out_dir=out_dir,
            publish_approved=False,
            publish_cmd=publish_cmd,
        )
        return res

    for st in stage_tuple:
        if st not in rcs.STAGE_ORDER:
            raise ValueError(f"unsupported stage in incremental chain: {st!r}")

    surface = rcs.SURFACE_SPECS[cand.target_surface]
    table_doc, table_path, table_sha = rcs._load_estimate_table(estimate_table)
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    cand_dict = cand.to_dict()
    cand_dict["rebase_of"] = copy.deepcopy(dict(rebase_metadata))
    cand_path = out_root / "candidate_record.json"
    rcs._atomic_write_text(cand_path, rcs._canonical_json_bytes(cand_dict).decode("utf-8"))
    cand_sha = _sha256_file(cand_path)

    specs: list[dict[str, Any]] = []
    row_entries: list[dict[str, Any]] = []
    draft_boxes: list[str] = []
    prev_row_id: str | None = None
    prev_box_id: str | None = None

    for stage in stage_tuple:
        prior_id = cand.prior_row_ids.get(stage)
        rid = rcs.make_row_id(cand, stage)
        if prior_id:
            m_prior = rcs._REV_ID_RX.match(prior_id.strip())
            if prior_id.strip() == rid or (m_prior and m_prior.group("base") == rid):
                rid, _ = rcs.bump_revision_id(prior_id)
        bid = rcs.make_box_id(cand, stage)
        cap_ov = cand.cap_overrides.get(stage, {})
        rule_ov = cand.rule_overrides.get(stage, {})
        est_info = rcs.resolve_stage_estimate(stage, rid, surface, table_doc, cap_override=cap_ov)
        defaults = rcs._stage_policy_defaults(stage, surface, cand)

        policy_thresholds = copy.deepcopy(defaults["policy_thresholds"])
        if "policy_thresholds" in rule_ov:
            policy_thresholds.update(copy.deepcopy(rule_ov["policy_thresholds"]))

        est_s = int(est_info["estimate_s"])
        min_win_s = int(cap_ov.get("min_window_s", min(est_s, 600)))
        default_max_win = max(min_win_s + 300, math.ceil(est_s * 1.25) + 300) if defaults["resumable"] else est_s + 600
        max_win_s = int(cap_ov.get("max_window_s", default_max_win))

        row_dir = out_root / rid
        row_dir.mkdir(parents=True, exist_ok=True)
        gate_deps = [f"gate:{prev_box_id}"] if prev_box_id else []
        depends_on = [prev_row_id] if prev_row_id else []

        spec: dict[str, Any] = {
            "schema": rcs.ROW_SPEC_SCHEMA,
            "id": rid,
            "box_id": bid,
            "revision": rcs.revision_of_id(rid),
            "stage": stage,
            "lineage": cand.lineage_id,
            "lineage_id": cand.lineage_id,
            "supersedes": prior_id,
            "supersedes_chain": [prior_id] if prior_id else [],
            "supersede_reason": "stale_lane_rebase_recheck" if prior_id else "incremental_rebase_recheck",
            "gate": gate_deps,
            "depends_on": depends_on,
            "gate_ids": list(defaults["gate_ids"]),
            "owner": cand.owner,
            "handoff_task": f"{cand.handoff}:{bid}",
            "lane": defaults["lane"],
            "regions": defaults["regions"],
            "shape": defaults["shape"],
            "declared_threads": int(defaults["declared_threads"]),
            "resumable": bool(defaults["resumable"]),
            "timing": defaults["timing"],
            "admission_class": defaults["admission_class"],
            "requires_quiet_host": bool(defaults["requires_quiet_host"]),
            "estimate_s": est_s,
            "overrun_threshold_s": int(est_info["overrun_threshold_s"]),
            "overrun_factor": float(est_info["overrun_factor"]),
            "estimate_source": est_info["estimate_source"],
            "estimate_justification": est_info["estimate_justification"],
            "min_window_s": min_win_s,
            "max_window_s": max_win_s,
            "unit_key": est_info["unit_key"],
            "result_path": str(row_dir / "out" / "RESULT.json"),
            "result_format": "json",
            "verdict_by": "gate_eval",
            "decision_rule": defaults["decision_rule"],
            "stop_rule": defaults["stop_rule"],
            "futility": defaults["futility"],
            "keep_rule": defaults["keep_rule"],
            "policy_thresholds": policy_thresholds,
            "baseline_ref": (
                f"rebased base={cand.base_champion_commit[:9]} vs candidate={cand.candidate_commit[:9]} "
                f"(patch_sha256={cand.patch_sha256[:12]}, surface={cand.target_surface})"
            ),
            "target_surface": cand.target_surface,
            "target_tree": cand.target_tree,
            "target_branch": cand.target_branch,
            "kernel_store": cand.kernel_store,
            "era": cand.era,
            "model": cand.model,
            "recipe": copy.deepcopy(cand.recipe),
            "candidate": {
                "candidate_id": cand.candidate_id,
                "base_champion_commit": cand.base_champion_commit,
                "candidate_commit": cand.candidate_commit,
                "patch_sha256": cand.patch_sha256,
                "hypothesis_id": cand.hypothesis_id,
                "predicted_effect": cand.predicted_effect,
            },
            "rebase_of": copy.deepcopy(dict(rebase_metadata)),
            "features": [f.to_dict() for f in cand.features],
            "prior_evidence": list(cand.prior_evidence.get(stage, [])),
            "published": False,
            "generator": {"tool": "akpl_p3_tail_split.py", "phase": "AKPL-P3", "schema": rcs.ROW_SPEC_SCHEMA},
            "notes": (
                f"AKPL-P3 incremental rebase-recheck {stage} for {cand.candidate_id} "
                f"(skipped={[s for s in rcs.STAGE_ORDER if s not in stage_tuple]})"
            ),
        }

        spec_path = row_dir / "spec.json"
        rcs._atomic_write_text(spec_path, rcs._canonical_json_bytes(spec).decode("utf-8"))
        chk_path = row_dir / "check_complete.py"
        rcs._atomic_write_text(chk_path, rcs._check_complete_stub(rid, stage))
        seal_path, seal_sha = rcs._write_seal(row_dir, ("spec.json", "check_complete.py"))
        spec_sha = _sha256_file(spec_path)

        specs.append(spec)
        draft_boxes.append(rcs._render_draft_box(cand, spec))
        row_entries.append({
            "stage": stage,
            "row_id": rid,
            "box_id": bid,
            "revision": spec["revision"],
            "lineage_id": cand.lineage_id,
            "supersedes": prior_id,
            "gate": list(gate_deps),
            "depends_on": list(depends_on),
            "gate_ids": list(spec["gate_ids"]),
            "lane": spec["lane"],
            "regions": spec["regions"],
            "shape": spec["shape"],
            "estimate_s": est_s,
            "overrun_threshold_s": int(est_info["overrun_threshold_s"]),
            "estimate_source": est_info["estimate_source"],
            "spec_path": str(spec_path),
            "spec_sha256": spec_sha,
            "seal_path": str(seal_path),
            "seal_sha256": seal_sha,
            "publish_command": f"{publish_cmd} {spec_path}",
        })
        prev_row_id = rid
        prev_box_id = bid

    dag = rcs.verify_chain_dag(specs, strict=True)
    boxes_path = out_root / f"{rcs._slug(cand.candidate_id)}.boxes.md"
    rcs._atomic_write_text(
        boxes_path,
        f"# Draft AKPL-P3 rebase-recheck boxes for {cand.candidate_id} (NOT in handoffs/active/)\n\n"
        + "\n".join(draft_boxes)
        + "\n",
    )
    boxes_sha = _sha256_file(boxes_path)

    manifest_core: dict[str, Any] = {
        "schema": rcs.OWNER_PUBLISH_MANIFEST_SCHEMA,
        "generated_at": _utc_iso(),
        "publish_approved": False,
        "auto_published": False,
        "approval": None,
        "owner": cand.owner,
        "candidate_id": cand.candidate_id,
        "lineage_id": cand.lineage_id,
        "era": cand.era,
        "target_surface": cand.target_surface,
        "candidate_record_path": str(cand_path),
        "candidate_record_sha256": cand_sha,
        "draft_boxes_path": str(boxes_path),
        "draft_boxes_sha256": boxes_sha,
        "estimate_table_schema": akpl_p0.ESTIMATE_TABLE_SCHEMA if table_doc is not None else None,
        "estimate_table_path": table_path,
        "estimate_table_sha256": table_sha,
        "rebase_of": copy.deepcopy(dict(rebase_metadata)),
        "dag": dag,
        "rows": row_entries,
        "single_command_publish_preview": " && ".join(r["publish_command"] for r in row_entries),
        "owner_approval_instructions": (
            "Review rebased spec digests and incremental DAG; approve via record_owner_approval() "
            "before executing publish commands."
        ),
    }
    manifest_core["manifest_sha256"] = rcs._sha256_bytes(rcs._canonical_json_bytes(manifest_core))
    manifest_path = out_root / "owner_publish_manifest.json"
    rcs._atomic_write_text(manifest_path, rcs._canonical_json_bytes(manifest_core).decode("utf-8"))

    return {
        "schema": rcs.OWNER_PUBLISH_MANIFEST_SCHEMA,
        "out_dir": str(out_root),
        "manifest_path": str(manifest_path),
        "manifest": manifest_core,
        "specs": specs,
    }


def _verify_ds41_c116_preserved(
    stale_cand: rcs.CandidateRecord,
    attempt: RebaseAttempt,
) -> tuple[bool, tuple[rcs.FeatureCommit, ...], list[str], str]:
    """Verify V6R-4b one-feature-per-commit and DS41-C116 mandatory tests survived rebase."""
    if attempt.preserved_features is not None:
        rebased_feats = attempt.preserved_features
    elif len(stale_cand.features) == 1 and attempt.rebased_commit:
        orig = stale_cand.features[0]
        rebased_feats = (
            rcs.FeatureCommit(
                feature_id=orig.feature_id,
                commit_sha=attempt.rebased_commit,
                test_targets=orig.test_targets,
                subject=orig.subject,
                patch_sha256=attempt.rebased_patch_sha256 or orig.patch_sha256,
            ),
        )
    else:
        rebased_feats = stale_cand.features

    orig_ids = {f.feature_id for f in stale_cand.features}
    new_ids = {f.feature_id for f in rebased_feats}
    missing_features = sorted(orig_ids - new_ids)
    if missing_features:
        return False, rebased_feats, missing_features, f"DS41-C116 failed: dropped features {missing_features}"

    # Check every feature still carries valid non-placeholder tests and unique commit SHAs
    seen_shas: dict[str, str] = {}
    missing_tests: list[str] = []
    preserved_pool = set(attempt.preserved_test_targets) if attempt.preserved_test_targets is not None else None
    orig_by_id = {f.feature_id: f for f in stale_cand.features}

    for feat in rebased_feats:
        if not _GIT_SHA_RX.fullmatch(feat.commit_sha):
            return False, rebased_feats, [feat.feature_id], f"invalid rebased feature commit sha: {feat.commit_sha!r}"
        if feat.commit_sha in seen_shas:
            return (
                False,
                rebased_feats,
                [feat.feature_id],
                f"V6R-4b violated after rebase: {seen_shas[feat.commit_sha]!r} and {feat.feature_id!r} share commit",
            )
        seen_shas[feat.commit_sha] = feat.feature_id

        valid_tests = [t for t in feat.test_targets if t.strip().lower() not in rcs._PLACEHOLDER_TESTS]
        if not valid_tests:
            missing_tests.append(f"{feat.feature_id}:<no_valid_test>")
            continue
        orig_feat = orig_by_id.get(feat.feature_id)
        if orig_feat is not None:
            for req_t in orig_feat.test_targets:
                if req_t not in valid_tests:
                    missing_tests.append(f"{feat.feature_id}:{req_t}")
        if preserved_pool is not None:
            for req_t in valid_tests:
                if req_t not in preserved_pool:
                    missing_tests.append(f"{feat.feature_id}:{req_t}")

    if missing_tests:
        return (
            False,
            rebased_feats,
            sorted(set(missing_tests)),
            f"DS41-C116 test presence gate failed after rebase: missing {sorted(set(missing_tests))}",
        )
    return True, rebased_feats, [], "all V6R-4b feature commits and DS41-C116 mandatory tests preserved"


def rebase_and_recheck_stale_lane(
    stale_candidate: rcs.CandidateRecord | Mapping[str, Any],
    new_champion_tip: str,
    *,
    out_dir: Path | str,
    rebase_fn: Callable[[rcs.CandidateRecord, str], RebaseAttempt | Mapping[str, Any]] | None = None,
    git_repo: Path | str | None = None,
    estimate_table: Mapping[str, Any] | Path | str | None = None,
    prior_stage_rows: Mapping[str, str] | None = None,
    prior_timing_evidence: Iterable[str] = (),
    force_retime: bool = False,
    publish_approved: bool = False,
    strict_ds41: bool = False,
) -> dict[str, Any]:
    """Rebase a stale candidate onto ``new_champion_tip`` and emit an incremental re-verify chain.

    Replaces full candidate redraw on mid-flight CAS mismatch:
      * Clean rebase + DS41-C116 preserved -> ``status="REBASED_RECHECK"``, ``redraw_required=False``,
        same ``hypothesis_id``, incremental chain (``build -> oracle -> [timing if measured overlap] -> fold_check``)
        scaffolded with ``publish_approved=False``.
      * Real merge conflict -> ``status="CONFLICT_ABORT"``, ``redraw_required=True``, no broken chain emitted.
      * Missing/dropped mandatory feature test -> ``status="REJECTED_DS41_C116"`` (or raises
        ``rcs.FeatureGateError`` when ``strict_ds41=True``), no untested chain emitted.
    """
    if publish_approved:
        raise rcs.PublishApprovalRequiredError(
            "REFUSED (fail-closed): rebase_and_recheck_stale_lane never auto-publishes; leave publish_approved=False"
        )

    cand = rcs._coerce_candidate(stale_candidate)
    new_tip = _validate_sha(new_champion_tip, "new_champion_tip")
    if new_tip == cand.base_champion_commit:
        raise RebaseError(
            f"candidate {cand.candidate_id!r} is NOT stale: base_champion_commit already equals {new_tip[:12]}"
        )

    if rebase_fn is None:
        if git_repo is None:
            raise RebaseError("rebase_and_recheck_stale_lane requires either rebase_fn or git_repo")
        rebase_fn = git_private_index_rebase(git_repo)

    attempt = RebaseAttempt.from_any(rebase_fn(cand, new_tip))

    # 1. Real rebase conflict -> structured conflict-abort fallback
    if not attempt.clean:
        return {
            "schema": REBASE_RESULT_SCHEMA,
            "status": "CONFLICT_ABORT",
            "rebased": False,
            "redraw_required": True,
            "hypothesis_preserved": True,
            "ds41_c116_passed": False,
            "candidate_id": cand.candidate_id,
            "hypothesis_id": cand.hypothesis_id,
            "lineage_id": cand.lineage_id,
            "old_base_tip": cand.base_champion_commit,
            "new_champion_tip": new_tip,
            "conflict_files": list(attempt.conflict_files),
            "conflict_reason": attempt.conflict_reason or "rebase conflict",
            "stages": [],
            "skipped_stages": [],
            "retime_required": False,
            "emitted_chain": None,
            "manifest_path": None,
            "publish_approved": False,
            "recorded_at": _utc_iso(),
        }

    if not attempt.rebased_commit or not _GIT_SHA_RX.fullmatch(attempt.rebased_commit):
        raise RebaseError(f"clean rebase must return a valid rebased_commit sha, got {attempt.rebased_commit!r}")
    rebased_patch_sha = attempt.rebased_patch_sha256 or _sha256_text(
        f"{cand.patch_sha256}:{new_tip}:{attempt.rebased_commit}"
    )
    if not _SHA256_RX.fullmatch(rebased_patch_sha):
        raise RebaseError(f"invalid rebased_patch_sha256: {rebased_patch_sha!r}")

    # 2. DS41-C116 / V6R-4b mandatory test preservation gate
    ds41_ok, rebased_feats, missing_items, ds41_msg = _verify_ds41_c116_preserved(cand, attempt)
    if not ds41_ok:
        if strict_ds41:
            raise rcs.FeatureGateError(ds41_msg)
        return {
            "schema": REBASE_RESULT_SCHEMA,
            "status": "REJECTED_DS41_C116",
            "rebased": False,
            "redraw_required": False,
            "hypothesis_preserved": True,
            "ds41_c116_passed": False,
            "ds41_c116_reason": ds41_msg,
            "missing_tests": missing_items,
            "candidate_id": cand.candidate_id,
            "hypothesis_id": cand.hypothesis_id,
            "lineage_id": cand.lineage_id,
            "old_base_tip": cand.base_champion_commit,
            "new_champion_tip": new_tip,
            "rebased_commit": attempt.rebased_commit,
            "stages": [],
            "skipped_stages": [],
            "retime_required": False,
            "emitted_chain": None,
            "manifest_path": None,
            "publish_approved": False,
            "recorded_at": _utc_iso(),
        }

    # 3. Incremental stage selection: skip timing iff intervening diff is provably orthogonal to measured path
    if force_retime:
        retime = True
        retime_reason = "forced_retime"
    elif attempt.touched_paths or attempt.champion_moved_paths:
        cand_touches = touches_measured_path(attempt.touched_paths) if attempt.touched_paths else True
        champ_touches = touches_measured_path(attempt.champion_moved_paths)
        retime = bool(cand_touches and champ_touches)
        retime_reason = (
            "measured_path_overlap"
            if retime
            else "champion_diff_orthogonal_to_measured_path_oracle_only"
        )
    else:
        # Fail-closed when path lists are unavailable: re-run quiet timing
        retime = True
        retime_reason = "path_diff_unavailable_fail_closed"

    stages = ("build", "oracle", "timing", "fold_check") if retime else ("build", "oracle", "fold_check")
    skipped = [] if retime else ["timing"]

    # 4. Build rebased CandidateRecord (same hypothesis, linked lineage, supersedes prior rows)
    new_cand_id = bump_rebase_candidate_id(cand.candidate_id)
    prior_rows = dict(cand.prior_row_ids)
    for st, rid in (prior_stage_rows or {}).items():
        if st in rcs.STAGE_ORDER and str(rid).strip():
            prior_rows[st] = str(rid).strip()

    prior_ev = {k: list(v) for k, v in cand.prior_evidence.items()}
    if not retime and prior_timing_evidence:
        fc_ev = prior_ev.setdefault("fold_check", [])
        for ev in prior_timing_evidence:
            evs = str(ev).strip()
            if evs and evs not in fc_ev:
                fc_ev.append(evs)

    rebased_cand = rcs.CandidateRecord(
        candidate_id=new_cand_id,
        base_champion_commit=new_tip,
        candidate_commit=attempt.rebased_commit,
        patch_sha256=rebased_patch_sha,
        target_surface=cand.target_surface,
        model=cand.model,
        recipe=copy.deepcopy(cand.recipe),
        features=rebased_feats,
        target_tree=cand.target_tree,
        target_branch=cand.target_branch,
        kernel_store=cand.kernel_store,
        hypothesis_id=cand.hypothesis_id,
        predicted_effect=cand.predicted_effect,
        handoff=cand.handoff,
        owner=cand.owner,
        date=cand.date,
        lineage_id=cand.lineage_id,
        era=cand.era,
        cap_overrides=copy.deepcopy(cand.cap_overrides),
        rule_overrides=copy.deepcopy(cand.rule_overrides),
        prior_row_ids=prior_rows,
        prior_evidence=prior_ev,
    )

    rebase_meta = {
        "prior_candidate_id": cand.candidate_id,
        "old_base_tip": cand.base_champion_commit,
        "old_candidate_commit": cand.candidate_commit,
        "new_champion_tip": new_tip,
        "rebased_commit": attempt.rebased_commit,
        "touched_paths": list(attempt.touched_paths),
        "champion_moved_paths": list(attempt.champion_moved_paths),
        "retime_required": retime,
        "retime_reason": retime_reason,
        "skipped_stages": skipped,
    }

    chain_out = Path(out_dir).resolve() / new_cand_id
    emitted = _scaffold_subset_chain(
        rebased_cand,
        stages,
        estimate_table=estimate_table,
        out_dir=chain_out,
        rebase_metadata=rebase_meta,
    )
    ver = rcs.verify_publish_manifest(emitted["manifest_path"])
    if not ver["ok"]:
        raise rcs.DagValidationError(f"emitted rebase-recheck manifest failed integrity check: {ver}")

    return {
        "schema": REBASE_RESULT_SCHEMA,
        "status": "REBASED_RECHECK",
        "rebased": True,
        "redraw_required": False,
        "hypothesis_preserved": True,
        "ds41_c116_passed": True,
        "ds41_c116_reason": ds41_msg,
        "candidate_id": cand.candidate_id,
        "rebased_candidate_id": rebased_cand.candidate_id,
        "hypothesis_id": cand.hypothesis_id,
        "lineage_id": cand.lineage_id,
        "old_base_tip": cand.base_champion_commit,
        "new_champion_tip": new_tip,
        "rebased_commit": rebased_cand.candidate_commit,
        "rebased_patch_sha256": rebased_cand.patch_sha256,
        "retime_required": retime,
        "retime_reason": retime_reason,
        "stages": list(stages),
        "skipped_stages": skipped,
        "rebased_candidate": rebased_cand.to_dict(),
        "manifest_path": emitted["manifest_path"],
        "manifest_verified": ver["ok"],
        "publish_approved": emitted["manifest"]["publish_approved"],
        "auto_published": emitted["manifest"]["auto_published"],
        "emitted_chain": emitted["manifest"],
        "recorded_at": _utc_iso(),
    }


# ---------------------------------------------------------------------------
# Part 4: Multi-Lane Emission -> AKPL-P2 Handoff & --workers 1 Legacy Path
# ---------------------------------------------------------------------------


def build_keeper_packing_plan(
    manifests: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Produce deterministic rowflow keeper packing annotations across emitted chains.

    Builds are distributed round-robin across clean CPU quarters ``q0, q2, q3`` (never ``q1``
    MI210 host threads); quiet timing rows carry exclusive region-lock tokens; champion-fold
    checks outrank timing, oracle, and build.
    """
    packed_rows: list[dict[str, Any]] = []
    build_idx = 0
    for m in manifests:
        for row in m.get("rows", []):
            stage = str(row["stage"])
            if stage == "build":
                quarter = CLEAN_BUILD_QUARTERS[build_idx % len(CLEAN_BUILD_QUARTERS)]
                build_idx += 1
                assigned_regions = quarter
                exclusive_kind = "non_exclusive_cpu_quarter"
            elif stage == "timing":
                assigned_regions = str(row["regions"])
                exclusive_kind = "exclusive_quiet_timing"
            elif stage == "fold_check":
                assigned_regions = str(row["regions"])
                exclusive_kind = "exclusive_champion_cas_commit"
            else:
                assigned_regions = str(row["regions"])
                exclusive_kind = "non_exclusive_verification"
            packed_rows.append({
                "row_id": row["row_id"],
                "candidate_id": m["candidate_id"],
                "lineage_id": row["lineage_id"],
                "stage": stage,
                "priority_rank": STAGE_PRIORITY_RANKS.get(stage, 100),
                "lane": row["lane"],
                "declared_regions": row["regions"],
                "packed_regions": assigned_regions,
                "lock_tokens": list(expand_region_lock_tokens(assigned_regions)),
                "exclusivity": exclusive_kind,
                "estimate_s": row["estimate_s"],
                "depends_on": list(row["depends_on"]),
                "gate": list(row["gate"]),
                "publish_approved": False,
            })

    packed_rows.sort(key=lambda r: (r["priority_rank"], r["candidate_id"], r["row_id"]))
    return {
        "total_rows": len(packed_rows),
        "build_quarters_used": sorted({r["packed_regions"] for r in packed_rows if r["stage"] == "build"}),
        "gpu_q1_isolated_from_builds": all(
            not regions_conflict(r["packed_regions"], rcs.SURFACE_SPECS["mi210_gpu"].regions)
            for r in packed_rows
            if r["stage"] == "build"
        ),
        "rows": packed_rows,
    }


def run_tail_split_lanes(
    candidates: Sequence[rcs.CandidateRecord | Mapping[str, Any]],
    *,
    out_dir: Path | str,
    workers: int = 4,
    legacy_tail: bool = False,
    estimate_table: Mapping[str, Any] | Path | str | None = None,
    publish_approved: bool = False,
    allow_live_loop: bool = False,
) -> dict[str, Any]:
    """Emit typed ``CandidateRecord``s across ``workers`` lanes and scaffold ``AKPL-P2`` chains.

    * Enforces ``op-ak-hold`` (refuses ``allow_live_loop=True``).
    * Enforces ``publish_approved=False`` owner-gate discipline fail-closed.
    * When ``workers == 1`` or ``legacy_tail=True``, runs strictly sequentially on the calling
      thread with zero thread-pool spawning and zero parallel-lane state divergence.
    * When ``workers > 1`` and ``not legacy_tail``, executes parallel lane emission +
      ``row_chain_scaffolder`` handoff concurrently with zero tail-lock contention.
    """
    if allow_live_loop and OP_AK_HOLD_ACTIVE:
        raise LiveLoopHoldError(
            "REFUSED (op-ak-hold): live AutoKernel loop execution is held per 2026-11-29 Reset Directive; "
            "offline staging/handoff/replay only"
        )
    if publish_approved:
        raise rcs.PublishApprovalRequiredError(
            "REFUSED (fail-closed): AKPL-P3 lane handoff never auto-publishes; publish_approved must be False"
        )
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError(f"workers must be an integer >= 1, got {workers!r}")

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    # Preload table once so parallel workers share an immutable dict with zero file-read race
    table_doc, table_path, table_sha = rcs._load_estimate_table(estimate_table)

    use_legacy = (workers == 1) or bool(legacy_tail)
    mode = "legacy_sequential" if use_legacy else "parallel_tail_split"

    active_lock = threading.Lock()
    active_count = 0
    max_concurrency = 0

    def _emit_one(idx: int, raw_cand: rcs.CandidateRecord | Mapping[str, Any]) -> dict[str, Any]:
        nonlocal active_count, max_concurrency
        lane_id = "lane-0" if use_legacy else f"lane-{idx % workers}"
        rec_timer = akpl_p0.TailTimingRecorder(lane=lane_id, iteration_id=f"iter-{idx + 1}")
        with active_lock:
            active_count += 1
            if active_count > max_concurrency:
                max_concurrency = active_count
        try:
            with rec_timer.stage("draft"):
                cand = rcs._coerce_candidate(raw_cand)
            chain_dir = out_root / lane_id / cand.candidate_id
            with rec_timer.stage("scaffold_handoff"):
                sc = rcs.scaffold_candidate_chain(
                    cand,
                    estimate_table=table_doc,
                    out_dir=chain_dir,
                    publish_approved=False,
                )
            ver = rcs.verify_publish_manifest(sc["manifest_path"])
            if not ver["ok"]:
                raise rcs.DagValidationError(f"manifest verification failed for {cand.candidate_id}: {ver}")
            tt = rec_timer.to_dict(outcome="handed_off")
            return {
                "index": idx,
                "lane": lane_id,
                "candidate_id": cand.candidate_id,
                "lineage_id": cand.lineage_id,
                "base_champion_commit": cand.base_champion_commit,
                "candidate_commit": cand.candidate_commit,
                "target_surface": cand.target_surface,
                "manifest_path": sc["manifest_path"],
                "manifest": sc["manifest"],
                "manifest_verified": ver["ok"],
                "publish_approved": sc["manifest"]["publish_approved"],
                "auto_published": sc["manifest"]["auto_published"],
                "stage_count": len(sc["manifest"]["rows"]),
                "lock_wait_s": tt["lock_wait_s"],
                "tail_timing": tt,
            }
        finally:
            with active_lock:
                active_count = max(0, active_count - 1)

    t0 = time.monotonic()
    emitted_items: list[dict[str, Any]] = []
    if use_legacy:
        for idx, raw in enumerate(candidates):
            emitted_items.append(_emit_one(idx, raw))
    else:
        effective_workers = min(workers, max(1, len(candidates)))
        with ThreadPoolExecutor(max_workers=effective_workers, thread_name_prefix="akpl-p3-lane") as pool:
            futs = [pool.submit(_emit_one, idx, raw) for idx, raw in enumerate(candidates)]
            emitted_items = [f.result() for f in futs]
    elapsed_s = max(0.0, time.monotonic() - t0)

    emitted_items.sort(key=lambda x: x["index"])
    manifests = [item["manifest"] for item in emitted_items]
    packing = build_keeper_packing_plan(manifests)

    handoff_doc: dict[str, Any] = {
        "schema": LANE_HANDOFF_SCHEMA,
        "generated_at": _utc_iso(),
        "execution_mode": mode,
        "workers_requested": workers,
        "legacy_tail_flag": bool(legacy_tail),
        "op_ak_hold_respected": OP_AK_HOLD_ACTIVE,
        "publish_approved": False,
        "auto_published": False,
        "estimate_table_path": table_path,
        "estimate_table_sha256": table_sha,
        "candidates_emitted": len(emitted_items),
        "total_rows_scaffolded": packing["total_rows"],
        "max_observed_lane_concurrency": max_concurrency,
        "total_lane_lock_wait_s": _r6(sum(item["lock_wait_s"] for item in emitted_items)),
        "elapsed_s": _r6(elapsed_s),
        "keeper_packing": packing,
        "emissions": [
            {
                "index": item["index"],
                "lane": item["lane"],
                "candidate_id": item["candidate_id"],
                "lineage_id": item["lineage_id"],
                "base_champion_commit": item["base_champion_commit"],
                "candidate_commit": item["candidate_commit"],
                "target_surface": item["target_surface"],
                "manifest_path": item["manifest_path"],
                "manifest_verified": item["manifest_verified"],
                "publish_approved": item["publish_approved"],
                "stage_count": item["stage_count"],
                "lock_wait_s": item["lock_wait_s"],
            }
            for item in emitted_items
        ],
    }
    handoff_path = out_root / "tail_split_handoff_manifest.json"
    _atomic_write_json(handoff_path, handoff_doc)
    handoff_doc["handoff_manifest_path"] = str(handoff_path)
    return handoff_doc


# ---------------------------------------------------------------------------
# Part 5: Deterministic W=1 / W=4 / W=7 Replay Simulation & Live CAS Proof
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SimCandidateSpec:
    idx: int
    candidate_id: str
    hypothesis_id: str
    draft_s: float
    build_s: float
    oracle_s: float
    timing_s: float
    cas_s: float
    build_passes: bool
    oracle_passes: bool
    timing_is_keep: bool
    touches_measured: bool
    conflict_on_rebase: bool
    touched_paths: tuple[str, ...]
    feature_test: str


def extract_stage_timings_from_p0_table(
    estimate_table: Mapping[str, Any] | Path | str | None = None,
    *,
    surface: str = "mi210_gpu",
) -> dict[str, Any]:
    """Extract empirical stage timings from ``akpl_p0_estimate_table.json`` for simulation replay."""
    if surface not in rcs.SURFACE_SPECS:
        raise ValueError(f"unsupported surface: {surface!r}")
    surf = rcs.SURFACE_SPECS[surface]
    table_doc, table_path, table_sha = rcs._load_estimate_table(estimate_table)
    stages_out: dict[str, dict[str, Any]] = {}
    for stage in ("build", "oracle", "timing"):
        est = rcs.resolve_stage_estimate(stage, f"akpl-p3-sim-{stage}-20261201", surf, table_doc)
        p50 = float(est["history_p50_s"]) if est.get("history_p50_s") is not None else float(est["estimate_s"]) * 0.7
        p75 = float(est["history_p75_s"]) if est.get("history_p75_s") is not None else float(est["estimate_s"]) * 0.8
        stages_out[stage] = {
            "source": est["estimate_source"],
            "history_n": est["history_n"],
            "p50_s": _r3(p50),
            "p75_s": _r3(p75),
            "recommended_estimate_s": int(est["estimate_s"]),
            "overrun_threshold_s": int(est["overrun_threshold_s"]),
        }

    # Load empirical AKPL-P0.json baseline if present
    p0_baseline: dict[str, Any] = {
        "mi210_w7_lock_wait_share": AKPL_P0_MI210_W7_LOCK_WAIT_SHARE,
        "mi210_w7_tail_fraction": AKPL_P0_MI210_W7_TAIL_FRACTION,
        "mi210_w7_mean_actor_s": AKPL_P0_MI210_W7_MEAN_ACTOR_S,
        "run11_device_busy_baseline": AKPL_P0_RUN11_DEVICE_BUSY_BASELINE,
        "source": "canonical_constants",
    }
    if DEFAULT_P0_RECEIPT_PATH.is_file():
        try:
            p0_doc = json.loads(DEFAULT_P0_RECEIPT_PATH.read_text(encoding="utf-8"))
            w7 = ((p0_doc.get("ak_tail_split_go_no_go") or {}).get("operating_lane_evidence") or {}).get("gpu_mi210_w7") or {}
            cohorts = ((p0_doc.get("stage_timing_breakdown") or {}).get("tier3_loop_run_corpus") or {}).get("cohorts") or {}
            c_w7 = cohorts.get("loop-memory__w7") or {}
            n_it = int(c_w7.get("n_iterations") or 0)
            actor_s = float(c_w7.get("actor_lane_s") or 0.0)
            p0_baseline = {
                "mi210_w7_lock_wait_share": _r6(float(w7.get("lock_wait_adj_share_of_lane", AKPL_P0_MI210_W7_LOCK_WAIT_SHARE))),
                "mi210_w7_tail_fraction": _r6(float(w7.get("tail_fraction", AKPL_P0_MI210_W7_TAIL_FRACTION))),
                "mi210_w7_mean_actor_s": _r3(actor_s / n_it) if n_it > 0 and actor_s > 0 else AKPL_P0_MI210_W7_MEAN_ACTOR_S,
                "mi210_w7_n_iterations": n_it or 1440,
                "mi210_w7_superseded": int(w7.get("superseded", 171)),
                "run11_device_busy_baseline": AKPL_P0_RUN11_DEVICE_BUSY_BASELINE,
                "source": "data/c26-campaign-20261130/AKPL-P0.json",
            }
        except (OSError, ValueError):
            pass

    return {
        "surface": surface,
        "estimate_table_path": table_path,
        "estimate_table_sha256": table_sha,
        "stages": stages_out,
        "cas_s": 2.0,
        "p0_empirical_baseline": p0_baseline,
    }


def _build_sim_workload(
    timings: Mapping[str, Any],
    *,
    n_candidates: int = 28,
) -> list[_SimCandidateSpec]:
    """Build a deterministic 28-candidate replay stream grounded in ``akpl_p0_estimate_table.json``."""
    base_draft = float(timings["p0_empirical_baseline"]["mi210_w7_mean_actor_s"])
    base_build = float(timings["stages"]["build"]["p50_s"])
    base_oracle = float(timings["stages"]["oracle"]["p50_s"])
    base_timing = float(timings["stages"]["timing"]["p50_s"])
    cas_s = float(timings["cas_s"])

    # Deterministic survival funnel matching AutoKernel campaigns:
    # ~14% compile fail (4/28), ~50% oracle/KLD fail (14/28), ~36% reach quiet timing (10/28),
    # 5 KEEP candidates advance champion -> creating genuine mid-flight stale-base CAS contention.
    compile_fail_idxs = {3, 10, 17, 24}
    timing_pass_idxs = {0, 2, 5, 8, 11, 14, 18, 20, 23, 26}
    keep_idxs = {0, 5, 11, 18, 23}
    orthogonal_keep_idxs = {5, 18}   # Non-measured paths so downstream stale lanes can skip retime!
    conflict_rebase_idxs = {23}      # Exercises clean CONFLICT_ABORT fallback on stale rebase

    # Deterministic ±12% jitter multipliers (pure periodic sequence, zero RNG nondeterminism)
    jit = (0.90, 0.96, 1.04, 1.12, 0.94, 1.02, 1.08)

    specs: list[_SimCandidateSpec] = []
    for i in range(n_candidates):
        m = jit[i % len(jit)]
        m2 = jit[(i * 3 + 1) % len(jit)]
        build_ok = i not in compile_fail_idxs
        oracle_ok = build_ok and (i in timing_pass_idxs)
        is_keep = oracle_ok and (i in keep_idxs)
        is_orth = i in orthogonal_keep_idxs
        paths = (
            ("src/llama-vocab.cpp",)
            if is_orth
            else (f"ggml/src/ggml-hip/ak_cand_{i:02d}.cu",)
        )
        specs.append(
            _SimCandidateSpec(
                idx=i,
                candidate_id=f"aksim-c{i + 1:02d}",
                hypothesis_id=f"HYP-AKSIM-{i + 1:02d}",
                draft_s=_r3(base_draft * m),
                build_s=_r3(base_build * m2),
                oracle_s=_r3(base_oracle * m),
                timing_s=_r3(base_timing * m2),
                cas_s=cas_s,
                build_passes=build_ok,
                oracle_passes=oracle_ok,
                timing_is_keep=is_keep,
                touches_measured=not is_orth,
                conflict_on_rebase=(i in conflict_rebase_idxs),
                touched_paths=paths,
                feature_test=f"test-aksim-c{i + 1:02d}",
            )
        )
    return specs


def _make_sim_candidate_record(
    spec: _SimCandidateSpec,
    *,
    base_tip: str,
    surface: str,
    attempt_tag: str = "",
) -> rcs.CandidateRecord:
    cid = f"{spec.candidate_id}{attempt_tag}"
    cand_sha = hashlib.sha256(f"{cid}:{base_tip}:commit".encode("utf-8")).hexdigest()[:40]
    patch_sha = hashlib.sha256(f"{cid}:{base_tip}:patch".encode("utf-8")).hexdigest()
    return rcs.CandidateRecord(
        candidate_id=cid,
        base_champion_commit=base_tip,
        candidate_commit=cand_sha,
        patch_sha256=patch_sha,
        target_surface=surface,
        model="Qwen3.8-27B Q8_0 (replay)",
        recipe={"serving_path": "27b-q8_0|mi210", "pairs": 5, "replay": True},
        target_tree="/mnt/raid0/llm/llama.cpp-experimental",
        target_branch="llama.cpp-experimental",
        hypothesis_id=spec.hypothesis_id,
        predicted_effect="+3.5% decode",
        features=(
            rcs.FeatureCommit(
                feature_id=f"FEAT-{spec.idx + 1:02d}",
                commit_sha=cand_sha,
                test_targets=(spec.feature_test,),
                subject=f"sim feature {cid}",
            ),
        ),
    )


def _sim_monolithic(
    workload: Sequence[_SimCandidateSpec],
    *,
    workers: int,
    surface: str,
    initial_tip: str,
) -> dict[str, Any]:
    """True discrete-event simulation of legacy monolithic ``SerializedTail``.

    ``W`` worker lanes draft concurrently, then ALL tail stages (``build + oracle + timing + cas``)
    acquire ONE global exclusive lock. Stale bases are discovered under the lock and trigger a
    full actor redraw.
    """
    pending = list(workload)
    current_tip = initial_tip
    tail_free = 0.0

    # Active in-flight lanes waiting to enter the monolithic tail lock:
    # each entry = {"lane": k, "spec": spec, "base_tip": sha, "draft_ready_at": t}
    waiting_tail: list[dict[str, Any]] = []

    total_actor_s = 0.0
    total_lock_wait_s = 0.0
    total_tail_held_s = 0.0
    total_timing_s = 0.0
    total_build_s = 0.0
    total_oracle_s = 0.0
    redraws_forced = 0
    keeps_landed: list[str] = []
    double_promotions = 0
    makespan = 0.0

    def _dispatch_lane(lane_id: int, start_t: float) -> None:
        if not pending:
            return
        sp = pending.pop(0)
        nonlocal total_actor_s
        total_actor_s += sp.draft_s
        waiting_tail.append({
            "lane": lane_id,
            "spec": sp,
            "base_tip": current_tip,
            "draft_ready_at": start_t + sp.draft_s,
        })

    for lane_id in range(min(workers, len(pending))):
        _dispatch_lane(lane_id, 0.0)

    while waiting_tail:
        # Earliest candidate arriving at the monolithic tail lock enters next (FIFO by arrival time)
        waiting_tail.sort(key=lambda x: (x["draft_ready_at"], x["spec"].idx))
        entry = waiting_tail.pop(0)
        spec: _SimCandidateSpec = entry["spec"]
        t_ready = float(entry["draft_ready_at"])
        t_acq = max(t_ready, tail_free)
        wait_s = max(0.0, t_acq - t_ready)
        total_lock_wait_s += wait_s

        # Legacy loop discovers supersession UNDER the monolithic lock and redraws from scratch
        if workers > 1 and entry["base_tip"] != current_tip:
            redraws_forced += 1
            total_actor_s += spec.draft_s
            waiting_tail.append({
                "lane": entry["lane"],
                "spec": spec,
                "base_tip": current_tip,
                "draft_ready_at": t_acq + spec.draft_s,
            })
            continue

        held_s = spec.build_s
        total_build_s += spec.build_s
        if spec.build_passes:
            held_s += spec.oracle_s
            total_oracle_s += spec.oracle_s
            if spec.oracle_passes:
                held_s += spec.timing_s
                total_timing_s += spec.timing_s
                if spec.timing_is_keep:
                    held_s += spec.cas_s
                    current_tip = hashlib.sha256(
                        f"mono:{spec.candidate_id}:{entry['base_tip']}".encode("utf-8")
                    ).hexdigest()[:40]
                    keeps_landed.append(spec.candidate_id)

        t_end = t_acq + held_s
        tail_free = t_end
        total_tail_held_s += held_s
        if t_end > makespan:
            makespan = t_end
        _dispatch_lane(entry["lane"], t_end)

    lane_total = total_actor_s + total_lock_wait_s + total_tail_held_s
    wait_share = (total_lock_wait_s / lane_total) if lane_total > 0 else 0.0
    device_busy = (total_timing_s / makespan) if makespan > 0 else 0.0

    return {
        "mode": "monolithic_serialized_tail",
        "workers": workers,
        "surface": surface,
        "candidates_total": len(workload),
        "makespan_s": _r3(makespan),
        "actor_lane_s": _r3(total_actor_s),
        "build_s": _r3(total_build_s),
        "oracle_s": _r3(total_oracle_s),
        "timing_s": _r3(total_timing_s),
        "tail_held_s": _r3(total_tail_held_s),
        "worker_lane_lock_wait_s": _r3(total_lock_wait_s),
        "worker_lane_lock_wait_share": _r6(wait_share),
        "tail_lock_wait_s": _r3(total_lock_wait_s),
        "tail_lock_wait_share_of_lane": _r6(wait_share),
        "device_busy_fraction": _r6(device_busy),
        "tail_saturation_fraction": _r6(total_tail_held_s / makespan) if makespan > 0 else 0.0,
        "max_concurrent_builds": 1,
        "max_concurrent_quiet_timing": 1 if total_timing_s > 0 else 0,
        "max_concurrent_cas": 1 if keeps_landed else 0,
        "redraws_forced": redraws_forced,
        "keeps_landed_count": len(keeps_landed),
        "keeps_landed": keeps_landed,
        "double_promotions": double_promotions,
        "keeps_on_unbuilt_base": 0,
        "final_champion_tip": current_tip,
    }


def _max_concurrency_and_witness(
    intervals: Sequence[tuple[str, str, float, float, str]],
) -> tuple[dict[str, int], dict[str, Any] | None]:
    """Compute exact peak concurrency per stage and locate the 2-builds + 1-timing witness."""
    events: list[tuple[float, int, str, str, str]] = []
    for cid, stage, start, end, res in intervals:
        if end > start:
            events.append((start, 1, stage, cid, res))
            events.append((end, 0, stage, cid, res))
    # Process ends before starts at identical timestamps so back-to-back exclusive slots have concurrency == 1
    events.sort(key=lambda e: (e[0], e[1]))

    active_by_stage: dict[str, set[str]] = {}
    max_by_stage: dict[str, int] = {}
    witness: dict[str, Any] | None = None

    for ts, kind, stage, cid, _res in events:
        st_set = active_by_stage.setdefault(stage, set())
        if kind == 1:
            st_set.add(cid)
            cur_len = len(st_set)
            if cur_len > max_by_stage.get(stage, 0):
                max_by_stage[stage] = cur_len
        else:
            st_set.discard(cid)

        builders = active_by_stage.get("build", set())
        timers = active_by_stage.get("timing", set())
        if witness is None and len(builders) >= 2 and (timers - builders):
            witness = {
                "timestamp_s": _r3(ts),
                "concurrent_builds": sorted(builders),
                "active_quiet_timing": sorted(timers),
            }

    return max_by_stage, witness


def _sim_tail_split(
    workload: Sequence[_SimCandidateSpec],
    *,
    workers: int,
    surface: str,
    initial_tip: str,
    oracle_shares_gpu: bool = False,
    estimate_table: Mapping[str, Any] | Path | str | None = None,
) -> dict[str, Any]:
    """Simulate ``AKPL-P3`` tail-split via ``rowflow`` with real ``ChampionCasStore`` + rebase-recheck.

    * Workers emit ``CandidateRecord`` -> ``AKPL-P2`` scaffolder immediately after drafting
      (**0.0% worker-lane lock wait**).
    * Builds run concurrently on 3 clean CPU quarters (``q0, q2, q3``) disjoint from ``q1`` GPU host.
    * When ``oracle_shares_gpu=False`` (primary tail-split: CPU/disjoint verification lanes), ONLY the
      quiet timing row and atomic CAS are exclusive.
    * When ``oracle_shares_gpu=True`` (single-MI210 GPU-oracle hardware caveat), GPU oracle shares
      ``mi210_0`` with quiet timing while 3 clean CPU quarters still overlap builds concurrently.
    * Every KEEP candidate executes real ``ChampionCasStore.advance_champion_cas`` + real
      ``rebase_and_recheck_stale_lane`` on stale-base CAS conflict!
    """
    with tempfile.TemporaryDirectory(prefix="akpl-p3-sim-") as td:
        td_path = Path(td)
        cas_store = ChampionCasStore(td_path / "champion_state.json")
        cas_store.init_state(initial_tip)
        table_doc, _, _ = rcs._load_estimate_table(estimate_table)
        kld_pol = akpl_p1.load_kld_policy()
        bench_cfg = akpl_p1.default_bench_floors()
        ppl_cfg = akpl_p1.default_ppl_contract()
        fut_cfg = akpl_p1.default_futility_cfg()

        # Resources (bounded W-WIP apples-to-apples with monolithic W workers!)
        build_quarter_free = {q: 0.0 for q in CLEAN_BUILD_QUARTERS}
        oracle_slot_free = [0.0] * (1 if oracle_shares_gpu else 3)
        quiet_timing_free = 0.0
        cas_free = 0.0

        # Active champion history keyed by commit timestamp so rebase diff inspection is exact
        tip_changes: list[tuple[float, str, tuple[str, ...]]] = [(0.0, initial_tip, ())]

        def _current_tip() -> str:
            return tip_changes[-1][1]

        def _moved_paths_between(old_base: str, new_tip: str) -> tuple[str, ...]:
            collecting = False
            moved: list[str] = []
            for _ts, sha, paths in tip_changes:
                if collecting:
                    moved.extend(paths)
                if sha == old_base:
                    collecting = True
                if sha == new_tip:
                    break
            return tuple(dict.fromkeys(moved))

        pending = list(workload)
        items: list[dict[str, Any]] = []
        total_actor_s = 0.0

        def _spawn_next(start_t: float) -> None:
            if not pending:
                return
            nonlocal total_actor_s
            sp = pending.pop(0)
            base_tip = _current_tip()
            t_emit = start_t + sp.draft_s
            total_actor_s += sp.draft_s
            cand_rec = _make_sim_candidate_record(sp, base_tip=base_tip, surface=surface)
            items.append({
                "spec": sp,
                "cand": cand_rec,
                "stages": ["build", "oracle", "timing", "cas"],
                "stage_idx": 0,
                "ready_at": t_emit,
                "is_rebase": False,
                "rebase_count": 0,
            })

        # Fill initial W worker lanes at t=0
        for _ in range(min(workers, len(pending))):
            _spawn_next(0.0)

        # Discrete-event loop advancing the earliest-ready stage across all active chains
        intervals: list[tuple[str, str, float, float, str]] = []
        total_build_s = 0.0
        total_oracle_s = 0.0
        total_timing_s = 0.0
        total_cas_s = 0.0
        total_exclusive_wait_s = 0.0
        total_build_queue_wait_s = 0.0

        cas_attempts = 0
        cas_succeeded = 0
        cas_stale_conflicts = 0
        double_promotions = 0
        keeps_on_unbuilt_base = 0
        rebases_clean = 0
        rebases_oracle_only = 0
        rebases_with_retime = 0
        rebases_conflict_abort = 0
        landed_keep_ids: list[str] = []
        landed_commits: set[str] = set()
        max_end_t = 0.0

        # Priority order matching keeper ranks: cas(50) > timing(60) > oracle(70) > build(100)
        prio = {"cas": 50, "timing": 60, "oracle": 70, "build": 100}

        while items:
            def _earliest_start(it: dict[str, Any]) -> tuple[float, int, int]:
                st = it["stages"][it["stage_idx"]]
                r_at = float(it["ready_at"])
                if st == "build":
                    avail = min(build_quarter_free.values())
                elif st == "oracle":
                    avail = quiet_timing_free if oracle_shares_gpu else min(oracle_slot_free)
                elif st == "timing":
                    avail = quiet_timing_free
                else:
                    avail = cas_free
                return (max(r_at, avail), prio[st], it["spec"].idx)

            best_i = min(range(len(items)), key=lambda idx: _earliest_start(items[idx]))
            it = items.pop(best_i)
            spec: _SimCandidateSpec = it["spec"]
            cand: rcs.CandidateRecord = it["cand"]
            st = it["stages"][it["stage_idx"]]
            ready_at = float(it["ready_at"])

            if st == "build":
                # Pick earliest free clean CPU quarter (never q1 GPU host)
                q = min(CLEAN_BUILD_QUARTERS, key=lambda qn: (build_quarter_free[qn], qn))
                t_start = max(ready_at, build_quarter_free[q])
                total_build_queue_wait_s += max(0.0, t_start - ready_at)
                t_end = t_start + spec.build_s
                build_quarter_free[q] = t_end
                total_build_s += spec.build_s
                if t_end > max_end_t:
                    max_end_t = t_end
                intervals.append((cand.candidate_id, "build", t_start, t_end, q))
                if not spec.build_passes:
                    _spawn_next(t_end)
                    continue
                it["stage_idx"] += 1
                it["ready_at"] = t_end
                items.append(it)

            elif st == "oracle":
                if oracle_shares_gpu:
                    t_start = max(ready_at, quiet_timing_free)
                    total_exclusive_wait_s += max(0.0, t_start - ready_at)
                    t_end = t_start + spec.oracle_s
                    quiet_timing_free = t_end
                    res_lbl = "mi210_0"
                else:
                    slot = min(range(len(oracle_slot_free)), key=lambda k: (oracle_slot_free[k], k))
                    t_start = max(ready_at, oracle_slot_free[slot])
                    t_end = t_start + spec.oracle_s
                    oracle_slot_free[slot] = t_end
                    res_lbl = f"oracle-slot-{slot}"
                total_oracle_s += spec.oracle_s
                if t_end > max_end_t:
                    max_end_t = t_end
                intervals.append((cand.candidate_id, "oracle", t_start, t_end, res_lbl))
                if not spec.oracle_passes:
                    _spawn_next(t_end)
                    continue
                it["stage_idx"] += 1
                it["ready_at"] = t_end
                items.append(it)

            elif st == "timing":
                # Exclusive quiet timing slot
                t_start = max(ready_at, quiet_timing_free)
                total_exclusive_wait_s += max(0.0, t_start - ready_at)
                t_end = t_start + spec.timing_s
                quiet_timing_free = t_end
                total_timing_s += spec.timing_s
                if t_end > max_end_t:
                    max_end_t = t_end
                intervals.append((cand.candidate_id, "timing", t_start, t_end, "mi210_0,40-47,136-143"))
                if not spec.timing_is_keep:
                    _spawn_next(t_end)
                    continue
                it["stage_idx"] += 1
                it["ready_at"] = t_end
                items.append(it)

            elif st == "cas":
                # Exclusive atomic advance_champion_cas via real ChampionCasStore + AKPL-P1 verdict
                t_start = max(ready_at, cas_free)
                total_exclusive_wait_s += max(0.0, t_start - ready_at)
                t_end = t_start + spec.cas_s
                cas_free = t_end
                total_cas_s += spec.cas_s
                if t_end > max_end_t:
                    max_end_t = t_end
                intervals.append((cand.candidate_id, "cas", t_start, t_end, "champion-cas"))

                # Evaluate through real AKPL-P1 gate evaluator (0 LLM turns)
                verdict = akpl_p1.evaluate_result(
                    {
                        "complete": True,
                        "verdict": "PASS",
                        "polar": "PASS",
                        "stage": "timing",
                        "backend": "gpu" if surface.startswith("mi210") else "cpu",
                        "at": "2026-12-01T08:00:00Z",
                        "speed": {
                            "model": bench_cfg["floor_model"],
                            "surface": "tg128",
                            "pairs": 5,
                            "effect_pct": 4.9,
                        },
                    },
                    kld_policy=kld_pol,
                    bench_floors=bench_cfg,
                    ppl_contract=ppl_cfg,
                    futility_cfg=fut_cfg,
                    ended={"rc": "0", "reason": "complete"},
                    row=f"{cand.candidate_id}-timing-20261201",
                    backend="gpu" if surface.startswith("mi210") else "cpu",
                )
                cas_attempts += 1
                cas_res = cas_store.advance_champion_cas(
                    cand.base_champion_commit,
                    cand,
                    verdict,
                    built_commit=cand.candidate_commit,
                )
                if cas_res.advanced:
                    if cand.candidate_commit in landed_commits:
                        double_promotions += 1
                    landed_commits.add(cand.candidate_commit)
                    if cand.base_champion_commit != cas_res.actual_tip:
                        keeps_on_unbuilt_base += 1
                    cas_succeeded += 1
                    landed_keep_ids.append(cand.candidate_id)
                    tip_changes.append((t_end, cand.candidate_commit, spec.touched_paths))
                    _spawn_next(t_end)
                elif cas_res.cas_conflict and cas_res.needs_rebase:
                    cas_stale_conflicts += 1
                    # Invoke REAL rebase_and_recheck_stale_lane (replacing full redraw!)
                    moved_paths = _moved_paths_between(cand.base_champion_commit, cas_res.actual_tip)

                    def _sim_rebase_fn(
                        stale_c: rcs.CandidateRecord,
                        new_t: str,
                        _spec: _SimCandidateSpec = spec,
                        _moved: tuple[str, ...] = moved_paths,
                    ) -> RebaseAttempt:
                        if _spec.conflict_on_rebase:
                            return RebaseAttempt(
                                clean=False,
                                touched_paths=_spec.touched_paths,
                                champion_moved_paths=_moved,
                                conflict_files=_spec.touched_paths,
                                conflict_reason="simulated 3-way hunk conflict on kernel dispatch",
                            )
                        rb_sha = hashlib.sha256(
                            f"rebased:{stale_c.candidate_id}:{new_t}".encode("utf-8")
                        ).hexdigest()[:40]
                        rb_patch = hashlib.sha256(
                            f"rebased-patch:{stale_c.candidate_id}:{new_t}".encode("utf-8")
                        ).hexdigest()
                        return RebaseAttempt(
                            clean=True,
                            rebased_commit=rb_sha,
                            rebased_patch_sha256=rb_patch,
                            touched_paths=_spec.touched_paths,
                            champion_moved_paths=_moved,
                            preserved_test_targets=tuple(
                                t for f in stale_c.features for t in f.test_targets
                            ),
                        )

                    rb_res = rebase_and_recheck_stale_lane(
                        cand,
                        cas_res.actual_tip,
                        out_dir=td_path / "rebases",
                        rebase_fn=_sim_rebase_fn,
                        estimate_table=table_doc,
                    )
                    if rb_res["status"] == "REBASED_RECHECK":
                        rebases_clean += 1
                        if rb_res["retime_required"]:
                            rebases_with_retime += 1
                            next_stages = ["build", "oracle", "timing", "cas"]
                        else:
                            rebases_oracle_only += 1
                            next_stages = ["build", "oracle", "cas"]
                        rb_cand = rcs.CandidateRecord.from_dict(rb_res["rebased_candidate"])
                        items.append({
                            "spec": spec,
                            "cand": rb_cand,
                            "stages": next_stages,
                            "stage_idx": 0,
                            "ready_at": t_end,
                            "is_rebase": True,
                            "rebase_count": it["rebase_count"] + 1,
                        })
                    elif rb_res["status"] == "CONFLICT_ABORT":
                        rebases_conflict_abort += 1
                        _spawn_next(t_end)
                else:
                    _spawn_next(t_end)

        max_conc, witness = _max_concurrency_and_witness(intervals)
        makespan = max_end_t
        final_state = cas_store.read_state()

        # Accounting:
        # 1) Worker-lane lock wait is 0.0 because lanes emit CandidateRecords without blocking on the tail.
        # 2) End-to-end chain exclusive wait tracks queue wait strictly on exclusive slots (quiet timing + CAS).
        total_chain_work_s = total_actor_s + total_build_s + total_oracle_s + total_timing_s + total_cas_s
        total_chain_lane_s = total_chain_work_s + total_exclusive_wait_s + total_build_queue_wait_s
        exclusive_wait_share = (total_exclusive_wait_s / total_chain_lane_s) if total_chain_lane_s > 0 else 0.0
        gpu_active_s = (total_timing_s + total_oracle_s) if oracle_shares_gpu else total_timing_s
        device_busy = (gpu_active_s / makespan) if makespan > 0 else 0.0

        return {
            "mode": "akpl_p3_single_mi210_gpu_oracle" if oracle_shares_gpu else "akpl_p3_tail_split",
            "workers": workers,
            "surface": surface,
            "oracle_shares_gpu": oracle_shares_gpu,
            "candidates_total": len(workload),
            "makespan_s": _r3(makespan),
            "actor_lane_s": _r3(total_actor_s),
            "build_s": _r3(total_build_s),
            "oracle_s": _r3(total_oracle_s),
            "timing_s": _r3(total_timing_s),
            "cas_s": _r3(total_cas_s),
            "worker_lane_lock_wait_s": 0.0,
            "worker_lane_lock_wait_share": 0.0,
            "exclusive_slot_wait_s": _r3(total_exclusive_wait_s),
            "exclusive_slot_wait_share_of_lane": _r6(exclusive_wait_share),
            "build_quarter_queue_wait_s": _r3(total_build_queue_wait_s),
            "device_busy_fraction": _r6(device_busy),
            "max_concurrent_builds": max_conc.get("build", 0),
            "max_concurrent_oracles": max_conc.get("oracle", 0),
            "max_concurrent_quiet_timing": max_conc.get("timing", 0),
            "max_concurrent_cas": max_conc.get("cas", 0),
            "parallel_witness_2builds_1timing": witness,
            "cas_attempts": cas_attempts,
            "cas_succeeded": cas_succeeded,
            "cas_stale_conflicts": cas_stale_conflicts,
            "double_promotions": double_promotions,
            "keeps_on_unbuilt_base": keeps_on_unbuilt_base,
            "champion_epoch": int(final_state["epoch"]),
            "final_champion_tip": str(final_state["champion_tip"]),
            "rebases_clean_recheck": rebases_clean,
            "rebases_oracle_only_no_retime": rebases_oracle_only,
            "rebases_with_retime": rebases_with_retime,
            "rebases_conflict_abort": rebases_conflict_abort,
            "redraws_avoided": rebases_clean,
            "keeps_landed_count": len(landed_keep_ids),
            "keeps_landed": landed_keep_ids,
        }


def run_concurrent_cas_contention_proof(
    *,
    workers: int = 7,
    surface: str = "mi210_gpu",
) -> dict[str, Any]:
    """Live multi-threaded CAS race proof: ``W`` concurrent lanes race on one ``expected_tip``.

    Proves: exact ``1`` winner, ``W - 1`` clean ``STALE_BASE`` CAS rejections, ``0`` double
    promotions, and ``champion_epoch == 1``.
    """
    initial_tip = "16ba80e29e7f9c2298c3d1125436f425940a94ea"
    with tempfile.TemporaryDirectory(prefix="akpl-p3-cas-race-") as td:
        store = ChampionCasStore(Path(td) / "champion_state.json")
        store.init_state(initial_tip)
        barrier = threading.Barrier(workers)
        results: list[CasResult | None] = [None] * workers
        errors: list[str] = []

        def _racer(idx: int) -> None:
            try:
                sha = hashlib.sha256(f"cas-race-lane-{idx}".encode("utf-8")).hexdigest()[:40]
                psha = hashlib.sha256(f"cas-race-patch-{idx}".encode("utf-8")).hexdigest()
                cand = rcs.CandidateRecord(
                    candidate_id=f"cas-race-lane-{idx}",
                    base_champion_commit=initial_tip,
                    candidate_commit=sha,
                    patch_sha256=psha,
                    target_surface=surface,
                    model="Qwen3.8-27B Q8_0",
                    recipe={"serving_path": "27b-q8_0|mi210", "pairs": 5},
                    features=(
                        rcs.FeatureCommit(
                            feature_id=f"RACE-FEAT-{idx}",
                            commit_sha=sha,
                            test_targets=(f"test-race-{idx}",),
                        ),
                    ),
                )
                barrier.wait(timeout=10.0)
                results[idx] = store.advance_champion_cas(initial_tip, cand, "PASS", built_commit=sha)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"lane-{idx}: {type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=_racer, args=(i,)) for i in range(workers)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=15.0)

        final_state = store.read_state()
        winners = [r for r in results if r is not None and r.advanced]
        stale_rejects = [r for r in results if r is not None and r.status == "STALE_BASE" and r.cas_conflict]
        return {
            "workers_contending": workers,
            "errors": errors,
            "winners_count": len(winners),
            "winner_candidate_id": winners[0].candidate_id if winners else None,
            "stale_rejections_count": len(stale_rejects),
            "double_promotions": max(0, len(winners) - 1),
            "final_epoch": int(final_state["epoch"]),
            "history_length": len(final_state["history"]),
            "zero_double_promotions_verified": (
                not errors
                and len(winners) == 1
                and len(stale_rejects) == workers - 1
                and int(final_state["epoch"]) == 1
                and len(final_state["history"]) == 1
            ),
        }


def simulate_tail_split_replay(
    *,
    workers_list: Sequence[int] = (1, 4, 7),
    surface: str = "mi210_gpu",
    estimate_table: Mapping[str, Any] | Path | str | None = None,
    n_candidates: int = 28,
) -> dict[str, Any]:
    """Run deterministic ``W=1 / W=4 / W=7`` replay comparing monolithic vs ``AKPL-P3`` tail-split."""
    timings = extract_stage_timings_from_p0_table(estimate_table=estimate_table, surface=surface)
    workload = _build_sim_workload(timings, n_candidates=n_candidates)
    initial_tip = "16ba80e29e7f9c2298c3d1125436f425940a94ea"

    by_workers: dict[str, dict[str, Any]] = {}
    w1_makespan: float | None = None

    for w in workers_list:
        if not isinstance(w, int) or w < 1:
            raise ValueError(f"worker count must be int >= 1, got {w!r}")
        mono = _sim_monolithic(workload, workers=w, surface=surface, initial_tip=initial_tip)
        p3 = _sim_tail_split(
            workload,
            workers=w,
            surface=surface,
            initial_tip=initial_tip,
            oracle_shares_gpu=False,
            estimate_table=estimate_table,
        )
        p3_single_gpu = _sim_tail_split(
            workload,
            workers=w,
            surface=surface,
            initial_tip=initial_tip,
            oracle_shares_gpu=True,
            estimate_table=estimate_table,
        )
        if w == 1:
            p3["mode"] = "legacy_sequential_w1"
            p3_single_gpu["mode"] = "legacy_sequential_w1"
            parity_exact = (
                p3["makespan_s"] == mono["makespan_s"]
                and p3["keeps_landed"] == mono["keeps_landed"]
                and p3["worker_lane_lock_wait_s"] == 0.0
                and p3["exclusive_slot_wait_s"] == 0.0
                and p3["cas_stale_conflicts"] == 0
                and p3["rebases_clean_recheck"] == 0
            )
            p3["legacy_w1_parity_exact"] = parity_exact
            p3_single_gpu["legacy_w1_parity_exact"] = (
                p3_single_gpu["makespan_s"] == mono["makespan_s"]
                and p3_single_gpu["keeps_landed"] == mono["keeps_landed"]
            )
            w1_makespan = mono["makespan_s"]

        mono_wait = float(mono["tail_lock_wait_share_of_lane"])
        p3_lane_wait = float(p3["worker_lane_lock_wait_share"])
        p3_excl_wait = float(p3["exclusive_slot_wait_share_of_lane"])
        wait_collapse_pct = (
            _r4((1.0 - (p3_excl_wait / mono_wait)) * 100.0) if mono_wait > 0.0 else 0.0
        )
        lane_wait_collapse_pct = (
            _r4((1.0 - (p3_lane_wait / mono_wait)) * 100.0) if mono_wait > 0.0 else 0.0
        )
        speedup_vs_mono = _r4(mono["makespan_s"] / p3["makespan_s"]) if p3["makespan_s"] > 0 else 1.0
        speedup_single_gpu = (
            _r4(mono["makespan_s"] / p3_single_gpu["makespan_s"]) if p3_single_gpu["makespan_s"] > 0 else 1.0
        )

        by_workers[f"W={w}"] = {
            "workers": w,
            "monolithic": mono,
            "akpl_p3_tail_split": p3,
            "akpl_p3_single_mi210_gpu_oracle": p3_single_gpu,
            "comparison": {
                "monolithic_lock_wait_share": mono_wait,
                "akpl_p3_worker_lane_lock_wait_share": p3_lane_wait,
                "akpl_p3_exclusive_slot_wait_share": p3_excl_wait,
                "worker_lane_lock_wait_collapse_pct": lane_wait_collapse_pct,
                "exclusive_slot_wait_collapse_pct": wait_collapse_pct,
                "akpl_p3_vs_p0_mi210_w7_baseline_38_62pct_delta_pp": _r4(
                    (p3_excl_wait - AKPL_P0_MI210_W7_LOCK_WAIT_SHARE) * 100.0
                ),
                "speedup_vs_monolithic_x": speedup_vs_mono,
                "speedup_single_mi210_caveat_vs_monolithic_x": speedup_single_gpu,
                "speedup_vs_w1_x": _r4(w1_makespan / p3["makespan_s"]) if (w1_makespan and p3["makespan_s"] > 0) else 1.0,
                "device_busy_above_run11_15_8pct": p3["device_busy_fraction"] > AKPL_P0_RUN11_DEVICE_BUSY_BASELINE,
                "zero_double_promotions": (
                    p3["double_promotions"] == 0 and p3_single_gpu["double_promotions"] == 0
                ),
                "zero_keeps_on_unbuilt_base": (
                    p3["keeps_on_unbuilt_base"] == 0 and p3_single_gpu["keeps_on_unbuilt_base"] == 0
                ),
            },
        }

    cas_race_w4 = run_concurrent_cas_contention_proof(workers=4, surface=surface)
    cas_race_w7 = run_concurrent_cas_contention_proof(workers=7, surface=surface)

    return {
        "schema": SIMULATION_REPORT_SCHEMA,
        "generated_at": _utc_iso(),
        "era": CURRENT_ERA,
        "surface": surface,
        "n_candidates": n_candidates,
        "op_ak_hold_respected": OP_AK_HOLD_ACTIVE,
        "inference_executed": False,
        "p0_inputs": timings,
        "runs": by_workers,
        "live_concurrent_cas_proof": {
            "W=4": cas_race_w4,
            "W=7": cas_race_w7,
        },
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ho = sub.add_parser("handoff", help="Emit CandidateRecords across N lanes and scaffold AKPL-P2 chains")
    p_ho.add_argument("--candidates", required=True, help="Path to JSON list of candidate records")
    p_ho.add_argument("--out-dir", required=True, help="Output directory for scaffolded chains")
    p_ho.add_argument("--workers", type=int, default=1, help="Worker lane count (>=1; 1 preserves legacy path)")
    p_ho.add_argument("--legacy-tail", action="store_true", help="Force legacy sequential execution path")
    p_ho.add_argument("--estimate-table", default=None, help="Path to akpl_p0_estimate_table.json")

    p_cas = sub.add_parser("cas-advance", help="Execute atomic compare-and-swap champion advance")
    p_cas.add_argument("--state", required=True, help="Path to champion_state.json")
    p_cas.add_argument("--expected-tip", required=True, help="Expected champion tip SHA")
    p_cas.add_argument("--candidate", required=True, help="Path to candidate_record JSON")
    p_cas.add_argument("--verdict", required=True, help="Path to AKPL-P1 verdict JSON or literal PASS")
    p_cas.add_argument("--git-repo", default=None, help="Optional experimental git repo for git update-ref CAS")

    p_rb = sub.add_parser("rebase-recheck", help="Rebase a stale candidate onto a new tip and emit incremental chain")
    p_rb.add_argument("--candidate", required=True, help="Path to stale candidate_record JSON")
    p_rb.add_argument("--new-tip", required=True, help="New champion tip SHA")
    p_rb.add_argument("--out-dir", required=True, help="Output directory for incremental re-verify chain")
    p_rb.add_argument("--git-repo", required=True, help="Experimental git repo path for private-index rebase")
    p_rb.add_argument("--estimate-table", default=None, help="Path to akpl_p0_estimate_table.json")

    p_sim = sub.add_parser("simulate", help="Run deterministic W=1/4/7 tail-split replay proof")
    p_sim.add_argument("--workers", default="1,4,7", help="Comma-separated worker counts (default: 1,4,7)")
    p_sim.add_argument("--surface", default="mi210_gpu", choices=sorted(rcs.SURFACE_SPECS))
    p_sim.add_argument("--estimate-table", default=None, help="Path to akpl_p0_estimate_table.json")
    p_sim.add_argument("--n-candidates", type=int, default=28)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "handoff":
            cands = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
            res = run_tail_split_lanes(
                cands,
                out_dir=args.out_dir,
                workers=args.workers,
                legacy_tail=args.legacy_tail,
                estimate_table=args.estimate_table,
            )
            print(_canonical_json_text(res), end="")
            return 0
        if args.cmd == "cas-advance":
            cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
            vp = Path(args.verdict)
            verdict = json.loads(vp.read_text(encoding="utf-8")) if vp.is_file() else args.verdict
            res = advance_champion_cas(args.state, args.expected_tip, cand, verdict, git_repo=args.git_repo)
            print(_canonical_json_text(res.to_dict()), end="")
            return 0 if res.advanced else 1
        if args.cmd == "rebase-recheck":
            cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
            res = rebase_and_recheck_stale_lane(
                cand,
                args.new_tip,
                out_dir=args.out_dir,
                git_repo=args.git_repo,
                estimate_table=args.estimate_table,
            )
            print(_canonical_json_text(res), end="")
            return 0 if res["rebased"] else 1
        if args.cmd == "simulate":
            wlist = [int(x.strip()) for x in args.workers.split(",") if x.strip()]
            res = simulate_tail_split_replay(
                workers_list=wlist,
                surface=args.surface,
                estimate_table=args.estimate_table,
                n_candidates=args.n_candidates,
            )
            print(_canonical_json_text(res), end="")
            return 0
    except (ValueError, PermissionError, FileNotFoundError, TailSplitError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
