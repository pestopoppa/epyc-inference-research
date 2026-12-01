#!/usr/bin/env python3
"""Structural guards against vacuous measurement and gate instruments (CLOSE-2).

Three failure modes from the 2026-09-08 INF-70 / FOLD-2 close-out share one form:
a check that produces a verdict without verifying it had anything valid to verify.

1. Contention screen scope (Guard a):
   A screen that watches only CPU occupancy cannot emit a generic "UNCONTENDED"
   or "PASS" verdict (a confound can travel through DRAM bandwidth). It must
   either sample DRAM bandwidth (non-empty) alongside CPU load, or explicitly
   label its result ``CPU-occupancy-only``.

2. Authoritative process death check (Guard b):
   ``ps -p`` produced four false-negative "dead" readings on live processes on
   2026-09-08. Process liveness/death MUST read ``/proc/<pid>`` existence and
   ``/proc/<pid>/stat`` state (handling ``Z`` zombie and vanished PIDs cleanly),
   never ``ps -p``.

3. Non-vacuous FOLD / AA / permutation gates via ``screened()`` (Guard c):
   - Every FOLD/gate parser asserts ``ok_count > 0`` (never PASS on 0 cases).
   - Every AA gate with ``< 2`` usable arms returns ``AA_GATE=INVALID``.
   - Every permutation test with an empty side returns ``PERM=INVALID``.
   - All downstream gate statistics MUST pass through ``screened()`` and refuse
     any arm rejected by its own screen.
"""

from __future__ import annotations

import itertools
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

CPU_ONLY_SCREEN_LABEL = "CPU-occupancy-only"
DRAM_BW_SCREEN_LABEL = "dram-bandwidth-sampled"

_PS_P_PATTERN = re.compile(r"\bps\b[^\n;|&]*\s-[^\s]*p\b|\bps\s+-p\b")
_FOLD_OK_STATUSES = frozenset(
    {"OK", "PASS", "SAME", "EXPLAINED", "EXPLAINED-PATH", "EXPLAINED-UI", "EXPECTED"}
)
_FOLD_FAIL_STATUSES = frozenset(
    {"FAIL", "CODE-DIFF", "UNEXPLAINED", "MISSING", "EXTRA", "SYMLINK-MISSING", "SYMLINK-DIFF", "SYMLINK-DANGLING"}
)
_FOLD_INVALID_STATUSES = frozenset({"INVALID", "ERROR", "EMPTY"})


class VacuousInstrumentError(ValueError):
    """Raised when a check attempts to produce a vacuous or unscreened verdict."""


# ---------------------------------------------------------------------------
# Guard (a): Contention screen scope (DRAM BW vs CPU-occupancy-only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContentionScreenResult:
    verdict: str
    screen_scope: str
    dram_bandwidth_sampled: bool
    cpu_samples: int
    dram_samples: int
    max_foreign_cpu_pct: float | None
    max_dram_bw_gbps: float | None
    generic_uncontended_pass: bool
    reason: str


def evaluate_contention_screen(
    foreign_cpu_samples: Sequence[float],
    *,
    dram_bandwidth_sampled: bool = False,
    dram_bw_samples_gbps: Sequence[float] | None = None,
    cpu_threshold_pct: float = 10.0,
    dram_bw_threshold_gbps: float | None = None,
) -> ContentionScreenResult:
    """Evaluate host contention without conflating CPU-only with uncontended.

    A CPU-only screen may report ``CONTENDED`` when CPU foreign load exceeds
    ``cpu_threshold_pct``, or ``CPU-occupancy-only`` when CPU is quiet, but it
    can NEVER emit a generic ``UNCONTENDED`` pass without non-empty DRAM
    bandwidth sampling.
    """
    cpu_vals = [float(x) for x in foreign_cpu_samples]
    if not cpu_vals or any(not math.isfinite(x) for x in cpu_vals):
        scope = DRAM_BW_SCREEN_LABEL if dram_bandwidth_sampled else CPU_ONLY_SCREEN_LABEL
        return ContentionScreenResult(
            verdict="INVALID",
            screen_scope=scope,
            dram_bandwidth_sampled=bool(dram_bandwidth_sampled),
            cpu_samples=len(cpu_vals),
            dram_samples=len(dram_bw_samples_gbps or ()),
            max_foreign_cpu_pct=None,
            max_dram_bw_gbps=None,
            generic_uncontended_pass=False,
            reason="empty or non-finite CPU contention samples",
        )

    max_cpu = max(cpu_vals)
    dram_vals = [float(x) for x in (dram_bw_samples_gbps or ())]

    if not dram_bandwidth_sampled:
        if max_cpu > cpu_threshold_pct:
            return ContentionScreenResult(
                verdict="CONTENDED",
                screen_scope=CPU_ONLY_SCREEN_LABEL,
                dram_bandwidth_sampled=False,
                cpu_samples=len(cpu_vals),
                dram_samples=0,
                max_foreign_cpu_pct=max_cpu,
                max_dram_bw_gbps=None,
                generic_uncontended_pass=False,
                reason=f"CPU foreign load {max_cpu:.1f}% > {cpu_threshold_pct:.1f}%",
            )
        return ContentionScreenResult(
            verdict=CPU_ONLY_SCREEN_LABEL,
            screen_scope=CPU_ONLY_SCREEN_LABEL,
            dram_bandwidth_sampled=False,
            cpu_samples=len(cpu_vals),
            dram_samples=0,
            max_foreign_cpu_pct=max_cpu,
            max_dram_bw_gbps=None,
            generic_uncontended_pass=False,
            reason="CPU occupancy below threshold; DRAM bandwidth unobserved",
        )

    # DRAM bandwidth declared as sampled: verify real non-empty finite samples exist.
    if not dram_vals or any(not math.isfinite(x) for x in dram_vals):
        return ContentionScreenResult(
            verdict="INVALID",
            screen_scope=DRAM_BW_SCREEN_LABEL,
            dram_bandwidth_sampled=True,
            cpu_samples=len(cpu_vals),
            dram_samples=len(dram_vals),
            max_foreign_cpu_pct=max_cpu,
            max_dram_bw_gbps=None,
            generic_uncontended_pass=False,
            reason="dram_bandwidth_sampled=True but DRAM bandwidth samples are empty or non-finite",
        )

    max_dram = max(dram_vals)
    cpu_bad = max_cpu > cpu_threshold_pct
    dram_bad = dram_bw_threshold_gbps is not None and max_dram > dram_bw_threshold_gbps
    if cpu_bad or dram_bad:
        reasons = []
        if cpu_bad:
            reasons.append(f"CPU foreign load {max_cpu:.1f}% > {cpu_threshold_pct:.1f}%")
        if dram_bad:
            reasons.append(
                f"DRAM bandwidth {max_dram:.2f} GB/s > {dram_bw_threshold_gbps:.2f} GB/s"
            )
        return ContentionScreenResult(
            verdict="CONTENDED",
            screen_scope=DRAM_BW_SCREEN_LABEL,
            dram_bandwidth_sampled=True,
            cpu_samples=len(cpu_vals),
            dram_samples=len(dram_vals),
            max_foreign_cpu_pct=max_cpu,
            max_dram_bw_gbps=max_dram,
            generic_uncontended_pass=False,
            reason="; ".join(reasons),
        )

    return ContentionScreenResult(
        verdict="UNCONTENDED",
        screen_scope=DRAM_BW_SCREEN_LABEL,
        dram_bandwidth_sampled=True,
        cpu_samples=len(cpu_vals),
        dram_samples=len(dram_vals),
        max_foreign_cpu_pct=max_cpu,
        max_dram_bw_gbps=max_dram,
        generic_uncontended_pass=True,
        reason="CPU occupancy and DRAM bandwidth both sampled and within bounds",
    )


def validate_contention_verdict(record: Mapping[str, Any]) -> None:
    """Refuse a contention record that passes CPU-only data as generic uncontended."""
    verdict = str(record.get("verdict", "")).strip()
    scope = str(record.get("screen_scope", "")).strip()
    dram_sampled = bool(record.get("dram_bandwidth_sampled", False))
    dram_samples = int(record.get("dram_samples", 0) or 0)

    if verdict.upper() in {"PASS", "UNCONTENDED", "CLEAN"}:
        if not dram_sampled or dram_samples <= 0:
            raise VacuousInstrumentError(
                f"contention verdict {verdict!r} requires dram_bandwidth_sampled=True "
                "with non-empty DRAM bandwidth samples; CPU-only sampling must be labeled "
                f"{CPU_ONLY_SCREEN_LABEL!r}"
            )
    if not dram_sampled and scope != CPU_ONLY_SCREEN_LABEL:
        raise VacuousInstrumentError(
            f"CPU-only contention screen must set screen_scope={CPU_ONLY_SCREEN_LABEL!r}, "
            f"got {scope!r}"
        )


# ---------------------------------------------------------------------------
# Guard (b): Process death check via /proc/<pid> (never ps -p)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProcPidStatus:
    pid: int
    proc_exists: bool
    state: str
    is_zombie: bool
    is_alive: bool
    is_dead: bool
    source: str = "procfs"


def inspect_proc_pid(
    pid: int,
    *,
    proc_root: str | Path = "/proc",
    treat_zombie_as_dead: bool = True,
) -> ProcPidStatus:
    """Inspect ``/proc/<pid>`` directly to determine liveness or death.

    Never invokes ``ps -p``. Handles missing PIDs (``gone``), zombies (``Z``),
    race-vanished PIDs (``FileNotFoundError``/``ProcessLookupError``), and
    permission-restricted live ``/proc/<pid>`` directories (fails closed as alive).
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise ValueError(f"pid must be a positive integer, got {pid!r}")

    proc_dir = Path(proc_root) / str(pid)
    if not proc_dir.exists():
        return ProcPidStatus(
            pid=pid,
            proc_exists=False,
            state="gone",
            is_zombie=False,
            is_alive=False,
            is_dead=True,
        )

    stat_path = proc_dir / "stat"
    try:
        raw = stat_path.read_text(encoding="utf-8", errors="replace")
        close_idx = raw.rindex(")")
        after = raw[close_idx + 2 :].split()
        state = after[0] if after else "unknown"
    except (FileNotFoundError, ProcessLookupError):
        # Process exited between proc_dir.exists() and stat_path.read_text().
        return ProcPidStatus(
            pid=pid,
            proc_exists=False,
            state="gone",
            is_zombie=False,
            is_alive=False,
            is_dead=True,
        )
    except PermissionError:
        # /proc/<pid> exists and is owned by another user/restricted: never claim dead.
        return ProcPidStatus(
            pid=pid,
            proc_exists=True,
            state="unreadable",
            is_zombie=False,
            is_alive=True,
            is_dead=False,
        )
    except (OSError, ValueError):
        # /proc/<pid> exists; re-check existence before concluding gone.
        if not proc_dir.exists():
            return ProcPidStatus(
                pid=pid,
                proc_exists=False,
                state="gone",
                is_zombie=False,
                is_alive=False,
                is_dead=True,
            )
        return ProcPidStatus(
            pid=pid,
            proc_exists=True,
            state="unknown",
            is_zombie=False,
            is_alive=True,
            is_dead=False,
        )

    is_zombie = state == "Z"
    is_terminal_state = state in {"Z", "X", "x"}
    is_alive = not is_terminal_state
    is_dead = True if (is_terminal_state and treat_zombie_as_dead) else False
    return ProcPidStatus(
        pid=pid,
        proc_exists=True,
        state=state,
        is_zombie=is_zombie,
        is_alive=is_alive,
        is_dead=is_dead,
    )


def is_process_dead(
    pid: int,
    *,
    proc_root: str | Path = "/proc",
    treat_zombie_as_dead: bool = True,
) -> bool:
    """Return True iff ``pid`` is confirmed dead via ``/proc/<pid>``."""
    return inspect_proc_pid(
        pid, proc_root=proc_root, treat_zombie_as_dead=treat_zombie_as_dead
    ).is_dead


def is_process_alive(pid: int, *, proc_root: str | Path = "/proc") -> bool:
    """Return True iff ``/proc/<pid>`` exists and is not in a terminal/zombie state."""
    return inspect_proc_pid(pid, proc_root=proc_root).is_alive


def assert_no_ps_p_death_check(script_or_cmd: str) -> None:
    """Reject ``ps -p`` used as a process liveness/death predicate."""
    for lineno, line in enumerate(script_or_cmd.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if _PS_P_PATTERN.search(line):
            raise VacuousInstrumentError(
                f"line {lineno}: ps -p is banned as a process death check "
                "(2026-09-08 false negatives); use /proc/<pid> existence"
            )


# ---------------------------------------------------------------------------
# Guard (c): FOLD ok_count > 0, AA_GATE=INVALID, PERM=INVALID, screened()
# ---------------------------------------------------------------------------


def assert_nonzero_ok_count(
    ok_count: int,
    *,
    expected_min_ok: int = 1,
    context: str = "fold_gate",
) -> int:
    """Refuse a gate or parser that reports PASS on zero valid cases."""
    if expected_min_ok < 1:
        raise VacuousInstrumentError(
            f"{context}: expected_min_ok must be >= 1, got {expected_min_ok}"
        )
    if ok_count <= 0 or ok_count < expected_min_ok:
        raise VacuousInstrumentError(
            f"{context}: vacuous ok_count={ok_count} < expected_min_ok={expected_min_ok}; "
            "cannot PASS on zero valid cases"
        )
    return ok_count


@dataclass(frozen=True)
class FoldVerdict:
    verdict: str
    ok_count: int
    fail_count: int
    invalid_count: int
    total_count: int
    reason: str


def parse_fold_verdict(
    records: Iterable[Mapping[str, Any] | str],
    *,
    expected_min_ok: int = 1,
) -> FoldVerdict:
    """Parse FOLD / verification rows; zero OK cases can never return PASS."""
    if expected_min_ok < 1:
        raise VacuousInstrumentError(f"expected_min_ok must be >= 1, got {expected_min_ok}")

    ok_count = 0
    fail_count = 0
    invalid_count = 0
    total_count = 0

    for item in records:
        total_count += 1
        if isinstance(item, Mapping):
            raw_status = item.get("status", item.get("verdict", item.get("verdict_class", "")))
        else:
            raw_status = item
        status = str(raw_status).strip().upper()
        if status in _FOLD_OK_STATUSES:
            ok_count += 1
        elif status in _FOLD_FAIL_STATUSES:
            fail_count += 1
        else:
            invalid_count += 1

    if fail_count > 0:
        return FoldVerdict(
            verdict="FAIL",
            ok_count=ok_count,
            fail_count=fail_count,
            invalid_count=invalid_count,
            total_count=total_count,
            reason=f"{fail_count} failing case(s)",
        )
    if invalid_count > 0:
        return FoldVerdict(
            verdict="INVALID",
            ok_count=ok_count,
            fail_count=fail_count,
            invalid_count=invalid_count,
            total_count=total_count,
            reason=f"{invalid_count} unrecognized/invalid case(s)",
        )
    if ok_count <= 0 or ok_count < expected_min_ok:
        return FoldVerdict(
            verdict="INVALID",
            ok_count=ok_count,
            fail_count=fail_count,
            invalid_count=invalid_count,
            total_count=total_count,
            reason=f"ok_count={ok_count} < expected_min_ok={expected_min_ok} (vacuous PASS refused)",
        )
    return FoldVerdict(
        verdict="PASS",
        ok_count=ok_count,
        fail_count=fail_count,
        invalid_count=invalid_count,
        total_count=total_count,
        reason=f"all {ok_count} case(s) OK",
    )


@dataclass(frozen=True)
class ArmRecord:
    arm_id: str
    value: float
    side: str = "A"
    screen_passed: bool = True
    drop_reasons: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_obj(cls, obj: ArmRecord | Mapping[str, Any]) -> ArmRecord:
        if isinstance(obj, ArmRecord):
            return obj
        if isinstance(obj, Mapping):
            reasons_raw = obj.get("drop_reasons") or ()
            if isinstance(reasons_raw, str):
                reasons = (reasons_raw,)
            else:
                reasons = tuple(str(r) for r in reasons_raw if r)
            dropped = bool(obj.get("dropped", False))
            screen_passed = bool(obj.get("screen_passed", not dropped)) and not dropped and not reasons
            return cls(
                arm_id=str(obj["arm_id"]),
                value=float(obj["value"]),
                side=str(obj.get("side", "A")),
                screen_passed=screen_passed,
                drop_reasons=reasons,
                metadata=dict(obj),
            )
        raise TypeError(f"unsupported arm type: {type(obj).__name__}")


_SCREENED_TOKEN = object()


@dataclass(frozen=True)
class ScreenedArms:
    kept: tuple[ArmRecord, ...]
    dropped: tuple[ArmRecord, ...]
    dropped_ids: tuple[str, ...]
    _token: object = field(repr=False, compare=False, default=None)

    def __post_init__(self) -> None:
        if self._token is not _SCREENED_TOKEN:
            raise VacuousInstrumentError(
                "ScreenedArms must be constructed via screened(); direct construction refused"
            )


def screened(
    arms: Iterable[ArmRecord | Mapping[str, Any]],
    *,
    screen_fn: Callable[[ArmRecord], tuple[bool, str | None]] | None = None,
) -> ScreenedArms:
    """Single canonical screening funnel for all downstream arm statistics.

    Every arm rejected by its own screen flags (``screen_passed=False``,
    ``dropped=True``, non-empty ``drop_reasons``) or by ``screen_fn`` is placed
    into ``dropped`` and excluded from ``kept``.
    """
    kept: list[ArmRecord] = []
    dropped: list[ArmRecord] = []

    for raw in arms:
        arm = ArmRecord.from_obj(raw)
        reasons = list(arm.drop_reasons)
        ok = arm.screen_passed and not reasons and math.isfinite(arm.value)
        if not math.isfinite(arm.value):
            reasons.append("non-finite value")
        if screen_fn is not None:
            fn_ok, fn_reason = screen_fn(arm)
            if not fn_ok:
                ok = False
                reasons.append(fn_reason or "rejected by screen_fn")
        if ok:
            kept.append(arm)
        else:
            dropped.append(
                ArmRecord(
                    arm_id=arm.arm_id,
                    value=arm.value,
                    side=arm.side,
                    screen_passed=False,
                    drop_reasons=tuple(reasons) or ("screen_rejected",),
                    metadata=arm.metadata,
                )
            )

    return ScreenedArms(
        kept=tuple(kept),
        dropped=tuple(dropped),
        dropped_ids=tuple(a.arm_id for a in dropped),
        _token=_SCREENED_TOKEN,
    )


def require_screened(arms_or_screened: Any) -> ScreenedArms:
    """Enforce that downstream stats receive a valid ``screened()`` output."""
    if not isinstance(arms_or_screened, ScreenedArms) or arms_or_screened._token is not _SCREENED_TOKEN:
        raise VacuousInstrumentError(
            "gate statistics must route through screened(); unscreened inputs refused"
        )
    for arm in arms_or_screened.kept:
        if not arm.screen_passed or arm.drop_reasons:
            raise VacuousInstrumentError(
                f"refusing arm {arm.arm_id!r} rejected by its own screen ({arm.drop_reasons})"
            )
    return arms_or_screened


def _percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile matching numpy/statistics style."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = (len(ordered) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


@dataclass(frozen=True)
class AAGateResult:
    verdict: str
    status: str
    usable_arms: int
    dropped_arms: int
    dropped_ids: tuple[str, ...]
    pair_p95_pct: float | None
    reason: str


def compute_aa_gate(
    screened_arms: ScreenedArms,
    *,
    p95_threshold_pct: float = 2.0,
) -> AAGateResult:
    """Compute AA gate strictly over ``screened()`` kept arms.

    ``< 2`` usable arms returns ``AA_GATE=INVALID`` (never PASS/STOP).
    """
    cohort = require_screened(screened_arms)
    if len(cohort.kept) < 2:
        return AAGateResult(
            verdict="AA_GATE=INVALID",
            status="INVALID",
            usable_arms=len(cohort.kept),
            dropped_arms=len(cohort.dropped),
            dropped_ids=cohort.dropped_ids,
            pair_p95_pct=None,
            reason=f"need >= 2 usable arms after screening, got {len(cohort.kept)}",
        )

    vals = [abs(a.value) for a in cohort.kept]
    pair_p95 = round(_percentile(vals, 0.95), 3)
    if pair_p95 <= p95_threshold_pct:
        return AAGateResult(
            verdict="AA_GATE=PASS",
            status="PASS",
            usable_arms=len(cohort.kept),
            dropped_arms=len(cohort.dropped),
            dropped_ids=cohort.dropped_ids,
            pair_p95_pct=pair_p95,
            reason=f"pair_p95={pair_p95:.3f}% <= {p95_threshold_pct:.3f}%",
        )
    return AAGateResult(
        verdict="AA_GATE=STOP",
        status="STOP",
        usable_arms=len(cohort.kept),
        dropped_arms=len(cohort.dropped),
        dropped_ids=cohort.dropped_ids,
        pair_p95_pct=pair_p95,
        reason=f"pair_p95={pair_p95:.3f}% > {p95_threshold_pct:.3f}%",
    )


@dataclass(frozen=True)
class PermGateResult:
    verdict: str
    status: str
    n_a: int
    n_b: int
    dropped_ids: tuple[str, ...]
    mean_diff: float | None
    p_value: float | None
    reason: str


def compute_permutation_gate(
    screened_arms: ScreenedArms,
    *,
    side_a: str = "A",
    side_b: str = "B",
    alpha: float = 0.05,
    max_exact_n: int = 16,
) -> PermGateResult:
    """Two-sided permutation test strictly over ``screened()`` kept arms.

    An empty side after screening returns ``PERM=INVALID`` (never PASS/FAIL).
    """
    cohort = require_screened(screened_arms)
    vals_a = [a.value for a in cohort.kept if a.side == side_a]
    vals_b = [a.value for a in cohort.kept if a.side == side_b]

    if not vals_a or not vals_b:
        return PermGateResult(
            verdict="PERM=INVALID",
            status="INVALID",
            n_a=len(vals_a),
            n_b=len(vals_b),
            dropped_ids=cohort.dropped_ids,
            mean_diff=None,
            p_value=None,
            reason=f"empty permutation side after screening (n_a={len(vals_a)}, n_b={len(vals_b)})",
        )

    pooled = vals_a + vals_b
    n_a = len(vals_a)
    obs_diff = statistics.fmean(vals_b) - statistics.fmean(vals_a)
    total_n = len(pooled)

    if total_n <= max_exact_n:
        extreme = 0
        total_perms = 0
        for idx_a in itertools.combinations(range(total_n), n_a):
            idx_set = set(idx_a)
            grp_a = [pooled[i] for i in idx_a]
            grp_b = [pooled[i] for i in range(total_n) if i not in idx_set]
            diff = statistics.fmean(grp_b) - statistics.fmean(grp_a)
            total_perms += 1
            if abs(diff) >= abs(obs_diff) - 1e-12:
                extreme += 1
        p_val = extreme / total_perms
    else:
        # Deterministic equidistant rank-order split fallback when exact C(n, k) is large.
        # Keeps the module pure-stdlib and deterministic without unseeded randomness.
        import random

        rng = random.Random(20260908)
        n_mc = 2000
        extreme = 0
        indices = list(range(total_n))
        for _ in range(n_mc):
            chosen = set(rng.sample(indices, n_a))
            grp_a = [pooled[i] for i in chosen]
            grp_b = [pooled[i] for i in indices if i not in chosen]
            diff = statistics.fmean(grp_b) - statistics.fmean(grp_a)
            if abs(diff) >= abs(obs_diff) - 1e-12:
                extreme += 1
        p_val = (extreme + 1) / (n_mc + 1)

    status = "PASS" if p_val <= alpha else "INCONCLUSIVE"
    verdict = f"PERM={status}"
    return PermGateResult(
        verdict=verdict,
        status=status,
        n_a=len(vals_a),
        n_b=len(vals_b),
        dropped_ids=cohort.dropped_ids,
        mean_diff=round(obs_diff, 6),
        p_value=round(p_val, 6),
        reason=f"obs_diff={obs_diff:.6f}, p={p_val:.6f} (alpha={alpha})",
    )


def gate_run_all(
    arms: Iterable[ArmRecord | Mapping[str, Any]],
    *,
    screen_fn: Callable[[ArmRecord], tuple[bool, str | None]] | None = None,
    p95_threshold_pct: float = 2.0,
) -> tuple[ScreenedArms, AAGateResult]:
    """Convenience entrypoint that guarantees screening before AA gate."""
    cohort = screened(arms, screen_fn=screen_fn)
    return cohort, compute_aa_gate(cohort, p95_threshold_pct=p95_threshold_pct)
