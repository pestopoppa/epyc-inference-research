#!/usr/bin/env python3
"""Detector and structured contention-log writer for unwrapped build bypasses (REGIONLOCK-1).

A `cmake --build` / `cc1plus` / `clang++` / `ninja` burst that skips `region-lock`
runs straight through a held `bench` lock because `region-lock` is advisory to callers
only. This module inspects active `region-lock` bench locks alongside live `/proc` CPU
deltas and lineage, flagging any unwrapped compiler/builder burst overlapping a held
`bench` region as an explicit `UNWRAPPED_BUILD_BYPASS` contention event.

Wrapped builds (descendants of the active `region-lock` holder PID — e.g. an
AutoKernel CPU run compiling inside its own held `bench` claim, or a `build`-role
claim on disjoint regions) do NOT false-positive.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

HZ = os.sysconf("SC_CLK_TCK")
_SIBLINGS = "/sys/devices/system/cpu/cpu{}/topology/thread_siblings_list"

BUILD_BYPASS_EVENT = "UNWRAPPED_BUILD_BYPASS"
BUILD_BURST_COMMS = frozenset(
    {
        "cc1plus",
        "cc1",
        "clang++",
        "clang",
        "ninja",
        "cmake",
        "c++",
        "g++",
        "gcc",
        "lld",
        "ld",
        "ar",
        "lto-wrapper",
        "make",
    }
)
DEFAULT_BENCH_ROLES = frozenset({"bench", "bench-cpu", "bench-gpu"})
DEFAULT_BUILD_ROLES = frozenset({"build"})
DEFAULT_MIN_BUILD_CPU_PCT = 25.0

REGION_CORE_RANGE: dict[str, tuple[int, int]] = {
    "q0": (0, 23),
    "q1": (24, 47),
    "q2": (48, 71),
    "q3": (72, 95),
}


def parse_cpu_list(spec: Any) -> set[int]:
    """Parse a taskset-style CPU list (e.g. '0-95', '3,5,88-91') into a set of ints."""
    out: set[int] = set()
    for part in str(spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                a, b = part.split("-", 1)
                lo, hi = int(a), int(b)
                if hi >= lo:
                    out |= set(range(lo, hi + 1))
            else:
                out.add(int(part))
        except ValueError:
            continue
    return out


def expand_logical_cpus(
    physical_cpus: Iterable[int],
    *,
    sibling_path: str = _SIBLINGS,
    max_cpu: int = 4096,
) -> set[int]:
    """Expand physical core IDs to all logical CPUs sharing those physical cores."""
    bench = set(physical_cpus)
    if not bench:
        return set()
    out: set[int] = set()
    seen_any = False
    for cpu in range(max_cpu):
        path = sibling_path.format(cpu)
        if not os.path.exists(path):
            if cpu > 256:
                break
            continue
        seen_any = True
        try:
            with open(path, encoding="utf-8") as fh:
                sibs = parse_cpu_list(fh.read().strip())
        except OSError:
            continue
        if sibs & bench:
            out |= sibs
    if not seen_any or not out:
        return bench
    return out


def region_physical_cpus(regions: Iterable[str]) -> set[int]:
    """Map atomic region names (q0..q3) to their physical CPU core IDs."""
    cores: set[int] = set()
    for reg in regions:
        bounds = REGION_CORE_RANGE.get(str(reg).strip())
        if bounds is not None:
            cores.update(range(bounds[0], bounds[1] + 1))
    return cores


def default_lock_dir(environ: Mapping[str, str] | None = None) -> Path:
    """Resolve the orchestrator region-lock directory using the same env precedence."""
    env = os.environ if environ is None else environ
    for name in ("ORCHESTRATOR_TMP_DIR", "ORCHESTRATOR_PATHS_TMP_DIR"):
        val = env.get(name)
        if val:
            return Path(val)
    return Path("/mnt/raid0/llm/tmp")


def _is_flock_held(path: Path) -> bool:
    """Return True iff an exclusive flock is currently held on `path`."""
    if not path.exists():
        return False
    try:
        with open(path, "a+b") as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            return False
    except OSError:
        return True


def _parse_int_pid(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        pid = int(value)
    except (TypeError, ValueError):
        return None
    return pid if pid > 0 else None


def read_held_region_locks(
    lock_dir: str | Path | None = None,
    *,
    roles: Iterable[str] | None = None,
    verify_flock: bool = True,
) -> list[dict[str, Any]]:
    """Read active per-role region-lock payloads from `lock_dir`."""
    root = Path(lock_dir) if lock_dir is not None else default_lock_dir()
    if not root.is_dir():
        return []
    role_filter = {str(r).strip().lower() for r in roles} if roles is not None else None
    held: list[dict[str, Any]] = []
    for lock_file in sorted(root.glob("cpu_region.*.*.lock")):
        if lock_file.name.startswith("cpu_region.GLOBAL."):
            continue
        parts = lock_file.name.split(".")
        # Expected filename: cpu_region.<role>.<region>.lock
        if len(parts) < 4:
            continue
        file_role = ".".join(parts[1:-2])
        file_region = parts[-2]
        if verify_flock and not _is_flock_held(lock_file):
            continue
        payload: dict[str, Any] = {}
        try:
            raw = lock_file.read_text(encoding="utf-8").strip()
            if raw:
                loaded = json.loads(raw)
                if isinstance(loaded, Mapping):
                    payload = dict(loaded)
        except (OSError, ValueError):
            payload = {}
        role = str(payload.get("role") or file_role).strip()
        region = str(payload.get("region") or file_region).strip()
        if role_filter is not None and role.lower() not in role_filter:
            continue
        rec = dict(payload)
        rec["role"] = role
        rec["region"] = region
        rec["pid"] = _parse_int_pid(payload.get("pid"))
        rec["lock_path"] = str(lock_file)
        held.append(rec)
    return held


def normalize_held_locks(held_locks: Any) -> list[dict[str, Any]]:
    """Normalize either flat holder dicts or `region-lock status --json` structures."""
    if held_locks is None:
        return []
    rows = held_locks.get("regions", []) if isinstance(held_locks, Mapping) else held_locks
    out: list[dict[str, Any]] = []
    for item in rows:
        if not isinstance(item, Mapping):
            continue
        if "holders" in item and isinstance(item["holders"], Sequence):
            region = item.get("region")
            for holder in item["holders"]:
                if not isinstance(holder, Mapping):
                    continue
                rec = dict(holder)
                if region and not rec.get("region"):
                    rec["region"] = region
                rec["pid"] = _parse_int_pid(rec.get("pid"))
                out.append(rec)
        else:
            rec = dict(item)
            rec["pid"] = _parse_int_pid(rec.get("pid"))
            out.append(rec)
    return out


def _read_proc_stat_entry(pid_dir: Path) -> tuple[int, str, int, int] | None:
    try:
        raw = (pid_dir / "stat").read_text(encoding="utf-8", errors="replace")
        open_idx = raw.index("(")
        close_idx = raw.rindex(")")
        comm = raw[open_idx + 1 : close_idx]
        fields = raw[close_idx + 2 :].split()
        ppid = int(fields[1]) if len(fields) > 1 else 0
        ticks = int(fields[11]) + int(fields[12])
        last_cpu = int(fields[36]) if len(fields) > 36 else -1
        return ticks, comm, ppid, last_cpu
    except (OSError, ValueError, IndexError):
        return None


def _read_proc_status(pid_dir: Path) -> tuple[str, int | None]:
    allowed = ""
    ppid: int | None = None
    try:
        for line in (pid_dir / "status").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Cpus_allowed_list:"):
                allowed = line.split(":", 1)[1].strip()
            elif line.startswith("PPid:"):
                try:
                    val = int(line.split(":", 1)[1].strip())
                    if val > 0:
                        ppid = val
                except ValueError:
                    pass
    except OSError:
        pass
    return allowed, ppid


def build_proc_lineage(
    proc: str | Path = "/proc",
) -> tuple[dict[int, int], dict[int, set[int]]]:
    """Read parent/child PID relationships from `proc` without invoking external commands."""
    proc_root = Path(proc)
    ppid_map: dict[int, int] = {}
    children_map: dict[int, set[int]] = {}
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return ppid_map, children_map

    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        stat_row = _read_proc_stat_entry(entry)
        ppid = stat_row[2] if stat_row is not None and stat_row[2] > 0 else 0
        if ppid <= 0:
            _, status_ppid = _read_proc_status(entry)
            if status_ppid is not None:
                ppid = status_ppid
        if ppid > 0:
            ppid_map[pid] = ppid
            children_map.setdefault(ppid, set()).add(pid)

        task_dir = entry / "task"
        if task_dir.is_dir():
            try:
                for thread_dir in task_dir.iterdir():
                    cfile = thread_dir / "children"
                    if not cfile.is_file():
                        continue
                    try:
                        for tok in cfile.read_text(encoding="utf-8", errors="replace").split():
                            child = int(tok)
                            if child > 0:
                                children_map.setdefault(pid, set()).add(child)
                                ppid_map.setdefault(child, pid)
                    except (OSError, ValueError):
                        continue
            except OSError:
                pass
    return ppid_map, children_map


def is_descendant_of_any(
    pid: int,
    ancestor_pids: Iterable[int],
    *,
    ppid_map: Mapping[int, int] | None = None,
    children_map: Mapping[int, set[int]] | None = None,
    proc: str | Path = "/proc",
    max_depth: int = 64,
) -> bool:
    """Return True if `pid` equals or descends from any PID in `ancestor_pids`."""
    roots = {p for p in ancestor_pids if p > 0}
    if not roots:
        return False
    if pid in roots:
        return True

    if ppid_map is None or children_map is None:
        ppid_map, children_map = build_proc_lineage(proc)

    cur = pid
    seen: set[int] = {cur}
    for _ in range(max_depth):
        parent = ppid_map.get(cur, 0)
        if parent <= 0:
            break
        if parent in roots:
            return True
        if parent in seen:
            break
        seen.add(parent)
        cur = parent

    # Fallback traversal down children_map if ppid links were omitted in synthetic /proc.
    frontier = list(roots)
    visited = set(roots)
    depth = 0
    while frontier and depth < max_depth:
        next_frontier: list[int] = []
        for node in frontier:
            for child in children_map.get(node, ()):
                if child == pid:
                    return True
                if child not in visited:
                    visited.add(child)
                    next_frontier.append(child)
        frontier = next_frontier
        depth += 1
    return False


def _holder_logical_cpus(
    holders: Sequence[Mapping[str, Any]],
    *,
    sibling_path: str,
) -> set[int]:
    regions = [str(h["region"]) for h in holders if h.get("region")]
    phys = region_physical_cpus(regions)
    if not phys:
        return set(range(192))
    return expand_logical_cpus(phys, sibling_path=sibling_path)


def _snapshot_for_bypass(proc: str | Path = "/proc") -> dict[int, tuple[int, str, int, int]]:
    out: dict[int, tuple[int, str, int, int]] = {}
    proc_root = Path(proc)
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return out
    for entry in entries:
        if not entry.name.isdigit():
            continue
        row = _read_proc_stat_entry(entry)
        if row is not None:
            out[int(entry.name)] = row
    return out


def detect_unwrapped_build_bypass(
    samples: Sequence[Mapping[str, Any]] | None = None,
    *,
    prev: Mapping[int, tuple[Any, ...]] | None = None,
    dt: float | None = None,
    proc: str | Path = "/proc",
    lock_dir: str | Path | None = None,
    held_locks: Any = None,
    verify_flock: bool = True,
    bench_logical: Iterable[int] | None = None,
    sibling_path: str = _SIBLINGS,
    min_build_cpu_pct: float = DEFAULT_MIN_BUILD_CPU_PCT,
    build_comms: Iterable[str] = BUILD_BURST_COMMS,
    bench_roles: Iterable[str] = DEFAULT_BENCH_ROLES,
    build_roles: Iterable[str] = DEFAULT_BUILD_ROLES,
    timestamp: float | None = None,
) -> list[dict[str, Any]]:
    """Detect unwrapped compiler/builder CPU bursts running across a held `bench` lock.

    Parameters
    ----------
    samples:
        Optional pre-computed process rows ``{pid, comm, pct, allowed?, last_cpu?}``.
        When omitted, ``prev`` and ``dt`` must be provided so CPU deltas are read from
        ``proc``.
    held_locks:
        Optional explicit holder list or ``region-lock status --json`` output. When
        omitted, active locks are read from ``lock_dir`` (with live ``flock`` checks
        when ``verify_flock=True``).
    """
    if held_locks is not None:
        all_holders = normalize_held_locks(held_locks)
    else:
        all_holders = read_held_region_locks(lock_dir, verify_flock=verify_flock)

    bench_role_set = {str(r).strip().lower() for r in bench_roles}
    build_role_set = {str(r).strip().lower() for r in build_roles}

    bench_holders = [
        h for h in all_holders if str(h.get("role", "")).strip().lower() in bench_role_set
    ]
    if not bench_holders:
        return []

    build_holders = [
        h for h in all_holders if str(h.get("role", "")).strip().lower() in build_role_set
    ]

    if bench_logical is not None:
        bench_cpus = set(bench_logical)
    else:
        bench_cpus = _holder_logical_cpus(bench_holders, sibling_path=sibling_path)

    bench_holder_pids = {p for h in bench_holders if (p := _parse_int_pid(h.get("pid"))) is not None}
    build_holder_pids = {p for h in build_holders if (p := _parse_int_pid(h.get("pid"))) is not None}

    candidate_rows: list[dict[str, Any]] = []
    if samples is not None:
        for row in samples:
            pid = _parse_int_pid(row.get("pid"))
            if pid is None:
                continue
            candidate_rows.append(
                {
                    "pid": pid,
                    "comm": str(row.get("comm", "")),
                    "pct": float(row.get("pct", 0.0)),
                    "allowed": row.get("allowed"),
                    "last_cpu": row.get("last_cpu", -1),
                }
            )
    else:
        if prev is None or dt is None or dt <= 0:
            raise ValueError("detect_unwrapped_build_bypass requires either samples or (prev, dt > 0)")
        cur = _snapshot_for_bypass(proc)
        for pid, (ticks, comm, _ppid, last_cpu) in cur.items():
            if pid not in prev:
                continue
            prev_ticks = int(prev[pid][0])
            pct = 100.0 * (ticks - prev_ticks) / HZ / dt
            candidate_rows.append(
                {
                    "pid": pid,
                    "comm": comm,
                    "pct": pct,
                    "allowed": None,
                    "last_cpu": last_cpu,
                }
            )

    build_comm_set = {str(c).strip().lower() for c in build_comms}
    ppid_map, children_map = build_proc_lineage(proc)
    ts = time.time() if timestamp is None else float(timestamp)
    iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))

    events: list[dict[str, Any]] = []
    for row in candidate_rows:
        pid = row["pid"]
        comm = row["comm"]
        comm_norm = os.path.basename(comm).strip().lower()
        if comm_norm not in build_comm_set:
            continue
        pct = float(row["pct"])
        if pct < min_build_cpu_pct:
            continue

        allowed = row["allowed"]
        if allowed is None:
            allowed, _ = _read_proc_status(Path(proc) / str(pid))
        allowed_cpus = parse_cpu_list(allowed)
        last_cpu = int(row.get("last_cpu", -1))

        if allowed_cpus:
            if not (allowed_cpus & bench_cpus):
                continue
        elif last_cpu >= 0 and last_cpu not in bench_cpus:
            continue

        # Wrapped under an active bench holder (e.g. AK CPU run compiling inside its claim).
        if is_descendant_of_any(
            pid,
            bench_holder_pids,
            ppid_map=ppid_map,
            children_map=children_map,
            proc=proc,
        ):
            continue

        # Wrapped under an active build holder whose held regions cover non-bench cores.
        if build_holder_pids and is_descendant_of_any(
            pid,
            build_holder_pids,
            ppid_map=ppid_map,
            children_map=children_map,
            proc=proc,
        ):
            # Find the build holders owning this descendant, check if they overlap bench_cpus.
            owning_build = [
                h
                for h in build_holders
                if (hp := _parse_int_pid(h.get("pid"))) is not None
                and is_descendant_of_any(
                    pid, {hp}, ppid_map=ppid_map, children_map=children_map, proc=proc
                )
            ]
            build_cpus = _holder_logical_cpus(owning_build, sibling_path=sibling_path)
            if not (build_cpus & bench_cpus):
                continue

        # Attribute overlapping bench holders.
        overlapping_holders = []
        for holder in bench_holders:
            h_reg = holder.get("region")
            if h_reg:
                h_cpus = expand_logical_cpus(
                    region_physical_cpus([str(h_reg)]), sibling_path=sibling_path
                )
                if allowed_cpus and h_cpus and not (allowed_cpus & h_cpus):
                    continue
            overlapping_holders.append(holder)
        if not overlapping_holders:
            overlapping_holders = list(bench_holders)

        primary = overlapping_holders[0]
        events.append(
            {
                "event": BUILD_BYPASS_EVENT,
                "severity": "CONTENTION",
                "pid": pid,
                "ppid": ppid_map.get(pid, 0),
                "comm": comm,
                "cpu_pct": round(pct, 1),
                "last_cpu": last_cpu,
                "allowed": str(allowed or ""),
                "held_lock_role": primary.get("role", "bench"),
                "held_lock_pid": primary.get("pid"),
                "held_lock_tag": primary.get("request_tag") or primary.get("tag"),
                "held_regions": sorted(
                    {str(h["region"]) for h in overlapping_holders if h.get("region")}
                ),
                "held_holders": [
                    {
                        "region": h.get("region"),
                        "role": h.get("role"),
                        "pid": h.get("pid"),
                        "request_tag": h.get("request_tag") or h.get("tag"),
                    }
                    for h in overlapping_holders
                ],
                "timestamp": round(ts, 3),
                "iso": iso,
            }
        )

    events.sort(key=lambda e: (-float(e["cpu_pct"]), int(e["pid"])))
    return events


def write_bypass_events(
    log_path: str | Path,
    events: Sequence[Mapping[str, Any]],
    *,
    label: str | None = None,
) -> int:
    """Append structured `UNWRAPPED_BUILD_BYPASS` JSONL records to `log_path`."""
    if not events:
        return 0
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("a", encoding="utf-8") as fh:
        for ev in events:
            row = dict(ev)
            if label is not None and "label" not in row:
                row["label"] = label
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            written += 1
        fh.flush()
    return written
