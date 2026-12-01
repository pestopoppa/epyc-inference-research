#!/usr/bin/env python3
"""LR-8 periodic cleanup consolidation helper (inactive-by-default isolated prep).

Consolidates two existing host-hygiene responsibilities without duplicating apply logic,
restarting/killing live daemons, or touching `scripts/coordination/**`:

1. `opencode_event_reaper` `once` / `once-status` duty on an explicit 1800-second cadence
   with a strict fail-closed three-state (`present` / `absent` / `unobservable`) SQLite
   VACUUM guard. Scope is strictly limited to opencode's `event` table in idle sessions
   — never touching `session`, `message`, `part`, or other harness transcripts.
2. `codex_retention_reaper.py` report-only daily heavy-phase duty (86400-second cadence)
   gated by the three-valued CPU-region interlock (`quiet-host`, `cpu-window.json`, and
   `region-lock status --json`). Never invokes or duplicates `codex_retention_reaper apply`.

Remains INACTIVE by default (`enabled=False` unless explicitly activated after an
owning-session runtime handover). All alarms are emitted through one unified structured
alarm sink (`AlarmRecord` / `AlarmCollector`) covering failures, blind observations,
handover refusals, daemon conflicts, and daily-duty starvation.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

SCHEMA = "epyc.lr8_periodic_cleanup_tick.v1"
OPENCODE_CADENCE_S = 1800
CODEX_HEAVY_CADENCE_S = 86400
HEAVY_STARVED_S = 3 * 86400
OPENCODE_IDLE_HOURS = 2.0
OPENCODE_TIMEOUT_S = 900
CODEX_TIMEOUT_S = 1800
OPENCODE_STDOUT_MAX_BYTES = 8192

EVENT_CAPABILITY = "LR8_ONCE_STATUS_V1"
EVENT_STATUS_RE = re.compile(
    r"^LR8_ONCE_STATUS_V1 state=(present|absent|unobservable) prune_rc=([0-9]{1,3})$",
    re.M,
)

OPENCODE_ALARM_KEY = "opencode-event-duty"
CODEX_ALARM_KEY = "codex-report-duty"

OPENCODE_ALLOWED_TABLES = frozenset({"event"})
OPENCODE_FORBIDDEN_TABLES = frozenset({"session", "message", "part"})
OPENCODE_FORBIDDEN_TARGETS = ("claude", "codex", "hermes", "transcript")
CODEX_ALLOWED_SUBCOMMAND = "report"

ACTIVE_ENV_FLAGS = ("LR8_CLEANUP_ENABLE", "HYGIENE_OPENCODE_EVENTS")


def _now_iso(now_ts: float | None = None) -> str:
    ts = time.time() if now_ts is None else now_ts
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.pending")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp_path, path)


def _default_run(
    argv: list[str], *, timeout: int = 60, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


@dataclass(frozen=True)
class CleanupConfig:
    """Isolated runtime configuration for the LR-8 periodic cleanup helper."""

    enabled: bool = False
    dry_run: bool = False
    root: Path = Path("/workspace")
    state_dir: Path = Path("/mnt/raid0/llm/epyc-root/logs/hygiene-prep")
    registry_path: Path = Path("/workspace/scripts/coordination/observer_registry.json")
    opencode_reaper_script: Path = Path("/workspace/scripts/system/opencode_event_reaper.sh")
    opencode_db_path: Path = Path("/home/node/.local/share/opencode/opencode.db")
    opencode_mark: str = "opencode "
    codex_reaper_script: Path = Path("/workspace/scripts/system/codex_retention_reaper.py")
    region_lock_bin: Path = Path("/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock")
    cpu_window_path: Path = Path("/mnt/raid0/llm/autokernel/cpu-window.json")
    quiet_host_dir: Path = Path("/mnt/raid0/llm/epyc-root/coordination/quiet-host")
    proc_root: Path = Path("/proc")
    opencode_cadence_s: int = OPENCODE_CADENCE_S
    codex_cadence_s: int = CODEX_HEAVY_CADENCE_S
    heavy_starved_s: int = HEAVY_STARVED_S
    opencode_idle_hours: float = OPENCODE_IDLE_HOURS

    @classmethod
    def from_env(
        cls,
        *,
        enabled: bool | None = None,
        dry_run: bool = False,
        env: dict[str, str] | None = None,
        **overrides: Any,
    ) -> "CleanupConfig":
        """Build config remaining inactive unless explicitly enabled by caller or env."""
        environ = os.environ if env is None else env
        if enabled is None:
            is_enabled = any(environ.get(flag) == "1" for flag in ACTIVE_ENV_FLAGS)
        else:
            is_enabled = bool(enabled)
        return cls(enabled=is_enabled, dry_run=dry_run, **overrides)


@dataclass(frozen=True)
class AlarmRecord:
    """Unified structured failure / blind / starvation alarm."""

    key: str
    severity: str
    kind: str
    duty: str
    message: str
    at: str
    evidence: dict[str, Any] = field(default_factory=dict)


class AlarmCollector:
    """Unified in-memory + isolated-state alarm tracker (never touches coordination bus)."""

    def __init__(self, initial_active: dict[str, dict[str, Any]] | None = None) -> None:
        self.active: dict[str, dict[str, Any]] = dict(initial_active or {})
        self.events: list[dict[str, Any]] = []

    def emit(
        self,
        *,
        key: str,
        severity: str,
        kind: str,
        duty: str,
        message: str,
        evidence: dict[str, Any] | None = None,
        now_ts: float | None = None,
    ) -> AlarmRecord:
        rec = AlarmRecord(
            key=key,
            severity=severity,
            kind=kind,
            duty=duty,
            message=message,
            at=_now_iso(now_ts),
            evidence=dict(evidence or {}),
        )
        rec_dict = asdict(rec)
        self.active[key] = rec_dict
        self.events.append({"action": "raise", **rec_dict})
        return rec

    def clear(self, *, key: str, duty: str, message: str, now_ts: float | None = None) -> bool:
        was_active = key in self.active
        self.active.pop(key, None)
        self.events.append(
            {
                "action": "clear",
                "key": key,
                "duty": duty,
                "message": message,
                "at": _now_iso(now_ts),
                "was_active": was_active,
            }
        )
        return was_active


@dataclass(frozen=True)
class ChannelVerdict:
    """Single read-only observation channel verdict."""

    name: str
    state: str  # present | absent | unavailable
    detail: str


@dataclass(frozen=True)
class ObserverResult:
    """Three-valued observer verdict folded across independent channels."""

    state: str  # present | absent | unobservable
    why: str
    channels: tuple[ChannelVerdict, ...]


@dataclass(frozen=True)
class VacuumDecision:
    """Fail-closed SQLite VACUUM guard output."""

    permitted: bool
    flag: str | None
    alarm_kind: str | None
    reason: str


def observe_proc_scan(
    mark: str = "opencode ",
    proc_root: Path = Path("/proc"),
    self_pid: int | None = None,
) -> ChannelVerdict:
    """Read-only /proc cmdline scan; unreadable /proc entries fail closed as unavailable."""
    me = os.getpid() if self_pid is None else self_pid
    try:
        entries = sorted(proc_root.iterdir(), key=lambda p: p.name)
    except OSError as exc:
        return ChannelVerdict("proc_scan", "unavailable", f"/proc unreadable: {exc}")

    inspected = 0
    for entry in entries:
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        cmdline_path = entry / "cmdline"
        try:
            raw = cmdline_path.read_bytes()
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError as exc:
            return ChannelVerdict(
                "proc_scan", "unavailable", f"pid {entry.name} cmdline unreadable: {exc}"
            )
        inspected += 1
        cmd = " ".join(part.decode(errors="replace") for part in raw.split(b"\0") if part)
        if mark in cmd:
            return ChannelVerdict("proc_scan", "present", f"matched mark={mark!r} pid={entry.name}")
    if inspected == 0:
        return ChannelVerdict("proc_scan", "unavailable", "no other /proc entries inspected")
    return ChannelVerdict("proc_scan", "absent", f"mark={mark!r} absent across {inspected} pids")


def observe_db_fd(
    db_path: Path | None,
    proc_root: Path = Path("/proc"),
    self_pid: int | None = None,
) -> ChannelVerdict:
    """Read-only /proc/*/fd walk checking whether any process holds opencode.db open."""
    if db_path is None or not str(db_path):
        return ChannelVerdict("db_fd", "unavailable", "db path empty")
    if not db_path.exists():
        return ChannelVerdict("db_fd", "unavailable", f"db missing: {db_path}")
    real_db = os.path.realpath(db_path)
    targets = {real_db, f"{real_db}-wal", f"{real_db}-shm"}
    me = os.getpid() if self_pid is None else self_pid

    try:
        entries = sorted(proc_root.iterdir(), key=lambda p: p.name)
    except OSError as exc:
        return ChannelVerdict("db_fd", "unavailable", f"/proc unreadable: {exc}")

    inspected = 0
    for entry in entries:
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        fd_dir = entry / "fd"
        try:
            fds = list(fd_dir.iterdir())
        except OSError:
            continue
        inspected += 1
        for fd in fds:
            try:
                link_target = os.readlink(fd)
            except OSError:
                continue
            if link_target in targets:
                return ChannelVerdict("db_fd", "present", f"pid {entry.name} holds {link_target}")
    if inspected == 0:
        return ChannelVerdict("db_fd", "unavailable", "no /proc/<pid>/fd directory inspectable")
    return ChannelVerdict("db_fd", "absent", f"no open fd for {real_db}")


def fold_observer_channels(channels: list[ChannelVerdict]) -> ObserverResult:
    """Fold channels using observer_guard.sh three-valued truth table."""
    valid_states = {"present", "absent", "unavailable"}
    normalized = [
        ch
        if ch.state in valid_states
        else ChannelVerdict(ch.name, "unavailable", f"invalid state {ch.state!r}")
        for ch in channels
    ]
    present = [ch.name for ch in normalized if ch.state == "present"]
    absent = [ch.name for ch in normalized if ch.state == "absent"]
    unavail = [f"{ch.name}({ch.detail})" for ch in normalized if ch.state == "unavailable"]

    if present and absent:
        return ObserverResult(
            "unobservable",
            f"channels DISAGREE: present={present} absent={absent}",
            tuple(normalized),
        )
    if present:
        return ObserverResult("present", f"present per {present}", tuple(normalized))
    if absent and not unavail:
        return ObserverResult("absent", f"absent per {absent}; no channel unavailable", tuple(normalized))
    if absent and unavail:
        return ObserverResult(
            "unobservable",
            f"partial blindness: absent={absent} unavailable={unavail}",
            tuple(normalized),
        )
    return ObserverResult(
        "unobservable",
        f"no identity channel evaluable: unavailable={unavail}",
        tuple(normalized),
    )


def observe_opencode(config: CleanupConfig) -> ObserverResult:
    """Run independent proc_scan and db_fd channels and fold fail-closed."""
    channels = [observe_proc_scan(config.opencode_mark, config.proc_root)]
    if str(config.opencode_db_path):
        channels.append(observe_db_fd(config.opencode_db_path, config.proc_root))
    return fold_observer_channels(channels)


def vacuum_decision(observation: ObserverResult) -> VacuumDecision:
    """Strictly fail-closed SQLite VACUUM guard: ONLY `absent` permits `--vacuum`."""
    if observation.state == "absent":
        return VacuumDecision(
            permitted=True,
            flag="--vacuum",
            alarm_kind=None,
            reason=f"opencode absent ({observation.why}); VACUUM permitted",
        )
    if observation.state == "present":
        return VacuumDecision(
            permitted=False,
            flag=None,
            alarm_kind=None,
            reason=f"opencode present ({observation.why}); VACUUM withheld",
        )
    return VacuumDecision(
        permitted=False,
        flag=None,
        alarm_kind="blind",
        reason=f"opencode unobservable ({observation.why}); VACUUM withheld + blind alarm",
    )


def validate_opencode_prune_argv(argv: list[str], observation_state: str) -> None:
    """Enforce opencode event-only scope and fail-closed VACUUM invariant on prune argv."""
    joined = " ".join(argv).lower()
    for forbidden in OPENCODE_FORBIDDEN_TARGETS:
        if forbidden in joined:
            raise ValueError(f"forbidden harness/transcript target in opencode argv: {forbidden!r}")
    for table in OPENCODE_FORBIDDEN_TABLES:
        if re.search(rf"\b{table}s?\b", joined):
            raise ValueError(f"forbidden opencode table reference in argv: {table!r}")
    if "--keep-days" in argv:
        raise ValueError("--keep-days one-shot mode is disallowed in periodic reaper duty")
    if "--idle-hours" not in argv:
        raise ValueError("opencode reaper must restrict to idle sessions via --idle-hours")
    if "--apply" not in argv:
        raise ValueError("opencode event reaper invocation requires --apply")
    if "--vacuum" in argv and observation_state != "absent":
        raise ValueError(
            f"fail-closed VACUUM guard violated: --vacuum passed while state={observation_state!r}"
        )


def find_opencode_daemon_copies(
    proc_root: Path = Path("/proc"), self_pid: int | None = None
) -> list[int]:
    """Strict read-only scan for legacy `opencode_event_reaper.sh` daemon processes."""
    me = os.getpid() if self_pid is None else self_pid
    hits: list[int] = []
    inspected = 0
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            if entry.exists():
                raise
            continue
        inspected += 1
        argv = raw.split(b"\0")
        if any(Path(a.decode(errors="replace")).name == "opencode_event_reaper.sh" for a in argv[:3] if a):
            hits.append(int(entry.name))
    if inspected == 0:
        raise OSError("process scan inspected no other process")
    return hits


def validate_opencode_handover(
    config: CleanupConfig, expected_log: Path
) -> tuple[bool, str, str]:
    """Verify scheduled handover contract before invoking opencode duty.

    Returns `(ok, alarm_kind, reason)`.
    """
    try:
        reg = json.loads(config.registry_path.read_text())
        rows = [r for r in reg["observers"] if r.get("id") == "opencode_event_reaper"]
        if len(rows) != 1:
            return False, "handover_refused", "expected exactly one opencode_event_reaper row"
        row = rows[0]
        rt = row["runtime"]
        max_age = rt["max_age_s"]
        if (
            rt.get("mode") != "scheduled"
            or rt.get("scheduler") != "host_hygiene_tick"
            or rt.get("restart_on_stale") is not False
            or rt.get("relaunch_if_down") is not False
            or rt.get("log") != str(expected_log)
            or rt.get("start_argv")
            or row.get("script") != "scripts/system/opencode_event_reaper.sh"
        ):
            return False, "handover_refused", "scheduled owner handover contract is incomplete"
        if (
            isinstance(max_age, bool)
            or not isinstance(max_age, (int, float))
            or not math.isfinite(max_age)
            or max_age <= 0
        ):
            return False, "handover_refused", "scheduled log max_age_s must be finite and > 0"
        source_text = config.opencode_reaper_script.read_text()[:262144]
        if EVENT_CAPABILITY not in source_text:
            return False, "handover_refused", "reaper script lacks LR8_ONCE_STATUS_V1 capability"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return False, "handover_refused", f"handover validation error: {exc}"

    try:
        copies = find_opencode_daemon_copies(config.proc_root)
    except OSError as exc:
        return False, "blind", f"opencode daemon observation is blind: {exc}"
    if copies:
        return False, "daemon_conflict", f"legacy opencode reaper daemon present: pids={copies}"
    return True, "", "handover verified"


def check_cpu_region_gate(
    config: CleanupConfig,
    run_fn: Callable[..., subprocess.CompletedProcess[str] | None] = _default_run,
    now_ts: float | None = None,
) -> tuple[bool, str]:
    """Three-valued fail-closed CPU-region interlock for heavy/report duties."""
    now_dt = dt.datetime.fromtimestamp(
        time.time() if now_ts is None else now_ts, tz=dt.timezone.utc
    )
    try:
        if config.quiet_host_dir.is_dir():
            grants = sorted(
                p.name
                for p in config.quiet_host_dir.iterdir()
                if p.is_file() and not p.name.startswith(".")
            )
            if grants:
                return False, f"DEFER-QUIET-HOST quiet-host grant active: {grants[0]}"
    except OSError as exc:
        return False, f"quiet-host dir unreadable: {exc}"

    try:
        cw = json.loads(config.cpu_window_path.read_text())
        exp = cw.get("expires_at")
        expired = False
        if exp:
            expired = dt.datetime.fromisoformat(exp.replace("Z", "+00:00")) < now_dt
        if not expired and (cw.get("loop_holds_claim") or cw.get("state") == "closing"):
            return (
                False,
                f"autokernel cpu-window busy: state={cw.get('state')} "
                f"holds_claim={cw.get('loop_holds_claim')}",
            )
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError) as exc:
        return False, f"cpu-window unreadable: {exc}"

    cp = run_fn([str(config.region_lock_bin), "status", "--json"], timeout=30)
    if cp is None or cp.returncode != 0:
        return False, "region-lock status unreadable"
    try:
        rows = json.loads(cp.stdout)
        if not isinstance(rows, list):
            return False, "region-lock status malformed"
    except ValueError:
        return False, "region-lock status not JSON"
    held = [r.get("region") for r in rows if isinstance(r, dict) and r.get("global_held")]
    if held:
        return False, f"CPU regions held: {held}"
    return True, "no CPU region claimed"


def run_opencode_event_duty(
    state: dict[str, Any],
    config: CleanupConfig,
    alarms: AlarmCollector,
    *,
    now_ts: float | None = None,
    run_fn: Callable[..., subprocess.CompletedProcess[str] | None] = _default_run,
    gate_fn: Callable[[CleanupConfig], tuple[bool, str]] | None = None,
) -> dict[str, Any]:
    """Execute one scheduled opencode event-only `once-status` duty on 1800s cadence."""
    now = time.time() if now_ts is None else now_ts
    expected_log = config.state_dir / "opencode_event_reaper.log"

    ok, alarm_kind, why = validate_opencode_handover(config, expected_log)
    if not ok:
        alarms.emit(
            key=OPENCODE_ALARM_KEY,
            severity="warning",
            kind=alarm_kind,
            duty="opencode_events",
            message=why,
            now_ts=now,
        )
        return {"status": "refused", "reason": why, "alarm_kind": alarm_kind}

    last = state.get("opencode_event_last_attempt_epoch")
    if last is not None:
        if (
            isinstance(last, bool)
            or not isinstance(last, (int, float))
            or last < 0
            or last > now
            or not math.isfinite(last)
        ):
            msg = "opencode event-duty cadence timestamp is invalid or in the future"
            alarms.emit(
                key=OPENCODE_ALARM_KEY,
                severity="warning",
                kind="failure",
                duty="opencode_events",
                message=msg,
                evidence={"last_attempt": last, "now": round(now, 6)},
                now_ts=now,
            )
            return {"status": "refused", "reason": msg, "alarm_kind": "failure"}
        elapsed = now - last
        if elapsed < config.opencode_cadence_s:
            return {
                "status": "cadence_skip",
                "remaining_s": round(config.opencode_cadence_s - elapsed, 6),
            }

    if config.dry_run:
        obs = observe_opencode(config)
        vdec = vacuum_decision(obs)
        return {
            "status": "dry_run",
            "observation_state": obs.state,
            "vacuum_permitted": vdec.permitted,
            "reason": vdec.reason,
        }

    gate_open, gate_why = (
        gate_fn(config) if gate_fn is not None else check_cpu_region_gate(config, run_fn, now)
    )
    if not gate_open:
        return {"status": "deferred", "reason": gate_why}

    state["opencode_event_last_attempt_epoch"] = round(now, 6)
    env = dict(
        os.environ,
        EPYC_ROOT=str(config.root),
        IDLE_HOURS=str(config.opencode_idle_hours),
        REAPER_ONCE_LOCK=str(config.state_dir / ".opencode-event.lock"),
    )
    cp = run_fn(
        ["/bin/bash", str(config.opencode_reaper_script), "once-status"],
        timeout=OPENCODE_TIMEOUT_S,
        env=env,
    )
    result: dict[str, Any] = {
        "at": _now_iso(now),
        "state": "failed",
        "returncode": None,
        "scope": "event_table_idle_sessions_only",
        "vacuum_guard": "fail_closed_absent_only",
    }
    if cp is not None:
        result["returncode"] = cp.returncode
        stdout = cp.stdout or ""
        tail = stdout[-OPENCODE_STDOUT_MAX_BYTES:]
        matches = EVENT_STATUS_RE.findall(tail)
        lines = tail.rstrip().splitlines()
        if (
            len(stdout) <= OPENCODE_STDOUT_MAX_BYTES
            and len(matches) == 1
            and lines
            and lines[-1] == f"{EVENT_CAPABILITY} state={matches[0][0]} prune_rc={matches[0][1]}"
        ):
            obs_state, prune_rc = matches[0]
            if int(prune_rc) <= 255 and cp.returncode == int(prune_rc) == 0:
                result["state"] = obs_state
                result["vacuum_permitted"] = obs_state == "absent"
        result["output_tail"] = tail[-2000:]

    state["opencode_event_result"] = result
    result_path = config.state_dir / "opencode_event_result.json"
    try:
        _atomic_write_json(result_path, result)
        if result["state"] != "failed":
            _atomic_write_json(expected_log, result)
    except OSError as exc:
        result["state"] = "failed"
        result["storage_error"] = str(exc)
        try:
            _atomic_write_json(result_path, result)
        except OSError:
            pass

    if result["state"] == "failed":
        alarms.emit(
            key=OPENCODE_ALARM_KEY,
            severity="warning",
            kind="failure",
            duty="opencode_events",
            message=f"opencode event-duty failed (rc={result.get('returncode')})",
            evidence=result,
            now_ts=now,
        )
        return {"status": "failed", "result": result}
    if result["state"] == "unobservable":
        alarms.emit(
            key=OPENCODE_ALARM_KEY,
            severity="warning",
            kind="blind",
            duty="opencode_events",
            message="opencode observer unobservable; SQLite VACUUM withheld",
            evidence=result,
            now_ts=now,
        )
        return {"status": "unobservable", "result": result}

    alarms.clear(
        key=OPENCODE_ALARM_KEY,
        duty="opencode_events",
        message=f"opencode event-duty confirmed {result['state']}",
        now_ts=now,
    )
    return {"status": "ok", "result": result}


def run_codex_daily_report(
    state: dict[str, Any],
    config: CleanupConfig,
    alarms: AlarmCollector,
    *,
    now_ts: float | None = None,
    run_fn: Callable[..., subprocess.CompletedProcess[str] | None] = _default_run,
    gate_fn: Callable[[CleanupConfig], tuple[bool, str]] | None = None,
) -> dict[str, Any]:
    """Run `codex_retention_reaper.py report --json` once daily behind CPU-region interlock."""
    now = time.time() if now_ts is None else now_ts
    last = state.get("codex_report_last_ok_epoch")
    if last is not None:
        if (
            isinstance(last, bool)
            or not isinstance(last, (int, float))
            or last < 0
            or last > now
            or not math.isfinite(last)
        ):
            msg = "codex daily report cadence timestamp is invalid or in the future"
            alarms.emit(
                key=CODEX_ALARM_KEY,
                severity="warning",
                kind="failure",
                duty="codex_report",
                message=msg,
                now_ts=now,
            )
            return {"status": "refused", "reason": msg}
        if now - last < config.codex_cadence_s:
            return {
                "status": "cadence_skip",
                "remaining_s": round(config.codex_cadence_s - (now - last), 6),
            }

    if config.dry_run:
        gate_open, gate_why = (
            gate_fn(config) if gate_fn is not None else check_cpu_region_gate(config, run_fn, now)
        )
        return {"status": "dry_run", "gate_open": gate_open, "gate_reason": gate_why}

    gate_open, gate_why = (
        gate_fn(config) if gate_fn is not None else check_cpu_region_gate(config, run_fn, now)
    )
    if not gate_open:
        if last is not None and (now - last) > config.heavy_starved_s:
            alarms.emit(
                key=CODEX_ALARM_KEY,
                severity="warning",
                kind="starved",
                duty="codex_report",
                message=(
                    f"codex daily report starved for {round((now - last) / 86400, 2)} d "
                    f"(gate: {gate_why})"
                ),
                evidence={"gate_reason": gate_why},
                now_ts=now,
            )
        return {"status": "deferred", "reason": gate_why}

    if not config.codex_reaper_script.exists():
        msg = f"codex_retention_reaper.py missing: {config.codex_reaper_script}"
        alarms.emit(
            key=CODEX_ALARM_KEY,
            severity="warning",
            kind="failure",
            duty="codex_report",
            message=msg,
            now_ts=now,
        )
        return {"status": "failed", "reason": msg}

    argv = [sys.executable, str(config.codex_reaper_script), CODEX_ALLOWED_SUBCOMMAND, "--json"]
    if "apply" in argv or "--confirm-token" in argv:
        raise ValueError("LR-8 helper must never invoke codex_retention_reaper apply")

    cp = run_fn(argv, timeout=CODEX_TIMEOUT_S)
    if cp is None or cp.returncode != 0:
        rc = None if cp is None else cp.returncode
        msg = f"codex retention report failed (rc={rc})"
        alarms.emit(
            key=CODEX_ALARM_KEY,
            severity="warning",
            kind="failure",
            duty="codex_report",
            message=msg,
            evidence={"returncode": rc},
            now_ts=now,
        )
        return {"status": "failed", "reason": msg, "returncode": rc}

    try:
        report = json.loads(cp.stdout)
        if not isinstance(report, dict):
            raise ValueError("codex report root is not a JSON object")
    except (ValueError, TypeError) as exc:
        msg = f"codex retention report invalid JSON: {exc}"
        alarms.emit(
            key=CODEX_ALARM_KEY,
            severity="warning",
            kind="failure",
            duty="codex_report",
            message=msg,
            now_ts=now,
        )
        return {"status": "failed", "reason": msg}

    report_path = config.state_dir / "codex_report.json"
    try:
        _atomic_write_json(report_path, report)
    except OSError as exc:
        msg = f"codex report write failed: {exc}"
        alarms.emit(
            key=CODEX_ALARM_KEY,
            severity="warning",
            kind="failure",
            duty="codex_report",
            message=msg,
            now_ts=now,
        )
        return {"status": "failed", "reason": msg}

    state["codex_report_last_ok_epoch"] = round(now, 6)
    alarms.clear(
        key=CODEX_ALARM_KEY,
        duty="codex_report",
        message="codex report-only daily scan succeeded",
        now_ts=now,
    )
    return {
        "status": "ok",
        "report_path": str(report_path),
        "observer_state": (report.get("codex_observer") or {}).get("state"),
    }


def run_cleanup_tick(
    config: CleanupConfig | None = None,
    *,
    now_ts: float | None = None,
    run_fn: Callable[..., subprocess.CompletedProcess[str] | None] = _default_run,
    gate_fn: Callable[[CleanupConfig], tuple[bool, str]] | None = None,
) -> dict[str, Any]:
    """Unified periodic cleanup tick entrypoint (strictly inactive by default)."""
    cfg = CleanupConfig() if config is None else config
    now = time.time() if now_ts is None else now_ts

    if not cfg.enabled:
        return {
            "schema": SCHEMA,
            "at": _now_iso(now),
            "active": False,
            "status": "inactive",
            "reason": "inactive by default pending explicit owning-session runtime handover",
            "opencode": {"status": "inactive"},
            "codex": {"status": "inactive"},
            "alarms": [],
            "active_alarms": {},
        }

    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    lock_file = (cfg.state_dir / ".lr8_tick.lock").open("w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock_file.close()
        return {
            "schema": SCHEMA,
            "at": _now_iso(now),
            "active": True,
            "status": "locked",
            "reason": "another LR-8 cleanup tick holds .lr8_tick.lock",
        }

    try:
        state_path = cfg.state_dir / "state.json"
        try:
            state = json.loads(state_path.read_text())
            if not isinstance(state, dict):
                state = {}
        except (OSError, ValueError):
            state = {}

        alarms = AlarmCollector(state.get("active_alarms"))
        opencode_res = run_opencode_event_duty(
            state, cfg, alarms, now_ts=now, run_fn=run_fn, gate_fn=gate_fn
        )
        codex_res = run_codex_daily_report(
            state, cfg, alarms, now_ts=now, run_fn=run_fn, gate_fn=gate_fn
        )

        state["active_alarms"] = alarms.active
        state["heartbeat_at"] = _now_iso(now)
        if not cfg.dry_run:
            _atomic_write_json(state_path, state)
            _atomic_write_json(
                cfg.state_dir / "alarms.json",
                {"at": _now_iso(now), "active": alarms.active, "events": alarms.events},
            )

        return {
            "schema": SCHEMA,
            "at": _now_iso(now),
            "active": True,
            "dry_run": cfg.dry_run,
            "status": "ok",
            "opencode": opencode_res,
            "codex": codex_res,
            "alarms": alarms.events,
            "active_alarms": alarms.active,
        }
    finally:
        lock_file.close()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="lr8_periodic_cleanup_tick.py",
        description="LR-8 periodic cleanup consolidation helper (inactive by default).",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    tp = sub.add_parser("tick", help="run one unified tick (inactive unless opted in)")
    tp.add_argument("--dry-run", action="store_true")
    tp.add_argument(
        "--enable",
        action="store_true",
        default=None,
        help="explicitly activate for an authorized runtime handover",
    )
    tp.add_argument("--state-dir", type=Path, default=None)
    sub.add_parser("observe-opencode", help="read-only three-state opencode VACUUM guard probe")
    sp = sub.add_parser("status", help="print isolated tick state JSON")
    sp.add_argument("--state-dir", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "observe-opencode":
        cfg = CleanupConfig.from_env(enabled=False)
        obs = observe_opencode(cfg)
        vdec = vacuum_decision(obs)
        print(
            json.dumps(
                {
                    "state": obs.state,
                    "why": obs.why,
                    "vacuum_permitted": vdec.permitted,
                    "channels": [asdict(c) for c in obs.channels],
                },
                indent=2,
            )
        )
        return {"present": 0, "absent": 1}.get(obs.state, 3)

    if args.cmd == "status":
        cfg = CleanupConfig.from_env(enabled=False)
        sdir = args.state_dir or cfg.state_dir
        spath = sdir / "state.json"
        print(spath.read_text() if spath.exists() else "{}")
        return 0

    overrides: dict[str, Any] = {}
    if args.state_dir is not None:
        overrides["state_dir"] = args.state_dir
    cfg = CleanupConfig.from_env(
        enabled=True if args.enable else None,
        dry_run=args.dry_run,
        **overrides,
    )
    res = run_cleanup_tick(cfg)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
