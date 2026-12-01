"""Unit tests for LR-8 periodic cleanup consolidation and hygiene audit invariants."""

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.utils import lr8_periodic_cleanup_tick as lr8  # noqa: E402


def _make_cleanup_fixture(tmp_path: Path, *, enabled: bool = True) -> lr8.CleanupConfig:
    root = tmp_path / "root"
    state_dir = tmp_path / "state"
    proc_root = tmp_path / "proc"
    quiet_dir = tmp_path / "quiet_host"
    for d in (root / "scripts" / "system", state_dir, proc_root, quiet_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Synthetic unrelated process so proc scans inspect >= 1 process cleanly.
    other_pid = proc_root / "902"
    (other_pid / "fd").mkdir(parents=True)
    (other_pid / "cmdline").write_bytes(b"python3\0worker.py\0")

    reaper_script = root / "scripts" / "system" / "opencode_event_reaper.sh"
    reaper_script.write_text("#!/bin/bash\n# LR8_ONCE_STATUS_V1\n")

    codex_script = root / "scripts" / "system" / "codex_retention_reaper.py"
    codex_script.write_text("#!/usr/bin/env python3\n")

    registry = tmp_path / "observer_registry.json"
    registry.write_text(
        json.dumps(
            {
                "observers": [
                    {
                        "id": "opencode_event_reaper",
                        "script": "scripts/system/opencode_event_reaper.sh",
                        "runtime": {
                            "mode": "scheduled",
                            "scheduler": "host_hygiene_tick",
                            "restart_on_stale": False,
                            "relaunch_if_down": False,
                            "log": str(state_dir / "opencode_event_reaper.log"),
                            "max_age_s": 3600,
                        },
                    }
                ]
            }
        )
    )

    opencode_db = tmp_path / "opencode.db"
    opencode_db.write_bytes(b"")

    return lr8.CleanupConfig(
        enabled=enabled,
        dry_run=False,
        root=root,
        state_dir=state_dir,
        registry_path=registry,
        opencode_reaper_script=reaper_script,
        opencode_db_path=opencode_db,
        codex_reaper_script=codex_script,
        region_lock_bin=tmp_path / "region-lock",
        cpu_window_path=tmp_path / "cpu-window.json",
        quiet_host_dir=quiet_dir,
        proc_root=proc_root,
    )


def test_inactive_by_default_performs_no_io_or_subprocesses(tmp_path: Path) -> None:
    default_cfg = lr8.CleanupConfig()
    assert default_cfg.enabled is False
    assert lr8.CleanupConfig.from_env(env={}).enabled is False
    assert lr8.CleanupConfig.from_env(env={"LR8_CLEANUP_ENABLE": "0"}).enabled is False
    assert lr8.CleanupConfig.from_env(env={"LR8_CLEANUP_ENABLE": "1"}).enabled is True
    assert lr8.CleanupConfig.from_env(env={"HYGIENE_OPENCODE_EVENTS": "1"}).enabled is True

    cfg = _make_cleanup_fixture(tmp_path, enabled=False)
    cfg.registry_path.unlink()

    def fail_run(*_a, **_k):
        raise AssertionError("inactive tick must never spawn subprocesses")

    res = lr8.run_cleanup_tick(cfg, now_ts=10000.0, run_fn=fail_run)
    assert res["active"] is False
    assert res["status"] == "inactive"
    assert not (cfg.state_dir / "state.json").exists()
    assert not (cfg.state_dir / "alarms.json").exists()


@pytest.mark.parametrize(
    ("channels", "expected_state", "expected_vacuum", "expected_alarm"),
    [
        (
            [
                lr8.ChannelVerdict("proc_scan", "absent", "none"),
                lr8.ChannelVerdict("db_fd", "absent", "none"),
            ],
            "absent",
            True,
            None,
        ),
        (
            [
                lr8.ChannelVerdict("proc_scan", "present", "pid 10"),
                lr8.ChannelVerdict("db_fd", "present", "pid 10"),
            ],
            "present",
            False,
            None,
        ),
        (
            [
                lr8.ChannelVerdict("proc_scan", "present", "pid 10"),
                lr8.ChannelVerdict("db_fd", "absent", "none"),
            ],
            "unobservable",
            False,
            "blind",
        ),
        (
            [
                lr8.ChannelVerdict("proc_scan", "absent", "none"),
                lr8.ChannelVerdict("db_fd", "unavailable", "fd unreadable"),
            ],
            "unobservable",
            False,
            "blind",
        ),
        (
            [
                lr8.ChannelVerdict("proc_scan", "unavailable", "blind"),
                lr8.ChannelVerdict("db_fd", "unavailable", "blind"),
            ],
            "unobservable",
            False,
            "blind",
        ),
    ],
)
def test_fail_closed_three_state_vacuum_guard(
    channels: list[lr8.ChannelVerdict],
    expected_state: str,
    expected_vacuum: bool,
    expected_alarm: str | None,
) -> None:
    obs = lr8.fold_observer_channels(channels)
    assert obs.state == expected_state
    vdec = lr8.vacuum_decision(obs)
    assert vdec.permitted is expected_vacuum
    assert (vdec.flag == "--vacuum") is expected_vacuum
    assert vdec.alarm_kind == expected_alarm


def test_synthetic_proc_observer_channels_detect_present_absent_and_blind(tmp_path: Path) -> None:
    cfg = _make_cleanup_fixture(tmp_path, enabled=True)
    assert lr8.observe_opencode(cfg).state == "absent"

    # Simulate an open fd to opencode.db + matching opencode cmdline.
    live_pid = cfg.proc_root / "905"
    (live_pid / "fd").mkdir(parents=True)
    (live_pid / "cmdline").write_bytes(b"opencode \0run\0")
    os.symlink(str(cfg.opencode_db_path.resolve()), str(live_pid / "fd" / "3"))
    assert lr8.observe_opencode(cfg).state == "present"

    # Remove cmdline match while keeping fd open -> channel disagreement -> unobservable.
    (live_pid / "cmdline").write_bytes(b"mystery-client\0")
    obs = lr8.observe_opencode(cfg)
    assert obs.state == "unobservable"
    assert lr8.vacuum_decision(obs).permitted is False


def test_opencode_scope_guard_restricts_to_event_table_idle_sessions() -> None:
    lr8.validate_opencode_prune_argv(["--idle-hours", "2.0", "--apply"], "present")
    lr8.validate_opencode_prune_argv(["--idle-hours", "2.0", "--apply", "--vacuum"], "absent")

    with pytest.raises(ValueError, match="VACUUM guard"):
        lr8.validate_opencode_prune_argv(["--idle-hours", "2.0", "--apply", "--vacuum"], "present")
    with pytest.raises(ValueError, match="VACUUM guard"):
        lr8.validate_opencode_prune_argv(
            ["--idle-hours", "2.0", "--apply", "--vacuum"], "unobservable"
        )
    with pytest.raises(ValueError, match="--keep-days"):
        lr8.validate_opencode_prune_argv(["--keep-days", "7", "--apply"], "absent")
    for bad_target in ("session", "message", "part", "claude", "codex", "transcript"):
        with pytest.raises(ValueError):
            lr8.validate_opencode_prune_argv(["--idle-hours", "2.0", "--apply", bad_target], "absent")


@pytest.mark.parametrize(
    "mutation",
    [
        "broken_json",
        "duplicate_row",
        "mode_daemon",
        "relaunch_true",
        "restart_true",
        "wrong_scheduler",
        "wrong_log",
        "max_age_zero",
        "max_age_nan",
        "has_start_argv",
        "missing_capability",
        "live_daemon_present",
        "blind_proc_scan",
    ],
)
def test_handover_refusals_emit_unified_alarm_before_subprocess(
    tmp_path: Path, mutation: str
) -> None:
    cfg = _make_cleanup_fixture(tmp_path, enabled=True)
    reg = json.loads(cfg.registry_path.read_text())
    row = reg["observers"][0]
    rt = row["runtime"]

    if mutation == "broken_json":
        cfg.registry_path.write_text("{broken")
    elif mutation == "duplicate_row":
        cfg.registry_path.write_text(json.dumps({"observers": [row, row]}))
    elif mutation == "missing_capability":
        cfg.opencode_reaper_script.write_text("#!/bin/bash\n# legacy\n")
    elif mutation == "live_daemon_present":
        d_pid = cfg.proc_root / "908"
        d_pid.mkdir()
        (d_pid / "cmdline").write_bytes(b"bash\0/workspace/scripts/system/opencode_event_reaper.sh\0run\0")
    elif mutation == "blind_proc_scan":
        (cfg.proc_root / "909").mkdir()  # directory without cmdline -> OSError fail closed
    else:
        if mutation == "mode_daemon":
            rt["mode"] = "daemon"
        elif mutation == "relaunch_true":
            rt["relaunch_if_down"] = True
        elif mutation == "restart_true":
            rt["restart_on_stale"] = True
        elif mutation == "wrong_scheduler":
            rt["scheduler"] = "other"
        elif mutation == "wrong_log":
            rt["log"] = str(tmp_path / "wrong.log")
        elif mutation == "max_age_zero":
            rt["max_age_s"] = 0
        elif mutation == "max_age_nan":
            cfg.registry_path.write_text(cfg.registry_path.read_text().replace("3600", '"nan"'))
        elif mutation == "has_start_argv":
            rt["start_argv"] = ["/bin/bash", "run"]
        if mutation != "max_age_nan":
            cfg.registry_path.write_text(json.dumps(reg))

    def fail_run(*_a, **_k):
        raise AssertionError("handover refusal must block subprocess launch")

    alarms = lr8.AlarmCollector()
    res = lr8.run_opencode_event_duty(
        {}, cfg, alarms, now_ts=10000.0, run_fn=fail_run, gate_fn=lambda _c: (True, "open")
    )
    assert res["status"] == "refused"
    assert lr8.OPENCODE_ALARM_KEY in alarms.active
    expected_kind = (
        "daemon_conflict"
        if mutation == "live_daemon_present"
        else ("blind" if mutation == "blind_proc_scan" else "handover_refused")
    )
    assert alarms.active[lr8.OPENCODE_ALARM_KEY]["kind"] == expected_kind


def test_explicit_1800s_cadence_and_gate_deferral(tmp_path: Path) -> None:
    cfg = _make_cleanup_fixture(tmp_path, enabled=True)
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **_kw):
        calls.append(argv)
        return subprocess.CompletedProcess(
            argv, 0, "LR8_ONCE_STATUS_V1 state=absent prune_rc=0\n", ""
        )

    state: dict = {"opencode_event_last_attempt_epoch": 8201.0}
    alarms = lr8.AlarmCollector()
    skip_res = lr8.run_opencode_event_duty(
        state, cfg, alarms, now_ts=10000.0, run_fn=fake_run, gate_fn=lambda _c: (True, "open")
    )
    assert skip_res["status"] == "cadence_skip"
    assert calls == []

    # Closed CPU gate defers WITHOUT consuming cadence.
    state["opencode_event_last_attempt_epoch"] = 8200.0
    defer_res = lr8.run_opencode_event_duty(
        state,
        cfg,
        alarms,
        now_ts=10000.0,
        run_fn=fake_run,
        gate_fn=lambda _c: (False, "CPU regions held: ['q1']"),
    )
    assert defer_res["status"] == "deferred"
    assert state["opencode_event_last_attempt_epoch"] == 8200.0
    assert calls == []

    # Open gate at >=1800s invokes once-status and consumes cadence.
    ok_res = lr8.run_opencode_event_duty(
        state, cfg, alarms, now_ts=10000.0, run_fn=fake_run, gate_fn=lambda _c: (True, "open")
    )
    assert ok_res["status"] == "ok"
    assert state["opencode_event_last_attempt_epoch"] == 10000.0
    assert len(calls) == 1
    assert calls[0][-1] == "once-status"
    assert (cfg.state_dir / "opencode_event_reaper.log").exists()


@pytest.mark.parametrize(
    ("stdout", "rc"),
    [
        ("", 0),
        ("garbage\n", 0),
        ("LR8_ONCE_STATUS_V1 state=absent prune_rc=0\n", 7),
        ("LR8_ONCE_STATUS_V1 state=absent prune_rc=7\n", 7),
        ("LR8_ONCE_STATUS_V1 state=absent prune_rc=0\n" * 2, 0),
        ("x" * 8193 + "\nLR8_ONCE_STATUS_V1 state=absent prune_rc=0\n", 0),
        (None, None),
    ],
)
def test_bad_or_timeout_once_status_raises_failure_alarm(
    tmp_path: Path, stdout: str | None, rc: int | None
) -> None:
    cfg = _make_cleanup_fixture(tmp_path, enabled=True)
    alarms = lr8.AlarmCollector()

    def fake_run(argv: list[str], **_kw):
        if stdout is None:
            return None
        return subprocess.CompletedProcess(argv, rc or 0, stdout, "")

    res = lr8.run_opencode_event_duty(
        {}, cfg, alarms, now_ts=10000.0, run_fn=fake_run, gate_fn=lambda _c: (True, "open")
    )
    assert res["status"] == "failed"
    assert alarms.active[lr8.OPENCODE_ALARM_KEY]["kind"] == "failure"
    assert not (cfg.state_dir / "opencode_event_reaper.log").exists()


def test_unobservable_once_status_raises_blind_alarm_and_preserves_log(tmp_path: Path) -> None:
    cfg = _make_cleanup_fixture(tmp_path, enabled=True)
    alarms = lr8.AlarmCollector()

    def fake_run(argv: list[str], **_kw):
        return subprocess.CompletedProcess(
            argv, 0, "LR8_ONCE_STATUS_V1 state=unobservable prune_rc=0\n", ""
        )

    res = lr8.run_opencode_event_duty(
        {}, cfg, alarms, now_ts=10000.0, run_fn=fake_run, gate_fn=lambda _c: (True, "open")
    )
    assert res["status"] == "unobservable"
    assert alarms.active[lr8.OPENCODE_ALARM_KEY]["kind"] == "blind"
    assert (cfg.state_dir / "opencode_event_reaper.log").exists()


def test_cpu_region_gate_interlock_fail_closed(tmp_path: Path) -> None:
    cfg = _make_cleanup_fixture(tmp_path, enabled=True)

    def open_rl(argv: list[str], **_kw):
        return subprocess.CompletedProcess(
            argv, 0, json.dumps([{"region": "q0", "global_held": False}]), ""
        )

    assert lr8.check_cpu_region_gate(cfg, open_rl, now_ts=10000.0)[0] is True

    # Held region closes gate.
    def held_rl(argv: list[str], **_kw):
        return subprocess.CompletedProcess(
            argv, 0, json.dumps([{"region": "q1", "global_held": True}]), ""
        )

    ok, why = lr8.check_cpu_region_gate(cfg, held_rl, now_ts=10000.0)
    assert ok is False and "q1" in why

    # Active cpu-window closes gate.
    cfg.cpu_window_path.write_text(json.dumps({"state": "open", "loop_holds_claim": True}))
    ok2, why2 = lr8.check_cpu_region_gate(cfg, open_rl, now_ts=10000.0)
    assert ok2 is False and "cpu-window" in why2
    cfg.cpu_window_path.unlink()

    # Active quiet-host grant closes gate.
    (cfg.quiet_host_dir / "grant-1").write_text("busy")
    ok3, why3 = lr8.check_cpu_region_gate(cfg, open_rl, now_ts=10000.0)
    assert ok3 is False and "DEFER-QUIET-HOST" in why3


def test_codex_daily_report_only_duty_never_applies_and_respects_gate(tmp_path: Path) -> None:
    cfg = _make_cleanup_fixture(tmp_path, enabled=True)
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **_kw):
        calls.append(argv)
        if argv[0] == str(cfg.region_lock_bin):
            return subprocess.CompletedProcess(
                argv, 0, json.dumps([{"region": "q0", "global_held": False}]), ""
            )
        if Path(argv[1]).name == "codex_retention_reaper.py":
            assert argv[2:] == ["report", "--json"]
            assert "apply" not in argv
            return subprocess.CompletedProcess(
                argv,
                0,
                json.dumps({"schema": "codex-retention-report/v1", "codex_observer": {"state": "present"}}),
                "",
            )
        return subprocess.CompletedProcess(
            argv, 0, "LR8_ONCE_STATUS_V1 state=present prune_rc=0\n", ""
        )

    res = lr8.run_cleanup_tick(cfg, now_ts=100000.0, run_fn=fake_run)
    assert res["active"] is True
    assert res["opencode"]["status"] == "ok"
    assert res["codex"]["status"] == "ok"
    assert (cfg.state_dir / "codex_report.json").exists()

    # Second tick 1800s later runs opencode again, skips daily codex report.
    calls.clear()
    res2 = lr8.run_cleanup_tick(cfg, now_ts=101800.0, run_fn=fake_run)
    assert res2["opencode"]["status"] == "ok"
    assert res2["codex"]["status"] == "cadence_skip"
    assert all("codex_retention_reaper.py" not in " ".join(c) for c in calls)


def test_codex_starved_alarm_and_tick_flock_exclusion(tmp_path: Path) -> None:
    cfg = _make_cleanup_fixture(tmp_path, enabled=True)
    alarms = lr8.AlarmCollector()
    state = {"codex_report_last_ok_epoch": 1000.0}
    res = lr8.run_codex_daily_report(
        state,
        cfg,
        alarms,
        now_ts=1000.0 + 4 * 86400.0,
        gate_fn=lambda _c: (False, "CPU regions held: ['q0']"),
    )
    assert res["status"] == "deferred"
    assert alarms.active[lr8.CODEX_ALARM_KEY]["kind"] == "starved"

    with (cfg.state_dir / ".lr8_tick.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked = lr8.run_cleanup_tick(cfg, now_ts=10000.0)
        assert locked["status"] == "locked"


def test_hygiene_audit_receipt_invariants_when_present() -> None:
    receipt = REPO_ROOT / "data" / "c26-campaign-20261130" / "LR8-NIB2-77-94-HYGIENE-AUDIT.json"
    if not receipt.exists():
        pytest.skip("audit receipt not generated yet")
    raw = receipt.read_text()
    assert "/tmp/" not in raw
    assert not re.search(r"\b[0-9]{12,19}\b", raw)
    assert not re.search(r"hf_[A-Za-z0-9]{10,}", raw)
    data = json.loads(raw)
    assert data["schema"] == "epyc.lr8_nib2_77_94_hygiene_audit.v1"
    assert data["lr8"]["inactive_by_default"] is True
    assert data["nib2_94"]["cli_argv_hf_token_exposures"] == []
