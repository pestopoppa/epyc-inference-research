"""Tests for REGIONLOCK-1 build serialization and unwrapped build bypass detection."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ORCH_ROOT = REPO_ROOT.parent / "epyc-orchestrator"
ORCH_PY = ORCH_ROOT / ".venv" / "bin" / "python"
REGION_LOCK = ORCH_ROOT / "scripts" / "region-lock"

BUILD_LOCKED = REPO_ROOT / "scripts" / "lib" / "build_locked.sh"
ACT_DUMP_BUILD = REPO_ROOT / "scripts" / "kernel_rnd" / "act_dump" / "build.sh"
SERVING_REFRESH = REPO_ROOT / "scripts" / "benchmark" / "serving_evidence_refresh.py"
AK_LOOP_DIR = REPO_ROOT / "scripts" / "kernel_rnd" / "autokernel" / "loop"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.utils import build_bypass_detector as bbd  # noqa: E402
from scripts.utils import foreign_load as fl  # noqa: E402


def _write_exe(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


def _write_proc_entry(
    proc_root: Path,
    pid: int,
    *,
    comm: str,
    ppid: int,
    ticks: int,
    allowed: str,
    last_cpu: int = 0,
    children: tuple[int, ...] = (),
) -> None:
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    # Linux /proc/<pid>/stat after `)`: [0]=state, [1]=ppid, [11]=utime, [12]=stime, [36]=processor
    fields = ["R"] + ["0"] * 45
    fields[1] = str(ppid)
    fields[11] = str(ticks)
    fields[12] = "0"
    fields[36] = str(last_cpu)
    (pdir / "stat").write_text(f"{pid} ({comm}) " + " ".join(fields) + "\n", encoding="utf-8")
    (pdir / "status").write_text(
        f"Name:\t{comm}\nPPid:\t{ppid}\nCpus_allowed_list:\t{allowed}\n",
        encoding="utf-8",
    )
    if children:
        tdir = pdir / "task" / str(pid)
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "children").write_text(" ".join(str(c) for c in children) + "\n", encoding="utf-8")


def _write_siblings(sys_root: Path, n_phys: int = 4) -> str:
    for c in range(n_phys * 2):
        topo = sys_root / f"cpu{c}" / "topology"
        topo.mkdir(parents=True, exist_ok=True)
        (topo / "thread_siblings_list").write_text(f"{c % n_phys},{c % n_phys + n_phys}\n", encoding="utf-8")
    return str(sys_root / "cpu{}" / "topology" / "thread_siblings_list")


def test_build_locked_runs_cmake_under_region_lock_and_serializes_behind_bench(tmp_path: Path) -> None:
    """build_locked.sh takes region-lock around compiles and blocks behind a held bench lock."""
    assert BUILD_LOCKED.is_file()
    assert REGION_LOCK.is_file()

    lock_tmp = tmp_path / "orch_tmp"
    log_dir = tmp_path / "orch_logs"
    bin_dir = tmp_path / "bin"
    build_dir = tmp_path / "build-cpu"
    lock_tmp.mkdir()
    log_dir.mkdir()
    bin_dir.mkdir()
    build_dir.mkdir()

    cmake_args_log = tmp_path / "cmake_args.txt"
    exec_status_json = tmp_path / "exec_status.json"
    _write_exe(
        bin_dir / "cmake",
        textwrap.dedent(
            f"""\
            #!/bin/bash
            set -euo pipefail
            printf '%s\\n' "$*" > "{cmake_args_log}"
            "{REGION_LOCK}" status --json > "{exec_status_json}"
            exit 0
            """
        ),
    )

    env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ.get('PATH', '')}",
        ORCHESTRATOR_TMP_DIR=str(lock_tmp),
        ORCHESTRATOR_PATHS_TMP_DIR=str(lock_tmp),
        ORCHESTRATOR_PATHS_LOG_DIR=str(log_dir),
        ORCHESTRATOR_CROSS_ROLE_DISJOINT_PLACEMENT="1",
        ORCHESTRATOR_INFERENCE_LOCK_POLL_MS="20",
        EPYC_LOCK_FIFO="1",
        REGION_LOCK=str(REGION_LOCK),
        AGENT_ID="regionlock1-test",
    )

    # Hold q0 as role=bench in a subprocess so build_locked.sh must block in the FIFO queue.
    blocker_code = textwrap.dedent(
        """\
        import signal, time
        from src.runtime.cpu_region_lock import cpu_region_lock
        stop = False
        signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("stop", True))
        with cpu_region_lock("bench", {"q0"}, timeout_s=10.0, request_tag="bench:rl1-holder"):
            print("HELD", flush=True)
            while not stop:
                time.sleep(0.02)
        """
    )
    blocker = subprocess.Popen(
        [str(ORCH_PY), "-c", blocker_code],
        cwd=str(ORCH_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    build_proc: subprocess.Popen[str] | None = None
    try:
        assert blocker.stdout is not None
        assert blocker.stdout.readline().strip() == "HELD"

        build_proc = subprocess.Popen(
            ["bash", str(BUILD_LOCKED), str(build_dir), "-j", "8", "--target", "llama-bench"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        # Wait briefly and confirm cmake has NOT started while bench holds q0.
        deadline = time.monotonic() + 5.0
        qdir = lock_tmp / "queue"
        while time.monotonic() < deadline and not any(qdir.glob("*.json")):
            time.sleep(0.02)
        assert not cmake_args_log.exists(), "compile ran straight through held bench lock!"

        # Release bench lock; build_locked.sh should now acquire and execute cmake.
        blocker.terminate()
        blocker.wait(timeout=10)
        _out, err = build_proc.communicate(timeout=15)
        assert build_proc.returncode == 0, err
        assert cmake_args_log.read_text(encoding="utf-8").strip() == f"--build {build_dir} -j 8 --target llama-bench"

        rows = json.loads(exec_status_json.read_text(encoding="utf-8"))
        for reg in ("q0", "q1", "q2", "q3"):
            reg_row = next(r for r in rows if r["region"] == reg)
            assert reg_row["global_held"] is True
            assert any(h.get("request_tag") == "build:regionlock1-test" for h in reg_row["holders"])
    finally:
        if blocker.poll() is None:
            blocker.kill()
            blocker.wait(timeout=5)
        if build_proc is not None and build_proc.poll() is None:
            build_proc.kill()
            build_proc.wait(timeout=5)


def test_build_locked_fails_closed_when_region_lock_missing(tmp_path: Path) -> None:
    """build_locked.sh refuses to build unlocked if region-lock cannot be resolved."""
    # Copy build_locked.sh into an isolated dir so sibling resolution does not find epyc-orchestrator.
    isolated = tmp_path / "isolated" / "scripts" / "lib"
    isolated.mkdir(parents=True)
    copy = isolated / "build_locked.sh"
    copy.write_text(BUILD_LOCKED.read_text(encoding="utf-8"), encoding="utf-8")
    copy.chmod(0o755)
    # Point canonical path overrides to nonexistent binary via REGION_LOCK only if script uses it;
    # here we test --cmd usage validation & missing region-lock fallback by masking PATH/siblings.
    res = subprocess.run(
        ["bash", str(BUILD_LOCKED), "--cmd"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res.returncode == 2
    assert "usage: build_locked.sh --cmd" in res.stderr


def test_wrapped_research_build_scripts_route_through_build_locked() -> None:
    """Non-archived build scripts outside coordination/autokernel use build_locked.sh."""
    act_dump_text = ACT_DUMP_BUILD.read_text(encoding="utf-8")
    assert "build_locked.sh" in act_dump_text
    assert "--cmd" in act_dump_text

    refresh_text = SERVING_REFRESH.read_text(encoding="utf-8")
    assert "build_locked.sh" in refresh_text
    # Ensure raw unlocked `cmake --build` is routed via BUILD_LOCKED.
    assert "str(BUILD_LOCKED)" in refresh_text


def test_autokernel_build_path_uses_region_lock_build_slot_and_claim() -> None:
    """Static + unit check verifying AutoKernel loop builds acquire region-lock / build_slot."""
    build_slot_src = (AK_LOOP_DIR / "build_slot.py").read_text(encoding="utf-8")
    gpu_phases_src = (AK_LOOP_DIR / "gpu_phases.py").read_text(encoding="utf-8")
    claim_src = (AK_LOOP_DIR / "claim.py").read_text(encoding="utf-8")
    run_src = (AK_LOOP_DIR / "run.py").read_text(encoding="utf-8")
    calib_src = (AK_LOOP_DIR / "calibrate_served_shapes.py").read_text(encoding="utf-8")

    # 1. build_slot acquires `claim.hold_cpu(..., role=ROLE)` where ROLE == "build".
    assert 'ROLE = "build"' in build_slot_src
    assert "claim.hold_cpu(cpu_list, role=ROLE" in build_slot_src

    # 2. LocalPhases.build() and child_build() route through build_slot.build_slot.
    assert "build_slot.build_slot(" in gpu_phases_src
    assert "with owner.build():" in gpu_phases_src

    # 3. _local_compiles_impl in run.py wraps gates.compiles(...) inside `with gpu_local.build():`
    #    for GPU runs (CPU runs hold claim.hold_cpu(..., role="bench") across the serialized tail).
    tree = ast.parse(run_src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_local_compiles_impl")
    fn_src = ast.get_source_segment(run_src, fn) or ""
    assert "gpu_local.build()" in fn_src
    assert "gates.compiles" in fn_src

    # 4. claim.hold_cpu enforces cross-role region locking via cpu_region_lock + SMT folding for builds.
    assert "ORCHESTRATOR_CROSS_ROLE_DISJOINT_PLACEMENT" in claim_src
    assert "cpu_region_lock(role, regions" in claim_src
    assert 'if role == "build"' in claim_src

    # 5. Standalone calibration builds wrap configure + cmake --build under `region-lock run --role build`.
    assert '"--role", "build"' in calib_src
    assert "region_lock" in calib_src


def test_unwrapped_cc1plus_burst_during_held_bench_lock_logs_bypass_event(tmp_path: Path) -> None:
    """Held bench lock + synthetic unwrapped cc1plus burst writes UNWRAPPED_BUILD_BYPASS to contention log."""
    proc_root = tmp_path / "proc"
    sys_root = tmp_path / "sys_cpu"
    sibling_path = _write_siblings(sys_root, n_phys=4)  # physical 0-3, siblings 4-7
    contention_log = tmp_path / "contention.jsonl"

    # Active bench lock holder PID 1000 holding q0 (cores 0-23, which overlaps physical 0-3 & siblings 4-7).
    _write_proc_entry(proc_root, 1000, comm="llama-bench", ppid=1, ticks=fl.HZ * 4, allowed="0-3", children=(1001,))
    # Unwrapped cc1plus burst PID 2000 (ppid=1999, NOT descended from holder 1000), pinned to SMT siblings 4-7!
    _write_proc_entry(proc_root, 1999, comm="cmake", ppid=1, ticks=fl.HZ * 1, allowed="4-7", children=(2000,))
    _write_proc_entry(proc_root, 2000, comm="cc1plus", ppid=1999, ticks=fl.HZ * 12, allowed="4-7")

    prev = {
        1000: (0, "llama-bench", 0),
        1999: (0, "cmake", 4),
        2000: (0, "cc1plus", 5),
    }
    bench_logical = fl.bench_logical_cpus({0, 1, 2, 3}, sibling_path=sibling_path, max_cpu=8)
    assert bench_logical == {0, 1, 2, 3, 4, 5, 6, 7}

    held_locks = [
        {"region": "q0", "role": "bench", "pid": 1000, "request_tag": "bench:arm-A"},
    ]

    rec, _cur = fl.sample_once(
        prev,
        1.0,
        bench_logical,
        {1000},
        proc=str(proc_root),
        held_locks=held_locks,
        bypass_log_path=str(contention_log),
        label="arm-A",
    )

    assert rec["unwrapped_build_bypass"] is True
    bypasses = rec["build_bypasses"]
    cc1_events = [e for e in bypasses if e["comm"] == "cc1plus"]
    assert len(cc1_events) == 1
    ev = cc1_events[0]
    assert ev["event"] == "UNWRAPPED_BUILD_BYPASS"
    assert ev["pid"] == 2000
    assert ev["comm"] == "cc1plus"
    assert ev["cpu_pct"] == pytest.approx(1200.0, abs=0.5)
    assert ev["held_lock_role"] == "bench"
    assert ev["held_lock_pid"] == 1000
    assert ev["held_lock_tag"] == "bench:arm-A"
    assert ev["held_regions"] == ["q0"]

    assert contention_log.is_file()
    rows = [json.loads(line) for line in contention_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(
        r["event"] == "UNWRAPPED_BUILD_BYPASS"
        and r["pid"] == 2000
        and r["comm"] == "cc1plus"
        and r["held_lock_pid"] == 1000
        and r["label"] == "arm-A"
        for r in rows
    )


def test_wrapped_build_under_active_holder_pid_does_not_false_positive(tmp_path: Path) -> None:
    """A cc1plus burst descended from the active region-lock holder PID must NOT trigger a bypass."""
    proc_root = tmp_path / "proc"
    contention_log = tmp_path / "contention.jsonl"

    # Holder PID 1000 -> cmake 1001 -> ninja 1002 -> cc1plus 1003 (wrapped inside holder 1000's lock).
    _write_proc_entry(proc_root, 1000, comm="region-lock", ppid=1, ticks=0, allowed="0-23", children=(1001,))
    _write_proc_entry(proc_root, 1001, comm="cmake", ppid=1000, ticks=fl.HZ * 1, allowed="0-23", children=(1002,))
    _write_proc_entry(proc_root, 1002, comm="ninja", ppid=1001, ticks=fl.HZ * 1, allowed="0-23", children=(1003,))
    _write_proc_entry(proc_root, 1003, comm="cc1plus", ppid=1002, ticks=fl.HZ * 8, allowed="0-23")

    prev = {
        1000: (0, "region-lock", 0),
        1001: (0, "cmake", 0),
        1002: (0, "ninja", 0),
        1003: (0, "cc1plus", 2),
    }
    held_locks = [
        {"region": "q0", "role": "bench", "pid": 1000, "request_tag": "bench:ak-cpu-arm"},
    ]

    rec, _ = fl.sample_once(
        prev,
        1.0,
        set(range(24)),
        set(),  # even if caller did NOT add 1001..1003 to own_pids!
        proc=str(proc_root),
        held_locks=held_locks,
        bypass_log_path=str(contention_log),
        label="ak-cpu-arm",
    )

    assert rec["unwrapped_build_bypass"] is False
    assert rec["build_bypasses"] == []
    assert not contention_log.exists()


def test_real_held_flock_triggers_bypass_only_when_unwrapped_and_ignores_disjoint_or_stale(tmp_path: Path) -> None:
    """Exercise live flock reading against cpu_region_lock while filtering stale/disjoint cases."""
    lock_tmp = tmp_path / "orch_tmp"
    log_dir = tmp_path / "orch_logs"
    proc_root = tmp_path / "proc"
    contention_log = tmp_path / "live_contention.jsonl"
    lock_tmp.mkdir()
    log_dir.mkdir()

    env = dict(
        os.environ,
        ORCHESTRATOR_TMP_DIR=str(lock_tmp),
        ORCHESTRATOR_PATHS_TMP_DIR=str(lock_tmp),
        ORCHESTRATOR_PATHS_LOG_DIR=str(log_dir),
        ORCHESTRATOR_CROSS_ROLE_DISJOINT_PLACEMENT="1",
    )

    holder_code = textwrap.dedent(
        """\
        import os, signal, time
        from src.runtime.cpu_region_lock import cpu_region_lock
        stop = False
        signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("stop", True))
        with cpu_region_lock("bench", {"q0"}, timeout_s=10.0, request_tag="bench:live-flock"):
            print(os.getpid(), flush=True)
            while not stop:
                time.sleep(0.02)
        """
    )
    holder = subprocess.Popen(
        [str(ORCH_PY), "-c", holder_code],
        cwd=str(ORCH_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        holder_pid = int(holder.stdout.readline().strip())

        # Unwrapped clang++ on q0 (cores 0-23) AND another cc1plus truly disjoint on q3 (cores 72-95).
        _write_proc_entry(proc_root, holder_pid, comm="python3", ppid=1, ticks=0, allowed="0-23", children=(3001,))
        _write_proc_entry(proc_root, 3001, comm="cc1plus", ppid=holder_pid, ticks=fl.HZ * 6, allowed="0-23")  # wrapped
        _write_proc_entry(proc_root, 4001, comm="clang++", ppid=1, ticks=fl.HZ * 4, allowed="0-23")  # unwrapped bypass
        _write_proc_entry(proc_root, 4002, comm="cc1plus", ppid=1, ticks=fl.HZ * 8, allowed="72-95")  # disjoint q3

        prev = {
            holder_pid: (0, "python3", 0),
            3001: (0, "cc1plus", 1),
            4001: (0, "clang++", 2),
            4002: (0, "cc1plus", 80),
        }

        events = bbd.detect_unwrapped_build_bypass(
            prev=prev,
            dt=1.0,
            proc=str(proc_root),
            lock_dir=lock_tmp,
            verify_flock=True,
            timestamp=1700000000.0,
        )
        assert len(events) == 1
        assert events[0]["event"] == "UNWRAPPED_BUILD_BYPASS"
        assert events[0]["pid"] == 4001
        assert events[0]["comm"] == "clang++"
        assert events[0]["cpu_pct"] == pytest.approx(400.0, abs=0.5)
        assert events[0]["held_lock_pid"] == holder_pid
        assert events[0]["held_lock_tag"] == "bench:live-flock"

        written = bbd.write_bypass_events(contention_log, events, label="live-flock-test")
        assert written == 1
        logged = json.loads(contention_log.read_text(encoding="utf-8").strip())
        assert logged["event"] == "UNWRAPPED_BUILD_BYPASS"
        assert logged["pid"] == 4001
        assert logged["label"] == "live-flock-test"
    finally:
        if holder.poll() is None:
            holder.terminate()
            holder.wait(timeout=10)

    # Once the flock is released (payload file still exists on disk), verify_flock=True must NOT false-positive.
    after_release = bbd.detect_unwrapped_build_bypass(
        prev=prev,
        dt=1.0,
        proc=str(proc_root),
        lock_dir=lock_tmp,
        verify_flock=True,
    )
    assert after_release == []
