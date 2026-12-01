"""Kernel-enforced isolation primitives for code_exec_scorer (EV-32 & EV-33).

Implements two orthogonal, fail-closed Linux kernel isolation layers:

1. **EV-32 — cgroup v2 subtree bounds & atomic reaping (`CgroupV2Subtree`)**:
   - Creates a dedicated, non-preexisting child cgroup leaf per execution.
   - Enforces `pids.max` (default 64, bounding only the scorer's own subtree —
     unaffected by host co-tenant thread count), `memory.max` (+ `memory.swap.max=0`,
     `memory.oom.group=1`), and `cpuset.cpus` (e.g. eval quadrant `112-119`) whenever
     those controllers are delegated into the leaf.
   - Never mutates a shared parent's `cgroup.subtree_control` when the parent has
     internal processes or sibling domain cgroups (e.g. `/sys/fs/cgroup/rowflow`),
     preventing the Linux 6.8 `domain threaded` conversion that would turn sibling
     domain cgroups into `domain invalid`.
   - Applies `os.sched_setaffinity` directly in the child when `cpuset_cpus` is
     requested and the `cpuset` controller is not delegated.
   - Reaps the entire descendant tree atomically on exit/timeout via `cgroup.kill`
     (catching `setsid()` / double-forked grandchildren that escape `os.killpg`),
     harvests `pids.peak` / `pids.events` / `memory.peak` / `memory.events`, and
     removes the leaf directory cleanly.
   - Fails closed (`SandboxUnavailable`) in `strict=True` mode if any requested
     controller is not delegated; in non-strict mode, reports exact enforcement
     and undelegated reasons in structured telemetry.

2. **EV-33 — Bubblewrap capability probe & native Landlock ABI 4 + seccomp-bpf floor**:
   - Probes live host capabilities honestly without bypassing any OS boundary:
     `bwrap` binary + live unprivileged userns (`apparmor_restrict_unprivileged_userns`),
     Landlock ABI version (ABI >= 4 adds kernel-enforced TCP bind/connect denial),
     seccomp-bpf (`PR_SET_NO_NEW_PRIVS` + `SECCOMP_MODE_FILTER` on `x86_64`),
     and cgroup v2 delegation state.
   - Provides a native kernel-floor pre-exec sandbox (`apply_landlock_and_seccomp`)
     that enforces:
       - Landlock read-only `/` + read-write `/dev/null` + read-write per-run scratch
         directory + ABI 4 TCP bind/connect denial (zero net-port allow rules), AND
       - seccomp-bpf architecture validation (`AUDIT_ARCH_X86_64`, x32-bit denied) +
         `EACCES` denial of `socket`, `connect`, `bind`, `listen`, `accept`, `accept4`,
         `sendto`, `sendmsg`, `sendmmsg`, `socketpair`, `io_uring_setup`,
         `io_uring_enter`, `io_uring_register`, `ptrace`, `process_vm_readv`,
         `process_vm_writev`.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import errno
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
import signal
import struct
import subprocess
import time
from typing import Any


class SandboxUnavailable(RuntimeError):
    """Requested isolation could not be established; never score as a model failure."""


SANDBOX_PREEXEC_PREFIX = "__SANDBOX_SETUP_FAILED__:"

# ---------------------------------------------------------------------------
# Linux x86_64 syscall / prctl / Landlock / seccomp-bpf constants
# ---------------------------------------------------------------------------

PR_GET_SECCOMP = 21
PR_SET_SECCOMP = 22
PR_SET_NO_NEW_PRIVS = 38
SECCOMP_MODE_FILTER = 2

# x86_64 Landlock syscall numbers (from <asm/unistd_64.h>)
SYS_LANDLOCK_CREATE_RULESET = 444
SYS_LANDLOCK_ADD_RULE = 445
SYS_LANDLOCK_RESTRICT_SELF = 446

LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
LANDLOCK_RULE_PATH_BENEATH = 1

# Landlock FS access rights (ABI 1..4, <linux/landlock.h>)
LANDLOCK_ACCESS_FS_EXECUTE = 1 << 0
LANDLOCK_ACCESS_FS_WRITE_FILE = 1 << 1
LANDLOCK_ACCESS_FS_READ_FILE = 1 << 2
LANDLOCK_ACCESS_FS_READ_DIR = 1 << 3
LANDLOCK_ACCESS_FS_REMOVE_DIR = 1 << 4
LANDLOCK_ACCESS_FS_REMOVE_FILE = 1 << 5
LANDLOCK_ACCESS_FS_MAKE_CHAR = 1 << 6
LANDLOCK_ACCESS_FS_MAKE_DIR = 1 << 7
LANDLOCK_ACCESS_FS_MAKE_REG = 1 << 8
LANDLOCK_ACCESS_FS_MAKE_SOCK = 1 << 9
LANDLOCK_ACCESS_FS_MAKE_FIFO = 1 << 10
LANDLOCK_ACCESS_FS_MAKE_BLOCK = 1 << 11
LANDLOCK_ACCESS_FS_MAKE_SYM = 1 << 12
LANDLOCK_ACCESS_FS_REFER = 1 << 13  # ABI >= 2
LANDLOCK_ACCESS_FS_TRUNCATE = 1 << 14  # ABI >= 3

# Landlock NET access rights (ABI >= 4)
LANDLOCK_ACCESS_NET_BIND_TCP = 1 << 0
LANDLOCK_ACCESS_NET_CONNECT_TCP = 1 << 1

_LANDLOCK_FS_ABI1 = (
    LANDLOCK_ACCESS_FS_EXECUTE
    | LANDLOCK_ACCESS_FS_WRITE_FILE
    | LANDLOCK_ACCESS_FS_READ_FILE
    | LANDLOCK_ACCESS_FS_READ_DIR
    | LANDLOCK_ACCESS_FS_REMOVE_DIR
    | LANDLOCK_ACCESS_FS_REMOVE_FILE
    | LANDLOCK_ACCESS_FS_MAKE_CHAR
    | LANDLOCK_ACCESS_FS_MAKE_DIR
    | LANDLOCK_ACCESS_FS_MAKE_REG
    | LANDLOCK_ACCESS_FS_MAKE_SOCK
    | LANDLOCK_ACCESS_FS_MAKE_FIFO
    | LANDLOCK_ACCESS_FS_MAKE_BLOCK
    | LANDLOCK_ACCESS_FS_MAKE_SYM
)
_LANDLOCK_FS_RO = (
    LANDLOCK_ACCESS_FS_EXECUTE
    | LANDLOCK_ACCESS_FS_READ_FILE
    | LANDLOCK_ACCESS_FS_READ_DIR
)
_LANDLOCK_FS_SCRATCH_BASE = (
    LANDLOCK_ACCESS_FS_EXECUTE
    | LANDLOCK_ACCESS_FS_WRITE_FILE
    | LANDLOCK_ACCESS_FS_READ_FILE
    | LANDLOCK_ACCESS_FS_READ_DIR
    | LANDLOCK_ACCESS_FS_REMOVE_DIR
    | LANDLOCK_ACCESS_FS_REMOVE_FILE
    | LANDLOCK_ACCESS_FS_MAKE_DIR
    | LANDLOCK_ACCESS_FS_MAKE_REG
    | LANDLOCK_ACCESS_FS_MAKE_SYM
)

# BPF & seccomp constants (<linux/bpf_common.h>, <linux/seccomp.h>, <linux/audit.h>)
BPF_LD = 0x00
BPF_JMP = 0x05
BPF_RET = 0x06
BPF_W = 0x00
BPF_ABS = 0x20
BPF_JEQ = 0x10
BPF_JSET = 0x40
BPF_K = 0x00

SECCOMP_RET_KILL_PROCESS = 0x80000000
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_ALLOW = 0x7FFF0000

AUDIT_ARCH_X86_64 = 0xC000003E
X32_SYSCALL_BIT = 0x40000000

# x86_64 syscall numbers denied by the kernel-floor network/egress/debug policy
SECCOMP_DENIED_SYSCALLS_X86_64: dict[str, int] = {
    "socket": 41,
    "connect": 42,
    "accept": 43,
    "sendto": 44,
    "sendmsg": 46,
    "bind": 49,
    "listen": 50,
    "socketpair": 53,
    "ptrace": 101,
    "accept4": 288,
    "sendmmsg": 307,
    "process_vm_readv": 310,
    "process_vm_writev": 311,
    "io_uring_setup": 425,
    "io_uring_enter": 426,
    "io_uring_register": 427,
}

DEFAULT_CGROUP_PIDS_MAX = 64
DEFAULT_EVAL_QUADRANT_CPUSET = "112-119"

_LIBC: ctypes.CDLL | None = None


def _get_libc() -> ctypes.CDLL:
    global _LIBC
    if _LIBC is None:
        _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
    return _LIBC


class _LandlockRulesetAttrV1(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _LandlockRulesetAttrV4(ctypes.Structure):
    _fields_ = [
        ("handled_access_fs", ctypes.c_uint64),
        ("handled_access_net", ctypes.c_uint64),
    ]


class _LandlockPathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
    ]


class _SockFprog(ctypes.Structure):
    _fields_ = [
        ("len", ctypes.c_ushort),
        ("filter", ctypes.c_void_p),
    ]


# ---------------------------------------------------------------------------
# CPU set parsing & structured configuration / telemetry
# ---------------------------------------------------------------------------


def parse_cpuset(value: str | None, *, label: str = "CPU set") -> set[int]:
    """Parse a Linux cpuset string (e.g. '112-119' or '0,2-3') into a set of CPU IDs."""
    cpus: set[int] = set()
    if not isinstance(value, str) or not value or len(value) > 1024:
        raise SandboxUnavailable(f"a nonempty explicit {label} is required")
    for component in value.split(","):
        if not re.fullmatch(r"[0-9]+(?:-[0-9]+)?", component):
            raise SandboxUnavailable(f"invalid {label}")
        parts = [int(x) for x in component.split("-")]
        lo, hi = parts[0], parts[-1]
        if lo > hi or hi > 65535:
            raise SandboxUnavailable(f"invalid {label} range")
        cpus.update(range(lo, hi + 1))
    return cpus


def format_cpuset(cpus: set[int]) -> str:
    """Format a set of CPU IDs as a compact Linux cpuset range string."""
    if not cpus:
        return ""
    ordered = sorted(cpus)
    ranges: list[str] = []
    start = prev = ordered[0]
    for cpu in ordered[1:]:
        if cpu == prev + 1:
            prev = cpu
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = cpu
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


@dataclass(frozen=True)
class CgroupConfig:
    """Configuration for per-execution cgroup v2 subtree isolation (EV-32)."""

    enabled: bool = True
    parent: str | None = None
    pids_max: int | None = DEFAULT_CGROUP_PIDS_MAX
    memory_max_bytes: int | None = None
    memory_swap_max: int | None = 0
    oom_group: bool = True
    cpuset_cpus: str | None = None
    strict: bool = False
    auto_enable_empty_parent: bool = False

    def resolved_parent(self) -> Path:
        raw = self.parent or os.environ.get("CODEEXEC_CGROUP_PARENT") or "/sys/fs/cgroup"
        return Path(raw)


@dataclass
class IsolationTelemetry:
    """Structured per-run isolation & cgroup telemetry."""

    requested_isolation: str
    isolation_backend: str
    fallback_reason: str | None = None
    landlock_abi: int | None = None
    landlock_enforced: bool = False
    landlock_net_denied: bool = False
    seccomp_enforced: bool = False
    seccomp_denied_syscalls: list[str] = field(default_factory=list)
    cgroup_enabled: bool = False
    cgroup_parent: str | None = None
    cgroup_leaf_used: bool = False
    cgroup_controllers_available: list[str] = field(default_factory=list)
    cgroup_pids_max: int | None = None
    cgroup_pids_max_enforced: bool = False
    cgroup_pids_peak: int | None = None
    cgroup_pids_max_events: int | None = None
    cgroup_memory_max: int | None = None
    cgroup_memory_max_enforced: bool = False
    cgroup_memory_peak: int | None = None
    cgroup_memory_oom_kills: int | None = None
    cgroup_cpuset: str | None = None
    cgroup_cpuset_enforced: bool = False
    sched_affinity_enforced: bool = False
    cgroup_reaped: bool = False
    cgroup_kill_used: bool = False
    cgroup_removed: bool = False
    cgroup_undelegated_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_isolation": self.requested_isolation,
            "isolation_backend": self.isolation_backend,
            "fallback_reason": self.fallback_reason,
            "landlock_abi": self.landlock_abi,
            "landlock_enforced": self.landlock_enforced,
            "landlock_net_denied": self.landlock_net_denied,
            "seccomp_enforced": self.seccomp_enforced,
            "seccomp_denied_syscalls": list(self.seccomp_denied_syscalls),
            "cgroup_enabled": self.cgroup_enabled,
            "cgroup_parent": self.cgroup_parent,
            "cgroup_leaf_used": self.cgroup_leaf_used,
            "cgroup_controllers_available": list(self.cgroup_controllers_available),
            "cgroup_pids_max": self.cgroup_pids_max,
            "cgroup_pids_max_enforced": self.cgroup_pids_max_enforced,
            "cgroup_pids_peak": self.cgroup_pids_peak,
            "cgroup_pids_max_events": self.cgroup_pids_max_events,
            "cgroup_memory_max": self.cgroup_memory_max,
            "cgroup_memory_max_enforced": self.cgroup_memory_max_enforced,
            "cgroup_memory_peak": self.cgroup_memory_peak,
            "cgroup_memory_oom_kills": self.cgroup_memory_oom_kills,
            "cgroup_cpuset": self.cgroup_cpuset,
            "cgroup_cpuset_enforced": self.cgroup_cpuset_enforced,
            "sched_affinity_enforced": self.sched_affinity_enforced,
            "cgroup_reaped": self.cgroup_reaped,
            "cgroup_kill_used": self.cgroup_kill_used,
            "cgroup_removed": self.cgroup_removed,
            "cgroup_undelegated_reason": self.cgroup_undelegated_reason,
        }


# ---------------------------------------------------------------------------
# Cgroup v2 helpers & per-execution subtree manager (EV-32)
# ---------------------------------------------------------------------------


def _verify_cgroup2_mount(path: Path) -> None:
    """Confirm `path` resides on a real kernel `cgroup2` filesystem."""
    mounts: list[tuple[int, str]] = []
    try:
        lines = Path("/proc/self/mountinfo").read_text().splitlines()
    except OSError as exc:
        raise SandboxUnavailable(f"cannot read /proc/self/mountinfo: {exc}") from exc
    for line in lines:
        if " - " not in line:
            continue
        left, right = line.split(" - ", 1)
        raw_mp = left.split()[4]
        mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), raw_mp))
        if path == mount or mount in path.parents:
            mounts.append((len(mount.parts), right.split()[0]))
    if not mounts or max(mounts)[1] != "cgroup2":
        raise SandboxUnavailable(f"cgroup parent {path} is not mounted on cgroup2")


def _write_cgroup_control(path: Path, value: str | int) -> None:
    """Write a value to an existing non-symlink cgroup control file."""
    fd = os.open(str(path), os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        data = f"{value}\n".encode()
        if os.write(fd, data) != len(data):
            raise OSError(f"short write to cgroup control {path.name}")
    finally:
        os.close(fd)


def _read_cgroup_text(path: Path) -> str | None:
    try:
        if path.is_symlink():
            return None
        return path.read_text().strip()
    except OSError:
        return None


def _parse_kv_events(text: str | None) -> dict[str, int]:
    out: dict[str, int] = {}
    if not text:
        return out
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            out[parts[0]] = int(parts[1])
    return out


def _validate_cgroup_parent_path(parent: Path) -> Path:
    if not parent.is_absolute() or ".." in parent.parts:
        raise SandboxUnavailable("cgroup parent must be an absolute canonical path")
    for ancestor in (parent, *parent.parents):
        if ancestor.is_symlink():
            raise SandboxUnavailable(f"symlink cgroup parent rejected: {ancestor}")
    if not parent.is_dir() or parent.resolve() != parent:
        raise SandboxUnavailable(f"canonical cgroup parent directory required: {parent}")
    _verify_cgroup2_mount(parent)
    for ctrl in ("cgroup.type", "cgroup.procs", "cgroup.subtree_control", "cgroup.controllers"):
        ctrl_path = parent / ctrl
        if ctrl_path.is_symlink() or not ctrl_path.exists():
            raise SandboxUnavailable(f"missing or symlinked cgroup control: {ctrl_path}")
    return parent


class CgroupV2Subtree:
    """Per-run cgroup v2 leaf lifecycle: create -> configure -> attach -> harvest -> kill -> rmdir."""

    def __init__(
        self,
        config: CgroupConfig,
        *,
        default_memory_bytes: int | None = None,
    ) -> None:
        self.config = config
        self.parent = config.resolved_parent()
        self.pids_max = config.pids_max
        self.memory_max_bytes = (
            config.memory_max_bytes
            if config.memory_max_bytes is not None
            else default_memory_bytes
        )
        self.memory_swap_max = config.memory_swap_max
        self.oom_group = config.oom_group
        self.cpuset_cpus = config.cpuset_cpus
        self.cpuset_set: set[int] | None = None
        if self.cpuset_cpus is not None:
            self.cpuset_set = parse_cpuset(self.cpuset_cpus, label="cgroup CPU set")
            caller_cpus = os.sched_getaffinity(0)
            if not self.cpuset_set.issubset(caller_cpus):
                raise SandboxUnavailable(
                    f"cgroup CPU set {self.cpuset_cpus} exceeds caller affinity "
                    f"({format_cpuset(caller_cpus)})"
                )
        if self.pids_max is not None and (isinstance(self.pids_max, bool) or self.pids_max < 1):
            raise SandboxUnavailable("cgroup pids_max must be a positive integer")
        if self.memory_max_bytes is not None and (
            isinstance(self.memory_max_bytes, bool) or self.memory_max_bytes < 4096
        ):
            raise SandboxUnavailable("cgroup memory_max_bytes must be >= 4096")

        self.leaf: Path | None = None
        self.controllers_available: list[str] = []
        self.pids_max_enforced = False
        self.memory_max_enforced = False
        self.cpuset_enforced = False
        self.sched_affinity_enforced = False
        self.undelegated_reason: str | None = None
        self._cleaned = False

    def _detect_undelegated_reason(self, missing: list[str]) -> str:
        parent_type = _read_cgroup_text(self.parent / "cgroup.type") or "unknown"
        parent_ctrls = (_read_cgroup_text(self.parent / "cgroup.controllers") or "").split()
        parent_sub = (_read_cgroup_text(self.parent / "cgroup.subtree_control") or "").split()
        procs_text = _read_cgroup_text(self.parent / "cgroup.procs") or ""
        n_procs = len(procs_text.splitlines()) if procs_text else 0
        siblings = sorted(
            p.name
            for p in self.parent.iterdir()
            if p.is_dir() and (self.leaf is None or p != self.leaf)
        )
        present_in_parent = [c for c in missing if c in parent_ctrls]
        absent_from_parent = [c for c in missing if c not in parent_ctrls]
        reasons: list[str] = []
        if absent_from_parent:
            reasons.append(f"controllers {absent_from_parent} not present in parent cgroup.controllers")
        if present_in_parent:
            if n_procs > 0:
                reasons.append(
                    f"controllers {present_in_parent} present on {self.parent} "
                    f"(type={parent_type}, subtree_control={parent_sub}) but undelegated because "
                    f"parent has {n_procs} internal process(es) and sibling dir(s) {siblings} "
                    f"(cgroup v2 no-internal-process rule blocks domain controller delegation; "
                    f"shared parent subtree_control is never mutated to avoid turning sibling "
                    f"domain cgroups into 'domain invalid')"
                )
            else:
                reasons.append(
                    f"controllers {present_in_parent} absent from {self.parent}/cgroup.subtree_control"
                )
        return "; ".join(reasons) or f"missing cgroup controllers: {missing}"

    def prepare(self) -> None:
        """Create and configure the per-run child cgroup leaf."""
        _validate_cgroup_parent_path(self.parent)
        parent_type = _read_cgroup_text(self.parent / "cgroup.type")
        if parent_type != "domain":
            raise SandboxUnavailable(
                f"cgroup parent {self.parent} must be type 'domain' (found {parent_type!r})"
            )

        # Optional safe controller enablement ONLY on a dedicated, completely empty domain parent.
        if self.config.auto_enable_empty_parent:
            self._maybe_enable_empty_parent_controllers()

        leaf_name = f"codeexec_{os.getpid()}_{secrets.token_hex(8)}"
        leaf = self.parent / leaf_name
        try:
            leaf.mkdir()  # never exist_ok; never reuse an existing leaf
        except OSError as exc:
            raise SandboxUnavailable(f"cannot create cgroup leaf {leaf}: {exc}") from exc
        self.leaf = leaf

        try:
            leaf_type = _read_cgroup_text(leaf / "cgroup.type")
            if leaf_type != "domain":
                raise SandboxUnavailable(
                    f"new cgroup leaf {leaf} has unusable type {leaf_type!r} (expected 'domain')"
                )
            ctrl_text = _read_cgroup_text(leaf / "cgroup.controllers") or ""
            self.controllers_available = ctrl_text.split()

            missing: list[str] = []

            if self.pids_max is not None:
                if "pids" in self.controllers_available and (leaf / "pids.max").exists():
                    _write_cgroup_control(leaf / "pids.max", self.pids_max)
                    actual_pids = _read_cgroup_text(leaf / "pids.max")
                    if actual_pids != str(self.pids_max):
                        raise SandboxUnavailable(
                            f"pids.max verification failed: wrote {self.pids_max}, read {actual_pids!r}"
                        )
                    self.pids_max_enforced = True
                else:
                    missing.append("pids")

            if self.memory_max_bytes is not None:
                if "memory" in self.controllers_available and (leaf / "memory.max").exists():
                    _write_cgroup_control(leaf / "memory.max", self.memory_max_bytes)
                    if self.memory_swap_max is not None and (leaf / "memory.swap.max").exists():
                        try:
                            _write_cgroup_control(leaf / "memory.swap.max", self.memory_swap_max)
                        except OSError:
                            pass  # swap accounting may be disabled on host
                    if self.oom_group and (leaf / "memory.oom.group").exists():
                        try:
                            _write_cgroup_control(leaf / "memory.oom.group", 1)
                        except OSError:
                            pass
                    self.memory_max_enforced = True
                else:
                    missing.append("memory")

            if self.cpuset_cpus is not None:
                if "cpuset" in self.controllers_available and (leaf / "cpuset.cpus").exists():
                    _write_cgroup_control(leaf / "cpuset.cpus", self.cpuset_cpus)
                    eff = _read_cgroup_text(leaf / "cpuset.cpus.effective")
                    if eff and self.cpuset_set is not None and parse_cpuset(eff) != self.cpuset_set:
                        raise SandboxUnavailable(
                            f"cpuset.cpus.effective mismatch: wanted {self.cpuset_cpus}, got {eff}"
                        )
                    self.cpuset_enforced = True
                else:
                    missing.append("cpuset")

            if missing:
                self.undelegated_reason = self._detect_undelegated_reason(missing)
                if self.config.strict:
                    raise SandboxUnavailable(
                        f"strict cgroup enforcement failed: {self.undelegated_reason}"
                    )
        except Exception:
            self.cleanup()
            raise

    def _maybe_enable_empty_parent_controllers(self) -> None:
        procs = _read_cgroup_text(self.parent / "cgroup.procs") or ""
        if procs:
            return
        siblings = [p for p in self.parent.iterdir() if p.is_dir()]
        if siblings:
            return
        avail = set((_read_cgroup_text(self.parent / "cgroup.controllers") or "").split())
        active = set((_read_cgroup_text(self.parent / "cgroup.subtree_control") or "").split())
        wanted: list[str] = []
        if self.pids_max is not None and "pids" in avail and "pids" not in active:
            wanted.append("+pids")
        if self.memory_max_bytes is not None and "memory" in avail and "memory" not in active:
            wanted.append("+memory")
        if self.cpuset_cpus is not None and "cpuset" in avail and "cpuset" not in active:
            wanted.append("+cpuset")
        if wanted:
            try:
                _write_cgroup_control(self.parent / "cgroup.subtree_control", " ".join(wanted))
            except OSError:
                pass  # strict mode will fail closed after leaf creation if still missing

    def attach_current_process(self) -> None:
        """Called in preexec_fn: move child into the leaf and verify membership."""
        if self.leaf is None:
            raise RuntimeError(f"{SANDBOX_PREEXEC_PREFIX}cgroup leaf not prepared")
        try:
            _write_cgroup_control(self.leaf / "cgroup.procs", os.getpid())
        except OSError as exc:
            raise RuntimeError(
                f"{SANDBOX_PREEXEC_PREFIX}failed to join cgroup leaf {self.leaf}: {exc}"
            ) from exc
        # Verify kernel membership via /proc/self/cgroup when leaf is under /sys/fs/cgroup.
        try:
            cg_root = Path("/sys/fs/cgroup").resolve()
            if cg_root in self.leaf.parents:
                rel = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[-1]
                observed = (cg_root / rel.lstrip("/")).resolve()
                if observed != self.leaf.resolve():
                    raise RuntimeError(
                        f"{SANDBOX_PREEXEC_PREFIX}cgroup membership mismatch: "
                        f"expected {self.leaf}, got {observed}"
                    )
        except RuntimeError:
            raise
        except OSError:
            pass
        if self.cpuset_set is not None and not self.cpuset_enforced:
            try:
                os.sched_setaffinity(0, self.cpuset_set)
            except OSError as exc:
                raise RuntimeError(
                    f"{SANDBOX_PREEXEC_PREFIX}sched_setaffinity({self.cpuset_cpus}) failed: {exc}"
                ) from exc

    def harvest_telemetry(self, telemetry: IsolationTelemetry) -> None:
        """Populate cgroup peak/event telemetry before leaf teardown."""
        telemetry.cgroup_enabled = True
        telemetry.cgroup_parent = str(self.parent)
        telemetry.cgroup_leaf_used = self.leaf is not None
        telemetry.cgroup_controllers_available = list(self.controllers_available)
        telemetry.cgroup_pids_max = self.pids_max
        telemetry.cgroup_pids_max_enforced = self.pids_max_enforced
        telemetry.cgroup_memory_max = self.memory_max_bytes
        telemetry.cgroup_memory_max_enforced = self.memory_max_enforced
        telemetry.cgroup_cpuset = self.cpuset_cpus
        telemetry.cgroup_cpuset_enforced = self.cpuset_enforced
        telemetry.sched_affinity_enforced = (
            self.cpuset_set is not None and not self.cpuset_enforced
        )
        telemetry.cgroup_undelegated_reason = self.undelegated_reason

        if self.leaf is None or not self.leaf.exists():
            return

        pids_peak = _read_cgroup_text(self.leaf / "pids.peak")
        if pids_peak and pids_peak.isdigit():
            telemetry.cgroup_pids_peak = int(pids_peak)
        pids_ev = _parse_kv_events(_read_cgroup_text(self.leaf / "pids.events"))
        if "max" in pids_ev:
            telemetry.cgroup_pids_max_events = pids_ev["max"]

        mem_peak = _read_cgroup_text(self.leaf / "memory.peak")
        if mem_peak and mem_peak.isdigit():
            telemetry.cgroup_memory_peak = int(mem_peak)
        mem_ev = _parse_kv_events(_read_cgroup_text(self.leaf / "memory.events"))
        if "oom_kill" in mem_ev:
            telemetry.cgroup_memory_oom_kills = mem_ev["oom_kill"]

    def kill_subtree(self) -> tuple[bool, bool]:
        """Atomically kill all processes in the leaf via `cgroup.kill` (fallback: SIGKILL loop).

        Returns `(reaped, cgroup_kill_used)`.
        """
        if self.leaf is None or not self.leaf.exists():
            return False, False
        kill_file = self.leaf / "cgroup.kill"
        kill_used = False
        if kill_file.exists() and not kill_file.is_symlink():
            try:
                _write_cgroup_control(kill_file, 1)
                kill_used = True
            except OSError:
                kill_used = False
        if not kill_used:
            # Fallback for kernels lacking cgroup.kill: iterate cgroup.procs
            for _ in range(5):
                procs = (_read_cgroup_text(self.leaf / "cgroup.procs") or "").split()
                if not procs:
                    break
                for raw_pid in procs:
                    if raw_pid.isdigit():
                        try:
                            os.kill(int(raw_pid), signal.SIGKILL)
                        except (ProcessLookupError, PermissionError):
                            pass
                time.sleep(0.01)
        # Wait briefly for kernel to drain the leaf to populated=0
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            events = _parse_kv_events(_read_cgroup_text(self.leaf / "cgroup.events"))
            procs = (_read_cgroup_text(self.leaf / "cgroup.procs") or "").split()
            if events.get("populated", 0) == 0 and not procs:
                return True, kill_used
            if kill_used:
                try:
                    _write_cgroup_control(kill_file, 1)
                except OSError:
                    pass
            time.sleep(0.01)
        procs = (_read_cgroup_text(self.leaf / "cgroup.procs") or "").split()
        return (len(procs) == 0), kill_used

    def cleanup(self, telemetry: IsolationTelemetry | None = None) -> None:
        """Harvest telemetry, atomically reap all descendants, and remove the leaf."""
        if self._cleaned:
            return
        self._cleaned = True
        if telemetry is not None:
            self.harvest_telemetry(telemetry)
        if self.leaf is None:
            return
        reaped, kill_used = self.kill_subtree()
        removed = False
        if self.leaf.exists():
            for _ in range(40):
                try:
                    self.leaf.rmdir()
                    removed = True
                    break
                except FileNotFoundError:
                    removed = True
                    break
                except OSError:
                    time.sleep(0.025)
        else:
            removed = True
        if telemetry is not None:
            telemetry.cgroup_reaped = reaped
            telemetry.cgroup_kill_used = kill_used
            telemetry.cgroup_removed = removed


# ---------------------------------------------------------------------------
# Landlock ABI 4 + seccomp-bpf kernel-floor sandbox (EV-33)
# ---------------------------------------------------------------------------


def probe_landlock_abi() -> int:
    """Return kernel Landlock ABI version (>=1), or 0 if unavailable."""
    if sys_platform_is_linux() is False:
        return 0
    try:
        libc = _get_libc()
        abi = int(
            libc.syscall(
                SYS_LANDLOCK_CREATE_RULESET,
                None,
                ctypes.c_size_t(0),
                ctypes.c_uint32(LANDLOCK_CREATE_RULESET_VERSION),
            )
        )
        return abi if abi > 0 else 0
    except OSError:
        return 0


def sys_platform_is_linux() -> bool:
    return platform.system().lower() == "linux"


def build_seccomp_bpf_x86_64(
    denied_syscalls: dict[str, int] | None = None,
    *,
    deny_errno: int = errno.EACCES,
) -> bytes:
    """Assemble a classic BPF seccomp filter for x86_64 denying network/io_uring/ptrace.

    Enforces:
    - `arch == AUDIT_ARCH_X86_64` (else `SECCOMP_RET_KILL_PROCESS` to prevent compat bypass)
    - `(nr & X32_SYSCALL_BIT) == 0` (else `SECCOMP_RET_KILL_PROCESS` to prevent x32 bypass)
    - Every syscall in `denied_syscalls` returns `SECCOMP_RET_ERRNO | deny_errno`
    - All other syscalls return `SECCOMP_RET_ALLOW`.
    """
    table = SECCOMP_DENIED_SYSCALLS_X86_64 if denied_syscalls is None else denied_syscalls
    nrs = sorted(set(table.values()))
    if len(nrs) >= 250:
        raise ValueError("seccomp deny list exceeds classic BPF 8-bit jump range")

    def stmt(code: int, k: int) -> bytes:
        return struct.pack("HBBI", code, 0, 0, k)

    def jump(code: int, k: int, jt: int, jf: int) -> bytes:
        return struct.pack("HBBI", code, jt, jf, k)

    insns: list[bytes] = [
        # [0] Load seccomp_data.arch (offset 4)
        stmt(BPF_LD | BPF_W | BPF_ABS, 4),
        # [1] If arch == AUDIT_ARCH_X86_64 -> skip KILL (jump +1 to [3])
        jump(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0),
        # [2] Wrong arch -> kill process
        stmt(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
        # [3] Load seccomp_data.nr (offset 0)
        stmt(BPF_LD | BPF_W | BPF_ABS, 0),
        # [4] If nr & X32_SYSCALL_BIT != 0 -> fall through to KILL [5], else jump +1 to [6]
        jump(BPF_JMP | BPF_JSET | BPF_K, X32_SYSCALL_BIT, 0, 1),
        # [5] x32 syscall -> kill process
        stmt(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
    ]
    total = len(nrs)
    for idx, nr in enumerate(nrs):
        # At [6 + idx], next is [6 + idx + 1]; DENY is at [6 + total + 1] -> jt = total - idx
        insns.append(jump(BPF_JMP | BPF_JEQ | BPF_K, nr, total - idx, 0))
    insns.append(stmt(BPF_RET | BPF_K, SECCOMP_RET_ALLOW))
    insns.append(stmt(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (deny_errno & 0xFFFF)))
    return b"".join(insns)


def _landlock_fs_mask_for_abi(abi: int) -> tuple[int, int, int]:
    """Return `(handled_fs, scratch_rw_fs, devnull_rw_fs)` masks valid for `abi`."""
    handled = _LANDLOCK_FS_ABI1
    scratch = _LANDLOCK_FS_SCRATCH_BASE
    devnull = LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_WRITE_FILE
    if abi >= 2:
        handled |= LANDLOCK_ACCESS_FS_REFER
        scratch |= LANDLOCK_ACCESS_FS_REFER
    if abi >= 3:
        handled |= LANDLOCK_ACCESS_FS_TRUNCATE
        scratch |= LANDLOCK_ACCESS_FS_TRUNCATE
        devnull |= LANDLOCK_ACCESS_FS_TRUNCATE
    return handled, scratch, devnull


def prepare_landlock_seccomp_plan(
    scratch_dir: Path,
    *,
    enable_seccomp: bool = True,
) -> dict[str, Any]:
    """Validate host support and pre-build buffers in the parent before `fork()`."""
    abi = probe_landlock_abi()
    if abi < 1:
        raise SandboxUnavailable("Landlock LSM is unavailable on this kernel (ABI < 1)")
    arch = platform.machine()
    bpf_bytes: bytes | None = None
    denied_names: list[str] = []
    if enable_seccomp:
        if arch != "x86_64":
            raise SandboxUnavailable(f"seccomp-bpf policy only implemented for x86_64 (found {arch})")
        bpf_bytes = build_seccomp_bpf_x86_64()
        denied_names = sorted(SECCOMP_DENIED_SYSCALLS_X86_64)
    # Pre-load libc in parent so preexec_fn does not need dlopen()
    libc = _get_libc()
    return {
        "libc": libc,
        "landlock_abi": abi,
        "landlock_net_denied": abi >= 4,
        "scratch_real": os.path.realpath(str(scratch_dir)),
        "enable_seccomp": enable_seccomp,
        "bpf_bytes": bpf_bytes,
        "denied_names": denied_names,
    }


def apply_landlock_and_seccomp(plan: dict[str, Any]) -> None:
    """Apply PR_SET_NO_NEW_PRIVS + Landlock (RO root + RW scratch + ABI 4 TCP deny) + seccomp-bpf.

    Intended to run in `preexec_fn` immediately before `execve()`. Raises
    `RuntimeError(SANDBOX_PREEXEC_PREFIX + ...)` on any kernel refusal so the parent
    always converts setup failure into `SandboxUnavailable`.
    """
    libc: ctypes.CDLL = plan["libc"]
    abi: int = plan["landlock_abi"]
    scratch_real: str = plan["scratch_real"]

    # 1. PR_SET_NO_NEW_PRIVS (mandatory prerequisite for both Landlock and unprivileged seccomp)
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise RuntimeError(f"{SANDBOX_PREEXEC_PREFIX}PR_SET_NO_NEW_PRIVS failed: errno={err}")

    # 2. Landlock ruleset (ABI-aware; ABI >= 4 enforces kernel-level TCP bind/connect deny)
    handled_fs, scratch_fs, devnull_fs = _landlock_fs_mask_for_abi(abi)
    if abi >= 4:
        attr = _LandlockRulesetAttrV4(
            handled_fs,
            LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP,
        )
    else:
        attr = _LandlockRulesetAttrV1(handled_fs)

    rs_fd = int(
        libc.syscall(
            SYS_LANDLOCK_CREATE_RULESET,
            ctypes.byref(attr),
            ctypes.c_size_t(ctypes.sizeof(attr)),
            ctypes.c_uint32(0),
        )
    )
    if rs_fd < 0:
        err = ctypes.get_errno()
        raise RuntimeError(f"{SANDBOX_PREEXEC_PREFIX}landlock_create_ruleset failed: errno={err}")

    try:
        def _add_path_rule(path_str: str, access_mask: int) -> None:
            fd = os.open(path_str, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = _LandlockPathBeneathAttr(access_mask, fd)
                rc = int(
                    libc.syscall(
                        SYS_LANDLOCK_ADD_RULE,
                        ctypes.c_int(rs_fd),
                        ctypes.c_uint32(LANDLOCK_RULE_PATH_BENEATH),
                        ctypes.byref(rule),
                        ctypes.c_uint32(0),
                    )
                )
                if rc != 0:
                    err = ctypes.get_errno()
                    raise RuntimeError(
                        f"{SANDBOX_PREEXEC_PREFIX}landlock_add_rule({path_str}) failed: errno={err}"
                    )
            finally:
                os.close(fd)

        # Read-only root so interpreter & stdlib load while all host writes are kernel-denied
        _add_path_rule("/", _LANDLOCK_FS_RO)
        # Allow standard /dev/null redirections
        if os.path.exists("/dev/null"):
            _add_path_rule("/dev/null", devnull_fs)
        # Allow read-write inside this execution's private scratch directory only
        _add_path_rule(scratch_real, scratch_fs)

        rc = int(libc.syscall(SYS_LANDLOCK_RESTRICT_SELF, ctypes.c_int(rs_fd), ctypes.c_uint32(0)))
        if rc != 0:
            err = ctypes.get_errno()
            raise RuntimeError(
                f"{SANDBOX_PREEXEC_PREFIX}landlock_restrict_self failed: errno={err}"
            )
    finally:
        os.close(rs_fd)

    # 3. seccomp-bpf network + io_uring + ptrace denial
    if plan["enable_seccomp"]:
        bpf_bytes: bytes = plan["bpf_bytes"]
        buf = ctypes.create_string_buffer(bpf_bytes)
        fprog = _SockFprog(len(bpf_bytes) // 8, ctypes.addressof(buf))
        rc = int(libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(fprog), 0, 0))
        if rc != 0:
            err = ctypes.get_errno()
            raise RuntimeError(f"{SANDBOX_PREEXEC_PREFIX}prctl(PR_SET_SECCOMP) failed: errno={err}")


# ---------------------------------------------------------------------------
# Live host capability probe (read-only + transient empty-leaf check)
# ---------------------------------------------------------------------------


def _read_sysctl_int(path: str) -> int | None:
    try:
        raw = Path(path).read_text().strip()
        return int(raw)
    except (OSError, ValueError):
        return None


def probe_bubblewrap_usable(bwrap_exe: str = "/usr/bin/bwrap") -> dict[str, Any]:
    """Probe whether `bwrap` and unprivileged userns work on this host right now."""
    bwrap_path = Path(bwrap_exe)
    bwrap_present = bwrap_path.is_absolute() and bwrap_path.is_file() and os.access(bwrap_path, os.X_OK)
    which_bwrap = shutil.which("bwrap")
    unshare_path = shutil.which("unshare")
    userns_clone = _read_sysctl_int("/proc/sys/kernel/unprivileged_userns_clone")
    apparmor_restrict = _read_sysctl_int("/proc/sys/kernel/apparmor_restrict_unprivileged_userns")

    unshare_ok = False
    unshare_error: str | None = None
    if unshare_path:
        try:
            res = subprocess.run(
                [unshare_path, "--user", "--map-root-user", "true"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            unshare_ok = res.returncode == 0
            if not unshare_ok:
                unshare_error = (res.stderr or res.stdout).strip()[:200] or f"exit {res.returncode}"
        except (OSError, subprocess.TimeoutExpired) as exc:
            unshare_error = str(exc)[:200]
    else:
        unshare_error = "unshare binary not found"

    bwrap_usable = False
    bwrap_error: str | None = None
    if not bwrap_present:
        bwrap_error = f"bwrap binary not found at {bwrap_exe}"
    elif not unshare_ok:
        bwrap_error = f"unprivileged userns unavailable ({unshare_error})"
    else:
        try:
            res = subprocess.run(
                [
                    str(bwrap_path),
                    "--unshare-user",
                    "--unshare-pid",
                    "--unshare-net",
                    "--die-with-parent",
                    "--new-session",
                    "--ro-bind",
                    "/usr",
                    "/usr",
                    "--symlink",
                    "usr/lib",
                    "/lib",
                    "--symlink",
                    "usr/lib64",
                    "/lib64",
                    "--tmpfs",
                    "/tmp",
                    "--",
                    "/usr/bin/true",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            bwrap_usable = res.returncode == 0
            if not bwrap_usable:
                bwrap_error = (res.stderr or res.stdout).strip()[:200] or f"exit {res.returncode}"
        except (OSError, subprocess.TimeoutExpired) as exc:
            bwrap_error = str(exc)[:200]

    return {
        "bwrap_exe": bwrap_exe,
        "bwrap_present": bwrap_present,
        "bwrap_which": which_bwrap,
        "unshare_path": unshare_path,
        "unprivileged_userns_clone": userns_clone,
        "apparmor_restrict_unprivileged_userns": apparmor_restrict,
        "unprivileged_userns_usable": unshare_ok,
        "unprivileged_userns_error": unshare_error,
        "usable": bwrap_usable,
        "error": bwrap_error,
    }


def probe_cgroup_v2(parent: str | None = None) -> dict[str, Any]:
    """Probe cgroup v2 mount, child leaf creation, cgroup.kill, and controller delegation.

    Never mutates `parent/cgroup.subtree_control`.
    """
    parent_path = Path(parent or os.environ.get("CODEEXEC_CGROUP_PARENT") or "/sys/fs/cgroup")
    info: dict[str, Any] = {
        "parent": str(parent_path),
        "mounted_cgroup2": False,
        "parent_type": None,
        "parent_controllers": [],
        "parent_subtree_control": [],
        "parent_internal_procs_count": None,
        "sibling_cgroups": [],
        "child_leaf_creatable": False,
        "cgroup_kill_available": False,
        "leaf_controllers": [],
        "pids_delegated": False,
        "memory_delegated": False,
        "cpuset_delegated": False,
        "undelegated_reason": None,
    }
    try:
        _validate_cgroup_parent_path(parent_path)
    except SandboxUnavailable as exc:
        info["undelegated_reason"] = str(exc)
        return info

    info["mounted_cgroup2"] = True
    info["parent_type"] = _read_cgroup_text(parent_path / "cgroup.type")
    info["parent_controllers"] = (_read_cgroup_text(parent_path / "cgroup.controllers") or "").split()
    info["parent_subtree_control"] = (
        _read_cgroup_text(parent_path / "cgroup.subtree_control") or ""
    ).split()
    procs_text = _read_cgroup_text(parent_path / "cgroup.procs") or ""
    info["parent_internal_procs_count"] = len(procs_text.splitlines()) if procs_text else 0
    info["sibling_cgroups"] = sorted(p.name for p in parent_path.iterdir() if p.is_dir())

    probe_leaf = parent_path / f".codeexec_probe_{os.getpid()}_{secrets.token_hex(6)}"
    try:
        probe_leaf.mkdir()
        info["child_leaf_creatable"] = True
        info["cgroup_kill_available"] = (probe_leaf / "cgroup.kill").exists()
        leaf_ctrls = (_read_cgroup_text(probe_leaf / "cgroup.controllers") or "").split()
        info["leaf_controllers"] = leaf_ctrls
        leaf_domain = _read_cgroup_text(probe_leaf / "cgroup.type") == "domain"
        info["pids_delegated"] = leaf_domain and "pids" in leaf_ctrls and (probe_leaf / "pids.max").exists()
        info["memory_delegated"] = (
            leaf_domain and "memory" in leaf_ctrls and (probe_leaf / "memory.max").exists()
        )
        info["cpuset_delegated"] = (
            leaf_domain and "cpuset" in leaf_ctrls and (probe_leaf / "cpuset.cpus").exists()
        )
    except OSError as exc:
        info["undelegated_reason"] = f"cannot create probe leaf under {parent_path}: {exc}"
    finally:
        if probe_leaf.exists():
            try:
                probe_leaf.rmdir()
            except OSError:
                pass

    missing = [
        name
        for name, ok in (
            ("pids", info["pids_delegated"]),
            ("memory", info["memory_delegated"]),
            ("cpuset", info["cpuset_delegated"]),
        )
        if not ok
    ]
    if missing and not info["undelegated_reason"]:
        n_procs = info["parent_internal_procs_count"] or 0
        if n_procs > 0:
            info["undelegated_reason"] = (
                f"controllers {missing} are listed in {parent_path}/cgroup.controllers but absent "
                f"from cgroup.subtree_control; parent holds {n_procs} internal process(es) and "
                f"sibling cgroup(s) {info['sibling_cgroups']}, so domain delegation requires an "
                f"empty delegated domain parent (e.g. CODEEXEC_CGROUP_PARENT)"
            )
        else:
            info["undelegated_reason"] = (
                f"controllers {missing} absent from {parent_path}/cgroup.subtree_control"
            )
    return info


def probe_host_isolation_capabilities(
    *,
    bwrap_exe: str = "/usr/bin/bwrap",
    cgroup_parent: str | None = None,
) -> dict[str, Any]:
    """Return a structured, honest capability snapshot for the current host kernel."""
    bwrap_info = probe_bubblewrap_usable(bwrap_exe)
    cgroup_info = probe_cgroup_v2(cgroup_parent)
    landlock_abi = probe_landlock_abi()
    arch = platform.machine()
    seccomp_avail = False
    try:
        libc = _get_libc()
        mode = int(libc.prctl(PR_GET_SECCOMP, 0, 0, 0, 0))
        seccomp_avail = mode in (0, 2) and arch == "x86_64"
    except OSError:
        seccomp_avail = False

    affinity = os.sched_getaffinity(0)
    eval_quadrant = parse_cpuset(DEFAULT_EVAL_QUADRANT_CPUSET)
    if bwrap_info["usable"]:
        recommended = "bubblewrap"
    elif landlock_abi >= 1 and seccomp_avail:
        recommended = "landlock_seccomp"
    else:
        recommended = "unavailable"

    return {
        "kernel_release": platform.release(),
        "arch": arch,
        "uid": os.getuid(),
        "cgroup_v2": cgroup_info,
        "bubblewrap": bwrap_info,
        "landlock": {
            "available": landlock_abi >= 1,
            "abi_version": landlock_abi,
            "tcp_net_deny_supported": landlock_abi >= 4,
        },
        "seccomp_bpf": {
            "available": seccomp_avail,
            "arch": arch,
            "denied_syscalls": sorted(SECCOMP_DENIED_SYSCALLS_X86_64),
        },
        "sched_affinity": {
            "available": True,
            "cpu_count": len(affinity),
            "cpus_compact": format_cpuset(affinity),
            "eval_quadrant_112_119_available": eval_quadrant.issubset(affinity),
        },
        "recommended_backend": recommended,
    }
