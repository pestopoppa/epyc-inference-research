#!/usr/bin/env python3
"""The GPU claim. Acquired, held, re-verified, released.

Invariant 5: a claim is ACQUIRED, never observed. The flock is the fact; looking at
`rocm-smi` and concluding the device is free is a TOCTOU race with whoever is about
to take it.

Re-verification at window CLOSE is not ceremony. `P-AK-SEARCH-1` precondition 1
requires the claim to be still held, by the same holder, at close as well as open --
a measurement taken across a lost claim is a measurement of a contended device.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Iterator, Mapping

DEFAULT_DEVICE_LOCK = Path("/mnt/raid0/llm/tmp/gpu_device.mi210_0.lock")
DEVICE_LOCK_ENV = "AUTOKERNEL_GPU_DEVICE_LOCK"
DEVICE_LOCK = Path(os.environ.get(DEVICE_LOCK_ENV) or DEFAULT_DEVICE_LOCK)
DEVICE_ID = "mi210_0"


#: AKU-21: the CPU arm's region-lock role (the orchestrator's `bench`); a build holds `build`.
CPU_ARM_ROLE = "bench"


class ClaimRefused(RuntimeError):
    """The device is held by someone else, or the claim did not survive the window."""


ORCHESTRATOR_REPO_ENV = "EPYC_ORCHESTRATOR_REPO"
_LOCK_OWNER = Path("src") / "runtime" / "cpu_region_lock.py"


def _owns_cpu_lock(candidate: Path) -> bool:
    try:
        return (candidate / _LOCK_OWNER).is_file()
    except OSError:
        return False


def _root_repo_candidates(configured: Path) -> list[Path]:
    candidates = [configured, configured / "repos" / "epyc-orchestrator"]
    git_marker = configured / ".git"
    try:
        if git_marker.is_file():
            prefix, separator, value = git_marker.read_text(encoding="utf-8").strip().partition(":")
            if prefix == "gitdir" and separator:
                git_dir = Path(value.strip())
                if not git_dir.is_absolute():
                    git_dir = configured / git_dir
                common_dir = (git_dir / "commondir").read_text(encoding="utf-8").strip()
                common_git = Path(common_dir)
                if not common_git.is_absolute():
                    common_git = git_dir / common_git
                candidates.append(common_git.resolve().parent / "repos" / "epyc-orchestrator")
    except OSError:
        pass
    return candidates


def resolve_orchestrator_root(environ: Mapping[str, str] | None = None,
                              search_path: list[str] | None = None) -> Path:
    """The orchestrator checkout that owns the CPU-region lock, or ClaimRefused.

    Order: an explicit ``EPYC_ORCHESTRATOR_REPO`` (refused if set but not an owner --
    an explicit name is never silently replaced); then ``EPYC_ROOT_REPO`` and its
    ``repos/epyc-orchestrator`` / worktree-commondir layout; then any entry already
    on ``sys.path`` (``PYTHONPATH``) that contains ``src/runtime/cpu_region_lock.py``.
    The last case covers a ROOT that is a read-only hub view with no ``repos/``
    symlinks (C10 floor, 2026-11-10: FAIL_WINDOW at claim time).  Nothing resolving
    still refuses.
    """
    env = os.environ if environ is None else environ
    explicit = env.get(ORCHESTRATOR_REPO_ENV)
    if explicit:
        candidate = Path(explicit).resolve()
        if _owns_cpu_lock(candidate):
            return candidate
        raise ClaimRefused(
            f"{ORCHESTRATOR_REPO_ENV}={candidate} has no {_LOCK_OWNER}; "
            "it does not name the orchestrator CPU-lock owner")
    configured = Path(env.get("EPYC_ROOT_REPO", "/workspace")).resolve()
    for candidate in _root_repo_candidates(configured):
        if _owns_cpu_lock(candidate):
            return candidate
    for entry in (sys.path if search_path is None else search_path):
        candidate = Path(entry or ".").resolve()
        if _owns_cpu_lock(candidate):
            return candidate
    raise ClaimRefused(
        f"EPYC_ROOT_REPO={configured} does not resolve the orchestrator CPU-lock owner "
        f"(no {ORCHESTRATOR_REPO_ENV}, and no sys.path/PYTHONPATH entry holds {_LOCK_OWNER})")


def _ensure_orchestrator_importable() -> None:
    """Put the configured CPU-lock owner on the import path (see resolve_orchestrator_root).

    Root lane worktrees do not contain the untracked ``repos`` symlinks from the
    shared checkout.  Their Git common directory still identifies that checkout,
    so a child launched from the research repository can resolve the same owner
    without requiring operator-supplied ``PYTHONPATH`` glue.
    """
    path = str(resolve_orchestrator_root())
    if path not in sys.path:
        sys.path.insert(0, path)


def _process_start_ticks(pid: int) -> int | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return int(stat[stat.rfind(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _ancestor_pids(pid: int) -> list[int]:
    """This process's ancestors, nearest first (bounded; read-only /proc walk)."""
    chain = []
    current = pid
    for _ in range(64):
        try:
            stat = Path(f"/proc/{current}/stat").read_text()
            parent = int(stat[stat.rfind(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            break
        if parent <= 0 or parent in chain:
            break
        chain.append(parent)
        current = parent
    return chain


def observe_gpu_quiet(lock_path: Path, *, proc_locks: Path = Path("/proc/locks")) -> dict:
    """Read-only observation of who owns the host-wide gpu-quiet flock right now.

    A GPU run with no CPU region claim (`--gpu-cpu-region-claim off`) runs under a
    gpu-quiet EXCLUSIVE hold taken by its launcher (`region-lock run --gpu-quiet
    exclusive -- serial_run ...`), so the owner is an ANCESTOR of this process, not
    this process. Every CPU-lane measurement takes gpu-quiet SHARED with its regions,
    so an exclusive hold spanning the device interval is the GPU-only run's host
    resource receipt. This never acquires anything: it records the kernel's lock
    rows (waiters excluded), each owner's mode, start ticks and relation to us.
    """
    pid = os.getpid()
    result = {"path": str(lock_path), "device": None, "inode": None,
              "path_unchanged": False, "owners": [], "error": None}
    try:
        before = Path(lock_path).stat()
        with Path(proc_locks).open("r", encoding="utf-8") as stream:
            raw = stream.read((1 << 20) + 1)
        if len(raw) > 1 << 20:
            raise ClaimRefused("kernel lock observation exceeded byte bound")
        ancestors = _ancestor_pids(pid)
        for line in raw.splitlines():
            fields = line.split()
            if "->" in fields or len(fields) < 6 or fields[1] != "FLOCK":
                continue
            try:
                same = int(fields[5].rsplit(":", 1)[-1]) == before.st_ino
                owner = int(fields[4])
            except ValueError:
                continue
            if not same:
                continue
            result["owners"].append({
                "pid": owner, "start_ticks": _process_start_ticks(owner),
                "mode": "exclusive" if fields[3] == "WRITE" else "shared",
                "relation": ("self" if owner == pid else
                             "ancestor" if owner in ancestors else "other"),
                "kernel_row": " ".join(fields)})
        after = Path(lock_path).stat()
        result.update(device=before.st_dev, inode=before.st_ino,
                      path_unchanged=(after.st_dev, after.st_ino)
                      == (before.st_dev, before.st_ino))
    except (OSError, ValueError, ClaimRefused) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def gpu_quiet_exclusive_holder(observation: dict) -> dict | None:
    """The single exclusive owner (self or ancestor) of one observation, else None."""
    owners = observation.get("owners")
    if observation.get("error") is not None or observation.get("path_unchanged") is not True \
            or not isinstance(owners, list) or len(owners) != 1:
        return None
    owner = owners[0]
    if owner.get("mode") != "exclusive" or owner.get("relation") not in {"self", "ancestor"} \
            or type(owner.get("start_ticks")) is not int:
        return None
    return owner


class HeldCpuClaim(dict):
    """The existing acquired context, with read-only open/close observations.

    Dictionary serialization remains the old receipt. This live object only observes
    locks its owning context already acquired; it cannot acquire, restore or transfer
    ownership and is inactive after that context exits. A CPU context's yield lease
    (`CpuClaimLease`, `yield_lease`) is owned by `hold_cpu`, not by this receipt.
    """

    def __init__(self, receipt, lock_paths, *, region_fraction=0.0, affinity=(),
                 gpu_quiet_path=None, ownership_generation=1, lock_owner_pid=None):
        if type(ownership_generation) is not int or ownership_generation < 1:
            raise ClaimRefused("original ownership generation must be positive")
        super().__init__(receipt)
        self._receipt = dict(receipt)
        self._owner_pid = os.getpid()
        #: The pid the kernel lists for the flock in /proc/locks. Normally this
        #: process; a run.py child re-entering its serial_run parent's window-scoped
        #: device hold (`WindowDeviceHold`, inherited fd) shares the parent's open file
        #: description, and the kernel keeps naming the parent as the lock's taker.
        self._lock_owner_pid = os.getpid() if lock_owner_pid is None else int(lock_owner_pid)
        self._lock_paths = tuple(Path(path) for path in lock_paths)
        self._active = True
        self._started_at = time.monotonic()
        self._ended_at = None
        self._released = False
        self._closed = None
        self._region_fraction = region_fraction
        self._affinity = tuple(affinity)
        self._ownership_generation = ownership_generation
        # These are the first acquisition/allocation of THIS direct context, not
        # controller generations. Nothing can reconstruct a live context from it.
        self._domain = {"kind": "direct_loop", "clock": "monotonic",
                        "pid": self._owner_pid, "boot_id": None,
                        "process_start_ticks": None, "error": None}
        try:
            self._domain["boot_id"] = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            process = Path(f"/proc/{self._owner_pid}/stat").read_text()
            self._domain["process_start_ticks"] = int(process[process.rfind(")") + 2:].split()[19])
        except (OSError, ValueError, IndexError) as exc:
            self._domain["error"] = f"{type(exc).__name__}: {exc}"
        self._opened = self.observe()
        # GPU-only run (no CPU region): the launcher's gpu-quiet EXCLUSIVE hold is
        # observed beside the device flock at open and close (`observe_gpu_quiet`).
        self._gpu_quiet_path = None if gpu_quiet_path is None else Path(gpu_quiet_path)
        self._gpu_quiet = ({"open": observe_gpu_quiet(self._gpu_quiet_path), "close": None}
                           if self._gpu_quiet_path is not None else None)
        self._context_id = hashlib.sha256(json.dumps(
            {"domain": self._domain, "started_at": self._started_at,
             "locks": self._opened["locks"]}, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    def observe(self):
        started = time.monotonic()
        result = {"observed_at": time.time(), "started_monotonic_s": started,
                  "owner_pid": self._owner_pid, "locks": [], "error": None,
                  "status": "unavailable"}
        try:
            if not self._active or os.getpid() != self._owner_pid:
                raise ClaimRefused("original CPU claim context is no longer active here")
            before = [path.stat() for path in self._lock_paths]
            with Path("/proc/locks").open("r", encoding="utf-8") as stream:
                raw = stream.read((1 << 20) + 1)
            if len(raw) > 1 << 20:
                raise ClaimRefused("kernel lock observation exceeded byte bound")
            lines = [line.split() for line in raw.splitlines()]
            for path, identity in zip(self._lock_paths, before):
                owners = []
                for fields in lines:
                    if len(fields) < 8 or fields[1:4] != ["FLOCK", "ADVISORY", "WRITE"]:
                        continue
                    device = fields[5].split(":")
                    if len(device) != 3:
                        continue
                    if (int(device[0], 16), int(device[1], 16), int(device[2])) == (
                            os.major(identity.st_dev), os.minor(identity.st_dev), identity.st_ino):
                        owners.append({"pid": int(fields[4]), "kernel_row": " ".join(fields)})
                after = path.stat()
                unchanged = (after.st_dev, after.st_ino) == (identity.st_dev, identity.st_ino)
                result["locks"].append({"path": str(path), "device": identity.st_dev,
                    "inode": identity.st_ino, "path_unchanged": unchanged, "owners": owners,
                    "same_holder": unchanged and [row["pid"] for row in owners] == [
                        self._lock_owner_pid]})
            result["status"] = ("held" if result["locks"] and all(
                row["same_holder"] for row in result["locks"]) else "lost")
        except (OSError, ValueError, ClaimRefused) as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["ended_monotonic_s"] = time.monotonic()
        return result

    def gpu_quiet_open(self):
        """The open gpu-quiet observation, or None when this context does not carry one."""
        return None if self._gpu_quiet is None else self._gpu_quiet["open"]

    def _closing(self):
        self._closed = self.observe()
        if self._gpu_quiet is not None:
            self._gpu_quiet["close"] = observe_gpu_quiet(self._gpu_quiet_path)
        self._active = False

    def _close_observation_failed(self, error):
        self._active = False
        self._closed = {"status": "unavailable", "locks": [], "owner_pid": self._owner_pid,
                        "error": f"{type(error).__name__}: {error}"}
        if self._gpu_quiet is not None and self._gpu_quiet["close"] is None:
            self._gpu_quiet["close"] = {"path": str(self._gpu_quiet_path), "device": None,
                "inode": None, "path_unchanged": False, "owners": [],
                "error": f"{type(error).__name__}: {error}"}

    def _released_now(self):
        self._ended_at = time.monotonic()
        self._released = True

    def retained_interval(self):
        """Closed original owner facts only; not execution permission or a replay grant."""
        if not self._released or self._ended_at is None or self._closed is None:
            raise ClaimRefused("original claim has not completed its owning release")
        locks = self._opened["locks"]
        quiet = ({} if self._gpu_quiet is None
                 else {"gpu_quiet": {"open": self._gpu_quiet["open"],
                                     "close": self._gpu_quiet["close"]}})
        return {**quiet, "context_id": self._context_id, "domain": dict(self._domain),
                "ownership_generation": self._ownership_generation, "allocation_generation": 1,
                "started_at": self._started_at, "ended_at": self._ended_at,
                "device_id": self._receipt["device_id"],
                "physical_claim_ids": [
                    f"{self._domain['boot_id']}:flock:{row['device']}:{row['inode']}"
                    for row in locks],
                "physical_region_fraction": self._region_fraction,
                "gpu_device_ids": ([] if self._receipt["device_id"] in {"cpu", "gpu_quiet"}
                                   else [self._receipt["device_id"]]),
                "memory_reservation_bytes": 0, "affinity_cores": list(self._affinity),
                "open": self._opened, "close": self._closed, "released": True}


def publish_intervals(store, selection, contexts, *, target, phases=None, cpu_segments=False):
    """Retain original component intervals; the scheduler owns their partition.

    A GPU run's CPU prefix and suffix must not be flattened into its GPU interval.
    This writer neither allocates resources nor mints a scheduler selection.
    """
    from .measurement_capture import ArtifactStore
    from .scheduling import Selection
    if type(store) is not ArtifactStore or type(selection) is not Selection:
        raise ClaimRefused("original artifact store and selected accounting identity are required")
    if not 1 <= len(contexts) <= 2 or any(type(row) is not HeldCpuClaim for row in contexts):
        raise ClaimRefused("original CPU/GPU owning contexts are required")
    if cpu_segments and phases is not None:
        raise ClaimRefused("CPU native segments and GPU local phases cannot share a bundle")
    if cpu_segments:
        if len(contexts) != 1 or contexts[0].get("device_id") != "cpu":
            raise ClaimRefused("CPU segments require one original CPU owning context")
        lease = yield_lease(contexts[0])
        if lease is None:
            raise ClaimRefused("original CPU context has no native segment capture")
        components = lease.retained_components()
    else:
        components = [row.retained_interval() for row in contexts]
    if len({row["context_id"] for row in components}) != len(components):
        raise ClaimRefused("duplicate original held context")
    body = {"schema": ("epyc.autokernel.direct_held_intervals.v2" if cpu_segments
                       else "epyc.autokernel.direct_held_intervals.v1"),
            "selection": selection.to_dict(), "selection_digest": selection.digest,
            "target": target, "components": components}
    if phases is not None:
        body.update(schema="epyc.autokernel.direct_held_intervals.v2",
                    phases=list(phases))
    if cpu_segments:
        scope = contexts[0]
        body["phases"] = []
        body["stage_elapsed"] = {"context_id": scope._context_id,
            "domain": dict(scope._domain), "started_at": scope._started_at,
            "ended_at": scope._ended_at, "completed": scope._released}
    return store.write("direct-held-intervals", body)


#: G1 F4: a serial_run parent holding the device flock for a whole granted window
#: passes the open lock fd to its GPU run.py children (`pass_fds`) and names it here.
#: The value is ``<fd>:<st_dev>:<st_ino>:<parent pid>``; a child re-enters the
#: parent's hold on that SAME open file description instead of opening its own (which
#: would conflict with the parent: flock excludes distinct open file descriptions).
INHERITED_DEVICE_LOCK_ENV = "AUTOKERNEL_GPU_DEVICE_LOCK_INHERITED"


def device_claim_refusal(lock_path: Path | None = None, *, device_id: str = DEVICE_ID) -> str | None:
    """Would `hold()` refuse because this process tree itself holds the device flock?

    A launcher that takes the flock and runs us without the inherited-hold env blocks
    its own child: `hold()` opens a new file description, which conflicts. A holder
    OUTSIDE this tree is transient contention, not a defect of this start, so it is not
    a refusal. The probe opens a fresh description (never an inherited fd, where flock
    would convert the holder's own lock), creates nothing, and closes at once; SHARED
    cannot displace an exclusive holder.
    """
    lock_path = DEVICE_LOCK if lock_path is None else Path(lock_path)
    if _inherited_device_fd(lock_path) is not None:
        return None
    if _ancestor_device_holder(lock_path) is not None:
        try:
            sidecar = os.open(_ancestor_sidecar(lock_path), os.O_RDONLY | os.O_CLOEXEC)
        except OSError:
            return None  # absent: no sibling has entered
        try:
            fcntl.flock(sidecar, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return None
        except OSError:
            return (f"{device_id}: another loop already runs under this keeper's hold "
                    f"on {lock_path}; the live claim would refuse")
        finally:
            os.close(sidecar)
    try:
        probe = os.open(lock_path, os.O_RDONLY | os.O_CLOEXEC)
    except OSError:
        return None  # absent: nothing holds it, and hold() would create it
    try:
        fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return None
    except OSError:
        pass
    finally:
        os.close(probe)  # also drops the probe's lock
    target = os.stat(lock_path)
    for pid in [os.getpid(), *_ancestor_pids(os.getpid())]:
        try:
            for entry in os.scandir(f"/proc/{pid}/fd"):
                held = os.stat(entry.path)
                if (held.st_dev, held.st_ino) == (target.st_dev, target.st_ino):
                    return (f"{device_id} flock {lock_path} is held by this process tree "
                            f"(pid {pid}); the live claim would refuse -- start the loop "
                            "without the launcher's hold or pass it via the inherited-hold env")
        except OSError:
            continue
    return None


def _inherited_device_fd(lock_path: Path) -> tuple[int, int] | None:
    """(fd, parent pid) when this process inherited its parent's window-scoped hold on
    `lock_path`, else None. Every mismatch (no env, closed fd, another inode) is None,
    so the caller falls back to its own non-blocking acquisition -- which refuses while
    the parent holds the lock: fail closed, never a second holder."""
    raw = os.environ.get(INHERITED_DEVICE_LOCK_ENV, "")
    try:
        fd_s, dev_s, ino_s, pid_s = raw.split(":")
        fd, dev, ino, pid = int(fd_s), int(dev_s), int(ino_s), int(pid_s)
        held = os.fstat(fd)
        on_disk = os.stat(lock_path)
    except (ValueError, OSError):
        return None
    if (held.st_dev, held.st_ino) != (dev, ino) or (on_disk.st_dev, on_disk.st_ino) != (dev, ino):
        return None
    return fd, pid


def _fd_holds_exclusive_flock(pid: int, fd: str, st: os.stat_result) -> bool:
    """Does THIS open file description hold the exclusive flock on `st`'s inode?

    `/proc/<pid>/fdinfo/<fd>` lists only locks owned by that description. /proc/locks
    cannot answer this for a shell launcher: it names the short-lived `flock` helper
    that took the lock, not the shell that keeps the descriptor open."""
    try:
        text = Path(f"/proc/{pid}/fdinfo/{fd}").read_text()
    except OSError:
        return False
    device = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    for line in text.splitlines():
        fields = line.split()
        if (fields[:1] == ["lock:"] and len(fields) >= 7
                and fields[2:5] == ["FLOCK", "ADVISORY", "WRITE"] and fields[6] == device):
            return True
    return False


def _ancestor_device_holder(lock_path: Path) -> tuple[int, int] | None:
    """(pid, start ticks) of the keeper ancestor holding `lock_path`, else None.

    A keeper job's launcher takes the flock and closes the fd for the job (`9>&-`), so
    there is no descriptor to inherit. Accepted only inside a keeper GPU job, and only
    when a same-uid ancestor's own description holds the exclusive lock; an unrelated
    holder is never an ancestor, so it still refuses."""
    if os.environ.get("FILLER_NEEDGPU") != "1" or not os.environ.get("FILLER_ID"):
        return None
    try:
        target = os.stat(lock_path)
    except OSError:
        return None
    for pid in _ancestor_pids(os.getpid()):
        if pid <= 1:
            continue
        try:
            if os.stat(f"/proc/{pid}").st_uid != os.getuid():
                continue
            for entry in os.scandir(f"/proc/{pid}/fd"):
                held = os.stat(entry.path)
                if ((held.st_dev, held.st_ino) == (target.st_dev, target.st_ino)
                        and _fd_holds_exclusive_flock(pid, entry.name, target)):
                    start = _process_start_ticks(pid)
                    return None if start is None else (pid, start)
        except OSError:
            continue
    return None


def _ancestor_sidecar(lock_path: Path) -> Path:
    return Path(f"{lock_path}.keeper-child")


def _kernel_flock_pid(lock_path: Path) -> int:
    """The single pid /proc/locks lists as the exclusive flock's taker, or refuse."""
    st = os.stat(lock_path)
    device = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    rows = [line.split() for line in Path("/proc/locks").read_text().splitlines()]
    pids = [int(row[4]) for row in rows if len(row) >= 8
            and row[1:4] == ["FLOCK", "ADVISORY", "WRITE"] and row[5] == device]
    if len(pids) != 1:
        raise ClaimRefused(f"{lock_path}: expected one kernel flock row, found {len(pids)}")
    return pids[0]


@contextmanager
def _hold_ancestor(holder: tuple[int, int], lock_path: Path, device_id: str,
                   verify, gpu_quiet_path=None) -> Iterator[dict]:
    """Run under a keeper ancestor's device hold. A sidecar flock keeps two loops of
    the same job exclusive; the ancestor's hold is re-proved when the claim closes."""
    sidecar = _ancestor_sidecar(lock_path).open("a")
    try:
        try:
            fcntl.flock(sidecar, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ClaimRefused(f"{device_id}: another loop already runs under this "
                               f"keeper's hold on {lock_path}") from exc
        if verify is not None:
            verify()
        receipt = HeldCpuClaim({"device_id": device_id, "lock_path": str(lock_path),
                                "pid": os.getpid(), "window_hold_pid": holder[0]},
                               [lock_path], lock_owner_pid=_kernel_flock_pid(lock_path),
                               gpu_quiet_path=gpu_quiet_path)
        try:
            yield receipt
        finally:
            if _ancestor_device_holder(lock_path) != holder:
                raise ClaimRefused(
                    f"{device_id} claim did not survive the measurement window; "
                    f"results taken under it cannot be trusted")
            try:
                receipt._closing()
            except Exception as error:
                receipt._close_observation_failed(error)
            receipt._released_now()
    finally:
        sidecar.close()


@contextmanager
def _hold_inherited(fd: int, parent_pid: int, lock_path: Path, device_id: str,
                    verify, gpu_quiet_path=None) -> Iterator[dict]:
    """Re-enter the parent's window-scoped hold on an inherited fd.

    `flock(LOCK_EX|LOCK_NB)` on the inherited descriptor is atomic: on the parent's
    open file description it succeeds because that description already holds the lock;
    on anything else it either takes the lock or refuses. It is NEVER unlocked here:
    `LOCK_UN` on a shared description would drop the parent's hold for the whole
    window, which is exactly the between-batches gap F4 closes."""
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        raise ClaimRefused(f"{device_id}: the inherited window hold is not held "
                           f"({lock_path}); refusing") from exc
    if verify is not None:
        verify()
    receipt = None
    try:
        receipt = HeldCpuClaim({"device_id": device_id, "lock_path": str(lock_path),
                               "pid": os.getpid(), "window_hold_pid": parent_pid},
                               [lock_path], lock_owner_pid=parent_pid,
                               gpu_quiet_path=gpu_quiet_path)
        yield receipt
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ClaimRefused(
                f"{device_id} claim did not survive the measurement window; "
                f"results taken under it cannot be trusted")
        if receipt is not None:
            try:
                receipt._closing()
            except Exception as error:
                receipt._close_observation_failed(error)
            receipt._released_now()


@contextmanager
def hold(lock_path: Path | None = None, *, device_id: str = DEVICE_ID,
         gpu_quiet_path: Path | None = None, verify=None) -> Iterator[dict]:
    """Hold an exclusive claim for the whole window, or refuse.

    Non-blocking on purpose: a loop that waits on a lock behind an unknown holder is
    a loop that looks alive while doing nothing. Refusing tells the operator the
    device is busy, which is a fact worth surfacing.

    `gpu_quiet_path` (GPU-only runs, `--gpu-cpu-region-claim off`): also observe the
    launcher's gpu-quiet EXCLUSIVE hold at open and close; it is retained as the
    host-side resource receipt of a run that holds no CPU region.

    `verify()` runs once the flock is HELD and before anything uses the device; if it
    raises, the lock is released and the error propagates. G1 passes the window check
    here, so "lock taken, then window confirmed" is the order -- the executor cannot
    have handed the device back between a check and the acquisition (F4 TOCTOU).

    Under a serial_run parent's window-scoped hold (`INHERITED_DEVICE_LOCK_ENV`) the
    claim re-enters the parent's hold instead of acquiring its own.
    """
    lock_path = DEVICE_LOCK if lock_path is None else lock_path
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    inherited = _inherited_device_fd(lock_path)
    if inherited is not None:
        with _hold_inherited(inherited[0], inherited[1], lock_path, device_id,
                             verify, gpu_quiet_path) as receipt:
            yield receipt
        return
    holder = _ancestor_device_holder(lock_path)
    if holder is not None:
        with _hold_ancestor(holder, lock_path, device_id, verify, gpu_quiet_path) as receipt:
            yield receipt
        return
    handle = lock_path.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise ClaimRefused(
            f"{device_id} is claimed by another holder ({lock_path}); "
            f"this loop does not queue behind an unknown holder") from exc
    if verify is not None:
        try:
            verify()
        except BaseException:
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()
            raise

    receipt = None
    try:
        receipt = HeldCpuClaim({"device_id": device_id, "lock_path": str(lock_path),
                               "pid": os.getpid()}, [lock_path],
                               gpu_quiet_path=gpu_quiet_path)
        yield receipt
    finally:
        try:
            # Re-verify before releasing: if this raises, the claim did not survive
            # the window and every measurement inside it is suspect.
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            raise ClaimRefused(
                f"{device_id} claim did not survive the measurement window; "
                f"results taken under it cannot be trusted")
        try:
            if receipt is not None:
                try:
                    receipt._closing()
                except Exception as error:
                    receipt._close_observation_failed(error)
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()
            if receipt is not None:
                receipt._released_now()


def _gpu_quiet_module():
    """The orchestrator's gpu-quiet owner (`src/runtime/gpu_quiet_lock.py`), or refuse."""
    _ensure_orchestrator_importable()
    try:
        import importlib
        gpu_quiet_lock = importlib.import_module("src.runtime.gpu_quiet_lock")
    except ImportError as exc:
        raise ClaimRefused(
            "the resolved orchestrator checkout has no gpu-quiet lock "
            "(src/runtime/gpu_quiet_lock.py); update it, or pass "
            "--cpu-measurement-gpu-quiet off only with the operator's leave") from exc
    return gpu_quiet_lock


@contextmanager
def hold_cpu(cpu_list: str, *, gpu_quiet: bool = False, role: str = CPU_ARM_ROLE,
             capture_segments=False, on_acquired=None) -> Iterator[dict]:
    """Use the installed orchestrator's physical region owner, never a new flock.

    `gpu_quiet=True` (a CPU MEASUREMENT run under `--cpu-measurement-gpu-quiet lock`)
    also holds the orchestrator's host-wide gpu-quiet lock SHARED, acquired BEFORE the
    regions and released after them, by the orchestrator's own combined owner
    (`gpu_quiet_then_regions`: it backs off gpu-quiet while the regions are busy). The
    yield lease releases and re-acquires both together, so a GPU bench holding
    gpu-quiet EXCLUSIVE fits into this run's actor phases and never into its tails.
    A GPU run's own host-CPU claim passes False: its measurements take gpu-quiet
    EXCLUSIVE (`hold_gpu_quiet_measurement`), which a shared hold of its own would
    self-deadlock (flock conflicts between open file descriptions of one process).
    """
    os.environ.setdefault("ORCHESTRATOR_CROSS_ROLE_DISJOINT_PLACEMENT", "1")
    if os.environ["ORCHESTRATOR_CROSS_ROLE_DISJOINT_PLACEMENT"].lower() not in {
            "1", "true", "yes", "on"}:
        raise ClaimRefused("CPU run requires the existing cross-role region mutex")
    _ensure_orchestrator_importable()
    from src.runtime.cpu_region_lock import cpu_region_lock, global_region_lock_path
    from src.runtime.instance_topology import ATOMIC_REGIONS, cpu_list_to_regions
    from src.runtime.region_lock_cli import _preflight

    reason = _preflight(strict=True)
    if reason:
        raise ClaimRefused(reason)
    regions = (cpu_list_to_regions(cpu_list, smt_siblings="fold") if role == "build"
               else cpu_list_to_regions(cpu_list))
    if not regions:
        raise ClaimRefused("CPU affinity maps to no physical regions")
    quiet = _gpu_quiet_module() if gpu_quiet else None

    def provider(timeout_s, cancel_check=None):
        """The owner context: the regions, preceded by gpu-quiet SHARED when asked."""
        if quiet is None:
            return cpu_region_lock(role, regions, timeout_s=timeout_s,
                                   cancel_check=cancel_check,
                                   request_tag="autokernel-experimental-serving")
        return _regions_of(quiet.gpu_quiet_then_regions(
            role, regions, gpu_quiet=quiet.GPU_QUIET_SHARED, timeout_s=timeout_s,
            cancel_check=cancel_check, request_tag="autokernel-experimental-serving",
            # A five-second region attempt exhausts the lease's five-second
            # budget before the provider's quiet-free backoff. Short attempts
            # let that original provider release quiet between occupied-region
            # retries, without changing the quiet hold of an acquired CPU tail.
            region_attempt_s=0.25))

    receipt = None
    lease = None
    with ExitStack() as release:
        owner = provider(1.0)
        held = owner.__enter__()
        # The provider context currently holding the regions. Only a yield lease
        # (`CpuClaimLease`, opt-in by the loop's CPU window) ever empties or
        # refills it; without one this is the original owner until close.
        slot = [owner]

        def close_original(*error):
            try:
                if receipt is not None:
                    if slot[0] is None and lease is not None and not capture_segments:
                        # V1 only: yielded at close: take the same regions back so the close
                        # observation is a real one. A failure leaves it "lost".
                        try:
                            lease.reacquire(reason="close")
                        except Exception as reacquire_error:
                            print(f"cpu claim close could not reacquire: {reacquire_error}",
                                  file=sys.stderr)
                    try:
                        receipt._closing()
                    except Exception as observation_error:
                        receipt._close_observation_failed(observation_error)
            finally:
                current = slot[0]
                slot[0] = None
                if lease is not None:
                    result = lease.close_owner(current, error)
                else:
                    result = current.__exit__(*error) if current is not None else False
            # Reached only after the original provider's exit returned. An
            # uncertain release never produces completed interval evidence.
            if receipt is not None:
                receipt._released_now()
            return result

        release.push(close_original)
        if on_acquired is not None:
            on_acquired()  # The original native provider entered; not a cost receipt.
        if set(held) != set(regions):
            raise ClaimRefused("CPU owner did not acquire the requested physical regions")
        body = {"device_id": "cpu", "cpu_list": cpu_list, "regions": sorted(held),
                "lock_paths": {key: str(value) for key, value in held.items()},
                "pid": os.getpid()}
        if quiet is not None:
            # Only when taken: a receipt without gpu-quiet stays byte-identical. The
            # shared flock is not in the observed lock paths -- `observe` proves
            # sole WRITE ownership, and a shared lock has co-owners by design.
            body["gpu_quiet"] = {"mode": quiet.GPU_QUIET_SHARED,
                                 "lock_path": str(quiet.gpu_quiet_lock_path())}
        receipt = HeldCpuClaim(body,
               [*held.values(), *(global_region_lock_path(region) for region in sorted(held))],
               region_fraction=len(regions) / len(ATOMIC_REGIONS),
               affinity=tuple(str(cpu) for cpu in sorted(_cpu_numbers(cpu_list))))
        def capture(owned, generation):
            # This callback runs only after this context's native provider has
            # acquired the same enrolled resources; it never acquires from a receipt.
            body = dict(receipt, regions=sorted(owned),
                        lock_paths={key: str(value) for key, value in owned.items()})
            return HeldCpuClaim(body,
                [*owned.values(), *(global_region_lock_path(region) for region in sorted(owned))],
                region_fraction=len(regions) / len(ATOMIC_REGIONS),
                affinity=tuple(str(cpu) for cpu in sorted(_cpu_numbers(cpu_list))),
                ownership_generation=generation)

        lease = CpuClaimLease(
            receipt, slot, regions=regions,
            acquire=provider,
            preflight=lambda: _preflight(strict=True),
            capture=capture if capture_segments else None)
        receipt._yield_lease = lease
        lease.begin_capture(held, 1)
        yield receipt


@contextmanager
def _regions_of(combined):
    """Present the combined gpu-quiet+regions grant as the plain `{region: Path}` the
    region owner yields, so the receipt and the lease compare the same lock files."""
    with combined as grant:
        yield grant["regions"]


#: The role a GPU measurement holds gpu-quiet EXCLUSIVE under (operator 2026-10-04:
#: GPU benches and CPU measurements never overlap). GPU host threads run on 184-191
#: and a pinned GPU bench raised a CPU A/A floor 0.80% -> 7.22%, 9x (INF-70,
#: 2026-09-08). The lock is host-wide and region-free: it replaces the q3 region claim
#: GPU measurements used to take, which also 503'd every serving role placed on q3.
#: Measurement-only: production :8083 serving and orchestrator per-call claims never
#: take it.
GPU_QUIET_ROLE = "autokernel-gpu-measurement"


def gpu_quiet_preflight() -> Path:
    """Everything `hold_gpu_quiet_measurement` needs short of the lock: the orchestrator
    importable with its gpu-quiet owner. Raises ClaimRefused so a GPU run refuses at
    STARTUP, not at its first measurement after a build. Returns the lock path."""
    return _gpu_quiet_module().gpu_quiet_lock_path()


@contextmanager
def hold_gpu_quiet_measurement(timeout_s: float = 1.0, *, retain: bool = False,
                               on_acquired=None) -> Iterator[dict]:
    """Hold gpu-quiet EXCLUSIVE through the orchestrator's owner for ONE GPU measurement.

    Raises the provider's `CpuRegionLockTimeout` while a CPU measurement holds it
    shared (`region_lock_busy` recognises it); the caller waits and retries between
    attempts, never pre-empting the holder. Takes no CPU region.
    """
    quiet = _gpu_quiet_module()
    with ExitStack() as release:
        record = release.enter_context(quiet.gpu_quiet_lock(
            quiet.GPU_QUIET_EXCLUSIVE, role=GPU_QUIET_ROLE, timeout_s=timeout_s,
            request_tag="autokernel-gpu-measurement"))
        if on_acquired is not None:
            on_acquired()  # Original native entry, before any receipt construction.
        body = {"device_id": "host", "purpose": "gpu_measurement_quiet",
               "gpu_quiet": quiet.GPU_QUIET_EXCLUSIVE, "lock_path": record["lock_path"],
               "pid": os.getpid()}
        if not retain:
            yield body
            return
        receipt = HeldCpuClaim(dict(body, device_id="gpu_quiet"), [record["lock_path"]])
        try:
            yield receipt
        finally:
            receipt._closing()
            release.close()
            receipt._released_now()


def region_lock_busy(error: BaseException) -> bool:
    """True when the provider refused because another holder has the regions.

    Matched by the provider's class name: the orchestrator owns
    `CpuRegionLockTimeout`, and importing it here would make this module's import
    depend on the orchestrator checkout being resolvable.
    """
    return type(error).__name__ in ("CpuRegionLockTimeout", "BuildSlotBusy")


class CpuClaimLease:
    """Yield and re-acquire the SAME physical regions under the original CPU context.

    Opt-in (the loop's `--cpu-window-yield on`); a context whose lease is never
    used behaves exactly as before. The receipt (`HeldCpuClaim`) is unchanged: it
    still cannot acquire or restore anything itself, and its open/close
    observations remain real kernel-lock observations taken while this process
    holds the regions. What a lease adds is honesty about the gaps: every
    release/re-acquire is a numbered `segments` row (`generation` counts
    acquisitions), published beside the held-claim evidence by the loop, so the
    envelope interval is never read as continuous ownership. The default v1
    settlement still charges that envelope; opt-in native v2 capture retains
    fresh original owner observations for each generation instead.

    Release is the provider's own exit (the region-lock protocol has no other
    release: closing the flock fds IS the release, exactly as `region-lock run`
    releases when its child exits). Re-acquire is a fresh provider acquisition of
    the same regions, verified to land on the same lock files and to observe as
    held by this process before it is reported held.
    """

    def __init__(self, receipt, slot, *, regions, acquire, preflight=None, capture=None,
                 clock=time.time, monotonic=time.monotonic, sleep=time.sleep):
        self._receipt = receipt
        self._slot = slot
        self._regions = frozenset(regions)
        self._acquire = acquire
        self._preflight = preflight
        self._clock, self._monotonic, self._sleep = clock, monotonic, sleep
        self._mutex = threading.RLock()
        self.generation = 1
        self._capture = capture
        self._current_capture = None
        self._closed_captures = []
        self._capture_error = None
        self.segments = [{"generation": 1, "acquired_at": clock(), "released_at": None,
                          "release_reason": None, "acquire_reason": "initial",
                          "waited_s": 0.0, "wait_exceeded_bound": False}]

    @property
    def held(self) -> bool:
        return self._slot[0] is not None

    def begin_capture(self, owned, generation):
        if self._capture is None:
            return
        try:
            if len(self._closed_captures) >= 4096:
                raise ClaimRefused("original CPU segment bound exceeded")
            self._current_capture = self._capture(owned, generation)
            if self._current_capture.observe()["status"] != "held":
                raise ClaimRefused("original CPU segment does not observe as held")
        except BaseException as exc:
            self._capture_error = f"{type(exc).__name__}: {exc}"
            raise

    def close_owner(self, owner, error=(None, None, None)):
        """Observe before the native owner's exit, complete only after it returns."""
        if owner is None:
            return False
        capture = self._current_capture
        observation_failure = None
        try:
            try:
                if capture is not None:
                    try:
                        capture._closing()
                        if capture._closed.get("status") != "held" or capture._closed.get("error"):
                            self._capture_error = "original CPU segment close observation unavailable"
                    except BaseException as exc:
                        observation_failure = exc
                        self._capture_error = f"{type(exc).__name__}: {exc}"
                        try:
                            capture._close_observation_failed(exc)
                        except BaseException:
                            pass  # The original native owner must still exit below.
            finally:
                result = owner.__exit__(*error)
            if capture is not None:
                capture._released_now()
                self._closed_captures.append(capture)
            if observation_failure is not None and not isinstance(observation_failure, Exception):
                raise observation_failure
            return result
        except BaseException as exc:
            if self._capture is not None:
                self._capture_error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._current_capture = None

    def retained_components(self):
        """The original native captures, never the separate CPU-window hint ledger."""
        with self._mutex:
            if self._capture is None or self._capture_error is not None:
                raise ClaimRefused(f"CPU native segment capture unavailable: {self._capture_error}")
            if self.held or self._current_capture is not None or not self._receipt._released:
                raise ClaimRefused("original CPU context has not completed a proved release")
            if not 1 <= len(self._closed_captures) <= 4096:
                raise ClaimRefused("original CPU segment count is unavailable or exceeded")
            return [capture.retained_interval() for capture in self._closed_captures]

    def release(self, *, reason: str) -> bool:
        """Exit the current provider context. False when already released."""
        with self._mutex:
            owner = self._slot[0]
            if owner is None:
                return False
            self._slot[0] = None
            try:
                self.close_owner(owner)
            finally:
                self.segments[-1]["released_at"] = self._clock()
                self.segments[-1]["release_reason"] = reason
            return True

    def reacquire(self, *, reason: str, should_stop=None, wait_bound_s: float | None = None,
                  poll_s: float = 5.0, on_wait=None, on_bound=None) -> dict:
        """Take the same regions back, waiting (never bounded) while a peer holds them.

        `on_wait(waited_s)` is called about once per `poll_s` while waiting and
        `on_bound(waited_s)` once when `wait_bound_s` is exceeded; waiting then
        CONTINUES -- no measurement may start without the claim, and a peer's
        process is never touched. `should_stop()` true while waiting raises
        `ClaimRefused` with the regions still released.
        """
        with self._mutex:
            if self._slot[0] is not None:
                return self.segments[-1]
            if self._preflight is not None:
                problem = self._preflight()
                if problem:
                    raise ClaimRefused(problem)
            started = self._monotonic()
            warned = False
            while True:
                owner = self._acquire(poll_s, should_stop)
                try:
                    held = owner.__enter__()
                except Exception as exc:
                    if not region_lock_busy(exc):
                        raise
                    waited = self._monotonic() - started
                    if should_stop is not None and should_stop():
                        raise ClaimRefused(
                            f"stop requested while waiting {waited:.0f} s to re-acquire the "
                            "CPU regions from a peer; nothing was measured") from None
                    if (not warned and wait_bound_s is not None and waited >= wait_bound_s):
                        warned = True
                        if on_bound is not None:
                            on_bound(waited)
                    if on_wait is not None:
                        on_wait(waited)
                    continue
                self._slot[0] = owner
                try:
                    if set(held) != set(self._regions) or {
                            key: str(value) for key, value in held.items()} != self._receipt["lock_paths"]:
                        raise ClaimRefused("re-acquired CPU regions are not the original lock files")
                    observed = self._receipt.observe()
                    if observed["status"] != "held":
                        raise ClaimRefused(
                            f"re-acquired CPU claim does not observe as held: {observed['error']}")
                    self.begin_capture(held, self.generation + 1)
                except BaseException as exc:
                    if self._capture is not None:
                        self._capture_error = f"{type(exc).__name__}: {exc}"
                    self._slot[0] = None
                    self.close_owner(owner)
                    raise
                waited = round(self._monotonic() - started, 3)
                self.generation += 1
                self.segments.append({
                    "generation": self.generation, "acquired_at": self._clock(),
                    "released_at": None, "release_reason": None, "acquire_reason": reason,
                    "waited_s": waited, "wait_exceeded_bound": warned})
                return self.segments[-1]

    def ledger(self) -> dict:
        """The yield ledger of this context: never scheduler evidence by itself."""
        with self._mutex:
            return {"schema": "epyc.autokernel.cpu_yield_segments.v1",
                    "context_id": getattr(self._receipt, "_context_id", None),
                    "cpu_list": self._receipt.get("cpu_list"),
                    "regions": sorted(self._regions), "generation": self.generation,
                    "held": self.held, "segments": [dict(row) for row in self.segments],
                    "continuous": len(self.segments) == 1}


def yield_lease(receipt) -> CpuClaimLease | None:
    """The yield lease of an original CPU context, or None (GPU claim, other provider)."""
    if type(receipt) is not HeldCpuClaim:
        return None
    lease = getattr(receipt, "_yield_lease", None)
    return lease if type(lease) is CpuClaimLease else None


def _cpu_numbers(cpu_list):
    from ..execution.cpu_region_claim import parse_cpu_list
    return parse_cpu_list(cpu_list)


class WindowDeviceHold:
    """G1 F4: the serial_run parent's device flock, held across EVERY GPU batch of one
    executor-granted MI210 window.

    Why the parent: a run.py child's own `hold()` lives only as long as that batch, so
    under serial_run the flock went free between batches and the executor's watchdog
    (it reads "AK held the device, now it is free" as AK's release) restored
    production after batch 1. The parent takes the flock once, keeps it until the
    window ends, and hands the SAME open file description to each GPU child
    (`popen_kwargs`); the child's `hold()` re-enters it and never unlocks it.

    Acquisition is one atomic `flock(LOCK_EX|LOCK_NB)` on the lock file the executor
    probes (`gpu_device.mi210_0.lock` under the shared tmp root), never a
    check-then-create. The window is re-read only AFTER the lock is held: if the
    executor began restoring before we got the lock, the re-read sees it and we let go.
    Release is the flock going free; nothing here writes the window file.
    """

    def __init__(self, lock_path: Path | None = None, *, window_path: Path | None = None,
                 device_id: str = DEVICE_ID, clock=None) -> None:
        self.lock_path = DEVICE_LOCK if lock_path is None else Path(lock_path)
        self.window_path = window_path
        self.device_id = device_id
        self._clock = clock
        self._handle = None
        self.grant = None
        self._abort_watch = None

    @property
    def held(self) -> bool:
        return self._handle is not None

    def _window(self):
        from . import gpu_window
        return gpu_window, (gpu_window.WINDOW_FILE if self.window_path is None
                            else self.window_path)

    def _now(self):
        from datetime import datetime, timezone
        return datetime.now(timezone.utc) if self._clock is None else self._clock()

    def acquire(self):
        """Take the device for the window; returns the verified WindowGrant or raises
        ClaimRefused (lock busy) / GpuWindowPreempted (window not granted)."""
        if self._handle is not None:
            return self.grant
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.lock_path.open("a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise ClaimRefused(f"{self.device_id} is claimed by another holder "
                               f"({self.lock_path}); the window hold does not queue") from exc
        try:
            gpu_window, path = self._window()
            grant = gpu_window.read_grant(path)
            reason = grant.inactive_reason(self._now())
            if reason is not None:
                raise gpu_window.GpuWindowPreempted(
                    f"MI210 window not granted to AutoKernel ({path}): {reason}")
        except BaseException:
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()
            raise
        self._handle, self.grant = handle, grant
        return grant

    def refusal(self) -> str | None:
        """None while the SAME window still grants AutoKernel the device, else why not.
        Checked at every GPU batch boundary and polled while a batch runs."""
        if self._handle is None:
            return "the window device hold is not held"
        gpu_window, path = self._window()
        grant = gpu_window.read_grant(path)
        reason = grant.inactive_reason(self._now())
        if reason is not None:
            return f"MI210 window not granted to AutoKernel ({path}): {reason}"
        if grant.window_id != self.grant.window_id:
            return (f"window changed under the hold: {self.grant.window_id!r} -> "
                    f"{grant.window_id!r}")
        return None

    def expired_or_revoked(self) -> str | None:
        """Mid-batch abort test (F6): the hard end of the window or the executor taking
        the device back. A preempt request alone is a drain, honoured at the next batch
        boundary (`refusal`), never by killing a measurement. The clock end fires at
        once; a revocation read from the file must persist across two polls."""
        if self._handle is None:
            return None
        if self._abort_watch is None:
            gpu_window, path = self._window()
            self._abort_watch = gpu_window.ExpiryWatcher(
                self.grant, lambda _reason: None, path=path, clock=self._clock)
        return self._abort_watch.check()

    def popen_kwargs(self, env: Mapping[str, str] | None = None) -> dict:
        """`pass_fds` + env naming the inherited fd, for ONE GPU child Popen."""
        if self._handle is None:
            raise ClaimRefused("no window device hold to hand to a child")
        fd = self._handle.fileno()
        st = os.fstat(fd)
        child_env = dict(os.environ if env is None else env)
        child_env[INHERITED_DEVICE_LOCK_ENV] = f"{fd}:{st.st_dev}:{st.st_ino}:{os.getpid()}"
        return {"pass_fds": (fd,), "env": child_env}

    def release(self) -> bool:
        """Drop the flock (the executor's release signal). False when not held."""
        handle, self._handle = self._handle, None
        self._abort_watch = None
        if handle is None:
            return False
        try:
            fcntl.flock(handle, fcntl.LOCK_UN)
        finally:
            handle.close()
        return True


__all__ = ["ClaimRefused", "CpuClaimLease", "DEFAULT_DEVICE_LOCK", "DEVICE_ID", "DEVICE_LOCK",
           "DEVICE_LOCK_ENV", "GPU_QUIET_ROLE",
           "device_claim_refusal",
           "INHERITED_DEVICE_LOCK_ENV", "WindowDeviceHold",
           "gpu_quiet_preflight", "hold", "hold_cpu", "hold_gpu_quiet_measurement",
           "region_lock_busy", "yield_lease"]
