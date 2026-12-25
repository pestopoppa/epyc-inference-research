from __future__ import annotations

import copy
import os
import threading

from ..loop import lifecycle_observation as lo


def _budgets(**overrides):
    result = {"max_samples": 32, "max_pending_markers": 16, "max_processes": 16,
              "max_proc_entries": 64, "max_retained_bytes": 4 * 1024 * 1024,
              "max_read_bytes": 65536, "max_map_entries": 32, "max_fd_entries": 16,
              "max_cpu_ids": 32, "max_numa_rows": 16, "max_dso_entries": 8,
              "phase_ack_timeout_s": 0.2, "join_timeout_s": 0.2,
              "max_probe_duration_s": 0.2}
    result.update(overrides)
    return result


class Clock:
    def __init__(self, step=0.01):
        self.value, self.step, self.lock = 0.0, step, threading.Lock()

    def __call__(self):
        with self.lock:
            self.value += self.step
            return self.value


def _stat(pid, start, ticks, cpu=0, comm="fixture"):
    fields = ["0"] * 40
    fields[0], fields[11], fields[12] = "S", str(ticks), "0"
    fields[19], fields[36] = str(start), str(cpu)
    return f"{pid} ({comm}) " + " ".join(fields) + "\n"


def _write_process(proc, pid, *, start, ticks, cpus="0", cgroup="/owned",
                   maps="", kfd=False, comm="fixture"):
    root = proc / str(pid)
    (root / "fd").mkdir(parents=True, exist_ok=True)
    (root / "stat").write_text(_stat(pid, start, ticks, comm=comm))
    (root / "status").write_text(
        f"Cpus_allowed_list:\t{cpus}\nMems_allowed_list:\t0\n")
    (root / "cgroup").write_text(f"0::{cgroup}\n")
    (root / "numa_maps").write_text(
        "00400000 default kernelpagesize_kB=2048 N0=2\n")
    (root / "smaps_rollup").write_text(
        "Rss: 40 kB\nAnonHugePages: 4 kB\nShmemPmdMapped: 0 kB\n"
        "FilePmdMapped: 8 kB\n")
    (root / "maps").write_text(maps)
    if kfd:
        (root / "fd" / "9").symlink_to("/dev/kfd")


def _set_ticks(proc, pid, ticks, *, start=None, comm="fixture"):
    old = lo.parse_proc_stat((proc / str(pid) / "stat").read_text(), pid)
    (proc / str(pid) / "stat").write_text(
        _stat(pid, start or old["start_ticks"], ticks, comm=comm))


def _fixture(tmp_path, *, asymmetric=False):
    proc, cpu, cgroups = tmp_path / "proc", tmp_path / "cpu", tmp_path / "cgroup"
    proc.mkdir()
    owned = cgroups / "owned"
    owned.mkdir(parents=True)
    for number, siblings, node in ((0, "0,4", 0), (4, "0,4", 0),
                                   (1, "1", 1), (2, "2", 0)):
        root = cpu / f"cpu{number}"
        (root / "topology").mkdir(parents=True)
        if asymmetric and number == 4:
            siblings = "4"
        (root / "topology" / "thread_siblings_list").write_text(siblings)
        (root / f"node{node}").mkdir()
    boot, pressure, thp = tmp_path / "boot", tmp_path / "pressure", tmp_path / "thp"
    boot.write_text("boot-fixture\n")
    pressure.write_text(
        "some avg10=0 avg60=0 avg300=0 total=10\n"
        "full avg10=0 avg60=0 avg300=0 total=2\n")
    thp.write_text("always [madvise] never\n")
    (proc / "meminfo").write_text(
        "MemAvailable: 1000 kB\nSwapFree: 500 kB\nSwapTotal: 500 kB\n")
    (proc / "vmstat").write_text("pswpin 0\npswpout 0\n")
    vram, kfd = tmp_path / "global-vram", tmp_path / "kfd"
    vram.write_text("0\n")
    kfd.mkdir()
    probe = lo.FilesystemProbe(
        proc_root=proc, sysfs_cpu_root=cpu, boot_id_path=boot,
        memory_psi_path=pressure, thp_enabled_path=thp, cgroup_root=cgroups,
        global_vram_paths={"gpu0": vram})
    container = lo._stat_identity(owned)
    container["path"] = "/owned"
    return probe, proc, pressure, vram, kfd, container


def _context(container, *, backend="cpu", artifact=None, budgets=None, runtime=()):
    return {"schema": lo.CONTEXT_SCHEMA, "observation_id": "obs-1",
            "backend": backend, "instrument_identity_digest": "a" * 64,
            "recipe_identity_digest": "b" * 64, "clock_domain": "monotonic-fixture",
            "cadence_s": 10.0, "gap_limit_s": 11.0, "boot_id": "boot-fixture",
            "worker_binding": {"worker_id": "worker-1", "worker_incarnation": 2,
                               "grant_id": "grant-1", "grant_generation": 3,
                               "container_identity": container},
            "requested_effective_state": {
                "logical_cpus": [0], "numa_nodes": [0], "thp_mode": "madvise"},
            "held_claim": {"logical_cpus": [0],
                           "gpu_devices": ["gpu0"] if backend == "gpu" else []},
            "runtime_witness_keys": list(runtime),
            "required_gpu_dsos": [artifact] if artifact else [],
            "budgets": budgets or _budgets()}


def _resolver(context, *, start=100):
    def resolve(pid):
        return {"pid": pid, "start_ticks": start, "boot_id": "boot-fixture",
                "worker_binding": copy.deepcopy(context["worker_binding"]),
                "binding_ref": "provider-event:owned-child"}
    return resolve


def _session(tmp_path, *, backend="cpu", artifact=None, foreign=None,
             runtime=None, budgets=None, gpu_adapter=True):
    probe, proc, pressure, vram, kfd, container = _fixture(tmp_path)
    maps = ""
    if artifact:
        major, minor = os.major(artifact["dev"]), os.minor(artifact["dev"])
        maps = (f"7f0-7f1 r-xp 00000000 {major:02x}:{minor:02x} "
                f"{artifact['ino']} {artifact['path']}\n")
    _write_process(proc, 101, start=100, ticks=1, maps=maps, kfd=backend == "gpu")
    if backend == "gpu" and gpu_adapter:
        def adapter(binding, devices, _budget):
            root = kfd / str(binding["pid"])
            start = int((root / "start_ticks").read_text())
            boot = (root / "boot_id").read_text().strip()
            if start != binding["start_ticks"] or boot != "boot-fixture":
                return {"status": "unknown", "allocated_bytes": {},
                        "evidence_ref": None, "reason": "fixture identity mismatch"}
            return {"status": "observed",
                    "allocated_bytes": {
                        device: int((root / f"vram_bytes.{device}").read_text())
                        for device in devices},
                    "evidence_ref": "fake-adapter:target-allocation", "reason": None}
        probe.target_gpu_adapter = adapter
    context = _context(container, backend=backend, artifact=artifact,
                       budgets=budgets, runtime=("knob",) if runtime else ())
    session = lo.ObservationSession(
        context, probe=probe, owned_identity_resolver=_resolver(context),
        foreign_verifier=foreign, runtime_verifier=runtime, monotonic=Clock(),
        wall_clock=lambda: "2026-09-09T00:00:00Z")
    return session, probe, proc, pressure, vram, kfd, context


def _complete(session, *, attach=True):
    session.start()
    session.phase("load")
    if attach:
        session.attach_target(101)
    for phase in ("placement", "health", "warmup", "measurement", "teardown"):
        session.phase(phase)
        if phase == "measurement":
            session.checkpoint("measurement_end")
    return session.finish()
