#!/usr/bin/env python3
"""EV-31 Cross-Fleet Arm-Parallelism Rebaseline Scheduler & Invariant Validator.

Implements the EV-31 specification from ``handoffs/active/eval-tower-program.md``
and the EPYC 9655 + MI210 4-partition NUMA topology & quiet-host constraints from
``handoffs/active/numa-placement-and-contention.md``:

  - Canonical 4-partition NUMA topology on AMD EPYC 9655 (96 physical cores,
    192 SMT threads, 4 NUMA nodes x 24 cores, 12x96 GiB = 1152 GiB DDR5-5600)
    plus AMD Instinct MI210 (64 GiB HBM2e VRAM):
      * ``mi210_node0_0_15``  : MI210 100%-VRAM + Node 0 cores ``0-15``  (NUMA 0)
      * ``cpu_node0_16_23``   : Node 0 cores ``16-23``                   (NUMA 0)
      * ``cpu_node1_24_47``   : CPU quarter 24T, Node 1 cores ``24-47``  (NUMA 1)
      * ``cpu_nodes23_48_95`` : CPU half 48T, Nodes 2+3 cores ``48-95``  (NUMA 2+3)
    Plus whole-host CPU full 96T (``cpu_full_96t``, ``0-95``, NUMA ``0-3``,
    ``requires_quiet_host=True``).
  - Zero cross-NUMA memory interference: enforces exclusive ``requires_quiet_host``
    barriers, non-overlapping paired ABBA isolation, and strict disjointness of
    TCP ports, folded physical CPU-sets, NUMA nodes, GPU devices, VRAM, and RAM
    for all concurrent arms (both partitioned timing and non-timing eval parallelism).
  - Deterministic makespan-minimizing LPT (longest-processing-time-first) schedule
    packing with speedup vs serial baseline and a fail-closed schedule invariant
    checker (``check_schedule_invariants``).

Zero live inference, zero server launches, zero network access.
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

CONTRACT_VERSION: str = "ev31.cross_fleet_scheduler.v1"
ERA_ID: str = "E22-cpu-membw-ddr5-5600-20261129"
HOST_MODEL: str = "AMD EPYC 9655 + AMD Instinct MI210"

TOTAL_PHYSICAL_CORES: int = 96
TOTAL_LOGICAL_THREADS: int = 192
CORES_PER_NUMA_NODE: int = 24
NUMA_NODE_IDS: tuple[int, ...] = (0, 1, 2, 3)

DEFAULT_NODE_RAM_GB: dict[int, float] = {
    0: 288.0,
    1: 288.0,
    2: 288.0,
    3: 288.0,
}
DEFAULT_GPU_VRAM_GB: dict[str, float] = {
    "mi210_0": 64.0,
}

EVAL_MODES: frozenset[str] = frozenset(
    {
        "timing_quiet",
        "timing_partitioned",
        "paired_abba",
        "non_timing",
    }
)
PROTOCOL_MODES: frozenset[str] = frozenset(
    {
        "solo",
        "partitioned",
        "paired_abba",
    }
)

_FLOAT_DECIMALS: int = 6
_EPS: float = 1e-9
_TIME_TOL: float = 1e-6
_LONG_DIGIT_TOKEN_RE = re.compile(r"\b\d{12,19}\b")
_BELIEF_TAG_RE = re.compile(r"\[(?:no-)?belief:")


class ScheduleValidationError(ValueError):
    """Base fail-closed validation error for EV-31 scheduling."""


class ResourceCollisionError(ScheduleValidationError):
    """Raised when an arm or schedule violates port/CPU/NUMA/GPU/VRAM/RAM bounds."""


class QuietHostViolationError(ScheduleValidationError):
    """Raised when a quiet-host barrier or paired ABBA isolation rule is violated."""


class InvariantViolationError(ScheduleValidationError):
    """Raised when ``check_schedule_invariants`` finds one or more violations."""


@dataclass(frozen=True)
class HostTopology:
    """Physical CPU, NUMA memory, and GPU VRAM capacity specification."""

    host_model: str = HOST_MODEL
    era: str = ERA_ID
    physical_cores: int = TOTAL_PHYSICAL_CORES
    logical_threads: int = TOTAL_LOGICAL_THREADS
    cores_per_numa_node: int = CORES_PER_NUMA_NODE
    node_ram_gb: Mapping[int, float] = field(
        default_factory=lambda: dict(DEFAULT_NODE_RAM_GB)
    )
    gpu_vram_gb: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_GPU_VRAM_GB)
    )

    @property
    def numa_nodes(self) -> frozenset[int]:
        return frozenset(self.node_ram_gb.keys())

    @property
    def total_ram_gb(self) -> float:
        return round_metric(sum(self.node_ram_gb.values()))

    @property
    def total_vram_gb(self) -> float:
        return round_metric(sum(self.gpu_vram_gb.values()))


DEFAULT_HOST_TOPOLOGY = HostTopology()


@dataclass(frozen=True)
class PartitionSpec:
    """Named heterogeneous silicon partition on the EPYC 9655 + MI210 host."""

    partition_id: str
    silicon_class: str
    cpu_list: str
    numa_nodes: tuple[int, ...]
    gpu_devices: tuple[str, ...]
    max_vram_gb: float
    max_ram_gb: float
    default_port: int
    default_requires_quiet_host: bool = False
    description: str = ""


CANONICAL_PARTITIONS: dict[str, PartitionSpec] = {
    "mi210_node0_0_15": PartitionSpec(
        partition_id="mi210_node0_0_15",
        silicon_class="mi210_100pct_vram",
        cpu_list="0-15",
        numa_nodes=(0,),
        gpu_devices=("mi210_0",),
        max_vram_gb=64.0,
        max_ram_gb=288.0,
        default_port=8083,
        default_requires_quiet_host=False,
        description="MI210 100%-VRAM (64 GiB) + Node 0 host lane cores 0-15",
    ),
    "cpu_node0_16_23": PartitionSpec(
        partition_id="cpu_node0_16_23",
        silicon_class="cpu_node0_upper_8t",
        cpu_list="16-23",
        numa_nodes=(0,),
        gpu_devices=(),
        max_vram_gb=0.0,
        max_ram_gb=288.0,
        default_port=8084,
        default_requires_quiet_host=False,
        description="Node 0 upper slice cores 16-23 (disjoint CPU-set, shares Node 0 RAM controller)",
    ),
    "cpu_node1_24_47": PartitionSpec(
        partition_id="cpu_node1_24_47",
        silicon_class="cpu_quarter_24t",
        cpu_list="24-47",
        numa_nodes=(1,),
        gpu_devices=(),
        max_vram_gb=0.0,
        max_ram_gb=288.0,
        default_port=8085,
        default_requires_quiet_host=False,
        description="CPU quarter 24T on NUMA Node 1 cores 24-47",
    ),
    "cpu_nodes23_48_95": PartitionSpec(
        partition_id="cpu_nodes23_48_95",
        silicon_class="cpu_half_48t",
        cpu_list="48-95",
        numa_nodes=(2, 3),
        gpu_devices=(),
        max_vram_gb=0.0,
        max_ram_gb=576.0,
        default_port=8086,
        default_requires_quiet_host=False,
        description="CPU half 48T on NUMA Nodes 2+3 cores 48-95",
    ),
    "cpu_full_96t": PartitionSpec(
        partition_id="cpu_full_96t",
        silicon_class="cpu_full_96t",
        cpu_list="0-95",
        numa_nodes=(0, 1, 2, 3),
        gpu_devices=(),
        max_vram_gb=0.0,
        max_ram_gb=1152.0,
        default_port=8087,
        default_requires_quiet_host=True,
        description="CPU full 96T across NUMA Nodes 0-3 cores 0-95 (quiet-host barrier)",
    ),
}


@dataclass(frozen=True)
class ArmSpec:
    """Declarative resource and isolation reservation for a rebaseline arm."""

    arm_id: str
    role: str
    partition_id: str
    port: int
    cpu_list: str
    numa_nodes: tuple[int, ...]
    ram_gb: float
    duration_s: float
    gpu_devices: tuple[str, ...] = ()
    vram_gb: float = 0.0
    extra_ports: tuple[int, ...] = ()
    eval_mode: str = "non_timing"
    protocol_mode: str = "partitioned"
    requires_quiet_host: bool = False
    abba_group: str | None = None
    abba_order: int | None = None
    depends_on: tuple[str, ...] = ()
    ram_gb_by_node: Mapping[int, float] | None = None
    model_name: str = ""
    notes: str = ""


@dataclass(frozen=True)
class ValidatedArm:
    """Normalized, validated arm reservation used by planner and invariant checker."""

    spec: ArmSpec
    ports: frozenset[int]
    raw_cpus: frozenset[int]
    physical_cores: frozenset[int]
    numa_nodes: frozenset[int]
    gpu_devices: frozenset[str]
    vram_gb: float
    ram_gb: float
    ram_by_node: dict[int, float]
    duration_s: float
    requires_quiet_host: bool
    depends_on: tuple[str, ...]


@dataclass(frozen=True)
class ScheduledArm:
    """Single arm placed into a concrete time interval ``[start_s, end_s)``."""

    arm_id: str
    role: str
    partition_id: str
    eval_mode: str
    protocol_mode: str
    requires_quiet_host: bool
    start_s: float
    end_s: float
    duration_s: float
    ports: tuple[int, ...]
    cpu_list: str
    physical_cores: tuple[int, ...]
    numa_nodes: tuple[int, ...]
    gpu_devices: tuple[str, ...]
    vram_gb: float
    ram_gb: float
    ram_by_node: dict[int, float]
    abba_group: str | None = None
    abba_order: int | None = None
    depends_on: tuple[str, ...] = ()
    model_name: str = ""
    notes: str = ""


@dataclass(frozen=True)
class InvariantViolation:
    """Machine-readable record of a single schedule invariant failure."""

    code: str
    message: str
    arm_ids: tuple[str, ...]
    interval_s: tuple[float, float] | None = None


@dataclass(frozen=True)
class InvariantReport:
    """Result of ``check_schedule_invariants``."""

    valid: bool
    checked_rules: tuple[str, ...]
    violations: tuple[InvariantViolation, ...]


def round_metric(value: float) -> float:
    """Round a finite float to at most 6 decimal places for JSON hygiene."""
    if not math.isfinite(value):
        raise ScheduleValidationError(f"Non-finite numeric value: {value!r}")
    rounded = round(float(value), _FLOAT_DECIMALS)
    return 0.0 if rounded == 0.0 else rounded


def parse_cpu_list(
    cpu_list: str,
    *,
    max_logical_threads: int = TOTAL_LOGICAL_THREADS,
    physical_cores_count: int = TOTAL_PHYSICAL_CORES,
) -> tuple[frozenset[int], frozenset[int]]:
    """Parse a Linux CPU list into ``(raw_cpus, folded_physical_cores)``.

    SMT siblings (``cpu >= physical_cores_count``) fold onto ``cpu % physical_cores_count``
    so sibling hyperthreads on the same physical core collide cleanly.
    """
    if not isinstance(cpu_list, str) or not cpu_list.strip():
        raise ResourceCollisionError("cpu_list must be a non-empty string")
    raw: set[int] = set()
    for token in cpu_list.split(","):
        part = token.strip()
        if not part:
            raise ResourceCollisionError(f"Empty CPU token in cpu_list {cpu_list!r}")
        if "-" in part:
            bounds = part.split("-")
            if len(bounds) != 2:
                raise ResourceCollisionError(f"Malformed CPU range {part!r} in {cpu_list!r}")
            try:
                lo = int(bounds[0].strip())
                hi = int(bounds[1].strip())
            except ValueError as exc:
                raise ResourceCollisionError(
                    f"Non-integer CPU range {part!r} in {cpu_list!r}"
                ) from exc
            if lo > hi:
                raise ResourceCollisionError(
                    f"Inverted CPU range {lo}-{hi} in {cpu_list!r}"
                )
            if lo < 0 or hi >= max_logical_threads:
                raise ResourceCollisionError(
                    f"CPU range {lo}-{hi} out of host bounds 0..{max_logical_threads - 1}"
                )
            raw.update(range(lo, hi + 1))
        else:
            try:
                cpu = int(part)
            except ValueError as exc:
                raise ResourceCollisionError(
                    f"Non-integer CPU id {part!r} in {cpu_list!r}"
                ) from exc
            if cpu < 0 or cpu >= max_logical_threads:
                raise ResourceCollisionError(
                    f"CPU id {cpu} out of host bounds 0..{max_logical_threads - 1}"
                )
            raw.add(cpu)
    if not raw:
        raise ResourceCollisionError(f"No CPUs parsed from {cpu_list!r}")
    physical = frozenset(cpu % physical_cores_count for cpu in raw)
    return frozenset(raw), physical


def implied_numa_nodes(
    physical_cores: frozenset[int],
    *,
    cores_per_node: int = CORES_PER_NUMA_NODE,
) -> frozenset[int]:
    """Return the NUMA node IDs implied by a set of physical CPU cores."""
    return frozenset(core // cores_per_node for core in physical_cores)


def make_arm_from_partition(
    partition_id: str,
    *,
    arm_id: str,
    role: str,
    duration_s: float,
    ram_gb: float,
    port: int | None = None,
    vram_gb: float | None = None,
    eval_mode: str = "non_timing",
    protocol_mode: str | None = None,
    requires_quiet_host: bool | None = None,
    abba_group: str | None = None,
    abba_order: int | None = None,
    depends_on: Sequence[str] = (),
    extra_ports: Sequence[int] = (),
    model_name: str = "",
    notes: str = "",
) -> ArmSpec:
    """Construct an ``ArmSpec`` from one of the canonical EV-31 partitions."""
    if partition_id not in CANONICAL_PARTITIONS:
        raise ScheduleValidationError(
            f"Unknown canonical partition {partition_id!r}; expected one of {sorted(CANONICAL_PARTITIONS)}"
        )
    part = CANONICAL_PARTITIONS[partition_id]
    eff_quiet = (
        part.default_requires_quiet_host
        if requires_quiet_host is None
        else bool(requires_quiet_host)
    )
    if eval_mode == "timing_quiet" and requires_quiet_host is None:
        eff_quiet = True
    if protocol_mode is None:
        if eval_mode == "paired_abba":
            eff_protocol = "paired_abba"
        elif eff_quiet:
            eff_protocol = "solo"
        else:
            eff_protocol = "partitioned"
    else:
        eff_protocol = protocol_mode
    eff_vram = part.max_vram_gb if vram_gb is None else float(vram_gb)
    eff_port = part.default_port if port is None else int(port)
    return ArmSpec(
        arm_id=arm_id,
        role=role,
        partition_id=part.partition_id,
        port=eff_port,
        extra_ports=tuple(extra_ports),
        cpu_list=part.cpu_list,
        numa_nodes=part.numa_nodes,
        gpu_devices=part.gpu_devices,
        vram_gb=round_metric(eff_vram),
        ram_gb=round_metric(float(ram_gb)),
        duration_s=round_metric(float(duration_s)),
        eval_mode=eval_mode,
        protocol_mode=eff_protocol,
        requires_quiet_host=eff_quiet,
        abba_group=abba_group,
        abba_order=abba_order,
        depends_on=tuple(depends_on),
        model_name=model_name,
        notes=notes,
    )


def _normalize_ram_by_node(
    arm: ArmSpec,
    numa_set: frozenset[int],
    host: HostTopology,
) -> tuple[float, dict[int, float]]:
    if not isinstance(arm.ram_gb, (int, float)) or not math.isfinite(arm.ram_gb):
        raise ResourceCollisionError(f"Arm {arm.arm_id!r} ram_gb must be finite")
    ram_total = float(arm.ram_gb)
    if ram_total <= 0.0:
        raise ResourceCollisionError(
            f"Arm {arm.arm_id!r} must reserve ram_gb > 0 (got {ram_total})"
        )
    if arm.ram_gb_by_node is not None:
        ram_by_node: dict[int, float] = {}
        for raw_node, raw_val in arm.ram_gb_by_node.items():
            node = int(raw_node)
            if node not in numa_set:
                raise ResourceCollisionError(
                    f"Arm {arm.arm_id!r} ram_gb_by_node references unreserved NUMA node {node}"
                )
            val = float(raw_val)
            if not math.isfinite(val) or val < 0.0:
                raise ResourceCollisionError(
                    f"Arm {arm.arm_id!r} invalid ram_gb_by_node[{node}]={val!r}"
                )
            if val > host.node_ram_gb[node] + _EPS:
                raise ResourceCollisionError(
                    f"Arm {arm.arm_id!r} RAM {val} GiB on NUMA node {node} exceeds "
                    f"node capacity {host.node_ram_gb[node]} GiB"
                )
            ram_by_node[node] = round_metric(val)
        for node in numa_set:
            ram_by_node.setdefault(node, 0.0)
        if abs(sum(ram_by_node.values()) - ram_total) > 1e-4:
            raise ResourceCollisionError(
                f"Arm {arm.arm_id!r} ram_gb={ram_total} does not match sum(ram_gb_by_node)={sum(ram_by_node.values())}"
            )
    else:
        max_nodes_ram = sum(host.node_ram_gb[n] for n in numa_set)
        if ram_total > max_nodes_ram + _EPS:
            raise ResourceCollisionError(
                f"Arm {arm.arm_id!r} RAM reservation {ram_total} GiB exceeds reserved NUMA nodes "
                f"{sorted(numa_set)} capacity {max_nodes_ram} GiB"
            )
        per_node = ram_total / len(numa_set)
        ram_by_node = {n: round_metric(per_node) for n in sorted(numa_set)}
        for node, val in ram_by_node.items():
            if val > host.node_ram_gb[node] + _EPS:
                raise ResourceCollisionError(
                    f"Arm {arm.arm_id!r} per-node RAM {val} GiB exceeds NUMA node {node} "
                    f"capacity {host.node_ram_gb[node]} GiB"
                )
    return round_metric(ram_total), ram_by_node


def validate_arm_spec(
    arm: ArmSpec,
    *,
    host_spec: HostTopology = DEFAULT_HOST_TOPOLOGY,
) -> ValidatedArm:
    """Fail-closed validation of a single ``ArmSpec`` against host topology."""
    if not isinstance(arm.arm_id, str) or not arm.arm_id.strip():
        raise ScheduleValidationError("arm_id must be a non-empty string")
    if not isinstance(arm.role, str) or not arm.role.strip():
        raise ScheduleValidationError(f"Arm {arm.arm_id!r} role must be non-empty")
    if not isinstance(arm.duration_s, (int, float)) or not math.isfinite(arm.duration_s):
        raise ScheduleValidationError(f"Arm {arm.arm_id!r} duration_s must be finite")
    if arm.duration_s <= 0.0:
        raise ScheduleValidationError(
            f"Arm {arm.arm_id!r} duration_s must be > 0 (got {arm.duration_s})"
        )
    if arm.eval_mode not in EVAL_MODES:
        raise ScheduleValidationError(
            f"Arm {arm.arm_id!r} invalid eval_mode {arm.eval_mode!r}; expected {sorted(EVAL_MODES)}"
        )
    if arm.protocol_mode not in PROTOCOL_MODES:
        raise ScheduleValidationError(
            f"Arm {arm.arm_id!r} invalid protocol_mode {arm.protocol_mode!r}; expected {sorted(PROTOCOL_MODES)}"
        )
    if arm.eval_mode == "timing_quiet" and not arm.requires_quiet_host:
        raise QuietHostViolationError(
            f"Arm {arm.arm_id!r} has eval_mode='timing_quiet' but requires_quiet_host=False"
        )
    if arm.abba_order is not None:
        if not arm.abba_group or not arm.abba_group.strip():
            raise QuietHostViolationError(
                f"Arm {arm.arm_id!r} specifies abba_order={arm.abba_order} without abba_group"
            )
        if arm.abba_order < 0:
            raise QuietHostViolationError(
                f"Arm {arm.arm_id!r} abba_order must be >= 0 (got {arm.abba_order})"
            )
    if arm.eval_mode == "paired_abba" and (not arm.abba_group or not arm.abba_group.strip()):
        raise QuietHostViolationError(
            f"Arm {arm.arm_id!r} has eval_mode='paired_abba' without abba_group"
        )

    raw_ports = [arm.port, *arm.extra_ports]
    port_set: set[int] = set()
    for raw_p in raw_ports:
        if isinstance(raw_p, bool) or not isinstance(raw_p, int) or not (1 <= raw_p <= 65535):
            raise ResourceCollisionError(
                f"Arm {arm.arm_id!r} invalid TCP port {raw_p!r}; expected 1..65535"
            )
        if raw_p in port_set:
            raise ResourceCollisionError(
                f"Arm {arm.arm_id!r} declares duplicate port {raw_p}"
            )
        port_set.add(raw_p)

    raw_cpus, physical_cores = parse_cpu_list(
        arm.cpu_list,
        max_logical_threads=host_spec.logical_threads,
        physical_cores_count=host_spec.physical_cores,
    )

    if not arm.numa_nodes:
        raise ResourceCollisionError(
            f"Arm {arm.arm_id!r} must reserve at least one NUMA node"
        )
    numa_set: set[int] = set()
    for raw_n in arm.numa_nodes:
        if isinstance(raw_n, bool) or not isinstance(raw_n, int):
            raise ResourceCollisionError(f"Arm {arm.arm_id!r} invalid NUMA node {raw_n!r}")
        if raw_n not in host_spec.numa_nodes:
            raise ResourceCollisionError(
                f"Arm {arm.arm_id!r} unknown NUMA node {raw_n}; host has {sorted(host_spec.numa_nodes)}"
            )
        numa_set.add(raw_n)

    required_nodes = implied_numa_nodes(
        physical_cores, cores_per_node=host_spec.cores_per_numa_node
    )
    missing_nodes = required_nodes - numa_set
    if missing_nodes:
        raise ResourceCollisionError(
            f"Arm {arm.arm_id!r} CPU-set {arm.cpu_list!r} touches NUMA nodes {sorted(missing_nodes)} "
            f"that are omitted from numa_nodes={sorted(numa_set)}"
        )

    gpu_set = frozenset(arm.gpu_devices)
    unknown_gpus = gpu_set - frozenset(host_spec.gpu_vram_gb.keys())
    if unknown_gpus:
        raise ResourceCollisionError(
            f"Arm {arm.arm_id!r} references unknown GPU devices {sorted(unknown_gpus)}"
        )
    if not isinstance(arm.vram_gb, (int, float)) or not math.isfinite(arm.vram_gb):
        raise ResourceCollisionError(f"Arm {arm.arm_id!r} vram_gb must be finite")
    vram_gb = float(arm.vram_gb)
    if vram_gb < 0.0:
        raise ResourceCollisionError(
            f"Arm {arm.arm_id!r} negative vram_gb={vram_gb}"
        )
    if vram_gb > 0.0 and not gpu_set:
        raise ResourceCollisionError(
            f"Arm {arm.arm_id!r} reserves vram_gb={vram_gb} without any gpu_devices"
        )
    max_gpu_vram = sum(host_spec.gpu_vram_gb[g] for g in gpu_set)
    if vram_gb > max_gpu_vram + _EPS:
        raise ResourceCollisionError(
            f"Arm {arm.arm_id!r} VRAM reservation {vram_gb} GiB exceeds GPU capacity {max_gpu_vram} GiB"
        )

    ram_total, ram_by_node = _normalize_ram_by_node(arm, frozenset(numa_set), host_spec)

    if arm.arm_id in arm.depends_on:
        raise ScheduleValidationError(f"Arm {arm.arm_id!r} cannot depend on itself")

    return ValidatedArm(
        spec=arm,
        ports=frozenset(port_set),
        raw_cpus=raw_cpus,
        physical_cores=physical_cores,
        numa_nodes=frozenset(numa_set),
        gpu_devices=gpu_set,
        vram_gb=round_metric(vram_gb),
        ram_gb=ram_total,
        ram_by_node=ram_by_node,
        duration_s=round_metric(float(arm.duration_s)),
        requires_quiet_host=bool(arm.requires_quiet_host),
        depends_on=tuple(dict.fromkeys(arm.depends_on)),
    )


def _prepare_campaign(
    arms: Sequence[ArmSpec],
    *,
    host_spec: HostTopology,
) -> tuple[dict[str, ValidatedArm], dict[str, tuple[str, ...]]]:
    if not arms:
        raise ScheduleValidationError("Campaign must contain at least one ArmSpec")

    validated: dict[str, ValidatedArm] = {}
    for arm in arms:
        v = validate_arm_spec(arm, host_spec=host_spec)
        if v.spec.arm_id in validated:
            raise ScheduleValidationError(f"Duplicate arm_id {v.spec.arm_id!r}")
        validated[v.spec.arm_id] = v

    for arm_id, v in validated.items():
        for dep_id in v.depends_on:
            if dep_id not in validated:
                raise ScheduleValidationError(
                    f"Arm {arm_id!r} depends_on unknown arm_id {dep_id!r}"
                )

    # Derive explicit ABBA ordering dependencies within any abba_group that uses abba_order.
    abba_groups: dict[str, list[ValidatedArm]] = {}
    for v in validated.values():
        if v.spec.abba_group:
            abba_groups.setdefault(v.spec.abba_group, []).append(v)

    effective_deps: dict[str, list[str]] = {
        arm_id: list(v.depends_on) for arm_id, v in validated.items()
    }
    for group_name, members in abba_groups.items():
        ordered = [m for m in members if m.spec.abba_order is not None]
        if ordered and len(ordered) != len(members):
            raise QuietHostViolationError(
                f"ABBA group {group_name!r} mixes ordered and unordered arms"
            )
        if ordered:
            orders = [m.spec.abba_order for m in ordered]
            if len(set(orders)) != len(orders):
                raise QuietHostViolationError(
                    f"ABBA group {group_name!r} contains duplicate abba_order values"
                )
            ordered.sort(key=lambda m: int(m.spec.abba_order or 0))
            for prev_arm, next_arm in zip(ordered, ordered[1:]):
                if prev_arm.spec.arm_id not in effective_deps[next_arm.spec.arm_id]:
                    effective_deps[next_arm.spec.arm_id].append(prev_arm.spec.arm_id)

    # Verify DAG acyclicity via Kahn's topological sort.
    indegree: dict[str, int] = {aid: len(deps) for aid, deps in effective_deps.items()}
    dependents: dict[str, list[str]] = {aid: [] for aid in validated}
    for aid, deps in effective_deps.items():
        for d in deps:
            dependents[d].append(aid)

    queue = sorted(aid for aid, deg in indegree.items() if deg == 0)
    visited = 0
    while queue:
        cur = queue.pop(0)
        visited += 1
        for nxt in dependents[cur]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
                queue.sort()
    if visited != len(validated):
        raise ScheduleValidationError("Dependency / ABBA graph contains a cycle")

    return validated, {aid: tuple(deps) for aid, deps in effective_deps.items()}


def _intervals_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    return min(a_end, b_end) > max(a_start, b_start) + _EPS


def _can_coexist(
    candidate: ValidatedArm,
    active: Sequence[tuple[ValidatedArm, float, float]],
    *,
    host_spec: HostTopology,
) -> bool:
    """Return True iff ``candidate`` has zero conflicts with every currently active arm."""
    if candidate.requires_quiet_host and active:
        return False
    for other, _, _ in active:
        if other.requires_quiet_host:
            return False
        if candidate.spec.abba_group and candidate.spec.abba_group == other.spec.abba_group:
            return False
        if not candidate.ports.isdisjoint(other.ports):
            return False
        if not candidate.physical_cores.isdisjoint(other.physical_cores):
            return False
        if not candidate.numa_nodes.isdisjoint(other.numa_nodes):
            return False
        if not candidate.gpu_devices.isdisjoint(other.gpu_devices):
            return False

    total_vram = candidate.vram_gb + sum(other.vram_gb for other, _, _ in active)
    if total_vram > host_spec.total_vram_gb + _EPS:
        return False
    total_ram = candidate.ram_gb + sum(other.ram_gb for other, _, _ in active)
    if total_ram > host_spec.total_ram_gb + _EPS:
        return False
    for node in candidate.numa_nodes:
        node_ram = candidate.ram_by_node.get(node, 0.0) + sum(
            other.ram_by_node.get(node, 0.0) for other, _, _ in active
        )
        if node_ram > host_spec.node_ram_gb[node] + _EPS:
            return False
    return True


def _to_scheduled_arm(v: ValidatedArm, start_s: float, end_s: float) -> ScheduledArm:
    return ScheduledArm(
        arm_id=v.spec.arm_id,
        role=v.spec.role,
        partition_id=v.spec.partition_id,
        eval_mode=v.spec.eval_mode,
        protocol_mode=v.spec.protocol_mode,
        requires_quiet_host=v.requires_quiet_host,
        start_s=round_metric(start_s),
        end_s=round_metric(end_s),
        duration_s=v.duration_s,
        ports=tuple(sorted(v.ports)),
        cpu_list=v.spec.cpu_list,
        physical_cores=tuple(sorted(v.physical_cores)),
        numa_nodes=tuple(sorted(v.numa_nodes)),
        gpu_devices=tuple(sorted(v.gpu_devices)),
        vram_gb=v.vram_gb,
        ram_gb=v.ram_gb,
        ram_by_node=dict(sorted(v.ram_by_node.items())),
        abba_group=v.spec.abba_group,
        abba_order=v.spec.abba_order,
        depends_on=v.depends_on,
        model_name=v.spec.model_name,
        notes=v.spec.notes,
    )


def _scheduled_to_validated(
    s: ScheduledArm,
    *,
    host_spec: HostTopology,
) -> ValidatedArm:
    ram_sum = sum(s.ram_by_node.values()) if s.ram_by_node else s.ram_gb
    spec = ArmSpec(
        arm_id=s.arm_id,
        role=s.role,
        partition_id=s.partition_id,
        port=s.ports[0] if s.ports else 0,
        extra_ports=tuple(s.ports[1:]) if len(s.ports) > 1 else (),
        cpu_list=s.cpu_list,
        numa_nodes=tuple(s.numa_nodes),
        gpu_devices=tuple(s.gpu_devices),
        vram_gb=s.vram_gb,
        ram_gb=ram_sum,
        duration_s=s.duration_s,
        eval_mode=s.eval_mode,
        protocol_mode=s.protocol_mode,
        requires_quiet_host=s.requires_quiet_host,
        abba_group=s.abba_group,
        abba_order=s.abba_order,
        depends_on=tuple(s.depends_on),
        ram_gb_by_node=dict(s.ram_by_node) if s.ram_by_node else None,
        model_name=s.model_name,
        notes=s.notes,
    )
    return validate_arm_spec(spec, host_spec=host_spec)


def _sweep_intervals(
    entries: Sequence[tuple[ValidatedArm, float, float]],
) -> list[dict[str, Any]]:
    """Build exact sweep-line concurrency intervals from ``(arm, start_s, end_s)``."""
    boundaries = sorted(
        {round_metric(start) for _, start, _ in entries}
        | {round_metric(end) for _, _, end in entries}
    )
    timeline: list[dict[str, Any]] = []
    for t0, t1 in zip(boundaries, boundaries[1:]):
        if t1 <= t0 + _EPS:
            continue
        mid = 0.5 * (t0 + t1)
        active = [
            v for v, s, e in entries if s <= mid + _EPS and e >= mid - _EPS and _intervals_overlap(s, e, t0, t1)
        ]
        if not active:
            continue
        active_sorted = sorted(active, key=lambda v: v.spec.arm_id)
        ports = sorted({p for v in active_sorted for p in v.ports})
        numa = sorted({n for v in active_sorted for n in v.numa_nodes})
        gpus = sorted({g for v in active_sorted for g in v.gpu_devices})
        cores = sorted({c for v in active_sorted for c in v.physical_cores})
        timeline.append(
            {
                "start_s": round_metric(t0),
                "end_s": round_metric(t1),
                "active_arm_ids": [v.spec.arm_id for v in active_sorted],
                "concurrency": len(active_sorted),
                "active_ports": ports,
                "active_numa_nodes": numa,
                "active_gpu_devices": gpus,
                "active_physical_cores_count": len(cores),
                "active_vram_gb": round_metric(sum(v.vram_gb for v in active_sorted)),
                "active_ram_gb": round_metric(sum(v.ram_gb for v in active_sorted)),
            }
        )
    return timeline


def check_schedule_invariants(
    scheduled_arms: Sequence[ScheduledArm],
    *,
    arms_by_id: Mapping[str, ArmSpec] | None = None,
    host_spec: HostTopology = DEFAULT_HOST_TOPOLOGY,
    raise_on_violation: bool = False,
) -> InvariantReport:
    """Validate all contention, isolation, capacity, and ordering invariants."""
    checked_rules = (
        "arm_spec_and_duration_integrity",
        "dependency_dag_and_abba_order",
        "quiet_host_exclusive_barrier",
        "paired_abba_non_overlap",
        "disjoint_ports",
        "disjoint_physical_cpu_sets",
        "disjoint_numa_nodes",
        "disjoint_gpu_devices",
        "sweep_vram_capacity",
        "sweep_ram_capacity",
    )
    violations: list[InvariantViolation] = []
    if not scheduled_arms:
        violations.append(
            InvariantViolation(
                code="empty_schedule",
                message="Schedule contains zero scheduled arms",
                arm_ids=(),
            )
        )
        report = InvariantReport(False, checked_rules, tuple(violations))
        if raise_on_violation:
            raise InvariantViolationError(report.violations[0].message)
        return report

    by_id: dict[str, tuple[ScheduledArm, ValidatedArm]] = {}
    for s in scheduled_arms:
        if s.arm_id in by_id:
            violations.append(
                InvariantViolation(
                    code="duplicate_scheduled_arm",
                    message=f"Duplicate scheduled arm_id {s.arm_id!r}",
                    arm_ids=(s.arm_id,),
                )
            )
            continue
        try:
            v = _scheduled_to_validated(s, host_spec=host_spec)
        except ScheduleValidationError as exc:
            violations.append(
                InvariantViolation(
                    code="invalid_arm_reservation",
                    message=str(exc),
                    arm_ids=(s.arm_id,),
                    interval_s=(round_metric(s.start_s), round_metric(s.end_s)),
                )
            )
            continue
        if (
            not math.isfinite(s.start_s)
            or not math.isfinite(s.end_s)
            or s.start_s < -_EPS
            or s.end_s <= s.start_s + _EPS
            or abs((s.end_s - s.start_s) - s.duration_s) > _TIME_TOL
        ):
            violations.append(
                InvariantViolation(
                    code="invalid_time_interval",
                    message=(
                        f"Arm {s.arm_id!r} interval [{s.start_s}, {s.end_s}) inconsistent "
                        f"with duration_s={s.duration_s}"
                    ),
                    arm_ids=(s.arm_id,),
                    interval_s=(round_metric(s.start_s), round_metric(s.end_s)),
                )
            )
        by_id[s.arm_id] = (s, v)

    if arms_by_id is not None:
        expected_ids = set(arms_by_id.keys())
        actual_ids = {s.arm_id for s in scheduled_arms}
        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)
        if missing:
            violations.append(
                InvariantViolation(
                    code="missing_scheduled_arms",
                    message=f"Schedule omitted arms: {missing}",
                    arm_ids=tuple(missing),
                )
            )
        if extra:
            violations.append(
                InvariantViolation(
                    code="unexpected_scheduled_arms",
                    message=f"Schedule contains unexpected arms: {extra}",
                    arm_ids=tuple(extra),
                )
            )

    # Check explicit dependencies and paired ABBA sequential ordering.
    abba_members: dict[str, list[tuple[ScheduledArm, ValidatedArm]]] = {}
    for arm_id, (s, v) in sorted(by_id.items()):
        for dep_id in v.depends_on:
            if dep_id not in by_id:
                violations.append(
                    InvariantViolation(
                        code="missing_dependency",
                        message=f"Arm {arm_id!r} depends on unscheduled arm {dep_id!r}",
                        arm_ids=(arm_id, dep_id),
                    )
                )
                continue
            dep_s, _ = by_id[dep_id]
            if dep_s.end_s > s.start_s + _EPS:
                violations.append(
                    InvariantViolation(
                        code="dependency_order_violation",
                        message=(
                            f"Arm {arm_id!r} starts at {s.start_s}s before dependency "
                            f"{dep_id!r} finishes at {dep_s.end_s}s"
                        ),
                        arm_ids=(dep_id, arm_id),
                        interval_s=(round_metric(s.start_s), round_metric(dep_s.end_s)),
                    )
                )
        if s.abba_group:
            abba_members.setdefault(s.abba_group, []).append((s, v))

    for group_name, members in sorted(abba_members.items()):
        ordered = [m for m in members if m[0].abba_order is not None]
        if ordered and len(ordered) == len(members):
            ordered.sort(key=lambda m: int(m[0].abba_order or 0))
            for (prev_s, _), (next_s, _) in zip(ordered, ordered[1:]):
                if prev_s.end_s > next_s.start_s + _EPS:
                    violations.append(
                        InvariantViolation(
                            code="paired_abba_order_violation",
                            message=(
                                f"ABBA group {group_name!r} order violated: "
                                f"{prev_s.arm_id!r} ends at {prev_s.end_s}s after "
                                f"{next_s.arm_id!r} starts at {next_s.start_s}s"
                            ),
                            arm_ids=(prev_s.arm_id, next_s.arm_id),
                            interval_s=(round_metric(next_s.start_s), round_metric(prev_s.end_s)),
                        )
                    )

    # Pairwise overlap checks.
    items = [by_id[k] for k in sorted(by_id)]
    for idx, (s_a, v_a) in enumerate(items):
        for s_b, v_b in items[idx + 1 :]:
            if not _intervals_overlap(s_a.start_s, s_a.end_s, s_b.start_s, s_b.end_s):
                continue
            ov_iv = (
                round_metric(max(s_a.start_s, s_b.start_s)),
                round_metric(min(s_a.end_s, s_b.end_s)),
            )
            pair = (s_a.arm_id, s_b.arm_id)
            if v_a.requires_quiet_host or v_b.requires_quiet_host:
                violations.append(
                    InvariantViolation(
                        code="quiet_host_barrier_violation",
                        message=(
                            f"Quiet-host barrier violated between {s_a.arm_id!r} "
                            f"and {s_b.arm_id!r} on [{ov_iv[0]}, {ov_iv[1]})"
                        ),
                        arm_ids=pair,
                        interval_s=ov_iv,
                    )
                )
            if s_a.abba_group and s_a.abba_group == s_b.abba_group:
                violations.append(
                    InvariantViolation(
                        code="paired_abba_overlap",
                        message=(
                            f"Paired ABBA group {s_a.abba_group!r} arms {s_a.arm_id!r} "
                            f"and {s_b.arm_id!r} overlap on [{ov_iv[0]}, {ov_iv[1]})"
                        ),
                        arm_ids=pair,
                        interval_s=ov_iv,
                    )
                )
            shared_ports = sorted(v_a.ports & v_b.ports)
            if shared_ports:
                violations.append(
                    InvariantViolation(
                        code="port_collision",
                        message=f"Concurrent arms {pair} collide on TCP ports {shared_ports}",
                        arm_ids=pair,
                        interval_s=ov_iv,
                    )
                )
            shared_cpus = sorted(v_a.physical_cores & v_b.physical_cores)
            if shared_cpus:
                violations.append(
                    InvariantViolation(
                        code="cpu_set_collision",
                        message=(
                            f"Concurrent arms {pair} collide on folded physical CPU cores "
                            f"{shared_cpus}"
                        ),
                        arm_ids=pair,
                        interval_s=ov_iv,
                    )
                )
            shared_numa = sorted(v_a.numa_nodes & v_b.numa_nodes)
            if shared_numa:
                violations.append(
                    InvariantViolation(
                        code="numa_node_collision",
                        message=f"Concurrent arms {pair} collide on NUMA nodes {shared_numa}",
                        arm_ids=pair,
                        interval_s=ov_iv,
                    )
                )
            shared_gpus = sorted(v_a.gpu_devices & v_b.gpu_devices)
            if shared_gpus:
                violations.append(
                    InvariantViolation(
                        code="gpu_device_collision",
                        message=f"Concurrent arms {pair} collide on GPU devices {shared_gpus}",
                        arm_ids=pair,
                        interval_s=ov_iv,
                    )
                )

    # Sweep-line capacity checks across every sub-interval.
    entries = [(v, s.start_s, s.end_s) for s, v in items]
    boundaries = sorted(
        {round_metric(start) for _, start, _ in entries}
        | {round_metric(end) for _, _, end in entries}
    )
    for t0, t1 in zip(boundaries, boundaries[1:]):
        if t1 <= t0 + _EPS:
            continue
        mid = 0.5 * (t0 + t1)
        active = [
            v for v, s_start, s_end in entries if s_start <= mid + _EPS and s_end >= mid - _EPS
        ]
        if not active:
            continue
        active_ids = tuple(sorted(v.spec.arm_id for v in active))
        iv = (round_metric(t0), round_metric(t1))

        total_vram = sum(v.vram_gb for v in active)
        if total_vram > host_spec.total_vram_gb + _EPS:
            violations.append(
                InvariantViolation(
                    code="vram_overcommit",
                    message=(
                        f"Active VRAM {round_metric(total_vram)} GiB exceeds host VRAM "
                        f"{host_spec.total_vram_gb} GiB on [{iv[0]}, {iv[1]})"
                    ),
                    arm_ids=active_ids,
                    interval_s=iv,
                )
            )
        for gpu_id, cap in host_spec.gpu_vram_gb.items():
            gpu_vram = sum(v.vram_gb for v in active if gpu_id in v.gpu_devices)
            if gpu_vram > cap + _EPS:
                violations.append(
                    InvariantViolation(
                        code="vram_overcommit",
                        message=(
                            f"Active VRAM {round_metric(gpu_vram)} GiB on {gpu_id} exceeds "
                            f"device capacity {cap} GiB on [{iv[0]}, {iv[1]})"
                        ),
                        arm_ids=active_ids,
                        interval_s=iv,
                    )
                )

        total_ram = sum(v.ram_gb for v in active)
        if total_ram > host_spec.total_ram_gb + _EPS:
            violations.append(
                InvariantViolation(
                    code="ram_overcommit",
                    message=(
                        f"Active RAM {round_metric(total_ram)} GiB exceeds host RAM "
                        f"{host_spec.total_ram_gb} GiB on [{iv[0]}, {iv[1]})"
                    ),
                    arm_ids=active_ids,
                    interval_s=iv,
                )
            )
        for node_id, cap in host_spec.node_ram_gb.items():
            node_ram = sum(v.ram_by_node.get(node_id, 0.0) for v in active)
            if node_ram > cap + _EPS:
                violations.append(
                    InvariantViolation(
                        code="ram_node_overcommit",
                        message=(
                            f"Active RAM {round_metric(node_ram)} GiB on NUMA node {node_id} "
                            f"exceeds {cap} GiB on [{iv[0]}, {iv[1]})"
                        ),
                        arm_ids=active_ids,
                        interval_s=iv,
                    )
                )

    report = InvariantReport(
        valid=not violations,
        checked_rules=checked_rules,
        violations=tuple(violations),
    )
    if raise_on_violation and not report.valid:
        first = report.violations[0]
        if first.code in {"quiet_host_barrier_violation", "paired_abba_overlap", "paired_abba_order_violation"}:
            raise QuietHostViolationError(first.message)
        if first.code in {
            "port_collision",
            "cpu_set_collision",
            "numa_node_collision",
            "gpu_device_collision",
            "vram_overcommit",
            "ram_overcommit",
            "ram_node_overcommit",
        }:
            raise ResourceCollisionError(first.message)
        raise InvariantViolationError(first.message)
    return report


def plan_cross_fleet_schedule(
    arms: Sequence[ArmSpec],
    *,
    host_spec: HostTopology = DEFAULT_HOST_TOPOLOGY,
    campaign_id: str = "ev31-rebaseline-campaign",
) -> dict[str, Any]:
    """Pack heterogeneous rebaseline arms using deterministic LPT list scheduling.

    Ready arms (whose dependency and paired-ABBA predecessors have finished) are
    ranked by Longest Processing Time first ``(-duration_s, arm_id)`` and placed
    at the earliest event time ``t`` that satisfies quiet-host barriers, paired
    ABBA isolation, and disjoint port/CPU-set/NUMA-node/GPU/VRAM/RAM reservations.
    """
    validated, effective_deps = _prepare_campaign(arms, host_spec=host_spec)

    scheduled_map: dict[str, tuple[ValidatedArm, float, float]] = {}
    unscheduled: set[str] = set(validated.keys())
    current_t: float = 0.0

    while unscheduled:
        active = [
            (v, s_t, e_t)
            for v, s_t, e_t in scheduled_map.values()
            if e_t > current_t + _EPS
        ]
        ready = [
            validated[aid]
            for aid in unscheduled
            if all(
                dep in scheduled_map and scheduled_map[dep][2] <= current_t + _EPS
                for dep in effective_deps[aid]
            )
        ]
        # Deterministic Longest-Processing-Time-first (LPT) order.
        ready.sort(key=lambda v: (-v.duration_s, v.spec.arm_id))

        placed_any = False
        for candidate in ready:
            if _can_coexist(candidate, active, host_spec=host_spec):
                end_t = round_metric(current_t + candidate.duration_s)
                entry = (candidate, round_metric(current_t), end_t)
                scheduled_map[candidate.spec.arm_id] = entry
                unscheduled.remove(candidate.spec.arm_id)
                active.append(entry)
                placed_any = True

        if not unscheduled:
            break
        if not placed_any or active:
            next_times = [e_t for _, _, e_t in active if e_t > current_t + _EPS]
            if not next_times:
                raise ScheduleValidationError(
                    f"Scheduler stalled at t={current_t} with unscheduled arms {sorted(unscheduled)}"
                )
            current_t = min(next_times)

    entries = list(scheduled_map.values())
    scheduled_arms = sorted(
        (_to_scheduled_arm(v, s_t, e_t) for v, s_t, e_t in entries),
        key=lambda a: (a.start_s, a.end_s, a.arm_id),
    )

    invariant_report = check_schedule_invariants(
        scheduled_arms,
        arms_by_id={aid: v.spec for aid, v in validated.items()},
        host_spec=host_spec,
        raise_on_violation=True,
    )

    serial_makespan = round_metric(sum(a.duration_s for a in scheduled_arms))
    parallel_makespan = round_metric(max(a.end_s for a in scheduled_arms))
    speedup = round_metric(serial_makespan / parallel_makespan)
    time_saved = round_metric(serial_makespan - parallel_makespan)
    time_saved_pct = round_metric(100.0 * time_saved / serial_makespan)
    timeline = _sweep_intervals(entries)

    max_concurrency = max((iv["concurrency"] for iv in timeline), default=0)
    peak_vram = round_metric(max((iv["active_vram_gb"] for iv in timeline), default=0.0))
    peak_ram = round_metric(max((iv["active_ram_gb"] for iv in timeline), default=0.0))
    peak_cores = max((iv["active_physical_cores_count"] for iv in timeline), default=0)
    quiet_windows = [
        {
            "arm_id": a.arm_id,
            "start_s": a.start_s,
            "end_s": a.end_s,
            "duration_s": a.duration_s,
        }
        for a in scheduled_arms
        if a.requires_quiet_host
    ]

    has_quiet = any(a.requires_quiet_host for a in scheduled_arms)
    has_parallel = max_concurrency > 1
    if has_quiet and has_parallel:
        campaign_protocol_mode = "mixed_quiet_and_partitioned"
    elif has_quiet and not has_parallel:
        campaign_protocol_mode = "solo"
    elif has_parallel:
        campaign_protocol_mode = "partitioned"
    else:
        campaign_protocol_mode = "serial_partitioned"

    plan = {
        "contract_version": CONTRACT_VERSION,
        "campaign_id": campaign_id,
        "era": host_spec.era,
        "host_topology": {
            "host_model": host_spec.host_model,
            "physical_cores": host_spec.physical_cores,
            "logical_threads": host_spec.logical_threads,
            "numa_nodes": sorted(host_spec.numa_nodes),
            "node_ram_gb": {str(k): round_metric(v) for k, v in sorted(host_spec.node_ram_gb.items())},
            "total_ram_gb": host_spec.total_ram_gb,
            "gpu_vram_gb": {k: round_metric(v) for k, v in sorted(host_spec.gpu_vram_gb.items())},
            "total_vram_gb": host_spec.total_vram_gb,
            "canonical_partitions": {
                pid: {
                    "silicon_class": p.silicon_class,
                    "cpu_list": p.cpu_list,
                    "numa_nodes": list(p.numa_nodes),
                    "gpu_devices": list(p.gpu_devices),
                    "max_vram_gb": round_metric(p.max_vram_gb),
                    "max_ram_gb": round_metric(p.max_ram_gb),
                    "default_requires_quiet_host": p.default_requires_quiet_host,
                }
                for pid, p in CANONICAL_PARTITIONS.items()
            },
        },
        "scheduling_policy": "LPT_DETERMINISTIC_DISJOINT_NUMA",
        "protocol_mode": campaign_protocol_mode,
        "arm_count": len(scheduled_arms),
        "serial_makespan_s": serial_makespan,
        "parallel_makespan_s": parallel_makespan,
        "speedup_vs_serial": speedup,
        "time_saved_s": time_saved,
        "time_saved_pct": time_saved_pct,
        "max_concurrent_arms": max_concurrency,
        "peak_vram_gb": peak_vram,
        "peak_ram_gb": peak_ram,
        "peak_physical_cores": peak_cores,
        "quiet_host_windows": quiet_windows,
        "invariants": {
            "valid": invariant_report.valid,
            "checked_rules": list(invariant_report.checked_rules),
            "violations": [dataclasses.asdict(v) for v in invariant_report.violations],
        },
        "scheduled_arms": [
            {
                "arm_id": a.arm_id,
                "role": a.role,
                "partition_id": a.partition_id,
                "eval_mode": a.eval_mode,
                "protocol_mode": a.protocol_mode,
                "requires_quiet_host": a.requires_quiet_host,
                "start_s": a.start_s,
                "end_s": a.end_s,
                "duration_s": a.duration_s,
                "ports": list(a.ports),
                "cpu_list": a.cpu_list,
                "physical_cores_count": len(a.physical_cores),
                "numa_nodes": list(a.numa_nodes),
                "gpu_devices": list(a.gpu_devices),
                "vram_gb": a.vram_gb,
                "ram_gb": a.ram_gb,
                "ram_by_node": {str(k): round_metric(v) for k, v in sorted(a.ram_by_node.items())},
                "abba_group": a.abba_group,
                "abba_order": a.abba_order,
                "depends_on": list(a.depends_on),
                "model_name": a.model_name,
            }
            for a in scheduled_arms
        ],
        "concurrency_timeline": timeline,
    }
    return plan


def check_json_hygiene(payload: Any) -> list[str]:
    """Verify EV-31 JSON hygiene rules (no temp paths, 12-19d tokens, >6d floats, belief tags)."""
    issues: list[str] = []

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for key, val in obj.items():
                key_str = str(key)
                if "/tmp/" in key_str:
                    issues.append(f"{path}.{key_str}: contains '/tmp/' in key")
                _walk(val, f"{path}.{key_str}")
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(obj, bool):
            return
        elif isinstance(obj, int):
            if 10**11 <= abs(obj) < 10**19:
                issues.append(f"{path}: integer {obj} has 12-19 digits")
        elif isinstance(obj, float):
            if not math.isfinite(obj):
                issues.append(f"{path}: non-finite float {obj!r}")
            elif abs(obj - round(obj, _FLOAT_DECIMALS)) > 1e-12:
                issues.append(f"{path}: float {obj!r} exceeds 6 decimal places")
        elif isinstance(obj, str):
            if "/tmp/" in obj:
                issues.append(f"{path}: string contains '/tmp/'")
            if _LONG_DIGIT_TOKEN_RE.search(obj):
                issues.append(f"{path}: string contains 12-19 digit token")
            if _BELIEF_TAG_RE.search(obj):
                issues.append(f"{path}: string contains Vidya belief tag")

    _walk(payload, "$")
    return issues


def load_arms_from_json_payload(payload: Any) -> tuple[str, list[ArmSpec]]:
    """Decode a campaign JSON payload (``{"arms": [...]}`` or ``[...]``) into ``ArmSpec``s."""
    if isinstance(payload, list):
        campaign_id = "ev31-custom-campaign"
        raw_arms = payload
    elif isinstance(payload, dict) and isinstance(payload.get("arms"), list):
        campaign_id = str(payload.get("campaign_id") or "ev31-custom-campaign")
        raw_arms = payload["arms"]
    else:
        raise ScheduleValidationError(
            "Input JSON must be a list of arm specs or an object containing an 'arms' list"
        )

    arms: list[ArmSpec] = []
    for idx, item in enumerate(raw_arms):
        if not isinstance(item, dict):
            raise ScheduleValidationError(f"Arm entry #{idx} must be a JSON object")
        partition_id = item.get("partition_id")
        if partition_id in CANONICAL_PARTITIONS and "cpu_list" not in item:
            arms.append(
                make_arm_from_partition(
                    str(partition_id),
                    arm_id=str(item["arm_id"]),
                    role=str(item.get("role") or "eval_arm"),
                    duration_s=float(item["duration_s"]),
                    ram_gb=float(item["ram_gb"]),
                    port=int(item["port"]) if "port" in item else None,
                    vram_gb=float(item["vram_gb"]) if "vram_gb" in item else None,
                    eval_mode=str(item.get("eval_mode") or "non_timing"),
                    protocol_mode=item.get("protocol_mode"),
                    requires_quiet_host=item.get("requires_quiet_host"),
                    abba_group=item.get("abba_group"),
                    abba_order=item.get("abba_order"),
                    depends_on=tuple(item.get("depends_on") or ()),
                    extra_ports=tuple(item.get("extra_ports") or ()),
                    model_name=str(item.get("model_name") or ""),
                    notes=str(item.get("notes") or ""),
                )
            )
            continue

        raw_ram_by_node = item.get("ram_gb_by_node")
        ram_by_node = (
            {int(k): float(v) for k, v in raw_ram_by_node.items()}
            if isinstance(raw_ram_by_node, dict)
            else None
        )
        arms.append(
            ArmSpec(
                arm_id=str(item["arm_id"]),
                role=str(item.get("role") or "eval_arm"),
                partition_id=str(item.get("partition_id") or "custom"),
                port=int(item["port"]),
                extra_ports=tuple(int(p) for p in (item.get("extra_ports") or ())),
                cpu_list=str(item["cpu_list"]),
                numa_nodes=tuple(int(n) for n in item["numa_nodes"]),
                gpu_devices=tuple(str(g) for g in (item.get("gpu_devices") or ())),
                vram_gb=float(item.get("vram_gb", 0.0)),
                ram_gb=float(item["ram_gb"]),
                duration_s=float(item["duration_s"]),
                eval_mode=str(item.get("eval_mode") or "non_timing"),
                protocol_mode=str(item.get("protocol_mode") or "partitioned"),
                requires_quiet_host=bool(item.get("requires_quiet_host", False)),
                abba_group=item.get("abba_group"),
                abba_order=item.get("abba_order"),
                depends_on=tuple(str(d) for d in (item.get("depends_on") or ())),
                ram_gb_by_node=ram_by_node,
                model_name=str(item.get("model_name") or ""),
                notes=str(item.get("notes") or ""),
            )
        )
    return campaign_id, arms


def build_reference_rebaseline_campaign() -> list[ArmSpec]:
    """Canonical EV-31 heterogeneous rebaseline campaign across all EPYC 9655 + MI210 partitions."""
    return [
        make_arm_from_partition(
            "cpu_full_96t",
            arm_id="arm_cpu_full_96t_rebaseline",
            role="architect_general",
            port=8070,
            ram_gb=384.0,
            duration_s=600.0,
            eval_mode="timing_quiet",
            protocol_mode="solo",
            requires_quiet_host=True,
            model_name="DeepSeek-V4-Q4_K_M-96T",
            notes="Whole-host 96T quiet-host rebaseline barrier",
        ),
        make_arm_from_partition(
            "mi210_node0_0_15",
            arm_id="arm_mi210_100pct_vram_rebaseline",
            role="architect_critic",
            port=8083,
            vram_gb=64.0,
            ram_gb=64.0,
            duration_s=420.0,
            eval_mode="timing_partitioned",
            protocol_mode="partitioned",
            model_name="Qwen3.8-27B-Q8_0+DFlash2",
            notes="MI210 100%-VRAM + Node 0 host lane 0-15",
        ),
        make_arm_from_partition(
            "cpu_node1_24_47",
            arm_id="arm_cpu_q1_24t_rebaseline",
            role="worker_general",
            port=8085,
            ram_gb=96.0,
            duration_s=360.0,
            eval_mode="timing_partitioned",
            protocol_mode="partitioned",
            model_name="Qwen3.8-Flash-Next-IQ4_XS-24T",
            notes="CPU quarter 24T on NUMA Node 1 cores 24-47",
        ),
        make_arm_from_partition(
            "cpu_nodes23_48_95",
            arm_id="arm_cpu_half23_48t_rebaseline",
            role="frontdoor",
            port=8086,
            ram_gb=192.0,
            duration_s=300.0,
            eval_mode="timing_partitioned",
            protocol_mode="partitioned",
            model_name="Qwen3.6-35B-A3B-Q8_0-48T",
            notes="CPU half 48T on NUMA Nodes 2+3 cores 48-95",
        ),
        make_arm_from_partition(
            "cpu_node0_16_23",
            arm_id="arm_cpu_node0_tail_eval",
            role="eval_harness",
            port=8084,
            ram_gb=32.0,
            duration_s=180.0,
            eval_mode="non_timing",
            protocol_mode="partitioned",
            model_name="NonTiming-Verifier-8T",
            notes="Serialized behind MI210 on Node 0 because both reserve NUMA Node 0",
        ),
        make_arm_from_partition(
            "cpu_node1_24_47",
            arm_id="arm_abba_q1_A1",
            role="worker_abba_anchor",
            port=8091,
            ram_gb=64.0,
            duration_s=90.0,
            eval_mode="paired_abba",
            protocol_mode="paired_abba",
            abba_group="abba_q1_placement",
            abba_order=0,
            model_name="A3B-Q8_0-Node1-A1",
        ),
        make_arm_from_partition(
            "cpu_node1_24_47",
            arm_id="arm_abba_q1_B1",
            role="worker_abba_candidate",
            port=8092,
            ram_gb=64.0,
            duration_s=90.0,
            eval_mode="paired_abba",
            protocol_mode="paired_abba",
            abba_group="abba_q1_placement",
            abba_order=1,
            model_name="A3B-Q8_0-Node1-B1",
        ),
        make_arm_from_partition(
            "cpu_node1_24_47",
            arm_id="arm_abba_q1_B2",
            role="worker_abba_candidate",
            port=8093,
            ram_gb=64.0,
            duration_s=90.0,
            eval_mode="paired_abba",
            protocol_mode="paired_abba",
            abba_group="abba_q1_placement",
            abba_order=2,
            model_name="A3B-Q8_0-Node1-B2",
        ),
        make_arm_from_partition(
            "cpu_node1_24_47",
            arm_id="arm_abba_q1_A2",
            role="worker_abba_anchor",
            port=8094,
            ram_gb=64.0,
            duration_s=90.0,
            eval_mode="paired_abba",
            protocol_mode="paired_abba",
            abba_group="abba_q1_placement",
            abba_order=3,
            model_name="A3B-Q8_0-Node1-A2",
        ),
    ]


def _run_negative_guard_probes() -> dict[str, Any]:
    """Execute fail-closed negative collision probes for --self-test."""
    base_gpu = _to_scheduled_arm(
        validate_arm_spec(
            make_arm_from_partition(
                "mi210_node0_0_15",
                arm_id="probe_gpu",
                role="gpu",
                duration_s=100.0,
                ram_gb=64.0,
                vram_gb=48.0,
                port=8083,
            )
        ),
        0.0,
        100.0,
    )
    probe_results: dict[str, dict[str, Any]] = {}

    def _expect_refusal(name: str, scheduled: Sequence[ScheduledArm]) -> None:
        rep = check_schedule_invariants(scheduled, raise_on_violation=False)
        if rep.valid:
            raise AssertionError(f"Negative probe {name!r} unexpectedly passed invariants")
        probe_results[name] = {
            "refused": True,
            "violation_codes": sorted({v.code for v in rep.violations}),
        }

    # 1. Node 0 NUMA collision (MI210 + Node 0 0-15 vs Node 0 16-23 concurrent)
    n0_tail = _to_scheduled_arm(
        validate_arm_spec(
            make_arm_from_partition(
                "cpu_node0_16_23",
                arm_id="probe_n0_tail",
                role="cpu",
                duration_s=50.0,
                ram_gb=32.0,
                port=8084,
            )
        ),
        0.0,
        50.0,
    )
    _expect_refusal("numa_node0_overlap", [base_gpu, n0_tail])

    # 2. Port collision across NUMA-disjoint arms
    q1_port_clash = _to_scheduled_arm(
        validate_arm_spec(
            make_arm_from_partition(
                "cpu_node1_24_47",
                arm_id="probe_port_clash",
                role="cpu",
                duration_s=50.0,
                ram_gb=64.0,
                port=8083,
            )
        ),
        0.0,
        50.0,
    )
    _expect_refusal("port_collision", [base_gpu, q1_port_clash])

    # 3. CPU SMT sibling collision (24 vs 120 both fold to physical core 24)
    smt_a = _to_scheduled_arm(
        validate_arm_spec(
            ArmSpec(
                arm_id="probe_smt_a",
                role="cpu",
                partition_id="custom",
                port=8101,
                cpu_list="24-35",
                numa_nodes=(1,),
                ram_gb=32.0,
                duration_s=50.0,
            )
        ),
        0.0,
        50.0,
    )
    smt_b = _to_scheduled_arm(
        validate_arm_spec(
            ArmSpec(
                arm_id="probe_smt_b",
                role="cpu",
                partition_id="custom",
                port=8102,
                cpu_list="120-131",
                numa_nodes=(1,),
                ram_gb=32.0,
                duration_s=50.0,
            )
        ),
        0.0,
        50.0,
    )
    _expect_refusal("cpu_smt_collision", [smt_a, smt_b])

    # 4. VRAM overcommit / GPU collision
    gpu_b = _to_scheduled_arm(
        validate_arm_spec(
            ArmSpec(
                arm_id="probe_gpu_b",
                role="gpu",
                partition_id="custom",
                port=8103,
                cpu_list="24-31",
                numa_nodes=(1,),
                gpu_devices=("mi210_0",),
                vram_gb=32.0,
                ram_gb=32.0,
                duration_s=50.0,
            )
        ),
        0.0,
        50.0,
    )
    _expect_refusal("vram_and_gpu_collision", [base_gpu, gpu_b])

    # 5. Quiet-host barrier violation
    quiet_96t = _to_scheduled_arm(
        validate_arm_spec(
            make_arm_from_partition(
                "cpu_full_96t",
                arm_id="probe_quiet_96t",
                role="cpu",
                duration_s=100.0,
                ram_gb=256.0,
                port=8070,
                requires_quiet_host=True,
            )
        ),
        0.0,
        100.0,
    )
    _expect_refusal("quiet_host_barrier", [quiet_96t, q1_port_clash])

    # 6. RAM overcommit refused upfront
    try:
        validate_arm_spec(
            make_arm_from_partition(
                "cpu_node1_24_47",
                arm_id="probe_ram_over",
                role="cpu",
                duration_s=50.0,
                ram_gb=400.0,
                port=8104,
            )
        )
    except ResourceCollisionError:
        probe_results["ram_node_overcommit"] = {
            "refused": True,
            "violation_codes": ["ram_node_overcommit"],
        }
    else:
        raise AssertionError("Negative probe 'ram_node_overcommit' was not refused")

    return probe_results


def run_self_test() -> dict[str, Any]:
    """Execute the deterministic EV-31 self-test across heterogeneous + quiet-host arms."""
    arms = build_reference_rebaseline_campaign()
    plan_full = plan_cross_fleet_schedule(
        arms, campaign_id="ev31-reference-heterogeneous-rebaseline"
    )

    # Also compute the pure partitioned 3-way parallel fleet slice (MI210 || 24T || 48T + N0-tail).
    partitioned_arms = [
        a for a in arms if not a.requires_quiet_host and a.abba_group is None
    ]
    plan_partitioned = plan_cross_fleet_schedule(
        partitioned_arms, campaign_id="ev31-partitioned-4shape-slice"
    )
    negative_probes = _run_negative_guard_probes()

    result = {
        "contract_version": CONTRACT_VERSION,
        "self_test_passed": True,
        "era": ERA_ID,
        "reference_campaign": plan_full,
        "partitioned_slice_summary": {
            "campaign_id": plan_partitioned["campaign_id"],
            "arm_count": plan_partitioned["arm_count"],
            "serial_makespan_s": plan_partitioned["serial_makespan_s"],
            "parallel_makespan_s": plan_partitioned["parallel_makespan_s"],
            "speedup_vs_serial": plan_partitioned["speedup_vs_serial"],
            "max_concurrent_arms": plan_partitioned["max_concurrent_arms"],
            "invariants_valid": plan_partitioned["invariants"]["valid"],
        },
        "negative_guard_probes": negative_probes,
        "hygiene_issues": [],
    }
    hygiene_issues = check_json_hygiene(result)
    if hygiene_issues:
        raise ScheduleValidationError(f"JSON hygiene check failed: {hygiene_issues}")
    return result


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EV-31 Cross-Fleet Arm-Parallelism Rebaseline Scheduler"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic EV-31 scheduler self-test & negative collision probes.",
    )
    mode.add_argument(
        "--plan-json",
        type=str,
        help="Path to campaign JSON file (or '-' for stdin) to schedule with LPT.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for hygiene-checked JSON output.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.self_test:
            payload = run_self_test()
        else:
            if args.plan_json == "-":
                raw = json.load(sys.stdin)
            else:
                raw = json.loads(Path(args.plan_json).read_text(encoding="utf-8"))
            campaign_id, arms = load_arms_from_json_payload(raw)
            payload = plan_cross_fleet_schedule(arms, campaign_id=campaign_id)
            issues = check_json_hygiene(payload)
            if issues:
                raise ScheduleValidationError(f"JSON hygiene check failed: {issues}")
    except (ScheduleValidationError, json.JSONDecodeError, OSError, KeyError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 2

    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
