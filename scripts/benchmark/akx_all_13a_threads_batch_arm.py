#!/usr/bin/env python3
"""AKX-ALL-13a Decoupled `-tb` (`threads_batch`) Runtime Arm Planner & CLI Validator.

Standalone harness helper strictly OUTSIDE ``scripts/kernel_rnd/autokernel/loop/``.
Defines typed ``ThreadsBatchRuntimeArm`` enforcing EPYC 9655 (E22 DDR5-5600 NPS4)
physical-core, NUMA-boundary, and E22 ``--no-mmap`` + ``--interleave`` invariants,
validates raw ``llama-server`` / ``llama-bench`` CLI argvs, and emits reproducible
launch commands and paired ABBA experiment manifests for Q38FN 48T/96T
(``-t 48 -tb 96`` vs ``-t 48 -tb 48``).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Sequence

ERA_ID = "E22-cpu-membw-ddr5-5600-20261129"
PHYSICAL_CORE_COUNT = 96
CORES_PER_NUMA_NODE = 24
NUMA_NODE_COUNT = 4

VALID_KV_TYPES: frozenset[str] = frozenset(
    {"f32", "f16", "bf16", "q8_0", "q5_0", "q5_1", "q4_0", "q4_1", "iq4_nl"}
)
VALID_FA_MODES: frozenset[str] = frozenset({"on", "off", "auto"})

DEFAULT_CPU_BINARY = "/mnt/raid0/llm/kernels/production/cpu/llama-server"
DEFAULT_CPU_BENCH_BINARY = "/mnt/raid0/llm/kernels/production/cpu/llama-bench"
DEFAULT_Q38FN_MODEL = (
    "/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/"
    "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"
)
DEFAULT_Q38FN_DRAFT = (
    "/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/"
    "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
)

_NUMA_RE = re.compile(
    r"^--(?:interleave=(all|[0-3](?:-[0-3])?(?:,[0-3](?:-[0-3])?)*)|"
    r"membind=([0-3](?:-[0-3])?(?:,[0-3](?:-[0-3])?)*))$"
)


class ArmInvariantError(ValueError):
    """Raised when a ThreadsBatchRuntimeArm or CLI argv violates E22 invariants."""


def parse_cpu_list(cpu_list: str, *, physical_only: bool = True) -> tuple[int, ...]:
    """Parse a Linux ``taskset -c`` CPU list and enforce physical-core invariants."""
    if not isinstance(cpu_list, str) or not cpu_list.strip():
        raise ArmInvariantError("cpu_list must be a non-empty range string")
    cpus: list[int] = []
    seen: set[int] = set()
    for token in cpu_list.split(","):
        part = token.strip()
        if not part:
            raise ArmInvariantError(f"empty range token in cpu_list={cpu_list!r}")
        if "-" in part:
            bounds = part.split("-")
            if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                raise ArmInvariantError(f"invalid CPU range {part!r} in cpu_list={cpu_list!r}")
            start, end = int(bounds[0]), int(bounds[1])
            if start > end:
                raise ArmInvariantError(f"descending CPU range {part!r} in cpu_list={cpu_list!r}")
            seq = range(start, end + 1)
        else:
            if not part.isdigit():
                raise ArmInvariantError(f"invalid CPU id {part!r} in cpu_list={cpu_list!r}")
            seq = (int(part),)
        for cpu in seq:
            if cpu < 0 or cpu >= PHYSICAL_CORE_COUNT * 2:
                raise ArmInvariantError(f"CPU id {cpu} out of range 0..{PHYSICAL_CORE_COUNT * 2 - 1}")
            if physical_only and cpu >= PHYSICAL_CORE_COUNT:
                raise ArmInvariantError(
                    f"CPU id {cpu} is an SMT sibling (>= {PHYSICAL_CORE_COUNT}); physical cores 0..95 required"
                )
            if cpu in seen:
                raise ArmInvariantError(f"duplicate CPU id {cpu} in cpu_list={cpu_list!r}")
            seen.add(cpu)
            cpus.append(cpu)
    if not cpus:
        raise ArmInvariantError("cpu_list resolved to zero CPUs")
    return tuple(cpus)


def cpu_spanned_numa_nodes(cpus: Sequence[int]) -> tuple[int, ...]:
    """Return sorted EPYC 9655 NPS4 NUMA node IDs (0..3) spanned by ``cpus``."""
    nodes = sorted({(cpu % PHYSICAL_CORE_COUNT) // CORES_PER_NUMA_NODE for cpu in cpus})
    return tuple(nodes)


def parse_numa_policy(policy: str | None) -> tuple[str | None, tuple[int, ...]]:
    """Validate canonical ``numactl`` policy and return ``(mode, node_tuple)``."""
    if policy is None:
        return None, ()
    if not isinstance(policy, str) or not policy.strip():
        raise ArmInvariantError("numa_policy must be None or a valid --interleave/--membind flag")
    m = _NUMA_RE.fullmatch(policy.strip())
    if not m:
        raise ArmInvariantError(
            f"invalid numa_policy {policy!r}; expected --interleave=all|<nodes> or --membind=<nodes>"
        )
    if m.group(1) is not None:
        mode = "interleave"
        spec = m.group(1)
    else:
        mode = "membind"
        spec = m.group(2)

    if spec == "all":
        return mode, tuple(range(NUMA_NODE_COUNT))

    nodes: set[int] = set()
    for part in spec.split(","):
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ArmInvariantError(f"descending node range in numa_policy={policy!r}")
            nodes.update(range(lo, hi + 1))
        else:
            nodes.add(int(part))
    return mode, tuple(sorted(nodes))


def normalize_iqk_fa(value: bool | str) -> bool:
    """Coerce bool or ``'on'/'off'`` string for ``--cpu-iqk-fa``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"on", "1", "true"}:
            return True
        if low in {"off", "0", "false"}:
            return False
    raise ArmInvariantError(f"iqk_fa must be bool or 'on'/'off', got {value!r}")


@dataclass(frozen=True)
class ThreadsBatchRuntimeArm:
    """Typed AKX-ALL-13a runtime arm with decoupled ``-tb`` (``tb_prefill``)."""

    t_decode: int
    tb_prefill: int
    ubatch: int
    ctk: str
    ctv: str
    iqk_fa: bool
    no_mmap: bool
    numa_policy: str | None
    cpu_list: str = "0-95"
    batch: int = 2048
    ctx: int = 262144
    np: int = 1
    fa: str = "on"
    ngl: int = 0
    device: str = "none"
    arm_id: str = ""
    allow_interleave_no_mmap_override: bool = False

    def __post_init__(self) -> None:
        # Normalize iqk_fa if passed as 'on'/'off'
        iqk_norm = normalize_iqk_fa(self.iqk_fa)
        object.__setattr__(self, "iqk_fa", iqk_norm)

        for field_name in ("t_decode", "tb_prefill", "ubatch", "batch", "ctx", "np"):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ArmInvariantError(f"{field_name} must be a positive integer, got {val!r}")

        if isinstance(self.ngl, bool) or not isinstance(self.ngl, int) or self.ngl < 0:
            raise ArmInvariantError(f"ngl must be a non-negative integer, got {self.ngl!r}")

        if self.ubatch > self.batch:
            raise ArmInvariantError(
                f"ubatch ({self.ubatch}) must not exceed batch ({self.batch})"
            )

        if self.ctk not in VALID_KV_TYPES:
            raise ArmInvariantError(f"unsupported ctk={self.ctk!r}; expected one of {sorted(VALID_KV_TYPES)}")
        if self.ctv not in VALID_KV_TYPES:
            raise ArmInvariantError(f"unsupported ctv={self.ctv!r}; expected one of {sorted(VALID_KV_TYPES)}")
        if self.fa not in VALID_FA_MODES:
            raise ArmInvariantError(f"unsupported fa={self.fa!r}; expected one of {sorted(VALID_FA_MODES)}")

        cpus = parse_cpu_list(self.cpu_list, physical_only=True)
        allocated_cores = len(cpus)

        if self.tb_prefill < self.t_decode:
            raise ArmInvariantError(
                f"tb_prefill ({self.tb_prefill}) must be >= t_decode ({self.t_decode})"
            )
        if self.tb_prefill > allocated_cores:
            raise ArmInvariantError(
                f"tb_prefill ({self.tb_prefill}) exceeds allocated_cores ({allocated_cores}) from cpu_list={self.cpu_list!r}"
            )

        spanned_nodes = cpu_spanned_numa_nodes(cpus)
        numa_mode, numa_nodes = parse_numa_policy(self.numa_policy)

        if len(spanned_nodes) > 1 and numa_mode is None:
            raise ArmInvariantError(
                f"cpu_list={self.cpu_list!r} spans multiple NUMA nodes {spanned_nodes}; "
                "explicit numa_policy (--interleave=... or --membind=...) is required"
            )

        if numa_mode == "membind" and not set(spanned_nodes).issubset(set(numa_nodes)):
            raise ArmInvariantError(
                f"NUMA boundary violation: cpu_list={self.cpu_list!r} spans nodes {spanned_nodes} "
                f"outside --membind={','.join(map(str, numa_nodes))}"
            )

        # E22 --no-mmap + --interleave guard (POST1129-NUMA-TOPOLOGY-NODES23.json, 4adf95249):
        # On E22 (DDR5-5600 + DF channel interleave), Linux page-cache mmap defeats
        # numactl --interleave (-36% to -53% on A3B/Q38FN) by pinning weights to a single node.
        # Multi-node --interleave therefore REQUIRES --no-mmap (no_mmap=True) by default
        # unless explicitly overridden (allow_interleave_no_mmap_override=True) after
        # preflight_membw.sh --reclaim-stale-cache + interleaved page-cache warm.
        if numa_mode == "interleave" and not self.no_mmap and not self.allow_interleave_no_mmap_override:
            raise ArmInvariantError(
                f"E22 --no-mmap + --interleave guard: numa_policy={self.numa_policy!r} with "
                "no_mmap=False is disallowed on E22 by default (Linux page-cache mmap defeats "
                "numactl --interleave; pass --no-mmap or explicit override after cache reclaim)"
            )

    @property
    def allocated_cores(self) -> int:
        return len(parse_cpu_list(self.cpu_list, physical_only=True))

    @property
    def spanned_numa_nodes(self) -> tuple[int, ...]:
        return cpu_spanned_numa_nodes(parse_cpu_list(self.cpu_list, physical_only=True))

    @property
    def is_decoupled_tb(self) -> bool:
        return self.tb_prefill != self.t_decode

    @property
    def iqk_fa_flag(self) -> str:
        return "on" if self.iqk_fa else "off"

    @property
    def arm_digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["allocated_cores"] = self.allocated_cores
        d["spanned_numa_nodes"] = list(self.spanned_numa_nodes)
        d["is_decoupled_tb"] = self.is_decoupled_tb
        return d

    def to_llama_server_argv(
        self,
        *,
        binary_path: str = DEFAULT_CPU_BINARY,
        model_path: str = DEFAULT_Q38FN_MODEL,
        draft_model_path: str | None = DEFAULT_Q38FN_DRAFT,
        port: int = 8074,
        spec_type: str = "draft-mtp",
        spec_draft_n_max: int = 4,
        spec_draft_p_min: float = 0.5,
        host: str = "127.0.0.1",
    ) -> list[str]:
        """Emit reproducible ``llama-server`` argv with numactl/taskset wrapper."""
        argv: list[str] = []
        if self.numa_policy is not None:
            argv.extend(["numactl", self.numa_policy, "--"])
        argv.extend(["taskset", "-c", self.cpu_list])
        argv.extend(
            [
                binary_path,
                "-m",
                model_path,
                "-ngl",
                str(self.ngl),
                "-dev",
                self.device,
                "-np",
                str(self.np),
                "-c",
                str(self.ctx),
                "-t",
                str(self.t_decode),
                "-tb",
                str(self.tb_prefill),
                "-b",
                str(self.batch),
                "-ub",
                str(self.ubatch),
                "-ctk",
                self.ctk,
                "-ctv",
                self.ctv,
                "-fa",
                self.fa,
                "--cpu-iqk-fa",
                self.iqk_fa_flag,
            ]
        )
        if self.no_mmap:
            argv.append("--no-mmap")
        if draft_model_path:
            argv.extend(
                [
                    "-md",
                    draft_model_path,
                    "--spec-type",
                    spec_type,
                    "--spec-draft-n-max",
                    str(spec_draft_n_max),
                    "--spec-draft-p-min",
                    str(spec_draft_p_min),
                ]
            )
        argv.extend(["--host", host, "--port", str(port), "--metrics", "--slots"])
        return argv

    def to_llama_bench_argv(
        self,
        *,
        binary_path: str = DEFAULT_CPU_BENCH_BINARY,
        model_path: str = DEFAULT_Q38FN_MODEL,
        prompt_depth: int = 1024,
        n_gen: int = 128,
        reps: int = 3,
        allow_phase_split: bool = False,
    ) -> list[str]:
        """Emit reproducible ``llama-bench`` argv.

        ``llama-bench`` exposes ``-t`` but has no separate ``-tb`` flag, so a
        decoupled arm (``tb_prefill != t_decode``) raises ``ArmInvariantError``
        unless ``allow_phase_split=True`` (or use ``to_llama_bench_phase_split_argvs``).
        """
        if self.is_decoupled_tb and not allow_phase_split:
            raise ArmInvariantError(
                f"llama-bench has no -tb flag and cannot express decoupled -t {self.t_decode} "
                f"-tb {self.tb_prefill} in a single invocation; use to_llama_server_argv() or "
                "to_llama_bench_phase_split_argvs()"
            )
        return self._build_single_bench_argv(
            binary_path=binary_path,
            model_path=model_path,
            threads=self.t_decode,
            prompt_depth=prompt_depth,
            n_gen=n_gen,
            reps=reps,
        )

    def to_llama_bench_phase_split_argvs(
        self,
        *,
        binary_path: str = DEFAULT_CPU_BENCH_BINARY,
        model_path: str = DEFAULT_Q38FN_MODEL,
        prompt_depth: int = 1024,
        n_gen: int = 128,
        reps: int = 3,
    ) -> dict[str, Any]:
        """Emit phase-split ``llama-bench`` argvs (prefill ``-t tb -n 0``, decode ``-t t -p 0``)."""
        return {
            "mode": "phase_split_no_tb_flag",
            "note": "llama-bench lacks -tb; prefill uses tb_prefill with -n 0, decode uses t_decode with -p 0. Use llama-server for coupled e2e/MTP.",
            "prefill_argv": self._build_single_bench_argv(
                binary_path=binary_path,
                model_path=model_path,
                threads=self.tb_prefill,
                prompt_depth=prompt_depth,
                n_gen=0,
                reps=reps,
            ),
            "decode_argv": self._build_single_bench_argv(
                binary_path=binary_path,
                model_path=model_path,
                threads=self.t_decode,
                prompt_depth=0,
                n_gen=n_gen,
                reps=reps,
            ),
        }

    def _build_single_bench_argv(
        self,
        *,
        binary_path: str,
        model_path: str,
        threads: int,
        prompt_depth: int,
        n_gen: int,
        reps: int,
    ) -> list[str]:
        argv: list[str] = []
        if self.numa_policy is not None:
            argv.extend(["numactl", self.numa_policy, "--"])
        argv.extend(["taskset", "-c", self.cpu_list])
        argv.extend(
            [
                binary_path,
                "-m",
                model_path,
                "-ngl",
                str(self.ngl),
                "-t",
                str(threads),
                "-b",
                str(self.batch),
                "-ub",
                str(self.ubatch),
                "-ctk",
                self.ctk,
                "-ctv",
                self.ctv,
                "-fa",
                self.fa,
                "-mmp",
                "0" if self.no_mmap else "1",
                "-p",
                str(prompt_depth),
                "-n",
                str(n_gen),
                "-r",
                str(reps),
            ]
        )
        return argv


def validate_cli_argv(
    argv: Sequence[str],
    *,
    allow_interleave_no_mmap_override: bool = False,
) -> ThreadsBatchRuntimeArm:
    """Parse a raw ``llama-server`` or ``llama-bench`` argv and enforce all E22 invariants."""
    tokens = list(argv)
    if not tokens:
        raise ArmInvariantError("argv must not be empty")

    numa_policy: str | None = None
    cpu_list: str | None = None
    t_decode: int | None = None
    tb_prefill: int | None = None
    ubatch: int = 512
    batch: int = 2048
    ctx: int = 262144
    np_slots: int = 1
    ctk: str = "f16"
    ctv: str = "f16"
    fa: str = "on"
    ngl: int = 0
    device: str = "none"
    iqk_fa: bool = True
    no_mmap: bool = False
    is_bench = any(Path(tok).name == "llama-bench" for tok in tokens)

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "numactl":
            i += 1
            while i < len(tokens) and tokens[i] != "--":
                if tokens[i].startswith("--interleave=") or tokens[i].startswith("--membind="):
                    numa_policy = tokens[i]
                i += 1
            i += 1
            continue
        if tok == "taskset":
            if i + 2 >= len(tokens) or tokens[i + 1] != "-c":
                raise ArmInvariantError("taskset wrapper must use 'taskset -c <cpu_list>'")
            cpu_list = tokens[i + 2]
            i += 3
            continue

        def _next_val(flag: str) -> str:
            nonlocal i
            if i + 1 >= len(tokens):
                raise ArmInvariantError(f"missing value after {flag}")
            i += 1
            return tokens[i]

        if tok in {"-t", "--threads"}:
            t_decode = int(_next_val(tok))
        elif tok in {"-tb", "--threads-batch"}:
            tb_prefill = int(_next_val(tok))
        elif tok in {"-ub", "--ubatch-size"}:
            ubatch = int(_next_val(tok))
        elif tok in {"-b", "--batch-size"}:
            batch = int(_next_val(tok))
        elif tok in {"-c", "--ctx-size"}:
            ctx = int(_next_val(tok))
        elif tok in {"-np", "--parallel"}:
            np_slots = int(_next_val(tok))
        elif tok in {"-ctk", "--cache-type-k"}:
            ctk = _next_val(tok)
        elif tok in {"-ctv", "--cache-type-v"}:
            ctv = _next_val(tok)
        elif tok in {"-fa", "--flash-attn"}:
            fa = _next_val(tok)
        elif tok in {"-ngl", "--n-gpu-layers"}:
            ngl = int(_next_val(tok))
        elif tok in {"-dev", "--device"}:
            device = _next_val(tok)
        elif tok == "--cpu-iqk-fa":
            iqk_fa = normalize_iqk_fa(_next_val(tok))
        elif tok == "--no-mmap":
            no_mmap = True
        elif tok == "--mmap":
            no_mmap = False
        elif tok in {"-mmp"}:
            mmp_val = _next_val(tok)
            if mmp_val == "0":
                no_mmap = True
            elif mmp_val == "1":
                no_mmap = False
            else:
                raise ArmInvariantError(f"invalid -mmp value {mmp_val!r}; expected '0' or '1'")
        i += 1

    if cpu_list is None:
        raise ArmInvariantError("CLI argv must include 'taskset -c <cpu_list>' pinning")
    if t_decode is None:
        raise ArmInvariantError("CLI argv must include '-t <t_decode>'")
    if is_bench and tb_prefill is not None:
        raise ArmInvariantError("llama-bench does not support -tb/--threads-batch")
    if tb_prefill is None:
        tb_prefill = t_decode

    return ThreadsBatchRuntimeArm(
        t_decode=t_decode,
        tb_prefill=tb_prefill,
        ubatch=ubatch,
        ctk=ctk,
        ctv=ctv,
        iqk_fa=iqk_fa,
        no_mmap=no_mmap,
        numa_policy=numa_policy,
        cpu_list=cpu_list,
        batch=batch,
        ctx=ctx,
        np=np_slots,
        fa=fa,
        ngl=ngl,
        device=device,
        allow_interleave_no_mmap_override=allow_interleave_no_mmap_override,
    )


def build_q38fn_abba_manifest(
    *,
    binary_path: str = DEFAULT_CPU_BINARY,
    bench_binary_path: str = DEFAULT_CPU_BENCH_BINARY,
    model_path: str = DEFAULT_Q38FN_MODEL,
    draft_model_path: str = DEFAULT_Q38FN_DRAFT,
    rounds: int = 3,
    depths: Sequence[int] = (1024, 8192, 32768),
    port_a: int = 18074,
    port_b: int = 18075,
) -> dict[str, Any]:
    """Build a paired ABBA experiment manifest for Q38FN 48T/96T (``-t 48 -tb 96`` vs ``-t 48 -tb 48``)."""
    arm_a = ThreadsBatchRuntimeArm(
        arm_id="q38fn_t48_tb48_baseline",
        t_decode=48,
        tb_prefill=48,
        ubatch=2048,
        ctk="f16",
        ctv="f16",
        iqk_fa=False,
        no_mmap=True,
        numa_policy="--interleave=all",
        cpu_list="0-95",
        batch=2048,
        ctx=262144,
        np=1,
    )
    arm_b = ThreadsBatchRuntimeArm(
        arm_id="q38fn_t48_tb96_treatment",
        t_decode=48,
        tb_prefill=96,
        ubatch=2048,
        ctk="f16",
        ctv="f16",
        iqk_fa=False,
        no_mmap=True,
        numa_policy="--interleave=all",
        cpu_list="0-95",
        batch=2048,
        ctx=262144,
        np=1,
    )

    # Validate emitted server argvs round-trip through validate_cli_argv
    argv_a = arm_a.to_llama_server_argv(
        binary_path=binary_path,
        model_path=model_path,
        draft_model_path=draft_model_path,
        port=port_a,
    )
    argv_b = arm_b.to_llama_server_argv(
        binary_path=binary_path,
        model_path=model_path,
        draft_model_path=draft_model_path,
        port=port_b,
    )
    validate_cli_argv(argv_a)
    validate_cli_argv(argv_b)

    schedule: list[dict[str, Any]] = []
    cell_idx = 0
    for r in range(1, rounds + 1):
        for depth in depths:
            for label in ("A", "B", "B", "A"):
                cell_idx += 1
                arm = arm_a if label == "A" else arm_b
                schedule.append(
                    {
                        "cell_index": cell_idx,
                        "round": r,
                        "depth_tokens": int(depth),
                        "arm_label": label,
                        "arm_id": arm.arm_id,
                        "t_decode": arm.t_decode,
                        "tb_prefill": arm.tb_prefill,
                        "fresh_server_per_cell": True,
                    }
                )

    return {
        "schema": "epyc.akx_all_13a.abba_manifest.v1",
        "task_id": "AKX-ALL-13a",
        "era": ERA_ID,
        "model": "Qwen3.8-Flash-Next-UD-IQ4_XS",
        "draft_model": "mtp-Qwen3.8-Flash-Next-shared-Q8_0",
        "topology": {
            "host": "EPYC 9655 NPS4",
            "allocated_cores": 96,
            "cpu_list": "0-95",
            "spanned_numa_nodes": [0, 1, 2, 3],
            "whole_host_quiet_required": True,
        },
        "preflight_guards": [
            "scripts/session/preflight_membw.sh --all-quarters --reclaim-stale-cache /mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF",
            "Verify host DIMMA~F < 85 C and socket STREAM >= 420 GB/s",
            "Pass --no-mmap with numactl --interleave=all (E22 POST1129-NUMA-TOPOLOGY-NODES23.json proved mmap page-cache defeats interleave by -36%..-53%)",
        ],
        "arms": {
            "A": {
                "spec": arm_a.to_dict(),
                "arm_digest": arm_a.arm_digest,
                "llama_server_argv": argv_a,
                "llama_bench_argv": arm_a.to_llama_bench_argv(
                    binary_path=bench_binary_path,
                    model_path=model_path,
                ),
            },
            "B": {
                "spec": arm_b.to_dict(),
                "arm_digest": arm_b.arm_digest,
                "llama_server_argv": argv_b,
                "llama_bench_phase_split": arm_b.to_llama_bench_phase_split_argvs(
                    binary_path=bench_binary_path,
                    model_path=model_path,
                ),
            },
        },
        "abba_design": {
            "pattern": "ABBA",
            "rounds": rounds,
            "depths": list(depths),
            "total_cells": len(schedule),
            "schedule": schedule,
        },
        "decision_rule": {
            "stop_on_answer": "After 3 valid rounds: RECOMMEND_B iff e2e latency >= 3% faster than A at 1024 and 8192, decode >= 0.99x at every depth, 32768 e2e >= 0.99x, identity passes; else KEEP_A.",
            "stop_on_futility": "At round 2 if B is within +/-1% of A everywhere, or < 3 valid rounds possible.",
            "gate_class": "futility-only",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON manifest output path.")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args(argv)

    manifest = build_q38fn_abba_manifest(rounds=args.rounds)
    rendered = json.dumps(manifest, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
