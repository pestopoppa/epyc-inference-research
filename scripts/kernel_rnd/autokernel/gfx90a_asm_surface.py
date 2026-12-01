#!/usr/bin/env python3
"""AK-GFX90A-ASM-SURFACE: Offline gfx90a low-level search-surface harness.

Zero GPU touches, zero live inference. Implements:
  1. ``Gfx90aLowLevelCandidate`` covering both sub-tiers:
     - Sub-tier (a): HIP + LLVM AMDGPU builtins & scheduling hints
       (``__builtin_amdgcn_mfma_*``, ``__builtin_amdgcn_iglp_opt``,
       ``__builtin_amdgcn_sched_group_barrier``, ``__builtin_amdgcn_sched_barrier``,
       ``s_waitcnt`` scheduling hints, ``__builtin_amdgcn_s_setprio``) with
       wave64 occupancy constraints (``VGPR <= 64``, ``AGPR == 0`` unless
       MFMA-targeted, ``LDS <= 64 KiB``).
     - Sub-tier (b): Hand-written ``gfx90a`` ``.s`` -> ``.co`` HSACO pipeline via
       ``/opt/rocm/llvm/bin/{llvm-mc,ld.lld}`` producing genuine ``ET_DYN``
       ``EM_AMDGPU`` code objects loadable by ``hipModuleLoad``.
  2. Offline ISA evidence capture (reusing ``scripts/utils/check_hip_kernel_resources.py``)
     via ``llvm-readelf --notes`` + ``llvm-objdump -d --mcpu=gfx90a``: exact
     instruction mix, VGPR/AGPR/SGPR/LDS counts, occupancy waves/SIMD, and
     MFMA/load interleave metrics.
  3. Fail-closed ABI & resource safety gate (0 scratch spills, valid ``amdhsa``
     metadata, ``gfx90a`` ELF + metadata target match, wave64 occupancy rules).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any

from . import schemas

SCHEMA_CANDIDATE = "epyc.autokernel.gfx90a_low_level_candidate.v1"
SCHEMA_EVIDENCE = "epyc.autokernel.gfx90a_isa_evidence.v1"
SCHEMA_RECEIPT = "epyc.autokernel.gfx90a_asm_surface_receipt.v1"

SUBTIER_HIP_BUILTINS = "a_hip_builtins"
SUBTIER_HAND_ASM_CO = "b_hand_asm_co"
SUBTIERS = frozenset({SUBTIER_HIP_BUILTINS, SUBTIER_HAND_ASM_CO})
_SUBTIER_ALIASES = {
    "a": SUBTIER_HIP_BUILTINS,
    "a_hip_builtins": SUBTIER_HIP_BUILTINS,
    "hip_builtins": SUBTIER_HIP_BUILTINS,
    "b": SUBTIER_HAND_ASM_CO,
    "b_hand_asm_co": SUBTIER_HAND_ASM_CO,
    "hand_asm_co": SUBTIER_HAND_ASM_CO,
}

ROCM_LLVM_BIN = Path(os.environ.get("ROCM_LLVM_BIN", "/opt/rocm/llvm/bin"))
GFX90A_ARCH = "gfx90a"
GFX90A_TRIPLE = "amdgcn-amd-amdhsa"
GFX90A_TARGET = "amdgcn-amd-amdhsa--gfx90a"
GFX90A_BUNDLE_TARGET = "hipv4-amdgcn-amd-amdhsa--gfx90a"

ELF_MAGIC = b"\x7fELF"
OFFLOAD_BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
EM_AMDGPU = 224
ET_REL = 1
ET_DYN = 3
EI_OSABI_AMDGPU_HSA = 64
EF_AMDGPU_MACH_MASK = 0xFF
EF_AMDGPU_MACH_AMDGCN_GFX90A = 0x3F

DEFAULT_WAVE64_MAX_VGPR = 64
DEFAULT_WAVE64_MAX_LDS_BYTES = 65536
_GAP_BUCKETS = (
    (0, 0, "0"),
    (1, 1, "1"),
    (2, 2, "2"),
    (3, 4, "3-4"),
    (5, 8, "5-8"),
    (9, 16, "9-16"),
    (17, 32, "17-32"),
    (33, None, "33+"),
)
_VMEM_LOAD_PREFIXES = ("global_load", "buffer_load")
_ALL_LOAD_PREFIXES = ("global_load", "buffer_load", "ds_read", "ds_load")

BUILTIN_MUTATION_KINDS = frozenset({
    "mfma_builtin",
    "iglp_opt",
    "sched_group_barrier",
    "sched_barrier",
    "waitcnt_hint",
    "s_setprio",
    "mfma_before_barrier",
})

OFFLINE_ENV_OVERRIDES = {
    "HIP_VISIBLE_DEVICES": "",
    "ROCR_VISIBLE_DEVICES": "",
}

_KERNEL_RES_MOD: Any = None


class Gfx90aSurfaceError(RuntimeError):
    """Raised on invalid candidate specification or fail-closed surface errors."""


class CompilationError(Gfx90aSurfaceError):
    """Raised when offline ROCm compilation or assembly fails."""


def _load_check_hip_kernel_resources() -> Any:
    """Load ``scripts/utils/check_hip_kernel_resources.py`` once and register it."""
    global _KERNEL_RES_MOD
    if _KERNEL_RES_MOD is not None:
        return _KERNEL_RES_MOD
    repo_root = Path(__file__).resolve().parents[3]
    mod_path = repo_root / "scripts" / "utils" / "check_hip_kernel_resources.py"
    if not mod_path.is_file():
        raise Gfx90aSurfaceError(f"Missing helper module: {mod_path}")
    spec = importlib.util.spec_from_file_location("check_hip_kernel_resources_surface", mod_path)
    if spec is None or spec.loader is None:
        raise Gfx90aSurfaceError(f"Cannot load module spec from {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _KERNEL_RES_MOD = module
    return module


def _offline_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(OFFLINE_ENV_OVERRIDES)
    return env


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _run_offline(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=_offline_env(),
        capture_output=True,
        text=True,
        check=False,
    )


def resolve_rocm_toolchain(llvm_bin: Path | None = None) -> dict[str, Any]:
    """Verify ROCm 6.2 LLVM toolchain binaries exist on disk (no GPU touch)."""
    root = Path(llvm_bin) if llvm_bin is not None else ROCM_LLVM_BIN
    required = (
        "clang++",
        "clang-offload-bundler",
        "llvm-mc",
        "ld.lld",
        "llvm-readelf",
        "llvm-objdump",
    )
    paths: dict[str, str] = {}
    missing: list[str] = []
    for name in required:
        cand = root / name
        if cand.is_file() and os.access(cand, os.X_OK):
            paths[name] = str(cand)
        else:
            found = shutil.which(name)
            if found:
                paths[name] = found
            else:
                missing.append(str(cand))
    if missing:
        raise Gfx90aSurfaceError(f"ROCm LLVM tools missing: {', '.join(missing)}")

    clang_ver = ""
    res_clang = _run_offline([paths["clang++"], "--version"])
    if res_clang.returncode == 0 and res_clang.stdout:
        clang_ver = res_clang.stdout.splitlines()[0].strip()

    mc_ver = ""
    res_mc = _run_offline([paths["llvm-mc"], "--version"])
    if res_mc.returncode == 0 and res_mc.stdout:
        for line in res_mc.stdout.splitlines():
            s = line.strip()
            if s:
                mc_ver = s
                break

    return {
        "llvm_bin": str(root),
        "tools": paths,
        "clang_version": clang_ver,
        "llvm_mc_version": mc_ver,
    }


@dataclass(frozen=True)
class Wave64OccupancyConstraint:
    """CDNA2 wave64 resource constraint for low-level gfx90a candidates."""

    wavefront_size: int = 64
    max_vgpr: int = DEFAULT_WAVE64_MAX_VGPR
    mfma_targeted: bool = False
    allow_agpr: bool | None = None
    max_total_vgpr: int | None = None
    max_lds_bytes: int = DEFAULT_WAVE64_MAX_LDS_BYTES
    min_waves_per_simd: int = 1

    def __post_init__(self) -> None:
        if self.wavefront_size != 64:
            raise Gfx90aSurfaceError(
                f"gfx90a low-level surface requires wave64, got {self.wavefront_size}"
            )
        if not (1 <= self.max_vgpr <= 256):
            raise Gfx90aSurfaceError(f"max_vgpr must be in [1, 256], got {self.max_vgpr}")
        if not (0 <= self.max_lds_bytes <= DEFAULT_WAVE64_MAX_LDS_BYTES):
            raise Gfx90aSurfaceError(
                f"max_lds_bytes must be in [0, {DEFAULT_WAVE64_MAX_LDS_BYTES}], got {self.max_lds_bytes}"
            )
        if not (1 <= self.min_waves_per_simd <= 8):
            raise Gfx90aSurfaceError(
                f"min_waves_per_simd must be in [1, 8], got {self.min_waves_per_simd}"
            )
        resolved_allow_agpr = self.mfma_targeted if self.allow_agpr is None else self.allow_agpr
        if resolved_allow_agpr and not self.mfma_targeted:
            raise Gfx90aSurfaceError("allow_agpr=True requires mfma_targeted=True on gfx90a")
        object.__setattr__(self, "allow_agpr", resolved_allow_agpr)
        if self.max_total_vgpr is not None and not (1 <= self.max_total_vgpr <= 512):
            raise Gfx90aSurfaceError(
                f"max_total_vgpr must be in [1, 512], got {self.max_total_vgpr}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "wavefront_size": self.wavefront_size,
            "max_vgpr": self.max_vgpr,
            "mfma_targeted": self.mfma_targeted,
            "allow_agpr": bool(self.allow_agpr),
            "max_total_vgpr": self.max_total_vgpr,
            "max_lds_bytes": self.max_lds_bytes,
            "min_waves_per_simd": self.min_waves_per_simd,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Wave64OccupancyConstraint":
        return cls(
            wavefront_size=int(payload.get("wavefront_size", 64)),
            max_vgpr=int(payload.get("max_vgpr", DEFAULT_WAVE64_MAX_VGPR)),
            mfma_targeted=bool(payload.get("mfma_targeted", False)),
            allow_agpr=payload.get("allow_agpr"),
            max_total_vgpr=payload.get("max_total_vgpr"),
            max_lds_bytes=int(payload.get("max_lds_bytes", DEFAULT_WAVE64_MAX_LDS_BYTES)),
            min_waves_per_simd=int(payload.get("min_waves_per_simd", 1)),
        )


@dataclass(frozen=True)
class BuiltinMutation:
    """Structured mutation descriptor for sub-tier (a) HIP builtins & hints."""

    kind: str
    mechanism_id: str
    intrinsic: str | None = None
    params: dict[str, int | str] = field(default_factory=dict)
    target_symbol: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in BUILTIN_MUTATION_KINDS:
            raise Gfx90aSurfaceError(
                f"Unsupported builtin mutation kind {self.kind!r}; "
                f"expected one of {sorted(BUILTIN_MUTATION_KINDS)}"
            )
        if self.mechanism_id not in schemas.GFX90A_ISA_SCHEDULE_MECHANISMS:
            raise Gfx90aSurfaceError(
                f"Unknown mechanism_id {self.mechanism_id!r}; expected one of "
                f"{sorted(schemas.GFX90A_ISA_SCHEDULE_MECHANISMS)}"
            )
        if self.kind == "mfma_builtin":
            intr = (self.intrinsic or "").strip()
            if not intr.startswith("__builtin_amdgcn_mfma_"):
                raise Gfx90aSurfaceError(
                    f"mfma_builtin requires __builtin_amdgcn_mfma_* intrinsic, got {intr!r}"
                )
            if any(tok in intr.lower() for tok in ("fp8", "bf8", "_f8")):
                raise Gfx90aSurfaceError(
                    f"FP8 MFMA intrinsic {intr!r} does not exist on gfx90a"
                )
        elif self.kind == "iglp_opt":
            mode = self.params.get("mode")
            if mode not in (0, 1):
                raise Gfx90aSurfaceError(f"iglp_opt mode must be 0 or 1, got {mode!r}")
            expected_mech = f"gfx90a.iglp_opt{mode}"
            if self.mechanism_id != expected_mech:
                raise Gfx90aSurfaceError(
                    f"iglp_opt mode {mode} must pair with {expected_mech}, got {self.mechanism_id}"
                )
        elif self.kind == "sched_group_barrier":
            for key in ("mask", "size", "sync_id"):
                if key not in self.params or not isinstance(self.params[key], int):
                    raise Gfx90aSurfaceError(f"sched_group_barrier requires integer {key!r}")
            if int(self.params["mask"]) < 0 or int(self.params["size"]) <= 0 or int(self.params["sync_id"]) < 0:
                raise Gfx90aSurfaceError(
                    f"sched_group_barrier invalid params: {self.params!r}"
                )
        elif self.kind == "sched_barrier":
            mask = self.params.get("mask")
            if not isinstance(mask, int) or mask < 0:
                raise Gfx90aSurfaceError(f"sched_barrier requires non-negative integer mask, got {mask!r}")
        elif self.kind == "waitcnt_hint":
            vmcnt = self.params.get("vmcnt")
            lgkmcnt = self.params.get("lgkmcnt")
            expcnt = self.params.get("expcnt")
            if vmcnt is None and lgkmcnt is None and expcnt is None:
                raise Gfx90aSurfaceError("waitcnt_hint requires at least one of vmcnt/lgkmcnt/expcnt")
            for k, lim in (("vmcnt", 63), ("lgkmcnt", 15), ("expcnt", 7)):
                val = self.params.get(k)
                if val is not None and (not isinstance(val, int) or not (0 <= val <= lim)):
                    raise Gfx90aSurfaceError(f"waitcnt_hint {k} out of range [0, {lim}]: {val!r}")
        elif self.kind == "s_setprio":
            prio = self.params.get("priority", 1)
            if not isinstance(prio, int) or not (0 <= prio <= 3):
                raise Gfx90aSurfaceError(f"s_setprio priority must be in [0, 3], got {prio!r}")

    def render_snippet(self) -> str:
        """Render the structured mutation into HIP builtin / inline-asm hint code."""
        if self.kind == "mfma_builtin":
            return f"{self.intrinsic}(...)"
        if self.kind == "iglp_opt":
            return f"__builtin_amdgcn_iglp_opt({int(self.params['mode'])});"
        if self.kind == "sched_group_barrier":
            mask = int(self.params["mask"])
            size = int(self.params["size"])
            sync_id = int(self.params["sync_id"])
            return f"__builtin_amdgcn_sched_group_barrier(0x{mask:04x}, {size}, {sync_id});"
        if self.kind == "sched_barrier":
            mask = int(self.params["mask"])
            return f"__builtin_amdgcn_sched_barrier(0x{mask:04x});"
        if self.kind == "waitcnt_hint":
            clauses: list[str] = []
            for key in ("vmcnt", "lgkmcnt", "expcnt"):
                if key in self.params and self.params[key] is not None:
                    clauses.append(f"{key}({int(self.params[key])})")
            return f'__asm__ volatile("s_waitcnt {" ".join(clauses)}");'
        if self.kind == "s_setprio":
            return f"__builtin_amdgcn_s_setprio({int(self.params.get('priority', 1))});"
        return "__syncthreads();"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "mechanism_id": self.mechanism_id,
            "intrinsic": self.intrinsic,
            "params": dict(self.params),
            "target_symbol": self.target_symbol,
            "rendered_snippet": self.render_snippet(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BuiltinMutation":
        return cls(
            kind=str(payload["kind"]),
            mechanism_id=str(payload["mechanism_id"]),
            intrinsic=payload.get("intrinsic"),
            params=dict(payload.get("params") or {}),
            target_symbol=payload.get("target_symbol"),
        )


def _normalize_subtier(raw: str) -> str:
    key = str(raw).strip().lower()
    if key not in _SUBTIER_ALIASES:
        raise Gfx90aSurfaceError(
            f"Unsupported sub_tier {raw!r}; expected {sorted(SUBTIERS)}"
        )
    return _SUBTIER_ALIASES[key]


@dataclass(frozen=True)
class Gfx90aLowLevelCandidate:
    """Candidate representation for AutoKernel's gfx90a low-level tier."""

    candidate_id: str
    sub_tier: str
    kernel_name: str
    target_arch: str = GFX90A_ARCH
    mechanism_id: str = "gfx90a.sched_group_barrier"
    mutations: tuple[BuiltinMutation, ...] = ()
    occupancy_constraint: Wave64OccupancyConstraint = field(
        default_factory=Wave64OccupancyConstraint
    )
    hip_source: str | None = None
    asm_source: str | None = None
    source_path: str | None = None
    artifact_path: str | None = None
    extra_flags: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not self.candidate_id or not self.candidate_id.strip():
            raise Gfx90aSurfaceError("candidate_id must be non-empty")
        if not self.kernel_name or not self.kernel_name.strip():
            raise Gfx90aSurfaceError("kernel_name must be non-empty")
        normalized = _normalize_subtier(self.sub_tier)
        object.__setattr__(self, "sub_tier", normalized)
        if self.target_arch != GFX90A_ARCH:
            raise Gfx90aSurfaceError(
                f"Candidate target_arch must be {GFX90A_ARCH!r}, got {self.target_arch!r}"
            )
        if self.mechanism_id not in schemas.GFX90A_ISA_SCHEDULE_MECHANISMS:
            raise Gfx90aSurfaceError(
                f"Candidate mechanism_id {self.mechanism_id!r} not in closed set "
                f"{sorted(schemas.GFX90A_ISA_SCHEDULE_MECHANISMS)}"
            )
        if normalized == SUBTIER_HIP_BUILTINS:
            if self.hip_source is None and self.source_path is None and self.artifact_path is None:
                raise Gfx90aSurfaceError(
                    "Sub-tier (a) candidate requires hip_source, source_path, or artifact_path"
                )
        elif normalized == SUBTIER_HAND_ASM_CO:
            if self.asm_source is None and self.source_path is None and self.artifact_path is None:
                raise Gfx90aSurfaceError(
                    "Sub-tier (b) candidate requires asm_source, source_path, or artifact_path"
                )
        if any(m.kind == "mfma_builtin" for m in self.mutations) and not self.occupancy_constraint.mfma_targeted:
            raise Gfx90aSurfaceError(
                "Candidate with mfma_builtin mutation must set occupancy_constraint.mfma_targeted=True"
            )

    def candidate_digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_CANDIDATE,
            "candidate_id": self.candidate_id,
            "sub_tier": self.sub_tier,
            "kernel_name": self.kernel_name,
            "target_arch": self.target_arch,
            "mechanism_id": self.mechanism_id,
            "mutations": [m.to_dict() for m in self.mutations],
            "occupancy_constraint": self.occupancy_constraint.to_dict(),
            "hip_source_sha256": _sha256_bytes(self.hip_source.encode("utf-8"))
            if self.hip_source is not None
            else None,
            "asm_source_sha256": _sha256_bytes(self.asm_source.encode("utf-8"))
            if self.asm_source is not None
            else None,
            "source_path": self.source_path,
            "artifact_path": self.artifact_path,
            "extra_flags": list(self.extra_flags),
            "description": self.description,
        }

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        hip_source: str | None = None,
        asm_source: str | None = None,
    ) -> "Gfx90aLowLevelCandidate":
        return cls(
            candidate_id=str(payload["candidate_id"]),
            sub_tier=str(payload["sub_tier"]),
            kernel_name=str(payload["kernel_name"]),
            target_arch=str(payload.get("target_arch", GFX90A_ARCH)),
            mechanism_id=str(payload.get("mechanism_id", "gfx90a.sched_group_barrier")),
            mutations=tuple(
                BuiltinMutation.from_dict(m) for m in (payload.get("mutations") or ())
            ),
            occupancy_constraint=Wave64OccupancyConstraint.from_dict(
                payload.get("occupancy_constraint") or {}
            ),
            hip_source=hip_source if hip_source is not None else payload.get("hip_source"),
            asm_source=asm_source if asm_source is not None else payload.get("asm_source"),
            source_path=payload.get("source_path"),
            artifact_path=payload.get("artifact_path"),
            extra_flags=tuple(payload.get("extra_flags") or ()),
            description=str(payload.get("description", "")),
        )


@dataclass(frozen=True)
class CompiledArtifact:
    """Offline compiled artifact descriptor for sub-tier (a) or (b)."""

    candidate_id: str
    sub_tier: str
    kernel_name: str
    source_path: Path
    object_path: Path | None
    code_object_path: Path
    code_object_sha256: str
    code_object_bytes: int
    toolchain: dict[str, Any]
    compile_commands: tuple[list[str], ...]
    bundle_path: Path | None = None

    def to_dict(self, *, strip_temp_dir: Path | None = None) -> dict[str, Any]:
        def _fmt_path(p: Path | None) -> str | None:
            if p is None:
                return None
            if strip_temp_dir is not None:
                try:
                    return str(p.relative_to(strip_temp_dir))
                except ValueError:
                    return p.name
            return str(p)

        def _fmt_cmd(cmd: list[str]) -> list[str]:
            if strip_temp_dir is None:
                return list(cmd)
            prefix = str(strip_temp_dir)
            out: list[str] = []
            for tok in cmd:
                if prefix in tok:
                    out.append(tok.replace(prefix + "/", "").replace(prefix, "."))
                else:
                    out.append(tok)
            return out

        return {
            "candidate_id": self.candidate_id,
            "sub_tier": self.sub_tier,
            "kernel_name": self.kernel_name,
            "source_path": _fmt_path(self.source_path),
            "object_path": _fmt_path(self.object_path),
            "bundle_path": _fmt_path(self.bundle_path),
            "code_object_path": _fmt_path(self.code_object_path),
            "code_object_sha256": self.code_object_sha256,
            "code_object_bytes": self.code_object_bytes,
            "compile_commands": [_fmt_cmd(c) for c in self.compile_commands],
        }


def compile_subtier_a_hip(
    candidate: Gfx90aLowLevelCandidate,
    out_dir: Path,
    *,
    llvm_bin: Path | None = None,
    emit_host_object: bool = False,
) -> CompiledArtifact:
    """Compile a sub-tier (a) HIP-builtin kernel strictly offline for gfx90a."""
    if candidate.sub_tier != SUBTIER_HIP_BUILTINS:
        raise Gfx90aSurfaceError(f"Expected {SUBTIER_HIP_BUILTINS}, got {candidate.sub_tier}")
    tc = resolve_rocm_toolchain(llvm_bin)
    tools = tc["tools"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", candidate.candidate_id)
    if candidate.hip_source is not None:
        src_path = out_dir / f"{stem}.hip"
        src_path.write_text(candidate.hip_source, encoding="utf-8")
    elif candidate.source_path is not None:
        src_path = Path(candidate.source_path)
    else:
        raise Gfx90aSurfaceError("Sub-tier (a) compilation requires hip_source or source_path")

    bundle_path = out_dir / f"{stem}.hipfb"
    co_path = out_dir / f"{stem}.co"
    host_obj_path: Path | None = (out_dir / f"{stem}.host.o") if emit_host_object else None

    cmd_compile = [
        tools["clang++"],
        "-x",
        "hip",
        f"--offload-arch={GFX90A_ARCH}",
        "--cuda-device-only",
        "-O3",
        *candidate.extra_flags,
        str(src_path),
        "-o",
        str(bundle_path),
    ]
    res1 = _run_offline(cmd_compile)
    if res1.returncode != 0 or not bundle_path.is_file():
        raise CompilationError(
            f"HIP device compile failed (rc={res1.returncode}): {res1.stderr.strip()[:800]}"
        )

    cmd_unbundle = [
        tools["clang-offload-bundler"],
        "--unbundle",
        f"--targets={GFX90A_BUNDLE_TARGET}",
        "--type=o",
        f"--input={bundle_path}",
        f"--output={co_path}",
    ]
    res2 = _run_offline(cmd_unbundle)
    if res2.returncode != 0 or not co_path.is_file():
        raise CompilationError(
            f"clang-offload-bundler --unbundle failed (rc={res2.returncode}): "
            f"{res2.stderr.strip()[:800]}"
        )

    cmds: list[list[str]] = [cmd_compile, cmd_unbundle]
    if host_obj_path is not None:
        cmd_host = [
            tools["clang++"],
            "-x",
            "hip",
            f"--offload-arch={GFX90A_ARCH}",
            "-c",
            "-O3",
            *candidate.extra_flags,
            str(src_path),
            "-o",
            str(host_obj_path),
        ]
        res3 = _run_offline(cmd_host)
        if res3.returncode != 0 or not host_obj_path.is_file():
            raise CompilationError(
                f"HIP host+device -c failed (rc={res3.returncode}): {res3.stderr.strip()[:800]}"
            )
        cmds.append(cmd_host)

    return CompiledArtifact(
        candidate_id=candidate.candidate_id,
        sub_tier=candidate.sub_tier,
        kernel_name=candidate.kernel_name,
        source_path=src_path,
        object_path=host_obj_path,
        bundle_path=bundle_path,
        code_object_path=co_path,
        code_object_sha256=_sha256_file(co_path),
        code_object_bytes=co_path.stat().st_size,
        toolchain=tc,
        compile_commands=tuple(cmds),
    )


def compile_subtier_b_asm_co(
    candidate: Gfx90aLowLevelCandidate,
    out_dir: Path,
    *,
    llvm_bin: Path | None = None,
) -> CompiledArtifact:
    """Assemble and link a hand-written gfx90a ``.s`` kernel into a ``.co`` HSACO."""
    if candidate.sub_tier != SUBTIER_HAND_ASM_CO:
        raise Gfx90aSurfaceError(f"Expected {SUBTIER_HAND_ASM_CO}, got {candidate.sub_tier}")
    tc = resolve_rocm_toolchain(llvm_bin)
    tools = tc["tools"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", candidate.candidate_id)
    if candidate.asm_source is not None:
        src_path = out_dir / f"{stem}.s"
        src_path.write_text(candidate.asm_source, encoding="utf-8")
    elif candidate.source_path is not None:
        src_path = Path(candidate.source_path)
    else:
        raise Gfx90aSurfaceError("Sub-tier (b) compilation requires asm_source or source_path")

    obj_path = out_dir / f"{stem}.o"
    co_path = out_dir / f"{stem}.co"

    cmd_mc = [
        tools["llvm-mc"],
        "-triple",
        GFX90A_TRIPLE,
        f"-mcpu={GFX90A_ARCH}",
        "--amdhsa-code-object-version=5",
        "-filetype=obj",
        "-o",
        str(obj_path),
        str(src_path),
    ]
    res1 = _run_offline(cmd_mc)
    if res1.returncode != 0 or not obj_path.is_file():
        raise CompilationError(
            f"llvm-mc assembly failed (rc={res1.returncode}): {res1.stderr.strip()[:800]}"
        )

    cmd_lld = [
        tools["ld.lld"],
        "-shared",
        "-o",
        str(co_path),
        str(obj_path),
    ]
    res2 = _run_offline(cmd_lld)
    if res2.returncode != 0 or not co_path.is_file():
        raise CompilationError(
            f"ld.lld link failed (rc={res2.returncode}): {res2.stderr.strip()[:800]}"
        )

    return CompiledArtifact(
        candidate_id=candidate.candidate_id,
        sub_tier=candidate.sub_tier,
        kernel_name=candidate.kernel_name,
        source_path=src_path,
        object_path=obj_path,
        code_object_path=co_path,
        code_object_sha256=_sha256_file(co_path),
        code_object_bytes=co_path.stat().st_size,
        toolchain=tc,
        compile_commands=(cmd_mc, cmd_lld),
    )


def compile_candidate(
    candidate: Gfx90aLowLevelCandidate,
    out_dir: Path,
    *,
    llvm_bin: Path | None = None,
) -> CompiledArtifact:
    """Offline compilation dispatch for sub-tier (a) or (b)."""
    if candidate.sub_tier == SUBTIER_HIP_BUILTINS:
        return compile_subtier_a_hip(candidate, out_dir, llvm_bin=llvm_bin)
    return compile_subtier_b_asm_co(candidate, out_dir, llvm_bin=llvm_bin)


def inspect_elf_header(binary_path: Path) -> dict[str, Any]:
    """Validate ELF64 AMDGPU header and gfx90a target flags (zero GPU, fail-closed)."""
    path = Path(binary_path)
    if not path.is_file():
        return {"valid_elf": False, "reason": f"file_not_found: {path}"}
    data = path.read_bytes()
    if len(data) < 64:
        return {"valid_elf": False, "reason": f"truncated_elf: {len(data)} bytes < 64"}
    if data[:4] != ELF_MAGIC:
        return {"valid_elf": False, "reason": f"bad_magic: {data[:4]!r}"}

    ei_class = data[4]
    ei_data = data[5]
    ei_osabi = data[7]
    ei_abiversion = data[8]
    if ei_class != 2 or ei_data != 1:
        return {
            "valid_elf": False,
            "reason": f"not_elf64_le: class={ei_class}, data={ei_data}",
        }

    e_type, e_machine, e_version = struct.unpack_from("<HHI", data, 16)
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_flags, e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(
        "<IHHHHHH", data, 48
    )

    if e_machine != EM_AMDGPU:
        return {
            "valid_elf": False,
            "e_machine": e_machine,
            "e_type": e_type,
            "e_flags": e_flags,
            "reason": f"unexpected_e_machine: {e_machine} != {EM_AMDGPU}",
        }
    if e_shoff == 0 or e_shnum == 0 or e_shentsize != 64 or e_shoff + e_shnum * e_shentsize > len(data):
        return {
            "valid_elf": False,
            "e_machine": e_machine,
            "e_type": e_type,
            "e_flags": e_flags,
            "reason": "corrupt_section_header_table",
        }
    if e_shstrndx >= e_shnum:
        return {
            "valid_elf": False,
            "e_machine": e_machine,
            "e_type": e_type,
            "e_flags": e_flags,
            "reason": f"invalid_shstrndx: {e_shstrndx} >= {e_shnum}",
        }

    mach_id = e_flags & EF_AMDGPU_MACH_MASK
    mach_name = GFX90A_ARCH if mach_id == EF_AMDGPU_MACH_AMDGCN_GFX90A else f"mach_0x{mach_id:02x}"

    return {
        "valid_elf": True,
        "file_bytes": len(data),
        "ei_class": ei_class,
        "ei_data": ei_data,
        "ei_osabi": ei_osabi,
        "ei_abiversion": ei_abiversion,
        "e_type": e_type,
        "e_type_name": {ET_REL: "ET_REL", ET_DYN: "ET_DYN"}.get(e_type, f"ET_{e_type}"),
        "is_hsaco_shared": e_type == ET_DYN,
        "e_machine": e_machine,
        "e_version": e_version,
        "e_flags": e_flags,
        "e_flags_hex": f"0x{e_flags:03x}",
        "mach_id": mach_id,
        "mach_name": mach_name,
        "e_phnum": e_phnum,
        "e_shnum": e_shnum,
    }


def _gap_bucket(gap: int) -> str:
    for low, high, label in _GAP_BUCKETS:
        if gap >= low and (high is None or gap <= high):
            return label
    return _GAP_BUCKETS[-1][2]


def _parse_extended_disasm_metrics(
    disasm_text: str,
    resource_map: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Combine ``check_hip_kernel_resources.parse_gfx90a_disasm_text`` with extended ISA mix & interleave."""
    chr_mod = _load_check_hip_kernel_resources()
    base_records = chr_mod.parse_gfx90a_disasm_text(disasm_text, resource_map=resource_map)
    base_by_name = {rec["name"]: rec for rec in base_records}

    fn_hdr_rx = re.compile(r"^(?:[0-9a-fA-F]+\s+)?<([^>]+)>:\s*$")
    pc_prefix_rx = re.compile(r"^([0-9a-fA-F]+):\s+")
    per_fn_ops: dict[str, list[tuple[str, str]]] = {}
    cur_fn: str | None = None
    in_text = True

    for raw_line in disasm_text.splitlines():
        s = raw_line.strip()
        if not s:
            continue
        if s.startswith("Disassembly of section "):
            in_text = ".text" in s
            cur_fn = None
            continue
        if not in_text:
            continue
        m_fn = fn_hdr_rx.match(s)
        if m_fn:
            cand = m_fn.group(1)
            if cand.endswith(".kd"):
                cur_fn = None
            elif cand.startswith(("label_", ".L")) and cur_fn is not None:
                continue
            else:
                cur_fn = cand
                per_fn_ops.setdefault(cur_fn, [])
            continue
        if cur_fn is None or s.startswith("/") or s.startswith("file format"):
            continue
        code_part = s.split("//", 1)[0].split(";", 1)[0].strip()
        m_pfx = pc_prefix_rx.match(code_part)
        if m_pfx:
            code_part = code_part[m_pfx.end() :].strip()
        if not code_part or code_part.startswith("."):
            continue
        parts = code_part.split(None, 1)
        mnem = parts[0].lower()
        ops = parts[1] if len(parts) > 1 else ""
        if mnem.startswith("0x"):
            continue
        per_fn_ops[cur_fn].append((mnem, ops))

    enriched: dict[str, dict[str, Any]] = {}
    for name, inst_ops in sorted(per_fn_ops.items()):
        base = dict(base_by_name.get(name, {"name": name}))

        # Body ends at the last s_endpgm (excludes trailing 256-dword s_nop 0 alignment pad)
        endpgm_indices = [idx for idx, (m, _o) in enumerate(inst_ops) if m == "s_endpgm"]
        body_end = (endpgm_indices[-1] + 1) if endpgm_indices else len(inst_ops)
        body_ops = inst_ops[:body_end]

        v_dot_count = 0
        acc_mov_count = 0
        buf_store_count = 0
        glob_store_count = 0
        s_barrier_count = 0
        s_setprio_count = 0

        for mnem, _ops in body_ops:
            if mnem.startswith("v_dot"):
                v_dot_count += 1
            elif mnem.startswith("v_accvgpr_mov"):
                acc_mov_count += 1
            elif mnem.startswith("buffer_store"):
                buf_store_count += 1
            elif mnem.startswith("global_store"):
                glob_store_count += 1
            elif mnem == "s_barrier":
                s_barrier_count += 1
            elif mnem == "s_setprio":
                s_setprio_count += 1

        # MFMA / load interleave metrics over the kernel body
        mnemonics = [m for m, _o in body_ops]
        next_load: list[int | None] = [None] * len(mnemonics)
        upcoming: int | None = None
        for i in range(len(mnemonics) - 1, -1, -1):
            next_load[i] = upcoming
            if mnemonics[i].startswith(_ALL_LOAD_PREFIXES):
                upcoming = i

        hist = {label: 0 for _, _, label in _GAP_BUCKETS}
        hist["none"] = 0
        mfma_indices: list[int] = []
        load_indices: list[int] = []
        for i, m in enumerate(mnemonics):
            if m.startswith("v_mfma_"):
                mfma_indices.append(i)
                nxt = next_load[i]
                if nxt is None:
                    hist["none"] += 1
                else:
                    hist[_gap_bucket(nxt - i - 1)] += 1
            elif m.startswith(_ALL_LOAD_PREFIXES):
                load_indices.append(i)

        # Count MFMAs within +-8 instructions of any global/buffer/ds load
        interleaved_mfma = sum(
            1
            for mi in mfma_indices
            if any(abs(mi - li) <= 8 for li in load_indices)
        )
        # Count transitions between MFMA and load ops without an intervening s_barrier
        phase_ops = [
            "mfma" if m.startswith("v_mfma_") else ("load" if m.startswith(_ALL_LOAD_PREFIXES) else m)
            for m in mnemonics
        ]
        interleave_transitions = 0
        prev_kind: str | None = None
        for tag in phase_ops:
            if tag == "s_barrier":
                prev_kind = None
            elif tag in ("mfma", "load"):
                if prev_kind is not None and prev_kind != tag:
                    interleave_transitions += 1
                prev_kind = tag

        mfma_count = int(base.get("mfma_count", len(mfma_indices)))
        vmem_loads = int(base.get("mem_load_count", 0))
        lds_reads = int(base.get("lds_read_count", 0))
        all_loads = vmem_loads + lds_reads
        mfma_to_vmem_ratio = round(mfma_count / vmem_loads, 4) if vmem_loads > 0 else None
        mfma_to_all_load_ratio = round(mfma_count / all_loads, 4) if all_loads > 0 else None
        interleave_fraction = (
            round(interleaved_mfma / mfma_count, 4) if mfma_count > 0 else None
        )

        acc_total = (
            int(base.get("accvgpr_read_count", 0))
            + int(base.get("accvgpr_write_count", 0))
            + acc_mov_count
        )

        enriched[name] = {
            **base,
            "body_instructions": len(body_ops),
            "v_dot_count": v_dot_count,
            "accvgpr_mov_count": acc_mov_count,
            "accvgpr_total_count": acc_total,
            "buffer_store_count": buf_store_count,
            "global_store_count": glob_store_count,
            "s_barrier_count": s_barrier_count,
            "s_setprio_count": s_setprio_count,
            "all_load_count": all_loads,
            "mfma_to_load_ratio": mfma_to_vmem_ratio,
            "mfma_to_all_load_ratio": mfma_to_all_load_ratio,
            "mfma_interleave": {
                "mfma_count": mfma_count,
                "vmem_load_count": vmem_loads,
                "lds_read_count": lds_reads,
                "all_load_count": all_loads,
                "mfma_to_vmem_load_ratio": mfma_to_vmem_ratio,
                "mfma_to_all_load_ratio": mfma_to_all_load_ratio,
                "interleaved_mfma_count": interleaved_mfma,
                "interleave_fraction": interleave_fraction,
                "mfma_load_transitions": interleave_transitions,
                "mfma_to_load_gap_hist": hist,
            },
        }
    return enriched


def _parse_amdhsa_target_from_notes(notes_text: str) -> str | None:
    m = re.search(r"amdhsa\.target:\s*(\S+)", notes_text)
    return m.group(1).strip() if m else None


def evaluate_safety_gate_from_records(
    *,
    elf_header: dict[str, Any],
    amdhsa_target: str | None,
    kernels: list[Any],
    disasm_by_kernel: dict[str, dict[str, Any]],
    constraint: Wave64OccupancyConstraint | None = None,
    require_hsaco_et_dyn: bool = True,
) -> dict[str, Any]:
    """Evaluate fail-closed ABI, spill, target, and wave64 occupancy rules."""
    cons = constraint or Wave64OccupancyConstraint()
    failures: list[dict[str, Any]] = []

    valid_elf = bool(
        elf_header.get("valid_elf")
        and elf_header.get("e_machine") == EM_AMDGPU
        and (not require_hsaco_et_dyn or elf_header.get("e_type") == ET_DYN)
    )
    if not valid_elf:
        failures.append({
            "rule": "valid_elf",
            "kernel": "*",
            "detail": elf_header.get("reason")
            or f"invalid ELF/HSACO header (e_type={elf_header.get('e_type_name')}, "
            f"e_machine={elf_header.get('e_machine')})",
        })

    elf_arch_ok = elf_header.get("mach_name") == GFX90A_ARCH
    notes_target_ok = amdhsa_target == GFX90A_TARGET
    kernel_targets_ok = bool(kernels) and all(
        (k.target is not None and GFX90A_ARCH in k.target.lower()) for k in kernels
    )
    target_match = bool(elf_arch_ok and notes_target_ok and kernel_targets_ok)
    if not elf_arch_ok:
        failures.append({
            "rule": "gfx90a_elf_arch_mismatch",
            "kernel": "*",
            "detail": f"ELF e_flags arch={elf_header.get('mach_name')!r}, expected {GFX90A_ARCH!r}",
        })
    if not notes_target_ok:
        failures.append({
            "rule": "amdhsa_target_mismatch",
            "kernel": "*",
            "detail": f"amdhsa.target={amdhsa_target!r}, expected {GFX90A_TARGET!r}",
        })

    valid_metadata = len(kernels) > 0
    if not valid_metadata:
        failures.append({
            "rule": "missing_amdhsa_metadata",
            "kernel": "*",
            "detail": "no amdhsa.kernels metadata entries found",
        })

    zero_spills = True
    occupancy_ok = True

    for kr in kernels:
        drec = disasm_by_kernel.get(kr.name, {})
        scratch_insts = int(drec.get("scratch_inst_count", 0))
        if (
            kr.scratch_size > 0
            or kr.vgpr_spill > 0
            or kr.sgpr_spill > 0
            or kr.uses_dynamic_stack
            or scratch_insts > 0
        ):
            zero_spills = False
            failures.append({
                "rule": "nonzero_scratch_or_spill",
                "kernel": kr.name,
                "detail": (
                    f"scratch_size={kr.scratch_size}, vgpr_spill={kr.vgpr_spill}, "
                    f"sgpr_spill={kr.sgpr_spill}, uses_dynamic_stack={kr.uses_dynamic_stack}, "
                    f"scratch_inst_count={scratch_insts}"
                ),
            })

        if kr.target is None or GFX90A_ARCH not in kr.target.lower():
            target_match = False
            failures.append({
                "rule": "kernel_target_mismatch",
                "kernel": kr.name,
                "detail": f"kernel target={kr.target!r} does not match {GFX90A_ARCH!r}",
            })

        if kr.wavefront_size != cons.wavefront_size:
            occupancy_ok = False
            failures.append({
                "rule": "wavefront_size_mismatch",
                "kernel": kr.name,
                "detail": f"wavefront_size={kr.wavefront_size} != {cons.wavefront_size}",
            })
        if kr.arch_vgpr_count > cons.max_vgpr:
            occupancy_ok = False
            failures.append({
                "rule": "vgpr_budget_exceeded",
                "kernel": kr.name,
                "detail": f"arch_vgpr_count={kr.arch_vgpr_count} > max_vgpr={cons.max_vgpr}",
            })
        if not cons.allow_agpr and kr.agpr_count > 0:
            occupancy_ok = False
            failures.append({
                "rule": "agpr_disallowed_non_mfma",
                "kernel": kr.name,
                "detail": f"agpr_count={kr.agpr_count} > 0 while mfma_targeted=False",
            })
        if cons.max_total_vgpr is not None and kr.total_vgpr_count > cons.max_total_vgpr:
            occupancy_ok = False
            failures.append({
                "rule": "total_vgpr_budget_exceeded",
                "kernel": kr.name,
                "detail": (
                    f"total_vgpr_count={kr.total_vgpr_count} > max_total_vgpr={cons.max_total_vgpr}"
                ),
            })
        if kr.lds_bytes > cons.max_lds_bytes:
            occupancy_ok = False
            failures.append({
                "rule": "lds_budget_exceeded",
                "kernel": kr.name,
                "detail": f"lds_bytes={kr.lds_bytes} > max_lds_bytes={cons.max_lds_bytes}",
            })
        if kr.max_waves_per_simd_gfx90a < cons.min_waves_per_simd or kr.max_waves_per_simd_gfx90a <= 0:
            occupancy_ok = False
            failures.append({
                "rule": "occupancy_waves_below_min",
                "kernel": kr.name,
                "detail": (
                    f"max_waves_per_simd_gfx90a={kr.max_waves_per_simd_gfx90a} "
                    f"< min_waves_per_simd={cons.min_waves_per_simd}"
                ),
            })

    passed = bool(
        valid_elf and target_match and valid_metadata and zero_spills and occupancy_ok and not failures
    )
    return {
        "passed": passed,
        "fail_closed": True,
        "target_arch": GFX90A_ARCH,
        "kernel_count": len(kernels),
        "checks": {
            "valid_elf": valid_elf,
            "gfx90a_target_match": target_match,
            "valid_amdhsa_metadata": valid_metadata,
            "zero_scratch_spills": zero_spills,
            "wave64_occupancy_constraints": occupancy_ok,
        },
        "failures": failures,
    }


def capture_isa_evidence(
    artifact_path: Path,
    *,
    candidate: Gfx90aLowLevelCandidate | None = None,
    constraint: Wave64OccupancyConstraint | None = None,
    llvm_bin: Path | None = None,
    require_hsaco_et_dyn: bool = True,
    strip_temp_dir: Path | None = None,
) -> dict[str, Any]:
    """Capture offline ELF header, AMDHSA metadata, disassembly mix, and safety gate verdict."""
    path = Path(artifact_path)
    tc = resolve_rocm_toolchain(llvm_bin)
    tools = tc["tools"]
    chr_mod = _load_check_hip_kernel_resources()
    eff_constraint = constraint or (
        candidate.occupancy_constraint if candidate is not None else Wave64OccupancyConstraint()
    )

    elf_hdr = inspect_elf_header(path)
    if not elf_hdr.get("valid_elf"):
        gate = evaluate_safety_gate_from_records(
            elf_header=elf_hdr,
            amdhsa_target=None,
            kernels=[],
            disasm_by_kernel={},
            constraint=eff_constraint,
            require_hsaco_et_dyn=require_hsaco_et_dyn,
        )
        return {
            "schema": SCHEMA_EVIDENCE,
            "artifact": path.name if strip_temp_dir is not None else str(path),
            "artifact_sha256": _sha256_file(path) if path.is_file() else None,
            "elf_header": elf_hdr,
            "amdhsa_target": None,
            "kernels": [],
            "gate": gate,
        }

    notes_proc = _run_offline([tools["llvm-readelf"], "--notes", str(path)])
    amdhsa_target = _parse_amdhsa_target_from_notes(notes_proc.stdout)

    try:
        kernels, _chr_disasm = chr_mod._extract_from_binary_impl(
            path,
            target=GFX90A_BUNDLE_TARGET,
            bundler=tools["clang-offload-bundler"],
            readelf=tools["llvm-readelf"],
            objdump=tools["llvm-objdump"],
            disasm_audit=True,
            disasm_filter=".*",
            disasm_max_kernels=0,
        )
    except Exception as exc:
        gate = evaluate_safety_gate_from_records(
            elf_header={**elf_hdr, "valid_elf": False, "reason": f"extract_error: {exc}"},
            amdhsa_target=amdhsa_target,
            kernels=[],
            disasm_by_kernel={},
            constraint=eff_constraint,
            require_hsaco_et_dyn=require_hsaco_et_dyn,
        )
        return {
            "schema": SCHEMA_EVIDENCE,
            "artifact": path.name if strip_temp_dir is not None else str(path),
            "artifact_sha256": _sha256_file(path),
            "elf_header": elf_hdr,
            "amdhsa_target": amdhsa_target,
            "kernels": [],
            "gate": gate,
        }

    dis_proc = _run_offline(
        [tools["llvm-objdump"], "-d", f"--mcpu={GFX90A_ARCH}", "--no-show-raw-insn", str(path)]
    )
    res_map = {k.name: k for k in kernels}
    disasm_by_kernel = (
        _parse_extended_disasm_metrics(dis_proc.stdout, resource_map=res_map)
        if dis_proc.returncode == 0 and dis_proc.stdout
        else {}
    )

    gate = evaluate_safety_gate_from_records(
        elf_header=elf_hdr,
        amdhsa_target=amdhsa_target,
        kernels=kernels,
        disasm_by_kernel=disasm_by_kernel,
        constraint=eff_constraint,
        require_hsaco_et_dyn=require_hsaco_et_dyn,
    )

    kernel_records: list[dict[str, Any]] = []
    for kr in sorted(kernels, key=lambda item: item.name):
        drec = disasm_by_kernel.get(kr.name, {})
        rec = {
            "name": kr.name,
            "target": kr.target,
            "wavefront_size": kr.wavefront_size,
            "vgpr_count": kr.vgpr_count,
            "arch_vgpr_count": kr.arch_vgpr_count,
            "agpr_count": kr.agpr_count,
            "total_vgpr_count": kr.total_vgpr_count,
            "sgpr_count": kr.sgpr_count,
            "lds_bytes": kr.lds_bytes,
            "scratch_size": kr.scratch_size,
            "vgpr_spill": kr.vgpr_spill,
            "sgpr_spill": kr.sgpr_spill,
            "uses_dynamic_stack": kr.uses_dynamic_stack,
            "occupancy": {
                "max_waves_per_simd_gfx90a": kr.max_waves_per_simd_gfx90a,
                "vgpr_waves_per_simd_gfx90a": kr.vgpr_waves_per_simd_gfx90a,
                "sgpr_waves_per_simd_gfx90a": kr.sgpr_waves_per_simd_gfx90a,
                "lds_waves_per_simd_gfx90a": kr.lds_waves_per_simd_gfx90a,
                "cliff_headroom": chr_mod.compute_gfx90a_cliff_headroom(kr),
            },
            "instruction_mix": {
                "total_instructions": int(drec.get("total_instructions", 0)),
                "body_instructions": int(drec.get("body_instructions", 0)),
                "mfma_count": int(drec.get("mfma_count", 0)),
                "v_dot_count": int(drec.get("v_dot_count", 0)),
                "buffer_load_count": int(drec.get("buffer_load_count", 0)),
                "global_load_count": int(drec.get("global_load_count", 0)),
                "mem_load_count": int(drec.get("mem_load_count", 0)),
                "buffer_store_count": int(drec.get("buffer_store_count", 0)),
                "global_store_count": int(drec.get("global_store_count", 0)),
                "ds_read_count": int(drec.get("ds_read_count", 0)),
                "ds_write_count": int(drec.get("ds_write_count", 0)),
                "s_waitcnt_total": int(drec.get("waitcnt_total", 0)),
                "s_waitcnt_vmcnt0": int(drec.get("waitcnt_vmcnt0_count", 0)),
                "s_waitcnt_lgkmcnt0": int(drec.get("waitcnt_lgkmcnt0_count", 0)),
                "v_accvgpr_read": int(drec.get("accvgpr_read_count", 0)),
                "v_accvgpr_write": int(drec.get("accvgpr_write_count", 0)),
                "v_accvgpr_mov": int(drec.get("accvgpr_mov_count", 0)),
                "v_accvgpr_total": int(drec.get("accvgpr_total_count", 0)),
                "scratch_load": int(drec.get("scratch_load_count", 0)),
                "scratch_store": int(drec.get("scratch_store_count", 0)),
                "scratch_inst_count": int(drec.get("scratch_inst_count", 0)),
                "s_barrier_count": int(drec.get("s_barrier_count", 0)),
                "s_setprio_count": int(drec.get("s_setprio_count", 0)),
                "hot_loop_instructions": int(drec.get("hot_loop_instructions", 0)),
                "hot_loop_mfma_count": int(drec.get("hot_loop_mfma_count", 0)),
                "hot_loop_mem_load_count": int(drec.get("hot_loop_mem_load_count", 0)),
            },
            "mfma_load_interleave": drec.get("mfma_interleave", {}),
        }
        kernel_records.append(rec)

    return {
        "schema": SCHEMA_EVIDENCE,
        "artifact": path.name if strip_temp_dir is not None else str(path),
        "artifact_sha256": _sha256_file(path),
        "elf_header": elf_hdr,
        "amdhsa_target": amdhsa_target,
        "kernels": kernel_records,
        "gate": gate,
    }


def make_reference_subtier_a_candidate() -> Gfx90aLowLevelCandidate:
    """Reference sub-tier (a) HIP kernel exercising MFMA + LLVM scheduling builtins."""
    hip_source = """\
#include <hip/hip_runtime.h>

typedef float float4_t __attribute__((ext_vector_type(4)));

extern "C" __global__ __launch_bounds__(64) void ak_subtier_a_mfma_sched(
    const float * __restrict__ a,
    const float * __restrict__ b,
    float * __restrict__ out,
    int k_iters
) {
    int tid = threadIdx.x;
    float4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    __builtin_amdgcn_iglp_opt(0);
    for (int k = 0; k < k_iters; ++k) {
        float av = a[tid + k * 64];
        float bv = b[tid + k * 64];
        __builtin_amdgcn_sched_group_barrier(0x0020, 2, 0);
        __builtin_amdgcn_s_setprio(1);
        acc = __builtin_amdgcn_mfma_f32_16x16x4f32(av, bv, acc, 0, 0, 0);
        __builtin_amdgcn_s_setprio(0);
        __builtin_amdgcn_sched_group_barrier(0x0008, 1, 0);
        __builtin_amdgcn_sched_barrier(0);
    }
    out[tid] = acc[0];
}
"""
    mutations = (
        BuiltinMutation(
            kind="mfma_builtin",
            mechanism_id="gfx90a.mfma_before_barrier",
            intrinsic="__builtin_amdgcn_mfma_f32_16x16x4f32",
            target_symbol="ak_subtier_a_mfma_sched",
        ),
        BuiltinMutation(
            kind="iglp_opt",
            mechanism_id="gfx90a.iglp_opt0",
            params={"mode": 0},
            target_symbol="ak_subtier_a_mfma_sched",
        ),
        BuiltinMutation(
            kind="sched_group_barrier",
            mechanism_id="gfx90a.sched_group_barrier",
            params={"mask": 0x0020, "size": 2, "sync_id": 0},
            target_symbol="ak_subtier_a_mfma_sched",
        ),
        BuiltinMutation(
            kind="sched_barrier",
            mechanism_id="gfx90a.sched_barrier",
            params={"mask": 0},
            target_symbol="ak_subtier_a_mfma_sched",
        ),
        BuiltinMutation(
            kind="s_setprio",
            mechanism_id="gfx90a.s_setprio",
            params={"priority": 1},
            target_symbol="ak_subtier_a_mfma_sched",
        ),
    )
    return Gfx90aLowLevelCandidate(
        candidate_id="ak-gfx90a-subtier-a-ref",
        sub_tier=SUBTIER_HIP_BUILTINS,
        kernel_name="ak_subtier_a_mfma_sched",
        mechanism_id="gfx90a.sched_group_barrier",
        mutations=mutations,
        occupancy_constraint=Wave64OccupancyConstraint(
            wavefront_size=64,
            max_vgpr=64,
            mfma_targeted=True,
            max_lds_bytes=DEFAULT_WAVE64_MAX_LDS_BYTES,
            min_waves_per_simd=4,
        ),
        hip_source=hip_source,
        description="Reference sub-tier (a) HIP kernel with MFMA + LLVM scheduling builtins.",
    )


def make_reference_subtier_b_candidate() -> Gfx90aLowLevelCandidate:
    """Reference sub-tier (b) hand-written gfx90a ``.s`` kernel assembling to HSACO ``.co``."""
    asm_source = """\
.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.protected ak_subtier_b_vec_dot_asm
.globl ak_subtier_b_vec_dot_asm
.p2align 8
.type ak_subtier_b_vec_dot_asm,@function
ak_subtier_b_vec_dot_asm:
    s_load_dwordx4 s[0:3], s[4:5], 0x0
    s_load_dword s6, s[4:5], 0x10
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v0, 2, v0
    v_mov_b32_e32 v3, s1
    v_add_co_u32_e32 v2, vcc, s0, v0
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    global_load_dword v4, v[2:3], off
    v_mov_b32_e32 v8, 0
    v_mov_b32_e32 v9, 0
    v_mov_b32_e32 v10, 0
    v_mov_b32_e32 v11, 0
    s_waitcnt vmcnt(0)
    v_dot2_f32_f16 v5, v4, v4, v8
    v_mfma_f32_16x16x4f32 v[8:11], v4, v4, v[8:11]
    s_nop 7
    v_mul_f32_e32 v5, s6, v8
    v_mov_b32_e32 v3, s3
    v_add_co_u32_e32 v2, vcc, s2, v0
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    global_store_dword v[2:3], v5, off
    s_waitcnt vmcnt(0)
    s_endpgm
.Lfunc_end0:
    .size ak_subtier_b_vec_dot_asm, .Lfunc_end0-ak_subtier_b_vec_dot_asm

.rodata
.p2align 6, 0x0
.amdhsa_kernel ak_subtier_b_vec_dot_asm
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 20
    .amdhsa_user_sgpr_count 6
    .amdhsa_user_sgpr_private_segment_buffer 1
    .amdhsa_user_sgpr_dispatch_ptr 0
    .amdhsa_user_sgpr_queue_ptr 0
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_dispatch_id 0
    .amdhsa_user_sgpr_flat_scratch_init 0
    .amdhsa_user_sgpr_kernarg_preload_length 0
    .amdhsa_user_sgpr_kernarg_preload_offset 0
    .amdhsa_user_sgpr_private_segment_size 0
    .amdhsa_uses_dynamic_stack 0
    .amdhsa_system_sgpr_private_segment_wavefront_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 0
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_sgpr_workgroup_info 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 16
    .amdhsa_next_free_sgpr 16
    .amdhsa_accum_offset 16
    .amdhsa_reserve_vcc 1
    .amdhsa_reserve_flat_scratch 0
    .amdhsa_reserve_xnack_mask 1
    .amdhsa_float_round_mode_32 0
    .amdhsa_float_round_mode_16_64 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_dx10_clamp 1
    .amdhsa_ieee_mode 1
    .amdhsa_fp16_overflow 0
    .amdhsa_tg_split 0
    .amdhsa_exception_fp_ieee_invalid_op 0
    .amdhsa_exception_fp_denorm_src 0
    .amdhsa_exception_fp_ieee_div_zero 0
    .amdhsa_exception_fp_ieee_overflow 0
    .amdhsa_exception_fp_ieee_underflow 0
    .amdhsa_exception_fp_ieee_inexact 0
    .amdhsa_exception_int_div_zero 0
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.kernels:
  - .agpr_count:     0
    .args:
      - .actual_access:  read_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .offset:         16
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 20
    .max_flat_workgroup_size: 256
    .name:           ak_subtier_b_vec_dot_asm
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         ak_subtier_b_vec_dot_asm.kd
    .uses_dynamic_stack: false
    .vgpr_count:     16
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa--gfx90a
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
"""
    return Gfx90aLowLevelCandidate(
        candidate_id="ak-gfx90a-subtier-b-ref",
        sub_tier=SUBTIER_HAND_ASM_CO,
        kernel_name="ak_subtier_b_vec_dot_asm",
        mechanism_id="gfx90a.sched_group_barrier",
        occupancy_constraint=Wave64OccupancyConstraint(
            wavefront_size=64,
            max_vgpr=64,
            mfma_targeted=True,
            max_lds_bytes=DEFAULT_WAVE64_MAX_LDS_BYTES,
            min_waves_per_simd=8,
        ),
        asm_source=asm_source,
        description="Reference sub-tier (b) hand-written gfx90a .s kernel assembled to HSACO .co.",
    )


def _assert_receipt_hygiene(payload: dict[str, Any]) -> None:
    text = json.dumps(payload, sort_keys=True)
    if "/tmp/" in text:
        raise Gfx90aSurfaceError("Receipt hygiene violation: '/tmp/' string detected")
    long_nums = re.findall(r"(?<![A-Za-z0-9_])\d{12,19}(?![A-Za-z0-9_])", text)
    if long_nums:
        raise Gfx90aSurfaceError(
            f"Receipt hygiene violation: 12-19 digit numeric strings detected: {long_nums[:5]}"
        )


def build_offline_receipt(*, llvm_bin: Path | None = None) -> dict[str, Any]:
    """Compile and audit both sub-tier reference kernels offline and return receipt JSON."""
    tc = resolve_rocm_toolchain(llvm_bin)
    chr_mod = _load_check_hip_kernel_resources()
    cand_a = make_reference_subtier_a_candidate()
    cand_b = make_reference_subtier_b_candidate()

    with tempfile.TemporaryDirectory(prefix="ak_gfx90a_surf_") as td:
        td_path = Path(td)
        art_a = compile_subtier_a_hip(cand_a, td_path / "subtier_a", llvm_bin=llvm_bin)
        ev_a = capture_isa_evidence(
            art_a.code_object_path,
            candidate=cand_a,
            llvm_bin=llvm_bin,
            strip_temp_dir=td_path,
        )

        art_b = compile_subtier_b_asm_co(cand_b, td_path / "subtier_b", llvm_bin=llvm_bin)
        ev_b = capture_isa_evidence(
            art_b.code_object_path,
            candidate=cand_b,
            llvm_bin=llvm_bin,
            strip_temp_dir=td_path,
        )

        # Negative fail-closed controls (synthetic spill, bad arch, invalid ELF)
        spill_kr = chr_mod.KernelResource.build(
            name="synthetic_spill_kernel",
            vgpr_count=72,
            agpr_count=0,
            sgpr_count=32,
            scratch_size=64,
            vgpr_spill=4,
            sgpr_spill=0,
            uses_dynamic_stack=False,
            wavefront_size=64,
            target=GFX90A_TARGET,
        )
        neg_spill_gate = evaluate_safety_gate_from_records(
            elf_header=ev_b["elf_header"],
            amdhsa_target=GFX90A_TARGET,
            kernels=[spill_kr],
            disasm_by_kernel={"synthetic_spill_kernel": {"scratch_inst_count": 2}},
            constraint=Wave64OccupancyConstraint(wavefront_size=64, max_vgpr=64, mfma_targeted=False),
        )
        bad_arch_hdr = dict(ev_b["elf_header"], mach_id=0x42, mach_name="mach_0x42")
        neg_arch_gate = evaluate_safety_gate_from_records(
            elf_header=bad_arch_hdr,
            amdhsa_target="amdgcn-amd-amdhsa--gfx942",
            kernels=[
                chr_mod.KernelResource.build(
                    name="synthetic_gfx942_kernel",
                    vgpr_count=16,
                    sgpr_count=16,
                    wavefront_size=64,
                    target="amdgcn-amd-amdhsa--gfx942",
                )
            ],
            disasm_by_kernel={},
        )
        bad_elf_path = td_path / "corrupt.co"
        bad_elf_path.write_bytes(b"NOT_AN_ELF_OBJECT")
        neg_elf_ev = capture_isa_evidence(
            bad_elf_path,
            llvm_bin=llvm_bin,
            strip_temp_dir=td_path,
        )

    receipt: dict[str, Any] = {
        "schema": SCHEMA_RECEIPT,
        "task_id": "AK-GFX90A-ASM-SURFACE",
        "handoff_ref": "handoffs/active/autokernel-loop.md:193",
        "date_utc": "2026-12-01",
        "offline_only": True,
        "gpu_touched": False,
        "cpu_affinity": "taskset -c 1",
        "offline_env": OFFLINE_ENV_OVERRIDES,
        "toolchain": tc,
        "surface_module": "scripts/kernel_rnd/autokernel/gfx90a_asm_surface.py",
        "test_module": "tests/test_ak_gfx90a_asm_surface.py",
        "subtier_a_hip_builtins": {
            "candidate": cand_a.to_dict(),
            "candidate_digest": cand_a.candidate_digest(),
            "artifact": art_a.to_dict(strip_temp_dir=td_path),
            "isa_evidence": ev_a,
        },
        "subtier_b_hand_asm_co": {
            "candidate": cand_b.to_dict(),
            "candidate_digest": cand_b.candidate_digest(),
            "artifact": art_b.to_dict(strip_temp_dir=td_path),
            "isa_evidence": ev_b,
        },
        "fail_closed_controls": {
            "synthetic_spill_rejected": not neg_spill_gate["passed"],
            "synthetic_spill_rules": sorted({f["rule"] for f in neg_spill_gate["failures"]}),
            "synthetic_bad_arch_rejected": not neg_arch_gate["passed"],
            "synthetic_bad_arch_rules": sorted({f["rule"] for f in neg_arch_gate["failures"]}),
            "invalid_elf_rejected": not neg_elf_ev["gate"]["passed"],
            "invalid_elf_rules": sorted({f["rule"] for f in neg_elf_ev["gate"]["failures"]}),
        },
        "verdict": (
            "OFFLINE_SURFACE_READY"
            if (
                ev_a["gate"]["passed"]
                and ev_b["gate"]["passed"]
                and not neg_spill_gate["passed"]
                and not neg_arch_gate["passed"]
                and not neg_elf_ev["gate"]["passed"]
            )
            else "FAILED"
        ),
    }
    _assert_receipt_hygiene(receipt)
    return receipt


def write_offline_receipt(out_path: Path, *, llvm_bin: Path | None = None) -> dict[str, Any]:
    receipt = build_offline_receipt(llvm_bin=llvm_bin)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--emit-receipt",
        type=Path,
        default=None,
        help="Build reference sub-tier (a) & (b) kernels offline and write receipt JSON.",
    )
    parser.add_argument(
        "--audit-binary",
        type=Path,
        default=None,
        help="Run offline ISA evidence capture + fail-closed gate on an existing .co/.o/.hipfb.",
    )
    parser.add_argument(
        "--llvm-bin",
        type=Path,
        default=None,
        help=f"ROCm LLVM bin directory (default: {ROCM_LLVM_BIN}).",
    )
    args = parser.parse_args(argv)

    if args.emit_receipt is not None:
        receipt = write_offline_receipt(args.emit_receipt, llvm_bin=args.llvm_bin)
        print(json.dumps({"verdict": receipt["verdict"], "path": str(args.emit_receipt)}, indent=2))
        return 0 if receipt["verdict"] == "OFFLINE_SURFACE_READY" else 2

    if args.audit_binary is not None:
        ev = capture_isa_evidence(args.audit_binary, llvm_bin=args.llvm_bin, require_hsaco_et_dyn=False)
        print(json.dumps(ev, indent=2, sort_keys=True))
        return 0 if ev["gate"]["passed"] else 2

    parser.error("Specify --emit-receipt PATH or --audit-binary PATH.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
