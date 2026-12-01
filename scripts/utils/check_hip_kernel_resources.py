#!/usr/bin/env python3
"""Zero-GPU static gfx90a (CDNA2 / MI210) HIP kernel resource & spill regression gate.

Implements C24-HIP-STATIC-SPILL-GATE (two-layer static audit):
  Layer 1 (post-link, <5 s, ccache-safe):
    Extracts NT_AMDGPU_METADATA (`amdhsa.kernels`) from HIP shared libraries
    (`.so`), executables, raw offload bundles, or standalone/embedded `.co`
    code objects via:
      objcopy --only-section=.hip_fatbin -O binary
      -> clang-offload-bundler --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx90a --type=o
      -> llvm-readelf --notes
  Layer 2 (single-TU dev loop, extended llama.cpp #32365):
    Parses Clang `-Xarch_device -fsave-optimization-record=yaml` `.opt.yaml`
    remarks from the `kernel-resource-usage` pass across all 10 keys
    (FunctionName, NumSGPR, NumVGPR, NumAGPR, ScratchSize, DynamicStack,
    Occupancy, SGPRSpill, VGPRSpill, BytesLDS).

Derived occupancy uses the exact CDNA2 `gfx90a` hardware resource model:
  - 512 unified ArchVGPR + AccVGPR registers per SIMD (8-reg alloc granularity,
    4-reg accum_offset alignment, <=256 ArchVGPR, <=256 AccVGPR)
  - 800 SGPRs per SIMD
  - 64 KiB (65,536 B) LDS per CU (4 SIMDs/CU, 512 B allocation granularity)
  - 8 waves max per SIMD

Exit codes:
  0  Success (and regression gate passed if --baseline was provided)
  1  Invocation / missing tool / extraction error
  2  Regression gate failure (--baseline detected one or more regressions)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable

import yaml

YAML_SAFE_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

DEFAULT_TARGET = "hipv4-amdgcn-amd-amdhsa--gfx90a"
DEFAULT_OBJCOPY = "objcopy"
DEFAULT_BUNDLER = "/opt/rocm/llvm/bin/clang-offload-bundler"
DEFAULT_READELF = "/opt/rocm/llvm/bin/llvm-readelf"
DEFAULT_OBJDUMP = "/opt/rocm/llvm/bin/llvm-objdump"
DEFAULT_CPU_OBJDUMP = "/opt/AMD/aocc-compiler-5.0.0/bin/llvm-objdump"
DEFAULT_LLVM_MCA = "/opt/AMD/aocc-compiler-5.0.0/bin/llvm-mca"
DEFAULT_DISASM_FILTER = (
    r"mul_mat_q|mul_mat_vec_q|flash_attn|gv7|gdn|delta_net|mmq|mmvq|q8_skinny|q8mf|q8pc"
)
DEFAULT_CPU_MCA_FILTER = r"iqk|gemm|mul_mat"

OFFLOAD_BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
COMPRESSED_BUNDLE_MAGIC = b"CCOB"
ELF_MAGIC = b"\x7fELF"
EM_AMDGPU = 224

# CDNA2 (MI210 / gfx90a) architectural resource constants
GFX90A_MAX_WAVES_PER_SIMD = 8
GFX90A_SIMDS_PER_CU = 4
GFX90A_VGPR_BUDGET_PER_SIMD = 512
GFX90A_MAX_ARCH_VGPRS = 256
GFX90A_MAX_AGPRS = 256
GFX90A_VGPR_GRANULARITY = 8
GFX90A_ACCUM_OFFSET_GRANULARITY = 4
GFX90A_SGPR_BUDGET_PER_SIMD = 800
GFX90A_LDS_BYTES_PER_CU = 65536
GFX90A_LDS_GRANULARITY = 512

# CDNA2/3/4 targets with unified ArchVGPR+AccVGPR files where LLVM AMDHSA
# `.vgpr_count` already records TotalNumVGPRs = alignUp(ArchVGPR, 4) + AGPR.
UNIFIED_VGPR_TARGETS = ("gfx90a", "gfx940", "gfx941", "gfx942", "gfx950")

SCHEMA_VERSION = "1.0"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_REGRESSION = 2


class _OptYamlLoader(YAML_SAFE_LOADER):  # type: ignore[misc,valid-type]
    """Safe YAML loader that accepts LLVM remark tags (!Analysis, !Passed, !Missed)."""


def _construct_unknown_tag(
    loader: yaml.Loader, tag_suffix: str, node: yaml.Node
) -> Any:
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node)
    return loader.construct_scalar(node)


_OptYamlLoader.add_multi_constructor("!", _construct_unknown_tag)


def align_up(value: int, granularity: int) -> int:
    if value <= 0:
        return 0
    return ((value + granularity - 1) // granularity) * granularity


def _parse_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return int(value) if isinstance(value, bool) else default
    if isinstance(value, int):
        return value
    s = str(value).strip()
    if not s:
        return default
    try:
        return int(s, 0)
    except ValueError:
        return default


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    s = str(value).strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no", ""}:
        return False
    return default


def is_unified_vgpr_target(target: str | None) -> bool:
    if not target:
        return False
    tl = target.lower()
    return any(tok in tl for tok in UNIFIED_VGPR_TARGETS)


def compute_gfx90a_occupancy(
    vgpr_count: int,
    agpr_count: int,
    sgpr_count: int,
    lds_bytes: int,
    wavefront_size: int = 64,
    max_flat_workgroup_size: int | None = None,
    vgpr_count_includes_agpr: bool = False,
    compiler_occupancy: int | None = None,
) -> dict[str, int]:
    """Compute CDNA2 (gfx90a) unified VGPR+AGPR, SGPR, and LDS wave occupancy.

    On gfx90a:
      - Unified VGPR file holds 512 registers/SIMD, allocated in blocks of 8.
        ArchVGPRs (max 256) precede AccVGPRs (max 256) at 4-reg-aligned
        `accum_offset`.
      - In ELF NT_AMDGPU_METADATA for gfx90a, LLVM already writes
        `.vgpr_count = alignUp(ArchVGPR, 4) + AGPR` (when AGPR > 0).
      - In Clang `.opt.yaml` (`kernel-resource-usage`), `NumVGPR` and `NumAGPR`
        are reported separately.
      - SGPR budget is 800 SGPRs/SIMD (max 8 waves/SIMD).
      - LDS budget is 64 KiB (65,536 B) per CU (4 SIMDs/CU, 512 B alloc gran).
    """
    vgpr_count = max(0, vgpr_count)
    agpr_count = max(0, agpr_count)
    sgpr_count = max(0, sgpr_count)
    lds_bytes = max(0, lds_bytes)
    wf = wavefront_size if wavefront_size > 0 else 64

    if vgpr_count_includes_agpr and (agpr_count == 0 or vgpr_count >= agpr_count):
        total_vgprs = vgpr_count
        arch_vgprs = vgpr_count - agpr_count if agpr_count > 0 else vgpr_count
    else:
        arch_vgprs = vgpr_count
        if agpr_count > 0:
            total_vgprs = align_up(arch_vgprs, GFX90A_ACCUM_OFFSET_GRANULARITY) + agpr_count
        else:
            total_vgprs = arch_vgprs

    # VGPR + AGPR unified occupancy tier
    if (
        arch_vgprs > GFX90A_MAX_ARCH_VGPRS
        or agpr_count > GFX90A_MAX_AGPRS
        or total_vgprs > GFX90A_VGPR_BUDGET_PER_SIMD
    ):
        vgpr_waves = 0
    elif total_vgprs == 0:
        vgpr_waves = GFX90A_MAX_WAVES_PER_SIMD
    else:
        alloc_vgprs = align_up(total_vgprs, GFX90A_VGPR_GRANULARITY)
        vgpr_waves = (
            0
            if alloc_vgprs > GFX90A_VGPR_BUDGET_PER_SIMD
            else min(GFX90A_MAX_WAVES_PER_SIMD, GFX90A_VGPR_BUDGET_PER_SIMD // alloc_vgprs)
        )

    # SGPR occupancy limit (800 SGPRs/SIMD)
    if sgpr_count == 0:
        sgpr_waves = GFX90A_MAX_WAVES_PER_SIMD
    else:
        sgpr_waves = min(GFX90A_MAX_WAVES_PER_SIMD, GFX90A_SGPR_BUDGET_PER_SIMD // sgpr_count)

    # LDS occupancy limit (64 KiB/CU across 4 SIMDs)
    if lds_bytes == 0:
        lds_waves = GFX90A_MAX_WAVES_PER_SIMD
    elif lds_bytes > GFX90A_LDS_BYTES_PER_CU:
        lds_waves = 0
    else:
        lds_alloc = align_up(lds_bytes, GFX90A_LDS_GRANULARITY)
        max_wgs_per_cu = GFX90A_LDS_BYTES_PER_CU // lds_alloc
        if max_flat_workgroup_size is not None and max_flat_workgroup_size > 0:
            waves_per_wg = max(1, (max_flat_workgroup_size + wf - 1) // wf)
            max_waves_per_cu = max_wgs_per_cu * waves_per_wg
            lds_waves = min(
                GFX90A_MAX_WAVES_PER_SIMD,
                (max_waves_per_cu + GFX90A_SIMDS_PER_CU - 1) // GFX90A_SIMDS_PER_CU,
            )
        elif compiler_occupancy is not None:
            lds_waves = min(GFX90A_MAX_WAVES_PER_SIMD, max(0, compiler_occupancy))
        else:
            # Default 256-thread WG (4 waves/WG = 1 wave/SIMD per WG)
            lds_waves = min(GFX90A_MAX_WAVES_PER_SIMD, max_wgs_per_cu)

    max_waves = min(GFX90A_MAX_WAVES_PER_SIMD, vgpr_waves, sgpr_waves, lds_waves)
    if compiler_occupancy is not None:
        max_waves = min(max_waves, max(0, compiler_occupancy))

    return {
        "arch_vgpr_count": arch_vgprs,
        "total_vgpr_count": total_vgprs,
        "vgpr_waves_per_simd_gfx90a": vgpr_waves,
        "sgpr_waves_per_simd_gfx90a": sgpr_waves,
        "lds_waves_per_simd_gfx90a": lds_waves,
        "max_waves_per_simd_gfx90a": max_waves,
    }


@dataclass
class KernelResource:
    name: str
    vgpr_count: int
    agpr_count: int
    sgpr_count: int
    scratch_size: int
    lds_bytes: int
    vgpr_spill: int
    sgpr_spill: int
    uses_dynamic_stack: bool
    wavefront_size: int
    max_waves_per_simd_gfx90a: int
    total_vgpr_count: int
    arch_vgpr_count: int
    vgpr_waves_per_simd_gfx90a: int
    sgpr_waves_per_simd_gfx90a: int
    lds_waves_per_simd_gfx90a: int
    max_flat_workgroup_size: int | None = None
    vgpr_count_includes_agpr: bool = False
    compiler_occupancy: int | None = None
    source: str = "elf_notes"
    target: str | None = None
    origin: str | None = None
    debug_loc: dict[str, Any] | None = None

    @classmethod
    def build(
        cls,
        *,
        name: str,
        vgpr_count: int,
        agpr_count: int = 0,
        sgpr_count: int = 0,
        scratch_size: int = 0,
        lds_bytes: int = 0,
        vgpr_spill: int = 0,
        sgpr_spill: int = 0,
        uses_dynamic_stack: bool = False,
        wavefront_size: int = 64,
        max_flat_workgroup_size: int | None = None,
        vgpr_count_includes_agpr: bool = False,
        compiler_occupancy: int | None = None,
        source: str = "elf_notes",
        target: str | None = None,
        origin: str | None = None,
        debug_loc: dict[str, Any] | None = None,
    ) -> "KernelResource":
        occ = compute_gfx90a_occupancy(
            vgpr_count=vgpr_count,
            agpr_count=agpr_count,
            sgpr_count=sgpr_count,
            lds_bytes=lds_bytes,
            wavefront_size=wavefront_size,
            max_flat_workgroup_size=max_flat_workgroup_size,
            vgpr_count_includes_agpr=vgpr_count_includes_agpr,
            compiler_occupancy=compiler_occupancy,
        )
        return cls(
            name=name,
            vgpr_count=vgpr_count,
            agpr_count=agpr_count,
            sgpr_count=sgpr_count,
            scratch_size=scratch_size,
            lds_bytes=lds_bytes,
            vgpr_spill=vgpr_spill,
            sgpr_spill=sgpr_spill,
            uses_dynamic_stack=uses_dynamic_stack,
            wavefront_size=wavefront_size,
            max_waves_per_simd_gfx90a=occ["max_waves_per_simd_gfx90a"],
            total_vgpr_count=occ["total_vgpr_count"],
            arch_vgpr_count=occ["arch_vgpr_count"],
            vgpr_waves_per_simd_gfx90a=occ["vgpr_waves_per_simd_gfx90a"],
            sgpr_waves_per_simd_gfx90a=occ["sgpr_waves_per_simd_gfx90a"],
            lds_waves_per_simd_gfx90a=occ["lds_waves_per_simd_gfx90a"],
            max_flat_workgroup_size=max_flat_workgroup_size,
            vgpr_count_includes_agpr=vgpr_count_includes_agpr,
            compiler_occupancy=compiler_occupancy,
            source=source,
            target=target,
            origin=origin,
            debug_loc=debug_loc,
        )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "vgpr_count": self.vgpr_count,
            "agpr_count": self.agpr_count,
            "arch_vgpr_count": self.arch_vgpr_count,
            "total_vgpr_count": self.total_vgpr_count,
            "sgpr_count": self.sgpr_count,
            "scratch_size": self.scratch_size,
            "lds_bytes": self.lds_bytes,
            "vgpr_spill": self.vgpr_spill,
            "sgpr_spill": self.sgpr_spill,
            "uses_dynamic_stack": self.uses_dynamic_stack,
            "wavefront_size": self.wavefront_size,
            "max_waves_per_simd_gfx90a": self.max_waves_per_simd_gfx90a,
            "vgpr_waves_per_simd_gfx90a": self.vgpr_waves_per_simd_gfx90a,
            "sgpr_waves_per_simd_gfx90a": self.sgpr_waves_per_simd_gfx90a,
            "lds_waves_per_simd_gfx90a": self.lds_waves_per_simd_gfx90a,
            "vgpr_count_includes_agpr": self.vgpr_count_includes_agpr,
            "source": self.source,
        }
        if self.max_flat_workgroup_size is not None:
            d["max_flat_workgroup_size"] = self.max_flat_workgroup_size
        if self.compiler_occupancy is not None:
            d["compiler_occupancy"] = self.compiler_occupancy
        if self.target is not None:
            d["target"] = self.target
        if self.origin is not None:
            d["origin"] = self.origin
        if self.debug_loc is not None:
            d["debug_loc"] = self.debug_loc
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KernelResource":
        name = str(data["name"])
        vgpr_count = _parse_int(data.get("vgpr_count"), 0)
        agpr_count = _parse_int(data.get("agpr_count"), 0)
        sgpr_count = _parse_int(data.get("sgpr_count"), 0)
        scratch_size = _parse_int(data.get("scratch_size"), 0)
        lds_bytes = _parse_int(data.get("lds_bytes"), 0)
        vgpr_spill = _parse_int(data.get("vgpr_spill"), 0)
        sgpr_spill = _parse_int(data.get("sgpr_spill"), 0)
        uses_dynamic_stack = _parse_bool(data.get("uses_dynamic_stack"), False)
        wavefront_size = _parse_int(data.get("wavefront_size"), 64)
        max_wg = data.get("max_flat_workgroup_size")
        max_wg_int = _parse_int(max_wg) if max_wg is not None else None
        comp_occ = data.get("compiler_occupancy")
        comp_occ_int = _parse_int(comp_occ) if comp_occ is not None else None

        if "vgpr_count_includes_agpr" in data:
            includes_agpr = _parse_bool(data["vgpr_count_includes_agpr"], False)
        else:
            # If omitted in hand-crafted JSON, only assume unified total when vgpr_count > 256.
            includes_agpr = vgpr_count > GFX90A_MAX_ARCH_VGPRS

        return cls.build(
            name=name,
            vgpr_count=vgpr_count,
            agpr_count=agpr_count,
            sgpr_count=sgpr_count,
            scratch_size=scratch_size,
            lds_bytes=lds_bytes,
            vgpr_spill=vgpr_spill,
            sgpr_spill=sgpr_spill,
            uses_dynamic_stack=uses_dynamic_stack,
            wavefront_size=wavefront_size,
            max_flat_workgroup_size=max_wg_int,
            vgpr_count_includes_agpr=includes_agpr,
            compiler_occupancy=comp_occ_int,
            source=str(data.get("source", "json")),
            target=data.get("target"),
            origin=data.get("origin"),
            debug_loc=data.get("debug_loc"),
        )


@dataclass
class GateViolation:
    kernel: str
    rule: str
    baseline: Any
    candidate: Any
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel": self.kernel,
            "rule": self.rule,
            "baseline": self.baseline,
            "candidate": self.candidate,
            "detail": self.detail,
        }


@dataclass
class GateReport:
    passed: bool
    matched_count: int
    baseline_count: int
    candidate_count: int
    new_kernels: list[str]
    removed_kernels: list[str]
    violations: list[GateViolation]
    improvements: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "matched_count": self.matched_count,
            "baseline_count": self.baseline_count,
            "candidate_count": self.candidate_count,
            "new_kernels_count": len(self.new_kernels),
            "removed_kernels_count": len(self.removed_kernels),
            "violations_count": len(self.violations),
            "improvements_count": len(self.improvements),
            "violations": [v.to_dict() for v in self.violations],
            "improvements": self.improvements,
        }


def _worst_case_rank(k: KernelResource) -> tuple[int, ...]:
    """Deterministic worst-case ordering when a static kernel appears in multiple TUs."""
    return (
        1 if k.uses_dynamic_stack else 0,
        k.scratch_size,
        k.vgpr_spill,
        k.sgpr_spill,
        -k.max_waves_per_simd_gfx90a,
        -k.vgpr_waves_per_simd_gfx90a,
        k.total_vgpr_count,
        k.agpr_count,
        k.lds_bytes,
        k.sgpr_count,
    )


def deduplicate_kernels(kernels: Iterable[KernelResource]) -> list[KernelResource]:
    """Deduplicate kernels by name, keeping the conservative worst-case profile."""
    best: dict[str, KernelResource] = {}
    for k in kernels:
        prev = best.get(k.name)
        if prev is None or _worst_case_rank(k) > _worst_case_rank(prev):
            best[k.name] = k
    return sorted(best.values(), key=lambda x: x.name)


def filter_kernels(
    kernels: Iterable[KernelResource], pattern: str | None
) -> list[KernelResource]:
    if not pattern:
        return list(kernels)
    rx = re.compile(pattern)
    return [k for k in kernels if rx.search(k.name)]


def _extract_amdgpu_yaml_docs_with_files(
    notes_text: str, default_file: str | None = None
) -> list[tuple[str, str | None]]:
    """Extract `(yaml_doc, co_file)` pairs from `llvm-readelf --notes` output."""
    docs: list[tuple[str, str | None]] = []
    cur_doc: list[str] | None = None
    cur_file: str | None = default_file
    skip_indent: int | None = None

    for line in notes_text.splitlines():
        stripped = line.strip()
        if line.startswith("File: "):
            if cur_doc:
                docs.append(("\n".join(cur_doc), cur_file))
                cur_doc = None
            cur_file = line[6:].strip() or default_file
            skip_indent = None
            continue

        if stripped == "---":
            if cur_doc:
                docs.append(("\n".join(cur_doc), cur_file))
            cur_doc = []
            skip_indent = None
            continue

        if cur_doc is None:
            continue

        if stripped == "..." or line.startswith("Displaying notes found"):
            if cur_doc:
                docs.append(("\n".join(cur_doc), cur_file))
            cur_doc = None
            skip_indent = None
            continue

        if skip_indent is not None:
            if not stripped:
                continue
            indent = len(line) - len(line.lstrip(" "))
            if indent > skip_indent:
                continue
            skip_indent = None

        if stripped == ".args:":
            skip_indent = len(line) - len(line.lstrip(" "))
            continue
        if stripped == "- .args:":
            # Preserve YAML sequence marker while skipping nested arg list
            prefix_len = len(line) - len(line.lstrip(" "))
            cur_doc.append((" " * prefix_len) + "- .args: []")
            skip_indent = prefix_len + 2
            continue

        cur_doc.append(line)

    if cur_doc:
        docs.append(("\n".join(cur_doc), cur_file))

    return docs


def _extract_amdgpu_yaml_docs(notes_text: str) -> list[str]:
    """Extract `--- ...` AMDGPU metadata YAML blocks while stripping verbose `.args:` trees."""
    return [doc for doc, _ in _extract_amdgpu_yaml_docs_with_files(notes_text)]


def _parse_elf_notes_with_files(
    notes_text: str, origin: str | None = None, default_file: str | None = None
) -> list[tuple[KernelResource, str | None]]:
    """Parse `llvm-readelf --notes` output into `(KernelResource, co_file)` pairs."""
    results: list[tuple[KernelResource, str | None]] = []
    for doc_str, co_file in _extract_amdgpu_yaml_docs_with_files(
        notes_text, default_file=default_file
    ):
        if "amdhsa.kernels" not in doc_str:
            continue
        try:
            doc = yaml.load(doc_str, Loader=YAML_SAFE_LOADER)
        except yaml.YAMLError:
            continue
        if not isinstance(doc, dict):
            continue
        raw_kernels = doc.get("amdhsa.kernels")
        if not isinstance(raw_kernels, list):
            continue

        target = doc.get("amdhsa.target")
        target_str = str(target) if target is not None else None
        unified_target = is_unified_vgpr_target(target_str)

        for entry in raw_kernels:
            if not isinstance(entry, dict):
                continue
            name = entry.get(".name") or entry.get(".symbol")
            if not name:
                continue
            name_str = str(name)
            vgpr_count = _parse_int(entry.get(".vgpr_count"), 0)
            agpr_count = _parse_int(entry.get(".agpr_count"), 0)
            sgpr_count = _parse_int(entry.get(".sgpr_count"), 0)
            scratch_size = _parse_int(entry.get(".private_segment_fixed_size"), 0)
            lds_bytes = _parse_int(entry.get(".group_segment_fixed_size"), 0)
            vgpr_spill = _parse_int(entry.get(".vgpr_spill_count"), 0)
            sgpr_spill = _parse_int(entry.get(".sgpr_spill_count"), 0)
            uses_dynamic_stack = _parse_bool(entry.get(".uses_dynamic_stack"), False)
            wavefront_size = _parse_int(entry.get(".wavefront_size"), 64)

            max_wg = entry.get(".max_flat_workgroup_size")
            max_wg_int: int | None = _parse_int(max_wg) if max_wg is not None else None
            if max_wg_int is None:
                reqd_wg = entry.get(".reqd_workgroup_size")
                if isinstance(reqd_wg, list) and len(reqd_wg) == 3:
                    prod = 1
                    for dim in reqd_wg:
                        prod *= max(1, _parse_int(dim, 1))
                    max_wg_int = prod

            if target_str is not None:
                includes_agpr = unified_target and (
                    agpr_count == 0 or vgpr_count >= agpr_count
                )
            else:
                includes_agpr = vgpr_count > GFX90A_MAX_ARCH_VGPRS

            kr = KernelResource.build(
                name=name_str,
                vgpr_count=vgpr_count,
                agpr_count=agpr_count,
                sgpr_count=sgpr_count,
                scratch_size=scratch_size,
                lds_bytes=lds_bytes,
                vgpr_spill=vgpr_spill,
                sgpr_spill=sgpr_spill,
                uses_dynamic_stack=uses_dynamic_stack,
                wavefront_size=wavefront_size,
                max_flat_workgroup_size=max_wg_int,
                vgpr_count_includes_agpr=includes_agpr,
                source="elf_notes",
                target=target_str,
                origin=origin,
            )
            results.append((kr, co_file))
    return results


def parse_elf_notes_text(
    notes_text: str, origin: str | None = None
) -> list[KernelResource]:
    """Parse `llvm-readelf --notes` NT_AMDGPU_METADATA output into KernelResource records."""
    return [k for k, _ in _parse_elf_notes_with_files(notes_text, origin=origin)]


def parse_opt_yaml_text(
    yaml_text: str, origin: str | None = None
) -> list[KernelResource]:
    """Parse Clang `-fsave-optimization-record=yaml` (`kernel-resource-usage`) remarks."""
    if not yaml_text.strip():
        return []

    records: list[dict[str, Any]] = []
    active: dict[str, dict[str, Any]] = {}

    for doc in yaml.load_all(yaml_text, Loader=_OptYamlLoader):
        if not isinstance(doc, dict):
            continue
        if doc.get("Pass") != "kernel-resource-usage":
            continue

        remark_name = str(doc.get("Name", "")).strip()
        func = str(doc.get("Function", "")).strip()
        args_list = doc.get("Args")
        args_map: dict[str, Any] = {}
        if isinstance(args_list, list):
            for item in args_list:
                if isinstance(item, dict):
                    for k, v in item.items():
                        if k != "String":
                            args_map[str(k)] = v

        if not func and "FunctionName" in args_map:
            func = str(args_map["FunctionName"]).strip()
        if not func:
            continue

        # A repeated FunctionName remark starts a fresh record for the same symbol.
        if remark_name == "FunctionName" and func in active:
            records.append(active.pop(func))

        rec = active.get(func)
        if rec is None:
            rec = {"name": func}
            active[func] = rec

        if "debug_loc" not in rec and isinstance(doc.get("DebugLoc"), dict):
            dl = doc["DebugLoc"]
            rec["debug_loc"] = {
                "file": dl.get("File"),
                "line": _parse_int(dl.get("Line"), 0),
                "column": _parse_int(dl.get("Column"), 0),
            }

        val = args_map.get(remark_name)
        if remark_name == "FunctionName" and val is not None:
            rec["name"] = str(val).strip()
        elif remark_name == "NumVGPR":
            rec["vgpr_count"] = _parse_int(val, 0)
        elif remark_name == "NumAGPR":
            rec["agpr_count"] = _parse_int(val, 0)
        elif remark_name == "NumSGPR":
            rec["sgpr_count"] = _parse_int(val, 0)
        elif remark_name == "ScratchSize":
            rec["scratch_size"] = _parse_int(val, 0)
        elif remark_name == "BytesLDS":
            rec["lds_bytes"] = _parse_int(val, 0)
        elif remark_name == "VGPRSpill":
            rec["vgpr_spill"] = _parse_int(val, 0)
        elif remark_name == "SGPRSpill":
            rec["sgpr_spill"] = _parse_int(val, 0)
        elif remark_name == "DynamicStack":
            rec["uses_dynamic_stack"] = _parse_bool(val, False)
        elif remark_name == "Occupancy":
            rec["compiler_occupancy"] = _parse_int(val, 0)

    records.extend(active.values())

    results: list[KernelResource] = []
    for rec in records:
        results.append(
            KernelResource.build(
                name=rec["name"],
                vgpr_count=rec.get("vgpr_count", 0),
                agpr_count=rec.get("agpr_count", 0),
                sgpr_count=rec.get("sgpr_count", 0),
                scratch_size=rec.get("scratch_size", 0),
                lds_bytes=rec.get("lds_bytes", 0),
                vgpr_spill=rec.get("vgpr_spill", 0),
                sgpr_spill=rec.get("sgpr_spill", 0),
                uses_dynamic_stack=rec.get("uses_dynamic_stack", False),
                wavefront_size=64,
                max_flat_workgroup_size=None,
                vgpr_count_includes_agpr=False,
                compiler_occupancy=rec.get("compiler_occupancy"),
                source="opt_yaml",
                target="amdgcn-amd-amdhsa--gfx90a",
                origin=origin,
                debug_loc=rec.get("debug_loc"),
            )
        )
    return results


def extract_from_opt_yaml_path(path: Path) -> list[KernelResource]:
    """Load kernel-resource-usage remarks from a single .opt.yaml file or directory tree."""
    if not path.exists():
        raise FileNotFoundError(f"opt-yaml path not found: {path}")
    files = [path] if path.is_file() else sorted(path.rglob("*.opt.yaml"))
    results: list[KernelResource] = []
    for yf in files:
        text = yf.read_text(encoding="utf-8", errors="replace")
        results.extend(parse_opt_yaml_text(text, origin=str(yf)))
    return results


def split_offload_bundles(data: bytes) -> list[tuple[bytes, list[str] | None]]:
    """Split concatenated clang offload bundles (__CLANG_OFFLOAD_BUNDLE__ / CCOB).

    Returns a list of (bundle_bytes, triples_or_None). `triples` is parsed for
    uncompressed bundles so missing-target bundles can be skipped cleanly; for
    compressed CCOB bundles `triples` is None and passed to clang-offload-bundler.
    """
    bundles: list[tuple[bytes, list[str] | None]] = []
    pos = 0
    n = len(data)
    no_raw = False
    no_ccob = False

    while pos < n:
        idx_raw = -1 if no_raw else data.find(OFFLOAD_BUNDLE_MAGIC, pos)
        if idx_raw == -1:
            no_raw = True
        idx_ccob = -1 if no_ccob else data.find(COMPRESSED_BUNDLE_MAGIC, pos)
        if idx_ccob == -1:
            no_ccob = True

        if idx_raw == -1 and idx_ccob == -1:
            break
        if idx_raw == -1:
            idx = idx_ccob
        elif idx_ccob == -1:
            idx = idx_raw
        else:
            idx = idx_raw if idx_raw < idx_ccob else idx_ccob

        if idx == idx_raw:
            if idx + 32 > n:
                break
            num_entries = struct.unpack_from("<Q", data, idx + 24)[0]
            if num_entries == 0 or num_entries > 4096:
                pos = idx + len(OFFLOAD_BUNDLE_MAGIC)
                continue
            cur = idx + 32
            max_end = 32
            triples: list[str] = []
            valid = True
            for _ in range(num_entries):
                if cur + 24 > n:
                    valid = False
                    break
                off, sz, tlen = struct.unpack_from("<QQQ", data, cur)
                cur += 24
                if tlen > 1024 or cur + tlen > n:
                    valid = False
                    break
                triple = data[cur : cur + tlen].decode("utf-8", errors="replace")
                cur += tlen
                triples.append(triple)
                if off + sz > max_end:
                    max_end = off + sz
            if not valid or idx + max_end > n:
                # Fallback: slice to next magic
                next_idx = data.find(OFFLOAD_BUNDLE_MAGIC, idx + len(OFFLOAD_BUNDLE_MAGIC))
                end = next_idx if next_idx != -1 else n
                bundles.append((data[idx:end], None))
                pos = end
                continue
            bundles.append((data[idx : idx + max_end], triples))
            pos = idx + max_end
        else:
            # Compressed Clang Offload Bundle (CCOB):
            # v1: magic(4) version(2) method(2) total_size(4) uncompressed(4) hash(8)
            # v2/v3: magic(4) version(2) method(2) total_size(8) uncompressed(8) hash(8)
            if idx + 16 > n:
                pos = idx + 4
                continue
            version, method = struct.unpack_from("<HH", data, idx + 4)
            if version in (1, 2, 3) and method in (0, 1, 2):
                if version == 1:
                    total_size = struct.unpack_from("<I", data, idx + 8)[0]
                elif idx + 16 <= n:
                    total_size = struct.unpack_from("<Q", data, idx + 8)[0]
                else:
                    total_size = 0
                if 16 < total_size <= (n - idx):
                    bundles.append((data[idx : idx + total_size], None))
                    pos = idx + total_size
                    continue
            pos = idx + 4

    return bundles


def _match_bundle_target(triples: list[str] | None, target: str) -> str | None:
    if triples is None:
        return target
    if target in triples:
        return target
    prefix = target + ":"
    for t in triples:
        if t.startswith(prefix):
            return t
    return None


def _resolve_tool(configured: str, fallback_names: tuple[str, ...]) -> str:
    if os.path.sep in configured and os.path.isfile(configured):
        return configured
    found = shutil.which(configured)
    if found:
        return found
    for name in fallback_names:
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError(
        f"Required tool not found: {configured} (tried fallbacks: {', '.join(fallback_names)})"
    )


def _list_elf_sections(binary_path: Path, readelf: str) -> list[tuple[str, int, int]]:
    """Return list of (section_name, file_offset, size) for an ELF file."""
    proc = subprocess.run(
        [readelf, "-S", "-W", str(binary_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    sections: list[tuple[str, int, int]] = []
    # Match lines like: "  [ 9] .hip_fatbin PROGBITS 00000000001a3000 1a3000 36a15a0 ..."
    rx = re.compile(
        r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\b"
    )
    for line in proc.stdout.splitlines():
        m = rx.match(line)
        if m:
            sections.append((m.group(1), int(m.group(2), 16), int(m.group(3), 16)))
    return sections


def _extract_embedded_amdgpu_elfs(
    binary_path: Path, offset: int, size: int
) -> list[bytes]:
    """Scan a `.rodata` slice for embedded EM_AMDGPU (.co) ELF64 objects."""
    if size < 64:
        return []
    with binary_path.open("rb") as f:
        f.seek(offset)
        buf = f.read(size)

    blobs: list[bytes] = []
    pos = 0
    n = len(buf)
    while pos < n:
        idx = buf.find(ELF_MAGIC, pos)
        if idx == -1 or idx + 64 > n:
            break
        ei_class = buf[idx + 4]
        ei_data = buf[idx + 5]
        e_machine = struct.unpack_from("<H", buf, idx + 18)[0]
        if ei_class == 2 and ei_data == 1 and e_machine == EM_AMDGPU:
            e_shoff = struct.unpack_from("<Q", buf, idx + 40)[0]
            e_shentsize, e_shnum = struct.unpack_from("<HH", buf, idx + 58)
            if e_shoff > 0 and e_shnum > 0 and e_shentsize == 64:
                elf_size = e_shoff + e_shentsize * e_shnum
                if idx + elf_size <= n:
                    blobs.append(buf[idx : idx + elf_size])
                    pos = idx + elf_size
                    continue
        pos = idx + 4
    return blobs


def _run_readelf_notes_batched_with_files(
    co_files: list[str],
    readelf: str,
    origin: str,
    batch_size: int = 256,
) -> list[tuple[KernelResource, str | None]]:
    results: list[tuple[KernelResource, str | None]] = []
    for i in range(0, len(co_files), batch_size):
        batch = co_files[i : i + batch_size]
        default_file = batch[0] if len(batch) == 1 else None
        proc = subprocess.run(
            [readelf, "--notes", *batch],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            results.extend(
                _parse_elf_notes_with_files(
                    proc.stdout, origin=origin, default_file=default_file
                )
            )
        elif len(batch) > 1:
            # Isolate bad object so valid code objects still parse cleanly.
            for single in batch:
                sp = subprocess.run(
                    [readelf, "--notes", single],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if sp.returncode == 0 and sp.stdout:
                    results.extend(
                        _parse_elf_notes_with_files(
                            sp.stdout, origin=origin, default_file=single
                        )
                    )
    return results


def _run_readelf_notes_batched(
    co_files: list[str],
    readelf: str,
    origin: str,
    batch_size: int = 256,
) -> list[KernelResource]:
    return [
        k
        for k, _ in _run_readelf_notes_batched_with_files(
            co_files, readelf=readelf, origin=origin, batch_size=batch_size
        )
    ]


def _unbundle_fatbin_bytes_to_files(
    fatbin_bytes: bytes,
    target: str,
    bundler: str,
    readelf: str,
    workers: int,
    origin: str,
    td: str,
    prefix: str,
) -> list[tuple[KernelResource, str | None]]:
    bundles = split_offload_bundles(fatbin_bytes)
    if not bundles:
        return []

    work_items: list[tuple[int, bytes, str]] = []
    for idx, (blob, triples) in enumerate(bundles):
        matched = _match_bundle_target(triples, target)
        if matched is not None:
            work_items.append((idx, blob, matched))

    if not work_items:
        return []

    def _unbundle_one(item: tuple[int, bytes, str]) -> str | None:
        idx, blob, matched_target = item
        in_p = os.path.join(td, f"{prefix}_b{idx}.bin")
        out_p = os.path.join(td, f"{prefix}_co{idx}.o")
        with open(in_p, "wb") as f:
            f.write(blob)
        proc = subprocess.run(
            [
                bundler,
                "--unbundle",
                f"--targets={matched_target}",
                "--type=o",
                f"--input={in_p}",
                f"--output={out_p}",
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or not os.path.exists(out_p):
            return None
        if os.path.getsize(out_p) < 64:
            return None
        with open(out_p, "rb") as f:
            if f.read(4) != ELF_MAGIC:
                return None
        return out_p

    max_workers = max(1, min(workers, len(work_items)))
    if max_workers == 1:
        co_files = [p for p in (_unbundle_one(it) for it in work_items) if p is not None]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            co_files = [p for p in ex.map(_unbundle_one, work_items) if p is not None]

    if not co_files:
        return []
    return _run_readelf_notes_batched_with_files(co_files, readelf=readelf, origin=origin)


def _unbundle_fatbin_bytes(
    fatbin_bytes: bytes,
    target: str,
    bundler: str,
    readelf: str,
    workers: int,
    origin: str,
    td: str,
    prefix: str,
) -> list[KernelResource]:
    return [
        k
        for k, _ in _unbundle_fatbin_bytes_to_files(
            fatbin_bytes,
            target=target,
            bundler=bundler,
            readelf=readelf,
            workers=workers,
            origin=origin,
            td=td,
            prefix=prefix,
        )
    ]


def _extract_from_binary_impl(
    path: Path,
    *,
    target: str = DEFAULT_TARGET,
    objcopy: str = DEFAULT_OBJCOPY,
    bundler: str = DEFAULT_BUNDLER,
    readelf: str = DEFAULT_READELF,
    workers: int = 16,
    scan_embedded_co: bool = True,
    disasm_audit: bool = False,
    disasm_filter: str | None = None,
    disasm_max_kernels: int = 40,
    objdump: str = DEFAULT_OBJDUMP,
) -> tuple[list[KernelResource], dict[str, Any] | None]:
    """Extract NT_AMDGPU_METADATA and optionally run read-only gfx90a disasm audit."""
    if not path.exists():
        raise FileNotFoundError(f"Input binary not found: {path}")

    real_path = path.resolve()
    with real_path.open("rb") as f:
        head = f.read(64)

    readelf_bin = _resolve_tool(readelf, ("llvm-readelf", "readelf"))
    objdump_bin = (
        _resolve_tool(objdump, ("llvm-objdump",)) if disasm_audit else None
    )

    def _finalize(pairs: list[tuple[KernelResource, str | None]]) -> tuple[list[KernelResource], dict[str, Any] | None]:
        kernels = [k for k, _ in pairs]
        if not disasm_audit or objdump_bin is None:
            return kernels, None
        audit = _run_disasm_audit_on_pairs(
            pairs,
            objdump_bin=objdump_bin,
            disasm_filter=disasm_filter,
            max_kernels=disasm_max_kernels,
        )
        return kernels, audit

    # Case 1: Standalone AMDGPU code object (.co / unbundled .o)
    if len(head) >= 20 and head[:4] == ELF_MAGIC:
        e_machine = struct.unpack_from("<H", head, 18)[0]
        if e_machine == EM_AMDGPU:
            pairs = _run_readelf_notes_batched_with_files(
                [str(real_path)], readelf=readelf_bin, origin=f"{path.name}:co"
            )
            return _finalize(pairs)

    # Case 2: Raw offload bundle (.hipfb / extracted .hip_fatbin)
    if head.startswith(OFFLOAD_BUNDLE_MAGIC) or head.startswith(COMPRESSED_BUNDLE_MAGIC):
        bundler_bin = _resolve_tool(bundler, ("clang-offload-bundler",))
        raw = real_path.read_bytes()
        with tempfile.TemporaryDirectory(prefix="hip_res_") as td:
            pairs = _unbundle_fatbin_bytes_to_files(
                raw,
                target=target,
                bundler=bundler_bin,
                readelf=readelf_bin,
                workers=workers,
                origin=f"{path.name}:bundle",
                td=td,
                prefix="raw",
            )
            return _finalize(pairs)

    # Case 3: Host ELF (.so / executable / .o) containing .hip_fatbin* and/or embedded .co blobs
    if len(head) >= 4 and head[:4] == ELF_MAGIC:
        bundler_bin = _resolve_tool(bundler, ("clang-offload-bundler",))
        sections = _list_elf_sections(real_path, readelf_bin)
        fatbin_sections = [s for s in sections if s[0].startswith(".hip_fatbin")]
        if not fatbin_sections:
            # Try standard section name once in case readelf -S formatting differed
            fatbin_sections = [(".hip_fatbin", 0, 0)]

        file_size = real_path.stat().st_size
        pairs = []
        with tempfile.TemporaryDirectory(prefix="hip_res_") as td:
            for sec_idx, (sec_name, sec_off, sec_sz) in enumerate(fatbin_sections):
                fb_bytes: bytes = b""
                if sec_sz > 0 and sec_off >= 0 and (sec_off + sec_sz) <= file_size:
                    with real_path.open("rb") as f:
                        f.seek(sec_off)
                        fb_bytes = f.read(sec_sz)
                else:
                    objcopy_bin = _resolve_tool(objcopy, ("llvm-objcopy", "objcopy"))
                    fb_path = os.path.join(td, f"fatbin_{sec_idx}.bin")
                    proc = subprocess.run(
                        [
                            objcopy_bin,
                            f"--only-section={sec_name}",
                            "-O",
                            "binary",
                            str(real_path),
                            fb_path,
                        ],
                        capture_output=True,
                        check=False,
                    )
                    if (
                        proc.returncode == 0
                        and os.path.exists(fb_path)
                        and os.path.getsize(fb_path) > 0
                    ):
                        fb_bytes = Path(fb_path).read_bytes()

                if fb_bytes:
                    pairs.extend(
                        _unbundle_fatbin_bytes_to_files(
                            fb_bytes,
                            target=target,
                            bundler=bundler_bin,
                            readelf=readelf_bin,
                            workers=workers,
                            origin=f"{path.name}:{sec_name}",
                            td=td,
                            prefix=f"sec{sec_idx}",
                        )
                    )

            if scan_embedded_co:
                rodata_sections = [s for s in sections if s[0] == ".rodata"]
                emb_files: list[str] = []
                emb_idx = 0
                for _name, ro_off, ro_sz in rodata_sections:
                    for blob in _extract_embedded_amdgpu_elfs(real_path, ro_off, ro_sz):
                        p = os.path.join(td, f"emb_{emb_idx}.co")
                        with open(p, "wb") as f:
                            f.write(blob)
                        emb_files.append(p)
                        emb_idx += 1
                if emb_files:
                    pairs.extend(
                        _run_readelf_notes_batched_with_files(
                            emb_files,
                            readelf=readelf_bin,
                            origin=f"{path.name}:embedded_co",
                        )
                    )
            return _finalize(pairs)

    raise ValueError(f"Unsupported binary format (not ELF or clang offload bundle): {path}")


def extract_from_binary(
    path: Path,
    *,
    target: str = DEFAULT_TARGET,
    objcopy: str = DEFAULT_OBJCOPY,
    bundler: str = DEFAULT_BUNDLER,
    readelf: str = DEFAULT_READELF,
    workers: int = 16,
    scan_embedded_co: bool = True,
) -> list[KernelResource]:
    """Extract NT_AMDGPU_METADATA kernel resources from a .so, executable, .co, or .hipfb."""
    kernels, _ = _extract_from_binary_impl(
        path,
        target=target,
        objcopy=objcopy,
        bundler=bundler,
        readelf=readelf,
        workers=workers,
        scan_embedded_co=scan_embedded_co,
        disasm_audit=False,
    )
    return kernels


def load_baseline_json(path: Path) -> dict[str, KernelResource]:
    """Load baseline kernel resource map from JSON (supports --json-out, list, or dict)."""
    if not path.exists():
        raise FileNotFoundError(f"Baseline JSON not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    if isinstance(raw, list):
        items = [x for x in raw if isinstance(x, dict)]
    elif isinstance(raw, dict):
        if "kernels" in raw:
            kval = raw["kernels"]
            if isinstance(kval, list):
                items = [x for x in kval if isinstance(x, dict)]
            elif isinstance(kval, dict):
                for kname, v in kval.items():
                    if isinstance(v, dict):
                        entry = dict(v)
                        entry.setdefault("name", kname)
                        items.append(entry)
        else:
            for kname, v in raw.items():
                if isinstance(v, dict):
                    entry = dict(v)
                    entry.setdefault("name", kname)
                    items.append(entry)
    else:
        raise ValueError(f"Unsupported baseline JSON structure in {path}")

    parsed = [KernelResource.from_dict(it) for it in items if "name" in it]
    deduped = deduplicate_kernels(parsed)
    return {k.name: k for k in deduped}


def evaluate_regression_gate(
    baseline: dict[str, KernelResource],
    candidate: dict[str, KernelResource],
) -> GateReport:
    """Compare candidate against baseline and flag blocking gfx90a regressions."""
    matched_names = sorted(set(baseline.keys()) & set(candidate.keys()))
    new_kernels = sorted(set(candidate.keys()) - set(baseline.keys()))
    removed_kernels = sorted(set(baseline.keys()) - set(candidate.keys()))

    violations: list[GateViolation] = []
    improvements: list[dict[str, Any]] = []

    for name in matched_names:
        base = baseline[name]
        cand = candidate[name]

        # 1. ScratchSize increase
        if cand.scratch_size > base.scratch_size:
            violations.append(
                GateViolation(
                    kernel=name,
                    rule="scratch_size_increase",
                    baseline=base.scratch_size,
                    candidate=cand.scratch_size,
                    detail=(
                        f"scratch_size increased {base.scratch_size} -> {cand.scratch_size} B/lane "
                        f"(+{cand.scratch_size - base.scratch_size})"
                    ),
                )
            )
        elif cand.scratch_size < base.scratch_size:
            improvements.append(
                {
                    "kernel": name,
                    "metric": "scratch_size",
                    "baseline": base.scratch_size,
                    "candidate": cand.scratch_size,
                }
            )

        # 2. VGPR spill increase
        if cand.vgpr_spill > base.vgpr_spill:
            violations.append(
                GateViolation(
                    kernel=name,
                    rule="vgpr_spill_increase",
                    baseline=base.vgpr_spill,
                    candidate=cand.vgpr_spill,
                    detail=(
                        f"vgpr_spill increased {base.vgpr_spill} -> {cand.vgpr_spill} "
                        f"(+{cand.vgpr_spill - base.vgpr_spill})"
                    ),
                )
            )
        elif cand.vgpr_spill < base.vgpr_spill:
            improvements.append(
                {
                    "kernel": name,
                    "metric": "vgpr_spill",
                    "baseline": base.vgpr_spill,
                    "candidate": cand.vgpr_spill,
                }
            )

        # 3. SGPR spill increase
        if cand.sgpr_spill > base.sgpr_spill:
            violations.append(
                GateViolation(
                    kernel=name,
                    rule="sgpr_spill_increase",
                    baseline=base.sgpr_spill,
                    candidate=cand.sgpr_spill,
                    detail=(
                        f"sgpr_spill increased {base.sgpr_spill} -> {cand.sgpr_spill} "
                        f"(+{cand.sgpr_spill - base.sgpr_spill})"
                    ),
                )
            )
        elif cand.sgpr_spill < base.sgpr_spill:
            improvements.append(
                {
                    "kernel": name,
                    "metric": "sgpr_spill",
                    "baseline": base.sgpr_spill,
                    "candidate": cand.sgpr_spill,
                }
            )

        # 4. Dynamic stack introduced
        if cand.uses_dynamic_stack and not base.uses_dynamic_stack:
            violations.append(
                GateViolation(
                    kernel=name,
                    rule="dynamic_stack_introduced",
                    baseline=False,
                    candidate=True,
                    detail="uses_dynamic_stack introduced (False -> True)",
                )
            )

        # 5. AGPR + VGPR unified occupancy tier drop or register file overflow
        vgpr_tier_dropped = (
            cand.vgpr_waves_per_simd_gfx90a < base.vgpr_waves_per_simd_gfx90a
        )
        reg_overflowed = (
            cand.total_vgpr_count > GFX90A_VGPR_BUDGET_PER_SIMD
            or cand.agpr_count > GFX90A_MAX_AGPRS
            or cand.arch_vgpr_count > GFX90A_MAX_ARCH_VGPRS
        ) and (
            cand.total_vgpr_count > base.total_vgpr_count
            or cand.agpr_count > base.agpr_count
            or cand.arch_vgpr_count > base.arch_vgpr_count
        )

        if vgpr_tier_dropped:
            violations.append(
                GateViolation(
                    kernel=name,
                    rule="agpr_vgpr_occupancy_drop",
                    baseline={
                        "total_vgpr": base.total_vgpr_count,
                        "vgpr": base.vgpr_count,
                        "agpr": base.agpr_count,
                        "vgpr_waves_per_simd": base.vgpr_waves_per_simd_gfx90a,
                    },
                    candidate={
                        "total_vgpr": cand.total_vgpr_count,
                        "vgpr": cand.vgpr_count,
                        "agpr": cand.agpr_count,
                        "vgpr_waves_per_simd": cand.vgpr_waves_per_simd_gfx90a,
                    },
                    detail=(
                        f"gfx90a unified VGPR+AGPR occupancy tier dropped "
                        f"{base.vgpr_waves_per_simd_gfx90a} -> {cand.vgpr_waves_per_simd_gfx90a} waves/SIMD "
                        f"(total_vgpr {base.total_vgpr_count} -> {cand.total_vgpr_count}, "
                        f"vgpr {base.vgpr_count} -> {cand.vgpr_count}, "
                        f"agpr {base.agpr_count} -> {cand.agpr_count})"
                    ),
                )
            )
        elif reg_overflowed:
            violations.append(
                GateViolation(
                    kernel=name,
                    rule="agpr_vgpr_overflow",
                    baseline={
                        "total_vgpr": base.total_vgpr_count,
                        "agpr": base.agpr_count,
                    },
                    candidate={
                        "total_vgpr": cand.total_vgpr_count,
                        "agpr": cand.agpr_count,
                    },
                    detail=(
                        f"gfx90a unified VGPR+AGPR file overflow "
                        f"(total_vgpr={cand.total_vgpr_count}/512, "
                        f"arch_vgpr={cand.arch_vgpr_count}/256, agpr={cand.agpr_count}/256)"
                    ),
                )
            )
        elif (
            cand.max_waves_per_simd_gfx90a < base.max_waves_per_simd_gfx90a
            and (
                cand.total_vgpr_count > base.total_vgpr_count
                or cand.agpr_count > base.agpr_count
                or cand.sgpr_count > base.sgpr_count
                or cand.lds_bytes > base.lds_bytes
            )
        ):
            violations.append(
                GateViolation(
                    kernel=name,
                    rule="occupancy_drop",
                    baseline={
                        "max_waves_per_simd": base.max_waves_per_simd_gfx90a,
                        "sgpr": base.sgpr_count,
                        "lds_bytes": base.lds_bytes,
                    },
                    candidate={
                        "max_waves_per_simd": cand.max_waves_per_simd_gfx90a,
                        "sgpr": cand.sgpr_count,
                        "lds_bytes": cand.lds_bytes,
                    },
                    detail=(
                        f"gfx90a max_waves_per_simd dropped "
                        f"{base.max_waves_per_simd_gfx90a} -> {cand.max_waves_per_simd_gfx90a} "
                        f"(sgpr {base.sgpr_count} -> {cand.sgpr_count}, "
                        f"lds {base.lds_bytes} -> {cand.lds_bytes} B)"
                    ),
                )
            )
        elif cand.max_waves_per_simd_gfx90a > base.max_waves_per_simd_gfx90a:
            improvements.append(
                {
                    "kernel": name,
                    "metric": "max_waves_per_simd_gfx90a",
                    "baseline": base.max_waves_per_simd_gfx90a,
                    "candidate": cand.max_waves_per_simd_gfx90a,
                }
            )

    return GateReport(
        passed=(len(violations) == 0),
        matched_count=len(matched_names),
        baseline_count=len(baseline),
        candidate_count=len(candidate),
        new_kernels=new_kernels,
        removed_kernels=removed_kernels,
        violations=violations,
        improvements=improvements,
    )


def build_summary(kernels: list[KernelResource]) -> dict[str, Any]:
    if not kernels:
        return {
            "total_kernels": 0,
            "nonzero_agpr": 0,
            "nonzero_scratch": 0,
            "nonzero_vgpr_spill": 0,
            "nonzero_sgpr_spill": 0,
            "dynamic_stack": 0,
            "max_total_vgpr": 0,
            "max_scratch_size": 0,
            "max_lds_bytes": 0,
            "min_waves_per_simd_gfx90a": 0,
        }
    return {
        "total_kernels": len(kernels),
        "nonzero_agpr": sum(1 for k in kernels if k.agpr_count > 0),
        "nonzero_scratch": sum(1 for k in kernels if k.scratch_size > 0),
        "nonzero_vgpr_spill": sum(1 for k in kernels if k.vgpr_spill > 0),
        "nonzero_sgpr_spill": sum(1 for k in kernels if k.sgpr_spill > 0),
        "dynamic_stack": sum(1 for k in kernels if k.uses_dynamic_stack),
        "max_total_vgpr": max(k.total_vgpr_count for k in kernels),
        "max_scratch_size": max(k.scratch_size for k in kernels),
        "max_lds_bytes": max(k.lds_bytes for k in kernels),
        "min_waves_per_simd_gfx90a": min(k.max_waves_per_simd_gfx90a for k in kernels),
    }


def _sort_kernels(kernels: list[KernelResource], sort_key: str) -> list[KernelResource]:
    if sort_key == "name":
        return sorted(kernels, key=lambda k: k.name)
    if sort_key == "occ":
        return sorted(kernels, key=lambda k: (k.max_waves_per_simd_gfx90a, -k.total_vgpr_count, k.name))
    key_map = {
        "vgpr": lambda k: (-k.vgpr_count, -k.agpr_count, k.name),
        "total_vgpr": lambda k: (-k.total_vgpr_count, -k.scratch_size, k.name),
        "agpr": lambda k: (-k.agpr_count, -k.total_vgpr_count, k.name),
        "scratch": lambda k: (-k.scratch_size, -k.vgpr_spill, k.name),
        "lds": lambda k: (-k.lds_bytes, -k.total_vgpr_count, k.name),
        "vspill": lambda k: (-k.vgpr_spill, -k.scratch_size, k.name),
        "sspill": lambda k: (-k.sgpr_spill, -k.sgpr_count, k.name),
    }
    return sorted(kernels, key=key_map.get(sort_key, key_map["total_vgpr"]))


def format_table(
    kernels: list[KernelResource], *, top: int = 25, sort_key: str = "total_vgpr"
) -> str:
    ordered = _sort_kernels(kernels, sort_key)
    shown = ordered if top <= 0 else ordered[:top]
    header = (
        f"{'Kernel':<64} {'VGPR':>5} {'AGPR':>5} {'TotV':>5} {'SGPR':>5} "
        f"{'ScrB':>6} {'LDS':>6} {'VSp':>5} {'SSp':>4} {'Dyn':>3} {'Occ':>3}"
    )
    lines = [header, "-" * len(header)]
    for k in shown:
        disp = k.name if len(k.name) <= 64 else (k.name[:61] + "...")
        dyn = "Y" if k.uses_dynamic_stack else "N"
        lines.append(
            f"{disp:<64} {k.vgpr_count:>5} {k.agpr_count:>5} {k.total_vgpr_count:>5} "
            f"{k.sgpr_count:>5} {k.scratch_size:>6} {k.lds_bytes:>6} "
            f"{k.vgpr_spill:>5} {k.sgpr_spill:>4} {dyn:>3} {k.max_waves_per_simd_gfx90a:>3}"
        )
    if top > 0 and len(ordered) > top:
        lines.append(f"... ({len(ordered) - top} more kernels omitted; pass --top 0 to show all)")
    return "\n".join(lines)


def format_gate_report(report: GateReport) -> str:
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"REGRESSION GATE [{status}]: matched={report.matched_count} "
        f"(baseline={report.baseline_count}, candidate={report.candidate_count}, "
        f"new={len(report.new_kernels)}, removed={len(report.removed_kernels)}, "
        f"violations={len(report.violations)}, improvements={len(report.improvements)})"
    ]
    for v in report.violations:
        lines.append(f"  [FAIL] {v.rule}: {v.kernel} — {v.detail}")
    return "\n".join(lines)


def compute_gfx90a_cliff_headroom(kernel: KernelResource) -> dict[str, Any]:
    """Compute exact CDNA2 (gfx90a) VGPR/AGPR and 64 KiB LDS occupancy cliff headroom."""
    vgpr_waves = kernel.vgpr_waves_per_simd_gfx90a
    lds_waves = kernel.lds_waves_per_simd_gfx90a
    current_waves = kernel.max_waves_per_simd_gfx90a

    if vgpr_waves <= 0:
        vgpr_to_next_drop = 0
        next_vgpr_drop_waves = 0
    else:
        max_total_for_tier = (
            (GFX90A_VGPR_BUDGET_PER_SIMD // vgpr_waves) // GFX90A_VGPR_GRANULARITY
        ) * GFX90A_VGPR_GRANULARITY
        total_room = max(0, max_total_for_tier - kernel.total_vgpr_count)
        arch_room = max(0, GFX90A_MAX_ARCH_VGPRS - kernel.arch_vgpr_count)
        vgpr_to_next_drop = min(total_room, arch_room)
        probe_vgpr = compute_gfx90a_occupancy(
            vgpr_count=kernel.arch_vgpr_count + vgpr_to_next_drop + 1,
            agpr_count=kernel.agpr_count,
            sgpr_count=kernel.sgpr_count,
            lds_bytes=kernel.lds_bytes,
            wavefront_size=kernel.wavefront_size,
            max_flat_workgroup_size=kernel.max_flat_workgroup_size,
            vgpr_count_includes_agpr=False,
        )
        next_vgpr_drop_waves = probe_vgpr["vgpr_waves_per_simd_gfx90a"]

    wf = kernel.wavefront_size if kernel.wavefront_size > 0 else 64
    wg = (
        kernel.max_flat_workgroup_size
        if (kernel.max_flat_workgroup_size and kernel.max_flat_workgroup_size > 0)
        else 256
    )
    waves_per_wg = max(1, (wg + wf - 1) // wf)

    if lds_waves <= 0:
        lds_to_next_drop = 0
        next_lds_drop_waves = 0
    else:
        min_total_waves_cu = (lds_waves - 1) * GFX90A_SIMDS_PER_CU + 1
        min_wgs_needed = (min_total_waves_cu + waves_per_wg - 1) // waves_per_wg
        max_lds_for_tier = (
            (GFX90A_LDS_BYTES_PER_CU // max(1, min_wgs_needed)) // GFX90A_LDS_GRANULARITY
        ) * GFX90A_LDS_GRANULARITY
        lds_to_next_drop = max(0, max_lds_for_tier - kernel.lds_bytes)
        probe_lds = compute_gfx90a_occupancy(
            vgpr_count=kernel.arch_vgpr_count,
            agpr_count=kernel.agpr_count,
            sgpr_count=kernel.sgpr_count,
            lds_bytes=kernel.lds_bytes + lds_to_next_drop + 1,
            wavefront_size=kernel.wavefront_size,
            max_flat_workgroup_size=wg,
            vgpr_count_includes_agpr=False,
        )
        next_lds_drop_waves = probe_lds["lds_waves_per_simd_gfx90a"]

    if current_waves <= 0:
        limiter = "overflow"
    elif current_waves == GFX90A_MAX_WAVES_PER_SIMD:
        limiter = "max"
    else:
        limiters: list[str] = []
        if kernel.vgpr_waves_per_simd_gfx90a == current_waves:
            limiters.append("agpr_vgpr" if kernel.agpr_count > 0 else "vgpr")
        if kernel.lds_waves_per_simd_gfx90a == current_waves:
            limiters.append("lds")
        if kernel.sgpr_waves_per_simd_gfx90a == current_waves:
            limiters.append("sgpr")
        limiter = "+".join(limiters) if limiters else "compiler"

    return {
        "current_waves_per_simd": current_waves,
        "vgpr_waves_per_simd": vgpr_waves,
        "lds_waves_per_simd": lds_waves,
        "vgpr_to_next_drop": vgpr_to_next_drop,
        "next_vgpr_drop_waves": next_vgpr_drop_waves,
        "lds_to_next_drop": lds_to_next_drop,
        "next_lds_drop_waves": next_lds_drop_waves,
        "occupancy_limiter": limiter,
    }


_AMDGPU_FUNC_HDR_RX = re.compile(r"^(?:[0-9a-fA-F]+\s+)?<([^>]+)>:\s*$")
_AMDGPU_PC_COMMENT_RX = re.compile(r"//\s*([0-9a-fA-F]+):")
_AMDGPU_PC_PREFIX_RX = re.compile(r"^([0-9a-fA-F]+):\s+")
_AMDGPU_BRANCH_TARGET_OFF_RX = re.compile(r"<([^+>]+)(?:\+0x([0-9a-fA-F]+))?>")
_WAITCNT_VMCNT_RX = re.compile(r"\bvmcnt\((\d+)\)")
_WAITCNT_LGKMCNT_RX = re.compile(r"\blgkmcnt\((\d+)\)")


def parse_gfx90a_disasm_text(
    disasm_text: str,
    resource_map: dict[str, KernelResource] | None = None,
) -> list[dict[str, Any]]:
    """Parse read-only `llvm-objdump -d --mcpu=gfx90a` text into per-kernel waitcnt/MFMA/cliff metrics."""
    functions: dict[str, list[tuple[int | None, str, str, str]]] = {}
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
        m_fn = _AMDGPU_FUNC_HDR_RX.match(s)
        if m_fn:
            cand = m_fn.group(1)
            if cand.endswith(".kd"):
                cur_fn = None
            else:
                cur_fn = cand
                functions.setdefault(cur_fn, [])
            continue
        if cur_fn is None or s.startswith("/") or s.startswith("file format"):
            continue

        pc: int | None = None
        m_pc_cmt = _AMDGPU_PC_COMMENT_RX.search(s)
        if m_pc_cmt:
            pc = int(m_pc_cmt.group(1), 16)
        code_part = s.split("//", 1)[0].split(";", 1)[0].strip()
        m_pc_pfx = _AMDGPU_PC_PREFIX_RX.match(code_part)
        if m_pc_pfx:
            if pc is None:
                pc = int(m_pc_pfx.group(1), 16)
            code_part = code_part[m_pc_pfx.end() :].strip()
        if not code_part or code_part.startswith("."):
            continue
        parts = code_part.split(None, 1)
        mnemonic = parts[0].lower()
        operands = parts[1] if len(parts) > 1 else ""
        # Skip raw data words if objdump falls through padding
        if mnemonic.startswith("0x"):
            continue
        functions[cur_fn].append((pc, mnemonic, operands, s))

    records: list[dict[str, Any]] = []
    for name in sorted(functions.keys()):
        insts = functions[name]
        total = len(insts)
        if total == 0:
            continue

        base_pc = insts[0][0]
        pc_to_idx: dict[int, int] = {}
        for idx, (pc, _, _, _) in enumerate(insts):
            if pc is not None:
                pc_to_idx[pc] = idx

        hot_indices: set[int] = set()
        waitcnt_total = 0
        vmcnt0 = 0
        lgkmcnt0 = 0
        vmcnt_nz = 0
        lgkmcnt_nz = 0
        acc_read = 0
        acc_write = 0
        scratch_load = 0
        scratch_store = 0
        mfma_count = 0
        buf_load = 0
        glob_load = 0
        lds_read = 0
        lds_write = 0

        for idx, (pc, mnem, ops, full_line) in enumerate(insts):
            if mnem == "s_waitcnt":
                waitcnt_total += 1
                m_vm = _WAITCNT_VMCNT_RX.search(ops)
                if m_vm:
                    if int(m_vm.group(1)) == 0:
                        vmcnt0 += 1
                    else:
                        vmcnt_nz += 1
                m_lg = _WAITCNT_LGKMCNT_RX.search(ops)
                if m_lg:
                    if int(m_lg.group(1)) == 0:
                        lgkmcnt0 += 1
                    else:
                        lgkmcnt_nz += 1
            elif mnem.startswith("v_accvgpr_read"):
                acc_read += 1
            elif mnem.startswith("v_accvgpr_write"):
                acc_write += 1
            elif mnem.startswith("scratch_load"):
                scratch_load += 1
            elif mnem.startswith("scratch_store"):
                scratch_store += 1
            elif mnem.startswith("v_mfma_"):
                mfma_count += 1
            elif mnem.startswith("buffer_load"):
                buf_load += 1
            elif mnem.startswith("global_load"):
                glob_load += 1
            elif mnem.startswith("ds_read"):
                lds_read += 1
            elif mnem.startswith("ds_write"):
                lds_write += 1

            # Backward branch detection for hot inner loops
            if mnem == "s_branch" or mnem.startswith("s_cbranch_"):
                target_idx: int | None = None
                m_tgt = _AMDGPU_BRANCH_TARGET_OFF_RX.search(full_line)
                if m_tgt and m_tgt.group(1) == name:
                    rel_off = int(m_tgt.group(2), 16) if m_tgt.group(2) else 0
                    if base_pc is not None and (base_pc + rel_off) in pc_to_idx:
                        cand_idx = pc_to_idx[base_pc + rel_off]
                        if cand_idx <= idx:
                            target_idx = cand_idx
                elif ops.strip().startswith("-"):
                    # Signed negative branch immediate (in dwords)
                    try:
                        imm = int(ops.strip().split()[0], 0)
                        if imm < 0:
                            target_idx = max(0, idx + imm)
                    except ValueError:
                        target_idx = None
                if target_idx is not None and target_idx <= idx:
                    for h in range(target_idx, idx + 1):
                        hot_indices.add(h)

        hot_vmcnt0 = 0
        hot_lgkmcnt0 = 0
        hot_mfma = 0
        hot_loads = 0
        for h in hot_indices:
            _pc, mnem, ops, _fl = insts[h]
            if mnem == "s_waitcnt":
                m_vm = _WAITCNT_VMCNT_RX.search(ops)
                if m_vm and int(m_vm.group(1)) == 0:
                    hot_vmcnt0 += 1
                m_lg = _WAITCNT_LGKMCNT_RX.search(ops)
                if m_lg and int(m_lg.group(1)) == 0:
                    hot_lgkmcnt0 += 1
            elif mnem.startswith("v_mfma_"):
                hot_mfma += 1
            elif mnem.startswith("buffer_load") or mnem.startswith("global_load"):
                hot_loads += 1

        acc_total = acc_read + acc_write
        mem_loads = buf_load + glob_load
        scratch_total = scratch_load + scratch_store
        scale = 100.0 / total

        rec: dict[str, Any] = {
            "name": name,
            "family": _classify_disasm_family(name),
            "total_instructions": total,
            "waitcnt_total": waitcnt_total,
            "waitcnt_vmcnt0_count": vmcnt0,
            "waitcnt_vmcnt0_per_100": round(vmcnt0 * scale, 3),
            "waitcnt_lgkmcnt0_count": lgkmcnt0,
            "waitcnt_lgkmcnt0_per_100": round(lgkmcnt0 * scale, 3),
            "waitcnt_vmcnt_nonzero_count": vmcnt_nz,
            "waitcnt_lgkmcnt_nonzero_count": lgkmcnt_nz,
            "accvgpr_read_count": acc_read,
            "accvgpr_write_count": acc_write,
            "accvgpr_copy_count": acc_total,
            "accvgpr_copy_per_100": round(acc_total * scale, 3),
            "scratch_load_count": scratch_load,
            "scratch_store_count": scratch_store,
            "scratch_inst_count": scratch_total,
            "mfma_count": mfma_count,
            "mfma_per_100": round(mfma_count * scale, 3),
            "buffer_load_count": buf_load,
            "global_load_count": glob_load,
            "mem_load_count": mem_loads,
            "lds_read_count": lds_read,
            "lds_write_count": lds_write,
            "mfma_to_load_ratio": round(mfma_count / mem_loads, 3) if mem_loads > 0 else None,
            "hot_loop_instructions": len(hot_indices),
            "hot_loop_vmcnt0_count": hot_vmcnt0,
            "hot_loop_lgkmcnt0_count": hot_lgkmcnt0,
            "hot_loop_mfma_count": hot_mfma,
            "hot_loop_mem_load_count": hot_loads,
        }
        if resource_map and name in resource_map:
            kr = resource_map[name]
            rec["vgpr_count"] = kr.vgpr_count
            rec["agpr_count"] = kr.agpr_count
            rec["total_vgpr_count"] = kr.total_vgpr_count
            rec["sgpr_count"] = kr.sgpr_count
            rec["lds_bytes"] = kr.lds_bytes
            rec["scratch_size"] = kr.scratch_size
            rec["cliff_headroom"] = compute_gfx90a_cliff_headroom(kr)
        records.append(rec)
    return records


def _classify_disasm_family(name: str) -> str:
    nl = name.lower()
    if "gv7" in nl:
        return "gv7"
    if "gdn" in nl or "delta_net" in nl:
        return "gdn"
    if "mul_mat_vec_q" in nl or "mmvq" in nl:
        return "mmvq"
    if any(tok in nl for tok in ("mul_mat_q", "mmq", "q8_skinny", "q8sk", "q8mf", "q8pc")):
        return "mmq"
    if "flash_attn" in nl or "fattn" in nl:
        return "fa"
    return "other"


def _run_disasm_audit_on_pairs(
    pairs: list[tuple[KernelResource, str | None]],
    *,
    objdump_bin: str,
    disasm_filter: str | None,
    max_kernels: int,
) -> dict[str, Any]:
    rx = re.compile(disasm_filter) if disasm_filter else None
    worst_by_name: dict[str, tuple[KernelResource, str]] = {}
    for kr, co_path in pairs:
        if co_path is None:
            continue
        if rx is not None and not rx.search(kr.name):
            continue
        prev = worst_by_name.get(kr.name)
        if prev is None or _worst_case_rank(kr) > _worst_case_rank(prev[0]):
            worst_by_name[kr.name] = (kr, co_path)

    matched_total = len(worst_by_name)
    ordered = sorted(
        worst_by_name.values(),
        key=lambda item: (
            -item[0].scratch_size,
            -item[0].total_vgpr_count,
            -item[0].lds_bytes,
            item[0].name,
        ),
    )
    if max_kernels > 0 and len(ordered) > max_kernels:
        buckets: dict[str, list[tuple[KernelResource, str]]] = {
            fam: [] for fam in ("gv7", "mmq", "mmvq", "fa", "gdn", "other")
        }
        for item in ordered:
            buckets[_classify_disasm_family(item[0].name)].append(item)
        selected: list[tuple[KernelResource, str]] = []
        while len(selected) < max_kernels:
            progressed = False
            for fam in ("gv7", "mmq", "mmvq", "fa", "gdn", "other"):
                if buckets[fam]:
                    selected.append(buckets[fam].pop(0))
                    progressed = True
                    if len(selected) >= max_kernels:
                        break
            if not progressed:
                break
        ordered = selected

    by_co: dict[str, list[str]] = {}
    res_map: dict[str, KernelResource] = {}
    for kr, co_path in ordered:
        by_co.setdefault(co_path, []).append(kr.name)
        res_map[kr.name] = kr

    audited: list[dict[str, Any]] = []
    for co_path in sorted(by_co.keys()):
        syms = sorted(by_co[co_path])
        proc = subprocess.run(
            [
                objdump_bin,
                "-d",
                "--mcpu=gfx90a",
                "--no-show-raw-insn",
                f"--disassemble-symbols={','.join(syms)}",
                co_path,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            audited.extend(parse_gfx90a_disasm_text(proc.stdout, resource_map=res_map))

    audited.sort(key=lambda r: r["name"])
    return {
        "mcpu": "gfx90a",
        "read_only": True,
        "disasm_filter": disasm_filter,
        "matched_candidates": matched_total,
        "audited_count": len(audited),
        "summary": {
            "total_instructions": sum(r["total_instructions"] for r in audited),
            "total_vmcnt0": sum(r["waitcnt_vmcnt0_count"] for r in audited),
            "total_lgkmcnt0": sum(r["waitcnt_lgkmcnt0_count"] for r in audited),
            "total_accvgpr_copies": sum(r["accvgpr_copy_count"] for r in audited),
            "total_scratch_insts": sum(r["scratch_inst_count"] for r in audited),
            "total_mfma": sum(r["mfma_count"] for r in audited),
            "kernels_with_scratch_insts": sum(1 for r in audited if r["scratch_inst_count"] > 0),
            "kernels_with_accvgpr_copies": sum(1 for r in audited if r["accvgpr_copy_count"] > 0),
        },
        "kernels": audited,
    }


_X86_FUNC_HDR_RX = re.compile(r"^(?:[0-9a-fA-F]+\s+)?<([^>]+)>:\s*$")
_X86_BRANCH_RX = re.compile(r"^j[a-z]+$")
_X86_BRANCH_OFF_RX = re.compile(r"<([^+>]+)(?:\+0x([0-9a-fA-F]+))?>")
_X86_SKIP_FOR_MCA_PREFIXES = ("j", "call", "ret", "endbr", "nop", "int3", "ud2", "bnd")
_X86_FMA_RX = re.compile(r"^v?fn?(?:madd|msub|maddsub|msubadd)")
_X86_VNNI_RX = re.compile(r"^vpdp(?:busd|busds|wssd|wssds|buud|bsud)")
_X86_SHUFFLE_RX = re.compile(
    r"^v(?:perm|pshuf|shuf|palignr|punpck|extract|insert|pbroadcast|broadcast)"
)
_X86_STACK_MEM_RX = re.compile(r"\(%r(?:sp|bp)\)")


def extract_x86_hot_loop_and_stats(asm_text: str) -> dict[str, Any]:
    """Parse x86-64 disassembly, compute static AVX-512/ZMM mix, and extract hot inner loop."""
    inst_lines: list[tuple[str, str, str, bool]] = []
    # Each entry: (clean_inst_for_mca, mnemonic, full_operands, is_ctrl)
    sym_name: str | None = None
    offsets_by_idx: dict[int, int] = {}
    backward_ranges: list[tuple[int, int]] = []
    # Track symbol-relative offsets if objdump prints <sym+0xOFF> or leading hex addr
    cur_addrs: list[int | None] = []

    for raw in asm_text.splitlines():
        s = raw.strip()
        if not s or s.startswith("Disassembly") or s.startswith("/") or s.startswith("file format"):
            continue
        m_fn = _X86_FUNC_HDR_RX.match(s)
        if m_fn:
            if sym_name is None:
                sym_name = m_fn.group(1)
            continue

        code = s.split("#", 1)[0].strip()
        addr: int | None = None
        m_addr = re.match(r"^([0-9a-fA-F]+):\s+(.*)$", code)
        if m_addr:
            addr = int(m_addr.group(1), 16)
            code = m_addr.group(2).strip()
        if not code:
            continue
        parts = code.split(None, 1)
        mnem = parts[0].lower()
        ops = parts[1] if len(parts) > 1 else ""
        is_ctrl = mnem.startswith(_X86_SKIP_FOR_MCA_PREFIXES)
        idx = len(inst_lines)
        inst_lines.append((code, mnem, ops, is_ctrl))
        cur_addrs.append(addr)
        if addr is not None:
            offsets_by_idx[addr] = idx

        if _X86_BRANCH_RX.match(mnem):
            tgt_addr: int | None = None
            m_hex = re.match(r"^(?:0x)?([0-9a-fA-F]+)\b", ops.strip())
            if m_hex:
                tgt_addr = int(m_hex.group(1), 16)
            if tgt_addr is not None and addr is not None and tgt_addr < addr:
                t_idx = offsets_by_idx.get(tgt_addr)
                if t_idx is not None and 4 <= (idx - t_idx + 1) <= 200:
                    backward_ranges.append((t_idx, idx))
            elif sym_name:
                m_off = _X86_BRANCH_OFF_RX.search(ops)
                if m_off and m_off.group(1) == sym_name:
                    # Estimate offset when leading addr absent (approx 4B/inst)
                    off = int(m_off.group(2), 16) if m_off.group(2) else 0
                    est_cur = idx * 4
                    if off < est_cur:
                        est_t = min(idx, max(0, off // 4))
                        if 4 <= (idx - est_t + 1) <= 200:
                            backward_ranges.append((est_t, idx))

    total = len(inst_lines)
    zmm_total = sum(1 for _, _, ops, _ in inst_lines if "%zmm" in ops)
    ymm_total = sum(1 for _, _, ops, _ in inst_lines if "%ymm" in ops)
    xmm_total = sum(1 for _, _, ops, _ in inst_lines if "%xmm" in ops)
    fma_total = sum(1 for _, mnem, _, _ in inst_lines if _X86_FMA_RX.match(mnem))
    vnni_total = sum(1 for _, mnem, _, _ in inst_lines if _X86_VNNI_RX.match(mnem))
    shuf_total = sum(1 for _, mnem, _, _ in inst_lines if _X86_SHUFFLE_RX.match(mnem))

    # Choose hottest loop window (highest ZMM/vector density)
    best_slice: tuple[int, int] = (0, min(total, 64))
    if backward_ranges:
        def _score_range(rng: tuple[int, int]) -> tuple[int, int, int]:
            a, b = rng
            sub = inst_lines[a : b + 1]
            z = sum(1 for _, _, ops, ic in sub if not ic and "%zmm" in ops)
            v = sum(1 for _, _, ops, ic in sub if not ic and ("%zmm" in ops or "%ymm" in ops))
            return (z, v, -(b - a))

        a, b = max(backward_ranges, key=_score_range)
        best_slice = (a, b + 1)
    elif total > 64:
        best_score = (-1, -1)
        for start in range(0, total - 31, 16):
            end = min(total, start + 64)
            sub = inst_lines[start:end]
            z = sum(1 for _, _, ops, ic in sub if not ic and "%zmm" in ops)
            v = sum(1 for _, _, ops, ic in sub if not ic and ("%zmm" in ops or "%ymm" in ops))
            if (z, v) > best_score:
                best_score = (z, v)
                best_slice = (start, end)

    hot_entries = [
        entry for entry in inst_lines[best_slice[0] : best_slice[1]] if not entry[3]
    ]
    if not hot_entries:
        hot_entries = [entry for entry in inst_lines if not entry[3]][:64]

    hot_asm_lines = [entry[0] for entry in hot_entries]
    hot_zmm = sum(1 for _, _, ops, _ in hot_entries if "%zmm" in ops)
    hot_fma = sum(1 for _, mnem, _, _ in hot_entries if _X86_FMA_RX.match(mnem))
    hot_vnni = sum(1 for _, mnem, _, _ in hot_entries if _X86_VNNI_RX.match(mnem))
    hot_shuf = sum(1 for _, mnem, _, _ in hot_entries if _X86_SHUFFLE_RX.match(mnem))
    hot_spill = sum(
        1
        for _, mnem, ops, _ in hot_entries
        if _X86_STACK_MEM_RX.search(ops) and mnem not in ("push", "pushq", "pop", "popq")
    )

    return {
        "symbol": sym_name or "",
        "total_instructions": total,
        "zmm_instructions": zmm_total,
        "zmm_share_pct": round(100.0 * zmm_total / total, 2) if total else 0.0,
        "ymm_instructions": ymm_total,
        "xmm_instructions": xmm_total,
        "fma_instructions": fma_total,
        "vnni_instructions": vnni_total,
        "shuffle_perm_instructions": shuf_total,
        "hot_loop_instructions": len(hot_entries),
        "hot_loop_zmm_instructions": hot_zmm,
        "hot_loop_fma_instructions": hot_fma,
        "hot_loop_vnni_instructions": hot_vnni,
        "hot_loop_shuffle_perm_instructions": hot_shuf,
        "hot_loop_stack_spill_mem_ops": hot_spill,
        "hot_loop_selection": "backward_branch" if backward_ranges else "peak_vector_window",
        "hot_loop_asm": "\n".join(hot_asm_lines),
    }


def parse_llvm_mca_output(mca_text: str) -> dict[str, Any]:
    """Parse `llvm-mca -mcpu=znver5` summary & per-port resource pressure output."""
    scalars: dict[str, float | int | None] = {
        "iterations": None,
        "instructions": None,
        "total_cycles": None,
        "total_uops": None,
        "dispatch_width": None,
        "uops_per_cycle": None,
        "ipc": None,
        "block_rthroughput": None,
    }
    int_keys = {
        "Iterations": "iterations",
        "Instructions": "instructions",
        "Total Cycles": "total_cycles",
        "Total uOps": "total_uops",
        "Dispatch Width": "dispatch_width",
    }
    float_keys = {
        "uOps Per Cycle": "uops_per_cycle",
        "IPC": "ipc",
        "Block RThroughput": "block_rthroughput",
    }

    lines = mca_text.splitlines()
    resources: dict[str, str] = {}
    pressure_by_resource: dict[str, float] = {}
    in_resources = False
    in_iter_pressure = False
    iter_cols: list[str] = []

    res_rx = re.compile(r"^\[([^\]]+)\]\s+-\s+(\S+)")
    for line in lines:
        s = line.strip()
        if ":" in s and not s.startswith("["):
            k, v = s.split(":", 1)
            k = k.strip()
            v = v.strip()
            if k in int_keys and v:
                try:
                    scalars[int_keys[k]] = int(v)
                except ValueError:
                    pass
            elif k in float_keys and v:
                try:
                    scalars[float_keys[k]] = float(v)
                except ValueError:
                    pass

        if s == "Resources:":
            in_resources = True
            in_iter_pressure = False
            continue
        if s == "Resource pressure per iteration:":
            in_resources = False
            in_iter_pressure = True
            iter_cols = []
            continue
        if s.startswith("Resource pressure by instruction:"):
            in_iter_pressure = False
            in_resources = False
            continue

        if in_resources:
            m = res_rx.match(s)
            if m:
                resources[m.group(1)] = m.group(2)
        elif in_iter_pressure and s:
            if not iter_cols and s.startswith("["):
                iter_cols = re.findall(r"\[([^\]]+)\]", s)
            elif iter_cols:
                vals = s.split()
                for col_id, raw_val in zip(iter_cols, vals):
                    rname = resources.get(col_id, col_id)
                    val = 0.0 if raw_val == "-" else float(raw_val)
                    pressure_by_resource[rname] = round(
                        pressure_by_resource.get(rname, 0.0) + val, 3
                    )
                in_iter_pressure = False

    fp03 = round(
        sum(pressure_by_resource.get(f"Zn4FP{i}", 0.0) for i in range(4)), 3
    )
    agu = round(
        sum(pressure_by_resource.get(f"Zn4AGU{i}", 0.0) for i in range(3)), 3
    )
    alu = round(
        sum(pressure_by_resource.get(f"Zn4ALU{i}", 0.0) for i in range(4)), 3
    )
    fp45 = round(pressure_by_resource.get("Zn4FP45", 0.0), 3)
    lsu = round(
        pressure_by_resource.get("Zn4LSU", 0.0)
        + pressure_by_resource.get("Zn4Load", 0.0)
        + pressure_by_resource.get("Zn4Store", 0.0),
        3,
    )

    bottleneck_res = None
    bottleneck_val = 0.0
    for rname, val in sorted(pressure_by_resource.items()):
        if val > bottleneck_val:
            bottleneck_val = val
            bottleneck_res = rname

    return {
        **scalars,
        "port_pressure": {
            "agu": agu,
            "alu": alu,
            "fp0_3": fp03,
            "fp45": fp45,
            "lsu": lsu,
            "by_resource": dict(sorted(pressure_by_resource.items())),
            "bottleneck_resource": bottleneck_res,
            "bottleneck_cycles_per_iter": round(bottleneck_val, 3),
        },
    }


def run_cpu_mca_audit(
    cpu_lib_path: Path,
    *,
    symbol_filter: str | None = DEFAULT_CPU_MCA_FILTER,
    max_symbols: int = 12,
    cpu_objdump: str = DEFAULT_CPU_OBJDUMP,
    llvm_mca: str = DEFAULT_LLVM_MCA,
) -> dict[str, Any]:
    """Run read-only Zen 5 `llvm-objdump` + `llvm-mca -mcpu=znver5` audit on `libggml-cpu.so`."""
    if not cpu_lib_path.exists():
        raise FileNotFoundError(f"CPU library not found: {cpu_lib_path}")

    objdump_bin = _resolve_tool(cpu_objdump, ("llvm-objdump", "objdump"))
    nm_bin = _resolve_tool("nm", ("llvm-nm",))
    mca_bin: str | None
    try:
        mca_bin = _resolve_tool(llvm_mca, ("llvm-mca",))
    except FileNotFoundError:
        mca_bin = None

    nm_proc = subprocess.run(
        [nm_bin, "--defined-only", "-S", str(cpu_lib_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if nm_proc.returncode != 0:
        raise RuntimeError(f"nm failed on {cpu_lib_path}: {nm_proc.stderr.strip()}")

    rx = re.compile(symbol_filter) if symbol_filter else None
    candidates: list[tuple[int, int, str]] = []
    seen_syms: set[str] = set()
    for line in nm_proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        _addr, sz_hex, sym_type, sym_name = parts[0], parts[1], parts[2], parts[3]
        if sym_type not in ("T", "t") or sym_name.endswith(".cold"):
            continue
        if rx is not None and not rx.search(sym_name):
            continue
        if sym_name in seen_syms:
            continue
        seen_syms.add(sym_name)
        try:
            sz = int(sz_hex, 16)
        except ValueError:
            sz = 0
        # Prioritize explicit AVX/ZMM/LUT/IQK kernels alongside larger hot functions
        avx_prio = 1 if any(k in sym_name for k in ("lut_avx", "mxfp4", "iq3", "iq4", "q8_0", "iqk_fa", "gemm")) else 0
        candidates.append((avx_prio, sz, sym_name))

    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
    selected = candidates[:max_symbols] if max_symbols > 0 else candidates

    use_llvm_objdump = "llvm-objdump" in os.path.basename(objdump_bin)
    is_gnu_objdump = not use_llvm_objdump
    symbols_out: list[dict[str, Any]] = []

    for _prio, sym_sz, sym_name in selected:
        if use_llvm_objdump:
            cmd = [
                objdump_bin,
                "-d",
                "--mcpu=znver5",
                "--no-show-raw-insn",
                "--no-leading-addr",
                f"--disassemble-symbols={sym_name}",
                str(cpu_lib_path),
            ]
        else:
            cmd = [
                objdump_bin,
                "-d",
                "--no-show-raw-insn",
                f"--disassemble={sym_name}",
                str(cpu_lib_path),
            ]
        d_proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if d_proc.returncode != 0 or not d_proc.stdout:
            continue
        stats = extract_x86_hot_loop_and_stats(d_proc.stdout)
        hot_asm = stats.pop("hot_loop_asm")
        stats["symbol"] = sym_name
        stats["symbol_size_bytes"] = sym_sz

        if mca_bin is not None and hot_asm.strip():
            mca_proc = subprocess.run(
                [mca_bin, "-mcpu=znver5", "--iterations=100"],
                input=hot_asm,
                capture_output=True,
                text=True,
                check=False,
            )
            if mca_proc.returncode == 0 and mca_proc.stdout:
                stats["mca"] = parse_llvm_mca_output(mca_proc.stdout)
            else:
                stats["mca"] = {
                    "error": (mca_proc.stderr or "llvm-mca failed").strip()[:200]
                }
        else:
            stats["mca"] = None
        symbols_out.append(stats)

    symbols_out.sort(key=lambda s: s["symbol"])
    ipcs = [
        s["mca"]["ipc"]
        for s in symbols_out
        if isinstance(s.get("mca"), dict) and s["mca"].get("ipc") is not None
    ]
    rthroughputs = [
        s["mca"]["block_rthroughput"]
        for s in symbols_out
        if isinstance(s.get("mca"), dict)
        and s["mca"].get("block_rthroughput") is not None
    ]

    return {
        "mcpu": "znver5",
        "read_only": True,
        "cpu_library": str(cpu_lib_path),
        "objdump_backend": "objdump" if is_gnu_objdump else "llvm-objdump",
        "llvm_mca_available": mca_bin is not None,
        "llvm_mca_binary": mca_bin,
        "cpu_mca_filter": symbol_filter,
        "matched_candidates": len(candidates),
        "audited_count": len(symbols_out),
        "summary": {
            "zmm_enabled_symbols": sum(1 for s in symbols_out if s["zmm_instructions"] > 0),
            "mean_ipc": round(sum(ipcs) / len(ipcs), 3) if ipcs else None,
            "max_block_rthroughput": round(max(rthroughputs), 3) if rthroughputs else None,
            "total_hot_loop_stack_spills": sum(
                s["hot_loop_stack_spill_mem_ops"] for s in symbols_out
            ),
        },
        "symbols": symbols_out,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Zero-GPU static gfx90a HIP kernel register, AGPR, scratch, LDS, "
            "and occupancy extractor + regression gate (C24-HIP-STATIC-SPILL-GATE)."
        )
    )
    p.add_argument(
        "inputs",
        nargs="*",
        help="Path(s) to HIP .so, executable, .co code object, or offload bundle.",
    )
    p.add_argument(
        "--opt-yaml-dir",
        type=Path,
        default=None,
        help="Directory (or single file) of Clang -fsave-optimization-record=yaml .opt.yaml files.",
    )
    p.add_argument(
        "--target",
        default=DEFAULT_TARGET,
        help=f"Offload bundle target triple (default: {DEFAULT_TARGET}).",
    )
    p.add_argument(
        "--filter",
        dest="filter_regex",
        default=None,
        help="Regex filter applied to kernel names (for output, JSON, and regression gate).",
    )
    p.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Write structured JSON report to PATH (or '-' for stdout).",
    )
    p.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Baseline JSON file for regression gating (exits 2 on any regression).",
    )
    p.add_argument(
        "--top",
        type=int,
        default=25,
        help="Number of kernels to print in summary table (0 = all, default: 25).",
    )
    p.add_argument(
        "--sort",
        choices=("total_vgpr", "vgpr", "agpr", "scratch", "lds", "vspill", "sspill", "occ", "name"),
        default="total_vgpr",
        help="Sort order for stdout table (default: total_vgpr).",
    )
    p.add_argument(
        "--no-scan-embedded-co",
        action="store_true",
        help="Disable scanning .rodata for embedded EM_AMDGPU .co blobs.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=min(16, os.cpu_count() or 4),
        help="Parallel worker count for clang-offload-bundler unbundling.",
    )
    p.add_argument("--objcopy", default=DEFAULT_OBJCOPY, help="Path to objcopy binary.")
    p.add_argument("--bundler", default=DEFAULT_BUNDLER, help="Path to clang-offload-bundler.")
    p.add_argument("--readelf", default=DEFAULT_READELF, help="Path to llvm-readelf.")
    p.add_argument("--objdump", default=DEFAULT_OBJDUMP, help="Path to AMDGPU llvm-objdump.")
    p.add_argument(
        "--disasm-audit",
        action="store_true",
        help="Opt-in read-only gfx90a static disassembly audit (waitcnt/accvgpr/cliff headroom).",
    )
    p.add_argument(
        "--disasm-filter",
        default=DEFAULT_DISASM_FILTER,
        help=f"Regex filter for --disasm-audit kernels (default: {DEFAULT_DISASM_FILTER}).",
    )
    p.add_argument(
        "--disasm-max-kernels",
        type=int,
        default=40,
        help="Max kernels to disassemble under --disasm-audit (0 = unlimited, default: 40).",
    )
    p.add_argument(
        "--cpu-mca-audit",
        type=Path,
        default=None,
        help="Opt-in read-only Zen 5 llvm-mca companion audit over libggml-cpu.so.",
    )
    p.add_argument(
        "--cpu-mca-filter",
        default=DEFAULT_CPU_MCA_FILTER,
        help=f"Regex filter for --cpu-mca-audit symbols (default: {DEFAULT_CPU_MCA_FILTER}).",
    )
    p.add_argument(
        "--cpu-mca-max-symbols",
        type=int,
        default=12,
        help="Max CPU symbols to analyze under --cpu-mca-audit (0 = unlimited, default: 12).",
    )
    p.add_argument(
        "--cpu-objdump",
        default=DEFAULT_CPU_OBJDUMP,
        help="Path to x86-64 llvm-objdump/objdump for --cpu-mca-audit.",
    )
    p.add_argument(
        "--llvm-mca",
        default=DEFAULT_LLVM_MCA,
        help="Path to llvm-mca binary for --cpu-mca-audit.",
    )
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="Omit wall-clock elapsed_s from JSON payload for byte-identical deterministic hashes.",
    )
    p.add_argument("--quiet", action="store_true", help="Suppress human-readable table output.")
    return p


def _merge_disasm_audits(audits: list[dict[str, Any]], disasm_filter: str | None) -> dict[str, Any]:
    by_name: dict[str, dict[str, Any]] = {}
    matched_total = 0
    for a in audits:
        matched_total += a.get("matched_candidates", 0)
        for k in a.get("kernels", []):
            prev = by_name.get(k["name"])
            if prev is None or k["total_instructions"] > prev["total_instructions"]:
                by_name[k["name"]] = k
    merged = sorted(by_name.values(), key=lambda r: r["name"])
    return {
        "mcpu": "gfx90a",
        "read_only": True,
        "disasm_filter": disasm_filter,
        "matched_candidates": matched_total,
        "audited_count": len(merged),
        "summary": {
            "total_instructions": sum(r["total_instructions"] for r in merged),
            "total_vmcnt0": sum(r["waitcnt_vmcnt0_count"] for r in merged),
            "total_lgkmcnt0": sum(r["waitcnt_lgkmcnt0_count"] for r in merged),
            "total_accvgpr_copies": sum(r["accvgpr_copy_count"] for r in merged),
            "total_scratch_insts": sum(r["scratch_inst_count"] for r in merged),
            "total_mfma": sum(r["mfma_count"] for r in merged),
            "kernels_with_scratch_insts": sum(1 for r in merged if r["scratch_inst_count"] > 0),
            "kernels_with_accvgpr_copies": sum(1 for r in merged if r["accvgpr_copy_count"] > 0),
        },
        "kernels": merged,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.inputs and args.opt_yaml_dir is None and args.cpu_mca_audit is None:
        parser.error("Provide at least one input binary, --opt-yaml-dir, or --cpu-mca-audit.")

    t0 = time.perf_counter()
    raw_kernels: list[KernelResource] = []
    sources: list[str] = []
    disasm_audits: list[dict[str, Any]] = []
    cpu_mca_report: dict[str, Any] | None = None

    effective_disasm_filter = args.disasm_filter
    if args.filter_regex and args.disasm_audit:
        effective_disasm_filter = (
            f"(?=.*(?:{args.filter_regex}))(?:{args.disasm_filter})"
            if args.disasm_filter
            else args.filter_regex
        )

    try:
        for inp in args.inputs:
            p = Path(inp)
            sources.append(str(p))
            ks, d_audit = _extract_from_binary_impl(
                p,
                target=args.target,
                objcopy=args.objcopy,
                bundler=args.bundler,
                readelf=args.readelf,
                workers=args.workers,
                scan_embedded_co=not args.no_scan_embedded_co,
                disasm_audit=args.disasm_audit,
                disasm_filter=effective_disasm_filter,
                disasm_max_kernels=args.disasm_max_kernels,
                objdump=args.objdump,
            )
            raw_kernels.extend(ks)
            if d_audit is not None:
                disasm_audits.append(d_audit)
        if args.opt_yaml_dir is not None:
            sources.append(str(args.opt_yaml_dir))
            raw_kernels.extend(extract_from_opt_yaml_path(args.opt_yaml_dir))
        if args.cpu_mca_audit is not None:
            sources.append(str(args.cpu_mca_audit))
            cpu_mca_report = run_cpu_mca_audit(
                args.cpu_mca_audit,
                symbol_filter=args.cpu_mca_filter,
                max_symbols=args.cpu_mca_max_symbols,
                cpu_objdump=args.cpu_objdump,
                llvm_mca=args.llvm_mca,
            )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR

    kernels = deduplicate_kernels(raw_kernels)
    if args.filter_regex:
        try:
            kernels = filter_kernels(kernels, args.filter_regex)
        except re.error as exc:
            print(f"ERROR: invalid --filter regex: {exc}", file=sys.stderr)
            return EXIT_ERROR

    gate_report: GateReport | None = None
    if args.baseline is not None:
        try:
            baseline_map = load_baseline_json(args.baseline)
        except Exception as exc:
            print(f"ERROR: failed to load --baseline: {exc}", file=sys.stderr)
            return EXIT_ERROR
        if args.filter_regex:
            filtered_base = filter_kernels(baseline_map.values(), args.filter_regex)
            baseline_map = {k.name: k for k in filtered_base}
        candidate_map = {k.name: k for k in kernels}
        gate_report = evaluate_regression_gate(baseline_map, candidate_map)

    elapsed_s = time.perf_counter() - t0
    summary = build_summary(kernels)

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "target": args.target,
        "inputs": sources,
        "filter": args.filter_regex,
        "raw_kernel_entries": len(raw_kernels),
        "summary": summary,
        "kernels": [k.to_dict() for k in kernels],
    }
    if not args.deterministic:
        payload["elapsed_s"] = round(elapsed_s, 4)
    if gate_report is not None:
        payload["gate"] = gate_report.to_dict()
    if args.disasm_audit:
        payload["disasm_audit"] = _merge_disasm_audits(
            disasm_audits, effective_disasm_filter
        )
    if cpu_mca_report is not None:
        payload["cpu_mca_audit"] = cpu_mca_report

    canonical_body = {k: v for k, v in payload.items() if k != "elapsed_s"}
    payload["content_sha256"] = hashlib.sha256(
        json.dumps(canonical_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    if args.json_out:
        serialized = json.dumps(payload, indent=2)
        if args.json_out == "-":
            print(serialized)
        else:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(serialized + "\n", encoding="utf-8")

    if not args.quiet and args.json_out != "-":
        if kernels or args.inputs or args.opt_yaml_dir is not None:
            print(
                f"Extracted {summary['total_kernels']} unique kernels "
                f"({len(raw_kernels)} entries) in {elapsed_s:.3f}s | "
                f"agpr>0: {summary['nonzero_agpr']}, scratch>0: {summary['nonzero_scratch']}, "
                f"vspill>0: {summary['nonzero_vgpr_spill']}, sspill>0: {summary['nonzero_sgpr_spill']}, "
                f"dynstack: {summary['dynamic_stack']}"
            )
        if kernels:
            print(format_table(kernels, top=args.top, sort_key=args.sort))
        if "disasm_audit" in payload:
            da = payload["disasm_audit"]
            ds = da["summary"]
            print(
                f"\nDISASM AUDIT (gfx90a): audited={da['audited_count']}/{da['matched_candidates']} | "
                f"insts={ds['total_instructions']}, vmcnt(0)={ds['total_vmcnt0']}, "
                f"lgkmcnt(0)={ds['total_lgkmcnt0']}, accvgpr_cp={ds['total_accvgpr_copies']}, "
                f"scratch_insts={ds['total_scratch_insts']}, mfma={ds['total_mfma']}"
            )
        if cpu_mca_report is not None:
            cs = cpu_mca_report["summary"]
            print(
                f"\nCPU MCA AUDIT (znver5): audited={cpu_mca_report['audited_count']}/{cpu_mca_report['matched_candidates']} | "
                f"llvm_mca={cpu_mca_report['llvm_mca_available']}, zmm_syms={cs['zmm_enabled_symbols']}, "
                f"mean_ipc={cs['mean_ipc']}, max_rthroughput={cs['max_block_rthroughput']}"
            )
        if gate_report is not None:
            print()
            print(format_gate_report(gate_report))
    elif gate_report is not None and not gate_report.passed:
        print(format_gate_report(gate_report), file=sys.stderr)

    if gate_report is not None and not gate_report.passed:
        return EXIT_REGRESSION
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
