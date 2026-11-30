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


def _extract_amdgpu_yaml_docs(notes_text: str) -> list[str]:
    """Extract `--- ...` AMDGPU metadata YAML blocks while stripping verbose `.args:` trees."""
    docs: list[str] = []
    cur_doc: list[str] | None = None
    skip_indent: int | None = None

    for line in notes_text.splitlines():
        stripped = line.strip()
        if stripped == "---":
            if cur_doc:
                docs.append("\n".join(cur_doc))
            cur_doc = []
            skip_indent = None
            continue

        if cur_doc is None:
            continue

        if (
            stripped == "..."
            or line.startswith("File:")
            or line.startswith("Displaying notes found")
        ):
            if cur_doc:
                docs.append("\n".join(cur_doc))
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
        docs.append("\n".join(cur_doc))

    return docs


def parse_elf_notes_text(
    notes_text: str, origin: str | None = None
) -> list[KernelResource]:
    """Parse `llvm-readelf --notes` NT_AMDGPU_METADATA output into KernelResource records."""
    results: list[KernelResource] = []
    for doc_str in _extract_amdgpu_yaml_docs(notes_text):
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

            results.append(
                KernelResource.build(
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
            )
    return results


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

    while pos < n:
        idx_raw = data.find(OFFLOAD_BUNDLE_MAGIC, pos)
        idx_ccob = data.find(COMPRESSED_BUNDLE_MAGIC, pos)

        candidates = [i for i in (idx_raw, idx_ccob) if i != -1]
        if not candidates:
            break
        idx = min(candidates)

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


def _run_readelf_notes_batched(
    co_files: list[str],
    readelf: str,
    origin: str,
    batch_size: int = 256,
) -> list[KernelResource]:
    results: list[KernelResource] = []
    for i in range(0, len(co_files), batch_size):
        batch = co_files[i : i + batch_size]
        proc = subprocess.run(
            [readelf, "--notes", *batch],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            results.extend(parse_elf_notes_text(proc.stdout, origin=origin))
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
                    results.extend(parse_elf_notes_text(sp.stdout, origin=origin))
    return results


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
    return _run_readelf_notes_batched(co_files, readelf=readelf, origin=origin)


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
    if not path.exists():
        raise FileNotFoundError(f"Input binary not found: {path}")

    real_path = path.resolve()
    with real_path.open("rb") as f:
        head = f.read(64)

    readelf_bin = _resolve_tool(readelf, ("llvm-readelf", "readelf"))

    # Case 1: Standalone AMDGPU code object (.co / unbundled .o)
    if len(head) >= 20 and head[:4] == ELF_MAGIC:
        e_machine = struct.unpack_from("<H", head, 18)[0]
        if e_machine == EM_AMDGPU:
            return _run_readelf_notes_batched(
                [str(real_path)], readelf=readelf_bin, origin=f"{path.name}:co"
            )

    # Case 2: Raw offload bundle (.hipfb / extracted .hip_fatbin)
    if head.startswith(OFFLOAD_BUNDLE_MAGIC) or head.startswith(COMPRESSED_BUNDLE_MAGIC):
        bundler_bin = _resolve_tool(bundler, ("clang-offload-bundler",))
        raw = real_path.read_bytes()
        with tempfile.TemporaryDirectory(prefix="hip_res_") as td:
            return _unbundle_fatbin_bytes(
                raw,
                target=target,
                bundler=bundler_bin,
                readelf=readelf_bin,
                workers=workers,
                origin=f"{path.name}:bundle",
                td=td,
                prefix="raw",
            )

    # Case 3: Host ELF (.so / executable / .o) containing .hip_fatbin* and/or embedded .co blobs
    if len(head) >= 4 and head[:4] == ELF_MAGIC:
        objcopy_bin = _resolve_tool(objcopy, ("llvm-objcopy", "objcopy"))
        bundler_bin = _resolve_tool(bundler, ("clang-offload-bundler",))
        sections = _list_elf_sections(real_path, readelf_bin)
        fatbin_sections = [s for s in sections if s[0].startswith(".hip_fatbin")]
        if not fatbin_sections:
            # Try standard section name once in case readelf -S formatting differed
            fatbin_sections = [(".hip_fatbin", 0, 0)]

        results: list[KernelResource] = []
        with tempfile.TemporaryDirectory(prefix="hip_res_") as td:
            for sec_idx, (sec_name, _off, _sz) in enumerate(fatbin_sections):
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
                if proc.returncode == 0 and os.path.exists(fb_path) and os.path.getsize(fb_path) > 0:
                    fb_bytes = Path(fb_path).read_bytes()
                    results.extend(
                        _unbundle_fatbin_bytes(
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
                    results.extend(
                        _run_readelf_notes_batched(
                            emb_files,
                            readelf=readelf_bin,
                            origin=f"{path.name}:embedded_co",
                        )
                    )
        return results

    raise ValueError(f"Unsupported binary format (not ELF or clang offload bundle): {path}")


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
    p.add_argument("--quiet", action="store_true", help="Suppress human-readable table output.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.inputs and args.opt_yaml_dir is None:
        parser.error("Provide at least one input binary or --opt-yaml-dir.")

    t0 = time.perf_counter()
    raw_kernels: list[KernelResource] = []
    sources: list[str] = []

    try:
        for inp in args.inputs:
            p = Path(inp)
            sources.append(str(p))
            raw_kernels.extend(
                extract_from_binary(
                    p,
                    target=args.target,
                    objcopy=args.objcopy,
                    bundler=args.bundler,
                    readelf=args.readelf,
                    workers=args.workers,
                    scan_embedded_co=not args.no_scan_embedded_co,
                )
            )
        if args.opt_yaml_dir is not None:
            sources.append(str(args.opt_yaml_dir))
            raw_kernels.extend(extract_from_opt_yaml_path(args.opt_yaml_dir))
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
        "elapsed_s": round(elapsed_s, 4),
        "raw_kernel_entries": len(raw_kernels),
        "summary": summary,
        "kernels": [k.to_dict() for k in kernels],
    }
    if gate_report is not None:
        payload["gate"] = gate_report.to_dict()

    if args.json_out:
        serialized = json.dumps(payload, indent=2)
        if args.json_out == "-":
            print(serialized)
        else:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(serialized + "\n", encoding="utf-8")

    if not args.quiet and args.json_out != "-":
        print(
            f"Extracted {summary['total_kernels']} unique kernels "
            f"({len(raw_kernels)} entries) in {elapsed_s:.3f}s | "
            f"agpr>0: {summary['nonzero_agpr']}, scratch>0: {summary['nonzero_scratch']}, "
            f"vspill>0: {summary['nonzero_vgpr_spill']}, sspill>0: {summary['nonzero_sgpr_spill']}, "
            f"dynstack: {summary['dynamic_stack']}"
        )
        if kernels:
            print(format_table(kernels, top=args.top, sort_key=args.sort))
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
