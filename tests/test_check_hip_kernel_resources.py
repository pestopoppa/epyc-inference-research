"""Unit and CLI integration tests for scripts/utils/check_hip_kernel_resources.py."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "utils"))

import check_hip_kernel_resources as mod  # noqa: E402


# Real llvm-readelf --notes output excerpts captured from ROCm 6.2 gfx90a builds
REAL_ELF_NOTES_FIXTURE = """\
File: /tmp/hip_res/co_0.o
Displaying notes found in: .note
  Owner                Data size \tDescription
  AMDGPU               0x00000840\tNT_AMDGPU_METADATA (AMDGPU Metadata)
    AMDGPU Metadata:
        ---
amdhsa.kernels:
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .name:           shadow_arg_name_must_be_ignored
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .offset:         8
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 17152
    .kernarg_segment_align: 8
    .kernarg_segment_size: 128
    .max_flat_workgroup_size: 256
    .name:           _ZL10gv7_kernelILi2EEvPKcS1_S1_S1_PfP15HIP_vector_typeIfLj2EEfiiiiilllllll
    .private_segment_fixed_size: 0
    .sgpr_count:     44
    .sgpr_spill_count: 0
    .symbol:         _ZL10gv7_kernelILi2EEvPKcS1_S1_S1_PfP15HIP_vector_typeIfLj2EEfiiiiilllllll.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     229
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
    .group_segment_fixed_size: 0
    .max_flat_workgroup_size: 256
    .name:           _ZL13quantize_q8_1ILb1EEvPKfPvlllllj15HIP_vector_typeIjLj3EE
    .private_segment_fixed_size: 0
    .sgpr_count:     28
    .sgpr_spill_count: 0
    .symbol:         _ZL13quantize_q8_1ILb1EEvPKfPvlllllj15HIP_vector_typeIjLj3EE.kd
    .uses_dynamic_stack: false
    .vgpr_count:     11
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     256
    .args:
      - .offset:         0
        .size:           8
        .value_kind:     global_buffer
    .group_segment_fixed_size: 0
    .max_flat_workgroup_size: 256
    .name:           _ZL18flash_attn_ext_f16ILi320ELi256ELi1ELi32ELb0ELb0EEvPKc
    .private_segment_fixed_size: 552
    .sgpr_count:     104
    .sgpr_spill_count: 64
    .symbol:         _ZL18flash_attn_ext_f16ILi320ELi256ELi1ELi32ELb0ELb0EEvPKc.kd
    .uses_dynamic_stack: false
    .vgpr_count:     512
    .vgpr_spill_count: 137
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa--gfx90a
amdhsa.version:
  - 1
  - 2
...

File: /tmp/hip_res/emb_0.co
Displaying notes found in: .note
  Owner                Data size \tDescription
  AMDGPU               0x00001f3a\tNT_AMDGPU_METADATA (AMDGPU Metadata)
    AMDGPU Metadata:
        ---
amdhsa.kernels:
  - .agpr_count:     0
    .args:
      - .name:           Q
        .offset:         0
        .size:           8
    .group_segment_fixed_size: 65536
    .max_flat_workgroup_size: 512
    .name:           _ZN5aiter24fmha_fwd_hd128_bf16_rtneE
    .private_segment_fixed_size: 0
    .reqd_workgroup_size:
      - 512
      - 1
      - 1
    .sgpr_count:     96
    .symbol:         _ZN5aiter24fmha_fwd_hd128_bf16_rtneE.kd
    .vgpr_count:     256
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa--gfx90a
amdhsa.version:
  - 1
  - 2
...
"""


def _make_opt_yaml(
    *,
    func: str,
    sgpr: int,
    vgpr: int,
    agpr: int = 0,
    scratch: int = 0,
    dyn_stack: bool = False,
    occ: int = 8,
    sgpr_spill: int = 0,
    vgpr_spill: int = 0,
    lds: int = 0,
    src_file: str = "kernel.cu",
    line: int = 42,
) -> str:
    """Build a realistic ROCm 6.2 clang-18 kernel-resource-usage .opt.yaml snippet."""
    dyn_str = "True" if dyn_stack else "False"
    return f"""\
--- !Passed
Pass:            inline
Name:            Inlined
DebugLoc:        {{ File: {src_file}, Line: {line}, Column: 0 }}
Function:        {func}
Args:
  - Callee:          helper_fn
...
--- !Analysis
Pass:            kernel-resource-usage
Name:            FunctionName
DebugLoc:        {{ File: {src_file}, Line: {line}, Column: 0 }}
Function:        {func}
Args:
  - String:          'Function Name: '
  - FunctionName:    {func}
...
--- !Analysis
Pass:            kernel-resource-usage
Name:            NumSGPR
DebugLoc:        {{ File: {src_file}, Line: {line}, Column: 0 }}
Function:        {func}
Args:
  - String:          '    SGPRs: '
  - NumSGPR:         '{sgpr}'
...
--- !Analysis
Pass:            kernel-resource-usage
Name:            NumVGPR
DebugLoc:        {{ File: {src_file}, Line: {line}, Column: 0 }}
Function:        {func}
Args:
  - String:          '    VGPRs: '
  - NumVGPR:         '{vgpr}'
...
--- !Analysis
Pass:            kernel-resource-usage
Name:            NumAGPR
DebugLoc:        {{ File: {src_file}, Line: {line}, Column: 0 }}
Function:        {func}
Args:
  - String:          '    AGPRs: '
  - NumAGPR:         '{agpr}'
...
--- !Analysis
Pass:            kernel-resource-usage
Name:            ScratchSize
DebugLoc:        {{ File: {src_file}, Line: {line}, Column: 0 }}
Function:        {func}
Args:
  - String:          '    ScratchSize [bytes/lane]: '
  - ScratchSize:     '{scratch}'
...
--- !Analysis
Pass:            kernel-resource-usage
Name:            DynamicStack
DebugLoc:        {{ File: {src_file}, Line: {line}, Column: 0 }}
Function:        {func}
Args:
  - String:          '    Dynamic Stack: '
  - DynamicStack:    '{dyn_str}'
...
--- !Analysis
Pass:            kernel-resource-usage
Name:            Occupancy
DebugLoc:        {{ File: {src_file}, Line: {line}, Column: 0 }}
Function:        {func}
Args:
  - String:          '    Occupancy [waves/SIMD]: '
  - Occupancy:       '{occ}'
...
--- !Analysis
Pass:            kernel-resource-usage
Name:            SGPRSpill
DebugLoc:        {{ File: {src_file}, Line: {line}, Column: 0 }}
Function:        {func}
Args:
  - String:          '    SGPRs Spill: '
  - SGPRSpill:       '{sgpr_spill}'
...
--- !Analysis
Pass:            kernel-resource-usage
Name:            VGPRSpill
DebugLoc:        {{ File: {src_file}, Line: {line}, Column: 0 }}
Function:        {func}
Args:
  - String:          '    VGPRs Spill: '
  - VGPRSpill:       '{vgpr_spill}'
...
--- !Analysis
Pass:            kernel-resource-usage
Name:            BytesLDS
DebugLoc:        {{ File: {src_file}, Line: {line}, Column: 0 }}
Function:        {func}
Args:
  - String:          '    LDS Size [bytes/block]: '
  - BytesLDS:        '{lds}'
...
"""


def _pack_offload_bundle(entries: list[tuple[str, bytes]]) -> bytes:
    """Construct a valid __CLANG_OFFLOAD_BUNDLE__ binary blob for unit testing."""
    magic = mod.OFFLOAD_BUNDLE_MAGIC
    header_size = 24 + 8 + sum(24 + len(t.encode("utf-8")) for t, _ in entries)
    payload_offset = header_size
    header = bytearray(magic)
    header += struct.pack("<Q", len(entries))
    payload = bytearray()
    for triple, blob in entries:
        tb = triple.encode("utf-8")
        header += struct.pack("<QQQ", payload_offset, len(blob), len(tb))
        header += tb
        payload += blob
        payload_offset += len(blob)
    return bytes(header + payload)


# ---------------------------------------------------------------------------
# 1. Parsing real llvm-readelf --notes & .opt.yaml fixtures
# ---------------------------------------------------------------------------


def test_parse_real_elf_notes_fixture() -> None:
    kernels = mod.parse_elf_notes_text(REAL_ELF_NOTES_FIXTURE, origin="fixture")
    by_name = {k.name: k for k in kernels}
    assert len(by_name) == 4

    gv7 = by_name[
        "_ZL10gv7_kernelILi2EEvPKcS1_S1_S1_PfP15HIP_vector_typeIfLj2EEfiiiiilllllll"
    ]
    assert gv7.vgpr_count == 229
    assert gv7.agpr_count == 0
    assert gv7.total_vgpr_count == 229
    assert gv7.sgpr_count == 44
    assert gv7.scratch_size == 0
    assert gv7.lds_bytes == 17152
    assert gv7.vgpr_spill == 0
    assert gv7.sgpr_spill == 0
    assert gv7.uses_dynamic_stack is False
    assert gv7.wavefront_size == 64
    # 512 // alignUp(229, 8) = 512 // 232 = 2; LDS 17152 @ wg=256 -> 3 waves/SIMD
    assert gv7.vgpr_waves_per_simd_gfx90a == 2
    assert gv7.lds_waves_per_simd_gfx90a == 3
    assert gv7.max_waves_per_simd_gfx90a == 2

    q8 = by_name["_ZL13quantize_q8_1ILb1EEvPKfPvlllllj15HIP_vector_typeIjLj3EE"]
    assert q8.vgpr_count == 11
    assert q8.sgpr_count == 28
    assert q8.max_waves_per_simd_gfx90a == 8

    # Real gfx90a ELF metadata puts unified TotalNumVGPRs (512 = 256 arch + 256 agpr)
    # in .vgpr_count — must NOT double-count AGPRs into 768!
    fa = by_name["_ZL18flash_attn_ext_f16ILi320ELi256ELi1ELi32ELb0ELb0EEvPKc"]
    assert fa.vgpr_count == 512
    assert fa.agpr_count == 256
    assert fa.arch_vgpr_count == 256
    assert fa.total_vgpr_count == 512
    assert fa.scratch_size == 552
    assert fa.vgpr_spill == 137
    assert fa.sgpr_spill == 64
    assert fa.vgpr_count_includes_agpr is True
    assert fa.max_waves_per_simd_gfx90a == 1

    # Hand-assembled ASM .co blob omitting spill & uses_dynamic_stack fields
    aiter_fmha = by_name["_ZN5aiter24fmha_fwd_hd128_bf16_rtneE"]
    assert aiter_fmha.vgpr_count == 256
    assert aiter_fmha.lds_bytes == 65536
    assert aiter_fmha.vgpr_spill == 0
    assert aiter_fmha.sgpr_spill == 0
    assert aiter_fmha.uses_dynamic_stack is False
    # 1 WG/CU * 8 waves/WG (512 threads) / 4 SIMDs = 2 waves/SIMD
    assert aiter_fmha.max_waves_per_simd_gfx90a == 2


def test_parse_elf_notes_args_as_first_key() -> None:
    text = """\
---
amdhsa.kernels:
  - .args:
      - .name:           arg0
        .offset:         0
    .agpr_count:     0
    .group_segment_fixed_size: 1024
    .max_flat_workgroup_size: 256
    .name:           _Z10first_argsPf
    .private_segment_fixed_size: 16
    .sgpr_count:     20
    .vgpr_count:     32
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa--gfx90a
...
"""
    ks = mod.parse_elf_notes_text(text)
    assert len(ks) == 1
    assert ks[0].name == "_Z10first_argsPf"
    assert ks[0].vgpr_count == 32
    assert ks[0].scratch_size == 16
    assert ks[0].lds_bytes == 1024


def test_parse_opt_yaml_fixture_all_10_keys() -> None:
    text = (
        _make_opt_yaml(
            func="_Z7probe_kPKfPfi",
            sgpr=20,
            vgpr=13,
            agpr=0,
            scratch=80,
            dyn_stack=False,
            occ=8,
            sgpr_spill=0,
            vgpr_spill=0,
            lds=1024,
            src_file="probe.hip",
            line=2,
        )
        + _make_opt_yaml(
            func="_Z10agpr_test2PKDv4_DF16_S1_PDv4_f",
            sgpr=12,
            vgpr=30,
            agpr=136,
            scratch=0,
            dyn_stack=False,
            occ=3,
            sgpr_spill=0,
            vgpr_spill=0,
            lds=0,
            src_file="agpr_probe2.hip",
            line=6,
        )
    )
    ks = mod.parse_opt_yaml_text(text, origin="probe.opt.yaml")
    by_name = {k.name: k for k in ks}
    assert len(by_name) == 2

    p = by_name["_Z7probe_kPKfPfi"]
    assert p.sgpr_count == 20
    assert p.vgpr_count == 13
    assert p.agpr_count == 0
    assert p.scratch_size == 80
    assert p.lds_bytes == 1024
    assert p.uses_dynamic_stack is False
    assert p.max_waves_per_simd_gfx90a == 8
    assert p.debug_loc == {"file": "probe.hip", "line": 2, "column": 0}

    # In .opt.yaml, NumVGPR (30) and NumAGPR (136) are separate -> alignUp(30,4)+136 = 168
    a = by_name["_Z10agpr_test2PKDv4_DF16_S1_PDv4_f"]
    assert a.vgpr_count == 30
    assert a.agpr_count == 136
    assert a.total_vgpr_count == 168
    assert a.vgpr_count_includes_agpr is False
    assert a.vgpr_waves_per_simd_gfx90a == 3
    assert a.max_waves_per_simd_gfx90a == 3


def test_gfx90a_occupancy_tiers_match_clang18() -> None:
    # VGPR allocation granularity = 8, 512 unified regs/SIMD, max 256 ArchVGPR + 256 AGPR, max 8 waves/SIMD
    expected_vgpr_waves = [
        (1, 0, False, 8),
        (64, 0, False, 8),
        (65, 0, False, 7),
        (72, 0, False, 7),
        (73, 0, False, 6),
        (80, 0, False, 6),
        (81, 0, False, 5),
        (96, 0, False, 5),
        (97, 0, False, 4),
        (128, 0, False, 4),
        (129, 0, False, 3),
        (168, 0, False, 3),
        (169, 0, False, 2),
        (256, 0, False, 2),
        # >256 total requires AGPRs (ArchVGPR <= 256, AGPR <= 256)
        (257, 0, False, 0),
        (260, 128, True, 1),
        (512, 256, True, 1),
        (513, 256, True, 0),
    ]
    for v, a, inc_agpr, waves in expected_vgpr_waves:
        occ = mod.compute_gfx90a_occupancy(
            vgpr_count=v,
            agpr_count=a,
            sgpr_count=16,
            lds_bytes=0,
            vgpr_count_includes_agpr=inc_agpr,
        )
        assert occ["vgpr_waves_per_simd_gfx90a"] == waves, f"vgpr={v}, agpr={a}"

    # Unified ArchVGPR + AccVGPR alignment (accum_offset aligned to 4)
    assert mod.compute_gfx90a_occupancy(60, 4, 10, 0)["max_waves_per_simd_gfx90a"] == 8
    assert mod.compute_gfx90a_occupancy(60, 8, 10, 0)["max_waves_per_simd_gfx90a"] == 7
    assert mod.compute_gfx90a_occupancy(61, 4, 10, 0)["max_waves_per_simd_gfx90a"] == 7
    assert mod.compute_gfx90a_occupancy(128, 128, 10, 0)["max_waves_per_simd_gfx90a"] == 2
    assert mod.compute_gfx90a_occupancy(129, 128, 10, 0)["max_waves_per_simd_gfx90a"] == 1

    # SGPR boundary: <= 100 -> 8, 101..104 -> 7
    assert mod.compute_gfx90a_occupancy(2, 0, 100, 0)["sgpr_waves_per_simd_gfx90a"] == 8
    assert mod.compute_gfx90a_occupancy(2, 0, 101, 0)["sgpr_waves_per_simd_gfx90a"] == 7

    # LDS tiers (64 KiB/CU, 4 SIMDs/CU, 512 B granularity)
    assert mod.compute_gfx90a_occupancy(2, 0, 10, 32768, max_flat_workgroup_size=256)["max_waves_per_simd_gfx90a"] == 2
    assert mod.compute_gfx90a_occupancy(2, 0, 10, 33792, max_flat_workgroup_size=256)["max_waves_per_simd_gfx90a"] == 1
    assert mod.compute_gfx90a_occupancy(2, 0, 10, 17152, max_flat_workgroup_size=256)["max_waves_per_simd_gfx90a"] == 3
    assert mod.compute_gfx90a_occupancy(2, 0, 10, 65537, max_flat_workgroup_size=256)["max_waves_per_simd_gfx90a"] == 0


def test_split_offload_bundles_skips_non_gfx90a_cleanly() -> None:
    b_no_gfx90a = _pack_offload_bundle(
        [
            ("host-x86_64-unknown-linux--", b"\x00" * 16),
            ("hipv4-amdgcn-amd-amdhsa--gfx908", b"\x7fELF" + b"\x00" * 60),
        ]
    )
    b_has_gfx90a = _pack_offload_bundle(
        [
            ("host-x86_64-unknown-linux--", b"\x00" * 16),
            ("hipv4-amdgcn-amd-amdhsa--gfx90a", b"\x7fELF" + b"\x00" * 60),
        ]
    )
    concat = b_no_gfx90a + (b"\x00" * 32) + b_has_gfx90a
    bundles = mod.split_offload_bundles(concat)
    assert len(bundles) == 2
    assert mod._match_bundle_target(bundles[0][1], mod.DEFAULT_TARGET) is None
    assert mod._match_bundle_target(bundles[1][1], mod.DEFAULT_TARGET) == mod.DEFAULT_TARGET


def test_deduplicate_keeps_conservative_worst_case() -> None:
    k_good = mod.KernelResource.build(name="dup_k", vgpr_count=128, scratch_size=16, vgpr_spill=0)
    k_bad = mod.KernelResource.build(name="dup_k", vgpr_count=128, scratch_size=32, vgpr_spill=4)
    deduped = mod.deduplicate_kernels([k_good, k_bad])
    assert len(deduped) == 1
    assert deduped[0].scratch_size == 32
    assert deduped[0].vgpr_spill == 4


# ---------------------------------------------------------------------------
# 2. Regression gate CLI tests (non-zero exit 2 on regressions, exit 0 on clean/improved)
# ---------------------------------------------------------------------------


def _write_baseline(tmp_path: Path, opt_yaml_text: str) -> Path:
    base_dir = tmp_path / "base_yaml"
    base_dir.mkdir(exist_ok=True)
    (base_dir / "tu.opt.yaml").write_text(opt_yaml_text, encoding="utf-8")
    base_json = tmp_path / "baseline.json"
    rc = mod.main(["--opt-yaml-dir", str(base_dir), "--json-out", str(base_json), "--quiet"])
    assert rc == 0
    return base_json


def _run_candidate_gate(
    tmp_path: Path,
    baseline_json: Path,
    cand_yaml_text: str,
    extra_args: list[str] | None = None,
) -> tuple[int, dict]:
    cand_dir = tmp_path / "cand_yaml"
    cand_dir.mkdir(exist_ok=True)
    (cand_dir / "tu.opt.yaml").write_text(cand_yaml_text, encoding="utf-8")
    out_json = tmp_path / "cand_report.json"
    argv = [
        "--opt-yaml-dir",
        str(cand_dir),
        "--baseline",
        str(baseline_json),
        "--json-out",
        str(out_json),
        "--quiet",
    ]
    if extra_args:
        argv.extend(extra_args)
    rc = mod.main(argv)
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    return rc, payload


def test_gate_fails_on_synthetic_vgpr_spill(tmp_path: Path) -> None:
    base = _make_opt_yaml(func="_Z9hot_quantPf", sgpr=32, vgpr=64, occ=8, vgpr_spill=0)
    cand = _make_opt_yaml(func="_Z9hot_quantPf", sgpr=32, vgpr=64, occ=8, vgpr_spill=4)
    base_json = _write_baseline(tmp_path, base)
    rc, payload = _run_candidate_gate(tmp_path, base_json, cand)
    assert rc == mod.EXIT_REGRESSION
    rules = {v["rule"] for v in payload["gate"]["violations"]}
    assert "vgpr_spill_increase" in rules


def test_gate_fails_on_synthetic_sgpr_spill(tmp_path: Path) -> None:
    base = _make_opt_yaml(func="_Z9hot_fattnPf", sgpr=78, vgpr=128, occ=4, sgpr_spill=0)
    cand = _make_opt_yaml(func="_Z9hot_fattnPf", sgpr=84, vgpr=128, occ=4, sgpr_spill=3)
    base_json = _write_baseline(tmp_path, base)
    rc, payload = _run_candidate_gate(tmp_path, base_json, cand)
    assert rc == mod.EXIT_REGRESSION
    rules = {v["rule"] for v in payload["gate"]["violations"]}
    assert "sgpr_spill_increase" in rules


def test_gate_fails_on_agpr_plus_vgpr_occupancy_drop(tmp_path: Path) -> None:
    # Exact #32365 CDNA2 blind spot: NumVGPR stays flat at 120, NumAGPR grows 0 -> 64,
    # pushing unified Arch+Acc total 120 -> 184 and cutting occupancy 4 -> 2 waves/SIMD.
    base = _make_opt_yaml(func="_Z8mfma_mmqPf", sgpr=48, vgpr=120, agpr=0, occ=4)
    cand = _make_opt_yaml(func="_Z8mfma_mmqPf", sgpr=48, vgpr=120, agpr=64, occ=2)
    base_json = _write_baseline(tmp_path, base)
    rc, payload = _run_candidate_gate(tmp_path, base_json, cand)
    assert rc == mod.EXIT_REGRESSION
    rules = {v["rule"] for v in payload["gate"]["violations"]}
    assert "agpr_vgpr_occupancy_drop" in rules


def test_gate_fails_on_scratch_size_increase_without_vgpr_spill(tmp_path: Path) -> None:
    # Local-array private frame growth (e.g., FATTN-VEC-PRIVATE-TRAFFIC): VGPRSpill stays 0
    # while ScratchSize jumps 0 -> 144 B/lane.
    base = _make_opt_yaml(func="_Z10fattn_vec0Pf", sgpr=64, vgpr=120, scratch=0, occ=4)
    cand = _make_opt_yaml(func="_Z10fattn_vec0Pf", sgpr=64, vgpr=120, scratch=144, occ=4)
    base_json = _write_baseline(tmp_path, base)
    rc, payload = _run_candidate_gate(tmp_path, base_json, cand)
    assert rc == mod.EXIT_REGRESSION
    rules = {v["rule"] for v in payload["gate"]["violations"]}
    assert "scratch_size_increase" in rules


def test_gate_fails_on_dynamic_stack_introduced(tmp_path: Path) -> None:
    base = _make_opt_yaml(func="_Z8dyn_kernPf", sgpr=32, vgpr=40, dyn_stack=False, occ=8)
    cand = _make_opt_yaml(func="_Z8dyn_kernPf", sgpr=32, vgpr=40, dyn_stack=True, occ=8)
    base_json = _write_baseline(tmp_path, base)
    rc, payload = _run_candidate_gate(tmp_path, base_json, cand)
    assert rc == mod.EXIT_REGRESSION
    rules = {v["rule"] for v in payload["gate"]["violations"]}
    assert "dynamic_stack_introduced" in rules


def test_gate_passes_on_clean_and_improved_candidate(tmp_path: Path) -> None:
    base = (
        _make_opt_yaml(
            func="_Z10gv7_kernelPf",
            sgpr=44,
            vgpr=200,
            agpr=0,
            scratch=32,
            vgpr_spill=4,
            lds=17152,
            occ=2,
        )
        + _make_opt_yaml(
            func="_Z13quantize_q8_1Pf",
            sgpr=28,
            vgpr=12,
            agpr=0,
            scratch=0,
            vgpr_spill=0,
            lds=0,
            occ=8,
        )
    )
    # Candidate improves gv7_kernel (eliminates scratch & vgpr spill, drops VGPR 200 -> 160 so occ 2 -> 3)
    # and nudges quantize_q8_1 within the same 8-wave tier (12 -> 16 VGPR, 0 spills).
    cand = (
        _make_opt_yaml(
            func="_Z10gv7_kernelPf",
            sgpr=44,
            vgpr=160,
            agpr=0,
            scratch=0,
            vgpr_spill=0,
            lds=17152,
            occ=3,
        )
        + _make_opt_yaml(
            func="_Z13quantize_q8_1Pf",
            sgpr=28,
            vgpr=16,
            agpr=0,
            scratch=0,
            vgpr_spill=0,
            lds=0,
            occ=8,
        )
    )
    base_json = _write_baseline(tmp_path, base)
    rc, payload = _run_candidate_gate(tmp_path, base_json, cand)
    assert rc == mod.EXIT_OK
    assert payload["gate"]["passed"] is True
    assert payload["gate"]["violations_count"] == 0
    assert payload["gate"]["improvements_count"] >= 3


def test_gate_cross_mode_elf_baseline_vs_opt_yaml_candidate(tmp_path: Path) -> None:
    # Baseline from ELF NT_AMDGPU_METADATA where .vgpr_count=168 ALREADY includes .agpr_count=136
    elf_notes = """\
---
amdhsa.kernels:
  - .agpr_count:     136
    .group_segment_fixed_size: 0
    .max_flat_workgroup_size: 256
    .name:           _Z10agpr_test2Pf
    .private_segment_fixed_size: 0
    .sgpr_count:     12
    .sgpr_spill_count: 0
    .uses_dynamic_stack: false
    .vgpr_count:     168
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa--gfx90a
...
"""
    base_kernels = mod.parse_elf_notes_text(elf_notes)
    base_json = tmp_path / "elf_baseline.json"
    base_json.write_text(
        json.dumps({"schema_version": "1.0", "kernels": [k.to_dict() for k in base_kernels]}),
        encoding="utf-8",
    )

    # Identical candidate expressed in .opt.yaml (NumVGPR=30, NumAGPR=136 -> total 168 -> 3 waves)
    clean_yaml = _make_opt_yaml(func="_Z10agpr_test2Pf", sgpr=12, vgpr=30, agpr=136, occ=3)
    rc_ok, payload_ok = _run_candidate_gate(tmp_path, base_json, clean_yaml)
    assert rc_ok == mod.EXIT_OK
    assert payload_ok["gate"]["passed"] is True

    # Regressed candidate in .opt.yaml (NumAGPR 136 -> 144 -> total 176 -> 2 waves)
    reg_yaml = _make_opt_yaml(func="_Z10agpr_test2Pf", sgpr=12, vgpr=30, agpr=144, occ=2)
    rc_fail, payload_fail = _run_candidate_gate(tmp_path, base_json, reg_yaml)
    assert rc_fail == mod.EXIT_REGRESSION
    assert payload_fail["gate"]["violations"][0]["rule"] == "agpr_vgpr_occupancy_drop"


def test_gate_filter_regex_scopes_regression_check(tmp_path: Path) -> None:
    base = _make_opt_yaml(func="_Z8clean_k0Pf", sgpr=20, vgpr=32, occ=8) + _make_opt_yaml(
        func="_Z9other_regPf", sgpr=20, vgpr=32, occ=8, scratch=0
    )
    cand = _make_opt_yaml(func="_Z8clean_k0Pf", sgpr=20, vgpr=32, occ=8) + _make_opt_yaml(
        func="_Z9other_regPf", sgpr=20, vgpr=32, occ=8, scratch=64
    )
    base_json = _write_baseline(tmp_path, base)

    rc_clean, payload_clean = _run_candidate_gate(
        tmp_path, base_json, cand, extra_args=["--filter", "clean_k0"]
    )
    assert rc_clean == mod.EXIT_OK
    assert payload_clean["gate"]["matched_count"] == 1

    rc_fail, payload_fail = _run_candidate_gate(
        tmp_path, base_json, cand, extra_args=["--filter", "other_reg"]
    )
    assert rc_fail == mod.EXIT_REGRESSION
    assert payload_fail["gate"]["matched_count"] == 1


def test_gate_fails_on_lds_occupancy_cliff_and_cli_exit_code(tmp_path: Path) -> None:
    import subprocess

    base = _make_opt_yaml(func="_Z9lds_boundPf", sgpr=32, vgpr=64, lds=16384, occ=4)
    cand = _make_opt_yaml(func="_Z9lds_boundPf", sgpr=32, vgpr=64, lds=33792, occ=1)
    base_json = _write_baseline(tmp_path, base)

    cand_dir = tmp_path / "lds_cand"
    cand_dir.mkdir()
    (cand_dir / "tu.opt.yaml").write_text(cand, encoding="utf-8")
    script = REPO_ROOT / "scripts" / "utils" / "check_hip_kernel_resources.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--opt-yaml-dir",
            str(cand_dir),
            "--baseline",
            str(base_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == mod.EXIT_REGRESSION
    assert "REGRESSION GATE [FAIL]" in proc.stdout
    assert "occupancy_drop" in proc.stdout


# ---------------------------------------------------------------------------
# 3. P4 read-only gfx90a disassembly audit & Zen 5 llvm-mca companion tests
# ---------------------------------------------------------------------------


SYNTHETIC_GFX90A_DISASM = """\
/mock/co0.o:\tfile format elf64-amdgpu

Disassembly of section .text:

00000000000a1000 <_ZL10gv7_kernelILi2EEvPKc>:
\ts_load_dwordx4 s[0:3], s[4:5], 0x0                         // 0000000a1000: C0060002 00000000
\ts_waitcnt lgkmcnt(0)                                       // 0000000a1008: BF8CC07F
\tbuffer_load_dwordx4 v[0:3], v4, s[0:3], 0 offen            // 0000000a100C: E0501000 80000400
\tglobal_load_dwordx4 v[4:7], v[8:9], off                    // 0000000a1014: DC548000 047F0008
\ts_waitcnt vmcnt(1) lgkmcnt(1)                              // 0000000a101C: BF8C0171
\tds_read_b128 v[10:13], v14                                 // 0000000a1020: D8FA0000 0A00000E
\ts_waitcnt lgkmcnt(0)                                       // 0000000a1028: BF8CC07F
\ts_waitcnt vmcnt(0)                                         // 0000000a102C: BF8C0F70
\tv_accvgpr_write_b32 a0, v0                                 // 0000000a1030: D3D80000 00000100
\tv_mfma_f32_16x16x16_f16 a[0:3], v[0:1], v[10:11], a[0:3]   // 0000000a1038: D3C40000 00000A00
\tv_mfma_f32_16x16x16_f16 a[0:3], v[2:3], v[12:13], a[0:3]   // 0000000a1040: D3C40000 00000C02
\tv_accvgpr_read_b32 v15, a0                                 // 0000000a1048: D3D9000F 00000000
\tscratch_load_dword v16, off, s6                            // 0000000a1050: DC504000 10060000
\tscratch_store_dword off, v16, s6                           // 0000000a1058: DC704000 00061000
\ts_add_i32 s7, s7, 1                                        // 0000000a1060: 81078107
\ts_cmp_lt_i32 s7, 16                                        // 0000000a1064: BF048007
\ts_cbranch_scc1 65526                                       // 0000000a1068: BF85FFF6 <_ZL10gv7_kernelILi2EEvPKc+0x2c>
\ts_endpgm                                                   // 0000000a106C: BF810000
"""


SYNTHETIC_X86_DISASM = """\
/mock/libggml-cpu.so:\tfile format elf64-x86-64

Disassembly of section .text:

<_Z28gemm_q4_b32_8x8_q8_0_lut_avxI13block_mxfp4x8EviPfmPKvS3_iiDv4_x>:
\tendbr64
\tpushq\t%rbp
\tmovq\t%rsp, %rbp
1000:\tvmovdqu8\t(%rdi), %zmm0
1006:\tvpermb\t%zmm1, %zmm0, %zmm2
100c:\tvpdpbusd\t%zmm2, %zmm3, %zmm4
1012:\tvfmadd231ps\t%zmm4, %zmm5, %zmm6
1018:\tvmovups\t64(%rsp), %zmm7
1020:\taddq\t$0x20, %rdi
1024:\tdecq\t%rcx
1027:\tjne\t1000 <_Z28gemm_q4_b32_8x8_q8_0_lut_avxI13block_mxfp4x8EviPfmPKvS3_iiDv4_x+0x10>
\tpopq\t%rbp
\tretq
"""


SYNTHETIC_LLVM_MCA_OUTPUT = """\
Iterations:        100
Instructions:      500
Total Cycles:      225
Total uOps:        600

Dispatch Width:    6
uOps Per Cycle:    2.67
IPC:               2.22
Block RThroughput: 2.25


Instruction Info:
[1]: #uOps

Resources:
[0]   - Zn4AGU0
[1]   - Zn4AGU1
[2]   - Zn4AGU2
[3]   - Zn4ALU0
[4]   - Zn4ALU1
[5]   - Zn4ALU2
[6]   - Zn4ALU3
[7]   - Zn4BRU1
[8]   - Zn4FP0
[9]   - Zn4FP1
[10]  - Zn4FP2
[11]  - Zn4FP3
[12.0] - Zn4FP45
[12.1] - Zn4FP45
[13]  - Zn4FPSt
[14.0] - Zn4LSU
[14.1] - Zn4LSU
[14.2] - Zn4LSU
[15.0] - Zn4Load
[15.1] - Zn4Load
[15.2] - Zn4Load
[16.0] - Zn4Store
[16.1] - Zn4Store


Resource pressure per iteration:
[0]    [1]    [2]    [3]    [4]    [5]    [6]    [7]    [8]    [9]    [10]   [11]   [12.0] [12.1] [13]   [14.0] [14.1] [14.2] [15.0] [15.1] [15.2] [16.0] [16.1]
0.33   0.33   0.34   0.50   0.50    -      -      -     1.25   1.25   1.00   0.50   0.50   0.50    -     0.33   0.33   0.34   0.33   0.33   0.34    -      -

Resource pressure by instruction:
"""


def test_gfx90a_cliff_headroom_and_disasm_parser() -> None:
    kr = mod.KernelResource.build(
        name="_ZL10gv7_kernelILi2EEvPKc",
        vgpr_count=120,
        agpr_count=0,
        sgpr_count=44,
        lds_bytes=17152,
        max_flat_workgroup_size=256,
    )
    cliff = mod.compute_gfx90a_cliff_headroom(kr)
    # 120 VGPRs -> 4 waves/SIMD (max 128 -> +8 headroom before drop to 3 waves)
    assert cliff["vgpr_waves_per_simd"] == 4
    assert cliff["vgpr_to_next_drop"] == 8
    assert cliff["next_vgpr_drop_waves"] == 3
    # 17152 B LDS -> 3 waves/SIMD (max 21504 B -> +4352 B headroom before drop to 2 waves)
    assert cliff["lds_waves_per_simd"] == 3
    assert cliff["lds_to_next_drop"] == 4352
    assert cliff["next_lds_drop_waves"] == 2
    assert cliff["occupancy_limiter"] == "lds"

    recs = mod.parse_gfx90a_disasm_text(SYNTHETIC_GFX90A_DISASM, resource_map={kr.name: kr})
    assert len(recs) == 1
    r = recs[0]
    assert r["family"] == "gv7"
    assert r["total_instructions"] == 18
    assert r["waitcnt_total"] == 4
    assert r["waitcnt_vmcnt0_count"] == 1
    assert r["waitcnt_lgkmcnt0_count"] == 2
    assert r["waitcnt_vmcnt_nonzero_count"] == 1
    assert r["waitcnt_lgkmcnt_nonzero_count"] == 1
    assert r["waitcnt_vmcnt0_per_100"] == pytest.approx(5.556, abs=1e-3)
    assert r["waitcnt_lgkmcnt0_per_100"] == pytest.approx(11.111, abs=1e-3)
    assert r["accvgpr_read_count"] == 1
    assert r["accvgpr_write_count"] == 1
    assert r["accvgpr_copy_count"] == 2
    assert r["scratch_load_count"] == 1
    assert r["scratch_store_count"] == 1
    assert r["scratch_inst_count"] == 2
    assert r["mfma_count"] == 2
    assert r["buffer_load_count"] == 1
    assert r["global_load_count"] == 1
    assert r["mem_load_count"] == 2
    assert r["lds_read_count"] == 1
    assert r["mfma_to_load_ratio"] == pytest.approx(1.0)
    # Backward branch +0x2c (0x102c) -> 0x1068 covers 10 instructions including vmcnt(0), 2x MFMA
    assert r["hot_loop_instructions"] == 10
    assert r["hot_loop_vmcnt0_count"] == 1
    assert r["hot_loop_mfma_count"] == 2
    assert r["cliff_headroom"] == cliff


def test_x86_hot_loop_and_llvm_mca_parser() -> None:
    stats = mod.extract_x86_hot_loop_and_stats(SYNTHETIC_X86_DISASM)
    assert stats["hot_loop_selection"] == "backward_branch"
    assert stats["total_instructions"] == 13
    assert stats["zmm_instructions"] == 5
    assert stats["zmm_share_pct"] == pytest.approx(100.0 * 5 / 13, abs=0.05)
    assert stats["fma_instructions"] == 1
    assert stats["vnni_instructions"] == 1
    assert stats["shuffle_perm_instructions"] == 1
    assert stats["hot_loop_stack_spill_mem_ops"] == 1
    assert "vfmadd231ps" in stats["hot_loop_asm"]
    assert "jne" not in stats["hot_loop_asm"]

    mca = mod.parse_llvm_mca_output(SYNTHETIC_LLVM_MCA_OUTPUT)
    assert mca["iterations"] == 100
    assert mca["ipc"] == pytest.approx(2.22)
    assert mca["block_rthroughput"] == pytest.approx(2.25)
    assert mca["port_pressure"]["fp0_3"] == pytest.approx(4.0)
    assert mca["port_pressure"]["fp45"] == pytest.approx(1.0)
    assert mca["port_pressure"]["agu"] == pytest.approx(1.0)
    assert mca["port_pressure"]["lsu"] == pytest.approx(2.0)
    assert mca["port_pressure"]["bottleneck_resource"] in ("Zn4FP0", "Zn4FP1")
    assert mca["port_pressure"]["bottleneck_cycles_per_iter"] == pytest.approx(1.25)


def test_cpu_mca_audit_degrades_gracefully_when_llvm_mca_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_so = tmp_path / "libggml-cpu.so"
    fake_so.write_bytes(b"\x7fELF")

    def _fake_resolve(configured: str, fallbacks: tuple[str, ...]) -> str:
        if "llvm-mca" in configured or "llvm-mca" in fallbacks:
            raise FileNotFoundError("llvm-mca missing")
        if "nm" in configured or "nm" in fallbacks:
            return "/usr/bin/nm"
        return "/usr/bin/objdump"

    class _Proc:
        def __init__(self, returncode: int, stdout: str, stderr: str = "") -> None:
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    def _fake_run(cmd: list[str], **kwargs: object) -> _Proc:
        if "nm" in cmd[0]:
            return _Proc(
                0,
                "00000000000a1000 00000000000a0080 T _Z28gemm_q4_b32_8x8_q8_0_lut_avxI13block_mxfp4x8EviPfmPKvS3_iiDv4_x\n",
            )
        return _Proc(0, SYNTHETIC_X86_DISASM)

    monkeypatch.setattr(mod, "_resolve_tool", _fake_resolve)
    monkeypatch.setattr(mod.subprocess, "run", _fake_run)

    report = mod.run_cpu_mca_audit(fake_so)
    assert report["llvm_mca_available"] is False
    assert report["audited_count"] == 1
    assert report["symbols"][0]["zmm_instructions"] == 5
    assert report["symbols"][0]["mca"] is None


def test_deterministic_json_output_hash_matches(tmp_path: Path) -> None:
    yaml_dir = tmp_path / "yaml"
    yaml_dir.mkdir()
    (yaml_dir / "tu.opt.yaml").write_text(
        _make_opt_yaml(func="_Z9det_checkPf", sgpr=32, vgpr=64, occ=8),
        encoding="utf-8",
    )
    out1 = tmp_path / "r1.json"
    out2 = tmp_path / "r2.json"
    assert mod.main(["--opt-yaml-dir", str(yaml_dir), "--deterministic", "--json-out", str(out1), "--quiet"]) == 0
    assert mod.main(["--opt-yaml-dir", str(yaml_dir), "--deterministic", "--json-out", str(out2), "--quiet"]) == 0
    b1 = out1.read_bytes()
    b2 = out2.read_bytes()
    assert b1 == b2
    p1 = json.loads(b1.decode("utf-8"))
    assert "elapsed_s" not in p1
    assert len(p1["content_sha256"]) == 64


