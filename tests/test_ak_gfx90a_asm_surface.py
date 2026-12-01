"""AK-GFX90A-ASM-SURFACE: Offline unit & toolchain tests for gfx90a_asm_surface.

Runs strictly offline (zero GPU touches, HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="").
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_KERNEL_RND = _REPO_ROOT / "scripts" / "kernel_rnd"
_SCRIPTS_UTILS = _REPO_ROOT / "scripts" / "utils"
for _p in (str(_KERNEL_RND), str(_SCRIPTS_UTILS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import check_hip_kernel_resources as chr_mod  # noqa: E402
from autokernel import gfx90a_asm_surface as surf  # noqa: E402


def test_rocm_toolchain_paths_exist() -> None:
    tc = surf.resolve_rocm_toolchain()
    tools = tc["tools"]
    for key in ("clang++", "clang-offload-bundler", "llvm-mc", "ld.lld", "llvm-readelf", "llvm-objdump"):
        assert Path(tools[key]).is_file(), f"missing ROCm tool {key}: {tools[key]}"
    assert "clang" in tc["clang_version"].lower()


def test_candidate_representation_and_validation() -> None:
    cand_a = surf.make_reference_subtier_a_candidate()
    assert cand_a.sub_tier == surf.SUBTIER_HIP_BUILTINS
    assert cand_a.target_arch == "gfx90a"
    assert cand_a.occupancy_constraint.wavefront_size == 64
    assert cand_a.occupancy_constraint.max_vgpr == 64
    assert cand_a.occupancy_constraint.mfma_targeted is True
    assert cand_a.occupancy_constraint.max_lds_bytes == 65536

    # Serialization round-trip preserves digest
    payload = cand_a.to_dict()
    rehydrated = surf.Gfx90aLowLevelCandidate.from_dict(payload, hip_source=cand_a.hip_source)
    assert rehydrated.candidate_digest() == cand_a.candidate_digest()

    # Waitcnt hint descriptor renders valid inline assembly hint
    w_hint = surf.BuiltinMutation(
        kind="waitcnt_hint",
        mechanism_id="gfx90a.sched_barrier",
        params={"vmcnt": 1, "lgkmcnt": 0},
    )
    assert "s_waitcnt vmcnt(1) lgkmcnt(0)" in w_hint.render_snippet()

    # Reject non-wave64, >256 VGPR, >64KiB LDS, AGPR without MFMA, FP8 MFMA, bad sub-tier
    with pytest.raises(surf.Gfx90aSurfaceError, match="wave64"):
        surf.Wave64OccupancyConstraint(wavefront_size=32)
    with pytest.raises(surf.Gfx90aSurfaceError, match="max_vgpr"):
        surf.Wave64OccupancyConstraint(max_vgpr=300)
    with pytest.raises(surf.Gfx90aSurfaceError, match="max_lds_bytes"):
        surf.Wave64OccupancyConstraint(max_lds_bytes=65537)
    with pytest.raises(surf.Gfx90aSurfaceError, match="mfma_targeted=True"):
        surf.Wave64OccupancyConstraint(mfma_targeted=False, allow_agpr=True)
    with pytest.raises(surf.Gfx90aSurfaceError, match="does not exist on gfx90a"):
        surf.BuiltinMutation(
            kind="mfma_builtin",
            mechanism_id="gfx90a.mfma_before_barrier",
            intrinsic="__builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8",
        )
    with pytest.raises(surf.Gfx90aSurfaceError, match="Unsupported sub_tier"):
        surf.Gfx90aLowLevelCandidate(
            candidate_id="bad-tier",
            sub_tier="c_unknown",
            kernel_name="k",
            hip_source="__global__ void k(){}",
        )
    with pytest.raises(surf.Gfx90aSurfaceError, match="mfma_targeted=True"):
        surf.Gfx90aLowLevelCandidate(
            candidate_id="mfma-without-flag",
            sub_tier="a",
            kernel_name="k",
            mutations=(
                surf.BuiltinMutation(
                    kind="mfma_builtin",
                    mechanism_id="gfx90a.mfma_before_barrier",
                    intrinsic="__builtin_amdgcn_mfma_f32_16x16x4f32",
                ),
            ),
            occupancy_constraint=surf.Wave64OccupancyConstraint(mfma_targeted=False),
            hip_source="__global__ void k(){}",
        )


def test_subtier_a_offline_hip_compile_and_isa_evidence(tmp_path: Path) -> None:
    cand_a = surf.make_reference_subtier_a_candidate()
    art = surf.compile_subtier_a_hip(cand_a, tmp_path / "subtier_a", emit_host_object=True)
    assert art.code_object_path.is_file()
    assert art.object_path is not None and art.object_path.is_file()
    assert art.code_object_bytes > 0

    ev = surf.capture_isa_evidence(art.code_object_path, candidate=cand_a)
    hdr = ev["elf_header"]
    assert hdr["valid_elf"] is True
    assert hdr["e_machine"] == surf.EM_AMDGPU
    assert hdr["is_hsaco_shared"] is True
    assert hdr["mach_name"] == "gfx90a"
    assert ev["amdhsa_target"] == "amdgcn-amd-amdhsa--gfx90a"
    assert ev["gate"]["passed"] is True, f"gate failed: {ev['gate']}"

    assert len(ev["kernels"]) == 1
    k = ev["kernels"][0]
    assert k["name"] == "ak_subtier_a_mfma_sched"
    assert k["wavefront_size"] == 64
    assert k["arch_vgpr_count"] <= 64
    assert k["lds_bytes"] <= 65536
    assert k["scratch_size"] == 0
    assert k["vgpr_spill"] == 0
    assert k["sgpr_spill"] == 0
    assert k["occupancy"]["max_waves_per_simd_gfx90a"] >= 4

    mix = k["instruction_mix"]
    assert mix["mfma_count"] >= 1
    assert mix["mem_load_count"] >= 2
    assert mix["s_waitcnt_total"] >= 1
    assert mix["s_setprio_count"] >= 2
    assert mix["scratch_inst_count"] == 0
    assert mix["hot_loop_instructions"] > 0

    interleave = k["mfma_load_interleave"]
    assert interleave["mfma_to_vmem_load_ratio"] is not None
    assert interleave["mfma_to_vmem_load_ratio"] > 0.0
    assert isinstance(interleave["mfma_to_load_gap_hist"], dict)


def test_subtier_b_offline_asm_to_hsaco_and_isa_evidence(tmp_path: Path) -> None:
    cand_b = surf.make_reference_subtier_b_candidate()
    art = surf.compile_subtier_b_asm_co(cand_b, tmp_path / "subtier_b")
    assert art.code_object_path.is_file()
    assert art.object_path is not None and art.object_path.is_file()

    ev = surf.capture_isa_evidence(art.code_object_path, candidate=cand_b)
    hdr = ev["elf_header"]
    assert hdr["valid_elf"] is True
    assert hdr["e_machine"] == surf.EM_AMDGPU
    assert hdr["e_type"] == surf.ET_DYN
    assert hdr["is_hsaco_shared"] is True
    assert hdr["mach_name"] == "gfx90a"
    assert ev["amdhsa_target"] == "amdgcn-amd-amdhsa--gfx90a"
    assert ev["gate"]["passed"] is True, f"gate failed: {ev['gate']}"

    assert len(ev["kernels"]) == 1
    k = ev["kernels"][0]
    assert k["name"] == "ak_subtier_b_vec_dot_asm"
    assert k["vgpr_count"] == 16
    assert k["agpr_count"] == 0
    assert k["sgpr_count"] == 16
    assert k["scratch_size"] == 0
    assert k["occupancy"]["max_waves_per_simd_gfx90a"] == 8

    mix = k["instruction_mix"]
    assert mix["v_dot_count"] >= 1
    assert mix["mfma_count"] >= 1
    assert mix["global_load_count"] >= 1
    assert mix["global_store_count"] >= 1
    assert mix["s_waitcnt_total"] >= 2
    assert mix["scratch_inst_count"] == 0
    assert k["mfma_load_interleave"]["mfma_to_vmem_load_ratio"] == 1.0


def test_real_compiled_asm_spill_rejected_fail_closed(tmp_path: Path) -> None:
    """Assemble a real gfx90a .co carrying scratch_load + nonzero spill metadata and verify rejection."""
    spill_asm = """\
.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.protected ak_real_spill_test
.globl ak_real_spill_test
.p2align 8
.type ak_real_spill_test,@function
ak_real_spill_test:
    scratch_load_dword v4, off, s0
    s_waitcnt vmcnt(0)
    s_endpgm
.Lfunc_end0:
    .size ak_real_spill_test, .Lfunc_end0-ak_real_spill_test

.rodata
.p2align 6, 0x0
.amdhsa_kernel ak_real_spill_test
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 16
    .amdhsa_kernarg_size 8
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
    .amdhsa_next_free_vgpr 8
    .amdhsa_next_free_sgpr 16
    .amdhsa_accum_offset 8
    .amdhsa_reserve_vcc 0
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
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 8
    .max_flat_workgroup_size: 256
    .name:           ak_real_spill_test
    .private_segment_fixed_size: 16
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         ak_real_spill_test.kd
    .uses_dynamic_stack: false
    .vgpr_count:     8
    .vgpr_spill_count: 2
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa--gfx90a
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
"""
    cand = surf.Gfx90aLowLevelCandidate(
        candidate_id="ak-real-spill",
        sub_tier="b",
        kernel_name="ak_real_spill_test",
        asm_source=spill_asm,
    )
    art = surf.compile_subtier_b_asm_co(cand, tmp_path / "spill")
    ev = surf.capture_isa_evidence(art.code_object_path, candidate=cand)
    assert ev["gate"]["passed"] is False
    assert ev["gate"]["checks"]["zero_scratch_spills"] is False
    assert ev["kernels"][0]["instruction_mix"]["scratch_load"] == 1
    assert any(f["rule"] == "nonzero_scratch_or_spill" for f in ev["gate"]["failures"])


def test_synthetic_fail_closed_controls(tmp_path: Path) -> None:
    valid_hdr = {
        "valid_elf": True,
        "e_machine": surf.EM_AMDGPU,
        "e_type": surf.ET_DYN,
        "e_type_name": "ET_DYN",
        "mach_name": "gfx90a",
    }

    # 1. Invalid / corrupt ELF bytes fail closed
    corrupt = tmp_path / "corrupt.co"
    corrupt.write_bytes(b"\x7fELF" + b"\x00" * 16)
    ev_bad = surf.capture_isa_evidence(corrupt)
    assert ev_bad["gate"]["passed"] is False
    assert ev_bad["gate"]["checks"]["valid_elf"] is False

    # 2. Wrong architecture (gfx942) fails closed
    kr_942 = chr_mod.KernelResource.build(
        name="k942",
        vgpr_count=16,
        sgpr_count=16,
        wavefront_size=64,
        target="amdgcn-amd-amdhsa--gfx942",
    )
    gate_942 = surf.evaluate_safety_gate_from_records(
        elf_header={**valid_hdr, "mach_name": "mach_0x42"},
        amdhsa_target="amdgcn-amd-amdhsa--gfx942",
        kernels=[kr_942],
        disasm_by_kernel={},
    )
    assert gate_942["passed"] is False
    assert gate_942["checks"]["gfx90a_target_match"] is False

    # 3. Non-MFMA candidate using AGPR > 0 fails closed
    kr_agpr = chr_mod.KernelResource.build(
        name="k_agpr",
        vgpr_count=20,
        agpr_count=4,
        sgpr_count=16,
        wavefront_size=64,
        vgpr_count_includes_agpr=True,
        target="amdgcn-amd-amdhsa--gfx90a",
    )
    gate_agpr = surf.evaluate_safety_gate_from_records(
        elf_header=valid_hdr,
        amdhsa_target=surf.GFX90A_TARGET,
        kernels=[kr_agpr],
        disasm_by_kernel={},
        constraint=surf.Wave64OccupancyConstraint(mfma_targeted=False),
    )
    assert gate_agpr["passed"] is False
    assert any(f["rule"] == "agpr_disallowed_non_mfma" for f in gate_agpr["failures"])

    # 4. VGPR > 64 or LDS > 64 KiB fails wave64 occupancy constraint
    kr_vgpr = chr_mod.KernelResource.build(
        name="k_vgpr80",
        vgpr_count=80,
        sgpr_count=16,
        lds_bytes=70000,
        wavefront_size=64,
        target="amdgcn-amd-amdhsa--gfx90a",
    )
    gate_vgpr = surf.evaluate_safety_gate_from_records(
        elf_header=valid_hdr,
        amdhsa_target=surf.GFX90A_TARGET,
        kernels=[kr_vgpr],
        disasm_by_kernel={},
        constraint=surf.Wave64OccupancyConstraint(max_vgpr=64, max_lds_bytes=65536),
    )
    assert gate_vgpr["passed"] is False
    rules = {f["rule"] for f in gate_vgpr["failures"]}
    assert {"vgpr_budget_exceeded", "lds_budget_exceeded"}.issubset(rules)

    # 5. Missing amdhsa metadata fails closed
    gate_empty = surf.evaluate_safety_gate_from_records(
        elf_header=valid_hdr,
        amdhsa_target=surf.GFX90A_TARGET,
        kernels=[],
        disasm_by_kernel={},
    )
    assert gate_empty["passed"] is False
    assert gate_empty["checks"]["valid_amdhsa_metadata"] is False


def test_offline_receipt_generation_and_hygiene(tmp_path: Path) -> None:
    out_json = tmp_path / "AK-GFX90A-ASM-SURFACE-OFFLINE.json"
    rc = surf.main(["--emit-receipt", str(out_json)])
    assert rc == 0
    assert out_json.is_file()
    raw = out_json.read_text(encoding="utf-8")
    assert "/tmp/" not in raw
    assert not re.search(r"(?<![A-Za-z0-9_])\d{12,19}(?![A-Za-z0-9_])", raw)

    doc = json.loads(raw)
    assert doc["verdict"] == "OFFLINE_SURFACE_READY"
    assert doc["offline_only"] is True
    assert doc["gpu_touched"] is False
    assert doc["subtier_a_hip_builtins"]["isa_evidence"]["gate"]["passed"] is True
    assert doc["subtier_b_hand_asm_co"]["isa_evidence"]["gate"]["passed"] is True
    assert doc["fail_closed_controls"]["synthetic_spill_rejected"] is True
    assert doc["fail_closed_controls"]["synthetic_bad_arch_rejected"] is True
    assert doc["fail_closed_controls"]["invalid_elf_rejected"] is True
