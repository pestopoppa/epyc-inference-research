	.text
	.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
	.protected	mx0                     ; -- Begin function mx0
	.globl	mx0
	.p2align	8
	.type	mx0,@function
mx0:                                    ; @mx0
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dword s2, s[4:5], 0x24
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dwordx2 s[0:1], s[4:5], 0x10
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v13, 0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v19, v13
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v2, s8
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_and_b32 s2, s2, 0xffff
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mul_i32 s6, s6, s2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v3, s9
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_u32_e32 v12, s6, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mad_u64_u32 v[4:5], s[2:3], v12, 17, v[2:3]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dwordx4 v[0:3], v[4:5], off offset:1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_ubyte v16, v[4:5], off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v4, s10
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v5, s11
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mad_u64_u32 v[14:15], s[2:3], v12, 36, v[4:5]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dwordx4 v[4:7], v[14:15], off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dwordx4 v[8:11], v[14:15], off offset:16
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dword v17, v[14:15], off offset:32
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s2, 0xc080604
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v14, 0x3020100
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s3, 0xf4f8fafc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v15, 0xfdfeff00
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v18, 0x200000
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b64 v[12:13], 2, v[12:13]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v20, s1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v22, 1, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v21, 0x7070707, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v23, 4, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v0, 5, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v22, 0x4040404, v22
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v25, 1, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v34, s2, v14, v21
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v21, s3, v15, v21
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v23, 0x7070707, v23
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v0, 0x4040404, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_or_b32_e32 v22, 0x3020100, v22
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v24, 0x7070707, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v26, 4, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v1, 5, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v25, 0x4040404, v25
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_or_b32_e32 v0, 0x3020100, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v38, s2, v14, v23
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v23, s3, v15, v23
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v21, v21, v34, v22
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v28, 1, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v35, s2, v14, v24
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v24, s3, v15, v24
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v26, 0x7070707, v26
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v1, 0x4040404, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_or_b32_e32 v25, 0x3020100, v25
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v0, v23, v38, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v21, v5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v27, 0x7070707, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v29, 4, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v2, 5, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v28, 0x4040404, v28
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_or_b32_e32 v1, 0x3020100, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v39, s2, v14, v26
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v26, s3, v15, v26
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v22, v24, v35, v25
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v0, v9
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v31, 1, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v36, s2, v14, v27
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v27, s3, v15, v27
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v29, 0x7070707, v29
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v2, 0x4040404, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_or_b32_e32 v28, 0x3020100, v28
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v1, v26, v39, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v22, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v30, 0x7070707, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v32, 4, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v3, 5, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v31, 0x4040404, v31
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_or_b32_e32 v2, 0x3020100, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v40, s2, v14, v29
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v29, s3, v15, v29
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v23, v27, v36, v28
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v1, v10
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v37, s2, v14, v30
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v30, s3, v15, v30
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v32, 0x7070707, v32
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v3, 0x4040404, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_or_b32_e32 v31, 0x3020100, v31
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v2, v29, v40, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v23, v7
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_or_b32_e32 v3, 0x3020100, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v14, s2, v14, v32
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v15, s3, v15, v32
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v24, v30, v37, v31
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v2, v11
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v3, v15, v14, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v24, v8
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_f32_f16_e32 v4, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v3, v17
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b32_e32 v33, 23, v16
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v33, 0.5, v33
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cmp_ne_u32_e32 vcc, 0, v16
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_f32_i32_e32 v0, v19
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cndmask_b32_e32 v1, v18, v33, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v1, v1, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v2, v1, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v0, vcc, s0, v12
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v1, vcc, v20, v13, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_store_dword v[0:1], v2, off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel mx0
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 280
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_kernarg_preload_length  0
		.amdhsa_user_sgpr_kernarg_preload_offset  0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 41
		.amdhsa_next_free_sgpr 12
		.amdhsa_accum_offset 44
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
	.text
.Lfunc_end0:
	.size	mx0, .Lfunc_end0-mx0
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 1112
; NumSgprs: 16
; NumVgprs: 41
; NumAgprs: 0
; TotalNumVgprs: 41
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 5
; NumSGPRsForWavesPerEU: 16
; NumVGPRsForWavesPerEU: 41
; AccumOffset: 44
; Occupancy: 8
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 10
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.protected	mx1                     ; -- Begin function mx1
	.globl	mx1
	.p2align	8
	.type	mx1,@function
mx1:                                    ; @mx1
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dword s2, s[4:5], 0x24
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dwordx2 s[0:1], s[4:5], 0x10
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s4, 0xf4f8fafc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v13, 0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v2, s8
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_and_b32 s2, s2, 0xffff
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mul_i32 s6, s6, s2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v3, s9
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_u32_e32 v12, s6, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mad_u64_u32 v[4:5], s[2:3], v12, 17, v[2:3]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dwordx4 v[0:3], v[4:5], off offset:1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_ubyte v16, v[4:5], off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v4, s10
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v5, s11
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mad_u64_u32 v[14:15], s[2:3], v12, 36, v[4:5]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dwordx4 v[4:7], v[14:15], off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dwordx4 v[8:11], v[14:15], off offset:16
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dword v17, v[14:15], off offset:32
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v14, 0x3020100
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s3, 0xc080604
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v15, 0xfdfeff00
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s2, 0x4040404
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v19, v13
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v18, 0x200000
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b64 v[12:13], 2, v[12:13]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v20, s1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v21, 0x7070707, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v22, 1, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v23, 4, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v0, 5, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v22, s2, v22, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v34, s3, v14, v21
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v21, s4, v15, v21
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v23, 0x7070707, v23
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v24, 0x7070707, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v25, 1, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v26, 4, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v0, s2, v0, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v21, v21, v34, v22
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v22, s3, v14, v23
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v23, s4, v15, v23
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v1, 5, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v25, s2, v25, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v35, s3, v14, v24
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v24, s4, v15, v24
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v26, 0x7070707, v26
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v21, v5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v0, v23, v22, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v27, 0x7070707, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v28, 1, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v29, 4, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v1, s2, v1, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v24, v24, v35, v25
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v25, s3, v14, v26
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v26, s4, v15, v26
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v0, v9
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v2, 5, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v28, s2, v28, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v36, s3, v14, v27
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v27, s4, v15, v27
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v29, 0x7070707, v29
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v1, v26, v25, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v24, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v30, 0x7070707, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v32, 4, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v2, s2, v2, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v27, v27, v36, v28
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v28, s3, v14, v29
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v29, s4, v15, v29
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v1, v10
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v31, 1, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v3, 5, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v37, s3, v14, v30
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v30, s4, v15, v30
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v32, 0x7070707, v32
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v2, v29, v28, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v27, v7
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v31, s2, v31, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v3, s2, v3, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v30, v30, v37, v31
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v14, s3, v14, v32
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v15, s4, v15, v32
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v2, v11
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v3, v15, v14, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v30, v8
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_f32_f16_e32 v4, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v19, v3, v17
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b32_e32 v33, 23, v16
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v33, 0.5, v33
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cmp_ne_u32_e32 vcc, 0, v16
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_f32_i32_e32 v0, v19
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cndmask_b32_e32 v1, v18, v33, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v1, v1, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v2, v1, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v0, vcc, s0, v12
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v1, vcc, v20, v13, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_store_dword v[0:1], v2, off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel mx1
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 280
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_kernarg_preload_length  0
		.amdhsa_user_sgpr_kernarg_preload_offset  0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 38
		.amdhsa_next_free_sgpr 12
		.amdhsa_accum_offset 40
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
	.text
.Lfunc_end1:
	.size	mx1, .Lfunc_end1-mx1
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 1028
; NumSgprs: 16
; NumVgprs: 38
; NumAgprs: 0
; TotalNumVgprs: 38
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 4
; NumSGPRsForWavesPerEU: 16
; NumVGPRsForWavesPerEU: 38
; AccumOffset: 40
; Occupancy: 8
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 9
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.protected	mx2                     ; -- Begin function mx2
	.globl	mx2
	.p2align	8
	.type	mx2,@function
mx2:                                    ; @mx2
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dword s2, s[4:5], 0x24
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dwordx2 s[0:1], s[4:5], 0x10
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s4, 0xf4f8fafc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v13, 0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v2, s8
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_and_b32 s2, s2, 0xffff
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mul_i32 s6, s6, s2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v3, s9
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_u32_e32 v12, s6, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mad_u64_u32 v[4:5], s[2:3], v12, 17, v[2:3]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dwordx4 v[0:3], v[4:5], off offset:1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_ubyte v16, v[4:5], off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v4, s10
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v5, s11
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mad_u64_u32 v[14:15], s[2:3], v12, 36, v[4:5]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dwordx4 v[4:7], v[14:15], off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dwordx4 v[8:11], v[14:15], off offset:16
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dword v17, v[14:15], off offset:32
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v14, 0x3020100
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s3, 0xc080604
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v15, 0xfdfeff00
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s2, 0x4040404
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v18, v13
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s5, 0x400000
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b64 v[12:13], 2, v[12:13]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v19, s1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v20, 0x7070707, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v21, 1, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v22, 4, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v0, 5, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v21, s2, v21, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v32, s3, v14, v20
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v20, s4, v15, v20
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v22, 0x7070707, v22
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v23, 0x7070707, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v24, 1, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v25, 4, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v0, s2, v0, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v20, v20, v32, v21
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v21, s3, v14, v22
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v22, s4, v15, v22
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v1, 5, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v24, s2, v24, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v33, s3, v14, v23
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v23, s4, v15, v23
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v25, 0x7070707, v25
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v18, v20, v5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v0, v22, v21, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v26, 0x7070707, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v27, 1, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v28, 4, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v1, s2, v1, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v23, v23, v33, v24
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v24, s3, v14, v25
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v25, s4, v15, v25
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v18, v0, v9
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v2, 5, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v27, s2, v27, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v34, s3, v14, v26
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v26, s4, v15, v26
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v28, 0x7070707, v28
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v1, v25, v24, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v18, v23, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v29, 0x7070707, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v31, 4, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v2, s2, v2, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v26, v26, v34, v27
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v27, s3, v14, v28
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v28, s4, v15, v28
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v18, v1, v10
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v30, 1, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v3, 5, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v35, s3, v14, v29
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v29, s4, v15, v29
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v31, 0x7070707, v31
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v2, v28, v27, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v18, v26, v7
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v30, s2, v30, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v3, s2, v3, v14
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v29, v29, v35, v30
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v14, s3, v14, v31
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v15, s4, v15, v31
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v18, v2, v11
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v3, v15, v14, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v18, v29, v8
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_f32_f16_e32 v4, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v18, v3, v17
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b32_e32 v16, 23, v16
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_max_u32 v1, s5, v16
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v1, 0.5, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v1, v1, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_f32_i32_e32 v0, v18
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v2, v1, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v0, vcc, s0, v12
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v1, vcc, v19, v13, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_store_dword v[0:1], v2, off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel mx2
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 280
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_kernarg_preload_length  0
		.amdhsa_user_sgpr_kernarg_preload_offset  0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 36
		.amdhsa_next_free_sgpr 12
		.amdhsa_accum_offset 36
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
	.text
.Lfunc_end2:
	.size	mx2, .Lfunc_end2-mx2
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 1024
; NumSgprs: 16
; NumVgprs: 36
; NumAgprs: 0
; TotalNumVgprs: 36
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 4
; NumSGPRsForWavesPerEU: 16
; NumVGPRsForWavesPerEU: 36
; AccumOffset: 36
; Occupancy: 8
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 8
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.protected	vec0                    ; -- Begin function vec0
	.globl	vec0
	.p2align	8
	.type	vec0,@function
vec0:                                   ; @vec0
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dwordx2 s[8:9], s[4:5], 0x10
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dword s7, s[4:5], 0x24
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v2, s0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v3, s1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_and_b32 s0, s7, 0xffff
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mul_i32 s6, s6, s0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_u32_e32 v0, s6, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v1, 2, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b32_e32 v6, 3, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mad_u64_u32 v[2:3], s[0:1], v1, 34, v[2:3]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v8, 24, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v4, s2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v5, s3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v6, vcc, v2, v8
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v7, vcc, 0, v3, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mad_u64_u32 v[4:5], s[0:1], v1, 36, v[4:5]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v8, vcc, v4, v8
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v9, vcc, 0, v5, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dwordx2 v[10:11], v[8:9], off offset:4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dwordx2 v[12:13], v[6:7], off offset:2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_ushort v14, v[2:3], off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dword v15, v[4:5], off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v1, 0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v2, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v5, s9
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v0, vcc, s8, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v1, vcc, v5, v1, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v2, v12, v10
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_f32_f16_e32 v3, v14
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_f32_f16_e32 v4, v15
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v2, v13, v11
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v3, v3, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_f32_i32_e32 v2, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v2, v3, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_store_dword v[0:1], v2, off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel vec0
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 280
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_kernarg_preload_length  0
		.amdhsa_user_sgpr_kernarg_preload_offset  0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 16
		.amdhsa_next_free_sgpr 10
		.amdhsa_accum_offset 16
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
	.text
.Lfunc_end3:
	.size	vec0, .Lfunc_end3-vec0
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 352
; NumSgprs: 14
; NumVgprs: 16
; NumAgprs: 0
; TotalNumVgprs: 16
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 14
; NumVGPRsForWavesPerEU: 16
; AccumOffset: 16
; Occupancy: 8
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 3
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.protected	pair0                   ; -- Begin function pair0
	.globl	pair0
	.p2align	8
	.type	pair0,@function
pair0:                                  ; @pair0
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dword s7, s[4:5], 0x24
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dwordx2 s[8:9], s[4:5], 0x10
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v5, 0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v10, 0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mul_i32 s6, s6, s4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_u32_e32 v4, s6, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v0, 2, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_movk_i32 s4, 0x44
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_lo_u32 v0, v0, s4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v9, 3, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v1, s1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v0, vcc, s0, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v1, vcc, 0, v1, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b32_e32 v2, 4, v9
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v8, 2, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v0, vcc, v0, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v1, vcc, 0, v1, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b32_e32 v2, 1, v8
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v6, vcc, v0, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v7, vcc, 0, v1, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dwordx4 v[0:3], v[6:7], off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cmp_eq_u32_e32 vcc, 1, v9
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_and_saveexec_b64 s[0:1], vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_cbranch_execz .LBB4_2
; %bb.1:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dword v10, v[6:7], off offset:16
.LBB4_2:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_or_b64 exec, exec, s[0:1]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v6, s2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v7, s3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v11, 1, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mad_u64_u32 v[6:7], s[0:1], v11, 36, v[6:7]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b32_e32 v11, 4, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v11, 16, v11
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v16, vcc, v6, v11
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v17, vcc, 0, v7, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dwordx4 v[12:15], v[16:17], off offset:4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dword v11, v[6:7], off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_xor_b32_e32 v6, 2, v8
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_dpp v7, v0 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cmp_eq_u32_e32 vcc, 0, v9
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v16, 0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cndmask_b32_e32 v7, v10, v7, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cndmask_b32_e32 v9, v10, v0, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_alignbyte_b32 v0, v1, v0, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_alignbyte_b32 v1, v2, v1, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_alignbyte_b32 v2, v3, v2, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_alignbyte_b32 v3, v7, v3, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_dpp v6, v9 quad_perm:[0,0,1,1] row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v7, 16, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cmp_eq_u32_e32 vcc, 0, v8
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cndmask_b32_e32 v6, v7, v6, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_f32_f16_e32 v6, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v16, v0, v12
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v16, v1, v13
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v16, v2, v14
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_f32_f16_e32 v7, v11
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_dot4c_i32_i8_e32 v16, v3, v15
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b64 v[0:1], 2, v[4:5]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v3, s9
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v4, v7, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_f32_i32_e32 v2, v16
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v0, vcc, s8, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v1, vcc, v3, v1, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fma_f32 v2, v4, v2, 0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_store_dword v[0:1], v2, off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel pair0
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 280
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_kernarg_preload_length  0
		.amdhsa_user_sgpr_kernarg_preload_offset  0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 18
		.amdhsa_next_free_sgpr 10
		.amdhsa_accum_offset 20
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
	.text
.Lfunc_end4:
	.size	pair0, .Lfunc_end4-pair0
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 612
; NumSgprs: 14
; NumVgprs: 18
; NumAgprs: 0
; TotalNumVgprs: 18
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 2
; NumSGPRsForWavesPerEU: 14
; NumVGPRsForWavesPerEU: 18
; AccumOffset: 20
; Occupancy: 8
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 4
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.protected	quant0                  ; -- Begin function quant0
	.globl	quant0
	.p2align	8
	.type	quant0,@function
quant0:                                 ; @quant0
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dword s7, s[4:5], 0x1c
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v1, 0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s5, 0x42fe0000
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mul_i32 s6, s6, s4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_u32_e32 v0, s6, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b64 v[2:3], 2, v[0:1]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v4, s1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v2, vcc, s0, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v3, vcc, v4, v3, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dword v2, v[2:3], off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_brev_b32 s4, -2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v3, 0x7fffffff, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	ds_swizzle_b32 v3, v3 offset:swizzle(SWAP,16)
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_max_f32_e64 v4, |v2|, |v2|
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_max_f32_e32 v3, v3, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_max_f32_e32 v3, v4, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,8)
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_max_f32_e32 v4, v4, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_max_f32_e32 v3, v3, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,4)
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_max_f32_e32 v4, v4, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_max_f32_e32 v3, v3, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	s_nop 1
	v_max_f32_dpp v3, v3, v3 quad_perm:[2,3,0,1]
	s_nop 1
	v_max_f32_dpp v3, v3, v3 quad_perm:[1,0,3,2]
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_scale_f32 v4, s[0:1], s5, s5, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_rcp_f32_e32 v5, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_scale_f32 v6, vcc, v3, s5, v3
	; wave barrier
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fma_f32 v7, -v4, v5, 1.0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fmac_f32_e32 v5, v7, v5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v7, v6, v5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fma_f32 v8, -v4, v7, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fmac_f32_e32 v7, v8, v5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fma_f32 v4, -v4, v7, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_fmas_f32 v4, v4, v5, v7
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_fixup_f32 v4, v4, s5, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cmp_lt_f32_e32 vcc, 0, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_and_saveexec_b64 s[0:1], vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_cbranch_execz .LBB5_2
; %bb.1:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_scale_f32 v1, s[6:7], v4, v4, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_rcp_f32_e32 v3, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_scale_f32 v5, vcc, v2, v4, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fma_f32 v6, -v1, v3, 1.0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fmac_f32_e32 v3, v6, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v6, v5, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fma_f32 v7, -v1, v6, v5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fmac_f32_e32 v6, v7, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fma_f32 v1, -v1, v6, v5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_fmas_f32 v1, v1, v3, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_fixup_f32 v1, v1, v4, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_trunc_f32_e32 v2, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_sub_f32_e32 v3, v1, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cmp_ge_f32_e64 s[6:7], |v3|, 0.5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cndmask_b32_e64 v3, 0, 1.0, s[6:7]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_bfi_b32 v1, s4, v3, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_f32_e32 v1, v2, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_i32_f32_e32 v1, v1
.LBB5_2:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_or_b64 exec, exec, s[0:1]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v2, 5, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mad_u64_u32 v[2:3], s[0:1], v2, 36, s[2:3]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v0, 31, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v6, vcc, v2, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v7, vcc, 0, v3, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cmp_eq_u32_e32 vcc, 0, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_store_byte v[6:7], v1, off offset:4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_and_saveexec_b64 s[0:1], vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_cbranch_execz .LBB5_4
; %bb.3:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_f16_f32_e32 v0, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_pack_b32_f16 v0, v0, 0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_store_dword v[2:3], v0, off
.LBB5_4:                                ; %_Z5quantILi0EEvPKfP1A.exit
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel quant0
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 272
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_kernarg_preload_length  0
		.amdhsa_user_sgpr_kernarg_preload_offset  0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 9
		.amdhsa_next_free_sgpr 8
		.amdhsa_accum_offset 12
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
	.text
.Lfunc_end5:
	.size	quant0, .Lfunc_end5-quant0
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 724
; NumSgprs: 12
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 12
; NumVGPRsForWavesPerEU: 9
; AccumOffset: 12
; Occupancy: 8
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.protected	quant1                  ; -- Begin function quant1
	.globl	quant1
	.p2align	8
	.type	quant1,@function
quant1:                                 ; @quant1
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dword s7, s[4:5], 0x1c
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v1, 0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mul_i32 s6, s6, s4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_u32_e32 v0, s6, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b64 v[2:3], 2, v[0:1]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v4, s1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v2, vcc, s0, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v3, vcc, v4, v3, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_load_dword v2, v[2:3], off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s4, 0x42fe0000
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v3, 0x7fffffff, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	ds_swizzle_b32 v3, v3 offset:swizzle(SWAP,16)
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_max_f32_e64 v4, |v2|, |v2|
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_max_f32_e32 v3, v3, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_max_f32_e32 v3, v4, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,8)
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_max_f32_e32 v4, v4, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_max_f32_e32 v3, v3, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	ds_swizzle_b32 v4, v3 offset:swizzle(SWAP,4)
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_max_f32_e32 v4, v4, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_max_f32_e32 v3, v3, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	s_nop 1
	v_max_f32_dpp v3, v3, v3 quad_perm:[2,3,0,1]
	s_nop 1
	v_max_f32_dpp v3, v3, v3 quad_perm:[1,0,3,2]
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_scale_f32 v4, s[0:1], s4, s4, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_rcp_f32_e32 v5, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_scale_f32 v6, vcc, v3, s4, v3
	; wave barrier
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fma_f32 v7, -v4, v5, 1.0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fmac_f32_e32 v5, v7, v5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v7, v6, v5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fma_f32 v8, -v4, v7, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fmac_f32_e32 v7, v8, v5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fma_f32 v4, -v4, v7, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_fmas_f32 v4, v4, v5, v7
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_fixup_f32 v4, v4, s4, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cmp_lt_f32_e32 vcc, 0, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_and_saveexec_b64 s[0:1], vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_cbranch_execz .LBB6_2
; %bb.1:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_scale_f32 v1, s[4:5], v4, v4, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_rcp_f32_e32 v3, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_scale_f32 v5, vcc, v2, v4, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_brev_b32 s4, 1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fma_f32 v6, -v1, v3, 1.0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fmac_f32_e32 v3, v6, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v6, v5, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fma_f32 v7, -v1, v6, v5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fmac_f32_e32 v6, v7, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_fma_f32 v1, -v1, v6, v5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_fmas_f32 v1, v1, v3, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_div_fixup_f32 v1, v1, v4, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v2, 0.5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v2, s4, v1, v2
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_f32_e32 v2, v1, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_i32_f32_e32 v2, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cmp_nlt_f32_e64 vcc, |v1|, 0.5
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cndmask_b32_e32 v1, 0, v2, vcc
.LBB6_2:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_or_b64 exec, exec, s[0:1]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v2, 5, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mad_u64_u32 v[2:3], s[0:1], v2, 36, s[2:3]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v0, 31, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v6, vcc, v2, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v7, vcc, 0, v3, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cmp_eq_u32_e32 vcc, 0, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_store_byte v[6:7], v1, off offset:4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_and_saveexec_b64 s[0:1], vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_cbranch_execz .LBB6_4
; %bb.3:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_cvt_f16_f32_e32 v0, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_pack_b32_f16 v0, v0, 0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_store_dword v[2:3], v0, off
.LBB6_4:                                ; %_Z5quantILi1EEvPKfP1A.exit
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel quant1
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 272
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_kernarg_preload_length  0
		.amdhsa_user_sgpr_kernarg_preload_offset  0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 9
		.amdhsa_next_free_sgpr 8
		.amdhsa_accum_offset 12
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
	.text
.Lfunc_end6:
	.size	quant1, .Lfunc_end6-quant1
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 712
; NumSgprs: 12
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 12
; NumVGPRsForWavesPerEU: 9
; AccumOffset: 12
; Occupancy: 8
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.protected	unpack                  ; -- Begin function unpack
	.globl	unpack
	.p2align	8
	.type	unpack,@function
unpack:                                 ; @unpack
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dword s2, s[4:5], 0x14
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_load_dwordx2 s[0:1], s[4:5], 0x0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v8, 0x3020100
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s3, 0xc080604
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s4, 0xf4f8fafc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_and_b32 s2, s2, 0xffff
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mul_i32 s6, s6, s2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_u32_e32 v1, s6, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshl_or_b32 v6, v1, 16, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v7, 1, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v0, 0x7070707, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v2, 0x4040404, v7
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v10, 0xfdfeff00
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_or_b32_e32 v2, 0x3020100, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v9, s3, v8, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v11, s4, v10, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v0, v11, v9, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_lo_u32 v2, v1, 6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v3, 0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v1, 4, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshrrev_b32_e32 v6, 5, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b64 v[4:5], 2, v[2:3]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v1, 0x7070707, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_and_b32_e32 v13, 0x4040404, v6
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v12, s1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v4, vcc, s0, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_or_b32_e32 v13, 0x3020100, v13
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v14, s3, v8, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v10, s4, v10, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v5, vcc, v12, v5, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v1, v10, v14, v13
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_store_dwordx2 v[4:5], v[0:1], off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_u32_e32 v4, 2, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v5, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b64 v[4:5], 2, v[4:5]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s2, 0x4040404
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v0, s2, v7, v8
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v4, vcc, s0, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v0, v11, v9, v0
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v5, vcc, v12, v5, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_store_dword v[4:5], v0, off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_u32_e32 v4, 3, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v5, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b64 v[4:5], 2, v[4:5]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v4, vcc, s0, v4
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_u32_e32 v2, 4, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v5, vcc, v12, v5, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_lshlrev_b64 v[2:3], 2, v[2:3]
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	;;#ASMSTART
	v_bfi_b32 v1, s2, v6, v8
	;;#ASMEND
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_add_co_u32_e32 v2, vcc, s0, v2
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_perm_b32 v1, v10, v14, v1
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_addc_co_u32_e32 v3, vcc, v12, v3, vcc
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_store_dword v[4:5], v1, off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	global_store_dwordx2 v[2:3], v[0:1], off
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel unpack
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 264
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_kernarg_preload_length  0
		.amdhsa_user_sgpr_kernarg_preload_offset  0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 15
		.amdhsa_next_free_sgpr 7
		.amdhsa_accum_offset 16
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
	.text
.Lfunc_end7:
	.size	unpack, .Lfunc_end7-unpack
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 576
; NumSgprs: 11
; NumVgprs: 15
; NumAgprs: 0
; TotalNumVgprs: 15
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 11
; NumVGPRsForWavesPerEU: 15
; AccumOffset: 16
; Occupancy: 8
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 3
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.p2alignl 6, 3212836864
	.fill 256, 4, 3212836864
	.type	__hip_cuid_a774ff55a58db842,@object ; @__hip_cuid_a774ff55a58db842
	.section	.bss,"aw",@nobits
	.globl	__hip_cuid_a774ff55a58db842
__hip_cuid_a774ff55a58db842:
	.byte	0                               ; 0x0
	.size	__hip_cuid_a774ff55a58db842, 1

	.ident	"AMD clang version 18.0.0git (https://github.com/RadeonOpenCompute/llvm-project roc-6.2.0 24292 26466ce804ac523b398608f17388eb6d605a3f09)"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.addrsig_sym __hip_cuid_a774ff55a58db842
	.amdgpu_metadata
---
amdhsa.kernels:
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         28
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         36
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         38
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         40
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         42
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         44
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         46
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         64
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         88
        .size:           2
        .value_kind:     hidden_grid_dims
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 280
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 512
    .name:           mx0
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         mx0.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     41
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         28
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         36
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         38
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         40
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         42
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         44
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         46
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         64
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         88
        .size:           2
        .value_kind:     hidden_grid_dims
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 280
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 512
    .name:           mx1
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         mx1.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     38
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         28
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         36
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         38
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         40
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         42
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         44
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         46
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         64
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         88
        .size:           2
        .value_kind:     hidden_grid_dims
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 280
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 512
    .name:           mx2
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         mx2.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     36
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         28
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         36
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         38
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         40
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         42
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         44
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         46
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         64
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         88
        .size:           2
        .value_kind:     hidden_grid_dims
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 280
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 512
    .name:           vec0
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         vec0.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     16
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         28
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         36
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         38
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         40
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         42
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         44
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         46
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         64
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         88
        .size:           2
        .value_kind:     hidden_grid_dims
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 280
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           pair0
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         pair0.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     18
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .offset:         16
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         20
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         24
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         28
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         30
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         32
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         34
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         36
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         38
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         56
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         64
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         80
        .size:           2
        .value_kind:     hidden_grid_dims
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 272
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           quant0
    .private_segment_fixed_size: 0
    .sgpr_count:     12
    .sgpr_spill_count: 0
    .symbol:         quant0.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .offset:         16
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         20
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         24
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         28
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         30
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         32
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         34
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         36
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         38
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         56
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         64
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         80
        .size:           2
        .value_kind:     hidden_grid_dims
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 272
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           quant1
    .private_segment_fixed_size: 0
    .sgpr_count:     12
    .sgpr_spill_count: 0
    .symbol:         quant1.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .offset:         8
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         12
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         16
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         20
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         22
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         24
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         26
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         28
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         30
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         48
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         56
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         64
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         72
        .size:           2
        .value_kind:     hidden_grid_dims
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 264
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           unpack
    .private_segment_fixed_size: 0
    .sgpr_count:     11
    .sgpr_spill_count: 0
    .symbol:         unpack.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     15
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa--gfx90a
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
