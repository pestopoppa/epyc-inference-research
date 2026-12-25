	.text
	.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
	.protected	A0                      ; -- Begin function A0
	.globl	A0
	.p2align	8
	.type	A0,@function
A0:                                     ; @A0
; %bb.0:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_lshl_add_u32 v2, s6, 8, v0
	v_ashrrev_i32_e32 v3, 31, v2
	v_lshlrev_b64 v[0:1], 2, v[2:3]
	s_load_dword s0, s[4:5], 0x20
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v3, s11
	v_add_co_u32_e32 v4, vcc, s10, v0
	v_addc_co_u32_e32 v5, vcc, v3, v1, vcc
	v_add_co_u32_e32 v8, vcc, 0x40000, v4
	v_addc_co_u32_e32 v9, vcc, 0, v5, vcc
	global_load_dword v6, v[4:5], off
	global_load_dword v7, v[8:9], off
	v_lshlrev_b32_e32 v2, 2, v2
	v_ashrrev_i32_e32 v3, 31, v2
	v_lshlrev_b64 v[2:3], 2, v[2:3]
	v_mov_b32_e32 v4, s9
	v_add_co_u32_e32 v2, vcc, s8, v2
	s_cmp_eq_u32 s0, 1
	v_addc_co_u32_e32 v3, vcc, v4, v3, vcc
	s_cbranch_scc1 .LBB0_4
; %bb.1:                                ; %.preheader.i.i.preheader
	s_mov_b32 s0, -4
	v_mov_b32_e32 v8, 0
	s_mov_b32 s1, 0xf6eaddcf
	v_mov_b32_e32 v9, 0xbfad9881
	s_mov_b32 s2, 0x71594535
	v_mov_b32_e32 v10, 0x26190d01
	v_pk_mov_b32 v[4:5], v[2:3], v[2:3] op_sel:[0,1]
.LBB0_2:                                ; %.preheader.i.i
                                        ; =>This Inner Loop Header: Depth=1
	global_load_dwordx4 v[12:15], v[4:5], off
	s_add_i32 s0, s0, 4
	v_add_co_u32_e32 v4, vcc, 0x100000, v4
	v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
	s_cmp_lt_u32 s0, 60
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v16, 1, v12
	v_and_b32_e32 v11, 0x7070707, v12
	v_lshrrev_b32_e32 v17, 4, v12
	v_lshrrev_b32_e32 v12, 5, v12
	v_and_b32_e32 v16, 0x4040404, v16
	v_lshrrev_b32_e32 v19, 1, v13
	v_perm_b32 v27, s1, v9, v11
	v_perm_b32 v11, s2, v10, v11
	v_and_b32_e32 v17, 0x7070707, v17
	v_and_b32_e32 v12, 0x4040404, v12
	v_or_b32_e32 v16, 0x3020100, v16
	v_and_b32_e32 v18, 0x7070707, v13
	v_lshrrev_b32_e32 v20, 4, v13
	v_lshrrev_b32_e32 v13, 5, v13
	v_and_b32_e32 v19, 0x4040404, v19
	v_perm_b32 v31, s1, v9, v17
	v_perm_b32 v17, s2, v10, v17
	v_or_b32_e32 v12, 0x3020100, v12
	v_perm_b32 v11, v11, v27, v16
	v_lshrrev_b32_e32 v22, 1, v14
	v_perm_b32 v28, s1, v9, v18
	v_perm_b32 v18, s2, v10, v18
	v_and_b32_e32 v20, 0x7070707, v20
	v_and_b32_e32 v13, 0x4040404, v13
	v_or_b32_e32 v19, 0x3020100, v19
	v_perm_b32 v12, v17, v31, v12
	v_dot4c_i32_i8_e32 v8, v11, v6
	v_and_b32_e32 v21, 0x7070707, v14
	v_lshrrev_b32_e32 v23, 4, v14
	v_lshrrev_b32_e32 v14, 5, v14
	v_and_b32_e32 v22, 0x4040404, v22
	v_perm_b32 v32, s1, v9, v20
	v_perm_b32 v20, s2, v10, v20
	v_or_b32_e32 v13, 0x3020100, v13
	v_perm_b32 v16, v18, v28, v19
	v_dot4c_i32_i8_e32 v8, v12, v7
	v_lshrrev_b32_e32 v25, 1, v15
	v_perm_b32 v29, s1, v9, v21
	v_perm_b32 v21, s2, v10, v21
	v_and_b32_e32 v23, 0x7070707, v23
	v_and_b32_e32 v14, 0x4040404, v14
	v_or_b32_e32 v22, 0x3020100, v22
	v_perm_b32 v13, v20, v32, v13
	v_dot4c_i32_i8_e32 v8, v16, v6
	v_and_b32_e32 v24, 0x7070707, v15
	v_lshrrev_b32_e32 v26, 4, v15
	v_lshrrev_b32_e32 v15, 5, v15
	v_and_b32_e32 v25, 0x4040404, v25
	v_perm_b32 v33, s1, v9, v23
	v_perm_b32 v23, s2, v10, v23
	v_or_b32_e32 v14, 0x3020100, v14
	v_perm_b32 v17, v21, v29, v22
	v_dot4c_i32_i8_e32 v8, v13, v7
	v_perm_b32 v30, s1, v9, v24
	v_perm_b32 v24, s2, v10, v24
	v_and_b32_e32 v26, 0x7070707, v26
	v_and_b32_e32 v15, 0x4040404, v15
	v_or_b32_e32 v25, 0x3020100, v25
	v_perm_b32 v14, v23, v33, v14
	v_dot4c_i32_i8_e32 v8, v17, v6
	v_perm_b32 v34, s1, v9, v26
	v_perm_b32 v26, s2, v10, v26
	v_or_b32_e32 v15, 0x3020100, v15
	v_perm_b32 v18, v24, v30, v25
	v_dot4c_i32_i8_e32 v8, v14, v7
	v_perm_b32 v15, v26, v34, v15
	v_dot4c_i32_i8_e32 v8, v18, v6
	v_dot4c_i32_i8_e32 v8, v15, v7
	s_cbranch_scc1 .LBB0_2
; %bb.3:                                ; %Flow
	s_branch .LBB0_6
.LBB0_4:
                                        ; implicit-def: $vgpr8
	s_cbranch_execz .LBB0_6
; %bb.5:
	global_load_dword v2, v[2:3], off
	s_mov_b32 s0, 0xf6eaddcf
	v_mov_b32_e32 v3, 0xbfad9881
	s_mov_b32 s1, 0x71594535
	v_mov_b32_e32 v4, 0x26190d01
	v_mov_b32_e32 v8, 0
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v9, 1, v2
	v_and_b32_e32 v5, 0x7070707, v2
	v_lshrrev_b32_e32 v10, 4, v2
	v_lshrrev_b32_e32 v2, 5, v2
	v_and_b32_e32 v9, 0x4040404, v9
	v_perm_b32 v11, s0, v3, v5
	v_perm_b32 v5, s1, v4, v5
	v_and_b32_e32 v10, 0x7070707, v10
	v_and_b32_e32 v2, 0x4040404, v2
	v_or_b32_e32 v9, 0x3020100, v9
	v_perm_b32 v3, s0, v3, v10
	v_perm_b32 v4, s1, v4, v10
	v_or_b32_e32 v2, 0x3020100, v2
	v_perm_b32 v5, v5, v11, v9
	v_dot4c_i32_i8_e32 v8, v5, v6
	v_perm_b32 v2, v4, v3, v2
	v_dot4c_i32_i8_e32 v8, v2, v7
.LBB0_6:                                ; %_Z3iq4ILi0EEvPKjS1_PKfPfii.exit
	v_mov_b32_e32 v3, s13
	v_add_co_u32_e32 v2, vcc, s12, v0
	v_addc_co_u32_e32 v3, vcc, v3, v1, vcc
	global_load_dword v2, v[2:3], off
	v_cvt_f32_i32_e32 v3, v8
	v_mov_b32_e32 v4, s15
	v_add_co_u32_e32 v0, vcc, s14, v0
	v_addc_co_u32_e32 v1, vcc, v4, v1, vcc
	s_waitcnt vmcnt(0)
	v_mul_f32_e32 v2, v2, v3
	global_store_dword v[0:1], v2, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel A0
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 36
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
		.amdhsa_next_free_vgpr 35
		.amdhsa_next_free_sgpr 16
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
.Lfunc_end0:
	.size	A0, .Lfunc_end0-A0
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 892
; NumSgprs: 20
; NumVgprs: 35
; NumAgprs: 0
; TotalNumVgprs: 35
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 2
; VGPRBlocks: 4
; NumSGPRsForWavesPerEU: 20
; NumVGPRsForWavesPerEU: 35
; AccumOffset: 36
; Occupancy: 8
; WaveLimiterHint : 1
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
	.protected	A1                      ; -- Begin function A1
	.globl	A1
	.p2align	8
	.type	A1,@function
A1:                                     ; @A1
; %bb.0:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_lshl_add_u32 v2, s6, 8, v0
	v_ashrrev_i32_e32 v3, 31, v2
	v_lshlrev_b64 v[0:1], 2, v[2:3]
	s_load_dword s0, s[4:5], 0x20
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v3, s11
	v_add_co_u32_e32 v4, vcc, s10, v0
	v_addc_co_u32_e32 v5, vcc, v3, v1, vcc
	v_add_co_u32_e32 v8, vcc, 0x40000, v4
	v_addc_co_u32_e32 v9, vcc, 0, v5, vcc
	global_load_dword v7, v[4:5], off
	global_load_dword v6, v[8:9], off
	v_lshlrev_b32_e32 v2, 2, v2
	v_ashrrev_i32_e32 v3, 31, v2
	v_lshlrev_b64 v[2:3], 2, v[2:3]
	v_mov_b32_e32 v4, s9
	v_add_co_u32_e32 v2, vcc, s8, v2
	s_cmp_eq_u32 s0, 1
	v_addc_co_u32_e32 v3, vcc, v4, v3, vcc
	s_cbranch_scc1 .LBB1_4
; %bb.1:                                ; %.preheader.i.i.preheader
	s_mov_b32 s0, -4
	v_mov_b32_e32 v8, 0
	s_mov_b32 s1, 0x4040404
	v_mov_b32_e32 v9, 0x3020100
	s_mov_b32 s2, 0xf6eaddcf
	v_mov_b32_e32 v10, 0xbfad9881
	s_mov_b32 s3, 0x71594535
	v_mov_b32_e32 v11, 0x26190d01
	v_pk_mov_b32 v[4:5], v[2:3], v[2:3] op_sel:[0,1]
.LBB1_2:                                ; %.preheader.i.i
                                        ; =>This Inner Loop Header: Depth=1
	global_load_dwordx4 v[12:15], v[4:5], off
	s_add_i32 s0, s0, 4
	v_add_co_u32_e32 v4, vcc, 0x100000, v4
	v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
	s_cmp_lt_u32 s0, 60
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v16, 0x7070707, v12
	v_lshrrev_b32_e32 v17, 1, v12
	v_lshrrev_b32_e32 v18, 4, v12
	v_lshrrev_b32_e32 v12, 5, v12
	;;#ASMSTART
	v_perm_b32 v28, s2, v10, v16
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v16, s3, v11, v16
	;;#ASMEND
	v_and_b32_e32 v19, 0x7070707, v13
	;;#ASMSTART
	v_and_or_b32 v17, v17, s1, v9
	;;#ASMEND
	v_and_b32_e32 v18, 0x7070707, v18
	;;#ASMSTART
	v_and_or_b32 v12, v12, s1, v9
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v16, v16, v28, v17
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v16, v7, v8
	;;#ASMEND
	v_lshrrev_b32_e32 v20, 1, v13
	v_lshrrev_b32_e32 v21, 4, v13
	v_lshrrev_b32_e32 v13, 5, v13
	;;#ASMSTART
	v_perm_b32 v29, s2, v10, v19
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v19, s3, v11, v19
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v17, s2, v10, v18
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v18, s3, v11, v18
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v12, v18, v17, v12
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v12, v6, v8
	;;#ASMEND
	v_and_b32_e32 v22, 0x7070707, v14
	;;#ASMSTART
	v_and_or_b32 v20, v20, s1, v9
	;;#ASMEND
	v_and_b32_e32 v21, 0x7070707, v21
	;;#ASMSTART
	v_and_or_b32 v13, v13, s1, v9
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v19, v19, v29, v20
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v19, v7, v8
	;;#ASMEND
	v_lshrrev_b32_e32 v23, 1, v14
	v_lshrrev_b32_e32 v24, 4, v14
	v_lshrrev_b32_e32 v14, 5, v14
	;;#ASMSTART
	v_perm_b32 v30, s2, v10, v22
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v22, s3, v11, v22
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v20, s2, v10, v21
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v21, s3, v11, v21
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v13, v21, v20, v13
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v13, v6, v8
	;;#ASMEND
	v_and_b32_e32 v25, 0x7070707, v15
	;;#ASMSTART
	v_and_or_b32 v23, v23, s1, v9
	;;#ASMEND
	v_and_b32_e32 v24, 0x7070707, v24
	;;#ASMSTART
	v_and_or_b32 v14, v14, s1, v9
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v22, v22, v30, v23
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v22, v7, v8
	;;#ASMEND
	v_lshrrev_b32_e32 v26, 1, v15
	v_lshrrev_b32_e32 v27, 4, v15
	v_lshrrev_b32_e32 v15, 5, v15
	;;#ASMSTART
	v_perm_b32 v31, s2, v10, v25
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v25, s3, v11, v25
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v23, s2, v10, v24
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v24, s3, v11, v24
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v14, v24, v23, v14
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v14, v6, v8
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v26, v26, s1, v9
	;;#ASMEND
	v_and_b32_e32 v27, 0x7070707, v27
	;;#ASMSTART
	v_and_or_b32 v15, v15, s1, v9
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v25, v25, v31, v26
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v25, v7, v8
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v26, s2, v10, v27
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v27, s3, v11, v27
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v15, v27, v26, v15
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v15, v6, v8
	;;#ASMEND
	s_cbranch_scc1 .LBB1_2
; %bb.3:                                ; %Flow
	s_branch .LBB1_6
.LBB1_4:
                                        ; implicit-def: $vgpr8
	s_cbranch_execz .LBB1_6
; %bb.5:
	global_load_dword v2, v[2:3], off
	v_mov_b32_e32 v3, 0x3020100
	s_mov_b32 s0, 0x4040404
	s_mov_b32 s1, 0xf6eaddcf
	v_mov_b32_e32 v4, 0xbfad9881
	s_mov_b32 s2, 0x71594535
	v_mov_b32_e32 v5, 0x26190d01
	v_mov_b32_e32 v8, 0
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v9, 0x7070707, v2
	v_lshrrev_b32_e32 v10, 1, v2
	v_lshrrev_b32_e32 v11, 4, v2
	v_lshrrev_b32_e32 v2, 5, v2
	;;#ASMSTART
	v_and_or_b32 v10, v10, s0, v3
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v12, s1, v4, v9
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v9, s2, v5, v9
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v2, v2, s0, v3
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v3, v9, v12, v10
	;;#ASMEND
	v_and_b32_e32 v11, 0x7070707, v11
	;;#ASMSTART
	v_perm_b32 v4, s1, v4, v11
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v5, s2, v5, v11
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v3, v3, v7, v8
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v2, v5, v4, v2
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v2, v6, v3
	;;#ASMEND
.LBB1_6:                                ; %_Z3iq4ILi1EEvPKjS1_PKfPfii.exit
	v_mov_b32_e32 v3, s13
	v_add_co_u32_e32 v2, vcc, s12, v0
	v_addc_co_u32_e32 v3, vcc, v3, v1, vcc
	global_load_dword v2, v[2:3], off
	v_cvt_f32_i32_e32 v3, v8
	v_mov_b32_e32 v4, s15
	v_add_co_u32_e32 v0, vcc, s14, v0
	v_addc_co_u32_e32 v1, vcc, v4, v1, vcc
	s_waitcnt vmcnt(0)
	v_mul_f32_e32 v2, v2, v3
	global_store_dword v[0:1], v2, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel A1
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 36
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
		.amdhsa_next_free_vgpr 32
		.amdhsa_next_free_sgpr 16
		.amdhsa_accum_offset 32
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
	.size	A1, .Lfunc_end1-A1
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 884
; NumSgprs: 20
; NumVgprs: 32
; NumAgprs: 0
; TotalNumVgprs: 32
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 2
; VGPRBlocks: 3
; NumSGPRsForWavesPerEU: 20
; NumVGPRsForWavesPerEU: 32
; AccumOffset: 32
; Occupancy: 8
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 7
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.protected	A2                      ; -- Begin function A2
	.globl	A2
	.p2align	8
	.type	A2,@function
A2:                                     ; @A2
; %bb.0:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_lshl_add_u32 v2, s6, 8, v0
	v_ashrrev_i32_e32 v3, 31, v2
	v_lshlrev_b64 v[0:1], 2, v[2:3]
	s_load_dword s0, s[4:5], 0x20
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v3, s11
	v_add_co_u32_e32 v4, vcc, s10, v0
	v_addc_co_u32_e32 v5, vcc, v3, v1, vcc
	v_add_co_u32_e32 v8, vcc, 0x40000, v4
	v_addc_co_u32_e32 v9, vcc, 0, v5, vcc
	global_load_dword v7, v[4:5], off
	global_load_dword v6, v[8:9], off
	v_lshlrev_b32_e32 v2, 2, v2
	v_ashrrev_i32_e32 v3, 31, v2
	v_lshlrev_b64 v[2:3], 2, v[2:3]
	v_mov_b32_e32 v4, s9
	v_add_co_u32_e32 v2, vcc, s8, v2
	s_cmp_eq_u32 s0, 1
	v_addc_co_u32_e32 v3, vcc, v4, v3, vcc
	s_cbranch_scc1 .LBB2_4
; %bb.1:                                ; %.preheader.i.i.preheader
	s_mov_b32 s0, -4
	v_mov_b32_e32 v8, 0
	s_mov_b32 s1, 0x4040404
	v_mov_b32_e32 v9, 0x3020100
	s_mov_b32 s2, 0xf6eaddcf
	v_mov_b32_e32 v10, 0xbfad9881
	s_mov_b32 s3, 0x71594535
	v_mov_b32_e32 v11, 0x26190d01
	v_pk_mov_b32 v[4:5], v[2:3], v[2:3] op_sel:[0,1]
.LBB2_2:                                ; %.preheader.i.i
                                        ; =>This Inner Loop Header: Depth=1
	global_load_dwordx4 v[12:15], v[4:5], off
	s_add_i32 s0, s0, 4
	v_add_co_u32_e32 v4, vcc, 0x100000, v4
	v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
	s_cmp_lt_u32 s0, 60
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v16, 0x7070707, v12
	v_lshrrev_b32_e32 v17, 1, v12
	v_lshrrev_b32_e32 v18, 4, v12
	v_lshrrev_b32_e32 v12, 5, v12
	;;#ASMSTART
	v_perm_b32 v28, s2, v10, v16
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v16, s3, v11, v16
	;;#ASMEND
	v_and_b32_e32 v19, 0x7070707, v13
	;;#ASMSTART
	v_bfi_b32 v17, s1, v17, v9
	;;#ASMEND
	v_and_b32_e32 v18, 0x7070707, v18
	;;#ASMSTART
	v_bfi_b32 v12, s1, v12, v9
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v16, v16, v28, v17
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v16, v7, v8
	;;#ASMEND
	v_lshrrev_b32_e32 v20, 1, v13
	v_lshrrev_b32_e32 v21, 4, v13
	v_lshrrev_b32_e32 v13, 5, v13
	;;#ASMSTART
	v_perm_b32 v29, s2, v10, v19
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v19, s3, v11, v19
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v17, s2, v10, v18
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v18, s3, v11, v18
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v12, v18, v17, v12
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v12, v6, v8
	;;#ASMEND
	v_and_b32_e32 v22, 0x7070707, v14
	;;#ASMSTART
	v_bfi_b32 v20, s1, v20, v9
	;;#ASMEND
	v_and_b32_e32 v21, 0x7070707, v21
	;;#ASMSTART
	v_bfi_b32 v13, s1, v13, v9
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v19, v19, v29, v20
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v19, v7, v8
	;;#ASMEND
	v_lshrrev_b32_e32 v23, 1, v14
	v_lshrrev_b32_e32 v24, 4, v14
	v_lshrrev_b32_e32 v14, 5, v14
	;;#ASMSTART
	v_perm_b32 v30, s2, v10, v22
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v22, s3, v11, v22
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v20, s2, v10, v21
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v21, s3, v11, v21
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v13, v21, v20, v13
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v13, v6, v8
	;;#ASMEND
	v_and_b32_e32 v25, 0x7070707, v15
	;;#ASMSTART
	v_bfi_b32 v23, s1, v23, v9
	;;#ASMEND
	v_and_b32_e32 v24, 0x7070707, v24
	;;#ASMSTART
	v_bfi_b32 v14, s1, v14, v9
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v22, v22, v30, v23
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v22, v7, v8
	;;#ASMEND
	v_lshrrev_b32_e32 v26, 1, v15
	v_lshrrev_b32_e32 v27, 4, v15
	v_lshrrev_b32_e32 v15, 5, v15
	;;#ASMSTART
	v_perm_b32 v31, s2, v10, v25
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v25, s3, v11, v25
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v23, s2, v10, v24
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v24, s3, v11, v24
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v14, v24, v23, v14
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v14, v6, v8
	;;#ASMEND
	;;#ASMSTART
	v_bfi_b32 v26, s1, v26, v9
	;;#ASMEND
	v_and_b32_e32 v27, 0x7070707, v27
	;;#ASMSTART
	v_bfi_b32 v15, s1, v15, v9
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v25, v25, v31, v26
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v25, v7, v8
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v26, s2, v10, v27
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v27, s3, v11, v27
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v15, v27, v26, v15
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v15, v6, v8
	;;#ASMEND
	s_cbranch_scc1 .LBB2_2
; %bb.3:                                ; %Flow
	s_branch .LBB2_6
.LBB2_4:
                                        ; implicit-def: $vgpr8
	s_cbranch_execz .LBB2_6
; %bb.5:
	global_load_dword v2, v[2:3], off
	v_mov_b32_e32 v3, 0x3020100
	s_mov_b32 s0, 0x4040404
	s_mov_b32 s1, 0xf6eaddcf
	v_mov_b32_e32 v4, 0xbfad9881
	s_mov_b32 s2, 0x71594535
	v_mov_b32_e32 v5, 0x26190d01
	v_mov_b32_e32 v8, 0
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v9, 0x7070707, v2
	v_lshrrev_b32_e32 v10, 1, v2
	v_lshrrev_b32_e32 v11, 4, v2
	v_lshrrev_b32_e32 v2, 5, v2
	;;#ASMSTART
	v_bfi_b32 v10, s0, v10, v3
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v12, s1, v4, v9
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v9, s2, v5, v9
	;;#ASMEND
	;;#ASMSTART
	v_bfi_b32 v2, s0, v2, v3
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v3, v9, v12, v10
	;;#ASMEND
	v_and_b32_e32 v11, 0x7070707, v11
	;;#ASMSTART
	v_perm_b32 v4, s1, v4, v11
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v5, s2, v5, v11
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v3, v3, v7, v8
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v2, v5, v4, v2
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v2, v6, v3
	;;#ASMEND
.LBB2_6:                                ; %_Z3iq4ILi2EEvPKjS1_PKfPfii.exit
	v_mov_b32_e32 v3, s13
	v_add_co_u32_e32 v2, vcc, s12, v0
	v_addc_co_u32_e32 v3, vcc, v3, v1, vcc
	global_load_dword v2, v[2:3], off
	v_cvt_f32_i32_e32 v3, v8
	v_mov_b32_e32 v4, s15
	v_add_co_u32_e32 v0, vcc, s14, v0
	v_addc_co_u32_e32 v1, vcc, v4, v1, vcc
	s_waitcnt vmcnt(0)
	v_mul_f32_e32 v2, v2, v3
	global_store_dword v[0:1], v2, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel A2
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 36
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
		.amdhsa_next_free_vgpr 32
		.amdhsa_next_free_sgpr 16
		.amdhsa_accum_offset 32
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
	.size	A2, .Lfunc_end2-A2
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 884
; NumSgprs: 20
; NumVgprs: 32
; NumAgprs: 0
; TotalNumVgprs: 32
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 2
; VGPRBlocks: 3
; NumSGPRsForWavesPerEU: 20
; NumVGPRsForWavesPerEU: 32
; AccumOffset: 32
; Occupancy: 8
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 7
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.protected	A3                      ; -- Begin function A3
	.globl	A3
	.p2align	8
	.type	A3,@function
A3:                                     ; @A3
; %bb.0:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_lshl_add_u32 v2, s6, 8, v0
	v_ashrrev_i32_e32 v3, 31, v2
	v_lshlrev_b64 v[0:1], 2, v[2:3]
	s_load_dword s0, s[4:5], 0x20
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v3, s11
	v_add_co_u32_e32 v4, vcc, s10, v0
	v_addc_co_u32_e32 v5, vcc, v3, v1, vcc
	v_add_co_u32_e32 v8, vcc, 0x40000, v4
	v_addc_co_u32_e32 v9, vcc, 0, v5, vcc
	global_load_dword v7, v[4:5], off
	global_load_dword v6, v[8:9], off
	v_lshlrev_b32_e32 v2, 2, v2
	v_ashrrev_i32_e32 v3, 31, v2
	v_lshlrev_b64 v[2:3], 2, v[2:3]
	v_mov_b32_e32 v4, s9
	v_add_co_u32_e32 v2, vcc, s8, v2
	s_cmp_eq_u32 s0, 1
	v_addc_co_u32_e32 v3, vcc, v4, v3, vcc
	s_cbranch_scc1 .LBB3_4
; %bb.1:                                ; %.preheader.i.i.preheader
	s_mov_b32 s0, -4
	v_mov_b32_e32 v8, 0
	s_mov_b32 s1, 0x4040404
	v_mov_b32_e32 v10, 0x3020100
	s_mov_b32 s2, 0xf6eaddcf
	v_mov_b32_e32 v11, 0xbfad9881
	s_mov_b32 s3, 0x71594535
	v_mov_b32_e32 v12, 0x26190d01
	v_pk_mov_b32 v[4:5], v[2:3], v[2:3] op_sel:[0,1]
	v_mov_b32_e32 v9, 0
.LBB3_2:                                ; %.preheader.i.i
                                        ; =>This Inner Loop Header: Depth=1
	global_load_dwordx4 v[14:17], v[4:5], off
	s_add_i32 s0, s0, 4
	v_add_co_u32_e32 v4, vcc, 0x100000, v4
	v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
	s_cmp_lt_u32 s0, 60
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v13, 0x7070707, v14
	v_lshrrev_b32_e32 v18, 1, v14
	v_lshrrev_b32_e32 v19, 4, v14
	;;#ASMSTART
	v_perm_b32 v29, s2, v11, v13
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v13, s3, v12, v13
	;;#ASMEND
	v_lshrrev_b32_e32 v14, 5, v14
	v_and_b32_e32 v20, 0x7070707, v15
	v_lshrrev_b32_e32 v21, 1, v15
	v_lshrrev_b32_e32 v22, 4, v15
	;;#ASMSTART
	v_bfi_b32 v18, s1, v18, v10
	;;#ASMEND
	v_and_b32_e32 v19, 0x7070707, v19
	;;#ASMSTART
	v_perm_b32 v13, v13, v29, v18
	;;#ASMEND
	v_lshrrev_b32_e32 v15, 5, v15
	v_and_b32_e32 v23, 0x7070707, v16
	v_lshrrev_b32_e32 v24, 1, v16
	v_lshrrev_b32_e32 v25, 4, v16
	;;#ASMSTART
	v_bfi_b32 v14, s1, v14, v10
	;;#ASMEND
	;;#ASMSTART
	v_bfi_b32 v21, s1, v21, v10
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v30, s2, v11, v20
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v20, s3, v12, v20
	;;#ASMEND
	v_and_b32_e32 v22, 0x7070707, v22
	;;#ASMSTART
	v_perm_b32 v18, s2, v11, v19
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v19, s3, v12, v19
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v9, v13, v7, v9
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v13, v19, v18, v14
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v13, v6, v8
	;;#ASMEND
	v_lshrrev_b32_e32 v16, 5, v16
	v_and_b32_e32 v26, 0x7070707, v17
	v_lshrrev_b32_e32 v27, 1, v17
	v_lshrrev_b32_e32 v28, 4, v17
	;;#ASMSTART
	v_bfi_b32 v15, s1, v15, v10
	;;#ASMEND
	;;#ASMSTART
	v_bfi_b32 v24, s1, v24, v10
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v31, s2, v11, v23
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v23, s3, v12, v23
	;;#ASMEND
	v_and_b32_e32 v25, 0x7070707, v25
	;;#ASMSTART
	v_perm_b32 v20, v20, v30, v21
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v21, s2, v11, v22
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v22, s3, v12, v22
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v14, v22, v21, v15
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v9, v20, v7, v9
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v14, v6, v8
	;;#ASMEND
	v_lshrrev_b32_e32 v17, 5, v17
	;;#ASMSTART
	v_bfi_b32 v16, s1, v16, v10
	;;#ASMEND
	;;#ASMSTART
	v_bfi_b32 v27, s1, v27, v10
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v32, s2, v11, v26
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v26, s3, v12, v26
	;;#ASMEND
	v_and_b32_e32 v28, 0x7070707, v28
	;;#ASMSTART
	v_perm_b32 v23, v23, v31, v24
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v24, s2, v11, v25
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v25, s3, v12, v25
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v15, v25, v24, v16
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v9, v23, v7, v9
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v15, v6, v8
	;;#ASMEND
	;;#ASMSTART
	v_bfi_b32 v17, s1, v17, v10
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v26, v26, v32, v27
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v27, s2, v11, v28
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v28, s3, v12, v28
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v16, v28, v27, v17
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v9, v26, v7, v9
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v16, v6, v8
	;;#ASMEND
	s_cbranch_scc1 .LBB3_2
; %bb.3:                                ; %Flow
	s_branch .LBB3_6
.LBB3_4:
                                        ; implicit-def: $vgpr9
                                        ; implicit-def: $vgpr8
	s_cbranch_execz .LBB3_6
; %bb.5:
	global_load_dword v2, v[2:3], off
	s_mov_b32 s0, 0x4040404
	v_mov_b32_e32 v3, 0x3020100
	s_mov_b32 s1, 0xf6eaddcf
	v_mov_b32_e32 v4, 0xbfad9881
	s_mov_b32 s2, 0x71594535
	v_mov_b32_e32 v5, 0x26190d01
	v_mov_b32_e32 v8, 0
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v9, 0x7070707, v2
	v_lshrrev_b32_e32 v10, 1, v2
	v_lshrrev_b32_e32 v11, 4, v2
	v_lshrrev_b32_e32 v2, 5, v2
	;;#ASMSTART
	v_perm_b32 v12, s1, v4, v9
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v9, s2, v5, v9
	;;#ASMEND
	;;#ASMSTART
	v_bfi_b32 v2, s0, v2, v3
	;;#ASMEND
	;;#ASMSTART
	v_bfi_b32 v10, s0, v10, v3
	;;#ASMEND
	v_and_b32_e32 v11, 0x7070707, v11
	;;#ASMSTART
	v_perm_b32 v3, v9, v12, v10
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v4, s1, v4, v11
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v5, s2, v5, v11
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v9, v3, v7, v8
	;;#ASMEND
	;;#ASMSTART
	v_perm_b32 v2, v5, v4, v2
	;;#ASMEND
	;;#ASMSTART
	v_dot4_i32_i8 v8, v2, v6, v8
	;;#ASMEND
.LBB3_6:                                ; %_Z3iq4ILi3EEvPKjS1_PKfPfii.exit
	v_mov_b32_e32 v3, s13
	v_add_co_u32_e32 v2, vcc, s12, v0
	v_addc_co_u32_e32 v3, vcc, v3, v1, vcc
	global_load_dword v2, v[2:3], off
	v_add_u32_e32 v3, v9, v8
	v_cvt_f32_i32_e32 v3, v3
	v_mov_b32_e32 v4, s15
	v_add_co_u32_e32 v0, vcc, s14, v0
	v_addc_co_u32_e32 v1, vcc, v4, v1, vcc
	s_waitcnt vmcnt(0)
	v_mul_f32_e32 v2, v2, v3
	global_store_dword v[0:1], v2, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel A3
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 36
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
		.amdhsa_next_free_vgpr 33
		.amdhsa_next_free_sgpr 16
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
.Lfunc_end3:
	.size	A3, .Lfunc_end3-A3
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 892
; NumSgprs: 20
; NumVgprs: 33
; NumAgprs: 0
; TotalNumVgprs: 33
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 2
; VGPRBlocks: 4
; NumSGPRsForWavesPerEU: 20
; NumVGPRsForWavesPerEU: 33
; AccumOffset: 36
; Occupancy: 8
; WaveLimiterHint : 1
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
	.protected	B0                      ; -- Begin function B0
	.globl	B0
	.p2align	8
	.type	B0,@function
B0:                                     ; @B0
; %bb.0:
	s_load_dwordx4 s[0:3], s[4:5], 0x10
	v_lshl_add_u32 v0, s6, 8, v0
	v_ashrrev_i32_e32 v1, 31, v0
	v_lshlrev_b64 v[4:5], 2, v[0:1]
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v1, s1
	v_add_co_u32_e32 v2, vcc, s0, v4
	v_addc_co_u32_e32 v3, vcc, v1, v5, vcc
	global_load_dword v6, v[2:3], off
	s_load_dword s6, s[4:5], 0x20
	s_load_dwordx2 s[0:1], s[4:5], 0x0
	v_ashrrev_i32_e32 v1, 31, v0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	s_waitcnt lgkmcnt(0)
	s_cmp_eq_u32 s6, 1
	v_mov_b32_e32 v2, s1
	v_add_co_u32_e32 v14, vcc, s0, v0
	v_addc_co_u32_e32 v15, vcc, v2, v1, vcc
	s_cbranch_scc1 .LBB4_4
; %bb.1:                                ; %.preheader.i.i.preheader
	v_mov_b32_e32 v18, 0
	s_waitcnt vmcnt(0)
	v_mov_b32_e32 v7, v6
	s_mov_b32 s1, -4
	s_mov_b32 s0, 0xc1000000
	v_pk_mov_b32 v[16:17], v[14:15], v[14:15] op_sel:[0,1]
	v_mov_b32_e32 v19, 0
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v13, v18
	v_mov_b32_e32 v10, 0
	v_mov_b32_e32 v11, v18
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v9, v18
.LBB4_2:                                ; %.preheader.i.i
                                        ; =>This Inner Loop Header: Depth=1
	global_load_dwordx4 v[0:3], v[16:17], off
	s_add_i32 s1, s1, 4
	v_add_co_u32_e32 v16, vcc, 0x100000, v16
	v_addc_co_u32_e32 v17, vcc, 0, v17, vcc
	s_cmp_lt_u32 s1, 60
	s_waitcnt vmcnt(0)
	v_bfe_u32 v20, v0, 20, 4
	v_lshrrev_b32_e32 v21, 28, v0
	v_lshrrev_b32_e32 v22, 28, v1
	v_lshrrev_b32_e32 v23, 28, v2
	v_bfe_u32 v24, v1, 20, 4
	v_bfe_u32 v25, v2, 20, 4
	v_and_b32_e32 v26, 15, v0
	v_bfe_u32 v27, v0, 8, 4
	v_and_b32_e32 v28, 15, v1
	v_bfe_u32 v29, v1, 8, 4
	v_and_b32_e32 v30, 15, v2
	v_bfe_u32 v31, v2, 8, 4
	v_bfe_u32 v34, v0, 16, 4
	v_bfe_u32 v35, v0, 24, 4
	v_bfe_u32 v36, v1, 16, 4
	v_bfe_u32 v37, v1, 24, 4
	v_bfe_u32 v42, v0, 4, 4
	v_bfe_u32 v43, v0, 12, 4
	v_and_b32_e32 v32, 15, v3
	v_bfe_u32 v33, v3, 8, 4
	v_bfe_u32 v38, v2, 16, 4
	v_bfe_u32 v39, v2, 24, 4
	v_bfe_u32 v40, v3, 16, 4
	v_bfe_u32 v41, v3, 24, 4
	v_bfe_u32 v44, v1, 4, 4
	v_bfe_u32 v45, v1, 12, 4
	v_bfe_u32 v46, v2, 4, 4
	v_bfe_u32 v47, v2, 12, 4
	v_bfe_u32 v48, v3, 4, 4
	v_bfe_u32 v49, v3, 12, 4
	v_bfe_u32 v50, v3, 20, 4
	v_lshrrev_b32_e32 v51, 28, v3
	v_cvt_f32_ubyte0_e32 v52, v20
	v_cvt_f32_ubyte0_e32 v53, v21
	v_cvt_f32_ubyte0_e32 v1, v23
	v_cvt_f32_ubyte0_e32 v0, v22
	v_cvt_f32_ubyte0_e32 v3, v25
	v_cvt_f32_ubyte0_e32 v2, v24
	v_cvt_f32_ubyte0_e32 v20, v26
	v_cvt_f32_ubyte0_e32 v21, v27
	v_cvt_f32_ubyte0_e32 v22, v28
	v_cvt_f32_ubyte0_e32 v23, v29
	v_cvt_f32_ubyte0_e32 v24, v30
	v_cvt_f32_ubyte0_e32 v25, v31
	v_cvt_f32_ubyte0_e32 v29, v35
	v_cvt_f32_ubyte0_e32 v28, v34
	v_cvt_f32_ubyte0_e32 v31, v37
	v_cvt_f32_ubyte0_e32 v30, v36
	v_cvt_f32_ubyte0_e32 v37, v43
	v_cvt_f32_ubyte0_e32 v36, v42
	v_cvt_f32_ubyte0_e32 v26, v32
	v_cvt_f32_ubyte0_e32 v27, v33
	v_cvt_f32_ubyte0_e32 v33, v39
	v_cvt_f32_ubyte0_e32 v32, v38
	v_cvt_f32_ubyte0_e32 v35, v41
	v_cvt_f32_ubyte0_e32 v34, v40
	v_cvt_f32_ubyte0_e32 v39, v45
	v_cvt_f32_ubyte0_e32 v38, v44
	v_cvt_f32_ubyte0_e32 v41, v47
	v_cvt_f32_ubyte0_e32 v40, v46
	v_add_f32_e32 v46, 0xc1000000, v52
	v_add_f32_e32 v47, 0xc1000000, v53
	v_pk_add_f32 v[0:1], v[0:1], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[2:3], v[2:3], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[20:21], v[20:21], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[28:29], v[28:29], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[36:37], v[36:37], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[22:23], v[22:23], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[30:31], v[30:31], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[38:39], v[38:39], s[0:1] op_sel_hi:[1,0]
	v_fmac_f32_e32 v19, v6, v46
	v_fmac_f32_e32 v18, v6, v47
	v_pk_mul_f32 v[0:1], v[6:7], v[0:1]
	v_pk_mul_f32 v[2:3], v[6:7], v[2:3]
	v_pk_fma_f32 v[12:13], v[6:7], v[20:21], v[12:13]
	v_pk_fma_f32 v[10:11], v[6:7], v[28:29], v[10:11]
	v_pk_fma_f32 v[8:9], v[6:7], v[36:37], v[8:9]
	v_cvt_f32_ubyte0_e32 v43, v49
	v_cvt_f32_ubyte0_e32 v42, v48
	v_cvt_f32_ubyte0_e32 v44, v50
	v_cvt_f32_ubyte0_e32 v45, v51
	v_pk_add_f32 v[24:25], v[24:25], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[32:33], v[32:33], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[40:41], v[40:41], s[0:1] op_sel_hi:[1,0]
	v_add_f32_e32 v0, v18, v0
	v_add_f32_e32 v2, v19, v2
	v_pk_fma_f32 v[12:13], v[6:7], v[22:23], v[12:13]
	v_pk_fma_f32 v[10:11], v[6:7], v[30:31], v[10:11]
	v_pk_fma_f32 v[8:9], v[6:7], v[38:39], v[8:9]
	v_pk_add_f32 v[26:27], v[26:27], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[34:35], v[34:35], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[42:43], v[42:43], s[0:1] op_sel_hi:[1,0]
	v_add_f32_e32 v44, 0xc1000000, v44
	v_add_f32_e32 v45, 0xc1000000, v45
	v_add_f32_e32 v19, v2, v3
	v_add_f32_e32 v18, v0, v1
	v_pk_fma_f32 v[0:1], v[6:7], v[24:25], v[12:13]
	v_pk_fma_f32 v[2:3], v[6:7], v[32:33], v[10:11]
	v_pk_fma_f32 v[8:9], v[6:7], v[40:41], v[8:9]
	v_pk_fma_f32 v[12:13], v[6:7], v[26:27], v[0:1]
	v_pk_fma_f32 v[10:11], v[6:7], v[34:35], v[2:3]
	v_pk_fma_f32 v[8:9], v[6:7], v[42:43], v[8:9]
	v_fmac_f32_e32 v19, v6, v44
	v_fmac_f32_e32 v18, v6, v45
	s_cbranch_scc1 .LBB4_2
; %bb.3:                                ; %_Z12stream_wordsIZ3q40ILi0EEvPKjS2_PKfPfiiEUljE_EvS2_iiT_.exit.loopexit.i
	s_mov_b64 s[0:1], 0
	s_branch .LBB4_6
.LBB4_4:
	s_mov_b64 s[0:1], -1
                                        ; implicit-def: $vgpr18
                                        ; implicit-def: $vgpr19
                                        ; implicit-def: $vgpr9
                                        ; implicit-def: $vgpr11
                                        ; implicit-def: $vgpr13
	s_cbranch_execz .LBB4_6
; %bb.5:
	global_load_dword v0, v[14:15], off
	s_mov_b32 s0, 0xc1000000
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v1, 15, v0
	v_bfe_u32 v2, v0, 8, 4
	v_bfe_u32 v7, v0, 16, 4
	v_bfe_u32 v3, v0, 24, 4
	v_bfe_u32 v8, v0, 4, 4
	v_bfe_u32 v9, v0, 12, 4
	v_bfe_u32 v10, v0, 20, 4
	v_lshrrev_b32_e32 v11, 28, v0
	v_cvt_f32_ubyte0_e32 v0, v1
	v_cvt_f32_ubyte0_e32 v1, v2
	v_cvt_f32_ubyte0_e32 v3, v3
	v_cvt_f32_ubyte0_e32 v2, v7
	v_cvt_f32_ubyte0_e32 v9, v9
	v_cvt_f32_ubyte0_e32 v8, v8
	v_cvt_f32_ubyte0_e32 v7, v10
	v_cvt_f32_ubyte0_e32 v10, v11
	v_pk_add_f32 v[0:1], v[0:1], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[2:3], v[2:3], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[8:9], v[8:9], s[0:1] op_sel_hi:[1,0]
	v_add_f32_e32 v7, 0xc1000000, v7
	v_add_f32_e32 v14, 0xc1000000, v10
	v_pk_fma_f32 v[12:13], v[6:7], v[0:1], 0 op_sel_hi:[0,1,0]
	v_pk_fma_f32 v[10:11], v[6:7], v[2:3], 0 op_sel_hi:[0,1,0]
	v_pk_fma_f32 v[8:9], v[6:7], v[8:9], 0 op_sel_hi:[0,1,0]
	v_fma_f32 v19, v6, v7, 0
	v_fma_f32 v18, v6, v14, 0
.LBB4_6:                                ; %_Z3q40ILi0EEvPKjS1_PKfPfii.exit
	v_mov_b32_e32 v1, s3
	v_add_co_u32_e32 v0, vcc, s2, v4
	v_addc_co_u32_e32 v1, vcc, v1, v5, vcc
	v_add_co_u32_e32 v2, vcc, 0x40000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v13, off
	v_add_co_u32_e32 v2, vcc, 0x80000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v10, off
	v_add_co_u32_e32 v2, vcc, 0xc0000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v11, off
	v_add_co_u32_e32 v2, vcc, 0x100000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v8, off
	v_add_co_u32_e32 v2, vcc, 0x140000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v9, off
	v_add_co_u32_e32 v2, vcc, 0x180000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[0:1], v12, off
	v_add_co_u32_e32 v0, vcc, 0x1c0000, v0
	v_addc_co_u32_e32 v1, vcc, 0, v1, vcc
	global_store_dword v[2:3], v19, off
	global_store_dword v[0:1], v18, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel B0
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 36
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
		.amdhsa_next_free_vgpr 54
		.amdhsa_next_free_sgpr 7
		.amdhsa_accum_offset 56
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
	.size	B0, .Lfunc_end4-B0
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 1212
; NumSgprs: 11
; NumVgprs: 54
; NumAgprs: 0
; TotalNumVgprs: 54
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 6
; NumSGPRsForWavesPerEU: 11
; NumVGPRsForWavesPerEU: 54
; AccumOffset: 56
; Occupancy: 8
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 13
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.protected	B1                      ; -- Begin function B1
	.globl	B1
	.p2align	8
	.type	B1,@function
B1:                                     ; @B1
; %bb.0:
	s_load_dwordx4 s[0:3], s[4:5], 0x10
	v_lshl_add_u32 v0, s6, 8, v0
	v_ashrrev_i32_e32 v1, 31, v0
	v_lshlrev_b64 v[4:5], 2, v[0:1]
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v1, s1
	v_add_co_u32_e32 v2, vcc, s0, v4
	v_addc_co_u32_e32 v3, vcc, v1, v5, vcc
	global_load_dword v6, v[2:3], off
	s_load_dword s6, s[4:5], 0x20
	s_load_dwordx2 s[0:1], s[4:5], 0x0
	v_ashrrev_i32_e32 v1, 31, v0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	s_waitcnt lgkmcnt(0)
	s_cmp_eq_u32 s6, 1
	v_mov_b32_e32 v2, s1
	v_add_co_u32_e32 v16, vcc, s0, v0
	v_addc_co_u32_e32 v17, vcc, v2, v1, vcc
	s_cbranch_scc1 .LBB5_4
; %bb.1:                                ; %.preheader.i.i.preheader
	v_mov_b32_e32 v14, 0
	s_waitcnt vmcnt(0)
	v_mov_b32_e32 v7, v6
	s_mov_b32 s0, -4
	v_pk_mov_b32 v[18:19], v[16:17], v[16:17] op_sel:[0,1]
	v_mov_b32_e32 v15, v14
	v_mov_b32_e32 v12, v14
	v_mov_b32_e32 v13, v14
	v_mov_b32_e32 v10, v14
	v_mov_b32_e32 v11, v14
	v_mov_b32_e32 v8, v14
	v_mov_b32_e32 v9, v14
.LBB5_2:                                ; %.preheader.i.i
                                        ; =>This Inner Loop Header: Depth=1
	global_load_dwordx4 v[0:3], v[18:19], off
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	v_bfe_u32 v20, v0, 0, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v21, v0, 8, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v41, v3, 0, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v22, v0, 16, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v23, v0, 24, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v24, v0, 4, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v25, v0, 12, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v26, v0, 20, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v0, v0, 28, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v27, v1, 0, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v28, v1, 8, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v29, v1, 16, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v30, v1, 24, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v31, v1, 4, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v32, v1, 12, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v33, v1, 20, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v1, v1, 28, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v34, v2, 0, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v35, v2, 8, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v40, v2, 20, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v42, v3, 8, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v43, v3, 16, 4
	;;#ASMEND
	v_add_u32_e32 v20, -8, v20
	v_add_u32_e32 v21, -8, v21
	v_add_u32_e32 v41, -8, v41
	v_add_u32_e32 v48, -8, v22
	v_add_u32_e32 v49, -8, v23
	v_add_u32_e32 v50, -8, v24
	v_add_u32_e32 v51, -8, v25
	v_add_u32_e32 v54, -8, v26
	v_add_u32_e32 v55, -8, v0
	;;#ASMSTART
	v_bfe_u32 v36, v2, 16, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v37, v2, 24, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v38, v2, 4, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v39, v2, 12, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v2, v2, 28, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v44, v3, 24, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v45, v3, 4, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v46, v3, 12, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v47, v3, 20, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v3, v3, 28, 4
	;;#ASMEND
	v_add_u32_e32 v27, -8, v27
	v_add_u32_e32 v28, -8, v28
	v_add_u32_e32 v34, -8, v34
	v_add_u32_e32 v35, -8, v35
	v_add_u32_e32 v42, -8, v42
	v_add_u32_e32 v29, -8, v29
	v_add_u32_e32 v30, -8, v30
	v_add_u32_e32 v43, -8, v43
	v_add_u32_e32 v52, -8, v31
	v_add_u32_e32 v53, -8, v32
	v_add_u32_e32 v56, -8, v33
	v_add_u32_e32 v57, -8, v1
	v_add_u32_e32 v58, -8, v40
	v_cvt_f32_i32_e32 v1, v21
	v_cvt_f32_i32_e32 v0, v20
	v_cvt_f32_i32_e32 v22, v41
	v_cvt_f32_i32_e32 v25, v49
	v_cvt_f32_i32_e32 v24, v48
	v_cvt_f32_i32_e32 v33, v51
	v_cvt_f32_i32_e32 v32, v50
	v_cvt_f32_i32_e32 v41, v55
	v_cvt_f32_i32_e32 v40, v54
	v_add_u32_e32 v36, -8, v36
	v_add_u32_e32 v37, -8, v37
	v_add_u32_e32 v44, -8, v44
	v_add_u32_e32 v38, -8, v38
	v_add_u32_e32 v39, -8, v39
	v_add_u32_e32 v45, -8, v45
	v_add_u32_e32 v59, -8, v2
	v_add_u32_e32 v60, -8, v47
	v_add_u32_e32 v47, -8, v3
	v_cvt_f32_i32_e32 v3, v28
	v_cvt_f32_i32_e32 v2, v27
	v_cvt_f32_i32_e32 v21, v35
	v_cvt_f32_i32_e32 v20, v34
	v_cvt_f32_i32_e32 v23, v42
	v_cvt_f32_i32_e32 v27, v30
	v_cvt_f32_i32_e32 v26, v29
	v_cvt_f32_i32_e32 v30, v43
	v_cvt_f32_i32_e32 v35, v53
	v_cvt_f32_i32_e32 v34, v52
	v_cvt_f32_i32_e32 v43, v57
	v_cvt_f32_i32_e32 v42, v56
	v_add_u32_e32 v46, -8, v46
	v_cvt_f32_i32_e32 v29, v37
	v_cvt_f32_i32_e32 v28, v36
	v_cvt_f32_i32_e32 v31, v44
	v_cvt_f32_i32_e32 v37, v39
	v_cvt_f32_i32_e32 v36, v38
	v_cvt_f32_i32_e32 v38, v45
	v_cvt_f32_i32_e32 v45, v59
	v_cvt_f32_i32_e32 v44, v58
	v_cvt_f32_i32_e32 v39, v46
	v_cvt_f32_i32_e32 v47, v47
	v_cvt_f32_i32_e32 v46, v60
	v_pk_fma_f32 v[0:1], v[6:7], v[0:1], v[14:15]
	v_pk_fma_f32 v[12:13], v[6:7], v[24:25], v[12:13]
	v_pk_fma_f32 v[10:11], v[6:7], v[32:33], v[10:11]
	v_pk_fma_f32 v[8:9], v[6:7], v[40:41], v[8:9]
	v_pk_fma_f32 v[0:1], v[6:7], v[2:3], v[0:1]
	v_pk_fma_f32 v[2:3], v[6:7], v[26:27], v[12:13]
	v_pk_fma_f32 v[10:11], v[6:7], v[34:35], v[10:11]
	v_pk_fma_f32 v[8:9], v[6:7], v[42:43], v[8:9]
	s_add_i32 s0, s0, 4
	v_add_co_u32_e32 v18, vcc, 0x100000, v18
	v_pk_fma_f32 v[0:1], v[6:7], v[20:21], v[0:1]
	v_pk_fma_f32 v[2:3], v[6:7], v[28:29], v[2:3]
	v_pk_fma_f32 v[10:11], v[6:7], v[36:37], v[10:11]
	v_pk_fma_f32 v[8:9], v[6:7], v[44:45], v[8:9]
	v_addc_co_u32_e32 v19, vcc, 0, v19, vcc
	s_cmp_lt_u32 s0, 60
	v_pk_fma_f32 v[14:15], v[6:7], v[22:23], v[0:1]
	v_pk_fma_f32 v[12:13], v[6:7], v[30:31], v[2:3]
	v_pk_fma_f32 v[10:11], v[6:7], v[38:39], v[10:11]
	v_pk_fma_f32 v[8:9], v[6:7], v[46:47], v[8:9]
	s_cbranch_scc1 .LBB5_2
; %bb.3:                                ; %Flow
	s_mov_b64 s[0:1], 0
	s_branch .LBB5_6
.LBB5_4:
	s_mov_b64 s[0:1], -1
                                        ; implicit-def: $vgpr9
                                        ; implicit-def: $vgpr11
                                        ; implicit-def: $vgpr13
                                        ; implicit-def: $vgpr15
	s_cbranch_execz .LBB5_6
; %bb.5:
	global_load_dword v0, v[16:17], off
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	v_bfe_u32 v1, v0, 0, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v2, v0, 8, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v3, v0, 16, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v7, v0, 24, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v8, v0, 4, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v10, v0, 20, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v9, v0, 12, 4
	;;#ASMEND
	;;#ASMSTART
	v_bfe_u32 v0, v0, 28, 4
	;;#ASMEND
	v_add_u32_e32 v11, -8, v1
	v_add_u32_e32 v1, -8, v2
	v_add_u32_e32 v2, -8, v3
	v_add_u32_e32 v3, -8, v7
	v_add_u32_e32 v7, -8, v8
	v_add_u32_e32 v8, -8, v9
	v_add_u32_e32 v10, -8, v10
	v_add_u32_e32 v12, -8, v0
	v_cvt_f32_i32_e32 v1, v1
	v_cvt_f32_i32_e32 v0, v11
	v_cvt_f32_i32_e32 v3, v3
	v_cvt_f32_i32_e32 v2, v2
	v_cvt_f32_i32_e32 v9, v8
	v_cvt_f32_i32_e32 v8, v7
	v_cvt_f32_i32_e32 v17, v12
	v_cvt_f32_i32_e32 v16, v10
	v_pk_fma_f32 v[14:15], v[6:7], v[0:1], 0 op_sel_hi:[0,1,0]
	v_pk_fma_f32 v[12:13], v[6:7], v[2:3], 0 op_sel_hi:[0,1,0]
	v_pk_fma_f32 v[10:11], v[6:7], v[8:9], 0 op_sel_hi:[0,1,0]
	v_pk_fma_f32 v[8:9], v[6:7], v[16:17], 0 op_sel_hi:[0,1,0]
.LBB5_6:                                ; %_Z3q40ILi1EEvPKjS1_PKfPfii.exit
	v_mov_b32_e32 v1, s3
	v_add_co_u32_e32 v0, vcc, s2, v4
	v_addc_co_u32_e32 v1, vcc, v1, v5, vcc
	v_add_co_u32_e32 v2, vcc, 0x40000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v15, off
	v_add_co_u32_e32 v2, vcc, 0x80000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v12, off
	v_add_co_u32_e32 v2, vcc, 0xc0000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v13, off
	v_add_co_u32_e32 v2, vcc, 0x100000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v10, off
	v_add_co_u32_e32 v2, vcc, 0x140000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v11, off
	v_add_co_u32_e32 v2, vcc, 0x180000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[0:1], v14, off
	v_add_co_u32_e32 v0, vcc, 0x1c0000, v0
	v_addc_co_u32_e32 v1, vcc, 0, v1, vcc
	global_store_dword v[2:3], v8, off
	global_store_dword v[0:1], v9, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel B1
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 36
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
		.amdhsa_next_free_vgpr 61
		.amdhsa_next_free_sgpr 7
		.amdhsa_accum_offset 64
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
	.size	B1, .Lfunc_end5-B1
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 1188
; NumSgprs: 11
; NumVgprs: 61
; NumAgprs: 0
; TotalNumVgprs: 61
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 7
; NumSGPRsForWavesPerEU: 11
; NumVGPRsForWavesPerEU: 61
; AccumOffset: 64
; Occupancy: 8
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 15
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.protected	B2                      ; -- Begin function B2
	.globl	B2
	.p2align	8
	.type	B2,@function
B2:                                     ; @B2
; %bb.0:
	s_load_dwordx4 s[0:3], s[4:5], 0x10
	v_lshl_add_u32 v0, s6, 8, v0
	v_ashrrev_i32_e32 v1, 31, v0
	v_lshlrev_b64 v[4:5], 2, v[0:1]
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v1, s1
	v_add_co_u32_e32 v2, vcc, s0, v4
	v_addc_co_u32_e32 v3, vcc, v1, v5, vcc
	global_load_dword v6, v[2:3], off
	s_load_dword s6, s[4:5], 0x20
	s_load_dwordx2 s[0:1], s[4:5], 0x0
	v_ashrrev_i32_e32 v1, 31, v0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	s_waitcnt lgkmcnt(0)
	s_cmp_eq_u32 s6, 1
	v_mov_b32_e32 v2, s1
	v_add_co_u32_e32 v16, vcc, s0, v0
	v_addc_co_u32_e32 v17, vcc, v2, v1, vcc
	s_cbranch_scc1 .LBB6_4
; %bb.1:                                ; %.preheader.i.i.preheader
	v_mov_b32_e32 v14, 0
	s_waitcnt vmcnt(0)
	v_mov_b32_e32 v7, v6
	s_mov_b32 s0, -4
	v_pk_mov_b32 v[18:19], v[16:17], v[16:17] op_sel:[0,1]
	v_mov_b32_e32 v15, v14
	v_mov_b32_e32 v12, v14
	v_mov_b32_e32 v13, v14
	v_mov_b32_e32 v10, v14
	v_mov_b32_e32 v11, v14
	v_mov_b32_e32 v8, v14
	v_mov_b32_e32 v9, v14
.LBB6_2:                                ; %.preheader.i.i
                                        ; =>This Inner Loop Header: Depth=1
	global_load_dwordx4 v[0:3], v[18:19], off
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	v_lshrrev_b32 v20, 0, v0
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v21, 8, v0
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v41, 0, v3
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v22, 16, v0
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v23, 24, v0
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v24, 4, v0
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v25, 12, v0
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v26, 20, v0
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v0, 28, v0
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v27, 0, v1
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v28, 8, v1
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v29, 16, v1
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v30, 24, v1
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v31, 4, v1
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v32, 12, v1
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v33, 20, v1
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v1, 28, v1
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v34, 0, v2
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v35, 8, v2
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v40, 20, v2
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v42, 8, v3
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v43, 16, v3
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v20, 15, v20
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v21, 15, v21
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v41, 15, v41
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v36, 16, v2
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v37, 24, v2
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v38, 4, v2
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v39, 12, v2
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v2, 28, v2
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v44, 24, v3
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v45, 4, v3
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v46, 12, v3
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v47, 20, v3
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v3, 28, v3
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v22, 15, v22
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v23, 15, v23
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v24, 15, v24
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v25, 15, v25
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v26, 15, v26
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v0, 15, v0
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v27, 15, v27
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v28, 15, v28
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v29, 15, v29
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v30, 15, v30
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v32, 15, v32
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v33, 15, v33
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v1, 15, v1
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v34, 15, v34
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v35, 15, v35
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v40, 15, v40
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v42, 15, v42
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v43, 15, v43
	;;#ASMEND
	v_add_u32_e32 v20, -8, v20
	v_add_u32_e32 v21, -8, v21
	v_add_u32_e32 v41, -8, v41
	v_add_u32_e32 v48, -8, v22
	v_add_u32_e32 v49, -8, v23
	v_add_u32_e32 v50, -8, v24
	v_add_u32_e32 v51, -8, v25
	v_add_u32_e32 v54, -8, v26
	v_add_u32_e32 v55, -8, v0
	;;#ASMSTART
	v_and_b32 v31, 15, v31
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v36, 15, v36
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v37, 15, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v38, 15, v38
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v39, 15, v39
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v2, 15, v2
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v44, 15, v44
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v45, 15, v45
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v47, 15, v47
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v3, 15, v3
	;;#ASMEND
	v_add_u32_e32 v27, -8, v27
	v_add_u32_e32 v28, -8, v28
	v_add_u32_e32 v34, -8, v34
	v_add_u32_e32 v35, -8, v35
	v_add_u32_e32 v42, -8, v42
	v_add_u32_e32 v29, -8, v29
	v_add_u32_e32 v30, -8, v30
	v_add_u32_e32 v43, -8, v43
	v_add_u32_e32 v52, -8, v31
	v_add_u32_e32 v53, -8, v32
	v_add_u32_e32 v56, -8, v33
	v_add_u32_e32 v57, -8, v1
	v_add_u32_e32 v58, -8, v40
	v_cvt_f32_i32_e32 v1, v21
	v_cvt_f32_i32_e32 v0, v20
	v_cvt_f32_i32_e32 v22, v41
	v_cvt_f32_i32_e32 v25, v49
	v_cvt_f32_i32_e32 v24, v48
	v_cvt_f32_i32_e32 v33, v51
	v_cvt_f32_i32_e32 v32, v50
	v_cvt_f32_i32_e32 v41, v55
	v_cvt_f32_i32_e32 v40, v54
	;;#ASMSTART
	v_and_b32 v46, 15, v46
	;;#ASMEND
	v_add_u32_e32 v36, -8, v36
	v_add_u32_e32 v37, -8, v37
	v_add_u32_e32 v44, -8, v44
	v_add_u32_e32 v38, -8, v38
	v_add_u32_e32 v39, -8, v39
	v_add_u32_e32 v45, -8, v45
	v_add_u32_e32 v59, -8, v2
	v_add_u32_e32 v60, -8, v47
	v_add_u32_e32 v47, -8, v3
	v_cvt_f32_i32_e32 v3, v28
	v_cvt_f32_i32_e32 v2, v27
	v_cvt_f32_i32_e32 v21, v35
	v_cvt_f32_i32_e32 v20, v34
	v_cvt_f32_i32_e32 v23, v42
	v_cvt_f32_i32_e32 v27, v30
	v_cvt_f32_i32_e32 v26, v29
	v_cvt_f32_i32_e32 v30, v43
	v_cvt_f32_i32_e32 v35, v53
	v_cvt_f32_i32_e32 v34, v52
	v_cvt_f32_i32_e32 v43, v57
	v_cvt_f32_i32_e32 v42, v56
	v_add_u32_e32 v46, -8, v46
	v_cvt_f32_i32_e32 v29, v37
	v_cvt_f32_i32_e32 v28, v36
	v_cvt_f32_i32_e32 v31, v44
	v_cvt_f32_i32_e32 v37, v39
	v_cvt_f32_i32_e32 v36, v38
	v_cvt_f32_i32_e32 v38, v45
	v_cvt_f32_i32_e32 v45, v59
	v_cvt_f32_i32_e32 v44, v58
	v_cvt_f32_i32_e32 v39, v46
	v_cvt_f32_i32_e32 v47, v47
	v_cvt_f32_i32_e32 v46, v60
	v_pk_fma_f32 v[0:1], v[6:7], v[0:1], v[14:15]
	v_pk_fma_f32 v[12:13], v[6:7], v[24:25], v[12:13]
	v_pk_fma_f32 v[10:11], v[6:7], v[32:33], v[10:11]
	v_pk_fma_f32 v[8:9], v[6:7], v[40:41], v[8:9]
	v_pk_fma_f32 v[0:1], v[6:7], v[2:3], v[0:1]
	v_pk_fma_f32 v[2:3], v[6:7], v[26:27], v[12:13]
	v_pk_fma_f32 v[10:11], v[6:7], v[34:35], v[10:11]
	v_pk_fma_f32 v[8:9], v[6:7], v[42:43], v[8:9]
	s_add_i32 s0, s0, 4
	v_add_co_u32_e32 v18, vcc, 0x100000, v18
	v_pk_fma_f32 v[0:1], v[6:7], v[20:21], v[0:1]
	v_pk_fma_f32 v[2:3], v[6:7], v[28:29], v[2:3]
	v_pk_fma_f32 v[10:11], v[6:7], v[36:37], v[10:11]
	v_pk_fma_f32 v[8:9], v[6:7], v[44:45], v[8:9]
	v_addc_co_u32_e32 v19, vcc, 0, v19, vcc
	s_cmp_lt_u32 s0, 60
	v_pk_fma_f32 v[14:15], v[6:7], v[22:23], v[0:1]
	v_pk_fma_f32 v[12:13], v[6:7], v[30:31], v[2:3]
	v_pk_fma_f32 v[10:11], v[6:7], v[38:39], v[10:11]
	v_pk_fma_f32 v[8:9], v[6:7], v[46:47], v[8:9]
	s_cbranch_scc1 .LBB6_2
; %bb.3:                                ; %Flow
	s_mov_b64 s[0:1], 0
	s_branch .LBB6_6
.LBB6_4:
	s_mov_b64 s[0:1], -1
                                        ; implicit-def: $vgpr9
                                        ; implicit-def: $vgpr11
                                        ; implicit-def: $vgpr13
                                        ; implicit-def: $vgpr15
	s_cbranch_execz .LBB6_6
; %bb.5:
	global_load_dword v0, v[16:17], off
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	v_lshrrev_b32 v1, 0, v0
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v2, 8, v0
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v3, 16, v0
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v7, 24, v0
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v8, 4, v0
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v10, 20, v0
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v9, 12, v0
	;;#ASMEND
	;;#ASMSTART
	v_lshrrev_b32 v0, 28, v0
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v1, 15, v1
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v2, 15, v2
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v3, 15, v3
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v7, 15, v7
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v8, 15, v8
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v10, 15, v10
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v9, 15, v9
	;;#ASMEND
	;;#ASMSTART
	v_and_b32 v0, 15, v0
	;;#ASMEND
	v_add_u32_e32 v11, -8, v1
	v_add_u32_e32 v1, -8, v2
	v_add_u32_e32 v2, -8, v3
	v_add_u32_e32 v3, -8, v7
	v_add_u32_e32 v7, -8, v8
	v_add_u32_e32 v8, -8, v9
	v_add_u32_e32 v10, -8, v10
	v_add_u32_e32 v12, -8, v0
	v_cvt_f32_i32_e32 v1, v1
	v_cvt_f32_i32_e32 v0, v11
	v_cvt_f32_i32_e32 v3, v3
	v_cvt_f32_i32_e32 v2, v2
	v_cvt_f32_i32_e32 v9, v8
	v_cvt_f32_i32_e32 v8, v7
	v_cvt_f32_i32_e32 v17, v12
	v_cvt_f32_i32_e32 v16, v10
	v_pk_fma_f32 v[14:15], v[6:7], v[0:1], 0 op_sel_hi:[0,1,0]
	v_pk_fma_f32 v[12:13], v[6:7], v[2:3], 0 op_sel_hi:[0,1,0]
	v_pk_fma_f32 v[10:11], v[6:7], v[8:9], 0 op_sel_hi:[0,1,0]
	v_pk_fma_f32 v[8:9], v[6:7], v[16:17], 0 op_sel_hi:[0,1,0]
.LBB6_6:                                ; %_Z3q40ILi2EEvPKjS1_PKfPfii.exit
	v_mov_b32_e32 v1, s3
	v_add_co_u32_e32 v0, vcc, s2, v4
	v_addc_co_u32_e32 v1, vcc, v1, v5, vcc
	v_add_co_u32_e32 v2, vcc, 0x40000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v15, off
	v_add_co_u32_e32 v2, vcc, 0x80000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v12, off
	v_add_co_u32_e32 v2, vcc, 0xc0000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v13, off
	v_add_co_u32_e32 v2, vcc, 0x100000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v10, off
	v_add_co_u32_e32 v2, vcc, 0x140000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v11, off
	v_add_co_u32_e32 v2, vcc, 0x180000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[0:1], v14, off
	v_add_co_u32_e32 v0, vcc, 0x1c0000, v0
	v_addc_co_u32_e32 v1, vcc, 0, v1, vcc
	global_store_dword v[2:3], v8, off
	global_store_dword v[0:1], v9, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel B2
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 36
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
		.amdhsa_next_free_vgpr 61
		.amdhsa_next_free_sgpr 7
		.amdhsa_accum_offset 64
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
	.size	B2, .Lfunc_end6-B2
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 1508
; NumSgprs: 11
; NumVgprs: 61
; NumAgprs: 0
; TotalNumVgprs: 61
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 7
; NumSGPRsForWavesPerEU: 11
; NumVGPRsForWavesPerEU: 61
; AccumOffset: 64
; Occupancy: 8
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 15
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.protected	B3                      ; -- Begin function B3
	.globl	B3
	.p2align	8
	.type	B3,@function
B3:                                     ; @B3
; %bb.0:
	s_load_dwordx4 s[0:3], s[4:5], 0x10
	v_lshl_add_u32 v0, s6, 8, v0
	v_ashrrev_i32_e32 v1, 31, v0
	v_lshlrev_b64 v[4:5], 2, v[0:1]
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v1, s1
	v_add_co_u32_e32 v2, vcc, s0, v4
	v_addc_co_u32_e32 v3, vcc, v1, v5, vcc
	global_load_dword v6, v[2:3], off
	s_load_dword s6, s[4:5], 0x20
	s_load_dwordx2 s[0:1], s[4:5], 0x0
	v_ashrrev_i32_e32 v1, 31, v0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	s_waitcnt lgkmcnt(0)
	s_cmp_eq_u32 s6, 1
	v_mov_b32_e32 v2, s1
	v_add_co_u32_e32 v16, vcc, s0, v0
	v_addc_co_u32_e32 v17, vcc, v2, v1, vcc
	s_cbranch_scc1 .LBB7_4
; %bb.1:                                ; %.preheader.i.i.preheader
	v_mov_b32_e32 v14, 0
	s_waitcnt vmcnt(0)
	v_mov_b32_e32 v7, v6
	s_mov_b32 s1, -4
	s_mov_b32 s0, 0xc1000000
	v_pk_mov_b32 v[18:19], v[16:17], v[16:17] op_sel:[0,1]
	v_mov_b32_e32 v15, v14
	v_mov_b32_e32 v12, v14
	v_mov_b32_e32 v13, v14
	v_mov_b32_e32 v10, v14
	v_mov_b32_e32 v11, v14
	v_mov_b32_e32 v8, v14
	v_mov_b32_e32 v9, v14
.LBB7_2:                                ; %.preheader.i.i
                                        ; =>This Inner Loop Header: Depth=1
	global_load_dwordx4 v[0:3], v[18:19], off
	s_add_i32 s1, s1, 4
	v_add_co_u32_e32 v18, vcc, 0x100000, v18
	v_addc_co_u32_e32 v19, vcc, 0, v19, vcc
	s_cmp_lt_u32 s1, 60
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v21, 4, v0
	v_and_b32_e32 v20, 0xf0f0f0f, v0
	v_and_b32_e32 v23, 0xf0f0f0f, v1
	v_lshrrev_b32_e32 v24, 4, v1
	v_and_b32_e32 v27, 0xf0f0f0f, v2
	v_lshrrev_b32_e32 v28, 4, v2
	v_and_b32_e32 v31, 0xf0f0f0f, v3
	v_lshrrev_b32_e32 v32, 4, v3
	;;#ASMSTART
	v_cvt_f32_ubyte0 v0, v20
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte1 v1, v20
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte2 v2, v20
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte3 v3, v20
	;;#ASMEND
	v_and_b32_e32 v35, 0xf0f0f0f, v21
	;;#ASMSTART
	v_cvt_f32_ubyte0 v20, v23
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte1 v21, v23
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte2 v22, v23
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte3 v23, v23
	;;#ASMEND
	v_and_b32_e32 v39, 0xf0f0f0f, v24
	v_and_b32_e32 v47, 0xf0f0f0f, v32
	;;#ASMSTART
	v_cvt_f32_ubyte0 v32, v35
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte1 v33, v35
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte2 v34, v35
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte3 v35, v35
	;;#ASMEND
	v_pk_add_f32 v[0:1], v[0:1], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[2:3], v[2:3], s[0:1] op_sel_hi:[1,0]
	;;#ASMSTART
	v_cvt_f32_ubyte0 v24, v27
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte1 v25, v27
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte2 v26, v27
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte3 v27, v27
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte0 v36, v39
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte1 v37, v39
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte2 v38, v39
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte3 v39, v39
	;;#ASMEND
	v_pk_add_f32 v[20:21], v[20:21], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[22:23], v[22:23], s[0:1] op_sel_hi:[1,0]
	v_pk_fma_f32 v[0:1], v[6:7], v[0:1], v[14:15]
	v_pk_fma_f32 v[2:3], v[6:7], v[2:3], v[12:13]
	v_pk_add_f32 v[12:13], v[32:33], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[34:35], v[34:35], s[0:1] op_sel_hi:[1,0]
	v_and_b32_e32 v43, 0xf0f0f0f, v28
	;;#ASMSTART
	v_cvt_f32_ubyte0 v28, v31
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte1 v29, v31
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte2 v30, v31
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte3 v31, v31
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte0 v40, v43
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte1 v41, v43
	;;#ASMEND
	v_pk_add_f32 v[24:25], v[24:25], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[26:27], v[26:27], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[14:15], v[36:37], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[38:39], v[38:39], s[0:1] op_sel_hi:[1,0]
	v_pk_fma_f32 v[0:1], v[6:7], v[20:21], v[0:1]
	v_pk_fma_f32 v[2:3], v[6:7], v[22:23], v[2:3]
	v_pk_fma_f32 v[10:11], v[6:7], v[12:13], v[10:11]
	v_pk_fma_f32 v[8:9], v[6:7], v[34:35], v[8:9]
	;;#ASMSTART
	v_cvt_f32_ubyte2 v42, v43
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte3 v43, v43
	;;#ASMEND
	v_pk_add_f32 v[28:29], v[28:29], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[30:31], v[30:31], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[32:33], v[40:41], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[40:41], v[42:43], s[0:1] op_sel_hi:[1,0]
	v_pk_fma_f32 v[0:1], v[6:7], v[24:25], v[0:1]
	v_pk_fma_f32 v[2:3], v[6:7], v[26:27], v[2:3]
	v_pk_fma_f32 v[10:11], v[6:7], v[14:15], v[10:11]
	v_pk_fma_f32 v[8:9], v[6:7], v[38:39], v[8:9]
	;;#ASMSTART
	v_cvt_f32_ubyte0 v44, v47
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte1 v45, v47
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte2 v46, v47
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte3 v47, v47
	;;#ASMEND
	v_pk_add_f32 v[36:37], v[44:45], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[42:43], v[46:47], s[0:1] op_sel_hi:[1,0]
	v_pk_fma_f32 v[14:15], v[6:7], v[28:29], v[0:1]
	v_pk_fma_f32 v[12:13], v[6:7], v[30:31], v[2:3]
	v_pk_fma_f32 v[0:1], v[6:7], v[32:33], v[10:11]
	v_pk_fma_f32 v[2:3], v[6:7], v[40:41], v[8:9]
	v_pk_fma_f32 v[10:11], v[6:7], v[36:37], v[0:1]
	v_pk_fma_f32 v[8:9], v[6:7], v[42:43], v[2:3]
	s_cbranch_scc1 .LBB7_2
; %bb.3:                                ; %Flow
	s_mov_b64 s[0:1], 0
	s_branch .LBB7_6
.LBB7_4:
	s_mov_b64 s[0:1], -1
                                        ; implicit-def: $vgpr9
                                        ; implicit-def: $vgpr11
                                        ; implicit-def: $vgpr13
                                        ; implicit-def: $vgpr15
	s_cbranch_execz .LBB7_6
; %bb.5:
	global_load_dword v0, v[16:17], off
	s_mov_b32 s0, 0xc1000000
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v3, 0xf0f0f0f, v0
	v_lshrrev_b32_e32 v7, 4, v0
	;;#ASMSTART
	v_cvt_f32_ubyte0 v0, v3
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte1 v1, v3
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte2 v2, v3
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte3 v3, v3
	;;#ASMEND
	v_and_b32_e32 v7, 0xf0f0f0f, v7
	v_pk_add_f32 v[0:1], v[0:1], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[2:3], v[2:3], s[0:1] op_sel_hi:[1,0]
	;;#ASMSTART
	v_cvt_f32_ubyte0 v8, v7
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte1 v9, v7
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte2 v10, v7
	;;#ASMEND
	;;#ASMSTART
	v_cvt_f32_ubyte3 v11, v7
	;;#ASMEND
	v_pk_fma_f32 v[14:15], v[6:7], v[0:1], 0 op_sel_hi:[0,1,0]
	v_pk_fma_f32 v[12:13], v[6:7], v[2:3], 0 op_sel_hi:[0,1,0]
	v_pk_add_f32 v[0:1], v[8:9], s[0:1] op_sel_hi:[1,0]
	v_pk_add_f32 v[2:3], v[10:11], s[0:1] op_sel_hi:[1,0]
	v_pk_fma_f32 v[10:11], v[6:7], v[0:1], 0 op_sel_hi:[0,1,0]
	v_pk_fma_f32 v[8:9], v[6:7], v[2:3], 0 op_sel_hi:[0,1,0]
.LBB7_6:                                ; %_Z3q40ILi3EEvPKjS1_PKfPfii.exit
	v_mov_b32_e32 v1, s3
	v_add_co_u32_e32 v0, vcc, s2, v4
	v_addc_co_u32_e32 v1, vcc, v1, v5, vcc
	v_add_co_u32_e32 v2, vcc, 0x40000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v15, off
	v_add_co_u32_e32 v2, vcc, 0x80000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v12, off
	v_add_co_u32_e32 v2, vcc, 0xc0000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v13, off
	v_add_co_u32_e32 v2, vcc, 0x100000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v10, off
	v_add_co_u32_e32 v2, vcc, 0x140000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[2:3], v11, off
	v_add_co_u32_e32 v2, vcc, 0x180000, v0
	v_addc_co_u32_e32 v3, vcc, 0, v1, vcc
	global_store_dword v[0:1], v14, off
	v_add_co_u32_e32 v0, vcc, 0x1c0000, v0
	v_addc_co_u32_e32 v1, vcc, 0, v1, vcc
	global_store_dword v[2:3], v8, off
	global_store_dword v[0:1], v9, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel B3
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 36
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
		.amdhsa_next_free_vgpr 48
		.amdhsa_next_free_sgpr 7
		.amdhsa_accum_offset 48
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
	.size	B3, .Lfunc_end7-B3
                                        ; -- End function
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 1144
; NumSgprs: 11
; NumVgprs: 48
; NumAgprs: 0
; TotalNumVgprs: 48
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 5
; NumSGPRsForWavesPerEU: 11
; NumVGPRsForWavesPerEU: 48
; AccumOffset: 48
; Occupancy: 8
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 11
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.p2alignl 6, 3212836864
	.fill 256, 4, 3212836864
	.type	__hip_cuid_d2e93c568cd3529a,@object ; @__hip_cuid_d2e93c568cd3529a
	.section	.bss,"aw",@nobits
	.globl	__hip_cuid_d2e93c568cd3529a
__hip_cuid_d2e93c568cd3529a:
	.byte	0                               ; 0x0
	.size	__hip_cuid_d2e93c568cd3529a, 1

	.ident	"AMD clang version 18.0.0git (https://github.com/RadeonOpenCompute/llvm-project roc-6.2.0 24292 26466ce804ac523b398608f17388eb6d605a3f09)"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.addrsig_sym __hip_cuid_d2e93c568cd3529a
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
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 36
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           A0
    .private_segment_fixed_size: 0
    .sgpr_count:     20
    .sgpr_spill_count: 0
    .symbol:         A0.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     35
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
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 36
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           A1
    .private_segment_fixed_size: 0
    .sgpr_count:     20
    .sgpr_spill_count: 0
    .symbol:         A1.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     32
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
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 36
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           A2
    .private_segment_fixed_size: 0
    .sgpr_count:     20
    .sgpr_spill_count: 0
    .symbol:         A2.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     32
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
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 36
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           A3
    .private_segment_fixed_size: 0
    .sgpr_count:     20
    .sgpr_spill_count: 0
    .symbol:         A3.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     33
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
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 36
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           B0
    .private_segment_fixed_size: 0
    .sgpr_count:     11
    .sgpr_spill_count: 0
    .symbol:         B0.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     54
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
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 36
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           B1
    .private_segment_fixed_size: 0
    .sgpr_count:     11
    .sgpr_spill_count: 0
    .symbol:         B1.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     61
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
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 36
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           B2
    .private_segment_fixed_size: 0
    .sgpr_count:     11
    .sgpr_spill_count: 0
    .symbol:         B2.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     61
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
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 36
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           B3
    .private_segment_fixed_size: 0
    .sgpr_count:     11
    .sgpr_spill_count: 0
    .symbol:         B3.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     48
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa--gfx90a
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
