	.text
	.file	"prod_asm_sweep_gfx90a.hip"
	.globl	__device_stub__mx0              # -- Begin function __device_stub__mx0
	.p2align	4, 0x90
	.type	__device_stub__mx0,@function
__device_stub__mx0:                     # @__device_stub__mx0
	.cfi_startproc
# %bb.0:
	subq	$104, %rsp
	.cfi_def_cfa_offset 112
	movq	%rdi, 72(%rsp)
	movq	%rsi, 64(%rsp)
	movq	%rdx, 56(%rsp)
	leaq	72(%rsp), %rax
	movq	%rax, 80(%rsp)
	leaq	64(%rsp), %rax
	movq	%rax, 88(%rsp)
	leaq	56(%rsp), %rax
	movq	%rax, 96(%rsp)
	leaq	40(%rsp), %rdi
	leaq	24(%rsp), %rsi
	leaq	16(%rsp), %rdx
	leaq	8(%rsp), %rcx
	callq	__hipPopCallConfiguration
	movq	40(%rsp), %rsi
	movl	48(%rsp), %edx
	movq	24(%rsp), %rcx
	movl	32(%rsp), %r8d
	leaq	80(%rsp), %r9
	movl	$mx0, %edi
	pushq	8(%rsp)
	.cfi_adjust_cfa_offset 8
	pushq	24(%rsp)
	.cfi_adjust_cfa_offset 8
	callq	hipLaunchKernel
	addq	$120, %rsp
	.cfi_adjust_cfa_offset -120
	retq
.Lfunc_end0:
	.size	__device_stub__mx0, .Lfunc_end0-__device_stub__mx0
	.cfi_endproc
                                        # -- End function
	.globl	__device_stub__mx1              # -- Begin function __device_stub__mx1
	.p2align	4, 0x90
	.type	__device_stub__mx1,@function
__device_stub__mx1:                     # @__device_stub__mx1
	.cfi_startproc
# %bb.0:
	subq	$104, %rsp
	.cfi_def_cfa_offset 112
	movq	%rdi, 72(%rsp)
	movq	%rsi, 64(%rsp)
	movq	%rdx, 56(%rsp)
	leaq	72(%rsp), %rax
	movq	%rax, 80(%rsp)
	leaq	64(%rsp), %rax
	movq	%rax, 88(%rsp)
	leaq	56(%rsp), %rax
	movq	%rax, 96(%rsp)
	leaq	40(%rsp), %rdi
	leaq	24(%rsp), %rsi
	leaq	16(%rsp), %rdx
	leaq	8(%rsp), %rcx
	callq	__hipPopCallConfiguration
	movq	40(%rsp), %rsi
	movl	48(%rsp), %edx
	movq	24(%rsp), %rcx
	movl	32(%rsp), %r8d
	leaq	80(%rsp), %r9
	movl	$mx1, %edi
	pushq	8(%rsp)
	.cfi_adjust_cfa_offset 8
	pushq	24(%rsp)
	.cfi_adjust_cfa_offset 8
	callq	hipLaunchKernel
	addq	$120, %rsp
	.cfi_adjust_cfa_offset -120
	retq
.Lfunc_end1:
	.size	__device_stub__mx1, .Lfunc_end1-__device_stub__mx1
	.cfi_endproc
                                        # -- End function
	.globl	__device_stub__mx2              # -- Begin function __device_stub__mx2
	.p2align	4, 0x90
	.type	__device_stub__mx2,@function
__device_stub__mx2:                     # @__device_stub__mx2
	.cfi_startproc
# %bb.0:
	subq	$104, %rsp
	.cfi_def_cfa_offset 112
	movq	%rdi, 72(%rsp)
	movq	%rsi, 64(%rsp)
	movq	%rdx, 56(%rsp)
	leaq	72(%rsp), %rax
	movq	%rax, 80(%rsp)
	leaq	64(%rsp), %rax
	movq	%rax, 88(%rsp)
	leaq	56(%rsp), %rax
	movq	%rax, 96(%rsp)
	leaq	40(%rsp), %rdi
	leaq	24(%rsp), %rsi
	leaq	16(%rsp), %rdx
	leaq	8(%rsp), %rcx
	callq	__hipPopCallConfiguration
	movq	40(%rsp), %rsi
	movl	48(%rsp), %edx
	movq	24(%rsp), %rcx
	movl	32(%rsp), %r8d
	leaq	80(%rsp), %r9
	movl	$mx2, %edi
	pushq	8(%rsp)
	.cfi_adjust_cfa_offset 8
	pushq	24(%rsp)
	.cfi_adjust_cfa_offset 8
	callq	hipLaunchKernel
	addq	$120, %rsp
	.cfi_adjust_cfa_offset -120
	retq
.Lfunc_end2:
	.size	__device_stub__mx2, .Lfunc_end2-__device_stub__mx2
	.cfi_endproc
                                        # -- End function
	.globl	__device_stub__vec0             # -- Begin function __device_stub__vec0
	.p2align	4, 0x90
	.type	__device_stub__vec0,@function
__device_stub__vec0:                    # @__device_stub__vec0
	.cfi_startproc
# %bb.0:
	subq	$104, %rsp
	.cfi_def_cfa_offset 112
	movq	%rdi, 72(%rsp)
	movq	%rsi, 64(%rsp)
	movq	%rdx, 56(%rsp)
	leaq	72(%rsp), %rax
	movq	%rax, 80(%rsp)
	leaq	64(%rsp), %rax
	movq	%rax, 88(%rsp)
	leaq	56(%rsp), %rax
	movq	%rax, 96(%rsp)
	leaq	40(%rsp), %rdi
	leaq	24(%rsp), %rsi
	leaq	16(%rsp), %rdx
	leaq	8(%rsp), %rcx
	callq	__hipPopCallConfiguration
	movq	40(%rsp), %rsi
	movl	48(%rsp), %edx
	movq	24(%rsp), %rcx
	movl	32(%rsp), %r8d
	leaq	80(%rsp), %r9
	movl	$vec0, %edi
	pushq	8(%rsp)
	.cfi_adjust_cfa_offset 8
	pushq	24(%rsp)
	.cfi_adjust_cfa_offset 8
	callq	hipLaunchKernel
	addq	$120, %rsp
	.cfi_adjust_cfa_offset -120
	retq
.Lfunc_end3:
	.size	__device_stub__vec0, .Lfunc_end3-__device_stub__vec0
	.cfi_endproc
                                        # -- End function
	.globl	__device_stub__pair0            # -- Begin function __device_stub__pair0
	.p2align	4, 0x90
	.type	__device_stub__pair0,@function
__device_stub__pair0:                   # @__device_stub__pair0
	.cfi_startproc
# %bb.0:
	subq	$104, %rsp
	.cfi_def_cfa_offset 112
	movq	%rdi, 72(%rsp)
	movq	%rsi, 64(%rsp)
	movq	%rdx, 56(%rsp)
	leaq	72(%rsp), %rax
	movq	%rax, 80(%rsp)
	leaq	64(%rsp), %rax
	movq	%rax, 88(%rsp)
	leaq	56(%rsp), %rax
	movq	%rax, 96(%rsp)
	leaq	40(%rsp), %rdi
	leaq	24(%rsp), %rsi
	leaq	16(%rsp), %rdx
	leaq	8(%rsp), %rcx
	callq	__hipPopCallConfiguration
	movq	40(%rsp), %rsi
	movl	48(%rsp), %edx
	movq	24(%rsp), %rcx
	movl	32(%rsp), %r8d
	leaq	80(%rsp), %r9
	movl	$pair0, %edi
	pushq	8(%rsp)
	.cfi_adjust_cfa_offset 8
	pushq	24(%rsp)
	.cfi_adjust_cfa_offset 8
	callq	hipLaunchKernel
	addq	$120, %rsp
	.cfi_adjust_cfa_offset -120
	retq
.Lfunc_end4:
	.size	__device_stub__pair0, .Lfunc_end4-__device_stub__pair0
	.cfi_endproc
                                        # -- End function
	.globl	__device_stub__quant0           # -- Begin function __device_stub__quant0
	.p2align	4, 0x90
	.type	__device_stub__quant0,@function
__device_stub__quant0:                  # @__device_stub__quant0
	.cfi_startproc
# %bb.0:
	subq	$88, %rsp
	.cfi_def_cfa_offset 96
	movq	%rdi, 56(%rsp)
	movq	%rsi, 48(%rsp)
	leaq	56(%rsp), %rax
	movq	%rax, 64(%rsp)
	leaq	48(%rsp), %rax
	movq	%rax, 72(%rsp)
	leaq	32(%rsp), %rdi
	leaq	16(%rsp), %rsi
	leaq	8(%rsp), %rdx
	movq	%rsp, %rcx
	callq	__hipPopCallConfiguration
	movq	32(%rsp), %rsi
	movl	40(%rsp), %edx
	movq	16(%rsp), %rcx
	movl	24(%rsp), %r8d
	leaq	64(%rsp), %r9
	movl	$quant0, %edi
	pushq	(%rsp)
	.cfi_adjust_cfa_offset 8
	pushq	16(%rsp)
	.cfi_adjust_cfa_offset 8
	callq	hipLaunchKernel
	addq	$104, %rsp
	.cfi_adjust_cfa_offset -104
	retq
.Lfunc_end5:
	.size	__device_stub__quant0, .Lfunc_end5-__device_stub__quant0
	.cfi_endproc
                                        # -- End function
	.globl	__device_stub__quant1           # -- Begin function __device_stub__quant1
	.p2align	4, 0x90
	.type	__device_stub__quant1,@function
__device_stub__quant1:                  # @__device_stub__quant1
	.cfi_startproc
# %bb.0:
	subq	$88, %rsp
	.cfi_def_cfa_offset 96
	movq	%rdi, 56(%rsp)
	movq	%rsi, 48(%rsp)
	leaq	56(%rsp), %rax
	movq	%rax, 64(%rsp)
	leaq	48(%rsp), %rax
	movq	%rax, 72(%rsp)
	leaq	32(%rsp), %rdi
	leaq	16(%rsp), %rsi
	leaq	8(%rsp), %rdx
	movq	%rsp, %rcx
	callq	__hipPopCallConfiguration
	movq	32(%rsp), %rsi
	movl	40(%rsp), %edx
	movq	16(%rsp), %rcx
	movl	24(%rsp), %r8d
	leaq	64(%rsp), %r9
	movl	$quant1, %edi
	pushq	(%rsp)
	.cfi_adjust_cfa_offset 8
	pushq	16(%rsp)
	.cfi_adjust_cfa_offset 8
	callq	hipLaunchKernel
	addq	$104, %rsp
	.cfi_adjust_cfa_offset -104
	retq
.Lfunc_end6:
	.size	__device_stub__quant1, .Lfunc_end6-__device_stub__quant1
	.cfi_endproc
                                        # -- End function
	.globl	__device_stub__unpack           # -- Begin function __device_stub__unpack
	.p2align	4, 0x90
	.type	__device_stub__unpack,@function
__device_stub__unpack:                  # @__device_stub__unpack
	.cfi_startproc
# %bb.0:
	subq	$72, %rsp
	.cfi_def_cfa_offset 80
	movq	%rdi, 64(%rsp)
	leaq	64(%rsp), %rax
	movq	%rax, (%rsp)
	leaq	48(%rsp), %rdi
	leaq	32(%rsp), %rsi
	leaq	24(%rsp), %rdx
	leaq	16(%rsp), %rcx
	callq	__hipPopCallConfiguration
	movq	48(%rsp), %rsi
	movl	56(%rsp), %edx
	movq	32(%rsp), %rcx
	movl	40(%rsp), %r8d
	movq	%rsp, %r9
	movl	$unpack, %edi
	pushq	16(%rsp)
	.cfi_adjust_cfa_offset 8
	pushq	32(%rsp)
	.cfi_adjust_cfa_offset 8
	callq	hipLaunchKernel
	addq	$88, %rsp
	.cfi_adjust_cfa_offset -88
	retq
.Lfunc_end7:
	.size	__device_stub__unpack, .Lfunc_end7-__device_stub__unpack
	.cfi_endproc
                                        # -- End function
	.globl	_Z5allocmPKc                    # -- Begin function _Z5allocmPKc
	.p2align	4, 0x90
	.type	_Z5allocmPKc,@function
_Z5allocmPKc:                           # @_Z5allocmPKc
	.cfi_startproc
# %bb.0:
	pushq	%r15
	.cfi_def_cfa_offset 16
	pushq	%r14
	.cfi_def_cfa_offset 24
	pushq	%rbx
	.cfi_def_cfa_offset 32
	subq	$16, %rsp
	.cfi_def_cfa_offset 48
	.cfi_offset %rbx, -32
	.cfi_offset %r14, -24
	.cfi_offset %r15, -16
	movq	%rsi, %r14
	movq	%rdi, %rbx
	leaq	8(%rsp), %rdi
	movq	%rbx, %rsi
	callq	hipMalloc
	testl	%eax, %eax
	jne	.LBB8_1
# %bb.3:
	testq	%r14, %r14
	je	.LBB8_9
# %bb.4:
	movl	$.L.str.1, %esi
	movq	%r14, %rdi
	callq	fopen
	movq	%rax, %r14
	movq	%rbx, %rdi
	callq	malloc
	testq	%r14, %r14
	je	.LBB8_10
# %bb.5:
	movq	%rax, %r15
	movl	$1, %esi
	movq	%rax, %rdi
	movq	%rbx, %rdx
	movq	%r14, %rcx
	callq	fread
	cmpq	%rbx, %rax
	jne	.LBB8_10
# %bb.6:
	movq	8(%rsp), %rdi
	movq	%r15, %rsi
	movq	%rbx, %rdx
	movl	$1, %ecx
	callq	hipMemcpy
	testl	%eax, %eax
	jne	.LBB8_7
# %bb.8:
	movq	%r15, %rdi
	callq	free
	movq	%r14, %rdi
	callq	fclose
.LBB8_9:
	movq	8(%rsp), %rax
	addq	$16, %rsp
	.cfi_def_cfa_offset 32
	popq	%rbx
	.cfi_def_cfa_offset 24
	popq	%r14
	.cfi_def_cfa_offset 16
	popq	%r15
	.cfi_def_cfa_offset 8
	retq
.LBB8_10:
	.cfi_def_cfa_offset 48
	movl	$3, %edi
	callq	exit
.LBB8_1:
	movq	stderr(%rip), %rbx
	movl	%eax, %edi
	callq	hipGetErrorString
	movl	$.L.str, %esi
	movq	%rbx, %rdi
	movl	$87, %edx
	jmp	.LBB8_2
.LBB8_7:
	movq	stderr(%rip), %rbx
	movl	%eax, %edi
	callq	hipGetErrorString
	movl	$.L.str, %esi
	movq	%rbx, %rdi
	movl	$90, %edx
.LBB8_2:
	movq	%rax, %rcx
	xorl	%eax, %eax
	callq	fprintf
	movl	$2, %edi
	callq	exit
.Lfunc_end8:
	.size	_Z5allocmPKc, .Lfunc_end8-_Z5allocmPKc
	.cfi_endproc
                                        # -- End function
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function main
.LCPI9_0:
	.long	0x42dc0000                      # float 110
	.text
	.globl	main
	.p2align	4, 0x90
	.type	main,@function
main:                                   # @main
	.cfi_startproc
# %bb.0:
	pushq	%rbp
	.cfi_def_cfa_offset 16
	pushq	%r15
	.cfi_def_cfa_offset 24
	pushq	%r14
	.cfi_def_cfa_offset 32
	pushq	%r13
	.cfi_def_cfa_offset 40
	pushq	%r12
	.cfi_def_cfa_offset 48
	pushq	%rbx
	.cfi_def_cfa_offset 56
	subq	$1640, %rsp                     # imm = 0x668
	.cfi_def_cfa_offset 1696
	.cfi_offset %rbx, -56
	.cfi_offset %r12, -48
	.cfi_offset %r13, -40
	.cfi_offset %r14, -32
	.cfi_offset %r15, -24
	.cfi_offset %rbp, -16
	movq	%rsi, %rbx
	movl	%edi, %ebp
	leaq	168(%rsp), %r14
	movl	$1472, %edx                     # imm = 0x5C0
	movq	%r14, %rdi
	xorl	%esi, %esi
	callq	memset@PLT
	movq	%r14, %rdi
	xorl	%esi, %esi
	callq	hipGetDevicePropertiesR0600
	testl	%eax, %eax
	jne	.LBB9_1
# %bb.3:
	movl	$4, %r15d
	cmpl	$67, 752(%rsp)
	jne	.LBB9_59
# %bb.4:
	movl	$964191847, %eax                # imm = 0x39786667
	xorl	1328(%rsp), %eax
	movzwl	1332(%rsp), %ecx
	xorl	$24880, %ecx                    # imm = 0x6130
	orl	%eax, %ecx
	je	.LBB9_5
.LBB9_59:
	movl	%r15d, %eax
	addq	$1640, %rsp                     # imm = 0x668
	.cfi_def_cfa_offset 56
	popq	%rbx
	.cfi_def_cfa_offset 48
	popq	%r12
	.cfi_def_cfa_offset 40
	popq	%r13
	.cfi_def_cfa_offset 32
	popq	%r14
	.cfi_def_cfa_offset 24
	popq	%r15
	.cfi_def_cfa_offset 16
	popq	%rbp
	.cfi_def_cfa_offset 8
	retq
.LBB9_5:
	.cfi_def_cfa_offset 1696
	leaq	168(%rsp), %rdi
	movl	$.L.str.3, %esi
	callq	strstr
	testq	%rax, %rax
	je	.LBB9_59
# %bb.6:
	xorl	%eax, %eax
	cmpl	$1, %ebp
	movl	$65536, %ecx                    # imm = 0x10000
	movl	$4194304, %edx                  # imm = 0x400000
	cmovel	%ecx, %edx
	movl	$2228224, %ecx                  # imm = 0x220000
	movl	$142606336, %edi                # imm = 0x8800000
	cmoveq	%rcx, %rdi
	movl	$.L.str.4, %esi
	cmovneq	%rax, %rsi
	movl	$.L.str.5, %r15d
	cmovneq	%rax, %r15
	movl	$.L.str.6, %r12d
	cmovneq	%rax, %r12
	movl	%edx, 4(%rsp)
	movl	$.L.str.7, %r14d
	cmovneq	%rax, %r14
	callq	_Z5allocmPKc
	movq	%rax, 96(%rsp)
	movslq	4(%rsp), %rax
	shlq	$2, %rax
	leaq	(%rax,%rax,8), %rdi
	movq	%r15, %rsi
	callq	_Z5allocmPKc
	movq	%rax, 88(%rsp)
	movslq	4(%rsp), %rdi
	shlq	$7, %rdi
	movq	%r12, %rsi
	callq	_Z5allocmPKc
	movq	%rax, 80(%rsp)
	movslq	4(%rsp), %rax
	movq	%rax, %rdi
	shlq	$4, %rdi
	addq	%rax, %rdi
	movq	%r14, %rsi
	callq	_Z5allocmPKc
	movq	%rax, 72(%rsp)
	movslq	4(%rsp), %rax
	shlq	$2, %rax
	leaq	(%rax,%rax,8), %rsi
	leaq	24(%rsp), %rdi
	callq	hipMalloc
	testl	%eax, %eax
	jne	.LBB9_7
# %bb.8:                                # %_Z5allocmPKc.exit
	movq	24(%rsp), %rax
	movq	%rax, 8(%rsp)
	cmpl	$1, %ebp
	jne	.LBB9_9
# %bb.17:
	leaq	4(%rsp), %rax
	movq	%rax, 24(%rsp)
	leaq	72(%rsp), %rax
	movq	%rax, 32(%rsp)
	leaq	88(%rsp), %rax
	movq	%rax, 40(%rsp)
	leaq	8(%rsp), %rax
	movq	%rax, 48(%rsp)
	leaq	80(%rsp), %rax
	movq	%rax, 56(%rsp)
	leaq	96(%rsp), %rax
	movq	%rax, 64(%rsp)
	leaq	24(%rsp), %rdi
	xorl	%esi, %esi
	callq	_ZZ4mainENKUliE_clEi
	movslq	4(%rsp), %r14
	shlq	$2, %r14
	movq	%r14, %rdi
	callq	malloc
	movq	%rax, %rbx
	movq	8(%rsp), %rsi
	movq	%rax, %rdi
	movq	%r14, %rdx
	movl	$2, %ecx
	callq	hipMemcpy
	testl	%eax, %eax
	jne	.LBB9_18
# %bb.19:
	leaq	112(%rsp), %r15
	movl	$.L.str.8, %esi
	movq	%r15, %rdi
	xorl	%edx, %edx
	xorl	%eax, %eax
	callq	sprintf
	movl	$.L.str.9, %esi
	movq	%r15, %rdi
	callq	fopen
	testq	%rax, %rax
	je	.LBB9_21
# %bb.20:
	movq	%rax, %r15
	movl	$1, %esi
	movq	%rbx, %rdi
	movq	%r14, %rdx
	movq	%rax, %rcx
	callq	fwrite
	cmpq	%r14, %rax
	jne	.LBB9_21
# %bb.22:
	movq	%r15, %rdi
	callq	fclose
	movq	%rbx, %rdi
	callq	free
	leaq	24(%rsp), %rdi
	movl	$1, %esi
	callq	_ZZ4mainENKUliE_clEi
	movslq	4(%rsp), %r14
	shlq	$2, %r14
	movq	%r14, %rdi
	callq	malloc
	movq	%rax, %rbx
	movq	8(%rsp), %rsi
	movq	%rax, %rdi
	movq	%r14, %rdx
	movl	$2, %ecx
	callq	hipMemcpy
	testl	%eax, %eax
	jne	.LBB9_18
# %bb.23:
	leaq	112(%rsp), %r15
	movl	$.L.str.8, %esi
	movq	%r15, %rdi
	movl	$1, %edx
	xorl	%eax, %eax
	callq	sprintf
	movl	$.L.str.9, %esi
	movq	%r15, %rdi
	callq	fopen
	testq	%rax, %rax
	je	.LBB9_21
# %bb.24:
	movq	%rax, %r15
	movl	$1, %esi
	movq	%rbx, %rdi
	movq	%r14, %rdx
	movq	%rax, %rcx
	callq	fwrite
	cmpq	%r14, %rax
	jne	.LBB9_21
# %bb.25:
	movq	%r15, %rdi
	callq	fclose
	movq	%rbx, %rdi
	callq	free
	leaq	24(%rsp), %rdi
	movl	$2, %esi
	callq	_ZZ4mainENKUliE_clEi
	movslq	4(%rsp), %r14
	shlq	$2, %r14
	movq	%r14, %rdi
	callq	malloc
	movq	%rax, %rbx
	movq	8(%rsp), %rsi
	movq	%rax, %rdi
	movq	%r14, %rdx
	movl	$2, %ecx
	callq	hipMemcpy
	testl	%eax, %eax
	jne	.LBB9_18
# %bb.26:
	leaq	112(%rsp), %r15
	movl	$.L.str.8, %esi
	movq	%r15, %rdi
	movl	$2, %edx
	xorl	%eax, %eax
	callq	sprintf
	movl	$.L.str.9, %esi
	movq	%r15, %rdi
	callq	fopen
	testq	%rax, %rax
	je	.LBB9_21
# %bb.27:
	movq	%rax, %r15
	movl	$1, %esi
	movq	%rbx, %rdi
	movq	%r14, %rdx
	movq	%rax, %rcx
	callq	fwrite
	cmpq	%r14, %rax
	jne	.LBB9_21
# %bb.28:
	movq	%r15, %rdi
	callq	fclose
	movq	%rbx, %rdi
	callq	free
	leaq	24(%rsp), %rdi
	movl	$3, %esi
	callq	_ZZ4mainENKUliE_clEi
	movslq	4(%rsp), %rax
	shlq	$2, %rax
	leaq	(%rax,%rax,8), %r14
	movq	%r14, %rdi
	callq	malloc
	movq	%rax, %rbx
	movq	8(%rsp), %rsi
	movq	%rax, %rdi
	movq	%r14, %rdx
	movl	$2, %ecx
	callq	hipMemcpy
	testl	%eax, %eax
	jne	.LBB9_18
# %bb.29:
	leaq	112(%rsp), %r15
	movl	$.L.str.8, %esi
	movq	%r15, %rdi
	movl	$3, %edx
	xorl	%eax, %eax
	callq	sprintf
	movl	$.L.str.9, %esi
	movq	%r15, %rdi
	callq	fopen
	testq	%rax, %rax
	je	.LBB9_21
# %bb.30:
	movq	%rax, %r15
	movl	$1, %esi
	movq	%rbx, %rdi
	movq	%r14, %rdx
	movq	%rax, %rcx
	callq	fwrite
	cmpq	%r14, %rax
	jne	.LBB9_21
# %bb.31:
	movq	%r15, %rdi
	callq	fclose
	movq	%rbx, %rdi
	callq	free
	leaq	24(%rsp), %rdi
	movl	$4, %esi
	callq	_ZZ4mainENKUliE_clEi
	movslq	4(%rsp), %rax
	shlq	$2, %rax
	leaq	(%rax,%rax,8), %r14
	movq	%r14, %rdi
	callq	malloc
	movq	%rax, %rbx
	movq	8(%rsp), %rsi
	movq	%rax, %rdi
	movq	%r14, %rdx
	movl	$2, %ecx
	callq	hipMemcpy
	testl	%eax, %eax
	jne	.LBB9_18
# %bb.32:
	leaq	112(%rsp), %r15
	movl	$.L.str.8, %esi
	movq	%r15, %rdi
	movl	$4, %edx
	xorl	%eax, %eax
	callq	sprintf
	movl	$.L.str.9, %esi
	movq	%r15, %rdi
	callq	fopen
	testq	%rax, %rax
	je	.LBB9_21
# %bb.33:
	movq	%rax, %r15
	movl	$1, %esi
	movq	%rbx, %rdi
	movq	%r14, %rdx
	movq	%rax, %rcx
	callq	fwrite
	cmpq	%r14, %rax
	jne	.LBB9_21
# %bb.34:
	movq	%r15, %rdi
	callq	fclose
	movq	%rbx, %rdi
	callq	free
	leaq	24(%rsp), %rdi
	movl	$5, %esi
	callq	_ZZ4mainENKUliE_clEi
	movslq	4(%rsp), %r14
	shlq	$4, %r14
	movq	%r14, %rdi
	callq	malloc
	movq	%rax, %rbx
	movq	8(%rsp), %rsi
	movq	%rax, %rdi
	movq	%r14, %rdx
	movl	$2, %ecx
	callq	hipMemcpy
	testl	%eax, %eax
	jne	.LBB9_18
# %bb.35:
	leaq	112(%rsp), %r15
	movl	$.L.str.8, %esi
	movq	%r15, %rdi
	movl	$5, %edx
	xorl	%eax, %eax
	callq	sprintf
	movl	$.L.str.9, %esi
	movq	%r15, %rdi
	callq	fopen
	testq	%rax, %rax
	je	.LBB9_21
# %bb.36:
	movq	%rax, %r15
	movl	$1, %esi
	movq	%rbx, %rdi
	movq	%r14, %rdx
	movq	%rax, %rcx
	callq	fwrite
	cmpq	%r14, %rax
	jne	.LBB9_21
# %bb.37:
	movq	%r15, %rdi
	callq	fclose
	movq	%rbx, %rdi
	callq	free
	leaq	24(%rsp), %rdi
	movl	$6, %esi
	callq	_ZZ4mainENKUliE_clEi
	movslq	4(%rsp), %r14
	shlq	$3, %r14
	movq	%r14, %rdi
	callq	malloc
	movq	%rax, %rbx
	movq	8(%rsp), %rsi
	movq	%rax, %rdi
	movq	%r14, %rdx
	movl	$2, %ecx
	callq	hipMemcpy
	testl	%eax, %eax
	jne	.LBB9_18
# %bb.38:
	leaq	112(%rsp), %r15
	movl	$.L.str.8, %esi
	movq	%r15, %rdi
	movl	$6, %edx
	xorl	%eax, %eax
	callq	sprintf
	movl	$.L.str.9, %esi
	movq	%r15, %rdi
	callq	fopen
	testq	%rax, %rax
	je	.LBB9_21
# %bb.39:
	movq	%rax, %r15
	movl	$1, %esi
	movq	%rbx, %rdi
	movq	%r14, %rdx
	movq	%rax, %rcx
	callq	fwrite
	cmpq	%r14, %rax
	jne	.LBB9_21
# %bb.40:
	movq	%r15, %rdi
	callq	fclose
	movq	%rbx, %rdi
	callq	free
	leaq	24(%rsp), %rdi
	movl	$7, %esi
	callq	_ZZ4mainENKUliE_clEi
	movslq	4(%rsp), %rax
	shlq	$3, %rax
	leaq	(%rax,%rax,2), %r14
	movq	%r14, %rdi
	callq	malloc
	movq	%rax, %rbx
	movq	8(%rsp), %rsi
	movq	%rax, %rdi
	movq	%r14, %rdx
	movl	$2, %ecx
	callq	hipMemcpy
	testl	%eax, %eax
	jne	.LBB9_18
# %bb.41:
	leaq	112(%rsp), %r15
	movl	$.L.str.8, %esi
	movq	%r15, %rdi
	movl	$7, %edx
	xorl	%eax, %eax
	callq	sprintf
	movl	$.L.str.9, %esi
	movq	%r15, %rdi
	callq	fopen
	testq	%rax, %rax
	je	.LBB9_21
# %bb.42:
	movq	%rax, %r15
	movl	$1, %esi
	movq	%rbx, %rdi
	movq	%r14, %rdx
	movq	%rax, %rcx
	callq	fwrite
	cmpq	%r14, %rax
	jne	.LBB9_21
# %bb.43:                               # %.loopexit.loopexit
	movq	%r15, %rdi
	callq	fclose
	movq	%rbx, %rdi
	callq	free
	xorl	%r15d, %r15d
	jmp	.LBB9_59
.LBB9_9:
	movq	96(%rsp), %rdi
	movslq	4(%rsp), %rax
	movq	%rax, %rcx
	shlq	$5, %rcx
	leaq	(%rcx,%rax,2), %rdx
	movl	$49, %esi
	callq	hipMemset
	testl	%eax, %eax
	jne	.LBB9_10
# %bb.11:
	movq	88(%rsp), %rdi
	movslq	4(%rsp), %rax
	shlq	$2, %rax
	leaq	(%rax,%rax,8), %rdx
	movl	$47, %esi
	callq	hipMemset
	testl	%eax, %eax
	jne	.LBB9_10
# %bb.12:
	movq	80(%rsp), %rdi
	movslq	4(%rsp), %rdx
	shlq	$7, %rdx
	movl	$62, %esi
	callq	hipMemset
	testl	%eax, %eax
	jne	.LBB9_10
# %bb.13:
	movq	72(%rsp), %rdi
	movslq	4(%rsp), %rax
	movq	%rax, %rdx
	shlq	$4, %rdx
	addq	%rax, %rdx
	movl	$83, %esi
	callq	hipMemset
	testl	%eax, %eax
	jne	.LBB9_10
# %bb.14:
	leaq	4(%rsp), %rax
	movq	%rax, 24(%rsp)
	leaq	72(%rsp), %rax
	movq	%rax, 32(%rsp)
	leaq	88(%rsp), %rax
	movq	%rax, 40(%rsp)
	leaq	8(%rsp), %rax
	movq	%rax, 48(%rsp)
	leaq	80(%rsp), %rax
	movq	%rax, 56(%rsp)
	leaq	96(%rsp), %rax
	movq	%rax, 64(%rsp)
	cmpl	$3, %ebp
	jne	.LBB9_44
# %bb.15:                               # %.preheader
	movq	16(%rbx), %rdi
	xorl	%r15d, %r15d
	xorl	%esi, %esi
	movl	$10, %edx
	callq	__isoc23_strtol
	leaq	24(%rsp), %r14
	movq	%r14, %rdi
	movl	%eax, %esi
	callq	_ZZ4mainENKUliE_clEi
	movq	16(%rbx), %rdi
	xorl	%esi, %esi
	movl	$10, %edx
	callq	__isoc23_strtol
	movq	%r14, %rdi
	movl	%eax, %esi
	callq	_ZZ4mainENKUliE_clEi
	movq	16(%rbx), %rdi
	xorl	%esi, %esi
	movl	$10, %edx
	callq	__isoc23_strtol
	movq	%r14, %rdi
	movl	%eax, %esi
	callq	_ZZ4mainENKUliE_clEi
	movq	16(%rbx), %rdi
	xorl	%esi, %esi
	movl	$10, %edx
	callq	__isoc23_strtol
	movq	%r14, %rdi
	movl	%eax, %esi
	callq	_ZZ4mainENKUliE_clEi
	movq	16(%rbx), %rdi
	xorl	%esi, %esi
	movl	$10, %edx
	callq	__isoc23_strtol
	movq	%r14, %rdi
	movl	%eax, %esi
	callq	_ZZ4mainENKUliE_clEi
	movq	16(%rbx), %rdi
	xorl	%esi, %esi
	movl	$10, %edx
	callq	__isoc23_strtol
	movq	%r14, %rdi
	movl	%eax, %esi
	callq	_ZZ4mainENKUliE_clEi
	callq	hipDeviceSynchronize
	testl	%eax, %eax
	je	.LBB9_59
# %bb.16:
	movq	stderr(%rip), %rbx
	movl	%eax, %edi
	callq	hipGetErrorString
	movl	$.L.str, %esi
	movq	%rbx, %rdi
	movl	$124, %edx
	jmp	.LBB9_2
.LBB9_21:                               # %.thread84
	movl	$6, %r15d
	jmp	.LBB9_59
.LBB9_44:
	leaq	152(%rsp), %rdi
	callq	hipEventCreate
	testl	%eax, %eax
	jne	.LBB9_45
# %bb.46:
	leaq	144(%rsp), %rdi
	callq	hipEventCreate
	testl	%eax, %eax
	jne	.LBB9_45
# %bb.47:
	xorl	%r15d, %r15d
	leaq	20(%rsp), %r13
	movl	$.L.str.10, %edi
	movq	%r13, %rsi
	xorl	%eax, %eax
	callq	__isoc23_scanf
	cmpl	$1, %eax
	jne	.LBB9_59
# %bb.48:
	cmpl	$0, 20(%rsp)
	js	.LBB9_59
# %bb.49:                               # %.lr.ph94
	leaq	112(%rsp), %rbp
	movabsq	$4294967296, %r12               # imm = 0x100000000
	leaq	160(%rsp), %rbx
	leaq	108(%rsp), %r14
	.p2align	4, 0x90
.LBB9_50:                               # =>This Loop Header: Depth=1
                                        #     Child Loop BB9_52 Depth 2
	leaq	152(%rsp), %rax
	movq	%rax, 112(%rsp)
	leaq	24(%rsp), %rax
	movq	%rax, 120(%rsp)
	movq	%r13, 128(%rsp)
	leaq	144(%rsp), %rax
	movq	%rax, 136(%rsp)
	movq	%rbp, %rdi
	movl	$5, %esi
	callq	_ZZ4mainENKUliE0_clEi
	movq	%rbp, %rdi
	movl	$5, %esi
	callq	_ZZ4mainENKUliE0_clEi
	movss	%xmm0, 104(%rsp)                # 4-byte Spill
	movl	$.Lstr, %edi
	callq	puts@PLT
	movq	stdout(%rip), %rdi
	callq	fflush
	movq	%r12, 160(%rsp)
	.p2align	4, 0x90
.LBB9_52:                               # %.lr.ph
                                        #   Parent Loop BB9_50 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	movl	$1, %esi
	movq	%rbx, %rdi
	xorl	%edx, %edx
	callq	poll
	testl	%eax, %eax
	jne	.LBB9_53
# %bb.51:                               # %.lr.ph
                                        #   in Loop: Header=BB9_52 Depth=2
	movq	%rbp, %rdi
	movl	$4, %esi
	callq	_ZZ4mainENKUliE0_clEi
	jmp	.LBB9_52
	.p2align	4, 0x90
.LBB9_53:                               # %._crit_edge
                                        #   in Loop: Header=BB9_50 Depth=1
	movl	$.L.str.10, %edi
	movq	%r14, %rsi
	xorl	%eax, %eax
	callq	__isoc23_scanf
	cmpl	$1, %eax
	jne	.LBB9_54
# %bb.55:                               #   in Loop: Header=BB9_50 Depth=1
	cmpl	$0, 108(%rsp)
	je	.LBB9_57
# %bb.56:                               #   in Loop: Header=BB9_50 Depth=1
	movss	.LCPI9_0(%rip), %xmm0           # xmm0 = mem[0],zero,zero,zero
	divss	104(%rsp), %xmm0                # 4-byte Folded Reload
	cvttss2si	%xmm0, %r15d
	incl	%r15d
	movq	%rbp, %rdi
	movl	%r15d, %esi
	callq	_ZZ4mainENKUliE0_clEi
	cvtss2sd	%xmm0, %xmm0
	movl	$.L.str.12, %edi
	movl	%r15d, %esi
	movb	$1, %al
	callq	printf
	movq	stdout(%rip), %rdi
	callq	fflush
.LBB9_57:                               #   in Loop: Header=BB9_50 Depth=1
	xorl	%r15d, %r15d
	movl	$.L.str.10, %edi
	movq	%r13, %rsi
	xorl	%eax, %eax
	callq	__isoc23_scanf
	cmpl	$1, %eax
	jne	.LBB9_59
# %bb.58:                               #   in Loop: Header=BB9_50 Depth=1
	cmpl	$0, 20(%rsp)
	jns	.LBB9_50
	jmp	.LBB9_59
.LBB9_54:                               # %.thread87
	movl	$7, %r15d
	jmp	.LBB9_59
.LBB9_1:
	movq	stderr(%rip), %rbx
	movl	%eax, %edi
	callq	hipGetErrorString
	movl	$.L.str, %esi
	movq	%rbx, %rdi
	movl	$94, %edx
.LBB9_2:
	movq	%rax, %rcx
	xorl	%eax, %eax
	callq	fprintf
	movl	$2, %edi
	callq	exit
.LBB9_10:
	movq	stderr(%rip), %rbx
	movl	%eax, %edi
	callq	hipGetErrorString
	movl	$.L.str, %esi
	movq	%rbx, %rdi
	movl	$103, %edx
	jmp	.LBB9_2
.LBB9_7:
	movq	stderr(%rip), %rbx
	movl	%eax, %edi
	callq	hipGetErrorString
	movl	$.L.str, %esi
	movq	%rbx, %rdi
	movl	$87, %edx
	jmp	.LBB9_2
.LBB9_18:
	movq	stderr(%rip), %rbx
	movl	%eax, %edi
	callq	hipGetErrorString
	movl	$.L.str, %esi
	movq	%rbx, %rdi
	movl	$120, %edx
	jmp	.LBB9_2
.LBB9_45:
	movq	stderr(%rip), %rbx
	movl	%eax, %edi
	callq	hipGetErrorString
	movl	$.L.str, %esi
	movq	%rbx, %rdi
	movl	$125, %edx
	jmp	.LBB9_2
.Lfunc_end9:
	.size	main, .Lfunc_end9-main
	.cfi_endproc
                                        # -- End function
	.p2align	4, 0x90                         # -- Begin function _ZZ4mainENKUliE_clEi
	.type	_ZZ4mainENKUliE_clEi,@function
_ZZ4mainENKUliE_clEi:                   # @_ZZ4mainENKUliE_clEi
	.cfi_startproc
# %bb.0:
	pushq	%rbx
	.cfi_def_cfa_offset 16
	subq	$112, %rsp
	.cfi_def_cfa_offset 128
	.cfi_offset %rbx, -16
	cmpl	$7, %esi
	ja	.LBB10_23
# %bb.1:
	movq	%rdi, %rbx
	movl	%esi, %eax
	jmpq	*.LJTI10_0(,%rax,8)
.LBB10_2:
	movq	(%rbx), %rax
	movl	(%rax), %eax
	leal	511(%rax), %edi
	testl	%eax, %eax
	cmovnsl	%eax, %edi
	sarl	$9, %edi
	movabsq	$4294967296, %rdx               # imm = 0x100000000
	orq	%rdx, %rdi
	orq	$512, %rdx                      # imm = 0x200
	movl	$1, %esi
	movl	$1, %ecx
	xorl	%r8d, %r8d
	xorl	%r9d, %r9d
	callq	__hipPushCallConfiguration
	testl	%eax, %eax
	jne	.LBB10_6
# %bb.3:
	movq	8(%rbx), %rax
	movq	16(%rbx), %rcx
	movq	(%rax), %rax
	movq	(%rcx), %rcx
	movq	24(%rbx), %rdx
	movq	(%rdx), %rdx
	movq	%rax, 24(%rsp)
	movq	%rcx, 16(%rsp)
	movq	%rdx, (%rsp)
	leaq	24(%rsp), %rax
	movq	%rax, 80(%rsp)
	leaq	16(%rsp), %rax
	movq	%rax, 88(%rsp)
	movq	%rsp, %rax
	movq	%rax, 96(%rsp)
	leaq	32(%rsp), %rdi
	leaq	48(%rsp), %rsi
	leaq	64(%rsp), %rdx
	leaq	72(%rsp), %rcx
	callq	__hipPopCallConfiguration
	movq	32(%rsp), %rsi
	movl	40(%rsp), %edx
	movq	48(%rsp), %rcx
	movl	56(%rsp), %r8d
	leaq	80(%rsp), %r9
	movl	$mx0, %edi
	jmp	.LBB10_4
.LBB10_15:
	movq	(%rbx), %rax
	movl	(%rax), %eax
	leal	7(%rax), %edi
	testl	%eax, %eax
	cmovnsl	%eax, %edi
	sarl	$3, %edi
	movabsq	$4294967296, %rdx               # imm = 0x100000000
	orq	%rdx, %rdi
	orq	$256, %rdx                      # imm = 0x100
	movl	$1, %esi
	movl	$1, %ecx
	xorl	%r8d, %r8d
	xorl	%r9d, %r9d
	callq	__hipPushCallConfiguration
	testl	%eax, %eax
	jne	.LBB10_6
# %bb.16:
	movq	24(%rbx), %rax
	movq	32(%rbx), %rcx
	movq	(%rcx), %rcx
	movq	(%rax), %rax
	movq	%rcx, 24(%rsp)
	movq	%rax, 16(%rsp)
	leaq	24(%rsp), %rax
	movq	%rax, 80(%rsp)
	leaq	16(%rsp), %rax
	movq	%rax, 88(%rsp)
	leaq	32(%rsp), %rdi
	leaq	48(%rsp), %rsi
	movq	%rsp, %rdx
	leaq	64(%rsp), %rcx
	callq	__hipPopCallConfiguration
	movq	32(%rsp), %rsi
	movl	40(%rsp), %edx
	movq	48(%rsp), %rcx
	movl	56(%rsp), %r8d
	leaq	80(%rsp), %r9
	movl	$quant1, %edi
	jmp	.LBB10_14
.LBB10_10:
	movq	(%rbx), %rax
	movl	(%rax), %eax
	leal	511(%rax), %edi
	testl	%eax, %eax
	cmovnsl	%eax, %edi
	sarl	$9, %edi
	movabsq	$4294967296, %rdx               # imm = 0x100000000
	orq	%rdx, %rdi
	orq	$512, %rdx                      # imm = 0x200
	movl	$1, %esi
	movl	$1, %ecx
	xorl	%r8d, %r8d
	xorl	%r9d, %r9d
	callq	__hipPushCallConfiguration
	testl	%eax, %eax
	jne	.LBB10_6
# %bb.11:
	movq	8(%rbx), %rax
	movq	16(%rbx), %rcx
	movq	(%rax), %rax
	movq	(%rcx), %rcx
	movq	24(%rbx), %rdx
	movq	(%rdx), %rdx
	movq	%rax, 24(%rsp)
	movq	%rcx, 16(%rsp)
	movq	%rdx, (%rsp)
	leaq	24(%rsp), %rax
	movq	%rax, 80(%rsp)
	leaq	16(%rsp), %rax
	movq	%rax, 88(%rsp)
	movq	%rsp, %rax
	movq	%rax, 96(%rsp)
	leaq	32(%rsp), %rdi
	leaq	48(%rsp), %rsi
	leaq	64(%rsp), %rdx
	leaq	72(%rsp), %rcx
	callq	__hipPopCallConfiguration
	movq	32(%rsp), %rsi
	movl	40(%rsp), %edx
	movq	48(%rsp), %rcx
	movl	56(%rsp), %r8d
	leaq	80(%rsp), %r9
	movl	$mx2, %edi
	jmp	.LBB10_4
.LBB10_12:
	movq	(%rbx), %rax
	movl	(%rax), %eax
	leal	7(%rax), %edi
	testl	%eax, %eax
	cmovnsl	%eax, %edi
	sarl	$3, %edi
	movabsq	$4294967296, %rdx               # imm = 0x100000000
	orq	%rdx, %rdi
	orq	$256, %rdx                      # imm = 0x100
	movl	$1, %esi
	movl	$1, %ecx
	xorl	%r8d, %r8d
	xorl	%r9d, %r9d
	callq	__hipPushCallConfiguration
	testl	%eax, %eax
	jne	.LBB10_6
# %bb.13:
	movq	24(%rbx), %rax
	movq	32(%rbx), %rcx
	movq	(%rcx), %rcx
	movq	(%rax), %rax
	movq	%rcx, 24(%rsp)
	movq	%rax, 16(%rsp)
	leaq	24(%rsp), %rax
	movq	%rax, 80(%rsp)
	leaq	16(%rsp), %rax
	movq	%rax, 88(%rsp)
	leaq	32(%rsp), %rdi
	leaq	48(%rsp), %rsi
	movq	%rsp, %rdx
	leaq	64(%rsp), %rcx
	callq	__hipPopCallConfiguration
	movq	32(%rsp), %rsi
	movl	40(%rsp), %edx
	movq	48(%rsp), %rcx
	movl	56(%rsp), %r8d
	leaq	80(%rsp), %r9
	movl	$quant0, %edi
.LBB10_14:
	pushq	64(%rsp)
	.cfi_adjust_cfa_offset 8
	pushq	8(%rsp)
	.cfi_adjust_cfa_offset 8
	jmp	.LBB10_5
.LBB10_21:
	.cfi_def_cfa_offset 128
	movq	(%rbx), %rax
	movl	(%rax), %eax
	leal	255(%rax), %edi
	testl	%eax, %eax
	cmovnsl	%eax, %edi
	sarl	$8, %edi
	movabsq	$4294967296, %rdx               # imm = 0x100000000
	orq	%rdx, %rdi
	orq	$256, %rdx                      # imm = 0x100
	movl	$1, %esi
	movl	$1, %ecx
	xorl	%r8d, %r8d
	xorl	%r9d, %r9d
	callq	__hipPushCallConfiguration
	testl	%eax, %eax
	jne	.LBB10_6
# %bb.22:
	movq	24(%rbx), %rax
	movq	(%rax), %rax
	movq	%rax, 48(%rsp)
	leaq	48(%rsp), %rax
	movq	%rax, (%rsp)
	leaq	80(%rsp), %rdi
	leaq	32(%rsp), %rsi
	leaq	24(%rsp), %rdx
	leaq	16(%rsp), %rcx
	callq	__hipPopCallConfiguration
	movq	80(%rsp), %rsi
	movl	88(%rsp), %edx
	movq	32(%rsp), %rcx
	movl	40(%rsp), %r8d
	movq	%rsp, %r9
	movl	$unpack, %edi
	pushq	16(%rsp)
	.cfi_adjust_cfa_offset 8
	pushq	32(%rsp)
	.cfi_adjust_cfa_offset 8
	jmp	.LBB10_5
.LBB10_8:
	.cfi_def_cfa_offset 128
	movq	(%rbx), %rax
	movl	(%rax), %eax
	leal	511(%rax), %edi
	testl	%eax, %eax
	cmovnsl	%eax, %edi
	sarl	$9, %edi
	movabsq	$4294967296, %rdx               # imm = 0x100000000
	orq	%rdx, %rdi
	orq	$512, %rdx                      # imm = 0x200
	movl	$1, %esi
	movl	$1, %ecx
	xorl	%r8d, %r8d
	xorl	%r9d, %r9d
	callq	__hipPushCallConfiguration
	testl	%eax, %eax
	jne	.LBB10_6
# %bb.9:
	movq	8(%rbx), %rax
	movq	16(%rbx), %rcx
	movq	(%rax), %rax
	movq	(%rcx), %rcx
	movq	24(%rbx), %rdx
	movq	(%rdx), %rdx
	movq	%rax, 24(%rsp)
	movq	%rcx, 16(%rsp)
	movq	%rdx, (%rsp)
	leaq	24(%rsp), %rax
	movq	%rax, 80(%rsp)
	leaq	16(%rsp), %rax
	movq	%rax, 88(%rsp)
	movq	%rsp, %rax
	movq	%rax, 96(%rsp)
	leaq	32(%rsp), %rdi
	leaq	48(%rsp), %rsi
	leaq	64(%rsp), %rdx
	leaq	72(%rsp), %rcx
	callq	__hipPopCallConfiguration
	movq	32(%rsp), %rsi
	movl	40(%rsp), %edx
	movq	48(%rsp), %rcx
	movl	56(%rsp), %r8d
	leaq	80(%rsp), %r9
	movl	$mx1, %edi
	jmp	.LBB10_4
.LBB10_17:
	movq	(%rbx), %rax
	movl	(%rax), %eax
	leal	127(%rax), %edi
	testl	%eax, %eax
	cmovnsl	%eax, %edi
	sarl	$7, %edi
	movabsq	$4294967296, %rdx               # imm = 0x100000000
	orq	%rdx, %rdi
	orq	$512, %rdx                      # imm = 0x200
	movl	$1, %esi
	movl	$1, %ecx
	xorl	%r8d, %r8d
	xorl	%r9d, %r9d
	callq	__hipPushCallConfiguration
	testl	%eax, %eax
	jne	.LBB10_6
# %bb.18:
	movq	40(%rbx), %rax
	movq	(%rax), %rax
	movq	16(%rbx), %rcx
	movq	24(%rbx), %rdx
	movq	(%rcx), %rcx
	movq	(%rdx), %rdx
	movq	%rax, 24(%rsp)
	movq	%rcx, 16(%rsp)
	movq	%rdx, (%rsp)
	leaq	24(%rsp), %rax
	movq	%rax, 80(%rsp)
	leaq	16(%rsp), %rax
	movq	%rax, 88(%rsp)
	movq	%rsp, %rax
	movq	%rax, 96(%rsp)
	leaq	32(%rsp), %rdi
	leaq	48(%rsp), %rsi
	leaq	64(%rsp), %rdx
	leaq	72(%rsp), %rcx
	callq	__hipPopCallConfiguration
	movq	32(%rsp), %rsi
	movl	40(%rsp), %edx
	movq	48(%rsp), %rcx
	movl	56(%rsp), %r8d
	leaq	80(%rsp), %r9
	movl	$vec0, %edi
	jmp	.LBB10_4
.LBB10_19:
	movq	(%rbx), %rax
	movl	(%rax), %eax
	leal	127(%rax), %edi
	testl	%eax, %eax
	cmovnsl	%eax, %edi
	sarl	$7, %edi
	movabsq	$4294967296, %rdx               # imm = 0x100000000
	orq	%rdx, %rdi
	orq	$256, %rdx                      # imm = 0x100
	movl	$1, %esi
	movl	$1, %ecx
	xorl	%r8d, %r8d
	xorl	%r9d, %r9d
	callq	__hipPushCallConfiguration
	testl	%eax, %eax
	jne	.LBB10_6
# %bb.20:
	movq	40(%rbx), %rax
	movq	(%rax), %rax
	movq	16(%rbx), %rcx
	movq	24(%rbx), %rdx
	movq	(%rcx), %rcx
	movq	(%rdx), %rdx
	movq	%rax, 24(%rsp)
	movq	%rcx, 16(%rsp)
	movq	%rdx, (%rsp)
	leaq	24(%rsp), %rax
	movq	%rax, 80(%rsp)
	leaq	16(%rsp), %rax
	movq	%rax, 88(%rsp)
	movq	%rsp, %rax
	movq	%rax, 96(%rsp)
	leaq	32(%rsp), %rdi
	leaq	48(%rsp), %rsi
	leaq	64(%rsp), %rdx
	leaq	72(%rsp), %rcx
	callq	__hipPopCallConfiguration
	movq	32(%rsp), %rsi
	movl	40(%rsp), %edx
	movq	48(%rsp), %rcx
	movl	56(%rsp), %r8d
	leaq	80(%rsp), %r9
	movl	$pair0, %edi
.LBB10_4:
	pushq	72(%rsp)
	.cfi_adjust_cfa_offset 8
	pushq	72(%rsp)
	.cfi_adjust_cfa_offset 8
.LBB10_5:
	callq	hipLaunchKernel
	addq	$16, %rsp
	.cfi_adjust_cfa_offset -16
.LBB10_6:
	callq	hipGetLastError
	testl	%eax, %eax
	jne	.LBB10_7
# %bb.24:
	addq	$112, %rsp
	.cfi_def_cfa_offset 16
	popq	%rbx
	.cfi_def_cfa_offset 8
	retq
.LBB10_7:
	.cfi_def_cfa_offset 128
	movq	stderr(%rip), %rbx
	movl	%eax, %edi
	callq	hipGetErrorString
	movl	$.L.str, %esi
	movq	%rbx, %rdi
	movl	$115, %edx
	movq	%rax, %rcx
	xorl	%eax, %eax
	callq	fprintf
	movl	$2, %edi
	callq	exit
.LBB10_23:
	movl	$5, %edi
	callq	exit
.Lfunc_end10:
	.size	_ZZ4mainENKUliE_clEi, .Lfunc_end10-_ZZ4mainENKUliE_clEi
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	3, 0x0
.LJTI10_0:
	.quad	.LBB10_2
	.quad	.LBB10_8
	.quad	.LBB10_10
	.quad	.LBB10_12
	.quad	.LBB10_15
	.quad	.LBB10_17
	.quad	.LBB10_19
	.quad	.LBB10_21
                                        # -- End function
	.text
	.p2align	4, 0x90                         # -- Begin function _ZZ4mainENKUliE0_clEi
	.type	_ZZ4mainENKUliE0_clEi,@function
_ZZ4mainENKUliE0_clEi:                  # @_ZZ4mainENKUliE0_clEi
	.cfi_startproc
# %bb.0:
	pushq	%rbp
	.cfi_def_cfa_offset 16
	pushq	%rbx
	.cfi_def_cfa_offset 24
	pushq	%rax
	.cfi_def_cfa_offset 32
	.cfi_offset %rbx, -24
	.cfi_offset %rbp, -16
	movl	%esi, %ebp
	movq	%rdi, %rbx
	movq	(%rdi), %rax
	movq	(%rax), %rdi
	xorl	%esi, %esi
	callq	hipEventRecord
	testl	%eax, %eax
	jne	.LBB11_4
# %bb.1:                                # %.preheader
	testl	%ebp, %ebp
	jle	.LBB11_2
	.p2align	4, 0x90
.LBB11_6:                               # =>This Inner Loop Header: Depth=1
	movq	8(%rbx), %rdi
	movq	16(%rbx), %rax
	movl	(%rax), %esi
	callq	_ZZ4mainENKUliE_clEi
	decl	%ebp
	jne	.LBB11_6
.LBB11_2:                               # %._crit_edge
	movq	24(%rbx), %rax
	movq	(%rax), %rdi
	xorl	%esi, %esi
	callq	hipEventRecord
	testl	%eax, %eax
	jne	.LBB11_3
# %bb.7:
	movq	24(%rbx), %rax
	movq	(%rax), %rdi
	callq	hipEventSynchronize
	testl	%eax, %eax
	jne	.LBB11_3
# %bb.8:
	movq	(%rbx), %rax
	movq	24(%rbx), %rcx
	movq	(%rax), %rsi
	movq	(%rcx), %rdx
	leaq	4(%rsp), %rdi
	callq	hipEventElapsedTime
	testl	%eax, %eax
	jne	.LBB11_3
# %bb.9:
	movss	4(%rsp), %xmm0                  # xmm0 = mem[0],zero,zero,zero
	addq	$8, %rsp
	.cfi_def_cfa_offset 24
	popq	%rbx
	.cfi_def_cfa_offset 16
	popq	%rbp
	.cfi_def_cfa_offset 8
	retq
.LBB11_3:
	.cfi_def_cfa_offset 32
	movq	stderr(%rip), %rbx
	movl	%eax, %edi
	callq	hipGetErrorString
	movl	$.L.str, %esi
	movq	%rbx, %rdi
	movl	$129, %edx
	jmp	.LBB11_5
.LBB11_4:
	movq	stderr(%rip), %rbx
	movl	%eax, %edi
	callq	hipGetErrorString
	movl	$.L.str, %esi
	movq	%rbx, %rdi
	movl	$128, %edx
.LBB11_5:
	movq	%rax, %rcx
	xorl	%eax, %eax
	callq	fprintf
	movl	$2, %edi
	callq	exit
.Lfunc_end11:
	.size	_ZZ4mainENKUliE0_clEi, .Lfunc_end11-_ZZ4mainENKUliE0_clEi
	.cfi_endproc
                                        # -- End function
	.p2align	4, 0x90                         # -- Begin function __hip_module_ctor
	.type	__hip_module_ctor,@function
__hip_module_ctor:                      # @__hip_module_ctor
	.cfi_startproc
# %bb.0:
	pushq	%rbx
	.cfi_def_cfa_offset 16
	subq	$32, %rsp
	.cfi_def_cfa_offset 48
	.cfi_offset %rbx, -16
	movq	__hip_gpubin_handle(%rip), %rbx
	testq	%rbx, %rbx
	jne	.LBB12_2
# %bb.1:
	movl	$__hip_fatbin_wrapper, %edi
	callq	__hipRegisterFatBinary
	movq	%rax, %rbx
	movq	%rax, __hip_gpubin_handle(%rip)
.LBB12_2:
	xorps	%xmm0, %xmm0
	movups	%xmm0, 16(%rsp)
	movups	%xmm0, (%rsp)
	movl	$mx0, %esi
	movl	$.L__unnamed_1, %edx
	movl	$.L__unnamed_1, %ecx
	movq	%rbx, %rdi
	movl	$-1, %r8d
	xorl	%r9d, %r9d
	callq	__hipRegisterFunction
	xorps	%xmm0, %xmm0
	movups	%xmm0, 16(%rsp)
	movups	%xmm0, (%rsp)
	movl	$mx1, %esi
	movl	$.L__unnamed_2, %edx
	movl	$.L__unnamed_2, %ecx
	movq	%rbx, %rdi
	movl	$-1, %r8d
	xorl	%r9d, %r9d
	callq	__hipRegisterFunction
	xorps	%xmm0, %xmm0
	movups	%xmm0, 16(%rsp)
	movups	%xmm0, (%rsp)
	movl	$mx2, %esi
	movl	$.L__unnamed_3, %edx
	movl	$.L__unnamed_3, %ecx
	movq	%rbx, %rdi
	movl	$-1, %r8d
	xorl	%r9d, %r9d
	callq	__hipRegisterFunction
	xorps	%xmm0, %xmm0
	movups	%xmm0, 16(%rsp)
	movups	%xmm0, (%rsp)
	movl	$vec0, %esi
	movl	$.L__unnamed_4, %edx
	movl	$.L__unnamed_4, %ecx
	movq	%rbx, %rdi
	movl	$-1, %r8d
	xorl	%r9d, %r9d
	callq	__hipRegisterFunction
	xorps	%xmm0, %xmm0
	movups	%xmm0, 16(%rsp)
	movups	%xmm0, (%rsp)
	movl	$pair0, %esi
	movl	$.L__unnamed_5, %edx
	movl	$.L__unnamed_5, %ecx
	movq	%rbx, %rdi
	movl	$-1, %r8d
	xorl	%r9d, %r9d
	callq	__hipRegisterFunction
	xorps	%xmm0, %xmm0
	movups	%xmm0, 16(%rsp)
	movups	%xmm0, (%rsp)
	movl	$quant0, %esi
	movl	$.L__unnamed_6, %edx
	movl	$.L__unnamed_6, %ecx
	movq	%rbx, %rdi
	movl	$-1, %r8d
	xorl	%r9d, %r9d
	callq	__hipRegisterFunction
	xorps	%xmm0, %xmm0
	movups	%xmm0, 16(%rsp)
	movups	%xmm0, (%rsp)
	movl	$quant1, %esi
	movl	$.L__unnamed_7, %edx
	movl	$.L__unnamed_7, %ecx
	movq	%rbx, %rdi
	movl	$-1, %r8d
	xorl	%r9d, %r9d
	callq	__hipRegisterFunction
	xorps	%xmm0, %xmm0
	movups	%xmm0, 16(%rsp)
	movups	%xmm0, (%rsp)
	movl	$unpack, %esi
	movl	$.L__unnamed_8, %edx
	movl	$.L__unnamed_8, %ecx
	movq	%rbx, %rdi
	movl	$-1, %r8d
	xorl	%r9d, %r9d
	callq	__hipRegisterFunction
	movl	$__hip_module_dtor, %edi
	addq	$32, %rsp
	.cfi_def_cfa_offset 16
	popq	%rbx
	.cfi_def_cfa_offset 8
	jmp	atexit                          # TAILCALL
.Lfunc_end12:
	.size	__hip_module_ctor, .Lfunc_end12-__hip_module_ctor
	.cfi_endproc
                                        # -- End function
	.p2align	4, 0x90                         # -- Begin function __hip_module_dtor
	.type	__hip_module_dtor,@function
__hip_module_dtor:                      # @__hip_module_dtor
	.cfi_startproc
# %bb.0:
	movq	__hip_gpubin_handle(%rip), %rdi
	testq	%rdi, %rdi
	je	.LBB13_2
# %bb.1:
	pushq	%rax
	.cfi_def_cfa_offset 16
	callq	__hipUnregisterFatBinary
	movq	$0, __hip_gpubin_handle(%rip)
	addq	$8, %rsp
	.cfi_def_cfa_offset 8
.LBB13_2:
	retq
.Lfunc_end13:
	.size	__hip_module_dtor, .Lfunc_end13-__hip_module_dtor
	.cfi_endproc
                                        # -- End function
	.type	mx0,@object                     # @mx0
	.section	.rodata,"a",@progbits
	.globl	mx0
	.p2align	3, 0x0
mx0:
	.quad	__device_stub__mx0
	.size	mx0, 8

	.type	mx1,@object                     # @mx1
	.globl	mx1
	.p2align	3, 0x0
mx1:
	.quad	__device_stub__mx1
	.size	mx1, 8

	.type	mx2,@object                     # @mx2
	.globl	mx2
	.p2align	3, 0x0
mx2:
	.quad	__device_stub__mx2
	.size	mx2, 8

	.type	vec0,@object                    # @vec0
	.globl	vec0
	.p2align	3, 0x0
vec0:
	.quad	__device_stub__vec0
	.size	vec0, 8

	.type	pair0,@object                   # @pair0
	.globl	pair0
	.p2align	3, 0x0
pair0:
	.quad	__device_stub__pair0
	.size	pair0, 8

	.type	quant0,@object                  # @quant0
	.globl	quant0
	.p2align	3, 0x0
quant0:
	.quad	__device_stub__quant0
	.size	quant0, 8

	.type	quant1,@object                  # @quant1
	.globl	quant1
	.p2align	3, 0x0
quant1:
	.quad	__device_stub__quant1
	.size	quant1, 8

	.type	unpack,@object                  # @unpack
	.globl	unpack
	.p2align	3, 0x0
unpack:
	.quad	__device_stub__unpack
	.size	unpack, 8

	.type	.L.str,@object                  # @.str
	.section	.rodata.str1.1,"aMS",@progbits,1
.L.str:
	.asciz	"%d %s\n"
	.size	.L.str, 7

	.type	.L.str.1,@object                # @.str.1
.L.str.1:
	.asciz	"rb"
	.size	.L.str.1, 3

	.type	.L.str.2,@object                # @.str.2
.L.str.2:
	.asciz	"gfx90a"
	.size	.L.str.2, 7

	.type	.L.str.3,@object                # @.str.3
.L.str.3:
	.asciz	"MI210"
	.size	.L.str.3, 6

	.type	.L.str.4,@object                # @.str.4
.L.str.4:
	.asciz	"w.bin"
	.size	.L.str.4, 6

	.type	.L.str.5,@object                # @.str.5
.L.str.5:
	.asciz	"a.bin"
	.size	.L.str.5, 6

	.type	.L.str.6,@object                # @.str.6
.L.str.6:
	.asciz	"x.bin"
	.size	.L.str.6, 6

	.type	.L.str.7,@object                # @.str.7
.L.str.7:
	.asciz	"m.bin"
	.size	.L.str.7, 6

	.type	.L.str.8,@object                # @.str.8
.L.str.8:
	.asciz	"out%d.bin"
	.size	.L.str.8, 10

	.type	.L.str.9,@object                # @.str.9
.L.str.9:
	.asciz	"wb"
	.size	.L.str.9, 3

	.type	.L.str.10,@object               # @.str.10
.L.str.10:
	.asciz	"%d"
	.size	.L.str.10, 3

	.type	.L.str.12,@object               # @.str.12
.L.str.12:
	.asciz	"%d %.8f\n"
	.size	.L.str.12, 9

	.type	.L__unnamed_1,@object           # @0
.L__unnamed_1:
	.asciz	"mx0"
	.size	.L__unnamed_1, 4

	.type	.L__unnamed_2,@object           # @1
.L__unnamed_2:
	.asciz	"mx1"
	.size	.L__unnamed_2, 4

	.type	.L__unnamed_3,@object           # @2
.L__unnamed_3:
	.asciz	"mx2"
	.size	.L__unnamed_3, 4

	.type	.L__unnamed_4,@object           # @3
.L__unnamed_4:
	.asciz	"vec0"
	.size	.L__unnamed_4, 5

	.type	.L__unnamed_5,@object           # @4
.L__unnamed_5:
	.asciz	"pair0"
	.size	.L__unnamed_5, 6

	.type	.L__unnamed_6,@object           # @5
.L__unnamed_6:
	.asciz	"quant0"
	.size	.L__unnamed_6, 7

	.type	.L__unnamed_7,@object           # @6
.L__unnamed_7:
	.asciz	"quant1"
	.size	.L__unnamed_7, 7

	.type	.L__unnamed_8,@object           # @7
.L__unnamed_8:
	.asciz	"unpack"
	.size	.L__unnamed_8, 7

	.type	.L__unnamed_9,@object           # @8
	.section	.hip_fatbin,"a",@progbits
	.p2align	12, 0x0
.L__unnamed_9:
	.asciz	"__CLANG_OFFLOAD_BUNDLE__\002\000\000\000\000\000\000\000\000\020\000\000\000\000\000\000\000\000\000\000\000\000\000\000\033\000\000\000\000\000\000\000host-x86_64-unknown-linux--\000\020\000\000\000\000\000\000@T\000\000\000\000\000\000\037\000\000\000\000\000\000\000hipv4-amdgcn-amd-amdhsa--gfx90a\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\177ELF\002\001\001@\003\000\000\000\000\000\000\000\003\000\340\000\001\000\000\000\000\000\000\000\000\000\000\000@\000\000\000\000\000\000\000@P\000\000\000\000\000\000?\005\000\000@\0008\000\t\000@\000\020\000\016\000\006\000\000\000\004\000\000\000@\000\000\000\000\000\000\000@\000\000\000\000\000\000\000@\000\000\000\000\000\000\000\370\001\000\000\000\000\000\000\370\001\000\000\000\000\000\000\b\000\000\000\000\000\000\000\001\000\000\000\004\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000@,\000\000\000\000\000\000@,\000\000\000\000\000\000\000\020\000\000\000\000\000\000\001\000\000\000\005\000\000\000\000-\000\000\000\000\000\000\000=\000\000\000\000\000\000\000=\000\000\000\000\000\000@\037\000\000\000\000\000\000@\037\000\000\000\000\000\000\000\020\000\000\000\000\000\000\001\000\000\000\006\000\000\000@L\000\000\000\000\000\000@l\000\000\000\000\000\000@l\000\000\000\000\000\000p\000\000\000\000\000\000\000\300\003\000\000\000\000\000\000\000\020\000\000\000\000\000\000\001\000\000\000\006\000\000\000\260L\000\000\000\000\000\000\260|\000\000\000\000\000\000\260|\000\000\000\000\000\000\000\000\000\000\000\000\000\000\001\000\000\000\000\000\000\000\000\020\000\000\000\000\000\000\002\000\000\000\006\000\000\000@L\000\000\000\000\000\000@l\000\000\000\000\000\000@l\000\000\000\000\000\000p\000\000\000\000\000\000\000p\000\000\000\000\000\000\000\b\000\000\000\000\000\000\000R\345td\004\000\000\000@L\000\000\000\000\000\000@l\000\000\000\000\000\000@l\000\000\000\000\000\000p\000\000\000\000\000\000\000\300\003\000\000\000\000\000\000\001\000\000\000\000\000\000\000Q\345td\006\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\004\000\000\000\004\000\000\0008\002\000\000\000\000\000\0008\002\000\000\000\000\000\0008\002\000\000\000\000\000\000\230$\000\000\000\000\000\000\230$\000\000\000\000\000\000\004\000\000\000\000\000\000\000\007\000\000\000\201$\000\000 \000\000\000AMDGPU\000\000\203\256amdhsa.kernels\230\336\000\022\253.agpr_count\000\245.args\334\000\020\204\256.address_space\246global\247.offset\000\245.size\b\253.value_kind\255global_buffer\204\256.address_space\246global\247.offset\b\245.size\b\253.value_kind\255global_buffer\204\256.address_space\246global\247.offset\020\245.size\b\253.value_kind\255global_buffer\203\247.offset\030\245.size\004\253.value_kind\264hidden_block_count_x\203\247.offset\034\245.size\004\253.value_kind\264hidden_block_count_y\203\247.offset \245.size\004\253.value_kind\264hidden_block_count_z\203\247.offset$\245.size\002\253.value_kind\263hidden_group_size_x\203\247.offset&\245.size\002\253.value_kind\263hidden_group_size_y\203\247.offset(\245.size\002\253.value_kind\263hidden_group_size_z\203\247.offset*\245.size\002\253.value_kind\262hidden_remainder_x\203\247.offset,\245.size\002\253.value_kind\262hidden_remainder_y\203\247.offset.\245.size\002\253.value_kind\262hidden_remainder_z\203\247.offset@\245.size\b\253.value_kind\266hidden_global_offset_x\203\247.offsetH\245.size\b\253.value_kind\266hidden_global_offset_y\203\247.offsetP\245.size\b\253.value_kind\266hidden_global_offset_z\203\247.offsetX\245.size\002\253.value_kind\260hidden_grid_dims\271.group_segment_fixed_size\000\266.kernarg_segment_align\b\265.kernarg_segment_size\315\001\030\251.language\250OpenCL C\261.language_version\222\002\000\270.max_flat_workgroup_size\315\002\000\245.name\243mx0\273.private_segment_fixed_size\000\253.sgpr_count\020\261.sgpr_spill_count\000\247.symbol\246mx0.kd\270.uniform_work_group_size\001\263.uses_dynamic_stack\302\253.vgpr_count)\261.vgpr_spill_count\000\257.wavefront_size@\336\000\022\253.agpr_count\000\245.args\334\000\020\204\256.address_space\246global\247.offset\000\245.size\b\253.value_kind\255global_buffer\204\256.address_space\246global\247.offset\b\245.size\b\253.value_kind\255global_buffer\204\256.address_space\246global\247.offset\020\245.size\b\253.value_kind\255global_buffer\203\247.offset\030\245.size\004\253.value_kind\264hidden_block_count_x\203\247.offset\034\245.size\004\253.value_kind\264hidden_block_count_y\203\247.offset \245.size\004\253.value_kind\264hidden_block_count_z\203\247.offset$\245.size\002\253.value_kind\263hidden_group_size_x\203\247.offset&\245.size\002\253.value_kind\263hidden_group_size_y\203\247.offset(\245.size\002\253.value_kind\263hidden_group_size_z\203\247.offset*\245.size\002\253.value_kind\262hidden_remainder_x\203\247.offset,\245.size\002\253.value_kind\262hidden_remainder_y\203\247.offset.\245.size\002\253.value_kind\262hidden_remainder_z\203\247.offset@\245.size\b\253.value_kind\266hidden_global_offset_x\203\247.offsetH\245.size\b\253.value_kind\266hidden_global_offset_y\203\247.offsetP\245.size\b\253.value_kind\266hidden_global_offset_z\203\247.offsetX\245.size\002\253.value_kind\260hidden_grid_dims\271.group_segment_fixed_size\000\266.kernarg_segment_align\b\265.kernarg_segment_size\315\001\030\251.language\250OpenCL C\261.language_version\222\002\000\270.max_flat_workgroup_size\315\002\000\245.name\243mx1\273.private_segment_fixed_size\000\253.sgpr_count\020\261.sgpr_spill_count\000\247.symbol\246mx1.kd\270.uniform_work_group_size\001\263.uses_dynamic_stack\302\253.vgpr_count&\261.vgpr_spill_count\000\257.wavefront_size@\336\000\022\253.agpr_count\000\245.args\334\000\020\204\256.address_space\246global\247.offset\000\245.size\b\253.value_kind\255global_buffer\204\256.address_space\246global\247.offset\b\245.size\b\253.value_kind\255global_buffer\204\256.address_space\246global\247.offset\020\245.size\b\253.value_kind\255global_buffer\203\247.offset\030\245.size\004\253.value_kind\264hidden_block_count_x\203\247.offset\034\245.size\004\253.value_kind\264hidden_block_count_y\203\247.offset \245.size\004\253.value_kind\264hidden_block_count_z\203\247.offset$\245.size\002\253.value_kind\263hidden_group_size_x\203\247.offset&\245.size\002\253.value_kind\263hidden_group_size_y\203\247.offset(\245.size\002\253.value_kind\263hidden_group_size_z\203\247.offset*\245.size\002\253.value_kind\262hidden_remainder_x\203\247.offset,\245.size\002\253.value_kind\262hidden_remainder_y\203\247.offset.\245.size\002\253.value_kind\262hidden_remainder_z\203\247.offset@\245.size\b\253.value_kind\266hidden_global_offset_x\203\247.offsetH\245.size\b\253.value_kind\266hidden_global_offset_y\203\247.offsetP\245.size\b\253.value_kind\266hidden_global_offset_z\203\247.offsetX\245.size\002\253.value_kind\260hidden_grid_dims\271.group_segment_fixed_size\000\266.kernarg_segment_align\b\265.kernarg_segment_size\315\001\030\251.language\250OpenCL C\261.language_version\222\002\000\270.max_flat_workgroup_size\315\002\000\245.name\243mx2\273.private_segment_fixed_size\000\253.sgpr_count\020\261.sgpr_spill_count\000\247.symbol\246mx2.kd\270.uniform_work_group_size\001\263.uses_dynamic_stack\302\253.vgpr_count$\261.vgpr_spill_count\000\257.wavefront_size@\336\000\022\253.agpr_count\000\245.args\334\000\020\204\256.address_space\246global\247.offset\000\245.size\b\253.value_kind\255global_buffer\204\256.address_space\246global\247.offset\b\245.size\b\253.value_kind\255global_buffer\204\256.address_space\246global\247.offset\020\245.size\b\253.value_kind\255global_buffer\203\247.offset\030\245.size\004\253.value_kind\264hidden_block_count_x\203\247.offset\034\245.size\004\253.value_kind\264hidden_block_count_y\203\247.offset \245.size\004\253.value_kind\264hidden_block_count_z\203\247.offset$\245.size\002\253.value_kind\263hidden_group_size_x\203\247.offset&\245.size\002\253.value_kind\263hidden_group_size_y\203\247.offset(\245.size\002\253.value_kind\263hidden_group_size_z\203\247.offset*\245.size\002\253.value_kind\262hidden_remainder_x\203\247.offset,\245.size\002\253.value_kind\262hidden_remainder_y\203\247.offset.\245.size\002\253.value_kind\262hidden_remainder_z\203\247.offset@\245.size\b\253.value_kind\266hidden_global_offset_x\203\247.offsetH\245.size\b\253.value_kind\266hidden_global_offset_y\203\247.offsetP\245.size\b\253.value_kind\266hidden_global_offset_z\203\247.offsetX\245.size\002\253.value_kind\260hidden_grid_dims\271.group_segment_fixed_size\000\266.kernarg_segment_align\b\265.kernarg_segment_size\315\001\030\251.language\250OpenCL C\261.language_version\222\002\000\270.max_flat_workgroup_size\315\002\000\245.name\244vec0\273.private_segment_fixed_size\000\253.sgpr_count\016\261.sgpr_spill_count\000\247.symbol\247vec0.kd\270.uniform_work_group_size\001\263.uses_dynamic_stack\302\253.vgpr_count\020\261.vgpr_spill_count\000\257.wavefront_size@\336\000\022\253.agpr_count\000\245.args\334\000\020\204\256.address_space\246global\247.offset\000\245.size\b\253.value_kind\255global_buffer\204\256.address_space\246global\247.offset\b\245.size\b\253.value_kind\255global_buffer\204\256.address_space\246global\247.offset\020\245.size\b\253.value_kind\255global_buffer\203\247.offset\030\245.size\004\253.value_kind\264hidden_block_count_x\203\247.offset\034\245.size\004\253.value_kind\264hidden_block_count_y\203\247.offset \245.size\004\253.value_kind\264hidden_block_count_z\203\247.offset$\245.size\002\253.value_kind\263hidden_group_size_x\203\247.offset&\245.size\002\253.value_kind\263hidden_group_size_y\203\247.offset(\245.size\002\253.value_kind\263hidden_group_size_z\203\247.offset*\245.size\002\253.value_kind\262hidden_remainder_x\203\247.offset,\245.size\002\253.value_kind\262hidden_remainder_y\203\247.offset.\245.size\002\253.value_kind\262hidden_remainder_z\203\247.offset@\245.size\b\253.value_kind\266hidden_global_offset_x\203\247.offsetH\245.size\b\253.value_kind\266hidden_global_offset_y\203\247.offsetP\245.size\b\253.value_kind\266hidden_global_offset_z\203\247.offsetX\245.size\002\253.value_kind\260hidden_grid_dims\271.group_segment_fixed_size\000\266.kernarg_segment_align\b\265.kernarg_segment_size\315\001\030\251.language\250OpenCL C\261.language_version\222\002\000\270.max_flat_workgroup_size\315\001\000\245.name\245pair0\273.private_segment_fixed_size\000\253.sgpr_count\016\261.sgpr_spill_count\000\247.symbol\250pair0.kd\270.uniform_work_group_size\001\263.uses_dynamic_stack\302\253.vgpr_count\022\261.vgpr_spill_count\000\257.wavefront_size@\336\000\022\253.agpr_count\000\245.args\237\204\256.address_space\246global\247.offset\000\245.size\b\253.value_kind\255global_buffer\204\256.address_space\246global\247.offset\b\245.size\b\253.value_kind\255global_buffer\203\247.offset\020\245.size\004\253.value_kind\264hidden_block_count_x\203\247.offset\024\245.size\004\253.value_kind\264hidden_block_count_y\203\247.offset\030\245.size\004\253.value_kind\264hidden_block_count_z\203\247.offset\034\245.size\002\253.value_kind\263hidden_group_size_x\203\247.offset\036\245.size\002\253.value_kind\263hidden_group_size_y\203\247.offset \245.size\002\253.value_kind\263hidden_group_size_z\203\247.offset\"\245.size\002\253.value_kind\262hidden_remainder_x\203\247.offset$\245.size\002\253.value_kind\262hidden_remainder_y\203\247.offset&\245.size\002\253.value_kind\262hidden_remainder_z\203\247.offset8\245.size\b\253.value_kind\266hidden_global_offset_x\203\247.offset@\245.size\b\253.value_kind\266hidden_global_offset_y\203\247.offsetH\245.size\b\253.value_kind\266hidden_global_offset_z\203\247.offsetP\245.size\002\253.value_kind\260hidden_grid_dims\271.group_segment_fixed_size\000\266.kernarg_segment_align\b\265.kernarg_segment_size\315\001\020\251.language\250OpenCL C\261.language_version\222\002\000\270.max_flat_workgroup_size\315\001\000\245.name\246quant0\273.private_segment_fixed_size\000\253.sgpr_count\f\261.sgpr_spill_count\000\247.symbol\251quant0.kd\270.uniform_work_group_size\001\263.uses_dynamic_stack\302\253.vgpr_count\t\261.vgpr_spill_count\000\257.wavefront_size@\336\000\022\253.agpr_count\000\245.args\237\204\256.address_space\246global\247.offset\000\245.size\b\253.value_kind\255global_buffer\204\256.address_space\246global\247.offset\b\245.size\b\253.value_kind\255global_buffer\203\247.offset\020\245.size\004\253.value_kind\264hidden_block_count_x\203\247.offset\024\245.size\004\253.value_kind\264hidden_block_count_y\203\247.offset\030\245.size\004\253.value_kind\264hidden_block_count_z\203\247.offset\034\245.size\002\253.value_kind\263hidden_group_size_x\203\247.offset\036\245.size\002\253.value_kind\263hidden_group_size_y\203\247.offset \245.size\002\253.value_kind\263hidden_group_size_z\203\247.offset\"\245.size\002\253.value_kind\262hidden_remainder_x\203\247.offset$\245.size\002\253.value_kind\262hidden_remainder_y\203\247.offset&\245.size\002\253.value_kind\262hidden_remainder_z\203\247.offset8\245.size\b\253.value_kind\266hidden_global_offset_x\203\247.offset@\245.size\b\253.value_kind\266hidden_global_offset_y\203\247.offsetH\245.size\b\253.value_kind\266hidden_global_offset_z\203\247.offsetP\245.size\002\253.value_kind\260hidden_grid_dims\271.group_segment_fixed_size\000\266.kernarg_segment_align\b\265.kernarg_segment_size\315\001\020\251.language\250OpenCL C\261.language_version\222\002\000\270.max_flat_workgroup_size\315\001\000\245.name\246quant1\273.private_segment_fixed_size\000\253.sgpr_count\f\261.sgpr_spill_count\000\247.symbol\251quant1.kd\270.uniform_work_group_size\001\263.uses_dynamic_stack\302\253.vgpr_count\t\261.vgpr_spill_count\000\257.wavefront_size@\336\000\022\253.agpr_count\000\245.args\236\204\256.address_space\246global\247.offset\000\245.size\b\253.value_kind\255global_buffer\203\247.offset\b\245.size\004\253.value_kind\264hidden_block_count_x\203\247.offset\f\245.size\004\253.value_kind\264hidden_block_count_y\203\247.offset\020\245.size\004\253.value_kind\264hidden_block_count_z\203\247.offset\024\245.size\002\253.value_kind\263hidden_group_size_x\203\247.offset\026\245.size\002\253.value_kind\263hidden_group_size_y\203\247.offset\030\245.size\002\253.value_kind\263hidden_group_size_z\203\247.offset\032\245.size\002\253.value_kind\262hidden_remainder_x\203\247.offset\034\245.size\002\253.value_kind\262hidden_remainder_y\203\247.offset\036\245.size\002\253.value_kind\262hidden_remainder_z\203\247.offset0\245.size\b\253.value_kind\266hidden_global_offset_x\203\247.offset8\245.size\b\253.value_kind\266hidden_global_offset_y\203\247.offset@\245.size\b\253.value_kind\266hidden_global_offset_z\203\247.offsetH\245.size\002\253.value_kind\260hidden_grid_dims\271.group_segment_fixed_size\000\266.kernarg_segment_align\b\265.kernarg_segment_size\315\001\b\251.language\250OpenCL C\261.language_version\222\002\000\270.max_flat_workgroup_size\315\004\000\245.name\246unpack\273.private_segment_fixed_size\000\253.sgpr_count\013\261.sgpr_spill_count\000\247.symbol\251unpack.kd\270.uniform_work_group_size\001\263.uses_dynamic_stack\302\253.vgpr_count\017\261.vgpr_spill_count\000\257.wavefront_size@\255amdhsa.target\271amdgcn-amd-amdhsa--gfx90a\256amdhsa.version\222\001\002\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\020\000\000\000\021\003\006\000\200*\000\000\000\000\000\000@\000\000\000\000\000\000\000\027\000\000\000\022\003\007\000\000G\000\000\000\000\000\000\374\003\000\000\000\000\000\000'\000\000\000\021\003\006\000\000+\000\000\000\000\000\000@\000\000\000\000\000\000\000V\000\000\000\021\003\006\000\300+\000\000\000\000\000\000@\000\000\000\000\000\000\000g\000\000\000\021\003\006\000\000,\000\000\000\000\000\000@\000\000\000\000\000\000\000\033\000\000\000\021\003\006\000\300*\000\000\000\000\000\000@\000\000\000\000\000\000\000/\000\000\000\022\003\007\000\000M\000\000\000\000\000\000d\002\000\000\000\000\000\000\001\000\000\000\022\003\007\000\000=\000\000\000\000\000\000X\004\000\000\000\000\000\0005\000\000\000\021\003\006\000@+\000\000\000\000\000\000@\000\000\000\000\000\000\000>\000\000\000\022\003\007\000\000P\000\000\000\000\000\000\314\002\000\000\000\000\000\000q\000\000\000\021\000\n\000\260|\000\000\000\000\000\000\001\000\000\000\000\000\000\000\005\000\000\000\021\003\006\000@*\000\000\000\000\000\000@\000\000\000\000\000\000\000\f\000\000\000\022\003\007\000\000B\000\000\000\000\000\000\004\004\000\000\000\000\000\000\"\000\000\000\022\003\007\000\000K\000\000\000\000\000\000`\001\000\000\000\000\000\000E\000\000\000\021\003\006\000\200+\000\000\000\000\000\000@\000\000\000\000\000\000\000O\000\000\000\022\003\007\000\000S\000\000\000\000\000\000\300\002\000\000\000\000\000\000`\000\000\000\022\003\007\000\000V\000\000\000\000\000\000@\002\000\000\000\000\000\000\004\000\000\000\001\000\000\000\004\000\000\000\032\000\000\000\215\001\000P\004\000\000\035\000\000\000\000\000\000\024\0008\000\004\302\004\000\000\b\030\000\211\220\002\000\000\000\001\000\000\000\006\000\000\000\b\000\000\000\f\000\000\0008~\270\016<\222\210\013\320C\313q\034\374\327\212\205\232?J\230\n\271\016\341\266 \020:\222\210\013\036)i\000\236:\362\027sd\363\321\326\361\267\016:\222\210\013\322~\237|\272o\327\212\236:\362\027\0072\320 \022\000\000\000\022\000\000\000\001\000\000\000\000\000\000\000\017\000\000\000\000\000\000\000\n\000\000\000\020\000\000\000\000\000\000\000\000\000\000\000\f\000\000\000\021\000\000\000\b\000\000\000\r\000\000\000\016\000\000\000\000\000\000\000\007\000\000\000\000\000\000\000\013\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\003\000\000\000\004\000\000\000\005\000\000\000\006\000\000\000\000\000\000\000\000\000\000\000\t\000\000\000\000\000\000\000\000\000\000\000\002\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000mx0\000mx0.kd\000mx1\000mx1.kd\000mx2\000mx2.kd\000vec0\000vec0.kd\000pair0\000pair0.kd\000quant0\000quant0.kd\000quant1\000quant1.kd\000unpack\000unpack.kd\000__hip_cuid_a774ff55a58db842\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\030\001\000\000\000\000\000\000\300\022\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\n\000\000\000E\000\257\000\214\000\000\000\t\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\030\001\000\000\000\000\000\000\200\027\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\t\000\000\000D\000\257\000\214\000\000\000\t\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\030\001\000\000\000\000\000\000@\034\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\b\000\000\000D\000\257\000\214\000\000\000\t\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\030\001\000\000\000\000\000\000\000 \000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\003\000\000\000A\000\257\000\214\000\000\000\t\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\030\001\000\000\000\000\000\000\300!\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\004\000\000\000B\000\257\000\214\000\000\000\t\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\020\001\000\000\000\000\000\000\200$\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\002\000\000\000A\000\257\000\214\000\000\000\t\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\020\001\000\000\000\000\000\000@'\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\002\000\000\000A\000\257\000\214\000\000\000\t\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\b\001\000\000\000\000\000\000\000*\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\003\000\000\000A\000\257\000\214\000\000\000\t\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\214\277\002\002\n\300\000\000\000\000\000\000\214\277\202\000\002\300$\000\000\000\000\000\214\277\002\000\006\300\020\000\000\000\000\000\214\277\200\002\032~\000\000\214\277\r\003&~\000\000\214\277\b\002\004~\000\000\214\277\002\377\002\206\377\377\000\000\000\000\214\277\006\002\006\222\000\000\214\277\t\002\006~\000\000\214\277\006\000\030h\000\000\214\277\004\002\350\321\f#\t\004\000\000\214\277\001\200\\\334\004\000\177\000\000\000\214\277\000\200@\334\004\000\177\020\000\000\214\277\n\002\b~\000\000\214\277\013\002\n~\000\000\214\277\016\002\350\321\fI\021\004\000\000\214\277\000\200\\\334\016\000\177\004\000\000\214\277\020\200\\\334\016\000\177\b\000\000\214\277 \200P\334\016\000\177\021\000\000\214\277\377\000\202\276\004\006\b\f\000\000\214\277\377\002\034~\000\001\002\003\000\000\214\277\377\000\203\276\374\372\370\364\000\000\214\277\377\002\036~\000\377\376\375\000\000\214\277\377\002$~\000\000 \000\000\000\214\277\f\000\217\322\202\030\002\000\000\000\214\277\001\002(~\000\000\214\277\201\000, \000\000\214\277\377\000*&\007\007\007\007\000\000\214\277\204\000. \000\000\214\277\205\000\000 \000\000\214\277\377,,&\004\004\004\004\000\000\214\277\201\0022 \000\000\214\277\"\000\355\321\002\034V\004\000\000\214\277\025\000\355\321\003\036V\004\000\000\214\277\377..&\007\007\007\007\000\000\214\277\377\000\000&\004\004\004\004\000\000\214\277\377,,(\000\001\002\003\000\000\214\277\377\0020&\007\007\007\007\000\000\214\277\204\0024 \000\000\214\277\205\002\002 \000\000\214\277\37722&\004\004\004\004\000\000\214\277\377\000\000(\000\001\002\003\000\000\214\277&\000\355\321\002\034^\004\000\000\214\277\027\000\355\321\003\036^\004\000\000\214\277\025\000\355\321\025EZ\004\000\000\214\277\201\0048 \000\000\214\277#\000\355\321\002\034b\004\000\000\214\277\030\000\355\321\003\036b\004\000\000\214\277\37744&\007\007\007\007\000\000\214\277\377\002\002&\004\004\004\004\000\000\214\277\37722(\000\001\002\003\000\000\214\277\000\000\355\321\027M\002\004\000\000\214\277\025\013&r\000\000\214\277\377\0046&\007\007\007\007\000\000\214\277\204\004: \000\000\214\277\205\004\004 \000\000\214\277\37788&\004\004\004\004\000\000\214\277\377\002\002(\000\001\002\003\000\000\214\277'\000\355\321\002\034j\004\000\000\214\277\032\000\355\321\003\036j\004\000\000\214\277\026\000\355\321\030Gf\004\000\000\214\277\000\023&r\000\000\214\277\201\006> \000\000\214\277$\000\355\321\002\034n\004\000\000\214\277\033\000\355\321\003\036n\004\000\000\214\277\377::&\007\007\007\007\000\000\214\277\377\004\004&\004\004\004\004\000\000\214\277\37788(\000\001\002\003\000\000\214\277\001\000\355\321\032O\006\004\000\000\214\277\026\r&r\000\000\214\277\377\006<&\007\007\007\007\000\000\214\277\204\006@ \000\000\214\277\205\006\006 \000\000\214\277\377>>&\004\004\004\004\000\000\214\277\377\004\004(\000\001\002\003\000\000\214\277(\000\355\321\002\034v\004\000\000\214\277\035\000\355\321\003\036v\004\000\000\214\277\027\000\355\321\033Ir\004\000\000\214\277\001\025&r\000\000\214\277%\000\355\321\002\034z\004\000\000\214\277\036\000\355\321\003\036z\004\000\000\214\277\377@@&\007\007\007\007\000\000\214\277\377\006\006&\004\004\004\004\000\000\214\277\377>>(\000\001\002\003\000\000\214\277\002\000\355\321\035Q\n\004\000\000\214\277\027\017&r\000\000\214\277\377\006\006(\000\001\002\003\000\000\214\277\016\000\355\321\002\034\202\004\000\000\214\277\017\000\355\321\003\036\202\004\000\000\214\277\030\000\355\321\036K~\004\000\000\214\277\002\027&r\000\000\214\277\003\000\355\321\017\035\016\004\000\000\214\277\030\021&r\000\000\214\277\004\027\b~\000\000\214\277\003#&r\000\000\214\277\227 B$\000\000\214\277\360BB\n\000\000\214\277\200 \232}\000\000\214\277\023\013\000~\000\000\214\277\022C\002\000\000\000\214\277\001\t\002\n\000\000\214\277\001\001\004\n\000\000\214\277\000\030\0002\000\000\214\277\024\033\0028\000\000\214\277\000\200p\334\000\002\177\000\000\000\214\277\000\000\201\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\214\277\002\002\n\300\000\000\000\000\000\000\214\277\202\000\002\300$\000\000\000\000\000\214\277\002\000\006\300\020\000\000\000\000\000\214\277\377\000\204\276\374\372\370\364\000\000\214\277\200\002\032~\000\000\214\277\b\002\004~\000\000\214\277\002\377\002\206\377\377\000\000\000\000\214\277\006\002\006\222\000\000\214\277\t\002\006~\000\000\214\277\006\000\030h\000\000\214\277\004\002\350\321\f#\t\004\000\000\214\277\001\200\\\334\004\000\177\000\000\000\214\277\000\200@\334\004\000\177\020\000\000\214\277\n\002\b~\000\000\214\277\013\002\n~\000\000\214\277\016\002\350\321\fI\021\004\000\000\214\277\000\200\\\334\016\000\177\004\000\000\214\277\020\200\\\334\016\000\177\b\000\000\214\277 \200P\334\016\000\177\021\000\000\214\277\377\002\034~\000\001\002\003\000\000\214\277\377\000\203\276\004\006\b\f\000\000\214\277\377\002\036~\000\377\376\375\000\000\214\277\377\000\202\276\004\004\004\004\000\000\214\277\r\003&~\000\000\214\277\377\002$~\000\000 \000\000\000\214\277\f\000\217\322\202\030\002\000\000\000\214\277\001\002(~\000\000\214\277\377\000*&\007\007\007\007\000\000\214\277\201\000, \000\000\214\277\204\000. \000\000\214\277\205\000\000 \000\000\214\277\026\000\312\321\002,:\004\000\000\214\277\"\000\355\321\003\034V\004\000\000\214\277\025\000\355\321\004\036V\004\000\000\214\277\377..&\007\007\007\007\000\000\214\277\377\0020&\007\007\007\007\000\000\214\277\201\0022 \000\000\214\277\204\0024 \000\000\214\277\000\000\312\321\002\000:\004\000\000\214\277\025\000\355\321\025EZ\004\000\000\214\277\026\000\355\321\003\034^\004\000\000\214\277\027\000\355\321\004\036^\004\000\000\214\277\205\002\002 \000\000\214\277\031\000\312\321\0022:\004\000\000\214\277#\000\355\321\003\034b\004\000\000\214\277\030\000\355\321\004\036b\004\000\000\214\277\37744&\007\007\007\007\000\000\214\277\025\013&r\000\000\214\277\000\000\355\321\027-\002\004\000\000\214\277\377\0046&\007\007\007\007\000\000\214\277\201\0048 \000\000\214\277\204\004: \000\000\214\277\001\000\312\321\002\002:\004\000\000\214\277\030\000\355\321\030Gf\004\000\000\214\277\031\000\355\321\003\034j\004\000\000\214\277\032\000\355\321\004\036j\004\000\000\214\277\000\023&r\000\000\214\277\205\004\004 \000\000\214\277\034\000\312\321\0028:\004\000\000\214\277$\000\355\321\003\034n\004\000\000\214\277\033\000\355\321\004\036n\004\000\000\214\277\377::&\007\007\007\007\000\000\214\277\001\000\355\321\0323\006\004\000\000\214\277\030\r&r\000\000\214\277\377\006<&\007\007\007\007\000\000\214\277\204\006@ \000\000\214\277\002\000\312\321\002\004:\004\000\000\214\277\033\000\355\321\033Ir\004\000\000\214\277\034\000\355\321\003\034v\004\000\000\214\277\035\000\355\321\004\036v\004\000\000\214\277\001\025&r\000\000\214\277\201\006> \000\000\214\277\205\006\006 \000\000\214\277%\000\355\321\003\034z\004\000\000\214\277\036\000\355\321\004\036z\004\000\000\214\277\377@@&\007\007\007\007\000\000\214\277\002\000\355\321\0359\n\004\000\000\214\277\033\017&r\000\000\214\277\037\000\312\321\002>:\004\000\000\214\277\003\000\312\321\002\006:\004\000\000\214\277\036\000\355\321\036K~\004\000\000\214\277\016\000\355\321\003\034\202\004\000\000\214\277\017\000\355\321\004\036\202\004\000\000\214\277\002\027&r\000\000\214\277\003\000\355\321\017\035\016\004\000\000\214\277\036\021&r\000\000\214\277\004\027\b~\000\000\214\277\003#&r\000\000\214\277\227 B$\000\000\214\277\360BB\n\000\000\214\277\200 \232}\000\000\214\277\023\013\000~\000\000\214\277\022C\002\000\000\000\214\277\001\t\002\n\000\000\214\277\001\001\004\n\000\000\214\277\000\030\0002\000\000\214\277\024\033\0028\000\000\214\277\000\200p\334\000\002\177\000\000\000\214\277\000\000\201\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\214\277\002\002\n\300\000\000\000\000\000\000\214\277\202\000\002\300$\000\000\000\000\000\214\277\002\000\006\300\020\000\000\000\000\000\214\277\377\000\204\276\374\372\370\364\000\000\214\277\200\002\032~\000\000\214\277\b\002\004~\000\000\214\277\002\377\002\206\377\377\000\000\000\000\214\277\006\002\006\222\000\000\214\277\t\002\006~\000\000\214\277\006\000\030h\000\000\214\277\004\002\350\321\f#\t\004\000\000\214\277\001\200\\\334\004\000\177\000\000\000\214\277\000\200@\334\004\000\177\020\000\000\214\277\n\002\b~\000\000\214\277\013\002\n~\000\000\214\277\016\002\350\321\fI\021\004\000\000\214\277\000\200\\\334\016\000\177\004\000\000\214\277\020\200\\\334\016\000\177\b\000\000\214\277 \200P\334\016\000\177\021\000\000\214\277\377\002\034~\000\001\002\003\000\000\214\277\377\000\203\276\004\006\b\f\000\000\214\277\377\002\036~\000\377\376\375\000\000\214\277\377\000\202\276\004\004\004\004\000\000\214\277\r\003$~\000\000\214\277\377\000\205\276\000\000@\000\000\000\214\277\f\000\217\322\202\030\002\000\000\000\214\277\001\002&~\000\000\214\277\377\000(&\007\007\007\007\000\000\214\277\201\000* \000\000\214\277\204\000, \000\000\214\277\205\000\000 \000\000\214\277\025\000\312\321\002*:\004\000\000\214\277 \000\355\321\003\034R\004\000\000\214\277\024\000\355\321\004\036R\004\000\000\214\277\377,,&\007\007\007\007\000\000\214\277\377\002.&\007\007\007\007\000\000\214\277\201\0020 \000\000\214\277\204\0022 \000\000\214\277\000\000\312\321\002\000:\004\000\000\214\277\024\000\355\321\024AV\004\000\000\214\277\025\000\355\321\003\034Z\004\000\000\214\277\026\000\355\321\004\036Z\004\000\000\214\277\205\002\002 \000\000\214\277\030\000\312\321\0020:\004\000\000\214\277!\000\355\321\003\034^\004\000\000\214\277\027\000\355\321\004\036^\004\000\000\214\277\37722&\007\007\007\007\000\000\214\277\024\013$r\000\000\214\277\000\000\355\321\026+\002\004\000\000\214\277\377\0044&\007\007\007\007\000\000\214\277\201\0046 \000\000\214\277\204\0048 \000\000\214\277\001\000\312\321\002\002:\004\000\000\214\277\027\000\355\321\027Cb\004\000\000\214\277\030\000\355\321\003\034f\004\000\000\214\277\031\000\355\321\004\036f\004\000\000\214\277\000\023$r\000\000\214\277\205\004\004 \000\000\214\277\033\000\312\321\0026:\004\000\000\214\277\"\000\355\321\003\034j\004\000\000\214\277\032\000\355\321\004\036j\004\000\000\214\277\37788&\007\007\007\007\000\000\214\277\001\000\355\321\0311\006\004\000\000\214\277\027\r$r\000\000\214\277\377\006:&\007\007\007\007\000\000\214\277\204\006> \000\000\214\277\002\000\312\321\002\004:\004\000\000\214\277\032\000\355\321\032En\004\000\000\214\277\033\000\355\321\003\034r\004\000\000\214\277\034\000\355\321\004\036r\004\000\000\214\277\001\025$r\000\000\214\277\201\006< \000\000\214\277\205\006\006 \000\000\214\277#\000\355\321\003\034v\004\000\000\214\277\035\000\355\321\004\036v\004\000\000\214\277\377>>&\007\007\007\007\000\000\214\277\002\000\355\321\0347\n\004\000\000\214\277\032\017$r\000\000\214\277\036\000\312\321\002<:\004\000\000\214\277\003\000\312\321\002\006:\004\000\000\214\277\035\000\355\321\035Gz\004\000\000\214\277\016\000\355\321\003\034~\004\000\000\214\277\017\000\355\321\004\036~\004\000\000\214\277\002\027$r\000\000\214\277\003\000\355\321\017\035\016\004\000\000\214\277\035\021$r\000\000\214\277\004\027\b~\000\000\214\277\003#$r\000\000\214\277\227  $\000\000\214\277\005 \002\036\000\000\214\277\360\002\002\n\000\000\214\277\001\t\002\n\000\000\214\277\022\013\000~\000\000\214\277\001\001\004\n\000\000\214\277\000\030\0002\000\000\214\277\023\033\0028\000\000\214\277\000\200p\334\000\002\177\000\000\000\214\277\000\000\201\277\000\000\200\277\000\000\214\277\002\000\n\300\000\000\000\000\000\000\214\277\002\002\006\300\020\000\000\000\000\000\214\277\302\001\002\300$\000\000\000\000\000\214\277\000\002\004~\000\000\214\277\001\002\006~\000\000\214\277\007\377\000\206\377\377\000\000\000\000\214\277\006\000\006\222\000\000\214\277\006\000\000h\000\000\214\277\202\000\002 \000\000\214\277\203\000\f$\000\000\214\277\002\000\350\321\001E\t\004\000\000\214\277\230\f\020&\000\000\214\277\002\002\b~\000\000\214\277\003\002\n~\000\000\214\277\002\021\f2\000\000\214\277\200\006\0168\000\000\214\277\004\000\350\321\001I\021\004\000\000\214\277\004\021\0202\000\000\214\277\200\n\0228\000\000\214\277\004\200T\334\b\000\177\n\000\000\214\277\002\200T\334\006\000\177\f\000\000\214\277\000\200H\334\002\000\177\016\000\000\214\277\000\200P\334\004\000\177\017\000\000\214\277\200\002\002~\000\000\214\277\001\003\004~\000\000\214\277\000\000\217\322\202\000\002\000\000\000\214\277\t\002\n~\000\000\214\277\b\000\0002\000\000\214\277\005\003\0028\000\000\214\277\f\025\004r\000\000\214\277\016\027\006~\000\000\214\277\017\027\b~\000\000\214\277\r\027\004r\000\000\214\277\003\t\006\n\000\000\214\277\002\013\004~\000\000\214\277\003\005\004\n\000\000\214\277\000\200p\334\000\002\177\000\000\000\214\277\000\000\201\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\214\277\302\001\002\300$\000\000\000\000\000\214\277\002\000\n\300\000\000\000\000\000\000\214\277\002\002\006\300\020\000\000\000\000\000\214\277\200\002\n~\000\000\214\277\200\002\024~\000\000\214\277\007\377\004\206\377\377\000\000\000\000\214\277\006\004\006\222\000\000\214\277\006\000\bh\000\000\214\277\202\b\000 \000\000\214\277D\000\004\260\000\000\214\277\000\000\205\322\000\t\000\000\000\000\214\277\203\b\022&\000\000\214\277\001\002\002~\000\000\214\277\000\000\0002\000\000\214\277\200\002\0028\000\000\214\277\204\022\004$\000\000\214\277\202\b\020&\000\000\214\277\000\005\0002\000\000\214\277\200\002\0028\000\000\214\277\201\020\004$\000\000\214\277\000\005\f2\000\000\214\277\200\002\0168\000\000\214\277\000\200\\\334\006\000\177\000\000\000\214\277\201\022\224}\000\000\214\277j \200\276\000\000\214\277\003\000\210\277\000\000\214\277\020\200P\334\006\000\177\n\000\000\214\277~\000\376\207\000\000\214\277\002\002\f~\000\000\214\277\003\002\016~\000\000\214\277\201\b\026 \000\000\214\277\006\000\350\321\013I\031\004\000\000\214\277\204\b\026$\000\000\214\277\220\026\026&\000\000\214\277\006\027 2\000\000\214\277\200\016\"8\000\000\214\277\004\200\\\334\020\000\177\f\000\000\214\277\000\200P\334\006\000\177\013\000\000\214\277\202\020\f*\000\000\214\277\372\002\016~\000U\b\377\000\000\214\277\200\022\224}\000\000\214\277\200\002 ~\000\000\214\277\n\017\016\000\000\000\214\277\n\001\022\000\000\000\214\277\000\000\317\321\001\001\032\004\000\000\214\277\001\000\317\321\002\003\032\004\000\000\214\277\002\000\317\321\003\005\032\004\000\000\214\277\003\000\317\321\007\007\032\004\000\000\214\277\372\002\f~\tP\b\377\000\000\214\277\220\f\016 \000\000\214\277\200\020\224}\000\000\214\277\007\r\f\000\000\000\214\277\006\027\f~\000\000\214\277\000\031 r\000\000\214\277\001\033 r\000\000\214\277\002\035 r\000\000\214\277\013\027\016~\000\000\214\277\003\037 r\000\000\214\277\000\000\217\322\202\b\002\000\000\000\214\277\t\002\006~\000\000\214\277\007\r\b\n\000\000\214\277\020\013\004~\000\000\214\277\b\000\0002\000\000\214\277\003\003\0028\000\000\214\277\002\000\313\321\004\005\002\002\000\000\214\277\000\200p\334\000\002\177\000\000\000\214\277\000\000\201\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\214\277\302\001\002\300\034\000\000\000\000\000\214\277\002\000\n\300\000\000\000\000\000\000\214\277\200\002\002~\000\000\214\277\377\000\205\276\000\000\376B\000\000\214\277\007\377\004\206\377\377\000\000\000\000\214\277\006\004\006\222\000\000\214\277\006\000\000h\000\000\214\277\002\000\217\322\202\000\002\000\000\000\214\277\001\002\b~\000\000\214\277\000\004\0042\000\000\214\277\004\007\0068\000\000\214\277\000\200P\334\002\000\177\002\000\000\214\277\302\b\204\276\000\000\214\277\377\004\006&\377\377\377\177\000\000\214\277\037@z\330\003\000\000\003\000\000\214\277\004\003\013\321\002\005\002\000\000\000\214\277\003\007\006\026\000\000\214\277\004\007\006\026\000\000\214\277\037 z\330\003\000\000\004\000\000\214\277\004\t\b\026\000\000\214\277\003\t\006\026\000\000\214\277\037\020z\330\003\000\000\004\000\000\214\277\004\t\b\026\000\000\214\277\003\t\006\026\000\000\214\277\001\000\200\277\372\006\006\026\003N\000\377\001\000\200\277\372\006\006\026\003\261\000\377\000\000\214\277\004\000\340\321\005\n\f\004\000\000\214\277\004E\n~\000\000\214\277\006j\340\321\003\013\f\004\000\000\214\277\007\000\313\321\004\013\312#\000\000\214\277\007\013\nv\000\000\214\277\006\013\016\n\000\000\214\277\b\000\313\321\004\017\032$\000\000\214\277\b\013\016v\000\000\214\277\004\000\313\321\004\017\032$\000\000\214\277\004\000\342\321\004\013\036\004\000\000\214\277\004\000\336\321\004\013\f\004\000\000\214\277\200\b\202|\000\000\214\277j \200\276\000\000\214\277.\000\210\277\000\000\214\277\001\006\340\321\004\t\n\004\000\000\214\277\001E\006~\000\000\214\277\005j\340\321\002\t\n\004\000\000\214\277\006\000\313\321\001\007\312#\000\000\214\277\006\007\006v\000\000\214\277\005\007\f\n\000\000\214\277\007\000\313\321\001\r\026$\000\000\214\277\007\007\fv\000\000\214\277\001\000\313\321\001\r\026$\000\000\214\277\001\000\342\321\001\007\032\004\000\000\214\277\001\000\336\321\001\t\n\004\000\000\214\277\0019\004~\000\000\214\277\001\005\006\004\000\000\214\277\006\001F\320\003\341\001\000\000\000\214\277\003\000\000\321\200\344\031\000\000\000\214\277\001\000\312\321\004\006\006\004\000\000\214\277\002\003\002\002\000\000\214\277\001\021\002~\000\000\214\277~\000\376\207\000\000\214\277\205\000\004 \000\000\214\277\002\000\350\321\002I\t\000\000\000\214\277\237\000\000&\000\000\214\277\002\001\f2\000\000\214\277\200\006\0168\000\000\214\277\200\000\224}\000\000\214\277\004\200`\334\006\001\177\000\000\000\214\277j \200\276\000\000\214\277\b\000\210\277\000\000\214\277\004\025\000~\000\000\214\277\000\000\240\322\000\001\001\000\000\000\214\277\000\200p\334\002\000\177\000\000\000\214\277\000\000\201\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\214\277\302\001\002\300\034\000\000\000\000\000\214\277\002\000\n\300\000\000\000\000\000\000\214\277\200\002\002~\000\000\214\277\007\377\004\206\377\377\000\000\000\000\214\277\006\004\006\222\000\000\214\277\006\000\000h\000\000\214\277\002\000\217\322\202\000\002\000\000\000\214\277\001\002\b~\000\000\214\277\000\004\0042\000\000\214\277\004\007\0068\000\000\214\277\000\200P\334\002\000\177\002\000\000\214\277\377\000\204\276\000\000\376B\000\000\214\277\377\004\006&\377\377\377\177\000\000\214\277\037@z\330\003\000\000\003\000\000\214\277\004\003\013\321\002\005\002\000\000\000\214\277\003\007\006\026\000\000\214\277\004\007\006\026\000\000\214\277\037 z\330\003\000\000\004\000\000\214\277\004\t\b\026\000\000\214\277\003\t\006\026\000\000\214\277\037\020z\330\003\000\000\004\000\000\214\277\004\t\b\026\000\000\214\277\003\t\006\026\000\000\214\277\001\000\200\277\372\006\006\026\003N\000\377\001\000\200\277\372\006\006\026\003\261\000\377\000\000\214\277\004\000\340\321\004\b\f\004\000\000\214\277\004E\n~\000\000\214\277\006j\340\321\003\t\f\004\000\000\214\277\007\000\313\321\004\013\312#\000\000\214\277\007\013\nv\000\000\214\277\006\013\016\n\000\000\214\277\b\000\313\321\004\017\032$\000\000\214\277\b\013\016v\000\000\214\277\004\000\313\321\004\017\032$\000\000\214\277\004\000\342\321\004\013\036\004\000\000\214\277\004\000\336\321\004\t\f\004\000\000\214\277\200\b\202|\000\000\214\277j \200\276\000\000\214\277-\000\210\277\000\000\214\277\001\004\340\321\004\t\n\004\000\000\214\277\001E\006~\000\000\214\277\005j\340\321\002\t\n\004\000\000\214\277\201\b\204\276\000\000\214\277\006\000\313\321\001\007\312#\000\000\214\277\006\007\006v\000\000\214\277\005\007\f\n\000\000\214\277\007\000\313\321\001\r\026$\000\000\214\277\007\007\fv\000\000\214\277\001\000\313\321\001\r\026$\000\000\214\277\001\000\342\321\001\007\032\004\000\000\214\277\001\000\336\321\001\t\n\004\000\000\214\277\360\002\004~\000\000\214\277\002\000\312\321\004\002\n\004\000\000\214\277\001\005\004\002\000\000\214\277\002\021\004~\000\000\214\277j\001N\320\001\341\001\000\000\000\214\277\200\004\002\000\000\000\214\277~\000\376\207\000\000\214\277\205\000\004 \000\000\214\277\002\000\350\321\002I\t\000\000\000\214\277\237\000\000&\000\000\214\277\002\001\f2\000\000\214\277\200\006\0168\000\000\214\277\200\000\224}\000\000\214\277\004\200`\334\006\001\177\000\000\000\214\277j \200\276\000\000\214\277\b\000\210\277\000\000\214\277\004\025\000~\000\000\214\277\000\000\240\322\000\001\001\000\000\000\214\277\000\200p\334\002\000\177\000\000\000\214\277\000\000\201\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\214\277\202\000\002\300\024\000\000\000\000\000\214\277\002\000\006\300\000\000\000\000\000\000\214\277\377\002\020~\000\001\002\003\000\000\214\277\377\000\203\276\004\006\b\f\000\000\214\277\377\000\204\276\374\372\370\364\000\000\214\277\002\377\002\206\377\377\000\000\000\000\214\277\006\002\006\222\000\000\214\277\006\000\002h\000\000\214\277\006\000\000\322\001!\005\004\000\000\214\277\201\f\016 \000\000\214\277\377\f\000&\007\007\007\007\000\000\214\277\377\016\004&\004\004\004\004\000\000\214\277\377\002\024~\000\377\376\375\000\000\214\277\377\004\004(\000\001\002\003\000\000\214\277\t\000\355\321\003\020\002\004\000\000\214\277\013\000\355\321\004\024\002\004\000\000\214\277\000\000\355\321\013\023\n\004\000\000\214\277\002\000\205\322\001\r\001\000\000\000\214\277\200\002\006~\000\000\214\277\204\f\002 \000\000\214\277\205\f\f \000\000\214\277\004\000\217\322\202\004\002\000\000\000\214\277\377\002\002&\007\007\007\007\000\000\214\277\377\f\032&\004\004\004\004\000\000\214\277\001\002\030~\000\000\214\277\000\b\b2\000\000\214\277\377\032\032(\000\001\002\003\000\000\214\277\016\000\355\321\003\020\006\004\000\000\214\277\n\000\355\321\004\024\006\004\000\000\214\277\f\013\n8\000\000\214\277\001\000\355\321\n\0356\004\000\000\214\277\000\200t\334\004\000\177\000\000\000\214\277\202\004\bh\000\000\214\277\003\003\n~\000\000\214\277\004\000\217\322\202\b\002\000\000\000\214\277\377\000\202\276\004\004\004\004\000\000\214\277\000\000\312\321\002\016\"\004\000\000\214\277\000\b\b2\000\000\214\277\000\000\355\321\013\023\002\004\000\000\214\277\f\013\n8\000\000\214\277\000\200p\334\004\000\177\000\000\000\214\277\203\004\bh\000\000\214\277\003\003\n~\000\000\214\277\004\000\217\322\202\b\002\000\000\000\214\277\000\b\b2\000\000\214\277\204\004\004h\000\000\214\277\f\013\n8\000\000\214\277\002\000\217\322\202\004\002\000\000\000\214\277\001\000\312\321\002\f\"\004\000\000\214\277\000\004\0042\000\000\214\277\001\000\355\321\n\035\006\004\000\000\214\277\f\007\0068\000\000\214\277\000\200p\334\004\001\177\000\000\000\214\277\000\200t\334\002\000\177\000\000\000\214\277\000\000\201\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\000\000\200\277\006\000\000\000\000\000\000\000\320&\000\000\000\000\000\000\013\000\000\000\000\000\000\000\030\000\000\000\000\000\000\000\005\000\000\000\000\000\000\000\234)\000\000\000\000\000\000\n\000\000\000\000\000\000\000\215\000\000\000\000\000\000\000\365\376\377o\000\000\000\000\200(\000\000\000\000\000\000\004\000\000\000\000\000\000\000\004)\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000Linker: AMD LLD 18.0.0\000AMD clang version 18.0.0git (https://github.com/RadeonOpenCompute/llvm-project roc-6.2.0 24292 26466ce804ac523b398608f17388eb6d605a3f09)\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\215\000\000\000\000\002\b\000@l\000\000\000\000\000\000\000\000\000\000\000\000\000\000\001\000\000\000\022\003\007\000\000=\000\000\000\000\000\000X\004\000\000\000\000\000\000\005\000\000\000\021\003\006\000@*\000\000\000\000\000\000@\000\000\000\000\000\000\000\f\000\000\000\022\003\007\000\000B\000\000\000\000\000\000\004\004\000\000\000\000\000\000\020\000\000\000\021\003\006\000\200*\000\000\000\000\000\000@\000\000\000\000\000\000\000\027\000\000\000\022\003\007\000\000G\000\000\000\000\000\000\374\003\000\000\000\000\000\000\033\000\000\000\021\003\006\000\300*\000\000\000\000\000\000@\000\000\000\000\000\000\000\"\000\000\000\022\003\007\000\000K\000\000\000\000\000\000`\001\000\000\000\000\000\000'\000\000\000\021\003\006\000\000+\000\000\000\000\000\000@\000\000\000\000\000\000\000/\000\000\000\022\003\007\000\000M\000\000\000\000\000\000d\002\000\000\000\000\000\0005\000\000\000\021\003\006\000@+\000\000\000\000\000\000@\000\000\000\000\000\000\000>\000\000\000\022\003\007\000\000P\000\000\000\000\000\000\314\002\000\000\000\000\000\000E\000\000\000\021\003\006\000\200+\000\000\000\000\000\000@\000\000\000\000\000\000\000O\000\000\000\022\003\007\000\000S\000\000\000\000\000\000\300\002\000\000\000\000\000\000V\000\000\000\021\003\006\000\300+\000\000\000\000\000\000@\000\000\000\000\000\000\000`\000\000\000\022\003\007\000\000V\000\000\000\000\000\000@\002\000\000\000\000\000\000g\000\000\000\021\003\006\000\000,\000\000\000\000\000\000@\000\000\000\000\000\000\000q\000\000\000\021\000\n\000\260|\000\000\000\000\000\000\001\000\000\000\000\000\000\000\000.note\000.dynsym\000.gnu.hash\000.hash\000.dynstr\000.rodata\000.text\000.dynamic\000.relro_padding\000.bss\000.AMDGPU.csdata\000.comment\000.symtab\000.shstrtab\000.strtab\000\000mx0\000mx0.kd\000mx1\000mx1.kd\000mx2\000mx2.kd\000vec0\000vec0.kd\000pair0\000pair0.kd\000quant0\000quant0.kd\000quant1\000quant1.kd\000unpack\000unpack.kd\000__hip_cuid_a774ff55a58db842\000_DYNAMIC\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\001\000\000\000\007\000\000\000\002\000\000\000\000\000\000\0008\002\000\000\000\000\000\0008\002\000\000\000\000\000\000\230$\000\000\000\000\000\000\000\000\000\000\000\000\000\000\004\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\007\000\000\000\013\000\000\000\002\000\000\000\000\000\000\000\320&\000\000\000\000\000\000\320&\000\000\000\000\000\000\260\001\000\000\000\000\000\000\005\000\000\000\001\000\000\000\b\000\000\000\000\000\000\000\030\000\000\000\000\000\000\000\017\000\000\000\366\377\377o\002\000\000\000\000\000\000\000\200(\000\000\000\000\000\000\200(\000\000\000\000\000\000\204\000\000\000\000\000\000\000\002\000\000\000\000\000\000\000\b\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\031\000\000\000\005\000\000\000\002\000\000\000\000\000\000\000\004)\000\000\000\000\000\000\004)\000\000\000\000\000\000\230\000\000\000\000\000\000\000\002\000\000\000\000\000\000\000\004\000\000\000\000\000\000\000\004\000\000\000\000\000\000\000\037\000\000\000\003\000\000\000\002\000\000\000\000\000\000\000\234)\000\000\000\000\000\000\234)\000\000\000\000\000\000\215\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\001\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000'\000\000\000\001\000\000\000\002\000\000\000\000\000\000\000@*\000\000\000\000\000\000@*\000\000\000\000\000\000\000\002\000\000\000\000\000\000\000\000\000\000\000\000\000\000@\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000/\000\000\000\001\000\000\000\006\000\000\000\000\000\000\000\000=\000\000\000\000\000\000\000-\000\000\000\000\000\000@\037\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\001\000\000\000\000\000\000\000\000\000\000\000\000\000\0005\000\000\000\006\000\000\000\003\000\000\000\000\000\000\000@l\000\000\000\000\000\000@L\000\000\000\000\000\000p\000\000\000\000\000\000\000\005\000\000\000\000\000\000\000\b\000\000\000\000\000\000\000\020\000\000\000\000\000\000\000>\000\000\000\b\000\000\000\003\000\000\000\000\000\000\000\260l\000\000\000\000\000\000\260L\000\000\000\000\000\000P\003\000\000\000\000\000\000\000\000\000\000\000\000\000\000\001\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000M\000\000\000\b\000\000\000\003\000\000\000\000\000\000\000\260|\000\000\000\000\000\000\260L\000\000\000\000\000\000\001\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\001\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000R\000\000\000\001\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\260L\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\001\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000a\000\000\000\001\000\000\0000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\260L\000\000\000\000\000\000\241\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\001\000\000\000\000\000\000\000\001\000\000\000\000\000\000\000j\000\000\000\002\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000XM\000\000\000\000\000\000\310\001\000\000\000\000\000\000\017\000\000\000\002\000\000\000\b\000\000\000\000\000\000\000\030\000\000\000\000\000\000\000r\000\000\000\003\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000 O\000\000\000\000\000\000\204\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\001\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000|\000\000\000\003\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\244O\000\000\000\000\000\000\226\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000\001\000\000\000\000\000\000\000\000\000\000\000\000\000\000"
	.size	.L__unnamed_9, 25664

	.type	__hip_fatbin_wrapper,@object    # @__hip_fatbin_wrapper
	.section	.hipFatBinSegment,"a",@progbits
	.p2align	3, 0x0
__hip_fatbin_wrapper:
	.long	1212764230                      # 0x48495046
	.long	1                               # 0x1
	.quad	.L__unnamed_9
	.quad	0
	.size	__hip_fatbin_wrapper, 24

	.type	__hip_gpubin_handle,@object     # @__hip_gpubin_handle
	.local	__hip_gpubin_handle
	.comm	__hip_gpubin_handle,8,8
	.section	.init_array,"aw",@init_array
	.p2align	3, 0x0
	.quad	__hip_module_ctor
	.type	__hip_cuid_a774ff55a58db842,@object # @__hip_cuid_a774ff55a58db842
	.bss
	.globl	__hip_cuid_a774ff55a58db842
__hip_cuid_a774ff55a58db842:
	.byte	0                               # 0x0
	.size	__hip_cuid_a774ff55a58db842, 1

	.type	.Lstr,@object                   # @str
	.section	.rodata.str1.1,"aMS",@progbits,1
.Lstr:
	.asciz	"ready"
	.size	.Lstr, 6

	.ident	"AMD clang version 18.0.0git (https://github.com/RadeonOpenCompute/llvm-project roc-6.2.0 24292 26466ce804ac523b398608f17388eb6d605a3f09)"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.addrsig_sym __device_stub__mx0
	.addrsig_sym __device_stub__mx1
	.addrsig_sym __device_stub__mx2
	.addrsig_sym __device_stub__vec0
	.addrsig_sym __device_stub__pair0
	.addrsig_sym __device_stub__quant0
	.addrsig_sym __device_stub__quant1
	.addrsig_sym __device_stub__unpack
	.addrsig_sym __hip_module_ctor
	.addrsig_sym __hip_module_dtor
	.addrsig_sym mx0
	.addrsig_sym mx1
	.addrsig_sym mx2
	.addrsig_sym vec0
	.addrsig_sym pair0
	.addrsig_sym quant0
	.addrsig_sym quant1
	.addrsig_sym unpack
	.addrsig_sym .L__unnamed_9
	.addrsig_sym __hip_fatbin_wrapper
	.addrsig_sym __hip_cuid_a774ff55a58db842
