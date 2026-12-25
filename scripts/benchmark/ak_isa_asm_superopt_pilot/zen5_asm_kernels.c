/*
 * zen5_asm_kernels.c -- clean-room Zen 5 AVX-512 superoptimizer pilot (AK-ISA-ASM-SUPEROPT-PILOT-1).
 *
 * Provenance: the two *_ref_* IQ4_XS baselines transcribe the MIT-licensed llama.cpp
 * ggml/src/ggml-cpu/arch/x86/quants.c loops (AVX2 ggml_vec_dot_iq4_xs_q8_K body and
 * ggml_opt188_iq4_xs) so the candidates are measured against the exact upstream code.
 * Every *_asm_* candidate, gate helper, and the bench harness is original clean-room code
 * (architecture inspired by the Apache-2.0 NoCompiler untrusted-search / trusted-replay split).
 *
 * Build (shared library):
 *   gcc -O3 -march=znver5 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mavx512vbmi -fopenmp \
 *       -shared -fPIC zen5_asm_kernels.c -o libzen5_superopt.so -lm
 * Build (bench binary): same flags + -DZEN5_BENCH_MAIN, no -shared.
 */
#include "zen5_asm_kernels.h"

#include <immintrin.h>
#include <stddef.h>
#include <string.h>

#define ZEN5_EXPORT __attribute__((visibility("default")))
#define ZEN5_NOINLINE __attribute__((noinline))

static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

static inline float zen5_h2f(zen5_half h) { return _cvtsh_ss(h); }

/* ------------------------------------------------------------------------------------------ */
/* Asm constant tables                                                                        */
/* ------------------------------------------------------------------------------------------ */

typedef struct {
    uint64_t qperm[8];    /*   0: qword permutation lo,lo,hi,hi 128-bit halves            */
    uint8_t  lut_u8[16];  /*  64: kvalues_iq4nl + 128 (unsigned VNNI operand)              */
    uint32_t sh_l[8];     /*  80: per-sub-block bit offset into scales_l dword             */
    uint32_t sh_h[8];     /* 112: per-sub-block bit offset into (scales_h << 4)            */
    int32_t  pidx[4][16]; /* 144: vpermd index -> {ls[2p] x8, ls[2p+1] x8}                 */
} zen5_iq4_consts_t;

_Static_assert(offsetof(zen5_iq4_consts_t, lut_u8) == 64, "lut offset");
_Static_assert(offsetof(zen5_iq4_consts_t, sh_l) == 80, "sh_l offset");
_Static_assert(offsetof(zen5_iq4_consts_t, sh_h) == 112, "sh_h offset");
_Static_assert(offsetof(zen5_iq4_consts_t, pidx) == 144, "pidx offset");
_Static_assert(sizeof(zen5_block_iq4_xs) == 136, "iq4_xs size");
_Static_assert(sizeof(zen5_block_q8_K) == 292, "q8_K size");
_Static_assert(sizeof(zen5_block_q1_0) == 40, "q1_0 size");
_Static_assert(sizeof(zen5_block_q8_0) == 34, "q8_0 size");

static const zen5_iq4_consts_t k_iq4 __attribute__((aligned(64))) = {
    .qperm  = {0, 1, 0, 1, 2, 3, 2, 3},
    .lut_u8 = {1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241},
    .sh_l   = {0, 4, 8, 12, 16, 20, 24, 28},
    .sh_h   = {0, 2, 4, 6, 8, 10, 12, 14},
    .pidx   = {
        {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1},
        {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
        {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5},
        {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7},
    },
};

static const int32_t k_q1_perm[8] __attribute__((aligned(32))) = {0, 4, 1, 5, 2, 6, 3, 7};

#define ZEN5_ZMM_CLOBBERS                                                                    \
    "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", \
    "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "xmm16", "xmm17", "xmm18", "xmm19",       \
    "xmm20", "xmm21", "xmm22", "xmm23", "xmm24", "xmm25", "xmm26", "xmm27", "xmm28",       \
    "xmm29", "xmm30", "xmm31"

/* ------------------------------------------------------------------------------------------ */
/* IQ4_XS asm building blocks                                                                 */
/* zmm31 lut_u8 | zmm30 0x0f | zmm29 qperm | ymm28 ones16 | ymm27 sh_l | ymm26 sh_h           */
/* ymm25 0xf | ymm24 0x30 | ymm23 32 | zmm19..22 pidx | k1 = 0xFF00FF00 (odd 128-bit lanes)   */
/* ------------------------------------------------------------------------------------------ */

#define IQ4_SETUP                                         \
    "vbroadcasti32x4 64(%[c]), %%zmm31\n\t"               \
    "movl $0x0f0f0f0f, %%eax\n\t"                         \
    "vpbroadcastd %%eax, %%zmm30\n\t"                     \
    "vmovdqu64 0(%[c]), %%zmm29\n\t"                      \
    "movl $0x00010001, %%eax\n\t"                         \
    "vpbroadcastd %%eax, %%ymm28\n\t"                     \
    "vmovdqu32 80(%[c]), %%ymm27\n\t"                     \
    "vmovdqu32 112(%[c]), %%ymm26\n\t"                    \
    "movl $15, %%eax\n\t"                                 \
    "vpbroadcastd %%eax, %%ymm25\n\t"                     \
    "movl $48, %%eax\n\t"                                 \
    "vpbroadcastd %%eax, %%ymm24\n\t"                     \
    "movl $32, %%eax\n\t"                                 \
    "vpbroadcastd %%eax, %%ymm23\n\t"                     \
    "vmovdqu32 144(%[c]), %%zmm19\n\t"                    \
    "vmovdqu32 208(%[c]), %%zmm20\n\t"                    \
    "vmovdqu32 272(%[c]), %%zmm21\n\t"                    \
    "vmovdqu32 336(%[c]), %%zmm22\n\t"                    \
    "movl $0xFF00FF00, %%eax\n\t"                         \
    "kmovd %%eax, %%k1\n\t"

/* ls[ib] (8 x int32 in ymmLS) and 128 * ls[ib] * (bsums[2ib] + bsums[2ib+1]) (ymmCP). */
#define IQ4_SCALES(SLO, SHO, BSO, LS, CP, GR)                          \
    "vpbroadcastd " #SLO "(%[x]), %%ymm" #LS "\n\t"                     \
    "vpsrlvd %%ymm27, %%ymm" #LS ", %%ymm" #LS "\n\t"                   \
    "vpandd %%ymm25, %%ymm" #LS ", %%ymm" #LS "\n\t"                    \
    "movzwl " #SHO "(%[x]), %%" GR "\n\t"                               \
    "shll $4, %%" GR "\n\t"                                             \
    "vpbroadcastd %%" GR ", %%ymm" #CP "\n\t"                           \
    "vpsrlvd %%ymm26, %%ymm" #CP ", %%ymm" #CP "\n\t"                   \
    "vpandd %%ymm24, %%ymm" #CP ", %%ymm" #CP "\n\t"                    \
    "vpord %%ymm" #CP ", %%ymm" #LS ", %%ymm" #LS "\n\t"                \
    "vpsubd %%ymm23, %%ymm" #LS ", %%ymm" #LS "\n\t"                    \
    "vpmaddwd " #BSO "(%[y]), %%ymm28, %%ymm" #CP "\n\t"                \
    "vpmulld %%ymm" #LS ", %%ymm" #CP ", %%ymm" #CP "\n\t"              \
    "vpslld $7, %%ymm" #CP ", %%ymm" #CP "\n\t"

/* One 64-weight sub-block pair: zmmD = dot_u8s8(lut_u8[nibbles], q8) * {ls[2p] x8, ls[2p+1] x8}. */
#define IQ4_PAIR(XO, YO, W, D, S, LS, PIDX)                             \
    "vmovdqu32 " #XO "(%[x]), %%ymm" #W "\n\t"                          \
    "vpermq %%zmm" #W ", %%zmm29, %%zmm" #W "\n\t"                      \
    "vpsrlw $4, %%zmm" #W ", %%zmm" #W "%{%%k1%}\n\t"                   \
    "vpandq %%zmm30, %%zmm" #W ", %%zmm" #W "\n\t"                      \
    "vpshufb %%zmm" #W ", %%zmm31, %%zmm" #W "\n\t"                     \
    "vpxord %%xmm" #D ", %%xmm" #D ", %%xmm" #D "\n\t"                  \
    "vpdpbusd " #YO "(%[y]), %%zmm" #W ", %%zmm" #D "\n\t"              \
    "vpermd %%zmm" #LS ", %%zmm" #PIDX ", %%zmm" #S "\n\t"              \
    "vpmulld %%zmm" #S ", %%zmm" #D ", %%zmm" #D "\n\t"

#define IQ4_ACC(D, ACC) "vpaddd %%zmm" #D ", %%zmm" #ACC ", %%zmm" #ACC "\n\t"
#define IQ4_COMPENSATE(ACC, CP) "vpsubd %%zmm" #CP ", %%zmm" #ACC ", %%zmm" #ACC "\n\t"

#define IQ4_HSUM_STORE(ACC, T0, T1, OFF)                                \
    "vextracti64x4 $1, %%zmm" #ACC ", %%ymm" #T0 "\n\t"                 \
    "vpaddd %%ymm" #T0 ", %%ymm" #ACC ", %%ymm" #T0 "\n\t"              \
    "vextracti32x4 $1, %%ymm" #T0 ", %%xmm" #T1 "\n\t"                  \
    "vpaddd %%xmm" #T1 ", %%xmm" #T0 ", %%xmm" #T0 "\n\t"               \
    "vpshufd $0x4e, %%xmm" #T0 ", %%xmm" #T1 "\n\t"                     \
    "vpaddd %%xmm" #T1 ", %%xmm" #T0 ", %%xmm" #T0 "\n\t"               \
    "vpshufd $0xb1, %%xmm" #T0 ", %%xmm" #T1 "\n\t"                     \
    "vpaddd %%xmm" #T1 ", %%xmm" #T0 ", %%xmm" #T0 "\n\t"               \
    "vmovd %%xmm" #T0 ", " #OFF "(%[o])\n\t"

/* Block A register set: ls 0, comp 1, w 2, d 3, s 4, hsum 5/6, acc 8. */
#define IQ4_BLOCK_A_BODY(COMP)                                          \
    IQ4_SCALES(4, 2, 260, 0, 1, "eax")                                  \
    IQ4_PAIR(8, 4, 2, 8, 4, 0, 19)                                      \
    IQ4_PAIR(40, 68, 2, 3, 4, 0, 20) IQ4_ACC(3, 8)                      \
    IQ4_PAIR(72, 132, 2, 3, 4, 0, 21) IQ4_ACC(3, 8)                     \
    IQ4_PAIR(104, 196, 2, 3, 4, 0, 22) IQ4_ACC(3, 8)                    \
    COMP                                                                \
    IQ4_HSUM_STORE(8, 5, 6, 0)

#define IQ4_SINGLE_BLOCK_FN(NAME, COMP)                                                       \
    ZEN5_EXPORT ZEN5_NOINLINE void NAME(int nb, const zen5_block_iq4_xs * x,                  \
                                        const zen5_block_q8_K * y, int32_t * out) {           \
        if (nb <= 0) return;                                                                  \
        const void * xp = x; const void * yp = y; int32_t * op = out; long n = nb;            \
        __asm__ volatile(                                                                     \
            IQ4_SETUP                                                                         \
            ".p2align 5\n"                                                                    \
            "1:\n\t"                                                                          \
            IQ4_BLOCK_A_BODY(COMP)                                                            \
            "addq $136, %[x]\n\t"                                                             \
            "addq $292, %[y]\n\t"                                                             \
            "addq $4, %[o]\n\t"                                                               \
            "decq %[n]\n\t"                                                                   \
            "jnz 1b\n\t"                                                                      \
            : [x] "+r"(xp), [y] "+r"(yp), [o] "+r"(op), [n] "+r"(n)                           \
            : [c] "r"(&k_iq4)                                                                 \
            : "eax", "k1", "cc", "memory", ZEN5_ZMM_CLOBBERS);                                \
    }

IQ4_SINGLE_BLOCK_FN(iq4_xs_asm_v1_vnni_isum, IQ4_COMPENSATE(8, 1))
/* Negative control: identical schedule but the exact -128*sum(ls*bsums) compensation is dropped. */
IQ4_SINGLE_BLOCK_FN(iq4_xs_asm_neg_control_buggy_isum, "")

/* v2: two independent blocks per iteration (block B: ls 9, comp 10, w 11, d 12, s 13, hsum 15/16,
 * acc 14), pair-level interleaving A0 B0 A1 B1 ... so shuffle work overlaps the VNNI chains. */
ZEN5_EXPORT ZEN5_NOINLINE void iq4_xs_asm_v2_unroll2_isum(int nb, const zen5_block_iq4_xs * x,
                                                          const zen5_block_q8_K * y, int32_t * out) {
    if (nb <= 0) return;
    long n2 = nb / 2;
    if (n2 > 0) {
        const void * xp = x; const void * yp = y; int32_t * op = out; long n = n2;
        __asm__ volatile(
            IQ4_SETUP
            ".p2align 5\n"
            "1:\n\t"
            IQ4_SCALES(4, 2, 260, 0, 1, "eax")
            IQ4_SCALES(140, 138, 552, 9, 10, "ecx")
            IQ4_PAIR(8, 4, 2, 8, 4, 0, 19)
            IQ4_PAIR(144, 296, 11, 14, 13, 9, 19)
            IQ4_PAIR(40, 68, 2, 3, 4, 0, 20) IQ4_ACC(3, 8)
            IQ4_PAIR(176, 360, 11, 12, 13, 9, 20) IQ4_ACC(12, 14)
            IQ4_PAIR(72, 132, 2, 3, 4, 0, 21) IQ4_ACC(3, 8)
            IQ4_PAIR(208, 424, 11, 12, 13, 9, 21) IQ4_ACC(12, 14)
            IQ4_PAIR(104, 196, 2, 3, 4, 0, 22) IQ4_ACC(3, 8)
            IQ4_PAIR(240, 488, 11, 12, 13, 9, 22) IQ4_ACC(12, 14)
            IQ4_COMPENSATE(8, 1)
            IQ4_COMPENSATE(14, 10)
            IQ4_HSUM_STORE(8, 5, 6, 0)
            IQ4_HSUM_STORE(14, 15, 16, 4)
            "addq $272, %[x]\n\t"
            "addq $584, %[y]\n\t"
            "addq $8, %[o]\n\t"
            "decq %[n]\n\t"
            "jnz 1b\n\t"
            : [x] "+r"(xp), [y] "+r"(yp), [o] "+r"(op), [n] "+r"(n)
            : [c] "r"(&k_iq4)
            : "eax", "ecx", "k1", "cc", "memory", ZEN5_ZMM_CLOBBERS);
    }
    if (nb & 1) {
        iq4_xs_asm_v1_vnni_isum(1, x + (nb - 1), y + (nb - 1), out + (nb - 1));
    }
}

/* ------------------------------------------------------------------------------------------ */
/* Q1_0 asm building blocks: zmm31 = 0x02 bytes, zmm30 = 0x01 bytes, ymm29 = output perm.     */
/* sum((2b-1)*q) = dot_u8s8({0,2}[b], q) - dot_u8s8(1, q): two vpdpbusd per 64 weights.        */
/* ------------------------------------------------------------------------------------------ */

#define Q1_SETUP                                          \
    "movl $0x02020202, %%eax\n\t"                         \
    "vpbroadcastd %%eax, %%zmm31\n\t"                     \
    "movl $0x01010101, %%eax\n\t"                         \
    "vpbroadcastd %%eax, %%zmm30\n\t"                     \
    "vmovdqu32 (%[c]), %%ymm29\n\t"

#define Q1_CHUNK(KMOV, XO, YO, YO2, Q, M, A, R, K)                        \
    "vmovdqu8 " #YO "(%[y]), %%ymm" #Q "\n\t"                             \
    "vinserti64x4 $1, " #YO2 "(%[y]), %%zmm" #Q ", %%zmm" #Q "\n\t"       \
    KMOV " " #XO "(%[x]), %%k" #K "\n\t"                                  \
    "vmovdqu8 %%zmm31, %%zmm" #M "%{%%k" #K "%}%{z%}\n\t"                 \
    "vpxord %%xmm" #R ", %%xmm" #R ", %%xmm" #R "\n\t"                    \
    "vpxord %%xmm" #A ", %%xmm" #A ", %%xmm" #A "\n\t"                    \
    "vpdpbusd %%zmm" #Q ", %%zmm" #M ", %%zmm" #R "\n\t"                  \
    "vpdpbusd %%zmm" #Q ", %%zmm30, %%zmm" #A "\n\t"                      \
    "vpsubd %%zmm" #A ", %%zmm" #R ", %%zmm" #R "\n\t"

/* Transpose-reduce four 16-lane chunk sums into 8 sub-block sums and store them in order. */
#define Q1_REDUCE(R0, R1, R2, R3, T0, T1, T2, T3, OFF)                    \
    "vpunpckldq %%zmm" #R1 ", %%zmm" #R0 ", %%zmm" #T0 "\n\t"             \
    "vpunpckhdq %%zmm" #R1 ", %%zmm" #R0 ", %%zmm" #T1 "\n\t"             \
    "vpaddd %%zmm" #T1 ", %%zmm" #T0 ", %%zmm" #T0 "\n\t"                 \
    "vpunpckldq %%zmm" #R3 ", %%zmm" #R2 ", %%zmm" #T1 "\n\t"             \
    "vpunpckhdq %%zmm" #R3 ", %%zmm" #R2 ", %%zmm" #T2 "\n\t"             \
    "vpaddd %%zmm" #T2 ", %%zmm" #T1 ", %%zmm" #T1 "\n\t"                 \
    "vpunpcklqdq %%zmm" #T1 ", %%zmm" #T0 ", %%zmm" #T2 "\n\t"            \
    "vpunpckhqdq %%zmm" #T1 ", %%zmm" #T0 ", %%zmm" #T3 "\n\t"            \
    "vpaddd %%zmm" #T3 ", %%zmm" #T2 ", %%zmm" #T2 "\n\t"                 \
    "vshufi64x2 $0xD8, %%zmm" #T2 ", %%zmm" #T2 ", %%zmm" #T2 "\n\t"      \
    "vextracti64x4 $1, %%zmm" #T2 ", %%ymm" #T3 "\n\t"                    \
    "vpaddd %%ymm" #T3 ", %%ymm" #T2 ", %%ymm" #T2 "\n\t"                 \
    "vpermd %%ymm" #T2 ", %%ymm29, %%ymm" #T2 "\n\t"                      \
    "vmovdqu32 %%ymm" #T2 ", " #OFF "(%[o])\n\t"

#define Q1_BLOCK_A(KMOV)                                  \
    Q1_CHUNK(KMOV, 8, 2, 36, 16, 17, 18, 0, 1)            \
    Q1_CHUNK(KMOV, 16, 70, 104, 16, 17, 18, 1, 1)         \
    Q1_CHUNK(KMOV, 24, 138, 172, 16, 17, 18, 2, 1)        \
    Q1_CHUNK(KMOV, 32, 206, 240, 16, 17, 18, 3, 1)        \
    Q1_REDUCE(0, 1, 2, 3, 8, 9, 10, 11, 0)

/* 2x unrolled: block A chunks (acc 0..3) interleaved with block B chunks (acc 4..7). */
#define Q1_BLOCK_PAIR(KMOV)                               \
    Q1_CHUNK(KMOV, 8, 2, 36, 16, 17, 18, 0, 1)            \
    Q1_CHUNK(KMOV, 48, 274, 308, 19, 20, 21, 4, 2)        \
    Q1_CHUNK(KMOV, 16, 70, 104, 16, 17, 18, 1, 1)         \
    Q1_CHUNK(KMOV, 56, 342, 376, 19, 20, 21, 5, 2)        \
    Q1_CHUNK(KMOV, 24, 138, 172, 16, 17, 18, 2, 1)        \
    Q1_CHUNK(KMOV, 64, 410, 444, 19, 20, 21, 6, 2)        \
    Q1_CHUNK(KMOV, 32, 206, 240, 16, 17, 18, 3, 1)        \
    Q1_CHUNK(KMOV, 72, 478, 512, 19, 20, 21, 7, 2)        \
    Q1_REDUCE(0, 1, 2, 3, 8, 9, 10, 11, 0)                \
    Q1_REDUCE(4, 5, 6, 7, 12, 13, 14, 15, 32)

#define Q1_ASM_FN(NAME, KMOV)                                                                 \
    ZEN5_EXPORT ZEN5_NOINLINE void NAME(int nb, const zen5_block_q1_0 * x,                    \
                                        const zen5_block_q8_0 * y, int32_t * out) {           \
        if (nb <= 0) return;                                                                  \
        long n2 = nb / 2;                                                                     \
        if (n2 > 0) {                                                                         \
            const void * xp = x; const void * yp = y; int32_t * op = out; long n = n2;        \
            __asm__ volatile(                                                                 \
                Q1_SETUP                                                                      \
                ".p2align 5\n"                                                                \
                "1:\n\t"                                                                      \
                Q1_BLOCK_PAIR(KMOV)                                                           \
                "addq $80, %[x]\n\t"                                                          \
                "addq $544, %[y]\n\t"                                                         \
                "addq $64, %[o]\n\t"                                                          \
                "decq %[n]\n\t"                                                               \
                "jnz 1b\n\t"                                                                  \
                : [x] "+r"(xp), [y] "+r"(yp), [o] "+r"(op), [n] "+r"(n)                       \
                : [c] "r"(k_q1_perm)                                                          \
                : "eax", "k1", "k2", "cc", "memory", ZEN5_ZMM_CLOBBERS);                      \
        }                                                                                     \
        if (nb & 1) {                                                                         \
            const void * xp = x + (nb - 1);                                                   \
            const void * yp = y + 8 * (nb - 1);                                               \
            int32_t * op = out + 8 * (nb - 1);                                                \
            __asm__ volatile(                                                                 \
                Q1_SETUP                                                                      \
                Q1_BLOCK_A(KMOV)                                                              \
                :                                                                             \
                : [x] "r"(xp), [y] "r"(yp), [o] "r"(op), [c] "r"(k_q1_perm)                   \
                : "eax", "k1", "cc", "memory", ZEN5_ZMM_CLOBBERS);                            \
        }                                                                                     \
    }

Q1_ASM_FN(q1_0_asm_v1_vnni_isum, "kmovq")
/* Negative control: loads only the low 32 sign bits of each 64-bit mask word. */
Q1_ASM_FN(q1_0_asm_neg_control_buggy_isum, "kmovd")

/* ------------------------------------------------------------------------------------------ */
/* Exhaustive-gate helpers                                                                    */
/* ------------------------------------------------------------------------------------------ */

ZEN5_EXPORT void zen5_fp16_to_fp32_bits(const uint16_t * h, uint32_t * out, int n) {
    long blocks = n / 16;
    if (blocks <= 0) return;
    __asm__ volatile(
        "1:\n\t"
        "vcvtph2ps (%[h]), %%zmm0\n\t"
        "vmovdqu32 %%zmm0, (%[o])\n\t"
        "addq $32, %[h]\n\t"
        "addq $64, %[o]\n\t"
        "decq %[n]\n\t"
        "jnz 1b\n\t"
        : [h] "+r"(h), [o] "+r"(out), [n] "+r"(blocks)
        :
        : "xmm0", "cc", "memory");
}

/* variant 0: exact (mask both nibble paths); variant 1: drops the high-nibble 0x0f mask. */
ZEN5_EXPORT void zen5_iq4_unpack16(const uint16_t * words, int n, uint8_t * lo, uint8_t * hi,
                                   int variant) {
    long blocks = n / 32;
    if (blocks <= 0) return;
    if (variant == 0) {
        __asm__ volatile(
            "vbroadcasti32x4 64(%[c]), %%zmm31\n\t"
            "movl $0x0f0f0f0f, %%eax\n\t"
            "vpbroadcastd %%eax, %%zmm30\n\t"
            "1:\n\t"
            "vmovdqu64 (%[w]), %%zmm0\n\t"
            "vpsrlw $4, %%zmm0, %%zmm1\n\t"
            "vpandq %%zmm30, %%zmm0, %%zmm0\n\t"
            "vpandq %%zmm30, %%zmm1, %%zmm1\n\t"
            "vpshufb %%zmm0, %%zmm31, %%zmm0\n\t"
            "vpshufb %%zmm1, %%zmm31, %%zmm1\n\t"
            "vmovdqu64 %%zmm0, (%[lo])\n\t"
            "vmovdqu64 %%zmm1, (%[hi])\n\t"
            "addq $64, %[w]\n\t"
            "addq $64, %[lo]\n\t"
            "addq $64, %[hi]\n\t"
            "decq %[n]\n\t"
            "jnz 1b\n\t"
            : [w] "+r"(words), [lo] "+r"(lo), [hi] "+r"(hi), [n] "+r"(blocks)
            : [c] "r"(&k_iq4)
            : "eax", "xmm0", "xmm1", "xmm30", "xmm31", "cc", "memory");
    } else {
        __asm__ volatile(
            "vbroadcasti32x4 64(%[c]), %%zmm31\n\t"
            "movl $0x0f0f0f0f, %%eax\n\t"
            "vpbroadcastd %%eax, %%zmm30\n\t"
            "1:\n\t"
            "vmovdqu64 (%[w]), %%zmm0\n\t"
            "vpsrlw $4, %%zmm0, %%zmm1\n\t"
            "vpandq %%zmm30, %%zmm0, %%zmm0\n\t"
            "vpshufb %%zmm0, %%zmm31, %%zmm0\n\t"
            "vpshufb %%zmm1, %%zmm31, %%zmm1\n\t"
            "vmovdqu64 %%zmm0, (%[lo])\n\t"
            "vmovdqu64 %%zmm1, (%[hi])\n\t"
            "addq $64, %[w]\n\t"
            "addq $64, %[lo]\n\t"
            "addq $64, %[hi]\n\t"
            "decq %[n]\n\t"
            "jnz 1b\n\t"
            : [w] "+r"(words), [lo] "+r"(lo), [hi] "+r"(hi), [n] "+r"(blocks)
            : [c] "r"(&k_iq4)
            : "eax", "xmm0", "xmm1", "xmm30", "xmm31", "cc", "memory");
    }
}

/* out[i] = sum_j (2*bit_j(masks[i]) - 1) * q8_16[j]; variant 1 drops the "- sum(q8)" term. */
ZEN5_EXPORT void zen5_q1_signdot16(const uint16_t * masks, int n, const int8_t * q8_16,
                                   int32_t * out, int variant) {
    long cnt = n;
    if (cnt <= 0) return;
    if (variant == 0) {
        __asm__ volatile(
            "movl $0x02020202, %%eax\n\t"
            "vpbroadcastd %%eax, %%xmm31\n\t"
            "movl $0x01010101, %%eax\n\t"
            "vpbroadcastd %%eax, %%xmm28\n\t"
            "vmovdqu8 (%[q]), %%xmm30\n\t"
            "vpxord %%xmm29, %%xmm29, %%xmm29\n\t"
            "vpdpbusd %%xmm30, %%xmm28, %%xmm29\n\t"
            "1:\n\t"
            "kmovw (%[m]), %%k1\n\t"
            "vmovdqu8 %%xmm31, %%xmm0%{%%k1%}%{z%}\n\t"
            "vpxord %%xmm1, %%xmm1, %%xmm1\n\t"
            "vpdpbusd %%xmm30, %%xmm0, %%xmm1\n\t"
            "vpsubd %%xmm29, %%xmm1, %%xmm1\n\t"
            "vpshufd $0x4e, %%xmm1, %%xmm2\n\t"
            "vpaddd %%xmm2, %%xmm1, %%xmm1\n\t"
            "vpshufd $0xb1, %%xmm1, %%xmm2\n\t"
            "vpaddd %%xmm2, %%xmm1, %%xmm1\n\t"
            "vmovd %%xmm1, (%[o])\n\t"
            "addq $2, %[m]\n\t"
            "addq $4, %[o]\n\t"
            "decq %[n]\n\t"
            "jnz 1b\n\t"
            : [m] "+r"(masks), [o] "+r"(out), [n] "+r"(cnt)
            : [q] "r"(q8_16)
            : "eax", "k1", "xmm0", "xmm1", "xmm2", "xmm28", "xmm29", "xmm30", "xmm31", "cc",
              "memory");
    } else {
        __asm__ volatile(
            "movl $0x02020202, %%eax\n\t"
            "vpbroadcastd %%eax, %%xmm31\n\t"
            "vmovdqu8 (%[q]), %%xmm30\n\t"
            "1:\n\t"
            "kmovw (%[m]), %%k1\n\t"
            "vmovdqu8 %%xmm31, %%xmm0%{%%k1%}%{z%}\n\t"
            "vpxord %%xmm1, %%xmm1, %%xmm1\n\t"
            "vpdpbusd %%xmm30, %%xmm0, %%xmm1\n\t"
            "vpshufd $0x4e, %%xmm1, %%xmm2\n\t"
            "vpaddd %%xmm2, %%xmm1, %%xmm1\n\t"
            "vpshufd $0xb1, %%xmm1, %%xmm2\n\t"
            "vpaddd %%xmm2, %%xmm1, %%xmm1\n\t"
            "vmovd %%xmm1, (%[o])\n\t"
            "addq $2, %[m]\n\t"
            "addq $4, %[o]\n\t"
            "decq %[n]\n\t"
            "jnz 1b\n\t"
            : [m] "+r"(masks), [o] "+r"(out), [n] "+r"(cnt)
            : [q] "r"(q8_16)
            : "eax", "k1", "xmm0", "xmm1", "xmm2", "xmm30", "xmm31", "cc", "memory");
    }
}

/* ------------------------------------------------------------------------------------------ */
/* Scalar exact references                                                                    */
/* ------------------------------------------------------------------------------------------ */

static inline int iq4_ls(const zen5_block_iq4_xs * b, int ib) {
    const int lo = (b->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf;
    const int hi = (b->scales_h >> (2 * ib)) & 3;
    return (lo | (hi << 4)) - 32;
}

ZEN5_EXPORT void iq4_xs_scalar_isum(int nb, const zen5_block_iq4_xs * x, const zen5_block_q8_K * y,
                                    int32_t * out) {
    for (int b = 0; b < nb; ++b) {
        int32_t total = 0;
        for (int ib = 0; ib < 8; ++ib) {
            int32_t s = 0;
            const uint8_t * qs = x[b].qs + 16 * ib;
            const int8_t * q8 = y[b].qs + 32 * ib;
            for (int j = 0; j < 16; ++j) {
                s += kvalues_iq4nl[qs[j] & 0xf] * q8[j];
                s += kvalues_iq4nl[qs[j] >> 4] * q8[j + 16];
            }
            total += iq4_ls(&x[b], ib) * s;
        }
        out[b] = total;
    }
}

ZEN5_EXPORT void q1_0_scalar_isum(int nb, const zen5_block_q1_0 * x, const zen5_block_q8_0 * y,
                                  int32_t * out) {
    for (int b = 0; b < nb; ++b) {
        for (int k = 0; k < 8; ++k) {
            const uint64_t bits = x[b].qs[k / 2] >> (32 * (k % 2));
            const int8_t * q = y[8 * b + k].qs;
            int32_t s = 0;
            for (int j = 0; j < 32; ++j) s += ((bits >> j) & 1) ? q[j] : -q[j];
            out[8 * b + k] = s;
        }
    }
}

/* ------------------------------------------------------------------------------------------ */
/* llama.cpp quants.c baselines (MIT), transcribed onto the pilot block structs               */
/* ------------------------------------------------------------------------------------------ */

static inline __m256i ref_mul_add_epi8(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_maddubs_epi16(ax, sy);
}

static inline float ref_hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static inline int32_t hsum_i32_8_exact(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    return _mm_cvtsi128_si32(s);
}

static inline __m256i ref_opt188_fold(__m512i v) {
    return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
}

#define REF_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)

/* A1 inner loop (shared by isum + dot); returns sumi1 + sumi2 for one block. */
static inline __m256i ref_avx2_block(const zen5_block_iq4_xs * xb, const zen5_block_q8_K * yb) {
    const __m128i values128 = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const uint8_t * qs = xb->qs;
    const int8_t * q8 = yb->qs;
    uint16_t sh = xb->scales_h;
    __m256i sumi1 = _mm256_setzero_si256();
    __m256i sumi2 = _mm256_setzero_si256();
    for (int ib = 0; ib < ZEN5_QK_K / 32; ib += 2) {
        const __m128i q4bits_1 = _mm_loadu_si128((const __m128i *)qs); qs += 16;
        const __m128i q4bits_2 = _mm_loadu_si128((const __m128i *)qs); qs += 16;
        const __m256i q8b_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
        const __m256i q8b_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
        const __m256i q4b_1 = REF_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                                            _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)));
        const __m256i q4b_2 = REF_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                                            _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)));
        const __m256i p16_1 = ref_mul_add_epi8(q4b_1, q8b_1);
        const __m256i p16_2 = ref_mul_add_epi8(q4b_2, q8b_2);
        const int16_t ls1 = ((xb->scales_l[ib / 2] & 0xf) | ((sh << 4) & 0x30)) - 32;
        const int16_t ls2 = ((xb->scales_l[ib / 2] >> 4) | ((sh << 2) & 0x30)) - 32;
        sh >>= 4;
        const __m256i p_1 = _mm256_madd_epi16(p16_1, _mm256_set1_epi16(ls1));
        const __m256i p_2 = _mm256_madd_epi16(p16_2, _mm256_set1_epi16(ls2));
        sumi1 = _mm256_add_epi32(p_1, sumi1);
        sumi2 = _mm256_add_epi32(p_2, sumi2);
    }
    return _mm256_add_epi32(sumi1, sumi2);
}

ZEN5_EXPORT void iq4_xs_ref_avx2_isum(int nb, const zen5_block_iq4_xs * x, const zen5_block_q8_K * y,
                                      int32_t * out) {
    for (int b = 0; b < nb; ++b) out[b] = hsum_i32_8_exact(ref_avx2_block(&x[b], &y[b]));
}

ZEN5_EXPORT float iq4_xs_ref_avx2_dot(int nb, const zen5_block_iq4_xs * x, const zen5_block_q8_K * y) {
    __m256 accum = _mm256_setzero_ps();
    for (int ibl = 0; ibl < nb; ++ibl) {
        accum = _mm256_fmadd_ps(_mm256_set1_ps(zen5_h2f(x[ibl].d) * y[ibl].d),
                                _mm256_cvtepi32_ps(ref_avx2_block(&x[ibl], &y[ibl])), accum);
    }
    return ref_hsum_float_8(accum);
}

static inline __m512i ref_opt188_block(const zen5_block_iq4_xs * xb, const zen5_block_q8_K * yb) {
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
    const __m512i m4b = _mm512_set1_epi8(0x0f);
    const __m512i perm = _mm512_set_epi64(3, 2, 3, 2, 1, 0, 1, 0);
    const uint8_t * qs = xb->qs;
    const int8_t * q8 = yb->qs;
    uint16_t sh = xb->scales_h;
    __m512i sumi = _mm512_setzero_si512();
    for (int ib = 0; ib < ZEN5_QK_K / 32; ib += 2) {
        __m512i z = _mm512_permutexvar_epi64(perm, _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)qs))); qs += 32;
        z = _mm512_mask_srli_epi16(z, (__mmask32)0xFF00FF00u, z, 4);
        const __m512i w = _mm512_shuffle_epi8(lut, _mm512_and_si512(z, m4b));
        const __m512i yv = _mm512_loadu_si512((const void *)q8); q8 += 64;
        const __m512i ys = _mm512_mask_sub_epi8(yv, _mm512_movepi8_mask(w), _mm512_setzero_si512(), yv);
        const __m512i p16 = _mm512_maddubs_epi16(_mm512_abs_epi8(w), ys);
        const int16_t ls1 = ((xb->scales_l[ib / 2] & 0xf) | ((sh << 4) & 0x30)) - 32;
        const int16_t ls2 = ((xb->scales_l[ib / 2] >> 4) | ((sh << 2) & 0x30)) - 32;
        sh >>= 4;
        const __m512i sc = _mm512_inserti64x4(_mm512_set1_epi16(ls1), _mm256_set1_epi16(ls2), 1);
        sumi = _mm512_dpwssd_epi32(sumi, p16, sc);
    }
    return sumi;
}

ZEN5_EXPORT void iq4_xs_ref_opt188_isum(int nb, const zen5_block_iq4_xs * x, const zen5_block_q8_K * y,
                                        int32_t * out) {
    for (int b = 0; b < nb; ++b) out[b] = hsum_i32_8_exact(ref_opt188_fold(ref_opt188_block(&x[b], &y[b])));
}

ZEN5_EXPORT float iq4_xs_ref_opt188_dot(int nb, const zen5_block_iq4_xs * x, const zen5_block_q8_K * y) {
    __m256 acc = _mm256_setzero_ps();
    for (int ibl = 0; ibl < nb; ++ibl) {
        acc = _mm256_fmadd_ps(_mm256_set1_ps(zen5_h2f(x[ibl].d) * y[ibl].d),
                              _mm256_cvtepi32_ps(ref_opt188_fold(ref_opt188_block(&x[ibl], &y[ibl]))), acc);
    }
    return ref_hsum_float_8(acc);
}

/* Q1_0 compiler baseline: movm sign select, widened to int16 so q8 = -128 stays exact. */
ZEN5_EXPORT void q1_0_ref_avx512_c_isum(int nb, const zen5_block_q1_0 * x, const zen5_block_q8_0 * y,
                                        int32_t * out) {
    const __m512i one16 = _mm512_set1_epi16(1);
    for (int b = 0; b < nb; ++b) {
        for (int k = 0; k < 8; ++k) {
            const __mmask32 bits = (__mmask32)(x[b].qs[k / 2] >> (32 * (k % 2)));
            const __m512i neg = _mm512_movm_epi16(~bits); /* -1 where bit == 0 */
            const __m512i w16 = _mm512_or_si512(_mm512_add_epi16(neg, neg), one16);
            const __m512i q16 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)y[8 * b + k].qs));
            out[8 * b + k] = _mm512_reduce_add_epi32(_mm512_madd_epi16(q16, w16));
        }
    }
}

/* ------------------------------------------------------------------------------------------ */
/* Float epilogues + registry                                                                 */
/* ------------------------------------------------------------------------------------------ */

typedef void (*iq4_isum_fn)(int, const zen5_block_iq4_xs *, const zen5_block_q8_K *, int32_t *);
typedef float (*iq4_dot_fn)(int, const zen5_block_iq4_xs *, const zen5_block_q8_K *);
typedef void (*q1_isum_fn)(int, const zen5_block_q1_0 *, const zen5_block_q8_0 *, int32_t *);

#define ZEN5_CHUNK 64

/* Sequential FP64 epilogue: acc += ((double)d_x * (double)d_y) * isum, single final rounding. */
__attribute__((optimize("fp-contract=off")))
static float iq4_dot_via_isum(iq4_isum_fn f, int nb, const zen5_block_iq4_xs * x,
                              const zen5_block_q8_K * y) {
    int32_t buf[ZEN5_CHUNK];
    double acc = 0.0;
    for (int b0 = 0; b0 < nb; b0 += ZEN5_CHUNK) {
        const int c = nb - b0 < ZEN5_CHUNK ? nb - b0 : ZEN5_CHUNK;
        f(c, x + b0, y + b0, buf);
        for (int i = 0; i < c; ++i) {
            const double t = (double)zen5_h2f(x[b0 + i].d) * (double)y[b0 + i].d;
            const double p = t * (double)buf[i];
            acc = acc + p;
        }
    }
    return (float)acc;
}

/* Shared Q1_0 epilogue (mirrors ggml_vec_dot_q1_0_q8_0_generic float order). */
static float q1_dot_via_isum(q1_isum_fn f, int nb, const zen5_block_q1_0 * x, const zen5_block_q8_0 * y) {
    int32_t buf[ZEN5_CHUNK * 8];
    float sumf = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += ZEN5_CHUNK) {
        const int c = nb - b0 < ZEN5_CHUNK ? nb - b0 : ZEN5_CHUNK;
        f(c, x + b0, y + 8 * b0, buf);
        for (int i = 0; i < c; ++i) {
            const float d0 = zen5_h2f(x[b0 + i].d);
            float sumi = 0.0f;
            for (int k = 0; k < 8; ++k) sumi += zen5_h2f(y[8 * (b0 + i) + k].d) * (float)buf[8 * i + k];
            sumf += d0 * sumi;
        }
    }
    return sumf;
}

typedef struct { const char * name; iq4_isum_fn isum; iq4_dot_fn dot; } iq4_entry;
typedef struct { const char * name; q1_isum_fn isum; } q1_entry;

static const iq4_entry k_iq4_kernels[] = {
    {"iq4_xs_scalar", iq4_xs_scalar_isum, NULL},
    {"iq4_xs_ref_avx2", iq4_xs_ref_avx2_isum, iq4_xs_ref_avx2_dot},
    {"iq4_xs_ref_opt188", iq4_xs_ref_opt188_isum, iq4_xs_ref_opt188_dot},
    {"iq4_xs_asm_v1_vnni", iq4_xs_asm_v1_vnni_isum, NULL},
    {"iq4_xs_asm_v2_unroll2", iq4_xs_asm_v2_unroll2_isum, NULL},
    {"iq4_xs_asm_neg_control_buggy", iq4_xs_asm_neg_control_buggy_isum, NULL},
};
static const q1_entry k_q1_kernels[] = {
    {"q1_0_scalar", q1_0_scalar_isum},
    {"q1_0_ref_avx512_c", q1_0_ref_avx512_c_isum},
    {"q1_0_asm_v1_vnni", q1_0_asm_v1_vnni_isum},
    {"q1_0_asm_neg_control_buggy", q1_0_asm_neg_control_buggy_isum},
};
#define N_IQ4 ((int)(sizeof(k_iq4_kernels) / sizeof(k_iq4_kernels[0])))
#define N_Q1 ((int)(sizeof(k_q1_kernels) / sizeof(k_q1_kernels[0])))

ZEN5_EXPORT int zen5_kernel_count(int target) {
    return target == ZEN5_TARGET_IQ4_XS ? N_IQ4 : target == ZEN5_TARGET_Q1_0 ? N_Q1 : 0;
}

ZEN5_EXPORT const char * zen5_kernel_name(int target, int idx) {
    if (idx < 0 || idx >= zen5_kernel_count(target)) return NULL;
    return target == ZEN5_TARGET_IQ4_XS ? k_iq4_kernels[idx].name : k_q1_kernels[idx].name;
}

ZEN5_EXPORT int zen5_kernel_find(int target, const char * name) {
    for (int i = 0; i < zen5_kernel_count(target); ++i)
        if (strcmp(zen5_kernel_name(target, i), name) == 0) return i;
    return -1;
}

ZEN5_EXPORT int zen5_sizeof(int which) {
    switch (which) {
        case 0: return (int)sizeof(zen5_block_iq4_xs);
        case 1: return (int)sizeof(zen5_block_q8_K);
        case 2: return (int)sizeof(zen5_block_q1_0);
        case 3: return (int)sizeof(zen5_block_q8_0);
        default: return -1;
    }
}

ZEN5_EXPORT int zen5_isums_per_block(int target) { return target == ZEN5_TARGET_Q1_0 ? 8 : 1; }

ZEN5_EXPORT void zen5_isum(int target, int idx, int nb, const void * x, const void * y, int32_t * out) {
    if (idx < 0 || idx >= zen5_kernel_count(target)) return;
    if (target == ZEN5_TARGET_IQ4_XS) k_iq4_kernels[idx].isum(nb, x, y, out);
    else k_q1_kernels[idx].isum(nb, x, y, out);
}

ZEN5_EXPORT float zen5_dot(int target, int idx, int nb, const void * x, const void * y) {
    if (idx < 0 || idx >= zen5_kernel_count(target)) return 0.0f;
    if (target == ZEN5_TARGET_IQ4_XS) {
        const iq4_entry * e = &k_iq4_kernels[idx];
        return e->dot ? e->dot(nb, x, y) : iq4_dot_via_isum(e->isum, nb, x, y);
    }
    return q1_dot_via_isum(k_q1_kernels[idx].isum, nb, x, y);
}

static size_t zen5_row_bytes(int target, int nb) {
    return (size_t)nb * (target == ZEN5_TARGET_IQ4_XS ? sizeof(zen5_block_iq4_xs) : sizeof(zen5_block_q1_0));
}

ZEN5_EXPORT void zen5_matvec(int target, int idx, int M, int nb, const void * W, const void * y, float * out) {
    const size_t rb = zen5_row_bytes(target, nb);
    for (int r = 0; r < M; ++r) out[r] = zen5_dot(target, idx, nb, (const uint8_t *)W + rb * r, y);
}

ZEN5_EXPORT void zen5_matvec_isum(int target, int idx, int M, int nb, const void * W, const void * y,
                                  int32_t * out) {
    const size_t rb = zen5_row_bytes(target, nb);
    const int per = zen5_isums_per_block(target);
    for (int r = 0; r < M; ++r)
        zen5_isum(target, idx, nb, (const uint8_t *)W + rb * r, y, out + (size_t)r * nb * per);
}

/* ------------------------------------------------------------------------------------------ */
/* Standalone OpenMP ABBA microbench (zen5_superopt_bench)                                    */
/* ------------------------------------------------------------------------------------------ */
#ifdef ZEN5_BENCH_MAIN
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t bench_rng_state = 0x9E3779B97F4A7C15ull;
static uint64_t bench_rng(void) {
    uint64_t z = (bench_rng_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static int8_t bench_q8(void) { return (int8_t)((int)(bench_rng() % 255) - 127); }
static zen5_half bench_scale(void) { return _cvtss_sh(0.001f + (float)(bench_rng() % 1000) * 1e-5f, 0); }

static int cmp_double(const void * a, const void * b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double * v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double time_kernel(int target, int idx, int M, int nb, const void * W, const void * y, float * out,
                          int reps) {
    const size_t rb = zen5_row_bytes(target, nb);
    const double t0 = omp_get_wtime();
    for (int r = 0; r < reps; ++r) {
#pragma omp parallel for schedule(static)
        for (int row = 0; row < M; ++row) out[row] = zen5_dot(target, idx, nb, (const uint8_t *)W + rb * row, y);
    }
    return (omp_get_wtime() - t0) / reps * 1e9;
}

static long count_isum_drift(int target, int a, int b, int M, int nb, const void * W, const void * y) {
    const size_t per = (size_t)nb * zen5_isums_per_block(target);
    int32_t * ia = malloc(per * M * sizeof(int32_t));
    int32_t * ib = malloc(per * M * sizeof(int32_t));
    const size_t rb = zen5_row_bytes(target, nb);
#pragma omp parallel for schedule(static)
    for (int row = 0; row < M; ++row) {
        zen5_isum(target, a, nb, (const uint8_t *)W + rb * row, y, ia + per * row);
        zen5_isum(target, b, nb, (const uint8_t *)W + rb * row, y, ib + per * row);
    }
    long drift = 0;
    for (size_t i = 0; i < per * M; ++i) drift += ia[i] != ib[i];
    free(ia);
    free(ib);
    return drift;
}

int main(int argc, char ** argv) {
    const char * tname = "iq4_xs";
    const char * aname = NULL;
    const char * bname = NULL;
    const char * only = NULL;
    int M = 512, K = 4096, rounds = 7, reps = 20, threads = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--target")) tname = argv[i + 1];
        else if (!strcmp(argv[i], "--a")) aname = argv[i + 1];
        else if (!strcmp(argv[i], "--b")) bname = argv[i + 1];
        else if (!strcmp(argv[i], "--only")) only = argv[i + 1];
        else if (!strcmp(argv[i], "--M")) M = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--K")) K = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--rounds")) rounds = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--reps")) reps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--threads")) threads = atoi(argv[i + 1]);
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    const int target = !strcmp(tname, "q1_0") ? ZEN5_TARGET_Q1_0 : ZEN5_TARGET_IQ4_XS;
    if (K % ZEN5_QK_K || M <= 0 || rounds <= 0 || reps <= 0) { fprintf(stderr, "bad shape\n"); return 2; }
    if (threads > 0) omp_set_num_threads(threads);
    const int nb = K / ZEN5_QK_K;
    const int ia = only ? zen5_kernel_find(target, only) : zen5_kernel_find(target, aname ? aname : "");
    const int ib = only ? ia : zen5_kernel_find(target, bname ? bname : "");
    if (ia < 0 || ib < 0) { fprintf(stderr, "unknown kernel\n"); return 2; }

    const size_t rb = zen5_row_bytes(target, nb);
    uint8_t * W = aligned_alloc(64, (rb * M + 63) / 64 * 64);
    void * y;
    if (target == ZEN5_TARGET_IQ4_XS) {
        zen5_block_iq4_xs * wx = (zen5_block_iq4_xs *)W;
        for (size_t i = 0; i < (size_t)M * nb; ++i) {
            wx[i].d = bench_scale();
            wx[i].scales_h = (uint16_t)bench_rng();
            for (int j = 0; j < 4; ++j) wx[i].scales_l[j] = (uint8_t)bench_rng();
            for (int j = 0; j < 128; ++j) wx[i].qs[j] = (uint8_t)bench_rng();
        }
        zen5_block_q8_K * yk = aligned_alloc(64, (sizeof(zen5_block_q8_K) * nb + 63) / 64 * 64);
        for (int i = 0; i < nb; ++i) {
            yk[i].d = 0.01f;
            for (int j = 0; j < 256; ++j) yk[i].qs[j] = bench_q8();
            for (int g = 0; g < 16; ++g) {
                int s = 0;
                for (int j = 0; j < 16; ++j) s += yk[i].qs[16 * g + j];
                yk[i].bsums[g] = (int16_t)s;
            }
        }
        y = yk;
    } else {
        zen5_block_q1_0 * wx = (zen5_block_q1_0 *)W;
        for (size_t i = 0; i < (size_t)M * nb; ++i) {
            wx[i].d = bench_scale();
            for (int j = 0; j < 4; ++j) wx[i].qs[j] = bench_rng();
        }
        zen5_block_q8_0 * y0 = aligned_alloc(64, (sizeof(zen5_block_q8_0) * 8 * nb + 63) / 64 * 64);
        for (int i = 0; i < 8 * nb; ++i) {
            y0[i].d = bench_scale();
            for (int j = 0; j < 32; ++j) y0[i].qs[j] = bench_q8();
        }
        y = y0;
    }
    float * out = aligned_alloc(64, ((size_t)M * sizeof(float) + 63) / 64 * 64);

    time_kernel(target, ia, M, nb, W, y, out, 2); /* warmup */
    if (only) {
        const double ns = time_kernel(target, ia, M, nb, W, y, out, reps * rounds);
        printf("{\"mode\":\"only\",\"kernel\":\"%s\",\"M\":%d,\"K\":%d,\"threads\":%d,\"ns_per_op\":%.1f,"
               "\"checksum\":%.6g}\n", only, M, K, omp_get_max_threads(), ns, (double)out[0]);
        return 0;
    }
    time_kernel(target, ib, M, nb, W, y, out, 2);
    double * ta = malloc(sizeof(double) * 2 * rounds);
    double * tb = malloc(sizeof(double) * 2 * rounds);
    double * ratio = malloc(sizeof(double) * rounds);
    for (int r = 0; r < rounds; ++r) {
        const double a1 = time_kernel(target, ia, M, nb, W, y, out, reps);
        const double b1 = time_kernel(target, ib, M, nb, W, y, out, reps);
        const double b2 = time_kernel(target, ib, M, nb, W, y, out, reps);
        const double a2 = time_kernel(target, ia, M, nb, W, y, out, reps);
        ta[2 * r] = a1; ta[2 * r + 1] = a2;
        tb[2 * r] = b1; tb[2 * r + 1] = b2;
        ratio[r] = (a1 + a2) / (b1 + b2);
    }
    const long drift = count_isum_drift(target, ia, ib, M, nb, W, y);
    const double ma = median(ta, 2 * rounds), mb = median(tb, 2 * rounds), mr = median(ratio, rounds);
    printf("{\"mode\":\"abba\",\"target\":\"%s\",\"a\":\"%s\",\"b\":\"%s\",\"M\":%d,\"K\":%d,\"threads\":%d,"
           "\"rounds\":%d,\"reps\":%d,\"a_median_ns\":%.1f,\"b_median_ns\":%.1f,\"paired_speedup\":%.4f,"
           "\"median_speedup\":%.4f,\"isum_drift\":%ld}\n",
           tname, zen5_kernel_name(target, ia), zen5_kernel_name(target, ib), M, K, omp_get_max_threads(),
           rounds, reps, ma, mb, mr, ma / mb, drift);
    return 0;
}
#endif /* ZEN5_BENCH_MAIN */
