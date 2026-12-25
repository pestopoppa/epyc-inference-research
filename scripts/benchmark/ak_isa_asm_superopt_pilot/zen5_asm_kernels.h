/*
 * zen5_asm_kernels.h -- clean-room Zen 5 AVX-512 superoptimizer pilot kernels.
 *
 * Block layouts mirror the public ggml layouts (MIT, ggml-common.h):
 *   block_iq4_xs : fp16 d, uint16 scales_h, uint8 scales_l[4], uint8 qs[128]  (136 B)
 *   block_q8_K   : float d, int8 qs[256], int16 bsums[16]                      (292 B)
 *   block_q8_0   : fp16 d, int8 qs[32]                                          (34 B)
 * Pilot-local Q1_0 layout (256 weights / block, bit=1 -> +1, bit=0 -> -1):
 *   zen5_block_q1_0 : fp16 d, uint64 qs[4]                                  (40 B)
 *
 * Integer contracts:
 *   IQ4_XS isum[b]      = sum_ib ls_ib * sum_j kvalues_iq4nl[nib_j] * q8_j       (1 int32 / block)
 *   Q1_0   isum[8*b+k]  = sum_{j<32} (2*bit_j - 1) * q8_0[8*b+k].qs[j]           (8 int32 / block)
 */
#ifndef ZEN5_ASM_KERNELS_H
#define ZEN5_ASM_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZEN5_QK_K 256
#define ZEN5_Q1_SUBBLOCKS 8

typedef uint16_t zen5_half;

typedef struct {
    zen5_half d;
    uint16_t  scales_h;
    uint8_t   scales_l[ZEN5_QK_K / 64];
    uint8_t   qs[ZEN5_QK_K / 2];
} zen5_block_iq4_xs;

typedef struct {
    float   d;
    int8_t  qs[ZEN5_QK_K];
    int16_t bsums[ZEN5_QK_K / 16];
} zen5_block_q8_K;

typedef struct {
    zen5_half d;
    uint64_t  qs[ZEN5_QK_K / 64];
} zen5_block_q1_0;

typedef struct {
    zen5_half d;
    int8_t    qs[32];
} zen5_block_q8_0;

enum { ZEN5_TARGET_IQ4_XS = 0, ZEN5_TARGET_Q1_0 = 1 };

/* Kernel registry (index order is part of the ABI used by the Python driver). */
int          zen5_kernel_count(int target);
const char * zen5_kernel_name(int target, int idx);
int          zen5_kernel_find(int target, const char * name);
int          zen5_sizeof(int which); /* 0 iq4_xs, 1 q8_K, 2 q1_0, 3 q8_0 */
int          zen5_isums_per_block(int target);

void  zen5_isum(int target, int idx, int nb, const void * x, const void * y, int32_t * out);
float zen5_dot(int target, int idx, int nb, const void * x, const void * y);
void  zen5_matvec(int target, int idx, int M, int nb, const void * W, const void * y, float * out);
void  zen5_matvec_isum(int target, int idx, int M, int nb, const void * W, const void * y, int32_t * out);

/* IQ4_XS kernels. */
void  iq4_xs_scalar_isum(int nb, const zen5_block_iq4_xs * x, const zen5_block_q8_K * y, int32_t * out);
void  iq4_xs_ref_avx2_isum(int nb, const zen5_block_iq4_xs * x, const zen5_block_q8_K * y, int32_t * out);
void  iq4_xs_ref_opt188_isum(int nb, const zen5_block_iq4_xs * x, const zen5_block_q8_K * y, int32_t * out);
void  iq4_xs_asm_v1_vnni_isum(int nb, const zen5_block_iq4_xs * x, const zen5_block_q8_K * y, int32_t * out);
void  iq4_xs_asm_v2_unroll2_isum(int nb, const zen5_block_iq4_xs * x, const zen5_block_q8_K * y, int32_t * out);
void  iq4_xs_asm_neg_control_buggy_isum(int nb, const zen5_block_iq4_xs * x, const zen5_block_q8_K * y, int32_t * out);
float iq4_xs_ref_avx2_dot(int nb, const zen5_block_iq4_xs * x, const zen5_block_q8_K * y);
float iq4_xs_ref_opt188_dot(int nb, const zen5_block_iq4_xs * x, const zen5_block_q8_K * y);

/* Q1_0 x Q8_0 kernels. */
void q1_0_scalar_isum(int nb, const zen5_block_q1_0 * x, const zen5_block_q8_0 * y, int32_t * out);
void q1_0_ref_avx512_c_isum(int nb, const zen5_block_q1_0 * x, const zen5_block_q8_0 * y, int32_t * out);
void q1_0_asm_v1_vnni_isum(int nb, const zen5_block_q1_0 * x, const zen5_block_q8_0 * y, int32_t * out);
void q1_0_asm_neg_control_buggy_isum(int nb, const zen5_block_q1_0 * x, const zen5_block_q8_0 * y, int32_t * out);

/* Exhaustive 16-bit gate helpers (asm). n must be a multiple of 32 (fp16: 16). */
void zen5_fp16_to_fp32_bits(const uint16_t * h, uint32_t * out, int n);
void zen5_iq4_unpack16(const uint16_t * words, int n, uint8_t * lo, uint8_t * hi, int variant);
void zen5_q1_signdot16(const uint16_t * masks, int n, const int8_t * q8_16, int32_t * out, int variant);

#ifdef __cplusplus
}
#endif

#endif /* ZEN5_ASM_KERNELS_H */
