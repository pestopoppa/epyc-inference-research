/* SPDX-License-Identifier: Apache-2.0
 *
 * FITQ 2.0 trellis decoder + factored-centre GEMV for Zen 5 (QUANT-FITQ2-ZEN5-DECODE-BENCH-1).
 *
 * Normative source: FITQ 2.0 FORMAT.md sections 2, 2.1, 2.2, 3 and 4. The scalar reference
 * decoder follows the C99 oracle embedded in check_spec_20.py (Apache-2.0, Copyright 2026
 * Morrowmake). The AVX-512 VNNI kernel is an independent implementation that must stay
 * bit-exact against that oracle.
 */
#ifndef FITQ2_ZEN5_H
#define FITQ2_ZEN5_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Decode modes: the mode_id values used by the check_spec_20.py C99 oracle */
enum {
  FITQ2_MODE_Q2 = 1,
  FITQ2_MODE_Q3 = 2,
  FITQ2_MODE_Q4 = 3,
  FITQ2_MODE_U4_V8 = 16,
  FITQ2_MODE_V16_TERN = 17,
  FITQ2_MODE_V16_LIN = 19
};

typedef struct {
  const char *name;
  int mode_id;
  int V;
  int L;
  int kS_c;
  int f_bits;
  int sc;
  int delta;
  int W;
  float centre;
  uint32_t unit_u32;
} fitq2_code;

#define FITQ2_N_CODES 15
#define FITQ2_A8_BLOCK 128
#define FITQ2_TILE 16
#define FITQ2_TILE_VALS 256

extern const uint32_t FITQ2_K0[4];
extern const uint32_t FITQ2_K1[4];

int fitq2_n_codes(void);
const fitq2_code *fitq2_code_at(int idx);
const fitq2_code *fitq2_code_by_name(const char *name); /* NULL for unknown/legacy names */
int fitq2_code_index(const char *name);                 /* -1 for unknown/legacy names */
float fitq2_u32_to_f32(uint32_t b);
uint32_t fitq2_f32_to_u32(float f);

/* Section 3 ring geometry: coarse and fine word counts for a ring of n_steps steps */
void fitq2_ring_word_counts(const fitq2_code *c, int n_steps, int *w_c, int *w_f);
/* Pad-bit / width validator. 0 = ok, -1 = illegal width, -2 = coarse pad, -3 = fine pad */
int fitq2_check_pad_bits(const fitq2_code *c, const uint32_t *w, int ring_vals);

/* Normative scalar ring decoder (sections 2.1 and 3). out_q[ring_vals] */
void fitq2_decode_ring_ref(const fitq2_code *c, const uint32_t *w, int ring_vals, uint8_t *out_q);
/* Normative FP32 dequant: w = ((fp32(q) - centre) * unit) * s_row */
void fitq2_dequant_ref(const fitq2_code *c, const uint8_t *q, int n, float unit, float s_row, float *out);

/* Section 4 block-128 A8 activation quantization. FP32 ops in the normative order with
 * ties-to-even rounding. n % 128 == 0. sum_a[n/128] = sum of int8 codes per block. */
void fitq2_quantize_a8_ref(const float *x, int n, int8_t *a_out, float *scale_out, int32_t *sum_a_out);

/* Section 2.2 factored-centre correction term: corr = sum_b scale[b] * sum_a[b] (fmaf chain,
 * ascending b, starting from 0.0f). Shared by scalar and SIMD paths so they agree bit for bit. */
float fitq2_centre_corr(const float *scale, const int32_t *sum_a, int n_blocks);

/* ---- packed [N, K] matrices, row-major tile order [N/16, K/16, W] (contiguous along K) ---- */

/* Integer partial dots acc[r * (K/128) + b] = sum_{k in block b} q[r,k] * a[k]  (scalar oracle) */
void fitq2_gemv_acc_ref(const fitq2_code *c, const uint32_t *streams, int N, int K,
                        const int8_t *a, int32_t *acc);
/* Full factored-centre GEMV, scalar oracle:
 *   facc[r] = fmaf(float(acc[r,b]), scale[b], facc[r]) for b ascending from 0.0f
 *   y[r]    = (s_row[r] * unit) * (facc[r] - centre * corr)                          */
void fitq2_gemv_ref(const fitq2_code *c, const uint32_t *streams, int N, int K, const int8_t *a,
                    const float *scale, const int32_t *sum_a, const float *s_row, float unit, float *y);
/* Dropped-centre negative control (omits the centre term). Used only by tests. */
void fitq2_gemv_ref_no_centre(const fitq2_code *c, const uint32_t *streams, int N, int K, const int8_t *a,
                              const float *scale, const float *s_row, float unit, float *y);
/* Double precision dequantize-then-dot reference: y[r] = sum_k w_tilde[r,k] * a[k] * scale[blk(k)] */
void fitq2_gemv_dequant_f64(const fitq2_code *c, const uint32_t *streams, int N, int K, const int8_t *a,
                            const float *scale, const float *s_row, float unit, double *y);

/* ---- AVX-512 VNNI (vpdpbusd) path; available iff fitq2_avx512_supported(code) ---- */
int fitq2_avx512_compiled(void);
int fitq2_avx512_supported(const fitq2_code *c); /* V=4, L=32, kS_c=8, f_bits in {0,1,2,4} */
/* Decode one full 256-value tile into 256 q bytes */
int fitq2_decode_tile_avx512(const fitq2_code *c, const uint32_t *w, uint8_t *out_q);
int fitq2_gemv_acc_avx512(const fitq2_code *c, const uint32_t *streams, int N, int K,
                          const int8_t *a, int32_t *acc);
/* Tile-range GEMV (n-tile range [nb0, nb1)), used by the threaded driver. */
int fitq2_gemv_avx512_range(const fitq2_code *c, const uint32_t *streams, int N, int K, const int8_t *a,
                            const float *scale, float corr, const float *s_row, float unit, float *y,
                            int nb0, int nb1);
int fitq2_gemv_avx512(const fitq2_code *c, const uint32_t *streams, int N, int K, const int8_t *a,
                      const float *scale, const int32_t *sum_a, const float *s_row, float unit, float *y);
void fitq2_quantize_a8_avx512(const float *x, int n, int8_t *a_out, float *scale_out, int32_t *sum_a_out);
/* Informative activation/output rotation cost model: in-place sign flip + normalized FWHT-128 */
void fitq2_rotate128_avx512(float *x, int n, const uint32_t *sign_bits);
void fitq2_rotate128_ref(float *x, int n, const uint32_t *sign_bits);

/* Deterministic golden-word generator for spec vectors lives in Python (sha256); tests also
 * call this simple xorshift helper to make random rings with legal (zeroed) pad bits. */
void fitq2_random_ring(const fitq2_code *c, int ring_vals, uint64_t seed, uint32_t *w);

#ifdef __cplusplus
}
#endif

#endif /* FITQ2_ZEN5_H */
