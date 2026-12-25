/* SPDX-License-Identifier: Apache-2.0
 *
 * FITQ 2.0 trellis decoder + factored-centre GEMV for Zen 5 (QUANT-FITQ2-ZEN5-DECODE-BENCH-1).
 *
 * Part (a): scalar C99 reference. The code table, ring geometry, pad validator, ring decoder and
 * A8 quantizer follow the C99 oracle in check_spec_20.py (Apache-2.0, Copyright 2026 Morrowmake)
 * and FITQ 2.0 FORMAT.md sections 2, 2.1, 2.2, 3 and 4.
 *
 * Part (b): AVX-512 VNNI kernel (vpermb window extraction + vpmulld hash + SWAR nibble sums +
 * vprolvd planar fine bits + vpdpbusd u8 x s8 accumulation). It must stay bit-exact with part (a).
 *
 * Build with -ffp-contract=off: both paths spell out every FP32 rounding step explicitly
 * (fmaf / _mm512_fmadd_ps where a fused op is wanted, separate mul and sub elsewhere).
 */
#if !defined(_POSIX_C_SOURCE) && !defined(__cplusplus)
#define _POSIX_C_SOURCE 200809L
#endif

#include "fitq2_zen5.h"

#include <fenv.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ code table (FORMAT.md 2) */

const uint32_t FITQ2_K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
const uint32_t FITQ2_K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

static const fitq2_code FQ2_CODES[FITQ2_N_CODES] = {
  { "fq0p5",  19, 16, 32,  8, 0, 1, 0,  4,   1.5f, 0x3F40BFF2u },
  { "fq0p75", 17, 16, 32, 12, 0, 1, 0,  6,   1.0f, 0x3FA43882u },
  { "fq1",    16,  8, 32,  8, 0, 1, 0,  8,   7.5f, 0x3E56958Au },
  { "fq1p25",  1,  8, 32, 10, 0, 1, 0, 10,  15.0f, 0x3E18AD25u },
  { "fq1p5",   1,  8, 32, 12, 0, 1, 0, 12,  15.0f, 0x3E19EED5u },
  { "fq1p75",  1,  4, 32,  7, 0, 1, 0, 14,  15.0f, 0x3E24ED9Bu },
  { "fq2",     2,  4, 32,  8, 0, 1, 0, 16,  22.5f, 0x3E004030u },
  { "fq2p5",   2,  4, 32, 10, 0, 1, 0, 20,  22.5f, 0x3E05617Au },
  { "fq3",     1,  4, 32,  8, 1, 1, 8, 24,  19.0f, 0x3E18A01Cu },
  { "fq3p5",   1,  4, 24,  6, 2, 1, 4, 28,  21.0f, 0x3E14F4B8u },
  { "fq4",     2,  4, 32,  8, 2, 1, 4, 32,  28.5f, 0x3DF62ACFu },
  { "fq4p5",   2,  4, 32, 10, 2, 1, 4, 36,  28.5f, 0x3DFCE181u },
  { "fq5",     2,  4, 32,  8, 3, 4, 7, 40, 114.5f, 0x3D073D59u },
  { "fq5p5",   2,  4, 24,  6, 4, 3, 4, 44,  97.5f, 0x3D1DDC2Bu },
  { "fq6",     3,  4, 32,  8, 4, 3, 4, 48, 120.0f, 0x3D116618u },
};

int fitq2_n_codes(void) { return FITQ2_N_CODES; }

const fitq2_code *fitq2_code_at(int idx) {
  return (idx >= 0 && idx < FITQ2_N_CODES) ? &FQ2_CODES[idx] : NULL;
}

int fitq2_code_index(const char *name) {
  if (!name) return -1;
  for (int i = 0; i < FITQ2_N_CODES; i++) {
    if (strcmp(FQ2_CODES[i].name, name) == 0) return i;
  }
  return -1;
}

const fitq2_code *fitq2_code_by_name(const char *name) { return fitq2_code_at(fitq2_code_index(name)); }

float fitq2_u32_to_f32(uint32_t b) {
  float f;
  memcpy(&f, &b, 4);
  return f;
}

uint32_t fitq2_f32_to_u32(float f) {
  uint32_t b;
  memcpy(&b, &f, 4);
  return b;
}

/* ------------------------------------------------------------------ ring geometry (FORMAT.md 3) */

void fitq2_ring_word_counts(const fitq2_code *c, int n_steps, int *w_c, int *w_f) {
  *w_c = (n_steps * c->kS_c + 31) / 32;
  if (c->f_bits == 0) *w_f = 0;
  else if (c->f_bits == 1) *w_f = (n_steps + 7) / 8;
  else if (c->f_bits == 2) *w_f = n_steps / 4;
  else if (c->f_bits == 3) *w_f = (3 * n_steps + 7) / 8;
  else *w_f = n_steps / 2;
}

int fitq2_check_pad_bits(const fitq2_code *c, const uint32_t *w, int ring_vals) {
  if (ring_vals <= 0 || ring_vals > 256 || (ring_vals % 32) != 0) return -1;
  if (c->V == 16 && (ring_vals % 64) != 0) return -1;
  int n_steps = ring_vals / c->V;
  if (n_steps * c->kS_c < c->L) return -1;
  if ((n_steps % 4) != 0) return -1;
  int wc = 0, wf = 0;
  fitq2_ring_word_counts(c, n_steps, &wc, &wf);
  int cpad = 32 * wc - n_steps * c->kS_c;
  if (cpad > 0 && (w[wc - 1] & ((1u << cpad) - 1u)) != 0u) return -2;
  if (c->f_bits == 1 && (n_steps % 8) == 4) {
    if ((w[wc + wf - 1] & 0xF0F0F0F0u) != 0u) return -3;
  } else if (c->f_bits == 3 && (n_steps % 8) == 4) {
    if (((w[wc + wf - 2] | w[wc + wf - 1]) & 0xC0C0C0C0u) != 0u) return -3;
  }
  return 0;
}

static int get_bit_msb(const uint32_t *w, int bit_pos) {
  return (int)((w[bit_pos >> 5] >> (31 - (bit_pos & 31))) & 1u);
}

/* ------------------------------------------------------------------ scalar decoder (FORMAT.md 2.1) */

void fitq2_decode_ring_ref(const fitq2_code *c, const uint32_t *w, int ring_vals, uint8_t *out_q) {
  int n_steps = ring_vals / c->V;
  int wc = 0, wf = 0;
  fitq2_ring_word_counts(c, n_steps, &wc, &wf);
  int B = n_steps * c->kS_c;

  uint32_t fw[64];
  memset(fw, 0, sizeof(fw));
  if (c->f_bits > 0) {
    const uint32_t *pw = w + wc;
    if (c->f_bits == 1) {
      int ng = n_steps / 8, rem = n_steps % 8;
      for (int g = 0; g < ng; g++) {
        uint32_t u = pw[g];
        for (int s = 0; s < 8; s++) fw[8 * g + s] = (u >> s) & 0x01010101u;
      }
      if (rem == 4) {
        uint32_t u = pw[ng];
        for (int s = 0; s < 4; s++) fw[8 * ng + s] = (u >> s) & 0x01010101u;
      }
    } else if (c->f_bits == 2) {
      for (int g = 0; g < n_steps / 4; g++) {
        uint32_t u = pw[g];
        for (int s = 0; s < 4; s++) fw[4 * g + s] = (u >> (2 * s)) & 0x03030303u;
      }
    } else if (c->f_bits == 3) {
      int ng = n_steps / 8, rem = n_steps % 8;
      for (int g = 0; g < ng; g++) {
        uint32_t u0 = pw[3 * g + 0], u1 = pw[3 * g + 1], u2 = pw[3 * g + 2];
        fw[8 * g + 0] = u0 & 0x07070707u;
        fw[8 * g + 1] = (u0 >> 3) & 0x07070707u;
        fw[8 * g + 2] = u1 & 0x07070707u;
        fw[8 * g + 3] = (u1 >> 3) & 0x07070707u;
        fw[8 * g + 4] = u2 & 0x07070707u;
        fw[8 * g + 5] = (u2 >> 3) & 0x07070707u;
        fw[8 * g + 6] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
        fw[8 * g + 7] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
      }
      if (rem == 4) {
        uint32_t u0 = pw[3 * ng + 0], u1 = pw[3 * ng + 1];
        fw[8 * ng + 0] = u0 & 0x07070707u;
        fw[8 * ng + 1] = (u0 >> 3) & 0x07070707u;
        fw[8 * ng + 2] = u1 & 0x07070707u;
        fw[8 * ng + 3] = (u1 >> 3) & 0x07070707u;
      }
    } else if (c->f_bits == 4) {
      for (int g = 0; g < n_steps / 2; g++) {
        uint32_t u = pw[g];
        fw[2 * g + 0] = u & 0x0F0F0F0Fu;
        fw[2 * g + 1] = (u >> 4) & 0x0F0F0F0Fu;
      }
    }
  }

  for (int t = 0; t < n_steps; t++) {
    int end_bit = (t + 1) * c->kS_c;
    uint32_t st = 0;
    for (int i = 0; i < c->L; i++) {
      int pos = (end_bit - c->L + i) % B;
      if (pos < 0) pos += B;
      st = (st << 1) | (uint32_t)get_bit_msb(w, pos);
    }
    int ph = t & 3;
    uint32_t A = st * FITQ2_K0[ph];
    uint32_t Bw = st * FITQ2_K1[ph];
    int nq = c->V / 4;
    for (int q = 0; q < nq; q++) {
      uint32_t cw = 0;
      if (c->mode_id == FITQ2_MODE_Q2) {
        uint32_t X = (q == 0) ? A : Bw;
        cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
      } else if (c->mode_id == FITQ2_MODE_Q3) {
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
      } else if (c->mode_id == FITQ2_MODE_Q4) {
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
      } else if (c->mode_id == FITQ2_MODE_U4_V8) {
        cw = (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
      } else if (c->mode_id == FITQ2_MODE_V16_TERN) {
        uint32_t S = A - ((A >> 1) & 0x55555555u);
        cw = (S >> (2 * q)) & 0x03030303u;
      } else if (c->mode_id == FITQ2_MODE_V16_LIN) {
        cw = (A >> (2 * q)) & 0x03030303u;
      }
      for (int e = 0; e < 4; e++) {
        int v = 4 * q + e;
        uint32_t cv = (cw >> (8 * e)) & 0xFFu;
        uint32_t fv = (c->f_bits > 0 && v < 4) ? ((fw[t] >> (8 * v)) & 0xFFu) : 0u;
        out_q[t * c->V + v] = (uint8_t)((uint32_t)c->sc * cv + (uint32_t)c->delta * fv);
      }
    }
  }
}

void fitq2_dequant_ref(const fitq2_code *c, const uint8_t *q, int n, float unit, float s_row, float *out) {
  for (int i = 0; i < n; i++) out[i] = (((float)q[i] - c->centre) * unit) * s_row;
}

/* ------------------------------------------------------------------ A8 (FORMAT.md 4) */

void fitq2_quantize_a8_ref(const float *x, int n, int8_t *a_out, float *scale_out, int32_t *sum_a_out) {
  fesetround(FE_TONEAREST);
  for (int b0 = 0; b0 < n; b0 += FITQ2_A8_BLOCK) {
    float amax = 0.0f;
    for (int i = 0; i < FITQ2_A8_BLOCK; i++) {
      float v = fabsf(x[b0 + i]);
      if (v > amax) amax = v;
    }
    if (amax < 1e-8f) amax = 1e-8f;
    float s_inv = 127.0f / amax;
    scale_out[b0 / FITQ2_A8_BLOCK] = amax / 127.0f;
    int32_t s = 0;
    for (int i = 0; i < FITQ2_A8_BLOCK; i++) {
      float r = nearbyintf(x[b0 + i] * s_inv);
      if (r < -127.0f) r = -127.0f;
      if (r > 127.0f) r = 127.0f;
      a_out[b0 + i] = (int8_t)((int)r);
      s += (int32_t)a_out[b0 + i];
    }
    if (sum_a_out) sum_a_out[b0 / FITQ2_A8_BLOCK] = s;
  }
}

float fitq2_centre_corr(const float *scale, const int32_t *sum_a, int n_blocks) {
  float corr = 0.0f;
  for (int b = 0; b < n_blocks; b++) corr = fmaf((float)sum_a[b], scale[b], corr);
  return corr;
}

/* ------------------------------------------------------------------ scalar GEMV oracle (FORMAT.md 2.2) */

void fitq2_gemv_acc_ref(const fitq2_code *c, const uint32_t *streams, int N, int K,
                        const int8_t *a, int32_t *acc) {
  const int nKB = K / 16, nNB = N / 16, nBlk = K / FITQ2_A8_BLOCK;
  uint8_t q[FITQ2_TILE_VALS];
  memset(acc, 0, sizeof(int32_t) * (size_t)N * (size_t)nBlk);
  for (int kb = 0; kb < nKB; kb++) {
    for (int nb = 0; nb < nNB; nb++) {
      const uint32_t *tw = streams + ((size_t)nb * nKB + kb) * (size_t)c->W;
      fitq2_decode_ring_ref(c, tw, FITQ2_TILE_VALS, q);
      for (int i = 0; i < FITQ2_TILE_VALS; i++) {
        int r = nb * 16 + i / 16;
        int k = kb * 16 + i % 16;
        acc[(size_t)r * nBlk + k / FITQ2_A8_BLOCK] += (int32_t)q[i] * (int32_t)a[k];
      }
    }
  }
}

void fitq2_gemv_ref(const fitq2_code *c, const uint32_t *streams, int N, int K, const int8_t *a,
                    const float *scale, const int32_t *sum_a, const float *s_row, float unit, float *y) {
  const int nBlk = K / FITQ2_A8_BLOCK;
  int32_t *acc = (int32_t *)malloc(sizeof(int32_t) * (size_t)N * (size_t)nBlk);
  if (!acc) return;
  fitq2_gemv_acc_ref(c, streams, N, K, a, acc);
  const float corr = fitq2_centre_corr(scale, sum_a, nBlk);
  const float cc = c->centre * corr;
  for (int r = 0; r < N; r++) {
    float facc = 0.0f;
    for (int b = 0; b < nBlk; b++) facc = fmaf((float)acc[(size_t)r * nBlk + b], scale[b], facc);
    const float su = s_row[r] * unit;
    const float t = facc - cc;
    y[r] = su * t;
  }
  free(acc);
}

void fitq2_gemv_ref_no_centre(const fitq2_code *c, const uint32_t *streams, int N, int K, const int8_t *a,
                              const float *scale, const float *s_row, float unit, float *y) {
  const int nBlk = K / FITQ2_A8_BLOCK;
  int32_t *acc = (int32_t *)malloc(sizeof(int32_t) * (size_t)N * (size_t)nBlk);
  if (!acc) return;
  fitq2_gemv_acc_ref(c, streams, N, K, a, acc);
  for (int r = 0; r < N; r++) {
    float facc = 0.0f;
    for (int b = 0; b < nBlk; b++) facc = fmaf((float)acc[(size_t)r * nBlk + b], scale[b], facc);
    y[r] = (s_row[r] * unit) * facc;
  }
  free(acc);
}

void fitq2_gemv_dequant_f64(const fitq2_code *c, const uint32_t *streams, int N, int K, const int8_t *a,
                            const float *scale, const float *s_row, float unit, double *y) {
  const int nKB = K / 16, nNB = N / 16;
  uint8_t q[FITQ2_TILE_VALS];
  float wt[FITQ2_TILE_VALS];
  for (int r = 0; r < N; r++) y[r] = 0.0;
  for (int kb = 0; kb < nKB; kb++) {
    for (int nb = 0; nb < nNB; nb++) {
      const uint32_t *tw = streams + ((size_t)nb * nKB + kb) * (size_t)c->W;
      fitq2_decode_ring_ref(c, tw, FITQ2_TILE_VALS, q);
      for (int i = 0; i < FITQ2_TILE_VALS; i++) {
        int r = nb * 16 + i / 16;
        int k = kb * 16 + i % 16;
        fitq2_dequant_ref(c, &q[i], 1, unit, s_row[r], &wt[i]);
        y[r] += (double)wt[i] * (double)a[k] * (double)scale[k / FITQ2_A8_BLOCK];
      }
    }
  }
}

/* Informative rotation cost model: sign flip + normalized Sylvester FWHT per 128-block. */
void fitq2_rotate128_ref(float *x, int n, const uint32_t *sign_bits) {
  const float norm = 0.08838834764831845f; /* 1/sqrt(128) */
  for (int b0 = 0; b0 < n; b0 += 128) {
    float *v = x + b0;
    for (int i = 0; i < 128; i++) {
      int gi = b0 + i;
      if (sign_bits && ((sign_bits[gi >> 5] >> (gi & 31)) & 1u)) v[i] = -v[i];
    }
    for (int h = 1; h < 128; h <<= 1) {
      for (int i = 0; i < 128; i++) {
        if (i & h) continue;
        float p = v[i], q = v[i + h];
        v[i] = p + q;
        v[i + h] = p - q;
      }
    }
    for (int i = 0; i < 128; i++) v[i] = v[i] * norm;
  }
}

void fitq2_random_ring(const fitq2_code *c, int ring_vals, uint64_t seed, uint32_t *w) {
  int n_steps = ring_vals / c->V;
  int wc = 0, wf = 0;
  fitq2_ring_word_counts(c, n_steps, &wc, &wf);
  uint64_t s = seed ? seed : 0x9E3779B97F4A7C15ull;
  for (int i = 0; i < wc + wf; i++) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    w[i] = (uint32_t)(s >> 16);
  }
  int cpad = 32 * wc - n_steps * c->kS_c;
  if (cpad > 0) w[wc - 1] &= ~((1u << cpad) - 1u);
  if (c->f_bits == 1 && (n_steps % 8) == 4) w[wc + wf - 1] &= 0x0F0F0F0Fu;
  if (c->f_bits == 3 && (n_steps % 8) == 4) {
    w[wc + wf - 2] &= 0x3F3F3F3Fu;
    w[wc + wf - 1] &= 0x3F3F3F3Fu;
  }
}

/* ================================================================== AVX-512 VNNI path */

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__AVX512VBMI__)
#include <immintrin.h>
#define FITQ2_HAVE_AVX512 1
#else
#define FITQ2_HAVE_AVX512 0
#endif

int fitq2_avx512_compiled(void) { return FITQ2_HAVE_AVX512; }

int fitq2_avx512_supported(const fitq2_code *c) {
  if (!FITQ2_HAVE_AVX512 || !c) return 0;
  if (c->V != 4 || c->L != 32 || c->kS_c != 8) return 0;
  if (c->mode_id != FITQ2_MODE_Q2 && c->mode_id != FITQ2_MODE_Q3 && c->mode_id != FITQ2_MODE_Q4) return 0;
  if (c->sc != 1 && c->sc != 3) return 0;
  if (c->f_bits == 0) return c->delta == 0;
  if (c->f_bits == 1) return c->delta == 8;
  if (c->f_bits == 2 || c->f_bits == 4) return c->delta == 4;
  return 0; /* fq5 (f_bits 3, delta 7) runs on the scalar oracle */
}

#if FITQ2_HAVE_AVX512

#define FQ_INLINE static inline __attribute__((always_inline))

/* vpermb index: group g (steps 16g..16g+15), dword lane i, byte e  ->  stream byte (t - e) mod 64,
 * where MSB-first stream byte j lives at memory byte j ^ 3 of the little-endian u32 words. The
 * L=32 window ending at bit 8(t+1) is bytes t-3..t, so the LE dword is {b[t], b[t-1], b[t-2], b[t-3]}. */
static uint8_t g_idx_state[4][64] __attribute__((aligned(64)));
/* planar fine: vpermd word index and vprolvd count per (f_bits, group) */
static uint32_t g_fidx[5][4][16] __attribute__((aligned(64)));
static uint32_t g_frot[5][16] __attribute__((aligned(64)));
static uint32_t g_k0v[16] __attribute__((aligned(64)));
static uint32_t g_k1v[16] __attribute__((aligned(64)));
static uint32_t g_perm_out[16] __attribute__((aligned(64)));
static volatile int g_tables_ready = 0;

static void init_tables(void) {
  if (g_tables_ready) return;
  for (int g = 0; g < 4; g++) {
    for (int i = 0; i < 16; i++) {
      for (int e = 0; e < 4; e++) {
        int t = 16 * g + i;
        g_idx_state[g][4 * i + e] = (uint8_t)((((t - e) % 64 + 64) % 64) ^ 3);
      }
    }
  }
  for (int i = 0; i < 16; i++) {
    g_k0v[i] = FITQ2_K0[i & 3];
    g_k1v[i] = FITQ2_K1[i & 3];
    g_perm_out[i] = (uint32_t)(4 * (i & 3) + (i >> 2));
  }
  /* f_bits 1: word t>>3, shift t&7, scaled by delta 8 = 1<<3 */
  /* f_bits 2: word t>>2, shift 2(t&3), scaled by delta 4 = 1<<2 */
  /* f_bits 4: word t>>1, shift 4(t&1), scaled by delta 4 = 1<<2; group g lives in zmm (g>>1) */
  for (int i = 0; i < 16; i++) {
    for (int g = 0; g < 4; g++) {
      int t = 16 * g + i;
      g_fidx[1][g][i] = (uint32_t)(t >> 3);
      g_fidx[2][g][i] = (uint32_t)(t >> 2);
      g_fidx[4][g][i] = (uint32_t)((t >> 1) & 15);
    }
    g_frot[1][i] = (uint32_t)((3 - (i & 7)) & 31);
    g_frot[2][i] = (uint32_t)((2 - 2 * (i & 3)) & 31);
    g_frot[4][i] = (uint32_t)((2 - 4 * (i & 1)) & 31);
  }
  g_tables_ready = 1;
}


/* tables are filled once at load time, before any OpenMP region can touch them */
__attribute__((constructor)) static void fitq2_init_tables_ctor(void) { init_tables(); }

/* Decode 16 steps (64 q bytes) of group g (steps 16g..16g+15). MODE/FB/SC are compile-time
 * constants after inlining, so the branches below fold away. fine0 holds fine words 0..15 and
 * fine1 words 16..31 (only f_bits 4 needs the second register: groups 2 and 3). */
FQ_INLINE __m512i decode_group(const __m512i coarse, const __m512i fine0, const __m512i fine1,
                               const int g, const int MODE, const int FB, const int SC) {
  const __m512i m0f = _mm512_set1_epi32(0x0F0F0F0F);
  const __m512i st = _mm512_permutexvar_epi8(_mm512_load_si512((const void *)g_idx_state[g]), coarse);
  const __m512i A = _mm512_mullo_epi32(st, _mm512_load_si512((const void *)g_k0v));
  /* SWAR nibble sum: A - 15 * ((A >> 4) & 0x0F0F0F0F) == (A & 0x0F..) + ((A >> 4) & 0x0F..) */
  __m512i cw = _mm512_add_epi32(_mm512_and_si512(A, m0f), _mm512_and_si512(_mm512_srli_epi32(A, 4), m0f));
  if (MODE == FITQ2_MODE_Q3 || MODE == FITQ2_MODE_Q4) {
    const __m512i B = _mm512_mullo_epi32(st, _mm512_load_si512((const void *)g_k1v));
    cw = _mm512_add_epi32(cw, _mm512_and_si512(B, m0f));
    if (MODE == FITQ2_MODE_Q4) cw = _mm512_add_epi32(cw, _mm512_and_si512(_mm512_srli_epi32(B, 4), m0f));
  }
  if (SC == 3) cw = _mm512_add_epi32(cw, _mm512_add_epi32(cw, cw)); /* bytes stay < 256: no carry */
  if (FB > 0) {
    const __m512i src = (FB == 4 && g >= 2) ? fine1 : fine0;
    const __m512i fw = _mm512_permutexvar_epi32(_mm512_load_si512((const void *)g_fidx[FB][g]), src);
    /* ((fw >> s) & mask) << log2(delta) as one rotate + and (the field never crosses a byte) */
    const __m512i fr = _mm512_rolv_epi32(fw, _mm512_load_si512((const void *)g_frot[FB]));
    const int fmask = FB == 1 ? 0x08080808 : FB == 2 ? 0x0C0C0C0C : 0x3C3C3C3C;
    cw = _mm512_add_epi32(cw, _mm512_and_si512(fr, _mm512_set1_epi32(fmask)));
  }
  return cw;
}

FQ_INLINE void load_tile(const uint32_t *w, const int FB, __m512i *coarse, __m512i *f0, __m512i *f1) {
  *coarse = _mm512_loadu_si512((const void *)w);
  *f0 = _mm512_setzero_si512();
  *f1 = _mm512_setzero_si512();
  if (FB == 1) *f0 = _mm512_maskz_loadu_epi32((__mmask16)0x00FF, (const void *)(w + 16));
  else if (FB == 2) *f0 = _mm512_loadu_si512((const void *)(w + 16));
  else if (FB == 4) {
    *f0 = _mm512_loadu_si512((const void *)(w + 16));
    *f1 = _mm512_loadu_si512((const void *)(w + 32));
  }
}

FQ_INLINE void tile_dp(const uint32_t *w, __m512i acc[4], const __m512i av, const int MODE, const int FB,
                       const int SC) {
  __m512i coarse, f0, f1;
  load_tile(w, FB, &coarse, &f0, &f1);
  acc[0] = _mm512_dpbusd_epi32(acc[0], decode_group(coarse, f0, f1, 0, MODE, FB, SC), av);
  acc[1] = _mm512_dpbusd_epi32(acc[1], decode_group(coarse, f0, f1, 1, MODE, FB, SC), av);
  acc[2] = _mm512_dpbusd_epi32(acc[2], decode_group(coarse, f0, f1, 2, MODE, FB, SC), av);
  acc[3] = _mm512_dpbusd_epi32(acc[3], decode_group(coarse, f0, f1, 3, MODE, FB, SC), av);
}

FQ_INLINE void tile_store_q(const uint32_t *w, uint8_t *out, const int MODE, const int FB, const int SC) {
  __m512i coarse, f0, f1;
  load_tile(w, FB, &coarse, &f0, &f1);
  _mm512_storeu_si512((void *)(out + 0), decode_group(coarse, f0, f1, 0, MODE, FB, SC));
  _mm512_storeu_si512((void *)(out + 64), decode_group(coarse, f0, f1, 1, MODE, FB, SC));
  _mm512_storeu_si512((void *)(out + 128), decode_group(coarse, f0, f1, 2, MODE, FB, SC));
  _mm512_storeu_si512((void *)(out + 192), decode_group(coarse, f0, f1, 3, MODE, FB, SC));
}

/* 4 accumulators (lane i of acc[g] = row 4g + i/4, k-quad i%4) -> one vector, row 4g+j at element 4j+g */
FQ_INLINE __m512i reduce4(const __m512i v[4]) {
  const __m512i x01 = _mm512_add_epi32(_mm512_unpacklo_epi32(v[0], v[1]), _mm512_unpackhi_epi32(v[0], v[1]));
  const __m512i x23 = _mm512_add_epi32(_mm512_unpacklo_epi32(v[2], v[3]), _mm512_unpackhi_epi32(v[2], v[3]));
  return _mm512_add_epi32(_mm512_unpacklo_epi64(x01, x23), _mm512_unpackhi_epi64(x01, x23));
}

#ifndef FITQ2_NB
#define FITQ2_NB 4 /* n-tiles decoded per k step: NB*4 int32 accumulators */
#endif
#ifndef FITQ2_PF_KB
#define FITQ2_PF_KB 16 /* software prefetch distance in k-tiles along each row stream (0 disables) */
#endif

/* Core: n-tiles [nb0, nb1), NB tiles at a time. If acc_out != NULL the exact int32 block dots are
 * stored (natural row order) instead of running the FP32 epilogue. */
FQ_INLINE void gemv_core(const uint32_t *streams, int N, int K, const int8_t *a, const float *scale,
                         float cc, const float *s_row, float unit, float *y, int32_t *acc_out,
                         int nb0, int nb1, const int MODE, const int FB, const int SC, const int W,
                         const int NB) {
  const int nKB = K / 16, nBlk = K / FITQ2_A8_BLOCK;
  const size_t rstride = (size_t)nKB * (size_t)W; /* row-major [N/16, K/16, W]: contiguous along K */
  (void)N;
  const __m512i perm_out = _mm512_load_si512((const void *)g_perm_out);
  int nb = nb0;
  for (; nb + NB <= nb1; nb += NB) {
    __m512 facc[FITQ2_NB];
    for (int j = 0; j < NB; j++) facc[j] = _mm512_setzero_ps();
    const uint32_t *base = streams + (size_t)nb * rstride;
    for (int b = 0; b < nBlk; b++) {
      __m512i acc[FITQ2_NB][4];
      for (int j = 0; j < NB; j++) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = _mm512_setzero_si512();
      }
      for (int kb = 8 * b; kb < 8 * b + 8; kb++) {
        const __m512i av = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(a + 16 * kb)));
        const uint32_t *tp = base + (size_t)kb * W;
        if (FITQ2_PF_KB > 0) {
          for (int j = 0; j < NB; j++)
            _mm_prefetch((const char *)(tp + (size_t)j * rstride + (size_t)FITQ2_PF_KB * W), _MM_HINT_T0);
        }
        for (int j = 0; j < NB; j++) tile_dp(tp + (size_t)j * rstride, acc[j], av, MODE, FB, SC);
      }
      for (int j = 0; j < NB; j++) {
        const __m512i r = reduce4(acc[j]);
        if (acc_out) {
          const __m512i rn = _mm512_permutexvar_epi32(perm_out, r);
          int32_t tmp[16];
          _mm512_storeu_si512((void *)tmp, rn);
          for (int i = 0; i < 16; i++) acc_out[(size_t)((nb + j) * 16 + i) * nBlk + b] = tmp[i];
        } else {
          facc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(r), _mm512_set1_ps(scale[b]), facc[j]);
        }
      }
    }
    if (!acc_out) {
      for (int j = 0; j < NB; j++) {
        const __m512 f = _mm512_permutexvar_ps(perm_out, facc[j]);
        const __m512 su = _mm512_mul_ps(_mm512_loadu_ps(s_row + (nb + j) * 16), _mm512_set1_ps(unit));
        const __m512 t = _mm512_sub_ps(f, _mm512_set1_ps(cc));
        _mm512_storeu_ps(y + (nb + j) * 16, _mm512_mul_ps(su, t));
      }
    }
  }
  if (NB > 1 && nb < nb1) {
    gemv_core(streams, N, K, a, scale, cc, s_row, unit, y, acc_out, nb, nb1, MODE, FB, SC, W, 1);
  }
}

typedef void (*fitq2_core_fn)(const uint32_t *, int, int, const int8_t *, const float *, float, const float *,
                              float, float *, int32_t *, int, int);
typedef void (*fitq2_tile_fn)(const uint32_t *, uint8_t *);

#define FITQ2_SPECIALIZE(NAME, MODE, FB, SC, W)                                                        \
  __attribute__((noinline)) void fitq2_gemv_core_##NAME(                                               \
      const uint32_t *streams, int N, int K, const int8_t *a, const float *scale, float cc,           \
      const float *s_row, float unit, float *y, int32_t *acc_out, int nb0, int nb1) {                 \
    gemv_core(streams, N, K, a, scale, cc, s_row, unit, y, acc_out, nb0, nb1, MODE, FB, SC, W,       \
              FITQ2_NB);                                                                               \
  }                                                                                                    \
  static void fitq2_tile_##NAME(const uint32_t *w, uint8_t *out) { tile_store_q(w, out, MODE, FB, SC); }

/* exported (non-static) so the benchmark can locate the hot loop with objdump */
void fitq2_gemv_core_fq2(const uint32_t *, int, int, const int8_t *, const float *, float, const float *, float,
                         float *, int32_t *, int, int);
void fitq2_gemv_core_fq3(const uint32_t *, int, int, const int8_t *, const float *, float, const float *, float,
                         float *, int32_t *, int, int);
void fitq2_gemv_core_fq4(const uint32_t *, int, int, const int8_t *, const float *, float, const float *, float,
                         float *, int32_t *, int, int);
void fitq2_gemv_core_fq6(const uint32_t *, int, int, const int8_t *, const float *, float, const float *, float,
                         float *, int32_t *, int, int);
FITQ2_SPECIALIZE(fq2, FITQ2_MODE_Q3, 0, 1, 16)
FITQ2_SPECIALIZE(fq3, FITQ2_MODE_Q2, 1, 1, 24)
FITQ2_SPECIALIZE(fq4, FITQ2_MODE_Q3, 2, 1, 32)
FITQ2_SPECIALIZE(fq6, FITQ2_MODE_Q4, 4, 3, 48)

static int pick(const fitq2_code *c, fitq2_core_fn *core, fitq2_tile_fn *tile) {
  if (!fitq2_avx512_supported(c)) return -1;
  if (strcmp(c->name, "fq2") == 0) { *core = fitq2_gemv_core_fq2; *tile = fitq2_tile_fq2; return 0; }
  if (strcmp(c->name, "fq3") == 0) { *core = fitq2_gemv_core_fq3; *tile = fitq2_tile_fq3; return 0; }
  if (strcmp(c->name, "fq4") == 0) { *core = fitq2_gemv_core_fq4; *tile = fitq2_tile_fq4; return 0; }
  if (strcmp(c->name, "fq6") == 0) { *core = fitq2_gemv_core_fq6; *tile = fitq2_tile_fq6; return 0; }
  return -1;
}

static int shape_ok(int N, int K) { return N > 0 && K > 0 && N % 16 == 0 && K % FITQ2_A8_BLOCK == 0; }

int fitq2_decode_tile_avx512(const fitq2_code *c, const uint32_t *w, uint8_t *out_q) {
  fitq2_core_fn core;
  fitq2_tile_fn tile;
  if (pick(c, &core, &tile) != 0) return -1;
  tile(w, out_q);
  return 0;
}

int fitq2_gemv_acc_avx512(const fitq2_code *c, const uint32_t *streams, int N, int K, const int8_t *a,
                          int32_t *acc) {
  fitq2_core_fn core;
  fitq2_tile_fn tile;
  if (pick(c, &core, &tile) != 0 || !shape_ok(N, K)) return -1;
  core(streams, N, K, a, NULL, 0.0f, NULL, 0.0f, NULL, acc, 0, N / 16);
  return 0;
}

int fitq2_gemv_avx512_range(const fitq2_code *c, const uint32_t *streams, int N, int K, const int8_t *a,
                            const float *scale, float corr, const float *s_row, float unit, float *y,
                            int nb0, int nb1) {
  fitq2_core_fn core;
  fitq2_tile_fn tile;
  if (pick(c, &core, &tile) != 0 || !shape_ok(N, K)) return -1;
  if (nb0 < 0 || nb1 > N / 16 || nb0 > nb1) return -1;
  const float cc = c->centre * corr;
  core(streams, N, K, a, scale, cc, s_row, unit, y, NULL, nb0, nb1);
  return 0;
}

int fitq2_gemv_avx512(const fitq2_code *c, const uint32_t *streams, int N, int K, const int8_t *a,
                      const float *scale, const int32_t *sum_a, const float *s_row, float unit, float *y) {
  const float corr = fitq2_centre_corr(scale, sum_a, K / FITQ2_A8_BLOCK);
  return fitq2_gemv_avx512_range(c, streams, N, K, a, scale, corr, s_row, unit, y, 0, N / 16);
}

void fitq2_quantize_a8_avx512(const float *x, int n, int8_t *a_out, float *scale_out, int32_t *sum_a_out) {
  const __m512 absmask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  for (int b0 = 0; b0 < n; b0 += FITQ2_A8_BLOCK) {
    __m512 v[8];
    __m512 m = _mm512_setzero_ps();
    for (int i = 0; i < 8; i++) {
      v[i] = _mm512_loadu_ps(x + b0 + 16 * i);
      m = _mm512_max_ps(m, _mm512_and_ps(v[i], absmask));
    }
    float amax = _mm512_reduce_max_ps(m);
    if (amax < 1e-8f) amax = 1e-8f;
    const float s_inv = 127.0f / amax;
    scale_out[b0 / FITQ2_A8_BLOCK] = amax / 127.0f;
    const __m512 si = _mm512_set1_ps(s_inv);
    const __m512 lo = _mm512_set1_ps(-127.0f), hi = _mm512_set1_ps(127.0f);
    __m512i s = _mm512_setzero_si512();
    for (int i = 0; i < 8; i++) {
      __m512 r = _mm512_roundscale_ps(_mm512_mul_ps(v[i], si), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      r = _mm512_min_ps(_mm512_max_ps(r, lo), hi);
      const __m512i ri = _mm512_cvtps_epi32(r);
      s = _mm512_add_epi32(s, ri);
      _mm_storeu_si128((__m128i *)(a_out + b0 + 16 * i), _mm512_cvtsepi32_epi8(ri));
    }
    if (sum_a_out) sum_a_out[b0 / FITQ2_A8_BLOCK] = _mm512_reduce_add_epi32(s);
  }
}

/* same butterfly order as fitq2_rotate128_ref, so the result is bit-identical */
void fitq2_rotate128_avx512(float *x, int n, const uint32_t *sign_bits) {
  const __m512 norm = _mm512_set1_ps(0.08838834764831845f);
  const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  for (int b0 = 0; b0 < n; b0 += 128) {
    __m512 v[8];
    for (int i = 0; i < 8; i++) {
      v[i] = _mm512_loadu_ps(x + b0 + 16 * i);
      if (sign_bits) {
        const int gi = b0 + 16 * i;
        const __mmask16 neg = (__mmask16)((sign_bits[gi >> 5] >> (gi & 31)) & 0xFFFFu);
        v[i] = _mm512_mask_xor_ps(v[i], neg, v[i], _mm512_set1_ps(-0.0f)); /* exact sign flip like -x */
      }
    }
    for (int h = 1; h < 16; h <<= 1) {
      const __m512i px = _mm512_xor_si512(lane, _mm512_set1_epi32(h));
      const __mmask16 hi = _mm512_test_epi32_mask(lane, _mm512_set1_epi32(h));
      for (int i = 0; i < 8; i++) {
        const __m512 w = _mm512_permutexvar_ps(px, v[i]);
        /* lane with bit clear: p + q ; lane with bit set: p - q where p = partner (w), q = self */
        v[i] = _mm512_mask_blend_ps(hi, _mm512_add_ps(v[i], w), _mm512_sub_ps(w, v[i]));
      }
    }
    for (int h = 1; h < 8; h <<= 1) {
      for (int i = 0; i < 8; i++) {
        if (i & h) continue;
        const __m512 p = v[i], q = v[i + h];
        v[i] = _mm512_add_ps(p, q);
        v[i + h] = _mm512_sub_ps(p, q);
      }
    }
    for (int i = 0; i < 8; i++) _mm512_storeu_ps(x + b0 + 16 * i, _mm512_mul_ps(v[i], norm));
  }
}

#else /* !FITQ2_HAVE_AVX512 */

int fitq2_decode_tile_avx512(const fitq2_code *c, const uint32_t *w, uint8_t *out_q) {
  (void)c; (void)w; (void)out_q;
  return -1;
}
int fitq2_gemv_acc_avx512(const fitq2_code *c, const uint32_t *streams, int N, int K, const int8_t *a,
                          int32_t *acc) {
  (void)c; (void)streams; (void)N; (void)K; (void)a; (void)acc;
  return -1;
}
int fitq2_gemv_avx512_range(const fitq2_code *c, const uint32_t *streams, int N, int K, const int8_t *a,
                            const float *scale, float corr, const float *s_row, float unit, float *y,
                            int nb0, int nb1) {
  (void)c; (void)streams; (void)N; (void)K; (void)a; (void)scale; (void)corr; (void)s_row; (void)unit;
  (void)y; (void)nb0; (void)nb1;
  return -1;
}
int fitq2_gemv_avx512(const fitq2_code *c, const uint32_t *streams, int N, int K, const int8_t *a,
                      const float *scale, const int32_t *sum_a, const float *s_row, float unit, float *y) {
  (void)c; (void)streams; (void)N; (void)K; (void)a; (void)scale; (void)sum_a; (void)s_row; (void)unit; (void)y;
  return -1;
}
void fitq2_quantize_a8_avx512(const float *x, int n, int8_t *a_out, float *scale_out, int32_t *sum_a_out) {
  fitq2_quantize_a8_ref(x, n, a_out, scale_out, sum_a_out);
}
void fitq2_rotate128_avx512(float *x, int n, const uint32_t *sign_bits) { fitq2_rotate128_ref(x, n, sign_bits); }

#endif
