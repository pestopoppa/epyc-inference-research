/* SPDX-License-Identifier: Apache-2.0
 * Astra Audit #2 S1: fq3 GEMV NB=4 (baseline, verbatim original core) vs NB=2 (spill-free candidate).
 * Includes the original translation unit so every helper and the baseline stay byte-identical.
 * CLI:  fitq2_nb2 verify N K seed          -> dumps acc_out hex for ref/nb4/nb2
 *       fitq2_nb2 bench  N K reps nb(2|4) [threads]  -> prints "ns_per_call=<f>" and checksum  */
#include "fitq2_zen5.c"

#if FITQ2_HAVE_AVX512
#include <stdio.h>
#include <omp.h>
#include <time.h>

#define FQ3_W 24

/* baseline: the original NB=4 core, fq3 specialisation */
__attribute__((noinline)) void fq3_gemv_nb4(const uint32_t *streams, int N, int K, const int8_t *a,
                                            const float *scale, float cc, const float *s_row, float unit,
                                            float *y, int32_t *acc_out, int nb0, int nb1) {
  gemv_core(streams, N, K, a, scale, cc, s_row, unit, y, acc_out, nb0, nb1, FITQ2_MODE_Q2, 1, 1, FQ3_W, 4);
}

/* fq3 (Q2, FB=1, SC=1) group decoder with only 6 resident constants. Group g's vpermb / vpermd index
 * vectors equal group 0's plus 16g bytes / 2g dwords (the instructions ignore the high index bits), which
 * is the same as permuting a rotated source: valignd(x, x, n) gives x[(i+n)&15]. That needs no per-group
 * constant registers, which is what forced the NB=2 loop to spill. Bit-identical to decode_group(). */
typedef struct { __m512i idx0, fidx0, frot, k0v, m0f, fmask; } fq3_const;
#define FQ3_ROT(x, n) _mm512_alignr_epi32((x), (x), (n))
FQ_INLINE __m512i fq3_decode_group(const fq3_const *k, const __m512i coarse, const __m512i fine0, const int g) {
  const __m512i cg = g == 0 ? coarse : g == 1 ? FQ3_ROT(coarse, 4) : g == 2 ? FQ3_ROT(coarse, 8) : FQ3_ROT(coarse, 12);
  const __m512i fg = g == 0 ? fine0 : g == 1 ? FQ3_ROT(fine0, 2) : g == 2 ? FQ3_ROT(fine0, 4) : FQ3_ROT(fine0, 6);
  const __m512i st = _mm512_permutexvar_epi8(k->idx0, cg);
  const __m512i A = _mm512_mullo_epi32(st, k->k0v);
  const __m512i cw = _mm512_add_epi32(_mm512_and_si512(A, k->m0f), _mm512_and_si512(_mm512_srli_epi32(A, 4), k->m0f));
  const __m512i fr = _mm512_rolv_epi32(_mm512_permutexvar_epi32(k->fidx0, fg), k->frot);
  return _mm512_add_epi32(cw, _mm512_and_si512(fr, k->fmask));
}

FQ_INLINE void fq3_tile_dp(const fq3_const *k, const uint32_t *w, __m512i acc[4], const __m512i av) {
  const __m512i coarse = _mm512_loadu_si512((const void *)w);
  const __m512i fine0 = _mm512_maskz_loadu_epi32((__mmask16)0x00FF, (const void *)(w + 16));
  acc[0] = _mm512_dpbusd_epi32(acc[0], fq3_decode_group(k, coarse, fine0, 0), av);
  acc[1] = _mm512_dpbusd_epi32(acc[1], fq3_decode_group(k, coarse, fine0, 1), av);
  acc[2] = _mm512_dpbusd_epi32(acc[2], fq3_decode_group(k, coarse, fine0, 2), av);
  acc[3] = _mm512_dpbusd_epi32(acc[3], fq3_decode_group(k, coarse, fine0, 3), av);
}

/* single odd n-tile leftover (outside the audited NB=2 loop) */
__attribute__((noinline)) static void fq3_tail1(const uint32_t *streams, int N, int K, const int8_t *a,
                                                const float *scale, float cc, const float *s_row, float unit,
                                                float *y, int32_t *acc_out, int nb, int nb1) {
  gemv_core(streams, N, K, a, scale, cc, s_row, unit, y, acc_out, nb, nb1, FITQ2_MODE_Q2, 1, 1, FQ3_W, 1);
}

/* candidate: 2 n-tiles per k step -> 8 int accumulators + 2 fp accumulators. ACC=1 is the
 * deterministic verification twin (stores exact int32 block dots); ACC=0 is the timed FP kernel. */
FQ_INLINE void nb2_body(const uint32_t *streams, int N, int K, const int8_t *a, const float *scale, float cc,
                        const float *s_row, float unit, float *y, int32_t *acc_out, int nb0, int nb1,
                        const int ACC) {
  const int nKB = K / 16, nBlk = K / FITQ2_A8_BLOCK;
  const size_t rstride = (size_t)nKB * FQ3_W;
  fq3_const kc = { _mm512_load_si512((const void *)g_idx_state[0]), _mm512_load_si512((const void *)g_fidx[1][0]),
                   _mm512_load_si512((const void *)g_frot[1]), _mm512_load_si512((const void *)g_k0v),
                   _mm512_set1_epi32(0x0F0F0F0F), _mm512_set1_epi32(0x08080808) };
  int nb = nb0;
  for (; nb + 2 <= nb1; nb += 2) {
    __m512 f0 = _mm512_setzero_ps(), f1 = _mm512_setzero_ps();
    const uint32_t *base = streams + (size_t)nb * rstride;
    for (int b = 0; b < nBlk; b++) {
      __m512i a0[4], a1[4];
      for (int g = 0; g < 4; g++) a0[g] = a1[g] = _mm512_setzero_si512();
      _Pragma("GCC unroll 2") /* breaks GCC loop-carried accumulator copies: removes the last ZMM spill */
      for (int kb = 8 * b; kb < 8 * b + 8; kb++) {
        const __m512i av = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(a + 16 * kb)));
        const uint32_t *tp = base + (size_t)kb * FQ3_W;
        _mm_prefetch((const char *)(tp + (size_t)FITQ2_PF_KB * FQ3_W), _MM_HINT_T0);
        _mm_prefetch((const char *)(tp + rstride + (size_t)FITQ2_PF_KB * FQ3_W), _MM_HINT_T0);
        fq3_tile_dp(&kc, tp, a0, av);
        fq3_tile_dp(&kc, tp + rstride, a1, av);
      }
      const __m512i r0 = reduce4(a0), r1 = reduce4(a1);
      const __m512i perm_out = _mm512_load_si512((const void *)g_perm_out);
      if (ACC) {
        int32_t t0[16], t1[16];
        _mm512_storeu_si512((void *)t0, _mm512_permutexvar_epi32(perm_out, r0));
        _mm512_storeu_si512((void *)t1, _mm512_permutexvar_epi32(perm_out, r1));
        for (int i = 0; i < 16; i++) {
          acc_out[(size_t)(nb * 16 + i) * nBlk + b] = t0[i];
          acc_out[(size_t)((nb + 1) * 16 + i) * nBlk + b] = t1[i];
        }
      } else {
        const __m512 sb = _mm512_set1_ps(scale[b]);
        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(r0), sb, f0);
        f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(r1), sb, f1);
      }
    }
    if (!ACC) {
      const __m512i perm_out = _mm512_load_si512((const void *)g_perm_out);
      const __m512 uv = _mm512_set1_ps(unit), cv = _mm512_set1_ps(cc);
      _mm512_storeu_ps(y + nb * 16, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(s_row + nb * 16), uv),
                                                  _mm512_sub_ps(_mm512_permutexvar_ps(perm_out, f0), cv)));
      _mm512_storeu_ps(y + (nb + 1) * 16, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(s_row + (nb + 1) * 16), uv),
                                                        _mm512_sub_ps(_mm512_permutexvar_ps(perm_out, f1), cv)));
    }
  }
  if (nb < nb1) fq3_tail1(streams, N, K, a, scale, cc, s_row, unit, y, ACC ? acc_out : NULL, nb, nb1);
}

__attribute__((noinline)) void fq3_gemv_nb2(const uint32_t *streams, int N, int K, const int8_t *a,
                                            const float *scale, float cc, const float *s_row, float unit,
                                            float *y, int32_t *acc_out, int nb0, int nb1) {
  (void)acc_out; /* FP kernel only; exact-int twin is fq3_gemv_nb2_acc */
  nb2_body(streams, N, K, a, scale, cc, s_row, unit, y, NULL, nb0, nb1, 0);
}
__attribute__((noinline)) void fq3_gemv_nb2_acc(const uint32_t *streams, int N, int K, const int8_t *a,
                                                const float *scale, float cc, const float *s_row, float unit,
                                                float *y, int32_t *acc_out, int nb0, int nb1) {
  nb2_body(streams, N, K, a, scale, cc, s_row, unit, y, acc_out, nb0, nb1, 1);
}

typedef void (*core_fn)(const uint32_t *, int, int, const int8_t *, const float *, float, const float *, float,
                        float *, int32_t *, int, int);

typedef struct {
  int N, K;
  uint32_t *w;
  int8_t *a;
  float *scale, *s_row;
  int32_t *sum_a;
  float cc, unit;
} prob_t;

static uint64_t rng_s;
static uint32_t rnd(void) {
  rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17;
  return (uint32_t)(rng_s >> 16);
}

static int prob_init(prob_t *p, int N, int K, uint64_t seed) {
  const fitq2_code *c = fitq2_code_by_name("fq3");
  if (!c || !shape_ok(N, K) || K % 16) return -1;
  p->N = N; p->K = K;
  const size_t ntile = (size_t)(N / 16) * (K / 16), nBlk = K / FITQ2_A8_BLOCK;
  if (posix_memalign((void **)&p->w, 64, ((ntile * FQ3_W * 4 + 63) / 64) * 64 + 64)) return -1;
  p->a = malloc(K);
  p->scale = malloc(4 * nBlk); p->sum_a = malloc(4 * nBlk); p->s_row = malloc(4 * (size_t)N);
  float *x = malloc(4 * (size_t)K);
  if (!p->w || !p->a || !p->scale || !p->sum_a || !p->s_row || !x) return -1;
  rng_s = seed ? seed : 1;
  for (size_t t = 0; t < ntile; t++) fitq2_random_ring(c, 256, ((uint64_t)rnd() << 32) | rnd(), p->w + t * FQ3_W);
  for (int i = 0; i < K; i++) x[i] = ((int)(rnd() % 20001) - 10000) / 3000.0f;
  if (K >= 128) x[5] = 40.0f; /* outlier */
  for (int i = 0; i < N; i++) p->s_row[i] = 0.5f + (rnd() % 1000) / 1000.0f;
  fitq2_quantize_a8_ref(x, K, p->a, p->scale, p->sum_a);
  free(x);
  p->unit = fitq2_u32_to_f32(c->unit_u32);
  p->cc = c->centre * fitq2_centre_corr(p->scale, p->sum_a, (int)nBlk);
  return 0;
}

static void run(core_fn f, const prob_t *p, float *y, int32_t *acc, int nt) {
  const int nNB = p->N / 16;
  if (nt <= 1) {
    f(p->w, p->N, p->K, p->a, p->scale, p->cc, p->s_row, p->unit, y, acc, 0, nNB);
    return;
  }
#pragma omp parallel num_threads(nt)
  {
    const int t = omp_get_thread_num(), n = omp_get_num_threads();
    const int per = (nNB / n + 1) & ~1; /* even n-tile chunks so NB=2/4 tails stay rare */
    int lo = t * per, hi = lo + per;
    if (lo > nNB) lo = nNB;
    if (hi > nNB || t == n - 1) hi = nNB;
    if (lo < hi) f(p->w, p->N, p->K, p->a, p->scale, p->cc, p->s_row, p->unit, y, acc, lo, hi);
  }
}

static void dump_hex(const char *tag, const int32_t *v, size_t n) {
  uint64_t h = 1469598103934665603ull;
  printf("%s:", tag);
  for (size_t i = 0; i < n; i++) {
    printf("%s%08x", i ? "," : "", (unsigned)v[i]);
    h = (h ^ (uint32_t)v[i]) * 1099511628211ull;
  }
  printf("\n%s_fnv=%016llx\n", tag, (unsigned long long)h);
}

int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: verify N K seed | bench N K reps nb [threads]\n"); return 2; }
  const int N = atoi(argv[2]), K = atoi(argv[3]);
  prob_t p;
  if (prob_init(&p, N, K, strcmp(argv[1], "verify") == 0 ? strtoull(argv[4], 0, 10) : 12345) != 0) {
    fprintf(stderr, "bad shape\n");
    return 2;
  }
  const size_t nacc = (size_t)N * (K / FITQ2_A8_BLOCK);
  float *y = calloc(N, 4);
  int32_t *acc = calloc(nacc, 4);
  if (strcmp(argv[1], "verify") == 0) {
    const fitq2_code *c = fitq2_code_by_name("fq3");
    fitq2_gemv_acc_ref(c, p.w, N, K, p.a, acc);
    dump_hex("ref", acc, nacc);
    float *yr = calloc(N, 4);
    fitq2_gemv_ref(c, p.w, N, K, p.a, p.scale, p.sum_a, p.s_row, p.unit, yr);
    core_fn fs[2] = { fq3_gemv_nb4, fq3_gemv_nb2_acc };
    const char *nm[2] = { "nb4", "nb2" };
    for (int i = 0; i < 2; i++) {
      memset(acc, 0xAA, nacc * 4);
      fs[i](p.w, N, K, p.a, p.scale, p.cc, p.s_row, p.unit, y, acc, 0, N / 16);
      dump_hex(nm[i], acc, nacc);
      (i ? fq3_gemv_nb2 : fq3_gemv_nb4)(p.w, N, K, p.a, p.scale, p.cc, p.s_row, p.unit, y, NULL, 0, N / 16);
      printf("%s_y_bitexact_vs_ref=%d\n", nm[i], memcmp(y, yr, 4 * (size_t)N) == 0);
    }
    return 0;
  }
  const int reps = atoi(argv[4]), nb = atoi(argv[5]), nt = argc > 6 ? atoi(argv[6]) : 1;
  core_fn f = nb == 2 ? fq3_gemv_nb2 : fq3_gemv_nb4;
  run(f, &p, y, NULL, nt);
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  for (int r = 0; r < reps; r++) run(f, &p, y, NULL, nt);
  clock_gettime(CLOCK_MONOTONIC, &t1);
  const double ns = ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / reps;
  uint32_t cs = 0;
  for (int i = 0; i < N; i++) cs = cs * 31u + fitq2_f32_to_u32(y[i]);
  printf("nb=%d threads=%d ns_per_call=%.1f checksum=%08x\n", nb, nt, ns, cs);
  return 0;
}
#else
#include <stdio.h>
int main(void) { fprintf(stderr, "AVX512 VNNI/VBMI not compiled\n"); return 3; }
#endif
