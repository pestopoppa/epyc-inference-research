/* Clean-room batched-query shared-prefix attention (AVX-512F) with private-tail
 * online-softmax merge. Original work derived from the attention identity
 *   softmax(s) . V = sum_i exp(m_i - m) * acc_i / sum_i exp(m_i - m) * l_i
 * Build: gcc -O3 -mavx512f -mavx512vl -mavx512bw -mfma -shared -fPIC -o x.so this.c -lm
 * Layout: one KV head, head_dim D (multiple of 16), row-major float32.
 */
#include <math.h>
#include <stddef.h>
#include <immintrin.h>

#define KVB_MAX_Q 8

static inline float dot16(const float *a, const float *b, int D) {
    __m512 acc = _mm512_setzero_ps();
    for (int d = 0; d < D; d += 16)
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + d), _mm512_loadu_ps(b + d), acc);
    return _mm512_reduce_add_ps(acc);
}

/* Partial attention of nq<=8 queries over L shared rows. Each K/V row is
 * streamed once and reused for all nq queries. Outputs unnormalised acc[nq*D],
 * running max m[nq], running denominator l[nq]. Returns 0 or -1 on bad args. */
int kvb_partial_shared(int nq, int D, const float *Q, const float *K,
                       const float *V, long L, float scale,
                       float *acc, float *m, float *l) {
    if (nq < 1 || nq > KVB_MAX_Q || D < 16 || (D & 15)) return -1;
    for (int q = 0; q < nq; q++) {
        m[q] = -INFINITY; l[q] = 0.0f;
        for (int d = 0; d < D; d++) acc[(size_t)q * D + d] = 0.0f;
    }
    for (long t = 0; t < L; t++) {
        const float *k = K + (size_t)t * D, *v = V + (size_t)t * D;
        for (int q = 0; q < nq; q++) {
            float s = dot16(Q + (size_t)q * D, k, D) * scale;
            float *a = acc + (size_t)q * D;
            float mn = s > m[q] ? s : m[q];
            float corr = (m[q] == -INFINITY) ? 0.0f : expf(m[q] - mn);
            float p = expf(s - mn);
            __m512 vc = _mm512_set1_ps(corr), vp = _mm512_set1_ps(p);
            for (int d = 0; d < D; d += 16) {
                __m512 x = _mm512_mul_ps(_mm512_loadu_ps(a + d), vc);
                x = _mm512_fmadd_ps(vp, _mm512_loadu_ps(v + d), x);
                _mm512_storeu_ps(a + d, x);
            }
            l[q] = l[q] * corr + p;
            m[q] = mn;
        }
    }
    return 0;
}

/* Merge two partials (A,B) for nq rows into normalised out[nq*D].
 * Uses the common maximum; an empty partial has m=-inf, l=0. */
int kvb_merge(int nq, int D, const float *accA, const float *mA, const float *lA,
              const float *accB, const float *mB, const float *lB, float *out) {
    if (nq < 1 || nq > KVB_MAX_Q || D < 16 || (D & 15)) return -1;
    for (int q = 0; q < nq; q++) {
        float M = mA[q] > mB[q] ? mA[q] : mB[q];
        float wa = (mA[q] == -INFINITY) ? 0.0f : expf(mA[q] - M);
        float wb = (mB[q] == -INFINITY) ? 0.0f : expf(mB[q] - M);
        float den = wa * lA[q] + wb * lB[q];
        if (!(den > 0.0f)) return -2;
        __m512 va = _mm512_set1_ps(wa / den), vb = _mm512_set1_ps(wb / den);
        for (int d = 0; d < D; d += 16) {
            __m512 x = _mm512_mul_ps(va, _mm512_loadu_ps(accA + (size_t)q * D + d));
            x = _mm512_fmadd_ps(vb, _mm512_loadu_ps(accB + (size_t)q * D + d), x);
            _mm512_storeu_ps(out + (size_t)q * D + d, x);
        }
    }
    return 0;
}

/* Full grouped op: shared prefix (Kp,Vp,Lp) + per-session private tails.
 * Kt/Vt are concatenated tails; tail_off[q]..tail_off[q]+tail_len[q] rows. */
int kvb_grouped_attn(int nq, int D, const float *Q, const float *Kp,
                     const float *Vp, long Lp, const float *Kt, const float *Vt,
                     const long *tail_off, const long *tail_len, float scale,
                     float *out) {
    float accA[KVB_MAX_Q * 256], accB[KVB_MAX_Q * 256];
    float mA[KVB_MAX_Q], lA[KVB_MAX_Q], mB[KVB_MAX_Q], lB[KVB_MAX_Q];
    if (D > 256) return -1;
    int rc = kvb_partial_shared(nq, D, Q, Kp, Vp, Lp, scale, accA, mA, lA);
    if (rc) return rc;
    for (int q = 0; q < nq; q++) {
        rc = kvb_partial_shared(1, D, Q + (size_t)q * D, Kt + (size_t)tail_off[q] * D,
                                Vt + (size_t)tail_off[q] * D, tail_len[q], scale,
                                accB + (size_t)q * D, mB + q, lB + q);
        if (rc) return rc;
    }
    return kvb_merge(nq, D, accA, mA, lA, accB, mB, lB, out);
}
