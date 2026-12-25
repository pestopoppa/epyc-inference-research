#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <immintrin.h>
struct ggml_topk_pair { float v; int32_t i; };

static inline void ggml_topk_push_heap(ggml_topk_pair * first, int64_t hole, int64_t top, ggml_topk_pair value) {
    int64_t parent = (hole - 1) / 2;
    while (hole > top && first[parent].v > value.v) {
        first[hole] = first[parent];
        hole   = parent;
        parent = (hole - 1) / 2;
    }
    first[hole] = value;
}

static inline void ggml_topk_adjust_heap(ggml_topk_pair * first, int64_t hole, int64_t len, ggml_topk_pair value) {
    const int64_t top = hole;
    int64_t second = hole;
    while (second < (len - 1) / 2) {
        second = 2 * (second + 1);
        if (first[second].v > first[second - 1].v) {
            second--;
        }
        first[hole] = first[second];
        hole = second;
    }
    if ((len & 1) == 0 && second == (len - 2) / 2) {
        second = 2 * (second + 1);
        first[hole] = first[second - 1];
        hole = second - 1;
    }
    ggml_topk_push_heap(first, hole, top, value);
}

static void ggml_topk_exact_row(const float * src, int64_t n, int64_t k, ggml_topk_pair * h, int32_t * dst) {
    for (int64_t j = 0; j < k; ++j) {
        h[j] = { src[j], (int32_t) j };
    }
    // __make_heap
    if (k >= 2) {
        for (int64_t parent = (k - 2) / 2; ; --parent) {
            ggml_topk_adjust_heap(h, parent, k, h[parent]);
            if (parent == 0) {
                break;
            }
        }
    }
    // __heap_select: element j enters iff src[j] > top (the evicted top's store into the tail is never read)
    int64_t j = k;
    float top = h[0].v;
    while (j < n) {
        // skip 16 at a time while none can enter; the scalar test below is the reference's own test
        while (j + 16 <= n) {
            int any = 0;
            for (int u = 0; u < 16; ++u) {
                any |= src[j + u] > top;
            }
            if (any) {
                break;
            }
            j += 16;
        }
        const int64_t end = std::min<int64_t>(n, j + 16);
        for (; j < end; ++j) {
            if (src[j] > top) {
                ggml_topk_adjust_heap(h, 0, k, { src[j], (int32_t) j });
                top = h[0].v;
            }
        }
    }
    // __sort_heap
    for (int64_t last = k; last > 1; ) {
        --last;
        const ggml_topk_pair value = h[last];
        h[last] = h[0];
        ggml_topk_adjust_heap(h, 0, last, value);
    }
    for (int64_t t = 0; t < k; ++t) {
        dst[t] = h[t].i;
    }
}
static inline uint32_t ggml_topk_f32_to_ord(float f) {
    if (f == 0.0f) f = 0.0f; // normalize -0.0f to +0.0f so radix ordering matches IEEE-754 ==
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

#if defined(__AVX512F__)
static inline __m512i ggml_topk_f32_to_ord_512(__m512 vf) {
    // vf + +0.0f maps -0.0f -> +0.0f without affecting any other finite/inf float
    const __m512i u    = _mm512_castps_si512(_mm512_add_ps(vf, _mm512_setzero_ps()));
    const __m512i sign = _mm512_set1_epi32((int) 0x80000000u);
    const __m512i neg  = _mm512_srai_epi32(u, 31);
    const __m512i mask = _mm512_or_si512(neg, sign);
    return _mm512_xor_si512(u, mask);
}
#endif

static bool ggml_topk_prefill_radix_row(const float * src, int64_t n, int64_t k,
                                        ggml_topk_pair * heap, int32_t * dst) {
    alignas(64) int32_t hist[2048] = {};
    int64_t j = 0;
#if defined(__AVX512F__)
    alignas(64) uint32_t bins[16];
    for (; j + 16 <= n; j += 16) {
        const __m512 v = _mm512_loadu_ps(src + j);
        if (_mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q)) return false;
        _mm512_store_si512((__m512i *) bins, _mm512_srli_epi32(ggml_topk_f32_to_ord_512(v), 21));
        for (int u = 0; u < 16; ++u) ++hist[bins[u]];
    }
#endif
    for (; j < n; ++j) {
        if (std::isnan(src[j])) return false;
        ++hist[ggml_topk_f32_to_ord(src[j]) >> 21];
    }
    int64_t count = 0;
    int bucket = 2047;
    for (; bucket > 0 && count + hist[bucket] < k; --bucket) count += hist[bucket];
    if (hist[bucket] > 4 * k) return false;

    for (j = 0; j < k; ++j) heap[j] = { src[j], (int32_t) j };
    for (int64_t parent = (k - 2) / 2; ; --parent) {
        ggml_topk_adjust_heap(heap, parent, k, heap[parent]);
        if (parent == 0) break;
    }
    float top = heap[0].v;
    for (j = k; j < n && (ggml_topk_f32_to_ord(top) >> 21) < (uint32_t) bucket; ++j) {
        if (src[j] > top) {
            ggml_topk_adjust_heap(heap, 0, k, { src[j], (int32_t) j });
            top = heap[0].v;
        }
    }
#if defined(__AVX512F__)
    const __m512i vb = _mm512_set1_epi32(bucket);
    const __m512i step = _mm512_set1_epi32(16);
    __m512i idx = _mm512_add_epi32(_mm512_set1_epi32((int32_t) j),
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    alignas(64) int32_t candidates[16];
    for (; j + 16 <= n; j += 16) {
        const __m512i hi = _mm512_srli_epi32(ggml_topk_f32_to_ord_512(_mm512_loadu_ps(src + j)), 21);
        const __mmask16 mask = _mm512_cmp_epu32_mask(hi, vb, _MM_CMPINT_NLT);
        _mm512_mask_compressstoreu_epi32(candidates, mask, idx);
        const int nc = __builtin_popcount((unsigned) mask);
        for (int c = 0; c < nc; ++c) {
            const int32_t i = candidates[c];
            if (src[i] > top) {
                ggml_topk_adjust_heap(heap, 0, k, { src[i], i });
                top = heap[0].v;
            }
        }
        idx = _mm512_add_epi32(idx, step);
    }
#endif
    for (; j < n; ++j) {
        if (src[j] > top) {
            ggml_topk_adjust_heap(heap, 0, k, { src[j], (int32_t) j });
            top = heap[0].v;
        }
    }
    for (int64_t last = k; last > 1; ) {
        --last;
        const ggml_topk_pair value = heap[last];
        heap[last] = heap[0];
        ggml_topk_adjust_heap(heap, 0, last, value);
    }
    for (int64_t i = 0; i < k; ++i) dst[i] = heap[i].i;
    return true;
}

