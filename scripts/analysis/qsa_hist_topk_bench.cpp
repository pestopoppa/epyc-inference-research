// Standalone Zen5 microbench: legacy heap top-k vs in-tree radix11 vs 256-bin dual-rank private-histogram top-k.
// usage: bench <scores.bin> <rows> <N> <K> <row_stride_rows> <reps>   (prints one JSON line)
#include "qsa_baseline_ops_extract.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>

// dual-rank: 8-bit private histograms (16 lanes) -> bucket b8; second 8-bit pass on bucket -> cutoff16
static bool topk_hist256(const float * src, int64_t n, int64_t k, ggml_topk_pair * h, int32_t * dst) {
    alignas(64) uint32_t hist[16][256] = {};
    alignas(64) uint32_t bins[16];
    int64_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const __m512 v = _mm512_loadu_ps(src + j);
        if (_mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q)) return false;
        _mm512_store_si512((__m512i *) bins, _mm512_srli_epi32(ggml_topk_f32_to_ord_512(v), 24));
        for (int u = 0; u < 16; ++u) ++hist[u][bins[u]];
    }
    for (; j < n; ++j) { if (std::isnan(src[j])) return false; ++hist[0][ggml_topk_f32_to_ord(src[j]) >> 24]; }
    int64_t count = 0; int b8 = 255;
    for (; b8 > 0; --b8) {
        int64_t c = 0; for (int u = 0; u < 16; ++u) c += hist[u][b8];
        if (count + c >= k) break;
        count += c;
    }
    // rank pass 2 inside bucket b8
    alignas(64) uint32_t h2[256] = {};
    const __m512i vb8 = _mm512_set1_epi32(b8);
    j = 0;
    alignas(64) uint32_t ord[16];
    for (; j + 16 <= n; j += 16) {
        const __m512i o = ggml_topk_f32_to_ord_512(_mm512_loadu_ps(src + j));
        const __mmask16 m = _mm512_cmpeq_epi32_mask(_mm512_srli_epi32(o, 24), vb8);
        if (!m) continue;
        _mm512_store_si512((__m512i *) ord, o);
        for (uint32_t mm = m; mm; mm &= mm - 1) ++h2[(ord[__builtin_ctz(mm)] >> 16) & 255];
    }
    for (; j < n; ++j) { const uint32_t o = ggml_topk_f32_to_ord(src[j]); if ((o >> 24) == (uint32_t) b8) ++h2[(o >> 16) & 255]; }
    int64_t cnt2 = count; int b16 = 255;
    for (; b16 > 0 && cnt2 + h2[b16] < k; --b16) cnt2 += h2[b16];
    if (h2[b16] > 4 * k) return false;
    const uint32_t cut = ((uint32_t) b8 << 8) | (uint32_t) b16;   // 16-bit prefix cutoff

    for (j = 0; j < k; ++j) h[j] = { src[j], (int32_t) j };
    for (int64_t p = (k - 2) / 2; ; --p) { ggml_topk_adjust_heap(h, p, k, h[p]); if (p == 0) break; }
    float top = h[0].v;
    for (j = k; j < n && (ggml_topk_f32_to_ord(top) >> 16) < cut; ++j)
        if (src[j] > top) { ggml_topk_adjust_heap(h, 0, k, { src[j], (int32_t) j }); top = h[0].v; }
    const __m512i vc = _mm512_set1_epi32((int) cut);
    __m512i idx = _mm512_add_epi32(_mm512_set1_epi32((int32_t) j), _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
    alignas(64) int32_t cand[16];
    for (; j + 16 <= n; j += 16) {
        const __m512i hi = _mm512_srli_epi32(ggml_topk_f32_to_ord_512(_mm512_loadu_ps(src + j)), 16);
        const __mmask16 m = _mm512_cmp_epu32_mask(hi, vc, _MM_CMPINT_NLT);
        _mm512_mask_compressstoreu_epi32(cand, m, idx);
        const int nc = __builtin_popcount((unsigned) m);
        for (int c = 0; c < nc; ++c) { const int32_t i = cand[c]; if (src[i] > top) { ggml_topk_adjust_heap(h, 0, k, { src[i], i }); top = h[0].v; } }
        idx = _mm512_add_epi32(idx, _mm512_set1_epi32(16));
    }
    for (; j < n; ++j) if (src[j] > top) { ggml_topk_adjust_heap(h, 0, k, { src[j], (int32_t) j }); top = h[0].v; }
    for (int64_t last = k; last > 1; ) { --last; const ggml_topk_pair v = h[last]; h[last] = h[0]; ggml_topk_adjust_heap(h, 0, last, v); }
    for (int64_t i = 0; i < k; ++i) dst[i] = h[i].i;
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 7) return 2;
    const int64_t rows = atoll(argv[2]), N = atoll(argv[3]), K = atoll(argv[4]), stride = atoll(argv[5]); const int reps = atoi(argv[6]);
    FILE * f = fopen(argv[1], "rb"); if (!f) return 3;
    std::vector<float> buf(rows * N);
    for (int64_t r = 0; r < rows; ++r) { fseek(f, (long) (r * stride * N * 4), SEEK_SET); if (fread(&buf[r * N], 4, N, f) != (size_t) N) return 4; }
    fclose(f);
    std::vector<ggml_topk_pair> h(N + 64); std::vector<int32_t> ref(rows * K), o1(K), o2(K);
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto us = [&](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
    double t_leg = 1e18, t_r11 = 1e18, t_h256 = 1e18; int mm_r11 = 0, mm_h = 0, fb_r11 = 0, fb_h = 0, set_mm = 0;
    for (int rep = 0; rep < reps; ++rep) {
        auto t0 = now(); for (int64_t r = 0; r < rows; ++r) ggml_topk_exact_row(&buf[r * N], N, K, h.data(), &ref[r * K]);
        t_leg = std::min(t_leg, us(t0, now()) / rows);
        t0 = now(); int fb = 0; for (int64_t r = 0; r < rows; ++r) { if (!ggml_topk_prefill_radix_row(&buf[r * N], N, K, h.data(), o1.data())) { ++fb; ggml_topk_exact_row(&buf[r * N], N, K, h.data(), o1.data()); } }
        t_r11 = std::min(t_r11, us(t0, now()) / rows); fb_r11 = fb;
        t0 = now(); fb = 0; for (int64_t r = 0; r < rows; ++r) { if (!topk_hist256(&buf[r * N], N, K, h.data(), o2.data())) { ++fb; ggml_topk_exact_row(&buf[r * N], N, K, h.data(), o2.data()); } }
        t_h256 = std::min(t_h256, us(t0, now()) / rows); fb_h = fb;
    }
    for (int64_t r = 0; r < rows; ++r) {   // parity (outside timing): exact ordered output identity + set identity
        ggml_topk_exact_row(&buf[r * N], N, K, h.data(), &ref[r * K]);
        if (!ggml_topk_prefill_radix_row(&buf[r * N], N, K, h.data(), o1.data())) ggml_topk_exact_row(&buf[r * N], N, K, h.data(), o1.data());
        if (!topk_hist256(&buf[r * N], N, K, h.data(), o2.data())) ggml_topk_exact_row(&buf[r * N], N, K, h.data(), o2.data());
        mm_r11 += memcmp(o1.data(), &ref[r * K], K * 4) != 0; mm_h += memcmp(o2.data(), &ref[r * K], K * 4) != 0;
        std::vector<int32_t> a(o2), b(&ref[r * K], &ref[r * K] + K); std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end()); set_mm += a != b;
    }
    printf("{\"N\":%lld,\"K\":%lld,\"rows\":%lld,\"us_row_legacy\":%.3f,\"us_row_radix11\":%.3f,\"us_row_hist256\":%.3f,\"mismatch_radix11\":%d,\"mismatch_hist256\":%d,\"set_mismatch_hist256\":%d,\"fallback_radix11\":%d,\"fallback_hist256\":%d}\n",
        (long long) N, (long long) K, (long long) rows, t_leg, t_r11, t_h256, mm_r11, mm_h, set_mm, fb_r11, fb_h);
}
