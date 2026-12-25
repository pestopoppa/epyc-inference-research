// Isolated Z1/Z2 MXFP4 verification kernels (baseline = v14@3be46ad2a, verbatim math).
// Build: g++ -O3 -march=native -shared -fPIC -fno-omit-frame-pointer -o libz1z2_verify.so z1z2_kernels.cpp
#include <immintrin.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#define NOINL __attribute__((noinline))
#define AINL  inline __attribute__((always_inline))

namespace {

constexpr int QK_MXFP4 = 32;
struct block_mxfp4   { uint8_t e; uint8_t qs[QK_MXFP4 / 2]; };
struct block_q8_2    { uint16_t d; uint16_t s; int8_t qs[32]; };
struct block_q8_2_x4 { uint16_t d[8]; int8_t qs[128]; };
static_assert(sizeof(block_mxfp4) == 17, "mxfp4 size");
static_assert(sizeof(block_q8_2_x4) == 4 * sizeof(block_q8_2), "q8_2_x4 size");

// Minimal DataInfo stand-in: dst row iy at s + iy*ld, activation row iy at cy + iy*by.
struct DataInfo {
    float * s; size_t ld; const char * cy; size_t by;
    const char * src1_row(int iy) const { return cy + (size_t) iy * by; }
    void store(int ix, int iy, float v) const { s[(size_t) iy * ld + ix] = v; }
};
template <int nrc, typename block_q8> struct Q8 {
    explicit Q8(const DataInfo & info) { for (int iy = 0; iy < nrc; ++iy) y[iy] = (const block_q8 *) info.src1_row(iy); }
    const block_q8 * y[nrc];
};

static inline float fp16_to_fp32(uint16_t h) { return _cvtsh_ss(h); }
#define GGML_FP16_TO_FP32(x) fp16_to_fp32(x)

static inline int hsum_i32_8(const __m256i a) {
    const __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extractf128_si256(a, 1));
    const __m128i hi64 = _mm_unpackhi_epi64(sum128, sum128);
    const __m128i sum64 = _mm_add_epi32(hi64, sum128);
    const __m128i hi32 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
}

static inline __m512 v_expf(__m512 x) {
  const __m512 r = _mm512_set1_ps(0x1.8p23f);
  const __m512 z = _mm512_fmadd_ps(x, _mm512_set1_ps(0x1.715476p+0f), r);
  const __m512 n = _mm512_sub_ps(z, r);
  const __m512 b =
      _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.7f7d1cp-20f),
                       _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.62e4p-1f), x));
  const __mmask16 d =
      _mm512_cmp_ps_mask(_mm512_abs_ps(n), _mm512_set1_ps(192), _CMP_GT_OQ);
  const __m512 u = _mm512_mul_ps(b, b);
  const __m512 j = _mm512_fmadd_ps(
      _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_set1_ps(0x1.0e4020p-7f), b,
                                      _mm512_set1_ps(0x1.573e2ep-5f)),
                      u,
                      _mm512_fmadd_ps(_mm512_set1_ps(0x1.555e66p-3f), b,
                                      _mm512_set1_ps(0x1.fffdb6p-2f))),
      u,
      _mm512_fmadd_ps(_mm512_set1_ps(0x1.ffffecp-1f), b, _mm512_set1_ps(1.0F)));
  const __m512 res = _mm512_scalef_ps(j, n);
  if (_mm512_kortestz(d, d))
    return res;
  const __m512 zero = _mm512_setzero_ps();
  const __m512 alt = _mm512_mask_blend_ps(
      _mm512_cmp_ps_mask(n, zero, _CMP_LE_OQ), _mm512_set1_ps(INFINITY), zero);
  return _mm512_mask_blend_ps(d, res, alt);
}
static inline __m512 v_silu(__m512 x) {
    const __m512 one = _mm512_set1_ps(1);
    const __m512 zero = _mm512_setzero_ps();
    const __m512 neg_x = _mm512_sub_ps(zero, x);
    const __m512 exp_neg_x = v_expf(neg_x);
    const __m512 one_plus_exp_neg_x = _mm512_add_ps(one, exp_neg_x);
    return _mm512_div_ps(x, one_plus_exp_neg_x);
}

static constexpr std::array<float, 256> iqk_make_e8m0_half_lut() {
    std::array<float, 256> lut{};
    float v = 0x1p-128f;
    for (int i = 0; i < 256; ++i) {
        lut[i] = v;
        if (i < 255) {
            v *= 2.0f;
        }
    }
    return lut;
}
static constexpr std::array<float, 256> k_e8m0_half_lut = iqk_make_e8m0_half_lut();
static_assert(k_e8m0_half_lut[0]   == 0x1p-128f, "e8m0 half lut[0] mismatch");
static_assert(k_e8m0_half_lut[128] == 1.0f,      "e8m0 half lut[128] mismatch");
static_assert(k_e8m0_half_lut[255] == 0x1p+127f, "e8m0 half lut[255] mismatch");

static inline __m512i load_mxfp4_mag_values_512() {
    static const uint8_t kvalues_mxfp4_mag[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, 1, 2, 3, 4, 6, 8, 12,
    };
    return _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) kvalues_mxfp4_mag));
}

// 1B / Z2-opt: vpermb LUT indexed by the low 6 bits (period 8 -> bit3 sign + bits 4,5 junk ignored).
alignas(64) static const uint8_t kvalues_mxfp4_mag64[64] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12,
    0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12,
};
// Negative control: entries 6/7 swapped (12 <-> 8) in the first period only.
alignas(64) static const uint8_t kvalues_mxfp4_mag64_bad[64] = {
    0, 1, 2, 3, 4, 6, 12, 8, 0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12,
    0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12,
};

static inline void iqk_mxfp4_unpack2_sign(
        const block_mxfp4 * blk, const __m512i z_m0f, const __m512i z_mag_lut,
        const __m512i z_sign8, __m512i & mag, __mmask64 & neg) {
    const __m256i q0  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk[0].qs));
    const __m256i q1  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk[1].qs));
    const __m512i q01 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
    const __m512i sh  = _mm512_mask_srli_epi16(q01, (__mmask32) 0xFF00FF00u, q01, 4);
    neg = _mm512_test_epi8_mask(sh, z_sign8);
    mag = _mm512_shuffle_epi8(z_mag_lut, _mm512_and_si512(sh, z_m0f));
}

static inline void iqk_mxfp4_unpack1_sign(
        const block_mxfp4 * blk, const __m256i m0f_256, const __m256i mag_lut_256,
        const __m256i sign8_256, __m256i & mag, __mmask32 & neg) {
    const __m256i q  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk->qs));
    const __m256i sh = _mm256_mask_srli_epi16(q, (__mmask16) 0xFF00u, q, 4);
    neg = _mm256_test_epi8_mask(sh, sign8_256);
    mag = _mm256_shuffle_epi8(mag_lut_256, _mm256_and_si256(sh, m0f_256));
}

// vpermb variants (no vpandd, no z_m0f).
static AINL void unpack2_sign_vpermb(const block_mxfp4 * __restrict blk, const __m512i lut64,
                                     const __m512i z_sign8, __m512i & mag, __mmask64 & neg) {
    const __m256i q0  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk[0].qs));
    const __m256i q1  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk[1].qs));
    const __m512i q01 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
    const __m512i sh  = _mm512_mask_srli_epi16(q01, (__mmask32) 0xFF00FF00u, q01, 4);
    neg = _mm512_test_epi8_mask(sh, z_sign8);
    mag = _mm512_permutexvar_epi8(sh, lut64);
}
static AINL void unpack1_sign_vpermb(const block_mxfp4 * __restrict blk, const __m256i lut32,
                                     const __m256i sign8_256, __m256i & mag, __mmask32 & neg) {
    const __m256i q  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) blk->qs));
    const __m256i sh = _mm256_mask_srli_epi16(q, (__mmask16) 0xFF00u, q, 4);
    neg = _mm256_test_epi8_mask(sh, sign8_256);
    mag = _mm256_permutexvar_epi8(sh, lut32);
}

static inline __m512 iqk_mxfp4_wscale2(uint8_t e0, uint8_t e1) {
    return _mm512_mask_broadcastss_ps(
        _mm512_broadcastss_ps(_mm_load_ss(&k_e8m0_half_lut[e0])),
        (__mmask16) 0xFF00u,
        _mm_load_ss(&k_e8m0_half_lut[e1]));
}
static inline __m512 iqk_mxfp4_vda01(__m128 da128) {
    return _mm512_mask_broadcastss_ps(_mm512_broadcastss_ps(da128), (__mmask16) 0xFF00u, _mm_permute_ps(da128, 0x55));
}
static inline __m512 iqk_mxfp4_vda23(__m128 da128) {
    return _mm512_mask_broadcastss_ps(_mm512_broadcastss_ps(_mm_permute_ps(da128, 0xAA)), (__mmask16) 0xFF00u,
                                      _mm_permute_ps(da128, 0xFF));
}
static inline __m512 iqk_mxfp4_vda_pair(const float * da_pair) {
    return _mm512_mask_broadcastss_ps(
        _mm512_broadcastss_ps(_mm_load_ss(da_pair + 0)), (__mmask16) 0xFF00u, _mm_load_ss(da_pair + 1));
}
static inline float iqk_mxfp4_clamp_swiglu_1(float g, float u, float limit) {
    if (limit > 1e-6f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        else if (u < -limit) u = -limit;
    }
    return (g / (1.0f + expf(-g))) * u;
}

// ============================================================================================
// Z1: fused up+gate ny1, r_mode == 1 (TILE_R=16) + remainder rows.  Shared epilogue pieces.
// ============================================================================================
#define Z1_PROLOGUE                                                                              \
    if (nrc_x <= 0) return;                                                                      \
    const int nb  = n / QK_MXFP4;                                                                \
    const int nb4 = nb / 4;                                                                      \
    const block_q8_2_x4 * y4 = (const block_q8_2_x4 *) info.src1_row(0);                        \
    const block_q8_2    * qy = (const block_q8_2    *) y4;                                       \
    const __m512i z_m0f       = _mm512_set1_epi8(0x0f);                                          \
    const __m512i z_mag_lut   = load_mxfp4_mag_values_512();                                     \
    const __m512i z_sign8     = _mm512_set1_epi8(0x08);                                          \
    const __m512i z_zero      = _mm512_setzero_si512();                                          \
    const __m256i m0f_256     = _mm512_castsi512_si256(z_m0f);                                   \
    const __m256i mag_lut_256 = _mm512_castsi512_si256(z_mag_lut);                               \
    const __m256i sign8_256   = _mm512_castsi512_si256(z_sign8);                                 \
    const __m256i zero_256    = _mm256_setzero_si256();                                          \
    (void) m0f_256; (void) mag_lut_256;                                                          \
    int ix = 0;                                                                                  \
    constexpr int TILE_R = 16;                                                                   \
    constexpr int MAX_PRE_NB = 512;                                                              \
    const bool use_pre = (nb4 > 0 && nb <= MAX_PRE_NB && (nrc_x - ix) >= 32);                   \
    alignas(64) float da_pre[MAX_PRE_NB];                                                        \
    if (use_pre) {                                                                               \
        for (int i4 = 0; i4 < nb4; ++i4) {                                                       \
            const __m128 da128 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));     \
            _mm_store_ps(da_pre + 4 * i4, da128);                                                \
        }                                                                                        \
    }

#define Z1_TILE_EPILOGUE                                                                         \
    __m512 vg = _mm512_load_ps(g_buf);                                                           \
    __m512 vu = _mm512_load_ps(u_buf);                                                           \
    if (limit > 1e-6f) {                                                                         \
        const __m512 vlim  = _mm512_set1_ps(limit);                                              \
        const __m512 vnlim = _mm512_set1_ps(-limit);                                             \
        vg = _mm512_min_ps(vg, vlim);                                                            \
        vu = _mm512_max_ps(vnlim, _mm512_min_ps(vu, vlim));                                      \
    }                                                                                            \
    _mm512_store_ps(g_buf, _mm512_mul_ps(v_silu(vg), vu));                                       \
    for (int r = 0; r < TILE_R; ++r) {                                                           \
        info.store(ix + r, 0, g_buf[r]);                                                         \
    }

// Verbatim v14 remainder (r_mode-independent) loop.
static NOINL void z1_remainder(int ix, int nb, int nb4, const block_q8_2_x4 * y4, const block_q8_2 * qy,
                               const void * vx_up, const void * vx_gate, size_t bx, const DataInfo & info,
                               int nrc_x, float limit) {
    const __m512i z_m0f       = _mm512_set1_epi8(0x0f);
    const __m512i z_mag_lut   = load_mxfp4_mag_values_512();
    const __m512i z_sign8     = _mm512_set1_epi8(0x08);
    const __m512i z_zero      = _mm512_setzero_si512();
    const __m256i m0f_256     = _mm512_castsi512_si256(z_m0f);
    const __m256i mag_lut_256 = _mm512_castsi512_si256(z_mag_lut);
    const __m256i sign8_256   = _mm512_castsi512_si256(z_sign8);
    const __m256i zero_256    = _mm256_setzero_si256();
    for (; ix < nrc_x; ++ix) {
        const block_mxfp4 * xg = (const block_mxfp4 *) ((const char *) vx_gate + (size_t) ix * bx);
        const block_mxfp4 * xu = (const block_mxfp4 *) ((const char *) vx_up   + (size_t) ix * bx);
        __m512 acc_g0 = _mm512_setzero_ps(), acc_g1 = _mm512_setzero_ps();
        __m512 acc_u0 = _mm512_setzero_ps(), acc_u1 = _mm512_setzero_ps();
        for (int i4 = 0; i4 < nb4; ++i4) {
            const __m128  da128    = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
            const __m512  vda01    = iqk_mxfp4_vda01(da128);
            const __m512  vda23    = iqk_mxfp4_vda23(da128);
            const __m512i ay01     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
            const __m512i ay23     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
            const __m512i ay01_neg = _mm512_sub_epi8(z_zero, ay01);
            const __m512i ay23_neg = _mm512_sub_epi8(z_zero, ay23);
            const int b0 = 4 * i4;
            __m512i   mag01, mag23;
            __mmask64 neg01, neg23;
            iqk_mxfp4_unpack2_sign(xg + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag01, neg01);
            const __m512i dg01 = _mm512_dpbusd_epi32(z_zero, mag01, _mm512_mask_blend_epi8(neg01, ay01, ay01_neg));
            acc_g0 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(xg[b0 + 0].e, xg[b0 + 1].e), vda01), _mm512_cvtepi32_ps(dg01), acc_g0);
            iqk_mxfp4_unpack2_sign(xg + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag23, neg23);
            const __m512i dg23 = _mm512_dpbusd_epi32(z_zero, mag23, _mm512_mask_blend_epi8(neg23, ay23, ay23_neg));
            acc_g1 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(xg[b0 + 2].e, xg[b0 + 3].e), vda23), _mm512_cvtepi32_ps(dg23), acc_g1);
            iqk_mxfp4_unpack2_sign(xu + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag01, neg01);
            const __m512i du01 = _mm512_dpbusd_epi32(z_zero, mag01, _mm512_mask_blend_epi8(neg01, ay01, ay01_neg));
            acc_u0 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(xu[b0 + 0].e, xu[b0 + 1].e), vda01), _mm512_cvtepi32_ps(du01), acc_u0);
            iqk_mxfp4_unpack2_sign(xu + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag23, neg23);
            const __m512i du23 = _mm512_dpbusd_epi32(z_zero, mag23, _mm512_mask_blend_epi8(neg23, ay23, ay23_neg));
            acc_u1 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(xu[b0 + 2].e, xu[b0 + 3].e), vda23), _mm512_cvtepi32_ps(du23), acc_u1);
        }
        float tail_g = 0.0f, tail_u = 0.0f;
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            const float   da = GGML_FP16_TO_FP32(qy[ib].d);
            const __m256i ay = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
            __m256i   mag;
            __mmask32 neg;
            iqk_mxfp4_unpack1_sign(xg + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
            const __m256i dg = _mm256_dpbusd_epi32(zero_256, mag, _mm256_mask_sub_epi8(ay, neg, zero_256, ay));
            tail_g += k_e8m0_half_lut[xg[ib].e] * da * (float) hsum_i32_8(dg);
            iqk_mxfp4_unpack1_sign(xu + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
            const __m256i du = _mm256_dpbusd_epi32(zero_256, mag, _mm256_mask_sub_epi8(ay, neg, zero_256, ay));
            tail_u += k_e8m0_half_lut[xu[ib].e] * da * (float) hsum_i32_8(du);
        }
        info.store(ix, 0, iqk_mxfp4_clamp_swiglu_1(
                _mm512_reduce_add_ps(_mm512_add_ps(acc_g0, acc_g1)) + tail_g,
                _mm512_reduce_add_ps(_mm512_add_ps(acc_u0, acc_u1)) + tail_u, limit));
    }
}

// ---- Z1 baseline: verbatim v14 use_pre + dot_row lambda ----
static NOINL void z1_base_impl(int n, const void * vx_up, const void * vx_gate, size_t bx,
                               const DataInfo & info, int nrc_x, float limit) {
    Z1_PROLOGUE
    auto dot_row = [&](const block_mxfp4 * x) -> float {
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        if (use_pre) {
            for (int i4 = 0; i4 < nb4; ++i4) {
                const int b0 = 4 * i4;
                if (b0 + 16 < nb) {
                    _mm_prefetch((const char *) (x + b0 + 16), _MM_HINT_T0);
                }
                const __m512i ay01 = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
                const __m512i ay23 = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
                __m512i   mag01, mag23;
                __mmask64 neg01, neg23;
                iqk_mxfp4_unpack2_sign(x + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag01, neg01);
                const __m512i d01 = _mm512_dpbusd_epi32(z_zero, mag01, _mm512_mask_sub_epi8(ay01, neg01, z_zero, ay01));
                const float s0 = k_e8m0_half_lut[x[b0 + 0].e] * da_pre[b0 + 0];
                const float s1 = k_e8m0_half_lut[x[b0 + 1].e] * da_pre[b0 + 1];
                const __m512 vwd01 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s0), (__mmask16) 0xFF00u, _mm_set_ss(s1));
                acc0 = _mm512_fmadd_ps(vwd01, _mm512_cvtepi32_ps(d01), acc0);
                iqk_mxfp4_unpack2_sign(x + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag23, neg23);
                const __m512i d23 = _mm512_dpbusd_epi32(z_zero, mag23, _mm512_mask_sub_epi8(ay23, neg23, z_zero, ay23));
                const float s2 = k_e8m0_half_lut[x[b0 + 2].e] * da_pre[b0 + 2];
                const float s3 = k_e8m0_half_lut[x[b0 + 3].e] * da_pre[b0 + 3];
                const __m512 vwd23 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s2), (__mmask16) 0xFF00u, _mm_set_ss(s3));
                acc1 = _mm512_fmadd_ps(vwd23, _mm512_cvtepi32_ps(d23), acc1);
            }
        } else {
            for (int i4 = 0; i4 < nb4; ++i4) {
                const int b0 = 4 * i4;
                if (b0 + 16 < nb) {
                    _mm_prefetch((const char *) (x + b0 + 16), _MM_HINT_T0);
                }
                const __m128  da128    = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
                const __m512  vda01    = iqk_mxfp4_vda01(da128);
                const __m512  vda23    = iqk_mxfp4_vda23(da128);
                const __m512i ay01     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
                const __m512i ay23     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
                const __m512i ay01_neg = _mm512_sub_epi8(z_zero, ay01);
                const __m512i ay23_neg = _mm512_sub_epi8(z_zero, ay23);
                __m512i   mag01, mag23;
                __mmask64 neg01, neg23;
                iqk_mxfp4_unpack2_sign(x + b0 + 0, z_m0f, z_mag_lut, z_sign8, mag01, neg01);
                const __m512i d01 = _mm512_dpbusd_epi32(z_zero, mag01, _mm512_mask_blend_epi8(neg01, ay01, ay01_neg));
                acc0 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(x[b0 + 0].e, x[b0 + 1].e), vda01),
                                       _mm512_cvtepi32_ps(d01), acc0);
                iqk_mxfp4_unpack2_sign(x + b0 + 2, z_m0f, z_mag_lut, z_sign8, mag23, neg23);
                const __m512i d23 = _mm512_dpbusd_epi32(z_zero, mag23, _mm512_mask_blend_epi8(neg23, ay23, ay23_neg));
                acc1 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(x[b0 + 2].e, x[b0 + 3].e), vda23),
                                       _mm512_cvtepi32_ps(d23), acc1);
            }
        }
        float tail = 0.0f;
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            const float   da = GGML_FP16_TO_FP32(qy[ib].d);
            const __m256i ay = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
            __m256i   mag;
            __mmask32 neg;
            iqk_mxfp4_unpack1_sign(x + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
            const __m256i a_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
            tail += k_e8m0_half_lut[x[ib].e] * da * (float) hsum_i32_8(_mm256_dpbusd_epi32(zero_256, mag, a_s));
        }
        return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) + tail;
    };
    for (; ix + TILE_R - 1 < nrc_x; ix += TILE_R) {
        alignas(64) float g_buf[TILE_R];
        alignas(64) float u_buf[TILE_R];
        for (int r = 0; r < TILE_R; ++r) {
            g_buf[r] = dot_row((const block_mxfp4 *) ((const char *) vx_gate + (size_t)(ix + r) * bx));
        }
        for (int r = 0; r < TILE_R; ++r) {
            u_buf[r] = dot_row((const block_mxfp4 *) ((const char *) vx_up + (size_t)(ix + r) * bx));
        }
        Z1_TILE_EPILOGUE
    }
    z1_remainder(ix, nb, nb4, y4, qy, vx_up, vx_gate, bx, info, nrc_x, limit);
}

// ---- Z1 hoisted helper (1A shape), templated on unpack flavour (VPERMB: 0 = vpandd+vpshufb, 1 = vpermb) ----
// All constants passed by value, all pointers __restrict__, always_inline -> no closure object, no reloads.
template <int VPERMB>
static AINL float z1_dot_row_hoisted(
        const block_mxfp4 * __restrict x, const block_q8_2_x4 * __restrict y4, const block_q8_2 * __restrict qy,
        const float * __restrict da_pre, const int nb, const int nb4, const bool use_pre,
        const __m512i z_m0f, const __m512i z_lut, const __m512i z_sign8, const __m512i z_zero) {
    const __m256i lut_256   = _mm512_castsi512_si256(z_lut);
    const __m256i m0f_256   = _mm512_castsi512_si256(z_m0f);
    const __m256i sign8_256 = _mm512_castsi512_si256(z_sign8);
    const __m256i zero_256  = _mm256_setzero_si256();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    if (use_pre) {
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            if (b0 + 16 < nb) {
                _mm_prefetch((const char *) (x + b0 + 16), _MM_HINT_T0);
            }
            // 1B scale overlap: all 4 scalar scales issued before either vpdpbusd.
            const float s0 = k_e8m0_half_lut[x[b0 + 0].e] * da_pre[b0 + 0];
            const float s1 = k_e8m0_half_lut[x[b0 + 1].e] * da_pre[b0 + 1];
            const float s2 = k_e8m0_half_lut[x[b0 + 2].e] * da_pre[b0 + 2];
            const float s3 = k_e8m0_half_lut[x[b0 + 3].e] * da_pre[b0 + 3];
            const __m512i ay01 = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
            const __m512i ay23 = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
            __m512i   mag01, mag23;
            __mmask64 neg01, neg23;
            if constexpr (VPERMB) {
                unpack2_sign_vpermb(x + b0 + 0, z_lut, z_sign8, mag01, neg01);
                unpack2_sign_vpermb(x + b0 + 2, z_lut, z_sign8, mag23, neg23);
            } else {
                iqk_mxfp4_unpack2_sign(x + b0 + 0, z_m0f, z_lut, z_sign8, mag01, neg01);
                iqk_mxfp4_unpack2_sign(x + b0 + 2, z_m0f, z_lut, z_sign8, mag23, neg23);
            }
            const __m512i d01 = _mm512_dpbusd_epi32(z_zero, mag01, _mm512_mask_sub_epi8(ay01, neg01, z_zero, ay01));
            const __m512i d23 = _mm512_dpbusd_epi32(z_zero, mag23, _mm512_mask_sub_epi8(ay23, neg23, z_zero, ay23));
            const __m512 vwd01 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s0), (__mmask16) 0xFF00u, _mm_set_ss(s1));
            const __m512 vwd23 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s2), (__mmask16) 0xFF00u, _mm_set_ss(s3));
            acc0 = _mm512_fmadd_ps(vwd01, _mm512_cvtepi32_ps(d01), acc0);
            acc1 = _mm512_fmadd_ps(vwd23, _mm512_cvtepi32_ps(d23), acc1);
        }
    } else {
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            if (b0 + 16 < nb) {
                _mm_prefetch((const char *) (x + b0 + 16), _MM_HINT_T0);
            }
            const __m128  da128    = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
            const __m512  vda01    = iqk_mxfp4_vda01(da128);
            const __m512  vda23    = iqk_mxfp4_vda23(da128);
            const __m512i ay01     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
            const __m512i ay23     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
            const __m512i ay01_neg = _mm512_sub_epi8(z_zero, ay01);
            const __m512i ay23_neg = _mm512_sub_epi8(z_zero, ay23);
            __m512i   mag01, mag23;
            __mmask64 neg01, neg23;
            if constexpr (VPERMB) {
                unpack2_sign_vpermb(x + b0 + 0, z_lut, z_sign8, mag01, neg01);
                unpack2_sign_vpermb(x + b0 + 2, z_lut, z_sign8, mag23, neg23);
            } else {
                iqk_mxfp4_unpack2_sign(x + b0 + 0, z_m0f, z_lut, z_sign8, mag01, neg01);
                iqk_mxfp4_unpack2_sign(x + b0 + 2, z_m0f, z_lut, z_sign8, mag23, neg23);
            }
            const __m512i d01 = _mm512_dpbusd_epi32(z_zero, mag01, _mm512_mask_blend_epi8(neg01, ay01, ay01_neg));
            acc0 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(x[b0 + 0].e, x[b0 + 1].e), vda01),
                                   _mm512_cvtepi32_ps(d01), acc0);
            const __m512i d23 = _mm512_dpbusd_epi32(z_zero, mag23, _mm512_mask_blend_epi8(neg23, ay23, ay23_neg));
            acc1 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(x[b0 + 2].e, x[b0 + 3].e), vda23),
                                   _mm512_cvtepi32_ps(d23), acc1);
        }
    }
    float tail = 0.0f;
    for (int ib = 4 * nb4; ib < nb; ++ib) {
        const float   da = GGML_FP16_TO_FP32(qy[ib].d);
        const __m256i ay = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
        __m256i   mag;
        __mmask32 neg;
        if constexpr (VPERMB) {
            unpack1_sign_vpermb(x + ib, lut_256, sign8_256, mag, neg);
        } else {
            iqk_mxfp4_unpack1_sign(x + ib, m0f_256, lut_256, sign8_256, mag, neg);
        }
        const __m256i a_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
        tail += k_e8m0_half_lut[x[ib].e] * da * (float) hsum_i32_8(_mm256_dpbusd_epi32(zero_256, mag, a_s));
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) + tail;
}

// HOIST: 1 = 1A explicit always_inline helper; 0 = keep v14 [&]-lambda (closure) shape.
// LUT: 0 = v14 vpandd+vpshufb, 1 = vpermb good LUT, 2 = vpermb BROKEN LUT (negative control).
template <int HOIST, int LUT>
static AINL void z1_variant_impl(int n, const void * vx_up, const void * vx_gate, size_t bx,
                                 const DataInfo & info, int nrc_x, float limit) {
    Z1_PROLOGUE
    constexpr int VP = LUT ? 1 : 0;
    const __m512i z_lut = LUT == 0 ? z_mag_lut
                        : _mm512_load_si512((const __m512i *) (LUT == 2 ? kvalues_mxfp4_mag64_bad : kvalues_mxfp4_mag64));
    if constexpr (HOIST) {
        const block_q8_2_x4 * __restrict y4r = y4;
        const block_q8_2    * __restrict qyr = qy;
        const char * __restrict gbase = (const char *) vx_gate;
        const char * __restrict ubase = (const char *) vx_up;
        for (; ix + TILE_R - 1 < nrc_x; ix += TILE_R) {
            alignas(64) float g_buf[TILE_R];
            alignas(64) float u_buf[TILE_R];
            for (int r = 0; r < TILE_R; ++r) {
                g_buf[r] = z1_dot_row_hoisted<VP>((const block_mxfp4 *) (gbase + (size_t)(ix + r) * bx), y4r, qyr,
                                                  da_pre, nb, nb4, use_pre, z_m0f, z_lut, z_sign8, z_zero);
            }
            for (int r = 0; r < TILE_R; ++r) {
                u_buf[r] = z1_dot_row_hoisted<VP>((const block_mxfp4 *) (ubase + (size_t)(ix + r) * bx), y4r, qyr,
                                                  da_pre, nb, nb4, use_pre, z_m0f, z_lut, z_sign8, z_zero);
            }
            Z1_TILE_EPILOGUE
        }
    } else {
        // 1B-only: keep v14 capture-by-reference lambda, swap unpack + scale order only.
        auto dot_row = [&](const block_mxfp4 * x) -> float {
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            if (use_pre) {
                for (int i4 = 0; i4 < nb4; ++i4) {
                    const int b0 = 4 * i4;
                    if (b0 + 16 < nb) {
                        _mm_prefetch((const char *) (x + b0 + 16), _MM_HINT_T0);
                    }
                    const float s0 = k_e8m0_half_lut[x[b0 + 0].e] * da_pre[b0 + 0];
                    const float s1 = k_e8m0_half_lut[x[b0 + 1].e] * da_pre[b0 + 1];
                    const float s2 = k_e8m0_half_lut[x[b0 + 2].e] * da_pre[b0 + 2];
                    const float s3 = k_e8m0_half_lut[x[b0 + 3].e] * da_pre[b0 + 3];
                    const __m512i ay01 = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
                    const __m512i ay23 = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
                    __m512i   mag01, mag23;
                    __mmask64 neg01, neg23;
                    unpack2_sign_vpermb(x + b0 + 0, z_lut, z_sign8, mag01, neg01);
                    unpack2_sign_vpermb(x + b0 + 2, z_lut, z_sign8, mag23, neg23);
                    const __m512i d01 = _mm512_dpbusd_epi32(z_zero, mag01, _mm512_mask_sub_epi8(ay01, neg01, z_zero, ay01));
                    const __m512i d23 = _mm512_dpbusd_epi32(z_zero, mag23, _mm512_mask_sub_epi8(ay23, neg23, z_zero, ay23));
                    const __m512 vwd01 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s0), (__mmask16) 0xFF00u, _mm_set_ss(s1));
                    const __m512 vwd23 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s2), (__mmask16) 0xFF00u, _mm_set_ss(s3));
                    acc0 = _mm512_fmadd_ps(vwd01, _mm512_cvtepi32_ps(d01), acc0);
                    acc1 = _mm512_fmadd_ps(vwd23, _mm512_cvtepi32_ps(d23), acc1);
                }
            } else {
                for (int i4 = 0; i4 < nb4; ++i4) {
                    const int b0 = 4 * i4;
                    if (b0 + 16 < nb) {
                        _mm_prefetch((const char *) (x + b0 + 16), _MM_HINT_T0);
                    }
                    const __m128  da128    = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) y4[i4].d));
                    const __m512  vda01    = iqk_mxfp4_vda01(da128);
                    const __m512  vda23    = iqk_mxfp4_vda23(da128);
                    const __m512i ay01     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs +  0));
                    const __m512i ay23     = _mm512_loadu_si512((const __m512i *) (y4[i4].qs + 64));
                    const __m512i ay01_neg = _mm512_sub_epi8(z_zero, ay01);
                    const __m512i ay23_neg = _mm512_sub_epi8(z_zero, ay23);
                    __m512i   mag01, mag23;
                    __mmask64 neg01, neg23;
                    unpack2_sign_vpermb(x + b0 + 0, z_lut, z_sign8, mag01, neg01);
                    const __m512i d01 = _mm512_dpbusd_epi32(z_zero, mag01, _mm512_mask_blend_epi8(neg01, ay01, ay01_neg));
                    acc0 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(x[b0 + 0].e, x[b0 + 1].e), vda01),
                                           _mm512_cvtepi32_ps(d01), acc0);
                    unpack2_sign_vpermb(x + b0 + 2, z_lut, z_sign8, mag23, neg23);
                    const __m512i d23 = _mm512_dpbusd_epi32(z_zero, mag23, _mm512_mask_blend_epi8(neg23, ay23, ay23_neg));
                    acc1 = _mm512_fmadd_ps(_mm512_mul_ps(iqk_mxfp4_wscale2(x[b0 + 2].e, x[b0 + 3].e), vda23),
                                           _mm512_cvtepi32_ps(d23), acc1);
                }
            }
            float tail = 0.0f;
            const __m256i lut_256 = _mm512_castsi512_si256(z_lut);
            for (int ib = 4 * nb4; ib < nb; ++ib) {
                const float   da = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i ay = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                __m256i   mag;
                __mmask32 neg;
                unpack1_sign_vpermb(x + ib, lut_256, sign8_256, mag, neg);
                const __m256i a_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                tail += k_e8m0_half_lut[x[ib].e] * da * (float) hsum_i32_8(_mm256_dpbusd_epi32(zero_256, mag, a_s));
            }
            return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) + tail;
        };
        for (; ix + TILE_R - 1 < nrc_x; ix += TILE_R) {
            alignas(64) float g_buf[TILE_R];
            alignas(64) float u_buf[TILE_R];
            for (int r = 0; r < TILE_R; ++r) {
                g_buf[r] = dot_row((const block_mxfp4 *) ((const char *) vx_gate + (size_t)(ix + r) * bx));
            }
            for (int r = 0; r < TILE_R; ++r) {
                u_buf[r] = dot_row((const block_mxfp4 *) ((const char *) vx_up + (size_t)(ix + r) * bx));
            }
            Z1_TILE_EPILOGUE
        }
    }
    z1_remainder(ix, nb, nb4, y4, qy, vx_up, vx_gate, bx, info, nrc_x, limit);
}

// ============================================================================================
// Z2: verbatim v14 mul_mat_mxfp4_q8_2H_zmm_nyN<nrc_y> (only nrc_y in {4, 8} instantiated here).
// ============================================================================================
template <int nrc_y>
static AINL void z2_base_impl(int n, const void * vx, size_t bx, const DataInfo & info, int nrc_x) {
    static_assert(nrc_y >= 4 && nrc_y <= 8, "Z2 harness instantiates 4..8 only");
    if (nrc_x <= 0) return;
    constexpr int R_ROWS = (nrc_y <= 6) ? 2 : 1;
    Q8<nrc_y, block_q8_2_x4> q8(info);
    const int nb  = n / QK_MXFP4;
    const int nb4 = nb / 4;
    const __m512i z_m0f       = _mm512_set1_epi8(0x0f);
    const __m512i z_mag_lut   = load_mxfp4_mag_values_512();
    const __m512i z_sign8     = _mm512_set1_epi8(0x08);
    const __m512i z_zero      = _mm512_setzero_si512();
    const __m256i m0f_256     = _mm512_castsi512_si256(z_m0f);
    const __m256i mag_lut_256 = _mm512_castsi512_si256(z_mag_lut);
    const __m256i sign8_256   = _mm512_castsi512_si256(z_sign8);
    const __m256i zero_256    = _mm256_setzero_si256();
    int ix = 0;
    for (; ix + (R_ROWS - 1) < nrc_x; ix += R_ROWS) {
        const block_mxfp4 * x[R_ROWS];
        for (int r = 0; r < R_ROWS; ++r) {
            x[r] = (const block_mxfp4 *) ((const char *) vx + (size_t)(ix + r) * bx);
        }
        __m512 acc[R_ROWS][nrc_y];
        for (int r = 0; r < R_ROWS; ++r) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[r][iy] = _mm512_setzero_ps();
            }
        }
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            if (b0 + 12 < nb) {
                for (int r = 0; r < R_ROWS; ++r) {
                    _mm_prefetch((const char *) (x[r] + b0 + 12), _MM_HINT_T0);
                }
            }
            float da_f[nrc_y][4];
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm_storeu_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[iy][i4].d)));
            }
            for (int h = 0; h < 2; ++h) {
                const int blk_off = 2 * h;
                const int qs_off  = 64 * h;
                __m512 vda[nrc_y];
                for (int iy = 0; iy < nrc_y; ++iy) {
                    vda[iy] = iqk_mxfp4_vda_pair(da_f[iy] + blk_off);
                }
                if constexpr (nrc_y == 5) {
                    __m512i ay[nrc_y];
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        ay[iy] = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                    }
                    for (int r = 0; r < R_ROWS; ++r) {
                        __m512i   mag;
                        __mmask64 neg;
                        iqk_mxfp4_unpack2_sign(x[r] + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                        const __m512 vw = iqk_mxfp4_wscale2(x[r][b0 + blk_off + 0].e, x[r][b0 + blk_off + 1].e);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512i ay_s = _mm512_mask_sub_epi8(ay[iy], neg, z_zero, ay[iy]);
                            const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                            acc[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda[iy]), _mm512_cvtepi32_ps(d), acc[r][iy]);
                        }
                    }
                } else {
                    for (int r = 0; r < R_ROWS; ++r) {
                        __m512i   mag;
                        __mmask64 neg;
                        iqk_mxfp4_unpack2_sign(x[r] + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                        const __m512 vw = iqk_mxfp4_wscale2(x[r][b0 + blk_off + 0].e, x[r][b0 + blk_off + 1].e);
                        for (int iy = 0; iy < nrc_y; ++iy) {
                            const __m512i ay   = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                            const __m512i ay_s = _mm512_mask_sub_epi8(ay, neg, z_zero, ay);
                            const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                            acc[r][iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda[iy]), _mm512_cvtepi32_ps(d), acc[r][iy]);
                        }
                    }
                }
            }
        }
        float tail_sum[R_ROWS][nrc_y] = {};
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            for (int r = 0; r < R_ROWS; ++r) {
                __m256i   mag;
                __mmask32 neg;
                iqk_mxfp4_unpack1_sign(x[r] + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
                const float w = k_e8m0_half_lut[x[r][ib].e];
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const block_q8_2 * qy   = (const block_q8_2 *) q8.y[iy];
                    const float        da   = GGML_FP16_TO_FP32(qy[ib].d);
                    const __m256i      ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                    const __m256i      ay_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                    const __m256i      di   = _mm256_dpbusd_epi32(zero_256, mag, ay_s);
                    tail_sum[r][iy] += w * da * (float) hsum_i32_8(di);
                }
            }
        }
        for (int r = 0; r < R_ROWS; ++r) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                info.store(ix + r, iy, _mm512_reduce_add_ps(acc[r][iy]) + tail_sum[r][iy]);
            }
        }
    }
    for (; ix < nrc_x; ++ix) {
        const block_mxfp4 * x = (const block_mxfp4 *) ((const char *) vx + (size_t) ix * bx);
        __m512 acc[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) {
            acc[iy] = _mm512_setzero_ps();
        }
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            if (b0 + 12 < nb) {
                _mm_prefetch((const char *) (x + b0 + 12), _MM_HINT_T0);
            }
            float da_f[nrc_y][4];
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm_storeu_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[iy][i4].d)));
            }
            for (int h = 0; h < 2; ++h) {
                const int blk_off = 2 * h;
                const int qs_off  = 64 * h;
                __m512i   mag;
                __mmask64 neg;
                iqk_mxfp4_unpack2_sign(x + b0 + blk_off, z_m0f, z_mag_lut, z_sign8, mag, neg);
                const __m512 vw = iqk_mxfp4_wscale2(x[b0 + blk_off + 0].e, x[b0 + blk_off + 1].e);
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const __m512  vda  = iqk_mxfp4_vda_pair(da_f[iy] + blk_off);
                    const __m512i ay   = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                    const __m512i ay_s = _mm512_mask_sub_epi8(ay, neg, z_zero, ay);
                    const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                    acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(vw, vda), _mm512_cvtepi32_ps(d), acc[iy]);
                }
            }
        }
        float tail_sum[nrc_y] = {};
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            __m256i   mag;
            __mmask32 neg;
            iqk_mxfp4_unpack1_sign(x + ib, m0f_256, mag_lut_256, sign8_256, mag, neg);
            const float w = k_e8m0_half_lut[x[ib].e];
            for (int iy = 0; iy < nrc_y; ++iy) {
                const block_q8_2 * qy   = (const block_q8_2 *) q8.y[iy];
                const float        da   = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i      ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                const __m256i      ay_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                const __m256i      di   = _mm256_dpbusd_epi32(zero_256, mag, ay_s);
                tail_sum[iy] += w * da * (float) hsum_i32_8(di);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, _mm512_reduce_add_ps(acc[iy]) + tail_sum[iy]);
        }
    }
}

// Z2 opt: no vda[nrc_y]/vw ZMMs; scalar s = w*da (== lanewise vw*vda, same single FP32 rounding) -> 1 vwd ZMM;
// vpermb 64-entry LUT (no z_m0f / vpandd).  Rows-tail uses the same exact scalar order as baseline.
template <int nrc_y>
static AINL void z2_opt_impl(int n, const void * vx, size_t bx, const DataInfo & info, int nrc_x) {
    static_assert(nrc_y >= 4 && nrc_y <= 8, "Z2 harness instantiates 4..8 only");
    if (nrc_x <= 0) return;
    constexpr int R_ROWS = (nrc_y <= 6) ? 2 : 1;
    Q8<nrc_y, block_q8_2_x4> q8(info);
    const int nb  = n / QK_MXFP4;
    const int nb4 = nb / 4;
    const __m512i z_lut     = _mm512_load_si512((const __m512i *) kvalues_mxfp4_mag64);
    const __m512i z_sign8   = _mm512_set1_epi8(0x08);
    const __m512i z_zero    = _mm512_setzero_si512();
    const __m256i lut_256   = _mm512_castsi512_si256(z_lut);
    const __m256i sign8_256 = _mm512_castsi512_si256(z_sign8);
    const __m256i zero_256  = _mm256_setzero_si256();
    int ix = 0;
    for (; ix + (R_ROWS - 1) < nrc_x; ix += R_ROWS) {
        const block_mxfp4 * __restrict x[R_ROWS];
        for (int r = 0; r < R_ROWS; ++r) {
            x[r] = (const block_mxfp4 *) ((const char *) vx + (size_t)(ix + r) * bx);
        }
        __m512 acc[R_ROWS][nrc_y];
        for (int r = 0; r < R_ROWS; ++r) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                acc[r][iy] = _mm512_setzero_ps();
            }
        }
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            if (b0 + 12 < nb) {
                for (int r = 0; r < R_ROWS; ++r) {
                    _mm_prefetch((const char *) (x[r] + b0 + 12), _MM_HINT_T0);
                }
            }
            alignas(16) float da_f[nrc_y][4];
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm_store_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[iy][i4].d)));
            }
            for (int h = 0; h < 2; ++h) {
                const int blk_off = 2 * h;
                const int qs_off  = 64 * h;
                for (int r = 0; r < R_ROWS; ++r) {
                    __m512i   mag;
                    __mmask64 neg;
                    unpack2_sign_vpermb(x[r] + b0 + blk_off, z_lut, z_sign8, mag, neg);
                    const float w0 = k_e8m0_half_lut[x[r][b0 + blk_off + 0].e];
                    const float w1 = k_e8m0_half_lut[x[r][b0 + blk_off + 1].e];
                    for (int iy = 0; iy < nrc_y; ++iy) {
                        const float  s0  = w0 * da_f[iy][blk_off + 0];
                        const float  s1  = w1 * da_f[iy][blk_off + 1];
                        const __m512 vwd = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s0), (__mmask16) 0xFF00u, _mm_set_ss(s1));
                        const __m512i ay   = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                        const __m512i ay_s = _mm512_mask_sub_epi8(ay, neg, z_zero, ay);
                        const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                        acc[r][iy] = _mm512_fmadd_ps(vwd, _mm512_cvtepi32_ps(d), acc[r][iy]);
                    }
                }
            }
        }
        float tail_sum[R_ROWS][nrc_y] = {};
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            for (int r = 0; r < R_ROWS; ++r) {
                __m256i   mag;
                __mmask32 neg;
                unpack1_sign_vpermb(x[r] + ib, lut_256, sign8_256, mag, neg);
                const float w = k_e8m0_half_lut[x[r][ib].e];
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const block_q8_2 * qy   = (const block_q8_2 *) q8.y[iy];
                    const float        da   = GGML_FP16_TO_FP32(qy[ib].d);
                    const __m256i      ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                    const __m256i      ay_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                    const __m256i      di   = _mm256_dpbusd_epi32(zero_256, mag, ay_s);
                    tail_sum[r][iy] += w * da * (float) hsum_i32_8(di);
                }
            }
        }
        for (int r = 0; r < R_ROWS; ++r) {
            for (int iy = 0; iy < nrc_y; ++iy) {
                info.store(ix + r, iy, _mm512_reduce_add_ps(acc[r][iy]) + tail_sum[r][iy]);
            }
        }
    }
    for (; ix < nrc_x; ++ix) {
        const block_mxfp4 * __restrict x = (const block_mxfp4 *) ((const char *) vx + (size_t) ix * bx);
        __m512 acc[nrc_y];
        for (int iy = 0; iy < nrc_y; ++iy) {
            acc[iy] = _mm512_setzero_ps();
        }
        for (int i4 = 0; i4 < nb4; ++i4) {
            const int b0 = 4 * i4;
            if (b0 + 12 < nb) {
                _mm_prefetch((const char *) (x + b0 + 12), _MM_HINT_T0);
            }
            alignas(16) float da_f[nrc_y][4];
            for (int iy = 0; iy < nrc_y; ++iy) {
                _mm_store_ps(da_f[iy], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) q8.y[iy][i4].d)));
            }
            for (int h = 0; h < 2; ++h) {
                const int blk_off = 2 * h;
                const int qs_off  = 64 * h;
                __m512i   mag;
                __mmask64 neg;
                unpack2_sign_vpermb(x + b0 + blk_off, z_lut, z_sign8, mag, neg);
                const float w0 = k_e8m0_half_lut[x[b0 + blk_off + 0].e];
                const float w1 = k_e8m0_half_lut[x[b0 + blk_off + 1].e];
                for (int iy = 0; iy < nrc_y; ++iy) {
                    const float  s0  = w0 * da_f[iy][blk_off + 0];
                    const float  s1  = w1 * da_f[iy][blk_off + 1];
                    const __m512 vwd = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s0), (__mmask16) 0xFF00u, _mm_set_ss(s1));
                    const __m512i ay   = _mm512_loadu_si512((const __m512i *) (q8.y[iy][i4].qs + qs_off));
                    const __m512i ay_s = _mm512_mask_sub_epi8(ay, neg, z_zero, ay);
                    const __m512i d    = _mm512_dpbusd_epi32(z_zero, mag, ay_s);
                    acc[iy] = _mm512_fmadd_ps(vwd, _mm512_cvtepi32_ps(d), acc[iy]);
                }
            }
        }
        float tail_sum[nrc_y] = {};
        for (int ib = 4 * nb4; ib < nb; ++ib) {
            __m256i   mag;
            __mmask32 neg;
            unpack1_sign_vpermb(x + ib, lut_256, sign8_256, mag, neg);
            const float w = k_e8m0_half_lut[x[ib].e];
            for (int iy = 0; iy < nrc_y; ++iy) {
                const block_q8_2 * qy   = (const block_q8_2 *) q8.y[iy];
                const float        da   = GGML_FP16_TO_FP32(qy[ib].d);
                const __m256i      ay   = _mm256_loadu_si256((const __m256i *) qy[ib].qs);
                const __m256i      ay_s = _mm256_mask_sub_epi8(ay, neg, zero_256, ay);
                const __m256i      di   = _mm256_dpbusd_epi32(zero_256, mag, ay_s);
                tail_sum[iy] += w * da * (float) hsum_i32_8(di);
            }
        }
        for (int iy = 0; iy < nrc_y; ++iy) {
            info.store(ix, iy, _mm512_reduce_add_ps(acc[iy]) + tail_sum[iy]);
        }
    }
}

} // namespace

// ============================================================================================
// extern "C" entry points (each a distinct noinline symbol for objdump auditing).
//   Z1: dst[nrc_x];  vy = one activation row (nb4 x block_q8_2_x4 then tail block_q8_2).
//   Z2: dst row iy at dst + iy*ld_dst;  activation row iy at vy + iy*by.
// ============================================================================================
extern "C" {

#define Z1_ARGS int n, const void * vx_up, const void * vx_gate, size_t bx, const void * vy, float * dst, int nrc_x, float limit
#define Z1_INFO const DataInfo info{dst, 0, (const char *) vy, 0}

NOINL void z1_base_up_gate_ny1(Z1_ARGS)   { Z1_INFO; z1_base_impl(n, vx_up, vx_gate, bx, info, nrc_x, limit); }
NOINL void z1_1a_up_gate_ny1(Z1_ARGS)     { Z1_INFO; z1_variant_impl<1, 0>(n, vx_up, vx_gate, bx, info, nrc_x, limit); }
NOINL void z1_1b_up_gate_ny1(Z1_ARGS)     { Z1_INFO; z1_variant_impl<0, 1>(n, vx_up, vx_gate, bx, info, nrc_x, limit); }
NOINL void z1_1ab_up_gate_ny1(Z1_ARGS)    { Z1_INFO; z1_variant_impl<1, 1>(n, vx_up, vx_gate, bx, info, nrc_x, limit); }
NOINL void z1_negctl_up_gate_ny1(Z1_ARGS) { Z1_INFO; z1_variant_impl<1, 2>(n, vx_up, vx_gate, bx, info, nrc_x, limit); }

#define Z2_ARGS int n, const void * vx, size_t bx, const void * vy, size_t by, float * dst, size_t ld_dst, int nrc_x
#define Z2_INFO const DataInfo info{dst, ld_dst, (const char *) vy, by}

NOINL void z2_base_ny4(Z2_ARGS) { Z2_INFO; z2_base_impl<4>(n, vx, bx, info, nrc_x); }
NOINL void z2_base_ny8(Z2_ARGS) { Z2_INFO; z2_base_impl<8>(n, vx, bx, info, nrc_x); }
NOINL void z2_opt_ny4(Z2_ARGS)  { Z2_INFO; z2_opt_impl<4>(n, vx, bx, info, nrc_x); }
NOINL void z2_opt_ny8(Z2_ARGS)  { Z2_INFO; z2_opt_impl<8>(n, vx, bx, info, nrc_x); }

typedef void (*z1_fn)(Z1_ARGS);
typedef void (*z2_fn)(Z2_ARGS);
static const z1_fn k_z1[] = { z1_base_up_gate_ny1, z1_1a_up_gate_ny1, z1_1b_up_gate_ny1, z1_1ab_up_gate_ny1 };
static const z2_fn k_z2[] = { z2_base_ny4, z2_opt_ny4, z2_base_ny8, z2_opt_ny8 };

// Rows split into nthreads contiguous slabs (multiple of 16 rows); returns best-of-iters ms per call.
double bench_z1_ms(int variant, int nthreads, int iters, Z1_ARGS) {
    if (variant < 0 || variant > 3 || nthreads < 1 || iters < 1) return -1.0;
    const z1_fn fn = k_z1[variant];
    double best = 1e30;
    for (int it = 0; it < iters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        const int slab = ((nrc_x / nthreads + 15) / 16) * 16;
        for (int t = 0; t < nthreads; ++t) {
            const int r0 = t * slab, r1 = std::min(nrc_x, r0 + slab);
            if (r0 >= r1) break;
            th.emplace_back([=] { fn(n, (const char *) vx_up + (size_t) r0 * bx, (const char *) vx_gate + (size_t) r0 * bx,
                                     bx, vy, dst + r0, r1 - r0, limit); });
        }
        for (auto & t : th) t.join();
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}
double bench_z2_ms(int variant, int nthreads, int iters, Z2_ARGS) {
    if (variant < 0 || variant > 3 || nthreads < 1 || iters < 1) return -1.0;
    const z2_fn fn = k_z2[variant];
    double best = 1e30;
    for (int it = 0; it < iters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        const int slab = ((nrc_x / nthreads + 3) / 4) * 4;
        for (int t = 0; t < nthreads; ++t) {
            const int r0 = t * slab, r1 = std::min(nrc_x, r0 + slab);
            if (r0 >= r1) break;
            th.emplace_back([=] { fn(n, (const char *) vx + (size_t) r0 * bx, bx, vy, by, dst + r0, ld_dst, r1 - r0); });
        }
        for (auto & t : th) t.join();
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

} // extern "C"
