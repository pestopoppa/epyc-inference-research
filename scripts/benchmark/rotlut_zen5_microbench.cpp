// ROTLUT-GFX90A-ZEN5-MATH-SCREEN-1: standalone Zen 5 AVX-512 VNNI/VBMI microbench.
// Build: g++ -std=c++17 -O3 -march=native -ffp-contract=off rotlut_zen5_microbench.cpp -o rotlut_mb
// Usage: rotlut_mb <in.bin> <out_y.bin> [rep_rows_factor] [iters]
// Formats: 0=ROTLUT (signed int8 LUT, 3/4/5-bit idx, u8 per-K32 scale, f32 row scale)
//          1=IQ4_XS-like (kvalues LUT, i8 per-K32 scale, f32 per-256 d)
//          2=Q4_K-like (u4 q, u8 per-K32 scale+min, f32 per-256 d/dmin)
// All formats share one deterministic K32 fold: per-256 integer I (exact, order-free),
// then a fixed-order f32 fold over 256-blocks. AVX path uses lut+128 (u8) x int8 dpbusd
// with modular int32 bias correction; scalar path uses signed int64 -> must match bitwise.
#include <immintrin.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Mat {
  int fmt, bits, R, K;
  int8_t lut[64];
  std::vector<uint8_t> nib, lo2, hib, sc, mn;
  std::vector<float> d, dmin, drow;
};
struct Act {
  int T, K;
  std::vector<int8_t> xq;
  std::vector<float> da, xf;
  std::vector<int32_t> bsum;
};

template <class V> static void rd(FILE* f, V& v, size_t n) {
  v.resize(n);
  if (n && fread(v.data(), sizeof(v[0]), n, f) != n) { fprintf(stderr, "short read\n"); exit(2); }
}

static inline int idx_at(const Mat& m, int r, int k) {
  int blk = k / 256, c = (k % 256) / 64, j = k % 64;
  int v = 0;
  if (m.bits == 3) {
    const uint8_t* p = &m.lo2[(size_t)r * (m.K / 4) + blk * 64 + c * 16];
    v = (p[j % 16] >> (2 * (j / 16))) & 3;
  } else {
    const uint8_t* p = &m.nib[(size_t)r * (m.K / 2) + blk * 128 + c * 32];
    v = (j < 32) ? (p[j] & 15) : (p[j - 32] >> 4);
  }
  if (m.bits == 3 || m.bits == 5) {
    uint64_t hb;
    memcpy(&hb, &m.hib[(size_t)r * (m.K / 8) + blk * 32 + c * 8], 8);
    v |= (int)((hb >> j) & 1) << (m.bits == 3 ? 2 : 4);
  }
  return v;
}

// ---- deterministic fold (shared) ----
static inline float fold(const Mat& m, int r, const int32_t* I, const int32_t* Im, const float* da) {
  int nb = m.K / 256;
  float y = 0.f;
  if (m.fmt == 0) {
    for (int b = 0; b < nb; ++b) y += (float)I[b] * da[b];
    return y * m.drow[r];
  }
  for (int b = 0; b < nb; ++b) {
    y += (float)I[b] * (m.d[(size_t)r * nb + b] * da[b]);
    if (m.fmt == 2) y -= (float)Im[b] * (m.dmin[(size_t)r * nb + b] * da[b]);
  }
  return y;
}

// ---- scalar exact reference (signed int64, no bias trick) ----
static void row_scalar(const Mat& m, int r, const int8_t* x, const int32_t* bs, int32_t* I, int32_t* Im) {
  int nb = m.K / 256;
  for (int b = 0; b < nb; ++b) {
    int64_t acc = 0, accm = 0;
    for (int kb = 0; kb < 8; ++kb) {
      int64_t s = 0;
      for (int j = 0; j < 32; ++j) {
        int k = b * 256 + kb * 32 + j;
        int q = idx_at(m, r, k);
        int w = (m.fmt == 2) ? q : (int)m.lut[q];
        s += (int64_t)w * x[k];
      }
      size_t si = (size_t)r * (m.K / 32) + b * 8 + kb;
      int scv = (m.fmt == 1) ? (int)(int8_t)m.sc[si] : (int)m.sc[si];
      acc += (int64_t)scv * s;
      if (m.fmt == 2) accm += (int64_t)m.mn[si] * bs[b * 8 + kb];
    }
    I[b] = (int32_t)acc;
    Im[b] = (int32_t)accm;
  }
}

// ---- AVX-512 VNNI + VBMI kernel ----
template <int FMT, int BITS>
static inline void row_avx(const Mat& m, int r, const int8_t* x, const int32_t* bs, int32_t* I, int32_t* Im,
                           __m512i lutu) {
  const int nb = m.K / 256;
  const __m512i perm[4] = {
      _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0),
      _mm512_set_epi32(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2),
      _mm512_set_epi32(5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4),
      _mm512_set_epi32(7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6)};
  const __m256i m4 = _mm256_set1_epi8(15);
  const __m512i m3 = _mm512_set1_epi8(3);
  const __m512i sh2 = _mm512_set_epi16(6, 6, 6, 6, 6, 6, 6, 6, 4, 4, 4, 4, 4, 4, 4, 4, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0,
                                       0, 0, 0, 0, 0, 0);
  const __m512i hiadd = _mm512_set1_epi8(BITS == 3 ? 4 : 16);
  const uint8_t* scp = &m.sc[(size_t)r * (m.K / 32)];
  for (int b = 0; b < nb; ++b) {
    __m128i s8 = _mm_loadl_epi64((const __m128i*)(scp + b * 8));
    __m512i s32 = (FMT == 1) ? _mm512_castsi256_si512(_mm256_cvtepi8_epi32(s8))
                             : _mm512_castsi256_si512(_mm256_cvtepu8_epi32(s8));
    __m512i acc = _mm512_setzero_si512();
    for (int c = 0; c < 4; ++c) {
      __m512i idx;
      if (BITS == 3) {
        __m128i v = _mm_loadu_si128((const __m128i*)&m.lo2[(size_t)r * (m.K / 4) + b * 64 + c * 16]);
        idx = _mm512_and_si512(_mm512_srlv_epi16(_mm512_broadcast_i32x4(v), sh2), m3);
      } else {
        __m256i v = _mm256_loadu_si256((const __m256i*)&m.nib[(size_t)r * (m.K / 2) + b * 128 + c * 32]);
        __m256i lo = _mm256_and_si256(v, m4), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
        idx = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
      }
      if (BITS == 3 || BITS == 5) {
        uint64_t hb;
        memcpy(&hb, &m.hib[(size_t)r * (m.K / 8) + b * 32 + c * 8], 8);
        idx = _mm512_mask_add_epi8(idx, (__mmask64)hb, idx, hiadd);
      }
      __m512i u = (FMT == 2) ? idx : _mm512_permutexvar_epi8(idx, lutu);
      __m512i a = _mm512_loadu_si512((const void*)(x + b * 256 + c * 64));
      __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, a);
      acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(p, _mm512_permutexvar_epi32(perm[c], s32)));
    }
    uint32_t tot = (uint32_t)_mm512_reduce_add_epi32(acc);
    if (FMT != 2) {  // remove +128 bias: sum_b sc_b * 128 * bsum_b (modular, exact)
      uint32_t corr = 0;
      for (int kb = 0; kb < 8; ++kb) {
        int scv = (FMT == 1) ? (int)(int8_t)scp[b * 8 + kb] : (int)scp[b * 8 + kb];
        corr += (uint32_t)(scv * 128) * (uint32_t)bs[b * 8 + kb];
      }
      tot -= corr;
    } else {
      uint32_t mm = 0;
      for (int kb = 0; kb < 8; ++kb) mm += (uint32_t)m.mn[(size_t)r * (m.K / 32) + b * 8 + kb] * (uint32_t)bs[b * 8 + kb];
      Im[b] = (int32_t)mm;
    }
    I[b] = (int32_t)tot;
  }
}

typedef void (*RowFn)(const Mat&, int, const int8_t*, const int32_t*, int32_t*, int32_t*, __m512i);
static RowFn pick(int fmt, int bits) {
  if (fmt == 0 && bits == 3) return row_avx<0, 3>;
  if (fmt == 0 && bits == 4) return row_avx<0, 4>;
  if (fmt == 0 && bits == 5) return row_avx<0, 5>;
  if (fmt == 1) return row_avx<1, 4>;
  return row_avx<2, 4>;
}

// ---- activation prep (timing only): normalized 256-FWHT + int8 per-256 quant + K32 bsums ----
static void fwht256(float* v) {
  for (int h = 1; h < 256; h <<= 1)
    for (int i = 0; i < 256; i += 2 * h)
      for (int j = i; j < i + h; ++j) { float a = v[j], b = v[j + h]; v[j] = a + b; v[j + h] = a - b; }
  for (int i = 0; i < 256; ++i) v[i] *= 0.0625f;
}
static void act_prep(const float* x, int K, bool rot, float* tmp, int8_t* xq, float* da, int32_t* bs) {
  memcpy(tmp, x, K * sizeof(float));
  for (int b = 0; b < K / 256; ++b) {
    float* v = tmp + b * 256;
    if (rot) fwht256(v);
    float amax = 0.f;
    for (int i = 0; i < 256; ++i) amax = fmaxf(amax, fabsf(v[i]));
    float d = amax / 127.f, id = d > 0 ? 1.f / d : 0.f;
    da[b] = d;
    for (int i = 0; i < 256; ++i) xq[b * 256 + i] = (int8_t)lrintf(v[i] * id);
    for (int kb = 0; kb < 8; ++kb) {
      int s = 0;
      for (int j = 0; j < 32; ++j) s += xq[b * 256 + kb * 32 + j];
      bs[b * 8 + kb] = s;
    }
  }
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s in.bin out_y.bin [rep] [iters]\n", argv[0]); return 1; }
  int rep = argc > 3 ? atoi(argv[3]) : 64, iters = argc > 4 ? atoi(argv[4]) : 5;
  FILE* f = fopen(argv[1], "rb");
  if (!f) return 1;
  int32_t h[6];
  if (fread(h, 4, 6, f) != 6 || h[0] != 0x524c5554) { fprintf(stderr, "bad header\n"); return 2; }
  Mat m;
  m.fmt = h[1]; m.bits = h[2]; m.R = h[3]; m.K = h[4];
  int T = h[5];
  if (fread(m.lut, 1, 64, f) != 64) return 2;
  size_t RK = (size_t)m.R * m.K;
  if (m.bits == 3) rd(f, m.lo2, RK / 4); else rd(f, m.nib, RK / 2);
  if (m.bits == 3 || m.bits == 5) rd(f, m.hib, RK / 8);
  rd(f, m.sc, RK / 32);
  if (m.fmt == 2) rd(f, m.mn, RK / 32);
  if (m.fmt == 0) rd(f, m.drow, m.R); else rd(f, m.d, RK / 256);
  if (m.fmt == 2) rd(f, m.dmin, RK / 256);
  Act a; a.T = T; a.K = m.K;
  rd(f, a.xq, (size_t)T * m.K); rd(f, a.da, (size_t)T * m.K / 256); rd(f, a.bsum, (size_t)T * m.K / 32);
  rd(f, a.xf, (size_t)T * m.K);
  fclose(f);

  __m512i lutu = _mm512_xor_si512(_mm512_loadu_si512(m.lut), _mm512_set1_epi8((char)0x80));
  RowFn fn = pick(m.fmt, m.bits);
  int nb = m.K / 256;
  std::vector<int32_t> I1(nb), Im1(nb), I2(nb), Im2(nb);
  std::vector<float> ys((size_t)T * m.R), yv((size_t)T * m.R);
  long long imax = 0;
  for (int t = 0; t < T; ++t) {
    const int8_t* x = &a.xq[(size_t)t * m.K];
    const int32_t* bs = &a.bsum[(size_t)t * m.K / 32];
    const float* da = &a.da[(size_t)t * nb];
    for (int r = 0; r < m.R; ++r) {
      row_scalar(m, r, x, bs, I1.data(), Im1.data());
      fn(m, r, x, bs, I2.data(), Im2.data(), lutu);
      for (int b = 0; b < nb; ++b) {
        long long dd = llabs((long long)I1[b] - I2[b]) + (m.fmt == 2 ? llabs((long long)Im1[b] - Im2[b]) : 0);
        if (dd > imax) imax = dd;
      }
      ys[(size_t)t * m.R + r] = fold(m, r, I1.data(), Im1.data(), da);
      yv[(size_t)t * m.R + r] = fold(m, r, I2.data(), Im2.data(), da);
    }
  }
  double ymax = 0;
  for (size_t i = 0; i < ys.size(); ++i) ymax = fmax(ymax, fabs((double)ys[i] - yv[i]));
  FILE* fo = fopen(argv[2], "wb");
  fwrite(ys.data(), 4, ys.size(), fo); fwrite(yv.data(), 4, yv.size(), fo); fclose(fo);

  // ---- throughput: tile real rows `rep` times (~DRAM-resident), batch-1 decode matvec ----
  Mat big = m; big.R = m.R * rep;
  auto tile = [&](std::vector<uint8_t>& dst, const std::vector<uint8_t>& src) {
    dst.resize(src.size() * rep);
    for (int i = 0; i < rep; ++i) memcpy(dst.data() + i * src.size(), src.data(), src.size());
  };
  auto tilef = [&](std::vector<float>& dst, const std::vector<float>& src) {
    dst.resize(src.size() * rep);
    for (int i = 0; i < rep; ++i) memcpy(dst.data() + i * src.size(), src.data(), src.size() * 4);
  };
  tile(big.nib, m.nib); tile(big.lo2, m.lo2); tile(big.hib, m.hib); tile(big.sc, m.sc); tile(big.mn, m.mn);
  tilef(big.d, m.d); tilef(big.dmin, m.dmin); tilef(big.drow, m.drow);
  double bytes = (double)(big.nib.size() + big.lo2.size() + big.hib.size() + big.sc.size() + big.mn.size()) +
                 4.0 * (big.d.size() + big.dmin.size() + big.drow.size());
  std::vector<float> yb(big.R), tmp(m.K);
  std::vector<int8_t> xq(m.K); std::vector<float> da(nb); std::vector<int32_t> bs(m.K / 32);
  double best = 1e30, best_prep = 1e30;
  volatile float sink = 0;
  for (int it = 0; it < iters; ++it) {
    double t0 = now();
    act_prep(a.xf.data(), m.K, m.fmt == 0, tmp.data(), xq.data(), da.data(), bs.data());
    double t1 = now();
    for (int r = 0; r < big.R; ++r) {
      fn(big, r, xq.data(), bs.data(), I2.data(), Im2.data(), lutu);
      yb[r] = fold(big, r, I2.data(), Im2.data(), da.data());
    }
    double t2 = now();
    sink = sink + yb[big.R - 1];
    if (t2 - t0 < best) { best = t2 - t0; best_prep = t1 - t0; }
  }
  printf("{\"fmt\":%d,\"bits\":%d,\"R\":%d,\"K\":%d,\"T\":%d,\"k32_int_max_abs\":%lld,\"y_max_abs\":%.9g,"
         "\"bench_rows\":%d,\"weight_bytes\":%.0f,\"bpw_stored\":%.5f,\"sec\":%.9g,\"act_prep_ns\":%.1f,"
         "\"ns_per_row\":%.4f,\"GBps\":%.4f,\"GFLOPs\":%.4f}\n",
         m.fmt, m.bits, m.R, m.K, T, imax, ymax, big.R, bytes, bytes * 8 / ((double)big.R * m.K), best,
         best_prep * 1e9, best * 1e9 / big.R, bytes / best / 1e9, 2.0 * big.R * m.K / best / 1e9);
  return 0;
}
