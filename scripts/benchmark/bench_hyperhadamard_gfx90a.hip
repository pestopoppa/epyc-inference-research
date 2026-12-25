// bench_hyperhadamard.hip -- KERNEL-HYPERHADAMARD-GFX90A-MFMA-1 (experimental, standalone, NOT production)
//
// Output-side Hadamard epilogue variants on EXL3-6-like shapes (M rows x K_out=4096, H block N in {128,256}):
//   (a) base_lds      : EXL3-6 stage2_mfma fused epilogue pattern. GEMM C-layout accumulator fragments are
//                       spilled into an LDS phase buffer sh.out[BM*N], __syncthreads, then each wave runs the
//                       per-row register+__shfl_xor FWHT (fwht128 / fwht256) and stores y.
//   (b) reg_shfl      : register-only comparator: lane l holds idx l+64q; log2(N/64) register stages +
//                       6 __shfl_xor stages (7 steps for N=128, 8 steps for N=256). No LDS.
//   (c1) mfma_tok_*   : HyperHadamard, "operand-swapped" epilogue: if the GEMM issues mfma(W^T-frag, X^T-frag)
//                       instead of mfma(X-frag, W-frag) (same registers, swapped operands) the accumulator is
//                       C[n][m]: n bits{0,1}=reg e, n bits{2,3}=lane bits{4,5}, token=lane bits{0..3},
//                       n bits{4..}=tile index t. n bits{0..3} sit exactly in the MFMA B-operand k position, so
//                       one v_mfma_f32_16x16x16{f16,bf16_1k}(H16, acc) per tile transforms them in place;
//                       the remaining log2(N)-4 radix-2 stages act on the tile index = pure in-lane VALU.
//                       Zero shuffles, zero LDS. (Stand-in: fragments are loaded from global as float4.)
//   (c2) mfma_vec_*   : HyperHadamard 2-MFMA schedule on one 256-point chunk per wave: X(A-layout)*H16 transforms
//                       index bits {0..3}; its C-layout result is bit-identical in position to the B-operand
//                       of the next MFMA, which applies H16 (N=256) or I2(x)H8 (N=128, two blocks) to bits {4..7}.
//                       Zero shuffles, zero LDS.
//   Precision of the f32->MFMA operand: f16 (1 term), f16x2 (hi+lo split, 2 MFMAs), bf16x2 (hi+lo, 2 MFMAs).
//   H entries are +-1/0 -> exact in f16/bf16; accumulation is f32.
//
// Lane maps for v_mfma_f32_16x16x16* on gfx90a wave64 (== mma.cuh tile<16,16> get_i/get_j):
//   A[i][k] : lane L, reg e -> i = L%16, k = 4*(L/16)+e
//   B[k][j] : lane L, reg e -> j = L%16, k = 4*(L/16)+e
//   C[i][j] : lane L, reg e -> j = L%16, i = 4*(L/16)+e
// These formulas are mirrored 1:1 in test_hyperhadamard_gfx90a_mfma.py.
//
// Build (compile only): hipcc -O3 --offload-arch=gfx90a -save-temps bench_hyperhadamard.hip -o bench_hyperhadamard
// Run (MI210 only):     ./bench_hyperhadamard [--json out.json] [--reps 200] [--warmup 10] [--seed 1] [--m 1,4,...]
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef short    s4 __attribute__((ext_vector_type(4)));
typedef float    f4 __attribute__((ext_vector_type(4)));

#define HIPCHK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, hipGetErrorString(e_)); exit(2); } } while (0)

constexpr int NOUT = 4096;              // K_out (EXL3-6 output features)
constexpr float PRESCALE = 1.f / 256.f; // EXL3 activation x256 undo (epilogue: v *= 1/256 before fwht)
enum { P_F16 = 0, P_F16X2 = 1, P_BF16X2 = 2 };

__host__ __device__ constexpr float hnorm(int n) { return n == 128 ? 0.08838834764831845f : 0.0625f; }
__host__ __device__ inline float hsgn(unsigned a, unsigned b) { return (__builtin_popcount(a & b) & 1u) ? -1.f : 1.f; }

// ------------------------------------------------------------------------------------------------ device helpers
__device__ __forceinline__ f4 mfma_h(h4 a, h4 b, f4 c) { return __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, c, 0, 0, 0); }
__device__ __forceinline__ f4 mfma_b(s4 a, s4 b, f4 c) { return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0); }
__device__ __forceinline__ short f2bf(float x) { unsigned u = __float_as_uint(x); u += 0x7fffu + ((u >> 16) & 1u); return (short)(u >> 16); }
__device__ __forceinline__ float bf2f(short b) { return __uint_as_float(((unsigned)(unsigned short)b) << 16); }

struct KOp { h4 h; s4 b; }; // constant +-1/0 operand fragment (f16 and bf16 copies; unused one is DCE'd)
__device__ __forceinline__ KOp make_op(float k0, float k1, float k2, float k3) {
    KOp o; o.h = h4{(_Float16)k0, (_Float16)k1, (_Float16)k2, (_Float16)k3};
    o.b = s4{f2bf(k0), f2bf(k1), f2bf(k2), f2bf(k3)}; return o;
}
// acc += DATA_IS_A ? X*K : K*X, X (f32) split into PREC operand terms
template <int P, bool DATA_IS_A>
__device__ __forceinline__ f4 mm(f4 x, const KOp& k, f4 acc) {
    if constexpr (P == P_BF16X2) {
        s4 hi, lo;
#pragma unroll
        for (int e = 0; e < 4; ++e) { hi[e] = f2bf(x[e]); lo[e] = f2bf(x[e] - bf2f(hi[e])); }
        if constexpr (DATA_IS_A) { acc = mfma_b(hi, k.b, acc); acc = mfma_b(lo, k.b, acc); }
        else                     { acc = mfma_b(k.b, hi, acc); acc = mfma_b(k.b, lo, acc); }
    } else {
        h4 hi;
#pragma unroll
        for (int e = 0; e < 4; ++e) hi[e] = (_Float16)x[e];
        acc = DATA_IS_A ? mfma_h(hi, k.h, acc) : mfma_h(k.h, hi, acc);
        if constexpr (P == P_F16X2) {
            h4 lo;
#pragma unroll
            for (int e = 0; e < 4; ++e) lo[e] = (_Float16)(x[e] - (float)hi[e]);
            acc = DATA_IS_A ? mfma_h(lo, k.h, acc) : mfma_h(k.h, lo, acc);
        }
    }
    return acc;
}

// register stages over q (index bits 6..), then 6 __shfl_xor stages over lane bits (EXL3 fwht128 generalised)
template <int Q>
__device__ __forceinline__ void fwht_reg(float (&v)[Q], unsigned lane) {
#pragma unroll
    for (int s = 1; s < Q; s <<= 1)
#pragma unroll
        for (int q = 0; q < Q; ++q) if (!(q & s)) { float a = v[q], b = v[q | s]; v[q] = a + b; v[q | s] = a - b; }
#pragma unroll
    for (int h = 32; h >= 1; h >>= 1)
#pragma unroll
        for (int q = 0; q < Q; ++q) { float p = __shfl_xor(v[q], h); v[q] = (lane & h) ? p - v[q] : v[q] + p; }
}

// ------------------------------------------------------------------------------------------------ (a) base_lds
template <int HN, int BM>
__global__ __launch_bounds__(256) void k_base_lds(const float* __restrict__ in, const _Float16* __restrict__ svh,
                                                  float* __restrict__ y, unsigned M) {
    constexpr int MW = BM >= 64 ? 4 : BM / 16, MT = BM / (16 * MW), NW = 4 / MW, NT = HN / 16 / NW, Q = HN / 64;
    __shared__ float out[BM * HN];
    const unsigned l = threadIdx.x & 63, wave = threadIdx.x >> 6, lm = l & 15, g = l >> 4;
    const unsigned mb = blockIdx.y * BM, nb = blockIdx.x * HN;
    const unsigned ms = mb + (wave % MW) * 16 * MT, nc = (wave / MW) * NT * 16;
    // GEMM accumulator stand-in in stage2_mfma C-layout: acc[mt][n][j] = Y[ms+mt*16+g*4+j][nc+n*16+lm]
    f4 acc[MT][NT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned m = ms + mt * 16 + g * 4 + j, col = nc + n * 16 + lm;
                acc[mt][n][j] = m < M ? in[size_t(m) * NOUT + nb + col] : 0.f;
            }
    // LDS phase buffer (EXL3-6 FUSED path: sh.out[(m-mb)*BN+col-nb] = v)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned m = ms + mt * 16 + g * 4 + j, col = nc + n * 16 + lm;
                if (m < M) out[(m - mb) * HN + col] = acc[mt][n][j];
            }
    __syncthreads();
    for (unsigned r = wave; r < BM && mb + r < M; r += 4) {
        float v[Q];
#pragma unroll
        for (int q = 0; q < Q; ++q) v[q] = out[r * HN + l + 64 * q] * PRESCALE;
        fwht_reg<Q>(v, l);
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            unsigned c = nb + l + 64 * q;
            y[size_t(mb + r) * NOUT + c] = v[q] * hnorm(HN) * (float)svh[c];
        }
    }
}

// ------------------------------------------------------------------------------------------------ (b) reg_shfl
template <int HN>
__global__ __launch_bounds__(256) void k_reg_shfl(const float* __restrict__ in, const _Float16* __restrict__ svh,
                                                  float* __restrict__ y, unsigned M) {
    constexpr int Q = HN / 64, NB = NOUT / HN;
    const unsigned l = threadIdx.x & 63, w = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (w >= M * NB) return;
    const unsigned m = w / NB, og = w % NB;
    const size_t base = size_t(m) * NOUT + og * HN;
    float v[Q];
#pragma unroll
    for (int q = 0; q < Q; ++q) v[q] = in[base + l + 64 * q] * PRESCALE;
    fwht_reg<Q>(v, l);
#pragma unroll
    for (int q = 0; q < Q; ++q) y[base + l + 64 * q] = v[q] * hnorm(HN) * (float)svh[og * HN + l + 64 * q];
}

// ------------------------------------------------------------------------------------------------ (c1) mfma_tok
// 16 independent N-vectors per wave (lane%16 = vector; v = m + M*og so lm == token when M >= 16).
// Lane (lm,g), tile t, reg e  <->  vector lm, index n = 16t + 4g + e   (input AND output: layout fixed point)
template <int HN, int P>
__global__ __launch_bounds__(256) void k_mfma_tok(const float* __restrict__ in, const _Float16* __restrict__ svh,
                                                  float* __restrict__ y, unsigned M) {
    constexpr int T = HN / 16, NB = NOUT / HN;
    const unsigned l = threadIdx.x & 63, lm = l & 15, g = l >> 4;
    const unsigned w = blockIdx.x * 4 + (threadIdx.x >> 6), nvec = M * NB, v = w * 16 + lm;
    if (w * 16 >= nvec) return; // wave-uniform
    const bool ok = v < nvec;
    const unsigned m = ok ? v % M : 0, og = ok ? v / M : 0;
    const size_t base = size_t(m) * NOUT + og * HN;
    // A[i=lm][k=4g+e] = H16[i][k]
    const KOp H = make_op(hsgn(lm, 4 * g + 0), hsgn(lm, 4 * g + 1), hsgn(lm, 4 * g + 2), hsgn(lm, 4 * g + 3));
    f4 c[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        f4 x = ok ? *reinterpret_cast<const f4*>(in + base + 16 * t + 4 * g) : f4{0.f, 0.f, 0.f, 0.f};
        c[t] = mm<P, false>(x * PRESCALE, H, f4{0.f, 0.f, 0.f, 0.f}); // n bits {0..3}: MFMA
    }
#pragma unroll
    for (int s = 1; s < T; s <<= 1) // n bits {4..}: in-lane radix-2 over tile index (commutes with H16 stage)
#pragma unroll
        for (int t = 0; t < T; ++t) if (!(t & s)) { f4 a = c[t], b = c[t | s]; c[t] = a + b; c[t | s] = a - b; }
    if (!ok) return;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const h4 sv = *reinterpret_cast<const h4*>(svh + og * HN + 16 * t + 4 * g);
        f4 o;
#pragma unroll
        for (int e = 0; e < 4; ++e) o[e] = c[t][e] * hnorm(HN) * (float)sv[e];
        *reinterpret_cast<f4*>(y + base + 16 * t + 4 * g) = o;
    }
}

// ------------------------------------------------------------------------------------------------ (c2) mfma_vec
// One 256-float chunk per MFMA pair. In: lane (lm,g) reg e <-> p = 16*lm + 4g + e (A-layout X[i=lm][k=4g+e]).
// Out: lane (lm,g) reg e <-> p = 16*(4g+e) + lm (C-layout D[i'=4g+e][j=lm]). N=128: chunk = 2 adjacent blocks.
template <int HN, int P, int CPW>
__global__ __launch_bounds__(256) void k_mfma_vec(const float* __restrict__ in, const _Float16* __restrict__ svh,
                                                  float* __restrict__ y, unsigned M) {
    const unsigned l = threadIdx.x & 63, lm = l & 15, g = l >> 4;
    const unsigned w = blockIdx.x * 4 + (threadIdx.x >> 6), nchunk = M * (NOUT / 256);
    // step 1: B[k=4g+e][j=lm] = H16[k][j]
    const KOp H1 = make_op(hsgn(lm, 4 * g + 0), hsgn(lm, 4 * g + 1), hsgn(lm, 4 * g + 2), hsgn(lm, 4 * g + 3));
    // step 2: A[i'=lm][i=4g+e] = H16[i'][i] (N=256) or (I2 (x) H8)[i'][i] (N=128)
    float k2[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned i = 4 * g + e;
        k2[e] = HN == 256 ? hsgn(lm, i) : ((lm >> 3) == (i >> 3) ? hsgn(lm & 7, i & 7) : 0.f);
    }
    const KOp H2 = make_op(k2[0], k2[1], k2[2], k2[3]);
#pragma unroll
    for (int cc = 0; cc < CPW; ++cc) {
        const unsigned chunk = w * CPW + cc;
        if (chunk >= nchunk) break; // wave-uniform
        const size_t base = size_t(chunk) * 256;
        const unsigned col0 = (chunk * 256u) % NOUT;
        const f4 x = *reinterpret_cast<const f4*>(in + base + 16 * lm + 4 * g) * PRESCALE;
        const f4 t1 = mm<P, true>(x, H1, f4{0.f, 0.f, 0.f, 0.f});   // bits {0..3}
        const f4 t2 = mm<P, false>(t1, H2, f4{0.f, 0.f, 0.f, 0.f}); // bits {4..7}: C-layout == B-layout, no move
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const unsigned p = 16 * (4 * g + e) + lm;
            y[base + p] = t2[e] * hnorm(HN) * (float)svh[col0 + p];
        }
    }
}

// ------------------------------------------------------------------------------------------------ host
enum { V_BASE, V_REG, V_TOK_F16, V_TOK_F16X2, V_TOK_BF16X2, V_VEC_F16, V_VEC_F16X2, V_VEC_BF16X2, V_COUNT };
struct VInfo { const char* name; const char* family; const char* prec; double tol_rel_l2; };
static const VInfo VINFO[V_COUNT] = {
    {"base_lds", "a", "fp32", 1e-6},        {"reg_shfl", "b", "fp32", 1e-6},
    {"mfma_tok_f16", "c1", "f16", 2e-3},    {"mfma_tok_f16x2", "c1", "f16x2", 2e-6},
    {"mfma_tok_bf16x2", "c1", "bf16x2", 3e-5},
    {"mfma_vec_f16", "c2", "f16", 2e-3},    {"mfma_vec_f16x2", "c2", "f16x2", 2e-6},
    {"mfma_vec_bf16x2", "c2", "bf16x2", 3e-5},
};
constexpr int CPW = 4;

// static per-256-point op counts (per wave); used for the receipt only
static void static_counts(int vid, int hn, double& mfma, double& shfl, int& lds_trip) {
    const int terms = (vid == V_TOK_F16 || vid == V_VEC_F16) ? 1 : 2;
    const double per = 256.0 / hn;
    mfma = 0; shfl = 0; lds_trip = 0;
    if (vid == V_BASE || vid == V_REG) { shfl = per * 6 * (hn / 64); lds_trip = vid == V_BASE; }
    else if (vid <= V_TOK_BF16X2) mfma = per * (hn / 16) * terms / 16.0;
    else mfma = 2.0 * terms;
}

template <int HN>
static const void* pick(int vid, unsigned M, dim3& grid) {
    constexpr unsigned NB = NOUT / HN;
    switch (vid) {
    case V_BASE: {
        unsigned bm = M <= 16 ? 16 : M <= 32 ? 32 : 64;
        if (HN == 256 && bm > 32) bm = 32; // keep sh.out <= 32 KiB
        grid = dim3(NB, (M + bm - 1) / bm);
        if (bm == 16) return reinterpret_cast<const void*>(&k_base_lds<HN, 16>);
        if (bm == 32) return reinterpret_cast<const void*>(&k_base_lds<HN, 32>);
        return reinterpret_cast<const void*>(&k_base_lds<HN, (HN == 128 ? 64 : 32)>);
    }
    case V_REG: grid = dim3((M * NB + 3) / 4); return reinterpret_cast<const void*>(&k_reg_shfl<HN>);
    case V_TOK_F16: case V_TOK_F16X2: case V_TOK_BF16X2: {
        unsigned waves = (M * NB + 15) / 16; grid = dim3((waves + 3) / 4);
        if (vid == V_TOK_F16) return reinterpret_cast<const void*>(&k_mfma_tok<HN, P_F16>);
        if (vid == V_TOK_F16X2) return reinterpret_cast<const void*>(&k_mfma_tok<HN, P_F16X2>);
        return reinterpret_cast<const void*>(&k_mfma_tok<HN, P_BF16X2>);
    }
    default: {
        unsigned waves = (M * (NOUT / 256) + CPW - 1) / CPW; grid = dim3((waves + 3) / 4);
        if (vid == V_VEC_F16) return reinterpret_cast<const void*>(&k_mfma_vec<HN, P_F16, CPW>);
        if (vid == V_VEC_F16X2) return reinterpret_cast<const void*>(&k_mfma_vec<HN, P_F16X2, CPW>);
        return reinterpret_cast<const void*>(&k_mfma_vec<HN, P_BF16X2, CPW>);
    }
    }
}

struct Result {
    std::string variant, family, prec; int hn; unsigned m; unsigned grid_x, grid_y;
    double time_us, gbps, max_abs_err, rel_l2_err, tol; bool pass;
    int num_regs; size_t lds_bytes, local_bytes; double mfma_per_256, shfl_per_256; int lds_roundtrip;
};

static uint64_t rng_state = 1;
static double urand() { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
                        return ((rng_state >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static double nrand() { return std::sqrt(-2.0 * std::log(urand())) * std::cos(6.283185307179586 * urand()); }

int main(int argc, char** argv) {
    const char* json = nullptr; int reps = 200, warmup = 10; uint64_t seed = 1;
    std::vector<unsigned> ms = {1, 4, 8, 16, 32, 64};
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--m") && i + 1 < argc) {
            ms.clear(); for (char* t = strtok(argv[++i], ","); t; t = strtok(nullptr, ",")) ms.push_back(atoi(t));
        } else { fprintf(stderr, "usage: %s [--json out.json] [--reps N] [--warmup N] [--seed S] [--m 1,4,8]\n", argv[0]); return 1; }
    }
    unsigned MMAX = 0; for (unsigned m : ms) { if (m < 1 || m > 64) { fprintf(stderr, "M must be in [1,64]\n"); return 1; } MMAX = std::max(MMAX, m); }
    rng_state = seed * 0x9E3779B97F4A7C15ull + 1;

    hipDeviceProp_t prop; HIPCHK(hipGetDeviceProperties(&prop, 0));
    if (!strstr(prop.gcnArchName, "gfx90a")) fprintf(stderr, "warning: device arch %s is not gfx90a\n", prop.gcnArchName);

    // EXL3-like accumulator: x256-scaled activations -> acc ~ 256*N(0,1) with a few outlier channels
    std::vector<float> acc(size_t(MMAX) * NOUT);
    for (size_t i = 0; i < acc.size(); ++i) acc[i] = float(256.0 * nrand() * ((i % 97) == 0 ? 8.0 : 1.0));
    std::vector<_Float16> svh(NOUT);
    for (int n = 0; n < NOUT; ++n) svh[n] = (_Float16)((urand() < 0.5 ? -1.0 : 1.0) * (0.5 + urand()));

    // FP64 reference: explicit dense matrix product with Sylvester H_N (no fast transform)
    std::vector<double> ref[2];
    for (int hi = 0; hi < 2; ++hi) {
        const int HN = hi ? 256 : 128;
        std::vector<double> H(size_t(HN) * HN);
        for (int a = 0; a < HN; ++a) for (int b = 0; b < HN; ++b) H[size_t(a) * HN + b] = hsgn(a, b);
        ref[hi].assign(size_t(MMAX) * NOUT, 0.0);
        for (unsigned m = 0; m < MMAX; ++m)
            for (int blk = 0; blk < NOUT / HN; ++blk)
                for (int a = 0; a < HN; ++a) {
                    double s = 0;
                    const float* x = &acc[size_t(m) * NOUT + blk * HN];
                    for (int b = 0; b < HN; ++b) s += H[size_t(a) * HN + b] * ((double)x[b] / 256.0);
                    const int n = blk * HN + a;
                    ref[hi][size_t(m) * NOUT + n] = s / std::sqrt((double)HN) * (double)(float)svh[n];
                }
    }

    float *d_in, *d_y; _Float16* d_svh;
    HIPCHK(hipMalloc(&d_in, acc.size() * sizeof(float)));
    HIPCHK(hipMalloc(&d_y, acc.size() * sizeof(float)));
    HIPCHK(hipMalloc(&d_svh, NOUT * sizeof(_Float16)));
    HIPCHK(hipMemcpy(d_in, acc.data(), acc.size() * sizeof(float), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(d_svh, svh.data(), NOUT * sizeof(_Float16), hipMemcpyHostToDevice));
    hipEvent_t e0, e1; HIPCHK(hipEventCreate(&e0)); HIPCHK(hipEventCreate(&e1));

    std::vector<Result> res; bool all_pass = true;
    std::vector<float> hy(acc.size());
    printf("%-16s %4s %3s %10s %9s %12s %12s %5s %5s %6s\n", "variant", "N", "M", "time_us", "GB/s", "max_abs_err",
           "rel_l2_err", "pass", "vgpr", "lds_B");
    for (int hi = 0; hi < 2; ++hi) {
        const int HN = hi ? 256 : 128;
        for (unsigned M : ms) for (int vid = 0; vid < V_COUNT; ++vid) {
            dim3 grid; const void* f = HN == 128 ? pick<128>(vid, M, grid) : pick<256>(vid, M, grid);
            hipFuncAttributes attr; HIPCHK(hipFuncGetAttributes(&attr, f));
            const float* a_in = d_in; const _Float16* a_svh = d_svh; float* a_y = d_y; unsigned a_m = M;
            void* args[] = {(void*)&a_in, (void*)&a_svh, (void*)&a_y, (void*)&a_m};
            HIPCHK(hipMemset(d_y, 0xFF, size_t(M) * NOUT * sizeof(float))); // NaN poison
            for (int r = 0; r < warmup; ++r) HIPCHK(hipLaunchKernel(f, grid, dim3(256), args, 0, 0));
            HIPCHK(hipEventRecord(e0, 0));
            for (int r = 0; r < reps; ++r) HIPCHK(hipLaunchKernel(f, grid, dim3(256), args, 0, 0));
            HIPCHK(hipEventRecord(e1, 0)); HIPCHK(hipEventSynchronize(e1));
            float ms_tot = 0; HIPCHK(hipEventElapsedTime(&ms_tot, e0, e1));
            HIPCHK(hipMemcpy(hy.data(), d_y, size_t(M) * NOUT * sizeof(float), hipMemcpyDeviceToHost));
            double max_abs = 0, num = 0, den = 0;
            for (size_t i = 0; i < size_t(M) * NOUT; ++i) {
                const double d = (double)hy[i] - ref[hi][i];
                const double ad = std::isfinite(d) ? std::fabs(d) : INFINITY;
                max_abs = std::max(max_abs, ad); num += d * d; den += ref[hi][i] * ref[hi][i];
            }
            Result R; R.variant = VINFO[vid].name; R.family = VINFO[vid].family; R.prec = VINFO[vid].prec;
            R.hn = HN; R.m = M; R.grid_x = grid.x; R.grid_y = grid.y;
            R.time_us = 1000.0 * ms_tot / reps;
            R.gbps = (2.0 * M * NOUT * 4 + NOUT * 2) / (R.time_us * 1e3);
            R.max_abs_err = max_abs; R.rel_l2_err = std::isfinite(num) ? std::sqrt(num / den) : INFINITY;
            R.tol = VINFO[vid].tol_rel_l2; R.pass = R.rel_l2_err <= R.tol;
            R.num_regs = attr.numRegs; R.lds_bytes = attr.sharedSizeBytes; R.local_bytes = attr.localSizeBytes;
            static_counts(vid, HN, R.mfma_per_256, R.shfl_per_256, R.lds_roundtrip);
            all_pass &= R.pass; res.push_back(R);
            printf("%-16s %4d %3u %10.3f %9.1f %12.3e %12.3e %5s %5d %6zu\n", R.variant.c_str(), HN, M, R.time_us, R.gbps,
                   R.max_abs_err, R.rel_l2_err, R.pass ? "PASS" : "FAIL", R.num_regs, R.lds_bytes);
        }
    }
    printf("overall: %s\n", all_pass ? "PASS" : "FAIL");

    if (json) {
        FILE* fp = fopen(json, "w");
        if (!fp) { perror(json); return 3; }
        fprintf(fp, "{\n  \"schema\": \"hyperhadamard.bench.v1\",\n  \"task\": \"KERNEL-HYPERHADAMARD-GFX90A-MFMA-1\",\n");
        fprintf(fp, "  \"device\": \"%s\",\n  \"arch\": \"%s\",\n  \"k_out\": %d,\n  \"reps\": %d,\n  \"warmup\": %d,\n"
                    "  \"seed\": %llu,\n  \"all_pass\": %s,\n  \"results\": [\n",
                prop.name, prop.gcnArchName, NOUT, reps, warmup, (unsigned long long)seed, all_pass ? "true" : "false");
        for (size_t i = 0; i < res.size(); ++i) {
            const Result& R = res[i];
            fprintf(fp, "    {\"variant\": \"%s\", \"family\": \"%s\", \"prec\": \"%s\", \"n\": %d, \"m\": %u, "
                        "\"grid\": [%u, %u], \"block\": 256, \"time_us\": %.4f, \"gbps\": %.3f, "
                        "\"max_abs_err\": %.6e, \"rel_l2_err\": %.6e, \"tol_rel_l2\": %.1e, \"pass\": %s, "
                        "\"num_regs\": %d, \"lds_bytes\": %zu, \"local_bytes\": %zu, "
                        "\"mfma_per_256pt\": %.4f, \"shfl_per_256pt\": %.4f, \"lds_roundtrip\": %d}%s\n",
                    R.variant.c_str(), R.family.c_str(), R.prec.c_str(), R.hn, R.m, R.grid_x, R.grid_y, R.time_us,
                    R.gbps, std::isfinite(R.max_abs_err) ? R.max_abs_err : 1e300,
                    std::isfinite(R.rel_l2_err) ? R.rel_l2_err : 1e300, R.tol, R.pass ? "true" : "false",
                    R.num_regs, R.lds_bytes, R.local_bytes, R.mfma_per_256, R.shfl_per_256, R.lds_roundtrip,
                    i + 1 < res.size() ? "," : "");
        }
        fprintf(fp, "  ]\n}\n");
        fclose(fp);
        printf("wrote %s\n", json);
    }
    HIPCHK(hipFree(d_in)); HIPCHK(hipFree(d_y)); HIPCHK(hipFree(d_svh));
    return all_pass ? 0 : 4;
}
