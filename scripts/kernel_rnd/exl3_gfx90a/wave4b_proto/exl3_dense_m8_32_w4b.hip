// Wave-4b dense M=8/16/32: inline input H128 and last-split output H128.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <hipblas/hipblas.h>
namespace exl3 { enum class Codebook { mcg=1, mul1=2 }; }
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx90a__)
#error exl3_fast_wave64_gemv_w2 targets gfx90a (wave64) only
#endif

#define HK(x) do{hipError_t e_=(x);if(e_!=hipSuccess){fprintf(stderr,"HIP error %s:%d %s -> %s\n",__FILE__,__LINE__,#x,hipGetErrorString(e_));std::exit(10);}}while(0)

constexpr int CB_MCG = int(exl3::Codebook::mcg);   // 1
constexpr int CB_MUL1 = int(exl3::Codebook::mul1); // 2
constexpr int U = 4;                               // k-blocks (of 16 inputs) per chunk
constexpr float HNORM = 0.08838834764831845f;      // 1/sqrt(128)
constexpr double PEAK_GBS = 1638.4, Q8_GBS = 1150.0;
constexpr float MUL1_C1 = 0x1.bb8p-8f;             // binary16 0x1eee (exact)
constexpr float MUL1_C2 = -0x1.4c4p+3f;            // binary16 0xc931 (exact)

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef const __attribute__((address_space(4))) uint32_t cu32; // uniform -> s_load
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

// ------------------------------------------------------------------------------------------
// Device decode helpers
// ------------------------------------------------------------------------------------------
// u = s*C mod 2^32 where s = 16-bit half SEL (1 = WORD_1/high, 0 = WORD_0/low) of D; garbage in the
// other half is ignored by SDWA src0_sel / VOP3 op_sel. Two full-rate ops, no extraction.
template <int SEL>
__device__ __forceinline__ uint32_t mulc(uint32_t D, uint32_t cl_s, uint32_t ch_v) {
    uint32_t hi, u;
    if constexpr (SEL) {
        asm("v_mul_lo_u16_sdwa %0, %1, %2 dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:WORD_0"
            : "=v"(hi) : "v"(D), "v"(ch_v));
        asm("v_mad_u32_u16 %0, %1, %2, %3 op_sel:[1,0,0,0]" : "=v"(u) : "v"(D), "s"(cl_s), "v"(hi));
    } else {
        asm("v_mul_lo_u16_sdwa %0, %1, %2 dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:WORD_0"
            : "=v"(hi) : "v"(D), "v"(ch_v));
        asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(u) : "v"(D), "s"(cl_s), "v"(hi));
    }
    return u;
}
// State O spans MSB-first stream bits [b, b+16), b = 16 + (O+1)*K, stream = S[0] (previous lane's last
// word) | S[1..K]. Anchor dword D_a = stream bits [a, a+32): WORD_1 = [a, a+16), WORD_0 = [a+16, a+32).
template <int K, int O> struct StateSrc {
    static constexpr int b = 16 + (O + 1) * K;
    static constexpr bool raw = (b % 16) == 0;
    static constexpr bool k4lead = K == 4 && !raw && ((b % 32) == 20 || (b % 32) == 24 || (b % 32) == 28);
    static constexpr int a = raw ? (b - (b % 32)) : (k4lead ? b : b - 16);
    static constexpr int sel = raw ? ((b % 32) == 0 ? 1 : 0) : (k4lead ? 1 : 0);
};
template <int a>
__device__ __forceinline__ uint32_t anchor(const uint32_t* S) {
    if constexpr ((a & 31) == 0) return S[a >> 5];
    else return __builtin_amdgcn_alignbit(S[a >> 5], S[(a >> 5) + 1], 32 - (a & 31));
}
template <int K, int O>
__device__ __forceinline__ uint32_t umul_state(const uint32_t* S, uint32_t cl_s, uint32_t ch_v) {
    using T = StateSrc<K, O>;
    static_assert(T::a >= 0 && (T::a & 31) + 32 <= 64 && (T::a >> 5) + ((T::a & 31) ? 1 : 0) <= K, "anchor out of run");
    return mulc<T::sel>(anchor<T::a>(S), cl_s, ch_v);
}
// Decode two states (rows r, r+1 of one column) into a packed pair (lo = row r).
// MODE 0: exact binary16 weights.  MODE 1 (mul1 only): packed (1024+S) binary16 pair, affine applied later.
template <int CB, int MODE>
__device__ __forceinline__ h2 decode_pair(uint32_t ua, uint32_t ub) {
    if constexpr (CB == CB_MUL1) {
        uint32_t p = __builtin_amdgcn_sad_hi_u8(ub, 0u, __builtin_amdgcn_sad_u8(ua, 0u, 0x64006400u));
        h2 h = __builtin_bit_cast(h2, p);
        if constexpr (MODE == 1) return h;
        const h2 c1 = {__builtin_bit_cast(_Float16, (uint16_t)0x1eee), __builtin_bit_cast(_Float16, (uint16_t)0x1eee)};
        const h2 c2 = {__builtin_bit_cast(_Float16, (uint16_t)0xc931), __builtin_bit_cast(_Float16, (uint16_t)0xc931)};
        return __builtin_elementwise_fma(h, c1, c2); // v_pk_fma_f16 (single binary16 rounding)
    } else {
        ua = (ua & 0x8fff8fffu) ^ 0x3b603b60u;
        ub = (ub & 0x8fff8fffu) ^ 0x3b603b60u;
        uint32_t lo = __builtin_amdgcn_perm(ub, ua, 0x05040100u); // (ua.lo, ub.lo)
        uint32_t hi = __builtin_amdgcn_perm(ub, ua, 0x07060302u); // (ua.hi, ub.hi)
        return __builtin_bit_cast(h2, lo) + __builtin_bit_cast(h2, hi); // v_pk_add_f16
    }
}
template <int CB> constexpr uint32_t code_lo() { return CB == CB_MUL1 ? 0xd12du : 0x1fedu; }
template <int CB> constexpr uint32_t code_hi() { return CB == CB_MUL1 ? 0x83dcu : 0xcbacu; }

// One 16-input k-block for one lane: 16 pairs (o, o+1), o even.
// element o -> row r = (o&1) + 2*(o>>3) + 8*((o>>1)&1), column sel = (o>>2)&1 (col = p + 8*sel)
// pair (o,o+1) -> rows (r, r+1) -> x_hat pair index t = (o>>3) + 4*((o>>1)&1)
template <int K, int CB, int M, int MODE, int O = 0>
__device__ __forceinline__ void kblock(const uint32_t* S, cu32* xk, float (&acc)[M][2], uint32_t cl_s, uint32_t ch_v) {
    if constexpr (O < 32) {
        constexpr int sel = (O >> 2) & 1, t = (O >> 3) + 4 * ((O >> 1) & 1);
        h2 w = decode_pair<CB, MODE>(umul_state<K, O>(S, cl_s, ch_v), umul_state<K, O + 1>(S, cl_s, ch_v));
#pragma unroll
        for (int m = 0; m < M; ++m)
            acc[m][sel] = __builtin_amdgcn_fdot2(w, __builtin_bit_cast(h2, xk[m * 8 + t]), acc[m][sel], false);
        kblock<K, CB, M, MODE, O + 2>(S, xk, acc, cl_s, ch_v);
    }
}


// Scheduling windows bound decoded-weight live ranges while each pair still serves every M row.
template<int K,int CB,int M,int SB,int O=0>
__device__ __forceinline__ void kblock_tuned(const uint32_t* S,cu32* xk,float (&acc)[M][2],uint32_t cl,uint32_t ch){
 if constexpr(O<32){constexpr int sel=(O>>2)&1,t=(O>>3)+4*((O>>1)&1);
  h2 w=decode_pair<CB,0>(umul_state<K,O>(S,cl,ch),umul_state<K,O+1>(S,cl,ch));
#pragma unroll
  for(int m=0;m<M;++m)acc[m][sel]=__builtin_amdgcn_fdot2(w,__builtin_bit_cast(h2,xk[m*8+t]),acc[m][sel],false);
  if constexpr((O+2)%SB==0)__builtin_amdgcn_sched_barrier(0);
  kblock_tuned<K,CB,M,SB,O+2>(S,xk,acc,cl,ch);
 }
}
// ------------------------------------------------------------------------------------------
// Stage 1: x_hat~ = binary16(256*H128(x*suh)); the output epilogue divides by 256. Stored as xs[(kb*M + m)*8 + t] = half2(x_hat[16kb+2t], x_hat[16kb+2t+1]);
//          xsum[m*(Kin/128) + blk] = sum of the 128 binary16 values (fixed shuffle order). grid (Kin/128, M).
// ------------------------------------------------------------------------------------------
__device__ __forceinline__ void fwht128(float& v0, float& v1, unsigned lane) {
    float a = v0 + v1, b = v0 - v1; v0 = a; v1 = b;
#pragma unroll
    for (int h = 32; h >= 1; h >>= 1) {
        float p0 = __shfl_xor(v0, h), p1 = __shfl_xor(v1, h);
        bool up = lane & h;
        v0 = up ? p0 - v0 : v0 + p0;
        v1 = up ? p1 - v1 : v1 + p1;
    }
}
__device__ __forceinline__ float wave_sum(float v) { // fixed butterfly order -> deterministic, all lanes hold result
#pragma unroll
    for (int h = 32; h >= 1; h >>= 1) v += __shfl_xor(v, h);
    return v;
}
__global__ __launch_bounds__(64) void stage1_xhat(const float* __restrict__ x, const float* __restrict__ suh,
                                                  uint16_t* __restrict__ xs, float* __restrict__ xsum, unsigned Kin, unsigned M) {
    unsigned blk = blockIdx.x, m = blockIdx.y, l = threadIdx.x;
    unsigned i0 = blk * 128 + l, i1 = i0 + 64;
    float v0 = x[size_t(m) * Kin + i0] * suh[i0], v1 = x[size_t(m) * Kin + i1] * suh[i1];
    fwht128(v0, v1, l);
    _Float16 h0 = (_Float16)(v0 * (HNORM * 256.f)), h1 = (_Float16)(v1 * (HNORM * 256.f));
    float s = wave_sum((float)h0 + (float)h1);
    if (l == 0) xsum[size_t(m) * (Kin / 128) + blk] = s;
    for (int q = 0; q < 2; ++q) {
        unsigned i = q ? i1 : i0; _Float16 h = q ? h1 : h0;
        unsigned kb = i >> 4, t = (i & 15) >> 1, e = i & 1;
        xs[(size_t(kb) * M + m) * 16 + 2 * t + e] = __builtin_bit_cast(uint16_t, h);
    }
}

// Epilogue for one (m, 128-column group): raw (lanes l, l+64) -> y. Wave-uniform.
template <int MODE>
__device__ __forceinline__ void epilogue(float v0, float v1, unsigned m, unsigned og, unsigned lane, const float* __restrict__ xsum,
                                         unsigned nb, const float* __restrict__ svh, float* __restrict__ y, unsigned N) {
    if constexpr (MODE == 1) {
        float s = 0.f;
        for (unsigned b = lane; b < nb; b += 64u) s += xsum[size_t(m) * nb + b];
        s = wave_sum(s);
        v0 = MUL1_C1 * v0 + MUL1_C2 * s;
        v1 = MUL1_C1 * v1 + MUL1_C2 * s;
    }
    v0 *= 1.f/256.f; v1 *= 1.f/256.f;
    fwht128(v0, v1, lane);
    unsigned c0 = og * 128u + lane, c1 = c0 + 64u;
    y[size_t(m) * N + c0] = v0 * HNORM * svh[c0];
    y[size_t(m) * N + c1] = v1 * HNORM * svh[c1];
}

// ------------------------------------------------------------------------------------------
// Stage 2 (+ fused Stage 3): grid (N/128, nsplit), block 256 (4 waves). Block owns 128 output columns and
// chunks [y*cpb, (y+1)*cpb) of the Kin/64 four-k-block chunks; waves stride by 4 chunks.
// ws[(split*M + m)*N + col] = partial raw output. fuse: last block per column group finishes y.
// ------------------------------------------------------------------------------------------
struct S2Args {
    const uint32_t* packed; const uint32_t* xs; float* ws; unsigned N, Kin, cpb, nsplit, fuse;
    unsigned* cnt; const float* xsum; const float* svh; float* y;
 const float *x=nullptr,*su=nullptr;
};
template <int K, int CB, int M, bool REPACK, int MODE>
__global__ __launch_bounds__(256) void stage2_gemv(S2Args A) {
    __shared__ float red[4][M][2][64];
    unsigned& last_sh = *reinterpret_cast<unsigned*>(&red[0][0][0][0]); // reused after the partial stores
    const unsigned lane = threadIdx.x & 63u;
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const unsigned og = blockIdx.x, split = blockIdx.y;
    const unsigned t = lane >> 3, p = lane & 7u;
    const unsigned src = ((lane & ~7u) | ((lane - 1u) & 7u)) << 2; // ds_bpermute byte address of lane-1 (circular in tile)
    const unsigned chunks_total = A.Kin / 64u, ntile = A.N / 16u;
    const uint32_t cl_s = __builtin_amdgcn_readfirstlane(code_lo<CB>()), ch_v = code_hi<CB>();
    cu32* cx = (cu32*)A.xs;
    float acc[M][2];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m][0] = acc[m][1] = 0.f;
    const unsigned c_begin = split * A.cpb, c_end = min(c_begin + A.cpb, chunks_total);
    for (unsigned c = c_begin + wave; c < c_end; c += 4u) {
        uint32_t wd[U][K];
        if constexpr (REPACK) {
            const u32x4* base = reinterpret_cast<const u32x4*>(A.packed + (size_t(og) * chunks_total + c) * (64u * U * K));
            uint32_t flat[U * K];
#pragma unroll
            for (int i = 0; i < K; ++i) {
                u32x4 v = __builtin_nontemporal_load(base + i * 64 + lane);
                flat[4 * i] = v.x; flat[4 * i + 1] = v.y; flat[4 * i + 2] = v.z; flat[4 * i + 3] = v.w;
            }
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int j = 0; j < K; ++j) wd[u][j] = flat[u * K + j];
        } else {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const uint32_t* tp = A.packed + (size_t(c * U + u) * ntile + og * 8u + t) * (8u * K) + p * K;
                if constexpr (K == 4) {
                    u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(tp));
                    wd[u][0] = v.x; wd[u][1] = v.y; wd[u][2] = v.z; wd[u][3] = v.w;
                } else {
#pragma unroll
                    for (int j = 0; j < K; ++j) wd[u][j] = __builtin_nontemporal_load(tp + j);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            uint32_t S[K + 1];
            S[0] = (uint32_t)__builtin_amdgcn_ds_bpermute((int)src, (int)wd[u][K - 1]);
#pragma unroll
            for (int j = 0; j < K; ++j) S[j + 1] = wd[u][j];
            kblock<K, CB, M, MODE>(S, cx + size_t(c * U + u) * M * 8u, acc, cl_s, ch_v);
            // Bound SGPR live ranges (M*8 x_hat SGPRs per k-block) so the next k-block's s_loads are not hoisted.
            if constexpr (M >= 3) __builtin_amdgcn_sched_barrier(0);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) { red[wave][m][0][lane] = acc[m][0]; red[wave][m][1][lane] = acc[m][1]; }
    __syncthreads();
    const unsigned N = A.N, nb = A.Kin / 128u;
    if (A.fuse && A.nsplit == 1) {
        // single split: finish directly from LDS (wave w handles row m = w)
        for (unsigned m = wave; m < unsigned(M); m += 4) {
            // lane l -> column l (l<64) and l+64; LDS index: col cc -> l8 = (cc>>4)*8 + (cc&7), sel = (cc>>3)&1
            float v[2];
            for (int q = 0; q < 2; ++q) {
                unsigned cc = lane + 64u * q, l8 = (cc >> 4) * 8u + (cc & 7u), sel = (cc >> 3) & 1u;
                v[q] = red[0][m][sel][l8] + red[1][m][sel][l8] + red[2][m][sel][l8] + red[3][m][sel][l8];
            }
            epilogue<MODE>(v[0], v[1], m, og, lane, A.xsum, nb, A.svh, A.y, N);
        }
        return;
    }
    for (unsigned e = threadIdx.x; e < unsigned(M) * 128u; e += 256u) {
        unsigned m = e >> 7, sel = (e >> 6) & 1u, l = e & 63u;
        float s = red[0][m][sel][l] + red[1][m][sel][l] + red[2][m][sel][l] + red[3][m][sel][l];
        unsigned col = og * 128u + (l >> 3) * 16u + (l & 7u) + 8u * sel;
        A.ws[(size_t(split) * M + m) * N + col] = s;
    }
    if (!A.fuse) return;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned prev = __hip_atomic_fetch_add(A.cnt + og*32, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        last_sh = prev == A.nsplit - 1u;
    }
    __syncthreads();
    if (!last_sh) return;
    __threadfence();
    for (unsigned m = wave; m < unsigned(M); m += 4) {
        unsigned c0 = og * 128u + lane;
        float v0 = 0.f, v1 = 0.f;
        for (unsigned s = 0; s < A.nsplit; ++s) { // fixed order -> deterministic
            const float* r = A.ws + (size_t(s) * M + m) * N;
            v0 += __hip_atomic_load(r + c0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            v1 += __hip_atomic_load(r + c0 + 64u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        epilogue<MODE>(v0, v1, m, og, lane, A.xsum, nb, A.svh, A.y, N);
    }
    if (threadIdx.x == 0) A.cnt[og*32] = 0u; // re-arm for the next launch (kernel boundary orders it)
}

template <int K, int CB, int M, int NW, bool PRELOAD, int SB=0>
__global__ __launch_bounds__(NW*64) void stage2_reg(S2Args A) {
    constexpr bool REPACK=false; constexpr int MODE=0;
    __shared__ float red[NW][M][2][64];
    unsigned& last_sh = *reinterpret_cast<unsigned*>(&red[0][0][0][0]); // reused after the partial stores
    const unsigned lane = threadIdx.x & 63u;
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const unsigned og = blockIdx.x, split = blockIdx.y;
    const unsigned t = lane >> 3, p = lane & 7u;
    const unsigned src = ((lane & ~7u) | ((lane - 1u) & 7u)) << 2; // ds_bpermute byte address of lane-1 (circular in tile)
    const unsigned chunks_total = A.Kin / 64u, ntile = A.N / 16u;
    const uint32_t cl_s = __builtin_amdgcn_readfirstlane(code_lo<CB>()), ch_v = code_hi<CB>();
    cu32* cx = (cu32*)A.xs;
    float acc[M][2];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m][0] = acc[m][1] = 0.f;
    const unsigned c_begin = split * A.cpb, c_end = min(c_begin + A.cpb, chunks_total);
    for (unsigned c = c_begin + wave; c < c_end; c += NW) {
        uint32_t wd[U][K];
        if constexpr (PRELOAD && REPACK) {
            const u32x4* base = reinterpret_cast<const u32x4*>(A.packed + (size_t(og) * chunks_total + c) * (64u * U * K));
            uint32_t flat[U * K];
#pragma unroll
            for (int i = 0; i < K; ++i) {
                u32x4 v = __builtin_nontemporal_load(base + i * 64 + lane);
                flat[4 * i] = v.x; flat[4 * i + 1] = v.y; flat[4 * i + 2] = v.z; flat[4 * i + 3] = v.w;
            }
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int j = 0; j < K; ++j) wd[u][j] = flat[u * K + j];
        } else if constexpr(PRELOAD) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const uint32_t* tp = A.packed + (size_t(c * U + u) * ntile + og * 8u + t) * (8u * K) + p * K;
                if constexpr (K == 4) {
                    u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(tp));
                    wd[u][0] = v.x; wd[u][1] = v.y; wd[u][2] = v.z; wd[u][3] = v.w;
                } else {
#pragma unroll
                    for (int j = 0; j < K; ++j) wd[u][j] = __builtin_nontemporal_load(tp + j);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if constexpr(!PRELOAD) {
                const uint32_t* tp=A.packed+(size_t(c*U+u)*ntile+og*8u+t)*(8u*K)+p*K;
#pragma unroll
                for(int j=0;j<K;++j)wd[u][j]=__builtin_nontemporal_load(tp+j);
            }
            uint32_t S[K + 1];
            S[0] = (uint32_t)__builtin_amdgcn_ds_bpermute((int)src, (int)wd[u][K - 1]);
#pragma unroll
            for (int j = 0; j < K; ++j) S[j + 1] = wd[u][j];
            if constexpr(SB) kblock_tuned<K,CB,M,SB>(S,cx+size_t(c*U+u)*M*8u,acc,cl_s,ch_v);
            else kblock<K, CB, M, MODE>(S, cx + size_t(c * U + u) * M * 8u, acc, cl_s, ch_v);
            // Bound SGPR live ranges (M*8 x_hat SGPRs per k-block) so the next k-block's s_loads are not hoisted.
            if constexpr (M >= 3) __builtin_amdgcn_sched_barrier(0);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) { red[wave][m][0][lane] = acc[m][0]; red[wave][m][1][lane] = acc[m][1]; }
    __syncthreads();
    const unsigned N = A.N, nb = A.Kin / 128u;
    if (A.fuse && A.nsplit == 1) {
        // single split: finish directly from LDS (wave w handles row m = w)
        for (unsigned m = wave; m < unsigned(M); m += NW) {
            // lane l -> column l (l<64) and l+64; LDS index: col cc -> l8 = (cc>>4)*8 + (cc&7), sel = (cc>>3)&1
            float v[2];
            for (int q = 0; q < 2; ++q) {
                unsigned cc = lane + 64u * q, l8 = (cc >> 4) * 8u + (cc & 7u), sel = (cc >> 3) & 1u;
                v[q]=0;
#pragma unroll
                for(int w=0;w<NW;++w)v[q]+=red[w][m][sel][l8];
            }
            epilogue<MODE>(v[0], v[1], m, og, lane, A.xsum, nb, A.svh, A.y, N);
        }
        return;
    }
    for (unsigned e = threadIdx.x; e < unsigned(M) * 128u; e += NW*64) {
        unsigned m = e >> 7, sel = (e >> 6) & 1u, l = e & 63u;
        float s=0;
#pragma unroll
        for(int w=0;w<NW;++w)s+=red[w][m][sel][l];
        unsigned col = og * 128u + (l >> 3) * 16u + (l & 7u) + 8u * sel;
        A.ws[(size_t(split) * M + m) * N + col] = s;
    }
    if (!A.fuse) return;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned prev = __hip_atomic_fetch_add(A.cnt + og*32, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        last_sh = prev == A.nsplit - 1u;
    }
    __syncthreads();
    if (!last_sh) return;
    __threadfence();
    for (unsigned m = wave; m < unsigned(M); m += NW) {
        unsigned c0 = og * 128u + lane;
        float v0 = 0.f, v1 = 0.f;
        for (unsigned s = 0; s < A.nsplit; ++s) { // fixed order -> deterministic
            const float* r = A.ws + (size_t(s) * M + m) * N;
            v0 += __hip_atomic_load(r + c0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            v1 += __hip_atomic_load(r + c0 + 64u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        epilogue<MODE>(v0, v1, m, og, lane, A.xsum, nb, A.svh, A.y, N);
    }
    if (threadIdx.x == 0) A.cnt[og*32] = 0u; // re-arm for the next launch (kernel boundary orders it)
}

template <int K, int CB, int M, int NW, bool PRELOAD>
__global__ __launch_bounds__(NW*64) __attribute__((amdgpu_waves_per_eu(8,8))) void stage2_occ(S2Args A) {
    constexpr bool REPACK=false; constexpr int MODE=0;
    __shared__ float red[NW][M][2][64];
    unsigned& last_sh = *reinterpret_cast<unsigned*>(&red[0][0][0][0]); // reused after the partial stores
    const unsigned lane = threadIdx.x & 63u;
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const unsigned og = blockIdx.x, split = blockIdx.y;
    const unsigned t = lane >> 3, p = lane & 7u;
    const unsigned src = ((lane & ~7u) | ((lane - 1u) & 7u)) << 2; // ds_bpermute byte address of lane-1 (circular in tile)
    const unsigned chunks_total = A.Kin / 64u, ntile = A.N / 16u;
    const uint32_t cl_s = __builtin_amdgcn_readfirstlane(code_lo<CB>()), ch_v = code_hi<CB>();
    cu32* cx = (cu32*)A.xs;
    float acc[M][2];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m][0] = acc[m][1] = 0.f;
    const unsigned c_begin = split * A.cpb, c_end = min(c_begin + A.cpb, chunks_total);
    for (unsigned c = c_begin + wave; c < c_end; c += NW) {
        uint32_t wd[U][K];
        if constexpr (PRELOAD && REPACK) {
            const u32x4* base = reinterpret_cast<const u32x4*>(A.packed + (size_t(og) * chunks_total + c) * (64u * U * K));
            uint32_t flat[U * K];
#pragma unroll
            for (int i = 0; i < K; ++i) {
                u32x4 v = __builtin_nontemporal_load(base + i * 64 + lane);
                flat[4 * i] = v.x; flat[4 * i + 1] = v.y; flat[4 * i + 2] = v.z; flat[4 * i + 3] = v.w;
            }
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int j = 0; j < K; ++j) wd[u][j] = flat[u * K + j];
        } else if constexpr(PRELOAD) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const uint32_t* tp = A.packed + (size_t(c * U + u) * ntile + og * 8u + t) * (8u * K) + p * K;
                if constexpr (K == 4) {
                    u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(tp));
                    wd[u][0] = v.x; wd[u][1] = v.y; wd[u][2] = v.z; wd[u][3] = v.w;
                } else {
#pragma unroll
                    for (int j = 0; j < K; ++j) wd[u][j] = __builtin_nontemporal_load(tp + j);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if constexpr(!PRELOAD) {
                const uint32_t* tp=A.packed+(size_t(c*U+u)*ntile+og*8u+t)*(8u*K)+p*K;
#pragma unroll
                for(int j=0;j<K;++j)wd[u][j]=__builtin_nontemporal_load(tp+j);
            }
            uint32_t S[K + 1];
            S[0] = (uint32_t)__builtin_amdgcn_ds_bpermute((int)src, (int)wd[u][K - 1]);
#pragma unroll
            for (int j = 0; j < K; ++j) S[j + 1] = wd[u][j];
            kblock<K, CB, M, MODE>(S, cx + size_t(c * U + u) * M * 8u, acc, cl_s, ch_v);
            // Bound SGPR live ranges (M*8 x_hat SGPRs per k-block) so the next k-block's s_loads are not hoisted.
            if constexpr (M >= 3) __builtin_amdgcn_sched_barrier(0);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) { red[wave][m][0][lane] = acc[m][0]; red[wave][m][1][lane] = acc[m][1]; }
    __syncthreads();
    const unsigned N = A.N, nb = A.Kin / 128u;
    if (A.fuse && A.nsplit == 1) {
        // single split: finish directly from LDS (wave w handles row m = w)
        for (unsigned m = wave; m < unsigned(M); m += NW) {
            // lane l -> column l (l<64) and l+64; LDS index: col cc -> l8 = (cc>>4)*8 + (cc&7), sel = (cc>>3)&1
            float v[2];
            for (int q = 0; q < 2; ++q) {
                unsigned cc = lane + 64u * q, l8 = (cc >> 4) * 8u + (cc & 7u), sel = (cc >> 3) & 1u;
                v[q]=0;
#pragma unroll
                for(int w=0;w<NW;++w)v[q]+=red[w][m][sel][l8];
            }
            epilogue<MODE>(v[0], v[1], m, og, lane, A.xsum, nb, A.svh, A.y, N);
        }
        return;
    }
    for (unsigned e = threadIdx.x; e < unsigned(M) * 128u; e += NW*64) {
        unsigned m = e >> 7, sel = (e >> 6) & 1u, l = e & 63u;
        float s=0;
#pragma unroll
        for(int w=0;w<NW;++w)s+=red[w][m][sel][l];
        unsigned col = og * 128u + (l >> 3) * 16u + (l & 7u) + 8u * sel;
        A.ws[(size_t(split) * M + m) * N + col] = s;
    }
    if (!A.fuse) return;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned prev = __hip_atomic_fetch_add(A.cnt + og*32, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        last_sh = prev == A.nsplit - 1u;
    }
    __syncthreads();
    if (!last_sh) return;
    __threadfence();
    for (unsigned m = wave; m < unsigned(M); m += NW) {
        unsigned c0 = og * 128u + lane;
        float v0 = 0.f, v1 = 0.f;
        for (unsigned s = 0; s < A.nsplit; ++s) { // fixed order -> deterministic
            const float* r = A.ws + (size_t(s) * M + m) * N;
            v0 += __hip_atomic_load(r + c0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            v1 += __hip_atomic_load(r + c0 + 64u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        epilogue<MODE>(v0, v1, m, og, lane, A.xsum, nb, A.svh, A.y, N);
    }
    if (threadIdx.x == 0) A.cnt[og*32] = 0u; // re-arm for the next launch (kernel boundary orders it)
}

// Unfused Stage 3: y[m][c] = svh[c] * H128(affine(sum_split ws))[c]. grid (N/128, M), block 64.
template <int MODE>
__global__ __launch_bounds__(64) void stage3_out(const float* __restrict__ ws, const float* __restrict__ xsum, const float* __restrict__ svh,
                                                 float* __restrict__ y, unsigned N, unsigned Kin, unsigned M, unsigned nsplit) {
    unsigned blk = blockIdx.x, m = blockIdx.y, l = threadIdx.x;
    unsigned c0 = blk * 128 + l, c1 = c0 + 64;
    float v0 = 0.f, v1 = 0.f;
    for (unsigned s = 0; s < nsplit; ++s) {
        const float* r = ws + (size_t(s) * M + m) * N;
        v0 += r[c0]; v1 += r[c1];
    }
    epilogue<MODE>(v0, v1, m, blk, l, xsum, Kin / 128u, svh, y, N);
}

// L2 flush: read-only sweep of a buffer >> 8 MB L2 (clean lines, no write-back inside timed region).
__global__ void l2_flush(const uint4* __restrict__ buf, size_t n, uint32_t* sink) {
    uint32_t a = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        uint4 v = buf[i]; a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x9e3779b9u) sink[0] = a;
}

// ------------------------------------------------------------------------------------------
// Host oracle: exact ports of state_at_n / decode (binary16 via _Float16) + FP64 transforms.
static float h_half_bits(uint16_t u) { _Float16 h; std::memcpy(&h, &u, 2); return (float)h; }
static float h_half_round(float x) { return (float)(_Float16)x; }
static uint16_t h_state(const uint32_t* tile, unsigned n_hw, unsigned r, unsigned c) {
    unsigned element = ((c % 8u) * 4u + (r % 8u) / 2u) * 8u + (r % 2u) + (r / 8u) * 2u + (c / 8u) * 4u;
    unsigned total_bits = 16u * n_hw, word_count = n_hw >> 1;
    unsigned bit_end = ((element + 1u) * n_hw) >> 4, pos = (bit_end + total_bits - 16u) % total_bits, w0 = pos >> 5;
    uint64_t pair = (uint64_t(tile[w0]) << 32) | uint64_t(tile[(w0 + 1u) % word_count]);
    return uint16_t((pair >> (48u - (pos & 31u))) & 0xffffu);
}
static float h_decode(uint16_t s, int cb) {
    if (cb == CB_MCG) {
        uint32_t u = ((uint32_t(s) * 0xcbac1fedu) & 0x8fff8fffu) ^ 0x3b603b60u;
        return h_half_round(h_half_bits(uint16_t(u)) + h_half_bits(uint16_t(u >> 16)));
    }
    uint32_t u = uint32_t(s) * 0x83dcd12du;
    uint16_t sum = 0x6400u + (u & 255u) + ((u >> 8) & 255u) + ((u >> 16) & 255u) + (u >> 24);
    return h_half_round(std::fmaf(h_half_bits(sum), h_half_bits(0x1eee), h_half_bits(0xc931)));
}
static int h_sign(unsigned a, unsigned b) { return (__builtin_popcount(a & b) & 1) ? -1 : 1; }
// y_ref[m][c] for c in [cb0*128, cb1*128), FP64 exact fused math on host-decoded W.
static void host_ref(const std::vector<uint32_t>& pk, const std::vector<float>& suh, const std::vector<float>& svh,
                     const std::vector<float>& x, unsigned M, unsigned N, unsigned Kin, unsigned K, int cb,
                     unsigned cb0, unsigned cb1, std::vector<double>& out) {
    unsigned n_hw = 16 * K;
    std::vector<double> xh(size_t(M) * Kin);
    for (unsigned m = 0; m < M; ++m)
        for (unsigned i = 0; i < Kin; ++i) {
            double s = 0; unsigned b = i / 128 * 128;
            for (unsigned j = 0; j < 128; ++j) s += h_sign(i % 128, j) * double(x[size_t(m) * Kin + b + j]) * suh[b + j];
            xh[size_t(m) * Kin + i] = s / std::sqrt(128.0);
        }
    out.assign(size_t(M) * N, 0.0);
    std::vector<double> raw(size_t(M) * 128);
    for (unsigned blk = cb0; blk < cb1; ++blk) {
        std::fill(raw.begin(), raw.end(), 0.0);
        for (unsigned cc = 0; cc < 128; ++cc) {
            unsigned c = blk * 128 + cc;
            for (unsigned i = 0; i < Kin; ++i) {
                const uint32_t* tile = pk.data() + (size_t(i / 16) * (N / 16) + c / 16) * (n_hw / 2);
                double w = h_decode(h_state(tile, n_hw, i % 16, c % 16), cb);
                for (unsigned m = 0; m < M; ++m) raw[m * 128 + cc] += w * xh[size_t(m) * Kin + i];
            }
        }
        for (unsigned m = 0; m < M; ++m)
            for (unsigned cc = 0; cc < 128; ++cc) {
                double s = 0;
                for (unsigned j = 0; j < 128; ++j) s += h_sign(j, cc) * raw[m * 128 + j];
                unsigned c = blk * 128 + cc;
                out[size_t(m) * N + c] = s / std::sqrt(128.0) * svh[c];
            }
    }
}
static std::vector<char> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { fprintf(stderr, "FATAL cannot open %s\n", p.c_str()); std::exit(2); }
    return {std::istreambuf_iterator<char>(f), {}};
}
// Minimal parser: rows of the 2-D numeric array following "key": in a JSON text.
static std::vector<std::vector<double>> json_matrix(const std::string& txt, const std::string& key) {
    std::vector<std::vector<double>> rows;
    size_t k = txt.find("\"" + key + "\"");
    if (k == std::string::npos) { fprintf(stderr, "FATAL key %s missing\n", key.c_str()); std::exit(2); }
    size_t i = txt.find('[', k);
    int depth = 0;
    for (; i < txt.size(); ++i) {
        char ch = txt[i];
        if (ch == '[') { if (++depth == 2) rows.emplace_back(); }
        else if (ch == ']') { if (--depth == 0) break; }
        else if (depth == 2 && (ch == '-' || ch == '+' || ch == '.' || (ch >= '0' && ch <= '9'))) {
            char* e; double v = std::strtod(txt.c_str() + i, &e); rows.back().push_back(v); i = size_t(e - txt.c_str()) - 1;
        }
    }
    return rows;
}
static std::vector<float> f16file(const std::string& p) {
    auto b = slurp(p); std::vector<float> v(b.size() / 2);
    for (size_t i = 0; i < v.size(); ++i) { uint16_t u; std::memcpy(&u, b.data() + 2 * i, 2); v[i] = h_half_bits(u); }
    return v;
}
static uint32_t hsh(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return uint32_t(x); }

struct Err { double max_abs, rel_rms; };
template <class A, class B> static Err cmp(const A& got, const B& ref, size_t n, size_t off = 0) {
    double mx = 0, se = 0, sr = 0;
    for (size_t i = off; i < off + n; ++i) {
        double d = double(got[i]) - double(ref[i]);
        if (!std::isfinite(double(got[i]))) mx = INFINITY;
        mx = std::max(mx, std::fabs(d)); se += d * d; sr += double(ref[i]) * double(ref[i]);
    }
    return {mx, sr > 0 ? std::sqrt(se / sr) : (se > 0 ? INFINITY : 0.0)};
}



using h4 = _Float16 __attribute__((ext_vector_type(4)));
using f4 = float __attribute__((ext_vector_type(4)));
struct MA {
 const uint32_t* packed; const uint16_t* xs; float* ws; float* y; const float* svh;
 unsigned N, Kin, M, cpb, nsplit, fuse; unsigned* cnt; const float *x=nullptr,*su=nullptr;
};
// Stores two adjacent K values per dword. Consecutive N columns hit consecutive LDS banks.
template<int K,int CB,int BN,int O=0>
__device__ __forceinline__ void decode_lds(const uint32_t* S, uint32_t* dst, unsigned col,
                                          uint32_t cl, uint32_t ch) {
 if constexpr(O<32) {
  constexpr int r=2*(O>>3)+8*((O>>1)&1), c=8*((O>>2)&1);
  h2 w=decode_pair<CB,0>(umul_state<K,O>(S,cl,ch),umul_state<K,O+1>(S,cl,ch));
  // Exhaustive codebook enumeration: all nonzero decoded weights are normal FP16.
  // Pack the two 8-column halves contiguously, then XOR K-row groups.
  // Native decode stores and MFMA reads now use all 32 LDS banks.
  unsigned cc=col+c;
  unsigned sw=((cc&7)+(cc/16)*8+(cc&8)*(BN/16))^(((r/2>>1)&3)*8);
  dst[(r/2)*BN+sw]=__builtin_bit_cast(uint32_t,w);
  if constexpr((O&3)==2)__builtin_amdgcn_sched_barrier(0);
  decode_lds<K,CB,BN,O+2>(S,dst,col,cl,ch);
 }
}
template<int K,int CB,int BN,int BK>
__device__ __forceinline__ void load_tile(MA A, uint32_t* dst, unsigned kb0) {
 unsigned wave=threadIdx.x>>6, l=threadIdx.x&63, p=l&7, tile=l>>3;
 if(wave<BK/16 && l<BN/2 && kb0+wave<A.Kin/16) {
  const uint32_t* ptr=A.packed+(size_t(kb0+wave)*(A.N/16)+blockIdx.x*(BN/16)+tile)*(8*K)+p*K;
  uint32_t wd[K];
#pragma unroll
  for(int j=0;j<K;++j) wd[j]=__builtin_nontemporal_load(ptr+j);
  uint32_t S[K+1];
  S[0]=__shfl(wd[K-1], (l&~7u)|((p-1)&7));
#pragma unroll
  for(int j=0;j<K;++j) S[j+1]=wd[j];
  decode_lds<K,CB,BN>(S,dst+wave*8*BN,tile*16+p,code_lo<CB>(),code_hi<CB>());
 }
}
#include "exl3_coop_decode.hpp"
// Four waves: MW waves along M and 4/MW along N. Each decoded weight tile serves all M waves.
// Two LDS buffers overlap next native decode/stores with the current tile's register MFMA work.
template<int K,int CB,int BM,int BN,int BK,bool FUSED=true>
__global__ __launch_bounds__(256) void stage2_mfma(MA A) {
 constexpr int MW=BM>=64?4:BM/16, MT=BM/(16*MW), NW=4/MW, NT=BN/16/NW, WORDS=BK*BN;
 static_assert(BM==16||BM==32||BM==64||BM==128);
 __shared__ union { uint32_t w[WORDS]; float out[(FUSED&&BN==128)?BM*BN:1]; } sh;
 unsigned l=threadIdx.x&63, wave=threadIdx.x>>6, lm=l&15, g=l>>4;
 unsigned mb=blockIdx.y*BM, nb=blockIdx.x*BN;
 unsigned ms=mb+(wave%MW)*16*MT, nc=(wave/MW)*NT*16;
 f4 acc[MT][NT];
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) acc[mt][n]=f4{0,0,0,0};
 unsigned begin=blockIdx.z*A.cpb, end=min(begin+A.cpb,A.Kin/BK);
 load_tile<K,CB,BN,BK>(A,sh.w,begin*(BK/16));
 __syncthreads();
 for(unsigned kt=begin;kt<end;++kt) {
  unsigned buf=(kt-begin)&1u;
  if(kt+1<end) load_tile<K,CB,BN,BK>(A,sh.w+(1-buf)*(BK/2*BN),(kt+1)*(BK/16));
#pragma unroll
  for(int kk=0;kk<BK/16;++kk) {
   h4 av[MT];
#pragma unroll
   for(int mt=0;mt<MT;++mt){unsigned m=ms+mt*16+lm;
    av[mt]=m<A.M?*reinterpret_cast<const h4*>(A.xs+(size_t(kt*(BK/16)+kk)*A.M+m)*16+g*4):h4{0,0,0,0};}
#pragma unroll
   for(int n=0;n<NT;++n) {
    unsigned col=nc+n*16+lm;
    unsigned ix=buf*(BK/2*BN)+(kk*8+g*2)*BN+(((col&7)+(col/16)*8+(col&8)*(BN/16))^(g*8));
    h2 b0=__builtin_bit_cast(h2,sh.w[ix]), b1=__builtin_bit_cast(h2,sh.w[ix+BN]);
    h4 bv={b0[0],b0[1],b1[0],b1[1]};
#pragma unroll
    for(int mt=0;mt<MT;++mt)acc[mt][n]=__builtin_amdgcn_mfma_f32_16x16x16f16(av[mt],bv,acc[mt][n],0,0,0);
   }
  }
  __syncthreads();
 }
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) {
#pragma unroll
  for(int j=0;j<4;++j) {
   unsigned m=ms+mt*16+g*4+j, col=nb+nc+n*16+lm;
   if(m<A.M) {
    // Stage 3 undoes the exact power-of-two activation scale.
    float v=acc[mt][n][j];
    if(FUSED && A.fuse && A.nsplit==1 && BN==128) sh.out[(m-mb)*BN+col-nb]=v;
    else A.ws[(size_t(blockIdx.z)*A.M+m)*A.N+col]=v;
   }
  }
 }
 if(!FUSED || !A.fuse || BN!=128) return;
 __syncthreads();
 if(A.nsplit>1) {
  __threadfence();
  if(threadIdx.x==0) {
   unsigned ix=blockIdx.y*gridDim.x+blockIdx.x;
   sh.w[0]=__hip_atomic_fetch_add(A.cnt+ix*32,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT)==A.nsplit-1;
  }
  __syncthreads();
  if(!sh.w[0]) return;
  __threadfence();
 }
 for(unsigned r=wave;r<BM && mb+r<A.M;r+=4) {
  float v0=0,v1=0;
  if(A.nsplit==1) { v0=sh.out[r*128+l];v1=sh.out[r*128+l+64]; }
  else for(unsigned k=0;k<A.nsplit;++k) {
   const float* p=A.ws+(size_t(k)*A.M+mb+r)*A.N+nb+l;
   v0+=__hip_atomic_load(p,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
   v1+=__hip_atomic_load(p+64,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
  }
  epilogue<0>(v0,v1,mb+r,blockIdx.x,l,nullptr,0,A.svh,A.y,A.N);
 }
 if(threadIdx.x==0 && A.nsplit>1) A.cnt[(blockIdx.y*gridDim.x+blockIdx.x)*32]=0;
}

// A direct register-staged alternative: each wave owns 16/32 N columns and all BM rows.
// A native stream is addressed in place; no expanded or reordered global weight buffer exists.
template<int K,int CB>
__device__ __forceinline__ uint32_t direct_u(const uint32_t* tile,int bit) {
 int wi=bit>>5;if(wi<0)wi+=8*K;int wj=wi+1;if(wj==8*K)wj=0;
 uint32_t a=tile[wi],b=tile[wj];
 uint32_t st=(bit&31)?__builtin_amdgcn_alignbit(a,b,32-(bit&31)):a;
 return mulc<1>(st,code_lo<CB>(),code_hi<CB>());
}

template<int CB>__device__ __forceinline__ h4 direct_k4(const uint32_t* tile,unsigned col,unsigned g){
 unsigned wi=((col&7)*4+(g&1)*2+((col&8)?0:-1))&31;
 uint32_t a=tile[wi],b=tile[(wi+1)&31],c=tile[(wi+2)&31];
 unsigned off=((col&8)?4:20)+(g>>1)*8;
 uint32_t a0=__builtin_amdgcn_alignbit(a,b,32-off),a1=__builtin_amdgcn_alignbit(b,c,32-off);
 uint32_t b0=off==28?b:__builtin_amdgcn_alignbit(a,b,28-off),b1=off==28?c:__builtin_amdgcn_alignbit(b,c,28-off);
 h2 v0=decode_pair<CB,0>(mulc<1>(a0,code_lo<CB>(),code_hi<CB>()),mulc<1>(b0,code_lo<CB>(),code_hi<CB>()));
 h2 v1=decode_pair<CB,0>(mulc<1>(a1,code_lo<CB>(),code_hi<CB>()),mulc<1>(b1,code_lo<CB>(),code_hi<CB>()));
 return h4{v0[0],v0[1],v1[0],v1[1]};
}
template<int K,int CB,int BM,int BN,int BK>
__global__ __launch_bounds__(256) void stage2_direct(MA A) {
 constexpr int MT=BM/16,NT=BN/64;
 __shared__ union {float out[BM*BN];uint32_t flag;} sh;
 unsigned l=threadIdx.x&63,wave=threadIdx.x>>6,lm=l&15,g=l>>4;
 unsigned mb=blockIdx.y*BM,nb=blockIdx.x*BN;
 f4 acc[MT][NT];
#pragma unroll
 for(int m=0;m<MT;++m)
#pragma unroll
 for(int n=0;n<NT;++n)acc[m][n]=f4{0,0,0,0};
 unsigned begin=blockIdx.z*A.cpb,end=min(begin+A.cpb,A.Kin/BK);
 for(unsigned kt=begin;kt<end;++kt) {
#pragma unroll
  for(int kk=0;kk<BK/16;++kk) {
   unsigned kb=kt*(BK/16)+kk;
   h4 bv[NT];
#pragma unroll
   for(int n=0;n<NT;++n){
    unsigned col=nb+(wave*NT+n)*16+lm;
    const uint32_t* tile=A.packed+(size_t(kb)*(A.N/16)+col/16)*(8*K);
    unsigned O=(g&1)*16+(g>>1)*2+((lm>>3)&1)*4;
    int bit=int(((lm&7)*32+O+1)*K)-16;
    if constexpr(K==4)bv[n]=direct_k4<CB>(tile,lm,g);
    else {
     h2 b0=decode_pair<CB,0>(direct_u<K,CB>(tile,bit),direct_u<K,CB>(tile,bit+K));
     h2 b1=decode_pair<CB,0>(direct_u<K,CB>(tile,bit+8*K),direct_u<K,CB>(tile,bit+9*K));
     bv[n]=h4{b0[0],b0[1],b1[0],b1[1]};
    }
   }
#pragma unroll
   for(int m=0;m<MT;++m){
    unsigned mr=mb+m*16+lm;
    h4 av=mr<A.M?*reinterpret_cast<const h4*>(A.xs+(size_t(kb)*A.M+mr)*16+g*4):h4{0,0,0,0};
#pragma unroll
    for(int n=0;n<NT;++n)acc[m][n]=__builtin_amdgcn_mfma_f32_16x16x16f16(av,bv[n],acc[m][n],0,0,0);
   }
  }
 }
#pragma unroll
 for(int m=0;m<MT;++m)
#pragma unroll
 for(int n=0;n<NT;++n)
#pragma unroll
 for(int j=0;j<4;++j){
  unsigned mr=mb+m*16+g*4+j,col=nb+(wave*NT+n)*16+lm;
  if(mr<A.M){float v=acc[m][n][j];
   if(A.fuse&&A.nsplit==1&&BN==128)sh.out[(mr-mb)*BN+col-nb]=v;
   else A.ws[(size_t(blockIdx.z)*A.M+mr)*A.N+col]=v;
  }
 }
 if(!A.fuse||BN!=128)return;
 __syncthreads();
 if(A.nsplit>1){
  __threadfence();
  if(threadIdx.x==0)sh.flag=__hip_atomic_fetch_add(A.cnt+blockIdx.y*gridDim.x+blockIdx.x,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT)==A.nsplit-1;
  __syncthreads();if(!sh.flag)return;__threadfence();
 }
 for(unsigned r=wave;r<BM&&mb+r<A.M;r+=4){float v0=0,v1=0;
  if(A.nsplit==1){v0=sh.out[r*128+l];v1=sh.out[r*128+l+64];}
  else for(unsigned k=0;k<A.nsplit;++k){const float* p=A.ws+(size_t(k)*A.M+mb+r)*A.N+nb+l;
   v0+=__hip_atomic_load(p,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);v1+=__hip_atomic_load(p+64,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);}
  epilogue<0>(v0,v1,mb+r,blockIdx.x,l,nullptr,0,A.svh,A.y,A.N);
 }
 if(threadIdx.x==0&&A.nsplit>1)A.cnt[(blockIdx.y*gridDim.x+blockIdx.x)*32]=0;
}
// Independent, scalar, canonical bit-window decoder for the full FP64 BLAS oracle.
__global__ void oracle_decode(const uint32_t* pk,float* w,unsigned N,unsigned Kin,unsigned K,int cb) {
 size_t ix=size_t(blockIdx.x)*256+threadIdx.x;
 if(ix>=size_t(N)*Kin)return;
 unsigned r=ix/N,c=ix%N, rr=r%16,cc=c%16, nhw=16*K;
 const uint32_t* tile=pk+(size_t(r/16)*(N/16)+c/16)*(nhw/2);
 unsigned el=((cc%8)*4+(rr%8)/2)*8+(rr%2)+(rr/8)*2+(cc/8)*4;
 unsigned pos=(((el+1)*nhw/16)+16*nhw-16)%(16*nhw), w0=pos/32;
 uint64_t bits=(uint64_t(tile[w0])<<32)|tile[(w0+1)%(nhw/2)];
 uint16_t st=(bits>>(48-(pos&31)))&65535;
 uint32_t u=uint32_t(st)*(cb==CB_MCG?0xcbac1fedu:0x83dcd12du);
 _Float16 val;
 if(cb==CB_MCG){u=(u&0x8fff8fff)^0x3b603b60; val=_Float16(__builtin_bit_cast(_Float16,uint16_t(u))+__builtin_bit_cast(_Float16,uint16_t(u>>16)));}
 else {uint16_t b=0x6400+(u&255)+((u>>8)&255)+((u>>16)&255)+(u>>24);val=_Float16(fmaf(float(__builtin_bit_cast(_Float16,b)),MUL1_C1,MUL1_C2));}
 w[ix]=float(val);
}
__global__ void oracle_to_double(const float* x,double* d,size_t n){size_t i=size_t(blockIdx.x)*256+threadIdx.x;if(i<n)d[i]=double(x[i]);}
__global__ void to_half(const float* x,uint16_t* h,size_t n) {
 size_t i=size_t(blockIdx.x)*256+threadIdx.x;
 if(i<n) h[i]=__builtin_bit_cast(uint16_t,_Float16(x[i]));
}

#define BKBLAS(x) do { auto e=(x);if(e!=HIPBLAS_STATUS_SUCCESS){fprintf(stderr,"hipBLAS error %d at %d\n",int(e),__LINE__);exit(11);} }while(0)
static hipStream_t stream;
static hipblasHandle_t blas;
static uint4* flushbuf; static uint32_t* sink;
constexpr size_t FLUSH_BYTES=256ull<<20;
constexpr unsigned MAXM=32, MAXS=32;
const unsigned Ms[]={8,16,32};
struct Problem {
 std::string name; unsigned N,Kin,K; int cb;
 std::vector<uint32_t> pk; std::vector<float> suh,svh,x; std::vector<double> ref,fixture_ref;
 uint32_t *dp=nullptr,*xs=nullptr; uint16_t *hw=nullptr,*hx=nullptr;
 float *su=nullptr,*sv=nullptr,*dx=nullptr,*dy=nullptr,*ws=nullptr,*sum=nullptr,*fw=nullptr,*rx=nullptr,*ry=nullptr;
 unsigned* cnt=nullptr;
 size_t bytes()const{return pk.size()*4;}
 void upload(bool reference) {
#define ALLOC(p,n) HK(hipMalloc(&p,(n)))
  ALLOC(dp,bytes());ALLOC(xs,size_t(MAXM)*Kin*2);ALLOC(su,Kin*4);ALLOC(sv,N*4);
  ALLOC(dx,size_t(MAXM)*Kin*4);ALLOC(dy,size_t(MAXM)*N*4);
  ALLOC(ws,size_t(MAXS)*MAXM*N*4);ALLOC(sum,size_t(MAXM)*(Kin/128)*4);
  ALLOC(cnt,size_t(MAXM/16)*(N/128)*32*4);
  HK(hipMemset(cnt,0,size_t(MAXM/16)*(N/128)*32*4));
  HK(hipMemcpy(dp,pk.data(),bytes(),hipMemcpyHostToDevice));
  HK(hipMemcpy(su,suh.data(),Kin*4,hipMemcpyHostToDevice));HK(hipMemcpy(sv,svh.data(),N*4,hipMemcpyHostToDevice));
  HK(hipMemcpy(dx,x.data(),x.size()*4,hipMemcpyHostToDevice));
  if(reference){ALLOC(fw,size_t(N)*Kin*4);ALLOC(rx,size_t(MAXM)*Kin*4);ALLOC(ry,size_t(MAXM)*N*4);}
#undef ALLOC
 }
 void release(){for(void* p:{(void*)dp,(void*)xs,(void*)su,(void*)sv,(void*)dx,(void*)dy,(void*)ws,(void*)sum,(void*)cnt,(void*)fw,(void*)rx,(void*)ry,(void*)hw,(void*)hx})if(p)HK(hipFree(p));}
};
static void cpu_fwht(double* a) {
 for(unsigned h=1;h<128;h*=2)for(unsigned b=0;b<128;b+=2*h)for(unsigned j=0;j<h;++j){double u=a[b+j],v=a[b+j+h];a[b+j]=u+v;a[b+j+h]=u-v;}
 for(unsigned j=0;j<128;++j)a[j]/=sqrt(128.0);
}
static void reference(Problem& P) {
 // Full-output oracle: host FP64 transforms and DGEMM, independent scalar native decode.
 std::vector<float> xh(P.x.size());std::vector<double> xhd(P.x.size());
 for(unsigned m=0;m<MAXM;++m)for(unsigned b=0;b<P.Kin;b+=128){
  double a[128];for(unsigned j=0;j<128;++j)a[j]=double(P.x[size_t(m)*P.Kin+b+j])*P.suh[b+j];
  cpu_fwht(a);for(unsigned j=0;j<128;++j){xh[size_t(m)*P.Kin+b+j]=float(a[j]);xhd[size_t(m)*P.Kin+b+j]=a[j];}
 }
 HK(hipMemcpy(P.rx,xh.data(),xh.size()*4,hipMemcpyHostToDevice));
 hipLaunchKernelGGL(oracle_decode,dim3((size_t(P.N)*P.Kin+255)/256),dim3(256),0,stream,P.dp,P.fw,P.N,P.Kin,P.K,P.cb);
 double *dw=nullptr,*dxh=nullptr,*dyr=nullptr;
 HK(hipMalloc(&dw,size_t(P.N)*P.Kin*8));HK(hipMalloc(&dxh,xhd.size()*8));HK(hipMalloc(&dyr,size_t(MAXM)*P.N*8));
 hipLaunchKernelGGL(oracle_to_double,dim3((size_t(P.N)*P.Kin+255)/256),dim3(256),0,stream,P.fw,dw,size_t(P.N)*P.Kin);
 HK(hipMemcpyAsync(dxh,xhd.data(),xhd.size()*8,hipMemcpyHostToDevice,stream));
 double one=1,zero=0;
 BKBLAS(hipblasDgemm(blas,HIPBLAS_OP_N,HIPBLAS_OP_N,P.N,MAXM,P.Kin,&one,dw,P.N,dxh,P.Kin,&zero,dyr,P.N));
 HK(hipGetLastError());HK(hipStreamSynchronize(stream));
 std::vector<double> y(size_t(MAXM)*P.N);HK(hipMemcpy(y.data(),dyr,y.size()*8,hipMemcpyDeviceToHost));
 HK(hipFree(dw));HK(hipFree(dxh));HK(hipFree(dyr));
 P.ref.resize(y.size());
 for(unsigned m=0;m<MAXM;++m)for(unsigned b=0;b<P.N;b+=128){
  double a[128];for(unsigned j=0;j<128;++j)a[j]=y[size_t(m)*P.N+b+j];cpu_fwht(a);
  for(unsigned j=0;j<128;++j)P.ref[size_t(m)*P.N+b+j]=a[j]*P.svh[b+j];
 }
 // Verify independent GPU decoder and BLAS oracle against exact host FP64 dot products.
 unsigned hm=P.name=="synthetic"?2:3;
 std::vector<float> hx(P.x.begin(),P.x.begin()+size_t(hm)*P.Kin);std::vector<double> exact;
 host_ref(P.pk,P.suh,P.svh,hx,hm,P.N,P.Kin,P.K,P.cb,0,1,exact);
 double se=0,sr=0;
 for(unsigned m=0;m<hm;++m)for(unsigned c=0;c<128;++c){size_t i=size_t(m)*P.N+c;double d=P.ref[i]-exact[i];se+=d*d;sr+=exact[i]*exact[i];}
 double rr=sqrt(se/sr);if(!(rr<1e-11)){fprintf(stderr,"INDEPENDENT ORACLE FAIL %.3g\n",rr);exit(12);}
 fprintf(stderr,"oracle %-13s N=%u Kin=%u K=%u cb=%d full 512 rows; FP64 cross-check %.3g\n",P.name.c_str(),P.N,P.Kin,P.K,P.cb,rr);
}
template<int K,int CB,int BM,int BN,int BK,bool FUSED=true>
__global__ __launch_bounds__(256) void stage123_mfma(MA A) {
 constexpr int MW=BM>=64?4:BM/16, MT=BM/(16*MW), NW=4/MW, NT=BN/16/NW, WORDS=BK*BN;
 static_assert(BM==16||BM==32||BM==64||BM==128);
 __shared__ union { uint32_t w[WORDS]; float out[(FUSED&&BN==128)?BM*BN:1]; } sh;
 __shared__ uint16_t local_x[BM*128];
 unsigned l=threadIdx.x&63, wave=threadIdx.x>>6, lm=l&15, g=l>>4;
 unsigned mb=blockIdx.y*BM, nb=blockIdx.x*BN;
 unsigned ms=mb+(wave%MW)*16*MT, nc=(wave/MW)*NT*16;
 f4 acc[MT][NT];
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) acc[mt][n]=f4{0,0,0,0};
 unsigned begin=blockIdx.z*A.cpb, end=min(begin+A.cpb,A.Kin/BK);
 load_tile<K,CB,BN,BK>(A,sh.w,begin*(BK/16));
 __syncthreads();
 for(unsigned kt=begin;kt<end;++kt) {
  if((kt&((128/BK)-1))==0){
   for(unsigned r=wave;r<BM;r+=4){unsigned mr=mb+r,i=kt*BK+l;float a=0,b=0;
    if(mr<A.M){a=A.x[size_t(mr)*A.Kin+i]*A.su[i];b=A.x[size_t(mr)*A.Kin+i+64]*A.su[i+64];}
    fwht128(a,b,l);
    local_x[(size_t(l/16)*BM+r)*16+l%16]=__builtin_bit_cast(uint16_t,_Float16(a*(HNORM*256.f)));
    local_x[(size_t((l+64)/16)*BM+r)*16+l%16]=__builtin_bit_cast(uint16_t,_Float16(b*(HNORM*256.f)));
   }
   __syncthreads();
  }
  unsigned buf=(kt-begin)&1u;
  if(kt+1<end) load_tile<K,CB,BN,BK>(A,sh.w+(1-buf)*(BK/2*BN),(kt+1)*(BK/16));
#pragma unroll
  for(int kk=0;kk<BK/16;++kk) {
   h4 av[MT];
#pragma unroll
   for(int mt=0;mt<MT;++mt){unsigned m=ms+mt*16+lm;
    av[mt]=m<A.M?*reinterpret_cast<const h4*>(local_x+(size_t((kt%(128/BK))*(BK/16)+kk)*BM+m-mb)*16+g*4):h4{0,0,0,0};}
#pragma unroll
   for(int n=0;n<NT;++n) {
    unsigned col=nc+n*16+lm;
    unsigned ix=buf*(BK/2*BN)+(kk*8+g*2)*BN+(((col&7)+(col/16)*8+(col&8)*(BN/16))^(g*8));
    h2 b0=__builtin_bit_cast(h2,sh.w[ix]), b1=__builtin_bit_cast(h2,sh.w[ix+BN]);
    h4 bv={b0[0],b0[1],b1[0],b1[1]};
#pragma unroll
    for(int mt=0;mt<MT;++mt)acc[mt][n]=__builtin_amdgcn_mfma_f32_16x16x16f16(av[mt],bv,acc[mt][n],0,0,0);
   }
  }
  __syncthreads();
 }
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) {
#pragma unroll
  for(int j=0;j<4;++j) {
   unsigned m=ms+mt*16+g*4+j, col=nb+nc+n*16+lm;
   if(m<A.M) {
    // Stage 3 undoes the exact power-of-two activation scale.
    float v=acc[mt][n][j];
    if(FUSED && A.fuse && A.nsplit==1 && BN==128) sh.out[(m-mb)*BN+col-nb]=v;
    else A.ws[(size_t(blockIdx.z)*A.M+m)*A.N+col]=v;
   }
  }
 }
 if(!FUSED || !A.fuse || BN!=128) return;
 __syncthreads();
 if(A.nsplit>1) {
  __threadfence();
  if(threadIdx.x==0) {
   unsigned ix=blockIdx.y*gridDim.x+blockIdx.x;
   sh.w[0]=__hip_atomic_fetch_add(A.cnt+ix*32,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT)==A.nsplit-1;
  }
  __syncthreads();
  if(!sh.w[0]) return;
  __threadfence();
 }
 for(unsigned r=wave;r<BM && mb+r<A.M;r+=4) {
  float v0=0,v1=0;
  if(A.nsplit==1) { v0=sh.out[r*128+l];v1=sh.out[r*128+l+64]; }
  else for(unsigned k=0;k<A.nsplit;++k) {
   const float* p=A.ws+(size_t(k)*A.M+mb+r)*A.N+nb+l;
   v0+=__hip_atomic_load(p,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
   v1+=__hip_atomic_load(p+64,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
  }
  epilogue<0>(v0,v1,mb+r,blockIdx.x,l,nullptr,0,A.svh,A.y,A.N);
 }
 if(threadIdx.x==0 && A.nsplit>1) A.cnt[(blockIdx.y*gridDim.x+blockIdx.x)*32]=0;
}

static Problem load_problem(int ci,int si,bool fixture){
 const unsigned shapes[][2]={{2048,2048},{5120,5120},{17408,5120},{5120,17408}};
 Problem P;P.cb=ci==2?CB_MCG:CB_MUL1;P.K=ci==1?3:4;
 if(fixture){P.name=ci==0?"real-mul1-k4":ci==1?"real-mul1-k3":"real-mcg-k4";P.N=P.Kin=128;
  std::string dir="/mnt/raid0/llm/epyc-inference-research/scripts/kernel_rnd/exl3/fixtures/"+P.name+"/";
  auto raw=slurp(dir+"trellis.bin");P.pk.resize(raw.size()/4);memcpy(P.pk.data(),raw.data(),raw.size());
  P.suh=f16file(dir+"suh.bin");P.svh=f16file(dir+"svh.bin");
  auto rawj=slurp(dir+"fixture.json");std::string txt(rawj.begin(),rawj.end());
  auto a=json_matrix(txt,"activations"),r=json_matrix(txt,"operator_outputs");
  P.x.resize(size_t(MAXM)*P.Kin);
  for(unsigned m=0;m<MAXM;++m)for(unsigned i=0;i<P.Kin;++i)P.x[size_t(m)*P.Kin+i]=float(a[m%a.size()][i]);
  for(auto& row:r)for(double v:row)P.fixture_ref.push_back(v);
 }else{P.name="synthetic";P.N=shapes[si][0];P.Kin=shapes[si][1];uint64_t seed=P.N*131+P.Kin+P.K*7+P.cb;
  P.pk.resize(size_t(P.N)*P.Kin*P.K/32);for(size_t i=0;i<P.pk.size();++i)P.pk[i]=hsh(i*0x9e3779b97f4a7c15ULL+seed);
  P.suh.resize(P.Kin);P.svh.resize(P.N);P.x.resize(size_t(MAXM)*P.Kin);
  for(unsigned i=0;i<P.Kin;++i)P.suh[i]=((hsh(i+seed*7)&1)?1.f:-1.f)*(0.5f+0.25f*float(hsh(i^seed)%4));
  for(unsigned i=0;i<P.N;++i)P.svh[i]=((hsh(i+seed*13)&1)?1.f:-1.f)*(0.5f+0.25f*float(hsh((i^seed)+99)%4));
  for(size_t i=0;i<P.x.size();++i)P.x[i]=float(int(hsh(i*77+seed)%2001)-1000)/1000.f;
 }
 return P;
}
static const char* cbname(int cb){return cb==CB_MCG?"mcg":"mul1";}
static std::string num(double v){char b[64];if(!std::isfinite(v))return "null";snprintf(b,64,"%.9g",v);return b;}
static std::string n(double v){return num(v);}
static std::string errjson(Err e){return "{\"rel_rms\":"+n(e.rel_rms)+",\"max_abs\":"+n(e.max_abs)+",\"pass\":"+(e.rel_rms<=1.5e-3&&std::isfinite(e.max_abs)?"true":"false")+"}";}

template<int K,int CB,int BN,int BK,int WG>
__device__ __forceinline__ void load_tile_flex(MA A, uint32_t* dst, unsigned kb0) {
 unsigned l=threadIdx.x&63, p=l&7, tile=l>>3;
 for(unsigned wave=threadIdx.x>>6;wave<BK/16;wave+=WG){
 if(wave<BK/16 && l<BN/2 && kb0+wave<A.Kin/16) {
  const uint32_t* ptr=A.packed+(size_t(kb0+wave)*(A.N/16)+blockIdx.x*(BN/16)+tile)*(8*K)+p*K;
  uint32_t wd[K];
#pragma unroll
  for(int j=0;j<K;++j) wd[j]=__builtin_nontemporal_load(ptr+j);
  uint32_t S[K+1];
  S[0]=__shfl(wd[K-1], (l&~7u)|((p-1)&7));
#pragma unroll
  for(int j=0;j<K;++j) S[j+1]=wd[j];
  decode_lds<K,CB,BN>(S,dst+wave*8*BN,tile*16+p,code_lo<CB>(),code_hi<CB>());
 }
}
}
template<int K,int CB,int BM,int BN,int BK,int WG,bool FUSED=true>
__global__ __launch_bounds__(WG*64) void stage2_flex(MA A) {
 constexpr int MW=BM>=64?4:BM/16, MT=BM/(16*MW), NW=WG/MW, NT=BN/16/NW, WORDS=BK*BN;
 static_assert(BM==16||BM==32||BM==64||BM==128);
 __shared__ union { uint32_t w[WORDS]; float out[(FUSED&&BN==128)?BM*BN:1]; } sh;
 unsigned l=threadIdx.x&63, wave=threadIdx.x>>6, lm=l&15, g=l>>4;
 unsigned mb=blockIdx.y*BM, nb=blockIdx.x*BN;
 unsigned ms=mb+(wave%MW)*16*MT, nc=(wave/MW)*NT*16;
 f4 acc[MT][NT];
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) acc[mt][n]=f4{0,0,0,0};
 unsigned begin=blockIdx.z*A.cpb, end=min(begin+A.cpb,A.Kin/BK);
 load_tile_flex<K,CB,BN,BK,WG>(A,sh.w,begin*(BK/16));
 __syncthreads();
 for(unsigned kt=begin;kt<end;++kt) {
  unsigned buf=(kt-begin)&1u;
  if(kt+1<end) load_tile_flex<K,CB,BN,BK,WG>(A,sh.w+(1-buf)*(BK/2*BN),(kt+1)*(BK/16));
#pragma unroll
  for(int kk=0;kk<BK/16;++kk) {
   h4 av[MT];
#pragma unroll
   for(int mt=0;mt<MT;++mt){unsigned m=ms+mt*16+lm;
    av[mt]=m<A.M?*reinterpret_cast<const h4*>(A.xs+(size_t(kt*(BK/16)+kk)*A.M+m)*16+g*4):h4{0,0,0,0};}
#pragma unroll
   for(int n=0;n<NT;++n) {
    unsigned col=nc+n*16+lm;
    unsigned ix=buf*(BK/2*BN)+(kk*8+g*2)*BN+(((col&7)+(col/16)*8+(col&8)*(BN/16))^(g*8));
    h2 b0=__builtin_bit_cast(h2,sh.w[ix]), b1=__builtin_bit_cast(h2,sh.w[ix+BN]);
    h4 bv={b0[0],b0[1],b1[0],b1[1]};
#pragma unroll
    for(int mt=0;mt<MT;++mt)acc[mt][n]=__builtin_amdgcn_mfma_f32_16x16x16f16(av[mt],bv,acc[mt][n],0,0,0);
   }
  }
  __syncthreads();
 }
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) {
#pragma unroll
  for(int j=0;j<4;++j) {
   unsigned m=ms+mt*16+g*4+j, col=nb+nc+n*16+lm;
   if(m<A.M) {
    // Stage 3 undoes the exact power-of-two activation scale.
    float v=acc[mt][n][j];
    if(FUSED && A.fuse && A.nsplit==1 && BN==128) sh.out[(m-mb)*BN+col-nb]=v;
    else A.ws[(size_t(blockIdx.z)*A.M+m)*A.N+col]=v;
   }
  }
 }
 if(!FUSED || !A.fuse || BN!=128) return;
 __syncthreads();
 if(A.nsplit>1) {
  __threadfence();
  if(threadIdx.x==0) {
   unsigned ix=blockIdx.y*gridDim.x+blockIdx.x;
   sh.w[0]=__hip_atomic_fetch_add(A.cnt+ix*32,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT)==A.nsplit-1;
  }
  __syncthreads();
  if(!sh.w[0]) return;
  __threadfence();
 }
 for(unsigned r=wave;r<BM && mb+r<A.M;r+=WG) {
  float v0=0,v1=0;
  if(A.nsplit==1) { v0=sh.out[r*128+l];v1=sh.out[r*128+l+64]; }
  else for(unsigned k=0;k<A.nsplit;++k) {
   const float* p=A.ws+(size_t(k)*A.M+mb+r)*A.N+nb+l;
   v0+=__hip_atomic_load(p,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
   v1+=__hip_atomic_load(p+64,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
  }
  epilogue<0>(v0,v1,mb+r,blockIdx.x,l,nullptr,0,A.svh,A.y,A.N);
 }
 if(threadIdx.x==0 && A.nsplit>1) A.cnt[(blockIdx.y*gridDim.x+blockIdx.x)*32]=0;
}

template<int K,int CB,int BM,int BN,int BK,int WG,bool FUSED=true>
__global__ __launch_bounds__(WG*64) void stage2_pair64(MA A) {
 constexpr int MW=BM>=64?4:BM/16, MT=BM/(16*MW), NW=WG/MW, NT=BN/16/NW, WORDS=BK*BN;
 static_assert(BM==16||BM==32||BM==64||BM==128);
 __shared__ union { uint32_t w[WORDS]; float out[(FUSED&&BN==128)?BM*BN:1]; } sh;
 unsigned l=threadIdx.x&63, wave=threadIdx.x>>6, lm=l&15, g=l>>4;
 unsigned mb=blockIdx.y*BM, nb=blockIdx.x*BN;
 unsigned ms=mb+(wave%MW)*16*MT, nc=(wave/MW)*NT*16;
 f4 acc[MT][NT];
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) acc[mt][n]=f4{0,0,0,0};
 unsigned begin=blockIdx.z*A.cpb, end=min(begin+A.cpb,A.Kin/BK);
 load_tile_flex<K,CB,BN,BK,WG>(A,sh.w,begin*(BK/16));
 __syncthreads();
 for(unsigned kt=begin;kt<end;++kt) {
  unsigned buf=(kt-begin)&1u;
  if(kt+1<end) load_tile_flex<K,CB,BN,BK,WG>(A,sh.w+(1-buf)*(BK/2*BN),(kt+1)*(BK/16));
#pragma unroll
  for(int kk=0;kk<BK/16;++kk) {
   h4 av[MT];
#pragma unroll
   for(int mt=0;mt<MT;++mt){unsigned m=ms+mt*16+lm;
    av[mt]=m<A.M?*reinterpret_cast<const h4*>(A.xs+(size_t(kt*(BK/16)+kk)*A.M+m)*16+g*4):h4{0,0,0,0};}
#pragma unroll
   for(int n=0;n<NT;++n) {
    unsigned col=nc+n*16+lm;
    unsigned ix=buf*(BK/2*BN)+(kk*8+g*2)*BN+(((col&7)+(col/16)*8+(col&8)*(BN/16))^(g*8));
    h2 b0=__builtin_bit_cast(h2,sh.w[ix]), b1=__builtin_bit_cast(h2,sh.w[ix+BN]);
    h4 bv={b0[0],b0[1],b1[0],b1[1]};
#pragma unroll
    for(int mt=0;mt<MT;++mt)acc[mt][n]=__builtin_amdgcn_mfma_f32_16x16x16f16(av[mt],bv,acc[mt][n],0,0,0);
   }
  }
  __syncthreads();
 }
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) {
#pragma unroll
  for(int j=0;j<4;++j) {
   unsigned m=ms+mt*16+g*4+j, col=nb+nc+n*16+lm;
   if(m<A.M) {
    // Stage 3 undoes the exact power-of-two activation scale.
    float v=acc[mt][n][j];
    A.ws[(size_t(blockIdx.z)*A.M+m)*A.N+col]=v;
   }
  }
 }
 if(!A.fuse)return;
 __syncthreads();
 {
  __threadfence();
  if(threadIdx.x==0) {
   unsigned ix=blockIdx.y*(gridDim.x/2)+blockIdx.x/2;
   sh.w[0]=__hip_atomic_fetch_add(A.cnt+ix*32,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT)==A.nsplit*2-1;
  }
  __syncthreads();
  if(!sh.w[0]) return;
  __threadfence();
 }
 for(unsigned r=wave;r<BM && mb+r<A.M;r+=WG) {
  float v0=0,v1=0;
  for(unsigned k=0;k<A.nsplit;++k) {
   const float* p=A.ws+(size_t(k)*A.M+mb+r)*A.N+(blockIdx.x/2)*128+l;
   v0+=__hip_atomic_load(p,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
   v1+=__hip_atomic_load(p+64,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
  }
  epilogue<0>(v0,v1,mb+r,blockIdx.x/2,l,nullptr,0,A.svh,A.y,A.N);
 }
 if(threadIdx.x==0)A.cnt[(blockIdx.y*(gridDim.x/2)+blockIdx.x/2)*32]=0;
}

template <int K, int CB, int M, int MODE, int O = 0>
__device__ __forceinline__ void local_kblock(const uint32_t* S, const uint32_t* xk, float (&acc)[M][2], uint32_t cl_s, uint32_t ch_v) {
    if constexpr (O < 32) {
        constexpr int sel = (O >> 2) & 1, t = (O >> 3) + 4 * ((O >> 1) & 1);
        h2 w = decode_pair<CB, MODE>(umul_state<K, O>(S, cl_s, ch_v), umul_state<K, O + 1>(S, cl_s, ch_v));
#pragma unroll
        for (int m = 0; m < M; ++m)
            acc[m][sel] = __builtin_amdgcn_fdot2(w, __builtin_bit_cast(h2, xk[m * 8 + t]), acc[m][sel], false);
        local_kblock<K, CB, M, MODE, O + 2>(S, xk, acc, cl_s, ch_v);
    }
}


// Scheduling windows bound decoded-weight live ranges while each pair still serves every M row.
template<int K,int CB,int M,int SB,int O=0>
__device__ __forceinline__ void local_kblock_tuned(const uint32_t* S,const uint32_t* xk,float (&acc)[M][2],uint32_t cl,uint32_t ch){
 if constexpr(O<32){constexpr int sel=(O>>2)&1,t=(O>>3)+4*((O>>1)&1);
  h2 w=decode_pair<CB,0>(umul_state<K,O>(S,cl,ch),umul_state<K,O+1>(S,cl,ch));
#pragma unroll
  for(int m=0;m<M;++m)acc[m][sel]=__builtin_amdgcn_fdot2(w,__builtin_bit_cast(h2,xk[m*8+t]),acc[m][sel],false);
  if constexpr((O+2)%SB==0)__builtin_amdgcn_sched_barrier(0);
  local_kblock_tuned<K,CB,M,SB,O+2>(S,xk,acc,cl,ch);
 }
}
// ------------------------------------------------------------------------------------------
// Stage 1: x_hat~ = binary16(256*H128(x*suh)); the output epilogue divides by 256. Stored as xs[(kb*M + m)*8 + t] = half2(x_hat[16kb+2t], x_hat[16kb+2t+1]);
//          xsum[m*(Kin/128) + blk] = sum of the 128 binary16 values (fixed shuffle order). grid (Kin/128, M).
// ------------------------------------------------------------------------------------------
template <int K, int CB, int M, int NW, bool PRELOAD, int SB=0>
__global__ __launch_bounds__(NW*64) void stage123_reg(S2Args A) {
    constexpr bool REPACK=false; constexpr int MODE=0;
    extern __shared__ uint32_t storage[];
    auto& red=*reinterpret_cast<float (*)[NW][M][2][64]>(storage);
    unsigned& last_sh = *reinterpret_cast<unsigned*>(&red[0][0][0][0]); // reused after the partial stores
    const unsigned lane = threadIdx.x & 63u;
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const unsigned og = blockIdx.x, split = blockIdx.y;
    const unsigned t = lane >> 3, p = lane & 7u;
    const unsigned src = ((lane & ~7u) | ((lane - 1u) & 7u)) << 2; // ds_bpermute byte address of lane-1 (circular in tile)
    const unsigned chunks_total = A.Kin / 64u, ntile = A.N / 16u;
    const uint32_t cl_s = __builtin_amdgcn_readfirstlane(code_lo<CB>()), ch_v = code_hi<CB>();
    const uint32_t* cx=storage;
    float acc[M][2];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m][0] = acc[m][1] = 0.f;
    const unsigned c_begin = split * A.cpb, c_end = min(c_begin + A.cpb, chunks_total);
    uint16_t* hx=reinterpret_cast<uint16_t*>(storage);
    unsigned blocks=(c_end-c_begin)/2;
    for(unsigned job=wave;job<blocks*M;job+=NW){unsigned m=job/blocks,i=(job%blocks)*128+lane,gi=c_begin*64+i;
     float a=A.x[size_t(m)*A.Kin+gi]*A.su[gi],b=A.x[size_t(m)*A.Kin+gi+64]*A.su[gi+64];fwht128(a,b,lane);
     hx[(size_t(i/16)*M+m)*16+i%16]=__builtin_bit_cast(uint16_t,_Float16(a*(HNORM*256.f)));
     hx[(size_t((i+64)/16)*M+m)*16+i%16]=__builtin_bit_cast(uint16_t,_Float16(b*(HNORM*256.f)));
    }__syncthreads();
    for (unsigned c = c_begin + wave; c < c_end; c += NW) {
        uint32_t wd[U][K];
        if constexpr (PRELOAD && REPACK) {
            const u32x4* base = reinterpret_cast<const u32x4*>(A.packed + (size_t(og) * chunks_total + c) * (64u * U * K));
            uint32_t flat[U * K];
#pragma unroll
            for (int i = 0; i < K; ++i) {
                u32x4 v = __builtin_nontemporal_load(base + i * 64 + lane);
                flat[4 * i] = v.x; flat[4 * i + 1] = v.y; flat[4 * i + 2] = v.z; flat[4 * i + 3] = v.w;
            }
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int j = 0; j < K; ++j) wd[u][j] = flat[u * K + j];
        } else if constexpr(PRELOAD) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const uint32_t* tp = A.packed + (size_t(c * U + u) * ntile + og * 8u + t) * (8u * K) + p * K;
                if constexpr (K == 4) {
                    u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(tp));
                    wd[u][0] = v.x; wd[u][1] = v.y; wd[u][2] = v.z; wd[u][3] = v.w;
                } else {
#pragma unroll
                    for (int j = 0; j < K; ++j) wd[u][j] = __builtin_nontemporal_load(tp + j);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if constexpr(!PRELOAD) {
                const uint32_t* tp=A.packed+(size_t(c*U+u)*ntile+og*8u+t)*(8u*K)+p*K;
#pragma unroll
                for(int j=0;j<K;++j)wd[u][j]=__builtin_nontemporal_load(tp+j);
            }
            uint32_t S[K + 1];
            S[0] = (uint32_t)__builtin_amdgcn_ds_bpermute((int)src, (int)wd[u][K - 1]);
#pragma unroll
            for (int j = 0; j < K; ++j) S[j + 1] = wd[u][j];
            local_kblock<K,CB,M,MODE>(S,cx+size_t((c-c_begin)*U+u)*M*8u,acc,cl_s,ch_v);
            // Bound SGPR live ranges (M*8 x_hat SGPRs per k-block) so the next k-block's s_loads are not hoisted.
            if constexpr (M >= 3) __builtin_amdgcn_sched_barrier(0);
        }
    }
__syncthreads();
#pragma unroll
    for (int m = 0; m < M; ++m) { red[wave][m][0][lane] = acc[m][0]; red[wave][m][1][lane] = acc[m][1]; }
    __syncthreads();
    const unsigned N = A.N, nb = A.Kin / 128u;
    if (A.fuse && A.nsplit == 1) {
        // single split: finish directly from LDS (wave w handles row m = w)
        for (unsigned m = wave; m < unsigned(M); m += NW) {
            // lane l -> column l (l<64) and l+64; LDS index: col cc -> l8 = (cc>>4)*8 + (cc&7), sel = (cc>>3)&1
            float v[2];
            for (int q = 0; q < 2; ++q) {
                unsigned cc = lane + 64u * q, l8 = (cc >> 4) * 8u + (cc & 7u), sel = (cc >> 3) & 1u;
                v[q]=0;
#pragma unroll
                for(int w=0;w<NW;++w)v[q]+=red[w][m][sel][l8];
            }
            epilogue<MODE>(v[0], v[1], m, og, lane, A.xsum, nb, A.svh, A.y, N);
        }
        return;
    }
    for (unsigned e = threadIdx.x; e < unsigned(M) * 128u; e += NW*64) {
        unsigned m = e >> 7, sel = (e >> 6) & 1u, l = e & 63u;
        float s=0;
#pragma unroll
        for(int w=0;w<NW;++w)s+=red[w][m][sel][l];
        unsigned col = og * 128u + (l >> 3) * 16u + (l & 7u) + 8u * sel;
        A.ws[(size_t(split) * M + m) * N + col] = s;
    }
    if (!A.fuse) return;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned prev = __hip_atomic_fetch_add(A.cnt + og*32, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        last_sh = prev == A.nsplit - 1u;
    }
    __syncthreads();
    if (!last_sh) return;
    __threadfence();
    for (unsigned m = wave; m < unsigned(M); m += NW) {
        unsigned c0 = og * 128u + lane;
        float v0 = 0.f, v1 = 0.f;
        for (unsigned s = 0; s < A.nsplit; ++s) { // fixed order -> deterministic
            const float* r = A.ws + (size_t(s) * M + m) * N;
            v0 += __hip_atomic_load(r + c0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            v1 += __hip_atomic_load(r + c0 + 64u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        epilogue<MODE>(v0, v1, m, og, lane, A.xsum, nb, A.svh, A.y, N);
    }
    if (threadIdx.x == 0) A.cnt[og*32] = 0u; // re-arm for the next launch (kernel boundary orders it)
}

template<int K,int CB,int BM,int BN,int BK,bool FUSED=true>
__global__ __launch_bounds__(256) void stage2_coop(MA A) {
 constexpr int MW=BM>=64?4:BM/16, MT=BM/(16*MW), NW=4/MW, NT=BN/16/NW, WORDS=BK*BN;
 static_assert(BM==16||BM==32||BM==64||BM==128);
 __shared__ union { uint32_t w[WORDS]; float out[(FUSED&&BN==128)?BM*BN:1]; } sh;
 unsigned l=threadIdx.x&63, wave=threadIdx.x>>6, lm=l&15, g=l>>4;
 unsigned mb=blockIdx.y*BM, nb=blockIdx.x*BN;
 unsigned ms=mb+(wave%MW)*16*MT, nc=(wave/MW)*NT*16;
 f4 acc[MT][NT];
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) acc[mt][n]=f4{0,0,0,0};
 unsigned begin=blockIdx.z*A.cpb, end=min(begin+A.cpb,A.Kin/BK);
 load_tile_coop<K,CB,BN,BK>(A,sh.w,begin*(BK/16));
 __syncthreads();
 for(unsigned kt=begin;kt<end;++kt) {
  unsigned buf=(kt-begin)&1u;
  if(kt+1<end) load_tile_coop<K,CB,BN,BK>(A,sh.w+(1-buf)*(BK/2*BN),(kt+1)*(BK/16));
#pragma unroll
  for(int kk=0;kk<BK/16;++kk) {
   h4 av[MT];
#pragma unroll
   for(int mt=0;mt<MT;++mt){unsigned m=ms+mt*16+lm;
    av[mt]=m<A.M?*reinterpret_cast<const h4*>(A.xs+(size_t(kt*(BK/16)+kk)*A.M+m)*16+g*4):h4{0,0,0,0};}
#pragma unroll
   for(int n=0;n<NT;++n) {
    unsigned col=nc+n*16+lm;
    unsigned ix=buf*(BK/2*BN)+(kk*8+g*2)*BN+(((col&7)+(col/16)*8+(col&8)*(BN/16))^(g*8));
    h2 b0=__builtin_bit_cast(h2,sh.w[ix]), b1=__builtin_bit_cast(h2,sh.w[ix+BN]);
    h4 bv={b0[0],b0[1],b1[0],b1[1]};
#pragma unroll
    for(int mt=0;mt<MT;++mt)acc[mt][n]=__builtin_amdgcn_mfma_f32_16x16x16f16(av[mt],bv,acc[mt][n],0,0,0);
   }
  }
  __syncthreads();
 }
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) {
#pragma unroll
  for(int j=0;j<4;++j) {
   unsigned m=ms+mt*16+g*4+j, col=nb+nc+n*16+lm;
   if(m<A.M) {
    // Stage 3 undoes the exact power-of-two activation scale.
    float v=acc[mt][n][j];
    if(FUSED && A.fuse && A.nsplit==1 && BN==128) sh.out[(m-mb)*BN+col-nb]=v;
    else A.ws[(size_t(blockIdx.z)*A.M+m)*A.N+col]=v;
   }
  }
 }
 if(!FUSED || !A.fuse || BN!=128) return;
 __syncthreads();
 if(A.nsplit>1) {
  __threadfence();
  if(threadIdx.x==0) {
   unsigned ix=blockIdx.y*gridDim.x+blockIdx.x;
   sh.w[0]=__hip_atomic_fetch_add(A.cnt+ix*32,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT)==A.nsplit-1;
  }
  __syncthreads();
  if(!sh.w[0]) return;
  __threadfence();
 }
 for(unsigned r=wave;r<BM && mb+r<A.M;r+=4) {
  float v0=0,v1=0;
  if(A.nsplit==1) { v0=sh.out[r*128+l];v1=sh.out[r*128+l+64]; }
  else for(unsigned k=0;k<A.nsplit;++k) {
   const float* p=A.ws+(size_t(k)*A.M+mb+r)*A.N+nb+l;
   v0+=__hip_atomic_load(p,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
   v1+=__hip_atomic_load(p+64,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
  }
  epilogue<0>(v0,v1,mb+r,blockIdx.x,l,nullptr,0,A.svh,A.y,A.N);
 }
 if(threadIdx.x==0 && A.nsplit>1) A.cnt[(blockIdx.y*gridDim.x+blockIdx.x)*32]=0;
}

template<int K,int CB>
__device__ __forceinline__ uint32_t shuffle_u(uint32_t encoded,int bit) {
 int wi=bit>>5;if(wi<0)wi+=8*K;int wj=wi+1;if(wj==8*K)wj=0;
 uint32_t a=__shfl(encoded,(wi%K)*16+wi/K),b=__shfl(encoded,(wj%K)*16+wj/K);
 uint32_t st=(bit&31)?__builtin_amdgcn_alignbit(a,b,32-(bit&31)):a;
 return mulc<1>(st,code_lo<CB>(),code_hi<CB>());
}

template<int CB>__device__ __forceinline__ h4 shuffle_k4(uint32_t encoded,unsigned col,unsigned g){
 unsigned wi=((col&7)*4+(g&1)*2+((col&8)?0:-1))&31;
 unsigned wb=(wi+1)&31,wc=(wi+2)&31;
 uint32_t a=__shfl(encoded,(wi&3)*16+(wi>>2)),b=__shfl(encoded,(wb&3)*16+(wb>>2)),c=__shfl(encoded,(wc&3)*16+(wc>>2));
 unsigned off=((col&8)?4:20)+(g>>1)*8;
 uint32_t a0=__builtin_amdgcn_alignbit(a,b,32-off),a1=__builtin_amdgcn_alignbit(b,c,32-off);
 uint32_t b0=off==28?b:__builtin_amdgcn_alignbit(a,b,28-off),b1=off==28?c:__builtin_amdgcn_alignbit(b,c,28-off);
 h2 v0=decode_pair<CB,0>(mulc<1>(a0,code_lo<CB>(),code_hi<CB>()),mulc<1>(b0,code_lo<CB>(),code_hi<CB>()));
 h2 v1=decode_pair<CB,0>(mulc<1>(a1,code_lo<CB>(),code_hi<CB>()),mulc<1>(b1,code_lo<CB>(),code_hi<CB>()));
 return h4{v0[0],v0[1],v1[0],v1[1]};
}
template<int K,int CB,int BM,int BN,int BK>
__global__ __launch_bounds__(256) void stage2_shuffle(MA A) {
 constexpr int MT=BM/16,NT=BN/64;
 __shared__ union {float out[BM*BN];uint32_t flag;} sh;
 unsigned l=threadIdx.x&63,wave=threadIdx.x>>6,lm=l&15,g=l>>4;
 unsigned mb=blockIdx.y*BM,nb=blockIdx.x*BN;
 f4 acc[MT][NT];
#pragma unroll
 for(int m=0;m<MT;++m)
#pragma unroll
 for(int n=0;n<NT;++n)acc[m][n]=f4{0,0,0,0};
 unsigned begin=blockIdx.z*A.cpb,end=min(begin+A.cpb,A.Kin/BK);
 for(unsigned kt=begin;kt<end;++kt) {
#pragma unroll
  for(int kk=0;kk<BK/16;++kk) {
   unsigned kb=kt*(BK/16)+kk;
   h4 bv[NT];
#pragma unroll
   for(int n=0;n<NT;++n){
    unsigned col=nb+(wave*NT+n)*16+lm;
    const uint32_t* tile=A.packed+(size_t(kb)*(A.N/16)+col/16)*(8*K);
    unsigned O=(g&1)*16+(g>>1)*2+((lm>>3)&1)*4;
    int bit=int(((lm&7)*32+O+1)*K)-16;
    uint32_t encoded=__builtin_nontemporal_load(tile+(lm&7)*K+min(g,unsigned(K-1)));
    if constexpr(K==4)bv[n]=shuffle_k4<CB>(encoded,lm,g);
    else {
     h2 b0=decode_pair<CB,0>(shuffle_u<K,CB>(encoded,bit),shuffle_u<K,CB>(encoded,bit+K));
     h2 b1=decode_pair<CB,0>(shuffle_u<K,CB>(encoded,bit+8*K),shuffle_u<K,CB>(encoded,bit+9*K));
     bv[n]=h4{b0[0],b0[1],b1[0],b1[1]};
    }
   }
#pragma unroll
   for(int m=0;m<MT;++m){
    unsigned mr=mb+m*16+lm;
    h4 av=mr<A.M?*reinterpret_cast<const h4*>(A.xs+(size_t(kb)*A.M+mr)*16+g*4):h4{0,0,0,0};
#pragma unroll
    for(int n=0;n<NT;++n)acc[m][n]=__builtin_amdgcn_mfma_f32_16x16x16f16(av,bv[n],acc[m][n],0,0,0);
   }
  }
 }
#pragma unroll
 for(int m=0;m<MT;++m)
#pragma unroll
 for(int n=0;n<NT;++n)
#pragma unroll
 for(int j=0;j<4;++j){
  unsigned mr=mb+m*16+g*4+j,col=nb+(wave*NT+n)*16+lm;
  if(mr<A.M){float v=acc[m][n][j];
   if(A.fuse&&A.nsplit==1&&BN==128)sh.out[(mr-mb)*BN+col-nb]=v;
   else A.ws[(size_t(blockIdx.z)*A.M+mr)*A.N+col]=v;
  }
 }
 if(!A.fuse||BN!=128)return;
 __syncthreads();
 if(A.nsplit>1){
  __threadfence();
  if(threadIdx.x==0)sh.flag=__hip_atomic_fetch_add(A.cnt+(blockIdx.y*gridDim.x+blockIdx.x)*32,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT)==A.nsplit-1;
  __syncthreads();if(!sh.flag)return;__threadfence();
 }
 for(unsigned r=wave;r<BM&&mb+r<A.M;r+=4){float v0=0,v1=0;
  if(A.nsplit==1){v0=sh.out[r*128+l];v1=sh.out[r*128+l+64];}
  else for(unsigned k=0;k<A.nsplit;++k){const float* p=A.ws+(size_t(k)*A.M+mb+r)*A.N+nb+l;
   v0+=__hip_atomic_load(p,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);v1+=__hip_atomic_load(p+64,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);}
  epilogue<0>(v0,v1,mb+r,blockIdx.x,l,nullptr,0,A.svh,A.y,A.N);
 }
 if(threadIdx.x==0&&A.nsplit>1)A.cnt[(blockIdx.y*gridDim.x+blockIdx.x)*32]=0;
}
#include "exl3_group_mfma.hpp"
#include "bench_common.hpp"
using MF=void(*)(MA);
struct DenseConfig {int bm,bk;unsigned ns;bool inline_input;MF fn;std::string name;unsigned threads=256;void(*gf)(S2Args)=nullptr;unsigned bn=128;bool fuse_output=true;unsigned k_groups=1;};
template<int K,int BM,int BK> void add_dense(std::vector<DenseConfig>& v,unsigned ns,bool in){
 v.push_back({BM,BK,ns,in,in?stage123_mfma<K,CB_MUL1,BM,128,BK>:stage2_mfma<K,CB_MUL1,BM,128,BK>,
 std::string(in?"stage123_":"stage23_")+std::to_string(BM)+"x128x"+std::to_string(BK)});
}
template<int K,int BM,int BK,int WG> void add_flex(std::vector<DenseConfig>& v,unsigned ns){
 v.push_back({BM,BK,ns,false,stage2_flex<K,CB_MUL1,BM,128,BK,WG>,"flex_wg"+std::to_string(WG)+"_"+std::to_string(BM)+"x128x"+std::to_string(BK),WG*64});
}
template<int K,int M,int WG,bool PRE>void add_reg(std::vector<DenseConfig>& v,unsigned ns){
 v.push_back({M,64,ns,false,nullptr,"reg_m"+std::to_string(M)+"_wg"+std::to_string(WG)+(PRE?"_pre":"_seq"),WG*64,stage2_reg<K,CB_MUL1,M,WG,PRE>});
}
template<int K,int BM,int BK,int WG>void add_pair(std::vector<DenseConfig>& v,unsigned ns){
 v.push_back({BM,BK,ns,false,stage2_pair64<K,CB_MUL1,BM,64,BK,WG>,"pair64_wg"+std::to_string(WG)+"_"+std::to_string(BM)+"x64x"+std::to_string(BK),WG*64,nullptr,64});
}
template<int K,int NW>void add_inline_reg(std::vector<DenseConfig>& v,unsigned ns){
 v.push_back({8,64,ns,true,nullptr,"stage123_reg8_wg"+std::to_string(NW),NW*64,stage123_reg<K,CB_MUL1,8,NW,true>});
}
template<int K,int BM,int BK,int WG>void add_nf(std::vector<DenseConfig>& v,unsigned ns){
 v.push_back({BM,BK,ns,false,stage2_flex<K,CB_MUL1,BM,128,BK,WG,false>,"nf_wg"+std::to_string(WG)+"_"+std::to_string(BM)+"x128x"+std::to_string(BK),WG*64,nullptr,128,false});
}
template<int K,int BM,int BK,bool F>void add_coop(std::vector<DenseConfig>& v,unsigned ns){
 v.push_back({BM,BK,ns,false,stage2_coop<K,CB_MUL1,BM,128,BK,F>,std::string(F?"coop23_":"coop_nf_")+std::to_string(BM)+"x128x"+std::to_string(BK),256,nullptr,128,F});
}
template<int K,int BM,int BK,int GROUPS,bool F>void add_group(std::vector<DenseConfig>& v,unsigned ns){
 v.push_back({BM,BK,ns,false,stage2_group<K,CB_MUL1,BM,BK,GROUPS,F>,"group"+std::to_string(GROUPS)+(F?"_f_":"_nf_")+std::to_string(BM)+"x128x"+std::to_string(BK),256*GROUPS,nullptr,128,F,GROUPS});
}
template<int K,int BM,int BK>void add_shuffle(std::vector<DenseConfig>& v,unsigned ns,bool fused){
 v.push_back({BM,BK,ns,false,stage2_shuffle<K,CB_MUL1,BM,128,BK>,"shuffle_"+std::to_string(BM)+"x128x"+std::to_string(BK)+(fused?"_f":"_nf"),256,nullptr,128,fused});
}
template<int K>std::vector<DenseConfig> dense_configs(unsigned M,unsigned Kin){std::vector<DenseConfig> v;
 for(unsigned ns:{1u,2u,4u,5u,8u,10u,16u,20u,32u})for(bool in:{true,false}){
  if(in&&ns>Kin/128)continue;
  if(!in){for(bool f:{false,true}){add_shuffle<K,16,16>(v,ns,f);add_shuffle<K,16,32>(v,ns,f);
   if(M==32){add_shuffle<K,32,16>(v,ns,f);add_shuffle<K,32,32>(v,ns,f);}}}
  if(ns==5||ns==10||ns==20){if(!in){
   if(M==8)add_reg<K,8,4,true>(v,ns);
   add_nf<K,16,16,4>(v,ns);add_nf<K,16,32,4>(v,ns);add_dense<K,16,16>(v,ns,false);add_dense<K,16,32>(v,ns,false);
   if(M==32){add_nf<K,32,16,4>(v,ns);add_nf<K,32,32,4>(v,ns);add_dense<K,32,32>(v,ns,false);}
  }continue;}

  if(in&&M==8&&((Kin/128+ns-1)/ns)*128<=2048){add_inline_reg<K,4>(v,ns);add_inline_reg<K,2>(v,ns);}
  if(!in){
   if(ns<=8){
    #define GROUP(BM,BK,G) add_group<K,BM,BK,G,true>(v,ns);add_group<K,BM,BK,G,false>(v,ns)
    GROUP(16,16,2);GROUP(16,16,4);GROUP(16,32,2);GROUP(16,32,4);
    if(M==32){GROUP(32,16,2);GROUP(32,16,4);GROUP(32,32,2);GROUP(32,32,4);}
    #undef GROUP
   }
   add_coop<K,16,16,true>(v,ns);add_coop<K,16,32,true>(v,ns);add_coop<K,16,16,false>(v,ns);add_coop<K,16,32,false>(v,ns);
   if(M==32){add_coop<K,32,16,true>(v,ns);add_coop<K,32,32,true>(v,ns);add_coop<K,32,16,false>(v,ns);add_coop<K,32,32,false>(v,ns);}
   add_nf<K,16,16,4>(v,ns);add_nf<K,16,32,4>(v,ns);add_nf<K,16,16,2>(v,ns);add_nf<K,16,32,2>(v,ns);
   if(M==32){add_nf<K,32,16,4>(v,ns);add_nf<K,32,32,4>(v,ns);add_nf<K,32,16,2>(v,ns);add_nf<K,32,32,2>(v,ns);}
   add_pair<K,16,16,4>(v,ns);add_pair<K,16,32,4>(v,ns);add_pair<K,16,16,2>(v,ns);add_pair<K,16,32,2>(v,ns);
   if(M==32){add_pair<K,32,16,4>(v,ns);add_pair<K,32,32,4>(v,ns);add_pair<K,32,16,2>(v,ns);add_pair<K,32,32,2>(v,ns);}
   #define REG(MM,WG,PRE) add_reg<K,MM,WG,PRE>(v,ns)
   if(M==8){REG(8,4,true);REG(8,4,false);REG(8,2,true);}
   
   
   #undef REG
   add_flex<K,16,16,1>(v,ns);add_flex<K,16,32,1>(v,ns);add_flex<K,16,16,2>(v,ns);add_flex<K,16,32,2>(v,ns);
   if(M==32){add_flex<K,32,16,2>(v,ns);add_flex<K,32,32,2>(v,ns);}}

  #define ADD(BM,BK) add_dense<K,BM,BK>(v,ns,in)
  ADD(16,16);ADD(16,32);ADD(16,64);
  if(M==32){ADD(32,32);ADD(32,64);}
  #undef ADD
 }return v;
}
static void dense_run(const Problem& P,unsigned M,const DenseConfig& C){
 if(!C.inline_input)stage1_xhat<<<dim3(P.Kin/128,M),64,0,stream>>>(P.dx,P.su,(uint16_t*)P.xs,P.sum,P.Kin,M);
 unsigned cpb=C.inline_input?((P.Kin/128+C.ns-1)/C.ns)*(128/C.bk):(P.Kin/C.bk+C.ns-1)/C.ns;
 unsigned ns=(P.Kin/C.bk+cpb-1)/cpb;
 if(C.k_groups>1){unsigned total=P.Kin/C.bk;cpb=((total+C.ns*C.k_groups-1)/(C.ns*C.k_groups))*C.k_groups;ns=(total+cpb-1)/cpb;}
 if(C.gf){S2Args A{P.dp,P.xs,P.ws,P.N,P.Kin,cpb,ns,1,P.cnt,P.sum,P.sv,P.dy,P.dx,P.su};
  hipLaunchKernelGGL(C.gf,dim3(P.N/128,ns),dim3(C.threads),C.inline_input?std::max(size_t(cpb)*64*M*2,size_t(C.threads/64)*M*2*64*4):0,stream,A);HK(hipGetLastError());return;}
 MA A{P.dp,(uint16_t*)P.xs,P.ws,P.dy,P.sv,P.N,P.Kin,M,cpb,ns,unsigned(C.fuse_output),P.cnt,P.dx,P.su};
 hipLaunchKernelGGL(C.fn,dim3(P.N/C.bn,(M+C.bm-1)/C.bm,ns),dim3(C.threads),0,stream,A);HK(hipGetLastError());
 if(!C.fuse_output)stage3_out<0><<<dim3(P.N/128,M),64,0,stream>>>(P.ws,P.sum,P.sv,P.dy,P.N,P.Kin,M,ns);
}
static Err dense_check(const Problem& P,unsigned M,const DenseConfig& C){
 HK(hipMemset(P.dy,0xff,size_t(M)*P.N*4));dense_run(P,M,C);HK(hipStreamSynchronize(stream));
 std::vector<float> y(size_t(M)*P.N);HK(hipMemcpy(y.data(),P.dy,y.size()*4,hipMemcpyDeviceToHost));
 return cmp(y,P.ref,y.size());
}
static double median(const std::string& t){return std::stod(t.substr(t.find("\"median_us\":")+12));}
int main(int argc,char** argv){
 check_gpu();HK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));BKBLAS(hipblasCreate(&blas));BKBLAS(hipblasSetStream(blas,stream));Timer timer(stream);
 bool quick=argc>1&&std::string(argv[1])=="--quick",first=true;printf("[\n");
 for(int ci=0;ci<2;++ci)for(int si=0;si<4;++si){if(quick&&(ci!=0||si!=2))continue;
  Problem P=load_problem(ci,si,false);P.upload(true);reference(P);
  for(unsigned M:Ms){auto cs=ci==0?dense_configs<4>(M,P.Kin):dense_configs<3>(M,P.Kin);
   std::vector<std::string> times;double best=1e100;unsigned winner=0;std::ostringstream variants;variants<<"[";
   for(unsigned i=0;i<cs.size();++i){auto e=dense_check(P,M,cs[i]);
    if(!(e.rel_rms<=1.5e-3&&std::isfinite(e.max_abs))){fprintf(stderr,"FAIL %u %u M%u %s ns%u rms%g\n",P.N,P.Kin,M,cs[i].name.c_str(),cs[i].ns,e.rel_rms);return 44;}
    auto t=timer.measure([&]{dense_run(P,M,cs[i]);});double us=median(t);times.push_back(t);if(us<best){best=us;winner=i;}
    variants<<(i?",":"")<<"{\"kernel\":\""<<cs[i].name<<"\",\"requested_splits\":"<<cs[i].ns<<",\"check\":"<<errjson(e)<<",\"timing\":"<<t<<"}";
   }
   variants<<"]";auto C=cs[winner];auto e=dense_check(P,M,C);auto direct=timer.measure([&]{dense_run(P,M,C);});
   hipGraph_t graph;hipGraphExec_t executable;
   HK(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));dense_run(P,M,C);HK(hipStreamEndCapture(stream,&graph));
   HK(hipGraphInstantiate(&executable,graph,nullptr,nullptr,0));
   HK(hipMemset(P.dy,0xff,size_t(M)*P.N*4));HK(hipGraphLaunch(executable,stream));HK(hipStreamSynchronize(stream));
   std::vector<float> gy(size_t(M)*P.N);HK(hipMemcpy(gy.data(),P.dy,gy.size()*4,hipMemcpyDeviceToHost));
   auto eg=cmp(gy,P.ref,gy.size());if(!(eg.rel_rms<=1.5e-3&&std::isfinite(eg.max_abs)))return 45;
   auto gt=timer.measure([&]{HK(hipGraphLaunch(executable,stream));});bool graph_winner=median(gt)<median(direct);
   std::string t=graph_winner?gt:direct;HK(hipGraphExecDestroy(executable));HK(hipGraphDestroy(graph));
   printf("%s{\"N\":%u,\"K_in\":%u,\"bits\":%u,\"codebook\":\"mul1\",\"M\":%u,\"kernel\":\"%s\",\"BM\":%d,\"BK\":%d,\"requested_splits\":%u,\"inline_stage1\":%s,\"fused_stage3\":%s,\"check\":%s,\"timing\":%s,\"graph_winner\":%s,\"direct_timing\":%s,\"graph_timing\":%s,\"variants\":%s}\n",first?"":",",P.N,P.Kin,P.K,M,C.name.c_str(),C.bm,C.bk,C.ns,C.inline_input?"true":"false",C.fuse_output?"true":"false",errjson(e).c_str(),t.c_str(),graph_winner?"true":"false",direct.c_str(),gt.c_str(),variants.str().c_str());fflush(stdout);first=false;
   fprintf(stderr,"dense %ux%u K%u M%u %s ns%u %.3fus rms%.3g PASS\n",P.N,P.Kin,P.K,M,C.name.c_str(),C.ns,median(t),e.rel_rms);
  }P.release();
 }
 printf("]\n");BKBLAS(hipblasDestroy(blas));HK(hipStreamDestroy(stream));return 0;
}
