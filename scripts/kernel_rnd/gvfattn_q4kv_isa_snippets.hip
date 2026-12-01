// Clean LDS-resident gfx90a decode + MFMA micro-kernels for AK-GVFATTN-Q4KV-DESIGN (b).
// Compiled offline ONLY with: hipcc --offload-arch=gfx90a -O3 --genco
// Compares per-value packed-f16 reconstruction vs symmetric & affine accumulator folding
// at R = 6, 12 (N_TILES=1), R = 24 (N_TILES=2), R = 48 (N_TILES=3), plus V LDS-transpose + decode.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

typedef _Float16 half4 __attribute__((ext_vector_type(4)));
typedef _Float16 half2v __attribute__((ext_vector_type(2)));
typedef float    float4v __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ half2v u32_as_h2(uint32_t u) {
    union { uint32_t u; half2v h; } cvt;
    cvt.u = u;
    return cvt.h;
}

static __device__ __forceinline__ half4 make_h4(half2v a, half2v b) {
    return (half4){ a[0], a[1], b[0], b[1] };
}

// Single-instruction v_and_or_b32 on gfx90a (VOP3 forbids 32-bit literals and allows
// at most 1 SGPR on the constant bus -> keep mask in SGPR and 0x64006400 in 1 VGPR).
static __device__ __forceinline__ uint32_t and_or_b32(uint32_t src, uint32_t s_mask, uint32_t v_or) {
    uint32_t dst;
    asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(dst) : "v"(src), "s"(s_mask), "v"(v_or));
    return dst;
}

template <bool USE_AND_OR>
static __device__ __forceinline__ void decode_q4_centered_0213(
        uint32_t w, uint32_t v_magic, half4 & k_lo, half4 & k_hi) {
    const half2v c_m1032 = (half2v){ (_Float16)(-1032.0f), (_Float16)(-1032.0f) };
    const half2v c_1_16  = (half2v){ (_Float16)(0.0625f),  (_Float16)(0.0625f)  };
    const half2v c_m72   = (half2v){ (_Float16)(-72.0f),   (_Float16)(-72.0f)   };

    uint32_t w8 = w >> 8;
    uint32_t u_lo02, u_lo13, u_hi02, u_hi13;
    if constexpr (USE_AND_OR) {
        uint32_t s_mlo = 0x000F000Fu;
        uint32_t s_mhi = 0x000F00F0u;
        u_lo02 = and_or_b32(w,  s_mlo, v_magic);
        u_lo13 = and_or_b32(w8, s_mlo, v_magic);
        u_hi02 = and_or_b32(w,  s_mhi, v_magic);
        u_hi13 = and_or_b32(w8, s_mhi, v_magic);
    } else {
        u_lo02 = (w  & 0x000F000Fu) | 0x64006400u;
        u_lo13 = (w8 & 0x000F000Fu) | 0x64006400u;
        u_hi02 = (w  & 0x000F00F0u) | 0x64006400u;
        u_hi13 = (w8 & 0x000F00F0u) | 0x64006400u;
    }
    half2v lo02 = u32_as_h2(u_lo02) + c_m1032;
    half2v lo13 = u32_as_h2(u_lo13) + c_m1032;
    half2v hi02 = u32_as_h2(u_hi02) * c_1_16 + c_m72;
    half2v hi13 = u32_as_h2(u_hi13) * c_1_16 + c_m72;
    k_lo = make_h4(lo02, lo13);
    k_hi = make_h4(hi02, hi13);
}

static __device__ __forceinline__ void decode_q4_raw_0213_andor(
        uint32_t w, uint32_t v_magic, half4 & k_lo, half4 & k_hi) {
    uint32_t w8 = w >> 8;
    uint32_t s_mlo = 0x000F000Fu;
    uint32_t s_mhi = 0x000F00F0u;
    half2v lo02 = u32_as_h2(and_or_b32(w,  s_mlo, v_magic));
    half2v lo13 = u32_as_h2(and_or_b32(w8, s_mlo, v_magic));
    half2v hi02 = u32_as_h2(and_or_b32(w,  s_mhi, v_magic));
    half2v hi13 = u32_as_h2(and_or_b32(w8, s_mhi, v_magic));
    k_lo = make_h4(lo02, lo13);
    k_hi = make_h4(hi02, hi13);
}

// ---------------------------------------------------------------------------
// 1. Per-value packed-f16 reconstruction (LDS-resident K codes & scales)
// ---------------------------------------------------------------------------
template <int N_TILES, bool USE_AND_OR>
__global__ void __launch_bounds__(64)
lds_per_value_packed_f16(
        const uint32_t * __restrict__ g_kq,
        const _Float16 * __restrict__ g_kd,
        const half4    * __restrict__ qt_in,
        float4v        * __restrict__ out,
        uint32_t s_magic,
        int n_blocks) {
    __shared__ uint32_t sKq[8][16][4];
    __shared__ _Float16 sKd[8][16];
    const int tid = threadIdx.x;
    const int li  = tid & 15;
    const int kq  = tid >> 4;

    sKq[0][li][kq] = g_kq[tid];
    if (tid < 16) sKd[0][tid] = g_kd[tid];
    __syncthreads();

    half4 qt_lo[N_TILES];
    half4 qt_hi[N_TILES];
    float4v acc[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        qt_lo[nt] = qt_in[(nt * 2 + 0) * 64 + tid];
        qt_hi[nt] = qt_in[(nt * 2 + 1) * 64 + tid];
        acc[nt]   = (float4v){ 0.0f, 0.0f, 0.0f, 0.0f };
    }

    #pragma nounroll
    for (int b = 0; b < n_blocks; ++b) {
        uint32_t w = sKq[b][li][kq];
        _Float16 d = sKd[b][li];
        half2v d2  = (half2v){ d, d };

        half4 k_lo, k_hi;
        decode_q4_centered_0213<USE_AND_OR>(w, s_magic, k_lo, k_hi);
        half2v lo0 = (half2v){ k_lo[0], k_lo[1] } * d2;
        half2v lo1 = (half2v){ k_lo[2], k_lo[3] } * d2;
        half2v hi0 = (half2v){ k_hi[0], k_hi[1] } * d2;
        half2v hi1 = (half2v){ k_hi[2], k_hi[3] } * d2;
        k_lo = make_h4(lo0, lo1);
        k_hi = make_h4(hi0, hi1);

#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16f16(k_lo, qt_lo[nt], acc[nt], 0, 0, 0);
            acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16f16(k_hi, qt_hi[nt], acc[nt], 0, 0, 0);
        }
    }

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        out[nt * 64 + tid] = acc[nt];
    }
}

// ---------------------------------------------------------------------------
// 2. Symmetric q4_0 accumulator folding (LDS-resident K codes & scales)
// ---------------------------------------------------------------------------
template <int N_TILES, bool SWAPPED>
__global__ void __launch_bounds__(64)
lds_acc_fold_symmetric(
        const uint32_t * __restrict__ g_kq,
        const _Float16 * __restrict__ g_kd,
        const half4    * __restrict__ qt_in,
        float4v        * __restrict__ out,
        uint32_t s_magic,
        int n_blocks) {
    __shared__ uint32_t sKq[8][16][4];
    __shared__ _Float16 sKd[8][16];
    const int tid = threadIdx.x;
    const int li  = tid & 15;
    const int kq  = tid >> 4;

    sKq[0][li][kq] = g_kq[tid];
    if (tid < 16) sKd[0][tid] = g_kd[tid];
    __syncthreads();

    half4 qt_lo[N_TILES];
    half4 qt_hi[N_TILES];
    float4v acc[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        qt_lo[nt] = qt_in[(nt * 2 + 0) * 64 + tid];
        qt_hi[nt] = qt_in[(nt * 2 + 1) * 64 + tid];
        acc[nt]   = (float4v){ 0.0f, 0.0f, 0.0f, 0.0f };
    }

    #pragma nounroll
    for (int b = 0; b < n_blocks; ++b) {
        uint32_t w = sKq[b][li][kq];
        half4 k_lo, k_hi;
        decode_q4_centered_0213<true>(w, s_magic, k_lo, k_hi);

        float dk[4];
        if constexpr (SWAPPED) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                dk[v] = (float)sKd[b][4 * kq + v];
            }
        } else {
            float d1 = (float)sKd[b][li];
            dk[0] = dk[1] = dk[2] = dk[3] = d1;
        }

#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            float4v grp = (float4v){ 0.0f, 0.0f, 0.0f, 0.0f };
            grp = __builtin_amdgcn_mfma_f32_16x16x16f16(k_lo, qt_lo[nt], grp, 0, 0, 0);
            grp = __builtin_amdgcn_mfma_f32_16x16x16f16(k_hi, qt_hi[nt], grp, 0, 0, 0);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                acc[nt][v] = fmaf(grp[v], dk[v], acc[nt][v]);
            }
        }
    }

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        out[nt * 64 + tid] = acc[nt];
    }
}

// ---------------------------------------------------------------------------
// 3. Full FOSCAR affine folding (LDS-resident; skips centering AND scaling)
// ---------------------------------------------------------------------------
template <int N_TILES>
__global__ void __launch_bounds__(64)
lds_acc_fold_affine_foscar(
        const uint32_t * __restrict__ g_kq,
        const _Float16 * __restrict__ g_kd,
        const half4    * __restrict__ qt_in,
        const float    * __restrict__ q_off_in,
        float4v        * __restrict__ out,
        uint32_t s_magic,
        int n_blocks) {
    __shared__ uint32_t sKq[8][16][4];
    __shared__ _Float16 sKd[8][16];
    const int tid = threadIdx.x;
    const int li  = tid & 15;
    const int kq  = tid >> 4;

    sKq[0][li][kq] = g_kq[tid];
    if (tid < 16) sKd[0][tid] = g_kd[tid];
    __syncthreads();

    half4 qt_lo[N_TILES];
    half4 qt_hi[N_TILES];
    float q_off[N_TILES];
    float4v acc[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        qt_lo[nt] = qt_in[(nt * 2 + 0) * 64 + tid];
        qt_hi[nt] = qt_in[(nt * 2 + 1) * 64 + tid];
        q_off[nt] = q_off_in[nt * 16 + li];
        acc[nt]   = (float4v){ 0.0f, 0.0f, 0.0f, 0.0f };
    }

    #pragma nounroll
    for (int b = 0; b < n_blocks; ++b) {
        uint32_t w = sKq[b][li][kq];
        half4 k_lo, k_hi;
        decode_q4_raw_0213_andor(w, s_magic, k_lo, k_hi);

        float dk[4];
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            dk[v] = (float)sKd[b][4 * kq + v];
        }

#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            float4v grp = (float4v){ 0.0f, 0.0f, 0.0f, 0.0f };
            grp = __builtin_amdgcn_mfma_f32_16x16x16f16(k_lo, qt_lo[nt], grp, 0, 0, 0);
            grp = __builtin_amdgcn_mfma_f32_16x16x16f16(k_hi, qt_hi[nt], grp, 0, 0, 0);
            float off = q_off[nt];
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                acc[nt][v] = fmaf(grp[v] + off, dk[v], acc[nt][v]);
            }
        }
    }

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        out[nt * 64 + tid] = acc[nt];
    }
}

// ---------------------------------------------------------------------------
// 4. V-side token-contiguous LDS decode (1 dword + 4 broadcast f16 scales)
// ---------------------------------------------------------------------------
template <int N_TILES>
__global__ void __launch_bounds__(64)
lds_v_token_contiguous_decode(
        const uint32_t * __restrict__ g_vtq,
        const _Float16 * __restrict__ g_vtd,
        const half4    * __restrict__ pt_in,
        float4v        * __restrict__ out,
        uint32_t s_magic,
        int n_blocks) {
    __shared__ uint32_t sVtq[8][16][4];
    __shared__ _Float16 sVtd[8][16];
    const int tid = threadIdx.x;
    const int li  = tid & 15;
    const int kq  = tid >> 4;

    sVtq[0][li][kq] = g_vtq[tid];
    if (tid < 16) sVtd[0][tid] = g_vtd[tid];
    __syncthreads();

    half4 pt[N_TILES];
    float4v acc_lo[N_TILES];
    float4v acc_hi[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        pt[nt]     = pt_in[nt * 64 + tid];
        acc_lo[nt] = (float4v){ 0.0f, 0.0f, 0.0f, 0.0f };
        acc_hi[nt] = (float4v){ 0.0f, 0.0f, 0.0f, 0.0f };
    }

    #pragma nounroll
    for (int b = 0; b < n_blocks; ++b) {
        uint32_t w = sVtq[b][li][kq];
        half2v d02 = (half2v){ sVtd[b][4 * kq + 0], sVtd[b][4 * kq + 2] };
        half2v d13 = (half2v){ sVtd[b][4 * kq + 1], sVtd[b][4 * kq + 3] };

        half4 v_lo, v_hi;
        decode_q4_centered_0213<true>(w, s_magic, v_lo, v_hi);
        half2v lo0 = (half2v){ v_lo[0], v_lo[1] } * d02;
        half2v lo1 = (half2v){ v_lo[2], v_lo[3] } * d13;
        half2v hi0 = (half2v){ v_hi[0], v_hi[1] } * d02;
        half2v hi1 = (half2v){ v_hi[2], v_hi[3] } * d13;
        v_lo = make_h4(lo0, lo1);
        v_hi = make_h4(hi0, hi1);

#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            acc_lo[nt] = __builtin_amdgcn_mfma_f32_16x16x16f16(v_lo, pt[nt], acc_lo[nt], 0, 0, 0);
            acc_hi[nt] = __builtin_amdgcn_mfma_f32_16x16x16f16(v_hi, pt[nt], acc_hi[nt], 0, 0, 0);
        }
    }

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        out[(nt * 2 + 0) * 64 + tid] = acc_lo[nt];
        out[(nt * 2 + 1) * 64 + tid] = acc_hi[nt];
    }
}

// ---------------------------------------------------------------------------
// 5. V-side stock-layout LDS-store byte transpose (16 bytes / block = 32 values)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
lds_v_store_transpose_per_block(
        const uint32_t * __restrict__ raw_v_u32,
        const _Float16 * __restrict__ raw_v_d,
        uint32_t       * __restrict__ sink_out,
        int n_iters) {
    __shared__ uint8_t  sVtq[8][16][20];
    __shared__ _Float16 sVtd[8][16];
    const int tid = threadIdx.x;
    const int b   = tid >> 4;
    const int key = tid & 15;
    uint32_t acc = 0;

    #pragma nounroll
    for (int it = 0; it < n_iters; ++it) {
        uint32_t w0 = raw_v_u32[(it * 128 + tid) * 4 + 0];
        uint32_t w1 = raw_v_u32[(it * 128 + tid) * 4 + 1];
        uint32_t w2 = raw_v_u32[(it * 128 + tid) * 4 + 2];
        uint32_t w3 = raw_v_u32[(it * 128 + tid) * 4 + 3];
        sVtd[b][key] = raw_v_d[it * 128 + tid];
        uint32_t ws[4] = { w0, w1, w2, w3 };
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sVtq[b][4 * r + 0][key] = (uint8_t)(ws[r] & 0xFFu);
            sVtq[b][4 * r + 1][key] = (uint8_t)((ws[r] >> 8) & 0xFFu);
            sVtq[b][4 * r + 2][key] = (uint8_t)((ws[r] >> 16) & 0xFFu);
            sVtq[b][4 * r + 3][key] = (uint8_t)((ws[r] >> 24) & 0xFFu);
        }
        __syncthreads();
        acc ^= *(const uint32_t *)(&sVtq[b][key][0]);
        __syncthreads();
    }
    sink_out[tid] = acc;
}

template __global__ void lds_per_value_packed_f16<1, true>(const uint32_t*, const _Float16*, const half4*, float4v*, uint32_t, int);
template __global__ void lds_per_value_packed_f16<2, true>(const uint32_t*, const _Float16*, const half4*, float4v*, uint32_t, int);
template __global__ void lds_per_value_packed_f16<3, true>(const uint32_t*, const _Float16*, const half4*, float4v*, uint32_t, int);
template __global__ void lds_per_value_packed_f16<1, false>(const uint32_t*, const _Float16*, const half4*, float4v*, uint32_t, int);
template __global__ void lds_per_value_packed_f16<2, false>(const uint32_t*, const _Float16*, const half4*, float4v*, uint32_t, int);
template __global__ void lds_per_value_packed_f16<3, false>(const uint32_t*, const _Float16*, const half4*, float4v*, uint32_t, int);

template __global__ void lds_acc_fold_symmetric<1, true>(const uint32_t*, const _Float16*, const half4*, float4v*, uint32_t, int);
template __global__ void lds_acc_fold_symmetric<2, true>(const uint32_t*, const _Float16*, const half4*, float4v*, uint32_t, int);
template __global__ void lds_acc_fold_symmetric<3, true>(const uint32_t*, const _Float16*, const half4*, float4v*, uint32_t, int);
template __global__ void lds_acc_fold_symmetric<1, false>(const uint32_t*, const _Float16*, const half4*, float4v*, uint32_t, int);
template __global__ void lds_acc_fold_symmetric<2, false>(const uint32_t*, const _Float16*, const half4*, float4v*, uint32_t, int);
template __global__ void lds_acc_fold_symmetric<3, false>(const uint32_t*, const _Float16*, const half4*, float4v*, uint32_t, int);

template __global__ void lds_acc_fold_affine_foscar<1>(const uint32_t*, const _Float16*, const half4*, const float*, float4v*, uint32_t, int);
template __global__ void lds_acc_fold_affine_foscar<2>(const uint32_t*, const _Float16*, const half4*, const float*, float4v*, uint32_t, int);
template __global__ void lds_acc_fold_affine_foscar<3>(const uint32_t*, const _Float16*, const half4*, const float*, float4v*, uint32_t, int);

template __global__ void lds_v_token_contiguous_decode<1>(const uint32_t*, const _Float16*, const half4*, float4v*, uint32_t, int);
template __global__ void lds_v_token_contiguous_decode<2>(const uint32_t*, const _Float16*, const half4*, float4v*, uint32_t, int);
template __global__ void lds_v_token_contiguous_decode<3>(const uint32_t*, const _Float16*, const half4*, float4v*, uint32_t, int);
