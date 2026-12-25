#include "mmvq.cuh"
#include "mmid.cuh"
#include "mmq-q8-m1.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "mmvq-q4-moe-w39.cuh"

#include <atomic>
#include <cstdint>
#include <cinttypes>
#include <cstdlib>

static __global__ void zero_negative_mmid_rows(
        const char * ids, char * dst, const int64_t nrows,
        const size_t ids_nb0, const size_t ids_nb1, const size_t dst_nb0,
        const size_t dst_nb1, const size_t dst_nb2) {
    const int32_t id = *(const int32_t *) (ids + blockIdx.x*ids_nb0 + blockIdx.y*ids_nb1);
    if (id >= 0) {
        return;
    }
    char * row = dst + blockIdx.x*dst_nb1 + blockIdx.y*dst_nb2;
    for (int64_t i = threadIdx.x; i < nrows; i += blockDim.x) {
        *(float *) (row + i*dst_nb0) = 0.0f;
    }
}

void ggml_cuda_zero_negative_mmid_rows(
        const ggml_tensor * ids, ggml_tensor * dst, cudaStream_t stream) {
    if (!ids) {
        return;
    }
    const dim3 grid(ids->ne[0], ids->ne[1]);
    zero_negative_mmid_rows<<<grid, 128, 0, stream>>>(
        (const char *) ids->data, (char *) dst->data, dst->ne[0],
        ids->nb[0], ids->nb[1], dst->nb[0], dst->nb[1], dst->nb[2]);
    CUDA_CHECK(cudaGetLastError());
}

int ggml_cuda_q4_moe_w39_mode() {
#if defined(GGML_USE_HIP)
    static const int mode = [] { const char * v = getenv("GGML_HIP_Q4_MOE_W39"); return v ? atoi(v) : 3; }();
    return mode;
#else
    return 0;
#endif
}

void ggml_cuda_q4_moe_w39_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_q4_moe_w39_mode() || !graph ||
            !GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[ctx.device].cc)) { return; }
    size_t bytes = 0;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * n = graph->nodes[i];
        if (n->op != GGML_OP_MUL_MAT_ID || !n->src[0] || !n->src[1] || n->ne[2] > 8) { continue; }
        const auto * w = n->src[0];
        const auto * x = n->src[1];
        if (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_IQ4_XS) { continue; }
        bytes = std::max(bytes, size_t(x->ne[1] * x->ne[2] * GGML_PAD(x->ne[0], MATRIX_ROW_PADDING)) *
                        sizeof(block_q8_1) / QK8_1);
    }
    if (bytes > ctx.w39_q8_bytes) {
        void * p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        ctx.w39_q8_buffers.push_back(p);
        ctx.w39_q8_bytes = bytes;
    }
#else
    GGML_UNUSED_VARS(ctx, graph);
#endif
}

bool ggml_cuda_q4_moe_w39_eligible(
        const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids, const ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, int cc) {
    const int mode = ggml_cuda_q4_moe_w39_mode();
    if (mode < 1 || mode > 3 || !GGML_CUDA_CC_IS_CDNA2(cc) || !w || !x || !ids || !dst ||
            (fusion ? mode == 3 : mode == 2) ||
            (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_IQ4_XS) ||
            x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            w->ne[0] % 256 || w->ne[1] % 32 || w->ne[0] <= 0 || w->ne[1] <= 0 ||
            w->ne[2] <= 0 || w->ne[2] > MMID_COMPACT_MAX_EXPERTS || w->ne[3] != 1 ||
            dst->ne[2] < 1 || dst->ne[2] > 8 || dst->ne[1] != 8 || dst->ne[3] != 1 ||
            x->ne[0] != w->ne[0] || x->ne[2] != dst->ne[2] || x->ne[3] != 1 ||
            x->ne[1] != (fusion ? 1 : 8) || dst->ne[0] != w->ne[1] ||
            ids->ne[0] != 8 || ids->ne[1] != dst->ne[2] || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(dst) || x->nb[0] != sizeof(float) ||
            ids->nb[0] != sizeof(int32_t)) { return false; }
    return !fusion || (fusion->gate && fusion->glu_op == GGML_GLU_OP_SWIGLU &&
        !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale && fusion->clamp_limit == 0.0f &&
        fusion->gate->type == w->type && ggml_are_same_shape(fusion->gate, w) &&
        ggml_are_same_stride(fusion->gate, w));
}

#if defined(GGML_USE_HIP)
template <ggml_type type, bool fused>
static void w39_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion,
        const void * y, int sy, const mmid_compact_pair * pairs, const uint32_t * n_pairs, int max_pairs) {
    const char * gate = fused ? (const char *) fusion->gate->data : nullptr;
    const bool direct = dst->ne[2] == 1;
    const dim3 grid(w->ne[1] / (direct ? 8 : 32), direct ? 8 : max_pairs);
#define W39_LAUNCH(D, C) mmvq_q4_moe_w39<type, fused, D, C><<<grid, D ? 128 : 256, 0, ctx.stream()>>>( \
        (const char *) w->data, gate, (const block_q8_1 *) y, (const int32_t *) ids->data, pairs, n_pairs, \
        (float *) dst->data, w->ne[0], w->ne[1], 8, ids->nb[1] / sizeof(int32_t), x->ne[1], sy, \
        dst->nb[2] / sizeof(float), dst->nb[1] / sizeof(float), w->nb[1], w->nb[2], w->ne[2])
    if (direct) {
        W39_LAUNCH(true, 1);
    } else {
        W39_LAUNCH(false, 4);
        ggml_cuda_zero_negative_mmid_rows(ids, dst, ctx.stream());
    }
#undef W39_LAUNCH
}

static bool w39_try(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion,
        const void * y, int sy) {
    if (!ggml_cuda_q4_moe_w39_eligible(w, x, ids, dst, fusion, ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    // The persistent compact buffer is prepared before capture. Never allocate in this consumer.
    if (ctx.curr_stream_no != 0 || (dst->ne[2] > 1 && !ctx.mmid_compact_buf)) { return false; }
    ggml_cuda_pool_alloc<char> fallback(ctx.pool());
    const mmid_compact_pair * pairs = nullptr;
    const uint32_t * n_pairs = nullptr;
    int max_pairs = 8;
    if (dst->ne[2] > 1 && !ggml_cuda_mmid_compact_get_pairs(ctx, ids, w->ne[2], dst->ne[2], 8,
            ids->nb[1] / sizeof(int32_t), fallback, ctx.stream(), &pairs, &n_pairs, &max_pairs)) { return false; }
#define W39_TYPE(T) case T: \
    if (fusion) { w39_launch<T, true>(ctx, w, x, ids, dst, fusion, y, sy, pairs, n_pairs, max_pairs); } \
    else { w39_launch<T, false>(ctx, w, x, ids, dst, fusion, y, sy, pairs, n_pairs, max_pairs); } break
    switch (w->type) {
        W39_TYPE(GGML_TYPE_Q4_K);
        W39_TYPE(GGML_TYPE_Q5_K);
        W39_TYPE(GGML_TYPE_IQ4_XS);
        default: return false;
    }
#undef W39_TYPE
    static std::atomic<unsigned> seen{0};
    const unsigned bit = 1u << (int(w->type == GGML_TYPE_Q5_K) * 2 + int(w->type == GGML_TYPE_IQ4_XS) * 4 + !!fusion);
    if (!(seen.fetch_or(bit) & bit)) {
        GGML_LOG_INFO("W39 Q4 MoE: type=%s projection=%s T=%lld G=4\n", ggml_type_name(w->type),
                      fusion ? "gate_up" : "down", (long long) dst->ne[2]);
    }
    return true;
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

#if defined(__gfx90a__)
static __device__ __forceinline__ float reduce_q4_K_halfwave_gfx90a(float value) {
    // DPP reads need two wait states after a VGPR write on gfx90a.
    asm volatile(
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0"
        : "+v"(value));

    return value;
}

static __device__ __forceinline__ void reduce_q4_K_halfwave_gfx90a(float & value, float & gate) {
    // Interleave independent accumulators to provide the two DPP wait states.
    asm volatile(
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0"
        : "+v"(value), "+v"(gate));
}

static __device__ __forceinline__ float reduce_q6_K_wave_gfx90a(float value) {
    asm volatile(
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0"
        : "+v"(value));

    return value;
}

static __device__ __forceinline__ void reduce_q6_K_wave_gfx90a(float & value, float & gate) {
    asm volatile(
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0"
        : "+v"(value), "+v"(gate));
}

// akm-cdna2-q8-b1-dpp-final-reduce: the dense bs=1 Q8_0 small_k CTA runs four rows per block and
// sums them over all 64 lanes of warp 0 after the tmp_shared cross-warp reduction. Each row's
// final 64-lane reduction is one gfx90a DPP tree of the reduce_q6_K_wave_gfx90a shape (all four
// totals land on lane 63). Interleaving the independent per-row chains supplies the two wait
// states a DPP read needs after a VGPR write, so no s_nop padding is required between stages.
static __device__ __forceinline__ void reduce_q8_0_quadrow_gfx90a(
        float & v0, float & v1, float & v2, float & v3) {
    asm volatile(
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0"
        : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
}

static __device__ __forceinline__ void reduce_q8_0_quadrow_gfx90a(
        float & v0, float & v1, float & v2, float & v3,
        float & g0, float & g1, float & g2, float & g3) {
    // Fused-gate variant: the four gate chains interleave with the value chains, doubling the
    // spacing between dependent DPP reads of the same chain.
    asm volatile(
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %4, %4, %4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %5, %5, %5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %6, %6, %6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %7, %7, %7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %4, %4, %4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %5, %5, %5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %6, %6, %6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %7, %7, %7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %4, %4, %4 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %5, %5, %5 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %6, %6, %6 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %7, %7, %7 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %4, %4, %4 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %5, %5, %5 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %6, %6, %6 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %7, %7, %7 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %4, %4, %4 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %5, %5, %5 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %6, %6, %6 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %7, %7, %7 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %4, %4, %4 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %5, %5, %5 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %6, %6, %6 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %7, %7, %7 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0"
        : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3),
          "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3));
}
#endif // defined(__gfx90a__)

static __device__ __forceinline__ float2 vec_dot_q4_K_q8_1_dual(
        const void * __restrict__ vbq, const void * __restrict__ vgate,
        const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_q4_K * bq4_K      = (const block_q4_K *) vbq   + kbx;
    const block_q4_K * bq4_K_gate = (const block_q4_K *) vgate + kbx;

    const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
    const int q4_offset = 16 * bq8_offset + 4 * ((iqs/2)%4);

    const int * q4      = (const int *) (bq4_K->qs      + q4_offset);
    const int * q4_gate = (const int *) (bq4_K_gate->qs + q4_offset);
    const int v0 = q4[0];
    const int v1 = q4[4];
    const int v0_gate = q4_gate[0];
    const int v1_gate = q4_gate[4];

    const uint16_t * scales      = (const uint16_t *) bq4_K->scales;
    const uint16_t * scales_gate = (const uint16_t *) bq4_K_gate->scales;
    const int j = bq8_offset/2;
    const uint8_t * sc;
    const uint8_t * sc_gate;
#if defined(GGML_USE_HIP)
    uint32_t aux = 0;
    uint32_t aux_gate = 0;
#if defined(__gfx90a__)
    if ((threadIdx.x & 3) == 0) {
#endif
        const int is = j & 1;
        const uint32_t s0 = scales[is + 0];
        const uint32_t s1 = scales[is + 2];
        const uint32_t s2 = scales[is + 4];
        const uint32_t s01 = __builtin_amdgcn_perm(s1, s0, 0x05040100);
        const uint32_t aux_low = s01 & 0x3f3f3f3f;
        const uint32_t aux_high = (__builtin_amdgcn_perm(s2 >> 4, s2, 0x05040100) & 0x0f0f0f0f) |
                                  ((s01 & 0xc0c0c0c0) >> 2);
        aux = j < 2 ? aux_low : aux_high;

        const uint32_t s0_gate = scales_gate[is + 0];
        const uint32_t s1_gate = scales_gate[is + 2];
        const uint32_t s2_gate = scales_gate[is + 4];
        const uint32_t s01_gate = __builtin_amdgcn_perm(s1_gate, s0_gate, 0x05040100);
        const uint32_t aux_low_gate = s01_gate & 0x3f3f3f3f;
        const uint32_t aux_high_gate =
            (__builtin_amdgcn_perm(s2_gate >> 4, s2_gate, 0x05040100) & 0x0f0f0f0f) |
            ((s01_gate & 0xc0c0c0c0) >> 2);
        aux_gate = j < 2 ? aux_low_gate : aux_high_gate;
#if defined(__gfx90a__)
    }
    aux = __builtin_amdgcn_mov_dpp(aux, 0x00, 0xf, 0xf, false);
    aux_gate = __builtin_amdgcn_mov_dpp(aux_gate, 0x00, 0xf, 0xf, false);
#endif
    sc = (const uint8_t *) &aux;
    sc_gate = (const uint8_t *) &aux_gate;
#else
    uint16_t aux[2];
    uint16_t aux_gate[2];
    if (j < 2) {
        aux[0] = scales[j+0] & 0x3f3f;
        aux[1] = scales[j+2] & 0x3f3f;
        aux_gate[0] = scales_gate[j+0] & 0x3f3f;
        aux_gate[1] = scales_gate[j+2] & 0x3f3f;
    } else {
        aux[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
        aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j-0] & 0xc0c0) >> 2);
        aux_gate[0] = ((scales_gate[j+2] >> 0) & 0x0f0f) | ((scales_gate[j-2] & 0xc0c0) >> 2);
        aux_gate[1] = ((scales_gate[j+2] >> 4) & 0x0f0f) | ((scales_gate[j-0] & 0xc0c0) >> 2);
    }
    sc = (const uint8_t *) aux;
    sc_gate = (const uint8_t *) aux_gate;
#endif
    const uint8_t * m      = sc      + 2;
    const uint8_t * m_gate = sc_gate + 2;
    const bool sum_lane = iqs % QI8_1 == 0;

#if defined(__gfx90a__)
    using floatx2_t = __attribute__((ext_vector_type(2))) float;
    floatx2_t sumf_d = {0.0f, 0.0f};
    floatx2_t sumf_m = {0.0f, 0.0f};
#else
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
    float sumf_d_gate = 0.0f;
    float sumf_m_gate = 0.0f;
#endif

#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        const half2 ds8 = bq8i->ds;
        const float d8 = __low2float(ds8);
        const int * q8 = (const int *) bq8i->qs + ((iqs/2)%4);
        const int u0 = q8[0];
        const int u1 = q8[4];
        // C6-Q4-MMVQ-FIX isum: min correction from the block's stored exact quantized sum (sum lane only).
        const float s8 = sum_lane ? d8 * float(q8_1_q4k_isum(ds8)) : 0.0f;

        const int dot0 = ggml_cuda_dp4a((v0 >> (4*i)) & 0x0F0F0F0F, u0, 0);
        const int dot1 = ggml_cuda_dp4a((v1 >> (4*i)) & 0x0F0F0F0F, u1, 0);
        const int dot0_gate = ggml_cuda_dp4a((v0_gate >> (4*i)) & 0x0F0F0F0F, u0, 0);
        const int dot1_gate = ggml_cuda_dp4a((v1_gate >> (4*i)) & 0x0F0F0F0F, u1, 0);
#if defined(__gfx90a__)
        const floatx2_t d8_packed = {d8, d8};
        const floatx2_t s8_packed = {s8, s8};
        const floatx2_t dot_packed = {
            float((dot0 + dot1) * sc[i]), float((dot0_gate + dot1_gate) * sc_gate[i])};
        const floatx2_t min_packed = {float(m[i]), float(m_gate[i])};
        sumf_d = __builtin_elementwise_fma(d8_packed, dot_packed, sumf_d);
        sumf_m = __builtin_elementwise_fma(s8_packed, min_packed, sumf_m);
#else
        sumf_d += d8 * ((dot0 + dot1) * sc[i]);
        sumf_m += s8 * m[i];
        sumf_d_gate += d8 * ((dot0_gate + dot1_gate) * sc_gate[i]);
        sumf_m_gate += s8 * m_gate[i];
#endif
    }

#if defined(__gfx90a__)
    union {
        half2 h;
        uint32_t u;
    } dm4_packed = {}, dm4_gate_packed = {};
    if ((threadIdx.x & 3) == 0) {
        dm4_packed.h = bq4_K->dm;
        dm4_gate_packed.h = bq4_K_gate->dm;
    }
    dm4_packed.u = __builtin_amdgcn_mov_dpp(dm4_packed.u, 0x00, 0xf, 0xf, false);
    dm4_gate_packed.u = __builtin_amdgcn_mov_dpp(dm4_gate_packed.u, 0x00, 0xf, 0xf, false);
    const float2 dm4 = __half22float2(dm4_packed.h);
    const float2 dm4_gate = __half22float2(dm4_gate_packed.h);
    return make_float2(
        dm4.x*sumf_d[0] - dm4.y*sumf_m[0],
        dm4_gate.x*sumf_d[1] - dm4_gate.y*sumf_m[1]);
#else
    const float2 dm4 = __half22float2(bq4_K->dm);
    const float2 dm4_gate = __half22float2(bq4_K_gate->dm);
    return make_float2(
        dm4.x*sumf_d - dm4.y*sumf_m,
        dm4_gate.x*sumf_d_gate - dm4_gate.y*sumf_m_gate);
#endif
}

struct q4_K_b4_weight {
    int q[2*QR4_K];
    int sc[QR4_K];
    int m[QR4_K];
    float2 dm;
};

static __device__ __forceinline__ q4_K_b4_weight load_q4_K_b4_weight(
        const block_q4_K * __restrict__ bq4_K, const int & iqs) {
    q4_K_b4_weight weight;

    const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
    const int q4_offset = 16 * bq8_offset + 4 * ((iqs/2)%4);
    const int * q4 = (const int *) (bq4_K->qs + q4_offset);
    const int v0 = q4[0];
    const int v1 = q4[4];

#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        weight.q[2*i + 0] = (v0 >> (4*i)) & 0x0F0F0F0F;
        weight.q[2*i + 1] = (v1 >> (4*i)) & 0x0F0F0F0F;
    }

    const uint16_t * scales = (const uint16_t *) bq4_K->scales;
    const int j = bq8_offset/2;
    uint32_t aux = 0;
#if defined(GGML_USE_HIP)
#if defined(__gfx90a__)
    if ((threadIdx.x & 3) == 0) {
#endif
        const int is = j & 1;
        const uint32_t s0 = scales[is + 0];
        const uint32_t s1 = scales[is + 2];
        const uint32_t s2 = scales[is + 4];
        const uint32_t s01 = __builtin_amdgcn_perm(s1, s0, 0x05040100);
        const uint32_t aux_low = s01 & 0x3f3f3f3f;
        const uint32_t aux_high = (__builtin_amdgcn_perm(s2 >> 4, s2, 0x05040100) & 0x0f0f0f0f) |
                                  ((s01 & 0xc0c0c0c0) >> 2);
        aux = j < 2 ? aux_low : aux_high;
#if defined(__gfx90a__)
    }
    aux = __builtin_amdgcn_mov_dpp(aux, 0x00, 0xf, 0xf, false);
#endif
#else
    uint16_t aux16[2];
    if (j < 2) {
        aux16[0] = scales[j+0] & 0x3f3f;
        aux16[1] = scales[j+2] & 0x3f3f;
    } else {
        aux16[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
        aux16[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j-0] & 0xc0c0) >> 2);
    }
    aux = uint32_t(aux16[0]) | (uint32_t(aux16[1]) << 16);
#endif

#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        weight.sc[i] = (aux >> (8*i)) & 0xff;
        weight.m[i] = (aux >> (8*(i + 2))) & 0xff;
    }
    weight.dm = __half22float2(bq4_K->dm);
    return weight;
}

static __device__ __forceinline__ float vec_dot_q4_K_q8_1_b4(
        const q4_K_b4_weight & weight, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
    const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
    const int q8_offset = (iqs/2)%4;
    const bool sum_lane = iqs % QI8_1 == 0;
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        const int * q8 = (const int *) bq8i->qs + q8_offset;
        const int dot = ggml_cuda_dp4a(
            weight.q[2*i + 1], q8[4], ggml_cuda_dp4a(weight.q[2*i + 0], q8[0], 0));
        const half2 ds8 = bq8i->ds;
        sumf_d += __low2float(ds8) * (dot * weight.sc[i]);
        if (sum_lane) {
            // Min correction from the same quantized activations and half-rounded scale as the dot:
            // the block's exact integer q8 sum, stored by quantize_q8_1 (C6-Q4-MMVQ-FIX isum).
            sumf_m += (__low2float(ds8) * float(q8_1_q4k_isum(ds8))) * weight.m[i];
        }
    }

    return weight.dm.x*sumf_d - weight.dm.y*sumf_m;
}

static bool ggml_cuda_log_mmvq_route_enabled() {
    static const bool enabled = []() {
        const char * s = getenv("GGML_CUDA_LOG_MMVQ_ROUTE");
        return s != nullptr && atoi(s) != 0;
    }();
    return enabled;
}

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA2) || defined(RDNA3_5)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_TURING && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        // EVL-02 Fix 3c (INK2-MMVQ-CDNA2-LOWQUANT-WPR-MAXB8): iq_apply_signs_hip + LDS grid lookup
        // doubles IQ2_*/IQ3_XXS MoE occupancy on gfx90a (124-128 -> <=62 VGPR, 4 -> 8 w/s). Raising
        // max batch 5 -> 8 keeps ALL Inkling-2-Mini MoE visits on mul_mat_vec_q_moe with HIP Graph
        // capture 100% ENABLED at DSpark n=8 verify!
        case GGML_TYPE_IQ2_S:   return 8;
        case GGML_TYPE_IQ2_XS:  return 8;
        case GGML_TYPE_IQ2_XXS: return 8;
        // #35g-gpu: #35f doubled IQ3_S MoE occupancy (4->8 w/s, 2.25x faster); raising max batch
        // 4->8 avoids padded J=16 MMQ on Q38FN's 94 IQ3_S MoE tensors during DFlash2 n=8 verify
        // while keeping mul_mat_vec_q_moe<IQ3_S, 2> at 58 VGPR / 2048 B LDS / 8 w/s.
        case GGML_TYPE_IQ3_S:   return 8;
        case GGML_TYPE_IQ3_XXS: return 8;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
bool ggml_cuda_mmvq_moe_split16_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MMVQ_MOE_SPLIT16");
        return e == nullptr || atoi(e) != 0; // C18: default ON (=0 disables)
    }();
    return on;
}

int ggml_cuda_mmvq_mmid_effective_max_batch(ggml_type type, int cc) {
    const int base = get_mmvq_mmid_max_batch(type, cc);
    if (base == MMVQ_MAX_BATCH_SIZE && ggml_cuda_mmvq_moe_split16_enabled()) {
        return MMVQ_MOE_SPLIT16_MAX_BATCH;
    }
    return base;
}

int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        if (cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    const auto log_decision = [type, cc, ne11](bool decision) {
        if (ggml_cuda_log_mmvq_route_enabled() && type == GGML_TYPE_Q8_0) {
            GGML_LOG_INFO("GGML_CUDA_MMVQ_ROUTE_DECISION type=%s cc=%d ne11=%" PRId64 " use_mmvq=%d\n",
                ggml_type_name(type), cc, ne11, decision ? 1 : 0);
        }
        return decision;
    };

    if (!ggml_is_quantized(type) || type == GGML_TYPE_TQ1_0) {
        return log_decision(false);
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return log_decision(ne11 <= 7);
                case GGML_TYPE_Q5_1:
                    return log_decision(ne11 <= 7);
                case GGML_TYPE_Q8_0:
                    return log_decision(ne11 <= 6);
                case GGML_TYPE_Q2_K:
                    return log_decision(ne11 <= 4);
                case GGML_TYPE_Q3_K:
                    return log_decision(ne11 <= 3);
                case GGML_TYPE_Q4_K:
                    return log_decision(ne11 <= 2);
                case GGML_TYPE_Q5_K:
                    return log_decision(ne11 <= 3);
                case GGML_TYPE_Q6_K:
                    return log_decision(ne11 <= 4);
                case GGML_TYPE_IQ1_S:
                    return log_decision(ne11 <= 5);
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return log_decision(ne11 <= 6);
                default:
                    return log_decision(ne11 <= MMVQ_MAX_BATCH_SIZE);
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return log_decision(ne11 <= 5);
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q5_K:
                return log_decision(ne11 <= 3);
            // akm-gfx90a-kq-mmvq-route-m5-8: K-quant / IQ4 / IQ3_S at ne11 5..8 (the DFlash2
            // verify width) previously ran the mul_mat_vec_q<type,5..8> cells (1 warp, 2 rows,
            // 112-128 VGPR, ~54 VMEM instr per 8 B of Q4_K): 9-15% of HBM roofline on the
            // 2026-10-03 rocprof, vs 23-31% for the same matrices on MMQ at ne11=16. Switch to
            // MMQ at ne11>=5, matching Q8_0. ne11<=4 is unchanged (not profiled).
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_IQ3_S:
            case GGML_TYPE_MXFP4:
                return log_decision(ne11 <= 4);
            // akm-cdna2-q8-b4-mmvq-route: route Q8_0 at ne11<=4 (MTP verify width) through the
            // ncols_dst<=4 mul_mat_vec_q templates instead of mul_mat_q. At ne11=4 MMQ pads to
            // J=8 and runs occupancy-1 128-row stream-k tiles for 4 real columns, leaving the
            // dec-b4 surface at ~29% of HBM bandwidth; the multi-column MMVQ shares each weight
            // read across 4 register accumulators. ne11>=5 stays on MMQ (the July crossover).
            case GGML_TYPE_Q8_0:
                return log_decision(ne11 <= 4);
            default:
                return log_decision(ne11 <= MMVQ_MAX_BATCH_SIZE);
        }
    }
    return log_decision(ne11 <= MMVQ_MAX_BATCH_SIZE);
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(
        ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool fixed_1536_cdna2 = false,
        bool eight_warp_q8_cdna2 = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        if (ncols_dst == 1 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) && fixed_1536_cdna2) {
            return 4;
        }
        // CDNA2 single-stream experiment (mi210-q8-dequant handoff, lever 2/3): batch-1 Q8_0 GEMV is
        // achieved-BW/occupancy-limited at nwarps=2 (128 thr/block). Raise warps-per-block to put more
        // weight-load requests in flight (Little's law). RDNA4 already uses nwarps=8 for Q8_0. Same
        // dp4a math, but the fp cross-warp reduction is split more ways, so numerically-valid-not-
        // bit-exact (test-backend-ops MUL_MAT 1103/1103 pass). Measured +4.6% (28.99->30.32 t/s, 27B
        // Q8) single-stream tg128; nwarps=4 beat 2 (baseline). nwarps=8 was rejected only at
        // rows_per_cuda_block=1, where each row's cross-warp reduction overhead grows with nwarps.
        // akm-cdna2-q8-b1-eight-warp-four-row: nwarps=8 is confined to the CDNA2 dense bs=1 Q8_0
        // four-row small_k cell. The caller passes eight_warp_q8_cdna2=true only at the four-row
        // forcing site in mul_mat_vec_q_switch_ncols_dst (cc == CDNA2 && !has_ids && nrows_x % 4 == 0),
        // so every other route on this shared GCN/CDNA table keeps nwarps=4 and its existing
        // geometry: non-small_k fallbacks, MUL_MAT_ID/has_ids launches, shape-triggered small_k,
        // and other GCN/CDNA architectures. With the four-row CTA (akm-cdna2-q8-b1-four-row-cta)
        // holding rows_per_cuda_block=rows_per_thread=4 via calc_rows_per_block, the per-row
        // cross-warp reduction is paid once per 4 rows and is unchanged, so nwarps=8 only widens
        // the k-split (160 Q8_0 blocks/row at ne00=5120: 3 k-loop iters of 64 blocks -> 2 of 128).
        if (ncols_dst == 1 && type == GGML_TYPE_Q8_0) {
            return eight_warp_q8_cdna2 ? 8 : 4;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    // akm-cdna2-q8-b4-y-stream-amortize: at ncols_dst=4 the 4-column Q8_1 activation row does not
    // depend on the row index, so each block re-reads it from L2/L1 once per row group. 4 rows per
    // block halves that y re-read traffic versus 2 (y ~1.06x of the weight bytes at 4 rows vs
    // ~2.1x at 2), raising the kernel's L2 read ceiling toward the ncols_dst=1 kernel's. GCN
    // (CDNA2) only; the small_k instantiation keeps rows_per_cuda_block=2 as the host-side
    // fallback for row counts that are not multiples of 4.
    if (table_id == MMVQ_PARAMETERS_GCN && type == GGML_TYPE_Q8_0 && ncols_dst == 4 && !small_k) {
        return 4;
    }
    // akm-cdna2-q8-b1-eight-warp-four-row: for the Q8_0 bs=1 small_k cell, rows-per-CTA stays 4 (4
    // value chains per thread, 8 with the fused GLU gate chain) regardless of nwarps: only the
    // k-split widens to 8 warps on the CDNA2 dense four-row route (see calc_nwarps
    // eight_warp_q8_cdna2). rpb==nwarps would make rows_per_thread 8 and rows_per_cuda_block 8,
    // changing the epilogue geometry this cell's keeps depend on. For every route where
    // eight_warp_q8_cdna2 is false, nwarps is 4 and this returns the same 4 the generic
    // 'small_k ? nwarps : 1' clause below would.
    if (table_id == MMVQ_PARAMETERS_GCN && type == GGML_TYPE_Q8_0 && ncols_dst == 1 && small_k) {
        return 4;
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING) {
        switch (ncols_dst) {
            case 1:
                return small_k ? nwarps : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// ============================================================================================
// CDNA2 (gfx90a) batch-1 Q8_0 GEMV: async weight-prefetch / LDS double-buffering.
//   Experimental — mi210-q8-dequant handoff, converged do-first lever. All numbers OBSERVATIONS.
//   Premise: the Q8_0 GEMV is already int8-native (dp4a); the 47->62% roofline gap is a batch-1
//   memory-level-parallelism wall, not a dequant-compute gap. Lever: software-pipeline the next
//   weight tile's global->LDS DMA under the current tile's dp4a to keep more HBM requests in
//   flight (Little's law). Uses the MUBUF direct-to-LDS path (llvm.amdgcn.raw.buffer.load.lds,
//   supported on gfx9/CDNA2) — NOT __builtin_amdgcn_global_load_lds (gfx940-gated, mis-encodes
//   on gfx90a). CP_ASYNC_AVAILABLE is CUDA-only, so there is no cp.async on the AMD path today.
//   Gated to Q8_0 + ncols_dst==1 + dense(ids==null) + no-fusion + CDNA2; every other path is
//   byte-identical. Runtime-selected by GGML_CUDA_Q8_PREFETCH (0=off, 1=on cached, 2=on SLC).
// ============================================================================================
#if defined(GGML_USE_HIP)
#define Q8_LDS_PREFETCH_COMPILED 1

typedef int __attribute__((ext_vector_type(4))) q8pf_i32x4_t;

// gfx9 raw buffer resource (V#): [base:64][num_records:32][cfg:32].
// cfg = 0x00020000 for __gfx9__/CDNA per CK ck.hpp:76-77 (CK_BUFFER_RESOURCE_3RD_DWORD).
static __device__ __forceinline__ q8pf_i32x4_t q8pf_make_rsrc(const void * base, uint32_t num_bytes) {
    union { q8pf_i32x4_t v; struct { const void * p; uint32_t range; uint32_t cfg; } s; } u;
    u.s.p     = base;
    u.s.range = num_bytes;
    u.s.cfg   = 0x00020000u;
    return u.v;
}

// LLVM intrinsic: global->LDS DMA, one DWORD per lane, bypasses VGPRs.
// args: (rsrc, lds_ptr[addrspace 3], size, voffset, soffset, imm_offset, aux/cachepolicy)
__device__ void q8pf_raw_buffer_load_lds(
    q8pf_i32x4_t rsrc, __attribute__((address_space(3))) uint32_t * lds_ptr,
    int size, int voffset, int soffset, int offset, int aux) __asm("llvm.amdgcn.raw.buffer.load.lds");

// One CUDA block = one output row (rows_per_cuda_block == 1). nwarps warps * 64 lanes.
// WAUX: cachepolicy for the weight DMA (0 = default-cached, 2 = SLC/streaming-nontemporal).
template <int nwarps, int WAUX>
__launch_bounds__(nwarps*64, 1)
static __global__ void mul_mat_vec_q8_0_prefetch(
        const void * __restrict__ vx_ptr, const void * __restrict__ vy_ptr, float * __restrict__ dst_ptr,
        const uint32_t ncols_x, const uint32_t stride_row_x, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int warp_size    = 64;
    constexpr int qk           = QK8_0;                        // 32
    constexpr int qi           = QI8_0;                        // 8
    constexpr int vdr          = VDR_Q8_0_Q8_1_MMVQ;           // 2
    constexpr int nthreads     = nwarps*warp_size;             // 256 for nwarps=4
    constexpr int blk_per_iter = vdr*nthreads/qi;              // 64
    constexpr int tile_bytes   = blk_per_iter*(int)sizeof(block_q8_0);  // 64*34 = 2176
    constexpr int tile_dwords  = tile_bytes/4;                 // 544
    constexpr int n_passes     = (tile_dwords + nthreads - 1)/nthreads; // 3
    constexpr int grp          = qi/vdr;                       // 4

    const int tid  = warp_size*threadIdx.y + threadIdx.x;      // 0..nthreads-1
    const int row0 = blockIdx.x;                               // rows_per_cuda_block == 1

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y   = channel_dst;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    ggml_cuda_pdl_sync();

    const int blocks_per_row_x = ncols_x / qk;
    const int n_iter = (blocks_per_row_x + blk_per_iter - 1) / blk_per_iter;

    // weight row base; buffer resource bounded to this row's byte extent so a partial last tile
    // reads 0 for out-of-range dwords (they are never consumed — guarded below).
    const block_q8_0 * x_row = (const block_q8_0 *) vx_ptr
        + sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;
    // block_q8_0 is 34 B (not DWORD-aligned): round the buffer num_records UP to a DWORD so the
    // last block's final straddling DWORD is in-bounds (else HW zeroes it -> qs[30..31] corrupt).
    // The extra <=3 B are read into LDS but never consumed (guard: gblock < blocks_per_row_x).
    const uint32_t row_bytes = (uint32_t) blocks_per_row_x * (uint32_t) sizeof(block_q8_0);
    const q8pf_i32x4_t rsrc = q8pf_make_rsrc(x_row, (row_bytes + 3u) & ~3u);

    // activation vector base (block_q8_1); default-cached (temporal reuse across rows).
    const block_q8_1 * y = (const block_q8_1 *) vy_ptr + sample_y*stride_sample_y + channel_y*stride_channel_y;

    __shared__ uint32_t lds_w[2][tile_dwords];

    auto dma_tile = [&](int it, int buf) {
        __attribute__((address_space(3))) uint32_t * lds_base =
            (__attribute__((address_space(3))) uint32_t *) &lds_w[buf][0];
        const uint32_t byte_base = (uint32_t) it * (uint32_t) tile_bytes;
#pragma unroll
        for (int p = 0; p < n_passes; ++p) {
            const int d = p*nthreads + tid;
            if (d < tile_dwords) {
                q8pf_raw_buffer_load_lds(rsrc, lds_base + d, 4, (int)(byte_base + (uint32_t) d * 4u), 0, 0, WAUX);
            }
        }
    };

    dma_tile(0, 0); // prologue: issue tile 0

    const int g0  = tid / grp;              // local block index within tile
    const int kqs = vdr * (tid % grp);      // 0,2,4,6

    float acc = 0.0f;
    for (int it = 0; it < n_iter; ++it) {
        // drain this lane's outstanding vmem (current tile DMA + prev consume's y-loads),
        // then a scheduling barrier (MANDATORY — else the compiler hoists the LDS consumer
        // above the wait) and a block barrier so all lanes see the whole tile in LDS.
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();

        // issue the next tile so its DMA overlaps the current tile's compute below.
        if (it + 1 < n_iter) {
            dma_tile(it + 1, (it + 1) & 1);
        }
        __builtin_amdgcn_sched_barrier(0);

        const int gblock = it*blk_per_iter + g0;
        if (gblock < blocks_per_row_x) {
            const block_q8_0 * wb =
                (const block_q8_0 *) ((const char *) &lds_w[it & 1][0] + g0*(int) sizeof(block_q8_0));
            int v[vdr];
            int u[vdr];
#pragma unroll
            for (int i = 0; i < vdr; ++i) {
                v[i] = get_int_b2(wb->qs, kqs + i);       // weights from LDS
                u[i] = get_int_b4(y[gblock].qs, kqs + i); // activation from global (cached)
            }
            acc += vec_dot_q8_0_q8_1_impl<float, vdr>(v, u, wb->d, __low2half(y[gblock].ds));
        }
    }

    // cross-warp reduction (rows_per_cuda_block == 1), identical structure to mul_mat_vec_q.
    __shared__ float tmp_shared[nwarps > 1 ? nwarps-1 : 1][warp_size];
    if (threadIdx.y > 0) {
        tmp_shared[threadIdx.y-1][threadIdx.x] = acc;
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int l = 0; l < nwarps-1; ++l) {
        acc += tmp_shared[l][threadIdx.x];
    }
    acc = warp_reduce_sum<warp_size, true>(acc);

    if (threadIdx.x == 0) {
        dst_ptr[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0] = acc;
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, dst_ptr, ncols_x, stride_row_x, stride_col_dst, channel_ratio,
        stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio,
        stride_sample_x, stride_sample_y, stride_sample_dst);
    NO_DEVICE_CODE;
#endif // __HIP_DEVICE_COMPILE__ && CDNA2
}
#endif // GGML_USE_HIP

#if defined(GGML_USE_HIP)
static bool ggml_hip_mmvq_w33s_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_HIP_MMVQ_W33S");
        return value == nullptr || atoi(value) != 0; // Wave 33S-v2: default ON (=0 disables)
    }();
    return enabled;
}

// One row per CTA increases the grid for short projections without changing the K partition.
template <int ncols_dst>
__launch_bounds__((ncols_dst == 1 ? 8 : 2) * 64, 1)
static __global__ void mul_mat_vec_q8_0_w33s(
        const void * vx, const void * vy, float * dst, const uint32_t ncols_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    constexpr int nwarps = ncols_dst == 1 ? 8 : 2;
    constexpr int vdr = ncols_dst == 1 ? 4 : VDR_Q8_0_Q8_1_MMVQ;
    constexpr int qi = QI8_0;
    constexpr int blocks_per_iter = vdr * nwarps * 64 / qi;
    const int tid = 64 * threadIdx.y + threadIdx.x;
    const int kqs = vdr * (tid % (qi/vdr));
    const int row = blockIdx.x;
    ggml_cuda_pdl_sync();
    const block_q8_0 * x = (const block_q8_0 *) vx +
        fastdiv(blockIdx.z, sample_ratio) * stride_sample_x +
        fastdiv(blockIdx.y, channel_ratio) * stride_channel_x + row * stride_row_x;
    const block_q8_1 * y = (const block_q8_1 *) vy +
        blockIdx.z * stride_sample_y + blockIdx.y * stride_channel_y;
    float tmp[ncols_dst] = {};
    for (int kbx = tid / (qi/vdr); kbx < ncols_x / QK8_0; kbx += blocks_per_iter) {
        int v[vdr];
#pragma unroll
        for (int l = 0; l < vdr; ++l) {
            v[l] = get_int_b2(x[kbx].qs, kqs + l);
        }
        const float dx = x[kbx].d;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const block_q8_1 * yb = y + j * stride_col_y + kbx;
            int u[vdr];
#pragma unroll
            for (int l = 0; l < vdr; ++l) {
                u[l] = get_int_b4(yb->qs, kqs + l);
            }
            tmp[j] += vec_dot_q8_0_q8_1_impl<float, vdr>(v, u, dx, __low2half(yb->ds));
        }
    }

    __shared__ float partial[nwarps - 1][ncols_dst][64];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            partial[threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int l = 0; l < nwarps - 1; ++l) {
            tmp[j] += partial[l][j][threadIdx.x];
        }
#if defined(__gfx90a__)
        if constexpr (ncols_dst == 1) {
            // Match the four-row cell's DPP tree and result lane, including FP32 addition order.
            tmp[j] = reduce_q6_K_wave_gfx90a(tmp[j]);
        } else
#endif
        {
            tmp[j] = warp_reduce_sum<64>(tmp[j]);
        }
        if (threadIdx.x == (ncols_dst == 1 ? 63 : 0)) {
            dst[blockIdx.z * stride_sample_dst + blockIdx.y * stride_channel_dst +
                j * stride_col_dst + row] = tmp[j];
        }
    }
}
#endif // GGML_USE_HIP

// SwiGLU of one row. limit > 0: the gate is capped at limit and up is clamped to [-limit, limit] first.
// The gate comparison keeps a NaN gate a NaN, as the unfused chain does.
static __device__ __forceinline__ float mmvq_swiglu(float up, float gate, const float limit) {
    if (limit > 0.0f) {
        gate = gate > limit ? limit : gate;
        up   = fminf(fmaxf(up, -limit), limit);
    }
    return up * ggml_cuda_op_silu_single(gate);
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, int ncols_x_fixed = 0,
          bool gate_only_swiglu = false, bool bias_only = false, bool eight_warp_q8_cdna2 = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), ncols_x_fixed == 1536, eight_warp_q8_cdna2)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    static_assert(!gate_only_swiglu || has_fusion, "gate-only SwiGLU requires fusion");
    static_assert(!bias_only || (has_fusion && type == GGML_TYPE_Q4_K), "bias-only fusion requires Q4_K");
    static_assert(!bias_only || !gate_only_swiglu, "bias-only fusion and gate-only SwiGLU are mutually exclusive");
    static_assert(ncols_x_fixed == 0 ||
        (ncols_x_fixed == 1536 && ncols_dst == 1 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K)),
        "fixed-width MMVQ specialization is only available for Q4_K/Q6_K batch-1 at 1536 columns");
    static_assert(!eight_warp_q8_cdna2 || (type == GGML_TYPE_Q8_0 && ncols_dst == 1 && small_k),
        "eight-warp Q8_0 geometry is only valid for the bs=1 small_k instantiation");

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    // akm-cdna2-q8-b1-singlepass-vdr4: the CDNA2 dense bs=1 Q8_0 four-row cell
    // (eight_warp_q8_cdna2, 512-thread CTA, rows_per_thread=4) runs its k-loop at vdr=4 instead
    // of 2, so blocks_per_iter = vdr*nwarps*warp_size/qi = 4*8*64/8 = 256 >= 160 (the Q8_0
    // blocks of a 5120-wide row) and the whole row is consumed in one k-pass. The vdr=2 second
    // pass only covered the 32-block remainder with 128 of 512 lanes live while 384 lanes spun
    // on loop control; vdr=4 halves the per-row loop trips and parks 192 lanes once from the
    // start instead. Per-thread dp4a width doubles 2->4 and threads per 32-int8 block halve
    // (qi/vdr 4->2), so the per-block f32 scale application regroups 4 threads to 2: results
    // are numerically-valid-not-bit-exact, same class as the eight-warp nwarps=8 keep. Confined
    // to this cell: eight_warp_q8_cdna2 is host-gated to the CDNA2 dense bs=1 Q8_0 route with
    // nrows_x % 4 == 0 (forcing site in mul_mat_vec_q_switch_ncols_dst), so dec-b* wide batch,
    // has_ids, shape-triggered small_k and non-CDNA2 routes all keep vdr=2, and rows with
    // blocks_per_row_x > 256 remain multi-pass at any vdr.
#if defined(GGML_USE_HIP)
    constexpr bool mxfp4_vdr4_hip = (type == GGML_TYPE_MXFP4 && ncols_dst == 1);
#else
    constexpr bool mxfp4_vdr4_hip = false;
#endif
    constexpr int vdr = (eight_warp_q8_cdna2 || mxfp4_vdr4_hip) ? 4 : get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, ncols_x_fixed == 1536, eight_warp_q8_cdna2);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#if defined(CDNA2)
    constexpr bool halfwave_rows = type == GGML_TYPE_Q4_K && ncols_dst == 1 && small_k && nwarps >= 2;
#else
    constexpr bool halfwave_rows = false;
#endif
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps) *
        (halfwave_rows ? 2 : 1);
    constexpr int rows_per_thread = halfwave_rows ? 1 : rows_per_cuda_block;
    constexpr int reduction_width = halfwave_rows ? warp_size/2 : warp_size;
    constexpr int k_part_count = halfwave_rows ? 2 : 1;
#if defined(__gfx90a__)
    constexpr bool dpp_halfwave_reduce = halfwave_rows && ncols_x_fixed == 1536;
    constexpr bool dpp_q6_K_reduce =
        type == GGML_TYPE_Q6_K && ncols_dst == 1 && ncols_x_fixed == 1536 && rows_per_thread == 1;
    // akm-cdna2-q8-b1-dpp-final-reduce: the CDNA2 dense bs=1 Q8_0 small_k CTA (rows_per_cuda_block
    // = rows_per_thread = 4; the k-split is nwarps=8 on the eight_warp_q8_cdna2 route of
    // akm-cdna2-q8-b1-eight-warp-four-row and nwarps=4 everywhere else) reduces each row over the
    // full 64 lanes of warp 0 after the tmp_shared cross-warp sum; the four per-row butterflies
    // (plus the four fused gate rows) become interleaved DPP trees that deposit all totals on
    // lane warp_size-1.
    constexpr bool dpp_q8_0_quadrow_reduce =
        type == GGML_TYPE_Q8_0 && ncols_dst == 1 && rows_per_thread == 4;
#else
    constexpr bool dpp_halfwave_reduce = false;
    constexpr bool dpp_q6_K_reduce = false;
    constexpr bool dpp_q8_0_quadrow_reduce = false;
#endif
    constexpr int result_lane = dpp_halfwave_reduce ? reduction_width - 1 :
        (dpp_q6_K_reduce || dpp_q8_0_quadrow_reduce) ? warp_size - 1 : 0;

    [[maybe_unused]] constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
#if defined(GGML_USE_HIP)
    [[maybe_unused]] uint32_t * s_iq3s_grid = nullptr;
    if constexpr (type == GGML_TYPE_IQ3_S) {
        __shared__ uint32_t iq3s_grid_lds[512];
        constexpr int nthreads_lds = nwarps * warp_size;
#pragma unroll
        for (int g = tid; g < 512; g += nthreads_lds) {
            iq3s_grid_lds[g] = iq3s_grid[g];
        }
        __syncthreads();
        s_iq3s_grid = iq3s_grid_lds;
    }
#endif
    const     int lane = halfwave_rows ? threadIdx.x % reduction_width : threadIdx.x;
    const     int k_tid_base = halfwave_rows ? lane : tid;
    const     int row = halfwave_rows ? 2*threadIdx.y + threadIdx.x/reduction_width : 0;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x_fixed == 0 ? ncols_x / qk : ncols_x_fixed / qk;
    constexpr int blocks_per_iter = vdr * (halfwave_rows ? 1 : nwarps)*warp_size / qi;

    const uint32_t channel_dst = blockIdx.y;

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    channel_x  = ncols_dst == 1 && ids ? ids[channel_dst]                     : fastdiv(channel_dst, channel_ratio);
    if (static_cast<int32_t>(channel_x) < 0) {
        zero_mmid_row(dst + blockIdx.z*stride_sample_dst + channel_dst*stride_channel_dst, stride_col_dst);
        return;
    }
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    sample_dst = blockIdx.z;

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;

    if constexpr (bias_only) {
        x_bias = (const float *) fusion.x_bias;
    } else if constexpr (gate_only_swiglu) {
        vgate = fusion.gate;
    } else if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (bias_only) {
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (lane >= result_lane && lane < result_lane + rows_per_thread &&
            (halfwave_rows || threadIdx.y == 0) &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + row + lane - result_lane) < stride_col_dst)) {
            x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                x_biases[j] = x_bias[j * stride_col_dst + row + lane - result_lane];
            }
        }
    } else if constexpr (has_fusion && !gate_only_swiglu) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (lane >= result_lane && lane < result_lane + rows_per_thread &&
            (halfwave_rows || threadIdx.y == 0) &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + row + lane - result_lane) < stride_col_dst)) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + row + lane - result_lane];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + row + lane - result_lane];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_thread][k_part_count] = {{{0.0f}}};
    float tmp_gate[ncols_dst][rows_per_thread][k_part_count] = {{{0.0f}}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    constexpr bool converged_q4_K_dual =
        type == GGML_TYPE_Q4_K && ncols_dst == 1 && small_k && gate_only_swiglu;
    const bool row_in_bounds = !halfwave_rows || uint32_t(row0 + row) < stride_col_dst;
    if (row_in_bounds || converged_q4_K_dual) {
#pragma unroll
        for (int k_part = 0; k_part < k_part_count; ++k_part) {
            const int k_tid = k_tid_base + k_part*reduction_width;
            const int kbx0 = k_tid / (qi/vdr);
            if constexpr (ncols_x_fixed != 0) {
                constexpr int fixed_blocks_per_row_x = ncols_x_fixed / qk;
                constexpr int kbx_iters = (fixed_blocks_per_row_x + blocks_per_iter - 1) / blocks_per_iter;
#pragma unroll
                for (int kbx_iter = 0; kbx_iter < kbx_iters; ++kbx_iter) {
                    const int kbx = kbx0 + kbx_iter*blocks_per_iter;
                    if (kbx >= fixed_blocks_per_row_x) {
                        continue;
                    }
                    const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

                    // x block quant index when casting the quants to int
                    [[maybe_unused]] const int kqs = vdr * (k_tid % (qi/vdr));

#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                        for (int i = 0; i < rows_per_thread; ++i) {
                            const int row_i = converged_q4_K_dual && !row_in_bounds ? 0 : row + i;
                            const int kbx_row = kbx_offset + row_i*stride_row_x + kbx;
                            if constexpr (converged_q4_K_dual) {
                                const float2 dots = vec_dot_q4_K_q8_1_dual(
                                    vx, vgate, &y[j*stride_col_y + kby], kbx_row, kqs);
                                if (row_in_bounds) {
                                    tmp[j][i][k_part] += dots.x;
                                    tmp_gate[j][i][k_part] += dots.y;
                                }
                            } else {
                                tmp[j][i][k_part] += vec_dot_q_cuda(vx, &y[j*stride_col_y + kby], kbx_row, kqs);
                                if constexpr (gate_only_swiglu) {
                                    tmp_gate[j][i][k_part] += vec_dot_q_cuda(vgate, &y[j*stride_col_y + kby], kbx_row, kqs);
                                } else if constexpr (has_fusion && !bias_only) {
                                    if (use_gate) {
                                        tmp_gate[j][i][k_part] += vec_dot_q_cuda(vgate, &y[j*stride_col_y + kby], kbx_row, kqs);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                    const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

                    // x block quant index when casting the quants to int
                    [[maybe_unused]] const int kqs = vdr * (k_tid % (qi/vdr));

                    if constexpr (type == GGML_TYPE_Q4_K && ncols_dst == 4 && !has_fusion) {
#pragma unroll
                        for (int i = 0; i < rows_per_thread; ++i) {
                            const int kbx_row = kbx_offset + (row + i)*stride_row_x + kbx;
                            const q4_K_b4_weight weight = load_q4_K_b4_weight(
                                (const block_q4_K *) vx + kbx_row, kqs);
#pragma unroll
                            for (int j = 0; j < ncols_dst; ++j) {
                                tmp[j][i][k_part] += vec_dot_q4_K_q8_1_b4(
                                    weight, &y[j*stride_col_y + kby], kqs);
                            }
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                            for (int i = 0; i < rows_per_thread; ++i) {
                                const int row_i = converged_q4_K_dual && !row_in_bounds ? 0 : row + i;
                                const int kbx_row = kbx_offset + row_i*stride_row_x + kbx;
                                if constexpr (converged_q4_K_dual) {
                                    const float2 dots = vec_dot_q4_K_q8_1_dual(
                                        vx, vgate, &y[j*stride_col_y + kby], kbx_row, kqs);
                                    if (row_in_bounds) {
                                        tmp[j][i][k_part] += dots.x;
                                        tmp_gate[j][i][k_part] += dots.y;
                                    }
                                } else if constexpr (eight_warp_q8_cdna2) {
                                    // vdr=4 cell: vec_dot_q8_0_q8_1 bakes vdr=2 into its loads, so
                                    // load v/u at this kernel's vdr and apply the impl directly
                                    // (same pattern as the mul_mat_vec_q8_0_prefetch loop above)
                                    const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby];
                                    const block_q8_0 * bq8_0 = (const block_q8_0 *) vx + kbx_row;
#if defined(GGML_USE_HIP)
                                    using q8_i32x4_t = __attribute__((ext_vector_type(4))) int;
                                    q8_i32x4_t v;
                                    __builtin_memcpy(&v, bq8_0->qs + 4*kqs, sizeof(v));
#else
                                    int v[vdr];
#pragma unroll
                                    for (int l = 0; l < vdr; ++l) {
                                        v[l] = get_int_b2(bq8_0->qs, kqs + l);
                                    }
#endif
                                    int u[vdr];
#pragma unroll
                                    for (int l = 0; l < vdr; ++l) {
                                        u[l] = get_int_b4(bq8_1->qs, kqs + l);
                                    }
                                    tmp[j][i][k_part] += vec_dot_q8_0_q8_1_impl<float, vdr>(
                                        (const int *) &v, u, bq8_0->d, __low2half(bq8_1->ds));
                                    if constexpr (has_fusion && !bias_only) {
                                        if (use_gate) {
                                            const block_q8_0 * gq8_0 = (const block_q8_0 *) vgate + kbx_row;
#if defined(GGML_USE_HIP)
                                            q8_i32x4_t gv;
                                            __builtin_memcpy(&gv, gq8_0->qs + 4*kqs, sizeof(gv));
#else
                                            int gv[vdr];
#pragma unroll
                                            for (int l = 0; l < vdr; ++l) {
                                                gv[l] = get_int_b2(gq8_0->qs, kqs + l);
                                            }
#endif
                                            tmp_gate[j][i][k_part] += vec_dot_q8_0_q8_1_impl<float, vdr>(
                                                (const int *) &gv, u, gq8_0->d, __low2half(bq8_1->ds));
                                        }
                                    }
#if defined(GGML_USE_HIP)
                                } else if constexpr (mxfp4_vdr4_hip) {
                                    tmp[j][i][k_part] += vec_dot_mxfp4_q8_1_vdr4(vx, &y[j*stride_col_y + kby], kbx_row);
                                    if constexpr (gate_only_swiglu) {
                                        tmp_gate[j][i][k_part] += vec_dot_mxfp4_q8_1_vdr4(vgate, &y[j*stride_col_y + kby], kbx_row);
                                    } else if constexpr (has_fusion && !bias_only) {
                                        if (use_gate) {
                                            tmp_gate[j][i][k_part] += vec_dot_mxfp4_q8_1_vdr4(vgate, &y[j*stride_col_y + kby], kbx_row);
                                        }
                                    }
                                } else if constexpr (type == GGML_TYPE_IQ3_S) {
                                    tmp[j][i][k_part] += vec_dot_iq3_s_q8_1_grid(vx, &y[j*stride_col_y + kby], kbx_row, kqs, s_iq3s_grid);
                                    if constexpr (gate_only_swiglu) {
                                        tmp_gate[j][i][k_part] += vec_dot_iq3_s_q8_1_grid(vgate, &y[j*stride_col_y + kby], kbx_row, kqs, s_iq3s_grid);
                                    } else if constexpr (has_fusion && !bias_only) {
                                        if (use_gate) {
                                            tmp_gate[j][i][k_part] += vec_dot_iq3_s_q8_1_grid(vgate, &y[j*stride_col_y + kby], kbx_row, kqs, s_iq3s_grid);
                                        }
                                    }
#endif
                                } else {
                                    tmp[j][i][k_part] += vec_dot_q_cuda(vx, &y[j*stride_col_y + kby], kbx_row, kqs);
                                    if constexpr (gate_only_swiglu) {
                                        tmp_gate[j][i][k_part] += vec_dot_q_cuda(vgate, &y[j*stride_col_y + kby], kbx_row, kqs);
                                    } else if constexpr (has_fusion && !bias_only) {
                                        if (use_gate) {
                                            tmp_gate[j][i][k_part] += vec_dot_q_cuda(vgate, &y[j*stride_col_y + kby], kbx_row, kqs);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if constexpr (halfwave_rows) {
        tmp[0][0][0] += tmp[0][0][1];
        if constexpr (gate_only_swiglu) {
            tmp_gate[0][0][0] += tmp_gate[0][0][1];
        } else if constexpr (has_fusion && !bias_only) {
            if (use_gate) {
                tmp_gate[0][0][0] += tmp_gate[0][0][1];
            }
        }
    } else if constexpr (nwarps > 1 || type != GGML_TYPE_IQ3_S) {
        __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_thread][warp_size];
        [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && !bias_only && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_thread][warp_size];

        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_thread; ++i) {
                    tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i][0];
                    if constexpr (gate_only_swiglu) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i][0];
                    } else if constexpr (has_fusion && !bias_only) {
                        if (use_gate) {
                            tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i][0];
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }

        // sum up partial sums
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_thread; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i][0] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (gate_only_swiglu) {
                        tmp_gate[j][i][0] += tmp_shared_gate[l][j][i][threadIdx.x];
                    } else if constexpr (has_fusion && !bias_only) {
                        if (use_gate) {
                            tmp_gate[j][i][0] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }
            }
        }
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

#if defined(__gfx90a__)
    if constexpr (dpp_q8_0_quadrow_reduce) {
        // akm-cdna2-q8-b1-dpp-final-reduce: batch the rows_per_thread rows' final 64-lane
        // reductions as interleaved DPP trees (four, or eight with the fused gate rows); each
        // tree deposits its total on lane result_lane = warp_size-1, which stores all rows
        // below. The interleaved chains supply gfx90a's two DPP wait states, so no s_nop
        // padding is needed between stages. Only fp32 summation order inside a row changes.
        if constexpr (gate_only_swiglu) {
            reduce_q8_0_quadrow_gfx90a(
                tmp[0][0][0], tmp[0][1][0], tmp[0][2][0], tmp[0][3][0],
                tmp_gate[0][0][0], tmp_gate[0][1][0], tmp_gate[0][2][0], tmp_gate[0][3][0]);
        } else if constexpr (has_fusion && !bias_only) {
            if (use_gate) {
                reduce_q8_0_quadrow_gfx90a(
                    tmp[0][0][0], tmp[0][1][0], tmp[0][2][0], tmp[0][3][0],
                    tmp_gate[0][0][0], tmp_gate[0][1][0], tmp_gate[0][2][0], tmp_gate[0][3][0]);
            } else {
                reduce_q8_0_quadrow_gfx90a(tmp[0][0][0], tmp[0][1][0], tmp[0][2][0], tmp[0][3][0]);
            }
        } else {
            reduce_q8_0_quadrow_gfx90a(tmp[0][0][0], tmp[0][1][0], tmp[0][2][0], tmp[0][3][0]);
        }
    }
#endif // defined(__gfx90a__)

    // finish the per-row reduction and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_thread; ++i) {
#if defined(__gfx90a__)
            if constexpr (dpp_halfwave_reduce) {
                if constexpr (gate_only_swiglu) {
                    reduce_q4_K_halfwave_gfx90a(tmp[j][i][0], tmp_gate[j][i][0]);
                } else if constexpr (has_fusion && !bias_only) {
                    if (use_gate) {
                        reduce_q4_K_halfwave_gfx90a(tmp[j][i][0], tmp_gate[j][i][0]);
                    } else {
                        tmp[j][i][0] = reduce_q4_K_halfwave_gfx90a(tmp[j][i][0]);
                    }
                } else {
                    tmp[j][i][0] = reduce_q4_K_halfwave_gfx90a(tmp[j][i][0]);
                }
            } else if constexpr (dpp_q6_K_reduce) {
                if constexpr (gate_only_swiglu) {
                    reduce_q6_K_wave_gfx90a(tmp[j][i][0], tmp_gate[j][i][0]);
                } else if constexpr (has_fusion && !bias_only) {
                    if (use_gate) {
                        reduce_q6_K_wave_gfx90a(tmp[j][i][0], tmp_gate[j][i][0]);
                    } else {
                        tmp[j][i][0] = reduce_q6_K_wave_gfx90a(tmp[j][i][0]);
                    }
                } else {
                    tmp[j][i][0] = reduce_q6_K_wave_gfx90a(tmp[j][i][0]);
                }
            } else if constexpr (dpp_q8_0_quadrow_reduce) {
                // all rows were reduced together in the batched block above
            } else
#endif // defined(__gfx90a__)
            {
                tmp[j][i][0] = warp_reduce_sum<reduction_width>(tmp[j][i][0]);
                if constexpr (gate_only_swiglu) {
                    tmp_gate[j][i][0] = warp_reduce_sum<reduction_width>(tmp_gate[j][i][0]);
                } else if constexpr (has_fusion && !bias_only) {
                    if (use_gate) {
                        tmp_gate[j][i][0] = warp_reduce_sum<reduction_width>(tmp_gate[j][i][0]);
                    }
                }
            }

            if (lane == result_lane + ((dpp_q6_K_reduce || dpp_q8_0_quadrow_reduce) ? 0 : i) &&
                    (rows_per_cuda_block == 1 || uint32_t(row0 + row + i) < stride_col_dst)) {
                float result = tmp[j][i][0];
                if constexpr (bias_only) {
                    result += x_biases[j];
                } else if constexpr (gate_only_swiglu) {
                    result = mmvq_swiglu(result, tmp_gate[j][i][0], fusion.clamp_limit);
                } else if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    if constexpr (dpp_q8_0_quadrow_reduce) {
                        // bias prefetch covers only lane result_lane's row; reload per row here
                        result += use_bias ? x_bias[row + i] : 0.0f;
                    } else {
                        result += x_biases[j];
                    }
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i][0];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        if constexpr (dpp_q8_0_quadrow_reduce) {
                            gate_value += use_gate_bias ? gate_bias[row + i] : 0.0f;
                        } else {
                            gate_value += gate_biases[j];
                        }
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result = mmvq_swiglu(result, gate_value, fusion.clamp_limit);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                dst[j*stride_col_dst + row + i] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (gate_only_swiglu) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, active_glu, gate_bias, x_bias);
    }
    if constexpr (bias_only) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, active_glu, vgate, gate_bias, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
#if defined(GGML_USE_HIP)
    constexpr bool mxfp4_vdr4_hip = (type == GGML_TYPE_MXFP4);
    constexpr bool q4_0_vdr4_hip  = (type == GGML_TYPE_Q4_0);
#else
    constexpr bool mxfp4_vdr4_hip = false;
    constexpr bool q4_0_vdr4_hip  = false;
#endif
    constexpr int vdr = (mxfp4_vdr4_hip || q4_0_vdr4_hip) ? 4 : get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    [[maybe_unused]] constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

#if defined(GGML_USE_HIP)
    [[maybe_unused]] uint32_t * s_iq3s_grid   = nullptr;
    [[maybe_unused]] uint32_t * s_iq3xxs_grid = nullptr;
    [[maybe_unused]] uint2    * s_iq2xxs_grid = nullptr;
    [[maybe_unused]] uint2    * s_iq2xs_grid  = nullptr;
    [[maybe_unused]] uint2    * s_iq2s_grid   = nullptr;
    [[maybe_unused]] uint32_t * s_iq1s_grid   = nullptr;
    if constexpr (type == GGML_TYPE_IQ3_S) {
        __shared__ uint32_t iq3s_grid_lds[512];
        const int tid_lds = threadIdx.y * warp_size + threadIdx.x;
        const int nthreads_lds = blockDim.y * warp_size;
        for (int g = tid_lds; g < 512; g += nthreads_lds) {
            iq3s_grid_lds[g] = iq3s_grid[g];
        }
        __syncthreads();
        s_iq3s_grid = iq3s_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        __shared__ uint32_t iq3xxs_grid_lds[256];
        const int tid_lds = threadIdx.y * warp_size + threadIdx.x;
        const int nthreads_lds = blockDim.y * warp_size;
        for (int g = tid_lds; g < 256; g += nthreads_lds) {
            iq3xxs_grid_lds[g] = iq3xxs_grid[g];
        }
        __syncthreads();
        s_iq3xxs_grid = iq3xxs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        __shared__ uint2 iq2xxs_grid_lds[256];
        const int tid_lds = threadIdx.y * warp_size + threadIdx.x;
        const int nthreads_lds = blockDim.y * warp_size;
        const uint2 * src_grid = (const uint2 *) iq2xxs_grid;
        for (int g = tid_lds; g < 256; g += nthreads_lds) {
            iq2xxs_grid_lds[g] = src_grid[g];
        }
        __syncthreads();
        s_iq2xxs_grid = iq2xxs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        __shared__ uint2 iq2xs_grid_lds[512];
        const int tid_lds = threadIdx.y * warp_size + threadIdx.x;
        const int nthreads_lds = blockDim.y * warp_size;
        const uint2 * src_grid = (const uint2 *) iq2xs_grid;
        for (int g = tid_lds; g < 512; g += nthreads_lds) {
            iq2xs_grid_lds[g] = src_grid[g];
        }
        __syncthreads();
        s_iq2xs_grid = iq2xs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        __shared__ uint2 iq2s_grid_lds[1024];
        const int tid_lds = threadIdx.y * warp_size + threadIdx.x;
        const int nthreads_lds = blockDim.y * warp_size;
        const uint2 * src_grid = (const uint2 *) iq2s_grid;
        for (int g = tid_lds; g < 1024; g += nthreads_lds) {
            iq2s_grid_lds[g] = src_grid[g];
        }
        __syncthreads();
        s_iq2s_grid = iq2s_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ1_S) {
        __shared__ uint32_t iq1s_grid_lds[2048];
        const int tid_lds = threadIdx.y * warp_size + threadIdx.x;
        const int nthreads_lds = blockDim.y * warp_size;
        for (int g = tid_lds; g < 2048; g += nthreads_lds) {
            iq1s_grid_lds[g] = iq1s_grid_gpu[g];
        }
        __syncthreads();
        s_iq1s_grid = iq1s_grid_lds;
    }
#endif

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const uint32_t channel_x = ids[channel_dst + token_idx * ids_stride];
    if (static_cast<int32_t>(channel_x) < 0) {
        zero_mmid_row(dst + channel_dst*stride_channel_dst + token_idx*stride_col_dst, nrows_x);
        return;
    }
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        [[maybe_unused]] const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
#if defined(GGML_USE_HIP)
            if constexpr (mxfp4_vdr4_hip) {
                tmp[i] += vec_dot_mxfp4_q8_1_vdr4(vx, &y[kby], kbx_offset + i*stride_row_x + kbx);
            } else if constexpr (q4_0_vdr4_hip) {
                tmp[i] += vec_dot_q4_0_q8_1_vdr4<c_rows_per_block <= 2>(vx, &y[kby], kbx_offset + i*stride_row_x + kbx);
            } else if constexpr (type == GGML_TYPE_IQ3_S) {
                tmp[i] += vec_dot_iq3_s_q8_1_grid(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs, s_iq3s_grid);
            } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
                tmp[i] += vec_dot_iq3_xxs_q8_1_grid(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs, s_iq3xxs_grid);
            } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
                tmp[i] += vec_dot_iq2_xxs_q8_1_grid(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs, s_iq2xxs_grid);
            } else if constexpr (type == GGML_TYPE_IQ2_XS) {
                tmp[i] += vec_dot_iq2_xs_q8_1_grid(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs, s_iq2xs_grid);
            } else if constexpr (type == GGML_TYPE_IQ2_S) {
                tmp[i] += vec_dot_iq2_s_q8_1_grid(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs, s_iq2s_grid);
            } else if constexpr (type == GGML_TYPE_IQ1_S) {
                tmp[i] += vec_dot_iq1_s_q8_1_grid(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs, s_iq1s_grid);
            } else
#endif
            {
                tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
    if constexpr (c_rows_per_block <= 2) {
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        }

        // Write results
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = tmp[threadIdx.x];
        }
    } else {
        // Static-index lane-0-only DPP reduction + store (avoids dynamic tmp[threadIdx.x] scratch spill for rpb >= 4).
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            const float val = warp_reduce_sum<warp_size, true>(tmp[i]);
            if (threadIdx.x == 0 && uint32_t(row0 + i) < nrows_x) {
                dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + i] = val;
            }
        }
    }
}

#if defined(GGML_USE_HIP)
// #35g-gpu: CDNA2 zero-barrier warp-per-row low-quant GEMV for IQ3_S / IQ4_NL / IQ4_XS / MXFP4 at ncols_dst == 1.
// Each wave64 independently computes c_rpw consecutive output rows (no cross-warp tmp_shared LDS, no epilogue
// __syncthreads(), pure lane-0 DPP reduction), sharing Q8_1 activations (2,304 B/iter) across all c_nwarps warps
// in MI210's 16 KiB vL1d (4x-8x L2/HBM y amortization + 2x register CSE when c_rpw == 2) and amortizing IQ3_S's
// 2 KiB LDS grid across 4-8 rows. Preserves all baseline mul_mat_vec_q mangled symbols and occupancy (<= 62 VGPR,
// 0 spills, 8 waves/SIMD on gfx90a). GGML_HIP_LOWQUANT_RPB4=0 disables for A/B.
static const char lowquant_rpb4_build_marker[] __attribute__((used)) =
    "ggml-cuda: CDNA2 low-quant/K-quant WPR + LDS + packed-tail MoE vdr4/qk256 INK2-MMVQ-CDNA2-MOE-PACKED-WPR-V2 (GGML_HIP_LOWQUANT_RPB4)";

static bool ggml_cuda_lowquant_rpb4_enabled() {
    static const bool on = [] {
        return ggml_c27r6_default_hip_lowquant_rpb4(getenv("GGML_HIP_LOWQUANT_RPB4")); // default ON (=0 disables)
    }();
    return on;
}

static bool ggml_cuda_moe_packed_wpr_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_MOE_PACKED_WPR");
        return e == nullptr || atoi(e) != 0; // default ON (=0 disables for A/B)
    }();
    return on && ggml_cuda_lowquant_rpb4_enabled();
}

template <ggml_type type, int c_ncols_dst, int c_nwarps, int c_rpw, bool c_gate_swiglu = false>
__launch_bounds__(c_nwarps * 64, 1)
static __global__ void mul_mat_vec_q_lowquant_wpr(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const void * vgate_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const float clamp_limit) {
    static_assert(c_ncols_dst == 1, "mul_mat_vec_q_lowquant_wpr is specialized for ncols_dst == 1");
    static_assert(c_rpw == 1 || c_rpw == 2, "c_rpw must be 1 or 2 to stay <= 64 VGPR (8 w/s on gfx90a)");
    static_assert(!c_gate_swiglu || c_rpw == 1, "c_gate_swiglu uses c_rpw == 1 for 8 w/s occupancy");
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const void    * GGML_CUDA_RESTRICT vx    = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy    = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids   = ids_ptr;
    const void    * GGML_CUDA_RESTRICT vgate = vgate_ptr;
    float         * GGML_CUDA_RESTRICT dst   = dst_ptr;

    constexpr int warp_size = 64;
    constexpr int qk        = ggml_cuda_type_traits<type>::qk;
    constexpr int qi        = ggml_cuda_type_traits<type>::qi;
    constexpr bool use_vdr4 = (type == GGML_TYPE_MXFP4 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q4_0);
    constexpr int vdr       = use_vdr4 ? 4 : get_vdr_mmvq(type);
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    [[maybe_unused]] constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    [[maybe_unused]] uint32_t * s_iq3s_grid   = nullptr;
    [[maybe_unused]] uint32_t * s_iq3xxs_grid = nullptr;
    [[maybe_unused]] uint2    * s_iq2xxs_grid = nullptr;
    [[maybe_unused]] uint2    * s_iq2xs_grid  = nullptr;
    [[maybe_unused]] uint2    * s_iq2s_grid   = nullptr;
    [[maybe_unused]] uint32_t * s_iq1s_grid   = nullptr;
    if constexpr (type == GGML_TYPE_IQ3_S) {
        __shared__ uint32_t iq3s_grid_lds[512];
        const int tid = warp_size * threadIdx.y + threadIdx.x;
        constexpr int nthreads_lds = c_nwarps * warp_size;
#pragma unroll
        for (int g = tid; g < 512; g += nthreads_lds) {
            iq3s_grid_lds[g] = iq3s_grid[g];
        }
        __syncthreads();
        s_iq3s_grid = iq3s_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        __shared__ uint32_t iq3xxs_grid_lds[256];
        const int tid = warp_size * threadIdx.y + threadIdx.x;
        constexpr int nthreads_lds = c_nwarps * warp_size;
#pragma unroll
        for (int g = tid; g < 256; g += nthreads_lds) {
            iq3xxs_grid_lds[g] = iq3xxs_grid[g];
        }
        __syncthreads();
        s_iq3xxs_grid = iq3xxs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        __shared__ uint2 iq2xxs_grid_lds[256];
        const int tid = warp_size * threadIdx.y + threadIdx.x;
        constexpr int nthreads_lds = c_nwarps * warp_size;
        const uint2 * src_grid = (const uint2 *) iq2xxs_grid;
#pragma unroll
        for (int g = tid; g < 256; g += nthreads_lds) {
            iq2xxs_grid_lds[g] = src_grid[g];
        }
        __syncthreads();
        s_iq2xxs_grid = iq2xxs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        __shared__ uint2 iq2xs_grid_lds[512];
        const int tid = warp_size * threadIdx.y + threadIdx.x;
        constexpr int nthreads_lds = c_nwarps * warp_size;
        const uint2 * src_grid = (const uint2 *) iq2xs_grid;
#pragma unroll
        for (int g = tid; g < 512; g += nthreads_lds) {
            iq2xs_grid_lds[g] = src_grid[g];
        }
        __syncthreads();
        s_iq2xs_grid = iq2xs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        __shared__ uint2 iq2s_grid_lds[1024];
        const int tid = warp_size * threadIdx.y + threadIdx.x;
        constexpr int nthreads_lds = c_nwarps * warp_size;
        const uint2 * src_grid = (const uint2 *) iq2s_grid;
#pragma unroll
        for (int g = tid; g < 1024; g += nthreads_lds) {
            iq2s_grid_lds[g] = src_grid[g];
        }
        __syncthreads();
        s_iq2s_grid = iq2s_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ1_S) {
        __shared__ uint32_t iq1s_grid_lds[2048];
        const int tid = warp_size * threadIdx.y + threadIdx.x;
        constexpr int nthreads_lds = c_nwarps * warp_size;
#pragma unroll
        for (int g = tid; g < 2048; g += nthreads_lds) {
            iq1s_grid_lds[g] = iq1s_grid_gpu[g];
        }
        __syncthreads();
        s_iq1s_grid = iq1s_grid_lds;
    }

    const uint32_t row0 = (c_nwarps * c_rpw) * blockIdx.x + c_rpw * threadIdx.y;
    if (row0 >= nrows_x) {
        return;
    }

    const uint32_t channel_dst = blockIdx.y;
    ggml_cuda_pdl_sync();
    const uint32_t channel_x   = ids ? ids[channel_dst]                     : fastdiv(channel_dst, channel_ratio);
    if (static_cast<int32_t>(channel_x) < 0) {
        zero_mmid_row(dst + blockIdx.z*stride_sample_dst + channel_dst*stride_channel_dst, nrows_x);
        return;
    }
    const uint32_t channel_y   = ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    const int blocks_per_row_x = ncols_x / qk;
    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    float tmp[c_rpw] = { 0.0f };
    [[maybe_unused]] float tmp_gate = 0.0f;

    const int kbx0 = threadIdx.x / (qi / vdr);
    [[maybe_unused]] const int kqs = vdr * (threadIdx.x % (qi / vdr));

    for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
#pragma unroll
        for (int i = 0; i < c_rpw; ++i) {
            const int kbx_row = kbx_offset + i * stride_row_x + kbx;
            if constexpr (type == GGML_TYPE_MXFP4) {
                tmp[i] += vec_dot_mxfp4_q8_1_vdr4(vx, &y[kby], kbx_row);
                if constexpr (c_gate_swiglu) {
                    tmp_gate += vec_dot_mxfp4_q8_1_vdr4(vgate, &y[kby], kbx_row);
                }
            } else if constexpr (type == GGML_TYPE_IQ4_NL) {
                tmp[i] += vec_dot_iq4_nl_q8_1_vdr4(vx, &y[kby], kbx_row);
                if constexpr (c_gate_swiglu) {
                    tmp_gate += vec_dot_iq4_nl_q8_1_vdr4(vgate, &y[kby], kbx_row);
                }
            } else if constexpr (type == GGML_TYPE_Q4_0) {
                tmp[i] += vec_dot_q4_0_q8_1_vdr4(vx, &y[kby], kbx_row);
                if constexpr (c_gate_swiglu) {
                    tmp_gate += vec_dot_q4_0_q8_1_vdr4(vgate, &y[kby], kbx_row);
                }
            } else if constexpr (type == GGML_TYPE_IQ3_S) {
                tmp[i] += vec_dot_iq3_s_q8_1_grid(vx, &y[kby], kbx_row, kqs, s_iq3s_grid);
                if constexpr (c_gate_swiglu) {
                    tmp_gate += vec_dot_iq3_s_q8_1_grid(vgate, &y[kby], kbx_row, kqs, s_iq3s_grid);
                }
            } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
                tmp[i] += vec_dot_iq3_xxs_q8_1_grid(vx, &y[kby], kbx_row, kqs, s_iq3xxs_grid);
                if constexpr (c_gate_swiglu) {
                    tmp_gate += vec_dot_iq3_xxs_q8_1_grid(vgate, &y[kby], kbx_row, kqs, s_iq3xxs_grid);
                }
            } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
                tmp[i] += vec_dot_iq2_xxs_q8_1_grid(vx, &y[kby], kbx_row, kqs, s_iq2xxs_grid);
                if constexpr (c_gate_swiglu) {
                    tmp_gate += vec_dot_iq2_xxs_q8_1_grid(vgate, &y[kby], kbx_row, kqs, s_iq2xxs_grid);
                }
            } else if constexpr (type == GGML_TYPE_IQ2_XS) {
                tmp[i] += vec_dot_iq2_xs_q8_1_grid(vx, &y[kby], kbx_row, kqs, s_iq2xs_grid);
                if constexpr (c_gate_swiglu) {
                    tmp_gate += vec_dot_iq2_xs_q8_1_grid(vgate, &y[kby], kbx_row, kqs, s_iq2xs_grid);
                }
            } else if constexpr (type == GGML_TYPE_IQ2_S) {
                tmp[i] += vec_dot_iq2_s_q8_1_grid(vx, &y[kby], kbx_row, kqs, s_iq2s_grid);
                if constexpr (c_gate_swiglu) {
                    tmp_gate += vec_dot_iq2_s_q8_1_grid(vgate, &y[kby], kbx_row, kqs, s_iq2s_grid);
                }
            } else if constexpr (type == GGML_TYPE_IQ1_S) {
                tmp[i] += vec_dot_iq1_s_q8_1_grid(vx, &y[kby], kbx_row, kqs, s_iq1s_grid);
                if constexpr (c_gate_swiglu) {
                    tmp_gate += vec_dot_iq1_s_q8_1_grid(vgate, &y[kby], kbx_row, kqs, s_iq1s_grid);
                }
            } else {
                tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_row, kqs);
                if constexpr (c_gate_swiglu) {
                    tmp_gate += vec_dot_q_cuda(vgate, &y[kby], kbx_row, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;
    if constexpr (c_gate_swiglu) {
        const float val  = warp_reduce_sum<warp_size, true>(tmp[0]);
        const float gate = warp_reduce_sum<warp_size, true>(tmp_gate);
        if (threadIdx.x == 0) {
            dst[0] = mmvq_swiglu(val, gate, clamp_limit);
        }
    } else {
#pragma unroll
        for (int i = 0; i < c_rpw; ++i) {
            const float val = warp_reduce_sum<warp_size, true>(tmp[i]);
            if (threadIdx.x == 0) {
                dst[i] = val;
            }
        }
    }
    GGML_UNUSED_VARS(stride_col_y, stride_col_dst);
    if constexpr (!c_gate_swiglu) {
        GGML_UNUSED_VARS(vgate, clamp_limit);
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, vgate_ptr, dst_ptr, ncols_x, nrows_x, nchannels_y,
        stride_row_x, stride_col_y, stride_col_dst, channel_ratio, stride_channel_x, stride_channel_y,
        stride_channel_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, clamp_limit);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// ====================================================================================================
// INK2-MMVQ-CDNA2-MOE-PACKED-WPR-V2:
// High-throughput CDNA2 (gfx90a) multi-token (n=1..16) & packed-tail WPR MoE kernels.
//
// 1. mul_mat_vec_q_lowquant_wpr_moe_vdr4<type, c_tail_rem> (IQ4_NL / Q4_0 / MXFP4, qk=32, vdr=4):
//    4 warps/CTA share ONE (token_idx, channel_dst) Q8_1 vector (4x vL1d sharing + 2x half-wave broadcast
//    + 2x register CSE = 16x y amortization) and pack 2 consecutive rows per wave64 (32 lanes/row).
//    For c_tail_rem == 4 (e.g. K=1152 = 36 blocks = 32 + 4 in Inkling-2-Mini ffn_down_exps), warp 0
//    packs all 16 CTA rows x 4 tail blocks into ONE 100%-active wave-iteration (16 -> 9 wave-iters,
//    1.78x fewer wave-iters, <= 56 VGPR, 0 spills, 8 w/s on gfx90a, 100% HIP-graph compatible).
//
// 2. mul_mat_vec_q_lowquant_wpr_moe_qk256<type, c_nwarps, c_tail_rem, c_has_ids>
//    (IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS / Q4_K / Q5_K, qk=256, qi/vdr=8):
//    All c_nwarps warps (8 for n>=2 or 8KB-LDS grids, 4 for n==1) share ONE (token, slot) Q8_1 vector
//    in vL1d (8x less L2 y traffic vs mul_mat_vec_q_moe's 1-token-per-warp layout) with static compile-time
//    LDS grid loading. For c_tail_rem == 1 (e.g. K=2304 = 9 superblocks = 8 + 1 in Inkling-2-Mini
//    ffn_gate_up_exps & dense K-quants), warps 0..(c_nwarps/4-1) pack all 2*c_nwarps CTA rows' tail block
//    at 100% 64/64 lane efficiency (16 -> 9 wave-iters, 1.78x fewer wave-iters, <= 64 VGPR, 0 spills,
//    8 w/s on gfx90a, 100% HIP-graph compatible).
// ====================================================================================================

template <ggml_type type>
static __device__ __forceinline__ float mmvq_call_vdr4_cdna2(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ y, const int kbx_row) {
    if constexpr (type == GGML_TYPE_IQ4_NL) {
        return vec_dot_iq4_nl_q8_1_vdr4(vx, y, kbx_row);
    } else if constexpr (type == GGML_TYPE_Q4_0) {
        return vec_dot_q4_0_q8_1_vdr4(vx, y, kbx_row);
    } else {
        return vec_dot_mxfp4_q8_1_vdr4(vx, y, kbx_row);
    }
}

template <ggml_type type, int c_tail_rem>
__launch_bounds__(4 * 64, 1)
static __global__ void mul_mat_vec_q_lowquant_wpr_moe_vdr4(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ids_stride) {
    static_assert(type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_MXFP4,
        "mul_mat_vec_q_lowquant_wpr_moe_vdr4 only supports IQ4_NL, Q4_0, MXFP4");
    static_assert(c_tail_rem == 0 || c_tail_rem == 4, "c_tail_rem must be 0 or 4");
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int c_nwarps = 4;
    constexpr int c_rpw    = 4;
    constexpr int c_rpb    = c_nwarps * c_rpw; // 16 rows/CTA

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    __shared__ float s_tail_lds[c_tail_rem > 0 ? c_rpb : 1];

    const int      lane        = (int) threadIdx.x;
    const int      warp        = (int) threadIdx.y;
    const int      half        = lane >> 5;
    const int      sub32       = lane & 31;
    const uint32_t row_cta     = c_rpb * blockIdx.x;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t token_idx   = blockIdx.z;

    ggml_cuda_pdl_sync();
    const uint32_t channel_x = ids[channel_dst + token_idx * ids_stride];
    if (static_cast<int32_t>(channel_x) < 0) {
        zero_mmid_row(dst + channel_dst*stride_channel_dst + token_idx*stride_col_dst, nrows_x);
        return;
    }
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y * stride_channel_y + token_idx * stride_col_y;
    const int kbx_base_cta = (int) (channel_x * stride_channel_x + row_cta * stride_row_x);
    const int blocks_per_row_x = (int) (ncols_x / 32);
    const int kbx_full         = blocks_per_row_x - c_tail_rem;

    // Pre-loop packed tail for rem==4 (e.g. K=1152 -> 36 = 32 + 4):
    // Warp 0 executes all 16 CTA rows x 4 tail blocks in ONE 100%-active wave-iter (0 live acc regs!),
    // while warps 1..3 jump directly into the main loop.
    if constexpr (c_tail_rem == 4) {
        if (warp == 0) {
            const int r_tail = lane >> 2;
            const int sub4   = lane & 3;
            const int kbx_t  = kbx_full + sub4;
            float tv = 0.0f;
            if (row_cta + (uint32_t) r_tail < nrows_x) {
                tv = mmvq_call_vdr4_cdna2<type>(vx, &y[kbx_t], kbx_base_cta + r_tail * (int) stride_row_x + kbx_t);
            }
            tv = warp_reduce_sum<4>(tv);
            if (sub4 == 0) {
                s_tail_lds[r_tail] = tv;
            }
        }
    }

    const uint32_t r01  = row_cta + (uint32_t) (4 * warp + half);
    const uint32_t r23  = row_cta + (uint32_t) (4 * warp + 2 + half);
    const bool     ok01 = (r01 < nrows_x);
    const bool     ok23 = (r23 < nrows_x);

    float acc01 = 0.0f;
    float acc23 = 0.0f;
    if (ok01) {
        const int off01 = kbx_base_cta + (4 * warp + half) * (int) stride_row_x;
        const int off23 = kbx_base_cta + (4 * warp + 2 + half) * (int) stride_row_x;
        for (int kbx = sub32; kbx < kbx_full; kbx += 32) {
            acc01 += mmvq_call_vdr4_cdna2<type>(vx, &y[kbx], off01 + kbx);
            if (ok23) {
                acc23 += mmvq_call_vdr4_cdna2<type>(vx, &y[kbx], off23 + kbx);
            }
        }
    }

    ggml_cuda_pdl_lc();

    acc01 = warp_reduce_sum<32>(acc01);
    acc23 = warp_reduce_sum<32>(acc23);

    if constexpr (c_tail_rem == 4) {
        __syncthreads();
    }

    if (sub32 == 0) {
        float * dst_out = dst + channel_dst * stride_channel_dst + token_idx * stride_col_dst;
        const float t01 = (c_tail_rem == 4) ? s_tail_lds[4 * warp + half] : 0.0f;
        const float t23 = (c_tail_rem == 4) ? s_tail_lds[4 * warp + 2 + half] : 0.0f;
        if (ok01) {
            dst_out[r01] = acc01 + t01;
        }
        if (ok23) {
            dst_out[r23] = acc23 + t23;
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, dst_ptr, ncols_x, nchannels_y, nrows_x,
        stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y,
        stride_channel_dst, ids_stride);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

template <ggml_type type>
static __device__ __forceinline__ float mmvq_call_qk256_cdna2(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ y, const int kbx_row, const int kqs,
        const uint32_t * __restrict__ s_iq3s_grid,
        const uint32_t * __restrict__ s_iq3xxs_grid,
        const uint2    * __restrict__ s_iq2xxs_grid,
        const uint2    * __restrict__ s_iq2xs_grid,
        const uint2    * __restrict__ s_iq2s_grid,
        const uint32_t * __restrict__ s_iq1s_grid) {
    if constexpr (type == GGML_TYPE_IQ3_S) {
        return vec_dot_iq3_s_q8_1_grid(vx, y, kbx_row, kqs, s_iq3s_grid);
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        return vec_dot_iq3_xxs_q8_1_grid(vx, y, kbx_row, kqs, s_iq3xxs_grid);
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        return vec_dot_iq2_xxs_q8_1_grid(vx, y, kbx_row, kqs, s_iq2xxs_grid);
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        return vec_dot_iq2_xs_q8_1_grid(vx, y, kbx_row, kqs, s_iq2xs_grid);
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        return vec_dot_iq2_s_q8_1_grid(vx, y, kbx_row, kqs, s_iq2s_grid);
    } else if constexpr (type == GGML_TYPE_IQ1_S) {
        return vec_dot_iq1_s_q8_1_grid(vx, y, kbx_row, kqs, s_iq1s_grid);
    } else {
        constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
        return vec_dot_q_cuda(vx, y, kbx_row, kqs);
    }
}

template <ggml_type type, int c_nwarps, int c_tail_rem, bool c_has_ids>
__launch_bounds__(c_nwarps * 64, (type == GGML_TYPE_IQ2_S && c_tail_rem == 1) ? 8 : 1)
static __global__ void mul_mat_vec_q_lowquant_wpr_moe_qk256(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    static_assert(ggml_cuda_type_traits<type>::qk == 256, "qk must be 256");
    constexpr int lpb = ggml_cuda_type_traits<type>::qi / get_vdr_mmvq(type);
    static_assert(lpb == 8 || lpb == 16, "qi/vdr must be 8 (8 blocks/wave) or 16 (4 blocks/wave)");
    static_assert(c_nwarps == 4 || c_nwarps == 8, "c_nwarps must be 4 or 8");
    static_assert(c_tail_rem == 0 || c_tail_rem == 1, "c_tail_rem must be 0 or 1");
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int warp_size = 64;
    constexpr int c_rpw     = 2;
    constexpr int c_rpb     = c_nwarps * c_rpw;
    constexpr int vdr       = get_vdr_mmvq(type);
    constexpr int bpi       = warp_size / lpb; // 8 for IQ1/IQ2/IQ3/IQ4_XS, 4 for Q4_K/Q5_K
    constexpr int nthreads  = c_nwarps * warp_size;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid  = warp * warp_size + lane;

    [[maybe_unused]] uint32_t * s_iq3s_grid   = nullptr;
    [[maybe_unused]] uint32_t * s_iq3xxs_grid = nullptr;
    [[maybe_unused]] uint2    * s_iq2xxs_grid = nullptr;
    [[maybe_unused]] uint2    * s_iq2xs_grid  = nullptr;
    [[maybe_unused]] uint2    * s_iq2s_grid   = nullptr;
    [[maybe_unused]] uint32_t * s_iq1s_grid   = nullptr;
    if constexpr (type == GGML_TYPE_IQ3_S) {
        __shared__ uint32_t iq3s_grid_lds[512];
#pragma unroll
        for (int g = tid; g < 512; g += nthreads) {
            iq3s_grid_lds[g] = iq3s_grid[g];
        }
        __syncthreads();
        s_iq3s_grid = iq3s_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        __shared__ uint32_t iq3xxs_grid_lds[256];
#pragma unroll
        for (int g = tid; g < 256; g += nthreads) {
            iq3xxs_grid_lds[g] = iq3xxs_grid[g];
        }
        __syncthreads();
        s_iq3xxs_grid = iq3xxs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        __shared__ uint2 iq2xxs_grid_lds[256];
        const uint2 * src_grid = (const uint2 *) iq2xxs_grid;
#pragma unroll
        for (int g = tid; g < 256; g += nthreads) {
            iq2xxs_grid_lds[g] = src_grid[g];
        }
        __syncthreads();
        s_iq2xxs_grid = iq2xxs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        __shared__ uint2 iq2xs_grid_lds[512];
        const uint2 * src_grid = (const uint2 *) iq2xs_grid;
#pragma unroll
        for (int g = tid; g < 512; g += nthreads) {
            iq2xs_grid_lds[g] = src_grid[g];
        }
        __syncthreads();
        s_iq2xs_grid = iq2xs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        __shared__ uint2 iq2s_grid_lds[1024];
        const uint2 * src_grid = (const uint2 *) iq2s_grid;
#pragma unroll
        for (int g = tid; g < 1024; g += nthreads) {
            iq2s_grid_lds[g] = src_grid[g];
        }
        __syncthreads();
        s_iq2s_grid = iq2s_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ1_S) {
        __shared__ uint32_t iq1s_grid_lds[2048];
#pragma unroll
        for (int g = tid; g < 2048; g += nthreads) {
            iq1s_grid_lds[g] = iq1s_grid_gpu[g];
        }
        __syncthreads();
        s_iq1s_grid = iq1s_grid_lds;
    }

    __shared__ float s_tail_lds[c_tail_rem > 0 ? c_rpb : 1];

    const uint32_t row_cta     = c_rpb * blockIdx.x;
    const uint32_t row0        = row_cta + (uint32_t) (c_rpw * warp);
    const uint32_t channel_dst = blockIdx.y;

    ggml_cuda_pdl_sync();

    const block_q8_1 * y = nullptr;
    int kbx_base_cta = 0;

    if constexpr (c_has_ids) {
        const uint32_t token_idx = blockIdx.z;
        const uint32_t channel_x = ids[channel_dst + token_idx * ids_stride];
        if (static_cast<int32_t>(channel_x) < 0) {
            zero_mmid_row(dst + channel_dst*stride_channel_dst + token_idx*stride_col_dst, nrows_x);
            return;
        }
        const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);
        y            = ((const block_q8_1 *) vy) + channel_y * stride_channel_y + token_idx * stride_col_y;
        kbx_base_cta = (int) (channel_x * stride_channel_x + row_cta * stride_row_x);
        GGML_UNUSED_VARS(channel_ratio, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
    } else {
        const uint32_t sample_dst = blockIdx.z;
        const uint32_t channel_x  = fastdiv(channel_dst, channel_ratio);
        const uint32_t sample_x   = fastdiv(sample_dst, sample_ratio);
        y            = ((const block_q8_1 *) vy) + sample_dst * stride_sample_y + channel_dst * stride_channel_y;
        kbx_base_cta = (int) (sample_x * stride_sample_x + channel_x * stride_channel_x + row_cta * stride_row_x);
        GGML_UNUSED_VARS(ids, nchannels_y, stride_col_y, stride_col_dst, ids_stride);
    }

    const int blocks_per_row_x = (int) (ncols_x / 256);
    const int kbx_full         = blocks_per_row_x - c_tail_rem;

    // Pre-loop packed tail for rem==1 (e.g. K=2304 -> 9 = 8 + 1 superblocks):
    // First tail_warps warps pack all 2*c_nwarps CTA rows' tail block at 100% 64/64 lane efficiency,
    // while remaining warps start the main loop immediately in parallel.
    if constexpr (c_tail_rem == 1) {
        constexpr int tail_warps = c_rpb / bpi; // lpb==8: 1 (nw=4) or 2 (nw=8); lpb==16: 2 (nw=4) or 4 (nw=8)
        if (warp < tail_warps) {
            const int r_tail = warp * bpi + (lane / lpb);
            const int kqs_t  = vdr * (lane & (lpb - 1));
            const int kby_t  = kbx_full * 8;
            float tv = 0.0f;
            if (row_cta + (uint32_t) r_tail < nrows_x) {
                tv = mmvq_call_qk256_cdna2<type>(
                    vx, &y[kby_t], kbx_base_cta + r_tail * (int) stride_row_x + kbx_full, kqs_t,
                    s_iq3s_grid, s_iq3xxs_grid, s_iq2xxs_grid, s_iq2xs_grid, s_iq2s_grid, s_iq1s_grid);
            }
            tv = warp_reduce_sum<lpb>(tv);
            if ((lane & (lpb - 1)) == 0) {
                s_tail_lds[r_tail] = tv;
            }
        }
    }

    float tmp0 = 0.0f;
    float tmp1 = 0.0f;
    if (row0 < nrows_x) {
        const int kbx0 = lane / lpb;
        const int kqs  = vdr * (lane & (lpb - 1));
        const int off0 = kbx_base_cta + (c_rpw * warp + 0) * (int) stride_row_x;
        for (int kbx = kbx0; kbx < kbx_full; kbx += bpi) {
            const int kby = kbx * 8;
            tmp0 += mmvq_call_qk256_cdna2<type>(
                vx, &y[kby], off0 + kbx, kqs,
                s_iq3s_grid, s_iq3xxs_grid, s_iq2xxs_grid, s_iq2xs_grid, s_iq2s_grid, s_iq1s_grid);
            tmp1 += mmvq_call_qk256_cdna2<type>(
                vx, &y[kby], off0 + (int) stride_row_x + kbx, kqs,
                s_iq3s_grid, s_iq3xxs_grid, s_iq2xxs_grid, s_iq2xs_grid, s_iq2s_grid, s_iq1s_grid);
        }
    }

    ggml_cuda_pdl_lc();

    const float val0 = warp_reduce_sum<warp_size, true>(tmp0);
    const float val1 = warp_reduce_sum<warp_size, true>(tmp1);

    if constexpr (c_tail_rem == 1) {
        __syncthreads();
    }

    const uint32_t row0_ep = c_rpb * blockIdx.x + (uint32_t) (c_rpw * warp);
    if (lane == 0 && row0_ep < nrows_x) {
        float * dst_base = nullptr;
        if constexpr (c_has_ids) {
            dst_base = dst + channel_dst * stride_channel_dst + (uint32_t) blockIdx.z * stride_col_dst;
        } else {
            dst_base = dst + (uint32_t) blockIdx.z * stride_sample_dst + channel_dst * stride_channel_dst;
        }
        const float t0 = (c_tail_rem == 1) ? s_tail_lds[c_rpw * warp + 0] : 0.0f;
        const float t1 = (c_tail_rem == 1) ? s_tail_lds[c_rpw * warp + 1] : 0.0f;
        dst_base[row0_ep + 0] = val0 + t0;
        dst_base[row0_ep + 1] = val1 + t1;
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, dst_ptr, ncols_x, nrows_x, nchannels_y,
        stride_row_x, stride_col_y, stride_col_dst, channel_ratio, stride_channel_x, stride_channel_y,
        stride_channel_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// WAVE 18C (GGML_HIP_WPR_MOE_M1_R8, default 1): Register-tail zero-barrier 8-row/warp qk256 + 16-row/warp vdr4
// M==1 decode kernels for CDNA2. Cuts IQ LUT LDS reloads 4x (e.g. IQ1_S/IQ2_S 18.9 -> 4.7 MB/layer), eliminates
// s_tail_lds & the post-tail __syncthreads(), and gives 100% warp symmetry across all active warps.
static bool mmvq_wpr_moe_m1_r8_enabled() {
    static const bool on = []() {
        const char * v = getenv("GGML_HIP_WPR_MOE_M1_R8");
        return v == nullptr || atoi(v) != 0;
    }();
    return on;
}

template <ggml_type type, int c_nwarps, bool c_has_ids>
__launch_bounds__(c_nwarps * 64, (type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ1_S) ? 4 : 2)
static __global__ void mul_mat_vec_q_lowquant_wpr_moe_qk256_r8(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    static_assert(ggml_cuda_type_traits<type>::qk == 256, "qk must be 256");
    constexpr int lpb = ggml_cuda_type_traits<type>::qi / get_vdr_mmvq(type);
    static_assert(lpb == 8 || lpb == 16, "qi/vdr must be 8 or 16");
    static_assert(c_nwarps == 4 || c_nwarps == 8, "c_nwarps must be 4 or 8");
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int warp_size = 64;
    constexpr int c_rpw     = 8;
    constexpr int c_rpb     = c_nwarps * c_rpw;
    constexpr int vdr       = get_vdr_mmvq(type);
    constexpr int bpi       = warp_size / lpb; // 8 or 4
    constexpr int nthreads  = c_nwarps * warp_size;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid  = warp * warp_size + lane;

    [[maybe_unused]] uint32_t * s_iq3s_grid   = nullptr;
    [[maybe_unused]] uint32_t * s_iq3xxs_grid = nullptr;
    [[maybe_unused]] uint2    * s_iq2xxs_grid = nullptr;
    [[maybe_unused]] uint2    * s_iq2xs_grid  = nullptr;
    [[maybe_unused]] uint2    * s_iq2s_grid   = nullptr;
    [[maybe_unused]] uint32_t * s_iq1s_grid   = nullptr;
    if constexpr (type == GGML_TYPE_IQ3_S) {
        __shared__ uint32_t iq3s_grid_lds[512];
#pragma unroll
        for (int g = tid; g < 512; g += nthreads) { iq3s_grid_lds[g] = iq3s_grid[g]; }
        __syncthreads();
        s_iq3s_grid = iq3s_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        __shared__ uint32_t iq3xxs_grid_lds[256];
#pragma unroll
        for (int g = tid; g < 256; g += nthreads) { iq3xxs_grid_lds[g] = iq3xxs_grid[g]; }
        __syncthreads();
        s_iq3xxs_grid = iq3xxs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        __shared__ uint2 iq2xxs_grid_lds[256];
        const uint2 * src_grid = (const uint2 *) iq2xxs_grid;
#pragma unroll
        for (int g = tid; g < 256; g += nthreads) { iq2xxs_grid_lds[g] = src_grid[g]; }
        __syncthreads();
        s_iq2xxs_grid = iq2xxs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        __shared__ uint2 iq2xs_grid_lds[512];
        const uint2 * src_grid = (const uint2 *) iq2xs_grid;
#pragma unroll
        for (int g = tid; g < 512; g += nthreads) { iq2xs_grid_lds[g] = src_grid[g]; }
        __syncthreads();
        s_iq2xs_grid = iq2xs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        __shared__ uint2 iq2s_grid_lds[1024];
        const uint2 * src_grid = (const uint2 *) iq2s_grid;
#pragma unroll
        for (int g = tid; g < 1024; g += nthreads) { iq2s_grid_lds[g] = src_grid[g]; }
        __syncthreads();
        s_iq2s_grid = iq2s_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ1_S) {
        __shared__ uint32_t iq1s_grid_lds[2048];
#pragma unroll
        for (int g = tid; g < 2048; g += nthreads) { iq1s_grid_lds[g] = iq1s_grid_gpu[g]; }
        __syncthreads();
        s_iq1s_grid = iq1s_grid_lds;
    }

    const uint32_t row_warp    = c_rpb * blockIdx.x + (uint32_t) (c_rpw * warp);
    const uint32_t channel_dst = blockIdx.y;

    ggml_cuda_pdl_sync();

    const block_q8_1 * y = nullptr;
    int kbx_base_warp = 0;
    float * dst_base = nullptr;

    if constexpr (c_has_ids) {
        const uint32_t token_idx = blockIdx.z;
        const uint32_t channel_x = __builtin_amdgcn_readfirstlane(ids[channel_dst + token_idx * ids_stride]);
        if (static_cast<int32_t>(channel_x) < 0) {
            zero_mmid_row(dst + channel_dst*stride_channel_dst + token_idx*stride_col_dst, nrows_x);
            return;
        }
        const uint32_t channel_y = __builtin_amdgcn_readfirstlane(fastmodulo(channel_dst, nchannels_y));
        y             = ((const block_q8_1 *) vy) + channel_y * stride_channel_y + token_idx * stride_col_y;
        kbx_base_warp = (int) (channel_x * stride_channel_x + row_warp * stride_row_x);
        dst_base      = dst + channel_dst * stride_channel_dst + token_idx * stride_col_dst;
        GGML_UNUSED_VARS(channel_ratio, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
    } else {
        const uint32_t sample_dst = blockIdx.z;
        const uint32_t channel_x  = __builtin_amdgcn_readfirstlane(fastdiv(channel_dst, channel_ratio));
        const uint32_t sample_x   = __builtin_amdgcn_readfirstlane(fastdiv(sample_dst, sample_ratio));
        y             = ((const block_q8_1 *) vy) + sample_dst * stride_sample_y + channel_dst * stride_channel_y;
        kbx_base_warp = (int) (sample_x * stride_sample_x + channel_x * stride_channel_x + row_warp * stride_row_x);
        dst_base      = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst;
        GGML_UNUSED_VARS(ids, nchannels_y, stride_col_y, stride_col_dst, ids_stride);
    }

    const int blocks_per_row_x = (int) (ncols_x / 256);
    const int kbx_full         = blocks_per_row_x - 1;
    const int kby_t            = kbx_full * 8;
    const int kbx0             = lane / lpb;
    const int kqs              = vdr * (lane & (lpb - 1));

    // Warp-local packed tail: every warp computes all 8 of its own rows' tail block in registers (0 s_tail_lds, 0 barriers!).
    float tv0 = 0.0f;
    float tv1 = 0.0f;
    if constexpr (bpi == 8) {
        const int r_tail = lane >> 3;
        if (row_warp + (uint32_t) r_tail < nrows_x) {
            tv0 = mmvq_call_qk256_cdna2<type>(
                vx, &y[kby_t], kbx_base_warp + r_tail * (int) stride_row_x + kbx_full, kqs,
                s_iq3s_grid, s_iq3xxs_grid, s_iq2xxs_grid, s_iq2xs_grid, s_iq2s_grid, s_iq1s_grid);
        }
        tv0 = warp_reduce_sum<8>(tv0);
    } else {
        const int r_tail = lane >> 4;
        if (row_warp + (uint32_t) r_tail < nrows_x) {
            tv0 = mmvq_call_qk256_cdna2<type>(
                vx, &y[kby_t], kbx_base_warp + r_tail * (int) stride_row_x + kbx_full, kqs,
                s_iq3s_grid, s_iq3xxs_grid, s_iq2xxs_grid, s_iq2xs_grid, s_iq2s_grid, s_iq1s_grid);
        }
        if (row_warp + (uint32_t) (r_tail + 4) < nrows_x) {
            tv1 = mmvq_call_qk256_cdna2<type>(
                vx, &y[kby_t], kbx_base_warp + (r_tail + 4) * (int) stride_row_x + kbx_full, kqs,
                s_iq3s_grid, s_iq3xxs_grid, s_iq2xxs_grid, s_iq2xs_grid, s_iq2s_grid, s_iq1s_grid);
        }
        tv0 = warp_reduce_sum<16>(tv0);
        tv1 = warp_reduce_sum<16>(tv1);
    }

#pragma unroll 1
    for (int rp = 0; rp < 4; ++rp) {
        const uint32_t r0 = row_warp + (uint32_t) (2 * rp);
        if (r0 >= nrows_x) {
            break;
        }
        float tmp0 = 0.0f;
        float tmp1 = 0.0f;
        const int off0 = kbx_base_warp + (2 * rp) * (int) stride_row_x;
        for (int kbx = kbx0; kbx < kbx_full; kbx += bpi) {
            const int kby = kbx * 8;
            tmp0 += mmvq_call_qk256_cdna2<type>(
                vx, &y[kby], off0 + kbx, kqs,
                s_iq3s_grid, s_iq3xxs_grid, s_iq2xxs_grid, s_iq2xs_grid, s_iq2s_grid, s_iq1s_grid);
            tmp1 += mmvq_call_qk256_cdna2<type>(
                vx, &y[kby], off0 + (int) stride_row_x + kbx, kqs,
                s_iq3s_grid, s_iq3xxs_grid, s_iq2xxs_grid, s_iq2xs_grid, s_iq2s_grid, s_iq1s_grid);
        }
        const float val0 = warp_reduce_sum<warp_size, true>(tmp0);
        const float val1 = warp_reduce_sum<warp_size, true>(tmp1);
        float t0, t1;
        if constexpr (bpi == 8) {
            t0 = __shfl(tv0, (2 * rp + 0) * 8, 64);
            t1 = __shfl(tv0, (2 * rp + 1) * 8, 64);
        } else {
            const float tv_sel = (rp < 2) ? tv0 : tv1;
            const int   rp_loc = rp & 1;
            t0 = __shfl(tv_sel, (2 * rp_loc + 0) * 16, 64);
            t1 = __shfl(tv_sel, (2 * rp_loc + 1) * 16, 64);
        }
        if (lane == 0) {
            dst_base[r0 + 0] = val0 + t0;
            dst_base[r0 + 1] = val1 + t1;
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, dst_ptr, ncols_x, nrows_x, nchannels_y,
        stride_row_x, stride_col_y, stride_col_dst, channel_ratio, stride_channel_x, stride_channel_y,
        stride_channel_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
    NO_DEVICE_CODE;
#endif
}

// ====================================================================================================
// INK2-MMVQ-CDNA2-MOE-COMPACT-WPR-V3:
// CDNA2 (gfx90a) Expert-Grouped (G=4) Packed-Tail Compact WPR MoE kernels (GGML_HIP_MMID_COMPACT_WPR).
// Consumes the on-device compacted [mmid_compact_pair[], n_pairs] emitted by mmid_compact_pairs_kernel
// (zero host sync, 100% HIP-graph capturable, per-layer ids cache shared across gate_up + down_exps).
// Reuses every expert weight block across up to G=4 tokens simultaneously (single weight load & single
// dequant for IQ3_S/IQ4_XS/IQ4_NL/Q4_0/MXFP4; vL1d weight reuse for all other qk256 types), while
// keeping packed-tail 100% lane efficiency for K=1152 (rem=4) & K=2304 (rem=1), <= 64 VGPR, 0 spills.
// ====================================================================================================

static const char mmid_compact_wpr_build_marker[] __attribute__((used)) =
    "ggml-cuda: CDNA2 expert-grouped packed-tail compact WPR MoE INK2-MMVQ-CDNA2-MOE-COMPACT-WPR-V3 (GGML_HIP_MMID_COMPACT_WPR)";
static const char mmid_compact_fuse_build_marker[] __attribute__((used)) =
    "ggml-cuda: INK2-MMID-COMPACT-FUSION-1 CDNA2 compact WPR fused gate+up+SiLU/GeLU/SwiGLU_OAI+bias (GGML_HIP_MMID_COMPACT_FUSE)";

#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)

static __device__ __forceinline__ void vec_dot_iq4_nl_q8_1_vdr4_g4(
        const void * __restrict__ vbq,
        const block_q8_1 * __restrict__ y0, const block_q8_1 * __restrict__ y1,
        const block_q8_1 * __restrict__ y2, const block_q8_1 * __restrict__ y3,
        const uint32_t count, const int kbx,
        float & acc0, float & acc1, float & acc2, float & acc3) {
    const block_iq4_nl * bq4 = (const block_iq4_nl *) vbq + kbx;
    using iq4nl_u32x4_t = __attribute__((ext_vector_type(4))) uint32_t;
    iq4nl_u32x4_t aux_q4;
    __builtin_memcpy(&aux_q4, bq4->qs, sizeof(aux_q4));

    const int * q8_0 = (const int *) y0->qs;
    const int * q8_1 = (const int *) y1->qs;
    const int * q8_2 = (const int *) y2->qs;
    const int * q8_3 = (const int *) y3->qs;

    int sumi0 = 0, sumi1 = 0, sumi2 = 0, sumi3 = 0;
#pragma unroll
    for (int l = 0; l < QI4_NL; ++l) {
        const int2 v = get_int_from_table_16(static_cast<int>(aux_q4[l]), kvalues_iq4nl);
        sumi0 = ggml_cuda_dp4a(v.x, q8_0[l + 0], sumi0);
        sumi0 = ggml_cuda_dp4a(v.y, q8_0[l + 4], sumi0);
        if (count > 1u) {
            sumi1 = ggml_cuda_dp4a(v.x, q8_1[l + 0], sumi1);
            sumi1 = ggml_cuda_dp4a(v.y, q8_1[l + 4], sumi1);
        }
        if (count > 2u) {
            sumi2 = ggml_cuda_dp4a(v.x, q8_2[l + 0], sumi2);
            sumi2 = ggml_cuda_dp4a(v.y, q8_2[l + 4], sumi2);
        }
        if (count > 3u) {
            sumi3 = ggml_cuda_dp4a(v.x, q8_3[l + 0], sumi3);
            sumi3 = ggml_cuda_dp4a(v.y, q8_3[l + 4], sumi3);
        }
    }
    const float d_x = __half2float(bq4->d);
    acc0 += (d_x * __low2float(y0->ds)) * float(sumi0);
    if (count > 1u) { acc1 += (d_x * __low2float(y1->ds)) * float(sumi1); }
    if (count > 2u) { acc2 += (d_x * __low2float(y2->ds)) * float(sumi2); }
    if (count > 3u) { acc3 += (d_x * __low2float(y3->ds)) * float(sumi3); }
}

static __device__ __forceinline__ void vec_dot_mxfp4_q8_1_vdr4_g4(
        const void * __restrict__ vbq,
        const block_q8_1 * __restrict__ y0, const block_q8_1 * __restrict__ y1,
        const block_q8_1 * __restrict__ y2, const block_q8_1 * __restrict__ y3,
        const uint32_t count, const int kbx,
        float & acc0, float & acc1, float & acc2, float & acc3) {
    const block_mxfp4 * bq4 = (const block_mxfp4 *) vbq + kbx;
    using mxfp4_u32x4_t = __attribute__((ext_vector_type(4))) uint32_t;
    mxfp4_u32x4_t aux_q4;
    __builtin_memcpy(&aux_q4, bq4->qs, sizeof(aux_q4));

    const int * q8_0 = (const int *) y0->qs;
    const int * q8_1 = (const int *) y1->qs;
    const int * q8_2 = (const int *) y2->qs;
    const int * q8_3 = (const int *) y3->qs;

    int sumi0 = 0, sumi1 = 0, sumi2 = 0, sumi3 = 0;
#pragma unroll
    for (int l = 0; l < QI_MXFP4; ++l) {
        const int2 v = get_int_from_table_16(static_cast<int>(aux_q4[l]), kvalues_mxfp4);
        sumi0 = ggml_cuda_dp4a(v.x, q8_0[l + 0], sumi0);
        sumi0 = ggml_cuda_dp4a(v.y, q8_0[l + 4], sumi0);
        if (count > 1u) {
            sumi1 = ggml_cuda_dp4a(v.x, q8_1[l + 0], sumi1);
            sumi1 = ggml_cuda_dp4a(v.y, q8_1[l + 4], sumi1);
        }
        if (count > 2u) {
            sumi2 = ggml_cuda_dp4a(v.x, q8_2[l + 0], sumi2);
            sumi2 = ggml_cuda_dp4a(v.y, q8_2[l + 4], sumi2);
        }
        if (count > 3u) {
            sumi3 = ggml_cuda_dp4a(v.x, q8_3[l + 0], sumi3);
            sumi3 = ggml_cuda_dp4a(v.y, q8_3[l + 4], sumi3);
        }
    }
    const float d_x = ggml_cuda_e8m0_to_fp32(bq4->e) * 0.5f;
    acc0 += (d_x * __low2float(y0->ds)) * float(sumi0);
    if (count > 1u) { acc1 += (d_x * __low2float(y1->ds)) * float(sumi1); }
    if (count > 2u) { acc2 += (d_x * __low2float(y2->ds)) * float(sumi2); }
    if (count > 3u) { acc3 += (d_x * __low2float(y3->ds)) * float(sumi3); }
}

static __device__ __forceinline__ void vec_dot_q4_0_q8_1_vdr4_g4(
        const void * __restrict__ vbq,
        const block_q8_1 * __restrict__ y0, const block_q8_1 * __restrict__ y1,
        const block_q8_1 * __restrict__ y2, const block_q8_1 * __restrict__ y3,
        const uint32_t count, const int kbx,
        float & acc0, float & acc1, float & acc2, float & acc3) {
    const block_q4_0 * bq4_0 = (const block_q4_0 *) vbq + kbx;
    using q4_0_u32x2_t = __attribute__((ext_vector_type(2))) uint32_t;

    const int * q8_0 = (const int *) y0->qs;
    const int * q8_1 = (const int *) y1->qs;
    const int * q8_2 = (const int *) y2->qs;
    const int * q8_3 = (const int *) y3->qs;

    int sumi0 = 0, sumi1 = 0, sumi2 = 0, sumi3 = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        q4_0_u32x2_t vh;
        __builtin_memcpy(&vh, bq4_0->qs + 8 * h, sizeof(vh));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = 2 * h + j;
            const uint32_t vi = (j == 0) ? vh[0] : vh[1];
            uint32_t w0 = vi & 0x0f0f0f0fU;
            w0 = (w0 & 0x07070707U) | (((~w0) & 0x08080808U) * 31U);
            uint32_t w1 = (vi >> 4) & 0x0f0f0f0fU;
            w1 = (w1 & 0x07070707U) | (((~w1) & 0x08080808U) * 31U);

            sumi0 = ggml_cuda_dp4a(static_cast<int>(w0), q8_0[i + 0], sumi0);
            sumi0 = ggml_cuda_dp4a(static_cast<int>(w1), q8_0[i + 4], sumi0);
            if (count > 1u) {
                sumi1 = ggml_cuda_dp4a(static_cast<int>(w0), q8_1[i + 0], sumi1);
                sumi1 = ggml_cuda_dp4a(static_cast<int>(w1), q8_1[i + 4], sumi1);
            }
            if (count > 2u) {
                sumi2 = ggml_cuda_dp4a(static_cast<int>(w0), q8_2[i + 0], sumi2);
                sumi2 = ggml_cuda_dp4a(static_cast<int>(w1), q8_2[i + 4], sumi2);
            }
            if (count > 3u) {
                sumi3 = ggml_cuda_dp4a(static_cast<int>(w0), q8_3[i + 0], sumi3);
                sumi3 = ggml_cuda_dp4a(static_cast<int>(w1), q8_3[i + 4], sumi3);
            }
        }
    }
    const float d_x = __half2float(bq4_0->d);
    acc0 += (d_x * __low2float(y0->ds)) * float(sumi0);
    if (count > 1u) { acc1 += (d_x * __low2float(y1->ds)) * float(sumi1); }
    if (count > 2u) { acc2 += (d_x * __low2float(y2->ds)) * float(sumi2); }
    if (count > 3u) { acc3 += (d_x * __low2float(y3->ds)) * float(sumi3); }
}

template <ggml_type type>
static __device__ __forceinline__ void mmvq_call_vdr4_cdna2_g4(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ y0, const block_q8_1 * __restrict__ y1,
        const block_q8_1 * __restrict__ y2, const block_q8_1 * __restrict__ y3,
        const uint32_t count, const int kbx_row,
        float & acc0, float & acc1, float & acc2, float & acc3) {
    if constexpr (type == GGML_TYPE_IQ4_NL) {
        vec_dot_iq4_nl_q8_1_vdr4_g4(vx, y0, y1, y2, y3, count, kbx_row, acc0, acc1, acc2, acc3);
    } else if constexpr (type == GGML_TYPE_Q4_0) {
        vec_dot_q4_0_q8_1_vdr4_g4(vx, y0, y1, y2, y3, count, kbx_row, acc0, acc1, acc2, acc3);
    } else {
        vec_dot_mxfp4_q8_1_vdr4_g4(vx, y0, y1, y2, y3, count, kbx_row, acc0, acc1, acc2, acc3);
    }
}

static __device__ __forceinline__ void vec_dot_iq3_s_q8_1_grid_g4(
        const void * __restrict__ vbq,
        const block_q8_1 * __restrict__ y0, const block_q8_1 * __restrict__ y1,
        const block_q8_1 * __restrict__ y2, const block_q8_1 * __restrict__ y3,
        const uint32_t count, const int kbx, const int iqs,
        const uint32_t * __restrict__ grid,
        float & acc0, float & acc1, float & acc2, float & acc3) {
    const block_iq3_s * bq3 = (const block_iq3_s *) vbq + kbx;

    using iq3s_u32x2_t = __attribute__((ext_vector_type(2))) uint32_t;
    iq3s_u32x2_t qs_packed;
    __builtin_memcpy(&qs_packed, bq3->qs + 4 * iqs, sizeof(qs_packed));
    const uint8_t * qs = (const uint8_t *) &qs_packed;

    const int qh = bq3->qh[iqs / 2];

    uint32_t signs_packed_32;
    __builtin_memcpy(&signs_packed_32, bq3->signs + 4 * (iqs / 2), sizeof(signs_packed_32));

    const int q8_off = iqs / 2;
    int sumi0 = 0, sumi1 = 0, sumi2 = 0, sumi3 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t g0 = grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
        const uint32_t g1 = grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];

        const uint32_t s0 = (signs_packed_32 >> (4 * l0 + 0)) & 0x0Fu;
        const uint32_t s1 = (signs_packed_32 >> (4 * l0 + 4)) & 0x0Fu;
        const int grid_l  = iq3s_apply_signs_hip(g0, s0);
        const int grid_h  = iq3s_apply_signs_hip(g1, s1);

        sumi0 = ggml_cuda_dp4a(grid_l, get_int_b4(y0[q8_off].qs, l0 + 0), sumi0);
        sumi0 = ggml_cuda_dp4a(grid_h, get_int_b4(y0[q8_off].qs, l0 + 1), sumi0);
        if (count > 1u) {
            sumi1 = ggml_cuda_dp4a(grid_l, get_int_b4(y1[q8_off].qs, l0 + 0), sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, get_int_b4(y1[q8_off].qs, l0 + 1), sumi1);
        }
        if (count > 2u) {
            sumi2 = ggml_cuda_dp4a(grid_l, get_int_b4(y2[q8_off].qs, l0 + 0), sumi2);
            sumi2 = ggml_cuda_dp4a(grid_h, get_int_b4(y2[q8_off].qs, l0 + 1), sumi2);
        }
        if (count > 3u) {
            sumi3 = ggml_cuda_dp4a(grid_l, get_int_b4(y3[q8_off].qs, l0 + 0), sumi3);
            sumi3 = ggml_cuda_dp4a(grid_h, get_int_b4(y3[q8_off].qs, l0 + 1), sumi3);
        }
    }

    const int   sc  = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    const float d_x = __half2float(bq3->d);
    acc0 += (d_x * __low2float(y0[q8_off].ds)) * float(sumi0 * sc);
    if (count > 1u) { acc1 += (d_x * __low2float(y1[q8_off].ds)) * float(sumi1 * sc); }
    if (count > 2u) { acc2 += (d_x * __low2float(y2[q8_off].ds)) * float(sumi2 * sc); }
    if (count > 3u) { acc3 += (d_x * __low2float(y3[q8_off].ds)) * float(sumi3 * sc); }
}

static __device__ __forceinline__ void vec_dot_iq2_xxs_q8_1_grid_g4(
        const void * __restrict__ vbq,
        const block_q8_1 * __restrict__ y0, const block_q8_1 * __restrict__ y1,
        const block_q8_1 * __restrict__ y2, const block_q8_1 * __restrict__ y3,
        const uint32_t count, const int kbx, const int iqs,
        const uint2 * __restrict__ grid,
        float & acc0, float & acc1, float & acc2, float & acc3) {
    const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx;

    using iq2_u32x2_t = __attribute__((ext_vector_type(2))) uint32_t;
    iq2_u32x2_t packed;
    __builtin_memcpy(&packed, ((const uint8_t *) bq2->qs) + 4 * iqs, sizeof(packed));
    const uint32_t q2    = packed[0];
    const uint32_t aux32 = packed[1];

    const int q8_off = iqs / 2;
    int sumi0 = 0, sumi1 = 0, sumi2 = 0, sumi3 = 0;
#pragma unroll 2
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2    grid_pos = grid[(q2 >> (4 * k0)) & 0xFFu];
        const uint32_t s8       = iq_unpack_ksigns_8b_hip(static_cast<uint8_t>(aux32 >> (7 * k0 / 2)));
        const int      grid0    = iq_apply_signs_hip(grid_pos.x, s8 & 0x0Fu);
        const int      grid1    = iq_apply_signs_hip(grid_pos.y, (s8 >> 4) & 0x0Fu);

        sumi0 = ggml_cuda_dp4a(grid0, get_int_b4(y0[q8_off].qs, k0 + 0), sumi0);
        sumi0 = ggml_cuda_dp4a(grid1, get_int_b4(y0[q8_off].qs, k0 + 1), sumi0);
        if (count > 1u) {
            sumi1 = ggml_cuda_dp4a(grid0, get_int_b4(y1[q8_off].qs, k0 + 0), sumi1);
            sumi1 = ggml_cuda_dp4a(grid1, get_int_b4(y1[q8_off].qs, k0 + 1), sumi1);
        }
        if (count > 2u) {
            sumi2 = ggml_cuda_dp4a(grid0, get_int_b4(y2[q8_off].qs, k0 + 0), sumi2);
            sumi2 = ggml_cuda_dp4a(grid1, get_int_b4(y2[q8_off].qs, k0 + 1), sumi2);
        }
        if (count > 3u) {
            sumi3 = ggml_cuda_dp4a(grid0, get_int_b4(y3[q8_off].qs, k0 + 0), sumi3);
            sumi3 = ggml_cuda_dp4a(grid1, get_int_b4(y3[q8_off].qs, k0 + 1), sumi3);
        }
    }

    const int   ls  = (aux32 >> 27) | 1;
    const float d_x = __half2float(bq2->d);
    acc0 += (d_x * __low2float(y0[q8_off].ds)) * (float(sumi0 * ls) * 0.125f);
    if (count > 1u) { acc1 += (d_x * __low2float(y1[q8_off].ds)) * (float(sumi1 * ls) * 0.125f); }
    if (count > 2u) { acc2 += (d_x * __low2float(y2[q8_off].ds)) * (float(sumi2 * ls) * 0.125f); }
    if (count > 3u) { acc3 += (d_x * __low2float(y3[q8_off].ds)) * (float(sumi3 * ls) * 0.125f); }
}

static __device__ __forceinline__ void vec_dot_iq4_xs_q8_1_g4(
        const void * __restrict__ vbq,
        const block_q8_1 * __restrict__ y0, const block_q8_1 * __restrict__ y1,
        const block_q8_1 * __restrict__ y2, const block_q8_1 * __restrict__ y3,
        const uint32_t count, const int kbx, const int iqs,
        float & acc0, float & acc1, float & acc2, float & acc3) {
    const block_iq4_xs * bq4 = (const block_iq4_xs *) vbq + kbx;

    const int q8_off = iqs / 4;
    int sumi0 = 0, sumi1 = 0, sumi2 = 0, sumi3 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int  aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v      = get_int_from_table_16(aux_q4, kvalues_iq4nl);

        sumi0 = ggml_cuda_dp4a(v.x, get_int_b4(y0[q8_off].qs, j + 0), sumi0);
        sumi0 = ggml_cuda_dp4a(v.y, get_int_b4(y0[q8_off].qs, j + 4), sumi0);
        if (count > 1u) {
            sumi1 = ggml_cuda_dp4a(v.x, get_int_b4(y1[q8_off].qs, j + 0), sumi1);
            sumi1 = ggml_cuda_dp4a(v.y, get_int_b4(y1[q8_off].qs, j + 4), sumi1);
        }
        if (count > 2u) {
            sumi2 = ggml_cuda_dp4a(v.x, get_int_b4(y2[q8_off].qs, j + 0), sumi2);
            sumi2 = ggml_cuda_dp4a(v.y, get_int_b4(y2[q8_off].qs, j + 4), sumi2);
        }
        if (count > 3u) {
            sumi3 = ggml_cuda_dp4a(v.x, get_int_b4(y3[q8_off].qs, j + 0), sumi3);
            sumi3 = ggml_cuda_dp4a(v.y, get_int_b4(y3[q8_off].qs, j + 4), sumi3);
        }
    }

    const int   ls  = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    const int   sc  = ls - 32;
    const float d_x = __half2float(bq4->d);
    acc0 += (d_x * __low2float(y0[q8_off].ds)) * float(sumi0 * sc);
    if (count > 1u) { acc1 += (d_x * __low2float(y1[q8_off].ds)) * float(sumi1 * sc); }
    if (count > 2u) { acc2 += (d_x * __low2float(y2[q8_off].ds)) * float(sumi2 * sc); }
    if (count > 3u) { acc3 += (d_x * __low2float(y3[q8_off].ds)) * float(sumi3 * sc); }
}

// Same arithmetic as vec_dot_q4_K_q8_1. The weights are loaded and decoded once for up to 4 tokens.
static __device__ __forceinline__ void vec_dot_q4_K_q8_1_g4(
        const void * __restrict__ vbq,
        const block_q8_1 * __restrict__ y0, const block_q8_1 * __restrict__ y1,
        const block_q8_1 * __restrict__ y2, const block_q8_1 * __restrict__ y3,
        const uint32_t count, const int kbx, const int iqs,
        float & acc0, float & acc1, float & acc2, float & acc3) {
    const q4_K_b4_weight w = load_q4_K_b4_weight((const block_q4_K *) vbq + kbx, iqs);
    acc0 += vec_dot_q4_K_q8_1_b4(w, y0, iqs);
    if (count > 1u) { acc1 += vec_dot_q4_K_q8_1_b4(w, y1, iqs); }
    if (count > 2u) { acc2 += vec_dot_q4_K_q8_1_b4(w, y2, iqs); }
    if (count > 3u) { acc3 += vec_dot_q4_K_q8_1_b4(w, y3, iqs); }
}

// GGML_HIP_Q4_COMPACT_G4 (default 1, 0 = reload per token): Q4_K decode-once in the compact qk256 MoE kernels.
// decode_mode: 0 = generic loop, 1 = IQ3_S/IQ4_XS (compact_fused default), 2 = IQ2_XXS decode-once (qk256_compact)
template <ggml_type type, int decode_mode = 1>
static __device__ __forceinline__ void mmvq_call_qk256_cdna2_g4(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ y0, const block_q8_1 * __restrict__ y1,
        const block_q8_1 * __restrict__ y2, const block_q8_1 * __restrict__ y3,
        const uint32_t count, const int kbx_row, const int kqs,
        const uint32_t * __restrict__ s_iq3s_grid,
        const uint32_t * __restrict__ s_iq3xxs_grid,
        const uint2    * __restrict__ s_iq2xxs_grid,
        const uint2    * __restrict__ s_iq2xs_grid,
        const uint2    * __restrict__ s_iq2s_grid,
        const uint32_t * __restrict__ s_iq1s_grid,
        float & acc0, float & acc1, float & acc2, float & acc3) {
    if constexpr (decode_mode == 1 && type == GGML_TYPE_IQ3_S) {
        vec_dot_iq3_s_q8_1_grid_g4(vx, y0, y1, y2, y3, count, kbx_row, kqs, s_iq3s_grid, acc0, acc1, acc2, acc3);
    } else if constexpr (decode_mode == 2 && type == GGML_TYPE_IQ2_XXS) {
        vec_dot_iq2_xxs_q8_1_grid_g4(vx, y0, y1, y2, y3, count, kbx_row, kqs, s_iq2xxs_grid, acc0, acc1, acc2, acc3);
    } else if constexpr (decode_mode == 1 && type == GGML_TYPE_IQ4_XS) {
        vec_dot_iq4_xs_q8_1_g4(vx, y0, y1, y2, y3, count, kbx_row, kqs, acc0, acc1, acc2, acc3);
    } else if constexpr (decode_mode != 0 && type == GGML_TYPE_Q4_K) {
        vec_dot_q4_K_q8_1_g4(vx, y0, y1, y2, y3, count, kbx_row, kqs, acc0, acc1, acc2, acc3);
    } else {
        // Generic fallback: re-reads the weight block per token, branchless accumulation avoids
        // the LLVM SwitchToLookupTable stack alloca.
#pragma unroll 1
        for (uint32_t g = 0u; g < count; ++g) {
            const block_q8_1 * yg = (g == 0u) ? y0 : (g == 1u) ? y1 : (g == 2u) ? y2 : y3;
            const float val = mmvq_call_qk256_cdna2<type>(
                vx, yg, kbx_row, kqs,
                s_iq3s_grid, s_iq3xxs_grid, s_iq2xxs_grid, s_iq2xs_grid, s_iq2s_grid, s_iq1s_grid);
            acc0 += (g == 0u) ? val : 0.0f;
            acc1 += (g == 1u) ? val : 0.0f;
            acc2 += (g == 2u) ? val : 0.0f;
            acc3 += (g == 3u) ? val : 0.0f;
        }
    }
}

#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)

template <ggml_type type, int c_tail_rem>
__launch_bounds__(4 * 64, 4)
static __global__ void mul_mat_vec_q_lowquant_wpr_moe_vdr4_compact(
        const void * vx_ptr, const void * vy_ptr,
        const mmid_compact_pair * pairs_ptr, const uint32_t * n_pairs_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst) {
    static_assert(type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_MXFP4,
        "mul_mat_vec_q_lowquant_wpr_moe_vdr4_compact only supports IQ4_NL, Q4_0, MXFP4");
    static_assert(c_tail_rem == 0 || c_tail_rem == 4, "c_tail_rem must be 0 or 4");
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int c_nwarps = 4;
    constexpr int c_rpw    = 4;                // 2 rows per half-wave -> 4 rows/warp
    constexpr int c_rpb    = c_nwarps * c_rpw; // 16 rows/CTA

    const uint32_t pair_idx = blockIdx.y;
    ggml_cuda_pdl_sync();
    if (pair_idx >= *n_pairs_ptr) {
        ggml_cuda_pdl_lc();
        return;
    }

    const mmid_compact_pair pair = pairs_ptr[pair_idx];
    const uint32_t count = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(pair.count)));
    const int expert_id  = __builtin_amdgcn_readfirstlane(pair.expert_id);
    if (count == 0u || expert_id < 0) {
        ggml_cuda_pdl_lc();
        return;
    }

    const void       * GGML_CUDA_RESTRICT vx     = vx_ptr;
    const block_q8_1 * GGML_CUDA_RESTRICT y_base = (const block_q8_1 *) vy_ptr;
    float            * GGML_CUDA_RESTRICT dst    = dst_ptr;

    __shared__ float s_tail_lds[c_tail_rem > 0 ? c_rpb : 1][c_tail_rem > 0 ? MMID_COMPACT_GROUP_MAX : 1];

    const uint32_t e0 = pair.entries[0];
    const uint32_t t0 = mmid_compact_entry_token(e0);
    const uint32_t s0 = mmid_compact_entry_slot(e0);
    const block_q8_1 * y0 = y_base + fastmodulo(s0, nchannels_y) * stride_channel_y + t0 * stride_col_y;

    const block_q8_1 * y1 = y0;
    const block_q8_1 * y2 = y0;
    const block_q8_1 * y3 = y0;
    if (count > 1u) {
        const uint32_t e1 = pair.entries[1];
        y1 = y_base + fastmodulo(mmid_compact_entry_slot(e1), nchannels_y) * stride_channel_y
                    + mmid_compact_entry_token(e1) * stride_col_y;
    }
    if (count > 2u) {
        const uint32_t e2 = pair.entries[2];
        y2 = y_base + fastmodulo(mmid_compact_entry_slot(e2), nchannels_y) * stride_channel_y
                    + mmid_compact_entry_token(e2) * stride_col_y;
    }
    if (count > 3u) {
        const uint32_t e3 = pair.entries[3];
        y3 = y_base + fastmodulo(mmid_compact_entry_slot(e3), nchannels_y) * stride_channel_y
                    + mmid_compact_entry_token(e3) * stride_col_y;
    }

    const int      lane    = static_cast<int>(threadIdx.x);
    const int      warp    = static_cast<int>(threadIdx.y);
    const int      half    = lane >> 5;
    const int      sub32   = lane & 31;
    const uint32_t row_cta = c_rpb * blockIdx.x;

    const int kbx_base_cta     = static_cast<int>(static_cast<uint32_t>(pair.expert_id) * stride_channel_x + row_cta * stride_row_x);
    const int blocks_per_row_x = static_cast<int>(ncols_x / 32u);
    const int kbx_full         = blocks_per_row_x - c_tail_rem;

    const int      row_local_a = 4 * warp + 2 * half;
    const int      row_local_b = row_local_a + 1;
    const uint32_t row_a       = row_cta + static_cast<uint32_t>(row_local_a);
    const uint32_t row_b       = row_a + 1u;
    const bool     ok_a        = row_a < nrows_x;
    const bool     ok_b        = row_b < nrows_x;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float bcc0 = 0.0f, bcc1 = 0.0f, bcc2 = 0.0f, bcc3 = 0.0f;
    if (ok_a) {
        const int off_a = kbx_base_cta + row_local_a * static_cast<int>(stride_row_x);
        const int off_b = off_a + static_cast<int>(stride_row_x);
        if (count == 1u) {
#pragma unroll 1
            for (int kbx = sub32; kbx < kbx_full; kbx += 32) {
                acc0 += mmvq_call_vdr4_cdna2<type>(vx, y0 + kbx, off_a + kbx);
                if (ok_b) {
                    bcc0 += mmvq_call_vdr4_cdna2<type>(vx, y0 + kbx, off_b + kbx);
                }
            }
        } else {
#pragma unroll 1
            for (int kbx = sub32; kbx < kbx_full; kbx += 32) {
                mmvq_call_vdr4_cdna2_g4<type>(
                    vx, y0 + kbx, y1 + kbx, y2 + kbx, y3 + kbx,
                    count, off_a + kbx, acc0, acc1, acc2, acc3);
                if (ok_b) {
                    mmvq_call_vdr4_cdna2_g4<type>(
                        vx, y0 + kbx, y1 + kbx, y2 + kbx, y3 + kbx,
                        count, off_b + kbx, bcc0, bcc1, bcc2, bcc3);
                }
            }
        }
    }

    // Tail issued AFTER the main loop so HBM loads of all warps start immediately.
    if constexpr (c_tail_rem == 4) {
        if (warp == 0) {
            const int r_tail = lane >> 2;
            const int sub4   = lane & 3;
            const int kbx_t  = kbx_full + sub4;
            float tv0 = 0.0f, tv1 = 0.0f, tv2 = 0.0f, tv3 = 0.0f;
            if (row_cta + static_cast<uint32_t>(r_tail) < nrows_x) {
                mmvq_call_vdr4_cdna2_g4<type>(
                    vx, y0 + kbx_t, y1 + kbx_t, y2 + kbx_t, y3 + kbx_t,
                    count, kbx_base_cta + r_tail * static_cast<int>(stride_row_x) + kbx_t,
                    tv0, tv1, tv2, tv3);
            }
            tv0 = warp_reduce_sum<4>(tv0);
            if (count > 1u) { tv1 = warp_reduce_sum<4>(tv1); }
            if (count > 2u) { tv2 = warp_reduce_sum<4>(tv2); }
            if (count > 3u) { tv3 = warp_reduce_sum<4>(tv3); }
            if (sub4 == 0) {
                s_tail_lds[r_tail][0] = tv0;
                if (count > 1u) { s_tail_lds[r_tail][1] = tv1; }
                if (count > 2u) { s_tail_lds[r_tail][2] = tv2; }
                if (count > 3u) { s_tail_lds[r_tail][3] = tv3; }
            }
        }
    }

    ggml_cuda_pdl_lc();

    acc0 = warp_reduce_sum<32>(acc0);
    bcc0 = warp_reduce_sum<32>(bcc0);
    if (count > 1u) { acc1 = warp_reduce_sum<32>(acc1); bcc1 = warp_reduce_sum<32>(bcc1); }
    if (count > 2u) { acc2 = warp_reduce_sum<32>(acc2); bcc2 = warp_reduce_sum<32>(bcc2); }
    if (count > 3u) { acc3 = warp_reduce_sum<32>(acc3); bcc3 = warp_reduce_sum<32>(bcc3); }

    if constexpr (c_tail_rem == 4) {
        __syncthreads();
    }

    if (sub32 == 0 && ok_a) {
        const uint32_t d0 = s0 * stride_channel_dst + t0 * stride_col_dst;
        uint32_t d1 = 0u, d2 = 0u, d3 = 0u;
        if (count > 1u) { const uint32_t e = pair.entries[1]; d1 = mmid_compact_entry_slot(e) * stride_channel_dst + mmid_compact_entry_token(e) * stride_col_dst; }
        if (count > 2u) { const uint32_t e = pair.entries[2]; d2 = mmid_compact_entry_slot(e) * stride_channel_dst + mmid_compact_entry_token(e) * stride_col_dst; }
        if (count > 3u) { const uint32_t e = pair.entries[3]; d3 = mmid_compact_entry_slot(e) * stride_channel_dst + mmid_compact_entry_token(e) * stride_col_dst; }
#define VDR4C_STORE(ROW, RL, A0, A1, A2, A3) \
        dst[d0 + (ROW)] = (A0) + ((c_tail_rem == 4) ? s_tail_lds[RL][0] : 0.0f); \
        if (count > 1u) { dst[d1 + (ROW)] = (A1) + ((c_tail_rem == 4) ? s_tail_lds[RL][1] : 0.0f); } \
        if (count > 2u) { dst[d2 + (ROW)] = (A2) + ((c_tail_rem == 4) ? s_tail_lds[RL][2] : 0.0f); } \
        if (count > 3u) { dst[d3 + (ROW)] = (A3) + ((c_tail_rem == 4) ? s_tail_lds[RL][3] : 0.0f); }
        VDR4C_STORE(row_a, row_local_a, acc0, acc1, acc2, acc3)
        if (ok_b) {
            VDR4C_STORE(row_b, row_local_b, bcc0, bcc1, bcc2, bcc3)
        }
#undef VDR4C_STORE
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, pairs_ptr, n_pairs_ptr, dst_ptr, ncols_x, nchannels_y, nrows_x,
        stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

template <ggml_type type, int c_nwarps, int c_tail_rem, int decode_mode = 2>
__launch_bounds__(c_nwarps * 64, 1)
static __global__ void mul_mat_vec_q_lowquant_wpr_moe_qk256_compact(
        const void * vx_ptr, const void * vy_ptr,
        const mmid_compact_pair * pairs_ptr, const uint32_t * n_pairs_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst) {
    static_assert(ggml_cuda_type_traits<type>::qk == 256, "qk must be 256");
    constexpr int lpb = ggml_cuda_type_traits<type>::qi / get_vdr_mmvq(type);
    static_assert(lpb == 8 || lpb == 16, "qi/vdr must be 8 (8 blocks/wave) or 16 (4 blocks/wave)");
    static_assert(c_nwarps == 8, "c_nwarps must be 8 for compact qk256 WPR");
    static_assert(c_tail_rem == 0 || c_tail_rem == 1, "c_tail_rem must be 0 or 1");
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int warp_size = 64;
    constexpr int c_rpw     = 8;                // WAVE 16A: 8 rows/warp -> 64 rows/CTA (4x fewer LUT LDS reloads & empty CTAs, 100% tail warp utilization)
    constexpr int c_rpb     = c_nwarps * c_rpw; // 64 rows/CTA
    constexpr int vdr       = get_vdr_mmvq(type);
    constexpr int bpi       = warp_size / lpb;  // 8 for IQ1/IQ2/IQ3/IQ4_XS, 4 for Q4_K/Q5_K
    constexpr int nthreads  = c_nwarps * warp_size;

    const uint32_t pair_idx = blockIdx.y;
    ggml_cuda_pdl_sync();
    if (pair_idx >= *n_pairs_ptr) {
        ggml_cuda_pdl_lc();
        return;
    }

    const mmid_compact_pair pair = pairs_ptr[pair_idx];
    const uint32_t count = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(pair.count)));
    const int expert_id  = __builtin_amdgcn_readfirstlane(pair.expert_id);
    if (count == 0u || expert_id < 0) {
        ggml_cuda_pdl_lc();
        return;
    }

    const void       * GGML_CUDA_RESTRICT vx     = vx_ptr;
    const block_q8_1 * GGML_CUDA_RESTRICT y_base = (const block_q8_1 *) vy_ptr;
    float            * GGML_CUDA_RESTRICT dst    = dst_ptr;

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int tid  = warp * warp_size + lane;

    [[maybe_unused]] uint32_t * s_iq3s_grid   = nullptr;
    [[maybe_unused]] uint32_t * s_iq3xxs_grid = nullptr;
    [[maybe_unused]] uint2    * s_iq2xxs_grid = nullptr;
    [[maybe_unused]] uint2    * s_iq2xs_grid  = nullptr;
    [[maybe_unused]] uint2    * s_iq2s_grid   = nullptr;
    [[maybe_unused]] uint32_t * s_iq1s_grid   = nullptr;
    if constexpr (type == GGML_TYPE_IQ3_S) {
        __shared__ uint32_t iq3s_grid_lds[512];
        if (tid < 512) {
            iq3s_grid_lds[tid] = iq3s_grid[tid];
        }
        __syncthreads();
        s_iq3s_grid = iq3s_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        __shared__ uint32_t iq3xxs_grid_lds[256];
        if (tid < 256) {
            iq3xxs_grid_lds[tid] = iq3xxs_grid[tid];
        }
        __syncthreads();
        s_iq3xxs_grid = iq3xxs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        __shared__ uint2 iq2xxs_grid_lds[256];
        const uint2 * src_grid = (const uint2 *) iq2xxs_grid;
        if (tid < 256) {
            iq2xxs_grid_lds[tid] = src_grid[tid];
        }
        __syncthreads();
        s_iq2xxs_grid = iq2xxs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        __shared__ uint2 iq2xs_grid_lds[512];
        const uint2 * src_grid = (const uint2 *) iq2xs_grid;
        if (tid < 512) {
            iq2xs_grid_lds[tid] = src_grid[tid];
        }
        __syncthreads();
        s_iq2xs_grid = iq2xs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        __shared__ uint2 iq2s_grid_lds[1024];
        const uint2 * src_grid = (const uint2 *) iq2s_grid;
        for (int g = tid; g < 1024; g += nthreads) {
            iq2s_grid_lds[g] = src_grid[g];
        }
        __syncthreads();
        s_iq2s_grid = iq2s_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ1_S) {
        __shared__ uint32_t iq1s_grid_lds[2048];
        for (int g = tid; g < 2048; g += nthreads) {
            iq1s_grid_lds[g] = iq1s_grid_gpu[g];
        }
        __syncthreads();
        s_iq1s_grid = iq1s_grid_lds;
    }

    __shared__ float s_tail_lds[c_tail_rem > 0 ? c_rpb : 1][c_tail_rem > 0 ? MMID_COMPACT_GROUP_MAX : 1];

    const uint32_t e0 = pair.entries[0];
    const block_q8_1 * y0 = y_base + fastmodulo(mmid_compact_entry_slot(e0), nchannels_y) * stride_channel_y
                                   + mmid_compact_entry_token(e0) * stride_col_y;

    const uint32_t row_cta          = c_rpb * blockIdx.x;
    const int      kbx_base_cta     = static_cast<int>(static_cast<uint32_t>(pair.expert_id) * stride_channel_x + row_cta * stride_row_x);
    const int      blocks_per_row_x = static_cast<int>(ncols_x / 256u);
    const int      kbx_full         = blocks_per_row_x - c_tail_rem;
    const int      kbx0             = lane / lpb;
    const int      kqs              = vdr * (lane & (lpb - 1));

    if (count == 1u) {
        // Fast path (~57% of pairs in 128-expert Ink2 n=16): no y1..y3 setup or multi-token branching;
        // #pragma unroll 1 over c_rpw keeps VGPRs <= 64 (8 waves/SIMD, 0 spills).
        if constexpr (c_tail_rem == 1) {
            constexpr int tail_warps = c_rpb / bpi; // 8 for lpb==8 (100% of 8 warps), 16 for lpb==16 (2 full passes)
            for (int tw = warp; tw < tail_warps; tw += c_nwarps) {
                const int r_tail = tw * bpi + kbx0;
                const int kby_t  = kbx_full * 8;
                float tv0 = 0.0f;
                if (row_cta + static_cast<uint32_t>(r_tail) < nrows_x) {
                    tv0 = mmvq_call_qk256_cdna2<type>(
                        vx, y0 + kby_t, kbx_base_cta + r_tail * static_cast<int>(stride_row_x) + kbx_full, kqs,
                        s_iq3s_grid, s_iq3xxs_grid, s_iq2xxs_grid, s_iq2xs_grid, s_iq2s_grid, s_iq1s_grid);
                }
                tv0 = warp_reduce_sum<lpb>(tv0);
                if ((lane & (lpb - 1)) == 0) {
                    s_tail_lds[r_tail][0] = tv0;
                }
            }
            __syncthreads();
        }
        const uint32_t d0 = mmid_compact_entry_slot(e0) * stride_channel_dst + mmid_compact_entry_token(e0) * stride_col_dst;
#pragma unroll 1
        for (int r = 0; r < c_rpw; ++r) {
            const int      row_local = r * c_nwarps + warp;
            const uint32_t row       = row_cta + static_cast<uint32_t>(row_local);
            float a0 = 0.0f;
            if (row < nrows_x) {
                const int off_row = kbx_base_cta + row_local * static_cast<int>(stride_row_x);
                for (int kbx = kbx0; kbx < kbx_full; kbx += bpi) {
                    const int kby = kbx * 8;
                    a0 += mmvq_call_qk256_cdna2<type>(
                        vx, y0 + kby, off_row + kbx, kqs,
                        s_iq3s_grid, s_iq3xxs_grid, s_iq2xxs_grid, s_iq2xs_grid, s_iq2s_grid, s_iq1s_grid);
                }
            }
            if (r == c_rpw - 1) {
                ggml_cuda_pdl_lc();
            }
            a0 = warp_reduce_sum<warp_size, true>(a0);
            if (lane == 0 && row < nrows_x) {
                dst[d0 + row] = a0 + ((c_tail_rem == 1) ? s_tail_lds[row_local][0] : 0.0f);
            }
        }
        return;
    }

    const uint32_t d0 = mmid_compact_entry_slot(e0) * stride_channel_dst + mmid_compact_entry_token(e0) * stride_col_dst;
    uint32_t d1 = 0u, d2 = 0u, d3 = 0u;
    const block_q8_1 * y1 = y0;
    const block_q8_1 * y2 = y0;
    const block_q8_1 * y3 = y0;
    if (count > 1u) {
        const uint32_t e1 = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(pair.entries[1])));
        y1 = y_base + fastmodulo(mmid_compact_entry_slot(e1), nchannels_y) * stride_channel_y
                    + mmid_compact_entry_token(e1) * stride_col_y;
        d1 = mmid_compact_entry_slot(e1) * stride_channel_dst + mmid_compact_entry_token(e1) * stride_col_dst;
    }
    if (count > 2u) {
        const uint32_t e2 = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(pair.entries[2])));
        y2 = y_base + fastmodulo(mmid_compact_entry_slot(e2), nchannels_y) * stride_channel_y
                    + mmid_compact_entry_token(e2) * stride_col_y;
        d2 = mmid_compact_entry_slot(e2) * stride_channel_dst + mmid_compact_entry_token(e2) * stride_col_dst;
    }
    if (count > 3u) {
        const uint32_t e3 = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(pair.entries[3])));
        y3 = y_base + fastmodulo(mmid_compact_entry_slot(e3), nchannels_y) * stride_channel_y
                    + mmid_compact_entry_token(e3) * stride_col_y;
        d3 = mmid_compact_entry_slot(e3) * stride_channel_dst + mmid_compact_entry_token(e3) * stride_col_dst;
    }

    if constexpr (c_tail_rem == 1) {
        constexpr int tail_warps = c_rpb / bpi; // 8 for lpb==8 (100% of 8 warps), 16 for lpb==16 (2 full passes)
        for (int tw = warp; tw < tail_warps; tw += c_nwarps) {
            const int r_tail = tw * bpi + kbx0;
            const int kby_t  = kbx_full * 8;
            float tv0 = 0.0f, tv1 = 0.0f, tv2 = 0.0f, tv3 = 0.0f;
            if (row_cta + static_cast<uint32_t>(r_tail) < nrows_x) {
                mmvq_call_qk256_cdna2_g4<type, decode_mode>(
                    vx, y0 + kby_t, y1 + kby_t, y2 + kby_t, y3 + kby_t,
                    count, kbx_base_cta + r_tail * static_cast<int>(stride_row_x) + kbx_full, kqs,
                    s_iq3s_grid, s_iq3xxs_grid, s_iq2xxs_grid, s_iq2xs_grid, s_iq2s_grid, s_iq1s_grid,
                    tv0, tv1, tv2, tv3);
            }
            tv0 = warp_reduce_sum<lpb>(tv0);
            if (count > 1u) { tv1 = warp_reduce_sum<lpb>(tv1); }
            if (count > 2u) { tv2 = warp_reduce_sum<lpb>(tv2); }
            if (count > 3u) { tv3 = warp_reduce_sum<lpb>(tv3); }
            if ((lane & (lpb - 1)) == 0) {
                s_tail_lds[r_tail][0] = tv0;
                if (count > 1u) { s_tail_lds[r_tail][1] = tv1; }
                if (count > 2u) { s_tail_lds[r_tail][2] = tv2; }
                if (count > 3u) { s_tail_lds[r_tail][3] = tv3; }
            }
        }
        __syncthreads();
    }

#pragma unroll 1
    for (int r = 0; r < c_rpw; ++r) {
        const int      row_local = r * c_nwarps + warp;
        const uint32_t row       = row_cta + static_cast<uint32_t>(row_local);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (row < nrows_x) {
            const int off_row = kbx_base_cta + row_local * static_cast<int>(stride_row_x);
            for (int kbx = kbx0; kbx < kbx_full; kbx += bpi) {
                const int kby = kbx * 8;
                mmvq_call_qk256_cdna2_g4<type, decode_mode>(
                    vx, y0 + kby, y1 + kby, y2 + kby, y3 + kby,
                    count, off_row + kbx, kqs,
                    s_iq3s_grid, s_iq3xxs_grid, s_iq2xxs_grid, s_iq2xs_grid, s_iq2s_grid, s_iq1s_grid,
                    acc0, acc1, acc2, acc3);
            }
        }

        if (r == c_rpw - 1) {
            ggml_cuda_pdl_lc();
        }

        acc0 = warp_reduce_sum<warp_size, true>(acc0);
        if (count > 1u) { acc1 = warp_reduce_sum<warp_size, true>(acc1); }
        if (count > 2u) { acc2 = warp_reduce_sum<warp_size, true>(acc2); }
        if (count > 3u) { acc3 = warp_reduce_sum<warp_size, true>(acc3); }

        if (lane == 0 && row < nrows_x) {
            dst[d0 + row] = acc0 + ((c_tail_rem == 1) ? s_tail_lds[row_local][0] : 0.0f);
            if (count > 1u) { dst[d1 + row] = acc1 + ((c_tail_rem == 1) ? s_tail_lds[row_local][1] : 0.0f); }
            if (count > 2u) { dst[d2 + row] = acc2 + ((c_tail_rem == 1) ? s_tail_lds[row_local][2] : 0.0f); }
            if (count > 3u) { dst[d3 + row] = acc3 + ((c_tail_rem == 1) ? s_tail_lds[row_local][3] : 0.0f); }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, pairs_ptr, n_pairs_ptr, dst_ptr, ncols_x, nrows_x, nchannels_y,
        stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

template <ggml_type type>
static void launch_moe_vdr4_compact(
        const void * vx, const void * vy,
        const mmid_compact_pair * pairs, const uint32_t * n_pairs, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const int max_pairs, cudaStream_t stream) {
    const uint32_t nblocks_x = ncols_x / 32u;
    const bool use_tail4 = (nblocks_x >= 36u && (nblocks_x % 32u) == 4u);
    const dim3 block_nums((nrows_x + 15u) / 16u, static_cast<uint32_t>(max_pairs), 1u);
    const dim3 block_dims(64u, 4u, 1u);
    const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
    if (use_tail4) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_vdr4_compact<type, 4>, lp,
            vx, vy, pairs, n_pairs, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_vdr4_compact<type, 0>, lp,
            vx, vy, pairs, n_pairs, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst);
    }
}

static bool ggml_cuda_q4_compact_g4_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_HIP_Q4_COMPACT_G4");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return enabled;
}

template <ggml_type type, int decode_mode = 2>
static void launch_moe_qk256_compact(
        const void * vx, const void * vy,
        const mmid_compact_pair * pairs, const uint32_t * n_pairs, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const int max_pairs, cudaStream_t stream) {
    constexpr uint32_t bpi = 64u / (ggml_cuda_type_traits<type>::qi / get_vdr_mmvq(type));
    const uint32_t nblocks_x = ncols_x / 256u;
    const bool use_tail1 = (nblocks_x >= bpi + 1u && (nblocks_x % bpi) == 1u);
    const dim3 block_nums((nrows_x + 63u) / 64u, static_cast<uint32_t>(max_pairs), 1u);
    const dim3 block_dims(64u, 8u, 1u);
    const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
    if (use_tail1) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_qk256_compact<type, 8, 1, decode_mode>, lp,
            vx, vy, pairs, n_pairs, dst, ncols_x, nrows_x, nchannels_y,
            stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_qk256_compact<type, 8, 0, decode_mode>, lp,
            vx, vy, pairs, n_pairs, dst, ncols_x, nrows_x, nchannels_y,
            stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst);
    }
}

// ====================================================================================================
// INK2-NVFP4-CDNA2-WPR-1 (Wave 29A):
// Zero-barrier CDNA2 (gfx90a) packed-tail WPR + G=4 expert-grouped compact WPR kernels for GGML_TYPE_NVFP4
// (GGML_HIP_NVFP4_WPR=1 default ON, =0 reverts cleanly to generic mul_mat_vec_q / MMQ).
// Supports optional per-expert/scalar F32 x_scale fusion directly in the epilogue (0 extra launches).
// ====================================================================================================
static const char nvfp4_wpr_build_marker[] __attribute__((used)) =
    "ggml-cuda: INK2-NVFP4-CDNA2-WPR-1 packed-tail WPR + G=4 compact WPR with x_scale fusion (GGML_HIP_NVFP4_WPR)";

static bool ggml_cuda_nvfp4_wpr_enabled() {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_NVFP4_WPR");
        return (e == nullptr || e[0] == '\0') ? true : (atoi(e) != 0);
    }();
    return enabled;
}

template <bool c_halfwave, int c_tail_rem>
__launch_bounds__(4 * 64, 4)
static __global__ void mul_mat_vec_q_nvfp4_wpr_m1(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const float * x_scale_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t stride_row_x, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    static_assert((!c_halfwave && (c_tail_rem == 0 || c_tail_rem == 8)) ||
                  ( c_halfwave && (c_tail_rem == 0 || c_tail_rem == 4)),
        "mul_mat_vec_q_nvfp4_wpr_m1 tail_rem mismatch");
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int c_nwarps = 4;
    constexpr int c_rpb    = c_halfwave ? 16 : 8;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    __shared__ float s_tail_lds[c_tail_rem > 0 ? c_rpb : 1];

    const int      lane        = static_cast<int>(threadIdx.x);
    const int      warp        = static_cast<int>(threadIdx.y);
    const uint32_t row_cta     = c_rpb * blockIdx.x;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_dst  = blockIdx.z;

    ggml_cuda_pdl_sync();
    const uint32_t channel_x = ids ? static_cast<uint32_t>(ids[channel_dst]) : fastdiv(channel_dst, channel_ratio);
    if (static_cast<int32_t>(channel_x) < 0) {
        zero_mmid_row(dst + blockIdx.z*stride_sample_dst + channel_dst*stride_channel_dst, nrows_x);
        return;
    }
    const uint32_t channel_y = ids ? fastmodulo(channel_dst, nchannels_y)    : channel_dst;
    const uint32_t sample_x  = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y  = sample_dst;

    const float scale = (x_scale_ptr != nullptr) ? x_scale_ptr[ids ? channel_x : 0u] : 1.0f;

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y * stride_sample_y + channel_y * stride_channel_y;
    const int kbx_base_cta = static_cast<int>(sample_x * stride_sample_x + channel_x * stride_channel_x + row_cta * stride_row_x);
    const int n_halves     = static_cast<int>(ncols_x / 32u);
    const int nh_full      = n_halves - c_tail_rem;

    if constexpr (c_halfwave) {
        const int      half  = lane >> 5;
        const int      sub32 = lane & 31;
        const uint32_t r01   = row_cta + static_cast<uint32_t>(4 * warp + half);
        const uint32_t r23   = row_cta + static_cast<uint32_t>(4 * warp + 2 + half);
        const bool     ok01  = r01 < nrows_x;
        const bool     ok23  = r23 < nrows_x;

        float acc01 = 0.0f;
        float acc23 = 0.0f;
        if (ok01) {
            const int off01 = kbx_base_cta + (4 * warp + half) * static_cast<int>(stride_row_x);
            const int off23 = kbx_base_cta + (4 * warp + 2 + half) * static_cast<int>(stride_row_x);
#pragma unroll 1
            for (int h = sub32; h < nh_full; h += 32) {
                const int kbx = h >> 1;
                const int hb  = h & 1;
                acc01 += vec_dot_nvfp4_q8_1_cdna2_half(vx, y + h, off01 + kbx, hb);
                if (ok23) {
                    acc23 += vec_dot_nvfp4_q8_1_cdna2_half(vx, y + h, off23 + kbx, hb);
                }
            }
        }

        if constexpr (c_tail_rem == 4) {
            if (warp == 0) {
                const int r_tail = lane >> 2;
                const int sub4   = lane & 3;
                const int h_t    = nh_full + sub4;
                float tv = 0.0f;
                if (row_cta + static_cast<uint32_t>(r_tail) < nrows_x) {
                    tv = vec_dot_nvfp4_q8_1_cdna2_half(
                        vx, y + h_t, kbx_base_cta + r_tail * static_cast<int>(stride_row_x) + (h_t >> 1), h_t & 1);
                }
                tv = warp_reduce_sum<4>(tv);
                if (sub4 == 0) {
                    s_tail_lds[r_tail] = tv;
                }
            }
        }

        ggml_cuda_pdl_lc();

        acc01 = warp_reduce_sum<32>(acc01);
        acc23 = warp_reduce_sum<32>(acc23);

        if constexpr (c_tail_rem == 4) {
            __syncthreads();
        }

        if (sub32 == 0) {
            float * dst_out = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst;
            const float t01 = (c_tail_rem == 4) ? s_tail_lds[4 * warp + half]     : 0.0f;
            const float t23 = (c_tail_rem == 4) ? s_tail_lds[4 * warp + 2 + half] : 0.0f;
            if (ok01) { dst_out[r01] = (acc01 + t01) * scale; }
            if (ok23) { dst_out[r23] = (acc23 + t23) * scale; }
        }
    } else {
        const uint32_t r0  = row_cta + static_cast<uint32_t>(2 * warp);
        const uint32_t r1  = r0 + 1u;
        const bool     ok0 = r0 < nrows_x;
        const bool     ok1 = r1 < nrows_x;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (ok0) {
            const int off0 = kbx_base_cta + (2 * warp) * static_cast<int>(stride_row_x);
            const int off1 = off0 + static_cast<int>(stride_row_x);
#pragma unroll 1
            for (int h = lane; h < nh_full; h += 64) {
                const int kbx = h >> 1;
                const int hb  = h & 1;
                acc0 += vec_dot_nvfp4_q8_1_cdna2_half(vx, y + h, off0 + kbx, hb);
                if (ok1) {
                    acc1 += vec_dot_nvfp4_q8_1_cdna2_half(vx, y + h, off1 + kbx, hb);
                }
            }
        }

        if constexpr (c_tail_rem == 8) {
            if (warp == 0) {
                const int r_tail = lane >> 3;
                const int sub8   = lane & 7;
                const int h_t    = nh_full + sub8;
                float tv = 0.0f;
                if (row_cta + static_cast<uint32_t>(r_tail) < nrows_x) {
                    tv = vec_dot_nvfp4_q8_1_cdna2_half(
                        vx, y + h_t, kbx_base_cta + r_tail * static_cast<int>(stride_row_x) + (h_t >> 1), h_t & 1);
                }
                tv = warp_reduce_sum<8>(tv);
                if (sub8 == 0) {
                    s_tail_lds[r_tail] = tv;
                }
            }
        }

        ggml_cuda_pdl_lc();

        acc0 = warp_reduce_sum<64, true>(acc0);
        acc1 = warp_reduce_sum<64, true>(acc1);

        if constexpr (c_tail_rem == 8) {
            __syncthreads();
        }

        if (lane == 0) {
            float * dst_out = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst;
            const float t0  = (c_tail_rem == 8) ? s_tail_lds[2 * warp]     : 0.0f;
            const float t1  = (c_tail_rem == 8) ? s_tail_lds[2 * warp + 1] : 0.0f;
            if (ok0) { dst_out[r0] = (acc0 + t0) * scale; }
            if (ok1) { dst_out[r1] = (acc1 + t1) * scale; }
        }
    }
    GGML_UNUSED_VARS(stride_col_dst);
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, x_scale_ptr, dst_ptr, ncols_x, nrows_x, nchannels_y,
        stride_row_x, stride_col_dst, channel_ratio, stride_channel_x, stride_channel_y,
        stride_channel_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
    NO_DEVICE_CODE;
#endif
}

template <bool c_halfwave, int c_tail_rem>
__launch_bounds__(4 * 64, 4)
static __global__ void mul_mat_vec_q_nvfp4_wpr_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ids_stride) {
    static_assert((!c_halfwave && (c_tail_rem == 0 || c_tail_rem == 8)) ||
                  ( c_halfwave && (c_tail_rem == 0 || c_tail_rem == 4)),
        "mul_mat_vec_q_nvfp4_wpr_moe tail_rem mismatch");
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int c_rpb = c_halfwave ? 16 : 8;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    __shared__ float s_tail_lds[c_tail_rem > 0 ? c_rpb : 1];

    const int      lane        = static_cast<int>(threadIdx.x);
    const int      warp        = static_cast<int>(threadIdx.y);
    const uint32_t row_cta     = c_rpb * blockIdx.x;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t token_idx   = blockIdx.z;

    ggml_cuda_pdl_sync();
    const uint32_t channel_x = static_cast<uint32_t>(ids[channel_dst + token_idx * ids_stride]);
    if (static_cast<int32_t>(channel_x) < 0) {
        zero_mmid_row(dst + channel_dst*stride_channel_dst + token_idx*stride_col_dst, nrows_x);
        return;
    }
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y * stride_channel_y + token_idx * stride_col_y;
    const int kbx_base_cta = static_cast<int>(channel_x * stride_channel_x + row_cta * stride_row_x);
    const int n_halves     = static_cast<int>(ncols_x / 32u);
    const int nh_full      = n_halves - c_tail_rem;

    if constexpr (c_halfwave) {
        const int      half  = lane >> 5;
        const int      sub32 = lane & 31;
        const uint32_t r01   = row_cta + static_cast<uint32_t>(4 * warp + half);
        const uint32_t r23   = row_cta + static_cast<uint32_t>(4 * warp + 2 + half);
        const bool     ok01  = r01 < nrows_x;
        const bool     ok23  = r23 < nrows_x;

        float acc01 = 0.0f;
        float acc23 = 0.0f;
        if (ok01) {
            const int off01 = kbx_base_cta + (4 * warp + half) * static_cast<int>(stride_row_x);
            const int off23 = kbx_base_cta + (4 * warp + 2 + half) * static_cast<int>(stride_row_x);
#pragma unroll 1
            for (int h = sub32; h < nh_full; h += 32) {
                const int kbx = h >> 1;
                const int hb  = h & 1;
                acc01 += vec_dot_nvfp4_q8_1_cdna2_half(vx, y + h, off01 + kbx, hb);
                if (ok23) {
                    acc23 += vec_dot_nvfp4_q8_1_cdna2_half(vx, y + h, off23 + kbx, hb);
                }
            }
        }

        if constexpr (c_tail_rem == 4) {
            if (warp == 0) {
                const int r_tail = lane >> 2;
                const int sub4   = lane & 3;
                const int h_t    = nh_full + sub4;
                float tv = 0.0f;
                if (row_cta + static_cast<uint32_t>(r_tail) < nrows_x) {
                    tv = vec_dot_nvfp4_q8_1_cdna2_half(
                        vx, y + h_t, kbx_base_cta + r_tail * static_cast<int>(stride_row_x) + (h_t >> 1), h_t & 1);
                }
                tv = warp_reduce_sum<4>(tv);
                if (sub4 == 0) {
                    s_tail_lds[r_tail] = tv;
                }
            }
        }

        ggml_cuda_pdl_lc();

        acc01 = warp_reduce_sum<32>(acc01);
        acc23 = warp_reduce_sum<32>(acc23);

        if constexpr (c_tail_rem == 4) {
            __syncthreads();
        }

        if (sub32 == 0) {
            float * dst_out = dst + channel_dst * stride_channel_dst + token_idx * stride_col_dst;
            const float t01 = (c_tail_rem == 4) ? s_tail_lds[4 * warp + half]     : 0.0f;
            const float t23 = (c_tail_rem == 4) ? s_tail_lds[4 * warp + 2 + half] : 0.0f;
            if (ok01) { dst_out[r01] = acc01 + t01; }
            if (ok23) { dst_out[r23] = acc23 + t23; }
        }
    } else {
        const uint32_t r0  = row_cta + static_cast<uint32_t>(2 * warp);
        const uint32_t r1  = r0 + 1u;
        const bool     ok0 = r0 < nrows_x;
        const bool     ok1 = r1 < nrows_x;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (ok0) {
            const int off0 = kbx_base_cta + (2 * warp) * static_cast<int>(stride_row_x);
            const int off1 = off0 + static_cast<int>(stride_row_x);
#pragma unroll 1
            for (int h = lane; h < nh_full; h += 64) {
                const int kbx = h >> 1;
                const int hb  = h & 1;
                acc0 += vec_dot_nvfp4_q8_1_cdna2_half(vx, y + h, off0 + kbx, hb);
                if (ok1) {
                    acc1 += vec_dot_nvfp4_q8_1_cdna2_half(vx, y + h, off1 + kbx, hb);
                }
            }
        }

        if constexpr (c_tail_rem == 8) {
            if (warp == 0) {
                const int r_tail = lane >> 3;
                const int sub8   = lane & 7;
                const int h_t    = nh_full + sub8;
                float tv = 0.0f;
                if (row_cta + static_cast<uint32_t>(r_tail) < nrows_x) {
                    tv = vec_dot_nvfp4_q8_1_cdna2_half(
                        vx, y + h_t, kbx_base_cta + r_tail * static_cast<int>(stride_row_x) + (h_t >> 1), h_t & 1);
                }
                tv = warp_reduce_sum<8>(tv);
                if (sub8 == 0) {
                    s_tail_lds[r_tail] = tv;
                }
            }
        }

        ggml_cuda_pdl_lc();

        acc0 = warp_reduce_sum<64, true>(acc0);
        acc1 = warp_reduce_sum<64, true>(acc1);

        if constexpr (c_tail_rem == 8) {
            __syncthreads();
        }

        if (lane == 0) {
            float * dst_out = dst + channel_dst * stride_channel_dst + token_idx * stride_col_dst;
            const float t0  = (c_tail_rem == 8) ? s_tail_lds[2 * warp]     : 0.0f;
            const float t1  = (c_tail_rem == 8) ? s_tail_lds[2 * warp + 1] : 0.0f;
            if (ok0) { dst_out[r0] = acc0 + t0; }
            if (ok1) { dst_out[r1] = acc1 + t1; }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, dst_ptr, ncols_x, nchannels_y, nrows_x,
        stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y,
        stride_channel_dst, ids_stride);
    NO_DEVICE_CODE;
#endif
}

template <bool c_halfwave, int c_tail_rem>
__launch_bounds__(4 * 64, 4)
static __global__ void mul_mat_vec_q_nvfp4_wpr_compact(
        const void * vx_ptr, const void * vy_ptr,
        const mmid_compact_pair * pairs_ptr, const uint32_t * n_pairs_ptr,
        const float * x_scale_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst) {
    static_assert((!c_halfwave && (c_tail_rem == 0 || c_tail_rem == 8)) ||
                  ( c_halfwave && (c_tail_rem == 0 || c_tail_rem == 4)),
        "mul_mat_vec_q_nvfp4_wpr_compact tail_rem mismatch");
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int c_rpb = c_halfwave ? 16 : 8;

    const uint32_t pair_idx = blockIdx.y;
    ggml_cuda_pdl_sync();
    if (pair_idx >= *n_pairs_ptr) {
        ggml_cuda_pdl_lc();
        return;
    }

    const mmid_compact_pair pair = pairs_ptr[pair_idx];
    const uint32_t count = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(pair.count)));
    const int expert_id  = __builtin_amdgcn_readfirstlane(pair.expert_id);
    if (count == 0u || expert_id < 0) {
        ggml_cuda_pdl_lc();
        return;
    }

    const void       * GGML_CUDA_RESTRICT vx     = vx_ptr;
    const block_q8_1 * GGML_CUDA_RESTRICT y_base = (const block_q8_1 *) vy_ptr;
    float            * GGML_CUDA_RESTRICT dst    = dst_ptr;

    const float scale = (x_scale_ptr != nullptr) ? x_scale_ptr[expert_id] : 1.0f;

    __shared__ float s_tail_lds[c_tail_rem > 0 ? c_rpb : 1][c_tail_rem > 0 ? MMID_COMPACT_GROUP_MAX : 1];

    const uint32_t e0 = pair.entries[0];
    const block_q8_1 * y0 = y_base + fastmodulo(mmid_compact_entry_slot(e0), nchannels_y) * stride_channel_y
                                   + mmid_compact_entry_token(e0) * stride_col_y;
    const block_q8_1 * y1 = y0;
    const block_q8_1 * y2 = y0;
    const block_q8_1 * y3 = y0;
    if (count > 1u) {
        const uint32_t e1 = pair.entries[1];
        y1 = y_base + fastmodulo(mmid_compact_entry_slot(e1), nchannels_y) * stride_channel_y
                    + mmid_compact_entry_token(e1) * stride_col_y;
    }
    if (count > 2u) {
        const uint32_t e2 = pair.entries[2];
        y2 = y_base + fastmodulo(mmid_compact_entry_slot(e2), nchannels_y) * stride_channel_y
                    + mmid_compact_entry_token(e2) * stride_col_y;
    }
    if (count > 3u) {
        const uint32_t e3 = pair.entries[3];
        y3 = y_base + fastmodulo(mmid_compact_entry_slot(e3), nchannels_y) * stride_channel_y
                    + mmid_compact_entry_token(e3) * stride_col_y;
    }

    const int      lane         = static_cast<int>(threadIdx.x);
    const int      warp         = static_cast<int>(threadIdx.y);
    const uint32_t row_cta      = c_rpb * blockIdx.x;
    const int      kbx_base_cta = static_cast<int>(static_cast<uint32_t>(expert_id) * stride_channel_x + row_cta * stride_row_x);
    const int      n_halves     = static_cast<int>(ncols_x / 32u);
    const int      nh_full      = n_halves - c_tail_rem;

    const int row_local_a = c_halfwave ? (4 * warp + 2 * (lane >> 5)) : (2 * warp);
    const int row_local_b = row_local_a + 1;
    const uint32_t row_a  = row_cta + static_cast<uint32_t>(row_local_a);
    const uint32_t row_b  = row_a + 1u;
    const bool     ok_a   = row_a < nrows_x;
    const bool     ok_b   = row_b < nrows_x;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float bcc0 = 0.0f, bcc1 = 0.0f, bcc2 = 0.0f, bcc3 = 0.0f;

    const int h_start = c_halfwave ? (lane & 31) : lane;
    const int h_step  = c_halfwave ? 32 : 64;

    if (ok_a) {
        const int off_a = kbx_base_cta + row_local_a * static_cast<int>(stride_row_x);
        const int off_b = off_a + static_cast<int>(stride_row_x);
        if (count == 1u) {
#pragma unroll 1
            for (int h = h_start; h < nh_full; h += h_step) {
                const int kbx = h >> 1;
                const int hb  = h & 1;
                acc0 += vec_dot_nvfp4_q8_1_cdna2_half(vx, y0 + h, off_a + kbx, hb);
                if (ok_b) {
                    bcc0 += vec_dot_nvfp4_q8_1_cdna2_half(vx, y0 + h, off_b + kbx, hb);
                }
            }
        } else {
#pragma unroll 1
            for (int h = h_start; h < nh_full; h += h_step) {
                const int kbx = h >> 1;
                const int hb  = h & 1;
                vec_dot_nvfp4_q8_1_cdna2_half_g4(
                    vx, y0 + h, y1 + h, y2 + h, y3 + h, count, off_a + kbx, hb, acc0, acc1, acc2, acc3);
                if (ok_b) {
                    vec_dot_nvfp4_q8_1_cdna2_half_g4(
                        vx, y0 + h, y1 + h, y2 + h, y3 + h, count, off_b + kbx, hb, bcc0, bcc1, bcc2, bcc3);
                }
            }
        }
    }

    if constexpr (c_tail_rem > 0) {
        if (warp == 0) {
            const int r_tail = c_halfwave ? (lane >> 2) : (lane >> 3);
            const int sub_t  = c_halfwave ? (lane & 3)  : (lane & 7);
            const int h_t    = nh_full + sub_t;
            float tv0 = 0.0f, tv1 = 0.0f, tv2 = 0.0f, tv3 = 0.0f;
            if (row_cta + static_cast<uint32_t>(r_tail) < nrows_x) {
                vec_dot_nvfp4_q8_1_cdna2_half_g4(
                    vx, y0 + h_t, y1 + h_t, y2 + h_t, y3 + h_t, count,
                    kbx_base_cta + r_tail * static_cast<int>(stride_row_x) + (h_t >> 1), h_t & 1,
                    tv0, tv1, tv2, tv3);
            }
            constexpr int t_red = c_halfwave ? 4 : 8;
            tv0 = warp_reduce_sum<t_red>(tv0);
            if (count > 1u) { tv1 = warp_reduce_sum<t_red>(tv1); }
            if (count > 2u) { tv2 = warp_reduce_sum<t_red>(tv2); }
            if (count > 3u) { tv3 = warp_reduce_sum<t_red>(tv3); }
            if (sub_t == 0) {
                s_tail_lds[r_tail][0] = tv0;
                if (count > 1u) { s_tail_lds[r_tail][1] = tv1; }
                if (count > 2u) { s_tail_lds[r_tail][2] = tv2; }
                if (count > 3u) { s_tail_lds[r_tail][3] = tv3; }
            }
        }
    }

    ggml_cuda_pdl_lc();

    if constexpr (c_halfwave) {
        acc0 = warp_reduce_sum<32>(acc0); bcc0 = warp_reduce_sum<32>(bcc0);
        if (count > 1u) { acc1 = warp_reduce_sum<32>(acc1); bcc1 = warp_reduce_sum<32>(bcc1); }
        if (count > 2u) { acc2 = warp_reduce_sum<32>(acc2); bcc2 = warp_reduce_sum<32>(bcc2); }
        if (count > 3u) { acc3 = warp_reduce_sum<32>(acc3); bcc3 = warp_reduce_sum<32>(bcc3); }
    } else {
        acc0 = warp_reduce_sum<64, true>(acc0); bcc0 = warp_reduce_sum<64, true>(bcc0);
        if (count > 1u) { acc1 = warp_reduce_sum<64, true>(acc1); bcc1 = warp_reduce_sum<64, true>(bcc1); }
        if (count > 2u) { acc2 = warp_reduce_sum<64, true>(acc2); bcc2 = warp_reduce_sum<64, true>(bcc2); }
        if (count > 3u) { acc3 = warp_reduce_sum<64, true>(acc3); bcc3 = warp_reduce_sum<64, true>(bcc3); }
    }

    if constexpr (c_tail_rem > 0) {
        __syncthreads();
    }

    if (h_start == 0) {
        const uint32_t d0 = mmid_compact_entry_slot(e0) * stride_channel_dst + mmid_compact_entry_token(e0) * stride_col_dst;
        if (ok_a) { dst[d0 + row_a] = (acc0 + (c_tail_rem > 0 ? s_tail_lds[row_local_a][0] : 0.0f)) * scale; }
        if (ok_b) { dst[d0 + row_b] = (bcc0 + (c_tail_rem > 0 ? s_tail_lds[row_local_b][0] : 0.0f)) * scale; }
        if (count > 1u) {
            const uint32_t e1 = pair.entries[1];
            const uint32_t d1 = mmid_compact_entry_slot(e1) * stride_channel_dst + mmid_compact_entry_token(e1) * stride_col_dst;
            if (ok_a) { dst[d1 + row_a] = (acc1 + (c_tail_rem > 0 ? s_tail_lds[row_local_a][1] : 0.0f)) * scale; }
            if (ok_b) { dst[d1 + row_b] = (bcc1 + (c_tail_rem > 0 ? s_tail_lds[row_local_b][1] : 0.0f)) * scale; }
        }
        if (count > 2u) {
            const uint32_t e2 = pair.entries[2];
            const uint32_t d2 = mmid_compact_entry_slot(e2) * stride_channel_dst + mmid_compact_entry_token(e2) * stride_col_dst;
            if (ok_a) { dst[d2 + row_a] = (acc2 + (c_tail_rem > 0 ? s_tail_lds[row_local_a][2] : 0.0f)) * scale; }
            if (ok_b) { dst[d2 + row_b] = (bcc2 + (c_tail_rem > 0 ? s_tail_lds[row_local_b][2] : 0.0f)) * scale; }
        }
        if (count > 3u) {
            const uint32_t e3 = pair.entries[3];
            const uint32_t d3 = mmid_compact_entry_slot(e3) * stride_channel_dst + mmid_compact_entry_token(e3) * stride_col_dst;
            if (ok_a) { dst[d3 + row_a] = (acc3 + (c_tail_rem > 0 ? s_tail_lds[row_local_a][3] : 0.0f)) * scale; }
            if (ok_b) { dst[d3 + row_b] = (bcc3 + (c_tail_rem > 0 ? s_tail_lds[row_local_b][3] : 0.0f)) * scale; }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, pairs_ptr, n_pairs_ptr, x_scale_ptr, dst_ptr,
        ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst);
    NO_DEVICE_CODE;
#endif
}

static void launch_moe_nvfp4_compact(
        const void * vx, const void * vy,
        const mmid_compact_pair * pairs, const uint32_t * n_pairs,
        const float * x_scale, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const int max_pairs, cudaStream_t stream) {
    const uint32_t n_halves = ncols_x / 32u;
    const dim3 block_dims(64u, 4u, 1u);
    if (n_halves <= 48u && (n_halves % 32u) == 4u && n_halves >= 36u) {
        const dim3 block_nums((nrows_x + 15u) / 16u, static_cast<uint32_t>(max_pairs), 1u);
        const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q_nvfp4_wpr_compact<true, 4>, lp,
            vx, vy, pairs, n_pairs, x_scale, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst);
    } else if (n_halves <= 48u && (n_halves % 32u) == 0u && n_halves >= 32u) {
        const dim3 block_nums((nrows_x + 15u) / 16u, static_cast<uint32_t>(max_pairs), 1u);
        const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q_nvfp4_wpr_compact<true, 0>, lp,
            vx, vy, pairs, n_pairs, x_scale, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst);
    } else if (n_halves >= 72u && (n_halves % 64u) == 8u) {
        const dim3 block_nums((nrows_x + 7u) / 8u, static_cast<uint32_t>(max_pairs), 1u);
        const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q_nvfp4_wpr_compact<false, 8>, lp,
            vx, vy, pairs, n_pairs, x_scale, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst);
    } else {
        const dim3 block_nums((nrows_x + 7u) / 8u, static_cast<uint32_t>(max_pairs), 1u);
        const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q_nvfp4_wpr_compact<false, 0>, lp,
            vx, vy, pairs, n_pairs, x_scale, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst);
    }
}

#include "mmid-adaptive.cuh"

static bool ggml_cuda_try_mul_mat_vec_q_moe_compact_wpr(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const void * src1_q8_1, const ggml_tensor * ids, float * dst_d, uint32_t * distinct,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ncols_dst, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t s01, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t s02, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const int64_t ids_stride, const int64_t ne13, const int64_t ne3, cudaStream_t stream) {
    const int device    = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    if (warp_size != 64 || ne03 != 1 || ne13 != 1 || ne3 != 1 ||
        !ggml_cuda_mmid_compact_wpr_applies(src0->type, ne00, ne02, ncols_dst, cc)) {
        return false;
    }

    const int n_experts     = static_cast<int>(ne02);
    const int n_tokens      = static_cast<int>(ncols_dst);
    const int n_expert_used = static_cast<int>(nchannels_dst);
    const int max_pairs     = mmid_compact_max_pairs(n_experts, n_tokens, n_expert_used);
    if (max_pairs <= 0 || max_pairs > MMID_COMPACT_HARD_MAX_PAIRS) {
        return false;
    }

    ggml_cuda_pool_alloc<char> fallback_alloc(ctx.pool());
    void * buf = ctx.mmid_compact_buf;
    bool using_persistent = (buf != nullptr);
    if (!using_persistent) {
        bool capturing = false;
#ifdef USE_CUDA_GRAPH
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
        capturing = cap != cudaStreamCaptureStatusNone;
#endif
        if (!capturing) {
            if (cudaMalloc(&ctx.mmid_compact_buf, MMID_COMPACT_PERSISTENT_BYTES) == cudaSuccess) {
                buf = ctx.mmid_compact_buf;
                using_persistent = true;
            } else {
                (void) cudaGetLastError();
                ctx.mmid_compact_buf = nullptr;
            }
        }
        if (buf == nullptr) {
            buf = fallback_alloc.alloc(MMID_COMPACT_PERSISTENT_BYTES);
        }
    }

    mmid_compact_pair * pairs_ptr   = reinterpret_cast<mmid_compact_pair *>(buf);
    uint32_t          * n_pairs_ptr = reinterpret_cast<uint32_t *>(
        reinterpret_cast<char *>(buf) + static_cast<size_t>(MMID_COMPACT_HARD_MAX_PAIRS) * sizeof(mmid_compact_pair));

    const bool cache_hit = using_persistent &&
        ctx.mmid_compact_key        == ids &&
        ctx.mmid_compact_data       == ids->data &&
        ctx.mmid_compact_strm       == stream &&
        ctx.mmid_compact_epoch      == ctx.graph_compute_epoch &&
        ctx.mmid_compact_n_experts  == n_experts &&
        ctx.mmid_compact_n_tokens   == n_tokens &&
        ctx.mmid_compact_n_used     == n_expert_used &&
        ctx.mmid_compact_ids_stride == static_cast<int>(ids_stride) &&
        ctx.mmid_compact_max_pairs  == max_pairs;

    if (!cache_hit) {
        ggml_cuda_launch_mmid_compact_pairs(
            (const int32_t *) ids->data, pairs_ptr, n_pairs_ptr,
            n_experts, n_tokens, n_expert_used, static_cast<int>(ids_stride), max_pairs, stream);
        if (using_persistent) {
            ctx.mmid_compact_key        = ids;
            ctx.mmid_compact_data       = ids->data;
            ctx.mmid_compact_strm       = stream;
            ctx.mmid_compact_epoch      = ctx.graph_compute_epoch;
            ctx.mmid_compact_n_experts  = n_experts;
            ctx.mmid_compact_n_tokens   = n_tokens;
            ctx.mmid_compact_n_used     = n_expert_used;
            ctx.mmid_compact_ids_stride = static_cast<int>(ids_stride);
            ctx.mmid_compact_max_pairs  = max_pairs;
        }
    }

    if (mmid_adaptive::try_launch(src0, src1_q8_1, ids, dst_d, distinct, nchannels_y, stride_channel_y,
                                  stride_channel_dst, stride_col_dst, pairs_ptr, n_pairs_ptr, max_pairs, stream)) {
        return true;
    }

    const uint3 nchannels_y_fd = init_fastdiv_values(static_cast<uint32_t>(nchannels_y));
    switch (src0->type) {
        case GGML_TYPE_IQ4_NL:
            launch_moe_vdr4_compact<GGML_TYPE_IQ4_NL>(
                src0->data, src1_q8_1, pairs_ptr, n_pairs_ptr, dst_d,
                ne00, nchannels_y_fd, ne01, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, max_pairs, stream);
            return true;
        case GGML_TYPE_Q4_0:
            launch_moe_vdr4_compact<GGML_TYPE_Q4_0>(
                src0->data, src1_q8_1, pairs_ptr, n_pairs_ptr, dst_d,
                ne00, nchannels_y_fd, ne01, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, max_pairs, stream);
            return true;
        case GGML_TYPE_MXFP4:
            launch_moe_vdr4_compact<GGML_TYPE_MXFP4>(
                src0->data, src1_q8_1, pairs_ptr, n_pairs_ptr, dst_d,
                ne00, nchannels_y_fd, ne01, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, max_pairs, stream);
            return true;
        case GGML_TYPE_NVFP4:
            if (!ggml_cuda_nvfp4_wpr_enabled()) {
                return false;
            }
            launch_moe_nvfp4_compact(
                src0->data, src1_q8_1, pairs_ptr, n_pairs_ptr, nullptr, dst_d,
                ne00, nchannels_y_fd, ne01, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, max_pairs, stream);
            return true;
        case GGML_TYPE_IQ3_S:
            launch_moe_qk256_compact<GGML_TYPE_IQ3_S>(
                src0->data, src1_q8_1, pairs_ptr, n_pairs_ptr, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, max_pairs, stream);
            return true;
        case GGML_TYPE_IQ3_XXS:
            launch_moe_qk256_compact<GGML_TYPE_IQ3_XXS>(
                src0->data, src1_q8_1, pairs_ptr, n_pairs_ptr, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, max_pairs, stream);
            return true;
        case GGML_TYPE_IQ2_XXS:
            launch_moe_qk256_compact<GGML_TYPE_IQ2_XXS>(
                src0->data, src1_q8_1, pairs_ptr, n_pairs_ptr, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, max_pairs, stream);
            return true;
        case GGML_TYPE_IQ2_XS:
            launch_moe_qk256_compact<GGML_TYPE_IQ2_XS>(
                src0->data, src1_q8_1, pairs_ptr, n_pairs_ptr, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, max_pairs, stream);
            return true;
        case GGML_TYPE_IQ2_S:
            launch_moe_qk256_compact<GGML_TYPE_IQ2_S>(
                src0->data, src1_q8_1, pairs_ptr, n_pairs_ptr, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, max_pairs, stream);
            return true;
        case GGML_TYPE_IQ1_S:
            launch_moe_qk256_compact<GGML_TYPE_IQ1_S>(
                src0->data, src1_q8_1, pairs_ptr, n_pairs_ptr, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, max_pairs, stream);
            return true;
        case GGML_TYPE_IQ4_XS:
            launch_moe_qk256_compact<GGML_TYPE_IQ4_XS>(
                src0->data, src1_q8_1, pairs_ptr, n_pairs_ptr, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, max_pairs, stream);
            return true;
        case GGML_TYPE_Q4_K:
            if (ggml_cuda_q4_compact_g4_enabled()) {
                launch_moe_qk256_compact<GGML_TYPE_Q4_K>(
                    src0->data, src1_q8_1, pairs_ptr, n_pairs_ptr, dst_d,
                    ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                    s02, stride_channel_y, stride_channel_dst, max_pairs, stream);
            } else {
                launch_moe_qk256_compact<GGML_TYPE_Q4_K, 0>(
                    src0->data, src1_q8_1, pairs_ptr, n_pairs_ptr, dst_d,
                    ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                    s02, stride_channel_y, stride_channel_dst, max_pairs, stream);
            }
            return true;
        case GGML_TYPE_Q5_K:
            launch_moe_qk256_compact<GGML_TYPE_Q5_K>(
                src0->data, src1_q8_1, pairs_ptr, n_pairs_ptr, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, max_pairs, stream);
            return true;
        default:
            return false;
    }
}

// ====================================================================================================
// INK2-MMID-COMPACT-FUSION-1:
// Fused gate + up + {SiLU, GeLU, SwiGLU_OAI} (+ optional per-expert ADD_ID biases) directly inside
// the CDNA2 compact WPR MUL_MAT_ID kernels (GGML_HIP_MMID_COMPACT_FUSE=1 default ON, =0 restores
// exact 243a429a9 behavior). Runs a two-pass #pragma unroll 1 loop (pass 0 = up -> s_up_lds,
// pass 1 = gate -> GLU epilogue -> dst) to preserve the exact inner-loop VGPR footprint (0 spills)
// while reusing y0..y3 hot in vL1d/L2 and eliminating intermediate gate/up global writes & launches.
// All 24 baseline unfused compact WPR kernels above remain 100% untouched.
// ====================================================================================================

#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
static __device__ __forceinline__ float mmid_compact_apply_glu_device(
        const float up_val, const float gate_val, const ggml_glu_op glu_op) {
    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:
            return up_val * ggml_cuda_op_silu_single(gate_val);
        case GGML_GLU_OP_GEGLU:
            return up_val * ggml_cuda_op_gelu_single(gate_val);
        case GGML_GLU_OP_SWIGLU_OAI:
            return ggml_cuda_op_swiglu_oai_single(gate_val, up_val);
        default:
            return up_val * gate_val;
    }
}
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)

template <ggml_type type, int c_tail_rem>
__launch_bounds__(8 * 64, 1)
static __global__ void mul_mat_vec_q_lowquant_wpr_moe_vdr4_compact_fused(
        const void * vx_ptr, const void * vgate_ptr, const void * vy_ptr,
        const mmid_compact_pair * pairs_ptr, const uint32_t * n_pairs_ptr,
        const float * x_bias_ptr, const float * gate_bias_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t x_bias_stride, const uint32_t gate_bias_stride, const ggml_glu_op glu_op) {
    static_assert(type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_MXFP4,
        "mul_mat_vec_q_lowquant_wpr_moe_vdr4_compact_fused only supports IQ4_NL, Q4_0, MXFP4");
    static_assert(c_tail_rem == 0 || c_tail_rem == 4, "c_tail_rem must be 0 or 4");
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int c_nwarps = 8;
    constexpr int c_rpw    = 2;                // 1 row per half-wave -> 2 rows/warp
    constexpr int c_rpb    = c_nwarps * c_rpw; // 16 rows/CTA

    const uint32_t pair_idx = blockIdx.y;
    ggml_cuda_pdl_sync();
    if (pair_idx >= *n_pairs_ptr) {
        ggml_cuda_pdl_lc();
        return;
    }

    const mmid_compact_pair pair = pairs_ptr[pair_idx];
    const uint32_t count = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(pair.count)));
    const int expert_id  = __builtin_amdgcn_readfirstlane(pair.expert_id);
    if (count == 0u || expert_id < 0) {
        ggml_cuda_pdl_lc();
        return;
    }

    const block_q8_1 * GGML_CUDA_RESTRICT y_base = (const block_q8_1 *) vy_ptr;
    float            * GGML_CUDA_RESTRICT dst    = dst_ptr;

    __shared__ float s_tail_lds[c_tail_rem > 0 ? c_rpb : 1][c_tail_rem > 0 ? MMID_COMPACT_GROUP_MAX : 1];
    __shared__ float s_up_lds[c_rpb][MMID_COMPACT_GROUP_MAX];

    const uint32_t e0 = pair.entries[0];
    const uint32_t t0 = mmid_compact_entry_token(e0);
    const uint32_t s0 = mmid_compact_entry_slot(e0);
    const block_q8_1 * y0 = y_base + fastmodulo(s0, nchannels_y) * stride_channel_y + t0 * stride_col_y;

    const block_q8_1 * y1 = y0;
    const block_q8_1 * y2 = y0;
    const block_q8_1 * y3 = y0;
    if (count > 1u) {
        const uint32_t e1 = pair.entries[1];
        y1 = y_base + fastmodulo(mmid_compact_entry_slot(e1), nchannels_y) * stride_channel_y
                    + mmid_compact_entry_token(e1) * stride_col_y;
    }
    if (count > 2u) {
        const uint32_t e2 = pair.entries[2];
        y2 = y_base + fastmodulo(mmid_compact_entry_slot(e2), nchannels_y) * stride_channel_y
                    + mmid_compact_entry_token(e2) * stride_col_y;
    }
    if (count > 3u) {
        const uint32_t e3 = pair.entries[3];
        y3 = y_base + fastmodulo(mmid_compact_entry_slot(e3), nchannels_y) * stride_channel_y
                    + mmid_compact_entry_token(e3) * stride_col_y;
    }

    const int      lane    = static_cast<int>(threadIdx.x);
    const int      warp    = static_cast<int>(threadIdx.y);
    const int      half    = lane >> 5;
    const int      sub32   = lane & 31;
    const uint32_t row_cta = c_rpb * blockIdx.x;

    const int kbx_base_cta     = static_cast<int>(static_cast<uint32_t>(pair.expert_id) * stride_channel_x + row_cta * stride_row_x);
    const int blocks_per_row_x = static_cast<int>(ncols_x / 32u);
    const int kbx_full         = blocks_per_row_x - c_tail_rem;

    const int      row_local = 2 * warp + half;
    const uint32_t row       = row_cta + static_cast<uint32_t>(row_local);
    const int      n_passes  = (vgate_ptr != nullptr) ? 2 : 1;

#pragma unroll 1
    for (int pass = 0; pass < n_passes; ++pass) {
        const void * GGML_CUDA_RESTRICT cur_vx = (pass == 0) ? vx_ptr : vgate_ptr;

        if constexpr (c_tail_rem == 4) {
            if (warp == 0) {
                const int r_tail = lane >> 2;
                const int sub4   = lane & 3;
                const int kbx_t  = kbx_full + sub4;
                float tv0 = 0.0f, tv1 = 0.0f, tv2 = 0.0f, tv3 = 0.0f;
                if (row_cta + static_cast<uint32_t>(r_tail) < nrows_x) {
                    mmvq_call_vdr4_cdna2_g4<type>(
                        cur_vx, y0 + kbx_t, y1 + kbx_t, y2 + kbx_t, y3 + kbx_t,
                        count, kbx_base_cta + r_tail * static_cast<int>(stride_row_x) + kbx_t,
                        tv0, tv1, tv2, tv3);
                }
                tv0 = warp_reduce_sum<4>(tv0);
                if (count > 1u) { tv1 = warp_reduce_sum<4>(tv1); }
                if (count > 2u) { tv2 = warp_reduce_sum<4>(tv2); }
                if (count > 3u) { tv3 = warp_reduce_sum<4>(tv3); }
                if (sub4 == 0) {
                    s_tail_lds[r_tail][0] = tv0;
                    if (count > 1u) { s_tail_lds[r_tail][1] = tv1; }
                    if (count > 2u) { s_tail_lds[r_tail][2] = tv2; }
                    if (count > 3u) { s_tail_lds[r_tail][3] = tv3; }
                }
            }
        }

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (row < nrows_x) {
            const int off_row = kbx_base_cta + row_local * static_cast<int>(stride_row_x);
            for (int kbx = sub32; kbx < kbx_full; kbx += 32) {
                mmvq_call_vdr4_cdna2_g4<type>(
                    cur_vx, y0 + kbx, y1 + kbx, y2 + kbx, y3 + kbx,
                    count, off_row + kbx, acc0, acc1, acc2, acc3);
            }
        }

        if (pass == n_passes - 1) {
            ggml_cuda_pdl_lc();
        }

        acc0 = warp_reduce_sum<32>(acc0);
        if (count > 1u) { acc1 = warp_reduce_sum<32>(acc1); }
        if (count > 2u) { acc2 = warp_reduce_sum<32>(acc2); }
        if (count > 3u) { acc3 = warp_reduce_sum<32>(acc3); }

        if constexpr (c_tail_rem == 4) {
            __syncthreads();
        }

        if (pass == 0 && n_passes == 2) {
            if (sub32 == 0 && row < nrows_x) {
                const float xb = (x_bias_ptr != nullptr)
                    ? x_bias_ptr[static_cast<size_t>(pair.expert_id) * x_bias_stride + row] : 0.0f;
                s_up_lds[row_local][0] = acc0 + ((c_tail_rem == 4) ? s_tail_lds[row_local][0] : 0.0f) + xb;
                if (count > 1u) { s_up_lds[row_local][1] = acc1 + ((c_tail_rem == 4) ? s_tail_lds[row_local][1] : 0.0f) + xb; }
                if (count > 2u) { s_up_lds[row_local][2] = acc2 + ((c_tail_rem == 4) ? s_tail_lds[row_local][2] : 0.0f) + xb; }
                if (count > 3u) { s_up_lds[row_local][3] = acc3 + ((c_tail_rem == 4) ? s_tail_lds[row_local][3] : 0.0f) + xb; }
            }
            if constexpr (c_tail_rem == 4) {
                __syncthreads();
            }
        } else if (sub32 == 0 && row < nrows_x) {
            const float b = (n_passes == 2)
                ? ((gate_bias_ptr != nullptr) ? gate_bias_ptr[static_cast<size_t>(pair.expert_id) * gate_bias_stride + row] : 0.0f)
                : ((x_bias_ptr    != nullptr) ? x_bias_ptr[static_cast<size_t>(pair.expert_id) * x_bias_stride + row] : 0.0f);

            const float v0 = acc0 + ((c_tail_rem == 4) ? s_tail_lds[row_local][0] : 0.0f) + b;
            const uint32_t d0 = s0 * stride_channel_dst + t0 * stride_col_dst;
            dst[d0 + row] = (n_passes == 2) ? mmid_compact_apply_glu_device(s_up_lds[row_local][0], v0, glu_op) : v0;

            if (count > 1u) {
                const float v1 = acc1 + ((c_tail_rem == 4) ? s_tail_lds[row_local][1] : 0.0f) + b;
                const uint32_t ep1 = pair.entries[1];
                const uint32_t d1  = mmid_compact_entry_slot(ep1) * stride_channel_dst + mmid_compact_entry_token(ep1) * stride_col_dst;
                dst[d1 + row] = (n_passes == 2) ? mmid_compact_apply_glu_device(s_up_lds[row_local][1], v1, glu_op) : v1;
            }
            if (count > 2u) {
                const float v2 = acc2 + ((c_tail_rem == 4) ? s_tail_lds[row_local][2] : 0.0f) + b;
                const uint32_t ep2 = pair.entries[2];
                const uint32_t d2  = mmid_compact_entry_slot(ep2) * stride_channel_dst + mmid_compact_entry_token(ep2) * stride_col_dst;
                dst[d2 + row] = (n_passes == 2) ? mmid_compact_apply_glu_device(s_up_lds[row_local][2], v2, glu_op) : v2;
            }
            if (count > 3u) {
                const float v3 = acc3 + ((c_tail_rem == 4) ? s_tail_lds[row_local][3] : 0.0f) + b;
                const uint32_t ep3 = pair.entries[3];
                const uint32_t d3  = mmid_compact_entry_slot(ep3) * stride_channel_dst + mmid_compact_entry_token(ep3) * stride_col_dst;
                dst[d3 + row] = (n_passes == 2) ? mmid_compact_apply_glu_device(s_up_lds[row_local][3], v3, glu_op) : v3;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vgate_ptr, vy_ptr, pairs_ptr, n_pairs_ptr, x_bias_ptr, gate_bias_ptr, dst_ptr,
        ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst, x_bias_stride, gate_bias_stride, glu_op);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

template <ggml_type type, int c_nwarps, int c_tail_rem, int decode_mode = 1>
__launch_bounds__(c_nwarps * 64, 1)
static __global__ void mul_mat_vec_q_lowquant_wpr_moe_qk256_compact_fused(
        const void * vx_ptr, const void * vgate_ptr, const void * vy_ptr,
        const mmid_compact_pair * pairs_ptr, const uint32_t * n_pairs_ptr,
        const float * x_bias_ptr, const float * gate_bias_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t x_bias_stride, const uint32_t gate_bias_stride, const ggml_glu_op glu_op) {
    static_assert(ggml_cuda_type_traits<type>::qk == 256, "qk must be 256");
    constexpr int lpb = ggml_cuda_type_traits<type>::qi / get_vdr_mmvq(type);
    static_assert(lpb == 8 || lpb == 16, "qi/vdr must be 8 (8 blocks/wave) or 16 (4 blocks/wave)");
    static_assert(c_nwarps == 8, "c_nwarps must be 8 for compact qk256 WPR");
    static_assert(c_tail_rem == 0 || c_tail_rem == 1, "c_tail_rem must be 0 or 1");
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int warp_size = 64;
    constexpr int c_rpb     = c_nwarps; // 1 row/warp -> 8 rows/CTA
    constexpr int vdr       = get_vdr_mmvq(type);
    constexpr int bpi       = warp_size / lpb; // 8 for IQ1/IQ2/IQ3/IQ4_XS, 4 for Q4_K/Q5_K
    constexpr int nthreads  = c_nwarps * warp_size;

    const uint32_t pair_idx = blockIdx.y;
    ggml_cuda_pdl_sync();
    if (pair_idx >= *n_pairs_ptr) {
        ggml_cuda_pdl_lc();
        return;
    }

    const mmid_compact_pair pair = pairs_ptr[pair_idx];
    const uint32_t count = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(pair.count)));
    const int expert_id  = __builtin_amdgcn_readfirstlane(pair.expert_id);
    if (count == 0u || expert_id < 0) {
        ggml_cuda_pdl_lc();
        return;
    }

    const block_q8_1 * GGML_CUDA_RESTRICT y_base = (const block_q8_1 *) vy_ptr;
    float            * GGML_CUDA_RESTRICT dst    = dst_ptr;

    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int tid  = warp * warp_size + lane;

    [[maybe_unused]] uint32_t * s_iq3s_grid   = nullptr;
    [[maybe_unused]] uint32_t * s_iq3xxs_grid = nullptr;
    [[maybe_unused]] uint2    * s_iq2xxs_grid = nullptr;
    [[maybe_unused]] uint2    * s_iq2xs_grid  = nullptr;
    [[maybe_unused]] uint2    * s_iq2s_grid   = nullptr;
    [[maybe_unused]] uint32_t * s_iq1s_grid   = nullptr;
    if constexpr (type == GGML_TYPE_IQ3_S) {
        __shared__ uint32_t iq3s_grid_lds[512];
        if (tid < 512) {
            iq3s_grid_lds[tid] = iq3s_grid[tid];
        }
        __syncthreads();
        s_iq3s_grid = iq3s_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        __shared__ uint32_t iq3xxs_grid_lds[256];
        if (tid < 256) {
            iq3xxs_grid_lds[tid] = iq3xxs_grid[tid];
        }
        __syncthreads();
        s_iq3xxs_grid = iq3xxs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        __shared__ uint2 iq2xxs_grid_lds[256];
        const uint2 * src_grid = (const uint2 *) iq2xxs_grid;
        if (tid < 256) {
            iq2xxs_grid_lds[tid] = src_grid[tid];
        }
        __syncthreads();
        s_iq2xxs_grid = iq2xxs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        __shared__ uint2 iq2xs_grid_lds[512];
        const uint2 * src_grid = (const uint2 *) iq2xs_grid;
        if (tid < 512) {
            iq2xs_grid_lds[tid] = src_grid[tid];
        }
        __syncthreads();
        s_iq2xs_grid = iq2xs_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        __shared__ uint2 iq2s_grid_lds[1024];
        const uint2 * src_grid = (const uint2 *) iq2s_grid;
        for (int g = tid; g < 1024; g += nthreads) {
            iq2s_grid_lds[g] = src_grid[g];
        }
        __syncthreads();
        s_iq2s_grid = iq2s_grid_lds;
    } else if constexpr (type == GGML_TYPE_IQ1_S) {
        __shared__ uint32_t iq1s_grid_lds[2048];
        for (int g = tid; g < 2048; g += nthreads) {
            iq1s_grid_lds[g] = iq1s_grid_gpu[g];
        }
        __syncthreads();
        s_iq1s_grid = iq1s_grid_lds;
    }

    __shared__ float s_tail_lds[c_tail_rem > 0 ? c_rpb : 1][c_tail_rem > 0 ? MMID_COMPACT_GROUP_MAX : 1];
    __shared__ float s_up_lds[c_rpb][MMID_COMPACT_GROUP_MAX];

    const uint32_t e0 = pair.entries[0];
    const block_q8_1 * y0 = y_base + fastmodulo(mmid_compact_entry_slot(e0), nchannels_y) * stride_channel_y
                                   + mmid_compact_entry_token(e0) * stride_col_y;
    const block_q8_1 * y1 = y0;
    const block_q8_1 * y2 = y0;
    const block_q8_1 * y3 = y0;
    if (count > 1u) {
        const uint32_t e1 = pair.entries[1];
        y1 = y_base + fastmodulo(mmid_compact_entry_slot(e1), nchannels_y) * stride_channel_y
                    + mmid_compact_entry_token(e1) * stride_col_y;
    }
    if (count > 2u) {
        const uint32_t e2 = pair.entries[2];
        y2 = y_base + fastmodulo(mmid_compact_entry_slot(e2), nchannels_y) * stride_channel_y
                    + mmid_compact_entry_token(e2) * stride_col_y;
    }
    if (count > 3u) {
        const uint32_t e3 = pair.entries[3];
        y3 = y_base + fastmodulo(mmid_compact_entry_slot(e3), nchannels_y) * stride_channel_y
                    + mmid_compact_entry_token(e3) * stride_col_y;
    }

    const uint32_t row_cta          = c_rpb * blockIdx.x;
    const uint32_t row              = row_cta + static_cast<uint32_t>(warp);
    const int      kbx_base_cta     = static_cast<int>(static_cast<uint32_t>(pair.expert_id) * stride_channel_x + row_cta * stride_row_x);
    const int      blocks_per_row_x = static_cast<int>(ncols_x / 256u);
    const int      kbx_full         = blocks_per_row_x - c_tail_rem;
    const int      n_passes         = (vgate_ptr != nullptr) ? 2 : 1;

#pragma unroll 1
    for (int pass = 0; pass < n_passes; ++pass) {
        const void * GGML_CUDA_RESTRICT cur_vx = (pass == 0) ? vx_ptr : vgate_ptr;

        if constexpr (c_tail_rem == 1) {
            constexpr int tail_warps = c_rpb / bpi; // 1 for lpb==8 (IQ1/2/3/4_XS), 2 for lpb==16 (Q4_K/Q5_K)
            if (warp < tail_warps) {
                const int r_tail = warp * bpi + (lane / lpb);
                const int kqs_t  = vdr * (lane & (lpb - 1));
                const int kby_t  = kbx_full * 8;
                float tv0 = 0.0f, tv1 = 0.0f, tv2 = 0.0f, tv3 = 0.0f;
                if (row_cta + static_cast<uint32_t>(r_tail) < nrows_x) {
                    mmvq_call_qk256_cdna2_g4<type, decode_mode>(
                        cur_vx, y0 + kby_t, y1 + kby_t, y2 + kby_t, y3 + kby_t,
                        count, kbx_base_cta + r_tail * static_cast<int>(stride_row_x) + kbx_full, kqs_t,
                        s_iq3s_grid, s_iq3xxs_grid, s_iq2xxs_grid, s_iq2xs_grid, s_iq2s_grid, s_iq1s_grid,
                        tv0, tv1, tv2, tv3);
                }
                tv0 = warp_reduce_sum<lpb>(tv0);
                if (count > 1u) { tv1 = warp_reduce_sum<lpb>(tv1); }
                if (count > 2u) { tv2 = warp_reduce_sum<lpb>(tv2); }
                if (count > 3u) { tv3 = warp_reduce_sum<lpb>(tv3); }
                if ((lane & (lpb - 1)) == 0) {
                    s_tail_lds[r_tail][0] = tv0;
                    if (count > 1u) { s_tail_lds[r_tail][1] = tv1; }
                    if (count > 2u) { s_tail_lds[r_tail][2] = tv2; }
                    if (count > 3u) { s_tail_lds[r_tail][3] = tv3; }
                }
            }
        }

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (row < nrows_x) {
            const int kbx0    = lane / lpb;
            const int kqs     = vdr * (lane & (lpb - 1));
            const int off_row = kbx_base_cta + warp * static_cast<int>(stride_row_x);
            for (int kbx = kbx0; kbx < kbx_full; kbx += bpi) {
                const int kby = kbx * 8;
                mmvq_call_qk256_cdna2_g4<type, decode_mode>(
                    cur_vx, y0 + kby, y1 + kby, y2 + kby, y3 + kby,
                    count, off_row + kbx, kqs,
                    s_iq3s_grid, s_iq3xxs_grid, s_iq2xxs_grid, s_iq2xs_grid, s_iq2s_grid, s_iq1s_grid,
                    acc0, acc1, acc2, acc3);
            }
        }

        if (pass == n_passes - 1) {
            ggml_cuda_pdl_lc();
        }

        acc0 = warp_reduce_sum<warp_size, true>(acc0);
        if (count > 1u) { acc1 = warp_reduce_sum<warp_size, true>(acc1); }
        if (count > 2u) { acc2 = warp_reduce_sum<warp_size, true>(acc2); }
        if (count > 3u) { acc3 = warp_reduce_sum<warp_size, true>(acc3); }

        if constexpr (c_tail_rem == 1) {
            __syncthreads();
        }

        const uint32_t row_ep = c_rpb * blockIdx.x + static_cast<uint32_t>(warp);
        if (pass == 0 && n_passes == 2) {
            if (lane == 0 && row_ep < nrows_x) {
                const float xb = (x_bias_ptr != nullptr)
                    ? x_bias_ptr[static_cast<size_t>(pair.expert_id) * x_bias_stride + row_ep] : 0.0f;
                s_up_lds[warp][0] = acc0 + ((c_tail_rem == 1) ? s_tail_lds[warp][0] : 0.0f) + xb;
                if (count > 1u) { s_up_lds[warp][1] = acc1 + ((c_tail_rem == 1) ? s_tail_lds[warp][1] : 0.0f) + xb; }
                if (count > 2u) { s_up_lds[warp][2] = acc2 + ((c_tail_rem == 1) ? s_tail_lds[warp][2] : 0.0f) + xb; }
                if (count > 3u) { s_up_lds[warp][3] = acc3 + ((c_tail_rem == 1) ? s_tail_lds[warp][3] : 0.0f) + xb; }
            }
            if constexpr (c_tail_rem == 1) {
                __syncthreads();
            }
        } else if (lane == 0 && row_ep < nrows_x) {
            const float b = (n_passes == 2)
                ? ((gate_bias_ptr != nullptr) ? gate_bias_ptr[static_cast<size_t>(pair.expert_id) * gate_bias_stride + row_ep] : 0.0f)
                : ((x_bias_ptr    != nullptr) ? x_bias_ptr[static_cast<size_t>(pair.expert_id) * x_bias_stride + row_ep] : 0.0f);

            const float v0 = acc0 + ((c_tail_rem == 1) ? s_tail_lds[warp][0] : 0.0f) + b;
            const uint32_t ep0 = pair.entries[0];
            const uint32_t d0  = mmid_compact_entry_slot(ep0) * stride_channel_dst + mmid_compact_entry_token(ep0) * stride_col_dst;
            dst[d0 + row_ep] = (n_passes == 2) ? mmid_compact_apply_glu_device(s_up_lds[warp][0], v0, glu_op) : v0;

            if (count > 1u) {
                const float v1 = acc1 + ((c_tail_rem == 1) ? s_tail_lds[warp][1] : 0.0f) + b;
                const uint32_t ep1 = pair.entries[1];
                const uint32_t d1  = mmid_compact_entry_slot(ep1) * stride_channel_dst + mmid_compact_entry_token(ep1) * stride_col_dst;
                dst[d1 + row_ep] = (n_passes == 2) ? mmid_compact_apply_glu_device(s_up_lds[warp][1], v1, glu_op) : v1;
            }
            if (count > 2u) {
                const float v2 = acc2 + ((c_tail_rem == 1) ? s_tail_lds[warp][2] : 0.0f) + b;
                const uint32_t ep2 = pair.entries[2];
                const uint32_t d2  = mmid_compact_entry_slot(ep2) * stride_channel_dst + mmid_compact_entry_token(ep2) * stride_col_dst;
                dst[d2 + row_ep] = (n_passes == 2) ? mmid_compact_apply_glu_device(s_up_lds[warp][2], v2, glu_op) : v2;
            }
            if (count > 3u) {
                const float v3 = acc3 + ((c_tail_rem == 1) ? s_tail_lds[warp][3] : 0.0f) + b;
                const uint32_t ep3 = pair.entries[3];
                const uint32_t d3  = mmid_compact_entry_slot(ep3) * stride_channel_dst + mmid_compact_entry_token(ep3) * stride_col_dst;
                dst[d3 + row_ep] = (n_passes == 2) ? mmid_compact_apply_glu_device(s_up_lds[warp][3], v3, glu_op) : v3;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vgate_ptr, vy_ptr, pairs_ptr, n_pairs_ptr, x_bias_ptr, gate_bias_ptr, dst_ptr,
        ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst, x_bias_stride, gate_bias_stride, glu_op);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

template <ggml_type type>
static void launch_moe_vdr4_compact_fused(
        const void * vx, const void * vgate, const void * vy,
        const mmid_compact_pair * pairs, const uint32_t * n_pairs,
        const float * x_bias, const float * gate_bias, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t x_bias_stride, const uint32_t gate_bias_stride, const ggml_glu_op glu_op,
        const int max_pairs, cudaStream_t stream) {
    const uint32_t nblocks_x = ncols_x / 32u;
    const bool use_tail4 = (nblocks_x >= 36u && (nblocks_x % 32u) == 4u);
    const dim3 block_nums((nrows_x + 15u) / 16u, static_cast<uint32_t>(max_pairs), 1u);
    const dim3 block_dims(64u, 8u, 1u);
    const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
    if (use_tail4) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_vdr4_compact_fused<type, 4>, lp,
            vx, vgate, vy, pairs, n_pairs, x_bias, gate_bias, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
            x_bias_stride, gate_bias_stride, glu_op);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_vdr4_compact_fused<type, 0>, lp,
            vx, vgate, vy, pairs, n_pairs, x_bias, gate_bias, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
            x_bias_stride, gate_bias_stride, glu_op);
    }
}

template <ggml_type type, int decode_mode = 1>
static void launch_moe_qk256_compact_fused(
        const void * vx, const void * vgate, const void * vy,
        const mmid_compact_pair * pairs, const uint32_t * n_pairs,
        const float * x_bias, const float * gate_bias, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t x_bias_stride, const uint32_t gate_bias_stride, const ggml_glu_op glu_op,
        const int max_pairs, cudaStream_t stream) {
    constexpr uint32_t bpi = 64u / (ggml_cuda_type_traits<type>::qi / get_vdr_mmvq(type));
    const uint32_t nblocks_x = ncols_x / 256u;
    const bool use_tail1 = (nblocks_x >= bpi + 1u && (nblocks_x % bpi) == 1u);
    const dim3 block_nums((nrows_x + 7u) / 8u, static_cast<uint32_t>(max_pairs), 1u);
    const dim3 block_dims(64u, 8u, 1u);
    const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
    if (use_tail1) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_qk256_compact_fused<type, 8, 1, decode_mode>, lp,
            vx, vgate, vy, pairs, n_pairs, x_bias, gate_bias, dst, ncols_x, nrows_x, nchannels_y,
            stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
            x_bias_stride, gate_bias_stride, glu_op);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_qk256_compact_fused<type, 8, 0, decode_mode>, lp,
            vx, vgate, vy, pairs, n_pairs, x_bias, gate_bias, dst, ncols_x, nrows_x, nchannels_y,
            stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
            x_bias_stride, gate_bias_stride, glu_op);
    }
}

static bool ggml_cuda_try_mul_mat_vec_q_moe_compact_wpr_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const void * src1_q8_1,
        const ggml_tensor * ids, const ggml_tensor * dst, float * dst_d,
        const ggml_cuda_mm_fusion_args_host * fusion, const ggml_cuda_mm_fusion_args_device & fusion_local,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ncols_dst, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t s01, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t s02, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const int64_t ids_stride, const int64_t ne13, const int64_t ne3, cudaStream_t stream) {
    const int device    = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    if (ne03 != 1 || ne13 != 1 || ne3 != 1 ||
        !ggml_cuda_mmid_compact_wpr_fusion_applies(src0, src1, dst, fusion, cc, warp_size)) {
        return false;
    }

    const int n_experts     = static_cast<int>(ne02);
    const int n_tokens      = static_cast<int>(ncols_dst);
    const int n_expert_used = static_cast<int>(nchannels_dst);
    const int max_pairs     = mmid_compact_max_pairs(n_experts, n_tokens, n_expert_used);
    if (max_pairs <= 0 || max_pairs > MMID_COMPACT_HARD_MAX_PAIRS) {
        return false;
    }

    ggml_cuda_pool_alloc<char> fallback_alloc(ctx.pool());
    void * buf = ctx.mmid_compact_buf;
    bool using_persistent = (buf != nullptr);
    if (!using_persistent) {
        bool capturing = false;
#ifdef USE_CUDA_GRAPH
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
        capturing = cap != cudaStreamCaptureStatusNone;
#endif
        if (!capturing) {
            if (cudaMalloc(&ctx.mmid_compact_buf, MMID_COMPACT_PERSISTENT_BYTES) == cudaSuccess) {
                buf = ctx.mmid_compact_buf;
                using_persistent = true;
            } else {
                (void) cudaGetLastError();
                ctx.mmid_compact_buf = nullptr;
            }
        }
        if (buf == nullptr) {
            buf = fallback_alloc.alloc(MMID_COMPACT_PERSISTENT_BYTES);
        }
    }

    mmid_compact_pair * pairs_ptr   = reinterpret_cast<mmid_compact_pair *>(buf);
    uint32_t          * n_pairs_ptr = reinterpret_cast<uint32_t *>(
        reinterpret_cast<char *>(buf) + static_cast<size_t>(MMID_COMPACT_HARD_MAX_PAIRS) * sizeof(mmid_compact_pair));

    const bool cache_hit = using_persistent &&
        ctx.mmid_compact_key        == ids &&
        ctx.mmid_compact_data       == ids->data &&
        ctx.mmid_compact_strm       == stream &&
        ctx.mmid_compact_epoch      == ctx.graph_compute_epoch &&
        ctx.mmid_compact_n_experts  == n_experts &&
        ctx.mmid_compact_n_tokens   == n_tokens &&
        ctx.mmid_compact_n_used     == n_expert_used &&
        ctx.mmid_compact_ids_stride == static_cast<int>(ids_stride) &&
        ctx.mmid_compact_max_pairs  == max_pairs;

    if (!cache_hit) {
        ggml_cuda_launch_mmid_compact_pairs(
            (const int32_t *) ids->data, pairs_ptr, n_pairs_ptr,
            n_experts, n_tokens, n_expert_used, static_cast<int>(ids_stride), max_pairs, stream);
        if (using_persistent) {
            ctx.mmid_compact_key        = ids;
            ctx.mmid_compact_data       = ids->data;
            ctx.mmid_compact_strm       = stream;
            ctx.mmid_compact_epoch      = ctx.graph_compute_epoch;
            ctx.mmid_compact_n_experts  = n_experts;
            ctx.mmid_compact_n_tokens   = n_tokens;
            ctx.mmid_compact_n_used     = n_expert_used;
            ctx.mmid_compact_ids_stride = static_cast<int>(ids_stride);
            ctx.mmid_compact_max_pairs  = max_pairs;
        }
    }

    const float * x_bias_d    = (const float *) fusion_local.x_bias;
    const float * gate_bias_d = (const float *) fusion_local.gate_bias;
    const uint32_t x_bias_stride    = fusion->x_bias    ? static_cast<uint32_t>(fusion->x_bias->nb[1] / sizeof(float)) : 0u;
    const uint32_t gate_bias_stride = fusion->gate_bias ? static_cast<uint32_t>(fusion->gate_bias->nb[1] / sizeof(float)) : 0u;
    const uint3 nchannels_y_fd = init_fastdiv_values(static_cast<uint32_t>(nchannels_y));

    switch (src0->type) {
        case GGML_TYPE_IQ4_NL:
            launch_moe_vdr4_compact_fused<GGML_TYPE_IQ4_NL>(
                src0->data, fusion_local.gate, src1_q8_1, pairs_ptr, n_pairs_ptr, x_bias_d, gate_bias_d, dst_d,
                ne00, nchannels_y_fd, ne01, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, x_bias_stride, gate_bias_stride, fusion_local.glu_op, max_pairs, stream);
            return true;
        case GGML_TYPE_Q4_0:
            launch_moe_vdr4_compact_fused<GGML_TYPE_Q4_0>(
                src0->data, fusion_local.gate, src1_q8_1, pairs_ptr, n_pairs_ptr, x_bias_d, gate_bias_d, dst_d,
                ne00, nchannels_y_fd, ne01, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, x_bias_stride, gate_bias_stride, fusion_local.glu_op, max_pairs, stream);
            return true;
        case GGML_TYPE_MXFP4:
            launch_moe_vdr4_compact_fused<GGML_TYPE_MXFP4>(
                src0->data, fusion_local.gate, src1_q8_1, pairs_ptr, n_pairs_ptr, x_bias_d, gate_bias_d, dst_d,
                ne00, nchannels_y_fd, ne01, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, x_bias_stride, gate_bias_stride, fusion_local.glu_op, max_pairs, stream);
            return true;
        case GGML_TYPE_IQ3_S:
            launch_moe_qk256_compact_fused<GGML_TYPE_IQ3_S>(
                src0->data, fusion_local.gate, src1_q8_1, pairs_ptr, n_pairs_ptr, x_bias_d, gate_bias_d, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, x_bias_stride, gate_bias_stride, fusion_local.glu_op, max_pairs, stream);
            return true;
        case GGML_TYPE_IQ3_XXS:
            launch_moe_qk256_compact_fused<GGML_TYPE_IQ3_XXS>(
                src0->data, fusion_local.gate, src1_q8_1, pairs_ptr, n_pairs_ptr, x_bias_d, gate_bias_d, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, x_bias_stride, gate_bias_stride, fusion_local.glu_op, max_pairs, stream);
            return true;
        case GGML_TYPE_IQ2_XXS:
            launch_moe_qk256_compact_fused<GGML_TYPE_IQ2_XXS>(
                src0->data, fusion_local.gate, src1_q8_1, pairs_ptr, n_pairs_ptr, x_bias_d, gate_bias_d, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, x_bias_stride, gate_bias_stride, fusion_local.glu_op, max_pairs, stream);
            return true;
        case GGML_TYPE_IQ2_XS:
            launch_moe_qk256_compact_fused<GGML_TYPE_IQ2_XS>(
                src0->data, fusion_local.gate, src1_q8_1, pairs_ptr, n_pairs_ptr, x_bias_d, gate_bias_d, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, x_bias_stride, gate_bias_stride, fusion_local.glu_op, max_pairs, stream);
            return true;
        case GGML_TYPE_IQ2_S:
            launch_moe_qk256_compact_fused<GGML_TYPE_IQ2_S>(
                src0->data, fusion_local.gate, src1_q8_1, pairs_ptr, n_pairs_ptr, x_bias_d, gate_bias_d, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, x_bias_stride, gate_bias_stride, fusion_local.glu_op, max_pairs, stream);
            return true;
        case GGML_TYPE_IQ1_S:
            launch_moe_qk256_compact_fused<GGML_TYPE_IQ1_S>(
                src0->data, fusion_local.gate, src1_q8_1, pairs_ptr, n_pairs_ptr, x_bias_d, gate_bias_d, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, x_bias_stride, gate_bias_stride, fusion_local.glu_op, max_pairs, stream);
            return true;
        case GGML_TYPE_IQ4_XS:
            launch_moe_qk256_compact_fused<GGML_TYPE_IQ4_XS>(
                src0->data, fusion_local.gate, src1_q8_1, pairs_ptr, n_pairs_ptr, x_bias_d, gate_bias_d, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, x_bias_stride, gate_bias_stride, fusion_local.glu_op, max_pairs, stream);
            return true;
        case GGML_TYPE_Q4_K:
            if (ggml_cuda_q4_compact_g4_enabled()) {
                launch_moe_qk256_compact_fused<GGML_TYPE_Q4_K>(
                    src0->data, fusion_local.gate, src1_q8_1, pairs_ptr, n_pairs_ptr, x_bias_d, gate_bias_d, dst_d,
                    ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                    s02, stride_channel_y, stride_channel_dst, x_bias_stride, gate_bias_stride, fusion_local.glu_op, max_pairs, stream);
            } else {
                launch_moe_qk256_compact_fused<GGML_TYPE_Q4_K, 0>(
                    src0->data, fusion_local.gate, src1_q8_1, pairs_ptr, n_pairs_ptr, x_bias_d, gate_bias_d, dst_d,
                    ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                    s02, stride_channel_y, stride_channel_dst, x_bias_stride, gate_bias_stride, fusion_local.glu_op, max_pairs, stream);
            }
            return true;
        case GGML_TYPE_Q5_K:
            launch_moe_qk256_compact_fused<GGML_TYPE_Q5_K>(
                src0->data, fusion_local.gate, src1_q8_1, pairs_ptr, n_pairs_ptr, x_bias_d, gate_bias_d, dst_d,
                ne00, ne01, nchannels_y_fd, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, x_bias_stride, gate_bias_stride, fusion_local.glu_op, max_pairs, stream);
            return true;
        case GGML_TYPE_NVFP4:
            if (!ggml_cuda_nvfp4_wpr_enabled()) {
                return false;
            }
            launch_moe_nvfp4_compact(
                src0->data, src1_q8_1, pairs_ptr, n_pairs_ptr, (const float *) fusion_local.x_scale, dst_d,
                ne00, nchannels_y_fd, ne01, s01, stride_col_y, stride_col_dst,
                s02, stride_channel_y, stride_channel_dst, max_pairs, stream);
            return true;
        default:
            return false;
    }
}
#endif // defined(GGML_USE_HIP)

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false,
        const bool halfwave_rows = false, const bool fixed_1536_cdna2 = false,
        const bool eight_warp_q8_cdna2 = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, fixed_1536_cdna2, eight_warp_q8_cdna2);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps) * (halfwave_rows ? 2 : 1);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

#ifdef Q8_LDS_PREFETCH_COMPILED
// GGML_CUDA_Q8_PREFETCH: 0=off (default), 1=on default-cached weight DMA, 2=on SLC/streaming.
static int q8pf_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_Q8_PREFETCH");
        return e ? atoi(e) : 0;
    }();
    return mode;
}

static void mul_mat_vec_q8_0_prefetch_launch(
        const void * vx, const void * vy, float * dst,
        const uint32_t ncols_x, const uint32_t stride_row_x, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, cudaStream_t stream, int mode) {
    // nwarps == 4 matches calc_nwarps(Q8_0, ncols_dst=1, GCN table) for CDNA2.
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
    if (mode == 2) {
        ggml_cuda_kernel_launch(mul_mat_vec_q8_0_prefetch<4, 2>, lp,
            vx, vy, dst, ncols_x, stride_row_x, stride_col_dst, channel_ratio, stride_channel_x,
            stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q8_0_prefetch<4, 0>, lp,
            vx, vy, dst, ncols_x, stride_row_x, stride_col_dst, channel_ratio, stride_channel_x,
            stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
    }
}
#endif // Q8_LDS_PREFETCH_COMPILED

template<ggml_type type, int c_ncols_dst, bool small_k = false, int ncols_x_fixed = 0,
          bool eight_warp_q8_cdna2 = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            if constexpr (type == GGML_TYPE_Q4_K && c_ncols_dst == 1) {
                const bool use_bias_only = fusion.gate == nullptr && fusion.x_bias != nullptr &&
                    fusion.gate_bias == nullptr && fusion.x_scale == nullptr && fusion.gate_scale == nullptr;
                if (use_bias_only) {
                    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, ncols_x_fixed, false, true, eight_warp_q8_cdna2>, launch_params,
                         vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                         channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                         sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
                    return;
                }
                const bool use_gate_only_swiglu = fusion.gate != nullptr && fusion.x_bias == nullptr &&
                    fusion.gate_bias == nullptr && fusion.x_scale == nullptr && fusion.gate_scale == nullptr &&
                    fusion.glu_op == GGML_GLU_OP_SWIGLU;
                if (use_gate_only_swiglu) {
                    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, ncols_x_fixed, true, false, eight_warp_q8_cdna2>, launch_params,
                         vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                         channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                         sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
                    return;
                }
            }
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, ncols_x_fixed, false, false, eight_warp_q8_cdna2>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, ncols_x_fixed, false, false, eight_warp_q8_cdna2>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type, int rows_per_block>
static void mul_mat_vec_q_moe_launch_rpb(
        const void * vx, const void * vy, const int32_t * ids, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst);

    if (ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        // n <= 8: unchanged single launch.
        const dim3 block_dims(warp_size, ncols_dst);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block>, launch_params,
            vx, vy, ids, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
        return;
    }

    // AK-MMID-SPLIT16: 9..16 tokens (only reachable with GGML_CUDA_MMVQ_MOE_SPLIT16=1). The MoE kernel has no
    // cross-token weight reuse (one warp per token, each reading its own expert), so chunking the token columns into
    // <= 8-wide launches costs the same weight bytes as one 16-warp launch and keeps the kernel's 8-warp launch bounds.
    GGML_ASSERT(ncols_dst <= MMVQ_MOE_SPLIT16_MAX_BATCH);
    for (uint32_t c0 = 0; c0 < ncols_dst; c0 += MMVQ_MAX_BATCH_SIZE) {
        const uint32_t nc = std::min<uint32_t>(MMVQ_MAX_BATCH_SIZE, ncols_dst - c0);
        const dim3 block_dims(warp_size, nc);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block>, launch_params,
            vx, (const void *) ((const block_q8_1 *) vy + (size_t) c0*stride_col_y), ids + (size_t) c0*ids_stride,
            dst + (size_t) c0*stride_col_dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            nc, ids_stride);
    }
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

#if defined(GGML_USE_HIP)
    // INK2-NVFP4-CDNA2-WPR-1: CDNA2 (gfx90a) shared-y + packed-tail multi-token MoE kernel for NVFP4.
    if constexpr (type == GGML_TYPE_NVFP4) {
        const int device = ggml_cuda_get_device();
        const int cc     = ggml_cuda_info().devices[device].cc;
        if (cc == GGML_CUDA_CC_CDNA2 && warp_size == 64 && ncols_x >= 1024 && ggml_cuda_nvfp4_wpr_enabled()) {
            const uint32_t n_halves = ncols_x / 32u;
            const dim3 block_dims(64, 4, 1);
            if (n_halves <= 48u && (n_halves % 32u) == 4u && n_halves >= 36u) {
                const dim3 block_nums((nrows_x + 15) / 16, nchannels_dst, ncols_dst);
                const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_nvfp4_wpr_moe<true, 4>, lp,
                    vx, vy, ids, dst, ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst, ids_stride);
            } else if (n_halves <= 48u && (n_halves % 32u) == 0u && n_halves >= 32u) {
                const dim3 block_nums((nrows_x + 15) / 16, nchannels_dst, ncols_dst);
                const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_nvfp4_wpr_moe<true, 0>, lp,
                    vx, vy, ids, dst, ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst, ids_stride);
            } else if (n_halves >= 72u && (n_halves % 64u) == 8u) {
                const dim3 block_nums((nrows_x + 7) / 8, nchannels_dst, ncols_dst);
                const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_nvfp4_wpr_moe<false, 8>, lp,
                    vx, vy, ids, dst, ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst, ids_stride);
            } else {
                const dim3 block_nums((nrows_x + 7) / 8, nchannels_dst, ncols_dst);
                const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_nvfp4_wpr_moe<false, 0>, lp,
                    vx, vy, ids, dst, ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst, ids_stride);
            }
            return;
        }
    }
    // INK2-MMVQ-CDNA2-MOE-PACKED-WPR-V2: CDNA2 (gfx90a) shared-y + packed-tail multi-token MoE kernels.
    if constexpr (type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_MXFP4) {
        const int device = ggml_cuda_get_device();
        const int cc     = ggml_cuda_info().devices[device].cc;
        if (cc == GGML_CUDA_CC_CDNA2 && warp_size == 64 && ncols_x >= 1024 && nrows_x % 2 == 0 &&
            ggml_cuda_moe_packed_wpr_enabled()) {
            const uint32_t rem = (ncols_x / 32) % 32;
            if (rem == 0 || rem == 4) {
                const dim3 block_nums((nrows_x + 15) / 16, nchannels_dst, ncols_dst);
                const dim3 block_dims(64, 4, 1);
                const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                if (rem == 0) {
                    ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_vdr4<type, 0>, lp,
                        vx, vy, ids, dst, ncols_x, nchannels_y, nrows_x,
                        stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst, ids_stride);
                } else {
                    ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_vdr4<type, 4>, lp,
                        vx, vy, ids, dst, ncols_x, nchannels_y, nrows_x,
                        stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst, ids_stride);
                }
                return;
            }
        }
    }
    if constexpr (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
                  type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S ||
                  type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        const int device = ggml_cuda_get_device();
        const int cc     = ggml_cuda_info().devices[device].cc;
        if (cc == GGML_CUDA_CC_CDNA2 && warp_size == 64 && ncols_x >= 2048 && nrows_x % 2 == 0 &&
            ggml_cuda_moe_packed_wpr_enabled()) {
            constexpr uint32_t bpi = 64u / (ggml_cuda_type_traits<type>::qi / get_vdr_mmvq(type));
            const uint32_t rem = (ncols_x / 256) % bpi;
            if (rem == 0 || rem == 1) {
                constexpr int c_nwarps = 8;
                const dim3 block_nums((nrows_x + c_nwarps * 2 - 1) / (c_nwarps * 2), nchannels_dst, ncols_dst);
                const dim3 block_dims(64, c_nwarps, 1);
                const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                const uint3 dummy_fd = make_uint3(0, 0, 0);
                if (rem == 0) {
                    ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_qk256<type, c_nwarps, 0, true>, lp,
                        vx, vy, ids, dst, ncols_x, nrows_x, nchannels_y,
                        stride_row_x, stride_col_y, stride_col_dst,
                        dummy_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                        dummy_fd, 0u, 0u, 0u, ids_stride);
                } else {
                    ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_qk256<type, c_nwarps, 1, true>, lp,
                        vx, vy, ids, dst, ncols_x, nrows_x, nchannels_y,
                        stride_row_x, stride_col_y, stride_col_dst,
                        dummy_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                        dummy_fd, 0u, 0u, 0u, ids_stride);
                }
                return;
            }
        }
    }
    // #35g-gpu + EVL-02 Fix 3a: IQ4_NL & Q4_0 MoE sit at 36-47 VGPR (headroom at 8 w/s on gfx90a);
    // rpb=4 halves Q8_1 reload traffic while staying <= 64 VGPR (8 w/s, 0 spills).
    if constexpr (type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q4_0) {
        const int device = ggml_cuda_get_device();
        const int cc     = ggml_cuda_info().devices[device].cc;
        if (cc == GGML_CUDA_CC_CDNA2 && warp_size == 64 && nrows_x % 4 == 0 && ggml_cuda_lowquant_rpb4_enabled()) {
            mul_mat_vec_q_moe_launch_rpb<type, 4>(
                vx, vy, ids, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
            return;
        }
    }
#endif

    mul_mat_vec_q_moe_launch_rpb<type, 2>(
        vx, vy, ids, dst, ncols_x, nchannels_y, nrows_x,
        stride_row_x, stride_col_y, stride_col_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst,
        ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst_in,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE || (ids != nullptr && ncols_dst <= MMVQ_MOE_SPLIT16_MAX_BATCH));

    // MMID-Q8-N1-ODDM: the multi-row (small_k / fixed small_k / DPP) store guards compare row0+row against
    // stride_col_dst. For MUL_MAT_ID the host passes s2 = ne0*n_used, so a tail CTA on a row count that is not
    // a multiple of rows_per_cuda_block wrote past its expert slot (into the next slot, racing it; past dst on the
    // last slot). With ids and a single token (every ncols_dst == 1 launch below; ncols_dst > 1 returns to the MoE
    // kernel, which keeps the real token stride) j == 0 only, so stride_col_dst is used solely as that bound:
    // clamp it to the per-slot row count ne0 (== nrows_x). Covers every small_k shape, incl. Q4_K ncols_x == 1536.
    const int stride_col_dst = (ids != nullptr && ncols_dst == 1) ? nrows_x : stride_col_dst_in;

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

#if defined(GGML_USE_HIP)
    if constexpr (type == GGML_TYPE_Q8_0) {
        if (!has_ids && !has_fusion && cc == GGML_CUDA_CC_CDNA2 && warp_size == 64 &&
                nrows_x <= 512 && nrows_x % 4 == 0 && ncols_x <= 2048 && ncols_dst <= 4 &&
                ggml_hip_mmvq_w33s_enabled() && (ncols_dst != 1 || q8pf_mode() == 0)) {
            const dim3 block_nums(nrows_x, nchannels_dst, nsamples_dst);
            const auto launch = [&](auto cols) {
                constexpr int nc = decltype(cols)::value;
                const dim3 block_dims(64, nc == 1 ? 8 : 2, 1);
                const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q8_0_w33s<nc>, lp,
                    vx, vy, dst, ncols_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            };
            switch (ncols_dst) {
                case 1: launch(std::integral_constant<int, 1>{}); break;
                case 2: launch(std::integral_constant<int, 2>{}); break;
                case 3: launch(std::integral_constant<int, 3>{}); break;
                case 4: launch(std::integral_constant<int, 4>{}); break;
            }
            return;
        }
    }
#endif // GGML_USE_HIP

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
        constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
#if defined(GGML_USE_HIP)
        const int     vdr                   = (type == GGML_TYPE_MXFP4 && c_ncols_dst == 1) ? 4 : get_vdr_mmvq(type);
#else
        constexpr int vdr                   = get_vdr_mmvq(type);
#endif
        const int     blocks_per_row_x      = ncols_x / qk;
        const int     blocks_per_iter_1warp = vdr * warp_size / qi;
        const int     nwarps                = calc_nwarps(type, c_ncols_dst, table_id);
        bool          use                   = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 &&
                    !(cc == GGML_CUDA_CC_CDNA2 && !has_fusion &&
                      (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
                       type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S ||
                       type == GGML_TYPE_IQ4_XS)) &&
                    std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    switch (ncols_dst) {
        case 1: {
            constexpr int c_ncols_dst = 1;

#if defined(GGML_USE_HIP)
            // INK2-NVFP4-CDNA2-WPR-1 (ncols_dst == 1): zero-barrier packed-tail CDNA2 WPR for NVFP4
            // (dense or MoE ids, with or without per-expert/scalar x_scale fusion).
            if constexpr (type == GGML_TYPE_NVFP4) {
                const bool scale_only_or_plain = fusion.gate == nullptr && fusion.x_bias == nullptr &&
                    fusion.gate_bias == nullptr && fusion.gate_scale == nullptr;
                if (cc == GGML_CUDA_CC_CDNA2 && warp_size == 64 && scale_only_or_plain &&
                    ncols_x >= 1024 && ggml_cuda_nvfp4_wpr_enabled()) {
                    const uint32_t n_halves = ncols_x / 32u;
                    const dim3 block_dims(64, 4, 1);
                    const float * x_scale_d = (const float *) fusion.x_scale;
                    if (n_halves <= 48u && (n_halves % 32u) == 4u && n_halves >= 36u) {
                        const dim3 block_nums((nrows_x + 15) / 16, nchannels_dst, nsamples_dst);
                        const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                        ggml_cuda_kernel_launch(mul_mat_vec_q_nvfp4_wpr_m1<true, 4>, lp,
                            vx, vy, ids, x_scale_d, dst, ncols_x, nrows_x, nchannels_y_fd,
                            stride_row_x, stride_col_dst, channel_ratio_fd,
                            stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                            stride_sample_x, stride_sample_y, stride_sample_dst);
                    } else if (n_halves <= 48u && (n_halves % 32u) == 0u && n_halves >= 32u) {
                        const dim3 block_nums((nrows_x + 15) / 16, nchannels_dst, nsamples_dst);
                        const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                        ggml_cuda_kernel_launch(mul_mat_vec_q_nvfp4_wpr_m1<true, 0>, lp,
                            vx, vy, ids, x_scale_d, dst, ncols_x, nrows_x, nchannels_y_fd,
                            stride_row_x, stride_col_dst, channel_ratio_fd,
                            stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                            stride_sample_x, stride_sample_y, stride_sample_dst);
                    } else if (n_halves >= 72u && (n_halves % 64u) == 8u) {
                        const dim3 block_nums((nrows_x + 7) / 8, nchannels_dst, nsamples_dst);
                        const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                        ggml_cuda_kernel_launch(mul_mat_vec_q_nvfp4_wpr_m1<false, 8>, lp,
                            vx, vy, ids, x_scale_d, dst, ncols_x, nrows_x, nchannels_y_fd,
                            stride_row_x, stride_col_dst, channel_ratio_fd,
                            stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                            stride_sample_x, stride_sample_y, stride_sample_dst);
                    } else {
                        const dim3 block_nums((nrows_x + 7) / 8, nchannels_dst, nsamples_dst);
                        const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                        ggml_cuda_kernel_launch(mul_mat_vec_q_nvfp4_wpr_m1<false, 0>, lp,
                            vx, vy, ids, x_scale_d, dst, ncols_x, nrows_x, nchannels_y_fd,
                            stride_row_x, stride_col_dst, channel_ratio_fd,
                            stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                            stride_sample_x, stride_sample_y, stride_sample_dst);
                    }
                    return;
                }
            }
            // INK2-MMVQ-CDNA2-MOE-PACKED-WPR-V2 (ncols_dst == 1): eliminate 56.25% tail-lane waste on
            // K=1152 (36 = 32+4 vdr4 blocks) and K=2304 (9 = 8+1 qk256 superblocks) at n=1 decode too.
            if constexpr (type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_MXFP4) {
                if (cc == GGML_CUDA_CC_CDNA2 && warp_size == 64 && has_ids && nsamples_dst == 1 && !has_fusion &&
                    ncols_x >= 1024 && nrows_x % 2 == 0 && ((ncols_x / 32) % 32 == 4) &&
                    ggml_cuda_moe_packed_wpr_enabled()) {
                    const dim3 block_nums((nrows_x + 15) / 16, nchannels_dst, 1);
                    const dim3 block_dims(64, 4, 1);
                    const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                    ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_vdr4<type, 4>, lp,
                        vx, vy, ids, dst, ncols_x, nchannels_y_fd, nrows_x,
                        stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst, ids_stride);
                    return;
                }
            }
            if constexpr (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
                          type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S ||
                          type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
                constexpr uint32_t bpi = 64u / (ggml_cuda_type_traits<type>::qi / get_vdr_mmvq(type));
                if (cc == GGML_CUDA_CC_CDNA2 && warp_size == 64 && !has_fusion && ncols_x >= 2048 &&
                    nrows_x % 2 == 0 && ((ncols_x / 256) % bpi == 1) && ggml_cuda_moe_packed_wpr_enabled()) {
                    constexpr bool lds_8kb = (type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ1_S);
                    constexpr int c_nwarps = lds_8kb ? 8 : 4;
                    if (has_ids && nsamples_dst == 1) {
                        if constexpr (lds_8kb) {
                            if (mmvq_wpr_moe_m1_r8_enabled() && nrows_x >= 1024) {
                                const dim3 block_nums((nrows_x + c_nwarps * 8 - 1) / (c_nwarps * 8), nchannels_dst, 1);
                                const dim3 block_dims(64, c_nwarps, 1);
                                const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                                const uint3 dummy_fd = make_uint3(0, 0, 0);
                                ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_qk256_r8<type, c_nwarps, true>, lp,
                                    vx, vy, ids, dst, ncols_x, nrows_x, nchannels_y_fd,
                                    stride_row_x, stride_col_y, stride_col_dst,
                                    dummy_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                                    dummy_fd, 0u, 0u, 0u, ids_stride);
                                return;
                            }
                        }
                        const dim3 block_nums((nrows_x + c_nwarps * 2 - 1) / (c_nwarps * 2), nchannels_dst, 1);
                        const dim3 block_dims(64, c_nwarps, 1);
                        const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                        const uint3 dummy_fd = make_uint3(0, 0, 0);
                        ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_qk256<type, c_nwarps, 1, true>, lp,
                            vx, vy, ids, dst, ncols_x, nrows_x, nchannels_y_fd,
                            stride_row_x, stride_col_y, stride_col_dst,
                            dummy_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            dummy_fd, 0u, 0u, 0u, ids_stride);
                        return;
                    } else if (!has_ids) {
                        const dim3 block_nums((nrows_x + c_nwarps * 2 - 1) / (c_nwarps * 2), nchannels_dst, nsamples_dst);
                        const dim3 block_dims(64, c_nwarps, 1);
                        const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                        ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr_moe_qk256<type, c_nwarps, 1, false>, lp,
                            vx, vy, nullptr, dst, ncols_x, nrows_x, nchannels_y_fd,
                            stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, 0u);
                        return;
                    }
                }
            }
            // #35g-gpu + EVL-02 Fix 3a/3b: CDNA2 zero-barrier warp-per-row low-quant & K-quant GEMV
            // (IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_NL / IQ4_XS / Q4_0 / MXFP4 / Q4_K / Q5_K / Q6_K).
            // Amortizes Q8_1 activations 4x-8x in vL1d (+ 2x register CSE when c_rpw == 2) and IQ LDS grids
            // across 4-8 rows with 0 B tmp_shared LDS and 8 w/s occupancy on gfx90a.
            // Note: IQ1_S and IQ2_S use 8 KiB LDS, so ALWAYS force c_nwarps=4 (256T -> 8 WGs/CU -> 8 w/s).
            if constexpr (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
                          type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S ||
                          type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_0 ||
                          type == GGML_TYPE_MXFP4 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
                          type == GGML_TYPE_Q6_K) {
                if (cc == GGML_CUDA_CC_CDNA2 && warp_size == 64 && ncols_x >= 1024 && ggml_cuda_lowquant_rpb4_enabled()) {
                    constexpr bool lds_8kb = (type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ1_S);
                    if (!has_fusion && nrows_x % 2 == 0) {
                        const int64_t total_rows = (int64_t) nrows_x * nchannels_dst * nsamples_dst;
                        if (lds_8kb || total_rows >= 3328) {
                            constexpr int c_nwarps = 4;
                            constexpr int c_rpw    = 2;
                            const dim3 block_nums((nrows_x + c_nwarps * c_rpw - 1) / (c_nwarps * c_rpw), nchannels_dst, nsamples_dst);
                            const dim3 block_dims(64, c_nwarps, 1);
                            const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                            ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr<type, c_ncols_dst, c_nwarps, c_rpw, false>, lp,
                                vx, vy, ids, nullptr, dst, ncols_x, nrows_x, nchannels_y_fd,
                                stride_row_x, stride_col_y, stride_col_dst, channel_ratio_fd,
                                stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                                stride_sample_x, stride_sample_y, stride_sample_dst, 0.0f);
                            return;
                        } else {
                            if constexpr (!lds_8kb) {
                                constexpr int c_nwarps = 2;
                                constexpr int c_rpw    = 2;
                                const dim3 block_nums((nrows_x + c_nwarps * c_rpw - 1) / (c_nwarps * c_rpw), nchannels_dst, nsamples_dst);
                                const dim3 block_dims(64, c_nwarps, 1);
                                const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                                ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr<type, c_ncols_dst, c_nwarps, c_rpw, false>, lp,
                                    vx, vy, ids, nullptr, dst, ncols_x, nrows_x, nchannels_y_fd,
                                    stride_row_x, stride_col_y, stride_col_dst, channel_ratio_fd,
                                    stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                                    stride_sample_x, stride_sample_y, stride_sample_dst, 0.0f);
                                return;
                            }
                        }
                    }
                    const bool use_gate_only_swiglu = fusion.gate != nullptr && fusion.x_bias == nullptr &&
                        fusion.gate_bias == nullptr && fusion.x_scale == nullptr && fusion.gate_scale == nullptr &&
                        fusion.glu_op == GGML_GLU_OP_SWIGLU;
                    if (use_gate_only_swiglu) {
                        constexpr int c_nwarps = 4;
                        constexpr int c_rpw    = 1;
                        const dim3 block_nums((nrows_x + c_nwarps * c_rpw - 1) / (c_nwarps * c_rpw), nchannels_dst, nsamples_dst);
                        const dim3 block_dims(64, c_nwarps, 1);
                        const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
                        ggml_cuda_kernel_launch(mul_mat_vec_q_lowquant_wpr<type, c_ncols_dst, c_nwarps, c_rpw, true>, lp,
                            vx, vy, ids, fusion.gate, dst, ncols_x, nrows_x, nchannels_y_fd,
                            stride_row_x, stride_col_y, stride_col_dst, channel_ratio_fd,
                            stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                            stride_sample_x, stride_sample_y, stride_sample_dst, fusion.clamp_limit);
                        return;
                    }
                }
            }
#endif // defined(GGML_USE_HIP)

#ifdef Q8_LDS_PREFETCH_COMPILED
            // Experimental CDNA2 async weight-prefetch specialization (dense Q8_0 batch-1 GEMV).
            if constexpr (type == GGML_TYPE_Q8_0) {
                if (!has_ids && !has_fusion && GGML_CUDA_CC_IS_CDNA(cc) && warp_size == 64 && q8pf_mode() != 0) {
                    std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                            nsamples_dst, warp_size, table_id);
                    mul_mat_vec_q8_0_prefetch_launch(
                        vx, vy, dst, ncols_x, stride_row_x, stride_col_dst, channel_ratio_fd, stride_channel_x,
                        stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y,
                        stride_sample_dst, dims.first, dims.second, stream, q8pf_mode());
                    return;
                }
            }
#endif // Q8_LDS_PREFETCH_COMPILED

            bool use_small_k = should_use_small_k(c_ncols_dst);

            // akm-cdna2-q8-b1-four-row-cta: dense (ids==null) bs=1 Q8_0 GEMV on CDNA2 runs one
            // output row per CTA (rows_per_cuda_block=1), each CTA re-reading the full Q8_1
            // activation row (y ~1.06x of the weight bytes per row at ne00=5120) and paying the
            // launch/reduce fixed cost once per row. Force the small_k instantiation
            // (rows_per_cuda_block = rows_per_thread = 4), so 4 independent weight rows share one
            // y read and one CTA. Rows are independent and the per-row thread->kbx mapping,
            // accumulation order and cross-warp reduction order are untouched, so results are
            // bit-identical to rpb=1. The 4-row unrolled weight loads are unbounded, so require
            // nrows_x % 4 == 0 and keep rows_per_cuda_block=1 otherwise.
            // akm-cdna2-q8-b1-eight-warp-four-row: this forcing site is exactly the CDNA2 dense
            // Q8_0 small_k path, so it also raises the k-split to nwarps=8 (512-thread CTA) by
            // passing eight_warp_q8_cdna2 to calc_launch_params and mul_mat_vec_q_switch_fusion;
            // rows_per_thread stays 4 because calc_rows_per_block keeps rows_per_cuda_block at 4.
            // The gate is host-runtime (cc == CDNA2 && !has_ids && nrows_x % 4 == 0), so MUL_MAT_ID/
            // has_ids routes, shape-triggered small_k with nrows_x % 4 != 0, other GCN/CDNA
            // architectures and the non-small_k fallback all keep nwarps=4 and their geometry.
            bool q8_0_cdna2_four_row = false;
            if constexpr (type == GGML_TYPE_Q8_0) {
                if (cc == GGML_CUDA_CC_CDNA2 && !has_ids && nrows_x % 4 == 0) {
                    use_small_k = true;
                    q8_0_cdna2_four_row = true;
                }
            }

#ifdef GGML_USE_HIP
            if constexpr (type == GGML_TYPE_Q4_K) {
                if (ncols_x == 1536 && cc == GGML_CUDA_CC_CDNA2) {
                    constexpr bool fixed_small_k = true;
                    constexpr bool fixed_1536_cdna2 = true;
                    std::pair<dim3, dim3> dims = calc_launch_params<type>(
                        c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, fixed_small_k,
                        fixed_small_k && calc_nwarps(type, c_ncols_dst, table_id, fixed_1536_cdna2) >= 2,
                        fixed_1536_cdna2);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, fixed_small_k, 1536>(
                        vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                        stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                        stream);
                    return;
                }
            }
            if constexpr (type == GGML_TYPE_Q6_K) {
                if (!has_ids && ncols_x == 1536 && cc == GGML_CUDA_CC_CDNA2) {
                    constexpr bool fixed_small_k = false;
                    constexpr bool fixed_1536_cdna2 = true;
                    std::pair<dim3, dim3> dims = calc_launch_params<type>(
                        c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, fixed_small_k,
                        false, fixed_1536_cdna2);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, fixed_small_k, 1536>(
                        vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                        stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                        stream);
                    return;
                }
            }
#endif // GGML_USE_HIP

            if (use_small_k) {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                    nsamples_dst, warp_size, table_id, true,
                    type == GGML_TYPE_Q4_K && c_ncols_dst == 1 &&
                        calc_nwarps(type, c_ncols_dst, table_id) == 2 && cc == GGML_CUDA_CC_CDNA2,
                    false, q8_0_cdna2_four_row);
                if constexpr (type == GGML_TYPE_Q8_0) {
                    // akm-cdna2-q8-b1-eight-warp-four-row: the CDNA2 dense four-row cell takes the
                    // eight-warp small_k instantiation (the dims above already carry its nwarps=8
                    // geometry); every other small_k route below keeps the nwarps=4 geometry:
                    // MUL_MAT_ID/has_ids launches, shape-triggered small_k with nrows_x % 4 != 0,
                    // and other architectures.
                    if (q8_0_cdna2_four_row) {
                        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true, 0, true>(
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                            stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                            stream);
                        break;
                    }
                }
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            } else {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                        nsamples_dst, warp_size, table_id);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            const int nwarps = calc_nwarps(type, c_ncols_dst, table_id);
            const int rpb = calc_rows_per_block(type, c_ncols_dst, table_id, false, nwarps);
            if (rpb == 4 && nrows_x % rpb != 0) {
                if constexpr (type == GGML_TYPE_Q8_0) {
                    // akm-cdna2-q8-b4-y-stream-amortize: R=4 row tiling needs nrows_x % 4 == 0;
                    // launch the small_k instantiation (rows_per_cuda_block=2) instead, so a
                    // non-multiple row count never reads past the last row of x.
                    constexpr bool r2_fallback = true;
                    std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, r2_fallback);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, r2_fallback>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                         channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                         sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                         dims.first, dims.second, 0, ids_stride, stream);
                    break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GRAPHS)
// The q8_1 buffers of graph-cached MMVQ nodes are baked into the captured graph (the quantize node writes them, every
// reusing MMVQ node reads them), so they must stay allocated for as long as any graph instance of the context can be
// launched. They used to be held as ggml_cuda_pool_alloc's from the shared ctx.pool() until the next capture. With the
// legacy pool (no VMM: best-fit, whole-buffer, 256 slots, never shrinks) a batch-1 capture's ~250 small holds took
// every free pool buffer, including the large cuBLAS dequant buffers, so each later prefill cudaMalloc'd a fresh set
// and VRAM grew per decode/prefill cycle (KVU-16h). The legacy pool can also cudaFree a released buffer (slot overflow,
// OOM-retry clear_pool), which would leave a captured graph pointing at freed memory.
//
// The cache therefore carves its buffers out of a private per-context device arena: exact-size (256-byte aligned)
// slices of a few large chunks, rewound (not freed) at each new capture and released only when the context is
// destroyed. The arena never touches ctx.pool(), its footprint is bounded by the largest single capture's q8_1 demand
// (~2-3 MiB for a 27B dense model), and every address a graph instance was captured with stays allocated memory.
// Kernels, launch order and q8_1 contents are unchanged; only the buffer addresses differ.
struct mmvq_q8_1_graph_arena {
    static constexpr size_t ALIGN     = 256;
    static constexpr size_t MIN_CHUNK = 4u << 20; // 4 MiB

    struct chunk {
        char * ptr  = nullptr;
        size_t size = 0;
    };

    int                device = -1;
    std::vector<chunk> chunks;
    size_t             ichunk = 0; // chunk the bump pointer is in
    size_t             offset = 0; // bump pointer within chunks[ichunk]

    // Start handing out slices from the beginning again. Called when a new capture starts: the previous capture's
    // graph instances keep these addresses, but every graph re-quantizes into its slice before reading it and all
    // cached work runs on stream 0, so stream order serializes any two graphs sharing a slice.
    void rewind() {
        ichunk = 0;
        offset = 0;
    }

    void * alloc(const size_t size_req) {
        const size_t size = GGML_PAD(size_req, ALIGN);
        while (ichunk < chunks.size()) {
            const chunk & c = chunks[ichunk];
            if (offset + size <= c.size) {
                void * ptr = c.ptr + offset;
                offset += size;
                return ptr;
            }
            ++ichunk;
            offset = 0;
        }
        chunk c;
        c.size = std::max(size, MIN_CHUNK);
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMalloc((void **) &c.ptr, c.size));
        chunks.push_back(c);
        ichunk = chunks.size() - 1;
        offset = size;
        return c.ptr;
    }

    void release() {
        if (!chunks.empty()) {
            ggml_cuda_set_device(device);
            for (const chunk & c : chunks) {
                CUDA_CHECK(cudaFree(c.ptr));
            }
        }
        chunks.clear();
        rewind();
    }
};

struct mmvq_q8_1_graph_cache_entry {
    const ggml_tensor * src1 = nullptr;
    ggml_type type = GGML_TYPE_COUNT;
    int ds_mode = 1; // 0 = Q8_0 d-only, 1 = float sum, 2 = q4k_isum int16
    bool contiguous = false;
    int64_t total_rows = 0;
    int64_t ne[GGML_MAX_DIMS] = {};
    size_t nb[GGML_MAX_DIMS] = {};
    int64_t ne10_padded = 0;
    size_t q8_1_size = 0;
    void * q8_1 = nullptr; // slice of the owning cache's arena
};

struct mmvq_q8_1_graph_cache {
    ggml_backend_cuda_context * ctx = nullptr;
    unsigned long long capture_id = 0;
    std::vector<mmvq_q8_1_graph_cache_entry> entries;
    mmvq_q8_1_graph_arena arena; // outlives clear(): freed only by ggml_cuda_mmvq_q8_1_graph_cache_clear

    // Forget the entries of the previous capture and rewind the arena. Frees no device memory.
    void clear() {
        entries.clear();
        arena.rewind();
        ctx = nullptr;
        capture_id = 0;
    }
};

struct mmvq_q8_1_graph_cache_registry {
    std::mutex mutex;
    std::unordered_map<ggml_backend_cuda_context *, std::unique_ptr<mmvq_q8_1_graph_cache>> caches;
};

static mmvq_q8_1_graph_cache_registry q8_1_graph_cache_registry;

// Called from ~ggml_backend_cuda_context: drops the context's cache and frees its arena.
void ggml_cuda_mmvq_q8_1_graph_cache_clear(ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(q8_1_graph_cache_registry.mutex);
    const auto it = q8_1_graph_cache_registry.caches.find(ctx);
    if (it != q8_1_graph_cache_registry.caches.end()) {
        it->second->clear();
        it->second->arena.release();
        q8_1_graph_cache_registry.caches.erase(it);
    }
}

// AK-GAP2-Q81-REUSE (gap census 2, A3B-MTP quantize_q8_1 9.1% of decode wall): the capture-scoped q8_1 src1 cache
// above only served ne11 == 1. MTP/DFlash verify batches (ne11 2..8) re-quantized the same src1 for every sibling
// MUL_MAT (q/k/v, gate/up when not gate-fused, ...). GGML_HIP_Q8_1_REUSE_BATCH=1 extends it to ne11 <= MMVQ_MAX_BATCH_SIZE.
// Default off. Same quantized bytes are reused, so the knob is bitwise output-neutral.
static bool mmvq_q8_1_reuse_batch_enabled() {
    static const bool on = [] {
        const char * v = getenv("GGML_HIP_Q8_1_REUSE_BATCH");
        return v == nullptr || atoi(v) != 0; // C18: default ON (=0 disables)
    }();
    return on;
}

static bool mmvq_q8_1_reuse_moe_enabled() {
    static const bool on = [] {
        const char * v = getenv("GGML_HIP_Q8_1_REUSE_MOE");
        return v == nullptr || atoi(v) != 0; // default ON (=0 disables for A/B)
    }();
    return on;
}

static bool mmvq_q8_1_producer_fuse_enabled() {
    static const bool on = [] {
        const char * v = getenv("GGML_HIP_Q8_1_PRODUCER_FUSE");
        return v == nullptr || atoi(v) != 0; // WAVE 24C: default ON (=0 disables for A/B)
    }();
    return on;
}

static const ggml_tensor * mmvq_q8_1_canonical_src1(const ggml_tensor * src1) {
    const ggml_tensor * cur = src1;
    while (cur->view_src != nullptr &&
           cur->view_offs == 0 &&
           ggml_is_contiguous(cur) &&
           ggml_is_contiguous(cur->view_src) &&
           cur->type == cur->view_src->type &&
           cur->ne[0] == cur->view_src->ne[0] &&
           ggml_nelements(cur) == ggml_nelements(cur->view_src)) {
        cur = cur->view_src;
    }
    return cur;
}

static bool mmvq_q8_1_graph_cache_matches(
        const mmvq_q8_1_graph_cache_entry & entry, const ggml_tensor * cache_src1,
        const ggml_tensor * src1, const bool is_cont, const int64_t total_rows,
        const int64_t ne10_padded, const size_t q8_1_size, const int ds_mode) {
    const bool ds_ok = (entry.ds_mode == ds_mode) ||
                       (ds_mode == 0 && (entry.ds_mode == 1 || entry.ds_mode == 2));
    if (entry.src1 != cache_src1 || entry.type != src1->type || !ds_ok ||
        entry.ne10_padded != ne10_padded || entry.q8_1_size != q8_1_size ||
        entry.total_rows != total_rows || entry.ne[0] != src1->ne[0]) {
        return false;
    }
    if (is_cont && entry.contiguous) {
        return true;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (entry.ne[i] != src1->ne[i] || entry.nb[i] != src1->nb[i]) {
            return false;
        }
    }
    return true;
}
#endif

void * ggml_cuda_mmvq_q8_1_graph_cache_alloc(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * tensor,
        int ds_mode,
        int64_t * out_ne10_padded) {
#if defined(GGML_USE_HIP) && defined(GGML_HIP_GRAPHS)
    if (!mmvq_q8_1_producer_fuse_enabled() || ctx.curr_stream_no != 0 || tensor == nullptr) {
        return nullptr;
    }
    if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor) ||
        tensor->ne[3] != 1 || tensor->ne[0] <= 0 || (tensor->ne[0] % QK8_1) != 0) {
        return nullptr;
    }
    const int64_t total_rows = tensor->ne[1] * tensor->ne[2];
    const int64_t max_rows   = ggml_cuda_mmid_compact_wpr_enabled() ? MMID_COMPACT_MAX_TOKENS : MMVQ_MOE_SPLIT16_MAX_BATCH;
    if (total_rows <= 0 || total_rows > max_rows) {
        return nullptr;
    }
    hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
    unsigned long long capture_id = 0;
    CUDA_CHECK(hipStreamGetCaptureInfo_v2(
        ctx.stream(), &capture_status, &capture_id, nullptr, nullptr, nullptr));
    if (capture_status != hipStreamCaptureStatusActive) {
        return nullptr;
    }

    const int64_t ne10_padded = GGML_PAD(tensor->ne[0], MATRIX_ROW_PADDING);
    const size_t  q8_1_size   = (size_t) total_rows * (size_t) ne10_padded * sizeof(block_q8_1) / QK8_1;
    const ggml_tensor * cache_src1 = mmvq_q8_1_reuse_moe_enabled() ? mmvq_q8_1_canonical_src1(tensor) : tensor;

    std::lock_guard<std::mutex> lock(q8_1_graph_cache_registry.mutex);
    std::unique_ptr<mmvq_q8_1_graph_cache> & cache_ptr = q8_1_graph_cache_registry.caches[&ctx];
    if (cache_ptr == nullptr) {
        cache_ptr = std::make_unique<mmvq_q8_1_graph_cache>();
    }
    mmvq_q8_1_graph_cache & cache = *cache_ptr;
    if (cache.ctx != &ctx || cache.capture_id != capture_id) {
        cache.clear();
        cache.ctx = &ctx;
        cache.capture_id = capture_id;
        cache.arena.device = ctx.device;
    }
    for (const mmvq_q8_1_graph_cache_entry & entry : cache.entries) {
        if (mmvq_q8_1_graph_cache_matches(entry, cache_src1, tensor, /*is_cont=*/true, total_rows, ne10_padded, q8_1_size, ds_mode)) {
            return nullptr; // already cached
        }
    }

    cache.entries.emplace_back();
    mmvq_q8_1_graph_cache_entry & entry = cache.entries.back();
    entry.src1        = cache_src1;
    entry.type        = tensor->type;
    entry.ds_mode     = ds_mode;
    entry.contiguous  = true;
    entry.total_rows  = total_rows;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        entry.ne[i] = tensor->ne[i];
        entry.nb[i] = tensor->nb[i];
    }
    entry.ne10_padded = ne10_padded;
    entry.q8_1_size   = q8_1_size;
    entry.q8_1        = cache.arena.alloc(mmid_adaptive::storage(q8_1_size));
    if (out_ne10_padded != nullptr) {
        *out_ne10_padded = ne10_padded;
    }
    return entry.q8_1;
#else
    GGML_UNUSED_VARS(ctx, tensor, ds_mode, out_ne10_padded);
    return nullptr;
#endif
}

// Wave 41 Q38FN routed MoE (GGML_HIP_Q38FN_W41, default 2, 0 = off). See q38fn-moe-w41.cuh.
bool ggml_cuda_q38fn_w41_eligible(
    const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids, const ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion, int cc);
bool ggml_cuda_q38fn_w41_try(
    ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids,
    ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE ||
        (ggml_cuda_mmvq_moe_split16_enabled() && ne12 <= MMVQ_MOE_SPLIT16_MAX_BATCH) ||
        (ggml_cuda_mmid_compact_wpr_enabled() && ne12 <= MMID_COMPACT_MAX_TOKENS) ||
        ggml_cuda_q4_moe_w40_eligible(src0, src1, ids, dst, fusion, ggml_cuda_info().devices[ctx.device].cc) ||
        ggml_cuda_q38fn_w41_eligible(src0, src1, ids, dst, fusion, ggml_cuda_info().devices[ctx.device].cc));

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
#if defined(GGML_USE_HIP)
        const int dev_fuse = ggml_cuda_get_device();
        GGML_ASSERT( !ids || dst->ne[2] == 1 ||
            ggml_cuda_q4_moe_w40_eligible(src0, src1, ids, dst, fusion, ggml_cuda_info().devices[dev_fuse].cc) ||
            ggml_cuda_q38fn_w41_eligible(src0, src1, ids, dst, fusion, ggml_cuda_info().devices[dev_fuse].cc) ||
            ggml_cuda_q4_moe_w39_eligible(src0, src1, ids, dst, fusion, ggml_cuda_info().devices[dev_fuse].cc) ||
            ggml_cuda_q8_moe_pair_fusion_eligible(src0, src1, ids, fusion) ||
            ggml_cuda_mmid_compact_wpr_fusion_applies(
                src0, src1, dst, fusion,
                ggml_cuda_info().devices[dev_fuse].cc,
                ggml_cuda_info().devices[dev_fuse].warp_size));
#else
        GGML_ASSERT( !ids || dst->ne[2] == 1);
#endif
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        // only mul_mat_vec_q and mul_mat_vec_q_lowquant_wpr at ncols_dst == 1 implement the clamps
        GGML_ASSERT(fusion->clamp_limit == 0.0f || (fusion->clamp_limit > 0.0f && fusion->gate &&
            fusion->glu_op == GGML_GLU_OP_SWIGLU && (!ids || dst->ne[2] == 1)));
        fusion_local.clamp_limit = fusion->clamp_limit;
    }

    // If src0 (or fused gate) is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }
    if (fusion && fusion->gate &&
        ggml_backend_buffer_get_usage(fusion->gate->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(fusion->gate);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(fusion->gate->buffer, const_cast<ggml_tensor *>(fusion->gate));
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(fusion->gate));
            GGML_ASSERT(!fusion->gate->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) fusion->gate->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

#if defined(GGML_USE_HIP)
    if (ids && (ggml_cuda_q4_moe_w40_try(ctx, src0, src1, ids, dst, fusion) ||
            ggml_cuda_q38fn_w41_try(ctx, src0, src1, ids, dst, fusion))) {
        return;
    }
    const size_t w39_bytes = size_t(ne11 * ne12 * GGML_PAD(ne10, MATRIX_ROW_PADDING)) * sizeof(block_q8_1) / QK8_1;
    if (ctx.curr_stream_no == 0 && !ctx.w39_q8_buffers.empty() && w39_bytes <= ctx.w39_q8_bytes &&
            (dst->ne[2] == 1 || ctx.mmid_compact_buf) &&
            ggml_cuda_q4_moe_w39_eligible(src0, src1, ids, dst, fusion, ggml_cuda_info().devices[ctx.device].cc)) {
        void * y = ctx.w39_q8_buffers.back();
        const int padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
        quantize_row_q8_1_cuda(src1_d, nullptr, y, src0->type, ne10,
            nb11 / sizeof(float), nb12 / sizeof(float), nb13 / sizeof(float), padded, ne11, ne12, ne13, stream);
        if (w39_try(ctx, src0, src1, ids, dst, fusion, y, padded / QK8_1)) { return; }
    }
#endif

    // Q8-BW-ROOFLINE-M1: fused-quantize full-coalesced M=1 Q8_0 GEMV (+ optional SwiGLU) on CDNA2.
    // Bypasses quantize_q8_1_1d launch + unaligned MMVQ path; GGML_HIP_Q8_M1_OPT=0 reverts cleanly below.
    if (ggml_cuda_q8_m1_opt_try(ctx, src0, src1, ids, dst, fusion)) {
        return;
    }
    // MMID-Q8-PAIR: persistent wave64 Q8_0 MoE MUL_MAT_ID (+ fused gate+up+SwiGLU) for n_tokens <= 16 ONLY.
    if (ggml_cuda_q8_moe_pair_try(ctx, src0, src1, ids, dst, fusion)) {
        return;
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t src1_q8_1_size = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;
    ggml_cuda_pool_alloc<char> src1_q8_1_alloc(ctx.pool());
    void * src1_q8_1 = nullptr;

    bool reuse_src1_q8_1 = false;
#if defined(GGML_USE_HIP) && defined(GGML_HIP_GRAPHS)
    const int64_t total_rows = ne11 * ne12;
    const int64_t moe_reuse_max = ggml_cuda_mmid_compact_wpr_enabled() ? MMID_COMPACT_MAX_TOKENS : MMVQ_MOE_SPLIT16_MAX_BATCH;
    const bool moe_reuse_ok = ids == nullptr || (mmvq_q8_1_reuse_moe_enabled() && total_rows <= moe_reuse_max);
    const bool dense_rows_ok = (ids != nullptr) ||
        (ne12 == 1 && (ne11 == 1 || (mmvq_q8_1_reuse_batch_enabled() && ne11 <= MMVQ_MAX_BATCH_SIZE)));
    const bool cache_eligible = ctx.curr_stream_no == 0 && moe_reuse_ok && dense_rows_ok &&
        (src0->type == GGML_TYPE_Q2_0 ||
         src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K ||
         src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_MXFP4 ||
         src0->type == GGML_TYPE_NVFP4 ||
         src0->type == GGML_TYPE_IQ1_S || src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS ||
         src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ3_XXS || src0->type == GGML_TYPE_IQ3_S ||
         src0->type == GGML_TYPE_IQ4_NL || src0->type == GGML_TYPE_IQ4_XS) &&
        ne13 == 1;
    const int ds_mode = (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0 ||
                         src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K ||
                         src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_NVFP4 ||
                         src0->type == GGML_TYPE_IQ4_NL ||
                         src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_IQ3_S ||
                         src0->type == GGML_TYPE_IQ3_XXS || src0->type == GGML_TYPE_IQ2_S ||
                         src0->type == GGML_TYPE_IQ2_XS || src0->type == GGML_TYPE_IQ2_XXS) ? 0
                      : (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q2_0 ? 2 : 1);
    const bool is_cont = ggml_is_contiguous(src1);
    const ggml_tensor * cache_src1 = mmvq_q8_1_reuse_moe_enabled() ? mmvq_q8_1_canonical_src1(src1) : src1;
    hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
    unsigned long long capture_id = 0;
    if (cache_eligible) {
        CUDA_CHECK(hipStreamGetCaptureInfo_v2(
            stream, &capture_status, &capture_id, nullptr, nullptr, nullptr));
    }
    const bool capture_active = capture_status == hipStreamCaptureStatusActive;
    if (cache_eligible && capture_active) {
        std::lock_guard<std::mutex> lock(q8_1_graph_cache_registry.mutex);
        std::unique_ptr<mmvq_q8_1_graph_cache> & cache_ptr = q8_1_graph_cache_registry.caches[&ctx];
        if (cache_ptr == nullptr) {
            cache_ptr = std::make_unique<mmvq_q8_1_graph_cache>();
        }
        mmvq_q8_1_graph_cache & cache = *cache_ptr;
        if (cache.ctx != &ctx || cache.capture_id != capture_id) {
            cache.clear();
            cache.ctx = &ctx;
            cache.capture_id = capture_id;
            cache.arena.device = ctx.device;
        }

        for (const mmvq_q8_1_graph_cache_entry & entry : cache.entries) {
            if (mmvq_q8_1_graph_cache_matches(entry, cache_src1, src1, is_cont, total_rows, ne10_padded, src1_q8_1_size, ds_mode)) {
                src1_q8_1 = entry.q8_1;
                reuse_src1_q8_1 = true;
                if (ids != nullptr) {
                    static std::atomic<int64_t> n_moe_hits{0};
                    if (n_moe_hits.fetch_add(1) == 0) {
                        fprintf(stderr, "mmvq_q8_1_reuse_moe: GGML_HIP_Q8_1_REUSE_MOE reused q8_1 src1 for MUL_MAT_ID (ne11=%d ne12=%d ds_mode=%d)\n",
                                (int) ne11, (int) ne12, ds_mode);
                        GGML_LOG_INFO("mmvq_q8_1_reuse_moe: GGML_HIP_Q8_1_REUSE_MOE reused q8_1 src1 for MUL_MAT_ID (ne11=%d ne12=%d ds_mode=%d)\n",
                                (int) ne11, (int) ne12, ds_mode);
                    }
                } else if (ne11 > 1) {
                    // AK-GAP2-Q81-REUSE witness (gate packets grep it; also the build's strings content marker)
                    static std::atomic<int64_t> n_batch_hits{0};
                    if (n_batch_hits.fetch_add(1) == 0) {
                        GGML_LOG_INFO("mmvq_q8_1_reuse_batch: GGML_HIP_Q8_1_REUSE_BATCH reused a batched q8_1 src1 (ne11=%d)\n", (int) ne11);
                    }
                }
                break;
            }
        }

        if (!reuse_src1_q8_1) {
            cache.entries.emplace_back();
            mmvq_q8_1_graph_cache_entry & entry = cache.entries.back();
            entry.src1 = cache_src1;
            entry.type = src1->type;
            entry.ds_mode = ds_mode;
            entry.contiguous = is_cont;
            entry.total_rows = total_rows;
            for (int i = 0; i < GGML_MAX_DIMS; ++i) {
                entry.ne[i] = src1->ne[i];
                entry.nb[i] = src1->nb[i];
            }
            entry.ne10_padded = ne10_padded;
            entry.q8_1_size = src1_q8_1_size;
            entry.q8_1 = cache.arena.alloc(mmid_adaptive::storage(src1_q8_1_size));
            src1_q8_1 = entry.q8_1;
        }
    }
#endif

    size_t storage_size = src1_q8_1_size;
#if defined(GGML_USE_HIP)
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const bool adaptive = ids && !fusion && mmid_adaptive::enabled() &&
        dev.cc == GGML_CUDA_CC_CDNA2 && dev.warp_size == 64 &&
        ne03 == 1 && ne13 == 1 && ne3 == 1 && ne02 > 0 && ne02 <= mmid_adaptive::max_experts &&
        ne2 >= 1 && ne2 <= 16 && ids->ne[0] == ne1 && ids->ne[1] == ne2 &&
        ids->nb[1] % sizeof(int32_t) == 0 && ne1 > 0 && ne1 <= ne02;
    if (adaptive) {
        storage_size = mmid_adaptive::storage(src1_q8_1_size);
    }
#endif
    if (src1_q8_1 == nullptr) {
        src1_q8_1 = src1_q8_1_alloc.alloc(storage_size);
    }

    if (!reuse_src1_q8_1) {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        // type_src0 only selects the ds encoding: vec_dot_q2_0_q8_1 reads the same exact int16 sum as Q4_K (ds_mode 2).
        const ggml_type type_ds = src0->type == GGML_TYPE_Q2_0 ? GGML_TYPE_Q4_K : src0->type;
        quantize_row_q8_1_cuda(src1_d, nullptr, src1_q8_1, type_ds, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

#if defined(GGML_USE_HIP)
    if (ids != nullptr) {
        if (fusion == nullptr) {
            uint32_t * distinct = adaptive ?
                reinterpret_cast<uint32_t *>(static_cast<char *>(src1_q8_1) + src1_q8_1_size) : nullptr;
            if (ggml_cuda_try_mul_mat_vec_q_moe_compact_wpr(
                    ctx, src0, src1_q8_1, ids, dst_d, distinct,
                    ne00, ne01, ne02, ne03, ncols_dst, nchannels_y, nchannels_dst,
                    s01, stride_col_y, stride_col_dst, s02, stride_channel_y, stride_channel_dst,
                    ids_stride, ne13, ne3, stream)) {
                ggml_cuda_zero_negative_mmid_rows(ids, dst, stream);
                return;
            }
            if (mmid_adaptive::try_launch(src0, src1_q8_1, ids, dst_d, distinct, nchannels_y, stride_channel_y,
                                          stride_channel_dst, stride_col_dst, nullptr, nullptr, 0, stream)) {
                return;
            }
        } else if (ggml_cuda_try_mul_mat_vec_q_moe_compact_wpr_fused(
                ctx, src0, src1, src1_q8_1, ids, dst, dst_d, fusion, fusion_local,
                ne00, ne01, ne02, ne03, ncols_dst, nchannels_y, nchannels_dst,
                s01, stride_col_y, stride_col_dst, s02, stride_channel_y, stride_channel_dst,
                ids_stride, ne13, ne3, stream)) {
            ggml_cuda_zero_negative_mmid_rows(ids, dst, stream);
            return;
        }
    }
#endif

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
