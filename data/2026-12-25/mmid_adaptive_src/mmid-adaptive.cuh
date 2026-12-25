// Included by mmvq.cu after the CDNA2 dot products, inside GGML_USE_HIP.
namespace mmid_adaptive {
constexpr int wave = 64;
constexpr int threshold = 19; // Experimental crossover, inclusive on the prefetch side.
constexpr int max_experts = 1024;
constexpr int stages = 2;
constexpr int tile = 64; // Q8_1 blocks. A whole number of K iterations for every specialization.
constexpr int lds_bytes = stages * tile * sizeof(block_q8_1);
static_assert(lds_bytes <= 64 * 1024 && max_experts / 32 <= wave, "gfx90a LDS or bitmap limit");

static bool enabled() {
    static const bool on = [] {
        const char * v = getenv("GGML_HIP_MMID_ADAPTIVE");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// Reserve a word in the same graph-lifetime slice as Y, including producer/cache hits.
// A replay always rewrites it on the consuming stream before any CTA reads it.
static size_t storage(size_t bytes) {
    return bytes + (enabled() ? sizeof(uint32_t) : 0);
}

static __global__ void count_experts(const int32_t * ids, int slots, int tokens, size_t stride,
                                     uint32_t experts, uint32_t * result) {
    __shared__ uint32_t seen[max_experts / 32];
    const int lane = threadIdx.x;
    if (lane < max_experts / 32) {
        seen[lane] = 0;
    }
    __syncthreads();
    for (int i = lane; i < slots * tokens; i += wave) {
        const uint32_t id = ids[(i / slots) * stride + i % slots];
        if (id < experts) { // Also excludes negative sentinel IDs.
            atomicOr(&seen[id >> 5], 1u << (id & 31));
        }
    }
    __syncthreads();
    int n = lane < max_experts / 32 ? __popc(seen[lane]) : 0;
    for (int step = wave / 2; step; step /= 2) {
        n += __shfl_down(n, step, wave);
    }
    if (lane == 0) {
        *result = n;
    }
}

struct args {
    const void * x;
    const block_q8_1 * y;
    const int32_t * ids;
    const mmid_compact_pair * pairs;
    const uint32_t * n_pairs;
    float * dst;
    uint32_t * distinct;
    int k, rows, experts, y_channels;
    size_t ids_stride, x_row, x_expert, y_channel, dst_channel, dst_token;
    int tail;
};

#if defined(__gfx90a__)
template<ggml_type type>
static __device__ __forceinline__ float dot(const void * x, const block_q8_1 * y, int block, int qs) {
    if constexpr (ggml_cuda_type_traits<type>::qk == 32) {
        return mmvq_call_vdr4_cdna2<type>(x, y, block);
    } else {
        return get_vec_dot_q_cuda(type)(x, y, block, qs);
    }
}

// One wave (or half-wave for packed VDR4) owns the complete reduction of a row.
// Keep the original lane-to-K mapping and add the packed remainder after reduction.
template<ggml_type type, int width, int rows_per_wave, bool prefetch>
static __device__ __forceinline__ void project(const args & a, int expert, const block_q8_1 * y,
                                               float * out, block_q8_1 * buffers) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int vdr = qk == 32 ? 4 : get_vdr_mmvq(type);
    constexpr int lanes = ggml_cuda_type_traits<type>::qi / vdr;
    constexpr int step = width / lanes;
    constexpr int ratio = qk / QK8_1;
    constexpr int chunk = tile / ratio;
    static_assert(chunk % step == 0 && width % lanes == 0, "K tile must preserve lane order");
    constexpr int nacc = rows_per_wave * (prefetch ? 2 : 1);
    const int lane = threadIdx.x % width;
    const int w = threadIdx.y;
    const int workers = blockDim.y / (prefetch ? 2 : 1);
    const int row0 = blockIdx.x * blockDim.y * rows_per_wave * (wave / width)
                   + w * (wave / width) + threadIdx.x / width;
    const int row_step = workers * (wave / width);
    const int qs = (lane % lanes) * vdr;
    const int full = a.k / qk - a.tail;
    float sums[nacc] = {};
    // The prologue fills bank 0. Producer waves then fill the other bank
    // concurrently with the current dot products. Even partial CTAs reach every barrier.
    for (int base = prefetch ? -chunk : 0; base < full; base += chunk) {
        if (prefetch && w >= workers) {
            const int next = base + chunk;
            if (next < full) {
                block_q8_1 * bank = buffers + ((next / chunk) & 1) * tile;
                // Stripe contiguous words across all producers (36 B per Q8_1 block).
                constexpr int words = sizeof(block_q8_1) / sizeof(uint32_t);
                static_assert(sizeof(block_q8_1) == 36 && alignof(block_q8_1) >= alignof(uint32_t));
                const int n = (full - next < chunk ? full - next : chunk) * ratio * words;
                for (int i = (w - workers) * wave + threadIdx.x; i < n; i += workers * wave) {
                    __builtin_memcpy(reinterpret_cast<char *>(bank) + i * sizeof(uint32_t),
                                     reinterpret_cast<const char *>(y + next * ratio) + i * sizeof(uint32_t),
                                     sizeof(uint32_t));
                }
            }
        } else if (base >= 0) {
            const block_q8_1 * src = prefetch ? buffers + ((base / chunk) & 1) * tile : y + base * ratio;
            for (int b = lane / lanes; b < chunk && base + b < full; b += step) {
#pragma unroll
                for (int r = 0; r < nacc; ++r) {
                    const int row = row0 + r * row_step;
                    if (row < a.rows) {
                        sums[r] += dot<type>(a.x, src + b * ratio, expert * a.x_expert + row * a.x_row + base + b, qs);
                    }
                }
            }
        }
        if constexpr (prefetch) {
            __syncthreads();
        }
    }
    if (w < workers) {
#pragma unroll
        for (int r = 0; r < nacc; ++r) {
            const int row = row0 + r * row_step;
            float sum = width == wave ? warp_reduce_sum<64, true>(sums[r]) : warp_reduce_sum<32>(sums[r]);
            if (a.tail) {
                constexpr int tail_lanes = qk == 32 ? 4 : lanes;
                const int b = full + (lane % tail_lanes) / lanes;
                float t = row < a.rows && lane < tail_lanes ?
                    dot<type>(a.x, y + b * ratio, expert * a.x_expert + row * a.x_row + b, qs) : 0.0f;
                sum += warp_reduce_sum<tail_lanes>(t);
            }
            if (lane == 0 && row < a.rows) {
                out[row] = sum;
            }
        }
    }
}
#endif

template<ggml_type type, int width, int rows_per_wave>
__launch_bounds__(512, 1)
static __global__ void mul_mat_id(args a) {
#if defined(__gfx90a__)
    __shared__ block_q8_1 buffers[stages * tile];
    if (a.pairs && blockIdx.y >= *a.n_pairs) {
        return;
    }
    const int expert = a.pairs ? a.pairs[blockIdx.y].expert_id : a.ids[blockIdx.z * a.ids_stride + blockIdx.y];
    const int count = a.pairs ? a.pairs[blockIdx.y].count : 1;
    const bool few = *a.distinct <= threshold;
    for (int g = 0; g < count; ++g) {
        const uint32_t entry = a.pairs ? a.pairs[blockIdx.y].entries[g] : 0;
        const int slot = a.pairs ? mmid_compact_entry_slot(entry) : blockIdx.y;
        const int token = a.pairs ? mmid_compact_entry_token(entry) : blockIdx.z;
        float * out = a.dst + token * a.dst_token + slot * a.dst_channel;
        if (expert < 0 || expert >= a.experts) {
            constexpr int per_wave = rows_per_wave * (wave / width);
            const int row = (blockIdx.x * blockDim.y + threadIdx.y) * per_wave + threadIdx.x;
            if (threadIdx.x < per_wave && row < a.rows) {
                out[row] = 0.0f;
            }
            continue;
        }
        const block_q8_1 * y = a.y + (token * a.y_channels + slot % a.y_channels) * a.y_channel;
        if (few) {
            project<type, width, rows_per_wave, true>(a, expert, y, out, buffers);
        } else {
            project<type, width, rows_per_wave, false>(a, expert, y, out, buffers);
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// Mirror the eligible WPR launch shapes. No launch parameter depends on an ID value.
template<ggml_type type>
static bool launch(args a, int tokens, int slots, int max_pairs, cudaStream_t stream) {
    constexpr bool vdr4 = ggml_cuda_type_traits<type>::qk == 32;
    constexpr bool big_lut = type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ2_S;
    constexpr int bpi = vdr4 ? 32 : 64 * get_vdr_mmvq(type) / ggml_cuda_type_traits<type>::qi;
    const int blocks = a.k / ggml_cuda_type_traits<type>::qk;
    const int rem = blocks % bpi;
    const bool packed_tail = blocks > bpi && rem == (vdr4 ? 4 : 1);
    const bool compact = a.pairs != nullptr;
    const bool packed = ggml_cuda_moe_packed_wpr_enabled() && a.k >= (vdr4 ? 1024 : 2048) &&
                        (packed_tail || (tokens > 1 && rem == 0));
    if (!compact && (a.k < 1024 || a.rows % 2 || !ggml_cuda_lowquant_rpb4_enabled() ||
                     (tokens > 1 && !packed))) {
        return false;
    }
    a.tail = (compact || packed) && packed_tail ? rem : 0;
    const bool half_wave = vdr4 && (compact || packed);
    const bool eight_rows = !vdr4 && (compact || (packed && tokens == 1 && big_lut &&
                                                  mmvq_wpr_moe_m1_r8_enabled() && a.rows >= 1024));
    const int waves = compact ? (vdr4 ? 4 : 8) :
                      packed ? (vdr4 || (tokens == 1 && !big_lut) ? 4 : 8) :
                      big_lut || int64_t(a.rows) * slots >= 3328 ? 4 : 2;
    const int rows = waves * (eight_rows ? 8 : half_wave ? 4 : 2);
    const dim3 grid((a.rows + rows - 1) / rows, compact ? max_pairs : slots, compact ? 1 : tokens);
    const dim3 block(wave, waves);
    count_experts<<<1, wave, 0, stream>>>(a.ids, slots, tokens, a.ids_stride, a.experts, a.distinct);
    CUDA_CHECK(cudaGetLastError());
    if constexpr (vdr4) {
        if (half_wave) {
            mul_mat_id<type, 32, 2><<<grid, block, 0, stream>>>(a);
        } else {
            mul_mat_id<type, 64, 2><<<grid, block, 0, stream>>>(a);
        }
    } else if (eight_rows) {
        mul_mat_id<type, 64, 8><<<grid, block, 0, stream>>>(a);
    } else {
        mul_mat_id<type, 64, 2><<<grid, block, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic<unsigned> seen{0};
    const unsigned bit = 1u << waves;
    if (!(seen.fetch_or(bit) & bit)) {
        // Configuration receipt only. Reading the replay's count here would break capture.
        GGML_LOG_INFO("MMID_ADAPTIVE {\"schema\":\"mmid_adaptive.v1\",\"arch\":\"gfx90a\","
                      "\"type\":\"%s\",\"threshold\":%d,\"wave_size\":%d,\"prefetch_waves\":%d,"
                      "\"direct_waves\":%d,\"stages\":%d,\"lds_bytes\":%d}\n",
                      ggml_type_name(type), threshold, wave, waves / 2, waves, stages, lds_bytes);
    }
    return true;
}

static bool try_launch(const ggml_tensor * x, const void * y, const ggml_tensor * ids, float * dst,
                       uint32_t * distinct, int channels, size_t y_channel, size_t dst_channel, size_t dst_token,
                       const mmid_compact_pair * pairs, const uint32_t * n_pairs, int max_pairs, cudaStream_t stream) {
    if (!distinct) {
        return false;
    }
    const size_t size = ggml_type_size(x->type);
    args a{x->data, (const block_q8_1 *) y, (const int32_t *) ids->data, pairs, n_pairs, dst, distinct,
           int(x->ne[0]), int(x->ne[1]), int(x->ne[2]), channels, ids->nb[1] / sizeof(int32_t),
           x->nb[1] / size, x->nb[2] / size, y_channel, dst_channel, dst_token, 0};
    switch (x->type) {
#define MMID_CASE(T) case T: return launch<T>(a, ids->ne[1], ids->ne[0], max_pairs, stream)
        MMID_CASE(GGML_TYPE_Q4_0);
        MMID_CASE(GGML_TYPE_IQ4_NL);
        MMID_CASE(GGML_TYPE_MXFP4);
        MMID_CASE(GGML_TYPE_Q4_K);
        MMID_CASE(GGML_TYPE_Q5_K);
        MMID_CASE(GGML_TYPE_IQ4_XS);
        MMID_CASE(GGML_TYPE_IQ3_S);
        MMID_CASE(GGML_TYPE_IQ3_XXS);
        MMID_CASE(GGML_TYPE_IQ2_XXS);
        MMID_CASE(GGML_TYPE_IQ2_XS);
        MMID_CASE(GGML_TYPE_IQ2_S);
        MMID_CASE(GGML_TYPE_IQ1_S);
#undef MMID_CASE
        default: return false;
    }
}
} // namespace mmid_adaptive
