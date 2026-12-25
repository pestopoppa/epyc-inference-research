#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>

// DF2-SLOTMIX-CAPTURE-CONTRACT-1: 64-channel tile post-residual signed SlotMix on MI210 gfx90a.
// Logical weight layout W[dest_slot, src_slot, d] -> flat [B_max][B_max][D] (signed FP32, NO clamp/softmax).
// Supports variable-length mixed np=4 sequences via seq_offsets[s], seq_lens[s] (zero-pad partial blocks, strict isolation).
// Tile: 64 channels x B_max<=16 -> LDS input tile = 16 * 64 * 4B = 4 KiB (<= 64 KiB LDS budget!).
template <int B_MAX>
__global__ void k_slotmix_signed_64ch(
        const float * __restrict__ X,           // [total_tokens, D]
        const float * __restrict__ W,           // [B_MAX, B_MAX, D]
        float       * __restrict__ Y,           // [total_tokens, D]
        const int   * __restrict__ seq_offsets, // [n_seqs]
        const int   * __restrict__ seq_lens,    // [n_seqs]
        int D) {
    const int seq = blockIdx.y;
    const int d0  = blockIdx.x * 64;
    const int tid = threadIdx.x; // 0..63 -> 1 wave64, 1 channel per lane
    const int d   = d0 + tid;
    const int off = seq_offsets[seq];
    const int len = seq_lens[seq]; // 1..B_MAX (partial-block zero-pad if len < B_MAX)

    __shared__ float smem_x[B_MAX][64]; // 4 KiB for B_MAX=16!

    if (d < D) {
        for (int s = 0; s < len; ++s) {
            smem_x[s][tid] = X[(size_t)(off + s) * D + d];
        }
        // Explicitly zero-pad missing partial slots (no renormalization!)
        for (int s = len; s < B_MAX; ++s) {
            smem_x[s][tid] = 0.0f;
        }
    }
    __syncthreads();

    if (d < D) {
        for (int dst = 0; dst < len; ++dst) {
            float acc = 0.0f;
            const float * w_row = W + ((size_t)dst * B_MAX) * D + d;
            #pragma unroll
            for (int src = 0; src < B_MAX; ++src) {
                // Only valid sources < len are non-zero in smem_x
                acc = fmaf(w_row[(size_t)src * D], smem_x[src][tid], acc);
            }
            Y[(size_t)(off + dst) * D + d] = acc;
        }
    }
}

template <int B_MAX>
static void run_case(const char * tag, int D, const std::vector<int> & lens, bool identity_test, bool signed_cancel_test) {
    int n_seqs = (int)lens.size();
    std::vector<int> offs(n_seqs, 0);
    int total_tok = 0;
    for (int i = 0; i < n_seqs; ++i) { offs[i] = total_tok; total_tok += lens[i]; }

    std::vector<float> h_X(total_tok * D), h_W((size_t)B_MAX * B_MAX * D, 0.0f);
    for (int i = 0; i < total_tok * D; ++i) h_X[i] = sinf(0.017f * (i + 1)) * 1.5f;

    if (identity_test) {
        for (int b = 0; b < B_MAX; ++b)
            for (int d = 0; d < D; ++d)
                h_W[((size_t)b * B_MAX + b) * D + d] = 1.0f;
    } else if (signed_cancel_test) {
        // Construct exact signed cancellation (+1.0 on src=0, -1.0 on src=1 with identical X[0]==X[1] -> exact 0.0!)
        for (int s = 0; s < n_seqs; ++s) {
            if (lens[s] >= 2) {
                for (int d = 0; d < D; ++d) h_X[(size_t)(offs[s] + 1) * D + d] = h_X[(size_t)(offs[s] + 0) * D + d];
            }
        }
        for (int b = 0; b < B_MAX; ++b) {
            for (int d = 0; d < D; ++d) {
                h_W[((size_t)b * B_MAX + 0) * D + d] =  1.0f;
                h_W[((size_t)b * B_MAX + 1) * D + d] = -1.0f;
            }
        }
    } else {
        for (size_t i = 0; i < h_W.size(); ++i) h_W[i] = cosf(0.031f * (float)(i % 4099)) * 0.25f;
        // Add diagonal identity bias so weights are realistic signed residual mixers
        for (int b = 0; b < B_MAX; ++b)
            for (int d = 0; d < D; ++d)
                h_W[((size_t)b * B_MAX + b) * D + d] += 0.8f;
    }

    // CPU FP64 reference
    std::vector<double> ref_Y(total_tok * D, 0.0);
    for (int s = 0; s < n_seqs; ++s) {
        for (int dst = 0; dst < lens[s]; ++dst) {
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int src = 0; src < lens[s]; ++src) {
                    acc += (double)h_W[((size_t)dst * B_MAX + src) * D + d] * (double)h_X[(size_t)(offs[s] + src) * D + d];
                }
                ref_Y[(size_t)(offs[s] + dst) * D + d] = acc;
            }
        }
    }

    float *d_X, *d_W, *d_Y;
    int *d_offs, *d_lens;
    (void)hipMalloc(&d_X, h_X.size() * sizeof(float));
    (void)hipMalloc(&d_W, h_W.size() * sizeof(float));
    (void)hipMalloc(&d_Y, h_X.size() * sizeof(float));
    (void)hipMalloc(&d_offs, n_seqs * sizeof(int));
    (void)hipMalloc(&d_lens, n_seqs * sizeof(int));
    (void)hipMemcpy(d_X, h_X.data(), h_X.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_W, h_W.data(), h_W.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_offs, offs.data(), n_seqs * sizeof(int), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_lens, lens.data(), n_seqs * sizeof(int), hipMemcpyHostToDevice);

    dim3 grid((D + 63) / 64, n_seqs, 1);
    k_slotmix_signed_64ch<B_MAX><<<grid, 64>>>(d_X, d_W, d_Y, d_offs, d_lens, D);
    (void)hipDeviceSynchronize();

    std::vector<float> h_Y(total_tok * D);
    (void)hipMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float), hipMemcpyDeviceToHost);

    double max_err = 0.0;
    for (size_t i = 0; i < h_Y.size(); ++i) max_err = std::max(max_err, fabs((double)h_Y[i] - ref_Y[i]));

    // Sequence-isolation check: perturb seq 1 (if n_seqs >= 2) by +1000.0 and verify seq 0 output is 0.0 bit-identical!
    double seq_leak = 0.0;
    if (n_seqs >= 2) {
        std::vector<float> h_X2 = h_X;
        for (int t = offs[1]; t < offs[1] + lens[1]; ++t)
            for (int d = 0; d < D; ++d) h_X2[(size_t)t * D + d] += 1000.0f;
        (void)hipMemcpy(d_X, h_X2.data(), h_X2.size() * sizeof(float), hipMemcpyHostToDevice);
        k_slotmix_signed_64ch<B_MAX><<<grid, 64>>>(d_X, d_W, d_Y, d_offs, d_lens, D);
        (void)hipDeviceSynchronize();
        std::vector<float> h_Y2(total_tok * D);
        (void)hipMemcpy(h_Y2.data(), d_Y, h_Y2.size() * sizeof(float), hipMemcpyDeviceToHost);
        for (int t = offs[0]; t < offs[0] + lens[0]; ++t)
            for (int d = 0; d < D; ++d)
                seq_leak = std::max(seq_leak, fabs((double)h_Y2[(size_t)t * D + d] - (double)h_Y[(size_t)t * D + d]));
        (void)hipMemcpy(d_X, h_X.data(), h_X.size() * sizeof(float), hipMemcpyHostToDevice);
    }

    // Timing: 10 SlotMix calls per draft cycle (5 DFlash2 layers x 2 post-residual boundaries)
    for (int w = 0; w < 50; ++w)
        for (int k = 0; k < 10; ++k)
            k_slotmix_signed_64ch<B_MAX><<<grid, 64>>>(d_X, d_W, d_Y, d_offs, d_lens, D);
    (void)hipDeviceSynchronize();

    const int ITERS = 400;
    std::vector<float> us10(ITERS);
    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
    for (int it = 0; it < ITERS; ++it) {
        (void)hipEventRecord(e0);
        for (int k = 0; k < 10; ++k)
            k_slotmix_signed_64ch<B_MAX><<<grid, 64>>>(d_X, d_W, d_Y, d_offs, d_lens, D);
        (void)hipEventRecord(e1);
        (void)hipEventSynchronize(e1);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, e0, e1);
        us10[it] = ms * 1000.0f;
    }
    std::sort(us10.begin(), us10.end());
    printf("{\"case\": \"%s\", \"B_max\": %d, \"D\": %d, \"n_seqs\": %d, \"total_tok\": %d, \"max_err_vs_fp64\": %.9e, \"seq_isolation_max_leak\": %.9e, \"calls10_p50_us\": %.2f, \"calls10_p95_us\": %.2f, \"per_call_p50_us\": %.2f}\n",
           tag, B_MAX, D, n_seqs, total_tok, max_err, seq_leak, us10[ITERS/2], us10[(ITERS*95)/100], us10[ITERS/2]/10.0f);

    (void)hipFree(d_X); (void)hipFree(d_W); (void)hipFree(d_Y); (void)hipFree(d_offs); (void)hipFree(d_lens);
}

int main() {
    run_case<8> ("B8_np1_identity",      2048, {8},             true,  false);
    run_case<8> ("B8_np1_signed_cancel", 2048, {8},             false, true);
    run_case<8> ("B8_np1_full",          2048, {8},             false, false);
    run_case<8> ("B8_np4_mixed_partial", 2048, {8, 5, 3, 7},    false, false);
    run_case<16>("B16_np1_full",         2048, {16},            false, false);
    run_case<16>("B16_np4_mixed_partial",2048, {16, 7, 13, 4},  false, false);
    return 0;
}
