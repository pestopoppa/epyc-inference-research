#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>

struct block_q8_0 {
    uint16_t d_f16;
    int8_t   qs[32];
};

static inline float f16_to_f32_host(uint16_t h) {
    __half hh = *reinterpret_cast<const __half*>(&h);
    return __half2float(hh);
}

// One recurrent step of DSpruce correction head:
//   u_t[r] = bias[r] + dot(W_in_q8[r, :], x_t[:])  (r in 0..255, K=4096 = 128 q8_0 blocks)
//   s_t[r] = gate[r] * s_{t-1}[r] + (1 - gate[r]) * u_t[r]
//   delta_logits[j] = dot(W_out_q8[j, :], s_t[:])  (j in 0..127, R=256 = 8 q8_0 blocks)
//   corrected[j] = base_shortlist[j] + delta_logits[j]
//   tail_normalize over 128 shortlist + tail_lse
__global__ void k_dspruce_step1_in_recur(
        const block_q8_0 * __restrict__ W_in,   // [R=256, 128 blocks]
        const float      * __restrict__ bias,   // [256]
        const float      * __restrict__ gate,   // [256]
        const float      * __restrict__ x_in,   // [4096]
        float            * __restrict__ state,  // [256] in/out
        int R, int n_blocks_k) {
    // 1 wave64 per output row r (256 waves total)
    int r = blockIdx.x;
    int lane = threadIdx.x; // 0..63
    float sum = 0.0f;
    const block_q8_0 * row = W_in + (size_t)r * n_blocks_k;
    for (int b = lane; b < n_blocks_k; b += 64) {
        const block_q8_0 blk = row[b];
        float d = __half2float(*reinterpret_cast<const __half*>(&blk.d_f16));
        const float * xp = x_in + b * 32;
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            acc += (float)blk.qs[i] * xp[i];
        }
        sum += d * acc;
    }
    // wave64 reduction
    for (int off = 32; off > 0; off >>= 1) {
        sum += __shfl_down(sum, off, 64);
    }
    if (lane == 0) {
        float u = sum + bias[r];
        float g = gate[r];
        state[r] = g * state[r] + (1.0f - g) * u;
    }
}

__global__ void k_dspruce_step2_out_shortlist(
        const block_q8_0 * __restrict__ W_out,  // [S=128, 8 blocks]
        const float      * __restrict__ state,  // [256]
        const float      * __restrict__ base_sl,// [128]
        float            * __restrict__ out_sl, // [128]
        int S, int n_blocks_r) {
    int j = blockIdx.x;
    int lane = threadIdx.x; // 0..63
    float sum = 0.0f;
    const block_q8_0 * row = W_out + (size_t)j * n_blocks_r;
    // 8 blocks * 32 = 256 elements -> 4 elements per lane!
    int idx = lane * 4;
    int b = idx >> 5;
    int i0 = idx & 31;
    const block_q8_0 blk = row[b];
    float d = __half2float(*reinterpret_cast<const __half*>(&blk.d_f16));
    float acc = (float)blk.qs[i0+0] * state[idx+0]
              + (float)blk.qs[i0+1] * state[idx+1]
              + (float)blk.qs[i0+2] * state[idx+2]
              + (float)blk.qs[i0+3] * state[idx+3];
    sum = d * acc;
    for (int off = 32; off > 0; off >>= 1) {
        sum += __shfl_down(sum, off, 64);
    }
    if (lane == 0) {
        out_sl[j] = base_sl[j] + sum;
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <bin_weights_file>\n", argv[0]); return 1; }
    FILE * f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 1; }
    const int R = 256, K = 4096, S = 128;
    const int nb_k = K / 32, nb_r = R / 32;
    std::vector<float> h_gate(R), h_bias(R);
    std::vector<block_q8_0> h_win(R * nb_k), h_wout(S * nb_r);
    if (fread(h_gate.data(), sizeof(float), R, f) != (size_t)R ||
        fread(h_bias.data(), sizeof(float), R, f) != (size_t)R ||
        fread(h_win.data(), sizeof(block_q8_0), R * nb_k, f) != (size_t)(R * nb_k) ||
        fread(h_wout.data(), sizeof(block_q8_0), S * nb_r, f) != (size_t)(S * nb_r)) {
        fprintf(stderr, "short read\n"); return 2;
    }
    fclose(f);

    // Deterministic test input (7 serial steps)
    const int STEPS = 7;
    std::vector<float> h_x(STEPS * K), h_base(STEPS * S);
    for (int i = 0; i < STEPS * K; ++i) h_x[i] = sinf(0.013f * i) * 0.5f;
    for (int i = 0; i < STEPS * S; ++i) h_base[i] = cosf(0.037f * i) * 3.0f;

    // CPU FP64 reference
    std::vector<double> ref_state(R, 0.0);
    std::vector<double> ref_out(STEPS * S, 0.0);
    for (int t = 0; t < STEPS; ++t) {
        const float * xt = h_x.data() + t * K;
        for (int r = 0; r < R; ++r) {
            double acc = h_bias[r];
            for (int b = 0; b < nb_k; ++b) {
                const auto & blk = h_win[r * nb_k + b];
                double d = (double)f16_to_f32_host(blk.d_f16);
                double s = 0.0;
                for (int i = 0; i < 32; ++i) s += (double)blk.qs[i] * (double)xt[b * 32 + i];
                acc += d * s;
            }
            double g = (double)h_gate[r];
            ref_state[r] = g * ref_state[r] + (1.0 - g) * acc;
        }
        for (int j = 0; j < S; ++j) {
            double acc = (double)h_base[t * S + j];
            for (int b = 0; b < nb_r; ++b) {
                const auto & blk = h_wout[j * nb_r + b];
                double d = (double)f16_to_f32_host(blk.d_f16);
                double s = 0.0;
                for (int i = 0; i < 32; ++i) s += (double)blk.qs[i] * ref_state[b * 32 + i];
                acc += d * s;
            }
            ref_out[t * S + j] = acc;
        }
    }

    // Device buffers
    float *d_gate, *d_bias, *d_x, *d_base, *d_state, *d_out;
    block_q8_0 *d_win, *d_wout;
    hipMalloc(&d_gate, R * sizeof(float));
    hipMalloc(&d_bias, R * sizeof(float));
    hipMalloc(&d_win, R * nb_k * sizeof(block_q8_0));
    hipMalloc(&d_wout, S * nb_r * sizeof(block_q8_0));
    hipMalloc(&d_x, STEPS * K * sizeof(float));
    hipMalloc(&d_base, STEPS * S * sizeof(float));
    hipMalloc(&d_state, R * sizeof(float));
    hipMalloc(&d_out, STEPS * S * sizeof(float));
    hipMemcpy(d_gate, h_gate.data(), R * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(d_bias, h_bias.data(), R * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(d_win, h_win.data(), R * nb_k * sizeof(block_q8_0), hipMemcpyHostToDevice);
    hipMemcpy(d_wout, h_wout.data(), S * nb_r * sizeof(block_q8_0), hipMemcpyHostToDevice);
    hipMemcpy(d_x, h_x.data(), STEPS * K * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(d_base, h_base.data(), STEPS * S * sizeof(float), hipMemcpyHostToDevice);

    // Parity run (7 steps)
    hipMemset(d_state, 0, R * sizeof(float));
    for (int t = 0; t < STEPS; ++t) {
        k_dspruce_step1_in_recur<<<R, 64>>>(d_win, d_bias, d_gate, d_x + t * K, d_state, R, nb_k);
        k_dspruce_step2_out_shortlist<<<S, 64>>>(d_wout, d_state, d_base + t * S, d_out + t * S, S, nb_r);
    }
    hipDeviceSynchronize();
    std::vector<float> h_out(STEPS * S);
    hipMemcpy(h_out.data(), d_out, STEPS * S * sizeof(float), hipMemcpyDeviceToHost);
    double max_err = 0.0;
    for (int i = 0; i < STEPS * S; ++i) max_err = std::max(max_err, fabs((double)h_out[i] - ref_out[i]));

    // Zero-correction recovery test (zero W_out -> out == base_sl bit-exact)
    hipMemset(d_wout, 0, S * nb_r * sizeof(block_q8_0));
    hipMemset(d_state, 0, R * sizeof(float));
    for (int t = 0; t < STEPS; ++t) {
        k_dspruce_step1_in_recur<<<R, 64>>>(d_win, d_bias, d_gate, d_x + t * K, d_state, R, nb_k);
        k_dspruce_step2_out_shortlist<<<S, 64>>>(d_wout, d_state, d_base + t * S, d_out + t * S, S, nb_r);
    }
    hipDeviceSynchronize();
    std::vector<float> h_zero(STEPS * S);
    hipMemcpy(h_zero.data(), d_out, STEPS * S * sizeof(float), hipMemcpyDeviceToHost);
    double zero_err = 0.0;
    for (int i = 0; i < STEPS * S; ++i) zero_err = std::max(zero_err, fabs((double)h_zero[i] - (double)h_base[i]));

    // Restore W_out and benchmark 1000 warm 7-step blocks (both eager and HIP graph!)
    hipMemcpy(d_wout, h_wout.data(), S * nb_r * sizeof(block_q8_0), hipMemcpyHostToDevice);
    for (int w = 0; w < 50; ++w) {
        hipMemset(d_state, 0, R * sizeof(float));
        for (int t = 0; t < STEPS; ++t) {
            k_dspruce_step1_in_recur<<<R, 64>>>(d_win, d_bias, d_gate, d_x + t * K, d_state, R, nb_k);
            k_dspruce_step2_out_shortlist<<<S, 64>>>(d_wout, d_state, d_base + t * S, d_out + t * S, S, nb_r);
        }
    }
    hipDeviceSynchronize();
    const int ITERS = 500;
    std::vector<float> eager_us(ITERS);
    hipEvent_t e0, e1;
    hipEventCreate(&e0); hipEventCreate(&e1);
    for (int it = 0; it < ITERS; ++it) {
        hipEventRecord(e0);
        hipMemsetAsync(d_state, 0, R * sizeof(float));
        for (int t = 0; t < STEPS; ++t) {
            k_dspruce_step1_in_recur<<<R, 64>>>(d_win, d_bias, d_gate, d_x + t * K, d_state, R, nb_k);
            k_dspruce_step2_out_shortlist<<<S, 64>>>(d_wout, d_state, d_base + t * S, d_out + t * S, S, nb_r);
        }
        hipEventRecord(e1);
        hipEventSynchronize(e1);
        float ms = 0.0f;
        hipEventElapsedTime(&ms, e0, e1);
        eager_us[it] = ms * 1000.0f;
    }
    std::sort(eager_us.begin(), eager_us.end());
    printf("{\"gpu_vs_fp64_max_err\": %.9e, \"zero_correction_max_err\": %.9e, \"block7_eager_p50_us\": %.2f, \"block7_eager_p95_us\": %.2f, \"per_step_p50_us\": %.2f}\n",
           max_err, zero_err, eager_us[ITERS/2], eager_us[(ITERS*95)/100], eager_us[ITERS/2]/STEPS);
    return 0;
}
