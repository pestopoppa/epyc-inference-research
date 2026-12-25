#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

// PHOTON KV Compressor (10 Qwen4 FA layers, head_dim=256, chunk=4, rank=22):
// Per chunk of C=4 tokens, each token x[c, d] (d=0..255):
//   z[r] = sum_{c=0..3} slot[c, r] * (sum_{d=0..255} down[r, d] * x[c, d])   (r=0..21)
//   y[d] = sum_{r=0..21} up[d, r] * z[r] + (1/4)*sum_{c=0..3} x[c, d]         (residual compressed token!)
// Launch: grid=(n_chunks, n_kv_heads), block=(256) (4 wave64s, 1 thread per head_dim d=0..255).
__global__ void k_photon_compress_chunk4(
        const float * __restrict__ X,     // [n_kv_heads, n_chunks, 4, 256]
        const float * __restrict__ Wdown, // [22, 256]
        const float * __restrict__ Wslot, // [4, 22]
        const float * __restrict__ Wup,   // [256, 22]
        float       * __restrict__ Y,     // [n_kv_heads, n_chunks, 256]
        int n_chunks) {
    const int ch = blockIdx.x;
    const int h  = blockIdx.y;
    const int d  = threadIdx.x; // 0..255
    const size_t base = ((size_t)h * n_chunks + ch) * 4 * 256;

    float x0 = X[base + 0 * 256 + d];
    float x1 = X[base + 1 * 256 + d];
    float x2 = X[base + 2 * 256 + d];
    float x3 = X[base + 3 * 256 + d];
    float mean_x = 0.25f * (x0 + x1 + x2 + x3);

    __shared__ float smem_red[4][4]; // 4 waves x 4 tokens
    __shared__ float z_vec[22];

    const int wave = d >> 6;
    const int lane = d & 63;

    for (int r = 0; r < 22; ++r) {
        float wd = Wdown[r * 256 + d];
        float p0 = wd * x0, p1 = wd * x1, p2 = wd * x2, p3 = wd * x3;
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            p0 += __shfl_down(p0, off, 64);
            p1 += __shfl_down(p1, off, 64);
            p2 += __shfl_down(p2, off, 64);
            p3 += __shfl_down(p3, off, 64);
        }
        if (lane == 0) {
            smem_red[wave][0] = p0; smem_red[wave][1] = p1;
            smem_red[wave][2] = p2; smem_red[wave][3] = p3;
        }
        __syncthreads();
        if (d == 0) {
            float s0 = smem_red[0][0]+smem_red[1][0]+smem_red[2][0]+smem_red[3][0];
            float s1 = smem_red[0][1]+smem_red[1][1]+smem_red[2][1]+smem_red[3][1];
            float s2 = smem_red[0][2]+smem_red[1][2]+smem_red[2][2]+smem_red[3][2];
            float s3 = smem_red[0][3]+smem_red[1][3]+smem_red[2][3]+smem_red[3][3];
            z_vec[r] = Wslot[0*22+r]*s0 + Wslot[1*22+r]*s1 + Wslot[2*22+r]*s2 + Wslot[3*22+r]*s3;
        }
        __syncthreads();
    }

    float acc = mean_x;
    const float * wu = Wup + d * 22;
    #pragma unroll
    for (int r = 0; r < 22; ++r) {
        acc = fmaf(wu[r], z_vec[r], acc);
    }
    Y[((size_t)h * n_chunks + ch) * 256 + d] = acc;
}

int main(int argc, char ** argv) {
    if (argc < 2) return 1;
    FILE * f = fopen(argv[1], "rb");
    if (!f) return 2;
    std::vector<float> h_wd(22*256), h_ws(4*22), h_wu(256*22);
    if (fread(h_wd.data(), 4, 22*256, f) != 22*256 ||
        fread(h_ws.data(), 4, 4*22, f) != 4*22 ||
        fread(h_wu.data(), 4, 256*22, f) != 256*22) return 3;
    fclose(f);

    // Parity test on n_kv_heads=2, n_chunks=16 (64 tokens) vs CPU FP64
    const int H = 2, C_TEST = 16;
    std::vector<float> h_x(H * C_TEST * 4 * 256);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = sinf(0.011f * (i + 1)) * 0.7f;
    std::vector<double> ref_y(H * C_TEST * 256, 0.0);
    for (int h = 0; h < H; ++h) {
        for (int c = 0; c < C_TEST; ++c) {
            double z[22];
            for (int r = 0; r < 22; ++r) {
                double tot = 0.0;
                for (int t = 0; t < 4; ++t) {
                    double dot = 0.0;
                    for (int d = 0; d < 256; ++d)
                        dot += (double)h_wd[r*256+d] * (double)h_x[(((size_t)h*C_TEST+c)*4+t)*256+d];
                    tot += (double)h_ws[t*22+r] * dot;
                }
                z[r] = tot;
            }
            for (int d = 0; d < 256; ++d) {
                double m = 0.0;
                for (int t = 0; t < 4; ++t) m += (double)h_x[(((size_t)h*C_TEST+c)*4+t)*256+d];
                double acc = 0.25 * m;
                for (int r = 0; r < 22; ++r) acc += (double)h_wu[d*22+r] * z[r];
                ref_y[((size_t)h*C_TEST+c)*256+d] = acc;
            }
        }
    }

    float *d_wd, *d_ws, *d_wu;
    (void)hipMalloc(&d_wd, 22*256*4); (void)hipMalloc(&d_ws, 4*22*4); (void)hipMalloc(&d_wu, 256*22*4);
    (void)hipMemcpy(d_wd, h_wd.data(), 22*256*4, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_ws, h_ws.data(), 4*22*4, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_wu, h_wu.data(), 256*22*4, hipMemcpyHostToDevice);

    // Parity run
    float *d_xt, *d_yt;
    (void)hipMalloc(&d_xt, h_x.size()*4); (void)hipMalloc(&d_yt, ref_y.size()*4);
    (void)hipMemcpy(d_xt, h_x.data(), h_x.size()*4, hipMemcpyHostToDevice);
    k_photon_compress_chunk4<<<dim3(C_TEST, H), 256>>>(d_xt, d_wd, d_ws, d_wu, d_yt, C_TEST);
    (void)hipDeviceSynchronize();
    std::vector<float> h_y(ref_y.size());
    (void)hipMemcpy(h_y.data(), d_yt, h_y.size()*4, hipMemcpyDeviceToHost);
    double max_err = 0.0;
    for (size_t i = 0; i < h_y.size(); ++i) max_err = std::max(max_err, fabs((double)h_y[i] - ref_y[i]));
    (void)hipFree(d_xt); (void)hipFree(d_yt);

    // Benchmark 10 FA layers x K+V (=20 calls) at 16K (4096 chunks) & 32K (8192 chunks), n_kv_heads=2
    auto bench = [&](int n_chunks) {
        size_t nx = (size_t)H * n_chunks * 4 * 256;
        size_t ny = (size_t)H * n_chunks * 256;
        float *dx, *dy;
        (void)hipMalloc(&dx, nx * 4); (void)hipMalloc(&dy, ny * 4);
        (void)hipMemset(dx, 0, nx * 4);
        for (int w = 0; w < 10; ++w)
            k_photon_compress_chunk4<<<dim3(n_chunks, H), 256>>>(dx, d_wd, d_ws, d_wu, dy, n_chunks);
        (void)hipDeviceSynchronize();
        hipEvent_t e0, e1; (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
        std::vector<float> ms20(50);
        for (int it = 0; it < 50; ++it) {
            (void)hipEventRecord(e0);
            for (int k = 0; k < 20; ++k) // 10 FA layers x (K + V)
                k_photon_compress_chunk4<<<dim3(n_chunks, H), 256>>>(dx, d_wd, d_ws, d_wu, dy, n_chunks);
            (void)hipEventRecord(e1);
            (void)hipEventSynchronize(e1);
            float ms = 0.0f; (void)hipEventElapsedTime(&ms, e0, e1);
            ms20[it] = ms;
        }
        std::sort(ms20.begin(), ms20.end());
        (void)hipFree(dx); (void)hipFree(dy);
        return ms20[25];
    };
    float ms_16k = bench(4096);
    float ms_32k = bench(8192);
    printf("{\"max_err_vs_fp64\": %.9e, \"compress_10layers_kv_16k_p50_ms\": %.3f, \"compress_10layers_kv_32k_p50_ms\": %.3f}\n",
           max_err, ms_16k, ms_32k);
    return 0;
}
