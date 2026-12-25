#include <unistd.h>
// gfx90a v14 3be46ad2a. Each lane writes its own result for direct comparison.
// Kernel IDs follow the names array in run_prod_asm_sweep.py.
#include <cstdio>
#include <cstdlib>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <poll.h>
using U = unsigned;
using V = U __attribute__((ext_vector_type(4)));
struct MX {
    unsigned char e, q[16];
};
struct W {
    half d;
    signed char q[32];
};
struct A {
    half2 ds;
    int q[8];
};
static_assert(sizeof(MX) == 17 && sizeof(W) == 34 && sizeof(A) == 36);
#define D __device__ __forceinline__
#define IDX (blockIdx.x * blockDim.x + threadIdx.x)
D int dot(int x, int y, int z) { return __builtin_amdgcn_sdot4(x, y, z, false); }
D U perm(U h, U l, U s) { return __builtin_amdgcn_perm(h, l, s); }
// Each byte selector is 0..7. The sign bit chooses which permute contributes
// its byte. BFI inserts all four sign bits into 0x03020100 in one instruction.
template <int T> D U lut(U x) {
    U k = x & 0x07070707, m = 0x03020100 | ((x & 0x08080808) >> 1);
    if constexpr (T)
        asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(m) : "s"(0x04040404u), "v"(x >> 1), "v"(0x03020100u));
    U lo = perm(0x0c080604, 0x03020100, k);
    U hi = perm(0xf4f8fafc, 0xfdfeff00, k);
    return perm(hi, lo, m);
}
template <int T> D float mxloop(const MX &w, const A &a) {
    V v;
    __builtin_memcpy(&v, w.q, 16);
    int s = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        s = dot(lut<T>(v[j]), a.q[j], s);
        s = dot(lut<T>(v[j] >> 4), a.q[j + 4], s);
    }
    if constexpr (T == 2) {
        // UE8M0 e=0 maps to 2^-127. Clamp the encoding before the factor of 1/2.
        U bits;
        asm("v_max_u32 %0, %1, %2" : "=v"(bits) : "s"(0x00400000u), "v"(U(w.e) << 23));
        return __uint_as_float(bits) * 0.5f * __low2float(a.ds) * s;
    }
    return __uint_as_float(w.e ? U(w.e) << 23 : 0x00400000u) * 0.5f * __low2float(a.ds) * s;
}
#define MXK(name, T)                                                                                         \
    extern "C" __global__ __launch_bounds__(512, 1) void name(const MX *w, const A *a, float *y) {           \
        U i = IDX;                                                                                           \
        y[i] = mxloop<T>(w[i], a[i]);                                                                        \
    }
MXK(mx0, 0)
MXK(mx1, 1)
MXK(mx2, 2)
template <int N> D float sw(float x) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), (N << 10) | 31));
}
template <int T> D void quant(const float *x, A *y) {
    U i = IDX;
    float v = x[i], m = fabsf(v);
    m = fmaxf(m, sw<16>(m));
    m = fmaxf(m, sw<8>(m));
    m = fmaxf(m, sw<4>(m));
    asm volatile("s_nop 1\n\tv_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1]\n\ts_nop 1\n\tv_max_f32_dpp %0, "
                 "%0, %0 quad_perm:[1,0,3,2]"
                 : "+v"(m));
    __builtin_amdgcn_wave_barrier();
    float d = m / 127.f;
    int r = 0;
    if (d > 0) {
        float z = v / d;
        if constexpr (T) {
            // Correct for the predecessor of 0.5 rounding to 1 after addition.
            // Division by the block scale bounds finite magnitudes near 127.
            float bias;
            asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(bias) : "s"(0x80000000u), "v"(z), "v"(0.5f));
            r = fabsf(z) < 0.5f ? 0 : int(z + bias);
        } else
            r = int(roundf(z));
    }
    ((signed char *)y[i / 32].q)[i % 32] = r;
    if (!(i % 32))
        y[i / 32].ds = __floats2half2_rn(d, 0);
}
extern "C" __global__ __launch_bounds__(512, 1) void vec0(const W *w, const A *a, float *y) {
    U i = IDX, b = i / 4, j = i % 4 * 2;
    int s = 0;
#pragma unroll
    for (int l = 0; l < 2; l++) {
        int v;
        __builtin_memcpy(&v, w[b].q + 4 * (j + l), 4);
        s = dot(v, a[b].q[j + l], s);
    }
    y[i] = __half2float(w[b].d) * __low2float(a[b].ds) * s;
}
extern "C" __global__ __launch_bounds__(256, 8) void pair0(const W *w, const A *a, float *y) {
    U i = IDX, q = i % 4, b = i / 2, sh = q & 2 ? 0 : 2;
    // Two 34-byte blocks per quad. Lane 1 supplies the bridge at byte 32.
    const char *p = (const char *)w + i / 4 * 68 + q * 16 + (q & 2 ? 4 : 0);
    V v;
    __builtin_memcpy(&v, p, 16);
    U bridge = 0;
    if (q == 1)
        __builtin_memcpy(&bridge, p + 16, 4);
    U next = __builtin_amdgcn_mov_dpp(v[0], 0x55, 15, 15, true);
    U tail = q ? bridge : next;
    U dw = __builtin_amdgcn_mov_dpp(q ? bridge : v[0], 0x50, 15, 15, true);
    float d = __half2float(__ushort_as_half(q & 2 ? dw >> 16 : dw));
    int s = 0;
#pragma unroll
    for (int j = 0; j < 4; j++)
        s = dot(__builtin_amdgcn_alignbyte(j == 3 ? tail : v[j + 1], v[j], sh), a[b].q[(i & 1) * 4 + j], s);
    y[i] = 0.f + float(s) * (d * __low2float(a[b].ds));
}
extern "C" __global__ __launch_bounds__(256, 1) void quant0(const float *x, A *y) { quant<0>(x, y); }
extern "C" __global__ __launch_bounds__(256, 1) void quant1(const float *x, A *y) { quant<1>(x, y); }
extern "C" __global__ void unpack(U *out) {
    U i = IDX, x = i | (i << 16);
#define SAVE(T)                                                                                              \
    out[6 * i + 2 * T] = lut<T>(x);                                                                          \
    out[6 * i + 2 * T + 1] = lut<T>(x >> 4);
    SAVE(0) SAVE(1) SAVE(2)
}
#define H(expr)                                                                                              \
    do {                                                                                                     \
        auto e = (expr);                                                                                     \
        if (e != hipSuccess) {                                                                               \
            fprintf(stderr, "%d %s\n", __LINE__, hipGetErrorString(e));                                      \
            exit(2);                                                                                         \
        }                                                                                                    \
    } while (0)
void *alloc(size_t n, const char *path = nullptr) {
    void *p;
    H(hipMalloc(&p, n));
    if (path) {
        FILE *f = fopen(path, "rb");
        void *h = malloc(n);
        if (!f || fread(h, 1, n, f) != n)
            exit(3);
        H(hipMemcpy(p, h, n, hipMemcpyHostToDevice));
        free(h);
        fclose(f);
    }
    return p;
}
int main(int argc, char **argv) {
    hipDeviceProp_t prop{};
    H(hipGetDeviceProperties(&prop, 0));
    if (prop.pciBusID != 0x43 || strncmp(prop.gcnArchName, "gfx90a", 6) || !strstr(prop.name, "MI210"))
        return 4;
    bool check = argc == 1, profile = argc == 3;
    int n = check ? 65536 : 1 << 22;
    auto w = (W *)alloc(n * 34, check ? "w.bin" : nullptr);
    auto a = (A *)alloc(n * 36, check ? "a.bin" : nullptr);
    auto x = (float *)alloc(n * 128, check ? "x.bin" : nullptr);
    auto m = (MX *)alloc(n * 17, check ? "m.bin" : nullptr);
    auto y = (float *)alloc(n * 36);
    if (!check) {
        H(hipMemset(w, 49, n * 34));
        H(hipMemset(a, 47, n * 36));
        H(hipMemset(x, 62, n * 128));
        H(hipMemset(m, 83, n * 17));
    }
    auto launch = [&](int k) {
        switch (k) {
        case 0:
            mx0<<<n / 512, 512>>>(m, a, y);
            break;
        case 1:
            mx1<<<n / 512, 512>>>(m, a, y);
            break;
        case 2:
            mx2<<<n / 512, 512>>>(m, a, y);
            break;
        case 3:
            quant0<<<n / 8, 256>>>(x, (A *)y);
            break;
        case 4:
            quant1<<<n / 8, 256>>>(x, (A *)y);
            break;
        case 5:
            vec0<<<n / 128, 512>>>(w, a, y);
            break;
        case 6:
            pair0<<<n / 128, 256>>>(w, a, y);
            break;
        case 7:
            unpack<<<n / 256, 256>>>((U *)y);
            break;
        default:
            exit(5);
        }
        H(hipGetLastError());
    };
    if (check) {
        int sizes[] = {4, 4, 4, 36, 36, 16, 8, 24};
        for (int k = 0; k < 8; k++) {
            launch(k);
            size_t len = n * sizes[k];
            void *h = malloc(len);
            H(hipMemcpy(h, y, len, hipMemcpyDeviceToHost));
            char file[32];
            sprintf(file, "out%d.bin", k);
            FILE *f = fopen(file, "wb");
            if (!f || fwrite(h, 1, len, f) != len)
                return 6;
            fclose(f);
            free(h);
        }
        return 0;
    }
    if (profile) {
        for (int j = 0; j < 6; j++)
            launch(atoi(argv[2]));
        H(hipDeviceSynchronize());
        return 0;
    }
    hipEvent_t start, end;
    H(hipEventCreate(&start));
    H(hipEventCreate(&end));
    int k;
    while (scanf("%d", &k) == 1 && k >= 0) {
        auto batch = [&](int reps) {
            H(hipEventRecord(start));
            for (int j = 0; j < reps; j++)
                launch(k);
            H(hipEventRecord(end));
            H(hipEventSynchronize(end));
            float ms;
            H(hipEventElapsedTime(&ms, start, end));
            return ms;
        };
        batch(5);
        int reps = int(22 * 5 / batch(5)) + 1;
        printf("ready\n");
        fflush(stdout);
        // Stay warm while the parent reads card 1. A zero cancels the slot.
        pollfd fd{0, POLLIN, 0};
        while (!poll(&fd, 1, 0)) {
#ifdef UNPACED_CONTROL
            batch(4);
#else
            batch(1);
            usleep(100);  // Pace discarded warmup only to limit power throttling.
#endif
        }
        int go;
        if (scanf("%d", &go) != 1)
            return 7;
        if (!go)
            continue;
        float ms = batch(reps);
        printf("%d %.8f\n", reps, ms);
        fflush(stdout);
    }
}
