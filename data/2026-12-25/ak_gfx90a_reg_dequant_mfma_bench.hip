// Q4_0-style block-32 GEMM for gfx90a. One wave owns one 16 x 16 output tile.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#define HIP(call) do { hipError_t e_ = (call); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(e_)); \
    std::exit(1); } } while (0)
using H = _Float16;
using H2 = H __attribute__((ext_vector_type(2)));
using H4 = H __attribute__((ext_vector_type(4)));
using H8 = H __attribute__((ext_vector_type(8)));
using F4 = float __attribute__((ext_vector_type(4)));
using U = uint32_t;
enum Kind { LDS, VGPR, ISSUE, PRE };
constexpr const char *names[] = {"Baseline_LDS", "RegDequant_VGPR",
    "RegDequant_IssueFirst", "RegDequant_PreInterleave"};

struct Slice { U q; H scale; H4 b0, b1; };
struct Stream {
    const U *q;
    const H *scale;
    const H4 *b;
    int n;
    __device__ __forceinline__ Slice load(int i) const {
        return {q[i * 64], scale[i * 16], b[i * 8 * n], b[(i * 8 + 4) * n]};
    }
};

// Inject two nibbles into the mantissas of 1024, then subtract 1024 + 8.
__device__ __forceinline__ H2 unpack(U q, H2 scale) {
    H2 h = __builtin_bit_cast(H2, (q & 0x000f000fu) | 0x64006400u);
    return (h - H2{1032, 1032}) * scale;
}

template<Kind V>
__device__ __forceinline__ F4 step(Slice x, F4 acc) {
    H2 d{x.scale, x.scale};
    H2 a = unpack(x.q, d), b = unpack(x.q >> 4, d);
    H2 c = unpack(x.q >> 8, d), f = unpack(x.q >> 12, d);
    H4 lo, hi;
    if constexpr (V == PRE) {
        lo = H4{a[0], a[1], b[0], b[1]};
        hi = H4{c[0], c[1], f[0], f[1]};
    } else {
        lo = H4{a[0], c[0], a[1], c[1]};
        hi = H4{b[0], f[0], b[1], f[1]};
    }
    if constexpr (V == LDS) {
        // Opaque identity on the read index prevents store forwarding.
        // Each lane reads its own data, with no cross-lane barrier.
        __shared__ H8 lds[64];
        lds[threadIdx.x] = __builtin_shufflevector(lo, hi, 0,1,2,3,4,5,6,7);
        U lane = threadIdx.x;
        asm("" : "+v"(lane));
        H8 pair = lds[lane];
        lo = __builtin_shufflevector(pair, pair, 0,1,2,3);
        hi = __builtin_shufflevector(pair, pair, 4,5,6,7);
    }
    acc = __builtin_amdgcn_mfma_f32_16x16x16f16(lo, x.b0, acc, 0, 0, 0);
    return __builtin_amdgcn_mfma_f32_16x16x16f16(hi, x.b1, acc, 0, 0, 0);
}

template<Kind V>
__device__ __forceinline__ void gemm(const U *q, const H *scales, const H4 *b,
                                     float *out, int k, int n) {
    int t = threadIdx.x, row = t % 16, group = t / 16;
    int blocks = k / 32, m0 = blockIdx.x * 16, col = blockIdx.y * 16 + row;
    int base = blockIdx.x * blocks;
    Stream s{q + 64 * base + (V == PRE ? t : row * 4 + group),
             scales + 16 * base + row, b + group * n + col, n};
    F4 acc{};
    if constexpr (V == ISSUE) {
        Slice cur[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) cur[j] = s.load(j);
        #pragma unroll 1
        for (int i = 4; i < blocks; i += 4) {
            Slice next[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) next[j] = s.load(i + j);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc = step<V>(cur[j], acc);
            // VMEM read, VALU, MFMA groups for each 32-wide slice.
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __builtin_amdgcn_sched_group_barrier(0x020, 4, 0);
                __builtin_amdgcn_sched_group_barrier(0x002, 8, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
                __builtin_amdgcn_sched_group_barrier(0x002, 8, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) cur[j] = next[j];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc = step<V>(cur[j], acc);
    } else {
        #pragma unroll 1
        for (int i = 0; i < blocks; i += 4) {
            Slice data[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) data[j] = s.load(i+j);
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc = step<V>(data[j], acc);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) out[(m0 + group * 4 + j) * n + col] = acc[j];
}

#define KERNEL(name, v) extern "C" __global__ __launch_bounds__(64) void name( \
    const U *__restrict__ q, const H *__restrict__ d, const H4 *__restrict__ b, \
    float *__restrict__ out, int k, int n) { gemm<v>(q, d, b, out, k, n); }
KERNEL(Baseline_LDS, LDS)
KERNEL(RegDequant_VGPR, VGPR)
KERNEL(RegDequant_IssueFirst, ISSUE)
KERNEL(RegDequant_PreInterleave, PRE)

template<class T> struct Buffer {
    T *p;
    explicit Buffer(size_t size) { HIP(hipMalloc(&p, size * sizeof(T))); }
    void put(const std::vector<T> &x) {
        HIP(hipMemcpy(p, x.data(), x.size()*sizeof(T), hipMemcpyHostToDevice));
    }
    ~Buffer() { HIP(hipFree(p)); }
};

constexpr int MaxN = 128;
struct Problem {
    int m, k;
    Buffer<U> normal, pre;
    Buffer<H> scales, b;
    Buffer<float> out;
    std::vector<double> ref;
    std::vector<H> activations;
    Problem(int m, int k, bool verify) : m(m), k(k), normal(m*k/8), pre(m*k/8),
        scales(m*k/32), b(k*MaxN), out(m*MaxN), ref(m*MaxN), activations(k*MaxN) {
        std::mt19937 rng(0x90a + m * 17 + k);
        std::vector<U> q(m*k/8), packed(q.size());
        std::vector<H> d(m*k/32);
        std::vector<int8_t> codes(m*k);
        for (H &h : activations) h = (int(rng()%63)-31) / 32.f;
        for (int r = 0; r < m; ++r) {
            for (int z = 0; z < k/32; ++z) {
                int tile = (r/16)*(k/32) + z;
                int off = (tile*16 + r%16)*4;
                int s = 1 + rng()%15;
                d[off/4] = ((rng()&1) ? s : -s) / 32.f;
                for (int j = 0; j < 32; ++j) {
                    U u = rng() & 15;
                    codes[r*k + 32*z + j] = int(u)-8;
                    q[off + (j%16)/4] |= u << (8*(j%4) + 4*(j/16));
                }
                // Repack once, directly from the conventional low/high nibble bytes.
                for (int g = 0; g < 4; ++g) {
                    U w = q[off+g], v = 0;
                    for (int j = 0; j < 4; ++j) {
                        U byte = (w >> (8*j)) & 255;
                        int pos = 16*(j%2) + 4*(j/2);
                        v |= ((byte & 15) | ((byte >> 4) << 8)) << pos;
                    }
                    packed[tile*64 + g*16 + r%16] = v;
                }
            }
        }
        normal.put(q); pre.put(packed); scales.put(d);
        if (!verify) return;
        // Independent, unpacked row-major CPU FP64 GEMM. All partial sums are
        // multiples of 2^-10 with numerators <= 4096*8*15*31 < 2^24.
        std::vector<double> x(activations.begin(), activations.end());
        auto rows = [&](int id) {
            for (int r = id; r < m; r += 4) {
                alignas(64) double sum[MaxN]{};
                for (int p = 0; p < k; ++p) {
                    double w = codes[r*k+p] * double(d[((r/16)*(k/32) + p/32)*16 + r%16]);
                    for (int c = 0; c < MaxN; ++c) sum[c] += w*x[p*MaxN+c];
                }
                std::copy_n(sum, MaxN, ref.data()+r*MaxN);
            }
        };
        std::thread a(rows,1), b2(rows,2), c(rows,3);
        rows(0); a.join(); b2.join(); c.join();
    }
    void set_n(int n) {
        std::vector<H> x(k*n);
        for (int p = 0; p < k; ++p)
            for (int c = 0; c < n; ++c)
                x[((p/4)*n+c)*4+p%4] = activations[p*MaxN+c];
        b.put(x);
    }
    void launch(int v, int n) {
        dim3 grid(m/16,n/16);
        #define RUN(kernel, weights) kernel<<<grid,64>>>(weights.p, scales.p, \
            reinterpret_cast<const H4 *>(b.p), out.p, k, n)
        switch (v) {
            case LDS: RUN(Baseline_LDS, normal); break;
            case VGPR: RUN(RegDequant_VGPR, normal); break;
            case ISSUE: RUN(RegDequant_IssueFirst, normal); break;
            case PRE: RUN(RegDequant_PreInterleave, pre); break;
        }
        #undef RUN
    }
    bool check(int v, int n) {
        std::vector<float> y(m*n);
        HIP(hipMemset(out.p, 0xff, y.size()*sizeof(float)));
        launch(v,n); HIP(hipGetLastError());
        HIP(hipMemcpy(y.data(),out.p,y.size()*sizeof(float),hipMemcpyDeviceToHost));
        double err = 0, rel = 0;
        int nan = 0, inf = 0, bad = 0;
        for (int i = 0; i < m*n; ++i) {
            double target = ref[i/n*MaxN+i%n];
            nan += std::isnan(y[i]); inf += std::isinf(y[i]); bad += y[i] != target;
            if (!std::isfinite(y[i])) continue;
            double e = std::abs(y[i]-target);
            err = std::max(err,e);
            rel = std::max(rel,e/std::max(std::abs(target),1e-30));
        }
        printf("check %d %d %d %s %d %.17g %.17g %d %d\n",m,k,n,names[v],bad,err,rel,nan,inf);
        return bad == 0;
    }
};

struct Timer {
    hipEvent_t start, stop;
    Timer() { HIP(hipEventCreate(&start)); HIP(hipEventCreate(&stop)); }
    ~Timer() { HIP(hipEventDestroy(start)); HIP(hipEventDestroy(stop)); }
    double us(Problem &p, int v, int n, int count) {
        HIP(hipEventRecord(start));
        for (int i = 0; i < count; ++i) p.launch(v,n);
        HIP(hipGetLastError());
        HIP(hipEventRecord(stop));
        HIP(hipEventSynchronize(stop));
        float ms;
        HIP(hipEventElapsedTime(&ms,start,stop));
        return ms * 1000.0 / count;
    }
    void measure(Problem &p, int n) {
        double fastest = 1e9;
        for (int v = 0; v < 4; ++v) {
            us(p,v,n,12);
            fastest = std::min(fastest, us(p,v,n,32));
        }
        int count = std::clamp(int(std::ceil(4000.0/fastest)),32,1500);
        for (int v = 1; v < 4; ++v) {
            for (int cycle = 0; cycle < 2; ++cycle) {
                double t[4];
                int j = 0;
                for (int variant : {0,v,v,0}) t[j++] = us(p,variant,n,count);
                printf("abba %d %d %d %s %d %d %.9f %.9f %.9f %.9f\n",
                       p.m,p.k,n,names[v],cycle+1,count,t[0],t[1],t[2],t[3]);
            }
        }
        fflush(stdout);
    }
};

int main(int argc, char **argv) {
    HIP(hipSetDevice(0));
    hipDeviceProp_t prop{};
    HIP(hipGetDeviceProperties(&prop,0));
    char bus[64];
    HIP(hipDeviceGetPCIBusId(bus,sizeof(bus),0));
    printf("device %s %s %s wave=%d CUs=%d\n",prop.name,prop.gcnArchName,bus,
           prop.warpSize,prop.multiProcessorCount);
    fflush(stdout);
    if (!strstr(prop.name,"MI210") || strncmp(prop.gcnArchName,"gfx90a",6)
        || prop.warpSize != 64) return 2;
    if (argc == 2 && !strcmp(argv[1],"profile")) {
        Problem p(4096,4096,false);
        p.set_n(64);
        for (int v = 0; v < 4; ++v) p.launch(v,64);
        HIP(hipGetLastError()); HIP(hipDeviceSynchronize());
        return 0;
    }
    bool smoke = argc == 2 && !strcmp(argv[1],"smoke");
    if (argc != 1 && !smoke) return 3;
    Timer timer;
    for (int m : {2048,4096,7168}) for (int k : {2048,4096}) {
        Problem p(m,k,true);
        for (int n : {16,32,64,128}) {
            p.set_n(n);
            for (int v = 0; v < 4; ++v) if (!p.check(v,n)) return 4;
            timer.measure(p,n);
            if (smoke) return 0;
        }
    }
}
