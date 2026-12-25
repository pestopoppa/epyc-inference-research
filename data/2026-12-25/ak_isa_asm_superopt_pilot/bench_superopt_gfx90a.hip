// Fixed search space. All schedules share the same inputs, loop and stores.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#include <thread>

using U = unsigned;
constexpr int N = 65536, Steps = 64, Guard = 256, Threads = 256;
constexpr U Canary = 0xa57dc39e, Poison = 0x7fc01234;
#define HIP(call) do { auto err = (call); if (err != hipSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(err)); exit(2); } } while (0)
#define DEV __device__ __forceinline__

// Signed IQ4_NL bytes in index order, four entries per word.
constexpr U T0 = 0xbfad9881, T1 = 0xf6eaddcf, T2 = 0x26190d01, T3 = 0x71594535;
constexpr U Index = 0x07070707, Bank = 0x04040404, Lane = 0x03020100;

template<int S> DEV U lookup(U x) {
    U idx = x & Index;
    if constexpr (S == 0) {
        U lower = __builtin_amdgcn_perm(T1, T0, idx);
        U upper = __builtin_amdgcn_perm(T3, T2, idx);
        return __builtin_amdgcn_perm(upper, lower, Lane | ((x >> 1) & Bank));
    }
    U a, b, sel, shifted = x >> 1;
    // The last permute selects one of two banks independently per byte.
    if constexpr (S == 1) {
        asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(sel) : "v"(shifted), "s"(Bank), "v"(Lane));
    } else {
        asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(sel) : "s"(Bank), "v"(shifted), "v"(Lane));
    }
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(a) : "s"(T1), "v"(T0), "v"(idx));
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(b) : "s"(T3), "v"(T2), "v"(idx));
    U y;
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(y) : "v"(b), "v"(a), "v"(sel));
    return y;
}

template<int S> DEV int dot(U x, U y, int sum) {
    if constexpr (S == 0) return __builtin_amdgcn_sdot4(x, y, sum, false);
    int r;
    asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(x), "v"(y), "v"(sum));
    return r;
}

// Every schedule has the same four-word load and explicit unrolling.
// Single-word probes use the first channel of the same packed vector.
template<class F> DEV void stream_words(const U* words, int steps, int i, F consume) {
    __builtin_assume(steps == 1 || steps == Steps);
    if (steps == 1) {
        consume(words[4*i]);
        return;
    }
    #pragma unroll 1
    for (int t = 0; t < Steps; t += 4) {
        uint4 row;
        __builtin_memcpy(&row, __builtin_assume_aligned(words + t*N + 4*i, 16), sizeof row);
        consume(row.x);
        consume(row.y);
        consume(row.z);
        consume(row.w);
    }
}

template<int S> DEV void iq4(const U* words, const U* q, const float* scale,
                             float* out, int steps, int i) {
    int lo = 0, hi = 0;
    U left = q[i], right = q[N+i];
    auto consume = [&](U w) {
        lo = dot<S>(lookup<S>(w), left, lo);
        if constexpr (S == 3) hi = dot<S>(lookup<S>(w >> 4), right, hi);
        else lo = dot<S>(lookup<S>(w >> 4), right, lo);
    };
    stream_words(words, steps, i, consume);
    out[i] = float(lo + hi) * scale[i];
}

template<int S, int K> DEV float centered(U w) {
    constexpr int shift = 8*(K%4) + 4*(K/4);
    if constexpr (S == 0) return float((w >> shift) & 15u) - 8.0f;
    if constexpr (S == 3) {
        U bytes = (w >> (4*(K/4))) & 0x0f0f0f0fu;
        float value;
        asm("v_cvt_f32_ubyte%c2 %0, %1" : "=v"(value) : "v"(bytes), "n"(K%4));
        return value - 8.0f;
    }
    U nib;
    if constexpr (S == 1) {
        asm("v_bfe_u32 %0, %1, %2, 4" : "=v"(nib) : "v"(w), "n"(shift));
    } else {
        U tmp;
        asm("v_lshrrev_b32 %0, %1, %2" : "=v"(tmp) : "n"(shift), "v"(w));
        asm("v_and_b32 %0, 15, %1" : "=v"(nib) : "v"(tmp));
    }
    return float(int(nib) - 8);
}

template<int S> DEV void q40(const U* words, const U*, const float* scale,
                             float* out, int steps, int i) {
    float acc[8] = {};
    float d = scale[i];
    auto consume = [&](U w) {
        // Keep all eight channels live, so no nibble can be optimized out.
        #define CHANNEL(k) acc[k] += centered<S,k>(w) * d
        CHANNEL(0); CHANNEL(1); CHANNEL(2); CHANNEL(3);
        CHANNEL(4); CHANNEL(5); CHANNEL(6); CHANNEL(7);
        #undef CHANNEL
    };
    stream_words(words, steps, i, consume);
    #pragma unroll
    for (int k = 0; k < 8; ++k) out[k*N+i] = acc[k];
}

#define KERNEL(name, fn, s) \
extern "C" __global__ void name(const U* w, const U* q, const float* scale, float* out, int steps) { \
    fn<s>(w, q, scale, out, steps, blockIdx.x * Threads + threadIdx.x); \
}
KERNEL(A0, iq4, 0)
KERNEL(A1, iq4, 1)
KERNEL(A2, iq4, 2)
KERNEL(A3, iq4, 3)
KERNEL(B0, q40, 0)
KERNEL(B1, q40, 1)
KERNEL(B2, q40, 2)
KERNEL(B3, q40, 3)

using Kernel = decltype(&A0);
constexpr Kernel kernels[] = {A0,A1,A2,A3,B0,B1,B2,B3};

struct Buffer {
    std::vector<U> host;
    U *base;
    explicit Buffer(int size) : host(size + 2*Guard, Canary) {
        HIP(hipMalloc(&base, host.size()*4));
    }
    ~Buffer() { HIP(hipFree(base)); }
    U* data() { return base + Guard; }
    void upload() { HIP(hipMemcpy(base, host.data(), host.size()*4, hipMemcpyHostToDevice)); }
    void read(std::ifstream& f) {
        f.read(reinterpret_cast<char*>(host.data()+Guard), (host.size()-2*Guard)*4);
        upload();
    }
    void download() { HIP(hipMemcpy(host.data(), base, host.size()*4, hipMemcpyDeviceToHost)); }
    void check_input() {
        auto expected = host;
        download();
        if (host != expected) { fprintf(stderr, "input changed\n"); exit(3); }
    }
};

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    HIP(hipSetDevice(0));
    hipDeviceProp_t prop{};
    HIP(hipGetDeviceProperties(&prop, 0));
    char bus[32];
    HIP(hipDeviceGetPCIBusId(bus, sizeof bus, 0));
    std::string mode(argv[1]);
    if (mode == "info") {
        printf("%s|%s|%s\n", prop.name, prop.gcnArchName, bus);
        return 0;
    }
    if (argc < 4) return 1;
    int id = std::stoi(argv[2]);
    if (id < 0 || id >= 8) return 1;
    Buffer w(N*Steps), q(2*N), scale(N), out(id < 4 ? N : 8*N);
    std::ifstream input(argv[3], std::ios::binary);
    input.exceptions(std::ios::failbit | std::ios::badbit);
    w.read(input);
    q.read(input);
    scale.read(input);
    auto launch = [&](int k, int steps) {
        hipLaunchKernelGGL(kernels[k], dim3(N/Threads), dim3(Threads), 0, 0,
                           w.data(), q.data(), (float*)scale.data(), (float*)out.data(), steps);
    };
    if (mode == "check") {
        if (argc != 5) return 1;
        std::ofstream file(argv[4], std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        for (int trial = 0; trial < (id < 4 ? 11 : 3); ++trial) {
            if (trial == 2) {
                for (int i = 0; i < N; ++i) w.host[Guard+4*i] &= 0xffffu;
                w.upload();
            }
            if (trial == 3) { input.seekg(0); w.read(input); }
            if (trial >= 3) {
                // One-hot signed Q8 inputs test each lookup byte in isolation.
                for (int k = 0; k < 2; ++k) {
                    U value = k == (trial-3)/4 ? 1u << (8*((trial-3)%4)) : 0;
                    std::fill_n(q.host.begin()+Guard+k*N, N, value);
                }
                q.upload();
            }
            std::fill_n(out.host.begin()+Guard, out.host.size()-2*Guard, Poison);
            out.upload();
            launch(id, trial == 1 ? Steps : 1);
            HIP(hipGetLastError());
            out.download();
            file.write(reinterpret_cast<char*>(out.host.data()), out.host.size()*4);
            w.check_input(); q.check_input(); scale.check_input();
        }
        file.close();
    } else if (mode == "profile") {
        for (int k = 0; k < 5; ++k) {
            launch(id & 4, Steps);
            launch(id, Steps);
        }
    } else if (mode == "abba") {
        if (argc != 7 || !(id % 4)) return 1;
        std::string hw(argv[4]);
        int rounds = std::stoi(argv[5]), batch = std::stoi(argv[6]);
        hipEvent_t start, stop;
        HIP(hipEventCreate(&start));
        HIP(hipEventCreate(&stop));
        auto sensor = [&](const char* name) {
            long value;
            if (!(std::ifstream(hw + "/" + name) >> value)) exit(4);
            return value;
        };
        using namespace std::chrono;
        long clock_hz = 0;
        auto time_batch = [&](int k) {
            HIP(hipEventRecord(start));
            for (int j = 0; j < batch; ++j) launch(k, Steps);
            HIP(hipEventRecord(stop));
            // Sample while the event interval is active. An idle reading
            // after synchronization can reflect host-side sensor latency.
            HIP(hipEventSynchronize(start));
            std::this_thread::sleep_for(milliseconds(2));
            clock_hz = sensor("freq1_input");
            if (hipEventQuery(stop) != hipErrorNotReady) clock_hz = 0;
            HIP(hipEventSynchronize(stop));
            HIP(hipGetLastError());
            float ms;
            HIP(hipEventElapsedTime(&ms, start, stop));
            return ms;
        };
        auto until = steady_clock::now() + milliseconds(450);
        do { time_batch(id & 4); time_batch(id); } while (steady_clock::now() < until);
        for (int r = 0; r < rounds; ++r) {
            for (int k : {id & 4, id, id, id & 4}) {
                auto before = sensor("temp2_input");
                float ms = time_batch(k);
                printf("%d %d %.9g %ld %ld %ld\n", r, k, ms, before,
                       sensor("temp2_input"), clock_hz);
            }
        }
        HIP(hipEventDestroy(start));
        HIP(hipEventDestroy(stop));
    } else return 1;
    HIP(hipGetLastError());
    HIP(hipDeviceSynchronize());
}
