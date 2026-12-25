#include <hip/hip_runtime.h>
#include <immintrin.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

extern "C" {
void omp_set_dynamic(int);
void omp_set_num_threads(int);
int omp_get_num_threads();
}

constexpr int max_batch = 8;
constexpr int vocab = 4096;
constexpr int split_k = 16;
constexpr int iterations = 5;
using Clock = std::chrono::steady_clock;

void check(hipError_t code) {
    if (code != hipSuccess) throw std::runtime_error(hipGetErrorString(code));
}

double ms_since(Clock::time_point time) {
    return std::chrono::duration<double, std::milli>(Clock::now() - time).count();
}

struct Q8 {
    uint16_t scale;
    int8_t q[32];
};
static_assert(sizeof(Q8) == 34);

uint16_t half_bits(float value) {
    const _Float16 half = static_cast<_Float16>(value);
    uint16_t bits;
    std::memcpy(&bits, &half, sizeof(bits));
    return bits;
}

float half_value(uint16_t bits) {
    _Float16 half;
    std::memcpy(&half, &bits, sizeof(half));
    return static_cast<float>(half);
}

__device__ float device_scale(uint16_t bits) {
    const unsigned exponent = bits >> 10;
    const unsigned fraction = bits & 1023;
    return exponent ? __uint_as_float(((exponent + 112) << 23) | (fraction << 13))
                    : fraction * 0x1p-24f;
}

struct Weights {
    int d, n;
    std::vector<Q8> data;
    Weights(int d, int n) : d(d), n(n), data(size_t(3) * d / 32 * n) {}
    size_t matrix() const { return size_t(d / 32) * n; }
    size_t bytes() const { return data.size() * sizeof(Q8); }
    Q8* gate(int j) { return data.data() + size_t(j) * (d / 32); }
    Q8* up(int j) { return gate(j) + matrix(); }
    Q8* down(int group, int j) { return data.data() + 2 * matrix() + size_t(group) * n + j; }
    const Q8* gate(int j) const { return data.data() + size_t(j) * (d / 32); }
    const Q8* up(int j) const { return gate(j) + matrix(); }
    const Q8* down(int group, int j) const { return data.data() + 2 * matrix() + size_t(group) * n + j; }
};

uint32_t mix(uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

void fill(Weights& weights) {
    const size_t matrix = weights.matrix();
    const float input_scale = std::sqrt(3.0f / weights.d) / 127;
    const float down_scale = std::sqrt(3.0f / weights.n) / 127;
    #pragma omp parallel for schedule(static)
    for (size_t block = 0; block < weights.data.size(); ++block) {
        const auto seed = mix(uint32_t(block) + 71);
        const bool down = block >= 2 * matrix;
        const int neuron = down ? int((block - 2 * matrix) % weights.n)
                                : int((block % matrix) / (weights.d / 32));
        const float variation = down ? 0.6f + float(mix(neuron) & 255) / 256 : 1;
        Q8& q = weights.data[block];
        q.scale = half_bits((down ? down_scale : input_scale) * variation);
        for (int k = 0; k < 32; ++k)
            q.q[k] = int(mix(seed + k * 0x9e3779b9U) % 255) - 127;
    }
}

template<typename T>
std::vector<T> activations(const Weights& w, const std::vector<float>& input, int b) {
    std::vector<T> phi(size_t(b) * w.n);
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < w.n; ++j) {
        if constexpr (std::is_same_v<T, double>) {
            for (int t = 0; t < b; ++t) {
                double gate = 0, up = 0;
                for (int k = 0; k < w.d / 32; ++k) {
                    const Q8& g = w.gate(j)[k];
                    const Q8& u = w.up(j)[k];
                    const double gs = half_value(g.scale), us = half_value(u.scale);
                    const float* x = input.data() + size_t(t) * w.d + k * 32;
                    for (int lane = 0; lane < 32; ++lane) {
                        gate += double(x[lane]) * g.q[lane] * gs;
                        up += double(x[lane]) * u.q[lane] * us;
                    }
                }
                phi[size_t(t) * w.n + j] = gate / (1 + std::exp(-gate)) * up;
            }
        } else {
            __m512 gate[max_batch], up[max_batch];
            for (int t = 0; t < b; ++t) gate[t] = up[t] = _mm512_setzero_ps();
            for (int k = 0; k < w.d / 32; ++k) {
                const Q8& g = w.gate(j)[k];
                const Q8& u = w.up(j)[k];
                const __m512 gs = _mm512_set1_ps(half_value(g.scale));
                const __m512 us = _mm512_set1_ps(half_value(u.scale));
                for (int lane = 0; lane < 32; lane += 16) {
                    const auto gv = _mm512_mul_ps(gs, _mm512_cvtepi32_ps(
                        _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(g.q + lane)))));
                    const auto uv = _mm512_mul_ps(us, _mm512_cvtepi32_ps(
                        _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u.q + lane)))));
                    for (int t = 0; t < b; ++t) {
                        const auto x = _mm512_loadu_ps(input.data() + size_t(t) * w.d + k * 32 + lane);
                        gate[t] = _mm512_fmadd_ps(x, gv, gate[t]);
                        up[t] = _mm512_fmadd_ps(x, uv, up[t]);
                    }
                }
            }
            for (int t = 0; t < b; ++t) {
                const float g = _mm512_reduce_add_ps(gate[t]);
                phi[size_t(t) * w.n + j] = g / (1 + std::exp(-g)) * _mm512_reduce_add_ps(up[t]);
            }
        }
    }
    return phi;
}

template<typename T>
void project_down(const Weights& w, const std::vector<T>& phi, int b, T* out) {
    #pragma omp parallel for schedule(static)
    for (int group = 0; group < w.d / 32; ++group) {
        if constexpr (std::is_same_v<T, double>) {
            double sums[max_batch][32]{};
            for (int j = 0; j < w.n; ++j) {
                const Q8& block = *w.down(group, j);
                const double scale = half_value(block.scale);
                for (int t = 0; t < b; ++t) {
                    const double product = phi[size_t(t) * w.n + j] * scale;
                    for (int lane = 0; lane < 32; ++lane) sums[t][lane] += product * block.q[lane];
                }
            }
            for (int t = 0; t < b; ++t)
                std::copy_n(sums[t], 32, out + size_t(t) * w.d + group * 32);
        } else {
            __m512 low[max_batch], high[max_batch];
            for (int t = 0; t < b; ++t) low[t] = high[t] = _mm512_setzero_ps();
            // Short accumulation chains limit FP32 rounding in long residuals.
            constexpr int sum_tile = 512;
            for (int first = 0; first < w.n; first += sum_tile) {
                __m512 partial_low[max_batch], partial_high[max_batch];
                for (int t = 0; t < b; ++t)
                    partial_low[t] = partial_high[t] = _mm512_setzero_ps();
                for (int j = first; j < std::min(first + sum_tile, w.n); ++j) {
                    const Q8& block = *w.down(group, j);
                    const float scale = half_value(block.scale);
                    const auto a = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(block.q))));
                    const auto z = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(block.q + 16))));
                    for (int t = 0; t < b; ++t) {
                        const auto factor = _mm512_set1_ps(phi[size_t(t) * w.n + j] * scale);
                        partial_low[t] = _mm512_fmadd_ps(a, factor, partial_low[t]);
                        partial_high[t] = _mm512_fmadd_ps(z, factor, partial_high[t]);
                    }
                }
                for (int t = 0; t < b; ++t) {
                    low[t] = _mm512_add_ps(low[t], partial_low[t]);
                    high[t] = _mm512_add_ps(high[t], partial_high[t]);
                }
            }
            for (int t = 0; t < b; ++t) {
                _mm512_storeu_ps(out + size_t(t) * w.d + group * 32, low[t]);
                _mm512_storeu_ps(out + size_t(t) * w.d + group * 32 + 16, high[t]);
            }
        }
    }
}

void cpu_ffn(const Weights& w, const std::vector<float>& x, int b, float* out) {
    project_down(w, activations<float>(w, x, b), b, out);
}

std::vector<int> saliency(const Weights& w, const std::vector<float>& calibration) {
    const auto phi = activations<double>(w, calibration, max_batch);
    std::vector<double> scores(w.n);
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < w.n; ++j) {
        double norm = 0, expectation = 0;
        for (int group = 0; group < w.d / 32; ++group) {
            const Q8& block = *w.down(group, j);
            int squares = 0;
            for (int q : block.q) squares += q * q;
            const double scale = half_value(block.scale);
            norm += scale * scale * squares;
        }
        for (int t = 0; t < max_batch; ++t) {
            const double a = phi[size_t(t) * w.n + j];
            expectation += a * a / max_batch;
        }
        scores[j] = norm * expectation;
    }
    std::vector<int> order(w.n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    return order;
}

Weights permute(const Weights& w, const std::vector<int>& order, int first, int count) {
    Weights result(w.d, count);
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < count; ++j) {
        const int original = order[first + j];
        std::copy_n(w.gate(original), w.d / 32, result.gate(j));
        std::copy_n(w.up(original), w.d / 32, result.up(j));
    }
    #pragma omp parallel for schedule(static)
    for (int group = 0; group < w.d / 32; ++group)
        for (int j = 0; j < count; ++j)
            *result.down(group, j) = *w.down(group, order[first + j]);
    return result;
}

void verify_blocks(const Weights& original, const Weights& part,
                   const std::vector<int>& order, int first) {
    int mismatch = 0;
    #pragma omp parallel for schedule(static) reduction(|:mismatch)
    for (int j = 0; j < part.n; ++j) {
        const int source = order[first + j];
        mismatch |= std::memcmp(original.gate(source), part.gate(j), original.d / 32 * sizeof(Q8)) != 0;
        mismatch |= std::memcmp(original.up(source), part.up(j), original.d / 32 * sizeof(Q8)) != 0;
    }
    #pragma omp parallel for schedule(static) reduction(|:mismatch)
    for (int group = 0; group < original.d / 32; ++group)
        for (int j = 0; j < part.n; ++j)
            mismatch |= std::memcmp(original.down(group, order[first + j]), part.down(group, j), sizeof(Q8)) != 0;
    if (mismatch) throw std::runtime_error("permutation changed quantized weights");
}

__global__ void gpu_gate(const Q8* weights, const float* x, float* phi, int d, int n) {
    const int j = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const int blocks = d / 32;
    const Q8* gate = weights + size_t(j) * blocks;
    const Q8* up = gate + size_t(n) * blocks;
    float g = 0, u = 0;
    for (int k = lane / 32; k < blocks; k += 2) {
        const float value = x[size_t(t) * d + k * 32 + lane % 32];
        g = fmaf(value, gate[k].q[lane % 32] * device_scale(gate[k].scale), g);
        u = fmaf(value, up[k].q[lane % 32] * device_scale(up[k].scale), u);
    }
    for (int delta = 32; delta > 0; delta /= 2) {
        g += __shfl_down(g, delta, 64);
        u += __shfl_down(u, delta, 64);
    }
    if (!lane) phi[size_t(t) * n + j] = g / (1 + expf(-g)) * u;
}

__global__ void gpu_down(const Q8* weights, const float* phi, float* sums, int d, int n) {
    const int group = blockIdx.x * 2 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const int part = blockIdx.y, t = blockIdx.z;
    const Q8* down = weights + size_t(2 * (d / 32) + group) * n;
    float sum = 0;
    for (int j = n * part / split_k; j < n * (part + 1) / split_k; ++j)
        sum = fmaf(phi[size_t(t) * n + j] * device_scale(down[j].scale), down[j].q[lane], sum);
    sums[(size_t(t) * split_k + part) * d + group * 32 + lane] = sum;
}

__global__ void gpu_finalize(const float* sums, float* y, int d, bool add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    float sum = 0;
    for (int part = 0; part < split_k; ++part) sum += sums[(size_t(t) * split_k + part) * d + i];
    const size_t index = size_t(t) * d + i;
    y[index] = add ? y[index] + sum : sum;
}

__global__ void gpu_add(float* y, const float* residual, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] += residual[i];
}

template<typename T, bool pinned = false>
struct Buffer {
    T* pointer = nullptr;
    explicit Buffer(size_t count) {
        if constexpr (pinned) check(hipHostMalloc(&pointer, count * sizeof(T)));
        else check(hipMalloc(&pointer, count * sizeof(T)));
    }
    ~Buffer() { if constexpr (pinned) (void)hipHostFree(pointer); else (void)hipFree(pointer); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Stream {
    hipStream_t stream{};
    Stream() { check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking)); }
    ~Stream() { (void)hipStreamDestroy(stream); }
    operator hipStream_t() const { return stream; }
};

struct Event {
    hipEvent_t event{};
    Event() { check(hipEventCreate(&event)); }
    ~Event() { (void)hipEventDestroy(event); }
    void record(hipStream_t stream) { check(hipEventRecord(event, stream)); }
    float after(const Event& start) const {
        float elapsed = 0;
        check(hipEventElapsedTime(&elapsed, start.event, event));
        return elapsed;
    }
};

struct Gpu {
    int d;
    Stream compute, upload;
    Event begin, prefix_end, upload_begin, upload_end, finish, reduce_begin;
    std::array<Event, 24> copy_start, copy_end;
    Buffer<float> x, phi, sums, y, residual;
    Buffer<float, true> host_residual;
    Gpu(int d, int n) : d(d), x(d * max_batch), phi(n * max_batch),
        sums(d * max_batch * split_k), y(d * max_batch), residual(d * max_batch),
        host_residual(d * max_batch) {}
    size_t workspace_bytes(int n) const {
        return size_t(max_batch) * (n + (split_k + 3) * d) * sizeof(float);
    }
    void input(const std::vector<float>& input, int b) {
        check(hipMemcpy(x.pointer, input.data(), size_t(d) * b * sizeof(float), hipMemcpyHostToDevice));
    }
    void ffn(const Q8* weights, int n, int b, bool add = false) {
        gpu_gate<<<dim3(n, b), 64, 0, compute>>>(weights, x.pointer, phi.pointer, d, n);
        gpu_down<<<dim3(d / 64, split_k, b), 64, 0, compute>>>(weights, phi.pointer, sums.pointer, d, n);
        gpu_finalize<<<dim3(d / 256, b), 256, 0, compute>>>(sums.pointer, y.pointer, d, add);
        check(hipGetLastError());
    }
    void read(float* output, int b) {
        check(hipStreamSynchronize(compute));
        check(hipMemcpy(output, y.pointer, size_t(d) * b * sizeof(float), hipMemcpyDeviceToHost));
    }
};

struct Timing {
    double wall = 0, gpu = 0, prefix = 0, cpu = 0, cpu_offset = 0, copy = 0, join = 0;
    Timing& operator+=(const Timing& other) {
        wall += other.wall; gpu += other.gpu; prefix += other.prefix;
        cpu += other.cpu; cpu_offset += other.cpu_offset;
        copy += other.copy; join += other.join;
        return *this;
    }
    Timing mean(int count) const {
        return {wall/count, gpu/count, prefix/count, cpu/count, cpu_offset/count, copy/count, join/count};
    }
};

Timing mono(Gpu& gpu, const Q8* weights, int n, int b) {
    const auto start = Clock::now();
    gpu.begin.record(gpu.compute);
    gpu.ffn(weights, n, b);
    gpu.finish.record(gpu.compute);
    check(hipEventSynchronize(gpu.finish.event));
    return {ms_since(start), gpu.finish.after(gpu.begin)};
}

Timing hetero(Gpu& gpu, const Q8* prefix, int count, const Weights& residual,
              const std::vector<float>& input, int b) {
    const auto start = Clock::now();
    gpu.begin.record(gpu.compute);
    gpu.ffn(prefix, count, b);
    gpu.prefix_end.record(gpu.compute);
    const auto cpu_start = Clock::now();
    const double cpu_offset = std::chrono::duration<double, std::milli>(cpu_start - start).count();
    cpu_ffn(residual, input, b, gpu.host_residual.pointer);
    const double cpu_ms = ms_since(cpu_start);
    gpu.upload_begin.record(gpu.upload);
    check(hipMemcpyAsync(gpu.residual.pointer, gpu.host_residual.pointer,
                         size_t(gpu.d) * b * sizeof(float), hipMemcpyHostToDevice, gpu.upload));
    gpu.upload_end.record(gpu.upload);
    check(hipStreamWaitEvent(gpu.compute, gpu.upload_end.event, 0));
    gpu.reduce_begin.record(gpu.compute);
    gpu_add<<<(gpu.d * b + 255) / 256, 256, 0, gpu.compute>>>(gpu.y.pointer, gpu.residual.pointer, gpu.d * b);
    check(hipGetLastError());
    gpu.finish.record(gpu.compute);
    check(hipEventSynchronize(gpu.finish.event));
    return {ms_since(start), gpu.finish.after(gpu.begin), gpu.prefix_end.after(gpu.begin),
            cpu_ms, cpu_offset, gpu.upload_end.after(gpu.upload_begin), gpu.finish.after(gpu.reduce_begin)};
}

Timing offload(Gpu& gpu, const Q8* prefix, int count, Q8* scratch, const Q8* pinned_chunks,
               size_t chunk_blocks, int chunk_n, int chunks, int b) {
    const auto start = Clock::now();
    gpu.begin.record(gpu.compute);
    gpu.ffn(prefix, count, b);
    gpu.prefix_end.record(gpu.compute);
    // A single scratch slot is shared across chunks in the compute stream.
    for (int chunk = 0; chunk < chunks; ++chunk) {
        gpu.copy_start[chunk].record(gpu.compute);
        check(hipMemcpyAsync(scratch, pinned_chunks + chunk * chunk_blocks,
                             chunk_blocks * sizeof(Q8), hipMemcpyHostToDevice, gpu.compute));
        gpu.copy_end[chunk].record(gpu.compute);
        gpu.ffn(scratch, chunk_n, b, true);
    }
    gpu.finish.record(gpu.compute);
    check(hipEventSynchronize(gpu.finish.event));
    const double wall = ms_since(start);
    double copy = 0;
    for (int chunk = 0; chunk < chunks; ++chunk) copy += gpu.copy_end[chunk].after(gpu.copy_start[chunk]);
    return {wall, gpu.finish.after(gpu.begin), gpu.prefix_end.after(gpu.begin), 0, 0, copy};
}

std::vector<float> make_input(int d, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::vector<float> input(d * max_batch);
    for (float& x : input) x = normal(rng);
    return input;
}

template<typename T>
double max_error(const std::vector<T>& expected, const std::vector<float>& actual) {
    double error = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(expected[i]) || !std::isfinite(actual[i]))
            throw std::runtime_error("nonfinite reconstruction");
        error = std::max(error, std::abs(double(expected[i]) - actual[i]));
    }
    return error;
}

std::vector<double> probabilities(const double* logits) {
    const double peak = *std::max_element(logits, logits + vocab);
    std::vector<double> p(vocab);
    for (int i = 0; i < vocab; ++i) p[i] = std::exp((logits[i] - peak) / 0.6);
    const double total = std::accumulate(p.begin(), p.end(), 0.0);
    for (double& value : p) value /= total;
    return p;
}

std::vector<double> cdf(const std::vector<double>& p) {
    std::vector<double> dist(p.size());
    std::partial_sum(p.begin(), p.end(), dist.begin());
    dist.back() = 1;
    return dist;
}

int draw(const std::vector<double>& dist, std::mt19937_64& rng) {
    const double u = std::generate_canonical<double, 53>(rng);
    return int(std::upper_bound(dist.begin(), dist.end(), u) - dist.begin());
}

double chi2_tail_15(double chi2) {
    const double x = chi2 / 2;
    double tail = std::erfc(std::sqrt(x));
    double s = 0.5;
    for (int term = 0; term < 7; ++term, s += 1)
        if (x != 0) tail += std::exp(s * std::log(x) - x - std::lgamma(s + 1));
    return tail;
}

void sampling(int d, const std::vector<double>& reference, const std::vector<float>& prefix,
              const std::vector<float>& full) {
    constexpr int steps = 200, bins = 16, repeat = 5000;
    std::vector<double> base(size_t(3) * max_batch * vocab);
    #pragma omp parallel for schedule(static)
    for (int v = 0; v < vocab; ++v) {
        double sums[3][max_batch]{};
        for (int i = 0; i < d; ++i) {
            const double w = (double(mix(v * 131071U + i) & 65535) / 32768 - 1) / std::sqrt(d);
            for (int t = 0; t < max_batch; ++t) {
                const size_t index = size_t(t) * d + i;
                sums[0][t] += w * reference[index];
                sums[1][t] += w * prefix[index];
                sums[2][t] += w * full[index];
            }
        }
        for (int path = 0; path < 3; ++path)
            for (int t = 0; t < max_batch; ++t) base[(path * max_batch + t) * vocab + v] = sums[path][t];
    }
    std::mt19937_64 draft_rng(317), target_rng(601), baseline_rng(601);
    std::array<double, bins> expected{};
    std::array<uint64_t, bins> observed{};
    int greedy = 0, greedy_accept = 0, coupled = 0, live_accept = 0, empirical_accept = 0;
    double exact_tvd = 0, match_probability = 0, worst_logits = 0;
    for (int step = 0; step < steps; ++step) {
        double logits[3][vocab];
        const int t = step % max_batch;
        for (int v = 0; v < vocab; ++v) {
            const double bias = (double(mix(step * 65537U + v) & 65535) / 32768 - 1) * 0.2;
            for (int path = 0; path < 3; ++path)
                logits[path][v] = base[(path * max_batch + t) * vocab + v] + bias;
            worst_logits = std::max(worst_logits, std::abs(logits[0][v] - logits[2][v]));
        }
        auto top = [&](int path) { return std::max_element(logits[path], logits[path] + vocab) - logits[path]; };
        const auto greedy_draft = top(1), greedy_target = top(2);
        const bool greedy_match = greedy_draft == greedy_target;
        greedy_accept += greedy_match;
        greedy += (greedy_match ? greedy_draft : greedy_target) == top(0);
        const auto p = probabilities(logits[0]), q = probabilities(logits[1]), target = probabilities(logits[2]);
        const auto p_cdf = cdf(p), q_cdf = cdf(q), target_cdf = cdf(target);
        double tvd = 0;
        for (int v = 0; v < vocab; ++v) {
            tvd += 0.5 * std::abs(p[v] - target[v]);
            match_probability += q[v] * target[v] / steps;
            expected[v % bins] += p[v] * repeat;
        }
        exact_tvd = std::max(exact_tvd, tvd);
        for (int trial = 0; trial <= repeat; ++trial) {
            const int proposal = draw(q_cdf, draft_rng), verified = draw(target_cdf, target_rng);
            const int baseline = draw(p_cdf, baseline_rng);
            const bool accept = proposal == verified;
            const int committed = accept ? proposal : verified;
            if (trial == 0) {
                coupled += committed == baseline;
                live_accept += accept;
            } else {
                ++observed[committed % bins];
                empirical_accept += accept;
            }
        }
    }
    double chi2 = 0, tvd_bins = 0;
    for (int bin = 0; bin < bins; ++bin) {
        const double delta = observed[bin] - expected[bin];
        chi2 += delta * delta / expected[bin];
        tvd_bins += 0.5 * std::abs(delta) / (steps * repeat);
    }
    const double tail = chi2_tail_15(chi2);
    std::cout << "{\"type\":\"sampling\",\"D\":" << d << ",\"temperature\":0.6,\"steps\":" << steps
              << ",\"activation_contexts\":" << max_batch << ",\"V\":" << vocab << ",\"greedy_matches\":" << greedy
              << ",\"greedy_draft_accepts\":" << greedy_accept << ",\"coupled_target_matches\":" << coupled
              << ",\"live_draft_accepts\":" << live_accept << ",\"analytic_match_probability\":" << match_probability
              << ",\"empirical_draft_accept_rate\":" << double(empirical_accept)/(steps * repeat)
              << ",\"max_logit_error\":" << worst_logits << ",\"max_analytic_TVD\":" << exact_tvd
              << ",\"empirical_binned_TVD\":" << tvd_bins << ",\"chi2\":" << chi2
              << ",\"chi2_df\":15,\"chi2_p_asymptotic\":" << tail
              << ",\"empirical_draws\":" << steps * repeat << ",\"expected_bins\":[";
    for (int i = 0; i < bins; ++i) std::cout << (i ? "," : "") << expected[i];
    std::cout << "],\"observed_bins\":[";
    for (int i = 0; i < bins; ++i) std::cout << (i ? "," : "") << observed[i];
    std::cout << "]}\n";
    if (greedy != steps || exact_tvd > 1e-5 || tail < 0.01)
        throw std::runtime_error("sampling check failed");
}

void timing_json(const Timing& t, size_t logical, size_t pcie) {
    std::cout << "{\"wall_ms\":" << t.wall << ",\"gpu_elapsed_ms\":" << t.gpu
              << ",\"prefix_gpu_ms\":" << t.prefix << ",\"cpu_ms\":" << t.cpu
              << ",\"cpu_start_offset_ms\":" << t.cpu_offset
              << ",\"pcie_copy_event_ms\":" << t.copy << ",\"join_kernel_ms\":" << t.join
              << ",\"weight_GBps\":" << logical / (t.wall * 1e6)
              << ",\"pcie_H2D_bytes\":" << pcie << ",\"pcie_D2H_bytes\":0";
    if (t.copy > 0) std::cout << ",\"pcie_GBps\":" << pcie / (t.copy * 1e6);
    if (t.cpu > 0) {
        const double shorter = std::min(t.cpu, t.prefix);
        const double intersection = std::max(0.0, std::min(t.prefix, t.cpu_offset + t.cpu) - t.cpu_offset);
        const double union_end = std::max(t.prefix, t.cpu_offset + t.cpu);
        std::cout << ",\"overlap_efficiency_estimate\":" << intersection / shorter
                  << ",\"join_overhead_upper_estimate_ms\":" << std::max(t.copy + t.join, t.wall - union_end);
    }
    std::cout << '}';
}

void fixture(int d, int n, bool live) {
    std::cerr << "fixture D=" << d << " I=" << n << " live=" << live << '\n';
    Weights original(d, n);
    fill(original);
    const auto order = saliency(original, make_input(d, 913));
    auto sorted = order;
    std::sort(sorted.begin(), sorted.end());
    for (int j = 0; j < n; ++j)
        if (sorted[j] != j) throw std::runtime_error("invalid permutation");
    auto fp32 = make_input(d, 819);
    auto fp16 = fp32;
    for (float& value : fp16) value = half_value(half_bits(value));

    // The mono comparison has a separate allocation lifetime from the matched pair.
    std::array<std::array<Timing, 3>, 2> mono_times{};
    std::array<std::array<std::vector<float>, 3>, 2> mono_outputs;
    constexpr int batches[] = {1, 4, 8};
    if (live) {
        Gpu gpu(d, n);
        Buffer<Q8> device(original.data.size());
        check(hipMemcpy(device.pointer, original.data.data(), original.bytes(), hipMemcpyHostToDevice));
        for (int prec = 0; prec < 2; ++prec) for (int bi = 0; bi < 3; ++bi) {
            const int b = batches[bi];
            gpu.input(prec ? fp16 : fp32, b);
            mono(gpu, device.pointer, n, b);
            Timing average;
            for (int i = 0; i < 8 * iterations; ++i) average += mono(gpu, device.pointer, n, b);
            mono_times[prec][bi] = average.mean(8 * iterations);
            auto& out = mono_outputs[prec][bi];
            out.resize(size_t(d) * b);
            gpu.read(out.data(), b);
        }
    }
    for (int prec = 0; prec < 2; ++prec) {
        const auto& input = prec ? fp16 : fp32;
        std::vector<double> reference(size_t(d) * max_batch);
        project_down(original, activations<double>(original, input, max_batch), max_batch, reference.data());
        for (int quarter = 1; quarter <= 3; ++quarter) {
            const int count = quarter * n / 4, chunk_n = n / 32;
            const Weights prefix = permute(original, order, 0, count);
            const Weights residual = permute(original, order, count, n - count);
            verify_blocks(original, prefix, order, 0);
            verify_blocks(original, residual, order, count);
            const int chunks = residual.n / chunk_n;
            const size_t chunk_blocks = size_t(3) * d / 32 * chunk_n;
            auto run = [&](Gpu* gpu, Q8* device, Q8* scratch, const Q8* pinned) {
                for (int bi = 0; bi < 3; ++bi) {
                    const int b = batches[bi];
                    std::vector<float> left(size_t(d) * b), right(left.size()), combined(left.size());
                    const std::vector<double> ref(reference.begin(), reference.begin() + left.size());
                    Timing static_time, hetero_time;
                    double mono_error = 0, static_error = 0;
                    if (gpu) {
                        gpu->input(input, b);
                        gpu->ffn(device, count, b);
                        gpu->read(left.data(), b);
                        auto a = [&] { return offload(*gpu, device, count, scratch, pinned, chunk_blocks, chunk_n, chunks, b); };
                        auto h = [&] { return hetero(*gpu, device, count, residual, input, b); };
                        a();
                        h();
                        for (int cycle = 0; cycle < 2; ++cycle)
                            for (bool static_path : {true, false, false, true})
                                for (int i = 0; i < iterations; ++i)
                                    if (static_path) static_time += a();
                                    else hetero_time += h();
                        static_time = static_time.mean(4 * iterations);
                        hetero_time = hetero_time.mean(4 * iterations);
                        gpu->read(right.data(), b);
                        static_error = max_error(ref, right);
                        mono_error = max_error(ref, mono_outputs[prec][bi]);
                        h();
                        gpu->read(combined.data(), b);
                    } else {
                        cpu_ffn(prefix, input, b, left.data());
                        cpu_ffn(residual, input, b, right.data());
                        for (size_t i = 0; i < left.size(); ++i) combined[i] = left[i] + right[i];
                    }
                    const double error = max_error(ref, combined);
                    std::cout << "{\"type\":\"parity\",\"D\":" << d << ",\"I\":" << n << ",\"B\":" << b
                              << ",\"input\":\"FP" << (prec ? 16 : 32) << "\",\"prefix_ratio\":" << quarter / 4.0
                              << ",\"max_abs_error\":" << error << ",\"bit_preserved_Q8_blocks\":true";
                    if (gpu) std::cout << ",\"mono_gpu_max_abs_error\":" << mono_error
                                       << ",\"static_gpu_max_abs_error\":" << static_error;
                    std::cout << "}\n";
                    if (std::max({error, mono_error, static_error}) > 1e-5)
                        throw std::runtime_error("reconstruction exceeded 1e-5");
                    if (prec && b == 8 && quarter == 2) sampling(d, ref, left, combined);
                    if (!gpu) continue;
                    const size_t vector_bytes = size_t(d) * b * sizeof(float);
                    const auto& monolithic = mono_times[prec][bi];
                    std::cout << "{\"type\":\"benchmark\",\"D\":" << d << ",\"I\":" << n << ",\"B\":" << b
                              << ",\"input\":\"FP" << (prec ? 16 : 32) << "\",\"prefix_ratio\":" << quarter / 4.0
                              << ",\"matched_device_bytes\":" << prefix.bytes() + chunk_blocks * sizeof(Q8) + gpu->workspace_bytes(n)
                              << ",\"mono_device_bytes\":" << original.bytes() + gpu->workspace_bytes(n)
                              << ",\"mono\":";
                    timing_json(monolithic, original.bytes(), 0);
                    std::cout << ",\"static\":";
                    timing_json(static_time, original.bytes(), residual.bytes());
                    std::cout << ",\"hetero\":";
                    timing_json(hetero_time, original.bytes(), vector_bytes);
                    std::cout << ",\"cpu_residual_weight_GBps\":" << residual.bytes() / (hetero_time.cpu * 1e6)
                              << ",\"speedup_vs_static\":" << static_time.wall / hetero_time.wall
                              << ",\"speedup_vs_mono\":" << monolithic.wall / hetero_time.wall << "}\n";
                }
            };
            if (live) {
                Gpu gpu(d, n);
                Buffer<Q8> device(prefix.data.size()), scratch(chunk_blocks);
                Buffer<Q8, true> pinned(residual.data.size());
                check(hipMemcpy(device.pointer, prefix.data.data(), prefix.bytes(), hipMemcpyHostToDevice));
                for (int chunk = 0; chunk < chunks; ++chunk) {
                    const auto packed = permute(original, order, count + chunk * chunk_n, chunk_n);
                    std::memcpy(pinned.pointer + chunk * chunk_blocks, packed.data.data(), packed.bytes());
                }
                run(&gpu, device.pointer, scratch.pointer, pinned.pointer);
            } else {
                run(nullptr, nullptr, nullptr, nullptr);
            }
        }
    }
}

int main(int argc, char** argv) try {
    const bool live = argc == 2 && std::string(argv[1]) == "--live";
    if (argc != 2 || (!live && std::string(argv[1]) != "--cpu-only"))
        throw std::runtime_error("usage: instep_hetero_ffn --cpu-only | --live");
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0 || CPU_COUNT(&allowed) != 4 ||
        !CPU_ISSET(12, &allowed) || !CPU_ISSET(13, &allowed) ||
        !CPU_ISSET(14, &allowed) || !CPU_ISSET(15, &allowed))
        throw std::runtime_error("process must be restricted to CPUs 12-15");
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    int threads = 0;
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }
    if (threads != 4) throw std::runtime_error("expected four OpenMP threads");
    if (live) {
        const char* visible = std::getenv("HIP_VISIBLE_DEVICES");
        if (!visible || std::string(visible) != "1") throw std::runtime_error("HIP_VISIBLE_DEVICES must be 1");
        int devices = 0;
        check(hipGetDeviceCount(&devices));
        if (devices != 1) throw std::runtime_error("expected one visible HIP device");
        char bus_id[32]{};
        check(hipDeviceGetPCIBusId(bus_id, sizeof(bus_id), 0));
        if (std::string(bus_id) != "0000:23:00.0")
            throw std::runtime_error("visible HIP device does not match the monitored PCI BDF");
        check(hipSetDevice(0));
        hipDeviceProp_t prop{};
        check(hipGetDeviceProperties(&prop, 0));
        if (std::string(prop.gcnArchName).find("gfx90a") != 0 || std::string(prop.name).find("MI210") == std::string::npos)
            throw std::runtime_error("visible GPU is not MI210 gfx90a");
        std::cerr << prop.name << " " << prop.gcnArchName << " PCI bus " << bus_id << '\n';
    }
    std::cout << std::setprecision(12) << std::unitbuf;
    fixture(5120, 17408, live);
    fixture(8192, 28672, live);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
