// SPDX-License-Identifier: Apache-2.0
//
// QUANT-FITQ2-ZEN5-DECODE-BENCH-1: FITQ 2.0 (~3 bpw, fq3) AVX-512 VNNI GEMV vs the real ggml CPU
// kernels for Q4_K, IQ3_S (the IQ3_XS ftype base type), IQ3_XXS and EXL3_3 (MUL_MAT graphs on the
// linked libggml-cpu). Emits a PII-clean JSON receipt with a GO/NO_GO gate for
// COLAB-FITQ2-QWEN4-CALIB-PILOT-1.
//
// usage: fitq2_zen5_bench [--threads N] [--shapes KxN,...] [--iters I] [--warmup W] [--min-ws-mb M]
//                         [--baselines q4_K,iq3_s,iq3_xxs,exl3_3|none] [--code fq3] [--json PATH]
//                         [--quick] [--no-objdump] [--ggml-lib PATH]
//        fitq2_zen5_bench --gate-eval key=value,...   (evaluate the gate rule on supplied metrics)

#include "fitq2_zen5.h"

#include "ggml.h"
#include "ggml-cpu.h"

#include <linux/perf_event.h>
#include <omp.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

extern "C" {
bool ggml_cpu_exl3_supports(const struct ggml_tensor * op);
const char * ggml_cpu_exl3_isa(void);
}

#ifndef FITQ2_BUILD_FLAGS
#define FITQ2_BUILD_FLAGS "unknown"
#endif

namespace {

// ------------------------------------------------------------------ JSON helpers (<= 6 decimals)

std::string jnum(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6f", v);
    std::string s(buf);
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    if (s == "-0") s = "0";
    return s;
}
std::string jint(long long v) { return std::to_string(v); }
std::string jbool(bool b) { return b ? "true" : "false"; }
std::string jstr(const std::string & s) {
    std::string o = "\"";
    for (char ch : s) {
        if (ch == '"' || ch == '\\') { o += '\\'; o += ch; }
        else if ((unsigned char) ch < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", ch); o += b; }
        else o += ch;
    }
    return o + "\"";
}
std::string jopt(double v, bool have) { return have ? jnum(v) : "null"; }

// ------------------------------------------------------------------ perf counters (user-mode, own thread)

struct PerfCounters {
    int fd_ins = -1, fd_cyc = -1;
    static int open_one(uint64_t config) {
        perf_event_attr pe;
        std::memset(&pe, 0, sizeof(pe));
        pe.type = PERF_TYPE_HARDWARE;
        pe.size = sizeof(pe);
        pe.config = config;
        pe.disabled = 1;
        pe.exclude_kernel = 1;
        pe.exclude_hv = 1;
        return (int) syscall(__NR_perf_event_open, &pe, 0, -1, -1, 0);
    }
    PerfCounters() {
        fd_ins = open_one(PERF_COUNT_HW_INSTRUCTIONS);
        fd_cyc = open_one(PERF_COUNT_HW_CPU_CYCLES);
    }
    ~PerfCounters() {
        if (fd_ins >= 0) close(fd_ins);
        if (fd_cyc >= 0) close(fd_cyc);
    }
    bool ok() const { return fd_ins >= 0; }
    void start() {
        for (int fd : { fd_ins, fd_cyc }) {
            if (fd >= 0) { ioctl(fd, PERF_EVENT_IOC_RESET, 0); ioctl(fd, PERF_EVENT_IOC_ENABLE, 0); }
        }
    }
    void stop(long long & ins, long long & cyc) {
        ins = cyc = -1;
        for (int fd : { fd_ins, fd_cyc }) {
            if (fd >= 0) ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
        }
        long long v = 0;
        if (fd_ins >= 0 && read(fd_ins, &v, sizeof(v)) == (ssize_t) sizeof(v)) ins = v;
        if (fd_cyc >= 0 && read(fd_cyc, &v, sizeof(v)) == (ssize_t) sizeof(v)) cyc = v;
    }
};

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Timing {
    double median_us = NAN, min_us = NAN, mean_us = NAN;
    long long ins = -1, cyc = -1;
    int iters = 0;
};

// runs fn(i) warmup + iters times, per-iteration wall clock; perf counters around the timed loop
template <typename F>
Timing time_it(F && fn, int warmup, int iters, bool count_perf) {
    for (int i = 0; i < warmup; ++i) fn(i);
    std::vector<double> t(iters);
    PerfCounters * pc = count_perf ? new PerfCounters() : nullptr;
    if (pc) pc->start();
    for (int i = 0; i < iters; ++i) {
        const double t0 = now_us();
        fn(warmup + i);
        t[i] = now_us() - t0;
    }
    Timing r;
    if (pc) { pc->stop(r.ins, r.cyc); delete pc; }
    std::vector<double> s = t;
    std::sort(s.begin(), s.end());
    r.median_us = s[s.size() / 2];
    r.min_us = s.front();
    double sum = 0;
    for (double v : t) sum += v;
    r.mean_us = sum / iters;
    r.iters = iters;
    return r;
}

// ------------------------------------------------------------------ objdump static loop analysis

struct StaticLoop {
    bool found = false;
    std::string symbol;
    long long loop_insns = 0, vpdpbusd = 0, weights_per_iter = 0;
    double insn_per_weight = NAN;
    std::string method;
};

struct Insn { unsigned long addr; std::string mnem, ops; };

// innermost loops (backward branches) that contain a VNNI/maddubs dot; take the one with the most
// dot instructions. weights/iter = 64 per zmm vpdpbusd/vpmaddubsw, 32 per ymm (heuristic for ggml).
StaticLoop analyze_symbol(const std::string & file, const std::string & sym_substr, const std::string & sym_exact) {
    StaticLoop res;
    std::string dis = "objdump -d --no-show-raw-insn -C '" + file + "' 2>/dev/null";
    FILE * p = popen(dis.c_str(), "r");
    if (!p) return res;
    std::vector<Insn> ins;
    bool in = false;
    char line[4096];
    while (std::fgets(line, sizeof(line), p)) {
        std::string l(line);
        if (!l.empty() && l.back() == '\n') l.pop_back();
        if (l.size() > 18 && l.find(">:") != std::string::npos && l[0] != ' ') {
            const size_t lt = l.find('<'), gt = l.rfind(">:");
            const std::string name = (lt != std::string::npos && gt != std::string::npos) ? l.substr(lt + 1, gt - lt - 1) : "";
            const bool match = sym_exact.empty() ? name.find(sym_substr) != std::string::npos : name == sym_exact;
            if (in && !match) break;
            in = match;
            if (in) res.symbol = name;
            continue;
        }
        if (!in) continue;
        const size_t colon = l.find(':');
        if (colon == std::string::npos) continue;
        Insn x;
        x.addr = std::strtoul(l.substr(0, colon).c_str(), nullptr, 16);
        std::string rest = l.substr(colon + 1);
        const size_t a = rest.find_first_not_of(" \t");
        if (a == std::string::npos) continue;
        rest = rest.substr(a);
        const size_t sp = rest.find_first_of(" \t");
        x.mnem = sp == std::string::npos ? rest : rest.substr(0, sp);
        x.ops = sp == std::string::npos ? "" : rest.substr(sp);
        if (x.mnem.empty() || x.mnem == "nop" || x.mnem.rfind("nop", 0) == 0 || x.mnem == "cs" || x.mnem == "data16") continue;
        ins.push_back(x);
    }
    pclose(p);
    if (ins.empty()) return res;
    auto is_dot = [](const Insn & x) {
        return x.mnem.rfind("vpdpbusd", 0) == 0 || x.mnem.rfind("vpmaddubsw", 0) == 0;
    };
    auto dot_weights = [](const Insn & x) -> int {
        const bool zmm = x.ops.find("zmm") != std::string::npos;
        const bool ymm = x.ops.find("ymm") != std::string::npos;
        return zmm ? 64 : ymm ? 32 : 16;
    };
    struct L { size_t lo, hi; long long dots, w; };
    std::vector<L> loops;
    for (size_t i = 0; i < ins.size(); ++i) {
        if (ins[i].mnem[0] != 'j') continue;
        const unsigned long tgt = std::strtoul(ins[i].ops.c_str(), nullptr, 16);
        if (tgt == 0 || tgt > ins[i].addr) continue;
        size_t lo = i;
        while (lo > 0 && ins[lo].addr > tgt) --lo;
        if (ins[lo].addr != tgt) continue;
        L lp{ lo, i, 0, 0 };
        for (size_t k = lo; k <= i; ++k) if (is_dot(ins[k])) { lp.dots++; lp.w += dot_weights(ins[k]); }
        if (lp.dots > 0) loops.push_back(lp);
    }
    const L * best = nullptr;
    for (const auto & lp : loops) {
        bool innermost = true;
        for (const auto & o : loops) {
            if (&o != &lp && o.lo >= lp.lo && o.hi <= lp.hi && (o.hi - o.lo) < (lp.hi - lp.lo)) { innermost = false; break; }
        }
        if (!innermost) continue;
        if (!best || lp.dots > best->dots || (lp.dots == best->dots && (lp.hi - lp.lo) < (best->hi - best->lo))) best = &lp;
    }
    if (!best) return res;
    res.found = true;
    res.loop_insns = (long long) (best->hi - best->lo + 1);
    res.vpdpbusd = best->dots;
    res.weights_per_iter = best->w;
    res.insn_per_weight = double(res.loop_insns) / double(res.weights_per_iter);
    res.method = "objdump innermost backward-branch loop with most u8xs8 dot insns; weights/iter = 64 per zmm dot";
    return res;
}

std::string static_json(const StaticLoop & s) {
    if (!s.found) return "{\"found\":false}";
    return "{\"found\":true,\"symbol\":" + jstr(s.symbol) + ",\"loop_insns\":" + jint(s.loop_insns) +
           ",\"dot_insns\":" + jint(s.vpdpbusd) + ",\"weights_per_iter\":" + jint(s.weights_per_iter) +
           ",\"insn_per_weight\":" + jnum(s.insn_per_weight) + ",\"method\":" + jstr(s.method) + "}";
}

// ------------------------------------------------------------------ gate rule

struct GateInputs {
    bool parity_bit_exact = false;   // q bytes + y bits + int32 acc identity, all shapes
    double fitq_ipw = NAN;           // dynamic insn/weight, FITQ fq3 kernel, 1T
    double exl3_ipw = NAN;           // dynamic insn/weight, EXL3_3 MUL_MAT, 1T
    double speedup_vs_exl3 = NAN;    // geomean over shapes of exl3_us / fitq_e2e_us, 1T
    double speedup_vs_iq3 = NAN;     // geomean of best(iq3_s, iq3_xxs)_us / fitq_e2e_us, 1T
    double speedup_vs_q4k = NAN;     // informative
    int threads = 1;
};

struct GateCheck { std::string name; bool pass; double value; double threshold; std::string cmp; };

// GO iff: G1 parity bit-exact; G2 decode-op advantage >= 2x vs EXL3 (w0a actionable c);
//         G3 FITQ 1T e2e latency not slower than EXL3_3 (geomean >= 1.0);
//         G4 FITQ 1T e2e latency within 10% of the best IQ3 baseline (geomean >= 0.9).
// Missing metrics fail their check. provisional = threads < 48 (48T Nodes 2+3 run still pending).
const double kG2MaxIpwRatio = 0.5, kG3MinSpeedupExl3 = 1.0, kG4MinSpeedupIq3 = 0.9;

std::string gate_json(const GateInputs & g) {
    std::vector<GateCheck> c;
    c.push_back({ "G1_parity_bit_exact", g.parity_bit_exact, g.parity_bit_exact ? 1.0 : 0.0, 1.0, "==" });
    const double ratio = (std::isfinite(g.fitq_ipw) && std::isfinite(g.exl3_ipw) && g.exl3_ipw > 0) ? g.fitq_ipw / g.exl3_ipw : NAN;
    c.push_back({ "G2_insn_per_weight_ratio_vs_exl3", std::isfinite(ratio) && ratio <= kG2MaxIpwRatio, ratio, kG2MaxIpwRatio, "<=" });
    c.push_back({ "G3_speedup_1t_vs_exl3_3", std::isfinite(g.speedup_vs_exl3) && g.speedup_vs_exl3 >= kG3MinSpeedupExl3, g.speedup_vs_exl3, kG3MinSpeedupExl3, ">=" });
    c.push_back({ "G4_speedup_1t_vs_best_iq3", std::isfinite(g.speedup_vs_iq3) && g.speedup_vs_iq3 >= kG4MinSpeedupIq3, g.speedup_vs_iq3, kG4MinSpeedupIq3, ">=" });
    bool all = true;
    std::string checks = "[", reasons = "[";
    bool first_r = true;
    for (size_t i = 0; i < c.size(); ++i) {
        all = all && c[i].pass;
        checks += std::string(i ? "," : "") + "{\"name\":" + jstr(c[i].name) + ",\"pass\":" + jbool(c[i].pass) +
                  ",\"value\":" + jnum(c[i].value) + ",\"threshold\":" + jnum(c[i].threshold) + ",\"cmp\":" + jstr(c[i].cmp) + "}";
        if (!c[i].pass) {
            reasons += std::string(first_r ? "" : ",") + jstr(c[i].name + (std::isfinite(c[i].value) ? " failed" : " missing metric"));
            first_r = false;
        }
    }
    checks += "]";
    reasons += "]";
    return "{\"verdict\":" + jstr(all ? "GO" : "NO_GO") + ",\"target\":\"COLAB-FITQ2-QWEN4-CALIB-PILOT-1\"" +
           ",\"provisional\":" + jbool(g.threads < 48) + ",\"threads\":" + jint(g.threads) +
           ",\"informative_speedup_1t_vs_q4_K\":" + jnum(g.speedup_vs_q4k) +
           ",\"checks\":" + checks + ",\"reasons\":" + reasons +
           ",\"rule\":\"GO iff G1 bit-exact parity AND G2 fitq/exl3 insn-per-weight <= 0.5 AND G3 1T e2e geomean speedup vs EXL3_3 >= 1.0 AND G4 1T e2e geomean speedup vs best IQ3 >= 0.9; provisional while threads < 48\"}";
}

int gate_eval_cli(const std::string & spec) {
    GateInputs g;
    std::stringstream ss(spec);
    std::string kv;
    while (std::getline(ss, kv, ',')) {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        const double d = (v == "nan" || v == "null") ? NAN : std::atof(v.c_str());
        if (k == "parity") g.parity_bit_exact = (v == "1" || v == "true");
        else if (k == "fitq_ipw") g.fitq_ipw = d;
        else if (k == "exl3_ipw") g.exl3_ipw = d;
        else if (k == "s_exl3") g.speedup_vs_exl3 = d;
        else if (k == "s_iq3") g.speedup_vs_iq3 = d;
        else if (k == "s_q4k") g.speedup_vs_q4k = d;
        else if (k == "threads") g.threads = std::atoi(v.c_str());
        else { std::fprintf(stderr, "unknown gate key %s\n", k.c_str()); return 2; }
    }
    std::printf("%s\n", gate_json(g).c_str());
    return 0;
}

// ------------------------------------------------------------------ data generation

struct Shape { int K, N; };

std::vector<Shape> parse_shapes(const std::string & s) {
    std::vector<Shape> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        const size_t x = tok.find('x');
        if (x == std::string::npos) continue;
        out.push_back({ std::atoi(tok.substr(0, x).c_str()), std::atoi(tok.substr(x + 1).c_str()) });
    }
    return out;
}

void * aligned_bytes(size_t n) {
    void * p = nullptr;
    if (posix_memalign(&p, 64, (n + 127) & ~size_t(63)) != 0) return nullptr;
    std::memset(p, 0, (n + 127) & ~size_t(63));
    return p;
}

// ------------------------------------------------------------------ FITQ arm

struct Measure {
    std::string kernel;
    int threads = 1;
    Timing t;
    double bytes = 0, weights = 0;
};

std::string measure_json(const Measure & m) {
    const double us = m.t.median_us;
    const bool have_perf = m.t.ins >= 0 && m.t.iters > 0;
    const double ipw = have_perf ? double(m.t.ins) / (double(m.t.iters) * m.weights) : NAN;
    const double cpw = (m.t.cyc >= 0 && m.t.iters > 0) ? double(m.t.cyc) / (double(m.t.iters) * m.weights) : NAN;
    return "{\"threads\":" + jint(m.threads) + ",\"latency_us_median\":" + jnum(us) + ",\"latency_us_min\":" + jnum(m.t.min_us) +
           ",\"latency_us_mean\":" + jnum(m.t.mean_us) + ",\"iters\":" + jint(m.t.iters) +
           ",\"packed_gbps\":" + jnum(m.bytes / us / 1e3) + ",\"dequant_equiv_gbps\":" + jnum(m.weights * 2.0 / us / 1e3) +
           ",\"gweights_per_s\":" + jnum(m.weights / us / 1e3) +
           ",\"insn_per_weight\":" + jopt(ipw, have_perf && m.threads == 1) +
           ",\"cycles_per_weight\":" + jopt(cpw, std::isfinite(cpw) && m.threads == 1) + "}";
}

struct ParityResult {
    long long tiles = 0, q_mismatch = 0, y_mismatch = 0, acc_max_abs_diff = 0, outputs = 0;
    double rel_l2_vs_f64 = 0, rel_l2_no_centre = 0;
    bool ok = true;
};

struct FitqArm {
    const fitq2_code * c;
    int K, N, copies;
    size_t words_per_copy;
    std::vector<uint32_t *> streams;
    std::vector<float> s_row, x;
    std::vector<uint32_t> sign_in, sign_out;
    std::vector<int8_t> a;
    std::vector<float> scale, xr, y, yr;
    std::vector<int32_t> sum_a;
    float unit;
};

void fitq_setup(FitqArm & f, const fitq2_code * c, int K, int N, double min_ws_bytes, uint64_t seed) {
    f.c = c; f.K = K; f.N = N;
    f.words_per_copy = size_t(K / 16) * size_t(N / 16) * size_t(c->W);
    const double bytes = double(f.words_per_copy) * 4.0;
    f.copies = std::max(1, std::min(64, int(std::ceil(min_ws_bytes / bytes))));
    for (int r = 0; r < f.copies; ++r) {
        uint32_t * s = (uint32_t *) aligned_bytes(f.words_per_copy * 4 + 256);
        for (size_t t = 0; t < size_t(K / 16) * size_t(N / 16); ++t) {
            fitq2_random_ring(c, 256, seed + 0x9E37ull * (r + 1) + t * 0x100000001B3ull, s + t * c->W);
        }
        f.streams.push_back(s);
    }
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);
    f.s_row.resize(N);
    for (auto & v : f.s_row) v = ud(rng) * 0.02f;
    f.x.resize(K);
    for (auto & v : f.x) v = nd(rng);
    f.sign_in.resize(K / 32 + 1);
    f.sign_out.resize(N / 32 + 1);
    for (auto & v : f.sign_in) v = rng();
    for (auto & v : f.sign_out) v = rng();
    f.a.resize(K);
    f.scale.resize(K / 128);
    f.sum_a.resize(K / 128);
    f.xr.resize(K);
    f.y.resize(N);
    f.yr.resize(N);
    f.unit = fitq2_u32_to_f32(c->unit_u32);
}

ParityResult fitq_parity(FitqArm & f) {
    ParityResult p;
    const int K = f.K, N = f.N, nBlk = K / 128;
    // activations: rotation model + normative A8 (SIMD vs scalar oracle must agree bit for bit)
    std::vector<float> xs(f.x), xv(f.x);
    fitq2_rotate128_ref(xs.data(), K, f.sign_in.data());
    fitq2_rotate128_avx512(xv.data(), K, f.sign_in.data());
    std::vector<int8_t> a_ref(K), a_simd(K);
    std::vector<float> sc_ref(nBlk), sc_simd(nBlk);
    std::vector<int32_t> sa_ref(nBlk), sa_simd(nBlk);
    fitq2_quantize_a8_ref(xs.data(), K, a_ref.data(), sc_ref.data(), sa_ref.data());
    fitq2_quantize_a8_avx512(xv.data(), K, a_simd.data(), sc_simd.data(), sa_simd.data());
    if (std::memcmp(xs.data(), xv.data(), K * 4) != 0 || a_ref != a_simd || sa_ref != sa_simd ||
        std::memcmp(sc_ref.data(), sc_simd.data(), nBlk * 4) != 0) {
        p.ok = false;
    }
    // per-tile q bytes
    const uint32_t * s0 = f.streams[0];
    uint8_t q1[256], q2[256];
    const size_t ntiles = size_t(K / 16) * size_t(N / 16);
    for (size_t t = 0; t < ntiles; ++t) {
        fitq2_decode_ring_ref(f.c, s0 + t * f.c->W, 256, q1);
        if (fitq2_decode_tile_avx512(f.c, s0 + t * f.c->W, q2) != 0) { p.ok = false; break; }
        for (int i = 0; i < 256; ++i) p.q_mismatch += q1[i] != q2[i];
        p.tiles++;
    }
    // exact int32 accumulator identity
    std::vector<int32_t> acc_r(size_t(N) * nBlk), acc_s(size_t(N) * nBlk);
    fitq2_gemv_acc_ref(f.c, s0, N, K, a_ref.data(), acc_r.data());
    fitq2_gemv_acc_avx512(f.c, s0, N, K, a_ref.data(), acc_s.data());
    for (size_t i = 0; i < acc_r.size(); ++i) {
        p.acc_max_abs_diff = std::max(p.acc_max_abs_diff, (long long) std::llabs((long long) acc_r[i] - acc_s[i]));
    }
    // factored-centre epilogue, FP32 bits
    std::vector<float> yr(N), ys(N), yn(N);
    std::vector<double> yd(N);
    fitq2_gemv_ref(f.c, s0, N, K, a_ref.data(), sc_ref.data(), sa_ref.data(), f.s_row.data(), f.unit, yr.data());
    fitq2_gemv_avx512(f.c, s0, N, K, a_ref.data(), sc_ref.data(), sa_ref.data(), f.s_row.data(), f.unit, ys.data());
    fitq2_gemv_ref_no_centre(f.c, s0, N, K, a_ref.data(), sc_ref.data(), f.s_row.data(), f.unit, yn.data());
    fitq2_gemv_dequant_f64(f.c, s0, N, K, a_ref.data(), sc_ref.data(), f.s_row.data(), f.unit, yd.data());
    double num = 0, den = 0, numn = 0;
    for (int r = 0; r < N; ++r) {
        p.y_mismatch += fitq2_f32_to_u32(yr[r]) != fitq2_f32_to_u32(ys[r]);
        num += (double(ys[r]) - yd[r]) * (double(ys[r]) - yd[r]);
        numn += (double(yn[r]) - yd[r]) * (double(yn[r]) - yd[r]);
        den += yd[r] * yd[r];
    }
    p.outputs = N;
    p.rel_l2_vs_f64 = std::sqrt(num / std::max(den, 1e-300));
    p.rel_l2_no_centre = std::sqrt(numn / std::max(den, 1e-300));
    if (p.q_mismatch || p.y_mismatch || p.acc_max_abs_diff) p.ok = false;
    return p;
}

void fitq_kernel_call(FitqArm & f, int copy, int threads, float corr) {
    const int nNB = f.N / 16;
    const uint32_t * s = f.streams[copy % f.copies];
    if (threads <= 1) {
        fitq2_gemv_avx512_range(f.c, s, f.N, f.K, f.a.data(), f.scale.data(), corr, f.s_row.data(), f.unit, f.y.data(), 0, nNB);
        return;
    }
#pragma omp parallel num_threads(threads)
    {
        const int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        // split in units of 4 tiles so every thread runs the NB=4 main path
        const int units = (nNB + 3) / 4;
        const int u0 = int((long long) units * tid / nt), u1 = int((long long) units * (tid + 1) / nt);
        const int nb0 = std::min(nNB, 4 * u0), nb1 = std::min(nNB, 4 * u1);
        if (nb1 > nb0) {
            fitq2_gemv_avx512_range(f.c, s, f.N, f.K, f.a.data(), f.scale.data(), corr, f.s_row.data(), f.unit, f.y.data(), nb0, nb1);
        }
    }
}

void fitq_e2e_call(FitqArm & f, int copy, int threads) {
    std::memcpy(f.xr.data(), f.x.data(), size_t(f.K) * 4);
    fitq2_rotate128_avx512(f.xr.data(), f.K, f.sign_in.data());
    fitq2_quantize_a8_avx512(f.xr.data(), f.K, f.a.data(), f.scale.data(), f.sum_a.data());
    const float corr = fitq2_centre_corr(f.scale.data(), f.sum_a.data(), f.K / 128);
    fitq_kernel_call(f, copy, threads, corr);
    fitq2_rotate128_avx512(f.y.data(), f.N, f.sign_out.data());
}

// ------------------------------------------------------------------ ggml arms

struct GgmlArm {
    std::string name;
    ggml_type type;
    ggml_context * ctx = nullptr;
    std::vector<ggml_cgraph *> graphs;
    std::vector<ggml_tensor *> outs;
    ggml_tensor * xt = nullptr;
    double bytes_per_copy = 0;
    int copies = 1;
    bool ok = false;
    std::string err;
};

bool ggml_setup(GgmlArm & g, int K, int N, double min_ws_bytes, uint64_t seed) {
    (void) seed;
    const bool exl3 = g.type == GGML_TYPE_EXL3_3;
    const size_t row_bytes = ggml_row_size(g.type, K);
    g.bytes_per_copy = double(row_bytes) * N;
    g.copies = std::max(1, std::min(64, int(std::ceil(min_ws_bytes / g.bytes_per_copy))));
    const size_t mem = size_t(g.bytes_per_copy) * g.copies + size_t(K + N) * 8 * g.copies + size_t(N) * 4 * g.copies +
                       size_t(K) * 8 + size_t(g.copies) * 64 * 1024 + 64 * 1024 * 1024;
    ggml_init_params ip = { mem, nullptr, false };
    g.ctx = ggml_init(ip);
    if (!g.ctx) { g.err = "ggml_init failed"; return false; }
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::normal_distribution<float> nd(0.f, 1.f);
    g.xt = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, 1);
    for (int i = 0; i < K; ++i) ((float *) g.xt->data)[i] = nd(rng);
    // quantize a 64-row block once (row-independent block formats) and replicate it
    std::vector<uint8_t> proto;
    if (!exl3) {
        const int prow = std::min(N, 64);
        std::vector<float> src(size_t(prow) * K);
        for (auto & v : src) v = nd(rng) * 0.02f;
        proto.resize(row_bytes * prow);
        ggml_quantize_chunk(g.type, src.data(), proto.data(), 0, prow, K, nullptr);
    }
    for (int r = 0; r < g.copies; ++r) {
        ggml_tensor * w = ggml_new_tensor_2d(g.ctx, g.type, K, N);
        uint8_t * wd = (uint8_t *) w->data;
        if (exl3) {
            for (size_t i = 0; i < ggml_nbytes(w); i += 4) {
                const uint32_t v = rng();
                std::memcpy(wd + i, &v, std::min<size_t>(4, ggml_nbytes(w) - i));
            }
        } else {
            for (size_t off = 0; off < ggml_nbytes(w); off += proto.size()) {
                std::memcpy(wd + off, proto.data(), std::min(proto.size(), ggml_nbytes(w) - off));
            }
        }
        ggml_tensor * out = ggml_mul_mat(g.ctx, w, g.xt);
        if (exl3) {
            ggml_tensor * suh = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F16, K);
            ggml_tensor * svh = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F16, N);
            std::uniform_real_distribution<float> ud(0.5f, 1.5f);
            for (int i = 0; i < K; ++i) ((ggml_fp16_t *) suh->data)[i] = ggml_fp32_to_fp16((rng() & 1 ? -1.f : 1.f) * 0.012f * ud(rng));
            for (int i = 0; i < N; ++i) ((ggml_fp16_t *) svh->data)[i] = ggml_fp32_to_fp16((rng() & 1 ? -1.f : 1.f) * ud(rng));
            out->src[2] = svh;
            out->src[3] = suh;
            if (!ggml_cpu_exl3_supports(out)) { g.err = "ggml_cpu_exl3_supports=false"; return false; }
        }
        ggml_cgraph * gf = ggml_new_graph(g.ctx);
        ggml_build_forward_expand(gf, out);
        g.graphs.push_back(gf);
        g.outs.push_back(out);
    }
    g.ok = true;
    return true;
}

struct GgmlRunner {
    ggml_threadpool * tp = nullptr;
    std::vector<uint8_t> work;
    int threads = 1;
    explicit GgmlRunner(int n) : threads(n) {
        ggml_threadpool_params p = ggml_threadpool_params_default(n);
        tp = ggml_threadpool_new(&p);
    }
    ~GgmlRunner() { if (tp) ggml_threadpool_free(tp); }
    bool run(ggml_cgraph * gf) {
        ggml_cplan plan = ggml_graph_plan(gf, threads, tp);
        if (work.size() < plan.work_size + 64) work.resize(plan.work_size + 64);
        plan.work_data = work.data();
        return ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS;
    }
};

std::string cpu_model() {
    FILE * f = std::fopen("/proc/cpuinfo", "r");
    if (!f) return "unknown";
    char line[512];
    std::string m = "unknown";
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "model name", 10) == 0) {
            const char * c = std::strchr(line, ':');
            if (c) { m = c + 1; while (!m.empty() && (m.front() == ' ')) m.erase(m.begin()); while (!m.empty() && (m.back() == '\n' || m.back() == ' ')) m.pop_back(); }
            break;
        }
    }
    std::fclose(f);
    return m;
}

int allowed_cpus() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return -1;
    return CPU_COUNT(&set);
}

std::string basename_of(const std::string & p) {
    const size_t s = p.rfind('/');
    return s == std::string::npos ? p : p.substr(s + 1);
}

double geomean(const std::vector<double> & v) {
    if (v.empty()) return NAN;
    double s = 0;
    for (double x : v) { if (!(x > 0)) return NAN; s += std::log(x); }
    return std::exp(s / double(v.size()));
}

} // namespace

int main(int argc, char ** argv) {
    int threads = 1, iters = 50, warmup = 5;
    double min_ws_mb = 256;
    std::string shapes_s = "2048x2048,2048x4096,2048x5120,5120x2304,5120x5120";
    std::string baselines_s = "q4_K,iq3_s,iq3_xxs,exl3_3";
    std::string code_s = "fq3", json_path, ggml_lib;
    bool do_objdump = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--iters") iters = std::atoi(next().c_str());
        else if (a == "--warmup") warmup = std::atoi(next().c_str());
        else if (a == "--min-ws-mb") min_ws_mb = std::atof(next().c_str());
        else if (a == "--shapes") shapes_s = next();
        else if (a == "--baselines") baselines_s = next();
        else if (a == "--code") code_s = next();
        else if (a == "--json") json_path = next();
        else if (a == "--ggml-lib") ggml_lib = next();
        else if (a == "--no-objdump") do_objdump = false;
        else if (a == "--quick") { shapes_s = "2048x2048"; iters = 10; warmup = 2; min_ws_mb = 0; }
        else if (a == "--gate-eval") return gate_eval_cli(next());
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (threads < 1 || iters < 1 || warmup < 0) { std::fprintf(stderr, "bad threads/iters/warmup\n"); return 2; }
    const fitq2_code * code = fitq2_code_by_name(code_s.c_str());
    if (!code || !fitq2_avx512_supported(code)) {
        std::fprintf(stderr, "code %s unknown or not AVX-512 supported (fq2, fq3, fq4, fq6)\n", code_s.c_str());
        return 2;
    }
    const std::vector<Shape> shapes = parse_shapes(shapes_s);
    for (const auto & s : shapes) {
        if (s.K <= 0 || s.N <= 0 || s.K % 256 || s.N % 128) { std::fprintf(stderr, "shape %dx%d: need K%%256==0, N%%128==0\n", s.K, s.N); return 2; }
    }
    struct BL { std::string name; ggml_type type; double bpw; };
    std::vector<BL> bls;
    {
        std::stringstream ss(baselines_s);
        std::string t;
        while (std::getline(ss, t, ',')) {
            if (t == "none" || t.empty()) continue;
            if (t == "q4_K") bls.push_back({ t, GGML_TYPE_Q4_K, 4.5 });
            else if (t == "iq3_s") bls.push_back({ t, GGML_TYPE_IQ3_S, 3.4375 });
            else if (t == "iq3_xxs") bls.push_back({ t, GGML_TYPE_IQ3_XXS, 3.0625 });
            else if (t == "exl3_3") bls.push_back({ t, GGML_TYPE_EXL3_3, 3.0 });
            else { std::fprintf(stderr, "unknown baseline %s\n", t.c_str()); return 2; }
        }
    }
    ggml_cpu_init();
    const double min_ws = min_ws_mb * 1024.0 * 1024.0;
    const double fitq_bpw = 32.0 * code->W / 256.0;

    std::vector<int> tcounts = { 1 };
    if (threads > 1) tcounts.push_back(threads);

    std::string results = "[";
    bool first_res = true;
    bool parity_all = true;
    std::string parity_json = "[";
    std::map<std::string, std::vector<double>> sp_1t;           // baseline -> fitq-e2e speedups (1T)
    std::map<std::string, std::vector<double>> ipw_1t;          // kernel -> insn/weight (1T)
    std::vector<double> sp_iq3_best;

    for (size_t si = 0; si < shapes.size(); ++si) {
        const Shape sh = shapes[si];
        const double weights = double(sh.K) * sh.N;
        FitqArm f;
        fitq_setup(f, code, sh.K, sh.N, min_ws, 1234 + si);
        const ParityResult pr = fitq_parity(f);
        parity_all = parity_all && pr.ok;
        parity_json += std::string(si ? "," : "") + "{\"K\":" + jint(sh.K) + ",\"N\":" + jint(sh.N) +
                       ",\"tiles\":" + jint(pr.tiles) + ",\"q_bytes\":" + jint(pr.tiles * 256) + ",\"q_mismatch\":" + jint(pr.q_mismatch) +
                       ",\"acc_int32_max_abs_diff\":" + jint(pr.acc_max_abs_diff) + ",\"y_outputs\":" + jint(pr.outputs) +
                       ",\"y_bit_mismatch\":" + jint(pr.y_mismatch) + ",\"rel_l2_vs_f64_dequant\":" + jnum(pr.rel_l2_vs_f64) +
                       ",\"rel_l2_dropped_centre_control\":" + jnum(pr.rel_l2_no_centre) + ",\"bit_exact\":" + jbool(pr.ok) + "}";

        // prepare activations once for the kernel-only arm
        std::memcpy(f.xr.data(), f.x.data(), size_t(sh.K) * 4);
        fitq2_rotate128_avx512(f.xr.data(), sh.K, f.sign_in.data());
        fitq2_quantize_a8_avx512(f.xr.data(), sh.K, f.a.data(), f.scale.data(), f.sum_a.data());
        const float corr = fitq2_centre_corr(f.scale.data(), f.sum_a.data(), sh.K / 128);

        std::map<int, double> fitq_e2e_us;
        std::string fk = "[", fe = "[";
        for (size_t ti = 0; ti < tcounts.size(); ++ti) {
            const int T = tcounts[ti];
            Measure mk, me;
            mk.kernel = "fitq2_" + code_s + "_kernel"; me.kernel = "fitq2_" + code_s + "_e2e";
            mk.threads = me.threads = T;
            mk.bytes = me.bytes = double(f.words_per_copy) * 4.0;
            mk.weights = me.weights = weights;
            mk.t = time_it([&](int i) { fitq_kernel_call(f, i, T, corr); }, warmup, iters, T == 1);
            me.t = time_it([&](int i) { fitq_e2e_call(f, i, T); }, warmup, iters, T == 1);
            fitq_e2e_us[T] = me.t.median_us;
            if (T == 1 && mk.t.ins >= 0) ipw_1t["fitq2_" + code_s + "_kernel"].push_back(double(mk.t.ins) / (double(iters) * weights));
            if (T == 1 && me.t.ins >= 0) ipw_1t["fitq2_" + code_s + "_e2e"].push_back(double(me.t.ins) / (double(iters) * weights));
            fk += std::string(ti ? "," : "") + measure_json(mk);
            fe += std::string(ti ? "," : "") + measure_json(me);
            std::fprintf(stderr, "[fitq2 %s] K=%d N=%d T=%d kernel %.2f us e2e %.2f us (copies %d)\n", code_s.c_str(), sh.K, sh.N, T,
                         mk.t.median_us, me.t.median_us, f.copies);
        }
        fk += "]"; fe += "]";
        const std::string shp = "{\"K\":" + jint(sh.K) + ",\"N\":" + jint(sh.N) + "}";
        results += std::string(first_res ? "" : ",") + "{\"shape\":" + shp + ",\"kernel\":" + jstr("fitq2_" + code_s + "_kernel") +
                   ",\"bpw\":" + jnum(fitq_bpw) + ",\"packed_bytes\":" + jint((long long) f.words_per_copy * 4) + ",\"copies\":" + jint(f.copies) +
                   ",\"scope\":\"A8 activations ready; vpermb+vpmulld decode, vpdpbusd, factored-centre epilogue\",\"runs\":" + fk + "}";
        first_res = false;
        results += ",{\"shape\":" + shp + ",\"kernel\":" + jstr("fitq2_" + code_s + "_e2e") + ",\"bpw\":" + jnum(fitq_bpw) +
                   ",\"packed_bytes\":" + jint((long long) f.words_per_copy * 4) + ",\"copies\":" + jint(f.copies) +
                   ",\"scope\":\"rot_in H128 + normative A8 + GEMV + rot_out H128\",\"runs\":" + fe + "}";
        for (auto * s : f.streams) std::free(s);

        double best_iq3 = NAN;
        for (const auto & b : bls) {
            GgmlArm g;
            g.name = b.name;
            g.type = b.type;
            if (!ggml_setup(g, sh.K, sh.N, min_ws, 99 + si)) {
                std::fprintf(stderr, "[%s] setup failed: %s\n", b.name.c_str(), g.err.c_str());
                results += ",{\"shape\":" + shp + ",\"kernel\":" + jstr(b.name) + ",\"error\":" + jstr(g.err) + "}";
                if (g.ctx) ggml_free(g.ctx);
                continue;
            }
            std::string runs = "[";
            for (size_t ti = 0; ti < tcounts.size(); ++ti) {
                const int T = tcounts[ti];
                GgmlRunner runner(T);
                Measure m;
                m.kernel = b.name;
                m.threads = T;
                m.bytes = g.bytes_per_copy;
                m.weights = weights;
                bool ok = true;
                m.t = time_it([&](int i) { ok = runner.run(g.graphs[i % g.copies]) && ok; }, warmup, iters, T == 1);
                if (!ok) std::fprintf(stderr, "[%s] graph compute failed\n", b.name.c_str());
                if (T == 1) {
                    sp_1t[b.name].push_back(m.t.median_us / fitq_e2e_us[1]);
                    if (m.t.ins >= 0) ipw_1t[b.name].push_back(double(m.t.ins) / (double(iters) * weights));
                    if (b.name == "iq3_s" || b.name == "iq3_xxs") best_iq3 = std::isfinite(best_iq3) ? std::min(best_iq3, m.t.median_us) : m.t.median_us;
                }
                runs += std::string(ti ? "," : "") + measure_json(m);
                std::fprintf(stderr, "[%s] K=%d N=%d T=%d %.2f us (copies %d)\n", b.name.c_str(), sh.K, sh.N, T, m.t.median_us, g.copies);
            }
            runs += "]";
            results += ",{\"shape\":" + shp + ",\"kernel\":" + jstr(b.name) + ",\"bpw\":" + jnum(b.bpw) +
                       ",\"packed_bytes\":" + jint((long long) g.bytes_per_copy) + ",\"copies\":" + jint(g.copies) +
                       ",\"scope\":" + jstr(b.type == GGML_TYPE_EXL3_3 ? "ggml MUL_MAT (EXL3 executor incl. suh/svh H128, isa " + std::string(ggml_cpu_exl3_isa()) + ")"
                                                                       : "ggml MUL_MAT (Q8_K activation quantize + vec_dot)") +
                       ",\"runs\":" + runs + "}";
            ggml_free(g.ctx);
        }
        if (std::isfinite(best_iq3)) sp_iq3_best.push_back(best_iq3 / fitq_e2e_us[1]);
    }
    results += "]";
    parity_json += "]";

    // static instruction counts
    std::string static_s = "{}";
    if (do_objdump) {
        std::string self = "/proc/self/exe";
        char buf[4096];
        const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
        if (n > 0) { buf[n] = 0; self = buf; }
        static_s = "{\"fitq2_" + code_s + "\":" + static_json(analyze_symbol(self, "", "fitq2_gemv_core_" + code_s));
        if (!ggml_lib.empty()) {
            static_s += ",\"q4_K\":" + static_json(analyze_symbol(ggml_lib, "", "ggml_vec_dot_q4_K_q8_K"));
            static_s += ",\"iq3_s\":" + static_json(analyze_symbol(ggml_lib, "", "ggml_vec_dot_iq3_s_q8_K"));
            static_s += ",\"iq3_xxs\":" + static_json(analyze_symbol(ggml_lib, "", "ggml_vec_dot_iq3_xxs_q8_K"));
            static_s += ",\"exl3_3\":" + static_json(analyze_symbol(ggml_lib, "gemv_band_simd<1, 3, false>", ""));
        }
        static_s += "}";
    }

    // summary + gate
    GateInputs gi;
    gi.parity_bit_exact = parity_all;
    gi.threads = std::min(threads, allowed_cpus());  // effective parallelism: oversubscribed runs stay provisional
    auto mean = [](const std::vector<double> & v) { if (v.empty()) return double(NAN); double s = 0; for (double x : v) s += x; return s / double(v.size()); };
    gi.fitq_ipw = mean(ipw_1t["fitq2_" + code_s + "_kernel"]);
    gi.exl3_ipw = mean(ipw_1t["exl3_3"]);
    gi.speedup_vs_exl3 = geomean(sp_1t["exl3_3"]);
    gi.speedup_vs_iq3 = geomean(sp_iq3_best);
    gi.speedup_vs_q4k = geomean(sp_1t["q4_K"]);
    std::string summary = "{\"geomean_speedup_1t_fitq_e2e_vs\":{";
    bool fs = true;
    for (const auto & kv : sp_1t) { summary += std::string(fs ? "" : ",") + jstr(kv.first) + ":" + jnum(geomean(kv.second)); fs = false; }
    summary += "},\"mean_insn_per_weight_1t\":{";
    fs = true;
    for (const auto & kv : ipw_1t) { summary += std::string(fs ? "" : ",") + jstr(kv.first) + ":" + jnum(mean(kv.second)); fs = false; }
    summary += "}}";

    char kbuf[256];
    std::snprintf(kbuf, sizeof(kbuf), "[\"0x%08X\",\"0x%08X\",\"0x%08X\",\"0x%08X\"],\"K1\":[\"0x%08X\",\"0x%08X\",\"0x%08X\",\"0x%08X\"]",
                  FITQ2_K0[0], FITQ2_K0[1], FITQ2_K0[2], FITQ2_K0[3], FITQ2_K1[0], FITQ2_K1[1], FITQ2_K1[2], FITQ2_K1[3]);
    std::string shapes_j = "[";
    for (size_t i = 0; i < shapes.size(); ++i) shapes_j += std::string(i ? "," : "") + "[" + jint(shapes[i].K) + "," + jint(shapes[i].N) + "]";
    shapes_j += "]";
    std::string bl_j = "[";
    for (size_t i = 0; i < bls.size(); ++i) bl_j += std::string(i ? "," : "") + jstr(bls[i].name);
    bl_j += "]";
    PerfCounters probe;
    const std::string json =
        "{\"schema\":\"fitq2_zen5_decode_bench/v1\",\"task_id\":\"QUANT-FITQ2-ZEN5-DECODE-BENCH-1\"" +
        std::string(",\"spec\":{\"format\":\"FITQ 2.0\",\"sections\":[\"2\",\"2.1\",\"2.2\",\"3\",\"4\"],\"K0\":") + kbuf +
        ",\"code\":" + jstr(code_s) + ",\"centre\":" + jnum(code->centre) + ",\"unit_hex\":" + jstr([&] { char b[16]; std::snprintf(b, sizeof(b), "0x%08X", code->unit_u32); return std::string(b); }()) + "}" +
        ",\"build\":{\"compiler\":" + jstr(std::string("gcc ") + __VERSION__) + ",\"flags\":" + jstr(FITQ2_BUILD_FLAGS) +
        ",\"avx512_vnni_vbmi\":" + jbool(fitq2_avx512_compiled() != 0) + ",\"ggml_lib\":" + jstr(basename_of(ggml_lib)) + "}" +
        ",\"host\":{\"cpu_model\":" + jstr(cpu_model()) + ",\"allowed_cpus\":" + jint(allowed_cpus()) + ",\"perf_counters\":" + jbool(probe.ok()) + "}" +
        ",\"config\":{\"code\":" + jstr(code_s) + ",\"bpw\":" + jnum(fitq_bpw) + ",\"threads\":" + jint(threads) + ",\"iters\":" + jint(iters) +
        ",\"warmup\":" + jint(warmup) + ",\"min_working_set_mb\":" + jnum(min_ws_mb) + ",\"shapes_KxN\":" + shapes_j + ",\"baselines\":" + bl_j + "}" +
        ",\"parity\":{\"bit_exact\":" + jbool(parity_all) + ",\"per_shape\":" + parity_json + "}" +
        ",\"static_insn\":" + static_s + ",\"results\":" + results + ",\"summary\":" + summary + ",\"gate\":" + gate_json(gi) + "}";
    if (!json_path.empty()) {
        FILE * o = std::fopen(json_path.c_str(), "w");
        if (!o) { std::fprintf(stderr, "cannot write %s: %s\n", json_path.c_str(), std::strerror(errno)); return 1; }
        std::fputs(json.c_str(), o);
        std::fputc('\n', o);
        std::fclose(o);
    } else {
        std::printf("%s\n", json.c_str());
    }
    return parity_all ? 0 : 3;
}
