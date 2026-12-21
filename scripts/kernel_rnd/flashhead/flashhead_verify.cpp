// CLI verifier for flashhead_cpu.hpp. Prints one JSON object to stdout.
//   flashhead_verify validate DIR
//   flashhead_verify stage1   DIR HIDDEN.npy P            (HIDDEN: f32 [q,dim])
//   flashhead_verify full     DIR HIDDEN.npy LM.npy P     (LM: f32 [vocab,dim])
//   flashhead_verify bench    DIR P                       (1 thread, synthetic lm_head/hidden)
// DIR holds centroids_int8.npy, centroid_scales_f32.npy, cluster_index_i32.npy.
#include "flashhead_cpu.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

using namespace flashhead;

struct Npy {
  std::vector<char> data;
  std::vector<int64_t> shape;
  std::string descr;
  const char* ptr() const { return data.data(); }
};

static Npy load_npy(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
  std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (b.size() < 10 || std::memcmp(b.data(), "\x93NUMPY", 6) != 0) { std::fprintf(stderr, "bad npy %s\n", path.c_str()); std::exit(2); }
  int major = b[6];
  size_t hlen, off;
  if (major == 1) { hlen = (uint8_t)b[8] | ((uint8_t)b[9] << 8); off = 10; }
  else { hlen = (uint8_t)b[8] | ((uint8_t)b[9] << 8) | ((uint8_t)b[10] << 16) | ((size_t)(uint8_t)b[11] << 24); off = 12; }
  std::string h(b.data() + off, hlen);
  Npy n;
  size_t p = h.find("'descr'"); p = h.find('\'', p + 7); size_t q = h.find('\'', p + 1);
  n.descr = h.substr(p + 1, q - p - 1);
  if (h.find("'fortran_order': False") == std::string::npos) { std::fprintf(stderr, "fortran order unsupported\n"); std::exit(2); }
  p = h.find('(', h.find("'shape'")); q = h.find(')', p);
  std::string s = h.substr(p + 1, q - p - 1);
  for (size_t i = 0; i < s.size();) {
    if (isdigit((unsigned char)s[i])) { size_t e; n.shape.push_back(std::stoll(s.substr(i), &e)); i += e; } else ++i;
  }
  n.data.assign(b.begin() + off + hlen, b.end());
  return n;
}

struct Loaded {
  Npy cen, sc, ci;
  FlashHeadIndex idx;
};
static void load_index(const std::string& dir, Loaded& L) {
  L.cen = load_npy(dir + "/centroids_int8.npy");
  L.sc = load_npy(dir + "/centroid_scales_f32.npy");
  L.ci = load_npy(dir + "/cluster_index_i32.npy");
  if (L.cen.descr != "|i1" || L.sc.descr != "<f4" || L.ci.descr != "<i4" || L.cen.shape.size() != 2 || L.ci.shape.size() != 2 ||
      L.sc.shape.size() != 1 || L.cen.shape[0] != L.ci.shape[0] || L.sc.shape[0] != L.cen.shape[0]) {
    std::fprintf(stderr, "unexpected dtype/shape\n"); std::exit(2);
  }
  L.idx = FlashHeadIndex(L.cen.shape[0], L.ci.shape[1], L.cen.shape[1], (const int8_t*)L.cen.ptr(),
                         (const float*)L.sc.ptr(), (const int32_t*)L.ci.ptr());
}

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static bool close(float a, float b) { return std::fabs(a - b) <= 1e-4f * std::max(1.f, std::max(std::fabs(a), std::fabs(b))); }

static void print_head(const Loaded& L, bool perm) {
  std::printf("{\"permutation_ok\":%s,\"n_clusters\":%lld,\"cluster_size\":%lld,\"dim\":%lld,\"vocab_size\":%lld",
              perm ? "true" : "false", (long long)L.idx.n_clusters, (long long)L.idx.cluster_size,
              (long long)L.idx.dim, (long long)L.idx.vocab_size);
}

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: see header comment\n"); return 2; }
  std::string cmd = argv[1];
  Loaded L;
  load_index(argv[2], L);
  const FlashHeadIndex& idx = L.idx;
  bool perm = validate_permutation(idx);
  if (cmd == "validate") { print_head(L, perm); std::printf("}\n"); return 0; }

  if (cmd == "stage1" || cmd == "full") {
    bool full = cmd == "full";
    Npy hid = load_npy(argv[3]);
    Npy lm;
    if (full) lm = load_npy(argv[4]);
    int64_t P = std::atoll(argv[full ? 5 : 4]);
    if (hid.descr != "<f4" || hid.shape.size() != 2 || hid.shape[1] != idx.dim) { std::fprintf(stderr, "bad hidden\n"); return 2; }
    if (full && (lm.descr != "<f4" || lm.shape.size() != 2 || lm.shape[0] != idx.vocab_size || lm.shape[1] != idx.dim)) { std::fprintf(stderr, "bad lm_head\n"); return 2; }
    if (!perm) { print_head(L, perm); std::printf(",\"parity_ok\":false}\n"); return 1; }
    int64_t Q = hid.shape[0];
    const float* H = (const float*)hid.ptr();
    bool parity = true;
    double s1 = 0;
    std::string clusters = "[", res = "[";
    for (int64_t q = 0; q < Q; ++q) {
      const float* h = H + q * idx.dim;
      std::vector<int32_t> ids(P), ids2(P);
      std::vector<float> sc(P), sc2(P);
      double t0 = now_ms();
      int64_t p = flashhead_stage1_topk(idx, h, P, ids.data(), sc.data(), true);
      s1 += now_ms() - t0;
      flashhead_stage1_topk(idx, h, P, ids2.data(), sc2.data(), false);
      for (int64_t i = 0; i < p; ++i) parity = parity && close(sc[i], sc2[i]);
      // id order may differ only at near-ties between SIMD and scalar; compare as sets
      std::vector<int32_t> a(ids.begin(), ids.begin() + p), b(ids2.begin(), ids2.begin() + p);
      std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
      parity = parity && a == b;
      clusters += (q ? "," : "") + std::string("[");
      for (int64_t i = 0; i < p; ++i) clusters += (i ? "," : "") + std::to_string(ids[i]);
      clusters += "]";
      if (full) {
        std::vector<int32_t> tk(p * idx.cluster_size);
        std::vector<float> lg(p * idx.cluster_size);
        auto r = flashhead_stage2_gather_argmax(idx, (const float*)lm.ptr(), h, ids.data(), p, tk.data(), lg.data(), true);
        auto r2 = flashhead_stage2_gather_argmax(idx, (const float*)lm.ptr(), h, ids.data(), p, nullptr, nullptr, false);
        parity = parity && close(r.second, r2.second);
        char buf[96];
        std::snprintf(buf, sizeof buf, "%s{\"best_token\":%d,\"best_logit\":%.9g}", q ? "," : "", r.first, r.second);
        res += buf;
      }
    }
    print_head(L, perm);
    std::printf(",\"top_p\":%lld,\"queries\":%lld,\"stage1_ms\":%.4f,\"stage1_top_clusters\":%s]", (long long)P, (long long)Q, s1, clusters.c_str());
    if (full) std::printf(",\"stage2_results\":%s]", res.c_str());
    std::printf(",\"parity_ok\":%s}\n", parity ? "true" : "false");
    return parity ? 0 : 1;
  }

  if (cmd == "bench") {
    int64_t P = std::atoll(argv[3]);
    int64_t D = idx.dim, V = idx.vocab_size;
    std::vector<float> h(D), lm((size_t)V * D);
    uint64_t st = 88172645463325252ull;
    auto rnd = [&]() { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return (float)((st >> 40) & 0xffff) / 32768.f - 1.f; };
    for (auto& x : h) x = rnd();
    for (auto& x : lm) x = rnd();
    std::vector<int32_t> ids(P);
    std::vector<float> sc(P), logits(V);
    volatile float sink = 0;
    auto s1_ms = [&]() { double t = now_ms(); flashhead_stage1_topk(idx, h.data(), P, ids.data(), sc.data()); return now_ms() - t; };
    auto s2_ms = [&]() { double t = now_ms(); auto r = flashhead_stage2_gather_argmax(idx, lm.data(), h.data(), ids.data(), P); sink = r.second; return now_ms() - t; };
    auto full_ms = [&]() {
      double t = now_ms(); int32_t bt = 0; float bl = -1e30f;
      for (int64_t v = 0; v < V; ++v) { float l = dot_f32(lm.data() + v * D, h.data(), D); logits[v] = l; if (l > bl) { bl = l; bt = (int32_t)v; } }
      sink = bl + bt; return now_ms() - t; };
    s1_ms(); s2_ms(); full_ms();  // warm
    double a = 1e30, b = 1e30, c = 1e30;
    for (int r = 0; r < 5; ++r) { a = std::min(a, s1_ms()); b = std::min(b, s2_ms()); c = std::min(c, full_ms()); }
    print_head(L, perm);
    std::printf(",\"top_p\":%lld,\"threads\":1,\"stage1_ms\":%.3f,\"stage2_ms\":%.3f,\"flashhead_total_ms\":%.3f,\"full_gemv_ms\":%.3f,\"speedup\":%.2f}\n",
                (long long)P, a, b, a + b, c, c / (a + b));
    return 0;
  }
  std::fprintf(stderr, "unknown cmd\n");
  return 2;
}
