// AKX-ASSAY-HIP-REPLAY-AND-TAX-OBJECTIVE-1 Surface 1: fresh-process HIP-graph replay verifier for ONE fixture kernel.
// Build: /opt/rocm/bin/hipcc -O2 --offload-arch=gfx90a -o hip_replay_verify_driver hip_replay_verify_driver.hip
// Run (MI210 window only):
//   hip_replay_verify_driver --hsaco <path> --kernel <name> [--rows 1,4,32] [--cols 256] [--replays 3] [--alpha 1.25]
//     [--beta -0.5] [--tol 1e-5] [--max-vram-delta-mib 256] [--max-local-mem-bytes 0] [--extra-vram-alloc-mib 0]
//     [--poison-leak-mib 0] [--out-json <path>]
// Per (rows, view, capture_mode) case the fixed device buffers are re-uploaded with a distinct seed before each replay;
// the output buffer is zeroed once before replay 0 and then left alone, so stale-accumulation bugs show up.
// Stdout: progress-free; the LAST line is the receipt JSON (schema epyc.akx.hip_replay_verify.v1). rc 0 PASS, 1 FAIL, 3 HIP error.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <unistd.h>
#include <string>
#include <vector>

static const uint32_t GUARD_PAT = 0x3F2A55AAu, PAD_PAT = 0x7FC01337u;
static const int GUARD = 64, OFFSET = 17, IN_PAD = 37, OUT_PAD = 41, BLOCK = 256;
static const double DEFAULT_LEAK_TOL_MIB = 16.0;  // graph/exec internal pool tolerance; real leaks exceed this

[[noreturn]] static void die(const char *what, const char *detail = "") {
  printf("{\"schema\":\"epyc.akx.hip_replay_verify.v1\",\"passed\":false,\"verdict\":\"FAIL\",\"failure_reasons\":[\"DRIVER_ERROR\"],\"error\":\"%s %s\"}\n", what, detail);
  fflush(stdout);
  exit(3);
}
#define HIPCHK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) die(#x, hipGetErrorString(e_)); } while (0)

// ---- SHA-256 (compact) -------------------------------------------------------------------------------------------
struct Sha256 {
  uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  uint8_t buf[64]; size_t n = 0; uint64_t total = 0;
  static uint32_t rr(uint32_t x, int k) { return (x >> k) | (x << (32 - k)); }
  void block(const uint8_t *p) {
    static const uint32_t K[64] = {
      0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
      0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
      0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
      0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = (uint32_t)p[4*i] << 24 | (uint32_t)p[4*i+1] << 16 | (uint32_t)p[4*i+2] << 8 | p[4*i+3];
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rr(w[i-15], 7) ^ rr(w[i-15], 18) ^ (w[i-15] >> 3), s1 = rr(w[i-2], 17) ^ rr(w[i-2], 19) ^ (w[i-2] >> 10);
      w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t t1 = hh + (rr(e, 6) ^ rr(e, 11) ^ rr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
      uint32_t t2 = (rr(a, 2) ^ rr(a, 13) ^ rr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  void update(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data; total += len;
    while (len) { size_t k = 64 - n < len ? 64 - n : len; memcpy(buf + n, p, k); n += k; p += k; len -= k; if (n == 64) { block(buf); n = 0; } }
  }
  std::string hex() {
    uint64_t bits = total * 8; uint8_t pad = 0x80; update(&pad, 1); pad = 0;
    while (n != 56) update(&pad, 1);
    uint8_t L[8]; for (int i = 0; i < 8; ++i) L[i] = (uint8_t)(bits >> (56 - 8 * i));
    update(L, 8);
    char out[65]; for (int i = 0; i < 8; ++i) snprintf(out + 8 * i, 9, "%08x", h[i]);
    return std::string(out);
  }
};

// ---- tiny JSON helpers ---------------------------------------------------------------------------------------------
static std::string jstr(const std::string &s) {
  std::string o = "\"";
  for (unsigned char ch : s) { if (ch == '"' || ch == '\\') { o += '\\'; o += (char)ch; } else if (ch < 0x20) { char t[8]; snprintf(t, 8, "\\u%04x", ch); o += t; } else o += (char)ch; }
  return o + "\"";
}
static std::string jnum(double v) { if (!std::isfinite(v)) return "null"; char t[48]; snprintf(t, 48, "%.9g", v); return t; }
static std::string jint(long long v) { return std::to_string(v); }
static std::string jbool(bool b) { return b ? "true" : "false"; }

// ---- slabs ---------------------------------------------------------------------------------------------------------
struct View { int rows, cols, stride, off; long base() const { return GUARD + off; } long total() const { return base() + (long)rows * stride + GUARD; } };

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

// guard/padding-filled slab image; data elements are 0.0f (output) or seeded values (input)
static std::vector<float> make_slab(const View &v, bool seeded, uint64_t seed) {
  std::vector<float> s((size_t)v.total(), u2f(GUARD_PAT));
  uint64_t st = 0x9E3779B97F4A7C15ull * (seed + 1) + 0x1234567ull;
  for (int r = 0; r < v.rows; ++r)
    for (int c = 0; c < v.stride; ++c) {
      float &e = s[(size_t)(v.base() + (long)r * v.stride + c)];
      if (c >= v.cols) { e = u2f(PAD_PAT); continue; }
      if (!seeded) { e = 0.0f; continue; }
      st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
      e = (float)((double)((st * 0x2545F4914F6CDD1Dull) >> 40) / 8388608.0 - 1.0) * 2.0f;
    }
  return s;
}

struct Rep {
  int idx = 0; std::string sha; float sample[4] = {0, 0, 0, 0};
  long n_el = 0, n_mismatch = 0, n_nan = 0, n_inf = 0;
  double max_abs_err = 0, rmse = 0;
  long guard_bytes = 0, padding_bytes = 0, caller_bytes = 0, caller_checked = 0, guard_checked = 0, padding_checked = 0;
};
struct Case { int rows; std::string view, mode; std::vector<Rep> reps; bool ok = true; };

struct Dev {
  hipFunction_t fn; hipStream_t stream; float *din = nullptr, *dout = nullptr; size_t cap = 0;
};

static void launch(Dev &d, const float *x, float *y, int rows, int cols, int is, int os, float alpha, float beta) {
  void *args[] = {(void *)&x, (void *)&y, (void *)&rows, (void *)&cols, (void *)&is, (void *)&os, (void *)&alpha, (void *)&beta};
  HIPCHK(hipModuleLaunchKernel(d.fn, (cols + BLOCK - 1) / BLOCK, rows, 1, BLOCK, 1, 1, 0, d.stream, args, nullptr));
}

// ---- VRAM sampling -------------------------------------------------------------------------------------------------
struct Vram { double free_mib = 0, total_mib = 0, sysfs_used_mib = -1; };
static std::string g_sysfs_path;
static std::string find_sysfs(const char *pci) {
  std::string want; for (const char *p = pci; *p; ++p) want += (char)tolower(*p);
  DIR *d = opendir("/sys/class/drm"); if (!d) return "";
  std::string found;
  while (dirent *e = readdir(d)) {
    if (strncmp(e->d_name, "card", 4) != 0 || strchr(e->d_name, '-')) continue;
    std::string dev = std::string("/sys/class/drm/") + e->d_name + "/device";
    char link[512]; ssize_t n = readlink(dev.c_str(), link, sizeof link - 1);
    std::string base = dev; if (n > 0) { link[n] = 0; const char *sl = strrchr(link, '/'); base = sl ? sl + 1 : link; } else base = "";
    if (base == want) { found = dev + "/mem_info_vram_used"; break; }
  }
  closedir(d); return found;
}
static Vram sample_vram() {
  Vram v; size_t f = 0, t = 0; HIPCHK(hipDeviceSynchronize()); HIPCHK(hipMemGetInfo(&f, &t));
  v.free_mib = f / 1048576.0; v.total_mib = t / 1048576.0;
  if (!g_sysfs_path.empty()) { FILE *fp = fopen(g_sysfs_path.c_str(), "r"); unsigned long long u; if (fp) { if (fscanf(fp, "%llu", &u) == 1) v.sysfs_used_mib = u / 1048576.0; fclose(fp); } }
  return v;
}
static std::string vram_json(const Vram &v) {
  return "{\"free_mib\":" + jnum(v.free_mib) + ",\"total_mib\":" + jnum(v.total_mib) + ",\"sysfs_used_mib\":" + jnum(v.sysfs_used_mib) + "}";
}

// ---- verification of one replay ------------------------------------------------------------------------------------
// compare `got` (device output slab copy) with the reference built from `in_img` (what was uploaded as input).
static Rep check_replay(int idx, const View &iv, const View &ov, bool aliased, const std::vector<float> &in_img,
                        const std::vector<float> &out_img0, const std::vector<float> &in_after, const std::vector<float> &out_after,
                        float alpha, float beta, double tol) {
  Rep R; R.idx = idx;
  const std::vector<float> &got = out_after;
  Sha256 sh; sh.update(got.data(), got.size() * 4); R.sha = sh.hex();
  double se = 0;
  for (int r = 0; r < ov.rows; ++r)
    for (int c = 0; c < ov.cols; ++c) {
      float x = in_img[(size_t)(iv.base() + (long)r * iv.stride + c)];
      float ref = (float)((double)alpha * (double)x + (double)beta);
      float g = got[(size_t)(ov.base() + (long)r * ov.stride + c)];
      if (R.n_el < 4) R.sample[R.n_el] = g;
      ++R.n_el;
      if (std::isnan(g)) { ++R.n_nan; ++R.n_mismatch; continue; }
      if (std::isinf(g)) { ++R.n_inf; ++R.n_mismatch; continue; }
      double e = std::fabs((double)g - (double)ref);
      if (e > R.max_abs_err) R.max_abs_err = e;
      se += e * e;
      if (e > tol * std::fmax(1.0, std::fabs((double)ref))) ++R.n_mismatch;
    }
  R.rmse = R.n_el ? std::sqrt(se / (double)R.n_el) : 0.0;
  // guard bands (everything outside the view, incl. the offset pre-gap) and inter-row padding of the OUTPUT slab,
  // compared byte-for-byte with what was uploaded (out_img0 for non-aliased, the input image for aliased)
  const std::vector<float> &exp = aliased ? in_img : out_img0;
  auto cmp_range = [&](long a, long b, long &bad, long &chk) {
    for (long i = a; i < b; ++i) { chk += 4; if (f2u(got[(size_t)i]) != f2u(exp[(size_t)i])) bad += 4; }
  };
  cmp_range(0, ov.base(), R.guard_bytes, R.guard_checked);
  cmp_range(ov.base() + (long)ov.rows * ov.stride, ov.total(), R.guard_bytes, R.guard_checked);
  for (int r = 0; r < ov.rows; ++r) cmp_range(ov.base() + (long)r * ov.stride + ov.cols, ov.base() + (long)(r + 1) * ov.stride, R.padding_bytes, R.padding_checked);
  if (!aliased) {  // the full input slab must be byte-identical to what was uploaded
    R.caller_checked = (long)in_img.size() * 4;
    for (size_t i = 0; i < in_img.size(); ++i) if (f2u(in_after[i]) != f2u(in_img[i])) R.caller_bytes += 4;
  }
  return R;
}

static std::string rep_json(const Rep &R) {
  return "{\"replay_idx\":" + jint(R.idx) + ",\"output_sha256\":" + jstr(R.sha) + ",\"output_sample\":[" + jnum(R.sample[0]) + "," + jnum(R.sample[1]) + "," +
         jnum(R.sample[2]) + "," + jnum(R.sample[3]) + "],\"n_elements\":" + jint(R.n_el) + ",\"n_mismatch\":" + jint(R.n_mismatch) + ",\"n_nan\":" + jint(R.n_nan) +
         ",\"n_inf\":" + jint(R.n_inf) + ",\"max_abs_err\":" + jnum(R.max_abs_err) + ",\"rmse\":" + jnum(R.rmse) + ",\"guard_corrupted_bytes\":" + jint(R.guard_bytes) +
         ",\"padding_corrupted_bytes\":" + jint(R.padding_bytes) + ",\"caller_input_mutated_bytes\":" + jint(R.caller_bytes) + ",\"guard_bytes_checked\":" + jint(R.guard_checked + R.padding_checked) +
         ",\"caller_bytes_checked\":" + jint(R.caller_checked) + "}";
}

static std::vector<int> parse_ints(const char *s) {
  std::vector<int> v; std::string t(s); size_t p = 0;
  while (p <= t.size()) { size_t q = t.find(',', p); if (q == std::string::npos) q = t.size(); if (q > p) v.push_back(atoi(t.substr(p, q - p).c_str())); p = q + 1; }
  return v;
}

int main(int argc, char **argv) {
  std::string hsaco, kernel, out_json; std::vector<int> rows_list = {1, 4, 32};
  int cols = 256, replays = 3; float alpha = 1.25f, beta = -0.5f; double tol = 1e-5, max_vram = 256.0, extra_mib = 0.0, leak_mib = 0.0, leak_tol = DEFAULT_LEAK_TOL_MIB; long max_local = 0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i]; auto nx = [&]() -> const char * { if (i + 1 >= argc) die("missing value for", a.c_str()); return argv[++i]; };
    if (a == "--hsaco") hsaco = nx(); else if (a == "--kernel") kernel = nx(); else if (a == "--rows") rows_list = parse_ints(nx());
    else if (a == "--cols") cols = atoi(nx()); else if (a == "--replays") replays = atoi(nx()); else if (a == "--alpha") alpha = (float)atof(nx());
    else if (a == "--beta") beta = (float)atof(nx()); else if (a == "--tol") tol = atof(nx()); else if (a == "--max-vram-delta-mib") max_vram = atof(nx());
    else if (a == "--max-local-mem-bytes") max_local = atol(nx()); else if (a == "--extra-vram-alloc-mib") extra_mib = atof(nx());
    else if (a == "--poison-leak-mib") leak_mib = atof(nx()); else if (a == "--leak-tol-mib") leak_tol = atof(nx()); else if (a == "--out-json") out_json = nx(); else die("unknown arg", a.c_str());
  }
  if (hsaco.empty() || kernel.empty() || rows_list.empty() || cols <= 0 || replays <= 0) die("bad args", "need --hsaco --kernel and positive rows/cols/replays");
  int maxrows = 0; for (int r : rows_list) { if (r <= 0) die("bad rows", ""); if (r > maxrows) maxrows = r; }

  HIPCHK(hipSetDevice(0)); HIPCHK(hipFree(nullptr));
  hipDeviceProp_t prop; HIPCHK(hipGetDeviceProperties(&prop, 0));
  char pci[64] = {0}; HIPCHK(hipDeviceGetPCIBusId(pci, sizeof pci, 0));
  g_sysfs_path = find_sysfs(pci);
  hipModule_t mod; HIPCHK(hipModuleLoad(&mod, hsaco.c_str()));
  Dev d; HIPCHK(hipModuleGetFunction(&d.fn, mod, kernel.c_str())); HIPCHK(hipStreamCreate(&d.stream));
  int a_local = 0, a_shared = 0, a_regs = 0, a_maxthr = 0;
  HIPCHK(hipFuncGetAttribute(&a_local, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, d.fn));
  HIPCHK(hipFuncGetAttribute(&a_shared, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, d.fn));
  HIPCHK(hipFuncGetAttribute(&a_regs, HIP_FUNC_ATTRIBUTE_NUM_REGS, d.fn));
  HIPCHK(hipFuncGetAttribute(&a_maxthr, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, d.fn));
  Vram v_ctx = sample_vram();

  View big{maxrows, cols, cols + OUT_PAD, OFFSET};  // upper bound for every view
  d.cap = (size_t)big.total() * 4;
  HIPCHK(hipMalloc(&d.din, d.cap)); HIPCHK(hipMalloc(&d.dout, d.cap));
  Vram v_alloc = sample_vram();

  const char *views[] = {"contiguous", "offset", "non_contiguous", "aliased_inplace"};
  const char *modes[] = {"cold", "warm"};
  std::vector<Case> cases; void *extra = nullptr; bool extra_done = false;
  Vram v_replay_start = v_alloc;
  for (int rows : rows_list)
    for (const char *view : views)
      for (const char *mode : modes) {
        std::string vs = view; bool cold = std::string(mode) == "cold";
        bool off = vs == "offset", nc = vs == "non_contiguous", al = vs == "aliased_inplace";
        View iv{rows, cols, nc ? cols + IN_PAD : cols, off ? OFFSET : 0};
        View ov{rows, cols, nc ? cols + OUT_PAD : cols, off ? OFFSET : 0};
        float *x = d.din + iv.base(), *y = al ? d.din + iv.base() : d.dout + ov.base();
        // zero_out: only before replay 0 (and after warm-ups); later replays leave y exactly as the previous replay left it
        auto upload = [&](uint64_t seed, bool zero_out, std::vector<float> &in_img, std::vector<float> &out_img0) {
          in_img = make_slab(iv, true, seed); out_img0 = make_slab(ov, false, 0);
          HIPCHK(hipMemcpy(d.din, in_img.data(), in_img.size() * 4, hipMemcpyHostToDevice));
          if (!al && zero_out) HIPCHK(hipMemcpy(d.dout, out_img0.data(), out_img0.size() * 4, hipMemcpyHostToDevice));
        };
        std::vector<float> in_img, out_img0;
        hipGraph_t graph = nullptr; hipGraphExec_t exec = nullptr;
        if (!cold) {  // warm: two direct launches before capture; y is re-zeroed afterwards
          for (int w = 0; w < 2; ++w) { upload(1000 + w, true, in_img, out_img0); launch(d, x, y, rows, cols, iv.stride, ov.stride, alpha, beta); HIPCHK(hipStreamSynchronize(d.stream)); }
        }
        upload(0, true, in_img, out_img0);
        HIPCHK(hipStreamBeginCapture(d.stream, hipStreamCaptureModeThreadLocal));
        launch(d, x, y, rows, cols, iv.stride, ov.stride, alpha, beta);
        HIPCHK(hipStreamEndCapture(d.stream, &graph));
        HIPCHK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        if (!extra_done && extra_mib > 0.0) {  // driver-growth probe: allocated between buffer alloc and the replay checkpoint
          HIPCHK(hipMalloc(&extra, (size_t)(extra_mib * 1048576.0))); HIPCHK(hipMemset(extra, 0x5A, (size_t)(extra_mib * 1048576.0))); extra_done = true;
        }
        Case cs; cs.rows = rows; cs.view = vs; cs.mode = mode;
        for (int rep = 0; rep < replays; ++rep) {
          upload((uint64_t)rep, rep == 0, in_img, out_img0);  // rewrite the SAME fixed input buffer with a new seed
          if (rep == 0) out_img0 = make_slab(ov, false, 0);
          HIPCHK(hipGraphLaunch(exec, d.stream)); HIPCHK(hipStreamSynchronize(d.stream));
          std::vector<float> in_after((size_t)iv.total()), out_after((size_t)(al ? iv.total() : ov.total()));
          HIPCHK(hipMemcpy(in_after.data(), d.din, in_after.size() * 4, hipMemcpyDeviceToHost));
          if (al) out_after = in_after; else HIPCHK(hipMemcpy(out_after.data(), d.dout, out_after.size() * 4, hipMemcpyDeviceToHost));
          Rep R = check_replay(rep, iv, ov, al, in_img, out_img0, in_after, out_after, alpha, beta, tol);
          cs.reps.push_back(R);
          if (R.n_mismatch || R.guard_bytes || R.padding_bytes || R.caller_bytes) cs.ok = false;
        }
        HIPCHK(hipGraphExecDestroy(exec)); HIPCHK(hipGraphDestroy(graph));
        cases.push_back(cs);
      }
  Vram v_replays = sample_vram();
  if (extra && leak_mib <= 0.0) { HIPCHK(hipFree(extra)); extra = nullptr; }  // else deliberately leaked
  if (extra && leak_mib > 0.0) { /* leaked on purpose: --poison-leak-mib */ }
  HIPCHK(hipFree(d.din)); HIPCHK(hipFree(d.dout)); HIPCHK(hipStreamDestroy(d.stream)); HIPCHK(hipModuleUnload(mod));
  Vram v_clean = sample_vram();

  // ---- verdict (mirrors hip_replay_harness.evaluate_single_receipt) ----
  double drv_delta = v_alloc.free_mib - v_replays.free_mib, leaked = v_ctx.free_mib - v_clean.free_mib;
  double sysfs_delta = (v_alloc.sysfs_used_mib >= 0 && v_replays.sysfs_used_mib >= 0) ? v_replays.sysfs_used_mib - v_alloc.sysfs_used_mib : std::nan("");
  std::vector<std::string> reasons; auto add = [&](const char *c) { for (auto &s : reasons) if (s == c) return; reasons.push_back(c); };
  auto bad = [](const Rep &R) { return R.n_mismatch > 0 || R.padding_bytes > 0; };
  for (const Case &cs : cases) {
    bool anybad = false, anyguard = false, anymut = false;
    for (const Rep &R : cs.reps) { anybad |= bad(R); anyguard |= R.guard_bytes > 0; anymut |= R.caller_bytes > 0; }
    bool contig_ok = true;
    for (const Case &o : cases) if (o.rows == cs.rows && o.mode == cs.mode && o.view == "contiguous") for (const Rep &R : o.reps) contig_ok &= !(bad(R) || R.guard_bytes > 0);
    if (anymut) add("CALLER_INPUT_MUTATED");
    if (anyguard) add(cs.view == "offset" || contig_ok ? "OFFSET_GUARD_CORRUPTED" : (cs.mode == "cold" ? "COLD_REPLAY_MISMATCH" : "WARM_REPLAY_MISMATCH"));
    if (anybad) {
      if (cs.view == "contiguous" || !contig_ok) add(cs.mode == "cold" ? "COLD_REPLAY_MISMATCH" : "WARM_REPLAY_MISMATCH");
      else if (cs.view == "non_contiguous") add("NONCONTIG_STRIDE_FAIL");
      else if (cs.view == "aliased_inplace") add("ALIASED_INPLACE_FAIL");
      else add("OFFSET_GUARD_CORRUPTED");
    }
  }
  if (a_local > max_local) add("LOCAL_MEM_STACK_SPILL");
  if (drv_delta > max_vram) add("DRIVER_VRAM_GROWTH_EXCEEDED");
  if (leaked > leak_tol) add("VRAM_LEAK_DETECTED");
  bool passed = reasons.empty();

  long tot = 0, pass = 0, el = 0, mm = 0, cb = 0, cbm = 0, gb = 0, gbm = 0;
  std::string cj = "[";
  for (size_t i = 0; i < cases.size(); ++i) {
    const Case &cs = cases[i]; cj += (i ? "," : ""); cj += "{\"rows\":" + jint(cs.rows) + ",\"view\":" + jstr(cs.view) + ",\"capture_mode\":" + jstr(cs.mode) + ",\"passed\":" + jbool(cs.ok) + ",\"replays\":[";
    for (size_t k = 0; k < cs.reps.size(); ++k) {
      const Rep &R = cs.reps[k]; cj += (k ? "," : "") + rep_json(R);
      ++tot; if (!bad(R) && !R.guard_bytes && !R.caller_bytes) ++pass;
      el += R.n_el; mm += R.n_mismatch; cb += R.caller_checked; cbm += R.caller_bytes; gb += R.guard_checked + R.padding_checked; gbm += R.guard_bytes + R.padding_bytes;
    }
    cj += "]}";
  }
  cj += "]";
  std::string rj = "[";
  for (size_t i = 0; i < reasons.size(); ++i) rj += (i ? "," : "") + jstr(reasons[i]);
  rj += "]";
  std::string rl = "["; for (size_t i = 0; i < rows_list.size(); ++i) rl += (i ? "," : "") + jint(rows_list[i]); rl += "]";
  std::string out = "{\"schema\":\"epyc.akx.hip_replay_verify.v1\",\"passed\":" + jbool(passed) + ",\"verdict\":" + jstr(passed ? "PASS" : "FAIL") + ",\"failure_reasons\":" + rj +
    ",\"kernel\":" + jstr(kernel) + ",\"hsaco\":" + jstr(hsaco) + ",\"device_name\":" + jstr(prop.name) + ",\"pci_bus\":" + jstr(pci) +
    ",\"params\":{\"rows\":" + rl + ",\"cols\":" + jint(cols) + ",\"replays\":" + jint(replays) + ",\"alpha\":" + jnum(alpha) + ",\"beta\":" + jnum(beta) + ",\"tol\":" + jnum(tol) +
    ",\"max_vram_delta_mib\":" + jnum(max_vram) + ",\"max_local_mem_bytes\":" + jint(max_local) + ",\"extra_vram_alloc_mib\":" + jnum(extra_mib) + ",\"poison_leak_mib\":" + jnum(leak_mib) + "}" +
    ",\"func_attributes\":{\"localSizeBytes\":" + jint(a_local) + ",\"sharedSizeBytes\":" + jint(a_shared) + ",\"numRegs\":" + jint(a_regs) + ",\"maxThreadsPerBlock\":" + jint(a_maxthr) + "}" +
    ",\"vram\":{\"post_ctx_init\":" + vram_json(v_ctx) + ",\"post_buffer_alloc\":" + vram_json(v_alloc) + ",\"post_graph_replays\":" + vram_json(v_replays) + ",\"post_cleanup\":" + vram_json(v_clean) +
    ",\"driver_vram_delta_mib\":" + jnum(drv_delta) + ",\"sysfs_delta_mib\":" + jnum(sysfs_delta) + ",\"leaked_vram_mib\":" + jnum(leaked) + ",\"leak_tol_mib\":" + jnum(leak_tol) +
    ",\"sysfs_path\":" + jstr(g_sysfs_path) + "}" +
    ",\"denominators\":{\"n_row_counts\":" + jint((long)rows_list.size()) + ",\"n_views\":4,\"n_capture_modes\":2,\"n_replays_per_case\":" + jint(replays) + ",\"total_replay_runs\":" + jint(tot) +
    ",\"passed_replay_runs\":" + jint(pass) + ",\"failed_replay_runs\":" + jint(tot - pass) + ",\"total_elements_checked\":" + jint(el) + ",\"total_element_mismatches\":" + jint(mm) +
    ",\"total_caller_bytes_checked\":" + jint(cb) + ",\"total_caller_bytes_mutated\":" + jint(cbm) + ",\"total_guard_bytes_checked\":" + jint(gb) + ",\"total_guard_bytes_corrupted\":" + jint(gbm) + "}" +
    ",\"cases\":" + cj + "}";
  if (!out_json.empty()) { FILE *fp = fopen(out_json.c_str(), "w"); if (fp) { fputs(out.c_str(), fp); fputc('\n', fp); fclose(fp); } }
  printf("%s\n", out.c_str());
  return passed ? 0 : 1;
}
