"""QUANT-FITQ2-ZEN5-DECODE-BENCH-1 tests.

Oracle: the embedded C99 decoder inside _upstream_dl/check_spec_20.py (extracted as text; the
script itself needs torch/fitq which are not required here). Golden words follow the script's
sha256 recipe. Run pinned: HIP_VISIBLE_DEVICES=-1 nice -n 19 taskset -c 28-37 pytest ...
"""
import ctypes as C
import hashlib
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
_CANDIDATE_DIRS = [
    *(Path(p) for p in [os.environ.get("FITQ2_ZEN5_DIR")] if p),
    REPO_ROOT / "scripts" / "benchmark" / "fitq2_zen5",
    Path("/mnt/raid0/llm/tmp/fitq2_zen5"),
]
BUILD_DIR = next((d for d in _CANDIDATE_DIRS if (d / "libfitq2_zen5.so").is_file()), _CANDIDATE_DIRS[0])
SPEC = next(
    (d / "_upstream_dl" / "check_spec_20.py" for d in _CANDIDATE_DIRS if (d / "_upstream_dl" / "check_spec_20.py").is_file()),
    Path("/mnt/raid0/llm/tmp/fitq2_zen5/_upstream_dl/check_spec_20.py"),
)
LIB = BUILD_DIR / "libfitq2_zen5.so"
BENCH = BUILD_DIR / "fitq2_zen5_bench"
PIN = ["taskset", "-c", "28-37"]
CODES = ["fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"]
SHORT = (("fq0p5", 64), ("fq0p75", 192), ("fq1", 160), ("fq5p5", 128))


class Code(C.Structure):
    _fields_ = [("name", C.c_char_p), ("mode_id", C.c_int), ("V", C.c_int), ("L", C.c_int),
                ("kS_c", C.c_int), ("f_bits", C.c_int), ("sc", C.c_int), ("delta", C.c_int),
                ("W", C.c_int), ("centre", C.c_float), ("unit_u32", C.c_uint32)]


@pytest.fixture(scope="session")
def lib():
    if not LIB.is_file():
        pytest.skip(f"libfitq2_zen5.so not built at {LIB}; run make in scripts/benchmark/fitq2_zen5")
    L = C.CDLL(str(LIB))
    P = C.c_void_p
    L.fitq2_code_by_name.restype = C.POINTER(Code)
    L.fitq2_code_by_name.argtypes = [C.c_char_p]
    L.fitq2_decode_ring_ref.argtypes = [P, P, C.c_int, P]
    L.fitq2_decode_tile_avx512.argtypes = [P, P, P]
    L.fitq2_avx512_supported.argtypes = [P]
    L.fitq2_ring_word_counts.argtypes = [P, C.c_int, P, P]
    L.fitq2_check_pad_bits.argtypes = [P, P, C.c_int]
    L.fitq2_random_ring.argtypes = [P, C.c_int, C.c_uint64, P]
    L.fitq2_quantize_a8_ref.argtypes = [P, C.c_int, P, P, P]
    L.fitq2_quantize_a8_avx512.argtypes = [P, C.c_int, P, P, P]
    L.fitq2_centre_corr.restype = C.c_float
    L.fitq2_centre_corr.argtypes = [P, P, C.c_int]
    L.fitq2_gemv_acc_ref.argtypes = [P, P, C.c_int, C.c_int, P, P]
    L.fitq2_gemv_acc_avx512.argtypes = [P, P, C.c_int, C.c_int, P, P]
    L.fitq2_gemv_ref.argtypes = [P, P, C.c_int, C.c_int, P, P, P, P, C.c_float, P]
    L.fitq2_gemv_ref_no_centre.argtypes = [P, P, C.c_int, C.c_int, P, P, P, C.c_float, P]
    L.fitq2_gemv_avx512.argtypes = [P, P, C.c_int, C.c_int, P, P, P, P, C.c_float, P]
    L.fitq2_gemv_dequant_f64.argtypes = [P, P, C.c_int, C.c_int, P, P, P, C.c_float, P]
    return L


def code(lib, name):
    p = lib.fitq2_code_by_name(name.encode())
    assert p, name
    return p


def buf(t, n):
    return (t * n)()


def addr(b):
    return C.cast(b, C.c_void_p)


def golden_words(lib, name, rvals):
    c = code(lib, name)
    n_steps = rvals // c.contents.V
    wc, wf = C.c_int(), C.c_int()
    lib.fitq2_ring_word_counts(c, n_steps, C.byref(wc), C.byref(wf))
    words = []
    for i in range(wc.value + wf.value):
        h = hashlib.sha256(f"fitq20-golden:{name}:{rvals}:{i}".encode()).digest()
        words.append(int.from_bytes(h[:4], "little"))
    cpad = 32 * wc.value - n_steps * c.contents.kS_c
    if cpad > 0:
        words[wc.value - 1] &= ~((1 << cpad) - 1) & 0xFFFFFFFF
    fb = c.contents.f_bits
    if fb == 1 and n_steps % 8 == 4:
        words[-1] &= 0x0F0F0F0F
    elif fb == 3 and n_steps % 8 == 4:
        words[-2] &= 0x3F3F3F3F
        words[-1] &= 0x3F3F3F3F
    return words


def ref_decode(lib, name, words, rvals):
    c = code(lib, name)
    w = (C.c_uint32 * len(words))(*words)
    q = buf(C.c_uint8, rvals)
    lib.fitq2_decode_ring_ref(c, w, rvals, q)
    return bytes(q)


# ---------------------------------------------------------------- C99 oracle from check_spec_20.py
ORACLE_MAIN = r"""
int main(void) {
  /* stdin: n_vec, then per vec: name[16] rvals nwords words... ; stdout: q bytes */
  int nv; if (scanf("%d", &nv) != 1) return 1;
  for (int v = 0; v < nv; v++) {
    char nm[32]; int rv, nw; uint32_t w[64]; uint8_t q[256];
    if (scanf("%31s %d %d", nm, &rv, &nw) != 3) return 2;
    for (int i = 0; i < nw; i++) { unsigned x; if (scanf("%x", &x) != 1) return 3; w[i] = x; }
    const fq2_code *c = fq2_by_name(nm); if (!c) return 4;
    if (check_pad_bits_v2(c, w, rv) != 0) return 5;
    decode_ring_v2(c, w, rv, q);
    for (int i = 0; i < rv; i++) printf("%u ", q[i]);
    printf("\n");
  }
  for (int ci = 0; ci < N_FQ2_CODES; ci++) { const fq2_code *c = &FQ2_CODES[ci];
    printf("T %s %d %d %d %d %d %d %d %d %a %u\n", c->name, c->mode_id, c->V, c->L, c->kS_c, c->f_bits, c->sc, c->delta, c->W, (double)c->centre, c->unit_u32); }
  return 0;
}
"""


@pytest.fixture(scope="session")
def oracle(lib):
    if not SPEC.is_file():
        pytest.skip(f"upstream check_spec_20.py oracle not present at {SPEC}")
    cc = shutil.which("cc") or shutil.which("gcc")
    text = SPEC.read_text()
    m = re.search(r'C99_DECODER = r"""(.*?)"""', text, re.DOTALL)
    assert m
    vecs = [(n, 256) for n in CODES] + list(SHORT)
    inp = [str(len(vecs))]
    words = {}
    for n, r in vecs:
        w = golden_words(lib, n, r)
        words[(n, r)] = w
        inp.append(f"{n} {r} {len(w)} " + " ".join(f"{x:x}" for x in w))
    with tempfile.TemporaryDirectory() as td:
        src, exe = Path(td, "o.c"), Path(td, "o")
        src.write_text(m.group(1) + ORACLE_MAIN)
        r = subprocess.run([cc, "-std=c99", "-O2", "-Wall", "-Wextra", str(src), "-lm", "-o", str(exe)],
                           check=False, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        r = subprocess.run(PIN + [str(exe)], input="\n".join(inp), check=False, capture_output=True, text=True)
        assert r.returncode == 0, r.returncode
    lines = r.stdout.splitlines()
    q = {v: bytes(int(x) for x in lines[i].split()) for i, v in enumerate(vecs)}
    table = {}
    for ln in lines[len(vecs):]:
        t = ln.split()
        table[t[1]] = (*map(int, t[2:10]), float.fromhex(t[10]), int(t[11]))
    return {"words": words, "q": q, "table": table, "vecs": vecs}


# ---------------------------------------------------------------- 1. scalar vs oracle
def test_table_matches_oracle(lib, oracle):
    assert lib.fitq2_n_codes() == 15
    for n in CODES:
        c = code(lib, n).contents
        got = (c.mode_id, c.V, c.L, c.kS_c, c.f_bits, c.sc, c.delta, c.W, c.centre, c.unit_u32)
        assert got == oracle["table"][n]


def test_unknown_codes_refused(lib):
    for n in ("t4", "fq7", ""):
        assert not lib.fitq2_code_by_name(n.encode())


@pytest.mark.parametrize("name,rvals", [(n, 256) for n in CODES] + list(SHORT))
def test_scalar_decoder_bit_exact_vs_oracle(lib, oracle, name, rvals):
    words = oracle["words"][(name, rvals)]
    assert ref_decode(lib, name, words, rvals) == oracle["q"][(name, rvals)]
    w = (C.c_uint32 * len(words))(*words)
    assert lib.fitq2_check_pad_bits(code(lib, name), w, rvals) == 0


def test_pad_bit_faults_refused(lib):
    z = (C.c_uint32 * 48)()
    assert lib.fitq2_check_pad_bits(code(lib, "fq0p5"), z, 32) != 0
    assert lib.fitq2_check_pad_bits(code(lib, "fq0p5"), z, 96) != 0
    assert lib.fitq2_check_pad_bits(code(lib, "fq5"), z, 112) != 0
    z[7] = 1
    assert lib.fitq2_check_pad_bits(code(lib, "fq2p5"), z, 96) != 0


@pytest.mark.parametrize("name", CODES)
def test_all_zero_ring_decodes_zero(lib, name):
    assert ref_decode(lib, name, [0] * 48, 256) == bytes(256)


# ---------------------------------------------------------------- 2. §2.2 factored-centre epilogue
def make_matrix(lib, name, N, K, seed):
    c = code(lib, name)
    W = c.contents.W
    nt = (K // 16) * (N // 16)
    s = buf(C.c_uint32, nt * W)
    for t in range(nt):
        lib.fitq2_random_ring(c, 256, seed * 1000003 + t, C.byref(s, t * W * 4))
    return s


def make_act(lib, K, rng, mode="gauss"):
    if mode == "gauss":
        x = [rng.gauss(0, 1) for _ in range(K)]
    elif mode == "extreme":
        x = [rng.choice((-127.0, 127.0)) for _ in range(K)]
    else:
        x = [rng.uniform(-1e-3, 1e-3) for _ in range(K)]
    xs = (C.c_float * K)(*x)
    a, sc, sa = buf(C.c_int8, K), buf(C.c_float, K // 128), buf(C.c_int32, K // 128)
    lib.fitq2_quantize_a8_ref(xs, K, a, sc, sa)
    return a, sc, sa


def fbits(b, n):
    return struct.unpack(f"<{n}I", bytes(b))


@pytest.mark.parametrize("name", CODES)
def test_factored_centre_epilogue_exact(lib, name):
    N, K = 32, 256
    c = code(lib, name)
    s = make_matrix(lib, name, N, K, 7)
    a, sc, sa = make_act(lib, K, random.Random(3))
    srow = (C.c_float * N)(*[0.01 + 0.001 * i for i in range(N)])
    unit = struct.unpack("<f", struct.pack("<I", c.contents.unit_u32))[0]
    y, y0 = buf(C.c_float, N), buf(C.c_float, N)
    yd = buf(C.c_double, N)
    lib.fitq2_gemv_ref(c, s, N, K, a, sc, sa, srow, unit, y)
    lib.fitq2_gemv_ref_no_centre(c, s, N, K, a, sc, srow, unit, y0)
    lib.fitq2_gemv_dequant_f64(c, s, N, K, a, sc, srow, unit, yd)
    num = sum((y[i] - yd[i]) ** 2 for i in range(N))
    den = sum(yd[i] ** 2 for i in range(N))
    assert math.sqrt(num / den) < 1e-5, "factored centre must match f64 dequant-then-dot"
    num0 = sum((y0[i] - yd[i]) ** 2 for i in range(N))
    assert math.sqrt(num0 / den) > 1e-2, "dropped-centre negative control must be RED"


# ---------------------------------------------------------------- 3. AVX-512 VNNI vs scalar
def avx_codes(lib):
    return [n for n in CODES if lib.fitq2_avx512_supported(code(lib, n))]


def test_avx512_compiled_and_covers_codes(lib):
    assert lib.fitq2_avx512_compiled() == 1
    sup = avx_codes(lib)
    assert {"fq2", "fq3", "fq4", "fq6"} <= set(sup)
    assert len(sup) == 4  # V=4, L=32, kS_c=8 codes only; the rest take the scalar path


@pytest.mark.parametrize("name", CODES)
def test_avx512_tile_decode_bit_exact(lib, name):
    c = code(lib, name)
    if not lib.fitq2_avx512_supported(c):
        pytest.skip("unsupported by VNNI path (V!=4 or L!=32)")
    for seed in range(40):
        w = buf(C.c_uint32, c.contents.W)
        lib.fitq2_random_ring(c, 256, seed, w)
        qa, qr = buf(C.c_uint8, 256), buf(C.c_uint8, 256)
        assert lib.fitq2_decode_tile_avx512(c, w, qa) == 0
        lib.fitq2_decode_ring_ref(c, w, 256, qr)
        assert bytes(qa) == bytes(qr)
    gw = golden_words(lib, name, 256)
    w = (C.c_uint32 * len(gw))(*gw)
    qa = buf(C.c_uint8, 256)
    lib.fitq2_decode_tile_avx512(c, w, qa)
    assert bytes(qa) == ref_decode(lib, name, gw, 256)


@pytest.mark.parametrize("name", CODES)
@pytest.mark.parametrize("mode", ["gauss", "extreme", "tiny"])
def test_avx512_gemv_bit_exact_vs_scalar(lib, name, mode):
    c = code(lib, name)
    if not lib.fitq2_avx512_supported(c):
        pytest.skip("unsupported by VNNI path")
    N, K = 48, 512
    s = make_matrix(lib, name, N, K, 11)
    a, sc, sa = make_act(lib, K, random.Random(5), mode)
    nb = K // 128
    accr, acca = buf(C.c_int32, N * nb), buf(C.c_int32, N * nb)
    lib.fitq2_gemv_acc_ref(c, s, N, K, a, accr)
    assert lib.fitq2_gemv_acc_avx512(c, s, N, K, a, acca) == 0
    assert list(accr) == list(acca), "unsigned-u8 x signed-i8 int32 partial dots must be identical"
    srow = (C.c_float * N)(*[0.02 + 0.0007 * i for i in range(N)])
    unit = struct.unpack("<f", struct.pack("<I", c.contents.unit_u32))[0]
    yr, ya = buf(C.c_float, N), buf(C.c_float, N)
    lib.fitq2_gemv_ref(c, s, N, K, a, sc, sa, srow, unit, yr)
    assert lib.fitq2_gemv_avx512(c, s, N, K, a, sc, sa, srow, unit, ya) == 0
    assert fbits(yr, N) == fbits(ya, N), "0 bit-diff required"


@pytest.mark.parametrize("name", ["fq4", "fq6", "fq3"])
def test_unsigned_bias_extremes(lib, name):
    """q up to 255 against a=+-127: no int8 saturation of vpdpbusd partial sums (non-saturating)."""
    c = code(lib, name)
    N, K = 16, 256
    s = make_matrix(lib, name, N, K, 99)
    a = (C.c_int8 * K)(*([127, -127] * (K // 2)))
    for pattern in (a, (C.c_int8 * K)(*([127] * K)), (C.c_int8 * K)(*([-127] * K))):
        accr, acca = buf(C.c_int32, N * 2), buf(C.c_int32, N * 2)
        lib.fitq2_gemv_acc_ref(c, s, N, K, pattern, accr)
        lib.fitq2_gemv_acc_avx512(c, s, N, K, pattern, acca)
        assert list(accr) == list(acca)


def test_a8_quantizer_ties_and_simd_parity(lib):
    x = [0.0] * 256
    x[0:7] = [127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5]
    xs = (C.c_float * 256)(*x)
    a, sc, sa = buf(C.c_int8, 256), buf(C.c_float, 2), buf(C.c_int32, 2)
    lib.fitq2_quantize_a8_ref(xs, 256, a, sc, sa)
    assert list(a[:7]) == [127, 0, 2, 2, 0, -2, -2]  # ties-to-even
    assert sa[0] == sum(a[:128])
    a2, sc2, sa2 = buf(C.c_int8, 256), buf(C.c_float, 2), buf(C.c_int32, 2)
    lib.fitq2_quantize_a8_avx512(xs, 256, a2, sc2, sa2)
    assert bytes(a) == bytes(a2) and fbits(sc, 2) == fbits(sc2, 2) and list(sa) == list(sa2)
    rng = random.Random(1)
    big = (C.c_float * 1024)(*[rng.gauss(0, 3) for _ in range(1024)])
    r = (buf(C.c_int8, 1024), buf(C.c_float, 8), buf(C.c_int32, 8))
    s_ = (buf(C.c_int8, 1024), buf(C.c_float, 8), buf(C.c_int32, 8))
    lib.fitq2_quantize_a8_ref(big, 1024, *r)
    lib.fitq2_quantize_a8_avx512(big, 1024, *s_)
    assert bytes(r[0]) == bytes(s_[0]) and fbits(r[1], 8) == fbits(s_[1], 8) and list(r[2]) == list(s_[2])


# ---------------------------------------------------------------- 4. objdump
@pytest.fixture(scope="session")
def disasm():
    r = subprocess.run(["objdump", "-d", "--no-show-raw-insn", str(LIB)], check=False, capture_output=True, text=True)
    assert r.returncode == 0
    return r.stdout


def test_vpdpbusd_emitted(disasm):
    assert disasm.count("vpdpbusd") >= 16
    assert re.search(r"vpdpbusd\s+%zmm", disasm)


def test_inner_loop_insn_per_weight(disasm):
    m = re.search(r"<fitq2_gemv_core_fq3>:\n(.*?)\n\n", disasm, re.DOTALL)
    assert m
    lines = [ln for ln in m.group(1).splitlines() if re.match(r"\s*[0-9a-f]+:", ln)]
    dots = [i for i, ln in enumerate(lines) if "vpdpbusd" in ln and "%zmm" in ln]
    assert len(dots) >= 16
    ipw = len(lines) / (len(dots) * 64)  # whole-function upper bound; 64 weights per zmm dot
    assert 0.2 < ipw < 4.0
    j = json.loads(run_bench(["--threads", "1", "--quick"]))
    si = j["static_insn"]["fitq2_fq3"]
    assert si["found"] and si["dot_insns"] == 16 and si["weights_per_iter"] == 1024
    assert si["loop_insns"] / si["weights_per_iter"] == pytest.approx(si["insn_per_weight"], abs=1e-5)
    assert si["insn_per_weight"] < 0.5


# ---------------------------------------------------------------- 5. bench JSON
_cache = {}


def run_bench(args):
    key = tuple(args)
    if key not in _cache:
        r = subprocess.run(PIN + [str(BENCH)] + list(args), check=False, capture_output=True, text=True, timeout=900,
                           env={"HIP_VISIBLE_DEVICES": "-1", "PATH": "/usr/bin:/bin"})
        assert r.returncode == 0, r.stderr[-500:]
        with tempfile.NamedTemporaryFile("r", suffix=".json") as f:
            r = subprocess.run(PIN + [str(BENCH)] + list(args) + ["--json", f.name], check=False, capture_output=True,
                               text=True, timeout=900, env={"HIP_VISIBLE_DEVICES": "-1", "PATH": "/usr/bin:/bin"})
            assert r.returncode == 0
            _cache[key] = f.read()
    return _cache[key]


def test_bench_json_schema_and_baselines():
    raw = run_bench(["--threads", "1", "--quick"])
    j = json.loads(raw)
    assert j["schema"] == "fitq2_zen5_decode_bench/v1"
    assert j["task_id"] == "QUANT-FITQ2-ZEN5-DECODE-BENCH-1"
    assert j["parity"]["bit_exact"] is True
    assert all(p["q_mismatch"] == 0 and p["y_bit_mismatch"] == 0 and p["acc_int32_max_abs_diff"] == 0
               for p in j["parity"]["per_shape"])
    kernels = {r["kernel"] for r in j["results"]}
    assert {"fitq2_fq3_kernel", "fitq2_fq3_e2e", "q4_K", "iq3_s", "iq3_xxs", "exl3_3"} <= kernels
    bpw = {r["kernel"]: r["bpw"] for r in j["results"]}
    assert bpw["fitq2_fq3_e2e"] == 3 and bpw["exl3_3"] == 3
    assert j["gate"]["verdict"] in ("GO", "NO_GO")
    assert j["gate"]["provisional"] is True and j["gate"]["threads"] == 1
    assert {c["name"][:2] for c in j["gate"]["checks"]} == {"G1", "G2", "G3", "G4"}


def test_bench_pii_clean_and_float_precision():
    raw = run_bench(["--threads", "1", "--quick"])
    assert not re.search(r"/home/|/mnt/|/root/|@|node\b", raw)
    for frac in re.findall(r"\d\.(\d+)", raw):
        assert len(frac) <= 6


def gate(**kw):
    base = {"parity": 1, "fitq_ipw": 0.2, "exl3_ipw": 0.5, "s_exl3": 1.2, "s_iq3": 1.0, "s_q4k": 1.0, "threads": 48}
    base.update(kw)
    r = subprocess.run([str(BENCH), "--gate-eval", ",".join(f"{k}={v}" for k, v in base.items())],
                       check=False, capture_output=True, text=True)
    assert r.returncode == 0
    return json.loads(r.stdout)


def test_gate_logic_thresholds():
    assert gate()["verdict"] == "GO" and gate()["provisional"] is False
    assert gate(parity=0)["verdict"] == "NO_GO"
    assert gate(fitq_ipw=0.25)["verdict"] == "GO"       # ratio exactly 0.5 passes
    assert gate(fitq_ipw=0.26)["verdict"] == "NO_GO"
    assert gate(s_exl3=1.0)["verdict"] == "GO" and gate(s_exl3=0.99)["verdict"] == "NO_GO"
    assert gate(s_iq3=0.9)["verdict"] == "GO" and gate(s_iq3=0.89)["verdict"] == "NO_GO"
    assert gate(threads=1)["provisional"] is True
    assert gate(s_q4k=0.1)["verdict"] == "GO"            # Q4_K is informative only


def test_bench_threads_48_runs_clean_and_provisional_when_oversubscribed():
    j = json.loads(run_bench(["--threads", "48", "--quick"]))
    assert j["config"]["threads"] == 48
    assert j["parity"]["bit_exact"] is True
    assert j["gate"]["provisional"] is True  # only 10 CPUs allowed under taskset 28-37
