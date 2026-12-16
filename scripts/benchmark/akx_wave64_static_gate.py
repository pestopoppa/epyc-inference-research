#!/usr/bin/env python3
"""AKX-WAVE64-STATIC-AND-DISPATCH-GATE-1: advisory static rules plus a dispatch witness.

Offline only: no GPU, no inference, no shell hooks. Rules are advisory text/AST
heuristics, not proofs. Labels are by code semantics, never by rule output.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK = "AKX-WAVE64-STATIC-AND-DISPATCH-GATE-1"
REPO = Path(__file__).resolve().parents[2]
RECEIPT = REPO / "data" / "c26-campaign-20261207" / f"{TASK}.json"
LLAMA = "llama.cpp@32a68f07aa52a7ece99bcccd365119071bb7feea:ggml/src/ggml-cuda/"


def fx(fid: str, lang: str, hazard: str | None, code: str, origin: str = "authored") -> dict:
    return {"id": fid, "lang": lang, "hazard": hazard, "origin": origin, "code": code}


L, M, S, F, H = (
    "W64-LANE-CONST",
    "W64-MASK32",
    "LDS-UNGUARDED",
    "SILENT-FALLBACK",
    "UNPINNED-HPARAM",
)

FIXTURES = [
    # ---- hazards ----
    fx("p-lane-define", "hip", L, """#define WARP_SIZE 32
// one block is assumed to be exactly one hardware wave
int lane = __lane_id(); if (lane < WARP_SIZE) out[lane] = in[lane];
for (int i = __lane_id(); i < n; i += WARP_SIZE) sum += x[i];"""),
    fx("p-lane-mod32", "hip", L, """int lane = threadIdx.x % 32;  // used as hardware lane id
int wave = threadIdx.x / 32;
if (lane == 0) wave_out[wave] = __shfl(v, 63);"""),
    fx("p-lane-and31", "hip", L, """const int lane = __lane_id() & 31;
dst[lane] = src[lane];  // lanes 32..63 alias lanes 0..31"""),
    fx("p-lane-shift5", "hip", L, """const int wave = threadIdx.x >> 5;  // assumes 32-lane waves
const float r = __shfl(v, 0);
if ((threadIdx.x >> 5) == 0) first[0] = r;"""),
    fx("p-mask-ballot", "hip", M, """uint32_t m = __ballot(x > 0);
if (m == 0xffffffff) { all_positive(); }"""),
    fx("p-mask-activemask", "hip", M, """unsigned int mask = __activemask();
int n = __popc(mask);  // drops lanes 32..63"""),
    fx("p-mask-readlane", "hip", M, """const unsigned full = 0xFFFFFFFFu;
if ((unsigned)__ballot(flag) == full) fast_path();"""),
    fx("p-lds-reduce", "hip", S, """__shared__ float partial[64];
partial[threadIdx.x] = v;
if (threadIdx.x == 0) {
    float s = 0; for (int i = 0; i < 64; ++i) s += partial[i];
    out[0] = s;
}"""),
    fx("p-lds-neighbor", "hip", S, """__shared__ float row[256];
row[tid] = src[tid];
dst[tid] = row[tid ^ 1];"""),
    fx("p-lds-warpslot", "hip", S, """__shared__ float slot[16];
if (lane == 0) slot[wave] = val;
if (threadIdx.x == 0) out[0] = slot[0] + slot[1];"""),
    fx("p-lds-loop-reuse", "hip", S, """__shared__ float k_s[64];
for (int t = 0; t < n; ++t) {
    k_s[tid] = k[t * 64 + tid];
    __syncthreads();
    y += k_s[(tid + 1) & 63];
}  // next iteration overwrites while others still read"""),
    fx("p-fallback-30v60", "py", F, """def out_dir(name):
    return root / f"opt_{name[:30]}"

def assemble(name, original):
    path = root / f"opt_{name[:60]}" / "kernel.py"
    if not path.exists():
        return original
    return path.read_text()""", "modeled on KernelOPT cli.py:741 / synthesis/assemble.py:38 audit"),
    fx("p-fallback-except", "py", F, """def load_kernel(path, original_source):
    try:
        return path.read_text()
    except OSError:
        return original_source"""),
    fx("p-fallback-dictget", "py", F, """def assemble(optimized, name, original):
    return optimized.get(name, original)"""),
    fx("p-hparam-bench", "sh", H, "llama-bench -m model.gguf -p 512 -n 128"),
    fx("p-hparam-server", "sh", H, "llama-server -m model.gguf -c 262144 -t 48"),
    fx("p-hparam-omp", "cpu", H, """#pragma omp parallel for
for (int i = 0; i < n; ++i) y[i] += a * x[i];"""),
    fx("p-hparam-sample", "py", H, "out = model.generate(ids, do_sample=True, temperature=0.8)"),
    # ---- clean ----
    fx("n-argmax-shfl", "hip", None, """#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
        // DTREE-A: ties go to the lowest index (the host greedy rule), independent of the lane order
        if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
            maxval = val;
            argmax = col;
        }
    }""", LLAMA + "argmax.cu:23-32"),
    fx("n-argmax-lds", "hip", None, """        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];""", LLAMA + "argmax.cu:38-50"),
    fx("n-count-equal", "hip", None, """    for (int64_t i = i0 + threadIdx.x; i < i1; i += WARP_SIZE) {
        const T xi = x[i];
        const T yi = y[i];
        nequal += xi == yi;
    }

    nequal = warp_reduce_sum(nequal);""", LLAMA + "count-equal.cu:13-19"),
    fx("n-gla-lds", "hip", None, """    __shared__ float _k[head_size], _r[head_size], _td[head_size];
        __syncthreads();
        _k[tid] = k[t];
        _r[tid] = r[t];
        _td[tid] = td[t];
        __syncthreads();
            const float4 & k = (float4 &)(_k[j]);""", LLAMA + "gla.cu (selected lines)"),
    fx("n-wave64-mask", "hip", None, """uint64_t m = __ballot(x > 0);
if (m == 0xffffffffffffffffULL) all_positive();"""),
    fx("n-wave-portable", "hip", None, """const int lane = threadIdx.x % warpSize;
for (int off = warpSize / 2; off > 0; off >>= 1) v += __shfl_down(v, off);"""),
    fx("n-algorithmic-32", "hip", None, """// 32 is the quant block length, unrelated to lanes
constexpr int QK = 32;
const int j = i % 32;
acc += d[i / 32] * q[j];"""),
    fx("n-u32-sentinel", "hip", None, """const uint32_t INVALID = 0xffffffff;
if (idx[i] == INVALID) continue;"""),
    fx("n-comment-only", "hip", None, """// old CUDA code used #define WARP_SIZE 32 and mask 0xffffffff
uint64_t m = __ballot(flag);"""),
    fx("n-lds-private-slot", "hip", None, """__shared__ float scratch[256];
scratch[tid] = src[tid];
dst[tid] = scratch[tid] * 2.0f;"""),
    fx("n-lds-helper-barrier", "hip", None, """__shared__ float partial[64];
partial[tid] = v;
block_barrier();  // wrapper around __syncthreads()
if (tid == 0) out[0] = partial[0] + partial[1];"""),
    fx("n-avx512-dot", "cpu", None, """__m512 acc = _mm512_setzero_ps();
for (int i = 0; i + 16 <= n; i += 16)
    acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
float s = _mm512_reduce_add_ps(acc);"""),
    fx("n-avx512-mask", "cpu", None, """const __mmask16 tail = (__mmask16)((1u << (n % 16)) - 1);
const uint32_t all32 = 0xffffffff;  // 32 AVX-512BW byte lanes
__m512 x = _mm512_maskz_loadu_ps(tail, p);"""),
    fx("n-omp-pinned", "cpu", None, """#pragma omp parallel num_threads(n_threads)
{ work(omp_get_thread_num()); }"""),
    fx("n-bench-pinned", "sh", None, "llama-bench -m model.gguf -t 48 -ub 512 -p 512 -n 128"),
    fx("n-server-pinned", "sh", None, "llama-server -m model.gguf --threads 48 --ubatch-size 2048"),
    fx("n-sample-seeded", "py", None, """torch.manual_seed(0)
out = model.generate(ids, do_sample=True, temperature=0.8)"""),
    fx("n-fail-closed", "py", None, """def assemble(name, original):
    path = root / f"opt_{name[:60]}" / "kernel.py"
    if not path.exists():
        raise FileNotFoundError(path)
    return path.read_text()"""),
    fx("n-default-config", "py", None, """def width(cfg, default):
    return cfg.get("width", default)"""),
]


def strip_comments(code: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", code, flags=re.S)


def rule_lane_const(code: str) -> bool:
    c = strip_comments(code)
    return bool(
        re.search(r"#define\s+WARP_SIZE\s+32\b", c)
        or re.search(r"(threadIdx\.\w|__lane_id\(\))\s*(%\s*32|/\s*32|&\s*31)\b", c)
    )


def rule_mask32(code: str) -> bool:
    c = strip_comments(code)
    wave_op = re.search(r"__(ballot|activemask|shfl\w*_sync)\b", c)
    narrow = re.search(r"\b(uint32_t|unsigned(\s+int)?)\s+\w+\s*=\s*__(ballot|activemask)\b", c)
    return bool(narrow or (wave_op and re.search(r"0xffffffff(?![0-9a-f])", c, re.I)))


def rule_lds_unguarded(code: str) -> bool:
    """Text order: a __shared__ write, then a read at another index with no __syncthreads()."""
    c = strip_comments(code)
    names = []
    for decl in re.findall(r"__shared__\s+\w+\s+([^;]+);", c):
        names += re.findall(r"(\w+)\s*\[", decl)
    written: dict[str, str] = {}
    body = re.sub(r"__shared__[^;]+;", "", c)
    for stmt in re.split(r"[;{}]", body):
        if "__syncthreads" in stmt:
            written.clear()
        for name in names:
            write = re.search(rf"\b{name}\[([^\]]*)\]\s*=(?!=)", stmt)
            reads = re.findall(rf"\b{name}\[([^\]]*)\]", stmt[write.end() :] if write else stmt)
            if name in written and any(r.strip() != written[name] for r in reads):
                return True
            if write:
                written[name] = write.group(1).strip()
    return False


def rule_silent_fallback(code: str) -> bool:
    """AST: unequal name truncations, or returning an `original*` value on a miss/exception."""
    tree = ast.parse(code)
    cuts = {
        n.slice.upper.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Subscript)
        and isinstance(n.slice, ast.Slice)
        and isinstance(n.slice.upper, ast.Constant)
    }
    if len(cuts) > 1:
        return True
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.ExceptHandler)):
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Return)
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id.startswith("original")
                ):
                    return True
    return False


def rule_unpinned(code: str) -> bool:
    if re.search(r"\bllama-(bench|server|cli)\b", code):
        threads = re.search(r"(?<!\S)(-t|--threads)(?=[\s=])", code)
        ubatch = re.search(r"(?<!\S)(-ub|--ubatch-size)(?=[\s=])", code)
        return not (threads and ubatch)
    if any("num_threads" not in line for line in re.findall(r"#pragma\s+omp\s+parallel.*", code)):
        return True
    return "do_sample=True" in code and not re.search(r"manual_seed|\bseed\s*=", code)


# rule id -> (check, language scope)
RULES = {
    L: (rule_lane_const, ("hip",)),
    M: (rule_mask32, ("hip",)),
    S: (rule_lds_unguarded, ("hip",)),
    F: (rule_silent_fallback, ("py",)),
    H: (rule_unpinned, ("sh", "cpu", "py")),
}

# Predeclared: a rule is GO (eligible to become blocking) only with zero errors and >=3 hits.
MIN_TP = 3


def confusion(pairs: list[tuple[str, bool, bool]]) -> dict:
    """pairs = (fixture id, is hazard, flagged)."""
    tp = sum(1 for _, y, p in pairs if y and p)
    fp = sum(1 for _, y, p in pairs if not y and p)
    tn = sum(1 for _, y, p in pairs if not y and not p)
    fn = sum(1 for _, y, p in pairs if y and not p)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n": len(pairs),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "false_alarm_rate": fp / (fp + tn) if fp + tn else None,
        "missed_hazards": [i for i, y, p in pairs if y and not p],
        "false_alarms": [i for i, y, p in pairs if not y and p],
    }


def score() -> tuple[dict, dict]:
    per_rule = {}
    flagged: dict[str, bool] = {f["id"]: False for f in FIXTURES}
    for rid, (check, scope) in RULES.items():
        pairs = []
        for f in FIXTURES:
            if f["lang"] not in scope:
                continue
            hit = check(f["code"])
            flagged[f["id"]] |= hit
            pairs.append((f["id"], f["hazard"] == rid, hit))
        m = confusion(pairs)
        m["scope"] = list(scope)
        m["verdict"] = "GO" if not m["fp"] and not m["fn"] and m["tp"] >= MIN_TP else "HOLD"
        per_rule[rid] = m
    overall = confusion([(f["id"], f["hazard"] is not None, flagged[f["id"]]) for f in FIXTURES])
    return per_rule, overall


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_dispatch_witness(
    witness: dict, emitted_source: Path, compiled: Path, dispatched: Path
) -> dict:
    """Fail closed unless the emitted source, compiled object and dispatched file agree.

    witness keys: emitted_source_sha256, compiled_sha256, build_input_sha256 (hash the
    build step read), baseline_source_sha256, baseline_compiled_sha256,
    declared_settings (argv tokens) and launch_argv.
    This binds file bytes; it does not prove the runtime executed the kernel.
    """
    failures = []
    hashes = {}
    for key, path in (("source", emitted_source), ("compiled", compiled), ("dispatched", dispatched)):
        try:
            hashes[key] = sha256_file(path)
        except (OSError, TypeError):
            failures.append(f"unreadable_{key}")
    required = (
        "emitted_source_sha256",
        "compiled_sha256",
        "build_input_sha256",
        "baseline_source_sha256",
        "baseline_compiled_sha256",
    )
    for key in required:
        if not re.fullmatch(r"[0-9a-f]{64}", str(witness.get(key, ""))):
            failures.append(f"bad_or_missing_{key}")
    if not failures:
        checks = {
            "source_sha_mismatch": hashes["source"] != witness["emitted_source_sha256"],
            "build_input_not_emitted_source": witness["build_input_sha256"] != hashes["source"],
            "compiled_sha_mismatch": hashes["compiled"] != witness["compiled_sha256"],
            "dispatched_sha_mismatch": hashes["dispatched"] != witness["compiled_sha256"],
            "silent_fallback_source_unmodified": hashes["source"]
            == witness["baseline_source_sha256"],
            "silent_fallback_binary_unmodified": hashes["dispatched"]
            == witness["baseline_compiled_sha256"],
        }
        failures = [name for name, bad in checks.items() if bad]
    settings, argv = witness.get("declared_settings"), witness.get("launch_argv")
    if not settings or not argv:
        failures.append("missing_settings_provenance")
    else:
        # each declared setting must appear as a contiguous token run in the launch argv
        for item in settings:
            want = item.split()
            if not any(argv[i : i + len(want)] == want for i in range(len(argv))):
                failures.append(f"setting_not_in_launch:{item}")
    return {"ok": not failures, "failures": failures, "observed_sha256": hashes}


def witness_selftest() -> dict:
    """Compile a tiny CPU kernel (baseline and modified) and exercise pass/fail paths."""
    cxx = shutil.which("g++") or shutil.which("c++")
    if not cxx:
        return {"status": "SKIPPED_NO_COMPILER"}
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for name, body in (("base", "return a + b;"), ("new", "return b + a * 2;")):
            (d / f"{name}.cpp").write_text(f"int kernel(int a, int b) {{ {body} }}\n")
            subprocess.run(
                [cxx, "-O2", "-c", f"{name}.cpp", "-o", f"{name}.o"], cwd=d, check=True
            )
        shutil.copy(d / "new.o", d / "dispatched.o")
        witness = {
            "emitted_source_sha256": sha256_file(d / "new.cpp"),
            "build_input_sha256": sha256_file(d / "new.cpp"),
            "compiled_sha256": sha256_file(d / "new.o"),
            "baseline_source_sha256": sha256_file(d / "base.cpp"),
            "baseline_compiled_sha256": sha256_file(d / "base.o"),
            "declared_settings": ["-t 4"],
            "launch_argv": ["bench", "-t", "4"],
        }

        def run(dispatched: str) -> dict:
            r = verify_dispatch_witness(witness, d / "new.cpp", d / "new.o", d / dispatched)
            return {"ok": r["ok"], "failures": r["failures"]}

        good = run("dispatched.o")
        fallback = run("base.o")
        (d / "dispatched.o").write_bytes((d / "dispatched.o").read_bytes() + b"\0")
        tampered = run("dispatched.o")
    ok = good["ok"] and not fallback["ok"] and not tampered["ok"]
    return {
        "status": "PASS" if ok else "FAIL",
        "target": "host CPU object (no HIP compile, no runtime dispatch observed)",
        "matching": good,
        "unmodified_fallback": fallback,
        "tampered": tampered,
    }


def build_receipt() -> dict:
    per_rule, overall = score()
    corpus = json.dumps(FIXTURES, sort_keys=True).encode()
    return {
        "task": TASK,
        "mode": "advisory_offline",
        "corpus": {
            "sha256": hashlib.sha256(corpus).hexdigest(),
            "total": len(FIXTURES),
            "positives": sum(f["hazard"] is not None for f in FIXTURES),
            "negatives": sum(f["hazard"] is None for f in FIXTURES),
            "fixtures": [{k: f[k] for k in ("id", "lang", "hazard", "origin")} for f in FIXTURES],
        },
        "promotion_rule": f"GO iff fp == 0 and fn == 0 and tp >= {MIN_TP}",
        "rules": per_rule,
        "overall": overall,
        "blocking_rules_enabled": [],
        "limitations": [
            "Fixtures and rules share one author; scores are in-sample, not held-out accuracy.",
            "Hazard positives are authored (one modeled on an audit), not observed failures.",
            "Hazards were not compiled or run on gfx90a.",
            "GO means eligible for review on a held-out corpus; no rule is made blocking.",
            "The dispatch witness binds file bytes, not runtime execution.",
        ],
        "dispatch_witness_selftest": witness_selftest(),
        "permissive_bash_hook_policy": "REJECTED",
        "permissive_bash_hook_reason": (
            "Repo2Reproduce templates/enforce_bash.py allows any string starting with 'docker ' "
            "without rejecting shell operators, so a chained host command passes."
        ),
        "shell_hooks_installed": 0,
    }


def gfx90a_hazard_advisory() -> dict:
    """Advisory hook: offline gfx90a CFG hazard audit (kept out of build_receipt on purpose)."""
    import importlib.util

    path = REPO / "scripts" / "analysis" / "gfx90a_hazard_gate.py"
    spec = importlib.util.spec_from_file_location("gfx90a_hazard_gate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    r = mod.build_receipt()
    return {"advisory": True, "blocking": False, "loop_held": r["loop_held"],
            "all_fixtures_pass": r["all_fixtures_pass"]}


def main() -> int:
    receipt = build_receipt()
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n")
    for rid, m in receipt["rules"].items():
        print(rid, {k: m[k] for k in ("tp", "fp", "tn", "fn", "verdict")})
    print("overall", {k: receipt["overall"][k] for k in ("tp", "fp", "tn", "fn")})
    print("witness", receipt["dispatch_witness_selftest"]["status"])
    return 0 if receipt["dispatch_witness_selftest"]["status"] != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
