#!/usr/bin/env python3
"""INF88 znver5 / AMD clang compile-and-disassemble-only audit (no GPU execution)."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

GCC, GXX = "gcc", "g++"
AMDCLANG = "/opt/rocm/llvm/bin/clang++"
THRESHOLD_PCT = 2.0
OUT = Path("data/2026-12-26/inf88_znver5_amdclang_audit_20261226.json")

CPU_KERNELS = {
    "gather": """#include <cstddef>
void k(float* __restrict d, const float* __restrict s, const int* __restrict i, size_t n) {
    for (size_t j = 0; j < n; ++j) d[j] = s[i[j]] * 2.0f;
}
""",
    "reduction": """#include <cstddef>
float k(const float* a, const float* b, size_t n) {
    float acc = 0.0f;
    for (size_t j = 0; j < n; ++j) acc += a[j] * b[j];
    return acc;
}
""",
    "masked_store": """#include <cstddef>
void k(float* __restrict d, const float* __restrict s, size_t n) {
    for (size_t j = 0; j < n; ++j) if (s[j] > 0.0f) d[j] = s[j] * 3.0f;
}
""",
}

HIP_KERNELS = {
    "mmvq_like_default": """#include <hip/hip_runtime.h>
extern "C" __global__ void k(const float* __restrict a, const float* __restrict b, float* o, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    float acc[16];
    for (int u = 0; u < 16; ++u) acc[u] = 0.f;
    for (int j = 0; j < n; j += 16)
        for (int u = 0; u < 16; ++u) acc[u] += a[t + (j + u) * 256] * b[j + u];
    float s = 0.f;
    for (int u = 0; u < 16; ++u) s += acc[u];
    o[t] = s;
}
""",
}
HIP_KERNELS["mmvq_like_launch_bounds"] = HIP_KERNELS["mmvq_like_default"].replace(
    'extern "C" __global__ void k', 'extern "C" __global__ void __launch_bounds__(256, 2) k')

HIP_VARIANTS = [
    ("default", "mmvq_like_default", []),
    ("launch_bounds_256_2", "mmvq_like_launch_bounds", []),
    ("early_inline_all", "mmvq_like_default", ["-mllvm", "-amdgpu-early-inline-all"]),
]


def run(cmd, timeout=240):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, "", str(e)


def version(exe):
    p = shutil.which(exe) or (exe if Path(exe).exists() else None)
    if not p:
        return None
    rc, out, err = run([p, "--version"])
    return (out or err).splitlines()[0] if rc == 0 and (out or err) else None


def parse_x86_metrics(asm: str) -> dict:
    ins = [ln.split("#")[0].strip() for ln in asm.splitlines()]
    ins = [ln for ln in ins if ln and not ln.startswith(".") and not ln.endswith(":")]
    cnt = lambda pat: sum(1 for ln in ins if re.search(pat, ln))  # noqa: E731
    return {
        "instructions": len(ins),
        "gather_instrs": cnt(r"\bv(p)?gather\w*"),
        "zmm_instrs": cnt(r"%zmm"),
        "ymm_instrs": cnt(r"%ymm"),
        "kmask_store_instrs": cnt(r"^v\w+\s+%[xyz]mm\d+,.*\{%k[0-7]\}"),
        "vector_store_instrs": cnt(r"^vmov(dqu|ups|aps|dqa)\w*\s+%[xyz]mm\d+,\s*[^%]"),
        "scalar_store_instrs": cnt(r"^vmovss\s+%xmm\d+,\s*[^%]"),
        "scalar_load_instrs": cnt(r"^vmovss\s+[^%]\S*,\s*%xmm"),
        "packed_fp_add_fma": cnt(r"^v(add|fmadd\d*)ps\s+%[yz]mm"),
        "scalar_fp_add_fma": cnt(r"^v(add|fmadd\d*)ss\s"),
    }


def parse_gfx_metrics(asm: str) -> dict:
    def num(key):
        m = re.search(r"\.%s:\s*(\d+)" % key, asm)
        return int(m.group(1)) if m else None
    return {
        "vgpr_count": num("vgpr_count"),
        "agpr_count": num("agpr_count"),
        "sgpr_count": num("sgpr_count"),
        "vgpr_spill_count": num("vgpr_spill_count"),
        "sgpr_spill_count": num("sgpr_spill_count"),
        "private_segment_fixed_size": num("private_segment_fixed_size"),
        "scratch_instrs": len(re.findall(r"^\s*scratch_(load|store)\w*", asm, re.M)),
        "buffer_spill_instrs": len(re.findall(r"^\s*buffer_(load|store)_dword\w*.*\boffen\b.*\bs\d+\b", asm, re.M)),
    }


def classify(cpu: dict, hip: dict, newer_amd_clang_present: bool) -> dict:
    """Clear regression: znver5 build emits >=2% more instructions than znver4 baseline
    for any kernel (GCC), or gfx90a variant increases spills / VGPR >=2% vs default."""
    findings = []
    for name, d in cpu.items():
        a, b = d.get("gcc_znver4", {}).get("metrics"), d.get("gcc_znver5", {}).get("metrics")
        if a and b and a["instructions"]:
            pct = 100.0 * (b["instructions"] - a["instructions"]) / a["instructions"]
            if pct >= THRESHOLD_PCT:
                findings.append({"kind": "cpu_instr_growth", "kernel": name, "pct": round(pct, 2)})
    base = hip.get("default", {}).get("metrics") or {}
    for var, d in hip.items():
        m = d.get("metrics")
        if var == "default" or not m or not base.get("vgpr_count"):
            continue
        spill = (m.get("scratch_instrs") or 0) + (m.get("vgpr_spill_count") or 0)
        bspill = (base.get("scratch_instrs") or 0) + (base.get("vgpr_spill_count") or 0)
        if spill > bspill:
            findings.append({"kind": "gfx90a_spill_increase", "variant": var, "delta": spill - bspill})
        pct = 100.0 * (m["vgpr_count"] - base["vgpr_count"]) / base["vgpr_count"]
        if pct >= THRESHOLD_PCT:
            findings.append({"kind": "gfx90a_vgpr_growth", "variant": var, "pct": round(pct, 2)})
    if findings:
        return {"classification": "CONFIRMED_CANDIDATE", "findings": findings}
    reason = ("below %.0f%% threshold" % THRESHOLD_PCT)
    if not newer_amd_clang_present:
        reason += "; no newer AMD clang / AOCC present to diff against"
    return {"classification": "CLEAN_CLOSE", "findings": [], "reason": reason}


def package_reproducer(classification: dict, sources: dict, versions: dict) -> dict | None:
    if classification["classification"] != "CONFIRMED_CANDIDATE":
        return None
    return {
        "ticket": "INF-88",
        "findings": classification["findings"],
        "toolchains": versions,
        "sources": {k: {"sha256": hashlib.sha256(v.encode()).hexdigest(), "text": v} for k, v in sources.items()},
    }


def compile_asm(cmd, src_path, out_path):
    rc, _, err = run(cmd + [str(src_path), "-o", str(out_path)])
    if rc != 0:
        return {"ok": False, "cmd": " ".join(cmd), "error": err.strip()[-600:]}
    return {"ok": True, "cmd": " ".join(cmd), "asm": out_path.read_text(errors="replace")}


def main() -> int:
    versions = {"gcc": version(GCC), "g++": version(GXX), "amd_clang": version(AMDCLANG),
                "hipcc": version("/opt/rocm/bin/hipcc"),
                "clang_standalone": version("clang++"), "aocc": version("/opt/AMD/aocc-compiler/bin/clang++")}
    absent = [k for k in ("clang_standalone", "aocc") if not versions[k]]
    newer = bool(versions["clang_standalone"] or versions["aocc"])
    cpu, hip, sources = {}, {}, {}
    with tempfile.TemporaryDirectory(prefix="inf88_") as td:
        td = Path(td)
        for name, src in CPU_KERNELS.items():
            sources["cpu_" + name] = src
            p = td / f"{name}.cpp"
            p.write_text(src)
            arms = {
                "gcc_znver4": [GXX, "-O3", "-march=znver4", "-S"],
                "gcc_znver5": [GXX, "-O3", "-march=znver5", "-S"],
                "gcc_avx512f": [GXX, "-O3", "-mavx512f", "-S"],
            }
            if name == "reduction":
                arms["gcc_znver5_fastmath"] = [GXX, "-O3", "-march=znver5", "-ffast-math", "-S"]
                arms["gcc_znver5_assoc"] = [GXX, "-O3", "-march=znver5", "-fassociative-math",
                                            "-fno-signed-zeros", "-fno-trapping-math", "-S"]
            arms["amdclang_znver5"] = [AMDCLANG, "-O3", "-march=znver5", "-S"]
            cpu[name] = {}
            for arm, cmd in arms.items():
                r = compile_asm(cmd, p, td / f"{name}_{arm}.s")
                if r["ok"]:
                    r["metrics"] = parse_x86_metrics(r.pop("asm"))
                elif arm == "amdclang_znver5":
                    fb = compile_asm([AMDCLANG, "-O3", "-march=znver4", "-S"], p, td / f"{name}_fb.s")
                    r["fallback_znver4"] = ({"ok": True, "metrics": parse_x86_metrics(fb["asm"])}
                                            if fb["ok"] else {"ok": False, "error": fb["error"]})
                cpu[name][arm] = r
        for var, key, extra in HIP_VARIANTS:
            sources.setdefault("hip_" + key, HIP_KERNELS[key])
            p = td / f"{key}.hip"
            p.write_text(HIP_KERNELS[key])
            cmd = [AMDCLANG, "-x", "hip", "--cuda-device-only", "--offload-arch=gfx90a", "-O3", "-S", *extra]
            r = compile_asm(cmd, p, td / f"{var}.s")
            if r["ok"]:
                r["metrics"] = parse_gfx_metrics(r.pop("asm"))
            hip[var] = r
    cls = classify(cpu, hip, newer)
    result = {
        "task": "INF88-ZNVER5-AMDCLANG-1DAY-AUDIT-1",
        "execution": {"gpu_execution": False, "mode": "compile_to_assembly_only", "target_gpu": "gfx90a"},
        "toolchains": versions,
        "absent_toolchains": absent,
        "threshold_pct": THRESHOLD_PCT,
        "cpu_kernels": cpu,
        "hip_kernels": hip,
        "source_sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()},
        "classification": cls,
        "reproducer": package_reproducer(cls, sources, versions),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(cls["classification"], OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
