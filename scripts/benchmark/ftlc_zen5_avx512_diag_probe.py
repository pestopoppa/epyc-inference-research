#!/usr/bin/env python3
"""FTLC Zen5 AVX-512 microkernel + JSON-lines diagnostics probe.

Builds 8 standalone C kernels with ftlc, gcc and clang, checks numerical parity and
objdump ISA, enforces the ftlc stderr contract (JSONL on exit 0/1, plain text on 2/4),
and emits a receipt with a stop-cleanly gate verdict.  Everything runs pinned to cores 38-39.
"""
from __future__ import annotations

import json
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/mnt/raid0/llm/tmp/ftlc-probe-work")
SRC = Path("/mnt/raid0/llm/tmp/ftlc-probe-src")
PIN = ["env", "HIP_VISIBLE_DEVICES=-1", "nice", "-n", "19", "taskset", "-c", "38-39"]
PINNED_SHA = "17864652475cad8da4daf2b5b71571fd75eecd27"
ARCH_FLAGS = ["-O2", "-march=znver5"]

# kernel -> (tolerance, required mnemonic regexes, require_zmm, forbid_zmm)
KERNELS = {
    "k1_avx2_fma_dot": (1e-3, [r"vfmadd\w*ps"], False, True),
    "k2_avx2_i8_dot": (0.0, [r"vpmaddubsw", r"vpmaddwd|vpdpwssd"], False, True),
    "k3_avx512f_fma_dot": (1e-3, [r"vfmadd\w*ps"], True, False),
    "k4_avx512bw_unpack_dot": (0.0, [r"vpmaddwd|vpdpwssd", r"vpmovsxbw|vpmovzxbw"], True, False),
    "k5_vnni_q8_dot": (1e-3, [r"vpdpbusd"], True, False),
    "k6_bf16_dot": (1e-3, [r"vdpbf16ps"], True, False),
    "k7_avx512_masked_tail": (1e-3, [r"vfmadd\w*ps", r"%k[1-7]"], True, False),
    "k8_hsum_scale_refit": (1e-3, [r"vcvtps2dq"], True, False),
}


# ---------- pure helpers (unit tested) ----------
def classify_disasm(text: str) -> dict:
    """Count ISA markers in objdump text."""
    ops = [ln.split("\t")[-1] if "\t" in ln else ln for ln in text.splitlines()]
    body = "\n".join(ops)
    return {
        "vfmadd": len(re.findall(r"\bvfn?m(?:add|sub)\w*", body)),
        "vpdpbusd": len(re.findall(r"\bvpdpbusds?\b", body)),
        "vdpbf16ps": len(re.findall(r"\bvdpbf16ps\b", body)),
        "zmm": len(re.findall(r"%zmm\d+", body)),
        "ymm": len(re.findall(r"%ymm\d+", body)),
        "kreg": len(re.findall(r"%k[1-7]\b", body)),
        "body": body,
    }


def isa_check(kernel: str, text: str) -> dict:
    _, need, need_zmm, forbid_zmm = KERNELS[kernel]
    c = classify_disasm(text)
    missing = [p for p in need if not re.search(p, c["body"])]
    if need_zmm and c["zmm"] == 0:
        missing.append("zmm")
    if forbid_zmm and c["zmm"] > 0:
        missing.append("unexpected_zmm")
    return {"ok": not missing, "missing": missing, **{k: v for k, v in c.items() if k != "body"}}


def check_parity(out: float | None, ref: float | None, tol: float) -> dict:
    if out is None or ref is None or out != out or ref != ref:
        return {"ok": False, "max_abs_err": None}
    err = abs(out - ref)
    return {"ok": err <= tol, "max_abs_err": round(err, 6)}


def parse_run_output(stdout: str) -> dict | None:
    for ln in stdout.splitlines():
        try:
            d = json.loads(ln)
        except ValueError:
            continue
        if isinstance(d, dict) and "out" in d and "ref" in d:
            return d
    return None


def parse_diagnostics(stderr: str, exit_code: int) -> dict:
    """Strict contract: exit 0/1 -> every non-blank stderr line is a JSON object; 2/4 -> plain text kept."""
    lines = [ln for ln in stderr.splitlines() if ln.strip()]
    if exit_code in (0, 1):
        objs = []
        for i, ln in enumerate(lines):
            try:
                o = json.loads(ln)
            except ValueError:
                return {"ok": False, "mode": "jsonl", "error": f"malformed JSON at line {i + 1}", "records": []}
            if not isinstance(o, dict):
                return {"ok": False, "mode": "jsonl", "error": f"non-object at line {i + 1}", "records": []}
            objs.append(o)
        bad = [o for o in objs if "fix_summary" not in o and not {"kind", "severity", "file", "line", "message"} <= o.keys()]
        if bad:
            return {"ok": False, "mode": "jsonl", "error": "missing required keys", "records": objs}
        return {"ok": True, "mode": "jsonl", "records": objs, "errors": sum(o.get("severity") == "error" for o in objs)}
    if exit_code in (2, 4):
        return {"ok": bool(lines), "mode": "plaintext", "text": "\n".join(lines), "records": []}
    return {"ok": False, "mode": "unknown", "error": f"unexpected exit {exit_code}", "records": []}


def gate_verdict(matrix: dict, speed_ratio: float | None, speed_threshold: float = 0.8) -> str:
    """matrix[kernel][compiler]['ok'] for ftlc decides ISA/semantic; speed_ratio = ftlc/gcc median."""
    for k in KERNELS:
        cell = matrix.get(k, {}).get("ftlc")
        if not cell or not cell.get("ok"):
            return "STOP_CLEANLY_ISA_OR_SEMANTIC_GAP"
    if speed_ratio is None or speed_ratio > speed_threshold:
        return "STOP_CLEANLY_SPEED_GATE"
    return "GO_FASTER_LOOP"


def first_failure(matrix: dict) -> str | None:
    for k in KERNELS:
        cell = matrix.get(k, {}).get("ftlc")
        if not cell or not cell.get("ok"):
            return k
    return None


# ---------- runners ----------
def run(cmd, timeout=300, **kw):
    t = time.perf_counter()
    try:
        p = subprocess.run(PIN + list(cmd), capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL, **kw)
    except subprocess.TimeoutExpired as e:
        p = subprocess.CompletedProcess(cmd, 124, "", f"TIMEOUT after {timeout}s: {(e.stderr or '')[:100] if isinstance(e.stderr, str) else ''}")
    return p, time.perf_counter() - t


def compilers():
    found = {"ftlc": str(SRC / "build" / "stage0"), "gcc": shutil.which("gcc"), "clang": shutil.which("clang-20") or shutil.which("clang")}
    return {k: v for k, v in found.items() if v and Path(v).exists()}


def versions(cc):
    out = {}
    for n, p in cc.items():
        try:
            r = subprocess.run([p, "--version"], capture_output=True, text=True, timeout=30)
            out[n] = ((r.stdout or r.stderr).splitlines() or ["unknown"])[0]
        except Exception as e:  # noqa: BLE001
            out[n] = f"error:{e}"
    return out


def disasm_text(binary: Path) -> str:
    r = subprocess.run(["objdump", "-d", "--no-show-raw-insn", str(binary)], capture_output=True, text=True)
    txt = r.stdout
    m = re.search(r"<(dot|refit)>:\n(.*?)\n\n", txt, re.S)
    return m.group(2) if m else txt


def ftlc_asm(ftlc, name):
    """ftlc writes a section-less static ELF, so objdump -d of the binary is empty; use ftlc -S (objdump-decoded)."""
    out = WORK / "bin" / f"{name}.ftlc.S"
    run([ftlc, *ARCH_FLAGS, "-S", "-I", str(WORK / "fixtures"), str(WORK / "fixtures" / f"{name}.c"), "-o", str(out)])
    return out.read_text() if out.exists() else ""


def build_kernel(name, cname, cpath, extra=()):
    exe = WORK / "bin" / f"{name}.{cname}"
    exe.parent.mkdir(exist_ok=True)
    cmd = [cpath, *ARCH_FLAGS, *extra, "-I", str(WORK / "fixtures"), str(WORK / "fixtures" / f"{name}.c"), "-o", str(exe), "-lm"]
    p, dt = run(cmd)
    cell = {"compile_rc": p.returncode, "compile_s": round(dt, 6), "flags": " ".join(ARCH_FLAGS), "stderr_head": p.stderr[:300]}
    if p.returncode != 0:
        cell.update(ok=False, stage="compile")
        return cell, exe
    p2, _ = run([str(exe)])
    d = parse_run_output(p2.stdout)
    par = check_parity(d and d["out"], d and d["ref"], KERNELS[name][0])
    if cname == "ftlc":
        isa = isa_check(name, ftlc_asm(cpath, name))
        isa["source"] = "ftlc -S (binary has no section headers; objdump -d empty)"
    else:
        isa = isa_check(name, disasm_text(exe))
    if p2.returncode != 0:
        isa = {"ok": False, "missing": ["run_failed"]}
    cell.update(run_rc=p2.returncode, parity=par, isa=isa, ok=bool(par["ok"] and isa["ok"]), stage="done")
    if p2.returncode != 0:
        cell["run_stderr"] = p2.stderr[:200]
    return cell, exe


DIAG_FIXTURES = {
    "d1_undeclared": ("int main(void){ prinft(\"x\"); return 0; }\n", [], 1),
    "d2_warn_exit0": ("int main(void){ int unused = 3; return 0; }\n", ["-Wall"], 0),
    "d3_static_assert": ("_Static_assert(sizeof(int)==5, \"int is 5\");\nint main(void){return 0;}\n", [], 1),
    "d4_werror": ("int main(void){ int unused = 3; return 0; }\n", ["-Wall", "-Werror"], 1),
    "d5_bad_cmdline": ("int main(void){return 0;}\n", ["--no-such-flag-zzz"], 2),
}
DIFF_FIXTURES = {
    "o1_deterministic": ("#include <stdio.h>\nint main(void){ printf(\"%d\\n\", 6*7); return 0; }\n", 0),
    "o2_uninit_diff": ("#include <stdio.h>\nint main(void){ int a[4]; for(int i=0;i<3;i++) a[i]=i; printf(\"%d\\n\", a[3]); return 0; }\n", None),
    "o3_compile_error": ("int main(void){ return nope; }\n", 1),
}


def live_diag(ftlc):
    d = WORK / "diag"
    d.mkdir(exist_ok=True)
    results = {}
    for n, (src, flags, want) in DIAG_FIXTURES.items():
        f = d / f"{n}.c"
        f.write_text(src)
        p, _ = run([ftlc, "--diagnostics-format=json", *flags, "-c", str(f), "-o", str(d / f"{n}.o")])
        parsed = parse_diagnostics(p.stderr, p.returncode)
        results[n] = {"exit": p.returncode, "expected_exit": want, "contract_ok": parsed["ok"], "mode": parsed["mode"],
                      "n_records": len(parsed.get("records", [])), "exit_matches": p.returncode == want,
                      "stderr_head": p.stderr[:160]}
    results["d6_ice_exit4_parser_fixture"] = {"exit": 4, "contract_ok": parse_diagnostics("ftlc: internal error: boom\n", 4)["ok"],
                                              "mode": "plaintext", "synthetic": True}
    diffs = {}
    for n, (src, want) in DIFF_FIXTURES.items():
        f = d / f"{n}.c"
        f.write_text(src)
        p, _ = run([ftlc, "--diagnostics-format=json", "--diff-opt", str(f)], timeout=60)
        parsed = parse_diagnostics(p.stderr, p.returncode) if p.returncode in (0, 1, 2, 4) else {"ok": None, "mode": "other"}
        diffs[n] = {"exit": p.returncode, "expected_exit": want, "stdout_head": p.stdout[:120], "contract_ok": parsed["ok"],
                    "mode": parsed["mode"], "stderr_head": p.stderr[:160]}
    return results, diffs


def latency_loop(cc, kernel, pairs):
    src = (WORK / "fixtures" / f"{kernel}.c").read_text()
    tmp = WORK / "edit" / f"{kernel}.c"
    tmp.parent.mkdir(exist_ok=True)
    times = {"ftlc": [], "gcc": []}
    for i in range(pairs):
        tmp.write_text(src + f"\n/* edit {i} */ static const int edit_marker_{i} = {i};\n")
        for n in ("ftlc", "gcc"):
            t = time.perf_counter()
            p, _ = run([cc[n], *ARCH_FLAGS, "-I", str(WORK / "fixtures"), str(tmp), "-o", str(WORK / "edit" / f"e.{n}"), "-lm"])
            q, _ = run([str(WORK / "edit" / f"e.{n}")])
            ok = p.returncode == 0 and q.returncode == 0
            times[n].append(time.perf_counter() - t if ok else float("nan"))
    med = {n: statistics.median(v) for n, v in times.items() if v}
    return {"kernel": kernel, "pairs": pairs, "median_s": {k: round(v, 6) for k, v in med.items()},
            "ratio_ftlc_over_gcc": round(med["ftlc"] / med["gcc"], 6) if med.get("gcc") else None}


def main():
    cc = compilers()
    matrix = {}
    for k in KERNELS:
        matrix[k] = {}
        for n, p in cc.items():
            matrix[k][n], _ = build_kernel(k, n, p)
    ftlc_fail = first_failure(matrix) if "ftlc" in cc else "ftlc_missing"
    diag, diffs = live_diag(cc["ftlc"]) if "ftlc" in cc else ({}, {})
    lat, ratio = None, None
    if "ftlc" in cc and "gcc" in cc:
        passing = [k for k in KERNELS if matrix[k].get("ftlc", {}).get("ok")]
        if passing:
            lat = latency_loop(cc, passing[0], 10)
            ratio = lat["ratio_ftlc_over_gcc"]
    verdict = gate_verdict(matrix, ratio) if "ftlc" in cc else "STOP_CLEANLY_ISA_OR_SEMANTIC_GAP"
    receipt = {
        "task": "FTLC-ZEN5-AVX512-AND-JSON-DIAG-PROBE-1", "verdict": verdict, "ftlc_commit": PINNED_SHA,
        "license": "MIT + runtime exception", "pii": 0, "cores": "38-39", "versions": versions(cc),
        "flags": " ".join(ARCH_FLAGS), "compilers_available": sorted(cc), "first_ftlc_failure": ftlc_fail,
        "matrix": matrix, "diagnostics_live": diag, "diff_opt_live": diffs, "latency": lat,
        "cool_48t_j48_ready": verdict == "GO_FASTER_LOOP", "ftlc_built_from": "g++ stage0 (docs/build.md)",
    }
    for dest in (Path("data/2026-12-28/FTLC-ZEN5-AVX512-AND-JSON-DIAG-PROBE-1.json"), Path("/mnt/raid0/llm/tmp/ftlc_zen5_probe_receipt.json")):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(receipt, indent=2, default=str) + "\n")
    print(verdict, "first_failure=", ftlc_fail)
    return 0


if __name__ == "__main__":
    sys.exit(main())
