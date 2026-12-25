"""Run from the audit directory under nice -n 19 taskset -c 8-15.

Pass ordered arm-length-label arguments, e.g. q38-32768-trace or
q4-65536-B0. Labels are trace, A0, B0, B1, A1, cap and (q38 only) pure.
Each run creates a fresh directory. Pass receipt to reprocess all raw results.
"""

import json
import os
import re
import signal
import subprocess as sp
import sys
import time
import urllib.request as http
from pathlib import Path

ROOT = Path.cwd()
BIN = (ROOT.parent / "s1_builds/v14_super_hip/bin").resolve()
MODELS = ROOT.parents[1] / "models"
ARMS = {
    "q38": ["Qwen3.8-27B-Q8_0.gguf", "Qwen3.8-27B-DFlash2-Q8_0.gguf"],
    "q4": [
        "ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf",
        "gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf",
    ],
}
PIN = ["taskset", "-c", "0-3"]
os.environ["HIP_VISIBLE_DEVICES"] = "0"


def api(route, data=None):
    req = http.Request(
        "http://127.0.0.1:18315/" + route,
        None if data is None else json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    with http.urlopen(req, timeout=1800) as r:
        return json.load(r)


def run(arm, n, label):
    d = ROOT / f"{arm}-{n}-{label}"
    d.mkdir()
    target, draft = [str(MODELS / p) for p in ARMS[arm]]
    cmd = [
        str(BIN / "llama-server"),
        "-m",
        target,
        "-np",
        "1",
        "-c",
        str(n + 512),
        "-ngl",
        "99",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-fa",
        "1",
        "--port",
        "18315",
        "-t",
        "4",
        "--no-warmup",
    ]
    if label != "pure":
        cmd += ["-md", draft, "--spec-type", "draft-dflash", "--spec-draft-n-max", "8"]
    trace = label in ("trace", "cap", "pure")
    if trace:
        cmd = ["rocprofv3", "--kernel-trace", "--stats", "-d", str(d), "--"] + cmd
    env = dict(
        os.environ,
        GGML_HIP_VATTN_RF7_MT="2" if label.startswith("B") or label == "cap" else "1",
    )
    with (d / "server.log").open("w") as log:
        proc = sp.Popen(
            PIN + cmd, env=env, stdout=log, stderr=log, start_new_session=True
        )
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    raise RuntimeError(d)
                try:
                    if api("health")["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError

            def tok(s):
                return api("tokenize", {"content": s, "add_special": False})["tokens"]

            body = tok(
                " The quick brown fox jumps over the lazy dog. Apples, pears and cherries are fruit.\n"
            )
            tail = tok(
                "\nWrite a detailed Python tutorial about sorting lists, including many examples.\n"
            )
            prompt = (body * n)[: n - len(tail)] + tail
            count = 64 if trace else 128
            gate_log = []
            if not trace:
                gate_log = gate(d)
            start = time.monotonic_ns()
            result = api(
                "completion",
                {
                    "prompt": prompt,
                    "n_predict": count,
                    "temperature": 0,
                    "ignore_eos": True,
                    "return_tokens": True,
                    "cache_prompt": False,
                },
            )
            result.update(
                gate=gate_log,
                start_ns=start,
                end_ns=time.monotonic_ns(),
                cmd=cmd,
                mt=env["GGML_HIP_VATTN_RF7_MT"],
            )
            (d / "result.json").write_text(json.dumps(result))
            print(d, result["timings"], flush=True)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)
                proc.wait(timeout=180)


def metadata():
    import struct
    import tempfile

    lib = BIN / "libggml-hip.so"
    llvm = "/opt/rocm/llvm/bin/llvm-"
    section = next(
        s
        for s in sp.check_output([llvm + "objdump", "-h", lib], text=True).splitlines()
        if ".hip_fatbin" in s
    )
    data = lib.read_bytes()
    out = []
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        co = Path(td) / "gfx90a.co"
        for match in re.finditer(b"__CLANG_OFFLOAD_BUNDLE__", data):
            base = match.start()
            off, size = struct.unpack_from("<QQ", data, base + 83)
            obj = data[base + off : base + off + size]
            if not obj.startswith(b"\x7fELF") or not (
                b"gv7_" in obj or b"flash_attn_ext_mma_q" in obj
            ):
                continue
            assert b"gfx90a" in data[base : base + off]
            co.write_bytes(obj)
            notes = sp.check_output([llvm + "readelf", "-n", co], text=True)
            for block in notes.split("  - .agpr_count:")[1:]:
                fields = dict(re.findall(r"^    \.(\w+):\s+(\S+)", block, re.MULTILINE))
                name = fields["name"]
                if not re.search("gv7_|flash_attn_ext_mma_q", name):
                    continue
                sym = sp.check_output(["c++filt", name], text=True).strip()
                nt = re.search(r"gv7_(?:rows_)?mt_kernel<(\d)", sym)
                row = {
                    "symbol": sym,
                    "mangled": name,
                    "elf_offset": base + off,
                    "agpr_count": int(block.split()[0]),
                    "nt": int(nt[1])
                    if nt
                    else 1
                    if re.search(r"gv7_(rows_)?kernel<", sym)
                    else None,
                }
                for k in [
                    "vgpr_count",
                    "sgpr_count",
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "private_segment_fixed_size",
                    "group_segment_fixed_size",
                    "wavefront_size",
                ]:
                    row[k] = int(fields[k])
                row["register_wave_limit"] = min(
                    8, 512 // ((row["vgpr_count"] + 7) // 8 * 8)
                )
                out.append(row)
    return {"section": section, "kernels": out}


def sample():
    s = sp.check_output(
        PIN + ["rocm-smi", "-d", "1", "--showtemp", "--showclocks"], text=True
    )
    temps = [
        float(v) for v in re.findall(r"Sensor (?:memory|HBM \d+)\) \(C\): ([\d.]+)", s)
    ]
    mhz = int(re.search(r"sclk clock level: .*?\((\d+)Mhz\)", s, re.IGNORECASE)[1])
    assert len(temps) == 5
    return {"time_ns": time.time_ns(), "temps": temps, "hbm": max(temps), "sclk": mhz}


def allowed(m):
    return m["hbm"] <= 62 and m["sclk"] == 1700


def gate(d):
    from concurrent.futures import ThreadPoolExecutor

    samples = []

    def prime():
        api(
            "completion",
            {
                "prompt": "Write a Python program",
                "temperature": 0,
                "n_predict": 96,
                "ignore_eos": True,
                "cache_prompt": False,
            },
        )

    if not d.name.startswith("q38-32768-"):
        prime()
    with ThreadPoolExecutor(1) as pool:
        for i in range(90):
            m = sample()
            samples.append(m)
            if allowed(m):
                return samples
            if m["hbm"] <= 46:
                measure = pool.submit(sample)
                time.sleep([1.55, 1.45, 1.6, 1.5, 1.35][i % 5])
                prime()
                samples.append(measure.result())
                if allowed(samples[-1]):
                    return samples
            (d / "gate.json").write_text(json.dumps(samples))
            time.sleep(2)
    raise RuntimeError("thermal or clock gate failed")


def summary(d):
    r = json.loads((d / "result.json").read_text())
    t = r["timings"]
    log = (d / "server.log").read_text()
    n = int(d.name.split("-")[1])
    assert (
        t["prompt_n"] == n
        and t["cache_n"] == 0
        and len(r["tokens"]) == t["predicted_n"]
    )
    assert t["predicted_n"] == (128 if r.get("gate") else 64)
    if not d.name.endswith("pure"):
        assert "clamping to 7" in log and t["draft_rounds"] > 0
    return {
        "directory": d.name,
        "warmup_requests": log.count("total time =") - 1,
        "request_start_ns": r["start_ns"],
        "request_end_ns": r["end_ns"],
        "timings": t,
        "accL": 1 + t["draft_n_accepted"] / t["draft_rounds"]
        if t.get("draft_rounds")
        else None,
        "tokens": r["tokens"],
        "mt": int(r["mt"]),
        "gate": r.get("gate", []),
        "cmd": r["cmd"],
    }


def profile(d):
    import csv

    info = summary(d)
    f = next(d.glob("*kernel_trace.csv"))
    stats = next(csv.DictReader(next(d.glob("*domain_stats.csv")).open()))
    with f.open("rb") as stream:
        stream.seek(-min(65536, f.stat().st_size), 2)
        last = int(next(csv.reader([stream.readlines()[-1].decode()]))[7])
    cut = last - round(info["timings"]["predicted_ms"] * 1e6)
    phases = {
        p: {"calls": 0, "ns": 0, "symbols": {}, "mma_q_hits": 0}
        for p in ["full", "before_decode", "decode"]
    }
    from functools import lru_cache

    match = re.compile("gv7_|qsa|fattn|flash_attn|ck_tile|fmha", re.IGNORECASE)
    relevant = lru_cache(None)(match.search)
    with f.open() as stream:
        reader = csv.reader(stream)
        header = next(reader)
        assert header[4:9] == [
            "Kernel_Name",
            "Correlation_Id",
            "Start_Timestamp",
            "End_Timestamp",
            "Private_Segment_Size",
        ]
        for row in reader:
            name = row[4]
            start, end = map(int, row[6:8])
            ns = end - start
            for key in ("full", "decode" if start >= cut else "before_decode"):
                p = phases[key]
                p["calls"] += 1
                p["ns"] += ns
                if "flash_attn_ext_mma_q" in name:
                    p["mma_q_hits"] += 1
                if relevant(name):
                    x = p["symbols"].setdefault(
                        name, {"calls": 0, "ns": 0, "scratch_max": 0}
                    )
                    x["calls"] += 1
                    x["ns"] += ns
                    x["scratch_max"] = max(x["scratch_max"], int(row[8]))
    assert phases["full"]["calls"] == int(stats["Calls"]) and phases["full"][
        "ns"
    ] == int(stats["TotalDurationNs"])
    for p in phases.values():
        for x in p["symbols"].values():
            x.update(ms=x["ns"] / 1e6, pct=100 * x["ns"] / p["ns"])
    return dict(
        **info, phases=phases, decode_start_estimate_ns=cut, last_dispatch_end_ns=last
    )


def paired(slots):
    from statistics import mean, stdev

    assert [s["mt"] for s in slots] == [1, 2, 2, 1]
    assert all(allowed(s["gate"][-1]) for s in slots)
    speeds = [s["timings"]["predicted_per_second"] for s in slots]
    delta = [100 * (speeds[b] / speeds[a] - 1) for a, b in [(0, 1), (3, 2)]]
    m = mean(delta)
    half = 12.706204736 * stdev(delta) / 2**0.5
    return {
        "slots": slots,
        "A_tps": mean(speeds[::3]),
        "B_tps": mean(speeds[1:3]),
        "paired_pct": delta,
        "mean_pct": m,
        "ci95_pct": [m - half, m + half],
        "parity": all(s["tokens"] == slots[0]["tokens"] for s in slots),
    }


RECEIPT = ROOT / "ASTRA-AUDIT-3-GV7-NT2-VS-NT3-MI210.json"
CELLS = [f"{arm}-{n}" for arm in ARMS for n in (32768, 65536)]


def clean_path(elf, profiles):
    tiles = [k for k in elf if k["nt"]]
    return (
        {k["nt"] for k in tiles} == {1, 2, 3}
        and all(
            k["private_segment_fixed_size"]
            == k["vgpr_spill_count"]
            == k["sgpr_spill_count"]
            == 0
            for k in tiles
        )
        and bool(profiles)
        and all(
            p["calls"] > 0
            and p["mma_q_hits"] == 0
            and any("gv7_" in s or "qsa_sparse" in s for s in p["symbols"])
            and all(
                x["scratch_max"] == 0 for s, x in p["symbols"].items() if "gv7_" in s
            )
            for p in profiles
        )
    )


def isolated(profile, nt):
    hits = [
        x
        for s, x in profile["phases"]["decode"]["symbols"].items()
        if f"gv7_mt_kernel<{nt}," in s
    ]
    count = sum(x["calls"] for x in hits)
    ns = sum(x["ns"] for x in hits)
    return {
        "calls": count,
        "ns": ns,
        "ms": ns / 1e6,
        "mean_us": ns / 1000 / count if count else None,
    }


def receipt():
    import hashlib

    elf = metadata()
    cells = {}
    for cell in CELLS:

        def path(label, cell=cell):
            return ROOT / (cell + "-" + label)

        a = profile(path("trace"))
        b = profile(path("cap"))
        pairs = paired([summary(path(label)) for label in ("A0", "B0", "B1", "A1")])
        cells[cell] = {
            "default": a,
            "capped": b,
            "abba": pairs,
            "trace_parity": a["tokens"] == b["tokens"],
            "default_nt3": isolated(a, 3),
            "capped_nt2": isolated(b, 2),
            "pure": profile(path("pure")) if cell.startswith("q38") else None,
        }
    all_profiles = [
        c[k]["phases"]["full"]
        for c in cells.values()
        for k in ("default", "capped", "pure")
        if c[k]
    ]
    clean = clean_path(elf["kernels"], all_profiles)
    active = [c for c in cells.values() if c["default_nt3"]["calls"]]
    cap = (
        clean
        and active
        and all(
            c["abba"]["parity"]
            and c["trace_parity"]
            and c["capped_nt2"]["calls"]
            and c["abba"]["ci95_pct"][0] > 0
            for c in active
        )
    )
    result = {
        "version": "3be46ad2a",
        "rationale": "Neither active context has a positive paired lower bound. NT3 has no scratch spills. Low register-limited occupancy alone does not establish a bottleneck. Qwen4 decode uses QSA."
        if not cap
        else "Both active contexts clear the paired performance and token parity gates.",
        "exclusions": "The original incomplete Q38 64K series had inconsistent warmups. All its slots and failed gates are excluded. Only the complete rerun is scored.",
        "warmups": "Q38 32K was cold. Other ABBA cells used an uncached 96-token warmup, repeated as needed to sample active sclk. Counts vary. Compare only within cells. Profile runs are cold.",
        "lib_sha256": hashlib.sha256((BIN / "libggml-hip.so").read_bytes()).hexdigest(),
        "elf": elf,
        "cells": cells,
        "zero_spill_gv7_and_no_generic_fallback": clean,
        "default_mma_q_hits": sum(
            c["default"]["phases"]["full"]["mma_q_hits"] for c in cells.values()
        ),
        "all_mma_q_hits": sum(p["mma_q_hits"] for p in all_profiles),
        "recommendation": "CAP_NT2" if cap else "NO_ACTION",
        "method": {
            "device": "HIP_VISIBLE_DEVICES=0, MI210, rocm-smi -d 1, CPU 0-3, port 18315",
            "control": "GGML_HIP_VATTN_RF7_MT. A=1 (sealed default), B=2 (force NT2 where eligible), 0 forces NT1. No source change.",
            "source": "ggml/src/ggml-cuda/fattn.cu:709 and fattn-gqa-verify.cu:3165-3410",
            "dispatch": "MFMA, D=256, aligned q8_0 K/V, masked KV multiple of 256. Q8 min nq=1. G is grouped rows or nq, normally 1..16. R=G*(Q heads/KV heads) <=192. nrt=ceil(R/16). PREC=0, nrt>=2, KV>=16384 selects NT2 for nrt=2 else NT3. Forced 2/3 bypass KV threshold only, otherwise NT1. Grid x=ceil(nrt/NT). NT3 targets 1 WG/CU, NT2 targets 2. Single-tile template integer is precision. Rows-list has separate kernels. Q38 GQA=12 gives nrt=1 for nq=1 and 6 for nq=8.",
            "registers": "llvm-objdump -h then llvm-readelf -n on embedded gfx90a objects. VGPR count includes AGPR allocation. register_wave_limit=min(8,floor(512/roundUp8(VGPR))) is an upper bound per SIMD, not measured occupancy. Private segment is bytes per lane.",
            "phase": "Full process trace including startup. Estimate decode by subtracting server predicted_ms from last dispatch end, classify by dispatch start. Before_decode includes startup and prefill. Percent of summed kernel ns within phase, including overlaps. Full totals checked against rocprofv3 domain stats.",
            "workload": "Fixed repeated token prefix and Python tutorial suffix, temperature 0, ignore EOS, uncached. 64 tokens per profile, 128 per unprofiled slot. accL=1+accepted/draft_rounds.",
            "gate": "Before each ABBA request, max(memory, HBM0..3)<=62 C and current sclk=1700 MHz. No clock lock or continuous thermal guarantee.",
            "statistics": "Mean of B0/A0 and B1/A1 percentage changes with two-sided paired Student t interval, df=1. Cap only if both active contexts show positive lower bounds and parity. Q4 is a sparse control.",
        },
    }
    RECEIPT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "receipt":
            receipt()
        else:
            arm, n, label = arg.split("-")
            run(arm, int(n), label)
