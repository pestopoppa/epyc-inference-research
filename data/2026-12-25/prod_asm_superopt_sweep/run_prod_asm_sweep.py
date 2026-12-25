"""Run from this directory using /usr/bin/python3.12 on CPU 12-15."""

import csv
import json
import os
import re
import subprocess as sp
import sys
import time
from collections import Counter
from math import sqrt
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parent
os.environ.update(
    HIP_VISIBLE_DEVICES="0",
    OPENBLAS_NUM_THREADS="1",
    TMPDIR=str(ROOT),
    PYTHONDONTWRITEBYTECODE="1",
)
sys.dont_write_bytecode = True
sys.path[:0] = [
    str(ROOT.parent / "s1_ak_isa_superopt"),
    "/mnt/raid0/llm/venv/lib/python3.12/site-packages",
]
GPU = ["taskset", "-c", "0-3"]
N = 65536
names = ["mx0", "mx1", "mx2", "quant0", "quant1", "vec0", "pair0", "unpack"]
receipt = Path("PROD-ASM-SUPEROPT-SWEEP-MI210.json")


def audit(directory):
    import gfx90a_hazard_gate as gate

    out = {}
    for path in directory.glob("prod_asm_sweep_gfx90a-*.s"):
        src = path.read_text()
        result = gate.audit(src.expandtabs())
        out[path.name] = result
        if "gfx90a.s" not in path.name:
            continue
        assert result["status"] in ("OK", "HAZARDS") and not any(
            "MFMA" in f["rule"] for f in result["findings"]
        )
        for match, agpr in zip(
            re.finditer(
                r"^(\w+):[ \t]+; @\1\n(.*?); Occupancy: (\d+)",
                src,
                re.DOTALL | re.MULTILINE,
            ),
            re.findall(r"\.agpr_count:\s+(\d+)", src),
            strict=True,
        ):
            name, body, occ = match.groups()
            ops = Counter(re.findall(r"^\s*([a-z]\w+)\s", body, re.MULTILINE))
            row = {
                k: int(re.search(key + r": (\d+)", body)[1])
                for k, key in [
                    ("VGPR", "NumVGPRsForWavesPerEU"),
                    ("ScratchSize", "ScratchSize"),
                ]
            }
            row.update(
                AGPR=int(agpr),
                occupancy=int(occ),
                opcodes=ops,
                **{
                    k: sum(
                        v
                        for op, v in ops.items()
                        if op.startswith(p)
                        and not op.startswith(
                            (
                                "s_load",
                                "s_wait",
                                "s_end",
                                "s_branch",
                                "s_cbranch",
                                "s_nop",
                            )
                        )
                    )
                    for k, p in [("VALU", "v_"), ("SALU", "s_")]
                },
            )
            assert not row["ScratchSize"] and int(occ) >= 8
            meta = src.split(".name:           " + name + "\n")[1].split(
                ".wavefront_size:"
            )[0]
            row["spills"] = sum(
                int(re.search(r"\." + kind + r"_spill_count:\s+(\d+)", meta)[1])
                for kind in ("sgpr", "vgpr")
            )
            row["gate"] = gate.audit(
                (name + ":\n" + body.split(".amdhsa_kernel")[0]).expandtabs()
            )
            row["mfma_hazards"] = sum(
                "MFMA" in f["rule"] for f in row["gate"]["findings"]
            )
            assert not row["mfma_hazards"] and not row["spills"]
            out[name] = row
    assert set(names) <= out.keys()
    return out


def verify(exe):
    import numpy as np
    from ak_nocompiler_cert_fp64_oracle import evaluate_fp64_oracle_ceiling as oracle

    rng = np.random.default_rng(413)

    def rand(cols):
        return rng.integers(0, 256, (N, cols), dtype=np.uint8)

    a, w, m = rand(36), rand(34), rand(17)
    a[:, :2].view("f2")[:, 0] = rng.uniform(0.01, 2, N)
    w[:, :2].view("f2")[:, 0] = rng.uniform(-1, 1, N)
    w[:6, :2].view("u2")[:, 0] = [0, 32768, 1, 31744, 64512, 32256]
    m[:, 0] = rng.integers(90, 145, N)
    m[:4, 0] = [0, 1, 2, 254]
    m[:, 1:3].view("u2")[:, 0] = np.arange(N)
    x = rng.uniform(-50, 50, (N, 32)).astype("f4")
    x[:8] = np.array(
        [
            0.0,
            -0.0,
            np.nextafter(np.float32(0), np.float32(1)),
            1.0e-38,
            np.nan,
            np.inf,
            -np.inf,
            0.0,
        ],
        dtype="f4",
    )[:, None]
    x[7, :7] = [127, 0.5, -0.5, 0.49999997, -0.49999997, 1.5, -1.5]
    x[8, 1] = np.nan
    for name, data in zip("awmx", [a, w, m, x]):
        data.tofile(name + ".bin")
    sp.run(GPU + [exe], check=True)

    def read(i, t):
        return np.fromfile(f"out{i}.bin", t).reshape(N, -1)

    lut = np.array(
        [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype="i1"
    )
    low = m[:, 1:3]
    expected = np.tile(
        np.concatenate([np.tile(lut[low & 15], 2), np.tile(lut[low >> 4], 2)], 1), 3
    )
    raw = read(7, "i1")
    report = {
        "unpack": [
            int((z == e).all(1).sum())
            for z, e in zip(np.split(raw, 3, 1), np.split(expected, 3, 1))
        ]
    }
    aq = a[:, 4:].view("i1").astype("d")
    da = a[:, :2].view("f2").astype("d")
    previous_errors = np.seterr(all="ignore")
    for k in (0, 1, 2, 5, 6):
        width = {5: 8, 6: 16}.get(k, 32)
        if k < 3:
            q = np.concatenate([lut[m[:, 1:] & 15], lut[m[:, 1:] >> 4]], 1)
            dw = np.exp2(m[:, :1].astype("d") - 128)
        else:
            q = w[:, 2:].view("i1")
            dw = w[:, :2].view("f2").astype("d")
        dots = (q * aq).reshape(N, -1, width).sum(2)
        scale = (dw * da).astype("f4").astype("d")
        ref = (dots * scale).astype("f4")
        if k == 6:
            ref += np.float32(0)
        got = read(k, "f4")
        finite = np.isfinite(ref)
        valid = (ref.view("u4") == got.view("u4")) | (np.isnan(ref) & np.isnan(got))
        base = read(0 if k < 3 else k, "f4")
        mask = finite & np.broadcast_to(np.isfinite(scale), ref.shape)
        audit64 = oracle(
            lambda s, d: (s * d).astype("f4").astype("d"),
            (np.broadcast_to(scale, ref.shape)[mask], dots[mask]),
            base[mask],
            got[mask],
        )
        report[names[k]] = {
            "total": got.size,
            "matched": int(valid.sum()),
            "bit_diffs": int((got.view("u4") != base.view("u4")).sum()),
            "oracle": audit64,
            "nonfinite": int((~finite).sum()),
        }
    d = (np.fmax.reduce(abs(x.astype("d")), axis=1) / 127).astype("f4")
    z = np.where(d[:, None] > 0, (x.astype("d") / d[:, None]).astype("f4"), 0.0)

    def rounded(v):
        return np.copysign(np.floor(abs(v) + 0.5), v)

    valid = np.isfinite(z)
    for k in (3, 4):
        got = read(k, "u1")
        qs = got[:, 4:].view("i1")
        base = read(3, "u1")
        ds = got[:, :2].view("f2").ravel()
        ref = d.astype("f2")
        report[names[k]] = {
            "total": int(valid.sum()),
            "matched": int((qs[valid] == rounded(z[valid].astype("d"))).sum()),
            "undefined_nonfinite_casts": int((~valid).sum()),
            "bit_diffs": int((got != base).sum()),
            "scale_errors": int(
                (
                    ~(
                        (ds.view("u2") == ref.view("u2"))
                        | (np.isnan(ds) & np.isnan(ref))
                    )
                ).sum()
            ),
            "sum_errors": int(np.count_nonzero(got[:, 2:4])),
            "oracle": oracle(
                rounded, (z[valid],), base[:, 4:].view("i1")[valid], qs[valid]
            ),
        }
    np.seterr(**previous_errors)
    return report


def sensors():
    card = json.loads(
        sp.check_output(
            GPU + ["rocm-smi", "-d", "1", "--showtemp", "--showclocks", "--json"]
        )
    )["card1"]
    temp = max(float(v) for k, v in card.items() if "HBM" in k or "memory" in k)
    return temp, int(re.search(r"\d+", card["sclk clock speed:"])[0])


def slot(p, k):
    def send(x):
        print(x, file=p.stdin, flush=True)

    for _ in range(24):
        (sensor,) = Path("/sys/bus/pci/devices/0000:43:00.0/hwmon").glob(
            "hwmon*/temp3_input"
        )
        deadline = time.monotonic() + 120
        while int(sensor.read_text()) > 48000:
            if time.monotonic() > deadline:
                break
            time.sleep(1)
        send(k)
        if p.stdout.readline().strip() != "ready":
            raise RuntimeError("Warmup failed")
        temp, clk = sensors()
        print("pre", k, temp, clk, flush=True)
        if temp > 62 or clk != 1700:
            send(0)
            time.sleep(3 if temp > 62 else 0.2)
            continue
        send(1)
        reps, ms = p.stdout.readline().split()
        if float(ms) >= 15:
            return {
                "kernel": names[k],
                "HBM_C": temp,
                "sclk_MHz": clk,
                "reps": int(reps),
                "ms": float(ms),
                "ms_per_launch": float(ms) / int(reps),
            }
    raise RuntimeError(("slot failed", temp, clk))


def ci(v):
    delta = 4.302653 * stdev(v) / sqrt(3)
    return [mean(v) - delta, mean(v) + delta]


def decide(epochs, eligible):
    a, b = ([e[k] for e in epochs] for k in ("A_ms", "B_ms"))
    speeds = [100 * (x / y - 1) for x, y in zip(a, b)]
    clear = ci(a)[0] > ci(b)[1]
    verdict = "NO_KEEP"
    if min(speeds) >= 5 and clear and eligible:
        verdict = "GO"
    elif 2 <= min(speeds) < 5 and eligible:
        verdict = "MARGINAL"
    return {
        "epochs": epochs,
        "speedup_pct": speeds,
        "mean_pct": mean(speeds),
        "median_pct": median(speeds),
        "ci95_A_ms": ci(a),
        "ci95_B_ms": ci(b),
        "ci95_paired_pct": ci(speeds),
        "nonoverlap": clear,
        "eligible": eligible,
        "verdict": verdict,
    }


def timing(exe, eligible):
    data = {}
    for a, b in [(0, 1), (0, 2), (3, 4)]:
        epochs = []
        for i in range(3):
            with sp.Popen(
                GPU + [exe, "time"], stdin=sp.PIPE, stdout=sp.PIPE, text=True
            ) as p:
                try:
                    slots = [slot(p, k) for k in (a, b, b, a)]
                finally:
                    print(-1, file=p.stdin, flush=True)
            assert p.returncode == 0
            x, y, z, t = [s["ms_per_launch"] for s in slots]
            epochs.append(
                {
                    "slots": slots,
                    "A_ms": (x + t) / 2,
                    "B_ms": (y + z) / 2,
                    "speedup_pct": 100 * ((x + t) / (y + z) - 1),
                }
            )
            with Path("epoch_samples.jsonl").open("a") as log:
                print(json.dumps({"exe": exe, "index": i, **epochs[-1]}), file=log)
            print(exe, names[b], i, epochs[-1]["speedup_pct"], flush=True)
        data[names[b]] = decide(epochs, eligible)
    return data


def profile(exe, k):
    import tempfile

    dest = Path(tempfile.mkdtemp(dir=ROOT, prefix="counter_" + names[k]))
    with (dest / "log").open("w") as log:
        sp.run(
            GPU
            + [
                "rocprofv3",
                "-i",
                "pmc.txt",
                "-d",
                str(dest),
                "--",
                exe,
                "profile",
                str(k),
            ],
            check=True,
            stdout=log,
            stderr=log,
        )
    return read_profile(dest, k)


def read_profile(dest, k):
    with next(dest.rglob("*agent_info.csv")).open() as f:
        (agent,) = [
            r["Node_Id"]
            for r in csv.DictReader(f)
            if r["Agent_Type"] == "GPU" and int(r["Location_Id"]) == 0x4300
        ]
    counters = {key: [] for key in ["SQ_INSTS_VALU", "SQ_INSTS_SALU", "FETCH_SIZE"]}
    with next(dest.rglob("*counter_collection.csv")).open() as f:
        for r in csv.DictReader(f):
            if r["Kernel_Name"] != names[k]:
                continue
            assert r["Agent_Id"] == agent and not int(r["Scratch_Size"])
            assert int(r["Grid_Size"]) == (1 << 22) * [1, 1, 1, 32, 32, 4, 2][k]
            counters[r["Counter_Name"]].append(float(r["Counter_Value"]))
    assert all(len(v) == 6 and min(v) > 0 for v in counters.values()), counters
    return {key: median(v[1:]) for key, v in counters.items()}


def exact(v):
    return (
        set(v) == set(names)
        and v["unpack"] == [N] * 3
        and all(
            row["total"] == row["matched"]
            and row["bit_diffs"] == 0
            and not row.get("scale_errors")
            and not row.get("sum_errors")
            and row["oracle"]["verdict"] == "PASS"
            and row["oracle"]["candidate_errors"]["max_ulp"] == 0
            for k, row in v.items()
            if k != "unpack"
        )
    )


def run():
    Path("pmc.txt").write_text("pmc: SQ_INSTS_VALU SQ_INSTS_SALU FETCH_SIZE\n")
    r = {}
    for key, exe in [("strict", "./bench"), ("stock", "./stock/bench")]:
        data = r[key] = {"isa": audit(Path(exe).parent), "verification": verify(exe)}
        assert exact(data["verification"])
        eligible = all(v.get("status", "OK") == "OK" for v in data["isa"].values())
        data["counters"] = {names[k]: profile(exe, k) for k in range(7)}
        receipt.write_text(json.dumps(r, indent=2))
        data["comparisons"] = timing(exe, eligible)
        receipt.write_text(json.dumps(r, indent=2))


FLAGS = ["-O3", "--offload-arch=gfx90a", "-save-temps"]
STRICT = ["-DUNPACED_CONTROL", "-mllvm", "-amdgpu-waitcnt-forcezero"]
SOURCE = "prod_asm_sweep_gfx90a.hip"


def build():
    Path("stock").mkdir(exist_ok=True)
    Path("stock/measured.hip").write_bytes(Path(SOURCE).read_bytes())
    for folder, extra in [("stock", []), (".", STRICT)]:
        sp.run(
            [
                "nice",
                "-n",
                "19",
                "taskset",
                "-c",
                "12-15",
                "hipcc",
                *FLAGS,
                *extra,
                str(ROOT / SOURCE),
                "-o",
                "bench",
            ],
            cwd=folder,
            check=True,
        )


def summarize(r):
    import hashlib

    r["protocol"] = {
        "reference": "3be46ad2aeaff3f2907535607935b1ed50b7249c",
        "device": "AMD Instinct MI210 gfx90a HIP:0 0000:43:00.0 rocm-smi -d 1",
        "compiler": "HIP 6.2.41133 AMD clang 18.0.0git",
        "source_sha256": hashlib.sha256(Path(SOURCE).read_bytes()).hexdigest(),
        "measured_source": "stock/measured.hip",
        "measured_sha256": hashlib.sha256(
            Path("stock/measured.hip").read_bytes()
        ).hexdigest(),
        "source_note": "Formatted source uses paced discarded warmup for stock timing. The original source in stock/measured.hip was used for profiling and diagnostic timing. Device assembly matches after compilation identifier normalization.",
        "primary": "stock",
        "scope": "Standalone inner loops, contiguous full blocks, independent per-lane outputs. No model execution, MoE routing, cross-lane output reduction or cache reuse across rows.",
        "inputs": "Seed 413. MX low 16 bits enumerate 0..65535 with random remaining bytes. Unpack also repeats each 16-bit word in both halves. Timing uses 4194304 blocks with constant byte fills.",
        "oracle": "FP64 with IEEE rounding at production steps. Signed zeros compared by bits, NaNs by class. Nonfinite float-to-integer conversions have no defined IEEE integer result and are checked against GPU baseline bytes only.",
        "edge_cases": [
            "NaN",
            "positive and negative infinity",
            "subnormal",
            "signed zero",
            "halfway and immediately below half",
        ],
        "timing": "Three independent processes per comparison, each ABBA. Discard warmups, calibrate to 22 ms per HIP event batch, minimum 15 ms. Check max HBM and memory sensor <=62 C and sclk 1700 MHz before release. Normalize by dispatch count. Student t 95% CIs over three epoch means (df=2).",
        "counters": "rocprofv3 on separate dispatches, median of last five of six. Static SALU excludes loads, waits, nops, branches and endpgm.",
        "strict": "Diagnostic only. Forced waits interfere with scheduling. No promotion from this build.",
        "stock_gate": "The supplied checker only retires VMEM on vmcnt(0). It flags register reuse after partial waits. Findings preserved and promotion blocked on affected kernels.",
    }
    for key, folder in [("stock", Path("stock")), ("strict", Path("."))]:
        d = r[key]
        d["flags"] = FLAGS + (STRICT[1:] if key == "strict" else [])
        d["timing_warmup"] = (
            "continuous"
            if key == "strict"
            else "100 us pause after each discarded dispatch during sensor query"
        )
        if key == "stock" and Path("paced/bench").exists():
            paced = Path("paced")

            def normalized(path):
                src = next(path.glob("*-gfx90a.s")).read_text()
                return re.sub("__hip_cuid_[a-f0-9]+", "ID", src)

            assert normalized(folder) == normalized(paced)
            paced_audit = audit(paced)
            original = audit(folder)
            assert all(
                paced_audit[k] == original[k] for k in original if "-host-" not in k
            )
            d["paced_host_gate"] = next(
                v for k, v in paced_audit.items() if "-host-" in k
            )
            d["timing_binary_sha256"] = hashlib.sha256(
                (paced / "bench").read_bytes()
            ).hexdigest()
            d["timing_source_sha256"] = hashlib.sha256(
                (paced / SOURCE).read_bytes()
            ).hexdigest()
            d["timing_device_isa_matches_profile"] = True
        d["isa"] = audit(folder)
        d["assembly_sha256"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.glob("prod_asm_sweep_gfx90a-*.s")
        }
        d["binary_sha256"] = hashlib.sha256((folder / "bench").read_bytes()).hexdigest()
        d["counter_files"] = {}
        for i, k in enumerate(names[:7]):
            paths = sorted(
                ROOT.glob("counter_" + k + "*"),
                key=lambda x: x.stat().st_mtime,
                reverse=True,
            )
            path = paths[int(key == "strict")]
            assert read_profile(path, i) == d["counters"][k]
            d["counter_files"][k] = str(path.relative_to(ROOT))
        assert exact(d["verification"])
        for name, c in d["comparisons"].items():
            base = name[:-1] + "0"
            ok = all(d["isa"][k]["gate"]["status"] == "OK" for k in (base, name))
            c.update(decide(c["epochs"], ok))
            c["counter_change_pct"] = {
                k: 100 * (v / d["counters"][base][k] - 1)
                for k, v in d["counters"][name].items()
            }
    r["loops"] = {}
    for name, target, variants, reason in [
        (
            "MXFP4",
            "vecdotq.cuh:34-54,340-362 (mmvq.cu:2073)",
            ["mx1", "mx2"],
            "VDR4 uses 24 permutes and eight signed dot4 operations. mx1 folds selector AND/OR into BFI. mx2 also clamps shifted UE8M0 bits with unsigned max before halving.",
        ),
        (
            "quantize_q8_1",
            "quantize.cu:30-144",
            ["quant1"],
            "Q8_0 ds_mode=0. Preserve both IEEE divisions and swizzle/DPP max. BFI inserts sign into 0.5 before truncation, masking magnitudes below 0.5. One byte per lane.",
        ),
        (
            "vec_dot_q8_0_q8_1",
            "vecdotq.cuh:245-256,1110-1124",
            [],
            "Eight int8 products use exactly two accumulating v_dot4c_i32_i8, two half conversions, one int conversion and two scale multiplies. No separate integer adds.",
        ),
        (
            "q8m1",
            "mmq-q8-m1.cu:191-220",
            [],
            "16 int8 products use four v_alignbyte_b32 and four accumulating v_dot4c_i32_i8. The 68-byte pair uses the quad DPP bridge. No separate integer adds.",
        ),
    ]:
        choices = r["stock"]["comparisons"]
        best = max(variants, key=lambda k: choices[k]["mean_pct"]) if variants else None
        r["loops"][name] = {
            "target": "ggml/src/ggml-cuda/" + target,
            "mechanism": reason,
            "candidates": variants,
            "best_measured": best,
            "verdict": choices[best]["verdict"] if best else "NO_KEEP",
            "basis": "ABBA"
            if best
            else "STOP_ON_FUTILITY: native dot4 instruction minimum. No measured speedup or quantitative runtime bound inferred.",
        }
    receipt.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if "--summarize" not in sys.argv:
        build()
        run()
    summarize(json.loads(receipt.read_text()))
