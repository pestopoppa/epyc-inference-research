"""Pure-CPU Zen 5 48T eval driver for MODEL-DORY2-4B-LOOPED-EVAL-1.

Dry run: nice -n 19 taskset -c 28-31 python3 run_dory2_eval_zen5.py --dry-run
Full run (needs its own 48-95 allocation): python3 run_dory2_eval_zen5.py --run
"""

import argparse
import importlib.util
import json
import os
import re
import subprocess as sp
import sys
from itertools import product
from pathlib import Path
from statistics import median

HERE = Path("/mnt/raid0/llm/tmp/s2_dory2_cpu")
BIN = HERE / "build-cpu/bin"
ROOT = Path("/mnt/raid0/llm/models/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF")
def _find_s1_driver():
    candidates = [
        HERE / "s1_ref/run_dory2_eval_mi210.py",
        Path(__file__).resolve().parent / "run_dory2_eval_mi210.py",
        Path(__file__).resolve().parents[3] / "data/2026-12-25/dory2_4b_looped_eval/run_dory2_eval_mi210.py",
    ]
    return next((p for p in candidates if p.exists()), candidates[0])


S1_DRIVER = _find_s1_driver()
S1_RECEIPT = HERE / "s1_ref/mi210_receipt.json"
RECEIPT = HERE / "MODEL-DORY2-4B-LOOPED-EVAL-1-ZEN5.json"
RUN = HERE / "runs"
PROBE = HERE / "probe_cpu"  # pure-CPU copy of S1 probe, built against build-cpu
BENCH_KV = HERE / "llama-bench-kv"  # optional bench build with --override-kv
BANNED = ("libamdhip64", "librocblas", "libhipblas", "libhsa-runtime64", "libggml-hip", "libcuda")
EXTRA_BANNED = ("librocm", "libkfd", "libhsakmt", "libcudart")
TEMP_MAX_C = 75.0
PORT = 18471
CORES = "48-95"
THREADS = 48
MODES = ["per_loop", "last_loop"]
QUANTS = ["BF16", "Q8_0", "Q4_K_M"]
KS = (1, 2, 3, 4)
ENV = dict(os.environ, HIP_VISIBLE_DEVICES="-1")
NUMA = ["numactl", "--interleave=2,3", "taskset", "-c", CORES]
PII_RE = re.compile(r"(?<![A-Za-z0-9_])\d{12,19}(?![A-Za-z0-9_])")
SMOKE = {"text": "The capital of France is", "limit": 12}
STATE_MIB = 49.22  # GDP + conv checkpoint budget (56 layers * 230400 * 4 bytes)
STATE_BYTES = 56 * 230400 * 4


def load_s1():
    """Import S1 constants (ITEMS, prompts, spec math) without running anything."""
    spec_ = importlib.util.spec_from_file_location("s1_mi210", S1_DRIVER)
    mod = importlib.util.module_from_spec(spec_)
    cwd = Path.cwd()
    os.chdir(HERE)  # S1 mkdirs ./runs at import
    try:
        spec_.loader.exec_module(mod)
    finally:
        os.chdir(cwd)
    return mod


def model(q):
    return ROOT / f"NVIDIA-Nemotron-Labs-Dory2.0-4B-{q}.gguf"


def overrides(k, m):
    return [
        "--override-kv", f"dory2.num_loops=int:{k}",
        "--override-kv", f"dory2.recurrent_kv_cache_mode=str:{m}",
    ]  # fmt: skip


def k10temp_c():
    for d in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        if (d / "name").read_text().strip() == "k10temp":
            vals = [int(p.read_text()) / 1000 for p in d.glob("temp*_input")]
            return max(vals)
    raise RuntimeError("k10temp not found")


def thermal_gate(limit=TEMP_MAX_C):
    t = k10temp_c()
    if t > limit:
        raise RuntimeError(f"k10temp {t:.1f}C > {limit}C")
    return t


def gpu_libs(binary):
    out = sp.check_output(["ldd", str(binary)], text=True, env=ENV)
    return sorted({n for n in BANNED + EXTRA_BANNED if n in out})


def check_binaries(names=("llama-bench", "test-backend-ops", "llama-completion", "llama-server")):
    rows = {}
    for n in names:
        p = BIN / n
        rows[n] = {"exists": p.exists(), "gpu_libs": gpu_libs(p) if p.exists() else None}
    for p in (PROBE, BENCH_KV):
        if p.exists():
            rows[p.name] = {"exists": True, "gpu_libs": gpu_libs(p)}
        else:
            rows[p.name] = {"exists": False, "gpu_libs": None}
    return rows


def binaries_ok(rows, required=("llama-bench", "test-backend-ops")):
    return all(rows[n]["exists"] and not rows[n]["gpu_libs"] for n in required) and all(
        not r["gpu_libs"] for r in rows.values()
    )


def bench_supports_kv(path):
    if not Path(path).exists():
        return False
    res = sp.run(
        [str(path), "--override-kv", "dory2.num_loops=int:1", "--version"],
        capture_output=True, text=True, env=ENV, check=False,
    )  # fmt: skip
    return res.returncode == 0


def bench_bin():
    if BENCH_KV.exists():
        return BENCH_KV
    return BIN / "llama-bench"


def matrix():
    return list(product(QUANTS, KS, MODES))


def eval_matrix():
    return [
        (q, k, m)
        for q in QUANTS
        for k, m in [(1, "per_loop"), (2, "per_loop"), (3, "per_loop"), (4, "per_loop"), (4, "last_loop")]
    ]


def cached(name, fn):
    RUN.mkdir(exist_ok=True)
    p = RUN / f"{name}.json"
    if p.exists():
        return json.loads(p.read_text())
    val = fn()
    p.write_text(json.dumps(val))
    return val


def planned():
    return {
        "test_backend_ops": "test-backend-ops test -b CPU -o GATED_DELTA_NET",
        "bench_cells": len(matrix()),
        "bench_extra": ["pp4 @ k=4 per_loop", "tg1 + tg128 @ k=1 per_loop"],
        "bench_cmd": " ".join(NUMA + ["llama-bench", "-ngl", "0", "-t", str(THREADS), "-r", "3"]),
        "kestrel": [f"BF16 k={k} {m}" for k, m in product(KS, MODES)],
        "eval_cells": len(eval_matrix()),
        "self_spec": QUANTS,
        "server_port_reserved": PORT,
        "cross_device": "mi210_receipt.json",
    }


def dry_run():
    rows = check_binaries()
    models = {q: {"exists": model(q).exists()} for q in QUANTS}
    temp = k10temp_c()
    kv = {
        "llama-bench": bench_supports_kv(BIN / "llama-bench"),
        "custom": BENCH_KV.exists() and bench_supports_kv(BENCH_KV),
    }
    ok = (
        binaries_ok(rows, ("llama-bench", "test-backend-ops"))
        and all(m["exists"] for m in models.values())
        and temp <= TEMP_MAX_C
    )
    report = {
        "binaries": rows,
        "models": models,
        "k10temp_c": temp,
        "k10temp_ok": temp <= TEMP_MAX_C,
        "bench_override_kv": kv,
        "probe_ready": PROBE.exists(),
        "run_ready": ok and PROBE.exists() and any(kv.values()),
        "plan": planned(),
        "ok": ok,
    }
    print(json.dumps(rnd(report), indent=2))
    return 0 if ok else 1


def rnd(x):
    if isinstance(x, float):
        return round(x, 6)
    if isinstance(x, dict):
        return {k: rnd(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v) for v in x]
    return x


def serialize(obj):
    text = json.dumps(rnd(obj), indent=2, allow_nan=False) + "\n"
    if PII_RE.findall(text):
        raise ValueError("12-19 digit literal in receipt")
    return text


def run_cmd(cmd, **kw):
    return sp.run(
        cmd, env=ENV, text=True, encoding="utf-8", errors="replace",
        capture_output=True, check=True, **kw,
    )  # fmt: skip


def parse_tbo(text):
    rect = [x for x in text.splitlines() if "key_size=64" in x and "head_size=32," in x]
    m = re.search(r"(\d+)/(\d+) tests passed", text)
    ok, total = map(int, m.groups()) if m else (0, 0)
    return {
        "passed": ok,
        "total": total,
        "rect_cases": len(rect),
        "rect_pass": sum("OK" in x for x in rect),
        "rect_shape": "64x32",
    }


def run_tbo():
    def _go():
        thermal_gate()
        r = sp.run(
            NUMA + [str(BIN / "test-backend-ops"), "test", "-b", "CPU", "-o", "GATED_DELTA_NET"],
            env=ENV, text=True, encoding="utf-8", errors="replace",
            capture_output=True, check=False,
        )  # fmt: skip
        return dict(parse_tbo(r.stdout + r.stderr), returncode=r.returncode)

    return cached("tbo", _go)


def bench_one(q, k, m, extra, label):
    def _go():
        thermal_gate()
        cmd = NUMA + [
            str(bench_bin()), "-m", str(model(q)), "-ngl", "0", "-t", str(THREADS), "-r", "3",
            "-o", "json", *extra, *overrides(k, m),
        ]  # fmt: skip
        rows = json.loads(run_cmd(cmd).stdout)
        return {"q": q, "k": k, "mode": m, "label": label, "results": rows, "k10temp_c": k10temp_c()}

    return cached(f"bench-{label}-{q}-{k}-{m}", _go)


def run_bench():
    out = []
    for q, k, m in matrix():
        r = bench_one(q, k, m, ["-p", "512", "-n", "128"], "pp512_tg128")
        pp, tg = r["results"]
        r.update(pp512=pp["avg_ts"], tg128=tg["avg_ts"])
        print(f"  [bench] {q} k={k} {m}: pp512={r['pp512']:.1f} tg128={r['tg128']:.1f} t/s", flush=True)
        out.append(r)
    extras = []
    for q in QUANTS:
        a = bench_one(q, 4, "per_loop", ["-p", "4", "-n", "0"], "pp4")
        b = bench_one(q, 1, "per_loop", ["-p", "0", "-n", "1,128"], "tg1_tg128")
        extras.append({"q": q, "pp4_k4": a, "tg_k1": b})
    return out, extras


def probe(q, k, m, requests):
    thermal_gate()
    cmd = NUMA + [
        str(PROBE), str(model(q)), *overrides(k, m),
        "--device", "none", "--threads", str(THREADS),
    ]  # fmt: skip
    res = sp.run(
        cmd, input="".join(json.dumps(r) + "\n" for r in requests),
        env=ENV, text=True, encoding="utf-8", errors="replace",
        capture_output=True, check=True,
    )  # fmt: skip
    rows = [json.loads(x) for x in res.stdout.splitlines()]
    if len(rows) != len(requests):
        raise RuntimeError("probe row count mismatch")
    return rows


def run_parity(s1):
    fresh, oneshot = [], []
    for k, m in product(KS, MODES):
        f = cached(
            f"parity-fresh-{k}-{m}",
            lambda k=k, m=m: s1.summarize_parity(
                k, m, probe("BF16", k, m, [{"text": s1.PARITY_TEXT, "parity": True}])[0]
            ),
        )
        c = cached(
            f"parity-oneshot-{k}-{m}",
            lambda k=k, m=m: s1.summarize_parity(
                k, m, probe("BF16", k, m, [{"text": s1.PARITY_TEXT, "parity": True, "control": True}])[0]
            ),
        )
        print(f"  [parity] k={k} {m}: fresh_tie={f['tie_safe']} oneshot_tie={c['tie_safe']}", flush=True)
        fresh.append(f)
        oneshot.append(c)
    return fresh, oneshot


def run_eval(s1):
    scores, direct = [], []
    n = len(s1.ITEMS)
    for q, k, m in eval_matrix():
        def _go(q=q, k=k, m=m):
            rows = probe(
                q, k, m,
                [{"text": s1.prompt(x), "limit": 96} for x, _ in s1.ITEMS]
                + [{"text": s1.direct(x), "limit": 64} for x, _ in s1.ITEMS],
            )
            return {"eval": s1.score(q, k, m, rows[:n]), "direct": s1.score(q, k, m, rows[n:])}

        pair = cached(f"eval-{q}-{k}-{m}", _go)
        print(
            f"  [eval] {q} k={k} {m}: reason={pair['eval']['solved']}/{n} direct={pair['direct']['solved']}/{n}",
            flush=True,
        )
        scores.append(pair["eval"])
        direct.append(pair["direct"])
    return scores, direct


def run_selfspec(s1, benchmarks, tbo_extra, eval_rows=None):
    out = []
    n = len(s1.ITEMS)
    for q in QUANTS:
        def _go(q=q):
            if eval_rows is not None:
                e4 = next(
                    r for r in eval_rows if r["q"] == q and r["k"] == 4 and r["mode"] == "per_loop"
                )
                t4 = e4["items"]
            else:
                req = [{"text": s1.prompt(x), "limit": 96} for x, _ in s1.ITEMS]
                t4 = probe(q, 4, "per_loop", req)
            v = probe(
                q, 4, "per_loop",
                [{"text": "The first five prime numbers in increasing order are 2, 3, 5, 7, 11.", "verify": True}],
            )
            verify_samples = [ms for r in v for ms in r["ms"]]
            forced = [
                {"text": s1.prompt(x), "force": r["ids"]}
                for (x, _), r in zip(s1.ITEMS, t4, strict=True)
            ]
            d1 = probe(q, 1, "per_loop", forced)
            assert len(d1) == n
            res = s1.spec(q, benchmarks, t4, d1, verify_samples)
            e = next(x for x in tbo_extra if x["q"] == q)
            res["measured_pp4_k4_ms"] = 4000 / e["pp4_k4"]["results"][0]["avg_ts"]
            res["state_checkpoint_mib"] = STATE_MIB
            res["state_checkpoint_bytes"] = STATE_BYTES
            return res

        r = cached(f"selfspec-{q}", _go)
        print(
            f"  [self_spec] {q}: top1={r['teacher_forced_top1']:.3f} speedup={r['estimated_speedup']:.3f}x",
            flush=True,
        )
        out.append(r)
    return out


def compare_devices(zen, mi):
    rows = []
    for z in zen:
        g = next(
            (b for b in mi["benchmarks"] if (b["q"], b["k"], b["mode"]) == (z["q"], z["k"], z["mode"])),
            None,
        )
        if g:
            rows.append(
                {
                    "q": z["q"], "k": z["k"], "mode": z["mode"],
                    "zen5_tg128": z["tg128"], "mi210_tg128": g["tg128"],
                    "tg128_mi210_over_zen5": g["tg128"] / z["tg128"],
                    "zen5_pp512": z["pp512"], "mi210_pp512": g["pp512"],
                    "pp512_mi210_over_zen5": g["pp512"] / z["pp512"],
                }
            )  # fmt: skip
    return rows


def frontier(rows, fields):
    def dom(a, b):
        return all(a[x] >= b[x] for x in fields) and any(a[x] > b[x] for x in fields)

    return [(r["q"], r["k"], r["mode"]) for r in rows if not any(dom(s, r) for s in rows)]


def build_receipt(parts, mi):
    def parity_ok(rows):
        return all(r["tie_safe"] for r in rows if r["mode"] == "per_loop")

    fresh_ok = parity_ok(parts["kestrel"])
    oneshot_ok = parity_ok(parts["oneshot"])
    replay_ok = all(all(r.get("replay_exact", [])) for r in parts["oneshot"])
    cmp_rows = compare_devices(parts["benchmarks"], mi)
    return {
        "task": RECEIPT.stem,
        "hardware": "Zen 5 NUMA nodes 2+3 cores 48-95, 48T, pure CPU, HIP_VISIBLE_DEVICES=-1",
        "binaries": parts["binaries"],
        "tbo": parts["tbo"],
        "benchmarks": parts["benchmarks"],
        "bench_extra": parts["bench_extra"],
        "speed_frontier": frontier(parts["benchmarks"], ["pp512", "tg128"]),
        "kestrel": parts["kestrel"],
        "one_shot_prefill": parts["oneshot"],
        "eval": parts["eval"],
        "direct_eval": parts["direct_eval"],
        "quality_frontier": frontier(
            [dict(r, negative_ms=-r["wall_ms"]) for r in parts["eval"]], ["accuracy", "negative_ms"]
        ),
        "self_spec": parts["self_spec"],
        "cross_device": {
            "rows": cmp_rows,
            "median_tg128_mi210_over_zen5": median(r["tg128_mi210_over_zen5"] for r in cmp_rows) if cmp_rows else None,
            "median_pp512_mi210_over_zen5": median(r["pp512_mi210_over_zen5"] for r in cmp_rows) if cmp_rows else None,
            "mi210_parity_per_loop_tie_safe": mi["verdict"]["per_loop_tie_safe"],
            "mi210_fresh_prefix_per_loop_tie_safe": mi["verdict"].get("fresh_prefix_per_loop_tie_safe"),
            "zen5_parity_per_loop_tie_safe": fresh_ok and oneshot_ok,
            "zen5_fresh_prefix_per_loop_tie_safe": fresh_ok,
            "zen5_one_shot_per_loop_tie_safe": oneshot_ok,
        },
        "verdict": {
            "no_gpu_libs": binaries_ok(parts["binaries"]),
            "tbo_all_pass": parts["tbo"]["total"] > 0 and parts["tbo"]["passed"] == parts["tbo"]["total"],
            "per_loop_bit_exact": all(r["bit_exact"] for r in parts["kestrel"] if r["mode"] == "per_loop"),
            "replay_bit_exact": replay_ok,
            "fresh_prefix_per_loop_tie_safe": fresh_ok,
            "one_shot_per_loop_tie_safe": oneshot_ok,
            "per_loop_tie_safe": fresh_ok and oneshot_ok,
        },
    }  # fmt: skip


def full_run():
    rows = check_binaries()
    if not binaries_ok(rows):
        raise SystemExit("GPU libs found or binaries missing")
    if not PROBE.exists():
        raise SystemExit(f"missing pure-CPU probe {PROBE}")
    if not bench_supports_kv(bench_bin()):
        raise SystemExit("llama-bench lacks --override-kv; build a patched pure-CPU copy")
    s1 = load_s1()
    mi = json.loads(S1_RECEIPT.read_text())
    print("[stage 1/5] CPU test-backend-ops GATED_DELTA_NET", flush=True)
    parts = {"binaries": rows, "tbo": run_tbo()}
    print(f"  tbo={parts['tbo']}", flush=True)
    print("[stage 2/5] Zen 5 48T llama-bench matrix", flush=True)
    parts["benchmarks"], parts["bench_extra"] = run_bench()
    print(f"  bench={len(parts['benchmarks'])} cells + {len(parts['bench_extra'])} extras", flush=True)
    print("[stage 3/5] Kestrel parity (BF16 k=1..4 fresh-prefix & one-shot)", flush=True)
    parts["kestrel"], parts["oneshot"] = run_parity(s1)
    print("[stage 4/5] Eval + direct_eval Pareto", flush=True)
    parts["eval"], parts["direct_eval"] = run_eval(s1)
    print("[stage 5/5] Self-spec k=1->k=4 + SandRunes #322 verify4", flush=True)
    parts["self_spec"] = run_selfspec(s1, parts["benchmarks"], parts["bench_extra"], parts["eval"])
    RECEIPT.write_text(serialize(build_receipt(parts, mi)))
    print(RECEIPT, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--run", action="store_true")
    a = ap.parse_args(argv)
    if a.dry_run:
        return dry_run()
    full_run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
