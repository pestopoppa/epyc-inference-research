#!/usr/bin/env python3
"""MI210 batch-invariance probe + C8-1-H17 long-context HBM-utilization profile.

Gate A (MI210-BATCH-INVARIANCE-PROBE-1 / GGML-DETERMINISTIC-KNOB):
  Qwen3.8-27B-Q8_0 + DFlash2-Q8_0 llama-server, greedy temp=0 seed=42, 8 prompts x 128 tok.
  DEFAULT (GGML_HIP_Q8_{MF,SKINNY}_DET=0) vs DETERMINISTIC (=1), np in {1,4,8}, 3 request orders
  (forward, reversed, rotated). Records flip rate vs np=1/forward baseline, permutation self-flip
  rate, and aggregate tok/s overhead % of DET=1 vs DEFAULT.
Gate B (C8-1-H17): llama-bench tg32 / pp8 at depth d in {0,32k,64k,128k}; effective HBM GB/s =
  (weight_bytes + kv_bytes(d)) * tok_s / 1e9 vs MI210 1638 GB/s peak; target 40%, headroom gate 10%.
Re-execs under: region-lock run --slot mi210-run --pin --gpu-quiet exclusive.
Receipt: data/c26-campaign-20261130/MI210-BATCH-INVARIANCE-AND-H17.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import signal
import struct
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock"
WT = Path("/mnt/raid0/llm/worktrees-cow/worktrees/s1-postv11-gpu-20261203")
BIN = WT / "build-hip/bin"
MODEL = "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"
DRAFT = "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf"
PROMPT_DIR = Path("/mnt/raid0/llm/tmp/df2-lat-prompts-20261203")
OUTPUT = ROOT / "data/c26-campaign-20261130/MI210-BATCH-INVARIANCE-AND-H17.json"
LOG_DIR = OUTPUT.parent / "mi210-bi-h17-logs"
ENV = {"HIP_VISIBLE_DEVICES": "0", "LLAMA_KV_HEAD_MAJOR": "1", "GGML_HIP_I8PC": "1"}
MODES = {"DEFAULT": {"GGML_HIP_Q8_MF_DET": "0", "GGML_HIP_Q8_SKINNY_DET": "0"},
         "DET": {"GGML_HIP_Q8_MF_DET": "1", "GGML_HIP_Q8_SKINNY_DET": "1"}}
SERVER_BASE = ["-ngl", "99", "-ngld", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-c", "32768",
               "--kv-unified", "--no-mmap", "--device", "ROCm0", "--device-draft", "ROCm0",
               "--spec-type", "draft-dflash", "--spec-draft-n-max", "7", "--temp", "0", "--seed", "42"]
NPS = (1, 4, 8)
ORDERS = ("forward", "reversed", "rotated")
N_PROMPTS, MAX_TOK = 8, 128
DEPTHS = (0, 32768, 65536, 131072)
BENCH_BASE = ["-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-r", "3", "-o", "json"]
BENCH_TESTS = {"tg32": ["-n", "32", "-p", "0"], "pp8": ["-n", "0", "-p", "8"]}
HBM_PEAK_GBS = 1638.0
HBM_TARGET_PCT = 40.0
HEADROOM_PCT = 10.0
Q8_0_BYTES_PER_ELEM = 34 / 32


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def save(data: dict) -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, OUTPUT)


def git_sha() -> str:
    p = subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "-C", str(WT), "status", "--porcelain", "-uno"], capture_output=True,
                           text=True, check=False).stdout.strip()
    return p.stdout.strip() + ("-dirty" if dirty else "")


def load_prompts() -> tuple[list[dict], str]:
    lines = [json.loads(ln) for ln in (PROMPT_DIR / "dev12.jsonl").read_text().splitlines() if ln.strip()]
    rows = [{"id": r.get("id", f"dev12-{i}"), "prompt": r.get("prompt"), "messages": r.get("messages")}
            for i, r in enumerate(lines[:N_PROMPTS])]
    if len(rows) != N_PROMPTS:
        raise SystemExit(f"expected {N_PROMPTS} prompts, got {len(rows)}")
    return rows, hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- GGUF metadata (minimal reader)
def gguf_meta(path: str) -> dict:
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    out: dict = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        _ver, _nt, nkv = struct.unpack("<IQQ", f.read(20))

        def rd(fmt: str):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        def rstr() -> str:
            return f.read(rd("Q")).decode("utf-8", "replace")

        def rval(t: int):
            if t in scalar:
                return rd(scalar[t])
            if t == 8:
                return rstr()
            if t == 9:
                et, n = rd("I"), rd("Q")
                if et == 8:
                    return [rstr() for _ in range(n)]
                fmt = scalar[et]
                if n > 4096:  # skip big arrays (tokenizer)
                    f.seek(n * struct.calcsize(fmt), 1)
                    return None
                return list(struct.unpack(f"<{n}{fmt}", f.read(n * struct.calcsize(fmt))))
            raise ValueError(f"bad gguf type {t}")

        for _ in range(nkv):
            k = rstr()
            v = rval(rd("I"))
            if not isinstance(v, list) or len(v) <= 4096:
                out[k] = v
    return out


def kv_geometry(path: str) -> dict:
    m = gguf_meta(path)
    arch = m.get("general.architecture", "")
    g = lambda s, d=None: m.get(f"{arch}.{s}", d)  # noqa: E731
    n_layer = int(g("block_count"))
    n_head = g("attention.head_count")
    n_head_kv = g("attention.head_count_kv", n_head)
    emb = int(g("embedding_length"))
    hn = n_head if isinstance(n_head, int) else max(n_head)
    k_len = int(g("attention.key_length", emb // hn))
    v_len = int(g("attention.value_length", k_len))
    interval = g("full_attention_interval")
    if isinstance(n_head_kv, list):
        kv_heads = [int(x) for x in n_head_kv]
    else:
        kv_heads = [int(n_head_kv)] * n_layer
        if interval:  # hybrid (GDN/linear + full attention): only every interval-th layer keeps KV
            kv_heads = [h if (i + 1) % int(interval) == 0 else 0 for i, h in enumerate(kv_heads)]
    kv_layers = sum(1 for h in kv_heads if h)
    per_tok = sum(h * (k_len + v_len) for h in kv_heads) * Q8_0_BYTES_PER_ELEM
    return {"arch": arch, "n_layer": n_layer, "kv_layers": kv_layers, "k_len": k_len, "v_len": v_len,
            "full_attention_interval": interval, "kv_bytes_per_token_q8_0": per_tok,
            "weight_bytes": os.path.getsize(path)}


# ---------------------------------------------------------------- Gate A
def http(port: int, path: str, payload: dict | None = None, timeout: float = 10) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def server_cmd(bin_dir: Path, port, np_: int) -> list[str]:
    return [str(bin_dir / "llama-server"), "-m", MODEL, "-md", DRAFT, *SERVER_BASE, "-np", str(np_),
            "--host", "127.0.0.1", "--port", str(port)]


def stop(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def order(prompts: list[dict], how: str) -> list[dict]:
    if how == "reversed":
        return prompts[::-1]
    if how == "rotated":
        return prompts[N_PROMPTS // 2:] + prompts[:N_PROMPTS // 2]
    return list(prompts)


def run_server_cell(a, mode: str, np_: int, prompts: list[dict]) -> dict:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"A-{mode}-np{np_}.log"
    with open(log, "w") as lf:
        proc = subprocess.Popen(server_cmd(a.bin_dir, a.port, np_), stdout=lf, stderr=subprocess.STDOUT,
                                start_new_session=True,
                                env={**os.environ, **ENV, **MODES[mode],
                                     "LD_LIBRARY_PATH": f"{a.bin_dir}:/opt/rocm/lib"})
    try:
        t0 = time.monotonic()
        while True:
            if proc.poll() is not None or time.monotonic() - t0 > 900:
                raise RuntimeError(f"{mode}/np{np_}: server not healthy (rc={proc.poll()}, log {log})")
            try:
                if http(a.port, "/health").get("status") == "ok":
                    break
            except (OSError, ValueError):
                pass
            time.sleep(2)
        texts = {p["id"]: (p["prompt"] if p["prompt"] is not None else
                           http(a.port, "/apply-template", {"messages": p["messages"]}, 60)["prompt"])
                 for p in prompts}

        def one(p: dict) -> dict:
            r = http(a.port, "/completion", {"prompt": texts[p["id"]], "n_predict": MAX_TOK, "temperature": 0.0,
                                             "top_k": 1, "seed": 42, "cache_prompt": False,
                                             "return_tokens": True}, 900)
            t = r.get("timings", {})
            return {"id": p["id"], "tokens": r.get("tokens"), "text": r.get("content", ""),
                    "predicted_n": t.get("predicted_n", 0)}

        runs = {}
        for how in ORDERS:
            ps = order(prompts, how)
            w0 = time.monotonic()
            with cf.ThreadPoolExecutor(max_workers=np_) as ex:
                rows = list(ex.map(one, ps))
            wall = time.monotonic() - w0
            pn = sum(r["predicted_n"] for r in rows)
            runs[how] = {"rows": {r["id"]: r for r in rows}, "wall_s": wall, "predicted_n": pn,
                         "agg_tok_s": pn / wall if wall else None}
        return runs
    finally:
        stop(proc)


def sig(r: dict):
    return r["tokens"] if r.get("tokens") else r["text"]


def flips(ref: dict, cur: dict) -> list[str]:
    return [pid for pid in ref if sig(ref[pid]) != sig(cur[pid])]


def gate_a(a, prompts: list[dict], data: dict) -> None:
    res = data["gate_a"]
    for mode in MODES:
        res["modes"][mode] = {}
        for np_ in NPS:
            res["modes"][mode][f"np{np_}"] = run_server_cell(a, mode, np_, prompts)
            save(data)
    summ = {}
    for mode, cells in res["modes"].items():
        base = cells["np1"]["forward"]["rows"]
        s = {"vs_np1_forward": {}, "self_flip": {}, "agg_tok_s": {}}
        tot_f = tot_n = self_f = self_n = 0
        for c, runs in cells.items():
            fwd = runs["forward"]["rows"]
            for how, run in runs.items():
                f = flips(base, run["rows"])
                s["vs_np1_forward"][f"{c}/{how}"] = f
                if not (c == "np1" and how == "forward"):
                    tot_f += len(f)
                    tot_n += len(base)
                if how != "forward":
                    sf = flips(fwd, run["rows"])
                    s["self_flip"][f"{c}/{how}"] = sf
                    self_f += len(sf)
                    self_n += len(fwd)
            tw = sum(r["wall_s"] for r in runs.values())
            s["agg_tok_s"][c] = sum(r["predicted_n"] for r in runs.values()) / tw if tw else None
        s["flip_rate_vs_np1"] = tot_f / tot_n if tot_n else None
        s["perm_self_flip_rate"] = self_f / self_n if self_n else None
        summ[mode] = s
    overhead = {}
    for c in (f"np{n}" for n in NPS):
        d, t = summ["DEFAULT"]["agg_tok_s"][c], summ["DET"]["agg_tok_s"][c]
        overhead[c] = (d - t) / d * 100 if d and t else None
    for mode in res["modes"].values():  # drop raw token arrays from receipt, keep texts' sha
        for runs in mode.values():
            for run in runs.values():
                for r in run["rows"].values():
                    r["sha"] = hashlib.sha256(json.dumps(sig(r)).encode()).hexdigest()[:16]
                    r.pop("tokens", None)
                    r.pop("text", None)
    det = summ["DET"]
    res["summary"] = summ
    res["det_tok_s_overhead_pct"] = overhead
    res["verdict"] = ("DET_INVARIANT" if det["flip_rate_vs_np1"] == 0 and det["perm_self_flip_rate"] == 0
                      else "DET_NOT_INVARIANT")


# ---------------------------------------------------------------- Gate B
def gate_b(a, geo: dict, data: dict) -> None:
    res = data["gate_b"]
    for d in DEPTHS:
        for name, targs in BENCH_TESTS.items():
            cmd = [str(a.bin_dir / "llama-bench"), "-m", MODEL, *BENCH_BASE, *targs, "-d", str(d)]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600,
                               env={**os.environ, **ENV, "LD_LIBRARY_PATH": f"{a.bin_dir}:/opt/rocm/lib"})
            (LOG_DIR / f"B-{name}-d{d}.stderr").write_text(p.stderr)
            if p.returncode != 0:
                raise RuntimeError(f"llama-bench {name} d={d} rc={p.returncode}: {p.stderr[-1500:]}")
            row = json.loads(p.stdout)[0]
            ts = float(row["avg_ts"])
            kv = geo["kv_bytes_per_token_q8_0"] * d
            gbs = (geo["weight_bytes"] + kv) * ts / 1e9
            res["rows"].append({"test": name, "depth": d, "avg_ts": ts, "stddev_ts": row.get("stddev_ts"),
                                "kv_bytes": kv, "eff_hbm_gbs": gbs, "pct_peak": gbs / HBM_PEAK_GBS * 100})
            save(data)
    tg = [r for r in res["rows"] if r["test"] == "tg32"]
    best = max(r["pct_peak"] for r in tg)
    worst = min(r["pct_peak"] for r in tg)
    res["tg32_pct_peak_min"], res["tg32_pct_peak_max"] = worst, best
    res["headroom_to_target_pct_points"] = HBM_TARGET_PCT - worst
    res["verdict"] = ("AT_OR_ABOVE_40PCT" if worst >= HBM_TARGET_PCT else
                      "HEADROOM_GE_10PCT" if HBM_TARGET_PCT - worst >= HEADROOM_PCT else "HEADROOM_LT_10PCT")


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", type=Path, default=BIN)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-a", action="store_true")
    ap.add_argument("--skip-b", action="store_true")
    ap.add_argument("--port", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    prompts, psha = load_prompts()
    geo = kv_geometry(MODEL)
    bins = {b: (a.bin_dir / b).is_file() for b in ("llama-server", "llama-bench")}
    if a.dry_run:
        print(json.dumps({
            "commit": git_sha(), "binaries": bins, "prompts": [p["id"] for p in prompts], "prompt_sha256": psha,
            "kv_geometry": geo, "env": ENV, "modes": MODES, "orders": ORDERS,
            "lock": [LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive"],
            "gate_a_servers": {f"np{n}": server_cmd(a.bin_dir, "<port>", n) for n in NPS},
            "gate_b_cmds": [[str(a.bin_dir / "llama-bench"), "-m", MODEL, *BENCH_BASE, *t, "-d", str(d)]
                            for d in DEPTHS for t in BENCH_TESTS.values()],
            "output": str(OUTPUT)}, indent=1))
        return 0 if all(bins.values()) else 2
    if not all(bins.values()):
        raise SystemExit(f"missing binaries: {bins}")
    if os.environ.get("MI210_BI_H17_LOCKED") != "1":
        p = subprocess.run([LOCK, "port", "--slot", "mi210-run"], check=True, capture_output=True, text=True)
        ports = re.findall(r"\b\d{4,5}\b", p.stdout)
        if not ports:
            raise SystemExit(f"cannot parse lock port: {p.stdout}")
        return subprocess.call([LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive", "--",
                                "env", "MI210_BI_H17_LOCKED=1", sys.executable, str(Path(__file__).resolve()),
                                "--port", ports[-1], *sys.argv[1:]])
    if a.port is None:
        raise SystemExit("locked invocation requires --port")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    data = {"task": "MI210-BATCH-INVARIANCE-PROBE-1 + C8-1-H17", "created_utc": utc(), "commit": git_sha(),
            "binary_sha256": {b: hashlib.sha256((a.bin_dir / b).read_bytes()).hexdigest() for b in bins},
            "model": MODEL, "draft": DRAFT, "env": ENV, "prompt_sha256": psha,
            "prompt_ids": [p["id"] for p in prompts],
            "gate_a": {"modes_env": MODES, "server_argv": SERVER_BASE, "nps": NPS, "orders": ORDERS,
                       "max_tokens": MAX_TOK, "modes": {}, "verdict": None},
            "gate_b": {"bench_argv": BENCH_BASE, "depths": DEPTHS, "kv_geometry": geo,
                       "hbm_peak_gbs": HBM_PEAK_GBS, "target_pct": HBM_TARGET_PCT, "rows": [], "verdict": None}}
    try:
        if not a.skip_a:
            gate_a(a, prompts, data)
        if not a.skip_b:
            gate_b(a, geo, data)
    except (Exception, KeyboardInterrupt) as exc:
        data["reason"] = f"{type(exc).__name__}: {exc}"
    data["updated_utc"] = utc()
    save(data)
    print(json.dumps({"gate_a": data["gate_a"]["verdict"], "overhead_pct": data["gate_a"].get("det_tok_s_overhead_pct"),
                      "gate_b": data["gate_b"]["verdict"], "reason": data.get("reason")}))
    return 1 if "reason" in data else 0


if __name__ == "__main__":
    sys.exit(main())
