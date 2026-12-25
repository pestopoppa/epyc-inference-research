#!/usr/bin/env python3
"""SPEC-FUSESPEC-EMA-DRAFT-BUDGET-1: paired ABBA MI210 bench, static n_max (A) vs online EMA draft budget (B).

HIP:1 only (HIP_VISIBLE_DEVICES=1 == rocm-smi -d 0), server pinned to cores 4-7, port 18325.
Each arm is a fresh llama-server launch that serves every context band (2K/16K/64K) in turn.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import statistics
import struct
import subprocess
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

OUT = Path("/mnt/raid0/llm/tmp/s1_fusespec_ema")
BIN_NEW = "/mnt/raid0/llm/tmp/s1_builds/mmid_adaptive_hip/bin/llama-server"
BIN_V14 = "/mnt/raid0/llm/tmp/s1_builds/v14_super_hip/bin/llama-server"
PORT = 18325
URL = f"http://127.0.0.1:{PORT}"
HBM_MAX_C = 62.0
SCLK_MHZ = 1700
BANDS = {"2K": 2048, "16K": 16384, "64K": 65536}
SRC_DIRS = [
    "/mnt/raid0/llm/tmp/s1_wt_mmid_adaptive/common",
    "/mnt/raid0/llm/tmp/s1_wt_mmid_adaptive/src",
    "/mnt/raid0/llm/tmp/s1_wt_mmid_adaptive/tools/server",
]

M_Q4 = "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"
Q4_COMMON = ["-fa", "on", "-ctk", "q8_0", "-ctv", "q4_0", "-b", "2048", "-ub", "512",
             "--reasoning", "off", "--fit", "off", "--cache-ram", "0"]
CELLS = {
    "qwen4_35b_a3b_dflash2": {
        "model": M_Q4,
        "flags": ["-md", "/mnt/raid0/llm/models/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf",
                  "-ngld", "99", "--spec-type", "draft-dflash", "--spec-draft-n-max", "16",
                  "--spec-draft-p-min", "0.0", *Q4_COMMON],
        "env": {},
        "n_max": 16,
    },
    "qwen38_27b_dflash2": {
        "model": "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf",
        "flags": ["-md", "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf", "-ngld", "99",
                  "--spec-type", "draft-dflash", "--spec-draft-n-max", "16", "--spec-draft-p-min", "0.0",
                  "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "512", "-ub", "512", "--cache-ram", "0"],
        "env": {"LLAMA_KV_HEAD_MAJOR": "1", "GGML_HIP_I8PC": "1"},
        "n_max": 16,
    },
    "qwen4_35b_a3b_mtp": {
        "model": M_Q4,
        "flags": ["-md", "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf",
                  "-ngld", "99", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
                  "--spec-draft-p-min", "0.0", *Q4_COMMON],
        "env": {},
        "n_max": 3,
    },
}


def rocm() -> dict:
    out = subprocess.run(["rocm-smi", "-d", "0", "--showtemp", "--showclocks"], check=False, capture_output=True, text=True).stdout
    hbm = [float(x) for x in re.findall(r"HBM \d\) \(C\): ([\d.]+)", out)]
    sclk = re.search(r"sclk clock level: \d+: \((\d+)Mhz\)", out)
    return {"hbm_max_c": max(hbm) if hbm else None, "sclk_mhz": int(sclk.group(1)) if sclk else None, "t": time.time()}


def wait_cool(log: list) -> dict:
    t0 = time.time()
    while True:
        r = rocm()
        if r["hbm_max_c"] is not None and r["hbm_max_c"] <= HBM_MAX_C:
            r["waited_s"] = round(time.time() - t0, 1)
            log.append({"event": "cool_ok", **r})
            return r
        time.sleep(10)


class SclkSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.samples: list[dict] = []
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            self.samples.append(rocm())
            self.stop.wait(1.0)


def port_free() -> bool:
    with socket.socket() as so:
        return so.connect_ex(("127.0.0.1", PORT)) != 0


def http(path: str, body: dict | None = None, timeout: float = 1800) -> dict:
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def start_server(binary: str, cell: dict, ctx: int, env_extra: dict, log_path: Path) -> subprocess.Popen:
    if not port_free():
        raise RuntimeError(f"port {PORT} busy: stale llama-server?")
    env = dict(os.environ, HIP_VISIBLE_DEVICES="1", **cell["env"], **env_extra)
    cmd = ["taskset", "-c", "4-7", binary, "-m", cell["model"], "-ngl", "99", "-np", "1", "-c", str(ctx),
           "--host", "127.0.0.1", "--port", str(PORT), "-t", "4", "--no-warmup", *cell["flags"]]
    with open(log_path, "w") as logf:
        p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    for _ in range(900):
        if p.poll() is not None:
            raise RuntimeError(f"server died, see {log_path}")
        try:
            if http("/health", timeout=5).get("status") == "ok":
                return p
        except OSError as e:  # URLError/ConnectionRefused while loading
            _ = e
        time.sleep(1)
    p.kill()
    raise RuntimeError("server start timeout")


def stop_server(p: subprocess.Popen):
    p.terminate()
    try:
        p.wait(60)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    for _ in range(30):
        if port_free():
            return
        time.sleep(1)
    raise RuntimeError(f"port {PORT} still busy after server stop")


def corpus() -> str:
    parts = []
    for d in SRC_DIRS:
        for f in sorted(Path(d).glob("*.cpp")) + sorted(Path(d).glob("*.h")):
            parts.append(f"// ===== file: {f.name} =====\n" + f.read_text(errors="replace"))
    return "\n".join(parts)


def build_prompt(text: str, n_tok: int, offset_chars: int) -> str:
    """Deterministic code prompt trimmed to ~n_tok tokens via the server tokenizer."""
    tail = "\n\n// Task: write a concise C++ helper that summarizes the speculative decoding statistics above.\n"
    chunk = text[offset_chars: offset_chars + n_tok * 5]
    toks = http("/tokenize", {"content": chunk})["tokens"]
    toks = toks[: max(16, n_tok - 64)]
    body = http("/detokenize", {"tokens": toks})["content"]
    return body + tail


def run_completion(prompt: str, n_predict: int) -> dict:
    s = SclkSampler()
    s.start()
    try:
        r = http("/completion", {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "seed": 42,
                                 "top_k": 1, "cache_prompt": False, "return_tokens": True, "ignore_eos": True})
    finally:
        s.stop.set()
        s.join()
    t = r.get("timings", {})
    sclk = [x["sclk_mhz"] for x in s.samples if x["sclk_mhz"]]
    hbm = [x["hbm_max_c"] for x in s.samples if x["hbm_max_c"]]
    return {
        "tokens": r.get("tokens", []), "content": r.get("content", ""),
        "decode_tps": t.get("predicted_per_second"), "n_pred": t.get("predicted_n"),
        "prompt_n": t.get("prompt_n"), "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"),
        "sclk_max_mhz": max(sclk) if sclk else None, "sclk_mode_mhz": Counter(sclk).most_common(1)[0][0] if sclk else None,
        "hbm_max_c_run": max(hbm) if hbm else None,
    }


def parse_ema_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # partially-written tail line
    return rows


def run_arm(cell_name: str, arm: str, rep: int, prompts: dict, n_predict: int, therm: list, binary: str = BIN_NEW,
            bands: list[str] | None = None) -> dict:
    cell = CELLS[cell_name]
    bands = bands or list(BANDS)
    ctx = max(BANDS[b] for b in bands) + n_predict + 2048
    tag = f"{cell_name}_{arm}{rep}"
    ema_log = OUT / "logs" / f"ema_{tag}.jsonl"
    ema_log.unlink(missing_ok=True)
    env = {"LLAMA_SPEC_EMA_BUDGET": "1", "LLAMA_SPEC_EMA_LOG": str(ema_log)} if arm == "B" else {
        "LLAMA_SPEC_EMA_BUDGET": "0"}
    if binary == BIN_V14:
        env = {}
    cool = wait_cool(therm)
    p = start_server(binary, cell, ctx, env, OUT / "logs" / f"server_{tag}.log")
    res = {}
    try:
        for b in bands:
            if b not in prompts:
                prompts[b] = build_prompt(prompts["_corpus"], BANDS[b], offset_chars=0)
            pre = wait_cool(therm)  # every slot (incl. each 64K band) starts at HBM <= 62C
            mark = len(parse_ema_log(ema_log))
            r = run_completion(prompts[b], n_predict)
            trace = parse_ema_log(ema_log)[mark:]
            r["ema_trace"] = [{"k": x["k"], "acc": x["acc"], "ms_per_tok": x["ms_per_tok"], "inc_k": x["inc_k"],
                               "ok": x["ok"], "sw": x.get("sw", 0), "round_ms": x.get("round_ms")} for x in trace]
            r["hbm_pre_c"] = pre["hbm_max_c"]
            res[b] = r
            therm.append({"event": "run", "tag": tag, "band": b, "hbm_pre_c": pre["hbm_max_c"],
                          "hbm_max_c_run": r["hbm_max_c_run"], "sclk_max_mhz": r["sclk_max_mhz"],
                          "sclk_mode_mhz": r["sclk_mode_mhz"], "decode_tps": r["decode_tps"]})
            print(f"[{tag}] {b}: {r['decode_tps']:.2f} tok/s acc={r['draft_acc']}/{r['draft_n']} "
                  f"hbm={r['hbm_max_c_run']} sclk={r['sclk_max_mhz']}", flush=True)
    finally:
        stop_server(p)
    return {"tag": tag, "arm": arm, "rep": rep, "cool": cool, "bands": res}


def _accl(x: dict) -> float:
    """Mean tokens emitted per verify round: n_pred / n_rounds, n_rounds = n_pred - n_accepted."""
    n, a = x["n_pred"] or 0, x["draft_acc"] or 0
    return n / max(1, n - a)


def _n_switches(trace: list[dict]) -> int:
    return sum(1 for i in range(1, len(trace)) if trace[i]["k"] != trace[i - 1]["k"])


def summarize(cell_name: str, runs: list[dict]) -> dict:
    out = {}
    by = {r["tag"].rsplit("_", 1)[1]: r for r in runs}  # A0, B0, B1, A1
    for b in BANDS:
        if not all(t in by and b in by[t]["bands"] for t in ("A0", "B0", "B1", "A1")):
            continue
        A = [by["A0"]["bands"][b], by["A1"]["bands"][b]]
        B = [by["B0"]["bands"][b], by["B1"]["bands"][b]]
        ta, tb = [x["decode_tps"] for x in A], [x["decode_tps"] for x in B]
        ref = A[0]["tokens"]
        parity = all(x["tokens"] == ref for x in A + B) and len(ref) > 0
        first_div = None
        for x in A + B:
            for i, (u, v) in enumerate(zip(ref, x["tokens"])):
                if u != v:
                    first_div = i if first_div is None else min(first_div, i)
                    break
        pairs = [(tb[i] / ta[i] - 1) * 100 for i in range(2)]  # (A0,B0), (A1,B1)
        ks = Counter(t["k"] for x in B for t in x["ema_trace"])
        md = statistics.mean(pairs)
        sd = statistics.stdev(pairs)
        ci = 1.96 * sd / len(pairs) ** 0.5
        out[b] = {
            "abba_tps": {t: by[t]["bands"][b]["decode_tps"] for t in ("A0", "B0", "B1", "A1")},
            "A_tps": ta, "B_tps": tb,
            "A_mean": statistics.mean(ta), "B_mean": statistics.mean(tb),
            "A_std": statistics.stdev(ta), "B_std": statistics.stdev(tb),
            "paired_delta_pct": pairs, "delta_mean_pct": md, "delta_ci95_pct": [md - ci, md + ci],
            "delta_minmax_pct": [min(pairs), max(pairs)],
            "A_accept_rate": [(x["draft_acc"] or 0) / max(1, x["draft_n"] or 0) for x in A],
            "B_accept_rate": [(x["draft_acc"] or 0) / max(1, x["draft_n"] or 0) for x in B],
            "A_accL": [_accl(x) for x in A], "B_accL": [_accl(x) for x in B],
            "greedy_parity": parity, "greedy_parity_exact": parity, "first_divergence_idx": first_div,
            "n_tokens": len(ref),
            "B_selected_k_hist": {str(k): v for k, v in sorted(ks.items())},
            "B_n_switches": [_n_switches(x["ema_trace"]) for x in B],
            "B_rounds": [len(x["ema_trace"]) for x in B],
            "B_skipped_switch_rounds": [sum(1 for t in x["ema_trace"] if t["sw"]) for x in B],
            "B_converged_inc_k": [x["ema_trace"][-1]["inc_k"] for x in B if x["ema_trace"]],
            "B_k_trace_B0": [t["k"] for t in B[0]["ema_trace"]],
            "hbm_temp_c": {t: {"pre": by[t]["bands"][b]["hbm_pre_c"], "run_max": by[t]["bands"][b]["hbm_max_c_run"]}
                           for t in ("A0", "B0", "B1", "A1")},
            "sclk_mhz": {t: {"max": by[t]["bands"][b]["sclk_max_mhz"], "mode": by[t]["bands"][b]["sclk_mode_mhz"]}
                         for t in ("A0", "B0", "B1", "A1")},
        }
    return out


def band_verdict(v: dict) -> str:
    if not v["greedy_parity"]:
        return "PARITY_FAIL"
    lo, hi = v["delta_ci95_pct"]
    if lo > 0:
        return "WIN"
    if hi < 0:
        return "LOSS"
    return "NEUTRAL"


def verdict(summ: dict) -> str:
    """Cell verdict. GO_OPT_IN: >=1 significant win, no significant loss, no mean below -1%.
    OPT_IN_EXPERIMENTAL: no significant loss and the mean across bands is >= 0. NO_KEEP otherwise."""
    if len(summ) != len(BANDS) or not all(v["greedy_parity"] for v in summ.values()):
        return "NO_KEEP"
    bv = [band_verdict(v) for v in summ.values()]
    means = [v["delta_mean_pct"] for v in summ.values()]
    if all(x == "WIN" for x in bv):
        return "GO_DEFAULT"
    if "LOSS" not in bv and "WIN" in bv and min(means) > -1.0:
        return "GO_OPT_IN"
    if "LOSS" not in bv and statistics.mean(means) >= 0.0:
        return "OPT_IN_EXPERIMENTAL"
    return "NO_KEEP"


def overall_verdict(cells: dict, sanity: dict | None) -> str:
    """Disabled-mode regression or no helpful cell -> NO_KEEP; mixed cells -> OPT_IN_EXPERIMENTAL; else the weakest."""
    if not cells or sanity is None or not sanity["token_parity"] or abs(sanity["overhead_pct"]) >= 3.0:
        return "NO_KEEP"
    vs = [c["verdict"] for c in cells.values()]
    if all(v == "NO_KEEP" for v in vs):
        return "NO_KEEP"
    if "NO_KEEP" in vs or "OPT_IN_EXPERIMENTAL" in vs:
        return "OPT_IN_EXPERIMENTAL"
    return "GO_OPT_IN" if "GO_OPT_IN" in vs else "GO_DEFAULT"


def zero_alloc_audit() -> dict:
    src = Path("/mnt/raid0/llm/tmp/s1_wt_mmid_adaptive/common/speculative.cpp").read_text()
    st = src[src.index("struct common_spec_ema_ctrl {"): src.index("\nstruct common_speculative {")]

    def sec(t, a, b):
        i = t.index(a)
        return t[i: t.index(b, i + len(a))]
    hot = {
        "select": sec(st, "    int select(slot_state & s) {", "\n    }\n"),
        "observe": sec(st, "    bool observe(slot_state & s,", "\n    }\n"),
        "reset": sec(st, "    void reset(slot_state & s) const {", "\n    }\n"),
        "draft_hook": sec(src, "    if (spec->ema_on) {\n        // close each drafting", "\n    for (auto & impl : spec->impls)"),
        "accept_hook": sec(src, "    if (spec->ema_on && seq_id >= 0) {\n        auto & es", "\n    }\n"),
    }
    banned = re.compile(r"push_back|emplace_back|\.resize\(|\.reserve\(|\bnew\b|malloc|calloc|realloc|make_unique|"
                        r"make_shared|std::vector|std::string|std::map|ostringstream|\.insert\(")
    hits = {k: banned.findall(v) for k, v in hot.items()}
    return {"passed": not any(hits.values()), "hot_sections": list(hot), "banned_hits": hits,
            "state": "fixed-size std::array<slot_state,64> inline; per-slot std::array<float/uint32,16>",
            "single_alloc": "std::make_unique<common_spec_ema_ctrl>() once in common_speculative_init, only when "
                            "LLAMA_SPEC_EMA_BUDGET!=0",
            "log_io": "optional fprintf/fflush to LLAMA_SPEC_EMA_LOG (bench only; off by default)"}


def hip_graph_notes(raw: dict) -> dict:
    sw, st = [], []
    for c in raw["cells"].values():
        for r in c["runs"]:
            for x in r["bands"].values():
                for i, t in enumerate(x.get("ema_trace", [])):
                    if i == 0 or t.get("round_ms") is None:
                        continue
                    (sw if t["sw"] else st).append(t["round_ms"])
    med = statistics.median
    return {
        "mechanism": "each change of the selected width k changes the target-verify ubatch (k+1 tokens), which "
                     "selects/captures a different HIP graph (and kernel tiling) on MI210: a one-off cost on the "
                     "first round at the new width. V2 never scores that round (switched=true), dwells 3 rounds "
                     "per probe, and doubles the probe gap (16<<backoff, backoff<=3) while the incumbent holds.",
        "measured_round_ms_median": {"switched_rounds": med(sw) if sw else None, "steady_rounds": med(st) if st else None,
                                     "n_switched": len(sw), "n_steady": len(st)},
        "measured_switch_tax_ms_median": (med(sw) - med(st)) if sw and st else None,
    }


# ------------------------------------------------------------------------------------------------ GGUF tensor scan
_GG = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def gguf_scan(path: str) -> dict:
    """Header-only GGUF reader (no numpy): KV metadata of interest + nextn/mtp tensor names."""
    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

        def rstr():
            return f.read(rd("Q")[0]).decode("utf-8", "replace")

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                at, n = rd("I")[0], rd("Q")[0]
                if at in _GG:
                    f.seek(n * struct.calcsize("<" + _GG[at]), 1)
                else:
                    for _ in range(n):
                        rval(at)
                return f"<array[{n}]>"
            return rd(_GG[t])[0]

        assert f.read(4) == b"GGUF"
        rd("I")
        nt, nkv = rd("Q")[0], rd("Q")[0]
        kv = {}
        for _ in range(nkv):
            k = rstr()
            kv[k] = rval(rd("I")[0])
        names = []
        for _ in range(nt):
            names.append(rstr())
            nd = rd("I")[0]
            rd("Q" * nd + "IQ")
    keep = ("architecture", "block_count", "block_size", "nextn", "mtp", "mask_token_id")
    mtp = [n for n in names if "nextn" in n or "mtp" in n]
    return {"path": path, "n_tensors": len(names), "n_mtp_nextn_tensors": len(mtp), "mtp_nextn_tensors": mtp,
            "kv": {k: v for k, v in kv.items() if any(x in k for x in keep)}}


GGUF_CHECK = [
    M_Q4, M_Q4.replace("00001-of", "00002-of"), M_Q4.replace("00001-of", "00003-of"),
    "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf",
    "/mnt/raid0/llm/models/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf",
    "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf", "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf",
]


def server_candidates(cell_name: str) -> str | None:
    f = OUT / "logs" / f"server_{cell_name}_B0.log"
    m = re.search(r"SPEC-EMA draft budget ON \(([^)]*)\)", f.read_text(errors="replace")) if f.exists() else None
    return m.group(1) if m else None


def _div(a: list, b: list) -> int | None:
    for i, (u, v) in enumerate(zip(a, b)):
        if u != v:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def determinism(raw: dict) -> dict:
    """First greedy-token divergence index between same-config launches (A0 vs A1 = static vs static)."""
    out = {}
    for cn, c in raw["cells"].items():
        by = {r["tag"].rsplit("_", 1)[1]: r for r in c["runs"]}
        out[cn] = {b: {f"{x}_vs_{y}": _div(by[x]["bands"][b]["tokens"], by[y]["bands"][b]["tokens"])
                       for x, y in (("A0", "A1"), ("B0", "B1"), ("A0", "B0"), ("A1", "B1"))}
                   for b in BANDS if all(t in by and b in by[t]["bands"] for t in ("A0", "B0", "B1", "A1"))}
    return out


def build_receipt(raw: dict) -> dict:
    patch = OUT / "SPEC-FUSESPEC-EMA-DRAFT-BUDGET-1.patch"
    cells = {}
    for cn, c in raw["cells"].items():
        if "summary" not in c:
            continue
        summ = c["summary"]
        cells[cn] = {
            "model": CELLS[cn]["model"], "draft_flags": CELLS[cn]["flags"], "env": CELLS[cn]["env"],
            "spec_type": CELLS[cn]["flags"][CELLS[cn]["flags"].index("--spec-type") + 1],
            "order": "ABBA", "run_tags": [r["tag"] for r in c["runs"]],
            "ema_init": server_candidates(cn),
            "bands": summ, "band_verdicts": {b: band_verdict(v) for b, v in summ.items()},
            "verdict": c["verdict"],
        }
    runs = [t for t in raw["thermal"] if t.get("event") == "run"]
    audit = zero_alloc_audit()
    ds = raw.get("disabled_sanity")
    return {
        "schema": "s1.spec-receipt.v2",
        "task_id": "SPEC-FUSESPEC-EMA-DRAFT-BUDGET-1", "task": "SPEC-FUSESPEC-EMA-DRAFT-BUDGET-1",
        "git_base": "3be46ad2a", "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
        "binaries": {"patched": BIN_NEW, "baseline_v14": BIN_V14},
        "hardware": {"gpu": "MI210", "hip_visible_devices": "1", "rocm_smi_device": 0, "server_cpus": "4-7",
                     "port": PORT, "hbm_gate_c": HBM_MAX_C, "sclk_expected_mhz": SCLK_MHZ},
        "protocol": {"order": "ABBA (A0,B0,B1,A1), each a fresh server serving 2K->16K->64K", "n_predict":
                     raw.get("n_predict"), "sampling": "greedy top_k=1 temp=0 seed=42 ignore_eos",
                     "A": "LLAMA_SPEC_EMA_BUDGET=0 (static n_max)", "B": "LLAMA_SPEC_EMA_BUDGET=1 (V2 controller)",
                     "paired_delta": "(B_i/A_i-1)*100 for pairs (A0,B0),(A1,B1); ci95 = mean +- 1.96*sd/sqrt(2)"},
        "gguf_tensor_check": raw.get("gguf_check"),
        "cells": cells,
        "thermal": {"runs": runs, "all_pre_le_gate": all(t["hbm_pre_c"] <= HBM_MAX_C for t in runs),
                    "all_sclk_1700": all(t["sclk_max_mhz"] == SCLK_MHZ for t in runs)},
        "disabled_sanity": ds,
        "greedy_determinism_first_divergence": determinism(raw),
        "greedy_determinism_note": "None = identical. Static-vs-static (A0_vs_A1) launches of the SAME binary and flags "
                                   "already diverge in several cells, and unpatched v14 vs v14 differs in draft "
                                   "acceptance: greedy output is not launch-reproducible on this HIP stack, so "
                                   "cross-arm token parity cannot be attributed to (or certified for) the EMA patch.",
        "zero_alloc_audit": audit,
        "hip_graph_shape_switch_notes": hip_graph_notes(raw),
        "overall_verdict": overall_verdict(cells, ds),
        "verdict": overall_verdict(cells, ds),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--bands", default=",".join(BANDS))
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--sanity", action="store_true", help="also run EMA=0 vs unpatched v14 at 2K")
    ap.add_argument("--receipt-only", action="store_true")
    ap.add_argument("--out", default=str(OUT / "raw_results.json"))
    a = ap.parse_args()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    bands = a.bands.split(",")
    raw = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {"cells": {}, "thermal": []}
    raw["n_predict"] = a.n_predict
    raw["gguf_check"] = [gguf_scan(x) for x in GGUF_CHECK]
    therm = raw["thermal"]
    text = corpus()
    if not a.receipt_only:
        for cn in a.cells.split(","):
            prompts = {"_corpus": text}
            runs = []
            for arm, rep in (("A", 0), ("B", 0), ("B", 1), ("A", 1)):
                runs.append(run_arm(cn, arm, rep, prompts, a.n_predict, therm, bands=bands))
                raw["cells"][cn] = {"runs": runs, "prompt_chars": {b: len(prompts[b]) for b in bands if b in prompts}}
                Path(a.out).write_text(json.dumps(raw))
            raw["cells"][cn]["summary"] = summarize(cn, runs)
            raw["cells"][cn]["verdict"] = verdict(raw["cells"][cn]["summary"])
            Path(a.out).write_text(json.dumps(raw))
        if a.sanity:
            cn = "qwen4_35b_a3b_dflash2"
            prompts = {"_corpus": text}
            s = [run_arm(cn, "V14_", 0, prompts, a.n_predict, therm, binary=BIN_V14, bands=["2K"]),
                 run_arm(cn, "OFF_", 0, prompts, a.n_predict, therm, binary=BIN_NEW, bands=["2K"]),
                 run_arm(cn, "OFF_", 1, prompts, a.n_predict, therm, binary=BIN_NEW, bands=["2K"]),
                 run_arm(cn, "V14_", 1, prompts, a.n_predict, therm, binary=BIN_V14, bands=["2K"])]
            ref = s[0]["bands"]["2K"]["tokens"]
            ds = {
                "cell": cn, "band": "2K", "order": "V14,OFF,OFF,V14 (ABBA)",
                "v14_tps": [s[0]["bands"]["2K"]["decode_tps"], s[3]["bands"]["2K"]["decode_tps"]],
                "ema0_tps": [s[1]["bands"]["2K"]["decode_tps"], s[2]["bands"]["2K"]["decode_tps"]],
                "token_parity": len(ref) > 0 and all(r["bands"]["2K"]["tokens"] == ref for r in s),
                "n_tokens": len(ref),
                "draft_acc": [r["bands"]["2K"]["draft_acc"] for r in s],
                "hbm_pre_c": [r["bands"]["2K"]["hbm_pre_c"] for r in s],
                "sclk_max_mhz": [r["bands"]["2K"]["sclk_max_mhz"] for r in s],
            }
            ds["paired_delta_pct"] = [(ds["ema0_tps"][0] / ds["v14_tps"][0] - 1) * 100,
                                      (ds["ema0_tps"][1] / ds["v14_tps"][1] - 1) * 100]
            ds["overhead_pct"] = (statistics.mean(ds["ema0_tps"]) / statistics.mean(ds["v14_tps"]) - 1) * 100
            raw["disabled_sanity"] = ds
            Path(a.out).write_text(json.dumps(raw))
    Path(a.out).write_text(json.dumps(raw))
    rc = build_receipt(raw)
    (OUT / "SPEC-FUSESPEC-EMA-DRAFT-BUDGET-1-MI210.json").write_text(json.dumps(rc, indent=1))
    print("overall_verdict:", rc["overall_verdict"])


if __name__ == "__main__":
    main()
