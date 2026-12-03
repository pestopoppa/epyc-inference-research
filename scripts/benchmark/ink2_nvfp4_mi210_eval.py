#!/usr/bin/env python3
"""INK2-NVFP4-PI-DSPARK-EVAL-1 — MI210 (gfx90a) evaluation harness for Inkling-2-Mini.

Arms:
  1. llama-bench NVFP4 (+Q8_0 if present) at d0/d8192/d32768 (pp512, tg64, tg128),
     rocm-smi VRAM, and a 48-looped-layer KV+conv footprint check at -c 32768 / 131072.
  2. llama-server plain vs DSpark (--draft-max 3,4,6) at -c 32768 / 131072: tok/s,
     alpha, greedy SHA-12 parity, VRAM delta (binbcast/VRAM blowup guard), clocks/power.
  3. Bounded 6-task deterministic terminal-efficiency micro-suite (plain vs DSpark):
     pass@budget, tool calls, output tokens, tok/s.

The script re-execs itself under `region-lock run --regions q0 --slot mi210-run`
+ `taskset -c 0-15` + HIP_VISIBLE_DEVICES=0 unless --inner / --no-lock is given.
Use --dry-run to print the plan without touching the GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REGION_LOCK = Path("/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock")
DEFAULT_BIN = Path("/mnt/raid0/llm/kernels/builds/gpu-20261203-32a68f07a-v11/bin")
MODELS = Path("/mnt/raid0/llm/models")
NVFP4 = MODELS / "ggml-org/Inkling-2-Mini-GGUF/Inkling-2-Mini-NVFP4.gguf"
Q8_0 = MODELS / "ggml-org/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q8_0.gguf"
DSPARK = MODELS / "alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf"
PI_LORA = MODELS / "harness-hub/Inkling-2-Mini-pi-adapted-preview-GGUF/Inkling-2-Mini-pi-lora-F16.gguf"
OUT = REPO / "data/c26-campaign-20261130/INK2-NVFP4-MI210-EVAL-1.json"
CPU_LIST = "0-15"
SLOT = "mi210-run"
N_LOOPED_LAYERS = 48  # 24 physical layers x 2 visits
VRAM_BUDGET_GIB = 64.0

GEN_PROMPTS = [
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Explain in three sentences how a hash table handles collisions.",
    "List the steps to reverse a singly linked list in place.",
    "Write a bash one-liner that counts lines in all .py files recursively.",
]

# Deterministic terminal micro-suite: model must emit a single ```bash block; we run it
# in a scratch dir (bounded, no network) and check stdout against an exact expectation.
TERM_TASKS = [
    {"id": "count_lines", "setup": {"a.txt": "1\n2\n3\n", "b.txt": "x\ny\n"},
     "ask": "Print the total number of lines across all .txt files in the current directory, as a single integer.",
     "expect": "5"},
    {"id": "sum_csv", "setup": {"d.csv": "n\n3\n4\n10\n"},
     "ask": "d.csv has a header 'n' and integers below it. Print their sum as a single integer.",
     "expect": "17"},
    {"id": "find_largest", "setup": {"s.txt": "a", "m.txt": "abcd", "l.txt": "abcdefghij"},
     "ask": "Print only the filename of the largest file in the current directory.",
     "expect": "l.txt"},
    {"id": "uniq_words", "setup": {"w.txt": "cat dog cat bird dog cat\n"},
     "ask": "Print the number of distinct words in w.txt as a single integer.",
     "expect": "3"},
    {"id": "json_field", "setup": {"c.json": '{"name": "ink", "ver": 42}'},
     "ask": "Print the value of the 'ver' field in c.json.",
     "expect": "42"},
    {"id": "grep_count", "setup": {"log.txt": "ERROR a\nINFO b\nERROR c\nWARN d\nERROR e\n"},
     "ask": "Print how many lines in log.txt start with ERROR, as a single integer.",
     "expect": "3"},
]


def sh(cmd: list[str], timeout: float | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, check=False)


def rocm_smi() -> dict:
    if not shutil.which("rocm-smi"):
        return {"error": "rocm-smi missing"}
    p = sh(["rocm-smi", "-d", "0", "--showmeminfo", "vram", "--showclocks", "--showpower", "--json"], timeout=30)
    try:
        raw = json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"error": p.stdout[-400:] + p.stderr[-400:]}
    card = next(iter(raw.values()), {}) if raw else {}
    used = next((v for k, v in card.items() if "VRAM Total Used" in k), None)
    out = {"raw": card, "vram_used_gib": round(int(used) / 2**30, 3) if used else None}
    for k, v in card.items():
        if "sclk" in k.lower():
            out["sclk"] = v
        if "mclk" in k.lower():
            out["mclk"] = v
        if "power" in k.lower() and "socket" in k.lower():
            out["power_w"] = v
    return out


def sha12(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


# ---------------------------------------------------------------- Arm 1
def arm1(bindir: Path, models: list[Path], env: dict, reps: int) -> dict:
    res: dict = {"bench": [], "footprint": []}
    for m in models:
        cmd = [str(bindir / "llama-bench"), "-m", str(m), "-t", "16", "-ngl", "99", "-fa", "1",
               "-p", "512", "-n", "64,128", "-d", "0,8192,32768", "-r", str(reps), "-o", "json"]
        v0 = rocm_smi()
        t = time.time()
        p = sh(cmd, timeout=3600, env=env)
        try:
            rows = json.loads(p.stdout)
        except json.JSONDecodeError:
            rows = {"error": p.stderr[-2000:]}
        res["bench"].append({"model": m.name, "cmd": cmd, "rc": p.returncode, "wall_s": round(time.time() - t, 1),
                             "vram_before": v0, "vram_after": rocm_smi(), "rows": rows})
        for ctx in (32768, 131072):
            res["footprint"].append(server_footprint(bindir, m, ctx, env, draft=None))
    return res


def server_footprint(bindir: Path, model: Path, ctx: int, env: dict, draft: Path | None) -> dict:
    """Start server, read back KV/recurrent buffer sizes from the log + rocm-smi VRAM."""
    with Server(bindir, model, ctx, env, draft=draft, draft_max=None) as s:
        log = s.log_text()
        kv = [float(x) for x in re.findall(r"KV buffer size\s*=\s*([\d.]+) MiB", log)]
        rs = [float(x) for x in re.findall(r"(?:RS|recurrent|conv)[^\n]*buffer size\s*=\s*([\d.]+) MiB", log)]
        layers = re.findall(r"n_layer\s*=\s*(\d+)", log)
        smi = rocm_smi()
    used = smi.get("vram_used_gib")
    return {"model": model.name, "ctx": ctx, "draft": draft.name if draft else None,
            "kv_mib": sum(kv), "conv_rs_mib": sum(rs), "n_layer_log": layers,
            "expect_looped_layers": N_LOOPED_LAYERS, "vram_used_gib": used,
            "fits_budget": used is not None and used <= VRAM_BUDGET_GIB, "rocm_smi": smi}


# ---------------------------------------------------------------- server
class Server:
    def __init__(self, bindir, model, ctx, env, draft, draft_max, np_=1, lora=None):
        self.port = int(os.environ.get("INK2_PORT") or free_port())
        self.cmd = [str(bindir / "llama-server"), "-m", str(model), "-t", "16", "-ngl", "99", "-fa", "on",
                    "-c", str(ctx), "-np", str(np_), "--host", "127.0.0.1", "--port", str(self.port),
                    "--jinja", "--no-warmup", "-ctk", "q8_0", "-ctv", "q8_0", "--seed", "0"]
        if draft:
            self.cmd += ["-md", str(draft), "-ngld", "99", "--spec-type", "draft-dspark",
                         "--spec-draft-n-max", str(draft_max), "--spec-draft-n-min", "1"]
        if lora:
            self.cmd += ["--lora", str(lora)]
        self.env = env
        self.logf = Path(f"/tmp/ink2_eval_{self.port}.log")

    def __enter__(self):
        self.fh = self.logf.open("w")
        self.p = subprocess.Popen(self.cmd, stdout=self.fh, stderr=subprocess.STDOUT, env=self.env)
        deadline = time.time() + 600
        while time.time() < deadline:
            if self.p.poll() is not None:
                raise RuntimeError(f"server exited rc={self.p.returncode}: {self.log_text()[-2000:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return self
            except OSError:
                pass
            time.sleep(2)
        raise TimeoutError("server health timeout")

    def __exit__(self, *a):
        self.p.terminate()
        try:
            self.p.wait(30)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.fh.close()

    def log_text(self) -> str:
        self.fh.flush()
        return self.logf.read_text(errors="replace")

    def chat(self, content: str, max_tokens: int) -> dict:
        body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                "temperature": 0.0, "top_k": 1, "seed": 0, "cache_prompt": False,
                "chat_template_kwargs": {"reasoning_effort": "none"}}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t = time.time()
        with urllib.request.urlopen(req, timeout=900) as r:
            d = json.load(r)
        d["_wall_s"] = time.time() - t
        return d


def free_port() -> int:
    p = sh([str(REGION_LOCK), "port", "--slot", SLOT], timeout=30)
    if p.returncode or not p.stdout.strip().isdigit():
        raise RuntimeError(f"region-lock port failed: {p.stdout}{p.stderr}")
    return int(p.stdout.strip())


def timing(d: dict) -> dict:
    t = d.get("timings", {})
    drafted, acc = t.get("draft_n"), t.get("draft_n_accepted")
    return {"predicted_n": t.get("predicted_n"), "decode_tps": t.get("predicted_per_second"),
            "prompt_tps": t.get("prompt_per_second"), "draft_n": drafted, "draft_accepted": acc,
            "alpha": (acc / drafted) if drafted else None, "wall_s": round(d["_wall_s"], 3)}


# ---------------------------------------------------------------- Arm 2
def arm2(bindir: Path, model: Path, env: dict, ctxs: list[int], draft_maxes: list[int], max_tokens: int) -> dict:
    out: dict = {"runs": [], "parity": []}
    for ctx in ctxs:
        ref: list[str] | None = None
        arms = [("plain", None)] + [(f"dspark_n{n}", n) for n in draft_maxes]
        for name, n in arms:
            v0 = rocm_smi()
            with Server(bindir, model, ctx, env, draft=DSPARK if n else None, draft_max=n) as s:
                v1 = rocm_smi()
                gens, shas = [], []
                for pr in GEN_PROMPTS:
                    d = s.chat(pr, max_tokens)
                    txt = d["choices"][0]["message"].get("content") or ""
                    shas.append(sha12(txt))
                    gens.append({**timing(d), "sha12": shas[-1]})
                v2 = rocm_smi()
                log = s.log_text()
            tps = [g["decode_tps"] for g in gens if g["decode_tps"]]
            acc = sum(g["draft_accepted"] or 0 for g in gens)
            drf = sum(g["draft_n"] or 0 for g in gens)
            out["runs"].append({
                "ctx": ctx, "arm": name, "draft_max": n, "gens": gens,
                "decode_tps_mean": sum(tps) / len(tps) if tps else None,
                "alpha": acc / drf if drf else None,
                "vram_idle_gib": v0.get("vram_used_gib"), "vram_loaded_gib": v1.get("vram_used_gib"),
                "vram_after_gen_gib": v2.get("vram_used_gib"),
                "vram_growth_during_gen_gib": (v2.get("vram_used_gib") or 0) - (v1.get("vram_used_gib") or 0),
                "binbcast_in_log": bool(re.search(r"binbcast", log, re.I)),
                "oom_in_log": bool(re.search(r"out of memory|hipErrorOutOfMemory", log, re.I)),
                "clocks_power": {k: v2.get(k) for k in ("sclk", "mclk", "power_w")},
            })
            if ref is None:
                ref = shas
            out["parity"].append({"ctx": ctx, "arm": name, "match_plain": [a == b for a, b in zip(ref, shas)]})
    return out


# ---------------------------------------------------------------- Arm 3
BASH_RE = re.compile(r"```(?:bash|sh)?\n(.*?)```", re.S)
SYS = ("You are a terminal agent. Reply with exactly one ```bash code block containing the command(s) "
       "that print the answer to stdout. Do not explain.\n\nTask: ")


def run_task(s: Server, task: dict, budget_s: float, max_turns: int, max_tokens: int) -> dict:
    import tempfile
    t0 = time.time()
    calls, out_tok, tps, passed, last = 0, 0, [], False, ""
    prompt = SYS + task["ask"]
    with tempfile.TemporaryDirectory(prefix="ink2_term_") as wd:
        for fn, body in task["setup"].items():
            Path(wd, fn).write_text(body)
        for _ in range(max_turns):
            if time.time() - t0 > budget_s:
                break
            d = s.chat(prompt, max_tokens)
            tm = timing(d)
            out_tok += tm["predicted_n"] or 0
            if tm["decode_tps"]:
                tps.append(tm["decode_tps"])
            m = BASH_RE.search(d["choices"][0]["message"].get("content") or "")
            if not m:
                prompt += "\n\n(Previous reply had no ```bash block. Reply with one.)"
                continue
            calls += 1
            try:
                p = subprocess.run(["bash", "-c", m.group(1)], cwd=wd, capture_output=True, text=True,
                                   timeout=10, env={"PATH": "/usr/bin:/bin", "HOME": wd})
                last = p.stdout.strip()
            except subprocess.TimeoutExpired:
                last = "<timeout>"
            if last == task["expect"]:
                passed = True
                break
            prompt += f"\n\nYour command printed: {last[:200]!r}. That is wrong; try again."
    wall = time.time() - t0
    return {"id": task["id"], "pass": passed, "within_budget": wall <= budget_s, "wall_s": round(wall, 2),
            "tool_calls": calls, "output_tokens": out_tok, "last_stdout": last[:200],
            "decode_tps_mean": sum(tps) / len(tps) if tps else None}


def arm3(bindir: Path, model: Path, env: dict, ctx: int, draft_max: int, budget_s: float, lora: Path | None) -> dict:
    out = {}
    for name, n in (("plain", None), (f"dspark_n{draft_max}", draft_max)):
        with Server(bindir, model, ctx, env, draft=DSPARK if n else None, draft_max=n, lora=lora) as s:
            rows = [run_task(s, t, budget_s, max_turns=3, max_tokens=256) for t in TERM_TASKS]
        ok = [r for r in rows if r["pass"] and r["within_budget"]]
        out[name] = {"tasks": rows, "pass_at_budget": f"{len(ok)}/{len(rows)}",
                     "timeouts": sum(not r["within_budget"] for r in rows),
                     "tool_calls": sum(r["tool_calls"] for r in rows),
                     "output_tokens": sum(r["output_tokens"] for r in rows),
                     "decode_tps_mean": (lambda v: sum(v) / len(v) if v else None)(
                         [r["decode_tps_mean"] for r in rows if r["decode_tps_mean"]])}
    return out


# ---------------------------------------------------------------- main
def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--arms", default="1,2,3")
    ap.add_argument("--ctx", default="32768,131072")
    ap.add_argument("--draft-max", default="3,4,6")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--bench-reps", type=int, default=3)
    ap.add_argument("--term-budget-s", type=float, default=60.0)
    ap.add_argument("--term-ctx", type=int, default=32768)
    ap.add_argument("--with-lora", action="store_true", help="arm 3 over Q8_0 + pi LoRA (requires Q8_0 + LoRA)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-lock", action="store_true", help="skip region-lock re-exec (debug only)")
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    return ap.parse_args()


def main() -> int:
    a = parse()
    bins = {b: (a.bin_dir / b) for b in ("llama-bench", "llama-server", "llama-perplexity")}
    inventory = {str(p): (p.stat().st_size if p.exists() else None) for p in (NVFP4, Q8_0, DSPARK, PI_LORA)}
    missing_bins = [b for b, p in bins.items() if not os.access(p, os.X_OK)]
    plan = {"bin_dir": str(a.bin_dir), "missing_bins": missing_bins, "inventory": inventory,
            "arms": a.arms, "ctx": a.ctx, "draft_max": a.draft_max, "out": str(a.out)}
    if a.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    if missing_bins or not NVFP4.exists() or not DSPARK.exists():
        print(f"refusing: {plan}", file=sys.stderr)
        return 2
    if not (a.inner or a.no_lock):
        cmd = [str(REGION_LOCK), "run", "--slot", SLOT, "--pin", "--gpu-quiet", "exclusive",
               "--tag", "INK2-NVFP4-MI210-EVAL-1", "--", "taskset", "-c", CPU_LIST,
               sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--inner"]
        return subprocess.call(cmd, env={**os.environ, "HIP_VISIBLE_DEVICES": "0"})

    env = {**os.environ, "HIP_VISIBLE_DEVICES": "0",
           "LD_LIBRARY_PATH": f"{a.bin_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
    arms = {int(x) for x in a.arms.split(",")}
    ctxs = [int(x) for x in a.ctx.split(",")]
    dmax = [int(x) for x in a.draft_max.split(",")]
    git = sh(["git", "-C", str(a.bin_dir.parent), "rev-parse", "HEAD"]).stdout.strip() or None
    doc = {"id": "INK2-NVFP4-MI210-EVAL-1", "queue_item": "INK2-NVFP4-PI-DSPARK-EVAL-1",
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "plan": plan,
           "bin_sha256": {b: hashlib.sha256(p.read_bytes()).hexdigest() for b, p in bins.items()},
           "bin_dir_git": git, "env": {"HIP_VISIBLE_DEVICES": "0", "cpu_list": CPU_LIST, "region": "q0",
                                       "slot": SLOT}, "rocm_smi_start": rocm_smi(), "missing_cases": []}
    if not Q8_0.exists():
        doc["missing_cases"].append("Q8_0 base not on disk (skipped per user directive) -> NVFP4-only arms")
    if not PI_LORA.exists():
        doc["missing_cases"].append("pi-adapter LoRA/merged Q8_0 not on disk -> adapter arms skipped")
    models = [NVFP4] + ([Q8_0] if Q8_0.exists() else [])

    def save():
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(doc, indent=2))

    try:
        if 1 in arms:
            doc["arm1_bench_footprint"] = arm1(a.bin_dir, models, env, a.bench_reps)
            save()
        if 2 in arms:
            doc["arm2_served_dspark"] = {m.name: arm2(a.bin_dir, m, env, ctxs, dmax, a.max_tokens) for m in models}
            save()
        if 3 in arms:
            lora = PI_LORA if (a.with_lora and PI_LORA.exists() and Q8_0.exists()) else None
            base = Q8_0 if lora else NVFP4
            doc["arm3_terminal_suite"] = {"model": base.name, "lora": lora.name if lora else None,
                                          **arm3(a.bin_dir, base, env, a.term_ctx, dmax[0], a.term_budget_s, lora)}
    except Exception as e:  # keep partial receipt
        doc["error"] = repr(e)
    doc["rocm_smi_end"] = rocm_smi()
    doc["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    print(f"wrote {a.out}")
    return 1 if "error" in doc else 0


if __name__ == "__main__":
    sys.exit(main())
