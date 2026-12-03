#!/usr/bin/env python3
"""KPF-P1-AA-JITTER-GATE — MI210 prefix-fork (--slot-fork-min-tokens) A/A-jitter gate.

kv-cache-program.md:74. Gate: KPF-P1-REBASE-C23 (binary must expose --slot-fork-min-tokens).

Design (3 ABBA pairs, each arm = fresh llama-server launch):
  pair i: A1 (fork-min 0) -> B1 (fork-min 256) -> B2 (256) -> A2 (0)
  Each arm: warm ~4,096-token shared technical prefix in slot 0, then fan out 4 concurrent
  requests (shared exact prefix + distinct suffix with unique sentinel), n_probs=16,
  n_predict=64, temp=0.
Metrics: fan-out TTFT ms (max prompt_ms over 4 slots; also client wall), speedup = A/B,
  token KLD from top-16 logprobs A1-vs-A2 (A/A floor) and B-vs-A (fork vs base),
  top-2 margin agreement, sentinel-leak count, rocm-smi clocks/power/VRAM receipts.
Stop rules (predeclared, futility-only gate-class):
  PASS_KEEP  : speedup >= 4.0x AND fork KLD <= max(1.5 * A/A KLD, 0.001) AND 0 corruption
  FUTILITY   : speedup < 2.0x OR fork KLD > 0.01 OR any slot corruption (checked on pair 1 too)
  else       : INCONCLUSIVE

Outer invocation re-execs under:
  region-lock run --slot mi210-run --pin --gpu-quiet exclusive
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REGION_LOCK = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock"
SLOT = "mi210-run"
INNER_FLAG = "KPF_P1_AAJ_INNER"
DEFAULT_BIN = "/mnt/raid0/llm/kernels/builds/gpu-20261203-32a68f07a-v11/bin"
MODEL = "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"
DRAFT = "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf"
DEFAULT_OUT = "data/c26-campaign-20261130/KPF-P1-AA-JITTER-GATE-MI210.json"
GPU_ENV = {"HIP_VISIBLE_DEVICES": "0", "LLAMA_KV_HEAD_MAJOR": "1", "GGML_HIP_I8PC": "1"}
FORK_FLAG = "--slot-fork-min-tokens"
N_SLOTS, N_PREDICT, N_PROBS, PREFIX_TOKENS = 4, 64, 16, 4096
ARM_FORK = {"A": 0, "B": 256}
PASS_SPEEDUP, FUT_SPEEDUP, FUT_KLD, KLD_ABS_FLOOR, KLD_AA_MULT = 4.0, 2.0, 0.01, 0.001, 1.5
LOGP_FLOOR = math.log(1e-6)

SUFFIXES = [
    "Task: summarise the cache-eviction section in 3 bullet points.",
    "Task: list two failure modes of the scheduler described above.",
    "Task: explain the NUMA placement rule above to a new engineer.",
    "Task: propose one benchmark that would falsify the design above.",
]
SENTINELS = [f"ZQX-SENT-{i}-{h}" for i, h in enumerate(("7F3A", "B91C", "4D2E", "E05B"))]


# ---------------------------------------------------------------- helpers
def prefix_text() -> str:
    para = ("Section {i}. The inference runtime partitions the KV cache into fixed-size pages "
            "per sequence; a prefix-fork shares read-only pages between slots via copy-on-write "
            "and only materialises divergent suffix pages. The scheduler admits requests when "
            "free pages exceed the high-water mark, evicts least-recently-used unpinned pages, "
            "and pins recurrent-state checkpoints at turn boundaries. NUMA placement binds "
            "weights to the memory node closest to the compute die, while activations stay "
            "local to the issuing thread pool. Draft-model speculation reuses the target's "
            "prefix pages but keeps its own rollback ring of {k} tokens.\n")
    # ~85 tokens/para; trimmed to PREFIX_TOKENS via /tokenize at runtime
    return "".join(para.format(i=i, k=7 + i % 5) for i in range(60))


def http(port: int, path: str, body: dict | None = None, timeout: float = 600) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def rocm_smi() -> dict:
    try:
        p = subprocess.run(["rocm-smi", "-d", "0", "--showclocks", "--showpower",
                            "--showmeminfo", "vram", "--json"],
                           capture_output=True, text=True, timeout=30)
        return json.loads(p.stdout) if p.returncode == 0 else {"error": p.stderr[-400:]}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def bin_has_fork_flag(bin_dir: Path) -> bool:
    exe = bin_dir / "llama-server"
    if not exe.exists():
        return False
    needle = FORK_FLAG.encode()
    for cand in (exe, bin_dir / "libllama-common.so", bin_dir / "libllama-server-impl.so"):
        if cand.exists() and needle in cand.read_bytes():
            return True
    return False


def server_cmd(bin_dir: Path, port: int, fork_min: int) -> list[str]:
    return [str(bin_dir / "llama-server"), "-m", MODEL, "-md", DRAFT,
            "-ngl", "99", "-ngld", "99", "-fa", "on", "-np", str(N_SLOTS), "-c", "32768",
            "-ctk", "q8_0", "-ctv", "q8_0", "--kv-unified",
            "--spec-type", "draft-dflash", "--spec-draft-n-max", "7",
            FORK_FLAG, str(fork_min), "--host", "127.0.0.1", "--port", str(port)]


class Server:
    def __init__(self, bin_dir: Path, port: int, fork_min: int, log: Path):
        self.cmd, self.port, self.log = server_cmd(bin_dir, port, fork_min), port, log

    def __enter__(self):
        self.fh = open(self.log, "w")
        env = {**os.environ, **GPU_ENV,
               "LD_LIBRARY_PATH": f"{Path(self.cmd[0]).parent}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
        self.p = subprocess.Popen(self.cmd, stdout=self.fh, stderr=subprocess.STDOUT, env=env)
        t0 = time.time()
        while time.time() - t0 < 900:
            if self.p.poll() is not None:
                raise RuntimeError(f"server exited rc={self.p.returncode}; see {self.log}")
            try:
                if http(self.port, "/health", timeout=5).get("status") == "ok":
                    return self
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2)
        raise TimeoutError("server health timeout")

    def __exit__(self, *_):
        self.p.terminate()
        try:
            self.p.wait(60)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.fh.close()


def build_prefix(port: int) -> str:
    text = prefix_text()
    toks = http(port, "/tokenize", {"content": text})["tokens"]
    if len(toks) > PREFIX_TOKENS:
        text = http(port, "/detokenize", {"tokens": toks[:PREFIX_TOKENS]})["content"]
    return text


def complete(port: int, prompt: str, slot: int = -1, n_predict: int = N_PREDICT) -> dict:
    t0 = time.perf_counter()
    r = http(port, "/completion", {"prompt": prompt, "n_predict": n_predict, "temperature": 0,
                                   "top_k": 1, "seed": 0, "n_probs": N_PROBS, "cache_prompt": True,
                                   "id_slot": slot, "post_sampling_probs": False})
    r["_wall_ms"] = (time.perf_counter() - t0) * 1e3
    return r


def run_arm(bin_dir: Path, port: int, arm: str, tag: str, logdir: Path) -> dict:
    fork_min = ARM_FORK[arm]
    with Server(bin_dir, port, fork_min, logdir / f"{tag}.log"):
        prefix = build_prefix(port)
        smi_pre = rocm_smi()
        warm = complete(port, prefix, slot=0, n_predict=1)
        prompts = [f"{prefix}\n[{SENTINELS[i]}] {SUFFIXES[i]}\nAnswer:" for i in range(N_SLOTS)]
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(N_SLOTS) as ex:
            res = list(ex.map(lambda p: complete(port, p), prompts))
        fan_wall = (time.perf_counter() - t0) * 1e3
        smi_post = rocm_smi()
    outs = []
    for i, r in enumerate(res):
        tm = r.get("timings", {})
        outs.append({"slot": r.get("id_slot"), "content": r.get("content", ""),
                     "prompt_ms": tm.get("prompt_ms"), "prompt_n": tm.get("prompt_n"),
                     "tokens_cached": r.get("tokens_cached"), "wall_ms": r["_wall_ms"],
                     "probs": r.get("completion_probabilities", []), "sentinel": SENTINELS[i]})
    return {"arm": arm, "tag": tag, "fork_min_tokens": fork_min,
            "prefix_tokens": warm.get("tokens_evaluated"),
            "fanout_ttft_ms": max(o["prompt_ms"] or 0 for o in outs),
            "fanout_wall_ms": fan_wall, "requests": outs,
            "rocm_smi": {"pre": smi_pre, "post": smi_post}}


# ---------------------------------------------------------------- metrics
def _dist(entry: dict) -> dict[str, float]:
    tl = entry.get("top_logprobs") or []
    return {t["token"]: t["logprob"] for t in tl}


def kld_and_margin(ref: list, cand: list) -> dict:
    """Mean KL(ref||cand) over aligned positions up to first greedy divergence (inclusive)."""
    klds, margin_agree, n = [], 0, 0
    for a, b in zip(ref, cand):
        pa, pb = _dist(a), _dist(b)
        if not pa or not pb:
            break
        za = math.log(sum(math.exp(v) for v in pa.values()))
        kl = 0.0
        for tok, la in pa.items():
            la -= za
            kl += math.exp(la) * (la - pb.get(tok, LOGP_FLOOR))
        klds.append(max(kl, 0.0))
        ra, rb = sorted(pa.values(), reverse=True), sorted(pb.values(), reverse=True)
        ma = ra[0] - ra[1] if len(ra) > 1 else float("inf")
        mb = rb[0] - rb[1] if len(rb) > 1 else float("inf")
        margin_agree += int(max(pa, key=pa.get) == max(pb, key=pb.get) and (ma > 0) == (mb > 0))
        n += 1
        if a.get("token") != b.get("token"):
            break
    return {"mean_kld": statistics.fmean(klds) if klds else None, "positions": n,
            "top2_margin_agree": margin_agree}


def compare(ra: dict, rb: dict) -> dict:
    per = [kld_and_margin(x["probs"], y["probs"]) for x, y in zip(ra["requests"], rb["requests"])]
    vals = [p["mean_kld"] for p in per if p["mean_kld"] is not None]
    return {"mean_kld": statistics.fmean(vals) if vals else None, "per_slot": per,
            "exact_text": sum(x["content"] == y["content"]
                              for x, y in zip(ra["requests"], rb["requests"]))}


def leaks(run: dict) -> int:
    n = 0
    for i, r in enumerate(run["requests"]):
        n += sum(s in r["content"] for j, s in enumerate(SENTINELS) if j != i)
        n += int(not r["content"].strip())
    return n


def verdict(speedup: float, fork_kld: float, aa_kld: float, corrupt: int) -> str:
    kld_band = max(KLD_AA_MULT * aa_kld, KLD_ABS_FLOOR)
    if corrupt or speedup < FUT_SPEEDUP or fork_kld > max(FUT_KLD, 2.0 * aa_kld):
        return "STOP_ON_FUTILITY"
    if speedup >= PASS_SPEEDUP and fork_kld <= kld_band:
        return "PASS_KEEP"
    return "INCONCLUSIVE"


# ---------------------------------------------------------------- driver
def run_gate(a: argparse.Namespace) -> dict:
    logdir = a.out.parent / "logs-kpf-p1-aaj"
    logdir.mkdir(parents=True, exist_ok=True)
    pairs = []
    for i in range(1, a.pairs + 1):
        seq = [run_arm(a.bin_dir, a.port, arm, f"p{i}-{arm}{k}", logdir)
               for arm, k in (("A", 1), ("B", 1), ("B", 2), ("A", 2))]
        a1, b1, b2, a2 = seq
        ttft_a = statistics.fmean([a1["fanout_ttft_ms"], a2["fanout_ttft_ms"]])
        ttft_b = statistics.fmean([b1["fanout_ttft_ms"], b2["fanout_ttft_ms"]])
        aa = compare(a1, a2)
        fork = [compare(a1, b1), compare(a2, b2)]
        fk = statistics.fmean([f["mean_kld"] or 0.0 for f in fork])
        corrupt = sum(leaks(r) for r in seq)
        p = {"pair": i, "ttft_off_ms": ttft_a, "ttft_on_ms": ttft_b,
             "speedup": ttft_a / ttft_b if ttft_b else 0.0, "aa": aa, "fork_vs_base": fork,
             "aa_kld": aa["mean_kld"] or 0.0, "fork_kld": fk, "slot_corruption": corrupt,
             "runs": [{k: v for k, v in r.items()} for r in seq]}
        p["pair_verdict"] = verdict(p["speedup"], fk, p["aa_kld"], corrupt)
        pairs.append(p)
        print(f"pair {i}: speedup={p['speedup']:.2f}x fork_kld={fk:.5f} "
              f"aa_kld={p['aa_kld']:.5f} corrupt={corrupt} -> {p['pair_verdict']}", flush=True)
        if i == 1 and p["pair_verdict"] == "STOP_ON_FUTILITY":
            break
    sp = statistics.median(p["speedup"] for p in pairs)
    fk = statistics.fmean(p["fork_kld"] for p in pairs)
    aak = statistics.fmean(p["aa_kld"] for p in pairs)
    corrupt = sum(p["slot_corruption"] for p in pairs)
    v = verdict(sp, fk, aak, corrupt)
    if v == "PASS_KEEP" and len(pairs) < 3:
        v = "INCONCLUSIVE"
    return {"summary": {"median_speedup": sp, "fork_kld": fk, "aa_kld": aak,
                        "kld_band": max(KLD_AA_MULT * aak, KLD_ABS_FLOOR),
                        "slot_corruption": corrupt, "pairs_run": len(pairs)},
            "verdict": v, "pairs": pairs}


def base_receipt(a: argparse.Namespace, has_flag: bool) -> dict:
    return {"id": "KPF-P1-AA-JITTER-GATE", "region": "MI210", "date": time.strftime("%F %T"),
            "bin_dir": str(a.bin_dir), "model": MODEL, "draft": DRAFT, "env": GPU_ENV,
            "server_cmd_A": server_cmd(a.bin_dir, a.port or 0, 0),
            "server_cmd_B": server_cmd(a.bin_dir, a.port or 0, 256),
            "design": {"pairs": a.pairs, "order": "A1,B1,B2,A2", "slots": N_SLOTS,
                       "prefix_tokens": PREFIX_TOKENS, "n_predict": N_PREDICT, "n_probs": N_PROBS},
            "stop_rules": {"pass": f"speedup>={PASS_SPEEDUP} & fork_kld<=max({KLD_AA_MULT}*aa,"
                                   f"{KLD_ABS_FLOOR}) & corruption==0",
                           "futility": f"speedup<{FUT_SPEEDUP} | fork_kld>{FUT_KLD} | corruption>0",
                           "gate_class": "futility-only"},
            "fork_flag_present": has_flag}


def reexec_under_lock(a: argparse.Namespace) -> int:
    p = subprocess.run([REGION_LOCK, "port", "--slot", SLOT], capture_output=True, text=True, check=True)
    m = re.findall(r"\b(\d{4,5})\b", p.stdout)
    if not m:
        print(f"could not parse port from region-lock: {p.stdout!r}", file=sys.stderr)
        return 2
    cmd = [REGION_LOCK, "run", "--slot", SLOT, "--pin", "--gpu-quiet", "exclusive",
           "--tag", "kpf-p1-aa-jitter-gate", "--",
           "env", f"{INNER_FLAG}=1", *[f"{k}={v}" for k, v in GPU_ENV.items()],
           sys.executable, str(Path(__file__).resolve()), "--port", m[-1],
           "--bin-dir", str(a.bin_dir), "--out", str(a.out), "--pairs", str(a.pairs)]
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", type=Path, default=Path(DEFAULT_BIN))
    ap.add_argument("--out", type=Path, default=REPO / DEFAULT_OUT)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    has_flag = bin_has_fork_flag(a.bin_dir)
    rec = base_receipt(a, has_flag)
    if a.dry_run:
        rec["dry_run"] = True
        rec["preflight"] = {"model": Path(MODEL).exists(), "draft": Path(DRAFT).exists(),
                            "server": (a.bin_dir / "llama-server").exists(),
                            "region_lock": Path(REGION_LOCK).exists(),
                            "blocked": None if has_flag else f"{FORK_FLAG} missing (gate KPF-P1-REBASE-C23)"}
        print(json.dumps(rec, indent=2))
        return 0
    if not has_flag:
        print(f"BLOCKED: {a.bin_dir}/llama-server lacks {FORK_FLAG}; land KPF-P1-REBASE-C23 first "
              "and pass --bin-dir.", file=sys.stderr)
        return 3
    if os.environ.get(INNER_FLAG) != "1" or a.port is None:
        return reexec_under_lock(a)
    rec.update(run_gate(a))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=2))
    print(f"verdict={rec['verdict']} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
