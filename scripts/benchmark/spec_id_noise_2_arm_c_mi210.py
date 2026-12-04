#!/usr/bin/env python3
"""SPEC-ID-NOISE-2 Arm C (speculative-decoding.md:124): first diverging graph node across launches.

Arm A found 3 prompts whose greedy 27B Q8_0 + DFlash2 output differs across independent launches.
Arm C re-runs exactly those prompts (idx 2/3/4 of the Arm A prompts.json) on the s1-postv11 build
with LLAMA_CB_EVAL_NODE_HASH=<jsonl> (FNV-1a 64 of every evaluated node, target "tgt" + draft "dft"
contexts), twice per arm in independent server launches, then reports the first node whose hash
differs (ctx, step, seq_idx, name, op, KV position / generated-token index) per prompt, or
EQUAL_HASHES when both launches agree bit-for-bit (-> stop-on-futility per spec).

Arms: skinny_on (default env) and, with --skinny-off-control, skinny_off (GGML_HIP_Q8_SKINNY=0).
Outer process re-execs under:
  region-lock run --slot mi210-run --pin --gpu-quiet exclusive -- env INNER=1 python3 <this> --port P
Needs a build-hip/bin/llama-server rebuilt WITH the hook (checked via strings; refuses otherwise).
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REGION_LOCK = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock"
SLOT = "mi210-run"
WT = Path("/mnt/raid0/llm/worktrees-cow/worktrees/s1-postv11-gpu-20261203")
DEFAULT_BIN = WT / "build-hip/bin"
PROMPTS = Path("/mnt/raid0/llm/tmp/ak-spec-id-noise2-27b-dflash2-gpu-20261124/inputs/prompts.json")
PROMPT_IDX = [2, 3, 4]
EXPECT_IDS = {2: "bcb_BigCodeBench/439", 3: "math500_Intermediate Algebra_00036", 4: "olympiadbench_algebra_2818"}
MODEL = Path("/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf")
DRAFT = Path("/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf")
DEFAULT_OUT = REPO / "data/c26-campaign-20261130/SPEC-ID-NOISE-2-ARM-C-MI210.json"
GPU_ENV = {"HIP_VISIBLE_DEVICES": "0"}
INNER_FLAG = "SPEC_ID_NOISE_2_ARM_C_INNER"
HOOK_ENV = "LLAMA_CB_EVAL_NODE_HASH"
N_PREDICT = 128
LAUNCHES = 2
SERVER_ARGV = ["-np", "1", "-c", "8192", "-b", "512", "-ub", "512", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
               "--no-mmap", "-ngl", "99", "--device", "ROCm0", "-t", "8", "-tb", "8", "--cache-ram", "0",
               "--seed", "42", "-md", str(DRAFT), "-ngld", "99", "--device-draft", "ROCm0",
               "--spec-type", "draft-dflash", "--spec-draft-n-max", "7"]
ARMS = {"skinny_on": {}, "skinny_off": {"GGML_HIP_Q8_SKINNY": "0"}}

_procs: list[subprocess.Popen] = []


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_prompts() -> list[dict]:
    ps = json.loads(PROMPTS.read_text())["prompts"]
    out = []
    for i in PROMPT_IDX:
        p = ps[i]
        if p["id"] != EXPECT_IDS[i]:
            raise SystemExit(f"prompt idx {i} is {p['id']!r}, expected {EXPECT_IDS[i]!r}")
        out.append({"idx": i, "id": p["id"], "prompt": p["prompt"],
                    "sha256": hashlib.sha256(p["prompt"].encode()).hexdigest()})
    return out


def hook_present(bin_dir: Path) -> bool:
    for f in [bin_dir / "llama-server", *bin_dir.glob("libllama*.so*")]:
        if f.is_file() and HOOK_ENV.encode() in f.read_bytes():
            return True
    return False


def kill_all(*_a) -> None:
    for p in _procs:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
    _procs.clear()


def _sig(signum, _frame):
    kill_all()
    sys.exit(128 + signum)


class Server:
    def __init__(self, bin_dir: Path, port: int, env_extra: dict, trace: Path, log: Path):
        self.port, self.trace, self.log = port, trace, log
        self.argv = [str(bin_dir / "llama-server"), "-m", str(MODEL), "--host", "127.0.0.1", "--port", str(port),
                     *SERVER_ARGV]
        self.env = {**os.environ, **GPU_ENV, **env_extra, HOOK_ENV: str(trace)}

    def __enter__(self):
        self.trace.unlink(missing_ok=True)
        self.p = subprocess.Popen(self.argv, stdout=self.log.open("w"), stderr=subprocess.STDOUT,
                                  env=self.env, start_new_session=True)
        _procs.append(self.p)
        t0 = time.time()
        while time.time() - t0 < 900:
            if self.p.poll() is not None:
                raise RuntimeError(f"server exited rc={self.p.returncode}; see {self.log}")
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
                c.request("GET", "/health")
                if c.getresponse().status == 200:
                    return self
            except OSError:
                pass
            time.sleep(2)
        raise RuntimeError("server health timeout")

    def __exit__(self, *exc):
        kill_all()

    def complete(self, text: str) -> dict:
        body = json.dumps({"prompt": text, "n_predict": N_PREDICT, "temperature": 0.0, "top_k": 1, "seed": 42,
                           "cache_prompt": False, "ignore_eos": True, "return_tokens": True}).encode()
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3600)
        c.request("POST", "/completion", body, {"Content-Type": "application/json"})
        r = c.getresponse()
        d = json.loads(r.read())
        if r.status != 200:
            raise RuntimeError(f"http {r.status}: {d}")
        return d


def trace_size(p: Path) -> int:
    return p.stat().st_size if p.exists() else 0


def read_segment(p: Path, a: int, b: int) -> list[dict]:
    with p.open("rb") as f:
        f.seek(a)
        raw = f.read(b - a)
    return [json.loads(ln) for ln in raw.splitlines() if ln.strip()]


def run_launch(bin_dir: Path, port: int, arm: str, k: int, prompts: list[dict], work: Path) -> dict:
    trace = work / f"{arm}-L{k}.jsonl"
    log = work / f"{arm}-L{k}.log"
    res = {"arm": arm, "launch": k, "trace": str(trace), "log": str(log), "prompts": []}
    with Server(bin_dir, port, ARMS[arm], trace, log) as srv:
        # Load + warmup graphs land before the first request; segment per request by byte offset.
        time.sleep(1)
        for pr in prompts:
            a = trace_size(trace)
            d = srv.complete(pr["prompt"])
            time.sleep(0.5)
            b = trace_size(trace)
            res["prompts"].append({"idx": pr["idx"], "id": pr["id"], "seg": [a, b],
                                   "tokens": d.get("tokens"), "content_sha256": hashlib.sha256(
                                       d.get("content", "").encode()).hexdigest(),
                                   "n_prompt_tokens": (d.get("timings") or {}).get("prompt_n"),
                                   "draft_n": (d.get("timings") or {}).get("draft_n"),
                                   "draft_n_accepted": (d.get("timings") or {}).get("draft_n_accepted")})
    return res


def first_divergence(ta: list[dict], tb: list[dict], n_prompt: int | None) -> dict:
    """Compare per ctx (tgt, dft) ordered traces; return earliest divergence in global trace order."""
    keyed = []
    for ctx in ("tgt", "dft"):
        xa = [r for r in ta if r["ctx"] == ctx]
        xb = [r for r in tb if r["ctx"] == ctx]
        pos = 0  # KV position of first row of current tgt step (sum of n_tokens of prior steps)
        cur_step, step_tok = None, 0
        for i in range(min(len(xa), len(xb))):
            ra, rb = xa[i], xb[i]
            if ra["step"] != cur_step:
                pos += step_tok if cur_step is not None else 0
                cur_step = ra["step"]
                step_tok = ra["ne"][1]  # first node of a graph ~ inp_embd / input: ne[1] = n_tokens
            same = (ra["name"], ra["op"], ra["ne"], ra["hash_hex"]) == (rb["name"], rb["op"], rb["ne"], rb["hash_hex"])
            if not same:
                keyed.append({"ctx": ctx, "trace_row": i, "global_row": ta.index(ra),
                              "kind": "HASH" if ra["name"] == rb["name"] and ra["ne"] == rb["ne"] else "STRUCTURE",
                              "step": ra["step"], "seq_idx": ra["seq_idx"], "name": ra["name"], "op": ra["op"],
                              "ne": ra["ne"], "hash_a": ra["hash_hex"], "hash_b": rb["hash_hex"],
                              "name_b": rb["name"], "op_b": rb["op"], "step_kv_pos": pos if ctx == "tgt" else None,
                              "gen_token_index": (pos - n_prompt) if ctx == "tgt" and n_prompt is not None else None})
                break
        else:
            if len(xa) != len(xb):
                keyed.append({"ctx": ctx, "trace_row": min(len(xa), len(xb)), "kind": "LENGTH",
                              "len_a": len(xa), "len_b": len(xb),
                              "global_row": len(ta) if len(xa) < len(xb) else ta.index(xa[len(xb)])})
    if not keyed:
        return {"verdict": "EQUAL_HASHES", "n_rows": len(ta)}
    keyed.sort(key=lambda d: d["global_row"])
    return {"verdict": "DIVERGED", "first": keyed[0], "per_ctx": keyed, "n_rows_a": len(ta), "n_rows_b": len(tb)}


def compare_arm(launches: list[dict]) -> list[dict]:
    a, b = launches
    out = []
    for pa, pb in zip(a["prompts"], b["prompts"]):
        ta = read_segment(Path(a["trace"]), *pa["seg"])
        tb = read_segment(Path(b["trace"]), *pb["seg"])
        r = first_divergence(ta, tb, pa["n_prompt_tokens"])
        toks_a, toks_b = pa["tokens"] or [], pb["tokens"] or []
        first_tok = next((i for i, (x, y) in enumerate(zip(toks_a, toks_b)) if x != y), None)
        out.append({"idx": pa["idx"], "id": pa["id"], **r, "tokens_equal": toks_a == toks_b,
                    "first_token_diff_index": first_tok})
    return out


def reexec_under_lock(a: argparse.Namespace) -> int:
    p = subprocess.run([REGION_LOCK, "port", "--slot", SLOT], capture_output=True, text=True, check=True)
    m = re.findall(r"\b(\d{4,5})\b", p.stdout)
    if not m:
        print(f"could not parse port from region-lock: {p.stdout!r}", file=sys.stderr)
        return 2
    cmd = [REGION_LOCK, "run", "--slot", SLOT, "--pin", "--gpu-quiet", "exclusive", "--tag", "spec-id-noise-2-arm-c",
           "--", "env", f"{INNER_FLAG}=1", sys.executable, str(Path(__file__).resolve()), "--port", m[-1],
           "--bin-dir", str(a.bin_dir), "--out", str(a.out), "--workdir", str(a.workdir)]
    if a.skinny_off_control:
        cmd.append("--skinny-off-control")
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workdir", type=Path,
                    default=Path(f"/mnt/raid0/llm/tmp/spec-id-noise-2-arm-c-{datetime.now():%Y%m%d-%H%M%S}"))
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--skinny-off-control", action="store_true", help="also run GGML_HIP_Q8_SKINNY=0 arm")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    prompts = load_prompts()
    arms = ["skinny_on"] + (["skinny_off"] if a.skinny_off_control else [])
    pre = {"bin": str(a.bin_dir / "llama-server"), "bin_exists": (a.bin_dir / "llama-server").is_file(),
           "hook_in_binary": hook_present(a.bin_dir), "model_exists": MODEL.is_file(), "draft_exists": DRAFT.is_file(),
           "region_lock_exists": Path(REGION_LOCK).is_file()}
    if a.dry_run:
        print(json.dumps({"preflight": pre, "arms": arms, "launches_per_arm": LAUNCHES,
                          "prompts": [{k: p[k] for k in ("idx", "id", "sha256")} for p in prompts],
                          "server_argv": SERVER_ARGV, "out": str(a.out), "workdir": str(a.workdir)}, indent=1))
        return 0
    missing = [k for k, v in pre.items() if not v]
    if missing:
        print(f"preflight failed: {missing} (rebuild build-hip with the {HOOK_ENV} hook first)", file=sys.stderr)
        return 2
    if os.environ.get(INNER_FLAG) != "1":
        return reexec_under_lock(a)

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    a.workdir.mkdir(parents=True, exist_ok=True)
    receipt = {"id": "SPEC-ID-NOISE-2-ARM-C-MI210", "spec": "speculative-decoding.md:124", "started": now(),
               "host_gpu": "MI210", "port": a.port, "preflight": pre, "server_argv": SERVER_ARGV,
               "model": str(MODEL), "draft": str(DRAFT), "n_predict": N_PREDICT, "workdir": str(a.workdir),
               "prompts": [{k: p[k] for k in ("idx", "id", "sha256")} for p in prompts], "arms": {}}
    try:
        for arm in arms:
            launches = [run_launch(a.bin_dir, a.port, arm, k, prompts, a.workdir) for k in range(LAUNCHES)]
            cmp_ = compare_arm(launches)
            receipt["arms"][arm] = {"env": ARMS[arm], "launches": launches, "compare": cmp_,
                                    "all_equal": all(c["verdict"] == "EQUAL_HASHES" for c in cmp_)}
    finally:
        kill_all()
    on = receipt["arms"]["skinny_on"]
    receipt["verdict"] = "EQUAL_HASHES" if on["all_equal"] else "DIVERGED"
    receipt["stop_on_futility"] = on["all_equal"]
    receipt["first_divergence"] = {c["id"]: c.get("first") for c in on["compare"]}
    receipt["finished"] = now()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({"verdict": receipt["verdict"], "first_divergence": receipt["first_divergence"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
