#!/usr/bin/env python3
"""DF2-LB1 (A/B half): MI210 target backend-sampling OFF vs ON, production 27B DFlash2 shape.

handoffs/active/speculative-decoding.md DF2-LB1 (census half done 2026-10-23). The flag is
`-bs/--backend-sampling` (common/arg.cpp; present in promoted v11 libllama-common).

Server: Qwen3.8-27B-Q8_0 + Qwen3.8-27B-DFlash2-Q8_0, --spec-type draft-dflash, n-max 7,
np 4, -c 32768, -ctk/-ctv q8_0, --kv-unified, temp 0. 12 deterministic prompts x 384 tokens,
issued 4-wide (one per slot). ABBA: OFF, ON, ON, OFF (one fresh server per arm).

Recorded: per-request tokens/text, draft_n / draft_n_accepted / alpha, per-request and
summed decode tok/s, aggregate wall tok/s, rocm-smi clocks/power/VRAM per arm, residency.

Verdict (predeclared here):
  FUTILITY  : any server start failure, unproven residency, or request error.
  DROP      : ON breaks greedy identity beyond the OFF-vs-OFF floor (any prompt whose ON
              tokens differ from both OFF arms while OFF1 == OFF2), or ON alpha falls more
              than --alpha-tol below OFF, or ON summed decode tok/s gain < --min-gain.
  KEEP      : identity holds, alpha within tolerance, and gain >= --min-gain.

Default invocation re-execs under
  region-lock run --slot mi210-run --pin --gpu-quiet exclusive   (port: region-lock port).
"""
from __future__ import annotations

import argparse
import atexit
import concurrent.futures as cf
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REGION_LOCK = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock"
SLOT = "mi210-run"
MODELS = Path("/mnt/raid0/llm/models")
DEFAULT_BIN = "/mnt/raid0/llm/kernels/builds/gpu-20261203-32a68f07a-v11/bin"
DEFAULT_OUT = "data/c26-campaign-20261130/DF2-LB1-BACKEND-SAMPLING-AB-MI210.json"
GPU_ENV = {"HIP_VISIBLE_DEVICES": "0", "LLAMA_KV_HEAD_MAJOR": "1", "GGML_HIP_I8PC": "1"}
INNER_FLAG = "DF2_LB1_BS_AB_INNER"
MODEL = MODELS / "Qwen3.8-27B-Q8_0.gguf"
DRAFT = MODELS / "Qwen3.8-27B-DFlash2-Q8_0.gguf"
NP, NMAX, CTX, MAX_TOKENS = 4, 7, 32768, 384
ORDER = ["off", "on", "on", "off"]

TOPICS = ["glacier hydrology", "medieval bookbinding", "tidal power economics",
          "compiler register allocation", "beekeeping in cold climates", "TCP congestion control",
          "Roman aqueduct engineering", "sourdough fermentation", "lithium battery degradation",
          "Byzantine coinage", "radio telescope interferometry", "Python generator semantics"]


def build_prompts() -> dict[str, str]:
    out = {}
    for i, t in enumerate(TOPICS):
        if i % 3 == 2:  # code-ish prompts raise acceptance spread
            body = f"Write a well-commented Python module that simulates {t}, with a main() demo."
        else:
            body = (f"Write a detailed, factual explanation of {t}, covering history, mechanisms, "
                    f"and three practical examples.")
        out[f"P{i:02d}"] = f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
    return out


def sha(b: str | bytes) -> str:
    return hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def rocm_receipt(tag: str) -> dict:
    rec: dict = {"tag": tag, "ts": now()}
    for name, args in (("clocks", ["--showclocks"]), ("power", ["--showpower"]),
                       ("vram", ["--showmeminfo", "vram"]), ("use", ["--showuse"]),
                       ("pids", ["--showpids"])):
        try:
            p = subprocess.run(["rocm-smi", *args, "--json"], capture_output=True, text=True,
                               timeout=30, env={**os.environ, **GPU_ENV})
            try:
                rec[name] = json.loads(p.stdout)
            except json.JSONDecodeError:
                rec[name] = {"raw": p.stdout[-4000:], "rc": p.returncode}
        except (OSError, subprocess.TimeoutExpired) as e:
            rec[name] = {"error": repr(e)}
    return rec


def file_receipt(p: Path, hash_it: bool = True) -> dict:
    if not p.exists():
        return {"path": str(p), "missing": True}
    st = p.stat()
    d = {"path": str(p), "size": st.st_size, "mtime": st.st_mtime}
    if hash_it:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        d["sha256"] = h.hexdigest()
    return d


SERVERS: list[subprocess.Popen] = []


def kill_all() -> None:
    for p in SERVERS:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    SERVERS.clear()


def _sig(signum, _frame):
    kill_all()
    sys.exit(128 + signum)


class Server:
    def __init__(self, bin_dir: Path, bs: bool, port: int, logdir: Path, idx: int):
        self.url = f"http://127.0.0.1:{port}"
        self.cmd = [str(bin_dir / "llama-server"), "-m", str(MODEL), "-ngl", "999",
                    "-md", str(DRAFT), "-ngld", "999",
                    "--spec-type", "draft-dflash", "--spec-draft-n-max", str(NMAX),
                    "-np", str(NP), "-c", str(CTX), "-ctk", "q8_0", "-ctv", "q8_0", "--kv-unified",
                    "--host", "127.0.0.1", "--port", str(port), "--temp", "0", "--seed", "0",
                    "--metrics", "--slots"]
        if bs:
            self.cmd.append("--backend-sampling")
        self.tag = f"arm{idx}-bs-{'on' if bs else 'off'}"
        self.log = logdir / f"server-{self.tag}.log"
        self.proc: subprocess.Popen | None = None

    def __enter__(self):
        fh = open(self.log, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=fh, stderr=subprocess.STDOUT,
                                     env={**os.environ, **GPU_ENV}, start_new_session=True)
        SERVERS.append(self.proc)
        deadline = time.time() + 900
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"FUTILITY_SERVER_START {self.tag} rc={self.proc.returncode}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        return self
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(2)
        raise RuntimeError(f"FUTILITY_SERVER_TIMEOUT {self.tag}")

    def __exit__(self, *exc):
        kill_all()
        time.sleep(3)

    def residency(self) -> dict:
        txt = self.log.read_text(errors="replace")
        off = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", txt)
        return {"offloaded": off, "proven": bool(off) and all(a == b for a, b in off),
                "backend_sampling_logged": bool(re.search(r"backend.sampl", txt, re.I))}

    def complete(self, prompt: str) -> dict:
        payload = {"prompt": prompt, "n_predict": MAX_TOKENS, "temperature": 0.0, "top_k": 1,
                   "seed": 0, "return_tokens": True, "cache_prompt": False, "ignore_eos": True}
        req = urllib.request.Request(self.url + "/completion", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                d = json.loads(r.read())
        except Exception as e:  # noqa: BLE001 - every request counts
            return {"error": repr(e), "wall_s": time.time() - t0}
        tim = d.get("timings", {}) or {}
        dn, da = tim.get("draft_n"), tim.get("draft_n_accepted")
        return {"text": d.get("content", ""), "tokens": d.get("tokens") or [],
                "tokens_predicted": d.get("tokens_predicted"), "draft_n": dn,
                "draft_n_accepted": da, "alpha": (da / dn) if dn else None,
                "decode_tok_s": tim.get("predicted_per_second"),
                "predicted_ms": tim.get("predicted_ms"), "prompt_ms": tim.get("prompt_ms"),
                "wall_s": time.time() - t0}


def run_arm(srv: Server, prompts: dict[str, str]) -> dict:
    keys = list(prompts)
    t0 = time.time()
    with cf.ThreadPoolExecutor(NP) as ex:
        futs = {k: ex.submit(srv.complete, prompts[k]) for k in keys}
        reqs = {k: f.result() for k, f in futs.items()}
    wall = time.time() - t0
    ok = [r for r in reqs.values() if "error" not in r]
    dn = sum(r["draft_n"] or 0 for r in ok)
    da = sum(r["draft_n_accepted"] or 0 for r in ok)
    toks = sum(r["tokens_predicted"] or 0 for r in ok)
    rates = [r["decode_tok_s"] for r in ok if r.get("decode_tok_s")]
    return {"requests": reqs, "errors": len(reqs) - len(ok), "wall_s": wall,
            "aggregate_tok_s": toks / wall if wall else None, "tokens_total": toks,
            "summed_decode_tok_s_per_wave": (sum(rates) / len(rates) * NP) if rates else None,
            "mean_decode_tok_s": statistics.mean(rates) if rates else None,
            "draft_n": dn, "draft_n_accepted": da, "alpha": da / dn if dn else None}


def identity(arms: list[dict]) -> dict:
    off = [a for a in arms if a["bs"] == "off"]
    on = [a for a in arms if a["bs"] == "on"]
    per, breaks, floor_div = {}, [], []
    for k in off[0]["result"]["requests"]:
        o = [a["result"]["requests"][k] for a in off]
        n = [a["result"]["requests"][k] for a in on]
        if any("error" in r for r in o + n):
            per[k] = {"error": True}
            continue
        off_same = o[0]["tokens"] == o[1]["tokens"]
        on_matches = [any(x["tokens"] == y["tokens"] for y in o) for x in n]
        text_matches = [any(x["text"] == y["text"] for y in o) for x in n]
        per[k] = {"off_off_identical": off_same, "on_token_identical": on_matches,
                  "on_text_identical": text_matches, "on_on_identical": n[0]["tokens"] == n[1]["tokens"]}
        if not off_same:
            floor_div.append(k)
        elif not all(on_matches):
            breaks.append(k)
    return {"per_prompt": per, "on_breaks_identity": breaks, "off_off_floor_divergent": floor_div,
            "all_exact": not breaks and not floor_div and all(
                all(p.get("on_token_identical", [False])) and all(p.get("on_text_identical", [False]))
                for p in per.values())}


def decide(arms: list[dict], ident: dict, a: argparse.Namespace) -> dict:
    def mean(bs, key):
        v = [x["result"][key] for x in arms if x["bs"] == bs and x["result"][key] is not None]
        return statistics.mean(v) if v else None

    s = {bs: {"alpha": mean(bs, "alpha"), "aggregate_tok_s": mean(bs, "aggregate_tok_s"),
              "summed_decode_tok_s": mean(bs, "summed_decode_tok_s_per_wave")} for bs in ("off", "on")}
    gain = (s["on"]["summed_decode_tok_s"] / s["off"]["summed_decode_tok_s"] - 1
            if s["on"]["summed_decode_tok_s"] and s["off"]["summed_decode_tok_s"] else None)
    agg_gain = (s["on"]["aggregate_tok_s"] / s["off"]["aggregate_tok_s"] - 1
                if s["on"]["aggregate_tok_s"] and s["off"]["aggregate_tok_s"] else None)
    d_alpha = (s["on"]["alpha"] - s["off"]["alpha"]
               if s["on"]["alpha"] is not None and s["off"]["alpha"] is not None else None)
    reasons = []
    if any(x["result"]["errors"] for x in arms) or not all(x["residency"]["proven"] for x in arms):
        v = "FUTILITY"
        reasons.append("request error or unproven residency")
    else:
        if ident["on_breaks_identity"]:
            reasons.append(f"greedy identity broken on {ident['on_breaks_identity']}")
        if d_alpha is None or d_alpha < -a.alpha_tol:
            reasons.append(f"alpha delta {d_alpha} < -{a.alpha_tol}")
        if gain is None or gain < a.min_gain:
            reasons.append(f"summed decode gain {gain} < {a.min_gain}")
        v = "DROP" if reasons else "KEEP"
    return {"verdict": v, "reasons": reasons, "summary": s, "summed_decode_gain": gain,
            "aggregate_gain": agg_gain, "alpha_delta": d_alpha,
            "rule": {"min_gain": a.min_gain, "alpha_tol": a.alpha_tol, "order": ORDER}}


def reexec_under_lock(a: argparse.Namespace) -> int:
    p = subprocess.run([REGION_LOCK, "port", "--slot", SLOT], capture_output=True, text=True, check=True)
    m = re.findall(r"\b(\d{4,5})\b", p.stdout)
    if not m:
        print(f"could not parse port from region-lock: {p.stdout!r}", file=sys.stderr)
        return 2
    cmd = [REGION_LOCK, "run", "--slot", SLOT, "--pin", "--gpu-quiet", "exclusive",
           "--tag", "df2-lb1-backend-sampling-ab", "--",
           "env", f"{INNER_FLAG}=1", *[f"{k}={v}" for k, v in GPU_ENV.items()],
           sys.executable, str(Path(__file__).resolve()), "--port", m[-1],
           "--bin-dir", str(a.bin_dir), "--out", str(a.out),
           "--min-gain", str(a.min_gain), "--alpha-tol", str(a.alpha_tol)]
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", type=Path, default=Path(DEFAULT_BIN))
    ap.add_argument("--out", type=Path, default=REPO / DEFAULT_OUT)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--min-gain", type=float, default=0.02, help="min ON/OFF summed decode gain for KEEP")
    ap.add_argument("--alpha-tol", type=float, default=0.01, help="max tolerated ON alpha drop")
    ap.add_argument("--dry-run", action="store_true", help="print prompts/commands; no lock, no GPU")
    a = ap.parse_args()
    a.out = a.out if a.out.is_absolute() else REPO / a.out
    prompts = build_prompts()

    if a.dry_run:
        print(json.dumps({"prompts_sha256": sha(json.dumps(prompts, sort_keys=True)),
                          "cmd_on": Server(a.bin_dir, True, 0, Path("/tmp"), 0).cmd}, indent=1))
        return 0
    if os.environ.get(INNER_FLAG) != "1":
        return reexec_under_lock(a)
    if a.port is None:
        print("inner run requires --port", file=sys.stderr)
        return 2

    atexit.register(kill_all)
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    logdir = a.out.parent / (a.out.stem + "-logs")
    logdir.mkdir(parents=True, exist_ok=True)
    res: dict = {"row": "DF2-LB1 backend-sampling A/B", "started": now(), "env": GPU_ENV,
                 "host_gpu": "MI210", "port": a.port, "np": NP, "n_max": NMAX, "ctx": CTX,
                 "max_tokens": MAX_TOKENS, "order": ORDER,
                 "bin": {"llama-server": file_receipt(a.bin_dir / "llama-server"),
                         "libllama-common": file_receipt(a.bin_dir / "libllama-common.so")},
                 "models": {"target": file_receipt(MODEL, False), "draft": file_receipt(DRAFT, False)},
                 "prompts": prompts, "prompt_manifest_sha256": sha(json.dumps(prompts, sort_keys=True)),
                 "rocm_before": rocm_receipt("before"), "arms": []}

    def dump():
        a.out.write_text(json.dumps(res, indent=1, default=str))

    rc = 0
    try:
        for i, bs in enumerate(ORDER):
            with Server(a.bin_dir, bs == "on", a.port, logdir, i) as s:
                arm = {"idx": i, "bs": bs, "cmd": s.cmd, "residency": s.residency(),
                       "rocm_pre": rocm_receipt(f"{s.tag}-pre")}
                arm["result"] = run_arm(s, prompts)
                arm["rocm_post"] = rocm_receipt(f"{s.tag}-post")
                res["arms"].append(arm)
                dump()
        res["identity"] = identity(res["arms"])
        res["decision"] = decide(res["arms"], res["identity"], a)
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
        res["decision"] = {"verdict": "FUTILITY", "reasons": [repr(e)]}
        rc = 1
    finally:
        kill_all()
        res["rocm_after"] = rocm_receipt("after")
        res["finished"] = now()
        dump()
    print(json.dumps({"verdict": res["decision"]["verdict"], "out": str(a.out),
                      "reasons": res["decision"].get("reasons")}, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
