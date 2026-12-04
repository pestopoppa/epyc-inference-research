#!/usr/bin/env python3
"""SPEC-CONF.1 step 2 -- live confidence-budget A/B on MI210 (27B Q8_0 + DFlash2 Q8_0, np 4, temp 0).

Phase 0 (np=1 cut-code identity): 8 prompts x 128 tok, baseline_nmax7 vs conf_budget4; any token/text
  mismatch at np=1 or zero drafts accepted -> IDENTITY_FAIL (fail fast).
Phase 1 (verify-cost flatness gate): np=4 probe at n_max in {1,2,4,7}, 16 prompts x 128 tok.
  T(n) = mean ms per target step = predicted_ms / (predicted_n - draft_n_accepted).
  T(max)/T(min) < FLAT_GATE  -> verify cost is flat, pruning drafts cannot pay -> FLAT_COST (phase 2 skipped).
Phase 2: 5 interleaved pairs (arm order rotated per pair) of
  baseline_nmax4, baseline_nmax7, conf_budget16, conf_budget12; 16 prompts x 256 tok, 4 concurrent.
  Pair 0 fail-fast only on zero accepted drafts. np=4 mismatches vs baseline_nmax7 are recorded for ALL
  arms (MI210 batched-GEMM reduction-order variance); abort only if a conf arm exceeds
  max(NP4_MISMATCH_FLOOR, baseline_nmax4 mismatches + NP4_MISMATCH_SLACK).
Verdict: KEEP iff best conf arm beats max(baselines) by >= KEEP_MARGIN mean ratio and in >= 4/5 pairs;
  else FUTILITY.
Prompts: the 16 DF2 prompts = dev12.jsonl (DF2-4 MATH-500 fallback) + first 4 of holdout36.jsonl.
Re-execs under: region-lock run --slot mi210-run --pin --gpu-quiet exclusive (port from region-lock port).
"""
from __future__ import annotations

import argparse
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
OUTPUT = ROOT / "data/c26-campaign-20261130/SPEC-CONF-2-MI210.json"
ENV = {"HIP_VISIBLE_DEVICES": "0", "LLAMA_KV_HEAD_MAJOR": "1", "GGML_HIP_I8PC": "1"}
BASE = ["-ngl", "99", "-ngld", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "4",
        "-c", "32768", "--kv-unified", "--no-mmap", "--device", "ROCm0", "--device-draft", "ROCm0",
        "--spec-type", "draft-dflash", "--temp", "0", "--seed", "42"]
PHASE1_NMAX = (1, 2, 4, 7)
ARMS = {
    "baseline_nmax4": ["--spec-draft-n-max", "4"],
    "baseline_nmax7": ["--spec-draft-n-max", "7"],
    "conf_budget16": ["--spec-draft-n-max", "7", "--spec-conf-budget", "16"],
    "conf_budget12": ["--spec-draft-n-max", "7", "--spec-conf-budget", "12"],
}
P0_ARMS = {"baseline_nmax7": ARMS["baseline_nmax7"],
           "conf_budget4": ["--spec-draft-n-max", "7", "--spec-conf-budget", "4"]}
P0_PROMPTS = 8
NP4_MISMATCH_FLOOR = 6
NP4_MISMATCH_SLACK = 2
CONF_ARMS = ("conf_budget16", "conf_budget12")
REF_ARM = "baseline_nmax7"
N_PAIRS = 5
FLAT_GATE = 1.10
KEEP_MARGIN = 1.02
KEEP_MIN_PAIRS = 4


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def save(data: dict) -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, OUTPUT)


def load_prompts() -> tuple[list[dict], str]:
    rows = []
    for name, n in (("dev12.jsonl", 12), ("holdout36.jsonl", 4)):
        lines = [json.loads(ln) for ln in (PROMPT_DIR / name).read_text().splitlines() if ln.strip()]
        for i, r in enumerate(lines[:n]):
            rows.append({"id": r.get("id", f"{name.split('.')[0]}-{i}"), "prompt": r.get("prompt"),
                         "messages": r.get("messages")})
    if len(rows) != 16:
        raise SystemExit(f"expected 16 prompts, got {len(rows)}")
    return rows, hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def git_sha() -> str:
    p = subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "-C", str(WT), "status", "--porcelain", "-uno"], capture_output=True,
                           text=True, check=False).stdout.strip()
    return p.stdout.strip() + ("-dirty" if dirty else "")


def check_binary(bin_dir: Path) -> dict:
    need = ["draft-dflash", "--spec-draft-n-max", "--spec-conf-budget"]
    found = dict.fromkeys(need, False)
    for f in [bin_dir / "llama-server", *sorted(bin_dir.glob("lib*.so"))]:
        if f.is_file():
            blob = f.read_bytes()
            for k in need:
                found[k] = found[k] or k.encode() in blob
    return {"strings": found, "ok": all(found.values())}


def http(port: int, path: str, payload: dict | None = None, timeout: float = 10) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def base_argv(np_: int = 4) -> list[str]:
    b = list(BASE)
    b[b.index("-np") + 1] = str(np_)
    return b


def server_cmd(bin_dir: Path, extra: list[str], port, np_: int = 4) -> list[str]:
    return [str(bin_dir / "llama-server"), "-m", MODEL, "-md", DRAFT, *base_argv(np_), *extra,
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


def run_arm(a, extra: list[str], prompts: list[dict], max_tokens: int, tag: str, np_: int = 4) -> dict:
    log = OUTPUT.parent / "spec-conf-2-logs" / f"{tag}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as lf:
        proc = subprocess.Popen(server_cmd(a.bin_dir, extra, a.port, np_), stdout=lf, stderr=subprocess.STDOUT,
                                start_new_session=True,
                                env={**os.environ, **ENV, "LD_LIBRARY_PATH": f"{a.bin_dir}:/opt/rocm/lib"})
    try:
        t0 = time.monotonic()
        while True:
            if proc.poll() is not None or time.monotonic() - t0 > 900:
                raise RuntimeError(f"{tag}: server not healthy (rc={proc.poll()}, log {log})")
            try:
                if http(a.port, "/health").get("status") == "ok":
                    break
            except (OSError, ValueError):
                pass
            time.sleep(2)

        def one(p: dict) -> dict:
            text = p["prompt"] if p["prompt"] is not None else \
                http(a.port, "/apply-template", {"messages": p["messages"]}, 60)["prompt"]
            r = http(a.port, "/completion", {"prompt": text, "n_predict": max_tokens, "temperature": 0.0,
                                             "top_k": 1, "seed": 42, "cache_prompt": False,
                                             "return_tokens": True, "stream": False}, 1800)
            t = r.get("timings", {})
            return {"id": p["id"], "tokens": r.get("tokens", []), "text": r.get("content", ""),
                    "predicted_n": t.get("predicted_n", 0), "predicted_ms": t.get("predicted_ms", 0.0),
                    "draft_n": t.get("draft_n", 0), "draft_n_accepted": t.get("draft_n_accepted", 0)}

        w0 = time.monotonic()
        with cf.ThreadPoolExecutor(np_) as ex:
            rows = list(ex.map(one, prompts))
        wall = time.monotonic() - w0
    finally:
        stop(proc)
    pn = sum(r["predicted_n"] for r in rows)
    dn = sum(r["draft_n"] for r in rows)
    acc = sum(r["draft_n_accepted"] for r in rows)
    steps = sum(max(1, r["predicted_n"] - r["draft_n_accepted"]) for r in rows)
    return {"tag": tag, "np": np_, "argv_extra": extra, "wall_s": wall, "agg_tok_s": pn / wall if wall else None,
            "predicted_n": pn, "draft_n": dn, "draft_n_accepted": acc, "accept_rate": acc / dn if dn else None,
            "step_ms": sum(r["predicted_ms"] for r in rows) / steps, "requests": rows, "utc": utc()}


def identity(ref: dict, arm: dict) -> list[dict]:
    rmap = {r["id"]: r for r in ref["requests"]}
    return [{"id": r["id"], "tok_eq": r["tokens"] == rmap[r["id"]]["tokens"],
             "text_eq": r["text"] == rmap[r["id"]]["text"]}
            for r in arm["requests"] if r["tokens"] != rmap[r["id"]]["tokens"] or r["text"] != rmap[r["id"]]["text"]]


def strip(res: dict) -> dict:
    return {k: v for k, v in res.items() if k != "requests"} | {
        "per_request": [{k: v for k, v in r.items() if k not in ("tokens", "text")} for r in res["requests"]]}


def run(a, prompts: list[dict], data: dict) -> None:
    p0 = {k: run_arm(a, v, prompts[:P0_PROMPTS], 128, f"p0-np1-{k}", np_=1) for k, v in P0_ARMS.items()}
    mm = identity(p0[REF_ARM], p0["conf_budget4"])
    no_acc0 = [k for k, v in p0.items() if not v["draft_n_accepted"] > 0]
    data["phase0"] = {"arms": {k: strip(v) for k, v in p0.items()}, "mismatches": mm, "zero_accept": no_acc0}
    save(data)
    if mm or no_acc0:
        data["verdict"] = "IDENTITY_FAIL"
        data["reason"] = f"phase0 np=1: {len(mm)} mismatches, zero-accept arms {no_acc0}"
        return
    p1 = {}
    for n in PHASE1_NMAX:
        res = run_arm(a, ["--spec-draft-n-max", str(n)], prompts, 128, f"p1-nmax{n}")
        p1[str(n)] = strip(res)
        data["phase1"] = p1
        save(data)
    t = [p1[str(n)]["step_ms"] for n in PHASE1_NMAX]
    data["T_max_over_T_min"] = max(t) / min(t)
    if data["T_max_over_T_min"] < FLAT_GATE:
        data["verdict"] = "FLAT_COST"
        return
    for i in range(N_PAIRS):
        names = list(ARMS)
        order = names[i % 4:] + names[:i % 4]
        pair = {"pair": i, "order": order, "arms": {}}
        raw = {}
        for arm in order:
            raw[arm] = run_arm(a, ARMS[arm], prompts, 256, f"p2-pair{i}-{arm}")
            pair["arms"][arm] = strip(raw[arm])
            save(data)
        pair["identity_mismatches"] = {c: identity(raw[REF_ARM], raw[c]) for c in ARMS if c != REF_ARM}
        cnt = {c: len(m) for c, m in pair["identity_mismatches"].items()}
        limit = max(NP4_MISMATCH_FLOOR, cnt["baseline_nmax4"] + NP4_MISMATCH_SLACK)
        pair["mismatch_counts"], pair["mismatch_limit"] = cnt, limit
        data["pairs"].append(pair)
        save(data)
        print(f"pair {i}: np4 mismatches vs {REF_ARM} {cnt} (limit {limit})", file=sys.stderr, flush=True)
        no_acc = [k for k, v in raw.items() if not v["draft_n_accepted"] > 0]
        over = [c for c in CONF_ARMS if cnt[c] > limit]
        if over or (i == 0 and no_acc):
            data["verdict"] = "IDENTITY_FAIL"
            data["reason"] = f"pair {i}: zero-accept arms {no_acc}; over-limit {over}; counts {cnt} limit {limit}"
            return
    summ = {}
    for c in CONF_ARMS:
        ratios = [p["arms"][c]["agg_tok_s"] / max(p["arms"][b]["agg_tok_s"] for b in ("baseline_nmax4", REF_ARM))
                  for p in data["pairs"]]
        summ[c] = {"ratio_vs_best_baseline": ratios, "mean": statistics.fmean(ratios),
                   "wins": sum(r >= KEEP_MARGIN for r in ratios)}
    data["summary"] = summ
    keep = any(s["mean"] >= KEEP_MARGIN and s["wins"] >= KEEP_MIN_PAIRS for s in summ.values())
    data["verdict"] = "KEEP" if keep else "FUTILITY"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", type=Path, default=BIN)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--port", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    prompts, psha = load_prompts()
    chk = check_binary(a.bin_dir)
    if a.dry_run:
        print(json.dumps({"commit": git_sha(), "binary_check": chk, "prompts": len(prompts),
                          "prompt_sha256": psha, "phase1_nmax": PHASE1_NMAX,
                          "phase0": {k: server_cmd(a.bin_dir, v, "<port>", 1) for k, v in P0_ARMS.items()}, "env": ENV,
                          "lock": [LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive"],
                          "servers": {k: server_cmd(a.bin_dir, v, "<port>") for k, v in ARMS.items()},
                          "output": str(OUTPUT)}, indent=1))
        return 0 if chk["ok"] else 2
    if not chk["ok"]:
        raise SystemExit(f"binary lacks required flags: {chk}")
    if os.environ.get("SPEC_CONF2_LOCKED") != "1":
        p = subprocess.run([LOCK, "port", "--slot", "mi210-run"], check=True, capture_output=True, text=True)
        ports = re.findall(r"\b\d{4,5}\b", p.stdout)
        if not ports:
            raise SystemExit(f"cannot parse lock port: {p.stdout}")
        return subprocess.call([LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive", "--",
                                "env", "SPEC_CONF2_LOCKED=1", sys.executable, str(Path(__file__).resolve()),
                                "--port", ports[-1], *sys.argv[1:]])
    if a.port is None:
        raise SystemExit("locked invocation requires --port")
    data = {"task": "SPEC-CONF.1-step2", "created_utc": utc(), "commit": git_sha(),
            "binary_sha256": hashlib.sha256((a.bin_dir / "llama-server").read_bytes()).hexdigest(),
            "model": MODEL, "draft": DRAFT, "env": ENV, "base_argv": BASE, "arms": ARMS,
            "prompt_sha256": psha, "prompt_ids": [p["id"] for p in prompts],
            "gates": {"flat_gate": FLAT_GATE, "keep_margin": KEEP_MARGIN, "keep_min_pairs": KEEP_MIN_PAIRS,
                      "np4_mismatch_floor": NP4_MISMATCH_FLOOR, "np4_mismatch_slack": NP4_MISMATCH_SLACK},
            "phase0": None,
            "phase1": {}, "T_max_over_T_min": None, "pairs": [], "verdict": None}
    try:
        run(a, prompts, data)
    except (Exception, KeyboardInterrupt) as exc:
        data["verdict"] = data["verdict"] or "INCOMPLETE"
        data["reason"] = f"{type(exc).__name__}: {exc}"
    data["updated_utc"] = utc()
    save(data)
    print(json.dumps({"verdict": data["verdict"], "T_ratio": data["T_max_over_T_min"], "reason": data.get("reason")}))
    return 0 if data["verdict"] in ("KEEP", "FUTILITY", "FLAT_COST") else 1


if __name__ == "__main__":
    sys.exit(main())
