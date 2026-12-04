#!/usr/bin/env python3
"""V12 DF2 conv-fuse gate on MI210 (27B Q8_0 + DFlash2 Q8_0, draft-dflash n_max 7, temp 0).

A/B: OFF = GGML_CUDA_AK_DF2_CONV_FUSE=0 vs ON = GGML_CUDA_AK_DF2_CONV_FUSE=1 + GGML_CUDA_AK_FUSE_LOG=1.
np=1: 3 ABBA reps (12 prompts x 256 tok, sequential); np=4: 3 ABBA reps (16 prompts x 256 tok, 4 concurrent).
Rep order alternates OFF,ON,ON,OFF / ON,OFF,OFF,ON (np=1 rep 0 starts OFF so the first ON has a reference).
Fail-fast on the first ON run: server log must contain the ak_log_once firing line
("ggml_cuda_ak: <what> fused (first hit ...)" matching --witness-regex) else NO_FIRE, and np=1 greedy
tokens+text must be 100% identical to OFF else IDENTITY_FAIL (np=1 identity checked on every ON run;
np=4 mismatches recorded only, batched reduction order may legitimately differ).
Verdict: KEEP_V12 iff mean ON/OFF tok/s >= KEEP_MARGIN at both np=1 and np=4, else NEUTRAL.
Prompts: the 16 DF2 prompts (dev12 + first 4 of holdout36), as in spec_conf_2_mi210.py.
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
OUTPUT = ROOT / "data/c26-campaign-20261130/V12-DF2-CONV-FUSE-MI210.json"
LOGDIR = OUTPUT.parent / "v12-df2-conv-fuse-logs"
ENV = {"HIP_VISIBLE_DEVICES": "0", "LLAMA_KV_HEAD_MAJOR": "1", "GGML_HIP_I8PC": "1"}
FUSE_VAR = "GGML_CUDA_AK_DF2_CONV_FUSE"
ARMS = {"OFF": {FUSE_VAR: "0"}, "ON": {FUSE_VAR: "1", "GGML_CUDA_AK_FUSE_LOG": "1"}}
BASE = ["-ngl", "99", "-ngld", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-c", "32768",
        "--kv-unified", "--no-mmap", "--device", "ROCm0", "--device-draft", "ROCm0",
        "--spec-type", "draft-dflash", "--spec-draft-n-max", "7", "--temp", "0", "--seed", "42"]
NP_CFG = {1: 12, 4: 16}  # np -> n prompts
N_REPS = 3
MAX_TOK = 256
WITNESS_RE = r"ggml_cuda_ak: .*(DF2|df2|dflash).* fused \(first hit"
KEEP_MARGIN = 1.01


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
    need = ["draft-dflash", "--spec-draft-n-max", FUSE_VAR, "GGML_CUDA_AK_FUSE_LOG"]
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


def server_cmd(bin_dir: Path, np_: int, port) -> list[str]:
    return [str(bin_dir / "llama-server"), "-m", MODEL, "-md", DRAFT, *BASE, "-np", str(np_),
            "-lv", "4", "--host", "127.0.0.1", "--port", str(port)]


def stop(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def run_arm(a, arm: str, np_: int, prompts: list[dict], tag: str) -> dict:
    log = LOGDIR / f"{tag}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in (FUSE_VAR, "GGML_CUDA_AK_FUSE_LOG")}
    env |= ENV | ARMS[arm] | {"LD_LIBRARY_PATH": f"{a.bin_dir}:/opt/rocm/lib"}
    with open(log, "w") as lf:
        proc = subprocess.Popen(server_cmd(a.bin_dir, np_, a.port), stdout=lf, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env)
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
            r = http(a.port, "/completion", {"prompt": text, "n_predict": MAX_TOK, "temperature": 0.0,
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
    witness = [ln.strip() for ln in log.read_text(errors="replace").splitlines() if re.search(a.witness_regex, ln)]
    pn = sum(r["predicted_n"] for r in rows)
    dn = sum(r["draft_n"] for r in rows)
    acc = sum(r["draft_n_accepted"] for r in rows)
    return {"tag": tag, "arm": arm, "np": np_, "wall_s": wall, "agg_tok_s": pn / wall if wall else None,
            "predicted_n": pn, "draft_n": dn, "draft_n_accepted": acc, "accept_rate": acc / dn if dn else None,
            "witness_lines": witness, "log": str(log), "requests": rows, "utc": utc()}


def identity(ref: dict, res: dict) -> list[dict]:
    rmap = {r["id"]: r for r in ref["requests"]}
    return [{"id": r["id"], "tok_eq": r["tokens"] == rmap[r["id"]]["tokens"],
             "text_eq": r["text"] == rmap[r["id"]]["text"]}
            for r in res["requests"] if r["tokens"] != rmap[r["id"]]["tokens"] or r["text"] != rmap[r["id"]]["text"]]


def strip(res: dict) -> dict:
    return {k: v for k, v in res.items() if k != "requests"} | {
        "per_request": [{k: v for k, v in r.items() if k not in ("tokens", "text")} for r in res["requests"]]}


def order(rep: int) -> list[str]:
    return ["OFF", "ON", "ON", "OFF"] if rep % 2 == 0 else ["ON", "OFF", "OFF", "ON"]


def run(a, prompts: list[dict], data: dict) -> None:
    ref1 = None  # np=1 OFF greedy reference
    for np_, n in NP_CFG.items():
        ps = prompts[:n]
        blk = data["np"][str(np_)] = {"n_prompts": n, "reps": []}
        for rep in range(N_REPS):
            r = {"rep": rep, "order": order(rep), "runs": [], "identity_mismatches": []}
            blk["reps"].append(r)
            raw: dict[str, list[dict]] = {"OFF": [], "ON": []}
            for k, arm in enumerate(r["order"]):
                res = run_arm(a, arm, np_, ps, f"np{np_}-rep{rep}-{k}-{arm}")
                raw[arm].append(res)
                r["runs"].append(strip(res))
                if np_ == 1 and arm == "OFF" and ref1 is None:
                    ref1 = res
                if arm == "ON":
                    data["firing_witness_count"] += len(res["witness_lines"])
                    if not res["witness_lines"]:
                        data["verdict"], data["reason"] = "NO_FIRE", f"{res['tag']}: no witness line ({res['log']})"
                        save(data)
                        return
                    ref = ref1 if np_ == 1 else (raw["OFF"][0] if raw["OFF"] else None)
                    if ref is not None:
                        mm = identity(ref, res)
                        r["identity_mismatches"].append({"tag": res["tag"], "n": len(mm), "ids": mm})
                        if np_ == 1:
                            data["identity_mismatches_np1"] += len(mm)
                            if mm:
                                data["verdict"] = "IDENTITY_FAIL"
                                data["reason"] = f"{res['tag']}: {len(mm)}/{n} np=1 greedy mismatches vs OFF"
                                save(data)
                                return
                        else:
                            data["identity_mismatches_np4"] += len(mm)
                save(data)
            m = {arm: statistics.fmean(x["agg_tok_s"] for x in raw[arm]) for arm in raw}
            r["tok_s"] = m
            r["ratio_on_off"] = m["ON"] / m["OFF"]
            r["accept_rate"] = {arm: statistics.fmean(x["accept_rate"] or 0.0 for x in raw[arm]) for arm in raw}
            save(data)
        ratios = [x["ratio_on_off"] for x in blk["reps"]]
        blk["mean_ratio"] = statistics.fmean(ratios)
        blk["speedup_pct"] = 100 * (blk["mean_ratio"] - 1)
        blk["accept_rate"] = {arm: statistics.fmean(x["accept_rate"][arm] for x in blk["reps"]) for arm in ARMS}
        data["summary"][f"np{np_}_speedup_pct"] = blk["speedup_pct"]
        data["summary"][f"np{np_}_accept_rate"] = blk["accept_rate"]
    keep = all(data["np"][str(k)]["mean_ratio"] >= KEEP_MARGIN for k in NP_CFG)
    data["verdict"] = "KEEP_V12" if keep else "NEUTRAL"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", type=Path, default=BIN)
    ap.add_argument("--witness-regex", default=WITNESS_RE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--port", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    prompts, psha = load_prompts()
    chk = check_binary(a.bin_dir)
    if a.dry_run:
        print(json.dumps({"commit": git_sha(), "binary_check": chk, "prompts": len(prompts),
                          "prompt_sha256": psha, "np_cfg": NP_CFG, "reps": N_REPS, "order": [order(0), order(1)],
                          "env": ENV, "arms": ARMS, "witness_regex": a.witness_regex,
                          "lock": [LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive"],
                          "servers": {f"np{k}": server_cmd(a.bin_dir, k, "<port>") for k in NP_CFG},
                          "output": str(OUTPUT)}, indent=1))
        return 0 if chk["ok"] else 2
    if not chk["ok"]:
        raise SystemExit(f"binary lacks required strings: {chk}")
    if os.environ.get("V12_DF2_LOCKED") != "1":
        p = subprocess.run([LOCK, "port", "--slot", "mi210-run"], check=True, capture_output=True, text=True)
        ports = re.findall(r"\b\d{4,5}\b", p.stdout)
        if not ports:
            raise SystemExit(f"cannot parse lock port: {p.stdout}")
        return subprocess.call([LOCK, "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive", "--",
                                "env", "V12_DF2_LOCKED=1", sys.executable, str(Path(__file__).resolve()),
                                "--port", ports[-1], *sys.argv[1:]])
    if a.port is None:
        raise SystemExit("locked invocation requires --port")
    data = {"task": "V12-DF2-CONV-FUSE-MI210", "created_utc": utc(), "commit": git_sha(),
            "binary_sha256": hashlib.sha256((a.bin_dir / "llama-server").read_bytes()).hexdigest(),
            "model": MODEL, "draft": DRAFT, "env": ENV, "arms": ARMS, "base_argv": BASE,
            "prompt_sha256": psha, "prompt_ids": [p["id"] for p in prompts], "witness_regex": a.witness_regex,
            "gates": {"keep_margin": KEEP_MARGIN, "reps": N_REPS, "max_tokens": MAX_TOK},
            "firing_witness_count": 0, "identity_mismatches_np1": 0, "identity_mismatches_np4": 0,
            "np": {}, "summary": {}, "verdict": None}
    try:
        run(a, prompts, data)
    except (Exception, KeyboardInterrupt) as exc:
        data["verdict"] = data["verdict"] or "INCOMPLETE"
        data["reason"] = f"{type(exc).__name__}: {exc}"
    data["updated_utc"] = utc()
    save(data)
    print(json.dumps({"verdict": data["verdict"], "summary": data["summary"], "reason": data.get("reason")}))
    return 0 if data["verdict"] in ("KEEP_V12", "NEUTRAL") else 1


if __name__ == "__main__":
    sys.exit(main())
