#!/usr/bin/env python3
"""DS41-VERIFY-0-LIVE-COST-CALIB-1 (P6): CPU-only DSpark calibration arm on S2 48T NUMA nodes 2+3.

Paired sweep: true no-spec (no draft model loaded) vs DSpark draft depth d=0..4, at prompt depths d1k and d32k.
Per arm: mean / median / CV of decode tok/s (CV <= 4% gate) and renewal rate (draft_n_accepted / draft_n).
Stop-on-futility: if every depth d=0..4 regresses vs true no-spec at every prompt depth, the arm is FUTILE and the
DS41-CONF.1 calibration rounds are NOT run. Otherwise >= 500 uncensored DS41-CONF.1 rounds (per-round draft
confidence p and acceptance label y, logged for every round regardless of the controller decision) are summarised:
Brier, log-loss, temperature scaling, entropy, decision regret.

Binary is the experimental worktree build; the production CPU tree and v11 builds are never used or mutated.
--dry-run validates command construction, NUMA pinning, port band and receipt schema without launching llama-server.
The receipt is "signed" with content_sha256 = sha256 of the canonical JSON (sorted keys, minus content_sha256).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TASK_ID = "DS41-VERIFY-0-LIVE-COST-CALIB-1"
BINARY = Path("/mnt/raid0/llm/llama-worktrees/cpu-v12-ds41-verify-20261204/build-cpu-exp/bin/llama-server")
PRODUCTION_ROOT = Path("/mnt/raid0/llm/kernels/production/cpu")
TARGET_MODEL = Path("/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/"
                    "DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf")
DRAFT_MODEL = Path("/mnt/raid0/llm/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-DSpark.gguf")
RECEIPT = REPO / "data" / "ds41-verify-20261204" / "p6_cpu_calib_receipt.json"

ENV_PREFIX = ["env", "HIP_VISIBLE_DEVICES=-1"]
NUMA_PREFIX = ["numactl", "--cpunodebind=2,3", "--interleave=1,2,3"]
TASKSET_PREFIX = ["taskset", "-c", "48-95"]
THREADS = 48
PORT_MIN, PORT_MAX, DEFAULT_PORT = 18400, 18499, 18412
DEFAULT_DATE = "2026-12-04"
DEPTHS = (0, 1, 2, 3, 4)
CONTEXTS = {"d1k": 1024, "d32k": 32768}
CV_GATE = 0.04
MIN_CONF_ROUNDS = 500
SCHEMA = "epyc.ds41.p6_cpu_calib.v1"
REQUIRED_KEYS = ("schema", "task_id", "status", "date", "chat_template_date", "binary", "target_model",
                 "draft_model", "pinning", "port", "depths", "contexts", "cv_gate", "commands", "sweep",
                 "futility", "conf1", "content_sha256")


# ----------------------------------------------------------------------------------------------- guards / commands
def check_port(port: int) -> int:
    if not (PORT_MIN <= int(port) <= PORT_MAX):
        raise ValueError(f"port {port} outside S2 band {PORT_MIN}-{PORT_MAX}")
    return int(port)


def check_binary(binary: Path) -> Path:
    """Immutable-v11 guard: refuse the production CPU tree and any v11 build."""
    b = Path(binary)
    s = str(b.resolve()) if b.exists() else str(b)
    if s.startswith(str(PRODUCTION_ROOT)) or str(b).startswith(str(PRODUCTION_ROOT)):
        raise ValueError(f"refusing production binary {b} (production tree is immutable)")
    if "v11" in s.split("/") or any("cpu-v11" in part for part in Path(s).parts):
        raise ValueError(f"refusing v11 binary {b} (v11 is immutable)")
    return b


def chat_template_kwargs(date: str) -> dict:
    return {"date_string": date}


def build_server_cmd(*, port: int = DEFAULT_PORT, depth: int | None, ctx_tokens: int,
                     date: str = DEFAULT_DATE, binary: Path = BINARY, target: Path = TARGET_MODEL,
                     draft: Path = DRAFT_MODEL) -> list[str]:
    """depth=None -> true no-spec (draft model not loaded). depth=0..4 -> DSpark loaded, --spec-draft-n-max depth."""
    check_port(port)
    check_binary(binary)
    if depth is not None and depth not in DEPTHS:
        raise ValueError(f"depth {depth} not in {DEPTHS}")
    cmd = [*ENV_PREFIX, *NUMA_PREFIX, *TASKSET_PREFIX, str(binary),
           "-m", str(target), "-t", str(THREADS), "-tb", str(THREADS), "-c", str(ctx_tokens + 1024),
           "--host", "127.0.0.1", "--port", str(port), "-np", "1", "--no-warmup", "--jinja",
           "--chat-template-kwargs", json.dumps(chat_template_kwargs(date), sort_keys=True)]
    if depth is not None:
        cmd += ["-md", str(draft), "--spec-draft-n-max", str(depth), "--spec-draft-n-min", "0", "-td", str(THREADS)]
    return cmd


def arm_name(depth: int | None) -> str:
    return "nospec" if depth is None else f"d{depth}"


def build_request(prompt: str, date: str = DEFAULT_DATE, n_predict: int = 128, seed: int = 0) -> dict:
    return {"messages": [{"role": "user", "content": prompt}], "max_tokens": n_predict, "temperature": 0.0,
            "seed": seed, "cache_prompt": False, "chat_template_kwargs": chat_template_kwargs(date)}


def validate_cmd(cmd: list[str], port: int) -> None:
    assert cmd[:2] == ENV_PREFIX, "HIP_VISIBLE_DEVICES=-1 missing"
    assert cmd[2:5] == NUMA_PREFIX, "numactl nodes 2+3 pinning missing"
    assert cmd[5:8] == TASKSET_PREFIX, "taskset 48-95 missing"
    assert cmd[cmd.index("--port") + 1] == str(check_port(port))
    check_binary(Path(cmd[8]))


# ----------------------------------------------------------------------------------------------- statistics
def summarize(samples: list[float]) -> dict:
    n = len(samples)
    if n == 0:
        return {"n": 0, "mean": None, "median": None, "cv": None, "cv_ok": False}
    mean = statistics.fmean(samples)
    sd = statistics.stdev(samples) if n > 1 else 0.0
    cv = sd / mean if mean > 0 else math.inf
    return {"n": n, "mean": mean, "median": statistics.median(samples), "cv": cv, "cv_ok": bool(cv <= CV_GATE)}


def renewal_rate(drafted: int, accepted: int) -> float | None:
    return accepted / drafted if drafted > 0 else None


def futility_verdict(sweep: dict) -> dict:
    """sweep[ctx][arm] = summary dict (with 'mean', 'cv_ok'). FUTILE iff every d=0..4 mean < nospec mean at every ctx."""
    per = {}
    all_cv_ok = True
    for ctx, arms in sweep.items():
        base = arms["nospec"]["mean"]
        all_cv_ok &= bool(arms["nospec"]["cv_ok"])
        per[ctx] = {}
        for d in DEPTHS:
            s = arms[arm_name(d)]
            all_cv_ok &= bool(s["cv_ok"])
            per[ctx][arm_name(d)] = {"speedup": s["mean"] / base, "regresses": bool(s["mean"] < base)}
    futile = all(v["regresses"] for c in per.values() for v in c.values())
    if not all_cv_ok:
        verdict = "INCONCLUSIVE_CV_GATE"
    elif futile:
        verdict = "STOP_ON_FUTILITY"
    else:
        verdict = "CONTINUE"
    best = max(((c, a, v["speedup"]) for c, av in per.items() for a, v in av.items()), key=lambda t: t[2])
    return {"verdict": verdict, "futile": futile, "cv_gate_passed": all_cv_ok, "per_ctx": per,
            "best": {"ctx": best[0], "arm": best[1], "speedup": best[2]}}


# ----------------------------------------------------------------------------------------------- DS41-CONF.1
_EPS = 1e-12


def _clip(p: float) -> float:
    return min(max(p, _EPS), 1 - _EPS)


def _logit(p: float) -> float:
    p = _clip(p)
    return math.log(p / (1 - p))


def _sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))


def brier(p: list[float], y: list[int]) -> float:
    return statistics.fmean((pi - yi) ** 2 for pi, yi in zip(p, y))


def log_loss(p: list[float], y: list[int]) -> float:
    return -statistics.fmean(yi * math.log(_clip(pi)) + (1 - yi) * math.log(1 - _clip(pi)) for pi, yi in zip(p, y))


def mean_entropy(p: list[float]) -> float:
    return statistics.fmean(-(_clip(q) * math.log(_clip(q)) + (1 - _clip(q)) * math.log(1 - _clip(q))) for q in p)


def fit_temperature(p: list[float], y: list[int]) -> float:
    """1-D NLL minimisation over T in sigmoid(logit(p)/T), golden-section on log T in [0.05, 20]."""
    z = [_logit(q) for q in p]

    def nll(log_t: float) -> float:
        t = math.exp(log_t)
        return log_loss([_sigmoid(zi / t) for zi in z], y)

    a, b = math.log(0.05), math.log(20.0)
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(80):
        if nll(c) < nll(d):
            b = d
        else:
            a = c
        c, d = b - g * (b - a), a + g * (b - a)
    return math.exp((a + b) / 2)


def regret(p: list[float], y: list[int], cost: float) -> float:
    """Draft iff p >= cost. Utility = y - cost if drafted else 0; oracle = max(y - cost, 0). Mean regret per round."""
    return statistics.fmean(max(yi - cost, 0.0) - ((yi - cost) if pi >= cost else 0.0) for pi, yi in zip(p, y))


def conf1_summary(rounds: list[dict], cost: float = 0.5, min_rounds: int = MIN_CONF_ROUNDS) -> dict:
    p = [float(r["p"]) for r in rounds]
    y = [int(bool(r["accepted"])) for r in rounds]
    censored = sum(1 for r in rounds if r.get("censored"))
    if censored:
        return {"status": "REJECTED_CENSORED_ROUNDS", "n_rounds": len(rounds), "n_censored": censored}
    if len(rounds) < min_rounds:
        return {"status": "INSUFFICIENT_ROUNDS", "n_rounds": len(rounds), "min_rounds": min_rounds}
    t = fit_temperature(p, y)
    pt = [_sigmoid(_logit(q) / t) for q in p]
    return {"status": "OK", "n_rounds": len(rounds), "min_rounds": min_rounds, "base_rate": statistics.fmean(y),
            "brier": brier(p, y), "log_loss": log_loss(p, y), "entropy": mean_entropy(p),
            "temperature": t, "brier_scaled": brier(pt, y), "log_loss_scaled": log_loss(pt, y),
            "regret_cost": cost, "regret": regret(p, y, cost), "regret_scaled": regret(pt, y, cost)}


# ----------------------------------------------------------------------------------------------- receipt
def canonical_sha(doc: dict) -> str:
    s = json.dumps({k: v for k, v in doc.items() if k != "content_sha256"}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode()).hexdigest()


def sign(doc: dict) -> dict:
    doc["content_sha256"] = canonical_sha(doc)
    return doc


def validate_receipt(doc: dict) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in doc]
    if missing:
        raise ValueError(f"receipt missing keys: {missing}")
    if doc["schema"] != SCHEMA:
        raise ValueError("bad schema id")
    check_port(doc["port"])
    if doc["content_sha256"] != canonical_sha(doc):
        raise ValueError("content_sha256 mismatch")


def base_receipt(port: int, date: str, binary: Path) -> dict:
    cmds = {ctx: {arm_name(d): build_server_cmd(port=port, depth=d, ctx_tokens=n, date=date, binary=binary)
                  for d in (None, *DEPTHS)} for ctx, n in CONTEXTS.items()}
    for per in cmds.values():
        for c in per.values():
            validate_cmd(c, port)
    return {"schema": SCHEMA, "task_id": TASK_ID, "status": "PENDING", "date": time.strftime("%Y-%m-%d"),
            "chat_template_date": date, "binary": str(binary), "target_model": str(TARGET_MODEL),
            "draft_model": str(DRAFT_MODEL),
            "pinning": {"env": "HIP_VISIBLE_DEVICES=-1", "numactl": NUMA_PREFIX[1:], "taskset": "48-95",
                        "threads": THREADS},
            "port": port, "depths": list(DEPTHS), "contexts": CONTEXTS, "cv_gate": CV_GATE,
            "min_conf_rounds": MIN_CONF_ROUNDS, "commands": cmds, "sweep": None, "futility": None, "conf1": None}


# ----------------------------------------------------------------------------------------------- live run
def _post(url: str, body: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _log_tail(log: Path | None, n: int = 40) -> str:
    if log is None or not Path(log).exists():
        return "<no log>"
    return "\n".join(Path(log).read_text(errors="replace").splitlines()[-n:])


def _wait_health(port: int, timeout: float = 1800, proc: subprocess.Popen | None = None,
                 log: Path | None = None) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited prematurely (rc={proc.returncode}); log tail:\n{_log_tail(log)}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"llama-server did not become healthy in {timeout}s; log tail:\n{_log_tail(log)}")


def make_prompt(ctx_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    words = ["alpha", "beta", "gamma", "delta", "kernel", "matrix", "vector", "token", "expert", "router"]
    body = " ".join(rng.choice(words) for _ in range(int(ctx_tokens * 0.9)))
    return f"{body}\n\nSummarise the text above and then continue writing a short technical note."


def run_arm(cmd: list[str], port: int, ctx_tokens: int, reps: int, date: str, log: Path) -> dict:
    with open(log, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    t_launch = time.time()
    print(f"[p6] launch ctx={ctx_tokens} log={log.name}", flush=True)
    try:
        _wait_health(port, proc=proc, log=log)
        print(f"[p6] healthy {log.name} ({time.time() - t_launch:.0f}s)", flush=True)
        _post(f"http://127.0.0.1:{port}/v1/chat/completions", build_request("warmup", date, 16))
        tps, drafted, accepted = [], 0, 0
        for i in range(reps):
            r = _post(f"http://127.0.0.1:{port}/v1/chat/completions",
                      build_request(make_prompt(ctx_tokens, i), date, seed=i))
            t = r.get("timings", {})
            tps.append(float(t["predicted_per_second"]))
            drafted += int(t.get("draft_n", 0))
            accepted += int(t.get("draft_n_accepted", 0))
            print(f"[p6] {log.name} rep {i + 1}/{reps}: {tps[-1]:.2f} t/s", flush=True)
        s = summarize(tps)
        s.update(samples=tps, draft_n=drafted, draft_n_accepted=accepted, renewal_rate=renewal_rate(drafted, accepted))
        return s
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()


def load_rounds(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--date", default=DEFAULT_DATE, help="pinned chat-template date string")
    ap.add_argument("--binary", type=Path, default=BINARY)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--conf-rounds", type=Path, help="JSONL of uncensored DS41-CONF.1 rounds {p, accepted}")
    ap.add_argument("--conf-cost", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=None, help=f"receipt path (live default {RECEIPT})")
    a = ap.parse_args(argv)

    doc = base_receipt(check_port(a.port), a.date, check_binary(a.binary))
    if a.dry_run:
        doc["status"] = "DRY_RUN_OK"
        validate_receipt(sign(doc))
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        print(json.dumps({"status": doc["status"], "n_commands": sum(len(v) for v in doc["commands"].values()),
                          "content_sha256": doc["content_sha256"]}), flush=True)
        return 0

    out = a.out or RECEIPT
    out.parent.mkdir(parents=True, exist_ok=True)
    if not a.binary.exists():
        doc["status"] = "BLOCKED_BINARY_MISSING"
    else:
        sweep = {}
        for ctx, n in CONTEXTS.items():
            sweep[ctx] = {}
            for d in (None, *DEPTHS):
                log = out.parent / f"p6_{ctx}_{arm_name(d)}.log"
                sweep[ctx][arm_name(d)] = run_arm(doc["commands"][ctx][arm_name(d)], a.port, n, a.reps, a.date, log)
        doc["sweep"] = sweep
        fut = futility_verdict(sweep)
        doc["futility"] = fut
        if fut["verdict"] == "STOP_ON_FUTILITY":
            doc["status"] = "STOPPED_ON_FUTILITY"
            doc["conf1"] = {"status": "SKIPPED_FUTILE"}
        elif a.conf_rounds and a.conf_rounds.exists():
            doc["conf1"] = conf1_summary(load_rounds(a.conf_rounds), a.conf_cost)
            doc["status"] = "OK" if doc["conf1"]["status"] == "OK" else f"CONF1_{doc['conf1']['status']}"
        else:
            doc["conf1"] = {"status": "BLOCKED_NO_CONF_ROUNDS"}
            doc["status"] = "SWEEP_ONLY"
    validate_receipt(sign(doc))
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"status": doc["status"], "receipt": str(out)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
