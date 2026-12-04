#!/usr/bin/env python3
"""DS41-VERIFY-0-LIVE-COST-CALIB-1 (P6): 1x MI210 hybrid DSpark calibration arm on the S1 exclusive partition.

Lane: region-lock slot mi210-run (--pin --gpu-quiet exclusive), HIP_VISIBLE_DEVICES=0, Node 0 cores 0-15 (-t 16),
-ngl 99 -ncmoe 37, port band 18360-18369, pinned chat-template date (CrossArch-Det).
Paired sweep: true no-spec (draft not loaded) vs DSpark d=0..4 at d1k and d32k; CV <= 4% gate per arm.
Stop-on-futility: every d=0..4 regresses vs no-spec at every ctx -> DS41-CONF.1 rounds are skipped.
Otherwise >= 500 uncensored fixed-depth DS41-CONF.1 rounds -> Brier, log-loss, temperature scaling, entropy, regret.

PRE-REQ: the S1 GPU build must carry P1 SpecFit fix fa6678f4a (cpu-v12-ds41-verify-20261204) cherry-picked.
--dry-run validates commands/partition/receipt schema without launching anything.
"""
from __future__ import annotations

import argparse
import datetime as _dt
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

REPO = Path(__file__).resolve().parents[2]
TASK_ID = "DS41-VERIFY-0-LIVE-COST-CALIB-1"
ARM = "MI210-HYBRID"
SCHEMA = "epyc.ds41.p6_mi210_hybrid.v1"
P1_SPECFIT_SHA = "fa6678f4a"
BINARY = Path("/mnt/raid0/llm/worktrees-cow/worktrees/s1-postv11-gpu-20261203/build-hip/bin/llama-server")
PRODUCTION_ROOT = "/mnt/raid0/llm/kernels/production/"
TARGET_MODEL = Path("/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/"
                    "DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf")
DRAFT_MODEL = Path("/mnt/raid0/llm/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-DSpark.gguf")
RECEIPT = REPO / "data" / "c26-campaign-20261130" / f"{TASK_ID}-{ARM}.json"

LOCK_PREFIX = ["/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock", "run", "--slot", "mi210-run", "--pin", "--gpu-quiet", "exclusive", "--"]
ENV_PREFIX = ["env", "HIP_VISIBLE_DEVICES=0"]
NUMA_PREFIX = ["numactl", "--cpunodebind=0", "--interleave=all"]
TASKSET_PREFIX = ["taskset", "-c", "0-15"]
CORES = "0-15"
THREADS = 16
NCMOE = 37
PORT_MIN, PORT_MAX, DEFAULT_PORT = 18360, 18369, 18360
DEFAULT_DATE = "2026-12-04"
DEPTHS = (0, 1, 2, 3, 4)
CONTEXTS = {"d1k": 1024, "d32k": 32768}
CV_GATE = 0.04
MIN_CONF_ROUNDS = 500
# llama_specfit_parse_costs (src/llama-sync-plan.h): plain comma-separated positive floats indexed by depth d=0..;
# any malformed token (e.g. "0:1.0") silently falls back to built-in defaults, so the format is asserted below.
SPECFIT_COSTS = "1.000,1.634,2.917,3.622,4.327"
SPEC_TYPE = "draft-dspark"  # common/speculative.cpp type-name table
CONF1_TARGET_PORT, CONF1_DRAFT_PORT = 18361, 18362
CONF1_DIR = REPO / "data" / "ds41-verify-20261204"
CONF1_ROUNDS_OUT = CONF1_DIR / "p6_mi210_conf1_rounds.jsonl"
COLLECTOR = REPO / "scripts" / "ds41_collect_conf1_rounds.py"
REQUIRED_KEYS = ("schema", "task_id", "arm", "status", "chat_template_date", "binary", "p1_specfit_sha",
                 "target_model", "draft_model", "partition", "port", "depths", "contexts", "cv_gate",
                 "min_conf_rounds", "commands", "sweep", "futility", "conf1", "content_sha256")


# ------------------------------------------------------------------------------------------- guards / commands
def check_port(port: int) -> int:
    if not (PORT_MIN <= int(port) <= PORT_MAX):
        raise ValueError(f"port {port} outside S1 MI210 band {PORT_MIN}-{PORT_MAX}")
    return int(port)


def check_binary(binary: Path) -> Path:
    b = Path(binary)
    cands = {str(b), str(b.resolve())}
    if any(c.startswith(PRODUCTION_ROOT) for c in cands):
        raise ValueError(f"refusing production binary {b} (production tree is immutable)")
    return b


def chat_template_kwargs(date_iso: str) -> dict:
    """Identical to ds41_verify_p6_cpu_calib.chat_template_kwargs (CrossArch-Det: same rendered prompt on CPU/GPU)."""
    d = _dt.date.fromisoformat(date_iso)
    if d.isoformat() != date_iso:
        raise ValueError(f"pinned template date must be YYYY-MM-DD, got {date_iso!r}")
    return {"date_string": date_iso}


def check_specfit_costs(costs: str = SPECFIT_COSTS) -> list[float]:
    vals = [float(x) for x in costs.split(",")]
    if len(vals) < 2 or not all(v > 0 for v in vals):
        raise ValueError(f"SpecFit costs {costs!r} would be rejected by llama_specfit_parse_costs")
    return vals


def arm_name(depth: int | None) -> str:
    return "nospec" if depth is None else f"d{depth}"


def build_server_cmd(*, port: int = DEFAULT_PORT, depth: int | None, ctx_tokens: int, date: str = DEFAULT_DATE,
                     binary: Path = BINARY, target: Path = TARGET_MODEL, draft: Path = DRAFT_MODEL) -> list[str]:
    check_port(port)
    check_binary(binary)
    if depth is not None and depth not in DEPTHS:
        raise ValueError(f"depth {depth} not in {DEPTHS}")
    env = list(ENV_PREFIX)
    if depth is not None:
        # Fixed-depth cost calibration disables SpecFit pruning (same as S2 CPU arm) so d=0..4 measure true per-depth cost.
        env += ["LLAMA_DSPARK_SPECFIT=0"]
    cmd = [*LOCK_PREFIX, *env, *NUMA_PREFIX, *TASKSET_PREFIX, str(binary),
           "-m", str(target), "-ngl", "99", "-ncmoe", str(NCMOE), "-t", str(THREADS), "-tb", str(THREADS),
           "-c", str(ctx_tokens + 1024), "--host", "127.0.0.1", "--port", str(port), "-np", "1",
           "--no-warmup", "--jinja", "--chat-template-kwargs", json.dumps(chat_template_kwargs(date), sort_keys=True)]
    if depth is not None:
        cmd += ["-md", str(draft), "-ngld", "99", "--spec-type", SPEC_TYPE, "--spec-draft-n-max", str(depth),
                "--spec-draft-n-min", "0", "--spec-draft-p-min", "0", "-td", str(THREADS)]
    return cmd


def validate_cmd(cmd: list[str], port: int) -> None:
    n = len(LOCK_PREFIX)
    if cmd[:n] != LOCK_PREFIX:
        raise ValueError("region-lock mi210-run exclusive prefix missing")
    if cmd[n:n + 2] != ENV_PREFIX:
        raise ValueError("HIP_VISIBLE_DEVICES=0 missing")
    i = cmd.index("numactl")
    if cmd[i:i + 3] != NUMA_PREFIX or cmd[i + 3:i + 6] != TASKSET_PREFIX:
        raise ValueError("Node 0 / cores 0-15 pinning missing")
    if cmd[cmd.index("-t") + 1] != str(THREADS) or cmd[cmd.index("-ncmoe") + 1] != str(NCMOE):
        raise ValueError("-t 16 / -ncmoe 37 missing")
    if cmd[cmd.index("--port") + 1] != str(check_port(port)):
        raise ValueError("port mismatch")
    check_binary(Path(cmd[i + 6]))


def build_request(prompt: str, date: str = DEFAULT_DATE, n_predict: int = 128, seed: int = 0) -> dict:
    return {"messages": [{"role": "user", "content": prompt}], "max_tokens": n_predict, "temperature": 0.0,
            "seed": seed, "cache_prompt": False, "chat_template_kwargs": chat_template_kwargs(date)}


# ------------------------------------------------------------------------------------------- statistics / futility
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
    per, all_cv_ok = {}, True
    for ctx, arms in sweep.items():
        base = arms["nospec"]["mean"]
        all_cv_ok &= bool(arms["nospec"]["cv_ok"])
        per[ctx] = {}
        for d in DEPTHS:
            s = arms[arm_name(d)]
            all_cv_ok &= bool(s["cv_ok"])
            per[ctx][arm_name(d)] = {"speedup": s["mean"] / base, "regresses": bool(s["mean"] < base)}
    futile = all(v["regresses"] for c in per.values() for v in c.values())
    verdict = "INCONCLUSIVE_CV_GATE" if not all_cv_ok else ("STOP_ON_FUTILITY" if futile else "CONTINUE")
    best = max(((c, a, v["speedup"]) for c, av in per.items() for a, v in av.items()), key=lambda t: t[2])
    return {"verdict": verdict, "futile": futile, "cv_gate_passed": all_cv_ok, "per_ctx": per,
            "best": {"ctx": best[0], "arm": best[1], "speedup": best[2]}}


# ------------------------------------------------------------------------------------------- DS41-CONF.1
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
    return statistics.fmean(max(yi - cost, 0.0) - ((yi - cost) if pi >= cost else 0.0) for pi, yi in zip(p, y))


def conf1_summary(rounds: list[dict], cost: float = 0.5, min_rounds: int = MIN_CONF_ROUNDS) -> dict:
    censored = sum(1 for r in rounds if r.get("censored"))
    if censored:
        return {"status": "REJECTED_CENSORED_ROUNDS", "n_rounds": len(rounds), "n_censored": censored}
    if len(rounds) < min_rounds:
        return {"status": "INSUFFICIENT_ROUNDS", "n_rounds": len(rounds), "min_rounds": min_rounds}
    p = [float(r["p"]) for r in rounds]
    y = [int(bool(r["accepted"])) for r in rounds]
    t = fit_temperature(p, y)
    pt = [_sigmoid(_logit(q) / t) for q in p]
    return {"status": "OK", "n_rounds": len(rounds), "min_rounds": min_rounds, "base_rate": statistics.fmean(y),
            "brier": brier(p, y), "log_loss": log_loss(p, y), "entropy": mean_entropy(p), "temperature": t,
            "brier_scaled": brier(pt, y), "log_loss_scaled": log_loss(pt, y), "regret_cost": cost,
            "regret": regret(p, y, cost), "regret_scaled": regret(pt, y, cost)}


def synthetic_rounds(n: int, seed: int = 0, depth: int = 3) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        p = rng.random()
        out.append({"p": p, "accepted": rng.random() < p, "depth": depth, "censored": False})
    return out


def load_rounds(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# ------------------------------------------------------------------------------------------- receipt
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
    return {"schema": SCHEMA, "task_id": TASK_ID, "arm": ARM, "status": "PENDING", "chat_template_date": date,
            "binary": str(binary), "p1_specfit_sha": P1_SPECFIT_SHA, "target_model": str(TARGET_MODEL),
            "draft_model": str(DRAFT_MODEL),
            "partition": {"region_lock": LOCK_PREFIX[:-1], "hip_visible_devices": "0", "numa_node": 0,
                          "cores": CORES, "threads": THREADS, "ncmoe": NCMOE, "port_band": [PORT_MIN, PORT_MAX]},
            "specfit": {"enabled": True, "costs": SPECFIT_COSTS}, "spec_type": SPEC_TYPE,
            "port": port, "depths": list(DEPTHS), "contexts": CONTEXTS, "cv_gate": CV_GATE,
            "min_conf_rounds": MIN_CONF_ROUNDS, "commands": cmds, "sweep": None, "futility": None, "conf1": None}


# ------------------------------------------------------------------------------------------- DS41-CONF.1 live
def build_conf1_cmds(date: str = DEFAULT_DATE, binary: Path = BINARY) -> dict:
    """ds41_run_p6_conf1_live.py protocol on the MI210 lane: two plain (no-spec) servers, target + standalone draft.
    The target holds the exclusive mi210-run lock; the draft is launched only after the target is healthy (lock held)."""
    check_binary(binary)
    common = ["--host", "127.0.0.1", "-np", "1", "--no-warmup", "--jinja",
              "--chat-template-kwargs", json.dumps(chat_template_kwargs(date), sort_keys=True)]
    pin = [*NUMA_PREFIX, *TASKSET_PREFIX, str(binary)]
    return {"target": [*LOCK_PREFIX, *ENV_PREFIX, *pin, "-m", str(TARGET_MODEL), "-ngl", "99", "-ncmoe", str(NCMOE),
                       "-t", str(THREADS), "--port", str(check_port(CONF1_TARGET_PORT)), *common],
            "draft": [*ENV_PREFIX, *pin, "-m", str(DRAFT_MODEL), "-ngl", "99", "-t", str(THREADS),
                      "--port", str(check_port(CONF1_DRAFT_PORT)), *common]}


def load_collector():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ds41_collect_conf1_rounds", COLLECTOR)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_conf1_live(n_rounds: int, date: str, cost: float, binary: Path, rounds_out: Path, log_dir: Path) -> dict:
    """Collect >= n_rounds uncensored rounds (target greedy vs standalone-draft top-1) and score them."""
    if n_rounds < MIN_CONF_ROUNDS:
        raise ValueError(f"conf1 rounds must be >= {MIN_CONF_ROUNDS}")
    col = load_collector()
    cmds = build_conf1_cmds(date, binary)
    procs = []
    try:
        for role in ("target", "draft"):
            log = log_dir / f"p6_mi210_conf1_{role}.log"
            with open(log, "w") as lf:
                proc = subprocess.Popen(cmds[role], stdout=lf, stderr=subprocess.STDOUT)
            procs.append(proc)
            _wait_health(CONF1_TARGET_PORT if role == "target" else CONF1_DRAFT_PORT, proc)
        rows = col.collect(col.http_fetch_factory(CONF1_DRAFT_PORT, CONF1_TARGET_PORT), n_rounds, date, progress=True)
    finally:
        for proc in reversed(procs):
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
    val = col.validate_rows(rows, MIN_CONF_ROUNDS)
    out = {"protocol": "ds41_run_p6_conf1_live", "commands": cmds, "validation": val, "rounds_out": None}
    if val["n_censored"] == 0:
        out["rounds_out"], out["jsonl_sha256"] = str(rounds_out), col.write_jsonl(rows, rounds_out)
    out.update(conf1_summary(rows, cost) if val["status"] == "OK" else {"status": f"INVALID_{val['status']}"})
    return out


# ------------------------------------------------------------------------------------------- live run
def _post(url: str, body: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _wait_health(port: int, proc: subprocess.Popen, timeout: float = 1800) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited prematurely (rc={proc.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2)
    raise TimeoutError(f"llama-server not healthy in {timeout}s")


def make_prompt(ctx_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    words = ["alpha", "beta", "gamma", "delta", "kernel", "matrix", "vector", "token", "expert", "router"]
    body = " ".join(rng.choice(words) for _ in range(int(ctx_tokens * 0.9)))
    return f"{body}\n\nSummarise the text above and then continue writing a short technical note."


def run_arm(cmd: list[str], port: int, ctx_tokens: int, reps: int, date: str, log: Path) -> dict:
    with open(log, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    try:
        _wait_health(port, proc)
        _post(f"http://127.0.0.1:{port}/v1/chat/completions", build_request("warmup", date, 16))
        tps, drafted, accepted = [], 0, 0
        for i in range(reps):
            r = _post(f"http://127.0.0.1:{port}/v1/chat/completions",
                      build_request(make_prompt(ctx_tokens, i), date, seed=i))
            t = r.get("timings", {})
            tps.append(float(t["predicted_per_second"]))
            drafted += int(t.get("draft_n", 0))
            accepted += int(t.get("draft_n_accepted", 0))
        s = summarize(tps)
        s.update(samples=tps, draft_n=drafted, draft_n_accepted=accepted, renewal_rate=renewal_rate(drafted, accepted))
        return s
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--date", default=DEFAULT_DATE, help="pinned chat-template date (CrossArch-Det)")
    ap.add_argument("--binary", type=Path, default=BINARY)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--conf-rounds", type=Path, help="JSONL of uncensored fixed-depth DS41-CONF.1 rounds {p, accepted}")
    ap.add_argument("--conf-cost", type=float, default=0.5)
    ap.add_argument("--conf-live-rounds", type=int, default=512,
                    help="rounds for built-in live DS41-CONF.1 collection when --conf-rounds is not given")
    ap.add_argument("--no-conf-live", action="store_true", help="skip built-in live DS41-CONF.1 collection")
    ap.add_argument("--conf-rounds-out", type=Path, default=CONF1_ROUNDS_OUT)
    ap.add_argument("--out", type=Path, default=None, help=f"receipt path (live default {RECEIPT})")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if not 0 <= a.conf_cost <= 1:
        raise ValueError("--conf-cost must be in [0, 1]")
    if a.conf_live_rounds < MIN_CONF_ROUNDS:
        raise ValueError(f"--conf-live-rounds must be >= {MIN_CONF_ROUNDS}")
    doc = base_receipt(check_port(a.port), a.date, check_binary(a.binary))
    if a.dry_run:
        doc["conf1"] = conf1_summary(synthetic_rounds(MIN_CONF_ROUNDS), a.conf_cost)
        doc["conf1_live_commands"] = build_conf1_cmds(a.date, a.binary)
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
                log = out.parent / f"p6_mi210_{ctx}_{arm_name(d)}.log"
                sweep[ctx][arm_name(d)] = run_arm(doc["commands"][ctx][arm_name(d)], a.port, n, a.reps, a.date, log)
        doc["sweep"] = sweep
        doc["futility"] = fut = futility_verdict(sweep)
        if fut["verdict"] == "STOP_ON_FUTILITY":
            doc["status"], doc["conf1"] = "STOPPED_ON_FUTILITY", {"status": "SKIPPED_FUTILE"}
        elif a.conf_rounds:
            if not a.conf_rounds.exists():
                raise FileNotFoundError(a.conf_rounds)
            doc["conf1"] = conf1_summary(load_rounds(a.conf_rounds), a.conf_cost)
            doc["status"] = "OK" if doc["conf1"]["status"] == "OK" else f"CONF1_{doc['conf1']['status']}"
        elif not a.no_conf_live:
            doc["conf1"] = run_conf1_live(a.conf_live_rounds, a.date, a.conf_cost, a.binary, a.conf_rounds_out,
                                          out.parent)
            doc["status"] = "OK" if doc["conf1"]["status"] == "OK" else f"CONF1_{doc['conf1']['status']}"
        else:
            doc["status"], doc["conf1"] = "SWEEP_ONLY", {"status": "BLOCKED_NO_CONF_ROUNDS"}
    validate_receipt(sign(doc))
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"status": doc["status"], "receipt": str(out)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
