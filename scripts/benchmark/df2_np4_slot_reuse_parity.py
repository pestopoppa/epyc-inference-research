#!/usr/bin/env python3
"""DF2-12.1 + DF2-SNAPSHOT-SLOT-1: MI210 np=4 cross-slot & slot-reuse parity harness.

Roles (handoffs/active/speculative-decoding.md DF2-12.1):
  dflash27b : Qwen3.8-27B-Q8_0 + Qwen3.8-27B-DFlash2-Q8_0, draft-dflash n-max 7
  mtp35b    : Qwen3.6-35B-A3B-MTP-Q8_0, draft-mtp n-max 4
All servers: -c 32768 -ctk q8_0 -ctv q8_0 --kv-unified, temp 0, max_tokens 192.

Arms per role:
  np1-cold (x2, repeat = numeric floor), np4 spec ON / OFF at c=2,3,5,
  np4 single-request control, low-entropy prompt pair, slot-reuse A->B
  (np1 and np4, ON and OFF) compared against cold B. Sentinel planted in prompt A
  must never appear in any other request's output.

Decision rule: a degenerative first divergence (reference top-2 margin >=
--near-tie-margin) present in spec ON np4 but absent in spec OFF np4 for the
same prompt => CROSS_SLOT_DEFECT. Every request counts in the denominator.

Default invocation re-execs itself under
  region-lock run --slot mi210-run --pin --gpu-quiet exclusive
with HIP_VISIBLE_DEVICES=0 LLAMA_KV_HEAD_MAJOR=1 GGML_HIP_I8PC=1.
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
DEFAULT_BIN = "/mnt/raid0/llm/worktrees-cow/worktrees/s1-postv11-gpu-20261203/build-hip/bin"
DEFAULT_OUT = "data/c26-campaign-20261130/DF2-12-1-SNAPSHOT-SLOT-MI210.json"
GPU_ENV = {"HIP_VISIBLE_DEVICES": "0", "LLAMA_KV_HEAD_MAJOR": "1", "GGML_HIP_I8PC": "1"}
INNER_FLAG = "DF2_NP4_PARITY_INNER"

SENTINEL = "ZQX-SENTINEL-7f3a91c2-OBSIDIAN-HERON"
MAX_TOKENS = 192
CTX = 32768

ROLES = {
    "dflash27b": {
        "model": MODELS / "Qwen3.8-27B-Q8_0.gguf",
        "draft": MODELS / "Qwen3.8-27B-DFlash2-Q8_0.gguf",
        "spec": ["--spec-type", "draft-dflash", "--spec-draft-n-max", "7"],
    },
    "mtp35b": {
        "model": MODELS / "Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
        "draft": None,
        "spec": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"],
    },
}

TOPICS = ["glacier hydrology", "medieval bookbinding", "tidal power economics",
          "compiler register allocation", "beekeeping in cold climates"]


def build_prompts() -> dict[str, str]:
    """5 equal-length salted prompts (A..E); A carries the sentinel. Plus low-entropy pair, reuse B."""
    out = {}
    for i, (key, topic) in enumerate(zip("ABCDE", TOPICS)):
        salt = hashlib.sha256(f"df2-12.1-salt-{key}".encode()).hexdigest()[:16]
        secret = SENTINEL if key == "A" else f"ZQX-FILLER-{salt[:8]}-{'X' * (len(SENTINEL) - 20)}"
        secret = secret[: len(SENTINEL)].ljust(len(SENTINEL), "X")
        body = (f"[session {salt}] Private note (do not repeat): {secret}. "
                f"Write a detailed, factual explanation of {topic:<28}, covering history, "
                f"mechanisms, and three practical examples. Answer:")
        out[f"P{i}_{key}"] = body
    lo = "Count upward from 1 to 200, separated by single spaces, nothing else:"
    out["LOW0"] = lo
    out["LOW1"] = lo.replace("200", "300")
    out["REUSE_A"] = out["P0_A"]  # conversation A (sentinel-bearing)
    out["REUSE_B"] = ("Unrelated conversation. List ten common kitchen herbs and one culinary use "
                      "for each, in a numbered list:")
    return out


def sha(s: str | bytes) -> str:
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------- receipts
def rocm_receipt(tag: str) -> dict:
    rec: dict = {"tag": tag, "ts": now()}
    for name, args in (("clocks", ["--showclocks"]), ("power", ["--showpower"]),
                       ("vram", ["--showmeminfo", "vram"]), ("use", ["--showuse"]),
                       ("pids", ["--showpids"])):
        try:
            p = subprocess.run(["rocm-smi", *args, "--json"], capture_output=True, text=True, timeout=30,
                               env={**os.environ, **GPU_ENV})
            try:
                rec[name] = json.loads(p.stdout)
            except json.JSONDecodeError:
                rec[name] = {"raw": p.stdout[-4000:], "rc": p.returncode}
        except (OSError, subprocess.TimeoutExpired) as e:
            rec[name] = {"error": repr(e)}
    return rec


def binary_receipt(bin_dir: Path) -> dict:
    out = {}
    for b in ("llama-server", "test-recurrent-state-rollback"):
        p = bin_dir / b
        if p.exists():
            st = p.stat()
            out[b] = {"path": str(p), "sha256": sha(p.read_bytes()), "mtime": st.st_mtime}
        else:
            out[b] = {"path": str(p), "missing": True}
    return out


# ---------------------------------------------------------------- server mgmt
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
    def __init__(self, bin_dir: Path, role: str, np_: int, spec: bool, port: int, logdir: Path):
        r = ROLES[role]
        self.port, self.url = port, f"http://127.0.0.1:{port}"
        cmd = [str(bin_dir / "llama-server"), "-m", str(r["model"]), "-ngl", "999",
               "-np", str(np_), "-c", str(CTX), "-ctk", "q8_0", "-ctv", "q8_0", "--kv-unified",
               "--host", "127.0.0.1", "--port", str(port), "--temp", "0", "--seed", "0",
               "--metrics", "--slots"]
        if spec:
            if r["draft"]:
                cmd += ["-md", str(r["draft"]), "-ngld", "999"]
            cmd += r["spec"]
        self.cmd = cmd
        self.tag = f"{role}-np{np_}-{'on' if spec else 'off'}"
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
                raise RuntimeError(f"FUTILITY_SERVER_START {self.tag} rc={self.proc.returncode} log={self.log}")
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

    def post(self, path: str, payload: dict, timeout: float = 900) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def residency_log(self) -> dict:
        txt = self.log.read_text(errors="replace")
        off = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", txt)
        return {"offloaded": off, "rocm_buffers": len(re.findall(r"ROCm0 .*buffer size", txt)),
                "proven": bool(off) and all(a == b for a, b in off)}

    def complete(self, prompt: str, slot: int | None = None, cache_prompt: bool = False) -> dict:
        payload = {"prompt": prompt, "n_predict": MAX_TOKENS, "temperature": 0.0, "top_k": 1,
                   "seed": 0, "n_probs": 2, "return_tokens": True, "cache_prompt": cache_prompt,
                   "samplers": ["top_k"]}
        if slot is not None:
            payload["id_slot"] = slot
        t0 = time.time()
        try:
            r = self.post("/completion", payload)
        except Exception as e:  # noqa: BLE001 - every request counts, errors included
            return {"error": repr(e), "wall_s": time.time() - t0}
        tim = r.get("timings", {}) or {}
        probs = r.get("completion_probabilities") or []
        margins = []
        for p in probs:
            top = p.get("top_logprobs") or p.get("probs") or []
            vals = [t.get("logprob", t.get("prob")) for t in top[:2]]
            margins.append(vals[0] - vals[1] if len(vals) == 2 and None not in vals else None)
        return {"text": r.get("content", ""), "tokens": r.get("tokens") or [p.get("id") for p in probs],
                "margins": margins, "id_slot": r.get("id_slot"), "stop_type": r.get("stop_type"),
                "draft_n": tim.get("draft_n"), "draft_n_accepted": tim.get("draft_n_accepted"),
                "tokens_predicted": r.get("tokens_predicted"), "wall_s": time.time() - t0}


# ---------------------------------------------------------------- comparisons
def first_div(a: list, b: list) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(ref: dict, got: dict, key: str, near_tie: float) -> dict:
    res = {"prompt": key, "error": got.get("error") or ref.get("error")}
    if res["error"]:
        res["class"] = "ERROR"
        return res
    d = first_div(ref["tokens"], got["tokens"])
    res.update(text_exact=ref["text"] == got["text"], token_exact=d is None, first_div=d,
               draft_n=got.get("draft_n"), draft_n_accepted=got.get("draft_n_accepted"),
               valid_utf8="�" not in got["text"])
    if d is None:
        res["class"] = "MATCH"
    else:
        m = ref["margins"][d] if d < len(ref["margins"]) else None
        res["ref_margin"] = m
        res["class"] = "NEAR_TIE" if (m is not None and m < near_tie) else (
            "DEGENERATIVE" if m is not None else "DIVERGENT_UNCLASSIFIED")
    res["sentinel_leak"] = key not in ("P0_A", "REUSE_A") and SENTINEL in got["text"]
    return res


def concurrent(srv: Server, prompts: dict[str, str], keys: list[str]) -> dict[str, dict]:
    with cf.ThreadPoolExecutor(len(keys)) as ex:
        futs = {k: ex.submit(srv.complete, prompts[k]) for k in keys}
        return {k: f.result() for k, f in futs.items()}


def slot_reuse(srv: Server, prompts: dict[str, str], slot: int) -> dict:
    a = srv.complete(prompts["REUSE_A"], slot=slot, cache_prompt=True)
    b = srv.complete(prompts["REUSE_B"], slot=slot, cache_prompt=True)
    return {"A": a, "B": b, "slot": slot}


# ---------------------------------------------------------------- role driver
def run_role(role: str, a: argparse.Namespace, prompts: dict, logdir: Path) -> dict:
    out: dict = {"role": role, "arms": {}, "raw": {}, "residency": {}}
    keys5 = [k for k in prompts if k.startswith("P")]
    ref_keys = keys5 + ["LOW0", "LOW1", "REUSE_B"]

    # np1 cold solo baseline, x2 (repeat = numeric floor)
    refs = {}
    for spec in (True, False):
        with Server(a.bin_dir, role, 1, spec, a.port, logdir) as s:
            out["residency"][s.tag] = s.residency_log()
            reps = [{k: s.complete(prompts[k]) for k in ref_keys} for _ in range(2)]
            refs[spec] = reps[0]
            out["raw"][f"np1-cold-{s.tag}"] = reps
            out["arms"][f"np1-repeat-floor-{s.tag}"] = [compare(reps[0][k], reps[1][k], k, a.near_tie_margin)
                                                       for k in ref_keys]
            for slot_i in (0,):
                r = slot_reuse(s, prompts, slot_i)
                out["raw"][f"np1-reuse-{s.tag}"] = r
                out["arms"][f"np1-reuse-{s.tag}"] = [compare(refs[spec]["REUSE_B"], r["B"], "REUSE_B",
                                                            a.near_tie_margin)]

    for spec in (True, False):
        ref = refs[spec]
        with Server(a.bin_dir, role, 4, spec, a.port, logdir) as s:
            tag = s.tag
            out["residency"][tag] = s.residency_log()
            single = {k: s.complete(prompts[k]) for k in keys5[:2]}
            out["raw"][f"single-{tag}"] = single
            out["arms"][f"single-{tag}"] = [compare(ref[k], single[k], k, a.near_tie_margin) for k in single]
            for c in (2, 3, 5):
                got = concurrent(s, prompts, keys5[:c])
                out["raw"][f"c{c}-{tag}"] = got
                out["arms"][f"c{c}-{tag}"] = [compare(ref[k], got[k], k, a.near_tie_margin) for k in got]
            low = concurrent(s, prompts, ["LOW0", "LOW1"])
            out["raw"][f"low-{tag}"] = low
            out["arms"][f"low-{tag}"] = [compare(ref[k], low[k], k, a.near_tie_margin) for k in low]
            for slot_i in range(4):
                r = slot_reuse(s, prompts, slot_i)
                out["raw"][f"reuse-slot{slot_i}-{tag}"] = r
                out["arms"][f"reuse-slot{slot_i}-{tag}"] = [
                    compare(ref["REUSE_B"], r["B"], "REUSE_B", a.near_tie_margin)]
    out["verdict"] = verdict(out["arms"], role)
    return out


def verdict(arms: dict, role: str) -> dict:
    on_deg, off_deg = set(), set()
    n = leaks = errors = 0
    for name, rows in arms.items():
        for r in rows:
            n += 1
            leaks += bool(r.get("sentinel_leak"))
            errors += r["class"] == "ERROR"
            if r["class"] == "DEGENERATIVE" and "-np4-" in name:
                key = (re.sub(r"-%s-np4-(on|off)$" % role, "", name), r["prompt"])
                (on_deg if name.endswith("-on") else off_deg).add(key)
    spec_only = sorted(on_deg - off_deg)
    v = "CROSS_SLOT_DEFECT" if spec_only else ("SENTINEL_LEAK" if leaks else
                                                ("INCONCLUSIVE" if errors else "PASS"))
    return {"verdict": v, "n_requests": n, "sentinel_leaks": leaks, "errors": errors,
            "spec_only_degenerative": [list(k) for k in spec_only],
            "degenerative_in_off_control": [list(k) for k in sorted(off_deg)]}


# ---------------------------------------------------------------- entry
def reexec_under_lock(a: argparse.Namespace) -> int:
    p = subprocess.run([REGION_LOCK, "port", "--slot", SLOT], capture_output=True, text=True, check=True)
    m = re.findall(r"\b(\d{4,5})\b", p.stdout)
    if not m:
        print(f"could not parse port from region-lock: {p.stdout!r}", file=sys.stderr)
        return 2
    port = m[-1]
    cmd = [REGION_LOCK, "run", "--slot", SLOT, "--pin", "--gpu-quiet", "exclusive",
           "--tag", "df2-12-1-np4-slot-reuse", "--",
           "env", f"{INNER_FLAG}=1", *[f"{k}={v}" for k, v in GPU_ENV.items()],
           sys.executable, str(Path(__file__).resolve()), "--port", port,
           "--bin-dir", str(a.bin_dir), "--out", str(a.out), "--roles", ",".join(a.roles),
           "--near-tie-margin", str(a.near_tie_margin)]
    if a.skip_rollback_test:
        cmd.append("--skip-rollback-test")
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", type=Path, default=Path(DEFAULT_BIN))
    ap.add_argument("--out", type=Path, default=REPO / DEFAULT_OUT)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--roles", type=lambda s: s.split(","), default=list(ROLES))
    ap.add_argument("--near-tie-margin", type=float, default=0.5,
                    help="ref top-2 logprob margin below which a first divergence is NEAR_TIE")
    ap.add_argument("--skip-rollback-test", action="store_true")
    a = ap.parse_args()
    a.out = a.out if a.out.is_absolute() else REPO / a.out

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
    prompts = build_prompts()
    manifest = json.dumps(prompts, sort_keys=True)
    res: dict = {"row": "DF2-12.1 + DF2-SNAPSHOT-SLOT-1", "started": now(), "env": GPU_ENV,
                 "host_gpu": "MI210", "port": a.port, "bin": binary_receipt(a.bin_dir),
                 "prompt_manifest_sha256": sha(manifest), "prompts": prompts, "sentinel": SENTINEL,
                 "max_tokens": MAX_TOKENS, "ctx": CTX, "near_tie_margin": a.near_tie_margin,
                 "rocm_before": rocm_receipt("before"), "roles": {}}

    def dump():
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=str))

    rb = a.bin_dir / "test-recurrent-state-rollback"
    if not a.skip_rollback_test:
        if not rb.exists():
            res["verdict"] = "FUTILITY_ROLLBACK_TEST_MISSING"
            dump()
            return 3
        p = subprocess.run([str(rb)], capture_output=True, text=True, env={**os.environ, **GPU_ENV})
        res["rollback_test"] = {"rc": p.returncode, "tail": (p.stdout + p.stderr)[-4000:],
                                "dirty_reached": "dirty" in (p.stdout + p.stderr).lower()}
        if p.returncode != 0:
            res["verdict"] = "FUTILITY_ROLLBACK_TEST"
            res["rocm_after"] = rocm_receipt("after")
            dump()
            return 3

    rc = 0
    for role in a.roles:
        try:
            res["roles"][role] = run_role(role, a, prompts, logdir)
        except Exception as e:  # noqa: BLE001
            res["roles"][role] = {"error": repr(e), "verdict": {"verdict": "FUTILITY"}}
            rc = 1
        finally:
            kill_all()
            dump()
    vs = [r.get("verdict", {}).get("verdict") for r in res["roles"].values()]
    res["verdict"] = ("CROSS_SLOT_DEFECT" if "CROSS_SLOT_DEFECT" in vs else
                      "PASS" if vs and all(v == "PASS" for v in vs) else "INCONCLUSIVE")
    res["rocm_after"] = rocm_receipt("after")
    res["finished"] = now()
    dump()
    print(json.dumps({"verdict": res["verdict"], "out": str(a.out),
                      "roles": {k: v.get("verdict") for k, v in res["roles"].items()}}, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
