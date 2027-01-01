#!/usr/bin/env python3
"""KV-SPACED-CHECKPOINTS-HYBRID-PRUNE-1: offline audit + #36351 3-phase simulator + staged MI210 harness.

--offline-preflight is pure CPU/zero-GPU. --live requires --confirm-mi210-unlocked.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

PRODUCTION_ROOT = "/mnt/raid0/llm/kernels/production"
LIVE_PORTS = frozenset({8070, 8083, 8198, 8102, 8099, 8000, 9000})
PORT_RANGE = range(18300, 18400)


class SafetyError(RuntimeError):
    pass


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def _production_roots() -> list[str]:
    roots = [PRODUCTION_ROOT, os.path.realpath(PRODUCTION_ROOT)]
    try:
        for ent in os.scandir(PRODUCTION_ROOT):
            roots.append(os.path.realpath(ent.path))
    except OSError:
        pass
    return sorted(set(roots))


def assert_experimental_path(path) -> str:
    raw = os.fspath(path)
    lex = os.path.abspath(raw)
    real = os.path.realpath(raw)
    for cand in (lex, real):
        for root in _production_roots():
            if _under(cand, root):
                raise SafetyError(f"refusing production path: {raw} -> {cand}")
    return real


def assert_experimental_port(port) -> int:
    p = int(port)
    if p in LIVE_PORTS:
        raise SafetyError(f"refusing live port {p}")
    if p not in PORT_RANGE:
        raise SafetyError(f"port {p} outside 18300..18399")
    return p


def require_live_confirmation(confirm: bool) -> None:
    if not confirm:
        raise SafetyError("--live requires --confirm-mi210-unlocked")


def _read(repo: Path, rel: str) -> str:
    try:
        return (repo / rel).read_text(errors="replace")
    except OSError:
        return ""


def _all(repo: Path, rels) -> str:
    return "\n".join(_read(repo, r) for r in rels)


def _run(cmd, env=None, timeout=3600) -> tuple[int, str]:
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def _finish(ap, args, receipt, ok) -> int:
    receipt["ok"] = ok
    if args.out:
        Path(args.out).write_text(json.dumps(receipt, indent=2, default=str))
    print(json.dumps({"ok": ok}))
    return 0 if ok else 1

SRV = "tools/server/"
REUSE_TARGET = 0.75


# ---------------------------------------------------------------- audit
def audit_spaced_checkpoints_tree(repo_dir) -> dict:
    repo = Path(repo_dir)
    files = ["checkpoint-policy.h", "server-ckpt-policy.h", "server-slot-sched.h", "server-context.cpp"]
    txt = _all(repo, [SRV + f for f in files])
    checks = {
        "forward_walk_selector": bool(re.search(r"server_checkpoint_select|retained[_-]?anchor", txt)),
        "forward_walk_loop": bool(re.search(
            r"forward[_ -]?walk|retain\w*\s*(?:spacing|anchor)|select_spaced|gap\s*>=\s*min_step", txt, re.I)),
        "spacing_param": bool(re.search(r"(?:ckpt|checkpoint)\w*_?(?:spacing|interval|stride)", txt, re.I)),
        "policy_header_present": any((repo / SRV / f).is_file() for f in files[:3]),
    }
    return {"checks": checks, "pass": all(checks.values()),
            "failed": sorted(k for k, v in checks.items() if not v)}


# ---------------------------------------------------------------- #36351 simulator
def _common_prefix(lin_a: str, lin_b: str, fork: int) -> int | None:
    """Shared prefix length between lineages; None = identical lineage (unbounded)."""
    return None if lin_a == lin_b else fork


def _spaced_evict(ck: list[tuple[str, int]]) -> tuple[str, int]:
    tips = {}
    for lin, pos in ck:
        tips[lin] = max(tips.get(lin, 0), pos)
    best, best_gap = None, None
    for lin, pos in ck:
        if pos == tips[lin]:
            continue
        ps = sorted(p for label, p in ck if label == lin)
        i = ps.index(pos)
        gap = ps[i + 1] - (ps[i - 1] if i else 0)
        if best_gap is None or (gap, pos) < (best_gap, best[1]):
            best, best_gap = (lin, pos), gap
    return best if best else min(ck, key=lambda c: c[1])


def simulate_branching(policy: str, cap: int = 16, interval: int = 500, primary_len: int = 8000,
                       fork: int = 1000, branch_len: int = 8000, tail: int = 200) -> dict:
    """Phase1 primary -> Phase2 deep side branch from `fork` -> Phase3 back to primary (+tail)."""
    assert policy in ("naive", "spaced")
    ck: list[tuple[str, int]] = []
    evictions_per_insert: list[int] = []

    def insert(lin, pos):
        ck.append((lin, pos))
        n = 0
        while len(ck) > cap:
            ck.remove(ck[0] if policy == "naive" else _spaced_evict(ck))
            n += 1
        evictions_per_insert.append(n)

    def restore(lin, want_len):
        best = 0
        for c_lin, pos in ck:
            shared = _common_prefix(c_lin, lin, fork)
            lim = want_len if shared is None else min(shared, want_len)
            if pos <= lim:
                best = max(best, pos)
        if policy == "naive":  # restore erases newer checkpoints (hybrid-prune behaviour)
            dropped = [c for c in ck if c[1] > best]
            for c in dropped:
                ck.remove(c)
            evictions_per_insert.append(len(dropped))
        return best

    for pos in range(interval, primary_len + 1, interval):
        insert("P", pos)
    restore("B", fork + 1)
    for pos in range(((fork // interval) + 1) * interval, branch_len + 1, interval):
        insert("B", pos)
    want = primary_len + tail
    reused = restore("P", want)
    reuse = reused / want
    chain = sum(1 for n in evictions_per_insert if n > 1)
    return {"policy": policy, "reused_tokens": reused, "prompt_tokens": want, "reuse_ratio": reuse,
            "chain_reaction_events": chain, "retained": sorted(ck),
            "pass": reuse >= REUSE_TARGET and chain == 0}


# ---------------------------------------------------------------- live
def evaluate_reuse(phase3: dict, reference_text: str, cached_text: str) -> dict:
    cache_n = int(phase3.get("cache_n", 0))
    prompt_n = int(phase3.get("prompt_n", 0))
    total = cache_n + prompt_n
    reuse = cache_n / total if total else 0.0
    exact = reference_text == cached_text and bool(cached_text)
    return {"reuse_ratio": reuse, "exact_greedy": exact,
            "verdict": "GO" if reuse >= REUSE_TARGET and exact else "NO-GO"}


def _post(port, body):
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


def _wait_health(port, proc, timeout_s=300):
    import time
    import urllib.request
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise TimeoutError("llama-server not healthy")


def _text(unit: str, n: int) -> str:
    return (unit + " ") * n


def run_live(args) -> dict:
    require_live_confirmation(args.confirm_mi210_unlocked)
    port = assert_experimental_port(args.port)
    if not args.binary or not args.model:
        raise SafetyError("--binary and --model required for --live")
    binary = assert_experimental_path(args.binary)
    model = assert_experimental_path(args.model)
    if not os.path.isfile(binary):
        raise SafetyError(f"binary not found: {binary}")
    primary = _text("alpha beta gamma delta record 42.", 400)
    branch = primary[:1000] + _text("side quest epsilon zeta 77.", 400)
    turn = primary + "\nQ: state the record number.\nA:"
    cmd = [binary, "--host", "127.0.0.1", "--port", str(port), "-m", model, "-ngl", "99",
           "-c", "32768", "--parallel", "1", "--ctx-checkpoints", "16"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        _wait_health(port, proc)
        base = {"temperature": 0.0, "top_k": 1, "seed": 1, "n_predict": 32}
        _post(port, dict(base, prompt=primary, cache_prompt=True))   # phase 1
        _post(port, dict(base, prompt=branch, cache_prompt=True))    # phase 2
        p3 = _post(port, dict(base, prompt=turn, cache_prompt=True))  # phase 3
        ref = _post(port, dict(base, prompt=turn, cache_prompt=False))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    t = p3.get("timings", {})
    ev = evaluate_reuse({"cache_n": t.get("cache_n", 0), "prompt_n": t.get("prompt_n", 0)},
                        ref.get("content", ""), p3.get("content", ""))
    return {"timings": t, "eval": ev, "verdict": ev["verdict"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline-preflight", action="store_true")
    ap.add_argument("--llama-src")
    ap.add_argument("--out")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--confirm-mi210-unlocked", action="store_true")
    ap.add_argument("--port", type=int)
    ap.add_argument("--binary")
    ap.add_argument("--model")
    args = ap.parse_args(argv)
    try:
        if args.live:
            receipt = run_live(args)
            ok = receipt["verdict"] == "GO"
        elif args.offline_preflight:
            if not args.llama_src:
                ap.error("--llama-src required")
            audit = audit_spaced_checkpoints_tree(assert_experimental_path(args.llama_src))
            sp, nv = simulate_branching("spaced"), simulate_branching("naive")
            receipt = {"audit": audit, "sim_spaced": sp, "sim_naive": nv, "gpu_used": False}
            ok = audit["pass"] and sp["pass"] and not nv["pass"]
        else:
            ap.error("choose --offline-preflight or --live")
    except SafetyError as e:
        print(f"SAFETY: {e}", file=sys.stderr)
        return 2
    return _finish(ap, args, receipt, ok)


if __name__ == "__main__":
    sys.exit(main())
