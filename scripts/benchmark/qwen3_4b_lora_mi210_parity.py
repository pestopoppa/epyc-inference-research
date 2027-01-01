#!/usr/bin/env python3
"""Qwen3-4B GGUF v3 LoRA zero-GPU preflight + post-unlock MI210 parity harness.

--preflight : pure-stdlib, zero GPU. Parses GGUF, validates LoRA vs base, SHA-256, security gate.
--live      : requires --confirm-mi210-unlocked; llama-server on an experimental port only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE = "/mnt/raid0/llm/models/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q8_0.gguf"
LORAS = [
    "/mnt/raid0/llm/artifacts/stablereinforce_tam_vs_sdpo_v1/sdpo_lam1.gguf",
    "/mnt/raid0/llm/artifacts/autoclimb_sdpo_rubric_rl_v1/autoclimb_sdpo_lora.gguf",
    "/mnt/raid0/llm/artifacts/learner1_memory_writer_v1/learner1_memory_writer.gguf",
]
BIFOCAL = "/mnt/raid0/llm/artifacts/bifocal_anchor_residual_df2_v1/bifocal_drafter.gguf"
GATE_PY = "/mnt/raid0/llm/dsenv/bin/python"
GATE = "/mnt/raid0/llm/views/epyc-root-main/scripts/utils/gguf_security_gate.py"
PROD_KERNELS = "/mnt/raid0/llm/kernels/production"
LIVE_PORTS = {8070, 8083, 8198, 8102, 8099, 8000, 9000}
EXP_PORTS = range(18300, 18400)
EXPECTED_PAIRS = 144

_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class GuardError(RuntimeError):
    pass


# ---------------------------------------------------------------- GGUF parser
def _rd(f, fmt):
    fmt = "<" + fmt
    data = f.read(struct.calcsize(fmt))
    if len(data) != struct.calcsize(fmt):
        raise ValueError("truncated GGUF")
    return struct.unpack(fmt, data)


def _str(f):
    (n,) = _rd(f, "Q")
    b = f.read(n)
    if len(b) != n:
        raise ValueError("truncated GGUF string")
    return b.decode("utf-8", "replace")


def _val(f, t):
    if t in _SCALAR:
        return _rd(f, _SCALAR[t])[0]
    if t == 8:
        return _str(f)
    if t == 9:
        (et,) = _rd(f, "I")
        (n,) = _rd(f, "Q")
        return [_val(f, et) for _ in range(n)]
    raise ValueError(f"unknown GGUF value type {t}")


def parse_gguf(path) -> dict:
    with open(path, "rb") as f:
        magic = f.read(4)
        info = {"path": str(path), "magic_ok": magic == b"GGUF", "version": None, "kv": {}, "tensors": {}}
        if not info["magic_ok"]:
            return info
        (info["version"],) = _rd(f, "I")
        if info["version"] != 3:
            return info
        nt, nk = _rd(f, "QQ")
        for _ in range(nk):
            k = _str(f)
            (t,) = _rd(f, "I")
            info["kv"][k] = _val(f, t)
        for _ in range(nt):
            name = _str(f)
            (nd,) = _rd(f, "I")
            dims = _rd(f, "Q" * nd)
            ty, off = _rd(f, "IQ")
            info["tensors"][name] = {"dims": list(dims), "ggml_type": ty, "offset": off}
        info["n_tensors"] = nt
    return info


# ------------------------------------------------------------------ validator
def validate_lora_against_base(base_info: dict, lora_info: dict, expected_pairs: int = EXPECTED_PAIRS) -> dict:
    errs: list[str] = []
    if not lora_info.get("magic_ok") or lora_info.get("version") != 3:
        errs.append("lora: bad GGUF magic/version (need v3)")
    if not base_info.get("magic_ok") or base_info.get("version") != 3:
        errs.append("base: bad GGUF magic/version (need v3)")
    kv = lora_info.get("kv", {})
    if kv.get("general.architecture") != "qwen3":
        errs.append(f"architecture={kv.get('general.architecture')!r} != 'qwen3'")
    if kv.get("adapter.type") != "lora":
        errs.append(f"adapter.type={kv.get('adapter.type')!r} != 'lora'")
    alpha = kv.get("adapter.lora.alpha")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or alpha <= 0:
        errs.append(f"adapter.lora.alpha={alpha!r} not > 0")
    lt, bt = lora_info.get("tensors", {}), base_info.get("tensors", {})
    a_names = {n[: -len(".lora_a")] for n in lt if n.endswith(".lora_a")}
    b_names = {n[: -len(".lora_b")] for n in lt if n.endswith(".lora_b")}
    orphans = sorted(n for n in lt if not (n.endswith(".lora_a") or n.endswith(".lora_b")))
    orphans += sorted(x + ".lora_a" for x in a_names - b_names) + sorted(x + ".lora_b" for x in b_names - a_names)
    pairs = sorted(a_names & b_names)
    ranks = set()
    for p in pairs:
        base = bt.get(p)
        if base is None:
            orphans.append(p + " (no base tensor)")
            continue
        a, b = lt[p + ".lora_a"]["dims"], lt[p + ".lora_b"]["dims"]
        if len(a) < 2 or len(b) < 2 or len(base["dims"]) < 2:
            errs.append(f"{p}: need 2-D tensors")
            continue
        if a[0] != base["dims"][0]:
            errs.append(f"{p}: lora_a.dims[0]={a[0]} != base.dims[0]={base['dims'][0]}")
        if b[1] != base["dims"][1]:
            errs.append(f"{p}: lora_b.dims[1]={b[1]} != base.dims[1]={base['dims'][1]}")
        if a[1] != b[0]:
            errs.append(f"{p}: rank mismatch lora_a.dims[1]={a[1]} != lora_b.dims[0]={b[0]}")
        ranks.add(a[1])
    if len(pairs) != expected_pairs or len(lt) != 2 * expected_pairs:
        errs.append(f"pairs={len(pairs)} tensors={len(lt)} expected {expected_pairs}/{2 * expected_pairs}")
    if orphans:
        errs.append(f"{len(orphans)} orphan/unmatched LoRA tensors")
    return {"ok": not errs, "errors": errs, "n_pairs": len(pairs), "n_tensors": len(lt),
            "orphans": orphans, "ranks": sorted(ranks), "alpha": alpha}


# ------------------------------------------------------- checksum + security
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_sha256sums(path, digest: str | None = None) -> dict:
    p = Path(path)
    digest = digest or sha256_file(p)
    sums = p.parent / "SHA256SUMS"
    if not sums.is_file():
        return {"sha256": digest, "sums_file": None, "match": None}
    for line in sums.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and Path(parts[1].lstrip("*")).name == p.name:
            return {"sha256": digest, "sums_file": str(sums), "match": parts[0].lower() == digest}
    return {"sha256": digest, "sums_file": str(sums), "match": None, "note": "no entry for file"}


def run_security_gate(path) -> dict:
    r = subprocess.run([GATE_PY, GATE, "scan", str(path)], capture_output=True, text=True, timeout=1800,
                       env={**os.environ, "HIP_VISIBLE_DEVICES": "-1"})
    out = (r.stdout or "") + (r.stderr or "")
    clean = r.returncode == 0 and "CLEAN" in out and "SUSPICIOUS" not in out and "MALICIOUS" not in out
    return {"rc": r.returncode, "clean": clean, "tail": out[-400:]}


# --------------------------------------------------------------------- guards
def _production_roots() -> list[str]:
    roots = [PROD_KERNELS, os.path.realpath(PROD_KERNELS)]
    try:
        for ent in os.scandir(PROD_KERNELS):
            roots.append(os.path.realpath(ent.path))
    except OSError:
        pass
    return sorted(set(roots))


def guard_path(path) -> None:
    roots = _production_roots()
    for cand in (os.path.abspath(str(path)), os.path.realpath(str(path))):
        for root in roots:
            if cand == root or cand.startswith(root.rstrip("/") + "/"):
                raise GuardError(f"refusing production kernels path: {path}")


def guard_port(port: int) -> None:
    if port in LIVE_PORTS:
        raise GuardError(f"refusing live port {port}")
    if port not in EXP_PORTS:
        raise GuardError(f"port {port} outside experimental 18300..18399")


def guard_live(confirm: bool, port: int, paths=()) -> None:
    if not confirm:
        raise GuardError("--live requires --confirm-mi210-unlocked; refusing GPU execution")
    guard_port(port)
    for p in paths:
        guard_path(p)


# ---------------------------------------------------------- live metrics eval
def evaluate_live_metrics(records: list[dict]) -> dict:
    """records: per prompt {base:{tokens,logprobs,tps}, lora:{...}, scale0:{...}}."""
    shift = 0.0
    drift = 0.0
    for r in records:
        b, lo, z = r["base"], r["lora"], r["scale0"]
        shift += sum(abs(x - y) for x, y in zip(b["logprobs"], lo["logprobs"]))
        shift += float(b["tokens"] != lo["tokens"])
        drift += sum(abs(x - y) for x, y in zip(b["logprobs"], z["logprobs"]))
        drift += float(b["tokens"] != z["tokens"])
    tb = sum(r["base"]["tps"] for r in records) / max(len(records), 1)
    tl = sum(r["lora"]["tps"] for r in records) / max(len(records), 1)
    return {"n_prompts": len(records), "ADAPTER_SHIFT": shift, "scale0_drift": drift,
            "shift_ok": shift > 0, "noninterference_ok": drift == 0.0,
            "tps_base": tb, "tps_lora": tl, "tps_ratio": (tl / tb) if tb else None,
            "ok": shift > 0 and drift == 0.0}


PROMPTS = [f"Question {i}: explain in one sentence why the number {i * 7 + 3} is interesting." for i in range(16)]


def _post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def _gen(port, prompt):
    t = time.time()
    j = _post(port, "/completion", {"prompt": prompt, "n_predict": 32, "temperature": 0, "top_k": 1,
                                    "seed": 1, "n_probs": 1, "cache_prompt": False})
    cp = j.get("completion_probabilities", [])
    lp = [float(c.get("logprob", c.get("probs", [{}])[0].get("logprob", 0.0))) for c in cp]
    return {"tokens": j.get("content", ""), "logprobs": lp, "tps": len(cp) / max(time.time() - t, 1e-9)}


def _start_and_wait(cmd: list[str], port: int) -> subprocess.Popen:
    proc = subprocess.Popen(cmd, env=dict(os.environ))
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(1)
    proc.terminate()
    raise TimeoutError(f"llama-server on port {port} did not become healthy")


def _stop_proc(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def run_live(lora: str, port: int, server: str, base: str = BASE) -> dict:
    # Step 1: pure base-only run (WITHOUT --lora) for true non-interference baseline
    base_proc = _start_and_wait(
        [server, "-m", base, "--port", str(port), "-ngl", "99", "--host", "127.0.0.1"],
        port,
    )
    try:
        base_outs = [_gen(port, p) for p in PROMPTS]
    finally:
        _stop_proc(base_proc)

    # Step 2: --lora --lora-init-without-apply comparing scale=1.0 (ADAPTER_SHIFT) and scale=0.0 (non-interference)
    lora_proc = _start_and_wait(
        [server, "-m", base, "--lora", lora, "--port", str(port), "-ngl", "99",
         "--host", "127.0.0.1", "--lora-init-without-apply"],
        port,
    )
    try:
        recs = []
        for p, base_out in zip(PROMPTS, base_outs):
            _post(port, "/lora-adapters", [{"id": 0, "scale": 1.0}])
            lora_out = _gen(port, p)
            _post(port, "/lora-adapters", [{"id": 0, "scale": 0.0}])
            scale0_out = _gen(port, p)
            recs.append({"base": base_out, "lora": lora_out, "scale0": scale0_out})
        return evaluate_live_metrics(recs)
    finally:
        _stop_proc(lora_proc)


# ------------------------------------------------------------------ preflight
def preflight(base=BASE, loras=LORAS, bifocal=BIFOCAL, security=True) -> dict:
    for p in [base, *loras, bifocal]:
        guard_path(p)
    binfo = parse_gguf(base)
    rec = {"base": {"path": base, "sha256": None, "n_tensors": binfo.get("n_tensors")}, "loras": {}, "bifocal": None}
    rec["base"]["sha256"] = check_sha256sums(base)
    for p in loras:
        info = parse_gguf(p)
        ent = {"validation": validate_lora_against_base(binfo, info), "checksum": check_sha256sums(p)}
        ent["security"] = run_security_gate(p) if security else None
        ent["ok"] = (ent["validation"]["ok"] and ent["checksum"]["match"] is not False
                     and (not security or ent["security"]["clean"]))
        rec["loras"][p] = ent
    if bifocal and Path(bifocal).is_file():
        rec["bifocal"] = {"path": bifocal, "checksum": check_sha256sums(bifocal),
                          "security": run_security_gate(bifocal) if security else None}
    rec["ok"] = all(e["ok"] for e in rec["loras"].values())
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--confirm-mi210-unlocked", action="store_true")
    ap.add_argument("--port", type=int, default=18300)
    ap.add_argument("--server", default="llama-server")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        if a.live:
            guard_live(a.confirm_mi210_unlocked, a.port, [BASE, *LORAS, a.server])
            res = {p: run_live(p, a.port, a.server) for p in LORAS}
            res["ok"] = all(v["ok"] for v in res.values())
        elif a.preflight:
            os.environ["HIP_VISIBLE_DEVICES"] = "-1"
            res = preflight()
        else:
            ap.error("need --preflight or --live")
    except GuardError as e:
        print(f"GUARD: {e}", file=sys.stderr)
        return 2
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({"ok": res["ok"]}))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
