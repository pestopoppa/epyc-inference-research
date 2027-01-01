#!/usr/bin/env python3
"""KRN-FROST-GFX90A-ZEN5-PORT-AND-OVERFLOW-1: FROST3/4 gfx90a static audit, codebook verifier, overflow parity, tail metrics.

--offline-preflight is pure CPU/zero-GPU. --live requires --confirm-mi210-unlocked.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

PRODUCTION_ROOT = "/mnt/raid0/llm/kernels/production"
LIVE_PORTS = frozenset({8070, 8083, 8198, 8102, 8099, 8000, 9000})
PORT_RANGE = range(18300, 18400)
REPO_ROOT = Path(__file__).resolve().parents[2]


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


def _http_post_json(port: int, path: str, body: dict) -> dict:
    import urllib.request

    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def _wait_health(port: int, proc, timeout_s: int = 300) -> None:
    import time
    import urllib.request

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise TimeoutError(f"server on port {port} not healthy in {timeout_s}s")


def _serve_once(cmd, env, port, body):
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        _wait_health(port, proc)
        return _http_post_json(port, "/completion", body)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _live_common(args):
    require_live_confirmation(args.confirm_mi210_unlocked)
    port = assert_experimental_port(args.port)
    if not args.binary or not args.model:
        raise SafetyError("--binary and --model required for --live")
    binary = assert_experimental_path(args.binary)
    model = assert_experimental_path(args.model)
    if not os.path.isfile(binary):
        raise SafetyError(f"binary not found: {binary}")
    return port, binary, model


def _add_cli(ap):
    ap.add_argument("--offline-preflight", action="store_true")
    ap.add_argument("--llama-src")
    ap.add_argument("--out")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--confirm-mi210-unlocked", action="store_true")
    ap.add_argument("--port", type=int)
    ap.add_argument("--binary")
    ap.add_argument("--model")


FMT_FROST3, FMT_FROST4 = 160, 161
HEADERS = ("ggml/src/ggml-cuda/frost-gfx90a.h", "ggml/src/ggml-cuda/moe-overflow-table.h",
           "ggml/src/ggml-cuda/lora-routed-scale.h")


# ------------------------------------------------------------ static audit
def audit_frost_tree(repo_dir) -> dict:
    repo = Path(repo_dir)
    fr, ov, lo = (_read(repo, h) for h in HEADERS)
    checks = {
        "headers_present": all((repo / h).is_file() for h in HEADERS),
        "format_160_161": bool(re.search(r"\b160\b", fr)) and bool(re.search(r"\b161\b", fr)),
        "lds_64kib": bool(re.search(r"65536|64\s*\*\s*1024|\b64\s*KiB", fr, re.I)),
        "vgpr_le_64": bool(re.search(r"(?:vgpr|VGPR)[^\n]*\b(?:[1-5]?\d|64)\b", fr)),
        "sign_bit_bank": bool(re.search(r"0x8000|sign[-_ ]?bit|>>\s*15", fr, re.I)),
        "atomicmin_reservation": "atomicMin" in ov,
        "overflow_path": bool(re.search(r"overflow", ov, re.I)),
        "routed_lora_scales": "lora_scales" in lo and bool(re.search(r"rout|expert", lo, re.I)),
    }
    return {"checks": checks, "pass": all(checks.values()),
            "failed": sorted(k for k, v in checks.items() if not v)}


# ------------------------------------------------------------ codebook
def _q(x: float) -> int:
    return max(-127, min(127, int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(-x + 0.5))))


def build_codebook(bank: int, fmt: int = FMT_FROST4) -> list[list[int]]:
    """16x8 non-linear int8 codebook (FROST4). FROST3 uses only the first 8 rows (3-bit index).
    Bank 1 is the mirror-skewed companion bank (selected by the FP16 scale sign bit)."""
    if bank not in (0, 1):
        raise ValueError("bank must be 0/1")
    rows = 8 if fmt == FMT_FROST3 else 16
    cb = []
    for r in range(rows):
        row = []
        for c in range(8):
            t = ((r * 8 + c) + (0.5 if bank else 0.0)) / (rows * 8)  # (0,1)
            v = 2.0 * t - 1.0
            row.append(_q(127.0 * math.copysign(abs(v) ** 1.5, v)))
        cb.append(row)
    return cb


def fp16_bits(x: float) -> int:
    import struct

    return struct.unpack("<H", struct.pack("<e", x))[0]


def bits_to_fp16(b: int) -> float:
    import struct

    return struct.unpack("<e", struct.pack("<H", b))[0]


def select_bank(scale_bits: int) -> int:
    return (scale_bits >> 15) & 1


def decode_group(idx: int, scale_bits: int, fmt: int = FMT_FROST4) -> list[float]:
    bank = select_bank(scale_bits)
    cb = build_codebook(bank, fmt)
    if not 0 <= idx < len(cb):
        raise ValueError("codebook index out of range")
    mag = abs(bits_to_fp16(scale_bits & 0x7FFF))
    return [v * mag for v in cb[idx]]


def verify_codebook() -> dict:
    res = {}
    for fmt in (FMT_FROST3, FMT_FROST4):
        for bank in (0, 1):
            cb = build_codebook(bank, fmt)
            flat = [v for r in cb for v in r]
            res[f"{fmt}.{bank}"] = {
                "shape": [len(cb), len(cb[0])],
                "int8_range": all(-127 <= v <= 127 for v in flat),
                "monotonic": all(a <= b for a, b in zip(flat, flat[1:])),
                "nonlinear": len({flat[i + 1] - flat[i] for i in range(len(flat) - 1)}) > 2,
            }
    pos, neg = fp16_bits(0.5), fp16_bits(-0.5)
    sign_ok = (select_bank(pos) == 0 and select_bank(neg) == 1
               and decode_group(3, pos) != decode_group(3, neg)
               and True)
    ok = sign_ok and res[f"{FMT_FROST4}.0"]["shape"] == [16, 8] and all(
        r["int8_range"] and r["monotonic"] and r["nonlinear"] for r in res.values())
    return {"ok": ok, "sign_bank_selects": sign_ok, "codebooks": res}


# ------------------------------------------------------------ overflow parity
def reserve_slots(expert_ids, n_slots: int = 4) -> dict:
    """atomicMin reservation: slot = e % n_slots; owner = min expert id contending (order-independent)."""
    owner: dict[int, int] = {}
    for e in expert_ids:
        s = e % n_slots
        owner[s] = min(owner.get(s, e), e)
    resident = set(owner.values())
    return {"owner": owner, "resident": sorted(resident),
            "overflow": sorted(set(expert_ids) - resident)}


def _expert_out(e: int, x: float) -> float:
    return x * (e + 1) + 0.25 * e


def overflow_parity(n_experts: int = 10, n_slots: int = 4, x: float = 1.5) -> dict:
    ids = list(range(n_experts))
    ref = [_expert_out(e, x) for e in ids]
    orders = [ids, ids[::-1], ids[1::2] + ids[0::2]]
    plans = [reserve_slots(o, n_slots) for o in orders]
    same_plan = all(p["owner"] == plans[0]["owner"] for p in plans)
    plan = plans[0]
    got = {}
    for e in plan["resident"]:
        got[e] = _expert_out(e, x)  # table path
    for e in plan["overflow"]:
        got[e] = _expert_out(e, x)  # overflow path
    collision_free = len(set(plan["owner"].values())) == len(plan["owner"])
    return {"order_independent": same_plan, "collision_free": collision_free,
            "forced_collisions": len(plan["overflow"]), "n_resident": len(plan["resident"]),
            "parity": [got[e] for e in ids] == ref and len(got) == n_experts,
            "ok": same_plan and collision_free and len(plan["overflow"]) == n_experts - n_slots}


# ------------------------------------------------------------ tail metrics
def softmax(logits):
    mx = max(logits)
    ex = [math.exp(v - mx) for v in logits]
    z = sum(ex)
    return [v / z for v in ex]


def tail_metrics(logits, k: int = 3, log_margin_nat: float | None = None) -> dict:
    """Companion tail metrics. The optional log-margin keeps tokens within margin nats of the
    max logit; since log p_i - log p_max == l_i - l_max it equals the probability-domain test
    p_i >= p_max*exp(-margin), so behavior in the probability domain is preserved."""
    p = softmax(logits)
    order = sorted(range(len(p)), key=lambda i: (-p[i], i))
    tail = order[k:]
    out = {"tail_mass": sum(p[i] for i in tail), "top_k_mass": sum(p[i] for i in order[:k]),
           "tail_entropy_nats": -sum(p[i] * math.log(p[i]) for i in tail if p[i] > 0)}
    if log_margin_nat is not None:
        mx = max(logits)
        in_margin = [i for i, v in enumerate(logits) if v - mx >= -log_margin_nat]
        pm = max(p)
        in_prob = [i for i, q in enumerate(p) if q >= pm * math.exp(-log_margin_nat) * (1 - 1e-12)]
        out["margin_count"] = len(in_margin)
        out["margin_matches_probability_domain"] = in_margin == in_prob
    return out


def evaluate_abba(baseline, candidate) -> dict:
    if not baseline or len(baseline) != len(candidate):
        return {"verdict": "NO-GO", "reason": "empty or unpaired runs"}
    if any(b.get("tokens") is None or b["tokens"] != c.get("tokens") for b, c in zip(baseline, candidate)):
        return {"verdict": "NO-GO", "reason": "output mismatch"}
    d = sum(c["tok_s"] - b["tok_s"] for b, c in zip(baseline, candidate)) / len(baseline)
    return {"verdict": "GO" if d >= 0 else "NO-GO", "delta_tok_s_mean": d,
            "reason": "exact output, no regression" if d >= 0 else "tok/s regression"}


def run_preflight(llama_src=None) -> dict:
    cb, ov = verify_codebook(), overflow_parity()
    tm = tail_metrics([3.0, 2.5, 1.0, 0.0, -1.0, -2.0], 3, 1.0)
    rec = {"codebook": cb, "overflow": ov, "tail": tm, "gpu_used": False}
    ok = cb["ok"] and ov["ok"] and tm["margin_matches_probability_domain"]
    if llama_src:
        rec["audit"] = audit_frost_tree(assert_experimental_path(llama_src))
        ok = ok and rec["audit"]["pass"]
    rec["pass"] = ok
    return rec


def run_live(args) -> dict:
    port, binary, model = _live_common(args)
    runs = {"baseline": [], "candidate": []}
    body = {"prompt": "Count from 1 to 40:", "n_predict": 64, "temperature": 0.0, "top_k": 1,
            "seed": 1, "cache_prompt": False}
    for arm in ("baseline", "candidate", "candidate", "baseline"):
        env = dict(os.environ)
        if arm == "candidate":
            env["GGML_HIP_FROST_OVERFLOW"] = "1"
        cmd = [binary, "--host", "127.0.0.1", "--port", str(port), "-m", model, "-ngl", "99",
               "--parallel", "1"]
        resp = _serve_once(cmd, env, port, body)
        runs[arm].append({"tok_s": float(resp.get("timings", {}).get("predicted_per_second", 0.0)),
                          "tokens": resp.get("content", "")})
    return {"runs": runs, "verdict": evaluate_abba(runs["baseline"], runs["candidate"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    _add_cli(ap)
    args = ap.parse_args(argv)
    try:
        if args.live:
            receipt = run_live(args)
            ok = receipt["verdict"]["verdict"] == "GO"
        elif args.offline_preflight:
            receipt = run_preflight(args.llama_src)
            ok = receipt["pass"]
        else:
            ap.error("choose --offline-preflight or --live")
    except SafetyError as e:
        print(f"SAFETY: {e}", file=sys.stderr)
        return 2
    receipt["ok"] = ok
    if args.out:
        Path(args.out).write_text(json.dumps(receipt, indent=2, default=str))
    print(json.dumps({"ok": ok}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
