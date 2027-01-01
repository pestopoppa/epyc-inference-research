#!/usr/bin/env python3
"""KV-LOFAR-ROPE-BANDDROP-VS-YARN-1: LoFaR far-field RoPE band-drop audit, math verifier, staged LoFaR-vs-YaRN ABBA.

--offline-preflight is pure CPU/zero-GPU. --live requires --confirm-mi210-unlocked.
"""
from __future__ import annotations

import argparse
import cmath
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


HEADERS = ("ggml/src/ggml-cuda/rope-lofar.h", "ggml/src/ggml-cuda/rope.cu")


# ------------------------------------------------------------ static audit
def audit_lofar_tree(repo_dir) -> dict:
    repo = Path(repo_dir)
    h, cu = (_read(repo, x) for x in HEADERS)
    both = h + "\n" + cu
    checks = {
        "headers_present": all((repo / x).is_file() for x in HEADERS),
        "env_knob_present": "GGML_HIP_ROPE_LOFAR" in both,
        "default_off": "GGML_HIP_ROPE_LOFAR" in both and not re.search(
            r"#\s*define\s+GGML_HIP_ROPE_LOFAR\s+(?:1|true|ON)\b", both, re.I),
        "sink_preservation": bool(re.search(r"\bn_sink|sink", both, re.I)),
        "near_window_identity": bool(re.search(r"near[_ ]?(?:window|win)|\bn_near\b", both, re.I)),
        "far_field_band_drop": bool(re.search(r"band[_ ]?drop|drop[_ ]?band|far[_ ]?(?:field|mask)|band_lo", both, re.I)),
    }
    return {"checks": checks, "pass": all(checks.values()),
            "failed": sorted(k for k, v in checks.items() if not v)}


# ------------------------------------------------------------ RoPE math
def rope_freqs(d: int = 128, base: float = 10000.0) -> list[float]:
    return [base ** (-2.0 * i / d) for i in range(d // 2)]


def yarn_freqs(d: int, base: float, orig_ctx: int, factor: float,
               beta_fast: float = 32.0, beta_slow: float = 1.0) -> list[float]:
    """Standard YaRN blend: high-frequency bands untouched, low-frequency bands divided by factor."""
    out = []
    for i, f in enumerate(rope_freqs(d, base)):
        rot = orig_ctx * f / (2 * math.pi)  # rotations over original context
        if rot >= beta_fast:
            ramp = 0.0
        elif rot <= beta_slow:
            ramp = 1.0
        else:
            ramp = (beta_fast - rot) / (beta_fast - beta_slow)
        out.append(f * (1 - ramp) + (f / factor) * ramp)
    return out


def wavelengths(freqs) -> list[float]:
    return [2 * math.pi / f for f in freqs]


def dropped_bands(freqs, drop_wavelength: float) -> list[bool]:
    """Bands whose wavelength exceeds drop_wavelength are dropped in the far field."""
    return [w > drop_wavelength for w in wavelengths(freqs)]


def band_gain(delta: int, key_pos: int, drop, n_sink: int, near_window: int) -> list[float]:
    """Per-band gain: exactly 1.0 for sink keys and near window; 0.0 on dropped bands otherwise."""
    if key_pos < n_sink or delta <= near_window:
        return [1.0] * len(drop)
    return [0.0 if d else 1.0 for d in drop]


def score(q, k, delta: int, freqs, gain=None) -> float:
    """sum_b gain_b * Re(q_b conj(k_b) e^{i delta theta_b}); q,k complex per band."""
    g = gain or [1.0] * len(freqs)
    return sum(gb * (qb * kb.conjugate() * cmath.exp(1j * delta * f)).real
               for gb, qb, kb, f in zip(g, q, k, freqs))


def _qk(n: int, seed: int = 7):
    x = seed
    def rnd():
        nonlocal x
        x = (1103515245 * x + 12345) % (1 << 31)
        return x / (1 << 30) - 1.0
    q = [complex(rnd(), rnd()) for _ in range(n)]
    k = [complex(rnd(), rnd()) for _ in range(n)]
    return q, k


def verify_lofar_math(d: int = 128, base: float = 10000.0, orig_ctx: int = 4096, n_sink: int = 4,
                      near_window: int = 512, drop_wavelength: float | None = None) -> dict:
    freqs = rope_freqs(d, base)
    dw = drop_wavelength if drop_wavelength is not None else float(orig_ctx)
    drop = dropped_bands(freqs, dw)
    q, k = _qk(d // 2)
    kept = [f for f, x in zip(freqs, drop) if not x]
    probes_sink = [(delta, kp) for delta in (10, 1000, 20000) for kp in range(n_sink)]
    probes_near = [(delta, 100) for delta in range(0, near_window + 1, 64)]
    probes_far = [(delta, 1000) for delta in (near_window + 1, 2000, 8000, 32000)]
    def drift(ps):
        return max(abs(score(q, k, dl, freqs, band_gain(dl, kp, drop, n_sink, near_window))
                       - score(q, k, dl, freqs)) for dl, kp in ps)

    far_exact = True
    for dl, kp in probes_far:
        got = score(q, k, dl, freqs, band_gain(dl, kp, drop, n_sink, near_window))
        want = sum((qb * kb.conjugate() * cmath.exp(1j * dl * f)).real
                   for qb, kb, f, x in zip(q, k, freqs, drop) if not x)
        far_exact &= got == want
    far_changed = any(abs(score(q, k, dl, freqs, band_gain(dl, kp, drop, n_sink, near_window))
                          - score(q, k, dl, freqs)) > 1e-9 for dl, kp in probes_far)
    yf = yarn_freqs(d, base, orig_ctx, 4.0)
    yarn_near_drift = max(abs(score(q, k, dl, yf) - score(q, k, dl, freqs)) for dl, _ in probes_near)
    res = {"n_dropped": sum(drop), "n_kept": len(kept), "sink_drift": drift(probes_sink),
           "near_drift": drift(probes_near), "far_selective_exact": far_exact,
           "far_changed": far_changed, "yarn_near_drift": yarn_near_drift}
    res["ok"] = (res["sink_drift"] == 0.0 and res["near_drift"] == 0.0 and far_exact and far_changed
                 and 0 < res["n_dropped"] < d // 2 and yarn_near_drift > 0.0)
    return res


def softmax(x):
    mx = max(x)
    e = [math.exp(v - mx) for v in x]
    z = sum(e)
    return [v / z for v in e]


def sink_calibration_offset(base_logits, new_logits, n_sink: int) -> float:
    """Additive offset c on sink logits so sink attention mass equals the baseline's."""
    target = sum(softmax(base_logits)[:n_sink])
    sink_e = sum(math.exp(v) for v in new_logits[:n_sink])
    rest_e = sum(math.exp(v) for v in new_logits[n_sink:])
    if not 0.0 < target < 1.0:
        return 0.0
    # c solves sink_e*e^c / (sink_e*e^c + rest_e) = target
    return math.log(target * rest_e / ((1 - target) * sink_e))


def verify_sink_calibration() -> dict:
    base = [2.0, 1.5, 0.3, 0.1, -0.5, -1.0, 0.7, 0.2]
    new = [2.0, 1.5, 1.3, 1.1, 0.5, 0.0, 1.7, 1.2]
    c = sink_calibration_offset(base, new, 2)
    cal = [v + c if i < 2 else v for i, v in enumerate(new)]
    tgt, got = sum(softmax(base)[:2]), sum(softmax(cal)[:2])
    return {"offset": c, "target_mass": tgt, "calibrated_mass": got, "ok": abs(tgt - got) < 1e-12}


def kld_topk(p_logprobs: dict, q_logprobs: dict) -> float:
    """KL(P||Q) over shared top-k tokens, each renormalised; missing Q mass floored."""
    keys = sorted(p_logprobs)
    pp = [math.exp(p_logprobs[t]) for t in keys]
    zp = sum(pp)
    qq = [math.exp(q_logprobs.get(t, -30.0)) for t in keys]
    zq = sum(qq)
    return sum((a / zp) * math.log((a / zp) / (b / zq)) for a, b in zip(pp, qq) if a > 0)


def evaluate_lofar_vs_yarn(yarn_runs, lofar_runs, kld_max: float = 0.05) -> dict:
    if not yarn_runs or len(yarn_runs) != len(lofar_runs):
        return {"verdict": "NO-GO", "reason": "empty or unpaired runs"}
    y = sum(r["retrieved"] for r in yarn_runs) / len(yarn_runs)
    lo = sum(r["retrieved"] for r in lofar_runs) / len(lofar_runs)
    kld = sum(r.get("kld_vs_yarn", 0.0) for r in lofar_runs) / len(lofar_runs)
    if lo < y:
        return {"verdict": "NO-GO", "reason": "retrieval regression", "yarn": y, "lofar": lo, "kld": kld}
    if kld > kld_max:
        return {"verdict": "NO-GO", "reason": "KLD above gate", "yarn": y, "lofar": lo, "kld": kld}
    return {"verdict": "GO", "reason": "retrieval >= YaRN, KLD within gate", "yarn": y, "lofar": lo, "kld": kld}


def run_preflight(llama_src=None) -> dict:
    mth, cal = verify_lofar_math(), verify_sink_calibration()
    rec = {"math": mth, "sink_calibration": cal, "gpu_used": False}
    ok = mth["ok"] and cal["ok"]
    if llama_src:
        rec["audit"] = audit_lofar_tree(assert_experimental_path(llama_src))
        ok = ok and rec["audit"]["pass"]
    rec["pass"] = ok
    return rec


# ------------------------------------------------------------ live
def _needle_prompt(ctx_tokens: int) -> str:
    fill = "The quick brown fox jumps over the lazy dog. " * max(8, ctx_tokens // 10)
    return f"Remember: the passcode is 7413.\n{fill}\nQuestion: what is the passcode? Answer:"


def run_live(args) -> dict:
    port, binary, model = _live_common(args)
    ctx = 16384
    body = {"prompt": _needle_prompt(ctx - 512), "n_predict": 8, "temperature": 0.0, "top_k": 1,
            "seed": 1, "cache_prompt": False, "n_probs": 20}
    runs = {"yarn": [], "lofar": []}
    for arm in ("yarn", "lofar", "lofar", "yarn"):
        env = dict(os.environ)
        cmd = [binary, "--host", "127.0.0.1", "--port", str(port), "-m", model, "-ngl", "99",
               "-c", str(ctx), "--parallel", "1"]
        if arm == "yarn":
            cmd += ["--rope-scaling", "yarn", "--rope-scale", "4"]
        else:
            env["GGML_HIP_ROPE_LOFAR"] = "1"
        resp = _serve_once(cmd, env, port, body)
        probs = (resp.get("completion_probabilities") or [{}])[0]
        top = {p["token"]: p.get("logprob", -30.0) for p in probs.get("top_logprobs", probs.get("probs", []))
               if "token" in p}
        runs[arm].append({"retrieved": 1.0 if "7413" in resp.get("content", "") else 0.0, "top": top})
    ref = runs["yarn"][0]["top"]
    for r in runs["lofar"]:
        r["kld_vs_yarn"] = kld_topk(ref, r["top"]) if ref else 0.0
    return {"runs": runs, "verdict": evaluate_lofar_vs_yarn(runs["yarn"], runs["lofar"])}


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
