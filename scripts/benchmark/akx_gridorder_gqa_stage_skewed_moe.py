#!/usr/bin/env python3
"""AKX-GRIDORDER-GQA-STAGE-AND-SKEWED-MOE-1: gfx90a grid-order / LDS-stage / skewed-MoE audit + staged ABBA harness.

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


# ------------------------------------------------------------ gfx90a model
CUS = 104
WAVE = 64
LDS_BYTES = 65536
LDS_BANKS = 32  # 4-byte banks
VEC_BYTES = 16


# ------------------------------------------------------------ grid order
def grid_order(order: str, n_rows: int, n_cols: int) -> list[tuple[int, int]]:
    """Tile visit order. column-fastest: col varies fastest within a row band.
    flat-row-major: a flat grid-stride walk b -> (b // n_cols, b % n_cols) (identical
    sequence, different launch mapping -- the descriptor records the mapping)."""
    if order not in ("column-fastest", "flat-row-major"):
        raise ValueError(f"unknown order {order}")
    if order == "column-fastest":
        return [(r, c) for r in range(n_rows) for c in range(n_cols)]
    return [(b // n_cols, b % n_cols) for b in range(n_rows * n_cols)]


def grid_stride_assignment(n_tiles: int, n_cus: int = CUS) -> list[list[int]]:
    return [list(range(cu, n_tiles, n_cus)) for cu in range(n_cus)]


def grid_descriptor(m: int, n: int, tile_m: int, tile_n: int, order: str) -> dict:
    rows, cols = -(-m // tile_m), -(-n // tile_n)
    seq = grid_order(order, rows, cols)
    covered = len(set(seq)) == len(seq) == rows * cols
    return {"order": order, "rows": rows, "cols": cols, "tiles": rows * cols,
            "exact_cover": covered, "max_tiles_per_cu": max(len(a) for a in grid_stride_assignment(rows * cols))}


def lds_bank_conflict_degree(pitch_bytes: int, lanes: int = WAVE) -> int:
    """Max lanes hitting one bank when lane i reads word at i*pitch (column walk)."""
    counts: dict[int, int] = {}
    for lane in range(lanes):
        b = (lane * pitch_bytes // 4) % LDS_BANKS
        counts[b] = counts.get(b, 0) + 1
    return max(counts.values())


def pitch_alias_check(n: int = 8192, elem_bytes: int = 2, pad_bytes: int = 0) -> dict:
    pitch = n * elem_bytes + pad_bytes
    deg = lds_bank_conflict_degree(pitch)
    pow2 = n > 0 and (n & (n - 1)) == 0
    return {"n": n, "pitch_bytes": pitch, "pow2_n": pow2, "conflict_degree": deg,
            "aliased": deg > 1, "vec16_aligned": pitch % VEC_BYTES == 0}


def recommend_padding(n: int = 8192, elem_bytes: int = 2) -> dict:
    """Smallest 16B-multiple pad that removes the alias while preserving 16B alignment."""
    for pad in range(0, 257, VEC_BYTES):
        r = pitch_alias_check(n, elem_bytes, pad)
        if not r["aliased"] and r["vec16_aligned"]:
            return {"pad_bytes": pad, **r}
    # 16B-aligned pitch cannot be perfectly conflict-free for 64 lanes on 32 banks; minimize
    best = min(((lds_bank_conflict_degree(n * elem_bytes + p), p) for p in range(0, 257, VEC_BYTES)))
    return {"pad_bytes": best[1], **pitch_alias_check(n, elem_bytes, best[1]), "minimized": True}


def validate_vector_alignment(base_addr: int, pitch_bytes: int, rows: int, vec: int = VEC_BYTES) -> dict:
    bad = [r for r in range(rows) if (base_addr + r * pitch_bytes) % vec]
    return {"ok": not bad, "misaligned_rows": bad[:8], "vec_bytes": vec}


# ------------------------------------------------------------ KV stage sweep
def lds_bytes_for(stages: int, tile_kv: int, head_dim: int, elem_bytes: int = 2, pad_bytes: int = 0) -> int:
    per_stage = tile_kv * (head_dim * elem_bytes + pad_bytes) * 2  # K and V
    return stages * per_stage


def stage_sweep(tile_kv: int = 32, head_dim: int = 128, invariant: dict | None = None,
                candidates: dict | None = None, stages=(1, 2, 3)) -> dict:
    """Accept only stages whose LDS fits 64 KiB AND whose (tile,split,V-layout,reduction-order)
    invariant is exactly the baseline's."""
    base = dict(invariant or {"tile": tile_kv, "split": 1, "v_layout": "row", "reduction_order": "seq"})
    results = []
    for s in stages:
        if s not in (1, 2, 3):
            raise ValueError(f"stage {s} not in {{1,2,3}}")
        lds = lds_bytes_for(s, tile_kv, head_dim)
        inv = dict((candidates or {}).get(s, base))
        results.append({"stages": s, "lds_bytes": lds, "fits_lds": lds <= LDS_BYTES,
                        "invariant_exact": inv == base})
    ok = [r for r in results if r["fits_lds"] and r["invariant_exact"]]
    return {"results": results, "accepted": [r["stages"] for r in ok],
            "best_stages": max((r["stages"] for r in ok), default=None)}


def assert_stage_config(stages: int, tile_kv: int, head_dim: int, invariant: dict, baseline: dict) -> None:
    lds = lds_bytes_for(stages, tile_kv, head_dim)
    if lds > LDS_BYTES:
        raise SafetyError(f"LDS {lds} B exceeds {LDS_BYTES}")
    if invariant != baseline:
        raise SafetyError("tile/split/V-layout/reduction-order invariant changed")


# ------------------------------------------------------------ skewed MoE
def zipf_counts(tokens: int, experts: int = 256, k: int = 8, s: float = 1.1) -> list[int]:
    """Deterministic Zipf expert load (largest-remainder); each token picks k distinct experts so
    per-expert count <= tokens."""
    total = tokens * k
    w = [1.0 / (i + 1) ** s for i in range(experts)]
    z = sum(w)
    raw = [min(tokens, total * x / z) for x in w]
    counts = [int(x) for x in raw]
    short = total - sum(counts)
    order = sorted(range(experts), key=lambda i: (-(raw[i] - counts[i]), i))
    i = 0
    while short > 0 and i < 10 * experts:
        e = order[i % experts]
        if counts[e] < tokens:
            counts[e] += 1
            short -= 1
        i += 1
    return counts


def mean_rows_per_expert(tokens: int, experts: int, k: int) -> float:
    return tokens * k / experts


M_TILES = (16, 32, 64, 128)


def select_m_tile(mean_rows: float) -> int:
    for t in M_TILES:
        if mean_rows <= t:
            return t
    return M_TILES[-1]


def expert_gemm(rows: int, run=None):
    """M==0 inactive route: early return, never launches."""
    if rows == 0:
        return {"launched": False, "rows": 0}
    if run:
        run(rows)
    return {"launched": True, "rows": rows}


def dispatch_choice(n_tokens: int, n_experts: int, top_k: int) -> dict:
    """Shape-only dispatch: a pure function of static tensor shapes. It deliberately has no
    parameter for dynamic router counts, so HIP-graph capture sees one kernel per shape."""
    tile = select_m_tile(mean_rows_per_expert(n_tokens, n_experts, top_k))
    return {"m_tile": tile, "grid_order": "column-fastest" if tile >= 64 else "flat-row-major",
            "grid_m_blocks": -(-n_tokens * top_k // tile)}


def prove_dispatch_shape_only(batches=(1, 2, 4, 8, 16, 32, 64, 128), experts: int = 256, k: int = 8) -> dict:
    import inspect

    params = set(inspect.signature(dispatch_choice).parameters)
    forbidden = {p for p in params if re.search(r"count|route|hist|load|skew", p)}
    mism = []
    for t in batches:
        ref = dispatch_choice(t, experts, k)
        for s in (0.0, 0.8, 1.1, 1.6, 2.5):
            counts = zipf_counts(t, experts, k, s)  # varying dynamic routing must not matter
            if sum(counts) != t * k or dispatch_choice(t, experts, k) != ref:
                mism.append((t, s))
    return {"shape_only": not forbidden and not mism, "params": sorted(params),
            "forbidden_params": sorted(forbidden), "mismatches": mism}


def skew_replay(batches=(1, 2, 4, 8, 16, 32, 64), experts: int = 256, k: int = 8, s: float = 1.1) -> list[dict]:
    rows = []
    for t in batches:  # DFlash2/MTP verification batch sizes
        c = zipf_counts(t, experts, k, s)
        active = [x for x in c if x]
        rows.append({"tokens": t, "mean_rows": mean_rows_per_expert(t, experts, k),
                     "m_tile": dispatch_choice(t, experts, k)["m_tile"], "inactive": c.count(0),
                     "max_rows": max(c), "active_mean": sum(active) / len(active) if active else 0.0})
    return rows


# ------------------------------------------------------------ audit / ABBA
def evaluate_abba(baseline, candidate, exact_key="tokens") -> dict:
    if not baseline or len(baseline) != len(candidate):
        return {"verdict": "NO-GO", "reason": "empty or unpaired runs"}
    if any(b.get(exact_key) is None or b.get(exact_key) != c.get(exact_key) for b, c in zip(baseline, candidate)):
        return {"verdict": "NO-GO", "reason": "output mismatch"}
    d = [c["tok_s"] - b["tok_s"] for b, c in zip(baseline, candidate)]
    mean = sum(d) / len(d)
    return {"verdict": "GO" if mean >= 0 else "NO-GO", "delta_tok_s_mean": mean,
            "reason": "exact output, no regression" if mean >= 0 else "tok/s regression"}


def run_preflight() -> dict:
    pad = recommend_padding(8192, 2)
    stages = stage_sweep()
    shape = prove_dispatch_shape_only()
    checks = {
        "n8192_aliased_unpadded": pitch_alias_check(8192, 2, 0)["aliased"],
        "padding_fixes_or_minimizes": pad["conflict_degree"] < pitch_alias_check(8192, 2, 0)["conflict_degree"],
        "grid_orders_exact_cover": all(grid_descriptor(4096, 8192, 128, 128, o)["exact_cover"]
                                       for o in ("column-fastest", "flat-row-major")),
        "stage_sweep_has_accepted": bool(stages["accepted"]),
        "dispatch_shape_only": shape["shape_only"],
        "m0_early_return": expert_gemm(0)["launched"] is False,
    }
    return {"checks": checks, "pass": all(checks.values()), "padding": pad,
            "stages": stages, "skew": skew_replay(), "gpu_used": False}


def run_live(args) -> dict:
    port, binary, model = _live_common(args)
    runs = {"baseline": [], "candidate": []}
    body = {"prompt": "Count from 1 to 40:", "n_predict": 64, "temperature": 0.0, "top_k": 1,
            "seed": 1, "cache_prompt": False}
    for arm in ("baseline", "candidate", "candidate", "baseline"):
        env = dict(os.environ)
        if arm == "candidate":
            env["GGML_HIP_GRIDORDER_TUNED"] = "1"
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
            if args.llama_src:
                assert_experimental_path(args.llama_src)
            receipt = run_preflight()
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
