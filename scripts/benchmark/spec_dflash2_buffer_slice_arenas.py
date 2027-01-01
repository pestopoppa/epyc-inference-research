#!/usr/bin/env python3
"""SPEC-DFLASH2-BUFFER-SLICE-AND-ARENAS-1: offline audit + staged MI210 ABBA harness.

--offline-preflight is pure CPU/zero-GPU. --live requires --confirm-mi210-unlocked.
"""
from __future__ import annotations

import argparse
import importlib.util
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
TUNDRA_PATH = REPO_ROOT / "scripts" / "analysis" / "spec_tundra_adaptive_width_ans.py"


class SafetyError(RuntimeError):
    pass


# ---------------------------------------------------------------- guards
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


# ---------------------------------------------------------------- audit
def _read(repo: Path, rel: str) -> str:
    try:
        return (repo / rel).read_text(errors="replace")
    except OSError:
        return ""


def _all(repo: Path, rels) -> str:
    return "\n".join(_read(repo, r) for r in rels)


def _fn_body(text: str, name: str) -> str:
    m = re.search(r"\b" + re.escape(name) + r"\s*\([^;{]*\)\s*(?:const\s*)?\{", text)
    if not m:
        return ""
    i, depth = m.end(), 1
    while i < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    return text[m.end():i]


def audit_llama_cpp_tree(repo_dir) -> dict:
    repo = Path(repo_dir)
    models = ["src/models/dflash.cpp", "src/models/dflash-dspark41.cpp", "src/models/dflash-inkling2.cpp"]
    mtxt = {m: _read(repo, m) for m in models}
    mall = "\n".join(mtxt.values())
    graph_h = _read(repo, "src/llama-graph.h")
    ctx = _read(repo, "src/llama-context.cpp")
    model_cpp = _read(repo, "src/llama-model.cpp")
    srv = _all(repo, ["tools/server/server-prefill-budget.h", "tools/server/server-context.cpp"])
    cli = _all(repo, ["common/common.h", "common/arg.cpp", "common/common.cpp"])
    hooks = _all(repo, [
        "src/llama-context.cpp",
        "src/llama-context.h",
        "src/llama-dflash-arena.h",
        "src/models/dflash.cpp",
        "common/speculative.cpp",
    ])

    enc = _fn_body(model_cpp, "llama_model_has_encoder")
    has_enc = bool(re.search(r"LLM_ARCH_DFLASH\b", enc)) and bool(
        re.search(r"case\s+LLM_ARCH_DFLASH\s*:[^;]*?return\s+(?:true|!)", enc, re.S)
        or re.search(r"return\s+[^;]*LLM_ARCH_DFLASH", enc))
    sched = _fn_body(ctx, "sched_reserve")
    checks = {
        "is_reserve_in_graph_h": "is_reserve" in graph_h,
        "is_draft_block": "is_draft_block" in mall,
        "inp_out_ids_slicing": "inp_out_ids" in mall,
        "single_block_sched_reserve": bool(sched) and bool(re.search(r"is_draft_block|single.block|n_block|dflash", sched, re.I)),
        "llama_model_has_encoder_dflash": has_enc,
        "graph_type_encoder_dflash": "LLM_GRAPH_TYPE_ENCODER" in mtxt[models[0]] or "graph<true>" in mtxt[models[0]],
        "full_block_default_off": bool(re.search(r"\bspec_draft_full_block\s*=\s*false\b", cli)),
        "adaptive_default_off": bool(re.search(
            r"\bspec_draft_adaptive\b[^;=]*=\s*(?:\"(?:none|off)?\"|\w*(?:NONE|OFF)\w*|false)\s*;", cli, re.I)),
        "bifocal_default_empty": bool(re.search(r"--draft-bifocal-gguf|\bdraft_bifocal_gguf\b", cli)) and not re.search(
            r"(?:draft_bifocal_gguf|bifocal\.gguf_path|std::string\s+gguf_path)\s*=\s*\"[^\"]+\"", cli),
        "prefill_budget_pb_decode_ms": "pb_decode_ms" in srv and bool(re.search(r"-\s*pb_decode_ms|pb_decode_ms\s*-?=", srv)),
        "arena_telemetry_hooks": all(s in hooks for s in ("LLAMA_DFLASH_ARENA_STATS", "inject_reuses", "draft_reuses")),
    }
    return {"checks": checks, "pass": all(checks.values()),
            "failed": sorted(k for k, v in checks.items() if not v)}


# ---------------------------------------------------------------- telemetry
def _pct(reuses, calls):
    return round(100.0 * reuses / calls, 2) if calls else 0.0


def parse_dflash_arena_stats(log_text: str) -> dict:
    out = {"draft_reserve_mib": None}
    m = re.findall(r"draft_reserve_mib\s*[=:]\s*([0-9.]+)", log_text)
    if m:
        out["draft_reserve_mib"] = float(m[-1])
    for kind in ("inject", "draft"):
        for f in ("calls", "reuses", "rebuilds"):
            m = re.findall(rf"\b{kind}_{f}\s*[=:]\s*(\d+)", log_text)
            out[f"{kind}_{f}"] = int(m[-1]) if m else 0
        out[f"{kind}_reuse_pct"] = _pct(out[f"{kind}_reuses"], out[f"{kind}_calls"])
    inj_rb, dr_rb = out["inject_rebuilds"], out["draft_rebuilds"]
    worth = (inj_rb + dr_rb) > 0 and out["inject_reuse_pct"] < 90.0 or out["draft_reuse_pct"] < 90.0
    out["child_scheduler_arena_recommended"] = bool(worth and (out["inject_calls"] or out["draft_calls"]))
    out["recommendation"] = ("evaluate child-scheduler arenas (low graph reuse)"
                             if out["child_scheduler_arena_recommended"] else "arenas not needed (reuse >= 90%)")
    return out


def evaluate_abba_d16k_d64k(baseline_runs, candidate_runs) -> dict:
    """Runs: dicts {ctx, tok_s, reserve_mib, tokens}. Paired by ctx in order."""
    if not baseline_runs or len(baseline_runs) != len(candidate_runs):
        return {"verdict": "NO-GO", "reason": "empty or unpaired runs"}
    pairs = list(zip(baseline_runs, candidate_runs))
    if any(b.get("ctx") != c.get("ctx") for b, c in pairs):
        return {"verdict": "NO-GO", "reason": "ctx pairing mismatch"}
    exact = [b.get("tokens") is not None and b.get("tokens") == c.get("tokens") for b, c in pairs]
    match_pct = 100.0 * sum(exact) / len(exact)
    d_tps = [c["tok_s"] - b["tok_s"] for b, c in pairs]
    d_res = [b["reserve_mib"] - c["reserve_mib"] for b, c in pairs]
    mean_tps, mean_res = sum(d_tps) / len(d_tps), sum(d_res) / len(d_res)
    res = {"pairs": len(pairs), "greedy_exact_match_pct": match_pct,
           "delta_tok_s_mean": mean_tps, "delta_tok_s": d_tps,
           "reserve_mib_reduction_mean": mean_res, "reserve_mib_reduction": d_res}
    if match_pct < 100.0:
        res.update(verdict="NO-GO", reason="greedy token mismatch")
    elif mean_res <= 0:
        res.update(verdict="NO-GO", reason="no reserve reduction")
    elif mean_tps < 0:
        res.update(verdict="NO-GO", reason="tok/s regression")
    else:
        res.update(verdict="GO", reason="exact tokens, reserve reduced, no regression")
    return res


def _load_tundra(path=None):
    path = Path(path or TUNDRA_PATH)
    spec = importlib.util.spec_from_file_location("_tundra_ref", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _local_expected_tokens(p, k):
    e, c = 1.0, 1.0
    for j in range(k):
        c *= p[j]
        e += c
    return e


def verify_tundra_adaptive_width_parity(path=None) -> dict:
    ref = _load_tundra(path)
    probes = [[0.9] * 7, [0.5] * 7, [0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1],
              [0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5]]
    mism = []
    for p in probes:
        for k in range(8):
            if abs(_local_expected_tokens(p, k) - ref.expected_tokens(p, k)) > 1e-12:
                mism.append(("expected_tokens", p, k))
        for prev in (None, 0, 4, 7):
            w = ref.tundra_width(p, prev)
            best = max(range(ref.MAX_W + 1), key=lambda k: (
                _local_expected_tokens(p, k) / (ref.draft_ms(k) + ref.verify_ms(k)
                + (ref.TRANSITION_MS if prev is not None and k != prev else 0.0)), -k))
            if w != best:
                mism.append(("tundra_width", p, prev, w, best))
    est = ref.Est(3)
    est.update(2, 1)  # pos0 accepted, pos1 rejected
    if not (est.p[0] > 0.6 and est.p[1] < 0.6 and est.p[2] == 0.6):
        mism.append(("Est", est.p))
    return {"parity": not mism, "mismatches": mism}


# ---------------------------------------------------------------- live
def _http_post_json(port: int, path: str, body: dict) -> dict:
    import urllib.request

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def _wait_health(port: int, proc: subprocess.Popen, timeout_s: int = 300) -> None:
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
    raise TimeoutError(f"llama-server on port {port} did not become healthy in {timeout_s}s")


def _synthetic_long_prompt(target_tokens: int) -> str:
    unit = "Section alpha beta gamma delta record 42 verification anchor. "
    reps = max(16, target_tokens // 12)
    return ("Context:\n" + unit * reps + "\nSummarize the verification anchor number in one sentence:")


def run_live(args) -> dict:
    import tempfile

    require_live_confirmation(args.confirm_mi210_unlocked)
    port = assert_experimental_port(args.port)
    if not args.binary:
        raise SafetyError("--binary required for --live")
    binary = assert_experimental_path(args.binary)
    if not os.path.isfile(binary):
        raise SafetyError(f"binary not found: {binary}")
    if not args.model or not args.draft_model:
        raise SafetyError("--model and --draft-model required for --live")
    model = assert_experimental_path(args.model)
    draft_model = assert_experimental_path(args.draft_model)
    runs = {"baseline": [], "candidate": []}
    env = dict(os.environ, LLAMA_DFLASH_ARENA_STATS="1")
    for ctx in (16384, 65536):
        prompt = _synthetic_long_prompt(ctx - 512)
        for arm in ("baseline", "candidate", "candidate", "baseline"):  # ABBA
            cmd = [
                binary, "--host", "127.0.0.1", "--port", str(port),
                "-m", model, "-md", draft_model, "-ngl", "99", "-ngld", "99",
                "-c", str(ctx), "--parallel", "1", "--spec-type", "draft-dflash",
            ]
            if arm == "candidate":
                cmd.append("--spec-draft-full-block")
            with tempfile.TemporaryFile(mode="w+t") as logf:
                proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
                try:
                    _wait_health(port, proc)
                    resp = _http_post_json(port, "/completion", {
                        "prompt": prompt, "n_predict": 64, "temperature": 0.0,
                        "top_k": 1, "seed": 1, "cache_prompt": False,
                    })
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
                logf.seek(0)
                log_text = logf.read()
            stats = parse_dflash_arena_stats(log_text)
            timings = resp.get("timings", {})
            runs[arm].append({
                "ctx": ctx,
                "tok_s": float(timings.get("predicted_per_second", 0.0)),
                "reserve_mib": stats["draft_reserve_mib"] or 0.0,
                "tokens": resp.get("content", ""),
                "stats": stats,
                "rc": proc.returncode,
            })
    return {"runs": runs, "verdict": evaluate_abba_d16k_d64k(runs["baseline"], runs["candidate"])}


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
    ap.add_argument("--draft-model")
    args = ap.parse_args(argv)
    try:
        if args.live:
            receipt = run_live(args)
            ok = receipt["verdict"]["verdict"] == "GO"
        elif args.offline_preflight:
            if not args.llama_src:
                ap.error("--llama-src required")
            audit = audit_llama_cpp_tree(assert_experimental_path(args.llama_src))
            parity = verify_tundra_adaptive_width_parity()
            receipt = {"audit": audit, "tundra_parity": parity, "gpu_used": False}
            ok = audit["pass"] and parity["parity"]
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
