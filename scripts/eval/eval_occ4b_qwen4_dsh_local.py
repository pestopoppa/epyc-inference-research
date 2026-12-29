#!/usr/bin/env python3
"""EVAL-OCC4B-AND-QWEN4-DSH-GGUF-LOCAL-1 offline prep/harness (no inference, no GPU, no RL)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

TASK = "EVAL-OCC4B-AND-QWEN4-DSH-GGUF-LOCAL-1"
STATUS = "OFFLINE_HARNESS_AND_MANIFEST_READY_AWAITING_POST_AUTOPILOT_SCREEN"
OUT_DEFAULT = "data/c26-campaign-20261130/EVAL-OCC4B-AND-QWEN4-DSH-GGUF-LOCAL-1-OFFLINE.json"
LOCAL_ROOTS = ("/mnt/raid0/llm/models", "/mnt/raid0/llm/lmstudio/models")
MAX_RECEIPT_BYTES = 100_000

# Recorded deep-dive metadata (GB values from model cards; sha/bytes unknown offline).
RECORDED = {
    "occ-ai/OCC-4B-GGUF": {"license": "apache-2.0", "files": {
        "OCC-4B-IQ4_XS.gguf": {"approx_gb": 2.59}, "OCC-4B-Q8_0.gguf": {"approx_gb": 4.61}}},
    "harness-hub/Qwen4-35B-A3B-dsh-adapted-GGUF": {"license": "apache-2.0", "files": {
        "Qwen4-35B-A3B-dsh-adapted-Q8_0.gguf": {"approx_gb": 60.0}}},
}
TOOLS = ("ms.search", "ms.expand")
EFFORTS = ("low", "high", "xhigh")
BUDGETS = {"low": (2048, 4096, 8192), "high": (4096, 8192, 16384), "xhigh": (8192, 16384, 32768)}
BLOCKED_FLAGS = ("grpo", "rl", "train", "training", "reinforce", "ppo", "finetune", "lora-train")


class GuardrailError(ValueError):
    pass


def guard_model_id(ident: str) -> str:
    if "gemma" in ident.lower():
        raise GuardrailError(f"zero-Gemma policy: rejected {ident!r}")
    return ident


def guard_flags(argv) -> None:
    for a in argv:
        t = a.lstrip("-").lower().replace("_", "-")
        if a.startswith("-") and any(t == f or t.startswith(f + "-") or t.startswith(f + "=") for f in BLOCKED_FLAGS):
            raise GuardrailError(
                f"RL/training flag {a!r} blocked by HARNESS-ADAPTER-LOCAL-PILOT-1 NO_GO (-8.00 pp)")


# ---------------- benchmark ----------------
def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def build_suite(n: int = 24):
    """Deterministic dev + heldout multi-hop ms.search/ms.expand cases; disjoint by construction."""
    def mk(split, i):
        cid = f"{split}-{i:02d}"
        hops = 2 + _h(cid) % 3
        chain = [f"doc-{split}-{i:02d}-{k}" for k in range(hops)]
        return {"id": cid, "split": split, "query": f"trace-nav {split} case {i}: find terminal fact",
                "gold_path": chain, "answer": f"fact-{split}-{i:02d}-{_h(cid) % 9973}"}
    return {"dev": [mk("dev", i) for i in range(n)], "heldout": [mk("heldout", i) for i in range(n)]}


def suite_disjoint(s) -> bool:
    d, h = s["dev"], s["heldout"]
    ids = {c["id"] for c in d} & {c["id"] for c in h}
    docs = {x for c in d for x in c["gold_path"]} & {x for c in h for x in c["gold_path"]}
    ans = {c["answer"] for c in d} & {c["answer"] for c in h}
    qs = {c["query"] for c in d} & {c["query"] for c in h}
    return len(d) == len(h) == 24 and not (ids or docs or ans or qs)


_ID_RE = re.compile(r"^call_[A-Za-z0-9]{6,32}$")


def validate_tool_call(raw, known_ids=None, seen_ids=None) -> tuple[bool, str]:
    """Strict Qwen tool-call: JSON {id,type:function,function:{name,arguments(JSON str or dict)}}."""
    try:
        o = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError):
        return False, "invalid_json"
    if not isinstance(o, dict) or set(o) - {"id", "type", "function"}:
        return False, "bad_envelope"
    tid = o.get("id")
    if not isinstance(tid, str) or not _ID_RE.match(tid):
        return False, "bad_tool_id"
    if known_ids is not None and tid not in known_ids:
        return False, "unknown_tool_id"
    if seen_ids is not None and tid in seen_ids:
        return False, "duplicate_tool_id"
    if o.get("type") != "function" or not isinstance(o.get("function"), dict):
        return False, "bad_type"
    fn = o["function"]
    if set(fn) - {"name", "arguments"} or fn.get("name") not in TOOLS:
        return False, "unknown_tool_name"
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return False, "arguments_not_json"
    if not isinstance(args, dict):
        return False, "arguments_not_object"
    need = {"ms.search": "query", "ms.expand": "doc_id"}[fn["name"]]
    if not isinstance(args.get(need), str) or not args[need]:
        return False, f"missing_{need}"
    if set(args) - {need, "top_k"}:
        return False, "extra_args"
    if seen_ids is not None:
        seen_ids.add(tid)
    return True, "ok"


# ---------------- scoring ----------------
def token_efficiency(attempts):
    """attempts: [{'ok':bool,'tokens':int}] per arm, paired by index. Returns both denominators."""
    n = len(attempts)
    tot = sum(a["tokens"] for a in attempts)
    succ = [a for a in attempts if a["ok"]]
    return {"n": n, "n_success": len(succ), "total_tokens": tot,
            "all_attempt_tokens_per_success": (tot / len(succ)) if succ else None,
            "all_attempt_tokens_per_attempt": tot / n if n else None,
            "success_only_tokens_per_success": (sum(a["tokens"] for a in succ) / len(succ)) if succ else None}


def common_success(a_att, b_att):
    idx = [i for i, (a, b) in enumerate(zip(a_att, b_att, strict=True)) if a["ok"] and b["ok"]]
    f = lambda att: (sum(att[i]["tokens"] for i in idx) / len(idx)) if idx else None  # noqa: E731
    return {"n_common": len(idx), "a_tokens_per_common": f(a_att), "b_tokens_per_common": f(b_att)}


def paired_stats(a, b):
    """a,b lists of bool; returns acc, discordant pairs (b-over-a rescue / harm)."""
    n = len(a)
    return {"n": n, "acc_a": sum(a) / n, "acc_b": sum(b) / n, "delta_pp": 100 * (sum(b) - sum(a)) / n,
            "rescue": sum(1 for x, y in zip(a, b, strict=True) if not x and y),
            "harm": sum(1 for x, y in zip(a, b, strict=True) if x and not y)}


def promote_occ(ref, cand, search_calls_ref, search_calls_cand):
    """Gate for OCC-4B quant arm vs reference. ref/cand: dict(heldout_ok list, conformance, scope_regressions, toks)."""
    p = paired_stats(ref["heldout_ok"], cand["heldout_ok"])
    reasons = []
    if p["harm"] - p["rescue"] > 1:
        reasons.append("heldout_loss_gt_1")
    if cand["conformance"] < 1.0 or cand.get("scope_regressions", 0) > 0:
        reasons.append("conformance_or_scope_regression")
    if search_calls_cand < search_calls_ref:
        reasons.append("ms_search_usage_below_reference")
    if cand["toks"] < 0.8 * ref["toks"]:
        reasons.append("toks_below_80pct_reference")
    return {"verdict": "PROMOTE_TO_LARGER_EVAL" if not reasons else "HOLD", "reasons": reasons, "paired": p}


def promote_dsh(base_cells, dsh_cells, top_guard_pp=-2.0, timeout_max=0.10):
    """Per-effort role verdict from cells {(effort,budget): {'ok':[bool],'tokens':[int],'timeouts':int,'tps':float}}."""
    out = {}
    for e in EFFORTS:
        rows, ok_cells = [], 0
        for b in BUDGETS[e]:
            bc, dc = base_cells[(e, b)], dsh_cells[(e, b)]
            ba = [{"ok": o, "tokens": t} for o, t in zip(bc["ok"], bc["tokens"], strict=True)]
            da = [{"ok": o, "tokens": t} for o, t in zip(dc["ok"], dc["tokens"], strict=True)]
            p = paired_stats(bc["ok"], dc["ok"])
            n = len(bc["ok"])
            ce, de = token_efficiency(ba), token_efficiency(da)
            cs = common_success(ba, da)
            rows.append({"budget": b, "paired": p, "base_eff": ce, "dsh_eff": de, "common_success": cs,
                         "timeout_rate_base": bc["timeouts"] / n, "timeout_rate_dsh": dc["timeouts"] / n,
                         "tps_base": bc["tps"], "tps_dsh": dc["tps"]})
            e2 = (de["all_attempt_tokens_per_success"], ce["all_attempt_tokens_per_success"])
            cheaper = e2[0] is not None and e2[1] is not None and e2[0] < e2[1]
            if p["delta_pp"] >= top_guard_pp and dc["timeouts"] / n <= timeout_max and cheaper:
                ok_cells += 1
        top = rows[-1]
        guard = top["paired"]["delta_pp"] >= top_guard_pp
        out[e] = {"cells": rows, "cells_passing": ok_cells, "top_budget_guard": guard,
                  "verdict": "ROLE_CANDIDATE_E4_DEFAULT" if guard and ok_cells >= 2 else "HOLD"}
    return out


# ---------------- dry-run synthetic arms ----------------
def _sim(arm, case_id, p):
    return (_h(f"{arm}|{case_id}") % 1000) / 1000 < p


def dry_run_scoring(suite):
    arms = {"qwen3.5-4b": 0.62, "occ-4b-q8_0": 0.80, "occ-4b-iq4_xs": 0.79}
    res = {}
    for a, p in arms.items():
        res[a] = {sp: [_sim(a, c["id"], p) for c in suite[sp]] for sp in suite}
    seen: set = set()
    good = {"id": "call_abc123XY", "type": "function",
            "function": {"name": "ms.search", "arguments": json.dumps({"query": "x"})}}
    bad = dict(good, id="bad id")
    conf = {"valid_accepted": validate_tool_call(good, seen_ids=seen)[0],
            "malformed_rejected": not validate_tool_call(bad)[0]}
    ref = {"heldout_ok": res["occ-4b-q8_0"]["heldout"], "conformance": 1.0, "toks": 100.0}
    cand = {"heldout_ok": res["occ-4b-iq4_xs"]["heldout"], "conformance": 1.0, "toks": 98.0}
    occ_gate = promote_occ(ref, cand, 10, 10)
    cells_b, cells_d = {}, {}
    for e in EFFORTS:
        for bi, b in enumerate(BUDGETS[e]):
            for nm, cells, pk, tk in (("base", cells_b, 0.55 + 0.05 * bi, 1.0), ("dsh", cells_d, 0.55 + 0.05 * bi, 0.7)):
                ids = [c["id"] for c in suite["heldout"]]
                ok = [_sim(f"{nm}{e}{b}", i, pk) for i in ids]
                toks = [int(b * tk * (0.3 + (_h(f"{nm}{e}{b}{i}") % 70) / 100)) for i in ids]
                cells[(e, b)] = {"ok": ok, "tokens": toks, "timeouts": sum(1 for o in ok if not o) // 4,
                                 "tps": 30.0 if nm == "base" else 29.0}
    dsh = promote_dsh(cells_b, cells_d)
    acc = {a: {sp: sum(v) / len(v) for sp, v in d.items()} for a, d in res.items()}
    return {"synthetic": True, "note": "scorer self-test with hash-simulated outcomes; NOT model results",
            "accuracy": acc, "conformance_selftest": conf, "occ_gate": occ_gate,
            "dsh_verdicts": {e: {"verdict": v["verdict"], "cells_passing": v["cells_passing"]} for e, v in dsh.items()}}


# ---------------- manifest ----------------
def local_audit(roots=LOCAL_ROOTS):
    pats = {"qwen3.5-4b": re.compile(r"qwen3\.?5[-_]?4b", re.I),
            "qwen4-35b-a3b-q8_0": re.compile(r"qwen4-35b-a3b.*q8_0", re.I),
            "occ-4b": re.compile(r"occ-4b", re.I)}
    found = {k: [] for k in pats}
    for r in roots:
        rp = Path(r)
        if not rp.is_dir():
            continue
        for p in rp.rglob("*.gguf"):
            for k, rx in pats.items():
                if rx.search(p.name) and "dflash" not in p.name.lower():
                    try:
                        found[k].append({"path": str(p), "bytes": p.stat().st_size})
                    except OSError:
                        pass
    return {"roots_present": [r for r in roots if Path(r).is_dir()], "found": found}


def hf_meta(repo, timeout=8, fetch=None):
    guard_model_id(repo)
    rec = RECORDED[repo]
    try:
        if fetch is None:
            def fetch(u):
                with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "eval-harness"}), timeout=timeout) as r:  # noqa: S310
                    return json.load(r)
        j = fetch(f"https://huggingface.co/api/models/{repo}?blobs=true")
        files = {}
        for s in j.get("siblings", []):
            nm = s["rfilename"]
            if nm.endswith(".gguf"):
                files[nm] = {"bytes": s.get("size"), "lfs_sha256": (s.get("lfs") or {}).get("sha256")}
        tags = j.get("tags", [])
        lic = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), (j.get("cardData") or {}).get("license"))
        return {"repo": repo, "source": "hf_api", "license": lic, "apache_2_0": lic == "apache-2.0", "files": files}
    except Exception as e:  # offline/unreachable -> recorded fallback
        return {"repo": repo, "source": "deep_dive_recorded_fallback", "error": type(e).__name__,
                "license": rec["license"], "apache_2_0": True, "files": rec["files"]}


def build_manifest(offline_hf=False):
    repos = list(RECORDED)
    hf = [(_fallback(r) if offline_hf else hf_meta(r)) for r in repos]
    return {"local": local_audit(), "hf": hf,
            "guardrails": {"zero_gemma": True, "rl_training_blocked": "HARNESS-ADAPTER-LOCAL-PILOT-1 NO_GO -8.00 pp",
                           "colab_cu": 0.00, "weights_downloaded": False}}


def _fallback(r):
    return {"repo": r, "source": "deep_dive_recorded_fallback", "license": RECORDED[r]["license"],
            "apache_2_0": True, "files": RECORDED[r]["files"]}


def command_plan():
    env = "HIP_VISIBLE_DEVICES=0 (MI210 v14.2.1, GS-OFF) taskset -c 0-47 (Cool-48T)"
    plan = [f"[{env}] after AutoPilot screen clears:"]
    for arm in ("qwen3.5-4b", "occ-4b-q8_0", "occ-4b-iq4_xs"):
        plan.append(f"  llama-server -m <{arm}.gguf> -t 48 --jinja --reasoning off ; "
                    f"eval_occ4b_qwen4_dsh_local.py --mode run --arm {arm} --split dev,heldout")
    for arm in ("qwen4-35b-a3b-q8_0", "qwen4-35b-a3b-dsh-adapted-q8_0"):
        for e in EFFORTS:
            for b in BUDGETS[e]:
                plan.append(f"  arm={arm} effort={e} max_tokens={b} (identical spec-decode cfg)")
    return plan


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        guard_flags(argv)
    except GuardrailError as e:
        print(f"GUARDRAIL: {e}", file=sys.stderr)
        return 2
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("offline", "run"), required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--no-network", action="store_true")
    ap.add_argument("--arm", default="")
    ap.add_argument("--split", default="")
    a = ap.parse_args(argv)
    try:
        guard_model_id(a.arm)
    except GuardrailError as e:
        print(f"GUARDRAIL: {e}", file=sys.stderr)
        return 2
    if a.mode == "run":
        if not a.dry_run:
            print("live inference refused in this offline prep; use --dry-run", file=sys.stderr)
            return 2
        print("\n".join(command_plan()))
        return 0
    suite = build_suite()
    if not suite_disjoint(suite):
        print("suite not disjoint", file=sys.stderr)
        return 1
    rec = {"task": TASK, "status": STATUS, "suite": {"dev": 24, "heldout": 24, "disjoint": True,
           "suite_sha256": hashlib.sha256(json.dumps(suite, sort_keys=True).encode()).hexdigest()},
           "manifest": build_manifest(a.no_network), "dry_run": dry_run_scoring(suite),
           "command_plan": command_plan()}
    s = json.dumps(rec, indent=1, sort_keys=True)
    if len(s.encode()) >= MAX_RECEIPT_BYTES:
        print("receipt too large", file=sys.stderr)
        return 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(s)
    print(f"{STATUS} -> {a.out} ({len(s)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
