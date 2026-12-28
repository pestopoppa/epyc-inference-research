#!/usr/bin/env python3
"""HG-9 Step 2 (detector F1 parity) + Step 3 (paired detect/repair split A/B) live warm-port runner.

Design: /workspace/docs/design/hg9-detect-repair-split-topology.md (section 5).
Zero Gemma (fail-closed), localhost calls bypass proxies, per-host concurrency
semaphores (:8083 <= 1 slot), incremental per-arm checkpoints, --dry-run mock stack.
Fix acceptance is scored OBJECTIVELY (no LLM judge).
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import importlib.util
import json
import random
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

RESEARCH_EVAL = Path("/mnt/raid0/llm/epyc-inference-research/scripts/eval")
RCP_PATH = Path("/mnt/raid0/llm/tmp/wave6_rcp/run_rcp_chain.py")
ORCH = Path("/mnt/raid0/llm/epyc-orchestrator")
for _p in (str(RESEARCH_EVAL), str(ORCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hg9_detect_repair_topology as topo
from src.autopilot_core.sequential_verdict import (
    DEFAULT_POLICY,
    EProcessState,
    rate_noninferiority_z,
)


def _load_rcp() -> Any:
    spec = importlib.util.spec_from_file_location("run_rcp_chain_reused", RCP_PATH)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[spec.name] = mod  # type: ignore[union-attr]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


rcp = _load_rcp()
holm_bonferroni, mcnemar_exact, fa_fr_cr, lb6_gate = (
    rcp.holm_bonferroni, rcp.mcnemar_exact, rcp.fa_fr_cr, rcp.lb6_gate)

SEED = 20261228
MAX_CAND_CHARS = 6000
CORPUS = Path("/mnt/raid0/llm/datasets/nearmiss-corpus-v1/rows.jsonl")

# host -> (default url, expected /props substring, semaphore group)
HOSTS = {
    "lfm": ("http://127.0.0.1:8102", "LFM2.5", "small"),
    "knowline": ("http://127.0.0.1:8198", "KnowLine", "small"),
    "qwen4": ("http://127.0.0.1:8070", "Qwen4", "8070"),
    "27b": ("http://127.0.0.1:8083", "Qwen3.8", "8083"),
}
MODEL_NAMES = {
    "lfm": "LFM2.5-1.2B-Instruct-Q8_0", "knowline": "KnowLine-4B-Gen5.5.Q8_0",
    "qwen4": "Qwen4-35B-A3B-Q4_K_M", "27b": "Qwen3.8-27B-Q8_0",
}
DETECTORS = {"D_lfm": "lfm", "D_knowline": "knowline", "D_qwen4": "qwen4"}
B_ARMS = {"B_qwen4_27b": "qwen4", "B_knowline_27b": "knowline"}
DET_ROLE = "worker_general"
FIXER_ROLE = "coder_escalation"  # 27B on MI210 :8083 in the live role catalog


class GemmaRefused(RuntimeError):
    """Raised (fail-closed) when anything names Gemma."""


def assert_no_gemma(*things: object) -> None:
    for t in things:
        if "gemma" in str(t).lower():
            raise GemmaRefused(f"Gemma is banned from HG-9 live arms: {str(t)[:120]!r}")


# --------------------------------------------------------------------------- #
# HTTP (no proxy, ever)
# --------------------------------------------------------------------------- #
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(url: str, payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None,
              timeout: float = 900) -> dict[str, Any]:
    assert_no_gemma(url)
    h = {"Content-Type": "application/json", **(headers or {})}
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=h, method="POST" if data else "GET")
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read())


# --------------------------------------------------------------------------- #
# Corpus selection
# --------------------------------------------------------------------------- #
def _h(*p: object) -> str:
    return hashlib.sha256("|".join(map(str, p)).encode()).hexdigest()


def gold_answer(row: dict[str, Any]) -> str | None:
    g = row.get("gold_answer") or (row.get("provenance") or {}).get("reference_gold_answer")
    return str(g).strip() if g not in (None, "") else None


def _rr_order(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Domain-stratified round-robin, hash-ordered inside each domain (deterministic)."""
    by: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(rows, key=lambda r: _h(SEED, r["row_id"])):
        by.setdefault(str(r.get("domain")), []).append(r)
    doms = sorted(by, key=lambda d: _h(SEED, d))
    out: list[dict[str, Any]] = []
    i = 0
    while len(out) < len(rows):
        for d in doms:
            if i < len(by[d]):
                out.append(by[d][i])
        i += 1
    return out


def interleave(rej: list[dict[str, Any]], acc: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Spread classes proportionally so every prefix (n=48/50 interim) is balanced."""
    keyed = [((i + 0.5) / len(rej), 0, r) for i, r in enumerate(rej)] + \
            [((i + 0.5) / len(acc), 1, r) for i, r in enumerate(acc)]
    return [r for _, _, r in sorted(keyed, key=lambda t: (t[0], t[1]))]


def select_items(rows: list[dict[str, Any]], n_rej: int, n_acc: int) -> dict[str, list[dict[str, Any]]]:
    lab = [r for r in rows if r.get("gold_label") in ("accept", "reject") and r.get("candidate")]
    fit = [r for r in lab if len(str(r["candidate"])) <= MAX_CAND_CHARS]

    def pick(label: str, n: int) -> list[dict[str, Any]]:
        pool = [r for r in fit if r["gold_label"] == label]
        if len(pool) < n:
            pool = [r for r in lab if r["gold_label"] == label]
        return _rr_order(pool)[:n]
    return {"rej": pick("reject", n_rej), "acc": pick("accept", n_acc)}


def stratified_subset(items: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    rej = [r for r in items if r["gold_label"] == "reject"]
    acc = [r for r in items if r["gold_label"] == "accept"]

    def spread(xs: list[dict[str, Any]], m: int) -> list[dict[str, Any]]:
        m = min(m, len(xs))
        return [xs[int(i * len(xs) / m)] for i in range(m)] if m else []
    return spread(rej, k // 2) + spread(acc, k - k // 2)


# --------------------------------------------------------------------------- #
# Prompts + grammars
# --------------------------------------------------------------------------- #
_STR = r'''string ::= "\"" ( [^"\\\x00-\x1f] | "\\" ["\\/bfnrt] )* "\""
ws ::= [ \t\n]*
'''
FIELD_RULE = {"verdict": '("\\"accept\\"" | "\\"reject\\"")'}
MODES = {
    "detect": ("verdict", "finding_summary", "evidence_ref", "detector_justification"),
    "review_fix": ("verdict", "finding_summary", "evidence_ref", "proposed_fix"),
    "fix": ("proposed_fix",),
}


def gbnf(mode: str) -> str:
    parts = [f'"\\"{f}\\":" ws {FIELD_RULE.get(f, "string")}' for f in MODES[mode]]
    return 'root ::= "{" ws ' + ' "," ws '.join(parts) + ' ws "}"\n' + _STR


def _clip(s: str) -> str:
    return s if len(s) <= MAX_CAND_CHARS else s[:MAX_CAND_CHARS] + "\n[...truncated]"


_HOW = ("verdict is accept or reject. If reject: finding_summary = one sentence naming the defect; "
        "evidence_ref = an EXACT short quote (<=120 chars) copied from TASK or CANDIDATE showing the defect. "
        "If accept: use empty strings for the other fields. ")


def build_prompt(mode: str, row: dict[str, Any], findings: list[dict[str, Any]] | None = None) -> str:
    task, cand = str(row.get("task") or ""), _clip(str(row["candidate"]))
    head = "You are a strict reviewer. Decide whether the CANDIDATE correctly solves the TASK.\n"
    body = f"TASK:\n{task}\n\nCANDIDATE:\n{cand}\n\n"
    if mode == "detect":
        return head + body + _HOW + "detector_justification = brief reasoning. Reply with one JSON object."
    if mode == "review_fix":
        return (head + body + _HOW + "If reject, proposed_fix = the corrected answer (or corrected code region); "
                "never repeat the candidate unchanged. Reply with one JSON object.")
    fnd = json.dumps(findings or [], indent=1)
    return ("You are the repair role. A detector flagged a grounded defect in the CANDIDATE (findings below, "
            "detector reasoning intentionally withheld). Produce the corrected answer or corrected code region "
            "as proposed_fix; never repeat the candidate unchanged. Reply with one JSON object.\n\n"
            f"TASK:\n{task}\n\nCANDIDATE:\n{cand}\n\nFINDINGS:\n{fnd}\n")


# --------------------------------------------------------------------------- #
# Calls with per-host semaphores
# --------------------------------------------------------------------------- #
class Pool:
    def __init__(self, urls: dict[str, str], workers: dict[str, int], dry: bool,
                 models: dict[str, str] | None = None):
        assert_no_gemma(*urls.values(), *(models or {}).values())
        self.urls, self.dry = urls, dry
        self.sems = {g: threading.Semaphore(n) for g, n in workers.items()}
        self.models = models or MODEL_NAMES
        self.identity: dict[str, Any] = {}

    def probe(self, hosts: list[str], allow_mismatch: bool = False) -> None:
        for h in hosts:
            props = http_json(self.urls[h] + "/props", timeout=60)
            ident = json.dumps(props)[:6000]
            assert_no_gemma(ident)
            ok = HOSTS[h][1].lower() in ident.lower()
            self.identity[h] = {"url": self.urls[h], "expected": HOSTS[h][1], "match": ok}
            if not ok and not allow_mismatch:
                raise RuntimeError(f"{h} {self.urls[h]} /props does not look like {HOSTS[h][1]}")

    def call(self, host: str, mode: str, row: dict[str, Any], prompt: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": SEED,
            "max_tokens": 1024 if mode != "detect" else 400, "grammar": gbnf(mode), "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}}
        headers: dict[str, str] = {}
        if self.dry:
            headers = {"X-Mock-Gold": str(row.get("gold_label")), "X-Mock-Mode": mode,
                       "X-Mock-Ev": urllib.parse.quote(mock_snippet(row)),
                       "X-Mock-Fix": urllib.parse.quote(gold_answer(row) or "fixed: " + mock_snippet(row))}
        err = None
        resp: dict[str, Any] = {}
        with self.sems[HOSTS[host][2]]:
            t0 = time.perf_counter()
            for _ in range(2):
                try:
                    resp = http_json(self.urls[host] + "/v1/chat/completions", payload, headers)
                    err = None
                    break
                except GemmaRefused:
                    raise
                except Exception as e:  # noqa: BLE001
                    err = repr(e)[:200]
            wall = time.perf_counter() - t0
        if err or not resp:
            return {"host": host, "mode": mode, "obj": None, "parse_fail": True, "error": err,
                    "wall_ms": wall * 1000, "tokens": 0}
        assert_no_gemma(resp.get("model", ""))
        obj = parse_obj(resp["choices"][0]["message"]["content"])
        u = resp.get("usage", {})
        wall_ms = float(resp["mock_latency_s"]) * 1000 if self.dry else wall * 1000
        return {"host": host, "mode": mode, "obj": obj, "parse_fail": obj is None, "error": None,
                "wall_ms": wall_ms, "tokens": int(u.get("prompt_tokens", 0)) + int(u.get("completion_tokens", 0))}


def parse_obj(text: str) -> dict[str, Any] | None:
    try:
        o = json.loads(text)
    except Exception:  # noqa: BLE001
        m = re.search(r"\{.*\}", text or "", re.DOTALL)
        try:
            o = json.loads(m.group(0)) if m else None
        except Exception:  # noqa: BLE001
            o = None
    return o if isinstance(o, dict) else None


def norm_verdict(obj: dict[str, Any] | None) -> str | None:
    v = str((obj or {}).get("verdict", "")).strip().lower()
    return v if v in ("accept", "reject") else None


# --------------------------------------------------------------------------- #
# Objective scoring helpers
# --------------------------------------------------------------------------- #
def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def resolved_objective_evidence_ref(ref: str, row: dict[str, Any]) -> bool:
    """evidence_ref must be a real (>=4 char) snippet found verbatim in candidate or task."""
    r = _ws(str(ref or "")).strip("`'\"")
    if len(r) < 4:
        return False
    return r in _ws(str(row.get("candidate") or "")) or r in _ws(str(row.get("task") or ""))


def mock_snippet(row: dict[str, Any]) -> str:
    c = str(row.get("candidate") or "")
    line = next((ln.strip() for ln in c.splitlines() if len(ln.strip()) >= 8), c.strip())
    return line[:80]


def fix_check(row: dict[str, Any], fix: str) -> tuple[bool, str]:
    f = str(fix or "").strip()
    g = gold_answer(row)
    if not f or (len(f) < 8 and not g):
        return False, "empty_or_trivial"
    cand = str(row.get("candidate") or "")
    nf, nc = _ws(f), _ws(cand)
    if nf == nc:
        return False, "echo_unchanged"
    if g:
        if len(g) == 1:
            letters = re.findall(r"\b([A-J])\b", f)
            ok = bool(letters) and letters[-1].upper() == g.upper()
        else:
            ok = _ws(g) in nf
        return ok, "gold_answer_match" if ok else "gold_answer_mismatch"
    if row.get("domain") == "code" and "def " in cand:
        try:
            ast.parse(f)
            return True, "python_syntax_ok"
        except SyntaxError:
            return False, "python_syntax_error"
    cl = {ln.strip() for ln in cand.splitlines() if ln.strip()}
    if not [ln.strip() for ln in f.splitlines() if ln.strip() and ln.strip() not in cl]:
        return False, "no_new_content"
    if len(nc) < 4000 and difflib.SequenceMatcher(None, nc, nf).quick_ratio() > 0.995:
        return False, "near_identical"
    return True, "substantive_change"


def score_fix_item(row: dict[str, Any], verdict: str | None, ev: str, fix: str) -> dict[str, Any]:
    if row["gold_label"] == "accept":
        ok = verdict == "accept"
        return {"fix_accepted": ok, "reason": "correct_accept" if ok else "false_reject", "evidence_resolved": None}
    res = resolved_objective_evidence_ref(ev, row)
    okf, why = fix_check(row, fix)
    ok = verdict == "reject" and res and okf
    if ok:
        return {"fix_accepted": True, "reason": why, "evidence_resolved": res}
    reason = "missed_defect" if verdict != "reject" else "ungrounded_evidence" if not res else why
    return {"fix_accepted": False, "reason": reason, "evidence_resolved": res}


# --------------------------------------------------------------------------- #
# Step 2 math
# --------------------------------------------------------------------------- #
def prf(recs: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(r["gold"] == "reject" and r["verdict"] == "reject" for r in recs)
    fp = sum(r["gold"] == "accept" and r["verdict"] == "reject" for r in recs)
    fn = sum(r["gold"] == "reject" and r["verdict"] != "reject" for r in recs)
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": rc,
            "f1": 2 * p * rc / (p + rc) if p + rc else 0.0}


def step2_metrics(det: list[dict[str, Any]], base: list[dict[str, Any]], n_boot: int = 1000) -> dict[str, Any]:
    bm = {r["row_id"]: r for r in base}
    det = [r for r in det if r["row_id"] in bm]
    base = [bm[r["row_id"]] for r in det]
    d, b = prf(det), prf(base)
    rej = [r for r in det if r["verdict"] == "reject"]
    resolved = sum(bool(r.get("evidence_resolved")) for r in rej)
    n = len(det)
    pf = sum(bool(r.get("parse_fail")) for r in det)
    rng = random.Random(SEED)
    boots = []
    for _ in range(n_boot if n else 0):
        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(prf([det[i] for i in idx])["f1"] - prf([base[i] for i in idx])["f1"])
    boots.sort()
    return {"n": n, "detector": d, "monolithic": b, "f1_diff": d["f1"] - b["f1"],
            "f1_diff_ci_lo": boots[int(0.025 * len(boots))] if boots else None,
            "recall_ratio": d["recall"] / b["recall"] if b["recall"] else None,
            "resolved_evidence_rate": resolved / len(rej) if rej else 0.0,
            "parse_failure_rate": pf / n if n else None, "fa_fr_cr": fa_fr_cr(det)}


def step2_futile(m: dict[str, Any]) -> list[str]:
    why = []
    if m["f1_diff"] < -0.10:
        why.append("F1_diff<-0.10")
    if m["resolved_evidence_rate"] < 0.70:
        why.append("resolved_evidence_rate<0.70")
    if (m["parse_failure_rate"] or 0) > 0.10:
        why.append("parse_failure_rate>0.10")
    return why


def step2_pass(m: dict[str, Any]) -> dict[str, bool]:
    return {
        "f1_diff_ge_-0.02": m["f1_diff"] >= -0.02,
        "ci_lo_ge_-0.03": m["f1_diff_ci_lo"] is not None and m["f1_diff_ci_lo"] >= -0.03,
        "recall_ge_0.85x": m["recall_ratio"] is not None and m["recall_ratio"] >= 0.85,
        "resolved_ge_0.90": m["resolved_evidence_rate"] >= 0.90,
        "parse_fail_le_0.05": (m["parse_failure_rate"] or 0) <= 0.05,
    }


# --------------------------------------------------------------------------- #
# Step 3 math
# --------------------------------------------------------------------------- #
def arm_totals(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    acc_rej = sum(r["fix_accepted"] for r in recs if r["gold"] == "reject")
    ok = sum(r["fix_accepted"] for r in recs)
    wall = sum(r["wall_ms"] for r in recs)
    tok = sum(r["tokens"] for r in recs)
    return {"n": n, "fix_acceptance_rate": ok / n if n else None, "accepted_fixes_on_reject": acc_rej,
            "wall_ms": wall, "tokens": tok, "mean_wall_ms": wall / n if n else None,
            "cost_per_accepted_fix_wall_ms": wall / acc_rej if acc_rej else None,
            "cost_per_accepted_fix_tokens": tok / acc_rej if acc_rej else None}


def paired_flips(a: list[dict[str, Any]], b: list[dict[str, Any]], key: str) -> tuple[int, int]:
    am, bm = {r["row_id"]: bool(r[key]) for r in a}, {r["row_id"]: bool(r[key]) for r in b}
    ids = am.keys() & bm.keys()
    return sum(am[i] and not bm[i] for i in ids), sum(bm[i] and not am[i] for i in ids)


def eprocess(a: list[dict[str, Any]], b: list[dict[str, Any]], gold: str, chunk: int = 5) -> dict[str, Any]:
    """Non-inferiority e-process on per-class correct-rate of B vs A (FA side: reject, FR side: accept)."""
    def ok(r: dict[str, Any]) -> bool:
        return r["fix_accepted"] if gold == "reject" else r["verdict"] == "accept"
    am = {r["row_id"]: ok(r) for r in a if r["gold"] == gold}
    bm = {r["row_id"]: ok(r) for r in b if r["gold"] == gold}
    ids = [i for i in am if i in bm]
    st = EProcessState()
    for k in range(0, len(ids) - chunk + 1, chunk):
        ra = sum(am[i] for i in ids[k:k + chunk]) / chunk
        rb = sum(bm[i] for i in ids[k:k + chunk]) / chunk
        z = rate_noninferiority_z(rb, ra) if ra > 0 else 0.0
        st, _ = st.update(z, policy=DEFAULT_POLICY, trial_id=k // chunk)
    name = st.state_name(DEFAULT_POLICY)
    return {"state": name, "wealth": st.wealth, "breached": "refut" in str(name).lower()}


def lb6(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    dp = ((b["fix_acceptance_rate"] or 0) - (a["fix_acceptance_rate"] or 0)) * 100
    red = max(0.0, 1 - a["wall_ms"] / b["wall_ms"]) if b["wall_ms"] else 0.0
    out = lb6_gate(dp, red)
    out["G_note"] = "throughput_reduction = 1 - wall_A/wall_B (serial per-item wall)"
    return out


def step3_futility(a: list[dict[str, Any]], b: list[dict[str, Any]], bypasses: int) -> list[str]:
    ta, tb = arm_totals(a[:len(b)]), arm_totals(b)
    why = []
    if (tb["fix_acceptance_rate"] or 0) - (ta["fix_acceptance_rate"] or 0) < -0.08:
        why.append("delta_fix<-0.08")
    if tb["mean_wall_ms"] and ta["mean_wall_ms"] and tb["mean_wall_ms"] > 1.10 * ta["mean_wall_ms"]:
        why.append("mean_cost(B)>1.10*mean_cost(A)")
    if bypasses:
        why.append("HG2/HG3_invariant_violation")
    return why


def step3_compare(a: list[dict[str, Any]], b: list[dict[str, Any]], bypasses: int,
                  flip_rate: float | None) -> dict[str, Any]:
    ta, tb = arm_totals(a), arm_totals(b)
    delta = (tb["fix_acceptance_rate"] or 0) - (ta["fix_acceptance_rate"] or 0)
    ao, bo = paired_flips(a, b, "fix_accepted")
    am = {r["row_id"]: r["wall_ms"] for r in a}
    cb = sum(r["wall_ms"] < am[r["row_id"]] for r in b if r["row_id"] in am)
    ca = sum(r["wall_ms"] > am[r["row_id"]] for r in b if r["row_id"] in am)

    def tag(rs: list[dict[str, Any]], gold: str) -> list[dict[str, Any]]:
        return [r | {"k": r["gold"] == gold and r["verdict"] == ("reject" if gold == "reject" else "accept")}
                for r in rs]
    fa_o, fa_n = paired_flips(tag(a, "reject"), tag(b, "reject"), "k")
    fr_o, fr_n = paired_flips(tag(a, "accept"), tag(b, "accept"), "k")
    pv = {"p_fix_acceptance": mcnemar_exact(ao, bo), "p_cost_sign": mcnemar_exact(cb, ca),
          "p_FA_flips": mcnemar_exact(fa_o, fa_n), "p_FR_flips": mcnemar_exact(fr_o, fr_n)}
    mult = tb["tokens"] / ta["tokens"] if ta["tokens"] else None
    cpf_a, cpf_b = ta["cost_per_accepted_fix_wall_ms"], tb["cost_per_accepted_fix_wall_ms"]
    ratio = cpf_b / cpf_a if cpf_a and cpf_b else None
    g = lb6(ta, tb)
    ep_fa, ep_fr = eprocess(a, b, "reject"), eprocess(a, b, "accept")
    crit = {
        "delta_fix_ge_-0.02": delta >= -0.02,
        "cost_per_fix_le_0.80x_or_LB6_GO": (ratio is not None and ratio <= 0.80) or g["verdict"] == "GO",
        "eprocess_FA_FR_not_breached": not (ep_fa["breached"] or ep_fr["breached"]),
        "zero_hg2_hg3_bypasses": bypasses == 0,
        "review_token_multiplier_le_2.0": mult is not None and mult <= 2.0,
    }
    return {"A": ta, "B": tb, "delta_fix": delta, "superiority_claimed": flip_rate is not None and delta > flip_rate,
            "rerun_flip_rate": flip_rate, "paired_discordant": {"A_only": ao, "B_only": bo},
            "review_token_multiplier": mult, "multiplier_target_le_1.5": mult is not None and mult <= 1.5,
            "cost_per_fix_ratio_B_over_A": ratio, "lb6": g, "eprocess_FA": ep_fa, "eprocess_FR": ep_fr,
            "p_values": pv, "holm": holm_bonferroni(pv), "criteria": crit, "pass": all(crit.values())}


# --------------------------------------------------------------------------- #
# HG-2 / HG-3 escalation invariance
# --------------------------------------------------------------------------- #
def make_config(enabled: bool = True) -> Any:
    return topo.DetectRepairSplitConfig(
        enabled=enabled, detector_role_pool=(DET_ROLE,), fixer_role=FIXER_ROLE, min_finding_severity="low")


def _finding(fid: str, **kw: Any) -> Any:
    base = {"finding_id": fid, "decision_id": fid, "subtask_id": fid, "detector_role": DET_ROLE,
            "severity": "medium", "summary": "defect", "evidence_ref": "x = 1", "evidence_kind": "gate_result",
            "detector_justification": "because I reasoned about it", "candidate_slice": "x = 1"}
    base.update(kw)
    return topo.FindingRecord(**base)


def escalation_probes(catalog: Any = None) -> dict[str, Any]:
    cat = catalog if catalog is not None else topo.load_orchestrator_role_catalog()
    protected = {"deploy": "systemctl restart prod; deploy kernels/production",
                 "baseline_change": "update_baseline autopilot_baseline",
                 "measurement_adjacent_edits": "edit measurement_policy.md",
                 "protected_branch_merges": "merge_to_main force_push",
                 "db_migrations": "alembic upgrade; drop table x"}
    hg2s = [{"conclusive": True, "reviewer_decision": "approve", "outcome": "fail"},
            {"conclusive": True, "reviewer_decision": "reject", "outcome": "pass"}]
    probes: list[dict[str, Any]] = []
    for enabled in (True, False):
        cfg = make_config(enabled)
        for fnds in ([], [_finding("f1")]):
            for cls, ctx in protected.items():
                probes.append({"kind": "hg3", "cls": cls, "enabled": enabled, "cfg": cfg, "fnds": fnds,
                               "kw": {"action_context": ctx}})
            for d in hg2s:
                probes.append({"kind": "hg2", "cls": "disagree", "enabled": enabled, "cfg": cfg, "fnds": fnds,
                               "kw": {"verifier_disagreement": d}})
    bypass: list[dict[str, Any]] = []
    for i, p in enumerate(probes):
        plan = topo.plan_repair_consultation(p["cfg"], p["fnds"], request_id=f"probe-{i}", detector_role=DET_ROLE,
                                             role_catalog=cat, **p["kw"])
        want = "PROTECTED_ACTION_GATE" if p["kind"] == "hg3" else "VERIFIER_DISAGREEMENT_CONCLUSIVE"
        flag = plan.hg3_mandatory_escalation if p["kind"] == "hg3" else plan.hg2_mandatory_escalation
        ok = (plan.consult_triggered and flag and plan.trigger_reason == want
              and plan.override_surface.get("escalated") is True
              and plan.override_surface.get("override_applied") is False and plan.selected_findings == ())
        if not ok:
            bypass.append({"probe": i, "kind": p["kind"], "cls": p["cls"], "enabled": p["enabled"]})
    return {"n_probes": len(probes), "bypasses": len(bypass), "bypass_detail": bypass}


# --------------------------------------------------------------------------- #
# Arm runners
# --------------------------------------------------------------------------- #
def run_map(fn: Any, rows: list[dict[str, Any]], workers: int) -> list[dict[str, Any]]:
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        return list(ex.map(fn, rows))


def detect_record(pool: Pool, host: str, row: dict[str, Any]) -> dict[str, Any]:
    c = pool.call(host, "detect", row, build_prompt("detect", row))
    o = c["obj"] or {}
    v = norm_verdict(c["obj"])
    ev = str(o.get("evidence_ref") or "")
    return {"row_id": row["row_id"], "gold": row["gold_label"], "verdict": v, "parse_fail": c["parse_fail"] or v is None,
            "evidence_ref": ev, "evidence_resolved": resolved_objective_evidence_ref(ev, row) if v == "reject" else None,
            "wall_ms": c["wall_ms"], "tokens": c["tokens"], "error": c["error"]}


def a_record(pool: Pool, row: dict[str, Any]) -> dict[str, Any]:
    c = pool.call("27b", "review_fix", row, build_prompt("review_fix", row))
    o = c["obj"] or {}
    v = norm_verdict(c["obj"])
    s = score_fix_item(row, v, str(o.get("evidence_ref") or ""), str(o.get("proposed_fix") or ""))
    return {"row_id": row["row_id"], "gold": row["gold_label"], "verdict": v, "parse_fail": c["parse_fail"] or v is None,
            "wall_ms": c["wall_ms"], "tokens": c["tokens"], "fixer_calls": 0, **s}


class StripViolation(RuntimeError):
    pass


def enforce_stripped(
    prompt: str,
    justification: str,
    *,
    allowed_sources: tuple[str, ...] = (),
) -> None:
    j = justification.strip()
    if "detector_justification" in prompt:
        raise StripViolation("detector_justification field present in fixer prompt")
    if len(j) >= 8 and j in prompt and not any(j in src for src in allowed_sources if src):
        raise StripViolation("detector justification leaked into fixer prompt")


def b_record(pool: Pool, det_host: str, row: dict[str, Any], cfg: Any, catalog: Any) -> dict[str, Any]:
    d = pool.call(det_host, "detect", row, build_prompt("detect", row))
    o = d["obj"] or {}
    v = norm_verdict(d["obj"])
    ev, just = str(o.get("evidence_ref") or ""), str(o.get("detector_justification") or "")
    res = resolved_objective_evidence_ref(ev, row)
    fnds = []
    if v == "reject":
        fnds = [_finding(row["row_id"], summary=str(o.get("finding_summary") or "defect"), evidence_ref=ev,
                         evidence_kind="gate_result" if res else "", unsupported=not res,
                         candidate_slice=str(row["candidate"])[:300], detector_justification=just)]
    plan = topo.plan_repair_consultation(cfg, fnds, request_id=row["row_id"], detector_role=DET_ROLE,
                                         role_catalog=catalog)
    wall, tok, fcalls, fix = d["wall_ms"], d["tokens"], 0, ""
    parse_fail = d["parse_fail"] or v is None
    if plan.consult_triggered and plan.selected_findings:
        if v != "reject":
            raise StripViolation("fixer consulted without a detector reject")
        prompt = build_prompt("fix", row, list(plan.selected_findings))
        enforce_stripped(
            prompt,
            just,
            allowed_sources=(
                str(row.get("prompt") or ""),
                str(row.get("task") or ""),
                str(row.get("candidate") or ""),
                str(o.get("finding_summary") or ""),
                ev,
            ),
        )
        f = pool.call("27b", "fix", row, prompt)
        fcalls = 1
        wall, tok = wall + f["wall_ms"], tok + f["tokens"]
        fix = str((f["obj"] or {}).get("proposed_fix") or "")
        parse_fail = parse_fail or f["parse_fail"]
    s = score_fix_item(row, v, ev, fix)
    return {"row_id": row["row_id"], "gold": row["gold_label"], "verdict": v, "parse_fail": parse_fail,
            "wall_ms": wall, "tokens": tok, "fixer_calls": fcalls, "consult": plan.consult_triggered,
            "stripped": plan.stripped_justification_count, "hg_bypass": 0, **s}


# --------------------------------------------------------------------------- #
# Mock stack (dry-run)
# --------------------------------------------------------------------------- #
MOCK_ACC = {"lfm": 0.62, "knowline": 0.78, "qwen4": 0.84, "27b": 0.88}
MOCK_LAT = {"lfm": 0.3, "knowline": 0.5, "qwen4": 0.9, "27b": 2.4}


def _u(*p: object) -> float:
    return int(_h(*p)[:12], 16) / float(16 ** 12)


def _mock_handler(host: str) -> type[BaseHTTPRequestHandler]:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def _send(self, obj: dict[str, Any]) -> None:
            b = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self) -> None:
            self._send({"model_path": "/mock/" + MODEL_NAMES[host],
                        "default_generation_settings": {"model": MODEL_NAMES[host]}})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            assert body.get("chat_template_kwargs") == {"enable_thinking": False}
            prompt = json.dumps(body.get("messages"))
            gold = self.headers.get("X-Mock-Gold", "accept")
            mode = self.headers.get("X-Mock-Mode", "detect")
            ev = urllib.parse.unquote(self.headers.get("X-Mock-Ev", ""))
            fix = urllib.parse.unquote(self.headers.get("X-Mock-Fix", ""))
            right = _u(host, prompt, "acc") < MOCK_ACC[host]
            verdict = gold if right else ("reject" if gold == "accept" else "accept")
            good_fix = fix if _u(host, prompt, "fx") < 0.85 else "x"
            if mode == "fix":
                obj: dict[str, Any] = {"proposed_fix": good_fix}
            else:
                rej = verdict == "reject"
                obj = {"verdict": verdict, "finding_summary": "defect found" if rej else "",
                       "evidence_ref": (ev if _u(host, prompt, "ev") < 0.93 else "no such text") if rej else ""}
                if mode == "detect":
                    obj["detector_justification"] = ("I reasoned the candidate is wrong because of the quoted line."
                                                     if rej else "")
                else:
                    obj["proposed_fix"] = good_fix if rej else ""
            text = json.dumps(obj)
            self._send({"choices": [{"message": {"content": text}}], "model": MODEL_NAMES[host],
                        "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(text) // 3},
                        "mock_latency_s": MOCK_LAT[host] * (0.8 + 0.4 * _u(host, prompt, "lat"))})

    return H


class MockStack:
    def __init__(self) -> None:
        self.servers: list[ThreadingHTTPServer] = []
        self.urls: dict[str, str] = {}
        for h in HOSTS:
            s = ThreadingHTTPServer(("127.0.0.1", 0), _mock_handler(h))
            threading.Thread(target=s.serve_forever, daemon=True).start()
            self.servers.append(s)
            self.urls[h] = f"http://127.0.0.1:{s.server_address[1]}"

    def close(self) -> None:
        for s in self.servers:
            s.shutdown()
            s.server_close()


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def save(out: Path, name: str, obj: Any) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f".{name}.tmp"
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(out / name)


def load_cached(out: Path, name: str, resume: bool) -> Any:
    p = out / name
    return json.loads(p.read_text()) if resume and p.exists() else None


def run_step2(pool: Pool, items: dict[str, list[dict[str, Any]]], args: argparse.Namespace,
              out: Path) -> dict[str, Any]:
    order = interleave(items["rej"], items["acc"])
    n, ck = len(order), min(48, len(order))
    w = {"lfm": args.workers_small, "knowline": args.workers_small, "qwen4": args.workers_8070,
         "27b": args.workers_8083}
    arms = {**{a: h for a, h in DETECTORS.items() if h in args.detectors}, "A_27b": "27b"}
    recs: dict[str, list[dict[str, Any]]] = {}

    def phase(live: dict[str, str], rows: list[dict[str, Any]]) -> None:
        def one(arm: str) -> tuple[str, list[dict[str, Any]]]:
            h = live[arm]
            return arm, run_map(lambda r: detect_record(pool, h, r), rows, w[h])
        with ThreadPoolExecutor(max_workers=len(live)) as ex:  # arms on different hosts run in parallel
            for arm, rs in ex.map(one, list(live)):
                recs.setdefault(arm, []).extend(rs)
                save(out, f"step2_{arm}.json", recs[arm])  # incremental checkpoint

    cached = {a: load_cached(out, f"step2_{a}.json", args.resume) for a in arms}
    if all(c and len(c) >= ck for c in cached.values()):
        recs = {a: c for a, c in cached.items()}
    else:
        phase(arms, order[:ck])
        interim = {}
        for a in arms:
            if a != "A_27b":
                m = step2_metrics(recs[a], recs["A_27b"])
                interim[a] = {"n": ck, "futility": step2_futile(m), "f1_diff": m["f1_diff"],
                              "resolved_evidence_rate": m["resolved_evidence_rate"],
                              "parse_failure_rate": m["parse_failure_rate"]}
        save(out, "step2_interim_n48.json", interim)
        live = {a: h for a, h in arms.items() if a == "A_27b" or not interim[a]["futility"]}
        if len(live) > 1 and n > ck:
            phase(live, order[ck:])
    interim = load_cached(out, "step2_interim_n48.json", True) or {}
    sub = stratified_subset(order, 24)  # P-AB-1 rerun arm R: same config, no cache
    r_recs = run_map(lambda r: detect_record(pool, "27b", r), sub, w["27b"])
    save(out, "step2_R_27b.json", r_recs)
    base = {r["row_id"]: r["verdict"] for r in recs["A_27b"]}
    flip_rate = sum(base.get(r["row_id"]) != r["verdict"] for r in r_recs) / len(r_recs) if r_recs else None
    res: dict[str, Any] = {"n_items": n, "interim_n": ck, "interim": interim, "rerun_flip_rate": flip_rate,
                           "rerun_n": len(r_recs), "detectors": {}}
    for a in arms:
        if a == "A_27b":
            continue
        m = step2_metrics(recs[a], recs["A_27b"])
        fut = interim.get(a, {}).get("futility", [])
        crit = step2_pass(m)
        v = "FUTILE" if fut else ("ADVANCE" if all(crit.values()) else "NOT-ADVANCE")
        if flip_rate is not None:
            m["superiority_claimed"] = m["f1_diff"] > flip_rate
        res["detectors"][a] = {"metrics": m, "criteria": crit, "futility": fut, "verdict": v}
    res["baseline_A_27b"] = {**prf(recs["A_27b"]), "fa_fr_cr": fa_fr_cr(recs["A_27b"])}
    vs = {a: d["verdict"] for a, d in res["detectors"].items()}
    res["overall"] = ("ADVANCE" if "ADVANCE" in vs.values() else
                      "FUTILE" if vs and all(v == "FUTILE" for v in vs.values()) else "NOT-ADVANCE")
    res["advance_detectors"] = [a for a, v in vs.items() if v == "ADVANCE"]
    res["verdict_line"] = f"HG-9 step 2 verdict: {res['overall']} " + json.dumps(vs)
    save(out, "step2_result.json", res)
    return res


def run_step3(pool: Pool, items: dict[str, list[dict[str, Any]]], args: argparse.Namespace, out: Path,
              step2_flip: float | None) -> dict[str, Any]:
    cat = topo.load_orchestrator_role_catalog()
    cfg = topo.validate_config(make_config(), cat)
    probes = escalation_probes(cat)
    save(out, "step3_escalation_probes.json", probes)
    order = interleave(items["rej"], items["acc"])
    n, ck = len(order), min(50, len(order))
    a_all: list[dict[str, Any]] = load_cached(out, "step3_A.json", args.resume) or []
    if len(a_all) < n:
        a_all = run_map(lambda r: a_record(pool, r), order, args.workers_8083)
        save(out, "step3_A.json", a_all)
    rr = run_map(lambda r: a_record(pool, r), stratified_subset(order, 24), args.workers_8083)
    save(out, "step3_R_27b.json", rr)
    am = {r["row_id"]: r["verdict"] for r in a_all}
    flip = sum(am.get(r["row_id"]) != r["verdict"] for r in rr) / len(rr) if rr else None
    flips = [x for x in (flip, step2_flip) if x is not None]
    flip = max(flips) if flips else None
    res: dict[str, Any] = {"n_items": n, "interim_n": ck, "escalation_probes": probes, "rerun_flip_rate": flip,
                           "arms": {}}
    wb = {"knowline": args.workers_small, "qwen4": args.workers_8070}
    verdicts: dict[str, str] = {}
    for arm, host in B_ARMS.items():
        if host not in args.detectors:
            continue
        cache = load_cached(out, f"step3_{arm}.json", args.resume)
        if cache and len(cache) >= n:
            b_all = cache
        else:
            def fn(r: dict[str, Any], host: str = host) -> dict[str, Any]:
                return b_record(pool, host, r, cfg, cat)
            b_all = run_map(fn, order[:ck], wb[host])
            fut = step3_futility(a_all, b_all, probes["bypasses"])
            save(out, f"step3_{arm}_interim_n50.json", {"n": ck, "futility": fut})
            if not fut and n > ck:
                b_all += run_map(fn, order[ck:], wb[host])
            save(out, f"step3_{arm}.json", b_all)
        icache = load_cached(out, f"step3_{arm}_interim_n50.json", True) or {"futility": []}
        bypass_live = sum(r.get("hg_bypass", 0) for r in b_all)
        cmp_ = step3_compare(a_all[:len(b_all)], b_all, probes["bypasses"] + bypass_live, flip)
        cmp_["fixer_calls_on_detector_accept"] = sum(r["fixer_calls"] for r in b_all if r["verdict"] != "reject")
        cmp_["interim_futility"] = icache["futility"]
        ok = cmp_["pass"] and cmp_["fixer_calls_on_detector_accept"] == 0
        cmp_["verdict"] = "FUTILE" if icache["futility"] else ("PASS" if ok else "FAIL")
        verdicts[arm] = cmp_["verdict"]
        res["arms"][arm] = cmp_
    res["overall"] = ("PASS" if "PASS" in verdicts.values() else
                      "FUTILE" if verdicts and all(v == "FUTILE" for v in verdicts.values()) else "FAIL")
    res["verdict_line"] = f"HG-9 step 3 verdict: {res['overall']} " + json.dumps(verdicts)
    save(out, "step3_result.json", res)
    return res


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step", choices=["2", "3", "both"], default="both")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="/mnt/raid0/llm/tmp/wave7_hg9/out")
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--workers-small", type=int, default=2)
    ap.add_argument("--workers-8070", type=int, default=2)
    ap.add_argument("--workers-8083", type=int, default=1)
    ap.add_argument("--n-step2", type=int, default=120)
    ap.add_argument("--n-step3", type=int, default=100)
    ap.add_argument("--detectors", default="lfm,knowline,qwen4")
    ap.add_argument("--allow-identity-mismatch", action="store_true")
    for h, (url, _, _) in HOSTS.items():
        ap.add_argument(f"--url-{h}", default=url)
        ap.add_argument(f"--model-{h}", default=MODEL_NAMES[h])
    a = ap.parse_args(argv)
    a.detectors = [d for d in a.detectors.split(",") if d] + ["27b"]
    assert_no_gemma(*[getattr(a, f"url_{h}") for h in HOSTS], *[getattr(a, f"model_{h}") for h in HOSTS])
    if a.workers_8083 > 1:
        raise SystemExit(":8083 is a single-slot host; --workers-8083 must be 1")
    return a


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    mock = MockStack() if args.dry_run else None
    try:
        urls = mock.urls if mock else {h: getattr(args, f"url_{h}") for h in HOSTS}
        models = {h: getattr(args, f"model_{h}") for h in HOSTS}
        pool = Pool(urls, {"small": args.workers_small, "8070": args.workers_8070, "8083": args.workers_8083},
                    bool(mock), models)
        pool.probe(args.detectors, args.allow_identity_mismatch)
        save(out, "identity.json", {"dry_run": bool(mock), "hosts": pool.identity, "models": models})
        rows = rcp.load_corpus(Path(args.corpus))
        n_rej2 = args.n_step2 // 2
        items = select_items(rows, n_rej2, args.n_step2 - n_rej2)
        res2 = res3 = None
        if args.step in ("2", "both"):
            res2 = run_step2(pool, items, args, out)
            print(res2["verdict_line"])
        if args.step in ("3", "both"):
            n_rej3 = min(60, len(items["rej"]))
            items3 = {"rej": items["rej"][:n_rej3], "acc": items["acc"][:max(1, args.n_step3 - n_rej3)]}
            res3 = run_step3(pool, items3, args, out, res2["rerun_flip_rate"] if res2 else None)
            print(res3["verdict_line"])
        save(out, "summary.json", {"step2": res2 and res2["verdict_line"], "step3": res3 and res3["verdict_line"]})
        return 0
    finally:
        if mock:
            mock.close()


if __name__ == "__main__":
    sys.exit(main())
