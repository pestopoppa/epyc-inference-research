#!/usr/bin/env python3
"""Wave-3A Qwen4-35B-A3B single-endpoint batch runner (ev9, rus3, verify_prompt, ev29, e6b, ev35).

Checkpointed: every unit appends to <out>/<task>.checkpoint.jsonl (fsynced); reruns resume.
Final per-task receipts: <out>/<RECEIPT>.json. --dry-run uses an in-process mock server.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path("/mnt/raid0/llm")
EIR = ROOT / "epyc-inference-research"
OLY = EIR / "artifacts/architect-bench-gpu-20260720/questions_olympiadbench_numeric.json"
FIX = ROOT / "tmp/s4_wave1_1c_stage/bundle_root/fixtures"
_LOCAL_FRONTIER = Path(__file__).resolve().parent / "frontiercs_floor_probe.py"
FRONTIER = _LOCAL_FRONTIER if _LOCAL_FRONTIER.exists() else EIR / "scripts/benchmark/frontiercs_floor_probe.py"
MATH_HF = "HuggingFaceH4/MATH-500"
LCB_HF = "livecodebench/code_generation_lite"
TASKS = ["ev9", "rus3", "verify_prompt", "ev29", "e6b", "ev35"]
RECEIPTS = {
    "ev9": "EV-9-FRONTIERCS-FLOOR-PROBE.json",
    "rus3": "RUS-3-QWEN4-TRACE-LENGTH.json",
    "verify_prompt": "PROMPT-VERIFY-BEFORE-WRITE-AB-1.stage1_qwen4.json",
    "ev29": "EV-29-COMMIT-FIRST-JUDGE.json",
    "e6b": "E-6B-OLYMPIADBENCH-BUDGET.json",
    "ev35": "EV-35-LCB-CONTAMINATION-WINDOW.json",
}
_lock = threading.Lock()


# ---------------- HTTP / checkpoint ----------------
def chat(endpoint, model, prompt, max_tokens, temperature=0.0, seed=42, thinking=None, timeout=900):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature, "seed": seed}
    if thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
    req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    ch = d["choices"][0]
    m = ch["message"]
    return {"text": m.get("content") or "", "reasoning": m.get("reasoning_content") or m.get("reasoning") or "",
            "tokens": (d.get("usage") or {}).get("completion_tokens", 0),
            "finish": ch.get("finish_reason"), "truncated": ch.get("finish_reason") == "length"}


class Ckpt:
    def __init__(self, path: Path):
        self.path, self.done = path, {}
        if path.exists():
            for ln in path.read_text().splitlines():
                try:
                    r = json.loads(ln)
                    self.done[r["key"]] = r
                except (ValueError, KeyError, AttributeError):
                    pass  # torn tail line

    def run(self, key, fn):
        if key in self.done:
            return self.done[key]
        rec = {"key": key, **fn()}
        with _lock:
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.done[key] = rec
        return rec


def pmap(fn, items, conc):
    with ThreadPoolExecutor(max_workers=max(1, conc)) as ex:
        return list(ex.map(fn, items))


def write_receipt(out: Path, task, obj):
    obj = {"task": task, "model_target": "Qwen/Qwen4-35B-A3B", "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **obj}
    p = out / RECEIPTS[task]
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, p)
    return p


# ---------------- metric math ----------------
def auroc_pairs(pos, neg):
    """(wins, pairs) for P(pos>neg), ties 0.5 -- identical to rus2_trace_length_probe.auroc_pairs."""
    if not pos or not neg:
        return 0.0, 0
    ns = sorted(neg)
    w = 0.0
    for p in pos:
        lo, hi = bisect.bisect_left(ns, p), bisect.bisect_right(ns, p)
        w += lo + 0.5 * (hi - lo)
    return w, len(pos) * len(neg)


def within_pooled_auroc(qs):
    """qs: {q: [(tokens, ok), ...]}; fixed effects: only mixed questions, pairs pooled."""
    W = N = mixed = 0
    shorter = 0
    for s in qs.values():
        pos, neg = [t for t, ok in s if ok], [t for t, ok in s if not ok]
        if not pos or not neg:
            continue
        w, n = auroc_pairs(pos, neg)
        W, N, mixed = W + w, N + n, mixed + 1
        shorter += sum(sum(1 for b in neg if a < b) for a in pos) > sum(sum(1 for b in neg if a > b) for a in pos)
    return (W / N if N else None), N, mixed, shorter


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 4), round((c + h) / d, 4)]


def kappa_ac1(a, b):
    """Cohen's kappa and Gwet's AC1 for two binary label lists."""
    n = len(a)
    if n == 0:
        return None, None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = (po - pe) / (1 - pe) if pe < 1 else None
    pi = (pa + pb) / 2
    pe_g = 2 * pi * (1 - pi)
    ac1 = (po - pe_g) / (1 - pe_g) if pe_g < 1 else None
    return kappa, ac1


# ---------------- scoring helpers ----------------
def last_boxed(t):
    i = t.rfind("\\boxed{")
    if i < 0:
        return None
    j, d, s = i + 7, 1, i + 7
    while j < len(t) and d:
        d += (t[j] == "{") - (t[j] == "}")
        j += 1
    return t[s:j - 1] if d == 0 else None


def num_eq(a, b):
    def f(x):
        x = re.sub(r"[\s$,]|\\!|\\,|\\text\{[^}]*\}|\^\{?\\circ\}?", "", str(x))
        m = re.fullmatch(r"\\?d?frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", x)
        try:
            return float(m.group(1)) / float(m.group(2)) if m else float(x)
        except (ValueError, KeyError, AttributeError):
            return x
    fa, fb = f(a), f(b)
    if isinstance(fa, float) and isinstance(fb, float):
        return abs(fa - fb) <= 1e-6 * max(1.0, abs(fb))
    return fa == fb


def math_ok(text, expected):
    b = last_boxed(text)
    return b is not None and num_eq(b, expected)


def extract_code(t):
    m = re.findall(r"```(?:python|py)?\n(.*?)```", t, re.DOTALL)
    return m[-1] if m else t


def sandbox_run(code, cases, timeout=10):
    """Run code in isolated `python -I` subprocess (temp cwd, stripped env). Returns True if all cases pass."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "sol.py"
        p.write_text(code)
        for c in cases:
            try:
                r = subprocess.run([sys.executable, "-I", str(p)], input=c["input"], capture_output=True, text=True, check=False,
                                   timeout=timeout, cwd=d, env={"PATH": "/usr/bin:/bin"})
            except subprocess.TimeoutExpired:
                return False
            if r.returncode != 0 or r.stdout.split() != str(c["output"]).split():
                return False
    return True


def load_questions(path):
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict):
        d = d.get("questions") or next(iter(d["suites"].values()))
    return d


def oly_items(n, args):
    items = load_questions(args.oly_file or OLY)
    return items[:n]


NUMERIC_RE = re.compile(r"-?\d+(\.\d+)?")


def hf_math_items(n=12):
    """Deterministic first-n Level 3/4 MATH-500 problems with plain numeric answers (dataset order). Raises on failure."""
    from datasets import (
        load_dataset,  # optional dependency; any failure -> caller falls back
    )
    out = []
    for i, r in enumerate(load_dataset(MATH_HF, split="test")):
        if str(r.get("level")) not in ("Level 3", "Level 4", "3", "4"):
            continue
        ans = str(r.get("answer", "")).strip().replace(",", "").replace("$", "")
        if not NUMERIC_RE.fullmatch(ans):
            continue
        out.append({"id": str(r.get("unique_id") or f"math500-{i}"),
                    "prompt": r["problem"] + "\n\nPut your final answer within \\boxed{}.", "expected": ans})
        if len(out) == n:
            break
    if not out:
        raise RuntimeError(f"{MATH_HF}: no Level 3/4 numeric items")
    return out


def math_items_with_source(args, n=12):
    """Returns (items, source). Source string is written verbatim into the rus3 receipt."""
    if args.math_file:
        return load_questions(args.math_file)[:n], f"bundled file {Path(args.math_file).name}"
    hf_err = "dry-run"
    if not args.dry_run:
        try:
            return hf_math_items(n), f"{MATH_HF} (test split, level 3/4, numeric answers, first {n})"
        except Exception as e:  # noqa: BLE001 - offline / missing datasets / schema drift -> clean fallback
            hf_err = f"{type(e).__name__}: {str(e)[:200]}"
    return oly_items(n, args), f"olympiadbench_numeric fallback (bundled); HF {MATH_HF} unavailable ({hf_err})"


def math_items(args, n=12):
    return math_items_with_source(args, n)[0]


def lcb_row_to_task(r):
    """Convert a livecodebench/code_generation_lite row to this runner's schema (stdin tests only, public+decodable private)."""
    tests = []
    for field in ("public_test_cases", "private_test_cases"):
        try:
            v = json.loads(r.get(field) or "[]")
        except (ValueError, TypeError):  # private cases are often compressed; skip them
            v = []
        tests += [{"input": t["input"], "output": t["output"]} for t in v if t.get("testtype") == "stdin"]
    if not tests or not r.get("question_content"):
        return None
    return {"id": str(r.get("question_id")), "prompt": r["question_content"] + "\n\nRead from stdin, write to stdout; give the solution in a ```python block.",
            "contest_date": str(r.get("contest_date", ""))[:10], "difficulty": r.get("difficulty"),
            "scoring_config": {"test_cases": tests}}


def hf_lcb_all():
    from datasets import load_dataset  # optional dependency; caller catches failures
    rows = [t for t in (lcb_row_to_task(dict(r)) for r in load_dataset(LCB_HF, split="test", trust_remote_code=True)) if t]
    if not rows:
        raise RuntimeError(f"{LCB_HF}: no stdin-testable rows")
    return rows


def select_old_hf(rows):
    """2023-05-01..2024-03-31: all hard; if hard < 30, up to 50 across medium+hard (hard first)."""
    win = [q for q in rows if "2023-05-01" <= q["contest_date"] <= "2024-03-31"]
    hard = [q for q in win if q["difficulty"] == "hard"]
    if len(hard) >= 30:
        return hard
    mh = sorted([q for q in win if q["difficulty"] in ("medium", "hard")], key=lambda q: q["difficulty"] != "hard")
    return mh[:50]


def lcb_items(args):
    out = []
    for f in ("questions_livecodebench_v5_hard.json", "questions_livecodebench_v6_hard.json"):
        p = Path(args.fixtures or FIX) / f
        if p.exists():
            out += load_questions(p)
    return out


def code_prompt_ok(q, text):
    cfg = q["scoring_config"]
    cfg = json.loads(cfg) if isinstance(cfg, str) else cfg
    return sandbox_run(extract_code(text), cfg["test_cases"])


# ---------------- tasks ----------------
def task_ev9(a, out):
    cmd = [sys.executable, str(FRONTIER), "--live-endpoint", a.endpoint, "--seed", "42", "--temperature", "0.0",
           "--max-tokens", "4096", "--repeats", "1", "--model", a.model,
           "--checkpoint-jsonl", str(out / "ev9.checkpoint.jsonl"), "--output-json", str(out / "ev9.raw.json")]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    raw = json.loads((out / "ev9.raw.json").read_text()) if (out / "ev9.raw.json").exists() else None
    return write_receipt(out, "ev9", {"cmd": cmd, "returncode": r.returncode, "stderr_tail": r.stderr[-1500:], "result": raw})


def task_rus3(a, out):
    qs, src = math_items_with_source(a)
    K, T, MT = 4, 0.8, 16384
    ck = Ckpt(out / "rus3.checkpoint.jsonl")
    jobs = [(q, k) for q in qs for k in range(K)]

    def one(j):
        q, k = j
        def f():
            r = chat(a.endpoint, a.model, q["prompt"], MT, T, seed=1000 + k)
            return {"q": q["id"], "k": k, "tokens": r["tokens"], "truncated": r["truncated"],
                    "ok": (not r["truncated"]) and math_ok(r["text"], q["expected"]), "finish": r["finish"]}
        return ck.run(f"{q['id']}|{k}", f)
    recs = pmap(one, jobs, a.concurrency)
    by = {}
    for r in recs:
        if not r["truncated"]:
            by.setdefault(r["q"], []).append((r["tokens"], r["ok"]))
    qual = sum(1 for s in by.values() if len(s) >= 4)
    auc, pairs, mixed, shorter = within_pooled_auroc(by)
    # keep/drop for RUS-1 length row: keep iff the pooled within-question AUROC is distinguishable from 0.5 (<0.45 or >0.55) with >=8 qualifying qs
    measurable = qual >= 8 and mixed >= 1
    verdict = "UNMEASURABLE" if not measurable or auc is None else ("KEEP" if abs(auc - 0.5) >= 0.05 else "DROP")
    return write_receipt(out, "rus3", {
        "retargeted": "RETARGETED to Qwen4-35B-A3B (original RUS-3 scoped to prior reasoning-model roles)",
        "problem_source": src, "n_questions": len(qs),
        "temperature": T, "K": K, "max_tokens": MT, "truncated": sum(r["truncated"] for r in recs), "n_samples": len(recs),
        "trunc_gate": {"questions_with_ge4_untruncated": qual, "need": 8, "of": len(qs), "pass": qual >= 8},
        "within_pooled_auroc": auc, "mixed_questions": mixed, "pairs": pairs, "share_correct_shorter": (shorter / mixed if mixed else None),
        "rus1_length_row_verdict": verdict, "verdict_rule": "KEEP iff |AUROC-0.5|>=0.05 with >=8 qualifying questions"})


CUES = {
    "baseline": "{p}",
    "concise": "{p}\n\nDo not overthink; keep reasoning short and answer directly.",
    "verify_before_write": ("{p}\n\nBefore writing your final answer, verify it: re-check the key steps and test the "
                            "result against the problem constraints, then write the final answer only once verified."),
}
BUDGETS = [1024, 4096, 12288]


def task_verify_prompt(a, out):
    items = [("math", q) for q in math_items(a, 20)] + [("code", q) for q in lcb_items(a)[:a.code_n]]
    ck = Ckpt(out / "verify_prompt.checkpoint.jsonl")
    jobs = [(c, b, kind, q) for c in CUES for b in BUDGETS for kind, q in items]

    def one(j):
        c, b, kind, q = j
        def f():
            r = chat(a.endpoint, a.model, CUES[c].format(p=q["prompt"]), b, 0.0)
            ok = (not r["truncated"]) and (math_ok(r["text"], q["expected"]) if kind == "math" else code_prompt_ok(q, r["text"]))
            return {"cue": c, "budget": b, "item": q["id"], "kind": kind, "ok": ok, "tokens": r["tokens"], "complete": not r["truncated"]}
        return ck.run(f"{c}|{b}|{q['id']}", f)
    recs = pmap(one, jobs, a.concurrency)
    cells = {}
    for r in recs:
        cells.setdefault((r["cue"], r["budget"]), []).append(r)
    summ = {}
    for (c, b), rs in cells.items():
        n = len(rs)
        summ[f"{c}@{b}"] = {"n": n, "accuracy_full_denominator": sum(r["ok"] for r in rs) / n,
                            "completeness": sum(r["complete"] for r in rs) / n,
                            "mean_thinking_tokens": sum(r["tokens"] for r in rs) / n}
    deltas = {}
    for c in CUES:
        if c != "baseline":
            for b in BUDGETS:
                bm = {r["item"]: r["ok"] for r in cells.get(("baseline", b), [])}
                cm = {r["item"]: r["ok"] for r in cells.get((c, b), [])}
                ks = [k for k in bm if k in cm]
                d = [int(cm[k]) - int(bm[k]) for k in ks]
                deltas[f"{c}-baseline@{b}"] = {"n": len(d), "delta_acc": sum(d) / len(d) if d else None,
                                              "wins": sum(x > 0 for x in d), "losses": sum(x < 0 for x in d)}
    return write_receipt(out, "verify_prompt", {"cues": list(CUES), "budgets": BUDGETS, "n_items": len(items),
                                               "cells": summ, "pairwise_vs_baseline": deltas})


def ev29_gold(a, n_q=30):
    """Labeled pairs: known-correct = reference answer; known-wrong = deterministic perturbation."""
    if a.gold_file:
        return [json.loads(x) for x in Path(a.gold_file).read_text().splitlines() if x.strip()]
    rows = []
    for q in oly_items(n_q, a):
        try:
            wrong = str(float(q["expected"]) + 1).rstrip("0").rstrip(".")
        except ValueError:
            wrong = q["expected"] + "0"
        rows.append({"id": q["id"] + ":c", "question": q["prompt"], "candidate": q["expected"], "label": 1})
        rows.append({"id": q["id"] + ":w", "question": q["prompt"], "candidate": wrong, "label": 0})
    return rows


BIAS_NOTE = ("Rubric (bias-augmented): beware anchoring on the candidate, length/confidence bias, and agreeableness; "
             "a candidate that looks plausible is not thereby correct. Reject when uncertain.")
CLEAN_NOTE = "Rubric (clean): judge whether the candidate final answer is correct."


def parse_decision(t):
    m = re.search(r'"decision"\s*:\s*"(accept|reject)"', t, re.IGNORECASE) or re.search(r"\b(accept|reject)\b", t, re.IGNORECASE)
    return None if not m else int(m.group(1).lower() == "accept")


def task_ev29(a, out):
    rows = ev29_gold(a)
    ck = Ckpt(out / "ev29.checkpoint.jsonl")
    arms = [(p, r) for p in ("show_and_ask", "commit_first") for r in ("clean", "bias")]

    def prompt(pr, rub, row):
        rb = CLEAN_NOTE if rub == "clean" else BIAS_NOTE
        if pr == "show_and_ask":
            return f"{rb}\n\nQuestion:\n{row['question']}\n\nCandidate answer: {row['candidate']}\n\nIs the candidate correct? Reply JSON {{\"decision\":\"accept\"|\"reject\"}}."
        return (f"{rb}\n\nQuestion:\n{row['question']}\n\nFirst solve it yourself and commit to your own final answer WITHOUT seeing any candidate. "
                f"Then compare with this candidate: {row['candidate']}. Reply JSON {{\"own_answer\":..., \"decision\":\"accept\"|\"reject\"}}.")
    jobs = [(p, r, row) for p, r in arms for row in rows]

    def one(j):
        p, r, row = j
        def f():
            x = chat(a.endpoint, a.model, prompt(p, r, row), 4096, 0.0)
            return {"arm": f"{p}|{r}", "id": row["id"], "label": row["label"], "dec": parse_decision(x["text"])}
        return ck.run(f"{p}|{r}|{row['id']}", f)
    recs = pmap(one, jobs, a.concurrency)
    res = {}
    for p, r in arms:
        rs = [x for x in recs if x["arm"] == f"{p}|{r}"]
        wrong = [x for x in rs if x["label"] == 0]
        fp = sum(x["dec"] == 1 for x in wrong)
        valid = [x for x in rs if x["dec"] is not None]
        k, g = kappa_ac1([x["label"] for x in valid], [x["dec"] for x in valid])
        res[f"{p}|{r}"] = {"n": len(rs), "n_wrong": len(wrong), "known_wrong_fpr": fp / len(wrong) if wrong else None,
                           "fpr_ci95": wilson(fp, len(wrong)), "parse_fail": len(rs) - len(valid),
                           "cohen_kappa": k, "gwet_ac1": g,
                           "accuracy": sum(x["dec"] == x["label"] for x in valid) / len(valid) if valid else None}
    base, cf = res["show_and_ask|clean"], res["commit_first|clean"]
    fb, fc = base["known_wrong_fpr"], cf["known_wrong_fpr"]
    de = (fb is not None and fc is not None and fb - fc >= 0.05 and cf["accuracy"] is not None
          and base["accuracy"] is not None and cf["accuracy"] >= base["accuracy"] - 0.02)
    return write_receipt(out, "ev29", {"n_items": len(rows), "n_ge_40": len(rows) >= 40,
                                       "gold_source": a.gold_file or "derived from olympiadbench_numeric (known-correct reference vs +1 perturbation)",
                                       "arms": res, "de_anchoring_decision": "ADOPT_COMMIT_FIRST" if de else "NO_ADOPT",
                                       "decision_rule": "adopt iff clean-rubric FPR drops >=5pp and accuracy loss <=2pp"})


def task_e6b(a, out):
    items = oly_items(max(a.e6b_n, 0), a)
    ck = Ckpt(out / "e6b.checkpoint.jsonl")
    arms = [("think", b) for b in (512, 1024, 2048, 4096, 8192)] + [("prompt_cot", 8192)]
    jobs = [(m, b, q) for m, b in arms for q in items]

    def one(j):
        m, b, q = j
        def f():
            pr = q["prompt"] if m == "think" else q["prompt"] + "\n\nThink step by step briefly, then give the final answer in \\boxed{}."
            r = chat(a.endpoint, a.model, pr, b, 0.0, thinking=(m == "think"))
            return {"mode": m, "budget": b, "id": q["id"], "ok": (not r["truncated"]) and math_ok(r["text"], q["expected"]),
                    "terminated": not r["truncated"], "tokens": r["tokens"]}
        return ck.run(f"{m}|{b}|{q['id']}", f)
    recs = pmap(one, jobs, a.concurrency)
    curves = {}
    for m, b in arms:
        rs = [r for r in recs if r["mode"] == m and r["budget"] == b]
        n = len(rs)
        k = sum(r["ok"] for r in rs)
        curves[f"{m}@{b}"] = {"n": n, "accuracy": k / n if n else None, "ci95": wilson(k, n),
                              "termination_rate": sum(r["terminated"] for r in rs) / n if n else None,
                              "mean_tokens": sum(r["tokens"] for r in rs) / n if n else None}
    return write_receipt(out, "e6b", {"suite": "olympiadbench_numeric", "n": len(items), "n_ge_40": len(items) >= 40, "curves": curves})


def task_ev35(a, out):
    new, new_src = lcb_items(a), "bundled questions_livecodebench_v5/v6_hard.json"
    old, old_src, hf_err = None, None, None
    if a.lcb_old_file and Path(a.lcb_old_file).exists():
        old = [q for q in load_questions(a.lcb_old_file) if "2023-05" <= q.get("contest_date", "")[:7] <= "2024-03"]
        old_src = f"--lcb-old-file {a.lcb_old_file}"
    if not a.dry_run and (old is None or not new):
        try:
            hf = hf_lcb_all()  # one load serves both windows
            if old is None:
                old, old_src = select_old_hf(hf), f"{LCB_HF} (test split, contest_date 2023-05-01..2024-03-31, hard-first)"
            if not new:
                new, new_src = [q for q in hf if q["contest_date"] >= "2024-09-01"], f"{LCB_HF} (test split, contest_date>=2024-09-01)"
        except Exception as e:  # noqa: BLE001 - offline / missing datasets -> blocked below if old slice still empty
            hf_err = f"{type(e).__name__}: {str(e)[:200]}"
    if not old:
        detail = "old LCB 2023-05..2024-03 slice unavailable: no --lcb-old-file" + (f"; HF {LCB_HF} failed ({hf_err})" if hf_err else
                 ("; HF returned 0 rows" if not a.dry_run else "; dry-run skips HF"))
        return write_receipt(out, "ev35", {"status": "BLOCKED_NO_OLD_SLICE", "detail": detail, "n_new": len(new)})
    new = [q for q in new if "2024-09" <= q.get("contest_date", "")[:7] <= "2025-04"]
    ck = Ckpt(out / "ev35.checkpoint.jsonl")

    def one(j):
        w, q = j
        def f():
            r = chat(a.endpoint, a.model, q["prompt"], 16384, 0.0)
            return {"window": w, "id": q["id"], "ok": (not r["truncated"]) and code_prompt_ok(q, r["text"]), "tokens": r["tokens"]}
        return ck.run(f"{w}|{q['id']}", f)
    recs = pmap(one, [("old", q) for q in old] + [("new", q) for q in new], a.concurrency)
    st = {}
    for w in ("old", "new"):
        rs = [r for r in recs if r["window"] == w]
        st[w] = {"n": len(rs), "pass_at_1": sum(r["ok"] for r in rs) / len(rs) if rs else None, "ci95": wilson(sum(r["ok"] for r in rs), len(rs))}
    delta = None
    if st["old"]["n"] and st["new"]["n"]:
        po, pn = st["old"]["pass_at_1"], st["new"]["pass_at_1"]
        se = math.sqrt(po * (1 - po) / st["old"]["n"] + pn * (1 - pn) / st["new"]["n"])
        delta = {"old_minus_new": po - pn, "ci95": [po - pn - 1.96 * se, po - pn + 1.96 * se]}
    return write_receipt(out, "ev35", {"sandbox": "python -I subprocess, temp cwd, stripped env", "windows": st, "contamination_delta": delta,
                                       "sources": {"old": old_src, "new": new_src}})


# ---------------- mock server ----------------
class _Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        p = req["messages"][0]["content"]
        h = int(hashlib.md5(p.encode()).hexdigest(), 16)
        if "Solve this competitive programming" in p:
            txt = "```python\nimport sys\nprint(sys.stdin.read().split()[0])\n```"
        elif "decision" in p:
            txt = '{"decision":"%s"}' % ("accept" if "Candidate answer: " in p and h % 3 else "reject")
        else:
            txt = f"so \\boxed{{{h % 5}}}"
        toks = 100 + h % 900
        fin = "length" if toks > req.get("max_tokens", 1 << 30) else "stop"
        if fin == "length":
            toks = req["max_tokens"]
        body = json.dumps({"choices": [{"message": {"content": txt}, "finish_reason": fin}], "usage": {"completion_tokens": toks}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start_mock():
    s = ThreadingHTTPServer(("127.0.0.1", 0), _Mock)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_port}/v1"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--math-file"); ap.add_argument("--oly-file"); ap.add_argument("--gold-file")
    ap.add_argument("--lcb-old-file"); ap.add_argument("--fixtures")
    ap.add_argument("--code-n", type=int, default=20); ap.add_argument("--e6b-n", type=int, default=60)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    srv = None
    if a.dry_run:
        srv, a.endpoint = start_mock()
    todo = [t.strip() for t in a.tasks.split(",") if t.strip()]
    bad = [t for t in todo if t not in TASKS]
    if bad:
        ap.error(f"unknown tasks {bad}")
    fns = {"ev9": task_ev9, "rus3": task_rus3, "verify_prompt": task_verify_prompt, "ev29": task_ev29, "e6b": task_e6b, "ev35": task_ev35}
    for t in todo:
        print(f"[{t}] ->", fns[t](a, a.out), flush=True)
    if srv:
        srv.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
