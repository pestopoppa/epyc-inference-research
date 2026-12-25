#!/usr/bin/env python3
"""Wave 4A single-VM batch runner: five tasks against ONE OpenAI-compatible endpoint.

Tasks: servelearn, ufh14_b1h, ufh14_b4b, degen_guard, toc_cmp15.
Each task checkpoints every finished unit to <out>/<task>.ckpt.jsonl (fsynced) and resumes
by skipping units that already have a non-infra-error record. Final receipts are JSON.
--dry-run starts a local mock OpenAI server and synthetic data (plumbing check only; NOT evidence).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import hashlib
import http.server
import itertools
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = ["servelearn", "ufh14_b1h", "ufh14_b4b", "degen_guard", "toc_cmp15"]
RECEIPTS = {
    "servelearn": "EVAL-SERVELEARNBENCH-PILOT-1.json",
    "ufh14_b1h": "UFH14-B1H.stage1_qwen4.json",
    "ufh14_b4b": "UFH14-B4B.stage1_qwen4.json",
    "degen_guard": "STREAM-DEGEN-GUARD-AB.stage1_qwen4.json",
    "toc_cmp15": "TOC-CMP-15.stage1_qwen4.json",
}
MIN_N = {"ufh14_b1h": 30, "ufh14_b4b": 30, "degen_guard": 40, "toc_cmp15": 24}
SLB_PIN = "57aa919"
SLB_SCENARIO = "banking_l1"
HUMANEVAL_GZ = HERE / "data" / "HumanEval.jsonl.gz"


class InfraError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- HTTP client
class LLM:
    def __init__(self, endpoint, model, timeout=600, retries=2):
        self.endpoint = endpoint.rstrip("/")
        self.root = re.sub(r"/v1$", "", self.endpoint)
        self.model, self.timeout, self.retries = model, timeout, retries
        self.tokenizer_fallback = False

    def _payload(self, messages, max_tokens, temperature, seed, stream=False):
        p = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
             "temperature": temperature, "seed": seed,
             "chat_template_kwargs": {"enable_thinking": False}}
        if stream:
            p["stream"] = True
            p["stream_options"] = {"include_usage": True}
        return json.dumps(p).encode()

    def _open(self, url, data):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=self.timeout)

    def chat(self, messages, max_tokens=1024, temperature=0.0, seed=0):
        err = None
        for i in range(self.retries + 1):
            try:
                with self._open(self.endpoint + "/chat/completions",
                                self._payload(messages, max_tokens, temperature, seed)) as r:
                    o = json.load(r)
                ch = o["choices"][0]
                u = o.get("usage") or {}
                return {"content": ch["message"].get("content") or "", "finish": ch.get("finish_reason"),
                        "prompt_tokens": u.get("prompt_tokens", 0),
                        "completion_tokens": u.get("completion_tokens", 0)}
            except Exception as e:  # noqa: BLE001
                err = e
                time.sleep(min(2 ** i * 0.2, 2))
        raise InfraError(f"{type(err).__name__}: {err}")

    def stream(self, messages, max_tokens=1024, temperature=0.0, seed=0, guard=None, check_every=8):
        """Streamed chat. guard(text)->dict|None; non-None aborts the stream (connection closed)."""
        text, n, finish, usage, abort = "", 0, None, {}, None
        try:
            resp = self._open(self.endpoint + "/chat/completions",
                              self._payload(messages, max_tokens, temperature, seed, True))
            with resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    d = line[5:].strip()
                    if d == "[DONE]":
                        break
                    o = json.loads(d)
                    if o.get("usage"):
                        usage = o["usage"]
                    if not o.get("choices"):
                        continue
                    ch = o["choices"][0]
                    delta = (ch.get("delta") or {}).get("content") or ""
                    if delta:
                        text += delta
                        n += 1
                        if guard and n % check_every == 0:
                            abort = guard(text)
                            if abort:
                                break
                    finish = ch.get("finish_reason") or finish
        except Exception as e:
            raise InfraError(f"{type(e).__name__}: {e}") from e
        if guard and not abort:
            abort = guard(text)
            if abort and finish is not None:
                abort = None  # completed naturally; nothing saved by aborting
        return {"content": text, "finish": "guard_abort" if abort else finish, "aborted": bool(abort),
                "abort_info": abort, "completion_tokens": usage.get("completion_tokens") or n,
                "stream_chunks": n}

    def tokenize(self, text):
        return list(_tok(self, text))


@lru_cache(maxsize=4096)
def _tok(llm, text):
    if not llm.tokenizer_fallback:
        try:
            with llm._open(llm.root + "/tokenize", json.dumps({"content": text}).encode()) as r:
                return tuple(json.load(r)["tokens"])
        except Exception:  # noqa: BLE001
            llm.tokenizer_fallback = True
    return tuple(re.findall(r"\w+|\W", text))


# ----------------------------------------------------------------------------- checkpointing
class Checkpoint:
    def __init__(self, path):
        self.path, self.lock, self.records = Path(path), threading.Lock(), {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    r = json.loads(line)
                    self.records[r["key"]] = r
                except (ValueError, KeyError):
                    continue  # truncated tail from a crash
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def done(self, key):
        r = self.records.get(key)
        return r is not None and not r.get("infra_error")

    def append(self, rec):
        with self.lock:
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.records[rec["key"]] = rec


def run_units(units, fn, ckpt, concurrency):
    """units: list of (key, payload). fn(payload)->dict. Returns {key: record} for all units."""
    todo = [(k, p) for k, p in units if not ckpt.done(k)]

    def work(kp):
        k, p = kp
        try:
            rec = fn(p)
            rec.update(key=k, infra_error=False)
        except InfraError as e:
            rec = {"key": k, "infra_error": True, "error": str(e)}
        ckpt.append(rec)

    with cf.ThreadPoolExecutor(max(1, concurrency)) as ex:
        list(ex.map(work, todo))
    return {k: ckpt.records[k] for k, _ in units if k in ckpt.records}


# ----------------------------------------------------------------------------- stats
def paired_delta(a, b, boot=2000, seed=0):
    """a,b: equal-length 0/1 lists (arm1, arm0). Returns delta pp, bootstrap 95% CI, McNemar counts."""
    n = len(a)
    if n == 0:
        return {"n": 0, "delta_pp": 0.0, "ci95_pp": [0.0, 0.0], "a_only": 0, "b_only": 0}
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(boot))
    return {"n": n, "delta_pp": 100 * sum(diffs) / n,
            "ci95_pp": [100 * means[int(0.025 * boot)], 100 * means[int(0.975 * boot) - 1]],
            "a_only": sum(1 for d in diffs if d > 0), "b_only": sum(1 for d in diffs if d < 0)}


def b1h_stop_rule(rescue_rate_pct, terminal_delta_pp):
    reasons = []
    if rescue_rate_pct < 1.0:
        reasons.append(f"max-turns rescue {rescue_rate_pct:.2f}% < 1%")
    if terminal_delta_pp < -1.0:
        reasons.append(f"terminal FINAL() accuracy regressed {terminal_delta_pp:.2f} pp (> 1.0 pp)")
    return ("DROP" if reasons else "STAGE1_PASS"), reasons


def lcp(a, b):
    i = 0
    for x, y in zip(a, b):
        if x != y:
            break
        i += 1
    return i


# ----------------------------------------------------------------------------- degeneration guard
def detect_degeneration(text, max_period=40, min_repeats=8, min_tokens=48):
    """Tail n-gram repetition: whitespace tokens whose tail is a period-p cycle repeated enough."""
    toks = re.findall(r"\S+", text)[-600:]
    L = len(toks)
    for p in range(1, max_period + 1):
        run, i = 0, L - 1
        while i - p >= 0 and toks[i] == toks[i - p]:
            run += 1
            i -= 1
        reps = run // p + 1
        if reps >= min_repeats and run + p >= min_tokens:
            return {"period": p, "repeats": reps, "span_tokens": run + p}
    return None


# ----------------------------------------------------------------------------- REPL sandbox
SANDBOX = r'''
import sys, json, io, contextlib, re, math, builtins
req = json.load(sys.stdin)
out = {"final": None, "has_final": False, "prov": [], "error": None}
class _F(BaseException): pass
def _plain(x):
    return x if isinstance(x, (int, float, str, dict, list)) else str(x)
def FINAL(x):
    out["final"] = _plain(x); out["has_final"] = True; raise _F()
def PROVISIONAL(x):
    out["prov"].append(_plain(x))
names = "abs all any bool dict enumerate filter float int len list map max min print range reversed round set sorted str sum tuple zip isinstance repr Exception ValueError KeyError".split()
safe = {n: getattr(builtins, n) for n in names}
ns = {"__builtins__": safe, "FINAL": FINAL, "re": re, "json": json, "math": math,
      "data": req["data"], "page": lambda i: req["pages"][i]}
if req["provisional"]:
    ns["PROVISIONAL"] = PROVISIONAL
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    try:
        exec(compile(req["code"], "<repl>", "exec"), ns)
    except _F:
        pass
    except Exception as e:
        out["error"] = type(e).__name__ + ": " + str(e)
out["stdout"] = buf.getvalue()[: req["max_obs"]]
sys.__stdout__.write(json.dumps(out))
'''


def sandbox_run(code, task, provisional, timeout=8, max_obs=1500):
    req = {"code": code, "data": task.get("data", []), "pages": task.get("pages", []),
           "provisional": provisional, "max_obs": max_obs}
    try:
        p = subprocess.run([sys.executable, "-I", "-c", SANDBOX], input=json.dumps(req), text=True, check=False,
                           capture_output=True, timeout=timeout)
        return json.loads(p.stdout)
    except subprocess.TimeoutExpired:
        return {"final": None, "has_final": False, "prov": [], "error": "Timeout", "stdout": ""}
    except Exception as e:  # noqa: BLE001
        return {"final": None, "has_final": False, "prov": [], "error": f"sandbox:{e}", "stdout": ""}


def extract_code(reply):
    m = re.search(r"```(?:python|repl)?\n(.*?)```", reply, re.DOTALL)
    return m.group(1) if m else ""


def parse_answer(value, schema):
    """-> (valid, int|None). schema mode requires {"answer": int}, JSON string or dict."""
    v = value
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            pass
    if schema:
        if isinstance(v, dict) and isinstance(v.get("answer"), int) and not isinstance(v["answer"], bool):
            return True, v["answer"]
        return False, None
    if isinstance(v, bool):
        return False, None
    if isinstance(v, (int, float)) and float(v) == int(v):
        return True, int(v)
    if isinstance(v, str) and re.fullmatch(r"\s*-?\d+\s*", v):
        return True, int(v)
    return False, None


# ----------------------------------------------------------------------------- compaction arms
STUB = "[stub: observation of {n} chars elided]"


def is_obs(m):
    return m["role"] == "user" and m["content"].startswith("Observation:")


def compact(messages, arm, k=2):
    """Pure transforms over a chat history. messages[0] (head/task) is always protected."""
    ms = [dict(m) for m in messages]
    obs_idx = [i for i, m in enumerate(ms) if is_obs(m)]
    if arm == "A1":  # protected-zone deterministic stubbing: keep k latest observations
        for i in obs_idx[:-k] if k else obs_idx:
            ms[i]["content"] = "Observation:\n" + STUB.format(n=len(messages[i]["content"]))
    elif arm == "A2":  # observation masking: only the latest observation survives
        for i in obs_idx[:-1]:
            ms[i]["content"] = "Observation:\n[masked]"
    elif arm == "A3":  # keep_k_latest_wo_reasoning: strip reasoning from all but k latest assistant turns
        ass = [i for i, m in enumerate(ms) if m["role"] == "assistant"]
        for i in ass[:-k] if k else ass:
            code = extract_code(ms[i]["content"])
            ms[i]["content"] = f"```python\n{code}```" if code else "[reasoning removed]"
    elif arm != "A0":
        raise ValueError(arm)
    return ms


# ----------------------------------------------------------------------------- REPL episode
RULES = ("You are solving a task in a Python REPL. Reply with ONE ```python block per turn. "
         "Each block runs in a fresh process; `data` (list of dicts) and `page(i)` are provided. "
         "Use print() to observe. Call FINAL(value) to submit the terminal answer.")
RULES_SCHEMA = " The FINAL value must be JSON {\"answer\": <integer>}."
RULES_PLAIN = " The FINAL value must be a single integer."
RULES_PROV = (" You may call PROVISIONAL(value) at any turn to record a non-terminal best answer "
              "(same format as FINAL); it is used only if turns run out.")


def build_head(schema, provisional):
    return RULES + (RULES_SCHEMA if schema else RULES_PLAIN) + (RULES_PROV if provisional else "")


def render(messages):
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)


def repl_episode(llm, task, *, schema, provisional, split, max_turns, compaction="A0",
                 track_overlap=False, max_tokens=700, seed=0):
    head = build_head(schema, provisional)
    body = task["question"]
    msgs = ([{"role": "system", "content": head}, {"role": "user", "content": body}] if split
            else [{"role": "user", "content": head + "\n\n" + body}])
    t0, ptok, ctok = time.time(), 0, 0
    rec = {"task_id": task["id"], "turns": 0, "via": "na", "answer": None, "valid": False,
           "prov_valid": 0, "prov_rejected": 0, "final_rejected": 0}
    provs, prompts_tok = [], []
    for t in range(max_turns):
        sent = compact(msgs, compaction)
        if track_overlap:
            prompts_tok.append(llm.tokenize(render(sent)))
        r = llm.chat(sent, max_tokens=max_tokens, temperature=0.0, seed=seed)
        ptok += r["prompt_tokens"]
        ctok += r["completion_tokens"]
        rec["turns"] = t + 1
        msgs.append({"role": "assistant", "content": r["content"]})
        res = sandbox_run(extract_code(r["content"]), task, provisional)
        for pv in res.get("prov", []):
            ok, ans = parse_answer(pv, schema)
            if ok:
                provs.append(ans)
                rec["prov_valid"] += 1
            else:
                rec["prov_rejected"] += 1
        if res.get("has_final"):
            ok, ans = parse_answer(res["final"], schema)
            if ok:
                rec.update(via="final", answer=ans, valid=True)
                break
            rec["final_rejected"] += 1
            obs = "FINAL rejected: value does not satisfy the required format."
        else:
            obs = (res.get("stdout") or "") + (f"\nError: {res['error']}" if res.get("error") else "")
        msgs.append({"role": "user", "content": f"Observation:\n{obs}\n[state] turn {t + 2}/{max_turns}"})
    if rec["via"] == "na" and provs:  # max-turns rescue: last valid provisional
        rec.update(via="rescued", answer=provs[-1], valid=True)
    rec.update(correct=int(rec["answer"] == task["answer"]) if rec["answer"] is not None else 0,
               terminal_correct=int(rec["via"] == "final" and rec["answer"] == task["answer"]),
               prompt_tokens=ptok, completion_tokens=ctok, total_tokens=ptok + ctok,
               wall_s=round(time.time() - t0, 3))
    if track_overlap and prompts_tok:
        rec["overlap_turns"] = [lcp(a, b) / max(1, len(a)) for a, b in itertools.pairwise(prompts_tok)]
        rec["first_prompt_tokens"] = prompts_tok[0]
    return rec


# ----------------------------------------------------------------------------- task generators
def make_ufh_tasks(n, seed=14):
    rng = random.Random(seed)
    tasks = []
    for i in range(n):
        cats = ["food", "rent", "fun", "fuel"]
        rows = [{"id": j, "cat": rng.choice(cats), "day": rng.randint(1, 30), "amount": rng.randint(5, 99)}
                for j in range(12)]
        cat, day = rng.choice(cats), rng.randint(3, 20)
        ans = sum(r["amount"] for r in rows if r["cat"] == cat and r["day"] > day)
        table = "\n".join(f"{r['id']},{r['cat']},{r['day']},{r['amount']}" for r in rows)
        q = (f"REPL TASK ufh TASK-ID: {i}\nRows (id,cat,day,amount) are also in `data`:\n{table}\n"
             f"Question: sum of amount for rows where category == {cat} and day > {day}.")
        tasks.append({"id": i, "question": q, "data": rows, "answer": ans, "schema": i % 2 == 0})
    return tasks


def make_toc_tasks(n, seed=15):
    rng = random.Random(seed)
    words = ["alpha", "beta", "gamma", "delta", "sigma", "omega", "kappa", "lambda", "theta", "zeta"]
    tasks = []
    for i in range(n):
        totals = [rng.randint(10, 99) for _ in range(6)]
        pages = [" ".join(rng.choice(words) for _ in range(70)) + f" total_{p}={totals[p]}" for p in range(6)]
        q = (f"REPL TASK toc TASK-ID: {i}\nThere are 6 pages, page(0)..page(5). Each ends with total_<p>=<n>. "
             "Question: the sum of the six totals. Print one page per turn.")
        tasks.append({"id": i, "question": q, "pages": pages, "answer": sum(totals)})
    return tasks


def load_humaneval(n, path=HUMANEVAL_GZ):
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    step = max(1, len(rows) // n)
    return rows[::step][:n]


def make_synthetic_coding(n=40):
    tasks = []
    for i in range(n):
        if i in (7, 21):
            name, body, test = f"loopfn{i}", "    return x", "assert candidate(3) == 3"
        elif i in (13, 29):
            name, test = f"tablefn{i}", "assert candidate(2) == 60"
            body = "    t = []\n" + "    t.append(1)\n" * 60 + "    return len(t)"
        else:
            name, body, test = f"add{i}", f"    return x + {i}", f"assert candidate(1) == {1 + i}"
        tasks.append({"task_id": f"SYN/{i}", "entry_point": name, "canonical_solution": body,
                      "prompt": f"def {name}(x):\n    \"\"\"synthetic task {i}\"\"\"\n",
                      "test": f"def check(candidate):\n    {test}\n"})
    return tasks


# ----------------------------------------------------------------------------- coding scoring
def code_passes(task, reply, timeout=15):
    code = extract_code(reply) or reply
    if f"def {task['entry_point']}" not in code:
        code = task["prompt"] + code
    prog = code + "\n\n" + task["test"] + f"\ncheck({task['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.py"
        p.write_text(prog)
        try:
            r = subprocess.run([sys.executable, "-I", str(p)], capture_output=True, timeout=timeout, cwd=d, check=False)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


# ----------------------------------------------------------------------------- task: ufh14_b1h
def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def run_b1h(ctx):
    tasks = make_ufh_tasks(ctx["n"]["ufh14_b1h"])
    units = [(f"{arm}|{t['id']}", (arm, t)) for t in tasks for arm in ("prov1", "prov0")]

    def fn(p):
        arm, t = p
        return repl_episode(ctx["llm"], t, schema=t["schema"], provisional=(arm == "prov1"), split=False,
                            max_turns=4, seed=t["id"]) | {"arm": arm, "schema": t["schema"]}

    recs = run_units(units, fn, ctx["ckpt"]("ufh14_b1h"), ctx["concurrency"])
    return b1h_summarize(tasks, recs)


def b1h_summarize(tasks, recs):
    arms = {}
    for arm in ("prov1", "prov0"):
        rs = [recs[f"{arm}|{t['id']}"] for t in tasks if f"{arm}|{t['id']}" in recs
              and not recs[f"{arm}|{t['id']}"].get("infra_error")]
        sch = [r for r in rs if r["schema"]]
        arms[arm] = {"n": len(rs), "accuracy": mean(r["correct"] for r in rs),
                     "terminal_final_accuracy": mean(r["terminal_correct"] for r in rs),
                     "provisional_rescued": sum(r["via"] == "rescued" for r in rs),
                     "rescued_correct": sum(r["via"] == "rescued" and r["correct"] for r in rs),
                     "provisional_rejected_count": sum(r["prov_rejected"] for r in rs),
                     "na_count": sum(r["via"] == "na" for r in rs),
                     "schema_valid_accuracy": mean(r["correct"] and r["valid"] for r in sch),
                     "n_schema": len(sch), "n_plain": len(rs) - len(sch),
                     "mean_total_tokens": mean(r["total_tokens"] for r in rs)}
    ids = [t["id"] for t in tasks if f"prov1|{t['id']}" in recs and f"prov0|{t['id']}" in recs
           and not recs[f"prov1|{t['id']}"].get("infra_error") and not recs[f"prov0|{t['id']}"].get("infra_error")]
    a1 = arms["prov1"]
    term = paired_delta([recs[f"prov1|{i}"]["terminal_correct"] for i in ids],
                        [recs[f"prov0|{i}"]["terminal_correct"] for i in ids])
    acc = paired_delta([recs[f"prov1|{i}"]["correct"] for i in ids], [recs[f"prov0|{i}"]["correct"] for i in ids])
    rescue_pct = 100 * a1["provisional_rescued"] / a1["n"] if a1["n"] else 0.0
    verdict, reasons = b1h_stop_rule(rescue_pct, term["delta_pp"])
    return {"arms": arms, "paired_terminal_final": term, "paired_accuracy": acc, "n_paired": len(ids),
            "rescue_rate_pct": rescue_pct, "stop_rule": "DROP if max-turns rescue <1% OR terminal FINAL() "
            "regresses >1.0 pp; else STAGE1_PASS", "verdict": verdict, "verdict_reasons": reasons,
            "shape": {"max_turns": 4, "half_schema": True, "temperature": 0.0, "split": False}}


# ----------------------------------------------------------------------------- task: ufh14_b4b
def run_b4b(ctx):
    tasks = make_ufh_tasks(ctx["n"]["ufh14_b4b"], seed=42)
    units = [(f"{arm}|{t['id']}", (arm, t)) for t in tasks for arm in ("split_on", "split_off")]

    def fn(p):
        arm, t = p
        return repl_episode(ctx["llm"], t, schema=t["schema"], provisional=False, split=(arm == "split_on"),
                            max_turns=4, track_overlap=True, seed=t["id"]) | {"arm": arm}

    recs = run_units(units, fn, ctx["ckpt"]("ufh14_b4b"), ctx["concurrency"])
    return b4b_summarize(tasks, recs, ctx["llm"])


def b4b_summarize(tasks, recs, llm):
    arms, ok = {}, lambda r: r is not None and not r.get("infra_error")
    for arm in ("split_on", "split_off"):
        rs = [recs.get(f"{arm}|{t['id']}") for t in tasks]
        rs = [r for r in rs if ok(r)]
        within = [x for r in rs for x in r.get("overlap_turns", [])]
        firsts = [r["first_prompt_tokens"] for r in rs if "first_prompt_tokens" in r]
        cross = [lcp(a, b) / max(1, len(a)) for a, b in itertools.pairwise(firsts)]
        arms[arm] = {"n": len(rs), "accuracy": mean(r["correct"] for r in rs),
                     "shared_prefix_overlap_within_task": mean(within),
                     "shared_prefix_overlap_cross_task_turn1": mean(cross),
                     "mean_prompt_tokens": mean(r["prompt_tokens"] for r in rs)}
    ids = [t["id"] for t in tasks if ok(recs.get(f"split_on|{t['id']}")) and ok(recs.get(f"split_off|{t['id']}"))]
    d = paired_delta([recs[f"split_on|{i}"]["correct"] for i in ids], [recs[f"split_off|{i}"]["correct"] for i in ids])
    on, off = arms["split_on"], arms["split_off"]
    ov_gain = on["shared_prefix_overlap_cross_task_turn1"] - off["shared_prefix_overlap_cross_task_turn1"]
    if d["delta_pp"] < -1.0:
        verdict, why = "DROP", f"accuracy delta {d['delta_pp']:.2f} pp < -1.0 pp"
    elif ov_gain < 0:
        verdict, why = "DROP", "shared-prefix overlap did not improve"
    else:
        verdict, why = "STAGE1_PASS", "no accuracy regression > 1.0 pp and overlap not worse"
    return {"arms": arms, "paired_accuracy_delta": d, "overlap_gain_cross_task": ov_gain, "verdict": verdict,
            "verdict_reason": why, "overlap_method": "exact token ids via /tokenize on ChatML-rendered prompt "
            "(approximation of server template); overlap = LCP(prompt_t, prompt_t+1)/len(prompt_t)",
            "tokenizer_fallback_regex": llm.tokenizer_fallback,
            "note": "server-side hit_tok / missed_prefill_share not measured here (needs /slots or timings)"}


# ----------------------------------------------------------------------------- task: degen_guard
def run_degen(ctx):
    n = ctx["n"]["degen_guard"]
    tasks = make_synthetic_coding(n) if ctx["dry_run"] else load_humaneval(n)
    mt = ctx["args"].degen_max_tokens
    units = [(f"{arm}|{t['task_id']}", (arm, t)) for t in tasks for arm in ("guard_on", "guard_off")]

    def fn(p):
        arm, t = p
        msgs = [{"role": "user", "content":
                 f"Complete the following Python function. Return only code in one ```python block.\n\n{t['prompt']}"}]
        r = ctx["llm"].stream(msgs, max_tokens=mt, guard=detect_degeneration if arm == "guard_on" else None)
        return {"arm": arm, "task_id": t["task_id"], "aborted": r["aborted"], "abort_info": r["abort_info"],
                "finish": r["finish"], "completion_tokens": r["completion_tokens"], "output": r["content"],
                "passed": code_passes(t, r["content"]) if not r["aborted"] else False}

    recs = run_units(units, fn, ctx["ckpt"]("degen_guard"), ctx["concurrency"])
    tmap = {t["task_id"]: t for t in tasks}
    return degen_summarize(tasks, recs, tmap, mt)


def degen_summarize(tasks, recs, tmap, max_tokens):
    ok = lambda r: r is not None and not r.get("infra_error")
    ids = [t["task_id"] for t in tasks if ok(recs.get(f"guard_on|{t['task_id']}"))
           and ok(recs.get(f"guard_off|{t['task_id']}"))]
    aborted = []
    for i in ids:
        on, off = recs[f"guard_on|{i}"], recs[f"guard_off|{i}"]
        if not on["aborted"]:
            continue
        # Classification (every aborted output is inspected): the unguarded paired output is the oracle.
        if off["passed"]:
            cls, why = "false_abort", "unguarded output passes tests"
        elif off["finish"] == "length" or detect_degeneration(off["output"], min_repeats=12):
            cls, why = "true_degeneration", "unguarded run failed and hit max_tokens/long repetition"
        else:
            cls, why = "unclear_manual_review", "unguarded run failed but did not loop"
        aborted.append({"task_id": i, "classification": cls, "reason": why, "abort_info": on["abort_info"],
                        "tokens_on": on["completion_tokens"], "tokens_off": off["completion_tokens"],
                        "tokens_saved": max(0, off["completion_tokens"] - on["completion_tokens"]),
                        "aborted_output_tail": on["output"][-400:], "aborted_output_full": on["output"]})
    pass_on = [int(recs[f"guard_on|{i}"]["passed"]) for i in ids]
    pass_off = [int(recs[f"guard_off|{i}"]["passed"]) for i in ids]
    delta = paired_delta(pass_on, pass_off)
    cnt = lambda c: sum(a["classification"] == c for a in aborted)
    if not aborted:
        verdict = "INCONCLUSIVE_NO_ABORTS"
    elif cnt("false_abort") or delta["delta_pp"] < -1.0:
        verdict = "DROP_FALSE_ABORTS" if cnt("false_abort") else "DROP_ACCURACY"
    elif cnt("unclear_manual_review"):
        verdict = "NEEDS_MANUAL_REVIEW"
    else:
        verdict = "STAGE1_PASS"
    return {"n_paired": len(ids), "max_tokens": max_tokens, "abort_count": len(aborted),
            "abort_rate": len(aborted) / len(ids) if ids else 0.0, "true_degeneration": cnt("true_degeneration"),
            "false_aborts": cnt("false_abort"), "unclear": cnt("unclear_manual_review"),
            "total_tokens_saved": sum(a["tokens_saved"] for a in aborted),
            "pass_rate_guard_on": mean(pass_on), "pass_rate_guard_off": mean(pass_off),
            "paired_pass_delta": delta, "aborted_outputs": aborted, "verdict": verdict,
            "data": "HumanEval (bundled gz copy); LCB not bundled in this stage dir"}


# ----------------------------------------------------------------------------- task: toc_cmp15
def run_toc(ctx):
    tasks = make_toc_tasks(ctx["n"]["toc_cmp15"])
    arms = ["A0", "A1", "A2", "A3"]
    units = [(f"{a}|{t['id']}", (a, t)) for t in tasks for a in arms]

    def fn(p):
        a, t = p
        return repl_episode(ctx["llm"], t, schema=False, provisional=False, split=True, max_turns=8,
                            compaction=a, seed=t["id"]) | {"arm": a}

    recs = run_units(units, fn, ctx["ckpt"]("toc_cmp15"), ctx["concurrency"])
    return toc_summarize(tasks, recs, arms)


def toc_summarize(tasks, recs, arms):
    out = {}
    for a in arms:
        rs = [recs[f"{a}|{t['id']}"] for t in tasks if f"{a}|{t['id']}" in recs
              and not recs[f"{a}|{t['id']}"].get("infra_error")]
        out[a] = {"n": len(rs), "accuracy": mean(r["correct"] for r in rs),
                  "tokens_per_task": mean(r["total_tokens"] for r in rs),
                  "wall_s_per_task": mean(r["wall_s"] for r in rs),
                  "na_nontermination": sum(r["via"] == "na" for r in rs),  # NA, never a fallback answer
                  "params": {"k": 2} if a in ("A1", "A3") else {}}
    cand = [a for a in arms if out[a]["n"]]
    best = max((out[a]["accuracy"] for a in cand), default=0)
    ok = [a for a in cand if out[a]["accuracy"] >= best - 0.01]
    pick = min(ok, key=lambda a: out[a]["tokens_per_task"]) if ok else None
    return {"arms": out, "decision_rule": "adopt cheapest (tokens/task) arm within 1 pp of best accuracy",
            "stage1_recommendation": pick, "verdict": "STAGE1_PASS" if pick else "NO_DATA",
            "note": "Stage-1 on a synthetic page-sum REPL workload; LLM-summary arm excluded by spec."}


# ----------------------------------------------------------------------------- task: servelearn
T4_V11_PROTOCOL = {
    "name": "T4-v1.1 EESD windowed + smart-novice",
    "windows": "4 sequential windows; at window w the memory/skill state is built only from serving items of "
               "windows <= w; test items of window w are scored with that state (no test leakage forward).",
    "eesd": "Expected-Experience-Sufficiency-Delta per window = acc(arm, w) - acc(Blind, w), reported separately "
            "for Hidden and Fully Specified items; Oracle is the ceiling (gate: Oracle >=90% Hidden).",
    "smart_novice_arms": ["memory-off", "history-only", "feedback-only", "full"],
    "arm_definitions": {"memory-off": "no cross-item state", "history-only": "prior Q/A pairs, no correctness "
                        "feedback", "feedback-only": "correctness verdict + gold for failed items only",
                        "full": "history + feedback + distilled skill notes (SWM-lite)"},
    "judge": "none (deterministic normalized containment match)",
}


def norm(s):
    return re.sub(r"[^a-z0-9.$%]+", " ", str(s).lower()).strip()


def sl_score(pred, gold):
    return int(norm(gold) in norm(pred)) if norm(gold) else 0


def overlap(a, b):
    A, B = set(norm(a).split()), set(norm(b).split())
    return len(A & B) / max(1, len(A | B))


def sl_prompt(arm, item, serving):
    q = f"BANKING question: {item['question']}\nAnswer concisely."
    if arm == "blind":
        return q
    if arm == "oracle":
        return f"Reference facts: {item['oracle_info']}\n\n{q}"
    ranked = sorted(serving, key=lambda s: -overlap(s["question"], item["question"]))
    if arm == "rag":
        ex = "\n".join(f"Q: {s['question']}\nA: {s['gold']}" for s in ranked[:3])
        return f"Retrieved examples:\n{ex}\n\n{q}"
    if arm == "skillbank":  # SWM-lite: capped, deduped skill notes distilled from serving items
        notes, seen = [], set()
        for s in ranked:
            n = s.get("skill") or s.get("oracle_info") or f"{s['question']} -> {s['gold']}"
            if n not in seen:
                seen.add(n)
                notes.append(n)
            if len(notes) >= 5:
                break
        return "Skill notes:\n" + "\n".join(f"- {n}" for n in notes) + f"\n\n{q}"
    raise ValueError(arm)


def synthetic_banking(seed=7):
    rng = random.Random(seed)
    windows, hid_left, fs_left = [], [21] * 4, [24, 24, 23, 23]
    test_sizes = [h + f for h, f in zip(hid_left, fs_left)]
    pid = 0
    for w in range(4):
        serving, test = [], []
        for _ in range(84):
            fee = rng.randint(2, 99)
            serving.append({"id": f"s{pid}", "question": f"What is the monthly fee for product P{pid}?",
                            "gold": f"${fee}", "oracle_info": f"fee for P{pid} is ${fee}", "kind": "serving"})
            pid += 1
        for j in range(test_sizes[w]):
            fee = rng.randint(2, 99)
            if j < hid_left[w]:
                it = {"question": f"What is the monthly fee for product P{pid}?", "kind": "hidden"}
            else:
                it = {"question": f"Product P{pid} charges ${fee} per month. What is the monthly fee for P{pid}?",
                      "kind": "fully_specified"}
            it.update(id=f"t{pid}", gold=f"${fee}", oracle_info=f"fee for P{pid} is ${fee}")
            test.append(it)
            pid += 1
        windows.append({"serving": serving, "test": test})
    return windows


def load_servelearn(args, dry_run):
    """-> (windows, preflight dict). Real mode needs the cloned lib; never fabricates data."""
    pre = {"lib_path": args.servelearn_path, "pinned_commit": SLB_PIN, "dry_run_synthetic": dry_run}
    if dry_run:
        pre.update(fingerprint="DRY-RUN-SYNTHETIC", preflight="DRY_RUN_NOT_EVIDENCE")
        return synthetic_banking(), pre
    pth = Path(args.servelearn_path)
    if not pth.exists():
        pre.update(preflight="FAIL", error=f"{pth} missing")
        return None, pre
    try:
        head = subprocess.run(["git", "-C", str(pth), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=False).stdout.strip()
    except OSError:
        head = ""
    pre["git_head"] = head
    if not head.startswith(SLB_PIN):
        pre.update(preflight="FAIL", error=f"HEAD {head[:7]} != pinned {SLB_PIN}")
        return None, pre
    sys.path.insert(0, str(pth.resolve()))
    try:
        from servelearnbench.fingerprint import fingerprint

        fp = fingerprint(SLB_SCENARIO)
        pre["fingerprint"] = fp
        if args.servelearn_fingerprint and fp != json.loads(args.servelearn_fingerprint):
            raise ValueError("fingerprint != expected fingerprint")
        data = pth / "dataset" / "data" / SLB_SCENARIO
        env = pth / "dataset" / "environments" / SLB_SCENARIO
        for name in ("policy.md", "workflow.md", "system_prompt.txt", "tools.json", "windows.json", "world.json"):
            if not (env / name).is_file():
                raise FileNotFoundError(env / name)
        windows = [{"serving": [], "test": []} for _ in range(fp["n_windows"])]
        for split in ("serving", "test"):
            with (data / f"{split}.jsonl").open(encoding="utf-8") as rows:
                for line in rows:
                    row = json.loads(line)
                    windows[row["window"]][split].append(row)
            if sum(len(w[split]) for w in windows) != fp[f"n_{split}"]:
                raise ValueError(f"{split} export count differs from the native scenario")
        pre["preflight"] = "PASS"
        return windows, pre
    except Exception as e:  # noqa: BLE001
        pre.update(preflight="FAIL", error=f"{type(e).__name__}: {e}")
        return None, pre
    finally:
        sys.path.pop(0)


def run_native_servelearn(ctx, windows, arms):
    # Preflight imports the package from the checked-out source tree.
    from servelearnbench import llm, runner
    from servelearnbench.methods.baselines import Blind, Oracle
    from servelearnbench.methods.rag import RAG

    class SkillBank(RAG):
        """Keep short records of successful serving episodes for retrieval."""

        name = "skillbank"

        def update(self, results):
            super().update([r for r in results if r.reward == 1])

    args = ctx["args"]
    config = llm.ModelConfig(
        model=ctx["llm"].model, base_url=ctx["llm"].endpoint,
        reasoning_effort=None, max_tokens=args.sl_max_tokens,
        call_timeout_s=args.timeout, extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    model = llm.LLM(config)
    methods = {
        "blind": Blind(), "oracle": Oracle(), "rag": RAG(top_k=3, char_cap=4000),
        "skillbank": SkillBank(top_k=5, char_cap=1200),
    }
    limit = ctx["limit"]
    allowed = None
    if limit:
        allowed = {r["task_id"] for r in list(itertools.chain.from_iterable(w["test"] for w in windows))[:limit]}
    selected = [i for i, w in enumerate(windows)
                if allowed is None or any(r["task_id"] in allowed for r in w["test"])]
    recs = {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with model.client:
        for arm in arms:
            suffix = f".limit{limit}" if limit else ""
            log = out / f"servelearn.{arm}{suffix}.jsonl"
            job = runner.Runner(SLB_SCENARIO, methods[arm], config, str(log),
                                model=model, workers=ctx["concurrency"], resume=True, windows=selected)
            if allowed is not None:
                test_set = job.bundle["test_set"]
                job.bundle["test_set"] = lambda w, test_set=test_set: (
                    [t for t in test_set(w) if t.task_id in allowed]
                )
            # Serving observations and rewards flow through the native method hooks.
            job.run()
            with log.open(encoding="utf-8") as rows:
                for line in rows:
                    row = json.loads(line)
                    if row.get("phase") == "test":
                        recs[f"{arm}|{row['window']}|{row['task_id']}"] = {
                            "window": row["window"], "kind": row["category"], "correct": row["reward"],
                        }
    return recs


def run_servelearn(ctx):
    args = ctx["args"]
    windows, pre = load_servelearn(args, ctx["dry_run"])
    base = {"preflight": pre, "t4_v11_protocol": T4_V11_PROTOCOL,
            "shape": {"windows": 4, "workers": ctx["concurrency"], "max_tokens": args.sl_max_tokens,
                      "reasoning_effort": None, "judge": "none"}}
    if windows is None:
        return base | {"verdict": "BLOCKED_PREFLIGHT", "arms": {}}
    arms = ["blind", "oracle", "rag", "skillbank"]
    if not ctx["dry_run"]:
        base["t4_v11_protocol"] = {
            "windows": "Native windowed serving and held-out test episodes",
            "judge": "none (native deterministic banking outcome reward)",
            "skillbank": "BM25 over successful serving trajectories, with capped records",
        }
        return base | sl_summarize(run_native_servelearn(ctx, windows, arms), arms, windows)
    units = [(f"{a}|{w}|{it['id']}", (a, w, it)) for w, win in enumerate(windows) for it in win["test"] for a in arms]
    if ctx["limit"]:
        units = units[:ctx["limit"]]

    def fn(p):
        a, w, it = p
        r = ctx["llm"].chat([{"role": "user", "content": sl_prompt(a, it, windows[w]["serving"])}],
                            max_tokens=args.sl_max_tokens, temperature=0.0)
        if not r["content"].strip():
            raise InfraError("empty completion")
        return {"arm": a, "window": w, "kind": it["kind"], "correct": sl_score(r["content"], it["gold"]),
                "output": r["content"][:300]}

    recs = run_units(units, fn, ctx["ckpt"]("servelearn"), ctx["concurrency"])
    return base | sl_summarize(recs, arms, windows)


def sl_summarize(recs, arms, windows):
    out = {}
    for a in arms:
        rs = [r for k, r in recs.items() if k.startswith(a + "|")]
        good = [r for r in rs if not r.get("infra_error")]
        def by(kind, good=good):
            return [r["correct"] for r in good if r["kind"] == kind]
        out[a] = {"n": len(rs), "infra_error_rate": (len(rs) - len(good)) / len(rs) if rs else 0.0,
                  "hidden_acc": mean(by("hidden")), "n_hidden": len(by("hidden")),
                  "fully_specified_acc": mean(by("fully_specified")), "n_fully_specified": len(by("fully_specified")),
                  "per_window_hidden": [mean(r["correct"] for r in good if r["window"] == w and r["kind"] == "hidden")
                                        for w in range(len(windows))]}
    o = out.get("oracle", {})
    gate = {"oracle_hidden_ge_90": o.get("hidden_acc", 0) >= 0.9, "n_hidden_oracle": o.get("n_hidden", 0),
            "infra_error_le_5pct": all(v["infra_error_rate"] <= 0.05 for v in out.values()),
            "counts": {"serving": sum(len(w["serving"]) for w in windows),
                       "test": sum(len(w["test"]) for w in windows)}}
    ok = gate["oracle_hidden_ge_90"] and gate["infra_error_le_5pct"]
    return {"arms": out, "gate": gate, "verdict": "PILOT_PASS" if ok else "PILOT_GATE_FAIL"}


# ----------------------------------------------------------------------------- mock OpenAI server
def _last_obs(ms):
    return [m["content"] for m in ms if m["role"] == "user"]


def mock_reply(messages):
    text = "\n".join(m["content"] for m in messages)
    users = _last_obs(messages)
    t = sum(m["role"] == "assistant" for m in messages)
    if "Complete the following Python function" in text:
        name = re.search(r"def (\w+)\(", text).group(1)
        k = re.search(r"(\d+)$", name)
        k = int(k.group(1)) if k else 0
        if name.startswith("loopfn"):
            return ("x = x + 1\n" * 4000), True
        if name.startswith("tablefn"):
            return f"```python\ndef {name}(x):\n    t = []\n" + "    t.append(1)\n" * 60 + "    return len(t)\n```", False
        return f"```python\ndef {name}(x):\n    return x + {k}\n```", False
    if "BANKING question" in text:
        pid = re.search(r"\bP(\d+)\b", text.split("BANKING question:")[1]).group(0)
        m = re.search(r"\b" + pid + r"\b[^$\n?]{0,40}\$(\d+)", text)
        return (f"${m.group(1)}" if m else "I do not know"), False
    tid = int(re.search(r"TASK-ID: (\d+)", text).group(1))
    if "REPL TASK ufh" in text:
        rows = [r.split(",") for r in re.findall(r"^\d+,\w+,\d+,\d+$", text, re.MULTILINE)]
        cat, day = re.search(r"category == (\w+) and day > (\d+)", text).groups()
        ans = sum(int(r[3]) for r in rows if r[1] == cat and int(r[2]) > int(day))
        schema = '{"answer"' in text
        val = json.dumps(json.dumps({"answer": ans})) if schema else str(ans)
        if "PROVISIONAL(" in text and t == 0:
            bad = tid % 7 == 0
            return f"```python\nPROVISIONAL({json.dumps('bad') if bad else val})\nPROVISIONAL({val})\n```", False
        if tid % 5 == 0:
            return "```python\nprint('still working')\n```", False
        return f"```python\nFINAL({val})\n```", False
    if "REPL TASK toc" in text:
        if tid % 8 == 3:
            return f"Let me think carefully about step {t}.\n```python\nprint(page({t % 6}))\n```", False
        if t < 6:
            return f"Reasoning about page {t} at length.\n```python\nprint(page({t}))\n```", False
        seen = dict(re.findall(r"total_(\d)=(\d+)", "\n".join(users)))
        return f"Summing.\n```python\nFINAL({sum(int(v) for v in seen.values())})\n```", False
    return "ok", False


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/tokenize"):
            toks = [int(hashlib.md5(w.encode()).hexdigest()[:6], 16) for w in re.findall(r"\w+|\W", body["content"])]
            return self._json({"tokens": toks})
        reply, endless = mock_reply(body["messages"])
        words = re.findall(r"\S+\s*", reply)
        mt = body.get("max_tokens", 256)
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            n = 0
            try:
                for w in words:
                    if n >= mt:
                        break
                    self._sse({"choices": [{"delta": {"content": w}, "finish_reason": None}]})
                    n += 1
                fin = "length" if endless or n >= mt else "stop"
                self._sse({"choices": [{"delta": {}, "finish_reason": fin}]})
                self._sse({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": n}})
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        ptoks = len(re.findall(r"\w+|\W", json.dumps(body["messages"])))
        self._json({"choices": [{"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": ptoks, "completion_tokens": len(words)}})

    def _sse(self, o):
        self.wfile.write(b"data: " + json.dumps(o).encode() + b"\n\n")
        self.wfile.flush()

    def _json(self, o):
        b = json.dumps(o).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


def start_mock(port=0):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


# ----------------------------------------------------------------------------- main
RUNNERS = {"servelearn": run_servelearn, "ufh14_b1h": run_b1h, "ufh14_b4b": run_b4b,
           "degen_guard": run_degen, "toc_cmp15": run_toc}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="shrink n per task (smoke); marks n_requirement_met=false")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--degen-max-tokens", type=int, default=1024)
    ap.add_argument("--sl-max-tokens", type=int, default=2048)
    ap.add_argument("--servelearn-path", default="/content/ServeLearnBench")
    ap.add_argument("--servelearn-fingerprint", default="", help="expected fingerprint as a JSON object")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    sel = [t.strip() for t in args.tasks.split(",") if t.strip()]
    bad = [t for t in sel if t not in TASKS]
    if bad:
        sys.exit(f"unknown tasks: {bad}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    srv, endpoint = (start_mock() if args.dry_run else (None, args.endpoint))
    llm = LLM(endpoint, args.model, timeout=args.timeout)
    n = {t: (min(args.limit, MIN_N[t]) if args.limit else MIN_N[t]) for t in MIN_N}
    ctx = {"llm": llm, "args": args, "n": n, "concurrency": args.concurrency, "dry_run": args.dry_run,
           "limit": args.limit, "ckpt": lambda name: ckpt_for(out, name)}
    summary = {}
    for t in sel:
        t0 = time.time()
        res = RUNNERS[t](ctx)
        res.update(task=t, endpoint=endpoint, model=args.model, dry_run=args.dry_run,
                   n_requirement_met=(not args.limit and not args.dry_run) if t in MIN_N else None,
                   wall_s=round(time.time() - t0, 1), finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        if args.dry_run:
            res["EVIDENCE"] = "NONE: mock server + synthetic data (plumbing check)"
        tmp = out / (RECEIPTS[t] + ".tmp")
        tmp.write_text(json.dumps(res, indent=2))
        os.replace(tmp, out / RECEIPTS[t])
        summary[t] = res.get("verdict")
        print(f"{t}: {res.get('verdict')}  ({res['wall_s']}s)", flush=True)
    if srv:
        srv.shutdown()
    return summary


_CK = {}


def ckpt_for(out, name):
    key = (str(out), name)
    if key not in _CK:
        _CK[key] = Checkpoint(Path(out) / f"{name}.ckpt.jsonl")
    return _CK[key]


if __name__ == "__main__":
    main()
