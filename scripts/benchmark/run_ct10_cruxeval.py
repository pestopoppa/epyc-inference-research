"""CT-10: coder_escalation traffic audit + paired CRUXEval template/terseness A/B on warm :8083."""
import argparse
import glob
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import jinja2
from jinja2.ext import loopcontrols

D = "/mnt/raid0/llm/tmp/wave7_ct10"
EMBEDDED = f"{D}/qwen38_27b_embedded.jinja"
EPYC = "/mnt/raid0/llm/models/chat-templates/sha256/1443ea9ab4bb0a2663b1002a5d4baad970e9f0b2f42ca4ec12b4683838284551.jinja"
DATA = f"{D}/cruxeval_n80.json"
TAP = "/mnt/raid0/llm/tmp/inference_tap_events.jsonl"
SPRINT = "/mnt/raid0/llm/tmp/sprint_c_trajectories"
SERVING = "/mnt/raid0/llm/epyc-orchestrator/logs/serving_calls/serving_calls.jsonl"

ARMS = {
    "arm0_embedded": (EMBEDDED, {"enable_thinking": True}),
    "arm2_epyc_v1_med": (EPYC, {"enable_thinking": True, "reasoning_effort": "medium"}),
    "arm2_epyc_v1_terse": (EPYC, {"enable_thinking": True, "reasoning_effort": "low"}),
}


def guard_gemma(*vals):
    for v in vals:
        if v and "gemma" in str(v).lower():
            raise SystemExit(f"ZERO-GEMMA guard: refusing '{v}'")


# ---------------- Part 1: audit ----------------
def _iter_json_records(path, filter_substr="coder_escalation"):
    try:
        with open(path, errors="replace") as fh:
            if path.endswith(".json"):
                raw = fh.read()
                if filter_substr and filter_substr not in raw:
                    return
                try:
                    d = json.loads(raw)
                except ValueError:
                    return
                yield from (d if isinstance(d, list) else [d])
            else:
                for line in fh:
                    if filter_substr and filter_substr not in line:
                        continue
                    line = line.strip()
                    if line:
                        try:
                            yield json.loads(line)
                        except ValueError:
                            continue
    except OSError:
        return


def _is_ce(rec):
    return isinstance(rec, dict) and "coder_escalation" in json.dumps(
        {k: rec.get(k) for k in ("role", "role_name", "route", "model_role", "agent", "target_role", "tier", "request_role")
         if k in rec}, default=str)


def _classify(rec):
    out = rec.get("output") or rec.get("response") or rec.get("content") or rec.get("text") or ""
    if not out and isinstance(rec.get("result"), dict):
        r = rec["result"]
        out = r.get("text") or r.get("content") or ("tok" if (r.get("completion_tokens") or 0) > 0 else "")
    if not out and isinstance(rec.get("message"), dict):
        out = json.dumps(rec["message"].get("content") or "", default=str)
    if not isinstance(out, str):
        out = json.dumps(out, default=str)
    fin = rec.get("finish_reason") or rec.get("outcome") or rec.get("status") or ""
    ok = rec.get("ok")
    if ok is not None:
        completed = bool(ok)
    elif rec.get("event") in ("repl_tool_use", "turn_end", "final", "assistant_turn"):
        completed = True
    else:
        completed = str(fin).lower() in ("stop", "final", "ok", "completed", "success", "done", "length")
    return completed, not out.strip()


def _audit_tap(path):
    """ct13.py request_id aggregation pattern (fast pre-filtered scan)."""
    if not os.path.exists(path):
        return "missing"
    reqs = {}
    for e in _iter_json_records(path, filter_substr="coder_escalation"):
        rid = e.get("request_id")
        if not rid or not _is_ce(e):
            continue
        r = reqs.setdefault(rid, {"start": False, "end": False, "txt": 0})
        ev = e.get("event")
        if ev == "start":
            r["start"] = True
        elif ev == "end":
            r["end"] = True
        elif ev in ("chunk", "response"):
            r["txt"] += len((e.get("text") or "").strip())
    rows = [r for r in reqs.values() if r["start"] or r["end"] or r["txt"] > 0]
    done = [r for r in rows if r["end"]]
    blank = [r for r in done if r["txt"] == 0]
    return {"turns": len(rows), "completed": len(done), "blank": len(blank)}


def audit():
    res = {"sources": {}, "total": 0, "completed": 0, "blank": 0, "tap_completed": 0, "tap_blank": 0}
    tap_info = _audit_tap(TAP)
    res["sources"][TAP] = tap_info
    if isinstance(tap_info, dict):
        res["total"] += tap_info["turns"]
        res["completed"] += tap_info["completed"]
        res["blank"] += tap_info["blank"]
        res["tap_completed"] = tap_info["completed"]
        res["tap_blank"] = tap_info["blank"]

    if not os.path.exists(SERVING):
        res["sources"][SERVING] = "missing"
    else:
        n = c = 0
        for r in _iter_json_records(SERVING, filter_substr="coder_escalation"):
            if _is_ce(r):
                n += 1
                comp, _ = _classify(r)
                c += comp
        res["sources"][SERVING] = {"turns": n, "completed": c, "blank": None}
        res["total"] += n
        res["completed"] += c

    sprint_files = sorted(glob.glob(f"{SPRINT}/**/*.json*", recursive=True))
    if not sprint_files:
        res["sources"][SPRINT] = "missing"
    else:
        n = c = 0
        for s in sprint_files:
            for r in _iter_json_records(s, filter_substr="coder_escalation"):
                if _is_ce(r):
                    n += 1
                    comp, _ = _classify(r)
                    c += comp
        res["sources"][SPRINT] = {"files": len(sprint_files), "turns": n, "completed": c, "blank": None}
        res["total"] += n
        res["completed"] += c

    t = res["total"]
    res["ok_final_rate"] = res["completed"] / t if t else None
    res["blank_rate"] = (res["tap_blank"] / res["tap_completed"]) if res["tap_completed"] else None
    res["trigger_ge30_met"] = res["completed"] >= 30
    return res


# ---------------- templates ----------------
def _raise(msg):
    raise jinja2.TemplateError(msg)


def make_env():
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = lambda v, **k: json.dumps(v, ensure_ascii=False)
    env.globals["raise_exception"] = _raise
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env


def render(path, user_text, **ctx):
    with open(path) as fh:
        tpl = make_env().from_string(fh.read())
    return tpl.render(messages=[{"role": "user", "content": user_text}], add_generation_prompt=True,
                      tools=[], bos_token="", eos_token="<|im_end|>", **ctx)


def build_prompt(item):
    if item["task_type"] == "output":
        return ("You are given a Python function and an input. Predict the exact output of f on the input.\n\n"
                f"```python\n{item['code']}\n```\n\nInput: f({item['input']})\n\n"
                "Give the final answer as a Python literal on the last line, formatted `Answer: <literal>`.")
    return ("You are given a Python function and its output. Find an input such that f(input) gives that output.\n\n"
            f"```python\n{item['code']}\n```\n\nOutput: {item['output']}\n\n"
            "Give the final answer as the call arguments on the last line, formatted `Answer: <arguments>` "
            "(e.g. `Answer: [1, 2], 'x'`).")


# ---------------- extraction / scoring ----------------
def extract_answer(text):
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return ""
    text = text.strip()
    import re
    fences = re.findall(r"```(?:\w+)?\n?(.*?)```", text, re.DOTALL)
    if fences and "Answer:" not in text.split("```")[-1]:
        cand = fences[-1].strip()
    else:
        cand = text
    lines = [ln for ln in cand.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    m = None
    for ln in reversed(lines):
        m = re.search(r"Answer:\s*(.*)", ln)
        if m:
            cand = m.group(1)
            break
    else:
        cand = lines[-1]
    cand = cand.strip().strip("`").strip()
    m = re.match(r"assert\s+f\((.*)\)\s*==\s*(.*)$", cand)
    if m:
        cand = m.group(1) if getattr(extract_answer, "_input", False) else m.group(2)
    m = re.match(r"^f\((.*)\)$", cand)
    if m and getattr(extract_answer, "_input", False):
        cand = m.group(1)
    return cand.strip()


def extract_for(task_type, text):
    raw = text
    if "</think>" in raw:
        raw = raw.rsplit("</think>", 1)[1]
    import re
    m = None
    for ln in reversed([ln for ln in raw.strip().splitlines() if ln.strip()]):
        m = re.search(r"(?:Answer:|assert\s+)\s*(.*)", ln)
        if m:
            break
    cand = extract_answer(text)
    am = re.match(r"assert\s+f\((.*)\)\s*(?:==\s*(.*))?$", cand)
    if am:
        cand = am.group(1) if task_type == "input" else (am.group(2) or "")
    if task_type == "output":
        am = re.match(r"assert\s+f\(.*\)\s*==\s*(.*)$", cand)
        if am:
            cand = am.group(1)
    if task_type == "input":
        am = re.match(r"^f\((.*)\)$", cand)
        if am:
            cand = am.group(1)
    return cand.strip()


_RUNNER = r"""
import json, sys
spec = json.load(open(sys.argv[1]))
ns = {}
try:
    exec(spec["code"], ns)
    f = ns["f"]
    if spec["mode"] == "output":
        args = eval("(" + spec["input"] + ",)", {})
        got = f(*args)
        try:
            pred = eval(spec["pred"], {})
        except Exception:
            print("FAIL"); sys.exit(0)
        gold = eval(spec["output"], {})
        print("PASS" if (got == pred or pred == gold) and got == gold or got == pred else "FAIL")
    else:
        args = eval("(" + spec["pred"] + ",)", {})
        gold = eval(spec["output"], {})
        print("PASS" if f(*args) == gold else "FAIL")
except BaseException:
    print("FAIL")
"""


def score(item, pred, timeout=3):
    if not pred:
        return False
    spec = {"code": item["code"], "input": item["input"], "output": item["output"],
            "pred": pred, "mode": item["task_type"]}
    with tempfile.TemporaryDirectory() as td:
        sp = os.path.join(td, "spec.json")
        rp = os.path.join(td, "r.py")
        with open(sp, "w") as fh:
            json.dump(spec, fh)
        with open(rp, "w") as fh:
            fh.write(_RUNNER)
        try:
            p = subprocess.run([sys.executable, "-I", rp, sp], check=False, capture_output=True, text=True,
                               timeout=timeout, cwd=td)
        except subprocess.TimeoutExpired:
            return False
        return p.stdout.strip().endswith("PASS")


# ---------------- stats ----------------
def mcnemar(a, b):
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    n = a_only + b_only
    if n == 0:
        return a_only, b_only, 1.0
    k = min(a_only, b_only)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return a_only, b_only, min(1.0, 2 * p)


# ---------------- client ----------------
def call(base, prompt, n_predict):
    r = httpx.post(f"{base}/completion", trust_env=False, timeout=1800, json={
        "prompt": prompt, "stop": ["<|im_end|>"], "temperature": 0.0, "seed": 42,
        "n_predict": n_predict, "cache_prompt": True})
    r.raise_for_status()
    j = r.json()
    trunc = j.get("stop_type") == "limit" or bool(j.get("truncated")) and j.get("stop_type") != "eos"
    return {"content": j.get("content", ""), "tokens": j.get("tokens_predicted", 0),
            "finish_reason": "length" if trunc else "stop"}


def run_arm(arm, items, base, n_predict, conc):
    path, ctx = ARMS[arm]
    from concurrent.futures import ThreadPoolExecutor

    def one(it):
        out = call(base, render(path, build_prompt(it), **ctx), n_predict)
        txt = out["content"]
        pred = extract_for(it["task_type"], txt)
        think = txt.split("</think>")[0] if "</think>" in txt else (txt if "<think>" in txt else "")
        return {"id": it["id"], "task_type": it["task_type"], "correct": score(it, pred),
                "finish_reason": out["finish_reason"], "tokens": out["tokens"], "think_chars": len(think)}
    with ThreadPoolExecutor(max(1, conc)) as ex:
        return list(ex.map(one, items))


def summarize(rows):
    def blk(rs):
        if not rs:
            return {}
        comp = [r for r in rs if r["finish_reason"] != "length"]
        toks = [r["tokens"] for r in rs]
        return {"n": len(rs), "overall_accuracy": sum(r["correct"] for r in rs) / len(rs),
                "completed_only_accuracy": (sum(r["correct"] for r in comp) / len(comp)) if comp else None,
                "truncation_rate": 1 - len(comp) / len(rs), "mean_completion_tokens": statistics.mean(toks),
                "median_completion_tokens": statistics.median(toks),
                "mean_thinking_chars": statistics.mean(r["think_chars"] for r in rs)}
    return {"overall": blk(rows), "cruxeval_output": blk([r for r in rows if r["task_type"] == "output"]),
            "cruxeval_input": blk([r for r in rows if r["task_type"] == "input"])}


def verdict(flips, summ):
    t = summ.get("arm2_epyc_v1_terse", {}).get("overall", {})
    e = summ.get("arm0_embedded", {}).get("overall", {})
    f = flips.get("arm0_vs_arm2_terse")
    if not (t and e and f):
        return "CT-10 re-check: INCOMPLETE (need arm0 + arm2_terse)"
    d = t["overall_accuracy"] - e["overall_accuracy"]
    if f["p"] < 0.05 and d < 0:
        return f"CT-10 re-check: TERSE REGRESSES (delta={d:+.3f}, p={f['p']:.3f})"
    if f["p"] < 0.05 and d > 0:
        return f"CT-10 re-check: TERSE IMPROVES (delta={d:+.3f}, p={f['p']:.3f})"
    return f"CT-10 re-check: NO SIGNIFICANT DIFFERENCE (delta={d:+.3f}, p={f['p']:.3f})"


# ---------------- mock ----------------
class _Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"default_generation_settings": {"model": "mock-qwen"}, "model_path": "mock-qwen3.8-27b"})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._send({"content": "<think>\nok\n</think>\n\nAnswer: 1", "tokens_predicted": 12, "stop_type": "eos"})


def start_mock():
    srv = HTTPServer(("127.0.0.1", 0), _Mock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8083")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=900)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=f"{D}/ct10_results.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-audit", action="store_true")
    a = ap.parse_args(argv)
    arms = [x for x in a.arms.split(",") if x]
    guard_gemma(a.url, *arms)
    for x in arms:
        if x not in ARMS:
            raise SystemExit(f"unknown arm {x}")
    srv = None
    base = a.url
    if a.dry_run:
        srv, base = start_mock()
    try:
        props = httpx.get(f"{base}/props", trust_env=False, timeout=30).json()
        guard_gemma(json.dumps(props))
        with open(DATA) as fh:
            items = json.load(fh)
        if a.limit:
            items = items[:a.limit]
        res = {"audit": None if a.skip_audit else audit(), "props_model": props.get("model_path"),
               "max_tokens": a.max_tokens, "n": len(items), "arms": {}, "flips": {}}
        rows = {}
        for arm in arms:
            rows[arm] = run_arm(arm, items, base, a.max_tokens, a.concurrency)
            res["arms"][arm] = summarize(rows[arm])
        if "arm0_embedded" in rows:
            for o, key in (("arm2_epyc_v1_med", "arm0_vs_arm2_med"), ("arm2_epyc_v1_terse", "arm0_vs_arm2_terse")):
                if o in rows:
                    ao, bo, p = mcnemar([r["correct"] for r in rows["arm0_embedded"]], [r["correct"] for r in rows[o]])
                    res["flips"][key] = {"a_only": ao, "b_only": bo, "p": p}
        res["verdict"] = verdict(res["flips"], res["arms"])
        res["rows"] = rows
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)
        print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
        return res
    finally:
        if srv:
            srv.shutdown()


if __name__ == "__main__":
    main()
