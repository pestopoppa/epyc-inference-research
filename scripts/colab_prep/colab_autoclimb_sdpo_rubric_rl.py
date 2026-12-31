"""COLAB-AUTOCLIMB-SDPO-RUBRIC-RL-1: capped 4B AutoClimb rubric-RL pilot on Colab S4.

Compiler + verifier rubric reward (AST validity, clean execution, public + hidden unit-test
pass fraction, hygiene; dense partial credit + binary full-pass bonus) drives an AutoClimb
curriculum / rubric-weight progression combined with the promoted SDPO (lam=1) recipe
(EIR@7fbfde47b) under EIR@9cee56a7f stability gates (per-step reward variance, k1/k3 KL drift,
TAM discard counters, deletion ledger, exact CU burn).  Uniform r=16 LoRA on q/k/v/o.
TAM applies sampler-relative ratio and token-tail masking to the rubric policy gradient.
Rollout validity filters are tracked separately.
torch/peft/vllm/datasets are imported lazily; --dry-run is deterministic CPU with zero network/GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.colab_prep.colab_tilda_4b_self_distill import (
    RATIO_MODES,
    chosen_logprobs_chunked,
    sampler_digest,
    stability_grpo_loss,
    tilda_chunked_loss,
)
from scripts.colab_prep.s4_rl_promotion_gates import COVERAGE_K, coverage_boundary

TASK_ID = "COLAB-AUTOCLIMB-SDPO-RUBRIC-RL-1"
ARMS = ("base", "autoclimb_sdpo")
LORA_R, LORA_ALPHA = 16, 32
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
SDPO_LAM = 1.0
N_EVAL = 8
N_BOOT = 2000
STATE_MAX_AGE_SEC = 24 * 3600
SMOKE_TRAIN, SMOKE_EVAL = 20, 10
EXEC_TIMEOUT = 5.0
MARK = "@@AC_RESULT@@"

# Rubric weights per AutoClimb stage: syntax, exec, public, hidden, hygiene (each sums to 1).
STAGE_WEIGHTS = (
    {"syntax": 0.20, "exec": 0.20, "public": 0.30, "hidden": 0.10, "hygiene": 0.20},
    {"syntax": 0.10, "exec": 0.10, "public": 0.25, "hidden": 0.40, "hygiene": 0.15},
    {"syntax": 0.05, "exec": 0.05, "public": 0.20, "hidden": 0.60, "hygiene": 0.10},
)
FULL_PASS_BONUS = 1.0


# ----------------------------------------------------------------------------
# Tasks and train/eval-disjoint splits
# ----------------------------------------------------------------------------
def task_hash(task: dict) -> str:
    return hashlib.sha256(" ".join(task["text"].lower().split()).encode()).hexdigest()


def _t(name, text, ref, edge, wrong, pub, hid, diff):
    return {"entry": name, "text": text, "reference": ref, "edge_bug": edge, "wrong": wrong,
            "public_tests": pub, "hidden_tests": hid, "difficulty": diff}


def offline_tasks(n: int = 240) -> list[dict]:
    """Deterministic built-in verifiable tasks (8 templates x random constants)."""
    rng = random.Random(4242)
    out = []
    for i in range(n):
        k, m = rng.randint(2, 97), rng.randint(2, 9)
        f = f"f{i}"
        kind = i % 8
        if kind == 0:
            t = _t(f, f"Write {f}(x) returning x plus {k}.", f"def {f}(x):\n    return x + {k}\n",
                   f"def {f}(x):\n    return x + {k} if x >= 0 else x\n", f"def {f}(x):\n    return x\n",
                   [f"assert {f}(1) == {1 + k}"], [f"assert {f}(-5) == {k - 5}", f"assert {f}(0) == {k}"], 1)
        elif kind == 1:
            t = _t(f, f"Write {f}(xs) returning the sum of squares of the list xs, plus {k}.",
                   f"def {f}(xs):\n    return sum(v * v for v in xs) + {k}\n",
                   f"def {f}(xs):\n    return (sum(v * v for v in xs) + {k}) if xs else 0\n",
                   f"def {f}(xs):\n    return sum(xs)\n",
                   [f"assert {f}([1, 2]) == {5 + k}"], [f"assert {f}([]) == {k}", f"assert {f}([-3]) == {9 + k}"], 1)
        elif kind == 2:
            t = _t(f, f"Write {f}(s) counting the vowels (aeiou, case-insensitive) in s, plus {m}.",
                   f"def {f}(s):\n    return sum(c in 'aeiou' for c in s.lower()) + {m}\n",
                   f"def {f}(s):\n    return sum(c in 'aeiou' for c in s) + {m}\n",
                   f"def {f}(s):\n    return len(s)\n",
                   [f"assert {f}('abe') == {2 + m}"], [f"assert {f}('AEIOU') == {5 + m}", f"assert {f}('') == {m}"], 2)
        elif kind == 3:
            t = _t(f, f"Write {f}(s) reversing the order of the words in s (split on whitespace).",
                   f"def {f}(s):\n    return ' '.join(reversed(s.split()))\n",
                   f"def {f}(s):\n    return ' '.join(s.split(' ')[::-1])\n",
                   f"def {f}(s):\n    return s\n",
                   [f"assert {f}('a b c') == 'c b a'"], [f"assert {f}('') == ''", f"assert {f}('  a   b ') == 'b a'"], 2)
        elif kind == 4:
            t = _t(f, f"Write {f}(x) clamping x into the range [0, {k}].",
                   f"def {f}(x):\n    return max(0, min(x, {k}))\n",
                   f"def {f}(x):\n    return min(x, {k})\n", f"def {f}(x):\n    return x\n",
                   [f"assert {f}({k + 5}) == {k}"], [f"assert {f}(-1) == 0", f"assert {f}({k}) == {k}"], 2)
        elif kind == 5:
            t = _t(f, f"Write {f}(xs) returning the largest gap between adjacent sorted values of xs "
                      f"(0 if fewer than two values), multiplied by {m}.",
                   f"def {f}(xs):\n    s = sorted(xs)\n    return max((b - a for a, b in zip(s, s[1:])), default=0) * {m}\n",
                   f"def {f}(xs):\n    return max((abs(b - a) for a, b in zip(xs, xs[1:])), default=0) * {m}\n",
                   f"def {f}(xs):\n    return 0\n",
                   [f"assert {f}([1, 2, 5]) == {3 * m}"], [f"assert {f}([7]) == 0", f"assert {f}([9, 1, 5]) == {4 * m}"], 3)
        elif kind == 6:
            t = _t(f, f"Write {f}(n) returning the number of integers in 1..n divisible by {m} or {m + 1}.",
                   f"def {f}(n):\n    return sum(1 for v in range(1, n + 1) if v % {m} == 0 or v % {m + 1} == 0)\n",
                   f"def {f}(n):\n    if n == 0:\n        return 1\n    return sum(1 for v in range(1, n + 1) if v % {m} == 0 or v % {m + 1} == 0)\n",
                   f"def {f}(n):\n    return n // {m}\n",
                   [f"assert {f}(3 * {m}) == {sum(1 for v in range(1, 3 * m + 1) if v % m == 0 or v % (m + 1) == 0)}"],
                   [f"assert {f}(0) == 0", f"assert {f}({m}) == 1"], 3)
        else:
            t = _t(f, f"Write {f}(xs) returning the list xs with consecutive duplicates collapsed, "
                      f"then truncated to at most {m + 1} items.",
                   f"def {f}(xs):\n    out = []\n    for v in xs:\n        if not out or out[-1] != v:\n            out.append(v)\n    return out[:{m + 1}]\n",
                   f"def {f}(xs):\n    return list(dict.fromkeys(xs))[:{m + 1}]\n",
                   f"def {f}(xs):\n    return xs\n",
                   [f"assert {f}([1, 1, 2]) == [1, 2]"], [f"assert {f}([]) == []", f"assert {f}([1, 2, 1]) == [1, 2, 1]"], 3)
        t["task_id"] = f"offline/{i}"
        out.append(t)
    return out


def load_mbpp_tasks() -> list[dict]:
    """MBPP (HF datasets): public = first assert, hidden = remaining + challenge tests."""
    from datasets import load_dataset  # lazy
    out = []
    for split in ("train", "validation", "test", "prompt"):
        for r in load_dataset("google-research-datasets/mbpp", "full", split=split):
            tests = list(r["test_list"])
            m = re.search(r"def\s+(\w+)\s*\(", r["code"])
            if not tests or not m:
                continue
            setup = r.get("test_setup_code") or ""
            pub = ([setup] if setup else []) + tests[:1]
            out.append({"task_id": f"mbpp/{r['task_id']}", "entry": m.group(1),
                        "text": r["text"] + f" Your function must be named {m.group(1)}.",
                        "reference": r["code"], "public_tests": pub,
                        "hidden_tests": tests[1:] + list(r.get("challenge_test_list") or []),
                        "difficulty": 1 + min(2, len(r["code"]) // 200)})
    return out


def assert_disjoint(splits: dict[str, list[dict]]) -> None:
    hs = {k: [task_hash(x) for x in v] for k, v in splits.items()}
    for k, v in hs.items():
        if len(set(v)) != len(v):
            raise AssertionError(f"duplicate tasks inside split {k}")
    names = list(hs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if set(hs[a]) & set(hs[b]):
                raise AssertionError(f"splits {a}/{b} overlap")


def build_disjoint_splits(items, n_train, n_select, n_heldout) -> dict[str, list[dict]]:
    uniq = {}
    for it in items:
        uniq.setdefault(task_hash(it), it)
    need = n_train + n_select + n_heldout
    if len(uniq) < need:
        raise ValueError(f"only {len(uniq)} unique tasks, need {need}")
    order = [uniq[h] for h in sorted(uniq)]
    splits = {"heldout": order[:n_heldout], "selection": order[n_heldout:n_heldout + n_select],
              "train": order[n_heldout + n_select:need]}
    assert_disjoint(splits)
    return splits


# ----------------------------------------------------------------------------
# Sandboxed compiler + verifier rubric
# ----------------------------------------------------------------------------
_HARNESS = r'''
import json, sys, resource
resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
spec = json.load(open("spec.json"))
res = {"exec_ok": False, "public": [], "hidden": []}
ns = {"__name__": "sandboxed"}
try:
    exec(compile(open("sol.py").read(), "sol.py", "exec"), ns)
    res["exec_ok"] = True
except BaseException:
    pass
if res["exec_ok"]:
    for key in ("public", "hidden"):
        for t in spec[key]:
            try:
                exec(t, ns)
                res[key].append(True)
            except BaseException:
                res[key].append(False)
sys.stdout.write("\n@@AC_RESULT@@" + json.dumps(res) + "\n")
'''


def run_sandboxed(code: str, public: list[str], hidden: list[str], timeout: float = EXEC_TIMEOUT) -> dict:
    """Run candidate + tests in an isolated subprocess (own session, tmp cwd, rlimits, hard timeout)."""
    base = {"exec_ok": False, "public": [], "hidden": [], "timed_out": False}
    with tempfile.TemporaryDirectory(prefix="acsb_") as d:
        dp = Path(d)
        (dp / "sol.py").write_text(code)
        (dp / "spec.json").write_text(json.dumps({"public": public, "hidden": hidden}))
        (dp / "h.py").write_text(_HARNESS)
        with tempfile.TemporaryFile() as out:
            p = subprocess.Popen([sys.executable, "-I", "-B", "h.py"], cwd=d, stdin=subprocess.DEVNULL,
                                 stdout=out, stderr=subprocess.DEVNULL, start_new_session=True,
                                 env={"PATH": "/usr/bin:/bin", "HIP_VISIBLE_DEVICES": "-1",
                                      "CUDA_VISIBLE_DEVICES": ""})
            try:
                p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                base["timed_out"] = True
            finally:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
            if base["timed_out"]:
                return base
            out.seek(0)
            text = out.read(1 << 20).decode("utf-8", errors="replace")
    if MARK not in text:
        return base
    try:
        return {**base, **json.loads(text.rsplit(MARK, 1)[1].strip())}
    except ValueError:
        return base


def hygiene_score(code: str) -> float:
    """Format rubric in [0,1]: no tabs, lines <= 100, no debug print / bare except, trailing newline."""
    lines = code.splitlines() or [""]
    checks = ["\t" not in code, all(len(x) <= 100 for x in lines),
              not re.search(r"^\s*print\(", code, re.M), not re.search(r"except\s*:", code),
              code.endswith("\n") or len(lines) == 1, all(x == x.rstrip() for x in lines)]
    return sum(checks) / len(checks)


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip("\n") + "\n"


def stage_weights(stage: int) -> dict:
    return STAGE_WEIGHTS[max(0, min(stage, len(STAGE_WEIGHTS) - 1))]


def score_code(code: str, task: dict, stage: int = 1, timeout: float = EXEC_TIMEOUT) -> dict:
    """Dense rubric reward in [0, 1] + binary full-pass bonus.  Syntax failure scores exactly 0."""
    try:
        import ast
        ast.parse(code)
        syntax = True
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        syntax = False
    w = stage_weights(stage)
    r = {"syntax": syntax, "exec": False, "public_frac": 0.0, "hidden_frac": 0.0, "hygiene": 0.0,
         "timed_out": False, "full_pass": False}
    if syntax:
        run = run_sandboxed(code, task["public_tests"], task["hidden_tests"], timeout)
        r["exec"], r["timed_out"] = bool(run["exec_ok"]), bool(run["timed_out"])
        r["public_frac"] = (sum(run["public"]) / len(task["public_tests"])) if run["public"] else 0.0
        r["hidden_frac"] = (sum(run["hidden"]) / len(task["hidden_tests"])) if run["hidden"] else 0.0
        r["hygiene"] = hygiene_score(code)
        if not task["hidden_tests"] and run["exec_ok"]:
            r["hidden_frac"] = r["public_frac"]
        r["full_pass"] = bool(run["exec_ok"] and r["public_frac"] == 1.0 and r["hidden_frac"] == 1.0)
    dense = (w["syntax"] * syntax + w["exec"] * r["exec"] + w["public"] * r["public_frac"]
             + w["hidden"] * r["hidden_frac"] + w["hygiene"] * r["hygiene"] * r["exec"])
    r["dense"] = dense
    r["reward"] = dense + (FULL_PASS_BONUS if r["full_pass"] else 0.0)
    return r


def score_many(pairs: list[tuple[str, dict]], stage: int = 1, workers: int = 8) -> list[dict]:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda p: score_code(p[0], p[1], stage), pairs))


# ----------------------------------------------------------------------------
# AutoClimb curriculum / rubric progression
# ----------------------------------------------------------------------------
def curriculum_pool(items: list[dict], stage: int) -> list[dict]:
    pool = [t for t in items if t.get("difficulty", 1) <= stage + 1]
    return pool or list(items)


def advance_stage(stage: int, recent_full_pass: list[float], threshold: float = 0.6,
                  window: int = 4, max_stage: int = len(STAGE_WEIGHTS) - 1) -> int:
    """Climb a rung when the rolling full-pass rate over `window` steps clears `threshold`."""
    if stage < max_stage and len(recent_full_pass) >= window and \
            sum(recent_full_pass[-window:]) / window >= threshold:
        return stage + 1
    return stage


# ----------------------------------------------------------------------------
# Stability telemetry (EIR@9cee56a7f gates)
# ----------------------------------------------------------------------------
def kl_k1_k3(student_lp, ref_lp) -> tuple[float, float]:
    """Monte-Carlo KL(student||ref) estimators over sampled tokens: k1 = mean(s-r); k3 = mean(e^d-d-1), d=r-s."""
    s, r = np.asarray(student_lp, float), np.asarray(ref_lp, float)
    if s.size == 0:
        return 0.0, 0.0
    d = r - s
    return float(np.mean(-d)), float(np.mean(np.exp(d) - d - 1.0))


class Telemetry:
    def __init__(self, cu_per_hour: float = 1.0):
        self.cu_per_hour = cu_per_hour
        self.steps: list[dict] = []
        self.tam = {"groups": 0, "rollouts": 0, "zero_variance_group": 0,
                    "truncated_rollout": 0, "invalid_extraction": 0}
        self.ledger: list[dict] = []
        self.elapsed_sec = 0.0

    def delete(self, step, task_id, kind, n=1):
        self.tam[kind] += n
        if len(self.ledger) < 20000:
            self.ledger.append({"step": step, "task_id": task_id, "kind": kind, "n": n})

    def record_step(self, step, stage, group_rewards, k1, k3, loss, step_sec, full_pass_rate):
        var = [float(np.var(g)) for g in group_rewards if len(g)]
        self.elapsed_sec += step_sec
        self.steps.append({"step": step, "stage": stage, "reward_mean": float(np.mean([np.mean(g) for g in group_rewards])) if group_rewards else 0.0,
                           "reward_var": float(np.mean(var)) if var else 0.0, "k1": k1, "k3": k3,
                           "loss": loss, "step_sec": step_sec, "full_pass_rate": full_pass_rate,
                           "cu_burn": self.cu_burn})

    @property
    def cu_burn(self) -> float:
        return self.elapsed_sec / 3600.0 * self.cu_per_hour

    def to_dict(self) -> dict:
        return {"cu_per_hour": self.cu_per_hour, "steps": self.steps, "tam": self.tam,
                "ledger": self.ledger, "elapsed_sec": self.elapsed_sec, "cu_burn": self.cu_burn}

    @classmethod
    def from_dict(cls, d: dict) -> "Telemetry":
        t = cls(d.get("cu_per_hour", 1.0))
        t.steps, t.tam, t.ledger, t.elapsed_sec = d["steps"], d["tam"], d["ledger"], d["elapsed_sec"]
        return t


def stability_gates(t: Telemetry, k3_max: float = 0.5, max_discard_frac: float = 0.9,
                    budget_g4h: float = 6.0) -> dict:
    steps = t.steps
    vals = [v for s in steps for v in (s["reward_var"], s["k1"], s["k3"], s["loss"], s["reward_mean"])]
    finite = bool(steps) and all(math.isfinite(v) for v in vals)
    discard = (t.tam["zero_variance_group"] / t.tam["groups"]) if t.tam["groups"] else 0.0
    g = {"finite": finite,
         "k3_within_limit": finite and max(s["k3"] for s in steps) <= k3_max,
         "reward_variance_alive": finite and any(s["reward_var"] > 0 for s in steps),
         "discard_fraction_ok": discard <= max_discard_frac,
         "cu_within_budget": t.elapsed_sec / 3600.0 <= budget_g4h,
         "ledger_consistent": sum(e["n"] for e in t.ledger if e["kind"] == "zero_variance_group")
         == t.tam["zero_variance_group"] or len(t.ledger) >= 20000}
    g["passed"] = all(g.values())
    g["discard_fraction"] = discard
    return g


# ----------------------------------------------------------------------------
# Deterministic simulated policy (dry-run)
# ----------------------------------------------------------------------------
def _probs(arm: str, difficulty: int, progress: float) -> list[float]:
    lift = 0.30 * progress if arm == "autoclimb_sdpo" else 0.0
    full = max(0.05, (0.45 if arm == "base" else 0.62) + lift - 0.10 * (difficulty - 1))
    syn = 0.10 if arm == "base" else 0.05
    edge, wrong = 0.5 * (1 - full - syn), 0.5 * (1 - full - syn)
    return [full, edge, wrong, syn]


def simulate_completion(task: dict, arm: str, idx: int, progress: float = 1.0) -> str:
    rng = random.Random(f"{arm}|{task['task_id']}|{idx}|{round(progress, 3)}")
    u, acc = rng.random(), 0.0
    kind = 3
    for i, p in enumerate(_probs(arm, task.get("difficulty", 1), progress)):
        acc += p
        if u < acc:
            kind = i
            break
    code = [task["reference"], task["edge_bug"], task["wrong"], task["reference"] + "def (:\n"][kind]
    if kind == 0 and rng.random() < 0.25:
        code = code.replace("    ", "\t", 1)  # still correct, hygiene penalty
    return f"```python\n{code}```"


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def pass_at_k(n: int, c: int, k: int) -> float:
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap_ci(a, b, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = np.random.RandomState(seed).randint(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return {"delta": float(d.mean()), "ci_lo": float(np.percentile(m, 2.5)),
            "ci_hi": float(np.percentile(m, 97.5)), "n_items": int(len(d)), "n_boot": n_boot}


def mcnemar_exact(b: int, c: int) -> dict:
    m = b + c
    if m == 0:
        return {"p_exact": 1.0, "discordant": 0, "b": b, "c": c}
    tail = sum(math.comb(m, i) for i in range(min(b, c) + 1)) / 2.0 ** m
    return {"p_exact": float(min(1.0, 2 * tail)), "discordant": m, "b": b, "c": c}


def eval_metrics(succ: dict[str, list[list[int]]], n: int = N_EVAL, n_boot: int = N_BOOT) -> dict:
    """succ[arm][task] = n 0/1 outcomes.  Held-out task success = full pass of a sample."""
    out = {"arms": {}}
    for arm, rows in succ.items():
        c = [sum(r) for r in rows]
        out["arms"][arm] = {"n_tasks": len(rows), "n_samples": n,
                            "task_success": float(np.mean([x / n for x in c])) if c else 0.0,
                            "pass@1": float(np.mean([pass_at_k(n, x, 1) for x in c])) if c else 0.0,
                            "pass@8": float(np.mean([pass_at_k(n, x, 8) for x in c])) if c else 0.0}
    if "base" in succ and "autoclimb_sdpo" in succ and len(succ["base"]) == len(succ["autoclimb_sdpo"]):
        b, t = succ["base"], succ["autoclimb_sdpo"]
        out["paired"] = {
            "pass@1_delta": paired_bootstrap_ci([sum(r) / n for r in t], [sum(r) / n for r in b], n_boot),
            "pass@8_delta": paired_bootstrap_ci([pass_at_k(n, sum(r), 8) for r in t],
                                                [pass_at_k(n, sum(r), 8) for r in b], n_boot),
            "mcnemar_sample0": mcnemar_exact(sum(1 for x, y in zip(b, t) if x[0] and not y[0]),
                                             sum(1 for x, y in zip(b, t) if y[0] and not x[0]))}
    return out


# ----------------------------------------------------------------------------
# GGUF v3 LoRA writer / verifier (pure Python)
# ----------------------------------------------------------------------------
GGUF_MAGIC, GGUF_VERSION, GGUF_ALIGN = b"GGUF", 3, 32
_PROJ_TO_GGUF = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output"}


def _gstr(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf_lora(path: Path, tensors: dict[str, np.ndarray], alpha: float = float(LORA_ALPHA),
                    arch: str = "qwen3") -> str:
    """tensors: GGUF names (blk.N.attn_q.weight.lora_a/b) -> float arrays; stored F16, ggml dim order."""
    kv = [("general.architecture", 8, _gstr(arch)), ("general.type", 8, _gstr("adapter")),
          ("adapter.type", 8, _gstr("lora")), ("adapter.lora.alpha", 6, struct.pack("<f", alpha))]
    head = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv))
    for k, t, v in kv:
        head += _gstr(k) + struct.pack("<I", t) + v
    infos, blobs, off = b"", [], 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name], dtype="<f2")
        infos += _gstr(name) + struct.pack("<I", arr.ndim) + b"".join(
            struct.pack("<Q", d) for d in reversed(arr.shape)) + struct.pack("<IQ", 1, off)
        raw = arr.tobytes()
        pad = (-len(raw)) % GGUF_ALIGN
        blobs.append(raw + b"\0" * pad)
        off += len(raw) + pad
    pre = head + infos
    pre += b"\0" * ((-len(pre)) % GGUF_ALIGN)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pre + b"".join(blobs))
    return sha256_file(path)


def verify_gguf_lora(path: Path) -> dict:
    """Parse header + tensor table; raise on bad magic/version/offsets/truncation."""
    buf = Path(path).read_bytes()
    if buf[:4] != GGUF_MAGIC:
        raise ValueError("bad GGUF magic")
    version, n_t, n_kv = struct.unpack_from("<IQQ", buf, 4)
    if version != 3:
        raise ValueError(f"unsupported GGUF version {version}")
    pos = 24

    def rstr():
        nonlocal pos
        (ln,) = struct.unpack_from("<Q", buf, pos)
        s = buf[pos + 8:pos + 8 + ln].decode()
        pos += 8 + ln
        return s
    meta = {}
    for _ in range(n_kv):
        k = rstr()
        (t,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        if t == 8:
            meta[k] = rstr()
        elif t == 6:
            (meta[k],) = struct.unpack_from("<f", buf, pos)
            pos += 4
        else:
            raise ValueError(f"unexpected kv type {t}")
    names, tinfo = [], []
    for _ in range(n_t):
        nm = rstr()
        (nd,) = struct.unpack_from("<I", buf, pos)
        dims = struct.unpack_from(f"<{nd}Q", buf, pos + 4)
        ty, off = struct.unpack_from("<IQ", buf, pos + 4 + 8 * nd)
        pos += 4 + 8 * nd + 12
        names.append(nm)
        tinfo.append((nm, dims, ty, off))
    data0 = pos + ((-pos) % GGUF_ALIGN)
    for nm, dims, ty, off in tinfo:
        if ty != 1 or off % GGUF_ALIGN or data0 + off + 2 * math.prod(dims) > len(buf):
            raise ValueError(f"bad tensor {nm}")
    if meta.get("general.type") != "adapter" or meta.get("adapter.type") != "lora":
        raise ValueError("not a LoRA adapter GGUF")
    return {"version": version, "n_tensors": n_t, "tensor_names": names, "meta": meta,
            "r": min(min(d) for _, d, _, _ in tinfo) if tinfo else 0}


def peft_to_gguf_tensors(safetensors_path: str) -> dict[str, np.ndarray]:
    from safetensors.numpy import load_file  # lazy
    out = {}
    for k, v in load_file(safetensors_path).items():
        m = re.search(r"layers\.(\d+)\.self_attn\.(\w+)\.lora_([AB])\.weight", k)
        if m and m.group(2) in _PROJ_TO_GGUF:
            out[f"blk.{m.group(1)}.{_PROJ_TO_GGUF[m.group(2)]}.weight.lora_{m.group(3).lower()}"] = v
    if not out:
        raise ValueError("no q/k/v/o LoRA tensors found")
    return out


def synthetic_lora_tensors(seed: int = 0, layers: int = 2, hidden: int = 64) -> dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)
    out = {}
    for L in range(layers):
        for g in _PROJ_TO_GGUF.values():
            out[f"blk.{L}.{g}.weight.lora_a"] = rng.randn(LORA_R, hidden).astype(np.float32) * 0.02
            out[f"blk.{L}.{g}.weight.lora_b"] = rng.randn(hidden, LORA_R).astype(np.float32) * 0.02
    return out


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def export(out_dir: Path, out_tar: str | None, receipt: dict, tensors: dict | None) -> str | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if tensors:
        receipt["gguf_lora"] = {"sha256": write_gguf_lora(out_dir / "autoclimb_sdpo_lora.gguf", tensors),
                                **{k: v for k, v in verify_gguf_lora(out_dir / "autoclimb_sdpo_lora.gguf").items()
                                   if k != "tensor_names"}}
    (out_dir / "eval_receipt.json").write_text(json.dumps(receipt, indent=1, default=str))
    archive = Path(out_tar).resolve() if out_tar else None
    files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS"
                   and p.resolve() != archive)
    (out_dir / "SHA256SUMS").write_text("".join(f"{sha256_file(p)}  {p.relative_to(out_dir)}\n" for p in files))
    if not out_tar:
        return None
    out = Path(out_tar)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tf:
        for p in files + [out_dir / "SHA256SUMS"]:
            tf.add(p, arcname=p.relative_to(out_dir).as_posix())
    return str(out)


def verify_sums(out_dir: Path) -> bool:
    for line in (out_dir / "SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ", 1)
        if sha256_file(out_dir / name) != h:
            return False
    g = out_dir / "autoclimb_sdpo_lora.gguf"
    if g.exists():
        verify_gguf_lora(g)
    return True


# ----------------------------------------------------------------------------
# Drive checkpoint / resume
# ----------------------------------------------------------------------------
def save_state(drive_dir: Path | None, state: dict) -> None:
    if drive_dir is None:
        return
    drive_dir.mkdir(parents=True, exist_ok=True)
    state = {**state, "task": TASK_ID, "saved_at": time.time()}
    fd, tmp = tempfile.mkstemp(dir=drive_dir, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(state, f, default=str)
    os.replace(tmp, drive_dir / "state.json")


def load_state(drive_dir: Path | None, max_age_sec: float = STATE_MAX_AGE_SEC) -> dict | None:
    p = None if drive_dir is None else drive_dir / "state.json"
    if p is None or not p.exists():
        return None
    st = json.loads(p.read_text())
    if st.get("task") != TASK_ID or time.time() - st.get("saved_at", 0) > max_age_sec:
        return None
    return st


# ----------------------------------------------------------------------------
# Trainers: common loop + dry (simulated) + torch (real SDPO lam=1 + rubric GRPO)
# ----------------------------------------------------------------------------
def prompt_for(task: dict) -> str:
    return (f"{task['text']}\nIt must satisfy: {task['public_tests'][-1]}\n"
            "Reply with a single ```python code block.")


class DryTrainer:
    def __init__(self, steps: int):
        self.steps = steps

    def rollouts(self, batch, group_size, step):
        prog = step / max(1, self.steps)
        return [[{"text": simulate_completion(t, "autoclimb_sdpo", step * 1000 + g, prog), "finished": True}
                 for g in range(group_size)] for t in batch]

    def update(self, batch, rolls, rewards, masks, step):
        k3 = 0.002 * (step + 1)
        return {"k1": k3, "k3": k3, "loss": 1.0 / (step + 1), "step_sec": 1.0}


def pick_batch(pool, step, batch_items, seed):
    rng = random.Random(seed * 1_000_003 + step)
    return [pool[rng.randrange(len(pool))] for _ in range(batch_items)]


def train_loop(trainer, train_items, steps, tele: Telemetry, ts: dict, batch_items=4, group_size=4,
               seed=0, stop_at=None, on_step=None, cu_cap_sec: float | None = None):
    """ts: resumable {"next_step", "stage", "recent"}.  Mutates tele/ts."""
    end = steps if stop_at is None else min(steps, stop_at)
    while ts["next_step"] < end:
        step = ts["next_step"]
        if cu_cap_sec is not None and tele.elapsed_sec >= cu_cap_sec:
            ts["halted"] = "cu_cap"
            break
        t0 = time.time()
        batch = pick_batch(curriculum_pool(train_items, ts["stage"]), step, batch_items, seed)
        rolls = trainer.rollouts(batch, group_size, step)
        flat = [(extract_code(r["text"]), t) for t, g in zip(batch, rolls) for r in g]
        scored = score_many(flat, ts["stage"])
        rewards, masks, fps = [], [], []
        for bi, (t, g) in enumerate(zip(batch, rolls)):
            sc = scored[bi * group_size:(bi + 1) * group_size]
            rw = [s["reward"] for s in sc]
            rewards.append(rw)
            fps.extend(float(s["full_pass"]) for s in sc)
            tele.tam["groups"] += 1
            tele.tam["rollouts"] += len(g)
            m = [1] * len(g)
            for j, (r, s) in enumerate(zip(g, sc)):
                if not r.get("finished", True):
                    m[j] = 0
                    tele.delete(step, t["task_id"], "truncated_rollout")
                elif not s["syntax"] and "```" not in r["text"]:
                    m[j] = 0
                    tele.delete(step, t["task_id"], "invalid_extraction")
            if float(np.var(rw)) == 0.0:
                m = [0] * len(g)
                tele.delete(step, t["task_id"], "zero_variance_group", 1)
            masks.append(m)
        upd = trainer.update(batch, rolls, rewards, masks, step)
        fp = float(np.mean(fps)) if fps else 0.0
        ts["recent"].append(fp)
        tele.record_step(step, ts["stage"], rewards, upd["k1"], upd["k3"], upd["loss"],
                         upd.get("step_sec", time.time() - t0), fp)
        if "sampler_ledger" in upd:
            tele.steps[-1].update(sampler_ledger=upd["sampler_ledger"], sampler_digests=upd["sampler_digests"])
        ts["stage"] = advance_stage(ts["stage"], ts["recent"])
        ts["next_step"] = step + 1
        if on_step:
            on_step(ts, tele)
    return ts


class TorchTrainer:  # pragma: no cover - needs GPU
    def __init__(self, args, adapter_dir: Path | None = None):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.args = torch, args
        self.tok = AutoTokenizer.from_pretrained(args.model)
        self.tok.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map={"": 0})
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        torch.manual_seed(args.seed)
        if adapter_dir and (adapter_dir / "adapter_config.json").exists():
            self.model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=True)
        else:
            self.model = get_peft_model(base, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
                                                         task_type="CAUSAL_LM", target_modules=list(TARGET_MODULES)))
        for p in self.model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=args.lr, weight_decay=0.0)

    def load_opt(self, path: Path):
        if path.exists():
            self.opt.load_state_dict(self.torch.load(path))

    def save(self, drive: Path):
        self.model.save_pretrained(str(drive / "adapter"))
        self.torch.save(self.opt.state_dict(), drive / "opt.pt")

    def _chat(self, task, hint=None):
        c = prompt_for(task)
        if hint:  # privileged verifier view (reference solution) for the SDPO teacher only
            c += f"\n\n(Privileged reference solution, never mention it:\n{hint})"
        return self.tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    def rollouts(self, batch, group_size, step):
        from transformers import GenerationConfig

        torch = self.torch
        enc = self.tok([self._chat(t) for t in batch], return_tensors="pt", padding=True).to("cuda")
        seed = self.args.seed * 100003 + step
        torch.manual_seed(seed)
        self.model.eval()
        with torch.no_grad():
            gen_cfg = GenerationConfig(
                do_sample=True, temperature=1.0, top_p=0.95, top_k=0, use_cache=True,
                max_new_tokens=self.args.max_new_tokens, num_return_sequences=group_size,
                pad_token_id=self.tok.pad_token_id,
                eos_token_id=self.model.generation_config.eos_token_id,
            )
            out = self.model.generate(**enc, generation_config=gen_cfg)
        P, res = enc.input_ids.shape[1], []
        eos = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
        checkpoint = hashlib.sha256()
        checkpoint.update(json.dumps([self.args.model, getattr(self.model.config, "_commit_hash", None)]).encode())
        for name, param in sorted(self.model.named_parameters()):
            if param.requires_grad:
                checkpoint.update(json.dumps([name, list(param.shape), str(param.dtype)]).encode())
                checkpoint.update(param.detach().cpu().float().numpy().tobytes())
        checkpoint_id = checkpoint.hexdigest()
        rows = out[:, P:].tolist()
        for bi in range(len(batch)):
            g = []
            prompt = enc.input_ids[bi][enc.attention_mask[bi].bool()].unsqueeze(0)
            for index in range(bi * group_size, (bi + 1) * group_size):
                row = rows[index]
                fin = next((i for i, x in enumerate(row) if x in eos), None)
                ids = row if fin is None else row[:fin + 1]
                identity = (checkpoint_id, f"{seed}:{index}")
                with torch.no_grad():
                    hidden, comp = self._hidden(prompt, ids, False)
                    chosen, entropy = sampler_statistics(self.model.base_model.model.lm_head, hidden, comp)
                g.append({"ids": ids, "prompt": prompt, "finished": fin is not None,
                          "text": self.tok.decode(ids, skip_special_tokens=True),
                          "identity": identity, "sampler": (chosen, entropy),
                          "digest": sampler_digest(*identity, prompt[0].tolist(), ids, chosen, entropy)})
            res.append(g)
        return res

    def _hidden(self, prompt, ids, grad):
        torch = self.torch
        comp = torch.tensor([ids], dtype=torch.long, device=prompt.device)
        self.model.train(grad)
        with torch.set_grad_enabled(grad):
            h = self.model.base_model.model.model(input_ids=torch.cat([prompt, comp], 1), use_cache=False)
            h = h.last_hidden_state[0, prompt.shape[1] - 1:prompt.shape[1] - 1 + comp.shape[1]]
        return h, comp[0]

    def update(self, batch, rolls, rewards, masks, step):
        torch = self.torch
        lm_head = self.model.base_model.model.lm_head
        self.opt.zero_grad(set_to_none=True)
        k1s, k3s, total, sampler_ledger = [], [], 0.0, {}
        for task, group, group_rewards, mask in zip(batch, rolls, rewards, masks, strict=True):
            sdpo_rows = [(r, reward) for r, reward in zip(group, group_rewards, strict=True)
                         if r.get("finished", True) and r["ids"]]
            retained = [(r, reward) for r, reward, keep in zip(group, group_rewards, mask, strict=True)
                        if keep and r["ids"]]
            if not sdpo_rows and not retained:
                continue
            active = retained if retained else sdpo_rows
            teacher_prompt = self.tok(self._chat(task, hint=task["reference"]),
                                      return_tensors="pt").input_ids.to(active[0][0]["prompt"].device)
            learner_rows, identities, records, digests = [], [], [], []
            distillation = 0.0
            retained_set = {id(r) for r, _ in retained}
            for r, _ in active:
                prompt = r["prompt"]
                with torch.no_grad():
                    ht, _ = self._hidden(teacher_prompt, r["ids"], False)
                    with self.model.disable_adapter():
                        hr, comp = self._hidden(prompt, r["ids"], False)
                        ref_lp = chosen_logprobs_chunked(lm_head, hr, comp)
                hs, comp = self._hidden(prompt, r["ids"], True)
                sd = tilda_chunked_loss(lm_head, hs, ht, None, SDPO_LAM) / len(r["ids"])
                distillation = distillation + sd / len(group)
                s_lp = chosen_logprobs_chunked(lm_head, hs, comp)
                if id(r) in retained_set:
                    learner_rows.append(s_lp)
                    identities.append((*r["identity"], prompt[0].tolist(), comp.tolist()))
                    records.append(r["sampler"])
                    digests.append(r["digest"])
                k1, k3 = kl_k1_k3(s_lp.detach().cpu().float().numpy(), ref_lp.cpu().float().numpy())
                k1s.append(k1)
                k3s.append(k3)
            pg = 0.0
            if len(learner_rows) >= 2 and float(np.var([reward for _, reward in retained])) > 0.0:
                pg, ledger = stability_grpo_loss(
                    learner_rows, learner_rows[0].new_tensor([reward for _, reward in retained]),
                    records, identities, digests, mode=self.args.ratio_mode,
                    kl=self.args.sampler_kl, beta=self.args.sampler_kl_beta)
                for key, value in ledger.items():
                    sampler_ledger[key] = sampler_ledger.get(key, 0) + value
            loss = (distillation + self.args.pg_coef * pg) / len(batch)
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
        self.opt.step()
        return {"k1": float(np.mean(k1s)) if k1s else 0.0, "k3": float(np.mean(k3s)) if k3s else 0.0,
                "loss": total, "sampler_ledger": sampler_ledger,
                "sampler_digests": [r["digest"] for group in rolls for r in group]}


def sampler_statistics(lm_head, hidden, tokens, chunk_tokens=128):
    chosen, entropy = [], []
    for start in range(0, len(tokens), chunk_tokens):
        sl = slice(start, start + chunk_tokens)
        lp = lm_head(hidden[sl]).float().log_softmax(-1)
        chosen.extend(lp.gather(-1, tokens[sl, None]).flatten().tolist())
        entropy.extend((-(lp.exp() * lp).sum(-1)).tolist())
    return chosen, entropy


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def eval_arm_dry(arm: str, held: list[dict], n: int = N_EVAL) -> list[list[int]]:
    pairs = [(extract_code(simulate_completion(t, arm, i)), t) for t in held for i in range(n)]
    sc = score_many(pairs, stage=1)
    return [[int(s["full_pass"]) for s in sc[j * n:(j + 1) * n]] for j in range(len(held))]


def eval_arms_vllm(args, held, adapters, n):  # pragma: no cover
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [tok.apply_chat_template([{"role": "user", "content": prompt_for(t)}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) for t in held]
    major, _ = torch.cuda.get_device_capability(0)
    llm = LLM(model=args.model, dtype="bfloat16", max_num_seqs=512, enable_lora=any(adapters.values()),
              max_lora_rank=LORA_R, enable_prefix_caching=True, enforce_eager=(major >= 10),
              gpu_memory_utilization=0.88, max_model_len=4096)
    sp = SamplingParams(n=n, temperature=0.7, top_p=0.95, max_tokens=args.max_new_tokens, seed=42)
    for arm, adapter in adapters.items():
        request = LoRARequest("ac", 1, str(adapter)) if adapter else None
        outs = llm.generate(prompts, sp, lora_request=request)
        if len(outs) != len(held) or any(len(row.outputs) != n for row in outs):
            raise ValueError(f"incomplete vLLM evaluation for {arm}")
        pairs = [(extract_code(o.text), t) for t, r in zip(held, outs) for o in r.outputs]
        scored = score_many(pairs, stage=1)
        yield arm, [[int(s["full_pass"]) for s in scored[j * n:(j + 1) * n]] for j in range(len(held))]


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def resolve_sizes(args) -> tuple[int, int, int, int]:
    if args.smoke:
        return SMOKE_TRAIN, 8, SMOKE_EVAL, min(args.steps, 6)
    return args.n_train, args.n_select, args.n_heldout, args.steps


def smoke_gate(receipt: dict) -> dict:
    sp = receipt["split_sizes"]
    ok = (sp["train"] == SMOKE_TRAIN and sp["heldout"] == SMOKE_EVAL
          and receipt["stability"]["passed"]
          and receipt.get("coverage", {}).get("passed", True)
          and all(a["n_tasks"] == SMOKE_EVAL for a in receipt["eval"]["arms"].values()))
    return {"train": sp["train"], "eval": sp["heldout"], "gate": "20/10", "passed": bool(ok)}


def load_merge(path) -> dict:
    if not path:
        return {}
    d = json.loads(Path(path).read_text())
    return d.get("succ", d)


def run(args) -> dict:
    drive = Path(args.drive_dir) if args.drive_dir else None
    out_dir = Path(args.out_dir or tempfile.mkdtemp(prefix="autoclimb_out_"))
    n_train, n_sel, n_held, steps = resolve_sizes(args)
    tasks = offline_tasks(max(240, n_train + n_sel + n_held)) if args.dry_run else load_mbpp_tasks()
    splits = build_disjoint_splits(tasks, n_train, n_sel, n_held)
    wanted = args.only_arms or set(ARMS)
    saved = load_state(drive) or {}
    succ = {**saved.get("succ", {}), **load_merge(args.merge_results)}
    n_eval = N_EVAL if args.dry_run else max(COVERAGE_K)
    for arm, rows in succ.items():
        if len(rows) != n_held or any(len(row) != n_eval for row in rows):
            raise ValueError(f"incompatible evaluation draw budget or split for {arm}")
    tele = Telemetry.from_dict(saved["telemetry"]) if "telemetry" in saved else Telemetry(args.cu_per_hour)
    ts = saved.get("train") or {"next_step": 0, "stage": 0, "recent": []}
    adapter = None if args.dry_run else (drive or out_dir) / "adapter"
    if "autoclimb_sdpo" in wanted and "autoclimb_sdpo" not in succ:
        trainer = DryTrainer(steps) if args.dry_run else TorchTrainer(args, drive / "adapter" if drive else None)
        if not args.dry_run and drive:
            trainer.load_opt(drive / "opt.pt")

        def on_step(ts_, tele_):
            if not args.dry_run and drive:
                if ts_["next_step"] % args.save_every:
                    return
                trainer.save(drive)
            save_state(drive, {"succ": succ, "telemetry": tele_.to_dict(), "train": ts_})
        train_loop(trainer, splits["train"], steps, tele, ts, args.batch_items, args.group_size, args.seed,
                   args.stop_at, on_step, cu_cap_sec=args.budget_g4h * 3600)
        if not args.dry_run:
            if drive:
                trainer.save(drive)
                save_state(drive, {"succ": succ, "telemetry": tele.to_dict(), "train": ts})
            else:
                trainer.model.save_pretrained(str(adapter))
            torch = trainer.torch
            del trainer
            torch.cuda.empty_cache()
    trained = ts["next_step"] >= steps
    pending = {arm: None if arm == "base" else adapter for arm in ARMS
               if arm in wanted and arm not in succ and (arm == "base" or trained)}
    results = ((arm, eval_arm_dry(arm, splits["heldout"], n_eval)) for arm in pending)
    if pending and not args.dry_run:
        if adapter in pending.values() and not (adapter / "adapter_config.json").is_file():
            raise ValueError("the tuned arm requires a saved PEFT adapter")
        results = eval_arms_vllm(args, splits["heldout"], pending, n_eval)
    for arm, rows in results:
        succ[arm] = rows
        save_state(drive, {"succ": succ, "telemetry": tele.to_dict(), "train": ts})
    save_state(drive, {"succ": succ, "telemetry": tele.to_dict(), "train": ts})
    receipt = {"task": TASK_ID, "dry_run": bool(args.dry_run), "model": args.model,
               "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "targets": list(TARGET_MODULES), "uniform": True},
               "sdpo_lam": SDPO_LAM, "split_sizes": {k: len(v) for k, v in splits.items()},
               "train_steps_done": ts["next_step"], "final_stage": ts["stage"],
               "complete": trained and all(a in succ for a in ARMS),
               "stability": stability_gates(tele, args.k3_max, max_discard_frac=args.max_discard_frac, budget_g4h=args.budget_g4h),
               "telemetry": tele.to_dict(), "eval": eval_metrics(succ, n_eval, args.n_boot),
               "succ": succ, "cu_burn_exact": tele.cu_burn}
    if n_eval >= max(COVERAGE_K) and all(arm in succ for arm in ARMS):
        receipt["coverage"] = coverage_boundary([
            {"id": task["task_id"], "base": list(map(bool, base)), "tuned": list(map(bool, tuned))}
            for task, base, tuned in zip(splits["heldout"], succ["base"], succ["autoclimb_sdpo"], strict=True)
        ])
    if args.smoke:
        receipt["smoke_gate"] = smoke_gate(receipt)
    tensors = None
    if trained:
        tensors = synthetic_lora_tensors() if args.dry_run else peft_to_gguf_tensors(
            str(adapter / "adapter_model.safetensors"))
    receipt["out_dir"], receipt["tar"] = str(out_dir), args.out_tar
    export(out_dir, args.out_tar, receipt, tensors)  # receipt is final before SHA256SUMS is written
    return receipt


def parse_only_arms(value: str) -> set[str]:
    arms = {a.strip() for a in value.split(",")}
    bad = arms.difference(ARMS)
    if bad:
        raise argparse.ArgumentTypeError(f"unknown arms: {sorted(bad)}")
    return arms


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=TASK_ID)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke", action="store_true", help="20 train / 10 eval gate")
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--drive-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--out-tar", default=None)
    p.add_argument("--only-arms", type=parse_only_arms, default=None)
    p.add_argument("--merge-results", default=None)
    p.add_argument("--n-train", type=int, default=96)
    p.add_argument("--n-select", type=int, default=32)
    p.add_argument("--n-heldout", type=int, default=100)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--stop-at", type=int, default=None)
    p.add_argument("--batch-items", type=int, default=4)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--ratio-mode", choices=RATIO_MODES, default="TAM")
    p.add_argument("--sampler-kl", choices=("k1", "k3"), default="k1")
    p.add_argument("--sampler-kl-beta", type=float, default=0.01)
    p.add_argument("--pg-coef", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--k3-max", type=float, default=0.5)
    p.add_argument("--max-discard-frac", type=float, default=0.9)
    p.add_argument("--budget-g4h", type=float, default=6.0)
    p.add_argument("--cu-per-hour", type=float, default=1.0, help="Colab CU per G4-hour (set from the console)")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    r = run(args)
    print("[summary]", json.dumps({"complete": r["complete"], "stability": r["stability"],
                                   "smoke": r.get("smoke_gate"), "arms": r["eval"]["arms"],
                                   "cu_burn": r["cu_burn_exact"], "out_dir": r["out_dir"]}, default=str))
    if not r.get("coverage", {}).get("passed", True):
        return 1
    if args.smoke:
        return 0 if r["smoke_gate"]["passed"] else 1
    return 0 if r["stability"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
