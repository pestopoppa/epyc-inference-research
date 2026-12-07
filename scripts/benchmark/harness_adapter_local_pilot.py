#!/usr/bin/env python3
"""HARNESS-ADAPTER-LOCAL-PILOT-1 runner: synchronous GRPO on a multi-turn Python REPL harness.

Subcommands: screen, train, eval, report. Rollouts run on an experimental CPU llama-server;
the trainer rescores and updates a LoRA on the MI210 in bf16. torch/transformers/peft are
imported only by ``train``. ``report`` also emits the HARNESS-ADAPTER-QWEN4-OWN-RL-EXPLORE-1
120-step projection (no Qwen4 training happens here).

Model code runs in a resource-limited subprocess, which is containment for buggy code and not
a security boundary.
"""
from __future__ import annotations

import argparse
import ast
import atexit
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "harness_adapter_pilot_preflight", Path(__file__).with_name("harness_adapter_pilot_preflight.py"))
pf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pf)

SCHEMA = "harness-adapter-local-pilot.v1"
MIN_SURVIVORS = 30          # approved futility floor; deliberately not a CLI flag
GO_DELTA_PP, GO_CI_LOW_PP = 10.0, 5.0
BOOTSTRAP_N, BOOTSTRAP_SEED = 10_000, 42
GROUP_SIZE = 8
FUTILITY_DAYS = 14.0
PROJECTION_STEPS = 120
# SPEC-NP-ONOFF-CURVE-1 (data/gpu-mi210/s1_box6_spec_np_onoff_qwen4_20261206.json):
# Qwen4-35B-A3B Q8_0, Wave 32 7c367be77, 32K ctx, np=8, speculation off, aggregate tok/s.
QWEN4_TOK_S = 295.79
# Assumption, not a measurement: trainer and adapter-swap time grow with total weights, 35B/1.5B.
QWEN4_TRAIN_SWAP_SCALE = 35.0 / 1.5

DATA = Path("/mnt/raid0/llm/tmp/s3_bulk_inference")
SAMPLER: dict[str, Any] = {
    "temperature": 0.8, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0,
    "presence_penalty": 0.0, "frequency_penalty": 0.0, "samplers": ["temperature"],
}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SYSTEM_PROMPT = (
    "You are a Python programmer working with a Python REPL harness. Reply with one complete, "
    "self-contained solution in a ```python code block. The harness runs it against a check and "
    "sends back any error; then reply with a full corrected solution in a ```python code block.")


# ---------------------------------------------------------------- files
def read_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read JSONL, dropping only a torn final line left by a crash."""
    p = Path(path)
    if not p.exists():
        return []
    lines = [ln for ln in p.read_text().splitlines() if ln.strip()]
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
    return rows


def write_atomic(path: str | Path, text: str) -> None:
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, p)


def write_json(path: str | Path, obj: Any) -> None:
    write_atomic(path, json.dumps(obj, indent=2) + "\n")


def write_rows(path: str | Path, rows: list[dict[str, Any]]) -> None:
    write_atomic(path, "".join(json.dumps(r) + "\n" for r in rows))


def append_row(path: str | Path, row: dict[str, Any]) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def open_checkpoint(path: Path, resume: bool) -> list[dict[str, Any]]:
    """Return prior rows. Never silently overwrites measured data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return []
    if not resume:
        raise SystemExit(f"{path} exists; pass --resume or use a fresh --out-dir")
    rows = read_rows(path)
    write_rows(path, rows)  # removes a torn tail before appending
    return rows


# ---------------------------------------------------------------- code execution
_DRIVER = r'''
def _hp_main():
    import json, os, resource, sys
    for lim, val in ((resource.RLIMIT_AS, 4 << 30), (resource.RLIMIT_FSIZE, 8 << 20),
                     (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(lim, (val, val))
    p = json.load(sys.stdin)
    write, g = os.write, globals()
    exec(compile(p["code"], "solution.py", "exec", dont_inherit=True), g)
    exec(compile(p["check"], "check.py", "exec", dont_inherit=True), g)
    write(1, p["nonce"].encode())
_hp_main()
'''


def run_code(code: str, check: str, timeout: float = 5.0,
             python: str = sys.executable) -> dict[str, Any]:
    """Run code then check in an isolated child.

    Passing needs a nonce written after the check, so ``sys.exit(0)`` in a solution cannot
    earn reward.
    """
    nonce = f"<<{uuid.uuid4().hex}>>"
    with tempfile.TemporaryDirectory(prefix="hapilot_") as td, tempfile.TemporaryFile() as fin, \
            tempfile.TemporaryFile() as fout, tempfile.TemporaryFile() as ferr:
        fin.write(json.dumps({"code": code, "check": check, "nonce": nonce}).encode())
        fin.seek(0)
        env = {"PATH": "/usr/bin:/bin", "HOME": td, "TMPDIR": td, "LANG": "C.UTF-8",
               "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "HIP_VISIBLE_DEVICES": "-1"}
        proc = subprocess.Popen([python, "-I", "-B", "-c", _DRIVER], stdin=fin, stdout=fout,
                                stderr=ferr, cwd=td, env=env, start_new_session=True)
        timed_out = True
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                # WNOWAIT keeps the pid reserved until the whole group has been killed.
                if os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                    timed_out = False
                    break
                time.sleep(0.005)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()

        def text(f: Any) -> str:
            f.seek(0)
            return f.read(9 << 20).decode("utf-8", "replace")
        out, err = text(fout), text(ferr)
    return {"passed": not timed_out and proc.returncode == 0 and nonce in out,
            "timed_out": timed_out, "returncode": proc.returncode,
            "stdout": out.replace(nonce, ""), "stderr": err}


def smoke_check(test_code: str, entry_point: str) -> str:
    """First top-level assert plus any setup before it, else an import/name check."""
    try:
        body = ast.parse(test_code).body
    except SyntaxError:
        body = []
    for i, node in enumerate(body):
        if isinstance(node, ast.Assert):
            return "\n".join(ast.get_source_segment(test_code, n) or "" for n in body[:i + 1])
    return entry_point if entry_point.isidentifier() else "pass"


def extract_code(text: str, entry_point: str = "") -> str | None:
    """Last fenced block defining entry_point, else the last block. An unclosed fence counts."""
    blocks = re.findall(r"```([^\n`]*)\n(.*?)(?:\n[ \t]*```|\Z)", text, re.S)
    py = [b for lang, b in blocks if lang.strip().lower() in ("python", "py", "python3")]
    cands = [b for b in (py or [b for _, b in blocks]) if b.strip()]
    if not cands:
        return None
    if entry_point:
        pat = re.compile(rf"^\s*(?:(?:async\s+)?def|class)\s+{re.escape(entry_point)}\b"
                         rf"|^{re.escape(entry_point)}\s*=", re.M)
        cands = [b for b in cands if pat.search(b)] or cands
    return cands[-1]


def feedback_text(res: dict[str, Any] | None, check: str, limit: int = 1000) -> str:
    if res is None:
        msg = "No ```python code block was found, so nothing was executed."
    else:
        parts = [f"The check failed.\nCheck:\n{check[:limit]}"]
        if res["timed_out"]:
            parts.append("Execution timed out.")
        for k in ("stdout", "stderr"):
            if res[k].strip():
                parts.append(f"{k}:\n{res[k].strip()[-limit:]}")
        if len(parts) == 1:
            parts.append(f"The program exited early with code {res['returncode']}.")
        msg = "\n".join(parts)
    # Program output must not be able to forge chat turns.
    return (msg + "\nReply with a full corrected solution in a ```python code block."
            ).replace("<|", "< |")


# ---------------------------------------------------------------- rollout
def initial_prompt(task: dict[str, Any]) -> str:
    return (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{task['prompt']}<|im_end|>\n<|im_start|>assistant\n")


def turn_trace(payload: dict[str, Any]) -> tuple[list[int], list[float | None]]:
    """Exact sampled ids plus aligned server logprobs.

    llama-server drops probability entries for a matched stop word and for tokens that end
    mid UTF-8 character, while still returning their ids. Those tokens keep their place with
    a None logprob, and the trainer rescores them. Any other mismatch raises.
    """
    tr = pf.extract_trace("", [], payload)
    if tr["ok"]:
        ids, lps = tr["completion_token_ids"], tr["per_token_logprobs"]
    else:
        ids, probs = payload.get("tokens") or [], payload.get("completion_probabilities") or []
        stop_only = len(ids) == 1 and payload.get("stop_type") == "word"
        if not ids or len(probs) >= len(ids) or not (probs or stop_only):
            raise ValueError(tr["error"])
        lps, j = [], 0
        for t in ids:
            if j < len(probs) and probs[j].get("id") == t:
                lps.append(pf._lp_of(probs[j]))
                j += 1
            else:
                lps.append(None)
        if j != len(probs):
            raise ValueError(tr["error"])
    return [int(t) for t in ids], [x if x is not None and math.isfinite(x) else None for x in lps]


def harness_config(a: Any) -> dict[str, Any]:
    return {"max_turns": a.max_turns, "max_tokens_per_turn": a.max_tokens_per_turn,
            "timeout": a.timeout, "exec_timeout": 5.0, "python": a.exec_python}


def config_sha(cfg: dict[str, Any]) -> str:
    blob = json.dumps([cfg, SAMPLER, SYSTEM_PROMPT], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def run_repl_rollout(task: dict[str, Any], url: str, seed: int, attempt: int = 0,
                     max_turns: int = 4, max_tokens_per_turn: int = 512, timeout: float = 600.0,
                     exec_timeout: float = 5.0, python: str = sys.executable,
                     post: Callable[..., dict[str, Any]] = pf._post) -> dict[str, Any]:
    """One multi-turn episode.

    completion_token_ids, completion_logprobs and assistant_mask are aligned and cover everything
    after the initial prompt. Mask is 1 only on model-sampled tokens; harness turns are 0.
    Server logprobs are pre-sampling (temperature 1). Infrastructure failures set ``error``.
    """
    url, t0 = url.rstrip("/"), time.monotonic()
    ids: list[int] = []
    lps: list[float | None] = []
    mask: list[int] = []
    prompt_ids: list[int] = []
    row: dict[str, Any] = {"task_id": task["task_id"], "attempt": attempt, "seed": seed,
                           "resolved": False, "reward": 0.0, "tool_calls": 0, "turns": 0}
    code, error, smoke_passed = None, None, False
    entry = task.get("entry_point") or ""

    def tok(text: str, special: bool = False) -> list[int]:
        return post(f"{url}/tokenize", {"content": text, "add_special": special,
                                        "parse_special": True}, timeout)["tokens"]
    try:
        check = smoke_check(task["test_code"], entry)
        prompt_ids = tok(initial_prompt(task), True)
        im_end = tok("<|im_end|>")
        for turn in range(max_turns):
            payload = post(f"{url}/completion", {
                **SAMPLER, "prompt": prompt_ids + ids, "n_predict": max_tokens_per_turn,
                "seed": (seed + 1_000_003 * turn) % (2**31 - 1), "stop": ["<|im_end|>"],
                "cache_prompt": False, "stream": False, "n_probs": 1, "return_tokens": True,
                "post_sampling_probs": False}, timeout)
            new_ids, new_lps = turn_trace(payload)
            ids += new_ids
            lps += new_lps
            mask += [1] * len(new_ids)
            row["turns"] += 1
            res, block = None, extract_code(payload.get("content", ""), entry)
            if block is not None:
                code = block
                res = run_code(code, check, exec_timeout, python)
                row["tool_calls"] += 1
                if res["passed"]:
                    smoke_passed = True
                    break
            if turn + 1 < max_turns:
                close = "" if new_ids[-1:] == im_end else "<|im_end|>"
                glue = tok(f"{close}\n<|im_start|>user\n{feedback_text(res, check)}<|im_end|>\n"
                           "<|im_start|>assistant\n")
                ids += glue
                lps += [0.0] * len(glue)
                mask += [0] * len(glue)
        if code is not None:
            row["resolved"] = run_code(code, task["test_code"], exec_timeout, python)["passed"]
            row["reward"] = float(row["resolved"])
    except Exception as e:  # stays in the denominator and is retried on --resume
        error = f"{type(e).__name__}: {e}"
    return {**row, "completion_tokens": sum(mask), "wall_s": time.monotonic() - t0,
            "prompt_token_ids": prompt_ids, "completion_token_ids": ids,
            "completion_logprobs": lps, "assistant_mask": mask, "smoke_passed": smoke_passed,
            "n_missing_logprobs": sum(x is None for x in lps), "final_code": code, "error": error}


def active_adapters(url: str, timeout: float = 30.0) -> list[str]:
    with urllib.request.urlopen(f"{url.rstrip('/')}/lora-adapters", timeout=timeout) as r:  # noqa: S310
        return [str(x.get("path")) for x in json.loads(r.read()) if x.get("scale", 0) != 0]


def require_arm(url: str, lora: bool) -> str | None:
    """Fail closed if the server's adapter state does not match the arm being measured."""
    if pf.FROZEN_RE.search(url):
        raise SystemExit("refusing frozen v11 server")
    found = active_adapters(url)
    if len(found) != int(lora):
        raise SystemExit(f"server adapter state {found} does not match "
                         f"{'trained_lora' if lora else 'base'} arm")
    return found[0] if found else None


def run_jobs(jobs: list[tuple[dict[str, Any], int, int]], out: Path, resume: bool, url: str,
             workers: int, cfg: dict[str, Any], tags: dict[str, Any]) -> list[dict[str, Any]]:
    """Run (task, attempt, seed) jobs with JSONL checkpointing; return the latest row per job."""
    tags = {**tags, "config_sha": config_sha(cfg)}
    latest = {}
    for r in open_checkpoint(out, resume):
        bad = {k: (r.get(k), v) for k, v in tags.items() if r.get(k) != v}
        if bad:
            raise SystemExit(f"refusing to mix configurations in {out}: {bad}")
        latest[r["task_id"], r["attempt"], r["seed"]] = r
    keys = [(t["task_id"], att, seed) for t, att, seed in jobs]
    todo = [j for j, k in zip(jobs, keys) if k not in latest or latest[k].get("error")]
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(run_repl_rollout, t, url, seed, att, **cfg) for t, att, seed in todo]
        for f in as_completed(futs):
            r = {**f.result(), **tags}
            append_row(out, r)
            latest[r["task_id"], r["attempt"], r["seed"]] = r
    return [latest[k] for k in keys]


# ---------------------------------------------------------------- screen
def summarize_screen(tasks: list[dict[str, Any]], rows: list[dict[str, Any]], attempts: int,
                     target: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    by: dict[str, list[dict[str, Any]]] = {t["task_id"]: [] for t in tasks}
    for r in rows:
        by[r["task_id"]].append(r)
    per, surv = [], []
    for i, t in enumerate(tasks):
        valid = [r for r in by[t["task_id"]] if not r.get("error")]
        n_pass, complete = sum(bool(r["resolved"]) for r in valid), len(valid) == attempts
        rate = n_pass / len(valid) if valid else None
        per.append({"task_id": t["task_id"], "n_attempts": len(by[t["task_id"]]),
                    "n_valid": len(valid), "n_pass": n_pass, "pass_rate": rate,
                    "complete": complete})
        if complete and 0.0 < rate < 1.0:
            surv.append((abs(rate - 0.5), i, rate))
    surv.sort()
    selected = [{**tasks[i], "pass_rate": rate} for _, i, rate in surv[:target]]
    n_inc = sum(not p["complete"] for p in per)
    if len(surv) >= MIN_SURVIVORS:
        verdict, why = "PROCEED", None
    elif len(surv) + n_inc >= MIN_SURVIVORS:
        verdict = "INCOMPLETE"
        why = f"{n_inc} tasks lack {attempts} valid attempts and could still qualify; rerun --resume"
    else:
        verdict, why = "STOP_ON_FUTILITY", f"{len(surv)} tasks survived, need {MIN_SURVIVORS}"
    return {"schema": SCHEMA + ".screen", "verdict": verdict, "stop_reason": why,
            "n_candidates": len(tasks), "attempts_per_task": attempts,
            "n_rollouts_expected": len(tasks) * attempts, "n_rollouts": len(rows),
            "n_rollout_errors": sum(bool(r.get("error")) for r in rows),
            "n_incomplete_tasks": n_inc, "n_survivors": len(surv), "n_selected": len(selected),
            "n_pass_rate_0": sum(p["complete"] and p["pass_rate"] == 0.0 for p in per),
            "n_pass_rate_1": sum(p["complete"] and p["pass_rate"] == 1.0 for p in per),
            "min_survivors": MIN_SURVIVORS, "target_tasks": target, "per_task": per}, selected


def cmd_screen(a: argparse.Namespace) -> int:
    out, tasks = Path(a.out_dir), pf.load_jsonl(a.tasks)
    require_arm(a.url, lora=False)
    jobs = [(t, k, 1_000_000 + 1000 * i + k) for i, t in enumerate(tasks)
            for k in range(a.attempts)]
    rows = run_jobs(jobs, out / "screen_rows.jsonl", a.resume, a.url, a.workers,
                    harness_config(a), {"arm": "base"})
    summary, selected = summarize_screen(tasks, rows, a.attempts, a.target_tasks)
    write_rows(out / "screen_selected_tasks.jsonl", selected)
    write_json(out / "screen_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}))
    return 1 if summary["verdict"] == "INCOMPLETE" else 0


# ---------------------------------------------------------------- GRPO math
def group_advantages(rewards: list[float]) -> list[float] | None:
    """(r - mean) / population std, or None when the group carries no signal."""
    if len(rewards) < 2 or len(set(rewards)) == 1:
        return None
    mean, std = statistics.fmean(rewards), statistics.pstdev(rewards)
    return [(r - mean) / std for r in rewards]


def grpo_loss(xp: Any, lp: Any, old_lp: Any, ref_lp: Any, adv: float, clip: float,
              beta: float) -> tuple[Any, Any, Any]:
    """Per-rollout (loss, surrogate, KL), each a mean over assistant tokens.

    ``xp`` is numpy or torch, so the unit-tested code is the code that trains. KL(policy||base)
    uses the non-negative estimator exp(d) - d - 1 with d = ref - policy.
    """
    ratio = xp.exp(lp - old_lp)
    surrogate = xp.minimum(ratio * adv, xp.clip(ratio, 1 - clip, 1 + clip) * adv).mean()
    d = ref_lp - lp
    kl = (xp.exp(d) - d - 1).mean()
    return beta * kl - surrogate, surrogate, kl


def assistant_positions(trace: dict[str, Any]) -> list[int]:
    """Logit positions that predict assistant tokens in prompt + completion."""
    n = len(trace["prompt_token_ids"])
    return [n + i - 1 for i, m in enumerate(trace["assistant_mask"]) if m]


def drift_stats(pairs: list[tuple[float | None, float]]) -> dict[str, Any]:
    d = sorted(abs(x - y) for x, y in pairs if x is not None)
    out: dict[str, Any] = {"n_tokens": len(d), "n_missing": len(pairs) - len(d)}
    if not d:
        return {"mean": None, "p50": None, "p95": None, "p99": None, "max": None, **out}
    return {"mean": sum(d) / len(d), "p50": pf._pct(d, .5), "p95": pf._pct(d, .95),
            "p99": pf._pct(d, .99), "max": d[-1], **out}


class GRPOTrainer:
    """bf16 base with float32 LoRA weights. All torch imports live here."""

    def __init__(self, a: Any, checkpoint: str | None, device: str = "cuda") -> None:
        if re.search(r"fp8|float8", str(a.model), re.I):
            raise SystemExit("refusing FP8: the pilot trains in bf16")
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM
        if device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("no ROCm/cuda device visible")
        self.torch, self.a, self.device = torch, a, device
        torch.manual_seed(a.seed)
        base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(device)
        if any(p.dtype != torch.bfloat16 for p in base.parameters()):
            raise SystemExit("base model did not load in bf16")
        if checkpoint:
            self.model = PeftModel.from_pretrained(base, f"{checkpoint}/adapter", is_trainable=True)
        else:
            self.model = get_peft_model(base, LoraConfig(
                r=32, lora_alpha=64, lora_dropout=0.0, target_modules=LORA_TARGETS,
                task_type="CAUSAL_LM"))
        self.model.eval()  # no dropout, so rescoring and the update see the same policy
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        # bf16 adapter weights would round away lr=1e-5 updates.
        if not self.params or any(p.dtype != torch.float32 for p in self.params):
            raise SystemExit("trainable LoRA weights must be float32")
        self.opt = torch.optim.AdamW(self.params, lr=a.lr)
        if checkpoint:
            self.opt.load_state_dict(torch.load(f"{checkpoint}/optimizer.pt", weights_only=True,
                                                map_location=device))

    def _score(self, trace: dict[str, Any]) -> tuple[Any, Any]:
        """Assistant logprobs at (sampling temperature, temperature 1)."""
        t = self.torch
        ids = t.tensor([trace["prompt_token_ids"] + trace["completion_token_ids"]],
                       device=self.device)
        pos = t.tensor(assistant_positions(trace), device=self.device)
        logits = self.model(input_ids=ids, use_cache=False, logits_to_keep=pos).logits[0].float()
        tgt = ids[0, pos + 1].unsqueeze(-1)

        def pick(x: Any) -> Any:
            return t.log_softmax(x, -1).gather(-1, tgt).squeeze(-1)
        with t.no_grad():
            raw = pick(logits)
        return pick(logits / SAMPLER["temperature"]), raw

    def update(self, traces: list[dict[str, Any]], advantages: list[float]) -> dict[str, Any]:
        t, pairs, old, ref = self.torch, [], [], []
        with t.no_grad():
            for tr in traces:
                lp, raw = self._score(tr)
                old.append(lp)
                server = [x for x, m in zip(tr["completion_logprobs"], tr["assistant_mask"]) if m]
                pairs += list(zip(server, raw.tolist()))
                with self.model.disable_adapter():
                    ref.append(self._score(tr)[0])
        sums = np.zeros(3)
        for _ in range(self.a.update_epochs):
            self.opt.zero_grad(set_to_none=True)
            sums[:] = 0
            for tr, o, rf, adv in zip(traces, old, ref, advantages):
                parts = grpo_loss(t, self._score(tr)[0], o, rf, adv, self.a.clip, self.a.beta)
                (parts[0] / len(traces)).backward()
                sums += [float(x.detach()) / len(traces) for x in parts]
            norm = float(t.nn.utils.clip_grad_norm_(self.params, self.a.max_grad_norm))
            if not (np.isfinite(sums).all() and math.isfinite(norm)):
                raise RuntimeError(f"non-finite update: loss={sums[0]} grad_norm={norm}")
            self.opt.step()
        return {"loss": float(sums[0]), "surrogate": float(sums[1]), "kl": float(sums[2]),
                "grad_norm": norm, "dlogp_drift": drift_stats(pairs)}

    def save(self, path: Path) -> None:
        self.model.save_pretrained(str(path / "adapter"))
        self.torch.save(self.opt.state_dict(), path / "optimizer.pt")


# ---------------------------------------------------------------- llama-server lifecycle
def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


class LlamaServer:
    """PID-file managed CPU llama-server; swaps adapters via the preflight restart_lora path."""

    def __init__(self, cmd: list[str], port: int, pid_file: Path, log_file: Path,
                 lib_dir: str = "", health_timeout: float = 300.0, term_grace: float = 10.0) -> None:
        if any(pf.FROZEN_RE.search(c) for c in cmd):
            raise SystemExit("refusing command referencing frozen v11")
        self.cmd = [*cmd, "--host", "127.0.0.1", "--port", str(port)]
        self.port, self.url = port, f"http://127.0.0.1:{port}"
        self.pid_file, self.log_file, self.lib_dir = pid_file, log_file, lib_dir
        self.health_timeout, self.term_grace = health_timeout, term_grace
        self.proc: subprocess.Popen[bytes] | None = None
        atexit.register(self.stop)

    def _owned_pid(self) -> int | None:
        if self.proc:
            return self.proc.pid
        try:  # stale file from a crashed run: only trust a pid still running this server
            pid = int(self.pid_file.read_text())
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace").split("\0")
        except (OSError, ValueError):
            return None
        n = len(argv)
        ours = any(argv[i] == "--port" and argv[i + 1] == str(self.port) for i in range(n - 1))
        model = self.cmd[self.cmd.index("-m") + 1] if "-m" in self.cmd else None
        return pid if ours and (model is None or model in argv) else None

    def stop(self) -> None:
        pid = self._owned_pid()
        if pid:
            for sig, grace in ((signal.SIGTERM, self.term_grace), (signal.SIGKILL, 10.0)):
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    break
                end = time.monotonic() + grace
                while _alive(pid) and time.monotonic() < end:
                    time.sleep(0.05)
                if not _alive(pid):
                    break
            if self.proc:
                self.proc.wait(timeout=10)
        self.proc = None
        self.pid_file.unlink(missing_ok=True)

    def start(self, lora: str | None) -> None:
        self.stop()
        if pf._default_health(self.url, 0.2):
            raise RuntimeError(f"port {self.port} is already served by a process we do not own")
        env = {**os.environ, "HIP_VISIBLE_DEVICES": "-1"}
        if self.lib_dir:
            env["LD_LIBRARY_PATH"] = self.lib_dir
        with open(self.log_file, "ab") as log:
            self.proc = subprocess.Popen(
                self.cmd + (["--lora", lora] if lora else []), stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        self.pid_file.write_text(f"{self.proc.pid}\n")

    def healthy(self, url: str = "", timeout: float | None = None) -> bool:
        end = time.monotonic() + (timeout or self.health_timeout)
        while time.monotonic() < end and self.proc and self.proc.poll() is None:
            if pf._default_health(self.url, 0.5):
                return self.proc.poll() is None
            time.sleep(0.1)
        return False

    def launch(self, lora: str | None) -> None:
        self.start(lora)
        if not self.healthy():
            raise RuntimeError(f"llama-server failed its health check; see {self.log_file}")
        require_arm(self.url, lora is not None)

    def swap(self, convert_cmd: list[str], gguf: str) -> dict[str, float]:
        def runner(cmd: list[str], check: bool = True) -> None:
            if cmd[0] == "restart_lora":
                self.start(cmd[1])
            else:
                subprocess.run(cmd, check=check, stdout=subprocess.DEVNULL)
        res = pf.time_swap("restart_lora", 1, convert_cmd, ["restart_lora", gguf], self.url,
                           self.health_timeout, runner=runner, health=self.healthy)
        if not res["all_healthy"]:
            raise RuntimeError(f"llama-server unhealthy after swap; see {self.log_file}")
        require_arm(self.url, True)
        return {"convert_s": res["convert_s"], "restart_s": res["restart_s"]}


# ---------------------------------------------------------------- train
def smoke_gate(log: list[dict[str, Any]], max_mean_drift: float) -> dict[str, Any]:
    upd = [r for r in log if not r["zero_variance_skip"]]
    drifts = [r["dlogp_drift"]["mean"] for r in upd if r["dlogp_drift"]["mean"] is not None]
    reasons = []
    if not upd:
        reasons.append("no optimizer update: every group had zero reward variance")
    elif not drifts:
        reasons.append("no rollout-vs-trainer drift was measured")
    elif max(drifts) > max_mean_drift:
        reasons.append(f"mean |dlogp| {max(drifts):.4f} exceeds {max_mean_drift}")
    return {"n_groups": len(log), "n_updates": len(upd), "max_group_mean_drift": max(drifts, default=None),
            "passed": not reasons, "reasons": reasons}


def train_loop(a: Any, tasks: list[dict[str, Any]], log: list[dict[str, Any]], trainer: Any,
               server: Any, rollout: Callable[..., dict[str, Any]] = run_repl_rollout) -> int:
    """Run groups len(log)..a.groups.

    A group is committed by its log row, which names the checkpoint holding the state after it.
    A crash before that row redoes the group from the previous checkpoint, so older checkpoints
    are pruned only after the commit.
    """
    out = Path(a.out_dir)
    ckpts, log_path, cfg = out / "checkpoints", out / "training_log.jsonl", harness_config(a)
    current = log[-1]["checkpoint"] if log else None
    for g in range(len(log), a.groups + 1):
        if a.smoke_groups and g >= a.smoke_groups:
            gate = smoke_gate(log[:a.smoke_groups], a.max_mean_drift)
            write_json(out / "smoke_checkpoint.json", gate)
            if not gate["passed"]:
                print(json.dumps({"verdict": "SMOKE_FAILED", **gate}))
                return 3
        if g == a.groups:
            break
        task, t0 = tasks[g % len(tasks)], time.monotonic()
        with ThreadPoolExecutor(GROUP_SIZE) as ex:
            rows = list(ex.map(lambda i: rollout(task, server.url, 2_000_000 + GROUP_SIZE * g + i,
                                                 i, **cfg), range(GROUP_SIZE)))
        rollout_s = time.monotonic() - t0
        for r in rows:
            append_row(out / "train_rollouts.jsonl", {"group": g, **r})
        valid = [r for r in rows if not r.get("error")]
        if not valid:
            raise RuntimeError(f"group {g}: all rollouts failed: {rows[0]['error']}")
        adv = group_advantages([r["reward"] for r in valid])
        rec: dict[str, Any] = {
            "group": g, "task_id": task["task_id"], "rewards": [r["reward"] for r in valid],
            "n_rollouts": len(rows), "n_errors": len(rows) - len(valid),
            "completion_tokens": sum(r["completion_tokens"] for r in rows),
            "tool_calls": sum(r["tool_calls"] for r in rows),
            "zero_variance_skip": adv is None, "rollout_s": rollout_s, "train_s": 0.0, "swap_s": 0.0}
        if adv is not None:
            t1 = time.monotonic()
            rec.update(trainer.update(valid, adv))
            ck = ckpts / f"group_{g:04d}"
            shutil.rmtree(ck, ignore_errors=True)  # leftover of an uncommitted attempt
            ck.mkdir(parents=True)
            trainer.save(ck)
            t2 = time.monotonic()
            gguf = str(ck / "adapter.gguf")
            rec.update(server.swap([a.convert_python, a.convert_script, str(ck / "adapter"),
                                    "--base", a.model, "--outtype", "f16", "--outfile", gguf], gguf))
            rec.update(train_s=t2 - t1, swap_s=time.monotonic() - t2)
            current = str(ck)
        rec.update(step_s=rollout_s + rec["train_s"] + rec["swap_s"], checkpoint=current)
        append_row(log_path, rec)
        log.append(rec)
        keep = {current}
        if a.smoke_groups and len(log) >= a.smoke_groups:
            keep.add(log[a.smoke_groups - 1]["checkpoint"])
        for old in ckpts.glob("group_*"):
            if str(old) not in keep:
                shutil.rmtree(old)
        print(json.dumps({k: rec[k] for k in ("group", "task_id", "rewards", "step_s")}), flush=True)
    write_json(out / "train_summary.json", {
        "n_groups": len(log), "n_updates": sum(not r["zero_variance_skip"] for r in log),
        "final_checkpoint": current, "final_gguf": current and str(Path(current) / "adapter.gguf")})
    return 0


def cmd_train(a: argparse.Namespace) -> int:
    out = Path(a.out_dir).resolve()
    a.out_dir = str(out)
    screen = json.loads((out / "screen_summary.json").read_text())
    if screen["verdict"] != "PROCEED":
        raise SystemExit(f"screen verdict is {screen['verdict']}; training is not allowed")
    tasks = pf.load_jsonl(out / "screen_selected_tasks.jsonl")
    log = open_checkpoint(out / "training_log.jsonl", a.resume)
    conf = {"lr": a.lr, "beta": a.beta, "clip": a.clip, "update_epochs": a.update_epochs,
            "max_grad_norm": a.max_grad_norm, "seed": a.seed, "model": a.model, "gguf": a.gguf,
            "config_sha": config_sha(harness_config(a)), "task_ids": [t["task_id"] for t in tasks]}
    conf_path = out / "train_config.json"
    if log and json.loads(conf_path.read_text()) != conf:
        raise SystemExit(f"resume configuration differs from {conf_path}")
    write_json(conf_path, conf)
    # -c is the total over all slots.
    cmd = [*shlex.split(a.server_prefix), a.server_bin, "-m", a.gguf, "-t", str(a.threads),
           "-c", str(a.ctx_per_slot * GROUP_SIZE), "-np", str(GROUP_SIZE), "--no-mmap",
           *shlex.split(a.server_extra)]
    server = LlamaServer(cmd, a.port, out / "llama_server.pid", out / "llama_server.log",
                         str(Path(a.server_bin).resolve().parent))
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # lets finally/atexit run
    try:
        ck = log[-1]["checkpoint"] if log else None
        trainer = GRPOTrainer(a, ck)
        server.launch(str(Path(ck) / "adapter.gguf") if ck else None)
        return train_loop(a, tasks, log, trainer, server)
    finally:
        server.stop()


# ---------------------------------------------------------------- eval
def cmd_eval(a: argparse.Namespace) -> int:
    tasks = pf.load_jsonl(a.tasks)
    adapter = require_arm(a.url, lora=a.arm == "trained_lora")
    rows = run_jobs([(t, 0, 1000 + i) for i, t in enumerate(tasks)],
                    Path(a.out_dir) / f"eval_{a.arm}_rows.jsonl", a.resume, a.url, a.workers,
                    harness_config(a), {"arm": a.arm, "adapter": adapter})
    n_err = sum(bool(r["error"]) for r in rows)
    print(json.dumps({"arm": a.arm, "adapter": adapter, "denominator": len(rows),
                      "n_resolved": sum(r["resolved"] for r in rows), "n_errors": n_err}))
    return 1 if n_err else 0


# ---------------------------------------------------------------- report
def paired_bootstrap(base: list[bool], lora: list[bool], n_boot: int = BOOTSTRAP_N,
                     seed: int = BOOTSTRAP_SEED) -> tuple[float, float, float]:
    """(delta, ci_low, ci_high) in percentage points, resampling tasks."""
    d = np.asarray(lora, dtype=np.int64) - np.asarray(base, dtype=np.int64)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    # Integer sums first, so boundary values such as 15/150 are exactly 10.0.
    boots = 100.0 * d[idx].sum(axis=1) / len(d)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(100.0 * d.sum() / len(d)), float(lo), float(hi)


def go_verdict(delta_pp: float, ci_low_pp: float) -> str:
    return "GO" if delta_pp >= GO_DELTA_PP and ci_low_pp >= GO_CI_LOW_PP else "NO_GO"


def paired_readout(base_rows: list[dict[str, Any]], lora_rows: list[dict[str, Any]],
                   expected: int) -> dict[str, Any]:
    base, lora = ({r["task_id"]: r for r in rows} for rows in (base_rows, lora_rows))
    common = sorted(base.keys() & lora.keys())
    b, t = [base[k] for k in common], [lora[k] for k in common]
    n_err = sum(bool(x.get("error") or y.get("error")) for x, y in zip(b, t))
    reasons = []
    if not len(common) == len(base) == len(lora) == expected:
        reasons.append(f"expected {expected} pairs, have base={len(base)} trained_lora={len(lora)} "
                       f"paired={len(common)}")
    if n_err:
        reasons.append(f"{n_err} pairs contain an infrastructure error (counted as unresolved)")
    if any(x["seed"] != y["seed"] for x, y in zip(b, t)):
        reasons.append("arms used different seeds")
    if len({r.get("config_sha") for r in b + t}) > 1:
        reasons.append("arms used different sampler/harness settings")
    br = [bool(r["resolved"]) and not r.get("error") for r in b]
    tr = [bool(r["resolved"]) and not r.get("error") for r in t]
    both = [i for i in range(len(common)) if br[i] and tr[i]]

    def stats(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
        v = [rows[i][key] for i in both]
        return {"mean": statistics.fmean(v) if v else None,
                "median": statistics.median(v) if v else None}
    out: dict[str, Any] = {
        "complete": not reasons, "incomplete_reasons": reasons,
        "denominators": {
            "expected_tasks": expected, "n_base_rows": len(base), "n_trained_lora_rows": len(lora),
            "n_pairs": len(common), "n_error_pairs": n_err, "n_base_resolved": sum(br),
            "n_trained_lora_resolved": sum(tr), "n_both_resolved": len(both),
            "n_base_only": sum(x and not y for x, y in zip(br, tr)),
            "n_trained_lora_only": sum(y and not x for x, y in zip(br, tr)),
            "n_neither": sum(not x and not y for x, y in zip(br, tr))},
        "commonly_solved": {"n_tasks": len(both), **{
            arm: {k: stats(rows, k) for k in ("completion_tokens", "tool_calls")}
            for arm, rows in (("base", b), ("trained_lora", t))}},
        "pass_at_1_base": None, "pass_at_1_trained_lora": None,
        "delta_pp": None, "ci_low_pp": None, "ci_high_pp": None}
    if common:
        d, lo, hi = paired_bootstrap(br, tr)
        out.update(pass_at_1_base=sum(br) / len(br), pass_at_1_trained_lora=sum(tr) / len(tr),
                   delta_pp=d, ci_low_pp=lo, ci_high_pp=hi)
    return out


def step_timing(log: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Mean cost of a full step (rollout + train + swap) over groups that updated."""
    upd = [r for r in log if not r["zero_variance_skip"]]
    if not upd:
        return None

    def mean(k: str) -> float:
        return statistics.fmean(r[k] for r in upd)
    parts = {k: mean(k) for k in ("rollout_s", "train_s", "swap_s")}
    return {"seconds_per_step": sum(parts.values()), **parts,
            "completion_tokens_per_step": mean("completion_tokens"),
            "n_groups": len(log), "n_updates": len(upd), "n_zero_variance_skips": len(log) - len(upd),
            "seconds_per_group_including_skips": statistics.fmean(
                r["rollout_s"] + r["train_s"] + r["swap_s"] for r in log)}


def qwen4_projection(timing: dict[str, Any] | None, tok_s: float = QWEN4_TOK_S,
                     train_swap_scale: float = QWEN4_TRAIN_SWAP_SCALE) -> dict[str, Any]:
    out: dict[str, Any] = {
        "box": "HARNESS-ADAPTER-QWEN4-OWN-RL-EXPLORE-1", "steps": PROJECTION_STEPS,
        "qwen4_tok_s": tok_s, "train_swap_scale": train_swap_scale,
        "futility_days": FUTILITY_DAYS, "projected_hours": None, "projected_days": None,
        "exceeds_two_weeks_futility": None}
    if timing is None:
        return {**out, "error": "no updated training group, so no measured seconds per step"}
    pilot_tok_s = timing["completion_tokens_per_step"] / timing["rollout_s"]
    roll, rest = timing["rollout_s"] * pilot_tok_s / tok_s, timing["train_s"] + timing["swap_s"]
    step = roll + rest * train_swap_scale
    hours = PROJECTION_STEPS * step / 3600
    return {**out, "pilot_rollout_tok_s": pilot_tok_s, "throughput_ratio": pilot_tok_s / tok_s,
            "projected_rollout_s": roll, "projected_train_swap_s": rest * train_swap_scale,
            "projected_seconds_per_step": step, "projected_hours": hours,
            "projected_days": hours / 24,
            "projected_days_train_swap_unscaled": PROJECTION_STEPS * (roll + rest) / 86400,
            "exceeds_two_weeks_futility": hours / 24 > FUTILITY_DAYS,
            "assumptions": [
                "rollout time scales by measured pilot tok/s over Qwen4 aggregate tok/s",
                "train and swap time scale by train_swap_scale, which is assumed and not measured",
                "Qwen4 generates as many tokens per step as the pilot; longer agentic episodes, "
                "prefill and zero-variance groups would add time"]}


def build_report(screen: dict[str, Any] | None, log: list[dict[str, Any]],
                 base: list[dict[str, Any]], lora: list[dict[str, Any]], expected: int = 150,
                 tok_s: float = QWEN4_TOK_S, scale: float = QWEN4_TRAIN_SWAP_SCALE) -> dict[str, Any]:
    ro = paired_readout(base, lora, expected)
    timing = step_timing(log)
    reasons = list(ro["incomplete_reasons"])
    if screen is None:
        reasons.append("screen_summary.json missing")
    elif screen["verdict"] != "PROCEED":
        reasons.append(f"screen verdict {screen['verdict']}: {screen.get('stop_reason')}")
    if timing is None:
        reasons.append("training log has no optimizer update")
    rule = go_verdict(ro["delta_pp"], ro["ci_low_pp"]) if ro["delta_pp"] is not None else "NO_GO"
    if rule == "NO_GO" and ro["delta_pp"] is not None:
        reasons.append(f"delta {ro['delta_pp']:.2f} pp, CI low {ro['ci_low_pp']:.2f} pp; "
                       f"need >= {GO_DELTA_PP} and >= {GO_CI_LOW_PP}")
    return {"schema": SCHEMA, "box": "HARNESS-ADAPTER-LOCAL-PILOT-1",
            "verdict": "NO_GO" if reasons else rule, "verdict_reasons": reasons,
            "go_rule": {"delta_pp_min": GO_DELTA_PP, "ci_low_pp_min": GO_CI_LOW_PP,
                        "bootstrap_resamples": BOOTSTRAP_N, "bootstrap_seed": BOOTSTRAP_SEED},
            "heldout": ro,
            "screen": screen and {k: v for k, v in screen.items() if k != "per_task"},
            "seconds_per_step": timing and timing["seconds_per_step"], "step_timing": timing,
            "qwen4_120_step_projection": qwen4_projection(timing, tok_s, scale)}


def cmd_report(a: argparse.Namespace) -> int:
    d = Path(a.out_dir)
    sp = d / "screen_summary.json"
    rep = build_report(json.loads(sp.read_text()) if sp.exists() else None,
                       read_rows(d / "training_log.jsonl"), read_rows(d / "eval_base_rows.jsonl"),
                       read_rows(d / "eval_trained_lora_rows.jsonl"), a.expected_tasks,
                       a.qwen4_tok_s, a.qwen4_train_swap_scale)
    write_json(a.out or d / "HARNESS-ADAPTER-LOCAL-PILOT-1.json", rep)
    print(rep["verdict"], "; ".join(rep["verdict_reasons"]))
    return 0


# ---------------------------------------------------------------- CLI
def _positive(s: str) -> float:
    v = float(s)
    if not (math.isfinite(v) and v > 0):
        raise argparse.ArgumentTypeError("must be a positive number")
    return v


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name: str, fn: Callable[..., int], harness: bool = True) -> argparse.ArgumentParser:
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--out-dir", required=True)
        if harness:
            p.add_argument("--resume", action="store_true")
            p.add_argument("--max-turns", type=int, default=4)
            p.add_argument("--max-tokens-per-turn", type=int, default=512)
            p.add_argument("--timeout", type=float, default=600.0, help="HTTP timeout (s)")
            p.add_argument("--exec-python", default="/usr/bin/python3",
                           help="interpreter for model code; keep it identical across subcommands")
        return p
    s = add("screen", cmd_screen)
    s.add_argument("--url", required=True)
    s.add_argument("--tasks", default=str(DATA / "pilot_train_60_candidates.jsonl"))
    s.add_argument("--attempts", type=int, default=6)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--target-tasks", type=int, default=30)
    t = add("train", cmd_train)
    t.add_argument("--model", default="/mnt/raid0/llm/hf/Qwen2.5-1.5B-Instruct")
    t.add_argument("--gguf", required=True, help="Q8_0 GGUF of --model")
    t.add_argument("--server-bin", required=True, help="experimental CPU llama-server")
    t.add_argument("--server-prefix", default="numactl --interleave=2,3 --physcpubind=48-95")
    t.add_argument("--server-extra", default="")
    t.add_argument("--port", type=int, default=18495)
    t.add_argument("--threads", type=int, default=48)
    t.add_argument("--ctx-per-slot", type=int, default=6144)
    t.add_argument("--convert-script",
                   default="/mnt/raid0/llm/llama.cpp-experimental/convert_lora_to_gguf.py")
    t.add_argument("--convert-python", default=sys.executable)
    t.add_argument("--groups", type=int, default=50)
    t.add_argument("--smoke-groups", type=int, default=0,
                   help="after N groups, stop unless updates ran and drift is in bounds")
    t.add_argument("--max-mean-drift", type=float, default=0.1, help="smoke gate, nats per token")
    t.add_argument("--lr", type=float, default=1e-5)
    t.add_argument("--beta", type=float, default=0.04)
    t.add_argument("--clip", type=float, default=0.2)
    t.add_argument("--update-epochs", type=int, default=1)
    t.add_argument("--max-grad-norm", type=float, default=1.0)
    t.add_argument("--seed", type=int, default=42)
    e = add("eval", cmd_eval)
    e.add_argument("--url", required=True)
    e.add_argument("--arm", choices=["base", "trained_lora"], required=True)
    e.add_argument("--tasks", default=str(DATA / "pilot_heldout_150_tasks.jsonl"))
    e.add_argument("--workers", type=int, default=8)
    r = add("report", cmd_report, harness=False)
    r.add_argument("--out")
    r.add_argument("--expected-tasks", type=int, default=150)
    r.add_argument("--qwen4-tok-s", type=_positive, default=QWEN4_TOK_S)
    r.add_argument("--qwen4-train-swap-scale", type=_positive, default=QWEN4_TRAIN_SWAP_SCALE)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
