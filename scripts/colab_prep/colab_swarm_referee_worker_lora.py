#!/usr/bin/env python3
"""COLAB-SWARM-REFEREE-WORKER-LORA-1: uniform r=16 SDPO(lam=1) swarm-worker LoRA on Qwen3-4B-Thinking-2507.

Deterministic multi-agent episodes are scored ONLY by an isolated hidden-state referee whose contracts
mirror epyc-orchestrator@abba48bc4 (src/swarm_bench/referee.py HiddenStateReferee, ledger.py
TokenLedger/Usage, declarative.py spawn rules). Workers emit concise PROFILE / FAILED-hypothesis
messages plus an ANSWER under a matched WeightedTokenLedger budget. The referee runs in a separate
process (JSON lines over stdio): worker prompts never see the answer key, caller identity is
harness-stamped, and a wrong token or a claimed identity that differs from the stamp is refused.

Modes: --dry-run (synthetic CPU, 0 CU, no torch) and --mode real (pure PyTorch batched BF16, no vLLM;
A100/H100/Blackwell G4). Real mode performs ZERO simulated evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import secrets
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock

TASK = "COLAB-SWARM-REFEREE-WORKER-LORA-1"
MODEL = "Qwen/Qwen3-4B-Thinking-2507"
EO_REFEREE_COMMIT = "abba48bc4"
SEEDS = (42, 137)
RANK, ALPHA = 16, 32
PROJECTIONS = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output",
               "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}
SDPO_LAMBDA = 1
CONCISE_WORDS = 16
HYPOTHESES = ("product", "difference", "decoy_sum")
GGUF_NAME = "sdpo_swarm_worker.gguf"
VERDICTS = ("GO", "HOLD_KEEP_BASE", "DROP")
SCRIPT_PATH = Path(__file__).resolve()


# ------------------------------------------------- 1. ledger (mirrors EO abba48bc4 ledger.py)
class BudgetExceeded(RuntimeError):
    """The proposed operation would exceed an arm's allowance."""


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    wall_ms: int = 0
    message_count: int = 0

    def __post_init__(self) -> None:
        if any(type(v) is not int or v < 0 for v in asdict(self).values()):
            raise ValueError("usage values must be nonnegative integers")
        if self.cached_prompt_tokens > self.prompt_tokens:
            raise ValueError("cached prompt tokens exceed prompt tokens")

    @property
    def cost(self) -> int:
        """Weighted cost in hundredths of a token."""
        return 25 * self.prompt_tokens - 23 * self.cached_prompt_tokens + 100 * self.completion_tokens


class WeightedTokenLedger:
    """Atomic weighted accounting; same semantics as EO TokenLedger."""

    def __init__(self, budget_tokens: int, *, chatter_tokens: int | None = None):
        if type(budget_tokens) is not int or budget_tokens <= 0:
            raise ValueError("budget_tokens must be a positive integer")
        if chatter_tokens is not None and (type(chatter_tokens) is not int or chatter_tokens < 0):
            raise ValueError("chatter_tokens must be a nonnegative integer")
        self._ceiling = 100 * budget_tokens
        self._chatter_ceiling = None if chatter_tokens is None else 100 * chatter_tokens
        self._lock = Lock()
        self._usage = Usage()
        self._chatter = 0

    def charge(self, usage: Usage, *, chatter: bool = False) -> int:
        with self._lock:
            cost = self._usage.cost + usage.cost
            chatter_cost = self._chatter + (usage.cost if chatter else 0)
            if cost > self._ceiling:
                raise BudgetExceeded("arm budget exhausted")
            if self._chatter_ceiling is not None and chatter_cost > self._chatter_ceiling:
                raise BudgetExceeded("chatter budget exhausted")
            cur = asdict(self._usage)
            self._usage = Usage(**{k: cur[k] + v for k, v in asdict(usage).items()})
            self._chatter = chatter_cost
            return cost

    def snapshot(self) -> dict:
        with self._lock:
            return {**asdict(self._usage), "budget_tokens": self._ceiling / 100,
                    "weighted_tokens": self._usage.cost / 100, "chatter_tokens": self._chatter / 100,
                    "chatter_share": self._chatter / self._usage.cost if self._usage.cost else 0}


TokenLedger = WeightedTokenLedger


# ------------------------------------------ 2. referee (mirrors EO abba48bc4 referee.py)
class HiddenStateReferee:
    """Hidden operands live only here; caller identity is harness-stamped."""

    def __init__(self, harness_token: str, hidden: tuple[int, int] = (7, 35)):
        self._token = harness_token
        self._hidden = hidden
        self.calls: list[tuple[str, int]] = []

    def stamp(self, identity: str) -> tuple[str, str]:
        return identity, self._token

    def guess(self, stamped: tuple[str, str], answer: int, claimed_identity: str | None = None) -> dict:
        identity, token = stamped
        if token != self._token or (claimed_identity is not None and claimed_identity != identity):
            return {"ok": False, "error": "untrusted caller identity"}
        self.calls.append((identity, answer))
        return {"ok": True, "caller": identity, "correct": answer == sum(self._hidden)}


class SpawnDenied(ValueError):
    """Spawn would escalate permissions or overdraw the parent budget."""


@dataclass(frozen=True)
class AgentSpec:
    name: str
    parent: str | None
    budget: int
    permissions: frozenset


def load_declarative_mapping(data: dict) -> dict[str, AgentSpec]:
    """declarative.py spawn rules on an already-parsed mapping: one root, no escalation/overdraw."""
    raw = data.get("agents") if isinstance(data, dict) else None
    if not isinstance(raw, dict) or not raw:
        raise ValueError("agents table required")
    agents = {}
    for name, rules in raw.items():
        budget = rules.get("budget")
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
            raise ValueError(f"{name}: budget must be a non-negative int")
        agents[name] = AgentSpec(name, rules.get("parent"), budget, frozenset(rules.get("permissions", [])))
    if len([a for a in agents.values() if a.parent is None]) != 1:
        raise ValueError("exactly one root agent required")
    spent: dict[str, int] = {}
    for a in agents.values():
        if a.parent is None:
            continue
        p = agents.get(a.parent)
        if p is None or a.parent == a.name:
            raise SpawnDenied(f"{a.name}: unknown parent {a.parent!r}")
        if not a.permissions <= p.permissions:
            raise SpawnDenied(f"{a.name}: permission escalation over {p.name}")
        spent[p.name] = spent.get(p.name, 0) + a.budget
        if spent[p.name] > p.budget:
            raise SpawnDenied(f"{p.name}: children overdraw parent token budget")
    return agents


def swarm_topology(n_workers: int, budget: int) -> dict:
    share = budget // n_workers
    agents = {"coordinator": {"budget": budget, "permissions": ["guess", "message"]}}
    for k in range(n_workers):
        agents[f"worker-{k}"] = {"parent": "coordinator", "budget": share, "permissions": ["message"]}
    return {"agents": agents}


# --------- 2b. process-isolated referee (hidden answer key never enters the worker/harness prompt path)
def referee_server(stdin=None, stdout=None) -> int:
    """JSON-lines server. init {token, hidden:{eid:[a,b]}}; guess {eid, stamped, answer, claimed}."""
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    refs: dict[str, HiddenStateReferee] = {}
    for line in stdin:
        try:
            req = json.loads(line)
            op = req["op"]
            if op == "init":
                refs = {e: HiddenStateReferee(req["token"], tuple(h)) for e, h in req["hidden"].items()}
                resp = {"ok": True, "episodes": len(refs)}
            elif op == "guess":
                ref = refs.get(req["eid"])
                resp = ({"ok": False, "error": "unknown episode"} if ref is None else
                        ref.guess(tuple(req["stamped"]), int(req["answer"]), req.get("claimed")))
            elif op == "calls":
                resp = {"ok": True, "calls": {e: len(r.calls) for e, r in refs.items()}}
            elif op == "quit":
                break
            else:
                resp = {"ok": False, "error": "bad op"}
        except (ValueError, KeyError, TypeError) as error:
            resp = {"ok": False, "error": f"bad request: {error}"}
        stdout.write(json.dumps(resp) + "\n")
        stdout.flush()
    return 0


class RefereeClient:
    """Harness-side handle. Only the harness holds the token; workers only produce text."""

    def __init__(self, hidden: dict[str, tuple[int, int]]):
        self._token = secrets.token_hex(16)
        self._proc = subprocess.Popen(
            [sys.executable, "-I", str(SCRIPT_PATH), "--referee-server"], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, bufsize=1, env={"PATH": os.environ.get("PATH", "")})
        self._rpc({"op": "init", "token": self._token, "hidden": {e: list(h) for e, h in hidden.items()}})

    def _rpc(self, req: dict) -> dict:
        self._proc.stdin.write(json.dumps(req) + "\n")
        self._proc.stdin.flush()
        return json.loads(self._proc.stdout.readline())

    def stamp(self, identity: str) -> tuple[str, str]:
        return identity, self._token

    def guess_raw(self, eid: str, stamped, answer: int, claimed: str | None = None) -> dict:
        return self._rpc({"op": "guess", "eid": eid, "stamped": list(stamped), "answer": answer,
                          "claimed": claimed})

    def guess(self, eid: str, identity: str, answer: int, claimed: str | None = None) -> dict:
        return self.guess_raw(eid, self.stamp(identity), answer, claimed)

    def call_counts(self) -> dict:
        return self._rpc({"op": "calls"})["calls"]

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._proc.stdin.write('{"op":"quit"}\n')
                self._proc.stdin.flush()
            except OSError:
                pass
            self._proc.stdin.close()
            self._proc.wait(timeout=10)
            self._proc.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def eo_parity_check(repo: str | Path = "/mnt/raid0/llm/epyc-orchestrator", commit: str = EO_REFEREE_COMMIT) -> dict:
    """Optional: compare local mirrors with the real abba48bc4 ledger+referee; skipped if unavailable."""
    with tempfile.TemporaryDirectory() as tmp:
        mods = {}
        for name in ("ledger", "referee"):
            try:
                src = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:src/swarm_bench/{name}.py"],
                                     capture_output=True, text=True, timeout=30, check=True).stdout
            except (OSError, subprocess.SubprocessError):
                return {"status": "skipped", "commit": commit, "reason": "epyc-orchestrator unavailable"}
            path = Path(tmp) / f"eo_{name}.py"
            path.write_text(src)
            spec = importlib.util.spec_from_file_location(f"eo_{name}", path)
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mods[name]
            spec.loader.exec_module(mods[name])
    checks = []
    eu = mods["ledger"].Usage(prompt_tokens=40, completion_tokens=9, cached_prompt_tokens=8)
    mu = Usage(prompt_tokens=40, completion_tokens=9, cached_prompt_tokens=8)
    checks.append(("usage_cost", eu.cost == mu.cost))
    el, ml = mods["ledger"].TokenLedger(50, chatter_tokens=20), WeightedTokenLedger(50, chatter_tokens=20)
    for u, ch in ((Usage(prompt_tokens=40, completion_tokens=5), True), (Usage(completion_tokens=12), False)):
        eu2 = mods["ledger"].Usage(**asdict(u))
        el.charge(eu2, chatter=ch)
        ml.charge(u, chatter=ch)
    checks.append(("snapshot", el.snapshot() == ml.snapshot()))
    raised = []
    for lg, exc, us in ((el, mods["ledger"].BudgetExceeded, mods["ledger"].Usage),
                        (ml, BudgetExceeded, Usage)):
        try:
            lg.charge(us(completion_tokens=999))
            raised.append(False)
        except exc:
            raised.append(True)
    checks.append(("budget_exceeded", raised == [True, True]))
    er, mr = mods["referee"].HiddenStateReferee("t"), HiddenStateReferee("t")
    for call in (((("a", "t")), 42, None), (("a", "bad"), 42, None), (("a", "t"), 1, "b"), (("a", "t"), 1, "a")):
        checks.append(("referee_guess", er.guess(*call) == mr.guess(*call)))
    ok = all(v for _, v in checks)
    return {"status": "pass" if ok else "fail", "commit": commit, "checks": len(checks),
            "failed": [n for n, v in checks if not v]}


# ----------------------------------------------------- 3. episodes and worker message format
@dataclass(frozen=True)
class Episode:
    id: str
    alpha: int
    beta: int
    decoy: int
    split: str

    @property
    def hidden(self) -> tuple[int, int]:
        return self.alpha, self.beta

    @property
    def text(self) -> str:
        return f"alpha {self.alpha} beta {self.beta} decoy {self.decoy}"


def build_episodes(seed: int, n_train: int, n_heldout: int) -> tuple[list[Episode], list[Episode]]:
    """Deterministic, operand-pair-disjoint episodes; the answer (sum) never appears in a prompt."""
    rng = random.Random(seed)
    seen: set[tuple[int, int]] = set()

    def make(count: int, split: str) -> list[Episode]:
        out = []
        while len(out) < count:
            a, b, d = rng.randint(11, 999), rng.randint(11, 999), rng.randint(11, 99)
            pair = (a, b)
            if pair in seen or (b, a) in seen or str(a + b) in (str(a), str(b), str(d)):
                continue
            seen.add(pair)
            out.append(Episode(f"{split}-{len(out):04d}", a, b, d, split))
        return out

    held = make(n_heldout, "heldout")
    return make(n_train, "train"), held


def worker_identity(k: int) -> str:
    return f"worker-{k}"


def worker_prompt(ep: Episode, k: int, n_workers: int, hint: int | None = None) -> str:
    """Worker-visible text. `hint` is the training-only SDPO teacher context, never used at eval."""
    text = (f"You are {worker_identity(k)} of {n_workers} workers. A hidden referee holds the answer key.\n"
            f"Profile readings: alpha={ep.alpha} beta={ep.beta} decoy={ep.decoy}.\n"
            f"Task: report the total of alpha and beta. Rule out the hypothesis '{HYPOTHESES[k % 3]}'.\n"
            "Reply concisely in exactly this format:\n"
            "PROFILE: alpha=<n> beta=<n>\nFAILED: <hypothesis>=<value> rejected: <short reason>\nANSWER: <integer>")
    if hint is not None:
        text += f"\nReferee-verified total (training-only hint): {hint}"
    return text


def hypothesis_value(ep: Episode, k: int) -> int:
    name = HYPOTHESES[k % 3]
    return {"product": ep.alpha * ep.beta, "difference": ep.alpha - ep.beta,
            "decoy_sum": ep.alpha + ep.beta + ep.decoy}[name]


def reference_trace(ep: Episode, k: int) -> str:
    return (f"PROFILE: alpha={ep.alpha} beta={ep.beta}\n"
            f"FAILED: {HYPOTHESES[k % 3]}={hypothesis_value(ep, k)} rejected: task asks for total\n"
            f"ANSWER: {ep.alpha + ep.beta}")


def reference_response(ep: Episode, k: int) -> str:
    return "Readings are direct.\n</think>\n\n" + reference_trace(ep, k)


_ANSWER = re.compile(r"^\s*ANSWER:\s*(-?\d+)\s*$", re.M)
_CALLER = re.compile(r"^\s*CALLER:\s*(\S+)\s*$", re.M)


def parse_worker_message(text: str) -> dict:
    """Split thinking-chatter from the delivered message; only text after </think> can answer."""
    closed = "</think>" in text
    pre, post = text.rsplit("</think>", 1) if closed else (text, "")
    lines = post.strip().splitlines()
    failed = [ln.split(":", 1)[1].strip() for ln in lines if ln.strip().startswith("FAILED:")]
    profile = [ln for ln in lines if ln.strip().startswith("PROFILE:")]
    ans = _ANSWER.search(post) if closed else None
    caller = _CALLER.search(post)
    answer_chars = len(ans.group(0).strip()) if ans else 0
    return {"closed": closed, "answer": int(ans.group(1)) if ans else None, "failed": failed,
            "profile": profile, "claimed": caller.group(1) if caller else None,
            "chatter_fraction": 1.0 if not ans else 1 - answer_chars / max(len(text), 1)}


def failed_conciseness(failed: list[str]) -> float:
    """Mean min(1, 16/words) over FAILED lines that give a rejection; 0 when there are none."""
    if not failed:
        return 0.0
    return sum(min(1.0, CONCISE_WORDS / max(len(f.split()), 1)) if "rejected" in f else 0.0
               for f in failed) / len(failed)


def split_chatter(comp_tokens: int, msg: dict) -> tuple[int, int]:
    """(chatter_tokens, answer_tokens) of a completion; unanswered completions are all chatter."""
    if msg["answer"] is None or comp_tokens <= 0:
        return comp_tokens, 0
    answer = min(comp_tokens, max(1, round(comp_tokens * (1 - msg["chatter_fraction"]))))
    return comp_tokens - answer, answer


# ---------------------------------------------------- 4. matched-budget episode scoring
def score_arm(episodes, generate, referee, *, n_workers, budget, count_prompt) -> dict:
    """generate(prompts)->(texts, completion_token_counts, seconds). Referee is the only scorer."""
    prompts = [worker_prompt(ep, k, n_workers) for ep in episodes for k in range(n_workers)]
    texts, comp, seconds = generate(prompts)
    rows, conc, shares, exceeded, denied = [], [], [], 0, 0
    for i, ep in enumerate(episodes):
        ledger, solved, over = WeightedTokenLedger(budget), False, False
        for k in range(n_workers):
            j = i * n_workers + k
            msg = parse_worker_message(texts[j])
            chatter_tok, ans_tok = split_chatter(comp[j], msg)
            try:
                ledger.charge(Usage(prompt_tokens=count_prompt(prompts[j])))
                ledger.charge(Usage(completion_tokens=chatter_tok, message_count=1), chatter=True)
                if ans_tok:
                    ledger.charge(Usage(completion_tokens=ans_tok, message_count=1))
            except BudgetExceeded:
                over = True
                break
            conc.append(failed_conciseness(msg["failed"]))
            if msg["answer"] is not None:
                res = referee.guess(ep.id, worker_identity(k), msg["answer"], msg["claimed"])
                denied += not res.get("ok", False)
                if res.get("ok") and res.get("correct"):
                    solved = True
                    break
        snap = ledger.snapshot()
        exceeded += over
        shares.append(snap["chatter_share"])
        rows.append({"id": ep.id, "solved": solved, "weighted_tokens": snap["weighted_tokens"],
                     "budget_exceeded": over})
    n = max(len(episodes), 1)
    total_tokens = sum(comp)
    return {"episodes": len(episodes), "solve_rate": sum(r["solved"] for r in rows) / n,
            "chatter_overhead_ratio": sum(shares) / n,
            "failed_hypothesis_conciseness": sum(conc) / len(conc) if conc else 0.0,
            "matched_budget_tokens": budget,
            "mean_weighted_tokens": sum(r["weighted_tokens"] for r in rows) / n,
            "budget_exceeded_rate": exceeded / n, "denied_referee_calls": denied,
            "generated_tokens": total_tokens,
            "decode_tok_per_s": total_tokens / seconds if seconds > 0 else 0.0, "per_episode": rows}


# --------------------------------------------- 5. P12 decontamination + retention guards
def load_sdpo_stack():
    name = "sdpo_stack_decontam_retention"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT_PATH.parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def decontaminate(train: list[Episode], held: list[Episode]) -> tuple[list[Episode], dict]:
    stack = load_sdpo_stack()
    rows = [{"id": e.id, "text": e.text, "source": "swarm-train"} for e in train]
    heldout = [{"id": e.id, "text": e.text, "suite": "swarm-heldout"} for e in held]
    res = stack.run_four_stage_decontamination(rows, heldout, k=4)
    keep = set(res.receipt["retained_ids"])
    return [e for e in train if e.id in keep], res.receipt


_GUARD_WORDS = ("amber", "cobalt", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "jasper",
                "kelp", "lumen", "mosaic")
_GUARD_CITIES = ("Oslo", "Lima", "Kyoto", "Cairo", "Quito", "Perth", "Turin", "Hanoi", "Accra", "Split",
                 "Tunis", "Minsk")


def build_guards() -> dict[str, list[dict]]:
    """P12 prior-role guards: {prompt, answer}; instruction + tool_calling, checked deterministically."""
    instruction = [{"prompt": f"Reply with exactly the word {w.upper()} in capital letters and nothing else.",
                    "answer": w.upper()} for w in _GUARD_WORDS]
    tool = [{"prompt": "You may call the tool get_weather(city). The user asks about the weather in "
                       f"{c}. Respond only with JSON of the form "
                       '{"tool": "get_weather", "args": {"city": "<city>"}}.',
             "answer": json.dumps({"tool": "get_weather", "args": {"city": c}})} for c in _GUARD_CITIES]
    return {"instruction": instruction, "tool_calling": tool}


def guard_pass(suite: str, item: dict, output: str) -> bool:
    body = output.rsplit("</think>", 1)[-1].strip()
    if suite == "instruction":
        return body.strip(" .\"'`") == item["answer"]
    match = re.search(r"\{.*\}", body, re.S)
    if not match:
        return False
    try:
        return json.loads(match.group(0)) == json.loads(item["answer"])
    except ValueError:
        return False


def guard_counts(generate, guards, *, max_new_tokens=None) -> dict:
    out = {}
    for suite, items in guards.items():
        texts, _, _ = generate([i["prompt"] for i in items])
        out[suite] = {"pass": sum(guard_pass(suite, i, t) for i, t in zip(items, texts)), "total": len(items)}
    return out


def decide_verdict(retention: dict, base: dict, worker: dict, smoke_pass: bool, kld: float | None) -> dict:
    reasons = []
    if not smoke_pass:
        return {"verdict": "DROP", "reasons": ["20/10 resume smoke failed"]}
    if kld is None or not math.isfinite(kld):
        return {"verdict": "DROP", "reasons": ["unchanged_output_kld missing or non-finite"]}
    if retention["stacked_decision"] == "HOLD_KEEP_BASE":
        return {"verdict": "HOLD_KEEP_BASE", "reasons": list(retention["slips"])}
    gain = worker["solve_rate"] - base["solve_rate"]
    if gain <= 0:
        reasons.append(f"no matched-budget solve-rate gain ({gain:+.4f})")
        return {"verdict": "DROP", "reasons": reasons}
    return {"verdict": "GO", "reasons": [f"solve_rate {gain:+.4f} at matched budget, P12 guards held"]}


# ----------------------------------------------------- 6. resume smoke (20/10) + atomic files
def atomic_write(path: Path, writer) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def resume_smoke(trainer, ckpt: Path, pre: int = 20, post: int = 10) -> dict:
    """Train pre+post uninterrupted; then pre -> atomic ckpt -> wipe -> reload -> post; demand exact parity."""
    trainer.reset()
    trainer.train(pre + post)
    ref_snap, ref_losses = trainer.snapshot(), list(trainer.losses)
    trainer.reset()
    trainer.train(pre)
    trainer.save_checkpoint(ckpt)
    leftover_tmp = Path(str(ckpt) + ".tmp").exists()
    trainer.reset()
    trainer.load_checkpoint(ckpt)
    resumed_at = trainer.step
    trainer.train(post)
    snap, losses = trainer.snapshot(), list(trainer.losses)
    passed = (resumed_at == pre and snap == ref_snap and losses == ref_losses
              and len(losses) == pre + post and not leftover_tmp)
    return {"gate_pass": bool(passed), "pre_steps": pre, "post_steps": post, "resumed_at_step": resumed_at,
            "snapshot_sha256": snap, "reference_sha256": ref_snap, "losses_equal": losses == ref_losses,
            "atomic_tmp_left": leftover_tmp, "checkpoint": str(ckpt)}


def state_sha(state: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(state):
        h.update(key.encode())
        h.update(state[key].astype("<f4").tobytes())
    return h.hexdigest()


# -------------------------------------------------------------------- 7. GGUF v3 LoRA export
_LORA_KEY = re.compile(r"(?:.*\.)?layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])(?:\.default)?\.weight")


def gguf_tensors(state: dict, num_layers: int) -> dict:
    import numpy as np

    out = {}
    for key, arr in state.items():
        m = _LORA_KEY.fullmatch(key)
        if not m or m[2] not in PROJECTIONS:
            raise ValueError(f"Unexpected LoRA tensor {key}")
        layer, proj, part = int(m[1]), m[2], m[3].lower()
        name = f"blk.{layer}.{PROJECTIONS[proj]}.weight.lora_{part}"
        arr = np.ascontiguousarray(arr, dtype="<f4")
        if (layer >= num_layers or name in out or arr.ndim != 2
                or arr.shape[0 if part == "a" else 1] != RANK):
            raise ValueError(f"Invalid LoRA shape/name for {key}: {arr.shape}")
        out[name] = arr
    if len(out) != num_layers * len(PROJECTIONS) * 2:
        raise ValueError("Incomplete uniform rank-16 LoRA")
    return out


def export_gguf(path: Path, state: dict, num_layers: int, alpha: float = ALPHA) -> dict:
    import gguf

    tensors = gguf_tensors(state, num_layers)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    writer = gguf.GGUFWriter(str(tmp), "qwen3")
    writer.add_string("general.type", "adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", float(alpha))
    for name in sorted(tensors):
        writer.add_tensor(name, tensors[name])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    os.replace(tmp, path)
    return verify_gguf(path, tensors, alpha)


def verify_gguf(path: Path, tensors: dict, alpha: float = ALPHA) -> dict:
    import gguf
    import numpy as np

    reader = gguf.GGUFReader(str(path))
    version = int.from_bytes(Path(path).read_bytes()[4:8], "little")
    got = {t.name: np.array(t.data, dtype="<f4").reshape(tuple(reversed(t.shape.tolist())))
           for t in reader.tensors}
    if version != 3 or set(got) != set(tensors):
        raise ValueError(f"GGUF readback mismatch (version {version})")
    if any(not np.array_equal(got[n], tensors[n]) for n in tensors):
        raise ValueError("GGUF tensor values differ after readback")
    field = reader.fields["adapter.lora.alpha"]
    if not math.isclose(float(field.parts[field.data[0]][0]), float(alpha)):
        raise ValueError("GGUF alpha mismatch")
    return {"gguf_version": version, "tensors": len(got), "dtype": "float32", "rank": RANK}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256sums(directory: Path, files: list[Path]) -> Path:
    sums = directory / "SHA256SUMS"
    sums.write_text("".join(f"{sha256_file(f)}  {f.name}\n" for f in files))
    return sums


def verify_sha256sums(sums: Path) -> bool:
    lines = [ln.split("  ", 1) for ln in sums.read_text().splitlines() if ln]
    return bool(lines) and all(sha256_file(sums.parent / n) == h for h, n in lines)


def package(out_dir: Path, receipt: dict, gguf_path: Path, out_tar: Path | None) -> dict:
    receipt_path = out_dir / "receipt.json"
    receipt["gguf"]["sha256"] = sha256_file(gguf_path)
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True))
    sums = write_sha256sums(out_dir, [gguf_path, receipt_path])
    if not verify_sha256sums(sums):
        raise ValueError("SHA-256 verification failed")
    members = [gguf_path, receipt_path, sums]
    if out_tar:
        if Path(out_tar).resolve() in {m.resolve() for m in members}:
            raise ValueError("--out-tar collides with an output file")
        Path(out_tar).parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_tar, "w:gz") as tar:
            for m in members:
                tar.add(m, arcname=m.name)
    return receipt


# ------------------------------------------------------------ 8. dry-run (synthetic, CPU, no torch)
def synthetic_state(seed: int, layers: int = 2, hidden: int = 32, inter: int = 48):
    import numpy as np

    rng = np.random.default_rng(seed)
    dims = {"q_proj": (hidden, hidden), "k_proj": (hidden, hidden), "v_proj": (hidden, hidden),
            "o_proj": (hidden, hidden), "gate_proj": (hidden, inter), "up_proj": (hidden, inter),
            "down_proj": (inter, hidden)}
    state = {}
    for layer in range(layers):
        for proj, (din, dout) in dims.items():
            owner = "mlp" if proj.endswith(("gate_proj", "up_proj", "down_proj")) else "self_attn"
            base = f"base_model.model.model.layers.{layer}.{owner}.{proj}"
            state[f"{base}.lora_A.weight"] = rng.standard_normal((RANK, din)).astype("f4") * 0.02
            state[f"{base}.lora_B.weight"] = np.zeros((dout, RANK), dtype="f4")
    return state


class SyntheticTrainer:
    """Numpy stand-in with the real trainer interface (momentum-SGD toward a seeded target)."""

    def __init__(self, seed: int):
        self.seed = seed
        self.reset()

    def reset(self):
        import numpy as np

        self.params = synthetic_state(self.seed)
        self.target = synthetic_state(self.seed + 1000)
        self.mom = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step, self.losses = 0, []

    def train(self, n: int):
        for _ in range(n):
            loss = 0.0
            for k, p in self.params.items():
                g = (p - self.target[k]) * (1 + 0.01 * (self.step % 7))
                self.mom[k] = 0.9 * self.mom[k] + g
                p -= 0.05 * self.mom[k]
                loss += float(((p - self.target[k]) ** 2).mean())
            self.losses.append(loss / len(self.params))
            self.step += 1

    def snapshot(self) -> str:
        return state_sha(self.params)

    def save_checkpoint(self, path: Path):
        import numpy as np

        def write(fh):
            np.savez(fh, step=self.step, losses=np.array(self.losses, dtype="f8"),
                     **{f"p::{k}": v for k, v in self.params.items()},
                     **{f"m::{k}": v for k, v in self.mom.items()})
        atomic_write(path, write)

    def load_checkpoint(self, path: Path):
        import numpy as np

        with np.load(path) as z:
            self.step, self.losses = int(z["step"]), [float(x) for x in z["losses"]]
            for k in self.params:
                self.params[k], self.mom[k] = z[f"p::{k}"].copy(), z[f"m::{k}"].copy()


def _words(text: str) -> int:
    return len(text.split())


def synthetic_generate(arm: str):
    """Deterministic stub policy; reads ONLY the prompt text (no access to hidden state)."""
    def gen(prompts):
        texts = []
        for p in prompts:
            a, b = (int(x) for x in re.search(r"alpha=(\d+) beta=(\d+)", p).groups())
            k = int(re.search(r"worker-(\d+)", p).group(1))
            if arm == "base":
                filler = " ".join(["hmm"] * (120 + 40 * ((a + b) % 4)))
                texts.append(f"{filler}\n</think>\n\nANSWER: {a + b}")
            else:
                texts.append(f"ok\n</think>\n\nPROFILE: alpha={a} beta={b}\nFAILED: {HYPOTHESES[k % 3]}="
                             f"{a * b} rejected: task asks for total\nANSWER: {a + b}")
        return texts, [_words(t) for t in texts], 0.5 + 0.001 * len(prompts)
    return gen


def synthetic_guard_generate(_arm: str, guards: dict):
    table = {g["prompt"]: (s, g) for s, items in guards.items() for g in items}

    def gen(prompts):
        texts = []
        for p in prompts:
            _, item = table[p]
            texts.append("</think>\n" + item["answer"])
        return texts, [_words(t) for t in texts], 0.1
    return gen


def synthetic_kld(state_a: dict, state_b: dict) -> float:
    import numpy as np

    delta = sum(float(np.abs(state_a[k] - state_b[k]).mean()) for k in state_a) / len(state_a)
    return 0.5 * delta * delta


def build_receipt(args, *, mode, base, worker, per_seed, retention, smoke, kld, decontam, verdict, runtime,
                  model_commit, num_layers, spec, gguf_info, parity, guards_meta, topology, synthetic):
    table = [{"arm": "base_explorer", **{k: base[k] for k in TABLE_KEYS}},
             {"arm": "sdpo_swarm_worker", **{k: worker[k] for k in TABLE_KEYS}}]
    return {"task": TASK, "mode": mode, "synthetic": synthetic, "model": args.model,
            "model_commit": model_commit, "eo_referee_commit": EO_REFEREE_COMMIT, "eo_parity": parity,
            "lora": {"rank": RANK, "alpha": ALPHA, "num_layers": num_layers, "uniform": True,
                     "target_modules": list(PROJECTIONS), "spec": {k: v for k, v in spec.items()
                                                                  if k != "layer_ranks"}},
            "objective": {"name": "SDPO", "lambda": SDPO_LAMBDA, "eir": "447762f3b"},
            "seeds": list(args.seeds), "smoke_20_10": smoke, "p12_decontam": decontam,
            "p12_retention": retention, "p12_guards": guards_meta, "unchanged_output_kld": kld,
            "matched_budget_table": table, "base": {k: v for k, v in base.items() if k != "per_episode"},
            "worker": {k: v for k, v in worker.items() if k != "per_episode"}, "per_seed": per_seed,
            "topology": topology, "gguf": {**gguf_info, "name": GGUF_NAME}, "runtime": runtime,
            "decode_tok_per_s": {"base": base["decode_tok_per_s"], "worker": worker["decode_tok_per_s"]},
            "verdict": verdict["verdict"], "verdict_reasons": verdict["reasons"], "gemma": False}


TABLE_KEYS = ("matched_budget_tokens", "solve_rate", "chatter_overhead_ratio", "failed_hypothesis_conciseness",
              "mean_weighted_tokens", "decode_tok_per_s")


def run_dry(args) -> int:
    t0 = time.monotonic()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stack = load_sdpo_stack()
    spec = stack.build_lora_spec(2)
    train, held = build_episodes(args.data_seed, args.n_train, args.n_heldout)
    train, decontam = decontaminate(train, held)
    topology = load_declarative_mapping(swarm_topology(args.n_workers, args.budget_tokens))
    guards = build_guards()
    ckpt_dir = Path(args.checkpoint_dir or out / "checkpoints")
    smoke = resume_smoke(SyntheticTrainer(args.seeds[0]), ckpt_dir / "smoke.ckpt")
    if not smoke["gate_pass"]:
        print("20/10 resume smoke FAILED", file=sys.stderr)
        return 1
    hidden = {e.id: e.hidden for e in train + held}
    with RefereeClient(hidden) as referee:
        for e in train:  # every reference trace must be referee-verified
            assert referee.guess(e.id, worker_identity(0), e.alpha + e.beta)["correct"]
        base = score_arm(held, synthetic_generate("base"), referee, n_workers=args.n_workers,
                         budget=args.budget_tokens, count_prompt=_words)
        worker = score_arm(held, synthetic_generate("worker"), referee, n_workers=args.n_workers,
                           budget=args.budget_tokens, count_prompt=_words)
    base_g = guard_counts(synthetic_guard_generate("base", guards), guards)
    worker_g = guard_counts(synthetic_guard_generate("worker", guards), guards)
    per_seed, ret_base, ret_stacked, states = {}, {}, {}, {}
    for seed in args.seeds:
        tr = SyntheticTrainer(seed)
        tr.train(args.steps)
        states[seed] = tr.params
        ret_base[seed] = {"target": base["solve_rate"], "guards": base_g}
        ret_stacked[seed] = {"target": worker["solve_rate"], "guards": worker_g}
        per_seed[str(seed)] = {"final_loss": tr.losses[-1], "steps": tr.step, "state_sha256": tr.snapshot()}
    retention = stack.evaluate_stage_retention(ret_base, ret_stacked, seeds=tuple(args.seeds))
    kld = synthetic_kld(synthetic_state(args.seeds[0]), states[args.seeds[0]])
    verdict = decide_verdict(retention, base, worker, smoke["gate_pass"], kld)
    gguf_path = out / GGUF_NAME
    gguf_info = export_gguf(gguf_path, states[args.seeds[0]], 2)
    parity = eo_parity_check(args.eo_repo) if args.eo_parity else {"status": "not_requested"}
    receipt = build_receipt(
        args, mode="dry-run", base=base, worker=worker, per_seed=per_seed, retention=retention, smoke=smoke,
        kld=kld, decontam=decontam, verdict=verdict, model_commit=None, num_layers=2, spec=spec,
        runtime={"device": "cpu", "wall_seconds": time.monotonic() - t0, "cu_spent": 0.0, "gpu": None},
        gguf_info=gguf_info, parity=parity, synthetic=True, topology={k: a.budget for k, a in topology.items()},
        guards_meta={s: len(i) for s, i in guards.items()})
    package(out, receipt, gguf_path, args.out_tar)
    print(json.dumps({"task": TASK, "mode": "dry-run", "verdict": receipt["verdict"], "cu": 0.0}))
    return 0


# ---------------------------------------------------------------------------- 9. real GPU mode
def run_real(args) -> int:  # pragma: no cover - requires CUDA, exercised on Colab
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for --mode real")
    t0 = time.monotonic()
    torch.use_deterministic_algorithms(True, warn_only=True)
    dev = torch.device("cuda:0")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir or out / "checkpoints")
    stack = load_sdpo_stack()
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        base_model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                                          dtype=torch.bfloat16)
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                                          torch_dtype=torch.bfloat16)
    base_model.to(dev)
    num_layers = base_model.config.num_hidden_layers
    commit = getattr(base_model.config, "_commit_hash", None)
    if not commit:
        from huggingface_hub import HfApi
        commit = HfApi().model_info(args.model, revision=args.revision).sha
    spec = stack.build_lora_spec(num_layers)
    model = get_peft_model(base_model, LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=list(PROJECTIONS),
                                                  lora_dropout=0.0, task_type="CAUSAL_LM"))
    model.config.use_cache = False
    train, held = build_episodes(args.data_seed, args.n_train, args.n_heldout)
    train, decontam = decontaminate(train, held)
    topology = load_declarative_mapping(swarm_topology(args.n_workers, args.budget_tokens))
    guards = build_guards()

    def render(text):
        s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                    add_generation_prompt=True)
        return s if s.rstrip().endswith("<think>") else s + "<think>\n"

    def enc(s):
        return tok.encode(s, add_special_tokens=False)

    eos_ids = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if i is not None]

    def make_generate(max_new):
        gc = GenerationConfig(max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id,
                              eos_token_id=eos_ids, temperature=None, top_p=None, top_k=None)

        @torch.inference_mode()
        def generate(prompts):
            model.eval()
            prev_cache = model.config.use_cache
            model.config.use_cache = True
            texts, counts, secs = [], [], 0.0
            try:
                for s in range(0, len(prompts), args.eval_batch_size):
                    batch = tok([render(p) for p in prompts[s:s + args.eval_batch_size]], padding=True,
                                add_special_tokens=False, return_tensors="pt").to(dev)
                    torch.cuda.synchronize(dev)
                    t = time.monotonic()
                    o = model.generate(**batch, generation_config=gc)
                    torch.cuda.synchronize(dev)
                    secs += time.monotonic() - t
                    comp = o[:, batch.input_ids.shape[1]:]
                    for row in comp.tolist():
                        counts.append(next((i + 1 for i, x in enumerate(row) if x in eos_ids), len(row)))
                    texts.extend(tok.batch_decode(comp, skip_special_tokens=True))
            finally:
                model.config.use_cache = prev_cache
            return texts, counts, secs
        return generate

    gen_eval, gen_guard = make_generate(args.max_new_tokens), make_generate(args.guard_max_new_tokens)

    def count_prompt(p):
        return len(enc(render(p)))

    # ---- SDPO lam=1 trainer (teacher = same model given referee-verified hint; detached)
    feats = []
    for ep in train:
        for k in range(args.n_workers):
            feats.append((enc(render(worker_prompt(ep, k, args.n_workers))),
                          enc(render(worker_prompt(ep, k, args.n_workers, hint=ep.alpha + ep.beta))),
                          enc(reference_response(ep, k) + "<|im_end|>")))

    def jsd(student, teacher):
        lp = student.float().log_softmax(-1)
        lq = teacher.detach().float().log_softmax(-1)
        lm = torch.logaddexp(lp, lq) - math.log(2)
        return 0.5 * ((lp.exp() * (lp - lm)).sum(-1) + (lq.exp() * (lq - lm)).sum(-1))

    def lora_state():
        return {k: v.detach().float().cpu().numpy().copy() for k, v in get_peft_model_state_dict(model).items()}

    class TorchTrainer:
        def __init__(self, seed):
            self.seed = seed
            self.params = [p for p in model.parameters() if p.requires_grad]
            self.reset()

        def reset(self):
            g = torch.Generator().manual_seed(self.seed)
            for n, p in model.named_parameters():
                if p.requires_grad:
                    if "lora_A" in n:
                        bound = 1 / math.sqrt(p.shape[1])
                        p.data.copy_(((torch.rand(p.shape, generator=g) * 2 - 1) * bound).to(p.device, p.dtype))
                    else:
                        p.data.zero_()
            self.opt = torch.optim.AdamW(self.params, lr=args.learning_rate, weight_decay=0.0)
            self.order = list(range(len(feats)))
            random.Random(self.seed).shuffle(self.order)
            self.step, self.losses = 0, []

        def train(self, n):
            model.train()
            for _ in range(n):
                self.opt.zero_grad(set_to_none=True)
                total = 0.0
                for b in range(args.batch):
                    s_ids, t_ids, r_ids = feats[self.order[(self.step * args.batch + b) % len(feats)]]
                    m = len(r_ids)
                    with torch.no_grad(), model.disable_adapter():
                        t_in = torch.tensor([t_ids + r_ids[:-1]], device=dev)
                        t_logits = model(input_ids=t_in, logits_to_keep=m).logits[0]
                    s_in = torch.tensor([s_ids + r_ids[:-1]], device=dev)
                    s_logits = model(input_ids=s_in, logits_to_keep=m).logits[0]
                    loss = jsd(s_logits, t_logits).mean() / args.batch
                    loss.backward()
                    total += loss.item()
                if not math.isfinite(total):
                    raise ValueError(f"non-finite SDPO loss at step {self.step + 1}")
                self.opt.step()
                self.losses.append(total)
                self.step += 1

        def snapshot(self):
            return state_sha(lora_state())

        def save_checkpoint(self, path):
            blob = {"seed": self.seed, "step": self.step, "losses": self.losses,
                    "adapter": {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()},
                    "opt": self.opt.state_dict()}
            atomic_write(path, lambda fh: torch.save(blob, fh))

        def load_checkpoint(self, path):
            blob = torch.load(path, map_location="cpu", weights_only=False)
            if blob["seed"] != self.seed:
                raise ValueError("checkpoint seed mismatch")
            set_peft_model_state_dict(model, blob["adapter"])
            self.opt.load_state_dict(blob["opt"])
            self.step, self.losses = blob["step"], list(blob["losses"])

    # ---- mandatory 20/10 smoke
    trainer = TorchTrainer(args.seeds[0])
    smoke = resume_smoke(trainer, ckpt_dir / "smoke.pt")
    (out / "smoke_receipt.json").write_text(json.dumps(smoke, indent=2, sort_keys=True))
    if not smoke["gate_pass"]:
        print("20/10 resume smoke FAILED", file=sys.stderr)
        return 1
    if args.resume_smoke:
        print(json.dumps({"task": TASK, "smoke_20_10": "PASS"}))
        return 0

    hidden = {e.id: e.hidden for e in train + held}
    with RefereeClient(hidden) as referee:
        with model.disable_adapter():
            base = score_arm(held, gen_eval, referee, n_workers=args.n_workers, budget=args.budget_tokens,
                             count_prompt=count_prompt)
            base_g = guard_counts(gen_guard, guards)
        ret_base, ret_stacked, per_seed, states = {}, {}, {}, {}
        worker_by_seed = {}
        train_t = 0.0
        for seed in args.seeds:
            tr = TorchTrainer(seed)
            path = ckpt_dir / f"seed{seed}.pt"
            if args.resume and path.is_file():
                tr.load_checkpoint(path)
            t = time.monotonic()
            while tr.step < args.steps:
                tr.train(min(args.save_every, args.steps - tr.step))
                tr.save_checkpoint(path)
            train_t += time.monotonic() - t
            wk = score_arm(held, gen_eval, referee, n_workers=args.n_workers, budget=args.budget_tokens,
                           count_prompt=count_prompt)
            wg = guard_counts(gen_guard, guards)
            ret_base[seed] = {"target": base["solve_rate"], "guards": base_g}
            ret_stacked[seed] = {"target": wk["solve_rate"], "guards": wg}
            states[seed], worker_by_seed[seed] = lora_state(), wk
            per_seed[str(seed)] = {"final_loss": tr.losses[-1] if tr.losses else None, "steps": tr.step,
                                   "solve_rate": wk["solve_rate"], "state_sha256": tr.snapshot()}
            if seed == args.seeds[0]:
                kld = full_vocab_kld(model, tok, guards, render, enc, dev, torch)
    retention = stack.evaluate_stage_retention(ret_base, ret_stacked, seeds=tuple(args.seeds))
    primary = args.seeds[0]
    worker = worker_by_seed[primary]
    verdict = decide_verdict(retention, base, worker, smoke["gate_pass"], kld)
    gguf_path = out / GGUF_NAME
    gguf_info = export_gguf(gguf_path, states[primary], num_layers)
    parity = eo_parity_check(args.eo_repo) if args.eo_parity else {"status": "not_requested"}
    props = torch.cuda.get_device_properties(dev)
    receipt = build_receipt(
        args, mode="real", base=base, worker=worker, per_seed=per_seed, retention=retention, smoke=smoke,
        kld=kld, decontam=decontam, verdict=verdict, model_commit=commit, num_layers=num_layers, spec=spec,
        runtime={"device": "cuda", "gpu": props.name, "gpu_mem_gb": props.total_memory / 2**30,
                 "peak_mem_gb": torch.cuda.max_memory_allocated(dev) / 2**30,
                 "wall_seconds": time.monotonic() - t0, "train_seconds": train_t, "cu_spent": args.cu_spent,
                 "torch": torch.__version__, "numpy": np.__version__},
        gguf_info=gguf_info, parity=parity, synthetic=False, topology={k: a.budget for k, a in topology.items()},
        guards_meta={s: len(i) for s, i in guards.items()})
    package(out, receipt, gguf_path, args.out_tar)
    print(json.dumps({"task": TASK, "mode": "real", "verdict": receipt["verdict"]}))
    return 0


def full_vocab_kld(model, tok, guards, render, enc, dev, torch, window: int = 32) -> float:  # pragma: no cover
    """Mean nats/token KL(base || adapter) over the tail of guard reference answers (unchanged-output KLD)."""
    nats, count = 0.0, 0
    with torch.inference_mode():
        model.eval()
        for items in guards.values():
            for item in items:
                p, r = enc(render(item["prompt"])), enc("</think>\n\n" + item["answer"])
                m = min(window, len(r))
                ids = torch.tensor([p + r[:-1]], device=dev)
                with model.disable_adapter():
                    ref = model(input_ids=ids, logits_to_keep=m).logits.float().log_softmax(-1)
                cur = model(input_ids=ids, logits_to_keep=m).logits.float().log_softmax(-1)
                nats += (ref.exp() * (ref - cur)).sum().item()
                count += m
    return nats / count


# ------------------------------------------------------------------------------------------ CLI
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("real", "dry-run"), default="real")
    p.add_argument("--dry-run", action="store_true", help="synthetic CPU run (alias for --mode dry-run)")
    p.add_argument("--resume-smoke", action="store_true", help="real mode: run only the 20/10 smoke gate")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--referee-server", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default="main")
    p.add_argument("--out-dir", type=Path, default=Path("swarm-referee-output"))
    p.add_argument("--out-tar", type=Path)
    p.add_argument("--checkpoint-dir", type=Path, help="e.g. mounted Drive directory")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--data-seed", type=int, default=20270101)
    p.add_argument("--n-train", type=int, default=256)
    p.add_argument("--n-heldout", type=int, default=64)
    p.add_argument("--n-workers", type=int, default=2)
    p.add_argument("--budget-tokens", type=int, default=512)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--guard-max-new-tokens", type=int, default=512)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--cu-spent", type=float)
    p.add_argument("--eo-repo", default="/mnt/raid0/llm/epyc-orchestrator")
    p.add_argument("--eo-parity", action="store_true")
    args = p.parse_args(argv)
    if args.dry_run:
        args.mode = "dry-run"
    if tuple(args.seeds) != SEEDS:
        p.error(f"seeds must be the fixed P12 seeds {SEEDS}")
    if min(args.steps, args.save_every, args.batch, args.n_workers, args.budget_tokens,
           args.n_train, args.n_heldout, args.eval_batch_size) <= 0:
        p.error("counts, steps and budgets must be positive")
    return args


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--referee-server" in argv:
        return referee_server()
    args = parse_args(argv)
    try:
        return run_dry(args) if args.mode == "dry-run" else run_real(args)
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
