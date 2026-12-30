"""COLAB-MEMSP-QWEN3-4B-REPLICATE-1: Memory Self-Play (MemSP, arXiv:2612.43997v1, Apache-2.0)
single-GPU trainer + locked LoCoMo evaluator for Qwen/Qwen3-4B (LoRA r=16 BF16) with P14 stability
controls (TAM/M ratio-capping, k3 sampler KL, sampler_digest provenance).

Roles: Writer (JSON Add/Update/Delete edits, K branches), Proposer (6 deterministic gates),
Solver (BM25 top-k over the memory bank, n samples per branch).
--dry-run is CPU-only, zero-network: synthetic mini-LoCoMo + deterministic dummy policy.
The real (GPU) path imports torch/transformers/peft lazily and is Colab-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
INVALID_PENALTY = -0.5
MAX_TAR_FILE_BYTES = 30 * 1024 * 1024
GO_DELTA_PP = 3.0
GO_MAX_INVALID = 0.10
RATIO_MODES = ("TAM", "M", "cap-all", "delete")


# ----------------------------------------------------------------------------- scoring
def normalize_text(s) -> str:
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def token_f1(pred, gold) -> float:
    p, g = normalize_text(pred).split(), normalize_text(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def exact_match(pred, gold) -> float:
    return float(normalize_text(pred) == normalize_text(gold))


def count_tokens(text: str) -> int:
    return len(str(text).split())


# ----------------------------------------------------------------------------- writer
def edits_tokens_added(edits: list[dict]) -> int:
    """Gross tokens written by add/update edits. Deletes add 0 -> shrinking never refunds."""
    return sum(count_tokens(e.get("text", "")) for e in edits if e.get("op") in ("add", "update"))


def size_cost(tokens_added: int, free_fill: float, size_lambda: float) -> float:
    """No-refund size charge: max(0, tokens_added - free_fill) * size_lambda (>= 0 always)."""
    return max(0.0, tokens_added - free_fill) * size_lambda


def writer_reward(gain: float, tokens_added: int, new_total: int, budget: int,
                  free_fill: float, size_lambda: float) -> tuple[float, bool]:
    if new_total > budget:
        return INVALID_PENALTY, True
    return gain - size_cost(tokens_added, free_fill, size_lambda), False


def parse_edits(text: str) -> list[dict] | None:
    try:
        m = re.search(r"\[.*\]", text, re.DOTALL)
        obj = json.loads(m.group(0) if m else text)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, list):
        return None
    for e in obj:
        if not isinstance(e, dict) or e.get("op") not in ("add", "update", "delete"):
            return None
        if e["op"] in ("add", "update") and not isinstance(e.get("text"), str):
            return None
        if e["op"] in ("update", "delete") and "id" not in e:
            return None
    return obj


def apply_edits(bank: dict, edits: list[dict] | None, budget: int) -> tuple[dict, bool, str]:
    """Return (new_bank, valid, reason). Invalid -> bank unchanged."""
    if edits is None:
        return bank, False, "malformed"
    entries = dict(bank["entries"])
    nxt = bank["next"]
    for e in edits:
        if e["op"] == "add":
            entries[f"m{nxt}"] = e["text"]
            nxt += 1
        elif str(e["id"]) not in entries:
            return bank, False, "unknown_id"
        elif e["op"] == "update":
            entries[str(e["id"])] = e["text"]
        else:
            del entries[str(e["id"])]
    new = {"next": nxt, "entries": entries}
    if bank_tokens(new) > budget:
        return bank, False, "over_budget"
    return new, True, "ok"


def new_bank() -> dict:
    return {"next": 0, "entries": {}}


def bank_tokens(bank: dict) -> int:
    return sum(count_tokens(t) for t in bank["entries"].values())


# ----------------------------------------------------------------------------- retrieval
def bm25_search(query: str, entries: list[str], k: int = 36) -> list[str]:
    docs = [normalize_text(e).split() for e in entries]
    q = normalize_text(query).split()
    if not docs:
        return []
    avg = sum(len(d) for d in docs) / len(docs) or 1.0
    df = Counter(t for d in docs for t in set(d))
    scores = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        s = 0.0
        for t in q:
            if t in tf:
                idf = math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * 2.5 / (tf[t] + 1.5 * (0.25 + 0.75 * len(d) / avg))
        scores.append((-s, i))
    scores.sort()
    return [entries[i] for _, i in scores[:k]]


# ----------------------------------------------------------------------------- proposer gates
GATE_NAMES = ("format", "non_empty", "unique", "dedup", "type_contract", "multihop_blind")


def question_key(q: str) -> str:
    return hashlib.sha256(normalize_text(q).encode()).hexdigest()[:16]


def run_gates(raw: str, turns: dict[str, str], seen: set[str], blind_reader=None) -> tuple[bool, str, dict | None]:
    """6 deterministic gates. turns: turn_id -> text. Returns (ok, failed_gate_or_'ok', item)."""
    try:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        item = json.loads(m.group(0) if m else raw)
    except (ValueError, TypeError):
        return False, "format", None
    if not (isinstance(item, dict) and isinstance(item.get("question"), str)
            and isinstance(item.get("answer"), (str, int, float))
            and isinstance(item.get("evidence"), list) and item.get("type") in ("single_hop", "multi_hop")):
        return False, "format", None
    q, a, ev = item["question"].strip(), str(item["answer"]).strip(), item["evidence"]
    ev = [str(e).strip().strip("[]") for e in ev]
    if not q or not a or not ev:
        return False, "non_empty", None
    if normalize_text(a) in normalize_text(q) or any(e not in turns for e in ev):
        return False, "unique", None  # answer leaks in question / evidence not in session
    key = question_key(q)
    if key in seen:
        return False, "dedup", None
    if (item["type"] == "single_hop") != (len(set(ev)) == 1):
        return False, "type_contract", None
    if item["type"] == "multi_hop" and blind_reader is not None:
        for e in ev:  # no single evidence turn may suffice
            if token_f1(blind_reader(q, [turns[e]]), a) >= 0.5:
                return False, "multihop_blind", None
    item = {"question": q, "answer": a, "evidence": list(ev), "type": item["type"]}
    seen.add(key)
    return True, "ok", item


# ----------------------------------------------------------------------------- rewards
def debiased_discrimination(p: list[float], n: int) -> float:
    """d(q) = clip(4*max(0, var_between - binomial_noise), 0, 1). p[k] = mean solver score on branch k."""
    K = len(p)
    if K < 2:
        return 0.0
    pbar = sum(p) / K
    var_between = sum((x - pbar) ** 2 for x in p) / K
    noise = sum(x * (1 - x) / max(1, n - 1) for x in p) / K * (K - 1) / K
    return min(1.0, max(0.0, 4.0 * max(0.0, var_between - noise)))


def proposer_reward(d: float, alpha: float = 0.2) -> float:
    return alpha + (1 - alpha) * d


def discounted_gain(gains: list[float], gamma: float = 0.9) -> float:
    if not gains:
        return 0.0
    w = [gamma ** i for i in range(len(gains))]
    return sum(x * g for x, g in zip(w, gains)) / sum(w)


# ----------------------------------------------------------------------------- P14 stability
def ratio_effective(ratios: list[float], adv: float, mode: str, eps: float = 0.2) -> tuple[list[float], int]:
    """TAM: asymmetric trust-region mask (zero adv>0&r>1+eps or adv<0&r<1-eps);
    M: symmetric mask outside [1-eps,1+eps]; cap-all: clamp ratio into band;
    delete: drop whole sequence if any token outside band. Returns (effective ratios, n_clipped)."""
    lo, hi = 1 - eps, 1 + eps
    if mode == "TAM":
        out = [0.0 if (adv > 0 and r > hi) or (adv < 0 and r < lo) else r for r in ratios]
    elif mode == "M":
        out = [r if lo <= r <= hi else 0.0 for r in ratios]
    elif mode == "cap-all":
        out = [min(hi, max(lo, r)) for r in ratios]
    elif mode == "delete":
        out = list(ratios) if all(lo <= r <= hi for r in ratios) else [0.0] * len(ratios)
    else:
        raise ValueError(f"unknown ratio mode {mode}")
    clipped = sum(1 for a, b in zip(ratios, out) if a != b)
    return out, clipped


def k3_kl(logp: list[float], ref_logp: list[float]) -> list[float]:
    """k3 estimator of KL(pi||ref) per token: exp(d) - d - 1, d = ref - logp. Always >= 0."""
    return [math.exp(d) - d - 1.0 for d in (r - lp for lp, r in zip(logp, ref_logp))]


def sampler_digest(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def stability_loss(samples: list[dict], mode: str, eps: float, kl_beta: float) -> dict:
    """Pure-python loss summary over samples {adv, old_lp, new_lp, ref_lp}."""
    tot, ntok, nclip, kls = 0.0, 0, 0, []
    for s in samples:
        ratios = [math.exp(n - o) for n, o in zip(s["new_lp"], s["old_lp"])]
        eff, c = ratio_effective(ratios, s["adv"], mode, eps)
        kl = k3_kl(s["new_lp"], s["ref_lp"])
        tot += sum(-s["adv"] * e + kl_beta * k for e, k in zip(eff, kl))
        ntok += len(ratios)
        nclip += c
        kls.extend(kl)
    return {"loss": tot / max(1, ntok), "clip_frac": nclip / max(1, ntok),
            "kl_k3": sum(kls) / max(1, len(kls)), "tokens": ntok, "samples": len(samples)}


# ----------------------------------------------------------------------------- data
def make_synthetic_locomo(n_conv: int = 10, n_sessions: int = 3) -> list[dict]:
    people = ["Alice", "Bob", "Carol", "Dave", "Erin", "Frank", "Grace", "Heidi", "Ivan", "Judy",
              "Karl", "Lena", "Mona", "Nate", "Olga", "Pete", "Quinn", "Rosa", "Sam", "Tina"]
    fruits = ["mango", "kiwi", "plum", "pear", "fig", "lime", "peach", "grape", "melon", "cherry"]
    colors = ["brown", "black", "white", "golden", "gray", "red", "tan", "cream", "spotted", "blue"]
    dogs = ["Rex", "Max", "Bella", "Luna", "Milo", "Coco", "Rocky", "Daisy", "Zeus", "Pixie"]
    convs = []
    for c in range(n_conv):
        sessions, qa = [], []
        for s in range(1, n_sessions + 1):
            i = c * n_sessions + s - 1
            who, fr = people[i % 20], fruits[(i * 3 + c) % 10]
            dog, col = dogs[(i * 7 + c) % 10] + str(i), colors[(i * 11 + s) % 10]
            t = [{"id": f"D{s}:{j}", "speaker": who, "text": x} for j, x in enumerate([
                f"{who}{i} said the favorite fruit of {who}{i} is {fr}.",
                f"{who}{i} owns a dog named {dog}.",
                f"{dog} has a {col} coat.",
                "Anyway the weather today was fine."], 1)]
            sessions.append({"id": s, "turns": t})
            qa.append({"question": f"What is the favorite fruit of {who}{i}?", "answer": fr,
                       "evidence": [f"D{s}:1"], "category": 1})
            qa.append({"question": f"What coat does the dog owned by {who}{i} have?", "answer": col,
                       "evidence": [f"D{s}:2", f"D{s}:3"], "category": 2})
        convs.append({"id": f"conv-{c}", "sessions": sessions, "qa": qa})
    return convs


def parse_locomo(raw: list[dict]) -> list[dict]:
    convs = []
    for ci, item in enumerate(raw):
        conv = item["conversation"]
        keys = sorted((k for k in conv if re.fullmatch(r"session_\d+", k)), key=lambda k: int(k.split("_")[1]))
        sessions = [{"id": int(k.split("_")[1]),
                     "turns": [{"id": t["dia_id"], "speaker": t["speaker"], "text": t["text"]} for t in conv[k]]}
                    for k in keys]
        qa = [{"question": q["question"], "answer": str(q["answer"]), "evidence": list(q.get("evidence", [])),
               "category": int(q["category"])} for q in item["qa"] if "answer" in q and q.get("category") != 5]
        convs.append({"id": item.get("sample_id", f"conv-{ci}"), "sessions": sessions, "qa": qa})
    return convs


def load_locomo(path: str | None) -> tuple[list[dict], str]:
    if path:
        blob = Path(path).read_bytes()
    else:
        import urllib.request
        with urllib.request.urlopen(LOCOMO_URL, timeout=60) as r:
            blob = r.read()
    return parse_locomo(json.loads(blob)), hashlib.sha256(blob).hexdigest()


def split_train_test(convs: list[dict], n_train: int = 4) -> tuple[list[dict], list[dict]]:
    train, test = convs[:n_train], convs[n_train:]
    assert_disjoint(train, test)
    return train, test


def assert_disjoint(train: list[dict], test: list[dict]) -> None:
    ids = {c["id"] for c in train} & {c["id"] for c in test}
    qs = {question_key(q["question"]) for c in train for q in c["qa"]} & \
         {question_key(q["question"]) for c in test for q in c["qa"]}
    if ids or qs:
        raise AssertionError(f"train/test overlap: conv_ids={sorted(ids)} shared_questions={len(qs)}")


def turn_map(session: dict) -> dict[str, str]:
    return {t["id"]: f"{t['speaker']}: {t['text']}" for t in session["turns"]}


def session_of(turn_id: str) -> int:
    m = re.match(r"D(\d+):", turn_id)
    return int(m.group(1)) if m else -1


# ----------------------------------------------------------------------------- dummy policy
def _u(*parts) -> float:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:12], 16) / float(1 << 48)


class DummyPolicy:
    """Deterministic CPU policy. Oracle gives it the facts; `skill` params improve with training."""

    def __init__(self, convs: list[dict], seed: int = 0, trained: bool = False):
        self.seed = seed
        self.keep, self.solve_p, self.invalid_p = 0.55, 0.70, 0.12
        self.oracle = {q["question"]: q for c in convs for q in c["qa"]}
        self.turn_text = {(c["id"], t["id"]): t for c in convs for s in c["sessions"] for t in s["turns"]}
        self.trained = trained

    def clone(self):
        p = DummyPolicy([], self.seed, self.trained)
        p.oracle, p.turn_text = self.oracle, self.turn_text
        p.keep, p.solve_p, p.invalid_p = self.keep, self.solve_p, self.invalid_p
        return p

    def write(self, conv, sess, bank, budget, branch, tag):
        edits = []
        if _u(self.seed, "inv", conv["id"], sess["id"], branch, tag) < self.invalid_p:
            edits = [{"op": "add", "text": " ".join(["filler"] * (budget + 5))}]
            return json.dumps(edits), "write-prompt"
        for t in sess["turns"]:
            if _u(self.seed, "keep", conv["id"], t["id"], branch, tag) < self.keep:
                edits.append({"op": "add", "text": f"[{t['id']}] {t['speaker']}: {t['text']}"})
        return json.dumps(edits), "write-prompt"

    def propose(self, conv, sess, history):
        ids = {t["id"] for t in sess["turns"]}
        out = [json.dumps({"question": q["question"], "answer": q["answer"], "evidence": q["evidence"],
                           "type": "multi_hop" if len(q["evidence"]) > 1 else "single_hop"})
               for q in conv["qa"] if set(q["evidence"]) <= ids]
        if out:
            out += [out[0], "not json at all", json.dumps({"question": "", "answer": "", "evidence": [], "type": "single_hop"})]
        return [(o, "propose-prompt") for o in out]

    def solve(self, question, entries, tag):
        q = self.oracle.get(question)
        if q is None:
            return "unknown", "solve-prompt"
        blob = " ".join(entries)
        if all(f"[{e}]" in blob for e in q["evidence"]) and _u(self.seed, "solve", question, tag, len(entries)) < self.solve_p:
            return q["answer"], "solve-prompt"
        return "unknown", "solve-prompt"

    def score_samples(self, samples, step):
        for i, s in enumerate(samples):
            n = max(1, count_tokens(s["text"]))
            s["old_lp"] = [-1.0 - _u("o", i, j) for j in range(n)]
            s["new_lp"] = [o + 0.6 * (_u("n", step, i, j) - 0.5) for j, o in enumerate(s["old_lp"])]
            s["ref_lp"] = [o - 0.05 * _u("r", i, j) for j, o in enumerate(s["old_lp"])]

    def train_step(self, samples, cfg):
        stats = stability_loss(samples, cfg["ratio_mode"], cfg["clip_eps"], cfg["sampler_kl_beta"])
        kept = 1.0 - stats["clip_frac"]
        self.keep += 0.12 * (1 - self.keep) * kept
        self.solve_p += 0.06 * (1 - self.solve_p) * kept
        self.invalid_p *= 1 - 0.3 * kept
        self.trained = True
        return stats

    def save(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        (d / "dummy_adapter_state.json").write_text(json.dumps(
            {"keep": self.keep, "solve_p": self.solve_p, "invalid_p": self.invalid_p}))


# ----------------------------------------------------------------------------- real policy (Colab GPU)
class HFPolicy:  # pragma: no cover - requires GPU + network
    def __init__(self, model_name: str, cfg: dict, trainable: bool = True):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.cfg = torch, cfg
        self.tok = AutoTokenizer.from_pretrained(model_name)
        base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="cuda")
        self.model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear",
                                                     task_type="CAUSAL_LM"))
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=cfg.get("lr", 1e-5))
        self.trainable = trainable

    def _chat_prompt(self, prompt):
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    def generate_batch(self, prompts: list[str], max_new: int, do_sample: bool,
                       temp: float = 0.7, batch_size: int = 16) -> list[str]:
        """Generate one continuation per rendered chat prompt, preserving input order."""
        if not prompts:
            return []
        self.model.eval()
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        sampling = {"temperature": temp, "top_p": 0.95} if do_sample else {}
        predictions = []
        with self.torch.inference_mode():
            for i in range(0, len(prompts), batch_size):
                enc = self.tok(prompts[i:i + batch_size], return_tensors="pt", padding=True,
                               truncation=True, max_length=3584).to("cuda")
                out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=do_sample,
                                          pad_token_id=self.tok.pad_token_id, **sampling)
                predictions.extend(self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                                         skip_special_tokens=True))
        return predictions

    def _gen(self, prompt, max_new=384, temperature=0.8):
        text = self._chat_prompt(prompt)
        return self.generate_batch([text], max_new, temperature > 0, temperature)[0], text

    def _write_prompt(self, sess, bank, budget):
        mem = json.dumps(bank["entries"])
        turns = "\n".join(f"[{t['id']}] {t['speaker']}: {t['text']}" for t in sess["turns"][:24])
        return (f"Maintain a concise memory bank (max {budget} words). Current bank: {mem}\n"
                f"New session:\n{turns}\n"
                'Output ONLY a valid JSON array of 1 to 3 short edits (no markdown, no explanation). Example:\n'
                '[{"op":"add","text":"Alice works as a nurse in Boston."}]')

    def write(self, conv, sess, bank, budget, branch, tag):
        return self._gen(self._write_prompt(sess, bank, budget), max_new=256, temperature=0.7)

    def write_batch(self, requests: list[tuple[dict, dict, dict, int]], batch_size: int = 8,
                    deterministic: bool = False) -> list[tuple[str, str]]:
        prompts = [self._chat_prompt(self._write_prompt(sess, bank, budget))
                   for _, sess, bank, budget in requests]
        return list(zip(self.generate_batch(prompts, 256, not deterministic, batch_size=batch_size), prompts))

    def propose(self, conv, sess, history):
        turns = "\n".join(f"[{t['id']}] {t['speaker']}: {t['text']}" for t in sess["turns"][:24])
        sample_id = sess["turns"][0]["id"] if sess["turns"] else "S1:0"
        p = (f"Session:\n{turns}\nHistory:\n" + "\n".join(history[:6]) +
             f'\nOutput 3 JSON objects (one per line, no markdown) using EXACT turn IDs shown in brackets (e.g. "{sample_id}"):\n'
             f'{{"question":"What job does Alice have?","answer":"nurse","evidence":["{sample_id}"],"type":"single_hop"}}')
        text, prompt = self._gen(p, max_new=300, temperature=0.8)
        return [(ln, prompt) for ln in text.splitlines() if "{" in ln and "}" in ln]

    def _solve_prompt(self, question, entries):
        return "Memory:\n" + "\n".join(entries) + f"\nAnswer concisely in a few words using only the memory.\nQ: {question}\nA:"

    def solve(self, question, entries, tag):
        return self._gen(self._solve_prompt(question, entries), max_new=32, temperature=0.6)

    def solve_batch(self, prompts_qa: list[tuple[str, list[str]]], batch_size: int = 16,
                    do_sample: bool = False, temp: float = 0.7) -> list[str] | list[tuple[str, str]]:
        """Return answers for evaluation or (answer, rendered prompt) pairs for sampled rollouts."""
        prompts = [self._chat_prompt(self._solve_prompt(q, entries)) for q, entries in prompts_qa]
        predictions = self.generate_batch(prompts, 32, do_sample, temp, batch_size)
        return list(zip(predictions, prompts)) if do_sample else predictions

    def _logps(self, prompt, text, ref=False):
        torch = self.torch
        pi = self.tok(prompt, return_tensors="pt", truncation=True, max_length=3584)["input_ids"].cuda()
        ci = self.tok(text, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=512)["input_ids"].cuda()
        if ci.shape[1] == 0:
            return torch.zeros(0, device=pi.device, dtype=torch.float32)
        ids = torch.cat([pi, ci], 1)
        if ref:
            with torch.no_grad(), self.model.disable_adapter():
                lg = self.model(ids, use_cache=False).logits[0, pi.shape[1] - 1:-1].float()
        else:
            lg = self.model(ids, use_cache=False).logits[0, pi.shape[1] - 1:-1].float()
        return torch.log_softmax(lg, -1).gather(-1, ci[0].unsqueeze(-1)).squeeze(-1)

    def score_samples(self, samples, step):
        self.model.eval()
        for s in samples:
            with self.torch.no_grad():
                s["old_lp"] = self._logps(s["prompt"], s["text"]).tolist()
                s["ref_lp"] = self._logps(s["prompt"], s["text"], ref=True).tolist()
            s["new_lp"] = list(s["old_lp"])

    def train_step(self, samples, cfg):
        torch = self.torch
        self.model.train()
        self.opt.zero_grad()
        agg = {"loss": 0.0, "clip_frac": 0.0, "kl_k3": 0.0, "tokens": 0, "samples": 0}
        lo, hi = 1 - cfg["clip_eps"], 1 + cfg["clip_eps"]
        valid_samples = [s for s in samples if len(s.get("old_lp", ())) > 0]
        denom = max(1, len(valid_samples))
        for s in valid_samples:
            lp = self._logps(s["prompt"], s["text"])
            if lp.numel() == 0:
                continue
            old, ref = torch.tensor(s["old_lp"], device=lp.device), torch.tensor(s["ref_lp"], device=lp.device)
            r = torch.exp(torch.clamp(lp - old, -20.0, 20.0))
            mode, adv = cfg["ratio_mode"], s["adv"]
            if mode == "TAM":
                keep = ~(((adv > 0) & (r > hi)) | ((adv < 0) & (r < lo)))
            elif mode == "M":
                keep = (r >= lo) & (r <= hi)
            elif mode == "delete":
                keep = torch.ones_like(r, dtype=torch.bool) & bool(((r >= lo) & (r <= hi)).all())
            else:
                keep = torch.ones_like(r, dtype=torch.bool)
            eff = torch.clamp(r, lo, hi) if mode == "cap-all" else r * keep
            d = torch.clamp(ref - lp, -20.0, 20.0)
            kl = torch.exp(d) - d - 1
            loss = (-adv * eff + cfg["sampler_kl_beta"] * kl).mean() / denom
            loss.backward()
            agg["loss"] += float(loss.detach()) * denom
            agg["clip_frac"] += float((~keep).float().mean())
            agg["kl_k3"] += float(kl.detach().mean())
            agg["tokens"] += int(r.numel())
            agg["samples"] += 1
        if agg["samples"] > 0:
            torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.0)
            self.opt.step()
        self.opt.zero_grad()
        n = max(1, agg["samples"])
        agg["clip_frac"] /= n
        agg["kl_k3"] /= n
        agg["loss"] /= n
        return agg

    def save(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(d))

    def clone(self):
        return self


# ----------------------------------------------------------------------------- self-play
class Deadline(Exception):
    pass


def make_blind_reader(policy):
    return lambda q, texts: policy.solve(q, texts, "blind")[0]


def solver_scores(policy, question, ref, entries, n, k_ret, tag):
    ret = bm25_search(question, entries, k_ret)
    outs = [policy.solve(question, ret, f"{tag}-{i}") for i in range(n)]
    return [token_f1(o[0], ref) for o in outs], outs


def batch_solver_rollouts(policy, items, branches, bank, sess_id, n, k_ret):
    requests, offsets, prev_offsets = [], {}, {}
    branch_entries = [list(b["bank"]["entries"].values()) for b in branches]
    prev_entries = list(bank["entries"].values())
    for i, (item, _, _) in enumerate(items):
        question = item["question"]
        for k, entries in enumerate(branch_entries):
            offsets[i, k] = len(requests)
            requests.extend([(question, bm25_search(question, entries, k_ret))] * n)
        if branches and max(session_of(e) for e in item["evidence"]) == sess_id and question not in prev_offsets:
            prev_offsets[question] = len(requests)
            requests.extend([(question, bm25_search(question, prev_entries, k_ret))] * n)
    outs = policy.solve_batch(requests, do_sample=True, temp=0.7, batch_size=16) if requests else []
    return ({key: outs[start:start + n] for key, start in offsets.items()},
            {key: outs[start:start + n] for key, start in prev_offsets.items()})


def self_play_step(policy, convs, step, cfg, seen):
    K, n, kr = cfg["K"], cfg["n"], cfg["retrieval_k"]
    conv = convs[step % len(convs)]
    bank = new_bank()
    samples, wr_all, pr_all, f1_all, inv, nwrite, gate_fail, n_q = [], [], [], [], 0, 0, Counter(), 0
    # Sample a bounded session window per step (matches MemSP endpoint sampling; prevents 30-session/step blowup).
    max_sess = cfg.get("sessions_per_step", 2)
    sess_list = conv["sessions"]
    if len(sess_list) > max_sess:
        start_s = (step * max_sess) % max(1, len(sess_list) - max_sess + 1)
        sess_list = sess_list[start_s:start_s + max_sess]
    for sess in sess_list:
        budget = cfg["budget_tokens"] * sess["id"]
        free_fill = cfg["beta"] * budget
        turns = turn_map(sess)
        proposals = policy.propose(conv, sess, list(bank["entries"].values()))
        items = []
        for raw, prm in proposals:
            ok, why, item = run_gates(raw, turns, seen, make_blind_reader(policy))
            if ok:
                items.append((item, raw, prm))
            else:
                gate_fail[why] += 1
        branches = []
        if hasattr(policy, "write_batch"):
            writes = policy.write_batch([(conv, sess, bank, budget)] * K, deterministic=False)
        else:
            writes = (policy.write(conv, sess, bank, budget, k, f"s{step}") for k in range(K))
        for text, prm in writes:
            edits = parse_edits(text)
            nb, valid, _ = apply_edits(bank, edits, budget)
            added = edits_tokens_added(edits) if edits else 0
            branches.append({"text": text, "prompt": prm, "bank": nb, "valid": valid, "added": added,
                             "new_total": bank_tokens(nb) if valid else budget + 1})
        prev_scores = {}
        gains = [[] for _ in range(K)]
        batch_solve = hasattr(policy, "solve_batch")
        if batch_solve:
            rollouts, prev_rollouts = batch_solver_rollouts(policy, items, branches, bank, sess["id"], n, kr)
        for i, (item, raw, prm) in enumerate(items):
            ev_sess = max(session_of(e) for e in item["evidence"])
            pk = []
            for k, b in enumerate(branches):
                if batch_solve:
                    outs = rollouts[i, k]
                    sc = [token_f1(text, item["answer"]) for text, _ in outs]
                else:
                    sc, outs = solver_scores(policy, item["question"], item["answer"],
                                             list(b["bank"]["entries"].values()), n, kr, f"{step}-{k}")
                pk.append(sum(sc) / len(sc))
                mean = pk[-1]
                for (o, sprm), s in zip(outs, sc):
                    samples.append({"role": "solver", "prompt": sprm, "text": o, "raw": s, "grp": f"sol{k}"})
                f1_all.append(mean)
                if ev_sess == sess["id"]:
                    key = item["question"]
                    if key not in prev_scores:
                        if batch_solve:
                            prev_scores[key] = [token_f1(text, item["answer"]) for text, _ in prev_rollouts[key]]
                        else:
                            prev_scores[key] = solver_scores(policy, key, item["answer"],
                                                             list(bank["entries"].values()), n, kr, f"prev{step}")[0]
                    gains[k].append(mean - sum(prev_scores[key]) / n)
            d = debiased_discrimination(pk, n)
            rp = proposer_reward(d, cfg["alpha"])
            pr_all.append(rp)
            n_q += 1
            samples.append({"role": "proposer", "prompt": prm, "text": raw, "raw": rp, "grp": "prop"})
        for k, b in enumerate(branches):
            r, invalid = writer_reward(discounted_gain(gains[k]), b["added"], b["new_total"], budget,
                                       free_fill, cfg["size_lambda"])
            b["reward"], nwrite, inv = r, nwrite + 1, inv + int(invalid)
            wr_all.append(r)
            samples.append({"role": "writer", "prompt": b["prompt"], "text": b["text"], "raw": r, "grp": "writer"})
        valid_b = [b for b in branches if b["valid"]]
        bank = max(valid_b, key=lambda b: b["reward"])["bank"] if valid_b else bank
    groups = {}
    for s in samples:
        groups.setdefault(s["grp"], []).append(s["raw"])
    for s in samples:
        g = groups[s["grp"]]
        s["adv"] = s["raw"] - sum(g) / len(g)
    cap = cfg["max_train_samples"]
    train = samples if len(samples) <= cap else random.Random(step).sample(samples, cap)
    policy.score_samples(train, step)
    stats = policy.train_step(train, cfg)
    def mean(x):
        return round(sum(x) / len(x), 6) if x else 0.0
    return {"step": step + 1, "conv": conv["id"], "writer_reward": mean(wr_all), "proposer_reward": mean(pr_all),
            "solver_f1": mean(f1_all), "invalid_writer_rate": round(inv / max(1, nwrite), 4),
            "questions": n_q, "gate_rejections": dict(gate_fail), "loss": round(stats["loss"], 6),
            "clip_frac": round(stats["clip_frac"], 6), "kl_k3": round(stats["kl_k3"], 6),
            "train_samples": stats["samples"], "ratio_mode": cfg["ratio_mode"],
            "sampler_digest": cfg["sampler_digest"]}


# ----------------------------------------------------------------------------- evaluation
def evaluate(policy, test_convs, cfg, tag):
    started = time.perf_counter()
    rows, inv, nw, mem_tokens = [], 0, 0, []
    banks = [new_bank() for _ in test_convs]
    for s in range(max((len(conv["sessions"]) for conv in test_convs), default=0)):
        active = [(i, conv, conv["sessions"][s]) for i, conv in enumerate(test_convs)
                  if s < len(conv["sessions"])]
        requests = [(conv, sess, banks[i], cfg["budget_tokens"] * sess["id"]) for i, conv, sess in active]
        if hasattr(policy, "write_batch"):
            writes = policy.write_batch(requests, deterministic=True)
        else:
            writes = (policy.write(*request, 0, "eval") for request in requests)
        for (i, _, _), (_, _, bank, budget), (text, _) in zip(active, requests, writes):
            banks[i], valid, _ = apply_edits(bank, parse_edits(text), budget)
            nw += 1
            inv += int(not valid)
    for conv, bank in zip(test_convs, banks):
        mem_tokens.append(bank_tokens(bank))
        entries = list(bank["entries"].values())
        if hasattr(policy, "solve_batch"):
            qa_inputs = [(q["question"], bm25_search(q["question"], entries, cfg["retrieval_k"])) for q in conv["qa"]]
            preds = policy.solve_batch(qa_inputs, batch_size=16)
            for q, pred in zip(conv["qa"], preds):
                rows.append({"cat": q["category"], "f1": token_f1(pred, q["answer"]), "em": exact_match(pred, q["answer"])})
        else:
            for q in conv["qa"]:
                ret = bm25_search(q["question"], entries, cfg["retrieval_k"])
                pred = policy.solve(q["question"], ret, "eval")[0]
                rows.append({"cat": q["category"], "f1": token_f1(pred, q["answer"]), "em": exact_match(pred, q["answer"])})
    dt = time.perf_counter() - started
    print(f"[eval] {tag} done in {dt:.1f}s (convs={len(test_convs)} qa={len(rows)})", flush=True)
    return {"rows": rows, "invalid_writer_rate": inv / max(1, nw), "mean_memory_tokens": sum(mem_tokens) / max(1, len(mem_tokens))}


def macro_f1(f1s: list[float], cats: list[int]) -> float:
    by: dict[int, list[float]] = {}
    for f, c in zip(f1s, cats):
        by.setdefault(c, []).append(f)
    return sum(sum(v) / len(v) for v in by.values()) / max(1, len(by))


def paired_bootstrap_delta(a: list[float], b: list[float], cats: list[int], n_boot: int = 1000, seed: int = 0) -> dict:
    """Delta macro-F1 (b - a), paired resampling of questions."""
    rng = random.Random(seed)
    N = len(a)
    deltas = []
    for _ in range(n_boot):
        idx = [rng.randrange(N) for _ in range(N)]
        deltas.append(macro_f1([b[i] for i in idx], [cats[i] for i in idx]) -
                      macro_f1([a[i] for i in idx], [cats[i] for i in idx]))
    deltas.sort()
    return {"delta": macro_f1(b, cats) - macro_f1(a, cats), "ci_lo": deltas[int(0.025 * n_boot)],
            "ci_hi": deltas[min(n_boot - 1, int(0.975 * n_boot))]}


def summarize_arm(ev: dict) -> dict:
    rows = ev["rows"]
    cats = sorted({r["cat"] for r in rows})
    return {"macro_f1": macro_f1([r["f1"] for r in rows], [r["cat"] for r in rows]),
            "per_category_f1": {str(c): sum(r["f1"] for r in rows if r["cat"] == c) / sum(1 for r in rows if r["cat"] == c) for c in cats},
            "exact_match": sum(r["em"] for r in rows) / max(1, len(rows)),
            "mean_memory_tokens": ev["mean_memory_tokens"], "invalid_writer_rate": ev["invalid_writer_rate"]}


def go_drop(delta_pp: float, ci_lo_pp: float, invalid_rate: float) -> str:
    return "GO" if delta_pp >= GO_DELTA_PP and ci_lo_pp > 0 and invalid_rate <= GO_MAX_INVALID else "DROP"


# ----------------------------------------------------------------------------- export
def write_export(out_dir: Path, out_tar: Path | None, receipt: dict, metrics: list[dict]) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {"eval_receipt.json": receipt, "step_metrics.json": metrics}
    for name, obj in files.items():
        (out_dir / name).write_text(json.dumps(obj, indent=1, sort_keys=True))
    sums = "".join(f"{hashlib.sha256((out_dir / n).read_bytes()).hexdigest()}  {n}\n" for n in sorted(files))
    (out_dir / "SHA256SUMS").write_text(sums)
    members = [out_dir / n for n in (*sorted(files), "SHA256SUMS")]
    members = [m for m in members if m.stat().st_size <= MAX_TAR_FILE_BYTES]  # adapters never in tar
    if out_tar:
        out_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_tar, "w:gz") as tf:
            for m in members:
                tf.add(m, arcname=m.name)
    return {"files": [m.name for m in members]}


# ----------------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.40)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--size-lambda", type=float, default=0.01)
    ap.add_argument("--budget-tokens", type=int, default=None)
    ap.add_argument("--retrieval-k", type=int, default=36)
    ap.add_argument("--ratio-mode", choices=RATIO_MODES, default="TAM")
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--sampler-kl-beta", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-train-samples", type=int, default=64)
    ap.add_argument("--max-runtime-sec", type=float, default=2700)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--locomo-json", default=None)
    ap.add_argument("--out-dir", default="memsp_out")
    ap.add_argument("--out-tar", default=None)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    t0 = time.time()
    steps = a.steps if a.steps is not None else (5 if a.dry_run else 25)
    cfg = {"K": a.K, "n": a.n, "beta": a.beta, "alpha": a.alpha, "size_lambda": a.size_lambda,
           "budget_tokens": a.budget_tokens or (60 if a.dry_run else 400), "retrieval_k": a.retrieval_k,
           "ratio_mode": a.ratio_mode, "clip_eps": a.clip_eps, "sampler_kl_beta": a.sampler_kl_beta,
           "lr": a.lr, "max_train_samples": a.max_train_samples}
    samp = {"model": a.model, "temperature": 0.8, "top_p": 0.95, "seed": a.seed, "steps": steps, **cfg}
    cfg["sampler_digest"] = sampler_digest(samp)
    locomo_sha = None
    if a.dry_run:
        convs = make_synthetic_locomo()
    else:
        convs, locomo_sha = load_locomo(a.locomo_json)
        print(f"[locomo] sha256={locomo_sha} convs={len(convs)}", flush=True)
    train, test = split_train_test(convs, 4)
    if a.dry_run:
        policy = DummyPolicy(convs, a.seed)
        base = DummyPolicy(convs, a.seed)
    else:
        policy = HFPolicy(a.model, cfg)
        base = policy
    out_dir = Path(a.out_dir)
    n_test_q = sum(len(c["qa"]) for c in test)
    cfg_eval = dict(cfg)
    # base eval first (identical protocol), before training mutates LoRA weights
    if not a.dry_run:
        with policy.model.disable_adapter():
            base_ev = evaluate(base, test, cfg_eval, "base")
    else:
        base_ev = evaluate(base, test, cfg_eval, "base")
    metrics, seen, stopped = [], set(), False
    for step in range(steps):
        if time.time() - t0 > a.max_runtime_sec:
            stopped = True
            break
        started = time.perf_counter()
        m = self_play_step(policy, train, step, cfg, seen)
        m["elapsed_sec"] = round(time.perf_counter() - started, 3)
        metrics.append(m)
        print(f"[step] {json.dumps(m, sort_keys=True)}", flush=True)
        if (step + 1) % a.save_every == 0:
            policy.save(out_dir / "adapter")
    policy.save(out_dir / "adapter")
    ms_ev = evaluate(policy, test, cfg_eval, "memsp")
    cats = [r["cat"] for r in base_ev["rows"]]
    ci = paired_bootstrap_delta([r["f1"] for r in base_ev["rows"]], [r["f1"] for r in ms_ev["rows"]], cats,
                                a.n_boot or (300 if a.dry_run else 2000), a.seed)
    d_pp, lo_pp, hi_pp = ci["delta"] * 100, ci["ci_lo"] * 100, ci["ci_hi"] * 100
    ms, bs = summarize_arm(ms_ev), summarize_arm(base_ev)
    receipt = {"task": "COLAB-MEMSP-QWEN3-4B-REPLICATE-1", "dry_run": a.dry_run, "model": a.model,
               "steps_run": len(metrics), "stopped_by_runtime_guard": stopped,
               "sampler_digest": cfg["sampler_digest"], "ratio_mode": a.ratio_mode, "clip_eps": a.clip_eps,
               "sampler_kl_beta": a.sampler_kl_beta, "K": a.K, "n": a.n, "beta": a.beta,
               "locomo_sha256": locomo_sha, "n_train_convs": len(train), "n_test_convs": len(test),
               "n_test_questions": n_test_q, "train_test_disjoint": True,
               "base": bs, "memsp": ms, "delta_macro_f1_pp": d_pp, "ci95_pp": [lo_pp, hi_pp],
               "verdict": go_drop(d_pp, lo_pp, ms["invalid_writer_rate"]),
               "runtime_sec": round(time.time() - t0, 3)}
    write_export(out_dir, Path(a.out_tar) if a.out_tar else None, receipt, metrics)
    print("[summary] " + json.dumps({"verdict": receipt["verdict"], "delta_pp": round(d_pp, 3), "ci_lo_pp": round(lo_pp, 3),
                                     "steps": len(metrics), "sampler_digest": cfg["sampler_digest"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
