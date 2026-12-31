"""COLAB-RLVR-BOUNDARY-REPLAY-QWEN3-4B-1: does k=4 RLVR (GRPO/SDPO, 8 steps) expand or invert
the reasoning boundary at k=64?  Splits, prompt, verifier, losses and batched trainer are
copied verbatim from colab_tilda_4b_self_distill.py (self-contained for Colab).
torch/vllm/peft are imported lazily; --dry-run is CPU-only with zero network."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np

TASK_ID = "COLAB-RLVR-BOUNDARY-REPLAY-QWEN3-4B-1"
N_HELDOUT_LOCKED = 150
N_BOOT = 2000
KS = (1, 4, 16, 64)
N_ROLL = 64
PROMPT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
CHUNK_TOKENS = 128
ARMS = ("grpo_s42", "sdpo_s42", "grpo_s137", "sdpo_s137")
HIST_BINS = ("0", "1-4", "5-16", "17-32", "33-63", "64")


# ----------------------------------------------------------------------------
# Dataset partitioning
# ----------------------------------------------------------------------------
def normalize_question(q: str) -> str:
    return " ".join(q.lower().split())


def question_hash(q: str) -> str:
    return hashlib.sha256(normalize_question(q).encode("utf-8")).hexdigest()


def gsm8k_gold(answer_field: str) -> str:
    return normalize_number(answer_field.split("####")[-1])


def offline_items(n: int = 600) -> list[dict]:
    """Deterministic synthetic verifiable items for unit tests / dry-run."""
    rng = random.Random(1234)
    out = []
    for i in range(n):
        a, b, c = rng.randint(2, 99), rng.randint(2, 99), rng.randint(2, 50)
        out.append({"question": f"Item {i}: a shop has {a} apples and {b} pears, then {c} more "
                                f"fruits arrive. How many fruits are there in total?",
                    "answer": str(a + b + c)})
    return out


def load_gsm8k_items() -> list[dict]:
    from datasets import load_dataset  # lazy
    items = []
    for split in ("train", "test"):
        for r in load_dataset("openai/gsm8k", "main", split=split):
            items.append({"question": r["question"], "answer": gsm8k_gold(r["answer"])})
    return items


def assert_disjoint(splits: dict[str, list[dict]]) -> None:
    """Fail closed: pairwise intersection of question hashes must be empty."""
    hs = {k: [question_hash(x["question"]) for x in v] for k, v in splits.items()}
    for k, v in hs.items():
        if len(set(v)) != len(v):
            raise AssertionError(f"duplicate question hashes inside split {k}")
    names = list(hs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = set(hs[a]) & set(hs[b])
            if inter:
                raise AssertionError(f"splits {a}/{b} overlap on {len(inter)} question hashes")


def build_disjoint_splits(items: list[dict], n_train: int, n_select: int,
                          n_heldout: int = N_HELDOUT_LOCKED) -> dict[str, list[dict]]:
    """Dedupe by normalized-question SHA-256, order by hash (so heldout is
    locked independent of n_train/n_select), carve heldout|selection|train."""
    uniq: dict[str, dict] = {}
    for it in items:
        uniq.setdefault(question_hash(it["question"]), it)
    need = n_train + n_select + n_heldout
    if len(uniq) < need:
        raise ValueError(f"only {len(uniq)} unique items, need {need}")
    order = [uniq[h] for h in sorted(uniq)]
    splits = {"heldout": order[:n_heldout],
              "selection": order[n_heldout:n_heldout + n_select],
              "train": order[n_heldout + n_select:need]}
    assert_disjoint(splits)
    return splits


# ----------------------------------------------------------------------------
# Deterministic verifier
# ----------------------------------------------------------------------------
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def normalize_number(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").replace("\\!", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = re.sub(r"\s+", "", s).rstrip(".")
    if re.fullmatch(r"-?\d+\.\d*", s):
        s = s.rstrip("0").rstrip(".") if "." in s else s
    if s in ("-0", ""):
        s = "0" if s == "-0" else s
    return s


def _last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, start = i + 7, 1, i + 7
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[start:j - 1] if depth == 0 else None


def extract_final_answer(text: str, truncated: bool = False) -> dict:
    """Return {answer, source, truncated, invalid}.  Anything inside
    <think>...</think> is ignored when </think> is present; an unclosed
    reasoning block (or a generation cut at max tokens) is flagged truncated."""
    diag = {"answer": None, "source": None, "truncated": bool(truncated), "invalid": False}
    if "</think>" in text:
        body = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        diag["truncated"] = True
        diag["invalid"] = True
        return diag
    else:
        body = text
    if truncated and "</think>" not in text:
        diag["invalid"] = True
        return diag
    boxed = _last_boxed(body)
    if boxed is not None:
        nums = _NUM.findall(boxed)
        if nums:
            diag.update(answer=normalize_number(nums[-1]), source="boxed")
            return diag
    if "####" in body:
        nums = _NUM.findall(body.rsplit("####", 1)[1])
        if nums:
            diag.update(answer=normalize_number(nums[0]), source="hash")
            return diag
    nums = _NUM.findall(body)
    if nums:
        diag.update(answer=normalize_number(nums[-1]), source="last_number")
        return diag
    diag["invalid"] = True
    return diag


def _num_equal(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except ValueError:
        return False


def verify_answer(text: str, gold: str, truncated: bool = False) -> tuple[bool, dict]:
    d = extract_final_answer(text, truncated)
    ok = d["answer"] is not None and _num_equal(d["answer"], normalize_number(gold))
    return bool(ok), d


# ----------------------------------------------------------------------------
# Losses (torch lazily imported)

def tilda_mixture_logprobs(log_p_teacher, log_p_ref, lam: float):
    """Arithmetic mixture log(lam*p_T + (1-lam)*p_R), stable via logaddexp."""
    import torch
    if lam >= 1.0:
        return log_p_teacher
    if lam <= 0.0:
        return log_p_ref
    lt, lr = log_p_teacher.float(), log_p_ref.float()
    mix = torch.logaddexp(math.log(lam) + lt, math.log(1.0 - lam) + lr)
    return torch.log_softmax(mix, dim=-1)


def jsd_divergence_chunked(student_logits, target_logprobs, mask, chunk_tokens: int = 128):
    """Token-masked JSD = 0.5 KL(pi||M) + 0.5 KL(q||M), log M = logaddexp(.)-log2.
    FP32, chunked over tokens so [N, vocab] fp32 temporaries stay small.
    Returns mean over masked tokens."""
    import torch
    from torch.utils.checkpoint import checkpoint
    V = student_logits.shape[-1]
    lg, tg, mk = student_logits.reshape(-1, V), target_logprobs.reshape(-1, V), mask.reshape(-1).float()

    def _chunk(lg_c, t, m):
        lp = torch.log_softmax(lg_c.float(), dim=-1)
        lq = t.float()
        lm = torch.logaddexp(lp, lq) - math.log(2.0)
        kl_p = (lp.exp() * (lp - lm)).sum(-1)
        kl_q = (lq.exp() * (lq - lm)).sum(-1)
        return ((0.5 * kl_p + 0.5 * kl_q) * m).sum()

    total = lg.new_zeros((), dtype=torch.float32)
    for s in range(0, lg.shape[0], chunk_tokens):
        sl = slice(s, s + chunk_tokens)
        if lg.requires_grad:
            total = total + checkpoint(_chunk, lg[sl], tg[sl], mk[sl], use_reentrant=False)
        else:
            total = total + _chunk(lg[sl], tg[sl], mk[sl])
    return total / mk.sum().clamp_min(1.0)


def tilda_chunked_loss(lm_head, h_student, h_teacher, h_ref, lam: float, chunk_tokens: int = 128):
    """Exact TILDA JSD from hidden states [T,H]; lm_head applied per chunk so no full [T,V]
    fp32 teacher/ref/student logits ever exist.  Returns SUM over tokens (caller normalizes)."""
    import torch
    from torch.utils.checkpoint import checkpoint

    def _chunk(hs, ht, hr):
        with torch.no_grad():
            lt = torch.log_softmax(lm_head(ht).float(), -1)
            lr = torch.log_softmax(lm_head(hr).float(), -1) if (hr is not None and lam < 1.0) else lt
            lq = tilda_mixture_logprobs(lt, lr, lam)
        lp = torch.log_softmax(lm_head(hs).float(), -1)
        lm = torch.logaddexp(lp, lq) - math.log(2.0)
        return (0.5 * (lp.exp() * (lp - lm)).sum(-1) + 0.5 * (lq.exp() * (lq - lm)).sum(-1)).sum()

    total = h_student.new_zeros((), dtype=torch.float32)
    for s in range(0, h_student.shape[0], chunk_tokens):
        sl = slice(s, s + chunk_tokens)
        hr = None if h_ref is None else h_ref[sl]
        if h_student.requires_grad:
            total = total + checkpoint(_chunk, h_student[sl], h_teacher[sl], hr, use_reentrant=False)
        else:
            total = total + _chunk(h_student[sl], h_teacher[sl], hr)
    return total


def chosen_logprobs_chunked(lm_head, h, ids, chunk_tokens: int = 128):
    """Chosen-token logprobs [T] via lm_head per chunk; only [chunk,V] temporaries (checkpointed)."""
    import torch
    from torch.utils.checkpoint import checkpoint

    def _chunk(hc, ic):
        lg = lm_head(hc).float()
        return lg.gather(-1, ic[:, None])[:, 0] - torch.logsumexp(lg, -1)

    out = []
    for s in range(0, h.shape[0], chunk_tokens):
        sl = slice(s, s + chunk_tokens)
        if h.requires_grad:
            out.append(checkpoint(_chunk, h[sl], ids[sl], use_reentrant=False))
        else:
            out.append(_chunk(h[sl], ids[sl]))
    return torch.cat(out)


def grpo_loss(student_logprobs, old_logprobs, ref_logprobs, rewards, mask,
              clip_eps: float = 0.2, kl_beta: float = 0.04):
    """Rows of the batch form one group.  Inputs: token logprobs [G,T], rewards [G]."""
    import torch
    r = rewards.float()
    adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
    adv = torch.where(torch.isfinite(adv), adv, torch.zeros_like(adv)).unsqueeze(-1)
    m = mask.float()
    ratio = torch.exp(student_logprobs - old_logprobs)
    pg = -torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv)
    d = ref_logprobs - student_logprobs
    kl = torch.exp(d) - d - 1.0
    per_tok = pg + kl_beta * kl
    per_seq = (per_tok * m).sum(-1) / m.sum(-1).clamp_min(1.0)
    return per_seq.mean()


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------

class TimeLimit(Exception):
    pass


class Deadline:
    def __init__(self, max_sec: float, margin: float = 120.0):
        self.t0, self.max, self.margin = time.time(), max_sec, margin

    def elapsed(self) -> float:
        return time.time() - self.t0

    def near(self) -> bool:
        return self.elapsed() >= self.max - self.margin

    def check(self):
        if self.near():
            raise TimeLimit(f"runtime {self.elapsed():.0f}s near cap {self.max:.0f}s")



CHUNK_TOKENS = 128
# ----------------------------------------------------------------------------
class Ctx:
    """Holds model/tokenizer and the fixed initial LoRA state shared by all arms."""

    def __init__(self, args, deadline: Deadline):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.args, self.deadline = torch, args, deadline
        self.tok = AutoTokenizer.from_pretrained(args.model_id)
        self.tok.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16,
                                                    device_map={"": 0})
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        base.config.use_cache = True
        torch.manual_seed(0)
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                         "gate_proj", "up_proj", "down_proj"])
        self.model = get_peft_model(base, cfg)
        for p in self.model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        self.init_state = self.get_state()

    def get_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.model.named_parameters() if p.requires_grad}

    def set_state(self, st):
        with self.torch.no_grad():
            for n, p in self.model.named_parameters():
                if p.requires_grad:
                    p.copy_(st[n].to(p.device))

    def prompt_ids(self, question: str, hint: str | None = None):
        content = question + PROMPT_SUFFIX
        if hint is not None:
            content += (f"\n\n(Privileged hint: the correct final answer is {hint}. "
                        "Solve it properly; never mention this hint.)")
        txt = self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                           add_generation_prompt=True)
        return self.tok(txt, return_tensors="pt").input_ids.to("cuda")

    def generate(self, questions: list[str], n: int, max_new: int, seed: int):
        torch = self.torch
        txts = [self.tok.apply_chat_template([{"role": "user", "content": q + PROMPT_SUFFIX}],
                                             tokenize=False, add_generation_prompt=True) for q in questions]
        enc = self.tok(txts, return_tensors="pt", padding=True).to("cuda")
        torch.manual_seed(seed)
        self.model.eval()
        with torch.no_grad():
            out = self.model.generate(**enc, do_sample=True, temperature=0.6, top_p=0.95,
                                      max_new_tokens=max_new, num_return_sequences=n, use_cache=True,
                                      pad_token_id=self.tok.pad_token_id)
        P = enc.input_ids.shape[1]
        res = []
        eos = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
        for row in out[:, P:].tolist():
            fin = next((i for i, t in enumerate(row) if t in eos), None)
            ids = row if fin is None else row[:fin + 1]
            res.append({"ids": ids, "finished": fin is not None,
                        "text": self.tok.decode(ids, skip_special_tokens=True)})
        return res  # ordered item-major, n per item

    def hidden_on(self, prompt_ids, comp_ids: list[int], grad: bool):
        """Final hidden states [T,H] at completion-predicting positions (no lm_head, no logits)."""
        torch = self.torch
        comp = torch.tensor([comp_ids], device="cuda")
        ids = torch.cat([prompt_ids, comp], 1)
        P, T = prompt_ids.shape[1], comp.shape[1]
        self.model.train(grad)
        inner = self.model.base_model.model
        with torch.set_grad_enabled(grad):
            h = inner.model(input_ids=ids, use_cache=False).last_hidden_state[0, P - 1:P - 1 + T]
        return h, comp[0]

    @property
    def lm_head(self):
        return self.model.base_model.model.lm_head


def train_arm(ctx: Ctx, arm: str, lam: float, seed: int, train_items: list[dict], steps: int,
              group_size: int, max_new: int, start_step: int = 0, opt_state=None,
              stop_at: int | None = None, sched_state=None, batch_items: int = 8) -> dict:
    """arm in {SDPO, TILDA, GRPO}; identical data order + rollout seeds across arms."""
    torch = ctx.torch
    params = [p for p in ctx.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.0)
    if opt_state is not None:
        opt.load_state_dict(opt_state)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 3.0))
    if sched_state is not None:
        sched.load_state_dict(sched_state)
    order = list(range(len(train_items)))
    random.Random(seed).shuffle(order)
    log = {"losses": [], "step_sec": [], "all_wrong": 0, "groups": 0, "reward": []}
    torch.cuda.reset_peak_memory_stats()
    end = steps if stop_at is None else stop_at
    for step in range(start_step, end):
        ctx.deadline.check()
        t0 = time.time()
        batch = [train_items[order[(step * batch_items + j) % len(order)]] for j in range(batch_items)]
        roll_all = ctx.generate([it["question"] for it in batch], group_size, max_new, seed * 100003 + step)
        opt.zero_grad(set_to_none=True)
        lv = 0.0
        nb = len(batch)
        for bi, item in enumerate(batch):
            roll = roll_all[bi * group_size:(bi + 1) * group_size]
            rew = []
            for r in roll:
                ok, _ = verify_answer(r["text"], item["answer"], truncated=not r["finished"])
                rew.append(1.0 if ok else 0.0)
            log["groups"] += 1
            log["all_wrong"] += int(sum(rew) == 0)
            log["reward"].append(float(np.mean(rew)))
            p_plain = ctx.prompt_ids(item["question"])
            if arm == "GRPO":
                s_lp, r_lp, masks = [], [], []
                for r in roll:
                    h, comp = ctx.hidden_on(p_plain, r["ids"], grad=True)
                    s_lp.append(chosen_logprobs_chunked(ctx.lm_head, h, comp, CHUNK_TOKENS))
                T = max(x.shape[0] for x in s_lp)

                def pad(x, T=T):
                    return torch.nn.functional.pad(x, (0, T - x.shape[0]))
                for x in s_lp:
                    masks.append(pad(torch.ones_like(x)))
                S = torch.stack([pad(x) for x in s_lp])
                S_old = S.detach()
                with ctx.model.disable_adapter():
                    for r in roll:
                        h, comp = ctx.hidden_on(p_plain, r["ids"], grad=False)
                        r_lp.append(pad(chosen_logprobs_chunked(ctx.lm_head, h, comp, CHUNK_TOKENS)))
                loss = grpo_loss(S, S_old, torch.stack(r_lp), torch.tensor(rew, device="cuda"),
                                 torch.stack(masks)) / nb
                loss.backward()
                lv += float(loss.detach())
            else:
                p_priv = ctx.prompt_ids(item["question"], hint=item["answer"])
                for r in roll:
                    with torch.no_grad():
                        ht, _ = ctx.hidden_on(p_priv, r["ids"], grad=False)
                        hr = None
                        if lam < 1.0:
                            with ctx.model.disable_adapter():
                                hr, _ = ctx.hidden_on(p_plain, r["ids"], grad=False)
                    hs, _ = ctx.hidden_on(p_plain, r["ids"], grad=True)
                    loss = tilda_chunked_loss(ctx.lm_head, hs, ht, hr, lam, CHUNK_TOKENS) / (
                        max(1, len(r["ids"])) * len(roll) * nb)
                    loss.backward()
                    lv += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        log["losses"].append(lv)
        log["step_sec"].append(time.time() - t0)
    log["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2**30
    log["all_wrong_share"] = log["all_wrong"] / max(1, log["groups"])
    log["opt_state"] = opt.state_dict()
    log["sched_state"] = sched.state_dict()
    log["next_step"] = end
    return log



# ----------------------------------------------------------------------------
# Boundary statistics
# ----------------------------------------------------------------------------
def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al. 2021): 1 - C(n-c,k)/C(n,k)."""
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_vec(counts, n: int, k: int) -> np.ndarray:
    return np.array([pass_at_k(n, int(c), k) for c in counts], float)


def paired_bootstrap_ci(a, b, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Mean delta (a-b) over items with percentile 95% CI; item resampling."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    idx = np.random.RandomState(seed).randint(0, n, size=(n_boot, n))
    m = d[idx].mean(axis=1)
    return {"delta": float(d.mean()), "ci_lo": float(np.percentile(m, 2.5)),
            "ci_hi": float(np.percentile(m, 97.5)), "n_items": int(n), "n_boot": n_boot}


def boot_mean_ci(a, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    r = paired_bootstrap_ci(a, np.zeros(len(a)), n_boot, seed)
    return {"mean": r["delta"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"]}


def solve_hist(counts, n: int = N_ROLL) -> dict:
    h = dict.fromkeys(HIST_BINS, 0)
    for c in counts:
        c = int(c)
        if c == 0:
            h["0"] += 1
        elif c >= n:
            h["64"] += 1
        elif c <= 4:
            h["1-4"] += 1
        elif c <= 16:
            h["5-16"] += 1
        elif c <= 32:
            h["17-32"] += 1
        else:
            h["33-63"] += 1
    return h


def mcnemar_exact(b: int, c: int) -> dict:
    """Two-sided exact binomial McNemar on discordant counts + chi2 (continuity-corrected)."""
    m = b + c
    if m == 0:
        return {"p_exact": 1.0, "chi2": 0.0, "p_chi2": 1.0, "discordant": 0}
    tail = sum(math.comb(m, i) for i in range(min(b, c) + 1)) / 2.0 ** m
    chi2 = (abs(b - c) - 1) ** 2 / m if m else 0.0
    return {"p_exact": float(min(1.0, 2 * tail)), "chi2": float(chi2),
            "p_chi2": float(math.erfc(math.sqrt(chi2 / 2.0))), "discordant": m}


def compute_boundary_metrics(base_counts, arm_counts, n: int = N_ROLL, ks=KS, seed: int = 0,
                             n_boot: int = N_BOOT) -> dict:
    """base_counts: [items]; arm_counts: [items] or [seeds, items] (pooled: mean pass over seeds,
    'solved' = c>=1 in any seed)."""
    base = np.asarray(base_counts, int)
    arm2 = np.atleast_2d(np.asarray(arm_counts, int))
    if arm2.shape[1] != len(base):
        raise ValueError("base/arm item count mismatch")
    out: dict = {"n": n, "n_items": len(base), "n_seeds": int(arm2.shape[0]), "pass": {}}
    for k in ks:
        pb = pass_vec(base, n, k)
        pa = np.mean([pass_vec(r, n, k) for r in arm2], axis=0)
        out["pass"][str(k)] = {"base": boot_mean_ci(pb, n_boot, seed), "arm": boot_mean_ci(pa, n_boot, seed),
                               "diff": paired_bootstrap_ci(pa, pb, n_boot, seed)}
    out["hist_base"] = solve_hist(base, n)
    out["hist_arm"] = [solve_hist(r, n) for r in arm2]
    bs, as_ = base >= 1, (arm2 >= 1).any(axis=0)
    nn = len(base)
    bo, ao = int((bs & ~as_).sum()), int((as_ & ~bs).sum())
    out["boundary"] = {"base_only": bo, "base_only_frac": bo / nn, "arm_only": ao, "arm_only_frac": ao / nn,
                       "both_solved": int((bs & as_).sum()), "neither_solved": int((~bs & ~as_).sum()),
                       "net_delta": ao - bo, "mcnemar": mcnemar_exact(bo, ao)}
    d4, d64 = out["pass"]["4"]["diff"], out["pass"]["64"]["diff"]
    if d4["delta"] > 0 and d64["delta"] < 0:
        v = "INVERTED_AT_K64"
    elif d64["delta"] > 0 and d64["ci_lo"] > 0:
        v = "EXPANDED_AT_K64"
    else:
        v = "SHARPENED_ONLY"
    out["verdict"] = v
    return out


# ----------------------------------------------------------------------------
# Rollout replay
# ----------------------------------------------------------------------------
def count_correct(items: list[dict], rolls: list[list[tuple[str, bool]]], log: list | None = None) -> list[int]:
    """rolls[i] = [(text, truncated), ...] for item i -> c_i via the TILDA verifier."""
    counts = []
    for it, rs in zip(items, rolls):
        c = 0
        for text, trunc in rs:
            ok, d = verify_answer(text, it["answer"], truncated=trunc)
            c += int(ok)
            if log is not None and len(log) < 40:
                log.append({"gold": it["answer"], "answer": d["answer"], "source": d["source"], "ok": ok})
        counts.append(c)
    return counts


def chat_prompts(tok, items):
    return [tok.apply_chat_template([{"role": "user", "content": it["question"] + PROMPT_SUFFIX}],
                                    tokenize=False, add_generation_prompt=True) for it in items]


def ensure_vllm() -> bool:
    try:
        import vllm  # noqa: F401
        return True
    except ImportError:
        import subprocess
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=False)
        return r.returncode == 0


def gen_vllm(args, items, ckpts: dict, deadline, store: dict, logs: dict, checkpoint):
    import torch

    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    tok = AutoTokenizer.from_pretrained(args.model_id)
    prompts = chat_prompts(tok, items)
    major, _ = torch.cuda.get_device_capability(0)
    llm = LLM(model=args.model_id, dtype="bfloat16", max_num_seqs=512,
              enable_lora=any(path is not None for path in ckpts.values()), max_lora_rank=16,
              enable_prefix_caching=True, enforce_eager=(major >= 10),
              gpu_memory_utilization=0.88, max_model_len=2048)
    sp = SamplingParams(n=N_ROLL, temperature=0.7, top_p=0.95, max_tokens=args.max_new_tokens, seed=42)
    for i, (name, path) in enumerate(ckpts.items()):
        deadline.check()
        lr = None if path is None else LoRARequest(name, i + 1, str(path))
        outs = llm.generate(prompts, sp, lora_request=lr)
        rolls = [[(o.text, o.finish_reason == "length") for o in r.outputs] for r in outs]
        logs[name] = []
        store[name] = count_correct(items, rolls, logs[name])
        checkpoint()
        print("[progress]", name, f"pass@1={np.mean(pass_vec(store[name], N_ROLL, 1)):.4f}",
              f"elapsed={deadline.elapsed():.0f}s", flush=True)


def gen_hf(args, items, ckpts: dict, deadline, store: dict, logs: dict, checkpoint):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_id)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, device_map={"": 0})
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    prompts = chat_prompts(tok, items)
    for name, path in ckpts.items():
        deadline.check()
        m = model if path is None else PeftModel.from_pretrained(model, str(path))
        m.eval()
        rolls, per = [], N_ROLL
        for i, p in enumerate(prompts):
            rows, left = [], N_ROLL
            while left > 0:
                if deadline.near():
                    raise TimeLimit("runtime cap during HF replay")
                g = min(per, left)
                try:
                    enc = tok([p], return_tensors="pt").to("cuda")
                    torch.manual_seed(42 + i)
                    with torch.no_grad():
                        out = m.generate(**enc, do_sample=True, temperature=0.7, top_p=0.95,
                                         max_new_tokens=args.max_new_tokens, num_return_sequences=g,
                                         pad_token_id=tok.pad_token_id)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if per <= 1:
                        raise
                    per //= 2
                    continue
                for row in out[:, enc.input_ids.shape[1]:].tolist():
                    fin = next((j for j, t in enumerate(row) if t in eos), None)
                    ids = row if fin is None else row[:fin + 1]
                    rows.append((tok.decode(ids, skip_special_tokens=True), fin is None))
                left -= g
            rolls.append(rows)
        logs[name] = []
        store[name] = count_correct(items, rolls, logs[name])
        checkpoint()
        if path is not None:
            model = m.unload()
        print("[progress]", name, f"elapsed={deadline.elapsed():.0f}s", flush=True)


def retrain_adapters(args, splits, seeds, work: Path, deadline, ckpts: dict, missing):
    """Exact 8-step batched GRPO / SDPO(lam=1) trainers from the TILDA pilot; saves PEFT adapters."""
    import torch
    ctx = Ctx(args, deadline)
    tb = args.batch_items
    gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    if gb < 70:
        tb = min(tb, 4)
    for seed in seeds:
        for alg, arm, lam in (("grpo", "GRPO", 0.0), ("sdpo", "SDPO", 1.0)):
            name = f"{alg}_s{seed}"
            if name not in missing:
                continue
            deadline.check()
            ctx.set_state(ctx.init_state)
            train_arm(ctx, arm, lam, seed, splits["train"], args.steps, args.group_size,
                      args.max_new_tokens, batch_items=tb)
            d = work / "adapters" / name
            ctx.model.save_pretrained(str(d))
            ckpts[name] = d
            print("[progress]", "trained", name, f"elapsed={deadline.elapsed():.0f}s", flush=True)
    del ctx
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------
# Report + export
# ----------------------------------------------------------------------------
def build_receipt(counts: dict, seeds, n: int = N_ROLL, n_boot: int = N_BOOT) -> dict:
    """counts: {'base': [..], 'grpo_s42': [..], ...}; evaluates whatever arms are present."""
    rec: dict = {"n_rollouts": n, "ks": list(KS), "per_seed": {}, "pooled": {}, "verdicts": {}}
    if "base" not in counts:
        return rec
    base = counts["base"]
    seeds = set(seeds)
    for arm in counts:
        match = re.fullmatch(r"(?:grpo|sdpo)_s(-?\d+)", arm)
        if match:
            seeds.add(int(match[1]))
    seeds = sorted(seeds)
    for alg in ("grpo", "sdpo"):
        have = [s for s in seeds if f"{alg}_s{s}" in counts]
        for s in have:
            m = compute_boundary_metrics(base, counts[f"{alg}_s{s}"], n, seed=s, n_boot=n_boot)
            rec["per_seed"][f"{alg}_s{s}"] = m
            rec["verdicts"][f"{alg}_s{s}"] = m["verdict"]
        if have:
            m = compute_boundary_metrics(base, [counts[f"{alg}_s{s}"] for s in have], n, seed=0, n_boot=n_boot)
            m["seeds"] = have
            rec["pooled"][alg] = m
            rec["verdicts"][f"{alg}_pooled"] = m["verdict"]
    return rec


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def export(out_dir: Path, out_tar: str | None, receipt: dict, counts: dict) -> str | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out_dir, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump({"n": N_ROLL, "counts": counts}, f, sort_keys=True)
        os.replace(tmp, out_dir / "per_item_counts.json")
    finally:
        Path(tmp).unlink(missing_ok=True)
    (out_dir / "eval_receipt.json").write_text(json.dumps(receipt, indent=1, default=str))
    archive = Path(out_tar).resolve() if out_tar else None
    files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name not in ("SHA256SUMS",)
                   and p.suffix not in (".pt", ".bin", ".safetensors") and p.resolve() != archive)
    (out_dir / "SHA256SUMS").write_text("".join(f"{sha256_file(p)}  {p.relative_to(out_dir)}\n" for p in files))
    if not out_tar:
        return None
    out = Path(out_tar)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(out.parent), suffix=".tmp")
    os.close(fd)
    try:
        with tarfile.open(tmp, "w:gz") as tf:
            for p in files + [out_dir / "SHA256SUMS"]:
                tf.add(p, arcname=p.relative_to(out_dir).as_posix())
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return str(out)


def verify_sums(out_dir: Path) -> bool:
    for line in (out_dir / "SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ", 1)
        if sha256_file(out_dir / name) != h:
            return False
    return True


def synthetic_counts(n_items: int = 30, seeds=(42, 137)) -> dict:
    rng = random.Random(7)
    base = [rng.choice([0, 0, 1, 3, 8, 20, 40, 64]) for _ in range(n_items)]
    counts = {"base": base}
    for s in seeds:
        r = random.Random(s)
        for alg in ("grpo", "sdpo"):
            counts[f"{alg}_s{s}"] = [0 if (b <= 1 and r.random() < 0.7) else
                                     min(N_ROLL, b + r.randint(0, 12)) for b in base]
    return counts


def load_merge_counts(path) -> dict:
    if path is None:
        return {}
    data = json.loads(Path(path).read_text())
    # Accept both the counts mapping and the per_item_counts.json export.
    return data.get("counts", data)


def run_replay(args) -> int:
    deadline = Deadline(args.max_runtime_sec)
    work = Path(tempfile.mkdtemp(prefix="rlvr_boundary_"))
    seeds = [int(x) for x in args.seeds.split(",")]
    out_dir = Path(args.out_dir) if args.out_dir else work / "out"
    status, counts, logs = "complete", {}, {}

    def replay_receipt(current_status):
        return {"task": TASK_ID, "status": current_status, "elapsed_sec": deadline.elapsed(),
                "completed": sorted(counts), "verifier_match_log": logs}

    def checkpoint():
        export(out_dir, args.out_tar, replay_receipt("in_progress"), counts)

    try:
        counts = load_merge_counts(args.merge_counts)
        requested = args.only_arms if args.only_arms is not None else {
            "base", *(a for a in ARMS if int(a.split("_s")[1]) in seeds),
        }
        order = [a for a in ("base", *ARMS) if a in requested and a not in counts]
        if order:
            deadline.check()
            splits = build_disjoint_splits(load_gsm8k_items(), args.n_train, args.n_select, args.n_heldout)
            held = splits["heldout"]
            ckpts = {"base": None}
            if args.adapters_dir:
                adapter_dir = Path(args.adapters_dir)
                ckpts.update({a: adapter_dir / a for a in order if a != "base" and (adapter_dir / a).is_dir()})
            missing = set(order).difference(ckpts)
            if missing:
                training_seeds = seeds if args.only_arms is None else sorted({
                    int(a.split("_s")[1]) for a in missing
                })
                retrain_adapters(args, splits, training_seeds, work, deadline, ckpts, missing)
            pending = {a: ckpts[a] for a in order}
            try:
                if args.backend == "hf" or not ensure_vllm():
                    raise ImportError("vllm unavailable")
                gen_vllm(args, held, pending, deadline, counts, logs, checkpoint)
            except TimeLimit:
                raise
            except Exception as e:  # noqa: BLE001 - fall back to HF
                print("[warn] vllm path failed, falling back to HF:", type(e).__name__, e, flush=True)
                gc.collect()
                remaining = {a: path for a, path in pending.items() if a not in counts}
                if remaining:
                    gen_hf(args, held, remaining, deadline, counts, logs, checkpoint)
    except TimeLimit as e:
        status = f"partial_time_limit: {e}"
    except Exception as e:  # noqa: BLE001
        status = f"error: {type(e).__name__}: {e}"
    receipt = replay_receipt(status)
    if "base" in counts:
        receipt.update(build_receipt(counts, seeds, n_boot=args.n_boot))
    tar = export(out_dir, args.out_tar, receipt, counts)
    print("[summary]", json.dumps({"status": status, "verdicts": receipt.get("verdicts"),
                                   "completed": receipt["completed"], "tar": tar}, default=str))
    return 0 if status == "complete" or status.startswith("partial") else 1


def dry_run(args) -> dict:
    seeds = [int(x) for x in args.seeds.split(",")]
    counts = load_merge_counts(args.merge_counts)
    if args.only_arms is not None:
        seeds = sorted({int(a.split("_s")[1]) for a in args.only_arms if a != "base"})
    for arm, values in synthetic_counts(30, seeds).items():
        if args.only_arms is None or arm in args.only_arms:
            counts.setdefault(arm, values)
    rec = {"task": TASK_ID, "dry_run": True, "status": "complete", "completed": sorted(counts),
           **build_receipt(counts, seeds, n_boot=min(args.n_boot, 500))}
    ok, d = verify_answer("<think>x</think> so \\boxed{1,234.0}", "1234")
    rec["verifier_match_log"] = {"selfcheck": [{"gold": "1234", "answer": d["answer"], "ok": ok}]}
    out_dir = Path(args.out_dir or tempfile.mkdtemp(prefix="rlvr_dry_"))
    tar = export(out_dir, args.out_tar, rec, counts)
    return {"task": TASK_ID, "dry_run": True, "verdicts": rec["verdicts"], "out_dir": str(out_dir),
            "tar": tar, "sums_ok": verify_sums(out_dir), "torch_imported": "torch" in sys.modules}


def parse_only_arms(value: str) -> set[str]:
    arms = {arm.strip() for arm in value.split(",")}
    unknown = arms.difference(("base", *ARMS))
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown arms: {', '.join(repr(arm) for arm in sorted(unknown))}")
    return arms


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=TASK_ID)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--adapters-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--out-tar", default="/content/rlvr_boundary_replay_out.tar.gz")
    p.add_argument("--model-id", default="Qwen/Qwen3-4B-Thinking-2507")
    p.add_argument("--backend", choices=("vllm", "hf"), default="vllm")
    p.add_argument("--n-train", type=int, default=96)
    p.add_argument("--n-select", type=int, default=32)
    p.add_argument("--n-heldout", type=int, default=150)
    p.add_argument("--seeds", default="42,137")
    p.add_argument("--only-arms", type=parse_only_arms, default=None, metavar="ARM[,ARM...]",
                   help="Train and replay only these arms, skipping any with saved counts")
    p.add_argument("--merge-counts", default=None, metavar="PATH",
                   help="Reuse saved per-item counts from a JSON file")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--batch-items", type=int, default=8)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--max-runtime-sec", type=float, default=2700)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        s = dry_run(args)
        print("[summary]", json.dumps(s))
        return 0
    return run_replay(args)


if __name__ == "__main__":
    sys.exit(main())
