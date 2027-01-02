#!/usr/bin/env python3
"""COLAB-STOPHARM-PREDICTOR-QWEN-1: stop-harm predictor over frozen Qwen3-4B-Thinking-2507.

Pipeline: paired full-vs-truncated dataset -> compact hidden-state probe (128/32 MLP,
request-balanced BCE + soft-min trajectory loss) -> exact-binomial (Clopper-Pearson)
cumulative-envelope risk certification on a disjoint calibration split -> held-out test
evaluation -> SHA-256 verified export.

Modes: --dry-run (deterministic synthetic CPU) and --mode real (BF16; optional 2-phase vLLM
generation + PyTorch prefill; runs on A100/H100/Blackwell G4). Real mode has no simulated evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

MODEL_ID = "Qwen/Qwen3-4B-Thinking-2507"
DATASET = ("openai/gsm8k", "main")
N_SCALARS = 6
ENT_WINDOW = 8
BETA = 0.5
RHO = 1.0
ALPHAS = (0.01, 0.02, 0.05)
DELTA = 0.05
HARD_MATH_INSTR = ("\nReason step by step inside <think>...</think>, then finish with "
                   "'Final Answer: \\boxed{...}' containing only the final answer.")
CLOSE_SUFFIX = "\n</think>\n\nFinal Answer:"
SCHEMA = "epyc.colab_stopharm_predictor_qwen.v1"


# ----------------------------------------------------------------------------- io helpers
def atomic_save(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_write_text(text: str, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- causal features
def causal_features(hidden: np.ndarray, entropy: np.ndarray, ckpts: list[int]) -> np.ndarray:
    """Features at each checkpoint t use ONLY hidden[:t+1] and entropy[:t+1].

    Layout: [hidden_t (D) | pos, log1p(pos), dist_prev, mean_ent8, ||dh||, cos(h, dh)].
    """
    hidden = np.asarray(hidden, dtype=np.float32)
    entropy = np.asarray(entropy, dtype=np.float32)
    rows = []
    prev = -1
    for t in ckpts:
        h = hidden[t]
        hp = hidden[prev] if prev >= 0 else np.zeros_like(h)
        dh = h - hp
        nd = float(np.linalg.norm(dh))
        nh = float(np.linalg.norm(h))
        cos = float(h @ dh) / (nh * nd) if nh > 0 and nd > 0 else 0.0
        ent = float(entropy[max(0, t + 1 - ENT_WINDOW): t + 1].mean())
        pos = float(t + 1)
        dist = float(t - prev) if prev >= 0 else pos
        sc = np.array([pos, math.log1p(pos), dist, ent, nd, cos], dtype=np.float32)
        rows.append(np.concatenate([h, sc]))
        prev = t
    return np.stack(rows).astype(np.float32)


# ----------------------------------------------------------------------------- model + loss
class StopHarmProbe(nn.Module):
    def __init__(self, in_dim: int, h1: int = 128, h2: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, h1), nn.GELU(), nn.Linear(h1, h2),
                                 nn.GELU(), nn.Linear(h2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def param_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def stopharm_loss(logits_list, labels_list, beta: float = BETA, rho: float = RHO):
    """Request-balanced BCE (mean within request, then across requests) + soft-min trajectory loss."""
    bce_terms, traj_terms = [], []
    for z, y in zip(logits_list, labels_list, strict=True):
        bce_terms.append(F.binary_cross_entropy_with_logits(z, y))
        if bool((y > 0.5).any()):
            zh = z[y > 0.5]
            smin = -beta * (torch.logsumexp(-zh / beta, dim=0) - math.log(zh.numel()))
            traj_terms.append(F.softplus(-smin))
    bce = torch.stack(bce_terms).mean()
    traj = torch.stack(traj_terms).mean() if traj_terms else bce.new_zeros(())
    return bce + rho * traj, bce.detach(), traj.detach()


# ----------------------------------------------------------------------------- splits
def split_requests(ids: list, seed: int, frac=(0.5, 0.3, 0.2)) -> dict[str, list]:
    ids = sorted(ids)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(ids))
    n = len(ids)
    a = int(round(frac[0] * n))
    b = a + int(round(frac[1] * n))
    sh = [ids[i] for i in perm]
    return {"train": sh[:a], "calib": sh[a:b], "test": sh[b:]}


def assert_disjoint(splits: dict[str, list]) -> None:
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if set(splits[a]) & set(splits[b]):
                raise AssertionError(f"request overlap between {a} and {b}")


def assert_prompt_disjoint(splits: dict[str, list], prompts: dict) -> None:
    seen = {}
    for s, ids in splits.items():
        for i in ids:
            p = prompts[i]
            if p in seen and seen[p] != s:
                raise AssertionError(f"prompt overlap between {seen[p]} and {s}")
            seen[p] = s


# ----------------------------------------------------------------------------- training
def _batch_for_step(n: int, bs: int, seed: int, step: int) -> np.ndarray:
    rng = np.random.RandomState(seed * 1_000_003 + step)
    return rng.choice(n, size=min(bs, n), replace=False)


class Trainer:
    def __init__(self, recs, mean, std, seed=0, bs=16, lr=1e-3, wd=1e-4):
        self.recs, self.mean, self.std = recs, mean, std
        self.seed, self.bs = seed, bs
        torch.manual_seed(seed)
        in_dim = recs[0]["feats"].shape[1]
        self.model = StopHarmProbe(in_dim)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        self.step = 0
        self.mean_t = torch.tensor(mean)
        self.std_t = torch.tensor(std)

    def run(self, n_steps: int, ckpt_path: Path | None = None, ckpt_every: int = 0) -> float:
        last = float("nan")
        self.model.train()
        for _ in range(n_steps):
            idx = _batch_for_step(len(self.recs), self.bs, self.seed, self.step)
            zs, ys = [], []
            for i in idx:
                r = self.recs[int(i)]
                x = (torch.from_numpy(r["feats"]) - self.mean_t) / self.std_t
                zs.append(self.model(x))
                ys.append(torch.from_numpy(r["harm"].astype(np.float32)))
            loss, _, _ = stopharm_loss(zs, ys)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            self.step += 1
            last = float(loss)
            if ckpt_path is not None and ckpt_every and self.step % ckpt_every == 0:
                self.save(ckpt_path)
        return last

    def save(self, path: Path) -> None:
        atomic_save({"model": self.model.state_dict(), "opt": self.opt.state_dict(),
                     "step": self.step}, path)

    def load(self, path: Path) -> None:
        st = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(st["model"])
        self.opt.load_state_dict(st["opt"])
        self.step = int(st["step"])


def resume_smoke(recs, mean, std, seed, workdir: Path) -> dict:
    """Mandatory 20/10 gate: 20 steps -> ckpt -> reload -> 10 steps == uninterrupted 30 steps."""
    a = Trainer(recs, mean, std, seed)
    a.run(20)
    p = Path(workdir) / "resume_smoke.pt"
    a.save(p)
    b = Trainer(recs, mean, std, seed)
    b.load(p)
    reload_ok = b.step == 20 and all(
        torch.equal(x, y) for x, y in zip(a.model.state_dict().values(),
                                          b.model.state_dict().values(), strict=True))
    b.run(10)
    ref = Trainer(recs, mean, std, seed)
    ref.run(30)
    maxdiff = max(float((x - y).abs().max()) for x, y in zip(
        b.model.state_dict().values(), ref.model.state_dict().values(), strict=True))
    return {"pass": bool(reload_ok and b.step == 30 and maxdiff == 0.0),
            "reload_exact": bool(reload_ok), "final_step": b.step, "max_abs_diff": maxdiff}


def score_records(model, recs, mean, std) -> list[np.ndarray]:
    model.eval()
    out = []
    mt, st = torch.tensor(mean), torch.tensor(std)
    with torch.no_grad():
        for r in recs:
            x = (torch.from_numpy(r["feats"]) - mt) / st
            out.append(torch.sigmoid(model(x)).float().numpy())
    return out


# ----------------------------------------------------------------------------- certification
def _binom_cdf(k: int, n: int, p: float) -> float:
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
             for i in range(k + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def clopper_pearson_upper(k: int, n: int, delta: float = DELTA) -> float:
    """Exact one-sided upper bound at confidence 1-delta: sup{p : P(X<=k; n,p) >= delta}."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _binom_cdf(k, n, mid) >= delta:
            lo = mid
        else:
            hi = mid
    return hi


def first_passage(scores: np.ndarray, tau: float) -> int | None:
    hit = np.nonzero(scores <= tau)[0]
    return int(hit[0]) if hit.size else None


def policy_outcomes(recs, scores, tau: float) -> dict:
    """Causal first-passage stopping; request-level lost/gain/savings."""
    lost, gain, sav, stopped, unchanged, early_ok, full_ok = [], [], [], [], [], [], []
    for r, s in zip(recs, scores, strict=True):
        j = first_passage(s, tau)
        fc = bool(r["full_correct"])
        full_ok.append(fc)
        if j is None:
            lost.append(0)
            gain.append(0)
            sav.append(0.0)
            stopped.append(0)
            unchanged.append(1)
            early_ok.append(fc)
            continue
        tc = bool(r["trunc_correct"][j])
        lost.append(int(fc and not tc))
        gain.append(int((not fc) and tc))
        sav.append(max(0.0, 1.0 - (int(r["ckpts"][j]) + 1) / float(r["t_full"])))
        stopped.append(1)
        unchanged.append(int(tc == fc))
        early_ok.append(tc)
    n = max(1, len(recs))
    return {"n": len(recs), "lost": lost, "lost_rate": sum(lost) / n, "gain_rate": sum(gain) / n,
            "savings": float(np.mean(sav)) if sav else 0.0, "stop_rate": sum(stopped) / n,
            "unchanged_rate": sum(unchanged) / n, "full_acc": sum(full_ok) / n,
            "early_acc": sum(early_ok) / n}


def certify(recs, scores, alphas=ALPHAS, delta=DELTA, max_taus: int = 200) -> dict:
    allv = np.unique(np.concatenate(scores)) if scores else np.array([])
    if allv.size > max_taus:
        allv = np.unique(np.quantile(allv, np.linspace(0, 1, max_taus)))
    taus = np.sort(allv)
    rows, env = [], 0
    n = len(recs)
    for tau in taus:  # ascending tau => more aggressive; cumulative envelope of lost count
        o = policy_outcomes(recs, scores, float(tau))
        k = int(sum(o["lost"]))
        env = max(env, k)
        rows.append({"tau": float(tau), "k": k, "k_env": env, "n": n,
                     "ucb": clopper_pearson_upper(env, n, delta), "savings": o["savings"]})
    out = {}
    for a in alphas:
        ok = [r for r in rows if r["ucb"] <= a]
        best = max(ok, key=lambda r: (r["savings"], -r["tau"])) if ok else None
        out[str(a)] = {"alpha": a, "delta": delta, "certified": best is not None,
                       "tau": best["tau"] if best else None,
                       "calib_ucb": best["ucb"] if best else None,
                       "calib_savings": best["savings"] if best else 0.0,
                       "calib_lost": best["k"] if best else 0, "n_calib": n}
    return {"table": rows, "alphas": out}


# ----------------------------------------------------------------------------- dataset (synthetic)
def synth_records(n_req: int, dim: int, seed: int) -> tuple[list[dict], dict]:
    rng = np.random.RandomState(seed)
    w = rng.randn(dim).astype(np.float32) / math.sqrt(dim)
    recs, prompts = [], {}
    for i in range(n_req):
        T = int(rng.randint(60, 200))
        drift = rng.randn(dim).astype(np.float32) * 0.05
        ramp = np.linspace(-1.5, 1.5, T, dtype=np.float32)[:, None]
        hidden = (rng.randn(T, dim).astype(np.float32) * 0.3 + ramp * (w * math.sqrt(dim) * 0.5)
                  + np.cumsum(np.tile(drift, (T, 1)), 0))
        ent = np.abs(rng.randn(T)).astype(np.float32)
        step = max(8, T // 10)
        ckpts = list(range(step - 1, T - 1, step))
        full_ok = bool(rng.rand() < 0.7)
        pc = 1 / (1 + np.exp(-np.clip(4 * (hidden[ckpts] @ w) + 0.5, -30, 30)))
        tc = rng.rand(len(ckpts)) < pc
        feats = causal_features(hidden, ent, ckpts)
        harm = (full_ok & ~tc).astype(np.int64)
        recs.append({"rid": i, "feats": feats, "harm": harm, "trunc_correct": tc.astype(np.int64),
                     "stop_gain": ((not full_ok) & tc).astype(np.int64), "ckpts": np.array(ckpts),
                     "t_full": T, "full_correct": full_ok,
                     "_hidden": hidden, "_ent": ent})
        prompts[i] = f"synthetic-{i}"
    return recs, prompts


def causal_leak_test(recs, n_check: int = 3, seed: int = 0) -> dict:
    """Perturb everything strictly after t: features at t must change by exactly 0.0."""
    rng = np.random.RandomState(seed)
    worst = 0.0
    checked = 0
    for r in recs[:n_check]:
        h, e, ck = r["_hidden"], r["_ent"], [int(c) for c in r["ckpts"]]
        base = causal_features(h, e, ck)
        for k, t in enumerate(ck):
            h2, e2 = h.copy(), e.copy()
            h2[t + 1:] = rng.randn(*h2[t + 1:].shape).astype(np.float32) * 100
            e2[t + 1:] = 999.0
            f2 = causal_features(h2, e2, ck)
            worst = max(worst, float(np.abs(f2[k] - base[k]).max()))
            checked += 1
    return {"pass": worst == 0.0, "max_abs_change": worst, "checks": checked}


# ----------------------------------------------------------------------------- real-mode data
def extract_number(text: str) -> str | None:
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    cand = m[-1] if m else text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", cand)
    if not nums:
        return None
    return nums[-1].replace(",", "").rstrip(".")


def numbers_equal(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def gold_answer(ans: str) -> str:
    return ans.split("####")[-1].strip().replace(",", "")


# ----------------------------------------------------------------------------- hard_math
MATH_CONFIGS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                "number_theory", "prealgebra", "precalculus")
HARD_LEVELS = ("Level 4", "Level 5")


def last_boxed(text: str) -> str | None:
    """Content of the LAST \\boxed{...} with balanced braces; an unclosed trailing box returns the rest."""
    i = text.rfind("\\boxed")
    while i >= 0:
        j = text.find("{", i + 6)
        if j >= 0 and not text[i + 6:j].strip():
            depth, k = 0, j
            while k < len(text):
                depth += (text[k] == "{") - (text[k] == "}")
                if depth == 0:
                    return text[j + 1:k]
                k += 1
            return text[j + 1:]  # truncated generation: unclosed box
        i = text.rfind("\\boxed", 0, i)
    return None


def extract_math_answer(text: str) -> str | None:
    b = last_boxed(text)
    if b is not None:
        return b
    if "Final Answer:" in text:
        tail = text.split("Final Answer:")[-1].strip().splitlines()
        if tail and tail[0].strip():
            return tail[0].strip()
    toks = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", text)
    return toks[-1] if toks else None


def _strip_text_cmds(s: str) -> str:
    for cmd in ("text", "mathrm", "textbf", "mbox"):
        while True:
            i = s.find("\\" + cmd + "{")
            if i < 0:
                break
            j, depth = i + len(cmd) + 2, 1
            while j < len(s) and depth:
                depth += (s[j] == "{") - (s[j] == "}")
                j += 1
            s = s[:i] + s[i + len(cmd) + 2:j - 1] + s[j:]
    return s


def normalize_math(s: str | None) -> str:
    if s is None:
        return ""
    s = _strip_text_cmds(s.strip())
    for a, b in (("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\left", ""), ("\\right", ""),
                 ("\\!", ""), ("\\,", ""), (r"\;", ""), ("\\ ", ""), ("^\\circ", ""), ("^{\\circ}", ""),
                 ("\\$", ""), ("$", ""), ("\\%", ""), (" ", "")):
        s = s.replace(a, b)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt(\d)", r"\\sqrt{\1}", s)
    return s.rstrip(".")


def _to_float(s: str) -> float | None:
    t = s.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s) else s
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", t)
    try:
        if m:
            v = float(m.group(2)) / float(m.group(3))
            return -v if m.group(1) else v
        m = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", t)
        if m:
            return float(m.group(1)) / float(m.group(2))
        return float(t) if re.fullmatch(r"-?(\d+\.?\d*|\.\d+)", t) else None
    except (ValueError, ZeroDivisionError):
        return None


def math_equal(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    a, b = normalize_math(pred), normalize_math(gold)
    if not a or not b:
        return False
    if a == b:
        return True
    fa, fb = _to_float(a), _to_float(b)
    if fa is not None and fb is not None:
        return abs(fa - fb) < 1e-6
    try:  # optional sympy fallback; never fatal
        from sympy.parsing.latex import parse_latex
        return bool(parse_latex(a).equals(parse_latex(b)))
    except Exception:
        return False


def grade(dataset: str, text: str, gold: str) -> bool:
    if dataset == "hard_math":
        return math_equal(extract_math_answer(text), gold)
    return numbers_equal(extract_number(text), gold)


def prompt_hash(q: str) -> str:
    return hashlib.sha256(" ".join(q.split()).lower().encode()).hexdigest()


def _level_rank(row) -> int:
    mt = re.search(r"\d", str(row.get("level", "")))
    return int(mt.group()) if mt else 0


def _rows_hendrycks(load_fn):
    rows = []
    for cfg in MATH_CONFIGS:
        rows.extend(dict(r) for r in load_fn("EleutherAI/hendrycks_math", cfg, split="train"))
    return rows


def _rows_flat(name):
    def f(load_fn):
        return [dict(r) for r in load_fn(name, split="train")]
    return f


HARD_SOURCES = (("EleutherAI/hendrycks_math", _rows_hendrycks),
                ("DigitalLearningGmbH/MATH-lighteval", _rows_flat("DigitalLearningGmbH/MATH-lighteval")),
                ("qwedsacf/competition_math", _rows_flat("qwedsacf/competition_math")))


def load_hard_math(n: int, seed: int, load_fn=None, sources=HARD_SOURCES):
    """-> (problems [(rid, question, gold)], info). Level 4-5 train problems, deduped by prompt SHA-256;
    falls back across sources, topping up hardest-first from lower levels if needed."""
    if load_fn is None:
        from datasets import load_dataset as load_fn
    errs = {}
    for name, fetch in sources:
        try:
            rows = fetch(load_fn)
        except Exception as e:  # noqa: BLE001 - probe next source
            errs[name] = f"{type(e).__name__}: {e}"
            continue
        seen, pool = set(), []
        for r in rows:
            q, sol = r.get("problem"), r.get("solution")
            gold = last_boxed(sol or "")
            h = prompt_hash(q or "")
            if not q or gold is None or h in seen:
                continue
            seen.add(h)
            pool.append((_level_rank(r), h, q, normalize_math(gold)))
        hard = [p for p in pool if f"Level {p[0]}" in HARD_LEVELS]
        rng = np.random.RandomState(seed)
        hard = [hard[i] for i in rng.permutation(len(hard))]
        if len(hard) < n:
            rest = sorted((p for p in pool if p not in hard), key=lambda p: (-p[0], p[1]))
            hard += rest[:n - len(hard)]
        if not hard:
            errs[name] = "no usable rows"
            continue
        hard = hard[:n]
        probs = [(i, q, g) for i, (_l, _h, q, g) in enumerate(hard)]
        return probs, {"name": name, "split": "train", "levels": sorted({p[0] for p in hard}),
                       "n_pool": len(pool), "n": len(probs), "errors": errs}
    raise RuntimeError(f"no hard_math source loadable: {errs}")


def split_hashes(splits: dict[str, list], prompts: dict) -> dict[str, str]:
    return {k: hashlib.sha256("\n".join(sorted(prompt_hash(prompts[i]) for i in v)).encode()).hexdigest()
            for k, v in splits.items()}


def model_commit_sha(model, model_id: str) -> str | None:
    sha = getattr(getattr(model, "config", None), "_commit_hash", None)
    if sha:
        return sha
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model_id).sha
    except Exception:
        return None


# ----------------------------------------------------------------------------- multimodal-safe config
def text_config(cfg):
    """VLM wrappers (Qwen3_5/Qwen4Moe ForConditionalGeneration) keep layers/hidden in text_config."""
    return cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg


def default_layer(cfg) -> int:
    return max(1, (2 * int(text_config(cfg).num_hidden_layers)) // 3)


def move_except(module, skip, prefix=""):
    """Explicit CPU PLE placement without offload hooks (same as colab_oarskv_static_mask_qwen4)."""
    if prefix in skip:
        return
    if not any(name.startswith(prefix + "." if prefix else "") for name in skip):
        module.to("cuda:0")
        return
    for param in module.parameters(recurse=False):
        param.data = param.data.to("cuda:0")
    for name, buf in module.named_buffers(recurse=False):
        setattr(module, name, buf.to("cuda:0"))
    for name, child in module.named_children():
        move_except(child, skip, f"{prefix}.{name}" if prefix else name)


def ple_skip_set(model, min_bytes: int = 8_000_000_000) -> set:
    return {n for n, mod in model.named_modules()
            if n.endswith(".ngram_embedding") and sum(p.numel() * 2 for p in mod.parameters()) > min_bytes}


def vision_module_names(model) -> set:
    return {n for n, _ in model.named_children()
            if any(k in n for k in ("visual", "vision_tower", "vision_model"))} | \
           {n for n, _ in model.named_modules()
            if n.count(".") == 1 and n.split(".")[-1] in ("visual", "vision_tower", "vision_model")}


def load_frozen_bf16_backbone(model_id: str, skip_vision: bool = False):  # pragma: no cover - needs GPU
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    kw = dict(config=cfg, trust_remote_code=True)
    cls = AutoModelForCausalLM
    with init_empty_weights():
        try:
            empty = cls.from_config(cfg, trust_remote_code=True, torch_dtype=torch.bfloat16)
        except ValueError:
            cls = AutoModelForImageTextToText
            empty = cls.from_config(cfg, trust_remote_code=True, torch_dtype=torch.bfloat16)
    skip = ple_skip_set(empty)
    if skip_vision:
        skip |= vision_module_names(empty)
    del empty
    opts = dict(torch_dtype=torch.bfloat16, attn_implementation="sdpa", **kw)
    if skip:
        model = cls.from_pretrained(model_id, low_cpu_mem_usage=True, device_map="cpu", **opts)
        move_except(model, skip)
    else:
        model = cls.from_pretrained(model_id, device_map={"": 0}, **opts)
    model = model.eval().requires_grad_(False)
    model._stopharm_skip = sorted(skip)
    return model


def find_decoder_layers(model, n_layers: int):
    """The text decoder block list (skips vision towers); len must equal text num_hidden_layers."""
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) == n_layers and name.endswith("layers") \
                and not any(k in name for k in ("vision", "visual")):
            return mod
    raise RuntimeError(f"no decoder ModuleList with {n_layers} layers found")


def forward_layer_hidden(model, layers, layer: int, full_ids):
    """hidden_states[layer] (1-indexed block output) via ONE forward hook; returns ((T,D), model_out).

    hidden_states[k] == output of block k-1 (0-indexed) == layers[k-1]; hidden_states[0] is embeddings.
    """
    if layer < 1 or layer > len(layers):
        raise ValueError(f"layer {layer} outside 1..{len(layers)}")
    box = {}

    def hook(_m, _i, out):
        box["h"] = (out[0] if isinstance(out, tuple) else out).detach()

    hd = layers[layer - 1].register_forward_hook(hook)
    try:
        with torch.no_grad():
            out = model(full_ids)
    finally:
        hd.remove()
    return box["h"][0], out


def chat_ids(tok, q: str, dataset: str = "gsm8k") -> list[int]:
    suffix = (HARD_MATH_INSTR if dataset == "hard_math"
              else "\nPut the final numeric answer after 'Final Answer:'.")
    msg = [{"role": "user", "content": q + suffix}]
    try:
        out = tok.apply_chat_template(msg, add_generation_prompt=True, enable_thinking=True, tokenize=True)
    except TypeError:
        out = tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=True)
    if isinstance(out, dict) or hasattr(out, "input_ids"):
        out = out["input_ids"]
    return list(out)


def think_end_seq(tok) -> list[int]:
    tid = tok.convert_tokens_to_ids("</think>")
    unk = getattr(tok, "unk_token_id", None)
    if tid is None or tid < 0 or (unk is not None and tid == unk):
        return list(tok("</think>", add_special_tokens=False)["input_ids"])
    return [int(tid)]


def find_subseq(g: list[int], seq: list[int]) -> int:
    n = len(seq)
    if n == 0:
        return -1
    for i in range(len(g) - n + 1):
        if g[i:i + n] == seq:
            return i
    return -1


def plan_problem(tok, rid, gold, pid, g, args, tseq, stop_ids, think_open=None):
    """Parse one thinking trace -> (plan | None, drop_reason). Shared by vLLM and PyTorch paths."""
    g = list(g)
    if think_open is not None and g and g[0] == think_open:  # template left <think> open: move to prompt
        pid, g = list(pid) + [g[0]], g[1:]
    for st in stop_ids:
        if st is not None and st in g:
            g = g[:g.index(st)]
    te = find_subseq(g, tseq)
    if te < 0:
        return None, "unfinished"
    if te < 8:
        return None, "short"
    full_txt = tok.decode(g[te + len(tseq):], skip_special_tokens=True)
    full_ok = grade(getattr(args, "dataset", "gsm8k"), full_txt.split("Final Answer:")[-1], gold)
    cand = [j for j in range(te) if "\n\n" in tok.decode([g[j]])]
    if len(cand) < 2 and te >= 16:
        stride_n = min(args.max_ckpts, max(2, te // 48))
        cand = sorted(set(np.linspace(max(4, te // (stride_n + 1)), te - 1, stride_n).round().astype(int).tolist()))
    if len(cand) > args.max_ckpts:
        sel = np.linspace(0, len(cand) - 1, args.max_ckpts).round().astype(int)
        cand = [cand[k] for k in sorted(set(sel.tolist()))]
    if len(cand) < 2:
        return None, "short"
    return {"rid": rid, "gold": gold, "pid": list(pid), "g": g[:te], "te": te,
            "full_ok": bool(full_ok), "cand": [int(c) for c in cand]}, None


def make_record(plan, feats, tc_list):
    tc = np.array(tc_list, dtype=np.int64)
    fo = plan["full_ok"]
    return {"rid": plan["rid"], "feats": feats, "harm": (fo & (tc == 0)).astype(np.int64),
            "trunc_correct": tc, "stop_gain": ((not fo) & (tc == 1)).astype(np.int64),
            "ckpts": np.array(plan["cand"]), "t_full": plan["te"], "full_correct": bool(fo)}


def choose_backend(args, model_id: str) -> str:
    if args.gen_backend != "auto":
        return args.gen_backend
    try:
        import vllm  # noqa: F401
    except Exception:
        return "pytorch"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] >= 10:
        return "pytorch"
    if "qwen4" in model_id.lower():  # CPU-PLE model: pure PyTorch unless vLLM explicitly requested
        return "pytorch"
    return "vllm"


def _hidden_entropy(model, layers, layer, prompt_ids, gen_ids):  # pragma: no cover - needs GPU
    full = torch.tensor([prompt_ids + gen_ids], dtype=torch.long).to("cuda:0")
    hl, out = forward_layer_hidden(model, layers, layer, full)
    P = len(prompt_ids)
    h = hl[P:].float().cpu().numpy()  # causal: position j sees <=j
    lg = out.logits[0, P - 1:-1]
    ents = []
    for c in range(0, lg.shape[0], 256):
        p = torch.softmax(lg[c:c + 256].float(), -1)
        tv, _ = p.topk(20, -1)
        tv = tv / tv.sum(-1, keepdim=True)
        ents.append(-(tv * tv.clamp_min(1e-12).log()).sum(-1).cpu())
    ent_arr = torch.cat(ents).numpy()
    del out, lg, full, hl
    return h, ent_arr


def _trunc_correct(tok, outs, gold, dataset: str = "gsm8k"):
    return [int(grade(dataset, tok.decode(o, skip_special_tokens=True), gold)) for o in outs]


def _vllm_phase1(args, tok, prob, close_ids, tseq, think_open, ckpt_dir):  # pragma: no cover - needs GPU
    import gc

    from vllm import LLM, SamplingParams
    p1 = ckpt_dir / "phase1_traces.pt" if ckpt_dir else None
    if p1 and p1.exists():
        return torch.load(p1, weights_only=False)
    major = torch.cuda.get_device_capability(0)[0]
    llm = LLM(model=args.model_id, dtype="bfloat16", max_model_len=max(3072, args.max_think_tokens + 1024),
              max_num_seqs=128, gpu_memory_utilization=0.88, trust_remote_code=True, enforce_eager=(major >= 10))
    stop_ids = [tok.pad_token_id, tok.eos_token_id]
    pids = [chat_ids(tok, q, args.dataset) for _, q, _ in prob]
    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=args.max_think_tokens)
    outs = llm.generate([{"prompt_token_ids": p} for p in pids], sp)
    plans, dropped = [], {"unfinished": 0, "short": 0}
    for (rid, _q, gold), pid, o in zip(prob, pids, outs, strict=True):
        plan, why = plan_problem(tok, rid, gold, pid, list(o.outputs[0].token_ids), args, tseq, stop_ids, think_open)
        if plan is None:
            dropped[why] += 1
        else:
            plans.append(plan)
    seqs = [plan["pid"] + plan["g"][:t + 1] + close_ids for plan in plans for t in plan["cand"]]
    touts = llm.generate([{"prompt_token_ids": s} for s in seqs],
                         SamplingParams(temperature=0.0, max_tokens=args.trunc_tokens)) if seqs else []
    flat = [list(o.outputs[0].token_ids) for o in touts]
    cur = 0
    for plan in plans:
        k = len(plan["cand"])
        plan["tc"] = _trunc_correct(tok, flat[cur:cur + k], plan["gold"], args.dataset)
        cur += k
    res = {"plans": plans, "dropped": dropped}
    if p1:
        atomic_save(res, p1)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return res


def real_generate_records(args, ckpt_dir: Path | None):  # pragma: no cover - needs GPU
    import gc

    from datasets import load_dataset
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    mid = args.model_id
    tok = AutoTokenizer.from_pretrained(mid, padding_side="left", trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = AutoConfig.from_pretrained(mid, trust_remote_code=True)
    layer = args.layer if args.layer >= 0 else default_layer(cfg)
    if args.dataset == "hard_math":
        prob, dinfo = load_hard_math(args.n_problems, args.seed)
    else:
        ds = load_dataset(DATASET[0], DATASET[1], split="train")
        n = min(args.n_problems, len(ds))
        prob = [(i, ds[i]["question"], gold_answer(ds[i]["answer"])) for i in range(n)]
        dinfo = {"name": DATASET[0], "split": "train", "n": n}
    prompts = {i: q for i, q, _ in prob}
    close_ids = tok(CLOSE_SUFFIX, add_special_tokens=False)["input_ids"]
    tseq = think_end_seq(tok)
    to = tok.convert_tokens_to_ids("<think>")
    think_open = to if isinstance(to, int) and to >= 0 and to != getattr(tok, "unk_token_id", None) else None
    stop_ids = [tok.pad_token_id, tok.eos_token_id]
    prog = ckpt_dir / "data_progress.pt" if ckpt_dir else None
    recs = torch.load(prog, weights_only=False)["recs"] if prog and prog.exists() else []
    done = {r["rid"] for r in recs}
    todo = [p for p in prob if p[0] not in done]
    drops = {"unfinished": 0, "short": 0}
    backend = choose_backend(args, mid)
    t0 = time.time()
    phase1 = None
    if backend == "vllm":
        try:
            phase1 = _vllm_phase1(args, tok, todo, close_ids, tseq, think_open, ckpt_dir)
        except Exception as e:
            if args.gen_backend == "vllm":
                raise
            print(f"[stopharm] vLLM unavailable for {mid} ({type(e).__name__}: {e}); "
                  "falling back to PyTorch BF16 generation", flush=True)
            backend = "pytorch"
            gc.collect()
            torch.cuda.empty_cache()
    model = load_frozen_bf16_backbone(mid, args.skip_vision)
    layers = find_decoder_layers(model, int(text_config(model.config).num_hidden_layers))
    sha = model_commit_sha(model, mid)

    def save_prog():
        if prog:
            atomic_save({"recs": recs}, prog)

    if phase1 is not None:  # Phase 2: prefill-only features with the single-layer hook
        drops = dict(phase1["dropped"])
        for i, plan in enumerate(phase1["plans"]):
            h, ent = _hidden_entropy(model, layers, layer, plan["pid"], plan["g"])
            recs.append(make_record(plan, causal_features(h, ent, plan["cand"]), plan["tc"]))
            if (i + 1) % 16 == 0:
                save_prog()
                print(f"[stopharm] phase2 {i + 1}/{len(phase1['plans'])} elapsed={time.time() - t0:.1f}s", flush=True)
        save_prog()
    else:
        gcfg = GenerationConfig(max_new_tokens=args.max_think_tokens, do_sample=True, temperature=0.6,
                                top_p=0.95, top_k=20, pad_token_id=tok.pad_token_id,
                                eos_token_id=tok.eos_token_id)
        tcfg = GenerationConfig(max_new_tokens=args.trunc_tokens, do_sample=False,
                                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)

        def batched_generate(seqs, cfg_):
            L = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(seqs), L), dtype=torch.long)
            for k, s in enumerate(seqs):
                ids[k, L - len(s):] = torch.tensor(s, dtype=torch.long)
                att[k, L - len(s):] = 1
            with torch.no_grad():
                out = model.generate(input_ids=ids.to("cuda:0"), attention_mask=att.to("cuda:0"),
                                     generation_config=cfg_)
            res = [o[L:].tolist() for o in out]
            del out, ids, att
            return res

        for bi in range(0, len(todo), args.gen_batch):
            batch = todo[bi:bi + args.gen_batch]
            pids = [chat_ids(tok, q, args.dataset) for _, q, _ in batch]
            gens = batched_generate(pids, gcfg)
            jobs = []
            for (rid, _q, gold), pid, g in zip(batch, pids, gens, strict=True):
                plan, why = plan_problem(tok, rid, gold, pid, g, args, tseq, stop_ids, think_open)
                if plan is None:
                    drops[why] += 1
                    continue
                h, ent = _hidden_entropy(model, layers, layer, plan["pid"], plan["g"])
                jobs.append((plan, causal_features(h, ent, plan["cand"])))
            flat_seqs = [plan["pid"] + plan["g"][:t + 1] + close_ids for plan, _ in jobs for t in plan["cand"]]
            flat_outs = []
            trunc_bs = max(args.gen_batch, args.trunc_batch)
            for s0 in range(0, len(flat_seqs), trunc_bs):
                flat_outs.extend(batched_generate(flat_seqs[s0:s0 + trunc_bs], tcfg))
            cur = 0
            for plan, feats in jobs:
                k = len(plan["cand"])
                recs.append(make_record(plan, feats, _trunc_correct(tok, flat_outs[cur:cur + k], plan["gold"], args.dataset)))
                cur += k
            save_prog()
            print(f"[stopharm] batch {bi // args.gen_batch + 1}/{(len(todo) + args.gen_batch - 1) // args.gen_batch} "
                  f"recs={len(recs)} drop_unfin={drops['unfinished']} drop_short={drops['short']} "
                  f"elapsed={time.time() - t0:.1f}s", flush=True)
    meta = {"model_commit": sha, "layer": layer, "hidden_size": int(text_config(model.config).hidden_size),
            "dataset_info": dinfo,
            "gpu": torch.cuda.get_device_name(0), "dropped_unfinished": drops["unfinished"],
            "dropped_short": drops["short"], "gen_backend": backend,
            "cpu_resident_modules": getattr(model, "_stopharm_skip", [])}
    return recs, prompts, meta


# ----------------------------------------------------------------------------- export
def export_artifacts(out_dir: Path, model, mean, std, manifest: dict, receipt: dict,
                     out_tar: Path | None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    sd["feat_mean"] = torch.tensor(mean)
    sd["feat_std"] = torch.tensor(std)
    sd = {k: v.float().contiguous() for k, v in sd.items()}
    manifest = dict(manifest, tensor_schema={k: {"shape": list(v.shape), "dtype": "float32"}
                                             for k, v in sorted(sd.items())})
    try:
        from safetensors.torch import save_file
        weights = out_dir / "stopharm_predictor.safetensors"
        tmp = out_dir / "stopharm_predictor.safetensors.tmp"
        save_file(sd, str(tmp))
        os.replace(tmp, weights)
    except ImportError:
        weights = out_dir / "stopharm_predictor.pt"
        atomic_save(sd, weights)
    manifest = dict(manifest, weights_file=weights.name, weights_sha256=sha256_file(weights))
    atomic_write_text(json.dumps(manifest, indent=2, sort_keys=True), out_dir / "stopharm_threshold_manifest.json")
    receipt = dict(receipt, weights_sha256=manifest["weights_sha256"])
    atomic_write_text(json.dumps(receipt, indent=2, sort_keys=True, default=str), out_dir / "receipt.json")
    names = [weights.name, "stopharm_threshold_manifest.json", "receipt.json"]
    sums = "".join(f"{sha256_file(out_dir / n)}  {n}\n" for n in names)
    atomic_write_text(sums, out_dir / "SHA256SUMS")
    if out_tar:
        out_tar = Path(out_tar)
        out_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_tar, "w:gz") as tf:
            for n in [*names, "SHA256SUMS"]:
                tf.add(out_dir / n, arcname=n)
    return {"files": names + ["SHA256SUMS"]}


def verify_sums(out_dir: Path) -> bool:
    for line in (Path(out_dir) / "SHA256SUMS").read_text().splitlines():
        h, n = line.split("  ", 1)
        if sha256_file(Path(out_dir) / n) != h:
            return False
    return True


# ----------------------------------------------------------------------------- main pipeline
def run(args) -> dict:
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    if ckpt_dir:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta = {"model_commit": None, "layer": args.layer, "gpu": None}
    leak = None
    if args.dry_run or args.mode == "dry":
        dim = 32
        recs, prompts = synth_records(args.n_problems, dim, args.seed)
        leak = causal_leak_test(recs, seed=args.seed)
        if not leak["pass"]:
            raise AssertionError(f"causal leak: {leak}")
        for r in recs:
            r.pop("_hidden"), r.pop("_ent")
        meta.update(hidden_size=dim, dataset_info={"name": "synthetic", "split": "synthetic"}, model_commit="synthetic-dry-run", layer=max(args.layer, 0))
        mode = "dry-run"
    else:
        recs, prompts, m = real_generate_records(args, ckpt_dir)
        meta.update(m)
        mode = "real"
    by_id = {r["rid"]: r for r in recs}
    splits = split_requests(list(by_id), args.seed)
    assert_disjoint(splits)
    assert_prompt_disjoint(splits, prompts)
    sp = {k: [by_id[i] for i in v] for k, v in splits.items()}
    if min(len(v) for v in sp.values()) == 0:
        raise RuntimeError("empty split; increase --n-problems")
    allf = np.concatenate([r["feats"] for r in sp["train"]])
    feat_dim = int(allf.shape[1] - N_SCALARS)  # actual hook dim (h.shape[-1]); may differ from text_config.hidden_size
    dataset_meta = dict(meta.get("dataset_info") or {}, dataset=getattr(args, "dataset", "gsm8k"),
                        split_hashes=split_hashes(splits, prompts),
                        mean_ckpts_per_problem=float(np.mean([len(r["ckpts"]) for r in recs])))
    mean = allf.mean(0).astype(np.float32)
    std = (allf.std(0) + 1e-6).astype(np.float32)

    smoke = resume_smoke(sp["train"], mean, std, args.seed, ckpt_dir or out_dir)
    if not smoke["pass"]:
        raise RuntimeError(f"20/10 resume smoke failed: {smoke}")
    if args.resume_smoke_only:
        return {"smoke": smoke}

    tr = Trainer(sp["train"], mean, std, args.seed, bs=args.batch_requests, lr=args.lr)
    tpath = ckpt_dir / "train_state.pt" if ckpt_dir else None
    if tpath and tpath.exists():
        tr.load(tpath)
    tr.run(max(0, args.steps - tr.step), tpath, args.ckpt_every)
    n_params = param_count(tr.model)
    if n_params >= 2_000_000:
        raise RuntimeError(f"probe too large: {n_params}")

    cal_scores = score_records(tr.model, sp["calib"], mean, std)
    cert = certify(sp["calib"], cal_scores, ALPHAS, args.delta)
    te_scores = score_records(tr.model, sp["test"], mean, std)
    tt = time.perf_counter()
    nsteps = 0
    for r in sp["test"]:
        x = (torch.from_numpy(r["feats"]) - torch.tensor(mean)) / torch.tensor(std)
        with torch.no_grad():
            for k in range(x.shape[0]):
                tr.model(x[k:k + 1])
                nsteps += 1
    latency_ms = (time.perf_counter() - tt) * 1000 / max(1, nsteps)

    per_alpha = {}
    for a, c in cert["alphas"].items():
        tau = c["tau"] if c["certified"] else -1.0
        o = policy_outcomes(sp["test"], te_scores, tau)
        o.pop("lost")
        per_alpha[a] = {"calib": c, "test": o}
    wall = time.time() - t0
    cu_rate = args.cu_per_hour
    gpu_h = wall / 3600.0 if mode == "real" else 0.0
    cert_any = [v["calib"]["certified"] for v in per_alpha.values()]
    ok_test = all(v["test"]["lost_rate"] <= float(a) + 1e-12 for a, v in per_alpha.items()
                  if v["calib"]["certified"])
    if not any(cert_any):
        verdict = "DROP"
    elif all(cert_any) and ok_test and per_alpha[str(ALPHAS[-1])]["test"]["savings"] > 0:
        verdict = "GO"
    else:
        verdict = "HOLD"
    manifest = {
        "schema": SCHEMA, "model_id": args.model_id, "model_commit": meta["model_commit"],
        "layer_index": meta["layer"], "hidden_size": meta["hidden_size"],
        "text_config_hidden_size": meta["hidden_size"], "feat_dim": feat_dim, "input_dim": feat_dim + N_SCALARS,
        "dataset": dataset_meta,
        "feature_spec": {"hidden": "last-token intermediate-layer hidden at checkpoint",
                         "scalars": ["pos", "log1p_pos", "dist_prev_ckpt", "mean_top20_entropy_last8",
                                     "norm_delta_hidden", "cos_hidden_delta"],
                         "checkpoint": "paragraph boundary (\\n\\n) inside thinking",
                         "normalize": "feat_mean/feat_std in weights file"},
        "probe": {"widths": [128, 32], "params": n_params, "output": "sigmoid P(stop_harm)"},
        "stop_rule": "stop at first checkpoint t with score(h_<=t) <= tau",
        "close_suffix": CLOSE_SUFFIX,
        "thresholds": {a: {"tau": v["calib"]["tau"], "certified": v["calib"]["certified"],
                           "delta": args.delta, "calib_ucb": v["calib"]["calib_ucb"]}
                       for a, v in per_alpha.items()},
        "certifier": "P11 exact-binomial Clopper-Pearson, cumulative envelope over ascending tau",
        "causal_invariant": {"attested": True, "leak_test": leak,
                             "statement": "features at t depend only on tokens <= t"},
        "sse_early_stop_hook": {"compatible": "llama-server ChunkObserver StopIteration",
                                "needs": "layer hidden + top-20 entropy history per slot"},
    }
    receipt = {
        "schema": SCHEMA, "task": args.task_id, "model_id": args.model_id, "mode": mode,
        "gen_backend": meta.get("gen_backend"), "dataset": dataset_meta, "feat_dim": feat_dim,
        "model_commit": meta["model_commit"], "gpu": meta["gpu"],
        "split_counts": {k: len(v) for k, v in sp.items()},
        "split_checkpoint_counts": {k: int(sum(len(r["harm"]) for r in v)) for k, v in sp.items()},
        "resume_smoke_20_10": smoke, "train_steps": tr.step, "probe_params": n_params,
        "harm_rate_train": float(np.mean(np.concatenate([r["harm"] for r in sp["train"]]))),
        "per_alpha": per_alpha, "predictor_latency_ms_per_step": latency_ms,
        "metrics": {"wall_s": wall, "gpu_hours": gpu_h, "cu_per_hour": cu_rate,
                    "cu": (gpu_h * cu_rate) if cu_rate is not None else None},
        "verdict": verdict,
    }
    export_artifacts(out_dir, tr.model, mean, std, manifest, receipt, Path(args.out_tar) if args.out_tar else None)
    return receipt


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--task-id", default="COLAB-STOPHARM-PREDICTOR-QWEN-1")
    p.add_argument("--gen-backend", choices=("auto", "vllm", "pytorch"), default="auto")
    p.add_argument("--skip-vision", action="store_true",
                   help="keep VLM vision tower on CPU (text-only probe)")
    p.add_argument("--mode", choices=["dry", "real"], default="dry")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--out-tar", default=None)
    p.add_argument("--checkpoint-dir", default=None)
    p.add_argument("--resume-smoke-only", action="store_true")
    p.add_argument("--dataset", choices=("gsm8k", "hard_math"), default="gsm8k")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-problems", type=int, default=1200)
    p.add_argument("--layer", type=int, default=-1, help="-1 => 2/3 depth")
    p.add_argument("--max-think-tokens", type=int, default=2048)
    p.add_argument("--trunc-tokens", type=int, default=64)
    p.add_argument("--max-ckpts", type=int, default=10)
    p.add_argument("--gen-batch", type=int, default=32)
    p.add_argument("--trunc-batch", type=int, default=64)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-requests", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ckpt-every", type=int, default=50)
    p.add_argument("--delta", type=float, default=DELTA)
    p.add_argument("--cu-per-hour", type=float, default=None)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run and args.n_problems == 1200:
        args.n_problems = 400
    rec = run(args)
    print(json.dumps({"verdict": rec.get("verdict"), "smoke": rec.get("resume_smoke_20_10", rec.get("smoke"))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
