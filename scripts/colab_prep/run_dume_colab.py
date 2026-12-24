#!/usr/bin/env python3
"""Clean-room DUME (closed-form ridge MoE upcycling) screen for Colab GPU.

Box: MOE-DUME-UPCYCLE-AND-UNLEARN-1.  Self-contained: numpy core (CPU-testable)
+ lazily-imported torch/transformers/peft/datasets GPU pipeline.  No HF token.

Recipe (re-derived from the brief, not copied from any repo):
  per layer l, with MLP input X (tokens x H) and one-hot domain labels Y (tokens x E)
  collected along domain-FORCED expert paths:
      S_xx = sum X^T X ,  S_xy = sum X^T Y ,  W = (S_xx + lam I)^-1 S_xy
  non-MLP weights are averaged, MLPs stay as experts, router = W (optionally col-normalised).

Usage:
  python run_dume_colab.py --dry-run                # CPU, synthetic, no network
  python run_dume_colab.py --model unsloth/Llama-3.2-1B-Instruct   # Colab GPU
  python run_dume_colab.py --check-hf               # token-free HF availability probe
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
import time

import numpy as np

OUT_DEFAULT = "/content/dume_out/moe_dume_upcycle_unlearn_1.json"
NORMS = ("none", "l2", "rms")
CANDIDATE_BASES = (  # open, non-gated mirrors (checked at runtime, no token)
    "unsloth/Llama-3.2-3B-Instruct",
    "unsloth/Llama-3.2-1B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
)
LAMBDAS_REL = (1e-6, 1e-3, 1e-1, 10.0)  # lambda = rel * trace(S_xx)/H
LOSS_BUDGET_PP = 2.0  # per-domain accuracy loss budget vs own expert
ADDREMOVE_TOL = 1e-5


# --------------------------------------------------------------------------- core math
def normalize(x: np.ndarray, mode: str, eps: float = 1e-12) -> np.ndarray:
    """Per-token feature normalisation. rms := sqrt(H) * l2 (exact identity used for stats)."""
    if mode == "none":
        return x
    n = np.linalg.norm(x, axis=-1, keepdims=True) + eps
    if mode == "l2":
        return x / n
    if mode == "rms":
        return x / n * np.sqrt(x.shape[-1])
    raise ValueError(f"unknown norm mode {mode!r}")


class DomainStats:
    """Sufficient statistics of one domain at one layer (float64). rms is derived from l2."""

    def __init__(self, H: int):
        self.H = H
        self.xx = {m: np.zeros((H, H)) for m in ("none", "l2")}
        self.sx = {m: np.zeros(H) for m in ("none", "l2")}
        self.n = 0

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        for m in ("none", "l2"):
            xn = normalize(x, m)
            self.xx[m] += xn.T @ xn
            self.sx[m] += xn.sum(0)
        self.n += x.shape[0]

    def get(self, norm: str):
        if norm in ("none", "l2"):
            return self.xx[norm], self.sx[norm]
        if norm == "rms":
            return self.xx["l2"] * self.H, self.sx["l2"] * np.sqrt(self.H)
        raise ValueError(norm)

    @classmethod
    def from_arrays(cls, xx_none, sx_none, xx_l2, sx_l2, n):
        s = cls(xx_none.shape[0])
        s.xx = {"none": np.asarray(xx_none, np.float64), "l2": np.asarray(xx_l2, np.float64)}
        s.sx = {"none": np.asarray(sx_none, np.float64), "l2": np.asarray(sx_l2, np.float64)}
        s.n = int(n)
        return s


def assemble(stats: list, norm: str):
    """Total S_xx (H,H), S_xy (H,E) (column j = domain j), counts (E,)."""
    H = stats[0].H
    sxx = np.zeros((H, H))
    sxy = np.zeros((H, len(stats)))
    for j, s in enumerate(stats):
        xx, sx = s.get(norm)
        sxx += xx
        sxy[:, j] = sx
    return sxx, sxy, np.array([s.n for s in stats], dtype=np.float64)


def ridge_from_sxx_sxy(sxx, sxy, lam_rel: float, counts=None, sx_total=None, bias=False,
                       col_norm=False):
    """W=(Sxx+lam I)^-1 Sxy. lam = lam_rel*trace/H. bias => augmented with constant-1 feature."""
    H = sxx.shape[0]
    lam = lam_rel * np.trace(sxx) / H
    if bias:
        A = np.zeros((H + 1, H + 1))
        A[:H, :H] = sxx
        A[:H, H] = sx_total
        A[H, :H] = sx_total
        A[H, H] = counts.sum()
        b = np.vstack([sxy, counts[None, :]])
        A = A + lam * np.eye(H + 1)
        Wb = np.linalg.solve(A, b)
        W, bvec = Wb[:H], Wb[H]
    else:
        W = np.linalg.solve(sxx + lam * np.eye(H), sxy)
        bvec = np.zeros(sxy.shape[1])
    if col_norm:
        W = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-12)
        bvec = np.zeros_like(bvec) if not bias else bvec
    return W, bvec


def fit_router(stats: list, norm="l2", lam_rel=1e-3, bias=False, col_norm=True):
    sxx, sxy, counts = assemble(stats, norm)
    return ridge_from_sxx_sxy(sxx, sxy, lam_rel, counts, sxy.sum(1), bias, col_norm)


def route(x, W, b, norm="l2", weighting="top1", temp=0.1):
    """Return (T,E) mixture weights."""
    logits = normalize(np.asarray(x, np.float64), norm) @ W + b
    if weighting == "top1":
        w = np.zeros_like(logits)
        w[np.arange(len(w)), logits.argmax(1)] = 1.0
        return w
    if weighting == "softmax":
        z = logits / temp
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)
    raise ValueError(weighting)


# ----------------------------------------------------------------- add / remove audit
def add_remove_audit(stats: list, remove_idx: int, norm="l2", lam_rel=1e-3, probe=None,
                     col_norm=True) -> dict:
    """Subtract expert k's stats from the total vs fresh rebuild from retained experts.

    Reported twice: fp64 accumulators (algebraic exactness) and fp32 accumulators
    (what a streaming implementation would store).
    """
    keep = [i for i in range(len(stats)) if i != remove_idx]
    out = {}
    for tag, dt in (("fp64", np.float64), ("fp32", np.float32)):
        sxx_tot, sxy_tot, _ = assemble(stats, norm)
        sxx_tot, sxy_tot = sxx_tot.astype(dt), sxy_tot.astype(dt)
        # per-domain contribution with column = remove_idx populated
        sxy_k_full = np.zeros_like(sxy_tot)
        sxy_k_full[:, remove_idx] = assemble([stats[remove_idx]], norm)[1][:, 0].astype(dt)
        sxx_k = assemble([stats[remove_idx]], norm)[0].astype(dt)
        sxx_sub = (sxx_tot - sxx_k).astype(np.float64)
        sxy_sub = (sxy_tot - sxy_k_full)[:, keep].astype(np.float64)
        sxx_fr, sxy_fr, _ = assemble([stats[i] for i in keep], norm)
        err_xx = np.abs(sxx_sub - sxx_fr)
        err_xy = np.abs(sxy_sub - sxy_fr)
        rel = float(np.linalg.norm(sxx_sub - sxx_fr) / (np.linalg.norm(sxx_fr) + 1e-300))
        rel_xy = float(np.linalg.norm(sxy_sub - sxy_fr) / (np.linalg.norm(sxy_fr) + 1e-300))
        r = {"max_abs_err_sxx": float(err_xx.max()), "max_abs_err_sxy": float(err_xy.max()),
             "rel_frobenius_err_sxx": rel, "rel_frobenius_err_sxy": rel_xy}
        cnt = np.array([stats[i].n for i in keep], dtype=np.float64)
        Wsub, _ = ridge_from_sxx_sxy(sxx_sub, sxy_sub, lam_rel, cnt, sxy_sub.sum(1), False, col_norm)
        Wfr, _ = ridge_from_sxx_sxy(sxx_fr, sxy_fr, lam_rel, cnt, sxy_fr.sum(1), False, col_norm)
        r["max_abs_err_W"] = float(np.abs(Wsub - Wfr).max())
        r["rel_frobenius_err_W"] = float(np.linalg.norm(Wsub - Wfr) / (np.linalg.norm(Wfr) + 1e-300))
        if probe is not None and len(probe):
            a = normalize(probe, norm) @ Wsub
            c = normalize(probe, norm) @ Wfr
            r["routing_argmax_agreement_pct"] = float(100.0 * (a.argmax(1) == c.argmax(1)).mean())
        else:
            r["routing_argmax_agreement_pct"] = None
        out[tag] = r
    return out


def order_control(stats: list, norm="l2") -> dict:
    """fp32 streaming sums in different expert orders must agree (order-control)."""
    sums = []
    for perm in itertools.permutations(range(len(stats))):
        acc = np.zeros_like(stats[0].get(norm)[0], dtype=np.float32)
        for i in perm:
            acc = acc + stats[i].get(norm)[0].astype(np.float32)
        sums.append(acc)
    ref = sums[0]
    return {"n_orders": len(sums),
            "max_rel_frobenius_diff": float(max(np.linalg.norm(s - ref) / np.linalg.norm(ref)
                                                for s in sums))}


# ------------------------------------------------------------ fingerprint / cache audit
def fingerprint_arrays(items) -> str:
    """sha256 over (name, dtype, shape, raw bytes) of an iterable of (name, ndarray)."""
    h = hashlib.sha256()
    for name, arr in items:
        a = np.ascontiguousarray(arr)
        h.update(f"{name}|{a.dtype}|{a.shape}".encode())
        h.update(a.view(np.uint8).reshape(-1).data)
    return h.hexdigest()


class StatsCache:
    def __init__(self, fingerprint: str, stats):
        self.fingerprint, self.stats = fingerprint, stats

    def valid_for(self, fingerprint: str) -> bool:
        return self.fingerprint == fingerprint


def cache_get(cache: StatsCache, current_fp: str):
    """Return (stats, invalidated). Stale cache is dropped (None), never silently reused."""
    if cache.valid_for(current_fp):
        return cache.stats, False
    return None, True


# ------------------------------------------------------------------- splits / verdict
def text_id(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def assert_disjoint(splits: dict) -> dict:
    """splits: name -> list[str]. Raises on any shared text; returns pairwise overlap counts."""
    ids = {k: {text_id(t) for t in v} for k, v in splits.items()}
    rep = {}
    for a, b in itertools.combinations(ids, 2):
        rep[f"{a}&{b}"] = len(ids[a] & ids[b])
    bad = {k: v for k, v in rep.items() if v}
    if bad:
        raise AssertionError(f"split overlap detected: {bad}")
    return rep


def split_texts(texts, sizes: dict, seed=0):
    """Deterministic dedup + shuffle + contiguous disjoint slices."""
    uniq = sorted({t for t in texts if t.strip()}, key=text_id)
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    out, o = {}, 0
    for k, n in sizes.items():
        out[k] = uniq[o:o + n]
        o += n
    return out


def bootstrap_ci(diff, n=2000, seed=0):
    d = np.asarray(diff, float)
    rng = np.random.RandomState(seed)
    m = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(n)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def verdict(r: dict) -> dict:
    """GO/DROP per brief: disjoint, add/remove pass, invalidation detected, beats averaging
    (CI lower bound > 0), no domain loses > 2pp vs its expert."""
    reasons = []
    if r.get("disjoint_overlap_total", 1) != 0:
        reasons.append("split contamination")
    ar = r.get("add_remove", {}).get("fp64", {})
    if not ar or ar.get("rel_frobenius_err_sxx", 1) >= ADDREMOVE_TOL:
        reasons.append("add/remove subtraction != rebuild")
    if not r.get("cache_invalidation", {}).get("detected", False):
        reasons.append("feature-shift not detected")
    a = r.get("headline", {})
    if a.get("dume_minus_wavg_ci95_low") is None or a["dume_minus_wavg_ci95_low"] <= 0:
        reasons.append("DUME does not beat weight-averaging (CI95 low <= 0)")
    for dom, loss in (a.get("loss_vs_expert_pp") or {}).items():
        if loss > LOSS_BUDGET_PP:
            reasons.append(f"domain {dom} loses {loss:.2f}pp > {LOSS_BUDGET_PP}pp vs expert")
    return {"verdict": "GO" if not reasons else "DROP", "reasons": reasons,
            "scope": "GO = proceed to HF-vs-GGUF logit parity gate only; not a deployment decision"}


# ----------------------------------------------------------------------------- dry run
def dry_run(out_path: str, seed=0, H=32, L=2, E=3) -> dict:
    rng = np.random.RandomState(seed)
    mu = rng.randn(E, H) * 2.0

    def draw(n, k):
        return mu[k] + rng.randn(n, H)

    stats = [[DomainStats(H) for _ in range(E)] for _ in range(L)]
    for layer in range(L):
        for k in range(E):
            stats[layer][k].update(draw(2000, k))
    split_rep = assert_disjoint({"calib": ["a", "b"], "val": ["c"], "test": ["d"]})
    probe = np.vstack([draw(200, k) for k in range(E)])
    labels = np.repeat(np.arange(E), 200)
    table = []
    for norm, lam, wt in itertools.product(NORMS, LAMBDAS_REL, ("top1", "softmax")):
        W, b = fit_router(stats[0], norm, lam)
        w = route(probe, W, b, norm, wt)
        table.append({"norm": norm, "lam_rel": lam, "weighting": wt,
                      "route_acc_pct": float(100 * (w.argmax(1) == labels).mean())})
    ar = add_remove_audit(stats[0], 1, "l2", 1e-3, probe)
    fp0 = fingerprint_arrays([("w", rng.randn(4, 4).astype(np.float32))])
    w2 = rng.randn(4, 4).astype(np.float32)
    cache = StatsCache(fingerprint_arrays([("w", w2)]), stats)
    w2p = w2.copy()
    w2p[0, 0] = np.nextafter(w2p[0, 0], np.float32(10))
    _, inval = cache_get(cache, fingerprint_arrays([("w", w2p)]))
    rec = {"schema": "moe_dume_upcycle_unlearn_1.v1", "dry_run": True,
           "note": "synthetic features; no model, no GPU; verdict not meaningful",
           "disjoint_overlap_total": sum(split_rep.values()),
           "router_normalization_table": table, "add_remove": ar,
           "order_control": order_control(stats[0]),
           "cache_invalidation": {"detected": bool(inval), "fingerprint_sample": fp0[:16]},
           "verdict": {"verdict": "DRYRUN", "reasons": ["synthetic"]}}
    _write(out_path, rec)
    return rec


def _write(path, rec):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(rec, f, indent=1, default=float)


# ------------------------------------------------------------------- HF availability
def check_hf_open(repo: str) -> dict:
    """Token-free: public model_info; gated => unusable without token."""
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo, token=False)
        return {"repo": repo, "ok": not bool(getattr(info, "gated", False)),
                "gated": getattr(info, "gated", None), "sha": info.sha}
    except Exception as e:  # noqa: BLE001  network/404/gated
        return {"repo": repo, "ok": False, "error": f"{type(e).__name__}: {str(e)[:120]}"}


def pick_base(pref=None) -> dict:
    tried = []
    for repo in ([pref] if pref else []) + list(CANDIDATE_BASES):
        r = check_hf_open(repo)
        tried.append(r)
        if r["ok"]:
            return {"chosen": r, "tried": tried}
    raise SystemExit(f"no open base found: {tried}")


# --------------------------------------------------------------------- GPU pipeline
DOMAINS = ("math", "code", "general")


def load_domain_texts(seed=0):
    from datasets import load_dataset
    gsm = load_dataset("openai/gsm8k", "main")
    m = [f"Question: {r['question']}\nAnswer: {r['answer']}"
         for s in ("train", "test") for r in gsm[s]]
    ca = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
    c = [f"### Instruction:\n{r['instruction']}\n{r.get('input', '')}\n### Response:\n{r['output']}"
         for r in ca]
    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:40000]")
    g = [r["text"].strip() for r in wt if len(r["text"]) > 400]
    return {"math": m, "code": c, "general": g}


def run_gpu(args) -> dict:  # pragma: no cover - requires GPU/network
    import copy

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda"
    dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    t0 = time.time()
    sel = pick_base(args.model)
    base = sel["chosen"]["repo"]
    tok = AutoTokenizer.from_pretrained(base)
    tok.pad_token = tok.pad_token or tok.eos_token
    L_MAX = args.max_len
    raw = load_domain_texts(args.seed)
    sizes = {"train": args.n_train, "calib": args.n_calib, "val": args.n_val, "test": args.n_test}
    split = {d: split_texts(raw[d], sizes, args.seed) for d in DOMAINS}
    # cross-domain + cross-split disjointness (all domains jointly)
    flat = {f"{d}.{s}": split[d][s] for d in DOMAINS for s in sizes}
    overlap = assert_disjoint(flat)
    overlap_total = sum(overlap.values())

    def batches(texts, bs=args.bs):
        for i in range(0, len(texts), bs):
            e = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True,
                    max_length=L_MAX)
            yield e["input_ids"].to(dev), e["attention_mask"].to(dev)

    # ---- experts: short MLP-only LoRA per domain (identical base, merged cleanly)
    from peft import LoraConfig, get_peft_model

    def mlp_states(model):
        return [{k: v.detach().cpu().clone() for k, v in l.mlp.state_dict().items()}
                for l in model.model.layers]

    experts = []
    for d in DOMAINS:
        m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dt).to(dev)
        pm = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, target_modules=[
            "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM"))
        opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=2e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=(dt == torch.float16))
        pm.train()
        step = 0
        while step < args.train_steps:
            for ids, am in batches(split[d]["train"], 4):
                with torch.autocast("cuda", dtype=dt):
                    lab = ids.masked_fill(am == 0, -100)
                    loss = pm(input_ids=ids, attention_mask=am, labels=lab).loss
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                step += 1
                if step >= args.train_steps:
                    break
        merged = pm.merge_and_unload()
        experts.append(mlp_states(merged))
        del pm, merged, m, opt
        torch.cuda.empty_cache()
    E = len(DOMAINS)

    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dt).to(dev).eval()
    layers = model.model.layers
    nL, H = len(layers), model.config.hidden_size
    template = [copy.deepcopy(l.mlp) for l in layers]
    def non_mlp_fp():
        return _model_fingerprint(model)

    class Ctrl:
        mode = "forced"
        k = 0
        labels = None
        mask = None
        collect = None
        probe = None
        probe_n = 512
        routers = None
        norm = "l2"
        weighting = "top1"
        temp = 0.1
        hits = None
        gen = torch.Generator(device=dev)

    ctrl = Ctrl()

    class DumeMLP(torch.nn.Module):
        def __init__(self, li, exps):
            super().__init__()
            self.li = li
            self.experts = torch.nn.ModuleList(exps)

        def forward(self, x):
            c = ctrl
            B, T, _ = x.shape
            if c.mode == "forced":
                if c.collect is not None:
                    xs = x[c.mask].float()
                    st = c.collect[self.li][c.k]
                    for m in ("none", "l2"):
                        xn = xs if m == "none" else xs / (xs.norm(dim=-1, keepdim=True) + 1e-12)
                        st["xx"][m] += xn.T @ xn
                        st["sx"][m] += xn.sum(0)
                    st["n"] += xs.shape[0]
                    if c.probe is not None and c.probe[self.li][c.k] is None:
                        c.probe[self.li][c.k] = xs[:c.probe_n].double().cpu().numpy()
                return self.experts[c.k](x)
            if c.mode == "oracle":
                w = F.one_hot(c.labels, E).to(x.dtype)[:, None, :].expand(B, T, E)
            elif c.mode == "random":
                r = torch.randint(0, E, (B, T), device=x.device, generator=c.gen)
                w = F.one_hot(r, E).to(x.dtype)
            else:  # ridge
                W, b = c.routers[self.li]
                xf = x.float()
                if c.norm != "none":
                    xf = xf / (xf.norm(dim=-1, keepdim=True) + 1e-12)
                    if c.norm == "rms":
                        xf = xf * (H ** 0.5)
                lg = xf @ W + b
                if c.hits is not None:
                    hit = (lg.argmax(-1) == c.labels[:, None])[c.mask].float().mean().item()
                    c.hits.append(hit)
                if c.weighting == "top1":
                    w = F.one_hot(lg.argmax(-1), E).to(x.dtype)
                else:
                    w = torch.softmax(lg / c.temp, -1).to(x.dtype)
            outs = torch.stack([e(x) for e in self.experts], -1)  # B,T,H,E
            return (outs * w[:, :, None, :]).sum(-1)

    def install_dense(state):
        for i, l in enumerate(layers):
            m = copy.deepcopy(template[i])
            m.load_state_dict({k: v for k, v in state[i].items()})
            l.mlp = m.to(dev, dt)

    def install_moe():
        for i, l in enumerate(layers):
            exps = []
            for e in range(E):
                m = copy.deepcopy(template[i])
                m.load_state_dict(experts[e][i])
                exps.append(m.to(dev, dt))
            l.mlp = DumeMLP(i, exps)

    @torch.no_grad()
    def evaluate(arm, which, router=None):
        res = {}
        torch.cuda.reset_peak_memory_stats()
        ttot, ntok = 0.0, 0
        for di, d in enumerate(DOMAINS):
            nll = cor = tk = 0
            seq_acc = []
            for ids, am in batches(split[d][which]):
                ctrl.mask = am.bool()
                ctrl.labels = torch.full((ids.shape[0],), di, device=dev)
                torch.cuda.synchronize()
                t1 = time.time()
                lg = model(input_ids=ids, attention_mask=am).logits[:, :-1].float()
                torch.cuda.synchronize()
                ttot += time.time() - t1
                tg, mk = ids[:, 1:], am[:, 1:].bool()
                ntok += int(mk.sum())
                lp = F.cross_entropy(lg.transpose(1, 2), tg, reduction="none")
                ok = (lg.argmax(-1) == tg)
                nll += float(lp[mk].sum())
                cor += int(ok[mk].sum())
                tk += int(mk.sum())
                seq_acc += ((ok & mk).sum(1).float() / mk.sum(1).clamp(min=1)).cpu().tolist()
            res[d] = {"loss": nll / tk, "ppl": float(np.exp(nll / tk)), "acc_pct": 100 * cor / tk,
                      "tokens": tk, "seq_acc": seq_acc}
        res["_meta"] = {"arm": arm, "split": which, "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
                        "latency_ms_per_tok": 1000 * ttot / max(ntok, 1)}
        return res

    def mean_acc(r):
        return float(np.mean([r[d]["acc_pct"] for d in DOMAINS]))

    receipt = {"schema": "moe_dume_upcycle_unlearn_1.v1", "dry_run": False, "base": sel,
               "dtype": str(dt), "domains": list(DOMAINS), "split_sizes": sizes,
               "max_len": L_MAX, "seed": args.seed, "disjoint_overlap_total": overlap_total,
               "split_overlap_pairs": overlap,
               "accuracy_definition": "held-out next-token top-1 accuracy (%) + NLL; proxy, not task EM",
               "expert_construction": f"MLP-only LoRA r=16, {args.train_steps} steps bs4 per domain, merged; "
                                      "shared non-MLP weights identical => dense expert == oracle-on-own-domain",
               "latency_note": "batched teacher-forced forward ms/token; MoE impl computes all experts densely"}
    arms = {}

    # (b) weight averaging
    avg = [{k: torch.stack([experts[e][i][k].float() for e in range(E)]).mean(0).to(dt)
            for k in experts[0][i]} for i in range(nL)]
    install_dense(avg)
    arms["b_weight_avg"] = evaluate("wavg", "test")

    install_moe()
    # (a) dense experts: cross-domain matrix; own-domain = diagonal
    ctrl.mode = "forced"
    mat = {}
    for k in range(E):
        ctrl.k = k
        r = evaluate(f"expert_{DOMAINS[k]}", "test")
        mat[DOMAINS[k]] = {d: r[d]["acc_pct"] for d in DOMAINS}
        if k == 0:
            arms["a_dense_experts"] = {}
        arms["a_dense_experts"][DOMAINS[k]] = {"own": r[DOMAINS[k]], "meta": r["_meta"]}
    receipt["expert_cross_domain_acc_pct"] = mat
    # (c) random, (d) oracle
    ctrl.gen.manual_seed(args.seed)
    ctrl.mode = "random"
    arms["c_random"] = evaluate("random", "test")
    ctrl.mode = "oracle"
    arms["d_oracle"] = evaluate("oracle", "test")

    # ---- calibration (forced domain paths), stats per layer/domain
    def collect(which="calib"):
        def new():
            return {"xx": {m: torch.zeros(H, H, device=dev) for m in ("none", "l2")},
                    "sx": {m: torch.zeros(H, device=dev) for m in ("none", "l2")}, "n": 0}
        ctrl.collect = [[new() for _ in range(E)] for _ in range(nL)]
        ctrl.probe = [[None] * E for _ in range(nL)]
        ctrl.mode = "forced"
        with torch.no_grad():
            for k, d in enumerate(DOMAINS):
                ctrl.k = k
                for ids, am in batches(split[d][which]):
                    ctrl.mask = am.bool()
                    model(input_ids=ids, attention_mask=am)
        st = [[DomainStats.from_arrays(
            c["xx"]["none"].double().cpu().numpy(), c["sx"]["none"].double().cpu().numpy(),
            c["xx"]["l2"].double().cpu().numpy(), c["sx"]["l2"].double().cpu().numpy(), c["n"])
            for c in row] for row in ctrl.collect]
        pr = ctrl.probe
        ctrl.collect = ctrl.probe = None
        return st, pr

    tcal = time.time()
    stats, probe = collect()
    fp = non_mlp_fp()
    cache = StatsCache(fp, stats)
    receipt["calibration_seconds"] = time.time() - tcal
    receipt["non_mlp_fingerprint"] = fp

    def set_routers(stats_, norm, lam, bias=False, col_norm=True):
        rs = []
        for li in range(nL):
            W, b = fit_router(stats_[li], norm, lam, bias, col_norm)
            rs.append((torch.tensor(W, dtype=torch.float32, device=dev),
                       torch.tensor(b, dtype=torch.float32, device=dev)))
        ctrl.routers, ctrl.norm = rs, norm
        ctrl.mode = "ridge"

    def run_ridge(which, norm, lam, wt, **kw):
        set_routers(stats, norm, lam, **kw)
        ctrl.weighting = wt
        ctrl.hits = []
        r = evaluate("ridge", which)
        r["_meta"].update({"norm": norm, "lam_rel": lam, "weighting": wt, **kw,
                           "route_token_acc_pct": 100 * float(np.mean(ctrl.hits)) if ctrl.hits else None})
        ctrl.hits = None
        return r

    # (e) grid on VAL only, headline on TEST
    grid = []
    for norm, lam, wt in itertools.product(NORMS, LAMBDAS_REL, ("top1", "softmax")):
        r = run_ridge("val", norm, lam, wt)
        grid.append({"norm": norm, "lam_rel": lam, "weighting": wt, "val_mean_acc_pct": mean_acc(r),
                     "val_mean_loss": float(np.mean([r[d]["loss"] for d in DOMAINS])),
                     "route_token_acc_pct": r["_meta"]["route_token_acc_pct"]})
    receipt["router_normalization_table_val"] = grid
    best = max((g for g in grid if g["weighting"] == "top1"), key=lambda g: g["val_mean_acc_pct"])
    test_rows = []
    for norm in NORMS:
        bl = max((g for g in grid if g["norm"] == norm and g["weighting"] == "top1"),
                 key=lambda g: g["val_mean_acc_pct"])["lam_rel"]
        for wt in ("top1", "softmax"):
            r = run_ridge("test", norm, bl, wt)
            test_rows.append({"norm": norm, "lam_rel": bl, "weighting": wt,
                              "test_mean_acc_pct": mean_acc(r), "per_domain": {d: {k: r[d][k] for k in ("acc_pct", "loss", "ppl")} for d in DOMAINS},
                              **{k: r["_meta"][k] for k in ("peak_vram_gb", "latency_ms_per_tok", "route_token_acc_pct")}})
    receipt["router_normalization_table_test"] = test_rows
    extra = {}
    for tag, kw in (("bias_on", {"bias": True}), ("col_norm_off", {"col_norm": False})):
        r = run_ridge("test", best["norm"], best["lam_rel"], "top1", **kw)
        extra[tag] = {"test_mean_acc_pct": mean_acc(r)}
    receipt["bias_and_colnorm_audit"] = extra
    head = run_ridge("test", best["norm"], best["lam_rel"], "top1")
    arms["e_dume_ridge_top1"] = head
    receipt["selected_on_val"] = best

    # ---- headline stats
    wav, dume = arms["b_weight_avg"], head
    diff = np.concatenate([np.array(dume[d]["seq_acc"]) - np.array(wav[d]["seq_acc"]) for d in DOMAINS]) * 100
    lo, hi = bootstrap_ci(diff)
    loss_pp = {d: arms["a_dense_experts"][d]["own"]["acc_pct"] - dume[d]["acc_pct"] for d in DOMAINS}
    receipt["headline"] = {
        "mean_acc_pct": {k: mean_acc(v) if k != "a_dense_experts" else
                         float(np.mean([v[d]["own"]["acc_pct"] for d in DOMAINS])) for k, v in arms.items()},
        "dume_minus_wavg_pp": float(diff.mean()), "dume_minus_wavg_ci95_low": lo,
        "dume_minus_wavg_ci95_high": hi, "loss_vs_expert_pp": loss_pp}
    receipt["arms"] = {k: ({d: {kk: vv for kk, vv in v[d].items() if kk != "seq_acc"} for d in v if d != "_meta"} | {"meta": v["_meta"]}
                           if k != "a_dense_experts" else {d: {"own": {kk: vv for kk, vv in v[d]["own"].items() if kk != "seq_acc"}, "meta": v[d]["meta"]} for d in v})
                       for k, v in arms.items()}

    # ---- add/remove audit on real stats (layer-wise worst case) + order control
    ar_all = []
    for li in range(nL):
        for k in range(E):
            ar_all.append((li, k, add_remove_audit(stats[li], k, best["norm"], best["lam_rel"], np.vstack([p for p in probe[li] if p is not None]))))
    worst = {tag: {m: (max if m != "routing_argmax_agreement_pct" else min)(a[tag][m] for _, _, a in ar_all)
                   for m in ar_all[0][2][tag]} for tag in ("fp64", "fp32")}
    receipt["add_remove"] = worst
    receipt["add_remove"]["note"] = "worst over all layers x removed-expert; probe = calibration tokens"
    receipt["order_control"] = {"max_rel_frobenius_diff_fp32": max(order_control(stats[li], best["norm"])["max_rel_frobenius_diff"] for li in range(nL))}

    # ---- feature-shift invalidation audit: perturb q/k projections (non-MLP)
    saved = {}
    g = torch.Generator(device=dev).manual_seed(args.seed + 1)
    for i, l in enumerate(layers):
        for nm in ("q_proj", "k_proj"):
            w = getattr(l.self_attn, nm).weight
            saved[(i, nm)] = w.detach().clone()
            w.data += (torch.randn(w.shape, device=dev, generator=g) * w.float().std() * args.shift_rel).to(dt)
    fp2 = non_mlp_fp()
    _, invalidated = cache_get(cache, fp2)
    stale = run_ridge("test", best["norm"], best["lam_rel"], "top1")  # stale routers
    stats_new, _ = collect()
    stats_bak, stats = stats, stats_new
    fresh = run_ridge("test", best["norm"], best["lam_rel"], "top1")
    stats = stats_bak
    ctrl.mode = "oracle"
    orc = evaluate("oracle_shifted", "test")
    for (i, nm), w0 in saved.items():
        getattr(layers[i].self_attn, nm).weight.data.copy_(w0)
    one_ulp_fp = _ulp_probe(model, layers, dt)
    receipt["cache_invalidation"] = {
        "detected": bool(invalidated), "fingerprint_before": fp[:16], "fingerprint_after": fp2[:16],
        "perturbation": f"q_proj,k_proj all layers, gaussian rel_std={args.shift_rel}",
        "single_element_perturbation_detected": one_ulp_fp,
        "acc_pct_unshifted_ridge": mean_acc(head), "acc_pct_stale_cache": mean_acc(stale),
        "acc_pct_recalibrated": mean_acc(fresh), "acc_pct_oracle_shifted": mean_acc(orc),
        "stale_degradation_pp_vs_recalibrated": mean_acc(fresh) - mean_acc(stale)}

    receipt["peak_vram_gb_overall"] = torch.cuda.max_memory_allocated() / 2**30
    receipt["gpu"] = torch.cuda.get_device_name(0)
    receipt["wall_seconds"] = time.time() - t0
    receipt["verdict"] = verdict(receipt)
    return receipt


def _model_fingerprint(model) -> str:  # pragma: no cover - GPU
    import torch
    items = []
    for n, p in model.named_parameters():
        if ".mlp." in n:
            continue
        items.append((n, p.detach().contiguous().view(torch.uint8).cpu().numpy()))
    return fingerprint_arrays(items)


def _ulp_probe(model, layers, dt) -> bool:  # pragma: no cover - GPU
    import torch
    before = _model_fingerprint(model)
    w = layers[0].self_attn.q_proj.weight
    old = w.data[0, 0].clone()
    w.data[0, 0] = torch.nextafter(old.float(), torch.tensor(1e9, device=old.device)).to(dt)
    changed = _model_fingerprint(model) != before
    w.data[0, 0] = old
    return bool(changed)


# -------------------------------------------------------------------------------- CLI
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="synthetic CPU run, no network/GPU")
    p.add_argument("--check-hf", action="store_true", help="token-free HF availability probe and exit")
    p.add_argument("--model", default=None, help="preferred open base (default: first open of candidates)")
    p.add_argument("--out", default=OUT_DEFAULT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--n-calib", type=int, default=256)
    p.add_argument("--n-val", type=int, default=64)
    p.add_argument("--n-test", type=int, default=128)
    p.add_argument("--train-steps", type=int, default=200)
    p.add_argument("--shift-rel", type=float, default=0.05)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.check_hf:
        print(json.dumps([check_hf_open(r) for r in ([a.model] if a.model else CANDIDATE_BASES)], indent=1))
        return 0
    if a.dry_run:
        rec = dry_run(a.out, a.seed)
        print(json.dumps({"out": a.out, "verdict": rec["verdict"]}))
        return 0
    rec = run_gpu(a)
    _write(a.out, rec)
    print(json.dumps({"out": a.out, "verdict": rec["verdict"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
