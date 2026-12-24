#!/usr/bin/env python3
"""Batch 1A Colab runner: MoER capture, BF16 reference _logits_ file, ROUTE-MOER-SHADOW-1 eval."""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import os
import struct
import sys
import tempfile
import time
import zlib
from contextlib import contextmanager
from pathlib import Path

SCREEN_ID = "ROUTE-MOER-SHADOW-1"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
DEVICE = "cuda:0"
N_LAYERS = 40
N_EXPERTS = 256
CLASSES = ("worker_fast", "frontdoor", "coder_escalation", "architect_general")
GO_PP = 2.0
N_CONTROLS = 20
TFIDF_REF_AUROC = 0.672
HASH_DIM = 1 << 14
ALLOWED_DTYPES = {"torch.bfloat16", "torch.float16", "torch.float32"}
P1, P2, P3 = "phase1_moer_capture", "phase2_bf16_ref_logits", "phase3_moer_eval"


class BatchError(RuntimeError):
    """Run could not complete."""


class WallClock:
    def __init__(self, max_hours, clock=time.monotonic):
        self.limit = max_hours * 3600
        if not math.isfinite(self.limit) or self.limit <= 0:
            raise BatchError("--max-wall-hours must be finite and positive")
        self.clock = clock
        self.start = clock()

    def elapsed(self):
        return self.clock() - self.start

    def check(self, where):
        if self.limit - self.elapsed() <= 0:
            raise BatchError(f"wall-clock budget exhausted at {where}")


@contextmanager
def atomic_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        tmp = Path(handle.name)
        try:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_file(path) as handle:
        handle.write((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def write_npz(path, **arrays):
    import numpy as np

    for name, array in arrays.items():
        array = np.asarray(array)
        if array.dtype.kind in "fc" and not np.isfinite(array).all():
            raise BatchError(f"{path.name}: nonfinite {name}")
    with atomic_file(path) as handle:
        np.savez(handle, **arrays)


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows or any(not isinstance(r, dict) for r in rows):
        raise BatchError(f"{path}: expected nonempty JSONL objects")
    return rows


def run_phase(ctx, name, fn):
    path = ctx["out"] / f"{name}.json"
    try:
        previous = json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        previous = None
    if isinstance(previous, dict) and previous.get("status") == "done":
        return previous, True
    ctx["clock"].check(name)
    start = ctx["clock"].elapsed()
    result = fn(ctx)
    ctx["clock"].check(name)
    record = {**result, "phase": name, "status": "done", "seconds": ctx["clock"].elapsed() - start}
    write_json(path, record)
    return record, False


# ---------------------------------------------------------------- data parsing
def load_dm(path):
    """Unique pre_routing prompts with 4-class label = metadata.oracle_role."""
    seen, out = set(), []
    for row in read_jsonl(path):
        if row.get("edge") != "pre_routing":
            continue
        text = row["features"]["request"]
        label = row["metadata"]["oracle_role"]
        if label not in CLASSES:
            raise BatchError(f"unknown routing label {label!r}")
        if text in seen:
            continue
        seen.add(text)
        out.append({"prompt": text, "label": label, "task_id": row.get("task_id")})
    return out


def load_pregen(path):
    rows = read_jsonl(path)
    for r in rows:
        if r.get("y") not in (0, 1):
            raise BatchError("pregen y must be 0/1")
    return rows


# ---------------------------------------------------------------- MoER math
def hellinger_span_mean(gate_logits_per_layer):
    """list of 40 tensors [T,256] -> numpy [10240]: sqrt(mean_t softmax) per layer, concatenated."""
    import torch

    parts = []
    for g in gate_logits_per_layer:
        p = torch.softmax(g.float().reshape(-1, g.shape[-1]), dim=-1).mean(dim=0)
        parts.append(torch.sqrt(p.clamp_min(1e-12)))
    return torch.cat(parts).cpu().numpy().astype("float32")


# ---------------------------------------------------------------- _logits_ format
def nv_for(n_vocab):
    return 2 * ((n_vocab + 1) // 2) + 4


def quantize_row(logits, n_vocab):
    """Mirror perplexity.cpp log_softmax(): returns uint16[nv] (scale/min_log_prob float32 header + q values)."""
    import numpy as np

    x = np.asarray(logits, dtype=np.float32)[:n_vocab]
    max_l = x.max()
    min_l = np.float32(max(x.min(), max_l - np.float32(16)))
    sum_exp = np.exp(x - max_l).astype(np.float32).astype(np.float64).sum()
    lse = np.float32(math.log(sum_exp))
    min_lp = np.float32(min_l - max_l - lse)
    scale = np.float32((max_l - min_l) / np.float32(65535.0))
    row = np.zeros(nv_for(n_vocab), dtype=np.uint16)
    row[:4] = np.frombuffer(struct.pack("<ff", float(scale), float(min_lp)), dtype=np.uint16)
    if scale != 0:
        inv = np.float32(1) / scale
        q = np.rint(inv * (x - min_l)).astype(np.int64)
        row[4:4 + n_vocab] = np.where(x > min_l, q, 0).astype(np.uint16)
    return row


def logits_header(n_ctx, n_vocab, n_chunk, tokens):
    if len(tokens) < n_chunk * n_ctx:
        raise BatchError("not enough tokens for n_chunk*n_ctx")
    return (b"_logits_" + struct.pack("<iii", n_ctx, n_vocab, n_chunk)
            + struct.pack(f"<{n_chunk * n_ctx}i", *tokens[:n_chunk * n_ctx]))


def scored_range(n_ctx):
    """logit positions first..n_ctx-2 (n_ctx-1-first rows), first=n_ctx//2."""
    first = n_ctx // 2
    return first, n_ctx - 1


# ---------------------------------------------------------------- model utilities
def _trainer(ctx):
    if "trainer" not in ctx:
        root = Path(ctx["args"].eir_dir).resolve()
        for sub in ("scripts/colab_prep", "scripts/speculative/dflash2_ft", "scripts/speculative", "scripts"):
            sys.path.insert(0, str(root / sub))
        import df2_colab_trainer

        ctx["trainer"] = df2_colab_trainer
    return ctx["trainer"]


def _free():
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def assert_zero_quantized(model):
    bad = []
    n = 0
    for name, p in model.named_parameters():
        n += 1
        if str(p.dtype) not in ALLOWED_DTYPES:
            bad.append((name, str(p.dtype)))
    if hasattr(model, "hf_quantizer") and model.hf_quantizer is not None:
        bad.append(("hf_quantizer", "present"))
    if getattr(getattr(model, "config", None), "quantization_config", None):
        bad.append(("quantization_config", "present"))
    if n == 0 or bad:
        raise BatchError(f"quantized/empty model rejected: {bad[:5]} n_params={n}")
    return n


def render_prompt(tok, prompt):
    messages = [{"role": "user", "content": prompt}]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _load(ctx):
    if ctx.get("model") is None:
        ctx["clock"].check("load model")
        a = ctx["args"]
        trainer = _trainer(ctx)
        try:
            model, tok = trainer.load_target_model(a.model, DEVICE, revision=a.revision)
        except TypeError as exc:
            if "revision" not in str(exc):
                raise
            os.environ["HF_HUB_REVISION"] = a.revision  # fallback: loader lacks revision kwarg
            model, tok = trainer.load_target_model(a.model, DEVICE)
        ctx["n_params"] = assert_zero_quantized(model)
        ctx["model"], ctx["tok"] = model, tok
    return ctx["model"], ctx["tok"]


def _gates(model):
    layers = None
    for path in ("model.layers", "model.language_model.layers", "language_model.model.layers", "layers"):
        cur = model
        for attr in path.split("."):
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None:
            layers = cur
            break
    if layers is None or len(layers) != N_LAYERS:
        raise BatchError(f"expected {N_LAYERS} layers, got {None if layers is None else len(layers)}")
    return [layers[i].mlp.gate for i in range(N_LAYERS)]


class RouterCapture:
    def __init__(self, gates):
        self.gates, self.buf, self.handles, self.fired_ms = gates, {}, [], 0.0
        for i, g in enumerate(gates):
            self.handles.append(g.register_forward_hook(self._hook(i)))

    def _hook(self, i):
        def hook(_m, _inp, out):
            import torch

            t0 = time.perf_counter()
            t = out if torch.is_tensor(out) else next(o for o in out if torch.is_tensor(o))
            if t.shape[-1] != N_EXPERTS:
                raise BatchError(f"layer {i} gate width {t.shape[-1]} != {N_EXPERTS}")
            self.buf[i] = t.detach().float().reshape(-1, N_EXPERTS)
            if t.is_cuda:
                torch.cuda.synchronize()
            self.fired_ms += (time.perf_counter() - t0) * 1000
        return hook

    def reset(self):
        self.buf, self.fired_ms = {}, 0.0

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def _extract_set(ctx, cap, prompts):
    import numpy as np
    import torch

    model, tok = ctx["model"], ctx["tok"]
    vecs = np.zeros((len(prompts), N_LAYERS * N_EXPERTS), dtype=np.float32)
    valid = np.zeros(len(prompts), dtype=bool)
    ms = []
    for i, text in enumerate(prompts):
        ctx["clock"].check("moer extract")
        ids = tok(render_prompt(tok, text), return_tensors="pt", truncation=True,
                  max_length=ctx["args"].max_len, add_special_tokens=False)["input_ids"].to(DEVICE)
        if ids.shape[-1] == 0:
            continue
        cap.reset()
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
        if len(cap.buf) != N_LAYERS:
            raise BatchError(f"{len(cap.buf)} router hooks fired, expected {N_LAYERS}")
        t0 = time.perf_counter()
        vec = hellinger_span_mean([cap.buf[j] for j in range(N_LAYERS)])
        ms.append(cap.fired_ms + (time.perf_counter() - t0) * 1000)
        if np.isfinite(vec).all():
            vecs[i], valid[i] = vec, True
        if (i + 1) % 100 == 0 or i + 1 == len(prompts):
            print(f"[moer] {i + 1}/{len(prompts)} prompts (med_ms={float(np.median(ms)):.2f})", flush=True)
    return vecs, valid, ms


def phase1_moer_capture(ctx):
    import numpy as np

    a = ctx["args"]
    model, _tok = _load(ctx)
    train, val = load_dm(a.dm_train), load_dm(a.dm_val)
    pre = load_pregen(a.pregen)
    cap = RouterCapture(_gates(model))
    try:
        dm_prompts = [r["prompt"] for r in train + val]
        vecs, valid, ms1 = _extract_set(ctx, cap, dm_prompts)
        n_tr = len(train)
        write_npz(ctx["out"] / "moer_dm.npz", X=vecs, valid=valid,
                  y=np.array([CLASSES.index(r["label"]) for r in train + val]),
                  is_val=np.array([False] * n_tr + [True] * len(val)),
                  prompts=np.array(dm_prompts, dtype=object).astype(str))
        pv, pvalid, ms2 = _extract_set(ctx, cap, [r["prompt"] for r in pre])
        write_npz(ctx["out"] / "moer_pregen.npz", X=pv, valid=pvalid,
                  y=np.array([r["y"] for r in pre]), kl=np.array([r["kl"] for r in pre], dtype=float),
                  eg2=np.array([r["eg2"] for r in pre], dtype=float))
    finally:
        cap.remove()
    ms = ms1 + ms2
    return {"n_dm": len(dm_prompts), "n_pregen": len(pre), "n_params": ctx["n_params"],
            "zero_quantized_tensors_verified": True, "hooks_per_forward": N_LAYERS,
            "extract_ms_median": float(np.median(ms)), "extract_ms_p95": float(np.percentile(ms, 95)),
            "n_invalid": int((~valid).sum() + (~pvalid).sum())}


def phase2_bf16_ref_logits(ctx):
    import torch

    a = ctx["args"]
    model, _tok = _load(ctx)
    spec = json.loads(Path(a.kld_tokens).read_text())
    n_ctx, n_chunk, n_vocab, tokens = spec["n_ctx"], spec["n_chunk"], spec["n_vocab"], spec["tokens"]
    first, last = scored_range(n_ctx)
    path = ctx["out"] / "qwen4_bf16_ref.logits"
    sha = hashlib.sha256()
    with atomic_file(path) as handle:
        head = logits_header(n_ctx, n_vocab, n_chunk, tokens)
        handle.write(head)
        sha.update(head)
        for c in range(n_chunk):
            ctx["clock"].check("ref logits")
            ids = torch.tensor([tokens[c * n_ctx:(c + 1) * n_ctx]], device=DEVICE)
            with torch.no_grad():
                out = model(input_ids=ids, use_cache=False).logits[0, first:last, :n_vocab].float().cpu().numpy()
            if out.shape != (last - first, n_vocab):
                raise BatchError(f"logits shape {out.shape} vs vocab {n_vocab}")
            for row in out:
                b = quantize_row(row, n_vocab).tobytes()
                handle.write(b)
                sha.update(b)
            if (c + 1) % 8 == 0 or c + 1 == n_chunk:
                print(f"[bf16_ref_logits] chunk {c + 1}/{n_chunk}", flush=True)
    meta = {
        "model": a.model,
        "revision": a.revision,
        "output_weight_dtype": "bfloat16",
        "quantized_tensor_count": 0,
        "prompt_sha256": spec.get("corpus_sha256"),
        "logits_sha256": sha.hexdigest(),
        "n_ctx": n_ctx,
        "n_chunk": n_chunk,
        "n_vocab": n_vocab,
        "held_out": bool(spec.get("held_out", True)),
    }
    write_json(path.with_suffix(".meta.json"), meta)
    return {"bf16_ref_logits_sha256": sha.hexdigest(), "n_ctx": n_ctx, "n_chunk": n_chunk, "n_vocab": n_vocab,
            "rows_per_chunk": last - first, "corpus_sha256": spec.get("corpus_sha256"),
            "held_out": spec.get("held_out"), "bytes": path.stat().st_size}


# ---------------------------------------------------------------- phase 3 (numpy only)
def tfidf_matrix(texts, idf=None, dim=HASH_DIM):
    import re

    import numpy as np

    X = np.zeros((len(texts), dim), dtype=np.float32)
    for r, t in enumerate(texts):
        w = re.findall(r"\w+", t.lower())
        for g in w + [f"{a} {b}" for a, b in itertools.pairwise(w)]:
            X[r, zlib.crc32(g.encode()) % dim] += 1.0
    X = np.log1p(X)
    if idf is None:
        df = (X > 0).sum(0)
        idf = (np.log((1 + len(texts)) / (1 + df)) + 1).astype(np.float32)
    X = X * idf
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-9), idf


def block(X, mu=None, sd=None):
    import numpy as np

    if mu is None:
        mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    return Z / np.sqrt(Z.shape[1]), mu, sd  # unit-ish row norm


def ridge_fit_predict(Xtr, Ytr, Xte, lam=0.1):
    """Dual-form linear ridge; Ytr is [n,k] (one-hot or +-1)."""
    import numpy as np

    K = Xtr @ Xtr.T
    alpha = np.linalg.solve(K + lam * np.eye(len(K), dtype=K.dtype), Ytr - Ytr.mean(0)) 
    return Xte @ Xtr.T @ alpha + Ytr.mean(0)


def auroc(y, s):
    import numpy as np

    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    pos, neg = (y == 1).sum(), (y == 0).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def macro_f1(y, p, k):
    import numpy as np

    f = []
    for c in range(k):
        tp = ((p == c) & (y == c)).sum()
        d = (p == c).sum() + (y == c).sum()
        f.append(2 * tp / d if d else 0.0)
    return float(np.mean(f))


def _dm_feats(texts_tr, texts_te, M_tr, M_te, w_moer=1.0):
    T_tr, idf = tfidf_matrix(texts_tr)
    T_te, _ = tfidf_matrix(texts_te, idf)
    B_tr, mu, sd = block(M_tr)
    B_te, _, _ = block(M_te, mu, sd)
    return T_tr, T_te, B_tr * w_moer, B_te * w_moer


def eval_dm(prompts, y, is_val, valid, M, seed=0, n_controls=N_CONTROLS, lam=0.1):
    import numpy as np

    rng = np.random.default_rng(seed)
    tr = (~is_val) & valid
    te = is_val & valid
    k = len(CLASSES)
    texts = np.array(prompts)
    T_tr, T_te, B_tr, B_te = _dm_feats(texts[tr], texts[te], M[tr], M[te])
    ytr, yte = y[tr], y[te]
    Y = np.eye(k, dtype=np.float32)[ytr]

    def fit(a, b, Yt):
        return ridge_fit_predict(a, Yt, b, lam).argmax(1)

    def score(p):
        return float((p == yte).mean()), macro_f1(yte, p, k)

    res = {}
    res["majority"] = (float((yte == np.bincount(ytr, minlength=k).argmax()).mean()), None)
    res["tfidf"] = score(fit(T_tr, T_te, Y))
    res["moer"] = score(fit(B_tr, B_te, Y))
    S_tr, S_te = np.hstack([T_tr, B_tr]), np.hstack([T_te, B_te])
    res["stacked"] = score(fit(S_tr, S_te, Y))
    shuf, noise = [], []
    for _ in range(n_controls):
        Ys = np.eye(k, dtype=np.float32)[rng.permutation(ytr)]
        shuf.append(float((fit(S_tr, S_te, Ys) == yte).mean()))
        nz_tr = rng.standard_normal(B_tr.shape).astype(np.float32)
        nz_te = rng.standard_normal(B_te.shape).astype(np.float32)
        nz_tr *= np.linalg.norm(B_tr, axis=1, keepdims=True) / np.linalg.norm(nz_tr, axis=1, keepdims=True)
        nz_te *= np.linalg.norm(B_te, axis=1, keepdims=True) / np.linalg.norm(nz_te, axis=1, keepdims=True)
        noise.append(float((fit(np.hstack([T_tr, nz_tr]), np.hstack([T_te, nz_te]), Y) == yte).mean()))
    base = max(res["tfidf"][0], res["majority"][0])
    return {
        "n_train": int(tr.sum()), "n_val": int(te.sum()),
        "abstention_denominator": {"valid": int(valid.sum()), "total": len(valid),
                                   "invalid": int((~valid).sum())},
        "accuracy": {k_: v[0] for k_, v in res.items()}, "macro_f1": {k_: v[1] for k_, v in res.items()},
        "incumbent_accuracy": base,
        "accuracy_lift_pp": 100.0 * (res["stacked"][0] - base),
        "shuffled_label_acc_mean": float(np.mean(shuf)), "shuffled_label_acc_max": float(np.max(shuf)),
        "noise_stacked_acc_mean": float(np.mean(noise)), "noise_stacked_acc_max": float(np.max(noise)),
        "noise_lift_pp": 100.0 * (float(np.mean(noise)) - base),
        "shuffled_lift_pp": 100.0 * (float(np.mean(shuf)) - base),
        "controls_clean": bool(res["stacked"][0] > np.max(shuf)
                               and res["stacked"][0] - np.max(noise) >= GO_PP / 100),
    }


def eval_pregen(prompts, y, kl, eg2, valid, M, seed=0, n_controls=N_CONTROLS, lam=0.1, folds=5):
    import numpy as np

    rng = np.random.default_rng(seed)
    idx = np.where(valid)[0]
    fold = rng.permutation(len(idx)) % folds
    texts = np.array(prompts)
    oof = {k: np.zeros(len(idx)) for k in ("tfidf", "moer", "stacked")}
    shuf_auc = []
    np.where(y[idx] == 1, 1.0, -1.0).astype(np.float32)[:, None]
    shuf_oof = [np.zeros(len(idx)) for _ in range(n_controls)]
    for f in range(folds):
        tr, te = idx[fold != f], idx[fold == f]
        T_tr, T_te, B_tr, B_te = _dm_feats(texts[tr], texts[te], M[tr], M[te])
        Yt = np.where(y[tr] == 1, 1.0, -1.0).astype(np.float32)[:, None]
        S_tr, S_te = np.hstack([T_tr, B_tr]), np.hstack([T_te, B_te])
        pos = np.where(fold == f)[0]
        oof["tfidf"][pos] = ridge_fit_predict(T_tr, Yt, T_te, lam)[:, 0]
        oof["moer"][pos] = ridge_fit_predict(B_tr, Yt, B_te, lam)[:, 0]
        oof["stacked"][pos] = ridge_fit_predict(S_tr, Yt, S_te, lam)[:, 0]
        for c in range(n_controls):
            perm = Yt[rng.permutation(len(Yt))]
            shuf_oof[c][pos] = ridge_fit_predict(S_tr, perm, S_te, lam)[:, 0]
    yv = y[idx]
    for c in range(n_controls):
        shuf_auc.append(auroc(yv, shuf_oof[c]))
    auc = {k: auroc(yv, v) for k, v in oof.items()}
    auc["kl"], auc["eg2"] = auroc(yv, kl[idx]), auroc(yv, eg2[idx])
    acc = {k: float(((v > 0).astype(int) == yv).mean()) for k, v in oof.items()}
    return {"n": len(idx), "n_invalid": int((~valid).sum()), "auroc": auc, "accuracy": acc,
            "tfidf_reference_auroc": TFIDF_REF_AUROC,
            "stacked_auroc_lift": auc["stacked"] - auc["tfidf"],
            "shuffled_auroc_mean": float(np.mean(shuf_auc)), "shuffled_auroc_max": float(np.max(shuf_auc)),
            "accuracy_lift_pp": 100.0 * (acc["stacked"] - acc["tfidf"])}


def decide(dm, pregen=None):
    """Fail closed: GO only if the dm lift >= +2.0 pp AND negative controls are clean."""
    lift = dm["accuracy_lift_pp"]
    if not math.isfinite(lift) or not dm.get("controls_clean", False) or lift < GO_PP:
        return "DROP"
    return "GO"


def phase3_moer_eval(ctx):
    import numpy as np

    out = ctx["out"]
    d = np.load(out / "moer_dm.npz", allow_pickle=False)
    dm = eval_dm(list(d["prompts"]), d["y"], d["is_val"], d["valid"], d["X"])
    p = np.load(out / "moer_pregen.npz", allow_pickle=False)
    pre_rows = load_pregen(ctx["args"].pregen)
    pg = eval_pregen([r["prompt"] for r in pre_rows], p["y"], p["kl"], p["eg2"], p["valid"], p["X"])
    p1 = json.loads((out / f"{P1}.json").read_text())
    p2 = json.loads((out / f"{P2}.json").read_text())
    receipt = {
        "id": SCREEN_ID, "verdict": decide(dm, pg), "go_threshold_pp": GO_PP,
        "accuracy_lift_pp": dm["accuracy_lift_pp"], "abstention_denominator": dm["abstention_denominator"],
        "extract_ms_median": p1["extract_ms_median"], "extract_ms_p95": p1["extract_ms_p95"],
        "bf16_ref_logits_sha256": p2["bf16_ref_logits_sha256"], "zero_quantized_tensors_verified": True,
        "dm_counterfactual_v2": dm, "pregen_escalation": pg,
    }
    write_json(out / "moer_receipt.json", receipt)
    return {k: receipt[k] for k in ("verdict", "accuracy_lift_pp")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default="/content/batch1a_out")
    ap.add_argument("--dm-train", type=Path, default="/content/dm_train.jsonl")
    ap.add_argument("--dm-val", type=Path, default="/content/dm_val.jsonl")
    ap.add_argument("--pregen", type=Path, default="/content/pregen_corpus.jsonl")
    ap.add_argument("--kld-tokens", type=Path, default="/content/kld_tokens.json")
    ap.add_argument("--eir-dir", type=Path, default="/content/epyc-inference-research")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--max-wall-hours", type=float, default=2.0)
    ap.add_argument("--max-len", type=int, default=1024)
    args = ap.parse_args(argv)
    if args.max_len <= 0:
        ap.error("--max-len must be positive")
    clock = WallClock(args.max_wall_hours)
    ctx = {"args": args, "out": args.out, "clock": clock}
    phases, receipt = {}, {"id": SCREEN_ID, "status": "ok", "verdict": "PILOT_INCOMPLETE"}
    try:
        for name, fn in ((P1, phase1_moer_capture), (P2, phase2_bf16_ref_logits)):
            rec, skipped = run_phase(ctx, name, fn)
            phases[name] = {"seconds": rec["seconds"], "resumed": skipped}
        if ctx.pop("model", None) is not None:
            ctx.pop("tok", None)
            _free()
        rec, skipped = run_phase(ctx, P3, phase3_moer_eval)
        phases[P3] = {"seconds": rec["seconds"], "resumed": skipped}
        receipt.update(json.loads((args.out / "moer_receipt.json").read_text()))
    except Exception as exc:  # noqa: BLE001
        receipt.update(status="aborted", error=f"{type(exc).__name__}: {exc}")
    finally:
        if ctx.pop("model", None) is not None:
            ctx.pop("tok", None)
            _free()
    receipt.update(model=args.model, revision=args.revision, phases=phases, wall_seconds=clock.elapsed())
    write_json(args.out / "pilot_receipt.json", receipt)
    print(json.dumps({k: receipt.get(k) for k in ("status", "verdict", "wall_seconds")}), flush=True)
    if receipt["status"] != "ok":
        print(receipt["error"], file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
