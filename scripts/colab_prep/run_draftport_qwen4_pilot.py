#!/usr/bin/env python3
"""COLAB-DRAFTPORT-QWEN4-PILOT-1 runner: autonomous, checkpointed Colab Blackwell-G4 DraftPort pilot.

Frozen donor Qwen/Qwen3-4B + RedHatAI/Qwen3-4B-speculator.dflash2  ->  frozen target Qwen/Qwen4-35B-A3B.
Only the context projection `fc` is refit (4 arms: draftport_affine / draftport_bias_free / shuffled_pair /
random_proj). Hard cap: --max-wall-hours <= 2.0 G4-h (<= 30 CU); default 1.75.

Import is stdlib-only (numpy/torch/transformers are lazy) so the pure helpers are unit-testable without a GPU.
Usage (Colab):  python run_draftport_qwen4_pilot.py --out /content/draftport_out --prompts draftport_prompts.json
Phases (each atomically checkpointed, skipped on resume): phase0_regen -> phase1_capture -> phase2_ridge -> phase3_eval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

DONOR_DRAFTER = "RedHatAI/Qwen3-4B-speculator.dflash2"
DONOR_VERIFIER = "Qwen/Qwen3-4B"
TARGET = "Qwen/Qwen4-35B-A3B"
DONOR_TAPS = [1, 9, 17, 25, 33]
DONOR_LAYERS, TARGET_LAYERS = 36, 40
DONOR_HIDDEN, TARGET_HIDDEN = 2560, 2048
BLOCK_SIZE = 9
ALPHAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
ARMS = ("draftport_affine", "draftport_bias_free", "shuffled_pair", "random_proj")
MAX_G4_HOURS, MAX_CU = 2.0, 30.0
GO_DELTA, N_BOOT, SEED = 0.25, 5000, 42
SPLIT_SIZES = {"fit": 200, "val": 40, "eval": 40}


class PilotError(RuntimeError):
    """Fail-closed pilot error."""


# ============================================================================ donor weight remap (fail closed)
def expected_donor_keys(n_layers: int = 5) -> set[str]:
    """Exact tensor names in RedHatAI/Qwen3-4B-speculator.dflash2 model.safetensors (verified from the HF header)."""
    ks = {"fc.weight", "hidden_norm.weight", "norm.weight", "embed_tokens.weight", "lm_head.weight",
          "candidate_selector.hidden_projection.weight", "candidate_selector.predecessor_codebook",
          "candidate_selector.successor_codebook"}
    per = ["attention_conv.base_kernel", "attention_conv.kernel_projection.weight", "input_layernorm.weight",
           "mlp.down_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp_conv.base_kernel",
           "mlp_conv.kernel_projection.weight", "post_attention_layernorm.weight", "self_attn.k_norm.weight",
           "self_attn.k_proj.weight", "self_attn.o_proj.weight", "self_attn.q_norm.weight",
           "self_attn.q_proj.weight", "self_attn.v_proj.weight"]
    return ks | {f"layers.{i}.{p}" for i in range(n_layers) for p in per}


BUFFER_KEYS = {"embed_tokens.weight": "tok_embd", "lm_head.weight": "lm_head"}


def remap_donor_state_dict(sd: dict, model_keys, model_shapes: dict | None = None,
                           replaced=("model.fc.weight", "model.fc.bias")) -> tuple[dict, dict]:
    """HF speculator keys -> DF2Drafter state_dict keys (`model.` prefix); embed_tokens/lm_head -> non-persistent
    buffers tok_embd/lm_head. `replaced` (the DraftPort fc, refit per arm) must still be present in the donor
    (fc.weight) but is not copied. Raises PilotError on ANY unmatched / unexpected / mis-shaped key."""
    replaced = set(replaced)
    model_keys = set(model_keys) - replaced
    out, bufs, unexpected = {}, {}, []
    for k, v in sd.items():
        if k in BUFFER_KEYS:
            bufs[BUFFER_KEYS[k]] = v
        elif "model." + k in replaced:
            if model_shapes and v.shape[0] != model_shapes["model." + k][0]:
                raise PilotError(f"donor {k} out-dim {tuple(v.shape)} != DraftPort {tuple(model_shapes['model.' + k])}")
        elif "model." + k in model_keys:
            out["model." + k] = v
        else:
            unexpected.append(k)
    missing = sorted(model_keys - set(out))
    if unexpected or missing or set(bufs) != set(BUFFER_KEYS.values()) or "fc.weight" not in sd:
        raise PilotError(f"donor key mismatch: unexpected={unexpected[:8]} missing={missing[:8]} "
                         f"buffers={sorted(bufs)} fc={'fc.weight' in sd}")
    if model_shapes:
        bad = [k for k, v in out.items() if tuple(v.shape) != tuple(model_shapes[k])]
        if bad:
            raise PilotError(f"donor shape mismatch: {bad[:8]}")
    return out, bufs


def donor_df2_kwargs(cfg: dict) -> dict:
    """RedHatAI config.json (speculators/transformer_layer_config) -> DF2Config kwargs for the DraftPort geometry."""
    t = cfg["transformer_layer_config"]
    taps = list(cfg["aux_hidden_state_layer_ids"])
    if taps != DONOR_TAPS or t["hidden_size"] != DONOR_HIDDEN or cfg["block_size"] != BLOCK_SIZE:
        raise PilotError(f"donor config drifted: taps={taps} hidden={t['hidden_size']} block={cfg['block_size']}")
    return dict(  # noqa: C408
        hidden_size=t["hidden_size"], intermediate_size=t["intermediate_size"],
                num_hidden_layers=t["num_hidden_layers"], num_attention_heads=t["num_attention_heads"],
                num_key_value_heads=t["num_key_value_heads"], head_dim=t["head_dim"],
                rms_norm_eps=t["rms_norm_eps"], rope_theta=float(t["rope_parameters"]["rope_theta"]),
                sliding_window=int(t["sliding_window"]), target_hidden_size=TARGET_HIDDEN,
                target_layer_ids=proportional_taps(), block_size=BLOCK_SIZE,
                mask_token_id=int(cfg["mask_token_id"]), pad_token_id=None,
                conv_kernel_size=cfg["conv_kernel_size"], conv_group_size=cfg["conv_group_size"],
                selector_rank=cfg["selector_rank"], selector_top_k=cfg["selector_top_k"],
                vocab_size=cfg["draft_vocab_size"], fc_bias=True,
                draftport_donor_model=DONOR_DRAFTER, draftport_target_model=TARGET)


def proportional_taps(src=DONOR_TAPS, ns=DONOR_LAYERS, nt=TARGET_LAYERS) -> list[int]:
    """Same math as df2_colab_trainer.proportional_layer_map (kept stdlib-local); [1,9,17,25,33]/36->40 = [1,10,19,28,37]."""
    hi, out = nt - 1, []
    for lyr in src:
        m = min(max(round(float(lyr) * nt / ns), 0), hi)
        if out and m <= out[-1]:
            m = min(out[-1] + 1, hi)
        out.append(m)
    return out


# ============================================================================ ridge arms
def _chol_solve(L, B):
    import numpy as np
    try:
        from scipy.linalg import solve_triangular
        return solve_triangular(L.T, solve_triangular(L, B, lower=True), lower=False)
    except ImportError:
        n = L.shape[0]
        Y = np.zeros_like(B)
        for i in range(n):
            Y[i] = (B[i] - L[i, :i] @ Y[:i]) / L[i, i]
        X = np.zeros_like(B)
        for i in range(n - 1, -1, -1):
            X[i] = (Y[i] - L[i + 1:, i] @ X[i + 1:]) / L[i, i]
        return X


class RidgeAcc:
    """Streaming float64 sufficient statistics; solve(alpha, centered) -> (W[out,in], b[out]).
    centered=True: affine (b = mean_y - mean_x W). centered=False: bias-free uncentered ridge, b == 0.
    Mirrors df2_colab_trainer.DraftPortRidgeAccumulator (affine path is cross-checked in tests)."""

    def __init__(self, in_dim: int, out_dim: int):
        import numpy as np
        self.in_dim, self.out_dim, self.n = in_dim, out_dim, 0
        self.sx, self.sy = np.zeros(in_dim), np.zeros(out_dim)
        self.xtx, self.xty = np.zeros((in_dim, in_dim)), np.zeros((in_dim, out_dim))

    def update(self, X, Y):
        import numpy as np
        X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
        if X.shape[0] != Y.shape[0] or X.shape[1] != self.in_dim or Y.shape[1] != self.out_dim:
            raise ValueError(f"bad shapes {X.shape} {Y.shape}")
        self.n += X.shape[0]
        self.sx += X.sum(0)
        self.sy += Y.sum(0)
        self.xtx += X.T @ X
        self.xty += X.T @ Y

    def solve(self, alpha: float, centered: bool = True):
        import numpy as np
        if self.n < 1:
            raise ValueError("no samples")
        n = self.n
        mx, my = self.sx / n, self.sy / n
        if centered:
            A, C = self.xtx - n * np.outer(mx, mx), self.xty - n * np.outer(mx, my)
        else:
            A, C = self.xtx, self.xty
        A = A + float(alpha) * n * np.eye(self.in_dim)
        W = _chol_solve(np.linalg.cholesky(A), C)
        b = my - mx @ W if centered else np.zeros(self.out_dim)
        return W.T.copy(), b


def val_metrics(W, b, Xv, Yv) -> dict:
    import numpy as np
    P = np.asarray(Xv, np.float64) @ W.T + b
    Yv = np.asarray(Yv, np.float64)
    err = P - Yv
    sst = float(((Yv - Yv.mean(0)) ** 2).sum())
    return {"val_mse": float((err ** 2).mean()), "val_r2": 1.0 - float((err ** 2).sum()) / sst if sst > 0 else 0.0}


def select_alpha(acc: RidgeAcc, Xv, Yv, centered: bool, alphas=ALPHAS) -> dict:
    """Held-out alpha sweep (lowest val_mse). Returns best W, b, alpha and the full sweep."""
    sweep, best = [], None
    for a in alphas:
        W, b = acc.solve(a, centered)
        m = {"alpha": float(a), **val_metrics(W, b, Xv, Yv)}
        sweep.append(m)
        if best is None or m["val_mse"] < best[0]["val_mse"]:
            best = (m, W, b)
    return {"alpha": best[0]["alpha"], "best": best[0], "sweep": sweep, "W": best[1], "b": best[2]}


def random_projection(shape, frob: float, seed: int = SEED):
    import numpy as np
    W = np.random.default_rng(seed).standard_normal(shape)
    return W * (frob / float(np.linalg.norm(W)))


def fit_all_arms(X_fit, Y_fit, X_val, Y_val, alphas=ALPHAS, seed: int = SEED, chunk: int = 4096) -> dict:
    """The 4 pre-registered arms, all fit strictly on fit pairs; alpha chosen on val. Returns {arm: (W, b)} + log."""
    import numpy as np
    n, d_in = X_fit.shape
    d_out = Y_fit.shape[1]

    def acc_of(Y):
        a = RidgeAcc(d_in, d_out)
        for i in range(0, n, chunk):
            a.update(X_fit[i:i + chunk], Y[i:i + chunk])
        return a

    acc = acc_of(Y_fit)
    aff = select_alpha(acc, X_val, Y_val, True, alphas)
    nob = select_alpha(acc, X_val, Y_val, False, alphas)
    perm = np.random.default_rng(seed).permutation(n)
    Ws, bs = acc_of(Y_fit[perm]).solve(aff["alpha"], True)
    Wr = random_projection(aff["W"].shape, float(np.linalg.norm(aff["W"])), seed)
    arms = {"draftport_affine": (aff["W"], aff["b"]), "draftport_bias_free": (nob["W"], np.zeros(d_out)),
            "shuffled_pair": (Ws, bs), "random_proj": (Wr, np.zeros(d_out))}
    log = {"affine": {k: aff[k] for k in ("alpha", "best", "sweep")}, "bias_free": {k: nob[k] for k in ("alpha", "best", "sweep")},
           "shuffled_val": val_metrics(Ws, bs, X_val, Y_val), "random_val": val_metrics(Wr, np.zeros(d_out), X_val, Y_val),
           "fro": {a: float(np.linalg.norm(w)) for a, (w, _) in arms.items()},
           "bias_l2": {a: float(np.linalg.norm(b)) for a, (_, b) in arms.items()}, "n_fit": int(n), "n_val": len(X_val)}
    return {"arms": arms, "log": log}


# ============================================================================ statistics / verdict
def per_prompt_acceptance(rows) -> list[float]:
    """Appendix B.2: per-prompt (generated target tokens / verification rounds), bonus included."""
    return [r["target_tokens"] / r["rounds"] for r in rows if r["rounds"] > 0]


def paired_bootstrap(a, b, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Paired prompt-level bootstrap of mean(a - b); percentile 95% CI."""
    import numpy as np
    d = np.asarray(a, float) - np.asarray(b, float)
    if d.size == 0 or len(a) != len(b):
        raise ValueError("paired arrays must be non-empty and equal length")
    idx = np.random.default_rng(seed).integers(0, d.size, size=(n_boot, d.size))
    m = d[idx].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return {"delta": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(d.size), "n_boot": n_boot}


def verdict(cmp_vs_random: dict, bridge_failures: int, min_delta: float = GO_DELTA) -> str:
    """Pre-registered w0l.md gate: delta >= +0.25 tok/round AND ci_low > 0 AND bridge_failures == 0."""
    ok = cmp_vs_random["delta"] >= min_delta and cmp_vs_random["ci_low"] > 0 and bridge_failures == 0
    return "PILOT_GO" if ok else "PILOT_NO_GO"


# ============================================================================ wall clock + checkpoints
class WallClock:
    def __init__(self, max_hours: float, clock=time.monotonic):
        if not 0 < max_hours <= MAX_G4_HOURS:
            raise PilotError(f"--max-wall-hours must be in (0, {MAX_G4_HOURS}] G4-h (<= {MAX_CU} CU), got {max_hours}")
        self.limit, self.clock, self.t0 = max_hours * 3600.0, clock, clock()

    def elapsed(self) -> float:
        return self.clock() - self.t0

    def remaining(self) -> float:
        return self.limit - self.elapsed()

    def check(self, where: str = "") -> None:
        if self.remaining() <= 0:
            raise PilotError(f"wall-clock cap hit at {where}: {self.elapsed() / 3600:.2f} h >= {self.limit / 3600:.2f} h")


def write_atomic(path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path, obj) -> None:
    write_atomic(path, json.dumps(obj, indent=1, sort_keys=True, default=str))


def run_phase(out: Path, name: str, fn, clock: WallClock, ctx: dict):
    """Skip when a valid checkpoint `<name>.json` with status=='done' exists; else run fn(ctx) and checkpoint."""
    p = Path(out) / f"{name}.json"
    if p.exists():
        try:
            prev = json.loads(p.read_text())
            if prev.get("status") == "done":
                ctx[name] = prev
                return prev, True
        except (OSError, ValueError):
            pass
    clock.check(name)
    t = time.monotonic()
    res = fn(ctx)
    res = {**res, "status": "done", "phase": name, "seconds": round(time.monotonic() - t, 1),
           "elapsed_h": round(clock.elapsed() / 3600, 4)}
    write_json(p, res)
    ctx[name] = res
    return res, False


# ============================================================================ prompts
def load_prompts(path) -> list[dict]:
    d = json.loads(Path(path).read_text())
    rows = d["rows"] if isinstance(d, dict) else d
    return validate_prompt_rows(rows)


def validate_prompt_rows(rows, sizes=SPLIT_SIZES) -> list[dict]:
    by: dict[str, set] = {}
    for r in rows:
        if r.get("split") not in sizes or not r.get("prompt") or r.get("prompt_id") is None:
            raise PilotError(f"bad prompt row {str(r)[:120]}")
        by.setdefault(r["split"], set()).add(r["prompt_id"])
    n_rows = {s: sum(1 for r in rows if r["split"] == s) for s in sizes}
    if n_rows != dict(sizes) or {s: len(v) for s, v in by.items()} != dict(sizes):
        raise PilotError(f"split sizes/uniqueness {n_rows} != {sizes}")
    names = sorted(by)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if by[a] & by[b]:
                raise PilotError(f"prompt-id overlap between {a}/{b}")
    return list(rows)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ============================================================================ GPU side (lazy torch/transformers)
def _import_eir(eir_dir: str):
    """EIR modules (cf2272a42): scripts/colab_prep + scripts/speculative/dflash2_ft on sys.path."""
    root = Path(eir_dir)
    for sub in ("scripts/colab_prep", "scripts/speculative/dflash2_ft", "scripts/speculative", "scripts"):
        if (root / sub).is_dir() and str(root / sub) not in sys.path:
            sys.path.insert(0, str(root / sub))
    import df2_colab_trainer as T
    import draftport_bridge as B
    return T, B


def _free(*objs):
    import gc

    import torch
    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()


def render_prompt(tok, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def phase0_regen(ctx):
    import torch
    T, _ = ctx["eir"]
    model, tok = T.load_target_model(TARGET, "cuda:0")
    ctx["target"], ctx["target_tok"] = model, tok
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    rows, bs = [], ctx["args"].regen_batch
    P = ctx["prompts"]
    for i in range(0, len(P), bs):
        ctx["clock"].check("phase0")
        chunk = P[i:i + bs]
        texts = [render_prompt(tok, r["prompt"]) for r in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=192,
                                 pad_token_id=tok.pad_token_id)
        for r, t, o in zip(chunk, texts, out):
            resp = tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            rows.append({"prompt_id": r["prompt_id"], "split": r["split"], "suite": r.get("suite"), "prompt": r["prompt"],
                         "prompt_text": t, "response": resp, "regenerated_by": TARGET, "temperature": 0.8,
                         "top_p": 0.95, "max_new_tokens": 192})
        print(f"[phase0] {len(rows)}/{len(P)}", flush=True)
    T.validate_target_regenerated_calibration(rows, TARGET)
    return {"rows": rows, "n": len(rows)}


def _spans_from_text(tok, text):
    try:
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=1024)
    except NotImplementedError:
        enc = tok(text, add_special_tokens=False, truncation=True, max_length=1024)
    ids = enc["input_ids"]
    if "offset_mapping" in enc:
        return ids, [tuple(s) for s in enc["offset_mapping"]]
    # Slow/tiktoken fallback (e.g. Qwen4Tokenizer): exact cumulative character-end spans;
    # incomplete mid-UTF8 byte sequences (ending in U+FFFD) emit (0, 0) so alignment skips them cleanly.
    spans, prev = [], 0
    for i in range(len(ids)):
        dec = tok.decode(ids[:i + 1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if dec.endswith("\ufffd"):
            spans.append((0, 0))
        else:
            cur = len(dec)
            spans.append((prev, cur))
            prev = cur
    return ids, spans


def _capture(model, ids, cap, dev):
    import torch
    feats, _, _ = cap.run(model, torch.tensor([ids], device=dev))
    return feats


def phase1_capture(ctx):
    """Target features (while Qwen4 is loaded) -> unload -> donor pre-norm fc labels. Saved as phase1_capture.pt."""
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T, _ = ctx["eir"]
    rows = [r for r in ctx["phase0_regen"]["rows"] if r["split"] in ("fit", "val")]
    if ctx.get("target") is not None and ctx.get("target_tok") is not None:
        model, tok = ctx["target"], ctx["target_tok"]
    else:
        model, tok = T.load_target_model(TARGET, "cuda:0")
    taps = proportional_taps()
    cap = T._TapCapture(model, taps, "attn_mix", 4, TARGET_HIDDEN, include_final=False)
    tgt = []
    for r in rows:
        ctx["clock"].check("phase1-target")
        ids, spans = _spans_from_text(tok, r["prompt_text"] + r["response"])
        tgt.append({"ids": ids, "spans": spans, "X": _capture(model, ids, cap, "cuda:0").to(torch.bfloat16).cpu()})
        if len(tgt) % 40 == 0 or len(tgt) == len(rows):
            print(f"[phase1-target] {len(tgt)}/{len(rows)}", flush=True)
    cap.close()
    ctx["target"] = ctx["target_tok"] = None
    _free(model)
    dtok = AutoTokenizer.from_pretrained(DONOR_VERIFIER)
    dm = AutoModelForCausalLM.from_pretrained(DONOR_VERIFIER, dtype=torch.bfloat16).to("cuda:0").eval()
    wpath = hf_hub_download(DONOR_DRAFTER, "model.safetensors")
    with safe_open(wpath, "pt") as f:
        fc_w = f.get_tensor("fc.weight").float().to("cuda:0")        # [2560, 12800], bias-free, pre hidden_norm
        emb, head = f.get_tensor("embed_tokens.weight"), f.get_tensor("lm_head.weight")
    same = bool(torch.equal(emb, dm.get_input_embeddings().weight.cpu()) and torch.equal(head, dm.lm_head.weight.cpu()))
    if not same:
        raise PilotError("speculator embed/lm_head differ from Qwen/Qwen3-4B (donor interface drifted)")
    torch.save({"tok_embd": emb, "lm_head": head}, Path(ctx["args"].out) / "donor_emb_head.pt")
    dcap = T._TapCapture(dm, DONOR_TAPS, "mean", 1, DONOR_HIDDEN, include_final=False)
    src = []
    for r in rows:
        ctx["clock"].check("phase1-donor")
        ids, spans = _spans_from_text(dtok, r["prompt_text"] + r["response"])
        feats = _capture(dm, ids, dcap, "cuda:0").to("cuda:0")
        src.append({"ids": ids, "spans": spans, "Y": (feats @ fc_w.T).cpu().numpy()})   # pre-RMSNorm labels
        if len(src) % 40 == 0 or len(src) == len(rows):
            print(f"[phase1-donor] {len(src)}/{len(rows)}", flush=True)
    dcap.close()
    _free(dm)
    torch.save({"rows": [{"prompt_id": r["prompt_id"], "split": r["split"]} for r in rows], "tgt": tgt, "src": src},
               Path(ctx["args"].out) / "phase1_capture.pt")
    return {"n_seqs": len(rows), "target_taps": taps, "donor_taps": DONOR_TAPS, "emb_head_equal_qwen3_4b": same,
            "tgt_tokens": int(sum(len(t["ids"]) for t in tgt)), "src_tokens": int(sum(len(s["ids"]) for s in src)),
            "fc_in_dim": len(taps) * TARGET_HIDDEN}


def aligned_pairs(tgt, src, B):
    """Per-sequence char-end alignment -> stacked float32 X [n,10240], Y [n,2560] + exact match-rate log."""
    import numpy as np
    xs, ys, sm, tm = [], [], [], []
    for t, s in zip(tgt, src):
        a = B.align_tokens_by_char_end(s["spans"], t["spans"])
        if not a["pairs"]:
            continue
        si, ti = zip(*a["pairs"])
        tx = t["X"].float().numpy() if hasattr(t["X"], "float") else np.asarray(t["X"], dtype=np.float32)
        sy = s["Y"].float().numpy() if hasattr(s["Y"], "float") else np.asarray(s["Y"], dtype=np.float32)
        xs.append(tx[list(ti)])
        ys.append(sy[list(si)])
        sm.append(a["src_match_rate"])
        tm.append(a["tgt_match_rate"])
    return np.concatenate(xs), np.concatenate(ys), {"src_match_rate": sum(sm) / len(sm), "tgt_match_rate": sum(tm) / len(tm),
                                                    "n_seqs_aligned": len(sm)}


def phase2_ridge(ctx):
    import numpy as np
    import torch
    _, B = ctx["eir"]
    cap = torch.load(Path(ctx["args"].out) / "phase1_capture.pt", weights_only=False)
    out = {}
    for sp in ("fit", "val"):
        ix = [i for i, r in enumerate(cap["rows"]) if r["split"] == sp]
        out[sp] = aligned_pairs([cap["tgt"][i] for i in ix], [cap["src"][i] for i in ix], B)
    (Xf, Yf, mf), (Xv, Yv, mv) = out["fit"], out["val"]
    fit = fit_all_arms(Xf, Yf, Xv, Yv)
    arms = {a: {"W": torch.from_numpy(np.ascontiguousarray(w)), "b": torch.from_numpy(np.ascontiguousarray(b))}
            for a, (w, b) in fit["arms"].items()}
    torch.save(arms, Path(ctx["args"].out) / "phase2_ridge.pt")
    exp = {}
    try:
        exp = export_ggufs(ctx, arms)
    except Exception as e:  # noqa: BLE001  # export is an artifact, not the pilot gate; recorded, not hidden
        exp = {"export_error": f"{type(e).__name__}: {e}"}
    return {"fit_align": mf, "val_align": mv, "n_fit_pairs": len(Xf), "n_val_pairs": len(Xv),
            "ridge": fit["log"], "export": exp}


def build_donor_drafter(ctx, device="cuda:0", dtype=None):
    """DF2Drafter with DraftPort geometry; every donor tensor loaded via remap_donor_state_dict (fail closed)."""
    import torch
    from df2_model import DF2Config, DF2Drafter
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    cfg = json.loads(Path(hf_hub_download(DONOR_DRAFTER, "config.json")).read_text())
    c = DF2Config(**donor_df2_kwargs(cfg))
    raw = load_file(hf_hub_download(DONOR_DRAFTER, "model.safetensors"))
    if set(raw) != expected_donor_keys(c.num_hidden_layers):
        raise PilotError("donor safetensors key set differs from the audited list")
    m = DF2Drafter(c, torch.zeros(1, c.hidden_size), torch.zeros(1, c.hidden_size))
    sd, bufs = remap_donor_state_dict(raw, m.state_dict().keys(), {k: v.shape for k, v in m.state_dict().items()})
    sd["model.fc.weight"], sd["model.fc.bias"] = m.model.fc.weight.data.clone(), m.model.fc.bias.data.clone()
    m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)   # fc replaced per arm in set_arm()
    m.tok_embd, m.lm_head = bufs["tok_embd"], bufs["lm_head"]
    m = m.to(device=device, dtype=dtype or torch.bfloat16).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def set_arm(model, arm):
    import torch
    W, b = arm["W"], arm["b"]
    with torch.no_grad():
        model.model.fc.weight.copy_(W.to(model.model.fc.weight))
        model.model.fc.bias.copy_(b.to(model.model.fc.bias))


def export_ggufs(ctx, arms):
    import torch
    T, _ = ctx["eir"]
    out = Path(ctx["args"].out)
    m = build_donor_drafter(ctx, "cpu", torch.float32)
    res = {}
    for arm, fname in (("draftport_affine", "draftport-qwen3-4b-df2-to-qwen4-35b-affine-bf16.gguf"),
                       ("draftport_bias_free", "draftport-qwen3-4b-df2-to-qwen4-35b-nobias-bf16.gguf")):
        set_arm(m, arms[arm])
        p = out / fname
        info = T.write_drafter_gguf(m, p, profile=None, block_size=BLOCK_SIZE, quant="BF16")
        info |= T.verify_exported_gguf(p, BLOCK_SIZE, n_layers=m.config.num_hidden_layers, draftport=True)
        info["sha256"] = sha256_file(p)
        info["fc_weight_shape"], info["fc_bias_l2"] = list(m.model.fc.weight.shape), float(m.model.fc.bias.float().norm())
        res[arm] = info
    return res


class TargetRunner:
    """Target-side helper for live verification: one forward per round, taps captured from the same pass."""

    def __init__(self, T, model, tok, taps, dev="cuda:0"):
        self.m, self.tok, self.dev = model, tok, dev
        self.cap = T._TapCapture(model, taps, "attn_mix", 4, TARGET_HIDDEN, include_final=False)

    def forward(self, ids):
        import torch
        feats, _, out = self.cap.run(self.m, torch.tensor([ids], device=self.dev))
        return feats, (out.logits if hasattr(out, "logits") else out[0])[0].float()

    def greedy_ar(self, text, n):
        import torch
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.dev)
        with torch.no_grad():
            o = self.m.generate(**enc, do_sample=False, max_new_tokens=n, pad_token_id=self.tok.pad_token_id)
        return o[0, enc["input_ids"].shape[1]:].tolist()


def speculate_one(ctx, tr, drafter, stok, row, greedy=True, max_new=128, rng_seed=0):
    """Live cross-tokenizer speculative decode of one eval prompt. Stateless drafting (no KV reuse across rounds):
    target forward over committed+proposed gives verification distributions and the taps for the next round.
    Returns dict(target_ids, rounds, bridge_failures, ...)."""
    import torch
    _, B = ctx["eir"]
    tok = tr.tok
    text0 = row["prompt_text"]
    p_ids, p_spans = _spans_from_text(tok, text0)
    gen: list[int] = []
    cached_X = None
    rounds = fails = anchor_unmatched = 0
    rng = random.Random(rng_seed)
    eos = set(ctx["eos_ids"])
    cache_ids: list[int] = []
    while len(gen) < max_new:
        ctx["clock"].check("phase3")
        committed = p_ids + gen
        if cached_X is None or len(cache_ids) < len(committed):
            X, lg = tr.forward(committed)
            cached_X, cache_ids = X, list(committed)
        text = text0 + tok.decode(gen)
        s_ids, s_spans = _spans_from_text(stok, text)
        t_ends = [e for _, e in p_spans]
        for i in range(len(gen)):                       # incremental char ends of generated target tokens
            acc = tok.decode(gen[:i + 1])
            t_ends.append(len(text0) + len(acc))
        t_spans = [(0, e) for e in t_ends]
        al = B.align_tokens_by_char_end(s_spans, t_spans)
        Lc = min(len(cache_ids), cached_X.shape[0])
        feats = torch.zeros(len(s_ids), cached_X.shape[1])
        valid = torch.zeros(len(s_ids), dtype=torch.bool)
        for si, ti in al["pairs"]:
            if ti < Lc and cache_ids[ti] == committed[ti]:
                feats[si], valid[si] = cached_X[ti], True
        last = None
        for i in range(len(s_ids)):                     # forward-fill unmatched src positions
            if valid[i]:
                last = i
            elif last is not None:
                feats[i], valid[i] = feats[last], True
        if not valid[len(s_ids) - 1]:
            anchor_unmatched += 1
        try:
            with torch.no_grad():
                dt = next(drafter.parameters()).dtype
                _, picks = drafter.greedy_draft(feats.to("cuda:0", dt), torch.tensor(s_ids, device="cuda:0"),
                                                torch.tensor([len(s_ids) - 1], device="cuda:0"), BLOCK_SIZE,
                                                ctx_valid=valid.to("cuda:0"))
            prop_text = stok.decode(picks[0].tolist())
            prop = tok(prop_text, add_special_tokens=False)["input_ids"]
            if not prop:
                raise ValueError("empty proposal")
            X, lg = tr.forward(committed + prop)
            probs = torch.softmax(lg[len(committed) - 1:], -1)
            v = fast_verify(prop, probs.double().cpu().numpy(), greedy, rng)
        except Exception as e:  # noqa: BLE001  # bridge failure: counted, never hidden; fall back to 1 AR token
            fails += 1
            ctx.setdefault("bridge_errors", []).append(f"{type(e).__name__}: {e}"[:200])
            X, lg = tr.forward(committed)
            nxt = int(lg[-1].argmax())
            v = {"tokens": [nxt], "n_accepted": 0}
            cached_X, cache_ids = X, list(committed)
        else:
            cached_X, cache_ids = X, committed + prop
        gen += v["tokens"]
        rounds += 1
        if any(t in eos for t in v["tokens"]):
            cut = next(i for i, t in enumerate(gen) if t in eos)
            gen = gen[:cut + 1]
            break
    return {"prompt_id": row["prompt_id"], "target_ids": gen,
            "target_tokens": len(gen), "rounds": rounds, "bridge_failures": fails, "anchor_unmatched": anchor_unmatched}


def fast_verify(prop, probs, greedy: bool, rng: random.Random) -> dict:
    """numpy mirror of draftport_bridge.verify_cross_tokenizer_block (identical rng draw order / tie-breaks;
    parity-tested on small vocab) so a 248k-vocab round does not loop in pure Python. probs: [k+1, V] ndarray."""
    import numpy as np
    eps = 1e-12
    out, n_acc = [], 0
    for j, t in enumerate(prop):
        p = probs[j]
        if greedy:
            top = int(np.argmax(p))
            if t != top:
                return {"tokens": out + [top], "n_accepted": n_acc, "bonus": False, "rejected_at": j}
        else:
            pa = float(p[t])
            if 1.0 - pa > eps and rng.random() >= pa:
                q = p.copy()
                q[t] = 0.0
                q = q / (1.0 - pa)
                return {"tokens": out + [_np_sample(q, rng)], "n_accepted": n_acc, "bonus": False, "rejected_at": j}
        out.append(t)
        n_acc += 1
    bonus = len(probs) > len(prop)
    if bonus:
        out.append(int(np.argmax(probs[len(prop)])) if greedy else _np_sample(probs[len(prop)], rng))
    return {"tokens": out, "n_accepted": n_acc, "bonus": bonus, "rejected_at": None}


def _np_sample(p, rng):
    import numpy as np
    c = np.cumsum(p)
    i = int(np.searchsorted(c, rng.random() * c[-1], side="right"))
    return i if i < len(p) and p[i] > 0 else int(np.nonzero(p > 0)[0].max())


def phase3_eval(ctx):
    import torch
    from transformers import AutoTokenizer
    T, _ = ctx["eir"]
    out = Path(ctx["args"].out)
    model, tok = T.load_target_model(TARGET, "cuda:0")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    stok = AutoTokenizer.from_pretrained(DONOR_VERIFIER)
    drafter = build_donor_drafter(ctx)
    arms = torch.load(out / "phase2_ridge.pt", weights_only=False)
    gc = getattr(model, "generation_config", None)
    e = getattr(gc, "eos_token_id", None)
    ctx["eos_ids"] = [e] if isinstance(e, int) else list(e or [tok.eos_token_id])
    tr = TargetRunner(T, model, tok, proportional_taps())
    ev = [r for r in ctx["phase0_regen"]["rows"] if r["split"] == "eval"]
    res = {a: [] for a in ARMS}
    ar = {}
    for r in ev:
        ar[r["prompt_id"]] = tr.greedy_ar(r["prompt_text"], ctx["args"].max_new)
    for a in ARMS:
        set_arm(drafter, {k: v.to("cuda:0") for k, v in arms[a].items()})
        for r in ev:
            o = speculate_one(ctx, tr, drafter, stok, r, True, ctx["args"].max_new)
            ref = ar[r["prompt_id"]]
            n = min(len(ref), len(o["target_ids"]))
            o["exact_ar_match"] = bool(n > 0 and o["target_ids"][:n] == ref[:n])
            o["ar_prefix_agree_tokens"] = next((i for i in range(n) if o["target_ids"][i] != ref[i]), n)
            o.pop("target_ids")
            res[a].append(o)
        print(f"[phase3] {a}: mean tok/round {sum(per_prompt_acceptance(res[a])) / max(1, len(res[a])):.3f}", flush=True)
    # stochastic (temp=1.0) distribution-parity check on 10 eval prompts (affine arm)
    set_arm(drafter, {k: v.to("cuda:0") for k, v in arms["draftport_affine"].items()})
    stoch = [speculate_one(ctx, tr, drafter, stok, r, False, 64, rng_seed=i) for i, r in enumerate(ev[:10])]
    for s in stoch:
        s.pop("target_ids")
    stats = ctx["acc_summary"] = {a: {"mean_tok_per_round": _mean(per_prompt_acceptance(res[a])),
                                       "target_tokens": sum(x["target_tokens"] for x in res[a]),
                                       "rounds": sum(x["rounds"] for x in res[a]),
                                       "bridge_failures": sum(x["bridge_failures"] for x in res[a]),
                                       "exact_ar_match_rate": _mean([float(x["exact_ar_match"]) for x in res[a]])} for a in ARMS}
    pa = {a: [x["target_tokens"] / x["rounds"] if x["rounds"] else 0.0 for x in res[a]] for a in ARMS}
    cmp_ = {f"affine_vs_{o}": paired_bootstrap(pa["draftport_affine"], pa[o])
            for o in ("random_proj", "shuffled_pair", "draftport_bias_free")}
    bf = stats["draftport_affine"]["bridge_failures"]
    return {"per_prompt": res, "arms": stats, "comparisons": cmp_, "stochastic_parity": {
            "n_prompts": len(stoch), "bridge_failures": sum(s["bridge_failures"] for s in stoch),
            "mean_tok_per_round": _mean(per_prompt_acceptance(stoch))},
            "verdict": verdict(cmp_["affine_vs_random_proj"], bf),
            "bridge_errors": ctx.get("bridge_errors", [])[:20]}


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


# ============================================================================ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/draftport_out")
    ap.add_argument("--prompts", default="draftport_prompts.json")
    ap.add_argument("--eir-dir", default="/content/epyc-inference-research")
    ap.add_argument("--max-wall-hours", type=float, default=1.75)
    ap.add_argument("--regen-batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--phases", default="0,1,2,3")
    args = ap.parse_args(argv)
    clock = WallClock(args.max_wall_hours)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = {"args": args, "clock": clock, "prompts": load_prompts(args.prompts), "eir": _import_eir(args.eir_dir)}
    table = [("phase0_regen", phase0_regen), ("phase1_capture", phase1_capture), ("phase2_ridge", phase2_ridge),
             ("phase3_eval", phase3_eval)]
    status, skipped = "ok", {}
    try:
        for i, (name, fn) in enumerate(table):
            if str(i) in args.phases.split(","):
                _, skipped[name] = run_phase(out, name, fn, clock, ctx)
    except PilotError as e:
        status = f"aborted: {e}"
    p3 = ctx.get("phase3_eval", {})
    receipt = {"brief": "COLAB-DRAFTPORT-QWEN4-PILOT-1", "status": status, "resumed_phases": skipped,
               "wall_hours": round(clock.elapsed() / 3600, 3), "g4h_cap": MAX_G4_HOURS, "cu_cap": MAX_CU,
               "donor": DONOR_DRAFTER, "donor_verifier": DONOR_VERIFIER, "target": TARGET,
               "target_taps": proportional_taps(), "verdict": p3.get("verdict", "PILOT_INCOMPLETE"),
               "arms": p3.get("arms"), "comparisons": p3.get("comparisons")}
    write_json(out / "pilot_receipt.json", receipt)
    print(json.dumps({k: receipt[k] for k in ("status", "verdict", "wall_hours")}))
    return 0 if status == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())
