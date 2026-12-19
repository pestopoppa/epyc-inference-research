#!/usr/bin/env python3
"""COLAB-PLATONIC-RECALL-SCREEN-1: real-model activation capture + live intervention screen.

Stdlib-only at import time (torch/transformers/numpy are imported lazily).
Budget: hard cap 0.5 G4-h wall clock, piggybacked on a warm Qwen4-35B-A3B session.

  python platonic_colab_capture.py --out-dir out/            # live (Colab G4)
  python platonic_colab_capture.py --dry-run-synthetic ...   # numpy only, no GPU

A synthetic receipt is a plumbing fixture, never real-model evidence.
"""
import argparse
import hashlib
import importlib.util
import json
import re
import sys
import time
import unicodedata
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DEFAULT_FACTS = HERE / "data" / "platonic_facts_200x200.json"
DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B"
EOS_IDS = [248046, 248044]
MAX_NEW_TOKENS = 24
G4H_CAP = 0.5
DEFAULT_LAYERS = [20, 24, 28, 32, 36]
SCHEMA = "platonic_colab_capture_receipt_v1"


def _log(msg):
    print(f"[platonic-capture] {msg}", flush=True)


def _screen():
    spec = importlib.util.spec_from_file_location("platonic_recall_screen",
                                                  REPO / "scripts" / "analysis" / "platonic_recall_screen.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("platonic_recall_screen", mod)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(path=DEFAULT_FACTS):
    ds = json.loads(Path(path).read_text(encoding="utf-8"))
    _screen().validate_disjoint_splits(ds)
    return ds


# ----------------------------------------------------------------------------- scoring
def _fold(s):
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def score_answer(generation, fact):
    """True iff the first line starts with the answer/alias (word-boundary). Case-sensitive for <=2-char answers."""
    lines = generation.strip().splitlines()
    text = _fold(lines[0].strip().strip("\"'`*")) if lines else ""
    for cand in [fact["answer"], *fact.get("aliases", [])]:
        cand = _fold(cand)
        flags = 0 if len(cand) <= 2 else re.IGNORECASE
        if re.match(re.escape(cand) + r"(?!\w)", text, flags):
            return True
    return False


# ----------------------------------------------------------------------------- prompts
def plain_template(messages):
    out = []
    for m in messages:
        out.append(("User: " if m["role"] == "user" else "Assistant: ") + m["content"] + "\n")
    return "".join(out) + "Assistant:"


def _has_chatml(tokenizer):
    try:
        ids = [tokenizer.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>")]
    except Exception:
        return False
    unk = getattr(tokenizer, "unk_token_id", None)
    return all(i is not None and i != unk for i in ids)


def template_kind(tokenizer=None):
    if tokenizer is None:
        return "plain"
    if getattr(tokenizer, "chat_template", None):
        return "tokenizer_chat_template"
    return "qwen4_chatml_nonthinking" if _has_chatml(tokenizer) else "plain"


def qwen4_chatml_nonthinking(messages):
    out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return out + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def render_prompt(messages, tokenizer=None):
    kind = template_kind(tokenizer)
    if kind == "tokenizer_chat_template":
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if kind == "qwen4_chatml_nonthinking":
        return qwen4_chatml_nonthinking(messages)
    return plain_template(messages)


def resolve_stop_ids(tokenizer):
    """EOS ids plus the single-token '\\n' id (score_answer only reads line 0)."""
    ids = list(EOS_IDS)
    try:
        nl = tokenizer.encode("\n", add_special_tokens=False)
    except Exception:
        return ids
    if len(nl) == 1 and nl[0] not in ids:
        ids.append(int(nl[0]))
    return ids


def build_prompts(ds, tokenizer=None):
    """Return ({split: [(text0, text3)]}, sha256 over all prompt text)."""
    screen = _screen()
    prompts, h = {}, hashlib.sha256()
    for split in ("cal", "eval"):
        prompts[split] = []
        for fact in ds[split]:
            t0 = render_prompt(screen.format_chat_prompt(fact), tokenizer)
            t3 = render_prompt(screen.format_chat_prompt(fact, ds["demos"][fact["relation"]]), tokenizer)
            prompts[split].append((t0, t3))
            h.update(t0.encode() + b"\x00" + t3.encode() + b"\x01")
    return prompts, h.hexdigest()


# ----------------------------------------------------------------------------- budget guard
class BudgetExceeded(RuntimeError):
    pass


class Guard:
    def __init__(self, hours, clock=time.monotonic):
        if not 0 < hours <= G4H_CAP:
            raise ValueError(f"max G4-h must be in (0, {G4H_CAP}]")
        self.limit, self.clock, self.t0 = hours * 3600.0, clock, clock()

    def elapsed(self):
        return self.clock() - self.t0

    def check(self, what=""):
        if self.elapsed() >= self.limit:
            raise BudgetExceeded(f"0.5 G4-h wall-clock guard hit at {what}")


# ----------------------------------------------------------------------------- backends
class SyntheticBackend:
    """Pure-numpy stand-in: correctness = projection on a fixed direction; ICL = rotation (+) shift."""

    def __init__(self, layers, d=128, seed=42, cost_seconds=0.0):
        import numpy as np
        self.np, self.layers, self.d, self.cost, self.virtual_time = np, layers, d, cost_seconds, 0.0
        rng = np.random.default_rng(seed)
        self.u = np.zeros(d, np.float32)
        self.u[0] = 1.0
        self.tau, self.shift = 1.0, 3.0
        self.Q = {}
        for i, L in enumerate(layers):
            o, _ = np.linalg.qr(rng.normal(size=(d - 1, d - 1)))
            q = np.eye(d, dtype=np.float32)
            q[1:, 1:] = o
            self.Q[L] = q
        self.noise = {L: 1e-4 * (i + 1) for i, L in enumerate(layers)}
        self.rng = np.random.default_rng(seed + 1)
        self.h0 = {}

    def clock(self):
        return self.virtual_time

    def _tick(self):
        self.virtual_time += self.cost

    def correct_from_hidden(self, x):
        return bool(x @ self.u > self.tau)

    def run(self, key, shots, patch=None, patch_layer=None):
        """key=(split, i). Returns (correct, {layer: hidden})."""
        np = self.np
        self._tick()
        if key not in self.h0:
            self.h0[key] = self.rng.normal(size=self.d).astype(np.float32)
        h0 = self.h0[key]
        hid = {}
        for L in self.layers:
            h = h0 if shots == 0 else (self.Q[L] @ h0 + self.shift * self.u).astype(np.float32)
            if shots:
                h = h + self.noise[L] * np.random.default_rng(zlib.crc32(repr(key).encode()) + L).normal(size=self.d).astype(np.float32)
            hid[L] = h
        if patch is not None:
            return self.correct_from_hidden(patch), hid
        return self.correct_from_hidden(hid[self.layers[0]]), hid


class LiveBackend:
    """Qwen4-35B-A3B with df2_colab_trainer's CPU n-gram offload loader; hooks touch the last prompt token only."""

    def __init__(self, model_spec, layers, max_new_tokens=MAX_NEW_TOKENS):
        import torch
        spec = importlib.util.spec_from_file_location("df2_colab_trainer", HERE / "df2_colab_trainer.py")
        df2 = importlib.util.module_from_spec(spec)
        sys.modules["df2_colab_trainer"] = df2
        spec.loader.exec_module(df2)
        self.torch, self.layers, self.max_new = torch, layers, max_new_tokens
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model, self.tok = df2.load_target_model(model_spec, "cuda" if self.device != "cpu" else "cpu")
        self.model.eval()
        self.stop_ids = resolve_stop_ids(self.tok)
        try:
            self.blocks = df2.find_layers(self.model)   # LAYER_PATHS: model.layers / model.language_model.layers / ...
        except Exception:
            n = getattr(self.model.config, "num_hidden_layers", None) or getattr(
                getattr(self.model.config, "text_config", None), "num_hidden_layers", None)
            cands = [m for _, m in self.model.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) == n]
            if not cands:
                raise RuntimeError("could not locate decoder layer ModuleList")
            self.blocks = cands[0]
        if max(layers) >= len(self.blocks):
            raise ValueError(f"layer {max(layers)} out of range for {len(self.blocks)} blocks")

    def clock(self):
        return time.monotonic()

    def run(self, text, shots=None, patch=None, patch_layer=None):
        torch = self.torch
        store, handles = {}, []

        def cap(L):
            def fn(_m, _a, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[1] > 1:  # prefill only
                    store[L] = h[0, -1].detach().float().cpu().numpy()
            return fn

        def pat(vec):
            def fn(_m, _a, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[1] > 1:
                    h = h.clone()
                    h[0, -1] = vec.to(h.dtype).to(h.device)
                    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
                return out
            return fn

        try:
            if patch is None:
                for L in self.layers:
                    handles.append(self.blocks[L].register_forward_hook(cap(L)))
            else:
                handles.append(self.blocks[patch_layer].register_forward_hook(pat(torch.as_tensor(patch))))
            ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            with torch.no_grad():
                out = self.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=self.max_new,
                                          do_sample=False, eos_token_id=self.stop_ids, pad_token_id=EOS_IDS[1])
            return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True), store
        finally:
            for h in handles:
                h.remove()


# ----------------------------------------------------------------------------- screen orchestration
def _is_synth(b):
    return isinstance(b, SyntheticBackend)


def _gen(backend, ds_item, prompt, key, shots, patch=None, patch_layer=None):
    if _is_synth(backend):
        ok, hid = backend.run(key, shots, patch, patch_layer)
        return ok, hid
    text, hid = backend.run(prompt, shots, patch, patch_layer)
    return score_answer(text, ds_item), hid


def run_screen(backend, ds, prompts, layers, *, intervene_layers=None, guard, seed=42, progress_every=25, partial=None):
    import numpy as np
    screen = _screen()
    cal, ev = ds["cal"], ds["eval"]
    acts = {s: {k: {L: [] for L in layers} for k in ("0", "3")} for s in ("cal", "eval")}
    ok = {s: {k: [] for k in ("0", "3")} for s in ("cal", "eval")}
    if partial is not None:
        partial["acts"], partial["ok"] = acts, ok
    for split, facts in (("cal", cal), ("eval", ev)):
        for i, fact in enumerate(facts):
            guard.check(f"capture {split}-{i}")
            for shots, tag, pi in ((0, "0", 0), (3, "3", 1)):
                correct, hid = _gen(backend, fact, prompts[split][i][pi], (split, i), shots)
                ok[split][tag].append(bool(correct))
                for L in layers:
                    acts[split][tag][L].append(hid[L])
            if (i + 1) % progress_every == 0:
                _log(f"capture {split} {i + 1}/{len(facts)} elapsed={guard.elapsed():.0f}s")
    A = {L: np.asarray(acts["cal"]["0"][L], np.float32) for L in layers}
    B = {L: np.asarray(acts["cal"]["3"][L], np.float32) for L in layers}
    H = {L: np.asarray(acts["eval"]["0"][L], np.float32) for L in layers}
    mask = np.asarray(ok["cal"]["3"], bool)
    if not mask.any():
        raise RuntimeError("no_icl_correct_calibration_items")
    fits, residual = {}, {}
    for L in layers:
        fit = screen.fit_procrustes_rotation(A[L], B[L], correct=mask)
        fits[L] = fit
        a, b = A[L][mask], B[L][mask]
        resid = np.linalg.norm(screen.apply_procrustes_patch(a, fit) - b) / max(np.linalg.norm(b - b.mean(0)), 1e-12)
        residual[L] = float(resid)
    if intervene_layers is None:  # calibration-only selection: no eval leakage
        intervene_layers = [min(layers, key=lambda L: residual[L])]
    per_layer = {}
    for L in intervene_layers:
        ctrl = screen.build_control_activations(A[L], B[L], H[L], correct=mask, seed=seed)
        outputs = {"chat_0shot": [bool(x) for x in ok["eval"]["0"]], "chat_3shot": [bool(x) for x in ok["eval"]["3"]]}
        for name in ("mean_shift", "identity", "shuffled_pairs", "rank_64", "full_rotation"):
            res = []
            for i, fact in enumerate(ev):
                guard.check(f"intervene L{L} {name} {i}")
                correct, _ = _gen(backend, fact, prompts["eval"][i][0], ("eval", i), 0,
                                  patch=ctrl[name][i].astype(np.float32), patch_layer=L)
                res.append(bool(correct))
            outputs[name] = res
            _log(f"L{L} {name} acc={sum(res) / len(res):.3f} elapsed={guard.elapsed():.0f}s")
        ident_diff = float(np.max(np.abs(ctrl["identity"] - H[L])))
        result = screen.evaluate_screen_controls(
            outputs, rare=[x["rare"] for x in ev], unique=[x["unique"] for x in ev],
            identity_max_abs_diff=ident_diff, seed=seed)
        per_layer[L] = {"identity_max_abs_diff": ident_diff, "screen": result}
    return {"A_cal": A, "B_cal": B, "H_eval": H, "icl_correct_cal": mask, "residual": residual,
            "intervene_layers": list(intervene_layers), "per_layer": per_layer,
            "baseline_accuracy": {"eval_0shot": float(np.mean(ok["eval"]["0"])), "eval_3shot": float(np.mean(ok["eval"]["3"])),
                                  "cal_0shot": float(np.mean(ok["cal"]["0"])), "cal_3shot": float(np.mean(ok["cal"]["3"]))}}


def write_outputs(out_dir, result, receipt, layers, save_dtype):
    import numpy as np
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dt = np.float16 if save_dtype == "float16" else np.float32
    arrays = {}
    for L in layers:
        arrays[f"A_cal_L{L}"] = result["A_cal"][L].astype(dt)
        arrays[f"B_cal_L{L}"] = result["B_cal"][L].astype(dt)
        arrays[f"H_eval_L{L}"] = result["H_eval"][L].astype(dt)
    arrays["icl_correct_cal"] = result["icl_correct_cal"]
    np.savez_compressed(out / "activations.npz", **arrays)
    meta = {k: receipt[k] for k in ("dataset_sha256", "prompt_template_sha256", "model", "layers", "eos_token_ids",
                                    "max_new_tokens", "mode", "synthetic_fixture")}
    meta["save_dtype"] = save_dtype
    (out / "metadata.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    return out


def write_partial(out_dir, partial, layers, save_dtype):
    """Save whatever was captured before a guard abort. Returns file name or None."""
    import numpy as np
    acts = partial.get("acts")
    if not acts:
        return None
    dt = np.float16 if save_dtype == "float16" else np.float32
    arrays = {}
    for split in ("cal", "eval"):
        for k in ("0", "3"):
            for L in layers:
                rows = acts[split][k][L]
                if rows:
                    arrays[f"{split}_{k}shot_L{L}"] = np.asarray(rows, np.float32).astype(dt)
            if acts[split][k][layers[0]]:
                arrays[f"{split}_{k}shot_correct"] = np.asarray(partial["ok"][split][k], bool)
    if not arrays:
        return None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "activations_partial.npz", **arrays)
    return "activations_partial.npz"


def write_receipt(out_dir, receipt, files=("activations.npz", "metadata.json")):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True, default=str))
    names = [f for f in (*files, "receipt.json") if (out / f).exists()]
    (out / "SHA256SUMS").write_text("".join(f"{sha256_file(out / n)}  {n}\n" for n in names))


def run(args, backend=None):
    layers = sorted(set(args.layers))
    ds = load_dataset(args.facts)
    synth = bool(args.dry_run_synthetic)
    if synth:
        backend = backend or SyntheticBackend(layers, cost_seconds=args.synthetic_cost_seconds, seed=args.seed)
        guard = Guard(args.max_g4_hours, clock=backend.clock)
        tok = None
    else:
        guard = Guard(args.max_g4_hours)
        backend = backend or LiveBackend(args.model, layers, args.max_new_tokens)
        tok = backend.tok
    prompts, tmpl_sha = build_prompts(ds, tok)
    receipt = {"schema": SCHEMA, "mode": "synthetic" if synth else "live", "synthetic_fixture": synth,
               "real_model_activations": not synth, "model": None if synth else args.model, "layers": layers,
               "eos_token_ids": EOS_IDS, "stop_token_ids": getattr(backend, "stop_ids", EOS_IDS), "max_new_tokens": args.max_new_tokens, "g4_hours_cap": G4H_CAP,
               "dataset_sha256": ds["sha256"], "prompt_template_sha256": tmpl_sha,
               "template_kind": template_kind(tok),
               "live_status": _screen().LIVE_STATUS if synth else "LIVE_CAPTURE_COMPLETE"}
    result = None
    partial = {}
    try:
        result = run_screen(backend, ds, prompts, layers, intervene_layers=args.intervene_layers,
                            guard=guard, seed=args.seed, partial=partial)
        screens = {str(L): v for L, v in result["per_layer"].items()}
        primary = result["intervene_layers"][0]
        receipt.update(status="COMPLETE", intervene_layers=result["intervene_layers"], primary_layer=primary,
                       calibration_relative_residual={str(k): v for k, v in result["residual"].items()},
                       n_icl_correct_cal=int(result["icl_correct_cal"].sum()),
                       baseline_accuracy=result["baseline_accuracy"], per_layer=screens,
                       passed=bool(screens[str(primary)]["screen"]["passed"]) and not synth,
                       screen_gate_passed=bool(screens[str(primary)]["screen"]["passed"]))
    except BudgetExceeded as exc:
        receipt.update(status="ABORTED_WALLCLOCK_GUARD", error=str(exc), passed=False, screen_gate_passed=False)
        pf = write_partial(args.out_dir, partial, layers, args.save_dtype)
        if pf:
            receipt["partial_activations"] = pf
    except RuntimeError as exc:
        receipt.update(status="FAILED", error=str(exc), passed=False, screen_gate_passed=False)
    receipt["g4_hours_spent"] = guard.elapsed() / 3600.0
    receipt["g4_hours_cap_respected"] = receipt["g4_hours_spent"] <= G4H_CAP + 1e-9
    if result is not None:
        write_outputs(args.out_dir, result, receipt, layers, args.save_dtype)
    write_receipt(args.out_dir, receipt, files=("activations.npz", "activations_partial.npz", "metadata.json"))
    _log(f"status={receipt['status']} g4h={receipt['g4_hours_spent']:.4f} passed={receipt['passed']}")
    return receipt


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--facts", default=str(DEFAULT_FACTS))
    p.add_argument("--out-dir", default="platonic_capture_out")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--layers", type=int, nargs="+", default=DEFAULT_LAYERS)
    p.add_argument("--intervene-layers", type=int, nargs="+", default=None,
                   help="default: single layer with lowest calibration-only Procrustes residual")
    p.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--max-g4-hours", type=float, default=G4H_CAP)
    p.add_argument("--save-dtype", choices=("float16", "float32"), default="float16")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run-synthetic", action="store_true")
    p.add_argument("--synthetic-cost-seconds", type=float, default=0.0, help="virtual seconds per synthetic forward")
    return p.parse_args(argv)


def main(argv=None):
    receipt = run(parse_args(argv))
    return 0 if receipt["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    sys.exit(main())
