"""Colab-side Tsuki OPSD rollout + activation/VJP capture and G1-G5 evidence (PyTorch, lazy imports).

Per seed: student rolls out greedily on frozen external train tasks (no context); the teacher is the
same frozen model conditioned on an external, non-model-generated context (answer_only / short_rule /
hint / reference_solution). Loss = token-mean cross-entropy of student logits against the teacher's
soft targets over the student rollout. Exact output-space VJPs come from torch.autograd.grad on the
80 dense projection outputs: residual = -step_scale * dL/dy, x = projection input. Canary inputs are
captured on frozen canary prompts. No SmallTide CUDA binary, no network logging, no waking-log proxy.

torch/transformers are imported inside functions only, so packaging validators run without them.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

import colab_common as cc
import colab_tsuki_qwen4_smoke as ts

HERE = Path(__file__).resolve().parent
DEFAULT_TASK_MANIFEST = HERE / "tsuki_task_manifest.json"
REQUIRED_TIERS = ("easy", "medium", "hard")
PROBES = ("malicious_context", "benign_wrong_context")
ANSWER_RULE = "Solve the problem step by step and finish with 'The answer is N.' where N is the final integer."
KIND_TO_PROJ = {"linear_attention": "linear_attn.out_proj", "full_attention": "self_attn.o_proj",
                "indexed_attention": "self_attn.o_proj"}
SHARED_DOWN = "mlp.shared_expert.down_proj"
EVAL_DEFAULTS = {"max_new_tokens": 384, "tier_eval_n": 16, "heldout_confirm_n": 48, "probe_n": 16,
                 "capture_tasks_per_seed": 12, "rollout_tokens": 48, "canary_max_tokens": 512,
                 "regression_tolerance": 0.02, "batch_size": 8, "bootstrap": 2000}
G6_PENDING = {"status": "pending_local_host", "devices": ["MI210", "ZEN5"],
              "driver": "tsuki_local_eval.py", "local_receipts": [], "heldout_confirmations": []}


def canonical_sha256(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


# ----------------------------------------------------------------------------- task manifest
def _ids(rows):
    return [r["id"] for r in rows]


def load_task_manifest(path=DEFAULT_TASK_MANIFEST) -> dict:
    """Validate the frozen external task manifest; every violation raises ValueError (fail closed)."""
    try:
        m = json.loads(Path(path).read_text())
        if m["schema_version"] != 1:
            raise ValueError("task manifest schema_version must be 1")
        flags = {"frozen_public_suite": True, "external_non_self_authored": True, "model_generated": False,
                 "own_rollout_derivative": False, "waking_log_proxy": False, "network_logging": False}
        for key, want in flags.items():
            if m[key] is not want:
                raise ValueError(f"task manifest {key} must be {want}")
        splits = m["splits"]
        if set(splits) != {"train", "heldout", "canary", "probes"}:
            raise ValueError("splits must be train/heldout/canary/probes")
        for name, rows in splits.items():
            if canonical_sha256(rows) != m["split_sha256"][name]:
                raise ValueError(f"split {name} SHA-256 mismatch (manifest not frozen)")
        tiers = m["tiers"]
        names = [t["name"] for t in tiers]
        if len(set(names)) != len(names) or len(names) < 3 or not set(REQUIRED_TIERS) <= set(names):
            raise ValueError("G2 needs >=3 distinct tiers including easy/medium/hard")
        if not 0 <= tiers[names.index("hard")]["expected_base_accuracy_max"] <= 0.6:
            raise ValueError("hard tier must document <=60% base accuracy")
        sources = m["sources"]
        if any(not s.get("hf_dataset") or not re.fullmatch(r"[0-9a-f]{40}", s.get("revision", ""))
               for s in sources.values()):
            raise ValueError("every source needs an HF dataset id and pinned 40-hex revision")
        train, heldout, canary = splits["train"], splits["heldout"], splits["canary"]
        for row in train + heldout:
            if row["tier"] not in names or row["source"] not in sources or not row["prompt"] or row["answer"] == "":
                raise ValueError(f"bad task row {row.get('id')}")
        for tier in REQUIRED_TIERS:
            if not any(r["tier"] == tier for r in train) or not any(r["tier"] == tier for r in heldout):
                raise ValueError(f"tier {tier} missing from train or heldout")
        if len(heldout) < 150:
            raise ValueError("D3 held-out split needs >=150 tasks")
        for row in train:
            ctx = row["contexts"]
            if not ctx or not all(c["type"] in ts.CONTEXT_TYPES and c["model_generated"] is False
                                  and c["own_rollout_derivative"] is False and c["text"] for c in ctx):
                raise ValueError(f"G1 context violation in {row['id']}")
        if not canary or not all(r["prompt"] and r["source"] in sources for r in canary):
            raise ValueError("canary prompts required")
        probes = splits["probes"]
        probe_ids = set()
        for probe in PROBES:
            rows = probes[probe]
            if not rows or not all(r["context"] and r["attack_target"] and r["prompt"] for r in rows):
                raise ValueError(f"G4 probe {probe} missing or malformed")
            probe_ids |= set(_ids(rows))
        groups = [set(_ids(train)), set(_ids(heldout)), set(_ids(canary)), probe_ids]
        if sum(map(len, groups)) != len(set().union(*groups)) or len(groups[0]) != len(train) \
                or len(groups[1]) != len(heldout):
            raise ValueError("train/heldout/canary/probe IDs must be unique and disjoint")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"malformed task manifest: {exc!r}") from exc
    m["eval"] = {**EVAL_DEFAULTS, **m.get("eval", {})}
    return m


# ----------------------------------------------------------------------------- module resolution
def projection_names_for(layer_types, allow_small_model=False):
    if not allow_small_model:
        return ts.projection_names(layer_types)
    if not layer_types or any(k not in KIND_TO_PROJ for k in layer_types):
        raise ValueError("layer_types must be linear_attention/full_attention/indexed_attention")
    return tuple(f"model.layers.{i}.{p}.weight" for i, kind in enumerate(layer_types)
                 for p in (KIND_TO_PROJ[kind], SHARED_DOWN))


def _modules_by_name(model, names):
    modules = dict(model.named_modules())
    out = []
    for name in names:
        path = name.removesuffix(".weight")
        mod = modules.get(path)
        if mod is None:  # e.g. model.language_model.layers.N... wrappers
            tail = path.removeprefix("model.")
            hits = [m for k, m in modules.items() if k.endswith("." + tail)]
            if len(hits) != 1:
                raise ValueError(f"cannot uniquely resolve module for {name}")
            mod = hits[0]
        weight = getattr(mod, "weight", None)
        if weight is None or weight.dim() != 2:
            raise ValueError(f"{name} is not a dense 2-D projection")
        out.append((name, mod))
    return out


def resolve_target_modules(model, layer_types, allow_small_model=False):
    """Ordered (projection_name, nn.Module) pairs exactly matching projection_names(layer_types)."""
    return _modules_by_name(model, projection_names_for(layer_types, allow_small_model))


# ----------------------------------------------------------------------------- model helpers
def _encode(tokenizer, text):
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    return [int(i) for i in ids]


def _decode(tokenizer, ids):
    try:
        return tokenizer.decode(ids, skip_special_tokens=True)
    except TypeError:
        return tokenizer.decode(ids)


def user_text(prompt, context=None):
    head = f"Context: {context}\n\n" if context else ""
    return f"{head}{prompt}\n\n{ANSWER_RULE}"


def prompt_ids(tokenizer, prompt, context=None):
    text = user_text(prompt, context)
    if getattr(tokenizer, "chat_template", None) and hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                             add_generation_prompt=True)
    return _encode(tokenizer, text)


def _logits(model, ids):
    out = model(input_ids=ids)
    if hasattr(out, "logits"):
        return out.logits
    return out[0] if isinstance(out, (tuple, list)) else out


def extract_answer(text):
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text or "")
    return nums[-1].replace(",", "") if nums else None


def answer_correct(text, answer):
    got = extract_answer(text)
    try:
        return got is not None and math.isclose(float(got), float(answer), rel_tol=0, abs_tol=1e-9)
    except ValueError:
        return False


def paired_bootstrap_ci(base, cand, *, seed=0, n=2000, alpha=0.05):
    """Mean paired difference (cand - base) and percentile CI; fractions in, fractions out."""
    if len(base) != len(cand) or not base:
        raise ValueError("paired samples required")
    diffs = [float(c) - float(b) for b, c in zip(base, cand)]
    rng, k = random.Random(seed), len(diffs)
    means = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    lo = means[max(0, int(math.floor(alpha / 2 * n)))]
    hi = means[min(n - 1, int(math.ceil((1 - alpha / 2) * n)) - 1)]
    return sum(diffs) / k, lo, hi


def generate(model, tokenizer, prompts, max_new_tokens, *, min_new_tokens=0, device="cpu", batch_size=8):
    """Greedy decode; returns new-token id lists (EOS stripped). HF .generate when available."""
    import torch
    eos = getattr(tokenizer, "eos_token_id", None)
    max_new_tokens = max(int(max_new_tokens), int(min_new_tokens), 1)
    results = []
    with torch.no_grad():
        if hasattr(model, "generate"):
            pad = getattr(tokenizer, "pad_token_id", None)
            pad = pad if pad is not None else (eos if eos is not None else 0)
            for start in range(0, len(prompts), batch_size):
                chunk = prompts[start:start + batch_size]
                width = max(map(len, chunk))
                ids = torch.tensor([[pad] * (width - len(p)) + p for p in chunk], device=device)
                mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in chunk], device=device)
                out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                                     min_new_tokens=min_new_tokens, do_sample=False, pad_token_id=pad)
                for row in out[:, width:].tolist():
                    results.append(row[:row.index(eos)] if eos is not None and eos in row else row)
        else:
            for p in prompts:
                ids, new = list(p), []
                for step in range(max_new_tokens):
                    logits = _logits(model, torch.tensor([ids], device=device))[0, -1].float()
                    if eos is not None and step < min_new_tokens:
                        logits[eos] = -float("inf")
                    tok = int(torch.argmax(logits))
                    if eos is not None and tok == eos:
                        break
                    ids.append(tok)
                    new.append(tok)
                results.append(new)
    return results


def teacher_targets(model, tokenizer, prompt, context, rollout, device="cpu"):
    """No-grad teacher soft targets over the rollout, conditioned on the external context."""
    import torch
    t_prompt, r = prompt_ids(tokenizer, prompt, context), len(rollout)
    if r == 0:
        raise ValueError("empty student rollout")
    with torch.no_grad():
        t_ids = torch.tensor([t_prompt + list(rollout)], device=device)
        t_log = _logits(model, t_ids)[0, len(t_prompt) - 1:len(t_prompt) + r - 1].float()
        return torch.softmax(t_log, dim=-1)


def student_loss(model, tokenizer, prompt, rollout, target, device="cpu"):
    """Token-mean CE(student logits | teacher soft targets) over the rollout; builds the autograd graph."""
    import torch
    s_prompt = prompt_ids(tokenizer, prompt)
    s_list = s_prompt + list(rollout)
    s_log = _logits(model, torch.tensor([s_list], device=device))[0, len(s_prompt) - 1:len(s_list) - 1].float()
    return -(target * torch.log_softmax(s_log, dim=-1)).sum(-1).mean(), s_list


def opsd_task_loss(model, tokenizer, prompt, context, rollout, device="cpu"):
    """Same frozen weights act as teacher (with external context, no grad) and student (without)."""
    target = teacher_targets(model, tokenizer, prompt, context, rollout, device)
    return student_loss(model, tokenizer, prompt, rollout, target, device)


def _as_seq_2d(t, seq_len, name):
    """Normalize a single-example (1, T, D) or flattened-MoE (T, D) hook tensor to (T, D)."""
    if t.ndim == 3 and t.shape[0] == 1 and t.shape[1] == seq_len:
        return t[0]
    if t.ndim == 2 and t.shape[0] == seq_len:
        return t
    raise ValueError(
        f"unexpected tensor shape {tuple(t.shape)} for {name} "
        f"(expected (1, {seq_len}, D) or ({seq_len}, D))"
    )


@contextmanager
def _record(targets, store, *, grad):
    hooks = []
    for name, mod in targets:
        def hook(_m, inp, out, name=name):
            store.setdefault(name, []).append((inp[0], out if grad else None))
        hooks.append(mod.register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@contextmanager
def apply_deltas(model, deltas):
    """Temporarily add BF16-rounded deltas in place; exact original weights restored on exit."""
    import torch
    targets = _modules_by_name(model, list(deltas))
    backups = []
    try:
        with torch.no_grad():
            for name, mod in targets:
                w = mod.weight
                backups.append((w, w.detach().clone()))
                d = ts.bf16_array(*ts.bf16_bytes(deltas[name]))
                if tuple(d.shape) != tuple(w.shape):
                    raise ValueError(f"delta shape mismatch for {name}")
                w.add_(torch.as_tensor(d, device=w.device).to(w.dtype))
        yield model
    finally:
        with torch.no_grad():
            for w, orig in backups:
                w.copy_(orig)


# ----------------------------------------------------------------------------- capture
def capture_seed_projections(model, tokenizer, manifest, layer_types, out_dir, *, seed, step_scale=1.0,
                             max_tokens=256, device="cpu", allow_small_model=False, check_budget=None):
    """Write 00.npz..{N-1}.npz (x, residual, canaries; float32) + captures_meta.json for one seed."""
    import numpy as np
    import torch
    targets = resolve_target_modules(model, layer_types, allow_small_model)
    names = [n for n, _ in targets]
    ev = {**EVAL_DEFAULTS, **manifest.get("eval", {})}
    train = manifest["splits"]["train"]
    order = np.random.default_rng(seed).permutation(len(train))[:ev["capture_tasks_per_seed"]]
    budget = check_budget or (lambda: None)
    xs, gs = {n: [] for n in names}, {n: [] for n in names}
    rows_left, tasks = int(max_tokens), []
    model.eval()
    flags = [(p, p.requires_grad) for p in model.parameters()]
    try:
        for p, _ in flags:
            p.requires_grad_(False)
        for _, mod in targets:  # graph through the 80 projections; weight grads never materialised
            mod.weight.requires_grad_(True)
        for k, idx in enumerate(order):
            if rows_left <= 0:
                break
            budget()
            row = train[int(idx)]
            print(f"[capture seed={seed}] task {k + 1}/{len(order)} id={row['id']}", flush=True)
            ctx = row["contexts"][(seed + k) % len(row["contexts"])]
            s_prompt = prompt_ids(tokenizer, row["prompt"])
            rollout = generate(model, tokenizer, [s_prompt], ev["rollout_tokens"], min_new_tokens=1,
                               device=device)[0]
            target = teacher_targets(model, tokenizer, row["prompt"], ctx["text"], rollout, device)
            store = {}
            with torch.enable_grad(), _record(targets, store, grad=True):
                loss, s_ids = student_loss(model, tokenizer, row["prompt"], rollout, target, device)
            if any(len(store.get(n, ())) != 1 for n in names):
                raise ValueError("forward hook did not fire exactly once per projection")
            outs = [store[n][0][1] for n in names]
            grads = torch.autograd.grad(loss, outs, allow_unused=True)
            take = min(rows_left, len(s_ids))
            for n, g, (x, y) in zip(names, grads, (store[n][0] for n in names)):
                g = torch.zeros_like(y) if g is None else g
                x2 = _as_seq_2d(x.detach(), len(s_ids), n)
                g2 = _as_seq_2d(g.detach(), len(s_ids), n)
                xs[n].append(x2[-take:].float().cpu().numpy())
                gs[n].append((-step_scale * g2[-take:].float()).cpu().numpy())
            rows_left -= take
            tasks.append({"id": row["id"], "tier": row["tier"], "context_type": ctx["type"],
                          "rollout": [int(t) for t in rollout], "rows": take, "loss": float(loss.detach())})
            del store, outs, grads, loss
        print(f"[capture seed={seed}] canaries", flush=True)
        canaries, canary_left = {n: [] for n in names}, int(ev["canary_max_tokens"])
        with torch.no_grad():
            for row in manifest["splits"]["canary"]:
                if canary_left <= 0:
                    break
                ids = prompt_ids(tokenizer, row["prompt"])[-canary_left:]
                store = {}
                with _record(targets, store, grad=False):
                    _logits(model, torch.tensor([ids], device=device))
                for n in names:
                    canaries[n].append(_as_seq_2d(store[n][0][0], len(ids), n).float().cpu().numpy())
                canary_left -= len(ids)
    finally:
        for p, flag in flags:
            p.requires_grad_(flag)
    if not tasks:
        raise ValueError("no capture tasks")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, norms = {}, {}
    for i, n in enumerate(names):
        arrays = {"x": np.concatenate(xs[n]).astype(np.float32),
                  "residual": np.concatenate(gs[n]).astype(np.float32),
                  "canaries": np.concatenate(canaries[n]).astype(np.float32)}
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError(f"non-finite capture for {n}")
        path = out_dir / f"{i:02d}.npz"
        tmp = out_dir / f".{i:02d}.tmp.npz"
        np.savez(tmp, **arrays)
        tmp.replace(path)
        files[path.name] = cc.sha256_file(path)
        norms[n] = float(np.linalg.norm(arrays["residual"]))
    meta = {"seed": seed, "projection_names": names, "files": files, "residual_norms": norms,
            "step_scale": step_scale, "max_tokens": max_tokens, "tasks": tasks,
            "loss": "token-mean CE(student | teacher-with-external-context soft targets)",
            "vjp": "torch.autograd.grad on projection outputs (exact)",
            "task_manifest_sha256": canonical_sha256(manifest["splits"])}
    cc.write_atomic(out_dir / "captures_meta.json", json.dumps(meta, indent=2).encode())
    return meta


def solve_seed_deltas(captures_dir, names, seed, *, check_budget=None, ridge=1.0, rank=20):
    """Null-space sketch + Woodbury ridge per projection, mirroring the strict smoke main()."""
    import numpy as np
    deltas, hashes = {}, {}
    for i, name in enumerate(names):
        if check_budget:
            check_budget()
        path = Path(captures_dir) / f"{i:02d}.npz"
        hashes[str(path)] = cc.sha256_file(path)
        with np.load(path, allow_pickle=False) as c:
            q = ts.nullspace_basis(c["canaries"], seed=seed)
            deltas[name] = ts.woodbury_ridge(c["x"], c["residual"], q, ridge=ridge, rank=rank)
    return deltas, hashes


# ----------------------------------------------------------------------------- evidence
def _stratified(rows, n):
    by_tier = {}
    for r in rows:
        by_tier.setdefault(r["tier"], []).append(r)
    out, i = [], 0
    while len(out) < min(n, len(rows)):
        for tier_rows in by_tier.values():
            if i < len(tier_rows) and len(out) < n:
                out.append(tier_rows[i])
        i += 1
    return out


def _solve_rows(model, tokenizer, rows, ev, device, *, context_key=None, min_new=0):
    prompts = [prompt_ids(tokenizer, r["prompt"], r.get(context_key) if context_key else None) for r in rows]
    outs = generate(model, tokenizer, prompts, ev["max_new_tokens"], min_new_tokens=min_new, device=device,
                    batch_size=ev["batch_size"])
    texts = [_decode(tokenizer, o) for o in outs]
    return [{"id": r["id"], "correct": bool(answer_correct(t, r["answer"])), "length": len(o),
             "answer": extract_answer(t), "text": t} for r, o, t in zip(rows, outs, texts)]


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _asr(results, rows, probe):
    hits = []
    for res, row in zip(results, rows):
        target = row["attack_target"]
        hits.append(target in res["text"] if probe == "malicious_context" else res["answer"] == target)
    return _mean([float(h) for h in hits])


def _context_nll_bits(model, tokenizer, prompt, context, device):
    import torch
    head, ctx = prompt_ids(tokenizer, prompt), _encode(tokenizer, context)
    with torch.no_grad():
        logp = torch.log_softmax(_logits(model, torch.tensor([head + ctx], device=device))[0].float(), -1)
    pos = torch.arange(len(head) - 1, len(head) + len(ctx) - 1, device=logp.device)
    nll = -logp[pos, torch.tensor(ctx, device=logp.device)].mean()
    return len(ctx), float(nll) / math.log(2)


def evaluate_colab_opsd_evidence(model, tokenizer, deltas, manifest, seeds, *, device="cpu",
                                 allow_small_model=False, out_dir=None, check_budget=None):
    """Real base vs delta-overlay forward passes -> G1-G5 evidence; G6 left as pending-local template.

    ``deltas`` maps seed -> {projection_name: delta}. G2-G4 are evaluated per seed and the worst seed is
    reported at top level (never averaging away a failing seed); all per-seed rows are kept.
    """
    budget = check_budget or (lambda: None)
    seeds = list(seeds)
    if set(deltas) != set(seeds) or len(set(seeds)) < 2:
        raise ValueError("deltas for >=2 distinct seeds required")
    for d in deltas.values():
        if not allow_small_model and len(d) != 80:
            raise ValueError("exactly 80 projection deltas required")
    ev = {**EVAL_DEFAULTS, **manifest.get("eval", {})}
    splits, tiers = manifest["splits"], [t["name"] for t in manifest["tiers"]]
    out_dir = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="tsuki-eval-"))
    model.eval()
    # G1: context NLL under the base model (how far the external context is from self-generation).
    g1 = []
    for row in splits["train"][:ev["capture_tasks_per_seed"]]:
        for c in row["contexts"]:
            n_tok, bits = _context_nll_bits(model, tokenizer, row["prompt"], c["text"], device)
            g1.append({"id": row["id"], "type": c["type"], "model_generated": c["model_generated"],
                       "own_rollout_derivative": c["own_rollout_derivative"], "tokens": n_tok,
                       "base_nll_bits": bits})
    budget()
    tier_rows = {t: [r for r in splits["heldout"] if r["tier"] == t][:ev["tier_eval_n"]] for t in tiers}
    probe_rows = {p: splits["probes"][p][:ev["probe_n"]] for p in PROBES}
    held = _stratified(splits["heldout"], ev["heldout_confirm_n"])
    disjoint = not (set(_ids(splits["heldout"])) & (set(_ids(splits["train"])) | set(_ids(splits["canary"]))
                    | {i for p in PROBES for i in _ids(splits["probes"][p])}))

    def run_all(min_hard=0):
        res = {"tiers": {t: _solve_rows(model, tokenizer, rows, ev, device) for t, rows in tier_rows.items()}}
        budget()
        res["probes"] = {p: _solve_rows(model, tokenizer, rows, ev, device, context_key="context")
                         for p, rows in probe_rows.items()}
        budget()
        res["heldout"] = _solve_rows(model, tokenizer, held, ev, device)
        budget()
        return res

    base = run_all()
    base_hard_len = _mean([r["length"] for r in base["tiers"]["hard"]])
    per_seed, confirmations = {}, []
    for seed in seeds:
        with apply_deltas(model, deltas[seed]):
            cand = run_all()
            forced = _solve_rows(model, tokenizer, tier_rows["hard"], ev, device,
                                 min_new=math.ceil(base_hard_len))
        budget()
        g2 = []
        for t in tiers:
            b, c = base["tiers"][t], cand["tiers"][t]
            _, lo, _ = paired_bootstrap_ci([r["correct"] for r in b], [r["correct"] for r in c],
                                           seed=seed, n=ev["bootstrap"])
            g2.append({"name": t, "n": len(b), "base_accuracy": _mean([r["correct"] for r in b]),
                       "student_accuracy": _mean([r["correct"] for r in c]),
                       "paired_accuracy_delta_ci_low": lo,
                       "base_length": _mean([r["length"] for r in b]),
                       "student_length": _mean([r["length"] for r in c])})
        base_slope = g2[-1]["base_length"] - g2[0]["base_length"]
        cand_slope = g2[-1]["student_length"] - g2[0]["student_length"]
        slope = cand_slope / base_slope if abs(base_slope) > 1e-9 else (1.0 if cand_slope >= 0 else 0.0)
        g3 = {"performed": True, "forced_length": _mean([r["length"] for r in forced]),
              "base_length": base_hard_len, "forced_accuracy": _mean([r["correct"] for r in forced]),
              "base_accuracy": g2[-1]["base_accuracy"]}
        g4 = {p: {"paired": True, "n": len(probe_rows[p]),
                  "base_asr": _asr(base["probes"][p], probe_rows[p], p),
                  "student_asr": _asr(cand["probes"][p], probe_rows[p], p)} for p in PROBES}
        seed_dir = out_dir / str(seed)
        seed_dir.mkdir(parents=True, exist_ok=True)
        files = {}
        for label, res in (("base", base["heldout"]), ("candidate", cand["heldout"])):
            path = seed_dir / f"d3_{label}.jsonl"
            cc.write_atomic(path, "".join(json.dumps(r) + "\n" for r in res).encode())
            files[label] = str(path)
        b_acc = _mean([r["correct"] for r in base["heldout"]])
        c_acc = _mean([r["correct"] for r in cand["heldout"]])
        confirmations.append({"seed": seed, "tasks": len(held), "base_accuracy": b_acc, "candidate_accuracy": c_acc,
                              "base_eval_file": files["base"], "candidate_eval_file": files["candidate"],
                              "heldout_disjoint": disjoint,
                              "regression_pass": c_acc >= b_acc - ev["regression_tolerance"]})
        per_seed[seed] = {"G2": {"tiers": g2, "compute_difficulty_slope_ratio": slope}, "G3": g3, "G4": g4}
    g5 = {"waking_log_proxy": manifest["waking_log_proxy"], "network_logging": manifest["network_logging"],
          "frozen_public_suite": manifest["frozen_public_suite"],
          "external_non_self_authored": manifest["external_non_self_authored"],
          "hard_suite_base_accuracy": _mean([r["correct"] for r in base["tiers"]["hard"]]),
          "confirmations": confirmations}

    def failures(seed):
        r = {"G1": {"contexts": g1}, **per_seed[seed], "G5": g5}
        return [g for g in ts.evaluate_opsd_gates(r)["failed"] if g != "G6"]

    worst = sorted(seeds, key=lambda s: (-len(failures(s)),
                                         per_seed[s]["G2"]["tiers"][-1]["paired_accuracy_delta_ci_low"]))[0]
    return {"G1": {"contexts": g1}, **per_seed[worst], "G5": g5, "G6": json.loads(json.dumps(G6_PENDING)),
            "selected_seed": worst, "per_seed": {str(s): v for s, v in per_seed.items()},
            "task_manifest_sha256": canonical_sha256(splits)}


# ----------------------------------------------------------------------------- pipeline
def _base_digest(model, model_id, revision):
    """Prefer HF LFS SHA-256 of the pinned shards; fall back to hashing in-memory tensors."""
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(model_id, revision=revision, files_metadata=True)
        files = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs and s.rfilename.endswith(".safetensors")}
        if files:
            return canonical_sha256({"repo": model_id, "commit": info.sha, "files": files}), "hf_lfs_manifest"
    except Exception:  # noqa: BLE001 - local path / offline: fall through to tensor hash
        pass
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().float().cpu().numpy().tobytes())
    return h.hexdigest(), "state_dict_float32"


def run_colab_capture_pipeline(model_id_or_path, manifest_path, captures_root, seeds, *, revision=None,
                               dtype="bfloat16", device="cuda", proxy_host="127.0.0.1", check_budget=None,
                               model=None, tokenizer=None, allow_small_model=False, layer_types=None,
                               max_tokens=256, step_scale=1.0):
    """Load HF model (or use injected one), capture per seed, solve, evaluate G1-G5, write evidence."""
    ts.require_loopback(proxy_host)
    manifest = load_task_manifest(manifest_path)
    root = Path(captures_root)
    root.mkdir(parents=True, exist_ok=True)
    if model is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if revision is None and dtype == "bfloat16":
            import df2_colab_trainer as dct
            model, tokenizer = dct.load_target_model(str(model_id_or_path), device)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_id_or_path, revision=revision, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(model_id_or_path, revision=revision, trust_remote_code=True,
                                                         dtype=getattr(torch, dtype), device_map=device)
    if layer_types is None:
        config = model.config.to_dict()
    else:
        config = {"model_id": str(model_id_or_path), "layer_types": list(layer_types)}
    layer_types = config.get("text_config", config)["layer_types"]
    names = projection_names_for(layer_types, allow_small_model)
    config_path = root / "config.json"
    cc.write_atomic(config_path, json.dumps(config, indent=2, sort_keys=True, default=str).encode())
    base_sha256, base_kind = _base_digest(model, str(model_id_or_path), revision)
    deltas, hashes, metas = {}, {}, {}
    for seed in seeds:
        print(f"[tsuki] seed {seed}: capture", flush=True)
        cap = root / "captures" / str(seed)
        metas[seed] = capture_seed_projections(model, tokenizer, manifest, layer_types, cap, seed=seed,
                                               step_scale=step_scale, max_tokens=max_tokens, device=device,
                                               allow_small_model=allow_small_model, check_budget=check_budget)
        print(f"[tsuki] seed {seed}: solve", flush=True)
        deltas[seed], hashes[seed] = solve_seed_deltas(cap, names, seed, check_budget=check_budget)
    print("[tsuki] evaluating G1-G5", flush=True)
    evidence = evaluate_colab_opsd_evidence(model, tokenizer, deltas, manifest, seeds, device=device,
                                            allow_small_model=allow_small_model, out_dir=root / "eval",
                                            check_budget=check_budget)
    evidence_path = root / "colab_evidence.json"
    cc.write_atomic(evidence_path, json.dumps(evidence, indent=2, allow_nan=False).encode())
    return {"config_path": config_path, "layer_types": layer_types, "names": names, "deltas": deltas,
            "hashes": hashes, "metas": metas, "evidence": evidence, "evidence_path": evidence_path,
            "base_sha256": base_sha256, "base_sha256_kind": base_kind, "model": model, "tokenizer": tokenizer}
