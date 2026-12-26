"""Frozen Qwen3 loop-adapter smoke. Plan and analysis helpers need only Python."""
import argparse
from collections import Counter
import hashlib
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

JOB = "COLAB-LOOP-ADAPTER-INCUMBENT-1"
MODEL = "Qwen/Qwen3-1.7B"
RECEIPT = "LOOP-ADAPTER-INCUMBENT-1.json"
EXPORT = "loop_adapter.safetensors"
ARCHIVE = Path("/content/w7_t5_loop_adapter_out.tar.gz")
GO = "GO_MI210_TRANSFER"
STOP = "STOP_NO_TRANSFER"
WALL_SECONDS = 3600
# Reserve a conservative project accounting envelope for the single GPU.
G4_PER_WALL_HOUR = 10.0
CONFIG = {
    "frozen_backbone": True,
    "max_adapter_mb": 300.0,
    "budget_cap_g4_hours": 10.0,
    "growth_schedule": (2, 4),
    "rho": 0.25,
    "depth_weighting": "exponential",
    "gamma": 1.5,
    "invariance_probes": (1, 2, 4),  # Multiples of R.
}
DEPTHS = (0, 1, 2, 4, 8)
STEPS = 64
EVAL_ITEMS = 100


def validate_loop_adapter_config(cfg):
    """Raise ValueError for configurations outside the smoke contract."""
    if cfg.get("frozen_backbone") is not True:
        raise ValueError("A frozen backbone is mandatory. Full-backbone pretraining is refused.")
    for key, limit in (("max_adapter_mb", 300.0), ("budget_cap_g4_hours", 10.0)):
        if not 0 < cfg.get(key, math.inf) <= limit:
            raise ValueError(f"{key} must be in (0, {limit}]")
    if tuple(cfg.get("growth_schedule", ())) != (2, 4) or not 0.1 < cfg.get("rho", 0) < 0.4:
        raise ValueError("Expected late 2 to 4 growth with rho in (0.1, 0.4)")
    gamma = cfg.get("gamma", 0)
    if cfg.get("depth_weighting") != "exponential" or not math.isfinite(gamma) or gamma <= 1:
        raise ValueError("Expected strictly increasing exponential depth weights")
    if tuple(cfg.get("invariance_probes", ())) != (1, 2, 4):
        raise ValueError("Expected R/2R/4R invariance probes")


def boundary_operator_bo_stdlib(h, e, alpha=0.5, eps=1e-6):
    if not len(h) or len(h) != len(e) or eps <= 0:
        raise ValueError("BO needs equal nonempty vectors and positive epsilon")
    mixed = [x + alpha * y for x, y in zip(h, e)]
    rms = math.sqrt(math.fsum(x * x for x in mixed) / len(mixed) + eps)
    return [x / rms for x in mixed]


def scalar_delta_update_stdlib(h, delta_h, gate_scalar):
    if not len(h) or len(h) != len(delta_h):
        raise ValueError("Delta update needs equal nonempty vectors")
    exp = math.exp(-abs(gate_scalar))
    gate = 1 / (1 + exp) if gate_scalar >= 0 else exp / (1 + exp)
    return [x + gate * delta for x, delta in zip(h, delta_h)]


def exponential_depth_weights(n_loops, gamma=1.5):
    if n_loops < 1 or not math.isfinite(gamma) or gamma <= 1:
        raise ValueError("Expected positive loop count and finite gamma > 1")
    weights = [gamma ** (i - n_loops + 1) for i in range(n_loops)]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def _dot(left, right):
    return math.fsum(x * y for x, y in zip(left, right))


def probe_trajectory_smoothness_and_vq_collapse(
    loop_hidden_states, min_effective_codes_ratio=0.15, max_step_jump_ratio=5.0,
):
    """Estimate code occupancy with fixed 1/8-unit coordinate quantization.

    Effective rank is the centered participation ratio. Step ratios compare
    consecutive delta norms, with the largest allowed increase configurable.
    """
    states = [tuple(row) for row in loop_hidden_states]
    if len(states) < 2 or not states[0] or any(
        len(row) != len(states[0]) or not all(map(math.isfinite, row)) for row in states
    ):
        raise ValueError("Expected at least two finite, equal-width latent states")
    if not 0 < min_effective_codes_ratio <= 1 or not 1 <= max_step_jump_ratio < math.inf:
        raise ValueError("Invalid trajectory thresholds")
    hist = Counter(tuple(round(8 * x) for x in row) for row in states)
    count = len(states)
    unique_ratio = len(hist) / count
    effective_codes_ratio = count / sum(freq ** 2 for freq in hist.values())
    means = [math.fsum(col) / count for col in zip(*states)]
    centered = [tuple(x - mean for x, mean in zip(row, means)) for row in states]
    trace = math.fsum(_dot(row, row) for row in centered)
    gram_squared = math.fsum(_dot(a, b) ** 2 for a in centered for b in centered)
    rank = trace ** 2 / gram_squared if gram_squared else 0.0
    rank_ratio = min(1.0, rank / min(count - 1, len(means)))
    steps = [tuple(y - x for x, y in zip(a, b)) for a, b in zip(states, states[1:])]
    norms = [math.sqrt(_dot(step, step)) for step in steps]
    ratios = [b / max(a, 1e-12) for a, b in zip(norms, norms[1:])]
    cosines = [
        max(-1.0, min(1.0, _dot(a, b) / (na * nb))) if na and nb else 0.0
        for a, b, na, nb in zip(steps, steps[1:], norms, norms[1:])
    ]
    explosion = max(ratios, default=0.0) > max_step_jump_ratio
    # A smooth path can be low rank while still traversing many distinct codes.
    low_rank_and_concentrated = (
        rank_ratio < min_effective_codes_ratio
        and effective_codes_ratio < 2 * min_effective_codes_ratio
    )
    collapse = (
        len(hist) < 2 or min(unique_ratio, effective_codes_ratio) < min_effective_codes_ratio
        or low_rank_and_concentrated or explosion
    )
    return {
        "unique_bucket_ratio": unique_ratio,
        "effective_codes_ratio": effective_codes_ratio,
        "effective_rank": rank,
        "effective_rank_ratio": rank_ratio,
        "step_norms": norms,
        "step_norm_ratios": ratios,
        "step_cosine_similarities": cosines,
        "step_norm_explosion": explosion,
        "trajectory_smooth": not explosion and all(c >= 0 for c in cosines),
        "vq_collapse": collapse,
    }


def check_r_2r_4r_answer_invariance(preds_r, preds_2r, preds_4r, gold):
    n = len(gold)
    if not n or any(len(preds) != n for preds in (preds_r, preds_2r, preds_4r)):
        raise ValueError("Expected equally sized nonempty predictions and gold")
    acc_r, acc_2r, acc_4r = (
        sum(p is not None and p == g for p, g in zip(preds, gold)) / n
        for preds in (preds_r, preds_2r, preds_4r)
    )
    agree_r_2r = sum(a is not None and a == b for a, b in zip(preds_r, preds_2r)) / n
    agree_2r_4r = sum(a is not None and a == b for a, b in zip(preds_2r, preds_4r)) / n
    agree_all = sum(
        a is not None and a == b == c for a, b, c in zip(preds_r, preds_2r, preds_4r)
    ) / n
    candidates = [(0.25, acc_r), (0.5, acc_2r)]
    proxy_ratio = next(
        (cost for cost, acc in candidates if cost <= 0.6 and 0 < acc_4r and acc >= 0.97 * acc_4r),
        None,
    )
    return {
        "accuracy_r": acc_r,
        "accuracy_2r": acc_2r,
        "accuracy_4r": acc_4r,
        "agreement_r_2r": agree_r_2r,
        "agreement_2r_4r": agree_2r_4r,
        "answer_invariance": agree_all,
        "gpu_loop_3_compute_ratio": proxy_ratio,
        "gpu_loop_3_pass": proxy_ratio is not None,
    }


def evaluate_loop_adapter_gate(receipt):
    """Fail closed for incomplete receipts and compare all transfer depths to base."""
    base = receipt.get("base_accuracy", math.inf)
    cost = receipt.get("gpu_loop_3_compute_ratio")
    candidate_key = {0.25: "accuracy_r", 0.5: "accuracy_2r"}.get(cost)
    max_depth = receipt.get("accuracy_4r", -1)
    return GO if (
        0 < receipt.get("adapter_mb", math.inf) <= 300
        and 0 <= receipt.get("g4_hours", math.inf) <= 10
        and receipt.get("vq_collapse") is False
        and 0.90 <= receipt.get("answer_invariance", 0) <= 1
        and 0 <= base <= 1
        and all(base <= receipt.get(key, -1) <= 1 for key in (
            "accuracy_r", "accuracy_2r", "accuracy_4r",
        ))
        and receipt.get("gpu_loop_3_pass") is True
        and candidate_key is not None
        and 0 < max_depth
        and receipt.get(candidate_key, -1) >= 0.97 * max_depth
        and receipt.get("backbone_verified", True) is True
    ) else STOP


def _make_adapter(torch, hidden_size):
    nn = torch.nn
    functional = nn.functional
    width, heads = 256, 4

    class LoopLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_norm = nn.RMSNorm(width)
            self.qkv = nn.Linear(width, width * 3, bias=False)
            self.attn_out = nn.Linear(width, width, bias=False)
            self.ffn_norm = nn.RMSNorm(width)
            self.gate_up = nn.Linear(width, width * 4, bias=False)
            self.down = nn.Linear(width * 2, width, bias=False)

        def forward(self, x, mask):
            batch, tokens, _ = x.shape
            q, k, v = (
                part.reshape(batch, tokens, heads, width // heads).transpose(1, 2)
                for part in self.qkv(self.attn_norm(x)).chunk(3, dim=-1)
            )
            attended = functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=mask is None,
            )
            x = x + self.attn_out(attended.transpose(1, 2).reshape(batch, tokens, width))
            gate, up = self.gate_up(self.ffn_norm(x)).chunk(2, dim=-1)
            return x + self.down(functional.silu(gate) * up)

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(hidden_size, width, bias=False)
            self.layers = nn.ModuleList(LoopLayer() for _ in range(2))
            self.delta = nn.Linear(width, width, bias=False)
            self.delta_gate = nn.Parameter(torch.tensor(-1.0))
            self.coda = nn.Linear(width, hidden_size, bias=False)
            nn.init.normal_(self.coda.weight, std=0.001)

        def forward(self, middle, depth, padding, trace):
            embedding = self.embed(middle)
            hidden = embedding
            mask = None
            if padding is not None:
                tokens = middle.shape[1]
                causal = torch.ones(tokens, tokens, device=middle.device, dtype=torch.bool).tril()
                mask = causal & padding[:, None, None, :].bool()
            if trace is not None:
                trace.append(hidden[:, -1, :64].detach())
            for _ in range(depth):
                mixed = hidden.float() + 0.5 * embedding.float()
                x = (mixed * (mixed.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt())
                for layer in self.layers:
                    x = layer(x.to(hidden.dtype), mask)
                hidden = (
                    hidden.float() + self.delta_gate.float().sigmoid() * self.delta(x).float()
                ).to(hidden.dtype)
                if trace is not None:
                    trace.append(hidden[:, -1, :64].detach())
            return middle + self.coda(hidden - embedding)

    return Adapter()


def _backbone_sha256(model, torch):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode() + b"\0")
        digest.update(str((parameter.dtype, tuple(parameter.shape))).encode() + b"\0")
        raw = parameter.detach().contiguous().view(torch.uint8).cpu().numpy()
        digest.update(memoryview(raw))
    return digest.hexdigest()


def _answer(text):
    """Canonicalize exact numeric GSM8K answers, including commas and decimals."""
    match = re.fullmatch(r"\s*([+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+))\.?\s*", text)
    if match is None:
        return None
    from decimal import Decimal
    return Decimal(match[1].replace(",", "")).normalize()


def _prompt(question):
    return f"Question: {question}\nGive only the numerical answer.\nAnswer:"


def _run_gpu(receipt, progress):
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The smoke needs a CUDA GPU with BF16 support")
    missing = [
        requirement for module, requirement in (
            ("datasets", "datasets"), ("safetensors", "safetensors"),
            ("transformers", "transformers>=4.51"),
        ) if find_spec(module) is None
    ]
    if missing:
        progress["stage"] = "install missing Colab runtime wheels"
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--only-binary=:all:", *missing],
            check=True,
        )
    from datasets import load_dataset
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(42)
    rng = random.Random(42)
    device = torch.device("cuda:0")
    receipt["gpu"] = torch.cuda.get_device_name(device)
    progress["stage"] = "load backbone and data"
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    model = model.requires_grad_(False).eval().to(device)
    layers = model.model.layers
    middle_index = len(layers) // 2 - 1
    adapter = _make_adapter(torch, model.config.hidden_size).to(device, dtype=torch.bfloat16)
    adapter_bytes = sum(p.numel() * p.element_size() for p in adapter.state_dict().values())
    if adapter_bytes >= 250_000_000:
        raise RuntimeError("Adapter exceeds the compact BF16 smoke limit")
    receipt.update(
        adapter_tensor_bytes=adapter_bytes, adapter_mb=adapter_bytes / 1e6,
        attachment_layer=middle_index, backbone_sha256_before=_backbone_sha256(model, torch),
    )

    data = load_dataset("openai/gsm8k", "main")
    train = data["train"].shuffle(seed=42)
    test = data["test"].shuffle(seed=42).select(range(EVAL_ITEMS))
    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=3e-4)

    def forward(ids, depth, padding=None, keep=None, trace=None):
        def attach(_layer, _args, output):
            if isinstance(output, tuple):
                return (adapter(output[0], depth, padding, trace), *output[1:])
            return adapter(output, depth, padding, trace)

        hook = layers[middle_index].register_forward_hook(attach) if depth else None
        try:
            position_ids = None if padding is None else (padding.cumsum(-1) - 1).clamp_min(0)
            output = model.model(
                input_ids=ids, attention_mask=padding, position_ids=position_ids, use_cache=False,
            )
            hidden = output.last_hidden_state
            return model.lm_head(hidden if keep is None else hidden[:, keep])
        finally:
            if hook is not None:
                hook.remove()

    def training_example(row):
        prefix = tokenizer.encode(_prompt(row["question"]), add_special_tokens=False)
        answer = row["answer"].rsplit("####", 1)[-1].strip()
        target = tokenizer.encode(" " + answer, add_special_tokens=False)
        target.append(tokenizer.eos_token_id)
        ids = torch.tensor([prefix + target], device=device)
        return ids, torch.tensor(target, device=device), slice(len(prefix) - 1, -1)

    def loss(example, depth):
        ids, targets, keep = example
        logits = forward(ids, depth, keep=keep)
        return torch.nn.functional.cross_entropy(logits[0].float(), targets)

    def random_k_probe():
        with torch.no_grad():
            return [
                {"depth": depth, "loss": float(loss(training_example(train[i]), depth))}
                for i, depth in probe_cases
            ]

    probe_cases = [(STEPS + i, rng.randint(1, 4)) for i in range(8)]
    progress["stage"] = "random-K pre-training probe"
    before = random_k_probe()
    transition = round(STEPS * (1 - CONFIG["rho"]))
    training_losses = []
    for step in range(STEPS):
        depth = 2 if step < transition else 4
        progress["stage"] = f"train step {step + 1}/{STEPS} K={depth}"
        phase_step = step if depth == 2 else step - transition
        warmup = 4 if depth == 2 else 3
        optimizer.param_groups[0]["lr"] = 3e-4 * min(1.0, (phase_step + 1) / warmup)
        optimizer.zero_grad(set_to_none=True)
        example = training_example(train[step])
        weighted_loss = 0.0
        for k, weight in enumerate(exponential_depth_weights(depth, CONFIG["gamma"]), 1):
            depth_loss = loss(example, k)
            value = float(depth_loss.detach())
            if not math.isfinite(value):
                raise RuntimeError("Nonfinite training loss")
            (weight * depth_loss).backward()
            weighted_loss += weight * value
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        training_losses.append(weighted_loss)

    progress["stage"] = "verify frozen backbone and run random-K probe"
    receipt["backbone_sha256_after"] = _backbone_sha256(model, torch)
    receipt["backbone_verified"] = (
        not any(p.requires_grad or p.grad is not None for p in model.parameters())
        and receipt["backbone_sha256_before"] == receipt["backbone_sha256_after"]
    )
    if not receipt["backbone_verified"]:
        raise RuntimeError("Frozen backbone verification failed")
    adapter.eval()
    receipt.update(
        random_k_probe={"before": before, "after": random_k_probe()},
        training_losses=training_losses,
        growth_step=transition,
    )

    @torch.no_grad()
    def perplexity():
        # Disjoint 256-token windows over a fixed WikiText-2 test prefix.
        ids = tokenizer.encode("\n\n".join(wiki["text"][:256]), add_special_tokens=False)
        total_nll = 0.0
        count = 0
        for start in range(0, min(len(ids), 4097) - 1, 256):
            chunk = torch.tensor([ids[start:min(start + 257, 4097)]], device=device)
            logits = forward(chunk[:, :-1], 0)
            labels = chunk[:, 1:].reshape(-1)
            total_nll += float(torch.nn.functional.cross_entropy(
                logits[0].float(), labels, reduction="sum",
            ))
            count += labels.numel()
        return {"ppl": math.exp(total_nll / count), "scored_tokens": count}

    @torch.no_grad()
    def generate(rows, depth):
        batch = tokenizer(
            [_prompt(row["question"]) for row in rows], padding=True,
            add_special_tokens=False, return_tensors="pt",
        ).to(device)
        ids, padding = batch["input_ids"], batch["attention_mask"]
        ended = torch.zeros(len(rows), device=device, dtype=torch.bool)
        tokens = []
        first_logits = None
        trace = []
        eos = model.generation_config.eos_token_id
        stop_ids = set(eos) if isinstance(eos, (tuple, list)) else {eos}
        stop_ids.add(tokenizer.eos_token_id)
        stop_ids.discard(None)
        for step in range(16):
            logits = forward(
                ids, depth, padding, keep=-1, trace=trace if depth == 8 and step == 0 else None,
            ).float()
            if step == 0:
                first_logits = logits.log_softmax(dim=-1).cpu()
            new = logits.argmax(dim=-1).masked_fill(ended, tokenizer.eos_token_id)
            tokens.append(new)
            for stop_id in stop_ids:
                ended |= new == stop_id
            if bool(ended.all()):
                break
            ids = torch.cat((ids, new[:, None]), dim=1)
            padding = torch.cat((padding, torch.ones_like(new[:, None])), dim=1)
        texts = tokenizer.batch_decode(torch.stack(tokens, dim=1), skip_special_tokens=True)
        return [_answer(value) for value in texts], first_logits, trace

    progress["stage"] = "frozen WikiText-2 perplexity"
    receipt["base_wikitext2"] = perplexity()
    preds = {depth: [] for depth in DEPTHS}
    kl_totals = dict.fromkeys(DEPTHS, 0.0)
    trajectories = []
    gold = [_answer(row["answer"].rsplit("####", 1)[-1]) for row in test]
    if any(value is None for value in gold):
        raise RuntimeError("Could not parse a held-out GSM8K gold answer")
    for start in range(0, EVAL_ITEMS, 4):
        rows = [test[i] for i in range(start, min(start + 4, EVAL_ITEMS))]
        lenses = {}
        for depth in DEPTHS:
            progress["stage"] = f"GSM8K batch {start // 4 + 1} K={depth}"
            answers, lenses[depth], trace = generate(rows, depth)
            preds[depth].extend(answers)
            if trace:
                trajectories.extend(torch.stack(trace, dim=1).float().cpu().tolist())
        reference = lenses[8]
        for depth, log_probs in lenses.items():
            kl = (reference.exp() * (reference - log_probs)).sum(dim=-1).clamp_min(0)
            kl_totals[depth] += float(kl.sum())
    accuracy = {
        depth: sum(p == g for p, g in zip(answers, gold)) / EVAL_ITEMS
        for depth, answers in preds.items()
    }
    # The logit lens is the frozen suffix plus LM head at the first answer position.
    kl_means = {depth: total / EVAL_ITEMS for depth, total in kl_totals.items()}
    effective_depth = next(depth for depth in DEPTHS if kl_means[depth] <= 0.01)
    probes = [probe_trajectory_smoothness_and_vq_collapse(path) for path in trajectories]
    receipt.update(
        held_out_items=EVAL_ITEMS, accuracy_by_depth=accuracy, base_accuracy=accuracy[0],
        logit_lens_kl_to_k8=kl_means, logit_lens_effective_depth=effective_depth,
        logit_lens_kl_threshold_nats=0.01, trajectory_probes=probes,
        vq_collapse=any(probe["vq_collapse"] for probe in probes),
        **check_r_2r_4r_answer_invariance(preds[2], preds[4], preds[8], gold),
    )
    return adapter, save_file


class _WallTimeout(TimeoutError):
    pass


def _timeout(_signal, _frame):
    raise _WallTimeout("Colab wall-clock deadline reached")


def _pack(output):
    with tempfile.NamedTemporaryFile(dir=ARCHIVE.parent, suffix=".tar.gz", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        # Stored tar entries inside a low-compression gzip keep finalization short.
        with tarfile.open(pending, "w:gz", compresslevel=1) as archive:
            for path in sorted(output.iterdir()):
                archive.add(path, arcname=path.name)
        os.replace(pending, ARCHIVE)
    finally:
        pending.unlink(missing_ok=True)


def _colab_run():
    started = time.monotonic()
    reserve = 30
    progress = {"stage": "starting"}
    done = threading.Event()
    receipt = {"job": JOB, "backbone": MODEL, "config": CONFIG, "decision": STOP}

    def heartbeat():
        while not done.wait(20):
            print(f"{JOB} +{time.monotonic() - started:.0f}s {progress['stage']}", flush=True)

    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    thread = threading.Thread(target=heartbeat, daemon=True)
    previous = signal.signal(signal.SIGALRM, _timeout)
    signal.setitimer(signal.ITIMER_REAL, WALL_SECONDS - reserve)
    thread.start()
    try:
        with tempfile.TemporaryDirectory(dir=ARCHIVE.parent) as temp:
            output = Path(temp)
            try:
                adapter, save_file = _run_gpu(receipt, progress)
                receipt["wall_seconds"] = time.monotonic() - started
                receipt["g4_hours"] = (receipt["wall_seconds"] + reserve) * G4_PER_WALL_HOUR / 3600
                receipt["decision"] = evaluate_loop_adapter_gate(receipt)
                if receipt["decision"] == GO:
                    weights = {
                        name: tensor.detach().cpu().contiguous()
                        for name, tensor in adapter.state_dict().items()
                    }
                    save_file(weights, str(output / EXPORT))
                    receipt["adapter_export_bytes"] = (output / EXPORT).stat().st_size
                    if receipt["adapter_export_bytes"] > CONFIG["max_adapter_mb"] * 1e6:
                        raise RuntimeError("Serialized adapter exceeds the byte limit")
            except (Exception, KeyboardInterrupt) as error:
                receipt.update(decision=STOP, error=f"{type(error).__name__}: {error}")
                (output / EXPORT).unlink(missing_ok=True)
            finally:
                remaining = WALL_SECONDS - (time.monotonic() - started)
                signal.setitimer(signal.ITIMER_REAL, max(0.001, remaining))
                progress["stage"] = "pack receipt"
                receipt["wall_seconds"] = time.monotonic() - started
                receipt.setdefault(
                    "g4_hours",
                    min(WALL_SECONDS, receipt["wall_seconds"] + reserve) * G4_PER_WALL_HOUR / 3600,
                )
                (output / RECEIPT).write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
                _pack(output)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        done.set()
        thread.join()
    print(f"{receipt['decision']} {ARCHIVE}", flush=True)
    return int("error" in receipt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--colab-run", action="store_true")
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    validate_loop_adapter_config(CONFIG)
    if args.colab_run or (not (args.plan or args.dry_run) and Path.cwd() == Path("/content")):
        return _colab_run()
    print(json.dumps({
        "job": JOB, "mode": "dry-run" if args.dry_run else "plan", "backbone": MODEL,
        "config": CONFIG, "training_steps": STEPS, "eval_depths": DEPTHS,
        "held_out_items": EVAL_ITEMS, "wall_cap_seconds": WALL_SECONDS,
        "required_gpu_packages": ["torch", "transformers", "datasets", "safetensors"],
        "transfer_gate": [GO, STOP], "archive": str(ARCHIVE),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
