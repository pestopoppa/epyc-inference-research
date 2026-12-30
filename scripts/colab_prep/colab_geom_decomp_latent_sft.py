"""Matched latent geometric decomposition ablation for Colab S4."""

import argparse
import hashlib
import json
import math
import random
import re
import signal
import tarfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

UPSTREAM_REPO = "Newiz430/Geometric-Decomposition"
UPSTREAM_COMMIT = "040ffd907ba6"
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
LATENT_STEPS = 6
EPS = 1e-8
ARMS = {
    "answer_distill": (False, False),
    "principal_only": (True, False),
    "orthogonal_only": (False, True),
    "combined_l_gd": (True, True),
}
DATASETS = {
    "GSM8K": ("openai/gsm8k", "main"),
    "MATH": ("EleutherAI/hendrycks_math", None),
    "NuminaMath-CoT": ("project-numina/NuminaMath-CoT", "default"),
}
PROVENANCE = {
    "repo": UPSTREAM_REPO,
    "commit": UPSTREAM_COMMIT,
    "author_records": {
        "model": DEFAULT_MODEL, "dataset": "NuminaMath-CoT", "total": 78,
        "answer_distill": 15, "GD": 16, "Latent-LM": 13,
    },
    "answer_distill_discrepancy_percent": {"paper_v2": 19.23, "project_page": 17.95},
    "note": "The pinned author records support the paper v2 comparator.",
}
CONFIG = "gd/configs/deepspeed_zero3_bf16.json"


def normalize_launcher_argv(argv, project_root=None):
    """Normalize tokenized launcher arguments without shell expansion."""
    root = Path.cwd() if project_root is None else Path(project_root).absolute()

    def config_path(value):
        aliases = {
            CONFIG, "./" + CONFIG,
            "$PROJECT_ROOT/CODI/configs/deepspeed_zero3_bf16.json",
            "${PROJECT_ROOT}/CODI/configs/deepspeed_zero3_bf16.json",
            "CODI/configs/deepspeed_zero3_bf16.json",
        }
        if value in aliases:
            value = CONFIG
        if not value or any(char in value for char in "$`\n\r"):
            raise ValueError(f"Unresolved DeepSpeed configuration: {value!r}")
        return str((root / value).resolve())

    normalized = []
    for token in argv:
        if normalized and normalized[-1] == "--deepspeed":
            token = config_path(token)
        elif token.startswith("--deepspeed="):
            token = "--deepspeed=" + config_path(token.split("=", 1)[1])
        elif token == "---seed" or token.startswith("---seed="):
            token = token[1:]
        normalized.append(token)
    if normalized and normalized[-1] == "--deepspeed":
        raise ValueError("--deepspeed requires a configuration path")
    return normalized


def center(states):
    states = states.float()
    return states - states.mean(dim=-2, keepdim=True)


def principal_subspace(teacher, rank=1):
    """Return centered teacher states, right singular directions and squared spectrum."""
    with torch.autocast(device_type=teacher.device.type, enabled=False):
        centered = center(teacher.detach())
        _, singular, vh = torch.linalg.svd(centered, full_matrices=False)
        rank = min(rank, vh.shape[-2], max(teacher.shape[-2] - 1, 0))
        return centered, vh[..., :rank, :].transpose(-1, -2), singular.square()


def split_student(centered, basis):
    """Apply U and I - UUᵀ without allocating a dense hidden-size projector."""
    with torch.autocast(device_type=centered.device.type, enabled=False):
        coordinates = centered.float() @ basis.float()
        return coordinates, centered.float() - coordinates @ basis.float().transpose(-1, -2)


def residual_target(teacher_eigenvalues, speckl_beta=0.0):
    return torch.softmax(speckl_beta * teacher_eigenvalues.float().clamp_min(EPS).log(), dim=-1)


def active_rank(eigenvalues):
    return int((eigenvalues > eigenvalues.sum().clamp_min(EPS) * 1e-7).sum())


def spectral_diagnostics(eigenvalues):
    mass = eigenvalues.sum()
    if mass <= EPS:
        return {"effective_rank": 0.0, "top_1_evr": 0.0, "top_3_evr": 0.0}
    p = eigenvalues / mass
    entropy = -(p * p.clamp_min(EPS).log()).sum()
    return {"effective_rank": float(entropy.exp()), "top_1_evr": float(p[0]),
            "top_3_evr": float(p[:3].sum())}


def geometric_losses(teacher, student, rank=1, speckl_beta=0.0, teacher_lengths=None):
    """Return per-batch auxiliary means and per-item eligibility diagnostics."""
    if (teacher.ndim != 3 or student.ndim != 3 or teacher.shape[0] != student.shape[0]
            or teacher.shape[-1] != student.shape[-1] or rank < 1
            or not math.isfinite(speckl_beta) or speckl_beta < 0):
        raise ValueError("Invalid geometric loss shapes, rank or exponent")
    lengths = [teacher.shape[1]] * len(teacher) if teacher_lengths is None else teacher_lengths
    if len(lengths) != len(teacher) or any(not 0 <= n <= teacher.shape[1] for n in lengths):
        raise ValueError("Invalid teacher lengths")
    principal, orthogonal, diagnostics = [], [], []
    with torch.autocast(device_type=student.device.type, enabled=False):
        for t, z, length in zip(teacher, student, lengths, strict=True):
            t = t[:length]
            finite_z = bool(torch.isfinite(z).all())
            zero = torch.where(torch.isfinite(z), z, 0).float().mul(0).sum()
            lp = lo = zero
            info = {"short_chain": min(len(t), len(z)) < 2,
                    "nonfinite": not (finite_z and bool(torch.isfinite(t).all())),
                    "invalid": False, "main_only": False, "residual_rank": None}
            zc = center(z) if finite_z and len(z) else None
            if zc is not None:
                with torch.no_grad():
                    info.update(spectral_diagnostics(torch.linalg.svdvals(zc).square()))
            if not (info["short_chain"] or info["nonfinite"]):
                _, basis, te = principal_subspace(t, rank)
                basis = basis[:, :active_rank(te)]
                if te.sum() <= EPS:
                    info["invalid"] = True
                else:
                    projected, residual = split_student(zc, basis)
                    ze = torch.linalg.svdvals(residual).square()
                    residual_rank = active_rank(ze) if ze.sum() > EPS else 0
                    info.update(residual_rank=residual_rank, main_only=residual_rank < 2)
                    total = zc.square().sum()
                    if total <= EPS:
                        info["invalid"] = True
                    else:
                        r = basis.shape[-1]
                        teacher_mass = torch.cat((te[:r], te[r:].sum().reshape(1))) / te.sum()
                        student_mass = torch.cat((projected.square().sum(dim=0),
                                                  ze.sum().reshape(1))) / total
                        lp = spectral_kl(teacher_mass, student_mass)
                        if not info["main_only"]:
                            tail = te[r:r + residual_rank]
                            tail = F.pad(tail, (0, residual_rank - len(tail)))
                            target = residual_target(tail, speckl_beta)
                            residual_eigs = ze[:residual_rank]
                            lo = spectral_kl(target, residual_eigs / residual_eigs.sum())
            principal.append(lp)
            orthogonal.append(lo)
            diagnostics.append(info)
        zero = torch.where(torch.isfinite(student), student, 0).float().mul(0).sum()
        return (torch.stack(principal).mean() if principal else zero,
                torch.stack(orthogonal).mean() if orthogonal else zero, diagnostics)


def spectral_kl(target, observed):
    return (target * (target.clamp_min(EPS).log() - observed.clamp_min(EPS).log())).sum()


def arm_loss(arm, answer, principal, orthogonal, w_principal, w_orth):
    use_principal, use_orthogonal = ARMS[arm]
    loss = answer
    if use_principal:
        loss = loss + w_principal * principal
    if use_orthogonal:
        loss = loss + w_orth * orthogonal
    return loss


NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?"
BOX = re.compile(r"\\(?:boxed|fbox)\s*\{?")


def final_answer(text):
    """Extract the final box or an explicit numeric answer."""
    text = text.strip()
    boxes = list(BOX.finditer(text))
    if boxes:
        box = boxes[-1]
        if not box.group().endswith("{"):
            return ""
        depth = 1
        for index in range(box.end(), len(text)):
            depth += (text[index] == "{") - (text[index] == "}")
            if depth == 0:
                return text[box.end():index].strip()
        return ""
    if "####" in text:
        return text.rsplit("####", 1)[-1].strip()
    return text


def numeric_answer(text):
    value = final_answer(text).strip("$ ").replace("−", "-")
    value = re.sub(r"^\s*(?:final answer|answer)\s*(?::|is\b)\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\\(?:left|right)|\\[,!; ]", "", value)
    value = re.sub(r"\s*/\s*", "/", value.strip())
    latex = re.fullmatch(rf"([+-]?)\s*\\[dt]?frac\s*\{{\s*({NUMBER})\s*\}}"
                         rf"\s*\{{\s*({NUMBER})\s*\}}", value)
    if latex:
        sign, numerator, denominator = latex.groups()
    else:
        plain = re.fullmatch(rf"({NUMBER})(?:/({NUMBER}))?", value)
        if not plain:
            return None
        numerator, denominator = plain.groups()
        sign = ""
    try:
        fraction = Fraction(numerator.replace(",", "")) / Fraction((denominator or "1").replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return None
    return -fraction if sign == "-" else fraction


def verify_math(prediction, reference):
    predicted = numeric_answer(prediction)
    expected = numeric_answer(reference)
    if predicted is not None or expected is not None:
        return predicted is not None and predicted == expected
    # MATH also contains exact symbolic and set answers.
    actual = final_answer(prediction).strip("$ ").replace("−", "-")
    target = final_answer(reference).strip("$ ").replace("−", "-")
    if not actual or not target or actual[-1] in "/^+-=" or re.search(r"\\[dt]?frac", actual):
        return False
    if any(actual.count(a) != actual.count(b) for a, b in ("{}", "()", "[]")):
        return False
    return re.sub(r"\s+", "", actual) == re.sub(r"\s+", "", target)


def paired_bootstrap(candidate, baseline, seed=0, draws=2000):
    if not candidate or len(candidate) != len(baseline) or draws < 1:
        raise ValueError("Paired bootstrap requires aligned, nonempty outcomes and positive draws")
    differences = [int(a) - int(b) for a, b in zip(candidate, baseline, strict=True)]
    rng = random.Random(seed)
    n = len(differences)
    samples = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(draws))
    return {"delta": sum(differences) / n,
            "ci95": [samples[int((draws - 1) * q)] for q in (0.025, 0.975)]}


@dataclass(frozen=True)
class Item:
    question: str
    reasoning: str
    answer: str

    @property
    def key(self):
        return hashlib.sha256(re.sub(r"\W+", "", self.question.casefold()).encode()).hexdigest()


def synthetic_items(start, count):
    return [
        Item(f"Find the remainder when {n} plus 3 is divided by 3.",
             f"Start with {n}. Add 3 to the number. Divide by 3. Take the remainder.",
             str(n % 3))
        for n in range(start, start + count)
    ]


def load_items(dry_run, seed):
    if dry_run:
        items = synthetic_items(20, 24)
        return items[:12], {"MATH": items[12:18], "NuminaMath-CoT": items[18:]}, {
            "source": "synthetic", "item_count": 24}
    info = {}
    seen = set()

    def take(name, split, limit, synthetic_start):
        repo, subset = DATASETS[name]
        output = []
        record = {"repo": repo, "split": split, "revision": None}
        try:
            from datasets import (
                get_dataset_config_names,
                interleave_datasets,
                load_dataset,
            )
            from huggingface_hub import HfApi
            from huggingface_hub.utils import HfHubHTTPError

            try:
                revision = HfApi().dataset_info(repo, timeout=15).sha
            except HfHubHTTPError as error:
                raise OSError(f"Cannot resolve {repo}") from error
            if not revision:
                raise RuntimeError(f"No immutable revision returned for {repo}")
            record["revision"] = revision
            configs = [subset] if subset else sorted(get_dataset_config_names(repo, revision=revision))
            record["configs"] = configs
            streams = [
                load_dataset(repo, config, split=split, revision=revision, streaming=True)
                .shuffle(seed=seed, buffer_size=256)
                for config in configs
            ]
            rows = interleave_datasets(streams) if len(streams) > 1 else streams[0]
            for row in rows:
                reasoning = row.get("solution") or row.get("answer") or ""
                question = row.get("problem") or row.get("question") or ""
                answer = final_answer(reasoning)
                if not question or not answer or answer == reasoning.strip():
                    continue
                item = Item(question, reasoning, answer)
                if item.key in seen:
                    continue
                seen.add(item.key)
                output.append(item)
                if len(output) == limit:
                    break
        except TimeoutError:
            raise
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
            record["load_error"] = type(error).__name__
        fallback = synthetic_items(synthetic_start, limit - len(output))
        for item in fallback:
            if item.key in seen:
                raise ValueError("Synthetic fallback overlaps a prior split")
            seen.add(item.key)
        record["fallback_items"] = len(fallback)
        record["hf_items"] = len(output)
        info[f"{name}/{split}"] = record
        return output + fallback

    evaluation = {name: take(name, "test", 100, start)
                  for name, start in (("NuminaMath-CoT", 20000), ("MATH", 10000))}
    training = [item for index, name in enumerate(DATASETS)
                for item in take(name, "train", 120, 30000 + 1000 * index)]
    random.Random(seed).shuffle(training)
    return training, evaluation, info


class ByteTokenizer:
    eos_token_id = 256

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def decode(self, tokens, skip_special_tokens=True):
        return bytes(token for token in tokens if token < 256).decode(errors="replace")


class TinyBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x):
        h = self.norm(x)
        q, k, v = [layer(h).unflatten(-1, (4, 16)).transpose(1, 2)
                   for layer in (self.q_proj, self.k_proj, self.v_proj)]
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attention.transpose(1, 2).flatten(-2))
        return x + self.ff(x)


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(257, 64)
        self.position = nn.Embedding(2048, 64)
        self.blocks = nn.Sequential(TinyBlock(64), TinyBlock(64))
        self.norm = nn.LayerNorm(64)
        self.head = nn.Linear(64, 257, bias=False)

    def forward(self, embeddings):
        positions = torch.arange(embeddings.shape[1], device=embeddings.device)
        return self.norm(self.blocks(embeddings + self.position(positions)))


class LoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.enabled = True
        self.down = nn.Linear(base.in_features, 16, bias=False, device=base.weight.device)
        self.up = nn.Linear(16, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        base = self.base(x)
        if self.enabled:
            base = base + (2 * self.up(self.down(x.float()))).to(base.dtype)
        return base


class LatentModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.dry_run = args.dry_run
        if args.dry_run:
            self.base = TinyTransformer()
            self.tokenizer = ByteTokenizer()
            self.revision = "synthetic-transformer-v1"
        else:
            from huggingface_hub import HfApi
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.revision = HfApi().model_info(args.model_id, revision=args.model_revision,
                                                timeout=15).sha
            if not self.revision:
                raise RuntimeError("Could not resolve immutable model revision")
            self.tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=self.revision)
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
            self.base = AutoModelForCausalLM.from_pretrained(
                args.model_id, revision=self.revision, torch_dtype=dtype,
            ).to("cuda")
        self.base.requires_grad_(False).eval()
        self.device = next(self.base.parameters()).device
        self.embedding = self.base.embedding if args.dry_run else self.base.get_input_embeddings()
        self.head = self.base.head if args.dry_run else self.base.get_output_embeddings()
        self.sites = [(module, name) for module in self.base.modules()
                      for name in ("q_proj", "v_proj") if isinstance(getattr(module, name, None), nn.Linear)]
        if not self.sites:
            raise ValueError("The model must expose Qwen-style q_proj and v_proj layers")
        self.projection = None

    @contextmanager
    def fresh_adapters(self, seed):
        torch.manual_seed(seed)
        originals = [(module, name, getattr(module, name)) for module, name in self.sites]
        adapters = []
        parameters = []
        for module, name, original in originals:
            adapter = LoRALinear(original)
            setattr(module, name, adapter)
            adapters.append(adapter)
            parameters.extend((*adapter.down.parameters(), *adapter.up.parameters()))
        width = self.embedding.embedding_dim
        self.projection = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width)).to(self.device)
        parameters.extend(self.projection.parameters())
        try:
            yield parameters, adapters
        finally:
            self.projection = None
            for module, name, original in originals:
                setattr(module, name, original)

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def embed(self, ids):
        return self.embedding(torch.tensor([ids], device=self.device, dtype=torch.long))

    def backbone(self, embeddings):
        if self.dry_run:
            return self.base(embeddings)
        return self.base.model(inputs_embeds=embeddings, use_cache=False).last_hidden_state

    @torch.no_grad()
    def teacher(self, item, adapters):
        reasoning = re.split(r"\\(?:boxed|fbox)\s*\{|####", item.reasoning, maxsplit=1)[0]
        sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", reasoning) if s.strip()]
        ids = self.ids(f"Question: {item.question}\nReasoning:")[:512]
        spans = []
        for sentence in sentences[:-1]:
            tokens = self.ids(" " + sentence)
            if len(ids) + len(tokens) > 1024:
                break
            if tokens:
                spans.append((len(ids), len(ids) + len(tokens)))
                ids.extend(tokens)
        if not spans:
            return torch.empty((1, 0, self.embedding.embedding_dim), device=self.device)
        for adapter in adapters:
            adapter.enabled = False
        try:
            hidden = self.backbone(self.embed(ids)).float()
        finally:
            for adapter in adapters:
                adapter.enabled = True
        return torch.stack([hidden[:, start:end].mean(dim=1) for start, end in spans], dim=1)

    def hidden(self, embeddings):
        if not self.dry_run and torch.is_grad_enabled():
            return checkpoint(self.backbone, embeddings, use_reentrant=False,
                              preserve_rng_state=False)
        return self.backbone(embeddings)

    def latent(self, prompt):
        embeddings = self.embed(prompt)
        states = []
        if not self.dry_run and not torch.is_grad_enabled():
            output = self.base.model(inputs_embeds=embeddings, use_cache=True)
            for _ in range(LATENT_STEPS):
                step = self.projection(output.last_hidden_state[:, -1:].float()).to(embeddings.dtype)
                output = self.base.model(inputs_embeds=step, past_key_values=output.past_key_values,
                                         use_cache=True)
                states.append(output.last_hidden_state[:, -1:])
            return output, torch.cat(states, dim=1)

        hidden = self.hidden(embeddings)[:, -1:]
        for _ in range(LATENT_STEPS):
            step = self.projection(hidden.float()).to(embeddings.dtype)
            embeddings = torch.cat((embeddings, step), dim=1)
            hidden = self.hidden(embeddings)[:, -1:]
            states.append(hidden)
        return embeddings, torch.cat(states, dim=1)

    def answer_loss(self, prefix, states, answer):
        if len(answer) > 1:
            full = torch.cat((prefix, self.embed(answer[:-1])), dim=1)
            hidden = torch.cat((states[:, -1:], self.hidden(full)[:, -(len(answer) - 1):]), dim=1)
        else:
            hidden = states[:, -1:]
        logits = self.head(hidden).float().flatten(0, 1)
        return F.cross_entropy(logits, torch.tensor(answer, device=self.device))

    @torch.no_grad()
    def predict(self, prefix, states, max_tokens):
        generated = []
        hidden = states[:, -1:]
        eos = self.tokenizer.eos_token_id
        for index in range(max_tokens):
            token = int(self.head(hidden).argmax(dim=-1).item())
            if token == eos:
                break
            generated.append(token)
            if index + 1 == max_tokens:
                break
            embedding = self.embed([token])
            if self.dry_run:
                prefix = torch.cat((prefix, embedding), dim=1)
                hidden = self.backbone(prefix)[:, -1:]
            else:
                prefix = self.base.model(inputs_embeds=embedding, past_key_values=prefix.past_key_values,
                                         use_cache=True)
                hidden = prefix.last_hidden_state[:, -1:]
        prediction = self.tokenizer.decode(generated, skip_special_tokens=True)
        if len(generated) == max_tokens and not (BOX.search(prediction) and final_answer(prediction)):
            return ""
        return prediction


def summarize_spectra(rows):
    summary = {"total_count": len(rows)}
    for name in ("short_chain", "invalid", "nonfinite", "main_only"):
        summary[f"{name}_count"] = sum(row[name] for row in rows)
    for name in ("effective_rank", "top_1_evr", "top_3_evr", "residual_rank"):
        values = [row[name] for row in rows if row.get(name) is not None]
        summary[f"{name}_count"] = len(values)
        summary[f"mean_{name}"] = sum(values) / len(values) if values else None
    denominator = summary["residual_rank_count"]
    summary["main_only_denominator"] = denominator
    summary["main_only_fallback_rate"] = summary["main_only_count"] / denominator if denominator else None
    return summary


def run_ablation(args):
    if args.dry_run:
        torch.set_num_threads(1)
    elif not torch.cuda.is_available():
        raise RuntimeError("Qwen training requires a CUDA device. Use --dry-run for the CPU experiment.")
    torch.manual_seed(args.seed)
    model = LatentModel(args)
    training, evaluation, source = load_items(args.dry_run, args.seed)
    training_keys = {item.key for item in training}
    evaluation_keys = {item.key for examples in evaluation.values() for item in examples}
    if training_keys & evaluation_keys or len(evaluation_keys) != sum(map(len, evaluation.values())):
        raise ValueError("Evaluation splits must be disjoint")
    prompts = {item.key: model.ids(f"Question: {item.question}\nGive only the final answer.\nAnswer:")[:512]
               for item in [*training, *(item for items in evaluation.values() for item in items)]}
    answers = {item.key: model.ids(" " + item.answer)[:127] + [model.tokenizer.eos_token_id]
               for item in training}
    schedule = [training[index % len(training)] for index in range(args.steps)]
    # Token budget is the identical student prompt, latent and target position count.
    token_budget = sum(len(prompts[item.key]) + LATENT_STEPS + len(answers[item.key])
                       for item in schedule)
    teacher_cache = {}

    def teacher(item, adapters):
        if item.key not in teacher_cache:
            teacher_cache[item.key] = model.teacher(item, adapters)
        return teacher_cache[item.key]

    results = {}
    baseline = {}
    for arm in ARMS:
        with model.fresh_adapters(args.seed) as (params, adapters):
            optimizer = torch.optim.AdamW(params, lr=args.lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)
            train_stats = []
            for item in schedule:
                target = teacher(item, adapters)
                prefix, states = model.latent(prompts[item.key])
                answer = model.answer_loss(prefix, states, answers[item.key])
                principal, orthogonal, stats = geometric_losses(
                    target, states, args.principal_rank, args.speckl_beta)
                loss = arm_loss(arm, answer, principal, orthogonal, args.w_principal, args.w_orth)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite training loss in {arm}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                train_stats.extend(stats)

            scores = {}
            heldout_stats = []
            with torch.no_grad():
                for dataset, items in evaluation.items():
                    outcomes = []
                    for item in items:
                        target = teacher(item, adapters)
                        prefix, states = model.latent(prompts[item.key])
                        prediction = model.predict(prefix, states, 8 if args.dry_run else args.max_new_tokens)
                        outcomes.append(verify_math(prediction, item.answer))
                        _, _, stats = geometric_losses(
                            target, states, args.principal_rank, args.speckl_beta)
                        heldout_stats.extend(stats)
                    if arm == "answer_distill":
                        baseline[dataset] = outcomes
                    scores[dataset] = {
                        "pass_at_1": sum(outcomes) / len(outcomes), "correct": sum(outcomes),
                        "total": len(outcomes), "outcomes": outcomes,
                        "vs_answer_distill": paired_bootstrap(outcomes, baseline[dataset], args.seed),
                    }
            results[arm] = {"evaluation": scores, "spectral_diagnostics": summarize_spectra(heldout_stats),
                            "train_spectral_diagnostics": summarize_spectra(train_stats),
                            "train_tokens": token_budget, "steps": args.steps}
    return {
        "task": "COLAB-GEOM-DECOMP-LATENT-SFT-1", "dry_run": args.dry_run,
        "upstream_provenance": PROVENANCE, "arms": results, "data": source,
        "split_ids": {name: [item.key for item in items] for name, items in evaluation.items()},
        "training_schedule_sha256": hashlib.sha256(
            "".join(item.key for item in schedule).encode()).hexdigest(),
        "model_id": "synthetic-2-layer-D64" if args.dry_run else args.model_id,
        "model_revision": model.revision, "latent_steps": LATENT_STEPS,
        "lora": {"rank": 16, "alpha": 32, "targets": ["q_proj", "v_proj"]},
        "optimizer": {"name": "AdamW", "schedule": "cosine", "lr": args.lr, "clip_norm": 1.0},
        "seed": args.seed, "principal_rank": args.principal_rank, "speckl_beta": args.speckl_beta,
        "w_principal": args.w_principal, "w_orth": args.w_orth, "train_tokens": token_budget,
        "max_runtime_sec": args.max_runtime_sec,
        "verifier": "deterministic_exact_numeric_and_symbolic_v1",
    }


@contextmanager
def runtime_budget(seconds):
    def timeout(_signum, _frame):
        raise TimeoutError(f"Runtime exceeded {seconds:g}s before completing all matched arms")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def export_receipt(receipt, directory, archive):
    directory.mkdir(parents=True, exist_ok=True)
    receipt_path = directory / "eval_receipt.json"
    hashes_path = directory / "SHA256SUMS"
    if archive.resolve() in {receipt_path.resolve(), hashes_path.resolve()}:
        raise ValueError("Archive path must differ from the receipt and checksum paths")
    data = (json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    checksum = hashlib.sha256(data).hexdigest()
    receipt_path.write_bytes(data)
    hashes_path.write_text(f"{checksum}  {receipt_path.name}\n", encoding="ascii")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        for path in (receipt_path, hashes_path):
            tar.add(path, arcname=path.name)
    with tarfile.open(archive, "r:gz") as tar:
        if (tar.extractfile(receipt_path.name).read() != data
                or tar.extractfile(hashes_path.name).read() != hashes_path.read_bytes()
                or hashlib.sha256(receipt_path.read_bytes()).hexdigest() != checksum):
            raise OSError("Receipt checksum or archive verification failed")
    return checksum


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-runtime-sec", type=float, default=2400)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--principal-rank", type=int, default=1)
    parser.add_argument("--speckl-beta", type=float, default=0.0)
    parser.add_argument("--w-principal", type=float, default=0.1)
    parser.add_argument("--w-orth", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--out-dir", type=Path, default=Path("geom_decomp_outputs"))
    parser.add_argument("--out-tar", type=Path)
    args = parser.parse_args(argv)
    if args.steps is None:
        args.steps = 2 if args.dry_run else 120
    if min(args.steps, args.principal_rank, args.max_new_tokens) < 1:
        parser.error("steps, principal rank and generation limit must be positive")
    for value, name, minimum in (
        (args.max_runtime_sec, "max-runtime-sec", EPS), (args.lr, "lr", EPS),
        (args.speckl_beta, "speckl-beta", 0), (args.w_principal, "w-principal", 0),
        (args.w_orth, "w-orth", 0),
    ):
        if not math.isfinite(value) or value < minimum:
            parser.error(f"Invalid --{name}")
    started = time.monotonic()
    try:
        with runtime_budget(args.max_runtime_sec):
            receipt = run_ablation(args)
    except TimeoutError as error:
        parser.exit(2, f"{error}\n")
    receipt["elapsed_sec"] = time.monotonic() - started
    archive = args.out_tar or args.out_dir / "geom_decomp_receipt.tar.gz"
    checksum = export_receipt(receipt, args.out_dir, archive)
    summary = {"sha256": checksum, "archive": str(archive), "dry_run": args.dry_run,
               "pass_at_1": {arm: {name: score["pass_at_1"]
                                   for name, score in result["evaluation"].items()}
                             for arm, result in receipt["arms"].items()}}
    print("[summary] " + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
