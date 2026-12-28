#!/usr/bin/env python3
"""Train GateSight on dense Qwen4 attention and screen sparse prefix retention."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unicodedata
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import numpy as np

EXPERIMENT = "KVC-GATESIGHT-QWEN4-ESTIMATOR-1"
MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
FIXTURE_SHA256 = "b339748f0c4d21850f19103a8aaca8721f3c529ba5437855bdd803fdfcca24fd"
DEFAULT_FIXTURE = Path(__file__).with_name("ea_pool_60items.json")
FULL_LAYERS = tuple(range(3, 40, 4))
LINEAR_LAYERS = tuple(i for i in range(40) if i not in FULL_LAYERS)
Q_HEADS, KV_HEADS, GROUPS, HEAD_DIM, HIDDEN_SIZE = 16, 2, 8, 256, 2048
VALUE_HEADS, WINDOW, MAX_CTX, MAX_FUTURE, INDEX_BUDGET = 32, 6, 1024, 128, 2048
KEEPS = (0.8, 0.5)
GATESIGHT_ARMS = (
    "gatesight_gate",
    "gatesight_flat",
    "gatesight_max",
    "gatesight_block4_gate",
    "gatesight_block4_max",
)
ARMS = (*GATESIGHT_ARMS, "knorm", "ea_deployed", "random")
BLOCK_SIZE = 4
MIN_CTX, MIN_FUTURE = 768, 16
MAX_RUNTIME_SEC = 1950
KINDS = ("binding", "lookup", "niah")
SUBSETS = ("wikitext_prose", "squad_qa", "gsm8k_math", "heldout_technical")
NPZ_NAME = "mlp_scorers_umax.npz"
GATE_NAME = "gate_heads.json"
SCREEN_PROGRESS_NAME = "stage3_progress.json"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_fixture(path):
    raw = Path(path).read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == FIXTURE_SHA256, "EA pool SHA256 mismatch"
    )
    items = json.loads(raw)
    require(
        len(items) == len({item["id"] for item in items}) == 60
        and Counter(item["kind"] for item in items) == dict.fromkeys(KINDS, 20),
        "Expected 60 unique EA items, 20 per kind",
    )
    return items


def pack_atomic(destination, files):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=destination.parent, prefix=f".{destination.name}.")
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            with tarfile.open(fileobj=stream, mode="w:gz") as archive:
                for file in map(Path, files):
                    require(
                        file.is_file() and not file.is_symlink(),
                        f"Not a regular file: {file}",
                    )
                    archive.add(file, arcname=file.name)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


class TimeLimit(TimeoutError):
    pass


@contextmanager
def time_limit(seconds, scope):
    """Nested Linux wall-clock limits that preserve an earlier outer deadline."""
    previous = signal.getitimer(signal.ITIMER_REAL)
    if seconds <= 0:
        raise TimeLimit(scope)
    if previous[0] and previous[0] <= seconds:
        yield
        return

    def expired(_signum, _frame):
        raise TimeLimit(scope)

    start = time.monotonic()
    handler = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)
        if previous[0]:
            signal.setitimer(
                signal.ITIMER_REAL, max(1e-6, previous[0] - (time.monotonic() - start))
            )


def normalized(text):
    text = unicodedata.normalize("NFKC", text)
    return " ".join(
        "".join(c for c in text if unicodedata.category(c) != "Cf").casefold().split()
    )


def word_windows(text):
    words = re.findall(r"[^\W_]+", normalized(text))
    return set(zip(*(words[i:] for i in range(12))))


def fixture_windows(items):
    return set().union(
        *(word_windows(item["prefix"] + " " + item.get("suffix", "")) for item in items)
    )


def tokenize(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


@dataclass
class Document:
    subset: str
    source: str
    prefix: list[int]
    future: list[int]


def packed_docs(tokenizer, subset, rows, blocked):
    buffer = []
    source = None
    prose = False
    for source, prefix, future in rows:
        if word_windows(prefix + " " + future) & blocked:
            continue
        prose = not future
        buffer.extend(tokenize(tokenizer, "\n\n" + prefix))
        if prose:
            while len(buffer) >= MAX_CTX + MAX_FUTURE:
                yield Document(
                    subset,
                    source,
                    buffer[:MAX_CTX],
                    buffer[MAX_CTX : MAX_CTX + MAX_FUTURE],
                )
                del buffer[: MAX_CTX + MAX_FUTURE]
            continue
        future_ids = tokenize(tokenizer, future)
        if len(buffer) >= MAX_CTX and len(future_ids) >= MIN_FUTURE:
            yield Document(subset, source, buffer[-MAX_CTX:], future_ids[:MAX_FUTURE])
            buffer.clear()
        else:
            buffer.extend(future_ids)
            # Bound carryover when many consecutive QA targets are short.
            del buffer[:-MAX_CTX]
    if prose and len(buffer) >= MIN_CTX + MIN_FUTURE:
        cut = min(MAX_CTX, len(buffer) - MIN_FUTURE)
        yield Document(subset, source, buffer[:cut], buffer[cut:])


def overlaps_fixture(tokenizer, doc, blocked):
    prefix = tokenizer.decode(doc.prefix)
    future = tokenizer.decode(doc.future)
    return bool(
        (
            word_windows(prefix + " " + future)
            | word_windows(tokenizer.decode(doc.prefix + doc.future))
        )
        & blocked
    )


TECHNICAL = re.compile(
    r"\b(algorithm|architecture|chemical|circuit|computing|engine|engineering|"
    r"formula|frequency|mathematics|physics|reaction|software|spectrum|system)\b",
    re.IGNORECASE,
)


def dataset_rows(load_dataset, subset):
    if subset == "gsm8k_math":
        for row in load_dataset("openai/gsm8k", "main", split="train", streaming=True):
            yield "gsm8k/train", row["question"] + "\nSolution:", " " + row["answer"]
        return
    if subset in ("squad_qa", "heldout_technical"):
        split = "train" if subset == "squad_qa" else "validation"
        previous_context = None
        for row in load_dataset("rajpurkar/squad", split=split, streaming=True):
            context = row["context"]
            if context == previous_context:
                continue
            if subset == "heldout_technical" and not TECHNICAL.search(context):
                continue
            answers = row["answers"]["text"]
            if answers:
                previous_context = context
                yield (
                    f"squad/{split}",
                    context,
                    "\nQuestion: " + row["question"] + "\nAnswer: " + answers[0],
                )
        return
    yield from wikitext_rows(load_dataset, "train")


def wikitext_rows(load_dataset, split):
    for row in load_dataset(
        "Salesforce/wikitext", "wikitext-103-raw-v1", split=split, streaming=True
    ):
        paragraph = row["text"].strip()
        if (
            paragraph
            and not paragraph.startswith("=")
            and (split == "train" or TECHNICAL.search(paragraph))
        ):
            yield f"wikitext-103/{split}", paragraph, ""


def fallback_rows(subset):
    subjects = (
        "canal",
        "observatory",
        "railway",
        "greenhouse",
        "workshop",
        "library",
        "harbor",
        "theater",
    )
    materials = (
        "copper",
        "glass",
        "oak",
        "ceramic",
        "slate",
        "steel",
        "pine",
        "bronze",
    )
    for idx in range(10_000):
        place = subjects[idx % len(subjects)]
        material = materials[(idx // len(subjects)) % len(materials)]
        bays, per_bay = 7 + idx, 3 + idx % 17
        if subset == "wikitext_prose":
            prefix = (
                f"By the time the {place} opened, the builders had prepared {bays} bays. "
                f"Each held {per_bay} {material} panels. The caretaker mapped the shadows "
                "across the floor before visitors arrived. At dusk a storm rolled in from the hills."
            )
            future = f" The rain struck the {material} in a steady rhythm as the doors closed."
        elif subset == "squad_qa":
            prefix = (
                f"The inventory for the {place} lists {bays} bays in the east annex. "
                f"Every bay contains {per_bay} panels made of {material}. The west annex "
                "holds spare fasteners and is closed for repairs."
            )
            future = (
                f"\nQuestion: What material is used for the panels in the east annex of "
                f"the {place}?\nAnswer: {material}."
            )
        elif subset == "gsm8k_math":
            prefix = (
                f"A crew working at the {place} installs {per_bay} panels in each of "
                f"{bays} bays and sets aside two additional {material} panels. How many "
                "panels were installed, excluding the spares?\nSolution:"
            )
            future = f" Multiply {bays} by {per_bay} to count the installed panels. The total number of installed panels is {bays * per_bay}."
        else:
            prefix = (
                f"Technical log {idx}. At the {place}, a circuit monitors {bays} "
                f"{material} panels. The input filter samples the sensor {per_bay} times "
                "per cycle. The firmware rejects readings until the reference clock settles."
            )
            future = f" The controller then averages the {per_bay} readings and stores the result."
        if subset in ("wikitext_prose", "heldout_technical"):
            yield "authored_fallback", prefix + future, ""
        else:
            yield "authored_fallback", prefix, future


def collect_docs(tokenizer, items, count, report):
    try:
        from datasets import load_dataset
    except ImportError:
        load_dataset = None
    blocked, seen, docs = fixture_windows(items), set(), []

    def take(rows, subset, limit):
        if len(docs) >= limit:
            return
        for doc in packed_docs(tokenizer, subset, rows, blocked):
            if tuple(doc.prefix) in seen or overlaps_fixture(tokenizer, doc, blocked):
                continue
            seen.add(tuple(doc.prefix))
            docs.append(doc)
            if len(docs) >= limit:
                break

    for idx, subset in enumerate(SUBSETS):
        limit = len(docs) + count // 4 + (idx < count % 4)
        if len(docs) == limit:
            continue
        if load_dataset is not None:
            sources = [(dataset_rows(load_dataset, subset), limit)]
            if subset == "heldout_technical":
                midpoint = len(docs) + (limit - len(docs) + 1) // 2
                sources = [
                    (dataset_rows(load_dataset, subset), midpoint),
                    (wikitext_rows(load_dataset, "validation"), limit),
                ]
            for rows, source_limit in sources:
                try:
                    with time_limit(45, "dataset download"):
                        take(rows, subset, source_limit)
                except TimeLimit as exc:
                    if str(exc) != "dataset download":
                        raise
                    report(f"{subset} dataset timeout")
                except Exception as exc:  # noqa: BLE001 - optional external dataset providers
                    report(f"{subset} dataset unavailable ({type(exc).__name__})")
        take(fallback_rows(subset), subset, limit)
    require(
        len(docs) == count and len({doc.subset for doc in docs}) >= 2,
        "Insufficient diverse documents",
    )
    for doc in docs:
        require(
            not overlaps_fixture(tokenizer, doc, blocked),
            "12-word fixture overlap",
        )
    return docs


def niah_score(response, expected):
    response = "" if response is None else str(response)
    golds = expected if isinstance(expected, (list, tuple)) else [expected]
    golds = [str(gold) for gold in golds if gold is not None]
    needles = [normalized(gold) for gold in golds]
    if not any(needles):
        return {
            "decidable": False,
            "strict": None,
            "lenient": None,
            "cause": "no_reference",
        }
    hay = normalized(response)
    return {
        "decidable": True,
        "strict": any(response.strip() == gold.strip() for gold in golds),
        "lenient": any(
            needle and re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", hay)
            for needle in needles
        ),
        "cause": None,
    }


def block_pool_scores(scores, block_size=BLOCK_SIZE, agg="mean"):
    scores = np.asarray(scores)
    require(scores.ndim == 1 and block_size > 0, "Invalid block pooling input")
    require(agg in ("mean", "max"), "Invalid block pooling aggregation")
    starts = np.arange(0, len(scores), block_size)
    sizes = np.minimum(block_size, len(scores) - starts)
    if agg == "mean":
        pooled = np.add.reduceat(scores, starts, dtype=np.float64) / sizes
    else:
        pooled = np.maximum.reduceat(scores, starts)
    return np.repeat(pooled, sizes)


def keep_positions(scores, keep, n_sink=8, n_recent=8, block_size=1):
    scores = np.asarray(scores)
    require(
        scores.ndim == 1 and np.isfinite(scores).all() and 0 < keep <= 1,
        "Invalid retention scores",
    )
    n = len(scores)
    sink = min(((n_sink + block_size - 1) // block_size) * block_size, n)
    recent_start = max(sink, n - n_recent)
    if recent_start < n:
        recent_start -= recent_start % block_size
    protected = sink + n - recent_start
    budget = min(n, max(protected, round(keep * n)))
    candidates = np.arange(sink, recent_start, block_size)
    order = np.argsort(-scores[candidates], kind="stable")
    sizes = np.minimum(block_size, n - candidates[order])
    selected = candidates[order[np.cumsum(sizes) <= budget - protected]]
    middle = (selected[:, None] + np.arange(block_size)).ravel()
    middle = middle[middle < n]
    return np.concatenate(
        (np.arange(sink), np.sort(middle), np.arange(recent_start, n))
    )


def gate_table(total, tokens, documents):
    mean = np.asarray(total, dtype=np.float64) / tokens
    require(
        mean.shape == (10, 16) and np.isfinite(mean).all(), "Invalid output gate table"
    )
    return {
        "scores": {"mean": mean.tolist()},
        "full_layers": list(FULL_LAYERS),
        "num_query_heads": Q_HEADS,
        "num_kv_heads": KV_HEADS,
        "gqa": GROUPS,
        "kv_gate_means": mean.reshape(10, 2, 8).mean(2).tolist(),
        "layer_weights": mean.mean(1).tolist(),
        "tokens": tokens,
        "documents": documents,
    }


def feature_matrix(features, fi):
    end = 3 * (fi + 1)
    raw = features[max(0, end - WINDOW) : end].astype(np.float32)
    raw[..., 0] = raw[..., 0].clip(0, 1)
    raw[..., 1] = raw[..., 1].clip(max=0)
    raw[..., 2] = raw[..., 2].clip(min=0)
    return raw.transpose(1, 0, 2, 3).reshape(features.shape[1], -1)


def normalize_labels(raw):
    require(np.isfinite(raw).all() and (raw >= 0).all(), "Invalid LOO labels")
    maximum = raw.max(axis=-1, keepdims=True)
    return np.divide(raw, maximum, out=np.zeros_like(raw), where=maximum > 0)


def scorer_prefix(fi, kv):
    return f"free3__full__L{fi}__kv{kv}__"


def model_metadata():
    return {
        "model": MODEL,
        "revision": REVISION,
        "dtype": "bfloat16",
        "linear_layers": list(LINEAR_LAYERS),
        "full_layers": list(FULL_LAYERS),
        "num_query_heads": Q_HEADS,
        "num_kv_heads": KV_HEADS,
        "gqa": GROUPS,
        "gguf_to_hf_head_perm": np.arange(32).reshape(2, 16).T.ravel().tolist(),
        "hf_head_order": True,
        "window": WINDOW,
        "signals": ["beta", "g", "vnorm"],
        "label_key": "label_umax",
        "kind": "free3",
        "arch": "mlp",
        "cols": [0, 1, 2],
        "uses_age_feats": False,
        "hidden": 64,
        "seed": 0,
    }


def save_scorers(path, arrays, meta):
    expected = {}
    for fi in range(10):
        width = 288 if fi == 0 else 576
        shapes = {
            "mu": (width,),
            "sd": (width,),
            "W1": (64, width),
            "b1": (64,),
            "W2": (1, 64),
            "b2": (1,),
        }
        for kv in range(2):
            expected.update(
                {scorer_prefix(fi, kv) + name: shape for name, shape in shapes.items()}
            )
    require(arrays.keys() == expected.keys(), "Incorrect scorer parameter keys")
    for key, shape in expected.items():
        arr = arrays[key]
        require(
            arr.shape == shape and arr.dtype == np.float32 and np.isfinite(arr).all(),
            f"Invalid {key}",
        )
        if key.endswith("__sd"):
            require((arr > 0).all(), f"Invalid standard deviation in {key}")
    np.savez(path, **arrays, meta_json=np.asarray(json.dumps(meta, allow_nan=False)))


def score_arms(scores, gates, knorm, ea, item_idx):
    weights = np.asarray(gates["kv_gate_means"])
    gate = (scores * weights[:, None, :]).sum(axis=(0, 2)) / weights.sum()
    head_max = scores.max(axis=(0, 2))
    return {
        "gatesight_gate": gate,
        "gatesight_flat": scores.mean(axis=(0, 2)),
        "gatesight_max": head_max,
        "gatesight_block4_gate": block_pool_scores(gate),
        "gatesight_block4_max": block_pool_scores(head_max, agg="max"),
        "knorm": knorm.mean(axis=(0, 2)),
        "ea_deployed": ea.mean(axis=0),
        "random": np.random.default_rng(20261228 + item_idx).random(scores.shape[1]),
    }


def verdict(full_strict, strict_08, strict_05):
    minimum = max(57, full_strict - 3)
    return "GO" if min(strict_08, strict_05) >= minimum else "DROP"


def gatesight_verdicts(summaries):
    full_strict = summaries["full"]["strict_correct"]
    counts = {
        arm: tuple(summaries[f"{arm}@{keep:.1f}"]["strict_correct"] for keep in KEEPS)
        for arm in GATESIGHT_ARMS
    }
    best = max(counts, key=lambda arm: (min(counts[arm]), sum(counts[arm])))
    best_verdict = verdict(full_strict, *counts[best])
    return {
        "verdict": best_verdict,
        "verdict_gatesight_gate": verdict(full_strict, *counts["gatesight_gate"]),
        "verdict_best_gatesight": best_verdict,
        "best_gatesight_arm": best,
    }


def _move_module_except(module, device, skip_prefixes, prefix=""):
    if prefix in skip_prefixes:
        return
    if (prefix and not any(s.startswith(prefix + ".") for s in skip_prefixes)) or (
        not prefix and not skip_prefixes
    ):
        module.to(device)
        return
    for name, param in list(module._parameters.items()):
        full = f"{prefix}.{name}" if prefix else name
        if param is not None and full not in skip_prefixes:
            param.data = param.data.to(device)
    for name, buf in list(module._buffers.items()):
        full = f"{prefix}.{name}" if prefix else name
        if buf is not None and full not in skip_prefixes:
            module._buffers[name] = buf.to(device)
    for name, child in module.named_children():
        _move_module_except(
            child, device, skip_prefixes, f"{prefix}.{name}" if prefix else name
        )


def detect_ngram_modules(empty):
    return {
        name
        for name, module in empty.named_modules()
        if name.endswith(".ngram_embedding")
        and sum(p.numel() * p.element_size() for p in module.parameters())
        > 8_000_000_000
    }


def load_model(report):
    try:
        available = (
            importlib.util.find_spec("transformers.models.qwen4_moe") is not None
        )
    except ModuleNotFoundError:
        available = False
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    if not available:
        subprocess.run(
            [
                *pip,
                "transformers>=5.27.1",
                "xgrammar",
                "accelerate",
                "safetensors",
                "scipy",
                "datasets",
            ],
            check=True,
        )
        for name in tuple(sys.modules):
            if name == "transformers" or name.startswith("transformers."):
                del sys.modules[name]
        importlib.invalidate_caches()
    try:
        importlib.import_module("fla")
    except ImportError:
        install_optional_fla(pip, report)
        importlib.invalidate_caches()

    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    require(
        torch.cuda.is_available(), "CUDA is required for the pinned model and training"
    )
    gpu_props = torch.cuda.get_device_properties(0)
    vram_gib = gpu_props.total_memory / (1024**3)
    report(f"gpu={gpu_props.name} vram={vram_gib:.1f} GiB")
    require(
        gpu_props.total_memory >= 75 * 1024**3,
        f"An >=80 GB GPU (G4/A100-HM/H100) is required; got {gpu_props.name} ({vram_gib:.1f} GiB)",
    )
    torch.set_float32_matmul_precision("highest")
    pinned = {"revision": REVISION, "trust_remote_code": True}
    config = AutoConfig.from_pretrained(MODEL, **pinned)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **pinned)
    options = dict(
        pinned, config=config, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model, skip = None, set()
    try:
        # The config is already pinned. Native from_config passes unconsumed
        # kwargs to the model constructor, which does not accept a revision.
        init_options = {
            "trust_remote_code": True,
            "dtype": torch.bfloat16,
            "attn_implementation": "sdpa",
        }
        if "AutoModelForCausalLM" in (getattr(config, "auto_map", None) or {}):
            init_options["code_revision"] = REVISION
        with init_empty_weights():
            empty = AutoModelForCausalLM.from_config(config, **init_options)
        skip = detect_ngram_modules(empty)
        active_bytes = sum(
            param.numel() * param.element_size()
            for name, param in empty.named_parameters()
            if not any(name.startswith(prefix + ".") for prefix in skip)
        )
        del empty
        if (
            skip
            and active_bytes < 0.94 * torch.cuda.get_device_properties(0).total_memory
        ):
            report(
                f"loading to CPU then placing {active_bytes / 1e9:.1f} GB on cuda:0 "
                f"(keeping {sorted(skip)} on CPU)"
            )
            model = AutoModelForCausalLM.from_pretrained(
                MODEL, **options, low_cpu_mem_usage=True, device_map="cpu"
            )
            _move_module_except(model, "cuda:0", skip)
            torch.cuda.synchronize()
            report(
                f"GPU placement done: allocated={torch.cuda.memory_allocated() / 1e9:.1f} GB"
            )
    except TimeLimit:
        raise
    except (ImportError, ValueError, RuntimeError, TypeError, OSError) as exc:
        report(f"CPU n-gram placement fallback ({type(exc).__name__}: {exc})")
        model = None
    if model is None:
        torch.cuda.empty_cache()
        report("loading with device_map=auto")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, **options, device_map="auto"
        )
    return model.eval(), tokenizer


def install_optional_fla(pip, report):
    try:
        result = subprocess.run(
            [*pip, "flash-linear-attention"], check=False, timeout=120
        )
        if result.returncode:
            report("flash-linear-attention unavailable")
    except subprocess.TimeoutExpired:
        report("flash-linear-attention install timed out")


def architecture(layers):
    require(len(layers) == 40, "Expected 40 Qwen4 text layers")
    for li, layer in enumerate(layers):
        if li in LINEAR_LAYERS:
            gdn = getattr(layer, "linear_attn", None)
            require(
                layer.layer_type == "linear_attention"
                and gdn is not None
                and getattr(layer, "self_attn", None) is None
                and gdn.layer_idx == li
                and (gdn.num_k_heads, gdn.num_v_heads, gdn.head_k_dim, gdn.head_v_dim)
                == (16, 32, 128, 128),
                f"Incompatible GDN architecture at layer {li}",
            )
        else:
            attn = getattr(layer, "self_attn", None)
            require(
                layer.layer_type
                in ("indexed_attention", "qwen_sparse_attention", "full_attention")
                and attn is not None
                and getattr(layer, "linear_attn", None) is None
                and attn.layer_idx == li
                and getattr(attn, "indexer", None) is not None
                and (
                    attn.config.num_attention_heads,
                    attn.config.num_key_value_heads,
                    attn.num_key_value_groups,
                    attn.head_dim,
                    attn.config.hidden_size,
                    attn.indexer.token_budget,
                )
                == (16, 2, 8, 256, 2048, INDEX_BUDGET)
                and attn.q_proj.out_features == Q_HEADS * HEAD_DIM * 2
                and attn.k_proj.out_features
                == attn.v_proj.out_features
                == KV_HEADS * HEAD_DIM
                and attn.o_proj.in_features == Q_HEADS * HEAD_DIM
                and attn.o_proj.out_features == HIDDEN_SIZE,
                f"Incompatible QSA architecture at layer {li}",
            )


def kernel_arguments(args, kwargs):
    """The kernel ABI places value, g and beta at positions 2, 3 and 4."""
    return tuple(
        kwargs[name] if name in kwargs else args[pos]
        for name, pos in (("value", 2), ("g", 3), ("beta", 4))
    )


def bound_forward(module, args, kwargs):
    return inspect.signature(module.forward).bind(*args, **kwargs).arguments


def compression_counts(torch, allowed_prefix, length, device):
    require(length >= len(allowed_prefix), "QSA KV length shortened in replay")
    allowed = torch.ones(length, device=device, dtype=torch.bool)
    allowed[: len(allowed_prefix)] = allowed_prefix.to(device)
    counts = torch.cat(
        (torch.zeros(1, device=device, dtype=torch.long), allowed.cumsum(0))
    )
    return allowed, counts.unsqueeze(0)


def expected_attention(key, value, theta, sink=8, future=128, rotary_dim=None):
    """Deployed v14 inverse-RoPE key mean/covariance and value norm weighting."""
    import torch

    _, n, width = key.shape
    rotary_dim = width if rotary_dim is None else rotary_dim
    require(
        n > sink and 0 <= rotary_dim <= width and rotary_dim % 2 == 0,
        "Invalid expected-attention input",
    )
    half = rotary_dim // 2
    frequency = theta ** (
        -torch.arange(half, device=key.device, dtype=torch.float32) / half
    )
    a, b = key[:, sink:, :rotary_dim].chunk(2, dim=-1)
    angle = torch.arange(sink, n, device=key.device)[:, None] * frequency
    cos, sin = angle.cos(), angle.sin()
    unrotated = torch.cat(
        (a * cos + b * sin, b * cos - a * sin, key[:, sink:, rotary_dim:]), dim=-1
    )
    mean = unrotated.mean(dim=1, keepdim=True)
    center = unrotated - mean
    covariance = center.transpose(1, 2) @ center / (n - sink)
    forecast = torch.arange(n, n + future, device=key.device)[:, None] * frequency
    cos, sin = forecast.cos().mean(dim=0), forecast.sin().mean(dim=0)
    a, b = mean[..., :rotary_dim].chunk(2, dim=-1)
    rotated = torch.cat(
        (a * cos - b * sin, a * sin + b * cos, mean[..., rotary_dim:]), dim=-1
    )
    estimate = (key * rotated).sum(-1) / width**0.5
    estimate += (key @ covariance * key).sum(-1) * (0.5 / width)
    square_norm = value.square().sum(-1)
    deployed = estimate.sum(dim=0) * (square_norm.sum(dim=0) + 1e-8).sqrt()
    per_head = estimate * (square_norm + 1e-8).sqrt()
    deployed[:sink] = deployed[sink:].max() + 1
    per_head[:, :sink] = per_head[:, sink:].amax(dim=1, keepdim=True) + 1
    return per_head.T, deployed


def output_metrics(weight, n_kv=KV_HEADS, groups=GROUPS, head_dim=HEAD_DIM):
    weight = (
        weight.float()
        .reshape(weight.shape[0], n_kv, groups, head_dim)
        .permute(1, 2, 0, 3)
    )
    return weight.transpose(-1, -2)[:, :, None] @ weight[:, None, :]


def loo_joint(logits, values, metrics, n_ctx):
    """Return ungated exact joint W_O influence for each (KV, row, prefix token)."""
    import torch

    attn = logits.softmax(-1, dtype=torch.float32)
    output = attn @ values[:, None]
    context = attn[..., :n_ctx]
    coeff = context / (1 - context).clamp_min(torch.finfo(context.dtype).tiny)
    # Large odds amplify rounding of 1-p and O-v. Use a directly normalized
    # complement for the (at most one per head and row) high-probability entry.
    dominant = (context > 0.9).nonzero(as_tuple=True)
    dv = values[:, :n_ctx]
    differences = {}
    if dominant[0].numel():
        kvs, heads, rows, cols = dominant
        masked = logits[kvs, heads, rows].clone()
        masked.scatter_(1, cols[:, None], -torch.inf)
        without = (masked.softmax(-1)[:, None] @ values[kvs]).squeeze(1)
        coeff[dominant] = context[dominant]
        for kv in range(values.shape[0]):
            indices = kvs == kv
            differences[kv] = (
                heads[indices],
                rows[indices],
                cols[indices],
                without[indices],
            )

    result = []
    for kv, (v, o, c, metric) in enumerate(zip(dv, output, coeff, metrics)):
        vm = v @ metric
        a = (vm * v).sum(-1)
        blocks = []
        for start in range(0, o.shape[1], 16):
            stop = min(start + 16, o.shape[1])
            block = o[:, start:stop]
            om = block[:, None] @ metric
            b = om @ v.T
            d = (om * block[None, :]).sum(-1)
            term = a[:, :, None, :] - b - b.transpose(0, 1) + d[..., None]
            cc = c[:, start:stop]
            sq = (cc[:, None] * cc[None, :] * term).sum((0, 1))
            if kv in differences:
                _, rows, cols, _ = differences[kv]
                in_block = (rows >= start) & (rows < stop)
                sq[rows[in_block] - start, cols[in_block]] = 0
            blocks.append(sq.clamp_min(0).sqrt())
        influence = torch.cat(blocks, dim=0)
        if kv in differences:
            heads, rows, cols, without = differences[kv]
            pairs, inverse = torch.unique(rows * n_ctx + cols, return_inverse=True)
            row, col = pairs // n_ctx, pairs % n_ctx
            delta = o[:, row] - v[col]
            delta[heads, inverse] = without - v[cols]
            delta *= c[:, row, col].unsqueeze(-1)
            sq = torch.einsum("gpd,ghde,hpe->p", delta, metric, delta)
            influence[row, col] = sq.clamp_min(0).sqrt()
        result.append(influence)
    return torch.stack(result), attn, output


class PrefixSnapshot:
    """Save only mutable prefix state. Dynamic K/V append replaces the backing tensors."""

    def __init__(self, cache):
        self.layers = []
        for layer in cache.layers:
            state = {}
            for name in (
                "keys",
                "values",
                "compressed_states",
                "compression_tails",
                "conv_states",
                "recurrent_states",
                "cumulative_length_linear",
                "has_previous_state",
                "conv_kernel_size",
                "is_conv_states_initialized",
                "is_recurrent_states_initialized",
            ):
                if hasattr(layer, name):
                    state[name] = self.copy_value(name, getattr(layer, name))
            self.layers.append((layer, state))

    @staticmethod
    def copy_value(name, value):
        from torch import Tensor

        def copy_leaf(leaf):
            return leaf.clone() if isinstance(leaf, Tensor) else leaf

        if isinstance(value, dict):
            return {key: copy_leaf(leaf) for key, leaf in value.items()}
        if isinstance(value, list):
            return [copy_leaf(leaf) for leaf in value]
        if isinstance(value, tuple):
            return tuple(copy_leaf(leaf) for leaf in value)
        return value if name in ("keys", "values") else copy_leaf(value)

    def restore(self):
        for layer, state in self.layers:
            for name, value in state.items():
                setattr(layer, name, self.copy_value(name, value))


class QwenPipeline:
    def __init__(self, model, tokenizer, stack):
        import torch
        from transformers import DynamicCache

        self.torch, self.model, self.tokenizer = torch, model, tokenizer
        self.cache_type = DynamicCache
        backups = [
            module
            for module in model.modules()
            if type(module).__name__ == "Qwen4MoeTextModel"
        ]
        require(len(backups) == 1, "Expected one Qwen4MoeTextModel")
        self.layers = backups[0].layers
        self.config = backups[0].config
        architecture(self.layers)
        self.module = inspect.getmodule(type(self.layers[FULL_LAYERS[0]].self_attn))
        require(
            self.config._attn_implementation == "sdpa", "Expected SDPA for QSA masking"
        )
        for li in FULL_LAYERS:
            layer = self.layers[li].self_attn
            for module in (layer, layer.indexer):
                require(
                    {"hidden_states", "position_embeddings", "attention_mask"}
                    <= inspect.signature(module.forward).parameters.keys(),
                    f"Unexpected QSA forward signature at layer {li}",
                )
        self.cache_arg = (
            "cache"
            if "cache" in inspect.signature(model.forward).parameters
            else "past_key_values"
        )
        self.eos = set()
        for ids in (model.generation_config.eos_token_id, tokenizer.eos_token_id):
            self.eos.update(ids if isinstance(ids, (tuple, list)) else [ids])
        self.eos.discard(None)
        require(bool(self.eos), "No EOS tokens found")
        self.device = torch.device("cuda:0")
        self.metrics = {}
        self.allowed_prefix = None
        self.dense_length = 0
        self.feature_length = 0
        self.gdn_index = None
        self.indexer_index = None
        self.attention_index = None
        self.capture_indexer = False
        self.features, self.raw_indexer = {}, {}
        self.indexer_hits = set()
        self.mask_hits = set()

        for li in LINEAR_LAYERS:
            layer = self.layers[li].linear_attn
            if callable(getattr(layer, "chunk_gated_delta_rule", None)):
                original = layer.chunk_gated_delta_rule
                stack.enter_context(
                    patch.object(
                        layer, "chunk_gated_delta_rule", self.wrap_kernel(original, li)
                    )
                )
            else:
                stack.enter_context(
                    patch.object(layer, "forward", self.wrap_gdn(layer.forward, li))
                )
        if hasattr(self.module, "torch_chunk_gated_delta_rule"):
            original = self.module.torch_chunk_gated_delta_rule
            stack.enter_context(
                patch.object(
                    self.module,
                    "torch_chunk_gated_delta_rule",
                    self.wrap_kernel(original),
                )
            )
        self.prepare_groups = self.module.prepare_compression_groups
        self.native_mask = self.module.build_attention_mask_from_topk
        stack.enter_context(
            patch.object(self.module, "prepare_compression_groups", self.capture_groups)
        )
        stack.enter_context(
            patch.object(
                self.module, "build_attention_mask_from_topk", self.mask_attention
            )
        )
        for li in FULL_LAYERS:
            attention = self.layers[li].self_attn
            indexer = attention.indexer
            stack.enter_context(
                patch.object(
                    attention, "forward", self.wrap_attention(attention.forward, li)
                )
            )
            stack.enter_context(
                patch.object(indexer, "forward", self.wrap_indexer(indexer.forward, li))
            )

    def wrap_attention(self, original, li):
        @wraps(original)
        def wrapper(*args, **kwargs):
            self.attention_index = li
            try:
                return original(*args, **kwargs)
            finally:
                self.attention_index = None

        return wrapper

    def wrap_gdn(self, original, li):
        @wraps(original)
        def wrapper(*args, **kwargs):
            self.gdn_index = li
            try:
                return original(*args, **kwargs)
            finally:
                self.gdn_index = None

        return wrapper

    def wrap_kernel(self, original, li=None):
        @wraps(original)
        def wrapper(*args, **kwargs):
            index = self.gdn_index if li is None else li
            n = self.feature_length
            if n and index is not None:
                value, g, beta = kernel_arguments(args, kwargs)
                require(
                    index not in self.features
                    and value.shape[0] == 1
                    and value.shape[1] >= n
                    and value.shape[2:] == (32, 128),
                    f"Unexpected GDN kernel input at layer {index}",
                )
                feats = (
                    self.torch.stack(
                        (
                            beta[0, :n].float().clamp(0, 1),
                            g[0, :n].float().clamp(max=0),
                            value[0, :n].float().norm(dim=-1).clamp(min=0),
                        ),
                        dim=-1,
                    )
                    .half()
                    .cpu()
                    .numpy()
                )
                require(
                    feats.shape == (n, 32, 3) and np.isfinite(feats).all(),
                    f"Bad GDN feature capture at layer {index}",
                )
                self.features[index] = feats
            return original(*args, **kwargs)

        return wrapper

    def capture_groups(self, states, attention_mask, *args, **kwargs):
        if self.capture_indexer:
            li = self.indexer_index
            require(
                li in FULL_LAYERS and li not in self.raw_indexer,
                "Unexpected indexer compression call",
            )
            self.raw_indexer[li] = states.detach()
        return self.prepare_groups(states, attention_mask, *args, **kwargs)

    def wrap_indexer(self, original, li):
        signature = inspect.signature(original)

        @wraps(original)
        def wrapper(*args, **kwargs):
            self.indexer_index = li
            try:
                if self.allowed_prefix is not None:
                    bound = signature.bind(*args, **kwargs)
                    mask = bound.arguments["attention_mask"]
                    allowed, counts = compression_counts(
                        self.torch, self.allowed_prefix, mask.shape[-1] - 1, mask.device
                    )
                    bound.arguments["attention_mask"] = counts
                    indices = original(*bound.args, **bound.kwargs)
                    self.torch._assert_async(
                        (
                            (indices == -1)
                            | (
                                (indices >= 0)
                                & (indices < allowed.numel())
                                & allowed[indices.clamp(0, allowed.numel() - 1).long()]
                            )
                        ).all(),
                        "QSA indexer selected an evicted or invalid entry",
                    )
                    self.indexer_hits.add(li)
                    return indices
                indices = original(*args, **kwargs)
                if self.dense_length:
                    torch = self.torch
                    rows = torch.arange(1, self.dense_length + 1, device=indices.device)
                    torch._assert_async(
                        ((indices >= 0).sum(-1) == rows).all()
                        & ((indices >= -1) & (indices < rows[:, None])).all(),
                        "Stage 1 QSA indexer did not select the dense causal prefix",
                    )
                return indices
            finally:
                self.indexer_index = None

        return wrapper

    def mask_attention(self, config, topk_indices, query_states, kv_length):
        mask = self.native_mask(config, topk_indices, query_states, kv_length)
        if self.allowed_prefix is None:
            return mask
        torch = self.torch
        require(
            mask is not None and mask.dtype == torch.bool, "Unexpected QSA SDPA mask"
        )
        allowed = torch.ones(kv_length, device=mask.device, dtype=torch.bool)
        n = len(self.allowed_prefix)
        allowed[:n] = self.allowed_prefix.to(mask.device)
        valid = mask & allowed
        torch._assert_async(
            valid.any(-1).all(), "QSA replay has an empty attention row"
        )
        self.mask_hits.add(self.attention_index)
        return torch.zeros_like(valid, dtype=query_states.dtype).masked_fill_(
            ~valid, -torch.inf
        )

    def install_retention(self, cache, n_prefix, keep):
        self.allowed_prefix = None
        if keep is None:
            return
        torch = self.torch
        valid = np.zeros(n_prefix, dtype=bool)
        require(
            len(keep) > 0
            and np.array_equal(keep, np.unique(keep))
            and keep[0] >= 0
            and keep[-1] < n_prefix,
            "Invalid kept positions",
        )
        if len(keep) == n_prefix:
            return
        valid[keep] = True
        self.allowed_prefix = torch.as_tensor(valid, device=self.device)
        # The indexer compresses valid-token ranks. Re-pool only retained tokens,
        # with their original rotary phases, before scoring any suffix queries.
        require(
            self.raw_indexer.keys() == set(FULL_LAYERS),
            "Missing raw QSA indexer states",
        )
        for li, states in self.raw_indexer.items():
            indexer = self.layers[li].self_attn.indexer
            layer = cache.layers[li]
            kept = states.index_select(1, torch.as_tensor(keep, device=states.device))
            counts = torch.arange(len(keep) + 1, device=states.device)[None, :]
            groups, tail = self.prepare_groups(
                kept, counts, group_size=indexer.compress_ratio
            )
            rope_dim = (states.shape[-1] - indexer.index_head_dim) // 2
            keys, cos, sin = groups.split(
                (indexer.index_head_dim, rope_dim, rope_dim), dim=-1
            )
            pooled = indexer.k_layernorm(keys.float().mean(dim=2).to(keys.dtype))
            pooled = self.module.apply_rotary_pos_emb(
                pooled.unsqueeze(2),
                cos=cos[:, :, 0],
                sin=sin[:, :, 0],
                unsqueeze_dim=2,
            ).squeeze(2)
            require(
                set(layer.compressed_states) == {"indexer"}
                and set(layer.compression_tails) == {"indexer"},
                "Unexpected QSA compressed cache stream",
            )
            layer.compressed_states["indexer"] = pooled
            layer.compression_tails["indexer"] = tail

    def tensor(self, ids):
        embed = getattr(self.model, "get_input_embeddings", lambda: None)()
        target_dev = (
            embed.weight.device
            if embed is not None and getattr(embed, "weight", None) is not None
            else self.device
        )
        return self.torch.as_tensor(
            ids, dtype=self.torch.long, device=target_dev
        ).reshape(1, -1)

    def new_cache(self):
        return self.cache_type(config=self.config)

    def forward(self, ids, cache, logits_to_keep=1):
        output = self.model(
            input_ids=ids,
            use_cache=True,
            logits_to_keep=logits_to_keep,
            **{self.cache_arg: cache},
        )
        return output.logits[0]

    def greedy(self, logits, cache, limit, generator=None):
        tokens = []
        for step in range(limit):
            if generator is None:
                token = int(logits[-1].argmax().item())
            else:
                scores, ids = logits[-1].float().topk(50)
                chosen = self.torch.multinomial(
                    (scores / 0.8).softmax(-1), 1, generator=generator
                )
                token = int(ids[chosen].item())
            tokens.append(token)
            if token in self.eos or step + 1 == limit:
                break
            logits = self.forward(self.tensor([token]), cache)
        return tokens

    @contextmanager
    def capture(self, n, indexer=False):
        self.features, self.raw_indexer = {}, {}
        self.feature_length, self.capture_indexer = n, indexer
        try:
            yield
        finally:
            self.feature_length, self.capture_indexer = 0, False

    def feature_array(self):
        require(self.features.keys() == set(LINEAR_LAYERS), "Missing GDN feature layer")
        return np.stack([self.features[li] for li in LINEAR_LAYERS])

    def label(self, prefix, future, record=False, check=False):
        torch = self.torch
        n, rows = len(prefix), len(future)
        require(
            0 < n <= MAX_CTX and 0 < rows <= MAX_FUTURE and n + rows <= INDEX_BUDGET,
            "Invalid dense Stage 1 document length",
        )
        cache = self.new_cache()
        gates, influences = {}, {}
        checks = {
            "gate_a_checks": 0,
            "gate_a_max_abs": 0.0,
            "gate_b_max_rel_l2": 0.0,
            "gate_c_max_error": 0.0,
        }
        rng = np.random.default_rng(20261228)
        assignments = Counter(rng.integers(len(FULL_LAYERS), size=16)) if check else {}

        def read_layer(module, args, kwargs, output):
            li = module.layer_idx
            fi = FULL_LAYERS.index(li)
            require(li not in influences, f"Duplicate QSA label layer {li}")
            inputs = bound_forward(module, args, kwargs)
            hidden = inputs["hidden_states"]
            start = 0 if record else n
            qg = module.q_proj(hidden[:, start:]).view(1, -1, Q_HEADS, HEAD_DIM * 2)
            q_raw, gate_raw = qg.chunk(2, dim=-1)
            if record:
                gates[li] = gate_raw[0, :n].float().sigmoid().mean((0, 2)).cpu().numpy()
            queries = module.q_norm(q_raw[:, -rows:]).transpose(1, 2)
            cos, sin = (
                tensor[..., -rows:, :] for tensor in inputs["position_embeddings"]
            )
            queries = self.module.apply_rotary_pos_emb(queries, cos=cos, sin=sin)
            layer_cache = cache.layers[li]
            keys, values = layer_cache.keys[0].float(), layer_cache.values[0].float()
            require(
                keys.shape == values.shape == (KV_HEADS, n + rows, HEAD_DIM),
                "QSA cache shape mismatch",
            )
            logits = queries[0].float().reshape(
                KV_HEADS, GROUPS, rows, HEAD_DIM
            ) @ keys[:, None].transpose(-1, -2)
            logits *= module.scaling
            pos = torch.arange(n + rows, device=keys.device)
            logits.masked_fill_(pos[None, :] > pos[n:, None], -torch.inf)
            weight = module.o_proj.weight.float()
            if li not in self.metrics:
                self.metrics[li] = output_metrics(weight)
            u, attn, attention_output = loo_joint(logits, values, self.metrics[li], n)
            influences[li] = u.amax(1).cpu().numpy()
            if not check:
                return
            row_error = float((attn.sum(-1) - 1).abs().max())
            require(row_error < 1e-4, f"GATE-C failed at layer {li}: {row_error}")
            checks["gate_c_max_error"] = max(checks["gate_c_max_error"], row_error)
            reproduced = attention_output.permute(2, 0, 1, 3).reshape(rows, -1)
            reproduced = reproduced * gate_raw[0, -rows:].float().sigmoid().reshape(
                rows, -1
            )
            bias = module.o_proj.bias
            reproduced = torch.nn.functional.linear(
                reproduced, weight, bias.float() if bias is not None else None
            )
            actual = output[0][0, n:].float()
            rel = float(
                (
                    (reproduced - actual).norm(dim=-1)
                    / actual.norm(dim=-1).clamp_min(1e-12)
                ).max()
            )
            require(rel < 5e-2, f"GATE-B failed at layer {li}: {rel}")
            checks["gate_b_max_rel_l2"] = max(checks["gate_b_max_rel_l2"], rel)
            for _ in range(assignments.get(fi, 0)):
                kv, row, col = (int(rng.integers(end)) for end in (KV_HEADS, rows, n))
                masked = logits[kv, :, row].clone()
                masked[:, col] = -torch.inf
                without = masked.softmax(-1) @ values[kv]
                group = weight[:, kv * GROUPS * HEAD_DIM : (kv + 1) * GROUPS * HEAD_DIM]
                direct = (
                    group @ (attention_output[kv, :, row] - without).reshape(-1)
                ).norm()
                error = float((direct - u[kv, row, col]).abs())
                tolerance = float(1e-3 * direct + 1e-4 * u[kv, row].max())
                require(
                    error <= tolerance,
                    f"GATE-A failed at layer {li}: {error} > {tolerance}",
                )
                checks["gate_a_checks"] += 1
                checks["gate_a_max_abs"] = max(checks["gate_a_max_abs"], error)

        self.dense_length = n + rows
        try:
            with ExitStack() as stack:
                for li in FULL_LAYERS:
                    stack.enter_context(
                        self.layers[li].self_attn.register_forward_hook(
                            read_layer, with_kwargs=True
                        )
                    )
                stack.enter_context(self.capture(n if record else 0))
                self.forward(self.tensor(prefix + future), cache)
        finally:
            self.dense_length = 0
        require(influences.keys() == set(FULL_LAYERS), "Missing QSA LOO label layer")
        require(
            not check or checks["gate_a_checks"] == 16, "Incorrect GATE-A check count"
        )
        raw = np.stack([influences[li] for li in FULL_LAYERS])
        if record:
            require(gates.keys() == set(FULL_LAYERS), "Missing QSA gate layer")
            return (
                raw,
                self.feature_array(),
                np.stack([gates[li] for li in FULL_LAYERS]),
                checks,
            )
        return raw

    def prefill_screen(self, prefix, scorers):
        torch = self.torch
        cache = self.new_cache()
        with self.capture(len(prefix), indexer=True):
            self.forward(self.tensor(prefix), cache)
        features = self.feature_array()
        require(
            self.raw_indexer.keys() == set(FULL_LAYERS),
            "Missing indexer prefill capture",
        )
        config = getattr(self.model.config, "text_config", None) or self.config
        rope = getattr(config, "rope_parameters", None) or {}
        theta = float(
            rope.get("rope_theta")
            or getattr(config, "rope_theta", None)
            or 10_000_000.0
        )
        partial_rotary_factor = rope.get(
            "partial_rotary_factor", getattr(config, "partial_rotary_factor", None)
        )
        rotary_dim = int(
            HEAD_DIM
            * (0.25 if partial_rotary_factor is None else partial_rotary_factor)
        )
        scores, norms, deployed = [], [], []
        for fi, li in enumerate(FULL_LAYERS):
            layer = cache.layers[li]
            k, v = layer.keys[0].float(), layer.values[0].float()
            require(
                k.shape == v.shape == (2, len(prefix), HEAD_DIM),
                "Bad QSA screen prefill cache",
            )
            norms.append(k.norm(dim=-1).T.cpu().numpy())
            deployed.append(
                expected_attention(k, v, theta, rotary_dim=rotary_dim)[1].cpu().numpy()
            )
            rows = torch.from_numpy(feature_matrix(features, fi)).to(self.device)
            by_head = []
            for kv in range(2):
                mu, sd, w1, b1, w2, b2 = scorers[fi, kv]
                hidden = torch.nn.functional.gelu(
                    torch.nn.functional.linear((rows - mu) / sd, w1, b1)
                )
                by_head.append(
                    torch.nn.functional.linear(hidden, w2, b2)
                    .sigmoid()
                    .squeeze(1)
                    .cpu()
                    .numpy()
                )
            scores.append(np.stack(by_head, axis=-1))
        return cache, np.stack(scores), np.stack(norms), np.stack(deployed)

    @contextmanager
    def replay(self, cache, snapshot, n_prefix, keep):
        snapshot.restore()
        self.indexer_hits.clear()
        self.mask_hits.clear()
        try:
            self.install_retention(cache, n_prefix, keep)
            yield
            if self.allowed_prefix is not None:
                require(
                    self.indexer_hits == set(FULL_LAYERS)
                    and self.mask_hits == set(FULL_LAYERS),
                    "QSA replay did not reach both hooks at every full-attention layer",
                )
        finally:
            self.allowed_prefix = None


def label_stage(pipeline, docs, max_rollout_docs, work, report):
    gate_sum = np.zeros((10, 16), dtype=np.float64)
    tokens = 0
    checks = None
    records = []
    for idx, doc in enumerate(docs):
        raw, features, gates, diagnostics = pipeline.label(
            doc.prefix, doc.future, record=True, check=idx == 0
        )
        if idx == 0:
            checks = diagnostics
        gate_sum += gates * len(doc.prefix)
        tokens += len(doc.prefix)
        path = work / f"doc_{idx:03d}.npz"
        provisional = {"raw_umax": raw} if idx < max_rollout_docs else {}
        np.savez(path, feats=features, label_umax=normalize_labels(raw), **provisional)
        records.append(path)
        if idx % 10 == 0 or idx + 1 == len(docs):
            report(f"Stage 1 labels {idx + 1}/{len(docs)}")

    rolled, rollouts = 0, 0
    if max_rollout_docs:
        try:
            with time_limit(240, "rollout budget"):
                for idx, doc in enumerate(docs[:max_rollout_docs]):
                    with np.load(records[idx], allow_pickle=False) as record:
                        raw, features = record["raw_umax"], record["feats"]
                    cache = pipeline.new_cache()
                    logits = pipeline.forward(pipeline.tensor(doc.prefix), cache)
                    snapshot = PrefixSnapshot(cache)
                    generator = pipeline.torch.Generator(
                        device=logits.device
                    ).manual_seed(idx)
                    for sampler in (None, generator):
                        snapshot.restore()
                        continuation = pipeline.greedy(logits, cache, 48, sampler)
                        raw = np.maximum(raw, pipeline.label(doc.prefix, continuation))
                        replacement = records[idx].with_suffix(".rollout.npz")
                        np.savez(
                            replacement,
                            feats=features,
                            label_umax=normalize_labels(raw),
                        )
                        replacement.replace(records[idx])
                        rollouts += 1
                    rolled += 1
        except TimeLimit as exc:
            if str(exc) != "rollout budget":
                raise
            report(
                f"Stage 1 rollout time cap reached after {rollouts} completed rollouts"
            )

    gate = gate_table(gate_sum, tokens, len(docs))
    stats = {
        "documents": len(docs),
        "tokens": tokens,
        "subset_counts": dict(Counter(d.subset for d in docs)),
        "source_counts": dict(Counter(d.source for d in docs)),
        "leaked_documents": 0,
        "max_context_tokens": max(len(d.prefix) for d in docs),
        "max_future_tokens": max(len(d.future) for d in docs),
        "rollout_documents_with_both": rolled,
        "rollouts": rollouts,
        "doc0": checks,
    }
    return records, gate, stats


def head_validation(prediction, truth):
    def rankdata(values):
        _, groups, counts = np.unique(values, return_inverse=True, return_counts=True)
        return (counts.cumsum() - (counts - 1) * 0.5)[groups]

    ranks = np.stack((rankdata(prediction), rankdata(truth)))
    rho = None if not np.all(ranks.std(axis=1)) else float(np.corrcoef(ranks)[0, 1])
    out = {"rho": rho}
    po = np.argsort(-prediction, kind="stable")
    to = np.argsort(-truth, kind="stable")
    for frac in (0.10, 0.20):
        k = min(len(truth), max(4, int(frac * len(truth))))
        out[f"overlap@{frac:.2f}"] = float(np.intersect1d(po[:k], to[:k]).size / k)
        denom = float(truth[to[:k]].sum())
        out[f"cov@{frac:.2f}"] = (
            float(truth[po[:k]].sum()) / denom if denom > 0 else None
        )
    return out


def mean_defined(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def train_stage(records, epochs, report):
    import torch

    device = "cuda:0"
    rng = np.random.default_rng(0)
    validation_count = max(1, round(0.10 * len(records)))
    split = rng.permutation(len(records))
    validation, train = split[:validation_count], split[validation_count:]

    def data(fi, idx):
        with np.load(records[idx], allow_pickle=False) as record:
            features, labels = record["feats"], record["label_umax"][fi].T
        return feature_matrix(features, fi), labels

    def fit_layer(fi, indices):
        parts = [data(fi, idx) for idx in indices]
        x = torch.from_numpy(np.concatenate([part[0] for part in parts])).to(device)
        y = torch.from_numpy(np.concatenate([part[1] for part in parts])).to(device)
        del parts
        sd, mu = torch.std_mean(x.double(), dim=0, correction=int(len(x) > 1))
        mu, sd = mu.float(), sd.float() + 1e-6
        x.sub_(mu).div_(sd)
        torch.manual_seed(0)
        width = x.shape[1]
        heads = torch.nn.ModuleList(
            [
                torch.nn.Sequential(
                    torch.nn.Linear(width, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)
                )
                for _ in range(2)
            ]
        ).to(device)
        opt = torch.optim.AdamW(heads.parameters(), lr=2e-3, weight_decay=1e-2)
        criterion = torch.nn.BCEWithLogitsLoss()
        generator = torch.Generator(device=device).manual_seed(0)
        for _ in range(epochs):
            for batch in torch.randperm(
                len(x), device=device, generator=generator
            ).split(4096):
                xb, yb = x[batch], y[batch]
                loss = sum(
                    criterion(head(xb).squeeze(1), yb[:, kv])
                    for kv, head in enumerate(heads)
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                for head in heads:
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
        return heads.eval(), mu, sd

    metrics, arrays = {}, {}
    for fi, li in enumerate(FULL_LAYERS):
        report(f"Stage 2 held-out fit layer {li}")
        heads, mu, sd = fit_layer(fi, train)
        rows = [[], []]
        with torch.no_grad():
            for idx in validation:
                x, y = data(fi, idx)
                normalized_x = (torch.from_numpy(x).to(device) - mu) / sd
                for kv, head in enumerate(heads):
                    score = head(normalized_x).squeeze(1).sigmoid().cpu().numpy()
                    rows[kv].append(head_validation(score, y[:, kv]))
        metrics[str(li)] = {
            str(kv): {
                key: mean_defined([row[key] for row in values]) for key in values[0]
            }
            for kv, values in enumerate(rows)
        }
    for fi, li in enumerate(FULL_LAYERS):
        report(f"Stage 2 full refit layer {li}")
        heads, mu, sd = fit_layer(fi, np.arange(len(records)))
        for kv, head in enumerate(heads):
            for name, tensor in zip(
                ("mu", "sd", "W1", "b1", "W2", "b2"),
                (mu, sd, head[0].weight, head[0].bias, head[2].weight, head[2].bias),
            ):
                arrays[scorer_prefix(fi, kv) + name] = (
                    tensor.detach().cpu().numpy().copy()
                )
    return arrays, {
        "n_docs": len(records),
        "heldout_doc_indices": validation.tolist(),
        "per_layer_head": metrics,
    }


def teacher_kl(full, replay):
    """Mean KL at each forced token over the full vocab and reference top 20."""

    require(
        full.shape == replay.shape and full.ndim == 2 and full.shape[0] > 0,
        "Invalid KL logits",
    )
    full, replay = full.float(), replay.to(full.device).float()
    p, q = full.log_softmax(-1), replay.log_softmax(-1)
    full_kl = (p.exp() * (p - q)).sum(-1).clamp_min(0).mean().item()
    top, ids = full.topk(min(20, full.shape[-1]), dim=-1)
    p, q = top.log_softmax(-1), replay.gather(-1, ids).log_softmax(-1)
    top_kl = (p.exp() * (p - q)).sum(-1).clamp_min(0).mean().item()
    require(math.isfinite(full_kl) and math.isfinite(top_kl), "Nonfinite KL")
    return {"top20_kl": top_kl, "full_vocab_kl": full_kl}


def screen_summary(rows):
    n = len(rows)
    decided = [row for row in rows if row["decidable"]]
    scored = len(decided)
    strict = sum(row["strict"] for row in decided)
    lenient = sum(row["lenient"] for row in decided)
    return {
        "n_items": n,
        "n_scored": scored,
        "n_undecidable": n - scored,
        "strict_correct": strict,
        "lenient_correct": lenient,
        "strict_accuracy": strict / scored if scored else None,
        "lenient_accuracy": lenient / scored if scored else None,
        "format_gap": (lenient - strict) / scored if scored else None,
        "mean_top20_kl": mean_defined([row["top20_kl"] for row in rows]),
        "mean_full_vocab_kl": mean_defined([row["full_vocab_kl"] for row in rows]),
    }


def screen_stage(pipeline, items, arrays, gate, report, progress, progress_path):
    torch = pipeline.torch
    scorers = {
        (fi, kv): [
            torch.from_numpy(arrays[scorer_prefix(fi, kv) + name]).to(pipeline.device)
            for name in ("mu", "sd", "W1", "b1", "W2", "b2")
        ]
        for fi in range(10)
        for kv in range(2)
    }
    summaries, per_item = {}, progress["items"]
    for idx, item in enumerate(items):
        report(f"Stage 3 screen {idx + 1}/{len(items)} {item['id']}")
        prefix = tokenize(pipeline.tokenizer, item["prefix"])
        suffix = tokenize(pipeline.tokenizer, item["suffix"])
        n = len(prefix)
        require(
            n > 16 and suffix, "EA item has insufficient context or an empty suffix"
        )
        cache, scores, knorm, ea = pipeline.prefill_screen(prefix, scorers)
        snapshot = PrefixSnapshot(cache)
        suffix_ids = pipeline.tensor(suffix)
        if idx == 0:
            with pipeline.replay(cache, snapshot, n, None):
                native = pipeline.forward(suffix_ids, cache, logits_to_keep=len(suffix))
            with pipeline.replay(cache, snapshot, n, np.arange(n)):
                identity = pipeline.forward(
                    suffix_ids, cache, logits_to_keep=len(suffix)
                )
            identity_diff = float((native.float() - identity.float()).abs().max())
            identity_kl = teacher_kl(native, identity)["top20_kl"]
            require(
                identity_diff < 0.25 and identity_kl < 1e-3,
                f"QSA A/A failed: max logit diff={identity_diff}, top20 KL={identity_kl}",
            )
            with pipeline.replay(cache, snapshot, n, np.r_[0:8, n - 8 : n]):
                evicted = pipeline.forward(
                    suffix_ids, cache, logits_to_keep=len(suffix)
                )
            eviction_diff = float((native.float() - evicted.float()).abs().max())
            require(
                eviction_diff > 1e-2 and math.isfinite(eviction_diff),
                f"QSA anti-no-op failed: max logit diff={eviction_diff}",
            )
            progress["hook_sanity"] = {
                "identity_max_abs_logit_diff": identity_diff,
                "identity_top20_kl": identity_kl,
                "eviction_max_abs_logit_diff": eviction_diff,
            }
        # Generate FULL from exactly the same prefix/suffix used for the controls.
        with pipeline.replay(cache, snapshot, n, None):
            full_tokens = pipeline.greedy(
                pipeline.forward(suffix_ids, cache), cache, 16
            )
        tf_ids = pipeline.tensor(suffix + full_tokens[:-1])
        with pipeline.replay(cache, snapshot, n, None):
            reference = pipeline.forward(tf_ids, cache, logits_to_keep=len(full_tokens))
        rows = {}

        def add_row(name, kept, tokens, kl, item=item, rows=rows):
            response = pipeline.tokenizer.decode(tokens, skip_special_tokens=True)
            row = {
                "id": item["id"],
                "kind": item["kind"],
                "kept": kept,
                "response": response,
                "answer_tokens": len(tokens),
                **niah_score(response, item["expected"]),
                **kl,
            }
            require(row["decidable"], f"Missing EA reference for {item['id']}")
            rows[name] = row

        add_row("full", n, full_tokens, {"top20_kl": 0.0, "full_vocab_kl": 0.0})
        rankings = score_arms(scores, gate, knorm, ea, idx)
        for keep in KEEPS:
            for name in ARMS:
                block_size = BLOCK_SIZE if name.startswith("gatesight_block4_") else 1
                positions = keep_positions(rankings[name], keep, block_size=block_size)
                with pipeline.replay(cache, snapshot, n, positions):
                    logits = pipeline.forward(suffix_ids, cache)
                    tokens = pipeline.greedy(logits, cache, 16)
                with pipeline.replay(cache, snapshot, n, positions):
                    forced = pipeline.forward(
                        tf_ids, cache, logits_to_keep=len(full_tokens)
                    )
                add_row(
                    f"{name}@{keep:.1f}",
                    len(positions),
                    tokens,
                    teacher_kl(reference, forced),
                )
        per_item.append({"id": item["id"], "prefix_tokens": n, "arms": rows})
        if len(per_item) % 15 == 0:
            write_json(progress_path, progress)
    for arm in per_item[0]["arms"]:
        rows = [item["arms"][arm] for item in per_item]
        summaries[arm] = {
            **screen_summary(rows),
            "per_kind": {
                kind: screen_summary([row for row in rows if row["kind"] == kind])
                for kind in KINDS
            },
        }
    return {
        **gatesight_verdicts(summaries),
        "fixture_sha256": FIXTURE_SHA256,
        "scorer_id": "epyc.niah_scorer.strict_lenient.v1",
        "top20_kl_definition": "KL on FULL's top 20 ids, renormalized on those ids for both distributions",
        "hook_sanity": progress["hook_sanity"],
        "arms": summaries,
        "items": per_item,
    }


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def run(args, work, plan, report, started):
    stage1 = stage2 = stage3 = progress = None
    status, timeout = "ok", None
    receipt = work / f"{EXPERIMENT}.json"
    progress_path = work / SCREEN_PROGRESS_NAME
    files = [receipt]
    try:
        with time_limit(
            args.max_runtime_sec - (time.monotonic() - started),
            "maximum experiment runtime",
        ):
            report("validating fixture")
            items = load_fixture(args.fixture)
            model, tokenizer = load_model(report)
            import torch

            with ExitStack() as stack:
                pipeline = QwenPipeline(model, tokenizer, stack)
                report("Stage 1 collecting zero-overlap documents")
                docs = collect_docs(tokenizer, items, args.n_docs, report)
                with torch.no_grad():
                    records, gate, stage1 = label_stage(
                        pipeline, docs, args.max_rollout_docs, work, report
                    )
                pipeline.metrics.clear()
                arrays, stage2 = train_stage(records, args.epochs, report)
                meta = {
                    **model_metadata(),
                    "epochs": args.epochs,
                    "n_docs": len(docs),
                    "tokens_per_doc": MAX_CTX,
                    "batch_size": 4096,
                    "validation": stage2,
                    "loss": "BCEWithLogitsLoss",
                    "optimizer": "AdamW",
                    "learning_rate": 2e-3,
                    "weight_decay": 1e-2,
                    "gradient_clip_norm": 1.0,
                }
                write_json(work / GATE_NAME, gate)
                files.append(work / GATE_NAME)
                pending_scorers = work / "pending_scorers.npz"
                save_scorers(pending_scorers, arrays, meta)
                pending_scorers.replace(work / NPZ_NAME)
                files.append(work / NPZ_NAME)
                with torch.no_grad():
                    progress = {
                        "total_items": len(items),
                        "hook_sanity": None,
                        "items": [],
                    }
                    stage3 = screen_stage(
                        pipeline, items, arrays, gate, report, progress, progress_path
                    )
    except TimeLimit as exc:
        status, timeout = "partial", str(exc)
        stage3 = progress
        report(f"time limit reached ({timeout})")
    if progress is not None:
        write_json(progress_path, progress)
        files.append(progress_path)
    report("packing verified outputs")
    write_json(
        receipt,
        {
            "experiment": EXPERIMENT,
            "status": status,
            **({"timeout": timeout} if timeout is not None else {}),
            "plan": plan,
            "stage1": stage1,
            "stage2": stage2,
            "stage3": stage3,
            "verdict": stage3.get("verdict") if stage3 is not None else None,
            "elapsed_seconds": time.monotonic() - started,
        },
    )
    sums = work / "SHA256SUMS"
    sums.write_text(
        "".join(f"{sha256_file(file)}  {file.name}\n" for file in files),
        encoding="utf-8",
    )
    pack_atomic(args.out_tar, [*files, sums])


def main(argv=None):
    parser = argparse.ArgumentParser(description=EXPERIMENT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--out-tar", type=Path, default=Path("/content/gatesight_qwen4_out.tar.gz")
    )
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--n-docs", type=int, default=500)
    parser.add_argument("--max-rollout-docs", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--max-runtime-sec", type=float, default=MAX_RUNTIME_SEC)
    args = parser.parse_args(argv)
    if (
        args.n_docs < 2
        or args.max_rollout_docs < 0
        or args.epochs < 1
        or not math.isfinite(args.max_runtime_sec)
        or not 0 < args.max_runtime_sec <= MAX_RUNTIME_SEC
    ):
        parser.error(
            "Require at least two docs, nonnegative rollout count, positive epochs and runtime in (0, 1950] seconds"
        )
    plan = {
        "experiment": EXPERIMENT,
        **model_metadata(),
        "archive": str(args.out_tar),
        "fixture": str(args.fixture),
        "fixture_sha256": FIXTURE_SHA256,
        "n_docs": args.n_docs,
        "max_rollout_docs": min(args.n_docs, args.max_rollout_docs),
        "epochs": args.epochs,
        "tokens_per_doc": MAX_CTX,
        "max_runtime_sec": args.max_runtime_sec,
        "indexer_budget": INDEX_BUDGET,
        "keeps": list(KEEPS),
        "arms": ["full", *ARMS],
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, **plan}, allow_nan=False))
        return 0
    started, stop = time.monotonic(), threading.Event()
    stage = "start"

    def log(value):
        print(
            f"{EXPERIMENT} {time.monotonic() - started:.1f}s {value}",
            file=sys.stderr,
            flush=True,
        )

    def report(value):
        nonlocal stage
        stage = value
        log(value)

    def heartbeat():
        while not stop.wait(20):
            log(stage)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        args.out_tar.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f"{EXPERIMENT}-", dir=args.out_tar.parent
        ) as directory:
            run(args, Path(directory), plan, report, started)
        print(args.out_tar, flush=True)
        return 0
    finally:
        stop.set()
        thread.join()


if __name__ == "__main__":
    raise SystemExit(main())
