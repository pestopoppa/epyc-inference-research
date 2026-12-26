"""Standalone Colab experiment and standard-library analysis for Pilot B.

The receipt uses arms keyed by arm name, with paired correctness vectors,
WikiText-2 perplexity and spectral diagnostics for each view.
"""

import argparse
import ast
import copy
from decimal import Decimal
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

PILOT = "COLAB-JEPA-PILOT-B-AUX-SFT-1"
RECEIPT = "JEPA-PILOT-B-SFT-1.json"
OUTPUT = Path("/content/w7_t4_jepa_b_out.tar.gz")
N600_PILOT = "COLAB-JEPA-PILOT-B-POWERED-N600-1"
N600_RECEIPT = "JEPA-PILOT-B-POWERED-N600-1.json"
N600_OUTPUT = Path("/content/w7b_t2_jepa_b_n600_out.tar.gz")
N600_GSM8K_EVAL = 360
N600_MBPP_EVAL = 240
N600_WALL_SECONDS = 1500
MODEL = "Qwen/Qwen3-1.7B"
ARMS = ("untouched_base", "plain_sft", "jepa_aux_sft")
GO = "GO_PROMOTE"
STOP = "STOP_NO_PROMOTE"
WALL_SECONDS = 3600
PACK_RESERVE = 45
OVERLAP_LIMIT = 0.02
SEED = 42
STEPS = 300
LR = 5e-5
PPL_TOKENS = 65_000
TARGET_MODULES = "q_proj k_proj v_proj o_proj gate_proj up_proj down_proj".split()
CONFIG = {
    "arms": {
        "untouched_base": {},
        "plain_sft": {"step_budget": STEPS, "seed": SEED},
        "jepa_aux_sft": {"step_budget": STEPS, "seed": SEED},
    },
    "budget_cap_g4_hours": 1.0,
    "overlap_ngram": 13,
    "overlap_limit": OVERLAP_LIMIT,
    "online_view": "context",
    "target_view": "answer",
    "predictor_layers": 2,
    "ema_decay": 0.996,
    "jepa_lambda": 0.25,
}

N600_CONFIG = dict(
    CONFIG, preset="n600", overlap_limit=0.0, eval_batch_size=32, budget_cap_cu=1.0,
)


def validate_pilot_b_config(cfg):
    """Raise ValueError for invalid control, budget, overlap, or JEPA settings."""
    try:
        arms = cfg["arms"]
        plain, jepa = (arms[name] for name in ARMS[1:])
        if set(arms) != set(ARMS):
            raise ValueError("All three arms including untouched_base are mandatory")
        for key in ("step_budget", "seed"):
            if type(plain[key]) is not int or type(jepa[key]) is not int or plain[key] != jepa[key]:
                raise ValueError(f"SFT arms must have a matching integer {key}")
        if plain["step_budget"] <= 0 or not 0 < cfg["budget_cap_g4_hours"] <= 8:
            raise ValueError("Invalid step budget or G4-hour cap")
        n600 = cfg.get("preset") == "n600"
        limit = cfg["overlap_limit"]
        valid_limit = limit == 0.0 if n600 else 0 < limit <= OVERLAP_LIMIT
        if cfg["overlap_ngram"] != 13 or not valid_limit:
            raise ValueError("Require a strict 13-token overlap check below 2%")
        if "overlap_13token" in cfg:
            overlap = cfg["overlap_13token"]
            if not (overlap == 0.0 if n600 else 0 <= overlap < limit):
                raise ValueError("Measured 13-token overlap exceeds the limit")
        if (cfg["online_view"], cfg["target_view"], cfg["predictor_layers"]) != ("context", "answer", 2):
            raise ValueError("Require asymmetric context/answer views and a two-layer predictor")
        if not 0.9 < cfg["ema_decay"] < 1 or not 0 < cfg["jepa_lambda"] < math.inf:
            raise ValueError("Invalid EMA decay or auxiliary loss weight")
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing or invalid Pilot B configuration") from exc


def _matrix(rows):
    rows = [tuple(row) for row in rows]
    if not rows or not rows[0] or any(
        len(row) != len(rows[0]) or not all(map(math.isfinite, row)) for row in rows
    ):
        raise ValueError("Expected a nonempty rectangular matrix of finite values")
    return rows


def cosine_jepa_loss_stdlib(pred_vecs, target_vecs):
    preds, targets = _matrix(pred_vecs), _matrix(target_vecs)
    if (len(preds), len(preds[0])) != (len(targets), len(targets[0])):
        raise ValueError("Prediction and target shapes must match")
    losses = []
    for pred, target in zip(preds, targets, strict=True):
        p_norm, t_norm = math.hypot(*pred), math.hypot(*target)
        similarity = 0.0
        if p_norm and t_norm:
            similarity = math.fsum((p / p_norm) * (t / t_norm) for p, t in zip(pred, target))
        losses.append(1 - max(-1.0, min(1.0, similarity)))
    return math.fsum(losses) / len(losses)


def _rank_summary(singular, n_rows, n_cols):
    """Use centered singular values and their sum as the spectral mass."""
    total = sum(singular)
    mass = [value / total for value in singular if value > 0] if total else []
    effective = math.exp(-sum(p * math.log(p) for p in mass)) if mass else 0.0
    top = max(mass, default=0.0)
    rms = math.hypot(*singular) / math.sqrt(n_rows * n_cols)
    rank_ratio = effective / max(1, min(n_rows - 1, n_cols))
    return {
        "effective_rank": effective,
        "top_singular_ratio": top,
        "centered_rms": rms,
        "effective_rank_ratio": rank_ratio,
        "collapsed": rms < 1e-3 or effective < 1.5 or rank_ratio < 0.10 or top >= 0.90,
    }


def spectral_rank_diagnostics_stdlib(vecs):
    """Center samples and diagonalize the smaller Gram matrix via Jacobi sweeps."""
    rows = _matrix(vecs)
    means = [math.fsum(col) / len(rows) for col in zip(*rows)]
    centered = [[v - avg for v, avg in zip(row, means)] for row in rows]
    vectors = centered if len(rows) <= len(means) else list(zip(*centered))
    gram = [[math.fsum(a * b for a, b in zip(left, right)) for right in vectors]
            for left in vectors]
    size = len(gram)
    tolerance = max(gram[i][i] for i in range(size)) * 1e-14
    for _ in range(50):
        changed = False
        for i in range(size):
            for j in range(i + 1, size):
                cross = gram[i][j]
                if abs(cross) <= tolerance:
                    continue
                changed = True
                tau = (gram[j][j] - gram[i][i]) / (2 * cross)
                tangent = math.copysign(1, tau) / (abs(tau) + math.hypot(1, tau))
                cosine = 1 / math.hypot(1, tangent)
                sine = tangent * cosine
                gram[i][i] -= tangent * cross
                gram[j][j] += tangent * cross
                gram[i][j] = gram[j][i] = 0.0
                for k in range(size):
                    if k != i and k != j:
                        left, right = gram[k][i], gram[k][j]
                        gram[k][i] = gram[i][k] = cosine * left - sine * right
                        gram[k][j] = gram[j][k] = sine * left + cosine * right
        if not changed:
            break
    singular = [math.sqrt(max(0.0, gram[i][i])) for i in range(size)]
    return _rank_summary(singular, len(rows), len(means))


def _percentile(ordered, fraction):
    index = (len(ordered) - 1) * fraction
    lo = int(index)
    return ordered[lo] + (index - lo) * (ordered[math.ceil(index)] - ordered[lo])


def paired_bootstrap_3arm(y_base, y_sft, y_jepa, n_resamples=1000, seed=42):
    """Bootstrap shared item indices for both contrasts on aligned binary scores."""
    base, sft, jepa = map(tuple, (y_base, y_sft, y_jepa))
    n = len(jepa)
    if not n or len(base) != n or len(sft) != n or type(n_resamples) is not int or n_resamples < 1:
        raise ValueError("Require aligned nonempty scores and a positive resample count")
    if any(value not in (0, 1) for scores in (base, sft, jepa) for value in scores):
        raise ValueError("Expected binary correctness scores")
    jb = [j - b for j, b in zip(jepa, base)]
    js = [j - s for j, s in zip(jepa, sft)]
    rng = random.Random(seed)
    disc_base, disc_sft = [], []
    for _ in range(n_resamples):
        indices = rng.choices(range(n), k=n)
        disc_base.append(sum(jb[i] for i in indices) / n)
        disc_sft.append(sum(js[i] for i in indices) / n)
    result = {}
    for key, delta, dist in (("jepa_minus_base", jb, disc_base), ("jepa_minus_sft", js, disc_sft)):
        dist.sort()
        result[key] = {"delta": sum(delta) / n, "ci_low": _percentile(dist, 0.025),
                       "ci_high": _percentile(dist, 0.975)}
    result["clears_3pp_both"] = all(
        item["delta"] >= 0.03 and item["ci_low"] > 0 for item in result.values()
    )
    return result


def evaluate_jepa_pilot_b_gate(receipt):
    """Recompute the paired accuracy gate from scores and fail closed."""
    try:
        arms = receipt["arms"]
        if set(arms) != set(ARMS):
            return STOP
        base, sft, jepa = (arms[name] for name in ARMS)
        n600 = receipt.get("pilot") == N600_PILOT
        overlap = receipt["overlap_13token"]
        if not 0 <= receipt["g4_hours"] <= 8:
            return STOP
        if n600:
            if overlap != 0.0 or len(jepa["correct"]) < N600_GSM8K_EVAL + N600_MBPP_EVAL:
                return STOP
            for arm in (base, sft):
                if any(view["collapsed"] is not False for view in arm.get("spectral", {}).values()):
                    return STOP
        elif not 0 <= overlap < OVERLAP_LIMIT:
            return STOP
        ppls = [arm["ppl"] for arm in (base, sft, jepa)]
        if not all(0 < ppl < math.inf for ppl in ppls) or ppls[2] > 1.02 * min(ppls[:2]):
            return STOP
        spectral = jepa["spectral"]
        if not isinstance(spectral, dict) or not {"context", "answer"} <= spectral.keys():
            return STOP
        if any(view["collapsed"] is not False for view in spectral.values()):
            return STOP
        stats = paired_bootstrap_3arm(*(arm["correct"] for arm in (base, sft, jepa)))
        return GO if stats["clears_3pp_both"] else STOP
    except (AttributeError, KeyError, TypeError, ValueError):
        return STOP


def _overlap_13token(train, held_out):
    def windows(rows):
        return {tuple(row[i:i + 13]) for row in rows for i in range(len(row) - 12)}

    eval_windows = windows(held_out)
    if not eval_windows:
        raise ValueError("No held-out 13-token windows")
    return len(windows(train) & eval_windows) / len(eval_windows)


def _mbpp_item(row):
    """Turn one reference assertion into a literal-return-value question."""
    for source in row["test_list"]:
        try:
            statement, = ast.parse(source.strip()).body
            if not isinstance(statement, ast.Assert) or not isinstance(statement.test, ast.Compare):
                continue
            comparison = statement.test
            if len(comparison.ops) != 1 or not isinstance(comparison.ops[0], ast.Eq):
                continue
            if not isinstance(comparison.left, ast.Call):
                continue
            expected = ast.literal_eval(comparison.comparators[0])
        except (SyntaxError, ValueError, TypeError):
            continue
        prompt = (
            f"{row['text']}\nWhat does `{ast.unparse(comparison.left)}` return? "
            "Reply with only the Python literal."
        )
        return ("mbpp", row["task_id"], prompt, repr(expected), repr(expected))
    return None


def _gsm_item(index, row):
    answer = row["answer"].rsplit("####", 1)[-1].strip()
    return (
        "gsm8k", index,
        row["question"] + "\nShow your work and give the final number after ####.",
        row["answer"], answer,
    )


def _correct(kind, response, expected):
    if kind == "mbpp":
        if len(response) > 4000:
            return 0
        response = re.sub(r"^\x60{3}(?:python)?\s*|\s*\x60{3}$", "", response.strip())
        try:
            guess = ast.literal_eval(response)
            gold = ast.literal_eval(expected)
            return int(type(guess) is type(gold) and guess == gold)
        except (SyntaxError, ValueError, TypeError, RecursionError):
            return 0
    tail = response.rsplit("####", 1)[-1]
    matches = re.findall(r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)", tail)
    return int(bool(matches) and Decimal(matches[-1].replace(",", "")) == Decimal(expected.replace(",", "")))


def _load_items(load_dataset):
    return _load_preset_items(load_dataset, False)


def _load_preset_items(load_dataset, n600):
    gsm = load_dataset("openai/gsm8k", "main")
    mbpp = load_dataset("google-research-datasets/mbpp", "full")

    def sample(rows, count, seed):
        if len(rows) < count:
            raise ValueError(f"Dataset has {len(rows)} eligible rows, expected at least {count}")
        return random.Random(seed).sample(rows, count)

    train_gsm = sample(list(enumerate(gsm["train"])), 600, SEED)
    gsm_count = N600_GSM8K_EVAL if n600 else 120
    mbpp_count = N600_MBPP_EVAL if n600 else 60
    test_gsm = sample(list(enumerate(gsm["test"])), gsm_count, SEED)
    train_mbpp = [item for row in mbpp["train"] if (item := _mbpp_item(row)) is not None]
    test_mbpp = [item for row in mbpp["test"] if (item := _mbpp_item(row)) is not None]
    if n600 and len(test_mbpp) < mbpp_count:
        test_mbpp.extend(
            item for row in mbpp["validation"] if (item := _mbpp_item(row)) is not None
        )
    train = [_gsm_item(i, row) for i, row in train_gsm] + train_mbpp
    held_out = [_gsm_item(i, row) for i, row in test_gsm] + sample(test_mbpp, mbpp_count, SEED)
    return train, held_out


def _dataset_indices(held_out):
    indices = {"gsm8k": [], "mbpp_code_qa": []}
    for index, (kind, *_) in enumerate(held_out):
        indices["mbpp_code_qa" if kind == "mbpp" else kind].append(index)
    return indices


def _accuracy_by_dataset(scores, indices):
    return {
        dataset: sum(scores[i] for i in positions) / len(positions)
        for dataset, positions in indices.items()
    }


def _write_receipt(directory, receipt):
    filename = N600_RECEIPT if receipt.get("pilot") == N600_PILOT else RECEIPT
    temporary = directory / (filename + ".tmp")
    temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    temporary.replace(directory / filename)


def _gpu_worker(directory, started):
    _gpu_preset_worker(directory, started, False)


def _gpu_preset_worker(directory, started, n600):
    config = N600_CONFIG if n600 else CONFIG
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "transformers>=4.57,<5", "peft>=0.18,<0.19", "datasets>=4,<5"],
        check=True,
    )
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Pilot B requires a BF16-capable CUDA GPU")
    set_seed(SEED)
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train, held_out = _load_preset_items(load_dataset, n600)
    eval_indices = _dataset_indices(held_out)

    def content_ids(items):
        # Measure 13-token overlap on raw problem text + answer (excluding constant prompt suffixes).
        suffixes = (
            "\nShow your work and give the final number after ####.",
            "Reply with only the Python literal.",
        )
        out = []
        for _, _, prompt, answer, _ in items:
            raw = prompt
            for suf in suffixes:
                raw = raw.replace(suf, "")
            out.append(tokenizer.encode(f"{raw.strip()}\n{answer}", add_special_tokens=False))
        return out

    train_cids = content_ids(train)
    held_cids = content_ids(held_out)
    raw_overlap = _overlap_13token(train_cids, held_cids)
    eval_windows = {
        tuple(row[i:i + 13]) for row in held_cids for i in range(len(row) - 12)
    }
    clean_pairs = [
        (item, cid) for item, cid in zip(train, train_cids)
        if not any(tuple(cid[i:i + 13]) in eval_windows for i in range(len(cid) - 12))
    ]
    train_dropped = len(train) - len(clean_pairs)
    train = [item for item, _ in clean_pairs]
    train_cids = [cid for _, cid in clean_pairs]
    overlap = _overlap_13token(train_cids, held_cids)
    receipt = {
        "pilot": N600_PILOT if n600 else PILOT, "config": config, "backbone": MODEL,
        "overlap_13token": overlap,
        "raw_overlap_13token_before_decontam": raw_overlap,
        "train_decontaminated_dropped": train_dropped,
        "train_count": len(train),
        "arms": {},
        "eval_items": [{"dataset": kind, "id": index} for kind, index, *_ in held_out],
    }
    if n600:
        receipt.update(
            eval_count=len(held_out),
            eval_strata={dataset: len(indices) for dataset, indices in eval_indices.items()},
            budget_cap_cu=config["budget_cap_cu"],
        )
    _write_receipt(directory, receipt)
    validate_pilot_b_config(dict(config, overlap_13token=overlap))
    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wiki_ids = tokenizer.encode("\n\n".join(wiki["text"]), add_special_tokens=False)
    if len(wiki_ids) < PPL_TOKENS + 1:
        raise ValueError("WikiText-2 test split contains too few tokens")
    wiki_ids = torch.tensor(wiki_ids[:PPL_TOKENS + 1], device=device)
    backbone = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(device)
    backbone.requires_grad_(False)
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, target_modules=TARGET_MODULES,
        task_type="CAUSAL_LM",
    )

    def encode(item):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": item[2]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        context = tokenizer.encode(prompt, add_special_tokens=False)
        answer = tokenizer.encode(item[3], add_special_tokens=False)
        return context, answer

    train_tokens = list(map(encode, train))
    held_tokens = list(map(encode, held_out))
    order = random.Random(SEED).sample(range(len(train)), len(train))[:STEPS]
    if len(order) != STEPS:
        raise ValueError("Insufficient training examples for the matched schedule")

    def tensor(ids):
        return torch.tensor([ids], device=device)

    def padded(rows):
        return tokenizer.pad(
            {"input_ids": rows}, padding=True, return_attention_mask=True, return_tensors="pt"
        ).to(device)

    def pooled(model, batch):
        # The Qwen decoder avoids materializing vocabulary logits for either view.
        hidden = model.model(**batch, use_cache=False).last_hidden_state.float()
        mask = batch["attention_mask"].unsqueeze(-1)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1)

    def evaluate_batch(model, qwen, answer_qwen, predictor, tokens):
        contexts = padded([context for context, _ in tokens])
        outputs = model.generate(
            **contexts, max_new_tokens=256, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        responses = tokenizer.batch_decode(
            outputs[:, contexts["input_ids"].shape[1]:], skip_special_tokens=True
        )
        context = pooled(qwen, contexts)
        answer = pooled(answer_qwen, padded([answer for _, answer in tokens]))
        return responses, context, answer, predictor(context) if predictor is not None else None

    @torch.inference_mode()
    def evaluate(model, answer_model, predictor=None):
        model.eval()
        answer_model.eval()
        qwen = model.get_base_model() if hasattr(model, "get_base_model") else model
        answer_qwen = (answer_model.get_base_model() if hasattr(answer_model, "get_base_model")
                       else answer_model)
        scores, context_vectors, answer_vectors, predicted_vectors = [], [], [], []
        batch_size = config.get("eval_batch_size", 16)
        offset = 0
        while offset < len(held_tokens):
            tokens = held_tokens[offset:offset + batch_size]
            try:
                responses, context, answer, predicted = evaluate_batch(
                    model, qwen, answer_qwen, predictor, tokens
                )
            except torch.cuda.OutOfMemoryError:
                if batch_size == 16:
                    raise
                batch_size = 16
            else:
                for response, item in zip(responses, held_out[offset:offset + len(tokens)], strict=True):
                    scores.append(_correct(item[0], response, item[4]))
                context_vectors.append(context)
                answer_vectors.append(answer)
                if predicted is not None:
                    predicted_vectors.append(predicted)
                offset += len(tokens)
                continue
            torch.cuda.empty_cache()

        def spectrum(batches):
            vectors = torch.cat(batches)
            centered = vectors - vectors.mean(dim=0)
            singular = torch.linalg.svdvals(centered).tolist()
            return _rank_summary(singular, *vectors.shape)

        nll = 0.0
        for offset in range(0, PPL_TOKENS, 512):
            chunk = wiki_ids[offset:offset + 513].unsqueeze(0)
            loss = model(input_ids=chunk, labels=chunk, use_cache=False).loss
            nll += loss.item() * (chunk.shape[1] - 1)
        spectral = {"context": spectrum(context_vectors), "answer": spectrum(answer_vectors)}
        if predicted_vectors:
            spectral["predictor"] = spectrum(predicted_vectors)
        return {
            "accuracy": sum(scores) / len(scores), "correct": scores,
            "accuracy_by_dataset": _accuracy_by_dataset(scores, eval_indices),
            "ppl": math.exp(nll / PPL_TOKENS), "ppl_tokens": PPL_TOKENS,
            "spectral": spectral,
        }

    receipt["arms"][ARMS[0]] = evaluate(backbone, backbone)
    _write_receipt(directory, receipt)
    for name in ARMS[1:]:
        auxiliary = name == "jepa_aux_sft"
        target_backbone = copy.deepcopy(backbone) if auxiliary else None
        set_seed(SEED)
        model = get_peft_model(backbone, lora)
        trainables = {key: p for key, p in model.named_parameters() if p.requires_grad}
        parameters = list(trainables.values())
        target, predictor = None, None
        ema_pairs = []
        if auxiliary:
            target = get_peft_model(target_backbone, lora)
            with torch.no_grad():
                for key, parameter in target.named_parameters():
                    if key in trainables:
                        source = trainables[key]
                        parameter.copy_(source)
                        ema_pairs.append((parameter, source))
            target.requires_grad_(False).eval()
            width = backbone.config.hidden_size
            predictor = torch.nn.Sequential(
                torch.nn.Linear(width, 256), torch.nn.GELU(), torch.nn.Linear(256, width)
            ).to(device)
            parameters.extend(predictor.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=LR)
        model.train()
        for index in order:
            context, answer = train_tokens[index]
            ids = tensor(context + answer + [tokenizer.eos_token_id])
            labels = ids.clone()
            labels[:, :len(context)] = -100
            optimizer.zero_grad(set_to_none=True)
            out = model(
                input_ids=ids, labels=labels, use_cache=False, output_hidden_states=auxiliary
            )
            loss = out.loss
            if auxiliary:
                context_vector = out.hidden_states[-1][:, :len(context)].float().mean(dim=1)
                with torch.no_grad():
                    answer_batch = tensor(answer)
                    target_vector = pooled(
                        target.get_base_model(),
                        {"input_ids": answer_batch, "attention_mask": torch.ones_like(answer_batch)},
                    )
                predicted = predictor(context_vector)
                cosine = torch.nn.functional.cosine_similarity(predicted, target_vector, dim=1)
                loss = loss + config["jepa_lambda"] * (1 - cosine).mean()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for ema, current in ema_pairs:
                    ema.lerp_(current, 1 - config["ema_decay"])
        receipt["arms"][name] = evaluate(model, target if auxiliary else model, predictor)
        _write_receipt(directory, receipt)
        if not auxiliary:
            backbone = model.unload()
            del model, optimizer, parameters, trainables, out, loss
            continue
        scores = [receipt["arms"][arm]["correct"] for arm in ARMS]
        receipt["bootstrap"] = paired_bootstrap_3arm(*scores)
        if n600:
            receipt["bootstrap_by_stratum"] = {
                dataset: {"n": len(indices), **paired_bootstrap_3arm(
                    *([arm_scores[i] for i in indices] for arm_scores in scores)
                )}
                for dataset, indices in eval_indices.items()
            }
        receipt["g4_hours"] = (time.monotonic() - started) / 3600
        receipt["decision"] = evaluate_jepa_pilot_b_gate(receipt)
        if receipt["decision"] == GO:
            model.save_pretrained(directory / "adapter")
        _write_receipt(directory, receipt)


def _pack(directory, output, receipt):
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with tarfile.open(temporary, "w:gz", compresslevel=1) as archive:
            filename = N600_RECEIPT if receipt.get("pilot") == N600_PILOT else RECEIPT
            archive.add(directory / filename, arcname=filename)
            if receipt["decision"] == GO:
                archive.add(directory / "adapter", arcname="adapter")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def _run_colab():
    return _run_colab_preset(False)


def _run_colab_preset(n600):
    pilot = N600_PILOT if n600 else PILOT
    filename = N600_RECEIPT if n600 else RECEIPT
    output = N600_OUTPUT if n600 else OUTPUT
    wall_seconds = N600_WALL_SECONDS if n600 else WALL_SECONDS
    started = time.monotonic()
    stop = threading.Event()

    def heartbeat():
        while not stop.wait(20):
            print(f"{pilot} heartbeat elapsed={time.monotonic() - started:.0f}s", flush=True)

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    def deadline(_signum, _frame):
        raise TimeoutError("Pilot exceeded its wall-clock cap")

    previous_term = signal.signal(signal.SIGTERM, interrupt)
    previous_alarm = signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, wall_seconds - (time.monotonic() - started)))
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        with tempfile.TemporaryDirectory(prefix="jepa-pilot-b-") as path:
            directory = Path(path)
            worker, error = None, None
            try:
                worker = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--worker", path,
                     "--started", str(started), "--preset", "n600" if n600 else "pilot"],
                    start_new_session=True,
                )
                remaining = wall_seconds - PACK_RESERVE - (time.monotonic() - started)
                if worker.wait(timeout=max(0, remaining)) != 0:
                    error = f"GPU worker exited with status {worker.returncode}"
            except subprocess.TimeoutExpired:
                error = "GPU worker reached the reserved packaging deadline"
            except KeyboardInterrupt:
                error = "GPU worker interrupted"
            except OSError as exc:
                error = str(exc)
            finally:
                if worker is not None and worker.poll() is None:
                    try:
                        os.killpg(worker.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    worker.wait()
                receipt_path = directory / filename
                receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {"pilot": pilot}
                elapsed = time.monotonic() - started
                receipt.update(wall_seconds=elapsed, g4_hours=elapsed / 3600)
                if error:
                    receipt["error"] = error
                    receipt["decision"] = STOP
                else:
                    receipt["decision"] = evaluate_jepa_pilot_b_gate(receipt)
                    if receipt["decision"] == GO and not (directory / "adapter/adapter_model.safetensors").is_file():
                        error = "Promotion adapter is missing"
                        receipt.update(error=error, decision=STOP)
                _write_receipt(directory, receipt)
                _pack(directory, output, receipt)
                print(f"{pilot} {receipt['decision']} {output}", flush=True)
            return int(error is not None)
    finally:
        stop.set()
        thread.join()
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_alarm)
        signal.signal(signal.SIGTERM, previous_term)


def main(argv=None):
    raw = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=PILOT)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--colab-run", action="store_true", help="Run the full CUDA experiment")
    modes.add_argument("--plan", action="store_true", help="Print the experiment plan as JSON")
    modes.add_argument("--dry-run", action="store_true", help="Validate and print the plan without CUDA")
    modes.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--preset", choices=("pilot", "n600"))
    args = parser.parse_args(raw)
    preset = args.preset or os.environ.get("COLAB_PILOT_B_PRESET", "pilot")
    if preset not in ("pilot", "n600"):
        parser.error("COLAB_PILOT_B_PRESET must be pilot or n600")
    n600 = preset == "n600"
    config = N600_CONFIG if n600 else CONFIG
    validate_pilot_b_config(config)
    if args.worker is not None:
        if args.started is None:
            parser.error("--worker requires --started")
        if n600:
            _gpu_preset_worker(args.worker, args.started, True)
        else:
            _gpu_worker(args.worker, args.started)
    elif args.colab_run or (not raw and Path("/content") in (Path.cwd(), *Path(__file__).resolve().parents)):
        return _run_colab_preset(True) if n600 else _run_colab()
    else:
        plan = {
            "pilot": PILOT, "backbone": MODEL, "dtype": "bfloat16", "config": config,
            "wall_seconds": WALL_SECONDS, "heartbeat_seconds": 20,
            "eval_items": {"gsm8k": 120, "mbpp_code_qa": 60},
            "datasets": ["openai/gsm8k", "google-research-datasets/mbpp", "Salesforce/wikitext"],
            "wikitext2_ppl_tokens": PPL_TOKENS, "bootstrap_resamples": 1000,
            "lora": {"rank": 16, "targets": TARGET_MODULES, "learning_rate": LR},
            "receipt": RECEIPT, "archive": str(OUTPUT),
        }
        if n600:
            strata = {"gsm8k": N600_GSM8K_EVAL, "mbpp_code_qa": N600_MBPP_EVAL}
            plan.update(
                pilot=N600_PILOT, receipt=N600_RECEIPT, archive=str(N600_OUTPUT),
                wall_seconds=N600_WALL_SECONDS, eval_items=strata, eval_strata=strata,
                eval_count=sum(strata.values()), eval_batch_size=config["eval_batch_size"],
                budget_cap_cu=config["budget_cap_cu"],
            )
            plan["lora"]["alpha"] = 32
        print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
