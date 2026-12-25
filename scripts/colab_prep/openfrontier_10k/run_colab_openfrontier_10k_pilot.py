"""Bounded OpenFrontier SFT with completion-only, byte-normalized evaluation."""
import argparse
import hashlib
import json
import math
import re
import signal
import time
from collections import Counter
from pathlib import Path

DATASET = "aimar00/OpenFrontier-10K"
DATA_REV = "a130bc6298412a468154910823a5adf918837b6a"
MODEL = "Qwen/Qwen3-1.7B"
MODEL_REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
RECEIPT = "COLAB-OPENFRONTIER-10K-SFT-PILOT-1.json"
THINK = re.compile(r"<think>(.*?)</think>(.*)", re.DOTALL)
INFRA = re.compile(
    r"\b(?:timed?\s*out|time[-_ ]?out|out of memory|oom(?:killed)?|"
    r"container (?:crash\w*|was killed|exited)|connection refused|"
    r"HTTP(?:/\d(?:\.\d)?)?(?:\s+error)?[ :]+5\d\d|"
    r"bad gateway|service unavailable|internal server error|empty trace|"
    r"ModuleNotFoundError|No module named)\b", re.IGNORECASE
)
RESTRICTED = re.compile(
    r"crypt|lattice|\b(?:RSA|AES|SHA[- ]?\d*|ECDLP|ECDH|FFDHE|ML-KEM|"
    r"discrete log\w*|factoriz\w*|factoris\w*|integer factor\w*|"
    r"exploit\w*|vulnerabilit\w*|malware|weapon\w*|pathogen\w*|virus\w*)\b", re.IGNORECASE
)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def write_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_bytes(canonical(value))
    pending.replace(path)


def think_ok(text):
    match = THINK.fullmatch(text.strip())
    return bool(match and all(part.strip() for part in match.groups())
                and text.count("<think>") == text.count("</think>") == 1)


def screen(row):
    if row.get("domain") not in {"ml_math", "kernel"}:
        return None, "outside_pilot_domains"
    messages = row.get("messages") or []
    if [m["role"] for m in messages] not in [["user", "assistant"],
                                             ["system", "user", "assistant"]]:
        return None, "unsupported_chat"
    text = messages[-1]["content"] or ""
    if not text.strip():
        return None, "empty_trace"
    trace = "\n".join(str(row.get(key) or "") for key in
                      ("reasoning", "solution", "error", "status", "rejected_reason"))
    if INFRA.search(text + "\n" + trace):
        return None, "infra_failure"
    if not row.get("verified"):
        return None, "unverified"
    if RESTRICTED.search(trace + "\n" + "\n".join(m["content"] or "" for m in messages)):
        return None, "excluded_topic"
    if (row.get("reasoning") or "<think" in text or "</think" in text) and not think_ok(text):
        return None, "malformed_think"
    return {key: row.get(key) for key in ("id", "source", "domain", "messages")}, None


def ranked_unique(rows, seed):
    ordered = sorted(rows, key=lambda row: digest([seed, row]))
    seen = set()
    for row in ordered:
        prompt = row["messages"][-2]["content"]
        key = digest(" ".join(prompt.split()))
        if key not in seen:
            seen.add(key)
            yield row


def sealed_split(rows, count, seed):
    ordered = list(ranked_unique(rows, seed))
    if len(ordered) <= count:
        raise ValueError("Too few unique eligible examples for a sealed split")
    return ordered[count:], ordered[:count]


def manifest(rows, seed):
    return {
        "seed": seed,
        "rows": [{"id": row["id"], "source": row["source"], "domain": row["domain"],
                  "row_sha256": digest(row)} for row in rows],
    }


def metrics(parts):
    parts = list(parts)
    nll = math.fsum(nll for nll, _ in parts)
    size = sum(size for _, size in parts)
    if not math.isfinite(nll) or nll < 0 or size <= 0:
        raise ValueError("Invalid NLL or byte count")
    return {"nll_sum": nll, "byte_count": size, "nats_per_byte": nll / size,
            "bits_per_byte": nll / (size * math.log(2))}


def encode(tokenizer, row, max_length):
    messages = row["messages"]
    text = messages[-1]["content"]
    prefix = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    # The generation template ends at the assistant header. Keep the archived
    # completion verbatim, including leading/trailing whitespace and think tags.
    if not prefix.endswith("<|im_start|>assistant\n"):
        raise ValueError("Unexpected Qwen thinking-mode generation prefix")
    prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
    answer_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(prompt_ids) + len(answer_ids) + 1 > max_length:
        return None
    if tokenizer.decode(answer_ids, clean_up_tokenization_spaces=False) != text:
        return None
    if set(answer_ids).intersection(tokenizer.all_special_ids):
        return None
    return (prompt_ids + answer_ids + [tokenizer.eos_token_id], len(prompt_ids),
            len(text.encode("utf-8")))


def synthetic_rows():
    for index in range(24):
        yield {
            "id": str(index), "source": "synthetic", "domain": "ml_math",
            "verified": True, "reasoning": "Add the values.",
            "messages": [
                {"role": "user", "content": f"What is {index} plus one?"},
                {"role": "assistant", "content": f"<think>Add the values.</think>\n{index + 1}"},
            ],
        }


def export_manifest(output, name, rows, args):
    path = output / f"{name}_manifest.json"
    value = manifest(rows, args.seed)
    value["dataset_revision"] = "synthetic" if args.dry_run else DATA_REV
    value["max_length"] = args.max_length
    if path.exists() and path.read_bytes() != canonical(value):
        raise ValueError(f"{name} manifest differs from the existing seal")
    write_json(path, value)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_encoded(rows, tokenizer, args, exclusions):
    ordered = []
    required = args.holdout + args.steps
    for row in ranked_unique(rows, args.seed):
        example = encode(tokenizer, row, args.max_length)
        if example is None:
            exclusions["unencodable_or_overlength"] += 1
            continue
        ordered.append((row, example))
        if len(ordered) == required:
            return ordered[args.holdout:], ordered[:args.holdout]
    raise ValueError(f"Need {required} unique intact examples, found {len(ordered)}")


class DeadlineExceeded(RuntimeError):
    pass


def alarm_handler(_signum, _frame):
    raise DeadlineExceeded("Pilot reached its wall-clock deadline")


def generation_check(model, tokenizer, device, max_new_tokens):
    import torch

    prompts = [
        f"Find the sum of the first {n} positive integers and explain the formula."
        for n in (6, 9, 14, 17, 22)
    ] + [
        f"Find the remainder of {n} divided by 7 and explain."
        for n in (31, 39, 49, 51, 65)
    ] + [
        f"Solve 3x + 5 = {n} over the real numbers and check the solution."
        for n in (8, 14, 20, 26, 32)
    ] + [
        "Explain why the square of an odd integer is odd.",
        "Give a counterexample to the claim that every prime is odd.",
        "Explain why multiplying a matrix by the identity leaves it unchanged.",
        "Convert 0.375 to a fraction in lowest terms.",
        "Explain the difference between average and instantaneous velocity.",
    ]
    tokenizer.padding_side = "left"
    checks = []
    fingerprints = []
    special = set(tokenizer.all_special_ids)
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    with torch.inference_mode():
        for start in range(0, len(prompts), 5):
            batch = prompts[start:start + 5]
            rendered = [tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=True,
            ) for prompt in batch]
            inputs = tokenizer(rendered, padding=True, add_special_tokens=False,
                               return_tensors="pt").to(device)
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                       use_cache=True, pad_token_id=tokenizer.pad_token_id)
            for prompt, ids in zip(batch, generated[:, inputs.input_ids.shape[1]:].tolist()):
                ended = any(token in eos for token in ids)
                ids = [token for token in ids if token not in special]
                text = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
                words = re.findall(r"\w+", text.lower())
                grams = list(zip(words, words[1:], words[2:], words[3:]))
                repetitive = len(grams) >= 20 and len(set(grams)) / len(grams) < 0.4
                collapse = len(words) < 5 or repetitive
                checks.append({"prompt": prompt, "ended": ended, "think_ok": think_ok(text),
                               "collapse": collapse, "completion_sha256": digest(text)})
                fingerprints.append(" ".join(words))
    duplicates = len(fingerprints) - len(set(fingerprints))
    return {"rows": checks, "think_integrity_rate": sum(
        row["ended"] and row["think_ok"] for row in checks
    ) / len(checks), "collapse_count": sum(row["collapse"] for row in checks) + duplicates,
        "duplicate_completions": duplicates}


def run_gpu(args, receipt, deadline):
    import torch
    from datasets import load_dataset
    from peft import (
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )
    from torch.nn import functional
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with native bf16 is required")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    receipt["gpu"] = torch.cuda.get_device_name()
    source = load_dataset(DATASET, "default", split="train", revision=DATA_REV)
    exclusions = Counter()
    rows = []
    for raw in source:
        row, reason = screen(raw)
        if row is None:
            exclusions[reason] += 1
        else:
            rows.append(row)
    train, holdout = select_encoded(rows, tokenizer, args, exclusions)
    receipt["screen_exclusions"] = dict(exclusions)
    for name, entries in (("train", train), ("holdout", holdout)):
        receipt[f"{name}_sha256"] = export_manifest(args.output_dir, name,
                                                   [row for row, _ in entries], args)
    if args.holdout_sha256 and args.holdout_sha256 != receipt["holdout_sha256"]:
        raise ValueError("Generated holdout does not match the supplied SHA-256 seal")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=MODEL_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"]
    ))
    model.config.use_cache = False

    def losses(example, training):
        ids, start, _ = example
        tokens = torch.tensor([ids], device=device)
        stop = len(ids) if training else len(ids) - 1
        positions = torch.arange(start - 1, stop - 1, device=device)
        logits = model(input_ids=tokens[:, :stop - 1], logits_to_keep=positions).logits[0]
        targets = tokens[0, start:stop]
        # Score only causal positions whose targets belong to the completion.
        return torch.cat([
            functional.cross_entropy(chunk.float(), labels, reduction="none")
            for chunk, labels in zip(logits.split(128), targets.split(128))
        ])

    def score(step):
        model.eval()
        parts = []
        with torch.inference_mode():
            for _, example in holdout:
                nll = losses(example, False).sum(dtype=torch.float64).item()
                if not math.isfinite(nll):
                    receipt["nonfinite_count"] += 1
                    raise FloatingPointError("Nonfinite holdout NLL")
                parts.append((nll, example[2]))
        return {"step": step, "row_count": len(parts), **metrics(parts)}

    with model.disable_adapter():
        receipt["base"] = score(0)
    write_json(args.output_dir / RECEIPT, receipt)
    print(f"sealed baseline scored on {len(holdout)} rows", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4, fused=True)
    scheduler = get_cosine_schedule_with_warmup(optimizer, min(5, args.steps // 10), args.steps)
    checkpoint = args.output_dir / "checkpoint.pt"
    run_id = digest([MODEL_REV, receipt["train_sha256"], receipt["holdout_sha256"], args.steps])
    step = 0
    if args.resume:
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["run_id"] != run_id:
            raise ValueError("Checkpoint does not match the sealed run")
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step = state["step"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    elif checkpoint.exists():
        raise ValueError("Existing checkpoint requires --resume or a new output directory")

    def save_checkpoint():
        pending = checkpoint.with_suffix(".tmp")
        torch.save({"run_id": run_id, "step": step, "adapter": get_peft_model_state_dict(model),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, pending)
        pending.replace(checkpoint)

    model.train()
    training_cutoff = deadline - args.eval_reserve_seconds
    while step < args.steps and time.monotonic() < training_cutoff:
        optimizer.zero_grad(set_to_none=True)
        loss = losses(train[step][1], True).mean()
        if not torch.isfinite(loss).item():
            receipt["nonfinite_count"] += 1
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        if not torch.isfinite(norm).item():
            receipt["nonfinite_count"] += 1
            raise FloatingPointError("Nonfinite gradient norm")
        optimizer.step()
        scheduler.step()
        step += 1
        if step == 1 or step % 10 == 0:
            print(f"step={step} loss={loss.item():.5f}", flush=True)
            save_checkpoint()
    if step == 0:
        raise DeadlineExceeded("Evaluation reserve reached before the first training step")
    save_checkpoint()
    model.gradient_checkpointing_disable()
    model.save_pretrained(args.output_dir / "adapter", safe_serialization=True)
    receipt["adapter_exported"] = True
    receipt["trained_steps"] = step
    write_json(args.output_dir / RECEIPT, receipt)
    receipt["adapter"] = score(step)
    write_json(args.output_dir / RECEIPT, receipt)
    receipt["training_stopped_at_budget"] = step < args.steps
    used = train[:step] + holdout
    tagged = [(row, example) for row, example in used
              if think_ok(row["messages"][-1]["content"])]
    preserved = sum(
        tokenizer.decode(ids[start:-1], clean_up_tokenization_spaces=False)
        == row["messages"][-1]["content"]
        for row, (ids, start, _) in tagged
    )
    receipt["think_preservation_rate"] = preserved / len(tagged) if tagged else 0.0
    receipt["think_preserved_rows"] = preserved
    receipt["think_reference_rows"] = len(tagged)
    receipt["generation"] = generation_check(model, tokenizer, device, args.max_new_tokens)
    receipt["bits_per_byte_improvement"] = (
        receipt["base"]["bits_per_byte"] - receipt["adapter"]["bits_per_byte"]
    )
    if (receipt["bits_per_byte_improvement"] > 0
            and receipt["think_preservation_rate"] >= 0.95
            and receipt["generation"]["think_integrity_rate"] >= 0.95
            and receipt["generation"]["collapse_count"] == receipt["nonfinite_count"] == 0):
        receipt["decision"] = "GO"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("openfrontier_run"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=4612)
    parser.add_argument("--holdout", type=int)
    parser.add_argument("--holdout-sha256")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--wall-seconds", type=int, default=2400)
    parser.add_argument("--eval-reserve-seconds", type=int, default=720)
    args = parser.parse_args()
    if args.holdout is None:
        args.holdout = 4 if args.dry_run else 200
    if (not 0 < args.eval_reserve_seconds < args.wall_seconds <= 2400
            or min(args.holdout, args.steps, args.max_new_tokens) < 1
            or not 1 < args.max_length <= 4096):
        parser.error("Invalid pilot limits")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    if not args.dry_run and not args.resume and (args.output_dir / "checkpoint.pt").exists():
        parser.error("Existing checkpoint requires --resume or a new output directory")
    receipt = {"decision": "NO_GO", "status": "running", "dry_run": args.dry_run,
               "nonfinite_count": 0, "dataset": DATASET, "dataset_revision": DATA_REV,
               "config": "default", "split": "train", "model": MODEL, "model_revision": MODEL_REV,
               "score_scope": "verbatim assistant UTF-8 bytes and causal target NLL, excluding EOS",
               "wall_seconds": args.wall_seconds}
    dest = args.output_dir / RECEIPT
    write_json(dest, receipt)
    signal.signal(signal.SIGALRM, alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, args.wall_seconds)
    try:
        if args.dry_run:
            train, holdout = sealed_split([screen(row)[0] for row in synthetic_rows()],
                                          args.holdout, args.seed)
            receipt["train_sha256"] = export_manifest(args.output_dir, "train", train, args)
            receipt["holdout_sha256"] = export_manifest(args.output_dir, "holdout", holdout, args)
            if args.holdout_sha256 and args.holdout_sha256 != receipt["holdout_sha256"]:
                raise ValueError("Generated holdout does not match the supplied SHA-256 seal")
            receipt["synthetic_metrics"] = metrics([(math.log(2), 1)])
        else:
            run_gpu(args, receipt, start + args.wall_seconds)
        receipt["status"] = "complete"
    except BaseException as error:
        receipt.update(status="failed", decision="NO_GO", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        receipt["elapsed_seconds"] = round(time.monotonic() - start, 3)
        write_json(dest, receipt)
        print(f"{receipt['status']} {receipt['decision']} {dest}", flush=True)


if __name__ == "__main__":
    main()
