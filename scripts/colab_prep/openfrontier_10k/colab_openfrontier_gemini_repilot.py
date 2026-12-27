"""Run a bounded Gemini-only Qwen3 re-pilot in a Colab GPU runtime.

Install torch, transformers>=4.51, accelerate, peft and datasets before --colab-run.
Use a fresh --output-dir for each attempt. An already available Drive
MyDrive directory is used by default, with local Colab storage as fallback. --plan and --dry-run require only the standard library.
"""

import argparse
import hashlib
import json
import math
import re
import signal
import sys
import tarfile
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

SOURCE_MODEL = "antigravity/gemini-4-neon"
DATASET = "aimar00/OpenFrontier-10K"
DATA_REVISION = "a130bc6298412a468154910823a5adf918837b6a"
BACKBONE = "Qwen/Qwen3-4B"
BUDGETS = (2048, 4096, 8192)
HOLDOUT_SIZE = 500
SEED = 42
SHINGLE_SIZE = 13
PPL_TOKENS = 16384
WIKI_WINDOW = 16384
ANSWER_BUDGET = 512
RECEIPT = "OPENFRONTIER-GEMINI-REPILOT-1.json"
CONTENT = Path("/content")
ARCHIVE = CONTENT / "openfrontier_gemini_repilot_out.tar.gz"
THINK = re.compile(r"<think>(.*?)</think>(.*)", re.S)


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _think_parts(text):
    match = THINK.fullmatch(text.strip())
    if match and text.count("<think>") == text.count("</think>") == 1:
        return match.groups()
    return "", ""


def filter_gemini_unsummarized(rows, min_think_chars=0):
    """Select exact-source rows with an archived, nonempty reasoning trace."""
    if min_think_chars < 0:
        raise ValueError("min_think_chars must be nonnegative")
    eligible = []
    for row in rows:
        reasoning = row.get("reasoning")
        if (row.get("model") == SOURCE_MODEL and isinstance(reasoning, str)
                and len(reasoning.strip()) >= max(1, min_think_chars)
                and not any(row.get(key) for key in
                            ("reasoning_summary", "thinking_summary", "is_summary",
                             "is_reasoning_summary", "reasoning_is_summary"))):
            eligible.append(row)
    assert all(row.get("model") == SOURCE_MODEL for row in eligible)
    return eligible


def _prompt(row):
    messages = row.get("messages") or []
    if [message.get("role") for message in messages] in (
        ["user", "assistant"], ["system", "user", "assistant"]
    ):
        return messages[-2]["content"]
    return row.get("prompt") or ""


def _prompt_tokens(row):
    return tuple(re.findall(r"\w+|[^\w\s]", _prompt(row).casefold()))


def _shingles(tokens):
    return {tokens[index:index + SHINGLE_SIZE]
            for index in range(len(tokens) - SHINGLE_SIZE + 1)}


def sealed_split(rows):
    """Seal 500 unique prompts and require pairwise 13-token containment <2%.

    Containment divides shared distinct shingles by the smaller shingle set.
    Exact canonical prompt duplicates, including short prompts, are removed first.
    """
    ranked = sorted(rows, key=lambda row: _digest([SEED, row]))
    seen = set()
    unique = []
    for row in ranked:
        tokens = _prompt_tokens(row)
        if tokens and tokens not in seen:
            unique.append((row, _shingles(tokens)))
            seen.add(tokens)
    holdout = unique[:HOLDOUT_SIZE]
    if len(holdout) != HOLDOUT_SIZE:
        raise ValueError("Need 500 unique eligible holdout prompts")
    index = defaultdict(list)
    for position, (_, shingles) in enumerate(holdout):
        for shingle in shingles:
            index[shingle].append(position)

    train = []
    for row, shingles in unique[HOLDOUT_SIZE:]:
        overlaps = Counter(position for shingle in shingles for position in index.get(shingle, ()))
        if all(shared * 50 < min(len(shingles), len(holdout[position][1]))
               for position, shared in overlaps.items()):
            train.append(row)
    if not train:
        raise ValueError("No training rows remain after holdout decontamination")
    return train, [row for row, _ in holdout]


def _seal(path, rows):
    value = {"seed": SEED, "dataset_revision": DATA_REVISION,
             "row_sha256": [_digest(row) for row in rows]}
    payload = _canonical(value)
    if path.exists() and path.read_bytes() != payload:
        raise ValueError(f"Existing split seal differs: {path}")
    _atomic_bytes(path, payload)
    return hashlib.sha256(payload).hexdigest()


def _atomic_bytes(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
        pending.write(payload)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def evaluate_openfrontier_repilot_gate(receipt):
    """Return GO_PROMOTE only for finite, present, in-range gate metrics."""
    try:
        budgets = receipt["thinking_budgets"]
        eval_count = receipt["eval_sample_count"]
        if type(eval_count) is not int or not 1 <= eval_count <= HOLDOUT_SIZE:
            return "STOP_NO_PROMOTE"
        for budget in BUDGETS:
            part = budgets.get(str(budget), budgets.get(budget))
            if type(part["evaluated_count"]) is not int or part["evaluated_count"] != eval_count:
                return "STOP_NO_PROMOTE"
        integrity = budgets.get("2048", budgets.get(2048))["think_integrity_rate"]
        ppl = receipt["holdout_ppl"]
        base_ppl = receipt["base_ppl"]
        kld = receipt["mean_kld_vs_base"]
        non_gemini = receipt["non_gemini_train_rows"]
        cu = receipt["elapsed_cu"]
        if not all(type(value) in (float, int) and math.isfinite(value)
                   for value in (integrity, ppl, base_ppl, kld, non_gemini, cu)):
            return "STOP_NO_PROMOTE"
        if (0.90 <= integrity <= 1 and 1 <= base_ppl and 1 <= ppl <= 1.02 * base_ppl
                and 0 <= kld <= 0.15 and non_gemini == 0 and 0 <= cu <= 60):
            return "GO_PROMOTE"
    except (AttributeError, KeyError, TypeError, OverflowError):
        pass
    return "STOP_NO_PROMOTE"


def _thinking_metrics(records):
    count = len(records)
    return {
        "evaluated_count": count,
        "think_integrity_rate": sum(valid for valid, _, _ in records) / count if count else 0.0,
        "unended_count": sum(not ended for _, ended, _ in records),
        "mean_think_tokens": sum(tokens for _, _, tokens in records) / count if count else 0.0,
    }


def _generated_record(tokenizer, ids, budget):
    eos = tokenizer.eos_token_id
    ended = eos in ids
    if ended:
        ids = ids[:ids.index(eos)]
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    reasoning, answer = _think_parts(text)
    open_id = tokenizer.convert_tokens_to_ids("<think>")
    close_id = tokenizer.convert_tokens_to_ids("</think>")
    start = ids.index(open_id) + 1 if open_id in ids else 0
    stop = ids.index(close_id, start) if close_id in ids[start:] else len(ids)
    tokens = stop - start
    clean = not set(ids).intersection(set(tokenizer.all_special_ids) - {open_id, close_id})
    valid = ended and clean and bool(reasoning.strip() and answer.strip()) and tokens <= budget
    return valid, ended and "</think>" in text, tokens


def _archive(receipt, adapter, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as pending:
        temporary = Path(pending.name)
    try:
        with tempfile.TemporaryDirectory() as workspace:
            path = Path(workspace) / RECEIPT
            path.write_bytes(_canonical(receipt))
            with tarfile.open(temporary, "w:gz") as archive:
                archive.add(path, arcname=RECEIPT)
                if receipt["decision"] == "GO_PROMOTE":
                    archive.add(adapter, arcname="adapter")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _chat_parts(row):
    messages = row.get("messages") or []
    if [message.get("role") for message in messages] not in (
        ["user", "assistant"], ["system", "user", "assistant"]
    ):
        raise ValueError("Expected a complete archived conversation")
    if not all(isinstance(message.get("content"), str) and message["content"].strip()
               for message in messages):
        raise ValueError("Expected nonempty archived message text")
    return messages[:-1], messages[-1]["content"]


def _eligible_chat(row):
    try:
        _, completion = _chat_parts(row)
    except ValueError:
        return False
    return all(part.strip() for part in _think_parts(completion))


def _encode(tokenizer, row, max_length):
    messages, completion = _chat_parts(row)
    prefix = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
    completion_ids = tokenizer.encode(completion, add_special_tokens=False)
    if set(completion_ids).intersection(set(tokenizer.all_special_ids) - {
        tokenizer.convert_tokens_to_ids("<think>"), tokenizer.convert_tokens_to_ids("</think>")
    }):
        return None
    ids = prompt_ids + completion_ids + [tokenizer.eos_token_id]
    if len(ids) <= max_length:
        return {"input_ids": ids, "labels": [-100] * len(prompt_ids) + ids[len(prompt_ids):]}


def _evaluate_generation(model, tokenizer, holdout, receipt, batch_size, checkpoint):
    import gc
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    open_id = tokenizer.convert_tokens_to_ids("<think>")
    close_id = tokenizer.convert_tokens_to_ids("</think>")
    if any(tokenizer.encode(tag, add_special_tokens=False) != [token_id]
           for tag, token_id in (("<think>", open_id), ("</think>", close_id))):
        raise ValueError("Expected single-token Qwen3 think delimiters")

    ordered_holdout = sorted(holdout, key=lambda row: len(_chat_parts(row)[0][-1]["content"]))
    max_budget = max(BUDGETS)
    by_budget = {budget: [] for budget in BUDGETS}
    n_batches = (len(ordered_holdout) + batch_size - 1) // batch_size
    for b_idx, start in enumerate(range(0, len(ordered_holdout), batch_size), 1):
        prompts = [_chat_parts(row)[0] for row in ordered_holdout[start:start + batch_size]]
        encoded = tokenizer.apply_chat_template(
            prompts, tokenize=True, add_generation_prompt=True, enable_thinking=True,
            return_dict=True, return_tensors="pt", padding=True, truncation=True, max_length=2048,
        ).to(model.device)
        prefix_length = encoded.input_ids.shape[1]

        class BudgetStop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                generated = input_ids[:, prefix_length:]
                length = generated.shape[1]
                closed = generated.eq(close_id)
                first_close = closed.to(torch.int32).argmax(dim=1)
                return torch.where(closed.any(dim=1), length - first_close > ANSWER_BUDGET,
                                   length >= max_budget + 2)

        with torch.inference_mode():
            generated = model.generate(
                **encoded, do_sample=False, max_new_tokens=max_budget + ANSWER_BUDGET + 2,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                stopping_criteria=StoppingCriteriaList([BudgetStop()]),
            )[:, prefix_length:]
        for ids in generated.tolist():
            while ids and ids[-1] == tokenizer.pad_token_id:
                ids.pop()
            for budget in BUDGETS:
                by_budget[budget].append(_generated_record(tokenizer, ids, budget))
        for budget in BUDGETS:
            receipt["thinking_budgets"][str(budget)] = _thinking_metrics(by_budget[budget])
        print(
            f"[eval] batch {b_idx}/{n_batches} "
            + " ".join(
                f"b{b}={receipt['thinking_budgets'][str(b)]['think_integrity_rate']:.3f}"
                f"(unended={receipt['thinking_budgets'][str(b)]['unended_count']})"
                for b in BUDGETS
            ),
            flush=True,
        )
        checkpoint()
        del encoded, generated
        gc.collect()
        torch.cuda.empty_cache()


def _evaluate_wiki(model, tokenizer):
    """Measure paired 16K-context WT2 PPL and mean D_KL(base || adapter)."""
    import torch
    from datasets import load_dataset
    from torch.nn import functional as F

    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    corpus = "\n\n".join(wiki["text"])
    ids = tokenizer(corpus, add_special_tokens=False, truncation=True,
                    max_length=PPL_TOKENS + 1, return_tensors="pt").input_ids.to(model.device)
    if ids.shape[1] != PPL_TOKENS + 1:
        raise ValueError("WikiText-2 has insufficient evaluation tokens")

    def hidden():
        return model.get_base_model().model(input_ids=ids[:, :WIKI_WINDOW],
                                            use_cache=False).last_hidden_state

    base_nll = tuned_nll = divergence = 0.0
    with torch.inference_mode():
        with model.disable_adapter():
            base_hidden = hidden()
        tuned_hidden = hidden()
        head = model.get_output_embeddings()
        for start in range(0, PPL_TOKENS, 64):
            stop = min(start + 64, PPL_TOKENS)
            targets = ids[0, start + 1:stop + 1]
            base = head(base_hidden[0, start:stop]).float().log_softmax(dim=-1)
            tuned = head(tuned_hidden[0, start:stop]).float().log_softmax(dim=-1)
            base_nll += F.nll_loss(base, targets, reduction="sum").item()
            tuned_nll += F.nll_loss(tuned, targets, reduction="sum").item()
            divergence += (base.exp() * (base - tuned)).sum(dtype=torch.float64).item()
    if not all(math.isfinite(value) for value in (base_nll, tuned_nll, divergence)):
        raise FloatingPointError("Nonfinite WikiText-2 evaluation")
    return {"base_ppl": math.exp(base_nll / PPL_TOKENS),
            "holdout_ppl": math.exp(tuned_nll / PPL_TOKENS),
            "mean_kld_vs_base": max(divergence / PPL_TOKENS, 0.0),
            "wiki_token_count": PPL_TOKENS, "wiki_context": WIKI_WINDOW,
            "wiki_fingerprint": wiki._fingerprint}


def _train(args, model, tokenizer, examples, training_deadline, receipt):
    import torch
    from datasets import Dataset
    from torch.nn import functional as F
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments

    class StopAtDeadline(TrainerCallback):
        def on_step_end(self, training_args, state, control, **kwargs):
            if time.monotonic() >= training_deadline:
                control.should_training_stop = True
                control.should_save = True
            return control

    class LatentTrainer(Trainer):
        """Predict the next completion latent using an EMA projection as target."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            width = self.model.config.hidden_size
            self.predictor = torch.nn.Linear(width, width, bias=False, device=self.model.device)
            torch.nn.init.eye_(self.predictor.weight)
            self.teacher = self.predictor.weight.detach().clone()
            self.model.add_module("jepa_predictor", self.predictor)

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            output = model(**inputs, output_hidden_states=True)
            states = output.hidden_states[-1]
            mask = inputs["labels"][:, 1:] != -100
            prediction = self.predictor(states[:, :-1][mask].float())
            with torch.no_grad():
                target = F.linear(states[:, 1:][mask].float(), self.teacher)
            loss = output.loss + args.jepa_aux_lambda * (
                1 - F.cosine_similarity(prediction.float(), target.float()).mean()
            )
            return (loss, output) if return_outputs else loss

    class UpdateTeacher(TrainerCallback):
        def on_optimizer_step(self, training_args, state, control, **kwargs):
            trainer.teacher.lerp_(trainer.predictor.weight.detach(), 1 - args.jepa_ema_decay)

        def on_save(self, training_args, state, control, **kwargs):
            path = Path(training_args.output_dir) / f"checkpoint-{state.global_step}" / "jepa.pt"
            pending = path.with_suffix(".tmp")
            torch.save({"predictor": trainer.predictor.state_dict(), "teacher": trainer.teacher},
                       pending)
            pending.replace(path)

    if time.monotonic() >= training_deadline:
        raise TimeoutError("Setup exhausted the reserved training window")
    config = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"), bf16=True, group_by_length=True,
        per_device_train_batch_size=1, gradient_accumulation_steps=4, max_steps=args.max_steps,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=1e-4, save_steps=25, save_total_limit=2, seed=SEED, report_to=[],
    )
    trainer_type = LatentTrainer if args.jepa_aux_lambda else Trainer
    trainer = trainer_type(
        model=model, args=config, train_dataset=Dataset.from_list(examples),
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True),
        callbacks=[StopAtDeadline()],
    )
    if args.jepa_aux_lambda:
        trainer.add_callback(UpdateTeacher())
    trainer.train()
    receipt["completed_steps"] = trainer.state.global_step
    if args.jepa_aux_lambda:
        del model.jepa_predictor
    trainer.save_model(args.output_dir / "adapter")


def _run_colab(args, receipt, training_deadline, checkpoint):
    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable Colab GPU is required")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / RECEIPT).exists() or (args.output_dir / "checkpoints").exists():
        raise ValueError("Use a fresh output directory for each re-pilot")
    receipt["gpu"] = torch.cuda.get_device_name()
    source = load_dataset(DATASET, "default", split="train", revision=DATA_REVISION)
    eligible = filter_gemini_unsummarized(source, args.min_think_chars)
    train, holdout = sealed_split(row for row in eligible if _eligible_chat(row))
    receipt.update(holdout_sha256=_seal(args.output_dir / "holdout_manifest.json", holdout),
                   holdout_rows=len(holdout))
    try:
        resolved_revision = HfApi().model_info(BACKBONE, revision=args.model_revision).sha
    except TimeoutError:
        raise
    except Exception:
        # Metadata is best effort when cached weights are available offline.
        resolved_revision = None
    tokenizer = AutoTokenizer.from_pretrained(
        BACKBONE, revision=resolved_revision or args.model_revision,
    )
    if tokenizer.pad_token_id is None or tokenizer.pad_token_id == tokenizer.eos_token_id:
        tokenizer.pad_token = "<|endoftext|>"
    if tokenizer.pad_token_id == tokenizer.eos_token_id:
        raise ValueError("Evaluation requires distinct padding and EOS tokens")
    encoded = [(row, example) for row in train
               if (example := _encode(tokenizer, row, args.max_length)) is not None]
    if not encoded:
        raise ValueError("No eligible training rows fit the training context")
    receipt.update(
        train_sha256=_seal(args.output_dir / "train_manifest.json", [row for row, _ in encoded]),
        train_rows=len(encoded),
        non_gemini_train_rows=sum(row.get("model") != SOURCE_MODEL for row, _ in encoded),
    )
    assert receipt["non_gemini_train_rows"] == 0
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(
        BACKBONE, revision=(resolved_revision or tokenizer.init_kwargs.get("_commit_hash")
                            or args.model_revision),
        torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda")
    receipt["model_revision"] = (
        resolved_revision or getattr(model.config, "_commit_hash", None)
        or tokenizer.init_kwargs.get("_commit_hash") or args.model_revision
    )
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32,
                                            target_modules=["q_proj", "v_proj"]))
    model.config.use_cache = False
    checkpoint()
    _train(args, model, tokenizer, [example for _, example in encoded], training_deadline, receipt)
    model.eval()
    model.config.use_cache = True
    model.gradient_checkpointing_disable()
    torch.cuda.empty_cache()
    receipt.update(_evaluate_wiki(model, tokenizer))
    checkpoint()
    tokenizer.padding_side = "left"
    _evaluate_generation(model, tokenizer, holdout[:args.eval_sample_count], receipt,
                         args.eval_batch_size, checkpoint)


def _synthetic_rows():
    for index in range(520):
        yield {
            "id": index, "model": SOURCE_MODEL, "reasoning": "Add the values.",
            "messages": [
                {"role": "user", "content": f"What is {index} plus one?"},
                {"role": "assistant", "content": f"<think>Add the values.</think>\n{index + 1}"},
            ],
        }


def _timeout(_signum, _frame):
    raise TimeoutError("Re-pilot wall/CU cap reached")


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if not argv and CONTENT.is_dir():
        argv = ["--colab-run"]
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--colab-run", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--min-think-chars", type=int, default=0)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--eval-sample-count", type=int, default=64)
    parser.add_argument("--jepa-aux-lambda", type=float, default=0.0)
    parser.add_argument("--jepa-ema-decay", type=float, default=0.996)
    parser.add_argument("--wall-hours", type=float, default=4.0)
    parser.add_argument("--train-hours", type=float, default=1.0,
                        help="Maximum setup and training time, reserving the remainder for eval")
    parser.add_argument("--cu-per-hour", type=float, default=6.6,
                        help="Upper bound on the Colab runtime's CU rate, minimum 1.5")
    args = parser.parse_args(argv)
    if not (0 < args.wall_hours <= 4 and 0 < args.train_hours <= 1.5
            and math.isfinite(args.cu_per_hour) and args.cu_per_hour >= 1.5
            and 0 < args.max_steps <= 300 and 1 < args.max_length <= 16384
            and 1 <= args.eval_sample_count <= HOLDOUT_SIZE
            and args.eval_batch_size > 0 and args.min_think_chars >= 0
            and 0 <= args.jepa_aux_lambda <= 1 and 0 < args.jepa_ema_decay < 1):
        parser.error("Invalid re-pilot limits")
    if args.colab_run:
        my_drive = CONTENT / "drive/MyDrive"
        root = my_drive if my_drive.is_dir() else CONTENT
        args.output_dir = args.output_dir or root / "openfrontier_gemini_repilot"
        if not args.output_dir.resolve().is_relative_to(CONTENT.resolve()):
            parser.error("Colab checkpoints must be under /content")
    else:
        args.output_dir = args.output_dir or Path("openfrontier_gemini_repilot_dry_run")
    wall_hours = min(args.wall_hours, 60 / args.cu_per_hour)
    if args.train_hours >= wall_hours:
        parser.error("Training window must leave time for evaluation")
    receipt = {
        "dataset": DATASET, "dataset_revision": DATA_REVISION, "source_model": SOURCE_MODEL,
        "backbone": BACKBONE, "lora_r": 16, "lora_alpha": 32, "bf16": True,
        "group_by_length": True, "holdout_size": HOLDOUT_SIZE, "seed": SEED,
        "shingle_size": SHINGLE_SIZE, "max_shingle_overlap_exclusive": 0.02,
        "max_steps": args.max_steps, "max_length": args.max_length,
        "wall_hours": wall_hours, "train_hours": args.train_hours,
        "train_cu_ceiling": args.train_hours * args.cu_per_hour,
        "cu_per_hour_budget_rate": args.cu_per_hour, "cu_cap": 60,
        "eval_sample_count": args.eval_sample_count,
        "requested_thinking_budgets": BUDGETS, "wikitext2_tokens": PPL_TOKENS,
        "jepa_aux_lambda": args.jepa_aux_lambda, "jepa_ema_decay": args.jepa_ema_decay,
        "thinking_budgets": {str(budget): _thinking_metrics([]) for budget in BUDGETS},
        "decision": "STOP_NO_PROMOTE",
    }
    if args.plan:
        print(json.dumps(receipt, indent=2))
        return
    if args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        train, holdout = sealed_split(filter_gemini_unsummarized(_synthetic_rows()))
        receipt.update(status="complete", dry_run=True, elapsed_cu=0.0, train_rows=len(train),
                       holdout_rows=len(holdout), non_gemini_train_rows=0,
                       train_sha256=_seal(args.output_dir / "train_manifest.json", train),
                       holdout_sha256=_seal(args.output_dir / "holdout_manifest.json", holdout))
        _atomic_bytes(args.output_dir / RECEIPT, _canonical(receipt))
        print(json.dumps(receipt, indent=2))
        return

    start = time.monotonic()
    receipt.update(status="running", dry_run=False)
    dest = args.output_dir / RECEIPT

    def checkpoint():
        _atomic_bytes(dest, _canonical(receipt))

    # Leave a bounded window in the outer deadline for the receipt and adapter archive.
    seconds = wall_hours * 3600
    reserve = min(90, seconds * 0.1)
    signal.signal(signal.SIGALRM, _timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds - reserve)
    try:
        training_deadline = start + min(args.train_hours * 3600, seconds - 2 * reserve)
        _run_colab(args, receipt, training_deadline, checkpoint)
        receipt["status"] = "complete"
    except BaseException as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        elapsed = time.monotonic() - start
        # Charge the remaining packaging reserve against the promotion budget.
        receipt.update(elapsed_seconds=elapsed, elapsed_cu=(elapsed + reserve) *
                       args.cu_per_hour / 3600)
        if receipt["status"] == "complete" and receipt.get("completed_steps", 0) > 0:
            receipt["decision"] = evaluate_openfrontier_repilot_gate(receipt)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, seconds - elapsed))
        try:
            if dest.exists():
                checkpoint()
            _archive(receipt, args.output_dir / "adapter", ARCHIVE)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
