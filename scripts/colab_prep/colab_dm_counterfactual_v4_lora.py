#!/usr/bin/env python3
"""Train, compare and export KnowLine DM counterfactual v4 adapters in Colab."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_common as cc  # noqa: E402
import colab_dm_transition_lora as transition  # noqa: E402
from colab_dm_counterfactual_v3_lora import QUESTIONS, calibration_metrics, collect_logits  # noqa: E402
from jepa_aux_sft_mixin import (  # noqa: E402
    VIEW_NAMES,
    WIKITEXT2_TOKENS,
    JepaAuxConfig,
    JepaAuxTrainer,
    evaluate_jepa_guardrails,
    wikitext2_perplexity,
)

EDGES = tuple(QUESTIONS)
SPLITS = ("train", "val", "test", "cal")
METRICS = ("nll", "auroc", "accuracy")
JEPA_ARM = "v4_jepa_aux"
PLAIN_ARM = "v4_plain_sft"


def write_json(path, value):
    cc.write_atomic(path, json.dumps(value, indent=2, allow_nan=False).encode())


def read_dataset(root):
    root = Path(root)
    summary_path = root / "summary.json"
    hashes = {}
    summary = {}
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        if not isinstance(summary, dict):
            raise ValueError("summary.json must contain an object")
        hashes["summary.json"] = cc.sha256_file(summary_path)
    expected = summary.get("sha256")
    if "sha256" in summary and not isinstance(expected, dict):
        raise ValueError("summary.json sha256 must contain an object")
    for filename, digest in (expected or {}).items():
        if Path(filename).name != filename or filename == "summary.json":
            raise ValueError(f"Invalid dataset hash path: {filename}")
        path = root / filename
        if not path.is_file() or cc.sha256_file(path) != digest:
            raise ValueError(f"Dataset sha256 mismatch: {path}")
        hashes[filename] = digest

    data = {edge: {} for edge in EDGES}
    seen = {"task_id": {}, "question_id": {}}
    for split in SPLITS:
        declared = [root / name for name in (expected or {})
                    if name == f"{split}.jsonl" or name.endswith(f"_{split}.jsonl")]
        for field in ("files", "splits"):
            entries = summary.get(field)
            entry = entries.get(split) if isinstance(entries, dict) else None
            if isinstance(entry, dict):
                entry = entry.get("path", entry.get("file"))
            if isinstance(entry, str):
                if Path(entry).name != entry or not entry.endswith(".jsonl"):
                    raise ValueError(f"Invalid {split} dataset file: {entry}")
                declared = [root / entry]
                break
        paths = declared or sorted(set(root.glob(f"*_{split}.jsonl")) |
                                   {p for p in (root / f"{split}.jsonl",) if p.is_file()})
        if not paths and split in ("test", "cal"):
            continue
        if len(paths) != 1:
            raise ValueError(f"Expected one {split} JSONL file in {root}, found {len(paths)}")
        path = paths[0]
        if expected is not None and path.name not in expected:
            raise ValueError(f"Missing dataset sha256: {path}")
        if path.name not in hashes:
            hashes[path.name] = cc.sha256_file(path)
        for edge in EDGES:
            data[edge][split] = []
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    edge = row["edge"]
                    task = row["task_id"]
                    metadata_qid = row.get("metadata", {}).get("question_id")
                    qid = row.get("question_id", metadata_qid)
                    if metadata_qid is not None and metadata_qid != qid:
                        raise ValueError("conflicting question_id values")
                    if row.get("split", split) != split or edge not in QUESTIONS:
                        raise ValueError("invalid edge or split")
                    for field, value in (("task_id", task), ("question_id", qid)):
                        if not isinstance(value, str) or not value.strip():
                            raise ValueError(f"invalid {field}")
                        previous = seen[field].setdefault(value, split)
                        if previous != split:
                            raise ValueError(f"{field} overlap between {previous} and {split}: {value}")
                    if not all(isinstance(row[key], dict) for key in ("features", "labels")):
                        raise ValueError("features and labels must be objects")
                    transition.render_native_knowline_example(
                        edge, row["features"], row["labels"], questions=QUESTIONS,
                    )
                except (KeyError, AttributeError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
                data[edge][split].append(row)
        if split != "cal" and any(not data[edge][split] for edge in EDGES):
            raise ValueError(f"{split} lacks a required edge")
    return data, hashes


def estimate_gpu_cu_per_hour(gpu_name):
    name = gpu_name.upper()
    if "RTX PRO 6000" in name or re.search(r"\bG4\b", name):
        return 5.9
    if "A100" in name and "80GB" in name:
        return 11.1
    if "H100" in name:
        return 11.5
    if re.search(r"\bL4\b", name):
        return 1.75
    return 6.6


def _macro(rows):
    result = {}
    for metric in METRICS:
        values = [row[metric] for row in rows if row[metric] is not None]
        result[metric] = sum(values) / len(values) if values else None
    return result


def summarize_calibration(receipt):
    edges = {
        edge: _macro([question["calibrated"] for question in questions.values()])
        for edge, questions in receipt["edges"].items()
    }
    return {"edges": edges, "aggregate": _macro(list(edges.values()))}


def select_dm_v4_winner(arm_summaries, v3_summary=None):
    """Rank by validation NLL, AUROC, accuracy and arm name in that order."""
    eligible, rejected, deltas = {}, {}, {}

    def delta(candidate, baseline):
        return {key: candidate[key] - baseline[key]
                if candidate[key] is not None and baseline[key] is not None else None
                for key in METRICS}

    def compare(candidate, baseline):
        return {"edges": {edge: delta(candidate["edges"][edge], baseline["edges"][edge])
                          for edge in EDGES},
                "aggregate": delta(candidate["aggregate"], baseline["aggregate"])}

    for name, summary in sorted(arm_summaries.items()):
        if v3_summary is not None:
            deltas[name] = compare(summary, v3_summary)
            if "test" in summary and "test" in v3_summary:
                deltas[name]["test"] = compare(summary["test"], v3_summary["test"])
        if (name == JEPA_ARM or summary.get("recipe") == "jepa_aux_sft") and (
                summary.get("jepa_guardrails_passed") is not True):
            rejected[name] = "JEPA guardrails failed"
            continue
        scores = summary["aggregate"]
        if scores["nll"] is None or any(
            value is not None and not math.isfinite(value) for value in scores.values()
        ):
            rejected[name] = "Invalid calibrated aggregate"
            continue
        eligible[name] = tuple(
            math.inf if scores[key] is None else direction * scores[key]
            for key, direction in zip(METRICS, (1, -1, -1), strict=True)
        )
    ranking = sorted(eligible, key=lambda name: (eligible[name], name))
    return {"winner": ranking[0] if ranking else None, "ranking": ranking,
            "rejected": rejected, "deltas_vs_v3": deltas}


def score_test_calibration(batches, validation):
    """Score the v3 metrics with the validation temperature held fixed."""
    import numpy as np
    from scipy.special import log_softmax
    from sklearn.metrics import roc_auc_score

    scores = np.concatenate([scores for scores, _ in batches]).astype("float64")
    gold = np.concatenate([gold for _, gold in batches])

    def metrics(temperature):
        log_probs = log_softmax(scores / temperature, axis=1)
        probs = np.exp(log_probs)
        confidence = probs.max(axis=1)
        correct = probs.argmax(axis=1) == gold
        bins = np.minimum((confidence * 15).astype(int), 14)
        ece = 0.0
        for bucket in range(15):
            take = bins == bucket
            if take.any():
                ece += take.mean() * abs(correct[take].mean() - confidence[take].mean())
        aucs = {str(i): float(roc_auc_score(gold == i, probs[:, i]))
                for i in range(scores.shape[1]) if (gold == i).any() and (gold != i).any()}
        if scores.shape[1] == 2:
            auc = aucs.get("1")
        else:
            auc = sum(aucs.values()) / len(aucs) if len(aucs) == scores.shape[1] else None
        return {"ece_15bin": float(ece), "auroc": auc, "auroc_ovr_by_option": aucs,
                "accuracy": float(correct.mean()),
                "nll": float(-log_probs[np.arange(len(gold)), gold].mean())}

    temperature = validation["temperature"]
    return {"n": len(gold), "temperature": temperature,
            "temperature_fitted": validation["temperature_fitted"],
            "uncalibrated": metrics(1.0), "calibrated": metrics(temperature)}


def calibrate_holdout(model, tokenizer, encode_row, holdout, hashes):
    receipts = {}
    for split, rows in holdout.items():
        edges = {edge: {} for edge in EDGES}
        for (edge, qid), batches in collect_logits(model, tokenizer, encode_row, rows).items():
            options = next(question[2] for question in QUESTIONS[edge] if question[0] == qid)
            if split == "val":
                result = calibration_metrics(batches)
            else:
                result = score_test_calibration(batches, receipts["val"]["edges"][edge][qid])
            edges[edge][qid] = {"options": options, **result}
        receipts[split] = {"split": split, "temperature_fit_split": "val",
                           "dataset_sha256": hashes, "edges": edges}
    return receipts


def encode_native_row(row, tokenizer):
    def tokens(value):
        return tokenizer(value, add_special_tokens=False)["input_ids"]

    for max_state in (1800, 900, 450, 225):
        prefix, pairs = transition.render_native_knowline_example(
            row["edge"], row["features"], row["labels"], max_state_chars=max_state, questions=QUESTIONS,
        )
        ids, labels = transition.encode_native_knowline_tokens(
            tokens(prefix), [(tokens(cue), tokens(key)) for cue, key in pairs],
        )
        if len(ids) <= 2048:
            return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}
    raise ValueError("native example exceeds 2048 tokens even after state truncation")


def run_training(args, cfg, data, plan):
    import torch
    from datasets import Dataset, load_dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments,
        set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint

    started = time.monotonic()
    gpu = torch.cuda.get_device_name()
    cu_rate = estimate_gpu_cu_per_hour(gpu)

    def estimated_cu():
        return (time.monotonic() - started) * cu_rate / 3600

    tokenizer = AutoTokenizer.from_pretrained(transition.MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def encode(row):
        return encode_native_row(row, tokenizer)

    def rows(split):
        return [row for edge in EDGES for row in data[edge][split]]

    train_data = Dataset.from_list([encode(row) for row in rows("train")])
    validation_data = [encode(row) for row in rows("val")]
    holdout = {split: rows(split) for split in ("val", "test") if split in data[EDGES[0]]}
    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wiki_tokens = tokenizer.encode("\n\n".join(wiki["text"]), add_special_tokens=False)
    wiki_ids = torch.tensor(wiki_tokens[:WIKITEXT2_TOKENS + 1], device="cuda:0")

    def fresh_base():
        base_model = AutoModelForCausalLM.from_pretrained(
            transition.MODEL, dtype=torch.bfloat16, device_map={"": 0},
        )
        base_model.config.use_cache = False
        return base_model

    def collate(examples):
        batch = tokenizer.pad(
            [{key: value for key, value in item.items() if key != "labels"} for item in examples],
            return_tensors="pt",
        )
        width = batch["input_ids"].shape[1]
        batch["labels"] = torch.tensor([
            item["labels"] + [-100] * (width - len(item["labels"])) for item in examples
        ])
        return batch

    class MaskedLMTrainer(Trainer):
        auxiliary = None

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs["labels"]
            decoder_inputs = {key: value for key, value in inputs.items() if key != "labels"}
            base = model.get_base_model()
            hidden = base.model(**decoder_inputs, use_cache=False).last_hidden_state
            targets = labels[:, 1:]
            active = targets.ne(-100)
            logits = base.lm_head(hidden[:, :-1][active]).float()
            loss = torch.nn.functional.cross_entropy(logits, targets[active], reduction="sum")
            denominator = active.sum() if num_items_in_batch is None else num_items_in_batch
            loss = loss / denominator
            if self.auxiliary is not None:
                loss = self.auxiliary.loss(loss, model, decoder_inputs, labels, hidden)
            return (loss, {"logits": logits}) if return_outputs else loss

    class CheckpointCallback(TrainerCallback):
        def __init__(self, auxiliary):
            self.auxiliary = auxiliary
            self.last_save = time.monotonic()

        def on_step_end(self, training_args, state, control, **kwargs):
            if self.auxiliary is not None and not self.accelerator.optimizer_step_was_skipped:
                self.auxiliary.update_target()
            now = time.monotonic()
            if now - self.last_save >= cc.CKPT_EVERY_S:
                self.last_save = now
                control.should_save = True
            if now - started >= cc.SESSION_STOP_H * 3600:
                control.should_save = control.should_training_stop = True

        def on_save(self, training_args, state, control, **kwargs):
            if self.auxiliary is not None:
                path = Path(training_args.output_dir) / f"checkpoint-{state.global_step}" / "jepa_aux.pt"
                pending = path.with_suffix(".pending")
                torch.save(self.auxiliary.state_dict(), pending)
                pending.replace(path)

    def evaluate(model):
        receipts = calibrate_holdout(model, tokenizer, encode, holdout, plan["dataset_sha256"])
        summary = summarize_calibration(receipts["val"])
        if "test" in receipts:
            summary["test"] = summarize_calibration(receipts["test"])
        return summary, receipts

    def guardrails(model, auxiliary, base_ppl, candidate_ppl):
        collected = {name: [] for name in VIEW_NAMES}
        with torch.inference_mode():
            for offset in range(0, len(validation_data), args.batch_size):
                batch = collate(validation_data[offset:offset + args.batch_size])
                batch = {key: value.to(model.device) for key, value in batch.items()}
                labels = batch.pop("labels")
                for name, embeds in auxiliary.views(model, batch, labels).items():
                    collected[name].append(embeds.float().cpu())
        result = evaluate_jepa_guardrails(
            {name: torch.cat(parts) for name, parts in collected.items()}, base_ppl, candidate_ppl, cfg,
        )
        return {**result, "config": asdict(cfg), "wikitext2_tokens": WIKITEXT2_TOKENS}

    def train_arm(name, base_ppl=None):
        set_seed(plan["seed"])
        spec = plan["adapters"][name]
        adapter_dir = Path(spec["adapter_dir"])
        checkpoint_dir = args.drive_ckpt_dir / name
        binding = {key: plan[key] for key in (
            "base_model", "dataset_sha256", "seed", "epochs", "max_steps", "learning_rate",
            "batch_size", "grad_accum", "group_by_length",
        )}
        binding["lora"] = spec["config"]
        binding["jepa_aux"] = plan["jepa_aux"] if name == JEPA_ARM else None
        binding_path = checkpoint_dir / "binding.json"
        checkpoint = get_last_checkpoint(str(checkpoint_dir)) if checkpoint_dir.is_dir() else None
        if binding_path.exists():
            if json.loads(binding_path.read_text()) != binding:
                raise ValueError(f"Checkpoint binding mismatch: {checkpoint_dir}")
        elif checkpoint:
            raise ValueError(f"Missing checkpoint binding: {checkpoint_dir}")
        write_json(binding_path, binding)
        print(f"Training {name} on {gpu}", flush=True)

        model = fresh_base()
        if base_ppl is None:
            base_ppl = wikitext2_perplexity(model.eval(), wiki_ids)
        model = get_peft_model(model, LoraConfig(**spec["config"]))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        auxiliary = JepaAuxTrainer(model, cfg) if name == JEPA_ARM else None
        if auxiliary is not None and checkpoint:
            auxiliary.load_state_dict(torch.load(
                Path(checkpoint) / "jepa_aux.pt", map_location="cpu", weights_only=True,
            ))
        ta_params = inspect.signature(TrainingArguments.__init__).parameters
        extra_ta = {"warmup_ratio": 0.05} if "warmup_ratio" in ta_params else {"warmup_steps": 0.05}
        if "group_by_length" in ta_params:
            extra_ta["group_by_length"] = True
        settings = TrainingArguments(
            output_dir=str(checkpoint_dir), num_train_epochs=args.epochs,
            learning_rate=args.lr, per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            lr_scheduler_type="cosine", seed=plan["seed"], data_seed=plan["seed"],
            save_strategy="no", save_total_limit=cc.KEEP_GENERATIONS, logging_steps=50,
            report_to="none", max_steps=args.max_steps, bf16=True, remove_unused_columns=False,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            **extra_ta,
        )
        callback = CheckpointCallback(auxiliary)
        trainer = MaskedLMTrainer(
            model=model, args=settings, train_dataset=train_data, data_collator=collate,
            callbacks=[callback],
        )
        trainer.model_accepts_loss_kwargs = True
        trainer.auxiliary = auxiliary
        callback.accelerator = trainer.accelerator
        trainer.train(resume_from_checkpoint=checkpoint)
        if trainer.state.global_step < trainer.state.max_steps:
            raise RuntimeError(f"{name} stopped after checkpoint; resume before export")

        del trainer, callback
        gc.collect()
        torch.cuda.empty_cache()
        model.eval()
        candidate_ppl = wikitext2_perplexity(model, wiki_ids)
        guard = None
        if auxiliary is not None:
            guard = guardrails(model, auxiliary, base_ppl, candidate_ppl)
            del model.jepa_predictor
            del auxiliary
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        if guard is not None:
            write_json(adapter_dir / "jepa_aux_receipt.json", guard)
        summary, receipts = evaluate(model)
        summary.update(recipe="jepa_aux_sft" if guard is not None else "plain_sft",
                       base_ppl=base_ppl if math.isfinite(base_ppl) else None,
                       candidate_ppl=candidate_ppl if math.isfinite(candidate_ppl) else None)
        if guard is not None:
            summary["jepa_guardrails_passed"] = guard["passed"]
        return summary, receipts, base_ppl

    def clean_cuda():
        gc.collect()
        torch.cuda.empty_cache()

    jepa, jepa_receipts, base_ppl = train_arm(JEPA_ARM)
    summaries = {JEPA_ARM: jepa}
    calibrations = {JEPA_ARM: jepa_receipts}
    clean_cuda()
    v3, v3_receipts = None, None
    v3_available = args.v3_adapter_dir is not None and (
        args.v3_adapter_dir / "adapter_model.safetensors"
    ).is_file()
    if v3_available:
        model = PeftModel.from_pretrained(fresh_base(), args.v3_adapter_dir)
        v3, v3_receipts = evaluate(model)
        del model
        clean_cuda()
    elif args.v3_adapter_dir is not None:
        print(f"v3 adapter weights missing in {args.v3_adapter_dir}; skipping v3 evaluation", flush=True)

    cu_before_plain = estimated_cu()
    skipped_budget = not args.single_arm and cu_before_plain > 0.46 * args.max_cu_budget
    if not args.single_arm and not skipped_budget:
        plain, plain_receipts, _ = train_arm(PLAIN_ARM, base_ppl)
        summaries[PLAIN_ARM] = plain
        calibrations[PLAIN_ARM] = plain_receipts
        clean_cuda()
    elif skipped_budget:
        print("plain_sft_skipped_budget_guard=True", flush=True)

    comparison = {
        **select_dm_v4_winner(summaries, v3),
        "arms": summaries, "calibration": calibrations, "v3": v3, "v3_calibration": v3_receipts,
        "v3_adapter_available": v3_available,
        "plain_sft_skipped_budget_guard": skipped_budget, "single_arm": args.single_arm,
        "gpu": gpu, "gpu_cu_per_hour": cu_rate, "estimated_cu_before_plain": cu_before_plain,
        "estimated_cu": estimated_cu(), "max_cu_budget": args.max_cu_budget,
    }
    write_json(args.out_dir / "dm_v4_comparison.json", comparison)
    winner = comparison["winner"]
    if winner is None:
        raise RuntimeError("No eligible v4 adapter. See dm_v4_comparison.json for diagnostics.")

    spec = plan["adapters"][winner]
    gguf = Path(spec["gguf"])
    with tempfile.TemporaryDirectory(dir=args.out_dir) as temporary:
        pending = Path(temporary) / gguf.name
        command = spec["export_command"]
        subprocess.run([*command[:-3], str(pending), *command[-2:]], check=True)
        with pending.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError("Converter did not write a GGUF adapter")
        digest = cc.sha256_file(pending)
        pending.replace(gguf)
    calibration_path = args.out_dir / "validation_calibration.json"
    write_json(calibration_path, calibrations[winner]["val"])
    write_json(args.out_dir / "dm_lora_manifest.json", {
        **plan, "winner": winner, "adapter_dir": spec["adapter_dir"], "gguf": str(gguf),
        "gguf_sha256": digest, "calibration_sha256": cc.sha256_file(calibration_path),
        "comparison_sha256": cc.sha256_file(args.out_dir / "dm_v4_comparison.json"),
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--drive-ckpt-dir", type=Path, required=True)
    parser.add_argument("--v3-adapter-dir", type=Path)
    parser.add_argument("--convert-script", type=Path, default=Path("llama.cpp/convert_lora_to_gguf.py"))
    parser.add_argument("--base-gguf", type=Path, default=transition.BASE_GGUF)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--jepa-aux-lambda", type=float, default=0.25)
    parser.add_argument("--jepa-ema-decay", type=float, default=0.996)
    parser.add_argument("--max-cu-budget", type=float, default=2.5)
    parser.add_argument("--single-arm", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if min(args.rank, args.epochs, args.batch_size, args.grad_accum) < 1:
        parser.error("Rank, epochs, batch size and gradient accumulation must be positive")
    if args.max_steps == 0 or args.max_steps < -1:
        parser.error("Max steps must be positive or -1")
    if not (0 < args.lr < math.inf and 0 < args.max_cu_budget < math.inf):
        parser.error("Learning rate and CU budget must be positive and finite")
    try:
        cfg = JepaAuxConfig(enabled=True, discrete_answer_labels=True,
                            jepa_aux_lambda=args.jepa_aux_lambda, jepa_ema_decay=args.jepa_ema_decay)
    except ValueError as exc:
        parser.error(str(exc))
    data, hashes = read_dataset(args.dataset_dir)
    gguf = args.out_dir / f"KnowLine-4B-Gen5.5-dm-counterfactual-v4-r{args.rank}-f16.gguf"
    adapters = {}
    for name in (JEPA_ARM,) if args.single_arm else (JEPA_ARM, PLAIN_ARM):
        path = args.out_dir / name
        adapters[name] = {"adapter_dir": str(path), "gguf": str(gguf),
                          "config": transition.lora_config(args.rank),
                          "export_command": [sys.executable, str(args.convert_script), str(path),
                                             "--outfile", str(gguf), "--outtype", "f16"]}
    plan = {
        "base_model": transition.MODEL, "dataset_sha256": hashes, "adapters": adapters,
        "holdout_splits": [split for split in ("val", "test") if split in data[EDGES[0]]],
        "seed": 42, "epochs": args.epochs, "max_steps": args.max_steps, "learning_rate": args.lr,
        "batch_size": args.batch_size, "grad_accum": args.grad_accum, "group_by_length": True,
        "jepa_aux": asdict(cfg), "max_cu_budget": args.max_cu_budget, "single_arm": args.single_arm,
        "v3_adapter_dir": str(args.v3_adapter_dir) if args.v3_adapter_dir is not None else None,
        "llama_server": transition.build_llama_server_lora_args({"winner": gguf}, args.base_gguf),
    }
    write_json(args.out_dir / "dm_lora_plan.json", plan)
    if args.dry_run:
        return
    cc.require_colab()
    if not args.convert_script.is_file():
        raise FileNotFoundError(args.convert_script)
    run_training(args, cfg, data, plan)


if __name__ == "__main__":
    main()
