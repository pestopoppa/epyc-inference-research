#!/usr/bin/env python3
"""Colab-only KnowLine transition LoRA training and GGUF export."""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import re
import subprocess
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_common as cc  # noqa: E402
import colab_packing_npo_metrics as packing_metrics  # noqa: E402

from jepa_aux_sft_mixin import (  # noqa: E402
    VIEW_NAMES, WIKITEXT2_TOKENS, JepaAuxTrainer, add_jepa_aux_cli_args,
    evaluate_jepa_guardrails, jepa_aux_config_from_args, wikitext2_perplexity,
)

MODEL = "PelaAI/KnowLine-4B-Gen5.5"
EDGES = ("ingress", "post_frontdoor", "phase_a", "post_specialist")
BASE_GGUF = Path("KnowLine-4B-Gen5.5.Q8_0.gguf")
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

_NATIVE_INSTRUCTIONS = """\
Answer the numbered questions below. Each block ends with its own
"Answer (one of: ...):" cue. The decoder writes each question, in order, as
"Q <id>: <question text>" followed by that cue, and allows EXACTLY ONE answer
token at each cue; the token must be one of the block's declared candidates.
Answer every question with one of its declared candidates, in question order.
Emit nothing else: no separators, prose, punctuation or explanation."""
QUESTIONS = {
    "ingress": (
        (
            "route_tier",
            "Which reasoning tier best fits the request's actual work? Use simple_worker "
            "for routine tasks, hard_code_math for non-trivial coding/debugging, and "
            "architect_consult for deep quantitative/scientific derivation or complex "
            "architectural reasoning. Respect confident coder_escalation/architect_general "
            "memrl_priors, but select hard_code_math or architect_consult whenever task "
            "semantics clearly require them even if historical priors defaulted to "
            "frontdoor. Q and similarity are not win probabilities. Use uncertain only "
            "when genuinely ambiguous between tiers or insufficiently confident.",
            ("simple_worker", "hard_code_math", "architect_consult", "uncertain"),
            (
                "Direct factual lookup, short QA, translation, summarization, formatting, "
                "document extraction, or straightforward single-step tool/file operations "
                "handled fast by frontdoor.",
                "Writing, debugging, refactoring, tracing, or optimizing non-trivial code, "
                "algorithmic programming, data structures, or software engineering tasks "
                "suited for coder_escalation.",
                "Deep multi-step mathematical derivations or proofs, competition-level math, "
                "graduate-level physics/chemistry/biology/quantitative science, formal "
                "logic/combinatorics, or complex multi-constraint architectural reasoning "
                "suited for architect_general.",
                "Genuinely ambiguous between tiers or insufficient confidence; escalate "
                "for second opinion.",
            ),
        ),
        (
            "thinking_tier",
            "What reasoning depth does the request need before emitting the final answer?",
            ("none", "concise", "deep"),
            (
                "Direct lookup, formatting, or simple QA; no reasoning needed.",
                "Moderate reasoning, multiple-choice analysis, or standard coding/debugging.",
                "Hard multi-step mathematical/scientific derivation, proof, or complex "
                "algorithmic design.",
            ),
        ),
    ),
    "post_frontdoor": (
        (
            "decision",
            "Given the request, frontdoor candidate answer, and confidence signals, "
            "should the answer be accepted or escalated to a stronger model?",
            ("accept", "escalate"),
            (
                "Candidate answer is correct and complete; return it directly.",
                "Candidate answer is likely wrong, incomplete, or uncertain; escalate.",
            ),
        ),
    ),
    "phase_a": (
        (
            "decision",
            "Should the architect solve this request directly or delegate execution to a specialist?",
            ("direct", "delegate"),
            (
                "Architect answers directly without specialist delegation.",
                "Architect delegates bounded implementation or calculation to a specialist.",
            ),
        ),
    ),
    "post_specialist": (
        (
            "decision",
            "Given the request and specialist candidate answer, should the answer be "
            "finalized or sent back for reinvestigation?",
            ("finalize", "reinvestigate"),
            (
                "Specialist answer is correct and ready to finalize.",
                "Specialist answer has errors or gaps and should be reinvestigated.",
            ),
        ),
    ),
}
_CONTROL_PATTERN = re.compile(
    r'<(?=[|｜][\w:.\-/▁"]{1,64}[|｜]?>)|<(?=[\w\-]{1,32}[|｜]>)'
    r'|<(?=/?s>)|<(?=(?:start|end)_of_turn>)|<(?=(?:bos|eos|pad|unk|mask)>)'
    r'|<(?=[|｜]DSML[|｜])|<(?=/?dsml:)|<(?=SPECIAL_\d{1,5}>)|<(?=tts_[a-z_]{1,24}>)'
    r'|\[(?=/?(?:CLS|SEP|MASK|PAD|UNK|INST|SYSTEM_PROMPT|AVAILABLE_TOOLS|TOOL_RESULTS|TOOL_CALLS|IMG|IMG_BREAK|IMG_END)\])',
    re.ASCII,
)


def invert_key_to_label(edge, qid, key):
    for item in QUESTIONS[edge]:
        question_id, _, options = item[0], item[1], item[2]
        if question_id == qid and len(key) == 1 and key in "ABCD" and ord(key) - 65 < len(options):
            return options[ord(key) - 65]
    raise ValueError(f"invalid question or key: {edge}/{qid}/{key}")


def render_native_knowline_example(edge, features, labels, max_state_chars: int = 1800, questions=None):
    state = json.dumps({k: v for k, v in features.items() if v is not None}, sort_keys=True,
                       ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(state) > max_state_chars:
        half = max_state_chars // 2 - 8
        state = state[:half] + " ... " + state[-half:]
    state = _CONTROL_PATTERN.sub(lambda m: m.group(0) + "\u200b", state)
    lines = [_NATIVE_INSTRUCTIONS, "", f"STATE:\n{state}", "", "QUESTION SEQUENCE:"]
    pairs = []
    question_bank = QUESTIONS if questions is None else questions
    for index, item in enumerate(question_bank[edge], 1):
        qid, question, options = item[0], item[1], item[2]
        descriptions = item[3] if len(item) > 3 else ()
        keys = "ABCD"[:len(options)]
        lines.extend([f"{index}. id={qid} kind=choice", f"   question: {question}",
                      "   candidates: " + " | ".join(f"{k} = {v}" for k, v in zip(keys, options))])
        for label, desc in zip(options, descriptions):
            if desc:
                lines.append(f"   candidate description [{label}]: {desc}")
        lines.append(f"   Answer with the key (one of: {', '.join(keys)}):")
        try:
            key = keys[options.index(labels[qid])]
        except (KeyError, ValueError) as exc:
            raise ValueError(f"invalid label for {edge}/{qid}") from exc
        pairs.append((f"\n{qid}: ", key))
    return "\n".join(lines) + "\n", pairs


def encode_native_knowline_tokens(prefix_ids, cue_answer_pairs, mask_assistant_only=True):
    ids = list(prefix_ids)
    labels = [-100] * len(ids) if mask_assistant_only else list(ids)
    for cue_ids, answer_ids in cue_answer_pairs:
        if len(answer_ids) != 1:
            raise ValueError("each answer key must be exactly one token")
        ids.extend(cue_ids)
        ids.extend(answer_ids)
        labels.extend([-100] * len(cue_ids) if mask_assistant_only else cue_ids)
        labels.extend(answer_ids)
    return ids, labels


def mask_prompt_labels(input_ids: Sequence[int], assistant_start_idx: int) -> list[int]:
    return [-100 if i < assistant_start_idx else token for i, token in enumerate(input_ids)]


def build_llama_server_lora_args(gguf_paths: dict[str, Path], base_gguf: Path,
                                  port: int = 8198) -> list[str]:
    args = ["llama-server", "-m", str(base_gguf), "--port", str(port)]
    if len(gguf_paths) > 1:
        args.append("--lora-init-without-apply")
    for path in gguf_paths.values():
        args.extend(["--lora", str(path)])
    return args


def read_dataset(root: Path):
    summary = json.loads((root / "readiness_summary.json").read_text())
    if not isinstance(summary, dict):
        raise ValueError("readiness_summary.json must contain an object")
    if summary.get("ready") is False or summary.get("ready_for_colab") is False:
        raise ValueError("dataset readiness_summary reports not ready")
    data, hashes = {}, {"readiness_summary.json": cc.sha256_file(root / "readiness_summary.json")}
    for edge in EDGES:
        data[edge] = {}
        for split in ("train", "val", "test"):
            path = root / edge / f"{split}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if not rows or any(not isinstance(row, dict) for row in rows):
                raise ValueError(f"{path}: expected nonempty JSON objects")
            data[edge][split] = rows
            hashes[str(path.relative_to(root))] = cc.sha256_file(path)
    return data, hashes


def lora_config(rank):
    return {"r": rank, "lora_alpha": rank * 2, "lora_dropout": 0.05,
            "bias": "none", "task_type": "CAUSAL_LM", "target_modules": TARGET_MODULES}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("per_transition", "multitask", "both"), default="both")
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--drive-ckpt-dir", type=Path, required=True)
    p.add_argument("--rank", type=int, default=None, help="override both adapter ranks")
    p.add_argument("--edge-rank", type=int, default=4)
    p.add_argument("--multitask-rank", type=int, default=8)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--mask-loss-assistant-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--prompt-format", choices=("native_knowline", "json_chat"), default="native_knowline")
    p.add_argument("--skip-gguf-export", action="store_true")
    p.add_argument("--base-gguf", type=Path, default=BASE_GGUF)
    p.add_argument("--convert-script", type=Path, default=Path("llama.cpp/convert_lora_to_gguf.py"))
    add_jepa_aux_cli_args(p)
    args = p.parse_args(argv)
    try:
        jepa_aux_config_from_args(args)
    except ValueError as exc:
        p.error(str(exc))
    return args


def make_plan(args, hashes):
    if args.rank is not None:
        args.edge_rank = args.multitask_rank = args.rank
    if args.edge_rank not in (4, 8) or args.multitask_rank not in (4, 8):
        raise ValueError("LoRA ranks must be 4 or 8")
    if args.epochs < 1 or not 0 < args.lr < float("inf"):
        raise ValueError("epochs and learning rate must be positive")
    names = (["multitask"] if args.arm in ("both", "multitask") else []) + (
        list(EDGES) if args.arm in ("both", "per_transition") else [])
    adapters = {}
    for name in names:
        path = args.out_dir / name
        gguf = args.out_dir / f"{name}.gguf"
        adapters[name] = {"config": lora_config(args.multitask_rank if name == "multitask" else args.edge_rank),
                          "adapter_dir": str(path), "gguf": str(gguf),
                          "export_command": [sys.executable, str(args.convert_script), str(path),
                                             "--outfile", str(gguf), "--outtype", "f16"]}
    paths = {k: Path(v["gguf"]) for k, v in adapters.items()}
    cfg = jepa_aux_config_from_args(args)
    return {**({"jepa_aux": asdict(cfg)} if cfg.enabled else {}),
            "base_model": MODEL, "dataset_sha256": hashes, "seed": args.seed,
            "epochs": args.epochs, "learning_rate": args.lr, "adapters": adapters,
            "mask_loss_assistant_only": args.mask_loss_assistant_only,
            "prompt_format": args.prompt_format, "skip_gguf_export": args.skip_gguf_export,
            "llama_server": {name: build_llama_server_lora_args(group, args.base_gguf)
                for name, group in (("multitask", {k: v for k, v in paths.items() if k == "multitask"}),
                                    ("per_transition", {k: v for k, v in paths.items() if k != "multitask"}))
                if group},
            "checkpoint": {"session_stop_h": cc.SESSION_STOP_H, "every_s": cc.CKPT_EVERY_S,
                           "keep_generations": cc.KEEP_GENERATIONS},
            "smoke_resume": {"steps": 20, "interrupt_at": 10}}


def train(args, data, plan, questions=None, on_adapter_ready=None, *, packed_forward=None,
          packing_max_tokens=8192, packing_alignment=1, training_metrics=None):
    """Optionally supply a THD forward backend and held-out receipt telemetry."""
    cfg = jepa_aux_config_from_args(args)
    if cfg.enabled and packed_forward is not None:
        raise ValueError("JEPA requires the padded trainer path")
    jepa_binding = {"jepa_aux": asdict(cfg)} if cfg.enabled else {}
    packing_binding = ({"packing": [packing_max_tokens, packing_alignment]}
                       if packed_forward is not None else {})
    # Heavy dependencies are deliberately imported only after the Colab guard.
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              Trainer, TrainerCallback, TrainingArguments, set_seed)

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if cfg.enabled:
        from datasets import load_dataset

        wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wiki_tokens = tokenizer.encode("\n\n".join(wiki["text"]), add_special_tokens=False)
        wiki_tokens = wiki_tokens[:WIKITEXT2_TOKENS + 1]

    def encode_row(row):
        if args.prompt_format == "native_knowline":
            def tokenize(text):
                return tokenizer(text, add_special_tokens=False)["input_ids"]
            max_state = 1800
            ids = labels = None
            while max_state >= 200:
                prefix, pairs = render_native_knowline_example(
                    row["edge"], row["features"], row["labels"], max_state_chars=max_state, questions=questions
                )
                ids, labels = encode_native_knowline_tokens(
                    tokenize(prefix), [(tokenize(cue), tokenize(key)) for cue, key in pairs],
                    args.mask_loss_assistant_only or cfg.enabled,
                )
                if len(ids) <= 2048:
                    break
                max_state //= 2
            if ids is None or len(ids) > 2048:
                raise ValueError("native example exceeds 2048 tokens even after state truncation")
            return finish_encoding(ids, labels)
        if isinstance(row.get("features"), dict) and isinstance(row.get("labels"), dict):
            messages = [{"role": "system", "content": "Choose the decision labels for the given transition. Return a JSON object."},
                        {"role": "user", "content": json.dumps({"edge": row["edge"], "features": row["features"]}, sort_keys=True)},
                        {"role": "assistant", "content": json.dumps(row["labels"], sort_keys=True)}]
        elif isinstance(row.get("messages"), list):
            messages = row["messages"]
        elif isinstance(row.get("prompt"), str) and isinstance(row.get("completion"), str):
            prompt = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
            ids = tokenizer(row["prompt"] + row["completion"], add_special_tokens=False)["input_ids"]
            if ids[:len(prompt)] != prompt:
                raise ValueError("prompt tokenization is not a prefix of completion")
            return finish_encoding(ids, mask_prompt_labels(ids, len(prompt)))
        elif isinstance(row.get("text"), str) and not (args.mask_loss_assistant_only or cfg.enabled):
            ids = tokenizer(row["text"], add_special_tokens=False)["input_ids"]
            return finish_encoding(ids, ids)
        else:
            raise ValueError("assistant-only training requires messages, features/labels, or prompt/completion")
        ids, labels = [], []
        for i, message in enumerate(messages):
            prefix = tokenizer.apply_chat_template(messages[:i], tokenize=True) if i else []
            through = tokenizer.apply_chat_template(messages[:i + 1], tokenize=True)
            if through[:len(prefix)] != prefix or ids != prefix:
                raise ValueError("chat template is not prefix-preserving")
            segment = through[len(prefix):]
            if message.get("role") == "assistant":
                header = tokenizer.apply_chat_template(messages[:i], tokenize=True, add_generation_prompt=True)
                if through[:len(header)] != header:
                    raise ValueError("assistant generation prefix does not match chat template")
                segment_labels = mask_prompt_labels(segment, len(header) - len(prefix))
            else:
                segment_labels = [-100] * len(segment)
            ids, labels = through, labels + segment_labels
        return finish_encoding(ids, labels)

    def finish_encoding(ids, labels):
        ids, labels = ids[:2048], labels[:2048]
        aux_fields = {"jepa_answer_labels": list(labels)} if cfg.enabled else {}
        if not args.mask_loss_assistant_only:
            labels = list(ids)
        if not any(label != -100 for label in labels):
            raise ValueError("training row has no unmasked assistant tokens after truncation")
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels, **aux_fields}

    def collator(features):
        features = [dict(feature) for feature in features]
        labels = [f.pop("labels") for f in features]
        if cfg.enabled:
            answer_labels = [f.pop("jepa_answer_labels") for f in features]
        if packed_forward is not None:
            labels = [[-100, *label[1:]] if label else [] for label in labels]
        batch = tokenizer.pad(features, return_tensors="pt")
        width = batch["input_ids"].shape[1]
        def pad_labels(rows):
            return torch.tensor([([-100] * (width - len(label)) + label
                if tokenizer.padding_side == "left" else label + [-100] * (width - len(label)))
                for label in rows], dtype=torch.long)

        batch["labels"] = pad_labels(labels)
        if cfg.enabled:
            batch["jepa_answer_labels"] = pad_labels(answer_labels)
        return batch

    class TimedCheckpoint(TrainerCallback):
        def __init__(self, stop_at=None):
            self.stop_at = stop_at
            self.started = self.last = time.monotonic()
        def on_step_end(self, training_args, state, control, **kwargs):
            now = time.monotonic()
            if now - self.last >= cc.CKPT_EVERY_S:
                control.should_save = True
                self.last = now
            if self.stop_at is not None and state.global_step >= self.stop_at:
                control.should_save = control.should_training_stop = True
            if now - self.started >= cc.SESSION_STOP_H * 3600:
                control.should_save = control.should_training_stop = True
            return control

    class JepaCheckpoint(TrainerCallback):
        def __init__(self, auxiliary):
            self.auxiliary = auxiliary

        def on_step_end(self, training_args, state, control, **kwargs):
            if not self.accelerator.optimizer_step_was_skipped:
                self.auxiliary.update_target()

        def on_save(self, training_args, state, control, **kwargs):
            path = Path(training_args.output_dir) / f"checkpoint-{state.global_step}" / "jepa_aux.pt"
            pending = path.with_suffix(".pending")
            torch.save(self.auxiliary.state_dict(), pending)
            pending.replace(path)

    exports = {}
    jepa_receipts = {}
    base_ppl = None
    for name, spec in plan["adapters"].items():
        set_seed(args.seed)
        edges = tuple(data.keys()) if name == "multitask" else (name,)
        rows = [row for edge in edges for row in data[edge]["train"]]
        val = [row for edge in edges for row in data[edge]["val"]]
        root = args.drive_ckpt_dir / name
        binding = json.dumps({"base": MODEL, "hashes": plan["dataset_sha256"], "spec": spec,
                              "seed": args.seed, "epochs": args.epochs, "lr": args.lr,
                              "mask": args.mask_loss_assistant_only, "format": args.prompt_format, **packing_binding, **jepa_binding}, sort_keys=True)
        binding_path = root / "binding.json"
        guard_path = Path(spec["adapter_dir"]) / "jepa_aux_receipt.json"
        if (Path(spec["adapter_dir"]) / "adapter_model.safetensors").is_file() and binding_path.exists() and binding_path.read_text() == binding:
            if cfg.enabled:
                guard = json.loads(guard_path.read_text())
                if guard.get("passed") is not True:
                    raise ValueError(f"saved adapter failed JEPA guardrails: {name}")
                jepa_receipts[name] = guard
            print(f"\n=== [DM-LORA] SKIP ALREADY-TRAINED ADAPTER={name} ({spec['adapter_dir']}) ===", flush=True)
            continue
        print(f"\n=== [DM-LORA] START ADAPTER={name} r={spec['config']['r']} train={len(rows)} val={len(val)} ===", flush=True)
        def encode(items):
            return Dataset.from_list([encode_row(row) for row in items])
        train_data, val_data = encode(rows), encode(val)
        gc.collect()
        torch.cuda.empty_cache()
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                     device_map={"": 0})
        model.config.use_cache = False
        if cfg.enabled and base_ppl is None:
            wiki_ids = torch.tensor(wiki_tokens, device=model.device)
            base_ppl = wikitext2_perplexity(model.eval(), wiki_ids)
        model = get_peft_model(model, LoraConfig(**spec["config"]))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

        warmup_kw = ({"warmup_ratio": 0.05}
                     if "warmup_ratio" in inspect.signature(TrainingArguments.__init__).parameters
                     else {"warmup_steps": 0.05})

        class MaskedLMTrainer(Trainer):
            def compute_loss(self, mdl, inputs, return_outputs=False, num_items_in_batch=None):
                answer_labels = None
                if cfg.enabled:
                    inputs = dict(inputs)
                    answer_labels = inputs.pop("jepa_answer_labels")
                labels = inputs.get("labels")
                if labels is not None and packed_forward is not None:
                    examples = [
                        (ids[mask].tolist(), targets[mask].tolist())
                        for ids, targets, mask in zip(inputs["input_ids"], labels,
                                                      inputs["attention_mask"].bool())
                    ]
                    counts = [sum(label != -100 for _, targets in examples for label in targets[1:])]
                    if num_items_in_batch is not None:
                        counts = [int(num_items_in_batch)]
                    losses = []
                    for layout, supervision in packing_metrics.iter_packed_supervision(
                            examples, packing_max_tokens, packing_alignment):
                        losses.extend(packing_metrics.packed_token_nll(mdl, layout, supervision, packed_forward))
                    loss = packing_metrics.compute_token_mean_loss(
                        losses, [[True] * values.numel() for values in losses], counts)
                    return (loss, None) if return_outputs else loss
                if labels is None or (not args.mask_loss_assistant_only and answer_labels is None):
                    return super().compute_loss(mdl, inputs, return_outputs=return_outputs,
                                                num_items_in_batch=num_items_in_batch)
                base_inputs = {k: v for k, v in inputs.items() if k != "labels"}
                base = mdl.get_base_model() if hasattr(mdl, "get_base_model") else mdl
                hidden = base.model(**base_inputs, use_cache=False).last_hidden_state
                shift_hidden = hidden[:, :-1, :]
                shift_labels = labels[:, 1:]
                active = shift_labels != -100
                active_logits = base.lm_head(shift_hidden[active]).float()
                active_targets = shift_labels[active]
                loss = torch.nn.functional.cross_entropy(active_logits, active_targets, reduction="sum")
                if num_items_in_batch is not None:
                    denom = num_items_in_batch.to(loss.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
                else:
                    denom = max(1, int(active_targets.numel()))
                loss = loss / denom
                if answer_labels is not None:
                    loss = self.jepa_aux.loss(loss, mdl, base_inputs, answer_labels, hidden)
                return (loss, None) if return_outputs else loss

        def make_trainer(root, max_steps=-1, stop_at=None, batch_size=4, grad_accum=2, checkpoint=None):
            callbacks = [TimedCheckpoint(stop_at)]
            if cfg.enabled:
                auxiliary = JepaAuxTrainer(model, cfg)
                if checkpoint:
                    auxiliary.load_state_dict(torch.load(Path(checkpoint) / "jepa_aux.pt",
                                                         map_location="cpu", weights_only=True))
                jepa_callback = JepaCheckpoint(auxiliary)
                callbacks.append(jepa_callback)
            settings = TrainingArguments(output_dir=str(root), num_train_epochs=args.epochs,
                learning_rate=args.lr, per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=grad_accum, **warmup_kw,
                lr_scheduler_type="cosine", seed=args.seed,
                data_seed=args.seed, save_strategy="no", save_total_limit=cc.KEEP_GENERATIONS,
                logging_steps=50,
                report_to="none", max_steps=max_steps, bf16=True,
                **({"remove_unused_columns": False} if cfg.enabled else {}))
            trainer = MaskedLMTrainer(model=model, args=settings, train_dataset=train_data, eval_dataset=val_data,
                                      data_collator=collator, callbacks=callbacks)
            if cfg.enabled:
                trainer.jepa_aux = auxiliary
                jepa_callback.accelerator = trainer.accelerator
            if packed_forward is not None:
                trainer.model_accepts_loss_kwargs = True
            return trainer
        if args.smoke_resume:
            # Trainer persists optimizer, scheduler, sampler progress and RNG with each checkpoint.
            smoke = args.drive_ckpt_dir / "smoke" / name
            marker = smoke / "passed.json"
            smoke_binding = json.dumps({"data": plan["dataset_sha256"], "spec": spec,
                                        "seed": args.seed, "lr": args.lr, "mask": args.mask_loss_assistant_only,
                                        "format": args.prompt_format, **packing_binding, **jepa_binding}, sort_keys=True)
            if marker.exists() and marker.read_text() != smoke_binding:
                raise ValueError(f"smoke binding mismatch: {smoke}")
            if not marker.exists():
                first = make_trainer(smoke, 20, stop_at=10, batch_size=1, grad_accum=1)
                first.train()
                if first.state.global_step != 10:
                    raise RuntimeError("smoke did not interrupt at step 10")
                del first
                if cfg.enabled:
                    del model.jepa_predictor
                checkpoint = str(smoke / "checkpoint-10")
                second = make_trainer(smoke, 20, batch_size=1, grad_accum=1, checkpoint=checkpoint)
                second.train(resume_from_checkpoint=checkpoint)
                if second.state.global_step != 20:
                    raise RuntimeError("20-step resume smoke did not complete")
                cc.write_atomic(marker, smoke_binding.encode())
                del second
            # Smoke must not contaminate the actual run.
            if not marker.exists():
                raise RuntimeError("resume smoke marker missing")
            del model
            model = None
            gc.collect()
            torch.cuda.empty_cache()
            set_seed(args.seed)
            base_fresh = AutoModelForCausalLM.from_pretrained(
                MODEL, dtype=torch.bfloat16, device_map={"": 0})
            base_fresh.config.use_cache = False
            model = get_peft_model(base_fresh, LoraConfig(**spec["config"]))
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        if binding_path.exists() and binding_path.read_text() != binding:
            raise ValueError(f"checkpoint binding mismatch: {root}")
        cc.write_atomic(binding_path, binding.encode())
        from transformers.trainer_utils import get_last_checkpoint
        checkpoint = get_last_checkpoint(str(root))
        trainer = make_trainer(root, max_steps=getattr(args, "max_steps", -1), checkpoint=checkpoint)
        trainer.train(resume_from_checkpoint=checkpoint)
        if trainer.state.global_step < trainer.state.max_steps:
            raise RuntimeError("session stopped after checkpoint; resume to complete before export")
        if cfg.enabled:
            model.eval()
            collected = {view: [] for view in VIEW_NAMES}
            with torch.inference_mode():
                for offset in range(0, len(val_data), 4):
                    batch = collator([val_data[i] for i in range(offset, min(offset + 4, len(val_data)))])
                    batch = {key: value.to(model.device) for key, value in batch.items()}
                    answers = batch.pop("jepa_answer_labels")
                    batch.pop("labels")
                    views = trainer.jepa_aux.views(model, batch, answers)
                    for view, embeds in views.items():
                        collected[view].append(embeds.float().cpu())
            guard = evaluate_jepa_guardrails(
                {view: torch.cat(parts) for view, parts in collected.items() if parts},
                base_ppl, wikitext2_perplexity(model, wiki_ids), cfg,
            )
            guard.update(config=asdict(cfg), wikitext2_tokens=WIKITEXT2_TOKENS)
            cc.write_atomic(guard_path, json.dumps(guard, indent=2, allow_nan=False).encode())
            if not guard["passed"]:
                raise RuntimeError(f"JEPA guardrails failed for {name}: {guard['reasons']}")
            jepa_receipts[name] = guard
        trainer.save_model(spec["adapter_dir"])
        tokenizer.save_pretrained(spec["adapter_dir"])
        if on_adapter_ready is not None:
            on_adapter_ready(model, tokenizer, encode_row, val)
        if not args.skip_gguf_export:
            if not args.convert_script.is_file():
                warnings.warn(f"GGUF converter missing: {args.convert_script}; adapter retained")
            else:
                try:
                    subprocess.run(spec["export_command"], check=True)
                    exports[name] = {"path": spec["gguf"], "sha256": cc.sha256_file(Path(spec["gguf"]))}
                except (OSError, subprocess.CalledProcessError) as exc:
                    warnings.warn(f"GGUF export failed; adapter retained: {exc}")
        del trainer
        del model
        model = None
        gc.collect()
        torch.cuda.empty_cache()
    if questions is None:
        evaluate_models(args, data, plan, tokenizer, torch, AutoModelForCausalLM,
                        training_metrics=training_metrics)
    elif training_metrics is not None:
        receipt = packing_metrics.attach_colab_training_metrics({}, **training_metrics)
        cc.write_atomic(args.out_dir / "training_receipt.json", json.dumps(receipt, indent=2).encode())
    cc.write_atomic(args.out_dir / "dm_lora_manifest.json", json.dumps(
        {"base_model": MODEL, "exports": exports, "llama_server": plan["llama_server"],
         **({"jepa_aux_guardrails": jepa_receipts} if cfg.enabled else {})}, indent=2).encode())


def evaluate_models(args, data, plan, tokenizer, torch, model_class, *, training_metrics=None):
    from peft import PeftModel

    def token_ids(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    def predict(model, row, split):
        start = time.perf_counter()
        edge = row["edge"]
        prefix, pairs = render_native_knowline_example(edge, row["features"], row["labels"])
        ids = token_ids(prefix)
        predicted, probabilities = {}, {}
        for item, (cue, _gold_key) in zip(QUESTIONS[edge], pairs):
            qid, _, options = item[0], item[1], item[2]
            ids.extend(token_ids(cue))
            keys = "ABCD"[:len(options)]
            candidates = [token_ids(key) for key in keys]
            if any(len(candidate) != 1 for candidate in candidates):
                raise ValueError(f"candidate key is not a single token: {edge}/{qid}")
            inputs = torch.tensor([ids[-2048:]], device=model.device)
            with torch.inference_mode():
                logits = model(input_ids=inputs, logits_to_keep=1, use_cache=False).logits[0, -1, [candidate[0] for candidate in candidates]].float()
                probs = torch.softmax(logits, dim=-1).tolist()
            best_i = max(range(len(options)), key=lambda i: probs[i])
            predicted[qid] = options[best_i]
            probabilities[qid] = dict(zip(options, probs))
            # Feed predicted key (matching live autoregressive 1-token replay, never leaking gold).
            ids.extend(candidates[best_i])
        main = "route_tier" if edge == "ingress" else "decision"
        return {"edge": edge, "split": split, "task_id": row["task_id"],
                "group_key": row.get("group_key", row.get("metadata", {}).get("group_key", row["task_id"])),
                "gold": row["labels"][main], "pred": predicted[main],
                "thinking_gold": row["labels"].get("thinking_tier"),
                "thinking_pred": predicted.get("thinking_tier"),
                "thinking_probs": probabilities.get("thinking_tier"),
                "latency_ms": (time.perf_counter() - start) * 1000}

    modes = ["base"]
    if "multitask" in plan["adapters"]:
        modes.append("multitask")
    if all(edge in plan["adapters"] for edge in EDGES):
        modes.append("per_transition")
    receipt = {"prompt_format": args.prompt_format, "evaluation": {}}
    for mode in modes:
        print(f"\n=== [DM-LORA] EVALUATING MODE={mode} ===", flush=True)
        results = []
        if mode in ("base", "multitask"):
            gc.collect()
            torch.cuda.empty_cache()
            model = model_class.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0})
            if mode == "multitask":
                model = PeftModel.from_pretrained(model, plan["adapters"]["multitask"]["adapter_dir"])
            model.eval()
            for edge in EDGES:
                for split in ("val", "test"):
                    results.extend(predict(model, row, split) for row in data[edge][split])
            del model
            gc.collect()
            torch.cuda.empty_cache()
        else:
            for edge in EDGES:
                gc.collect()
                torch.cuda.empty_cache()
                model = model_class.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0})
                model = PeftModel.from_pretrained(model, plan["adapters"][edge]["adapter_dir"])
                model.eval()
                for split in ("val", "test"):
                    results.extend(predict(model, row, split) for row in data[edge][split])
                del model
                gc.collect()
                torch.cuda.empty_cache()
        cc.write_atomic(args.out_dir / f"eval_predictions_{mode}.jsonl",
                        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results).encode())
        receipt["evaluation"][mode] = {}
        for split in ("val", "test"):
            receipt["evaluation"][mode][split] = {}
            for edge in EDGES:
                rows = [r for r in results if r["edge"] == edge and r["split"] == split]
                receipt["evaluation"][mode][split][edge] = {
                    "n": len(rows),
                    "accuracy": (sum(r["gold"] == r["pred"] for r in rows) / len(rows)) if rows else 0.0,
                    "thinking_accuracy": (
                        (sum(r["thinking_gold"] == r["thinking_pred"] for r in rows) / len(rows))
                        if (edge == "ingress" and rows) else None
                    ),
                }
    if training_metrics is not None:
        packing_metrics.attach_colab_training_metrics(receipt, **training_metrics)
    cc.write_atomic(args.out_dir / "training_receipt.json", json.dumps(receipt, indent=2).encode())


def main(argv=None):
    args = parse_args(argv)
    if not args.dry_run:
        cc.require_colab()
        if not args.smoke_resume:
            raise ValueError("--smoke-resume is mandatory before training")
    data, hashes = read_dataset(args.dataset_dir)
    plan = make_plan(args, hashes)
    cc.write_atomic(args.out_dir / "dm_lora_plan.json", json.dumps(plan, indent=2).encode())
    if not args.dry_run:
        train(args, data, plan)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
