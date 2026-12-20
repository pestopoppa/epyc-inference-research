#!/usr/bin/env python3
"""Colab-only KnowLine transition LoRA training and GGUF export."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_common as cc  # noqa: E402

MODEL = "PelaAI/KnowLine-4B-Gen5.5"
EDGES = ("ingress", "post_frontdoor", "phase_a", "post_specialist")
BASE_GGUF = Path("KnowLine-4B-Gen5.5.Q8_0.gguf")
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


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
    p.add_argument("--base-gguf", type=Path, default=BASE_GGUF)
    p.add_argument("--convert-script", type=Path, default=Path("llama.cpp/convert_lora_to_gguf.py"))
    return p.parse_args(argv)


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
    return {"base_model": MODEL, "dataset_sha256": hashes, "seed": args.seed,
            "epochs": args.epochs, "learning_rate": args.lr, "adapters": adapters,
            "mask_loss_assistant_only": args.mask_loss_assistant_only,
            "llama_server": {name: build_llama_server_lora_args(group, args.base_gguf)
                for name, group in (("multitask", {k: v for k, v in paths.items() if k == "multitask"}),
                                    ("per_transition", {k: v for k, v in paths.items() if k != "multitask"}))
                if group},
            "checkpoint": {"session_stop_h": cc.SESSION_STOP_H, "every_s": cc.CKPT_EVERY_S,
                           "keep_generations": cc.KEEP_GENERATIONS},
            "smoke_resume": {"steps": 20, "interrupt_at": 10}}


def train(args, data, plan):
    # Heavy dependencies are deliberately imported only after the Colab guard.
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              Trainer, TrainerCallback, TrainingArguments, set_seed)

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def encode_row(row):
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
        elif isinstance(row.get("text"), str) and not args.mask_loss_assistant_only:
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
        if not args.mask_loss_assistant_only:
            labels = list(ids)
        if not any(label != -100 for label in labels):
            raise ValueError("training row has no unmasked assistant tokens after truncation")
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}

    def collator(features):
        labels = [f.pop("labels") for f in features]
        batch = tokenizer.pad(features, return_tensors="pt")
        width = batch["input_ids"].shape[1]
        batch["labels"] = torch.tensor([([-100] * (width - len(label)) + label
            if tokenizer.padding_side == "left" else label + [-100] * (width - len(label)))
            for label in labels], dtype=torch.long)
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

    for name, spec in plan["adapters"].items():
        set_seed(args.seed)
        edges = EDGES if name == "multitask" else (name,)
        rows = [row for edge in edges for row in data[edge]["train"]]
        val = [row for edge in edges for row in data[edge]["val"]]
        def encode(items):
            return Dataset.from_list([encode_row(row) for row in items])
        train_data, val_data = encode(rows), encode(val)
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                     device_map="auto")
        model = get_peft_model(model, LoraConfig(**spec["config"]))
        def make_trainer(root, max_steps=-1, stop_at=None):
            settings = TrainingArguments(output_dir=str(root), num_train_epochs=args.epochs,
                learning_rate=args.lr, per_device_train_batch_size=1, seed=args.seed,
                data_seed=args.seed, save_strategy="no", save_total_limit=cc.KEEP_GENERATIONS,
                report_to="none", max_steps=max_steps, bf16=True)
            return Trainer(model=model, args=settings, train_dataset=train_data, eval_dataset=val_data,
                           data_collator=collator, callbacks=[TimedCheckpoint(stop_at)])
        if args.smoke_resume:
            # Trainer persists optimizer, scheduler, sampler progress and RNG with each checkpoint.
            smoke = args.drive_ckpt_dir / "smoke" / name
            marker = smoke / "passed.json"
            smoke_binding = json.dumps({"data": plan["dataset_sha256"], "spec": spec,
                                        "seed": args.seed, "lr": args.lr, "mask": args.mask_loss_assistant_only}, sort_keys=True)
            if marker.exists() and marker.read_text() != smoke_binding:
                raise ValueError(f"smoke binding mismatch: {smoke}")
            if not marker.exists():
                first = make_trainer(smoke, 20, stop_at=10)
                first.train()
                if first.state.global_step != 10:
                    raise RuntimeError("smoke did not interrupt at step 10")
                second = make_trainer(smoke, 20)
                second.train(resume_from_checkpoint=str(smoke / "checkpoint-10"))
                if second.state.global_step != 20:
                    raise RuntimeError("20-step resume smoke did not complete")
                cc.write_atomic(marker, smoke_binding.encode())
            # Smoke must not contaminate the actual run.
            if not marker.exists():
                raise RuntimeError("resume smoke marker missing")
            if "first" in locals():
                del first, second
            model = None
            torch.cuda.empty_cache()
            set_seed(args.seed)
            model = get_peft_model(AutoModelForCausalLM.from_pretrained(
                MODEL, torch_dtype=torch.bfloat16, device_map="auto"), LoraConfig(**spec["config"]))
        root = args.drive_ckpt_dir / name
        binding = json.dumps({"base": MODEL, "hashes": plan["dataset_sha256"], "spec": spec,
                              "seed": args.seed, "epochs": args.epochs, "lr": args.lr,
                              "mask": args.mask_loss_assistant_only}, sort_keys=True)
        binding_path = root / "binding.json"
        if binding_path.exists() and binding_path.read_text() != binding:
            raise ValueError(f"checkpoint binding mismatch: {root}")
        cc.write_atomic(binding_path, binding.encode())
        from transformers.trainer_utils import get_last_checkpoint
        checkpoint = get_last_checkpoint(str(root))
        trainer = make_trainer(root)
        trainer.train(resume_from_checkpoint=checkpoint)
        if trainer.state.global_step < trainer.state.max_steps:
            raise RuntimeError("session stopped after checkpoint; resume to complete before export")
        trainer.save_model(spec["adapter_dir"])
        tokenizer.save_pretrained(spec["adapter_dir"])
        subprocess.run(spec["export_command"], check=True)
        del trainer
        model = None
        torch.cuda.empty_cache()
    exports = {name: {"path": spec["gguf"], "sha256": cc.sha256_file(Path(spec["gguf"]))}
               for name, spec in plan["adapters"].items()}
    cc.write_atomic(args.out_dir / "dm_lora_manifest.json", json.dumps(
        {"base_model": MODEL, "exports": exports, "llama_server": plan["llama_server"]}, indent=2).encode())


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
