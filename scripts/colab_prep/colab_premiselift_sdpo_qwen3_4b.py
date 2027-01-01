"""Single-GPU Premise-Lift SDPO ablation with resumable Colab/Drive artifacts."""
from __future__ import annotations

import argparse
import gc
import gzip
import importlib
import json
import math
import os
import random
import re
import shutil
import statistics
import tarfile
import tempfile
import time
import uuid
from contextlib import contextmanager, nullcontext
from decimal import Decimal
from pathlib import Path

if __package__:
    from . import colab_stablereinforce_tam_vs_sdpo as incumbent
    from . import sdpo_stack_decontam_retention as p12
else:
    import colab_stablereinforce_tam_vs_sdpo as incumbent
    import sdpo_stack_decontam_retention as p12

TASK = "COLAB-PREMISELIFT-SDPO-QWEN3-4B-1"
MODEL = "Qwen/Qwen3-4B-Thinking-2507"
REVISION = "768f209d9ea81521153ed38c47d515654e938aea"
BASE, SDPO, LIFT, NULL, CONTROL = ARMS = (
    "base", "sdpo_lam1", "sdpo_premiselift", "random_reward_null",
    "premise_control_meaning_vs_conflict",
)
EXPORT_ARMS = (SDPO, LIFT, NULL)
ORIGINAL, MEANING, CONFLICT = VARIANTS = ("original", "meaning_preserving", "conflict_premise")
TARGETS = {**incumbent.TARGETS, "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}
GUARD_FLOOR, GUARD_TOLERANCE, KLD_LIMIT = .80, .02, .10
SMOKE_MIDPOINT, SMOKE_END = 20, 30
CREDIT_SCALE = .1
CAMPAIGN_SECONDS = 6 * 3600
COUNTS = "per_item_counts.json"
ARM_METRICS = ("pass_at_1", "pass_at_8", "meaning_preserving_acc", "conflict_premise_acc",
               "paired_conflict_acc", "meaning_minus_conflict_acc")

atomic_file = incumbent.atomic_file
save_json = incumbent.save_json
read_json = incumbent.read_json
digest = incumbent.digest
sha256_file = incumbent.sha256_file


def premise_weights(original_logp, edited_logp, mask=None):
    """Detached FP32 trajectory weights with a valid-token mean of one."""
    import numpy as np

    original = np.asarray(original_logp, dtype=np.float32)
    edited = np.asarray(edited_logp, dtype=np.float32)
    valid = np.ones(original.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if original.ndim != 1 or original.shape != edited.shape or original.shape != valid.shape:
        raise ValueError("premise log-probs must align on completion tokens")
    salience = np.log1p(np.abs(edited[valid] - original[valid]))
    if not np.isfinite(salience).all():
        raise ValueError("nonfinite valid-token salience")
    weights = np.zeros_like(original)
    if salience.size:
        mean = salience.mean()
        mixed = (np.ones_like(salience) if mean <= 1e-4 else
                 .4 + .6 * np.minimum(salience / (mean + 1e-6), 2.5))
        weights[valid] = mixed / mixed.mean()
    return weights


def group_advantages(rewards):
    mean, std = statistics.fmean(rewards), statistics.pstdev(rewards)
    return [(reward - mean) / (std + 1e-6) for reward in rewards]


def null_reward(seed, sequence_id):
    return random.Random(f"{seed}:independent-null:{sequence_id}").randrange(2)


def completion_slice(prompt, completion):
    return slice(len(prompt) - 1, len(prompt) + len(completion) - 1)


def resolve_revision(config, requested, api=None):
    revision = getattr(config, "_commit_hash", None)
    if revision is None:
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        revision = api.model_info(MODEL, revision=requested).sha
    if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("unable to pin the Qwen model commit")
    return revision


def premise_pairs(split, n, seed):
    """Template-disjoint arithmetic with mechanically derived counterfactual labels."""
    templates = {
        "train": [
            ("Inez fills {a} crates with {b} pears each. How many pears?",
             "{a} crates each hold {b} pears for Inez. Count the pears.", int.__mul__),
            ("Jo packed {a} red beads and {b} blue beads. Count them.",
             "Of Jo's beads, {a} are red and {b} are blue. How many beads?", int.__add__),
            ("Sol had {a} vouchers and redeemed {b}. How many remain?",
             "Sol used {b} of {a} vouchers. Count the unused vouchers.", int.__sub__),
        ],
        "selection": [
            ("Water flows at {b} liters per minute for {a} minutes. How many liters?",
             "For {a} minutes the flow is {b} liters per minute. Give the volume.", int.__mul__),
        ],
        "evaluation": [
            ("A lift makes {a} trips carrying {b} boxes per trip. Total boxes?",
             "Count the boxes moved in {a} lift trips with {b} boxes each.", int.__mul__),
            ("A trail is {a} miles long. Sam walks {b} miles. Distance left?",
             "Sam travels {b} of the trail's {a} miles. How many miles remain?", int.__sub__),
            ("One pipe feeds {a} liters into a tank and another feeds {b}. Total liters?",
             "Add the second pipe's {b} liters to the first pipe's {a} liters.", int.__add__),
        ],
    }[split]
    rng = random.Random(f"{seed}:{split}")
    numbers = [(a, b) for a in range(24, 144) for b in range(2, 20)]
    rng.shuffle(numbers)
    if n > len(numbers):
        raise ValueError("too many premise pairs requested")
    rows = []
    for i, (a, b) in enumerate(numbers[:n]):
        text, paraphrase, operation = templates[i % len(templates)]
        changed = b + 1 + i % 3
        gold = str(operation(a, b))
        rows.append({"id": f"{split}-{i}", "source": f"premise_{split}", "variants": {
            ORIGINAL: {"text": text.format(a=a, b=b), "gold": gold},
            MEANING: {"text": paraphrase.format(a=a, b=b), "gold": gold},
            CONFLICT: {"text": text.format(a=a, b=changed), "gold": str(operation(a, changed))},
        }})
    return rows


def gsm_rows(n, seed, dry):
    if dry:
        data = [{"question": f"A catalog records {i + 2} coins. How many coins are recorded?",
                 "answer": f"#### {i + 2}"} for i in range(n)]
    else:
        from datasets import load_dataset

        data = list(load_dataset("openai/gsm8k", "main", split="test"))
    random.Random(seed).shuffle(data)
    return [{"id": f"gsm-{i}", "text": row["question"], "gold": incumbent.gsm8k_gold(row["answer"]),
             "source": "gsm8k_test"} for i, row in enumerate(data)]


def guard_items():
    rows = []
    for i in range(20):
        word = ("cobalt", "orchid", "maple", "quartz", "cedar")[i % 5] + str(i)
        instruction, gold = [
            (f"Write {word} in uppercase", word.upper()),
            (f"Reverse the characters in {word}", word[::-1]),
            (f"Give the last three characters of {word}", word[-3:]),
            (f"Give the decimal sum of {i + 11} and {i + 3}", str(2 * i + 14)),
        ][i % 4]
        rows.append({"id": f"instruction-{i}", "suite": "instruction", "gold": gold,
                     "text": f"{instruction}. Output only the answer."})
        call = {"name": ("lookup", "archive", "inspect", "notify")[i % 4],
                "arguments": {"record": word, "limit": i + 1}}
        rows.append({"id": f"tool-{i}", "suite": "tool_calling", "gold": call,
                     "text": f"Tool: {call['name']}. Record: {word}. Limit: {i + 1}.\n"
                     'Reply only in this format: <tool_call>{"name":"TOOL",'
                     '"arguments":{"record":"RECORD","limit":NUMBER}}</tool_call>'})
    return rows


def guard_pass(item, response, truncated):
    body = response.rsplit("</think>", 1)[-1].strip()
    if truncated or "<think>" in body:
        return False
    if item["suite"] == "instruction":
        return body == item["gold"]
    match = re.fullmatch(r"<tool_call>\s*(.*?)\s*</tool_call>", body, flags=re.DOTALL)
    if not match:
        return False

    def unique_object(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate tool field")
        return obj

    try:
        # Canonical JSON also distinguishes booleans/floats from integer arguments.
        return digest(json.loads(match[1], object_pairs_hook=unique_object)) == digest(item["gold"])
    except ValueError:
        return False


def flatten_pairs(pairs):
    return [{"id": f"{pair['id']}:{variant}", "source": pair["source"], **row}
            for pair in pairs for variant, row in pair["variants"].items()]


def prepare_manifest(args):
    guards = guard_items()
    train = premise_pairs("train", args.n_train * 2, args.seed)
    selection = premise_pairs("selection", max(4, args.n_eval // 10), args.seed)
    eval_pairs = premise_pairs("evaluation", args.n_eval * 2, args.seed)
    arithmetic = gsm_rows(args.n_eval, args.seed, args.dry_run)
    reports = {}

    def screen(name, rows, hold):
        result = p12.run_four_stage_decontamination(
            rows, hold, heldout_suites={row["source"] for row in hold if "source" in row}
            | {row["suite"] for row in hold if "suite" in row})
        reports[name] = {**result.receipt, "dropped": result.dropped}
        return result.retained

    def screen_pairs(name, pairs, hold, limit):
        rows = flatten_pairs(pairs)
        clean = screen(name, rows, hold)
        kept = {row["id"] for row in clean}
        result = [p for p in pairs if all(f"{p['id']}:{v}" in kept for v in VARIANTS)]
        reports[name]["complete_pairs"] = len(result)
        if len(result) < limit:
            raise ValueError(f"{name} has only {len(result)} clean premise pairs")
        return result[:limit]

    clean_gsm = screen("arithmetic", arithmetic, guards)[:args.n_eval]
    if len(clean_gsm) != args.n_eval:
        raise ValueError("too few clean GSM8K held-out prompts")
    clean_eval = screen_pairs("perturbed", eval_pairs, guards + clean_gsm, args.n_eval)
    heldout = guards + clean_gsm + flatten_pairs(clean_eval)
    clean_selection = screen_pairs("selection", selection, heldout, max(4, args.n_eval // 10))
    heldout += flatten_pairs(clean_selection)
    # Block every proposed held-out variant, including variants discarded from incomplete pairs.
    heldout += arithmetic + flatten_pairs(eval_pairs + selection)
    clean_train = screen_pairs("training", train, heldout, args.n_train)
    return {"train": clean_train, "selection": clean_selection, "arithmetic": clean_gsm,
            "perturbed": clean_eval, "guards": guards,
            "decontamination": {"passed": True, "splits": reports}}


def eval_plan(manifest):
    eval_rows = [(row, ORIGINAL, "arithmetic") for row in manifest["arithmetic"]]
    eval_rows += [(dict(id=pair["id"], **entry), variant, "perturbed")
                  for pair in manifest["perturbed"] for variant, entry in pair["variants"].items()]
    return {f"{row['id']}:{variant}": {**row, "variant": variant, "suite": suite}
            for row, variant, suite in eval_rows}


def answer_record(item, text, truncated):
    correct, diagnostics = incumbent.verify_answer(text, item["gold"], truncated)
    return {**diagnostics, "correct": correct, "text": text}


def write_gguf(path, state, layers):
    import gguf
    import numpy as np

    tensors = {}
    pattern = re.compile(r"(?:.*\.)?layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])"
                         r"(?:\.default)?\.weight")
    for key, value in state.items():
        match = pattern.fullmatch(key)
        if not match or match[2] not in TARGETS:
            raise ValueError(f"unrecognized LoRA tensor {key}")
        layer, target, suffix = match.groups()
        name = f"blk.{layer}.{TARGETS[target]}.weight.lora_{suffix.lower()}"
        if name in tensors:
            raise ValueError(f"duplicate GGUF tensor {name}")
        if hasattr(value, "detach"):
            value = value.detach().cpu().float().numpy()
        tensor = np.ascontiguousarray(value, dtype=np.float32)
        axis = 0 if suffix == "A" else 1
        if tensor.ndim != 2 or tensor.shape[axis] != p12.UNIFORM_RANK or not np.isfinite(tensor).all():
            raise ValueError(f"invalid rank or values for {name}")
        tensors[name] = tensor
    expected = {f"blk.{i}.{target}.weight.lora_{suffix}" for i in range(layers)
                for target in TARGETS.values() for suffix in "ab"}
    if not expected or tensors.keys() != expected:
        raise ValueError("incomplete Qwen3 LoRA tensor set")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        writer = gguf.GGUFWriter(staged, "qwen3")
        writer.add_type("adapter")
        writer.add_string("adapter.type", "lora")
        writer.add_float32("adapter.lora.alpha", p12.UNIFORM_ALPHA)
        for name, value in sorted(tensors.items()):
            writer.add_tensor(name, value)
        try:
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        reader = gguf.GGUFReader(staged)
        version = int(reader.fields["GGUF.version"].parts[-1][0])
        if version != 3 or {tensor.name for tensor in reader.tensors} != expected:
            raise ValueError("GGUF v3 tensor directory mismatch")
        if any(t.tensor_type != gguf.GGMLQuantizationType.F32
               or not np.array_equal(t.data, tensors[t.name]) for t in reader.tensors):
            raise ValueError("GGUF tensor readback mismatch")
        checksum = sha256_file(staged)
        with atomic_file(path) as output, staged.open("rb") as source:
            shutil.copyfileobj(source, output)
    if sha256_file(path) != checksum:
        raise ValueError("published GGUF checksum mismatch")
    return {"sha256": checksum, "version": version, "tensors": len(tensors), "dtype": "F32"}


def state_signature(state):
    """Hash adapter, optimizer, scheduler, and data cursor for reload parity."""
    return digest(incumbent.tensor_fingerprint(state))


def resume_smoke(advance, initial, save, load, check):
    continuous = load("continuous")
    if continuous is None:
        continuous = initial()
    while continuous["step"] < SMOKE_END:
        check()
        advance(continuous)
        if continuous["step"] == SMOKE_MIDPOINT:
            save("midpoint", continuous)
        if continuous["step"] % 5 == 0:
            save("continuous", continuous)
    signature = state_signature(continuous)
    resumed = load("resumed") or load("midpoint")
    if resumed is None or not SMOKE_MIDPOINT <= resumed["step"] <= SMOKE_END:
        raise ValueError("missing or invalid 20-step smoke midpoint")
    while resumed["step"] < SMOKE_END:
        check()
        advance(resumed)
        if resumed["step"] % 5 == 0:
            save("resumed", resumed)
    if signature != state_signature(resumed):
        raise RuntimeError("20/10 resume parity failed")
    return {"passed": True, "checkpoint_steps": SMOKE_MIDPOINT,
            "resumed_steps": SMOKE_END - SMOKE_MIDPOINT, "final_step": SMOKE_END,
            "signature": signature}


def credit_objective(student, teacher, ids, old, weights, advantage):
    """Incumbent JSD plus a trajectory-normalized, clipped signed replay term."""
    import torch

    jsd = incumbent.sdpo_jsd(student, teacher)
    logp = student.float().log_softmax(-1)
    chosen = logp.gather(-1, ids[:, None]).flatten()
    log_ratio = chosen - old
    ratio = log_ratio.clamp(-30, 30).exp()
    pg = -torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage)
    loss = jsd + CREDIT_SCALE * weights * pg
    with torch.no_grad():
        metrics = torch.stack((jsd.sum(), (.5 * log_ratio.square()).sum(),
                               (-(logp.exp() * logp).sum(-1)).sum(),
                               ((ratio < .8) | (ratio > 1.2)).sum(), ratio.sum()))
    return loss.sum(), metrics


def chat_tokens(tokenizer, text, hint=None, guard=False):
    if guard:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    else:
        text = incumbent.chat_prompt(tokenizer, text, hint)
    return tokenizer.encode(text, add_special_tokens=False)


def restore_think_prefix(tokenizer, text, prompt):
    if "</think>" not in text and "<think>" not in text:
        prefix = tokenizer.decode(prompt[-16:], skip_special_tokens=False)
        if prefix.rfind("<think>") > prefix.rfind("</think>"):
            return "<think>" + text
    return text


class GPUTrainer:
    def __init__(self, protocol, work, session):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.protocol, self.work, self.session = torch, protocol, work, session
        torch.manual_seed(protocol["seed"])
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=protocol["revision"])
        self.inner = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=protocol["revision"], dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="sdpa")
        config = self.inner.config
        if config.model_type != "qwen3" or resolve_revision(config, protocol["revision"]) != protocol["revision"]:
            raise ValueError("loaded model does not match the pinned Qwen3 revision")
        self.layers = config.num_hidden_layers
        spec = p12.build_lora_spec(self.layers)
        self.inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model = get_peft_model(self.inner, LoraConfig(
            r=spec["r"], lora_alpha=spec["lora_alpha"], target_modules=spec["target_modules"],
            lora_dropout=0., bias="none", task_type="CAUSAL_LM"))
        self.params = {name: p for name, p in self.model.named_parameters() if p.requires_grad}
        if (len(self.params) != self.layers * len(TARGETS) * 2
                or any("lora_" not in name or p.dtype != torch.float32 for name, p in self.params.items())):
            raise ValueError("expected only uniform FP32 LoRA trainable weights")
        self.initial_weights = self.weights()

    def weights(self):
        return {key: p.detach().cpu().clone() for key, p in self.params.items()}

    def fresh_optimizer(self):
        self.optimizer = self.torch.optim.AdamW(self.params.values(), lr=5e-5, weight_decay=0.)
        self.scheduler = self.torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: min(1., (step + 1) / 3.))

    def initial(self):
        self.fresh_optimizer()
        return {"step": 0, "weights": self.initial_weights, "curve": [],
                "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict()}

    def restore(self, state):
        self.fresh_optimizer()
        with self.torch.no_grad():
            for key, p in self.params.items():
                p.copy_(state["weights"][key])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])

    def prompt(self, text, hint=None, guard=False):
        return chat_tokens(self.tokenizer, text, hint, guard)

    def decode(self, tokens, ended, prompt):
        text = self.tokenizer.decode(tokens[:-1] if ended else tokens, skip_special_tokens=False)
        return restore_think_prefix(self.tokenizer, text, prompt)

    def generate(self, prompts, draws, seed, max_new, *, frozen=False, replay=False):
        from transformers import GenerationConfig

        torch = self.torch
        torch.manual_seed(seed)
        self.model.eval()
        eos = self.inner.generation_config.eos_token_id
        stop = {eos} if isinstance(eos, int) else set(eos or ())
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        if pad is None or not stop:
            raise ValueError("Qwen generation requires pad and EOS token IDs")
        width = max(map(len, prompts))
        ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device="cuda")
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device="cuda")
        config = GenerationConfig(
            do_sample=True, temperature=1. if replay else .7, top_p=1. if replay else .95,
            top_k=0, num_return_sequences=draws, max_new_tokens=max_new, eos_token_id=eos,
            pad_token_id=pad, use_cache=True, output_scores=replay, return_dict_in_generate=True)
        with torch.no_grad(), self.model.disable_adapter() if frozen else nullcontext():
            sampled = self.model.generate(input_ids=ids, attention_mask=mask, generation_config=config)
        tokens = sampled.sequences[:, width:]
        logp, entropy = (incumbent.sampled_logprobs_and_entropy(sampled.scores, tokens)
                         if replay else (None, None))
        records = []
        for i, sequence in enumerate(tokens.tolist()):
            end = next((j + 1 for j, t in enumerate(sequence) if t in stop), None)
            used = sequence[:end]
            record = {"tokens": used, "truncated": end is None}
            if replay:
                record.update(logprobs=logp[i][:end], entropy=entropy[i][:end])
            records.append(record)
        return [records[i:i + draws] for i in range(0, len(records), draws)]

    def hidden(self, prompt, completion, grad=False):
        torch = self.torch
        self.model.train(grad)
        with torch.set_grad_enabled(grad):
            ids = torch.tensor([prompt + completion], device="cuda")
            hidden = self.inner.model(input_ids=ids, use_cache=False).last_hidden_state
            return hidden[0, completion_slice(prompt, completion)]

    def replay_group(self, items, step, smoke):
        protocol = self.protocol
        rows = [item["variants"][ORIGINAL] for item in items]
        prompts = [self.prompt(row["text"]) for row in rows]
        count = protocol["group_size"]
        cap = min(protocol["replay_max_new_tokens"], 64) if smoke else protocol["replay_max_new_tokens"]
        seed = protocol["seed"] * 100003 + step * protocol["batch_items"]
        checkpoint = digest([MODEL, protocol["revision"], "frozen"])
        key = digest([checkpoint, prompts, [row["gold"] for row in rows], seed, count, cap])
        path = self.work / "replay" / f"{key}.json"
        if path.is_file():
            groups = read_json(path)
        else:
            groups = []
            outputs = self.generate(prompts, count, seed, cap, frozen=True, replay=True)
            for i, (row, prompt, batch) in enumerate(zip(rows, prompts, outputs, strict=True)):
                records = []
                for j, raw in enumerate(batch):
                    tokens = raw["tokens"]
                    text = self.decode(tokens, not raw["truncated"], prompt)
                    verdict = answer_record(row, text, raw["truncated"])
                    record = incumbent.rollout_record(
                        checkpoint, f"{key}:{i}:{j}", prompt, tokens, raw["logprobs"], raw["entropy"],
                        int(verdict["correct"]))
                    records.append({"rollout": record, "verifier": verdict})
                groups.append(records)
            save_json(path, groups)
        for i, (prompt, records) in enumerate(zip(prompts, groups, strict=True)):
            if len(records) != count:
                raise ValueError("shared replay group has wrong size")
            for j, entry in enumerate(records):
                record = entry["rollout"]
                incumbent.verify_rollout(record)
                if (record["prompt"] != prompt or record["checkpoint"] != checkpoint
                        or record["sequence_id"] != f"{key}:{i}:{j}" or len(record["tokens"]) > cap):
                    raise ValueError("shared replay group does not match the protocol")
        return groups

    def sequence_loss(self, arm, item, row, advantage):
        from torch.utils.checkpoint import checkpoint

        torch = self.torch
        head = self.inner.lm_head
        tokens, prompt = row["tokens"], row["prompt"]
        original = item["variants"][ORIGINAL]
        teacher = self.hidden(self.prompt(original["text"], original["gold"]), tokens)
        ids = torch.tensor(tokens, device="cuda")
        old = torch.tensor(row["logprobs"], device="cuda", dtype=torch.float32)
        slices = [slice(i, i + 32) for i in range(0, len(tokens), 32)]
        weights = torch.ones_like(old)
        if arm != SDPO:
            edited = item["variants"][MEANING if arm == CONTROL else CONFLICT]
            with torch.no_grad(), self.model.disable_adapter():
                ref = self.hidden(self.prompt(edited["text"]), tokens)
                chosen = torch.cat([
                    head(ref[s]).float().log_softmax(-1).gather(-1, ids[s, None]).flatten()
                    for s in slices])
            weights = torch.as_tensor(premise_weights(row["logprobs"], chosen.cpu().float().numpy()),
                                      device="cuda")
        hidden = self.hidden(prompt, tokens, grad=True)

        def chunk(h, target, token, reference, weight):
            with torch.no_grad():
                logits = head(target)
            return credit_objective(head(h), logits, token, reference, weight, advantage)

        losses, metrics = zip(*(checkpoint(chunk, hidden[s], teacher[s], ids[s], old[s], weights[s],
                                           use_reentrant=False) for s in slices), strict=True)
        mean_metrics = (torch.stack(metrics).sum(0) / len(tokens)).tolist()
        mean_metrics += [float((weights - 1).abs().mean())]
        return sum(losses) / len(tokens), mean_metrics

    def advance(self, arm, state, items, *, smoke=False):
        torch, protocol = self.torch, self.protocol
        step = state["step"]
        batch_size = 1 if smoke else protocol["batch_items"]
        items = [items[(step * batch_size + i) % len(items)] for i in range(batch_size)]
        groups = self.replay_group(items, -1 if smoke else step, smoke)
        torch.manual_seed(protocol["seed"] + step)
        self.optimizer.zero_grad(set_to_none=True)
        rewards, true_rewards, ledger, values, replay_ids = [], [], [], [], []
        total_loss = 0.
        for item, group in zip(items, groups, strict=True):
            rows = [entry["rollout"] for entry in group]
            truth = [row["reward"] for row in rows]
            signs = ([null_reward(protocol["seed"], row["sequence_id"]) for row in rows]
                     if arm == NULL else truth)
            rewards.extend(signs)
            true_rewards.extend(truth)
            for entry, row, advantage in zip(group, rows, group_advantages(signs), strict=True):
                loss, metrics = self.sequence_loss(arm, item, row, advantage if arm != SDPO else 0.)
                loss = loss / (batch_size * len(group))
                loss.backward()
                total_loss += float(loss.detach())
                ledger.append({"prompt_ids": row["prompt"], "response_ids": row["tokens"]})
                values.append([*metrics, float(entry["verifier"]["invalid"]),
                               float(entry["verifier"]["truncated"]), statistics.fmean(row["entropy"])])
                replay_ids.append(row["digest"])
        norm = torch.nn.utils.clip_grad_norm_(list(self.params.values()), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()
        names = ("jsd", "sampler_k2", "policy_entropy", "ratio_outside_clip", "mean_ratio",
                 "mean_abs_weight_shift", "invalid_rate", "truncation_rate", "sampler_entropy")
        cap = protocol["replay_max_new_tokens"]
        budget = batch_size * protocol["group_size"] * (min(64, cap) if smoke else cap)
        tokens = p12.token_budget_report(ledger, budget=budget)
        if not tokens["within_budget"]:
            raise RuntimeError("assistant-only token budget exceeded")
        state["curve"].append({
            **dict(zip(names, map(statistics.fmean, zip(*values, strict=True)), strict=True)),
            "loss": total_loss, "grad_norm": float(norm), "reward_mean": statistics.fmean(rewards),
            "verified_reward_mean": statistics.fmean(true_rewards), "replay": replay_ids, "tokens": tokens})
        state.update(step=step + 1, weights=self.weights(), optimizer=self.optimizer.state_dict(),
                     scheduler=self.scheduler.state_dict())

    def train(self, arm, items, smoke_receipts):
        directory = self.work / "training" / arm

        def load(name):
            path = directory / f"{name}.pt"
            if path.exists():
                return self.torch.load(path, map_location="cpu", weights_only=False)
            return None

        def save(name, state):
            with atomic_file(directory / f"{name}.pt") as stream:
                self.torch.save(state, stream)
            self.session.save()

        def smoke_advance(state):
            with self.session.gpu():
                self.restore(state)
                self.advance(arm, state, items[:1], smoke=True)

        if arm not in smoke_receipts:
            smoke_receipts[arm] = resume_smoke(
                smoke_advance, self.initial, save, load, self.session.check)
            self.session.save()

        state = load("main") or self.initial()
        if state["step"] > self.protocol["steps"]:
            raise ValueError("checkpoint is ahead of training protocol")
        self.restore(state)
        while state["step"] < self.protocol["steps"]:
            self.session.check()
            with self.session.gpu():
                self.advance(arm, state, items)
            save("main", state)
        return state

    def unchanged_kld(self, prompt, tokens):
        """Forward KL from frozen base on its own unchanged guard continuation."""
        torch = self.torch
        with torch.no_grad():
            with self.model.disable_adapter():
                ref = self.hidden(prompt, tokens)
            candidate = self.hidden(prompt, tokens)
            kl = []
            for start in range(0, len(tokens), 32):
                sl = slice(start, start + 32)
                lp = self.inner.lm_head(ref[sl]).float().log_softmax(-1)
                lq = self.inner.lm_head(candidate[sl]).float().log_softmax(-1)
                kl.append((lp.exp() * (lp - lq)).sum(-1))
            mean = float(torch.cat(kl).mean())
            if not math.isfinite(mean):
                raise ValueError("nonfinite prior-role KLD")
            return max(0., mean)


def select_eval_backend(args):
    if args.dry_run or args.eval_backend == "pytorch":
        return "pytorch"
    if args.eval_backend == "vllm":
        return "vllm"
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] >= 10:
        return "pytorch"
    try:
        importlib.import_module("vllm")
    except (ImportError, OSError):
        return "pytorch"
    return "vllm"


class VLLMEvaluator:
    def __init__(self, args, protocol, work, major):
        os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        self.llm = LLM(model=MODEL, revision=protocol["revision"], dtype="bfloat16",
                       max_model_len=max(3072, args.max_new_tokens + 1024),
                       max_num_seqs=256, gpu_memory_utilization=.85, enable_lora=True,
                       max_lora_rank=16, enforce_eager=major >= 10)
        self.tokenizer = self.llm.get_tokenizer()
        self.params, self.request, self.work = SamplingParams, LoRARequest, work

    def prompt(self, text, guard=False):
        return chat_tokens(self.tokenizer, text, guard=guard)

    def generate(self, arm, prompts, draws, seed, max_new):
        inputs = [{"prompt_token_ids": prompt} for prompt in prompts]
        request = None if arm == BASE else self.request(arm, ARMS.index(arm), str(
            self.work / "adapters" / arm))
        params = [self.params(n=draws, temperature=.7, top_p=.95, max_tokens=max_new, seed=seed + i,
                              detokenize=False) for i in range(len(prompts))]
        outputs = self.llm.generate(inputs, params, lora_request=request, use_tqdm=False)
        records = []
        for prompt, output in zip(prompts, outputs, strict=True):
            completions = sorted(output.outputs, key=lambda completion: completion.index)
            if [completion.index for completion in completions] != list(range(draws)):
                raise ValueError(f"incomplete vLLM draws for {arm}")
            rows = []
            for completion in completions:
                tokens = list(completion.token_ids)
                stop_ids = {self.tokenizer.eos_token_id, self.tokenizer.pad_token_id, completion.stop_reason}
                ended = completion.finish_reason == "stop" and tokens and tokens[-1] in stop_ids
                text = self.tokenizer.decode(tokens[:-1] if ended else tokens, skip_special_tokens=False)
                rows.append({"tokens": tokens, "text": restore_think_prefix(self.tokenizer, text, prompt),
                             "truncated": completion.finish_reason == "length"})
            records.append(rows)
        return records


def chunks(items, size):
    for offset in range(0, len(items), size):
        yield items[offset:offset + size]


def gate_retention(metrics, baseline, candidate):
    seeds = p12.FIXED_SEEDS

    def stage(rows, target):
        return {seed: {"target": target[str(seed)], "guards": rows[str(seed)]["guards"]}
                for seed in seeds}

    verdict = p12.evaluate_stage_retention(
        stage(baseline, metrics[BASE]["per_seed_target"]),
        stage(candidate, metrics["candidate"]["per_seed_target"]),
        guard_floor=GUARD_FLOOR, tolerance=GUARD_TOLERANCE)
    kld = {str(seed): candidate[str(seed)]["unchanged_output_kld"] for seed in seeds}
    holds = any(value > KLD_LIMIT for suites in kld.values() for value in suites.values())
    return {**verdict, "guard_floor": GUARD_FLOOR, "tolerance": GUARD_TOLERANCE,
            "unchanged_output_kld": kld, "kld_limit": KLD_LIMIT,
            "decision": "HOLD_KEEP_BASE" if holds else verdict["stacked_decision"]}


def measure_eval(trainer, arm, plan, args, store, work, session, *, vllm_eval=None):
    counts = store["counts"].setdefault(arm, {})
    groups = [("arithmetic", ORIGINAL), *(("perturbed", variant) for variant in VARIANTS)]
    for suite, variant in groups:
        count = args.eval_draws if suite == "arithmetic" else 1
        trial_sizes = ((count + 1) // 2, count // 2) if suite == "arithmetic" else (1,)
        ids = [key for key, row in plan.items() if row["suite"] == suite and row["variant"] == variant]
        batches = [ids] if vllm_eval else chunks(ids, args.eval_batch_items)
        for batch in batches:
            if all(key in counts for key in batch):
                continue
            session.check()
            with session.gpu(external=True) if vllm_eval else session.gpu():
                records = {key: [] for key in batch}
                sampler = vllm_eval or trainer
                if sampler:
                    prompts = [sampler.prompt(plan[key]["text"]) for key in batch]
                for seed, draws in zip(p12.FIXED_SEEDS, trial_sizes):
                    # Perturbation variants of a pair use the same seed across arms.
                    # The whole batch is regenerated if an imported shard is incomplete.
                    sampling_seed = int(digest([seed, [plan[key]["id"] for key in batch]])[:15], 16)
                    if vllm_eval:
                        outputs = vllm_eval.generate(arm, prompts, draws, sampling_seed, args.max_new_tokens)
                    elif trainer:
                        outputs = trainer.generate(prompts, draws, sampling_seed, args.max_new_tokens,
                                                   frozen=arm == BASE)
                    for i, key in enumerate(batch):
                        item = plan[key]
                        if vllm_eval:
                            rows = [(r["text"], r["truncated"]) for r in outputs[i]]
                        elif trainer:
                            rows = [(trainer.decode(r["tokens"], not r["truncated"], prompts[i]), r["truncated"])
                                    for r in outputs[i]]
                        else:
                            rng = random.Random(f"{seed}:{item['id']}")
                            rate = .25 + .09 * ARMS.index(arm)
                            rows = [(f"Final answer: \\boxed{{{item['gold'] if rng.random() < rate else -999}}}",
                                     False) for _ in range(draws)]
                        records[key].extend(answer_record(item, text, cut) for text, cut in rows)
            trace_path = f"traces/{arm}/{digest(batch)}.json.gz"
            artifact = write_trace(work / trace_path, records)
            for key, rows in records.items():
                flags = [row["correct"] for row in rows]
                entry = {"correct": sum(flags), "first": flags[0],
                         "seed_first": {str(p12.FIXED_SEEDS[0]): flags[0]},
                         "invalid": sum(row["invalid"] for row in rows),
                         "truncated": sum(row["truncated"] for row in rows)}
                if suite == "arithmetic":
                    entry["seed_first"][str(p12.FIXED_SEEDS[1])] = flags[trial_sizes[0]]
                if counts.setdefault(key, entry) != entry:
                    raise ValueError(f"sampled evaluation replay diverged for {arm}/{key}")
            if store["files"].setdefault(trace_path, artifact) != artifact:
                raise ValueError(f"conflicting evaluation trace for {arm}")
            session.save()


def write_trace(path, rows):
    with atomic_file(path) as output, gzip.GzipFile(fileobj=output, mode="wb", mtime=0, filename="") as stream:
        stream.write(json.dumps(rows, sort_keys=True, allow_nan=False).encode())
    return {"sha256": sha256_file(path)}


def measure_guards(trainer, arm, items, args, store, work, session, *, vllm_eval=None):
    if vllm_eval:
        generate_vllm_guards(vllm_eval, arm, items, args, store, work, session)
        return
    result = store["guards"].setdefault(arm, {})
    for seed in p12.FIXED_SEEDS:
        if str(seed) in result:
            continue
        stages = store["guard_progress"].setdefault(arm, {}).setdefault(str(seed), {})
        for batch in chunks(items, 4):
            batch_id = digest([item["id"] for item in batch])
            if batch_id in stages:
                continue
            session.check()
            measured = {}
            with session.gpu():
                if trainer:
                    prompts = [trainer.prompt(row["text"], guard=True) for row in batch]
                    sampling_seed = int(digest([seed, batch_id])[:15], 16)
                    ref_path = work / "guard_reference" / f"{seed}-{batch_id}.json"
                    reference = (read_json(ref_path) if ref_path.is_file() else trainer.generate(
                        prompts, 1, sampling_seed, args.guard_max_new_tokens, frozen=True))
                    if not ref_path.is_file():
                        save_json(ref_path, reference)
                    outputs = (reference if arm == BASE else
                               trainer.generate(prompts, 1, sampling_seed, args.guard_max_new_tokens))
                for i, item in enumerate(batch):
                    if trainer:
                        [generated], [ref] = outputs[i], reference[i]
                        truncated = generated["truncated"]
                        text = trainer.decode(generated["tokens"], not truncated, prompts[i])
                        kld = (0. if arm == BASE else trainer.unchanged_kld(prompts[i], ref["tokens"]))
                    else:
                        text = (item["gold"] if item["suite"] == "instruction" else
                                f"<tool_call>{json.dumps(item['gold'])}</tool_call>")
                        truncated, kld = False, 0. if arm == BASE else .005
                    if not math.isfinite(kld):
                        raise ValueError("nonfinite prior-role KLD")
                    measured[item["id"]] = {
                        "response": text, "passed": guard_pass(item, text, truncated),
                        "truncated": truncated, "kld": kld}
            stages[batch_id] = measured
            session.save()
        all_rows = {key: row for batch in stages.values() for key, row in batch.items()}
        result[str(seed)] = guard_summary(items, all_rows, [all_rows[item["id"]]["kld"] for item in items])
        session.save()


def guard_summary(items, rows, divergences):
    scores = {suite: {"pass": 0, "total": 0} for suite in p12.GUARD_SUITES}
    klds = {suite: [] for suite in p12.GUARD_SUITES}
    for item, kld in zip(items, divergences, strict=True):
        suite = item["suite"]
        scores[suite]["pass"] += rows[item["id"]]["passed"]
        scores[suite]["total"] += 1
        klds[suite].append(kld)
    return {"guards": scores, "unchanged_output_kld": {
        suite: statistics.fmean(values) for suite, values in klds.items()}}


def generate_vllm_guards(evaluator, arm, items, args, store, work, session):
    batch = digest([item["id"] for item in items])
    for seed in p12.FIXED_SEEDS:
        if str(seed) in store["guards"].get(arm, {}):
            continue
        stages = store["guard_progress"].setdefault(arm, {}).setdefault(str(seed), {})
        if batch not in stages:
            session.check()
            prompts = [evaluator.prompt(item["text"], guard=True) for item in items]
            sampling_seed = int(digest([seed, batch])[:15], 16)
            name = f"guard_reference/{seed}-{batch}.json"
            with session.gpu(external=True):
                if name not in store["files"]:
                    reference = evaluator.generate(BASE, prompts, 1, sampling_seed, args.guard_max_new_tokens)
                    save_json(work / name, reference)
                    store["files"][name] = {"sha256": sha256_file(work / name)}
                    session.save()
                elif arm == BASE:
                    reference = read_json(work / name)
                outputs = (reference if arm == BASE else evaluator.generate(
                    arm, prompts, 1, sampling_seed, args.guard_max_new_tokens))
            stages[batch] = {
                item["id"]: {"response": row["text"], "truncated": row["truncated"],
                             "passed": guard_pass(item, row["text"], row["truncated"])}
                for item, (row,) in zip(items, outputs, strict=True)}
            session.save()
        if arm == BASE:
            store["guards"].setdefault(arm, {})[str(seed)] = guard_summary(items, stages[batch], [0.] * len(items))
            session.save()


def measure_guard_kld(trainer, arm, items, store, work, session):
    batch = digest([item["id"] for item in items])
    results = store["guards"].setdefault(arm, {})
    prompts = [trainer.prompt(item["text"], guard=True) for item in items]
    for seed in p12.FIXED_SEEDS:
        if str(seed) in results:
            continue
        session.check()
        rows = store["guard_progress"][arm][str(seed)][batch]
        reference = read_json(work / f"guard_reference/{seed}-{batch}.json")
        divergences = []
        with session.gpu():
            for prompt, (row,) in zip(prompts, reference, strict=True):
                session.check()
                divergences.append(trainer.unchanged_kld(prompt, row["tokens"]))
        results[str(seed)] = guard_summary(items, rows, divergences)
        session.save()


def summarize(store):
    plan = store["protocol"]["eval_plan"]
    arithmetic = [key for key, row in plan.items() if row["suite"] == "arithmetic"]
    pair_ids = [row["id"] for row in plan.values()
                if row["suite"] == "perturbed" and row["variant"] == ORIGINAL]
    metrics, paired, retention, comparisons = {}, {}, {}, {}
    draws = store["protocol"]["eval_draws"]
    for arm, rows in store["counts"].items():
        if rows.keys() != plan.keys():
            continue
        a1 = [int(rows[key]["first"]) for key in arithmetic]
        a8 = [incumbent.pass_at_k(draws, rows[key]["correct"], 8) for key in arithmetic]
        original, meaning, conflict = (
            [int(rows[f"{key}:{variant}"]["first"]) for key in pair_ids] for variant in VARIANTS)
        paired[arm] = dict(zip(ARM_METRICS, (
            a1, a8, meaning, conflict, [a * c for a, c in zip(original, conflict, strict=True)],
            [m - c for m, c in zip(meaning, conflict, strict=True)]), strict=True))
        metrics[arm] = {key: statistics.fmean(values) for key, values in paired[arm].items()}
        metrics[arm].update(
            premise_original_acc=statistics.fmean(original),
            arithmetic_items=len(arithmetic), perturbed_pairs=len(pair_ids),
            invalid=sum(row["invalid"] for row in rows.values()),
            truncated=sum(row["truncated"] for row in rows.values()),
            per_seed_target={str(seed): statistics.fmean(rows[key]["seed_first"][str(seed)]
                                                         for key in arithmetic)
                             for seed in p12.FIXED_SEEDS})
    if BASE in metrics and guards_complete(store, BASE):
        for arm in metrics:
            if guards_complete(store, arm):
                retention[arm] = gate_retention(
                    {BASE: metrics[BASE], "candidate": metrics[arm]},
                    store["guards"][BASE], store["guards"][arm])
    if LIFT in paired:
        for control in (SDPO, NULL, CONTROL):
            if control in paired:
                comparisons[f"{LIFT}_vs_{control}"] = {
                    metric: incumbent.paired_bootstrap_ci(paired[LIFT][metric], paired[control][metric])
                    for metric in ARM_METRICS}
    return metrics, comparisons, retention


def guards_complete(store, arm):
    return set(store["guards"].get(arm, {})) == set(map(str, p12.FIXED_SEEDS))


def protocol_exports(protocol):
    return ARMS[1:] if protocol.get("eval_backend") == "vllm" else EXPORT_ARMS


def arm_complete(store, arm):
    return (store["counts"].get(arm, {}).keys() == store["protocol"]["eval_plan"].keys()
            and guards_complete(store, arm)
            and (arm == BASE or (store["smoke"].get(arm, {}).get("passed") is True
                                 and len(store["training"].get(arm, [])) == store["protocol"]["steps"]))
            and (arm not in protocol_exports(store["protocol"]) or f"{arm}.gguf" in store["files"]))


def recipe_decision(complete, retention, comparisons):
    if not complete or any(retention.get(arm, {}).get("decision") != "PROMOTE_STACK"
                           for arm in (BASE, SDPO)):
        return "HOLD_KEEP_BASE"
    if retention.get(LIFT, {}).get("decision") != "PROMOTE_STACK":
        return "HOLD_KEEP_BASE"
    incumbent_delta = comparisons[f"{LIFT}_vs_{SDPO}"]
    null_delta = comparisons[f"{LIFT}_vs_{NULL}"]
    meaning_delta = comparisons[f"{LIFT}_vs_{CONTROL}"]
    if (incumbent_delta["pass_at_8"]["ci_lo"] >= -.02
            and min(table["conflict_premise_acc"]["ci_lo"]
                    for table in (incumbent_delta, null_delta, meaning_delta)) > 0):
        return "PROMOTE_SDPO_PREMISELIFT"
    return "KEEP_SDPO_LAM1"


def new_store(protocol):
    return {"task": TASK, "protocol": protocol, "counts": {}, "training": {}, "smoke": {},
            "guards": {}, "guard_progress": {}, "files": {}, "spend": {}}


def merge_stores(left, right):
    if right["task"] != TASK or left["protocol"] != right["protocol"]:
        raise ValueError("incompatible counts protocol")
    protocol = left["protocol"]
    for arm, rows in right["counts"].items():
        if arm not in ARMS:
            raise ValueError("unknown arm in counts")
        target = left["counts"].setdefault(arm, {})
        for key, value in rows.items():
            item = protocol["eval_plan"].get(key)
            n = protocol["eval_draws"] if item and item["suite"] == "arithmetic" else 1
            first, count = value["first"], value["correct"]
            seeds = [str(seed) for seed in p12.FIXED_SEEDS[:min(2, n)]]
            seed_first = value["seed_first"]
            if (item is None or type(first) is not bool or type(count) is not int
                    or set(seed_first) != set(seeds) or seed_first[seeds[0]] != first
                    or any(type(v) is not bool for v in seed_first.values())
                    or not sum(seed_first.values()) <= count <= n - list(seed_first.values()).count(False)
                    or any(type(value[f]) is not int or not 0 <= value[f] <= n
                           for f in ("invalid", "truncated"))):
                raise ValueError(f"invalid counts for {arm}/{key}")
            if target.setdefault(key, value) != value:
                raise ValueError(f"conflicting counts for {arm}/{key}")
    for field in ("training", "smoke", "files"):
        for key, value in right[field].items():
            if left[field].setdefault(key, value) != value:
                raise ValueError(f"conflicting {field} for {key}")
    for arm, seeds in right["guards"].items():
        for seed, value in seeds.items():
            if left["guards"].setdefault(arm, {}).setdefault(seed, value) != value:
                raise ValueError(f"conflicting guard scores for {arm}/{seed}")
    for arm, seeds in right["guard_progress"].items():
        for seed, batches in seeds.items():
            target = left["guard_progress"].setdefault(arm, {}).setdefault(seed, {})
            for batch, value in batches.items():
                if target.setdefault(batch, value) != value:
                    raise ValueError(f"conflicting guard traces for {arm}/{seed}")
    curves = list(left["training"].values())
    if curves and any([row["replay"] for row in curve] != [row["replay"] for row in curves[0]]
                      for curve in curves[1:]):
        raise ValueError("training arms did not consume identical frozen replay")
    for key, entry in right["spend"].items():
        target = left["spend"].setdefault(key, entry.copy())
        if target["device"] != entry["device"]:
            raise ValueError("compute session device mismatch")
        if entry["cu"] is not None:
            if target["cu"] is not None and Decimal(target["cu"]) != Decimal(entry["cu"]):
                raise ValueError("conflicting billed CU")
            target["cu"] = entry["cu"]
        for field in ("gpu_seconds", "wall_seconds", "peak_allocated_bytes", "peak_reserved_bytes"):
            target[field] = max(target[field], entry[field])
    return left


class Session:
    def __init__(self, args, path, store, started, prior_gpu_seconds):
        self.path, self.store, self.started = path, store, started
        self.key = args.session_id or uuid.uuid4().hex
        self.limit = min(args.max_runtime_sec, CAMPAIGN_SECONDS - prior_gpu_seconds)
        self.torch = None
        device = "synthetic CPU"
        self.dry_run = args.dry_run
        if not args.dry_run:
            import torch

            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("real mode requires a BF16 CUDA GPU")
            self.torch = torch
            device = torch.cuda.get_device_name()
            self.torch.cuda.reset_peak_memory_stats()
        self.entry = store["spend"].setdefault(self.key, {
            "device": device, "wall_seconds": 0., "gpu_seconds": 0., "cu": "0" if args.dry_run else None,
            "peak_allocated_bytes": 0, "peak_reserved_bytes": 0})
        if self.entry["device"] != device:
            raise ValueError("session ID cannot change devices")
        self.before = self.entry["wall_seconds"]
        if args.cu_used is not None:
            set_billed_cu(self.entry, args.cu_used)

    def check(self):
        if time.monotonic() - self.started >= self.limit:
            raise incumbent.TimeLimit

    @contextmanager
    def gpu(self, *, external=False):
        if not self.torch:
            yield
            return
        if external:
            start = time.monotonic()
            try:
                yield
            finally:
                self.entry["gpu_seconds"] += time.monotonic() - start
            return
        cuda = self.torch.cuda
        start, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            end.synchronize()
            self.entry["gpu_seconds"] += start.elapsed_time(end) / 1000
            self.entry["peak_allocated_bytes"] = max(self.entry["peak_allocated_bytes"],
                                                      cuda.max_memory_allocated())
            self.entry["peak_reserved_bytes"] = max(self.entry["peak_reserved_bytes"],
                                                     cuda.max_memory_reserved())

    def save(self):
        self.entry["wall_seconds"] = self.before + time.monotonic() - self.started
        save_json(self.path, self.store)


def set_billed_cu(entry, amount):
    if entry["cu"] is not None and Decimal(entry["cu"]) != amount:
        raise ValueError("session already has a different billed CU value")
    entry["cu"] = str(amount)


def dry_train(arm, items, protocol, work, store, session):
    import numpy as np

    def initial():
        return {"step": 0, "weight": 0., "momentum": 0., "curve": []}

    def advance(state):
        step = state["step"]
        batch = [items[(step * protocol["batch_items"] + i) % len(items)]
                 for i in range(protocol["batch_items"])]
        replay, gradients, examples = [], [], []
        shifts = {MEANING: [], CONFLICT: []}
        for item in batch:
            ids = [digest([protocol["seed"], step, item["id"], i])
                   for i in range(protocol["group_size"])]
            truth = [i % 2 for i in range(len(ids))]
            rewards = [null_reward(protocol["seed"], key) for key in ids] if arm == NULL else truth
            for i, advantage in enumerate(group_advantages(rewards)):
                original = [-2., -2., -2.]
                meaning = premise_weights(original, [-2., -2.00001, -2.])
                conflict = premise_weights(original, [-2., -8., -3.])
                shifts[MEANING].append(float(np.abs(meaning - 1).mean()))
                shifts[CONFLICT].append(float(np.abs(conflict - 1).mean()))
                weights = meaning if arm == CONTROL else conflict
                positive = weights * abs(advantage)
                negative = weights * -abs(advantage)
                if not np.array_equal(positive, -negative) or not np.isclose(weights.mean(), 1):
                    raise ValueError("synthetic signed credit check failed")
                credit = 0. if arm == SDPO else advantage * float(weights @ np.array([-.3, .1, .7]))
                gradients.append(state["weight"] - .15 - CREDIT_SCALE * credit)
                examples.append({"prompt_ids": [1, 2], "response_ids": [i, 1, 0]})
            replay.extend(ids)
        momentum = .9 * state["momentum"] + statistics.fmean(gradients)
        state.update(momentum=momentum, weight=state["weight"] - .01 * momentum, step=step + 1)
        state["curve"].append({
            "replay": replay, "tokens": p12.token_budget_report(examples, 3 * len(examples)),
            "credit": {key: statistics.fmean(values) for key, values in shifts.items()},
            "sign_symmetric": True})

    directory = work / "synthetic" / arm

    def save(name, value):
        save_json(directory / f"{name}.json", value)

    def load(name):
        path = directory / f"{name}.json"
        return read_json(path) if path.is_file() else None

    if arm not in store["smoke"]:
        store["smoke"][arm] = resume_smoke(advance, initial, save, load, session.check)
        session.save()
    state = load("main") or initial()
    while state["step"] < protocol["steps"]:
        session.check()
        advance(state)
        save("main", state)
    return state


def dry_weights(state, arm, seed):
    import numpy as np

    rng = np.random.default_rng(seed + ARMS.index(arm))
    weights = {}
    for target in TARGETS:
        group = "self_attn" if target in incumbent.TARGETS else "mlp"
        for component, shape in (("A", (16, 4)), ("B", (4, 16))):
            weights[f"model.layers.0.{group}.{target}.lora_{component}.weight"] = (
                rng.normal(scale=.01, size=shape) + state["weight"])
    return weights


def copy_files(store, source, out):
    for name, metadata in store["files"].items():
        if not (name in {f"{arm}.gguf" for arm in protocol_exports(store["protocol"])}
                or re.fullmatch(r"guard_reference/[0-9]+-[a-f0-9]{64}\.json", name)
                or re.fullmatch(r"traces/(" + "|".join(ARMS) + r")/[a-f0-9]{64}\.json\.gz", name)):
            raise ValueError(f"invalid artifact path {name}")
        src, dest = source / name, out / name
        expected = metadata["sha256"]
        if dest.is_file() and sha256_file(dest) == expected:
            continue
        if not src.is_file() or sha256_file(src) != expected:
            raise ValueError(f"missing or corrupt artifact {src}")
        with atomic_file(dest) as output, src.open("rb") as stream:
            shutil.copyfileobj(stream, output)
        if sha256_file(dest) != expected:
            raise ValueError(f"copied artifact checksum mismatch for {dest}")


def package(out, store, manifest, archive=None, timed_out=False):
    metrics, comparisons, retention = summarize(store)
    completed = [arm for arm in ARMS if arm_complete(store, arm)]
    complete = len(completed) == len(ARMS)
    spend = store["spend"]
    known_cu = sum((Decimal(row["cu"]) for row in spend.values() if row["cu"] is not None), Decimal(0))
    missing_cu = [key for key, row in spend.items() if row["cu"] is None]
    protocol = store["protocol"]
    gpu_seconds = math.fsum(s["gpu_seconds"] for s in spend.values())
    within_cap = gpu_seconds <= CAMPAIGN_SECONDS
    receipt = {
        "task": TASK, "status": ("complete" if complete else
                                 "partial_time_limit" if timed_out else "partial"),
        "completed_arms": completed, "mode": protocol["mode"], "model": MODEL,
        "model_commit_sha": protocol["revision"] if protocol["mode"] == "real" else None,
        "protocol": {k: v for k, v in protocol.items() if k != "eval_plan"},
        "p12_decontamination": manifest["decontamination"], "p12_retention": retention,
        "resume_smoke": store["smoke"], "arm_metrics": metrics, "paired_bootstrap": comparisons,
        "recipe_decision": recipe_decision(complete and within_cap, retention, comparisons),
        "decision_applicable": complete and within_cap and protocol["mode"] == "real",
        "artifacts": {k: v for k, v in store["files"].items() if k.endswith(".gguf")},
        "compute": {"sessions": spend, "wall_seconds": math.fsum(s["wall_seconds"] for s in spend.values()),
                    "gpu_seconds": gpu_seconds, "within_gpu_cap": within_cap,
                    "gpu_timer": ("synchronized CUDA events for PyTorch and wall time for vLLM"
                                  if protocol.get("eval_backend") == "vllm" else
                                  "synchronized CUDA event spans around GPU workload"),
                    "cu": None if missing_cu else str(known_cu), "known_cu": str(known_cu),
                    "unmetered_sessions": missing_cu},
    }
    save_json(out / "receipt.json", receipt)
    save_json(out / "manifest.json", manifest)
    save_json(out / COUNTS, store)
    names = sorted({"receipt.json", "manifest.json", COUNTS, *store["files"]})
    sums = "".join(f"{sha256_file(out / name)}  {name}\n" for name in names)
    with atomic_file(out / "SHA256SUMS") as stream:
        stream.write(sums.encode())
    for line in (out / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        if name not in names or sha256_file(out / name) != checksum:
            raise ValueError("output SHA256SUMS verification failed")
    if archive:
        if archive.resolve() in {(out / name).resolve() for name in names + ["SHA256SUMS"]}:
            raise ValueError("archive would overwrite an output artifact")
        with atomic_file(archive) as stream, tarfile.open(fileobj=stream, mode="w:gz") as tar:
            for name in names + ["SHA256SUMS"]:
                tar.add(out / name, arcname=name)
    return receipt


def make_protocol(args, manifest, revision, layers, backend):
    return {
        "mode": "dry_run" if args.dry_run else "real", "model": MODEL,
        "revision": revision, "seed": args.seed, "steps": args.steps, "group_size": args.group_size,
        "batch_items": args.batch_items, "eval_batch_items": args.eval_batch_items,
        "eval_draws": args.eval_draws, "max_new_tokens": args.max_new_tokens,
        "guard_max_new_tokens": args.guard_max_new_tokens, "replay_max_new_tokens": args.replay_max_new_tokens,
        "eval_backend": backend,
        "lora": json.loads(json.dumps(p12.build_lora_spec(layers))),
        "manifest_sha256": digest(manifest), "eval_plan": eval_plan(manifest),
        "sdpo_lambda": 1, "credit_scale": CREDIT_SCALE, "policy_ratio_clip": [.8, 1.2],
        "salience": {"mean_floor": 1e-4, "epsilon": 1e-6, "clip": 2.5,
                     "mix_floor": .4, "max_final_weight": 4.75},
        "guard_floor": GUARD_FLOOR, "guard_tolerance": GUARD_TOLERANCE, "guard_kld_limit": KLD_LIMIT,
        "sampler": "shared_frozen_base_full_support", "eval_sampling": {"temperature": .7, "top_p": .95},
        "gpu_backend": "pytorch_bf16_sdpa", "campaign_gpu_cap_seconds": CAMPAIGN_SECONDS,
        "decision_rule": {"pass_at_8_noninferiority_margin": .02,
                          "conflict_ci_lower_bound_gt": 0., "conflict_comparators": [SDPO, NULL, CONTROL]},
        "objective": {SDPO: "full-vocabulary JSD", LIFT: "JSD + clipped signed conflict credit",
                      NULL: "JSD + clipped random-sign conflict credit",
                      CONTROL: "JSD + clipped signed meaning-preserving credit"},
    }


def train_arm(trainer, arm, manifest, protocol, layers, work, store, session):
    if trainer:
        state = trainer.train(arm, manifest["train"], store["smoke"])
    else:
        state = dry_train(arm, manifest["train"], protocol, work, store, session)
    previous = store["training"].setdefault(arm, state["curve"])
    if previous != state["curve"]:
        raise ValueError(f"resumed training curve differs for {arm}")
    replay = [row["replay"] for row in state["curve"]]
    if any([row["replay"] for row in curve] != replay for curve in store["training"].values()):
        raise ValueError("training arms did not consume identical frozen replay")
    artifact = f"{arm}.gguf"
    if arm in protocol_exports(protocol) and artifact not in store["files"]:
        weights = state["weights"] if trainer else dry_weights(state, arm, protocol["seed"])
        store["files"][artifact] = write_gguf(work / artifact, weights, layers)
    if protocol["eval_backend"] == "vllm":
        trainer.model.save_pretrained(work / "adapters" / arm)
    session.save()


def run_vllm_phases(args, pending, manifest, protocol, layers, work, store, session):
    cuda = session.torch.cuda
    guard_batch = digest([item["id"] for item in manifest["guards"]])
    generation = [
        arm for arm in pending if store["counts"].get(arm, {}).keys() != protocol["eval_plan"].keys()
        or any(str(seed) not in store["guards"].get(arm, {})
               and (arm == BASE or guard_batch not in store["guard_progress"].get(arm, {}).get(str(seed), {}))
               for seed in p12.FIXED_SEEDS)]
    kld = [arm for arm in pending if arm != BASE and not guards_complete(store, arm)]
    training = []
    for arm in pending:
        if arm == BASE:
            continue
        adapter = work / "adapters" / arm
        if (store["smoke"].get(arm, {}).get("passed") is not True
                or len(store["training"].get(arm, [])) != protocol["steps"]
                or f"{arm}.gguf" not in store["files"]
                or ((arm in generation or arm in kld) and not all(
                    (adapter / name).is_file() for name in ("adapter_config.json", "adapter_model.safetensors")))):
            training.append(arm)

    if training:
        session.check()
        with session.gpu():
            trainer = GPUTrainer(protocol, work, session)
        try:
            for arm in training:
                session.check()
                train_arm(trainer, arm, manifest, protocol, layers, work, store, session)
        finally:
            del trainer
            gc.collect()
            cuda.empty_cache()

    if generation:
        session.check()
        with session.gpu(external=True):
            evaluator = VLLMEvaluator(args, protocol, work, cuda.get_device_capability(0)[0])
        try:
            for arm in generation:
                measure_eval(None, arm, protocol["eval_plan"], args, store, work, session, vllm_eval=evaluator)
                measure_guards(None, arm, manifest["guards"], args, store, work, session, vllm_eval=evaluator)
        finally:
            del evaluator
            gc.collect()
            cuda.empty_cache()

    if kld:
        from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict

        session.check()
        with session.gpu():
            trainer = GPUTrainer(protocol, work, session)
        try:
            for arm in kld:
                session.check()
                with session.gpu():
                    weights = load_peft_weights(str(work / "adapters" / arm), device="cpu")
                    set_peft_model_state_dict(trainer.model, weights)
                measure_guard_kld(trainer, arm, manifest["guards"], store, work, session)
        finally:
            del trainer
            gc.collect()
            cuda.empty_cache()


def run(args):
    started = time.monotonic()
    out = args.out_dir
    merge_only = bool(args.merge_counts and args.only_arms is None)
    if merge_only:
        store = manifest = None
        for path in args.merge_counts:
            incoming = read_json(path)
            candidate_manifest = read_json(path.parent / "manifest.json")
            if digest(candidate_manifest) != incoming["protocol"]["manifest_sha256"]:
                raise ValueError("counts manifest checksum mismatch")
            if store is None:
                store, manifest = new_store(incoming["protocol"]), candidate_manifest
            merge_stores(store, incoming)
            copy_files(incoming, path.parent, out)
        if args.cu_used is not None:
            if args.session_id not in store["spend"]:
                raise ValueError("unknown compute session for billed CU")
            set_billed_cu(store["spend"][args.session_id], args.cu_used)
        return package(out, store, manifest, args.out_tar)

    root = args.checkpoint_dir or out / "checkpoints"
    request = args.only_arms or set(ARMS)
    settings = [args.dry_run, args.seed, args.n_train, args.n_eval, digest(guard_items())]
    manifest_path = root / "manifests" / f"{digest(settings)}.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else prepare_manifest(args)
    if not manifest_path.is_file():
        save_json(manifest_path, manifest)
    if args.dry_run:
        revision, layers = "synthetic", 1
    else:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(MODEL, revision=args.revision)
        revision, layers = resolve_revision(config, args.revision), config.num_hidden_layers
    backend = select_eval_backend(args)
    protocol = make_protocol(args, manifest, revision, layers, backend)
    work = root / digest(protocol)
    checkpoint = work / ("counts-" + digest(sorted(request))[:16] + ".json")
    save_json(work / "manifest.json", manifest)
    store = new_store(protocol)
    if checkpoint.is_file():
        merge_stores(store, read_json(checkpoint))
    previous = out / COUNTS
    imports = list(args.merge_counts)
    if previous.is_file() and read_json(previous)["protocol"] == protocol:
        imports.insert(0, previous)
    for path in dict.fromkeys(imports):
        incoming = read_json(path)
        merge_stores(store, incoming)
        copy_files(incoming, path.parent, work)
    timed_out = False
    pending = [arm for arm in ARMS if arm in request and not arm_complete(store, arm)]
    if pending:
        prior_gpu = {key: value["gpu_seconds"] for key, value in store["spend"].items()}
        for sibling in work.glob("counts-*.json"):
            for key, value in read_json(sibling)["spend"].items():
                prior_gpu[key] = max(prior_gpu.get(key, 0.), value["gpu_seconds"])
        session = Session(args, checkpoint, store, started, math.fsum(prior_gpu.values()))
        if not args.dry_run:
            print(f"Session {session.key} writing atomic checkpoints to {checkpoint}", flush=True)
        session.save()
        try:
            session.check()
            if backend == "vllm":
                run_vllm_phases(args, pending, manifest, protocol, layers, work, store, session)
            else:
                with session.gpu():
                    trainer = None if args.dry_run else GPUTrainer(protocol, work, session)
                for arm in pending:
                    session.check()
                    if arm != BASE:
                        train_arm(trainer, arm, manifest, protocol, layers, work, store, session)
                    measure_eval(trainer, arm, protocol["eval_plan"], args, store, work, session)
                    measure_guards(trainer, arm, manifest["guards"], args, store, work, session)
        except incumbent.TimeLimit:
            timed_out = True
        finally:
            session.save()
    elif args.cu_used is not None:
        if args.session_id not in store["spend"]:
            raise ValueError("unknown compute session for billed CU")
        set_billed_cu(store["spend"][args.session_id], args.cu_used)
        save_json(checkpoint, store)
    copy_files(store, work, out)
    return package(out, store, manifest, args.out_tar, timed_out)


def parse_arms(value):
    arms = {arm.strip() for arm in value.split(",")}
    if not arms <= set(ARMS):
        raise argparse.ArgumentTypeError(f"choose comma-separated arms from {', '.join(ARMS)}")
    return arms


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="deterministic CPU workflow fixture")
    parser.add_argument("--mode", choices=("real",), help="run BF16 training and evaluation on CUDA")
    parser.add_argument("--resume-smoke", action="store_true", help="enable mandatory live 20/10 gate")
    parser.add_argument("--only-arms", type=parse_arms)
    parser.add_argument("--merge-counts", nargs="+", type=Path, default=[])
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("premiselift_output"))
    parser.add_argument("--out-tar", type=Path)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--session-id")
    parser.add_argument("--cu-used", type=incumbent.parse_cu)
    parser.add_argument("--max-runtime-sec", type=float, default=3600.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--n-train", type=int)
    parser.add_argument("--n-eval", type=int)
    parser.add_argument("--eval-draws", type=int, default=8)
    parser.add_argument("--batch-items", type=int)
    parser.add_argument("--eval-batch-items", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--guard-max-new-tokens", type=int)
    parser.add_argument("--replay-max-new-tokens", type=int)
    parser.add_argument("--eval-backend", choices=("auto", "vllm", "pytorch"), default="auto")
    args = parser.parse_args(argv)
    merge_only = args.merge_counts and args.only_arms is None
    if args.dry_run and args.mode:
        parser.error("choose either --dry-run or --mode real")
    if not merge_only and not args.dry_run and (
            args.mode != "real" or not args.resume_smoke or args.checkpoint_dir is None):
        parser.error("live runs require --mode real --resume-smoke --checkpoint-dir")
    if args.cu_used is not None and (not args.session_id or (args.dry_run and args.cu_used != 0)):
        parser.error("billed CU requires --session-id and must be zero for dry runs")
    defaults = {"steps": (2, 16), "n_train": (8, 120), "n_eval": (6, 200),
                "batch_items": (2, 4), "max_new_tokens": (64, 1536),
                "guard_max_new_tokens": (64, 1024), "replay_max_new_tokens": (64, 1024)}
    for key, choices in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, choices[not args.dry_run])
    if (min(args.steps, args.n_train, args.n_eval, args.batch_items, args.eval_batch_items,
            args.max_new_tokens, args.guard_max_new_tokens, args.replay_max_new_tokens) < 1
            or max(args.n_train, args.n_eval) > 1080
            or args.group_size < 2 or args.eval_draws < 8
            or not 0 <= args.seed < 2**31 or not 0 < args.max_runtime_sec <= CAMPAIGN_SECONDS):
        parser.error("invalid training, sampling or runtime dimensions")
    receipt = run(args)
    print(json.dumps({"status": receipt["status"], "out_dir": str(args.out_dir),
                      "recipe_decision": receipt["recipe_decision"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
