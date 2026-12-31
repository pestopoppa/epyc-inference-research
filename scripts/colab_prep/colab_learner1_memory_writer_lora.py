#!/usr/bin/env python3
"""Learner-1 extractive memory writes. The pre-spend path needs only Python.

Run --mutation-gate-only on CPU before provisioning Colab. Install PyTorch,
Transformers and PEFT in the training runtime, and pass the verified receipt.
Native LoCoMo transcripts produce silver extractive labels. An annotated bundle
can instead supply episodes with id, source_id, turns, reference and optional
memory fields. Each turn or write has speaker and text fields.
"""

import argparse
import hashlib
import json
import math
import os
import re
import struct
import tarfile
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

MODELS = ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B")
PROJECTIONS = dict(q_proj="attn_q", k_proj="attn_k", v_proj="attn_v", o_proj="attn_output")
RANK, ALPHA = 16, 32
MUTATIONS = ("drop", "invent", "swap_people", "hedge")
RECEIPT = "pre_spend_mutation_receipt.json"
SCHEMA = "learner1-mutation-v1"
HEDGE = re.compile(r"\b(?:maybe|might|possibly|probably|perhaps|something|somewhere|sometime)\b")


@dataclass(frozen=True)
class Write:
    speaker: str
    text: str


@dataclass(frozen=True)
class Episode:
    id: str
    source_id: str
    turns: tuple[Write, ...]
    reference: tuple[Write, ...]
    memory: tuple[Write, ...] = ()


def words(text):
    return re.findall(r"[^\W_]+", text.casefold())


def normalized(text):
    return " ".join(words(text))


def identity(write):
    return normalized(write.speaker), normalized(write.text)


def builtin_episodes():
    scenarios = [
        ("Mira", "Jon", "My pottery class moved to Thursday at 7 pm.", "I keep the clay in locker 14."),
        ("Priya", "Omar", "I booked an aisle seat on flight 218.", "I will meet you at baggage carousel six."),
        ("Leah", "Noah", "My dog takes his tablet with breakfast.", "I put the refill in the blue cupboard."),
        ("Alma", "Theo", "I pledged to bring two folding tables.", "My van fits tables under two metres long."),
        ("Jin", "Rosa", "I renewed my library card through April.", "I returned the atlas at the Oak Street branch."),
        ("Asha", "Ben", "My greenhouse uses rainwater from the east tank.", "I ordered a new pump rated at 12 volts."),
        ("Luca", "Inez", "I switched my running route to the canal.", "My race bib is number 312."),
        ("Nia", "Hugo", "I teach piano on Mondays at the community centre.", "I can tune the upright this Saturday."),
        ("Eli", "Zara", "My laptop uses a 65 watt USB charger.", "I left my spare adapter at reception."),
        ("Aya", "Sam", "I signed up for the beginner Spanish group.", "I am leading the Wednesday conversation circle."),
        ("Tess", "Rafi", "My team deploys after the Tuesday standup.", "I own the rollback checklist for Atlas."),
        ("Fern", "Dev", "I reserved the upstairs room for six guests.", "I requested a dairy free dessert for myself."),
        ("Rio", "Cass", "I keep my emergency key with the caretaker.", "I reset my front door code after the renovation."),
        ("Nell", "Ivo", "I moved my dentist appointment to noon on Friday.", "My insurance renews on the first of May."),
        ("Maya", "Sol", "I submitted my permit to the county office.", "I have the stamped plans in a yellow folder."),
        ("Rey", "Ana", "My camera needs a UHS II memory card.", "I lent my tripod to the photography club."),
        ("Ali", "Ruth", "I bake sourdough at 230 degrees Celsius.", "I feed my starter with rye flour."),
        ("Pia", "Cal", "I installed the router in the hall cabinet.", "I labelled the fibre cable with orange tape."),
        ("Ida", "Dan", "I get my prescriptions from West End Pharmacy.", "I collect my refills on the second Monday."),
        ("Liv", "Roy", "My rowing practice starts at dawn on Sundays.", "I store my oars in rack nine."),
        ("Bea", "Sid", "I chart expenses in the Cedar workbook.", "I reconcile my receipts on the last weekday."),
        ("Jules", "Kai", "I moved my compost bin beside the shed.", "I collect coffee grounds from the bakery."),
        ("Eve", "Max", "I switched my reading group to audio books.", "I borrow recordings through the city library app."),
        ("Remy", "Bo", "My first shift at the food bank starts at eight.", "I operate the loading dock on Fridays."),
        ("Dara", "Leo", "I booked cabin 23 for the hiking trip.", "I am renting snowshoes at the north lodge."),
        ("Shay", "Milo", "I use cobalt glaze on my dinner plates.", "My kiln fires stoneware at cone six."),
        ("Aria", "Neil", "I parked near elevator C on level four.", "I saved my ticket in my coat pocket."),
        ("Kit", "Tara", "I send my invoices on the tenth of each month.", "I file my tax copies in the copper binder."),
        ("Gus", "Jade", "I booked the aft bicycle berth on the ferry.", "I collect my ferry pass from window three."),
        ("Esme", "Finn", "I switched to unscented detergent for my work clothes.", "I wash my uniforms at the laundrette on Pine Avenue."),
    ]
    episodes = []
    for index, (first, second, statement, reply) in enumerate(scenarios):
        reference = (Write(first, statement), Write(second, reply))
        turns = (Write(second, "What should we keep on record?"), *reference)
        label = f"builtin-{index:02}"
        episodes.append(Episode(label, label, turns, reference))
    return episodes


def read_bundle(path):
    if path.name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(path) as archive:
            members = [member for member in archive if member.isfile()
                       and Path(member.name).suffix == ".json"]
            preferred = [m for m in members if Path(m.name).stem in {"locomo10", "episodes"}]
            candidates = preferred or members
            if len(candidates) != 1:
                raise ValueError("Bundle must identify one locomo10.json or episodes.json")
            with archive.extractfile(candidates[0]) as stream:
                return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def load_episodes(path):
    if path is None:
        return builtin_episodes()
    data = read_bundle(path)
    rows = data.get("episodes", data.get("samples", [])) if isinstance(data, dict) else data
    episodes = []
    for row in rows:
        if "turns" in row:
            episodes.append(Episode(
                str(row["id"]), str(row["source_id"]),
                tuple(Write(**item) for item in row["turns"]),
                tuple(Write(**item) for item in row["reference"]),
                tuple(Write(**item) for item in row.get("memory", [])),
            ))
            continue
        source = str(row["sample_id"])
        conversation = row["conversation"]
        sessions = sorted((key for key in conversation if re.fullmatch(r"session_\d+", key)),
                          key=lambda key: int(key.split("_")[1]))
        for key in sessions:
            turns = tuple(Write(turn["speaker"], turn["text"]) for turn in conversation[key])
            # Silver labels select short, crisp declarations from each speaker.
            reference = {}
            for turn in turns:
                speaker, claim = identity(turn)
                if (5 <= len(words(claim)) <= 35 and turn.text.rstrip().endswith(".")
                        and not HEDGE.search(claim)):
                    reference.setdefault(speaker, turn)
            if len(reference) >= 2:
                episodes.append(Episode(f"{source}/{key}", source, turns, tuple(reference.values())))
    if not episodes or len({episode.id for episode in episodes}) != len(episodes):
        raise ValueError("Expected distinct nonempty memory episodes")
    return episodes


def score_writes(episode, writes):
    """Score verbatim claims against turns, with reference coverage and novelty."""
    evidence = {identity(turn) for turn in episode.turns}
    speakers = {speaker for speaker, _ in evidence}
    existing = {identity(write) for write in episode.memory}
    target = {identity(write) for write in episode.reference} - existing
    supported = set()
    support = grounded = crisp = redundant = 0
    for write in writes:
        key = identity(write)
        speaker, claim = key
        supported_claim = key in evidence
        support += supported_claim
        # A known name alone cannot validate a misattributed quote.
        grounded += speaker in speakers and (
            supported_claim or not any(text == claim for _, text in evidence)
        )
        crisp += len(words(claim)) >= 4 and not HEDGE.search(claim)
        redundant += key in existing
        existing.add(key)
        if supported_claim:
            supported.add(key)
    count = len(writes)
    factual_support = support / count if count else 0.0
    grounding = grounded / count if count else 0.0
    specificity = crisp / count if count else 0.0
    redundancy = redundant / count if count else 0.0
    novelty = 1 - redundancy if count else 0.0
    recall = len(target & supported) / len(target) if target else float(not writes)
    return {
        "factual_support": factual_support, "entity_grounding": grounding,
        "specificity": specificity, "non_redundancy": novelty, "redundant_write_rate": redundancy,
        "reference_coverage": recall,
        "composite_score": recall * (0.50 * factual_support + 0.20 * grounding
                                     + 0.15 * specificity + 0.15 * novelty),
    }


def mutate(reference, kind):
    first, *rest = reference
    if kind == "drop":
        return tuple(rest)
    if kind == "invent":
        return (*reference, Write(first.speaker, "I bought a private submarine for 813 million euros."))
    if kind == "swap_people":
        other = next((write.speaker for write in rest
                      if normalized(write.speaker) != normalized(first.speaker)), None)
        if other is None:
            raise ValueError("Swap requires two referenced speakers")
        return tuple(Write(other if write.speaker == first.speaker else first.speaker
                           if write.speaker == other else write.speaker, write.text)
                     for write in reference)
    if kind == "hedge":
        return (Write(first.speaker, "Maybe something might happen sometime."), *rest)
    raise ValueError(f"Unknown mutation {kind}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_sums(directory, files):
    path = directory / "SHA256SUMS"
    path.write_text("".join(f"{sha256(file)}  {file.name}\n" for file in files), encoding="utf-8")
    return path


def verify_sum(path):
    entries = [line for line in (path.parent / "SHA256SUMS").read_text().splitlines()
               if line.partition("  ")[2] == path.name]
    return entries == [f"{sha256(path)}  {path.name}"]


def sign_stats(wins, losses, ties, delta):
    # One-sided exact paired sign test. Ties still count against the win rate.
    total = wins + losses + ties
    non_ties = wins + losses
    p_value = sum(math.comb(non_ties, k) for k in range(losses + 1)) / (1 << non_ties)
    return {"wins": wins, "losses": losses, "ties": ties, "mean_delta": delta,
            "win_rate": wins / total if total else 0.0, "p_value": p_value}


def class_pass(stats):
    return stats["mean_delta"] < 0 and stats["win_rate"] >= 0.95 and stats["p_value"] < 0.01


def run_mutation_gate(episodes, out_dir):
    episodes = list(episodes)
    scores = {kind: [] for kind in MUTATIONS}
    eligible = 0
    sources = set()
    for episode in episodes:
        reference = episode.reference
        if len({normalized(write.speaker) for write in reference}) < 2:
            continue
        baseline = score_writes(episode, reference)
        if (baseline["factual_support"] != 1 or baseline["non_redundancy"] != 1
                or baseline["specificity"] != 1 or baseline["reference_coverage"] != 1):
            continue
        # Use one pair per independent conversation, including for multi-session LoCoMo.
        if episode.source_id in sources:
            continue
        sources.add(episode.source_id)
        eligible += 1
        for kind in MUTATIONS:
            changed = score_writes(episode, mutate(reference, kind))
            scores[kind].append(changed["composite_score"] - baseline["composite_score"])
    classes = {}
    for kind, deltas in scores.items():
        signs = Counter((delta > 0) - (delta < 0) for delta in deltas)
        classes[kind] = sign_stats(signs[-1], signs[1], signs[0], mean(deltas) if deltas else 0)
    receipt = {"schema": SCHEMA, "cu_spent": 0.0, "eligible_episodes": eligible,
               "input_episodes": len(episodes),
               "suite_sha256": fingerprint([asdict(episode) for episode in episodes]),
               "verifier_sha256": sha256(Path(__file__)),
               "classes": classes,
               "gate_pass": eligible >= 7 and all(map(class_pass, classes.values()))}
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / RECEIPT
    write_json(path, receipt)
    write_sums(out_dir, [path])
    return path


def verify_mutation_receipt(path):
    try:
        if not verify_sum(path):
            raise ValueError("SHA-256 mismatch")
        receipt = json.loads(path.read_text())
        count = receipt["eligible_episodes"]
        if (receipt["schema"] != SCHEMA or receipt["gate_pass"] is not True
                or receipt["cu_spent"] != 0.0 or type(count) is not int or count < 7
                or receipt["verifier_sha256"] != sha256(Path(__file__))
                or set(receipt["classes"]) != set(MUTATIONS)):
            raise ValueError("Missing or incompatible PASS")
        for stats in receipt["classes"].values():
            signs = [stats[key] for key in ("wins", "losses", "ties")]
            delta = stats["mean_delta"]
            if (any(type(n) is not int or n < 0 for n in signs) or sum(signs) != count
                    or not -1 <= delta < 0 or stats != sign_stats(*signs, delta)
                    or not class_pass(stats)):
                raise ValueError("Invalid mutation statistics")
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f"Pre-spend mutation gate refused training: {error}") from error
    return receipt


def content_key(episode):
    return tuple(tuple(identity(write) for write in group)
                 for group in (episode.turns, episode.reference, episode.memory))


def fivegrams(group):
    tokens = words(" ".join(write.text for write in group))
    return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:]))


def decontaminate(train, held_out):
    """Report mutually exclusive losses in pipeline order."""
    sources = {episode.source_id for episode in held_out}
    held_keys = {fingerprint(content_key(episode)) for episode in held_out}
    held_grams = [grams for episode in held_out
                  for group in (episode.turns, episode.reference, episode.memory)
                  if (grams := fivegrams(group))]
    counts = dict.fromkeys(("source", "exact_hash", "five_gram", "internal_dedup"), 0)
    seen = set()
    retained = []
    for episode in train:
        key = fingerprint(content_key(episode))
        if episode.source_id in sources:
            counts["source"] += 1
        elif key in held_keys:
            counts["exact_hash"] += 1
        elif any(len(grams & held) / min(len(grams), len(held)) >= 0.8
                 for group in (episode.turns, episode.reference, episode.memory)
                 if (grams := fivegrams(group)) for held in held_grams):
            counts["five_gram"] += 1
        elif key in seen:
            counts["internal_dedup"] += 1
        else:
            seen.add(key)
            retained.append(episode)
    return retained, counts


def split_episodes(episodes):
    sources = sorted({episode.source_id for episode in episodes}, key=fingerprint)
    held_sources = set(sources[:max(1, len(sources) // 3)])
    return ([episode for episode in episodes if episode.source_id not in held_sources],
            [episode for episode in episodes if episode.source_id in held_sources])


def parse_writes(text):
    try:
        data = json.loads(text)
        if not isinstance(data, list):
            return None
        for item in data:
            if (not isinstance(item, dict) or set(item) != {"speaker", "text"}
                    or not all(isinstance(value, str) and normalized(value) for value in item.values())):
                return None
        return tuple(Write(**item) for item in data)
    except (TypeError, ValueError):
        return None


def evaluate_writes(episodes, outputs):
    if not episodes or len(episodes) != len(outputs):
        raise ValueError("Evaluation requires a prediction per held-out episode")
    rows = []
    for episode, output in zip(episodes, outputs):
        writes = parse_writes(output)
        rows.append(dict(score_writes(episode, writes or ()), valid_format=float(writes is not None)))
    return {key: mean(row[key] for row in rows) for key in rows[0]}


def gguf_string(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def export_gguf(path, state, layers):
    """Write FP32 GGUF v3 from PEFT tensors, preserving row-major A and B."""
    tensors = {}
    pattern = re.compile(r"(?:.*\.)?layers\.(\d+)\.self_attn\.(\w+)\.lora_([AB])"
                         r"(?:\.default)?\.weight")
    for key, tensor in state.items():
        match = pattern.fullmatch(key)
        if match is None or match[2] not in PROJECTIONS:
            raise ValueError(f"Unexpected LoRA tensor {key}")
        layer, projection, part = int(match[1]), match[2], match[3].lower()
        name = f"blk.{layer}.{PROJECTIONS[projection]}.weight.lora_{part}"
        dims = tuple(tensor.shape)
        if (layer >= layers or name in tensors or len(dims) != 2 or min(dims) <= 0
                or dims[0 if part == "a" else 1] != RANK):
            raise ValueError(f"Invalid LoRA shape/name for {key}: {dims}")
        data = tensor.astype("<f4").tobytes(order="C")
        tensors[name] = (dims, data)
    if layers <= 0 or len(tensors) != layers * len(PROJECTIONS) * 2:
        raise ValueError("Incomplete uniform rank-16 LoRA")
    metadata = {"general.architecture": "qwen3", "general.type": "adapter", "adapter.type": "lora"}
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata) + 1))
    for key, value in metadata.items():
        header += gguf_string(key) + struct.pack("<I", 8) + gguf_string(value)
    header += gguf_string("adapter.lora.alpha") + struct.pack("<If", 6, ALPHA)
    offset = 0
    for name, ((rows, columns), data) in sorted(tensors.items()):
        header += gguf_string(name) + struct.pack("<IQQIQ", 2, columns, rows, 0, offset)
        offset += len(data) + (-len(data) % 32)
    with path.open("wb") as stream:
        stream.write(header)
        stream.write(bytes(-len(header) % 32))
        for _, data in (tensors[name] for name in sorted(tensors)):
            stream.write(data)
            stream.write(bytes(-len(data) % 32))


def save_checkpoint(path, state, save):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def check_checkpoint(state, run_id):
    step = state["step"]
    if (state["run_id"] != run_id or type(step) is not int or step < 0
            or len(state["losses"]) != step or state["assistant_tokens"] < step):
        raise ValueError("Checkpoint does not match the run or has an invalid cursor")
    return state


def smoke_gate(run, snapshot, reset, checkpoint):
    """Compare uninterrupted 20 steps with 10 saved steps + 10 restored steps."""
    full = run(20, None, False)
    expected = snapshot()
    reset()
    run(10, checkpoint, False)
    reset()
    resumed = run(20, checkpoint, True)
    passed = expected == snapshot() and full == resumed and len(resumed["losses"]) == 20
    return {"gate_pass": passed, "uninterrupted_steps": 20, "resume_step": 10,
            "assistant_tokens": resumed["assistant_tokens"]}


def writer_prompt(episode):
    return ("Write durable new memories as a JSON array with speaker and text keys. "
            "Copy each selected fact verbatim from the conversation with its speaker. "
            "Exclude questions, hedges and existing memories. Use [] if nothing should be written.\n"
            f"Conversation: {json.dumps([asdict(write) for write in episode.turns], ensure_ascii=False)}\n"
            f"Existing memories: {json.dumps([asdict(write) for write in episode.memory], ensure_ascii=False)}")


def response(episode):
    known = set(map(identity, episode.memory))
    return json.dumps([asdict(write) for write in episode.reference if identity(write) not in known],
                      ensure_ascii=False)


def encode_example(tokenizer, prefix, answer, max_length):
    completion = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prefix) + len(completion) > max_length:
        raise ValueError("Episode exceeds --max-length. Increase the limit or use smaller episodes.")
    return prefix + completion, [-100] * len(prefix) + completion


def retention_guard(path):
    if path:
        rows = read_bundle(path)
        if not isinstance(rows, list) or not rows or any(
            not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key].strip()
                                             for key in ("prompt", "answer")) for row in rows
        ):
            raise ValueError("Retention data requires a nonempty list of prompt/answer records")
        return [(row["prompt"], row["answer"]) for row in rows], "operator"
    return [
        ("Calculate 17 + 26. Reply with only the number.", "43"),
        ('Return only the JSON object {"ok":true}.', '{"ok":true}'),
        ('Emit only this tool call as JSON: lookup with city set to "Lima".',
         '{"name":"lookup","arguments":{"city":"Lima"}}'),
        ("Sort these three words alphabetically: pear apple plum. Separate with commas.",
         "apple, pear, plum"),
    ], "builtin"


def guard_accuracy(outputs, guards):
    def canonical(value):
        try:
            return json.loads(value)
        except ValueError:
            return value.strip()

    return sum(canonical(output) == canonical(answer) for output, (_, answer) in zip(outputs, guards))


def train_cuda(args, train, held_out, guards, gate_path, receipt):
    verify_mutation_receipt(gate_path)
    if sha256(gate_path) != receipt["mutation_receipt_sha256"]:
        raise ValueError("Pre-spend mutation receipt changed before training")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise ValueError("CUDA runtime required for training")
    started = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left", revision=args.revision)
    base = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.bfloat16, attn_implementation="eager",
    ).to(device)
    model = get_peft_model(base, LoraConfig(
        r=RANK, lora_alpha=ALPHA, target_modules=list(PROJECTIONS), task_type="CAUSAL_LM",
    ))
    model.config.use_cache = False

    def prompt(text):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )

    def encode(rendered):
        return tokenizer.encode(rendered, add_special_tokens=False)

    def state_dict():
        return {key: value.detach().cpu().clone()
                for key, value in get_peft_model_state_dict(model).items()}

    initial = state_dict()
    features = [encode_example(tokenizer, encode(prompt(writer_prompt(episode))), response(episode),
                               args.max_length) for episode in train]
    held_prompts = [prompt(writer_prompt(episode)) for episode in held_out]
    guard_prompts = [prompt(text) for text, _ in guards]
    if any(len(encode(text)) + args.max_new_tokens > args.max_length
           for text in held_prompts + guard_prompts):
        raise ValueError("Evaluation prompt plus generation budget exceeds --max-length")
    model_commit = getattr(base.config, "_commit_hash", None)
    if not model_commit:
        from huggingface_hub import HfApi
        model_commit = HfApi().model_info(args.model, revision=args.revision).sha
    run_id = fingerprint({
        "features": features, "model": args.model, "model_commit": model_commit,
        "seed": args.seed, "learning_rate": args.learning_rate,
        "verifier": receipt["mutation_receipt"]["verifier_sha256"],
        "rank": RANK, "alpha": ALPHA, "device": torch.cuda.get_device_name(device),
    })
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]

    def reset():
        set_peft_model_state_dict(model, initial)
        torch.manual_seed(args.seed)

    def run(steps, checkpoint, resume):
        optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, fused=False)
        cursor, losses, assistant_tokens = 0, [], 0
        if resume:
            saved = check_checkpoint(torch.load(checkpoint, map_location="cpu", weights_only=True),
                                     run_id)
            cursor, losses, assistant_tokens = saved["step"], saved["losses"], saved["assistant_tokens"]
            if cursor > steps:
                raise ValueError("Checkpoint is beyond requested training steps")
            set_peft_model_state_dict(model, saved["adapter"])
            optimizer.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["cpu_rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        model.train()
        for step in range(cursor, steps):
            ids, labels = features[step % len(features)]
            optimizer.zero_grad(set_to_none=True)
            result = model(input_ids=torch.tensor([ids], device=device),
                           labels=torch.tensor([labels], device=device))
            loss = result.loss
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite training loss at step {step + 1}")
            loss.backward()
            optimizer.step()
            losses.append(value)
            assistant_tokens += sum(label != -100 for label in labels)
            if checkpoint and ((step + 1) % args.save_every == 0 or step + 1 == steps):
                save_checkpoint(checkpoint, {
                    "run_id": run_id, "step": step + 1, "losses": losses,
                    "assistant_tokens": assistant_tokens, "adapter": state_dict(),
                    "optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device),
                }, torch.save)
        return {"losses": losses, "assistant_tokens": assistant_tokens}

    @torch.inference_mode()
    def generate(prompts):
        texts, tokens, seconds = [], 0, 0.0
        model.eval()
        for start in range(0, len(prompts), args.eval_batch_size):
            batch = tokenizer(prompts[start:start + args.eval_batch_size], padding=True,
                              add_special_tokens=False, return_tensors="pt").to(device)
            torch.cuda.synchronize(device)
            before = time.monotonic()
            output = model.generate(**batch, do_sample=False, use_cache=True,
                                    pad_token_id=tokenizer.pad_token_id,
                                    max_new_tokens=args.max_new_tokens)
            torch.cuda.synchronize(device)
            seconds += time.monotonic() - before
            completions = output[:, batch.input_ids.shape[1]:]
            eos = model.generation_config.eos_token_id
            eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
            tokens += sum(next((i + 1 for i, token in enumerate(row) if token in eos_ids), len(row))
                          for row in completions.tolist())
            texts.extend(tokenizer.batch_decode(completions, skip_special_tokens=True))
        return texts, {"generated_tokens": tokens, "tokens_per_second": tokens / seconds,
                       "generation_seconds": seconds}

    @torch.inference_mode()
    def full_vocab_kl(examples):
        model.eval()
        nats, tokens = 0.0, 0
        for rendered, answer in examples:
            ids, labels = encode_example(tokenizer, encode(rendered), answer, args.max_length)
            count = min(32, sum(label != -100 for label in labels))
            inputs = torch.tensor([ids[:-1]], device=device)
            with model.disable_adapter():
                reference = model(inputs, logits_to_keep=count).logits.float().log_softmax(-1)
            adapted = model(inputs, logits_to_keep=count).logits.float().log_softmax(-1)
            nats += (reference.exp() * (reference - adapted)).sum().item()
            tokens += count
        return {"base_to_adapter_nats": nats / tokens, "tokens": tokens,
                "max_answer_tokens_per_example": 32, "answer_window": "suffix"}

    workspace = args.drive_dir or args.out_dir
    workspace.mkdir(parents=True, exist_ok=True)
    checkpoint = workspace / "learner1_checkpoint.pt"
    with tempfile.TemporaryDirectory(dir=workspace, prefix="learner1-smoke-") as smoke_dir:
        reset()
        receipt["smoke"] = smoke_gate(
            run, lambda: {key: hashlib.sha256(value.numpy().tobytes()).hexdigest()
                          for key, value in state_dict().items()},
            reset, Path(smoke_dir) / "step10.pt",
        )
    write_json(args.out_dir / "smoke_receipt.json", receipt["smoke"])
    if not receipt["smoke"]["gate_pass"]:
        raise ValueError("20/10 checkpoint resume smoke failed")
    if args.smoke:
        return
    reset()

    with model.disable_adapter():
        base_outputs, base_speed = generate(held_prompts)
        base_guard, _ = generate(guard_prompts)
    receipt["training"] = run(args.steps, checkpoint, args.resume)
    tuned_outputs, tuned_speed = generate(held_prompts)
    tuned_guard, _ = generate(guard_prompts)

    base_count = guard_accuracy(base_guard, guards)
    tuned_count = guard_accuracy(tuned_guard, guards)
    base_correct = [guard_accuracy([output], [guard]) for output, guard in zip(base_guard, guards)]
    tuned_correct = [guard_accuracy([output], [guard]) for output, guard in zip(tuned_guard, guards)]
    lost = sum(before and not after for before, after in zip(base_correct, tuned_correct))
    gained = sum(after and not before for before, after in zip(base_correct, tuned_correct))
    receipt.update({
        "base": {**evaluate_writes(held_out, base_outputs), **base_speed},
        "lora": {**evaluate_writes(held_out, tuned_outputs), **tuned_speed},
        "held_out_full_vocab_kl": full_vocab_kl(
            [(rendered, response(episode)) for rendered, episode in zip(held_prompts, held_out)]
        ),
        "prior_role_retention": {
            "items": len(guards), "base_correct": base_count, "lora_correct": tuned_count,
            "acquired_items": gained, "lost_items": lost, "net_correct_items": tuned_count - base_count,
            "guard_pass": lost == 0, "source": receipt["retention_source"],
            "full_vocab_kl": full_vocab_kl(list(zip(guard_prompts, (answer for _, answer in guards)))),
        },
        "runtime": {"device": torch.cuda.get_device_name(device), "model_commit": model_commit,
                    "seconds": time.monotonic() - started, "cu_spent": args.cu_spent},
    })
    artifact = args.out_dir / "learner1_memory_writer.gguf"
    export_gguf(artifact, {key: value.float().numpy() for key, value in state_dict().items()},
                base.config.num_hidden_layers)
    package_results(args, checkpoint, gate_path, receipt, artifact)


def package_results(args, checkpoint, gate_path, receipt, artifact):
    if sha256(gate_path) != receipt["mutation_receipt_sha256"]:
        raise ValueError("Pre-spend mutation receipt changed during training")
    local_gate = args.out_dir / RECEIPT
    if local_gate.resolve() != gate_path.resolve():
        local_gate.write_bytes(gate_path.read_bytes())
    evaluation = args.out_dir / "eval_receipt.json"
    write_json(evaluation, receipt)
    package = [artifact, evaluation, local_gate, args.out_dir / "smoke_receipt.json"]
    manifest = write_sums(args.out_dir, package)
    if not all(map(verify_sum, package)):
        raise ValueError("Export SHA-256 verification failed")
    if args.out_tar:
        if args.out_tar.resolve() in {file.resolve() for file in [*package, manifest, checkpoint]}:
            raise ValueError("--out-tar collides with an output file")
        args.out_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.out_tar, "w:gz") as archive:
            for file in [*package, manifest]:
                archive.add(file, arcname=file.name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--revision", default="main")
    parser.add_argument("--bundle", type=Path, help="Local annotated or native LoCoMo training bundle")
    parser.add_argument("--held-out", type=Path, help="Local held-out bundle, otherwise split by source")
    parser.add_argument("--gate-bundle", type=Path, help="Local mutation suite, otherwise use --bundle or built-in")
    parser.add_argument("--retention-bundle", type=Path, help="Local prior-role prompt/answer records")
    parser.add_argument("--mutation-receipt", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--mutation-gate-only", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--smoke", action="store_true", help="Run the 20/10 resume check and exit")
    parser.add_argument("--drive-dir", type=Path, help="Mounted Drive directory for checkpointing")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("learner1-output"))
    parser.add_argument("--out-tar", type=Path)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cu-spent", type=float, help="Measured Colab CU when supplied by the operator")
    args = parser.parse_args(argv)
    try:
        gate_path = args.mutation_receipt
        if args.mutation_gate_only or gate_path is None:
            suite_path = args.gate_bundle or args.bundle
            gate_dir = args.out_dir if args.mutation_gate_only else args.out_dir / "pre_spend"
            gate_path = run_mutation_gate(load_episodes(suite_path), gate_dir)
        gate = verify_mutation_receipt(gate_path)
        if args.mutation_gate_only:
            print(f"PASS (0.00 CU) {gate_path}")
            return 0
        if min(args.steps, args.save_every, args.max_length, args.max_new_tokens,
               args.eval_batch_size) <= 0 or not 0 < args.learning_rate < math.inf:
            raise ValueError("Training, checkpoint and evaluation limits must be positive")
        if args.cu_spent is not None and not 0 <= args.cu_spent < math.inf:
            raise ValueError("--cu-spent must be nonnegative and finite")
        episodes = load_episodes(args.bundle)
        if args.held_out:
            train, held_out = episodes, load_episodes(args.held_out)
        else:
            train, held_out = split_episodes(episodes)
        train, counts = decontaminate(train, held_out)
        if not train or not held_out:
            raise ValueError("Decontamination requires nonempty disjoint train and held-out sets")
        for episode in [*train, *held_out]:
            if (not episode.reference or not set(map(identity, episode.reference))
                    <= set(map(identity, episode.turns))):
                raise ValueError(f"Episode {episode.id} lacks grounded reference writes")
        guards, source = retention_guard(args.retention_bundle)
        receipt = {
            "model": args.model, "rank": RANK, "alpha": ALPHA, "target_modules": list(PROJECTIONS),
            "mutation_receipt": gate, "mutation_receipt_sha256": sha256(gate_path),
            "seed": args.seed, "learning_rate": args.learning_rate,
            "eval_batch_size": args.eval_batch_size, "max_new_tokens": args.max_new_tokens,
            "train_episodes": len(train), "held_out_episodes": len(held_out),
            "train_sha256": fingerprint([asdict(episode) for episode in train]),
            "held_out_sha256": fingerprint([asdict(episode) for episode in held_out]),
            "held_out_ids": [episode.id for episode in held_out],
            "decontamination_removed": counts, "retention_source": source,
        }
        if args.dry_run:
            print(json.dumps({**receipt, "dry_run": True, "cu_spent": 0.0}, indent=2))
            return 0
        args.out_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = (args.drive_dir or args.out_dir) / "learner1_checkpoint.pt"
        if args.resume and (args.smoke or not checkpoint.is_file()):
            raise ValueError("--resume needs an existing training checkpoint and a full training run")
        if checkpoint.exists() and not (args.resume or args.smoke):
            raise ValueError("An existing checkpoint requires --resume or a new checkpoint directory")
        train_cuda(args, train, held_out, guards, gate_path, receipt)
        return 0
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
