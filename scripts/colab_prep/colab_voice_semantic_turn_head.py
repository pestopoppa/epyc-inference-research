"""Train a frozen-Qwen semantic turn head on time-aligned AMI meeting speech."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tarfile
import time

import numpy as np
import torch
from torch import nn


TASK = "COLAB-VOICE-SEMANTIC-TURN-HEAD-1"
SCHEMA = "voice_semantic_turn_head/v1"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DATASET = "edinburghcstr/ami"
REVISION = "46f28f2503e2ec48f8867a84eef356c70476beab"
SOURCES = ("ihm", "sdm")
SPLITS = {"train": "train", "calib": "validation", "test": "test"}
LABELS = ("hesitation", "backchannel", "added_input", "interruption")
FEATURES = (
    "pause_ms", "eou_prob", "speech_rate_wps", "pitch_slope_norm", "rms_energy_db",
    "vad_trailing_silence_ms", "overlap_ms", "token_entropy",
)
WEIGHTS = "voice_semantic_turn_head.safetensors"
ARTIFACTS = (WEIGHTS, "threshold_manifest.json", "receipt.json", "SHA256SUMS")
ALPHAS = (0.01, 0.02, 0.05)
DELTA = 0.05
FRAME_MS = 20
EOU_WINDOW_MS = 300
MAX_TOKENS = 256
FILLERS = {"uh", "um", "erm", "er", "hmm", "uhh", "umm"}
ACKS = {"yeah", "yes", "right", "okay", "ok", "mhm", "uh huh", "mm hmm", "mm", "uhuh", "sure", "exactly"}


@dataclass(frozen=True)
class Turn:
    clip: str
    meeting: str
    speaker: str
    text: str
    begin: float
    end: float


@dataclass(frozen=True)
class Example:
    turn: Turn
    context: Turn | None
    label: int
    pause_ms: float
    overlap_ms: float

    @property
    def prompt(self):
        previous = ""
        if self.context:
            role = "Speaker" if self.context.speaker == self.turn.speaker else "Other"
            previous = f"{role}: {self.context.text}\n"
        return f"{previous}Speaker: {self.turn.text}"


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_turn(row):
    return Turn(
        row["audio_id"], row["meeting_id"], row["speaker_id"],
        normalize(row["text"]), float(row["begin_time"]), float(row["end_time"]),
    )


def make_examples(turns, allowed_text):
    """Use future speaker activity only to weak-label the observed segment."""
    turns = sorted(turns, key=lambda turn: (turn.begin, turn.end, turn.clip))
    examples = []
    onsets = [turn.begin for turn in turns]
    active = []
    previous = None
    for index, turn in enumerate(turns):
        finished = [other for other in active if other.end <= turn.begin]
        if finished:
            previous = max(finished + ([previous] if previous else []), key=lambda t: t.end)
        active = [other for other in active if other.end > turn.begin]
        competing = [other for other in active if other.speaker != turn.speaker]
        active.append(turn)
        if turn.text not in allowed_text or not (0.08 <= turn.end - turn.begin <= 12):
            continue
        overlap = max(
            (min(other.end, turn.end) - turn.begin for other in competing), default=0.0,
        )
        pause = 0.0 if overlap or previous is None else turn.begin - previous.end
        if previous is None and not competing:
            continue
        words = turn.text.split()
        # The next post-segment onset is label evidence only.
        next_index = bisect_left(onsets, turn.end, lo=index + 1)
        following = turns[next_index] if next_index < len(turns) else None
        incumbent = max(competing, key=lambda t: t.end) if competing else previous
        retained = following is not None and following.begin - turn.end <= 2 and (
            following.speaker == incumbent.speaker
        )
        if words[0] in FILLERS and not competing and previous.speaker == turn.speaker:
            label = 0
        elif turn.text in ACKS and incumbent.speaker != turn.speaker and retained:
            label = 1
        elif overlap >= 0.1 and len(words) >= 3 and following is not None and (
            following.speaker == turn.speaker and following.begin - turn.end <= 2
        ):
            label = 3
        elif len(words) >= 3 and pause <= 2 and overlap < 0.1:
            label = 2
        else:
            continue
        context = previous if previous and previous.text in allowed_text else None
        examples.append(Example(turn, context, label, pause * 1000, overlap * 1000))
    return examples


def partition(turns_by_split, limit, seed):
    """Allocate meetings, identities and normalized utterances before building prompts."""
    occupied_meetings = set()
    occupied_speakers = set()
    examples = {}
    audit = {}
    eligible_by_split = {}
    text_splits = defaultdict(list)
    for split in reversed(SPLITS):
        meetings = defaultdict(list)
        for turn in turns_by_split[split]:
            if turn.meeting and turn.speaker and turn.end > turn.begin >= 0:
                meetings[turn.meeting].append(turn)
        eligible = {
            meeting: turns for meeting, turns in meetings.items()
            if meeting not in occupied_meetings
            and not any(turn.speaker in occupied_speakers for turn in turns)
        }
        eligible_by_split[split] = eligible
        occupied_meetings.update(eligible)
        occupied_speakers.update(turn.speaker for turns in eligible.values() for turn in turns)
        for utterance in {t.text for turns in eligible.values() for t in turns if t.text}:
            text_splits[utterance].append(split)
        audit[split] = {"excluded_meetings": len(meetings) - len(eligible)}

    # Allocate shared acknowledgments to all eligible partitions so common short
    # responses can be evaluated without placing the same utterance in two splits.
    owners = defaultdict(set)
    ack_types = Counter()
    for utterance, splits in sorted(text_splits.items(), key=lambda item: (len(item[1]), item[0])):
        if utterance in ACKS:
            owner = min(splits, key=lambda split: ack_types[split])
            ack_types[owner] += 1
        else:
            slot = int(digest(utterance.encode())[:8], 16) % len(splits)
            owner = splits[slot]
        owners[owner].add(utterance)

    for split, eligible in eligible_by_split.items():
        allowed = owners[split]
        pool = [example for turns in eligible.values() for example in make_examples(turns, allowed)]
        rng = np.random.default_rng(seed)
        selected = [pool[i] for i in rng.permutation(len(pool))[:limit]]
        examples[split] = selected
        audit[split].update({
            "official_split": SPLITS[split],
            "eligible_meetings": len(eligible),
            "speaker_count": len({example.turn.speaker for example in selected}),
            "excluded_shared_utterance_types": len({t.text for turns in eligible.values() for t in turns if t.text} - allowed),
            "candidate_count": len(pool),
            "class_counts": dict(Counter(LABELS[example.label] for example in selected)),
            "clip_ids_sha256": digest("\n".join(sorted(e.turn.clip for e in selected)).encode()),
        })
    assert_disjoint(examples)
    return examples, audit


def assert_disjoint(examples):
    seen = [set() for _ in range(5)]
    for rows in examples.values():
        turns = {turn for e in rows for turn in (e.turn, e.context) if turn is not None}
        keys = [
            {t.meeting for t in turns}, {t.speaker for t in turns}, {t.text for t in turns},
            {e.prompt for e in rows}, {t.clip for t in turns},
        ]
        for previous, current in zip(seen, keys, strict=True):
            if previous & current:
                raise ValueError("Cross-split meeting, speaker, utterance, prompt or clip leakage")
            previous.update(current)


def acoustic_features(samples, rate, example):
    """Measure observed PCM; preserve the clip clock and probe contiguous trailing quiet."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if not samples.size or rate <= 0 or not np.isfinite(samples).all():
        raise ValueError(f"Invalid PCM for {example.turn.clip}")
    frame_samples = max(1, round(rate * FRAME_MS / 1000))
    rms_db = float(10 * np.log10(max(1e-10, np.mean(samples ** 2))))
    frames = samples[:len(samples) // frame_samples * frame_samples].reshape(-1, frame_samples)
    energy = 10 * np.log10(np.maximum(1e-10, np.mean(frames ** 2, axis=1)))
    vad_cutoff = max(-55.0, rms_db - 18.0)
    # Include any partial last frame without padding it with synthetic silence.
    voiced_end = 0
    voiced = np.flatnonzero(energy >= vad_cutoff)
    if voiced.size:
        voiced_end = (int(voiced[-1]) + 1) * frame_samples
    tail = samples[len(frames) * frame_samples:]
    if tail.size and 10 * np.log10(max(1e-10, np.mean(tail ** 2))) >= vad_cutoff:
        voiced_end = len(samples)
    silence_ms = (len(samples) - voiced_end) * 1000 / rate
    eou_prob = min(1.0, silence_ms / EOU_WINDOW_MS)
    pitch = []
    # 40 ms autocorrelation, one estimate every 80 ms.
    lo, hi = max(1, rate // 400), rate // 70
    for start in range(0, len(samples) - 2 * frame_samples + 1, 4 * frame_samples):
        frame = samples[start:start + 2 * frame_samples]
        if np.mean(frame ** 2) < 10 ** (vad_cutoff / 10) or hi <= lo:
            continue
        frame = (frame - frame.mean()) * np.hanning(len(frame))
        ac = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
        peaks = np.flatnonzero((ac[lo:hi] > ac[lo - 1:hi - 1]) & (ac[lo:hi] >= ac[lo + 1:hi + 1])) + lo
        peaks = peaks[ac[peaks] >= 0.45 * ac[0]]
        if peaks.size and ac[0] > 0:
            pitch.append((start / rate, np.log2(rate / peaks[0])))
    slope = float(np.polyfit(*zip(*pitch, strict=True), 1)[0]) if len(pitch) >= 2 else 0.0
    return [
        example.pause_ms, eou_prob,
        len(example.turn.text.split()) / (len(samples) / rate),
        float(np.clip(slope, -4, 4)), rms_db, silence_ms, example.overlap_ms,
    ]


def ami_rows(config, split, clips=None):
    from datasets import Audio, load_dataset

    if clips is None:
        columns = ["audio_id", "meeting_id", "speaker_id", "text", "begin_time", "end_time"]
        return load_dataset(
            DATASET, config, split=split, revision=REVISION, streaming=True, columns=columns,
        )
    rows = load_dataset(
        DATASET, config, split=split, revision=REVISION, streaming=True,
        columns=["audio_id", "audio"], filters=[("audio_id", "in", list(clips))],
    )
    return rows.cast_column("audio", Audio(decode=False))


def load_corpus(limit, seed):
    failures = {}
    for config in SOURCES:
        try:
            turns = {split: [read_turn(row) for row in ami_rows(config, official)]
                     for split, official in SPLITS.items()}
            examples, audit = partition(turns, limit, seed)
            for split, rows in examples.items():
                counts = Counter(e.label for e in rows)
                if len(counts) != len(LABELS):
                    raise ValueError(f"{split} missing classes: {counts}")
            if clopper_pearson_upper(0, sum(e.label != 3 for e in examples["calib"])) > min(ALPHAS):
                raise ValueError("Too few calibration negatives")
            acoustics = {split: collect_audio(config, SPLITS[split], rows)
                         for split, rows in examples.items()}
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            failures[config] = f"{type(exc).__name__}: {exc}"
            continue
        return examples, acoustics, {
            "id": DATASET, "revision": REVISION, "config": config,
            "license": "CC-BY-4.0", "fallback_order": list(SOURCES), "failed_sources": failures,
            "splits": audit, "identity_priority": ["test", "calib", "train"],
            "utterance_ownership": "normalized text hash with balanced exclusive acknowledgment types",
            "labels": "AMI weak labels from fillers, acknowledgments and observed floor continuation",
            "observation_boundary": "Current annotated utterance end and prior completed transcript",
            "acoustic_source": "AMI PCM and meeting timestamps",
            "eou_source": "TinyASR-inspired contiguous trailing-silence proxy; no TinyASR model",
            "label_rules": ["same-speaker filler onset", "acknowledgment with incumbent continuation",
                            "substantive low-overlap turn", "overlap with incoming speaker continuation"],
        }
    raise RuntimeError(f"No timed AMI configuration passed preflight: {failures}")


def collect_audio(config, official_split, examples):
    import soundfile as sf

    pending = {e.turn.clip: e for e in examples}
    features = {}
    for row in ami_rows(config, official_split, clips=pending):
        clip = row["audio_id"]
        if clip in pending:
            audio = row["audio"]
            source = io.BytesIO(audio["bytes"]) if audio["bytes"] is not None else audio["path"]
            pcm, rate = sf.read(source)
            features[clip] = acoustic_features(pcm, rate, pending.pop(clip))
            if not pending:
                break
    if pending:
        raise ValueError(f"Missing audio for {len(pending)} selected clips")
    return [features[e.turn.clip] for e in examples]


@torch.inference_mode()
def embed(model, tokenizer, examples, acoustic, batch_size):
    batches = []
    for offset in range(0, len(examples), batch_size):
        rows = examples[offset:offset + batch_size]
        encoded = tokenizer(
            [e.prompt for e in rows], return_tensors="pt", padding=True,
            truncation=True, max_length=MAX_TOKENS,
        ).to("cuda")
        hidden = model.base_model(**encoded, use_cache=False).last_hidden_state
        indices = torch.arange(len(rows), device=hidden.device)
        last = encoded.attention_mask.sum(dim=1) - 1
        pooled = hidden[indices, last]
        logits = model.get_output_embeddings()(pooled).float()
        log_prob = logits.log_softmax(dim=-1)
        entropy = -(log_prob.exp() * log_prob).sum(dim=-1, keepdim=True)
        measured = torch.tensor(acoustic[offset:offset + len(rows)], dtype=torch.float32)
        batches.append(torch.cat((pooled.float().cpu(), measured, entropy.cpu()), dim=1))
    return torch.cat(batches), torch.tensor([e.label for e in examples])


def real_features(args, cache):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Real mode requires a CUDA Colab runtime")
    config = AutoConfig.from_pretrained(args.model_id, trust_remote_code=False)
    if config.model_type not in {"qwen2", "qwen3"}:
        raise ValueError(f"Expected a supported text Qwen backbone, got {config.model_type}")
    revision = getattr(config, "_commit_hash", None)
    identity = {"schema": SCHEMA, "model": args.model_id, "commit": revision,
                "limit": args.limit, "seed": args.seed, "embed_batch": args.embed_batch,
                "gpu": torch.cuda.get_device_name()}
    data = {}
    dataset = None
    if cache.exists():
        state = torch.load(cache, weights_only=True)
        if state["identity"] == identity:
            data, dataset = state["data"], state["dataset"]
            if data.keys() == SPLITS.keys():
                return data, dataset, revision

    examples, acoustic, current_dataset = load_corpus(args.limit, args.seed)
    if current_dataset != dataset:
        data = {}
    dataset = current_dataset
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=revision, trust_remote_code=False)
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, config=config, revision=revision, trust_remote_code=False,
        torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
    ).eval().requires_grad_(False)
    for split in SPLITS:
        if split not in data:
            data[split] = embed(model, tokenizer, examples[split], acoustic[split], args.embed_batch)
            save_checkpoint(cache, {"identity": identity, "data": data, "dataset": dataset})
    return data, dataset, revision


def dry_features(seed):
    rng = torch.Generator().manual_seed(seed)
    data = {}
    for split, size in zip(SPLITS, (256, 512, 128), strict=True):
        y = torch.arange(size) % len(LABELS)
        x = torch.randn(size, 24 + len(FEATURES), generator=rng)
        x[torch.arange(size), y] += 3
        data[split] = (x, y)
    return data, {"id": "deterministic_synthetic_fixture", "synthetic": True}, None


def save_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def build_head(dim):
    return nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, len(LABELS)))


class Trainer:
    """CPU FP32 head; batches depend only on seed and absolute optimizer step."""

    def __init__(self, x, y, seed, identity):
        self.x, self.y, self.seed, self.identity = x, y, seed, identity
        torch.manual_seed(seed)
        self.model = build_head(x.shape[1])
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3, foreach=False)
        self.step = 0

    def save(self, path):
        save_checkpoint(path, {
            "identity": self.identity, "step": self.step, "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        })

    def load(self, path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["identity"] != self.identity:
            raise ValueError(f"Checkpoint does not match this run: {path}")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = state["step"]

    def run_to(self, step, checkpoint=None):
        self.model.train()
        while self.step < step:
            rng = np.random.default_rng([self.seed, self.step])
            batch = rng.choice(len(self.y), size=min(64, len(self.y)), replace=False)
            loss = nn.functional.cross_entropy(self.model(self.x[batch]), self.y[batch])
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self.step += 1
            if checkpoint is not None and (self.step % 25 == 0 or self.step == step):
                self.save(checkpoint)


def resume_smoke(x, y, seed, path):
    first = Trainer(x, y, seed, "smoke")
    first.run_to(20, path)
    resumed = Trainer(x, y, seed, "smoke")
    resumed.load(path)
    reload_exact = resumed.step == 20 and all(
        torch.equal(left, right) for left, right in zip(
            first.model.parameters(), resumed.model.parameters(), strict=True,
        )
    )
    resumed.run_to(30)
    reference = Trainer(x, y, seed, "smoke")
    reference.run_to(30)
    diff = max(float((left - right).abs().max().detach()) for left, right in zip(
        resumed.model.parameters(), reference.model.parameters(), strict=True,
    ))
    return {"pass": reload_exact and resumed.step == 30 and diff == 0.0,
            "reload_exact": reload_exact, "final_step": resumed.step, "max_abs_diff": diff}


def clopper_pearson_upper(k, n, delta=DELTA):
    """One-sided exact binomial inversion in log space."""
    if not 0 <= k <= n or not 0 < delta < 1:
        raise ValueError("Invalid binomial counts or confidence level")
    if k == n:
        return 1.0
    if k == 0:
        return -math.expm1(math.log(delta) / n)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
             for i in range(k + 1)]
    target = math.log(delta)
    low, high = 0.0, 1.0
    for _ in range(53):
        p = (low + high) / 2
        log_p, log_q = math.log(p), math.log1p(-p)
        weights = [term + i * log_p + (n - i) * log_q for i, term in enumerate(terms)]
        largest = max(weights)
        cdf = largest + math.log(math.fsum(math.exp(w - largest) for w in weights))
        if cdf >= target:
            low = p
        else:
            high = p
    return high


def calibrate(scores, labels):
    """Choose ranks from n and alpha alone. Strict '>' handles ties conservatively."""
    negatives = np.sort(scores[labels != 3])[::-1]
    n = len(negatives)
    results = {}
    for alpha in ALPHAS:
        low, high = -1, n
        while high - low > 1:
            rank = (low + high) // 2
            if clopper_pearson_upper(rank, n) <= alpha:
                low = rank
            else:
                high = rank
        threshold = float(negatives[low]) if low >= 0 else None
        results[str(alpha)] = {
            "alpha": alpha, "delta": DELTA, "threshold": threshold, "negative_count": n,
            "rank_exceedance_budget": low if low >= 0 else None,
            "calib_false_interruptions": int((negatives > threshold).sum()) if low >= 0 else 0,
            "cp_upper": clopper_pearson_upper(low, n) if low >= 0 else None,
            "status": "calibrated" if low >= 0 else "insufficient_negatives",
        }
    return results


def evaluate(logits, labels, thresholds):
    y = labels.numpy()
    scores = logits.softmax(dim=1)[:, 3].numpy()
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    np.add.at(matrix, (y, logits.argmax(dim=1).numpy()), 1)
    true = matrix.sum(axis=1)
    if not np.all(true):
        raise ValueError("Held-out evaluation requires all four classes")
    tp = matrix.diagonal()
    neg = np.sort(scores[y != 3])
    pos = scores[y == 3]
    wins = (np.searchsorted(neg, pos, side="left") + np.searchsorted(neg, pos, side="right")) / 2
    policies = {}
    for alpha, entry in thresholds.items():
        threshold = entry["threshold"]
        fp = int(np.sum(neg > threshold)) if threshold is not None else 0
        policies[alpha] = {
            "false_interruptions": fp, "non_interruptions": len(neg),
            "false_interruption_rate": fp / len(neg),
            "interruption_recall": float(np.mean(pos > threshold)) if threshold is not None else 0.0,
        }
    return {
        "per_class_accuracy": dict(zip(LABELS, (tp / true).tolist(), strict=True)),
        "macro_f1": float(np.mean(2 * tp / (true + matrix.sum(axis=0)))),
        "confusion_matrix": matrix.tolist(),
        "interruption_auroc": float(wins.sum() / (len(pos) * len(neg))),
        "heldout_policies": policies,
    }


@torch.inference_mode()
def measure_latency(model, vector, mean, std):
    def predict():
        return model((vector - mean) / std).softmax(dim=-1)

    for _ in range(25):
        predict()
    samples = []
    for _ in range(250):
        start = time.perf_counter_ns()
        predict()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {"median": float(np.median(samples)), "p95": float(np.percentile(samples, 95)),
            "device": "cpu", "threads": torch.get_num_threads(), "includes": "normalization, head and softmax on precomputed input"}


def export(out_dir, out_tar, model, mean, std, manifest, receipt):
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {name: tensor.detach().cpu().float().contiguous()
               for name, tensor in model.state_dict().items()}
    tensors.update(feat_mean=mean.contiguous(), feat_std=std.contiguous())
    weights = out_dir / WEIGHTS
    save_file(tensors, str(weights))
    weights_hash = digest(weights.read_bytes())
    manifest.update(
        weights_file=WEIGHTS, weights_sha256=weights_hash,
        tensor_schema={name: {"shape": list(t.shape), "dtype": "float32"} for name, t in tensors.items()},
    )
    receipt["weights_sha256"] = weights_hash
    for name, document in (("threshold_manifest.json", manifest), ("receipt.json", receipt)):
        (out_dir / name).write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n")
    sums = {name: digest((out_dir / name).read_bytes()) for name in ARTIFACTS[:-1]}
    (out_dir / "SHA256SUMS").write_text("".join(f"{sha}  {name}\n" for name, sha in sums.items()))
    if out_tar:
        out_tar.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_tar.with_suffix(".tmp")
        with tarfile.open(tmp, "w:gz") as archive:
            for name in ARTIFACTS:
                archive.add(out_dir / name, arcname=name)
        with tarfile.open(tmp, "r:gz") as archive:
            for name, expected in sums.items():
                with archive.extractfile(name) as member:
                    if digest(member.read()) != expected:
                        raise RuntimeError(f"Archive SHA-256 mismatch: {name}")
            with archive.extractfile("SHA256SUMS") as member:
                if member.read() != (out_dir / "SHA256SUMS").read_bytes():
                    raise RuntimeError("Archive SHA256SUMS mismatch")
        os.replace(tmp, out_tar)
    for name, expected in sums.items():
        if digest((out_dir / name).read_bytes()) != expected:
            raise RuntimeError(f"SHA-256 mismatch: {name}")


def run(args):
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    work = args.checkpoint_dir or args.out_dir / "checkpoints"
    work.mkdir(parents=True, exist_ok=True)
    if "gemma" in args.model_id.casefold():
        raise ValueError("Expected a Qwen model ID")
    if args.mode == "real":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        data, dataset, commit = real_features(args, work / "features.pt")
    else:
        data, dataset, commit = dry_features(args.seed)
    x, y = data["train"]
    if not all(torch.isfinite(features).all() for features, _ in data.values()):
        raise ValueError("Non-finite model input")
    mean = x.mean(dim=0)
    std = x.std(dim=0, unbiased=False).clamp_min(1e-6)
    train_x = (x - mean) / std
    smoke = resume_smoke(train_x, y, args.seed, work / "resume_smoke.pt")
    if not smoke["pass"]:
        raise RuntimeError(f"20/10 resume smoke failed: {smoke}")
    identity = digest(json.dumps(
        [SCHEMA, args.mode, args.model_id, commit, args.seed, dataset,
         digest(x.numpy().tobytes()), digest(y.numpy().tobytes())], sort_keys=True,
    ).encode())
    trainer = Trainer(train_x, y, args.seed, identity)
    checkpoint = work / "head.pt"
    if checkpoint.exists():
        trainer.load(checkpoint)
        if trainer.step > args.steps:
            raise ValueError("Requested steps precede the checkpoint")
    trainer.run_to(args.steps, checkpoint)
    model = trainer.model.eval()
    with torch.inference_mode():
        calib_x, calib_y = data["calib"]
        scores = model((calib_x - mean) / std).softmax(dim=1)[:, 3].numpy()
        thresholds = calibrate(scores, calib_y.numpy())
        if any(entry["threshold"] is None for entry in thresholds.values()):
            raise RuntimeError("Calibration did not meet all false-interruption targets")
        test_x, test_y = data["test"]
        metrics = evaluate(model((test_x - mean) / std), test_y, thresholds)
    receipt = {
        "schema": SCHEMA, "task": TASK, "mode": args.mode, "model_id": args.model_id,
        "model_commit": commit, "gpu": torch.cuda.get_device_name() if args.mode == "real" else None,
        "dataset": dataset, "feat_dim": x.shape[1], "seed": args.seed,
        "split_counts": {split: len(labels) for split, (_, labels) in data.items()},
        "resume_smoke_20_10": smoke, "train_steps": trainer.step,
        "probe_params": sum(p.numel() for p in model.parameters()),
        "per_alpha": thresholds,
        "predictor_latency_ms_per_step": measure_latency(model, test_x[:1], mean, std),
        "metrics": dict(metrics, wall_s=time.monotonic() - started),
        "verdict": "dry_smoke_pass" if args.mode == "dry" else "pilot_artifacts_ready",
    }
    manifest = {
        "schema": SCHEMA, "model_id": args.model_id, "model_commit": commit, "mode": args.mode,
        "class_order": list(LABELS), "acoustic_feature_order": list(FEATURES),
        "input_layout": "final token hidden state followed by acoustic_feature_order",
        "tokenizer": {"max_tokens": MAX_TOKENS, "truncation_side": "left"},
        "prompt_format": "[optional completed Other: or Speaker: line]Speaker: <normalized text>",
        "entropy": "Qwen full-vocabulary next-token entropy in nats at the final prompt token",
        "head": "Linear(64), GELU, Linear(4), softmax",
        "timing": {"vad_frame_ms": FRAME_MS, "eou_window_ms": EOU_WINDOW_MS,
                   "eou_proxy": "min(1, contiguous trailing silence ms / eou_window_ms)"},
        "normalization": "(input - feat_mean) / feat_std",
        "policy": "interrupt if P(interruption) > threshold; null disables interruption",
        "calibration_scope": "Exact one-sided rank bounds under IID negatives per alpha. "
                             "Meeting events can be correlated; bounds are pilot estimates.",
        "per_alpha": thresholds,
    }
    out_tar = args.out_tar
    if out_tar is None and args.mode == "real":
        out_tar = Path("/content/w2_voice_turn.tar.gz")
    export(args.out_dir, out_tar, model, mean, std, manifest, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry", "real"), required=True)
    parser.add_argument("--model-id", default=MODEL)
    parser.add_argument("--out-dir", type=Path, default=Path("voice_turn_output"))
    parser.add_argument("--out-tar", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--limit", type=int, default=6000, help="Maximum examples per split")
    parser.add_argument("--embed-batch", type=int, default=16)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 40 if args.mode == "dry" else 600
    if min(args.limit, args.embed_batch, args.steps) < 1 or args.seed < 0:
        parser.error("limit, embed-batch and steps must be positive; seed must be nonnegative")
    print(json.dumps(run(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
