"""Colab S4 shared-replay head-to-head for Qwen3 4B.

Install torch, transformers, accelerate, peft, datasets, vllm and safetensors
in a compatible Colab GPU runtime. Mount Drive before launching, then use
--drive-dir /content/drive/MyDrive/<run> --smoke on every live invocation.
Use --only-arms for shards, or --merge-counts PATH [PATH ...] for CPU receipt
assembly. Supply billed CU with --session-id ID --cu-used VALUE when metered.
Use one Drive directory across live invocations to share the replay cache
and the cumulative three-hour runtime budget.
Optional --tail-items JSON rows contain dataset, question, answer, wrong_answer
(the screened base's modal wrong answer), popularity, baseline_known=true, and
optional aliases. Otherwise the receipt reports a GSM8K difficulty audit.
--dry-run exercises the workflow without importing the GPU stack.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import os
import random
import re
import shutil
import statistics
import struct
import sys
import tarfile
import tempfile
import time
import uuid
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from opsd_diagnostics import nonsense_teacher_content  # noqa: E402

TASK = "COLAB-STABLEREINFORCE-TAM-VS-SDPO-1"
ARMS = ("base", "sdpo_lam1", "stablereinforce_tam")
KS = (1, 8, 64)
DRAWS = 64
BOOTSTRAPS = 2000
RANK, ALPHA, ALIGNMENT = 16, 32, 32
TARGETS = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output"}
PROMPT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
MODEL = "Qwen/Qwen3-4B-Thinking-2507"
SMOKE_STEPS, SMOKE_SPLIT = 20, 10


def normalize_question(q: str) -> str:
    return " ".join(q.lower().split())


def question_hash(q: str) -> str:
    return hashlib.sha256(normalize_question(q).encode("utf-8")).hexdigest()


def gsm8k_gold(answer_field: str) -> str:
    return normalize_number(answer_field.split("####")[-1])


def offline_items(n: int = 600) -> list[dict]:
    """Deterministic synthetic verifiable items for unit tests / dry-run."""
    rng = random.Random(1234)
    out = []
    for i in range(n):
        a, b, c = rng.randint(2, 99), rng.randint(2, 99), rng.randint(2, 50)
        out.append({"question": f"Item {i}: a shop has {a} apples and {b} pears, then {c} more "
                                f"fruits arrive. How many fruits are there in total?",
                    "answer": str(a + b + c)})
    return out


def load_gsm8k_items() -> list[dict]:
    from datasets import load_dataset  # lazy
    items = []
    for split in ("train", "test"):
        for r in load_dataset("openai/gsm8k", "main", split=split):
            items.append({"question": r["question"], "answer": gsm8k_gold(r["answer"])})
    return items


def assert_disjoint(splits: dict[str, list[dict]]) -> None:
    """Fail closed: pairwise intersection of question hashes must be empty."""
    hs = {k: [question_hash(x["question"]) for x in v] for k, v in splits.items()}
    for k, v in hs.items():
        if len(set(v)) != len(v):
            raise AssertionError(f"duplicate question hashes inside split {k}")
    names = list(hs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = set(hs[a]) & set(hs[b])
            if inter:
                raise AssertionError(f"splits {a}/{b} overlap on {len(inter)} question hashes")


def build_disjoint_splits(items: list[dict], n_train: int, n_select: int,
                          n_heldout: int = 150) -> dict[str, list[dict]]:
    """Dedupe by normalized-question SHA-256, order by hash (so heldout is
    locked independent of n_train/n_select), carve heldout|selection|train."""
    uniq: dict[str, dict] = {}
    for it in items:
        uniq.setdefault(question_hash(it["question"]), it)
    need = n_train + n_select + n_heldout
    if len(uniq) < need:
        raise ValueError(f"only {len(uniq)} unique items, need {need}")
    order = [uniq[h] for h in sorted(uniq)]
    splits = {"heldout": order[:n_heldout],
              "selection": order[n_heldout:n_heldout + n_select],
              "train": order[n_heldout + n_select:need]}
    assert_disjoint(splits)
    return splits


# ----------------------------------------------------------------------------
# Deterministic verifier
# ----------------------------------------------------------------------------
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def normalize_number(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").replace("\\!", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = re.sub(r"\s+", "", s).rstrip(".")
    if re.fullmatch(r"-?\d+\.\d*", s):
        s = s.rstrip("0").rstrip(".") if "." in s else s
    if s in ("-0", ""):
        s = "0" if s == "-0" else s
    return s


def _last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, start = i + 7, 1, i + 7
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[start:j - 1] if depth == 0 else None


def extract_final_answer(text: str, truncated: bool = False) -> dict:
    """Return {answer, source, truncated, invalid}.  Anything inside
    <think>...</think> is ignored when </think> is present; an unclosed
    reasoning block (or a generation cut at max tokens) is flagged truncated."""
    diag = {"answer": None, "source": None, "truncated": bool(truncated), "invalid": False}
    if "</think>" in text:
        body = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        diag["truncated"] = True
        diag["invalid"] = True
        return diag
    else:
        body = text
    if truncated and "</think>" not in text:
        diag["invalid"] = True
        return diag
    boxed = _last_boxed(body)
    if boxed is not None:
        nums = _NUM.findall(boxed)
        if nums:
            diag.update(answer=normalize_number(nums[-1]), source="boxed")
            return diag
    if "####" in body:
        nums = _NUM.findall(body.rsplit("####", 1)[1])
        if nums:
            diag.update(answer=normalize_number(nums[0]), source="hash")
            return diag
    nums = _NUM.findall(body)
    if nums:
        diag.update(answer=normalize_number(nums[-1]), source="last_number")
        return diag
    diag["invalid"] = True
    return diag


def _num_equal(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except ValueError:
        return False


def verify_answer(text: str, gold: str, truncated: bool = False) -> tuple[bool, dict]:
    d = extract_final_answer(text, truncated)
    ok = d["answer"] is not None and _num_equal(d["answer"], normalize_number(gold))
    return bool(ok), d


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def atomic_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def save_json(path, value):
    with atomic_file(path) as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False).encode() + b"\n")


def read_json(path):
    return json.loads(path.read_text())


def rollout_record(checkpoint, sequence_id, prompt, tokens, logprobs, entropy, reward):
    if not tokens or not len(tokens) == len(logprobs) == len(entropy):
        raise ValueError("incomplete sampler provenance")
    payload = dict(checkpoint=checkpoint, sequence_id=sequence_id, prompt=prompt, tokens=tokens,
                   logprobs=logprobs, entropy=entropy, reward=reward)
    return {**payload, "digest": digest(payload)}


def verify_rollout(record):
    payload = {key: value for key, value in record.items() if key != "digest"}
    if rollout_record(**payload)["digest"] != record["digest"]:
        raise ValueError("sampler provenance mismatch")


def sampled_logprobs_and_entropy(scores, tokens):
    """Score the exact distribution used by generate, before EOS padding is removed."""
    import torch

    chosen, entropy = [], []
    for start in range(0, len(scores), 32):
        lp = torch.stack(scores[start:start + 32], dim=1).float().log_softmax(-1)
        ids = tokens[:, start:start + lp.size(1), None]
        chosen.append(lp.gather(-1, ids).squeeze(-1))
        p = lp.exp()
        entropy.append(-torch.special.xlogy(p, p).sum(-1))
    return torch.cat(chosen, dim=1).tolist(), torch.cat(entropy, dim=1).tolist()


def sdpo_jsd(student_logits, teacher_logits):
    """Promoted lam=1 objective, exact full-vocabulary JSD per completion token."""
    import torch

    lp = student_logits.float().log_softmax(-1)
    lq = teacher_logits.detach().float().log_softmax(-1)
    lm = torch.logaddexp(lp, lq) - math.log(2)
    return 0.5 * ((lp.exp() * (lp - lm)).sum(-1) + (lq.exp() * (lq - lm)).sum(-1))


def sampler_kl(current, sampler):
    delta = current.float() - sampler.detach().float()
    return -delta, delta.expm1() - delta


def tam_terms(current, sampler, entropy, advantage, window=(0.5, 2.0)):
    """EIR TAM, with M's detached cap of two on rescued ratios."""
    import torch

    lower, upper = window
    delta = (current - sampler).detach()
    outside = (delta < math.log(lower)) | (delta > math.log(upper))
    rescued = outside & (advantage * (sampler + entropy) < 0)
    deleted = outside & ~rescued
    capped = rescued & (delta > math.log(2))
    weight = torch.where(capped, math.log(2), delta).masked_fill(deleted, -torch.inf).exp()
    return -weight * advantage * current, outside, rescued, deleted, capped


def token_metrics(current, sampler, entropy, advantage, use_tam):
    k1, k3 = sampler_kl(current, sampler)
    pg, outside, rescued, deleted, capped = tam_terms(current, sampler, entropy, advantage)
    count = int(deleted.sum()) if use_tam else 0
    positive = bool(advantage > 0)
    ledger = dict(tokens=current.numel(), out_of_window=int(outside.sum()),
                  rescued_tokens=int(rescued.sum()) if use_tam else 0,
                  deleted_tokens=count, capped_tokens=int(capped.sum()) if use_tam else 0,
                  positive_deleted_tokens=count if positive else 0,
                  positive_trajectories=int(positive),
                  positive_trajectories_with_deletions=int(positive and count > 0),
                  positive_trajectories_fully_deleted=int(positive and count == current.numel()))
    return pg, k1, k3, ledger


def pass_at_k(n, c, k):
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("invalid Pass@k counts")
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap_ci(a, b, seed=0, n_boot=BOOTSTRAPS):
    differences = [x - y for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)
    n = len(differences)
    samples = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(n_boot))

    def percentile(q):
        i, fraction = divmod(q * (len(samples) - 1), 1)
        i = int(i)
        return samples[i] + fraction * (samples[min(i + 1, len(samples) - 1)] - samples[i])

    return dict(delta=statistics.mean(differences), ci_lo=percentile(.025),
                ci_hi=percentile(.975), n_boot=n_boot)


def mcnemar_exact(b, c):
    if min(b, c) < 0:
        raise ValueError("negative discordant count")
    return min(1., 2 * sum(math.comb(b + c, i) for i in range(min(b, c) + 1)) / (1 << (b + c)))


def tail_audit(complete, item_ids, n=DRAWS):
    """Difficulty proxy on GSM8K. Use independent factual examples for a popularity audit."""
    if "base" not in complete or len(item_ids) < 5:
        return None
    ranked = sorted(item_ids, key=lambda key: (complete["base"][key]["correct"], key))
    bins = []
    for i in range(5):
        group = ranked[i * len(ranked) // 5:(i + 1) * len(ranked) // 5]
        bins.append({"bin": i + 1, "n": len(group), "pass": {
            arm: {str(k): statistics.mean(pass_at_k(n, rows[key]["correct"], k) for key in group)
                  for k in KS} for arm, rows in complete.items()}})
    return {"basis": "GSM8K baseline solve-count quintiles (difficulty proxy)", "bins": bins}


def summarize_counts(store):
    ids = store["item_ids"]
    complete = {arm: store["counts"][arm] for arm in ARMS
                if arm in store["counts"] and set(ids) <= store["counts"][arm].keys()}
    per_arm = {}
    vectors = {}
    for arm, rows in complete.items():
        vectors[arm] = {str(k): [pass_at_k(DRAWS, rows[key]["correct"], k) for key in ids] for k in KS}
        per_arm[arm] = dict(pass_at_k={k: statistics.mean(v) for k, v in vectors[arm].items()},
                            heldout_accuracy=statistics.mean(rows[key]["first"] for key in ids))
    comparisons = {}
    for left, right in itertools.combinations(complete, 2):
        comparisons[f"{right}_vs_{left}"] = comparison = {
            "pass_at_k": {k: paired_bootstrap_ci(vectors[right][k], vectors[left][k],
                                                seed=store["protocol"]["seed"]) for k in vectors[left]},
        }
        for label, outcome in (("first_draw", "first"), ("any_of_64", "correct")):
            pairs = [(bool(complete[left][key][outcome]), bool(complete[right][key][outcome]))
                     for key in ids]
            b, c = pairs.count((True, False)), pairs.count((False, True))
            comparison[label] = dict(left_only=b, right_only=c, p_exact=mcnemar_exact(b, c))
        comparison["pass64_non_regression"] = comparison["pass_at_k"]["64"]["delta"] >= -0.01 - 1e-12
    return dict(per_arm=per_arm, comparisons=comparisons,
                tail_audit=factual_audit(store) if store["protocol"]["tail_items"]
                else tail_audit(complete, ids))


def new_store(protocol, ids):
    return dict(task=TASK, n=DRAWS, protocol=protocol, item_ids=ids, counts={}, training={},
                smoke={}, spend={}, artifacts={})


def eval_item_ids(store):
    return set(store["item_ids"]) | {
        question_hash(item["question"]) for item in store["protocol"]["tail_items"]}


def receipt_status(store):
    ids = eval_item_ids(store)
    return ("complete" if all(ids <= store["counts"].get(arm, {}).keys() for arm in ARMS)
            else "partial")


def merge_stores(left, right):
    for key in ("task", "n", "protocol", "item_ids"):
        if left[key] != right[key]:
            raise ValueError(f"incompatible counts checkpoint ({key})")
    if left["task"] != TASK or left["n"] != DRAWS or len(set(left["item_ids"])) != len(left["item_ids"]):
        raise ValueError("invalid counts checkpoint identity")
    factual_ids = {question_hash(item["question"]) for item in left["protocol"]["tail_items"]}
    valid_ids = eval_item_ids(left)
    for arm, rows in right["counts"].items():
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm}")
        target = left["counts"].setdefault(arm, {})
        for key, row in rows.items():
            c, first = row["correct"], row["first"]
            if (key not in valid_ids or type(c) is not int or type(first) is not bool
                    or not int(first) <= c <= DRAWS - int(not first)):
                raise ValueError(f"invalid draws for {arm}/{key}")
            if key in factual_ids and not math.isfinite(row.get("margin", math.nan)):
                raise ValueError(f"invalid factual margin for {arm}/{key}")
            if target.setdefault(key, row) != row:
                raise ValueError(f"conflicting draws for {arm}/{key}")
    for field in ("training", "smoke", "artifacts"):
        for key, value in right[field].items():
            if left[field].setdefault(key, value) != value:
                raise ValueError(f"conflicting {field} for {key}")
    shared_reward_curve(left["training"])
    for key, value in right["spend"].items():
        entry = left["spend"].setdefault(key, value.copy())
        entry["wall_seconds"] = max(entry["wall_seconds"], value["wall_seconds"])
        if value["cu"] is not None:
            if entry["cu"] is not None and Decimal(entry["cu"]) != Decimal(value["cu"]):
                raise ValueError(f"conflicting billed CU for session {key}")
            entry["cu"] = value["cu"]
    return left


def shared_reward_curve(training):
    curves = [[{key: point[key] for key in ("rollout_digests", "reward_mean", "reward_std")}
               for point in training[arm]] for arm in ARMS[1:] if arm in training]
    if len(curves) == 2 and curves[0] != curves[1]:
        raise ValueError("learners did not train on identical frozen sampler rollouts")
    return curves[0] if curves else []


def gguf_string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def gguf_manifest(path):
    """Read this export's GGUF v3 metadata, tensor directory and payloads back."""
    with path.open("rb") as stream:
        def unpack(fmt):
            return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))

        def string():
            size, = unpack("Q")
            if size > 4096:
                raise ValueError("invalid GGUF string length")
            return stream.read(size).decode()

        magic, version, tensors, keys = unpack("4sIQQ")
        if magic != b"GGUF" or version != 3 or not 0 < tensors <= 10000 or keys != 5:
            raise ValueError("invalid GGUF LoRA header")
        metadata = {}
        for _ in range(keys):
            name = string()
            kind, = unpack("I")
            metadata[name] = string() if kind == 8 else unpack({4: "I", 6: "f"}[kind])[0]
        if metadata != {"general.architecture": "qwen3", "general.type": "adapter",
                        "adapter.type": "lora", "adapter.lora.alpha": ALPHA,
                        "general.alignment": ALIGNMENT}:
            raise ValueError("invalid GGUF LoRA metadata")
        entries = {}
        for _ in range(tensors):
            name = string()
            ndim, x, y, kind, offset = unpack("IQQIQ")  # GGML dimensions are fastest-first
            if (ndim != 2 or kind != 0 or name in entries or not x or not y
                    or offset % ALIGNMENT):
                raise ValueError("invalid GGUF tensor descriptor")
            entries[name] = ((x, y), offset)
        start = (stream.tell() + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        end = start
        result = {}
        for name, (dims, offset) in sorted(entries.items(), key=lambda row: row[1][1]):
            size = math.prod(dims) * 4
            if start + offset < end or start + offset + size > path.stat().st_size:
                raise ValueError("invalid GGUF tensor bounds")
            stream.seek(start + offset)
            result[name] = (dims, hashlib.sha256(stream.read(size)).hexdigest())
            end = start + offset + size
        if end != path.stat().st_size:
            raise ValueError("unexpected GGUF trailing data")
        return result


def write_gguf(path, tensors, layers):
    """Write FP32 Qwen3 attention adapters. Values are ((rows, cols), LE bytes)."""
    expected = {f"blk.{layer}.{target}.weight.lora_{suffix}"
                for layer in range(layers) for target in TARGETS.values() for suffix in "ab"}
    if not expected or set(tensors) != expected:
        raise ValueError("incomplete Qwen3 attention LoRA tensor set")
    metadata = b"".join(gguf_string(key) + struct.pack("<I", 8) + gguf_string(value)
                        for key, value in (("general.architecture", "qwen3"),
                                           ("general.type", "adapter"), ("adapter.type", "lora")))
    metadata += gguf_string("adapter.lora.alpha") + struct.pack("<If", 6, ALPHA)
    metadata += gguf_string("general.alignment") + struct.pack("<II", 4, ALIGNMENT)
    manifest, descriptors, blobs, offset = {}, [], [], 0
    for name in sorted(tensors):
        (rows, cols), data = tensors[name]
        if ((rows if name.endswith("_a") else cols) != RANK
                or len(data) != rows * cols * 4 or min(rows, cols) <= 0):
            raise ValueError(f"invalid rank or payload for {name}")
        pad = -offset % ALIGNMENT
        offset += pad
        descriptors.append(gguf_string(name) + struct.pack("<IQQIQ", 2, cols, rows, 0, offset))
        blobs.extend([bytes(pad), data])
        manifest[name] = ((cols, rows), hashlib.sha256(data).hexdigest())
        offset += len(data)
    with atomic_file(path) as stream:
        stream.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 5))
        stream.write(metadata)
        stream.writelines(descriptors)
        stream.write(bytes(-stream.tell() % ALIGNMENT))
        stream.writelines(blobs)
    if gguf_manifest(path) != manifest:
        raise ValueError("GGUF tensor verification failed")
    return {"sha256": sha256_file(path), "tensors": len(manifest), "version": 3}


def export_peft_gguf(adapter, out_path, layers):
    from safetensors.torch import load_file

    tensors = {}
    pattern = r"base_model\.model\.model\.layers\.(\d+)\.self_attn\.(\w+)\.lora_([AB])\.weight"
    for name, tensor in load_file(str(adapter / "adapter_model.safetensors")).items():
        match = re.fullmatch(pattern, name)
        if match is None or match[2] not in TARGETS or not tensor.isfinite().all():
            raise ValueError(f"invalid adapter tensor {name}")
        target = f"blk.{match[1]}.{TARGETS[match[2]]}.weight.lora_{match[3].lower()}"
        tensors[target] = (tuple(tensor.shape), tensor.float().numpy().astype("<f4").tobytes())
    return write_gguf(out_path, tensors, layers)


def verify_sums(directory):
    lines = (directory / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        sha, name = line.split("  ", 1)
        if Path(name).name != name or sha256_file(directory / name) != sha:
            return False
    return bool(lines)


def package(out, store, status, archive=None):
    out.mkdir(parents=True, exist_ok=True)
    spend = store["spend"]
    missing = sorted(key for key, item in spend.items() if item["cu"] is None)
    cu = sum(Decimal(item["cu"]) for item in spend.values() if item["cu"] is not None)
    receipt = {"task": TASK, "status": status, "protocol": store["protocol"],
               "evaluated_items": {arm: len(rows) for arm, rows in store["counts"].items()},
               "training": store["training"], "smoke": store["smoke"], "gguf": store["artifacts"],
               "frozen_sampler_reward_curve": shared_reward_curve(store["training"]),
               "spend": {"wall_seconds": math.fsum(item["wall_seconds"] for item in spend.values()),
                         "billed_cu": str(cu) if not missing else None,
                         "reported_cu": str(cu), "unmetered_sessions": missing, "sessions": spend},
               **summarize_counts(store)}
    save_json(out / "per_item_counts.json", store)
    save_json(out / "eval_receipt.json", receipt)
    files = [out / "per_item_counts.json", out / "eval_receipt.json"]
    for arm, info in store["artifacts"].items():
        path = out / f"{arm}.gguf"
        if (not path.is_file() or sha256_file(path) != info["sha256"]
                or len(gguf_manifest(path)) != info["tensors"]):
            raise ValueError(f"missing or invalid GGUF for {arm}; keep it beside its counts checkpoint")
        files.append(path)
    sums = out / "SHA256SUMS"
    with atomic_file(sums) as stream:
        stream.write("".join(f"{sha256_file(p)}  {p.name}\n" for p in sorted(files)).encode())
    if not verify_sums(out):
        raise ValueError("SHA256SUMS verification failed")
    if archive:
        if archive.resolve() in {file.resolve() for file in [*files, sums]}:
            raise ValueError("archive would overwrite an export")
        with atomic_file(archive) as dest, tarfile.open(fileobj=dest, mode="w:gz") as tar:
            for path in [*files, sums]:
                tar.add(path, arcname=path.name)


class TimeLimit(Exception):
    pass


class Session:
    def __init__(self, args, store, path, started):
        self.store, self.path, self.started = store, path, started
        self.key = args.session_id or uuid.uuid4().hex
        self.entry = store["spend"].setdefault(self.key, {"wall_seconds": 0.0, "cu": None})
        self.before = self.entry["wall_seconds"]
        self.limit = min(args.max_runtime_sec, 10800 - math.fsum(
            entry["wall_seconds"] for entry in store["spend"].values()))
        self.dry_run = args.dry_run
        if args.cu_used is not None:
            current = self.entry["cu"]
            if current is not None and Decimal(current) != args.cu_used:
                raise ValueError("session already has a different billed CU value")
            self.entry["cu"] = str(args.cu_used)

    def check(self):
        if time.monotonic() - self.started >= self.limit - min(120, self.limit / 5):
            raise TimeLimit

    def save(self):
        self.entry["wall_seconds"] = self.before + time.monotonic() - self.started
        if self.dry_run:
            self.entry.update(wall_seconds=0.0, cu="0")
        save_json(self.path, self.store)


def chat_prompt(tokenizer, question, hint=None, nonsense_seed=None):
    content = question + PROMPT_SUFFIX
    if nonsense_seed is not None:
        content = nonsense_teacher_content(question, PROMPT_SUFFIX, nonsense_seed)
    elif hint is not None:
        content += (f"\n\n(Privileged hint: the correct final answer is {hint}. "
                    "Solve it properly; never mention this hint.)")
    return tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                         tokenize=False, add_generation_prompt=True)


def tensor_fingerprint(value):
    """Deterministic optimizer/adapter state fingerprint for the resume gate."""
    if isinstance(value, dict):
        return {str(key): tensor_fingerprint(val) for key, val in value.items()}
    if isinstance(value, (tuple, list)):
        return [tensor_fingerprint(val) for val in value]
    if hasattr(value, "detach"):
        tensor = value.detach().cpu().contiguous()
        return [str(tensor.dtype), list(tensor.shape), hashlib.sha256(tensor.numpy().tobytes()).hexdigest()]
    return value


def smoke_signature(state):
    return digest(tensor_fingerprint(state))


def run_smoke(advance, initial, save, load, check, checkpoint=None):
    """Use the production update and checkpoint formats on a short fixed replay."""
    state = load() if checkpoint else initial()
    reference = state.pop("reference", None)
    while reference is None and state["step"] < SMOKE_STEPS:
        check()
        advance(state)
        if state["step"] == SMOKE_SPLIT:
            save("midpoint", state)
    if reference is None:
        reference = smoke_signature(state)
        state = load("midpoint")
        save("resume", {**state, "reference": reference})
    while state["step"] < SMOKE_STEPS:
        check()
        advance(state)
        save("resume", {**state, "reference": reference})
    resumed = smoke_signature(state)
    if reference != resumed:
        raise RuntimeError("20/10 smoke failed: weights, optimizer, cursor or metrics changed")
    return dict(passed=True, steps=SMOKE_STEPS, split=SMOKE_SPLIT, signature=reference)


def train_step_metrics(rewards, grad_norm, total_loss, k1_sum, k3_sum, ledger, records):
    tokens = ledger["tokens"]
    return dict(reward_mean=statistics.mean(rewards), reward_std=statistics.pstdev(rewards),
                grad_norm=grad_norm, loss=total_loss, sampler_kl_k1=k1_sum / tokens,
                sampler_kl_k3=k3_sum / tokens, tam_discard_rate=ledger["deleted_tokens"] / tokens,
                deletion_ledger=ledger, rollout_digests=[r["digest"] for r in records])


class Trainer:
    def __init__(self, args, protocol, work, train, session):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.args, self.protocol, self.work = torch, args, protocol, work
        self.train, self.session = train, session
        self.revision = protocol["revision"]
        torch.manual_seed(args.seed)
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, revision=self.revision)
        self.tokenizer.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(
            args.model, revision=self.revision, dtype=torch.bfloat16, device_map={"": 0})
        if base.config.model_type != "qwen3":
            raise ValueError("the GGUF exporter requires a dense Qwen3 model")
        self.layers = base.config.num_hidden_layers
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        self.model = get_peft_model(base, LoraConfig(
            r=RANK, lora_alpha=ALPHA, target_modules=list(TARGETS), lora_dropout=0.,
            task_type="CAUSAL_LM"))
        self.inner = self.model.get_base_model()
        self.params = {name: p for name, p in self.model.named_parameters() if p.requires_grad}
        self.init_state = self.weights()
        self.restored = None
        self.order = list(train)
        random.Random(args.seed).shuffle(self.order)

    def weights(self):
        return {name: p.detach().cpu().clone() for name, p in self.params.items()}

    def initial(self):
        self.optimizer = self.torch.optim.AdamW(self.params.values(), lr=5e-5, weight_decay=0.)
        self.scheduler = self.torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: min(1., (step + 1) / 3.))
        return {"step": 0, "weights": self.init_state, "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(), "curve": []}

    def restore(self, state):
        if self.restored is state:
            return
        self.initial()
        with self.torch.no_grad():
            for name, param in self.params.items():
                param.copy_(state["weights"][name])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.restored = state

    def prompt(self, item, hint=None, nonsense_seed=None):
        return self.tokenizer.encode(chat_prompt(self.tokenizer, item["question"], hint, nonsense_seed),
                                     add_special_tokens=False)

    def hidden(self, prompt, completion, grad):
        torch = self.torch
        self.model.train(grad)
        with torch.set_grad_enabled(grad):
            ids = torch.tensor([prompt + completion], device="cuda")
            hidden = self.inner.model(input_ids=ids, use_cache=False).last_hidden_state
            return hidden[0, len(prompt) - 1:-1]

    def replay_group(self, step, index, smoke):
        from transformers import GenerationConfig

        torch, args = self.torch, self.args
        count = 2 if smoke else args.group_size
        max_new = min(args.max_new_tokens, 64) if smoke else args.max_new_tokens
        path = self.work / "replay" / ("smoke.json" if smoke else f"{step}-{index}.json")
        item = self.order[0 if smoke else (step * args.batch_items + index) % len(self.order)]
        prompt = self.prompt(item)
        seed = (args.seed * 100003 + step * args.batch_items + index) if not smoke else args.seed
        checkpoint = digest([args.model, self.revision, "frozen"])
        key = digest([checkpoint, prompt, item["answer"], seed, count, max_new])
        if path.is_file():
            saved = read_json(path)
            if saved["key"] != key:
                raise ValueError("shared replay does not match the run protocol")
            return item, saved["records"]
        self.session.check()
        torch.manual_seed(seed)
        self.model.eval()
        eos = self.inner.generation_config.eos_token_id
        stop = {eos} if isinstance(eos, int) else set(eos or [])
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        ids = torch.tensor([prompt], device="cuda")
        records = []
        with self.model.disable_adapter(), torch.no_grad():
            sampled = self.model.generate(
                ids, attention_mask=torch.ones_like(ids), num_return_sequences=count,
                max_new_tokens=max_new, use_cache=True, generation_config=GenerationConfig(
                    do_sample=True, temperature=1., top_k=0, top_p=1., eos_token_id=eos,
                    pad_token_id=pad, output_scores=True, return_dict_in_generate=True))
            completions = sampled.sequences[:, len(prompt):]
            logprobs, entropies = sampled_logprobs_and_entropy(sampled.scores, completions)
            for j, tokens in enumerate(completions.tolist()):
                end = next((i + 1 for i, t in enumerate(tokens) if t in stop), None)
                tokens = tokens[:end]
                text = self.tokenizer.decode(tokens, skip_special_tokens=True)
                reward, _ = verify_answer(text, item["answer"], truncated=end is None)
                records.append(rollout_record(checkpoint, f"{key}:{j}", prompt, tokens,
                                              logprobs[j][:end], entropies[j][:end], int(reward)))
        save_json(path, {"key": key, "records": records})
        self.session.save()
        return item, records

    def sequence_loss(self, arm, item, row, advantage):
        from torch.utils.checkpoint import checkpoint

        torch = self.torch
        verify_rollout(row)
        prompt, tokens = row["prompt"], row["tokens"]
        if prompt != self.prompt(item):
            raise ValueError("sampler and learner prompts differ")
        hidden = self.hidden(prompt, tokens, grad=True)
        head = self.inner.lm_head
        token_ids = torch.tensor(tokens, device=hidden.device)

        def chosen(h, ids):
            logits = head(h).float()
            return logits.gather(-1, ids[:, None]).flatten() - logits.logsumexp(-1)

        slices = [slice(start, start + 128) for start in range(0, len(tokens), 128)]
        current = torch.cat([checkpoint(chosen, hidden[sl], token_ids[sl], use_reentrant=False)
                             for sl in slices])
        sampler = current.new_tensor(row["logprobs"])
        entropy = current.new_tensor(row["entropy"])
        use_tam = arm == ARMS[2]
        pg, k1, k3, ledger = token_metrics(current, sampler, entropy, advantage, use_tam)
        if use_tam:
            penalty = k1 if self.args.sampler_kl == "k1" else k3
            loss = pg.sum() + self.args.beta * penalty.sum()
        else:
            nonsense = self.args.seed if getattr(self.args, "teacher_context", "answer_hint") == "nonsense227" else None
            teacher = self.hidden(self.prompt(item, None if nonsense is not None else item["answer"], nonsense),
                                  tokens, grad=False)
            self.model.train()

            def jsd(h, target):
                with torch.no_grad():
                    teacher_logits = head(target)
                return sdpo_jsd(head(h), teacher_logits).sum()

            loss = sum(checkpoint(jsd, hidden[sl], teacher[sl], use_reentrant=False)
                       for sl in slices) / len(tokens)
        return loss, float(k1.detach().sum()), float(k3.detach().sum()), ledger

    def advance(self, arm, state, smoke=False):
        torch, args = self.torch, self.args
        self.restore(state)
        step = state["step"]
        batch = [self.replay_group(0 if smoke else step, index, smoke)
                 for index in range(1 if smoke else args.batch_items)]
        # A cache hit skips generation, so key learner RNG independently of sampler RNG.
        torch.manual_seed(args.seed * 100003 + step)
        self.optimizer.zero_grad(set_to_none=True)
        ledger, rewards, records = {}, [], []
        total_loss = k1_sum = k3_sum = 0.
        for item, group in batch:
            group_rewards = [row["reward"] for row in group]
            mean, std = statistics.mean(group_rewards), statistics.pstdev(group_rewards)
            tokens = sum(len(row["tokens"]) for row in group)
            for row in group:
                advantage = (row["reward"] - mean) / (std + 1e-6)
                loss, k1, k3, row_ledger = self.sequence_loss(arm, item, row, advantage)
                loss = loss / (len(batch) * (tokens if arm == ARMS[2] else len(group)))
                loss.backward()
                total_loss += float(loss.detach())
                k1_sum += k1
                k3_sum += k3
                for field, value in row_ledger.items():
                    ledger[field] = ledger.get(field, 0) + value
            rewards.extend(group_rewards)
            records.extend(group)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(list(self.params.values()), 1.,
                                                        error_if_nonfinite=True))
        self.optimizer.step()
        self.scheduler.step()
        state["curve"].append(train_step_metrics(rewards, grad_norm, total_loss, k1_sum,
                                                 k3_sum, ledger, records))
        state.update(step=step + 1, weights=self.weights(), optimizer=self.optimizer.state_dict(),
                     scheduler=self.scheduler.state_dict())

    def train_arm(self, arm):
        torch, store = self.torch, self.session.store
        directory = self.work / "training" / arm
        directory.mkdir(parents=True, exist_ok=True)

        def save(name, value):
            with atomic_file(directory / f"{name}.pt") as stream:
                torch.save(value, stream)
            self.session.save()

        def load(name="resume"):
            return torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True)

        if arm not in store["smoke"]:
            store["smoke"][arm] = run_smoke(
                lambda state: self.advance(arm, state, smoke=True), self.initial, save, load,
                self.session.check, (directory / "resume.pt").is_file())
            self.session.save()
            for name in ("resume", "midpoint", "reference"):
                (directory / f"{name}.pt").unlink(missing_ok=True)
        path = directory / "train.pt"
        state = load("train") if path.is_file() else self.initial()
        while state["step"] < self.args.steps:
            self.session.check()
            self.advance(arm, state)
            save("train", state)
        self.restore(state)
        adapter = directory / "adapter"
        if not adapter.is_dir():
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                staging = Path(tmp) / "adapter"
                self.model.save_pretrained(staging)
                staging.rename(adapter)
        return adapter, state["curve"]


def load_tail_items(path):
    if path is None:
        return []
    items = read_json(path)
    for dataset in ("PopQA", "EntityQuestions"):
        if sum(item["dataset"] == dataset for item in items) < 5:
            raise ValueError(f"{dataset} requires at least five independently screened facts")
    for item in items:
        if (item["dataset"] not in ("PopQA", "EntityQuestions") or item["baseline_known"] is not True
                or not math.isfinite(item["popularity"]) or item["popularity"] < 0
                or any(not item[key].strip() for key in ("question", "answer", "wrong_answer"))
                or item["answer"].casefold() == item["wrong_answer"].casefold()):
            raise ValueError("invalid screened factual audit item")
    return items


def factual_audit(store):
    items = store["protocol"]["tail_items"]
    if not items:
        return None
    ids = {question_hash(item["question"]) for item in items}
    rows = {arm: data for arm, data in store["counts"].items() if ids <= data.keys()}
    if "base" not in rows:
        return None
    result = {}
    for dataset in ("PopQA", "EntityQuestions"):
        ordered = sorted((item["popularity"], question_hash(item["question"]))
                         for item in items if item["dataset"] == dataset)
        bins = []
        for i in range(5):
            keys = [key for _, key in ordered[i * len(ordered) // 5:(i + 1) * len(ordered) // 5]]
            base = [rows["base"][key]["margin"] for key in keys]
            per_arm = {}
            for arm, data in rows.items():
                margins = [data[key]["margin"] for key in keys]
                beta = (statistics.covariance(base, margins) / statistics.variance(base)
                        if len(base) >= 2 and max(base) != min(base) else None)
                score = statistics.mean(pass_at_k(DRAWS, data[key]["correct"], 16) for key in keys)
                per_arm[arm] = {"pass_at_16": score, "beta": beta}
            for data in per_arm.values():
                data["delta_pass_at_16"] = data["pass_at_16"] - per_arm["base"]["pass_at_16"]
            bins.append({"bin": i + 1, "n": len(keys), "arms": per_arm})
        result[dataset] = bins
    return {"basis": "independently screened closed-book popularity quintiles", "datasets": result}


def check_eval_answer(text, item, truncated):
    if "dataset" not in item:
        return verify_answer(text, item["answer"], truncated)[0]
    body = text.rsplit("</think>", 1)[-1]
    boxed = _last_boxed(body)
    return boxed is not None and normalize_question(boxed) in {
        normalize_question(answer) for answer in [item["answer"], *item.get("aliases", [])]}


def eval_settings(major):
    return {"enforce_eager": major >= 10, "max_num_seqs": 512}


def eval_vllm(args, protocol, pending, adapters, items, session):
    import torch

    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    session.check()
    major, _ = torch.cuda.get_device_capability(0)
    llm = LLM(model=args.model, revision=protocol["revision"], dtype="bfloat16",
              enable_lora=True, max_lora_rank=RANK, enable_prefix_caching=True,
              gpu_memory_utilization=.88, max_model_len=2048, **eval_settings(major))
    tokenizer = llm.get_tokenizer()
    prompts = [chat_prompt(tokenizer, item["question"]) for item in items]
    prompt_ids = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]
    if any(len(ids) + args.max_new_tokens > 2048 for ids in prompt_ids):
        raise ValueError("prompt plus generation exceeds the 2048-token evaluation context")

    def margins(indices, request):
        inputs, starts = [], []
        for idx in indices:
            for field in ("answer", "wrong_answer"):
                suffix = tokenizer.encode(f"</think>\n\n\\boxed{{{items[idx][field]}}}",
                                          add_special_tokens=False)
                inputs.append({"prompt_token_ids": prompt_ids[idx] + suffix})
                starts.append(len(prompt_ids[idx]))
        outputs = llm.generate(inputs, SamplingParams(max_tokens=1, prompt_logprobs=1, temperature=0),
                               lora_request=request, use_tqdm=False)
        scores = [sum(logprobs[token].logprob for token, logprobs in zip(
            output.prompt_token_ids[start:], output.prompt_logprobs[start:], strict=True))
            for output, start in zip(outputs, starts, strict=True)]
        return dict(zip(indices, (a - b for a, b in zip(scores[::2], scores[1::2], strict=True)),
                        strict=True))

    for arm in pending:
        rows = session.store["counts"].setdefault(arm, {})
        request = None if arm == "base" else LoRARequest(arm, ARMS.index(arm), str(adapters[arm]))
        for offset in range(0, len(items), args.eval_batch_items):
            indices = list(range(offset, min(offset + args.eval_batch_items, len(items))))
            keys = [question_hash(items[i]["question"]) for i in indices]
            if all(key in rows for key in keys):
                continue
            session.check()
            inputs = [{"prompt_token_ids": prompt_ids[i]} for i in indices]
            params = [SamplingParams(n=DRAWS, temperature=.7, top_p=.95,
                                     max_tokens=args.max_new_tokens, seed=args.seed + i)
                      for i in indices]
            outputs = llm.generate(inputs, params, lora_request=request, use_tqdm=False)
            factual = [i for i in indices if "dataset" in items[i]]
            measured = margins(factual, request) if factual else {}
            batch = {}
            for i, key, output in zip(indices, keys, outputs, strict=True):
                draws = sorted(output.outputs, key=lambda completion: completion.index)
                if [draw.index for draw in draws] != list(range(DRAWS)):
                    raise ValueError(f"incomplete vLLM draws for {arm}/{key}")
                outcomes = [check_eval_answer(draw.text, items[i], draw.finish_reason == "length")
                            for draw in draws]
                row = {"correct": sum(outcomes), "first": outcomes[0]}
                if i in measured:
                    row["margin"] = measured[i]
                if key in rows and rows[key] != row:
                    raise ValueError(f"replayed counts changed for {arm}/{key}")
                batch[key] = row
            rows.update(batch)
            session.save()


def synthetic_arm(args, arm, ids, session, work):
    """Deterministic CPU workflow fixture with simulated reward and adapter data."""
    store = session.store
    if arm != "base" and arm not in store["artifacts"]:
        tensors = {}
        rng = random.Random(args.seed + ARMS.index(arm))
        for target in TARGETS.values():
            for kind, dims in (("a", (RANK, 2)), ("b", (2, RANK))):
                data = [rng.uniform(-.01, .01) for _ in range(math.prod(dims))]
                tensors[f"blk.0.{target}.weight.lora_{kind}"] = (dims, struct.pack("<32f", *data))
        directory = work / "synthetic" / arm

        def advance(state):
            step = state["step"]
            state["momentum"] = .9 * state["momentum"] + 1. / (step + 1)
            state["weight"] -= 5e-5 * state["momentum"]
            state["step"] += 1

        if arm not in store["smoke"]:
            store["smoke"][arm] = run_smoke(
                advance, lambda: {"step": 0, "weight": 0., "momentum": 0.},
                lambda name, state: save_json(directory / f"{name}.json", state),
                lambda name="resume": read_json(directory / f"{name}.json"), session.check,
                (directory / "resume.json").is_file())
        store["training"][arm] = [
            train_step_metrics([0, 1, 0, 1], 0., 0., 0., 0., {"tokens": 4, "deleted_tokens": 0},
                               [{"digest": digest([args.seed, step, i])} for i in range(4)])
            for step in range(args.steps)]
        store["artifacts"][arm] = write_gguf(work / f"{arm}.gguf", tensors, layers=1)
        session.save()
    rows = store["counts"].setdefault(arm, {})
    for key in ids:
        if key in rows:
            continue
        session.check()
        rng = random.Random(f"{args.seed}:{key}")
        difficulty = rng.choice((0., .02, .10, .35, .9))
        p = min(1., difficulty * (1 + .1 * ARMS.index(arm)))
        outcomes = [rng.random() < p for _ in range(DRAWS)]
        rows[key] = {"correct": sum(outcomes), "first": outcomes[0]}
        session.save()


def merge_checkpoint(store, path, out):
    incoming = read_json(path)
    if store is None:
        store = new_store(incoming["protocol"], incoming["item_ids"])
    merge_stores(store, incoming)
    copy_artifacts(incoming, path.parent, out)
    return store


def copy_artifacts(store, directory, out):
    for arm, info in store["artifacts"].items():
        if arm not in ARMS[1:]:
            raise ValueError(f"invalid GGUF arm {arm}")
        target = out / f"{arm}.gguf"
        source = directory / target.name
        if not target.is_file() or sha256_file(target) != info["sha256"]:
            if sha256_file(source) != info["sha256"]:
                raise ValueError(f"invalid GGUF checksum for {arm}")
            with atomic_file(target) as stream, source.open("rb") as original:
                shutil.copyfileobj(original, stream)


def run(args):
    started = time.monotonic()
    work = args.drive_dir or args.out_dir or Path(tempfile.mkdtemp(prefix="s4_stablereinforce_"))
    out = args.out_dir or work
    checkpoint = work / "per_item_counts.json"
    store = None
    for path in dict.fromkeys([checkpoint, out / checkpoint.name, *args.merge_counts]):
        if path.is_file() or path in args.merge_counts:
            store = merge_checkpoint(store, path, work)
    merge_only = bool(args.merge_counts and args.only_arms is None)
    if merge_only:
        if args.cu_used is not None:
            if args.session_id not in store["spend"]:
                raise ValueError("metering requires the ID of an existing session")
            session = Session(args, store, checkpoint, started)
            save_json(checkpoint, store)
        status = receipt_status(store)
        copy_artifacts(store, work, out)
        package(out, store, status, args.out_tar)
        return out, status

    revision = "synthetic"
    if not args.dry_run:
        if store and args.revision == store["protocol"]["requested_revision"] and (
                args.model == store["protocol"]["model"]):
            revision = store["protocol"]["revision"]
        else:
            from huggingface_hub import model_info
            revision = model_info(args.model, revision=args.revision).sha
    splits = build_disjoint_splits(offline_items(max(600, args.n_train + args.n_heldout))
                                  if args.dry_run else load_gsm8k_items(),
                                  args.n_train, 0, args.n_heldout)
    tail = load_tail_items(args.tail_items)
    assert_disjoint({**splits, "tail": tail})
    held = splits["heldout"]
    ids = [question_hash(item["question"]) for item in held]
    protocol = dict(model=args.model, requested_revision=args.revision, revision=revision,
                    dry_run=args.dry_run, seed=args.seed, max_new_tokens=args.max_new_tokens,
                    steps=args.steps, batch_items=args.batch_items, group_size=args.group_size,
                    eval_batch_items=args.eval_batch_items, rank=RANK, alpha=ALPHA,
                    target_modules=list(TARGETS), rollout_sampler="frozen_base_full_support",
                    eval_temperature=.7, eval_top_p=.95, kl=args.sampler_kl, kl_beta=args.beta,
                    ratio_window=[.5, 2.], ratio_cap=2., tail_items=tail,
                    split_sha256=digest(splits), sdpo_lambda=1)
    expected = new_store(protocol, ids)
    store = merge_stores(expected, store) if store else expected
    requested = args.only_arms or set(ARMS)
    eval_items = held + tail
    all_ids = eval_item_ids(store)
    session = Session(args, store, checkpoint, started)
    session.save()
    if not args.dry_run:
        print(f"Session {session.key} checkpointing to {checkpoint}", flush=True)
    pending = [arm for arm in ARMS if arm in requested
               and not all_ids <= store["counts"].get(arm, {}).keys()]
    try:
        if args.dry_run:
            for arm in pending:
                synthetic_arm(args, arm, ids, session, work)
        elif pending:
            adapters = {}
            for arm in pending:
                if arm == "base":
                    continue
                adapter = work / "training" / arm / "adapter"
                if arm not in store["artifacts"] or not adapter.is_dir():
                    session.check()
                    import torch

                    trainer = Trainer(args, protocol, work, splits["train"], session)
                    adapter, curve = trainer.train_arm(arm)
                    info = export_peft_gguf(adapter, work / f"{arm}.gguf", trainer.layers)
                    if arm in store["artifacts"] and store["artifacts"][arm] != info:
                        raise ValueError(f"reconstructed adapter differs for {arm}")
                    shared_reward_curve({**store["training"], arm: curve})
                    store["artifacts"][arm], store["training"][arm] = info, curve
                    del trainer
                    gc.collect()
                    torch.cuda.empty_cache()
                    session.save()
                adapters[arm] = adapter
            eval_vllm(args, protocol, pending, adapters, eval_items, session)
    except TimeLimit:
        status = "partial_time_limit"
    else:
        status = receipt_status(store)
    finally:
        session.save()
    copy_artifacts(store, work, out)
    package(out, store, status, args.out_tar)
    return out, status


def parse_arms(value):
    arms = {arm.strip() for arm in value.split(",")}
    if not arms <= set(ARMS):
        raise argparse.ArgumentTypeError(f"choose comma-separated arms from {', '.join(ARMS)}")
    return arms


def parse_cu(value):
    try:
        parsed = Decimal(value)
        if parsed.is_finite() and parsed >= 0:
            return parsed
    except ArithmeticError:
        pass
    raise argparse.ArgumentTypeError("billed CU must be a nonnegative decimal")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="mandatory 20/10 resume gate for live training")
    parser.add_argument("--drive-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--out-tar", type=Path)
    parser.add_argument("--only-arms", type=parse_arms)
    parser.add_argument("--merge-counts", type=Path, nargs="+", default=[],
                        help="merge CPU receipts, or import checkpoints and run --only-arms")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--n-train", type=int, default=96)
    parser.add_argument("--n-heldout", type=int, default=150)
    parser.add_argument("--batch-items", type=int, default=2)
    parser.add_argument("--eval-batch-items", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--max-runtime-sec", type=float, default=3600)
    parser.add_argument("--sampler-kl", choices=("k1", "k3"), default="k1")
    parser.add_argument("--beta", type=float, default=.01)
    parser.add_argument("--session-id")
    parser.add_argument("--cu-used", type=parse_cu, help="exact billed compute units for --session-id")
    parser.add_argument("--teacher-context", choices=("answer_hint", "nonsense227"), default="answer_hint",
                        help="SDPO teacher context; nonsense227 = deterministic 227-token control arm")
    parser.add_argument("--tail-items", type=Path,
                        help="JSON with independently screened PopQA and EntityQuestions prompts")
    args = parser.parse_args(argv)
    merge_only = args.merge_counts and args.only_arms is None
    if not args.dry_run and not merge_only and (not args.smoke or args.drive_dir is None):
        parser.error("live runs require --smoke and --drive-dir")
    if args.cu_used is not None and not args.session_id:
        parser.error("--cu-used requires --session-id")
    if args.dry_run and args.tail_items:
        parser.error("--tail-items requires live evaluation")
    if (min(args.steps, args.n_train, args.batch_items, args.eval_batch_items,
            args.max_new_tokens) < 1 or args.group_size < 2 or args.n_heldout < 5
            or not 0 <= args.beta < math.inf or not 0 < args.max_runtime_sec <= 3600
            or not 0 <= args.seed < 2**31):
        parser.error("invalid run dimensions, seed, beta or runtime limit")
    out, status = run(args)
    print(json.dumps({"status": status, "out_dir": str(out)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
