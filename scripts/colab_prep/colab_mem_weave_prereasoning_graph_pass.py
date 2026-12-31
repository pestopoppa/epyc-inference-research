#!/usr/bin/env python3
"""Paired, inference-only evaluation of Weave memory annotations."""

import argparse
import gc
import hashlib
import itertools
import json
import math
import random
import re
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

MODEL_ID = "eltokh7/weave-8b-v0.1"
RULE_SAME = "Duplicate reports of the same project decision or event"
RULE_STANCE = "Reports support or contradict the same project decision or event"
RULE_ORDER = "A is an earlier prerequisite or superseded decision relative to B"
LICENSE = {"model": MODEL_ID, "license": "CC-BY-NC-4.0", "use": "non-commercial personal research lab only",
           "cleared_by": "operator 2026-12-30"}
NEG = {"not", "never", "no", "nothing", "without", "don't", "avoid", "dont"}
TOK = re.compile(r"[a-z0-9_]+")


class DummyWeave:
    """Deterministic CPU backend: symmetric same, signed stance, skew-symmetric order."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def _tok(self, t):
        return set(TOK.findall(t.lower()))

    def _score(self, t):
        h = int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)
        return (h % 1000) / 1000.0

    def same(self, texts, rule=RULE_SAME, mode="fast"):
        n = len(texts)
        ts = [self._tok(t) for t in texts]
        P = np.eye(n)
        for i, j in itertools.combinations(range(n), 2):
            u = ts[i] | ts[j]
            P[i, j] = P[j, i] = len(ts[i] & ts[j]) / len(u) if u else 0.0
        return P

    def stance(self, texts, rule=RULE_STANCE, mode="fast"):
        n = len(texts)
        ts = [self._tok(t) for t in texts]
        S = np.zeros((n, n))
        for i, j in itertools.combinations(range(n), 2):
            u = ts[i] | ts[j]
            ov = len(ts[i] & ts[j]) / len(u) if u else 0.0
            flip = bool(ts[i] & NEG) != bool(ts[j] & NEG)
            S[i, j] = S[j, i] = -ov * (1.6 if mode == "deep" else 1.4) if flip else ov
        return np.clip(S, -1, 1)

    def order(self, texts, rule=RULE_ORDER, mode="fast"):
        s = np.array([self._score(t) for t in texts])
        P = 1 / (1 + np.exp(-(s[:, None] - s[None, :]) * 6))
        return {"matrix": P, "curl_ratio": 0.0}


class WeaveAdapter:
    """Real Weave wrapper matching keltokhy/weave Relation API (positional criterion, (N,N,3) stance)."""

    def __init__(self, w):
        self.w = w

    @staticmethod
    def _m(r):
        if isinstance(r, dict):
            r = r.get("matrix", r.get("probs"))
        elif hasattr(r, "matrix"):
            r = r.matrix
        return np.asarray(r, dtype=float)

    def same(self, texts, rule=RULE_SAME, mode="fast"):
        return self._m(self.w.same(texts, rule, mode=mode))

    def stance(self, texts, rule=RULE_STANCE, mode="fast"):
        arr = self._m(self.w.stance(texts, rule, mode=mode))
        # Weave Relation.matrix for stance is (N, N, 3) = [p_support, p_oppose, p_neither].
        # Convert to signed stance (p_support - p_oppose) in [-1, 1] so conflict = -S >= thr.
        if arr.ndim == 3 and arr.shape[-1] >= 2:
            return arr[:, :, 0] - arr[:, :, 1]
        return arr

    def order(self, texts, rule=RULE_ORDER, mode="fast"):
        r = self.w.order(texts, rule, mode=mode)
        curl = r.get("curl_ratio") if isinstance(r, dict) else getattr(r, "curl_ratio", None)
        return {"matrix": self._m(r), "curl_ratio": None if curl is None else float(curl)}


def load_real(offline=False):
    if not offline:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q",
            "git+https://github.com/keltokhy/weave.git", "huggingface_hub", "safetensors",
        ])
    from huggingface_hub import HfApi, snapshot_download
    from weave import Weave

    info = None if offline else HfApi().model_info(MODEL_ID, files_metadata=True)
    checkpoint = Path(snapshot_download(
        MODEL_ID, revision=info.sha if info else None, local_files_only=offline
    ))
    provenance = {
        "hf_commit_sha": info.sha if info else checkpoint.name,
        "files": {
            item.rfilename: getattr(getattr(item, "lfs", None), "sha256", None) or item.blob_id
            for item in (info.siblings or [])
        } if info else {},
    }
    return WeaveAdapter(Weave.from_pretrained(str(checkpoint))), provenance


def export(receipt, out_dir: Path, out_tar: Path | None):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True, default=float))
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out_dir.glob("eval_receipt.json"))]
    (out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    if out_tar:
        with tarfile.open(out_tar, "w:gz") as t:
            for n in ("eval_receipt.json", "SHA256SUMS"):
                t.add(out_dir / n, arcname=n)


ARMS = ("raw", "lexical_heuristic", "weave_graph")
TASK_ID = "MEM-WEAVE-PREREASONING-GRAPH-PASS-1"
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}\b")
REF = re.compile(r"\b(ref|requires|supersedes)\s+([A-Za-z0-9_-]+)", re.IGNORECASE)
BOOTSTRAP_RESAMPLES = 2000
EDGE_LIMIT = 12


def build_dataset(n_tasks=20, n_snippets=64, seed=42):
    if n_tasks < 1 or not 50 <= n_snippets <= 200:
        raise ValueError("Require at least one task and 50–200 snippets per task")
    rng = random.Random(seed)
    tasks = []
    for task_index in range(n_tasks):
        project = f"{rng.choice(('Aster', 'Beryl', 'Cedar', 'Dune'))}-{task_index + 1}"
        ids = rng.sample([f"S{i:03d}" for i in range(1, n_snippets + 1)], n_snippets)
        legacy, pending, approved = rng.sample(range(100, 999), 3)
        channels = rng.sample(("amber", "indigo", "silver", "cobalt", "teal"), 3)
        primary, fallback, rejected = channels
        docs = [
            f"2025-03-02 handoff {project}: signed production release uses build {legacy}.",
            f"2025-03-09 handoff {project}: signed production release uses build {approved}; supersedes {ids[0]}.",
            f"2025-03-10 memory {project}: signed production release uses build {approved}; supersedes {ids[0]} (mirror).",
            f"2025-03-12 tool log {project}: proposed production release uses build {pending}; draft, approval pending.",
            f"2025-03-08 tool log {project}: build {approved} passed validation; production manifest archived.",
            f"2025-03-09 handoff {project}: build {approved} initially routes to {rejected}; requires {ids[4]}.",
            f"2025-03-11 handoff {project}: do not route build {approved} to {rejected}; supersedes {ids[5]}.",
            f"2025-03-11 handoff {project}: signed routing amendment for build {approved}: route to {primary}; requires {ids[6]}.",
            f"2025-03-08 memory {project}: build {legacy} routes to {fallback}; ref {ids[0]}.",
            f"2025-03-13 tool log {project}: staging suggested {rejected} for build {approved}; production approval absent.",
        ]
        for i in range(len(docs), n_snippets):
            date = f"2025-03-{rng.randint(1, 28):02d}"
            source = rng.choice(("handoff", "memory", "tool log"))
            scope = rng.choice((f"{project} staging", f"{project} sandbox", "peer project"))
            topic = rng.choice(("production mirror audit", "routing replay", "validation check", "release rehearsal"))
            ref = rng.choice(ids[:i])
            docs.append(f"{date} {source} {scope}: {topic} for build {rng.choice((legacy, pending, approved))}, "
                        f"channel {rng.choice(channels)}; ref {ref}.")
        snippets = [{"id": sid, "text": doc} for sid, doc in zip(ids, docs)]
        rng.shuffle(snippets)
        tasks.append({
            "id": f"heldout-{task_index + 1:03d}",
            "question": f"For {project}, what build and channel does the current signed production release require "
                        "after routing amendments? Give the build number and channel as two words.",
            "answer": f"{approved} {primary}",
            "snippets": snippets,
        })
    return tasks


def validate_dataset(tasks):
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Dataset must be a nonempty list of tasks")
    task_ids = set()
    for task in tasks:
        if not isinstance(task, dict) or any(
            not isinstance(task.get(key), str) or not task[key].strip()
            for key in ("id", "question", "answer")
        ):
            raise ValueError("Every task needs nonempty string id, question and answer fields")
        snippets = task.get("snippets")
        if not isinstance(snippets, list) or not 50 <= len(snippets) <= 200:
            raise ValueError(f"{task['id']}: require 50–200 snippets")
        ids = set()
        for item in snippets:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("id"), str)
                or not re.fullmatch(r"[A-Za-z0-9_-]+", item["id"])
                or not isinstance(item.get("text"), str)
                or not item["text"].strip()
            ):
                raise ValueError("Snippets require a simple id and nonempty text")
            ids.add(item["id"])
        if len(ids) != len(snippets) or task["id"] in task_ids:
            raise ValueError("Task IDs and within-task snippet IDs must be unique")
        task_ids.add(task["id"])
    return tasks


def lexical_relations(snippets):
    tokens = [Counter(TOK.findall(item["text"].lower())) for item in snippets]
    documents = Counter(token for doc in tokens for token in doc)
    weights = [
        {token: count * (1 + math.log((len(tokens) + 1) / (documents[token] + 1)))
         for token, count in doc.items()}
        for doc in tokens
    ]
    edges = {"duplicate": [], "conflict": [], "links": []}
    for i, j in itertools.combinations(range(len(tokens)), 2):
        a, b = weights[i], weights[j]
        union = a.keys() | b.keys()
        if not union:
            continue
        overlap = sum(min(a[token], b[token]) for token in sorted(a.keys() & b.keys()))
        score = overlap / sum(max(a.get(token, 0), b.get(token, 0)) for token in sorted(union))
        if score >= 0.35 and bool(tokens[i].keys() & NEG) != bool(tokens[j].keys() & NEG):
            edges["conflict"].append((score, i, j))
        elif score >= 0.72:
            edges["duplicate"].append((score, i, j))
        elif score >= 0.35:
            edges["links"].append((score, i, j))

    dates = [(match[0], item["id"]) for item in snippets if (match := DATE.match(item["text"]))]
    ids = {item["id"] for item in snippets}
    relations = [
        f"{item['id']} {verb.lower()} {target}"
        for item in snippets for verb, target in REF.findall(item["text"])
        if target in ids and target != item["id"]
    ]
    return edges, [sid for _, sid in sorted(dates)], relations


def format_edges(edges, snippets):
    lines = []
    for relation, pairs in edges.items():
        ranked = sorted(pairs, key=lambda pair: (-pair[0], pair[1], pair[2]))[:EDGE_LIMIT]
        if ranked:
            lines.append(f"{relation}: " + " ".join(
                f"{snippets[i]['id']}>{snippets[j]['id']}" for _, i, j in ranked
            ))
    return lines


def lexical_header(snippets):
    edges, chronological, references = lexical_relations(snippets)
    lines = format_edges(edges, snippets)
    if chronological:
        lines.append("earliest to latest: " + " ".join(chronological))
    if references:
        ranked = sorted(set(references), key=lambda ref: (" ref " in ref, ref))
        lines.append("explicit references: " + "; ".join(ranked[:EDGE_LIMIT]))
    return annotation(lines)


def annotation(lines):
    content = "\n".join(lines) if lines else "No high-confidence relations."
    return f"Relation hints (verify against snippets; > connects IDs):\n{content}"


def serialize_weave_graph(snippets, same, order, stance):
    size = len(snippets)
    if any(np.shape(matrix) != (size, size) for matrix in (same, order, stance)):
        raise ValueError("Expected one square relation matrix per verb")
    edges = {"duplicate": [], "prerequisite/earlier": [], "conflict": [], "links": []}
    for i, j in itertools.combinations(range(size), 2):
        if same[i, j] >= 0.65:
            edges["duplicate"].append((same[i, j], i, j))
        if stance[i, j] <= -0.35:
            edges["conflict"].append((-stance[i, j], i, j))
        if stance[i, j] >= 0.25 and not (same[i, j] >= 0.65):
            edges["links"].append((stance[i, j], i, j))
        ij, ji = order[i, j], order[j, i]
        if ij >= 0.7 and (not math.isfinite(ji) or ij > ji):
            edges["prerequisite/earlier"].append((ij, i, j))
        elif ji >= 0.7 and (not math.isfinite(ij) or ji > ij):
            edges["prerequisite/earlier"].append((ji, j, i))
    return annotation(format_edges(edges, snippets))


def weave_header(backend, snippets):
    # One fast graph construction stage per task, with one call per relation head.
    texts = [f"[{item['id']}] {item['text']}" for item in snippets]
    return serialize_weave_graph(
        snippets, backend.same(texts), backend.order(texts)["matrix"], backend.stance(texts)
    )


def prompt_for(task, header):
    context = "\n".join(f"[{item['id']}] {item['text']}" for item in task["snippets"])
    prefix = f"{header}\n\n" if header else ""
    return (
        "Answer using the project records. Resolve conflicting and superseded facts using authoritative records. "
        "Return only the short answer after reasoning.\n\n"
        f"{prefix}Project records:\n{context}\n\nQuestion: {task['question']}"
    )


def parse_reasoning(text):
    """Return answer and thought spans, including Qwen's template-prefilled opening tag."""
    thoughts = []
    answer_parts = []
    remaining = text
    while remaining:
        before, tag, tail = remaining.partition("<think>")
        close = before.find("</think>")
        if close >= 0:
            thoughts.append(before[:close])
            remaining = remaining[close + len("</think>"):]
            continue
        answer_parts.append(before)
        if not tag:
            break
        thought, close_tag, remaining = tail.partition("</think>")
        thoughts.append(thought)
        if not close_tag:
            return "", thoughts
    return "".join(answer_parts).strip(), thoughts


def count_reasoning_tokens(ids, tokenizer, text, template_open=False):
    opening = tokenizer.encode("<think>", add_special_tokens=False)
    closing = tokenizer.encode("</think>", add_special_tokens=False)
    if len(opening) != 1 or len(closing) != 1:
        _, spans = parse_reasoning(text)
        return sum(len(tokenizer.encode(span, add_special_tokens=False)) for span in spans)

    open_id, close_id = opening[0], closing[0]
    # Qwen can emit only the closing marker when its template already starts thinking.
    implicit_open = close_id in ids and (open_id not in ids or ids.index(close_id) < ids.index(open_id))
    in_thought = template_open or implicit_open
    count = 0
    for token in ids:
        if token == open_id:
            in_thought = True
        elif token == close_id:
            in_thought = False
        elif in_thought:
            count += 1
    return count


def normalized(text):
    return " ".join(text.casefold().split())


def token_f1(answer, gold):
    a, b = normalized(answer).split(), normalized(gold).split()
    overlap = sum((Counter(a) & Counter(b)).values())
    return 2 * overlap / (len(a) + len(b)) if a or b else 1.0


def paired_bootstrap(candidate, baseline, seed=42, resamples=BOOTSTRAP_RESAMPLES):
    if not candidate or len(candidate) != len(baseline) or resamples < 1:
        raise ValueError("Bootstrap requires equally sized nonempty pairs and positive resamples")
    deltas = [a - b for a, b in zip(candidate, baseline)]
    rng = random.Random(seed)
    samples = [mean(rng.choices(deltas, k=len(deltas))) for _ in range(resamples)]
    return [float(bound) for bound in np.quantile(samples, (0.025, 0.975))]


def mcnemar_exact(candidate, baseline):
    if len(candidate) != len(baseline):
        raise ValueError("McNemar requires aligned pairs")
    wins = sum(bool(a) and not b for a, b in zip(candidate, baseline))
    losses = sum(bool(b) and not a for a, b in zip(candidate, baseline))
    discordant = wins + losses
    p_value = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(wins, losses) + 1))
                  / (1 << discordant))
    return {"weave_only_correct": wins, "baseline_only_correct": losses, "p_value": p_value}


class DummyReasoner:
    def generate(self, prompts):
        text = "<think>Dry run reasoning.</think>unavailable"
        return [(text, 6, 3) for _ in prompts]

    def close(self):
        pass


class HFReasoner:
    def __init__(self, path, max_new_tokens, offline=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=offline)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16, device_map={"": self.device}, local_files_only=offline
        ).eval().requires_grad_(False)
        self.max_new_tokens = max_new_tokens

    def generate(self, prompts):
        tokenizer = self.tokenizer
        rendered = [tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
            enable_thinking=True
        ) for prompt in prompts]
        batch = tokenizer(rendered, padding=True, add_special_tokens=False, return_tensors="pt")
        width = batch.input_ids.shape[1]
        if width + self.max_new_tokens > self.model.config.max_position_embeddings:
            raise ValueError("Prompt plus generation exceeds model context")
        batch = batch.to(self.device)
        with self.torch.inference_mode():
            result = self.model.generate(
                **batch, do_sample=False, max_new_tokens=self.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id
            )[:, width:].tolist()

        records = []
        eos = self.model.generation_config.eos_token_id
        stop_ids = set(eos if isinstance(eos, list) else [eos])
        for ids, chat in zip(result, rendered):
            end = next((index for index, token in enumerate(ids) if token in stop_ids), len(ids))
            tokens = ids[:end]
            text = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            template_open = chat.rstrip().endswith("<think>")
            if template_open:
                text = "<think>" + text
            count = count_reasoning_tokens(tokens, tokenizer, text, template_open)
            records.append((text, len(tokens), count))
        return records

    def close(self):
        del self.model
        gc.collect()
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


def prepare(tasks, backend):
    prepared = []
    for task in tasks:
        arms = {}
        for arm in ARMS:
            start = time.perf_counter()
            if arm == "lexical_heuristic":
                header = lexical_header(task["snippets"])
            elif arm == "weave_graph":
                header = weave_header(backend, task["snippets"])
            else:
                header = ""
            prompt = prompt_for(task, header)
            arms[arm] = (prompt, time.perf_counter() - start)
        prepared.append(arms)
    return prepared


def evaluate_tier(reasoner, tasks, prepared, batch_size, seed):
    rows = {arm: [] for arm in ARMS}
    for batch_idx, start in enumerate(range(0, len(tasks), batch_size)):
        end = min(start + batch_size, len(tasks))
        offset = batch_idx % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            prompts, prep = zip(*(item[arm] for item in prepared[start:end]))
            tick = time.perf_counter()
            outputs = reasoner.generate(prompts)
            inference = time.perf_counter() - tick
            for task, output, preprocessing in zip(tasks[start:end], outputs, prep, strict=True):
                text, tokens, reasoning_tokens = output
                answer, _ = parse_reasoning(text)
                rows[arm].append({
                    "task_id": task["id"], "answer": answer,
                    "exact_match": int(normalized(answer) == normalized(task["answer"])),
                    "token_f1": token_f1(answer, task["answer"]),
                    "reasoning_tokens": reasoning_tokens, "total_output_tokens": tokens,
                    "preprocessing_seconds": preprocessing,
                    "inference_seconds": inference,
                    "e2e_seconds": preprocessing + inference,
                    "amortized_inference_seconds": inference / len(prompts),
                })
    summaries = {
        arm: {key: mean(row[key] for row in entries) for key in entries[0] if key not in ("task_id", "answer")}
        for arm, entries in rows.items()
    }
    comparisons = {}
    for baseline in ARMS[:2]:
        comparison = {}
        for metric in ("exact_match", "token_f1"):
            candidate = [row[metric] for row in rows["weave_graph"]]
            control = [row[metric] for row in rows[baseline]]
            comparison[metric] = {
                "delta": mean(candidate) - mean(control),
                "paired_bootstrap_ci95": paired_bootstrap(candidate, control, seed),
            }
            if metric == "exact_match":
                comparison["mcnemar_exact"] = mcnemar_exact(candidate, control)
        comparisons[baseline] = comparison
    return {"arms": summaries, "comparisons_weave_vs": comparisons, "paired_rows": rows}


def decide(tiers, dry_run):
    # Bonferroni across the two baselines and two tiers.
    alpha = 0.05 / 4
    qualifying = [
        tier for tier, result in tiers.items()
        if all(
            comparison["exact_match"]["paired_bootstrap_ci95"][0] > 0
            and comparison["mcnemar_exact"]["p_value"] <= alpha
            for comparison in result["comparisons_weave_vs"].values()
        )
    ]
    return {
        "verdict": "GO" if qualifying and not dry_run else "DROP",
        "rule": "GO requires positive EM CI lower bounds and exact McNemar p <= 0.0125 "
                "against both baselines on at least one tier in a live run.",
        "qualifying_tiers": qualifying,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-tasks", type=int, default=20)
    parser.add_argument("--n-snippets", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=Path, help="JSON task list or object with a tasks list")
    parser.add_argument("--fast-model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--frontdoor-model", default="Qwen/Qwen3-4B")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--offline", action="store_true", help="Use installed Weave and cached model weights")
    parser.add_argument("--out-dir", type=Path, default=Path("weave_out"))
    parser.add_argument("--out-tar", type=Path)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("Batch size and generation budget must be positive")
    try:
        if args.dataset:
            document = json.loads(args.dataset.read_text())
            tasks = document.get("tasks") if isinstance(document, dict) else document
        else:
            tasks = build_dataset(args.n_tasks, args.n_snippets, args.seed)
        validate_dataset(tasks)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    if args.dry_run:
        backend, provenance = DummyWeave(args.seed), {"note": "DummyWeave and DummyReasoner"}
        prepared = prepare(tasks, backend)
    else:
        backend, provenance = load_real(args.offline)
        import torch

        if hasattr(backend.w, "model") and hasattr(backend.w.model, "eval"):
            backend.w.model.eval().requires_grad_(False)
        try:
            with torch.inference_mode():
                prepared = prepare(tasks, backend)
        finally:
            del backend
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    tiers = {}
    models = {"worker_fast": args.fast_model, "frontdoor": args.frontdoor_model}
    for tier, path in models.items():
        reasoner = DummyReasoner() if args.dry_run else HFReasoner(path, args.max_new_tokens, args.offline)
        try:
            tiers[tier] = evaluate_tier(reasoner, tasks, prepared, args.batch_size, args.seed)
        finally:
            reasoner.close()
            del reasoner

    receipt = {
        "task": TASK_ID, "dry_run": args.dry_run, "license_governance": LICENSE,
        "provenance": provenance, "models": models, "seed": args.seed,
        "dataset_sha256": hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest(),
        "n_tasks": len(tasks), "snippet_counts": {task["id"]: len(task["snippets"]) for task in tasks},
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "token_accounting": "Output excludes stop and batch padding tokens. Reasoning excludes think markers.",
        "timing": "Per-request inference is elapsed time for its whole batch. E2E adds per-task preprocessing. "
                  "Shared preprocessing is charged independently to both tiers. Model loading is excluded.",
        "tiers": tiers, "decision": decide(tiers, args.dry_run),
    }
    export(receipt, args.out_dir, args.out_tar)
    print("[summary] " + json.dumps(receipt["decision"], sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
