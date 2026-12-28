#!/usr/bin/env python3
"""Measure paired single-turn quality with production memory injection formatters."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import random
import shutil
import sqlite3
import statistics
import sys
import tempfile
import time
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

ORCHESTRATOR = Path("/mnt/raid0/llm/epyc-orchestrator")
sys.path.insert(0, str(ORCHESTRATOR))

from orchestration.repl_memory.embedder import (  # noqa: E402
    DEFAULT_EMBEDDING_BINARY,
    EmbeddingConfig,
    TaskEmbedder,
)
from orchestration.repl_memory.episodic_store import EpisodicStore  # noqa: E402
from orchestration.repl_memory.retriever import TwoPhaseRetriever  # noqa: E402
from orchestration.repl_memory.skill_bank import SkillBank  # noqa: E402
from orchestration.repl_memory.skill_retriever import SkillRetrievalResult, SkillRetriever  # noqa: E402
from scripts.benchmark.debug_scorer import SCORER_SEMANTICS_VERSION, AnswerParseError, score_answer  # noqa: E402
from src.prompt_builders import builder, reusable_blocks  # noqa: E402
from src.security.control_tokens import neutralise_control_tokens  # noqa: E402

SCHEMA = "epyc.memory.cfi1_cache_friendly_ab.v1"
POOL = Path("/workspace/repos/epyc-inference-research/benchmarks/prompts/question_pool.jsonl")
MEMORY_DIR = ORCHESTRATOR / "orchestration/repl_memory/sessions"
MODELS = Path("/mnt/raid0/llm/models")
EG2_CPU_BINARY = Path(
    "/mnt/raid0/llm/kernels/builds/cpu-20261213-b50185a54-v13.1/bin/llama-embedding"
)
METHODS = {"exact_match", "multiple_choice", "math_verify", "f1"}
ARMS = {"off": "0", "on": "1"}
TOKENS = ("prompt_tokens", "completion_tokens", "total_tokens")
SEED = 20261228
RECOVERY = {"checkpoint_recovery": True}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def select_items(path, n_items, seed):
    items = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            item = json.loads(line)
            if (item.get("id") and item.get("prompt") and item.get("expected") is not None
                    and item.get("scoring_method") in METHODS and not item.get("image_path")):
                items.setdefault(item["id"], item)
    if not 0 < n_items <= len(items):
        raise ValueError(f"--n-items must be between 1 and {len(items)}")
    return [items[key] for key in random.Random(seed).sample(sorted(items), n_items)]


class UntrackedSkillBank(SkillBank):
    def increment_retrieval(self, skill_ids):
        """Keep trial retrieval independent of skill usage tracking."""

    def get_by_id(self, skill_id):
        try:
            return super().get_by_id(skill_id)
        except ValueError as exc:
            # The deployed DB contains legacy types rejected by the current Skill model.
            if not str(exc).startswith("Invalid skill_type "):
                raise
            return None


class LocalTaskEmbedder(TaskEmbedder):
    def _subprocess_binary(self):
        if DEFAULT_EMBEDDING_BINARY.is_file():
            return super()._subprocess_binary()
        # Newer CPU releases omit the CLI. Use the store's original EG2 runtime.
        if not os.access(EG2_CPU_BINARY, os.X_OK) or not self.config.model_path.is_file():
            raise RuntimeError(f"Local embedding requires {EG2_CPU_BINARY} and {self.config.model_path}")
        return EG2_CPU_BINARY


@contextmanager
def local_retrievers(source, model_path):
    """Run production retrieval on private snapshots of the local stores."""
    with tempfile.TemporaryDirectory(prefix="cfi1-memory-") as directory:
        snapshot = Path(directory)
        for name in ("skills.db", "episodic.db"):
            uri = (source / name).resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as db:
                with closing(sqlite3.connect(snapshot / name)) as target:
                    db.backup(target)
        for name in ("embeddings.faiss", "id_map.npy", "skill_embeddings.faiss",
                     "skill_id_map.npy", "embedding_model.json"):
            shutil.copyfile(source / name, snapshot / name)
        marker = json.loads((snapshot / "embedding_model.json").read_text())
        dim = marker["dim"]
        config = EmbeddingConfig(
            model_path=model_path or MODELS / marker["model_file"],
            embedding_dim=dim, truncate_dim=dim, threads=2, use_server=False,
            use_parallel=False, allow_subprocess=True, use_fallback=False,
        )
        with closing(LocalTaskEmbedder(config)) as embedder:
            with closing(UntrackedSkillBank(snapshot / "skills.db", snapshot, dim)) as bank:
                with closing(EpisodicStore(snapshot, embedding_dim=dim)) as store:
                    yield SkillRetriever(bank), TwoPhaseRetriever(store, embedder)


class FrozenRecall:
    """Replay one retrieval result through the real routing context builder."""

    def __init__(self, results, best):
        self.results = results
        self.best = best

    def retrieve_for_routing(self, task_ir):
        return self.results

    def get_best_action(self, results):
        return self.best


def retrieve_context(item, retrievers):
    if retrievers is None:
        skill = SimpleNamespace(
            skill_type="general", title="Check task constraints",
            principle=("Break the request into explicit requirements and verify the final answer "
                       "against each requirement. " * 12).strip(),
            when_to_apply="Tasks with multiple conditions.",
        )
        skills = [SkillRetrievalResult(skill, 1.0, "general")]
        memory = SimpleNamespace(
            context={"objective": "Check the final answer against the question",
                     "role": "worker_general"},
            action="worker_general", outcome="success",
        )
        return SkillRetriever(None), skills, FrozenRecall(
            [SimpleNamespace(memory=memory, q_value=0.9)], ("worker_general", 0.9)
        )

    skill_retriever, recall = retrievers
    task_ir = builder.canonicalize_task_ir({
        "task_type": "chat", "objective": item["prompt"][:builder.TASK_IR_OBJECTIVE_LEN],
    })
    embedding = recall.embedder.embed_task_ir(task_ir, side="query")
    skills = skill_retriever.retrieve_for_task(embedding, task_ir["task_type"])
    results = recall.retrieve_for_routing(task_ir)
    return skill_retriever, skills, FrozenRecall(results, recall.get_best_action(results))


def render_pair(item, context):
    skill_retriever, skills, recall = context
    prompts = {}
    real_pack = reusable_blocks.pack_blocks
    for arm, flag in ARMS.items():
        packed = {"skill": [], "routing": []}

        def capture(kind, items, **kwargs):
            blocks = real_pack(items, **kwargs)
            packed[kind].extend(blocks)
            return blocks

        with (
            patch.dict(os.environ, {reusable_blocks.FLAG_ENV: flag}),
            patch.object(reusable_blocks, "pack_blocks",
                         side_effect=lambda *a, **kw: capture("skill", *a, **kw)),
            patch.object(builder, "pack_blocks",
                         side_effect=lambda *a, **kw: capture("routing", *a, **kw)),
        ):
            skill_text = neutralise_control_tokens(skill_retriever.format_for_prompt(skills))
            routing_text = builder.build_routing_context(
                "frontdoor", SimpleNamespace(retriever=recall), item["prompt"]
            )
        # Single-turn direct assembly, with the builder's routing section ahead of the task.
        routing_section = f"## Routing Intelligence\n{routing_text}" if routing_text else ""
        prompt = "\n\n".join(filter(None, (skill_text, routing_section,
                                              item.get("context"), item["prompt"])))
        blocks = []
        for kind, section in (("skill", skill_text), ("routing", routing_section)):
            if not section or (arm == "on" and not packed[kind]):
                raise RuntimeError(f"{item['id']}: missing {kind} injection in {arm} arm")
            offset = prompt.index(section)
            for block in packed[kind]:
                rendered = block.rendered()
                position = prompt.find(rendered, offset, prompt.index(section) + len(section))
                if position < 0:
                    raise RuntimeError(f"{item['id']}: packed {kind} block missing from prompt")
                offset = position + len(rendered)
                blocks.append({"kind": kind, "meets_min": block.meets_min,
                               "prefix_sha256": digest(prompt[:offset].encode())})
        prompts[arm] = (prompt, blocks)
    if prompts["off"][1] or prompts["off"][0] == prompts["on"][0]:
        raise RuntimeError(f"{item['id']}: cache-friendly flag did not change the prompt")
    return prompts


def score(item, answer):
    try:
        return bool(score_answer(answer, item["expected"], item["scoring_method"],
                                 item.get("scoring_config"))), None
    except AnswerParseError as exc:
        return False, str(exc)


@contextmanager
def checkpoint(path):
    if path is None:
        yield {}, lambda row: None
        return
    with path.open("a+b") as journal:
        fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal.seek(0)
        rows = {}
        torn = False
        for line in journal:
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                if torn:
                    raise ValueError("Consecutive malformed checkpoint records")
                torn = True
                continue
            if row == RECOVERY:
                torn = False
                continue
            if torn:
                raise ValueError("Malformed checkpoint record before completed trials")
            key = row["arm"], row["item_id"]
            if key in rows:
                raise ValueError(f"Duplicate checkpoint trial {key}")
            rows[key] = row
        journal.seek(0, os.SEEK_END)
        if journal.tell():
            journal.seek(-1, os.SEEK_END)
            if journal.read(1) != b"\n":
                journal.write(b"\n")
        if torn:
            journal.write(json.dumps(RECOVERY).encode() + b"\n")

        def append(row):
            journal.write(json.dumps(row).encode() + b"\n")
            journal.flush()
            os.fsync(journal.fileno())

        yield rows, append


async def run_trial(client, args, item, arm, prompt, blocks, run_id):
    body = {
        "model": args.model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "seed": args.seed, "max_tokens": args.max_tokens,
        "chat_template_kwargs": {"enable_thinking": False}, "stream": False,
    }
    start = time.perf_counter()
    if args.dry_run:
        answer = "CFI-1 dry-run fixture response."
        usage = {"prompt_tokens": reusable_blocks.estimate_tokens(prompt),
                 "completion_tokens": reusable_blocks.estimate_tokens(answer)}
    else:
        response = await client.post(args.url, json=body)
        response.raise_for_status()
        data = response.json()
        answer = data["choices"][0]["message"]["content"] or ""
        usage = data["usage"]
    wall_s = time.perf_counter() - start
    correct, parse_error = score(item, answer)
    return {
        "run_id": run_id, "arm": arm, "item_id": item["id"],
        "prompt_sha256": digest(prompt.encode()), "blocks": blocks, "turns": 1,
        "correct": correct, "parse_error": parse_error, "wall_s": wall_s,
        "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
        "total_tokens": usage.get("total_tokens", usage["prompt_tokens"] + usage["completion_tokens"]),
    }


def summarize(rows):
    seen = set()
    blocks = reused = 0
    for row in rows:
        prefixes = {block["prefix_sha256"] for block in row["blocks"]}
        reused += sum(block["prefix_sha256"] in seen for block in row["blocks"])
        blocks += len(row["blocks"])
        seen.update(prefixes)
    return {
        "accuracy": statistics.mean(row["correct"] for row in rows),
        **{f"mean_{key}": statistics.mean(row[key] for row in rows) for key in (*TOKENS, "turns")},
        "wall_s": sum(row["wall_s"] for row in rows),
        "reusable_blocks": {
            "n_blocks": blocks,
            "meets_min_frac": (
                sum(block["meets_min"] for row in rows for block in row["blocks"]) / blocks
                if blocks else 0.0
            ),
            "byte_identical_prefix_reuse_rate": reused / blocks if blocks else 0.0,
        },
    }


async def run(args):
    started = time.perf_counter()
    items = select_items(args.pool, args.n_items, args.seed)
    settings = {
        "seed": args.seed, "model": args.model, "url": args.url, "max_tokens": args.max_tokens,
        "dry_run": args.dry_run, "memory_dir": str(args.memory_dir.resolve()),
        "embedding_model": str(args.embedding_model) if args.embedding_model else None,
        "scorer_semantics_version": SCORER_SEMANTICS_VERSION,
    }
    run_id = digest(json.dumps([SCHEMA, settings, items], sort_keys=True).encode())
    order = [(arm, item["id"]) for index, item in enumerate(items)
             for arm in (("off", "on") if index % 2 == 0 else ("on", "off"))]
    with checkpoint(args.checkpoint) as (done, append):
        if any(key not in order or row["run_id"] != run_id for key, row in done.items()):
            raise ValueError("Checkpoint belongs to another CFI-1 run")
        context = local_retrievers(args.memory_dir, args.embedding_model)
        pending = []
        with (nullcontext(None) if args.dry_run or len(done) == len(order) else context) as retrievers:
            for index, item in enumerate(items):
                keys = order[2 * index:2 * index + 2]
                if all(key in done for key in keys):
                    continue
                pair = render_pair(item, retrieve_context(item, retrievers))
                for arm, item_id in keys:
                    prompt, blocks = pair[arm]
                    if (arm, item_id) in done:
                        if done[arm, item_id]["prompt_sha256"] != digest(prompt.encode()):
                            raise ValueError(f"Checkpoint prompt changed for {arm}/{item_id}")
                    else:
                        pending.append((item, arm, prompt, blocks))

        async with httpx.AsyncClient(timeout=args.timeout, trust_env=False) as client:
            for start in range(0, len(pending), args.concurrency):
                batch = pending[start:start + args.concurrency]
                errors = []
                for trial in asyncio.as_completed(
                    [run_trial(client, args, *entry, run_id) for entry in batch]
                ):
                    try:
                        row = await trial
                    except Exception as exc:
                        errors.append(exc)
                        continue
                    append(row)
                    done[row["arm"], row["item_id"]] = row
                    if len(done) % 10 == 0:
                        print(f"CFI-1 {len(done)}/{len(order)} trials complete", file=sys.stderr)
                if errors:
                    raise errors[0]

    rows = [done[key] for key in order]
    arms = {arm: summarize([row for row in rows if row["arm"] == arm]) for arm in ARMS}
    off_only = on_only = 0
    for item in items:
        off = done["off", item["id"]]["correct"]
        on = done["on", item["id"]]["correct"]
        off_only += off and not on
        on_only += on and not off
    return {
        "schema": SCHEMA, **settings, "n_items": len(items), "concurrency": args.concurrency,
        "wall_s": time.perf_counter() - started, "arms": arms,
        "delta_pp": 100 * (on_only - off_only) / len(items),
        "mcnemar_discordants": {"off_only": off_only, "on_only": on_only},
        "trials": rows,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--n-items", type=int, default=30)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--url", default="http://127.0.0.1:8074/v1/chat/completions")
    parser.add_argument("--model", default="DS41F-1214")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--memory-dir", type=Path, default=MEMORY_DIR)
    parser.add_argument("--embedding-model", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if min(args.n_items, args.concurrency, args.max_tokens, args.timeout) <= 0:
        parser.error("item count, concurrency, max tokens and timeout must be positive")
    if args.out and args.checkpoint and args.out.resolve() == args.checkpoint.resolve():
        parser.error("--out and --checkpoint need different paths")
    return args


def main(argv=None):
    args = parse_args(argv)
    output = json.dumps(asyncio.run(run(args)), indent=2) + "\n"
    if args.out:
        args.out.write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)


if __name__ == "__main__":
    main()
