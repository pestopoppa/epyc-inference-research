#!/usr/bin/env python3
"""Generate CJ-6a IFBench responses and score with the pinned offline evaluator."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

FIXTURE_DIR = Path("/workspace/proposed/cj567")
sys.path.insert(0, str(FIXTURE_DIR))
try:
    import ifbench_fixture
finally:
    sys.path.remove(str(FIXTURE_DIR))

BENCH = Path("/mnt/raid0/llm/cache/ifbench")
CORPUS = BENCH / "data/IFBench_test.jsonl"
NLTK_DATA = BENCH.with_name("ifbench-nltk")
EVAL_PYTHON = Path("/mnt/raid0/llm/venvs/ifbench-eval/bin/python")
SCHEMA = "epyc.benchmarks.cj6a_ifbench_ds41f.v1"
SETTINGS = {
    "temperature": 0.0,
    "seed": 20261031,
    "max_tokens": 4096,
    "chat_template_kwargs": {"enable_thinking": False},
}
RECOVERY = b'{"checkpoint_recovery":true}'


def request_response(url, model, prompt, timeout):
    payload = {
        **SETTINGS,
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    request = Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        content = json.load(response)["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("Completion content must be a string")
    return content


def append_bytes(stream, data):
    stream.write(data)
    stream.flush()
    os.fsync(stream.fileno())


@contextmanager
def open_checkpoint(path, prompts, identity):
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        raw = stream.read()
        lines = raw.split(b"\n")
        captured = {}
        for index, line in enumerate(lines):
            if not line.strip() or line == RECOVERY:
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                if index + 1 == len(lines):
                    append_bytes(stream, b"\n" + RECOVERY + b"\n")
                    break
                if lines[index + 1] == RECOVERY:
                    continue
                raise ValueError(f"Invalid checkpoint JSON at line {index + 1}") from None
            key = row["key"]
            if (key in captured or key not in prompts or row["prompt"] != prompts[key]
                    or row["generation"] != identity or not isinstance(row["response"], str)):
                raise ValueError(f"Duplicate or incompatible checkpoint row for key {key!r}")
            captured[key] = row
            if index + 1 == len(lines):
                append_bytes(stream, b"\n")
        yield stream, captured


def generate(args, selected, captured, stream, identity):
    start = time.monotonic()
    errors = 0
    pending = [row for row in selected if str(row["key"]) not in captured]
    done = len(selected) - len(pending)

    def complete(row):
        if args.dry_run:
            return f"IFBench mock response for key {row['key']}."
        return request_response(args.url, args.model, row["prompt"], args.timeout)

    def progress():
        print(f"{done}/{len(selected)} elapsed_s={time.monotonic() - start:.1f} "
              f"errors={errors}", file=sys.stderr, flush=True)

    if done or not pending:
        progress()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(complete, row): row for row in pending}
        for future in as_completed(futures):
            row = futures[future]
            key = str(row["key"])
            try:
                response = future.result()
            except Exception as exc:
                errors += 1
                print(f"key={key}: {exc}", file=sys.stderr, flush=True)
            else:
                record = {"key": key, "prompt": row["prompt"], "response": response,
                          "generation": identity}
                if stream is not None:
                    append_bytes(stream, (json.dumps(record) + "\n").encode())
                captured[key] = record
            done += 1
            if done % 10 == 0 or done == len(selected):
                progress()
    return errors


# The official evaluator's NLTK setup can try to download missing resources.
OFFLINE_EVAL = """
import runpy
import sys

def deny_network(event, args):
    if event == 'socket.__new__':
        raise RuntimeError('Network disabled for IFBench evaluation')

sys.addaudithook(deny_network)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""


def parse_scores(stdout):
    scores = {}
    mode = None
    for line in stdout.splitlines():
        heading = re.search(r"-eval_results_(strict|loose)\.jsonl Accuracy Scores:$", line)
        if heading:
            mode = heading[1]
        metric = re.fullmatch(r"(prompt|instruction)-level: (\S+)", line)
        if metric and mode:
            key = f"{metric[1]}_{mode}"
            value = float(metric[2])
            if key in scores or not 0 <= value <= 1:
                raise ValueError(f"Invalid evaluator accuracy for {key}")
            scores[key] = value
    if len(scores) != 4:
        raise ValueError("Official evaluator did not report all four accuracies")
    return scores


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def score(args, corpus, captured, responses_path):
    joined = ifbench_fixture.exact_response_join(
        corpus, [captured[str(row["key"])] for row in corpus],
    )
    write_jsonl(responses_path, joined)
    with tempfile.TemporaryDirectory(prefix="cj6a-ifbench-") as work:
        input_path = CORPUS
        if len(corpus) < 300:
            input_path = Path(work) / "mock-input.jsonl"
            write_jsonl(input_path, corpus)
        result = subprocess.run(
            ["nice", "-n", "19", "taskset", "-c", "38-39", str(args.eval_python.absolute()),
             "-c", OFFLINE_EVAL, str(BENCH / "run_eval.py"),
             "--input_data", str(input_path), "--input_response_data",
             str(responses_path.resolve()), "--output_dir", work],
            cwd=BENCH, env={**os.environ, "NLTK_DATA": str(NLTK_DATA),
                            "HIP_VISIBLE_DEVICES": "-1"},
            stdout=subprocess.PIPE, text=True, check=True,
        )
    return parse_scores(result.stdout)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8074/v1/chat/completions")
    parser.add_argument("--model", default="DS41F-1214")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--score-mock", action="store_true")
    parser.add_argument("--eval-python", type=Path, default=EVAL_PYTHON)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 300 or args.concurrency < 1 or args.timeout <= 0:
        parser.error("limit must be 1–300 and concurrency and timeout must be positive")
    if args.score_mock and not args.dry_run:
        parser.error("--score-mock requires --dry-run")
    responses_path = args.out.with_suffix(".responses.jsonl")
    paths = [args.out, responses_path, CORPUS]
    if args.checkpoint is not None:
        paths.append(args.checkpoint)
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error("receipt, responses, corpus and checkpoint paths must be distinct")

    corpus = ifbench_fixture.load_corpus(CORPUS)
    prompts = {str(row["key"]): row["prompt"] for row in corpus}
    selected = corpus[:args.limit]
    identity = {"model": args.model, "url": args.url, "dry_run": args.dry_run, **SETTINGS}
    checkpoint = (open_checkpoint(args.checkpoint, prompts, identity)
                  if args.checkpoint is not None else nullcontext((None, {})))
    with checkpoint as (stream, captured):
        errors = generate(args, selected, captured, stream, identity)
        receipt = {"schema": SCHEMA, "corpus_sha256": ifbench_fixture.CORPUS_SHA256,
                   "generation": identity, "requested": len(selected),
                   "captured": len(captured), "errors": errors, "scores": None}
        score_corpus = corpus if len(captured) == len(corpus) else selected
        if not errors and (len(captured) == len(corpus) or args.score_mock):
            receipt["scores"] = score(args, score_corpus, captured, responses_path)
            receipt["scored_prompts"] = len(score_corpus)
            receipt["responses"] = str(responses_path)
        args.out.write_text(json.dumps(receipt, separators=(",", ":")) + "\n",
                            encoding="utf-8")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
