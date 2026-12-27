"""Harvest local, attributable DS41F-1214 turns without running inference."""

import argparse
import csv
import gzip
import json
import mmap
import os
import random
import re
import sqlite3
import unicodedata
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

HOST = Path("/mnt/raid0/llm")
DUMP = HOST / "tmp/ds41f_dflash2_dump"
DATASET = "onpolicy_ds41f_1214.jsonl"
REPORT = "onpolicy_harvest_report.json"
ROOTS = tuple(HOST / name for name in (
    "epyc-orchestrator", "epyc-inference-research/data",
    "epyc-inference-research/artifacts", "epyc-inference-research/benchmarks",
    "epyc-root/data", "epyc-root/docs", "logs", "tmp", "data/eval",
    "views/epyc-orchestrator-main", "views/epyc-inference-research-main/data",
    "views/epyc-inference-research-main/artifacts",
    "views/epyc-inference-research-main/benchmarks",
    "views/epyc-root-main/data", "views/epyc-root-main/docs",
))
HF_TOKENIZER = HOST / "models/deepseek-ai/DeepSeek-V4.1-Flash/tokenizer.json"
# This file's 129280 token IDs, 127741 merges and split patterns were checked
# against the local 1214 AD-MXFP4 GGUF and its joyai-llm pretokenizer.
HF_TOKENIZER_SHA = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
FAMILY = r"(?:ds41f|deepseek[-_ ]v4[._-]1[-_ ]flash)"
TARGET = re.compile(rf"^{FAMILY}[-_ ]?1214\b", re.I)
OLD = re.compile(rf"(?<![a-z0-9])(?:{FAMILY}|ds41)[-_ ]?1017\b", re.I)
OTHER = re.compile(r"qwen|gemma|llama|(?<![a-z])glm|nemotron|mistral|ministral|laguna|lfm|hy3|gpt-[0-9]|claude-|deepseek-r1", re.I)
FAKE = re.compile(r"(?:^|[/_. -])(?:synthetic|fixture|mock|stub|simulated|dry[-_ ]?run)(?:$|[/_. -])", re.I)
ERROR = re.compile(r"^\s*(?:\[(?:error|failed)\]|(?:error|exception|traceback|http error)\s*:|"
                   r"(?:no response|request timed out|internal server error)\s*$)", re.I)
LOAD = re.compile(r"\bload_model:\s+loading model '([^']+)'")
MODEL_FIELDS = (
    "model", "model_id", "model_name", "model_path", "model_file", "model_registry",
    "gguf", "gguf_path", "target_model", "target_model_path", "target_gguf",
    "served_model", "served_model_name", "output_model", "generator_model",
    "model_version", "model_provenance",
)
METADATA = ("metadata", "meta", "config", "provenance", "server", "backend")
BRANCHES = (
    "records", "rows", "results", "result", "question_results", "transcripts",
    "samples", "generations", "outputs", "runs", "trials", "data", "t4_holdout",
    "detail_json", "payload", "event_data", "response_json", "transcript",
)
PROMPTS = ("prompt", "prompt_text", "input", "input_text", "question", "messages")
RESPONSES = ("response", "response_text", "completion", "completion_text",
             "generated_text", "output", "output_text", "answer_text", "content")
LOG_FIELDS = re.compile(r'"(?:' + "|".join(
    (*MODEL_FIELDS, *PROMPTS, *RESPONSES, "answer", "load_model")
) + r')"\s*:')
ROTATION = re.compile(r"\.\d+$")
JSON_FIELDS_BYTES = re.compile(LOG_FIELDS.pattern.encode())
TEXT_LOG_FIELDS = re.compile(LOG_FIELDS.pattern.encode().replace(rb"\s*:", rb"[ \t]*:")
                             + rb"|load_model:[ \t]+loading model")
TAP_EVENTS = "inference_tap_events.jsonl"
TAP_LOG = "inference_tap.log"
TAP_HEADER = re.compile(r"\[[^\]\n]+\] ROLE=(\S+) REQUEST=(\S+) PID=(\d+)\r?\n$")
TAP_RULE = "=" * 72 + "\n"
TAP_PROMPT_END = "-" * 72 + "\nRESPONSE:\n"
TAP_TIMINGS = re.compile(r"\n-{72}\nTIMINGS: (\d+) tokens in [^\n]+\n={72}\n$")


def suffix_of(path):
    raw = path.stem if path.suffix.lower() == ".gz" else path.name
    return Path(ROTATION.sub("", raw)).suffix.lower()
DATABASE = {".db", ".sqlite", ".sqlite3"}
SUFFIXES = DATABASE | {".json", ".jsonl", ".ndjson", ".log", ".out", ".txt",
                       ".csv", ".yaml", ".yml"}
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "tests",
             "testdata", "fixtures", "site-packages", ".ruff_cache", ".pytest_cache"}
SKIP_FILES = {"CLAUDE.md", "AGENTS.md", "OPERATING_CONSTRAINTS.md",
              "SESSION_LIFECYCLE.md", "BUS_PROTOCOL.md", DATASET, REPORT}
REASONS = ("1017", "other_model", "ambiguous", "text_less", "synthetic", "unreadable")


def unpack(value):
    """Decode JSON-encoded SQLite payloads and serialized chat columns."""
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def mapping(value):
    return value if isinstance(value, dict) else {}


def identity(value):
    if not isinstance(value, str):
        return None
    if OLD.search(value) or value.strip() == "1017":
        return "1017"
    # Check the model name, rather than a parent component like llama.cpp.
    parts = value.strip().rstrip("/").split("/")
    if OTHER.search(parts[-1]):
        return "other_model"
    if TARGET.match(parts[-1]) or value.strip() == "1214":
        return "target"
    if value.strip().casefold() not in {
        "", "local", "default", "dynamic-model", "unknown", "none", "auto", "null",
    }:
        return "ambiguous"
    return None


@dataclass(frozen=True)
class Evidence:
    label: str
    value: str
    rank: int


def evidence(row, location, rank):
    scopes = [(row, location)]
    scopes.extend((mapping(row.get(key)), f"{location}.{key}") for key in METADATA)
    found = []
    for scope, label in scopes:
        for key in MODEL_FIELDS:
            value = scope.get(key)
            if isinstance(value, dict):
                value = value.get("path") or value.get("model_path") or value.get("id")
            if key in {"model", "model_id", "model_version"} and type(value) is int:
                value = str(value)
            if identity(value):
                found.append(Evidence(f"{label}.{key}", value, rank))
    return tuple(found)


def synthetic(row):
    for scope in (row, *(mapping(row.get(key)) for key in METADATA)):
        for key in ("synthetic", "is_synthetic", "mock", "simulated", "dry_run", "fixture"):
            if scope.get(key) in (True, 1, "true", "1", "yes"):
                return True
        for key in ("source", "source_kind", "origin", "mode", "dataset_type", "schema"):
            value = scope.get(key)
            if isinstance(value, str) and FAKE.search(value):
                return True
    return False


def errored(row):
    return bool(row.get("error") or row.get("infra_failed") or row.get("success") is False
                or str(row.get("status", "")).lower() in {"error", "failed", "exception"}
                or row.get("outcome") in ("error", "failed", "exception")
                or row.get("finish_reason") in ("error", "exception"))


def content(value):
    if isinstance(value, str) and value.strip():
        return value
    if isinstance(value, list) and value:
        if all(isinstance(part, dict) and part.get("type") in {"text", "input_text", "output_text"}
               and isinstance(part.get("text"), str) for part in value):
            return content("".join(part["text"] for part in value))
    return None


def messages_text(messages):
    if not isinstance(messages, list) or not messages:
        return None
    # Preserve the structure of tool and multimodal turns, including tool call IDs.
    if not all(isinstance(msg, dict) and isinstance(msg.get("role"), str) for msg in messages):
        return None
    if len(messages) == 1 and set(messages[0]) == {"role", "content"}:
        if messages[0]["role"] == "user":
            return content(messages[0]["content"])
    return json.dumps(messages, ensure_ascii=False, sort_keys=True)


def assistant_text(row):
    if errored(row):
        return None
    body = next((text for key in ("content", "text", *RESPONSES)
                 if (text := content(row.get(key)))), None)
    if body and ERROR.match(body):
        return None
    reasoning = content(row.get("reasoning_content")) or content(row.get("reasoning"))
    if reasoning:
        return f"<think>\n{reasoning}\n</think>\n{body or ''}"
    return body


def turns(row):
    request = mapping(unpack(row.get("request"))) or row
    if errored(request):
        return
    messages = unpack(request.get("messages"))
    prompt = next((text for key in PROMPTS[:-1] if (text := content(request.get(key)))), None)
    if not prompt:
        has_separate_response = any(row.get(key) for key in (*RESPONSES, "choices"))
        if (not has_separate_response and isinstance(messages, list) and messages
                and mapping(messages[-1]).get("role") == "assistant"):
            prompt = messages_text(messages[:-1])
            msg = messages[-1]
            if prompt and (reply := assistant_text(msg)):
                yield prompt, reply, msg
            return
        prompt = messages_text(messages)
    if not prompt:
        return
    response_obj = next((item for key in ("response", "completion", "result", "output")
                         if (item := mapping(unpack(row.get(key))))), row)
    if errored(response_obj):
        return
    choices = response_obj.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            choice = mapping(choice)
            msg = mapping(choice.get("message")) or choice
            if not errored(choice) and (reply := assistant_text(msg)):
                yield prompt, reply, (response_obj, choice, msg)
        return
    reply = None
    if response_obj is not row:
        reply = assistant_text(response_obj)
    if not reply:
        for key in RESPONSES:
            if (reply := content(row.get(key))):
                break
    if not reply and row.get("row_type") == "question_result":
        reply = content(row.get("answer"))
    if reply and not ERROR.match(reply):
        yield prompt, reply, response_obj


def sql_values(path):
    def quoted(name):
        return '"' + name.replace('"', '""') + '"'

    # Immutable snapshots keep SQLite from creating or changing any sidecars.
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        tables = db.execute("SELECT name FROM sqlite_schema WHERE type='table' ORDER BY name")
        for (table,) in tables:
            cols = {r[1] for r in db.execute(f"PRAGMA table_info({quoted(table)})")}
            if cols.intersection(BRANCHES + ("request",)) or (
                cols.intersection(PROMPTS) and cols.intersection(RESPONSES + ("choices",))
            ):
                query = f"SELECT * FROM {quoted(table)}"
            elif model_cols := sorted(cols.intersection(MODEL_FIELDS)):
                selected = ", ".join(map(quoted, model_cols))
                query = f"SELECT DISTINCT {selected} FROM {quoted(table)} ORDER BY {selected}"
            else:
                continue
            for index, row in enumerate(db.execute(query), 1):
                yield f"{table}[{index}]", dict(row)


def native_log_candidates(path):
    """Scan ordinary large logs in the regex engine, skipping irrelevant lines."""
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_size == 0:
            return
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            start = 0
            line_no = 1
            offset = 0
            while match := TEXT_LOG_FIELDS.search(data, offset):
                line_start = data.rfind(b"\n", offset, match.start()) + 1
                if line_start == 0:
                    line_start = offset
                # Count in chunks to avoid materializing giant gaps in the file.
                while start < line_start:
                    end = min(start + (1 << 20), line_start)
                    line_no += data[start:end].count(b"\n")
                    start = end
                line_end = data.find(b"\n", match.end())
                offset = len(data) if line_end < 0 else line_end + 1
                yield line_no, data[line_start:offset].decode("utf-8-sig", errors="replace")


def log_values(lines):
    for index, line in lines:
        line = line.lstrip()
        if line.startswith(("{", "[")) and LOG_FIELDS.search(line):
            row = unpack(line)
            if isinstance(row, (dict, list)):
                yield str(index), row
        elif "load_model:" in line and (match := LOAD.search(line)):
            yield str(index), {"model_path": match[1]}


def file_values(path):
    suffix = suffix_of(path)
    if suffix in DATABASE and path.suffix.lower() != ".gz":
        yield from sql_values(path)
        return
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    if (suffix in {".jsonl", ".ndjson", ".log", ".out", ".txt"} and opener is open
            and path.stat().st_size >= 1 << 20):
        yield from log_values(native_log_candidates(path))
        return
    if suffix == ".json" and opener is open and path.stat().st_size >= 16 << 20:
        # Large tensor dumps and profiler artifacts have no transcript fields.
        with path.open("rb") as binary, mmap.mmap(binary.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if not JSON_FIELDS_BYTES.search(data):
                return
    with opener(path, "rt", encoding="utf-8-sig", errors="replace", newline="") as stream:
        if suffix == ".json":
            yield "$", json.load(stream)
        elif suffix in {".yaml", ".yml"}:
            import yaml

            try:
                yield "$", yaml.load(stream, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
            except yaml.YAMLError as exc:
                raise ValueError(f"Invalid YAML: {exc}") from exc
        elif suffix == ".csv":
            reader = csv.DictReader(stream)
            fields = set(reader.fieldnames or ())
            if fields.intersection((*PROMPTS, *MODEL_FIELDS, *BRANCHES, "request")):
                for index, row in enumerate(reader, 2):
                    yield str(index), row
        else:
            yield from log_values(enumerate(stream, 1))


def source_kind(path, row):
    batch = row.get("batch_id", "")
    if isinstance(batch, str) and batch.startswith("evaltower-T"):
        return "t4" if batch.startswith("evaltower-T4-") else "eval"
    if path.name.startswith(TAP_EVENTS) or path.name == TAP_LOG:
        return "autopilot" if row.get("trial_id") is not None else "orch"
    name = "/".join(path.parts).lower()
    if path.parent.name == HOLDOUT or re.search(r"(?:^|[/_.-])t4(?:v?\d|[/_.-])", name):
        return "t4"
    if "eval" in name:
        return "eval"
    if "autopilot" in name:
        return "autopilot"
    if "bench" in name or "epyc-inference-research" in name:
        return "bench"
    return "orch"


def discover(roots, issues, output_dir):
    seen = set()
    for root in roots:
        if not root.is_dir():
            issues["missing_roots"].append(str(root))
            continue
        def walk_error(exc):
            issues["unreadable_paths"].append(str(exc.filename))

        for folder, dirs, names in os.walk(root, onerror=walk_error):
            folder = Path(folder)
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS
                             and folder / d not in {DUMP, output_dir})
            if folder in {DUMP, output_dir}:
                dirs.clear()
                continue
            for name in sorted(names):
                path = folder / name
                if suffix_of(path) not in SUFFIXES or name in SKIP_FILES or path.is_symlink():
                    continue
                if path not in seen and path.is_file():
                    seen.add(path)
                    yield path


def model_decision(proofs):
    categories = {identity(proof.value) for proof in proofs}
    for category in ("1017", "other_model", "ambiguous"):
        if category in categories:
            return category, None
    if "target" in categories:
        return "target", max(proofs, key=lambda p: (p.rank, len(p.value)))
    return "ambiguous", None


def read_config(path):
    try:
        return mapping(next(file_values(path))[1])
    except (OSError, ValueError, StopIteration):
        return {}


def sidecar_bindings(path, row, configs):
    # A config must name the artifact, share a run/trial ID, or describe the
    # conventional result file of a single run in this directory.
    for config_path, cfg in configs:
        metadata = mapping(cfg.get("metadata")) or mapping(cfg.get("meta"))
        names = [obj.get(key) for obj in (cfg, metadata)
                 for key in ("output_file", "transcript_file", "results_file", "artifact_file")]
        named = any(isinstance(name, str) and
                    (config_path.parent / name) == path for name in names)
        matched_id = any(row.get(key) is not None and row[key] == obj.get(key)
                         for obj in (cfg, metadata)
                         for key in ("run_id", "trial_id", "eval_batch_id"))
        conventional = not any(names) and not any(
            cfg.get(key) or metadata.get(key) for key in ("run_id", "trial_id", "eval_batch_id")
        ) and path.name in {
            "output.jsonl", "results.jsonl", "results.json", "transcripts.jsonl", "output.json",
            "question_results.jsonl",
        }
        if not (named or matched_id or conventional):
            continue
        if synthetic(cfg):
            yield "synthetic"
            continue
        yield from evidence(cfg, str(config_path), 1)
        result = mapping(row.get("result"))
        route = result.get("route") or row.get("output_role") or row.get("route") or row.get("role")
        details = mapping(result.get("details")) or mapping(row.get("details"))
        history = details.get("role_history")
        port = mapping(row.get("server")).get("port") or row.get("port")
        for key, selected in (("roles", route), ("ports", port)):
            if selected is None or (key == "roles" and history and history != [route]):
                continue
            label = f"{config_path}.{key}[{selected}]"
            model = mapping(cfg.get(key)).get(str(selected))
            if isinstance(model, str):
                yield from evidence({"model": model}, label, 2)
            else:
                yield from evidence(mapping(model), label, 2)


def walk_rows(value, location, inherited=()):
    if isinstance(value, list):
        for index, row in enumerate(value):
            yield from walk_rows(row, f"{location}[{index}]", inherited)
    elif isinstance(value, dict):
        proofs = inherited + evidence(value, location, 3)
        if synthetic(value):
            yield value, location, proofs, "synthetic"
            return
        if errored(value):
            yield value, location, proofs, "text_less"
            return
        yield value, location, proofs, None
        # A structured response is handled with its request in turns().
        for key in BRANCHES:
            child = unpack(value.get(key))
            if isinstance(child, (dict, list)):
                yield from walk_rows(child, f"{location}.{key}", proofs)


HOLDOUT = "s1_ds41f_iq1m_run"
HOLDOUT_RUNS = {
    "result_arm1_native.json": ("arm1_native", "arm1_native"),
    "result_arm2_iq1m_q5k_engram.json": ("arm2_iq1m_q5k_engram", "arm2_iq1m_q5k"),
    "result_arm3_iq1m_iq4nl_engram.json": ("arm3_iq1m_iq4nl_engram", "arm3_iq1m_iq4nl"),
}


def holdout_records(path, document):
    """Join the T4 runner's recorded item IDs and content to its exact prompt pack."""
    if path.parent.name != HOLDOUT or path.name not in HOLDOUT_RUNS:
        return
    arm, tag = HOLDOUT_RUNS[path.name]
    holdout = mapping(document.get("t4_holdout"))
    if document.get("arm") != arm or holdout.get("arm") != arm or holdout.get("tag") != tag:
        return
    pack_path = path.with_name("prompts_t4_holdout.json")
    pack = read_config(pack_path)
    if pack.get("suite") != "DS41F-1214-T4-Holdout-16" or synthetic(pack):
        return
    server = path.with_name(f"srv_{tag}.log")
    loaded = set()
    ready = False
    if not server.is_file() or server.is_symlink():
        return
    with server.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if match := LOAD.search(line):
                loaded.add(match[1])
            if "llama_server: model loaded" in line:
                ready = True
    if not ready or len(loaded) != 1:
        return
    model = next(iter(loaded))
    for row in holdout.get("rows", []):
        if not isinstance(row, dict):
            continue
        group, item_id = row.get("group"), row.get("id")
        group_rows = pack.get(group)
        if not isinstance(group_rows, list):
            continue
        matches = [it for it in group_rows if mapping(it).get("id") == item_id]
        if len(matches) == 1 and (reply := assistant_text(row)):
            proof = f"{server} load_model (arm {arm}); {pack_path} {group}/{item_id}"
            yield {**row, "prompt": matches[0].get("prompt"), "response": reply}, (
                Evidence(proof, model, 2),
            )


def open_tokenizer(path):
    if path is None:
        if not HF_TOKENIZER.is_file() or sha256(HF_TOKENIZER.read_bytes()).hexdigest() != HF_TOKENIZER_SHA:
            return None, "No verified local tokenizer; ceil(chars / 4)"
        path = HF_TOKENIZER
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None, "tokenizers unavailable; ceil(chars / 4)"
    try:
        tokenizer = Tokenizer.from_file(str(path))
    except (OSError, ValueError, RuntimeError) as exc:
        return None, f"Could not load {path}: {exc}; ceil(chars / 4)"
    return tokenizer, f"Hugging Face tokenizers, {path}, add_special_tokens=False"


DEFAULT_DS41F_TEMPLATE = Path("/mnt/raid0/llm/models/chat-templates/deepseek-v41-flash-epyc-v2.jinja")
BOS, EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
USER_TOK, ASSISTANT_TOK = "<｜User｜>", "<｜Assistant｜>"
TEMPLATE_NAME = "deepseek-v41-flash-epyc-v2"
HOLDOUT_SPLIT_SEED = 42
BOILERPLATE = re.compile(
    r"^\s*##\s*learned routing skills\b.*?(?:\n\s*(?:---+|##\s*(?:user|question|prompt|task)\b[^\n]*|(?:user )?(?:question|prompt|task)\s*:)\s*\n?|\n\s*\n)",
    re.I | re.S)


def _native_prefix(prompt, system_prompt, thinking, template_path):
    """Native control-token prompt prefix ending at the Assistant boundary (+ think marker)."""
    path = Path(template_path) if template_path else None
    if path is not None and path.is_file():
        try:
            import jinja2
            env = jinja2.Environment(undefined=jinja2.Undefined, keep_trailing_newline=True)
            env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
            messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [
                {"role": "user", "content": prompt}]
            out = env.from_string(path.read_text(encoding="utf-8")).render(
                messages=messages, add_generation_prompt=True, enable_thinking=bool(thinking),
                bos_token=BOS, eos_token=EOS)
            if out.startswith(BOS) and out.rstrip().endswith(("<think>", "</think>")):
                return out
        except Exception:  # noqa: BLE001 - any template failure falls back to exact native tokens
            pass
    return (BOS + (system_prompt or "") + USER_TOK + prompt + ASSISTANT_TOK
            + ("<think>" if thinking else "</think>"))


def render_ds41f_v2_turn(prompt, response, *, system_prompt="", thinking=False,
                         template_path=DEFAULT_DS41F_TEMPLATE):
    """Return (prompt_prefix_text, assistant_text, full_text) in native DeepSeek control tokens."""
    prefix = _native_prefix(prompt, system_prompt, thinking, template_path)
    assistant = response + EOS
    return prefix, assistant, prefix + assistant

_SKILLS_HEAD = re.compile(r"^\s*##\s*learned routing skills\b", re.I)
_APPLY_WHEN = re.compile(r"\*apply when\*:[^\n]*(?:\n|\Z)", re.I)


def strip_boilerplate(text):
    """Remove a leading '## Learned Routing Skills' preamble (marker-delimited or section/bullet style)."""
    if not _SKILLS_HEAD.match(text):
        return text
    stripped = BOILERPLATE.sub("", text, count=1)
    matches = list(_APPLY_WHEN.finditer(text))
    if matches:
        rest = re.sub(r"^\s*---+\s*", "", text[matches[-1].end():])
        if rest.strip():
            return rest
    return stripped


TRAILING_INSTRUCTIONS = re.compile(r"\s*output only the exact requested value.*\Z", re.I | re.S)


def canonical_prompt_family_id(prompt):
    text = unicodedata.normalize("NFKC", prompt if isinstance(prompt, str) else json.dumps(prompt, sort_keys=True))
    text = strip_boilerplate(text)
    text = TRAILING_INSTRUCTIONS.sub("", text)
    text = re.sub(r"[^\w\s]", " ", text.casefold())
    text = " ".join(text.split())
    return "fam_" + sha256(text.encode()).hexdigest()[:16]


def _row_family(row):
    return row.get("family_id") or canonical_prompt_family_id(row.get("prompt", ""))


def deduplicate_by_prompt_family(rows, max_per_family=1):
    seen, out = Counter(), []
    for row in rows:
        fam = _row_family(row)
        if seen[fam] < max_per_family:
            seen[fam] += 1
            out.append({**row, "family_id": fam})
    return out


def filter_holdout_exclusions(rows, holdout_ids_or_prompts):
    """Drop T4 holdout items (matched by id, prompt text, or canonical family) from train/val."""
    ids, fams = set(), set()
    for item in holdout_ids_or_prompts or ():
        item = str(item)
        ids.add(item)
        fams.add(canonical_prompt_family_id(item))
    return [r for r in rows if r.get("id") not in ids and _row_family(r) not in fams
            and r.get("family_id") not in ids]


def _windows(words, window, mask=None):
    """Distinct `window`-grams; with a mask only windows whose positions are all supervised (mask==1)."""
    words = list(words)
    if mask is not None:
        mask = [int(x) for x in (mask.tolist() if hasattr(mask, "tolist") else mask)]
        if len(mask) != len(words):
            raise ValueError("mask length != sequence length")
        if all(mask):
            mask = None
    return {tuple(words[i:i + window]) for i in range(len(words) - window + 1)
            if mask is None or all(mask[i:i + window])}


def check_token_window_leakage(train_token_seqs, val_token_seqs, window=7, train_masks=None, val_masks=None):
    """Return verbatim `window`-grams shared by train and val (empty == no leak).

    Optional per-sequence loss masks restrict the check to fully supervised windows."""
    train = set()
    for i, seq in enumerate(train_token_seqs):
        train |= _windows(seq, window, train_masks[i] if train_masks is not None else None)
    leaks = set()
    for i, seq in enumerate(val_token_seqs):
        leaks |= _windows(seq, window, val_masks[i] if val_masks is not None else None) & train
    return leaks


def assign_family_splits(rows, val_fraction=0.10, seed=42, leak_window=7):
    """Split strictly by family_id with 0 verbatim supervised (assistant) 7-word window leaks."""
    rows = [{**r, "family_id": _row_family(r)} for r in rows]
    fams = sorted({r["family_id"] for r in rows})
    random.Random(seed).shuffle(fams)
    target_val = int(round(len(fams) * val_fraction))

    def words(r):
        # Supervised assistant tokens only (matches Stage-1B/Stage-2 loss_mask==1 leak gate)
        resp = r.get("response") or r.get("assistant_text", "")
        if not isinstance(resp, str):
            resp = json.dumps(resp, sort_keys=True)
        return resp.split()

    by_fam = {}
    fam_wins = {}
    for r in rows:
        by_fam.setdefault(r["family_id"], []).append(words(r))
    for f, seqs in by_fam.items():
        fam_wins[f] = {w for s in seqs for w in _windows(s, leak_window)}

    # Greedy leak-free selection: start with initial shuffled candidates, evict collisions, and backfill
    val = set(fams[:target_val])
    while val:
        train_w = {w for f in fams if f not in val for w in fam_wins[f]}
        bad = {f for f in val if fam_wins[f] & train_w}
        if not bad:
            break
        val -= bad
    if len(val) < target_val:
        # Try non-colliding candidates from the rest of the shuffled pool (keeping 0 overlap with remaining train)
        candidates = [f for f in fams[target_val:] if f not in val]
        # Precompute window frequency across all families: any window appearing in >=2 families cannot cross train/val
        win_freq: dict[tuple[str, ...], int] = {}
        for ws in fam_wins.values():
            for w in ws:
                win_freq[w] = win_freq.get(w, 0) + 1
        for f in candidates:
            if len(val) >= target_val:
                break
            if all(win_freq[w] == 1 for w in fam_wins[f]):
                val.add(f)

    for r in rows:
        r["split"] = "val" if r["family_id"] in val else "train"
    tr = [words(r) for r in rows if r["split"] == "train"]
    va = [words(r) for r in rows if r["split"] == "val"]
    if check_token_window_leakage(tr, va, leak_window):
        raise ValueError("unavoidable train/val token-window leakage")
    return rows


def make_record(path, prompt, response, proof, digest, tokenizer, kind,
                *, template_path=None, system_prompt="", thinking=False):
    template_path = template_path or DEFAULT_DS41F_TEMPLATE
    prefix, assistant, text = render_ds41f_v2_turn(
        prompt, response, system_prompt=system_prompt, thinking=thinking, template_path=template_path)
    return {
        "id": digest[:16], "source_file": str(path), "source_kind": kind,
        "model_provenance": f"{proof.label} = {proof.value}",
        "prompt": prompt, "response": response, "text": text,
        "prompt_prefix_text": prefix, "assistant_text": assistant,
        "template_name": TEMPLATE_NAME, "family_id": canonical_prompt_family_id(prompt),
        "char_len": len(text), "est_tokens": (len(text) + 3) // 4,
        "exact_tokens": len(tokenizer.encode(text, add_special_tokens=False).ids)
        if tokenizer is not None else None,
    }


def serving_receipts(paths, issues):
    """Index captured backend identities by the exact inference request ID."""
    receipts = {}
    for path in paths:
        try:
            for location, row in file_values(path):
                if not isinstance(row, dict):
                    continue
                caller, server = mapping(row.get("caller")), mapping(row.get("server"))
                request_id = caller.get("request_id")
                if not isinstance(request_id, str) or row.get("schema") != "epyc.orchestrator.serving_call.v1":
                    continue
                proofs = evidence(row, f"{path}:{location} request_id={request_id}", 5)
                if not proofs:
                    continue
                result = mapping(row.get("result"))
                pid = mapping(row.get("provenance")).get("pid")
                port = server.get("port") or caller.get("port")
                role = caller.get("role") or row.get("role")
                success = (row.get("outcome") == "ok" and result.get("success") is True
                           and not errored(result) and not synthetic(row))
                receipt = (proofs, pid, port, role, success, result.get("tokens_generated"),
                           caller.get("batch_id"), caller.get("source"))
                receipts.setdefault(request_id, []).append(receipt)
        except (OSError, ValueError) as exc:
            issues["unreadable_paths"].append(f"{path}: {exc}")
    return receipts


def matching_tap_receipts(receipts, row):
    request = row.get("request_id")
    role, pid, port = (row.get(key) for key in ("role", "pid", "port"))
    matches = [
        r for r in receipts.get(request, ())
        if pid is not None and r[1] == pid and role and r[3] == role
        and (port is None or r[2] == port)
    ]
    proofs = tuple(proof for r in matches for proof in r[0])
    success = bool(matches) and all(r[4] and r[2] is not None for r in matches)
    tokens = {r[5] for r in matches if type(r[5]) is int and r[5] > 0}
    batch = next((r[6] for r in matches if r[6]), row.get("batch_id"))
    return proofs, success, tokens, batch


def tap_rotation(path):
    name = path.name.removesuffix(".gz")
    return -int(name.rsplit(".", 1)[-1]) if ROTATION.search(name) else 0


def tap_records(event_files, receipts, issues):
    """Assemble complete structured tap streams without mixing concurrent calls."""
    active = {}
    provable = {rid.encode() for rid, calls in receipts.items()
                if any(model_decision(r[0])[0] == "target" for r in calls)}
    request_pattern = re.compile(rb'"request_id"\s*:\s*"([^"]+)"')
    for path in sorted(event_files, key=lambda p: (p.parent, tap_rotation(p), p.name)):
        opener = gzip.open if path.suffix.lower() == ".gz" else open
        try:
            with opener(path, "rb") as stream:
                for index, line in enumerate(stream, 1):
                    match = request_pattern.search(line)
                    if not match or match[1] not in provable:
                        continue
                    row = unpack(line.decode("utf-8", errors="replace"))
                    if not isinstance(row, dict):
                        continue
                    rid, event = match[1], row.get("event")
                    key = (path.parent, rid)
                    if event == "start":
                        if key in active:
                            active[key]["invalid"] = True
                            continue
                        prompt = content(row.get("prompt"))
                        if prompt is None or row.get("prompt_truncated") is not False:
                            issues["tap_discarded"]["missing_or_truncated_prompt"] += 1
                            continue
                        if row.get("prompt_len") != len(prompt):
                            issues["tap_discarded"]["missing_or_truncated_prompt"] += 1
                            continue
                        active[key] = {"start": row, "path": path, "line": index,
                                       "chunks": [], "response": None, "tokens": None,
                                       "invalid": synthetic(row)}
                        continue
                    entry = active.get(key)
                    if entry is None:
                        continue
                    if any(row.get(k) != entry["start"].get(k) for k in ("request_id", "pid", "role")):
                        entry["invalid"] = True
                    start_port = entry["start"].get("port")
                    if start_port is not None and row.get("port") not in (None, start_port):
                        entry["invalid"] = True
                    if errored(row) or synthetic(row) or event == "error":
                        entry["invalid"] = True
                    if event in ("chunk", "response"):
                        value = row.get("text")
                        if not isinstance(value, str) or row.get("text_len") != len(value):
                            entry["invalid"] = True
                        elif event == "chunk":
                            entry["chunks"].append(value)
                        elif entry["response"] is None:
                            entry["response"] = value
                        else:
                            entry["invalid"] = True
                    if event == "timings":
                        entry["tokens"] = row.get("tokens")
                    if event != "end":
                        continue
                    del active[key]
                    proofs, success, tokens, batch = matching_tap_receipts(receipts, row)
                    if (entry["invalid"] or not success or row.get("port") is None
                            or len(tokens) != 1 or entry["tokens"] not in tokens):
                        issues["tap_discarded"]["incomplete_or_mismatched"] += 1
                        continue
                    joined = "".join(entry["chunks"])
                    response = entry["response"] if entry["response"] is not None else joined
                    if (joined and joined != response) or not response or ERROR.match(response):
                        issues["tap_discarded"]["empty_or_conflicting_output"] += 1
                        continue
                    yield entry["path"], {
                        **entry["start"], "response": response, "batch_id": batch,
                    }, proofs
        except (OSError, ValueError) as exc:
            issues["unreadable_paths"].append(f"{path}: {exc}")
    issues["tap_discarded"]["incomplete_or_mismatched"] += len(active)


def legacy_tap_records(path, receipts, issues):
    """Use only isolated, fully framed sections of the older concurrent text tap."""
    header = None
    depth = 0
    candidate = None
    pieces = []
    previous = ""
    with path.open(encoding="utf-8", errors="replace", newline="") as stream:
        for line in stream:
            if match := TAP_HEADER.fullmatch(line):
                depth += 1
                header = None
                candidate = None
                pieces.clear()
                if depth == 1 and previous == TAP_RULE:
                    role, rid, pid = match.groups()
                    header = {"role": role, "request_id": rid, "pid": int(pid)}
                    proofs, success, tokens, batch = matching_tap_receipts(receipts, header)
                    if success and len(tokens) == 1 and model_decision(proofs)[0] == "target":
                        candidate = (proofs, tokens, batch)
            elif line == TAP_RULE and previous.startswith("TIMINGS: "):
                depth = max(0, depth - 1)
                if candidate is not None and depth == 0:
                    proofs, tokens, batch = candidate
                    block = "".join(pieces) + line
                    timing = TAP_TIMINGS.search(block)
                    head, marker, body = block[:timing.start() if timing else 0].partition(TAP_PROMPT_END)
                    if (timing and int(timing[1]) in tokens and marker and head.endswith("\n")
                            and head.startswith("-" * 72 + "\nPROMPT:\n")
                            and not re.search(r"\.\.\. \[\d+ chars truncated\]", head)
                            and TAP_PROMPT_END not in body and "TOOL_CALLS_JSON:" not in body):
                        prompt = head.removeprefix("-" * 72 + "\nPROMPT:\n")[:-1]
                        yield path, {**header, "prompt": prompt, "response": body, "batch_id": batch}, proofs
                    else:
                        issues["tap_discarded"]["legacy_invalid_section"] += 1
                candidate = None
                pieces.clear()
            elif candidate is not None:
                pieces.append(line)
            previous = line


def harvest(roots, output_dir, tokenizer=None, tokenizer_note="ceil(chars / 4)"):
    output_dir = Path(output_dir).absolute()
    roots = tuple(Path(root).absolute() for root in roots)
    issues = {"missing_roots": [], "unreadable_paths": [], "sqlite_wal_present": [],
              "tap_discarded": Counter()}
    rejected, mixed, source_counts, kinds = Counter(), Counter(), Counter(), Counter()
    retained = {}
    configs_by_dir = {}
    inspected = 0

    paths = list(discover(roots, issues, output_dir))
    tap_sources = [p for p in paths if p.name.startswith(TAP_EVENTS) or p.name == TAP_LOG]
    receipts = serving_receipts([p for p in paths if p.name.startswith("serving_calls.")
                                 and suffix_of(p) in {".jsonl", ".ndjson"}], issues) if tap_sources else {}
    recovered_taps = {}
    for path, row, proofs in tap_records([p for p in tap_sources if p.name != TAP_LOG], receipts, issues):
        recovered_taps.setdefault(path, []).append((row, proofs))
    structured_ids = {row["request_id"] for entries in recovered_taps.values() for row, _ in entries}
    for path in tap_sources:
        if path.name != TAP_LOG:
            continue
        try:
            for _, row, proofs in legacy_tap_records(path, receipts, issues):
                if row["request_id"] not in structured_ids:
                    recovered_taps.setdefault(path, []).append((row, proofs))
        except (OSError, ValueError) as exc:
            issues["unreadable_paths"].append(f"{path}: {exc}")

    for path in paths:
        inspected += 1
        reasons = set()
        has_turn = False
        if OLD.search(str(path)) and not re.search(rf"{FAMILY}[-_ ]?1214\b", str(path), re.I):
            rejected["1017"] += 1
            continue
        if FAKE.search(str(path)) or path.name.startswith("test_"):
            rejected["synthetic"] += 1
            continue
        if path.suffix in DATABASE and path.with_name(path.name + "-wal").is_file():
            issues["sqlite_wal_present"].append(str(path))
        if path.parent not in configs_by_dir:
            configs_by_dir[path.parent] = [
                (p, read_config(p)) for name in ("config", "metadata", "run_config", "manifest")
                for ext in (".json", ".yaml", ".yml")
                if (p := path.parent / (name + ext)).is_file() and not p.is_symlink()
            ]
        configs = configs_by_dir[path.parent]

        def accept(row, location, proofs, blocked):
            nonlocal has_turn
            bindings = tuple(sidecar_bindings(path, row, configs))
            request = mapping(unpack(row.get("request")))
            if blocked == "synthetic" or "synthetic" in bindings or synthetic(request):
                reasons.add("synthetic")
                return
            proofs += bindings
            proofs += tuple(p for p in evidence(request, f"{location}.request", 0)
                            if identity(p.value) in {"1017", "other_model"})
            category, _ = model_decision(proofs)
            if category in ("1017", "other_model"):
                reasons.add(category)
            if blocked:
                return
            for prompt, response, response_obj in turns(row):
                scopes = response_obj if isinstance(response_obj, tuple) else (response_obj,)
                if any(synthetic(scope) for scope in scopes):
                    reasons.add("synthetic")
                    continue
                output_proofs = tuple(p for scope in scopes if scope is not row
                                      for p in evidence(scope, f"{location}.response", 4))
                category, proof = model_decision(proofs + output_proofs)
                if proof is None:
                    reasons.add(category)
                    continue
                has_turn = True
                digest = sha256(json.dumps([prompt, response], ensure_ascii=True).encode()).hexdigest()
                previous = retained.get(digest)
                if previous is None or proof.rank > previous[0]:
                    retained[digest] = (proof.rank, path, prompt, response, proof, source_kind(path, row))

        try:
            batches = {}
            for row, proofs in recovered_taps.get(path, ()):
                accept(row, f"{path} request_id={row['request_id']}", proofs, None)
            documents = () if path in tap_sources else file_values(path)
            for location, document in documents:
                location = f"{path}:{location}"
                batch_id = mapping(document).get("eval_batch_id")
                inherited, batch_fake = (), False
                if isinstance(batch_id, str):
                    if document.get("row_type") == "batch_start":
                        batches[batch_id] = (evidence(document, location, 2), synthetic(document))
                    inherited, batch_fake = batches.get(batch_id, ((), False))
                for row, label, proofs, blocked in walk_rows(document, location, inherited):
                    if batch_fake:
                        blocked = "synthetic"
                    accept(row, label, proofs, blocked)
                if isinstance(document, dict):
                    for row, proofs in holdout_records(path, document):
                        supplied = proofs + evidence(row, location, 3)
                        accept(row, location, supplied, None if not errored(row) else "text_less")
        except (OSError, ValueError, sqlite3.Error, RecursionError) as exc:
            reasons.add("unreadable")
            issues["unreadable_paths"].append(f"{path}: {exc}")
        if has_turn:
            mixed.update(reasons)
        else:
            rejected.update(reasons or {"text_less"})

    output_dir.mkdir(parents=True, exist_ok=True)
    histogram = dict.fromkeys(("<256", "256-1024", "1024-4096", ">=4096"), 0)
    checksum = sha256()
    est_total = exact_total = prompt_chars = response_chars = 0
    with open_output(output_dir / DATASET) as stream:
        for digest, (_, path, prompt, response, proof, kind) in retained.items():
            record = make_record(path, prompt, response, proof, digest, tokenizer, kind)
            line = (json.dumps(record, ensure_ascii=True) + "\n").encode()
            stream.write(line)
            checksum.update(line)
            source_counts[str(path)] += 1
            kinds[record["source_kind"]] += 1
            prompt_chars += len(prompt)
            response_chars += len(response)
            estimate = record["est_tokens"]
            est_total += estimate
            exact_total += record["exact_tokens"] or 0
            bucket = next((label for limit, label in
                           ((256, "<256"), (1024, "256-1024"), (4096, "1024-4096"))
                           if estimate < limit), ">=4096")
            histogram[bucket] += 1
    count = len(retained)
    report = {
        "total_sequences": count, "total_est_tokens": est_total,
        "total_exact_tokens": exact_total if tokenizer is not None else None,
        "total_prompt_chars": prompt_chars, "total_response_chars": response_chars,
        "tokenizer": tokenizer_note, "per_source_counts": dict(source_counts),
        "per_source_kind_counts": dict(kinds),
        "rejected_sources_summary": {reason: rejected[reason] for reason in REASONS},
        "mixed_sources_rejections": dict(mixed),
        "rejected_sources_counting": "Files with no accepted turns; categories can overlap.",
        "files_inspected": inspected, "scan_roots": [str(root) for root in roots],
        "scan_issues": {key: dict(values) if isinstance(values, Counter) else sorted(set(values))
                        for key, values in issues.items()},
        "length_histogram": histogram, "jsonl_sha256": checksum.hexdigest(),
        "note": (f"Scarce local yield ({count} of 500 sequences). An additional real on-policy "
                 "generation pass is needed to reach 500." if count < 500 else
                 f"Recovered {count} local sequences, meeting the 500-sequence reference."),
    }
    with open_output(output_dir / REPORT) as stream:
        stream.write((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    return report


def open_output(path):
    # Open only the two requested names, and never follow a pre-existing symlink.
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644), "wb")


def main():
    global DEFAULT_DS41F_TEMPLATE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", help="Override the host scan roots")
    parser.add_argument("--output-dir", type=Path, default=DUMP)
    parser.add_argument("--tokenizer-json", type=Path, help="Local verified DS41F-1214 tokenizer JSON")
    parser.add_argument("--chat-template-file", type=Path, default=DEFAULT_DS41F_TEMPLATE)
    args = parser.parse_args()
    DEFAULT_DS41F_TEMPLATE = args.chat_template_file
    tokenizer, note = open_tokenizer(args.tokenizer_json)
    report = harvest(args.root or ROOTS, args.output_dir, tokenizer, note)
    print(json.dumps({key: report[key] for key in (
        "total_sequences", "total_est_tokens", "total_exact_tokens", "files_inspected",
        "per_source_kind_counts", "rejected_sources_summary",
    )}))


if __name__ == "__main__":
    main()
