import gzip
import json
import sqlite3
from hashlib import sha256

import pytest

from harvest_onpolicy_ds41f_1214 import DATASET, REPORT, harvest

MODEL = "DeepSeek-V4.1-Flash-1214-AD-MXFP4"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def harvest_rows(root, output, **kwargs):
    report = harvest([root], output, **kwargs)
    rows = [json.loads(line) for line in (output / DATASET).read_bytes().splitlines()]
    return rows, report


def test_supported_formats(tmp_path):
    root, output = tmp_path / "source", tmp_path / "output"
    write_json(root / "bench" / "output.json", {
        "config": {"model_path": f"/weights/{MODEL}.gguf", "draft_model": "Qwen"},
        "results": [{"prompt": "benchmark", "completion": "bench reply"}],
    })
    log = write_json(root / "autopilot" / "sample.log", {
        "request": {"messages": [{"role": "user", "content": "API"}]},
        "response": {"model": MODEL, "choices": [
            {"message": {"role": "assistant", "content": "API reply", "reasoning_content": "think"}},
        ]},
    })
    with gzip.open(log.with_name("archive.jsonl.gz"), "wt", encoding="utf-8") as stream:
        stream.write(json.dumps({"model": "DS41F-1214", "messages": [
            {"role": "user", "content": "chat"},
            {"role": "assistant", "content": "chat reply"},
        ]}) + "\n")
    with sqlite3.connect(root / "state.sqlite") as db:
        db.execute("CREATE TABLE calls(model, prompt, response)")
        db.execute("INSERT INTO calls VALUES (?, ?, ?)", ("1214", "sqlite", "sqlite reply"))
    (root / "eval.csv").write_text(f"model,prompt,response\n{MODEL},csv,csv reply\n")
    write_json(root / "t4" / "config.json", {
        "output_file": "records.jsonl", "roles": {"architect": {"model_id": MODEL}},
    })
    write_json(root / "t4" / "records.jsonl", {
        "row_type": "question_result", "prompt": "role scoped", "answer": "role reply",
        "result": {"route": "architect", "details": {"role_history": ["architect"]}},
    })
    write_json(root / "orch" / "metadata.json", {
        "trial_id": 71, "ports": {"8074": MODEL},
    })
    write_json(root / "orch" / "records.jsonl", {
        "trial_id": 71, "server": {"port": 8074}, "prompt": "port scoped", "response": "port reply",
    })

    rows, report = harvest_rows(root, output)
    by_prompt = {row["prompt"]: row for row in rows}
    assert set(by_prompt) == {"benchmark", "API", "chat", "sqlite", "csv", "role scoped", "port scoped"}
    assert by_prompt["API"]["response"] == "<think>\nthink\n</think>\nAPI reply"
    assert "config.json.roles[architect]" in by_prompt["role scoped"]["model_provenance"]
    assert "metadata.json.ports[8074]" in by_prompt["port scoped"]["model_provenance"]
    assert report["per_source_kind_counts"] == {"autopilot": 2, "bench": 1, "eval": 1, "orch": 2, "t4": 1}


@pytest.mark.parametrize(("extra", "reason"), [
    ({"model": "DeepSeek-V4.1-Flash-1017"}, "1017"),
    ({"model": "DS41F-1017"}, "1017"),
    ({"model": "DS41-1017"}, "1017"),
    ({"model": "Qwen4"}, "other_model"),
    ({"model": "Gemma"}, "other_model"),
    ({"model": "Llama"}, "other_model"),
    ({"model": "GLM"}, "other_model"),
    ({"model": "Nemotron"}, "other_model"),
    ({"model": "/weights/DS41F-1214/unverified.gguf"}, "ambiguous"),
    ({"draft_model": MODEL}, "ambiguous"),
    ({"server": {"port": 8074}}, "ambiguous"),
    ({"model": MODEL, "response": "  "}, "text_less"),
    ({"model": MODEL, "response": 99}, "text_less"),
    ({"model": MODEL, "response": "Error: connection reset"}, "text_less"),
    ({"model": MODEL, "error": {"message": "failed"}}, "text_less"),
    ({"model": MODEL, "synthetic": True}, "synthetic"),
    ({"model": MODEL, "metadata": {"source": "synthetic_eval"}}, "synthetic"),
    ({"model": MODEL, "response": {"model": "Qwen", "content": "wrong model"}}, "other_model"),
    ({"model": MODEL, "response": {"model": "DS41-1017", "content": "old model"}}, "1017"),
])
def test_strict_filter(tmp_path, extra, reason):
    root = tmp_path / "source"
    write_json(root / "DS41F-1214.json", {
        "prompt": "DS41F-1214 is mentioned here too", "response": "1214", **extra,
    })
    rows, report = harvest_rows(root, tmp_path / "output")
    assert rows == []
    assert report["rejected_sources_summary"][reason] == 1


def test_deduplication_report_and_sibling_isolation(tmp_path):
    root, output = tmp_path / "source", tmp_path / "source" / "dump"
    cfg = write_json(root / "a" / "config.json", {"model": MODEL, "output_file": "results.jsonl"})
    pair = {"prompt": "abc", "response": "résponse"}
    write_json(cfg.with_name("results.jsonl"), pair)
    chosen = write_json(root / "b.json", {**pair, "model": MODEL})
    write_json(root / "c.json", {**pair, "model": MODEL})
    sibling = write_json(output / "unrelated.json", {**pair, "model": "Qwen"})
    before = sibling.read_bytes()
    rows, report = harvest_rows(root, output)
    assert rows == harvest_rows(root, output)[0]
    assert len(rows) == 1 and rows[0]["source_file"] == str(chosen)
    row = rows[0]
    assert row["id"] == sha256(json.dumps(["abc", "résponse"]).encode()).hexdigest()[:16]
    assert row["char_len"] == len(row["text"])
    assert report == json.loads((output / REPORT).read_bytes())
    assert report["total_sequences"] == 1
    assert report["total_est_tokens"] == row["est_tokens"]
    assert report["total_exact_tokens"] is row["exact_tokens"] is None
    assert report["total_prompt_chars"] == 3
    assert report["total_response_chars"] == len("résponse")
    assert report["per_source_counts"] == {str(chosen): 1}
    assert report["length_histogram"] == {"<256": 1, "256-1024": 0, "1024-4096": 0, ">=4096": 0}
    assert report["jsonl_sha256"] == sha256((output / DATASET).read_bytes()).hexdigest()
    assert sibling.read_bytes() == before
    assert {p.name for p in output.iterdir()} == {DATASET, REPORT, sibling.name}


def test_t4_holdout_join_requires_model_load_and_matching_item(tmp_path):
    root = tmp_path / "source" / "s1_ds41f_iq1m_run"
    result = write_json(root / "result_arm1_native.json", {
        "arm": "arm1_native", "t4_holdout": {
            "arm": "arm1_native", "tag": "arm1_native", "rows": [
                {"id": "m1", "group": "math", "content": "Answer one.", "reasoning": "Reasoning."},
                {"id": "m2", "group": "math", "content": "Missing prompt."},
            ],
        },
    })
    write_json(root / "prompts_t4_holdout.json", {
        "suite": "DS41F-1214-T4-Holdout-16", "math": [{"id": "m1", "prompt": "Question one."}],
    })
    server = result.with_name("srv_arm1_native.log")
    server.write_text(f"srv load_model: loading model '/models/{MODEL}.gguf'\n")
    assert harvest_rows(root, tmp_path / "output")[0] == []
    with server.open("a") as stream:
        stream.write("srv llama_server: model loaded\n")
    rows, _ = harvest_rows(root, tmp_path / "output")
    assert len(rows) == 1
    assert rows[0]["source_kind"] == "t4"
    assert rows[0]["prompt"] == "Question one."
    assert rows[0]["response"] == "<think>\nReasoning.\n</think>\nAnswer one."
    assert str(server) in rows[0]["model_provenance"]
    with server.open("a") as stream:
        stream.write("srv load_model: loading model '/models/DeepSeek-V4.1-Flash-1017.gguf'\n")
    assert harvest_rows(root, tmp_path / "output")[0] == []


def test_rotated_log_batch_provenance_and_exact_token_counts(tmp_path):
    root, output = tmp_path / "source", tmp_path / "output"
    root.mkdir()
    rows = [
        {"row_type": "batch_start", "eval_batch_id": "real", "model": MODEL},
        {"row_type": "question_result", "eval_batch_id": "real", "prompt": "Prompt", "answer": "Reply"},
        {"row_type": "question_result", "eval_batch_id": "unlinked", "prompt": "Ignore", "answer": "Reply"},
        {"row_type": "question_result", "eval_batch_id": "real", "prompt": "Reject", "answer": "Reply",
         "result": {"model": "DS41F-1017"}},
        {"row_type": "batch_start", "eval_batch_id": "fake", "model": MODEL, "synthetic": True},
        {"row_type": "question_result", "eval_batch_id": "fake", "prompt": "Fake", "answer": "Reply"},
    ]
    with gzip.open(root / "eval.jsonl.1.gz", "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")

    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return type("Encoding", (), {"ids": text.split()})()

    accepted, report = harvest_rows(root, output, tokenizer=Tokenizer(), tokenizer_note="test tokenizer")
    assert [row["prompt"] for row in accepted] == ["Prompt"]
    # Native DeepSeek control-token rendering (no literal "User:/Assistant:" and no whitespace
    # separators) means the whitespace-splitting test tokenizer sees a single token.
    assert accepted[0]["exact_tokens"] == report["total_exact_tokens"] == 1
    assert report["mixed_sources_rejections"] == {"1017": 1, "ambiguous": 1, "synthetic": 1}


def test_tap_joins_request_receipts_and_stream_rotations(tmp_path):
    root, output = tmp_path / "source", tmp_path / "output"
    root.mkdir()

    def identity(rid):
        return {"request_id": rid, "role": "architect_general", "port": 8074, "pid": 42}

    def write_lines(name, lines):
        (root / name).write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")

    def events(rid, prompt):
        meta = identity(rid)
        return [
            {**meta, "event": "start", "prompt": prompt,
             "prompt_len": len(prompt), "prompt_truncated": rid == "truncated"},
            {**meta, "event": "chunk", "text": "Good ", "text_len": 5},
            {**meta, "event": "chunk", "text": "answer", "text_len": 6},
            {**meta, "event": "timings", "tokens": 2},
            {**meta, "event": "end"},
        ]

    receipts = [
        {"schema": "epyc.orchestrator.serving_call.v1",
         "caller": {**identity(rid), "batch_id": "evaltower-T2-sample"},
         "server": {"port": 8074, "model_path": f"/weights/{model}.gguf"},
         "provenance": {"pid": 42}, "outcome": "ok",
         "result": {"success": True, "tokens_generated": 2}}
        for rid, model in [("good", MODEL), ("wrong", "DS41F-1017"), ("truncated", MODEL)]
    ]
    write_lines("serving_calls.jsonl.2", receipts)
    good = events("good", "Question")
    write_lines("inference_tap_events.jsonl.1", good[:2])
    write_lines("inference_tap_events.jsonl", [
        *events("wrong", "Excluded"), *events("unproven", "Unknown"),
        *events("truncated", "Preview"), *good[2:],
    ])
    rows, report = harvest_rows(root, output)
    assert len(rows) == 1
    assert (rows[0]["prompt"], rows[0]["response"], rows[0]["source_kind"]) == (
        "Question", "Good answer", "eval",
    )
    assert rows[0]["source_file"].endswith("inference_tap_events.jsonl.1")
    assert "serving_calls.jsonl.2:1 request_id=good" in rows[0]["model_provenance"]
    assert report["scan_issues"]["tap_discarded"]["missing_or_truncated_prompt"] == 1


def test_legacy_tap_skips_overlapping_and_truncated_sections(tmp_path):
    root, output = tmp_path / "source", tmp_path / "output"
    root.mkdir()

    def header(rid):
        return ("=" * 72 + f"\n[2026-12-15 16:00:00] ROLE=architect_general REQUEST={rid} PID=72\n"
                + "-" * 72 + "\nPROMPT:\n")

    def turn(prompt):
        return f"{prompt}\n" + "-" * 72 + "\nRESPONSE:\nModel reply"

    footer = "\n" + "-" * 72 + "\nTIMINGS: 2 tokens in 1.00s (prompt=1ms, gen=2ms)\n" + "=" * 72 + "\n\n"
    (root / "inference_tap.log").write_text(
        header("verified") + turn("Question") + footer
        + header("preview") + turn("Shortened\n... [20 chars truncated]") + footer
        + header("overlap1") + turn("First\n") + "\n"
        + header("overlap2") + turn("Second") + footer + footer,
        encoding="utf-8",
    )
    receipts = [
        {"schema": "epyc.orchestrator.serving_call.v1",
         "caller": {"request_id": rid, "role": "architect_general", "batch_id": "evaltower-T4-test"},
         "server": {"port": 8074, "model_path": f"/weights/{MODEL}.gguf"},
         "provenance": {"pid": 72}, "outcome": "ok",
         "result": {"success": True, "tokens_generated": 2}}
        for rid in ("verified", "preview", "overlap1", "overlap2")
    ]
    (root / "serving_calls.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in receipts), encoding="utf-8",
    )
    rows, _ = harvest_rows(root, output)
    assert [(r["prompt"], r["response"], r["source_kind"]) for r in rows] == [
        ("Question", "Model reply", "t4"),
    ]


def test_large_log_prefilter_preserves_byte_offsets_and_line_numbers(tmp_path):
    root, output = tmp_path / "source", tmp_path / "output"
    root.mkdir()
    log = root / "requests.log"
    with log.open("wb") as stream:
        stream.write(b"irrelevant row\n" * 80000)
        stream.write(json.dumps({"prompt": "Prompt", "completion": "Reply", "model": MODEL}).encode())
    rows, _ = harvest_rows(root, output)
    assert len(rows) == 1
    assert "requests.log:80001" in rows[0]["model_provenance"]
