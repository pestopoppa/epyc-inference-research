import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.eval import p14_run_occ4b_cool48t as runner


def test_trace_environment():
    suite = runner.build_suite()
    assert {split: len(cases) for split, cases in suite.items()} == {"dev": 24, "heldout": 24}
    for cases in suite.values():
        for case in cases:
            chain = case["gold_path"]
            search = runner.execute_tool(case, "ms.search", {"query": case["query"]})
            ids = [hit["doc_id"] for hit in search["hits"]]
            assert ids == sorted(ids, key=lambda doc: hashlib.sha256(doc.encode()).digest())
            assert {hit["doc_id"]: hit["snippet"] for hit in search["hits"]} == {
                chain[0]: f"entry trace for {case['id']}",
                f"distractor-{case['id']}-a": "unrelated log",
                f"distractor-{case['id']}-b": "unrelated log",
            }
            for current, following in zip(chain, chain[1:]):
                assert runner.execute_tool(case, "ms.expand", {"doc_id": current}) == {
                    "doc_id": current, "content": f"next_hop: {following}",
                }
            assert runner.execute_tool(case, "ms.expand", {"doc_id": chain[-1]}) == {
                "doc_id": chain[-1], "content": f"TERMINAL_FACT: {case['answer']}",
            }
            for doc in (set(ids) - {chain[0]}) | {"unknown"}:
                assert runner.execute_tool(case, "ms.expand", {"doc_id": doc}) == {
                    "doc_id": doc, "error": "not_found",
                }


def tool_call(call_id, name, args):
    return {"id": call_id, "type": "function", "function": {
        "name": name, "arguments": json.dumps(args),
    }}


@pytest.mark.parametrize(
    ("call_id", "name", "args", "strict", "schema", "id_match"),
    [
        ("call_123456", "ms.search", {"query": "q", "top_k": 3}, True, True, True),
        ("custom-1", "ms.search", {"query": "q"}, False, True, False),
        ("call_123456", "ms.search", {"query": "q", "top_k": True}, True, False, True),
        ("call_123456", "ms.expand", {"doc_id": "d", "top_k": 3}, True, False, True),
        ("call_123456", "ms.expand", {"doc_id": ""}, False, False, True),
        ("custom-1", "ms.other", {"query": "q"}, False, False, False),
    ],
)
def test_tool_conformance_tracks_independent_checks(call_id, name, args, strict, schema, id_match):
    seen = set()
    call = tool_call(call_id, name, args)
    audit, parsed = runner.inspect_call(call, seen)
    assert parsed == args
    assert (audit["strict_conformance_ok"], audit["schema_valid_ok"], audit["id_matches_re"]) == (
        strict, schema, id_match,
    )
    if strict:
        duplicate, _ = runner.inspect_call(call, seen)
        assert duplicate["strict_reason"] == "duplicate_tool_id"


def test_mock_server_receipt(monkeypatch, tmp_path):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert all(payload[key] == value for key, value in runner.PARAMETERS.items())
            assert payload["tools"] == runner.TOOLS
            messages = payload["messages"]
            turn = len(messages) // 2
            prefix = "custom-" if payload["model"] == "candidate" else "call_"
            call_id = f"{prefix}{turn:06d}"
            if messages[-1]["role"] == "user":
                reply = {"tool_calls": [
                    tool_call(call_id, "ms.search", {"query": messages[-1]["content"]})
                ]}
            else:
                previous = messages[-2]["tool_calls"][0]
                assert messages[-1]["tool_call_id"] == previous["id"]
                result = json.loads(messages[-1]["content"])
                if "hits" in result:
                    doc = next(hit["doc_id"] for hit in result["hits"] if "entry" in hit["snippet"])
                else:
                    kind, doc = result["content"].split(": ", 1)
                    if kind == "TERMINAL_FACT":
                        reply = {"content": doc}
                        self.respond(reply)
                        return
                reply = {"tool_calls": [tool_call(call_id, "ms.expand", {"doc_id": doc})]}
            self.respond(reply)

        def respond(self, reply):
            body = json.dumps({
                "choices": [{"message": reply}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "timings": {"predicted_ms": 50},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    temperatures = iter((60.0, 62.0, 63.0, 64.0))
    monkeypatch.setattr(runner, "k10temp", lambda: next(temperatures))
    receipt_path = tmp_path / "receipt.json"
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, ThreadPoolExecutor() as pool:
        future = pool.submit(server.serve_forever)
        try:
            assert runner.main([
                "--arm", "candidate=IQ4.gguf",
                "--arm", "reference=OCC-4B-Q8_0.gguf",
                "--url", f"http://127.0.0.1:{server.server_port}",
                "--out", str(receipt_path),
            ]) == 0
        finally:
            server.shutdown()
            future.result()

    receipt = json.loads(receipt_path.read_text())
    assert receipt["reference_arm"] == "reference"
    assert receipt["promote_occ"]["candidate"]["reasons"] == ["conformance_or_scope_regression"]
    assert receipt["comparisons"][0]["splits"]["heldout"]["common_success"]["n_common"] == 24
    for name, arm in receipt["arms"].items():
        assert arm["thermal_ok"]
        assert arm["k10temp_before_c"] < arm["k10temp_after_c"]
        for split, cases in runner.build_suite().items():
            assert arm["token_efficiency"][split]["n_success"] == 24
            for row, case in zip(arm["cases"][split], cases, strict=True):
                turns = len(case["gold_path"]) + 2
                assert row["ok"] and row["schema_valid_ok"]
                assert row["strict_conformance_ok"] == (name == "reference")
                assert len(row["tool_calls"]) == turns - 1
                assert (row["tokens"], row["prompt_tokens"]) == (5 * turns, 10 * turns)
                assert row["decode_tps"] == 100
