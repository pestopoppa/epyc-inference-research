"""Unit tests for scripts/kernel_rnd/dist_gate/run_spec_pit1_gate.py."""
from __future__ import annotations

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import random
import sys
import threading

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DIST_GATE_DIR = REPO_ROOT / "scripts" / "kernel_rnd" / "dist_gate"
if str(DIST_GATE_DIR) not in sys.path:
    sys.path.insert(0, str(DIST_GATE_DIR))

import run_spec_pit1_gate as runner  # noqa: E402


@contextlib.contextmanager
def _mock_llama_server(handler_fn):
    """Serve mock HTTP /health and /v1/chat/completions endpoints without launching llama-server."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):
            if self.path == "/health":
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            resp = handler_fn(payload)
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_resolve_canonical_points_and_validation():
    assert runner.resolve_point("t1p100") == ("t1p100", 1.0, 1.0)
    assert runner.resolve_point("t1p095") == ("t1p095", 1.0, 0.95)
    assert runner.resolve_point("t4p095") == ("t4p095", 4.0, 0.95)
    assert runner.resolve_point(None, 4.0, 0.95) == ("t4p095", 4.0, 0.95)
    assert len(runner.resolve_points("all")) == 3

    with pytest.raises(ValueError):
        runner.resolve_point(None, 2.0, 0.95)
    with pytest.raises(ValueError):
        runner.resolve_point("t1p100", temperature=4.0)
    assert runner.resolve_point(None, 2.0, 0.9, allow_custom=True)[1:] == (2.0, 0.9)


def test_parse_completion_tokens_preserves_full_precision():
    toks = [
        {
            "id": 77,
            "pit_less": 0.123456789012345,
            "pit_tie": 3.2e-12,
            "prob": 3.2e-12,
            "top_probs": [{"id": 1}, {"id": 77}],
        },
        {
            "id": 999,
            "pit_less": 3.485e-5,
            "pit_tie": 0.0,
            "prob": 1e-25,
            "top_probs": [{"id": 1}],
        },
        {
            "id": 1000,
            "pit_less": 0.4,
            "pit_tie": 0.0,
            "prob": 0.0,
            "top_probs": [{"id": 1}],
        },
    ]
    recs, missing = runner.parse_completion_tokens(toks)
    assert missing == 0
    assert recs[0] == [0.123456789012345, 3.2e-12, 1, 3.2e-12]
    assert recs[1] == [3.485e-5, 0.0, 20, 1e-25]
    assert recs[2] == [0.4, 0.0, 20, 0.0]

    # Round-trip through JSONL preserves exact float64 values.
    roundtripped = [json.loads(json.dumps(r)) for r in recs]
    assert roundtripped == recs


def test_cli_dry_run_all_points(capsys):
    rc = runner.main(["--dry-run", "--point", "all"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "dry_run"
    assert out["ok"] is True
    assert [(p["T"], p["top_p"]) for p in out["points"]] == [
        (1.0, 1.0),
        (1.0, 0.95),
        (4.0, 0.95),
    ]
    assert out["sample_payloads"]["t4p095"]["pit_probs"] is True
    assert out["sample_payloads"]["t4p095"]["post_sampling_probs"] is True


def test_replay_dir_synthetic_r2_fixture_passes(tmp_path: Path, capsys):
    replay_dir = tmp_path / "r2_fixture"
    out_subdir = replay_dir / "out"
    out_subdir.mkdir(parents=True)
    (replay_dir / "point.json").write_text(json.dumps({"T": 1.0, "top_p": 1.0}), encoding="utf-8")

    rng = random.Random(2026)
    jsonl = out_subdir / "results.jsonl"
    with jsonl.open("w", encoding="utf-8") as fh:
        for arm in ("OFF", "ON"):
            for traj in range(64):
                recs = [[rng.random(), 1e-8, 0] for _ in range(128)]
                if arm == "ON" and traj in (3, 11, 12):
                    recs[0] = [3.485e-5, 0.0, 20]
                if arm == "OFF" and traj in (41, 55):
                    recs[0] = [1.2468e-4, 0.0, 20]
                row = {
                    "unit_id": f"{arm}-{traj}",
                    "arm": arm,
                    "traj": traj,
                    "prompt": f"code-{traj % 15}",
                    "seed": 91000 + traj,
                    "status": "DONE",
                    "predicted_n": 128,
                    "predicted_ms": 8000.0,
                    "recs": recs,
                }
                fh.write(json.dumps(row) + "\n")

    eval_out = tmp_path / "eval_out"
    rc = runner.main(
        [
            "--replay-dir",
            str(replay_dir),
            "--interim-trajectories",
            "64",
            "--n-perm",
            "200",
            "--out-dir",
            str(eval_out),
        ]
    )
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["verdict"] == "PASS"
    assert rep["interim"]["verdict"] == "CONTINUE"
    assert rep["gate_on_vs_off"]["out_of_support"] == 0
    assert rep["gate_on_vs_off"]["ref_out_of_support"] == 0
    assert rep["gate_on_vs_off"]["tail_support"] == 3
    assert rep["gate_on_vs_off"]["ref_tail_support"] == 2
    assert (eval_out / "gate.json").is_file()
    assert (eval_out / "RESULT.json").is_file()
    assert not (replay_dir / "gate.json").exists()


def _make_mock_handler(arm: str, *, oos_on_traj: int | None = None, drop_pit: bool = False):
    def handle(payload):
        assert payload["pit_probs"] is True
        assert payload["post_sampling_probs"] is True
        ntok = int(payload["max_tokens"])
        seed = int(payload["seed"])
        rng = random.Random((1 if arm == "ON" else 2) * 100000 + seed)
        content = []
        for idx in range(ntok):
            if drop_pit:
                content.append({"id": idx, "top_probs": [{"id": idx}]})
                continue
            if oos_on_traj is not None and seed == 91000 + oos_on_traj and idx == 0:
                content.append(
                    {
                        "id": 999,
                        "pit_less": 0.4,
                        "pit_tie": 0.0,
                        "prob": 0.0,
                        "top_probs": [{"id": 1}],
                    }
                )
            elif idx == 1 and seed == 91000:
                content.append(
                    {
                        "id": 888,
                        "pit_less": 1e-5,
                        "pit_tie": 0.0,
                        "prob": 1e-25,
                        "top_probs": [{"id": 1}],
                    }
                )
            else:
                content.append(
                    {
                        "id": 0,
                        "pit_less": rng.random(),
                        "pit_tie": 3.2e-12,
                        "prob": 3.2e-12,
                        "top_probs": [{"id": 0}],
                    }
                )
        return {
            "timings": {
                "predicted_n": ntok,
                "predicted_ms": 1000.0,
                "draft_n": 10 if arm == "ON" else 0,
                "draft_n_accepted": 5 if arm == "ON" else 0,
            },
            "choices": [{"logprobs": {"content": content}}],
        }

    return handle


def test_live_http_checkpoint_resume_and_pass(tmp_path: Path):
    out_dir = tmp_path / "live_pass"
    out_dir.mkdir()
    # Pre-seed one valid trajectory and a corrupt trailing partial line (simulates crash recovery).
    seed_rng = random.Random(200000 + 91000)
    pre_recs = [[seed_rng.random(), 3.2e-12, 0, 3.2e-12] for _ in range(250)]
    pre_row = {
        "unit_id": "OFF-0",
        "arm": "OFF",
        "traj": 0,
        "prompt": "builtin-0",
        "seed": 91000,
        "status": "DONE",
        "predicted_n": 250,
        "predicted_ms": 1000.0,
        "recs": pre_recs,
    }
    (out_dir / "results.jsonl").write_text(json.dumps(pre_row) + "\n{partial-line\n", encoding="utf-8")

    off_calls = 0

    def off_handler(payload):
        nonlocal off_calls
        off_calls += 1
        return _make_mock_handler("OFF")(payload)

    with _mock_llama_server(off_handler) as off_url, _mock_llama_server(
        _make_mock_handler("ON")
    ) as on_url:
        res = runner.run_live_http(
            off_url=off_url,
            on_url=on_url,
            out_dir=out_dir,
            point="t1p095",
            n_trajectories=10,
            n_tokens=250,
            block_size=4,
            interim_trajectories=8,
            min_tokens=2000,
            min_requests=8,
            n_perm=200,
        )

    assert res["verdict"] == "PASS"
    assert off_calls == 9  # OFF-0 was resumed from checkpoint
    assert res["gate_on_vs_off"]["out_of_support"] == 0
    assert res["gate_on_vs_off"]["tail_support"] == 1
    assert res["gate_on_vs_off"]["ref_tail_support"] == 0  # OFF-0 resumed without tail
    assert (out_dir / "interim.json").is_file()
    assert (out_dir / "gate.json").is_file()
    assert (out_dir / "RESULT.json").is_file()

    # Check full precision persisted in results.jsonl.
    done = runner.load_done_trajectories(out_dir / "results.jsonl")
    assert len(done) == 20
    assert done["ON-1"]["recs"][0][1] == 3.2e-12


def test_live_http_interim_off_arm_guard_and_fail_modes(tmp_path: Path):
    # 1. Both ON and OFF emit out-of-support -> INCONCLUSIVE (off_arm_out_of_support) at interim.
    both_dir = tmp_path / "both_oos"
    with _mock_llama_server(_make_mock_handler("OFF", oos_on_traj=0)) as off_url, _mock_llama_server(
        _make_mock_handler("ON", oos_on_traj=0)
    ) as on_url:
        res = runner.run_live_http(
            off_url=off_url,
            on_url=on_url,
            out_dir=both_dir,
            point="t4p095",
            n_trajectories=16,
            n_tokens=250,
            block_size=8,
            interim_trajectories=8,
            min_tokens=2000,
            min_requests=8,
            n_perm=200,
        )
    assert res["verdict"] == "INCONCLUSIVE"
    assert res["reason"] == "off_arm_out_of_support"
    assert res["summary"]["ON"]["trajectories"] == 8  # stopped early at interim

    # 2. Only ON emits genuine out-of-support (prob=0.0) -> FAIL (INTERIM_FUTILITY).
    on_only_dir = tmp_path / "on_oos"
    with _mock_llama_server(_make_mock_handler("OFF")) as off_url, _mock_llama_server(
        _make_mock_handler("ON", oos_on_traj=0)
    ) as on_url:
        res_fail = runner.run_live_http(
            off_url=off_url,
            on_url=on_url,
            out_dir=on_only_dir,
            point="t1p100",
            n_trajectories=16,
            n_tokens=250,
            block_size=8,
            interim_trajectories=8,
            min_tokens=2000,
            min_requests=8,
            n_perm=200,
        )
    assert res_fail["verdict"] == "FAIL"
    assert res_fail["reason"] == "INTERIM_FUTILITY"

    # 3. Missing pit_less -> fail-closed FUTILITY_HARNESS_FIELDS.
    fields_dir = tmp_path / "missing_fields"
    with _mock_llama_server(_make_mock_handler("OFF", drop_pit=True)) as off_url, _mock_llama_server(
        _make_mock_handler("ON")
    ) as on_url:
        res_fields = runner.run_live_http(
            off_url=off_url,
            on_url=on_url,
            out_dir=fields_dir,
            point="t1p100",
            n_trajectories=4,
            n_tokens=16,
            block_size=4,
            interim_trajectories=4,
        )
    assert res_fields["verdict"] == "FUTILITY_HARNESS_FIELDS"
