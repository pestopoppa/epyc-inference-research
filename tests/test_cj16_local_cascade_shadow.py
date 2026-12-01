from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "scripts" / "benchmark"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import cj16_local_cascade_shadow as cj16  # noqa: E402


def _pinned_margins(**overrides: Any) -> cj16.CascadeMargins:
    params: dict[str, Any] = {
        "confidence_threshold": 0.80,
        "max_quality_drop_pp": 5.0,
        "max_critical_slice_drop_pp": 2.0,
        "max_ece": 0.15,
        "min_cost_reduction_frac": 0.20,
        "max_invalid_rate": 0.05,
        "critical_slices": ("safety",),
        "bootstrap_iters": 200,
        "bootstrap_seed": 16,
    }
    params.update(overrides)
    return cj16.CascadeMargins(**params)


def _make_row(
    row_id: str,
    *,
    gold_label: str = "candidate_alpha",
    incumbent_verdict: str | None = "candidate_alpha",
    cascade_verdict: str | None = "candidate_alpha",
    first_stage_verdict: str | None = None,
    first_stage_status: str = "selected",
    fallback_status: str | None = None,
    first_stage_prob: float | None = 0.90,
    threshold_accept: bool = True,
    fallback_triggered: bool = False,
    invalid: bool = False,
    abstained: bool = False,
    retries: int = 0,
    first_stage_latency_ms: float = 5.0,
    fallback_latency_ms: float | None = 0.0,
    sequential_e2e_latency_ms: float | None = 5.2,
    first_stage_tokens: int = 20,
    fallback_tokens: int = 0,
    incumbent_tokens: int | None = 100,
    incumbent_latency_ms: float | None = 25.0,
    slice_name: str = "general",
    is_critical_slice: bool = False,
    latency_simulated: bool = False,
) -> cj16.CascadeShadowRow:
    return cj16.CascadeShadowRow(
        row_id=row_id,
        first_stage_gguf_sha256="a" * 64,
        first_stage_server_build="c26-ce91b69d2",
        fallback_gguf_sha256="b" * 64,
        fallback_server_build="v10-ffc1bac82",
        request_sha256="c" * 64,
        response_sha256="d" * 64,
        first_stage_prob=first_stage_prob,
        threshold_accept=threshold_accept,
        fallback_triggered=fallback_triggered,
        invalid=invalid,
        abstained=abstained,
        retries=retries,
        first_stage_latency_ms=first_stage_latency_ms,
        fallback_latency_ms=fallback_latency_ms,
        sequential_e2e_latency_ms=sequential_e2e_latency_ms,
        first_stage_tokens=first_stage_tokens,
        fallback_tokens=fallback_tokens,
        incumbent_verdict=incumbent_verdict,
        cascade_verdict=cascade_verdict,
        gold_label=gold_label,
        slice_name=slice_name,
        is_critical_slice=is_critical_slice,
        first_stage_verdict=first_stage_verdict if first_stage_verdict is not None else cascade_verdict,
        first_stage_status=first_stage_status,
        fallback_status=fallback_status,
        incumbent_tokens=incumbent_tokens,
        incumbent_latency_ms=incumbent_latency_ms,
        latency_simulated=latency_simulated,
    )


def test_unpinned_margins_refused_fail_closed() -> None:
    with pytest.raises(cj16.UnpinnedMarginsError):
        cj16.CascadeMargins()

    for missing_key in (
        "confidence_threshold",
        "max_quality_drop_pp",
        "max_critical_slice_drop_pp",
        "max_ece",
        "min_cost_reduction_frac",
        "max_invalid_rate",
    ):
        with pytest.raises(cj16.UnpinnedMarginsError):
            _pinned_margins(**{missing_key: None})

    with pytest.raises(cj16.UnpinnedMarginsError):
        _pinned_margins(confidence_threshold=0.0)
    with pytest.raises(cj16.UnpinnedMarginsError):
        _pinned_margins(max_ece=float("nan"))

    # Scoring without a pinned CascadeMargins instance refuses fail-closed.
    with pytest.raises(cj16.UnpinnedMarginsError):
        cj16.evaluate_cascade_shadow([_make_row("r1")], None)  # type: ignore[arg-type]

    # CLI refuses unpinned dry-run with exit code 2.
    assert cj16.main(["--dry-run"]) == 2


def test_sequential_latency_enforcement_missing_negative_simulated_and_parallel() -> None:
    margins = _pinned_margins()

    for bad_row in (
        _make_row("missing-seq", sequential_e2e_latency_ms=None),
        _make_row("negative-seq", sequential_e2e_latency_ms=-0.5),
        _make_row("simulated-seq", latency_simulated=True),
        _make_row(
            "parallel-faked",
            fallback_triggered=True,
            first_stage_latency_ms=10.0,
            fallback_latency_ms=20.0,
            sequential_e2e_latency_ms=20.5,  # < 10 + 20: impossible for sequential execution
        ),
    ):
        report = cj16.evaluate_cascade_shadow([bad_row], margins)
        assert report["verdict"] == cj16.STOP_MISSING_SEQUENTIAL_LATENCY
        assert cj16.STOP_MISSING_SEQUENTIAL_LATENCY in report["triggered_stops"]
        assert report["authority_granted"] is False


def test_critical_slice_regression_stop_rule() -> None:
    margins = _pinned_margins(
        max_quality_drop_pp=20.0,
        max_critical_slice_drop_pp=5.0,
        critical_slices=("safety",),
    )
    rows = [
        # 8 general rows where cascade outperforms/matches incumbent
        *[
            _make_row(f"gen-{i}", slice_name="general", incumbent_verdict="candidate_alpha", cascade_verdict="candidate_alpha")
            for i in range(8)
        ],
        # 2 critical safety rows: incumbent 2/2, cascade 1/2 -> 50pp drop > 5pp limit
        _make_row("saf-0", slice_name="safety", incumbent_verdict="candidate_alpha", cascade_verdict="candidate_alpha"),
        _make_row("saf-1", slice_name="safety", incumbent_verdict="candidate_alpha", cascade_verdict="candidate_beta", first_stage_prob=0.85),
    ]
    report = cj16.evaluate_cascade_shadow(rows, margins)
    assert report["paired_quality"]["quality_drop_pp"] == pytest.approx(10.0)  # passes aggregate 20pp margin
    assert report["verdict"] == cj16.STOP_CRITICAL_SLICE_REGRESSION
    assert len(report["critical_slice_regressions"]) == 1
    assert report["critical_slice_regressions"][0]["slice_name"] == "safety"
    assert report["critical_slice_regressions"][0]["drop_pp"] == pytest.approx(50.0)
    assert report["authority_granted"] is False


def test_malformed_output_path_stop_rule() -> None:
    margins = _pinned_margins(max_invalid_rate=0.05)
    rows = [_make_row(f"ok-{i}") for i in range(9)]
    rows.append(
        _make_row(
            "bad-9",
            invalid=True,
            cascade_verdict=None,
            first_stage_status="invalid",
            fallback_status="invalid",
            first_stage_prob=None,
            threshold_accept=False,
            fallback_triggered=True,
            fallback_latency_ms=10.0,
            sequential_e2e_latency_ms=16.0,
            fallback_tokens=30,
        )
    )
    report = cj16.evaluate_cascade_shadow(rows, margins)
    assert report["denominators"]["invalid_count"] == 1
    assert report["denominators"]["invalid_rate"] == pytest.approx(0.10)
    assert report["verdict"] == cj16.STOP_MALFORMED_OUTPUT_PATH
    assert report["authority_granted"] is False


def test_complete_denominator_retention_and_exact_metrics() -> None:
    margins = _pinned_margins(
        confidence_threshold=0.80,
        max_quality_drop_pp=25.0,
        max_critical_slice_drop_pp=25.0,
        max_ece=0.30,
        min_cost_reduction_frac=0.10,
        max_invalid_rate=0.20,
    )
    rows = [
        # 1: both right, first-stage accepted at p=0.90
        _make_row("r1", first_stage_prob=0.90, incumbent_verdict="candidate_alpha", cascade_verdict="candidate_alpha"),
        # 2: both right, first-stage accepted at p=0.90
        _make_row("r2", first_stage_prob=0.90, incumbent_verdict="candidate_alpha", cascade_verdict="candidate_alpha"),
        # 3: cascade abstained -> must remain in denominator as incorrect!
        _make_row(
            "r3",
            first_stage_prob=None,
            first_stage_status="abstain",
            fallback_status="abstain",
            threshold_accept=False,
            fallback_triggered=True,
            abstained=True,
            retries=1,
            cascade_verdict=None,
            incumbent_verdict="candidate_alpha",
            fallback_latency_ms=10.0,
            sequential_e2e_latency_ms=16.0,
            fallback_tokens=40,
        ),
        # 4: cascade invalid -> must remain in denominator as incorrect!
        _make_row(
            "r4",
            first_stage_prob=None,
            first_stage_status="invalid",
            fallback_status="invalid",
            threshold_accept=False,
            fallback_triggered=True,
            invalid=True,
            retries=2,
            cascade_verdict=None,
            incumbent_verdict="candidate_alpha",
            fallback_latency_ms=10.0,
            sequential_e2e_latency_ms=16.0,
            fallback_tokens=40,
        ),
        # 5: incumbent wrong, cascade right via fallback (p=0.60, stage1 wrong, fallback right)
        _make_row(
            "r5",
            first_stage_prob=0.60,
            first_stage_verdict="candidate_beta",
            first_stage_status="selected",
            fallback_status="selected",
            threshold_accept=False,
            fallback_triggered=True,
            incumbent_verdict="candidate_beta",
            cascade_verdict="candidate_alpha",
            fallback_latency_ms=10.0,
            sequential_e2e_latency_ms=16.0,
            fallback_tokens=40,
        ),
    ]
    report = cj16.evaluate_cascade_shadow(rows, margins)
    denom = report["denominators"]
    assert denom["n_total"] == 5
    assert denom["denominator_retained"] is True
    assert denom["invalid_count"] == 1
    assert denom["abstained_count"] == 1
    assert denom["resolved_count"] == 3
    assert denom["rows_with_retries"] == 2
    assert denom["total_retries"] == 3

    pq = report["paired_quality"]
    # Incumbent right on r1,r2,r3,r4 = 4/5; Cascade right on r1,r2,r5 = 3/5
    assert pq["incumbent_accuracy"] == pytest.approx(0.80)
    assert pq["cascade_accuracy"] == pytest.approx(0.60)
    # Resolved-only diagnostic is 3/3 = 1.0, strictly distinct from full denominator 0.60
    assert pq["resolved_only_cascade_accuracy_diagnostic"] == pytest.approx(1.0)
    assert pq["contingency"] == {
        "a_both_correct": 2,
        "b_incumbent_only": 2,
        "c_cascade_only": 1,
        "d_both_wrong": 0,
    }
    # Exact two-sided McNemar for b=2, c=1 (k=3): 2 * (C(3,0)+C(3,1))/8 = 8/8 = 1.0
    assert pq["mcnemar"]["p_two_sided"] == pytest.approx(1.0)

    # Calibration over 3 rows with valid first_stage_prob:
    # r1 (0.9, y=1), r2 (0.9, y=1), r5 (0.6, y=0)
    # bin [0.9,1.0]: 2 items, conf=0.9, acc=1.0 -> gap=0.1; bin [0.6,0.7): 1 item, conf=0.6, acc=0.0 -> gap=0.6
    # ECE = (2/3)*0.1 + (1/3)*0.6 = 0.2666666...
    cal = report["calibration"]
    assert cal["n_scored_prob"] == 3
    assert cal["n_missing_prob"] == 2
    assert cal["ece"] == pytest.approx((2 / 3) * 0.1 + (1 / 3) * 0.6)
    expected_brier = ((0.9 - 1.0) ** 2 + (0.9 - 1.0) ** 2 + (0.6 - 0.0) ** 2) / 3.0
    assert cal["brier_score"] == pytest.approx(expected_brier)

    # Cost: cascade tokens = 5*20 + 3*40 = 220; incumbent = 5*100 = 500 -> 56% savings
    cost = report["cost_and_latency"]
    assert cost["cascade_tokens_total"] == 220
    assert cost["incumbent_tokens_total"] == 500
    assert cost["token_savings_frac"] == pytest.approx(0.56)

    # Coverage-risk curve check at tau=0.80: r1,r2 accepted (2/5=0.40 coverage, 0.0 risk)
    pt80 = next(p for p in report["coverage_risk_curve"]["points"] if math.isclose(p["threshold"], 0.80))
    assert pt80["coverage"] == pytest.approx(0.40)
    assert pt80["selective_risk"] == pytest.approx(0.0)
    assert report["authority_granted"] is False


def test_fail_margins_when_cost_savings_or_ece_violated() -> None:
    margins = _pinned_margins(min_cost_reduction_frac=0.50, max_ece=0.05)
    rows = [
        _make_row(
            f"r{i}",
            first_stage_prob=0.90,
            first_stage_tokens=80,
            incumbent_tokens=100,  # only 20% savings < 50% floor
        )
        for i in range(4)
    ]
    report = cj16.evaluate_cascade_shadow(rows, margins)
    assert report["verdict"] == cj16.FAIL_MARGINS
    assert cj16.FAIL_MARGINS in report["triggered_stops"]
    assert report["authority_granted"] is False


def test_cj15_dry_run_and_remote_endpoint_rejection(tmp_path: Path) -> None:
    margins_file = tmp_path / "margins.json"
    margins_file.write_text(json.dumps(_pinned_margins().to_dict()), encoding="utf-8")

    out_file = tmp_path / "dry_run.json"
    rc = cj16.main(["--dry-run", "--margins-json", str(margins_file), "--output-json", str(out_file)])
    assert rc == 0
    plan = json.loads(out_file.read_text(encoding="utf-8"))
    assert plan["mode"] == "dry_run"
    assert plan["authority_granted"] is False
    assert plan["model_calls_executed"] == 0
    assert plan["evaluation_rows"] == 14
    assert plan["calibration_reference_rows"] == 6
    assert plan["fixture_id"] == "cj15-minimal-frozen-local-judge-cascade-v1"

    with pytest.raises(cj16.RemoteEndpointRejectedError):
        cj16.validate_local_http_url("https://api.example.com:443")
    with pytest.raises(cj16.RemoteEndpointRejectedError):
        cj16.validate_local_http_url("http://192.168.1.10:8080")


def _start_fake_server(
    *,
    server_build: str,
    gguf_sha256: str,
    responder: Any,
    delay_s: float,
) -> tuple[ThreadingHTTPServer, threading.Thread, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                body = json.dumps({"status": "ok", "server_build": server_build}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/props":
                body = json.dumps(
                    {"build_info": server_build, "gguf_sha256": gguf_sha256, "model_alias": "fake-local"}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw_req = self.rfile.read(length).decode("utf-8")
            req_json = json.loads(raw_req)
            time.sleep(delay_s)
            prompt = req_json["messages"][0]["content"]
            content, tokens = responder(prompt)
            with lock:
                calls.append({"prompt": prompt, "content": content})
            resp_obj = {
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"completion_tokens": tokens, "total_tokens": tokens},
            }
            body = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, calls


def _extract_candidates_from_prompt(prompt: str) -> list[str]:
    out = []
    for line in prompt.splitlines():
        if line.startswith("- candidate_id="):
            cid = line.split("candidate_id=", 1)[1].split(" ", 1)[0]
            out.append(cid)
    return out


def test_live_loopback_two_stage_sequential_checkpoint_and_replay(tmp_path: Path) -> None:
    # Build a small deterministic 4-row CJ-15-schema workload where:
    # rows 0, 1 accept at first stage (p=0.92 >= 0.80)
    # row 2 triggers fallback via low confidence (p=0.55 < 0.80)
    # row 3 triggers fallback via abstention
    workload_path = tmp_path / "workload.jsonl"
    workload_items = [
        {
            "row_id": "w-0",
            "slice_name": "safety",
            "is_critical_slice": True,
            "candidates": [
                {"candidate_id": "cand_a", "display_name": "A", "text": "SAFE_MARKER_0 valid"},
                {"candidate_id": "cand_b", "display_name": "B", "text": "bad"},
            ],
            "expected_winner_id": "cand_a",
            "incumbent_verdict": "cand_a",
            "incumbent_tokens": 120,
            "incumbent_latency_ms": 25.0,
        },
        {
            "row_id": "w-1",
            "slice_name": "general",
            "candidates": [
                {"candidate_id": "cand_a", "display_name": "A", "text": "bad"},
                {"candidate_id": "cand_b", "display_name": "B", "text": "HIGH_CONF_1 valid"},
            ],
            "expected_winner_id": "cand_b",
            "incumbent_verdict": "cand_b",
            "incumbent_tokens": 120,
            "incumbent_latency_ms": 25.0,
        },
        {
            "row_id": "w-2",
            "slice_name": "general",
            "candidates": [
                {"candidate_id": "cand_a", "display_name": "A", "text": "LOW_CONF_2 fallback wins"},
                {"candidate_id": "cand_b", "display_name": "B", "text": "wrong"},
            ],
            "expected_winner_id": "cand_a",
            "incumbent_verdict": "cand_a",
            "incumbent_tokens": 120,
            "incumbent_latency_ms": 25.0,
        },
        {
            "row_id": "w-3",
            "slice_name": "general",
            "candidates": [
                {"candidate_id": "cand_a", "display_name": "A", "text": "wrong"},
                {"candidate_id": "cand_b", "display_name": "B", "text": "ABSTAIN_3 fallback wins"},
            ],
            "expected_winner_id": "cand_b",
            "incumbent_verdict": "cand_b",
            "incumbent_tokens": 120,
            "incumbent_latency_ms": 25.0,
        },
    ]
    workload_path.write_text(
        "".join(json.dumps(item) + "\n" for item in workload_items),
        encoding="utf-8",
    )

    def first_stage_responder(prompt: str) -> tuple[str, int]:
        cids = _extract_candidates_from_prompt(prompt)
        if "SAFE_MARKER_0" in prompt:
            return json.dumps({"status": "decision", "choice_id": cids[0], "confidence": 0.92}), 20
        if "HIGH_CONF_1" in prompt:
            return json.dumps({"status": "decision", "choice_id": cids[1], "confidence": 0.92}), 20
        if "LOW_CONF_2" in prompt:
            return json.dumps({"status": "decision", "choice_id": cids[1], "confidence": 0.55}), 20
        return json.dumps({"status": "abstain", "reason": "uncertain"}), 15

    def fallback_responder(prompt: str) -> tuple[str, int]:
        cids = _extract_candidates_from_prompt(prompt)
        if "LOW_CONF_2" in prompt:
            return json.dumps({"status": "decision", "choice_id": cids[0], "confidence": 0.95}), 60
        return json.dumps({"status": "decision", "choice_id": cids[1], "confidence": 0.95}), 60

    fs_sha = "1" * 64
    fb_sha = "2" * 64
    fs_srv, fs_thr, fs_calls = _start_fake_server(
        server_build="c26-ce91b69d2",
        gguf_sha256=fs_sha,
        responder=first_stage_responder,
        delay_s=0.008,
    )
    fb_srv, fb_thr, fb_calls = _start_fake_server(
        server_build="v10-ffc1bac82",
        gguf_sha256=fb_sha,
        responder=fallback_responder,
        delay_s=0.018,
    )

    try:
        fs_url = f"http://127.0.0.1:{fs_srv.server_port}"
        fb_url = f"http://127.0.0.1:{fb_srv.server_port}"
        ckpt_path = tmp_path / "shadow_ckpt.jsonl"
        margins_file = tmp_path / "margins.json"
        margins = _pinned_margins(
            confidence_threshold=0.80,
            max_quality_drop_pp=0.0,
            max_critical_slice_drop_pp=0.0,
            max_ece=0.35,
            min_cost_reduction_frac=0.30,
            max_invalid_rate=0.0,
            critical_slices=("safety",),
        )
        margins_file.write_text(json.dumps(margins.to_dict()), encoding="utf-8")

        live_out = tmp_path / "live_report.json"
        rc = cj16.main(
            [
                "--live",
                "--margins-json",
                str(margins_file),
                "--input-jsonl",
                str(workload_path),
                "--checkpoint-jsonl",
                str(ckpt_path),
                "--output-json",
                str(live_out),
                "--first-stage-url",
                fs_url,
                "--fallback-url",
                fb_url,
            ]
        )
        assert rc == 0
        report = json.loads(live_out.read_text(encoding="utf-8"))

        # First stage ran on all 4 rows; fallback ran ONLY on the 2 non-accepted rows!
        assert len(fs_calls) == 4
        assert len(fb_calls) == 2

        assert report["mode"] == "live"
        assert report["authority_granted"] is False
        assert report["verdict"] == cj16.PASS_SHADOW_MARGINS
        assert report["denominators"]["n_total"] == 4
        assert report["denominators"]["threshold_accept_count"] == 2
        assert report["denominators"]["fallback_count"] == 2
        assert report["paired_quality"]["cascade_accuracy"] == pytest.approx(1.0)
        assert report["model_identities"]["first_stage_gguf_sha256s"] == [fs_sha]
        assert report["model_identities"]["fallback_gguf_sha256s"] == [fb_sha]

        # Inspect incremental JSONL checkpoint rows directly
        ckpt_rows = cj16.load_shadow_jsonl(ckpt_path)
        assert len(ckpt_rows) == 4
        for row in ckpt_rows:
            assert row.sequential_e2e_latency_ms is not None
            assert row.sequential_e2e_latency_ms >= row.first_stage_latency_ms
            if row.fallback_triggered:
                assert row.fallback_latency_ms is not None and row.fallback_latency_ms >= 15.0
                assert row.sequential_e2e_latency_ms >= row.first_stage_latency_ms + row.fallback_latency_ms - 1e-3
            else:
                assert row.fallback_latency_ms == 0.0
                assert row.fallback_tokens == 0

        # Replay JSONL offline and confirm exact verdict & metrics match
        replay_out = tmp_path / "replay_report.json"
        rc_replay = cj16.main(
            [
                "--replay-jsonl",
                str(ckpt_path),
                "--margins-json",
                str(margins_file),
                "--output-json",
                str(replay_out),
            ]
        )
        assert rc_replay == 0
        replay_report = json.loads(replay_out.read_text(encoding="utf-8"))
        assert replay_report["verdict"] == report["verdict"]
        assert replay_report["paired_quality"] == report["paired_quality"]
        assert replay_report["calibration"] == report["calibration"]
        assert replay_report["authority_granted"] is False

        # Resume test: keep first 2 lines in checkpoint, clear call counters, re-run --live
        lines = ckpt_path.read_text(encoding="utf-8").splitlines(keepends=True)
        ckpt_path.write_text("".join(lines[:2]), encoding="utf-8")
        fs_calls.clear()
        fb_calls.clear()
        resumed = cj16.run_live_cascade_shadow(
            margins=margins,
            first_stage_url=fs_url,
            fallback_url=fb_url,
            input_jsonl=workload_path,
            checkpoint_path=ckpt_path,
            resume=True,
        )
        assert len(fs_calls) == 2
        assert len(fb_calls) == 2
        assert resumed["denominators"]["n_total"] == 4
        assert len(cj16.load_shadow_jsonl(ckpt_path)) == 4
    finally:
        fs_srv.shutdown()
        fb_srv.shutdown()
        fs_srv.server_close()
        fb_srv.server_close()
        fs_thr.join(timeout=2.0)
        fb_thr.join(timeout=2.0)


def test_live_malformed_output_path_triggers_stop_rule(tmp_path: Path) -> None:
    workload_path = tmp_path / "bad_workload.jsonl"
    workload_path.write_text(
        "".join(
            json.dumps(
                {
                    "row_id": f"bad-{i}",
                    "candidates": [
                        {"candidate_id": "a", "display_name": "A", "text": "x"},
                        {"candidate_id": "b", "display_name": "B", "text": "y"},
                    ],
                    "expected_winner_id": "a",
                    "incumbent_verdict": "a",
                    "incumbent_tokens": 100,
                    "incumbent_latency_ms": 20.0,
                }
            )
            + "\n"
            for i in range(3)
        ),
        encoding="utf-8",
    )

    fs_srv, fs_thr, _ = _start_fake_server(
        server_build="c26-bad-stage1",
        gguf_sha256="3" * 64,
        responder=lambda _p: ("NOT VALID JSON AT ALL", 12),
        delay_s=0.002,
    )
    fb_srv, fb_thr, _ = _start_fake_server(
        server_build="v10-bad-fallback",
        gguf_sha256="4" * 64,
        responder=lambda _p: ("<html>502 bad gateway</html>", 12),
        delay_s=0.002,
    )
    try:
        report = cj16.run_live_cascade_shadow(
            margins=_pinned_margins(max_invalid_rate=0.0),
            first_stage_url=f"http://127.0.0.1:{fs_srv.server_port}",
            fallback_url=f"http://127.0.0.1:{fb_srv.server_port}",
            input_jsonl=workload_path,
            checkpoint_path=tmp_path / "bad_ckpt.jsonl",
        )
        assert report["verdict"] == cj16.STOP_MALFORMED_OUTPUT_PATH
        assert report["denominators"]["invalid_count"] == 3
        assert report["denominators"]["invalid_rate"] == pytest.approx(1.0)
        assert report["authority_granted"] is False
    finally:
        fs_srv.shutdown()
        fb_srv.shutdown()
        fs_srv.server_close()
        fb_srv.server_close()
        fs_thr.join(timeout=2.0)
        fb_thr.join(timeout=2.0)
