"""Unit and CLI hygiene tests for DAR-LAT-1 / DAR-LAT-2 offline replay evaluator."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

_WORKTREE_ROOT = Path(__file__).resolve().parents[1]
_BENCH_DIR = _WORKTREE_ROOT / "scripts" / "benchmark"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import dar_lat_offline_replay as D  # noqa: E402


def _make_record(
    *,
    request_id: str,
    arm_id: str = "A2",
    selected_role: str = "frontdoor",
    final_role: str | None = None,
    escalated: bool | None = None,
    escalation_hops: int | None = None,
    status: str = "ok",
    quality_score: float = 1.0,
    prompt_tokens: int = 256,
    tokens_generated: int = 100,
    queue_wait_ms: float = 20.0,
    prefill_ms: float = 100.0,
    decode_ms: float = 2000.0,
    escalation_overhead_ms: float = 0.0,
    ttft_budget_ms: float | None = 1000.0,
    e2e_budget_ms: float | None = 5000.0,
    load_rho: float = 1.0,
) -> D.ReplayTraceRecord:
    payload: dict[str, object] = {
        "request_id": request_id,
        "arm_id": arm_id,
        "selected_role": selected_role,
        "final_role": final_role or selected_role,
        "status": status,
        "quality_score": quality_score,
        "prompt_tokens": prompt_tokens,
        "tokens_generated": tokens_generated,
        "queue_wait_ms": queue_wait_ms,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "escalation_overhead_ms": escalation_overhead_ms,
        "ttft_budget_ms": ttft_budget_ms,
        "e2e_budget_ms": e2e_budget_ms,
        "load_rho": load_rho,
    }
    if escalated is not None:
        payload["escalated"] = escalated
    if escalation_hops is not None:
        payload["escalation_hops"] = escalation_hops
    return D.parse_trace_record(payload)


def test_dar_lat_1_slot_capacity_slots_agreement_and_expected_wait():
    slots_payload = [
        {"id": 0, "is_processing": True, "n_decoded": 140, "n_ctx": 8192, "n_past": 4096},
        {"id": 1, "is_processing": True, "n_decoded": 60, "n_ctx": 8192, "n_past": 2048},
    ]
    slots_snap = D.parse_slots_payload(
        slots_payload,
        role="frontdoor",
        backend_url="http://localhost:8070",
        queued=3,
        waiting_interactive=2,
        waiting_background=1,
        expected_latency_s=4.0,
        observed_at_s=100.0,
    )
    assert slots_snap.limit == 2
    assert slots_snap.running == 2
    assert slots_snap.n_decoded == 200
    assert slots_snap.kv_occupancy == pytest.approx(0.375)

    ledger_snap = D.SlotCapacity(
        role="frontdoor",
        backend_url="http://localhost:8070",
        queued=3,
        waiting_interactive=2,
        waiting_background=1,
        running=2,
        limit=2,
        kv_occupancy=slots_snap.kv_occupancy,
        n_decoded=200,
        expected_latency_s=4.0,
        observed_at_s=100.0,
    )
    agreed, mismatches = D.verify_ledger_slots_agreement(ledger_snap, slots_snap)
    assert agreed is True
    assert mismatches == []

    # Mismatch detection
    bad_slots = D.SlotCapacity(
        role="frontdoor",
        backend_url="http://localhost:8070",
        queued=0,
        waiting_interactive=0,
        waiting_background=0,
        running=1,
        limit=4,
    )
    agreed_bad, mismatches_bad = D.verify_ledger_slots_agreement(ledger_snap, bad_slots)
    assert agreed_bad is False
    assert "limit:2!=4" in mismatches_bad
    assert "running:2!=1" in mismatches_bad

    # Expected wait rules
    w_free = D.compute_expected_wait_s(bad_slots)
    assert w_free.expected_wait_s == 0.0
    assert w_free.basis == "free_slot"

    w_inter = D.compute_expected_wait_s(ledger_snap, priority="interactive", stale_after_s=10.0, now_s=105.0)
    w_bg = D.compute_expected_wait_s(ledger_snap, priority="background", stale_after_s=10.0, now_s=105.0)
    assert w_inter.expected_wait_s == pytest.approx(6.0)
    assert w_inter.stale is False
    assert w_bg.expected_wait_s == pytest.approx(8.0)

    w_stale = D.compute_expected_wait_s(ledger_snap, priority="interactive", stale_after_s=10.0, now_s=120.0)
    assert w_stale.stale is True

    w_absent = D.compute_expected_wait_s(None)
    assert w_absent.expected_wait_s is None
    assert w_absent.basis == "absent"

    no_lat_snap = D.SlotCapacity(
        role="frontdoor",
        backend_url="http://localhost:8070",
        queued=1,
        waiting_interactive=1,
        waiting_background=0,
        running=2,
        limit=2,
        expected_latency_s=None,
    )
    w_nolat = D.compute_expected_wait_s(no_lat_snap)
    assert w_nolat.expected_wait_s is None
    assert w_nolat.basis == "no_latency_prior"


def test_dar_lat_2_latency_prior_topology_guard_and_fail_open():
    table = {
        ("frontdoor", "cpu_96t", "topo_hash_a"): D.LatencyPriorRow(
            role="frontdoor",
            device="cpu_96t",
            topology_hash="topo_hash_a",
            l_hat_tokens=400.0,
            baseline_tps=40.0,
            analysis_id="run_01",
        )
    }
    row = D.lookup_latency_prior(
        table, role="frontdoor", device="cpu_96t", topology_hash="topo_hash_a"
    )
    assert row is not None
    assert row.t_hat_s() == pytest.approx(10.0)

    # Role alone never matches across device or topology_hash
    assert (
        D.lookup_latency_prior(table, role="frontdoor", device="mi210", topology_hash="topo_hash_a")
        is None
    )
    assert (
        D.lookup_latency_prior(table, role="frontdoor", device="cpu_96t", topology_hash="topo_hash_b")
        is None
    )

    wait = D.WaitEstimate(
        expected_wait_s=5.0,
        basis="dar_lat_1_ledger",
        source="admission_ledger",
        snapshot=D.SlotCapacity(
            role="frontdoor",
            backend_url="http://localhost:8070",
            queued=2,
            waiting_interactive=2,
            waiting_background=0,
            running=4,
            limit=4,
            kv_occupancy=0.95,
        ),
    )

    # A0 (lambda_lat=0): byte-identical
    rec_a0 = D.evaluate_latency_prior_decision(
        request_id="q1",
        arm_id="A0",
        selection_role="frontdoor",
        base_score=0.912345,
        prior_row=row,
        wait_estimate=wait,
        lambda_lat=0.0,
        t_ref_s=10.0,
        live_topology_hash="topo_hash_a",
        live_device="cpu_96t",
    )
    assert rec_a0.adjusted_score == 0.912345
    assert rec_a0.latency_penalty == 0.0
    assert rec_a0.saturated is True

    # A1 static prior (W excluded) vs A2 live term (T_hat + W)
    rec_a1 = D.evaluate_latency_prior_decision(
        request_id="q1",
        arm_id="A1",
        selection_role="frontdoor",
        base_score=0.90,
        prior_row=row,
        wait_estimate=wait,
        lambda_lat=0.10,
        t_ref_s=10.0,
        live_topology_hash="topo_hash_a",
        live_device="cpu_96t",
        include_live_wait=False,
    )
    rec_a2 = D.evaluate_latency_prior_decision(
        request_id="q1",
        arm_id="A2",
        selection_role="frontdoor",
        base_score=0.90,
        prior_row=row,
        wait_estimate=wait,
        lambda_lat=0.10,
        t_ref_s=10.0,
        live_topology_hash="topo_hash_a",
        live_device="cpu_96t",
        final_role="architect_critic",
        include_live_wait=True,
    )
    assert rec_a1.latency_penalty == pytest.approx(0.10)
    assert rec_a1.adjusted_score == pytest.approx(0.80)
    assert rec_a2.latency_penalty == pytest.approx(0.15)
    assert rec_a2.adjusted_score == pytest.approx(0.75)
    assert rec_a2.rerouted is True
    assert rec_a2.final_role == "architect_critic"

    # Stale topology hash fails open with term 0 and prior_stale=True
    rec_stale = D.evaluate_latency_prior_decision(
        request_id="q2",
        arm_id="A2",
        selection_role="frontdoor",
        base_score=0.90,
        prior_row=row,
        wait_estimate=wait,
        lambda_lat=0.10,
        t_ref_s=10.0,
        live_topology_hash="topo_hash_NEW",
        live_device="cpu_96t",
    )
    assert rec_stale.prior_stale is True
    assert rec_stale.latency_penalty == 0.0
    assert rec_stale.adjusted_score == 0.90

    # Missing prior fails open with term 0 and prior_missing=True
    rec_missing = D.evaluate_latency_prior_decision(
        request_id="q3",
        arm_id="A2",
        selection_role="frontdoor",
        base_score=0.90,
        prior_row=None,
        wait_estimate=D.WaitEstimate(expected_wait_s=None, basis="absent", source="admission_ledger"),
        lambda_lat=0.10,
        t_ref_s=10.0,
    )
    assert rec_missing.prior_missing is True
    assert rec_missing.wait_missing is True
    assert rec_missing.latency_penalty == 0.0
    assert rec_missing.adjusted_score == 0.90


def test_ttft_tpot_p95_p99_decomposition_and_denominator_failures():
    # Construct 11 requests with deterministic latencies to verify exact quantiles and failure denominator
    records = []
    for i in range(11):
        # i=10 is a failure that had high quality_score=1.0 in raw input (must be forced to 0.0)
        is_fail = i == 10
        records.append(
            _make_record(
                request_id=f"r_{i}",
                arm_id="A2",
                status="timeout" if is_fail else "ok",
                quality_score=1.0,
                tokens_generated=100,
                queue_wait_ms=float(i * 10),     # 0..100
                prefill_ms=100.0,                # ttft = 100..200
                decode_ms=float(1000 + i * 100), # tpot = 10..20 ms/tok
                escalation_overhead_ms=0.0,
                ttft_budget_ms=185.0,            # i=9 (190) and i=10 (200, fail) miss
            )
        )
    summary = D.summarize_arm_traces("A2", records)
    assert summary["total_arrivals"] == 11
    assert summary["completed_count"] == 10
    assert summary["failed_count"] == 1
    assert summary["failure_rate"] == pytest.approx(1.0 / 11.0, abs=1e-6)
    assert summary["accuracy"] == pytest.approx(10.0 / 11.0, abs=1e-6)
    # Hits: i=0..8 (9 hits out of 11 total arrivals)
    assert summary["ttft_slo_attainment"] == pytest.approx(9.0 / 11.0, abs=1e-6)

    ttft = summary["latency_ms"]["ttft"]
    tpot = summary["latency_ms"]["tpot"]
    e2e = summary["latency_ms"]["e2e"]
    assert ttft["p50"] == pytest.approx(150.0)
    assert ttft["p95"] == pytest.approx(195.0)
    assert ttft["p99"] == pytest.approx(199.0)
    assert tpot["p50"] == pytest.approx(15.0)
    assert tpot["p95"] == pytest.approx(19.5)
    assert tpot["p99"] == pytest.approx(19.9)
    assert e2e["p95"] == pytest.approx(2145.0)
    assert e2e["p99"] == pytest.approx(2189.0)


def test_pareto_dominance_and_hypervolume():
    arms = [
        {
            "arm_id": "fast_low_acc",
            "total_arrivals": 20,
            "accuracy": 0.72,
            "ttft_slo_attainment": 0.95,
            "latency_ms": {"ttft": {"p95": 300.0}, "e2e": {"p95": 1500.0}},
            "escalation": {"escalation_rate": 0.05},
        },
        {
            "arm_id": "sweet_spot",
            "total_arrivals": 20,
            "accuracy": 0.85,
            "ttft_slo_attainment": 0.94,
            "latency_ms": {"ttft": {"p95": 400.0}, "e2e": {"p95": 2200.0}},
            "escalation": {"escalation_rate": 0.10},
        },
        {
            "arm_id": "dominated_slow",
            "total_arrivals": 20,
            "accuracy": 0.80,
            "ttft_slo_attainment": 0.70,
            "latency_ms": {"ttft": {"p95": 700.0}, "e2e": {"p95": 3500.0}},
            "escalation": {"escalation_rate": 0.45},
        },
        {
            "arm_id": "equal_tie",
            "total_arrivals": 20,
            "accuracy": 0.85,
            "ttft_slo_attainment": 0.94,
            "latency_ms": {"ttft": {"p95": 400.0}, "e2e": {"p95": 2200.0}},
            "escalation": {"escalation_rate": 0.10},
        },
    ]
    pareto = D.compute_pareto_frontier(arms, latency_metric="e2e_p95_ms")
    assert set(pareto["frontier_arms"]) == {"fast_low_acc", "sweet_spot", "equal_tie"}
    assert "dominated_slow" not in pareto["frontier_arms"]

    pts = {p["arm_id"]: p for p in pareto["points"]}
    assert pts["dominated_slow"]["is_pareto_optimal"] is False
    assert set(pts["dominated_slow"]["dominated_by"]) == {"equal_tie", "sweet_spot"}
    assert "dominated_slow" in pts["sweet_spot"]["dominates"]
    assert pareto["hypervolume_2d"] > 0.0


def test_escalation_cost_accounting_and_budget_gating():
    records = []
    for i in range(10):
        esc = i < 4  # 40% escalation rate -> exceeds default 0.25 cap
        records.append(
            _make_record(
                request_id=f"esc_{i}",
                arm_id="A_OVER_ESC",
                selected_role="frontdoor",
                final_role="architect_critic" if esc else "frontdoor",
                escalated=esc,
                escalation_hops=1 if esc else 0,
                prompt_tokens=500,
                tokens_generated=500,
                queue_wait_ms=50.0,
                prefill_ms=100.0,
                decode_ms=1000.0,
                escalation_overhead_ms=450.0 if esc else 0.0,
            )
        )
    pol = D.ReplayGatePolicy(
        max_escalation_rate=0.25,
        max_escalation_cost_per_request=0.35,
        max_escalation_overhead_share=0.10,
    )
    summary = D.summarize_arm_traces("A_OVER_ESC", records, pol)
    esc = summary["escalation"]
    assert esc["escalated_count"] == 4
    assert esc["escalation_rate"] == pytest.approx(0.4)
    assert esc["total_hops"] == 4
    assert esc["total_overhead_ms"] == pytest.approx(1800.0)
    assert esc["mean_overhead_ms"] == pytest.approx(180.0)
    assert esc["conditional_mean_overhead_ms"] == pytest.approx(450.0)
    assert esc["role_transitions"] == {"frontdoor->architect_critic": 4}
    # Each escalated req: (500+500)/1000 * 1.0 + 0.20 = 1.20 -> total 4.80 -> mean 0.48
    assert esc["total_cost_units"] == pytest.approx(4.8)
    assert esc["mean_cost_units"] == pytest.approx(0.48)

    gate = D.evaluate_regression_gate(candidate_summary=summary, policy=pol)
    assert gate["verdict"] == "FAIL"
    assert "escalation_rate" in gate["failed_checks"]
    assert "escalation_cost_per_request" in gate["failed_checks"]
    assert "escalation_overhead_share" in gate["failed_checks"]


def test_planted_latency_regression_detection_fails_closed():
    base = [
        _make_record(
            request_id=f"b_{i}",
            arm_id="A0",
            queue_wait_ms=100.0 + i * 5.0,
            prefill_ms=100.0,
            decode_ms=2000.0,
            quality_score=1.0,
        )
        for i in range(20)
    ]
    # Plant a p95/p99 TTFT + TPOT regression in the upper tail only (last 3 requests)
    cand = []
    for i in range(20):
        tail = i >= 17
        cand.append(
            _make_record(
                request_id=f"c_{i}",
                arm_id="A2",
                queue_wait_ms=1100.0 if tail else 95.0 + i * 5.0,
                prefill_ms=150.0 if tail else 100.0,
                decode_ms=4500.0 if tail else 1950.0,
                quality_score=1.0,
            )
        )
    res = D.replay_records(base + cand, baseline_arm="A0", candidate_arm="A2")
    assert res["gate"]["verdict"] == "FAIL"
    failed = set(res["gate"]["failed_checks"])
    assert "ttft_p95_regression_pct" in failed
    assert "ttft_p99_regression_pct" in failed
    assert "tpot_p95_regression_pct" in failed
    assert "e2e_p95_regression_pct" in failed


def test_degenerate_and_malformed_traces_fail_closed(tmp_path: Path):
    # 1. Empty records list -> fail closed
    empty_res = D.replay_records([])
    assert empty_res["gate"]["verdict"] == "FAIL"
    assert empty_res["gate"]["fail_closed_reason"] == "DEGENERATE_EMPTY_CANDIDATE_TRACE"

    # 2. Too few requests -> fail closed
    tiny = [_make_record(request_id="t0", arm_id="A2")]
    tiny_res = D.replay_records(tiny, candidate_arm="A2")
    assert tiny_res["gate"]["verdict"] == "FAIL"
    assert "candidate_min_requests" in tiny_res["gate"]["failed_checks"]

    # 3. Missing baseline in explicit comparison -> fail closed
    enough = [_make_record(request_id=f"ok_{i}", arm_id="A2") for i in range(12)]
    no_base = D.replay_records(enough, baseline_arm="MISSING_ARM", candidate_arm="A2")
    assert no_base["gate"]["verdict"] == "FAIL"
    assert "baseline_non_empty" in no_base["gate"]["failed_checks"]

    # 4. Malformed trace fields raise ReplayValidationError
    with pytest.raises(D.ReplayValidationError):
        D.parse_trace_record(
            {
                "request_id": "bad_nan",
                "arm_id": "A2",
                "quality_score": float("nan"),
                "prefill_ms": 10.0,
                "decode_ms": 100.0,
            }
        )
    with pytest.raises(D.ReplayValidationError):
        D.parse_trace_record(
            {
                "request_id": "bad_neg",
                "arm_id": "A2",
                "quality_score": 1.0,
                "prefill_ms": -5.0,
                "decode_ms": 100.0,
            }
        )
    with pytest.raises(D.ReplayValidationError):
        D.parse_trace_record(
            {
                "request_id": "bad_bool",
                "arm_id": "A2",
                "quality_score": True,
                "prefill_ms": 10.0,
                "decode_ms": 100.0,
            }
        )

    # 5. Empty JSONL file via CLI returns exit code 1 (fail-closed)
    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(_BENCH_DIR / "dar_lat_offline_replay.py"), "--replay-jsonl", str(empty_jsonl)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    parsed = json.loads(proc.stdout)
    assert parsed["gate"]["verdict"] == "FAIL"


def test_dar_lat_3_load_sweep_adopt_vs_bounded_null():
    w1_good = [
        {"rho": 0.5, "slo_cand": 0.99, "slo_base": 0.99, "quality_cand": 0.80, "quality_base": 0.80},
        {"rho": 1.0, "slo_cand": 0.91, "slo_base": 0.83, "quality_cand": 0.80, "quality_base": 0.80},
        {"rho": 1.25, "slo_cand": 0.88, "slo_base": 0.72, "quality_cand": 0.81, "quality_base": 0.79},
    ]
    adopt = D.evaluate_load_sweep_decision(
        w1_points=w1_good,
        w2_holdout_125={"slo_cand": 0.89, "slo_base": 0.74, "quality_cand": 0.81, "quality_base": 0.80},
        floor_f=0.05,
    )
    assert adopt["decision"] == "ADOPT"

    # Fails if undersaturated point degrades > floor_f
    w1_undersat_drop = [
        {"rho": 0.5, "slo_cand": 0.90, "slo_base": 0.98, "quality_cand": 0.80, "quality_base": 0.80},
        {"rho": 1.0, "slo_cand": 0.91, "slo_base": 0.83, "quality_cand": 0.80, "quality_base": 0.80},
        {"rho": 1.25, "slo_cand": 0.88, "slo_base": 0.72, "quality_cand": 0.81, "quality_base": 0.79},
    ]
    null_res = D.evaluate_load_sweep_decision(
        w1_points=w1_undersat_drop,
        w2_holdout_125={"slo_cand": 0.89, "slo_base": 0.74, "quality_cand": 0.81, "quality_base": 0.80},
        floor_f=0.05,
    )
    assert null_res["decision"] == "BOUNDED-NULL-1"
    assert 0.5 in null_res["undersaturated_regressions"]


def test_json_hygiene_and_cli_self_test_and_replay_jsonl(tmp_path: Path):
    # CLI --self-test deterministic & hygiene-clean
    script = _BENCH_DIR / "dar_lat_offline_replay.py"
    p1 = subprocess.run(
        [sys.executable, str(script), "--self-test"],
        capture_output=True,
        text=True,
        check=True,
    )
    p2 = subprocess.run(
        [sys.executable, str(script), "--self-test"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert p1.stdout == p2.stdout
    out1 = json.loads(p1.stdout)
    assert out1["verdict"] == "PASS"
    assert out1["hygiene_violations"] == 0
    assert D.validate_receipt_hygiene(out1) == []

    # Hygiene guard negative checks (constructed dynamically so test source itself stays clean)
    bad_tmp_path = "/" + "tmp" + "/artifact.json"
    bad_belief = "[" + "belief: clm_12345]"
    bad_digits = "9" * 13
    assert D.validate_receipt_hygiene({"p": bad_tmp_path})
    assert D.validate_receipt_hygiene({"b": bad_belief})
    assert D.validate_receipt_hygiene({"id": bad_digits})
    assert D.validate_receipt_hygiene({"f": math.nan})
    assert D.validate_receipt_hygiene({"prec": 0.1234567}) == ["$.prec: float exceeds 6 decimal places (0.1234567)"]

    # CLI --replay-jsonl roundtrip (pass case)
    traces = D.generate_synthetic_load_traces(seed=7, n_per_arm=20, include_heavy_escalator=False)
    trace_file = tmp_path / "traces.jsonl"
    trace_file.write_text(
        "\n".join(json.dumps(asdict(t)) for t in traces) + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "replay_out.json"
    p_replay = subprocess.run(
        [
            sys.executable,
            str(script),
            "--replay-jsonl",
            str(trace_file),
            "--baseline-arm",
            "A0",
            "--candidate-arm",
            "A2",
            "--out-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_replay.returncode == 0
    replay_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert replay_payload["gate"]["verdict"] == "PASS"
    assert D.validate_receipt_hygiene(replay_payload) == []
