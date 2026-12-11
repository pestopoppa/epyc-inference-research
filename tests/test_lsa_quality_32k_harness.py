#!/usr/bin/env python3
"""Unit tests for scripts/benchmark/lsa_quality_32k_harness.py (LSA-QUALITY-32K-REHAB)."""
from __future__ import annotations

from dataclasses import replace
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "scripts" / "benchmark"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import lsa_quality_32k_harness as lq  # noqa: E402


def _make_top2_step(p0: float, tok0: str = "A", tok1: str = "B", id0: int = 10, id1: int = 11) -> dict:
    p1 = 1.0 - p0
    return {
        "top_logprobs": [
            {"id": id0, "token": tok0, "logprob": math.log(p0)},
            {"id": id1, "token": tok1, "logprob": math.log(p1)},
        ]
    }


def test_builtin_32k_cohort_determinism_and_task_coverage() -> None:
    c1 = lq.build_builtin_32k_cohort(items_per_task=4, nominal_tokens=32768, seed=20261201)
    c2 = lq.build_builtin_32k_cohort(items_per_task=4, nominal_tokens=32768, seed=20261201)
    assert c1.manifest_sha256 == c2.manifest_sha256
    assert len(c1.items) == 16
    assert {it.task_type for it in c1.items} == set(lq.BUILTIN_TASK_TYPES)
    assert {it.split for it in c1.items} == {"dev", "heldout"}
    for it in c1.items:
        assert it.prompt is not None
        assert len(it.prompt.split()) > 20000
        ok, bad = lq.score_task_response(
            it.expected,
            it.expected,
            scoring_mode=it.scoring_mode,
            expected_citations=it.expected_citations,
        )
        assert ok is True
        assert bad is None


def test_external_cohort_manifest_gzip_digest_verification(tmp_path: Path) -> None:
    inputs_dir = tmp_path / "inputs"
    inputs_dir.mkdir()
    ids = [101, 202, 303, 404]
    raw_json = json.dumps(ids).encode("utf-8")
    raw_sha = hashlib.sha256(raw_json).hexdigest()
    gz_path = inputs_dir / "item0-32768.json.gz"
    gz_path.write_bytes(gzip.compress(raw_json))

    manifest_path = tmp_path / "manifest.json"
    manifest_payload = {
        "cohort_sha256": "abc123",
        "rows": [
            {
                "id": "dev-doc-00",
                "split": "dev",
                "group": "document_qa",
                "nominal": 32768,
                "prompt_n": 4,
                "max_output_tokens": 64,
                "expected": "42-ALPHA",
                "exact_sentinel": True,
                "token_ids": "inputs/item0-32768.json.gz",
                "token_ids_sha256": raw_sha,
            },
            {
                "id": "dev-doc-00-8k",
                "split": "dev",
                "group": "document_qa",
                "nominal": 8192,
                "prompt_n": 4,
                "expected": "IGNORE",
            },
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    bundle = lq.load_cohort_manifest(
        manifest_path,
        nominal_tokens=32768,
        expected_manifest_sha256=manifest_sha,
        verify_token_digests=True,
    )
    assert len(bundle.items) == 1
    assert bundle.items[0].item_id == "dev-doc-00"
    assert bundle.items[0].resolve_prompt_payload() == ids

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        lq.load_cohort_manifest(manifest_path, expected_manifest_sha256="0" * 64)

    # Corrupt decompressed digest check
    gz_path.write_bytes(gzip.compress(json.dumps([1, 2, 3, 4]).encode("utf-8")))
    with pytest.raises(ValueError, match="token_ids_sha256 mismatch"):
        lq.load_cohort_manifest(manifest_path, verify_token_digests=True)


def test_kld_exact_analytic_closed_form_and_symmetry() -> None:
    # Closed-form Bernoulli P=(0.8, 0.2), Q=(0.5, 0.5)
    p = {"a": 0.8, "b": 0.2}
    q = {"a": 0.5, "b": 0.5}
    expected_fwd = 0.8 * math.log(0.8 / 0.5) + 0.2 * math.log(0.2 / 0.5)
    expected_rev = 0.5 * math.log(0.5 / 0.8) + 0.5 * math.log(0.5 / 0.2)
    expected_sym = 0.5 * (expected_fwd + expected_rev)

    fwd, sym = lq.compute_step_kld(p, q)
    assert fwd == pytest.approx(expected_fwd, rel=1e-12, abs=1e-12)
    assert sym == pytest.approx(expected_sym, rel=1e-12, abs=1e-12)

    # Symmetry check
    fwd_rev, sym_rev = lq.compute_step_kld(q, p)
    assert fwd_rev == pytest.approx(expected_rev, rel=1e-12, abs=1e-12)
    assert sym_rev == pytest.approx(sym, rel=1e-12, abs=1e-12)

    # Identical full-vocab logprob vectors -> 0.0
    logits = [2.0, 0.5, -1.0]
    p_vec = lq.extract_step_distribution(logits)
    fwd0, sym0 = lq.compute_step_kld(p_vec, p_vec)
    assert fwd0 == pytest.approx(0.0, abs=1e-12)
    assert sym0 == pytest.approx(0.0, abs=1e-12)

    # 3-state categorical logprobs vs probs consistency
    p_cats = {"x": 0.7, "y": 0.2, "z": 0.1}
    q_cats = {"x": 0.5, "y": 0.3, "z": 0.2}
    p_lp = lq.extract_step_distribution({k: math.log(v) for k, v in p_cats.items()})
    q_lp = lq.extract_step_distribution({k: math.log(v) for k, v in q_cats.items()})
    expected_cat_fwd = sum(p_cats[k] * math.log(p_cats[k] / q_cats[k]) for k in p_cats)
    fwd_c, _ = lq.compute_step_kld(p_lp, q_lp)
    assert fwd_c == pytest.approx(expected_cat_fwd, rel=1e-12, abs=1e-12)

    # Truncated top-K preserves residual tail mass (does not renormalize 0.90 to 1.0)
    top2 = lq.extract_step_distribution({"x": math.log(0.7), "y": math.log(0.2)})
    assert sum(top2.values()) == pytest.approx(0.9, rel=1e-12)


def test_token_56_regression_keeps_quality_with_diagnostic_divergence() -> None:
    """Regression test: first_divergence_pos=56, mean_kld~0.0019, acc_delta=0.0 -> KEEP-QUALITY."""
    # Construct 64-step sequence where tokens 0..55 agree, token 56 swaps top-1
    # near a 50/50 boundary (0.515 vs 0.485 -> 0.485 vs 0.515), and mean KLD ~ 0.0019.
    dense_steps = []
    lsa_steps = []
    dense_tokens = []
    lsa_tokens = []
    for pos in range(64):
        if pos == 56:
            # fwd KL(0.515 || 0.485) = 0.515*ln(0.515/0.485) + 0.485*ln(0.485/0.515) ~= 0.0018007
            dense_steps.append(_make_top2_step(0.515))
            lsa_steps.append(_make_top2_step(0.485))
            dense_tokens.append(10)
            lsa_tokens.append(11)
        else:
            # fwd KL(0.90 || 0.8805) ~= 0.001902
            dense_steps.append(_make_top2_step(0.90))
            lsa_steps.append(_make_top2_step(0.8805))
            dense_tokens.append(10)
            lsa_tokens.append(10)

    aligned = lq.align_and_score_distributions(
        dense_steps, lsa_steps, dense_tokens=dense_tokens, lsa_tokens=lsa_tokens
    )
    assert aligned["first_divergence_pos"] == 56

    pairs = [
        lq.PairedItemResult(
            item_id=f"item-{i:02d}",
            split="dev" if i < 4 else "heldout",
            task_type=lq.BUILTIN_TASK_TYPES[i % 4],
            seed=42,
            expected="OK-748",
            dense_text="OK-748",
            lsa_text="OK-748",
            dense_correct=True,
            lsa_correct=True,
            dense_tokens=tuple(dense_tokens),
            lsa_tokens=tuple(lsa_tokens),
            forward_klds=tuple(aligned["forward_klds"]),
            symmetric_klds=tuple(aligned["symmetric_klds"]),
            top1_matches=tuple(aligned["top1_matches"]),
            first_divergence_pos=aligned["first_divergence_pos"],
        )
        for i in range(8)
    ]

    report = lq.evaluate_paired_results(pairs, cohort_size=8)
    assert report["verdict"] == "KEEP-QUALITY"
    assert report["accuracy"]["acc_delta_pts"] == pytest.approx(0.0)
    assert report["kld"]["mean_kld"] == pytest.approx(0.0019, abs=0.0002)
    assert report["diagnostics"]["gating"] is False
    assert report["diagnostics"]["first_divergence_pos"] == 56
    assert report["diagnostics"]["top1_agreement_rate"] == pytest.approx(63.0 / 64.0)
    assert report["diagnostics"]["greedy_identical_rate"] == pytest.approx(0.0)


def _make_pair(
    item_id: str,
    *,
    dense_ok: bool,
    lsa_ok: bool,
    fwd_klds: tuple[float, ...] = (0.001,),
) -> lq.PairedItemResult:
    return lq.PairedItemResult(
        item_id=item_id,
        split="dev",
        task_type="ruler_needle",
        seed=42,
        expected="ANS",
        dense_text="ANS" if dense_ok else "WRONG",
        lsa_text="ANS" if lsa_ok else "WRONG",
        dense_correct=dense_ok,
        lsa_correct=lsa_ok,
        forward_klds=fwd_klds,
        symmetric_klds=fwd_klds,
        top1_matches=(True,) * len(fwd_klds),
    )


def test_true_quality_drops_and_interim_futility() -> None:
    # 1. Accuracy drop >= threshold (10 items, 10/10 vs 8/10 -> -20 pts < -1.0 pt)
    acc_drop_pairs = [
        _make_pair(f"i-{i}", dense_ok=True, lsa_ok=(i < 8)) for i in range(10)
    ]
    res_acc = lq.evaluate_paired_results(acc_drop_pairs, cohort_size=10)
    assert res_acc["verdict"] == "DROP-QUALITY"
    assert res_acc["accuracy"]["acc_delta_pts"] == pytest.approx(-20.0)

    # 2. Mean KLD breach (> 0.01) even with identical accuracy -> DROP-QUALITY
    kld_mean_pairs = [
        _make_pair(f"i-{i}", dense_ok=True, lsa_ok=True, fwd_klds=(0.025,))
        for i in range(4)
    ]
    res_mean_kld = lq.evaluate_paired_results(kld_mean_pairs, cohort_size=4)
    assert res_mean_kld["verdict"] == "DROP-QUALITY"

    # 3. p99 KLD breach (> 0.05) even when mean_kld <= 0.01 -> DROP-QUALITY
    # 199 tokens at 0.001 + 1 spike at 0.12 -> mean = 0.001595 <= 0.01, p99 ~= 0.001..0.12
    # Wait: linear quantile at 0.99 of 200 items: pos = 0.99 * 199 = 197.01 -> need 3 spikes out of 200.
    spike_klds = (0.001,) * 197 + (0.12,) * 3
    # mean = (197*0.001 + 0.36)/200 = 0.002785 <= 0.01, p99 = 0.12 > 0.05
    p99_breach_pairs = [
        _make_pair("i-0", dense_ok=True, lsa_ok=True, fwd_klds=spike_klds)
    ]
    res_p99 = lq.evaluate_paired_results(p99_breach_pairs, cohort_size=1)
    assert res_p99["kld"]["mean_kld"] <= 0.01
    assert res_p99["kld"]["p99_kld"] > 0.05
    assert res_p99["verdict"] == "DROP-QUALITY"

    # 4. 50% interim checkpoint (futility-only):
    # -2.0 pts (< -1.0 full gate, but > -3.0 futility gate) -> CONTINUE (NOT DROP, NOT KEEP)
    # 50 items out of 100: 50 dense ok, 49 lsa ok -> -2.0 pts
    interim_ok_pairs = [
        _make_pair(f"i-{i}", dense_ok=True, lsa_ok=(i < 49)) for i in range(50)
    ]
    res_interim_ok = lq.evaluate_paired_results(
        interim_ok_pairs, cohort_size=100, interim_50pct=True
    )
    assert res_interim_ok["verdict"] == "CONTINUE"

    # -4.0 pts at 50% interim -> DROP-QUALITY (futility stop)
    interim_futile_pairs = [
        _make_pair(f"i-{i}", dense_ok=True, lsa_ok=(i < 48)) for i in range(50)
    ]
    res_interim_bad = lq.evaluate_paired_results(
        interim_futile_pairs, cohort_size=100, interim_50pct=True
    )
    assert res_interim_bad["verdict"] == "DROP-QUALITY"

    # 5. Incomplete coverage -> INCONCLUSIVE
    res_inc = lq.evaluate_paired_results(acc_drop_pairs[:5], cohort_size=10)
    assert res_inc["verdict"] == "INCONCLUSIVE"


def test_post_divergence_mismatched_prefix_kld_does_not_gate() -> None:
    """Greedy tie flip at pos 2: later floor-clamped KLDs are diagnostic only."""
    klds = (0.000178, 0.0002, 0.002) + (27.631,) * 13
    pairs = [
        replace(
            _make_pair(f"i-{i}", dense_ok=True, lsa_ok=True, fwd_klds=klds),
            first_divergence_pos=2,
        )
        for i in range(4)
    ]
    report = lq.evaluate_paired_results(pairs, cohort_size=4)
    assert report["verdict"] == "KEEP-QUALITY"
    assert report["kld"]["n_tokens"] == 12
    assert report["kld"]["max_kld"] == pytest.approx(0.002)
    assert report["kld"]["max_sym_kld"] == pytest.approx(0.002)
    assert report["by_split"]["dev"]["mean_kld"] <= 0.002
    assert report["by_task_type"]["ruler_needle"]["mean_kld"] <= 0.002
    raw = report["diagnostics"]["free_running_post_divergence_kld"]
    assert raw["n_same_prefix_tokens"] == 12
    assert raw["n_post_divergence_tokens"] == 52
    assert raw["raw_all_token_mean_kld"] > 20.0


def test_replay_skips_checkpoint_header(tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt.jsonl"
    rows = [
        {"record_type": "checkpoint_header", "manifest_sha256": "x"},
        {"item_id": "i-0", "dense_correct": True, "lsa_correct": True},
    ]
    ckpt.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert [p.item_id for p in lq.load_replay_records(ckpt)] == ["i-0"]


def test_mcnemar_symmetry_exact_values_and_cis() -> None:
    assert lq.mcnemar_exact(0, 0) == pytest.approx(1.0)
    assert lq.mcnemar_exact(1, 0) == pytest.approx(1.0)
    assert lq.mcnemar_exact(0, 1) == pytest.approx(1.0)
    assert lq.mcnemar_exact(6, 0) == pytest.approx(2.0 * (0.5**6), rel=1e-12)
    assert lq.mcnemar_exact(7, 2) == pytest.approx(lq.mcnemar_exact(2, 7), rel=1e-12)
    # Large-n overflow check
    assert 0.0 <= lq.mcnemar_exact(600, 550) <= 1.0
    assert lq.mcnemar_exact(600, 550) == pytest.approx(lq.mcnemar_exact(550, 600), rel=1e-12)

    lo, hi = lq.wilson_ci(8, 10)
    assert 0.0 <= lo < 0.8 < hi <= 1.0

    pairs = [(1.0, 1.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    d1, l1, h1 = lq.paired_bootstrap_ci(pairs, iters=500, seed=99)
    d2, l2, h2 = lq.paired_bootstrap_ci(pairs, iters=500, seed=99)
    assert (d1, l1, h1) == (d2, l2, h2)
    assert l1 <= d1 <= h1


def test_loopback_http_paired_runner_and_incremental_checkpoint_resume(tmp_path: Path) -> None:
    cohort = lq.build_builtin_32k_cohort(items_per_task=2, nominal_tokens=256, seed=77)
    assert len(cohort.items) == 8
    expected_by_prompt = {it.prompt: it.expected for it in cohort.items}

    dense_calls: list[str] = []
    lsa_calls: list[str] = []

    def _make_handler(is_lsa: bool, call_log: list[str]):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = body["prompt"]
                call_log.append(prompt[:32])
                ans = expected_by_prompt[prompt]
                steps = [
                    _make_top2_step(0.95 if not is_lsa else 0.945),
                    _make_top2_step(0.96 if not is_lsa else 0.955),
                ]
                resp = {
                    "content": ans,
                    "tokens": [10, 10] if not is_lsa else [10, 10],
                    "completion_probabilities": steps,
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        return Handler

    dense_srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(False, dense_calls))
    lsa_srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(True, lsa_calls))
    t_dense = threading.Thread(target=dense_srv.serve_forever, daemon=True)
    t_lsa = threading.Thread(target=lsa_srv.serve_forever, daemon=True)
    t_dense.start()
    t_lsa.start()

    try:
        dense_url = f"http://127.0.0.1:{dense_srv.server_address[1]}"
        lsa_url = f"http://127.0.0.1:{lsa_srv.server_address[1]}"
        ckpt = tmp_path / "checkpoint.jsonl"

        # Phase 1: run first 3 items and stop
        part1 = lq.run_paired_http(
            cohort,
            dense_url=dense_url,
            lsa_url=lsa_url,
            checkpoint_path=ckpt,
            max_items=3,
        )
        assert len(part1) == 3
        assert len(dense_calls) == 3
        assert len(lsa_calls) == 3
        assert len(ckpt.read_text(encoding="utf-8").splitlines()) == 4  # 1 header + 3 pairs

        # Phase 2: resume from checkpoint -> only remaining 5 items hit HTTP servers
        part2 = lq.run_paired_http(
            cohort,
            dense_url=dense_url,
            lsa_url=lsa_url,
            checkpoint_path=ckpt,
        )
        assert len(part2) == 8
        assert len(dense_calls) == 8
        assert len(lsa_calls) == 8
        assert len(ckpt.read_text(encoding="utf-8").splitlines()) == 9  # 1 header + 8 pairs

        report = lq.evaluate_paired_results(
            part2, cohort_size=len(cohort.items), manifest_sha256=cohort.manifest_sha256
        )
        assert report["verdict"] == "KEEP-QUALITY"
        assert report["accuracy"]["dense_acc"] == pytest.approx(1.0)
        assert report["accuracy"]["lsa_acc"] == pytest.approx(1.0)

        # Manifest mismatch on checkpoint resume fails closed
        other_cohort = lq.build_builtin_32k_cohort(items_per_task=2, nominal_tokens=256, seed=88)
        with pytest.raises(ValueError, match="manifest SHA-256 mismatch"):
            lq.run_paired_http(
                other_cohort,
                dense_url=dense_url,
                lsa_url=lsa_url,
                checkpoint_path=ckpt,
            )
    finally:
        dense_srv.shutdown()
        lsa_srv.shutdown()
        dense_srv.server_close()
        lsa_srv.server_close()


def test_cli_dry_run_and_replay_json(tmp_path: Path) -> None:
    out_dry = tmp_path / "dry.json"
    rc_dry = lq.main(
        [
            "--dry-run",
            "--builtin-items-per-task",
            "2",
            "--builtin-nominal-tokens",
            "256",
            "--output",
            str(out_dry),
        ]
    )
    assert rc_dry == 0
    dry_report = json.loads(out_dry.read_text(encoding="utf-8"))
    assert dry_report["verdict"] == "KEEP-QUALITY"
    assert dry_report["diagnostics"]["first_divergence_pos"] == 56

    # Replay JSONL with per-arm records -> DROP-QUALITY on high KLD
    replay_jsonl = tmp_path / "replay.jsonl"
    rows = [
        {
            "item_id": "item-0",
            "arm": "dense",
            "expected": "VAL_1",
            "content": "VAL_1",
            "logprobs": [{"top_logprobs": [{"id": 1, "logprob": math.log(0.95)}, {"id": 2, "logprob": math.log(0.05)}]}],
        },
        {
            "item_id": "item-0",
            "arm": "lsa",
            "expected": "VAL_1",
            "content": "VAL_1",
            "logprobs": [{"top_logprobs": [{"id": 1, "logprob": math.log(0.55)}, {"id": 2, "logprob": math.log(0.45)}]}],
        },
    ]
    replay_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_rep = tmp_path / "replay_out.json"
    rc_rep = lq.main(["--replay-json", str(replay_jsonl), "--output", str(out_rep)])
    assert rc_rep == 1
    rep_report = json.loads(out_rep.read_text(encoding="utf-8"))
    assert rep_report["verdict"] == "DROP-QUALITY"
