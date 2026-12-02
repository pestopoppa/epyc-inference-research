"""Unit tests for INF-80 QUANT-LOOPCHK-AND-GATE-1 (`scripts/benchmark/quant_loopchk.py`).

Covers:
  - Clean-room streaming `LoopCatalystDetector` exact `(n=30, k=20)` boundaries
  - `(10, 10)` vs `(30, 20)` benign math repetition fixtures (`S3C-04` App. A.3)
  - Rolling-200 `p_top1 > 0.95` & `30-gram >= 3` early-onset catalyst + EOS-skip rules
  - `</think>` termination rate, `whitespace_tail_cut`, and paired transition strata
  - `KLD_H80` (top-20% highest-entropy tokens KLD) & `llama-server` payload formats
  - Dual-T (`T=0.0` + `T=0.7`) `R_len <= 1.10` gate & hidden CoT bloat detection
  - `min_trace_frac = 0.05` safe curve aggregation & plot-ready JSON receipt emission + CLI
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

_BENCH_DIR = Path(__file__).resolve().parents[1] / "scripts" / "benchmark"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import quant_loopchk as ql  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_clean_reasoning_trace(
    *,
    prompt_id: str,
    think_body_len: int = 80,
    answer_len: int = 10,
    p_top1: float = 0.80,
    include_think_close: bool = True,
    finish_reason: str = "stop",
    difficulty: str = "hard",
    wrong: bool = False,
    token_offset: int = 0,
    format_style: str = "top_logprobs",
    trailing_spaces: int = 0,
) -> dict:
    tokens: list[tuple[int, str]] = [(151667, "<think>")]
    base = 20000 + token_offset * 1000
    for i in range(think_body_len):
        tokens.append((base + i, f" r_{prompt_id}_{i}"))
    if include_think_close:
        tokens.append((151668, "</think>"))
    for j in range(answer_len):
        tokens.append((base + 500 + j, f" a_{j}"))
    if trailing_spaces > 0:
        # Emit whitespace tokens at the end to simulate whitespace-tail degeneration
        chunk = " " * 20
        n_chunks = math.ceil(trailing_spaces / len(chunk))
        for k in range(n_chunks):
            tokens.append((99000 + k, chunk))
    eos = (151645, "<|im_end|>") if finish_reason == "stop" else None
    return ql.build_llama_completion_payload(
        tokens,
        p_top1_schedule=[p_top1] * len(tokens),
        finish_reason=finish_reason,
        eos_token=eos,
        prompt_id=prompt_id,
        difficulty=difficulty,
        wrong=wrong,
        format_style=format_style,
    )


# ---------------------------------------------------------------------------
# 1. Streaming LoopCatalystDetector: exact (n=30, k=20) & boundaries
# ---------------------------------------------------------------------------


def test_detector_exact_30_20_boundary_19_vs_20_repeats():
    phrase = list(range(100, 130))  # exact 30 tokens
    prefix = list(range(1, 21))     # 20 unique prefix tokens

    det19 = ql.LoopCatalystDetector(ngram_n=30, hard_loop_k=20)
    for tok in prefix + phrase * 19:
        det19.update(tok, p_top1=0.80)
    s19 = det19.summary()
    assert s19["max_ngram_count"] == 19
    assert s19["hard_loop"] is False
    assert s19["hard_loop_step"] is None
    assert s19["first_repeat3_step"] == len(prefix) + 3 * 30
    assert s19["standard_nk"] is True

    det20 = ql.LoopCatalystDetector(ngram_n=30, hard_loop_k=20)
    for tok in prefix + phrase * 20:
        det20.update(tok, p_top1=0.80)
    s20 = det20.summary()
    assert s20["max_ngram_count"] == 20
    assert s20["hard_loop"] is True
    assert s20["hard_loop_step"] == len(prefix) + 20 * 30
    assert s20["unique_ngram_ratio"] < 0.2


def test_detector_catches_short_periodic_and_single_token_loops():
    # 10-token phrase repeated back-to-back 25 times -> 30-grams repeat > 20x
    det_short = ql.LoopCatalystDetector(ngram_n=30, hard_loop_k=20)
    for tok in list(range(10)) * 25:
        det_short.update(tok)
    assert det_short.summary()["hard_loop"] is True

    # Single token repeated 48 times -> 19 30-grams (not yet 20); 49th triggers exact k=20
    det_single = ql.LoopCatalystDetector(ngram_n=30, hard_loop_k=20)
    for _ in range(48):
        det_single.update(7)
    assert det_single.hard_loop is False
    det_single.update(7)
    assert det_single.hard_loop is True
    assert det_single.hard_loop_step == 49


def test_detector_streaming_matches_batch_completion_probabilities():
    canary = ql.make_synthetic_looping_canary(phrase_len=30, repeats=24, prefix_len=40)
    entries = canary["completion_probabilities"]

    det_batch = ql.LoopCatalystDetector()
    sum_batch = det_batch.feed_completion_probabilities(entries)

    det_stream = ql.LoopCatalystDetector()
    for e in entries:
        dist, key, text, best_is_eos = ql.extract_token_distribution(e)
        det_stream.update(key, p_top1=max(dist.values()), is_eos=best_is_eos, token_text=text)
    sum_stream = det_stream.summary()

    assert sum_stream == sum_batch
    assert sum_batch["hard_loop"] is True
    assert sum_batch["catalyst_triggered"] is True
    assert sum_batch["first_repeat3_step"] <= sum_batch["catalyst_onset_step"] < sum_batch["hard_loop_step"]


def test_detector_validation_rejects_invalid_params():
    with pytest.raises(ValueError, match="ngram_n"):
        ql.LoopCatalystDetector(ngram_n=0)
    with pytest.raises(ValueError, match="hard_loop_k"):
        ql.LoopCatalystDetector(hard_loop_k=1)
    with pytest.raises(ValueError, match="catalyst_window"):
        ql.LoopCatalystDetector(catalyst_window=0)
    with pytest.raises(ValueError, match="catalyst_p_top1"):
        ql.LoopCatalystDetector(catalyst_p_top1=1.5)
    with pytest.raises(ValueError, match="catalyst_repeat_k"):
        ql.LoopCatalystDetector(catalyst_repeat_k=1)


# ---------------------------------------------------------------------------
# 2. (10, 10) vs (30, 20) benign math repetition fixtures
# ---------------------------------------------------------------------------


def test_benign_math_fixture_10_10_false_positive_vs_30_20_clean():
    math_payload = ql.make_benign_math_fixture(motif_len=10, motif_repeats=15, spacer_len=25)
    entries = math_payload["completion_probabilities"]

    det_10_10 = ql.LoopCatalystDetector(ngram_n=10, hard_loop_k=10)
    res_10_10 = det_10_10.feed_completion_probabilities(entries)

    det_30_20 = ql.LoopCatalystDetector(ngram_n=30, hard_loop_k=20)
    res_30_20 = det_30_20.feed_completion_probabilities(entries)

    assert res_10_10["standard_nk"] is False
    assert res_10_10["hard_loop"] is True
    assert res_10_10["max_ngram_count"] == 15

    assert res_30_20["standard_nk"] is True
    assert res_30_20["hard_loop"] is False
    assert res_30_20["max_ngram_count"] == 1


def test_real_math_algebra_text_10_10_vs_30_20_and_gate_nk_guard():
    # 12 distinct proof steps each reusing a 10-word algebraic template
    steps = [
        f"Therefore we substitute x = 2 k + 1 into equation {i} yielding residual polynomial "
        f"a_{i} z^2 + b_{i} z + c_{i} = {i * 7 + 3} modulo prime {101 + 2 * i} ."
        for i in range(1, 13)
    ]
    text = "<think> " + " ".join(steps) + " </think> \\boxed{17}"
    rec = {"id": "math_proof", "text": text, "finish_reason": "stop", "wrong": False}

    tr_10_10 = ql.analyze_trace(rec, ngram_n=10, hard_loop_k=10)
    tr_30_20 = ql.analyze_trace(rec, ngram_n=30, hard_loop_k=20)
    assert tr_10_10["hard_loop"] is True
    assert tr_30_20["hard_loop"] is False
    assert tr_30_20["think_closed"] is True

    # Formal gate forbids (10, 10) unless allow_nonstandard_nk=True
    with pytest.raises(ValueError, match="Non-standard"):
        ql.evaluate_arm_pair([rec], [rec], ngram_n=10, hard_loop_k=10)

    # Explicitly permitted for diagnostic comparison
    diag = ql.evaluate_arm_pair([rec], [rec], ngram_n=10, hard_loop_k=10, allow_nonstandard_nk=True)
    assert diag["detector_config"]["standard_nk"] is False
    assert diag["arms"]["candidate"]["hard_loop_count"] == 1


# ---------------------------------------------------------------------------
# 3. Rolling-200 p_top1 > 0.95 & 30-gram >= 3 catalyst & EOS-skip
# ---------------------------------------------------------------------------


def test_catalyst_requires_both_high_rolling_p_top1_and_repeat3():
    # Case A: high p_top1 (0.99) over 260 unique tokens -> NO catalyst
    det_conf_unique = ql.LoopCatalystDetector()
    for t in range(260):
        det_conf_unique.update(t, p_top1=0.99)
    assert det_conf_unique.catalyst_onset_step is None
    assert det_conf_unique.max_rolling_p_top1 == pytest.approx(0.99)

    # Case B: 30-gram repeated 5x with low p_top1 (0.70) -> NO catalyst
    det_low_p = ql.LoopCatalystDetector()
    phrase = list(range(30))
    for tok in list(range(100, 220)) + phrase * 5:
        det_low_p.update(tok, p_top1=0.70)
    assert det_low_p.max_ngram_count == 5
    assert det_low_p.catalyst_onset_step is None

    # Case C: exact boundary p_top1 == 0.95 (strict >) -> NO catalyst; 0.955 -> TRIGGERS
    det_eq = ql.LoopCatalystDetector(catalyst_window=200, catalyst_p_top1=0.95)
    for tok in list(range(500, 620)) + phrase * 4:
        det_eq.update(tok, p_top1=0.95)
    assert det_eq.catalyst_onset_step is None

    det_gt = ql.LoopCatalystDetector(catalyst_window=200, catalyst_p_top1=0.95)
    for tok in list(range(500, 620)) + phrase * 4:
        det_gt.update(tok, p_top1=0.955)
    assert det_gt.catalyst_onset_step is not None
    assert det_gt.catalyst_onset_step >= 200
    assert det_gt.hard_loop is False  # Caught long before k=20!


def test_catalyst_does_not_fire_before_full_200_window_and_fires_when_repeat3_arrives():
    # Fewer than 200 tokens with repeat >= 3 and p_top1 = 0.99 -> must wait for window=200
    phrase = list(range(30))
    det_short = ql.LoopCatalystDetector(catalyst_window=200)
    for tok in phrase * 4:  # 120 tokens < 200
        det_short.update(tok, p_top1=0.99)
    assert det_short.max_ngram_count == 4
    assert det_short.catalyst_onset_step is None

    # Saturated rolling-200 p_top1 FIRST, then 30-gram reaches 3rd copy at step 290
    det_late_rep = ql.LoopCatalystDetector(catalyst_window=200)
    for tok in list(range(1000, 1200)):  # 200 unique tokens at p_top1=0.98
        det_late_rep.update(tok, p_top1=0.98)
    assert det_late_rep.catalyst_onset_step is None
    for tok in phrase * 3:  # 90 tokens -> reaches repeat 3 at exact step 290
        det_late_rep.update(tok, p_top1=0.98)
    assert det_late_rep.first_repeat3_step == 290
    assert det_late_rep.catalyst_onset_step == 290


def test_eos_skip_discipline_and_id_only_entries():
    entries = [
        # ID-only entry without "token" key must NOT be misclassified as "" EOS
        {"id": 42, "prob": 0.85, "top_probs": [{"id": 42, "prob": 0.85}, {"id": 43, "prob": 0.15}]},
        # Explicit empty-string greedy token IS EOS (plot_root_visit_probs.py:148-150)
        {"id": 10, "token": "a", "prob": 0.2, "top_probs": [{"id": 0, "token": "", "prob": 0.8}, {"id": 10, "token": "a", "prob": 0.2}]},
        # Explicit <|im_end|> terminal step IS EOS
        {"id": 151645, "token": "<|im_end|>", "prob": 0.99, "top_probs": [{"id": 151645, "token": "<|im_end|>", "prob": 0.99}]},
        # Numeric eos_token_ids match IS EOS even when token string is absent
        {"id": 99999, "prob": 0.99, "top_probs": [{"id": 99999, "prob": 0.99}]},
    ]
    det = ql.LoopCatalystDetector(eos_token_ids={99999})
    res = det.feed_completion_probabilities(entries)
    assert res["tokens_seen"] == 4
    assert res["eos_skipped_steps"] == 3
    assert len(det.p_top1_trace) == 1
    assert det.p_top1_trace[0] == pytest.approx(0.85)


# ---------------------------------------------------------------------------
# 4. KLD_H80 & llama-server completion_probabilities format compatibility
# ---------------------------------------------------------------------------


def test_kld_h80_exact_analytical_values_and_s2d02_blindspot():
    # 80 low-entropy tokens (KL=0) + 20 high-entropy tokens (P=(0.5,0.5), Q=(0.9,0.1))
    ref, cand = ql.make_kld_h80_fixture(
        n_tokens=100,
        high_ent_frac=0.20,
        low_ent_p=(0.99, 0.01),
        low_ent_q=(0.99, 0.01),
        high_ent_p=(0.50, 0.50),
        high_ent_q=(0.90, 0.10),
    )
    res = ql.compute_kld_h80(
        ref["completion_probabilities"], cand["completion_probabilities"]
    )
    expected_kl_high = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
    assert res["measured"] is True
    assert res["n_aligned"] == 100
    assert res["n_h80"] == 20
    assert res["h80_frac"] == pytest.approx(0.20)
    assert res["kld_h80"] == pytest.approx(expected_kl_high, rel=1e-6)
    assert res["kld_low80"] == pytest.approx(0.0, abs=1e-9)
    assert res["kld_overall"] == pytest.approx(0.20 * expected_kl_high, rel=1e-6)
    assert res["kld_h80_ratio"] == pytest.approx(5.0, rel=1e-6)
    assert res["entropy_kld_spearman"] == pytest.approx(1.0, abs=1e-6)
    assert res["hesitation_top20_rate_h80_ref"] == pytest.approx(1.0)
    assert res["hesitation_top20_rate_h80_cand"] == pytest.approx(1.0)

    # S2D-02 blind-spot: overall KLD <= 0.03 (PASSES M1) while KLD_H80 ratio == 5.0 > 4.0 (WARNS M2!)
    # Solve P=(0.5,0.5) vs Q=(0.71,0.29): KL_high ~ 0.098 -> KLD_overall ~ 0.0196 <= 0.03
    ref_b, cand_b = ql.make_kld_h80_fixture(
        n_tokens=100,
        high_ent_frac=0.20,
        low_ent_p=(0.99, 0.01),
        low_ent_q=(0.99, 0.01),
        high_ent_p=(0.50, 0.50),
        high_ent_q=(0.71, 0.29),
    )
    traces = [_make_clean_reasoning_trace(prompt_id=f"p{i}", token_offset=i) for i in range(4)]
    gate = ql.evaluate_arm_pair(
        traces, traces, teacher_forced_pairs=[(ref_b, cand_b)]
    )
    assert gate["metrics"]["metric_1_kld"]["status"] == "PASS"
    assert gate["metrics"]["metric_1_kld"]["kld"] < 0.03
    assert gate["metrics"]["metric_2_kld_h80"]["status"] == "WARN"
    assert gate["metrics"]["metric_2_kld_h80"]["kld_h80_ratio"] == pytest.approx(5.0, rel=1e-5)
    assert gate["verdict"] == "WARN"


def test_kld_h80_identical_and_truncated_topk_and_all_payload_shapes():
    # Identical distributions -> exact 0.0 KLD
    ref, _ = ql.make_kld_h80_fixture(n_tokens=50)
    zero_res = ql.compute_kld_h80(
        ref["completion_probabilities"], ref["completion_probabilities"]
    )
    assert zero_res["kld_overall"] == pytest.approx(0.0, abs=1e-12)
    assert zero_res["kld_h80"] == pytest.approx(0.0, abs=1e-12)
    assert zero_res["kld_h80_ratio"] == 0.0

    # Truncated top-k distributions (sum < 1.0) with disjoint tail tokens -> KL >= 0
    kl_trunc = ql.token_kld_nats({1: 0.5, 2: 0.2}, {1: 0.4, 3: 0.3})
    assert kl_trunc > 0.0 and math.isfinite(kl_trunc)

    # All payload container variants: top_probs, __verbose, OpenAI choices[0].logprobs.content, legacy probs
    p_top_probs = _make_clean_reasoning_trace(prompt_id="tp", format_style="top_probs")
    entries_tp, src_tp = ql.extract_completion_probabilities(p_top_probs)
    assert src_tp == "completion_probabilities" and len(entries_tp) > 0

    verbose_payload = {"__verbose": {"completion_probabilities": entries_tp}, "content": p_top_probs["content"]}
    entries_v, src_v = ql.extract_completion_probabilities(verbose_payload)
    assert src_v == "__verbose.completion_probabilities" and len(entries_v) == len(entries_tp)

    oai_payload = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"reasoning_content": "step1 step2", "content": "42"},
                "logprobs": {
                    "content": [
                        {"token": "Wait", "logprob": -0.693147, "top_logprobs": [{"token": "Wait", "logprob": -0.693147}, {"token": "Go", "logprob": -0.693147}]},
                        {"token": "</think>", "logprob": -0.01, "top_logprobs": [{"token": "</think>", "logprob": -0.01}, {"token": "x", "logprob": -4.605}]},
                    ]
                },
            }
        ]
    }
    entries_oai, src_oai = ql.extract_completion_probabilities(oai_payload)
    assert src_oai == "choices[0].logprobs.content" and len(entries_oai) == 2
    assert "</think>" in ql.extract_response_text(oai_payload)
    kld_oai = ql.compute_kld_h80(entries_oai, entries_oai)
    assert kld_oai["measured"] is True and kld_oai["kld_overall"] == pytest.approx(0.0, abs=1e-9)

    legacy_entry = {"content": "hello", "probs": [{"tok_str": "hello", "prob": 0.9}, {"tok_str": "hi", "prob": 0.1}]}
    dist_leg, key_leg, text_leg, eos_leg = ql.extract_token_distribution(legacy_entry)
    assert key_leg == "hello" and text_leg == "hello" and eos_leg is False
    assert dist_leg["hello"] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# 5. </think> termination rate, whitespace_tail_cut & transition strata
# ---------------------------------------------------------------------------


def test_think_termination_multitoken_and_drop_gate():
    # Multi-token split of </think>: ["<think>", " a", " b", "</", "think", ">", " 42"]
    tokens = [
        (1, "<think>"),
        (2, " a"),
        (3, " b"),
        (4, "</"),
        (5, "think"),
        (6, ">"),
        (7, " 42"),
    ]
    payload = ql.build_llama_completion_payload(tokens, finish_reason="stop", prompt_id="split")
    tr = ql.analyze_trace(payload)
    assert tr["think_closed"] is True
    assert tr["think_tokens"] == 6
    assert tr["total_tokens"] == 7

    # Reference 10/10 closed vs candidate 9/10 closed -> 10 pp drop > 3 pp -> FAIL
    ref = [_make_clean_reasoning_trace(prompt_id=f"p{i}", token_offset=i) for i in range(10)]
    cand = [
        _make_clean_reasoning_trace(prompt_id="p0", token_offset=0, include_think_close=False, finish_reason="stop"),
        *[_make_clean_reasoning_trace(prompt_id=f"p{i}", token_offset=i) for i in range(1, 10)],
    ]
    res = ql.evaluate_arm_pair(ref, cand)
    m4 = res["metrics"]["metric_4_termination_and_loop"]
    assert m4["ref_think_closed_rate"] == pytest.approx(1.0)
    assert m4["cand_think_closed_rate"] == pytest.approx(0.9)
    assert m4["think_close_drop_pp"] == pytest.approx(10.0)
    assert m4["flags"]["think_close_drop"] is True
    assert m4["status"] == "FAIL"
    assert res["verdict"] == "FAIL"


def test_whitespace_tail_cut_and_p50c_transition_strata():
    assert ql.is_whitespace_tail_cut("answer" + " " * 400, cut_off=True) is True
    assert ql.is_whitespace_tail_cut("answer" + "\n\t " * 140, cut_off=True) is True
    assert ql.is_whitespace_tail_cut("answer" + " " * 400, cut_off=False) is False
    assert ql.is_whitespace_tail_cut(" " * 399, cut_off=True) is False
    assert ql.is_whitespace_tail_cut(" " * 400 + "x", cut_off=True) is False

    # 10 prompts: 8 originally_finished, 2 originally_cut (20% <= futility threshold)
    ref = [
        *[
            _make_clean_reasoning_trace(prompt_id=f"p{i}", token_offset=i, finish_reason="stop", wrong=False)
            for i in range(8)
        ],
        *[
            _make_clean_reasoning_trace(
                prompt_id=f"p{i}", token_offset=i, include_think_close=False, finish_reason="length", wrong=True
            )
            for i in range(8, 10)
        ],
    ]
    # Candidate rescues p8, loses p0, and hits a whitespace-tail cut on p9
    cand = [
        _make_clean_reasoning_trace(prompt_id="p0", token_offset=0, finish_reason="stop", wrong=True),
        *[
            _make_clean_reasoning_trace(prompt_id=f"p{i}", token_offset=i, finish_reason="stop", wrong=False)
            for i in range(1, 8)
        ],
        _make_clean_reasoning_trace(prompt_id="p8", token_offset=8, finish_reason="stop", wrong=False),
        _make_clean_reasoning_trace(
            prompt_id="p9",
            token_offset=9,
            include_think_close=False,
            finish_reason="length",
            wrong=True,
            trailing_spaces=420,
        ),
    ]
    res = ql.evaluate_arm_pair(ref, cand)
    ts = res["transition_strata"]
    assert ts["originally_finished"]["n"] == 8
    assert ts["originally_finished"]["losses"] == 1
    assert ts["originally_finished"]["rescues"] == 0
    assert ts["originally_cut"]["n"] == 2
    assert ts["originally_cut"]["cand_finished"] == 1
    assert ts["originally_cut"]["rescues"] == 1
    assert res["arms"]["candidate"]["whitespace_tail_cut_count"] == 1
    assert res["metrics"]["metric_4_termination_and_loop"]["flags"]["whitespace_tail_cut"] is True
    assert res["arms"]["candidate"]["accuracy_when_terminated"] == pytest.approx(8 / 9)


# ---------------------------------------------------------------------------
# 6. Dual-T R_len <= 1.10, hidden CoT bloat, futility & fail-closed checks
# ---------------------------------------------------------------------------


def test_dual_temperature_full_pass_receipt_from_completion_probabilities():
    # 5 prompts (3 hard, 2 easy) with R_len = 1.05 <= 1.10, low KLD, 0 loops, 100% </think>
    def _cohort(body_len: int) -> list[dict]:
        return [
            _make_clean_reasoning_trace(
                prompt_id=f"p{i}",
                think_body_len=body_len,
                difficulty="hard" if i < 3 else "easy",
                token_offset=i,
                wrong=False,
            )
            for i in range(5)
        ]

    tf_ref, tf_cand = ql.make_kld_h80_fixture(
        n_tokens=100,
        high_ent_frac=0.20,
        low_ent_p=(0.95, 0.05),
        low_ent_q=(0.94, 0.06),
        high_ent_p=(0.50, 0.50),
        high_ent_q=(0.55, 0.45),
    )
    receipt = ql.evaluate_dual_temperature_gate(
        greedy_ref=_cohort(100),
        greedy_cand=_cohort(105),
        serving_ref=_cohort(100),
        serving_cand=_cohort(108),
        teacher_forced_pairs=[(tf_ref, tf_cand)],
    )
    assert receipt["schema_version"] == ql.SCHEMA_VERSION
    assert receipt["mode"] == "dual_temperature"
    assert receipt["verdict"] == "PASS"
    assert receipt["passed"] is True
    assert receipt["complete_4_metric"] is True
    assert receipt["metrics"]["metric_1_kld"]["status"] == "PASS"
    assert receipt["metrics"]["metric_2_kld_h80"]["status"] == "PASS"
    assert receipt["metrics"]["metric_3_r_len"]["status"] == "PASS"
    assert receipt["metrics"]["metric_3_r_len"]["r_len_greedy"] <= 1.10
    assert receipt["metrics"]["metric_3_r_len"]["r_len_serving"] <= 1.10
    assert receipt["metrics"]["metric_3_r_len"]["hidden_cot_bloat_detected"] is False
    assert receipt["metrics"]["metric_4_termination_and_loop"]["status"] == "PASS"
    assert set(receipt["arms"]["greedy_t0"]["arms"]["candidate"]["difficulty_strata"]) == {"easy", "hard"}

    # Full JSON serializability check
    encoded = json.dumps(receipt)
    decoded = json.loads(encoded)
    assert decoded["verdict"] == "PASS"


def test_dual_temperature_r_len_warn_fail_and_hidden_cot_bloat():
    def _cohort(body_len: int) -> list[dict]:
        return [
            _make_clean_reasoning_trace(prompt_id=f"p{i}", think_body_len=body_len, token_offset=i)
            for i in range(4)
        ]

    tf_ref, _ = ql.make_kld_h80_fixture(n_tokens=50)

    # WARN band: serving R_len ~ 1.18 (between 1.10 and 1.25), 0% loops -> hidden CoT bloat detected!
    warn_rec = ql.evaluate_dual_temperature_gate(
        greedy_ref=_cohort(100),
        greedy_cand=_cohort(104),
        serving_ref=_cohort(100),
        serving_cand=_cohort(118),
        teacher_forced_pairs=[(tf_ref, tf_ref)],
    )
    assert warn_rec["metrics"]["metric_3_r_len"]["status"] == "WARN"
    assert warn_rec["metrics"]["metric_3_r_len"]["hidden_cot_bloat_detected"] is True
    assert warn_rec["verdict"] == "WARN"
    assert warn_rec["passed"] is False

    # FAIL band: T=0 loops AND T=0.7 suppresses loops yet leaves R_len ~ 1.40 > 1.25
    greedy_cand_loop = [
        ql.make_synthetic_looping_canary(prompt_id="p0", repeats=22, wrong=True),
        *[_make_clean_reasoning_trace(prompt_id=f"p{i}", think_body_len=100, token_offset=i) for i in range(1, 4)],
    ]
    fail_rec = ql.evaluate_dual_temperature_gate(
        greedy_ref=_cohort(100),
        greedy_cand=greedy_cand_loop,
        serving_ref=_cohort(100),
        serving_cand=_cohort(142),
        teacher_forced_pairs=[(tf_ref, tf_ref)],
    )
    assert fail_rec["metrics"]["metric_3_r_len"]["status"] == "FAIL"
    assert fail_rec["metrics"]["metric_3_r_len"]["r_len_serving"] > 1.25
    assert fail_rec["metrics"]["metric_3_r_len"]["hidden_cot_bloat_detected"] is True
    assert fail_rec["metrics"]["metric_4_termination_and_loop"]["status"] == "FAIL"
    assert fail_rec["metrics"]["metric_4_termination_and_loop"]["greedy"]["cand_hard_loop_rate"] == pytest.approx(0.25)
    assert fail_rec["metrics"]["metric_4_termination_and_loop"]["serving"]["cand_hard_loop_rate"] == 0.0
    assert fail_rec["verdict"] == "FAIL"


def test_reference_futility_and_fail_closed_validation():
    # > 20% of reference prompts cut off (2 of 5 = 40%) -> redeclare-cap
    ref = [
        _make_clean_reasoning_trace(prompt_id=f"p{i}", finish_reason="length" if i < 2 else "stop", token_offset=i)
        for i in range(5)
    ]
    cand = [_make_clean_reasoning_trace(prompt_id=f"p{i}", finish_reason="stop", token_offset=i) for i in range(5)]
    res = ql.evaluate_arm_pair(ref, cand)
    assert res["verdict"] == "redeclare-cap"
    assert res["metrics"]["metric_4_termination_and_loop"]["reference_futility"] is True

    # Fail-closed coverage mismatch & duplicate IDs
    with pytest.raises(ValueError, match="coverage mismatch"):
        ql.evaluate_arm_pair(ref, cand[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        ql.evaluate_arm_pair([cand[0], cand[0]], [cand[0], cand[1]])


# ---------------------------------------------------------------------------
# 7. min_trace_frac = 0.05 safe aggregation & CLI end-to-end receipt
# ---------------------------------------------------------------------------


def test_min_trace_frac_005_right_tail_truncation_and_fp_precision():
    # 20 traces of length 100 (p=0.70) + 1 runaway outlier trace of length 500 (p=0.99)
    # n_traces = 21, min_trace_frac = 0.05 -> min_count = ceil(1.05) = 2
    traces = [[0.70] * 100 for _ in range(20)] + [[0.99] * 500]
    agg = ql.aggregate_catalyst_curves(traces, min_trace_frac=0.05)
    assert agg["n_traces"] == 21
    assert agg["min_count"] == 2
    assert agg["max_raw_steps"] == 500
    assert agg["plotted_steps"] == 100
    assert agg["truncated_tail_steps"] == 400
    assert agg["steps"][0] == 1 and agg["steps"][-1] == 100
    assert all(f >= 0.05 for f in agg["active_frac"])
    assert agg["mean"][-1] == pytest.approx((20 * 0.70 + 0.99) / 21)

    # IEEE-754 guard: 0.05 * 60 == 3.0000000000000004 must still yield min_count == 3
    traces60 = [[0.80] * 10 for _ in range(57)] + [[0.95] * 25 for _ in range(3)]
    agg60 = ql.aggregate_catalyst_curves(traces60, min_trace_frac=0.05)
    assert agg60["min_count"] == 3
    assert agg60["plotted_steps"] == 25
    assert agg60["counts"][-1] == 3

    with pytest.raises(ValueError, match="min_trace_frac"):
        ql.aggregate_catalyst_curves(traces, min_trace_frac=1.5)


def test_cli_canary_demo_and_analyze_emit_complete_json_receipt(tmp_path):
    demo_out = tmp_path / "demo_receipt.json"
    rc = ql.main(["canary-demo", "--out", str(demo_out)])
    assert rc == 0
    demo = json.loads(demo_out.read_text(encoding="utf-8"))
    assert demo["schema_version"] == ql.SCHEMA_VERSION
    assert demo["complete_4_metric"] is True
    assert demo["verdict"] == "FAIL"
    assert demo["plots"]["greedy_t0"]["candidate"]["p_top1_curve"]["min_trace_frac"] == 0.05
    assert demo["plots"]["greedy_t0"]["candidate"]["p_top1_curve"]["plotted_steps"] > 0

    # Round-trip CLI `analyze` on a dual-T capture JSON built from llama-server payloads
    ref_g = [_make_clean_reasoning_trace(prompt_id=f"q{i}", think_body_len=60, token_offset=i) for i in range(3)]
    cand_g = [_make_clean_reasoning_trace(prompt_id=f"q{i}", think_body_len=62, token_offset=i) for i in range(3)]
    tf_ref, _ = ql.make_kld_h80_fixture(n_tokens=40)
    capture_file = tmp_path / "dual_capture.json"
    capture_file.write_text(
        json.dumps(
            {
                "greedy": {"temperature": 0.0, "reference": ref_g, "candidate": cand_g},
                "serving": {"temperature": 0.7, "reference": ref_g, "candidate": cand_g},
                "teacher_forced_pairs": [{"reference": tf_ref, "candidate": tf_ref}],
            }
        ),
        encoding="utf-8",
    )
    out_file = tmp_path / "analyze_receipt.json"
    rc2 = ql.main(["analyze", str(capture_file), "--out", str(out_file)])
    assert rc2 == 0
    analyzed = json.loads(out_file.read_text(encoding="utf-8"))
    assert analyzed["verdict"] == "PASS"
    assert analyzed["passed"] is True
    assert analyzed["complete_4_metric"] is True
    assert analyzed["metrics"]["metric_1_kld"]["kld"] == pytest.approx(0.0, abs=1e-12)
    assert analyzed["metrics"]["metric_2_kld_h80"]["kld_h80"] == pytest.approx(0.0, abs=1e-12)
    assert analyzed["metrics"]["metric_3_r_len"]["r_len_max"] <= 1.10


# ---------------------------------------------------------------------------
# 8. QUANT-LOOPCHK-1 / QUANT-LOOPCHK-2: JSONL/JSON per-prompt labels & CLI
# ---------------------------------------------------------------------------


def test_quant_loopchk_dry_fixture_cli_labels_and_summary(tmp_path):
    out_top = tmp_path / "dry_top.json"
    rc1 = ql.main(["--dry-fixture", "--out", str(out_top)])
    assert rc1 == 0
    res = json.loads(out_top.read_text(encoding="utf-8"))

    assert res["schema_version"] == ql.SCHEMA_VERSION
    assert res["mode"] == "paired"
    assert res["max_tokens"] == 8192
    assert res["verdict"] == "FLAG"
    assert res["flagged"] is True
    assert res["flags"] == {
        "cut_off_gt_2x_ref": True,
        "loop_gt_2x_ref": True,
        "reference_futility": False,
    }

    by_id = {row["prompt_id"]: row for row in res["per_prompt"]}
    assert by_id["dry_loop"]["label"] == "looped"
    assert by_id["dry_loop"]["is_looped"] is True
    assert by_id["dry_loop"]["loop_detail"]["detected"] is True
    assert by_id["dry_loop"]["loop_detail"]["tail_period"] == 30
    assert by_id["dry_loop"]["loop_detail"]["cycle_length"] == 30
    assert by_id["dry_loop"]["loop_detail"]["max_ngram_count"] >= 20
    assert by_id["dry_loop"]["loop_detail"]["repeated_ngram"]

    assert by_id["dry_cutoff"]["label"] == "cut_off"
    assert by_id["dry_cutoff"]["is_looped"] is False
    assert by_id["dry_cutoff"]["is_cut_off"] is True

    assert by_id["dry_wrong"]["label"] == "wrong"
    assert by_id["dry_wrong"]["is_looped"] is False
    assert by_id["dry_wrong"]["is_cut_off"] is False
    assert by_id["dry_wrong"]["is_wrong"] is True
    assert by_id["dry_wrong"]["extracted_answer"] == "255"

    assert by_id["dry_ok_math"]["label"] == "ok"
    assert by_id["dry_ok_mc"]["label"] == "ok"
    assert by_id["dry_ok_math"]["r_len"] == pytest.approx(165 / 150, rel=1e-5)

    summary = res["summary"]
    assert summary["n_prompts"] == 5
    assert summary["n_looped"] == 1
    assert summary["n_cut_off"] == 2
    assert summary["n_wrong"] == 3
    assert summary["n_ok"] == 2
    assert summary["loop_rate"] == pytest.approx(0.2)
    assert summary["cutoff_rate"] == pytest.approx(0.4)

    # Also works via explicit `score` subcommand and `--fail-on-flag` returns exit code 2
    out_sub = tmp_path / "dry_sub.json"
    rc2 = ql.main(["score", "--dry-fixture", "--fail-on-flag", "--out", str(out_sub)])
    assert rc2 == 2
    assert json.loads(out_sub.read_text(encoding="utf-8")) == res


def test_quant_loopchk_jsonl_paired_and_single_arm_cli(tmp_path):
    ref_path = tmp_path / "ref.jsonl"
    cand_path = tmp_path / "cand.jsonl"

    ref_rows = [
        {
            "prompt_id": "p1",
            "prompt": "1 + 1?",
            "text": "<think>1+1=2.</think>\n\\boxed{2}",
            "n_tokens": 20,
            "stop_reason": "stop",
            "gold_answer": "2",
        },
        {
            "prompt_id": "p2",
            "prompt": "Half of 1?",
            "text": "#### 0.5",
            "n_tokens": 10,
            "stop_reason": "stop",
            "gold_answer": "\\frac{1}{2}",
        },
    ]
    cand_rows = [
        {
            "prompt_id": "p1",
            "prompt": "1 + 1?",
            "completion": "<think>1+1=2.</think>\n\\boxed{2}",
            "n_tokens": 25,
            "finish_reason": "stop",
        },
        {
            "prompt_id": "p2",
            "prompt": "Half of 1?",
            "completion": "The final answer is 0.5.",
            "n_tokens": 12,
            "finish_reason": "stop",
        },
    ]
    ref_path.write_text("\n".join(json.dumps(r) for r in ref_rows) + "\n", encoding="utf-8")
    cand_path.write_text("\n".join(json.dumps(r) for r in cand_rows) + "\n", encoding="utf-8")

    paired_out = tmp_path / "paired.json"
    rc = ql.main(
        [
            "--candidate",
            str(cand_path),
            "--reference",
            str(ref_path),
            "--max-tokens",
            "4096",
            "--out",
            str(paired_out),
        ]
    )
    assert rc == 0
    paired = json.loads(paired_out.read_text(encoding="utf-8"))
    assert paired["mode"] == "paired"
    assert paired["verdict"] == "PASS"
    assert paired["flagged"] is False
    assert paired["summary"]["n_ok"] == 2
    assert paired["summary"]["n_wrong"] == 0
    assert paired["summary"]["cut_off_ratio_vs_ref"] == 0.0
    assert paired["summary"]["loop_ratio_vs_ref"] == 0.0
    assert paired["summary"]["r_len_mean"] == pytest.approx(37 / 30, rel=1e-5)

    single_out = tmp_path / "single.json"
    rc_s = ql.main(
        ["score", "--candidate", str(cand_path), "--max-tokens", "4096", "--out", str(single_out)]
    )
    assert rc_s == 0
    single = json.loads(single_out.read_text(encoding="utf-8"))
    assert single["mode"] == "single_arm"
    assert single["verdict"] == "SINGLE_ARM"
    assert single["reference_summary"] is None
    assert single["per_prompt"][0]["r_len"] is None
    assert single["per_prompt"][0]["answer_checked"] is False


def test_quant_loopchk_tail_cycle_internal_cycle_and_benign_math_no_false_positive():
    # Partial periodic suffix at truncation boundary (period 5, 5.4x repeats)
    tail_text = "Prefix derivation here. " + ("alpha beta gamma delta epsilon " * 5) + "alpha beta"
    tail_det = ql.detect_loop_detail({"id": "t1"}, tail_text)
    assert tail_det["detected"] is True
    assert "tail_cycle" in tail_det["methods"]
    assert tail_det["tail_period"] == 5
    assert tail_det["cycle_length"] == 5
    assert tail_det["tail_repeats"] >= 5.0

    # Internal adjacent repeat followed by normal conclusion
    mid_text = "Setup step. " + ("repeat this phrase now " * 5) + "Finally conclude cleanly."
    mid_det = ql.detect_loop_detail({"id": "t2"}, mid_text)
    assert mid_det["detected"] is True
    assert "adjacent_cycle" in mid_det["methods"]
    assert mid_det["tail_period"] is None
    assert mid_det["cycle_length"] == 4
    assert mid_det["cycle_repeats"] >= 5.0

    # Benign math repetition with spacers must NOT be flagged
    benign = ql.make_benign_math_fixture(motif_len=10, motif_repeats=15, spacer_len=25)
    benign_det = ql.detect_loop_detail(benign, benign["content"])
    assert benign_det["detected"] is False


def test_quant_loopchk_2_thresholds_exact_2x_and_futility_and_gold_edge_cases():
    # Exact 2x cut-off (ref=1, cand=2 out of 10 -> ref cutoff rate 10% <= 20%, ratio == 2.0 -> PASS)
    def _rec(pid: str, *, cut: bool = False, wrong: bool = False) -> dict:
        return {
            "prompt_id": pid,
            "text": "<think>work</think>\n\\boxed{1}" if not wrong else "<think>work</think>\n\\boxed{9}",
            "n_tokens": 1000 if cut else 100,
            "stop_reason": "length" if cut else "stop",
            "gold_answer": "1",
            "max_tokens": 1000,
        }

    ref_10 = [_rec(f"p{i}", cut=(i == 0)) for i in range(10)]
    cand_exact_2x = [_rec(f"p{i}", cut=(i < 2)) for i in range(10)]
    pass_res = ql.evaluate_quant_loopchk(cand_exact_2x, ref_10, max_tokens=1000)
    assert pass_res["verdict"] == "PASS"
    assert pass_res["flagged"] is False
    assert pass_res["summary"]["cut_off_ratio_vs_ref"] == pytest.approx(2.0)

    # Strictly > 2x (cand=3 vs ref=1) -> FLAG
    cand_3x = [_rec(f"p{i}", cut=(i < 3)) for i in range(10)]
    flag_res = ql.evaluate_quant_loopchk(cand_3x, ref_10, max_tokens=1000)
    assert flag_res["verdict"] == "FLAG"
    assert flag_res["flagged"] is True
    assert flag_res["flags"]["cut_off_gt_2x_ref"] is True
    assert flag_res["summary"]["cut_off_ratio_vs_ref"] == pytest.approx(3.0)

    # Reference futility (> 20% ref truncated: 2/5 = 40%) -> REDECLARE_CAP
    ref_fut = [_rec(f"p{i}", cut=(i < 2)) for i in range(5)]
    cand_fut = [_rec(f"p{i}", cut=False) for i in range(5)]
    fut_res = ql.evaluate_quant_loopchk(cand_fut, ref_fut, max_tokens=1000)
    assert fut_res["verdict"] == "REDECLARE_CAP"
    assert fut_res["flags"]["reference_futility"] is True
    assert fut_res["futility_warning"] is not None

    # Unclosed <think> without </think> is graded wrong; n_tokens >= max_tokens without stop_reason is cut_off
    unclosed = ql.score_prompt_record(
        {
            "prompt_id": "unclosed",
            "text": "<think>intermediate value 42",
            "n_tokens": 512,
            "gold_answer": "42",
        },
        max_tokens=512,
    )
    assert unclosed["is_cut_off"] is True
    assert unclosed["is_wrong"] is True
    assert unclosed["extracted_answer"] is None
    assert unclosed["label"] == "cut_off"


# ---------------------------------------------------------------------------
# QUANT-LOOPCHK-QWER-ACC-1: flat-length / accuracy-collapse guard (arXiv:2612.01177)
# ---------------------------------------------------------------------------


def test_qwer_flat_length_collapse_detected_at_3bpw():
    ref, cand = ql.make_qwer_flat_length_collapse_fixture(20)
    v = ql.evaluate_arm_pair(ref, cand, candidate_bpw=3.0, external_kld=0.01)
    m3 = v["metrics"]["metric_3_r_len"]
    m4 = v["metrics"]["metric_4_termination_and_loop"]
    assert m3["status"] == "PASS" and m3["r_len"] == pytest.approx(1.031)
    assert m4["status"] == "PASS" and m4["cand_hard_loop_rate"] == 0.0
    assert m4["cand_cut_off_rate"] == 0.0
    guard = v["reasoning_accuracy_guard"]
    assert guard["status"] == "FAIL"
    assert guard["accuracy_drop_pp"] == pytest.approx(22.5)
    assert v["verdict"] == "FAIL" and v["passed"] is False
    assert any("reasoning_accuracy_collapse" in r for r in v["reasons"])


def test_qwer_flat_length_moderate_drop_flags():
    ref, cand = ql.make_qwer_flat_length_collapse_fixture(20, drop_pp=6.0)
    v = ql.evaluate_arm_pair(ref, cand, candidate_bpw=3.0, external_kld=0.01)
    guard = v["reasoning_accuracy_guard"]
    assert guard["status"] == "FLAG"
    assert guard["accuracy_drop_pp"] == pytest.approx(6.0)
    assert v["verdict"] != "PASS"
    assert any("reasoning_accuracy_collapse" in r for r in v["reasons"])


def test_low_bit_arm_without_correctness_labels_fails_closed():
    ref = [_make_clean_reasoning_trace(prompt_id=f"p{i}") for i in range(4)]
    cand = [_make_clean_reasoning_trace(prompt_id=f"p{i}") for i in range(4)]
    v = ql.evaluate_arm_pair(ref, cand, candidate_bpw=3.25, external_kld=0.01)
    guard = v["reasoning_accuracy_guard"]
    assert guard["status"] == "FAIL"
    assert guard["reason"] == "missing_reasoning_accuracy_check_for_low_bit_arm"
    assert v["verdict"] == "FAIL"
    assert "missing_reasoning_accuracy_check_for_low_bit_arm" in v["reasons"]


def test_low_bit_arm_without_kld_fails_closed():
    ref, cand = ql.make_qwer_flat_length_collapse_fixture(20, drop_pp=0.0)
    v = ql.evaluate_arm_pair(ref, cand, candidate_bpw=3.25)
    assert v["verdict"] == "FAIL"
    assert "missing_kld_for_low_bit_arm" in v["reasons"]


def test_low_bit_arm_with_kld_and_intact_accuracy_passes():
    ref, cand = ql.make_qwer_flat_length_collapse_fixture(20, drop_pp=0.0)
    v = ql.evaluate_arm_pair(ref, cand, candidate_bpw=3.25, external_kld=0.01)
    guard = v["reasoning_accuracy_guard"]
    assert guard["status"] == "PASS"
    assert guard["accuracy_drop_pp"] == pytest.approx(0.0)
    assert v["verdict"] == "PASS"


def test_accuracy_guard_not_checked_above_threshold_and_default_unchanged():
    ref = [_make_clean_reasoning_trace(prompt_id=f"p{i}") for i in range(3)]
    cand = [_make_clean_reasoning_trace(prompt_id=f"p{i}") for i in range(3)]
    g = ql.evaluate_reasoning_accuracy_guard(ref, cand, candidate_bpw=4.5)
    assert g["status"] == "NOT_CHECKED"
    assert g["reason"] == "not_required_above_3_5_bpw"
    v = ql.evaluate_arm_pair(ref, cand, external_kld=0.01)
    assert "reasoning_accuracy_guard" not in v

