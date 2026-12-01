"""Unit tests for EV-15a (absorbing EV-15c) Table-3 readout formulas and guards."""

from __future__ import annotations

import json
import math
from math import sqrt
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

_BENCH_DIR = Path(__file__).resolve().parents[1] / "scripts" / "benchmark"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from ev15a_readout_formulas import (  # noqa: E402
    TABLE3_READOUT_NAMES,
    GenerationTemplateMisalignmentError,
    ReasoningTokenAtScorePositionError,
    ScorePositionError,
    assert_score_readout_position,
    check_json_hygiene,
    expected_value,
    extract_guarded_score_distribution,
    first_percentile,
    get_readout_function,
    is_reasoning_token,
    main,
    mean,
    median,
    mode,
    preaggregate_order_swap,
    probability_of_superiority,
    quantile_integral,
    readout_with_score_position_guard,
    risk_averse_mean,
    rounded_mean,
    run_self_test,
    validate_score_position,
)

ALL_READOUTS = tuple(get_readout_function(name) for name in TABLE3_READOUT_NAMES)


def _f64(values: list[float] | tuple[float, ...]) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def _f32(values: list[float] | tuple[float, ...]) -> np.ndarray:
    return np.asarray(values, dtype=np.float32)


def test_all_eight_table3_formulas_match_hand_calculations():
    p1 = _f64([0.25, 0.75])
    p2 = _f64([0.75, 0.25])

    assert len(ALL_READOUTS) == 8
    assert expected_value(p1).item() == pytest.approx(1.75)
    assert expected_value(p2).item() == pytest.approx(1.25)

    assert mode(p1, p2).item() == 1.0
    assert mean(p1, p2).item() == pytest.approx(0.5 / (0.625 + sqrt(0.375)))
    assert rounded_mean(p1, p2).item() == 1.0
    assert median(p1, p2).item() == 1.0
    assert first_percentile(p1, p2).item() == 0.0
    assert probability_of_superiority(p1, p2).item() == pytest.approx(0.5)
    assert quantile_integral(p1, p2).item() == pytest.approx(0.5)

    # Risk-averse mean: lower_1 = sqrt(0.25 * 0.75^2) = 0.375, lower_2 = sqrt(0.25 * 0.25^2) = 0.125
    # Verify exact antisymmetry and negative shift relative to raw mean for p1 vs p2
    assert risk_averse_mean(p1, p2).item() == pytest.approx(-risk_averse_mean(p2, p1).item())
    assert 0.0 < risk_averse_mean(p1, p2).item() < mean(p1, p2).item()


def test_k5_ram_flips_sign_against_mean():
    p1 = _f64([0.5, 0.0, 0.0, 0.0, 0.5])
    p2 = _f64([0.0, 1.0, 0.0, 0.0, 0.0])

    # E[X1]=3, E[X2]=2 -> E[D]=1, E|D|=2, sigma(D)=2 => mean = 0.25
    assert mean(p1, p2).item() == pytest.approx(0.25)
    # lower_1 = sqrt(2), lower_2 = 0 => E[D'] = 1 - sqrt(2), E|D'| = 2, sigma(D') = 2
    assert risk_averse_mean(p1, p2).item() == pytest.approx((1.0 - sqrt(2.0)) / 4.0)
    assert mean(p1, p2).item() > 0.0 > risk_averse_mean(p1, p2).item()


def test_k9_quantile_integral_and_probability_of_superiority_disagree_in_sign():
    p1 = _f64([0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7])
    p2 = _f64([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8])

    # Quantile integral: +1 on [0, 0.2), -1 on [0.2, 0.3), 0 on [0.3, 1.0] -> +0.1
    assert quantile_integral(p1, p2).item() == pytest.approx(0.1)
    # PS: wins = 0.3*0.2 + 0.7*0.2 = 0.20; losses = 0.3*0.8 = 0.24 -> -0.04
    assert probability_of_superiority(p1, p2).item() == pytest.approx(-0.04)
    assert quantile_integral(p1, p2).item() > 0.0 > probability_of_superiority(p1, p2).item()


def test_antisymmetry_and_order_swap_preaggregation():
    p1 = _f64([0.1, 0.2, 0.7])
    p2 = _f64([0.3, 0.5, 0.2])
    for fn in ALL_READOUTS:
        assert fn(p1, p2).item() == pytest.approx(-fn(p2, p1).item())
        assert fn(p1, p1).item() == pytest.approx(0.0, abs=1e-15)

    # Order swap mixture: p_ab=[0.2, 0.3, 0.5], p_ba=[0.4, 0.1, 0.5] -> reverse(p_ba)=[0.5, 0.1, 0.4]
    mix = preaggregate_order_swap(_f64([0.2, 0.3, 0.5]), _f64([0.4, 0.1, 0.5]))
    np.testing.assert_allclose(mix, _f64([0.35, 0.2, 0.45]))


def test_degenerate_and_identical_distributions_zero_over_zero():
    p1 = _f64([1.0])
    p2 = _f64([1.0])
    for fn in ALL_READOUTS:
        assert fn(p1, p2).item() == 0.0

    # Tiny simplex slack at K=1 must not invent positive superiority mass
    assert probability_of_superiority(_f64([1.0]), _f64([1.0 - 5e-13])).item() == 0.0


def test_arbitrary_batch_dims_float_dtypes_and_readonly_immutability():
    p1_row = _f64([0.25, 0.75])
    p2_row = _f64([0.75, 0.25])
    p1_3d = np.broadcast_to(p1_row, (2, 3, 2)).copy()
    p2_3d = np.broadcast_to(p2_row, (2, 3, 2)).copy()
    p1_3d.setflags(write=False)
    p2_3d.setflags(write=False)

    for fn in ALL_READOUTS:
        out_3d = fn(p1_3d, p2_3d)
        assert out_3d.shape == (2, 3)
        assert out_3d.dtype == np.dtype(np.float64)
        np.testing.assert_allclose(out_3d, np.broadcast_to(fn(p1_row, p2_row), (2, 3)))

    p1_empty = np.empty((0, 3, 2), dtype=np.float64)
    p2_empty = np.empty((0, 3, 2), dtype=np.float64)
    for fn in ALL_READOUTS:
        assert fn(p1_empty, p2_empty).shape == (0, 3)

    p1_f32 = _f32([0.25, 0.75])
    p2_f32 = _f32([0.75, 0.25])
    for fn in ALL_READOUTS:
        assert fn(p1_f32, p2_f32).dtype == np.dtype(np.float32)


def test_large_k_sorted_mean_and_ram_match_outer_product_and_scale():
    rng = np.random.default_rng(42)
    k = 600
    raw1 = rng.dirichlet(np.ones(k)).astype(np.float64)
    raw2 = rng.dirichlet(np.ones(k)).astype(np.float64)

    # Exact O(K^2) reference for mean and RAM
    scores = np.arange(1, k + 1, dtype=np.float64)

    def _ref_mean(s1: np.ndarray, s2: np.ndarray) -> float:
        m1 = float((raw1 * s1).sum())
        m2 = float((raw2 * s2).sum())
        ead = float((raw1[:, None] * raw2[None, :] * np.abs(s1[:, None] - s2[None, :])).sum())
        v1 = float((raw1 * np.square(s1 - m1)).sum())
        v2 = float((raw2 * np.square(s2 - m2)).sum())
        return (m1 - m2) / (ead + math.sqrt(v1 + v2))

    assert mean(raw1, raw2).item() == pytest.approx(_ref_mean(scores, scores), abs=1e-12)

    m1 = float((raw1 * scores).sum())
    m2 = float((raw2 * scores).sum())
    l1 = math.sqrt(float((raw1 * np.square(np.maximum(m1 - scores, 0.0))).sum()))
    l2 = math.sqrt(float((raw2 * np.square(np.maximum(m2 - scores, 0.0))).sum()))
    assert risk_averse_mean(raw1, raw2).item() == pytest.approx(
        _ref_mean(scores - l1, scores - l2), abs=1e-12
    )


def test_exact_ties_and_invalid_simplex_inputs_refuse():
    with pytest.raises(ValueError, match="tied maxima"):
        mode(_f64([0.5, 0.5]), _f64([0.0, 1.0]))
    with pytest.raises(ValueError, match="nearest-score tie"):
        rounded_mean(_f64([0.5, 0.5]), _f64([0.0, 1.0]))

    valid = _f64([0.5, 0.5])
    bad_rows = (
        _f64([0.0, 0.0]),
        _f64([0.4, 0.4]),
        _f64([0.6, 0.6]),
        _f64([float("nan"), 1.0]),
        _f64([float("inf"), 0.0]),
        _f64([-0.1, 1.1]),
    )
    for bad in bad_rows:
        with pytest.raises(ValueError):
            mean(bad, valid)

    with pytest.raises(ValueError, match="identical shapes"):
        mean(valid, _f64([0.2, 0.3, 0.5]))
    with pytest.raises(ValueError, match="same dtype"):
        mean(valid, _f32([0.5, 0.5]))
    with pytest.raises(TypeError, match="float32 and float64"):
        mean(np.asarray([0.5, 0.5], dtype=np.float16), np.asarray([0.5, 0.5], dtype=np.float16))
    with pytest.raises(TypeError, match="NumPy arrays"):
        mean([0.5, 0.5], [0.5, 0.5])  # type: ignore[arg-type]

    # Large-K float32 bounded simplex tolerance
    k = 100_000
    zeros = np.zeros(k, dtype=np.float32)
    point = np.zeros(k, dtype=np.float32)
    point[0] = 1.0
    with pytest.raises(ValueError, match="sum to one"):
        first_percentile(zeros, point)
    over = np.full(k, 1.1 / k, dtype=np.float32)
    with pytest.raises(ValueError, match="sum to one"):
        first_percentile(over, point)
    near_uniform = np.full(k, 1.0 / k, dtype=np.float32)
    assert first_percentile(near_uniform, point).item() == 1.0


@pytest.mark.parametrize(
    "token",
    [
        "<think>",
        "</think>",
        " <think>\n",
        "<|thought|>",
        "<thought>",
        "<|begin_of_thought|>",
        "<|thinking|>",
        "<reasoning>",
        "<|channel|>thought",
        "<|startofthought|>",
    ],
)
def test_ev15c_guard1_rejects_reasoning_tokens_at_position_zero(token: str):
    assert is_reasoning_token(token) is True
    with pytest.raises(ReasoningTokenAtScorePositionError):
        validate_score_position(
            position=0,
            observed_token=token,
            expected_score_tokens=("1", "2", "3", "4", "5"),
        )
    with pytest.raises(ReasoningTokenAtScorePositionError):
        assert_score_readout_position(
            position=0,
            top_logprobs=[{"token": token, "logprob": -0.02}, {"token": "5", "logprob": -5.0}],
            expected_score_tokens=("1", "2", "3", "4", "5"),
        )


def test_ev15c_guard1_rejects_reasoning_ids_nonscore_tokens_and_low_mass():
    with pytest.raises(ReasoningTokenAtScorePositionError):
        assert_score_readout_position(
            position=0,
            observed_token_id=151667,
            reasoning_token_ids=(151667, 151668),
            expected_score_token_ids=(16, 17, 18, 19, 20),
        )
    with pytest.raises(ReasoningTokenAtScorePositionError):
        validate_score_position(
            position=0,
            observed_token="Sure",
            expected_score_tokens=("1", "2", "3", "4", "5"),
        )
    with pytest.raises(ReasoningTokenAtScorePositionError):
        assert_score_readout_position(
            position=0,
            top_logprobs=[],
            expected_score_tokens=("1", "2", "3", "4", "5"),
        )
    with pytest.raises(ReasoningTokenAtScorePositionError):
        assert_score_readout_position(
            position=0,
            top_logprobs=[{"token": "Here", "prob": 0.9}, {"token": "The", "prob": 0.1}],
            expected_score_tokens=("1", "2", "3", "4", "5"),
        )
    with pytest.raises(ReasoningTokenAtScorePositionError, match="below floor"):
        assert_score_readout_position(
            position=0,
            top_logprobs=[{"token": "The", "prob": 0.7}, {"token": "5", "prob": 0.3}],
            expected_score_tokens=("1", "2", "3", "4", "5"),
            min_score_mass=0.8,
        )


def test_ev15c_guard2_rejects_generation_chat_templates_and_position_drift():
    with pytest.raises(ScorePositionError, match="evidence is required"):
        validate_score_position()
    with pytest.raises(ScorePositionError, match="position 0"):
        validate_score_position(position=2, observed_token="5")
    with pytest.raises(GenerationTemplateMisalignmentError):
        assert_score_readout_position(
            enable_thinking=True,
            prompt="Rate 1-5\nScore:",
            expected_prompt_suffix="Score:",
        )
    for bad_mode in ("generation", "chat", "conversational", "chat_generation"):
        with pytest.raises(GenerationTemplateMisalignmentError):
            validate_score_position(template_mode=bad_mode)
    with pytest.raises(GenerationTemplateMisalignmentError):
        validate_score_position(
            chat_template_applied=True,
            prompt="Rate 1-5\nScore:",
            expected_prompt_suffix="Score:",
        )
    for bad_prompt in (
        "<|im_start|>user\nRate<|im_end|>\n<|im_start|>assistant\nScore:",
        "<|start_header_id|>assistant<|end_header_id|>\nScore:",
        "<start_of_turn>model\nScore:",
        "[INST]Rate[/INST]Score:",
        "<|assistant|>Score:",
    ):
        with pytest.raises(GenerationTemplateMisalignmentError):
            assert_score_readout_position(prompt=bad_prompt, expected_prompt_suffix="Score:")
    with pytest.raises(GenerationTemplateMisalignmentError, match="unclosed reasoning block"):
        assert_score_readout_position(
            prompt="<|im_start|>assistant\n<think>\n",
            allow_chat_template=True,
            template_mode="systemone",
        )
    with pytest.raises(GenerationTemplateMisalignmentError, match="unclosed reasoning block"):
        validate_score_position(assistant_prefix="<|thought|>thinking")
    with pytest.raises(GenerationTemplateMisalignmentError, match="expected score suffix"):
        assert_score_readout_position(
            prompt="Rate this response from 1 to 5.",
            expected_prompt_suffix="Score:",
            template_mode="direct",
        )


def test_ev15c_positive_controls_and_guarded_readout_extraction():
    dist1, res1 = extract_guarded_score_distribution(
        top_logprobs=[
            {"token": "5", "logprob": -0.2},
            {"token": "4", "logprob": -2.0},
            {"token": "1", "logprob": -3.0},
        ],
        expected_score_tokens=("1", "2", "3", "4", "5"),
        min_score_mass=0.8,
        position=0,
        template_mode="direct",
        enable_thinking=False,
        prompt="Rate 1-5\nScore:",
        expected_prompt_suffix="Score:",
    )
    assert res1.valid is True
    assert res1.prompt_suffix_verified is True
    assert res1.observed_token == "5"
    assert dist1.dtype == np.dtype(np.float64)
    assert float(dist1.sum()) == pytest.approx(1.0)
    assert dist1[4] > dist1[3] > dist1[0] > 0.0
    assert dist1[1] == 0.0 and dist1[2] == 0.0

    # Closed empty <think>\n\n</think>\n\n block in systemone mode passes
    res_sysone = validate_score_position(
        position=0,
        template_mode="systemone",
        enable_thinking=False,
        chat_template_applied=True,
        allow_chat_template=True,
        prompt="<|im_start|>assistant\n<think>\n\n</think>\n\nScore:",
        expected_prompt_suffix="Score:",
        observed_token="4",
        expected_score_tokens=("1", "2", "3", "4", "5"),
    )
    assert res_sysone.valid is True
    assert res_sysone.template_mode == "systemone"

    valid_pos = {
        "position": 0,
        "template_mode": "direct",
        "enable_thinking": False,
        "prompt": "Score:",
        "expected_prompt_suffix": "Score:",
        "observed_token": "5",
        "expected_score_tokens": ("1", "2", "3", "4", "5"),
    }
    p1_k5 = _f64([0.5, 0.0, 0.0, 0.0, 0.5])
    p2_k5 = _f64([0.0, 1.0, 0.0, 0.0, 0.0])
    assert (
        readout_with_score_position_guard(
            "mean", p1_k5, p2_k5, position_left=valid_pos, position_right=valid_pos
        ).item()
        > 0.0
        > readout_with_score_position_guard(
            "risk_averse_mean", p1_k5, p2_k5, position_left=valid_pos, position_right=valid_pos
        ).item()
    )

    bad_pos = {**valid_pos, "observed_token": "<think>"}
    with pytest.raises(ReasoningTokenAtScorePositionError):
        readout_with_score_position_guard(
            "mean", p1_k5, p2_k5, position_left=valid_pos, position_right=bad_pos
        )


def test_cli_self_test_and_dry_run_emit_hygiene_clean_json(tmp_path: Path):
    payload = run_self_test(mode_label="self_test")
    assert payload["verdict"] == "PASS"
    assert payload["table3_readout_count"] == 8
    assert payload["gpu_or_cpu_inference_executed"] is False
    assert check_json_hygiene(payload) == []

    out_file = tmp_path / "self_test.json"
    rc = main(["--self-test", "--output-json", str(out_file)])
    assert rc == 0
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["verdict"] == "PASS"
    assert check_json_hygiene(written) == []

    rc_dry = main(["--dry-run"])
    assert rc_dry == 0

    proc = subprocess.run(
        [sys.executable, "scripts/benchmark/ev15a_readout_formulas.py", "--self-test"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_json = json.loads(proc.stdout)
    assert cli_json["verdict"] == "PASS"
    assert check_json_hygiene(cli_json) == []
