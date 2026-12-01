"""AK-EVAL-NPLAN: calibration-row, predeclaration, and N-immutability tests (pure; zero inference)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from ..loop import bench, comparison_validation, futility, run as ak_run, sample_size, serving
from ..loop import loop as ak_loop
from . import ak_eval_nplan_verify as mod


def _hyp(fraction):
    expected = None if fraction is None else {"direction": "improve", "min_effect_fraction": fraction}
    return ak_loop.Hypothesis("h-nplan", "s", "f", "tg128", "ggml/src/x.c", expected_outcome=expected)


def test_assert_json_clean_guards():
    mod.assert_json_clean({"pairs": 9, "floor_pct": 1.36})
    with pytest.raises(ValueError, match="10\\^11"):
        mod.assert_json_clean({"big": 10**11})
    with pytest.raises(ValueError, match="/tmp/"):
        mod.assert_json_clean({"scratch": "/tmp/a.json"})


@pytest.mark.parametrize("bad_fraction", [None, 0, 0.0, -0.05, True, False, "0.02", float("nan"), float("inf"), float("-inf")])
def test_target_effect_pct_rejects_invalid_and_nonfinite(bad_fraction):
    assert sample_size.target_effect_pct(_hyp(bad_fraction)) is None


def test_target_effect_pct_converts_positive_fraction():
    assert sample_size.target_effect_pct(_hyp(0.015)) == pytest.approx(1.5)
    assert sample_size.target_effect_pct(SimpleNamespace()) is None


def test_plan_pairs_on_builtin_measured_floor_rows():
    model = f"/mnt/raid0/llm/models/{bench.MEASURED_FLOOR_MODEL_STEM}.gguf"

    def pp512_floor(n: int) -> float | None:
        return ak_run.noise_floor_pct("pp512", n, model)

    def tg128_floor(n: int) -> float | None:
        return ak_run.noise_floor_pct("tg128", n, model)

    # pp512: floor(5)=0.9727%, floor(19)=0.4990% < 0.5% < floor(18)=0.5127%.
    p_none = sample_size.plan_pairs(pp512_floor, None)
    assert p_none["pairs"] == 5 and p_none["rule"] == "n_min_no_declared_effect"
    p_05 = sample_size.plan_pairs(pp512_floor, 0.5)
    assert p_05["pairs"] == 19 and p_05["rule"] == "smallest_n_floor_below_target"
    assert pp512_floor(18) >= 0.5 and pp512_floor(19) < 0.5

    # tg128: floor(5)=2.422%, floor(19)=2.021%, floor(20)=1.188%.
    t_30 = sample_size.plan_pairs(tg128_floor, 3.0)
    assert t_30["pairs"] == 5 and t_30["rule"] == "smallest_n_floor_below_target"
    t_15 = sample_size.plan_pairs(tg128_floor, 1.5)
    assert t_15["pairs"] == 20 and t_15["rule"] == "smallest_n_floor_below_target"
    t_10 = sample_size.plan_pairs(tg128_floor, 1.0)
    assert t_10["pairs"] == 20 and t_10["rule"] == "n_max_cap_target_below_floor"


@pytest.mark.skipif(
    not (mod.DEFAULT_AUTOKERNEL_ROOT / "loop-memory/calibration").is_dir(),
    reason="loop-memory store calibration files not mounted",
)
def test_full_real_calibration_verification_passes():
    payload = mod.run_verification()
    assert payload["status"] == "DONE"
    assert payload["inference_executed"] is False
    assert payload["real_calibration_surface_count"] == 9
    assert len(payload["distinct_planned_ns"]) >= 5
    assert all(payload["done_when_checks"].values())
    assert all(payload["contract_checks"].values())
    mod.assert_json_clean(payload)


def test_uncalibrated_surface_refuses_in_plan_pairs_and_run_helper():
    with pytest.raises(sample_size.Uncalibrated):
        sample_size.plan_pairs(lambda _n: None, 2.0)

    args = SimpleNamespace(
        plan_pairs="on",
        plan_pairs_max=20,
        pairs=5,
        surface="dec-b4",
        model=Path("/models/unknown-uncalibrated.gguf"),
        store=None,
        bench_kv_type=None,
        futility_looks="on",
        futility_z=None,
        futility_min_pairs=2,
    )
    pairs, bar, basis = ak_run._planned_bench_pairs(args, _hyp(0.015), None)
    assert pairs == 5 and bar is None
    assert basis["schema"] == sample_size.SCHEMA and "refused" in basis
    assert ak_run._futility_rule(args, bar, on_bench=True) is None


def test_matched_plan_validates_predeclared_with_and_without_futility_and_rejects_extension():
    result = mod.verify_matched_plan_predeclaration([5, 7, 9, 16, 19, 20])
    assert result["all_passed"] is True
    for entry in result["per_n"]:
        assert entry["fixed_plan_valid"] is True
        assert entry["futility_composed_plan_valid"] is True
        assert entry["post_declaration_extension_rejected"] is True
    # Direct smoke check that serving.comparison_instrument_matches enforces exact predeclared pairs.
    plan9 = serving._matched_plan(9)
    assert serving.comparison_instrument_matches(
        {"schema": "epyc.autokernel.serving_ab.v2", "pairs": 9, "measurement_plan": plan9},
        instrument=serving.MATCHED_INSTRUMENT,
        pairs=9,
    )
    assert not serving.comparison_instrument_matches(
        {"schema": "epyc.autokernel.serving_ab.v2", "pairs": 16, "measurement_plan": plan9},
        instrument=serving.MATCHED_INSTRUMENT,
        pairs=16,
    )


def test_n_never_changes_after_first_pair_across_near_bar_winner_and_futile_stop():
    contracts = mod.verify_uncalibrated_refusal_and_n_immutability()
    assert all(contracts.values()), contracts

    # Explicit synthetic check: near-bar pair 1..9 never re-queries floor_at or changes pairs.
    rows = {1: 3.6, 5: 1.6, 9: 1.2, 16: 0.9}
    floor_calls: list[int] = []

    def floor_fn(surface, n, model, store=None, *, kv_type=None):
        floor_calls.append(n)
        return max(rows[1] / (n**0.5), rows[max(k for k in rows if k <= n)])

    args = SimpleNamespace(
        plan_pairs="on",
        plan_pairs_max=20,
        pairs=5,
        surface="pp512",
        model=Path("/m.gguf"),
        store=Path("/s"),
        bench_kv_type=None,
        futility_looks="on",
        futility_z=None,
        futility_min_pairs=2,
    )
    with mock.patch.object(ak_run, "noise_floor_pct", side_effect=floor_fn):
        pairs, bar, basis = ak_run._planned_bench_pairs(args, _hyp(0.0135), 1.6)
    assert pairs == 9 and bar == pytest.approx(1.2)
    pre_calls = len(floor_calls)

    fut_rule = futility.Rule(sigma_pair_pct=3.6 / 1.96, bar_pct=bar, z=futility.Z_BENCH)
    # Candidate sits just below the 1.2% bar (+1.05%) on every pair -> never extends N beyond 9.
    with mock.patch.object(ak_run, "noise_floor_pct", side_effect=floor_fn), mock.patch.object(
        bench,
        "run_once",
        side_effect=lambda binary, model, **_: (
            100.0 if str(binary) == "/a" else 101.05,
            {"resident": True, "peak_vram_bytes": 1 << 31, "peak_kfd_processes": 1},
        ),
    ):
        comp = bench.compare(
            bench.Arm("a", Path("/a")),
            bench.Arm("c", Path("/c")),
            Path("/m.gguf"),
            pp=512,
            tg=0,
            pairs=pairs,
            noise_floor_pct=bar,
            warmup_pairs=0,
            futility=fut_rule,
            pairs_basis=basis,
        )
    assert len(floor_calls) == pre_calls
    row = comp.to_dict()
    assert row["pairs"] == 9 and row["pairs_run"] == 9 and len(row["anchor_samples"]) == 9
    assert row["pairs_basis"]["pairs"] == 9 and row["pairs_basis"]["fixed_before_measurement"] is True
    assert row["stopping"] == futility.STOPPING and row["stop_reason"] is None
    assert comp.decisive is False
    comparison_validation.validate_comparison(row, require_provenance=False)
