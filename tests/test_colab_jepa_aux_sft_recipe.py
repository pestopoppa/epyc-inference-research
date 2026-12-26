"""CPU checks for the opt-in JEPA recipe and its promoted proof adapter."""

import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "scripts" / "colab_prep"
sys.path.insert(0, str(PREP))

import colab_catalyzed_ft_recipe as catalyzed  # noqa: E402
import colab_dm_transition_lora as transition  # noqa: E402
import jepa_aux_sft_mixin as jepa  # noqa: E402

SHA256 = "168075a66d2771d93c1a9977015df7d5447149ad6de290bcb98d0d83638b402d"
PROOF = Path("/mnt/raid0/llm/models/lora/jepa-aux-sft-qwen3-1p7b-n600")


@pytest.mark.parametrize("recipe", ["catalyzed", "transition"])
@pytest.mark.parametrize(("flags", "expected"), [
    ([], None),
    (["--jepa-aux"], (0.25, 0.996)),
    (["--jepa-aux-lambda", "0.5", "--jepa-ema-decay", "0.9"], (0.5, 0.9)),
    (["--jepa-aux-lambda", "0"], None),
    (["--jepa-aux-lambda", "-1"], "invalid"),
    (["--jepa-aux-lambda", "nan"], "invalid"),
    (["--jepa-ema-decay", "1"], "invalid"),
    (["--jepa-ema-decay", "0"], "invalid"),
])
def test_cli(recipe, flags, expected, capsys):
    def config():
        if recipe == "catalyzed":
            catalyzed.main(["--plan", "--target-model-id", "demo", "--target-revision", "test", *flags])
            return json.loads(capsys.readouterr().out)["config"]
        args = transition.parse_args([
            "--dataset-dir", "dataset", "--out-dir", "out", "--drive-ckpt-dir", "ckpt", *flags,
        ])
        if not flags:
            assert jepa.jepa_aux_config_from_args(args).jepa_aux_lambda == 0
        return transition.make_plan(args, {})

    if expected == "invalid":
        with pytest.raises(SystemExit) as exc:
            config()
        assert exc.value.code == 2
    elif expected is None:
        assert "jepa_aux" not in config()
    else:
        cfg = config()["jepa_aux"]
        assert cfg["enabled"] is True
        assert (cfg["jepa_aux_lambda"], cfg["jepa_ema_decay"]) == expected
        assert cfg["proof_adapter_sha256"] == SHA256


def test_loss_and_ema_match_reference():
    pred = [[3, 0], [1, 0], [0, -2]]
    target = [[5, 0], [0, 7], [0, 4]]
    assert jepa.cosine_predictive_loss(pred, target) == pytest.approx((0 + 1 + 2) / 3)
    assert jepa.combined_sft_jepa_loss(2, 1, 0.25) == 2.25
    ema = jepa.ema_update_weights(np.array([1., 5.]), np.array([3., 1.]), 0.996)
    np.testing.assert_allclose(ema, [1.008, 4.984])


def test_guardrails():
    full_rank = np.vstack([np.eye(6), -np.eye(6)])
    views = dict.fromkeys(jepa.VIEW_NAMES, full_rank)
    cfg = jepa.JepaAuxConfig(enabled=True)
    passing = jepa.evaluate_jepa_guardrails(views, 20, 21, cfg)
    assert passing["passed"] and passing["ppl_ok"] and not passing["collapsed"]
    assert passing["reasons"] == []
    assert passing["views"]["answer"]["effective_rank"] == pytest.approx(6)
    assert passing["views"]["answer"]["min_feature_std"] == pytest.approx(1 / np.sqrt(6))

    collapsed = jepa.evaluate_jepa_guardrails(
        {**views, "predictor": np.arange(12)[:, None] @ np.ones((1, 6))}, 20, 20, cfg,
    )
    assert collapsed["collapsed"] and not collapsed["passed"] and collapsed["ppl_ok"]
    assert collapsed["views"]["predictor"]["effective_rank"] == pytest.approx(1)

    for candidate in (21.01, float("inf"), float("nan"), 0, None):
        failed = jepa.evaluate_jepa_guardrails(views, 20, candidate, cfg)
        assert not failed["passed"] and not failed["ppl_ok"] and not failed["collapsed"]
    assert not jepa.evaluate_jepa_guardrails({}, 20, 20, cfg)["passed"]


def test_promoted_adapter_and_file_guards():
    manifest = json.loads((PROOF / "manifest.json").read_text())
    assert manifest["sha256"] == SHA256 == jepa.JepaAuxConfig().proof_adapter_sha256
    assert manifest["recipe"]["jepa_aux_lambda"] == 0.25
    assert manifest["recipe"]["jepa_ema_decay"] == 0.996
    assert manifest["artifact"] == "adapter_model.safetensors"
    artifact = PROOF / manifest["artifact"]
    assert artifact.stat().st_size == manifest["size_bytes"]
    with artifact.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == SHA256
    assert f"{SHA256}  {artifact.name}" in (PROOF / "SHA256SUMS").read_text().splitlines()

    summary = ROOT / "data/s4-colab-wave7b-t2-jepa-b-n600/SUMMARY.md"
    assert str(artifact) in summary.read_text()
    for path in (PREP / "jepa_aux_sft_mixin.py", PREP / "colab_catalyzed_ft_recipe.py",
                 PREP / "colab_dm_transition_lora.py", summary, Path(__file__)):
        source = path.read_text()
        assert "/mnt/raid0/llm/" + "tmp/" not in source, path
        assert not re.search(r"(?<![A-Za-z0-9_])[0-9]{12,19}(?![A-Za-z0-9_])", source), path


@pytest.mark.parametrize("candidate_ppl", [20.0, 22.0])
def test_catalyzed_runtime_requires_jepa_hooks_and_gates_recommendation(candidate_ppl):
    from types import SimpleNamespace

    config = catalyzed.CatalyzedFTConfig(
        "demo", "test", mode="lora", jepa_aux=jepa.JepaAuxConfig(enabled=True),
    )
    target = {"w": np.array([3.], dtype=np.float32)}
    donor = {"w": np.array([8.], dtype=np.float32)}
    full_rank = np.vstack([np.eye(6), -np.eye(6)])
    fitted = []

    def sft_jepa(cfg, baseline, trainer_class):
        assert cfg is config
        assert trainer_class is jepa.JepaAuxTrainer
        fitted.append(baseline)
        return {"w": baseline["w"] + 4}, dict.fromkeys(jepa.VIEW_NAMES, full_rank)

    backend = SimpleNamespace(
        prepare=lambda cfg: (["train"], ["test"]),
        load_target=lambda cfg: target,
        catalyze=lambda cfg, weights: ("donor", donor),
        evaluate=lambda cfg, weights: dict(task=0.9 if weights["w"][0] == 5 else 0.7,
                                           retention=0.7, ppl=20.0),
    )
    with pytest.raises(ValueError, match="requires sft_jepa and wikitext2_ppl"):
        catalyzed.run_recipe(config, backend)
    backend.sft_jepa = sft_jepa
    backend.wikitext2_ppl = lambda cfg, weights: 20.0 if weights is donor or weights is target else candidate_ppl
    receipt = catalyzed.run_recipe(config, backend)
    assert fitted[0] is donor and fitted[1] is target
    assert receipt["jepa_aux_guardrails"]["direct_sft"]["passed"] == (candidate_ppl == 20.0)
    assert receipt["recommended_lambda"] == (0.5 if candidate_ppl == 20.0 else None)
    catalyzed.validate_catalyzed_receipt(receipt)
