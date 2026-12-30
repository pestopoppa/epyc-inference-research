"""Deterministic CPU evidence for the S4 RL stability and promotion gates."""

import json
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.colab_prep import colab_tilda_4b_self_distill as rl  # noqa: E402
from scripts.colab_prep import distill_dwc_cdopd_trainer as es  # noqa: E402
from scripts.colab_prep import s4_rl_promotion_gates as gates  # noqa: E402


@pytest.fixture
def rollout():
    identities = [("checkpoint", str(i), [10], [11, 12]) for i in range(2)]
    records = [([-3.0, -3.0], [1.0, 4.0])] * 2
    digests = [rl.sampler_digest(*key, *row) for key, row in zip(identities, records, strict=True)]
    learner = [torch.full((2,), -3 + math.log(3), requires_grad=True) for _ in identities]
    return learner, torch.tensor([1.0, 0.0]), records, identities, digests


@pytest.mark.parametrize(("mode", "kept", "positive_deleted"), [
    ("delete", [[0, 0], [0, 0]], 2),
    ("cap-all", [[-1, -1], [1, 1]], 0),
    ("M", [[-1, -1], [0, 0]], 0),
    ("TAM", [[-1, 0], [0, 1]], 1),
])
def test_ratio_modes_and_deletion_ledger(rollout, mode, kept, positive_deleted):
    loss, ledger = rl.stability_grpo_loss(*rollout, mode=mode, beta=0)
    loss.backward()
    assert torch.stack([p.grad for p in rollout[0]]) == pytest.approx(
        torch.tensor(kept, dtype=torch.float32) * 0.5, abs=2e-6)
    assert ledger["deleted_tokens"] == sum(x == 0 for row in kept for x in row)
    assert ledger["positive_deleted_tokens"] == positive_deleted
    assert ledger["capped_tokens"] == 4 - ledger["deleted_tokens"]
    assert ledger["positive_trajectories_fully_deleted"] == int(positive_deleted == 2)


@pytest.mark.parametrize(("kind", "value", "token_grad"), [
    ("k1", -0.01 * math.log(3), -0.01 / 4),
    ("k3", 0.01 * (2 - math.log(3)), 0.02 / 4),
])
def test_sampler_kl_includes_deleted_tokens(rollout, kind, value, token_grad):
    loss, _ = rl.stability_grpo_loss(*rollout, mode="delete", kl=kind)
    loss.backward()
    assert loss.item() == pytest.approx(value)
    assert rollout[0][0].grad.tolist() == pytest.approx([token_grad] * 2)


@pytest.mark.parametrize("index", range(6))
def test_provenance_rejects_mismatch(rollout, index):
    _, _, records, identities, _ = rollout
    values = list((*identities[0], *records[0]))
    values[index] = ("changed", "different", [20], [12, 11], [-3.1, -3], [1, 5])[index]
    identities[0], records[0] = values[:4], values[4:]
    with pytest.raises(ValueError, match="provenance"):
        rl.stability_grpo_loss(*rollout)


def test_log_score_and_cutoff():
    assert rl.reference_mixed_log_score([0.75, 0.25], 0, [0.5, 0.5], 0.5) == pytest.approx(
        0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    assert rl.reference_mixed_log_score([0.75, 0.25], 0, [0.5, 0.5], 0.5) > (
        rl.reference_mixed_log_score([0.95, 0.05], 0, [0.5, 0.5], 0.5))
    rows = [{"id": i, "prediction_date": start, "resolution_date": end}
            for i, (start, end) in enumerate([("2026-09-10", "2026-09-15"),
                                            ("2026-09-15", "2026-09-18"),
                                            ("2026-09-16", "2026-09-18")])]
    split = rl.split_dated_forecasts(rows, "2026-09-15")
    assert split == {"train": [rows[0]], "excluded": [rows[1]], "heldout": [rows[2]]}
    with pytest.raises(ValueError, match="duplicate"):
        rl.split_dated_forecasts(rows + rows, "2026-09-15")


def draws(n, correct):
    return [True] * correct + [False] * (n - correct)


def test_large_k_catches_boundary_loss_despite_pass1_gain():
    rows = [{"id": "easy", "base": draws(64, 1), "tuned": draws(64, 32)},
            {"id": "hard", "base": draws(64, 1), "tuned": draws(64, 0)}]
    report = gates.coverage_boundary(rows)
    assert set(report["base"]) == {1, 4, 16, 64}
    assert report["base"][16] == pytest.approx(0.25)
    assert report["delta"][1] > 0
    assert report["delta"][64] == -0.5
    assert not report["passed"]
    assert report["base_only_solved"] == 1
    rows[1]["tuned"][0] = True
    assert gates.coverage_boundary(rows)["passed"]
    with pytest.raises(ValueError, match="enough matched draws"):
        gates.coverage_boundary([{"id": "short", "base": draws(16, 1), "tuned": draws(16, 1)}])


def test_tail_audit_has_five_bins_per_dataset():
    rows = [{"id": str(j), "dataset": dataset, "closed_book": True, "popularity": j,
             "base": draws(16, 1), "tuned": draws(16, int(j >= 2)), "base_margin": j - 5,
             "tuned_margin": 1.25 * (j - 5) + 2} for dataset in gates.TAIL_DATASETS for j in reversed(range(10))]
    report = gates.tail_audit(rows)
    for dataset_report in report.values():
        assert dataset_report["beta"] == pytest.approx(1.25)
        bins = dataset_report["bins"]
        assert [x["n"] for x in bins] == [2] * 5
        assert [x["delta_pass16"] for x in bins] == [-1, 0, 0, 0, 0]
        assert [x["beta"] for x in bins] == pytest.approx([1.25] * 5)
    rows[0]["closed_book"] = False
    with pytest.raises(ValueError, match="closed-book"):
        gates.tail_audit(rows)


def test_es_screen_selects_viable_sigma():
    def rewards(width):
        if width < 0.5:
            return [20, 20]
        return [1 / width, 0]
    sigma, report = es.screen_es_sigma(rewards, 1)
    assert [r["multiplier"] for r in report] == [0.3, 1, 3]
    assert [r["viable"] for r in report] == [False, True, True]
    assert sigma == 1
    assert es.screen_es_sigma(lambda _: [0, 0], 1)[0] is None


def test_es_freezes_before_update_when_optimization_rewards_collapse(monkeypatch):
    model = torch.nn.Module()
    model.lm_head = torch.nn.Linear(1, 1)
    model.register_parameter("lora_B", torch.nn.Parameter(torch.tensor([1.0])))
    monkeypatch.setattr(es, "_attach_lora", lambda *args: model)
    monkeypatch.setattr(es, "_tokenize_row", lambda _tok, row: ([row], [-100]))
    monkeypatch.setattr(es, "_masked_nll",
                        lambda model, ids, *_: model.lora_B if ids == [2] else torch.ones(1))
    _, result = es.run_es_v3_arm(model, None, [1], selection_subset=[2], pop_size=4)
    assert result["freeze"] == "generation"
    assert result["reward_variances"] == [0.0]
    assert result["completed_generations"] == 0
    assert model.lora_B.item() == 1.0
    with pytest.raises(ValueError, match="overlap"):
        es.run_es_v3_arm(model, None, [1], selection_subset=[1], pop_size=4)


def test_cpu_lora_neighborhood_probe_is_norm_scaled_and_reproducible():
    adapter = {"lora_A": torch.tensor([3.0, 4.0]), "lora_B": torch.zeros(2)}

    def evaluate(state):
        distance = (state["lora_A"] - adapter["lora_A"]).norm().item()
        assert torch.equal(state["lora_B"], adapter["lora_B"])
        return 1 - distance, 1.0

    result = es.lora_neighborhood_probe(adapter, evaluate, scale=0.1, draws=4)
    assert result == es.lora_neighborhood_probe(adapter, evaluate, scale=0.1, draws=4)
    assert [a for a, _ in result["scores"]] == pytest.approx([0.5] * 4)
    assert result["shared_neighborhood_share"] == 0
    assert adapter["lora_A"].tolist() == [3, 4]


def test_es_manifest_matches_trainer_defaults():
    path = Path(es.__file__).parent / "manifests" / "colab_distill_dwc_cdopd.manifest.json"
    arm = json.loads(path.read_text())["es_arm"]
    assert arm["sigma_screen"]["multipliers"] == list(es.ES_SIGMA_MULTIPLIERS)
    assert arm["min_reward_variance"] == es.ES_MIN_REWARD_VARIANCE


def test_grpo_training_step_records_forecast_rollout_ledger(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)

    class CpuContext:
        def __init__(self):
            self.torch = torch
            self.model = torch.nn.Linear(1, 2, bias=False)
            self.lm_head = self.model
            self.deadline = SimpleNamespace(check=lambda: None)
            self.args = SimpleNamespace(ratio_mode="TAM", sampler_kl="k1", sampler_kl_beta=0.01)

        def generate(self, questions, n, max_new, seed, *, stability, prompt_suffix):
            assert questions == ["Return a probability distribution"]
            assert stability and not prompt_suffix
            prompt = torch.tensor([[10]])
            records = []
            for token in range(n):
                identity = ("toy-checkpoint", f"{seed}:{token}")
                with torch.no_grad():
                    lp = self.lm_head(torch.ones(1, 1)).log_softmax(-1)[0]
                    sampler = ([lp[token].item()], [-(lp.exp() * lp).sum().item()])
                digest = rl.sampler_digest(*identity, [10], [token], *sampler)
                records.append({"prompt": prompt, "ids": [token], "text": ("[0.8, 0.2]", "[0.2, 0.8]")[token],
                                "identity": identity, "sampler": sampler, "digest": digest})
            return records

        def hidden_on(self, prompt, ids, grad):
            return torch.ones(1, 1), torch.tensor(ids)

    item = {"id": "early", "prediction_date": "2026-09-10", "resolution_date": "2026-09-11",
            "question": "Return a probability distribution", "outcome": 0, "reference": [0.5, 0.5]}
    heldout = dict(item, id="late", prediction_date="2026-09-16", resolution_date="2026-09-17",
                   question="Held-out forecast")
    ctx = CpuContext()
    initial = ctx.model.weight.detach().clone()
    receipt = rl.train_arm(ctx, "GRPO", 0.0, 42, [item, heldout], 1, 2, 1, batch_items=1,
                           forecast_parser=json.loads, forecast_cutoff="2026-09-15")
    ledger, = receipt["stability_steps"]
    assert ledger["step"] == 0 and ledger["tokens"] == 2 and ledger["deleted_tokens"] == 0
    assert len(set(ledger["sampler_digests"])) == 2
    assert not torch.equal(initial, ctx.model.weight)
