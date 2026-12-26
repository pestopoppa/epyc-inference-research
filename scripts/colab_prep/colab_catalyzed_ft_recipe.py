"""Model-agnostic Catalyzed Finetuning recipe with a pluggable Colab backend."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from numbers import Real
from pathlib import Path

if __package__:
    from . import jepa_aux_sft_mixin as jepa
else:
    import jepa_aux_sft_mixin as jepa


@dataclass(frozen=True)
class CatalyzedFTConfig:
    target_model_id: str
    target_revision: str
    catalysis_dataset: str = "HuggingFaceFW/fineweb-edu"
    catalysis_tokens: int = 20_000_000
    catalysis_lr: float = 1e-7
    sft_steps: int = 400
    sft_lr: float = 3e-5
    mode: str = "full"
    lora_r: int = 16
    lambdas: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    include_direct_sft_control: bool = True
    seed: int = 42
    jepa_aux: jepa.JepaAuxConfig | None = None

    def __post_init__(self):
        if isinstance(self.jepa_aux, Mapping):
            object.__setattr__(self, "jepa_aux", jepa.JepaAuxConfig(**self.jepa_aux))
        if self.jepa_aux is not None and not isinstance(self.jepa_aux, jepa.JepaAuxConfig):
            raise ValueError("jepa_aux must contain a JEPA configuration")
        if any(not isinstance(value, str) or not value.strip() for value in (
            self.target_model_id, self.target_revision, self.catalysis_dataset
        )):
            raise ValueError("model ID, revision and catalysis dataset are required")
        if self.mode not in ("full", "lora") or self.include_direct_sft_control is not True:
            raise ValueError("full or lora mode and direct-SFT control are required")
        if any(type(n) is not int or n <= 0 for n in (self.catalysis_tokens, self.sft_steps, self.lora_r)):
            raise ValueError("catalysis_tokens, sft_steps and lora_r must be positive integers")
        if type(self.seed) is not int or any(
            not _finite(lr) or lr <= 0 for lr in (self.catalysis_lr, self.sft_lr)
        ):
            raise ValueError("seed must be an integer and learning rates must be positive and finite")
        if (
            any(not _finite(lam) or lam < 0 for lam in self.lambdas)
            or len(set(self.lambdas)) != len(self.lambdas)
            or not {0.5, 0.75}.issubset(self.lambdas)
        ):
            raise ValueError("lambda grid must have unique nonnegative values including 0.5 and 0.75")
        object.__setattr__(self, "lambdas", tuple(float(lam) for lam in self.lambdas))


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _fp32(tensor):
    import numpy as np

    if hasattr(tensor, "detach"):
        if not tensor.is_floating_point():
            raise ValueError("weight dictionaries must contain floating-point tensors")
        tensor = tensor.detach().float().cpu().numpy()
    array = np.asarray(tensor)
    if array.dtype.kind != "f":
        raise ValueError("weight dictionaries must contain floating-point tensors")
    return np.asarray(array, dtype="<f4")


def _aligned(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("K2: weight names must match and be nonempty")
    for name in left:
        if _fp32(left[name]).shape != _fp32(right[name]).shape:
            raise ValueError(f"K2: tensor shapes differ for {name}")


def _weights_evidence(weights, *, norms=False):
    """Hash sorted names, shapes and contiguous little-endian FP32 bytes."""
    import numpy as np

    if not weights:
        raise ValueError("weight dictionaries must be nonempty")
    digest = hashlib.sha256()
    l2 = max_abs = 0.0
    for name in sorted(weights):
        array = _fp32(weights[name])
        if not np.isfinite(array).all():
            raise ValueError(f"nonfinite weights for {name}")
        header = json.dumps([name, array.shape], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(memoryview(array.ravel(order="C")).cast("B"))
        if norms and array.size:
            flat = array.ravel().astype(np.float64)
            l2 = math.hypot(l2, float(np.linalg.norm(flat)))
            max_abs = max(max_abs, float(np.max(np.abs(flat))))
    evidence = {"sha256": digest.hexdigest(), "tensor_count": len(weights)}
    if norms:
        evidence.update(l2_norm=l2, max_abs=max_abs)
    return evidence


def _check_leakage(check):
    if (
        not isinstance(check, Mapping)
        or type(check.get("train_test_overlap")) is not int
        or check["train_test_overlap"] != 0
        or any(type(check.get(key)) is not int or check[key] <= 0 for key in ("train_count", "test_count"))
    ):
        raise ValueError("leakage check requires nonempty splits and zero train/test overlap")


def check_split_overlap(train_keys, test_keys):
    """Compare normalized task input strings, without labels, across fixed splits."""
    def normalize(keys):
        normalized = {" ".join(key.casefold().split()) for key in keys}
        if "" in normalized:
            raise ValueError("task overlap keys must be nonempty")
        return normalized

    train, test = normalize(train_keys), normalize(test_keys)
    check = {
        "train_test_overlap": len(train & test),
        "train_count": len(train),
        "test_count": len(test),
    }
    _check_leakage(check)
    return check


def _target_identity(config):
    return {"model_id": config.target_model_id, "revision": config.target_revision}


def _catalysis(config):
    return {
        "dataset": config.catalysis_dataset,
        "tokens": config.catalysis_tokens,
        "lr": config.catalysis_lr,
        "seed": config.seed,
    }


def build_donor_provenance(config, target_sd, donor_sd, donor_id, leakage_check):
    """Record the trained catalysis checkpoint and the exact target it started from."""
    _check_leakage(leakage_check)
    _aligned(target_sd, donor_sd)
    provenance = {
        "kind": "catalyzed",
        "target": _target_identity(config),
        "donor_id": donor_id,
        "catalysis": _catalysis(config),
        "target_weights": _weights_evidence(target_sd),
        "donor_weights": _weights_evidence(donor_sd, norms=True),
        "leakage_check": dict(leakage_check),
    }
    _check_donor(provenance)
    return provenance


def _check_weights(evidence, *, norms=False):
    if (
        not isinstance(evidence, Mapping)
        or not isinstance(evidence.get("sha256"), str)
        or not re.fullmatch(r"[a-f0-9]{64}", evidence["sha256"])
        or type(evidence.get("tensor_count")) is not int
        or evidence["tensor_count"] <= 0
        or (norms and any(
            not _finite(evidence.get(key)) or evidence[key] < 0 for key in ("l2_norm", "max_abs")
        ))
    ):
        raise ValueError("K2: missing or invalid weight provenance")


def _check_donor(provenance):
    if (
        not isinstance(provenance, Mapping)
        or provenance.get("kind") != "catalyzed"
        or not isinstance(provenance.get("donor_id"), str)
        or not provenance["donor_id"].strip()
        or not isinstance(provenance.get("target"), Mapping)
        or not isinstance(provenance.get("catalysis"), Mapping)
    ):
        raise ValueError("K2: catalyzed donor provenance is required")
    target, donor = provenance.get("target_weights"), provenance.get("donor_weights")
    _check_weights(target)
    _check_weights(donor, norms=True)
    if donor["sha256"] == target["sha256"] or donor["tensor_count"] != target["tensor_count"]:
        raise ValueError("K2: catalyzed donor must differ from its raw target and match its tensor count")
    _check_leakage(provenance.get("leakage_check"))


def _matches_weights(weights, recorded):
    return all(recorded[key] == value for key, value in _weights_evidence(weights).items())


def compute_fp32_task_delta(donor_sd, sft_sd, *, donor_prov=None):
    """Subtract the verified catalyzed donor from dense post-SFT weights in FP32."""
    _check_donor(donor_prov)
    _aligned(donor_sd, sft_sd)
    if not _matches_weights(donor_sd, donor_prov["donor_weights"]):
        raise ValueError("K2: baseline weights do not match the catalyzed donor")
    return {name: _fp32(sft_sd[name]) - _fp32(donor_sd[name]) for name in donor_sd}


def build_delta_provenance(donor_sd, sft_sd, *, donor_prov):
    """Return provenance for the FP32 delta derived from these two checkpoints."""
    delta = compute_fp32_task_delta(donor_sd, sft_sd, donor_prov=donor_prov)
    return _record_delta(sft_sd, delta, donor_prov)


def _record_delta(sft_sd, delta, donor_prov):
    return {
        "target": dict(donor_prov["target"]),
        "donor_id": donor_prov["donor_id"],
        "donor_sha256": donor_prov["donor_weights"]["sha256"],
        "catalysis": dict(donor_prov["catalysis"]),
        "leakage_check": dict(donor_prov["leakage_check"]),
        "sft_weights": _weights_evidence(sft_sd),
        "delta_weights": _weights_evidence(delta, norms=True),
    }


def _check_delta(provenance, donor):
    if (
        not isinstance(provenance, Mapping)
        or any(provenance.get(key) != donor[key] for key in (
            "target", "donor_id", "catalysis", "leakage_check"
        ))
        or provenance.get("donor_sha256") != donor["donor_weights"]["sha256"]
    ):
        raise ValueError("K2: delta provenance must identify the verified catalyzed donor")
    for key in ("sft_weights", "delta_weights"):
        weights = provenance.get(key)
        _check_weights(weights, norms=key == "delta_weights")
        if weights["tensor_count"] != donor["donor_weights"]["tensor_count"]:
            raise ValueError("K2: delta provenance tensor counts do not match donor")


def apply_fp32_task_delta(target_sd, delta_sd, lam, *, donor_prov=None, delta_prov=None):
    """Apply a verified delta to the donor's original target in FP32."""
    import numpy as np

    _check_donor(donor_prov)
    _check_delta(delta_prov, donor_prov)
    _aligned(target_sd, delta_sd)
    if _weights_evidence(target_sd) != donor_prov["target_weights"]:
        raise ValueError("K2: target weights do not match the donor's origin")
    if not _matches_weights(delta_sd, delta_prov["delta_weights"]):
        raise ValueError("K2: delta weights do not match delta provenance")
    if not _finite(lam) or not 0 <= lam <= np.finfo(np.float32).max:
        raise ValueError("lambda must be finite, nonnegative and representable in FP32")
    return {name: _fp32(target_sd[name]) + np.float32(lam) * _fp32(delta_sd[name]) for name in target_sd}


def _check_readout(readout):
    if (
        not isinstance(readout, Mapping)
        or any(not _finite(readout.get(metric)) for metric in ("task", "retention", "ppl"))
        or readout["ppl"] <= 0
    ):
        raise ValueError("held-out task, retention and positive perplexity readouts are required")


def _select(direct, grid):
    def dominates(left, right):
        gains = [left[metric] - right[metric] for metric in ("task", "retention")]
        return min(gains) >= 0 and max(gains) > 0

    frontier = [
        float(lam) for lam, readout in grid.items()
        if not any(dominates(other, readout) for other in (direct, *grid.values()))
    ]
    candidates = [
        lam for lam in frontier if lam > 0 and dominates(grid[str(lam)], direct)
    ]

    def rank(lam):
        readout = grid[str(lam)]
        return readout["task"], readout["retention"], -readout["ppl"], -lam

    return sorted(frontier), max(candidates, key=rank, default=None)


def _recipe_config(config):
    values = asdict(config)
    if config.jepa_aux is None or not config.jepa_aux.enabled:
        values.pop("jepa_aux")
    return values


def _check_jepa_receipts(guards):
    if not isinstance(guards, Mapping) or set(guards) != {"donor_sft", "direct_sft"}:
        raise ValueError("JEPA requires guardrail receipts for both SFT arms")
    for guard in guards.values():
        if type(guard["passed"]) is not bool or not isinstance(guard["reasons"], list) or (
            guard["passed"] != (guard["collapsed"] is False and guard["ppl_ok"] is True and not guard["reasons"])
        ):
            raise ValueError("inconsistent JEPA guardrail status")
    return all(guard["passed"] for guard in guards.values())


def build_pareto_receipt(config, donor_prov, delta_prov, leakage_check, direct_sft_readout, lambda_readouts,
                         *, jepa_guardrails=None):
    grid = {}
    for key, readout in lambda_readouts.items():
        lam = str(float(key))
        if lam in grid:
            raise ValueError("duplicate lambda readout")
        grid[lam] = readout
    for readout in (direct_sft_readout, *grid.values()):
        _check_readout(readout)
    frontier, recommended = _select(direct_sft_readout, grid)
    receipt = {
        "config": {**_recipe_config(config), "lambdas": list(config.lambdas)},
        "donor_provenance": donor_prov,
        "delta_provenance": delta_prov,
        "leakage_check": leakage_check,
        "direct_sft": direct_sft_readout,
        "lambda_readouts": grid,
        "pareto_frontier": frontier,
        "recommended_lambda": recommended,
    }
    if config.jepa_aux and config.jepa_aux.enabled:
        receipt["jepa_aux_guardrails"] = jepa_guardrails
        if not _check_jepa_receipts(jepa_guardrails):
            receipt["recommended_lambda"] = None
    validate_catalyzed_receipt(receipt)
    return receipt


def validate_catalyzed_receipt(receipt):
    """Raise ValueError when a receipt is missing required or consistent evidence."""
    try:
        config = CatalyzedFTConfig(**receipt["config"])
        direct, grid = receipt["direct_sft"], receipt["lambda_readouts"]
        donor, delta = receipt["donor_provenance"], receipt["delta_provenance"]
        leakage = receipt["leakage_check"]
        _check_leakage(leakage)
        _check_donor(donor)
        _check_delta(delta, donor)
        if (
            donor["target"] != _target_identity(config)
            or donor["catalysis"] != _catalysis(config)
            or donor["leakage_check"] != leakage
        ):
            raise ValueError("donor provenance must match the configuration and split check")
        if not isinstance(grid, Mapping) or set(grid) != {str(lam) for lam in config.lambdas}:
            raise ValueError("readouts must cover the full configured lambda grid")
        for readout in (direct, *grid.values()):
            _check_readout(readout)
        frontier, recommended = _select(direct, grid)
        if config.jepa_aux and config.jepa_aux.enabled:
            if not _check_jepa_receipts(receipt["jepa_aux_guardrails"]):
                recommended = None
        if (frontier, recommended) != (receipt["pareto_frontier"], receipt["recommended_lambda"]):
            raise ValueError("Pareto frontier or recommendation does not match readouts")
    except (KeyError, TypeError) as exc:
        raise ValueError("incomplete or malformed Catalyzed Finetuning receipt") from exc


def run_recipe(config, backend):
    """Execute with a backend providing fixed splits and immutable dense checkpoints.

    prepare(config) returns train/test input keys and pins the evaluation sets.
    load_target(config), catalyze(config, target) -> (donor_id, donor), and
    sft(config, baseline) implement training. Both SFT calls use the same train
    data and settings. LoRA backends merge adapters into dense checkpoint weights
    before returning. evaluate(config, weights) returns task, retention and ppl
    on the same held-out sets in every arm. Weight inputs are read-only snapshots.

    With JEPA enabled, sft_jepa(config, baseline, trainer_class) returns
    (weights, held_out_views). The backend constructs trainer_class(model,
    config.jepa_aux), combines losses through its loss method, updates the
    target after optimizer steps, and collects its views on the held-out split.
    wikitext2_ppl(config, weights) scores each arm and its starting checkpoint
    using the same fixed WikiText-2 test tokens (see jepa.wikitext2_perplexity).
    """
    cfg = config.jepa_aux
    guards = {}
    if cfg and cfg.enabled and not all(callable(getattr(backend, name, None))
                                       for name in ("sft_jepa", "wikitext2_ppl")):
        raise ValueError("JEPA backend requires sft_jepa and wikitext2_ppl")

    def fit(baseline, arm):
        if not cfg or not cfg.enabled:
            return backend.sft(config, baseline)
        weights, views = backend.sft_jepa(config, baseline, jepa.JepaAuxTrainer)
        guards[arm] = jepa.evaluate_jepa_guardrails(
            views, backend.wikitext2_ppl(config, baseline), backend.wikitext2_ppl(config, weights), cfg,
        )
        return weights

    train_keys, test_keys = backend.prepare(config)
    leakage = check_split_overlap(train_keys, test_keys)
    target = backend.load_target(config)
    donor_id, donor = backend.catalyze(config, target)
    donor_prov = build_donor_provenance(config, target, donor, donor_id, leakage)
    sft = fit(donor, "donor_sft")
    delta = compute_fp32_task_delta(donor, sft, donor_prov=donor_prov)
    delta_prov = _record_delta(sft, delta, donor_prov)
    del donor, sft
    direct = backend.evaluate(config, fit(target, "direct_sft"))
    grid = {}
    for lam in config.lambdas:
        merged = apply_fp32_task_delta(target, delta, lam, donor_prov=donor_prov, delta_prov=delta_prov)
        grid[lam] = backend.evaluate(config, merged)
        del merged
    return build_pareto_receipt(config, donor_prov, delta_prov, leakage, direct, grid, jepa_guardrails=guards)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--run", action="store_true")
    parser.add_argument("--config", type=Path, help="JSON overrides for CatalyzedFTConfig")
    parser.add_argument("--target-model-id")
    parser.add_argument("--target-revision")
    parser.add_argument("--mode", choices=("full", "lora"))
    parser.add_argument("--backend", help="importable training/evaluation backend module for --run")
    jepa.add_jepa_aux_cli_args(parser)
    args = parser.parse_args(argv)
    try:
        values = json.loads(args.config.read_text()) if args.config else {}
        for key in ("target_model_id", "target_revision", "mode"):
            if getattr(args, key) is not None:
                values[key] = getattr(args, key)
        cli_jepa = jepa.jepa_aux_config_from_args(args)
        if args.jepa_aux or args.jepa_aux_lambda is not None:
            values["jepa_aux"] = cli_jepa
        config = CatalyzedFTConfig(**values)
        if args.jepa_ema_decay is not None and config.jepa_aux is not None:
            config = replace(config, jepa_aux=replace(config.jepa_aux, jepa_ema_decay=cli_jepa.jepa_ema_decay))
        if args.run:
            if not args.backend:
                parser.error("--run requires --backend")
            result = run_recipe(config, importlib.import_module(args.backend))
        else:
            result = {
                "config": _recipe_config(config),
                "stages": [
                    "check_task_split_overlap", "load_target", "train_catalyzed_donor",
                    "train_donor_sft", "record_fp32_task_delta", "train_direct_sft",
                    "evaluate_direct_sft", "transplant_and_evaluate_lambda_grid",
                    "build_pareto_receipt",
                ],
                "readouts": ["task", "retention", "ppl"],
            }
            if config.jepa_aux and config.jepa_aux.enabled:
                result["stages"].insert(-1, "evaluate_jepa_rank_collapse_and_wikitext2_ppl")
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, TypeError, ImportError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
