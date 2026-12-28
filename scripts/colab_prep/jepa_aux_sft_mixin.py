"""Opt-in cosine JEPA for SFT, with held-out embedding and WikiText-2 checks."""

import math
from copy import deepcopy
from dataclasses import dataclass
from numbers import Real


@dataclass(frozen=True)
class JepaAuxConfig:
    enabled: bool = False
    jepa_aux_lambda: float = 0.25
    jepa_ema_decay: float = 0.996
    max_ppl_regression_ratio: float = 1.05
    min_effective_rank: float = 4.0
    min_feature_std: float = 1e-3
    proof_adapter_sha256: str = "168075a66d2771d93c1a9977015df7d5447149ad6de290bcb98d0d83638b402d"

    discrete_answer_labels: bool = False

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        if type(self.discrete_answer_labels) is not bool:
            raise ValueError("discrete_answer_labels must be a boolean")
        if not _finite(self.jepa_aux_lambda) or self.jepa_aux_lambda < 0:
            raise ValueError("jepa_aux_lambda must be finite and nonnegative")
        if not _finite(self.jepa_ema_decay) or not 0 < self.jepa_ema_decay < 1:
            raise ValueError("jepa_ema_decay must be strictly between zero and one")
        for value, minimum, name in (
            (self.max_ppl_regression_ratio, 1, "max_ppl_regression_ratio"),
            (self.min_effective_rank, 1, "min_effective_rank"),
            (self.min_feature_std, 0, "min_feature_std"),
        ):
            if not _finite(value) or value < minimum:
                raise ValueError(f"{name} must be finite and at least {minimum}")


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def add_jepa_aux_cli_args(parser):
    parser.add_argument("--jepa-aux", action="store_true", help="enable auxiliary cosine JEPA")
    parser.add_argument("--jepa-aux-lambda", type=float, help="loss weight (0.25 with --jepa-aux, otherwise 0)")
    parser.add_argument("--jepa-ema-decay", type=float, default=None, help="target EMA decay (default 0.996)")


def jepa_aux_config_from_args(args):
    enabled = getattr(args, "jepa_aux", False)
    weight = getattr(args, "jepa_aux_lambda", None)
    if weight is None:
        weight = 0.25 if enabled else 0.0
    decay = getattr(args, "jepa_ema_decay", None)
    return JepaAuxConfig(
        enabled=enabled or weight > 0,
        jepa_aux_lambda=weight,
        jepa_ema_decay=0.996 if decay is None else decay,
    )


def cosine_predictive_loss(pred_embeds, target_embeds):
    if hasattr(pred_embeds, "detach"):
        from torch.nn.functional import cosine_similarity

        if pred_embeds.shape != target_embeds.shape or pred_embeds.ndim != 2 or not pred_embeds.numel():
            raise ValueError("cosine loss requires matching nonempty embedding matrices")
        return (1 - cosine_similarity(pred_embeds.float(), target_embeds.float(), dim=-1)).mean()

    import numpy as np

    pred, target = (np.asarray(view, dtype=float) for view in (pred_embeds, target_embeds))
    if pred.shape != target.shape or pred.ndim != 2 or not pred.size:
        raise ValueError("cosine loss requires matching nonempty embedding matrices")
    pred = pred / np.maximum(np.linalg.norm(pred, axis=-1, keepdims=True), 1e-8)
    target = target / np.maximum(np.linalg.norm(target, axis=-1, keepdims=True), 1e-8)
    return float((1 - np.sum(pred * target, axis=-1)).mean())


def combined_sft_jepa_loss(sft_loss, jepa_loss, jepa_aux_lambda):
    return sft_loss + jepa_aux_lambda * jepa_loss


def ema_update_weights(target_params, online_params, ema_decay):
    """Return updated weights for a pair of scalars, arrays, or tensors."""
    if isinstance(target_params, (list, tuple)) or isinstance(online_params, (list, tuple)):
        import numpy as np

        target_params, online_params = np.asarray(target_params), np.asarray(online_params)
    return ema_decay * target_params + (1 - ema_decay) * online_params


VIEW_NAMES = ("context", "answer", "predictor")
WIKITEXT2_TOKENS = 65_000


def evaluate_jepa_guardrails(views_embeds, base_ppl, candidate_ppl, cfg):
    import numpy as np

    reasons, views = [], {}
    for name in VIEW_NAMES:
        try:
            embeds = views_embeds[name]
            if hasattr(embeds, "detach"):
                embeds = embeds.detach().float().cpu().numpy()
            matrix = np.asarray(embeds, dtype=float)
            if matrix.ndim != 2 or matrix.shape[0] < 2 or not matrix.shape[1] or not np.isfinite(matrix).all():
                raise ValueError
            # Scale before centering to avoid overflow in the spectral calculation.
            scale = np.abs(matrix).max()
            scaled = matrix / scale if scale else matrix
            centered = scaled - scaled.mean(axis=0)
            singular = np.linalg.svd(centered, compute_uv=False)
            mass = singular[singular > 0]
            if mass.size:
                mass = mass / mass.sum()
                mass = mass[mass > 0]
            rank = math.exp(-float(np.sum(mass * np.log(mass)))) if mass.size else 0.0
            min_std = float(centered.std(axis=0).min() * scale)
            rms = float(np.sqrt(np.mean(centered ** 2)) * scale)
            top = float(mass.max()) if mass.size else 0.0
            rank_ratio = rank / min(matrix.shape[0] - 1, matrix.shape[1])
            collapsed = (rank < cfg.min_effective_rank or min_std < cfg.min_feature_std
                         or rms < 1e-3 or rank_ratio < 0.10 or top >= 0.90)
            if name == "answer" and cfg.discrete_answer_labels:
                collapsed = rank < 1.5 or min_std < cfg.min_feature_std
            elif name == "predictor" and cfg.discrete_answer_labels:
                collapsed = (rank < cfg.min_effective_rank or min_std < cfg.min_feature_std
                             or rms < 1e-3 or top >= 0.90)
            views[name] = dict(samples=matrix.shape[0], effective_rank=rank, min_feature_std=min_std,
                               centered_rms=rms, top_singular_ratio=top,
                               effective_rank_ratio=rank_ratio, collapsed=collapsed)
        except (KeyError, TypeError, ValueError, OverflowError, np.linalg.LinAlgError):
            views[name] = dict(collapsed=True, error="missing or invalid embedding matrix")
        if views[name]["collapsed"]:
            reasons.append(f"{name} failed rank or collapse checks")
    collapsed = bool(reasons)
    valid_ppl = all(_finite(value) and value > 0 for value in (base_ppl, candidate_ppl))
    ppl_ok = valid_ppl and candidate_ppl <= base_ppl * cfg.max_ppl_regression_ratio
    if not ppl_ok:
        reasons.append("WikiText-2 perplexity missing, invalid, or above the regression limit")
    return dict(passed=not reasons, collapsed=collapsed, views=views, ppl_ok=ppl_ok, reasons=reasons,
                base_ppl=float(base_ppl) if valid_ppl else None,
                candidate_ppl=float(candidate_ppl) if valid_ppl else None)


class JepaAuxTrainer:
    """Torch training helper for decoder-only models with a .model decoder.

    Instantiate before creating the optimizer. Save and restore state_dict()
    alongside trainer checkpoints and call update_target after optimizer steps.
    """

    def __init__(self, model, cfg):
        import torch

        self.cfg = cfg
        self.target = deepcopy(model).requires_grad_(False).eval()
        named = dict(self.target.named_parameters())
        self.ema_pairs = {
            name: (named[name], param) for name, param in model.named_parameters() if param.requires_grad
        }
        width = getattr(model.config, "hidden_size", None) or getattr(
            getattr(model.config, "text_config", None), "hidden_size", None
        )
        self.predictor = torch.nn.Sequential(
            torch.nn.Linear(width, 256), torch.nn.GELU(), torch.nn.Linear(256, width)
        ).to(next(model.parameters()).device)
        model.add_module("jepa_predictor", self.predictor)

    def update_target(self):
        import torch

        with torch.no_grad():
            for target, online in self.ema_pairs.values():
                target.lerp_(online, 1 - self.cfg.jepa_ema_decay)

    def state_dict(self):
        return {"predictor": self.predictor.state_dict(),
                "target": {name: target.detach().cpu() for name, (target, _) in self.ema_pairs.items()}}

    def load_state_dict(self, state):
        import torch

        if set(state["target"]) != self.ema_pairs.keys():
            raise ValueError("JEPA checkpoint target parameter names do not match")
        self.predictor.load_state_dict(state["predictor"])
        with torch.no_grad():
            for name, (target, _) in self.ema_pairs.items():
                target.copy_(state["target"][name])

    @staticmethod
    def decoder(model):
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        return base.model

    def views(self, model, inputs, answer_labels, hidden=None):
        import torch
        from torch.nn.utils.rnn import pad_sequence

        ids, active = inputs["input_ids"], inputs["attention_mask"].bool()
        answers = active & answer_labels.ne(-100)
        context = active & answers.cumsum(dim=1).eq(0)
        if not (context.any(dim=1) & answers.any(dim=1)).all():
            raise ValueError("JEPA requires a nonempty prefix and supervised answer for every row")
        if hidden is None:
            hidden = self.decoder(model)(**inputs, use_cache=False).last_hidden_state
        context_vec = (hidden.float() * context.unsqueeze(-1)).sum(dim=1) / context.sum(dim=1, keepdim=True)
        with torch.no_grad():
            tokens = pad_sequence([row[mask] for row, mask in zip(ids, answers, strict=True)], batch_first=True)
            mask = torch.arange(tokens.shape[1], device=tokens.device) < answers.sum(dim=1, keepdim=True)
            hidden = self.decoder(self.target)(input_ids=tokens, attention_mask=mask.long(),
                                              use_cache=False).last_hidden_state
            answer_vec = (hidden.float() * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        return dict(context=context_vec, answer=answer_vec, predictor=self.predictor(context_vec.float()))

    def loss(self, sft_loss, model, inputs, answer_labels, hidden=None):
        views = self.views(model, inputs, answer_labels, hidden)
        auxiliary = cosine_predictive_loss(views["predictor"], views["answer"])
        return combined_sft_jepa_loss(sft_loss, auxiliary, self.cfg.jepa_aux_lambda)


def wikitext2_perplexity(model, wiki_ids):
    """Score the pilot's fixed token budget in chunks sharing one boundary token."""
    import torch

    if len(wiki_ids) != WIKITEXT2_TOKENS + 1:
        raise ValueError("WikiText-2 token slice does not match the pilot budget")
    nll = 0.0
    with torch.inference_mode():
        for offset in range(0, WIKITEXT2_TOKENS, 512):
            chunk = wiki_ids[offset:offset + 513].unsqueeze(0)
            loss = model(input_ids=chunk, labels=chunk, use_cache=False).loss
            nll += loss.item() * (chunk.shape[1] - 1)
    try:
        return math.exp(nll / WIKITEXT2_TOKENS)
    except OverflowError:
        return math.inf
