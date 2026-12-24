#!/usr/bin/env python3
"""Reference PyTorch DFlash2 drafter with llama.cpp C14 semantics, plus block-diffusion training losses.

Mirrors src/models/dflash.cpp @ eee3da838 (graph<true> encoder, graph<false> decoder, build_dflash2_conv,
build_post_sampling selector) so that a checkpoint trained here converts with convert_hf_to_gguf.py
(DFlash2DraftModel) and decodes the same way in llama-server. Parameter names are the HF names the converter
maps (gguf-py tensor_mapping.py: model.fc, model.hidden_norm, attention_conv.base_kernel, ...).

Supports:
  - Fixed position-decayed CE/KL loss (baseline) and D-PACE / D-PAKL detached dynamic weights
    (arXiv:2605.18810v1, Lucas-TY/D-PACE @ f36bad6) with exact two-stage masking and
    `dpace_norm='valid_tokens'` (fixing the 128x-3,456x `/bsz` scale trap that drowns sel_loss).
  - SpecZip 16x PCA-RWF direct-on-code encoder path (`forward_from_speczip`) and zero-bias serving
    projection fold (`fold_speczip_fc`, exact with `fc.bias=False` under `mean_in_subspace`/`uncentered`).
  - Left-padding invariance (`ctx_valid` / `pad_token_id`) across logits, loss, gradients, and greedy drafting.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DF2Config:
    hidden_size: int = 5120
    intermediate_size: int = 17408
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e7
    sliding_window: int = 2048
    target_hidden_size: int | None = 5120   # None -> hidden_size (native-width fc input)
    target_layer_ids: list = field(default_factory=lambda: [5, 19, 33, 47, 61])  # HF ids; GGUF taps are +1
    block_size: int = 8
    mask_token_id: int = 248070
    pad_token_id: int | None = None
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    vocab_size: int = 248320
    # Experimental DraftPort affine-encoder contract (defaults == native behaviour)
    fc_bias: bool = False
    draftport_donor_model: str = ""
    draftport_target_model: str = ""

    @property
    def fc_in_dim(self) -> int:
        return len(self.target_layer_ids) * int(self.target_hidden_size or self.hidden_size)

    @classmethod
    def from_hf(cls, cfg: dict) -> "DF2Config":
        d = cfg.get("dflash_config", {})
        pad_id = d.get("pad_token_id", cfg.get("pad_token_id"))
        return cls(
            hidden_size=cfg["hidden_size"],
            intermediate_size=cfg["intermediate_size"],
            num_hidden_layers=cfg["num_hidden_layers"],
            num_attention_heads=cfg["num_attention_heads"],
            num_key_value_heads=cfg["num_key_value_heads"],
            head_dim=cfg.get("head_dim", 128),
            rms_norm_eps=cfg.get("rms_norm_eps", 1e-6),
            rope_theta=cfg.get("rope_theta", 1e7),
            sliding_window=cfg.get("sliding_window") or 0,
            target_hidden_size=cfg["target_hidden_size"],
            target_layer_ids=list(d["target_layer_ids"]),
            block_size=int(d["block_size"]),
            mask_token_id=int(d["mask_token_id"]),
            pad_token_id=None if pad_id is None else int(pad_id),
            conv_kernel_size=int(d["conv_kernel_size"]),
            conv_group_size=int(d["conv_group_size"]),
            selector_rank=int(d["selector_rank"]),
            selector_top_k=int(d["selector_top_k"]),
            vocab_size=cfg["vocab_size"],
        )


class RMSNorm(nn.Module):
    def __init__(self, n: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def rope_neox(x: torch.Tensor, pos: torch.Tensor, base: float) -> torch.Tensor:
    """x [..., T, H, D], pos [..., T] -> NeoX rotation (first half / second half pairs), as ggml_rope_ext NEOX."""
    d = x.shape[-1]
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    ang = pos.float()[..., None] * inv                                # [..., T, D/2]
    cos, sin = ang.cos()[..., None, :], ang.sin()[..., None, :]       # broadcast over heads
    x1, x2 = x[..., : d // 2].float(), x[..., d // 2:].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(x.dtype)


class DF2Conv(nn.Module):
    """build_dflash2_conv: per-token dynamic grouped kernel + static base kernel, causal shift inside each block.
    base_kernel [2, K, H] (GGUF ne [H, K, 2]); kernel_projection H -> G*K*2 laid out [side, tap, group]."""

    def __init__(self, c: DF2Config):
        super().__init__()
        self.K, self.G, self.H = c.conv_kernel_size, c.hidden_size // c.conv_group_size, c.hidden_size
        self.gs = c.conv_group_size
        self.base_kernel = nn.Parameter(torch.zeros(2, self.K, self.H))
        self.kernel_projection = nn.Linear(self.H, self.G * self.K * 2, bias=False)

    def coeffs(self, h_norm: torch.Tensor) -> torch.Tensor:          # [A, B, H] -> [A, B, 2, K, G]
        A, B, _ = h_norm.shape
        return self.kernel_projection(h_norm).view(A, B, 2, self.K, self.G)

    def conv(self, x: torch.Tensor, coeffs: torch.Tensor, side: int) -> torch.Tensor:
        A, B, H = x.shape
        out = None
        for tap in range(self.K):
            vals = x if tap == 0 else F.pad(x, (0, 0, tap, 0))[:, :B]   # shift by tap within the block, zero fill
            c = coeffs[:, :, side, tap, :].repeat_interleave(self.gs, dim=-1)   # [A, B, H]
            term = (c + self.base_kernel[side, tap]) * vals
            out = term if out is None else out + term
        return out


class DF2Layer(nn.Module):
    def __init__(self, c: DF2Config):
        super().__init__()
        self.c = c
        H, nh, nkv, hd = c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.input_layernorm = RMSNorm(H, c.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(H, c.rms_norm_eps)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(H, nh * hd, bias=False)
        self.self_attn.k_proj = nn.Linear(H, nkv * hd, bias=False)
        self.self_attn.v_proj = nn.Linear(H, nkv * hd, bias=False)
        self.self_attn.o_proj = nn.Linear(nh * hd, H, bias=False)
        self.self_attn.q_norm = RMSNorm(hd, c.rms_norm_eps)
        self.self_attn.k_norm = RMSNorm(hd, c.rms_norm_eps)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(H, c.intermediate_size, bias=False)
        self.mlp.up_proj = nn.Linear(H, c.intermediate_size, bias=False)
        self.mlp.down_proj = nn.Linear(c.intermediate_size, H, bias=False)
        self.attention_conv = DF2Conv(c)
        self.mlp_conv = DF2Conv(c)

    def ctx_kv(self, g: torch.Tensor, pos: torch.Tensor):
        """graph<false> embd batch: K/V injection from the encoded target features (no attn_norm, k_norm + rope)."""
        c = self.c
        k = self.self_attn.k_norm(self.self_attn.k_proj(g).view(*g.shape[:-1], c.num_key_value_heads, c.head_dim))
        v = self.self_attn.v_proj(g).view(*g.shape[:-1], c.num_key_value_heads, c.head_dim)
        return rope_neox(k, pos, c.rope_theta), v

    def forward(self, x, pos, ctx_k, ctx_v, mask):
        """x [A, B, H] block rows, pos [A, B]; ctx_k/v [N, kvh, d]; mask [A*B, N + A*B] bool (True = attend)."""
        c = self.c
        A, B, H = x.shape
        h = self.input_layernorm(x)
        co = self.attention_conv.coeffs(h)
        h = self.attention_conv.conv(h, co, 0)
        q = self.self_attn.q_norm(self.self_attn.q_proj(h).view(A, B, c.num_attention_heads, c.head_dim))
        k = self.self_attn.k_norm(self.self_attn.k_proj(h).view(A, B, c.num_key_value_heads, c.head_dim))
        v = self.self_attn.v_proj(h).view(A, B, c.num_key_value_heads, c.head_dim)
        q, k = rope_neox(q, pos, c.rope_theta), rope_neox(k, pos, c.rope_theta)
        K = torch.cat([ctx_k, k.reshape(A * B, *k.shape[2:])], 0)           # [N + A*B, kvh, d]
        V = torch.cat([ctx_v, v.reshape(A * B, *v.shape[2:])], 0)
        rep = c.num_attention_heads // c.num_key_value_heads
        Kh = K.repeat_interleave(rep, dim=1).transpose(0, 1)                # [nh, S, d]
        Vh = V.repeat_interleave(rep, dim=1).transpose(0, 1)
        Qh = q.reshape(A * B, c.num_attention_heads, c.head_dim).transpose(0, 1)
        o = F.scaled_dot_product_attention(Qh, Kh, Vh, attn_mask=mask, scale=1.0 / math.sqrt(c.head_dim))
        o = self.self_attn.o_proj(o.transpose(0, 1).reshape(A, B, -1))
        o = self.attention_conv.conv(o, co, 1)
        ffn_inp = o + x
        f = self.post_attention_layernorm(ffn_inp)
        cf = self.mlp_conv.coeffs(f)
        f = self.mlp_conv.conv(f, cf, 0)
        f = self.mlp.down_proj(F.silu(self.mlp.gate_proj(f)) * self.mlp.up_proj(f))
        f = self.mlp_conv.conv(f, cf, 1)
        return f + ffn_inp


class DF2Drafter(nn.Module):
    """Trainable drafter. tok_embd / lm_head are the TARGET's frozen tensors, passed in as buffers."""

    def __init__(self, c: DF2Config, tok_embd: torch.Tensor, lm_head: torch.Tensor):
        super().__init__()
        self.config = c
        self.model = nn.Module()
        self.model.fc = nn.Linear(c.fc_in_dim, c.hidden_size, bias=bool(c.fc_bias))
        self.model.hidden_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.model.layers = nn.ModuleList([DF2Layer(c) for _ in range(c.num_hidden_layers)])
        self.model.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.model.candidate_selector = nn.Module()
        cs = self.model.candidate_selector
        cs.predecessor_codebook = nn.Parameter(torch.zeros(c.vocab_size, c.selector_rank))
        cs.successor_codebook = nn.Parameter(torch.zeros(c.vocab_size, c.selector_rank))
        cs.hidden_projection = nn.Linear(c.hidden_size, c.selector_rank, bias=False)
        self.register_buffer("tok_embd", tok_embd, persistent=False)   # [V, H]  frozen, target's
        self.register_buffer("lm_head", lm_head, persistent=False)     # [V, H]  frozen, target's

    # ---- attention mask & padding helpers --------------------------------------------------------------
    def _resolve_ctx_valid(
        self,
        tokens: torch.Tensor,
        ctx_valid: torch.Tensor | None,
        pad_token_id: int | None,
    ) -> torch.Tensor | None:
        if ctx_valid is not None:
            return ctx_valid.to(device=tokens.device, dtype=torch.bool)
        pad_id = self.config.pad_token_id if pad_token_id is None else pad_token_id
        if pad_id is not None:
            return tokens != int(pad_id)
        return None

    @staticmethod
    def build_mask(
        N: int,
        anchors: torch.Tensor,
        B: int,
        window: int,
        ctx_valid: torch.Tensor | None = None,
        cpos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        A = anchors.numel()
        dev = anchors.device
        if ctx_valid is None and cpos is None:
            n = torch.arange(N, device=dev)
            p = anchors[:, None]                                          # [A, 1]
            ctx_ok = (n[None] < p) & ((window <= 0) | (n[None] >= p - window))   # [A, N]
        else:
            valid = ctx_valid.to(device=dev, dtype=torch.bool) if ctx_valid is not None else torch.ones(N, device=dev, dtype=torch.bool)
            pos = cpos.to(device=dev) if cpos is not None else (valid.long().cumsum(0) - 1).clamp(min=0)
            p_pos = pos[anchors][:, None]                                 # [A, 1]
            a_ok = valid[anchors][:, None]                                # [A, 1]
            ctx_ok = a_ok & valid[None] & (pos[None] < p_pos) & ((window <= 0) | (pos[None] >= p_pos - window))
        ctx_ok = ctx_ok.repeat_interleave(B, 0)                           # [A*B, N]
        blk = torch.arange(A, device=dev).repeat_interleave(B)
        blk_ok = blk[:, None] == blk[None, :]                             # non-causal inside the block (always non-empty)
        return torch.cat([ctx_ok, blk_ok], 1)

    def _forward_encoded(
        self,
        g: torch.Tensor,
        tokens: torch.Tensor,
        anchors: torch.Tensor,
        B: int,
        ctx_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.config
        N = g.shape[0]
        if ctx_valid is not None:
            g = torch.where(ctx_valid[:, None], g, torch.zeros_like(g))
            cpos = (ctx_valid.long().cumsum(0) - 1).clamp(min=0)
            anchor_pos = cpos[anchors]
            mask = self.build_mask(N, anchors, B, c.sliding_window, ctx_valid=ctx_valid, cpos=cpos)
        else:
            cpos = torch.arange(N, device=g.device)
            anchor_pos = anchors
            mask = self.build_mask(N, anchors, B, c.sliding_window)
        blk_tok = torch.full((anchors.numel(), B), c.mask_token_id, dtype=torch.long, device=g.device)
        blk_tok[:, 0] = tokens[anchors].clamp(0, c.vocab_size - 1)
        x = self.tok_embd[blk_tok].to(g.dtype)
        pos = anchor_pos[:, None] + torch.arange(B, device=g.device)[None]
        for layer in self.model.layers:
            ck, cv = layer.ctx_kv(g, cpos)
            x = layer(x, pos, ck, cv, mask)
        return self.model.norm(x)

    def forward(
        self,
        feats: torch.Tensor,
        tokens: torch.Tensor,
        anchors: torch.Tensor,
        B: int,
        ctx_valid: torch.Tensor | None = None,
        pad_token_id: int | None = None,
    ):
        """feats [N, n_taps*E_t] (one record), tokens [N], anchors [A] row indices of id_last.
        Returns block hidden [A, B, H] (post output_norm)."""
        cv = self._resolve_ctx_valid(tokens, ctx_valid, pad_token_id)
        feats_in = torch.where(cv[:, None], feats, torch.zeros_like(feats)) if cv is not None else feats
        g = self.model.hidden_norm(self.model.fc(feats_in))               # encoder: fc -> hidden_norm
        return self._forward_encoded(g, tokens, anchors, B, ctx_valid=cv)

    def forward_from_speczip(
        self,
        codec,
        y_hat: torch.Tensor,
        tokens: torch.Tensor,
        anchors: torch.Tensor,
        B: int,
        esc_indices: torch.Tensor | None = None,
        esc_feats: torch.Tensor | None = None,
        ctx_valid: torch.Tensor | None = None,
        pad_token_id: int | None = None,
    ) -> torch.Tensor:
        """Direct-on-code SpecZip forward (skips full [N, D] hidden-state reconstruction)."""
        cv = self._resolve_ctx_valid(tokens, ctx_valid, pad_token_id)
        fc_out = codec.direct_fc_torch(y_hat, self.model.fc.weight, esc_indices=esc_indices, esc_feats=esc_feats)
        if cv is not None:
            fc_out = torch.where(cv[:, None], fc_out, torch.zeros_like(fc_out))
        g = self.model.hidden_norm(fc_out)
        return self._forward_encoded(g, tokens, anchors, B, ctx_valid=cv)

    def fold_speczip_fc(self, codec) -> torch.Tensor:
        """Fold SpecZip subspace projector P_S = B B^T into self.model.fc.weight in-place (zero serving cost)."""
        w_folded, res_bias = codec.fold_fc_weight(self.model.fc.weight)
        with torch.no_grad():
            self.model.fc.weight.copy_(w_folded)
        return res_bias

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.lm_head.to(h.dtype).T

    @torch.no_grad()
    def greedy_draft(
        self,
        feats: torch.Tensor,
        tokens: torch.Tensor,
        anchors: torch.Tensor,
        B: int,
        ctx_valid: torch.Tensor | None = None,
        pad_token_id: int | None = None,
        use_selector: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Greedy block draft tokens [A, B-1] (unary argmax, candidate-selector chain)."""
        c = self.config
        h = self.forward(feats, tokens, anchors, B, ctx_valid=ctx_valid, pad_token_id=pad_token_id)
        lg = self.logits(h[:, 1:]).float()                                # [A, B-1, V]
        unary_draft = lg.argmax(-1)                                       # [A, B-1]
        if not use_selector:
            return unary_draft, unary_draft.clone()
        cs = self.model.candidate_selector
        hid = cs.hidden_projection(h[:, 1:]).float()                      # [A, B-1, R]
        unary, cand = lg.topk(c.selector_top_k, -1)                       # [A, B-1, K]
        prev = tokens[anchors].clamp(0, c.vocab_size - 1)                 # [A]
        picks = []
        for j in range(B - 1):
            pred = cs.predecessor_codebook[prev].float()                  # [A, R]
            succ = cs.successor_codebook[cand[:, j]].float()              # [A, K, R]
            scores = unary[:, j] + torch.einsum("ar,akr->ak", pred * hid[:, j], succ)
            pick = cand[:, j].gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
            picks.append(pick)
            prev = pick
        return unary_draft, torch.stack(picks, dim=1)

    # ---- losses ---------------------------------------------------------------------------------------
    @staticmethod
    def _dpace_weights(q_proxy: torch.Tensor, valid: torch.Tensor, alpha: float, mode: str) -> torch.Tensor:
        """Detached D-PACE weights matching Lucas-TY/D-PACE @ f36bad6 (specforge/core/dflash.py:234-264).
        q_proxy: [A, B-1] in (0, 1]; valid: [A, B-1] bool. Two-stage masking:
        (1) invalid slots -> 1.0 before cumprod; (2) invalid slots -> 0.0 before reverse cumsum."""
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"dpace_alpha must be in [0, 1], got {alpha}")
        v_f = valid.float()
        smooth = (1.0 - alpha) * q_proxy + alpha
        smooth = torch.where(valid, smooth, torch.ones_like(smooth))
        prefix = torch.cumprod(smooth, dim=-1)
        if mode == "dpace_cum":
            return prefix * v_f
        suffix = torch.flip(torch.cumsum(torch.flip(prefix * v_f, dims=[-1]), dim=-1), dims=[-1])
        if mode == "dpace":
            return suffix * v_f
        if mode == "dpace_cont":
            return (suffix / prefix.clamp_min(torch.finfo(prefix.dtype).tiny)) * v_f
        raise ValueError(f"unknown loss_weighting mode {mode!r}")

    def loss(
        self,
        feats: torch.Tensor | None,
        tokens: torch.Tensor,
        anchors: torch.Tensor,
        B: int,
        gamma: float,
        final: torch.Tensor | None = None,
        objective: str = "ce",
        selector_weight: float = 0.1,
        loss_weighting: str = "fixed",
        dpace_alpha: float = 0.5,
        dpace_norm: str = "valid_tokens",
        selector_weighting: str = "fixed",
        loss_mask: torch.Tensor | None = None,
        ctx_valid: torch.Tensor | None = None,
        pad_token_id: int | None = None,
        speczip_inputs: dict | None = None,
    ):
        """Block-diffusion loss on positions 1..B-1.
        loss_weighting: 'fixed' (exp(-(j-1)/gamma)), 'dpace' (full D-PACE / App. E D-PAKL on kl),
        'dpace_cum' (prefix-only ablation), 'dpace_cont' (continuation-only ablation).
        dpace_norm: 'valid_tokens' (default: exact D-PACE grad proportionality at O(1) scale matched to sel_loss,
        invariant across batch/anchor sizes), 'anchors' (per-anchor sum; SpecForge /bsz equivalent up to constant A),
        'sum_w' (ablation only)."""
        c = self.config
        N = tokens.shape[0]
        cv = self._resolve_ctx_valid(tokens, ctx_valid, pad_token_id)
        if speczip_inputs is not None:
            h = self.forward_from_speczip(
                speczip_inputs["codec"],
                speczip_inputs["y_hat"],
                tokens,
                anchors,
                B,
                esc_indices=speczip_inputs.get("esc_indices"),
                esc_feats=speczip_inputs.get("esc_feats"),
                ctx_valid=cv,
            )
        else:
            assert feats is not None, "feats required when speczip_inputs is None"
            h = self.forward(feats, tokens, anchors, B, ctx_valid=cv)     # [A, B, H]

        j = torch.arange(1, B, device=tokens.device)
        lab_idx = anchors[:, None] + j[None]                              # [A, B-1]
        safe_lab_idx = lab_idx.clamp(max=N - 1)
        valid = lab_idx < N
        if cv is not None:
            valid = valid & cv[anchors][:, None] & cv[safe_lab_idx]
        if loss_mask is not None:
            valid = valid & (loss_mask.to(device=tokens.device)[safe_lab_idx] > 0)
        lab = tokens[safe_lab_idx].clamp(0, c.vocab_size - 1)

        w = torch.exp(-(j - 1).float() / gamma) if gamma > 0 else torch.ones_like(j, dtype=torch.float32)
        W_fixed = (w[None] * valid).float()
        lg = self.logits(h[:, 1:]).float()                                # [A, B-1, V]
        if objective == "ce":
            tok_loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lab.reshape(-1), reduction="none").view_as(W_fixed)
            t_lg = None
        elif objective == "kl":
            assert final is not None, "KL arm needs the dump's final hidden (--final)"
            t_lg = (final[(lab_idx - 1).clamp(min=0, max=N - 1)].to(self.lm_head.dtype) @ self.lm_head.T).float()
            tok_loss = F.kl_div(F.log_softmax(lg, -1), F.log_softmax(t_lg, -1), log_target=True, reduction="none").sum(-1)
        else:
            raise ValueError(objective)

        if loss_weighting == "fixed":
            W = W_fixed
            main = (tok_loss * W).sum() / W.sum().clamp(min=1e-6)
        elif loss_weighting in ("dpace", "dpace_cum", "dpace_cont"):
            with torch.no_grad():
                if objective == "ce":
                    q_proxy = torch.exp(-tok_loss)                        # exact q_psi(z_j*)
                else:                                                     # App. E D-PAKL (opt-in experimental)
                    soft_ce = -(F.softmax(t_lg, -1) * F.log_softmax(lg, -1)).sum(-1)
                    q_proxy = torch.exp(-soft_ce)                         # Jensen lower bound exp(-C_i)
                W = self._dpace_weights(q_proxy, valid, dpace_alpha, loss_weighting)
            if dpace_norm == "valid_tokens":
                denom = valid.float().sum().clamp(min=1.0)
            elif dpace_norm == "anchors":
                denom = valid.any(dim=1).float().sum().clamp(min=1.0)
            elif dpace_norm == "sum_w":
                denom = W.sum().clamp(min=1e-6)
            else:
                raise ValueError(f"unknown dpace_norm {dpace_norm!r}")
            main = (tok_loss * W).sum() / denom
        else:
            raise ValueError(f"unknown loss_weighting {loss_weighting!r}")

        if selector_weighting not in ("fixed", "match"):
            raise ValueError(f"unknown selector_weighting {selector_weighting!r}")

        # selector: teacher-forced predecessor (anchor at j=1, true token after), top-k candidates of slot j
        cs = self.model.candidate_selector
        hid = cs.hidden_projection(h[:, 1:]).float()                      # [A, B-1, R]
        prev_tok = torch.cat([tokens[anchors].clamp(0, c.vocab_size - 1)[:, None], lab[:, :-1]], 1)
        pred = cs.predecessor_codebook[prev_tok].float()                  # [A, B-1, R]
        unary, cand = lg.topk(c.selector_top_k, -1)                       # [A, B-1, K]
        succ = cs.successor_codebook[cand].float()                        # [A, B-1, K, R]
        scores = unary + torch.einsum("abr,abkr->abk", pred * hid, succ)
        hit = cand == lab[..., None]
        sel_ok = hit.any(-1) & valid
        sel_lab = hit.float().argmax(-1)
        sel = F.cross_entropy(scores.reshape(-1, scores.shape[-1]), sel_lab.reshape(-1), reduction="none").view_as(W_fixed)
        W_sel_base = W if selector_weighting == "match" else W_fixed
        Ws = W_sel_base * sel_ok
        sel_loss = (sel * Ws).sum() / Ws.sum().clamp(min=1e-6)

        with torch.no_grad():
            top1 = (lg.argmax(-1) == lab) & valid
            # teacher-forced expected accept length proxy: sum_k prod_{j<=k} 1[top1_j]
            acc_len = torch.cumprod(top1.float(), 1).sum(1).mean()
        return main + selector_weight * sel_loss, {
            "main": main.item(),
            "selector": sel_loss.item(),
            "w_mean": (W.sum() / valid.float().sum().clamp(min=1.0)).item(),
            "top1": (top1.sum() / valid.sum().clamp(min=1)).item(),
            "accept_len_proxy": acc_len.item(),
        }
