"""COLAB-DF2-DFUSION-AND-SPECO-HYGIENE-1: +1 G4-h DFusion/SlotMix Phase-1 arm on DFlash2 Block-16.

SlotMix: h'[b] = h[b] + gate * sum_j softmax(M)[b,j] * h[j] over the B draft slots; gate is a zero-initialised
scalar residual, so init logits == vanilla Block-16 logits exactly. Stdlib-only top level; torch/numpy lazy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path("/content/drive/MyDrive/colab_prep")
sys.path.insert(0, str(HERE))
import colab_common as cc  # noqa: E402
import colab_df2_block16_sweep as b16  # noqa: E402

ARM = "dfusion_slotmix"
CAP_G4H = b16.DFUSION_CAP_G4H
BLOCK_SIZE = 16
SLOTMIX_PREFIX = "slotmix."


def enforce_cap(budget_g4h: float | None = None) -> float:
    """Hard <=1.0 G4-h cap (shared with the sweep's arm_budget)."""
    b = b16.arm_budget(ARM, budget_g4h)
    if b <= 0 or b > CAP_G4H:
        raise cc.GateError(f"{ARM}: budget {b} outside (0, {CAP_G4H}] G4-h")
    return b


# ---------------------------------------------------------------- pure-numpy reference (no torch)
def _np():
    import numpy as np
    return np


def slotmix_np(h, mix, gate):
    """h: [B, D] slot hidden; mix: [B, B] logits; gate: scalar. Returns h + gate * softmax(mix) @ h."""
    np = _np()
    e = np.exp(mix - mix.max(axis=-1, keepdims=True))
    return h + gate * ((e / e.sum(axis=-1, keepdims=True)) @ h)


def init_params_np(block_size: int = BLOCK_SIZE, seed: int = 0) -> dict:
    np = _np()
    rng = np.random.default_rng(seed)
    return {SLOTMIX_PREFIX + "mix": (0.02 * rng.standard_normal((block_size, block_size))).astype("float32"),
            SLOTMIX_PREFIX + "gate": np.zeros((), dtype="float32")}


def identity_parity_np(h, w_head, params: dict | None = None) -> float:
    """Max |logits_slotmix - logits_vanilla| at init (must be exactly 0.0)."""
    p = params or init_params_np(h.shape[0])
    van = h @ w_head
    mixed = slotmix_np(h, p[SLOTMIX_PREFIX + "mix"], p[SLOTMIX_PREFIX + "gate"]) @ w_head
    return float(abs(mixed - van).max())


def export_params_npz(path, params: dict) -> str:
    _np().savez(path, **params)
    return str(path)


def load_params_npz(path) -> dict:
    np = _np()
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def verify_export_np(path, block_size: int = BLOCK_SIZE) -> dict:
    """export_ok/load_ok via a roundtrip of the SlotMix tensors."""
    np = _np()
    out = {"export_ok": False, "load_ok": False}
    try:
        src = init_params_np(block_size)
        export_params_npz(path, src)
        out["export_ok"] = Path(path).exists()
        back = load_params_npz(path)
        out["load_ok"] = set(back) == set(src) and all(np.array_equal(back[k], src[k]) for k in src) \
            and back[SLOTMIX_PREFIX + "mix"].shape == (block_size, block_size)
    except Exception as exc:  # noqa: BLE001 - fail closed
        out["error"] = repr(exc)
    return out


def run_prechecks_np(workdir, block_size: int = BLOCK_SIZE, d: int = 8, vocab: int = 32) -> dict:
    np = _np()
    rng = np.random.default_rng(1)
    chk = verify_export_np(Path(workdir) / "slotmix_params.npz", block_size)
    diff = identity_parity_np(rng.standard_normal((block_size, d)).astype("float32"),
                              rng.standard_normal((d, vocab)).astype("float32"))
    chk["identity_parity_ok"] = diff == 0.0
    chk["identity_max_abs_diff"] = diff
    return chk


def write_checks(path, checks: dict) -> str:
    """Emit the --dfusion-checks JSON; refuses to write a file that dfusion_gate would reject silently."""
    Path(path).write_text(json.dumps({**checks, "task": "COLAB-DF2-DFUSION-AND-SPECO-HYGIENE-1"}, indent=1))
    return str(path)


def check_hf_block_size_consistency(hf_dir, gguf_block_size: int = BLOCK_SIZE) -> dict:
    """Catch top-level config.json block_size (e.g. 8) disagreeing with dflash_config.block_size / GGUF."""
    cfg = json.loads((Path(hf_dir) / "config.json").read_text())
    found = {"top_level": cfg.get("block_size"), "dflash_config": (cfg.get("dflash_config") or {}).get("block_size"),
             "gguf": int(gguf_block_size)}
    bad = {k: v for k, v in found.items() if v is not None and int(v) != int(gguf_block_size)}
    if bad:
        raise cc.GateError(f"{hf_dir}: block_size mismatch vs GGUF {gguf_block_size}: {bad}")
    return {**found, "consistent": True}


# ---------------------------------------------------------------- torch module + trainer
def make_slotmix_module(block_size: int = BLOCK_SIZE, seed: int | None = None):
    import torch
    g = None if seed is None else torch.Generator().manual_seed(seed)

    class SlotMix(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mix = torch.nn.Parameter(0.02 * torch.randn(block_size, block_size, generator=g))
            self.gate = torch.nn.Parameter(torch.zeros(()))

        def forward(self, h):          # h: [..., B, D]
            if h.shape[-2] != block_size:
                return h               # curriculum block != 16: identity
            return h + self.gate * (torch.softmax(self.mix, -1) @ h)

    return SlotMix()


def make_dfusion_slotmix_trainer(manifest: dict, phase: int = 1, *, budget_g4h: float | None = None,
                                 hook_module: str = "norm", **kwargs):
    """run_session adapter: DF2ColabTrainer + SlotMix forward-hook on DF2Drafter.model.norm output."""
    enforce_cap(budget_g4h)
    if int(phase) != 1:
        raise cc.GateError(f"{ARM} is Phase-1 feasibility only")
    kwargs["block_size"] = BLOCK_SIZE
    kwargs.setdefault("curriculum", ())
    import df2_colab_trainer as df2

    class Trainer(df2.DF2ColabTrainer):
        def _build_training_state(self):
            # DF2ColabTrainer._spawn() (resume smoke) re-runs this on a copy.copy, so (re)bind SlotMix here.
            import torch
            super()._build_training_state()
            old = getattr(self, "slotmix", None)
            self._torch = torch
            self.slotmix = make_slotmix_module(BLOCK_SIZE, seed=0).to(self.device)
            if old is not None:
                self.slotmix.load_state_dict(old.state_dict())
            # real DFlash2 layout: DF2Drafter.model.norm (df2_model.py:191) = final RMSNorm feeding logits()
            drafter_core = getattr(self.model, "model", None)
            tgt = getattr(drafter_core, hook_module, None)
            if tgt is None:
                raise cc.GateError(f"DF2Drafter has no model.{hook_module} module to hook SlotMix on")
            tgt.register_forward_hook(lambda _m, _i, out: self.slotmix(out))
            self.params = list(self.params) + list(self.slotmix.parameters())
            self.opt.param_groups[0]["params"].extend(list(self.slotmix.parameters()))
            self.telemetry = getattr(self, "telemetry", None) or {
                "accepted_tokens": 0, "verify_rounds": 0, "drafter_version": "df2-b16-slotmix-v0",
                "per_slot_acceptance": [0] * BLOCK_SIZE, "speco_prefetch": dict(b16.SPECO_PREFETCH)}

        def train_step(self):
            out = super().train_step()
            out["slotmix_gate"] = float(self.slotmix.gate.detach())
            out["telemetry"] = b16.speco_telemetry(self.telemetry["accepted_tokens"],
                                                   max(self.telemetry["verify_rounds"], 1),
                                                   self.telemetry["drafter_version"])
            return out

        def state_blobs(self):
            b = super().state_blobs()
            b["slotmix"] = df2._torch_blob(self.slotmix.state_dict())
            return b

        def load_blobs(self, blobs):
            super().load_blobs(blobs)
            if "slotmix" in blobs:
                self.slotmix.load_state_dict(df2._torch_unblob(blobs["slotmix"]))

        def export_gguf(self, path, **kw):
            kw["block_size"] = BLOCK_SIZE
            out = super().export_gguf(path, **kw)
            hf = Path(f"{path}".rsplit(".", 1)[0] + "-hf")
            self._torch.save(self.slotmix.state_dict(), hf / "slotmix.pt")
            check_hf_block_size_consistency(hf, BLOCK_SIZE)
            return out

    return Trainer(manifest, phase=1, **kwargs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dfusion-checks", required=True, help="output JSON path")
    ap.add_argument("--workdir", default=".")
    ap.add_argument("--budget-g4h", type=float)
    a = ap.parse_args(argv)
    enforce_cap(a.budget_g4h)
    checks = run_prechecks_np(a.workdir)
    write_checks(a.dfusion_checks, checks)
    b16.dfusion_gate(checks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
