# %% [markdown]
# # COLAB-DSPRUCE-CORRECTION-HEAD-PILOT-1 (Qwen4-35B-A3B, DSpruce intake-4185)
# Colab NVIDIA only. Capped 5-15 G4-h shortlist-restricted serial correction-head pilot vs current DFlash2.
# Fixed-backbone stage first; the small joint-fit arm runs only after a fixed-backbone lift receipt.

# %%
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path("/content/drive/MyDrive/colab_prep")
sys.path.insert(0, str(HERE))
import colab_common as cc  # noqa: E402

MANIFEST = HERE / "manifests" / "colab_dspruce_correction_head.manifest.json"
BUDGET_MIN_G4H, BUDGET_CEILING_G4H = 5.0, 15.0
INF89_RANGE = (14.0, 34.0)
FORBIDDEN_ADDITIONS = ("ilogs", "spillkv")
SHORTLIST_M, STATE_R = 128, 256


# %%
def validate_budget(g4h: float, additions=()) -> None:
    """Hard guard: 5-15 G4-h, no ilogs/SpillKV additions."""
    if not BUDGET_MIN_G4H <= g4h <= BUDGET_CEILING_G4H:
        raise cc.GateError(f"G4-h {g4h} outside {BUDGET_MIN_G4H}-{BUDGET_CEILING_G4H} cap")
    bad = [a for a in additions if any(f in str(a).lower() for f in FORBIDDEN_ADDITIONS)]
    if bad:
        raise cc.GateError(f"ilogs/SpillKV additions rejected: {bad}")


def check_manifest_budget(m: dict) -> None:
    b = m["budget"]
    validate_budget(b["ceiling_g4_h"], m.get("additions", ()))
    lo, hi = b["inf89_committed_ceiling_g4_h"]
    if (lo, hi) != list(INF89_RANGE) and (lo, hi) != INF89_RANGE:
        raise cc.GateError("INF-89 committed ceiling must stay [14, 34]")
    if b["ilogs_g4_h"] != 0 or b["spillkv_g4_h"] != 0:
        raise cc.GateError("ilogs/SpillKV must book 0 G4-h")


# %%
def _lse(xs):
    mx = max(xs)
    return mx + math.log(sum(math.exp(x - mx) for x in xs))


def update_state(state, tok_vec, gate):
    """Recurrent r-dim branch state: s' = g*s + (1-g)*e(token). Full-prefix, not predecessor-only."""
    return [gate * s + (1 - gate) * e for s, e in zip(state, tok_vec)]


def corrected_shortlist(base, table, state):
    """Shortlist logits + table_row . state; zero state (zero correction) recovers base exactly."""
    return [b + sum(t * s for t, s in zip(row, state)) for b, row in zip(base, table)]


def tail_normalize(corrected, tail_lse, tail_max):
    """Exact log-Z and full-vocab greedy argmax from precomputed off-shortlist tail LSE/max."""
    log_z = _lse([_lse(corrected), tail_lse])
    sl_max = max(corrected)
    return {"log_z": log_z, "tail_mass": math.exp(tail_lse - log_z),
            "argmax_in_shortlist": sl_max >= tail_max, "max_logit": max(sl_max, tail_max)}


def stage_plan(stage: str, fixed_backbone_lift: float | None) -> str:
    if stage == "fixed_backbone":
        return "run"
    if stage == "joint_fit":
        if fixed_backbone_lift is None or fixed_backbone_lift <= 0:
            raise cc.GateError("joint-fit arm gated on positive fixed-backbone lift")
        return "run"
    raise cc.GateError(f"unknown stage {stage}")


# %%
LEDGER_FIELDS = ("step", "epoch", "best_val_kl", "gpu_hours", "stage", "fixed_backbone_lift")


def ledger_ok(ledger: dict) -> bool:
    return (set(LEDGER_FIELDS) <= set(ledger) and ledger["gpu_hours"] <= BUDGET_CEILING_G4H
            and ledger["stage"] in ("fixed_backbone", "joint_fit"))


def go_drop(r: dict, inc: dict, aa_noise: float = 0.0) -> str:
    """Local MI210 held-out verdict. DROP on any parity failure; GO needs acceptance + >=5% tok/s past A/A noise."""
    if not (r.get("export_load_parity") and r.get("row_parity") and r.get("zero_correction_recovery")):
        return "DROP"
    if r["mean_accept_len"] <= inc["mean_accept_len"] or r["accept_rate"] < inc["accept_rate"]:
        return "DROP"
    gain = r["tok_s"] / inc["tok_s"] - 1.0
    return "GO" if gain >= max(0.05, aa_noise) else "DROP"


# %%
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("fixed_backbone", "joint_fit"), default="fixed_backbone")
    ap.add_argument("--fixed-backbone-lift", type=float, help="held-out lift receipt value gating joint_fit")
    ap.add_argument("--trainer", help="module:factory implementing the adapter in colab_common.run_session")
    ap.add_argument("--drive-root", default="/content/drive/MyDrive/colab_runs/dspruce")
    ap.add_argument("--data-manifest")
    ap.add_argument("--total-steps", type=int)
    ap.add_argument("--g4h", type=float, default=BUDGET_CEILING_G4H)
    ap.add_argument("--add", action="append", default=[], help="extra components (ilogs/SpillKV rejected)")
    ap.add_argument("--target-id")
    ap.add_argument("--allow-legacy-27b", action="store_true")
    return ap.parse_args(argv)


def preflight(args) -> dict:
    m = json.loads(MANIFEST.read_text())
    validate_budget(args.g4h, args.add)
    check_manifest_budget(m)
    cc.check_target([args.target_id or m["target"]["model_id"], m["drafters"]["dflash2"]["model_id"]],
                    args.allow_legacy_27b)
    stage_plan(args.stage, args.fixed_backbone_lift)
    return m


# %%
def main(argv=None) -> int:
    args = parse_args(argv)
    m = preflight(args)
    gpu = cc.require_colab()
    if not (args.trainer and args.data_manifest and args.total_steps):
        raise cc.GateError("--trainer, --data-manifest and --total-steps are required")
    root = Path(args.drive_root) / args.stage
    binding = {"stage": args.stage, "data": cc.sha256_file(Path(args.data_manifest))}
    adapter = cc.load_adapter(args.trainer, manifest=m, stage=args.stage)
    status = cc.run_session(adapter, cc.CheckpointStore(root, binding), args.total_steps,
                            min(args.g4h, m["budget"]["ceiling_g4_h"]), session_age_s=cc.vm_uptime_s())
    print(status, gpu)
    if status == "COMPLETE":
        gguf = Path(adapter.export_gguf(root / f"dspruce-{args.stage}-Q8_0.gguf"))
        print(cc.export_contract(gguf, m))
    return 0


# %%
# In Colab: from google.colab import drive; drive.mount("/content/drive"), then call main([...]).
if __name__ == "__main__" and "ipykernel" not in sys.modules:
    sys.exit(main())
