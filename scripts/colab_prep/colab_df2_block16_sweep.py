# %% [markdown]
# # COLAB-DF2-BLOCK16-SWEEP-1
# Targets Qwen4-35B-A3B DFlash2; retiring Qwen3.8-27B needs --allow-legacy-27b.
# Phase 1 (~1 G4-h feasibility) -> GO/DROP -> Phase 2 (16-32 G4-h, checkpointed). Colab NVIDIA only.

# %%
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path("/content/drive/MyDrive/colab_prep")
sys.path.insert(0, str(HERE))
import colab_common as cc  # noqa: E402

MANIFEST = HERE / "manifests" / "colab_df2_block16_sweep.manifest.json"


# %%
def decide(metrics: dict, gate: dict) -> tuple[str, list[str]]:
    """GO only if every Phase 1 criterion is present and passes; anything missing is DROP."""
    checks = {
        "finite_loss": metrics.get("finite_loss") is True,
        "resume_smoke_pass": metrics.get("resume_smoke_pass") is True,
        "peak_vram": 0 < metrics.get("peak_vram_frac", 9) <= gate["max_peak_vram_frac"],
        "slots_1_7": metrics.get("slots_1_7_acceptance_drop", 9) <= gate["max_slots_1_7_acceptance_drop"],
        "accepted_per_round": metrics.get("accepted_per_round_ratio_b16_over_b8", 0)
        > gate["min_accepted_per_round_ratio"],
        "projected_hours": 0 < metrics.get("projected_full_g4h", 1e9) <= gate["max_projected_full_g4h"],
    }
    failed = [k for k, ok in checks.items() if not ok]
    return ("DROP" if failed else "GO"), failed


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, choices=(1, 2), default=1)
    ap.add_argument("--trainer", help="module:factory adapter")
    ap.add_argument("--drive-root", default="/content/drive/MyDrive/colab_runs/df2-block16")
    ap.add_argument("--data-manifest")
    ap.add_argument("--total-steps", type=int)
    ap.add_argument("--target-id", help="override manifest target")
    ap.add_argument("--allow-legacy-27b", action="store_true")
    return ap.parse_args(argv)


def preflight(args) -> dict:
    """No-throwaway rule: refuse a retiring base model unless explicitly allowed."""
    m = json.loads(MANIFEST.read_text())
    tgt = m["target"]
    model = args.target_id or tgt["model_id"]
    drafter = tgt["legacy"]["drafter"] if "27b" in model.lower() else tgt["drafter"]
    cc.check_target([model, drafter], args.allow_legacy_27b)
    tgt["model_id"], tgt["drafter"] = model, drafter    # what the trainer adapter sees
    return m


def read_decision(root: Path) -> dict:
    path = root / "phase1_decision.json"
    if not path.exists():
        raise cc.GateError("Phase 2 requires a Phase 1 decision receipt")
    receipt = json.loads(path.read_text())
    gate = json.loads(MANIFEST.read_text())["phase1"]["go_gate"]
    if receipt.get("decision") != "GO" or decide(receipt.get("metrics", {}), gate)[0] != "GO":
        raise cc.GateError("Phase 1 did not clear GO; Phase 2 refused")
    return receipt


# %%
def main(argv=None) -> int:
    args = parse_args(argv)
    m = preflight(args)
    root = Path(args.drive_root)
    if args.phase == 2:
        read_decision(root)
    gpu = cc.require_colab()
    if not (args.trainer and args.data_manifest):
        raise cc.GateError("--trainer and --data-manifest are required")
    adapter = cc.load_adapter(args.trainer, manifest=m, phase=args.phase)
    binding = {"phase": args.phase, "data": cc.sha256_file(Path(args.data_manifest)),
               "target": m["target"]["model_id"]}
    if args.phase == 2 and read_decision(root).get("data") != binding["data"]:
        raise cc.GateError("data manifest differs from Phase 1")
    if args.phase == 2 and read_decision(root).get("target") != binding["target"]:
        raise cc.GateError("target differs from Phase 1")
    steps = args.total_steps or (m["phase1"]["steps"] if args.phase == 1 else m["phase2"]["total_steps"])
    budget = m["phase1"]["ceiling_g4h"] if args.phase == 1 else m["phase2"]["ceiling_g4h"]
    store = cc.CheckpointStore(root / f"phase{args.phase}", binding)
    status = cc.run_session(adapter, store, steps, budget, session_age_s=cc.vm_uptime_s())
    print(status, gpu)
    if args.phase == 1:
        metrics = adapter.evaluate()    # BUDGET_STOP still gets a decision; missing metrics mean DROP
        decision, failed = decide(metrics, m["phase1"]["go_gate"])
        receipt = {"decision": decision, "failed": failed, "metrics": metrics, "status": status,
                   "gpu": gpu, "data": binding["data"], "target": binding["target"]}
        cc.write_atomic(root / "phase1_decision.json", json.dumps(receipt, indent=1).encode())
        print(decision, failed)
    elif status == "COMPLETE":
        gguf = Path(adapter.export_gguf(root / "df2-block16-Q8_0.gguf"))
        print(cc.export_contract(gguf, m))
    return 0


# %%
# In Colab: mount Drive, then call main(["--phase", "1", ...]).
if __name__ == "__main__" and "ipykernel" not in sys.modules:
    sys.exit(main())
