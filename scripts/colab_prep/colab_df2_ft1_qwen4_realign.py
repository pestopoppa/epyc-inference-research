# %% [markdown]
# # COLAB-DF2-FT1-REALIGN-PILOT-1 (Qwen4-35B-A3B drafter, target frozen)
# Colab NVIDIA only. Upload `colab_prep/` to `MyDrive/colab_prep`. See README.md for open prerequisites.

# %%
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path("/content/drive/MyDrive/colab_prep")
sys.path.insert(0, str(HERE))
import colab_common as cc  # noqa: E402

MANIFEST = HERE / "manifests" / "colab_df2_ft1_qwen4_realign.manifest.json"


# %%
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafter", choices=("dflash2_attn_mix", "mtp_1207"), default="dflash2_attn_mix")
    ap.add_argument("--arm", choices=("H", "K-seed1", "K-seed2"), default="K-seed1")
    ap.add_argument("--trainer", help="module:factory implementing the adapter in colab_common.run_session")
    ap.add_argument("--drive-root", default="/content/drive/MyDrive/colab_runs/df2-ft1")
    ap.add_argument("--data-manifest", help="JSON of base/tokenizer/drafter/feature/split hashes")
    ap.add_argument("--total-steps", type=int, help="fixed from the 0.5-1h timing pass")
    ap.add_argument("--p1-baseline-receipt", help="required for mtp_1207")
    ap.add_argument("--target-id", help="override manifest target")
    ap.add_argument("--allow-legacy-27b", action="store_true")
    return ap.parse_args(argv)


def preflight(args) -> dict:
    m = json.loads(MANIFEST.read_text())
    drafter = m["drafters"][args.drafter]
    cc.check_target([args.target_id or m["target"]["model_id"], drafter["model_id"]], args.allow_legacy_27b)
    if args.drafter == "mtp_1207" and not args.p1_baseline_receipt:
        raise cc.GateError("mtp_1207 is blocked until the P1 baseline lands (--p1-baseline-receipt)")
    return m


# %%
def main(argv=None) -> int:
    args = parse_args(argv)
    m = preflight(args)
    gpu = cc.require_colab()
    if not (args.trainer and args.data_manifest and args.total_steps):
        raise cc.GateError("--trainer, --data-manifest and --total-steps are required")
    root = Path(args.drive_root) / args.drafter / args.arm
    binding = {"arm": args.arm, "drafter": args.drafter, "data": cc.sha256_file(Path(args.data_manifest))}
    # The 16h ceiling is shared by all arms: subtract what the other arms already spent.
    spent = 0.0
    for other in Path(args.drive_root).glob("*/*"):
        latest = other / "LATEST"
        if other != root and latest.exists():
            ledger = other / latest.read_text().strip() / "ledger.json"
            spent += json.loads(ledger.read_text())["progress"]["gpu_hours"]
    adapter = cc.load_adapter(args.trainer, manifest=m, arm=args.arm, drafter=args.drafter)
    status = cc.run_session(adapter, cc.CheckpointStore(root, binding), args.total_steps,
                            m["budget"]["pilot_ceiling_g4h"] - spent, session_age_s=cc.vm_uptime_s())
    print(status, gpu)
    if status == "COMPLETE":
        gguf = Path(adapter.export_gguf(root / f"df2-ft1-{args.arm}-Q8_0.gguf"))
        print(cc.export_contract(gguf, m))
    return 0


# %%
# In Colab: from google.colab import drive; drive.mount("/content/drive"), then call main([...]).
if __name__ == "__main__" and "ipykernel" not in sys.modules:
    sys.exit(main())
