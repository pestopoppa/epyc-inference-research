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
DEFAULT_TRAINER = "df2_colab_trainer:make_block16_trainer"   # shipped adapter (scripts/colab_prep/df2_colab_trainer.py)


# %% DFusion/SlotMix arm + SpeCo hygiene (COLAB-DF2-DFUSION-AND-SPECO-HYGIENE-1)
DFUSION_CAP_G4H = 1.0                      # the single extra G4-h; vanilla Phase-1 ceiling is unchanged
SPEND_G4H = {"vanilla_phase1": 1.0, "dfusion_slotmix": DFUSION_CAP_G4H, "healing_kv_maps": 0.0,
             "qwen4_rl": 0.0, "speco_prefetch_telemetry": 0.0}
ZERO_SPEND_REASON = {"healing_kv_maps": "COLAB-HEALING-KV-MAPS-PILOT-1 declined (kept behind PHOTON-KV-COMPRESSOR-27B-1)",
                     "qwen4_rl": "Qwen4 own-harness RL blocked by -8.00 pp NO_GO"}
DFUSION_PRECHECKS = ("export_ok", "load_ok", "identity_parity_ok")   # all required before any spend
SPECO_PREFETCH = {"max_queue_depth": 4, "prefetch_batches": 2, "pin_in_background": True,
                  "queue_carries": "metadata_and_feature_refs", "cpu_align_pack": True}
SPECO_TELEMETRY_FIELDS = ("accepted_tokens", "verify_rounds", "drafter_version")


def arm_budget(arm: str, requested_g4h: float | None = None) -> float:
    """Approved G4-h for an arm; Healing/RL are hard zero, DFusion is capped at +1."""
    if arm in ZERO_SPEND_REASON:
        raise cc.GateError(f"{arm}: 0 G4-h - {ZERO_SPEND_REASON[arm]}")
    if arm not in SPEND_G4H:
        raise cc.GateError(f"unknown arm {arm!r}")
    cap = SPEND_G4H[arm]
    if requested_g4h is not None and requested_g4h > cap:
        raise cc.GateError(f"{arm}: requested {requested_g4h} G4-h exceeds cap {cap}")
    return cap if requested_g4h is None else requested_g4h


def dfusion_gate(checks: dict) -> None:
    """Refuse spend unless export, load and identity-init parity checks all passed."""
    missing = [k for k in DFUSION_PRECHECKS if checks.get(k) is not True]
    if missing:
        raise cc.GateError(f"DFusion arm refused before spend; failed/missing: {missing}")


def speco_telemetry(accepted_tokens, verify_rounds, drafter_version) -> dict:
    """Separate raw counters (no accepted/drafted substitution); a = 1 + A/R only when R > 0."""
    ok = isinstance(verify_rounds, int) and verify_rounds > 0 and isinstance(accepted_tokens, int) \
        and accepted_tokens >= 0
    return {"accepted_tokens": accepted_tokens, "verify_rounds": verify_rounds,
            "drafter_version": drafter_version,
            "tokens_per_round": (1 + accepted_tokens / verify_rounds) if ok else None}


def verl_speco_export_diff(verl: dict, ours: dict) -> dict:
    """Field-wise diff of two export descriptors (offline fixture; no verl import)."""
    keys = sorted(set(verl) | set(ours))
    diff = {k: {"verl_speco": verl.get(k), "ours": ours.get(k)} for k in keys if verl.get(k) != ours.get(k)}
    return {"identical": not diff, "diff": diff, "n_fields": len(keys)}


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
    ap.add_argument("--trainer", default=DEFAULT_TRAINER, help="module:factory adapter")
    ap.add_argument("--drive-root", default="/content/drive/MyDrive/colab_runs/df2-block16")
    ap.add_argument("--data-manifest", help="df2-data-manifest-v1 JSON (default: <drive-root>/data after capture)")
    ap.add_argument("--total-steps", type=int)
    ap.add_argument("--target-id", help="override manifest target")
    ap.add_argument("--allow-legacy-27b", action="store_true")
    ap.add_argument("--profile-name", help="model_profile.yaml entry (default: resolved from the target)")
    ap.add_argument("--init-dir", help="warm start: HF dir, DFlash2 GGUF or Hub id (default: manifest drafter)")
    ap.add_argument("--capture-prompts", help="JSONL prompts; captures df2-feat-v1 shards from the target first")
    ap.add_argument("--target-model", help="capture model: HF id/dir or module:factory (default: manifest target)")
    ap.add_argument("--max-new-tokens", type=int, default=256, help="greedy completion length per captured prompt")
    ap.add_argument("--resume-smoke-steps", type=int, default=0,
                    help="in-run resume smoke length; 0 = manifest default (20, interrupt at 10), <0 = off (DROP)")
    ap.add_argument("--arm", default="vanilla", choices=("vanilla", "dfusion_slotmix", "healing_kv_maps", "qwen4_rl"))
    ap.add_argument("--dfusion-checks", help="JSON {export_ok, load_ok, identity_parity_ok}; required for dfusion_slotmix")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--trainer-kwargs", default="{}", help="JSON kwargs forwarded to the trainer factory")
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


def resolve_data(args, m: dict, root: Path) -> tuple[str, dict]:
    """--data-manifest, else a previous capture under <root>/data, else capture now from --capture-prompts."""
    kwargs = json.loads(args.trainer_kwargs)
    if args.data_manifest:
        return args.data_manifest, kwargs
    prior = root / "data" / "data_manifest.json"
    if prior.exists() and not args.capture_prompts:
        return str(prior), kwargs
    if not args.capture_prompts:
        raise cc.GateError("--data-manifest or --capture-prompts is required")
    if args.phase == 2:
        raise cc.GateError("Phase 2 reuses the Phase 1 data; do not recapture")
    import df2_colab_trainer as dct
    profile = args.profile_name or m["target"].get("profile") or dct.profile_name_for(m["target"]["model_id"])
    got = dct.capture_from_prompts(args.target_model or m["target"]["model_id"], args.capture_prompts,
                                   root / "data", profile, device=args.device, max_new_tokens=args.max_new_tokens,
                                   profile_overrides=kwargs.get("profile_overrides"))
    if args.trainer == DEFAULT_TRAINER and "frozen" not in kwargs:
        kwargs["frozen"] = got["model"]          # reuse the loaded target's embedding / lm_head
    return got["data_manifest"], kwargs


# %%
def main(argv=None) -> int:
    args = parse_args(argv)
    if args.arm == "dfusion_slotmix":
        if args.phase != 1:
            raise cc.GateError("DFusion arm is Phase-1 feasibility only (+1 G4-h cap)")
        arm_budget(args.arm)
        dfusion_gate(json.loads(Path(args.dfusion_checks).read_text()) if args.dfusion_checks else {})
    elif args.arm != "vanilla":
        arm_budget(args.arm)    # raises: 0 G4-h
    m = preflight(args)
    root = Path(args.drive_root)
    if args.phase == 2:
        read_decision(root)
    gpu = cc.require_colab()
    data_manifest, kwargs = resolve_data(args, m, root)
    steps = args.total_steps or (m["phase1"]["steps"] if args.phase == 1 else m["phase2"]["total_steps"])
    if args.trainer == DEFAULT_TRAINER:
        smoke = args.resume_smoke_steps or int(m["checkpoint"].get("smoke_steps", 20))
        if args.target_model:
            kwargs.setdefault("frozen", args.target_model)   # same target embeddings in both phases
        kwargs = {"profile_name": args.profile_name, "init_dir": args.init_dir, "data_manifest": data_manifest,
                  "device": args.device, "total_steps": steps, "drive_root": str(root),
                  "resume_smoke_steps": max(smoke, 0)} | kwargs
    adapter = cc.load_adapter(args.trainer, manifest=m, phase=args.phase, **kwargs)
    kwargs.clear()                              # drop the capture-time target model before training
    __import__("gc").collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    binding = {"phase": args.phase, "data": cc.sha256_file(Path(data_manifest)),
               "target": m["target"]["model_id"]}
    if args.phase == 2 and read_decision(root).get("data") != binding["data"]:
        raise cc.GateError("data manifest differs from Phase 1")
    if args.phase == 2 and read_decision(root).get("target") != binding["target"]:
        raise cc.GateError("target differs from Phase 1")
    budget = m["phase1"]["ceiling_g4h"] if args.phase == 1 else m["phase2"]["ceiling_g4h"]
    if args.arm == "dfusion_slotmix":
        budget = arm_budget(args.arm)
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
# In Colab: mount Drive, then main(["--phase", "1", "--capture-prompts", "prompts.jsonl"]); after GO,
# main(["--phase", "2"]) reuses <drive-root>/data and exports df2-block16-Q8_0.gguf.
if __name__ == "__main__" and "ipykernel" not in sys.modules:
    sys.exit(main())
