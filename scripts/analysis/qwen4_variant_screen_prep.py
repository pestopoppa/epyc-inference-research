#!/usr/bin/env python3
"""Build and validate an offline Qwen4 variant screening plan, not results."""

import argparse
import json
from pathlib import Path
import sys

METADATA = ["source_revision_and_sha256", "base_revision_and_sha256", "tensor_names_shapes_dtypes", "architecture_and_quantization", "tokenizer_special_tokens_and_chat_template", "conversion_tool_revision_and_arguments", "loader_revision_and_arguments"]
COMMON_GATES = ["conversion", "load", "metadata_parity"]


def build_lean_v3():
    return {"intake": "intake-4197", "formula": "base + 1.15*(Swift-base)", "attention_delta_only": True, "nvfp4_changed": False, "expert_quantization_changed": False, "gates": COMMON_GATES + ["tensor_diff", "kld_parity"], "metadata_checklist": METADATA.copy()}


def build_hyperalignment():
    return {"intake": "intake-4200", "adapter": "LoRA", "scale": 1.0, "comparisons": ["base_vs_adapter_dflash2_interactive", "base_vs_adapter_mtp_batch"], "gates": COMMON_GATES + ["refusal_recheck", "safety_recheck"], "metadata_checklist": METADATA + ["adapter_revision_sha256_and_target_modules"]}


def build_tablefree():
    return {"intake": "intake-4201", "formats": ["Q3_GGUF", "Q4_GGUF"], "reported_triviaqa_closed_book_drop_pp": -22.9, "evaluation_slices": ["closed_book_trivia", "retrieval_grounded"], "gates": COMMON_GATES + ["closed_book_trivia", "retrieval_grounded"], "metadata_checklist": METADATA.copy()}


def build_receipt():
    return {"receipt_id": "MODEL-QWEN4-VARIANT-SCREEN-PREP-1", "status": "offline_plan_only", "training_triggered": False, "inference_executed": False, "production_weights_changed": False, "gate_status": "pending", "variants": {"lean_v3": build_lean_v3(), "hyperalignment": build_hyperalignment(), "tablefree": build_tablefree()}, "graphene_side_quest_carryover": {"status": "separate_pending_study", "study": ["footprint", "ABI", "thermal"], "phone_fit_claimed": False}}


def validate_receipt(receipt):
    """Return errors for missing or inconsistent required plan controls."""
    errors = []
    if not isinstance(receipt, dict):
        return ["receipt must be an object"]
    for key in ("training_triggered", "inference_executed", "production_weights_changed"):
        if receipt.get(key) is not False:
            errors.append(f"{key} must be false")
    if receipt.get("status") != "offline_plan_only" or receipt.get("gate_status") != "pending":
        errors.append("plan must remain offline with gates pending")
    variants = receipt.get("variants")
    if not isinstance(variants, dict):
        variants = {}
    for name, builder in (("lean_v3", build_lean_v3), ("hyperalignment", build_hyperalignment), ("tablefree", build_tablefree)):
        variant = variants.get(name)
        if not isinstance(variant, dict):
            errors.append(f"missing {name}")
            continue
        for key, expected in builder().items():
            actual = variant.get(key)
            if isinstance(expected, list):
                if not isinstance(actual, list) or not all(item in actual for item in expected):
                    errors.append(f"{name}.{key} missing required items")
            elif type(actual) is not type(expected) or actual != expected:
                errors.append(f"{name}.{key} must be {expected!r}")
    carryover = receipt.get("graphene_side_quest_carryover")
    if not isinstance(carryover, dict):
        errors.append("missing graphene_side_quest_carryover")
    else:
        if carryover.get("phone_fit_claimed") is not False:
            errors.append("graphene phone_fit_claimed must be false")
        study = carryover.get("study")
        if not isinstance(study, list) or not all(x in study for x in ("footprint", "ABI", "thermal")):
            errors.append("graphene study requires footprint, ABI, and thermal")
        if carryover.get("status") != "separate_pending_study":
            errors.append("graphene study must remain separate and pending")
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-receipt", type=Path)
    parser.add_argument("--validate", type=Path, help="validate an existing JSON receipt")
    args = parser.parse_args(argv)
    try:
        receipt = json.loads(args.validate.read_text()) if args.validate else build_receipt()
        errors = validate_receipt(receipt)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    payload = json.dumps(receipt, indent=2) + "\n"
    if args.write_receipt:
        args.write_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.write_receipt.write_text(payload)
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
