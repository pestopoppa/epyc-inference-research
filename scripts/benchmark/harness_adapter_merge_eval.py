#!/usr/bin/env python3
"""HARNESS-ADAPTER-MERGE-EVAL-1 (P11) Offline BF16-Merge, OpenCode A/B & DFlash2 Prep Runner.

Prepares and validates the offline PEFT BF16 merge -> GGUF BF16 -> Q8_0 requantization
pipeline for:
  - ``harness-hub/Qwen3.8-27B-super-adapter`` (:8083, enable_thinking=True, reasoning_effort="medium")
  - ``harness-hub/Qwen3.8-27B-opencode-adapted`` (:8080, enable_thinking=False)

Strictly forbids runtime ``--lora`` serving (which disables ``LLAMA_QKV_CONCAT`` on
16 full-attention layers, ``ffn_up+gate+SwiGLU`` fusion across 64 layers, and Zen 5
CPU ``buft_extra`` repacking) and forbids ``export-lora`` (which forces F16).

Enforces paired OpenCode A/B qualified-task filtering (dropping always-pass /
always-fail pairs) and exact stop-on-futility gates:
  1. ``pass@1 gain < +5.0 pp``
  2. ``DFlash2 acceptance relative drop > 15%``
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_BASE_MODEL_HF = "Qwen/Qwen3.8-27B"
DEFAULT_BASE_Q8_GGUF = Path("/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf")
DEFAULT_DFLASH2_GGUF = Path("/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf")
DEFAULT_CONVERT_SCRIPT = Path("/mnt/raid0/llm/llama.cpp/convert_hf_to_gguf.py")
DEFAULT_QUANTIZE_BIN = Path("/mnt/raid0/llm/llama.cpp/build/bin/llama-quantize")
DEFAULT_WORK_ROOT = Path("/mnt/raid0/llm/models/merged-adapters")

# Conservative disk estimates (bytes)
EST_BASE_BF16_BYTES = 54 * (1024**3)
EST_ADAPTER_BYTES = 2 * (1024**3)
EST_MERGED_BF16_SAFETENSORS_BYTES = 54 * (1024**3)
EST_MERGED_BF16_GGUF_BYTES = 54 * (1024**3)
EST_MERGED_Q8_GGUF_BYTES = 29 * (1024**3)

MIN_PASS1_GAIN_PP = 5.0
MAX_DFLASH2_REL_DROP = 0.15


@dataclass(frozen=True)
class AdapterArmSpec:
    arm_id: str
    adapter_hf_repo: str
    adapter_revision: str | None
    target_port: int
    enable_thinking: bool
    reasoning_effort: str | None
    output_stem: str


ADAPTER_ARMS: dict[str, AdapterArmSpec] = {
    "super_adapter": AdapterArmSpec(
        arm_id="super_adapter",
        adapter_hf_repo="harness-hub/Qwen3.8-27B-super-adapter",
        adapter_revision="a7300a2a023afec7e7a629a377452d08129f7fe2",
        target_port=8083,
        enable_thinking=True,
        reasoning_effort="medium",
        output_stem="Qwen3.8-27B-super-adapter-Q8_0",
    ),
    "opencode_adapted": AdapterArmSpec(
        arm_id="opencode_adapted",
        adapter_hf_repo="harness-hub/Qwen3.8-27B-opencode-adapted",
        adapter_revision=None,
        target_port=8080,
        enable_thinking=False,
        reasoning_effort=None,
        output_stem="Qwen3.8-27B-opencode-adapted-Q8_0",
    ),
}


def validate_no_runtime_lora(argv: Sequence[str]) -> None:
    """Refuse runtime ``--lora`` or ``export-lora`` flags."""
    for token in argv:
        low = str(token).strip().lower()
        if low == "--lora" or low.startswith("--lora=") or low.startswith("--lora-scaled"):
            raise ValueError(
                f"Forbidden runtime LoRA flag {token!r}: runtime --lora disables "
                "LLAMA_QKV_CONCAT, ffn_up+gate+SwiGLU fusion, and Zen 5 CPU repacking. "
                "Use offline BF16 merge -> Q8_0 GGUF instead."
            )
        if "export-lora" in low:
            raise ValueError(
                f"Forbidden tool {token!r}: llama.cpp export-lora forces GGML_TYPE_F16. "
                "Use PEFT BF16 merge_and_unload() + convert_hf_to_gguf.py --outtype bf16 -> Q8_0."
            )


def check_disk_headroom(
    path: Path,
    *,
    sequential_cleanup: bool = True,
) -> dict[str, Any]:
    """Report free disk space vs estimated BF16 merge + Q8_0 conversion headroom."""
    target = path if path.exists() else path.parent
    usage = shutil.disk_usage(target)
    # Peak if merged safetensors deleted before BF16 GGUF? No, convert reads safetensors
    # to write BF16 GGUF (~54+54 = 108 GB + 54 base + 2 adapter = 164 GB), then deletes
    # BF16 safetensors before quantize or deletes BF16 GGUF after Q8_0 (~193 GB peak).
    required_peak = (
        EST_BASE_BF16_BYTES
        + EST_ADAPTER_BYTES
        + EST_MERGED_BF16_SAFETENSORS_BYTES
        + EST_MERGED_BF16_GGUF_BYTES
        + (0 if sequential_cleanup else EST_MERGED_Q8_GGUF_BYTES)
    )
    if not sequential_cleanup:
        required_peak += EST_MERGED_Q8_GGUF_BYTES  # 2nd adapter Q8_0 + extra scratch
    return {
        "path": str(target),
        "free_bytes": usage.free,
        "free_gib": round(usage.free / (1024**3), 2),
        "estimated_peak_bytes": required_peak,
        "estimated_peak_gib": round(required_peak / (1024**3), 2),
        "sufficient_headroom": usage.free >= required_peak,
        "sequential_cleanup": sequential_cleanup,
    }


def probe_local_readiness(
    *,
    base_q8_gguf: Path = DEFAULT_BASE_Q8_GGUF,
    dflash2_gguf: Path = DEFAULT_DFLASH2_GGUF,
    convert_script: Path = DEFAULT_CONVERT_SCRIPT,
    quantize_bin: Path = DEFAULT_QUANTIZE_BIN,
    work_root: Path = DEFAULT_WORK_ROOT,
) -> dict[str, Any]:
    """Inspect local model, binary, Python package, and disk readiness (zero GPU)."""
    pkgs = {
        pkg: (importlib.util.find_spec(pkg) is not None)
        for pkg in ("torch", "transformers", "peft", "safetensors", "gguf")
    }
    bf16_base_candidates = [
        p
        for p in Path("/mnt/raid0/llm/models").glob("*Qwen3.8-27B*")
        if p.is_dir() and "dspine" not in p.name.lower() and "dflash" not in p.name.lower()
    ]
    bf16_has_safetensors = any(
        sum(f.stat().st_size for f in d.glob("*.safetensors")) >= 40 * (1024**3)
        for d in bf16_base_candidates
    )
    disk = check_disk_headroom(work_root.parent if work_root.parent.exists() else Path("/mnt/raid0"))
    return {
        "local_artifacts": {
            "base_q8_gguf": {"path": str(base_q8_gguf), "exists": base_q8_gguf.exists()},
            "dflash2_gguf": {"path": str(dflash2_gguf), "exists": dflash2_gguf.exists()},
            "convert_hf_to_gguf": {"path": str(convert_script), "exists": convert_script.exists()},
            "llama_quantize": {"path": str(quantize_bin), "exists": quantize_bin.exists()},
            "bf16_base_safetensors_local": bf16_has_safetensors,
        },
        "python_packages": pkgs,
        "disk_headroom": disk,
        "ready_for_live_merge": bool(
            bf16_has_safetensors
            and convert_script.exists()
            and quantize_bin.exists()
            and pkgs["torch"]
            and pkgs["transformers"]
            and pkgs["peft"]
            and disk["sufficient_headroom"]
        ),
    }


def build_offline_merge_plan(
    arm: AdapterArmSpec,
    *,
    base_model: str = DEFAULT_BASE_MODEL_HF,
    work_root: Path = DEFAULT_WORK_ROOT,
    convert_script: Path = DEFAULT_CONVERT_SCRIPT,
    quantize_bin: Path = DEFAULT_QUANTIZE_BIN,
) -> dict[str, Any]:
    """Return the exact offline BF16 merge -> BF16 GGUF -> Q8_0 GGUF command plan."""
    arm_dir = work_root / arm.arm_id
    merged_hf_dir = arm_dir / "merged-bf16-hf"
    merged_bf16_gguf = arm_dir / f"{arm.output_stem.removesuffix('-Q8_0')}-BF16.gguf"
    merged_q8_gguf = arm_dir / f"{arm.output_stem}.gguf"

    merge_py = (
        "import torch; "
        "from transformers import AutoModelForImageTextToText, AutoTokenizer; "
        "from peft import PeftModel; "
        f"base = AutoModelForImageTextToText.from_pretrained({base_model!r}, dtype=torch.bfloat16, device_map='cpu'); "
        f"model = PeftModel.from_pretrained(base, {arm.adapter_hf_repo!r}"
        + (f", revision={arm.adapter_revision!r}" if arm.adapter_revision else "")
        + "); "
        "merged = model.merge_and_unload(); "
        f"merged.save_pretrained({str(merged_hf_dir)!r}); "
        f"AutoTokenizer.from_pretrained({base_model!r}).save_pretrained({str(merged_hf_dir)!r})"
    )

    server_argv = [
        "llama-server",
        "-m",
        str(merged_q8_gguf),
        "--port",
        str(arm.target_port),
        "--jinja",
        "-md",
        str(DEFAULT_DFLASH2_GGUF),
    ]
    validate_no_runtime_lora(server_argv)

    return {
        "arm": asdict(arm),
        "steps": [
            {
                "step": "1_peft_bf16_cpu_merge",
                "argv": [sys.executable, "-c", merge_py],
                "output_dir": str(merged_hf_dir),
            },
            {
                "step": "2_convert_hf_to_bf16_gguf",
                "argv": [
                    sys.executable,
                    str(convert_script),
                    str(merged_hf_dir),
                    "--outtype",
                    "bf16",
                    "--outfile",
                    str(merged_bf16_gguf),
                ],
                "output_file": str(merged_bf16_gguf),
            },
            {
                "step": "3_quantize_q8_0",
                "argv": [str(quantize_bin), str(merged_bf16_gguf), str(merged_q8_gguf), "Q8_0"],
                "output_file": str(merged_q8_gguf),
            },
        ],
        "target_server_argv_preview": server_argv,
        "runtime_lora_forbidden": True,
    }


@dataclass(frozen=True)
class QualifiedABSummary:
    total_pairs: int
    always_pass_filtered: int
    always_fail_filtered: int
    qualified_pairs: int
    baseline_only_pass: int
    candidate_only_pass: int
    baseline_pass_rate_all: float
    candidate_pass_rate_all: float
    pass1_gain_pp_all: float
    pass1_gain_pp_qualified: float


def filter_qualified_tasks(
    paired_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], QualifiedABSummary]:
    """Filter out always-pass and always-fail pairs for paired OpenCode A/B."""
    total = len(paired_rows)
    always_pass = 0
    always_fail = 0
    b_only = 0
    c_only = 0
    b_total = 0
    c_total = 0
    qualified: list[dict[str, Any]] = []

    for row in paired_rows:
        b = bool(row.get("baseline_passed"))
        c = bool(row.get("candidate_passed"))
        if b:
            b_total += 1
        if c:
            c_total += 1
        if b and c:
            always_pass += 1
            continue
        if (not b) and (not c):
            always_fail += 1
            continue
        if b and not c:
            b_only += 1
        elif c and not b:
            c_only += 1
        qualified.append(dict(row))

    q_n = len(qualified)
    b_rate = (b_total / total) if total else 0.0
    c_rate = (c_total / total) if total else 0.0
    gain_all = (c_rate - b_rate) * 100.0
    gain_qual = (((c_only - b_only) / q_n) * 100.0) if q_n else 0.0

    return qualified, QualifiedABSummary(
        total_pairs=total,
        always_pass_filtered=always_pass,
        always_fail_filtered=always_fail,
        qualified_pairs=q_n,
        baseline_only_pass=b_only,
        candidate_only_pass=c_only,
        baseline_pass_rate_all=b_rate,
        candidate_pass_rate_all=c_rate,
        pass1_gain_pp_all=gain_all,
        pass1_gain_pp_qualified=gain_qual,
    )


@dataclass(frozen=True)
class FutilityVerdict:
    stop_for_futility: bool
    reasons: tuple[str, ...]
    pass1_gain_pp: float
    dflash2_baseline_acceptance: float
    dflash2_candidate_acceptance: float
    dflash2_relative_drop: float


def evaluate_stop_on_futility(
    *,
    pass1_gain_pp: float,
    dflash2_baseline_acceptance: float,
    dflash2_candidate_acceptance: float,
    min_pass1_gain_pp: float = MIN_PASS1_GAIN_PP,
    max_dflash2_rel_drop: float = MAX_DFLASH2_REL_DROP,
) -> FutilityVerdict:
    """Enforce P11 stop-on-futility: pass@1 gain < +5 pp OR DFlash2 drop > 15%."""
    reasons: list[str] = []
    if pass1_gain_pp < min_pass1_gain_pp:
        reasons.append(
            f"FUTILE_PASS_GAIN_BELOW_{min_pass1_gain_pp:g}PP "
            f"(observed {pass1_gain_pp:+.2f} pp < +{min_pass1_gain_pp:g} pp)"
        )
    if dflash2_baseline_acceptance <= 0.0:
        rel_drop = 0.0 if dflash2_candidate_acceptance >= 0.0 else 1.0
    else:
        rel_drop = (dflash2_baseline_acceptance - dflash2_candidate_acceptance) / dflash2_baseline_acceptance
    if rel_drop > max_dflash2_rel_drop:
        reasons.append(
            f"FUTILE_DFLASH2_ACCEPTANCE_DROP_GT_{max_dflash2_rel_drop * 100:g}PCT "
            f"(relative drop {rel_drop * 100:.2f}% > {max_dflash2_rel_drop * 100:g}%)"
        )
    return FutilityVerdict(
        stop_for_futility=len(reasons) > 0,
        reasons=tuple(reasons),
        pass1_gain_pp=pass1_gain_pp,
        dflash2_baseline_acceptance=dflash2_baseline_acceptance,
        dflash2_candidate_acceptance=dflash2_candidate_acceptance,
        dflash2_relative_drop=rel_drop,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        choices=("all", *ADAPTER_ARMS.keys()),
        default="all",
        help="Which adapter arm plan to emit/validate.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print offline readiness + merge plan only.")
    parser.add_argument(
        "--require-ready",
        action="store_true",
        help="Exit non-zero if local BF16 base weights or PEFT packages are missing.",
    )
    parser.add_argument(
        "--extra-server-arg",
        action="append",
        default=[],
        help="Additional llama-server args to validate against the --lora ban.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    validate_no_runtime_lora(args.extra_server_arg)
    readiness = probe_local_readiness()
    arms = list(ADAPTER_ARMS.values()) if args.arm == "all" else [ADAPTER_ARMS[args.arm]]
    plans = {arm.arm_id: build_offline_merge_plan(arm) for arm in arms}
    payload = {
        "task_id": "HARNESS-ADAPTER-MERGE-EVAL-1",
        "dry_run": bool(args.dry_run or not readiness["ready_for_live_merge"]),
        "readiness": readiness,
        "plans": plans,
        "futility_rules": {
            "min_pass1_gain_pp": MIN_PASS1_GAIN_PP,
            "max_dflash2_relative_drop": MAX_DFLASH2_REL_DROP,
            "qualified_task_filter": "exclude always-pass and always-fail pairs",
            "runtime_lora_forbidden": True,
        },
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.require_ready and not readiness["ready_for_live_merge"]:
        return 2
    if not args.dry_run and not readiness["ready_for_live_merge"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
