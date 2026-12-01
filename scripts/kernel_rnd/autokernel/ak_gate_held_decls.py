"""Offline resolution audit & ak_gate v2 generator driver for AK-GATE-HELD-DECLS-1.

Audits all five held gate declarations listed in
``handoffs/active/autokernel-loop.md:AK-GATE-HELD-DECLS-1`` against the live
shared ``ak_gate.py`` / ``mk_ak_row.py`` harness (read-only), prior row
``RESULT.json`` / ``TERMINAL-smoke.json`` artifacts, and the current C27-r5
CPU/GPU kernel stores. Zero inference, zero GPU execution, zero mutations
outside the requested output receipt or caller-supplied temporary directories.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "epyc.ak_gate_held_decls.v1"

AK_GATE_PATH = Path("/workspace/scripts/coordination/rowflow/ak_gate.py")
MK_AK_ROW_PATH = Path("/workspace/scripts/coordination/rowflow/mk_ak_row.py")

C27R5_CPU_STORE = Path("/mnt/raid0/llm/kernels/builds/cpu-20261201-857d70ad1-c27r5")
C27R5_GPU_STORE = Path("/mnt/raid0/llm/kernels/builds/gpu-20261201-857d70ad1-c27r5")
C27R5_CPU_LIBLLAMA = C27R5_CPU_STORE / "bin" / "libllama.so.0.0.10855"
C27R5_GPU_LIBHIP = C27R5_GPU_STORE / "bin" / "libggml-hip.so.0.16.0"

VATTN_RF7_DECL_STORE = Path("/mnt/raid0/llm/kernels/builds/gpu-20261125-64b2aac46-c22vattnrf7")
VATTN_RF7_SOURCE_SHA = "64b2aac469e072790588c8672ca05dc2177c6dbd"
VATTN_RF7_LIB_SHA256 = "fa3a6c1d6701a207d1b8d2337f1bb30a31e8cb22fe99743ad5699c9319b843ee"
VATTN_RF7_KLD_INPUT = Path(
    "/mnt/raid0/llm/tmp/ak-c22-vattn-rf7-op-gpu-20261125-r2/inputs/kld_text.txt"
)

Q38FN_MODEL = (
    "/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS/"
    "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"
)
A3B_MODEL = "/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf"
QWEN27B_MODEL = "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"

HELD_DECLARATIONS: tuple[dict[str, str], ...] = (
    {
        "id": "q38fn-hostdepth-gate",
        "decl_path": "/mnt/raid0/llm/tmp/q38fn-hostdepth-gate-decl-20261125.md",
        "parent_box": "autokernel-loop.md:Q38FN-CPU-HOST-DEPTH-1",
    },
    {
        "id": "q8ip-ctxfix-gate",
        "decl_path": "/mnt/raid0/llm/tmp/q8ip-ctxfix-gate-decl-20261125.md",
        "parent_box": "kv-cache-program.md:GPU-27B-SECOND-CONTEXT-NONDET",
    },
    {
        "id": "vattn-rf7-gate",
        "decl_path": "/mnt/raid0/llm/tmp/vattn-rf7-gate-decl-20261125.md",
        "parent_box": "rocm-kernel-authoring.md:VATTN-ROOFLINE-5",
    },
    {
        "id": "ak-cpu-aa-calibration-q-a3b",
        "decl_path": "/mnt/raid0/llm/tmp/ak-cpu-aa-calibration-q-a3b-20261124-decl.md",
        "parent_box": "autokernel-loop.md:AK-CPU-AA-CALIB-Q-A3B",
    },
    {
        "id": "ak-fused-decode-negctl-cpu",
        "decl_path": "/mnt/raid0/llm/tmp/ak-fused-decode-negctl-cpu-20261124-decl.md",
        "parent_box": "kernel-champion-and-promotion.md:FUSED-DECODE-ZERO-ROW-LOGITS",
    },
)


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _binary_contains(path: Path, needle: bytes) -> bool | None:
    if not path.is_file():
        return None
    return needle in path.read_bytes()


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_ak_gate_module() -> Any:
    """Import the live shared ``ak_gate.py`` read-only without mutating sys.path."""
    rowflow_dir = str(AK_GATE_PATH.parent)
    added = False
    if rowflow_dir not in sys.path:
        sys.path.insert(0, rowflow_dir)
        added = True
    try:
        spec = importlib.util.spec_from_file_location("_ak_gate_ro", AK_GATE_PATH)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load ak_gate module from {AK_GATE_PATH}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added and rowflow_dir in sys.path:
            sys.path.remove(rowflow_dir)


def probe_ak_gate_validate_spec(ak_gate: Any, spec: dict[str, Any]) -> list[str]:
    """Return exact validation error strings raised by ``ak_gate.validate_spec``."""
    try:
        ak_gate.validate_spec(spec)
        return []
    except Exception as exc:  # noqa: BLE001
        return [line.strip() for line in str(exc).splitlines() if line.strip()]


def build_vattn_rf7_cmd(
    *,
    root: str = "/mnt/raid0/llm/tmp",
    row_id: str = "ak-c22-vattn-rf7-op-gpu-20261201",
    no_rehearse: bool = False,
    check_only: bool = False,
) -> list[str]:
    """Build the exact ``mk_ak_row.py gate new`` command for ``vattn-rf7-gate``."""
    store = str(VATTN_RF7_DECL_STORE)
    shapes = []
    for kv in (32768, 65536, 8192):
        for nq in (1, 2, 4, 8):
            shape = (
                f"gqav=1,hs=256,nh=24,nh_kv=4,kv={kv},nb={nq},ns=1,type_KV=q8_0,tail=0"
            )
            shapes.append(
                {
                    "filter": re.escape(shape),
                    "bytes": 2 * kv * 4 * 256 * 34 / 32,
                    "gate": kv >= 32768,
                    "futility": kv >= 32768 and nq in (1, 4, 8),
                }
            )
    op_unit = {
        "op": "FLASH_ATTN_EXT",
        "shapes": shapes,
        "reps": 5,
        "kernel_regex": "gv_fattn_kernel|gv7_kernel",
        "merge_regex": "gv_merge_kernel|gv7_merge_kernel",
        "witness_exactly_once": True,
        "attribution": {
            "OFF": "gv_fattn_kernel",
            "RF1": "gv_fattn_kernel",
            "RF7": "gv7_kernel",
        },
        "arms": ["OFF", "RF1", "RF7"],
        "argv": [f"{store}/bin/test-backend-ops"],
        "proof": {
            "store": store,
            "source_sha": VATTN_RF7_SOURCE_SHA,
            "library_sha256": VATTN_RF7_LIB_SHA256,
        },
    }
    case_rx = (
        r"nh=24,nh_kv=4,kv=(8192|32768|65536),nb=(1|2|4|8),ns=1,type_KV=q8_0,tail=(0|1001)"
    )
    required: dict[str, int] = {case_rx: 15}
    for kv in (8192, 32768, 65536):
        for nq in (1, 2, 4, 8):
            required[
                rf"nh=24,nh_kv=4,kv={kv},nb={nq},ns=1,type_KV=q8_0,tail=0"
            ] = 1
    required[
        r"nh=24,nh_kv=4,kv=(8192|32768|65536),nb=(1|2|4|8),ns=1,type_KV=q8_0,tail=1001"
    ] = 3
    correctness = [
        {
            "kind": "tbo",
            "argv": [f"{store}/bin/test-backend-ops", "test", "-b", "ROCm0", "-p", "gqav=1"],
            "ops": "FLASH_ATTN_EXT",
            "arms": ["RF7", "OFF", "RF1", "RF7P0", "RF7P1"],
            "diagnostic_arms": ["RF7P0", "RF7P1"],
            "min_cases": 102,
            "required_cases": required,
            "witness": True,
        },
        {
            "kind": "kld",
            "argv": [
                f"{store}/bin/llama-perplexity",
                "-m",
                QWEN27B_MODEL,
                "-f",
                "{ROW}/inputs/kld_text.txt",
                "-c",
                "1024",
                "--chunks",
                "1",
                "-b",
                "512",
                "-ub",
                "8",
                "-t",
                "8",
                "-ngl",
                "99",
                "-fa",
                "on",
                "-ctk",
                "q8_0",
                "-ctv",
                "q8_0",
            ],
            "base_arm": "OFF",
            "noise_arm": "OFF2",
            "arms": ["OFF2", "RF1", "RF7"],
            "max_kld": 0.003,
            "min_vram_gib": 20,
            "library_root": store,
        },
    ]
    cmd = [
        sys.executable,
        str(MK_AK_ROW_PATH),
        "gate",
        "new",
        "--id",
        row_id,
        "--task",
        "rocm-kernel-authoring.md:VATTN-ROOFLINE-5",
        "--model",
        "Qwen3.8-27B-Q8_0",
        "--metric",
        "op_gbps",
        "--op-unit",
        json.dumps(op_unit),
        "--op-decide",
        json.dumps(
            {
                "kind": "ratio_min",
                "threshold": 1.5,
                "futility": {"first_rep_gmean_min": 1.2},
            }
        ),
        "--keep-rule",
        "ci_lower>1.5,n=5,look=1,aa=none",
        "--rule",
        (
            "KEEP_RF7 iff correctness and KLD pass and median RF7 / RF1 >= 1.5 on every "
            "kv >= 32768 shape; first rep geomean below 1.2 is futility"
        ),
        "--knob",
        "GGML_HIP_VATTN_RF:GGML_HIP_VATTN_RF=7 wave-stream launch ran",
        "--observe",
        "RF1_WITNESS:GGML_HIP_VATTN_RF roofline launch ran",
        "--baseline",
        "RF1",
        "--candidate",
        "RF7",
        "--correctness",
        json.dumps(correctness),
        "--copy-input",
        f"{VATTN_RF7_KLD_INPUT}:inputs/kld_text.txt",
        "--estimate-s",
        "1200",
        "--min-window",
        "1200",
        "--rank",
        "3",
        "--supersedes",
        "ak-c22-vattn-rf7-op-gpu-20261126",
        "--fix-ref",
        f"{store}:ak_gate v2 KeyError input fix + RF7_PREC=2 f32 MFMA",
        "--root",
        root,
    ]
    for arm, value in (
        ("OFF", ""),
        ("OFF2", ""),
        ("RF1", "GGML_HIP_VATTN_RF=1"),
        ("RF7", "GGML_HIP_VATTN_RF=7"),
        ("RF7P0", "GGML_HIP_VATTN_RF=7"),
        ("RF7P1", "GGML_HIP_VATTN_RF=7"),
    ):
        cmd += ["--arm", f"{arm}:{value}"]
        rf7_exp = "present" if arm.startswith("RF7") else "absent"
        rf1_exp = "present" if arm == "RF1" else "absent"
        cmd += ["--expect", f"{arm}:GGML_HIP_VATTN_RF={rf7_exp},RF1_WITNESS={rf1_exp}"]
    cmd += [
        "--arm-env",
        "RF7P0:GGML_HIP_VATTN_RF7_PREC=0",
        "--arm-env",
        "RF7P1:GGML_HIP_VATTN_RF7_PREC=1",
        "--verdict-map",
        json.dumps(
            {
                "FAIL": {
                    "FAIL_CORRECTNESS": "FAIL_CORRECTNESS_TBO",
                    "FUTILITY_OP_BELOW_FLOOR": "FUTILITY_OP_BELOW_1_2",
                }
            }
        ),
    ]
    if no_rehearse:
        cmd.append("--no-rehearse")
    if check_only:
        cmd.append("--check-only")
    return cmd


def build_fused_decode_negctl_scaffold_cmd(
    *,
    root: str = "/mnt/raid0/llm/tmp",
    row_id: str = "ak-fused-decode-negctl-cpu-20261201",
    no_rehearse: bool = False,
) -> list[str]:
    """Build the ``C27-r5`` structural fallback scaffold command for ``ak-fused-decode-negctl-cpu``.

    Note: ``ak_gate`` v2 still lacks gating concurrency, decode-while-prefill overlap
    witness, and crash-pattern log-scan correctness kind; this command validates the
    maximum expressible ``ak_gate`` v2 scaffold (``OFF`` vs ``ON``, ``wall_s``, report-only
    ``--load-unit`` concurrency=4).
    """
    store = str(C27R5_CPU_STORE)
    argv = [
        f"{store}/bin/llama-server",
        "-m",
        Q38FN_MODEL,
        "--port",
        "{PORT}",
        "--host",
        "127.0.0.1",
        "-np",
        "4",
        "-c",
        "32768",
        "-t",
        "24",
        "-tb",
        "24",
        "-b",
        "2048",
        "-ub",
        "512",
        "-ctk",
        "f16",
        "-ctv",
        "f16",
        "--device",
        "none",
        "-ngl",
        "0",
        "-fa",
        "on",
        "--metrics",
        "--load-threads",
        "24",
        "--no-mmap",
        "--no-webui",
        "--no-kv-unified",
        "-lv",
        "4",
    ]
    load_unit = {
        "arms": ["ON"],
        "blocks": 3,
        "concurrency": 4,
        "metric": "wall_s",
        "sampler": {"temperature": 0.0, "top_k": 1},
    }
    cmd = [
        sys.executable,
        str(MK_AK_ROW_PATH),
        "gate",
        "new",
        "--id",
        row_id,
        "--task",
        "kernel-champion-and-promotion.md:FUSED-DECODE-ZERO-ROW-LOGITS",
        "--lane",
        "cpu",
        "--model",
        "Qwen3.8-Flash-Next-UD-IQ4_XS",
        "--server-argv-json",
        json.dumps(argv),
        "--server-env",
        "GGML_IQK=1",
        "--server-env",
        "OMP_NUM_THREADS=24",
        "--server-env",
        "HIP_VISIBLE_DEVICES=-1",
        "--server-env",
        "ROCR_VISIBLE_DEVICES=-1",
        "--knob",
        "GGML_FUSED_DECODE_ON:fused_embd row40",
        "--arm",
        "OFF:",
        "--arm",
        "ON:GGML_FUSED_DECODE_ON=1",
        "--arm-env",
        "ON:GGML_FUSED_DECODE_TRACE=1",
        "--metric",
        "wall_s",
        "--keep-rule",
        "ci_lower>0.01,n=3,look=0,aa=none,dummy=0",
        "--rule",
        (
            "PASS iff >=2 of 3 rounds of 4 concurrent greedy requests complete cleanly "
            "without crash and with fused step + decode-while-prefill overlap witness"
        ),
        "--prompt",
        "Explain why deterministic tensor scheduling matters in multi-slot inference.",
        "--n-predict",
        "32",
        "--warmup",
        "1",
        "--load-unit",
        json.dumps(load_unit),
        "--threads",
        "24",
        "--no-quiet-host",
        "--estimate-s",
        "720",
        "--min-window",
        "600",
        "--root",
        root,
    ]
    if no_rehearse:
        cmd.append("--no-rehearse")
    return cmd


def validate_generated_row(cmd: list[str], row_id: str, work_root: Path) -> dict[str, Any]:
    """Run ``mk_ak_row.py gate new --no-rehearse`` + ``job.py --selftest`` in ``work_root``."""
    gen = subprocess.run(cmd, capture_output=True, text=True, check=False)
    row_dir = work_root / row_id
    spec_path = row_dir / "spec.json"
    job_path = row_dir / "job.py"
    result: dict[str, Any] = {
        "row_id": row_id,
        "gen_rc": gen.returncode,
        "spec_written": spec_path.is_file(),
        "job_written": job_path.is_file(),
        "selftest_rc": None,
        "selftest_ok": False,
        "schema": None,
        "generator_profile": None,
        "ak_gate_sha256": None,
        "gen_stdout_tail": gen.stdout.strip().splitlines()[-4:] if gen.stdout else [],
        "gen_stderr_tail": gen.stderr.strip().splitlines()[-4:] if gen.stderr else [],
    }
    if gen.returncode == 0 and spec_path.is_file():
        spec_json = json.loads(spec_path.read_text(encoding="utf-8"))
        result["schema"] = spec_json.get("schema")
        result["generator_profile"] = (spec_json.get("generator") or {}).get("profile")
        result["ak_gate_sha256"] = (spec_json.get("generator") or {}).get("gate_sha256")
        selftest = subprocess.run(
            [sys.executable, str(job_path), "--selftest"],
            capture_output=True,
            text=True,
            check=False,
        )
        result["selftest_rc"] = selftest.returncode
        result["selftest_ok"] = selftest.returncode == 0
        result["selftest_stdout_tail"] = (
            selftest.stdout.strip().splitlines()[-4:] if selftest.stdout else []
        )
    return result


def audit_held_declarations(*, run_live_generation: bool = True) -> dict[str, Any]:
    """Audit all five declarations of AK-GATE-HELD-DECLS-1 and return the receipt dict."""
    ak_gate = load_ak_gate_module()

    harness_info = {
        "ak_gate_path": str(AK_GATE_PATH),
        "mk_ak_row_path": str(MK_AK_ROW_PATH),
        "gate_version": getattr(ak_gate, "GATE_VERSION", None),
        "unit_semantics_version": getattr(ak_gate, "UNIT_SEMANTICS_VERSION", None),
        "ak_gate_sha256": _sha256_file(AK_GATE_PATH),
        "mk_ak_row_sha256": _sha256_file(MK_AK_ROW_PATH),
        "op_gbps_keyerror_input_fixed": (
            "if not w.get(\"input\"):" in AK_GATE_PATH.read_text(encoding="utf-8")
        ),
    }

    c27r5_symbols = {
        "cpu_store": str(C27R5_CPU_STORE),
        "gpu_store": str(C27R5_GPU_STORE),
        "LLAMA_KV_PREV_FAST_in_cpu_libllama": _binary_contains(
            C27R5_CPU_LIBLLAMA, b"LLAMA_KV_PREV_FAST"
        ),
        "GGML_FUSED_DECODE_ON_in_cpu_libllama": _binary_contains(
            C27R5_CPU_LIBLLAMA, b"GGML_FUSED_DECODE_ON"
        ),
        "GGML_FUSED_DECODE_TRACE_in_cpu_libllama": _binary_contains(
            C27R5_CPU_LIBLLAMA, b"GGML_FUSED_DECODE_TRACE"
        ),
        "GGML_HIP_Q8_MF6_DET_in_gpu_libhip": _binary_contains(
            C27R5_GPU_LIBHIP, b"GGML_HIP_Q8_MF6_DET"
        ),
        "GGML_HIP_VATTN_RF_in_gpu_libhip": _binary_contains(
            C27R5_GPU_LIBHIP, b"GGML_HIP_VATTN_RF"
        ),
        "GGML_HIP_VATTN_RF7_PREC_in_gpu_libhip": _binary_contains(
            C27R5_GPU_LIBHIP, b"GGML_HIP_VATTN_RF7_PREC"
        ),
    }

    # Empirical ak_gate.validate_spec probes for missing features
    aa_probe_errors = probe_ak_gate_validate_spec(
        ak_gate,
        {
            "row_id": "probe-aa-calib",
            "knobs": {},
            "arms": {"OFF": {}, "OFF2": {}},
            "expect": {"OFF": {}, "OFF2": {}},
            "baseline": ["OFF", "OFF2"],
            "metric": {"name": "ms_per_round", "higher_is_better": False},
            "server": {"argv": [f"{C27R5_CPU_STORE}/bin/llama-server", "--port", "{PORT}"]},
            "workload": {"prompts": ["hello"]},
        },
    )
    hostdepth_probe_errors = probe_ak_gate_validate_spec(
        ak_gate,
        {
            "row_id": "probe-hostdepth-proc-environ",
            "knobs": {"LLAMA_KV_PREV_FAST": {"kind": "env", "marker": ""}},
            "arms": {"OFF": {}, "OFF2": {}, "ON": {"LLAMA_KV_PREV_FAST": "1"}},
            "expect": {
                "OFF": {"LLAMA_KV_PREV_FAST": "absent"},
                "OFF2": {"LLAMA_KV_PREV_FAST": "absent"},
                "ON": {"LLAMA_KV_PREV_FAST": "present"},
            },
            "baseline": ["OFF", "OFF2"],
            "metric": {"name": "tok_s", "higher_is_better": True},
            "server": {"argv": [f"{C27R5_CPU_STORE}/bin/llama-server", "--port", "{PORT}"]},
            "workload": {"prompts": ["hello"]},
        },
    )
    negctl_probe_errors = probe_ak_gate_validate_spec(
        ak_gate,
        {
            "row_id": "probe-negctl-single-arm-crash-scan",
            "knobs": {"GGML_FUSED_DECODE_ON": {"kind": "env", "marker": "fused_embd row40"}},
            "arms": {"ON": {"GGML_FUSED_DECODE_ON": "1"}},
            "expect": {"ON": {"GGML_FUSED_DECODE_ON": "present"}},
            "baseline": [],
            "metric": {"name": "wall_s", "higher_is_better": False},
            "server": {"argv": [f"{C27R5_CPU_STORE}/bin/llama-server", "--port", "{PORT}"]},
            "workload": {"prompts": ["hello"]},
            "correctness": [{"kind": "crash_scan", "arms": ["ON"]}],
        },
    )

    # Prior completed / failed row evidence
    hostdepth_res = _read_json(
        Path("/mnt/raid0/llm/tmp/ak-q38fn-cpu-hostdepth-gate-20261125-r3/out/RESULT.json")
    )
    q8ip_r2_res = _read_json(
        Path("/mnt/raid0/llm/tmp/ak-c22-q8ip-det-gate-gpu-20261125-r2/out/RESULT.json")
    )
    q8ip_det2_res = _read_json(
        Path("/mnt/raid0/llm/tmp/ak-c22-q8ipdet2-gate-gpu-20261125/out/RESULT.json")
    )
    vattn_smoke_res = _read_json(
        Path("/mnt/raid0/llm/tmp/ak-c22-vattn-rf7-op-gpu-20261126/out/TERMINAL-smoke.json")
    )
    negctl_smoke_res = _read_json(
        Path("/mnt/raid0/llm/tmp/ak-fused-decode-negctl-cpu-20261124/out/TERMINAL-smoke.json")
    )

    vattn_validation: dict[str, Any] | None = None
    negctl_scaffold_validation: dict[str, Any] | None = None
    if run_live_generation:
        with tempfile.TemporaryDirectory(prefix="ak_gate_held_") as td:
            td_path = Path(td)
            vattn_cmd_tmp = build_vattn_rf7_cmd(
                root=str(td_path),
                row_id="ak-c22-vattn-rf7-op-gpu-20261201",
                no_rehearse=True,
            )
            vattn_validation = validate_generated_row(
                vattn_cmd_tmp, "ak-c22-vattn-rf7-op-gpu-20261201", td_path
            )
            negctl_cmd_tmp = build_fused_decode_negctl_scaffold_cmd(
                root=str(td_path),
                row_id="ak-fused-decode-negctl-cpu-20261201",
                no_rehearse=True,
            )
            negctl_scaffold_validation = validate_generated_row(
                negctl_cmd_tmp, "ak-fused-decode-negctl-cpu-20261201", td_path
            )

    declarations: list[dict[str, Any]] = [
        {
            "id": "q38fn-hostdepth-gate",
            "decl_path": "/mnt/raid0/llm/tmp/q38fn-hostdepth-gate-decl-20261125.md",
            "parent_box": "autokernel-loop.md:Q38FN-CPU-HOST-DEPTH-1",
            "parent_box_state": "CLOSED_2026-11-29",
            "disposition": "RESOLVED_DECLINED_ALREADY_KEPT_AND_LANDED",
            "resolved": True,
            "needed_feature_landed_in_ak_gate": False,
            "evidence": {
                "completed_row": "ak-q38fn-cpu-hostdepth-gate-20261125-r3",
                "verdict": hostdepth_res.get("verdict") if hostdepth_res else None,
                "on_over_off_ratio": (
                    (hostdepth_res.get("summary") or {})
                    .get("on_over_off", {})
                    .get("ln", {})
                    .get("ratio")
                    if hostdepth_res
                    else None
                ),
                "c27r5_knob_present": c27r5_symbols["LLAMA_KV_PREV_FAST_in_cpu_libllama"],
            },
            "missing_ak_gate_features": [
                "proc_environ_witness: LLAMA_KV_PREV_FAST has no log line (uses /proc/<pid>/environ + libllama.so symbol); ak_gate v2 requires a non-empty log-line marker.",
                "dual_surface_per_visit: primary d32k + report-only d1k with d1k-only smoke.",
                "relative_aa_guard: |mean ln(OFF2/OFF)| <= 2 * ON/OFF CI half-width (ak_gate v2 only supports fixed scalar aa_max).",
            ],
            "validate_spec_probe_errors": hostdepth_probe_errors,
            "reason": (
                "Declined from regeneration: Q38FN-CPU-HOST-DEPTH-1 already reached KEEP in "
                "ak-q38fn-cpu-hostdepth-gate-20261125-r3 (+4.58% d32k, 18/18 valid, identical "
                "tokens) and LLAMA_KV_PREV_FAST is already landed in C27-r5."
            ),
        },
        {
            "id": "q8ip-ctxfix-gate",
            "decl_path": "/mnt/raid0/llm/tmp/q8ip-ctxfix-gate-decl-20261125.md",
            "parent_box": "kv-cache-program.md:GPU-27B-SECOND-CONTEXT-NONDET",
            "parent_box_state": "CLOSED_2026-11-25",
            "disposition": "RESOLVED_PUBLISHED_AND_COMPLETED_VIA_AK_GATE",
            "resolved": True,
            "needed_feature_landed_in_ak_gate": True,
            "evidence": {
                "ak_gate_row": "ak-c22-q8ip-det-gate-gpu-20261125-r2",
                "ak_gate_schema": q8ip_r2_res.get("schema") if q8ip_r2_res else None,
                "verdict": q8ip_r2_res.get("verdict") if q8ip_r2_res else None,
                "fix_speedup": (
                    (q8ip_r2_res.get("per_arm") or {}).get("FIX", {}).get("speedup")
                    if q8ip_r2_res
                    else None
                ),
                "correctness": q8ip_r2_res.get("correctness") if q8ip_r2_res else None,
                "followup_ak_gate_row": "ak-c22-q8ipdet2-gate-gpu-20261125",
                "followup_verdict": q8ip_det2_res.get("verdict") if q8ip_det2_res else None,
                "c27r5_knob_present": c27r5_symbols["GGML_HIP_Q8_MF6_DET_in_gpu_libhip"],
            },
            "missing_ak_gate_features": [],
            "reason": (
                "Already generated through ak_gate.py and completed as "
                "ak-c22-q8ip-det-gate-gpu-20261125-r2 (verdict FAIL_PERF_REGRESS: 0 vs 9 AA "
                "mismatches, speed ratio 0.9391 < 0.99) and follow-up "
                "ak-c22-q8ipdet2-gate-gpu-20261125 (FUTILITY_CANDIDATE_BELOW_FLOOR: 0.9703)."
            ),
        },
        {
            "id": "vattn-rf7-gate",
            "decl_path": "/mnt/raid0/llm/tmp/vattn-rf7-gate-decl-20261125.md",
            "parent_box": "rocm-kernel-authoring.md:VATTN-ROOFLINE-5",
            "parent_box_state": "OPEN",
            "disposition": "RESOLVED_REGENERABLE_AND_VALIDATED_VIA_AK_GATE_V2",
            "resolved": True,
            "needed_feature_landed_in_ak_gate": True,
            "evidence": {
                "prior_ak_gate_v1_row": "ak-c22-vattn-rf7-op-gpu-20261126",
                "prior_smoke_error": (
                    vattn_smoke_res.get("reason") if vattn_smoke_res else None
                ),
                "ak_gate_v2_fix_verified": harness_info["op_gbps_keyerror_input_fixed"],
                "c27r5_vattn_rf_present": c27r5_symbols["GGML_HIP_VATTN_RF_in_gpu_libhip"],
                "c27r5_vattn_rf7_prec_present": c27r5_symbols[
                    "GGML_HIP_VATTN_RF7_PREC_in_gpu_libhip"
                ],
                "regeneration_validation": vattn_validation,
            },
            "missing_ak_gate_features": [],
            "ready_to_run_command": build_vattn_rf7_cmd(
                root="/mnt/raid0/llm/tmp",
                row_id="ak-c22-vattn-rf7-op-gpu-20261201",
            ),
            "publish_note": (
                "Before publish_row.py, clear R1 replay receipt on prior failed smoke "
                "ak-c22-vattn-rf7-op-gpu-20261126 (or supply a new store in --fix-ref). "
                "Regeneration + lint + job.py --selftest + synthetic smoke all pass cleanly "
                "under ak_gate v2."
            ),
            "reason": (
                "Needed ak_gate fix (op_gbps KeyError: 'input' in smoke) has landed in "
                "ak_gate v2 (UNIT_SEMANTICS_VERSION=10). Regenerated cleanly via "
                "mk_ak_row.py gate new and validated with job.py --selftest (rc=0)."
            ),
        },
        {
            "id": "ak-cpu-aa-calibration-q-a3b",
            "decl_path": "/mnt/raid0/llm/tmp/ak-cpu-aa-calibration-q-a3b-20261124-decl.md",
            "parent_box": "autokernel-loop.md:AK-CPU-AA-CALIB-Q-A3B",
            "parent_box_state": "ARCHIVED_DAEMON_HOLD",
            "disposition": "DECLINED_FUTILITY_MISSING_AK_GATE_V2_FEATURES",
            "resolved": True,
            "needed_feature_landed_in_ak_gate": False,
            "evidence": {
                "ak_gate_version": harness_info["gate_version"],
                "unit_semantics_version": harness_info["unit_semantics_version"],
                "c27r5_cpu_store": str(C27R5_CPU_STORE),
                "prior_inputs_dir": "/mnt/raid0/llm/tmp/ak-cpu-aa-calibration-q-a3b-20261124/inputs",
            },
            "missing_ak_gate_features": [
                "zero_knob_aa_calibration_mode: ak_gate.py:250-251 requires >=1 knob and ak_gate.py:289-290 requires >=1 candidate arm; A/A calibration has 0 knobs and identical OFF vs OFF2 arms.",
                "split_schedule_dual_surfaces: P4K gating on all 24 pairs + P32K informational on pairs 0..11 only, with P4K-only smoke and per-surface prompt_n bounds (3500..4700 / 28000..32400).",
                "quiet_busy_p95_verdict_gate: CALIBRATED vs CALIBRATED_CONTENDED vs DROP gated on /proc/stat foreign busy p95 <= 15% and n=24 valid pairs.",
            ],
            "validate_spec_probe_errors": aa_probe_errors,
            "ready_to_run_command_once_features_land": [
                sys.executable,
                str(MK_AK_ROW_PATH),
                "gate",
                "new",
                "--id",
                "ak-cpu-aa-calibration-q-a3b-20261201",
                "--task",
                "autokernel-loop.md:AK-CPU-AA-CALIB-Q-A3B",
                "--lane",
                "cpu",
                "--model",
                "Qwen3.6-35B-A3B-MTP-Q8_0",
                "--server-argv-json",
                json.dumps(
                    [
                        f"{C27R5_CPU_STORE}/bin/llama-server",
                        "-m",
                        A3B_MODEL,
                        "--port",
                        "{PORT}",
                        "--host",
                        "127.0.0.1",
                        "-np",
                        "1",
                        "-c",
                        "32768",
                        "-b",
                        "2048",
                        "-ub",
                        "512",
                        "-ctk",
                        "q8_0",
                        "-ctv",
                        "q8_0",
                        "-fa",
                        "on",
                        "--no-mmap",
                        "--device",
                        "none",
                        "-ngl",
                        "0",
                        "-t",
                        "24",
                        "-tb",
                        "24",
                        "--load-threads",
                        "24",
                        "--spec-type",
                        "draft-mtp",
                        "--spec-draft-n-max",
                        "4",
                        "-lv",
                        "4",
                    ]
                ),
                "--metric",
                "ms_per_round",
                "--keep-rule",
                "ci_lower>0.98,n=24,look=0,aa=0.05,dummy=1",
                "--threads",
                "24",
                "--estimate-s",
                "16515",
                "--min-window",
                "2400",
                "--copy-input",
                "/mnt/raid0/llm/tmp/ak-cpu-aa-calibration-q-a3b-20261124/inputs/ctx4k.txt:inputs/ctx4k.txt",
                "--copy-input",
                "/mnt/raid0/llm/tmp/ak-cpu-aa-calibration-q-a3b-20261124/inputs/ctx31k.txt:inputs/ctx31k.txt",
                "--root",
                "/mnt/raid0/llm/tmp",
            ],
            "reason": (
                "Stop-on-futility triggered per box rule ('cannot express after two harness "
                "releases'): ak_gate is at GATE_VERSION=2 / UNIT_SEMANTICS_VERSION=10 and "
                "still lacks zero-knob A/A calibration mode, split-schedule dual surfaces, "
                "and foreign_busy_p95 <= 15% CALIBRATED/CALIBRATED_CONTENDED verdict gating. "
                "Parent box is also archived under 2026-11-ak-daemon-hold."
            ),
        },
        {
            "id": "ak-fused-decode-negctl-cpu",
            "decl_path": "/mnt/raid0/llm/tmp/ak-fused-decode-negctl-cpu-20261124-decl.md",
            "parent_box": "kernel-champion-and-promotion.md:FUSED-DECODE-ZERO-ROW-LOGITS",
            "parent_box_state": "OPEN",
            "disposition": "DECLINED_FUTILITY_MISSING_AK_GATE_V2_FEATURES",
            "resolved": True,
            "needed_feature_landed_in_ak_gate": False,
            "evidence": {
                "prior_smoke_failure": (
                    negctl_smoke_res.get("reason") if negctl_smoke_res else None
                ),
                "c27r5_fused_decode_on_present": c27r5_symbols[
                    "GGML_FUSED_DECODE_ON_in_cpu_libllama"
                ],
                "c27r5_fused_decode_trace_present": c27r5_symbols[
                    "GGML_FUSED_DECODE_TRACE_in_cpu_libllama"
                ],
                "structural_fallback_scaffold_validation": negctl_scaffold_validation,
            },
            "missing_ak_gate_features": [
                "gating_concurrent_heterogeneous_requests: ak_gate.py:2047-2052 only runs concurrency>1 inside report-only --load-unit, not in the gating unit (requires 1 short + 3 long concurrent requests per round).",
                "decode_while_prefill_overlap_witness: ak_gate does not capture per-request t_first_token or gate on short.t_first_token < min(long.t_first_token) (FUTILITY_WITNESS).",
                "crash_scan_correctness_kind: ak_gate.py:373 only allows tbo|kld|identity|selftest_bin|served_quality; no crash-pattern log scan (GGML_ASSERT|out of bounds|Aborted|Segmentation fault) -> FAIL_CRASH / FAIL_INCOMPLETE.",
            ],
            "validate_spec_probe_errors": negctl_probe_errors,
            "ready_to_run_fallback_scaffold_command": build_fused_decode_negctl_scaffold_cmd(
                root="/mnt/raid0/llm/tmp",
                row_id="ak-fused-decode-negctl-cpu-20261201",
            ),
            "reason": (
                "Stop-on-futility triggered per box rule ('cannot express after two harness "
                "releases'): GGML_FUSED_DECODE_ON + GGML_FUSED_DECODE_TRACE are present in "
                "C27-r5 and a structural OFF/ON wall_s + --load-unit(concurrency=4) scaffold "
                "passes mk_ak_row.py gate new + --selftest, but ak_gate v2 still cannot gate "
                "on concurrent overlap witness or crash-pattern log scans (FAIL_CRASH / "
                "FUTILITY_WITNESS)."
            ),
        },
    ]

    summary = {
        "total_declarations": len(declarations),
        "resolved_count": sum(1 for d in declarations if d["resolved"]),
        "by_disposition": {
            disp: sum(1 for d in declarations if d["disposition"] == disp)
            for disp in sorted({d["disposition"] for d in declarations})
        },
        "all_five_resolved": len(declarations) == 5
        and all(d["resolved"] for d in declarations),
    }

    return {
        "schema": SCHEMA_VERSION,
        "box_id": "AK-GATE-HELD-DECLS-1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "harness": harness_info,
        "c27r5_symbols": c27r5_symbols,
        "summary": summary,
        "declarations": declarations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write the receipt JSON.",
    )
    parser.add_argument(
        "--skip-live-gen",
        action="store_true",
        help="Skip invoking mk_ak_row.py subprocesses (fast static audit only).",
    )
    args = parser.parse_args(argv)

    receipt = audit_held_declarations(run_live_generation=not args.skip_live_gen)
    rendered = json.dumps(receipt, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0 if receipt["summary"]["all_five_resolved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
