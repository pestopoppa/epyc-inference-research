"""Unit tests for executable serving-profile loader & fail-closed contracts."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_UTILS = REPO_ROOT / "scripts/utils"
if str(SCRIPTS_UTILS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_UTILS))

import serving_profile as sp  # noqa: E402


EXPECTED_8_IDS = [
    "c27r5-27b-df2-mi210-vram",
    "c27r5-35b-a3b-mi210-vram",
    "c27r5-ink2-dspark-mi210-vram",
    "c27r5-35b-a3b-cpu-24t-optimal",
    "c27r5-vl-30b-a3b-cpu-48t-optimal",
    "c27r5-q38fn-125b-cpu-48t-optimal",
    "c27r5-q38fn-125b-hybrid-mi210",
    "c27r5-ds41f-460b-cpu-and-hybrid",
]


def test_catalog_contains_all_8_profiles_and_zero_27b_cpu() -> None:
    catalog = sp.load_catalog()
    ids = [c["config_id"] for c in catalog["configs"]]
    assert ids == EXPECTED_8_IDS
    assert len(sp.list_profiles()) == 8
    assert len(sp.list_profiles("MI210_100PCT_VRAM")) == 3

    cpu_27b = [
        c["config_id"]
        for c in catalog["configs"]
        if "27B" in c["model"].upper() and sp._is_cpu_surface(c["surface"])
    ]
    assert cpu_27b == []


@pytest.mark.parametrize("profile_id", EXPECTED_8_IDS)
def test_build_launch_spec_all_8_profiles(profile_id: str) -> None:
    spec = sp.build_launch_spec(profile_id, np=1)
    assert spec.profile_id == profile_id
    assert spec.source == "catalog"
    assert spec.argv
    assert f"{spec.bin_dir}/llama-server" in spec.argv
    assert spec.bin_dir in spec.env["LD_LIBRARY_PATH"].split(":")
    assert spec.min_tps_floor > 0.0
    if sp._is_gpu_or_hybrid_surface(spec.surface):
        assert spec.env.get("GGML_HIP_GRAPHS") == "1"


def test_c27r5_35b_a3b_mi210_vram_contract_and_metrics() -> None:
    catalog = sp.load_catalog()
    entry = next(c for c in catalog["configs"] if c["config_id"] == "c27r5-35b-a3b-mi210-vram")
    vm = entry["verified_metrics"]
    assert round(vm["head2head_np1_mtp_D3_p00_sum_slot_tps"], 2) == 157.75
    assert round(vm["head2head_np4_mtp_D3_p00_sum_slot_tps"], 2) == 295.52
    assert round(vm["head2head_np8_mtp_D3_p00_sum_slot_tps"], 2) == 279.25
    assert round(vm["head2head_np16_mtp_D3_p00_sum_slot_tps"], 2) == 312.31
    assert round(vm["regression_control_np4_mtp_D4_p50_sum_slot_tps"], 2) == 137.87

    spec = sp.build_launch_spec("c27r5-35b-a3b-mi210-vram", np=4)
    assert spec.numa_prefix == ["taskset", "-c", "0-15"]
    assert spec.ctx == 6144
    for required_tok in ("-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmap", "-b", "2048", "-ub", "2048", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.00"):
        assert required_tok in spec.argv
    for env_k in (
        "GGML_HIP_GRAPHS",
        "GGML_CUDA_GRAPHS",
        "GGML_HIP_Q8_M1_OPT",
        "GGML_HIP_Q8_M1_BEFORE_MF",
        "GGML_CUDA_AK_TF2_G2",
        "GGML_CUDA_AK_TF2_G6",
        "LLAMA_QKV_CONCAT",
        "GGML_CUDA_AK_CONCAT_FLAT",
        "GGML_HIP_TOPK_CAND",
    ):
        assert spec.env[env_k] == "1"
    assert spec.env["GGML_HIP_Q8_MF"] == "6"
    assert spec.env["GGML_HIP_VATTN_RF"] == "7"


def test_c27r5_ink2_preserves_existing_and_adds_head2head_metrics() -> None:
    catalog = sp.load_catalog()
    entry = next(c for c in catalog["configs"] if c["config_id"] == "c27r5-ink2-dspark-mi210-vram")
    vm = entry["verified_metrics"]
    # Existing verified metrics preserved
    assert vm["c27r5_gate_np1_dspark_med_tps"] == 88.75
    assert vm["c27r5_gate_np64_plain_wpr1_sum_slot_tps"] == 405.27
    assert vm["ppl_16c_wikitext2"] == 9.0013
    # New head-to-head metrics present
    assert round(vm["head2head_np1_dspark_sum_slot_tps"], 2) == 151.60
    assert round(vm["head2head_np4_dspark_sum_slot_tps"], 2) == 172.10
    assert round(vm["head2head_np8_dspark_sum_slot_tps"], 2) == 150.84
    assert round(vm["head2head_np16_dspark_sum_slot_tps"], 2) == 116.97
    assert "MI210-35B-A3B-VS-INK2-HEAD2HEAD-C27R5.json" in catalog["artifact_links"]


def test_fail_closed_gpu_only_27b(tmp_path: Path) -> None:
    with pytest.raises(sp.ServingProfileError) as exc_info:
        sp.build_launch_spec("c27r5-27b-df2-mi210-vram", surface_override="CPU_48T_HALF_SOCKET")
    assert exc_info.value.code == "GPU_ONLY_27B"

    # Mutated catalog attempting 27B on CPU must also fail closed
    cat = sp.load_catalog()
    mutated = json.loads(json.dumps(cat))
    mutated["configs"][0]["surface"] = "CPU_24T_LOCAL_QUARTER"
    mutated["configs"][0]["flags"]["ngl"] = 0
    bad_cat = tmp_path / "bad_27b.json"
    bad_cat.write_text(json.dumps(mutated), encoding="utf-8")
    with pytest.raises(sp.ServingProfileError) as exc_info2:
        sp.build_launch_spec("c27r5-27b-df2-mi210-vram", path=bad_cat)
    assert exc_info2.value.code == "GPU_ONLY_27B"


def test_fail_closed_surface_mismatch() -> None:
    with pytest.raises(sp.ServingProfileError) as exc_cpu_on_gpu:
        sp.build_launch_spec("c27r5-35b-a3b-cpu-24t-optimal", surface_override="MI210_100PCT_VRAM")
    assert exc_cpu_on_gpu.value.code == "SURFACE_MISMATCH"

    with pytest.raises(sp.ServingProfileError) as exc_gpu_on_cpu:
        sp.build_launch_spec("c27r5-35b-a3b-mi210-vram", surface_override="CPU_24T_LOCAL_QUARTER")
    assert exc_gpu_on_cpu.value.code == "SURFACE_MISMATCH"

    with pytest.raises(sp.ServingProfileError) as exc_wrong_store:
        sp.build_launch_spec(
            "c27r5-35b-a3b-mi210-vram",
            bin_dir="/mnt/raid0/llm/kernels/builds/cpu-20261201-857d70ad1-c27r5/bin",
        )
    assert exc_wrong_store.value.code == "SURFACE_MISMATCH"


def test_fail_closed_missing_hip_graphs_and_ld_library_path() -> None:
    with pytest.raises(sp.ServingProfileError) as exc_hg:
        sp.build_launch_spec("c27r5-35b-a3b-mi210-vram", extra_env={"GGML_HIP_GRAPHS": "0"})
    assert exc_hg.value.code == "MISSING_HIP_GRAPHS"

    with pytest.raises(sp.ServingProfileError) as exc_ld:
        sp.build_launch_spec("c27r5-35b-a3b-mi210-vram", extra_env={"LD_LIBRARY_PATH": "/opt/rocm/lib"})
    assert exc_ld.value.code == "MISSING_LD_LIBRARY_PATH"

    degraded = sp.build_launch_spec(
        "c27r5-35b-a3b-mi210-vram",
        extra_env={"GGML_HIP_GRAPHS": "0", "LD_LIBRARY_PATH": ""},
        allow_degraded=True,
    )
    assert len(degraded.warnings) >= 2


def test_fail_closed_gpu_mtp_variable_draft_thrash() -> None:
    for bad_pmin in (0.50, 0.75):
        with pytest.raises(sp.ServingProfileError) as exc_info:
            sp.build_launch_spec("c27r5-35b-a3b-mi210-vram", np=4, draft_p_min_override=bad_pmin)
        assert exc_info.value.code == "VARIABLE_DRAFT_GRAPH_THRASH"

    bypass = sp.build_launch_spec(
        "c27r5-35b-a3b-mi210-vram",
        np=4,
        draft_p_min_override=0.50,
        allow_variable_draft_graph_thrash=True,
    )
    assert any("VARIABLE_DRAFT_GRAPH_THRASH" in w for w in bypass.warnings)


def test_fail_closed_legacy_build_bin_and_allowed_roots() -> None:
    for bad_bin in (
        "/mnt/raid0/llm/llama.cpp/build/bin",
        "/mnt/raid0/llm/llama.cpp/build-hip/bin",
        "/opt/random/bin",
    ):
        with pytest.raises(sp.ServingProfileError) as exc_info:
            sp.build_launch_spec("c27r5-35b-a3b-mi210-vram", bin_dir=bad_bin)
        assert exc_info.value.code == "LEGACY_BIN_DIR"

    for good_bin in (
        "/mnt/raid0/llm/kernels/production/gpu/bin",
        "/mnt/raid0/llm/kernels/builds/gpu-20261201-857d70ad1-c27r5/bin",
        "/mnt/raid0/llm/worktrees-cow/worktrees/c27r6-wave6-mmidfix-lsa-pit-20261201/build-hip/bin",
    ):
        spec = sp.build_launch_spec("c27r5-35b-a3b-mi210-vram", bin_dir=good_bin)
        assert spec.bin_dir == good_bin


def test_verify_run_health_catches_throughput_and_silent_disable() -> None:
    spec = sp.build_launch_spec("c27r5-35b-a3b-mi210-vram", np=4)
    ok_res = sp.verify_run_health(
        spec,
        measured_tps=295.52,
        draft_acc=0.7184,
        log_text="ggml_cuda_init: found 1 ROCm devices\nDevice 0: AMD Instinct MI210\n",
    )
    assert ok_res["ok"] is True
    assert ok_res["status"] == "OK"

    # Reproduces the p_min=0.50 / 0.75 -53% thrashing regression (137.87 < 260.0 floor)
    tps_fail = sp.verify_run_health(spec, measured_tps=137.87)
    assert tps_fail["ok"] is False
    assert tps_fail["status"] == "CONFIG_REGRESSION"
    assert any("THROUGHPUT_REGRESSION" in v for v in tps_fail["violations"])

    # Silent disable log line caught even when TPS is not provided
    cpu_spec = sp.build_launch_spec("c27r5-q38fn-125b-cpu-48t-optimal", np=1)
    log_fail = sp.verify_run_health(
        cpu_spec,
        measured_tps=22.03,
        log_text="[moe-wsum-fold] MOE_WSUM_FOLD enabled\nllama_lsa_cpu: LLAMA_LSA_CPU=1 without LLAMA_LSA_CPU_MAP: disabled\n",
    )
    assert log_fail["ok"] is False
    assert log_fail["status"] == "CONFIG_REGRESSION"
    assert any("SILENT_DISABLE_DETECTED" in v for v in log_fail["violations"])

    missing_witness = sp.verify_run_health(spec, measured_tps=295.52, log_text="llama-server listening")
    assert missing_witness["ok"] is False
    assert any("MISSING_WITNESS_LOG" in v for v in missing_witness["violations"])


def test_from_registry_role_and_sync_audit(tmp_path: Path) -> None:
    # Live unified registry resolves CPU frontdoor cleanly to production kernel store
    live_fd = sp.from_registry_role("frontdoor")
    assert live_fd.source == "registry"
    assert live_fd.bin_dir == "/mnt/raid0/llm/kernels/production/cpu"
    assert "CPU" in live_fd.surface

    # Live C27-R5 MI210 35B-A3B profile resolves cleanly with draft_p_min=0.0 and HIP graphs
    live_fd_gpu = sp.from_registry_role("frontdoor_mi210_vram", champion_profile="c27_r5_20261201", np=4)
    assert live_fd_gpu.surface == "MI210_100PCT_VRAM"
    assert live_fd_gpu.env["GGML_HIP_GRAPHS"] == "1"
    assert live_fd_gpu.min_tps_floor == 260.0
    assert live_fd_gpu.metadata["draft_p_min"] == 0.0

    # Live C27-R5 alias coder_escalation -> architect_critic resolves cleanly and guards 27B CPU
    live_ac = sp.from_registry_role("coder_escalation", champion_profile="c27_r5_20261201")
    assert live_ac.model == "Qwen3.8-27B-Q8_0"
    assert live_ac.env["GGML_HIP_GRAPHS"] == "1"

    # Synthetic unpatched legacy registry still fails closed with LEGACY_BIN_DIR and detects all drifts
    legacy_reg = tmp_path / "legacy_registry.yaml"
    legacy_reg.write_text(
        "\n".join([
            "runtime_defaults:",
            "  binaries:",
            "    base_dir: /mnt/raid0/llm/llama.cpp/build/bin",
            "roles:",
            "  frontdoor:",
            "    model:",
            "      name: Qwen3.6-35B-A3B-MTP-Q8_0",
            "      path: /mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
            "    acceleration:",
            "      spec_type: draft-mtp",
            "      draft_max: 4",
            "      draft_p_min: 0.75",
            "champion_kernel_profiles:",
            "  profiles:",
            "    c26_20261130:",
            "      source_sha: ce91b69d2",
            "      roles:",
            "        architect_critic:",
            "          model: Qwen3.8-27B-Q8_0",
            "          device: ROCm0",
            "          env:",
            "            GGML_HIP_Q8_MF: '6'",
            "        frontdoor:",
            "          model: Qwen3.6-35B-A3B-MTP-Q8_0",
            "          device: CPU",
        ]),
        encoding="utf-8",
    )
    with pytest.raises(sp.ServingProfileError) as exc_legacy:
        sp.from_registry_role("frontdoor", registry_path=legacy_reg)
    assert exc_legacy.value.code == "LEGACY_BIN_DIR"

    legacy_audit = sp.registry_sync_audit(registry_path=legacy_reg)
    assert legacy_audit["ok"] is False
    assert legacy_audit["status"] == "DRIFT_DETECTED"
    legacy_drift_codes = {d["code"] for d in legacy_audit["drifts"]}
    assert {
        "STALE_RUNTIME_BASE_DIR",
        "MISSING_C27R5_CHAMPION_PROFILE",
        "MISSING_CHAMPION_ENV_KNOBS",
        "MISSING_35B_A3B_MI210_PROFILE",
        "CPU_PMIN_GT_ZERO_GUARD_NEEDED",
    } <= legacy_drift_codes

    # Champion profile in registry resolves CPU frontdoor cleanly
    fd_spec = sp.from_registry_role("frontdoor", champion_profile="c26_20261130")
    assert fd_spec.source == "registry"
    assert "CPU" in fd_spec.surface

    # Unpatched c26_20261130 architect_critic lacks GGML_HIP_GRAPHS=1
    with pytest.raises(sp.ServingProfileError) as exc_ac:
        sp.from_registry_role("coder_escalation", champion_profile="c26_20261130")
    assert exc_ac.value.code == "MISSING_HIP_GRAPHS"

    # With GGML_HIP_GRAPHS=1, alias coder_escalation -> architect_critic resolves and guards 27B CPU
    ac_spec = sp.from_registry_role(
        "coder_escalation",
        champion_profile="c26_20261130",
        extra_env={"GGML_HIP_GRAPHS": "1"},
    )
    assert ac_spec.model == "Qwen3.8-27B-Q8_0"
    with pytest.raises(sp.ServingProfileError) as exc_27b:
        sp.from_registry_role(
            "architect_critic",
            champion_profile="c27_r5_20261201",
            surface_override="CPU_48T_HALF_SOCKET",
        )
    assert exc_27b.value.code == "GPU_ONLY_27B"

    # Synthetic GPU MTP registry entry with draft_p_min=0.75 fails closed
    syn_reg = tmp_path / "syn_registry.yaml"
    syn_reg.write_text(
        "\n".join([
            "runtime_defaults:",
            "  binaries:",
            "    base_dir: /mnt/raid0/llm/kernels/builds/gpu-20261201-857d70ad1-c27r5/bin",
            "server_mode:",
            "  a3b_gpu:",
            "    port: 18127",
            "    no_mmap: true",
            "roles:",
            "  a3b_gpu:",
            "    model:",
            "      name: Qwen3.6-35B-A3B-MTP-Q8_0",
            "      path: /mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
            "    acceleration:",
            "      spec_type: draft-mtp",
            "      draft_max: 3",
            "      draft_p_min: 0.75",
            "champion_kernel_profiles:",
            "  profiles:",
            "    test_prof:",
            "      roles:",
            "        a3b_gpu:",
            "          model: Qwen3.6-35B-A3B-MTP-Q8_0",
            "          device: ROCm0",
            "          env:",
            "            GGML_HIP_GRAPHS: '1'",
        ]),
        encoding="utf-8",
    )
    with pytest.raises(sp.ServingProfileError) as exc_thrash:
        sp.from_registry_role("a3b_gpu", registry_path=syn_reg)
    assert exc_thrash.value.code == "VARIABLE_DRAFT_GRAPH_THRASH"

    audit = sp.registry_sync_audit()
    assert audit["ok"] is True
    assert audit["status"] == "IN_SYNC"
    assert audit["drift_count"] == 0
    assert audit["gpu_only_27b_verified"] is True
    proposal = audit["registry_patch_proposal"]
    assert "c27_r5_20261201" in proposal["champion_kernel_profiles"]["profiles"]
    assert "frontdoor_mi210_vram" in proposal["champion_kernel_profiles"]["profiles"]["c27_r5_20261201"]["roles"]


def test_cli_validate_all_show_and_audit_registry() -> None:
    proc_val = subprocess.run(
        [sys.executable, str(SCRIPTS_UTILS / "serving_profile.py"), "--validate-all"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_val.returncode == 0, proc_val.stderr
    val_out = json.loads(proc_val.stdout)
    assert val_out["ok"] is True
    assert val_out["profile_count"] == 8

    proc_show = subprocess.run(
        [sys.executable, str(SCRIPTS_UTILS / "serving_profile.py"), "--show", "c27r5-35b-a3b-mi210-vram", "--np", "4"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_show.returncode == 0, proc_show.stderr
    show_out = json.loads(proc_show.stdout)
    assert show_out["profile_id"] == "c27r5-35b-a3b-mi210-vram"
    assert show_out["min_tps_floor"] == 260.0

    proc_audit = subprocess.run(
        [sys.executable, str(SCRIPTS_UTILS / "serving_profile.py"), "--audit-registry", "--strict"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_audit.returncode == 0, proc_audit.stderr
    audit_out = json.loads(proc_audit.stdout)
    assert audit_out["ok"] is True
    assert audit_out["status"] == "IN_SYNC"
    assert audit_out["drift_count"] == 0


EXPECTED_8_SLOTS = {
    "c27r5-27b-df2-mi210-vram": "mi210-run",
    "c27r5-35b-a3b-mi210-vram": "mi210-run",
    "c27r5-ink2-dspark-mi210-vram": "mi210-run",
    "c27r5-35b-a3b-cpu-24t-optimal": "node1-24t",
    "c27r5-vl-30b-a3b-cpu-48t-optimal": "nodes23-48t",
    "c27r5-q38fn-125b-cpu-48t-optimal": "nodes23-48t",
    "c27r5-q38fn-125b-hybrid-mi210": "mi210-run",
    "c27r5-ds41f-460b-cpu-and-hybrid": "fullbox-96t",
}


def test_slot_for_profile_all_8_canonical_profiles_and_variants() -> None:
    catalog = sp.load_catalog()
    by_id = {c["config_id"]: c for c in catalog["configs"]}
    assert set(by_id) == set(EXPECTED_8_SLOTS)
    for config_id, expected_slot in EXPECTED_8_SLOTS.items():
        assert sp.slot_for_profile(by_id[config_id]) == expected_slot

    assert sp.slot_for_profile({"surface": "mi210_vram"}) == "mi210-run"
    assert sp.slot_for_profile({"surface": "mi210_hybrid"}) == "mi210-run"
    assert sp.slot_for_profile({"surface": "CPU_HOST", "numa_binding": "numactl --cpunodebind=1 --membind=1"}) == "node1-24t"
    assert sp.slot_for_profile({"surface": "CPU_HOST", "numa_binding": "numactl --cpunodebind=2,3 --membind=2,3"}) == "nodes23-48t"
    assert sp.slot_for_profile({"surface": "CPU_HOST", "numa_binding": "numactl --interleave=all"}) == "fullbox-96t"

    with pytest.raises(sp.ServingProfileError) as exc_slot:
        sp.slot_for_profile({"surface": "UNKNOWN_SURFACE"})
    assert exc_slot.value.code == "UNKNOWN_SLOT"


R7_KEY = "c27_r7_20261202"
R8_KEY = "c27_r8_20261202"
R9_KEY = "c27_r9_20261202"
R10_KEY = "c27_r10_20261202"
R11_KEY = "c27_r11_20261202"
R12_KEY = "c27_r12_20261202"


def _mutated_registry(tmp_path: Path, mutate) -> Path:
    import copy

    import yaml

    reg = yaml.safe_load(Path(sp.DEFAULT_REGISTRY).read_text(encoding="utf-8"))
    subset = {
        "runtime_defaults": reg.get("runtime_defaults") or {},
        "roles": {
            k: v
            for k, v in (reg.get("roles") or {}).items()
            if k in ("frontdoor", "qwen38_27b_q8_local", "qwen36_35b_a3b_mtp_q8_local")
        },
        "champion_kernel_profiles": copy.deepcopy(reg["champion_kernel_profiles"]),
    }
    profiles = subset["champion_kernel_profiles"]["profiles"]
    mutate(profiles)
    out = tmp_path / "mutated_registry.yaml"
    out.write_text(yaml.safe_dump(subset, sort_keys=False, width=10000), encoding="utf-8")
    return out


def test_c27_r7_profile_registered_in_sync_and_resolves_stores() -> None:
    import yaml

    reg = yaml.safe_load(Path(sp.DEFAULT_REGISTRY).read_text(encoding="utf-8"))
    profiles = reg["champion_kernel_profiles"]["profiles"]
    keys = list(profiles)
    assert keys.index(R7_KEY) == keys.index("c27_r5_20261201") + 1
    assert keys.index(R8_KEY) == keys.index(R7_KEY) + 1
    assert keys.index(R9_KEY) == keys.index(R8_KEY) + 1
    assert keys.index(R10_KEY) == keys.index(R9_KEY) + 1
    assert keys.index(R11_KEY) == keys.index(R10_KEY) + 1
    assert keys.index(R12_KEY) == keys.index(R11_KEY) + 1 == len(keys) - 1
    r7 = profiles[R7_KEY]
    assert r7["stores"]["gpu"] == "/mnt/raid0/llm/kernels/builds/gpu-20261202-dad79160d-c27r7/bin"
    assert r7["stores"]["cpu"] == "/mnt/raid0/llm/kernels/builds/cpu-20261202-080508230-c27r7-cpu/bin"
    r8 = profiles[R8_KEY]
    assert r8["stores"]["gpu"] == "/mnt/raid0/llm/kernels/builds/gpu-20261202-d3c836d57-c27r8/bin"
    r9 = profiles[R9_KEY]
    assert r9["stores"]["gpu"] == "/mnt/raid0/llm/kernels/builds/gpu-20261202-273ee24c3-c27r9/bin"
    assert r9["stores"]["cpu"] == "/mnt/raid0/llm/kernels/builds/cpu-20261202-080508230-c27r7-cpu/bin"
    r10 = profiles[R10_KEY]
    assert r10["stores"]["gpu"] == "/mnt/raid0/llm/kernels/builds/gpu-20261202-273ee24c3-c27r9/bin"
    assert r10["stores"]["cpu"] == "/mnt/raid0/llm/kernels/builds/cpu-20261202-287980f87-c27r7-cpu/bin"
    r11 = profiles[R11_KEY]
    assert r11["stores"]["gpu"] == "/mnt/raid0/llm/kernels/builds/gpu-20261202-932491382-c27r10/bin"
    assert r11["stores"]["cpu"] == "/mnt/raid0/llm/kernels/builds/cpu-20261202-287980f87-c27r7-cpu/bin"
    r12 = profiles[R12_KEY]
    assert r12["stores"]["gpu"] == "/mnt/raid0/llm/kernels/builds/gpu-20261202-932491382-c27r10/bin"
    assert r12["stores"]["cpu"] == "/mnt/raid0/llm/kernels/builds/cpu-20261202-1818711cf-c27r7-cpu/bin"
    assert reg["runtime_defaults"]["binaries"]["base_dir"].startswith("/mnt/raid0/llm/kernels/production/")

    audit = sp.registry_sync_audit()
    assert audit["status"] == "IN_SYNC" and audit["drift_count"] == 0

    gpu = sp.from_registry_role("frontdoor_mi210_vram", champion_profile=R7_KEY, np=4)
    assert gpu.bin_dir == r7["stores"]["gpu"]
    assert gpu.metadata["draft_p_min"] == 0.0
    gpu_r10 = sp.from_registry_role("frontdoor_mi210_vram", champion_profile=R10_KEY, np=4)
    assert gpu_r10.bin_dir == r10["stores"]["gpu"]
    assert gpu_r10.metadata["draft_p_min"] == 0.0
    gpu_r11 = sp.from_registry_role("frontdoor_mi210_vram", champion_profile=R11_KEY, np=4)
    assert gpu_r11.bin_dir == r11["stores"]["gpu"]
    assert gpu_r11.metadata["draft_p_min"] == 0.0
    gpu_r12 = sp.from_registry_role("frontdoor_mi210_vram", champion_profile=R12_KEY, np=4)
    assert gpu_r12.bin_dir == r12["stores"]["gpu"]
    assert gpu_r12.metadata["draft_p_min"] == 0.0
    cpu = sp.from_registry_role("frontdoor", champion_profile=R12_KEY)
    assert cpu.bin_dir == r12["stores"]["cpu"]


def test_c27_r7_audit_fails_closed_on_drift(tmp_path: Path) -> None:
    def codes(mutate) -> set[str]:
        audit = sp.registry_sync_audit(registry_path=_mutated_registry(tmp_path, mutate))
        return {d["code"] for d in audit["drifts"]}

    assert "MISSING_CHAMPION_ENV_KNOBS" in codes(
        lambda p: p[R12_KEY]["roles"]["architect_critic"]["env"].pop("GGML_HIP_GRAPHS")
    )
    assert "MISSING_C27R5_CHAMPION_PROFILE" in codes(
        lambda p: p[R12_KEY]["stores"].update(gpu="/mnt/raid0/llm/llama.cpp/build-hip/bin")
    )
    assert "MISSING_C27R5_CHAMPION_PROFILE" in codes(lambda p: p[R12_KEY].update(parent_candidate="c26"))
    assert "MISSING_C27R5_CHAMPION_PROFILE" in codes(
        lambda p: p.__setitem__("c27_r4_20261201", p.pop(R12_KEY))
    )
    assert "MISSING_C27R5_CHAMPION_PROFILE" in codes(
        lambda p: (
            p.pop(R12_KEY),
            p.pop(R11_KEY),
            p.pop(R10_KEY),
            p.pop(R9_KEY),
            p.pop(R8_KEY),
            p.pop(R7_KEY),
            p.pop("c27_r5_20261201"),
        )
    )
    assert "GPU_ONLY_27B" in codes(
        lambda p: p[R12_KEY]["roles"]["architect_critic"].update(device="CPU")
    )


def test_build_region_lock_cmd_variants() -> None:
    catalog = sp.load_catalog()
    by_id = {c["config_id"]: c for c in catalog["configs"]}
    inner = ["llama-server", "--port", "18301"]
    default_bin = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock"

    cmd_default = sp.build_region_lock_cmd(by_id["c27r5-27b-df2-mi210-vram"], inner)
    assert cmd_default == [default_bin, "run", "--slot", "mi210-run", "--pin", "--", *inner]

    cmd_wt = sp.build_region_lock_cmd(
        by_id["c27r5-35b-a3b-cpu-24t-optimal"],
        inner,
        worktree="/mnt/raid0/llm/worktrees-cow/worktrees/cand1",
        pin=True,
    )
    assert cmd_wt == [
        default_bin,
        "run",
        "--slot",
        "node1-24t",
        "--pin",
        "--worktree",
        "/mnt/raid0/llm/worktrees-cow/worktrees/cand1",
        "--worktree-mode",
        "exec",
        "--",
        *inner,
    ]

    cmd_nopin = sp.build_region_lock_cmd(
        by_id["c27r5-vl-30b-a3b-cpu-48t-optimal"],
        inner,
        pin=False,
        region_lock_bin="/custom/region-lock",
    )
    assert cmd_nopin == ["/custom/region-lock", "run", "--slot", "nodes23-48t", "--", *inner]

    cmd_wt_nopin = sp.build_region_lock_cmd(
        by_id["c27r5-ds41f-460b-cpu-and-hybrid"],
        inner,
        worktree="/tmp/wt",
        pin=False,
    )
    assert cmd_wt_nopin == [
        default_bin,
        "run",
        "--slot",
        "fullbox-96t",
        "--worktree",
        "/tmp/wt",
        "--worktree-mode",
        "exec",
        "--",
        *inner,
    ]
