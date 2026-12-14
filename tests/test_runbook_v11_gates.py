"""Synthetic, hardware-independent release and profiling gate fixtures."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.kernel_rnd.runbook import gap_budget as gb  # noqa: E402
from scripts.kernel_rnd.runbook import lint_lever_sprawl as lint  # noqa: E402
from scripts.kernel_rnd.runbook import m_step as ms  # noqa: E402
from scripts.kernel_rnd.runbook import phase_runner as runner  # noqa: E402


def inspector(path):
    return {"runpath": "(RUNPATH) Library runpath: [$ORIGIN:/opt/rocm/lib]",
            "ldd": "libc.so => /usr/lib/libc.so"}


def rehash(root):
    files = sorted((root / "bin").iterdir())
    (root / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  bin/{p.name}\n" for p in files))


@pytest.fixture
def fold(tmp_path):
    (tmp_path / "bin").mkdir()
    for name in ("llama-server", "llama-bench", "libllama.so.1"):
        p = tmp_path / "bin" / name
        p.write_bytes(b"\x7fELF synthetic " + name.encode())
        p.chmod(0o755 if ".so" not in name else 0o644)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "schema": "fold.v1", "commit": "abc123", "required_targets": ["llama-server", "llama-bench"]}))
    rehash(tmp_path)
    return tmp_path


def attest(root, **kwargs):
    return runner.attest_champion_fold(root, elf_inspector=inspector, **kwargs)


def test_attest_all_elfs_and_cli(fold, monkeypatch, capsys):
    seen = []

    def inspect(path):
        seen.append(path.name)
        return inspector(path)

    assert runner.attest_champion_fold(fold, elf_inspector=inspect)["ok"]
    assert sorted(seen) == ["libllama.so.1", "llama-bench", "llama-server"]
    monkeypatch.setattr(runner, "_inspect_elf", inspect)
    assert runner.main(["attest-fold", "--candidate", str(fold)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    (fold / "manifest.json").unlink()
    assert runner.main(["attest-fold", "--candidate", str(fold)]) != 0


@pytest.mark.parametrize("manifest", [None, "", "{}", "null", "[]", "invalid",
                                      '{"schema":"v1","commit":"a","required_targets":[]}'])
def test_missing_or_invalid_manifest(fold, manifest):
    path = fold / "manifest.json"
    if manifest is None:
        path.unlink()
    else:
        path.write_text(manifest)
    assert not attest(fold)["ok"]
    assert not runner.precheck_champion_fold(fold, strict_manifest=True)["checks"]["P2"]


@pytest.mark.parametrize("change", ["missing_dso", "tamper_dso", "tamper_executable",
                                    "missing_sums", "empty_sums", "bad_hash", "unhashed"])
def test_checksum_failures(fold, change):
    if change == "missing_dso":
        (fold / "bin/libllama.so.1").unlink()
    elif change == "tamper_dso":
        (fold / "bin/libllama.so.1").write_bytes(b"changed")
    elif change == "tamper_executable":
        (fold / "bin/llama-bench").write_bytes(b"changed")
    elif change == "missing_sums":
        (fold / "SHA256SUMS").unlink()
    elif change in ("empty_sums", "bad_hash"):
        (fold / "SHA256SUMS").write_text("" if change == "empty_sums" else "bad hash")
    else:
        (fold / "bin/libextra.so").write_bytes(b"\x7fELF")
    assert not attest(fold)["ok"]


@pytest.mark.parametrize("bad_artifact", ["llama-server", "llama-bench", "libllama.so.1"])
@pytest.mark.parametrize("field,value", [
    ("runpath", "(RUNPATH) Library runpath: [/opt/rocm/lib]"),
    ("runpath", "(RPATH) Library rpath: [$ORIGIN]"),
    ("ldd", "lib => /tmp/build/lib.so"), ("ldd", "lib => /dev/shm/lib.so"),
    ("ldd", "lib => /mnt/worktree/lib.so"), ("ldd", "lib => not found")])
def test_every_elf_dependency_checked(fold, field, value, bad_artifact):
    def inspect(path):
        return inspector(path) | ({field: value} if path.name == bad_artifact else {})

    assert not runner.attest_champion_fold(fold, elf_inspector=inspect)["ok"]


def test_missing_target_and_documented_omission(fold):
    manifest = json.loads((fold / "manifest.json").read_text())
    manifest["required_targets"].append("test-dflash-dev-inject")
    (fold / "manifest.json").write_text(json.dumps(manifest))
    assert not attest(fold)["ok"]
    manifest["documented_omissions"] = ["test-dflash-dev-inject"]
    (fold / "manifest.json").write_text(json.dumps(manifest))
    assert attest(fold)["ok"]
    assert not attest(fold, required_targets=["extra"])["ok"]


@pytest.mark.parametrize("name", ["../escape", "/absolute"])
def test_invalid_target_paths(fold, name):
    manifest = {"schema": "v1", "commit": "a", "required_targets": [name]}
    (fold / "manifest.json").write_text(json.dumps(manifest))
    assert not attest(fold)["ok"]


def test_escaping_and_broken_symlinks(fold, tmp_path):
    link = fold / "bin/link"
    link.symlink_to("/etc/passwd")
    assert not attest(fold)["ok"]
    link.unlink()
    link.symlink_to(tmp_path / "absent")
    assert not attest(fold)["ok"]


def test_capabilities(tmp_path, capsys):
    assert runner.check_branch_capabilities(tmp_path)["status"] == "CAPABILITY_BLOCKED"
    assert runner.main(["check-capabilities", "--repo", str(tmp_path)]) == 2
    for name in ("ggml/src/ggml-lever-registry.def", "ggml/include/ggml-lever-registry.h",
                 "ggml/src/ggml-canonical-match.cpp", "ggml/src/ggml-lever-registry.cpp"):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("GGML_LEVER_WITNESS")
    assert runner.check_branch_capabilities(tmp_path) == {"ok": True, "status": "READY", "missing": []}
    assert runner.main(["check-capabilities", "--repo", str(tmp_path)]) == 0
    (tmp_path / "ggml/src/ggml-lever-registry.cpp").write_text("no witness")
    assert not runner.check_branch_capabilities(tmp_path)["ok"]


@pytest.mark.parametrize("temp,ok,status", [(72, True, "OK"), (80, True, "WARN_WARM_START"),
                                           (90, False, "VOID_THERMAL"), (94, False, "VOID_THERMAL"),
                                           (None, False, "MISSING_THERMAL"),
                                           (float("nan"), False, "VOID_THERMAL")])
def test_thermal(temp, ok, status):
    assert gb.check_gpu_thermal(temp)["ok"] is ok
    assert gb.check_gpu_thermal(temp)["status"] == status
    assert gb.check_gpu_thermal(None, allow_missing=True)["ok"]
    assert not gb.check_gpu_thermal(94, allow_missing=True)["ok"]


def test_gpu_cli_thermal(tmp_path, capsys):
    timing, trace = tmp_path / "timing.json", tmp_path / "trace.csv"
    timing.write_text(json.dumps({"t_wall_us": 100, "gpu_busy_us": 100, "host_bubble_us": 0, "bw_floor_us": 50}))
    trace.write_text("Kernel_Name,Start_Timestamp,End_Timestamp\nmul_mat,0,100\n")
    args = ["--lane", "gpu", "--timing", str(timing), "--attribution", str(trace)]
    assert gb.main(args) == 2
    assert gb.main(args + ["--allow-missing-thermal"]) == 0
    assert gb.main(args + ["--hbm-temp-c", "72"]) == 0
    assert gb.main(args + ["--hbm-temp-c", "80"]) == 0
    assert gb.main(args + ["--hbm-temp-c", "94", "--allow-missing-thermal"]) == 2
    capsys.readouterr()


@pytest.mark.parametrize("share,flagged", [(52.9, True), (.2, False), (1, False)])
def test_fallback_inventory(tmp_path, share, flagged):
    path = tmp_path / "trace.csv"
    path.write_text(f"Kernel_Name,Start_Timestamp,End_Timestamp\nDENSE_FALLBACK,0,{share}\n"
                    f"fast,0,{100-share}\n")
    result = gb.detect_fallback_kernels(path)
    assert result["has_fallback"] is flagged
    if flagged:
        assert result["flagged"][0]["share_pct"] == pytest.approx(share)


def test_graph_reuse():
    result = gb.check_graph_reuse(433, 180)
    assert not result["ok"] and result["status"] == "DF2-CONFIDENCE-TRUNC"
    assert gb.check_graph_reuse(433, 180, work_saved_pct=60)["ok"]
    assert gb.check_graph_reuse(100, 95)["ok"]
    assert gb.check_graph_reuse(0, 0)["ok"]


def test_critical_path_overlap():
    stages = [{"name": "first", "device": "GPU0", "start_us": 0, "end_us": 80},
              {"name": "second", "device": "GPU1", "start_us": 20, "end_us": 90},
              {"name": "host", "device": "CPU", "start_us": 90, "end_us": 100}]
    result = gb.reconcile_critical_path(100, stages)
    assert result["ok"] and result["critical_path_us"] == 100
    assert result["summed_busy_us"] == 160
    assert not gb.reconcile_critical_path(160, stages)["ok"]
    assert not gb.reconcile_critical_path(200, stages)["ok"]
    with pytest.raises(ValueError):
        gb.reconcile_critical_path(0, stages)


def test_multidevice_bytes_and_anchors():
    devices = [{"device": "GPU0", "sharded_bytes": 100, "mirrored_bytes": 20,
                "selected_kv_bytes": 10, "indexer_bytes": 3, "state_bytes": 2,
                "distinct_expert_bytes": 50, "distinct_expert_bytes_source": "synthetic_bench"},
               {"device": "GPU1", "sharded_bytes": 80, "mirrored_bytes": 20,
                "distinct_expert_bytes_source": "real_text"}]
    result = ms.compute_multidevice_m_step(devices, 7, 8, 9, 10)
    assert result["M_HBM"] == {"GPU0": 185, "GPU1": 100}
    assert [result[k] for k in ("M_host", "M_H2D", "M_D2H", "M_peer")] == [7, 8, 9, 10]
    assert len(result["warnings"]) == 1 and "C8" in result["warnings"][0]
    assert ms.MI210_COMPUTE_TF["best_measured_exl3"] == 82.42
    assert ms.MI210_GEMV_MEASURED_GBPS == 1251.7 and ms.MI210_LAUNCH_US == 3.4
    assert ms.MI210_SMALL_GEMV_LATENCY_GBPS["2048x5120"] == 502
    with pytest.raises(ValueError):
        ms.compute_multidevice_m_step(devices, host_bytes=-1)
    with pytest.raises(ValueError):
        ms.compute_multidevice_m_step([devices[0], devices[0]])


def test_whole_tree_baseline_and_wrappers(tmp_path, capsys):
    registry = tmp_path / "ggml/src/ggml-lever-registry.def"
    registry.parent.mkdir(parents=True)
    registry.write_text('GGML_LEVER(A, "a", "GGML_HIP_REGISTERED", 1, "MI210", "", "", "desc")\n')
    for directory in ("ggml", "src", "common", "tools"):
        root = tmp_path / directory
        root.mkdir(exist_ok=True)
        (root / "fixture.cpp").write_text('getenv("GGML_HIP_REGISTERED");\ngetenv("LLAMA_OLD");\n'
                                          'const char * wrapped_getenv(const char * name) { return getenv(name); }\n')
    args = ["--whole-tree", str(tmp_path)]
    assert lint.main(args) == 2
    assert "advisory" in capsys.readouterr().err
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"exemptions": ["LLAMA_OLD"]}))
    assert lint.main(args + ["--baseline-json", str(baseline)]) == 0
    (tmp_path / "tools/new.cpp").write_text('getenv("GGML_CPU_ADHOC");')
    assert lint.main(args + ["--baseline-json", str(baseline)]) == 2
    baseline.write_text('{"wrong": ["GGML_CPU_ADHOC"]}')
    assert lint.main(args + ["--baseline-json", str(baseline)]) == 2
