"""Hardware-free static build cache fixtures and replay helpers."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import tempfile
from pathlib import Path
from unittest import mock

from .. import source_candidate
from ..controller import discovery_controller as C
from ..controller import discovery_static_registry as S
from ..controller import discovery_supervisor as D
from ..controller import discovery_supervisor_secure as DS
from ..controller import gpu_source_evidence as E
from ..controller.discovery_static_registry import StaticGpuSourceBuilder, _sealed_write


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class _FakeBuildResult:
    def __init__(self, plan, log: Path) -> None:
        self.plan = plan
        self.log_path = str(log.resolve())
        self.log_sha256 = sha(log.read_bytes())
        _raw, self.log_identity = S._read_bound_file(log, "fixture build log")
        self.succeeded = True
        self.log_disagrees_with_exit_code = False
        self.facts = mock.Mock(built_targets=("llama-bench", "test-backend-ops"))
        result, self.result_receipt_sha256 = _sealed_write(
            log.with_name(log.name + ".result.json"),
            {
                "schema": "epyc.autokernel.build_process_result.v1",
                "plan": self.plan.to_dict(),
                "configure": None,
                "build": None,
                "log_path": self.log_path,
                "log_sha256": self.log_sha256,
                "log_identity": self.log_identity,
                "facts": {"built_targets": ["llama-bench", "test-backend-ops"]},
                "build_dir_pre_build_digest": S.integrity.EMPTY_TREE_SHA256,
                "build_dir_created_for_this_build": True,
                "load_average_at_start": None,
            },
        )
        self.result_receipt_path = str(result)

    def to_dict(self):
        return {
            "plan": self.plan.to_dict(),
            "configure": None,
            "build": None,
            "log_path": self.log_path,
            "log_sha256": self.log_sha256,
            "succeeded": True,
            "log_disagrees_with_exit_code": False,
            "exit_code": 0,
            "facts": {"built_targets": ["llama-bench", "test-backend-ops"]},
            "log_identity": self.log_identity,
            "result_receipt_path": self.result_receipt_path,
            "result_receipt_sha256": self.result_receipt_sha256,
        }


class _FakeSplitRuntime:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.common_dir = self.root / "common"
        self.anchor_hip_dir = self.root / "anchor-hip"
        self.candidate_hip_dir = self.root / "candidate-hip"
        self.reward_binary = self.common_dir / "llama-bench"

    def to_dict(self):
        return {
            "schema": "epyc.autokernel.split_reward_runtime.v1",
            "root": str(self.root),
            "fixture": "hardware-free",
        }


def git(repo: Path, *argv: str) -> str:
    result = subprocess.run(
        ("git", "-C", str(repo), *argv), capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def make_static_build(add_cleanup, *, real_run_build_probe: bool = False):
    temporary = tempfile.TemporaryDirectory()
    add_cleanup(temporary.cleanup)
    root = Path(temporary.name).resolve()
    production = root / "production"
    subprocess.run(("git", "init", "-q", "-b", "production-test", str(production)), check=True)
    git(production, "config", "user.email", "test@example.invalid")
    git(production, "config", "user.name", "Test")
    source = production / "ggml/src/ggml-cuda/fattn.cu"
    source.parent.mkdir(parents=True)
    source.write_text("int kernel() {\n    return 1;\n}\n")
    git(production, "add", ".")
    git(production, "commit", "-qm", "production")
    production_commit = git(production, "rev-parse", "HEAD")
    instrument = root / "instrument"
    subprocess.run(("git", "clone", "-q", str(production), str(instrument)), check=True)
    git(instrument, "config", "user.email", "test@example.invalid")
    git(instrument, "config", "user.name", "Test")
    git(instrument, "checkout", "-qb", "measurement-instrument")
    (instrument / "instrument.txt").write_text("seeded correctness instrument\n")
    git(instrument, "add", "instrument.txt")
    git(instrument, "commit", "-qm", "instrument")
    instrument_commit = git(instrument, "rev-parse", "HEAD")
    patch_bytes = (
        b"diff --git a/ggml/src/ggml-cuda/fattn.cu b/ggml/src/ggml-cuda/fattn.cu\n"
        b"--- a/ggml/src/ggml-cuda/fattn.cu\n"
        b"+++ b/ggml/src/ggml-cuda/fattn.cu\n"
        b"@@ -1,3 +1,3 @@\n"
        b" int kernel() {\n"
        b"-    return 1;\n"
        b"+    return 2;\n"
        b" }\n"
    )
    path = "ggml/src/ggml-cuda/fattn.cu"
    manifest = source_candidate.SourcePatchManifest(
        campaign_id="ak-cache-test",
        proposal_id="akp-cache-test",
        candidate_id="akc-cache-test",
        source_tree="llama.cpp",
        production_base_commit=production_commit,
        instrument_commit=instrument_commit,
        change_class="arithmetic",
        declared_files=(path,),
        declared_symbols={path: ("<file-scope>",)},
        mechanism_id="cache-test",
        patch_sha256=sha(patch_bytes),
        patch_bytes=patch_bytes,
    )
    proposal = {
        "proposal_id": "akp-cache-test",
        "change_class": "arithmetic",
        "change": {"files_and_symbols": [f"{path}:<file-scope>"], "estimated_diff_size": 4},
    }
    candidate = C.PlannedCandidate(
        "akh-cache-test",
        "reuse one sealed candidate build",
        "identity drift invalidates reuse",
        {},
        proposal,
        manifest,
        manifest.patch_bundle_sha256,
    )
    operations = root / "operations"
    operations.mkdir()
    build_root = root / "build"
    build_root.mkdir()

    def capability_runner(argv, **_kwargs):
        marker = (
            b"AUTOKERNEL_PROPERTY_SELF_TEST suite_seed=2026081301 "
            b"sensitivity=1.000 specificity=1.000 planted=5 clean=5\n"
        )
        return subprocess.CompletedProcess(argv, 0, b"", marker)

    builder = StaticGpuSourceBuilder(
        production_path=production,
        production_branch="production-test",
        instrument_path=instrument,
        operations_root=operations,
        build_root=build_root,
        cmake_defines=(("GGML_HIP", "ON"),),
        correctness_capability_runner=capability_runner,
        # The suite runs dozens of real cmake builds; production's 64-way width
        # would have them contending with each other and destabilising the
        # timing-sensitive cases. Narrow here, wide in production.
        build_jobs=2,
        build_cpu_list=None,
    )
    calls = []
    sandbox_roots = []
    probe_results = []
    real_run_build = S.worktree.run_build

    def run_build(plan, *, log_path, **_kwargs):
        calls.append(str(plan.build_dir.path))
        sandbox_roots.append(_kwargs.get("sandbox_cgroup_root"))
        if real_run_build_probe and not probe_results:
            probe_source = S.worktree.SandboxPath.create(
                str(root / "probe-source"), production_trees=S.worktree.PRODUCTION_TREES
            )
            probe_build = S.worktree.SandboxPath.create(
                str(root / "probe-build"), production_trees=S.worktree.PRODUCTION_TREES
            )
            probe_actor = S.worktree.SandboxPath.create(
                str(root / "probe-actor"), production_trees=S.worktree.PRODUCTION_TREES
            )
            Path(probe_source.path).mkdir()
            Path(probe_actor.path).mkdir()
            (Path(probe_source.path) / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.16)\n"
                "project(ak_supervised_probe C)\n"
                "add_executable(ak_supervised_probe main.c)\n"
            )
            (Path(probe_source.path) / "main.c").write_text("int main(void) { return 0; }\n")
            probe_plan = S.worktree.BuildPlan(
                source_root=probe_source,
                build_dir=probe_build,
                actor_worktree=probe_actor,
                parallelism=S.worktree.BuildParallelism(jobs=1),
                targets=("ak_supervised_probe",),
                cmake_defines=(("GGML_CCACHE", "OFF"),),
            )
            probe_results.append(
                real_run_build(
                    probe_plan,
                    log_path=str(root / "probe-logs/build.log"),
                    sandbox_cgroup_root=_kwargs.get("sandbox_cgroup_root"),
                )
            )
        build = Path(plan.build_dir.path)
        bindir = build / "bin"
        bindir.mkdir(parents=True)
        for name in (
            "llama-bench",
            "libllama-bench-impl.so",
            "libllama-common.so",
            "libllama.so",
            "libggml.so",
            "libggml-cpu.so",
            "libggml-base.so",
            "test-backend-ops",
        ):
            (bindir / name).write_bytes(f"shared-{name}".encode())
        (bindir / "llama-bench").chmod(0o755)
        (bindir / "test-backend-ops").chmod(0o755)
        hip = b"candidate-hip" if "akc-cache-test" in str(build) else b"anchor-hip"
        versioned = bindir / "libggml-hip.so.0.16.0"
        versioned.write_bytes(hip)
        (bindir / "libggml-hip.so.0").symlink_to(versioned.name)
        (bindir / "libggml-hip.so").symlink_to("libggml-hip.so.0")
        (build / "CMakeCache.txt").write_text("sealed cache fixture\n")
        log = Path(log_path)
        log.write_text("hardware-free build fixture\n")
        log.chmod(0o600)
        return _FakeBuildResult(plan, log)

    launch_root = root / "supervisor"
    launch_root.mkdir(mode=0o700)
    semantic_sha256 = E.schemas.content_hash({})
    source_config = root / "deployment.json"
    source_config.write_text(json.dumps({"config_sha256": semantic_sha256}) + "\n")
    runtime = DS.RuntimeRoot.create_or_open(launch_root)
    try:
        producer_config = D._canonical_config(runtime, source_config)
    finally:
        runtime.close()
    config_path = launch_root / producer_config["runtime_leaf"]
    config_raw = config_path.read_bytes()
    spec = {
        "schema": "epyc.autokernel.discovery_supervisor_spec.v4",
        "kind": "deployment",
        "runtime_root": str(launch_root),
        "runtime_root_identity": {},
        "deployment_config": producer_config,
        "validate_only": False,
        "canary": None,
        "python": "/usr/bin/python3",
        "restart_policy": {},
        "termination_policy": {},
        "execution_closure": {},
        "execution_modules": {},
        "graph_execution_modules": {},
        "cgroup": {},
    }
    spec_path = launch_root / "launch-spec.json"
    spec_path.write_text(json.dumps(spec, sort_keys=True, separators=(",", ":")) + "\n")
    spec_path.chmod(0o600)
    holder = S.device_claim.current_holder_identity("test-supervisor")
    machine_id = Path("/etc/machine-id").read_text().strip()
    host_value = machine_id or holder["host"]
    host_source = "machine-id" if machine_id else "kernel-hostname"
    common_process = {
        "pid": holder["pid"],
        "start_ticks": holder["start_ticks"],
        "boot_id": holder["boot_id"],
        "host": holder["host"],
        "host_id_source": host_source,
        "host_id_sha256": sha(host_value.encode()),
    }
    current_argv = [
        part.decode("utf-8")
        for part in Path("/proc/self/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    ]
    controller_identity = {
        **common_process,
        "pgid": os.getpgid(os.getpid()),
        "argv_sha256": E.schemas.content_hash(current_argv),
    }
    spec_sha = E.schemas.content_hash(spec)
    unified = [
        line.split("::", 1)[1]
        for line in Path("/proc/self/cgroup").read_text().splitlines()
        if "::" in line
    ]
    controller_cgroup = str(Path("/sys/fs/cgroup") / unified[0].lstrip("/"))
    controller_cgroup_facts = Path(controller_cgroup).stat()
    controller_cgroup_identity = {
        "path": controller_cgroup,
        "dev": controller_cgroup_facts.st_dev,
        "ino": controller_cgroup_facts.st_ino,
        "uid": controller_cgroup_facts.st_uid,
        "nlink": controller_cgroup_facts.st_nlink,
        "mode": stat.S_IMODE(controller_cgroup_facts.st_mode),
    }
    ledger_payload = {
        "restart_count": 0,
        "child": controller_identity,
        "stdout": str(launch_root / "controller.stdout.log"),
        "stderr": str(launch_root / "controller.stderr.log"),
        "cgroup": controller_cgroup_identity,
    }
    ledger_row = {
        "schema": "epyc.autokernel.discovery_supervisor_ledger.v2",
        "sequence": 1,
        "previous_sha256": None,
        "written_at": "2026-08-20T00:00:00Z",
        "event": "child_started",
        "payload": ledger_payload,
    }
    ledger_row["record_sha256"] = E.schemas.content_hash(ledger_row)
    ledger_path = launch_root / "death-ledger.jsonl"
    ledger_path.write_text(json.dumps(ledger_row, sort_keys=True, separators=(",", ":")) + "\n")
    ledger_path.chmod(0o600)
    spec_stat = spec_path.stat()
    ledger_stat = ledger_path.stat()
    authority = {
        "schema": "epyc.autokernel.supervised_build_authority.v2",
        "launch_spec": {
            "path": str(spec_path),
            "sha256": sha(spec_path.read_bytes()),
            "device": spec_stat.st_dev,
            "inode": spec_stat.st_ino,
            "uid": spec_stat.st_uid,
            "mode": 0o600,
            "nlink": spec_stat.st_nlink,
        },
        "death_ledger": {
            "path": str(ledger_path),
            "device": ledger_stat.st_dev,
            "inode": ledger_stat.st_ino,
            "uid": ledger_stat.st_uid,
            "mode": 0o600,
            "nlink": ledger_stat.st_nlink,
        },
        "spec_sha256": spec_sha,
        "deployment_config_canonical_sha256": sha(config_raw),
        "deployment_config_semantic_sha256": semantic_sha256,
        "supervisor": common_process,
        "controller": controller_identity,
        "ledger_child_started_record_sha256": ledger_row["record_sha256"],
    }
    permit = {
        "operation_key": "1" * 64,
        "instrument_branch": "measurement-instrument",
        "deployment_config_canonical_sha256": sha(config_raw),
        "deployment_config_semantic_sha256": semantic_sha256,
        "supervised_build_authority": authority,
    }
    production_before = (
        git(production, "rev-parse", "HEAD"),
        git(production, "status", "--porcelain"),
        source.read_bytes(),
    )
    return mock.Mock(
        root=root,
        production=production,
        instrument=instrument,
        instrument_commit=instrument_commit,
        source=source,
        production_before=production_before,
        builder=builder,
        candidate=candidate,
        permit=permit,
        calls=calls,
        sandbox_roots=sandbox_roots,
        run_build=run_build,
        probe_results=probe_results,
        canonical_sha256=sha(config_raw),
        semantic_sha256=semantic_sha256,
    )


def split_verifier(root: Path):
    return _FakeSplitRuntime(Path(root))


def invoke_build(fixture, permit=None):
    with (
        mock.patch.object(S.worktree, "run_build", side_effect=fixture.run_build),
        mock.patch.object(
            S.split_runtime_verifier, "verify_split_runtime", side_effect=split_verifier
        ),
    ):
        return fixture.builder.build(fixture.candidate, object(), permit or fixture.permit)
