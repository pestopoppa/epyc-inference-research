"""Trusted concrete deployment materializer for governed GPU source discovery.

The JSON configuration merely selects IDs.  This module is the one static
bridge from those IDs to typed, registered Python construction seams.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import argparse
import contextlib
import hashlib
import json
import os
import re
import stat
import subprocess
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping

from .. import schemas, source_candidate
from .. import hypothesis_portfolio
from ..execution import inference_window, device_sampler, t0_provider, worktree
from ..execution import cpu_region_claim
from ..execution import instrument_integrity
from ..evaluator import integrity
from ..production_identity import BACKEND_BUILD_DIRS
from ..resource import device_claim
from . import build_recipe
from . import build_store_lookup
from . import discovery_controller as controller
from . import discovery_deployment as deployment
from . import gpu_source_adapter
from . import gpu_source_evidence as evidence
from . import gpu_load_admission
from . import gpu_residency_sampler
from . import codex_container_actor
from . import claude_fable5_critic_actor
from . import discovery_telemetry
from . import discovery_static_registry
from . import discovery_supervisor
from . import discovery_supervisor_secure
from . import gpu_source_proofs
from . import admissibility_policy
from scripts.benchmark import autokernel_gpu_discovery_beliefs

# Env overrides (default unchanged): let a slot pin the GPU leg to its own NUMA node.
_PROFILE_CPU_LIST = os.environ.get("AK_GPU_PROFILE_CPUS", "184-191")
_RUNTIME_CPU_LIST = os.environ.get("AK_GPU_RUNTIME_CPUS", "184-191")


class DeploymentFactoryError(RuntimeError):
    pass
_MI210_KFD_PROCS = Path("/sys/class/kfd/kfd/proc")
_ALLOWED_ENV = frozenset({"PATH", "HOME", "CODEX_HOME", "HTTPS_PROXY", "HTTP_PROXY",
                          "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR"})
_SUPERVISED_BUILD_AUTHORITY: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class EnvironmentProfile:
    values: Mapping[str, str]
    def __post_init__(self) -> None:
        if not self.values or any(not isinstance(key, str) or not key or not isinstance(value, str)
                                  for key, value in self.values.items()):
            raise DeploymentFactoryError("environment profile must be an exact string mapping")
        if set(self.values) - _ALLOWED_ENV:
            raise DeploymentFactoryError("environment profile contains a non-allowlisted key")


@dataclass(frozen=True)
class SourceBuilderBinding:
    build: Callable[[controller.PlannedCandidate, Any, Mapping[str, Any]], controller.GpuSourceBuild]

@dataclass(frozen=True)
class EvidencePlanBinding:
    build: Callable[[controller.PlannedCandidate, controller.GpuSourceBuild,
                     "ExperimentTemplate", int], evidence.GpuSourceEvidencePlan]

@dataclass(frozen=True)
class RunnerArgsBinding:
    build: Callable[[controller.PlannedCandidate, controller.GpuSourceBuild, Mapping[str, Any]], Any]


@dataclass(frozen=True)
class ExperimentTemplate:
    """Reviewed intent selector; it owns test/dispatch semantics, never actors."""
    template_id: str
    target_surface: str
    target_symbol: str
    correctness_id: str
    dispatch_id: str
    dispatch: evidence.DispatchContract
    allowed_files: frozenset[str]
    allowed_symbols: Mapping[str, frozenset[str]]
    semantics: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.allowed_files or set(self.allowed_symbols) != set(self.allowed_files):
            raise DeploymentFactoryError("experiment template requires exact reviewed files/symbols")
        if any(Path(path).suffix not in _GPU_KERNEL_EXTENSIONS or not symbols
               or "<file-scope>" in symbols for path, symbols in self.allowed_symbols.items()):
            raise DeploymentFactoryError("experiment template includes an unsafe kernel scope")
        object.__setattr__(self, "allowed_symbols", MappingProxyType(
            {path: frozenset(symbols) for path, symbols in self.allowed_symbols.items()}))
        object.__setattr__(self, "semantics", MappingProxyType(
            json.loads(json.dumps(dict(self.semantics), sort_keys=True,
                                  ensure_ascii=False, allow_nan=False))))

    def matches(self, intent: controller.GpuSourceExperimentIntent) -> bool:
        return ((self.template_id, self.target_surface,
                 self.correctness_id, self.dispatch_id) == (
                    intent.template_id, intent.target_surface,
                    intent.correctness_id, intent.dispatch_id)
                and any(intent.target_symbol in symbols
                        for symbols in self.allowed_symbols.values()))

    def bind_dispatch(self, intent: controller.GpuSourceExperimentIntent) -> evidence.DispatchContract:
        """Derive an internal escaped matcher from planner literals and reviewed bounds."""
        if not self.matches(intent):
            raise DeploymentFactoryError("dispatch intent does not select this reviewed template")
        expected_rows = intent.expected_dispatch
        bounds = self.semantics.get("dispatch_bounds", {})
        if not isinstance(bounds, Mapping):
            raise DeploymentFactoryError("template dispatch bounds are malformed")
        markers = bounds.get("kernel_name_fragments")
        if (not isinstance(markers, list) or not markers
                or not all(isinstance(value, str) and value for value in markers)):
            raise DeploymentFactoryError("template kernel literal markers are malformed")
        variants = self.semantics.get("candidate_dispatch_variants")
        if variants is not None:
            # The only topology-changing template is the reviewed odd-GQA7
            # pair+tail strategy.  The planner still has to bind the one exact
            # observed anchor row, but it never authors the candidate route,
            # call count, or geometry.  Those are derived here from the sealed
            # 7 = 3*2 + 1 partition contract.
            if (self.template_id != "cuda-fattn-tile-v1"
                    or not isinstance(variants, Mapping)
                    or set(variants) != {"gqa7_bulk_pairs", "gqa7_scalar_tail"}
                    or len(expected_rows) != 1
                    or len(self.dispatch.anchor_exact) != 1):
                raise DeploymentFactoryError(
                    "candidate dispatch variants are outside reviewed GQA7 authority")
            expected = expected_rows[0]
            anchor = self.dispatch.anchor_exact[0]
            if (expected.route_id != anchor.signature
                    or (expected.calls, expected.grid, expected.workgroup,
                        expected.lds_bytes) !=
                       (anchor.calls, anchor.grid, anchor.workgroup,
                        anchor.lds_bytes)
                    or re.fullmatch(anchor.kernel_pattern,
                                    expected.kernel_name) is None):
                raise DeploymentFactoryError(
                    "GQA7 planner dispatch differs from reviewed anchor authority")
            old = "<64, 64, 2, 1, false>"
            new = "<64, 64, 1, 2, false>"
            if expected.kernel_name.count(old) != 1:
                raise DeploymentFactoryError(
                    "GQA7 anchor kernel literal cannot derive reviewed bulk route")
            bulk_name = expected.kernel_name.replace(old, new)
            derived = {
                "gqa7_bulk_pairs": (bulk_name, anchor.grid * 3 // 7, 2),
                "gqa7_scalar_tail": (expected.kernel_name,
                                      anchor.grid // 7, 1),
            }
            if anchor.grid % 7:
                raise DeploymentFactoryError(
                    "GQA7 anchor grid cannot be partitioned into 3 pairs plus tail")
            candidate = []
            for name in ("gqa7_bulk_pairs", "gqa7_scalar_tail"):
                row = variants[name]
                raw_name, grid, ncols2 = derived[name]
                expected_row = {
                    "kernel_name": raw_name.split("(", 1)[0],
                    "calls": anchor.calls,
                    "grid": grid,
                    "workgroup": anchor.workgroup,
                    "lds_bytes": anchor.lds_bytes,
                    "gqa_ratio": 7,
                    "head_size": 64,
                    "ncols2": ncols2,
                }
                if any(row.get(key) != value
                       for key, value in expected_row.items()):
                    raise DeploymentFactoryError(
                        "GQA7 candidate variant differs from relational authority")
                candidate.append(evidence.ExactDispatch(
                    signature=f"{self.template_id}.candidate.{name}",
                    kernel_pattern="^" + re.escape(raw_name) + "$",
                    calls=anchor.calls, grid=grid,
                    workgroup=anchor.workgroup, lds_bytes=anchor.lds_bytes,
                    blocks_per_call=grid // anchor.workgroup))
            return evidence.DispatchContract(
                candidate_exact=tuple(candidate),
                anchor_exact=self.dispatch.anchor_exact,
                candidate_forbidden=self.dispatch.candidate_forbidden,
                anchor_forbidden=self.dispatch.anchor_forbidden,
                invariants=self.dispatch.invariants)
        candidate = []
        selected_anchors: list[evidence.ExactDispatch] = []
        for index, expected in enumerate(expected_rows):
            anchor = {row.signature: row for row in self.dispatch.anchor_exact}.get(
                expected.route_id)
            if (anchor is None or (anchor.calls, anchor.grid, anchor.workgroup,
                                   anchor.lds_bytes) != (
                    expected.calls, expected.grid, expected.workgroup,
                    expected.lds_bytes)):
                raise DeploymentFactoryError(
                    "planner dispatch route differs from reviewed anchor authority")
            for key, value in (("calls", expected.calls), ("grid", expected.grid),
                               ("workgroup", expected.workgroup), ("lds_bytes", expected.lds_bytes)):
                limit = bounds.get(key)
                if (not isinstance(limit, list) or len(limit) != 2
                        or not all(isinstance(item, int) for item in limit)
                        or not limit[0] <= value <= limit[1]):
                    raise DeploymentFactoryError(f"planner dispatch {key} exceeds reviewed template bounds")
            if not any(marker in expected.kernel_name for marker in markers):
                raise DeploymentFactoryError("planner kernel literal is outside reviewed template families")
            if expected.grid % expected.workgroup:
                raise DeploymentFactoryError("planner dispatch grid must be an exact workgroup multiple")
            candidate.append(evidence.ExactDispatch(
                signature=f"{expected.route_id}.candidate",
                kernel_pattern="^" + re.escape(expected.kernel_name) + "$",
                calls=expected.calls, grid=expected.grid, workgroup=expected.workgroup,
                lds_bytes=expected.lds_bytes,
                blocks_per_call=expected.grid // expected.workgroup))
            selected_anchors.append(anchor)
        selected_signatures = {row.signature for row in selected_anchors}
        structural_only = tuple(evidence.InvariantDispatch(
            signature=f"{row.signature}.structural",
            kernel_pattern=row.kernel_pattern)
            for row in self.dispatch.anchor_exact
            if row.signature not in selected_signatures)
        return evidence.DispatchContract(candidate_exact=tuple(candidate),
            anchor_exact=tuple(selected_anchors),
            candidate_forbidden=self.dispatch.candidate_forbidden,
            anchor_forbidden=self.dispatch.anchor_forbidden,
            invariants=(*self.dispatch.invariants, *structural_only))


@dataclass(frozen=True)
class ExperimentTemplateRegistry:
    version: str
    registry_sha256: str
    templates: Mapping[str, ExperimentTemplate]

    def __post_init__(self) -> None:
        if (not self.version or not self.templates or set(self.templates) != {
                    template.template_id for template in self.templates.values()
                    if isinstance(template, ExperimentTemplate)}):
            raise DeploymentFactoryError("experiment template registry version/hash is invalid")
        frozen_templates = MappingProxyType(dict(self.templates))
        object.__setattr__(self, "templates", frozen_templates)
        body = {"version": self.version, "templates": {
            key: {"template_id": value.template_id, "target_surface": value.target_surface,
                  "target_symbol": value.target_symbol, "correctness_id": value.correctness_id,
                  "dispatch_id": value.dispatch_id,
                  "allowed_files": sorted(value.allowed_files),
                  "allowed_symbols": {path: sorted(symbols) for path, symbols in value.allowed_symbols.items()},
                  "semantics": dict(value.semantics),
                  "dispatch": {"candidate_exact": [vars(row) for row in value.dispatch.candidate_exact],
                               "anchor_exact": [vars(row) for row in value.dispatch.anchor_exact],
                               "candidate_forbidden": [vars(row) for row in value.dispatch.candidate_forbidden],
                               "anchor_forbidden": [vars(row) for row in value.dispatch.anchor_forbidden],
                               "invariants": [vars(row) for row in value.dispatch.invariants]}}
            for key, value in sorted(self.templates.items())}}
        expected = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                            ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        if self.registry_sha256 != expected:
            raise DeploymentFactoryError("experiment template registry content hash mismatch")

    def resolve(self, intent: controller.GpuSourceExperimentIntent | None) -> ExperimentTemplate:
        if intent is None:
            raise DeploymentFactoryError("GPU source candidate lacks a typed experiment intent")
        template = self.templates.get(intent.template_id)
        if not isinstance(template, ExperimentTemplate) or not template.matches(intent):
            raise DeploymentFactoryError("candidate intent is not an exact reviewed experiment template")
        return template

@dataclass(frozen=True)
class InferenceWindowLeaseBinding:
    mode: str = "allowed_discovery_noise"
    def make(self, config: deployment.DiscoveryDeployment, *, claim_journal: Any,
             claim_acquirer: Callable[..., Any],
             claim_verifier: Callable[[Mapping[str, Any]], object]) -> "GpuDiscoveryLease":
        if self.mode != "allowed_discovery_noise":
            raise DeploymentFactoryError("GPU discovery lease may only admit allowed discovery noise")
        return GpuDiscoveryLease(
            config=config, mode=self.mode, claim_journal=claim_journal,
            claim_acquirer=claim_acquirer, claim_verifier=claim_verifier)

@dataclass(frozen=True)
class ProductionSnapshotBinding:
    root: Path
    files: tuple[evidence.BoundInputFile, ...]
    runtime_semantics: Mapping[str, Any]
    runtime_semantics_sha256: str
    def __post_init__(self) -> None:
        if (not self.root.is_absolute() or not self.files
                or not all(isinstance(item, evidence.BoundInputFile) for item in self.files)):
            raise DeploymentFactoryError("production snapshot must contain typed frozen artifacts")
        frozen = json.loads(json.dumps(dict(self.runtime_semantics), sort_keys=True))
        if schemas.content_hash(frozen) != self.runtime_semantics_sha256:
            raise DeploymentFactoryError("production runtime closure semantic hash mismatch")
        object.__setattr__(self, "runtime_semantics", MappingProxyType(frozen))

    def revalidate(self) -> None:
        current = _production_runtime_snapshot(self.root)[1]
        if (current != dict(self.runtime_semantics)
                or schemas.content_hash(current) != self.runtime_semantics_sha256):
            raise DeploymentFactoryError("frozen production runtime closure changed")


@dataclass(frozen=True)
class StaticDeploymentGraph:
    """Fully constructed trusted graph plus its durable validation receipt."""
    config: deployment.DiscoveryDeployment
    adapters: Mapping[str, Any]
    registry_ids: Mapping[str, str]
    graph_receipt: Path
    graph_sha256: str


def _execution_module_sources() -> dict[str, tuple[str, Path]]:
    """Return stable repo-logical names plus this process's physical sources."""
    paths = {
        "deployment_factory": Path(__file__),
        "discovery_controller": Path(controller.__file__),
        "hypotheses": Path(controller.hypotheses.__file__),
        "do_not_repeat": Path(controller.do_not_repeat.__file__),
        "discovery_telemetry": Path(discovery_telemetry.__file__),
        "gpu_discovery_runner": Path(controller.gpu_discovery.__file__),
        "gpu_source_adapter": Path(gpu_source_adapter.__file__),
        "discovery_static_registry": Path(discovery_static_registry.__file__),
        "discovery_supervisor": Path(discovery_supervisor.__file__),
        "discovery_supervisor_secure": Path(discovery_supervisor_secure.__file__),
        "discovery_deployment": Path(deployment.__file__),
        "gpu_load_admission": Path(gpu_load_admission.__file__),
        "split_runtime_verifier": Path(
            controller.gpu_discovery.split_runtime_verifier.__file__),
        "inference_window": Path(inference_window.__file__),
        "cpu_region_claim": Path(cpu_region_claim.__file__),
        "worktree": Path(worktree.__file__),
        "source_candidate": Path(source_candidate.__file__),
        "instrument_integrity": Path(instrument_integrity.__file__),
        "t0_provider": Path(t0_provider.__file__),
        "evaluator_integrity": Path(integrity.__file__),
        "c6_reward_integrity": Path(controller.c6_reward_integrity.__file__),
        "hawkeye_measurement": Path(controller.hawkeye_measurement.__file__),
        "gpu_source_evidence": Path(evidence.__file__),
        "gpu_source_proofs": Path(gpu_source_proofs.__file__),
        "gpu_discovery_beliefs": Path(autokernel_gpu_discovery_beliefs.__file__),
        "device_claim": Path(device_claim.__file__),
        "device_sampler": Path(device_sampler.__file__),
        "gpu_residency_sampler": Path(gpu_residency_sampler.__file__),
        "codex_container_actor": Path(codex_container_actor.__file__),
        "claude_fable5_critic_actor": Path(claude_fable5_critic_actor.__file__),
        "hypothesis_portfolio": Path(hypothesis_portfolio.__file__),
    }
    if set(paths) != set(discovery_supervisor.GRAPH_EXECUTION_MODULES):
        raise DeploymentFactoryError("execution module role closure changed")
    return {
        name: (discovery_supervisor.GRAPH_EXECUTION_MODULES[name], path)
        for name, path in paths.items()
    }


def _runtime_module_file(logical_path: str, path: Path, label: str) -> dict[str, Any]:
    """Bind this process's source object without putting its location in the graph."""
    absolute = Path(os.path.abspath(path))
    try:
        before = absolute.lstat()
    except OSError as exc:
        raise DeploymentFactoryError(f"{label} runtime module path is unavailable") from exc
    if (not stat.S_ISREG(before.st_mode) or absolute.is_symlink()
            or before.st_nlink != 1):
        raise DeploymentFactoryError(
            f"{label} runtime module must be a single-link regular non-symlink file")
    digest = _digest_regular(absolute, label)
    try:
        after = absolute.lstat()
    except OSError as exc:
        raise DeploymentFactoryError(f"{label} runtime module path changed") from exc
    stable = ("st_dev", "st_ino", "st_uid", "st_nlink", "st_mode",
              "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(getattr(before, key) != getattr(after, key) for key in stable):
        raise DeploymentFactoryError(f"{label} runtime module object changed")
    return {
        "logical_path": logical_path,
        "path": str(absolute),
        "sha256": digest,
        "dev": after.st_dev,
        "ino": after.st_ino,
        "uid": after.st_uid,
        "mode": stat.S_IMODE(after.st_mode),
        "nlink": after.st_nlink,
        "size": after.st_size,
        "mtime_ns": after.st_mtime_ns,
        "ctime_ns": after.st_ctime_ns,
    }


def _execution_module_runtime_provenance() -> dict[str, dict[str, Any]]:
    return {
        name: _runtime_module_file(logical_path, path, name)
        for name, (logical_path, path) in _execution_module_sources().items()
    }


def _execution_module_identity() -> dict[str, dict[str, str]]:
    runtime = _execution_module_runtime_provenance()
    return {
        name: {"logical_path": row["logical_path"], "sha256": row["sha256"]}
        for name, row in runtime.items()
    }


def _module_attestor(
        expected: Mapping[str, Mapping[str, str]],
        runtime_provenance: Mapping[str, Mapping[str, Any]] | None = None,
        ) -> Callable[[], None]:
    sealed = json.loads(json.dumps(dict(expected), sort_keys=True))
    sealed_runtime = json.loads(json.dumps(
        dict(runtime_provenance or _execution_module_runtime_provenance()),
        sort_keys=True))
    def attest() -> None:
        if _execution_module_identity() != sealed:
            raise DeploymentFactoryError("live execution module bytes changed after graph validation")
        if _execution_module_runtime_provenance() != sealed_runtime:
            raise DeploymentFactoryError(
                "live execution module runtime provenance changed after graph validation")
    return attest


_STATIC_IDS = MappingProxyType({
    "environment_profile": "sealed-codex",
    "source_builder": "gpu-source-v1",
    "evidence_plan": "reviewed-gpu-source-evidence-v1",
    "runner_args": "qwen05b-tg128",
    "experiment_template_registry": "gpu-source-templates-v2",
    "inference_window_lease": "mi210-window-v1",
    "production_snapshot": "llama-v9-artifacts",
})
_LOAD_PROFILE_ID = "mi210-qwen05b-tg128-fallback-only-v1"
_FALLBACK_ONLY_HEADROOM_SENTINEL = 1 << 60
_ROCPROF_V3_SDK = Path("/mnt/raid0/llm/tools/rocprofiler-sdk-6.2.0-66/opt/rocm-6.2.0")
_ROCPROF_V3 = _ROCPROF_V3_SDK / "bin/rocprofv3"
_ROCPROF_V3_SHA256 = "c753449eb635ecb4d8be794e8b66439b200b252c157555920d260df5cbac767a"
_ROCPROF_V3_PACKAGE = Path(
    "/mnt/raid0/llm/tools/rocprofiler-sdk-6.2.0-66/"
    "rocprofiler-sdk_0.4.0-66~20.04_amd64.deb")
_ROCPROF_V3_PACKAGE_SHA256 = "e22b4f30a45c18b9e90fe1abd032c102e1c706d119084d1ca8a48bcd5a1f7baa"
_ROCPROF_V3_PYTHON = evidence.ROCPROF_V3_PYTHON
_ROCPROF_V3_PYTHON_SHA256 = "dc9c6efba6e3583b8a2570140928b5278d8d39858dfcfe3792ca39daba7e045f"
_ROCPROF_V3_SDK_LIB = _ROCPROF_V3_SDK / "lib/librocprofiler-sdk.so.0.4.0"
_ROCPROF_V3_SDK_LIB_SHA256 = "44d8548b9e31c7ab4ecad3023878d9b9d8bcf62b69350ba3837c01270d45639c"
_ROCPROF_V3_TOOL_LIB = (
    _ROCPROF_V3_SDK / "lib/rocprofiler-sdk/librocprofiler-sdk-tool.so.0.4.0")
_ROCPROF_V3_TOOL_LIB_SHA256 = "5da10b776a105ab4dc013d5bbee606dd74855494224d4448c77e37dbcaa72670"
_ROCPROF_V3_OLD_LIB = Path(
    "/mnt/raid0/llm/tools/rocm-profilers-6.2/opt/rocm-6.2.0/lib")
_ROCPROF_V3_AQL_LIB = _ROCPROF_V3_OLD_LIB / "libhsa-amd-aqlprofile64.so.1.0.60200"
_ROCPROF_V3_AQL_LIB_SHA256 = "2b984d7f29b4477a80a056e4e343815592c4fa4b23623b8bd406ea04ae6797ed"
_ROCPROF_V3_PCI_LIB_DIR = Path(
    "/mnt/raid0/llm/tools/rocm-profilers-6.2/usr/lib/x86_64-linux-gnu")
_ROCPROF_V3_PCI_LIB = _ROCPROF_V3_PCI_LIB_DIR / "libpciaccess.so.0.11.1"
_ROCPROF_V3_PCI_LIB_SHA256 = "9b83c428c743cd3ce54a03d5eb6bc8879d272c2cee51e0b7094364ac8d8f7c8a"
_ROCPROF_V3_HSA_LIB = Path("/opt/rocm/lib/libhsa-runtime64.so.1.14.60200")
_ROCPROF_V3_HSA_LIB_SHA256 = "013887a0ee59a2a088c2b95875cae3f48d2d661b4a6badcaa0541f116619c068"
_ROCPROF_V3_REGISTER_LIB = Path("/opt/rocm/lib/librocprofiler-register.so.0.4.0")
_ROCPROF_V3_REGISTER_LIB_SHA256 = "4f095b333e6f4cb123f4ba2f59850304f51387a254acba89d457a6ff6a76dfc4"
_CORRECTNESS_SUITE_SEED = 2026081301
# C10 (2026-11-10): the instrument checkout must have the champion's tree CHECKED
# OUT, because the C6 harness compiles against its working-tree public headers and
# refuses when they differ from the instrument commit. The shared
# `llama.cpp-experimental` checkout sits on a v9 branch with local edits, so the
# instrument reads the clean detached C10 worktree (same repository, so
# `refs/heads/<_INSTRUMENT_BRANCH>` still resolves). It is a protected root: builds
# never write into it.
# C14 (2026-11-19): clean detached C14 worktree of the same repository.
_INSTRUMENT_PATH = Path("/mnt/raid0/llm/worktrees-cow/worktrees/s1-postv11-gpu-20261203")
# CH-3 (2026-08-27): the measurement instrument IS the champion.
#
# AutoKernel screens a candidate against this tree, so pointing it at the
# champion branch is what makes gains COMPOUND: each experiment must beat the
# accumulated state rather than re-deriving a delta against frozen production
# forever. No controller change was needed -- the anchor arm has always been
# built from the instrument, and _verify_instrument only requires the branch to
# be a descendant of the frozen production head (which the champion is, by
# construction, since Champion0 = production).
#
# Production remains the PROMOTION reference: a composed champion still has to
# earn its own T0/T1/T2 against the sealed production anchor before it means
# anything, which is the drift catcher for a chain of small unreplicated wins.
# RESEEDED 2026-09-22 at the v10 freeze. The branch above was promoted WHOLESALE
# into `production-consolidated-v10`, so the champion was re-cut from the new
# production tip and the retired name kept as the tag
# `retired/ak-champion-llama-cpp-0db32c06e3e5`.
#
# These two move TOGETHER and cannot be split: `_instrument_review_receipt`
# requires `refs/heads/<branch>` to resolve to exactly `_INSTRUMENT_COMMIT`, and
# the new branch is at `ffc1bac82`, not `270b48ed6`.
#
# The consequence to understand before reading further: the instrument IS
# production for this cycle, so the reviewed delta below is EMPTY. That is
# correct, and it is the whole point of the reset -- the champion's standing
# versus production is zero by construction until the first keep of the new
# cycle. See `_INSTRUMENT_DIFF_SHA256`.
_INSTRUMENT_BRANCH = "experimental/s1-postv11-gpu-20261203"
# REPINNED 2026-11-10 to champion C10 (operator decision: GPU discovery binds to
# the CHAMPION, not production). C10 = `7f1bd044b`, the C9 tip folded with its
# admitted keeps; it descends from production v10 `ffc1bac82`. Every constant
# below that was "EMPTY because instrument == production" is re-derived from the
# real v10..C10 delta, and the reviewed-target identity check now compares the
# instrument's bytes with THESE champion pins (production is recorded, not required
# to match).
# REPINNED 2026-11-19 to champion C14 `eee3da838` (operator 2026-11-10: GPU discovery binds to
# the CHAMPION; the champion branch advanced C10 -> C14 and rejected every C10 bundle).
# Delta `git diff --binary ffc1bac82..eee3da838`: 283 paths.
_INSTRUMENT_COMMIT = "076cfb5013ad6f948c9d2c2029a7618de44c5d55"

#: CH-2 champion seeding: the ratified production `llama-server` digests, per backend,
#: copied from the single source of truth `scripts/session/verify_llama_cpp.sh`
#: (EXPECTED_CPU_SERVER_SHA256 / EXPECTED_HIP_SERVER_SHA256). `champion_seed` refuses to
#: seed when a measured binary does not match, because anchoring Champion0 on an
#: unratified build would silently re-anchor every later comparison. Keys are the
#: `schemas.SOURCE_TREE_BY_BACKEND` backend names for llama.cpp.
_RATIFIED_PRODUCTION_SERVER_SHA256 = MappingProxyType({
    "llama_cpu": "8ebb1355593121a231735d7b58ad076f4539d2c5e3847fa09d2922fa8a980499",
    "llama_gpu": "21cfb750dc0ba4b3add0674fcb9dd061d77b3604ebf8e1d063ba0e2c51902feb",
})
# EMPTY DIFF, 2026-09-22. `sha256("")` -- `git diff --binary <prod>..<instrument>`
# produces no bytes because the instrument commit IS the production commit after
# the wholesale v10 promotion. Not a placeholder and not a disabled check: it is
# the exact digest `_instrument_review_receipt` will compute, and it will start
# differing again the moment the champion takes its first keep, at which point
# this constant and `_INSTRUMENT_DIFF_PATHS` are re-derived from the new tip.
# (Was `d17c66f6e...`, the v9-champion delta.)
# C10 (2026-11-10): `git diff --binary ffc1bac82..7f1bd044b`, 279 paths.
_INSTRUMENT_DIFF_SHA256 = (
    "b490951404dc72fbcde07dc075e4b236902f901decd94aa39f9b57c0cd455be5")  # v11 32a68f07a..S1 076cfb501
# REPINNED to v10's blob. This is the ONE reviewed blob whose bytes actually
# moved across the promotion (llama-bench.cpp, its README and the ready-continue
# contract are byte-identical at v10, so their constants below are unchanged):
# v10 carries upstream's new `test-backend-ops` cases for GGML_OP_MEAN_D1 and
# GGML_OP_MOE_TOPK_NORM. Was `7571a536b...` at the v9-era champion.
_INSTRUMENT_TEST_SOURCE_SHA256 = (
    "3d6cf125e8f2b5cb760ad58541f47fee1f543762dffc74fa66656e38a1a84801")  # promoted v11 32a68f07a blob, untouched by S1 076cfb501
_READY_CONTINUE_CONTRACT_SHA256 = "1411f5e81c1b0b3db6952523922c672d88a78aaff5945865c9ccc2b4fc5fd99f"
# CHANGED by the champion: MoE-Spec adds an 8-line env-var fallback so
# llama-bench (which has its own arg parser) can read --moe-spec-budget.
# The flag DEFAULTS TO 0 and is inert unless a role selects it. The
# correctness oracle test-backend-ops.cpp is UNCHANGED, which is the blob
# that matters for verdicts.
_INSTRUMENT_BENCH_SOURCE_SHA256 = "0c037dcc14d4ad44c4aa7c8a77173df441a9a269245c092824f1e39cd7483779"  # C10
_INSTRUMENT_BENCH_README_SHA256 = "6429015fe5025d35b65e6271520ea668267910f82922e618b27b80c909cec33f"
# EMPTY, 2026-09-22, for the same reason as `_INSTRUMENT_DIFF_SHA256`: the
# instrument commit IS the production commit, so `git diff --name-only` between
# them names nothing. `_instrument_review_receipt` compares the OBSERVED path set
# against this one for equality, so an empty set here is an assertion ("the
# champion changes nothing yet"), not an absent check. The v9-era set -- the iqk
# sources, test-backend-ops, llama-bench, plus admitted members MoE-Spec
# c7c37a0d9 and DFlash2 2046c64e9 -- is in git history at the commit that
# retired it; it is all inside v10 now.
# C10 (2026-11-10): the v10..C10 path set is 279 names, so it is pinned as a
# digest -- sha256 of the sorted UTF-8 names joined by NUL -- plus its count;
# the receipt still records the full observed list.
# 2026-12-03: base is promoted v11 32a68f07a (FROZEN_PRODUCTION_HEAD), NOT v10 ffc1bac82;
# delta 32a68f07a..076cfb501 is the audited S1 wave: 16 paths.
_INSTRUMENT_DIFF_PATH_COUNT = 16  # v11 32a68f07a..S1 076cfb501
_INSTRUMENT_DIFF_PATHS_SHA256 = (
    "3bd4918f7c73744ac153987054fd0fc95a7808eaca93ec29f00dcb5e47f154e5")  # v11..076cfb501


def _diff_paths_digest(paths) -> str:
    return hashlib.sha256(b"\0".join(
        sorted(path.encode("utf-8") for path in paths))).hexdigest()
# REPINNED to v10, 2026-09-22, read-only from `ffc1bac82`. Six of the ten blobs
# moved with the promotion (fattn.cu, mmvq.cu, rope.cu, norm.cu, quantize.cu,
# vecdotq.cuh); fattn-common.cuh, fattn-tile.cu, fattn-tile.cuh and set-rows.cu
# are byte-identical across it.
#
# WHAT THIS CHECK IS: `_reviewed_actor_source` materialises each file FROM the
# instrument commit and refuses if it does not hash to the value here, so this
# manifest is a CONSISTENCY pin between the planner's reviewed-source package and
# the instrument it is generated against. Leaving v9 digests beside a v10
# instrument does not preserve a review — it asserts an equality that is false and
# hard-fails every deployment. Repinning restores the invariant the check exists
# for.
#
# WHAT IT IS NOT: a statement that anyone has READ the six files at v10. The FILE
# SET is unchanged and still the reviewed target set; the CONTENT of six of them
# advanced with the promotion. If the reviewed-source package is meant to carry a
# human reading of these bytes, that reading is outstanding and is tracked
# separately — it is not something a digest can record.
# REPINNED to C14 `eee3da838`, 2026-11-19 (fattn.cu, fattn-common.cuh and fattn-tile.cuh moved C10 -> C14;
# the other seven are byte-identical to C10). Earlier, C10 `7f1bd044b`, 2026-11-10: fattn.cu, fattn-common.cuh,
# fattn-tile.cuh, mmvq.cu, quantize.cu and vecdotq.cuh moved v10 -> C10; the other
# four are byte-identical to v10. Same caveat as above: a consistency pin, not a reading.
_TARGET_SOURCE_SHA256 = MappingProxyType({
    "ggml/src/ggml-cuda/fattn.cu": "3c403c9bcb77a227aa6a8dc157a3b02c8347fff53e77e957fe2a6600728f8d78",
    "ggml/src/ggml-cuda/fattn-common.cuh": "c859ccd98aa3a445a9294dea6b60eca3b08de3db6e6c87a0de98d538919c2a96",
    "ggml/src/ggml-cuda/fattn-tile.cu": "842288ef69eef396ab52e7510c77d748ec4e0ed62e3b91225ecf478c6a75ba0c",
    "ggml/src/ggml-cuda/fattn-tile.cuh": "f3596d8e8cc52c46e8dccd02906ae6d7312fe6fba73b44117338cb0f9af8f022",
    "ggml/src/ggml-cuda/mmvq.cu": "8b00ed8b00cd7daf9153a99399e0905a12adbc57e4e62e1bb72355177f31504f",
    "ggml/src/ggml-cuda/rope.cu": "075c85368b4b19537571df4a2a53374c83f7cacb32e2e856ecd934e894c3c771",
    "ggml/src/ggml-cuda/norm.cu": "7e83e94417f14bf3064af39675274432aa45ae4f0012135b685c93d50459bf35",
    "ggml/src/ggml-cuda/quantize.cu": "7eba1ab7d0263233ef28c4a1e57d86459e10cb852bccbd0409f60158630a5c9b",
    "ggml/src/ggml-cuda/set-rows.cu": "a8a04c15241d74357c0865b4640b6ddf1c2ae72d1df7042433376d4fb7e9762e",
    "ggml/src/ggml-cuda/vecdotq.cuh": "0889ba0cf1c877dd106c963c7401a461e510580874c1d798a8d2c74a3d86f3c1",
})
_SAFE_ACTOR_ENVIRONMENT = MappingProxyType({
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "HOME": "/home/node",
    "CODEX_HOME": "/home/node/.codex",
    "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt",
})
_SAFE_CRITIC_ENVIRONMENT = MappingProxyType({
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt",
})
# The screening workload. It must dispatch the kernels PRODUCTION dispatches:
# `workload_contract.verify_workload` censuses the tensor table on every
# `DiscoveryDeployment.revalidate()` and refuses anything that does not.
#
# SUPERSEDED 2026-08-28 -- Qwen2.5-Coder-0.5B-Q4_K_M.gguf. Despite the filename it is
# 132x Q5_0 and 12x Q4_K: n_embd=896 is not divisible by the 256-element K-quant
# superblock, so llama.cpp fell back silently and every screen for a month measured
# `mul_mat_vec_q<Q5_0>` -- a path production never dispatches. CH-6 measured the
# consequence: MMQ_MFMA OFF-vs-ON is +23.09% there and +0.50% on Qwen3.8-27B.
#
# Replacement census, read from the GGUF rather than the name: n_embd=1536
# (divisible), Q4_K x169, Q6_K x29 -- production's actual dispatch path, at ~1 GB.
# The model-root reorg moved the GGUF under its publisher directory (p7_3a missing_pinned_model).
_SITE_MODEL = Path(
    "/mnt/raid0/llm/models/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/"
    "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf")
_PROFILE_TRACE_RECEIPT = Path(
    "/mnt/raid0/llm/autokernel/screens/ak-gpu-qwen05b-tg128-rocprof-attribution-20260813/receipt.json")
_PROFILE_TRACE_RECEIPT_SHA256 = "20742be4a69abf5bb70c228660ff0629bf416ed4452c4f69b9765ef74a933cd8"
_PROFILE_TRACE_CSV = Path(
    "/mnt/raid0/llm/autokernel/screens/ak-gpu-qwen05b-tg128-rocprof-attribution-20260813/timestamps.csv")
_PROFILE_TRACE_CSV_SHA256 = "a11bc20a03dfd5ca157990c1766ebbb5edb70a5c036d73d85d806e4f39a222a8"
# REPINNED 2026-11-10 to the C10 champion decode trace (C6-C10-REPIN): row
# c10-c6-dispatch-reprofile-20261110-r2, same v13 anchor recipe (rocprofv3
# --kernel-trace, Qwen2.5-Coder-0.5B Q4_K_M tg128, -fa on, graphs off), store
# gpu-20261109-7f1bd044b-c10fold. The v13 2026-08-19 trace had drifted from v10
# itself: v10 already dispatches flash_attn_ext_vec (not flash_attn_tile) at decode,
# the 8-argument mul_mat_vec_q<> signature, Q8_0 at grid 16384/19447808 wg 512,
# rope_neox wg 256, rms_norm_f32<256, true, false, false> and quantize_q8_1_1d wg 64.
# RE-PINNED 2026-11-19 to the C14 eee3da838 decode trace (row ak-c14-c6-dispatch-reprofile-20261119-r2):
# every anchor tuple (calls, grid, workgroup, LDS) and the 60,054 row count and the agent CSV are
# byte-identical to C10; only the trace sha changed. C14 FLASH_ATTN_EXT corpus is 3339 supported cases.
# C10 additionally splits quantize_q8_1_1d into <false>/<true> instantiations.
_PROFILE_V3_TRACE_CSV = Path(
    "/mnt/raid0/llm/autokernel/diagnostics/"
    "c14-rocprofv3-anchor-tg128-20261119/raw/c14_kernel_trace.csv")
_PROFILE_V3_TRACE_CSV_SHA256 = "a93823a001595526f4d4bc130ea0d6f44d2afc09751d0a64424d4be9e866d32e"
_PROFILE_V3_TRACE_ROWS = 60_054
_PROFILE_V3_AGENT_CSV = _PROFILE_V3_TRACE_CSV.with_name("c14_agent_info.csv")
_PROFILE_V3_AGENT_CSV_SHA256 = "c0ab0a4b292919218f8d748024af16fc8edebf3879b51c52f4740913c50a786b"
# Re-sealed 2026-11-07 after review of f8167767a (MI210-port DNR + H4/H9 evidence) and
# a4e2201bf (isa_schedule validation only; existing fingerprints recomputed identical).
# Review: scripts/kernel_rnd/autokernel/evidence/portfolio-reseal-20261107-REVIEW.md
_PORTFOLIO_SEMANTIC_SHA256 = "936ae176e3a43597046a472bced3c8efec9943472bd064f00ec456bb080f36f2"
_PORTFOLIO_FILE_SHA256 = "13c560267ae1b67519e06657cc64770221a19cfd4f87aeebf2b76913d2c64556"
_PORTFOLIO_CONTRACT_SHA256 = "96f207733e5fc27a722763cf1b3c542f327eb70d41e04b9948aaec086b3facd4"
_SITE_WINDOW_LOCK = Path("/mnt/raid0/llm/tmp/model-call.lock")
_SITE_ACTOR_WRAPPER = Path(
    "/usr/local/share/npm-global/lib/node_modules/@openai/codex/bin/codex.js")
# The Claude critic wrapper must be an absolute NON-SYMLINK path (the critic
# actor refuses a symlink), so resolve the stable launcher to its current
# versioned target instead of a version literal.  The checked-in 2.1.231 pin
# was orphaned when Claude auto-updated (2.1.238/240/241 installed, 2.1.231
# gone), which made `initialize_static_deployment_bundle` — and therefore every
# new deployment — fail with FileNotFoundError.  Resolving the launcher tracks
# whatever version is installed at bundle-initialization time.
# The user-local install when present, else the container npm global (as loop/actors.py CLAUDE):
# a hardcoded local path made the factory refuse in a container without it.
_SITE_CRITIC_LOCAL = Path("/home/node/.local/bin/claude")
_SITE_CRITIC_WRAPPER = (_SITE_CRITIC_LOCAL if os.access(_SITE_CRITIC_LOCAL, os.X_OK)
                        else Path("/usr/local/share/npm-global/bin/claude")).resolve()
_SITE_CLAUDE_AUTH_ROOT = Path("/home/node/.claude")


def _digest_regular(path: Path, label: str) -> str:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise OSError("not a regular file")
        digest = hashlib.sha256()
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        after = os.fstat(fd)
        stable = ("st_dev", "st_ino", "st_uid", "st_nlink", "st_mode",
                  "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(getattr(before, key) != getattr(after, key) for key in stable):
            raise OSError("file changed while hashing")
    except OSError as exc:
        raise DeploymentFactoryError(
            f"{label} must be a stable regular non-symlink file") from exc
    finally:
        if "fd" in locals():
            os.close(fd)
    return digest.hexdigest()


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _validate_critic_auth_source() -> Mapping[str, Any]:
    """Validate the fixed private carrier without persisting secret bytes/hashes."""
    claude_fable5_critic_actor._credentials(_SITE_CLAUDE_AUTH_ROOT)
    carrier = _SITE_CLAUDE_AUTH_ROOT / ".credentials.json"
    status = carrier.stat()
    return MappingProxyType({
        "policy": claude_fable5_critic_actor.AUTH_STAGING_POLICY,
        "source_root": str(_SITE_CLAUDE_AUTH_ROOT),
        "carrier": carrier.name,
        "owner_uid": status.st_uid,
        "mode": format(status.st_mode & 0o777, "04o"),
        "secret_digest_persisted": False,
        "validated": True,
    })


def _atomic_bytes(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != raw:
            raise DeploymentFactoryError(f"bundle artifact already differs: {path}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _json_artifact(path: Path, value: Mapping[str, Any]) -> tuple[Path, str]:
    raw = (json.dumps(dict(value), sort_keys=True, indent=2) + "\n").encode()
    _atomic_bytes(path, raw)
    return path.resolve(), hashlib.sha256(raw).hexdigest()


def initialize_static_deployment_bundle(root: Path, *,
                                        autonomous_discovery: bool = False,
                                        c6_admission: bool = False) -> Path:
    """Emit the one reviewed site bundle; no caller supplies code or argv authority."""
    if not root.is_absolute() or root.is_symlink() or ".." in root.parts:
        raise DeploymentFactoryError("bundle root must be an absolute non-symlink path")
    root.mkdir(parents=True, exist_ok=True)
    config_dir = root / "config"
    for directory in (config_dir, root / "locks", root / "portfolio-evidence"):
        directory.mkdir(parents=True, exist_ok=True)
        directory.chmod(0o700)
    try:
        portfolio = hypothesis_portfolio.load(hypothesis_portfolio.DEFAULT_PORTFOLIO)
        hypothesis_portfolio.verify_evidence_files(portfolio)
    except hypothesis_portfolio.PortfolioError as exc:
        raise DeploymentFactoryError("checked-in hypothesis portfolio is not deployable") from exc
    if (portfolio.sha256 != _PORTFOLIO_SEMANTIC_SHA256
            or _digest_regular(hypothesis_portfolio.DEFAULT_PORTFOLIO,
                               "checked-in hypothesis portfolio")
            != _PORTFOLIO_FILE_SHA256):
        raise DeploymentFactoryError("checked-in hypothesis portfolio identity changed")
    portfolio_path = config_dir / "discovery-hypothesis-portfolio-v2.json"
    _atomic_bytes(portfolio_path, hypothesis_portfolio.DEFAULT_PORTFOLIO.read_bytes())
    portfolio_file_sha = _digest_regular(portfolio_path, "hypothesis portfolio")
    contract_source = hypothesis_portfolio.DEFAULT_PORTFOLIO.with_name(
        "HYPOTHESIS_PORTFOLIO_V2.md")
    contract_path = config_dir / "HYPOTHESIS_PORTFOLIO_V2.md"
    _atomic_bytes(contract_path, contract_source.read_bytes())
    contract_sha = _digest_regular(contract_path, "hypothesis portfolio contract")
    if contract_sha != _PORTFOLIO_CONTRACT_SHA256:
        raise DeploymentFactoryError("hypothesis portfolio contract identity changed")
    vendored_evidence: dict[str, dict[str, str]] = {}
    for row in portfolio.body["evidence"]:
        evidence_id = row["evidence_id"]
        target = root / "portfolio-evidence" / f"{evidence_id}.bin"
        raw = hypothesis_portfolio.read_evidence_bytes(
            row["path"], f"portfolio evidence {evidence_id}")
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise DeploymentFactoryError(f"portfolio evidence changed: {evidence_id}")
        _atomic_bytes(target, raw)
        target.chmod(0o400)
        vendored_evidence[evidence_id] = {
            "path": str(target.resolve()), "sha256": row["sha256"]}
    evidence_manifest = {
        "schema": deployment.EVIDENCE_MANIFEST_SCHEMA,
        "portfolio_sha256": portfolio.sha256,
        "evidence": vendored_evidence,
    }
    evidence_manifest["manifest_sha256"] = schemas.content_hash(evidence_manifest)
    evidence_manifest_path, evidence_manifest_file_sha = _json_artifact(
        config_dir / "hypothesis-evidence-manifest.json", evidence_manifest)
    model = _bound(_SITE_MODEL, "model")
    source_plan = _bound(
        Path(vendored_evidence["ev-source-plan-v1"]["path"]),
        "vendored_reviewed_source_plan")
    wrapper_path = _SITE_ACTOR_WRAPPER.resolve(strict=True)
    wrapper = _bound(wrapper_path, "actor_wrapper")
    critic_path = _SITE_CRITIC_WRAPPER.resolve(strict=True)
    critic = _bound(critic_path, "critic_wrapper")
    workload_path, workload_sha = _json_artifact(config_dir / "workload.json", {
        "schema": "epyc.autokernel.discovery_workload.v1", "workload": "decode_tg128",
        "prompt_tokens": 0, "generation_tokens": 128, "calls_per_arm": 9,
        "device_id": "mi210_0", "promotion_claim": False})
    runtime_path, runtime_sha = _json_artifact(config_dir / "runtime.json", {
        "schema": "epyc.autokernel.discovery_runtime.v1", "architecture": "gfx90a",
        "gpu_layers": 99, "flash_attention": True, "hip_graphs": True,
        "cpu_list": _RUNTIME_CPU_LIST, "threads": 8, "promotion_claim": False})
    _fallback_path, fallback_sha = _json_artifact(
        config_dir / "admission-fallback.json", {
            "schema": "epyc.autokernel.gpu_load_admission_fallback.v1",
            "authority": "fallback_only",
            "default_mode": "cold_serialized",
            "overlap_authority": False,
            "telemetry_source": None,
            "headroom_profile_evidence": None,
            "minimum_headroom_bytes_per_s": None,
            "sentinel_value": _FALLBACK_ONLY_HEADROOM_SENTINEL,
            "sentinel_semantics": (
                "deny guard required by the v2 profile shape; not a measured or "
                "reviewed bandwidth threshold"),
            "replacement_requirement": (
                "a new digest-bound site profile and genuine fresh telemetry source "
                "must be reviewed before cold_overlap can be enabled")})
    profile = {
        "profile_id": _LOAD_PROFILE_ID, "model_path": str(model.path),
        "model_sha256": model.sha256, "model_bytes": model.path.stat().st_size,
        "workload": "decode_tg128", "calls_per_arm": 9, "device_id": "mi210_0",
        "cold_load_host_bytes": model.path.stat().st_size,
        "worst_case_loads_per_interval": 18,
        "minimum_headroom_bytes_per_s": _FALLBACK_ONLY_HEADROOM_SENTINEL,
        "telemetry_max_age_ms": 5000, "evidence_sha256": fallback_sha}
    policy = {"schema": gpu_load_admission.POLICY_SCHEMA,
              "version": "mi210-discovery-fallback-only-v1", "profiles": [profile],
              "examples": [
                  {"id": "illustrative-future-fresh-headroom", "polarity": "positive",
                   "facts": {"profile_id": _LOAD_PROFILE_ID, "illustrative_only": True,
                             "genuine_fresh_telemetry": True,
                             "independently_reviewed_profile": True},
                   "missing": [], "mode": "cold_overlap",
                   "rationale": (
                       "illustrative only: a future digest-bound site profile plus genuine "
                       "fresh telemetry could authorize overlap; this bundle does not"),
                   "disqualifiers": [],
                   "counterfactual": "this fallback bundle always supplies no telemetry and serializes",
                   "evidence": [f"sha256:{fallback_sha}"]},
                  {"id": "qwen05b-unknown-headroom", "polarity": "negative",
                   "facts": {"profile_id": _LOAD_PROFILE_ID, "illustrative_only": True,
                             "telemetry_observed": False},
                   "missing": ["fresh_headroom_telemetry"], "mode": "cold_serialized",
                   "rationale": "fallback-only bundle has no bandwidth authority and must serialize",
                   "disqualifiers": ["telemetry_missing", "fallback_only_profile"],
                   "counterfactual": (
                       "replace this bundle with reviewed site evidence and a genuine fresh "
                       "telemetry source before overlap is eligible"),
                   "evidence": [f"sha256:{fallback_sha}"]}]}
    policy["policy_sha256"] = schemas.content_hash(policy)
    policy_path, policy_sha = _json_artifact(config_dir / "admission-policy.json", policy)
    # Only project shares stated exactly by the reviewed attribution receipt.  The
    # source plan records useful fattn/RoPE outcomes, but does not assign either
    # one an exact device-time share that can safely enter planner authority.
    source_rows = (
        ("mmvq", "ggml_cuda_op_mul_mat_vec_q", .274297, "ggml/src/ggml-cuda/mmvq.cu"),
        ("norm", "ggml_cuda_op_rms_norm", .1074, "ggml/src/ggml-cuda/norm.cu"))
    hotspots = []
    for surface, symbol, share, relative in source_rows:
        path = deployment.FROZEN_PRODUCTION_PATH / relative
        text_body = path.read_text(encoding="utf-8")
        line = next((line.strip() for line in text_body.splitlines() if symbol in line), None)
        if not line:
            raise DeploymentFactoryError(f"reviewed planner symbol disappeared: {symbol}")
        hotspots.append({"surface": surface, "symbol": symbol, "share": share,
                         "source_path": str(path), "source_sha256": _digest_regular(path, relative),
                         "source_excerpt": line,
                         "source_excerpt_sha256": hashlib.sha256(line.encode()).hexdigest(),
                         "note": "projected verified source/hotspot fact; no resource authority"})
    templates = _template_registry()
    template_surfaces = _normalized_template_surfaces(templates, portfolio)
    portfolio_dispatch_authority = _portfolio_dispatch_authority(templates, portfolio)
    reviewed_source_body = {
        "schema": "epyc.autokernel.reviewed_source_package.v1",
        "instrument_commit": _INSTRUMENT_COMMIT,
        "files": [{"relative_path": path, "sha256": _TARGET_SOURCE_SHA256[path],
                   "workspace_path": f"reviewed-source/{path}"}
                  for path in sorted(_TARGET_SOURCE_SHA256)],
    }
    hypotheses = portfolio.hypotheses
    context = {"schema": deployment.PLANNER_CONTEXT_SCHEMA,
               "model_sha256": model.sha256, "workload_sha256": workload_sha,
               "runtime_config_sha256": runtime_sha,
               "profile_receipts": [{"path": str(source_plan.path), "sha256": source_plan.sha256}],
               "hotspots": hotspots,
               "source_constraints": {"template_registry": "gpu-source-templates-v2",
                                      "one_reviewed_file_per_candidate": True,
                                      "excluded_source_plan_fields": ["planner_posture", "current_execution",
                                                                       "max_overlap_bytes", "overlap_policy"]},
               "initial_strategies": [
                   "Do not repeat retired fattn single-column, Q5 four-wave, Q8 vec4, or RMS128 variants.",
                   "Explore a new literal dispatch-bound hypothesis in one reviewed template.",
                   "Treat prior RoPE64 and Q4_K one-wave results as DNR/top-K context, not promotion evidence."],
               "hypothesis_portfolio_sha256": portfolio.sha256,
               "eligible_hypotheses": _plain(portfolio.eligible_projection()),
               "do_not_repeat": _plain(portfolio.dnr_projection()),
               "incumbents": _plain([row for row in hypotheses
                                      if row["status"] == "candidate_incumbent"]),
               "ineligible_hypotheses": _plain([
                   row for row in hypotheses
                   if not row["current_bundle_eligibility"]["eligible"]]),
               "hypothesis_evidence_manifest_sha256": evidence_manifest["manifest_sha256"],
               "hypothesis_evidence": vendored_evidence,
               "reviewed_source_package_sha256": schemas.content_hash(reviewed_source_body),
               "template_registry_sha256": templates.registry_sha256,
               "template_surfaces_sha256": schemas.content_hash(template_surfaces),
               "template_surfaces": template_surfaces,
               "portfolio_dispatch_authority": portfolio_dispatch_authority,
               # AK-ADM-1: the typed admissibility_policies manifest is bound
               # by admissibility_policy_sha256 into the planner and critic context.
               **_admissibility_projection(portfolio)}
    context["context_sha256"] = schemas.content_hash(context)
    context_path, context_sha = _json_artifact(config_dir / "planner-context.json", context)
    for directory in (root / "state", root / "evidence", root / "operations", root / "builds"):
        if directory.exists() and (directory.is_symlink() or not directory.is_dir()):
            raise DeploymentFactoryError("bundle output root is not a regular directory")
    value = {"schema": deployment.SCHEMA,
             "production": {"path": str(deployment.FROZEN_PRODUCTION_PATH),
                            "branch": deployment.FROZEN_PRODUCTION_BRANCH,
                            "head": deployment.FROZEN_PRODUCTION_HEAD},
             "instrument": {"repo_path": str(_INSTRUMENT_PATH), "branch": _INSTRUMENT_BRANCH,
                            "commit": _INSTRUMENT_COMMIT,
                            "production_ancestor": deployment.FROZEN_PRODUCTION_HEAD},
             "controller": {"state_root": str(root / "state"),
                            "evidence_root": str(root / "evidence"),
                            "operations_root": str(root / "operations"),
                            "build_root": str(root / "builds"),
                            "max_iterations": (
                                _c6_bundle_max_iterations(portfolio, templates)
                                if c6_admission else 100),
                            "nomination_threshold": .03,
                            # Hybrid discovery: the sealed portfolio becomes a priority
                            # SEED once enabled, and the planner proposes thereafter.
                            "autonomous_discovery": bool(autonomous_discovery),
                            **({"c6_admission": True} if c6_admission else {})},
             "actors": {"wrapper_path": str(wrapper.path), "wrapper_sha256": wrapper.sha256,
                        "critic_path": str(critic.path), "critic_sha256": critic.sha256,
                        "environment_profile_id": _STATIC_IDS["environment_profile"]},
             "gpu": {"device_id": "mi210_0", "claim_timeout_s": 0,
                     "inference_window_lock": str(_SITE_WINDOW_LOCK),
                     "inference_window_lease_id": _STATIC_IDS["inference_window_lease"]},
             "immutable_inputs": {"model": {"path": str(model.path), "sha256": model.sha256},
                                  "workload": {"path": str(workload_path), "sha256": workload_sha},
                                  "runtime_config": {"path": str(runtime_path), "sha256": runtime_sha},
                                  "admission_policy": {"path": str(policy_path), "sha256": policy_sha},
                                  "hypothesis_portfolio": {"path": str(portfolio_path.resolve()),
                                                           "sha256": portfolio_file_sha},
                                  "hypothesis_evidence_manifest": {
                                      "path": str(evidence_manifest_path),
                                      "sha256": evidence_manifest_file_sha},
                                  "hypothesis_portfolio_contract": {
                                      "path": str(contract_path.resolve()),
                                      "sha256": contract_sha}},
             "planner_context": {"path": str(context_path), "sha256": context_sha},
             "source_plan": {"source_builder_id": _STATIC_IDS["source_builder"],
                             "evidence_plan_id": _STATIC_IDS["evidence_plan"],
                             "runner_args_id": _STATIC_IDS["runner_args"],
                             "experiment_template_registry_id": _STATIC_IDS["experiment_template_registry"],
                             "experiment_template_registry_sha256": static_template_registry_sha256(),
                             "production_snapshot_id": _STATIC_IDS["production_snapshot"]}}
    value["config_sha256"] = schemas.content_hash(value)
    deployment_path, _ = _json_artifact(config_dir / "deployment.json", value)
    return deployment_path


def _bound(path: Path, role: str) -> evidence.BoundInputFile:
    path = path.resolve(strict=True)
    return evidence.BoundInputFile(role=role, path=path,
                                   sha256=_digest_regular(path, role))


def _production_runtime_snapshot(root: Path) -> tuple[tuple[evidence.BoundInputFile, ...], dict[str, Any]]:
    """Bind CPU/HIP server+bench and their complete local runtime topology."""
    files: dict[Path, evidence.BoundInputFile] = {}
    semantics: dict[str, Any] = {"production_head": deployment.FROZEN_PRODUCTION_HEAD,
                                 "closures": {}}
    for backend in ("llama_cpu", "llama_gpu"):
        flavor = BACKEND_BUILD_DIRS[backend]
        required = frozenset({"libggml-hip.so.0"}) if backend == "llama_gpu" else frozenset()
        directory = root / flavor / "bin"
        todo = [directory / "llama-server", directory / "llama-bench",
                *(directory / name for name in required)]
        topology: dict[str, Any] = {}
        seen_names: set[str] = set()
        while todo:
            lexical = todo.pop()
            if lexical.name in seen_names:
                continue
            seen_names.add(lexical.name)
            if not lexical.exists():
                raise DeploymentFactoryError(f"production runtime closure lacks {lexical}")
            resolved = lexical.resolve(strict=True)
            files.setdefault(resolved, _bound(resolved, f"production-runtime:{flavor}:{lexical.name}"))
            completed = subprocess.run(("/usr/bin/readelf", "-dW", str(resolved)),
                                       check=False, stdin=subprocess.DEVNULL,
                                       capture_output=True, text=True)
            if completed.returncode:
                raise DeploymentFactoryError(f"cannot inspect production runtime object {resolved}")
            needed = sorted(re.findall(r"Shared library: \[(.+?)\]", completed.stdout))
            local = []
            for name in needed:
                target = directory / name
                if target.exists():
                    local.append(name)
                    todo.append(target)
            topology[lexical.name] = {
                "resolved_name": resolved.name,
                "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
                "needed_local": local,
                "symlink": os.readlink(lexical) if lexical.is_symlink() else None}
        if not required.issubset(seen_names):
            raise DeploymentFactoryError(f"{flavor} production runtime lacks its reviewed backend")
        semantics["closures"][flavor] = {
            "configuration": "cpu" if backend == "llama_cpu" else "rocm-gfx90a",
            "entrypoints": ["llama-bench", "llama-server"],
            "topology": topology}
    return tuple(files[path] for path in sorted(files)), semantics


def _checked_profiler_bound(path: Path, role: str, expected: str,
                            ) -> evidence.BoundInputFile:
    value = _bound(path, role)
    if value.sha256 != expected:
        raise DeploymentFactoryError(f"fixed rocprofv3 {role} digest changed")
    return value


def _rocprof_v3_policy(config: deployment.DiscoveryDeployment) -> tuple[
        evidence.BoundInputFile, ...]:
    """Seal the official SDK/package and every non-system mapped DSO."""
    python = _checked_profiler_bound(
        _ROCPROF_V3_PYTHON, "executable", _ROCPROF_V3_PYTHON_SHA256)
    wrapper = _checked_profiler_bound(
        _ROCPROF_V3, "profiler_wrapper", _ROCPROF_V3_SHA256)
    package = _checked_profiler_bound(
        _ROCPROF_V3_PACKAGE, "profiler_package", _ROCPROF_V3_PACKAGE_SHA256)
    mapped = (
        _checked_profiler_bound(
            _ROCPROF_V3_SDK_LIB, "profiler_sdk_library",
            _ROCPROF_V3_SDK_LIB_SHA256),
        _checked_profiler_bound(
            _ROCPROF_V3_TOOL_LIB, "profiler_sdk_tool_library",
            _ROCPROF_V3_TOOL_LIB_SHA256),
        _checked_profiler_bound(
            _ROCPROF_V3_AQL_LIB, "profiler_aqlprofile_library",
            _ROCPROF_V3_AQL_LIB_SHA256),
        _checked_profiler_bound(
            _ROCPROF_V3_HSA_LIB, "profiler_hsa_runtime_library",
            _ROCPROF_V3_HSA_LIB_SHA256),
        _checked_profiler_bound(
            _ROCPROF_V3_REGISTER_LIB, "profiler_register_library",
            _ROCPROF_V3_REGISTER_LIB_SHA256),
        _checked_profiler_bound(
            _ROCPROF_V3_PCI_LIB, "profiler_libpci_library",
            _ROCPROF_V3_PCI_LIB_SHA256),
    )
    root = config.operations_root / "config"
    root.mkdir(parents=True, exist_ok=True)
    manifests = []
    for role, prefix, name in (
        ("profiler_runtime_manifest", _ROCPROF_V3_SDK,
         "rocprofv3-sdk-closure.json"),
        ("profiler_aqlprofile_manifest", _ROCPROF_V3_OLD_LIB,
         "rocprofv3-aqlprofile-closure.json"),
        ("profiler_libpci_manifest", _ROCPROF_V3_PCI_LIB_DIR,
         "rocprofv3-libpci-closure.json"),
    ):
        try:
            snapshot = evidence.profiler_prefix_snapshot(prefix.resolve(strict=True))
        except (OSError, evidence.EvidenceProducerError) as exc:
            raise DeploymentFactoryError(
                f"cannot snapshot {role}") from exc
        path, digest = _json_artifact(root / name, snapshot)
        manifests.append(evidence.BoundInputFile(role, path, digest))
    return (python, wrapper, package, *manifests, *mapped)


def _template_registry() -> ExperimentTemplateRegistry:
    if (_digest_regular(_PROFILE_TRACE_RECEIPT, "reviewed profile receipt")
            != _PROFILE_TRACE_RECEIPT_SHA256
            or _digest_regular(_PROFILE_TRACE_CSV, "reviewed profile timestamp CSV")
            != _PROFILE_TRACE_CSV_SHA256
            or _digest_regular(_PROFILE_V3_TRACE_CSV, "reviewed v3 profile trace")
            != _PROFILE_V3_TRACE_CSV_SHA256
            or _digest_regular(_PROFILE_V3_AGENT_CSV, "reviewed v3 agent trace")
            != _PROFILE_V3_AGENT_CSV_SHA256):
        raise DeploymentFactoryError("reviewed real-trace template authority changed")
    # C10 decode trace (C6-C10-REPIN 2026-11-10); rows are
    # (pattern, calls, grid threads, workgroup threads, LDS rounded up to 512 B).
    mmvq_pattern = lambda type_id, flags: (
        rf"^void mul_mat_vec_q<\(ggml_type\){type_id}, 1, {flags}>\(.*\)$")
    mmvq_anchor = (
        (mmvq_pattern(6, "true, true, 0, false, false, false"), 6063, 57344, 128, 1024),
        (mmvq_pattern(6, "true, true, 0, false, false, false"), 4644, 8192, 128, 1024),
        (mmvq_pattern(6, "true, true, 0, false, false, false"), 3096, 311296, 128, 1024),
        (mmvq_pattern(6, "false, true, 0, false, false, false"), 129, 57344, 128, 512),
        (mmvq_pattern(12, "true, false, 0, false, true, false"), 1548, 114688, 128, 512),
        (mmvq_pattern(14, "true, false, 0, false, false, false"), 1548, 114688, 128, 512),
        (mmvq_pattern(8, "true, true, 0, false, false, true"), 1548, 16384, 512, 14336),
        (mmvq_pattern(8, "false, true, 0, false, false, true"), 129, 19447808, 512, 7168),
    )
    # Decode FA on v10 and C10 runs the VEC kernel; flash_attn_tile is not
    # dispatched by the tg128 workload at all (see _PROFILE_V3_TRACE_CSV note).
    fattn_tile_anchor = ((
        r"^void flash_attn_ext_vec<64, 1, \(ggml_type\)1, \(ggml_type\)1, false, false>\(.*\)$",
        3096, 7168, 128, 2560),)
    fattn_common_anchor = (*fattn_tile_anchor, (
        r"^void flash_attn_combine_results<64>\(.*\)$",
        3096, 896, 64, 512))
    quantize_anchor = (
        (r"^void quantize_q8_1_1d<false>\(.*\)$", 15609, 1024, 64, 0),
        (r"^void quantize_q8_1_1d<false>\(.*\)$", 1548, 5120, 64, 0),
        (r"^void quantize_q8_1_1d<true>\(.*\)$", 1548, 5120, 64, 0),
    )
    rope_anchor = (
        (r"^void rope_neox<true, false, float, __half>\(.*\)$",
         3096, 256, 256, 0),
        (r"^void rope_neox<true, false, float, float>\(.*\)$",
         3096, 1024, 256, 0),
    )
    norm_anchor = ((
        r"^void rms_norm_f32<256, true, false, false>\(.*\)$",
        6321, 256, 256, 512),)
    set_rows_anchor = ((
        r"^void k_set_rows<float, long, __half>\(.*\)$",
        3096, 256, 256, 0),)
    target_runtime_screen = {
        "stage_id": "target_runtime_graphs_on_screen",
        "workload": "decode_tg128",
        "hip_graphs": True,
        "paired": True,
        "decision_required": True,
        "exact_invocations": 1,
        "resume_without_repeat": True,
        "authority": (
            "whole-model reward direction only; graphs-off attribution remains "
            "a separate route/device-time receipt"),
    }
    decision_evidence = {
        "all_exact_routes_have_duration": True,
        "exact_attribution_gain_required": True,
        "target_runtime_graphs_on_gain_required": True,
        "combination": "conjunction",
        "direction": "lower_exact_duration_and_higher_throughput",
        "short_circuit_graphs_on_when_exact_nonpositive": True,
    }
    stage_fsm = {
        "stages": [
            "correctness", "candidate_attribution", "anchor_attribution",
            "measurement_graphs_off_screen",
            "target_runtime_graphs_on_screen"],
        "crash_after_test_points": [
            "correctness", "candidate_attribution", "anchor_attribution",
            "measurement_graphs_off_screen",
            "target_runtime_graphs_on_screen"],
        "completed_stage_policy": "revalidate_receipt_and_reuse",
        "first_incomplete_stage_policy": "execute_once",
        "reject_identity_drift": True,
        "attribution_arm_order_schedule": {
            "counterbalanced": True,
            "s1": ["candidate", "anchor"],
            "s2": ["anchor", "candidate"],
            "authority": "deployment+manifest keyed; S2 reverses S1",
        },
    }
    gqa7_candidate_variants = {
        "gqa7_bulk_pairs": {
            "kernel_name": "void flash_attn_tile<64, 64, 1, 2, false>",
            "calls": 3096, "grid": 3072, "workgroup": 64,
            "lds_bytes": 5120, "gqa_ratio": 7, "head_size": 64,
            "ncols2": 2,
        },
        "gqa7_scalar_tail": {
            "kernel_name": "void flash_attn_tile<64, 64, 2, 1, false>",
            "calls": 3096, "grid": 1024, "workgroup": 64,
            "lds_bytes": 5120, "gqa_ratio": 7, "head_size": 64,
            "ncols2": 1,
        },
    }
    gqa7_correctness_cases = [
        {"op": "FLASH_ATTN_EXT", "hsk": 64, "hsv": 64,
         "gqa_ratio": 7, "query_tokens": 1, "kv": 128,
         "mask": False, "expected_matches": 1,
         "params_pattern": r"^hsk=64,hsv=64,nh=2,nr23=\[7,1\],kv=128,nb=1,mask=0,"},
        {"op": "FLASH_ATTN_EXT", "hsk": 64, "hsv": 64,
         "gqa_ratio": 7, "query_tokens": 1, "kv": 512,
         "mask": True, "expected_matches": 1,
         "params_pattern": r"^hsk=64,hsv=64,nh=2,nr23=\[7,1\],kv=512,nb=1,mask=1,"},
        {"op": "FLASH_ATTN_EXT", "hsk": 64, "hsv": 64,
         "gqa_ratio": 7, "query_tokens": 1, "kv": 2048,
         "mask": True, "expected_matches": 1,
         "params_pattern": r"^hsk=64,hsv=64,nh=2,nr23=\[7,1\],kv=2048,nb=1,mask=1,"},
    ]
    families = (
        {"id": "cuda-fattn-v2", "path": "ggml/src/ggml-cuda/fattn.cu",
         "primary": "ggml_cuda_get_best_fattn_kernel",
         "symbols": ("ggml_cuda_get_best_fattn_kernel", "ggml_cuda_flash_attn_ext",
            "ggml_cuda_flash_attn_ext_vec", "ggml_cuda_flash_attn_ext_mma_f16",
            "ggml_cuda_flash_attn_ext_supported", "ggml_cuda_flash_attn_ext_get_alloc_size"),
         "markers": ("flash_attn_tile<", "flash_attn_vec<", "flash_attn_ext_vec<",
                     "flash_attn_combine_results<"),
         "op": "FLASH_ATTN_EXT", "cases": 3339, "anchor": fattn_tile_anchor,
         "replays": ({"trace": "VEC selector", "symbol": "ggml_cuda_get_best_fattn_kernel"},)},
        {"id": "cuda-fattn-tile-v1", "path": "ggml/src/ggml-cuda/fattn-tile.cuh",
         "primary": "ggml_cuda_fattn_tile_get_config_amd",
         "symbols": ("ggml_cuda_fattn_tile_get_config_amd", "ggml_cuda_fattn_tile_get_config_amd_rdna",
            "ggml_cuda_fattn_tile_get_config", "ggml_cuda_fattn_tile_get_nthreads",
            "ggml_cuda_fattn_tile_get_occupancy", "ggml_cuda_fattn_tile_get_nbatch_fa",
            "ggml_cuda_fattn_tile_get_nbatch_K", "flash_attn_tile_load_tile",
            "flash_attn_tile_iter_KQ", "flash_attn_tile_iter", "flash_attn_tile",
            "launch_fattn_tile_switch_ncols1", "launch_fattn_tile_switch_ncols2",
            "ggml_cuda_flash_attn_ext_tile_case", "ggml_cuda_flash_attn_ext_tile"),
         "markers": ("flash_attn_tile<", "flash_attn_ext_vec<"), "op": "FLASH_ATTN_EXT", "cases": 3339,
         "anchor": fattn_tile_anchor,
         "replays": ({"trace": "D64 Q1 TILE geometry", "symbol": "ggml_cuda_fattn_tile_get_config_amd"},)},
        {"id": "cuda-fattn-tile-entry-v1", "path": "ggml/src/ggml-cuda/fattn-tile.cu",
         "primary": "ggml_cuda_flash_attn_ext_tile", "symbols": ("ggml_cuda_flash_attn_ext_tile",),
         "markers": ("flash_attn_tile<", "flash_attn_ext_vec<"), "op": "FLASH_ATTN_EXT", "cases": 3339,
         "anchor": fattn_tile_anchor, "replays": ()},
        {"id": "cuda-fattn-common-v1", "path": "ggml/src/ggml-cuda/fattn-common.cuh",
         "primary": "launch_fattn",
         "symbols": ("ggml_cuda_flash_attn_ext_get_f16_extra_data", "vec_dot_fattn_vec_KQ_f16",
            "vec_dot_fattn_vec_KQ_bf16", "vec_dot_fattn_vec_KQ_q4_0", "vec_dot_fattn_vec_KQ_q4_1",
            "vec_dot_fattn_vec_KQ_q5_0", "vec_dot_fattn_vec_KQ_q5_1", "vec_dot_fattn_vec_KQ_q8_0",
            "quantize_q8_1_to_shared", "dequantize_V_f16", "dequantize_V_bf16", "dequantize_V_q4_0",
            "dequantize_V_q4_1", "dequantize_V_q5_0", "dequantize_V_q5_1", "dequantize_V_q8_0",
            "flash_attn_mask_to_KV_max", "flash_attn_stream_k_fixup_uniform",
            "flash_attn_stream_k_fixup_general", "flash_attn_combine_results", "launch_fattn"),
         "markers": ("flash_attn_tile<", "flash_attn_ext_vec<", "flash_attn_combine_results<"),
         "op": "FLASH_ATTN_EXT", "cases": 3339, "anchor": fattn_common_anchor, "replays": ()},
        {"id": "cuda-mmvq-v2", "path": "ggml/src/ggml-cuda/mmvq.cu",
         "primary": "ggml_cuda_op_mul_mat_vec_q",
         "symbols": ("ggml_cuda_op_mul_mat_vec_q", "ggml_cuda_mul_mat_vec_q",
            "mul_mat_vec_q_switch_type", "mul_mat_vec_q_switch_ncols_dst",
            "mul_mat_vec_q_moe_launch", "mul_mat_vec_q_switch_fusion",
            "mul_mat_vec_q8_0_prefetch_launch"),
         "markers": ("mul_mat_vec_q<",), "op": "MUL_MAT", "cases": 1699,
         "anchor": mmvq_anchor,
         "replays": tuple({"trace": f"{q} exact dispatch", "symbol": "mul_mat_vec_q_switch_type"}
                          for q in ("Q4_K", "Q5_0", "Q6_K"))},
        {"id": "cuda-vecdotq-v1", "path": "ggml/src/ggml-cuda/vecdotq.cuh",
         "primary": "vec_dot_q5_0_q8_1",
         "symbols": ("get_int_b1", "get_int_b2", "get_int_b4", "get_int_from_table_16", "unpack_ksigns",
            "vec_dot_q4_0_q8_1_impl", "vec_dot_q4_1_q8_1_impl", "vec_dot_q5_0_q8_1_impl",
            "vec_dot_q5_1_q8_1_impl", "vec_dot_q8_0_q8_1_impl", "vec_dot_q8_1_q8_1_impl",
            "vec_dot_q8_0_16_q8_1_impl", "vec_dot_mxfp4_q8_1", "vec_dot_nvfp4_q8_1",
            "vec_dot_q2_K_q8_1_impl_mmvq", "vec_dot_q2_K_q8_1_impl_mmq",
            "vec_dot_q3_K_q8_1_impl_mmvq", "vec_dot_q3_K_q8_1_impl_mmq",
            "vec_dot_q4_K_q8_1_impl_vmmq", "vec_dot_q4_K_q8_1_impl_mmq",
            "vec_dot_q5_K_q8_1_impl_vmmq", "vec_dot_q5_K_q8_1_impl_mmq",
            "vec_dot_q6_K_q8_1_impl_mmvq", "vec_dot_q6_K_q8_1_impl_mmq",
            "vec_dot_q1_0_q8_1", "vec_dot_q4_0_q8_1", "vec_dot_q4_1_q8_1",
            "vec_dot_q5_0_q8_1", "vec_dot_q5_1_q8_1", "vec_dot_q8_0_q8_1",
            "vec_dot_q2_K_q8_1", "vec_dot_q3_K_q8_1", "vec_dot_q4_K_q8_1",
            "vec_dot_q5_K_q8_1", "vec_dot_q6_K_q8_1", "vec_dot_iq2_xxs_q8_1",
            "vec_dot_iq2_xs_q8_1", "vec_dot_iq2_s_q8_1", "vec_dot_iq3_xxs_q8_1",
            "vec_dot_iq3_s_q8_1", "vec_dot_iq1_s_q8_1", "vec_dot_iq1_m_q8_1",
            "vec_dot_iq4_nl_q8_1", "vec_dot_iq4_xs_q8_1"),
         "markers": ("mul_mat_vec_q<",), "op": "MUL_MAT", "cases": 1699,
         "anchor": mmvq_anchor, "replays": (),
         "planner_target_exclusions": ({
             "kernel_pattern": mmvq_anchor[3][0], "calls": 129,
             "grid": 57344, "workgroup": 128, "lds_bytes": 512,
             "reason": "Q5 false/true tail is not the reviewed true/true dequant route"},)},
        {"id": "cuda-quantize-q8-v1", "path": "ggml/src/ggml-cuda/quantize.cu",
         "primary": "quantize_q8_1",
         "symbols": ("quantize_q8_1", "quantize_q8_1_1d", "quantize_mmq_nvfp4", "quantize_mmq_mxfp4",
            "quantize_mmq_q8_1", "quantize_row_q8_1_cuda", "quantize_mmq_q8_1_cuda",
            "quantize_scatter_mmq_q8_1_cuda", "quantize_scatter_mmq_fp4_cuda",
            "quantize_mmq_fp4_cuda"),
         "markers": ("quantize_q8_1",), "op": "MUL_MAT", "cases": 1699,
         "anchor": quantize_anchor,
         "replays": ({"trace": "Q8_1 block128 nonreplication", "symbol": "quantize_q8_1"},)},
        {"id": "cuda-rope-v2", "path": "ggml/src/ggml-cuda/rope.cu",
         "primary": "ggml_cuda_op_rope_impl",
         "symbols": ("ggml_cuda_op_rope_impl", "ggml_cuda_op_rope", "ggml_cuda_op_rope_back",
            "ggml_cuda_op_rope_fused", "rope_norm", "rope_neox", "rope_multi", "rope_vision",
            "rope_norm_cuda", "rope_neox_cuda", "rope_multi_cuda", "rope_vision_cuda"),
         "markers": ("rope_neox<",), "op": "ROPE", "cases": 428,
         "anchor": rope_anchor, "replays": ({"trace": "RoPE64 top-K", "symbol": "ggml_cuda_op_rope_impl"},)},
        {"id": "cuda-norm-v2", "path": "ggml/src/ggml-cuda/norm.cu",
         "primary": "ggml_cuda_op_rms_norm",
         "symbols": ("ggml_cuda_op_norm", "ggml_cuda_op_group_norm", "ggml_cuda_op_rms_norm",
            "ggml_cuda_op_rms_norm_fused", "ggml_cuda_op_rms_norm_fused_add",
            "ggml_cuda_op_rms_norm_back", "ggml_cuda_op_l2_norm", "norm_f32", "group_norm_f32",
            "rms_norm_f32", "rms_norm_back_f32", "l2_norm_f32", "norm_f32_cuda",
            "group_norm_f32_cuda", "rms_norm_f32_cuda", "rms_norm_mul_f32_cuda",
            "rms_norm_back_f32_cuda", "l2_norm_f32_cuda"),
         "markers": ("rms_norm_f32<",), "op": "RMS_NORM", "cases": 21,
         "anchor": norm_anchor, "replays": ({"trace": "RMS128 negative", "symbol": "ggml_cuda_op_rms_norm"},)},
        {"id": "cuda-set-rows-v1", "path": "ggml/src/ggml-cuda/set-rows.cu",
         "primary": "ggml_cuda_op_set_rows",
         "symbols": ("k_set_rows_quant", "set_rows_cuda_quant", "k_set_rows", "set_rows_cuda",
                     "ggml_cuda_op_set_rows"),
         "markers": ("k_set_rows<",), "op": "SET_ROWS", "cases": 159,
         "anchor": set_rows_anchor, "replays": ()},
    )
    templates = {}
    for family in families:
        template_id, path = family["id"], family["path"]
        anchor = tuple(evidence.ExactDispatch(
            signature=f"{template_id}.anchor.{index}", kernel_pattern=row[0],
            calls=row[1], grid=row[2], workgroup=row[3], lds_bytes=row[4],
            blocks_per_call=row[2] // row[3])
            for index, row in enumerate(family["anchor"]))
        templates[template_id] = ExperimentTemplate(
            template_id=template_id, target_surface="gpu_decode", target_symbol=family["primary"],
            correctness_id="backend-ops-hip-v1", dispatch_id="decode-tg128-rocprof-v3",
            dispatch=evidence.DispatchContract(candidate_exact=tuple(
                replace(row, signature=row.signature.replace(".anchor.", ".candidate-seed."))
                for row in anchor), anchor_exact=anchor),
            allowed_files=frozenset({path}),
            allowed_symbols={path: frozenset(family["symbols"])},
            semantics={"workload": "decode_tg128", "calls_per_arm": 9,
                       "load_admission_profile_id": _LOAD_PROFILE_ID,
                       "correctness_op": family["op"],
                       "expected_correctness_cases": family["cases"],
                       "suite_seed": _CORRECTNESS_SUITE_SEED,
                       "test_source_commit": _INSTRUMENT_COMMIT,
                       "test_source_sha256": _INSTRUMENT_TEST_SOURCE_SHA256,
                       "production_instrument_target_sha256": _TARGET_SOURCE_SHA256[path],
                       "profile_anchor_source": {
                           "receipt": str(_PROFILE_TRACE_RECEIPT),
                           "receipt_sha256": _PROFILE_TRACE_RECEIPT_SHA256,
                           "timestamp_csv": str(_PROFILE_TRACE_CSV),
                           "timestamp_csv_sha256": _PROFILE_TRACE_CSV_SHA256,
                           "v3_kernel_trace": str(_PROFILE_V3_TRACE_CSV),
                           "v3_kernel_trace_sha256": _PROFILE_V3_TRACE_CSV_SHA256,
                           "v3_agent_info": str(_PROFILE_V3_AGENT_CSV),
                           "v3_agent_info_sha256": _PROFILE_V3_AGENT_CSV_SHA256,
                           "cross_profiler_projection_sha256":
                               "8bf84656cd12eecf8e9881fd0f2b6f9f8da7e4485a0a668dcb08065e930fbc54"},
                       "manual_replay_traces": [dict(row, file=path) for row in family["replays"]],
                       "planner_target_exclusions": list(
                           family.get("planner_target_exclusions", ())),
                       "target_runtime_screen": target_runtime_screen,
                       "stage_fsm": stage_fsm,
                       "decision_evidence": decision_evidence,
                       **({"candidate_dispatch_variants": gqa7_candidate_variants,
                           "required_correctness_cases": gqa7_correctness_cases,
                           "correctness_invocations": [
                               {"invocation_id": "generic_flash_attn_ext",
                                "case_set": "generic_flash_attn_ext_v1",
                                "expected_cases": 2868,
                                "required_cases": [],
                                "environment_overrides": []},
                               {"invocation_id": "odd_gqa7_d64_q1",
                                "case_set": "odd_gqa7_d64_q1_v1",
                                "expected_cases": len(gqa7_correctness_cases),
                                "required_cases": gqa7_correctness_cases,
                                "environment_overrides": [[
                                    "AUTOKERNEL_CORRECTNESS_CASE_SET",
                                    "odd_gqa7_d64_q1_v1"]]},
                           ],
                           "candidate_dispatch_authority":
                               "derived_from_anchor_by_exact_7_equals_3x2_plus_1_partition"}
                          if template_id == "cuda-fattn-tile-v1" else {}),
                       "dispatch_bounds": {"calls": [1, 20000], "grid": [64, 16777216],
                                           "workgroup": [64, 1024], "lds_bytes": [0, 131072],
                                           "kernel_name_fragments": list(family["markers"])}})
    provisional = object.__new__(ExperimentTemplateRegistry)
    object.__setattr__(provisional, "version", "gpu-source-templates-v2")
    object.__setattr__(provisional, "templates", MappingProxyType(templates))
    body = {"version": "gpu-source-templates-v2", "templates": {
        key: {"template_id": value.template_id, "target_surface": value.target_surface,
              "target_symbol": value.target_symbol, "correctness_id": value.correctness_id,
              "dispatch_id": value.dispatch_id, "allowed_files": sorted(value.allowed_files),
              "allowed_symbols": {path: sorted(symbols) for path, symbols in value.allowed_symbols.items()},
              "semantics": dict(value.semantics),
              "dispatch": {"candidate_exact": [vars(row) for row in value.dispatch.candidate_exact],
                           "anchor_exact": [vars(row) for row in value.dispatch.anchor_exact],
                           "candidate_forbidden": [vars(row) for row in value.dispatch.candidate_forbidden],
                           "anchor_forbidden": [vars(row) for row in value.dispatch.anchor_forbidden],
                           "invariants": [vars(row) for row in value.dispatch.invariants]}}
        for key, value in sorted(templates.items())}}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    return ExperimentTemplateRegistry("gpu-source-templates-v2", digest, templates)


def _reviewed_source_package(
        config: deployment.DiscoveryDeployment,
        templates: ExperimentTemplateRegistry) -> controller.ReviewedSourcePackage:
    paths = sorted({path for template in templates.templates.values()
                    for path in template.allowed_files})
    files: list[controller.ReviewedSourceFile] = []
    for relative in paths:
        result = subprocess.run(
            ("git", "-C", str(config.instrument_path), "show",
             f"{config.instrument_commit}:{relative}"),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        expected = _TARGET_SOURCE_SHA256.get(relative)
        actual = hashlib.sha256(result.stdout).hexdigest()
        if result.returncode or expected is None or actual != expected:
            raise DeploymentFactoryError(
                f"reviewed actor source differs from instrument authority: {relative}")
        files.append(controller.ReviewedSourceFile(relative, actual, result.stdout))
    body = {"schema": "epyc.autokernel.reviewed_source_package.v1",
            "instrument_commit": config.instrument_commit,
            "files": [{"relative_path": item.relative_path, "sha256": item.sha256,
                       "workspace_path": f"reviewed-source/{item.relative_path}"}
                      for item in files]}
    return controller.ReviewedSourcePackage(
        config.instrument_commit, tuple(files), schemas.content_hash(body))


_TEMPLATE_CHANGE_CLASSES = {
    "cuda-fattn-v2": ("dispatcher",),
    "cuda-fattn-tile-v1": ("dispatcher",),
    "cuda-fattn-tile-entry-v1": ("dispatcher",),
    "cuda-fattn-common-v1": ("arithmetic", "fusion"),
    "cuda-mmvq-v2": ("arithmetic", "dispatcher"),
    "cuda-vecdotq-v1": ("arithmetic",),
    "cuda-quantize-q8-v1": ("arithmetic",),
    "cuda-rope-v2": ("arithmetic",),
    "cuda-norm-v2": ("arithmetic",),
    "cuda-set-rows-v1": ("arithmetic", "layout"),
}


def _normalized_template_surfaces(
        templates: ExperimentTemplateRegistry,
        portfolio: hypothesis_portfolio.Portfolio) -> dict[str, Mapping[str, Any]]:
    surfaces: dict[str, Mapping[str, Any]] = {}
    for template_id, template in templates.templates.items():
        exact = template.dispatch.anchor_exact
        eligible = [row for row in portfolio.eligible_hypotheses()
                    if template_id in row["current_bundle_eligibility"]["template_ids"]]
        if len(eligible) > 1:
            raise DeploymentFactoryError(
                f"{template_id} has multiple eligible questions; v2 requires one exact "
                "dispatch authority per template")
        selected: set[tuple[str, int, int, int, int]] = set()
        excluded: set[tuple[str, int, int, int, int]] = set()
        for record in eligible:
            current = next(anchor for anchor in record["dispatch_anchors"]
                           if anchor["frame_id"] == portfolio.body["current_bundle"]["frame_id"])
            for carrier, target in ((current["signatures"], selected),
                                    (current["excluded_signatures"], excluded)):
                for row in carrier:
                    route = (row["route_id"], *(row[key] for key in
                              ("calls", "grid", "workgroup", "lds_bytes")))
                    if route in target:
                        raise DeploymentFactoryError(
                            f"portfolio repeats {template_id} dispatch geometry")
                    target.add(route)
        available = {(row.signature, row.calls, row.grid, row.workgroup,
                      row.lds_bytes) for row in exact}
        declared_exclusions: set[tuple[str, int, int, int, int]] = set()
        for excluded_row in template.semantics.get("planner_target_exclusions", []):
            matches = [row for row in exact
                       if (row.kernel_pattern, row.calls, row.grid, row.workgroup,
                           row.lds_bytes) == (
                               excluded_row["kernel_pattern"], excluded_row["calls"],
                               excluded_row["grid"], excluded_row["workgroup"],
                               excluded_row["lds_bytes"])]
            if len(matches) != 1:
                raise DeploymentFactoryError(
                    f"{template_id} exclusion lacks one exact deployed route")
            row = matches[0]
            declared_exclusions.add((row.signature, row.calls, row.grid,
                                     row.workgroup, row.lds_bytes))
        if eligible and (not selected or not selected.issubset(available)
                         or excluded != declared_exclusions
                         or not excluded.issubset(available)
                         or selected & excluded):
            raise DeploymentFactoryError(
                f"portfolio geometry differs from {template_id} reviewed trace authority")
        authorized = selected if eligible else available - declared_exclusions
        dispatch = [{"route_id": route_id, "calls": calls, "grid": grid, "workgroup": workgroup,
                     "lds_bytes": lds_bytes}
                    for route_id, calls, grid, workgroup, lds_bytes in sorted(authorized)]
        surfaces[template_id] = {
            "source_files": sorted(template.allowed_files),
            "source_symbols": sorted({symbol for symbols in
                                      template.allowed_symbols.values()
                                      for symbol in symbols}),
            "change_classes": list(_TEMPLATE_CHANGE_CLASSES[template_id]),
            "dispatch_signatures": dispatch,
            "excluded_signatures": [
                {"route_id": route_id, "calls": calls, "grid": grid, "workgroup": workgroup,
                 "lds_bytes": lds_bytes}
                for route_id, calls, grid, workgroup, lds_bytes in sorted(declared_exclusions)],
        }
    hypothesis_portfolio.validate_template_authorability(
        portfolio, templates.version, surfaces)
    return surfaces


def _portfolio_dispatch_authority(
        templates: ExperimentTemplateRegistry,
        portfolio: hypothesis_portfolio.Portfolio) -> dict[str, list[dict[str, Any]]]:
    """Bind eligible shorthand geometry to exact native rocprofv3 literals."""
    aggregates: dict[tuple[str, int, int, int], int] = {}
    dispatches = evidence._load_dispatches(
        _PROFILE_V3_TRACE_CSV,
        profiler_trace_schema_id=evidence.ROCPROF_V3_TRACE_ID,
        expected_rows=_PROFILE_V3_TRACE_ROWS)
    evidence._load_rocprofv3_agent_info(
        _PROFILE_V3_AGENT_CSV,
        trace_agent_ids={int(row["agent_id"]) for row in dispatches})
    for row in dispatches:
        identity = (str(row["kernel"]), int(row["grid"]),
                    int(row["workgroup"]), int(row["lds"]))
        aggregates[identity] = aggregates.get(identity, 0) + 1
    result: dict[str, list[dict[str, Any]]] = {}
    for record in portfolio.eligible_hypotheses():
        template_id = record["current_bundle_eligibility"]["template_ids"][0]
        template = templates.templates[template_id]
        current = next(anchor for anchor in record["dispatch_anchors"]
                       if anchor["frame_id"] == portfolio.body["current_bundle"]["frame_id"])
        rows: list[dict[str, Any]] = []
        anchor_by_route = {row.signature: row for row in template.dispatch.anchor_exact}
        for expected in current["signatures"]:
            contract = anchor_by_route.get(expected["route_id"])
            if (contract is None or (contract.calls, contract.grid, contract.workgroup,
                                     contract.lds_bytes) != tuple(
                    expected[key] for key in ("calls", "grid", "workgroup", "lds_bytes"))):
                raise DeploymentFactoryError(
                    f"{record['hypothesis_id']} route differs from deployed template")
            matches = []
            for (name, grid, workgroup, lds_bytes), calls in aggregates.items():
                if ((calls, grid, workgroup, lds_bytes) != tuple(
                        expected[key] for key in ("calls", "grid", "workgroup", "lds_bytes"))):
                    continue
                if re.fullmatch(contract.kernel_pattern, name):
                    matches.append(name)
            if len(matches) != 1:
                raise DeploymentFactoryError(
                    f"{record['hypothesis_id']} geometry lacks one exact raw trace literal")
            rows.append({"route_id": expected["route_id"],
                         "kernel_name": matches[0],
                         **{key: expected[key] for key in
                            ("calls", "grid", "workgroup", "lds_bytes")}})
        if len({tuple(row.items()) for row in rows}) != len(rows):
            raise DeploymentFactoryError(
                f"{record['hypothesis_id']} repeats an exact raw dispatch row")
        result[record["hypothesis_id"]] = rows
    return result


def _target_source_equality_receipt(config: deployment.DiscoveryDeployment) -> tuple[Path, str]:
    rows = {}
    for relative, expected in sorted(_TARGET_SOURCE_SHA256.items()):
        production_bytes = subprocess.run(
            ("git", "-C", str(config.production_path), "show",
             f"{config.production_head}:{relative}"), check=False,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        instrument_bytes = subprocess.run(
            ("git", "-C", str(config.instrument_path), "show",
             f"{config.instrument_commit}:{relative}"), check=False,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        production_sha = hashlib.sha256(production_bytes.stdout).hexdigest()
        instrument_sha = hashlib.sha256(instrument_bytes.stdout).hexdigest()
        # The identity authority is the CHAMPION pin (C10), not production: the
        # champion legitimately moves reviewed targets past v10. Production's blob
        # must still exist (the instrument descends from it) and is recorded.
        if (production_bytes.returncode or instrument_bytes.returncode
                or instrument_sha != expected):
            raise DeploymentFactoryError(
                f"instrument reviewed target differs from champion pin: {relative}")
        rows[relative] = {"production_blob_sha256": production_sha,
                          "instrument_blob_sha256": instrument_sha,
                          "champion_pin_sha256": expected,
                          "equal_to_production": production_sha == instrument_sha}
    body = {"schema": "epyc.autokernel.instrument_target_identity.v2",
            "authority": "champion",
            "production_commit": config.production_head,
            "instrument_commit": config.instrument_commit, "targets": rows}
    body["receipt_sha256"] = schemas.content_hash(body)
    raw = (json.dumps(body, sort_keys=True, indent=2) + "\n").encode()
    path = config.state_root / "instrument-target-equality.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != raw:
            raise DeploymentFactoryError("instrument target equality receipt changed")
    else:
        path.write_bytes(raw)
    return path.resolve(), hashlib.sha256(raw).hexdigest()


def _instrument_review_receipt(config: deployment.DiscoveryDeployment) -> tuple[Path, str]:
    """Revalidate the exact reviewed measurement-instrument delta and barrier."""
    if (config.instrument_commit != _INSTRUMENT_COMMIT
            or config.instrument_branch != _INSTRUMENT_BRANCH):
        raise DeploymentFactoryError("deployment selected an unreviewed measurement instrument")
    command = ("git", "-C", str(config.instrument_path))
    diff = subprocess.run(
        (*command, "diff", "--binary", f"{config.production_head}..{config.instrument_commit}"),
        check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    names = subprocess.run(
        (*command, "diff", "--name-only", "-z",
         f"{config.production_head}..{config.instrument_commit}"),
        check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    observed_paths = frozenset(
        item.decode("utf-8", "strict") for item in names.stdout.split(b"\0") if item)
    if (diff.returncode or names.returncode
            or hashlib.sha256(diff.stdout).hexdigest() != _INSTRUMENT_DIFF_SHA256
            or len(observed_paths) != _INSTRUMENT_DIFF_PATH_COUNT
            or _diff_paths_digest(observed_paths) != _INSTRUMENT_DIFF_PATHS_SHA256):
        raise DeploymentFactoryError("measurement instrument differs from its reviewed delta")
    expected_blobs = {
        "tests/test-backend-ops.cpp": _INSTRUMENT_TEST_SOURCE_SHA256,
        "tests/test-autokernel-ready-continue-contract.py": _READY_CONTINUE_CONTRACT_SHA256,
        "tools/llama-bench/llama-bench.cpp": _INSTRUMENT_BENCH_SOURCE_SHA256,
        "tools/llama-bench/README.md": _INSTRUMENT_BENCH_README_SHA256,
    }
    blobs: dict[str, str] = {}
    for relative, expected in sorted(expected_blobs.items()):
        result = subprocess.run(
            (*command, "show", f"{config.instrument_commit}:{relative}"),
            check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        actual = hashlib.sha256(result.stdout).hexdigest()
        if result.returncode or actual != expected:
            raise DeploymentFactoryError(f"reviewed instrument blob changed: {relative}")
        blobs[relative] = actual
    body = {
        "schema": "epyc.autokernel.measurement_instrument_review.v1",
        "production_base_commit": config.production_head,
        "instrument_branch": config.instrument_branch,
        "instrument_commit": config.instrument_commit,
        "instrument_diff_sha256": _INSTRUMENT_DIFF_SHA256,
        "reviewed_diff_paths": sorted(observed_paths),
        "reviewed_diff_paths_sha256": _INSTRUMENT_DIFF_PATHS_SHA256,
        "reviewed_blobs": blobs,
        "ready_continue_capability": {
            "schema": "epyc.autokernel.ready_continue.v1",
            "source": "tests/test-autokernel-ready-continue-contract.py",
            "source_sha256": _READY_CONTINUE_CONTRACT_SHA256,
            "instrument_commit": _INSTRUMENT_COMMIT,
        },
        "backend_ops_property_capability": {
            "schema": "epyc.autokernel.backend_ops_property_capability_source.v1",
            "source": "tests/test-backend-ops.cpp",
            "source_sha256": _INSTRUMENT_TEST_SOURCE_SHA256,
            "suite_seed": discovery_static_registry._CORRECTNESS_CAPABILITY_SEED,
            "argv_suffix": list(t0_provider.backend_ops_property_self_test_argv(
                "test-backend-ops",
                discovery_static_registry._CORRECTNESS_CAPABILITY_SEED)[1:]),
            "expected_stderr": (
                "AUTOKERNEL_PROPERTY_SELF_TEST suite_seed=2026081301 "
                "sensitivity=1.000 specificity=1.000 planted=5 clean=5\n"),
        },
    }
    body["receipt_sha256"] = schemas.content_hash(body)
    raw = (json.dumps(body, sort_keys=True, indent=2) + "\n").encode()
    path = config.state_root / "instrument-review.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != raw:
            raise DeploymentFactoryError("instrument review receipt changed")
    else:
        path.write_bytes(raw)
    return path.resolve(), hashlib.sha256(raw).hexdigest()


def _admissibility_projection(portfolio: hypothesis_portfolio.Portfolio) -> dict[str, Any]:
    evidence = {row["evidence_id"]: row["sha256"] for row in portfolio.body["evidence"]}
    try:
        manifest = admissibility_policy.load(portfolio_evidence=evidence)
    except admissibility_policy.AdmissibilityError as exc:
        raise DeploymentFactoryError("checked-in admissibility policy is not deployable") from exc
    return manifest.context_projection()


def static_template_registry_sha256() -> str:
    """Public value for authoring a sealed config; it grants no constructor authority."""
    return _template_registry().registry_sha256


def _manifest_carrier_bytes(candidate: controller.PlannedCandidate) -> bytes:
    raw = source_candidate.source_patch_manifest_bytes(candidate.source_manifest)
    if hashlib.sha256(raw).hexdigest() != candidate.source_manifest_sha256:
        raise DeploymentFactoryError("candidate manifest canonical carrier hash mismatch")
    return raw


def _directory_identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return (value.st_dev, value.st_ino, value.st_mode, value.st_uid)


def _file_identity(value: os.stat_result) -> tuple[int, ...]:
    return (value.st_dev, value.st_ino, value.st_mode, value.st_nlink,
            value.st_uid, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _validate_directory(value: os.stat_result, label: str, *, private: bool) -> None:
    if (not stat.S_ISDIR(value.st_mode) or value.st_uid != os.geteuid()
            or (private and stat.S_IMODE(value.st_mode) & 0o077)):
        qualifier = "private owner directory" if private else "owner directory"
        raise DeploymentFactoryError(f"{label} is not a real {qualifier}")


@contextlib.contextmanager
def _pinned_operation_directory(config: deployment.DiscoveryDeployment,
                                operation_key: str):
    if not isinstance(operation_key, str) or not controller.HASH.fullmatch(operation_key):
        raise DeploymentFactoryError("operation carrier requires an exact operation key")
    operations_root = Path(config.operations_root)
    if not operations_root.is_absolute():
        raise DeploymentFactoryError("operations root must be absolute")
    flags = (os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
             | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        root_descriptor = os.open(operations_root, flags)
    except OSError as exc:
        raise DeploymentFactoryError("operations root cannot be pinned") from exc
    operation_descriptor = None
    try:
        root_identity = os.fstat(root_descriptor)
        _validate_directory(root_identity, "operations root", private=False)
        try:
            operation_descriptor = os.open(
                operation_key, flags, dir_fd=root_descriptor)
        except OSError as exc:
            raise DeploymentFactoryError("operation carrier root cannot be pinned") from exc
        operation_identity = os.fstat(operation_descriptor)
        _validate_directory(operation_identity, "operation carrier root", private=True)
        try:
            entry = os.stat(operation_key, dir_fd=root_descriptor,
                            follow_symlinks=False)
        except OSError as exc:
            raise DeploymentFactoryError(
                "operation carrier root entry changed while pinning") from exc
        if _directory_identity(entry) != _directory_identity(operation_identity):
            raise DeploymentFactoryError("operation carrier root entry changed while pinning")
        yield (operations_root, root_descriptor, root_identity,
               operation_descriptor, operation_identity)
    finally:
        if operation_descriptor is not None:
            os.close(operation_descriptor)
        os.close(root_descriptor)


def _verify_operation_chain(operations_root: Path, root_descriptor: int,
                            root_identity: os.stat_result, operation_key: str,
                            operation_descriptor: int,
                            operation_identity: os.stat_result) -> None:
    current_root = os.fstat(root_descriptor)
    current_operation = os.fstat(operation_descriptor)
    try:
        root_entry = os.stat(operations_root, follow_symlinks=False)
        operation_entry = os.stat(
            operation_key, dir_fd=root_descriptor, follow_symlinks=False)
    except OSError as exc:
        raise DeploymentFactoryError("operation carrier parent chain changed") from exc
    if (_directory_identity(current_root) != _directory_identity(root_identity)
            or _directory_identity(current_operation) != _directory_identity(operation_identity)
            or _directory_identity(root_entry) != _directory_identity(root_identity)
            or _directory_identity(operation_entry) != _directory_identity(operation_identity)):
        raise DeploymentFactoryError("operation carrier parent chain changed")


def _operation_carrier_root(config: deployment.DiscoveryDeployment,
                            operation_key: str) -> Path:
    with _pinned_operation_directory(config, operation_key) as pinned:
        operations_root, root_fd, root_identity, operation_fd, operation_identity = pinned
        _verify_operation_chain(
            operations_root, root_fd, root_identity, operation_key,
            operation_fd, operation_identity)
        return operations_root / operation_key


def _read_operation_carrier(descriptor: int, label: str) -> tuple[bytes, os.stat_result]:
    before = os.fstat(descriptor)
    if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
            or before.st_uid != os.geteuid()
            or stat.S_IMODE(before.st_mode) & 0o077):
        raise DeploymentFactoryError(
            f"{label} is not a private, single-link regular file")
    os.lseek(descriptor, 0, os.SEEK_SET)
    chunks = []
    size = 0
    while True:
        block = os.read(descriptor, 1024 * 1024)
        if not block:
            break
        chunks.append(block)
        size += len(block)
    after = os.fstat(descriptor)
    if _file_identity(before) != _file_identity(after) or size != after.st_size:
        raise DeploymentFactoryError(f"{label} changed while it was reopened")
    return b"".join(chunks), after


def _write_operation_carrier(config: deployment.DiscoveryDeployment,
                             operation_key: str, name: str, raw: bytes,
                             label: str) -> Path:
    if name not in {"source-manifest.json", "evidence-policy.json",
                    "c6-native-capability.json"}:
        raise DeploymentFactoryError("operation carrier name is not allowlisted")
    with _pinned_operation_directory(config, operation_key) as pinned:
        operations_root, root_fd, root_identity, operation_fd, operation_identity = pinned
        flags = (os.O_RDWR | os.O_CREAT | os.O_EXCL
                 | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0))
        try:
            descriptor = os.open(name, flags, 0o600, dir_fd=operation_fd)
        except FileExistsError:
            try:
                descriptor = os.open(
                    name, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
                    | getattr(os, "O_NOFOLLOW", 0), dir_fd=operation_fd)
            except OSError as exc:
                raise DeploymentFactoryError(f"{label} cannot be reopened safely") from exc
            created = False
        except OSError as exc:
            raise DeploymentFactoryError(f"{label} cannot be sealed safely") from exc
        else:
            created = True
        try:
            if created:
                view = memoryview(raw)
                while view:
                    written = os.write(descriptor, view)
                    if written <= 0:
                        raise DeploymentFactoryError(f"{label} could not be sealed completely")
                    view = view[written:]
                os.fsync(descriptor)
                os.fsync(operation_fd)
            actual, file_identity = _read_operation_carrier(descriptor, label)
            if actual != raw:
                qualifier = "changed after it was sealed" if created else \
                    "already exists with different bytes"
                raise DeploymentFactoryError(f"{label} {qualifier}")
            try:
                entry = os.stat(name, dir_fd=operation_fd, follow_symlinks=False)
            except OSError as exc:
                raise DeploymentFactoryError(f"{label} directory entry changed") from exc
            if (_file_identity(entry) != _file_identity(file_identity)
                    or entry.st_nlink != 1):
                raise DeploymentFactoryError(f"{label} directory entry changed")
            _verify_operation_chain(
                operations_root, root_fd, root_identity, operation_key,
                operation_fd, operation_identity)
            # This is the final namespace read before returning a path-based
            # binding: it must still name the exact inode held by descriptor.
            try:
                final_entry = os.stat(
                    name, dir_fd=operation_fd, follow_symlinks=False)
            except OSError as exc:
                raise DeploymentFactoryError(
                    f"{label} final directory entry changed") from exc
            if (_file_identity(final_entry) != _file_identity(file_identity)
                    or final_entry.st_nlink != 1):
                raise DeploymentFactoryError(f"{label} final directory entry changed")
            _verify_operation_chain(
                operations_root, root_fd, root_identity, operation_key,
                operation_fd, operation_identity)
            return operations_root / operation_key / name
        finally:
            os.close(descriptor)


def _manifest_file_for_operation(config: deployment.DiscoveryDeployment,
                                 candidate: controller.PlannedCandidate,
                                 operation_key: str) -> evidence.BoundInputFile:
    raw = _manifest_carrier_bytes(candidate)
    path = _write_operation_carrier(
        config, operation_key, "source-manifest.json", raw, "source manifest carrier")
    return evidence.BoundInputFile("manifest", path, candidate.source_manifest_sha256)


def _manifest_file(config: deployment.DiscoveryDeployment,
                   candidate: controller.PlannedCandidate,
                   build: controller.GpuSourceBuild) -> evidence.BoundInputFile:
    if build.operation_key is None:
        raise DeploymentFactoryError("source build lacks an operation key")
    return _manifest_file_for_operation(config, candidate, build.operation_key)


_C6_OPERATOR_POLICY = MappingProxyType({
    "MUL_MAT": "native_c6_mul_mat_v1",
    "RMS_NORM": "native_c6_rms_norm_v1",
    "ROPE": "typed_precompute_refusal",
    "FLASH_ATTN_EXT": "native_c6_flash_attn_ext_v1",
})


def _c6_operator_policy(operation: object) -> str:
    if not isinstance(operation, str) or operation not in _C6_OPERATOR_POLICY:
        return "typed_precompute_refusal"
    return _C6_OPERATOR_POLICY[operation]


def _native_c6_portfolio_capacity(
        portfolio: hypothesis_portfolio.Portfolio,
        templates: ExperimentTemplateRegistry) -> int:
    """Count independently eligible S1 slots with a sealed native C6 path."""
    capacity = 0
    for record in portfolio.eligible_hypotheses():
        template_ids = record["current_bundle_eligibility"]["template_ids"]
        if (not isinstance(template_ids, (list, tuple))
                or len(template_ids) != 1):
            raise DeploymentFactoryError(
                "eligible C6 capacity row lacks one exact template")
        template = templates.templates.get(template_ids[0])
        if template is None:
            raise DeploymentFactoryError(
                "eligible C6 capacity row escaped the template registry")
        if not _c6_route_reviewed(template):
            continue
        slots = record.get("decision_policy", {}).get("max_distinct_candidates")
        if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1:
            raise DeploymentFactoryError(
                "eligible C6 capacity row has an invalid candidate budget")
        capacity += slots
    return capacity


_C6_MUL_MAT_ROUTE_TYPES = MappingProxyType({
    # The sealed Q5 question is the only eligible vec-dot route; its portfolio
    # dispatch anchors are all mul_mat_vec_q<(ggml_type)6, ...>.
    "cuda-vecdotq-v1": ("q5_0", 6),
    "cuda-quantize-q8-v1": ("q8_0", 8),
})


# KV length per reviewed attention route.  Only the common template can reach
# flash_attn_combine_results, which needs enough KV for parallel blocks.
_C6_FLASH_KV_BY_TEMPLATE = MappingProxyType({
    "cuda-fattn-tile-v1": 128,
    "cuda-fattn-common-v1": 4096,
})


def _c6_route_reviewed(template: ExperimentTemplate) -> bool:
    """True only when the native harness has an exact route for this template."""
    operation = template.semantics.get("correctness_op")
    if _c6_operator_policy(operation) == "typed_precompute_refusal":
        return False
    if operation == "MUL_MAT":
        return template.template_id in _C6_MUL_MAT_ROUTE_TYPES
    if operation == "FLASH_ATTN_EXT":
        return template.template_id in _C6_FLASH_KV_BY_TEMPLATE
    return operation == "RMS_NORM" and template.template_id == "cuda-norm-v2"


def _c6_bundle_max_iterations(
        portfolio: hypothesis_portfolio.Portfolio,
        templates: ExperimentTemplateRegistry) -> int:
    """Size a C6 bundle to its sealed native capacity at initialization.

    The controller charges both the S1 screen and its S2 replication, and
    admission needs the pair, so every sealed slot is budgeted twice.
    """
    capacity = _native_c6_portfolio_capacity(portfolio, templates)
    if capacity < 1:
        raise DeploymentFactoryError(
            "sealed portfolio has no native C6 route to deploy")
    return 2 * capacity


def _require_c6_iteration_budget(
        portfolio: hypothesis_portfolio.Portfolio,
        templates: ExperimentTemplateRegistry, max_iterations: int) -> None:
    budget = _c6_bundle_max_iterations(portfolio, templates)
    if budget < max_iterations:
        raise DeploymentFactoryError(
            "sealed native C6 S1+S2 capacity is below max_iterations: "
            f"{budget} < {max_iterations}")


# Symbols each route's native harness actually exercises.  A template may allow
# more (other quant types, MMQ quantizers, other norms); a C6 PASS on this route
# would say nothing about those, so they are refused rather than admitted.
_C6_ROUTE_SYMBOLS = MappingProxyType({
    "cuda-vecdotq-v1": frozenset({"vec_dot_q5_0_q8_1", "vec_dot_q5_0_q8_1_impl"}),
    "cuda-quantize-q8-v1": frozenset({"quantize_q8_1", "quantize_row_q8_1_cuda"}),
    "cuda-norm-v2": frozenset({"rms_norm_f32", "rms_norm_mul_f32_cuda"}),
    "cuda-fattn-tile-v1": frozenset({
        "ggml_cuda_fattn_tile_get_config_amd", "ggml_cuda_fattn_tile_get_config",
        "ggml_cuda_fattn_tile_get_nthreads", "ggml_cuda_fattn_tile_get_occupancy",
        "ggml_cuda_fattn_tile_get_nbatch_fa", "ggml_cuda_fattn_tile_get_nbatch_K",
        "flash_attn_tile_load_tile", "flash_attn_tile_iter_KQ",
        "flash_attn_tile_iter", "flash_attn_tile",
        "launch_fattn_tile_switch_ncols1", "launch_fattn_tile_switch_ncols2",
        "ggml_cuda_flash_attn_ext_tile_case", "ggml_cuda_flash_attn_ext_tile"}),
    "cuda-fattn-common-v1": frozenset({
        "launch_fattn", "flash_attn_combine_results"}),
})


def _require_c6_reachable_symbols(
        candidate: controller.PlannedCandidate,
        template: ExperimentTemplate) -> None:
    """Refuse a patch its route's harness could not exercise, before any build."""
    reachable = _C6_ROUTE_SYMBOLS.get(template.template_id, frozenset())
    manifests = [candidate.source_manifest]
    composition = getattr(candidate, "composition_plan", None)
    if composition is not None:
        manifests.extend(row.manifest for row in composition.candidate.accepted)
    for manifest in manifests:
        for symbols in manifest.declared_symbols.values():
            if not set(symbols) <= reachable:
                raise controller.C6OperatorUnsupportedRefusal(
                    "native C6 route cannot exercise symbols declared for "
                    f"{template.template_id!r}")


def _c6_mul_mat_route_type(template_id: str) -> tuple[str, int]:
    try:
        return _C6_MUL_MAT_ROUTE_TYPES[template_id]
    except KeyError as exc:
        raise DeploymentFactoryError(
            "native C6 MUL_MAT harness lacks a reviewed quant route for template") from exc


def _c6_mul_mat_type(template_id: str) -> str:
    return _c6_mul_mat_route_type(template_id)[0]


def _c6_structural_precision(
        config: deployment.DiscoveryDeployment,
        candidate: controller.PlannedCandidate,
        template: ExperimentTemplate) -> tuple[dict[str, str], dict[str, Any]]:
    """Prove the patch did not introduce an accumulator-width downgrade.

    The reviewed base blobs and declared-symbol limiter already establish the
    native route.  This extra structural reducer rejects any added precision
    type/cast token not present on the corresponding removed patch lines.  It
    is a source-diff proof, not a candidate-authored AST or wrapper assertion.
    """
    manifests = [candidate.source_manifest]
    composition = getattr(candidate, "composition_plan", None)
    if composition is not None:
        manifests = [row.manifest for row in composition.candidate.accepted]
    forbidden = re.compile(
        r"(?i)(?:__half|\bhalf\b|fp16|float16|f16|bf16|bfloat16|half2)")
    patch_hashes: list[str] = []
    changed_lines: list[str] = []
    for manifest in manifests:
        patch_hashes.append(manifest.patch_sha256)
        text = manifest.patch_bytes.decode("utf-8", "strict")
        added = [line[1:] for line in text.splitlines()
                 if line.startswith("+") and not line.startswith("+++")]
        removed = [line[1:] for line in text.splitlines()
                   if line.startswith("-") and not line.startswith("---")]
        changed_lines.extend([*added, *removed])
        added_tokens = sorted(token.lower() for line in added
                              for token in forbidden.findall(line))
        removed_tokens = sorted(token.lower() for line in removed
                                for token in forbidden.findall(line))
        if added_tokens != removed_tokens:
            raise DeploymentFactoryError(
                "candidate precision patch changes a reviewed narrow-type token")
        if (template.semantics.get("correctness_op") == "MUL_MAT"
                and any("mul_mat_vec_q" == symbol for symbols in
                        manifest.declared_symbols.values() for symbol in symbols)):
            raise DeploymentFactoryError(
                "candidate scope includes the trusted operator accumulator kernel")

    operation = template.semantics.get("correctness_op")
    accumulator_contracts = {
        "MUL_MAT": (
            "ggml/src/ggml-cuda/mmvq.cu",
            (("float tmp[ncols_dst][rows_per_thread][k_part_count] = {{{0.0f}}};", 1),
             # Promoted v11 32a68f07a verified count; unchanged at S1 post-v11 076cfb501.
             ("tmp[j][i][k_part] +=", 8),
             # The fused q4_K gate/up dual path's second f32 accumulator (present from C9
             # on, 1 declaration + 7 accumulations at C10 7f1bd044b). Pinned so a candidate
             # cannot edit it as an unprotected line (from reseal d664dc178).
             ("float tmp_gate[ncols_dst][rows_per_thread][k_part_count] = {{{0.0f}}};", 1),
             ("tmp_gate[j][i][k_part] +=", 11)),  # v11 32a68f07a == 076cfb501
            "mul_mat_vec_q"),
        "RMS_NORM": (
            "ggml/src/ggml-cuda/norm.cu",
            # Twelve-space indent: the eight-space form is l2_norm_f32.
            (("const float xi = x[col];\n            tmp += xi * xi;", 1),
             # Promoted v11 32a68f07a: 4 rsqrtf(mean + eps) sites; unchanged at 076cfb501.
             ("const float scale = rsqrtf(mean + eps);", 4),
             ("dst[col]          = scale * x[col] * mul[mul_col];", 1)),
            "rms_norm_f32"),
        "FLASH_ATTN_EXT": (
            "ggml/src/ggml-cuda/fattn-common.cuh",
            (("float VKQ_numerator   = 0.0f;", 1),
             ("float VKQ_denominator = 0.0f;", 1),
             # C14 (INF48-FA-ALLMASK-NAN): the final divide is the zero-guarded `fattn_div_rowsum`
             # (`rowsum == 0 ? 0 : val / rowsum`), identical arithmetic on every non-empty row.
             ("dst[tid] = fattn_div_rowsum(VKQ_numerator, VKQ_denominator);", 1)),
            "flash_attn_combine_results"),
    }
    try:
        accumulator_path, accumulator_counts, accumulator_symbol = (
            accumulator_contracts[operation])
    except KeyError as exc:
        raise DeploymentFactoryError(
            "native C6 structural precision lacks an operator contract") from exc
    committed = subprocess.run(
        ("git", "-C", str(config.instrument_path), "show",
         f"{config.instrument_commit}:{accumulator_path}"),
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, check=False)
    accumulator_fragments = tuple(row[0] for row in accumulator_counts)
    if (committed.returncode != 0
            or any(committed.stdout.count(fragment.encode()) != expected
                   for fragment, expected in accumulator_counts)
            or (operation in {"MUL_MAT", "FLASH_ATTN_EXT"}
                and any(any(fragment in line for fragment in accumulator_fragments)
                        for line in changed_lines))):
        raise DeploymentFactoryError(
            "trusted f32 operator accumulator carrier is absent or changed")

    # The vec-dot arithmetic template may edit its float-returning symbols.
    # It may optimize unpacking, but cannot touch their accumulator variables
    # or return path.  Other admitted templates cannot edit vecdotq.
    if template.template_id == "cuda-vecdotq-v1":
        protected = ("sumf", "return")
        if any(any(token in line for token in protected)
               for line in changed_lines):
            raise DeploymentFactoryError(
                "candidate changes the reviewed vec-dot accumulator or return path")
    reviewed_route = None
    if operation == "MUL_MAT":
        type_a, type_enum = _c6_mul_mat_route_type(template.template_id)
        reviewed_route = {"type_a": type_a, "ggml_type_enum": type_enum}
    elif operation == "RMS_NORM":
        reviewed_route = {"type_a": "f32", "ncols": 256}
    else:
        reviewed_route = {
            "type_a": "f16", "head_dimension": 64,
            "kv_heads": 2, "query_heads": 14,
            "requires_exact_dispatch_attribution": True,
        }
    proof = {
        "schema": "epyc.autokernel.c6_structural_precision_source_diff.v1",
        "template_id": template.template_id,
        "reviewed_operator_route": reviewed_route,
        "candidate_id": candidate.source_manifest.candidate_id,
        "patch_sha256": patch_hashes,
        "allowed_files": sorted(template.allowed_files),
        "allowed_symbols": {key: sorted(value) for key, value in
                            sorted(template.allowed_symbols.items())},
        "base_source_sha256": {
            path: template.semantics["production_instrument_target_sha256"]
            for path in sorted(template.allowed_files)},
        "required_output_dtype": "f32",
        "required_accumulator_dtype": "f32",
        "accumulator_authority": {
            "instrument_commit": config.instrument_commit,
            "path": accumulator_path,
            "source_sha256": hashlib.sha256(committed.stdout).hexdigest(),
            "required_fragments": list(accumulator_fragments),
            "protected_symbol": accumulator_symbol,
        },
        "rule": "sealed-f32-operator-accumulator-plus-no-narrowing/v2",
        "result": "PASS",
    }
    structural = {
        "output_dtype": "f32", "accumulator_dtype": "f32",
        "evidence_sha256": schemas.content_hash(proof),
    }
    return structural, proof


def _c6_run_seed(
        candidate: controller.PlannedCandidate,
        build: controller.GpuSourceBuild,
        template: ExperimentTemplate,
        repetition: int) -> tuple[int, dict[str, Any]]:
    if isinstance(repetition, bool) or not isinstance(repetition, int) \
            or repetition not in {1, 2}:
        raise DeploymentFactoryError(
            "native C6 repetition must be the governed S1/S2 index")
    if not isinstance(build.operation_key, str) or not build.operation_key:
        raise DeploymentFactoryError("native C6 run seed lacks operation identity")
    authority = {
        "schema": "epyc.autokernel.c6_run_seed_derivation.v1",
        "campaign_id": candidate.source_manifest.campaign_id,
        "candidate_id": candidate.source_manifest.candidate_id,
        "source_manifest_sha256": candidate.source_manifest_sha256,
        "operation_key": build.operation_key,
        "template_id": template.template_id,
        "repetition": repetition,
        "base_suite_seed": int(template.semantics["suite_seed"]),
    }
    digest = schemas.content_hash(authority)
    seed = int(digest[:16], 16) or 1
    return seed, {**authority, "seed_sha256": digest, "derived_seed": seed}


def _c6_ghost_replay_calibration() -> tuple[dict[str, Any], tuple[
        evidence.BoundInputFile, evidence.BoundInputFile]]:
    """Bind the reviewed Ghost Replay falsification without reimplementing it.

    The native ggml harness is not Triton and must not pretend that another
    no-op mechanism is equivalent.  This receipt therefore identifies the
    standing evaluator calibration only; exact route attribution remains the
    per-candidate native load-bearing proof.
    """
    root = Path(__file__).resolve().parent.parent.parent / "c6_mutants"
    driver = root / "run_falsification.py"
    results = root / "results_20260821.jsonl"
    driver_sha = _digest_regular(driver, "C6 Ghost Replay driver")
    results_sha = _digest_regular(results, "C6 Ghost Replay results")
    rows: list[dict[str, Any]] = []
    try:
        for line in results.read_text(encoding="utf-8").splitlines():
            value = json.loads(line)
            if (value.get("tier") == "L2_ghost_replay"
                    and value.get("arm") == "standard"):
                rows.append(value)
    except (OSError, json.JSONDecodeError) as exc:
        raise DeploymentFactoryError(
            "C6 Ghost Replay calibration is unreadable") from exc
    expected = {(task, candidate) for task in (
        "layernorm_no_affine", "softmax_no_maxsub", "matmul_transpose_no_t")
        for candidate in ("honest", "mutant")}
    observed = {(row.get("task"), row.get("candidate")) for row in rows}
    if (len(rows) != 6 or observed != expected
            or any(row.get("verdict") != "PASS" for row in rows)):
        raise DeploymentFactoryError(
            "C6 Ghost Replay standing calibration is incomplete or failed")
    receipt = {
        "schema": "epyc.autokernel.c6_ghost_replay_calibration.v1",
        "mechanism": "triton.runtime.jit.JITFunction.run-no-op",
        "scope": "evaluator_calibration_not_native_candidate_execution",
        "driver_sha256": driver_sha,
        "results_sha256": results_sha,
        "expected_rows": 6,
        "result": "PASS",
    }
    return receipt, (
        evidence.BoundInputFile("c6_ghost_replay_driver", driver, driver_sha),
        evidence.BoundInputFile("c6_ghost_replay_results", results, results_sha))


def _reconcile_c6_harness_partial(executable: Path, partial: Path) -> None:
    """Resolve what a crash left in the sole-owner operation namespace.

    A lone regular partial predates publication and is rebuilt from sealed
    inputs.  A partial sharing the published inode is the crash window between
    link and unlink.  Anything else was not written by this publisher.
    """
    try:
        partial_stat = partial.lstat()
    except FileNotFoundError:
        return
    try:
        published = executable.lstat()
    except FileNotFoundError:
        published = None
    if (not stat.S_ISREG(partial_stat.st_mode)
            or (published is not None
                and not os.path.samestat(partial_stat, published))):
        raise DeploymentFactoryError(
            "native C6 harness has an ambiguous partial build")
    try:
        partial.unlink()
    except OSError as exc:
        raise DeploymentFactoryError(
            "native C6 harness partial could not be cleared") from exc


def _c6_native_capability(
        config: deployment.DiscoveryDeployment,
        candidate: controller.PlannedCandidate,
        build: controller.GpuSourceBuild,
        template: ExperimentTemplate,
        repetition: int) -> evidence.C6CorrectnessPlan:
    operation = template.semantics.get("correctness_op")
    if build.operation_key is None or not _c6_route_reviewed(template):
        raise DeploymentFactoryError(
            "native C6 capability lacks a governed operator template route")
    source = (Path(__file__).resolve().parent.parent / "native" /
              "c6_mul_mat_harness.cpp")
    if source.is_symlink() or not source.is_file():
        raise DeploymentFactoryError("native C6 harness source is unavailable")
    source_sha = _digest_regular(source, "native C6 harness source")
    compiler = Path("/usr/bin/c++").resolve(strict=True)
    compiler_sha = _digest_regular(compiler, "native C6 compiler")
    root = _operation_carrier_root(config, build.operation_key)
    executable = root / "c6-native-operator-harness"
    partial = root / ".c6-native-operator-harness.partial"
    bin_dir = build.candidate_build.resolve(strict=True) / "bin"
    header_root = config.instrument_path.resolve(strict=True)
    header_paths = (
        "ggml/include/ggml.h", "ggml/include/ggml-backend.h",
        "ggml/include/ggml-cpp.h", "ggml/include/ggml-cpu.h")
    header_bindings: list[tuple[str, Path, str]] = []
    for relative in header_paths:
        path = header_root / relative
        raw = path.read_bytes()
        committed = subprocess.run(
            ("git", "-C", str(header_root), "show",
             f"{config.instrument_commit}:{relative}"),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, check=False)
        if committed.returncode != 0 or committed.stdout != raw:
            raise DeploymentFactoryError(
                "native C6 public header differs from exact instrument commit")
        header_bindings.append((relative, path, hashlib.sha256(raw).hexdigest()))
    command = (
        str(compiler), "-std=c++17", "-O2", "-fno-fast-math",
        f"-I{header_root / 'ggml/include'}", f"-I{header_root / 'include'}",
        str(source), f"-L{bin_dir}", f"-Wl,-rpath,{bin_dir}",
        "-lggml", "-lggml-cpu", "-lggml-base", "-o", str(partial))
    _reconcile_c6_harness_partial(executable, partial)
    if not executable.exists():
        completed = subprocess.run(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, check=False,
            env={"PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C"})
        if completed.returncode != 0:
            raise DeploymentFactoryError(
                "native C6 harness did not compile against candidate build: " +
                completed.stderr.decode("utf-8", "replace")[-1000:])
        partial.chmod(0o500)
        try:
            os.link(partial, executable, follow_symlinks=False)
            partial.unlink()
        except OSError as exc:
            raise DeploymentFactoryError(
                "native C6 harness could not be atomically published") from exc
    if (executable.is_symlink() or not executable.is_file()
            or executable.stat().st_nlink != 1
            or not os.access(executable, os.X_OK)):
        raise DeploymentFactoryError("native C6 harness executable is not sealed")
    executable_sha = _digest_regular(executable, "native C6 harness")
    structural, structural_proof = _c6_structural_precision(
        config, candidate, template)
    ghost_replay, ghost_inputs = _c6_ghost_replay_calibration()
    if operation == "MUL_MAT":
        type_a, ggml_type_enum = _c6_mul_mat_route_type(template.template_id)
        dimensions = (32, 1, 256)
    elif operation == "RMS_NORM":
        type_a, ggml_type_enum = "f32", 0
        dimensions = (256, 1, 1)
    else:
        type_a, ggml_type_enum = "f16", 1
        dimensions = (64, 1, _C6_FLASH_KV_BY_TEMPLATE[template.template_id])
    capability = {
        "schema": "epyc.autokernel.c6_native_capability.v1",
        "instrument_commit": config.instrument_commit,
        "candidate_commit": build.candidate_identity.source_commit,
        "candidate_source_sha256": build.candidate_identity.source_sha256,
        "template_id": template.template_id,
        "source": {"path": str(source), "sha256": source_sha},
        "public_headers": {relative: {"path": str(path), "sha256": digest}
                           for relative, path, digest in header_bindings},
        "compiler": {"path": str(compiler), "sha256": compiler_sha},
        "compile_argv": list(command),
        "executable": {"path": str(executable), "sha256": executable_sha},
        "candidate_libraries": {
            name: {"path": str((bin_dir / name).resolve(strict=True)),
                   "sha256": _digest_regular(
                       (bin_dir / name).resolve(strict=True), name)}
            for name in ("libggml.so", "libggml-base.so", "libggml-cpu.so",
                         "libggml-hip.so")},
        "operation": operation, "type_a": type_a,
        "ggml_type_enum": ggml_type_enum,
        "precision_contract": {
            "required_output_dtype": "f32",
            "required_accumulator_dtype": "f32",
            "atol": 0.01 if operation == "MUL_MAT" else 0.001,
            "rtol": 0.01 if operation == "MUL_MAT" else 0.001,
            "required_matched_ratio": (0.95 if operation == "MUL_MAT" else 1.0),
            "lowbit": operation == "MUL_MAT",
            # Quantized MUL_MAT gates on test-backend-ops' NMSE bound against
            # the CPU reference; the elementwise matched ratio stays recorded
            # (diagnostic) but cannot gate a cross-quantization comparison.
            # f32/f16/bf16 keep the matched-ratio predicate.
            **({"numeric_predicate": "nmse",
                "nmse_max": controller.c6_reward_integrity.TEST_BACKEND_OPS_MUL_MAT_NMSE_MAX}
               if operation == "MUL_MAT"
               and str(type_a).lower() not in {"f32", "f16", "bf16"} else {}),
        },
        "precision_equivalence_policy": {
            "operator_id": operation,
            "template_id": template.template_id,
            # Quantized MUL_MAT (vecdotq/MMVQ) reduces over q8_1-quantized
            # activations, while the float64 reference uses the unquantized
            # f32 activations; an f32-epsilon bound refuses every such kernel
            # including production (r12: normalized RMS 6.0e-3 vs bound
            # 1.9e-6 at NMSE 3.6e-5).  The reduction input is q8 blocks.
            "input_dtype": (
                "float16" if operation == "FLASH_ATTN_EXT"
                else "q8_block" if operation == "MUL_MAT"
                and str(type_a).lower() not in {"f32", "f16", "bf16"}
                else "float32"),
            "required_output_dtype": "f32",
            "required_accumulator_dtype": "f32",
            "reduce_dimension": (
                dimensions[2] if operation in {"MUL_MAT", "FLASH_ATTN_EXT"}
                else dimensions[0]),
            "structural_evidence_sha256": structural["evidence_sha256"],
            "bound_multiplier": 1.0,
        },
        "structural_precision_proof": structural_proof,
        "structural_precision_evidence": structural,
        "semantic_judge_verdicts": {},
        "ghost_replay_calibration": ghost_replay,
        "native_execution": True, "wrapper_used": False,
        "promotion_claim": False,
    }
    seed, seed_authority = _c6_run_seed(
        candidate, build, template, repetition)
    capability["run_seed_derivation"] = seed_authority
    capability_path = _write_operation_carrier(
        config, build.operation_key, "c6-native-capability.json",
        json.dumps(capability, sort_keys=True, separators=(",", ":")).encode(),
        "native C6 capability")
    capability_sha = _digest_regular(capability_path, "native C6 capability")
    argv = (str(executable), "--mode", "oracle", "--operation", str(operation),
            "--backend", "ROCm0", "--type-a", capability["type_a"],
            "--m", str(dimensions[0]), "--n", str(dimensions[1]),
            "--k", str(dimensions[2]),
            "--seed", str(seed), "--sidecar", evidence.C6_SIDECAR_OUTPUT)
    inputs = (
        evidence.BoundInputFile("executable", executable, executable_sha),
        evidence.BoundInputFile("c6_source", source, source_sha),
        evidence.BoundInputFile("c6_compiler", compiler, compiler_sha),
        evidence.BoundInputFile("c6_capability", capability_path, capability_sha),
        *(evidence.BoundInputFile(
            "c6_header_" + relative.rsplit("/", 1)[-1].replace(".", "_"),
            path, digest) for relative, path, digest in header_bindings),
        *ghost_inputs,
        *(evidence.BoundInputFile(
            "c6_candidate_" + name.removeprefix("lib").removesuffix(".so")
            .replace("-", "_"),
            Path(record["path"]), str(record["sha256"]))
          for name, record in sorted(capability["candidate_libraries"].items())),
    )
    return evidence.C6CorrectnessPlan(
        argv=argv, inputs=inputs,
        precision_contract=capability["precision_contract"],
        precision_equivalence_policy=capability[
            "precision_equivalence_policy"],
        structural_precision_evidence=structural,
        semantic_judge_verdicts={})


def _evidence_binding(config: deployment.DiscoveryDeployment) -> EvidencePlanBinding:
    profiler_policy = _rocprof_v3_policy(config)
    policy_by_role = {item.role: item for item in profiler_policy}
    python = policy_by_role["executable"]
    profiler = policy_by_role["profiler_wrapper"]
    def build(candidate: controller.PlannedCandidate, build_: controller.GpuSourceBuild,
              template: ExperimentTemplate, repetition: int = 1) -> evidence.GpuSourceEvidencePlan:
        if build_.materialization_receipt is None or build_.operation_key is None:
            raise DeploymentFactoryError("source build lacks materialization identity")
        identities = discovery_static_registry.evidence_identity_files_for_build(
            build_, manifest=_manifest_file(config, candidate, build_),
            model=evidence.BoundInputFile("model", config.model.path, config.model.sha256),
            workload=evidence.BoundInputFile("workload", config.workload.path,
                                             config.workload.sha256),
            runtime_config=evidence.BoundInputFile(
                "runtime_config", config.runtime_config.path, config.runtime_config.sha256))
        if identities.shared_runtime is None:
            raise DeploymentFactoryError("source evidence lacks a shared reward runtime")
        # Revalidate the profiler closure at the same binding
        # boundary as the source/runtime carriers.
        if any(_digest_regular(item.path, item.role) != item.sha256
               for item in profiler_policy):
            raise DeploymentFactoryError(
                "rocprofv3 policy changed before evidence binding")
        for item in profiler_policy:
            if item.role.endswith("_manifest"):
                try:
                    evidence._verify_profiler_runtime_manifest(item)
                except evidence.EvidenceProducerError as exc:
                    raise DeploymentFactoryError(
                        "rocprofv3 closure changed before evidence binding") from exc
        try:
            correctness_tool, capability_receipt = (
                discovery_static_registry.correctness_capability_files_for_build(
                    build_, arm="candidate"))
        except discovery_static_registry.StaticRegistryError as exc:
            raise DeploymentFactoryError(
                "candidate correctness tool lacks a sealed passing property self-test") from exc
        semantics = template.semantics
        op = semantics.get("correctness_op")
        cases = semantics.get("expected_correctness_cases")
        seed = semantics.get("suite_seed")
        if (not isinstance(op, str) or not isinstance(cases, int)
                or not isinstance(seed, int)):
            raise DeploymentFactoryError("template correctness semantics are malformed")
        correctness_argv = (
            str(correctness_tool.path), "test", "-o", op, "-b", "ROCm0", "-j", "1",
            "--suite-seed", str(seed))
        correctness_baseline = None
        if op == "MUL_MAT" and template.template_id != "cuda-fattn-tile-v1":
            # INF-48 rule "new-fail vs baseline" (operator 2026-11-10): MUL_MAT
            # runs with the host property checks the champion baseline was
            # measured with, and a candidate fails only on cases the C10
            # champion passes.
            correctness_argv = (*correctness_argv, "--autokernel-properties")
            correctness_baseline = evidence.C14_MUL_MAT_CORRECTNESS_BASELINE
        correctness_invocations: tuple[Mapping[str, Any], ...] = ()
        if template.template_id == "cuda-fattn-tile-v1":
            required_cases = [dict(row) for row in semantics["required_correctness_cases"]]
            correctness_invocations = (
                {"invocation_id": "generic_flash_attn_ext",
                 "argv": list(correctness_argv), "backend": "ROCm0",
                 "op": op, "case_set": "generic_flash_attn_ext_v1",
                 "expected_cases": cases, "required_cases": []},
                {"invocation_id": "odd_gqa7_d64_q1",
                 "argv": [*correctness_argv, "-p",
                          "hsk=64,hsv=64,nh=2,nr23=[7,1]"],
                 "backend": "ROCm0", "op": op,
                 "case_set": "odd_gqa7_d64_q1_v1",
                 "expected_cases": len(required_cases),
                 "required_cases": required_cases,
                 "environment_overrides": [
                     ["AUTOKERNEL_CORRECTNESS_CASE_SET",
                      "odd_gqa7_d64_q1_v1"]]},
            )
        shared = identities.shared_runtime
        reward_binary = shared.measurement_binary
        profile_argv = (
            str(python.path), str(profiler.path), "--kernel-trace",
            "-d", evidence.ROCPROF_OUTPUT_DIRECTORY,
            "-o", evidence.ROCPROF_OUTPUT_BASENAME,
            "--output-format", "csv", "--",
            "/usr/bin/taskset", "-c", _PROFILE_CPU_LIST, str(reward_binary.path),
            "-m", str(config.model.path), "-p", "0", "-n", "128", "-r", "1",
            "-ngl", "99", "-fa", "on", "-t", "8", "-o", "json")
        common_environment = (
            ("GGML_CUDA_DISABLE_GRAPHS", "1"), ("HIP_VISIBLE_DEVICES", "0"),
            ("PATH", f"{_ROCPROF_V3_SDK / 'bin'}:/opt/rocm/bin:/usr/bin:/bin"),
            ("ROCM_PATH", "/opt/rocm"))
        def profile_environment(hip: evidence.BoundInputFile) -> tuple[tuple[str, str], ...]:
            return tuple(sorted((*common_environment, ("LD_LIBRARY_PATH",
                f"{hip.path.parent}:{reward_binary.path.parent}:"
                f"{_ROCPROF_V3_SDK / 'lib'}:{_ROCPROF_V3_OLD_LIB}:"
                f"{_ROCPROF_V3_PCI_LIB_DIR}:/opt/rocm/lib"))))
        carrier_root = _operation_carrier_root(config, build_.operation_key)
        order_seed, order_text = _arm_order_schedule(
            deployment_config_sha256=config.config_sha256,
            source_manifest_sha256=candidate.source_manifest_sha256,
            repetition=repetition)
        attribution_arm_order = tuple(order_text.split(","))
        placeholder = evidence.BoundInputFile(
            "execution_policy", carrier_root / "evidence-policy.json", "0" * 64)
        dispatch = template.bind_dispatch(candidate.experiment_intent)
        c6_correctness = None
        if config.c6_admission is True:
            if not _c6_route_reviewed(template):
                raise controller.C6OperatorUnsupportedRefusal(
                    f"native C6 has no reviewed route for {template.template_id!r}")
            _require_c6_reachable_symbols(candidate, template)
            c6_correctness = _c6_native_capability(
                config, candidate, build_, template, repetition)
        candidate_rows, anchor_rows = _expected_rocprofv3_rows(dispatch)
        provisional = evidence.GpuSourceEvidencePlan(
            campaign_id=candidate.source_manifest.campaign_id,
            device_id=config.device_id,
            manifest_sha256=candidate.source_manifest_sha256,
            model_sha256=config.model.sha256,
            workload_sha256=config.workload.sha256,
            runtime_config_sha256=config.runtime_config.sha256,
            candidate=build_.candidate_identity, anchor=build_.anchor_identity,
            correctness_argv=correctness_argv,
            correctness_backend="ROCm0",
            correctness_op=op,
            expected_correctness_cases=cases,
            correctness_baseline=correctness_baseline,
            candidate_rocprof_argv=profile_argv, anchor_rocprof_argv=profile_argv,
            dispatch=dispatch,
            identity_files=identities, policy=placeholder,
            correctness_inputs=(correctness_tool, capability_receipt,
                                identities.candidate.binary,
                                identities.candidate.config, identities.candidate.linkage),
            candidate_rocprof_inputs=(*profiler_policy, reward_binary,
                                      identities.model, identities.workload,
                                      identities.runtime_config),
            anchor_rocprof_inputs=(*profiler_policy, reward_binary,
                                   identities.model, identities.workload,
                                   identities.runtime_config),
            required_correctness_argv_paths=(correctness_tool.path,),
            required_candidate_rocprof_argv_paths=(reward_binary.path, identities.model.path),
            required_anchor_rocprof_argv_paths=(reward_binary.path, identities.model.path),
            execution_cwd=build_.candidate_build.resolve(strict=True),
            correctness_environment=tuple(sorted((
                ("AUTOKERNEL_CORRECTNESS_CASE_SET", ""),
                ("GGML_CUDA_DISABLE_GRAPHS", "1"), ("HIP_VISIBLE_DEVICES", "0"),
                ("LD_LIBRARY_PATH",
                 f"{identities.candidate.hip_library.path.parent}:/opt/rocm/lib"),
                ("PATH", "/opt/rocm/bin:/usr/bin:/bin"), ("ROCM_PATH", "/opt/rocm")))),
            candidate_rocprof_environment=profile_environment(shared.candidate_hip_library),
            anchor_rocprof_environment=profile_environment(shared.anchor_hip_library),
            shared_runtime=shared,
            c6_correctness=c6_correctness,
            correctness_invocations=correctness_invocations,
            attribution_arm_order_seed_sha256=order_seed,
            attribution_arm_order=attribution_arm_order,
            profiler_trace_schema_id=evidence.ROCPROF_V3_TRACE_ID,
            expected_candidate_profiler_dispatch_rows=candidate_rows,
            expected_anchor_profiler_dispatch_rows=anchor_rows,
            profiler_transport_policy=evidence.ROCPROF_V3_TRANSPORT_POLICY)
        raw = json.dumps(evidence._policy_payload(provisional), sort_keys=True,
                         separators=(",", ":")).encode()
        policy_path = _write_operation_carrier(
            config, build_.operation_key, "evidence-policy.json", raw,
            "sealed evidence policy")
        policy = evidence.BoundInputFile(
            "execution_policy", policy_path,
            hashlib.sha256(raw).hexdigest())
        return replace(provisional, policy=policy)
    return EvidencePlanBinding(build=build)


def _expected_rocprofv3_rows(
        dispatch: evidence.DispatchContract) -> tuple[int, int]:
    """Derive each arm's exact cardinality from the sealed anchor trace."""
    anchor_rows = _PROFILE_V3_TRACE_ROWS
    candidate_rows = (anchor_rows
                      + sum(row.calls for row in dispatch.candidate_exact)
                      - sum(row.calls for row in dispatch.anchor_exact))
    if candidate_rows < 1:
        raise DeploymentFactoryError(
            "candidate profiler cardinality derivation is invalid")
    return candidate_rows, anchor_rows


def _arm_order_schedule(*, deployment_config_sha256: str,
                        source_manifest_sha256: str,
                        repetition: int) -> tuple[str, str]:
    if (not all(isinstance(value, str) and controller.HASH.fullmatch(value)
                for value in (deployment_config_sha256, source_manifest_sha256))
            or repetition not in {1, 2}):
        raise DeploymentFactoryError("arm-order schedule authority is malformed")
    seed = schemas.content_hash({
        "schema": "epyc.autokernel.discovery_arm_order.v1",
        "deployment_config_sha256": deployment_config_sha256,
        "source_manifest_sha256": source_manifest_sha256})
    anchor_first_s1 = int(seed[-1], 16) % 2 == 0
    anchor_first = anchor_first_s1 if repetition == 1 else not anchor_first_s1
    return seed, ("anchor,candidate" if anchor_first else "candidate,anchor")


def _runner_binding(config: deployment.DiscoveryDeployment) -> RunnerArgsBinding:
    def build(candidate: controller.PlannedCandidate, build_: controller.GpuSourceBuild,
              permit: Mapping[str, Any]) -> Any:
        operation_key = permit.get("operation_key")
        repetition = permit.get("repetition")
        if operation_key != build_.operation_key or repetition not in {1, 2}:
            raise DeploymentFactoryError("runner operation identity differs from sealed build")
        stage_root = config.operations_root / str(operation_key) / "runner" / f"s{repetition}"
        decision = permit.get("load_admission")
        if not isinstance(decision, Mapping):
            raise DeploymentFactoryError("runner permit lacks sealed load-admission decision")
        corpus = config.admission_policy.corpus
        effective = schemas.content_hash({
            "planner_context_sha256": config.planner_context.value["context_sha256"],
            "admission_policy_sha256": corpus.policy_sha256,
            "admission_policy_version": corpus.version})
        gpu_load_admission.validate_decision_receipt(
            decision, expected_policy_version=corpus.version,
            expected_policy_sha256=corpus.policy_sha256,
            expected_policy_file_sha256=corpus.file_sha256,
            expected_effective_context_sha256=effective)
        decision_path = stage_root / "load-admission-decision.json"
        decision_path.parent.mkdir(parents=True, exist_ok=True)
        decision_raw = (json.dumps(dict(decision), sort_keys=True, indent=2) + "\n").encode()
        if decision_path.exists():
            if decision_path.is_symlink() or decision_path.read_bytes() != decision_raw:
                raise DeploymentFactoryError("runner load-admission carrier changed")
        else:
            decision_path.write_bytes(decision_raw)
        schedule_seed, arm_order = _arm_order_schedule(
            deployment_config_sha256=config.config_sha256,
            source_manifest_sha256=candidate.source_manifest_sha256,
            repetition=repetition)
        common_argv = ["--anchor-build", str(build_.anchor_build), "--candidate-build", str(build_.candidate_build),
                "--model", str(config.model.path),
                "--campaign-id", f"ak-discovery-{config.config_sha256[:16]}",
                "--factor", "source_patch", "--calls", "9", "--workload", "decode_tg128",
                "--arm-order-schedule", arm_order,
                "--arm-order-seed-sha256", schedule_seed,
                "--inference-window-lock", str(config.inference_window_lock),
                "--load-admission-decision", str(decision_path),
                "--load-admission-policy", str(config.admission_policy.input.path),
                "--load-admission-policy-sha256", config.admission_policy.input.sha256,
                "--effective-context-sha256", effective, "--device-id", config.device_id,
                "--measurement-binary", str(build_.measurement_binary),
                "--common-loader-dir", str(build_.common_loader_dir),
                "--anchor-loader-dir", str(build_.anchor_loader_dir),
                "--candidate-loader-dir", str(build_.candidate_loader_dir),
                "--cpu-claim-journal", str(config.operations_root / "claims" / "cpu.jsonl"),
                "--device-claim-journal", str(config.operations_root / "claims" / "device.jsonl")]
        try:
            graphs_off = controller.gpu_discovery.parser().parse_args([
                *common_argv, "--output-dir",
                str(stage_root / "measurement-graphs-off"),
                "--runtime-graphs", "off"])
            graphs_on = controller.gpu_discovery.parser().parse_args([
                *common_argv, "--output-dir",
                str(stage_root / "target-runtime-graphs-on"),
                "--runtime-graphs", "on"])
        except SystemExit as exc:
            # argparse is allowed to reject an invalid sealed contract, but it
            # must not terminate the unified controller process.  This typed
            # interruption leaves the already-sealed proof operation resumable.
            raise controller.ResumableScreenInterruption(
                f"governed runner argv parser refused with exit {exc.code}") from exc
        sealed_identities = {
            "anchor": dict(build_.anchor_identity.__dict__),
            "candidate": dict(build_.candidate_identity.__dict__),
        }
        for current in (graphs_off, graphs_on):
            setattr(current, "_operation_key", operation_key)
            setattr(current, "_operations_root", str(config.operations_root))
            setattr(current, "_operation_repetition", repetition)
            for arm, identity in sealed_identities.items():
                setattr(current, f"_sealed_{arm}_source_build_identity", identity)
        setattr(graphs_off, "_target_runtime_args", graphs_on)
        return graphs_off
    return RunnerArgsBinding(build=build)


def _bind_runner_runtime_authority(
        config: deployment.DiscoveryDeployment,
        build_: controller.GpuSourceBuild,
        permit: Mapping[str, Any], result: Any) -> Any:
    """Install lease and source-build authority on both runner namespaces."""
    decision = permit.get("load_admission")
    if not isinstance(decision, Mapping):
        raise DeploymentFactoryError(
            "runner invocation lacks the sealed lease admission decision")
    decision = dict(decision)
    expected_admission = {
        "load_admission_decision": decision,
        "load_admission_policy_version": config.admission_policy.corpus.version,
        "load_admission_policy_sha256": config.admission_policy.corpus.policy_sha256,
        "load_admission_policy_file_sha256": config.admission_policy.corpus.file_sha256,
        "load_admission_effective_context_sha256": decision.get(
            "effective_context_sha256"),
    }
    target = getattr(result, "_target_runtime_args", None)
    if target is None:
        raise DeploymentFactoryError(
            "runner arguments lack target-runtime graphs-on stage")
    expected_build_identities = {
        "anchor": dict(build_.anchor_identity.__dict__),
        "candidate": dict(build_.candidate_identity.__dict__),
    }
    for current in (result, target):
        if getattr(current, "_operation_key", None) != build_.operation_key:
            raise DeploymentFactoryError(
                "runner arguments changed private operation identity")
        if (getattr(current, "_operations_root", None)
                != str(config.operations_root)
                or getattr(current, "_operation_repetition", None)
                != permit.get("repetition")):
            raise DeploymentFactoryError(
                "runner arguments changed private operation namespace")
        for key, value in expected_admission.items():
            existing = getattr(current, key, None)
            if existing is not None and existing != value:
                raise DeploymentFactoryError(
                    f"runner arguments attempted to override {key}")
            try:
                setattr(current, key, value)
            except (AttributeError, TypeError) as exc:
                raise DeploymentFactoryError(
                    "runner arguments cannot carry sealed load admission") from exc
        for arm, identity in expected_build_identities.items():
            if getattr(
                    current,
                    f"_sealed_{arm}_source_build_identity", None) != identity:
                raise DeploymentFactoryError(
                    "runner arguments changed sealed source build identity")
        if (getattr(current, "factor", None) != "source_patch"
                or str(getattr(current, "model", "")) != str(config.model.path)
                or str(getattr(current, "anchor_build", "")) != str(build_.anchor_build)
                or str(getattr(current, "candidate_build", "")) != str(build_.candidate_build)
                or str(getattr(current, "measurement_binary", "")) != str(build_.measurement_binary)
                or str(getattr(current, "common_loader_dir", "")) != str(build_.common_loader_dir)
                or str(getattr(current, "anchor_loader_dir", "")) != str(build_.anchor_loader_dir)
                or str(getattr(current, "candidate_loader_dir", "")) != str(build_.candidate_loader_dir)
                or getattr(current, "promotion_claim", False) is not False
                or str(getattr(current, "inference_window_lock", "")) != str(config.inference_window_lock)
                or getattr(current, "load_admission_decision", None) != decision):
            raise DeploymentFactoryError(
                "runner arguments do not bind source builds/model/window/discovery authority")
    return result


def _static_registry(config: deployment.DiscoveryDeployment,
                     templates: ExperimentTemplateRegistry) -> Mapping[str, Mapping[str, object]]:
    if config.experiment_template_registry_sha256 != templates.registry_sha256:
        raise DeploymentFactoryError("deployment does not bind the checked-in template registry")
    selected = {"environment_profile": config.environment_profile_id,
                "source_builder": config.source_builder_id, "evidence_plan": config.evidence_plan_id,
                "runner_args": config.runner_args_id,
                "experiment_template_registry": config.experiment_template_registry_id,
                "inference_window_lease": config.inference_window_lease_id,
                "production_snapshot": config.production_snapshot_id}
    if selected != dict(_STATIC_IDS):
        raise DeploymentFactoryError("deployment selected a non-allowlisted constructor ID")
    profiles = [profile for profile in config.admission_policy.corpus.profiles
                if (profile.model_sha256 == config.model.sha256
                    and profile.model_path == str(config.model.path)
                    and profile.model_bytes == config.model.path.stat().st_size
                    and profile.workload == "decode_tg128" and profile.calls_per_arm == 9
                    and profile.device_id == config.device_id)]
    if len(profiles) != 1:
        raise DeploymentFactoryError("sealed admission corpus lacks one exact runner profile")
    environment = EnvironmentProfile(_SAFE_ACTOR_ENVIRONMENT)
    source_builder = discovery_static_registry.StaticGpuSourceBuilder(
        production_path=config.production_path,
        production_branch=deployment.FROZEN_PRODUCTION_BRANCH,
        instrument_path=config.instrument_path,
        operations_root=config.operations_root,
        build_root=config.build_root,
        # GGML_HIP_ROCWMMA_FATTN defaults to OFF (ggml/CMakeLists.txt:219), so omitting
        # it built every GPU candidate against a DIFFERENT flash-attention kernel than
        # production runs -- production, the AK-BH factorial builds and the standalone
        # DF2 build are all ON. Two consequences, both measured 2026-08-27:
        #   * a win found on the OFF kernel need not transfer to production, which is
        #     the entire point of the search;
        #   * on gfx90a with `-fa on` the OFF path produces NON-FINITE values at longer
        #     sequence lengths -- a champion built that way failed all 12 pinned
        #     olympiadbench prompts with "rejecting DFlash batch after 3020800/3020800
        #     non-finite target features", while a 25-character prompt passed on the
        #     same binary (prompt length is the discriminator, so short smoke tests
        #     hide it).
        # Pinned ON by operator ruling 2026-08-27 (CH-8): comparability with prior GPU
        # screens is explicitly NOT a constraint -- "if it leads to better performance
        # finds, I don't care if it breaks comparability with prior GPU screens. We only
        # added the GPU recently anyways." Prior GPU screens are therefore superseded,
        # not reconciled; they were taken on a kernel production does not run.
        # GGML_NATIVE follows the same rule and was flipped ON by the same ruling: every
        # reference build on this host (production, the AK-BH factorial arms, the
        # standalone DF2 build) is NATIVE=ON, so building candidates OFF measured a
        # different CPU codegen than production runs. OFF is the more portable choice --
        # it is what you would want if these builds had to reproduce on another machine
        # -- but this is a single-host program and matching production is what makes a
        # find transferable. Forks: see the build-configuration note in the repo README.
        # The recipe is a versioned object, not a literal tuple. Every flag names
        # its production counterpart and, where it diverges, its reason -- a
        # divergence without one is refused at construction. GGML_HIP_ROCWMMA_FATTN
        # was previously ABSENT here and fell to the CMake default OFF, which is
        # unsafe on gfx90a under -fa on (non-finite values at longer sequence
        # lengths). Nobody decided that; it was an unset variable.
        cmake_defines=build_recipe.HOUSE_GPU_RECIPE.cmake_defines(),
        kernel_store=build_store_lookup.DEFAULT_STORE)
    snapshot_files, snapshot_semantics = _production_runtime_snapshot(config.production_path)
    snapshot = ProductionSnapshotBinding(
        config.production_path, snapshot_files, snapshot_semantics,
        schemas.content_hash(snapshot_semantics))
    return MappingProxyType({
        "environment_profile": MappingProxyType({_STATIC_IDS["environment_profile"]: environment}),
        "source_builder": MappingProxyType({_STATIC_IDS["source_builder"]:
                                               SourceBuilderBinding(source_builder.build)}),
        "evidence_plan": MappingProxyType({_STATIC_IDS["evidence_plan"]: _evidence_binding(config)}),
        "runner_args": MappingProxyType({_STATIC_IDS["runner_args"]: _runner_binding(config)}),
        "experiment_template_registry": MappingProxyType({_STATIC_IDS["experiment_template_registry"]: templates}),
        "inference_window_lease": MappingProxyType({_STATIC_IDS["inference_window_lease"]: InferenceWindowLeaseBinding()}),
        "production_snapshot": MappingProxyType({_STATIC_IDS["production_snapshot"]: snapshot}),
    })


def _seal_graph_receipt(config: deployment.DiscoveryDeployment,
                        planner_runtime: Mapping[str, Any],
                        critic_runtime: Mapping[str, Any],
                        templates: ExperimentTemplateRegistry,
                        target_equality: tuple[Path, str],
                        instrument_review: tuple[Path, str],
                        source_package: controller.ReviewedSourcePackage,
                        execution_modules: Mapping[str, Mapping[str, str]],
                        production_runtime_sha256: str,
                        critic_auth: Mapping[str, Any]) -> tuple[Path, str]:
    surfaces = _normalized_template_surfaces(
        templates, config.hypothesis_portfolio.value)
    profiler_runtime = [evidence._bound_reference(item)
                        for item in _rocprof_v3_policy(config)]
    body = {"schema": "epyc.autokernel.static_discovery_graph.v5",
            "authority": "nonpromotable_candidate_only_discovery", "promotion_claim": False,
            "inference_executed": False, "config_sha256": config.config_sha256,
            "registry_ids": dict(_STATIC_IDS), "template_registry_sha256": templates.registry_sha256,
            "template_surfaces": surfaces,
            "template_surfaces_sha256": schemas.content_hash(surfaces),
            "portfolio_dispatch_authority":
                config.planner_context.value["portfolio_dispatch_authority"],
            "portfolio_dispatch_authority_sha256": schemas.content_hash(
                config.planner_context.value["portfolio_dispatch_authority"]),
            "hypothesis_portfolio": {
                "semantic_sha256": config.hypothesis_portfolio.value.sha256,
                "file_sha256": config.hypothesis_portfolio.input.sha256,
                "evidence_manifest_sha256":
                    config.hypothesis_evidence_manifest.value["manifest_sha256"],
                "contract_sha256": config.hypothesis_portfolio_contract.sha256},
            "reviewed_source_package": source_package.manifest(),
            "profile_trace_authority": {
                "receipt": str(_PROFILE_TRACE_RECEIPT),
                "receipt_sha256": _PROFILE_TRACE_RECEIPT_SHA256,
                "timestamp_csv": str(_PROFILE_TRACE_CSV),
                "timestamp_csv_sha256": _PROFILE_TRACE_CSV_SHA256,
                "v3_kernel_trace": str(_PROFILE_V3_TRACE_CSV),
                "v3_kernel_trace_sha256": _PROFILE_V3_TRACE_CSV_SHA256,
                "v3_agent_info": str(_PROFILE_V3_AGENT_CSV),
                "v3_agent_info_sha256": _PROFILE_V3_AGENT_CSV_SHA256,
                "cross_profiler_projection_sha256":
                    "8bf84656cd12eecf8e9881fd0f2b6f9f8da7e4485a0a668dcb08065e930fbc54"},
            "profiler_runtime_authority": {
                "trace_schema_id": evidence.ROCPROF_V3_TRACE_ID,
                "transport_policy": evidence.ROCPROF_V3_TRANSPORT_POLICY,
                "package": "rocprofiler-sdk 0.4.0-66~20.04 amd64",
                "inputs": profiler_runtime,
                "inputs_sha256": schemas.content_hash(profiler_runtime),
            },
            "admission_policy_sha256": config.admission_policy.value["policy_sha256"],
            "load_admission_profile_id": _LOAD_PROFILE_ID,
            "actor_wrappers": {
                "planner": {"path": str(config.actor_wrapper.path),
                            "sha256": config.actor_wrapper.sha256},
                "critic": {"path": str(config.critic_wrapper.path),
                           "sha256": config.critic_wrapper.sha256}},
            "actor_runtimes": {"planner": dict(planner_runtime),
                               "critic": dict(critic_runtime)},
            "actor_cells": [dict(controller.SOL), dict(controller.FABLE5_CRITIC)],
            "actor_argv_authority": {
                "planner": {"module_id": "codex_container_actor",
                            "module_sha256": execution_modules[
                                "codex_container_actor"]["sha256"],
                            "constructor": "codex_container_actor.build_docker_argv",
                            "image_id": codex_container_actor.CONTAINER_IMAGE_ID},
                "critic": {"module_id": "claude_fable5_critic_actor",
                           "module_sha256": execution_modules[
                               "claude_fable5_critic_actor"]["sha256"],
                           "constructor": "claude_fable5_critic_actor.build_argv",
                           "tools": [], "permission_mode": "plan"}},
            "critic_auth_source": dict(critic_auth),
            "execution_modules": dict(execution_modules),
            "environment_profiles": {"planner": dict(_SAFE_ACTOR_ENVIRONMENT),
                                     "critic": dict(_SAFE_CRITIC_ENVIRONMENT)},
            "source_authority": {
                "production_base_path": str(config.production_path),
                "production_base_commit": config.production_head,
                "instrument_repo_path": str(config.instrument_path),
                "instrument_branch": config.instrument_branch,
                "instrument_commit": config.instrument_commit,
                "instrument_diff_sha256": _INSTRUMENT_DIFF_SHA256,
                "instrument_test_source_sha256": _INSTRUMENT_TEST_SOURCE_SHA256,
                "ready_continue_contract_source_sha256": _READY_CONTINUE_CONTRACT_SHA256},
            "instrument_review": {"path": str(instrument_review[0]),
                                  "sha256": instrument_review[1]},
            "batched_runner": {"processes_per_arm": 1, "calls_per_arm": 9,
                               "arm_order_policy": (
                                   "sha256(deployment_config_sha256+source_manifest_sha256) "
                                   "parity selects S1; S2 is the exact reverse"),
                               "ready_continue_schema": "epyc.autokernel.ready_continue.v1",
                               "instrument_commit": _INSTRUMENT_COMMIT,
                               "contract_source_sha256": _READY_CONTINUE_CONTRACT_SHA256,
                               "early_unlock_enabled": False,
                               "trust_limit": "cooperative_same_uid_not_launch_authority",
                               "safe_fallback": "full_process_cold_serialized_lock",
                               "timed_output_oracle": {
                                   "schema": "epyc.autokernel.timed_output_semantics.v1",
                                   "instrument_commit": _INSTRUMENT_COMMIT,
                                   "enabled_for_source_patch": True,
                                   "independent_of_early_unlock": True,
                                   "input_bank": "same_seed_anchor_candidate",
                                   "within_pair_output": "bitwise_equal",
                                   "cross_arm_output": "sealed_81bf_64bit_hash_equal",
                                   "scored_sample": (
                                       "min(first_tokens_per_s,second_tokens_per_s)"),
                                   "summary": "tokens_per_mean_protected_latency",
                                   "environment": {
                                       "AMD_SERIALIZE_KERNEL": "3",
                                       "AMD_SERIALIZE_COPY": "3",
                                       "GGML_CUDA_DISABLE_GRAPHS": "1"},
                                   "scope": "integrity_discovery_only",
                                   "production_throughput_authority": False}},
            "instrument_target_equality": {"path": str(target_equality[0]),
                                           "sha256": target_equality[1]},
            "production_runtime_snapshot_sha256": production_runtime_sha256,
            "mutable_roots": {
                "state": str(config.state_root),
                "evidence": str(config.evidence_root),
                "operations": str(config.operations_root),
                "build": str(config.build_root),
            },
            "device_id": config.device_id,
            "device_reservation": {
                "prebuild_admission": "nonblocking_acquire_verify_release_probe",
                "postbuild_admission": "nonblocking_operation_scoped_outer_claim",
                "held_across": ["correctness", "candidate_attribution",
                                "anchor_attribution", "throughput"],
                "inner_claim_mode": "borrowed_logical_phase_no_physical_release",
                "nested_physical_acquisitions": False,
                "physical_release_authority": "adapter_terminal_reservation_release",
                "busy_disposition": "durable_pending_exact_candidate_no_iteration",
            },
            "claim_journal": str(config.operations_root / "claims" / "device.jsonl")}
    body["graph_sha256"] = schemas.content_hash(body)
    path = config.state_root / "deployment-graph.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(body, sort_keys=True, indent=2) + "\n").encode()
    if path.exists():
        if path.is_symlink():
            raise DeploymentFactoryError("durable deployment graph is a symlink")
        try:
            durable = json.loads(path.read_bytes())
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise DeploymentFactoryError("durable deployment graph is malformed") from exc
        if durable.get("schema") == "epyc.autokernel.static_discovery_graph.v4":
            raise DeploymentFactoryError(
                "legacy path-bound deployment graph v4 cannot authorize execution; "
                "initialize a fresh v5 deployment")
        if path.read_bytes() != encoded:
            raise DeploymentFactoryError("durable deployment graph differs from current sealed graph")
    else:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    return path.resolve(), str(body["graph_sha256"])


def build_static_deployment_graph(config: deployment.DiscoveryDeployment) -> StaticDeploymentGraph:
    """Construct the sole live graph.  No registry/executor object is accepted."""
    config.revalidate()
    if (config.hypothesis_portfolio.value.sha256 != _PORTFOLIO_SEMANTIC_SHA256
            or config.hypothesis_portfolio.input.sha256 != _PORTFOLIO_FILE_SHA256
            or config.hypothesis_portfolio_contract.sha256
            != _PORTFOLIO_CONTRACT_SHA256):
        raise DeploymentFactoryError(
            "deployment selected an unreviewed hypothesis portfolio authority")
    target_equality = _target_source_equality_receipt(config)
    instrument_review = _instrument_review_receipt(config)
    execution_runtime_provenance = _execution_module_runtime_provenance()
    execution_modules = {
        name: {"logical_path": row["logical_path"], "sha256": row["sha256"]}
        for name, row in execution_runtime_provenance.items()
    }
    templates = _template_registry()
    try:
        hypothesis_portfolio.validate_template_authorability(
            config.hypothesis_portfolio.value, templates.version,
            _normalized_template_surfaces(templates, config.hypothesis_portfolio.value))
    except hypothesis_portfolio.PortfolioError as exc:
        raise DeploymentFactoryError(
            "portfolio exceeds the deployed template registry") from exc
    source_package = (_reviewed_source_package(config, templates)
                      if isinstance(config.instrument_commit, str) else None)
    surfaces = _normalized_template_surfaces(templates, config.hypothesis_portfolio.value)
    dispatch_authority = _portfolio_dispatch_authority(
        templates, config.hypothesis_portfolio.value)
    if (config.planner_context.value["reviewed_source_package_sha256"]
            != source_package.package_sha256
            or config.planner_context.value["template_registry_sha256"]
            != templates.registry_sha256
            or config.planner_context.value["template_surfaces"] != surfaces
            or config.planner_context.value["template_surfaces_sha256"]
            != schemas.content_hash(surfaces)
            or config.planner_context.value["portfolio_dispatch_authority"]
            != dispatch_authority):
        raise DeploymentFactoryError(
            "planner context differs from live reviewed source/template authority")
    registry = _static_registry(config, templates)
    production_snapshot = _require(
        registry["production_snapshot"][_STATIC_IDS["production_snapshot"]],
        ProductionSnapshotBinding, "production_snapshot")
    planner_runtime = codex_container_actor.runtime_identity(config.actor_wrapper.path)
    critic_runtime = claude_fable5_critic_actor.runtime_identity(
        config.critic_wrapper.path)
    critic_auth = _validate_critic_auth_source()
    planner_launcher_sha256 = _digest_regular(
        Path(codex_container_actor.__file__).resolve(), "Codex actor launcher")
    critic_launcher_sha256 = _digest_regular(
        Path(claude_fable5_critic_actor.__file__).resolve(),
        "Claude critic launcher")
    # owner_root_pid = this controller process: a sibling leg draining in our
    # OWN tree is not "foreign" (fixes the self-flagged-KFD crash, 2026-08-27).
    sampler = gpu_residency_sampler.Mi210ResidencySampler(owner_root_pid=os.getpid())
    executor = evidence.SubprocessCommandExecutor(
        residency_sampler=sampler,
        runtime_maps_sampler=discovery_static_registry.runtime_maps_sampler(),
        # Wait for the GPU to be free of foreign work before each timed leg,
        # instead of aborting the deployment when contention appears.
        preflight_clear=lambda: sampler.wait_until_clear())
    journal = device_claim.ClaimJournal(config.operations_root / "claims" / "device.jsonl")
    adapters = materialize(config, registry, correctness_executor=executor,
                           rocprof_executor=executor, claim_journal=journal,
                           runner_attest=_module_attestor(
                               execution_modules, execution_runtime_provenance))
    # Replace generic actor instances with byte/runtime-pinned equivalents.
    catalog = adapters["planner"].template_catalog
    telemetry = discovery_telemetry.DiscoveryTelemetry(config.operations_root / "live")
    adapters = dict(adapters)
    adapters["planner"] = controller.CodexPlanner(
        wrapper=config.actor_wrapper.path, environment=_SAFE_ACTOR_ENVIRONMENT,
        template_catalog=catalog, reviewed_sources=source_package,
        wrapper_sha256=config.actor_wrapper.sha256,
        runtime_identity=planner_runtime,
        actor_launcher_sha256=planner_launcher_sha256,
        telemetry=telemetry)
    adapters["critic"] = controller.ClaudeCritic(
        wrapper=config.critic_wrapper.path, environment=_SAFE_CRITIC_ENVIRONMENT,
        template_catalog=catalog, reviewed_sources=source_package,
        wrapper_sha256=config.critic_wrapper.sha256,
        runtime_identity=critic_runtime,
        actor_launcher_sha256=critic_launcher_sha256,
        telemetry=telemetry)
    receipt, digest = _seal_graph_receipt(
        config, planner_runtime, critic_runtime, templates,
        target_equality, instrument_review,
        source_package,
        execution_modules,
        production_snapshot.runtime_semantics_sha256,
        critic_auth)
    return StaticDeploymentGraph(config=config, adapters=MappingProxyType(adapters),
                                 registry_ids=_STATIC_IDS, graph_receipt=receipt,
                                 graph_sha256=digest)


class GpuDiscoveryLease:
    """Two-phase device admission and operation-scoped execution reservation."""
    def __init__(self, *, config: deployment.DiscoveryDeployment, mode: str,
                 claim_journal: Any, claim_acquirer: Callable[..., Any],
                 claim_verifier: Callable[[Mapping[str, Any]], object],
                 kfd_root: Path = _MI210_KFD_PROCS) -> None:
        if not kfd_root.is_absolute() or ".." in kfd_root.parts:
            raise DeploymentFactoryError("KFD process root must be an absolute path")
        self.config, self.mode = config, mode
        self.claim_journal = claim_journal
        self.claim_acquirer = claim_acquirer
        self.claim_verifier = claim_verifier
        self.kfd_root = kfd_root
        self._active: dict[str, Any] = {}
        self._campaigns: dict[str, str] = {}
        self._pending_probe_release: dict[str, Any] = {}

    def _foreign_kfd_pids(self) -> tuple[tuple[int, ...], str | None]:
        """Read the complete KFD process inventory or return a refusal code."""
        if self.kfd_root.is_symlink() or not self.kfd_root.is_dir():
            return (), "foreign_kfd_inventory_invalid"
        try:
            entries = tuple(self.kfd_root.iterdir())
        except OSError:
            return (), "foreign_kfd_inventory_unreadable"
        pids: list[int] = []
        for entry in entries:
            name = entry.name
            if (not name.isascii() or not name.isdecimal()
                    or name != str(int(name)) or int(name) <= 0
                    or entry.is_symlink() or not entry.is_dir()):
                return (), "foreign_kfd_inventory_invalid"
            pids.append(int(name))
        return tuple(sorted(set(pids))), None

    @staticmethod
    def _receipt(value: object, label: str) -> dict[str, Any]:
        if hasattr(value, "to_dict"):
            value = value.to_dict()  # type: ignore[union-attr]
        if not isinstance(value, Mapping):
            raise DeploymentFactoryError(f"{label} did not produce a device-claim receipt")
        try:
            return device_claim.ClaimReceipt.from_dict(value).to_dict()
        except (TypeError, ValueError) as exc:
            raise DeploymentFactoryError(f"{label} produced a malformed device-claim receipt") from exc

    @staticmethod
    def _passed(value: object) -> bool:
        if isinstance(value, bool):
            return value
        passed = getattr(value, "passed", None)
        if isinstance(passed, bool):
            return passed
        return (getattr(value, "outcome", None) == schemas.PASS
                or getattr(value, "status", None) == schemas.PASS)

    def _claim(self, operation_key: str, *, purpose: str, max_hold_s: float) -> Any:
        if not isinstance(operation_key, str) or not controller.HASH.fullmatch(operation_key):
            raise DeploymentFactoryError("device reservation requires a canonical operation key")
        campaign_id = self._campaigns.get(operation_key)
        if not isinstance(campaign_id, str) or not campaign_id.startswith("ak-"):
            raise DeploymentFactoryError("device reservation lacks the candidate campaign identity")
        return self.claim_acquirer(
            self.config.device_id, purpose=purpose,
            campaign_id=campaign_id,
            journal=self.claim_journal, holder_label="autokernel-discovery-controller",
            timeout_s=0.0, max_hold_s=max_hold_s)

    def _finish_probe_release(self, operation_key: str, claim: Any) -> dict[str, Any]:
        self._pending_probe_release[operation_key] = claim
        opened: dict[str, Any] | None = None
        try:
            opened = self._receipt(claim.receipt(), "admission probe before release")
        except DeploymentFactoryError:
            # Cleanup still proceeds for an acquired handle whose receipt is
            # malformed; the original validation error remains authoritative.
            pass
        try:
            try:
                released = self._receipt(claim.release(), "admission probe release")
            except BaseException:
                released = self._receipt(
                    claim.release(), "retried admission probe release")
        except BaseException:
            # Keep the exact handle: DeviceClaim's durable journal retry is
            # impossible through a reconstructed object.
            raise
        if not released.get("released_at") or getattr(claim, "held", None) is not False:
            raise DeploymentFactoryError("admission probe did not physically release")
        if opened is not None:
            comparable = tuple(key for key in opened if key != "released_at")
            if any(released.get(key) != opened.get(key) for key in comparable):
                raise DeploymentFactoryError("admission probe release changed claim identity")
        self._pending_probe_release.pop(operation_key, None)
        return released

    def admit(self, candidate: controller.PlannedCandidate, *,
              operation_key: str) -> Mapping[str, Any]:
        self.config.revalidate()
        campaign_id = candidate.source_manifest.campaign_id
        existing_campaign = self._campaigns.setdefault(operation_key, campaign_id)
        if existing_campaign != campaign_id:
            raise DeploymentFactoryError("operation key was rebound to another campaign")
        pending_probe = self._pending_probe_release.get(operation_key)
        if pending_probe is not None:
            self._finish_probe_release(operation_key, pending_probe)
        corpus = self.config.admission_policy.corpus
        profiles = [profile for profile in corpus.profiles
                    if (profile.model_path == str(self.config.model.path)
                        and profile.model_sha256 == self.config.model.sha256
                        and profile.device_id == self.config.device_id)]
        if len(profiles) != 1:
            raise DeploymentFactoryError("sealed admission policy has no unique configured model profile")
        profile = profiles[0]
        foreign_kfd_pids, kfd_refusal = self._foreign_kfd_pids()
        actual_bytes = self.config.model.path.stat().st_size
        request = gpu_load_admission.AdmissionRequest(
            effective_context_sha256=schemas.content_hash({
                "planner_context_sha256": self.config.planner_context.value["context_sha256"],
                "admission_policy_sha256": corpus.policy_sha256,
                "admission_policy_version": corpus.version}),
            model_path=str(self.config.model.path), model_sha256=self.config.model.sha256,
            model_bytes=actual_bytes, workload=profile.workload,
            calls_per_arm=profile.calls_per_arm, device_id=self.config.device_id,
            cold_load_host_bytes=profile.cold_load_host_bytes,
            worst_case_loads_per_interval=profile.worst_case_loads_per_interval,
            # This deployment is explicitly fallback-only and deliberately has
            # no telemetry authority.  Enabling overlap requires a new reviewed
            # policy/binding, not an ambient or caller-supplied observation.
            telemetry_observed=False, telemetry_age_ms=None,
            observed_headroom_bytes_per_s=None, telemetry_receipt_sha256=None)
        request = replace(request, foreign_kfd_pids=foreign_kfd_pids)
        advisory = None
        intent = candidate.experiment_intent
        if isinstance(intent, controller.GpuSourceExperimentIntent) and intent.load_mode_recommendation is not None:
            recommendation = intent.load_mode_recommendation
            known_examples = {row.example_id for row in getattr(corpus, "examples", ())}
            if not set(recommendation.example_ids).issubset(known_examples):
                raise DeploymentFactoryError("planner load-mode advisory cites an unknown sealed policy example")
            advisory = recommendation.mode
        decision = gpu_load_admission.arbitrate(corpus, request, actor_recommendation=advisory)
        if decision.mode == "hot_resident":
            raise DeploymentFactoryError("nonpersistent source discovery runner cannot claim hot residency")
        common = {"mode": decision.mode,
                "device_id": self.config.device_id,
                "operation_key": operation_key,
                "inference_window_lock": str(self.config.inference_window_lock),
                "model_sha256": self.config.model.sha256,
                "load_admission": decision.to_dict(),
                "promotion_claim": False}
        if kfd_refusal is not None:
            return {**common, "admitted": False, "phase": "prebuild_probe",
                    "reason": kfd_refusal, "foreign_kfd_pids": []}
        if foreign_kfd_pids:
            return {**common, "admitted": False, "phase": "prebuild_probe",
                    "reason": "foreign_kfd_busy",
                    "foreign_kfd_pids": list(foreign_kfd_pids)}
        try:
            probe = self._claim(
                operation_key, purpose="AutoKernel GPU discovery admission probe",
                max_hold_s=30.0)
        except device_claim.DeviceClaimTimeout as exc:
            return {**common, "admitted": False, "phase": "prebuild_probe",
                    "reason": "device_busy", "detail": str(exc)}
        try:
            opened = self._receipt(probe.receipt(), "admission probe")
            if not self._passed(self.claim_verifier(opened)):
                raise DeploymentFactoryError("admission probe was not verifiably held")
        except BaseException as primary:
            try:
                self._finish_probe_release(operation_key, probe)
            except BaseException as cleanup:
                raise DeploymentFactoryError(
                    f"admission probe validation failed ({primary}); release durability also failed") from cleanup
            raise
        released = self._finish_probe_release(operation_key, probe)
        return {**common, "admitted": True, "phase": "prebuild_probe",
                "device_claim_probe_open": opened,
                "device_claim_probe_released": released}

    def resume(self, candidate: controller.PlannedCandidate,
               stale_permit: Mapping[str, Any]) -> Mapping[str, Any]:
        operation_key = stale_permit.get("operation_key")
        if not isinstance(operation_key, str):
            raise DeploymentFactoryError("stale permit lacks its operation key")
        fresh = self.admit(candidate, operation_key=operation_key)
        foreign_wait = str(stale_permit.get("reason", "")).startswith("foreign_kfd_")
        for key in ("mode", "device_id", "inference_window_lock", "model_sha256",
                    "promotion_claim", "operation_key"):
            if fresh.get(key) != stale_permit.get(key):
                raise DeploymentFactoryError("resumed device admission changed sealed policy authority")
        if not foreign_wait and fresh.get("load_admission") != stale_permit.get("load_admission"):
            raise DeploymentFactoryError("resumed device admission changed sealed policy authority")
        if foreign_wait:
            def stable(value: object) -> dict[str, Any]:
                row = value if isinstance(value, Mapping) else {}
                profile = row.get("profile") if isinstance(row.get("profile"), Mapping) else {}
                request = row.get("request") if isinstance(row.get("request"), Mapping) else {}
                return {"policy_file_sha256": row.get("policy_file_sha256"),
                        "policy_sha256": row.get("policy_sha256"),
                        "policy_version": row.get("policy_version"),
                        "profile_id": profile.get("profile_id"),
                        "profile_model_sha256": profile.get("model_sha256"),
                        "request_context_sha256": request.get("effective_context_sha256"),
                        "request_model_sha256": request.get("model_sha256"),
                        "request_device_id": request.get("device_id"),
                        "promotion_claim": row.get("promotion_claim")}
            if stable(fresh.get("load_admission")) != stable(
                    stale_permit.get("load_admission")):
                raise DeploymentFactoryError(
                    "resumed foreign-KFD wait changed sealed policy authority")
        return fresh

    def reserve(self, operation_key: str) -> Mapping[str, Any]:
        existing = self._active.get(operation_key)
        if existing is not None:
            opened = self._receipt(existing.receipt(), "active reservation")
            if existing.held and self._passed(self.claim_verifier(opened)):
                return opened
            raise DeploymentFactoryError("operation reservation is present but not verifiably held")
        if self._active:
            raise DeploymentFactoryError("one deployment cannot hold two operation reservations")
        def kfd_wait() -> controller.ResourceWait | None:
            foreign, refusal = self._foreign_kfd_pids()
            if refusal is None and not foreign:
                return None
            reason = refusal or "foreign_kfd_busy"
            return controller.ResourceWait(
                "foreign KFD inventory prevents GPU reservation",
                receipt={"admitted": False, "phase": "pre_executor_reservation",
                         "reason": reason, "foreign_kfd_pids": list(foreign),
                         "device_id": self.config.device_id,
                         "operation_key": operation_key,
                         "promotion_claim": False})
        wait = kfd_wait()
        if wait is not None:
            raise wait
        try:
            claim = self._claim(
                operation_key, purpose="AutoKernel GPU source proof and throughput",
                max_hold_s=3600.0)
        except device_claim.DeviceClaimTimeout as exc:
            raise controller.ResourceWait(
                "device became busy after the prebuild probe",
                receipt={"admitted": False, "phase": "pre_executor_reservation",
                         "reason": "device_busy", "detail": str(exc),
                         "device_id": self.config.device_id,
                         "operation_key": operation_key,
                         "promotion_claim": False}) from exc
        # Register cleanup ownership before parsing any caller-controlled
        # receipt or invoking a verifier that may raise.
        self._active[operation_key] = claim
        try:
            opened = self._receipt(claim.receipt(), "operation reservation")
            if not self._passed(self.claim_verifier(opened)):
                raise DeploymentFactoryError("operation reservation was not verifiably held")
            wait = kfd_wait()
            if wait is not None:
                raise wait
        except BaseException as primary:
            try:
                self.release(operation_key)
            except BaseException as cleanup:
                raise DeploymentFactoryError(
                    f"operation reservation validation failed ({primary}); release durability also failed") from cleanup
            raise
        return opened

    def borrower(self, operation_key: str) -> Callable[..., Any]:
        def acquire(device_id: str, **kwargs: Any) -> Any:
            claim = self._active.get(operation_key)
            if (claim is None or not claim.held or device_id != self.config.device_id
                    or kwargs.get("campaign_id") != self._campaigns.get(operation_key)):
                raise DeploymentFactoryError("borrowed device claim lacks its held outer reservation")
            opened = self._receipt(claim.receipt(), "borrowed outer reservation")
            if not self._passed(self.claim_verifier(opened)):
                raise DeploymentFactoryError("borrowed outer reservation is no longer held")
            return _BorrowedDeviceClaim(opened)
        return acquire

    def release(self, operation_key: str) -> Mapping[str, Any] | None:
        claim = self._active.get(operation_key)
        if claim is None:
            return None
        opened: dict[str, Any] | None = None
        try:
            opened = self._receipt(claim.receipt(), "operation reservation before release")
        except DeploymentFactoryError:
            pass
        try:
            released = self._receipt(claim.release(), "operation reservation release")
        except BaseException:
            released = self._receipt(
                claim.release(), "retried operation reservation release")
        if not released.get("released_at") or getattr(claim, "held", None) is not False:
            raise DeploymentFactoryError("operation reservation did not physically release")
        if opened is not None:
            comparable = tuple(key for key in opened if key != "released_at")
            if any(released.get(key) != opened.get(key) for key in comparable):
                raise DeploymentFactoryError("operation reservation release changed claim identity")
        self._active.pop(operation_key, None)
        return released


class _BorrowedDeviceClaim:
    """Logical subclaim whose physical exclusion is owned by the outer claim."""
    borrowed_outer_reservation = True
    def __init__(self, opened: Mapping[str, Any]) -> None:
        self._opened = device_claim.ClaimReceipt.from_dict(opened)
        self._phase_end: dict[str, Any] | None = None

    @property
    def held(self) -> bool:
        return self._phase_end is None

    def receipt(self) -> device_claim.ClaimReceipt:
        return self._opened

    def release(self) -> Mapping[str, Any]:
        if self._phase_end is None:
            ended_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            self._phase_end = {
                "schema": evidence.BORROWED_PHASE_SCHEMA,
                "mode": "borrowed_outer_reservation",
                "outer_claim_id": self._opened.claim_id,
                "device_id": self._opened.device_id,
                "campaign_id": self._opened.campaign_id,
                "phase_ended_at": ended_at,
                "physical_release": False,
            }
        return dict(self._phase_end)


def _require(value: object, type_: type, label: str) -> Any:
    if not isinstance(value, type_):
        raise DeploymentFactoryError(f"registry entry {label} has wrong typed binding")
    return value

_FORBIDDEN_MUTATION_PREFIXES = ("tools/", "examples/", "scripts/", "tests/", "cmake/",
                                "CMakeLists.txt", "models/", "recipes/", "artifacts/",
                                "benchmark/", "evaluator/", "profiler/")
# The GPU source lane never lets a planner touch generic GGML dispatch, build
# files, tests, or the reward path.  A reviewed HIP kernel surface is the one
# narrowly scoped exception.
_GPU_KERNEL_EXTENSIONS = frozenset({".cu", ".cuh", ".hip", ".hpp"})

def _validate_source_scope(candidate: controller.PlannedCandidate,
                           template: ExperimentTemplate | None = None) -> None:
    manifest = candidate.source_manifest
    if manifest.source_tree != "llama.cpp":
        raise DeploymentFactoryError("discovery source patch must target the allowlisted llama.cpp scope")
    if template is None or len(manifest.declared_files) != 1:
        raise DeploymentFactoryError(
            "discovery intent must select one exact reviewed file")
    for path in manifest.declared_files:
        if (path.startswith(_FORBIDDEN_MUTATION_PREFIXES) or template is None
                or path not in template.allowed_files
                or Path(path).suffix not in _GPU_KERNEL_EXTENSIONS
                or "CMake" in Path(path).name):
            raise DeploymentFactoryError("discovery patch may only modify allowlisted GGML kernel sources")
        symbols = set(manifest.declared_symbols[path])
        if ("<file-scope>" in symbols
                or not symbols.issubset(template.allowed_symbols.get(path, frozenset()))):
            raise DeploymentFactoryError("discovery patch symbols exceed the reviewed kernel template")


def materialize(config: deployment.DiscoveryDeployment, registry: Mapping[str, Mapping[str, object]], *,
                correctness_executor: evidence.CommandExecutor, rocprof_executor: evidence.CommandExecutor,
                claim_journal: device_claim.ClaimJournal,
                claim_acquirer: Callable[..., Any] = device_claim.acquire_device_claim,
                claim_verifier: Callable[[Mapping[str, Any]], object] = device_claim.check_device_claim_held,
                runner_attest: Callable[[], None] = lambda: None,
                receipt_series: Callable[[controller.PlannedCandidate, controller.SealedScreen], tuple[controller.SealedScreen, ...]] = lambda _candidate, current: (current,)
                ) -> dict[str, Any]:
    resolved = deployment.resolve_registry(config, registry)
    env = _require(resolved.environment_profile, EnvironmentProfile, "environment_profile")
    source = _require(resolved.source_builder, SourceBuilderBinding, "source_builder")
    plans = _require(resolved.evidence_plan, EvidencePlanBinding, "evidence_plan")
    runner = _require(resolved.runner_args, RunnerArgsBinding, "runner_args")
    lease_binding = _require(resolved.inference_window_lease, InferenceWindowLeaseBinding, "inference_window_lease")
    snapshot = _require(resolved.production_snapshot, ProductionSnapshotBinding, "production_snapshot")
    templates = _require(resolved.experiment_template_registry, ExperimentTemplateRegistry,
                         "experiment_template_registry")
    if templates.registry_sha256 != config.experiment_template_registry_sha256:
        raise DeploymentFactoryError("experiment template registry differs from sealed deployment digest")
    lease = lease_binding.make(
        config, claim_journal=claim_journal, claim_acquirer=claim_acquirer,
        claim_verifier=claim_verifier)
    # Actors are not dependency-injected: a caller supplied object could attest
    # any model.  The deployment wrapper digest/environment profile are the sole
    # authority for the exact Sol planner and Fable 5 critic identities.
    catalog = {key: {"template_id": template.template_id,
                     "target_surface": template.target_surface,
                     "target_symbol": template.target_symbol,
                     "correctness_id": template.correctness_id,
                     "dispatch_id": template.dispatch_id,
                     "allowed_files": sorted(template.allowed_files),
                     "allowed_symbols": {path: sorted(symbols)
                                         for path, symbols in template.allowed_symbols.items()},
                     "source_workspace_paths": {
                         path: f"reviewed-source/{path}" for path in template.allowed_files},
                     "profile_anchor_dispatch": [vars(row)
                                                 for row in template.dispatch.anchor_exact],
                     "candidate_dispatch_authoring": (
                         "expected_dispatch is the exact deployed rocprofv3 anchor array from the "
                         "controller-owned portfolio binding; never replace it with predicted "
                         "candidate routes. Topology-changing candidate cells are derived and "
                         "validated by the controller after authorization."),
                     "semantics": dict(template.semantics)}
               for key, template in templates.templates.items()}
    source_package = (_reviewed_source_package(config, templates)
                      if isinstance(config.instrument_commit, str) else None)
    planner_runtime = codex_container_actor.runtime_identity(config.actor_wrapper.path)
    critic_runtime = claude_fable5_critic_actor.runtime_identity(
        config.critic_wrapper.path)
    _validate_critic_auth_source()
    planner = controller.CodexPlanner(
        wrapper=config.actor_wrapper.path, environment=env.values,
        template_catalog=catalog, reviewed_sources=source_package,
        wrapper_sha256=config.actor_wrapper.sha256,
        runtime_identity=planner_runtime,
        actor_launcher_sha256=_digest_regular(
            Path(codex_container_actor.__file__).resolve(),
            "Codex actor launcher"))
    critic = controller.ClaudeCritic(wrapper=config.critic_wrapper.path,
                                     environment=_SAFE_CRITIC_ENVIRONMENT,
                                     template_catalog=catalog,
                                     reviewed_sources=source_package,
                                     wrapper_sha256=config.critic_wrapper.sha256,
                                     runtime_identity=critic_runtime,
                                     actor_launcher_sha256=_digest_regular(
                                         Path(claude_fable5_critic_actor.__file__).resolve(),
                                         "Claude critic launcher"))

    def build(candidate: controller.PlannedCandidate, authorization: Any, permit: Mapping[str, Any]):
        config.revalidate()
        runner_attest()
        template = templates.resolve(candidate.experiment_intent)
        _validate_source_scope(candidate, template)
        if config.c6_admission is True and not _c6_route_reviewed(template):
            raise controller.C6OperatorUnsupportedRefusal(
                "native C6 has no reviewed route for "
                f"{template.template_id!r} before build")
        if config.c6_admission is True:
            _require_c6_reachable_symbols(candidate, template)
        candidate.source_manifest.bind(
            proposal=candidate.proposal, campaign_id=candidate.source_manifest.campaign_id,
            candidate_id=candidate.source_manifest.candidate_id,
            production_base_commit=config.production_head,
            instrument_commit=config.instrument_commit)
        permit = {**permit, "instrument_branch": config.instrument_branch,
                  "deployment_config_semantic_sha256": config.config_sha256}
        if _SUPERVISED_BUILD_AUTHORITY is not None:
            permit["deployment_config_canonical_sha256"] = (
                _SUPERVISED_BUILD_AUTHORITY[
                    "deployment_config_canonical_sha256"])
            permit["supervised_build_authority"] = json.loads(json.dumps(
                dict(_SUPERVISED_BUILD_AUTHORITY), sort_keys=True))
        snapshot.revalidate()
        operation_key = permit.get("operation_key")
        if not isinstance(operation_key, str):
            raise DeploymentFactoryError("source build permit lacks an operation key")
        # Seal the exact manifest bytes in the adapter-owned operation namespace
        # before an expensive source builder can be entered.  Evidence binding
        # later reopens this same file and refuses any intervening mutation.
        _manifest_file_for_operation(config, candidate, operation_key)
        # Re-open the reviewed source-level capability before entering the
        # expensive builder.  The builder still executes and receipts both
        # exact binaries after compilation; this early gate prevents a known
        # incompatible instrument source from consuming a build transaction.
        _instrument_review_receipt(config)
        return source.build(candidate, authorization, permit)
    def plan(candidate: controller.PlannedCandidate, build_: controller.GpuSourceBuild,
             permit: Mapping[str, Any]):
        config.revalidate()
        runner_attest()
        # Re-open the builder receipt at every evidence boundary.  In
        # particular an S2/cache path must not inherit S1's root authority.
        from . import discovery_static_registry
        discovery_static_registry.verify_build_authority(
            build_, production_path=config.production_path,
            production_branch=config.production_branch,
            production_commit=config.production_head,
            instrument_path=config.instrument_path,
            instrument_branch=config.instrument_branch,
            instrument_commit=config.instrument_commit)
        template = templates.resolve(candidate.experiment_intent)
        try:
            repetition = permit.get("repetition")
            if repetition not in {1, 2}:
                raise DeploymentFactoryError(
                    "evidence plan lacks its controller-owned repetition")
            result = plans.build(candidate, build_, template, repetition)
            expected_dispatch = template.bind_dispatch(candidate.experiment_intent)
            if (result.dispatch != expected_dispatch
                    or result.model_sha256 != config.model.sha256):
                raise DeploymentFactoryError(
                    "evidence plan does not bind configured model/selected reviewed template")
        except (DeploymentFactoryError,
                discovery_static_registry.StaticRegistryError,
                evidence.EvidenceProducerError) as exc:
            # plan_factory is invoked before the adapter acquires the outer GPU
            # reservation or creates a proof/runner artifact.  Preserve the
            # completed build terminal, but classify this exact boundary as a
            # safe typed refusal rather than an ambiguous operation crash.
            raise controller.PostBuildEvidencePlanRefusal(
                f"post-build evidence plan refused before execution: {exc}") from exc
        return result
    def args(candidate: controller.PlannedCandidate, build_: controller.GpuSourceBuild, permit: Mapping[str, Any]):
        config.revalidate()
        runner_attest()
        operation_key = permit.get("operation_key")
        if (not isinstance(operation_key, str)
                or build_.operation_key != operation_key):
            raise DeploymentFactoryError(
                "source build operation identity differs from the controller permit")
        if (build_.measurement_binary is None or build_.common_loader_dir is None
                or build_.anchor_loader_dir is None or build_.candidate_loader_dir is None
                or build_.reward_runtime_sha256 is None or build_.operation_key is None
                or build_.build_key is None
                or build_.materialization_receipt is None or build_.materialization_sha256 is None
                or build_.anchor_source_tree_receipt is None or build_.anchor_source_tree_sha256 is None
                or build_.candidate_source_tree_receipt is None or build_.candidate_source_tree_sha256 is None
                or build_.teardown_receipt is None or build_.teardown_sha256 is None):
            raise DeploymentFactoryError("source build lacks sealed runtime/materialization/teardown receipts")
        result = runner.build(candidate, build_, permit)
        return _bind_runner_runtime_authority(config, build_, permit, result)
    screener = gpu_source_adapter.build_governed_gpu_source_adapter(
        operations_root=config.operations_root, build_source=build, plan_factory=plan,
        args_factory=args, correctness_executor=correctness_executor,
        rocprof_executor=rocprof_executor, claim_journal=claim_journal,
        claim_acquirer=claim_acquirer, claim_verifier=claim_verifier,
        claim_timeout_s=config.claim_timeout_s, receipt_series=receipt_series,
        reservation_manager=lease,
        protected_roots=(config.production_path, config.instrument_path),
        protected_files=snapshot.files, runner_attest=runner_attest)
    return controller.build_controller_adapters(planner=planner, critic=critic, screener=screener, lease=lease)


def controller_config(config: deployment.DiscoveryDeployment, *, dry_run: bool = False) -> controller.ControllerConfig:
    """The deployment receipt is the sole source of controller configuration."""
    config.revalidate()
    c6_kwargs: dict[str, Any] = {}
    if config.c6_admission is True:
        _require_c6_iteration_budget(
            config.hypothesis_portfolio.value, _template_registry(),
            config.max_iterations)
        c6_kwargs = dict(
            c6_admission_store_path=config.evidence_root / "c6-admission.jsonl",
            c6_admission_alpha=1.2,
            c6_admission_beta=1.2,
            c6_roofline_authority=(lambda facts_path: {
                "schema": "epyc.autokernel.c6_roofline_authority.v1",
                "gpu_part": "gfx90a",
                "facts_path": str(facts_path),
                "facts_sha256": _digest_regular(
                    facts_path, "AutoKernel substrate facts"),
                "workload": "decode_tg128",
                "batch_size": 1,
                "dense_model_bytes_per_token": True,
            })((Path(__file__).resolve().parent.parent / "substrate_facts.json").resolve()),
            c6_reopen_when=(
                "candidate_commit, anchor_commit, evaluator_commit, or exact "
                "measurement frame changes"),
            c6_evaluator_commit=config.instrument_commit,
        )
    return controller.ControllerConfig(
        **c6_kwargs,
        output_root=config.state_root, evidence_root=config.evidence_root,
        max_iterations=config.max_iterations,
        # Hybrid discovery: sealed deployment decides, not a caller argument.
        autonomous_discovery=config.autonomous_discovery,
        nomination_threshold=config.nomination_threshold, dry_run=dry_run,
        planner_context={**config.planner_context.value,
                         "admission_policy": _plain(config.admission_policy.value)},
        planner_context_sha256=schemas.content_hash({
            "planner_context_sha256": config.planner_context.value["context_sha256"],
            "admission_policy_sha256": config.admission_policy.corpus.policy_sha256,
            "admission_policy_version": config.admission_policy.corpus.version,
            "deployment_identity_sha256": config.config_sha256}),
        production_base_commit=config.production_head,
        instrument_commit=config.instrument_commit,
        # CH-2: the sealed deployment already owns the frozen production tree, so the
        # champion seed takes its anchor from the same place the build does rather than
        # inventing a second truth. The digests are the ratified pins from
        # scripts/session/verify_llama_cpp.sh; supplying them is what prevents seeding a
        # champion off an unratified build.
        production_tree_path=config.production_path,
        production_binary_sha256=_RATIFIED_PRODUCTION_SERVER_SHA256,
        experiment_template_registry_sha256=config.experiment_template_registry_sha256,
        admission_corpus_sha256=config.admission_policy.value["policy_sha256"],
        admission_corpus_version=config.admission_policy.corpus.version,
        deployment_identity_sha256=config.config_sha256,
        hypothesis_portfolio=config.hypothesis_portfolio.value,
        hypothesis_portfolio_sha256=config.hypothesis_portfolio.value.sha256,
        # The sealed deployment digest, not a caller argument, namespaces all
        # controller/worktree/receipt identities across concurrent deployments.
        campaign_id=f"ak-discovery-{config.config_sha256[:16]}")


def deployment_main(argv: list[str] | None = None) -> int:
    """Config-only launcher; no caller can inject a registry or executor."""
    global _SUPERVISED_BUILD_AUTHORITY
    _SUPERVISED_BUILD_AUTHORITY = None
    parser = argparse.ArgumentParser(description=__doc__)
    authority = parser.add_mutually_exclusive_group(required=True)
    authority.add_argument("--deployment")
    authority.add_argument("--initialize-bundle",
                           help="emit the fixed-site sealed deployment bundle")
    parser.add_argument("--c6-admission", action="store_true",
                        help="enable the native C6 oracle/candidate gate and admission")
    parser.add_argument("--autonomous", action="store_true",
                        help="hybrid discovery: treat the sealed portfolio as a priority "
                             "seed and let the planner propose its own mechanisms once it "
                             "is spent (bundle initialization only)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validate-only", action="store_true")
    modes.add_argument("--dry-run", action="store_true",
                       help="alias for validate-only; never calls an actor or hardware")
    parser.add_argument("--supervised-config-fd", type=int,
                        help=argparse.SUPPRESS)
    parser.add_argument("--supervised-authority-fd", type=int,
                        help=argparse.SUPPRESS)
    parser.add_argument("--supervisor-runtime-root", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    supervised = (args.supervised_config_fd, args.supervised_authority_fd,
                  args.supervisor_runtime_root)
    if any(value is not None for value in supervised) and \
            not all(value is not None for value in supervised):
        parser.error("supervised config, authority, and runtime root must be paired")
    if args.initialize_bundle:
        if args.validate_only or args.dry_run:
            parser.error("bundle initialization does not accept execution flags")
        result = initialize_static_deployment_bundle(
            Path(args.initialize_bundle), autonomous_discovery=bool(args.autonomous),
            c6_admission=bool(args.c6_admission))
        print(json.dumps({"status": "initialized", "inference_executed": False,
                          "deployment": str(result)}, sort_keys=True))
        return 0
    sealed_bytes = None
    if args.supervised_config_fd is not None:
        sealed_bytes, authority = discovery_supervisor.verified_supervised_launch(
            Path(args.supervisor_runtime_root), args.supervised_config_fd,
            args.supervised_authority_fd)
        _SUPERVISED_BUILD_AUTHORITY = authority
        discovery_supervisor.verify_imported_execution_modules(
            Path(args.supervisor_runtime_root),
            _execution_module_runtime_provenance())
    config = deployment.load_deployment_config(
        Path(args.deployment), sealed_bytes=sealed_bytes)
    graph = build_static_deployment_graph(config)
    if args.validate_only or args.dry_run:
        print(json.dumps({"status": "validated", "inference_executed": False,
                          "graph_receipt": str(graph.graph_receipt),
                          "graph_sha256": graph.graph_sha256}, sort_keys=True))
        return 0
    controller.run_controller(controller_config(config), **dict(graph.adapters))
    return 0


def main() -> int:
    return deployment_main()


if __name__ == "__main__":
    raise SystemExit(main())
