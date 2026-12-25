"""Local Git, actor, and profiler inputs for deployment tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from unittest import mock

from ..controller import discovery_deployment_factory as F


def _git(root, *args, **kwargs):
    return subprocess.run(
        ("git", "-C", str(root), *args), check=True, capture_output=True, **kwargs
    ).stdout.decode().strip()


def _import_sources(root, branch, files, *, parent=None):
    # Fast-import constructs actual Git objects without user config or hooks.
    stream = (
        f"commit refs/heads/{branch}\n"
        "committer AutoKernel Fixture <fixture@example.invalid> 1 +0000\n"
        "data 7\nfixture\n"
    ).encode()
    if parent is not None:
        stream += f"from {parent}\n".encode()
    for relative, content in files.items():
        stream += f"M 100644 inline {relative}\ndata {len(content)}\n".encode()
        stream += content + b"\n"
    _git(root, "fast-import", input=stream + b"\ndone\n")
    return _git(root, "rev-parse", f"refs/heads/{branch}")


def _reviewed_sources():
    directory = "ggml/src/ggml-cuda"
    files = {path: f"// fixture: {path}\n".encode() for path in F._TARGET_SOURCE_SHA256}
    files[f"{directory}/mmvq.cu"] += b"void ggml_cuda_op_mul_mat_vec_q() {}\n"
    files[f"{directory}/norm.cu"] += b"void ggml_cuda_op_rms_norm() {}\n"
    return files


def _patch_test_inputs(case, module, **values):
    for name, value in values.items():
        patcher = mock.patch.object(module, name, value)
        patcher.start()
        case.addCleanup(patcher.stop)


def _instrument_pins(root, *, parent_repo=None):
    branch = "fixture-instrument"
    root.mkdir()
    _git(root, "init", "--object-format=sha1")
    parent = None
    if parent_repo is not None:
        _git(root, "fetch", str(parent_repo), "HEAD")
        parent = _git(root, "rev-parse", "FETCH_HEAD")
    files = _reviewed_sources()
    review_blobs = {
        "_INSTRUMENT_TEST_SOURCE_SHA256": "tests/test-backend-ops.cpp",
        "_READY_CONTINUE_CONTRACT_SHA256": "tests/test-autokernel-ready-continue-contract.py",
        "_INSTRUMENT_BENCH_SOURCE_SHA256": "tools/llama-bench/llama-bench.cpp",
        "_INSTRUMENT_BENCH_README_SHA256": "tools/llama-bench/README.md",
    } if parent is not None else {}
    review_files = {path: f"// fixture: {path}\n".encode() for path in review_blobs.values()}
    commit = _import_sources(root, branch, {**files, **review_files}, parent=parent)
    pins = dict(
        _INSTRUMENT_PATH=root, _INSTRUMENT_BRANCH=branch, _INSTRUMENT_COMMIT=commit,
        _TARGET_SOURCE_SHA256={
            path: hashlib.sha256(content).hexdigest() for path, content in files.items()
        },
    )
    if parent is not None:
        diff = subprocess.run(
            ("git", "-C", str(root), "diff", "--binary", f"{parent}..{commit}"),
            check=True, capture_output=True,
        ).stdout
        pins.update(
            _INSTRUMENT_DIFF_SHA256=hashlib.sha256(diff).hexdigest(),
            _INSTRUMENT_DIFF_PATH_COUNT=len(review_files),
            _INSTRUMENT_DIFF_PATHS_SHA256=F._diff_paths_digest(review_files),
            **{name: hashlib.sha256(review_files[path]).hexdigest()
               for name, path in review_blobs.items()},
        )
    return pins


def _reviewed_instrument(case, root):
    pins = _instrument_pins(root)
    _patch_test_inputs(case, F, **pins)
    return pins["_INSTRUMENT_PATH"], pins["_INSTRUMENT_BRANCH"], pins["_INSTRUMENT_COMMIT"]


def _production_binaries(production):
    for flavor in ("build", "build-hip"):
        binary_dir = production / flavor / "bin"
        binary_dir.mkdir(parents=True)
        for name in ("llama-server", "llama-bench"):
            shutil.copyfile("/bin/true", binary_dir / name)
        if flavor == "build-hip":
            shutil.copyfile("/bin/true", binary_dir / "libggml-hip.so.0")


def _production_pins(root):
    production = root / "production"
    production.mkdir()
    branch = "fixture-production"
    _git(production, "init", "--object-format=sha1", "--initial-branch", branch)
    head = _import_sources(production, branch, _reviewed_sources())
    _git(production, "reset", "--hard", head)
    return dict(FROZEN_PRODUCTION_PATH=production, FROZEN_PRODUCTION_BRANCH=branch,
                FROZEN_PRODUCTION_HEAD=head)


def _freeze_fixture(case, root):
    pins = _production_pins(root)
    _patch_test_inputs(case, F.deployment, **pins)
    return (pins["FROZEN_PRODUCTION_PATH"], pins["FROZEN_PRODUCTION_BRANCH"],
            pins["FROZEN_PRODUCTION_HEAD"])


def _bundle_pins(root):
    production_pins = _production_pins(root)
    production = production_pins["FROZEN_PRODUCTION_PATH"]
    instrument_pins = _instrument_pins(root / "instrument", parent_repo=production)
    _production_binaries(production)
    model = F.deployment.workload_contract.write_minimal_gguf(root / "model.gguf")
    wrapper = root / "codex-package" / "bin" / "codex.js"
    wrapper.parent.mkdir(parents=True)
    critic = root / "fixture-critic"
    actor = F.codex_container_actor
    native = wrapper.parent.parent / actor.CODEX_NATIVE_RELATIVE
    native.parent.mkdir(parents=True)
    for executable in (wrapper, critic, native, native.with_name(actor.CODE_MODE_HOST_NAME)):
        executable.write_bytes(b"#!/bin/sh\nexit 77\n")
        executable.chmod(0o700)
    return production_pins, dict(
        **instrument_pins, _SITE_MODEL=model, _SITE_ACTOR_WRAPPER=wrapper,
        _SITE_CRITIC_LOCAL=critic, _SITE_WINDOW_LOCK=root / "window.lock",
    )


def _bundle_site(case, root):
    production, factory = _bundle_pins(root)
    _patch_test_inputs(case, F.deployment, **production)
    _patch_test_inputs(case, F, **factory, _SITE_CRITIC_WRAPPER=factory["_SITE_CRITIC_LOCAL"])


def _runtime_pins(root):
    auth = root / "auth"
    auth.mkdir(mode=0o700)
    carrier = auth / ".credentials.json"
    carrier.write_bytes(b'{"claudeAiOauth":{"accessToken":"fixture"}}')
    carrier.chmod(0o600)
    python = Path(sys.executable).resolve(strict=True)
    profiler_pins = {"_ROCPROF_V3_PYTHON": python,
                     "_ROCPROF_V3_PYTHON_SHA256": hashlib.sha256(python.read_bytes()).hexdigest()}
    sdk, aql, pci = (root / name for name in ("sdk", "aql", "pci"))
    for directory in (sdk, aql, pci):
        directory.mkdir()
    profiler_pins.update(_ROCPROF_V3_SDK=sdk, _ROCPROF_V3_OLD_LIB=aql,
                         _ROCPROF_V3_PCI_LIB_DIR=pci)
    for suffix, directory in (("", sdk), ("_PACKAGE", sdk), ("_SDK_LIB", sdk),
                              ("_TOOL_LIB", sdk), ("_AQL_LIB", aql), ("_HSA_LIB", sdk),
                              ("_REGISTER_LIB", sdk), ("_PCI_LIB", pci)):
        name = f"_ROCPROF_V3{suffix}"
        path = directory / name.lower().lstrip("_")
        path.write_bytes(name.encode())
        profiler_pins[name] = path
        profiler_pins[name + "_SHA256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"_SITE_CLAUDE_AUTH_ROOT": auth, **profiler_pins}


def stage_supervised_site(source_root, site_root):
    """Provide identical fixture pins to direct and root-sealed subprocesses."""
    production, factory = _bundle_pins(site_root)
    factory.update(_runtime_pins(site_root))
    docker = site_root / "docker"
    docker.write_bytes(b"fixture docker")
    ca = site_root / "ca.pem"
    ca.write_bytes(b"fixture CA")

    scratch = site_root / "source"
    scripts = scratch / "scripts"
    shutil.copytree(
        source_root / "scripts", scripts,
        ignore=shutil.ignore_patterns(
            "__pycache__", "CLAUDE.md", "AGENTS.md", "OPERATING_CONSTRAINTS.md",
            "SESSION_LIFECYCLE.md", "BUS_PROTOCOL.md",
        ),
    )
    # The supervisor seals and imports this scratch package in both processes.
    # Only the site data is substituted; validation and attestation remain real.
    with (scripts / "__init__.py").open("a", encoding="utf-8") as bootstrap:
        bootstrap.write(
            "\nfrom pathlib import PosixPath\n"
            "from .kernel_rnd.autokernel.controller import (\n"
            "    _site_pins, codex_container_actor, discovery_deployment, gpu_source_evidence)\n"
            f"vars(_site_pins).update({factory!r})\n"
            f"vars(discovery_deployment).update({production!r})\n"
            "gpu_source_evidence.ROCPROF_V3_PYTHON = _site_pins._ROCPROF_V3_PYTHON\n"
            f"codex_container_actor.DOCKER_EXECUTABLE = {str(docker)!r}\n"
            f"codex_container_actor.CA_CERTIFICATE_PATH = {ca!r}\n"
        )
    return scratch
