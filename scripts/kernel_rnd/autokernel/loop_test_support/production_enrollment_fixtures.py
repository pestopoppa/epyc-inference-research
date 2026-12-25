"""Shared fixtures for production enrollment tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..loop import production_enrollment as pe
from ..loop.production_enrollment import CAMPAIGN_CONFIG_SCHEMA, EXPORT_SCHEMA
from ..loop.resolved_recipe import ENVIRONMENT_POLICY_SCHEMA


def _export(tmp_path: Path, *, compatible: bool = False, backend: str = "cpu") -> dict:
    build = tmp_path / "build"
    model = tmp_path / "model.gguf"
    executable = build / "bin" / "llama-server"
    dso = build / "bin" / "libggml.so"
    device = "none" if backend == "cpu" else "ROCm0"
    command = [str(executable), "-m", str(model), "--host", "127.0.0.1",
               "--port", "8070", "-np", "2", "-c", "4096", "-t", "4",
               "-ub", "2048", "--flash-attn", "on", "--jinja", "-ctk", "q8_0",
               "-ctv", "q8_0", "--no-mmap", "--spec-type", "draft-mtp",
               "--spec-draft-n-max", "4", "--reasoning", "off",
               "--slot-save-path", str(tmp_path / "slots"), "--device", device,
               "--device-draft", device]
    if backend == "gpu":
        command[command.index("--device"):command.index("--device")] = ["-ngl", "all"]
    prefix = ["numactl", "--interleave=all", "--", "taskset", "-c", "0-3"]
    environment = {"LD_LIBRARY_PATH": str(build / "bin"), "OMP_PROC_BIND": "spread"}
    target = {
        "target_id": "frontdoor@8070", "status": "ready", "backend": backend,
        "primary_role": "frontdoor", "aliases": ["worker_summarize"],
        "obligations": ["frontdoor", "worker_summarize"], "optional_seed": False,
        "workload": {"np": "2", "context": "4096", "threads": "4"},
        "speculation": "draft-mtp",
        "port": 8070, "argv": prefix + command, "command_argv": command,
        "environment": environment,
        "environment_unsets": [], "numa_instance": 0,
        "topology": {"argv_prefix": prefix},
        "runtime_requirements": {"binary_dir": None, "ld_library_path": []},
        "source_revisions": {"launcher": "rev"},
        "source_revision_kinds": {"launcher": "caller_declared"},
        "artifacts": [
            {"use": "model", "path": str(model), "sha256": "1" * 64},
            {"use": "executable", "path": str(executable), "sha256": "2" * 64},
            {"use": "dso", "path": str(dso), "sha256": "3" * 64}],
    }
    del compatible  # retained for call-site compatibility with the initial fixture
    body = {
        "schema": EXPORT_SCHEMA,
        "context": {"instance_mode": "full",
                    "sources": [{"name": "launcher", "path": str(tmp_path / "source.py"),
                                 "sha256": "4" * 64, "revision": "rev"}]},
        "targets": [target],
        "disposition": {"ready": 1, "waiting_artifact": 0, "unsupported": 0},
    }
    body["export_sha256"] = hashlib.sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return body


def _seal_recipe_artifacts(export: dict, tmp_path: Path) -> dict:
    for target in export["targets"]:
        if target.get("backend") not in {"cpu", "gpu"} or not target.get("command_argv"):
            continue
        raw = (json.dumps(pe._recipe_body(target), sort_keys=True,
                          separators=(",", ":")) + "\n").encode()
        digest = hashlib.sha256(raw).hexdigest()
        path = tmp_path / f"{digest}.recipe.json"
        path.write_bytes(raw)
        target.setdefault("artifacts", []).append(
            {"use": "recipe", "path": str(path), "sha256": digest})
    export["export_sha256"] = hashlib.sha256(json.dumps(
        {key: value for key, value in export.items() if key != "export_sha256"},
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return export


def _policy() -> dict:
    return {"schema": ENVIRONMENT_POLICY_SCHEMA, "version": "test-v1",
            "measurement_keys": [], "allowed_inherit_keys": ["OMP_PROC_BIND"],
            "witnesses": {}}


def _campaign_config(backend: str = "cpu") -> dict:
    return {"schema": CAMPAIGN_CONFIG_SCHEMA, "campaign_id": "production-test",
            "request_id": "request-1",
            "resources": {"schema": "epyc.autokernel.resource_request.v1",
                          "cpu_logical": [0, 1, 2, 3],
                          "gpu_ids": ["ROCm0"] if backend == "gpu" else [],
                          "stage_timeout_s": 60, "build_timeout_s": 60,
                          "build_jobs": 1, "max_builds": 1},
            "objective_ref": "objective/aggregate-throughput-v1",
            "actors": {"planner": "planner"}, "fallbacks": {"planner": []},
            "metric": "aggregate_tok_s", "metric_direction": "higher"}
