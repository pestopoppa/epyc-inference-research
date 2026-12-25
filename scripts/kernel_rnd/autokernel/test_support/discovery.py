"""Replay actors and candidate fixtures for discovery controller tests."""

from __future__ import annotations

import base64
import hashlib
import json

from .. import hypothesis_portfolio
from ..controller import discovery_controller as D


H = "a" * 64


RUNTIME = {
    "kind": "docker_workspace_bind_only",
    "docker_path": "/docker",
    "docker_sha256": H,
    "image_id": "image",
    "codex_native_sha256": H,
    "code_mode_host_sha256": H,
    "ca_certificate_sha256": H,
    "writable_host_binds": ["/workspace"],
    "host_network_mode": "docker_bridge",
}


CLAUDE_RUNTIME = {
    "kind": "claude_cli_structured_critic",
    "provider": "claude",
    "model": "claude-fable-5",
    "effort": "high",
    "wrapper_path": "/sealed/claude",
    "wrapper_sha256": H,
    "argv_policy_sha256": H,
    "auth_staging_policy": "ephemeral_0600_copy_atomic_oauth_rotation_sync_no_secret_receipt",
}


class Manifest:
    campaign_id = "ak-test"
    proposal_id = "akp-test"
    candidate_id = "akc-test"
    source_tree = "llama.cpp"
    production_base_commit = "0" * 40
    instrument_commit = "0" * 40
    change_class = "fusion"
    declared_files = ("ggml/src/ggml.c",)
    declared_symbols = {"ggml/src/ggml.c": ("<file-scope>",)}
    mechanism_id = "test"
    patch_sha256 = "0" * 64
    patch_bytes = b"diff --git a/ggml/src/ggml.c b/ggml/src/ggml.c\n--- a/ggml/src/ggml.c\n+++ b/ggml/src/ggml.c\n@@ -1 +1 @@\n-x\n+y\n"
    patch_text = patch_bytes.decode("utf-8")

    def __init__(self, **values):
        for key, value in values.items():
            setattr(self, key, value)

    @property
    def patch_bundle_sha256(self):
        raw = json.dumps(
            {
                "schema": D.source_candidate.SCHEMA_SOURCE_PATCH,
                "campaign_id": self.campaign_id,
                "proposal_id": self.proposal_id,
                "candidate_id": self.candidate_id,
                "source_tree": self.source_tree,
                "production_base_commit": self.production_base_commit,
                "instrument_commit": self.instrument_commit,
                "change_class": self.change_class,
                "declared_files": list(self.declared_files),
                "declared_symbols": {
                    key: list(value) for key, value in self.declared_symbols.items()
                },
                "mechanism_id": self.mechanism_id,
                "patch_sha256": self.patch_sha256,
                "patch_encoding": "base64",
                "patch_base64": base64.b64encode(self.patch_bytes).decode("ascii"),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(raw).hexdigest()


class FakePlanner:
    def __init__(self):
        self.calls = []

    def attest(self):
        return {**D.SOL, "runtime": RUNTIME}

    def plan(self, *, context, workspace):
        self.calls.append(context)
        manifest = Manifest()
        return D.PlannedCandidate(
            "akh-test-" + str(len(self.calls)),
            "one-wave reduces cross-wave LDS",
            "no speed improvement invalidates it",
            {"backend": "gpu", "phase": "decode", "mechanism": "one_wave"},
            {"id": "p" + str(len(self.calls))},
            manifest,
            manifest.patch_bundle_sha256,
        )


class FakeCritic:
    def __init__(self, decisions):
        self.decisions = iter(decisions)

    def attest(self):
        return {**D.FABLE5_CRITIC, "runtime": CLAUDE_RUNTIME}

    def review(self, *args, **kw):
        return D.Critique(next(self.decisions), "bounded gate")


class Lease:
    def admit(self, item, *, operation_key):
        return {"admitted": True, "mode": "allowed_discovery_noise", "operation_key": operation_key}

    def resume(self, item, permit):
        return self.admit(item, operation_key=permit["operation_key"])


class FakeScreen:
    def __init__(self, values):
        self.values = iter(values)
        self.calls = 0

    def screen(self, *args):
        self.calls += 1
        return D.SealedScreen(
            "receipt", H[:-1] + str(self.calls), next(self.values), "candidate", H, H, H
        )

    def reconcile(self, inflight):
        return D.Recovery("safe_to_start")


def portfolio_record(*, hypothesis_id="akh-portfolio-q8", rank=2, eligible=True, budget=2):
    return {
        "hypothesis_id": hypothesis_id,
        "statement": "reduce exact q8 activation overhead",
        "primary_falsifier": "replicated decode gain is below the sealed floor",
        "falsifiers": ["replicated decode gain is below the sealed floor"],
        "regime": {"frame_id": "qwen05", "architecture": "gfx90a", "phase": "decode"},
        "target": {
            "source_files": ["ggml/src/ggml-cuda/quantize.cu"],
            "source_symbols": ["quantize_q8_1"],
            "template_intent": "cuda-quantize-q8-v1",
        },
        "mechanism": {"fingerprint_sha256": H, "facets": {"change_class": "arithmetic"}},
        "priority": {"rank": rank},
        "current_bundle_eligibility": {
            "eligible": eligible,
            "template_ids": ["cuda-quantize-q8-v1"] if eligible else [],
        },
        "decision_policy": {
            "frame_id": "qwen05",
            "continuation_floor_pct": 0.4,
            "nomination_floor_pct": 0.8,
            "required_replications": 2,
            "sign_policy": "all_positive",
            "conflict_policy": "retain_inconclusive",
            "max_distinct_candidates": budget,
            "terminal_rule": "retire",
            "metric": "decode_tokens_per_s",
            "effect_unit": "relative_percent",
            "min_replication_effect_pct": 0.0,
            "max_replication_spread_pct": 1.0,
        },
    }


def portfolio_config(root, records):
    portfolio = hypothesis_portfolio.Portfolio(
        {"hypotheses": records, "frames": [], "do_not_repeat": []}, "f" * 64
    )
    return D.ControllerConfig(
        root,
        3,
        dry_run=True,
        planner_backoff_base_s=0.0,
        planner_backoff_max_s=0.0,
        planner_context={
            "portfolio_dispatch_authority": {
                row["hypothesis_id"]: [
                    {
                        "route_id": "cuda-quantize-q8-v1.anchor.0",
                        "kernel_name": "quantize_q8_1",
                        "calls": 18705,
                        "grid": 1024,
                        "workgroup": 256,
                        "lds_bytes": 0,
                    }
                ]
                for row in records
                if row["current_bundle_eligibility"]["eligible"]
            }
        },
        planner_context_sha256="e" * 64,
        hypothesis_portfolio=portfolio,
        hypothesis_portfolio_sha256="f" * 64,
    )


def portfolio_candidate(binding, *, hypothesis_id=None, mechanism_id=None, regime=None):
    path = binding["target_file"]
    symbols = tuple(binding["target_symbols"])
    patch = (
        f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
        f"@@ -1 +1 @@ {symbols[0]}()\n-x\n+y\n"
    ).encode()
    manifest = D.source_candidate.SourcePatchManifest(
        campaign_id="ak-test",
        proposal_id="akp-test",
        candidate_id="akc-test",
        source_tree="llama.cpp",
        production_base_commit="0" * 40,
        instrument_commit="1" * 40,
        change_class=binding["change_class"],
        declared_files=(path,),
        declared_symbols={path: symbols},
        mechanism_id=mechanism_id or binding["mechanism_id"],
        patch_sha256=hashlib.sha256(patch).hexdigest(),
        patch_bytes=patch,
    )
    intent = D.GpuSourceExperimentIntent(
        binding["template_id"],
        "gpu_decode",
        symbols[0],
        "backend-ops-hip-v1",
        "decode-tg128-rocprof-v1",
        tuple(D.BoundedDispatchExpectation(**row) for row in binding["expected_dispatch"]),
    )
    return D.PlannedCandidate(
        hypothesis_id or binding["hypothesis_id"],
        binding["statement"],
        binding["falsifier"],
        regime or binding["regime"],
        {"proposal_id": "akp-test", "change_class": binding["change_class"]},
        manifest,
        manifest.patch_bundle_sha256,
        intent,
    )


def source_package():
    content = b"void reviewed_kernel() {}\n"
    digest = hashlib.sha256(content).hexdigest()
    body = {
        "schema": "epyc.autokernel.reviewed_source_package.v1",
        "instrument_commit": "1" * 40,
        "files": [
            {
                "relative_path": "ggml/src/ggml-cuda/reviewed.cu",
                "sha256": digest,
                "workspace_path": "reviewed-source/ggml/src/ggml-cuda/reviewed.cu",
            }
        ],
    }
    return D.ReviewedSourcePackage(
        "1" * 40,
        (D.ReviewedSourceFile("ggml/src/ggml-cuda/reviewed.cu", digest, content),),
        D._sha(body),
    )
