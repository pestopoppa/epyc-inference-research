"""Shared native witness fixtures."""

from __future__ import annotations

from pathlib import Path

from ..execution import t0_provider as t0
from ..loop import observation_binding as ob


def _link(case):
    context = case["context"]
    reference = ob.LifecycleObservationReference.from_dict(case["native"]["lifecycle_observation"])
    return ob.validate_reopened_observation(reference, store=case["store"], expected={
        "unit_id": context.unit_id, "process_generation_id": context.unit.process_id,
        "fence_id": context.fence.fence_id, "active_claim_ref": context.binding.active_claim_ref,
        "container_id": context.binding.container_id,
        "capture_context": ob._plain(context.binding.worker_binding)}, instrument=context.binding.instrument)


def _owning_run(_self, argv, *, env, cwd, timeout_s):
    binary = str(Path(cwd) / "build" / "bin" / "llama-server")
    library = str(Path(binary).with_name("libggml-base.so"))
    bindir = str(Path(binary).parent)
    if "test-backend-ops" in " ".join(argv):
        receipt = "AK_REF_V1 metric=test_backend_ops_error/v1 observed=0 tolerance=1e-07 comparisons=2 oracle=ggml_cpu_reference/v1"
        output = ("Testing 1 devices\n\nBackend 1/1: CPU\n"
            f"  MUL_MAT(type_a=f32,type_b=f32,m=16,n=1,k=256): {receipt} OK\n"
            f"  MUL_MAT_ID(type_a=f32,type_b=f32,n_mats=4,n_used=2): {receipt} OK\n"
            "  2/2 tests passed\n  Backend CPU: OK\n1/1 backends passed\nOK\n")
    else:
        output = (f"binary : {binary}\nexpect : libraries under {bindir}\n"
            f"  OK   libggml-base.so -> {library}\n"
            f"PASS: all linked ggml libraries resolve inside {bindir}\n")
    return t0.CompletedProcess(tuple(argv), tuple(sorted(env.items())), cwd, 0,
                              output, "", 0.01, False, False)
