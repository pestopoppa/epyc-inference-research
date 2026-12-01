"""DS41-W-35 (DS41-C99): E2E --autokernel-harden output-hash oracle tests."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

_KERNEL_RND = Path(__file__).resolve().parents[1] / "scripts" / "kernel_rnd"
if str(_KERNEL_RND) not in sys.path:
    sys.path.insert(0, str(_KERNEL_RND))

from autokernel import e2e_harden_oracle as oracle  # noqa: E402


def _make_hardened_row(
    probe: oracle.HardenProbeSpec,
    *,
    reps: int = 2,
    ngl: int = 0,
    input_hashes: tuple[str, ...] = ("aa11bb22cc33dd44", "ee55ff66aa77bb88"),
    output_hashes: tuple[str, ...] = ("aaaaaaaaaaaaaaaa/aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb/bbbbbbbbbbbbbbbb"),
    flags_override: dict[str, object] | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "n_prompt": probe.n_prompt,
        "n_gen": probe.n_gen,
        "n_depth": probe.n_depth,
        "n_gpu_layers": ngl,
        "autokernel_hardened": True,
        "autokernel_output_invariant": True,
        "autokernel_hybrid_ab_complete": True,
        "autokernel_thread_set_stable": True,
        "autokernel_escape_checks_complete": True,
        "autokernel_input_working_set_bytes": 1048576,
        "autokernel_input_hashes": ",".join(input_hashes[:reps]),
        "autokernel_input_addresses": ",".join(
            f"100{i}0/200{i}0" for i in range(reps)
        ),
        "autokernel_context_addresses": ",".join(
            f"300{i}0/400{i}0" for i in range(reps)
        ),
        "autokernel_output_hashes": ",".join(output_hashes[:reps]),
        "autokernel_thread_set_hashes": ",".join(
            f"abcd000{i}/abcd000{i}/abcd000{i}/abcd000{i}" for i in range(reps)
        ),
        "autokernel_device_sync_mode": (
            "hip_full_device" if ngl > 0 else "cpu_not_applicable"
        ),
    }
    if flags_override:
        row.update(flags_override)
    return row


def _ok_linkage(binary: Path, expected_root: Path, **_: object) -> oracle.LinkageCheckResult:
    return oracle.LinkageCheckResult(
        passed=True,
        returncode=0,
        binary=str(binary),
        expected_root=str(expected_root),
        stdout="  OK   libggml-base.so.0 -> /store/bin/libggml-base.so.0\n",
        stderr="",
        reason="verify_ggml_linkage.sh passed",
    )


def test_pass_across_multiprobing_scheduling_routes():
    for route in sorted(oracle.SCHEDULING_ONLY_ROUTES):
        def executor(*, arm, binary, model, probe, seed, reps, n_threads, n_gpu_layers, flash_attn):
            argv = oracle.build_hardened_llama_bench_argv(
                binary, model, probe, seed=seed, reps=reps,
                n_threads=n_threads, n_gpu_layers=n_gpu_layers, flash_attn=flash_attn,
            )
            row = _make_hardened_row(probe, reps=reps, ngl=n_gpu_layers)
            return oracle.ArmProbeExecution(
                arm=arm,
                probe_id=probe.probe_id,
                argv=argv,
                returncode=0,
                stdout=json.dumps([row]),
                stderr="",
                rows=(row,),
                raw_output_bytes=f"ok:{probe.probe_id}".encode(),
                token_ids=(10, 20, 30),
                logits=(0.25, -0.5, 1.0),
            )

        res = oracle.evaluate_e2e_harden_oracle(
            route=route,
            anchor_binary="/anchor/bin/llama-bench",
            candidate_binary="/cand/bin/llama-bench",
            model="/models/m.gguf",
            linkage_fn=_ok_linkage,
            probe_executor=executor,
        )
        assert res.verdict == oracle.VERDICT_PASS
        assert res.passed is True
        assert len(res.probes) == len(oracle.DEFAULT_SCHEDULING_PROBES)
        assert all(p.verdict == oracle.VERDICT_PASS for p in res.probes)
        assert all(p.anchor_output_sha256 == p.candidate_output_sha256 for p in res.probes)
        assert len(res.receipt_sha256) == 64


def test_rejects_unlisted_non_scheduling_route():
    with pytest.raises(ValueError, match="not an admitted scheduling-only route"):
        oracle.evaluate_e2e_harden_oracle(
            route="dense_q8_tinyblas",
            anchor_binary="/anchor/bin/llama-bench",
            candidate_binary="/cand/bin/llama-bench",
            model="/models/m.gguf",
            linkage_fn=_ok_linkage,
        )


def test_linkage_precheck_blocks_vacuous_binary_real_script():
    # /bin/true has no ggml libs -> verify_ggml_linkage.sh MUST exit 2 (vacuous check)
    res = oracle.run_verify_ggml_linkage("/bin/true", "/bin")
    assert res.passed is False
    assert res.returncode == 2
    assert "vacuous" in res.reason.lower()

    called = False

    def should_not_run(**kwargs):
        nonlocal called
        called = True
        raise AssertionError("probe_executor must not run when linkage fails")

    oracle_res = oracle.evaluate_e2e_harden_oracle(
        route="cpu_graph_sync",
        anchor_binary="/bin/true",
        candidate_binary="/bin/true",
        model="/models/m.gguf",
        probe_executor=should_not_run,
    )
    assert oracle_res.verdict == oracle.VERDICT_LINKAGE_FAILED
    assert oracle_res.passed is False
    assert called is False


def test_c27_r3_cpu_llama_bench_passes_real_verify_ggml_linkage():
    c27_bench = Path(
        "/mnt/raid0/llm/kernels/builds/cpu-20261201-dc7f6eb49-c27r3/bin/llama-bench"
    )
    if not c27_bench.is_file():
        pytest.skip("C27-r3 CPU llama-bench binary not present on disk")
    res = oracle.run_verify_ggml_linkage(c27_bench, c27_bench.parent.parent)
    assert res.passed is True
    assert res.returncode == 0


@pytest.mark.parametrize(
    "case_name,argv_drop_harden,stderr_msg,cand_override,anchor_override,expected_verdict",
    [
        ("missing_harden_flag_in_argv", True, "", None, None, oracle.VERDICT_HARDENING_NOT_ACTIVE),
        ("stderr_rejected_harden", False, "llama-bench: unknown argument: --autokernel-harden\n", None, None, oracle.VERDICT_HARDENING_NOT_ACTIVE),
        ("autokernel_hardened_false", False, "", {"autokernel_hardened": False}, None, oracle.VERDICT_HARDENING_NOT_ACTIVE),
        ("autokernel_hardened_missing", False, "", {"autokernel_hardened": None}, None, oracle.VERDICT_HARDENING_NOT_ACTIVE),
        ("reused_input_hashes", False, "", {"autokernel_input_hashes": "aa11bb22cc33dd44,aa11bb22cc33dd44"}, None, oracle.VERDICT_HARDENING_NOT_ACTIVE),
        ("non_rotated_context_addr", False, "", {"autokernel_context_addresses": "30000/30000,30010/40010"}, None, oracle.VERDICT_HARDENING_NOT_ACTIVE),
        ("input_hash_mismatch_vs_anchor", False, "", {"autokernel_input_hashes": "deadbeefcafe1234,aa888888888888ff"}, None, oracle.VERDICT_HARDENING_NOT_ACTIVE),
        ("anchor_self_inconsistent", False, "", None, {"autokernel_output_invariant": False}, oracle.VERDICT_UNAVAILABLE),
    ],
)
def test_prevents_vacuous_or_unhardened_pass(
    case_name,
    argv_drop_harden,
    stderr_msg,
    cand_override,
    anchor_override,
    expected_verdict,
):
    def executor(*, arm, binary, model, probe, seed, reps, n_threads, n_gpu_layers, flash_attn):
        argv = oracle.build_hardened_llama_bench_argv(
            binary, model, probe, seed=seed, reps=reps,
            n_threads=n_threads, n_gpu_layers=n_gpu_layers, flash_attn=flash_attn,
        )
        if arm == "candidate" and argv_drop_harden:
            idx = argv.index("--autokernel-harden")
            argv = argv[:idx] + argv[idx + 2:]
        override = cand_override if arm == "candidate" else anchor_override
        row = _make_hardened_row(probe, reps=reps, ngl=n_gpu_layers, flags_override=override)
        return oracle.ArmProbeExecution(
            arm=arm,
            probe_id=probe.probe_id,
            argv=argv,
            returncode=0,
            stdout=json.dumps([row]),
            stderr=stderr_msg if arm == "candidate" else "",
            rows=(row,),
        )

    res = oracle.evaluate_e2e_harden_oracle(
        route="cpu_graph_sync",
        anchor_binary="/anchor/bin/llama-bench",
        candidate_binary="/cand/bin/llama-bench",
        model="/models/m.gguf",
        probes=(oracle.DEFAULT_SCHEDULING_PROBES[0],),
        linkage_fn=_ok_linkage,
        probe_executor=executor,
    )
    assert res.verdict == expected_verdict, f"{case_name}: got {res.verdict} ({res.reason})"
    assert res.passed is False


@pytest.mark.parametrize(
    "mutant_kind",
    [
        "shared_deterministic_walk_hash_divergence_at_depth_512",
        "single_token_divergence",
        "single_byte_divergence",
        "single_logit_1ulp_divergence",
        "candidate_internal_replicate_divergence",
    ],
)
def test_synthetic_walk_defect_mutant_detected(mutant_kind: str):
    """Proves a deterministic scheduling walk defect invisible to op suites fails closed."""
    def executor(*, arm, binary, model, probe, seed, reps, n_threads, n_gpu_layers, flash_attn):
        argv = oracle.build_hardened_llama_bench_argv(
            binary, model, probe, seed=seed, reps=reps,
            n_threads=n_threads, n_gpu_layers=n_gpu_layers, flash_attn=flash_attn,
        )
        override = None
        raw_bytes = f"stream:{probe.probe_id}".encode()
        tokens = (101, 202, 303, 404)
        logits = (1.0, 2.0, -3.5)

        if arm == "candidate":
            if mutant_kind == "shared_deterministic_walk_hash_divergence_at_depth_512" and probe.n_depth == 512:
                # Candidate is internally consistent and passes op-level suites (shared walk),
                # yet its deterministic output hash differs from the anchor!
                override = {
                    "autokernel_output_hashes": "aaaaaaaaaaaaaaaa/aaaaaaaaaaaaaaaa,bbbbbbbbbbbbbbbc/bbbbbbbbbbbbbbbc"
                }
            elif mutant_kind == "single_token_divergence" and probe.probe_id == "p64-g16-d0":
                tokens = (101, 202, 303, 405)
            elif mutant_kind == "single_byte_divergence" and probe.probe_id == "p128-g32-d256":
                raw_bytes = f"stream:{probe.probe_id}".replace("m", "n").encode()
            elif mutant_kind == "single_logit_1ulp_divergence" and probe.probe_id == "p32-g16-d512":
                logits = (1.0, 2.0, -3.5 + 1e-7)
            elif mutant_kind == "candidate_internal_replicate_divergence" and probe.probe_id == "p64-g16-d0":
                override = {
                    "autokernel_output_invariant": False,
                    "autokernel_output_hashes": "aaaaaaaaaaaaaaaa/aaaaaaab,bbbbbbbbbbbbbbbb/bbbbbbbbbbbbbbbb",
                }

        row = _make_hardened_row(probe, reps=reps, ngl=n_gpu_layers, flags_override=override)
        return oracle.ArmProbeExecution(
            arm=arm,
            probe_id=probe.probe_id,
            argv=argv,
            returncode=0,
            stdout=json.dumps([row]),
            stderr="",
            rows=(row,),
            raw_output_bytes=raw_bytes,
            token_ids=tokens,
            logits=logits,
        )

    res = oracle.evaluate_e2e_harden_oracle(
        route="cpu_graph_sync",
        anchor_binary="/anchor/bin/llama-bench",
        candidate_binary="/cand/bin/llama-bench",
        model="/models/m.gguf",
        linkage_fn=_ok_linkage,
        probe_executor=executor,
    )
    assert res.verdict == oracle.VERDICT_WALK_DEFECT
    assert res.passed is False
    assert any(p.verdict == oracle.VERDICT_WALK_DEFECT for p in res.probes)


def test_empty_probes_fails_closed():
    res = oracle.evaluate_e2e_harden_oracle(
        route="cpu_graph_sync",
        anchor_binary="/anchor/bin/llama-bench",
        candidate_binary="/cand/bin/llama-bench",
        model="/models/m.gguf",
        probes=(),
        linkage_fn=_ok_linkage,
    )
    assert res.verdict == oracle.VERDICT_UNAVAILABLE
    assert res.passed is False
