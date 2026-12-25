import hashlib
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from ..test_support.gpu_source_evidence import (
    ClaimFactory, FakeClaim, FakeExecutors, correctness_console as correctness_console,
    digest, identity, plan, produce_evidence, runtime_maps_for,
)
from . import gpu_source_evidence as E
from . import gpu_source_proofs as P


class GpuSourceEvidenceTests(unittest.TestCase):
    def test_claim_checker_uses_schema_check_outcome(self):
        self.assertTrue(E._check_result_passed(E.schemas.Check(E.schemas.PASS)))
        self.assertFalse(E._check_result_passed(E.schemas.Check(E.schemas.FAIL)))
        self.assertFalse(E._check_result_passed(
            E.schemas.Check(E.schemas.COULD_NOT_CHECK)))

    @staticmethod
    def _dispatch(kernel: str, grid: int, workgroup: int, lds: int) -> dict:
        return {"kernel": kernel, "grid": grid, "workgroup": workgroup,
                "lds": lds, "blocks_per_call": grid // workgroup,
                "begin_ns": 1, "end_ns": 2}

    def test_exact_reducer_accepts_only_all_reviewed_geometries(self):
        pattern = r"^void quantize_q8_1"
        exact = (
            E.ExactDispatch("q8.small", pattern, 2, 1024, 256, 0, 4),
            E.ExactDispatch("q8.large", pattern, 1, 5120, 256, 0, 20),
        )
        rows = [self._dispatch("void quantize_q8_1<float>()", 1024, 256, 0)
                for _ in range(2)]
        rows.append(self._dispatch("void quantize_q8_1<float>()", 5120, 256, 0))
        reduced = E._reduce_arm(rows, exact=exact, forbidden=(), invariants=())
        self.assertEqual(reduced["exact"]["q8.small"]["calls"], 2)
        self.assertEqual(reduced["exact"]["q8.large"]["calls"], 1)

        with self.assertRaisesRegex(E.EvidenceProducerError, "count/geometry"):
            E._reduce_arm(rows[:-1], exact=exact, forbidden=(), invariants=())
        rows.append(self._dispatch("void quantize_q8_1<float>()", 2048, 256, 0))
        with self.assertRaisesRegex(E.EvidenceProducerError, "unreviewed geometry"):
            E._reduce_arm(rows, exact=exact, forbidden=(), invariants=())

    def test_happy_path_binds_exact_commands_claims_files_and_inverse(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle, executors, claims = produce_evidence(directory)
            self.assertEqual(
                [row[:2] for row in executors.calls],
                [("correctness", "candidate")] * 5 +
                [("rocprof", "candidate"),
                 ("rocprof", "anchor")])
            self.assertTrue(all(claim.released for claim in claims.claims))
            self.assertEqual(len(claims.claims), 3)
            self.assertTrue(executors.c6_receipt_seen_before_target)
            self.assertNotEqual(executors.calls[5][3], executors.calls[6][3])
            self.assertEqual(
                Path(dict(executors.calls[5][3])["LD_LIBRARY_PATH"]).name,
                "candidate")
            self.assertEqual(
                Path(dict(executors.calls[6][3])["LD_LIBRARY_PATH"]).name,
                "anchor")
            root = Path(directory) / "evidence"
            loaded = E.load_gpu_source_evidence_bundle(root / "proof-bundle.json")
            self.assertEqual(loaded, bundle)
            pair = json.loads((root / "attribution-pair.json").read_text())
            self.assertTrue(pair["inverse_attribution_proved"])
            self.assertEqual(
                pair["invariant_signatures"]["hot_invariant"]["calls"], 1)
            candidate = json.loads(
                (root / "attribution-candidate/receipt.json").read_text())
            self.assertIn("timestamp_reduction_sha256", candidate)
            self.assertTrue(any(
                row["role"] == "timestamp_input"
                for row in candidate["command_input_files"]))
            for relative in (
                "correctness/stdout.txt", "correctness/stderr.txt",
                "attribution-candidate/stdout.txt",
                "attribution-candidate/stderr.txt",
                "attribution-candidate/timestamps.csv",
                "attribution-anchor/stdout.txt", "attribution-anchor/stderr.txt",
                "attribution-anchor/timestamps.csv"):
                self.assertTrue((root / relative).is_file())

    def test_rms_and_flash_native_sidecars_run_before_targeted_correctness(self):
        for operation, type_a, dimensions in (
                ("RMS_NORM", "f32", (256, 1, 1)),
                ("FLASH_ATTN_EXT", "f16", (64, 1, 128))):
            with self.subTest(operation=operation), tempfile.TemporaryDirectory() as directory:
                current = plan(Path(directory) / "inputs")
                c6 = replace(
                    current.c6_correctness,
                    argv=(current.c6_correctness.argv[0], "--mode", "oracle",
                          "--operation", operation,
                          "--backend", "ROCm0", "--type-a", type_a,
                          "--m", str(dimensions[0]), "--n", str(dimensions[1]),
                          "--k", str(dimensions[2]), "--seed", "42",
                          "--sidecar", E.C6_SIDECAR_OUTPUT),
                    precision_contract={
                        "required_output_dtype": "f32",
                        "required_accumulator_dtype": "f32",
                        "atol": .001, "rtol": .001,
                        "required_matched_ratio": 1.0, "lowbit": False})
                current = replace(
                    current, correctness_op=operation, c6_correctness=c6)
                current.policy.path.write_text(json.dumps(
                    E._policy_payload(current), sort_keys=True))
                current = replace(current, policy=E.BoundInputFile(
                    "execution_policy", current.policy.path,
                    hashlib.sha256(current.policy.path.read_bytes()).hexdigest()))
                bundle, executors, _ = produce_evidence(
                    directory, plan_=current)
                self.assertTrue(executors.c6_receipt_seen_before_target)
                self.assertEqual(
                    bundle.correctness["body"]["c6_correctness"]["body"]
                    ["seeded_case_identity"]["operation"], operation)

    def test_aggregate_correctness_seals_c6_before_first_invocation(self):
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs")
            contracts = tuple({
                "invocation_id": f"case-{index}",
                "argv": list(current.correctness_argv),
                "backend": current.correctness_backend,
                "op": current.correctness_op,
                "case_set": f"set-{index}",
                "expected_cases": current.expected_correctness_cases,
                "required_cases": [],
            } for index in (1, 2))
            current = replace(current, correctness_invocations=contracts)
            current.policy.path.write_text(json.dumps(
                E._policy_payload(current), sort_keys=True))
            current = replace(current, policy=E.BoundInputFile(
                "execution_policy", current.policy.path,
                hashlib.sha256(current.policy.path.read_bytes()).hexdigest()))
            bundle, executors, claims = produce_evidence(
                directory, plan_=current)
            self.assertEqual(
                [row[:2] for row in executors.calls[:6]],
                [("correctness", "candidate")] * 6)
            self.assertTrue(executors.c6_receipt_seen_before_target)
            self.assertEqual(len(claims.claims), 4)
            self.assertEqual(
                bundle.correctness["body"]["invocations"][0]["body"]
                ["c6_claim_join"], "same_held_claim")
            self.assertEqual(
                bundle.correctness["body"]["invocations"][1]["body"]
                ["c6_claim_join"], "sealed_c6_restart")

    def test_native_c6_refuses_partial_or_nondeterministic_three_run_witness(self):
        for label, executor, calls in (
                ("partial", FakeExecutors(c6_partial=True), 4),
                ("nondeterministic", FakeExecutors(c6_nondeterministic=True), 4),
                ("wrong-seed", FakeExecutors(c6_wrong_seed=True), 1)):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(E.EvidenceProducerError):
                    produce_evidence(directory, executors=executor)
                self.assertEqual(len(executor.calls), calls)
                self.assertFalse((Path(directory) / "evidence" /
                                  "correctness" / "receipt.json").exists())

    def test_sealed_c6_crash_boundary_reuses_exact_receipt_without_rerun(self):
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs")
            first = FakeExecutors()
            original = E._validate_c6_correctness_receipt
            crashed = False

            def crash_after_reopen(loaded, plan_):
                nonlocal crashed
                original(loaded, plan_)
                if not crashed:
                    crashed = True
                    raise RuntimeError("crash after sealed C6 reopen")

            with mock.patch.object(
                    E, "_validate_c6_correctness_receipt",
                    side_effect=crash_after_reopen), self.assertRaisesRegex(
                        E.EvidenceProducerError, "crash after sealed C6"):
                produce_evidence(directory, executors=first, plan_=current)
            self.assertEqual(len(first.calls), 4)
            c6_receipt = (Path(directory) / "evidence" / "correctness" /
                          "c6-receipt.json")
            self.assertTrue(c6_receipt.is_file())

            resumed = FakeExecutors()
            bundle, resumed, claims = produce_evidence(
                directory, executors=resumed, plan_=current)
            self.assertIsInstance(bundle, E.proofs.GpuSourceProofBundle)
            self.assertEqual([row[:2] for row in resumed.calls], [
                ("correctness", "candidate"),
                ("rocprof", "candidate"), ("rocprof", "anchor")])
            self.assertTrue(resumed.c6_receipt_seen_before_target)
            correctness = json.loads((Path(directory) / "evidence" /
                                      "correctness" / "receipt.json").read_text())
            self.assertEqual(correctness["c6_claim_join"], "sealed_c6_restart")
            self.assertEqual(len(claims.claims), 3)

    def test_tampered_sealed_c6_restart_fails_before_any_invocation(self):
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs")
            original = E._validate_c6_correctness_receipt

            def crash_after_reopen(loaded, plan_):
                original(loaded, plan_)
                raise RuntimeError("crash after sealed C6 reopen")

            with mock.patch.object(
                    E, "_validate_c6_correctness_receipt",
                    side_effect=crash_after_reopen), self.assertRaises(
                        E.EvidenceProducerError):
                produce_evidence(directory, executors=FakeExecutors(), plan_=current)
            sidecar = (Path(directory) / "evidence" / "correctness" /
                       "c6-oracle-sidecar.json")
            sidecar.write_text(sidecar.read_text() + " ")
            resumed = FakeExecutors()
            with self.assertRaisesRegex(E.EvidenceProducerError, "sidecar changed"):
                produce_evidence(directory, executors=resumed, plan_=current)
            self.assertEqual(resumed.calls, [])

    def test_native_c6_sidecar_tamper_refuses_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            produce_evidence(directory)
            sidecar = (Path(directory) / "evidence" / "correctness" /
                       "c6-oracle-sidecar.json")
            sidecar.write_text(sidecar.read_text() + " ")
            with self.assertRaisesRegex(E.EvidenceProducerError, "sidecar changed"):
                E.load_gpu_source_evidence_bundle(
                    Path(directory) / "evidence" / "proof-bundle.json")

    def test_c6_off_plan_keeps_legacy_correctness_and_refuses_c6_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            current = replace(plan(Path(directory) / "inputs"),
                              c6_correctness=None)
            policy_path = current.policy.path
            policy_path.write_text(json.dumps(E._policy_payload(current), sort_keys=True))
            current = replace(current, policy=E.BoundInputFile(
                "execution_policy", policy_path,
                hashlib.sha256(policy_path.read_bytes()).hexdigest()))
            bundle, executors, _ = produce_evidence(directory, plan_=current)
            self.assertEqual(
                [row[0] for row in executors.calls].count("correctness"), 1)
            self.assertNotIn("c6_correctness", bundle.correctness["body"])
            self.assertNotIn("c6_claim_join", bundle.correctness["body"])
            with self.assertRaisesRegex(E.EvidenceProducerError, "C6-off plan"):
                E._validate_c6_stage_join(
                    {"c6_correctness": {}}, current, "fixture")

    def test_split_c6_binds_oracle_candidate_legs_and_handshake(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle, executors, claims = produce_evidence(directory)
            self.assertEqual(
                [row[:2] for row in executors.calls],
                [("correctness", "candidate")] * 5 +
                [("rocprof", "candidate"), ("rocprof", "anchor")])
            self.assertTrue(all(claim.released for claim in claims.claims))
            self.assertTrue(executors.c6_receipt_seen_before_target)
            correctness = Path(directory) / "evidence" / "correctness"
            c6_receipt = json.loads(
                (correctness / "c6-receipt.json").read_text())
            body = c6_receipt
            self.assertEqual(body["c6_process_mode"], "oracle_candidate_split")
            self.assertTrue((correctness / "c6-oracle-sidecar.json").is_file())
            self.assertTrue((correctness / "c6-input-binding.json").is_file())
            inputs = sorted(path.name for path in
                            (correctness / "c6-inputs").iterdir())
            self.assertEqual(inputs, ["activations_f32le.bin", "weights.bin"])
            for path in (correctness / "c6-inputs").iterdir():
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            legs = body["per_leg_bindings"]
            self.assertEqual(len(legs), 3)
            for index, leg in enumerate(legs, 1):
                self.assertEqual(leg["leg_index"], index)
                self.assertEqual(leg["exit_code"], 0)
                self.assertGreaterEqual(
                    leg["event_stream"]["ready_observed_monotonic_ns"],
                    leg["event_stream"]["launched_monotonic_ns"])
                self.assertGreaterEqual(
                    leg["event_stream"]["continue_written_monotonic_ns"],
                    leg["event_stream"]["ready_observed_monotonic_ns"])
                self.assertGreaterEqual(
                    leg["event_stream"]["completed_monotonic_ns"],
                    leg["event_stream"]["continue_written_monotonic_ns"])
                for suffix in ("ready", "continue"):
                    path = Path(leg[f"{suffix}_path"])
                    self.assertTrue(path.is_file())
                    self.assertEqual(path.stat().st_nlink, 1)
            self.assertEqual(
                body["input_identity_sha256"],
                body["input_binding"]["input_identity_sha256"])
            reopened = E.load_gpu_source_evidence_bundle(
                Path(directory) / "evidence" / "proof-bundle.json")
            self.assertEqual(reopened, bundle)

    def test_split_c6_oracle_with_empty_stdout_seals_and_reopens(self):
        # r13 (INF48-C6-CONTROLLER-PROOF): the real oracle writes its result to
        # the sidecar and nothing to stdout; reopening the sealed receipt must
        # not refuse an empty-but-hash-bound stdout.
        with tempfile.TemporaryDirectory() as directory:
            executors = FakeExecutors()
            executors.c6_oracle_stdout = ""
            bundle, _, _ = produce_evidence(directory, executors=executors)
            correctness = Path(directory) / "evidence" / "correctness"
            body = json.loads((correctness / "c6-receipt.json").read_text())
            stdout = Path(body["oracle_output"]["stdout_path"])
            self.assertEqual(stdout.stat().st_size, 0)
            reopened = E.load_gpu_source_evidence_bundle(
                Path(directory) / "evidence" / "proof-bundle.json")
            self.assertEqual(reopened, bundle)
            stdout.write_text("x")
            with self.assertRaisesRegex(E.EvidenceProducerError, "oracle stdout changed"):
                E.load_gpu_source_evidence_bundle(
                    Path(directory) / "evidence" / "proof-bundle.json")

    def test_split_c6_legs_with_empty_stdout_seal_and_reopen(self):
        # r15 (INF48-C6-CONTROLLER-PROOF): candidate legs write their result to
        # --output and nothing to stdout; reopen refused "C6 leg 1 stdout must
        # not be empty" (untyped) although the seal accepted it.
        with tempfile.TemporaryDirectory() as directory:
            executors = FakeExecutors()
            executors.c6_oracle_stdout = ""
            executors.c6_leg_stdout = ""
            bundle, _, _ = produce_evidence(directory, executors=executors)
            correctness = Path(directory) / "evidence" / "correctness"
            body = json.loads((correctness / "c6-receipt.json").read_text())
            legs = body["per_leg_bindings"]
            self.assertEqual(len(legs), 3)
            for leg in legs:
                self.assertEqual(Path(leg["stdout_path"]).stat().st_size, 0)
            reopened = E.load_gpu_source_evidence_bundle(
                Path(directory) / "evidence" / "proof-bundle.json")
            self.assertEqual(reopened, bundle)
            Path(legs[1]["stdout_path"]).write_text("x")
            with self.assertRaisesRegex(E.EvidenceProducerError,
                                        "leg 2 stdout changed"):
                E.load_gpu_source_evidence_bundle(
                    Path(directory) / "evidence" / "proof-bundle.json")

    def test_split_c6_stdio_policy_is_shared_by_seal_and_reopen(self):
        self.assertEqual(dict(E._C6_SPLIT_STDIO_ALLOW_EMPTY),
                         {"stdout": True, "stderr": True})

    def test_combined_c6_mode_still_seals_without_oracle_split(self):
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs")
            c6 = replace(current.c6_correctness, argv=(
                current.c6_correctness.argv[0],
                "--operation", "MUL_MAT", "--backend", "ROCm0",
                "--type-a", "q4_K", "--m", "32", "--n", "1", "--k", "256",
                "--seed", "42", "--sidecar", E.C6_SIDECAR_OUTPUT))
            current = replace(current, c6_correctness=c6)
            current.policy.path.write_text(json.dumps(
                E._policy_payload(current), sort_keys=True))
            current = replace(current, policy=E.BoundInputFile(
                "execution_policy", current.policy.path,
                hashlib.sha256(current.policy.path.read_bytes()).hexdigest()))
            bundle, executors, _ = produce_evidence(directory, plan_=current)
            self.assertEqual(
                [row[:2] for row in executors.calls],
                [("correctness", "candidate")] * 2 +
                [("rocprof", "candidate"), ("rocprof", "anchor")])
            body = json.loads((Path(directory) / "evidence" / "correctness" /
                               "c6-receipt.json").read_text())
            self.assertNotIn("c6_process_mode", body)
            self.assertNotIn("per_leg_bindings", body)

    def test_split_c6_refuses_missing_ready_token(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(
                    E.EvidenceProducerError,
                    "ready token was not observed"):
                produce_evidence(directory, executors=FakeExecutors(
                    c6_stall_ready=True), c6_ready_timeout_s=0.3)
            self.assertFalse((Path(directory) / "evidence" /
                              "correctness" / "receipt.json").exists())

    def test_split_c6_refuses_prearmed_continue_path(self):
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs")
            ready = Path(directory) / "leg-ready"
            continue_path = Path(directory) / "leg-continue"
            continue_path.write_bytes(b"C")
            invocation = E.CommandInvocation(
                kind="correctness", arm="candidate",
                argv=E._c6_candidate_argv_from_argv(
                    current.c6_correctness.argv,
                    input_dir=Path(directory) / "inputs",
                    output=Path(directory) / "leg-out.bin",
                    ready_file=ready, continue_file=continue_path),
                stdout_path=(Path(directory) / "leg-stdout.txt").resolve(),
                stderr_path=(Path(directory) / "leg-stderr.txt").resolve(),
                working_directory=current.execution_cwd,
                environment=current.correctness_environment)
            with self.assertRaisesRegex(
                    E.EvidenceProducerError, "handshake paths are not fresh"):
                E._paced_candidate(
                    FakeExecutors().correctness, invocation, ready,
                    continue_path)

    def test_split_c6_refuses_candidate_leg_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as directory:
            executors = FakeExecutors(c6_candidate_exit=1)
            with self.assertRaisesRegex(
                    E.EvidenceProducerError, "exited nonzero"):
                produce_evidence(directory, executors=executors)
            self.assertEqual(len(executors.calls), 2)
            self.assertFalse((Path(directory) / "evidence" /
                              "correctness" / "receipt.json").exists())

    def test_split_c6_tampered_candidate_output_refuses_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            produce_evidence(directory)
            output = (Path(directory) / "evidence" / "correctness" /
                      "c6-candidate-2-output.bin")
            output.write_bytes(output.read_bytes()[:-1] + b"\x00")
            with self.assertRaisesRegex(E.EvidenceProducerError, "changed"):
                E.load_gpu_source_evidence_bundle(
                    Path(directory) / "evidence" / "proof-bundle.json")

    def test_split_c6_tampered_input_binding_refuses_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            produce_evidence(directory)
            weights = (Path(directory) / "evidence" / "correctness" /
                       "c6-inputs" / "weights.bin")
            weights.write_bytes(weights.read_bytes() + b"\x00")
            with self.assertRaisesRegex(E.EvidenceProducerError, "changed"):
                E.load_gpu_source_evidence_bundle(
                    Path(directory) / "evidence" / "proof-bundle.json")

    def test_split_c6_tampered_leg_argv_refuses_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs")
            bundle, _, _ = produce_evidence(directory, plan_=current)
            receipt = Path(directory) / "evidence" / "correctness" / \
                "c6-receipt.json"
            loaded = json.loads(receipt.read_text())
            loaded["per_leg_bindings"][0]["argv"][0] = "/tmp/other"
            loaded["receipt_sha256"] = E.schemas.content_hash({
                key: value for key, value in loaded.items()
                if key != "receipt_sha256"})
            receipt.write_text(json.dumps(loaded, sort_keys=True) + "\n")
            with self.assertRaisesRegex(
                    E.EvidenceProducerError, "derivation"):
                E._validate_c6_correctness_receipt(
                    E.proofs.load_receipt(receipt, schema=E.C6_CORRECTNESS_SCHEMA),
                    current)

    def test_split_c6_tampered_leg_event_stream_refuses_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs")
            produce_evidence(directory, plan_=current)
            receipt = Path(directory) / "evidence" / "correctness" / \
                "c6-receipt.json"
            loaded = json.loads(receipt.read_text())
            loaded["per_leg_bindings"][0]["event_stream"][
                "continue_written_monotonic_ns"] = 1
            loaded["receipt_sha256"] = E.schemas.content_hash({
                key: value for key, value in loaded.items()
                if key != "receipt_sha256"})
            receipt.write_text(json.dumps(loaded, sort_keys=True) + "\n")
            with self.assertRaisesRegex(
                    E.EvidenceProducerError, "not monotonic"):
                E._validate_c6_correctness_receipt(
                    E.proofs.load_receipt(receipt, schema=E.C6_CORRECTNESS_SCHEMA),
                    current)

    def test_split_c6_malformed_input_manifest_refuses_typed(self):
        """Audit D1: non-mapping manifest structures raise EvidenceProducerError,
        never AttributeError, even under a coherent reseal."""
        for label, payload in (
                ("array", b"[]\n"),
                ("scalar", b"42\n"),
                ("bad-files", b'{"schema":"epyc.autokernel.c6_input_binding.v1",'
                             b'"operation":"MUL_MAT","input_dir":"/tmp/x",'
                             b'"input_identity_sha256":"' + b"0" * 64 +
                             b'","files":[{"name":"weights"}]}\n')):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                current = plan(Path(directory) / "inputs")
                produce_evidence(directory, plan_=current)
                receipt = Path(directory) / "evidence" / "correctness" / \
                    "c6-receipt.json"
                loaded = json.loads(receipt.read_text())
                manifest_path = Path(loaded["input_binding"]["path"])
                manifest_path.write_bytes(payload)
                loaded["input_binding"]["sha256"] = hashlib.sha256(
                    payload).hexdigest()
                loaded["receipt_sha256"] = E.schemas.content_hash({
                    key: value for key, value in loaded.items()
                    if key != "receipt_sha256"})
                receipt.write_text(
                    json.dumps(loaded, sort_keys=True) + "\n")
                with self.assertRaises(E.EvidenceProducerError):
                    E._validate_c6_correctness_receipt(
                        E.proofs.load_receipt(
                            receipt, schema=E.C6_CORRECTNESS_SCHEMA), current)

    def test_split_c6_leg_argv_paths_bind_to_verified_files(self):
        """Audit D2: the sealed leg argv is re-derived from the VERIFIED binding
        fields (input_dir/output/ready/continue), so a path substitution in the
        argv is refused even though the argv is internally consistent."""
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs")
            produce_evidence(directory, plan_=current)
            receipt = Path(directory) / "evidence" / "correctness" / \
                "c6-receipt.json"
            loaded = json.loads(receipt.read_text())
            leg = loaded["per_leg_bindings"][0]
            argv = leg["argv"]
            argv[argv.index("--input-dir") + 1] = str(
                Path(leg["input_dir"]).parent / "other-inputs")
            loaded["receipt_sha256"] = E.schemas.content_hash({
                key: value for key, value in loaded.items()
                if key != "receipt_sha256"})
            receipt.write_text(json.dumps(loaded, sort_keys=True) + "\n")
            with self.assertRaisesRegex(
                    E.EvidenceProducerError, "deterministic derivation"):
                E._validate_c6_correctness_receipt(
                    E.proofs.load_receipt(
                        receipt, schema=E.C6_CORRECTNESS_SCHEMA), current)

    def test_split_c6_leg_residency_must_include_child_pid(self):
        """Audit D3: a coherently resealed leg residency whose kfd_pids omit the
        leg's child_pid is refused."""
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs")
            produce_evidence(directory, plan_=current)
            receipt = Path(directory) / "evidence" / "correctness" / \
                "c6-receipt.json"
            loaded = json.loads(receipt.read_text())
            leg = loaded["per_leg_bindings"][0]
            leg["residency"]["kfd_pids"] = [9999]
            loaded["receipt_sha256"] = E.schemas.content_hash({
                key: value for key, value in loaded.items()
                if key != "receipt_sha256"})
            receipt.write_text(json.dumps(loaded, sort_keys=True) + "\n")
            with self.assertRaisesRegex(
                    E.EvidenceProducerError, "residency summary"):
                E._validate_c6_correctness_receipt(
                    E.proofs.load_receipt(
                        receipt, schema=E.C6_CORRECTNESS_SCHEMA), current)

    def test_shared_reward_rocprof_uses_one_binary_with_separate_hashed_hip_arms(self):
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs", shared_reward=True)
            runtime_body = json.loads(current.shared_runtime.runtime_receipt.path.read_text())
            split = runtime_body["split_runtime_manifest"]
            class VerifiedRuntime:
                reward_binary = current.shared_runtime.measurement_binary.path
                anchor_hip_dir = current.shared_runtime.anchor_hip_library.path.parent
                candidate_hip_dir = current.shared_runtime.candidate_hip_library.path.parent
                def to_dict(self):
                    return split
            with mock.patch.object(E.split_runtime_verifier, "verify_split_runtime",
                                   return_value=VerifiedRuntime()):
                bundle, executors, _claims = produce_evidence(
                    directory, plan_=current,
                    executors=FakeExecutors(runtime_maps={
                        "candidate": runtime_maps_for(current, "candidate"),
                        "anchor": runtime_maps_for(current, "anchor")}))
            self.assertEqual(executors.calls[5][2], executors.calls[6][2])
            self.assertIn(str(current.shared_runtime.measurement_binary.path), executors.calls[5][2])
            self.assertNotEqual(dict(executors.calls[5][3])["LD_LIBRARY_PATH"],
                                dict(executors.calls[6][3])["LD_LIBRARY_PATH"])
            pair = json.loads((Path(directory) / "evidence" / "attribution-pair.json").read_text())
            self.assertEqual(pair["shared_runtime"], E._shared_runtime_reference(current.shared_runtime))
            self.assertEqual(bundle.candidate.hip_library_sha256,
                             current.shared_runtime.candidate_hip_library.sha256)
            self.assertEqual(pair["candidate_runtime_maps_identity"]["arm"], "candidate")
            self.assertEqual(pair["anchor_runtime_maps_identity"]["arm"], "anchor")

    def test_shared_reward_injects_only_producer_owned_distinct_rocprof_output_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs", shared_reward=True)
            argv = current.candidate_rocprof_argv + ("-o", E.ROCPROF_TIMESTAMP_OUTPUT)
            current = replace(current, candidate_rocprof_argv=argv, anchor_rocprof_argv=argv)
            current.policy.path.write_text(json.dumps(E._policy_payload(current), sort_keys=True))
            current = replace(current, policy=replace(
                current.policy, sha256=hashlib.sha256(current.policy.path.read_bytes()).hexdigest()))
            runtime_body = json.loads(current.shared_runtime.runtime_receipt.path.read_text())
            split = runtime_body["split_runtime_manifest"]
            class VerifiedRuntime:
                reward_binary = current.shared_runtime.measurement_binary.path
                anchor_hip_dir = current.shared_runtime.anchor_hip_library.path.parent
                candidate_hip_dir = current.shared_runtime.candidate_hip_library.path.parent
                def to_dict(self):
                    return split
            with mock.patch.object(E.split_runtime_verifier, "verify_split_runtime",
                                   return_value=VerifiedRuntime()):
                _bundle, executors, _claims = produce_evidence(
                    directory, plan_=current,
                    executors=FakeExecutors(runtime_maps={
                        "candidate": runtime_maps_for(current, "candidate"),
                        "anchor": runtime_maps_for(current, "anchor")}))
            candidate_argv, anchor_argv = executors.calls[5][2], executors.calls[6][2]
            self.assertNotEqual(candidate_argv, anchor_argv)
            self.assertEqual(
                E._receipt_rocprof_template({"command_argv": candidate_argv,
                                              "timestamp_csv_path": str(Path(directory) / "evidence" / "attribution-candidate" / "timestamps.csv")}),
                E._receipt_rocprof_template({"command_argv": anchor_argv,
                                              "timestamp_csv_path": str(Path(directory) / "evidence" / "attribution-anchor" / "timestamps.csv")}))
            self.assertIn(str(Path(directory) / "evidence" / "attribution-candidate" / "timestamps.csv"), candidate_argv)
            self.assertIn(str(Path(directory) / "evidence" / "attribution-anchor" / "timestamps.csv"), anchor_argv)

    def test_tampered_file_is_rejected_by_recursive_bundle_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            produce_evidence(directory)
            root = Path(directory) / "evidence"
            (root / "correctness/stdout.txt").write_text("3/3 tests passed\ntamper\n")
            with self.assertRaisesRegex(E.EvidenceProducerError, "bytes changed"):
                E.load_gpu_source_evidence_bundle(root / "proof-bundle.json")

    def test_wrong_identity_and_runtime_config_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            produce_evidence(directory)
            root = Path(directory) / "evidence"
            candidate = P.load_receipt(
                root / "attribution-candidate/receipt.json",
                schema=E.ATTRIBUTION_SCHEMA)["body"]
            wrong_identity = plan(Path(directory) / "wrong-identity")
            object.__setattr__(wrong_identity, "candidate", identity("q"))
            with self.assertRaisesRegex(E.EvidenceProducerError, "identity/config"):
                E._validate_attribution_body(candidate, plan=wrong_identity,
                                             arm="candidate")
            wrong_config = plan(Path(directory) / "wrong-config")
            object.__setattr__(wrong_config, "runtime_config_sha256", digest("z"))
            with self.assertRaisesRegex(E.EvidenceProducerError, "identity/config"):
                E._validate_attribution_body(candidate, plan=wrong_config,
                                             arm="candidate")

    def test_nonoverlap_refuses_but_releases_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            claims = ClaimFactory()
            with self.assertRaisesRegex(E.EvidenceProducerError, "no KFD"):
                produce_evidence(directory, executors=FakeExecutors(non_overlap=True),
                             claims=claims)
            self.assertEqual(len(claims.claims), 1)
            self.assertTrue(claims.claims[0].released)
            self.assertFalse((Path(directory) / "evidence/proof-bundle.json").exists())

    def test_failed_exit_and_failed_correctness_never_mint_bundle(self):
        for executor, message in (
            (FakeExecutors(correctness_exit=7), "exited nonzero"),
            (FakeExecutors(correctness_summary="2/2 tests passed"),
             "exact expected case count"),
            (FakeExecutors(rocprof_exit=9), "rocprof command exited nonzero"),
        ):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory:
                claims = ClaimFactory()
                with self.assertRaisesRegex(E.EvidenceProducerError, message):
                    produce_evidence(directory, executors=executor, claims=claims)
                self.assertTrue(all(claim.released for claim in claims.claims))
                self.assertFalse((Path(directory) / "evidence/proof-bundle.json").exists())

    def test_completed_correctness_survives_a_later_attribution_refusal(self):
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs")
            with self.assertRaisesRegex(
                    E.EvidenceProducerError, "rocprof command exited nonzero"):
                produce_evidence(
                    directory, plan_=current,
                    executors=FakeExecutors(rocprof_exit=9))
            receipt = Path(directory) / "evidence/correctness/receipt.json"
            self.assertTrue(receipt.is_file())
            loaded = E.load_gpu_source_correctness_receipt(receipt, current)
            self.assertEqual(loaded["body"]["result"], "PASS")
            self.assertEqual(loaded["body"]["passed_cases"], 3)

    def test_typed_parse_refusal_is_durable_and_releases_the_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs")
            claims = ClaimFactory()
            with self.assertRaisesRegex(
                    E.CorrectnessParseRefusal, "no test-backend-ops console frame"):
                produce_evidence(
                    directory, plan_=current, claims=claims,
                    executors=FakeExecutors(correctness_summary="unparseable"))
            self.assertEqual(len(claims.claims), 1)
            self.assertTrue(claims.claims[0].released)
            refusal = Path(directory) / "evidence/correctness/refusal.json"
            self.assertTrue(refusal.is_file())
            loaded = E.load_gpu_source_correctness_refusal(refusal, current)
            self.assertEqual(
                loaded["body"]["classification"], "output_parse_refusal")
            self.assertFalse(
                (Path(directory) / "evidence/correctness/receipt.json").exists())

    def test_missing_release_refuses(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(E.EvidenceProducerError, "release is missing"):
                produce_evidence(directory, claims=ClaimFactory(missing_release_at=1))

    def test_inverse_mismatch_refuses(self):
        with tempfile.TemporaryDirectory() as directory:
            claims = ClaimFactory()
            with self.assertRaisesRegex(E.EvidenceProducerError, "old_kernel"):
                produce_evidence(directory, executors=FakeExecutors(inverse_bad=True),
                             claims=claims)
            self.assertEqual(len(claims.claims), 3)
            self.assertTrue(all(claim.released for claim in claims.claims))

    def test_forbidden_dispatch_refuses(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(E.EvidenceProducerError, "forbidden dispatch"):
                produce_evidence(directory, executors=FakeExecutors(forbidden=True))

    def test_changed_invariant_refuses(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(E.EvidenceProducerError, "changed an invariant"):
                produce_evidence(directory,
                             executors=FakeExecutors(invariant_changed=True))

    def test_unverified_claim_refuses_before_executor_and_releases(self):
        with tempfile.TemporaryDirectory() as directory:
            executors, claims = FakeExecutors(), ClaimFactory()
            with self.assertRaisesRegex(E.EvidenceProducerError, "before execution"):
                produce_evidence(directory, executors=executors, claims=claims,
                             verifier=lambda _receipt: False)
            self.assertEqual(executors.calls, [])
            self.assertTrue(claims.claims[0].released)

    def test_file_backed_identity_policy_and_profiler_input_tamper_refuse(self):
        for target in ("candidate_binary", "policy", "timestamp_input"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                current = plan(Path(directory) / "inputs")
                if target == "candidate_binary":
                    path = current.identity_files.candidate.binary.path
                elif target == "policy":
                    path = current.policy.path
                else:
                    path = next(x.path for x in current.candidate_rocprof_inputs
                                if x.role == "timestamp_input")
                path.write_bytes(path.read_bytes() + b"tamper")
                executors = FakeExecutors()
                with self.assertRaisesRegex(E.EvidenceProducerError, "bytes changed"):
                    produce_evidence(directory, executors=executors, plan_=current)
                self.assertEqual(executors.calls, [])
                self.assertFalse((Path(directory) / "evidence").exists())

    def test_source_tree_receipt_requires_complete_self_hashed_tree_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs")
            source = current.identity_files.candidate.source_identity.path
            body = json.loads(source.read_text())
            body["tree"]["entries"][0][2] = "../measurement-reward-hack"
            body["receipt_sha256"] = E.schemas.content_hash(
                {key: value for key, value in body.items() if key != "receipt_sha256"})
            source.write_text(json.dumps(body, sort_keys=True))
            carrier = replace(current.identity_files.candidate.source_identity,
                              sha256=hashlib.sha256(source.read_bytes()).hexdigest())
            current = replace(current, identity_files=replace(
                current.identity_files,
                candidate=replace(current.identity_files.candidate,
                                  source_identity=carrier)))
            policy = json.loads(current.policy.path.read_text())
            policy["identity_files"] = E._identity_files_reference(current.identity_files)
            current.policy.path.write_text(json.dumps(policy, sort_keys=True))
            current = replace(current, policy=replace(
                current.policy,
                sha256=hashlib.sha256(current.policy.path.read_bytes()).hexdigest()))
            with self.assertRaisesRegex(E.EvidenceProducerError, "source tree entry"):
                produce_evidence(directory, plan_=current)

    def test_unapplied_manifest_wrong_environment_and_cwd_refuse(self):
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs")
            materialization = current.identity_files.materialization.path
            raw = json.loads(materialization.read_text())
            raw["patch_applied"] = False
            raw["receipt_sha256"] = E.schemas.content_hash(
                {key: value for key, value in raw.items() if key != "receipt_sha256"})
            materialization.write_text(json.dumps(raw, sort_keys=True))
            changed = replace(
                current.identity_files.materialization,
                sha256=hashlib.sha256(materialization.read_bytes()).hexdigest())
            current = replace(current, identity_files=replace(
                current.identity_files, materialization=changed))
            policy = json.loads(current.policy.path.read_text())
            policy["correctness_environment"] = [list(x) for x in current.correctness_environment]
            policy["candidate_rocprof_environment"] = [list(x) for x in current.candidate_rocprof_environment]
            policy["anchor_rocprof_environment"] = [list(x) for x in current.anchor_rocprof_environment]
            current.policy.path.write_text(json.dumps(policy, sort_keys=True))
            current = replace(current, policy=replace(
                current.policy,
                sha256=hashlib.sha256(current.policy.path.read_bytes()).hexdigest()))
            with self.assertRaisesRegex(E.EvidenceProducerError, "manifest-applied"):
                produce_evidence(directory, plan_=current)
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs")
            with self.assertRaisesRegex(E.EvidenceProducerError, "LD_LIBRARY_PATH"):
                replace(current, correctness_environment=(
                    ("LD_LIBRARY_PATH", "/wrong/generation"),))
            bad_cwd = Path(directory) / "missing"
            with self.assertRaisesRegex(E.EvidenceProducerError, "working directory"):
                replace(current, execution_cwd=bad_cwd)

    def test_shell_metacharacters_are_rejected_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            current = plan(Path(directory) / "inputs")
            with self.assertRaisesRegex(E.EvidenceProducerError, "shell metacharacters"):
                replace(current, correctness_argv=(
                    str(current.correctness_inputs[0].path), ";", "evil"))

    def test_direct_executor_spawns_exact_argv_without_shell_and_samples_child(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invocation = E.CommandInvocation(
                kind="correctness", arm="candidate", argv=("/bin/true",),
                stdout_path=(root / "stdout").resolve(),
                stderr_path=(root / "stderr").resolve(),
                working_directory=root.resolve(),
                environment=(("LD_LIBRARY_PATH", "/test/lib"),))

            class Child:
                pid = 9191
                polls = 0
                def poll(self):
                    self.polls += 1
                    return None if self.polls == 1 else 0
                def wait(self):
                    return 0
                def terminate(self):
                    raise AssertionError("unexpected terminate")

            child = Child()
            popen = mock.Mock(return_value=child)

            def sampler(pid):
                return E.GpuResidencySample(
                    observed_monotonic_ns=__import__("time").monotonic_ns(),
                    device_id="mi210_0", kfd_pids=(pid,), vram_bytes=4096)

            executor = E.SubprocessCommandExecutor(
                residency_sampler=sampler,
                sample_interval_s=.00001, popen=popen)
            capture = executor(invocation)
            self.assertEqual(capture.argv, ("/bin/true",))
            self.assertEqual(capture.child_pid, 9191)
            self.assertTrue(capture.samples)
            self.assertNotIn("shell", popen.call_args.kwargs)
            self.assertEqual(popen.call_args.args[0], ["/bin/true"])
            self.assertEqual(popen.call_args.kwargs["cwd"], str(root.resolve()))
            self.assertEqual(popen.call_args.kwargs["env"]["LD_LIBRARY_PATH"],
                             "/test/lib")

    def test_direct_executor_captures_maps_only_during_owned_resident_rocprof_call(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invocation = E.CommandInvocation(
                kind="rocprof", arm="candidate", argv=("/bin/true",),
                stdout_path=(root / "stdout").resolve(), stderr_path=(root / "stderr").resolve(),
                timestamp_csv_path=(root / "timestamps.csv").resolve(),
                working_directory=root.resolve(), environment=(("LD_LIBRARY_PATH", "/test/lib"),),
                runtime_maps_required=True, runtime_maps_context={"sealed": "context"})
            class Child:
                pid = 9393
                polls = 0
                def poll(self):
                    self.polls += 1
                    return None if self.polls == 1 else 0
                def wait(self):
                    return 0
            seen = []
            def maps(call, child_pid, sample):
                seen.append((call.arm, child_pid, sample.kfd_pids, call.runtime_maps_context))
                return {"maps": "captured"}
            executor = E.SubprocessCommandExecutor(
                residency_sampler=lambda pid: E.GpuResidencySample(
                    observed_monotonic_ns=__import__("time").monotonic_ns(), device_id="mi210_0",
                    kfd_pids=(pid,), vram_bytes=4096), runtime_maps_sampler=maps,
                sample_interval_s=.00001, popen=mock.Mock(return_value=Child()))
            capture = executor(invocation)
            self.assertEqual(capture.runtime_maps_identity, {"maps": "captured"})
            self.assertEqual(seen, [("candidate", 9393, (9393,), {"sealed": "context"})])

    def test_direct_executor_retries_only_typed_runtime_maps_startup_race(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invocation = E.CommandInvocation(
                kind="rocprof", arm="candidate", argv=("/bin/true",),
                stdout_path=(root / "stdout").resolve(), stderr_path=(root / "stderr").resolve(),
                timestamp_csv_path=(root / "timestamps.csv").resolve(),
                working_directory=root.resolve(), environment=(("LD_LIBRARY_PATH", "/test/lib"),),
                runtime_maps_required=True, runtime_maps_context={"sealed": "context"})

            class Child:
                pid = 9394
                polls = 0
                def poll(self):
                    self.polls += 1
                    return None if self.polls <= 2 else 0
                def wait(self):
                    return 0

            attempts = []
            def maps(_call, _child_pid, _sample):
                attempts.append(len(attempts) + 1)
                if len(attempts) == 1:
                    raise E.RuntimeMapsNotReady("model mapping is not complete")
                return {"maps": "captured-after-startup"}

            executor = E.SubprocessCommandExecutor(
                residency_sampler=lambda pid: E.GpuResidencySample(
                    observed_monotonic_ns=__import__("time").monotonic_ns(), device_id="mi210_0",
                    kfd_pids=(pid,), vram_bytes=4096), runtime_maps_sampler=maps,
                sample_interval_s=.00001, popen=mock.Mock(return_value=Child()))
            capture = executor(invocation)
            self.assertEqual(attempts, [1, 2])
            self.assertEqual(capture.runtime_maps_identity,
                             {"maps": "captured-after-startup"})

    def test_direct_executor_refuses_if_runtime_maps_never_become_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invocation = E.CommandInvocation(
                kind="rocprof", arm="candidate", argv=("/bin/true",),
                stdout_path=(root / "stdout").resolve(), stderr_path=(root / "stderr").resolve(),
                timestamp_csv_path=(root / "timestamps.csv").resolve(),
                working_directory=root.resolve(), environment=(("LD_LIBRARY_PATH", "/test/lib"),),
                runtime_maps_required=True, runtime_maps_context={"sealed": "context"})

            class Child:
                pid = 9395
                polls = 0
                def poll(self):
                    self.polls += 1
                    return None if self.polls == 1 else 0
                def wait(self):
                    return 0

            executor = E.SubprocessCommandExecutor(
                residency_sampler=lambda pid: E.GpuResidencySample(
                    observed_monotonic_ns=__import__("time").monotonic_ns(), device_id="mi210_0",
                    kfd_pids=(pid,), vram_bytes=4096),
                runtime_maps_sampler=lambda *_args: (_ for _ in ()).throw(
                    E.RuntimeMapsNotReady("model mapping is not complete")),
                sample_interval_s=.00001, popen=mock.Mock(return_value=Child()))
            with self.assertRaisesRegex(E.EvidenceProducerError,
                                        "did not prove the sealed arm"):
                executor(invocation)

    def test_direct_executor_does_not_retry_untyped_runtime_maps_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invocation = E.CommandInvocation(
                kind="rocprof", arm="candidate", argv=("/bin/true",),
                stdout_path=(root / "stdout").resolve(), stderr_path=(root / "stderr").resolve(),
                timestamp_csv_path=(root / "timestamps.csv").resolve(),
                working_directory=root.resolve(), environment=(("LD_LIBRARY_PATH", "/test/lib"),),
                runtime_maps_required=True, runtime_maps_context={"sealed": "context"})

            class Child:
                pid = 9396
                alive = True
                terminated = False
                def poll(self):
                    return None if self.alive else -15
                def terminate(self):
                    self.terminated = True
                    self.alive = False
                def wait(self, timeout=None):
                    return -15

            child = Child()
            executor = E.SubprocessCommandExecutor(
                residency_sampler=lambda pid: E.GpuResidencySample(
                    observed_monotonic_ns=__import__("time").monotonic_ns(), device_id="mi210_0",
                    kfd_pids=(pid,), vram_bytes=4096),
                runtime_maps_sampler=lambda *_args: (_ for _ in ()).throw(
                    E.EvidenceProducerError("runtime identity is ambiguous")),
                sample_interval_s=.00001, popen=mock.Mock(return_value=child))
            with self.assertRaisesRegex(E.EvidenceProducerError,
                                        "runtime identity is ambiguous"):
                executor(invocation)
            self.assertTrue(child.terminated)

    def test_shared_rocprof_without_production_maps_callback_refuses(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invocation = E.CommandInvocation(
                kind="rocprof", arm="candidate", argv=("/bin/true",),
                stdout_path=(root / "stdout").resolve(), stderr_path=(root / "stderr").resolve(),
                timestamp_csv_path=(root / "timestamps.csv").resolve(),
                working_directory=root.resolve(), environment=(("LD_LIBRARY_PATH", "/test/lib"),),
                runtime_maps_required=True, runtime_maps_context={"sealed": "context"})
            class Child:
                pid = 9494
                polls = 0
                def poll(self):
                    self.polls += 1
                    return None if self.polls == 1 else 0
                def wait(self, timeout=None):
                    return 0
                def terminate(self):
                    return None
            executor = E.SubprocessCommandExecutor(
                residency_sampler=lambda pid: E.GpuResidencySample(
                    observed_monotonic_ns=__import__("time").monotonic_ns(), device_id="mi210_0",
                    kfd_pids=(pid,), vram_bytes=4096), sample_interval_s=.00001,
                popen=mock.Mock(return_value=Child()))
            with self.assertRaisesRegex(E.EvidenceProducerError, "maps sampler"):
                executor(invocation)

    def test_sampler_exception_terminates_then_kills_exact_child(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invocation = E.CommandInvocation(
                kind="correctness", arm="candidate", argv=("/bin/true",),
                stdout_path=(root / "stdout").resolve(),
                stderr_path=(root / "stderr").resolve(),
                working_directory=root.resolve(),
                environment=(("LD_LIBRARY_PATH", "/test/lib"),))

            class Child:
                pid = 9292
                alive = True
                terminated = False
                killed = False
                def poll(self):
                    return None if self.alive else -9
                def terminate(self):
                    self.terminated = True
                def kill(self):
                    self.killed = True
                    self.alive = False
                def wait(self, timeout=None):
                    if self.alive and timeout is not None:
                        raise __import__("subprocess").TimeoutExpired("fake", timeout)
                    return -9

            child = Child()
            executor = E.SubprocessCommandExecutor(
                residency_sampler=lambda _pid: (_ for _ in ()).throw(
                    RuntimeError("sample failed")),
                sample_interval_s=.00001,
                popen=mock.Mock(return_value=child))
            with self.assertRaisesRegex(RuntimeError, "sample failed"):
                executor(invocation)
            self.assertTrue(child.terminated)
            self.assertTrue(child.killed)
            self.assertIsNotNone(child.poll())

    def test_borrowed_phase_end_cannot_masquerade_as_physical_release(self):
        with tempfile.TemporaryDirectory() as directory:
            evidence_plan = plan(Path(directory) / "inputs")
            opened = FakeClaim(1, evidence_plan.device_id, {
                "holder_label": "outer", "purpose": "outer",
                "campaign_id": evidence_plan.campaign_id}).receipt()
            phase_end = {
                "schema": E.BORROWED_PHASE_SCHEMA,
                "mode": "borrowed_outer_reservation",
                "outer_claim_id": opened["claim_id"],
                "device_id": evidence_plan.device_id,
                "campaign_id": evidence_plan.campaign_id,
                "phase_ended_at": "2026-08-14T00:00:01Z",
                "physical_release": False,
            }
            body = {"device_claim_open": opened,
                    "device_claim_mode": "borrowed_outer_reservation",
                    "device_claim_borrowed_phase_end": phase_end}
            E._validate_claim_boundary(body, plan=evidence_plan)
            forged = {**body, "device_claim_released": {
                **opened, "released_at": "2026-08-14T00:00:01Z"}}
            with self.assertRaisesRegex(E.EvidenceProducerError, "physical"):
                E._validate_claim_boundary(forged, plan=evidence_plan)
