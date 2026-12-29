"""Offline acceptance tests for the MOBIUS ROCm 6.2 paired experiment."""

from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path
import struct
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import mobius_flash_rocm62_v5_paired as m


def test_real_artifact_and_rocm_venv():
    result = m.verify_artifact()
    assert result["status"] == "PASS"
    assert result["checksums_verified"] == 4
    assert (result["projection_pairs"], result["tensors"], result["target_modules"]) == (248, 496, 12)
    assert (result["rank"], result["alpha"]) == (16, 32)
    assert result["temperatures"].keys() == m.HEADS
    assert all(0.25 <= t <= 4.0 for t in result["temperatures"].values())
    assert m.validate_venv()["torch_wheel"] == "torch-2.6.0+rocm6.2.4"
    with pytest.raises(m.ContractError, match="isolated"):
        m.validate_venv(Path("/mnt/raid0/llm/epyc-orchestrator/.venv"))


@pytest.fixture
def bundle(tmp_path):
    for name in m.BUNDLE_FILES - {"adapter.safetensors"}:
        (tmp_path / name).write_bytes((m.ARTIFACT / name).read_bytes())
    # A sparse copy of the real header layout avoids duplicating the weight data.
    original = m.ARTIFACT / "adapter.safetensors"
    with original.open("rb") as stream:
        prefix = stream.read(8)
        size, = struct.unpack("<Q", prefix)
        header = stream.read(size)
    weights = tmp_path / original.name
    with weights.open("wb") as stream:
        stream.write(prefix + header)
        stream.truncate(original.stat().st_size)
    config = m.read_object(tmp_path / "adapter_config.json")
    config["sha256"] = m.file_digest(weights)
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    update_checksums(tmp_path)
    return tmp_path


def update_checksums(bundle):
    (bundle / "SHA256SUMS").write_text("".join(
        f"{m.file_digest(bundle / name)}  ./{name}\n" for name in sorted(m.BUNDLE_FILES)
    ))


def test_tampered_checksum(bundle):
    path = bundle / "validation_calibration.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(m.ContractError, match="SHA256 mismatch"):
        m.verify_artifact(bundle)


def test_wrong_rank_after_rehash(bundle):
    path = bundle / "adapter_config.json"
    path.write_text(json.dumps(m.read_object(path) | {"rank": 32}))
    update_checksums(bundle)
    with pytest.raises(m.ContractError, match="adapter_config rank"):
        m.verify_artifact(bundle)


def test_invalid_head_temperature_after_rehash(bundle):
    path = bundle / "validation_calibration.json"
    calibration = m.read_object(path)
    calibration["temperatures"]["fast_worker_gate"] = float("nan")
    path.write_text(json.dumps(calibration))
    update_checksums(bundle)
    with pytest.raises(m.ContractError, match="calibration"):
        m.verify_artifact(bundle)


@pytest.mark.parametrize("data", [b"", b"corrupt!", struct.pack("<Q", 2) + b"{}",
                                  struct.pack("<Q", 3) + b"{\xff}"])
def test_corrupt_safetensors_header(tmp_path, data):
    path = tmp_path / "adapter.safetensors"
    path.write_bytes(data)
    with pytest.raises(m.ContractError, match="safetensors"):
        m.verify_safetensors(path)


@pytest.mark.parametrize("mutation,match", [
    ("missing", "tensor names"), ("extra", "tensor names"), ("dtype", "dtype/shape"),
    ("width", "dtype/shape"), ("offset", "offsets"), ("overlap", "hole or overlap"),
    ("duplicate", "duplicate JSON key"),
])
def test_safetensors_inventory_and_byte_ranges(tmp_path, mutation, match):
    with (m.ARTIFACT / "adapter.safetensors").open("rb") as stream:
        length, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(length))
    payload = (m.ARTIFACT / "adapter.safetensors").stat().st_size - length - 8
    first, second = tuple(header)[:2]
    if mutation == "missing":
        del header[first]
    elif mutation == "extra":
        header["fake.lora_a"] = header[first]
    elif mutation == "dtype":
        header[first]["dtype"] = "BF16"
    elif mutation == "width":
        header[first]["shape"][1] = 2048
    elif mutation == "offset":
        header[first]["data_offsets"][1] -= 4
    elif mutation == "overlap":
        start, end = header[second]["data_offsets"]
        header[second]["data_offsets"] = [start - 4, end - 4]
    raw = json.dumps(header).encode()
    if mutation == "duplicate":
        raw = raw[:-1] + f', "{first}": {{}}}}'.encode()
    path = tmp_path / "adapter.safetensors"
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(raw)) + raw)
        stream.truncate(stream.tell() + payload)
    with pytest.raises(m.ContractError, match=match):
        m.verify_safetensors(path)


def distributions(fixture, first=0.5):
    return [dict(zip(options, [first, 1 - first, *([0] * (len(options) - 2))], strict=True))
            for options in fixture["options"]]


def test_frozen_fixture_manifest_and_graph(monkeypatch):
    manifest = m.build_parity_manifest()
    assert manifest == m.build_parity_manifest()
    assert m.digest(manifest) == m.PARITY_SHA256
    assert len(m.parity_fixtures()) == 32
    assert {row["suite"] for row in manifest["fixtures"]} == {"TD-16", "TD-17", "TD-19", "routing", "decision"}
    assert manifest["state_reads"] == 1 and manifest["decode_steps"] == 0
    assert manifest["readout"] == "cls_out_fp32"
    assert manifest["attention_mask"] == "prefix_bidir"
    schedule = [(i, lap) for start, end, steps in manifest["graph"]
                for lap in range(len(steps)) for i in range(start, end)]
    sys.path.insert(0, str(m.ROOT / "scripts" / "kernel_rnd"))
    import mobius_flash_loop_contract as loop

    assert schedule == [(slot.layer, slot.lap) for slot in loop.LOOP_SCHEDULE]
    assert len(schedule) == 44
    assert [steps for _, _, steps in manifest["graph"][1:-1]] == [(0.5, 0.5)] * 3
    monkeypatch.setattr(m, "PARITY_CASES", m.PARITY_CASES[::-1])
    with pytest.raises(m.ContractError, match="SHA-256"):
        m.parity_fixtures()


@pytest.mark.parametrize("prob,status", [(0.5009, "PASS"), (0.501, "PASS"),
                                         (0.501000000000001, "FAIL"), (0.5011, "FAIL")])
def test_parity_threshold(prob, status):
    report = m.evaluate_parity(distributions, lambda row: distributions(row, prob))
    assert report["status"] == status
    assert report["count"] == 32
    assert report["max_abs_prob_diff"] == pytest.approx(prob - 0.5)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf"), -0.1, 0.3])
def test_parity_rejects_invalid_distributions(invalid):
    cpu = {row["id"]: distributions(row) for row in m.parity_fixtures()}
    rocm = deepcopy(cpu)
    last = rocm["parity-32"][-1]
    last[next(iter(last))] = invalid
    with pytest.raises(m.ContractError, match="probability distribution"):
        m.verify_parity(cpu, rocm)


def test_parity_rejects_missing_fixture_question_and_label():
    cpu = {row["id"]: distributions(row) for row in m.parity_fixtures()}
    rocm = deepcopy(cpu)
    del rocm["parity-32"]
    with pytest.raises(m.ContractError, match="32 fixture IDs"):
        m.verify_parity(cpu, rocm)
    rocm["parity-32"] = cpu["parity-32"][:1]
    with pytest.raises(m.ContractError, match="questions"):
        m.verify_parity(cpu, rocm)
    rocm["parity-32"] = deepcopy(cpu["parity-32"])
    rocm["parity-32"][1].pop("yes")
    with pytest.raises(m.ContractError, match="probability distribution"):
        m.verify_parity(cpu, rocm)


@pytest.mark.parametrize("fault", [m.UnsupportedOperator("custom linear"), NotImplementedError("delta"),
                                   RuntimeError("HIP error: no kernel image is available"),
                                   RuntimeError("rocBLAS: ROCBLAS_STATUS_NOT_IMPLEMENTED"),
                                   RuntimeError("Could not run 'aten::linear' with arguments from the 'CUDA' backend.")])
def test_parity_stops_cleanly_on_unsupported_operator(fault):
    called = []

    def rocm(row):
        called.append(row["id"])
        if len(called) == 5:
            raise fault
        return distributions(row)

    result = m.evaluate_parity(distributions, rocm)
    assert result["status"] == "HALT_UNSUPPORTED_OP"
    assert result["fixture"] == called[-1] == "parity-05"
    assert result["completed"] == 4
    assert len(called) == 5


def test_other_parity_errors_propagate():
    def rocm(_):
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        m.evaluate_parity(distributions, rocm)


def prompt(suite, index, gold):
    return m.Prompt(f"{suite}/{index}", f"task-{index}", suite, "One input record", "routing",
                    "Which decision?", ("yes", "no"), gold)


def paired_rows(count=12):
    rows = []
    for suite in m.SUITES[:-1]:
        rows.extend(prompt(suite, i, "yes" if i % 2 == 0 else "no") for i in range(count))
    for i in range(count):
        parent = prompt(m.SENSITIVITY, i, "yes")
        rows.extend((
            replace(parent, id=f"pair-{i}/base", pair_id=f"p-{i}", role="base"),
            replace(parent, id=f"pair-{i}/flip", pair_id=f"p-{i}", role="flipped", gold="no"),
            replace(parent, id=f"pair-{i}/inert", pair_id=f"p-{i}", role="inert", anchor="base"),
        ))
    return rows


def observations(rows, *, correct=lambda _: True, confidence=lambda _: 0.8, peak=6.4, latency=20):
    result = {}
    for row in rows:
        other = next(option for option in row.options if option != row.gold)
        answer = row.gold if correct(row) else other
        p = confidence(row)
        values = {key: p if key == answer else 1 - p for key in row.options}
        result[row.id] = m.Observation(values, answer, latency, peak)
    return result


def test_live_catalog_size_and_paired_coverage():
    sensitivity = m.sensitivity_prompts()
    assert len(sensitivity) == 1200
    assert len({row.pair_id for row in sensitivity}) == 400
    assert all(sum(row.role == role for row in sensitivity) == 400 for role in ("base", "flipped", "inert"))
    rows = [r for r in paired_rows(60) if r.suite != m.SENSITIVITY] + sensitivity
    assert len(m.validate_manifest(rows, full=True)) == 64
    with pytest.raises(m.ContractError, match="incomplete sensitivity"):
        m.validate_manifest(rows[:-1], full=True)


def test_paired_metrics_bootstrap_and_complementarity():
    rows = paired_rows()
    results = {
        "A1": observations(rows, correct=lambda row: row.task_id != "task-0"),
        "A2": observations(rows, correct=lambda row: row.task_id != "task-1"),
        "B": observations(rows, correct=lambda row: row.role != "flipped"),
        "C": observations(rows, confidence=lambda _: 0.9),
    }
    report = m.evaluate(rows, results, repeats=35, seed=91)
    assert report == m.evaluate(rows, dict(reversed(list(results.items()))), repeats=35, seed=91)
    assert report["manifest_sha256"] == m.validate_manifest(rows)
    assert set(report["suites"]) == set(m.SUITES)
    td = report["suites"]["TD-16"]
    assert td["task_clusters"] == 12
    c = td["metrics"]["C"]
    assert c["accuracy"] == c["auroc"] == 1
    assert c["nll"] == pytest.approx(0.105360516)
    assert c["ece_15bin"] == pytest.approx(0.1)
    assert c["p50_ms"] == c["p95_ms"] == 20
    assert c["peak_vram_gib"] == 6.4
    assert c["ci95"]["accuracy"] == [1, 1]
    assert td["metrics"]["A1"]["ci95"]["accuracy"][0] < td["metrics"]["A1"]["accuracy"]
    assert len(td["pairs"]) == 6
    matrix = td["pairs"]["A1:A2"]
    assert matrix["agree"] == 10
    assert matrix["left_only_correct"] == matrix["right_only_correct"] == 1
    assert matrix["right_actor_lift"] == 0
    assert matrix["left_oracle_lift"] == pytest.approx(1 / 12)
    sensitivity = report["suites"][m.SENSITIVITY]["metrics"]
    assert sensitivity["B"]["directional_flip_rate"] == 0
    assert sensitivity["C"]["directional_flip_rate"] == sensitivity["C"]["inert_invariance_rate"] == 1
    assert set(sensitivity["C"]["ci95"]) == set(m.CI_METRICS)
    draws = list(m.cluster_draws([row for row in rows if row.suite == m.SENSITIVITY], 91, 4))
    assert all(len(draw) == 36 and all(sum(k == slot for _, k in draw) == 3 for slot in range(12))
               for draw in draws)


def test_failures_abstentions_and_unpaired_predictions():
    rows = paired_rows()
    results = {arm: observations(rows) for arm in m.ARMS}
    first, second = rows[:2]
    results["A1"][first.id] = m.Observation(error="timeout", latency_ms=27)
    results["A1"][second.id] = replace(results["A1"][second.id], answer=None)
    summary = m.evaluate(rows, results, repeats=10)["suites"]["TD-16"]
    a1 = summary["metrics"]["A1"]
    assert (a1["errors"], a1["abstentions"], a1["probability_rows"]) == (1, 1, 11)
    assert a1["accuracy"] == pytest.approx(10 / 12)
    assert summary["pairs"]["A1:A2"]["unavailable"] == 1
    del results["A1"][first.id]
    with pytest.raises(m.ContractError, match="paired prompt manifest"):
        m.evaluate(rows, results, repeats=10)


@pytest.mark.parametrize("winner", [
    "replace_8197", "replace_8198", "consolidate_single_int4_mux",
    "cross_model_actor_critic", "keep_incumbents",
])
def test_all_topology_outcomes(winner):
    rows = paired_rows()
    data = {"A1": observations(rows, peak=5.06), "A2": observations(rows, peak=10.27),
            "B": observations(rows, peak=20), "C": observations(rows, peak=20)}
    mux = winner == "consolidate_single_int4_mux"
    if winner in ("replace_8197", "replace_8198"):
        data["C"] = observations(rows, peak=6.4)
        if winner == "replace_8198":
            def case(row):
                return int(row.task_id.split("-")[-1]) >= 6

            data["C"] = observations(rows, peak=6.4, correct=lambda r: r.suite != "TD-17" or case(r))
            data["A1"] = observations(rows, peak=5.06, correct=lambda r: r.suite not in
                                      ("TD-17", "60-QID T4") or case(r))
    elif mux:
        data["B"] = observations(rows, peak=6.4)
        data["C"] = observations(rows, peak=6.4)
    elif winner == "cross_model_actor_critic":
        def first_half(row):
            return int(row.task_id.split("-")[-1]) < 6

        data["A1"] = observations(rows, correct=first_half, peak=5.06,
                                  confidence=lambda row: 0.95 if first_half(row) else 0.55)
        data["B"] = observations(rows, correct=lambda row: not first_half(row), peak=12,
                                 confidence=lambda row: 0.95 if not first_half(row) else 0.55,
                                 latency=30)
    report = m.evaluate(rows, data, repeats=45)
    table = m.decision_table(report, parity_passed=True, mux_noninterference=mux, mux_peak_gib=6.4)
    assert table["selected"] == winner
    assert table["topologies"][winner]["pass"] is True
    assert m.decision_table(report)["selected"] == "keep_incumbents"
    entry = table["topologies"]["consolidate_single_int4_mux"]
    assert entry["nominal_reclaimed_gib"] == pytest.approx(8.93)
    if mux:
        assert entry["measured_reclaimed_gib"] == pytest.approx(8.93)
        assert not m.decision_table(report, parity_passed=True,
                                    mux_peak_gib=6.4)["topologies"]["consolidate_single_int4_mux"]["pass"]


def test_six_variants_keep_all_four_arms_paired():
    rows = paired_rows(3)
    results = {name: observations(rows) for name in m.VARIANTS}
    summary = m.evaluate(rows, results, repeats=8)["suites"]["TD-16"]
    assert summary["metrics"].keys() == m.VARIANTS.keys()
    assert len(summary["pairs"]) == 15
    assert "B_BF16:C_INT4" in summary["pairs"]


def test_incumbent_transport_and_fast_gate_are_local_and_read_only(monkeypatch):
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(name, "0")

    class MockOpener:
        def open(self, request, timeout):
            assert request.get_method() == "POST"
            assert request.full_url == "http://127.0.0.1:8198/completion"
            assert timeout == 5
            payload = json.loads(request.data)
            assert payload["cache_prompt"] is payload["post_sampling_probs"] is False
            assert payload["n_predict"] == 1
            assert payload["grammar"] == 'root ::= "A" | "B"'
            return io.BytesIO(json.dumps({
                "content": "A", "completion_probabilities": [{"top_logprobs": [
                    {"token": "A", "logprob": -0.1}, {"token": "B", "logprob": -2.0},
                ]}],
            }).encode())

    monkeypatch.setattr(m, "build_opener", lambda *_: MockOpener())
    scorer = m.incumbent_scorer("A1", {"fast_worker_gate": 1.0}, 5.06, 5,
                                authorized=True, post_autopilot=True)
    public = replace(prompt("TD-16", 1, "yes"), head="fast_worker_gate").public_input()
    assert "gold" not in public
    obs = scorer(public)
    assert obs.probabilities["yes"] > obs.probabilities["no"]
    assert obs.answer == "no" and obs.peak_vram_gib == 5.06
    assert m.NoRedirect().redirect_request(None, None, None, None, None, "http://localhost:9000") is None


def test_gpu_hidden_blocks_before_plan_or_transport(monkeypatch, capsys):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(m, "build_opener", lambda *_: pytest.fail("live transport constructed"))
    monkeypatch.setattr(m, "read_object", lambda *_: pytest.fail("live plan read"))
    with pytest.raises(m.ContractError, match="disabled device visibility"):
        m.run_live({}, authorized=True, post_autopilot=True)
    with pytest.raises(m.ContractError, match="disabled device visibility"):
        m.incumbent_scorer("A2", {}, 5, 1, authorized=True, post_autopilot=True)
    rc = m.main(["live", "/missing", "--authorize-live", "--post-autopilot"])
    assert rc == 1
    assert "disabled device visibility" in capsys.readouterr().out


@pytest.mark.parametrize("authorize,post_autopilot", [(False, False), (False, True), (True, False)])
def test_both_live_flags_required(monkeypatch, authorize, post_autopilot):
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(name, "0")
    with pytest.raises(m.ContractError, match="explicit authorization"):
        m.run_live({}, authorized=authorize, post_autopilot=post_autopilot)


@pytest.mark.parametrize("unsupported_at", [None, "INT4"])
def test_authorized_runner_with_fake_backends(monkeypatch, tmp_path, unsupported_at):
    from types import SimpleNamespace

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(m, "validate_venv", lambda _: {"path": str(Path(sys.prefix).resolve())})
    monkeypatch.setattr(m, "verify_snapshot", lambda _spec, precision: precision)
    monkeypatch.setattr(m, "verify_artifact", lambda: {"temperatures": dict.fromkeys(m.HEADS, 1.0)})
    monkeypatch.setattr(m, "_verify_device_pci", lambda _: None)
    rows = paired_rows(60)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"prompts": [m.asdict(row) for row in rows if row.suite != m.SENSITIVITY]}))
    sensitivity = m.sensitivity_prompts()
    monkeypatch.setattr(m, "sensitivity_prompts", lambda: sensitivity)
    all_rows = [row for row in rows if row.suite != m.SENSITIVITY] + sensitivity
    gold = {row.id: row.gold for row in all_rows}
    events = []
    torch = SimpleNamespace(
        version=SimpleNamespace(hip="6.2.4"), float32="f32", bfloat16="bf16",
        cuda=SimpleNamespace(device_count=lambda: 1, empty_cache=lambda: None,
                             get_device_properties=lambda _: SimpleNamespace(
                                 gcnArchName="gfx90a:sramecc+", name="AMD Instinct MI210")),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)

    def fake_runtime(precision, device, dtype):
        events.append((precision, device, dtype))
        if precision == unsupported_at and device == "cuda:0":
            raise RuntimeError("unsupported ROCm kernel")
        return SimpleNamespace(attached=False)

    def fake_attach(model, _directory):
        model.attached = True

    def fake_forward(model, row, *, adapted=False):
        assert not adapted or model.attached
        return tuple(tuple(float(adapted and i == 0) for i in range(len(options)))
                     for options in row["options"])

    def measured(row, peak):
        assert set(row) == {"id", "state", "head", "questions", "options"}
        options, = row["options"]
        return m.Observation({opt: float(opt == gold[row["id"]]) for opt in options},
                             gold[row["id"]], 20, peak)

    monkeypatch.setattr(m, "_local_runtime", fake_runtime)
    monkeypatch.setattr(m, "attach_verified_adapter", fake_attach)
    monkeypatch.setattr(m, "forward_logits", fake_forward)
    monkeypatch.setattr(m, "_score_candidate",
                        lambda model, row, torch, *, temperatures=None: measured(row, 6.4))

    def fake_incumbent(arm, _calibration, peak, _timeout, **permission):
        events.append(arm)
        assert permission == {"authorized": True, "post_autopilot": True}
        return lambda row: measured(row, peak)

    monkeypatch.setattr(m, "incumbent_scorer", fake_incumbent)
    plan = dict(venv=sys.prefix, device_pci="test-only", manifest=str(manifest),
                manifest_file_sha256=m.file_digest(manifest), manifest_sha256=m.validate_manifest(all_rows),
                snapshots={"BF16": {}, "INT4": {}}, incumbent_peak_vram_gib={"A1": 5.06, "A2": 10.27},
                incumbent_temperatures={arm: dict.fromkeys({row.head for row in all_rows}, 1.0)
                                        for arm in ("A1", "A2")},
                bootstrap_repeats=3)
    result = m.run_live(plan, authorized=True, post_autopilot=True)
    assert events[:5] == [("BF16", "cpu", "f32"), ("BF16", "cuda:0", "f32"), ("BF16", "cuda:0", "bf16"),
                         ("INT4", "cpu", "f32"), ("INT4", "cuda:0", "f32")]
    if unsupported_at:
        assert result["status"] == "HALT_UNSUPPORTED_OP"
        assert result["stage"] == "INT4 ROCm FP32 parity"
        assert len(events) == 5
    else:
        assert result["status"] == "COMPLETE"
        assert result["observations"].keys() == m.VARIANTS.keys()
        assert {item["status"] for item in result["parity"].values()} == {"PASS"}
        assert result["noninterference"] == {"BF16": True, "INT4": True}
        assert result["decisions"]["selected"] == "consolidate_single_int4_mux"
        assert events[5:] == [("INT4", "cuda:0", "bf16"), "A1", "A2"]


def test_completion_scores_ignores_empty_and_whitespace_tokens():
    payload = {
        "content": "A",
        "completion_probabilities": [{
            "top_logprobs": [
                {"token": "", "logprob": -1e6},
                {"token": "AB", "logprob": -1e5},
                {"token": "A", "logprob": -0.2},
                {"token": "B", "logprob": -1.5},
            ],
        }],
    }
    scores = m.completion_scores(payload, "AB")
    assert scores == (-0.2, -1.5)
