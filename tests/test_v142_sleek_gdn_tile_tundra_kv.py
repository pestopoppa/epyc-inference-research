import copy
import itertools
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/benchmark"))

import v142_sleek_gdn_tile_tundra_kv as bench

RECEIPT = ROOT / "data/2026-12-29/v142-sleek-gdn-tile-and-tundra-kv-ab-1/offline_isa_and_prep_receipt.json"


@pytest.fixture(scope="module")
def isa_report():
    return json.loads(bench.ISA.read_text())


@pytest.fixture(scope="module")
def isa_rows(isa_report):
    return bench.audit_rows(isa_report)


def test_real_isa_gate_and_pre_patch_baseline(isa_report, isa_rows):
    metrics = {}
    for row in isa_rows:
        key = (row["cpb"], row["s_v"], row["state_dtype"], row["mode"])
        metrics[key] = (row["vgpr"], row["agpr"], row["sgpr"], row["lds_bytes"],
                        row["scratch_bytes_per_lane"], row["waves_per_cu"])
        assert row["vgpr_spills"] == row["sgpr_spills"] == 0
        assert row["passes"] == (row["vgpr"] <= 64)
        assert row["waves_device_capacity"] == 104 * row["waves_per_cu"]

    assert len(metrics) == 24
    assert metrics[32, 64, "F32", "linear"] == (43, 0, 54, 10368, 0, 32)
    assert metrics[16, 64, "F32", "linear"] == (44, 0, 54, 9344, 0, 28)
    assert metrics[32, 128, "F32", "linear"] == (60, 0, 54, 18560, 0, 24)
    assert metrics[16, 128, "F32", "linear"] == (60, 0, 54, 17536, 0, 12)
    assert metrics[16, 128, "BF16", "tree"] == (109, 0, 66, 17664, 0, 12)
    assert sum(row["passes"] for row in isa_rows if row["cpb"] == 32) == 9
    assert sum(row["passes"] for row in isa_rows if row["cpb"] == 16) == 8

    artifacts = isa_report["artifacts"]
    raw = Path(artifacts["compiler_log"]).read_text()
    assert bench.parse_rows_isa(raw) == isa_rows
    baseline = bench.parse_rows_isa(Path(artifacts["baseline_log"]).read_text(), legacy=True)
    for old, new in zip(baseline, (r for r in isa_rows if r["cpb"] == 32), strict=True):
        assert {k: v for k, v in old.items() if k != "symbol"} == {
            k: v for k, v in new.items() if k != "symbol"
        }
    assert isa_report["default_device_isa"] == {
        "byte_identical_kernel_text": True, "byte_identical_kernel_descriptors": True,
        "matched_kernels": 104,
    }
    assert isa_report["decode_trial"]["identical_resource_metrics"] is True
    assert isa_report["decode_trial"]["matched_specializations"] == 48
    assert Path(artifacts["object"]).read_bytes()[:4] == b"\x7fELF"
    assert '.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"' in Path(artifacts["device_assembly"]).read_text()


@pytest.mark.parametrize("changes, passes", [
    ({"vgpr": 64}, True), ({"vgpr": 65}, False), ({"vgpr_spills": 1}, False),
    ({"sgpr_spills": 1}, False), ({"scratch_bytes_per_lane": 4}, False), ({"dynamic_stack": True}, False),
])
def test_isa_gate_boundary(isa_rows, changes, passes):
    assert bench.isa_gate({**isa_rows[0], **changes}) is passes


def test_isa_parser_rejects_missing_duplicate_and_forged_metrics(isa_report):
    raw = isa_report["rows_compiler_remarks"]
    lines = raw.splitlines()
    with pytest.raises(ValueError, match="coverage"):
        bench.parse_rows_isa("\n".join(lines[:10]))
    with pytest.raises(ValueError, match="duplicate"):
        bench.parse_rows_isa(raw + raw)
    with pytest.raises(ValueError, match="vgpr"):
        bench.parse_rows_isa(re.sub(r"^remark:\s+VGPRs:.*\n", "", raw, count=1, flags=re.MULTILINE))
    forged = copy.deepcopy(isa_report)
    forged["rows"][0]["vgpr"] += 1
    with pytest.raises(ValueError, match="disagree"):
        bench.audit_rows(forged)


def test_receipt_embeds_compiled_metrics(isa_rows):
    receipt = json.loads(RECEIPT.read_text())
    assert receipt["live_mi210_ab_status"] == "DEFERRED_POST_AUTOPILOT"
    assert receipt["isa"]["rows"] == isa_rows
    assert receipt["isa"]["report_path"] == str(bench.ISA)
    assert receipt["isa"]["tiles"]["16"]["ctas_at_48_heads_s_v_64_one_sequence"] == 192
    assert receipt["isa"]["tiles"]["32"]["ctas_at_48_heads_s_v_64_one_sequence"] == 96
    assert all(re.fullmatch(r"[a-f0-9]{9}", sha) for sha in receipt["worktree_shas"].values())


@pytest.mark.parametrize("dtype, bytes_per_head", [("FP16", 256), ("BF16", 256), ("Q8_0", 136), ("Q4_0", 72)])
def test_kv_capacity(dtype, bytes_per_head):
    geometry = dict(layers=12, kv_heads=4, k_dim=128, v_dim=128, context_per_slot=131073,
                    slots=4, token_alignment=256)
    assert bench.kv_bytes(dtype, dtype, **geometry) == 12 * 4 * (131072 + 256) * 4 * 2 * bytes_per_head


def test_kv_mixed_types_and_bad_dimensions():
    geometry = dict(layers=2, kv_heads=3, k_dim=128, v_dim=64, context_per_slot=65, slots=2, token_alignment=32)
    assert bench.kv_bytes("Q8_0", "Q4_0", **geometry) == 2 * 3 * 96 * 2 * (136 + 36)
    for bad in ({"k_dim": 127}, {"slots": True}, {"token_alignment": 0}, {"context_per_slot": -1}):
        with pytest.raises(ValueError):
            bench.kv_bytes("Q8_0", "Q4_0", **(geometry | bad))


@pytest.mark.parametrize("dtype", bench.DTYPES)
def test_snapshot_roundtrip(dtype):
    expected = {"tag": "kv-v1/key", "dtype": dtype, "shape": [2, 128]}
    nbytes = 2 * bench.row_bytes(dtype, 128)
    snapshot = {**expected, "payload_hex": "a5" * nbytes}
    assert bench.verify_snapshot(expected, snapshot) == b"\xa5" * nbytes


@pytest.mark.parametrize("changes", [
    {"dtype": "BF16"}, {"dtype": "bogus"}, {"shape": [1, 256]}, {"shape": [True, 128]},
    {"tag": "kv-v1/value"}, {"payload_hex": "00"}, {"payload_hex": "0g"}, {"payload_hex": ""},
    {"additional": "annotation"},
])
def test_snapshot_mismatches_fail_closed(changes):
    expected = {"tag": "kv-v1/key", "dtype": "FP16", "shape": [2, 128]}
    with pytest.raises(ValueError):
        bench.verify_snapshot(expected, {**expected, "payload_hex": "a5" * 512, **changes})


@pytest.mark.parametrize("backend", ["hip", "cpu"])
def test_projection_layout_uses_independent_role_strides(backend):
    layout = bench.projection_layout(backend, 2560, 512, {"gate": "Q8_0", "up": "Q4_0", "down": "Q8_0"})
    gate, up, down = (layout["projections"][role] for role in ("gate", "up", "down"))
    assert layout["contract"] == "asymmetric"
    assert [r["row_bytes"] for r in (gate, up, down)] == [2720, 1440, 544]
    assert [r["offset_bytes"] for r in (gate, up, down)] == [0, 512 * 2720, 512 * (2720 + 1440)]
    assert layout["expert_bytes"] == down["offset_bytes"] + 2560 * 544
    assert layout["backend"] == backend


def test_raw_bit_parity_and_aa():
    source = {"output": "00000080", "state": "0100c07f"}
    assert bench.bit_exact(source, {"state": "0100C07F", "output": "00000080"})
    assert not bench.bit_exact(source, {**source, "output": "00000000"})
    assert not bench.bit_exact(source, {**source, "state": "0000c07f"})
    assert not bench.bit_exact({}, {})
    assert not bench.bit_exact(source, {"output": source["output"]})
    assert bench.baseline_stable([99.9, 100, 100.1, 100])
    assert not bench.baseline_stable([100, 100])
    assert not bench.baseline_stable([100, 103, 99])
    with pytest.raises(ValueError):
        bench.baseline_stable([100, float("nan"), 100])


def make_dispatch(widths):
    return [{
        "m": m,
        "serial_reference": {"output": "01020304"},
        "mmvq": {"observed_dispatch": "mmvq", "latency_us": [10, 11, 12],
                 "output": {"output": "01020304"}},
        "mmq": {"observed_dispatch": "mmq", "latency_us": [12, 12, 12] if m < 3 else [7, 8, 9],
                "output": {"output": "01020304"}},
    } for m in widths]


def test_dispatch_crossover_and_batch_invariant_guard():
    widths = list(range(1, 9))
    observations = make_dispatch(widths)
    result = bench.dispatch_sweep(observations, widths)
    assert result["mmq_min_m"] == 3 and result["policy_invariant"]
    observations[4]["mmq"]["output"]["output"] = "01020305"
    assert bench.dispatch_sweep(observations, widths)["mmq_min_m"] == 6
    observations[4]["mmvq"]["output"]["output"] = "01020305"
    assert not bench.dispatch_sweep(observations, widths)["policy_invariant"]
    observations[-1]["mmq"]["latency_us"] = [11, 11, 11]
    assert bench.dispatch_sweep(observations, widths)["mmq_min_m"] is None
    with pytest.raises(ValueError, match="coverage"):
        bench.dispatch_sweep(observations[:-1], widths)
    observations[1]["mmq"]["observed_dispatch"] = "mmvq"
    with pytest.raises(ValueError, match="witness"):
        bench.dispatch_sweep(observations, widths)


@pytest.fixture
def live_fixture(isa_rows):
    plan = bench.benchmark_plan()
    gdn = plan["gdn"]
    output = "0000c07f" * (64 * 48)
    state = "00000080" * (64 * 64 * 48)
    variants = {row["cpb"]: row for row in isa_rows if row["s_v"] == 64
                and row["mode"] == "linear" and row["state_dtype"] == "F32"}
    evidence = {
        "schema": plan["schema"], "device": copy.deepcopy(plan["device"]),
        "gdn": {"workload": copy.deepcopy(gdn["workload"]), "runs": [
            {"cpb": cpb, "observed_symbol": variants[cpb]["symbol"], "latency_us": 10 if cpb == 32 else 9,
             "tensors": {"output": output, "state": state}}
            for cpb in gdn["order_cpb"]
        ]},
        "dispatch": {"workload": copy.deepcopy(plan["dispatch"]), "rows": make_dispatch(plan["dispatch"]["widths"])},
        "kv": [], "snapshots": [], "projections": [],
    }
    for case in plan["kv"]:
        base = 9000
        allocated = case["estimated_kv_bytes"] + 256
        evidence["kv"].append({
            "case": copy.deepcopy(case), "observed_k_dtype": case["dtype"], "observed_v_dtype": case["dtype"],
            "filled_context_per_slot": case["geometry"]["context_per_slot"], "active_slots": case["geometry"]["slots"],
            "device_vram_before_bytes": base, "device_vram_filled_bytes": base + allocated,
            "device_vram_peak_bytes": base + allocated + 256, "engine_kv_allocated_bytes": allocated,
        })
    for snapshot in plan["snapshots"]:
        nbytes = 2 * bench.row_bytes(snapshot["dtype"], 128)
        record = {**copy.deepcopy(snapshot), "payload_hex": "a5" * nbytes}
        evidence["snapshots"].append({"saved": record, "reloaded": copy.deepcopy(record)})
    for projection in plan["projections"]:
        evidence["projections"].append(
            {"observed_layout": copy.deepcopy(projection),
             "observed_dispatch": {role: "fixture_kernel" for role in ("gate", "up", "down")},
             "reference": {"output": "ff00"}, "actual": {"output": "ff00"}}
        )
    return plan, evidence


def test_live_matrix_and_promote(live_fixture, isa_rows):
    plan, evidence = live_fixture
    expected = set(itertools.product(bench.DTYPES, (32768, 131072), (1, 4)))
    assert {(c["dtype"], c["geometry"]["context_per_slot"], c["geometry"]["slots"]) for c in plan["kv"]} == expected
    assert {(c["backend"], c["contract"]) for c in plan["projections"]} == set(
        itertools.product(("cpu", "hip"), ("asymmetric", "symmetric"))
    )
    result = bench.evaluate_live(plan, evidence, isa_rows)
    assert result["decision"] == "PROMOTE" and all(result["checks"].values())
    assert result["gdn_speedup"] == pytest.approx(1 / 9)
    assert result["kv_telemetry"][0]["device_vram_delta_bytes"] == evidence["kv"][0]["engine_kv_allocated_bytes"]


@pytest.mark.parametrize("path, value, check", [
    (("gdn", "runs", 5, "tensors", "state"), "01000080", "zero_bit_parity"),
    (("gdn", "runs", 1, "latency_us"), 10.4, "aa_stable"),
    (("gdn", "runs", 15, "latency_us"), 15, "aa_stable"),
    (("gdn", "runs", 5, "observed_symbol"), "fallback", "gdn_route"),
    (("dispatch", "rows", 7, "mmq", "latency_us"), [12, 12, 12], "dispatch_crossover"),
    (("snapshots", 0, "reloaded", "dtype"), "BF16", None),
    (("snapshots", 0, "reloaded", "payload_hex"), "b5" * 512, None),
    (("kv", 0, "observed_v_dtype"), "Q4_0", None),
    (("kv", 0, "device_vram_peak_bytes"), 10, None),
    (("kv", 0, "active_slots"), 0, None),
    (("projections", 0, "observed_layout", "expert_bytes"), 16, None),
    (("projections", 0, "observed_dispatch"), {"gate": "fused"}, None),
    (("device", "compute_units"), 110, None),
])
def test_live_drop_when_evidence_is_incorrect(live_fixture, isa_rows, path, value, check):
    plan, evidence = live_fixture
    target = evidence
    for part in path[:-1]:
        target = target[part]
    if path == ("gdn", "runs", 5, "tensors", "state"):
        value += target["state"][len(value):]
    target[path[-1]] = value
    result = bench.evaluate_live(plan, evidence, isa_rows)
    assert result["decision"] == "DROP"
    if check:
        assert not result["checks"][check]
    else:
        assert result["error"]


def test_live_drops_failed_isa_low_speed_and_missing_cases(live_fixture, isa_rows):
    plan, evidence = live_fixture
    failed_isa = [{**row, "vgpr": 65} if row["symbol"] == evidence["gdn"]["runs"][5]["observed_symbol"]
                  else row for row in isa_rows]
    assert not bench.evaluate_live(plan, evidence, failed_isa)["checks"]["isa"]
    for run in evidence["gdn"]["runs"]:
        run["latency_us"] = 10
    assert not bench.evaluate_live(plan, evidence, isa_rows)["checks"]["gdn_speedup"]
    evidence["snapshots"].pop()
    assert bench.evaluate_live(plan, evidence, isa_rows)["decision"] == "DROP"


def test_live_rejects_truncated_gdn_payload_even_if_all_arms_match(live_fixture, isa_rows):
    plan, evidence = live_fixture
    for run in evidence["gdn"]["runs"]:
        run["tensors"]["state"] = "00000080"
    assert not bench.evaluate_live(plan, evidence, isa_rows)["checks"]["zero_bit_parity"]


def test_locked_live_command_without_running_it(monkeypatch, live_fixture):
    plan, evidence = live_fixture

    def fake_run(command, **kwargs):
        assert command == [str(bench.REGION_LOCK), "run", "--slot", "mi210-run", "--pin",
                           "--gpu-quiet", "exclusive", "--", "timeout", "--kill-after=30s", "4h",
                           "/adapter", "--profile"]
        assert kwargs["env"]["HIP_VISIBLE_DEVICES"] == "0"
        assert json.loads(kwargs["input"]) == plan
        assert kwargs["check"]
        return type("Completed", (), {"stdout": json.dumps(evidence)})()

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    assert bench.live_evidence(["/adapter", "--profile"], plan) == evidence


def test_cli_offline_never_calls_live_runner(monkeypatch, capsys, tmp_path, live_fixture):
    plan, evidence = live_fixture

    def unexpected(*args):
        pytest.fail("offline invocation attempted a live run")

    monkeypatch.setattr(bench, "live_evidence", unexpected)
    monkeypatch.setattr(sys, "argv", ["bench", "--plan"])
    assert bench.main() == 0
    assert json.loads(capsys.readouterr().out) == plan
    monkeypatch.setattr(sys, "argv", ["bench"])
    assert bench.main() == 0
    assert json.loads(capsys.readouterr().out)["all_specializations_pass"] == {"16": False, "32": False}
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(evidence))
    monkeypatch.setattr(sys, "argv", ["bench", "--evidence", str(path)])
    assert bench.main() == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "PROMOTE"


@pytest.mark.parametrize("value", ['{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}'])
def test_json_rejects_ambiguous_evidence(value):
    with pytest.raises(ValueError):
        bench.parse_json(value)
