"""CPU-only P7 codec, dry-run planning, capture validation and gate tests."""

import json
import math
import struct
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "scripts" / "benchmark"
sys.path.insert(0, str(BENCH))

import quant_shelf_int8_onecomp_qep as p7  # noqa: E402


@pytest.fixture(scope="module")
def unpack():
    return p7.verify_unpack()


def test_exhaustive_state_and_packed_tile_parity(unpack):
    assert unpack["verdict"] == "BIT_EXACT"
    assert unpack["exhaustive_unsigned_states"] == 2**16
    assert unpack["state_fixtures"] == 65542
    assert unpack["fuzz_tiles"] >= 4096
    assert unpack["tile_fixtures"] == unpack["fuzz_tiles"] + unpack["edge_tiles"]
    assert {int(rate) for rate in unpack["tiles_by_rate_x2"]} == set(p7.RATES)
    assert unpack["observed_grid_range"] == [-128, 123]


def test_wrapped_window_and_nk_permutation():
    # Last stream bit feeds positions t=0,1,2 via wrap and t=255 directly.
    packed = bytes(124) + struct.pack("<I", 1)
    expected = [-128] * 256
    expected[:3] = [-17, -9, -20]
    expected[-1] = -9
    assert p7.decode_tile(packed, 8) == expected
    with pytest.raises(ValueError, match="tile size"):
        p7.decode_tile(packed[:-1], 8)
    with pytest.raises(ValueError, match="rate_x2"):
        p7.decode_tile(bytes(48), 3)


def test_published_geometry_and_mfma_verdict():
    audit = p7.shelf_audit()
    draft = audit["drafter"]
    target = audit["target"]
    assert draft["projection"]["shape"] == [draft["hidden"], len(draft["target_layer_ids"]) * draft["hidden"]]
    assert draft["hidden"] == target["shape"]["hidden"]
    assert draft["selector"]["shape"][0] == draft["vocab"] == target["shape"]["vocab"]
    assert all(0 <= layer < target["layers"] and layer % 4 == 3 for layer in draft["target_layer_ids"])
    mfma = p7.mfma_verdict()
    assert mfma["verdict"] == "FEASIBLE_WITH_REPACK"
    assert not mfma["gpu_executed"] and not mfma["hip_kernel_written"]
    assert mfma["wave_size"] == 64
    for instruction in mfma["instructions"]:
        m, n, k = instruction["mnk"]
        slots = {n_index + n * (k_index // 4) for n_index in range(n) for k_index in range(k)}
        assert slots == set(range(64))
        assert instruction["accumulators_per_lane"] * 64 == m * n
        assert instruction["steps_per_h128"] * k == 128
        assert instruction["two_stage_lds_operand_bytes_at_k128"] < mfma["bounds"]["lds_limit_bytes"]


def test_dry_plan_checks_local_assets_and_shares_imatrix(tmp_path):
    model = tmp_path / p7.MODEL
    model.mkdir()
    header = json.dumps({"w": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode()
    shard = model / "model.safetensors"
    payload = struct.pack("<Q", len(header)) + header + b"\0\0"
    shard.write_bytes(payload)
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": shard.name}}))
    (model / "config.json").write_text('{"model_type":"qwen3","vocab_size":151936}')
    for filename in ("tokenizer.json", "tokenizer_config.json"):
        (model / filename).write_text("{}")
    q8 = tmp_path / f"{p7.MODEL}-GGUF" / f"{p7.MODEL}-Q8_0.gguf"
    q8.parent.mkdir()
    gguf_header = struct.pack("<4sIQQ", b"GGUF", 3, 2, 4)
    q8.write_bytes(gguf_header)
    calibration = tmp_path / "training-calibration.txt"
    calibration.write_text("Valid local calibration text.\n")
    matrix = tmp_path / "imatrix.gguf"
    matrix.write_bytes(
        gguf_header + struct.pack("<Q", 12) + b"general.type" + struct.pack("<IQ", 8, 7)
        + b"imatrix" + b"imatrix.chunk_count",
    )
    work = tmp_path / "work"
    plan = p7.onecomp_plan(tmp_path, work, calibration, matrix)
    readiness = plan["readiness"]
    assert readiness["checkpoint"]["ready"]
    assert readiness["q8_reference"]["gguf_header_present"]
    assert readiness["calibration"]["ready"] and readiness["imatrix"]["ready"]
    assert readiness["calibration"]["sha256"] != readiness["imatrix"]["sha256"]
    assert plan["status"] == plan["evaluation"]["status"] == p7.DEFERRED
    assert plan["launched"] == [] and not work.exists()
    commands = plan["commands"]
    assert "GPTQ(wbits=4, groupsize=128), qep=True" in commands["qep_gptq_dequantize"][2]
    assert "device='cpu'" in commands["qep_gptq_dequantize"][2]
    assert "generate_shared_imatrix" not in commands
    assert not p7.onecomp_plan(tmp_path, work, calibration, q8)["readiness"]["imatrix"]["ready"]
    for arm in ("baseline", "qep"):
        assert commands[f"{arm}_q4_k_m"][1:3] == ["--imatrix", str(matrix)]
        assert commands[f"{arm}_q4_k_m"][-2:] == ["Q4_K_M", "48"]
    shard.write_bytes(payload[:-1])
    missing = p7.onecomp_plan(tmp_path, work)
    assert not missing["readiness"]["checkpoint"]["ready"]
    assert not missing["readiness"]["calibration"]["ready"]
    assert not missing["readiness"]["imatrix"]["ready"]
    build_matrix = missing["commands"]["generate_shared_imatrix"]
    assert build_matrix[-4:] == ["-ngl", "0", "-t", "48"]
    assert build_matrix[build_matrix.index("-o") + 1] == missing["commands"]["qep_q4_k_m"][2]


TOKENIZER = "1" * 64


def capture(baseline=(1.0, -1.0), qep=(0.5, -0.5)):
    return {
        "cluster": "doc", "context": "context", "position": 0, "token_id": 1,
        **{arm: {"tokenizer_sha256": TOKENIZER, "prefix_sha256": "2" * 64, "logits": values}
           for arm, values in zip(p7.ARMS, ((0.0, 0.0), baseline, qep), strict=True)},
    }


def test_full_vocab_kld_direction_and_paired_bootstrap():
    rows = [dict(capture(), context=f"context-{i}", cluster=f"doc-{i}") for i in range(20)]
    score = p7.score_kld(rows, 2, TOKENIZER)
    assert score["mean"]["baseline"] == pytest.approx(math.log(math.cosh(1)))
    assert score["mean"]["qep"] == pytest.approx(math.log(math.cosh(0.5)))
    ci = score["paired_source_cluster_ratio_bootstrap"]
    assert ci["95pct"] == pytest.approx([score["qep_to_baseline_ratio"]] * 2)
    assert ci["meets_minimum_clusters"] and ci["undefined_draws"] == 0


@pytest.mark.parametrize(("field", "value", "message"), [
    ("logits", [1.0], "full-vocabulary"),
    ("logits", [float("inf"), 0.0], "finite"),
    ("prefix_sha256", "0" * 64, "prefix mismatch"),
    ("tokenizer_sha256", "0" * 64, "tokenizer"),
])
def test_bad_captures_fail_closed(field, value, message):
    row = capture()
    row["qep"][field] = value
    with pytest.raises(ValueError, match=message):
        p7.score_kld([row], 2, TOKENIZER)


def test_empty_and_duplicate_coverage_rejected():
    with pytest.raises(ValueError, match="at least one"):
        p7.score_kld([], 2, TOKENIZER)
    with pytest.raises(ValueError, match="duplicate"):
        p7.score_kld([capture(), capture()], 2, TOKENIZER)
    with pytest.raises(ValueError, match="multiple source clusters"):
        p7.score_kld([capture(), dict(capture(), position=1, cluster="other")], 2, TOKENIZER)


def test_synthetic_go_kld_and_loop_regressions():
    cases = p7.synthetic_scores()["cases"]
    assert cases["pass"]["verdict"] == "GO"
    assert cases["kld_regression"]["kld"]["qep_to_baseline_ratio"] > p7.KLD_RATIO_MAX
    assert cases["kld_regression"]["verdict"] == "NO_GO"
    assert cases["loop_regression"]["loopchk"]["qep"]["flags"]["loop_gt_2x_ref"]
    assert cases["loop_regression"]["verdict"] == "NO_GO"


def test_zero_baseline_or_reference_futility_is_inconclusive():
    reference, bad = p7.loopchk.make_quant_loopchk_dry_fixture()
    cap = p7.loopchk.DEFAULT_MAX_TOKENS
    clean = dict.fromkeys(p7.ARMS, reference)
    assert p7.score_gate([capture(baseline=(0, 0))], 2, TOKENIZER, clean, cap)["verdict"] == "INCONCLUSIVE"
    futile = {**clean, "reference": bad}
    result = p7.score_gate([capture()], 2, TOKENIZER, futile, cap)
    assert result["loopchk"]["qep"]["verdict"] == "REDECLARE_CAP"
    assert result["verdict"] == "INCONCLUSIVE"
    with pytest.raises(ValueError, match="matched cap"):
        p7.score_gate([capture()], 2, TOKENIZER, clean, cap + 1)


def test_score_cli_reads_capture_and_returns_no_go(tmp_path, monkeypatch):
    logits = tmp_path / "logits.jsonl"
    logits.write_text("\n".join(map(json.dumps, [
        {"vocab_size": 2, "tokenizer_sha256": TOKENIZER}, capture(qep=(1.1, -1.1)),
    ])))
    ref, _ = p7.loopchk.make_quant_loopchk_dry_fixture()
    generations = tmp_path / "generations.json"
    generations.write_text(json.dumps(ref))
    out = tmp_path / "gate.json"
    monkeypatch.setattr(sys, "argv", [
        "p7", "score", str(logits), *([str(generations)] * 3),
        "--max-tokens", str(p7.loopchk.DEFAULT_MAX_TOKENS), "--out", str(out),
    ])
    assert p7.main() == 2
    assert json.loads(out.read_text())["verdict"] == "NO_GO"
