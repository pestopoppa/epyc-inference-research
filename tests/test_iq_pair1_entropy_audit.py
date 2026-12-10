"""Pure CPU checks; real model/AVX-512 work belongs to the explicit audit CLI."""
import importlib.util
import struct
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "iq_audit", Path(__file__).parents[1] / "scripts/benchmark/iq_pair1_trellis_entropy_audit.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def provenance(**changes):
    row = dict(base_weights="stock", base_revision="stock@revision",
               artifact_sha256="a" * 64, precision_scope="isolated_codec",
               precision_manifest="non-codec:F16;KV:Q8", drafting="exact",
               draft_policy="rejection_sampling", throughput_denominator="single_user",
               concurrent_users=1)
    row.update(changes)
    return row


def test_entropy_known_distributions():
    assert audit.entropy([7] * 100) == 0
    assert audit.entropy(np.arange(256)) == 8
    assert audit.entropy([0, 0, 1, 1]) == 1
    with pytest.raises(ValueError):
        audit.entropy([])


@pytest.mark.parametrize("qtype,nominal,metadata", [(8, 8.5, .5), (12, 4.5, .5), (23, 4.25, .25)])
def test_code_headroom_keeps_metadata(qtype, nominal, metadata):
    _, _, size, offset = audit.FORMATS[qtype]
    blocks = np.zeros((256, size), dtype=np.uint8)
    if qtype == 8:
        blocks[:, offset:] = np.arange(256, dtype=np.uint8)[:, None]
    else:
        blocks[:, offset:] = np.arange(256, dtype=np.uint8)[:, None]
    row = audit.code_stats(blocks.tobytes(), qtype)
    assert row["nominal_bpw"] == nominal
    assert row["raw_metadata_bpw"] == metadata
    assert row["slack_bpw"] == pytest.approx(0, abs=1e-12)
    assert row["gate"] == "DROP"
    row = audit.code_stats(bytes(256*size), qtype)
    assert row["slack_bpw"] == nominal - metadata
    assert row["gate"] == "GO"


def test_bf16_exponent_not_reconstructed_weights():
    # BF16 1.0, entropy exponent zero; raw sign+mantissa still costs 8 bpw.
    row = audit.code_stats(struct.pack("<H", 0x3f80) * 32, 30)
    assert row["nominal_bpw"] == 16
    assert row["H_bpw"] == 8
    assert row["slack_bpw"] == 8


def test_provenance_valid_matched_isolated_codec():
    assert audit.validate_provenance(provenance(), provenance(artifact_sha256="b"*64))


@pytest.mark.parametrize("field", list(audit.PROVENANCE_SCHEMA) + ["base_revision", "artifact_sha256", "precision_manifest", "draft_policy", "concurrent_users"])
def test_provenance_missing_axes_rejected(field):
    row = provenance()
    del row[field]
    with pytest.raises(ValueError):
        audit.validate_provenance(row)


@pytest.mark.parametrize("changes", [
    {"base_weights": "edited"}, {"base_revision": "edited@revision"},
    {"precision_scope": "whole_pack"}, {"drafting": "mode_biased"},
    {"draft_policy": "force_accept_top1"},
    {"throughput_denominator": "aggregate", "concurrent_users": 4},
    {"precision_manifest": "non-codec:FP8;KV:Q4"},
])
def test_provenance_confounders_refused(changes):
    with pytest.raises(ValueError):
        audit.validate_provenance(provenance(**changes), provenance())


def test_whole_pack_and_mode_biased_allowed_but_labeled():
    assert audit.validate_provenance(provenance(precision_scope="whole_pack", drafting="mode_biased",
                                               throughput_denominator="aggregate", concurrent_users=4))
    with pytest.raises(ValueError):
        audit.validate_provenance(provenance(concurrent_users=4))
    with pytest.raises(ValueError):
        audit.validate_provenance(provenance(artifact_sha256="x"*64))


def test_gguf_streaming_table_alignment_and_metadata(tmp_path):
    def string(s):
        raw = s.encode()
        return struct.pack("<Q", len(raw)) + raw
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 2)
    header += string("general.alignment") + struct.pack("<II", 4, 64)
    header += string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2)
    header += string("hello") + string("world")
    header += string("blk.0.attn_q.weight") + struct.pack("<IQQIQ", 2, 32, 32, 8, 0)
    base = (len(header) + 63) // 64 * 64
    path = tmp_path / "sample.gguf"
    path.write_bytes(header + bytes(base-len(header)) + bytes(34*32))
    tensor, = audit.gguf_tensors(path)
    assert tensor["offset"] == base
    assert tensor["shape"] == [32, 32]
    assert tensor["qtype"] == 8
    assert audit.tensor_class(tensor["name"]) == "attn_q"


def test_real_receipt_when_present():
    import json
    path = Path(__file__).parents[1] / "data/dec10-non-inference/IQ-PAIR1-TRELLIS-AND-ENTROPY-AUDIT-1.json"
    if not path.exists():
        pytest.skip("explicit real-data audit has not run")
    receipt = json.loads(path.read_text())
    assert receipt["status"] == "complete"
    assert receipt["entropy"]["elapsed_seconds"] <= 20
    assert {"Q8_0", "Q4_K", "IQ4_XS"} <= set(receipt["entropy"]["by_quant"])
    assert receipt["pair1"]["parity_pairs"] == 1376256
    assert len(receipt["pair1"]["parity"]) == 21
    assert all(r["codeword_pairs"] == 65536 and r["mismatches"] == 0 for r in receipt["pair1"]["parity"])
    assert len(receipt["pair1"]["row_fixture_parity"]) == 21
    cells = receipt["pair1"]["microbench"]
    assert {(c["n"], c["M"]) for c in cells} == {(n, m) for n in range(24, 65, 2) for m in (1, 2, 4, 8)}
    for cell in cells:
        assert len(cell["us_samples"]) == 5
        assert cell["effective_payload_GB_s"] == pytest.approx(cell["matrix_payload_bytes"]/cell["us_per_call"]/1000)


def test_q6_mixed_output_codes_and_retained_scales():
    blocks = np.zeros((1, 210), dtype=np.uint8)
    blocks[:, :128] = 0x11
    blocks[:, 128:192] = 0xaa
    row = audit.code_stats(blocks.tobytes(), 14)
    assert row["H_symbol_bits"] == 0
    assert row["nominal_bpw"] == 6.5625
    assert row["raw_metadata_bpw"] == .5625
    assert row["slack_bpw"] == 6


def test_signed_zero_and_pre_round_differences_are_not_hidden():
    import json
    path = Path(__file__).parents[1] / "data/dec10-non-inference/IQ-PAIR1-TRELLIS-AND-ENTROPY-AUDIT-1.json"
    if not path.exists():
        pytest.skip("explicit real-data audit has not run")
    pair = json.loads(path.read_text())["pair1"]
    assert pair["fp16_numerical_parity"].startswith("PASS")
    assert pair["fp16_bitwise_parity"].startswith("FAIL")
    assert pair["raw_kernel_fp16_weight_parity"].startswith("FAIL")
    assert sum(r["signed_zero_bit_differences"] for r in pair["parity"]) == 63
    assert sum(r["unrounded_component_differences"] for r in pair["parity"]) == 601886
