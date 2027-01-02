import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
sys.path.insert(0, str(SCRIPTS))
import colab_frost4_v032_fp32_recalib as recalib


def test_fp32_k64_ties_zero_outlier_and_tail():
    hidden = torch.zeros((2, 129), dtype=torch.bfloat16)
    hidden[0, :5] = torch.tensor([127, 0.5, 1.5, 2.5, -1.5])
    hidden[0, 64:67] = torch.tensor([254, 1.0, 3.0])
    hidden[0, -1] = -3
    codes, scale = recalib.down_q8(hidden)
    assert scale.dtype == torch.float32 and scale.shape == (2, 3, 1)
    assert codes.dtype == torch.int8 and codes.shape == (2, 3, 64)
    assert scale[0, :2, 0].tolist() == [1, 2]
    assert codes[0, 0, :5].tolist() == [127, 0, 2, 2, -2]
    assert codes[0, 1, :3].tolist() == [127, 0, 2]
    assert codes[0, 2, 0].item() == -127
    assert scale[0, 2, 0].item() == torch.tensor(3 / 127, dtype=torch.float32).item()
    assert not codes[0, 2, 1:].any()
    assert not scale[1].any() and not codes[1].any()


@pytest.mark.parametrize(("kld", "matched", "rss", "passed", "expected"), [
    (0.029959999, 0.02996013720663762, True, True, "GO"),
    (0.02996, 0.0301, True, True, "HOLD"),
    (0.029960001, 0.0301, True, True, "DROP"),
    (0.0299, 0.0299, True, True, "HOLD"),
    (0.0299, 0.0298, True, True, "HOLD"),
    (0.0299, 0.03, False, True, "HOLD"),
    (0.0299, 0.03, True, False, "HOLD"),
    (float("nan"), 0.03, True, True, "HOLD"),
])
def test_promotion_gate(kld, matched, rss, passed, expected):
    assert recalib.promotion_verdict(kld, matched, rss, {"passed": passed}) == expected


def test_only_down_recalibrated(tmp_path, monkeypatch):
    legacy = []
    candidate = []
    original_legacy = recalib.pilot.quantize_projection
    original_candidate = recalib.pack_down

    def track_legacy(weight, output, profile, projection, stats, guard):
        legacy.append((profile, projection))
        return original_legacy(weight, output, profile, projection, stats, guard)

    def track_candidate(weight, *args):
        candidate.append(weight.data_ptr())
        return original_candidate(weight, *args)

    monkeypatch.setattr(recalib.pilot, "quantize_projection", track_legacy)
    monkeypatch.setattr(recalib, "pack_down", track_candidate)
    torch.set_num_threads(2)
    with torch.inference_mode():
        model = recalib.dry_model()
        experts = model.layers[0]
        weights = recalib.pilot.expert_weights(experts)
        captures = tmp_path / "captures"
        checkpoint = tmp_path / "checkpoint"
        captures.mkdir()
        checkpoint.mkdir()
        recalib.pilot.capture_layers(
            model, [experts], [0], [(0, 1, 2, 3, 4, 5)], captures, "cpu", lambda: None, 6,
        )
        record = recalib.fit_layer(experts, captures, 0, checkpoint, lambda: None)
        assert legacy == [("frost4", "gate"), ("frost4", "up"), ("frost4", "down")]
        assert candidate == [weights["down"].data_ptr()]
        shared_gate_up = experts.gate_up_proj.clone()
        recalib.load_decoder(experts, checkpoint / record["down_proj"]["file"], record["down_proj"], lambda: None)
        assert torch.equal(experts.gate_up_proj, shared_gate_up)
        assert experts.down_proj.dtype == torch.int8


def test_dry_bundle_and_bit_exact_resume(tmp_path):
    output = tmp_path / "out"
    archive = tmp_path / "compact.tar.gz"
    checkpoints = tmp_path / "checkpoints"
    command = [
        sys.executable, str(SCRIPTS / "colab_frost4_v032_fp32_recalib.py"), "--mode", "dry",
        "--out-dir", str(output), "--out-tar", str(archive), "--checkpoint-dir", str(checkpoints),
    ]
    env = {**os.environ, "HIP_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": ""}
    completed = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
    receipt = json.loads((output / "receipt.json").read_text())
    assert json.loads(completed.stdout) == receipt
    assert receipt["peak_rss_lt_16_gib"] is True
    assert 0 < receipt["peak_rss_bytes"] < 16 * 1024**3
    assert receipt["peak_rss_bytes"] == receipt["peak_rss_mib"] * 1024**2
    smoke = receipt["resume_smoke"]
    assert smoke["passed"] is True and smoke["exact_checksum_parity"] is True
    assert (smoke["layers"], smoke["interrupted_after"]) == (20, 10)
    assert len(smoke["stats_sha256"]) == 20
    assert 0 < smoke["peak_rss_mib"] <= receipt["peak_rss_mib"]
    assert receipt["heldout_logit_kld_delta_vs_matched"] == (
        receipt["heldout_logit_kld"] - receipt["matched_baseline_heldout_logit_kld"]
    )
    books = json.loads((output / recalib.CODEBOOKS).read_text())
    assert (books["projection"], books["activation_dtype"], books["activation_block_k"]) == ("down_proj", "float32", 64)
    assert [row["layer"] for row in books["layers"]] == list(range(20))
    assert receipt["gguf_exported_layers"] == []

    def verify_bundle(expected_members):
        with tarfile.open(archive, "r:gz") as bundle:
            assert set(bundle.getnames()) == expected_members
            sums = bundle.extractfile("SHA256SUMS").read()
            assert sums == (output / "SHA256SUMS").read_bytes()
            for line in sums.decode().splitlines():
                sha, filename = line.split()
                payload = bundle.extractfile(filename).read()
                assert payload == (output / filename).read_bytes()
                assert hashlib.sha256(payload).hexdigest() == sha

    verify_bundle({recalib.CODEBOOKS, "receipt.json", "SHA256SUMS"})
    assert archive.stat().st_size < 100_000
    markers = sorted(checkpoints.glob("layer-*/complete.json"))
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in markers}
    has_gguf = importlib.util.find_spec("gguf") is not None
    gguf_flag = "1" if has_gguf else "0"
    subprocess.run([*command, "--export-gguf-layers", gguf_flag], env=env, check=True, capture_output=True)
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in markers} == before
    resumed = json.loads((output / "receipt.json").read_text())
    assert resumed["resume_smoke"]["stats_sha256"] == smoke["stats_sha256"]
    assert resumed["heldout_logit_kld"] == receipt["heldout_logit_kld"]
    assert resumed["matched_baseline_heldout_logit_kld"] == receipt["matched_baseline_heldout_logit_kld"]
    expected = {recalib.CODEBOOKS, "receipt.json", "SHA256SUMS", recalib.GGUF} if has_gguf else {
        recalib.CODEBOOKS, "receipt.json", "SHA256SUMS"
    }
    verify_bundle(expected)
