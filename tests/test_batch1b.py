import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_batch1b_kld as runner

SUMMARY = """Mean PPL(Q)                   :   8.200000 ±   0.100000
Mean PPL(base)                :   8.000000 ±   0.100000
Mean    KLD:   0.043000 ±   0.002000
Maximum KLD:   2.101000
99.9%   KLD:   1.200000
99.0%   KLD:   0.601000
Same top p: 91.125 ± 0.315 %
"""


def test_parse_pinned_perplexity_output():
    assert runner.parse_kld(SUMMARY) == {
        "mean_kld": .043, "se_kld": .002, "p99_kld": .601, "max_kld": 2.101,
        "mean_ppl": 8.2, "se_ppl": .1, "same_top_token_pct": 91.125,
        "same_top_token_se_pct": .315,
    }


@pytest.mark.parametrize("output", [
    SUMMARY.replace("99.0%", "98.0%"),
    SUMMARY.replace("0.043000", "nan"),
    SUMMARY + SUMMARY,
])
def test_parser_fails_closed(output):
    with pytest.raises(ValueError):
        runner.parse_kld(output)


def test_chunk_means_are_uncumulated():
    table = "\n".join(f"{i:4}    8.0 ± 0.1    0.0 ± 0.1    {i / 1000:.5f} ± 0.002"
                      "    0.0 ± 0.1 %    91.0 ± 0.2 %" for i in range(1, 33))
    assert runner.chunk_kld(table) == pytest.approx([(2 * i - 1) / 1000 for i in range(1, 33)])
    with pytest.raises(ValueError):
        runner.chunk_kld(table.split("\n", 1)[1])


@pytest.fixture
def runs():
    return {
        label: {"mean_kld": kld, "same_top_token_pct": top, "chunk_kld": [kld] * 32}
        for label, kld, top in (("A1", .04, 90), ("B1", .05, 93), ("A2", .042, 91), ("B2", .052, 94))
    }


def test_alternating_floor_and_pair_deltas(runs):
    stats = runner.alternating_stats(runs)
    assert stats["floor"] == pytest.approx({"kld": .002, "top1": .01})
    assert stats["delta"] == pytest.approx({"kld": .01, "top1": -.03})
    lo, hi = stats["kld_delta_ci95"]
    assert lo < .01 < hi
    with pytest.raises(ValueError):
        runner.alternating_stats(dict(reversed(list(runs.items()))))


def test_disk_guard_evicts_only_below_threshold(monkeypatch, tmp_path):
    ad = tmp_path / "ad.gguf"
    ad.touch()
    monkeypatch.setattr(runner.shutil, "disk_usage",
                        lambda _: SimpleNamespace(free=(35 if ad.exists() else 70) * runner.GB))
    runner.guard_disk(tmp_path, 22 * runner.GB)
    assert ad.exists()
    runner.guard_disk(tmp_path, 22 * runner.GB, ad, evict_below=40 * runner.GB)
    assert not ad.exists()
    with pytest.raises(OSError, match="need"):
        runner.guard_disk(tmp_path, 71 * runner.GB, ad)


def test_reference_binary_exact_size_shape_and_tokens(tmp_path):
    path = tmp_path / "ref.logits"
    tokens = list(range(runner.N_TOKENS))
    with path.open("wb") as stream:
        stream.write(struct.pack("<8sIii", b"_logits_", 512, 248320, 32))
        stream.write(runner.TOKEN_STRUCT.pack(*tokens))
        stream.truncate(runner.LOGITS_BYTES)
    runner.verify_logits(path, tokens)
    tokens[9] += 1
    with pytest.raises(ValueError, match="tokens differ"):
        runner.verify_logits(path, tokens)
    tokens[9] -= 1
    with path.open("r+b") as stream:
        stream.truncate(runner.LOGITS_BYTES - 1)
    with pytest.raises(ValueError, match="bytes"):
        runner.verify_logits(path, tokens)


def test_ple_harness_gate_and_command():
    assert runner.kld_gate(1e-6, 0, 8160)["verdict"] == "PASS"
    assert runner.kld_gate(5e-6, 2e-6, 8160)["verdict"] == "FAIL"
    assert runner.kld_gate(0, None, 8160)["verdict"] == "FAIL_CLOSED"
    baseline = runner.arm_command("ppl", "base", "ref", "A1")
    assert baseline[3:] == ["--kl-divergence", "--kl-divergence-base", "ref", "-c", "512",
                            "--chunks", "32", "-b", "512", "-ub", "512",
                            "-fa", "on", "-ctk", "f16", "-ctv", "f16", "-ngl", "99"]
    override = ["-ot", "per_layer_token_embd=CPU"]
    assert runner.arm_command("ppl", "base", "ref", "PLE-B") == baseline + override
    assert runner.arm_command("ppl", "base", "ref", "PLE-C", "q8") == baseline + ["--ple", "q8", *override]


def test_ad_live_harness_integration(runs):
    sha = "a" * 64
    harness_path = (Path(__file__).resolve().parent.parent / "quant_atomicchat_ad_v2" /
                    "atomicchat_ad_v2_kld_harness.py")
    if not harness_path.exists():
        pytest.skip("local audited AD harness is unavailable")
    evidence = {"harness": str(harness_path),
                "extra_aa_pair": [{"model": label, "prompt_sha256": sha, "kld": .04,
                                   "top1": .90, "mtp_logits": 0} for label in ("A", "A2")],
                "mtp_logits": dict.fromkeys(runs, 0),
                "limits": {"kld": 0, "top1": 0, "mtp_logits": 0},
                "core_hbm_bytes": {"baseline": 20, "candidate": 25}}
    ref = {"logits_sha256": sha, "output_weight_dtype": "BF16", "quantized_tensor_count": 0}
    corpus = {"sha256": sha, "id": "held-out", "held_out": True}
    baseline = {"sha256": {runner.BASE_FILES[0]: sha}, "total_bytes": 32}
    candidate = {"sha256": {runner.AD_FILE: sha}, "total_bytes": 37}
    stats = runner.alternating_stats(runs)
    assert runner.ad_decision(runs, stats, None, ref, corpus, baseline, candidate)["verdict"] == "FAIL_CLOSED"
    result = runner.ad_decision(runs, stats, evidence, ref, corpus, baseline, candidate)
    assert result["verdict"] == "DROP"
    assert result["delta"]["kld"] == pytest.approx(.01)
    assert result["bytes"]["core_hbm_delta"] == 5


def test_corpus_manifest():
    stage = Path(__file__).resolve().parent
    data = (stage / "heldout_kld_corpus.txt").read_bytes()
    meta = json.loads((stage / "heldout_kld_corpus.meta.json").read_text())
    assert len(data) == meta["bytes"]
    assert hashlib.sha256(data).hexdigest() == meta["sha256"]
    assert meta["held_out"] is True
    assert meta["tokenization"]["count"] >= 20_000
    assert meta["excluded_corpus"]["overlapping_normalized_12_word_ngrams"] == 0
