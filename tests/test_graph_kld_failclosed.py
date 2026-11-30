"""P6: fail-closed hardening tests for graph_kld in autokernel/loop/gates.py."""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import pytest

_KERNEL_RND = Path(__file__).resolve().parents[1] / "scripts" / "kernel_rnd"
if str(_KERNEL_RND) not in sys.path:
    sys.path.insert(0, str(_KERNEL_RND))

from autokernel.loop import gates  # noqa: E402


VALID_OUTPUT = """\
kl_divergence: calculated n_seq=2 exceeds context's n_seq_max=1, capping at 1
kl_divergence: computing over 16 chunks, n_ctx=4096, batch_size=4096, n_seq=1
kl_divergence: 1.25 seconds per pass - ETA 0.33 minutes
Mean ln(PPL(Q)/PPL(base))     :   0.000300 ±   0.000400
Mean    KLD:   0.000900 ±   0.000050
Same top p: 99.700000 ±   0.050000 %
"""

POLICY = gates.GraphKldPolicy(
    backend="gpu",
    corpus="wiki.test.raw",
    chunks=16,
    models={"m": "m.gguf"},
    clauses=(
        gates.GraphKldClause(
            "m", True, max_mean_kld=0.01, max_abs_dppl_pct=0.5, min_same_top_pct=98.0
        ),
    ),
)


def _write_logits(path: Path, *, magic: bytes = b"_logits_", n_ctx: int = 4096,
                  n_vocab: int = 151936, n_chunk: int = 16, payload: bytes = b"\x01\x02\x03\x04") -> bytes:
    raw = struct.pack("<8sIii", magic, n_ctx, n_vocab, n_chunk) + payload
    path.write_bytes(raw)
    return raw


def _make_fake_perplexity(build_dir: Path, script_body: str) -> Path:
    bin_dir = build_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / "llama-perplexity"
    exe.write_text("#!/bin/sh\n" + script_body + "\n", encoding="utf-8")
    exe.chmod(0o755)
    return exe


# ---- 1. Valid parse & verdict ---------------------------------------------------------

def test_valid_parse_and_clean_verdict():
    parsed = gates.parse_graph_kld(VALID_OUTPUT)
    assert parsed["has_error"] is False
    assert parsed["observed_chunks"] == 16
    assert parsed["kld_mean"] == pytest.approx(0.0009)
    assert parsed["kld_se"] == pytest.approx(0.00005)
    assert parsed["same_top_p_pct"] == pytest.approx(99.7)
    assert parsed["ln_ratio"] == pytest.approx(0.0003)

    verdict = gates.graph_kld_policy_verdict({"m": parsed}, POLICY)
    assert verdict.passed is True
    assert verdict.gate == gates.GRAPH_KLD_GATE
    assert verdict.reason == ""


# ---- 2. Header validation & chunk overflow --------------------------------------------

def test_validate_logits_base_header_valid_and_sha256(tmp_path):
    base = tmp_path / "m.kld-base"
    raw = _write_logits(base, n_ctx=4096, n_vocab=151936, n_chunk=16, payload=b"payload-bytes")
    info = gates.validate_logits_base_header(base, expected_chunks=16)
    assert info["magic"] == "_logits_"
    assert info["n_ctx"] == 4096
    assert info["n_vocab"] == 151936
    assert info["n_chunk"] == 16
    assert info["size_bytes"] == len(raw)
    assert info["sha256"] == hashlib.sha256(raw).hexdigest()
    # Fewer requested chunks than stored header chunks is valid.
    assert gates.validate_logits_base_header(base, expected_chunks=8)["n_chunk"] == 16
    assert gates.validate_logits_base_header(base, expected_chunks=None)["sha256"] == info["sha256"]


@pytest.mark.parametrize("raw,match", [
    (b"", "truncated"),
    (b"_logits_" + b"\x00" * 11, "truncated"),  # 19 bytes < 20
    (struct.pack("<8sIii", b"BADMAGIC", 4096, 32000, 16), "magic"),
    (struct.pack("<8sIii", b"_logits_", 0, 32000, 16), "invalid logits base header"),
    (struct.pack("<8sIii", b"_logits_", 4096, 0, 16), "invalid logits base header"),
    (struct.pack("<8sIii", b"_logits_", 4096, -1, 16), "invalid logits base header"),
    (struct.pack("<8sIii", b"_logits_", 4096, 32000, 0), "invalid logits base header"),
    (struct.pack("<8sIii", b"_logits_", 4096, 32000, -4), "invalid logits base header"),
])
def test_validate_logits_base_header_rejects_corrupt_or_truncated(tmp_path, raw, match):
    base = tmp_path / "bad.kld-base"
    base.write_bytes(raw)
    with pytest.raises(ValueError, match=match):
        gates.validate_logits_base_header(base, expected_chunks=4)


def test_validate_logits_base_header_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        gates.validate_logits_base_header(tmp_path / "absent.kld-base")


def test_validate_logits_base_header_chunk_overflow_raises(tmp_path):
    base = tmp_path / "short.kld-base"
    _write_logits(base, n_chunk=8)
    with pytest.raises(ValueError, match="chunk overflow"):
        gates.validate_logits_base_header(base, expected_chunks=16)


def test_graph_kld_run_refuses_preexisting_corrupt_or_underchunked_base_before_kld(tmp_path):
    cand_called = tmp_path / "cand_called"
    _make_fake_perplexity(tmp_path / "anchor", "exit 0")
    _make_fake_perplexity(tmp_path / "cand", f"touch {cand_called}\nexit 0")

    corrupt = tmp_path / "corrupt.kld-base"
    corrupt.write_bytes(b"not-logits-header-at-all")
    with pytest.raises(ValueError, match="magic"):
        gates.graph_kld_run(tmp_path / "anchor", tmp_path / "cand",
                            model="m.gguf", corpus="c", base_logits=str(corrupt), chunks=4)
    assert not cand_called.exists()

    under = tmp_path / "under.kld-base"
    _write_logits(under, n_chunk=4)
    with pytest.raises(ValueError, match="chunk overflow"):
        gates.graph_kld_run(tmp_path / "anchor", tmp_path / "cand",
                            model="m.gguf", corpus="c", base_logits=str(under), chunks=16)
    assert not cand_called.exists()


def test_graph_kld_run_validates_newly_created_base_before_kld(tmp_path):
    cand_called = tmp_path / "cand_called"
    base = tmp_path / "new.kld-base"
    # Anchor exits 0 but writes a truncated base file.
    _make_fake_perplexity(tmp_path / "anchor", f"printf 'short' > {base}\nexit 0")
    _make_fake_perplexity(tmp_path / "cand", f"touch {cand_called}\nexit 0")
    with pytest.raises(ValueError, match="truncated"):
        gates.graph_kld_run(tmp_path / "anchor", tmp_path / "cand",
                            model="m.gguf", corpus="c", base_logits=str(base), chunks=4)
    assert not cand_called.exists()


# ---- 3. Non-zero return code ----------------------------------------------------------

def test_graph_kld_run_raises_on_nonzero_rc_base_and_kld(tmp_path):
    base = tmp_path / "base.kld-base"
    _make_fake_perplexity(tmp_path / "anchor_fail", "echo 'boom base' >&2\nexit 2")
    _make_fake_perplexity(tmp_path / "cand_ok", "exit 0")
    with pytest.raises(RuntimeError, match=r"llama-perplexity \(base\) failed with rc=2"):
        gates.graph_kld_run(tmp_path / "anchor_fail", tmp_path / "cand_ok",
                            model="m.gguf", corpus="c", base_logits=str(base), chunks=4)

    _write_logits(base, n_chunk=4)
    _make_fake_perplexity(tmp_path / "cand_fail", "echo 'boom kld' >&2\nexit 139")
    with pytest.raises(RuntimeError, match=r"llama-perplexity \(kld\) failed with rc=139"):
        gates.graph_kld_run(tmp_path / "anchor_fail", tmp_path / "cand_fail",
                            model="m.gguf", corpus="c", base_logits=str(base), chunks=4)


def test_keep_check_maps_runtime_and_header_failures_to_oracle_unavailable(tmp_path):
    pol_path = tmp_path / "policy.json"
    pol_path.write_text(json.dumps({
        "schema": gates.GRAPH_KLD_POLICY_SCHEMA,
        "corpus": "wiki",
        "chunks": 4,
        "models": {"m": "m.gguf"},
        "backends": {"gpu": [{"model": "m", "decisive": True, "max_mean_kld": 0.01}]},
    }), encoding="utf-8")
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    _write_logits(base_dir / "m.kld-base", n_chunk=4)
    _make_fake_perplexity(tmp_path / "anchor", "exit 0")
    _make_fake_perplexity(tmp_path / "cand", "echo 'segfault' >&2\nexit 139")

    v = gates.graph_kld_keep_check(
        ["ggml/src/ggml-cuda/hc-fusion.cu"],
        backend="gpu",
        anchor_build=tmp_path / "anchor",
        candidate_build=tmp_path / "cand",
        base_dir=base_dir,
        policy_path=pol_path,
    )
    assert v is not None and not v.passed and v.gate == "oracle_unavailable"


# ---- 4. NaN / Inf / negative KLD & kl_divergence error lines --------------------------

@pytest.mark.parametrize("bad_text", [
    "kl_divergence: computing over 16 chunks, n_ctx=4096, batch_size=4096, n_seq=1\n"
    "Mean ln(PPL(Q)/PPL(base)) :   0.000100 ±   0.000100\n"
    "Mean    KLD:        nan ±        nan\n"
    "Same top p: 99.500000 ±   0.050000 %\n",
    "kl_divergence: computing over 16 chunks, n_ctx=4096, batch_size=4096, n_seq=1\n"
    "Mean ln(PPL(Q)/PPL(base)) :   0.000100 ±   0.000100\n"
    "Mean    KLD:       -nan ±   0.000100\n"
    "Same top p: 99.500000 ±   0.050000 %\n",
    "kl_divergence: computing over 16 chunks, n_ctx=4096, batch_size=4096, n_seq=1\n"
    "Mean ln(PPL(Q)/PPL(base)) :   0.000100 ±   0.000100\n"
    "Mean    KLD:        inf ±   0.000100\n"
    "Same top p: 99.500000 ±   0.050000 %\n",
    "kl_divergence: computing over 16 chunks, n_ctx=4096, batch_size=4096, n_seq=1\n"
    "Mean ln(PPL(Q)/PPL(base)) :   0.000100 ±   0.000100\n"
    "Mean    KLD:  -0.000200 ±   0.000050\n"
    "Same top p: 99.500000 ±   0.050000 %\n",
    "kl_divergence: inconsistent vocabulary (32000 vs 151936)\n" + VALID_OUTPUT,
    "kl_divergence: failed reading log-probs for chunk 4\n" + VALID_OUTPUT,
    "kl_divergence : failed to decode\n" + VALID_OUTPUT,
    "kl_divergence: base.bin has been computed with 8192, while the current context is 4096.\n" + VALID_OUTPUT,
])
def test_parse_and_verdict_refuse_nan_inf_negative_and_kl_errors(bad_text):
    parsed = gates.parse_graph_kld(bad_text)
    assert parsed["has_error"] is True
    verdict = gates.graph_kld_policy_verdict({"m": parsed}, POLICY)
    assert not verdict.passed
    assert verdict.reason == "kld_invalid"


def test_verdict_refuses_direct_nan_inf_or_negative_kld_without_parse():
    # Even on a clause that only enforces min_same_top_pct (like Q38FN on GPU),
    # negative or non-finite kld_mean must refuse as kld_invalid.
    top_only = gates.GraphKldPolicy(
        backend="gpu", corpus="wiki", chunks=16, models={"m": "m.gguf"},
        clauses=(gates.GraphKldClause("m", True, min_same_top_pct=93.0),),
    )
    for bad_metrics in (
        {"kld_mean": -0.001, "same_top_p_pct": 99.0, "ln_ratio": 0.0},
        {"kld_mean": float("nan"), "same_top_p_pct": 99.0, "ln_ratio": 0.0},
        {"kld_mean": float("inf"), "same_top_p_pct": 99.0, "ln_ratio": 0.0},
        {"kld_mean": 0.001, "same_top_p_pct": 99.0, "ln_ratio": float("inf")},
        {"kld_mean": 0.001, "same_top_p_pct": 99.0, "has_error": True},
    ):
        v = gates.graph_kld_policy_verdict({"m": bad_metrics}, top_only)
        assert not v.passed and v.reason == "kld_invalid", bad_metrics
        if "kld_mean" in bad_metrics and math.isnan(bad_metrics["kld_mean"]):
            assert "nan" in v.detail.lower()


# ---- 5. observed_chunks != requested_chunks -------------------------------------------

def test_graph_kld_run_refuses_observed_chunks_mismatch_and_missing(tmp_path):
    base = tmp_path / "base.kld-base"
    _write_logits(base, n_chunk=16)
    _make_fake_perplexity(tmp_path / "anchor", "exit 0")

    # Wrong chunk count printed by llama-perplexity.
    _make_fake_perplexity(
        tmp_path / "cand_mismatch",
        "cat <<'EOT'\n"
        "kl_divergence: computing over 8 chunks, n_ctx=4096, batch_size=4096, n_seq=1\n"
        "Mean ln(PPL(Q)/PPL(base)) :   0.000100 ±   0.000100\n"
        "Mean    KLD:   0.000500 ±   0.000050\n"
        "Same top p: 99.500000 ±   0.050000 %\n"
        "EOT",
    )
    with pytest.raises(RuntimeError, match="observed_chunks=8 != requested chunks=16"):
        gates.graph_kld_run(tmp_path / "anchor", tmp_path / "cand_mismatch",
                            model="m.gguf", corpus="c", base_logits=str(base), chunks=16)

    # Missing chunk header line altogether -> observed_chunks=None -> fail closed.
    _make_fake_perplexity(
        tmp_path / "cand_missing",
        "cat <<'EOT'\n"
        "Mean ln(PPL(Q)/PPL(base)) :   0.000100 ±   0.000100\n"
        "Mean    KLD:   0.000500 ±   0.000050\n"
        "Same top p: 99.500000 ±   0.050000 %\n"
        "EOT",
    )
    with pytest.raises(RuntimeError, match="observed_chunks=None != requested chunks=16"):
        gates.graph_kld_run(tmp_path / "anchor", tmp_path / "cand_missing",
                            model="m.gguf", corpus="c", base_logits=str(base), chunks=16)


def test_policy_verdict_refuses_observed_chunks_mismatch():
    text = VALID_OUTPUT.replace("computing over 16 chunks", "computing over 12 chunks")
    parsed = gates.parse_graph_kld(text)
    assert parsed["observed_chunks"] == 12
    v = gates.graph_kld_policy_verdict({"m": parsed}, POLICY)
    assert not v.passed and v.reason == "kld_invalid"
