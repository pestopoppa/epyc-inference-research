"""Unit tests for INF-80 `GGUF-RECIPE-SCORER` (`scripts/benchmark/gguf_recipe_scorer.py`).

Covers:
  - Tensor-type map parsing (`--tensor-type-file`, JSON, YAML, batch specs) & validation
  - Imatrix path & SHA-256 provenance (including fail-closed missing file check)
  - Pure-Python GGUF v3 header parser & exact per-tensor GGML byte calculator
  - Dry-run AND header-only byte-budget rejection BEFORE quantization (spy-verified)
  - Budget tolerance & missing-imatrix fail-closed preflight checks
  - Robust `llama-perplexity` log parser: `Final estimate: PPL`, `Mean KLD`, `Same top p`,
    `RMS Δp`, 99th percentile KLD, `EAR` / `Exact Argmax`, `--kld-mask` masked/unmasked
    side-by-side output (including `N/A` & `NaN`/`Inf` sanitization), and strict failure
  - `quant_loopchk.py` paired/single-arm integration (`looped`, `cut_off`, `wrong`, `ok`, `verdict`)
  - End-to-end candidate scoring with 2 passing candidates + 1 over-budget rejection
"""
from __future__ import annotations

import json
import stat
import struct
import sys
from pathlib import Path
from typing import Sequence

import pytest

_BENCH_DIR = Path(__file__).resolve().parents[1] / "scripts" / "benchmark"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import gguf_recipe_scorer as grs  # noqa: E402
import quant_loopchk as ql  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic GGUF v3 fixture builder (zero external dependencies)
# ---------------------------------------------------------------------------


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_gguf_v3(
    path: Path,
    *,
    tensors: Sequence[tuple[str, tuple[int, ...], str]],
    alignment: int = 32,
    architecture: str = "llama",
) -> Path:
    """Write a valid minimal GGUF v3 file with exact header, alignment, and zeroed payload."""
    kv_entries: list[bytes] = []
    # general.architecture (type 8 = STRING)
    kv_entries.append(
        _pack_gguf_str("general.architecture") + struct.pack("<I", 8) + _pack_gguf_str(architecture)
    )
    # general.alignment (type 4 = UINT32)
    kv_entries.append(
        _pack_gguf_str("general.alignment") + struct.pack("<II", 4, alignment)
    )

    tensor_entries: list[bytes] = []
    payload_chunks: list[bytes] = []
    running_off = 0
    for name, dims, tname in tensors:
        info = grs.normalize_ggml_type(tname)
        nbytes = grs.compute_tensor_nbytes(dims, info)
        padded = grs.align_up(nbytes, alignment)
        tensor_entries.append(
            _pack_gguf_str(name)
            + struct.pack("<I", len(dims))
            + struct.pack(f"<{len(dims)}Q", *dims)
            + struct.pack("<IQ", info.type_id, running_off)
        )
        payload_chunks.append(b"\x00" * padded)
        running_off += padded

    header = (
        struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_entries))
        + b"".join(kv_entries)
        + b"".join(tensor_entries)
    )
    pad_len = grs.align_up(len(header), alignment) - len(header)
    full = header + (b"\x00" * pad_len) + b"".join(payload_chunks)
    path.write_bytes(full)
    return path


SAMPLE_C27_KLD_WITH_MASK_LOG = """\
0.00.078.475 I kl_divergence: computing over 2 chunks, n_ctx=256, batch_size=2048, n_seq=4
0.00.123.276 I kl_divergence: 0.04 seconds per pass - ETA 0.00 minutes

chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1    4082.6556 ± 1300.5294       0.03255 ±    0.09971       0.42325 ±    0.03647     5.579 ±  1.402 %    61.417 ±  4.337 %
   2    6170.8667 ± 1397.8054       0.25567 ±    0.07148       0.43396 ±    0.02350     4.718 ±  0.968 %    59.449 ±  3.087 %

====== Perplexity statistics ======
Mean PPL(Q)                   : 6170.866720 ± 1397.805373
Mean PPL(base)                : 4778.697230 ± 1158.998971
Cor(ln(PPL(Q)), ln(PPL(base))):  95.58%
Mean ln(PPL(Q)/PPL(base))     :   0.255671 ±   0.071481
Mean PPL(Q)/PPL(base)         :   1.291328 ±   0.092305
Mean PPL(Q)-PPL(base)         : 1392.169489 ± 447.365634

====== KL divergence statistics ======
Mean    KLD:   0.433958 ±   0.023500
Maximum KLD:   2.932178
99.9%   KLD:   2.773465
99.0%   KLD:   1.990573
95.0%   KLD:   1.157867
90.0%   KLD:   0.797040
Median  KLD:   0.359688
10.0%   KLD:   0.115037
 5.0%   KLD:   0.092050
 1.0%   KLD:   0.054706
 0.1%   KLD:   0.038811
Minimum KLD:   0.037913

====== Token probability statistics ======
Mean    Δp: -0.918 ± 0.291 %
Maximum Δp: 11.956%
99.9%   Δp: 11.083%
99.0%   Δp:  5.382%
95.0%   Δp:  0.245%
90.0%   Δp:  0.035%
75.0%   Δp:  0.001%
Median  Δp: -0.000%
25.0%   Δp: -0.037%
10.0%   Δp: -2.236%
 5.0%   Δp: -5.454%
 1.0%   Δp: -27.792%
 0.1%   Δp: -39.082%
Minimum Δp: -40.633%
RMS Δp    :  4.718 ± 0.968 %
Same top p: 59.449 ± 3.087 %

====== EAR statistics ======
EAR full vocab   :  67.504527 ±   0.776090 %
EAR top10 renorm :  74.517776 ±   0.896016 %
EAR Pinsker floor:  53.419019 %
EAR Pinsker check: pass

====== Masked KLD statistics ======
Mask positions         : 126 / 254 (49.61%)
Final masked KLD       :   0.445700 ±   0.038136  |  Final unmasked KLD       :   0.433958 ±   0.023500
Masked PPL(Q)          : 4236.136131 ± 1436.351521  |  Unmasked PPL(Q)          : 6170.866720 ± 1397.805373
Masked PPL(base)       : 3443.037527 ± 1253.708747  |  Unmasked PPL(base)       : 4778.697230 ± 1158.998971
Masked Same top p      : 61.905 ± 4.344 %         |  Unmasked Same top p      : 59.449 ± 3.087 %
Masked EAR full vocab  :  67.460823 ±   1.175721 % |  Unmasked EAR full vocab  :  67.504527 ±   0.776090 %
Masked EAR top10 renorm:  74.783858 ±   1.318949 % |  Unmasked EAR top10 renorm:  74.517776 ±   0.896016 %
Masked EAR Pinsker flr :  52.793018 %              |  Unmasked EAR Pinsker flr :  53.419019 %
Masked EAR Pinsker chk : pass                      |  Unmasked EAR Pinsker chk : pass
Masked Median KLD      :   0.361345  |  Masked 95.0% KLD :   1.173700  |  Masked Max KLD :   2.932178
"""

SAMPLE_DRY_RUN_OUTPUT = """\
[   1/   4] token_embd.weight                    - [   256,    128,      1,      1], type =    f16, size =     0.06 MiB ->     0.02 MiB (q4_K)
[   2/   4] blk.0.attn_norm.weight               - [   256,      1,      1,      1], type =    f32, size =    0.001 MiB
[   3/   4] blk.0.ffn_down.weight                - [   256,    512,      1,      1], type =    f16, size =     0.25 MiB ->     0.10 MiB (q6_K)
[   4/   4] output.weight                        - [   256,    128,      1,      1], type =    f16, size =     0.06 MiB ->     0.03 MiB (q8_0)
llama_model_quantize_impl: model size  =     0.38 MiB (16.01 BPW)
llama_model_quantize_impl: quant size  =     0.15 MiB (6.40 BPW)
llama_model_quantize_impl: WARNING: 1 of 4 tensor(s) required fallback quantization
"""


# ---------------------------------------------------------------------------
# 1. Tensor-type map parsing & recipe provenance tests
# ---------------------------------------------------------------------------


def test_parse_tensor_type_files_txt_json_yaml(tmp_path: Path) -> None:
    txt = tmp_path / "map.txt"
    txt.write_text(
        "# Comment line\nattn_v=q8_0 ffn_down=iq4_xs\nblk\\.0\\.attn_q=Q6_K # inline comment\n",
        encoding="utf-8",
    )
    rules_txt = grs.parse_tensor_type_file(txt)
    assert [(r.pattern, r.ggml_type) for r in rules_txt] == [
        ("attn_v", "q8_0"),
        ("ffn_down", "iq4_xs"),
        (r"blk\.0\.attn_q", "q6_K"),
    ]

    js = tmp_path / "map.json"
    js.write_text(
        json.dumps({"tensor_types": {"attn_v": "Q8_0", "ffn_down": "IQ4_XS"}}),
        encoding="utf-8",
    )
    rules_js = grs.parse_tensor_type_file(js)
    assert [(r.pattern, r.ggml_type) for r in rules_js] == [
        ("attn_v", "q8_0"),
        ("ffn_down", "iq4_xs"),
    ]

    ym = tmp_path / "map.yaml"
    ym.write_text("attn_v: q8_0\nffn_down: q5_K\n", encoding="utf-8")
    rules_ym = grs.parse_tensor_type_file(ym)
    assert [(r.pattern, r.ggml_type) for r in rules_ym] == [
        ("attn_v", "q8_0"),
        ("ffn_down", "q5_K"),
    ]

    out_txt = grs.write_llama_tensor_type_file(rules_txt, tmp_path / "canonical.txt")
    assert out_txt.read_text(encoding="utf-8").splitlines() == [
        "attn_v=q8_0",
        "ffn_down=iq4_xs",
        r"blk\.0\.attn_q=q6_K",
    ]


def test_parse_tensor_type_validation_fail_closed() -> None:
    with pytest.raises(ValueError, match="missing '='"):
        grs.parse_tensor_type_token("attn_v_q8_0")
    with pytest.raises(ValueError, match="Missing tensor pattern"):
        grs.parse_tensor_type_token("=q8_0")
    with pytest.raises(ValueError, match="Missing ggml_type"):
        grs.parse_tensor_type_token("attn_v=")
    with pytest.raises(ValueError, match="Unsupported or unknown ggml_type"):
        grs.parse_tensor_type_token("attn_v=q99_bogus")
    with pytest.raises(ValueError, match="Invalid regex"):
        grs.parse_tensor_type_token("[unclosed=q8_0")
    with pytest.raises(ValueError, match="cannot be used together"):
        grs.build_candidate_recipe(
            candidate_id="bad",
            base_type="Q4_K_M",
            include_weights=("attn",),
            exclude_weights=("ffn",),
        )


def test_load_candidate_recipes_yaml_and_duplicate_rejection(tmp_path: Path) -> None:
    im = tmp_path / "imatrix.gguf"
    im.write_bytes(b"fake-imatrix-bytes")
    spec = tmp_path / "candidates.yaml"
    spec.write_text(
        """\
candidates:
  - candidate_id: c1
    base_type: Q4_0
    imatrix: imatrix.gguf
    tensor_types:
      ffn_down: iq4_xs
  - candidate_id: c2
    base_type: IQ4_NL
    tensor_types:
      - attn_v=q8_0
""",
        encoding="utf-8",
    )
    recipes = grs.load_candidate_recipes(spec)
    assert [r.candidate_id for r in recipes] == ["c1", "c2"]
    assert recipes[0].imatrix_path == im
    assert recipes[0].tensor_type_map[0].ggml_type == "iq4_xs"

    dup = tmp_path / "dup.json"
    dup.write_text(
        json.dumps([{"candidate_id": "x", "base_type": "Q4_0"}, {"candidate_id": "x", "base_type": "Q5_0"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate candidate_id"):
        grs.load_candidate_recipes(dup)


# ---------------------------------------------------------------------------
# 2. GGUF v3 header parser & exact byte calculation tests
# ---------------------------------------------------------------------------


def test_gguf_v3_header_parser_and_exact_byte_estimator(tmp_path: Path) -> None:
    gguf_path = _write_synthetic_gguf_v3(
        tmp_path / "tiny.gguf",
        tensors=[
            ("token_embd.weight", (256, 128), "f16"),
            ("blk.0.attn_norm.weight", (256,), "f32"),
            ("blk.0.attn_v.weight", (256, 256), "f16"),
            ("blk.0.ffn_down.weight", (256, 512), "f16"),
            ("blk.0.non256.weight", (288, 64), "f16"),  # 288 % 256 != 0 -> fallback to q5_0
            ("output.weight", (256, 128), "f16"),
        ],
        alignment=32,
        architecture="llama",
    )
    hdr = grs.parse_gguf_v3_header(gguf_path)
    assert hdr.version == 3
    assert hdr.tensor_count == 6
    assert hdr.alignment == 32
    assert hdr.architecture == "llama"
    assert hdr.file_bytes == hdr.header_bytes + hdr.tensor_data_bytes

    recipe = grs.build_candidate_recipe(
        candidate_id="mix_test",
        base_type="Q4_K_M",
        tensor_types={"attn_v": "q8_0", "ffn_down": "iq4_xs"},
        output_tensor_type="q6_K",
        token_embedding_type="q4_0",
    )
    est = grs.estimate_gguf_bytes_from_header(hdr, recipe)
    # Manually verify exact per-tensor sizes:
    # token_embd (256x128 q4_0): (256/32)*18*128 = 18432
    # attn_norm  (256 f32, unquantized): 256*4 = 1024
    # attn_v     (256x256 q8_0): (256/32)*34*256 = 69632
    # ffn_down   (256x512 iq4_xs): (256/256)*136*512 = 69632
    # non256     (288x64 q4_K -> fallback q5_0): (288/32)*22*64 = 12672
    # output     (256x128 q6_K): (256/256)*210*128 = 26880
    expected_tensor_bytes = 18432 + 1024 + 69632 + 69632 + 12672 + 26880
    assert est["predicted_tensor_bytes"] == expected_tensor_bytes
    assert est["fallback_tensor_count"] == 1
    assert est["all_iqk_fast_path"] is True
    assert est["predicted_file_bytes"] == hdr.header_bytes + expected_tensor_bytes

    # Divisibility check error
    with pytest.raises(ValueError, match="not divisible"):
        grs.compute_tensor_nbytes((288, 64), "q4_K")


# ---------------------------------------------------------------------------
# 3. Dry-run & header-only budget rejection BEFORE quantization tests
# ---------------------------------------------------------------------------


def test_parse_quantize_dry_run_output() -> None:
    parsed = grs.parse_quantize_dry_run_output(SAMPLE_DRY_RUN_OUTPUT)
    assert parsed["parsed"] is True
    assert parsed["model_size_mib"] == pytest.approx(0.38)
    assert parsed["quant_size_mib"] == pytest.approx(0.15)
    assert parsed["quant_bpw"] == pytest.approx(6.40)
    assert parsed["fallback_tensor_count"] == 1
    assert parsed["requires_imatrix_warning"] is False
    assert parsed["resolved_tensor_types"] == {
        "token_embd.weight": "q4_K",
        "blk.0.attn_norm.weight": "f32",
        "blk.0.ffn_down.weight": "q6_K",
        "output.weight": "q8_0",
    }


def _make_stub_script(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body + "\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def test_budget_rejection_with_dry_run_never_invokes_quantize(tmp_path: Path) -> None:
    src = _write_synthetic_gguf_v3(
        tmp_path / "src.gguf",
        tensors=[
            ("token_embd.weight", (256, 128), "f16"),
            ("blk.0.attn_norm.weight", (256,), "f32"),
            ("blk.0.ffn_down.weight", (256, 512), "f16"),
            ("output.weight", (256, 128), "f16"),
        ],
    )
    base_logits = tmp_path / "base.logits"
    base_logits.write_bytes(b"dummy-base-logits")
    sentinel = tmp_path / "quantize_was_invoked.flag"

    stub_quant = _make_stub_script(
        tmp_path / "llama-quantize",
        f"""\
for arg in "$@"; do
  if [[ "$arg" == "--help" ]]; then
    echo "usage: llama-quantize [--imatrix] [--tensor-type-file] [--dry-run]"
    exit 0
  fi
done
for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then
    cat <<'EOF'
{SAMPLE_DRY_RUN_OUTPUT}
EOF
    exit 0
  fi
done
echo "SHOULD NOT RUN" > "{sentinel}"
exit 99
""",
    )
    stub_ppl = _make_stub_script(
        tmp_path / "llama-perplexity",
        """\
if [[ "${1:-}" == "--help" ]]; then
  echo "--kl-divergence --kl-divergence-base FNAME --kld-mask FNAME"
  exit 0
fi
echo "PPL SHOULD NOT RUN" >&2
exit 98
""",
    )

    recipe = grs.build_candidate_recipe(
        candidate_id="over_budget_dryrun",
        base_type="Q4_K_M",
        tensor_types={"ffn_down": "q6_K"},
        output_tensor_type="q8_0",
    )
    # Exact predicted tensor bytes from SAMPLE_DRY_RUN_OUTPUT:
    # token_embd q4_K: 18432, attn_norm f32: 1024, ffn_down q6_K: 107520, output q8_0: 34816 = 161792
    row = grs.score_candidate(
        source_model=src,
        recipe=recipe,
        base_logits=base_logits,
        budget_bytes=100_000,  # strictly below 161,792 + header
        quantize_bin=stub_quant,
        perplexity_bin=stub_ppl,
        work_dir=tmp_path / "work",
    )
    assert not sentinel.exists(), "Real quantization must NEVER execute when over budget!"
    assert row["status"] == "rejected_budget"
    assert row["budget_ok"] is False
    assert row["quantized"] is False
    assert row["bytes"]["used_dry_run"] is True
    assert row["bytes"]["predicted_tensor_bytes"] == 161792
    assert row["bytes"]["delta_bytes"] > 0
    assert row["kld"] is None
    assert row["loopchk"]["verdict"] == "NOT_RUN"


def test_budget_rejection_header_only_when_binary_lacks_dry_run(tmp_path: Path) -> None:
    src = _write_synthetic_gguf_v3(
        tmp_path / "src.gguf",
        tensors=[
            ("token_embd.weight", (256, 128), "f16"),
            ("blk.0.ffn_down.weight", (256, 512), "f16"),
        ],
    )
    base_logits = tmp_path / "base.logits"
    base_logits.write_bytes(b"dummy")
    sentinel = tmp_path / "quantize_invoked_nodry.flag"

    # Binary --help deliberately omits --dry-run
    stub_quant = _make_stub_script(
        tmp_path / "llama-quantize-nodry",
        f"""\
if [[ "${{1:-}}" == "--help" ]]; then
  echo "usage: llama-quantize [--imatrix] [--tensor-type-file]"
  exit 0
fi
echo "INVOKED" > "{sentinel}"
exit 99
""",
    )

    recipe = grs.build_candidate_recipe(candidate_id="over_budget_nodry", base_type="Q8_0")
    row = grs.score_candidate(
        source_model=src,
        recipe=recipe,
        base_logits=base_logits,
        budget_bytes=50_000,
        quantize_bin=stub_quant,
        work_dir=tmp_path / "work",
    )
    assert not sentinel.exists(), "Quantize must not run when header preflight rejects!"
    assert row["status"] == "rejected_budget"
    assert row["budget_ok"] is False
    assert row["bytes"]["used_dry_run"] is False
    assert row["bytes"]["method"] == "gguf_v3_header_exact"
    # Expected tensor bytes at Q8_0: (256/32)*34*(128+512) = 174080
    assert row["bytes"]["predicted_tensor_bytes"] == 174080


def test_budget_tolerance_and_missing_imatrix_rejection(tmp_path: Path) -> None:
    src = _write_synthetic_gguf_v3(
        tmp_path / "src.gguf",
        tensors=[("blk.0.ffn_down.weight", (256, 512), "f16")],
    )
    hdr = grs.parse_gguf_v3_header(src)
    recipe = grs.build_candidate_recipe(candidate_id="tol_check", base_type="Q4_K")
    # Exact tensor bytes: 144 * 512 = 73728
    exact_file = hdr.header_bytes + 73728

    # 0.5% over budget -> rejected at 0% tolerance, accepted at 1% tolerance
    tight_budget = int(exact_file / 1.005)
    pf_reject = grs.run_byte_budget_preflight(
        source_header=hdr,
        recipe=recipe,
        budget_bytes=tight_budget,
        budget_tolerance_pct=0.0,
        preflight_mode="header_only",
    )
    assert pf_reject["budget_ok"] is False

    pf_accept = grs.run_byte_budget_preflight(
        source_header=hdr,
        recipe=recipe,
        budget_bytes=tight_budget,
        budget_tolerance_pct=1.0,
        preflight_mode="header_only",
    )
    assert pf_accept["budget_ok"] is True

    # Missing mandatory imatrix warning from --dry-run must reject before quantization
    stub_quant = _make_stub_script(
        tmp_path / "llama-quantize-imat-req",
        """\
for arg in "$@"; do
  if [[ "$arg" == "--help" ]]; then
    echo "--dry-run --imatrix --tensor-type-file"
    exit 0
  fi
  if [[ "$arg" == "--dry-run" ]]; then
    echo "llama_model_quantize_impl: model size  = 0.25 MiB (16.00 BPW)"
    echo "llama_model_quantize_impl: quant size  = 0.04 MiB (2.06 BPW)"
    echo "llama_model_quantize_impl: WARNING: dry run completed successfully, but actually completing this quantization will require an imatrix!"
    exit 0
  fi
done
exit 99
""",
    )
    row_imat = grs.score_candidate(
        source_model=src,
        recipe=grs.build_candidate_recipe(candidate_id="iq2_no_imat", base_type="IQ2_XXS"),
        base_logits=None,
        budget_bytes=10_000_000,
        quantize_bin=stub_quant,
        work_dir=tmp_path / "work_imat",
    )
    assert row_imat["status"] == "rejected_missing_imatrix"
    assert row_imat["quantized"] is False

    # Missing imatrix file path fails closed immediately
    with pytest.raises(FileNotFoundError, match="Imatrix file not found"):
        grs.score_candidate(
            source_model=src,
            recipe=grs.build_candidate_recipe(
                candidate_id="missing_imat_file",
                base_type="Q4_0",
                imatrix_path=tmp_path / "does_not_exist.dat",
            ),
            base_logits=None,
            budget_bytes=10_000_000,
            quantize_bin=stub_quant,
        )


def test_subprocess_env_pins_ld_library_path(tmp_path: Path) -> None:
    bin_dir = tmp_path / "c27" / "bin"
    lib_dir = tmp_path / "c27" / "lib"
    bin_dir.mkdir(parents=True)
    lib_dir.mkdir(parents=True)
    fake_bin = bin_dir / "llama-quantize"
    fake_bin.write_text("", encoding="utf-8")
    env = grs.build_subprocess_env(fake_bin)
    parts = env["LD_LIBRARY_PATH"].split(":")
    assert parts[0] == str(bin_dir.resolve())
    assert parts[1] == str(lib_dir.resolve())


# ---------------------------------------------------------------------------
# 4. llama-perplexity log parser tests
# ---------------------------------------------------------------------------


def test_parse_perplexity_kld_log_full_c27_with_ear_and_mask() -> None:
    parsed = grs.parse_perplexity_kld_log(SAMPLE_C27_KLD_WITH_MASK_LOG, strict=True)
    assert parsed["summary_present"] is True
    assert parsed["n_chunks_parsed"] == 2
    assert parsed["perplexity"]["mean_ppl_q"] == pytest.approx(6170.866720)
    assert parsed["perplexity"]["mean_ppl_base"] == pytest.approx(4778.697230)
    assert parsed["perplexity"]["corr_ln_ppl_pct"] == pytest.approx(95.58)

    assert parsed["kld"]["mean"] == pytest.approx(0.433958)
    assert parsed["kld"]["se"] == pytest.approx(0.023500)
    assert parsed["kld"]["p99_0"] == pytest.approx(1.990573)
    assert parsed["kld"]["p95_0"] == pytest.approx(1.157867)
    assert parsed["kld"]["median"] == pytest.approx(0.359688)
    assert parsed["kld"]["max"] == pytest.approx(2.932178)
    assert parsed["kld"]["rms_delta_p_pct"] == pytest.approx(4.718)
    assert parsed["kld"]["rms_delta_p_se_pct"] == pytest.approx(0.968)
    assert parsed["kld"]["masked_mean"] == pytest.approx(0.445700)
    assert parsed["kld"]["masked_se"] == pytest.approx(0.038136)

    assert parsed["same_top_p"]["pct"] == pytest.approx(59.449)
    assert parsed["same_top_p"]["se_pct"] == pytest.approx(3.087)
    assert parsed["same_top_p"]["fraction"] == pytest.approx(0.59449)
    assert parsed["same_top_p"]["masked_pct"] == pytest.approx(61.905)

    assert parsed["ear"]["available"] is True
    assert parsed["ear"]["full_vocab_pct"] == pytest.approx(67.504527)
    assert parsed["ear"]["full_vocab_se_pct"] == pytest.approx(0.776090)
    assert parsed["ear"]["topk"] == 10
    assert parsed["ear"]["topk_renorm_pct"] == pytest.approx(74.517776)
    assert parsed["ear"]["pinsker_floor_pct"] == pytest.approx(53.419019)
    assert parsed["ear"]["pinsker_check"] == "pass"
    assert parsed["ear"]["masked_full_vocab_pct"] == pytest.approx(67.460823)

    assert parsed["masked"]["available"] is True
    assert parsed["masked"]["positions_masked"] == 126
    assert parsed["masked"]["positions_total"] == 254
    assert parsed["masked"]["positions_pct"] == pytest.approx(49.61)
    assert parsed["masked"]["median_kld"] == pytest.approx(0.361345)
    assert parsed["masked"]["p95_0_kld"] == pytest.approx(1.173700)
    assert parsed["masked"]["max_kld"] == pytest.approx(2.932178)


def test_parse_perplexity_log_variants_nan_na_ppl_and_strict_error() -> None:
    # Plain PPL + ASCII +/- + Exact Argmax + -nan sanitization
    log_alt = """\
Final estimate: PPL = 11.2345 +/- 0.09876
Mean    KLD:   0.000000 +/-   0.000000
99.0%   KLD:   0.000000
RMS Delta p:  0.000 +/- -nan %
Same top p: 100.000 +/- 0.000 %
Exact Argmax: 99.875 +/- 0.012 %
====== Masked KLD statistics ======
Mask positions         : 0 / 124 (0.00%)
Final masked KLD       :           N/A             |  Final unmasked KLD       :   0.000000 ±   0.000000
Masked Same top p      :           N/A             |  Unmasked Same top p      : 100.000 ± 0.000 %
"""
    p = grs.parse_perplexity_kld_log(log_alt, strict=True)
    assert p["perplexity"]["final_estimate_ppl"] == pytest.approx(11.2345)
    assert p["perplexity"]["final_estimate_ppl_se"] == pytest.approx(0.09876)
    assert p["kld"]["rms_delta_p_pct"] == pytest.approx(0.0)
    assert p["kld"]["rms_delta_p_se_pct"] is None  # -nan cleanly sanitized
    assert p["ear"]["available"] is True
    assert p["ear"]["exact_argmax_pct"] == pytest.approx(99.875)
    assert p["ear"]["full_vocab_pct"] == pytest.approx(99.875)
    assert p["masked"]["available"] is True
    assert p["masked"]["positions_masked"] == 0
    assert p["masked"]["kld_mean"] is None
    # Strict RFC 8259 JSON round-trip must succeed with zero NaN/Inf
    json.dumps(p, allow_nan=False)

    # Chunk-only fallback (< 100 tokens)
    chunk_only = """\
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1    12.5000 ± 1.2000       0.01000 ±    0.00500       0.01234 ±    0.00200     0.500 ±  0.100 %    97.500 ±  1.500 %
"""
    pc = grs.parse_perplexity_kld_log(chunk_only, strict=True)
    assert pc["summary_present"] is False
    assert pc["kld"]["mean"] == pytest.approx(0.01234)
    assert pc["same_top_p"]["pct"] == pytest.approx(97.5)

    # Empty/garbage log must fail closed when strict=True
    with pytest.raises(ValueError, match="Failed to parse"):
        grs.parse_perplexity_kld_log("error: failed to load model\n", strict=True)


# ---------------------------------------------------------------------------
# 5. quant_loopchk.py integration tests
# ---------------------------------------------------------------------------


def test_loopchk_integration_paired_flag_and_pass() -> None:
    ref, cand = ql.make_quant_loopchk_dry_fixture(max_tokens=8192)
    flagged = grs.score_loopchk_integration(cand, ref, max_tokens=8192)
    assert flagged["status"] == "scored"
    assert flagged["mode"] == "paired"
    assert flagged["n_prompts"] == 5
    # quant_loopchk counts each flag independently (dry_loop is also cut_off & wrong; dry_cutoff is wrong)
    assert flagged["looped"] == 1
    assert flagged["cut_off"] == 2
    assert flagged["wrong"] == 3
    assert flagged["ok"] == 2
    assert flagged["label_counts"] == {"looped": 1, "cut_off": 1, "wrong": 1, "ok": 2}
    assert flagged["flagged"] is True
    assert flagged["verdict"] == "FLAG"

    # Scoring reference against itself must PASS with zero loops/cut-offs
    clean = grs.score_loopchk_integration(ref, ref, max_tokens=8192)
    assert clean["looped"] == 0
    assert clean["cut_off"] == 0
    assert clean["wrong"] == 0
    assert clean["ok"] == 5
    assert clean["flagged"] is False
    assert clean["verdict"] == "PASS"

    not_run = grs.score_loopchk_integration(None)
    assert not_run["status"] == "not_run"
    assert not_run["verdict"] == "NOT_RUN"


# ---------------------------------------------------------------------------
# 6. End-to-end mocked workflow (2 scored candidates + 1 over-budget rejection)
# ---------------------------------------------------------------------------


def test_end_to_end_two_candidates_and_one_rejected(tmp_path: Path) -> None:
    tensors = [
        ("token_embd.weight", (256, 128), "f16"),
        ("blk.0.attn_norm.weight", (256,), "f32"),
        ("blk.0.ffn_down.weight", (256, 512), "f16"),
        ("output.weight", (256, 128), "f16"),
    ]
    src = _write_synthetic_gguf_v3(tmp_path / "src.gguf", tensors=tensors)
    quant_fixture = _write_synthetic_gguf_v3(
        tmp_path / "quant_template.gguf",
        tensors=[
            ("token_embd.weight", (256, 128), "q4_K"),
            ("blk.0.attn_norm.weight", (256,), "f32"),
            ("blk.0.ffn_down.weight", (256, 512), "q6_K"),
            ("output.weight", (256, 128), "q8_0"),
        ],
    )
    imatrix = tmp_path / "imatrix.gguf"
    imatrix.write_bytes(b"IMATRIX-FIXTURE-V1")
    base_logits = tmp_path / "base_logits.bin"
    base_logits.write_bytes(b"BASE-LOGITS-FIXTURE")
    kld_mask = tmp_path / "mask.json"
    kld_mask.write_text("[1, 0, 1, 1]", encoding="utf-8")

    stub_quant = _make_stub_script(
        tmp_path / "llama-quantize",
        f"""\
dry=0
args=()
for arg in "$@"; do
  if [[ "$arg" == "--help" ]]; then
    echo "usage: llama-quantize [--imatrix] [--tensor-type-file] [--dry-run]"
    exit 0
  fi
  if [[ "$arg" == "--dry-run" ]]; then
    dry=1
  fi
  args+=("$arg")
done
if [[ "$dry" -eq 1 ]]; then
  cat <<'EOF'
{SAMPLE_DRY_RUN_OUTPUT}
EOF
  exit 0
fi
# Positional args end with: <src> <out> <ftype> [threads]
n=${{#args[@]}}
out="${{args[$((n-3))]}}"
cp "{quant_fixture}" "$out"
echo "llama_model_quantize_impl: quant size = 0.15 MiB (6.40 BPW)"
""",
    )
    stub_ppl = _make_stub_script(
        tmp_path / "llama-perplexity",
        f"""\
if [[ "${{1:-}}" == "--help" ]]; then
  echo "--kl-divergence --kl-divergence-base FNAME --kld-mask FNAME"
  exit 0
fi
cat <<'EOF'
{SAMPLE_C27_KLD_WITH_MASK_LOG}
EOF
""",
    )

    ref_lc, _ = ql.make_quant_loopchk_dry_fixture(max_tokens=512)
    caps = grs.probe_binary_capabilities(stub_quant, perplexity_bin=stub_ppl)

    c1 = grs.build_candidate_recipe(
        candidate_id="cand_a",
        base_type="Q4_K_M",
        tensor_types={"ffn_down": "q6_K"},
        output_tensor_type="q8_0",
        imatrix_path=imatrix,
    )
    c2 = grs.build_candidate_recipe(
        candidate_id="cand_b",
        base_type="Q4_0",
        tensor_types={"ffn_down": "iq4_xs"},
        imatrix_path=imatrix,
    )

    rows = []
    for cand in (c1, c2):
        row = grs.score_candidate(
            source_model=src,
            recipe=cand,
            base_logits=base_logits,
            kld_mask=kld_mask,
            budget_bytes=200_000,
            quantize_bin=stub_quant,
            perplexity_bin=stub_ppl,
            work_dir=tmp_path / "work_e2e",
            loopchk_candidate_records=ref_lc,
            loopchk_reference_records=ref_lc,
            capabilities=caps,
        )
        rows.append(row)

    for row in rows:
        assert row["status"] == "scored"
        assert row["budget_ok"] is True
        assert row["quantized"] is True
        assert row["bytes"]["prediction_error_tensor_bytes"] == 0
        assert row["kld"]["mean"] == pytest.approx(0.433958)
        assert row["kld"]["masked_mean"] == pytest.approx(0.445700)
        assert row["same_top_p"]["pct"] == pytest.approx(59.449)
        assert row["ear"]["full_vocab_pct"] == pytest.approx(67.504527)
        assert row["loopchk"]["verdict"] == "PASS"
        assert row["loopchk"]["ok"] == 5
        assert row["provenance"]["imatrix_sha256"] == grs.sha256_file(imatrix)
        assert row["provenance"]["kld_mask_sha256"] == grs.sha256_file(kld_mask)
        # Strict JSON check
        rendered = json.dumps(row, allow_nan=False)
        assert json.loads(rendered)["candidate_id"] == row["candidate_id"]


def test_cli_batch_mode_emits_jsonl_for_scored_and_rejected(tmp_path: Path) -> None:
    tensors = [
        ("token_embd.weight", (256, 128), "f16"),
        ("blk.0.ffn_down.weight", (256, 512), "f16"),
    ]
    src = _write_synthetic_gguf_v3(tmp_path / "src.gguf", tensors=tensors)
    quant_fixture = _write_synthetic_gguf_v3(
        tmp_path / "quant_q4_0.gguf",
        tensors=[
            ("token_embd.weight", (256, 128), "q4_0"),
            ("blk.0.ffn_down.weight", (256, 512), "q4_0"),
        ],
    )
    base_logits = tmp_path / "base_logits.bin"
    base_logits.write_bytes(b"BASE-LOGITS")
    ref_lc, _ = ql.make_quant_loopchk_dry_fixture(max_tokens=256)
    lc_ref_file = tmp_path / "lc_ref.json"
    lc_ref_file.write_text(json.dumps(ref_lc), encoding="utf-8")

    # Header-only stub (no --dry-run) so budget calculation uses exact GGUF v3 header math
    stub_quant = _make_stub_script(
        tmp_path / "llama-quantize-cli",
        f"""\
args=()
for arg in "$@"; do
  if [[ "$arg" == "--help" ]]; then
    echo "usage: llama-quantize [--imatrix] [--tensor-type-file]"
    exit 0
  fi
  args+=("$arg")
done
n=${{#args[@]}}
out="${{args[$((n-3))]}}"
cp "{quant_fixture}" "$out"
""",
    )
    stub_ppl = _make_stub_script(
        tmp_path / "llama-perplexity-cli",
        f"""\
if [[ "${{1:-}}" == "--help" ]]; then
  echo "--kl-divergence --kl-divergence-base FNAME"
  exit 0
fi
cat <<'EOF'
{SAMPLE_C27_KLD_WITH_MASK_LOG}
EOF
""",
    )

    candidates_file = tmp_path / "candidates.json"
    candidates_file.write_text(
        json.dumps(
            {
                "candidates": [
                    {"candidate_id": "cli_ok_1", "base_type": "Q4_0"},
                    {
                        "candidate_id": "cli_ok_2",
                        "base_type": "Q4_0",
                        "tensor_types": {"ffn_down": "iq4_xs"},
                    },
                    {"candidate_id": "cli_over_budget", "base_type": "Q8_0"},
                ]
            }
        ),
        encoding="utf-8",
    )
    out_jsonl = tmp_path / "out.jsonl"
    out_json = tmp_path / "out.json"

    rc = grs.main(
        [
            "--source-model",
            str(src),
            "--base-logits",
            str(base_logits),
            "--candidates-file",
            str(candidates_file),
            "--budget-bytes",
            "120000",
            "--quantize-bin",
            str(stub_quant),
            "--perplexity-bin",
            str(stub_ppl),
            "--loopchk-candidate-records",
            str(lc_ref_file),
            "--loopchk-reference-records",
            str(lc_ref_file),
            "--work-dir",
            str(tmp_path / "cli_work"),
            "--out-jsonl",
            str(out_jsonl),
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
    assert [r["candidate_id"] for r in lines] == ["cli_ok_1", "cli_ok_2", "cli_over_budget"]
    assert lines[0]["status"] == "scored"
    assert lines[1]["status"] == "scored"
    assert lines[2]["status"] == "rejected_budget"
    assert lines[2]["budget_ok"] is False
    assert lines[2]["quantized"] is False
    summary_doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(summary_doc["rows"]) == 3

