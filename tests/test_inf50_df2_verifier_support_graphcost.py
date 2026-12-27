import importlib.util
import math
import sys
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts/benchmark/df2_verifier_support_graphcost.py"
_s = importlib.util.spec_from_file_location("df2vg", _P)
m = importlib.util.module_from_spec(_s)
sys.modules["df2vg"] = m
_s.loader.exec_module(m)

P = [0.4, 0.25, 0.15, 0.1, 0.05, 0.03, 0.02]


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_parity_both_supports(k):
    r = m.parity_report(P, k)
    for name in ("topk", "unary_tail"):
        assert r[name]["tv_consistent"] < 1e-12
        assert r[name]["mass_residual"] < 1e-12
        assert r[name]["truncation_bias_detected"]


def test_tail_reachability():
    r = m.parity_report(P, 3)
    assert r["topk"]["unreachable_tokens"] == 4
    assert r["unary_tail"]["unreachable_tokens"] == 0


def test_truncated_sample_vs_full_verify_bias():
    q = m.truncate_topk(P, 3, False)
    assert m.verify_output_distribution(P, q, P)["tv"] > 0.01


@pytest.mark.parametrize("bad,status", [
    ([math.nan, .5, .5], "nan"), ([math.inf, 0, 0], "inf"), ([-math.inf, 1, 0], "inf"),
    ([-0.1, 0.6, 0.5], "negative"), ([0, 0, 0], "zero_sum")])
def test_malformed_rows_fallback(bad, status):
    good = [0.7, 0.2, 0.1]
    tgt = [[0.6, 0.3, 0.1], [0.1, 0.2, 0.7], [0.3, 0.3, 0.4]]
    r = m.verify_chain([0, 2, 1], [good, bad, good], tgt, [0.0, 0.0, 0.0])
    assert r["accepted"] == [0] and r["fallback"] and r["emitted"] == 2
    assert r["events"][-1]["status"] == status
    r2 = m.verify_chain([0, 2, 1], [good, bad, good], tgt, [0.0, 0.0, 0.0])
    assert r == r2


def test_clean_chain_no_fallback():
    good = [0.5, 0.5]
    r = m.verify_chain([0, 1], [good, good], [good, good], [0.0, 0.0])
    assert r["accepted"] == [0, 1] and not r["fallback"]


SRC = "\n".join([""] * 689 + [
    "    cur = ggml_reshape_3d(ctx0, cur, n_feat, n_aux, n_tokens);",
    "    cur = ggml_rms_norm(ctx0, cur, eps);",
    "    cur = ggml_mul(ctx0, cur, model_df.aux_norm);",
    "    cur = build_lora_mm(model.fc, cur, model.fc_s);",
    "    cur = build_norm(cur, model.output_norm_enc, NULL, LLM_NORM_RMS, -1);",
    "    ggml_build_forward_expand(gf, ggml_cpy(ctx0, cur, view));", ""])


def test_census_injected():
    f = m.census_dflash_encoder(source=SRC, lines=(690, 695))
    kinds = [x["kind"] for x in f]
    assert kinds.count("unsplit_weight") == 1 and kinds.count("view_only") == 1
    assert kinds.count("explicit_copy") == 1 and kinds.count("temp_buffer") == 3
    assert f[0]["line"] == 691 or f[0]["line"] == 690


def test_census_real_source_if_present():
    if m.DFLASH_CPP.exists():
        f = m.census_dflash_encoder()
        assert any(x["kind"] == "unsplit_weight" for x in f)


def test_cycle_model_shape_and_sunk():
    r = m.select_depth([0.9, 0.9, 0.9], [1, 1.05, 1.1, 1.15], 0.2, n_seq=3)
    assert r["best_depth"] == 3
    row = r["rows"][2]
    assert row["verify_batch"] == 9 and row["graph_bucket"] == 16
    assert "not attributed to vllm#720" in r["note"]
    lo = m.select_depth([0.1, 0.1], [1, 2, 3], 0.2)
    assert lo["best_depth"] == 0
    assert lo["rows"][0]["rate"] == pytest.approx(1 / 1.2)


def test_fixtures_and_cli(tmp_path, capsys):
    for f in m.fixtures():
        assert 0 <= m.select_depth(f["accept"], f["costs"], f["d0_sunk"], f["n_seq"])["best_depth"] <= len(f["costs"]) - 1
    out = tmp_path / "o.json"
    assert m.main(["--out", str(out)]) == 0
    assert "parity" in out.read_text()
