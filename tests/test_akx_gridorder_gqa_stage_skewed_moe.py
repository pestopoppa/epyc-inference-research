import importlib.util
import json
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts/benchmark/akx_gridorder_gqa_stage_skewed_moe.py"
_s = importlib.util.spec_from_file_location("akx_gog", _P)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)


def test_guards(tmp_path):
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path("/mnt/raid0/llm/kernels/production/x")
    for p in (8070, 8083, 8198, 8102, 8099, 8000, 9000, 18400, 18299):
        with pytest.raises(m.SafetyError):
            m.assert_experimental_port(p)
    assert m.assert_experimental_port(18300) == 18300
    assert m.assert_experimental_port(18399) == 18399
    with pytest.raises(m.SafetyError):
        m.require_live_confirmation(False)
    m.require_live_confirmation(True)


def test_symlink_into_production_rejected(tmp_path, monkeypatch):
    prod = tmp_path / "production"
    (prod / "v1").mkdir(parents=True)
    monkeypatch.setattr(m, "PRODUCTION_ROOT", str(prod))
    link = tmp_path / "link"
    link.symlink_to(prod / "v1")
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path(link / "f")
    # child symlink under production pointing elsewhere: target is protected too
    ext = tmp_path / "ext"
    ext.mkdir()
    (prod / "alias").symlink_to(ext)
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path(ext / "f")
    assert m.assert_experimental_path(tmp_path / "ok")


def test_grid_orders_cover():
    for o in ("column-fastest", "flat-row-major"):
        d = m.grid_descriptor(1000, 8192, 128, 128, o)
        assert d["exact_cover"] and d["tiles"] == d["rows"] * d["cols"]
    assert m.grid_order("column-fastest", 3, 5) == m.grid_order("flat-row-major", 3, 5)
    with pytest.raises(ValueError):
        m.grid_order("bogus", 1, 1)
    assert sum(len(a) for a in m.grid_stride_assignment(1000)) == 1000


def test_pitch_alias_and_padding():
    raw = m.pitch_alias_check(8192, 2, 0)
    assert raw["pow2_n"] and raw["aliased"]
    rec = m.recommend_padding(8192, 2)
    assert rec["vec16_aligned"]
    assert rec["conflict_degree"] < raw["conflict_degree"]
    assert rec["pad_bytes"] % 16 == 0


def test_vector_alignment():
    assert m.validate_vector_alignment(0, 16384, 8)["ok"]
    bad = m.validate_vector_alignment(4, 16384, 4)
    assert not bad["ok"] and bad["misaligned_rows"]


def test_stage_sweep_lds_budget():
    assert m.lds_bytes_for(1, 32, 128) == 32 * 128 * 2 * 2
    r = m.stage_sweep(tile_kv=64, head_dim=128)  # 3 stages = 98304 > 65536
    byst = {x["stages"]: x for x in r["results"]}
    assert byst[2]["fits_lds"] and not byst[3]["fits_lds"]
    assert r["accepted"] == [1, 2] and r["best_stages"] == 2
    with pytest.raises(ValueError):
        m.stage_sweep(stages=(4,))


def test_stage_invariant_exactness():
    base = {"tile": 32, "split": 1, "v_layout": "row", "reduction_order": "seq"}
    bad = dict(base, reduction_order="tree")
    r = m.stage_sweep(tile_kv=32, invariant=base, candidates={2: bad})
    assert 2 not in r["accepted"] and 1 in r["accepted"]
    with pytest.raises(m.SafetyError):
        m.assert_stage_config(2, 32, 128, bad, base)
    with pytest.raises(m.SafetyError):
        m.assert_stage_config(3, 64, 128, base, base)
    m.assert_stage_config(2, 32, 128, base, base)


def test_zipf_and_tiles():
    c = m.zipf_counts(16, 256, 8, 1.1)
    assert sum(c) == 16 * 8 and max(c) <= 16 and c[0] >= c[-1]
    assert c == m.zipf_counts(16, 256, 8, 1.1)
    assert m.mean_rows_per_expert(64, 256, 8) == 2.0
    assert m.select_m_tile(2.0) == 16 and m.select_m_tile(100) == 128 and m.select_m_tile(1e6) == 128


def test_m0_early_return():
    calls = []
    assert m.expert_gemm(0, calls.append) == {"launched": False, "rows": 0}
    assert not calls
    assert m.expert_gemm(3, calls.append)["launched"] and calls == [3]


def test_dispatch_shape_only():
    r = m.prove_dispatch_shape_only()
    assert r["shape_only"] and not r["forbidden_params"] and not r["mismatches"]
    assert set(r["params"]) == {"n_tokens", "n_experts", "top_k"}


def test_skew_replay_has_inactive_experts():
    rows = m.skew_replay()
    assert rows[0]["tokens"] == 1 and rows[0]["inactive"] == 256 - 8
    assert all(r["m_tile"] in m.M_TILES for r in rows)


def test_abba_evaluator():
    b = [{"tok_s": 10.0, "tokens": "a"}]
    assert m.evaluate_abba(b, [{"tok_s": 11.0, "tokens": "a"}])["verdict"] == "GO"
    assert m.evaluate_abba(b, [{"tok_s": 9.0, "tokens": "a"}])["verdict"] == "NO-GO"
    assert m.evaluate_abba(b, [{"tok_s": 11.0, "tokens": "b"}])["reason"] == "output mismatch"
    assert m.evaluate_abba([], [])["verdict"] == "NO-GO"


def test_cli(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert m.main(["--offline-preflight", "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["ok"] and r["gpu_used"] is False
    assert m.main(["--live", "--port", "18300"]) == 2
    assert m.main(["--live", "--confirm-mi210-unlocked", "--port", "8000"]) == 2
    assert m.main(["--live", "--confirm-mi210-unlocked", "--port", "18300",
                   "--binary", "/mnt/raid0/llm/kernels/production/x", "--model", "m"]) == 2
    assert m.main(["--offline-preflight", "--llama-src", "/mnt/raid0/llm/kernels/production"]) == 2
