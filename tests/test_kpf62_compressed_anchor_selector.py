import importlib.util
import pathlib

import pytest

_p = pathlib.Path(__file__).resolve().parents[1] / "scripts/benchmark/kpf62_compressed_anchor_selector.py"
_s = importlib.util.spec_from_file_location("kca", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)

FX = m.build_fixture(n_prompts=10)


@pytest.mark.parametrize("bad", ["gdn", "ssm", "deltanet", "recurrent", "mamba", "unknown", ""])
def test_gdn_refused(bad):
    with pytest.raises(m.GDNSplicingForbidden, match="GDN_NON_PREFIX_SPLICING_FORBIDDEN"):
        m.assert_pure_attention_layers([{"type": "attention"}, {"type": bad}])


def test_empty_refused_and_pure_ok():
    with pytest.raises(m.GDNSplicingForbidden):
        m.assert_pure_attention_layers([])
    assert m.assert_pure_attention_layers([{"type": "attention"}] * 3)


def test_compare_refuses_hybrid():
    fx = dict(FX, layers=[{"type": "attention"}, {"type": "gdn"}])
    with pytest.raises(m.GDNSplicingForbidden):
        m.compare(fx)


def test_fixture_deterministic():
    assert m.fixture_sha(m.build_fixture(n_prompts=3)) == m.fixture_sha(m.build_fixture(n_prompts=3))


@pytest.mark.parametrize("name", list(m.SELECTORS))
def test_g0_identity(name):
    g = m.g0_identity(FX, m.SELECTORS[name])
    assert g["pass"] and g["max_abs_diff"] == 0.0


@pytest.mark.parametrize("name", list(m.SELECTORS))
def test_determinism_and_budget(name):
    f = m.SELECTORS[name]
    p = FX["prompts"][0]
    n = len(p["toks"])
    assert f(p, 0.25) == f(p, 0.25)
    assert len(f(p, 0.25)) == round(n * 0.25)
    assert len(f(p, 0.0)) == 0
    assert f(p, 1.0) == list(range(n))
    assert all(p["toks"][i]["c"] > 0 for i in f(p, 0.25))  # prefix chunk never recomputed


def test_metrics_full_recompute():
    p = FX["prompts"][0]
    r = m.metrics(p, list(range(len(p["toks"]))))
    assert r["frac"] == 1.0 and r["recall"] == 1.0 and r["fidelity"] == pytest.approx(1.0)


def test_compare_fields_and_ci():
    r = m.compare(FX)
    assert set(r) == set(m.SELECTORS)
    for n, row in r.items():
        assert row["selection_overhead_ms_mean"] >= 0 and 0 < row["recomputed_token_fraction"] <= 1
        if n != "incumbent_check_layer_head_window":
            lo, hi = row["g3_delta_vs_incumbent"]["ci95_paired"]
            assert lo <= hi and row["verdict"] in ("GO", "DROP")


def test_verdicts():
    assert m.g3_verdict([0.01, 0.1], 1.0, 1.0) == "GO"
    assert m.g3_verdict([-0.01, 0.1], 1.0, 1.0) == "DROP"
    assert m.g3_verdict([0.01, 0.1], 1.2, 1.0) == "DROP"
    assert m.g3_verdict([0.01, 0.1], 1.0, 9.0) == "DROP"
