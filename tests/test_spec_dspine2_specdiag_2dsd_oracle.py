import importlib.util
import random
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / 'scripts/benchmark/spec_dspine2_specdiag_2dsd_oracle.py'
_s = importlib.util.spec_from_file_location('oracle', _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)


def test_retrieval_distance_4gram_and_3gram_fallback():
    t = [1, 2, 3, 4, 9, 1, 2, 3, 4]
    d = m.retrieval_distances(t)
    assert d[8] == 5 and d[4] is None
    assert m.retrieval_distances([7, 8, 9, 0, 5, 7, 8, 9])[7] == 5  # 3-gram fallback


def test_seven_rules_exhaustive():
    seen = {m.classify_first_rejection(d, h) for d in (None, 10, 5000) for h in (0.1, 0.8, 2.0)}
    assert seen == set(m.RULES)
    assert m.classify_first_rejection(3000, 0.1) == m.RULES[0]


def test_specdiag_fixture_deterministic():
    logs = m.synthetic_logs(n_logs=4, length=8192)
    a = m.specdiag(logs)
    assert a == m.specdiag(m.synthetic_logs(n_logs=4, length=8192))
    assert a['n_rejections'] == 160 and a['beyond_window_token_frac'] > 0


def test_cascade_lossless_and_wrong_marginal_breaks():
    r = m.cascade_oracle(trials=50)
    assert r['pass'] and r['max_abs_err_lossless'] < 1e-12


def test_looped_gate():
    assert m.looped_gate(m.synthetic_loops(3))['verdict'] == 'GO'
    rng = random.Random(0)
    bad = [[rng.randrange(1000) for _ in range(500)] for _ in range(4)]
    assert m.looped_gate(bad)['verdict'] == 'NO-GO'


def test_tala_parity():
    r = m.tala_parity()
    assert r['pass'] and r['greedy_parity'] == '8/8'


def test_polyphase_harness():
    assert m.polyphase_harness(lambda: None, lambda: None, reps=3)['kstate_s'] >= 0
