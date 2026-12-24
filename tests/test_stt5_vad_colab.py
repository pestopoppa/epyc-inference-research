import math
import random

import run_stt5_vad_colab as r


def test_norm_basic():
    assert r.stt_norm("Hello, World! [MUSIC] it’s well-known 42") == "hello world it's well known forty two"
    assert r.stt_norm("Café", "de") == "café"


def test_wer_counts():
    c = r.wer_counts("the cat sat", "the dog sat down")
    assert (c["S"], c["D"], c["I"], c["N"]) == (1, 0, 1, 3)
    assert r.pooled_wer([("a b", "a b"), ("c d", "")])["wer_pct"] == 50.0
    assert r.pooled_wer([("A, b.", "a b")])["wer_pct"] == 0.0
    assert r.pooled_wer([("A, b.", "a b")], normalise=False)["wer_pct"] > 0


def test_snr_mix():
    rng = random.Random(1)
    sp = [math.sin(i / 7.0) for i in range(8000)]
    for snr in (10, 5, 0):
        mx = r.mix_at_snr(sp, r.make_noise("white", len(sp), rng), snr)
        assert abs(r.measured_snr_db(sp, mx) - snr) < 1e-6
    assert r.make_noise("pink", 100, random.Random(42)) == r.make_noise("pink", 100, random.Random(42))


def test_state_machine():
    p = [0] * 5 + [0.9] * 10 + [0] * 20 + [0.9] * 10 + [0] * 5  # 32ms frames
    s = r.probs_to_segments(p, 32, 0.5, 100, 300, 0)
    assert len(s) == 2 and s[0] == (160, 480)
    s = r.probs_to_segments(p, 32, 0.5, 100, 1200, 0)  # gap < 1200 -> merged
    assert len(s) == 1
    assert r.probs_to_segments([0, .9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 32, .5, 100, 100, 0) == []  # < min_speech
    s = r.probs_to_segments(p, 32, 0.5, 100, 300, 100)
    assert s[0] == (60, 580)
    assert len(r.grid_silero()) == 48


def test_metrics_and_latency():
    m = r.frame_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["f1"] == 0.5 and m["false_alarm_rate"] == 0.5
    ex = r.probs_to_segments_ex([0] * 5 + [0.9] * 10 + [0] * 20, 32, 0.5, 100, 300, 0)
    lat = r.endpoint_latencies([(160, 480)], ex)
    assert lat == [300]
    rows = r.eval_grid(r.grid_silero(), [{"probs": [0] * 5 + [.9] * 10 + [0] * 20,
                                          "truth_segs": [(160, 480)], "dur_ms": 1120, "cond": "clean"}], 32)
    assert len(rows) == 48 and max(x["f1"] for x in rows) > 0.9
