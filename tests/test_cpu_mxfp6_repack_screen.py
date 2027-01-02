import importlib.util
import json
import math
import pathlib
import random
import subprocess
import sys

P = pathlib.Path(__file__).resolve().parents[1] / "scripts/benchmarks/cpu_mxfp6_repack_mmvq_screen.py"
spec = importlib.util.spec_from_file_location("mx", P)
mx = importlib.util.module_from_spec(spec)
sys.modules["mx"] = mx
spec.loader.exec_module(mx)


def q(vals):
    return mx.quantize_mxfp6_e2m3_block(vals)


def test_layout_and_scale_pick():
    b = q([7.5] + [0.0] * 31)
    assert len(b) == 25 and b[0] == 127
    assert mx.dequantize_mxfp6_e2m3_block(b)[0] == 7.5
    assert q([15.0] + [0.0] * 31)[0] == 128


def test_exact_values_and_ties_even():
    assert len(mx.E2M3_MAG) == 32 and mx.E2M3_MAG[31] == 7.5 and mx.E2M3_MAG[8] == 1.0
    d = mx.dequantize_mxfp6_e2m3_block(q([7.5, 0.5, -1.125, 1.0625] + [0.0] * 28))
    assert d[:3] == [7.5, 0.5, -1.125]
    assert d[3] == 1.0  # tie between 1.0 (code 8) and 1.125 (code 9) -> even
    d = mx.dequantize_mxfp6_e2m3_block(q([7.5, 1.1875] + [0.0] * 30))
    assert d[1] == 1.25  # tie between 9 and 10 -> even (10)


def test_positive_zero_and_clamp():
    b = q([7.5, -0.01, -0.0] + [0.0] * 29)
    codes = mx._unpack_codes(b[1:])
    assert codes[1] == 0 and codes[2] == 0
    b = q([7.5, -7.5] + [0.0] * 30)
    assert mx.dequantize_mxfp6_e2m3_block(b)[1] == -7.5


def test_scale_extremes():
    for e in (0, 1, 127, 254):
        vals = [math.ldexp(7.5, e - 127)] + [0.0] * 31
        b = q(vals)
        assert b[0] == e
        assert mx.dequantize_mxfp6_e2m3_block(b)[0] == vals[0]
    assert q([1e300] + [0.0] * 31)[0] == 254
    assert q([1e-300] + [0.0] * 31)[0] == 0
    assert mx.e8m0_to_float(0) == math.ldexp(1.0, -127)


def test_nan_inf_sentinel():
    for bad in (math.nan, math.inf, -math.inf):
        b = q([1.0, bad] + [1.0] * 30)
        assert b == bytes([0xFF]) + bytes(24)
        assert all(math.isnan(x) for x in mx.dequantize_mxfp6_e2m3_block(b))
        assert math.isnan(mx.dot_mxfp6_q8_0(b, [1] * 32, 1.0))


def _blocks():
    rnd = random.Random(1)
    bl = [q([rnd.gauss(0, 10 ** rnd.uniform(-3, 3)) for _ in range(32)]) for _ in range(16)]
    bl[3] = q([math.nan] * 32)
    bl[9] = q([math.inf] + [0.0] * 31)
    return bl


def test_repack_bijection():
    bl = _blocks()
    assert len({b[0] for b in bl}) >= 4
    p = mx.repack_mxfp6_two_plane_8x8(bl)
    assert len(p) == len(bl) * 25
    assert mx.unrepack_mxfp6_two_plane_8x8(p, len(bl)) == bl
    assert p[3] == 0xFF and p != b"".join(bl)
    rnd = random.Random(2)
    raw = [bytes(rnd.randrange(256) for _ in range(25)) for _ in range(8)]
    assert mx.unrepack_mxfp6_two_plane_8x8(mx.repack_mxfp6_two_plane_8x8(raw), 8) == raw


def test_q8_dot_exact():
    rnd = random.Random(3)
    for _ in range(20):
        b = q([rnd.uniform(-9, 9) for _ in range(32)])
        qv = [rnd.randrange(-128, 128) for _ in range(32)]
        ref = sum(x * y for x, y in zip(mx.dequantize_mxfp6_e2m3_block(b), qv)) * 0.25
        assert mx.dot_mxfp6_q8_0(b, qv, 0.25) == ref


def test_mi210_screen():
    r = mx.screen_mi210_mxfp6_mmvq_feasibility()
    b = r["bpw"]
    assert b["Q4_K_M"] < b["MXFP6_E2M3"] < b["Q6_K"] < b["Q8_0"]
    assert r["unaligned_load_penalty"] > 1.0
    assert r["verdict"] in ("HOLD_ANALYTICAL_ONLY", "GO_EXPERIMENTAL_HIP")
    assert r["verdict"] == "HOLD_ANALYTICAL_ONLY"
    assert r["prefill_dequant_penalty"]["ratio"] > 1.0
    c = r["shapes"][0]["ceiling_tok_s"]
    assert c["Q4_K_M"] > c["MXFP6_E2M3"] > c["Q6_K"] > c["Q8_0"]


def _rows(rep_tg=12.0):
    return [
        {"quant": "MXFP6_E2M3", "repacked": False, "pp512": 100, "tg128": 8.0, "kld": 0.01},
        {"quant": "MXFP6_E2M3", "repacked": True, "pp512": 150, "tg128": rep_tg, "kld": 0.01},
        {"quant": "Q4_K_M", "pp512": 200, "tg128": 14.0, "kld": 0.03},
        {"quant": "Q6_K", "pp512": 120, "tg128": 10.0, "kld": 0.008},
        {"quant": "Q8_0", "pp512": 110, "tg128": 9.0, "kld": 0.001},
    ]


def test_ladder_plan_and_eval():
    plan = mx.build_cool48t_mxfp6_ladder_plan()
    assert len(plan["commands"]) == 5
    assert all("taskset -c 48-95" in c["bench"] for c in plan["commands"])
    assert plan == mx.build_cool48t_mxfp6_ladder_plan()
    ev = mx.evaluate_mxfp6_ladder_receipt(_rows())
    assert ev["repack_speedup_tg128"] == 1.5 and ev["kld_vs_q4km"] < 0
    assert ev["verdict"] == "PROMOTE"
    assert mx.evaluate_mxfp6_ladder_receipt(_rows(8.0))["verdict"] == "HOLD"
    assert mx.evaluate_mxfp6_ladder_receipt([])["verdict"] == "INCOMPLETE"


def test_cli_dry_run():
    out = subprocess.run([sys.executable, str(P), "--dry-run"], capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    assert j["receipt_dir"] == "data/s2_v152_mxfp6_screen_20270102/"
    assert j["mi210_screen"]["verdict"] == "HOLD_ANALYTICAL_ONLY"
    out2 = subprocess.run([sys.executable, str(P), "--dry-run"], capture_output=True, text=True, check=True).stdout
    assert out == out2
