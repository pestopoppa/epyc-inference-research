import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import kpf_dasc_int8_ckpt_sim as m  # noqa: E402


def test_bf16_round():
    assert m.bf16_round(1.0) == 1.0
    assert abs(m.bf16_round(1.00390625 + 1e-6) - 1.0078125) < 1e-9 or m.bf16_round(1.001) in (1.0, 1.0078125)


def test_int8_row_error_bounded():
    row = [0.5, -1.0, 0.25, 0.0]
    out = m.int8_roundtrip([row])[0]
    assert max(abs(a - b) for a, b in zip(row, out)) <= 1.0 / 127 / 2 + 1e-9


def test_ckpt_bytes_ordering():
    f, b, i = (m.ckpt_bytes(x, 2, 2, 16, 16) for x in ("fp32", "bf16", "int8"))
    assert f == 2 * b and i < b


def test_dasc_cap():
    assert m.dasc_kept(512) == 64 and m.dasc_kept(10) == 10


def test_footprint_gate_short_ctx_fails():
    sh = {"layers": 4, "heads": 4, "k_dim": 16, "v_dim": 16}
    g = m.footprint_gate(m.footprint("bf16", ctx_tokens=64 * 8, **sh), m.footprint("int8", ctx_tokens=64 * 8, **sh))
    assert not g["int8_pass"]  # ctx below window: only encoding ratio (~3.9x)


def test_footprint_gate_long_ctx_passes():
    sh = {"layers": 4, "heads": 4, "k_dim": 16, "v_dim": 16}
    g = m.footprint_gate(m.footprint("bf16", ctx_tokens=32768, **sh), m.footprint("int8", ctx_tokens=32768, **sh))
    assert g["bf16_pass"] and g["int8_pass"]


def test_decision_rule():
    assert m.decide(0.004)["decision"] == "DASC_INT8_PROCEED"
    assert m.decide(0.005)["decision"] == "DASC_INT8_PROCEED"
    assert m.decide(0.0051)["decision"] == "WEAVE_ESCALATE"
    assert m.decide(0.0, footprint_ok=False)["decision"] == "FOOTPRINT_GATE_FAIL"


def test_kld_deterministic_and_16_chunks():
    a, b = m.simulate_kld("int8", seed=3), m.simulate_kld("int8", seed=3)
    assert a == b and len(a["per_chunk_kld"]) == 16 and a["mean_kld"] >= 0
    assert m.simulate_kld("bf16")["mean_kld"] <= m.simulate_kld("int8")["mean_kld"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    out = tmp_path / "o.json"
    assert m.main(["--dry-run", "--output", str(out)]) == 0
    assert not out.exists() and "proxy_decision" in capsys.readouterr().out


def test_output_json(tmp_path):
    out = tmp_path / "o.json"
    m.main(["--output", str(out)])
    d = json.loads(out.read_text())
    assert d["authoritative"] is False and d["w_max"] == 64
