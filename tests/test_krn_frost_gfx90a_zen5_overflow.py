import importlib.util
import itertools
import json
import os
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts/benchmark/krn_frost_gfx90a_zen5_overflow.py"
_s = importlib.util.spec_from_file_location("krn_frost", _P)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)

GOOD = {
    "ggml/src/ggml-cuda/frost-gfx90a.h": "#define FROST3_FMT 160\n#define FROST4_FMT 161\n"
        "constexpr int LDS_BYTES = 65536; // vgpr <= 64\nuint16_t sign = s & 0x8000;\n",
    "ggml/src/ggml-cuda/moe-overflow-table.h": "atomicMin(&slot, e); // overflow list\n",
    "ggml/src/ggml-cuda/lora-routed-scale.h": "float lora_scales[expert]; // routed\n",
}


def mk(tmp_path, **drop):
    for rel, txt in GOOD.items():
        if rel in drop.values():
            continue
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
    return tmp_path


def test_guards():
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path("/mnt/raid0/llm/kernels/production/a")
    for p in (8070, 8083, 8198, 8102, 8099, 8000, 9000, 17999):
        with pytest.raises(m.SafetyError):
            m.assert_experimental_port(p)
    assert m.assert_experimental_port(18350) == 18350
    with pytest.raises(m.SafetyError):
        m.require_live_confirmation(False)


def test_symlink_guard(tmp_path, monkeypatch):
    prod = tmp_path / "production"
    (prod / "v").mkdir(parents=True)
    monkeypatch.setattr(m, "PRODUCTION_ROOT", str(prod))
    (tmp_path / "l").symlink_to(prod / "v")
    with pytest.raises(m.SafetyError):
        m.assert_experimental_path(tmp_path / "l")


def test_audit_pass_and_fail(tmp_path):
    r = m.audit_frost_tree(mk(tmp_path))
    assert r["pass"], r["failed"]
    t2 = tmp_path / "b"
    mk(t2, x="ggml/src/ggml-cuda/moe-overflow-table.h")
    r2 = m.audit_frost_tree(t2)
    assert not r2["pass"] and "atomicmin_reservation" in r2["failed"]
    assert not m.audit_frost_tree(tmp_path / "empty")["pass"]


def test_codebook_shape_and_nonlinear():
    cb = m.build_codebook(0)
    assert len(cb) == 16 and all(len(r) == 8 for r in cb)
    assert len(m.build_codebook(0, m.FMT_FROST3)) == 8
    assert m.build_codebook(0) != m.build_codebook(1)
    assert all(-127 <= v <= 127 for r in cb for v in r)
    with pytest.raises(ValueError):
        m.build_codebook(2)
    assert m.verify_codebook()["ok"]


def test_sign_bit_bank_selector():
    pos, neg = m.fp16_bits(0.25), m.fp16_bits(-0.25)
    assert m.select_bank(pos) == 0 and m.select_bank(neg) == 1
    a, b = m.decode_group(5, pos), m.decode_group(5, neg)
    assert a != b
    assert a == [v * 0.25 for v in m.build_codebook(0)[5]]
    assert b == [v * 0.25 for v in m.build_codebook(1)[5]]
    with pytest.raises(ValueError):
        m.decode_group(16, pos)
    with pytest.raises(ValueError):
        m.decode_group(8, pos, m.FMT_FROST3)


def test_overflow_collision_parity():
    r = m.overflow_parity(10, 4)
    assert r["ok"] and r["parity"] and r["forced_collisions"] == 6 and r["n_resident"] == 4


def test_atomicmin_order_independent():
    ids = [1, 5, 9, 2, 6]
    ref = m.reserve_slots(ids)["owner"]
    for perm in itertools.permutations(ids):
        assert m.reserve_slots(list(perm))["owner"] == ref
    assert ref[1] == 1 and ref[2] == 2


def test_tail_metrics_and_margin():
    lg = [3.0, 2.5, 1.0, 0.0, -1.0, -2.0]
    a = m.tail_metrics(lg, 3)
    assert abs(a["tail_mass"] + a["top_k_mass"] - 1.0) < 1e-12
    assert "margin_count" not in a
    b = m.tail_metrics(lg, 3, 1.0)
    assert b["margin_matches_probability_domain"] and b["margin_count"] == 2
    assert {k: b[k] for k in a} == a  # probability-domain metrics unchanged


def test_abba():
    b = [{"tok_s": 5.0, "tokens": "x"}]
    assert m.evaluate_abba(b, [{"tok_s": 6.0, "tokens": "x"}])["verdict"] == "GO"
    assert m.evaluate_abba(b, [{"tok_s": 4.0, "tokens": "x"}])["verdict"] == "NO-GO"
    assert m.evaluate_abba(b, [{"tok_s": 6.0, "tokens": "y"}])["verdict"] == "NO-GO"


def test_cli(tmp_path):
    out = tmp_path / "o.json"
    assert m.main(["--offline-preflight", "--llama-src", str(mk(tmp_path / "t")), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["gpu_used"] is False
    assert m.main(["--offline-preflight"]) == 0
    assert m.main(["--offline-preflight", "--llama-src", str(tmp_path / "none")]) == 1
    assert m.main(["--live", "--port", "18300"]) == 2
    assert m.main(["--live", "--confirm-mi210-unlocked", "--port", "9000"]) == 2


@pytest.mark.skipif(not os.environ.get("LLAMA_FROST_GPU_SRC"), reason="LLAMA_FROST_GPU_SRC unset")
def test_live_tree_audit():
    r = m.audit_frost_tree(os.environ["LLAMA_FROST_GPU_SRC"])
    assert r["pass"], r["failed"]
