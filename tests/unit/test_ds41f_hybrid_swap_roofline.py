import importlib.util
import json
import math
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[2] / "scripts/benchmark/ds41f_hybrid_swap_roofline.py"
_s = importlib.util.spec_from_file_location("ds41f_rl", _P)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)

G = m.GIB


def fake_sizes(layers=10, dense=1 * G, exp=10 * G):
    s = {"token_embd.weight": G}
    for i in range(layers):
        s[f"blk.{i}.attn_q.weight"] = dense
        s[f"blk.{i}.ffn_up_exps.weight"] = exp
    return s


def test_refuses_96t_and_node01():
    with pytest.raises(m.CoolingSafetyError):
        m.check_cooling_safety(96, "0-95")
    with pytest.raises(m.CoolingSafetyError):
        m.check_cooling_safety(48, "0-47")
    assert m.main(["--dry-run", "--threads", "96"]) == 2


def test_override_warns():
    w = m.check_cooling_safety(96, "0-95", unsafe=True)
    assert "WARNING" in w[0]


def test_valid_pinning():
    assert m.check_cooling_safety(48, "48-95") == []
    c = m.build_command("arm_cpu48", "x.gguf", 48, "48-95",
                        m.plan_offload({}, 0), "layer", 1024, False)
    assert c["env"]["HIP_VISIBLE_DEVICES"] == "-1"
    assert "--cpunodebind=2,3" in c["argv"] and "-ngl" in c["argv"]


def test_vram_budget_1x_2x():
    s = fake_sizes()  # 110 GiB layers + 1 GiB embd
    p1 = m.plan_offload(s, 1, 60)
    p2 = m.plan_offload(s, 2, 60)
    assert p1["gpu_bytes"] <= 60 * G and p2["gpu_bytes"] <= 120 * G
    assert p1["ngl"] == 10 and len(p1["expert_layers_on_gpu"]) == 5
    assert p1["ot_overrides"]
    assert p2["gpu_bytes"] > p1["gpu_bytes"]
    assert len(p2["expert_layers_on_gpu"]) == 10 and p2["ot_overrides"] == []
    assert m.plan_offload(s, 0)["ngl"] == 0


def test_break_even():
    assert m.break_even_calls(100, 10, 5) == 20
    assert m.break_even_ceil(100, 10, 3) == 15
    assert math.isinf(m.break_even_calls(100, 5, 5))
    assert m.break_even_ceil(100, 5, 6) is None
    assert m.break_even_calls(0, 5, 6) == 0


def test_dry_run_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(m, "read_tensor_sizes", lambda d: fake_sizes())
    out = tmp_path / "p.json"
    rc = m.main(["--dry-run", "--out", str(out), "--swap-cost-s", "300",
                 "--t-cpu-s", "20", "--t-hyb-s", "10"])
    assert rc == 0
    d = json.loads(out.read_text())
    assert d["schema"] == "epyc.ds41f_hybrid_swap_roofline.v1"
    assert d["kind"] == "dry_run_plan" and d["measured_tok_s"] is None
    assert set(d["arms"]) == set(m.ARMS)
    assert all(a["measured"] is None for a in d["arms"].values())
    assert d["break_even"]["n_star"] == 30
