import pytest

from scripts.kernel_rnd.autokernel import akx_gridorder_gqa_skewed_moe as m


def test_pitch_shapes():
    s = m.pitch_shapes()
    ns = {(x["N"], x["pitch"]) for x in s}
    assert {(4096, 4096), (4096, 4112), (16384, 16400), (5120, 5120), (5376, 5376), (4096, 4097)} <= ns


def test_vec16():
    assert m.vec16_ok(4096, 4112)
    assert not m.vec16_ok(4096, 4097)
    assert not m.vec16_ok(4096, 4096, base_addr=8)


@pytest.mark.parametrize("o", m.GRID_ORDERS)
def test_grid_bijective(o):
    pairs = {m.grid_index(o, t, 3, 5) for t in range(15)}
    assert len(pairs) == 15


def test_grid_orders_differ_and_bad():
    assert m.grid_index("column_fastest", 1, 3, 5) == (0, 1)
    assert m.grid_index("row_fastest_legacy", 1, 3, 5) == (1, 0)
    with pytest.raises(ValueError):
        m.grid_index("x", 0, 1, 1)


def test_plan():
    p = m.grid_order_plan(m.pitch_shapes()[1])
    assert p["bijective"] and p["vec16_gate"] and p["schedule"] == ["A", "B", "B", "A"]
    assert not m.grid_order_plan(m.pitch_shapes()[-1])["vec16_gate"]


def test_lds_budget():
    assert all(r["verdict"]["ok"] for r in m.stage_sweep())
    assert m.check_stage_config({"arch": "gfx90a", "tile": 1, "split": 1, "v_layout": "r",
                                 "reduction_order": "t", "stages": 4, "block": 128, "head_dim": 128})["reasons"] == ["lds_over_64KiB"]


@pytest.mark.parametrize("kw,reason", [({"arch": "gfx942"}, "non_gfx90a"), ({"op": "WGMMA"}, "banned_wgmma"),
                                       ({"op": "fp8"}, "banned_fp8"), ({"op": "tma"}, "banned_tma"),
                                       ({"op": "pdl"}, "banned_pdl"), ({"split": None}, "missing_split"),
                                       ({"stages": 5}, "stages_out_of_range")])
def test_rejects(kw, reason):
    cfg = {"arch": "gfx90a", "tile": 1, "split": 1, "v_layout": "r", "reduction_order": "t", "stages": 1, **kw}
    assert reason in m.check_stage_config(cfg)["reasons"]


def test_routes():
    u = m.uniform_routes(4, 8)
    assert sum(u) == 4 * 8 * 8 and max(u) - min(u) <= 1
    z = m.zipf_routes(4, 8)
    assert sum(z) == 256 and max(z) > 2 * (sum(z) / len(z))
    assert z == m.zipf_routes(4, 8)


def test_m_tile():
    assert m.select_m_tile([0, 0]) == 0
    assert m.select_m_tile([4, 6]) == 16
    assert m.select_m_tile([100, 90]) == 128


def test_m0_before_alignment():
    assert m.moe_dispatch(0, ptr_align=3)["action"] == "noop"
    with pytest.raises(ValueError):
        m.moe_dispatch(4, ptr_align=3)


def test_key_shape_only():
    assert m.dispatch_key(8, 1, 2, 64, 8, 3.0) == m.dispatch_key(8, 1, 2, 64, 8, 3.0)
    assert m.dispatch_key(0, 1, 2, 64, 8, 3.0)[-1] == 0


def test_replays_cover():
    r = m.verify_replays()
    assert len(r) == 5 * 2 * 2
    assert {x["B"] for x in r} == {1, 2, 4, 8, 16}
