import json
from hashlib import sha256

import pytest

from scripts.analysis import ds41f_nps4_oracle_ceiling as oracle


def test_exact_bounds_and_placement():
    assert oracle.EXPERT_BYTES == 18_800_640
    for row in oracle.analytical_table():
        width = row["width"]
        identical = row["cases"]["identical_routes"]
        disjoint = row["cases"]["maximal_union"]
        assert identical["routed_bytes"] == 4_512_153_600
        assert disjoint["routed_bytes"] == width * identical["routed_bytes"]
        for n in (1, 2, 4):
            placement = disjoint["placements"][str(n)]
            assert sum(placement["bytes_by_node"]) == disjoint["routed_bytes"]
            assert placement["ceiling_tok_s"] == round(
                n * oracle.NODE_BPS / identical["routed_bytes"], 6
            )


def test_replay_never_crosses_samples_or_counts_tail():
    base = (frozenset(range(6)),) * 40
    shifted = (frozenset(range(3, 9)),) * 40
    rows = oracle.replay_table([[base, shifted, base], [shifted]])
    one, two, four, eight = rows
    assert one["total_routed_bytes"] == 4 * 240 * oracle.EXPERT_BYTES
    assert two["min_layer_expert_union"] == 360
    assert two["total_routed_bytes"] == 360 * oracle.EXPERT_BYTES
    assert two["tokens"] == two["discarded_tail_tokens"] == 2
    assert four["ceiling_tok_s"]["2"] is None
    assert eight["discarded_tail_tokens"] == 4


def test_trace_reader_prefill_filter_and_integrity(tmp_path):
    ids = oracle.ROUTE.pack(*(list(range(6)) * 40)) * 2
    rows = oracle.ROW.pack(0, 0, 0, 1, 0, 255) + oracle.ROW.pack(0, 1, 1, 1, 1, 255)
    (tmp_path / "routing_trace.ids.i16").write_bytes(ids)
    (tmp_path / "routing_trace.rows.bin").write_bytes(rows)
    manifest = {
        "schema": "epyc.moe.routing_trace.v1", "arch": "deepseek41",
        "model": next(name for name, tag in oracle.TRACE_MODEL.items() if tag == "DS41F-1214"),
        "layers": [
            {"layer": i, "n_experts": 384, "top_k": 6, "id_dtype": "int16"}
            for i in range(40)
        ],
        "ids": {"dtype": "int16", "sha256": sha256(ids).hexdigest()},
        "rows_sha256": sha256(rows).hexdigest(),
    }
    (tmp_path / "routing_trace.json").write_text(json.dumps(manifest))
    model, _, samples = oracle.read_trace(tmp_path)
    assert model == "DS41F-1214"
    assert samples == [[(frozenset(range(6)),) * 40]]
    (tmp_path / "routing_trace.ids.i16").write_bytes(ids[:-1])
    with pytest.raises(ValueError, match="digest mismatch"):
        oracle.read_trace(tmp_path)


def test_p05_counts_bursts_stalls_and_boundaries():
    sec = oracle.SECOND_NS
    start = 10
    result = oracle.decode_p05(
        start, start + 3 * sec + 7,
        [(start, 4), (start + sec, 2), (start + sec, 1), (start + 3 * sec, 8)],
        truncated=True,
    )
    assert result == {
        "window_tok_s": [4, 3, 0], "p05_tok_s": 0, "partial_tail_ns": 7,
        "partial_tail_tokens": 8, "truncated": True,
    }


def test_p05_nearest_rank_and_short_observation():
    sec = oracle.SECOND_NS
    events = [(i * sec, i) for i in range(1, 21)]
    assert oracle.decode_p05(0, 21 * sec, events)["p05_tok_s"] == 1
    assert oracle.decode_p05(0, sec - 1, [])["p05_tok_s"] is None


@pytest.mark.parametrize("commits", [[(1, 0)], [(4, 1), (3, 1)], [(5, 1)], [(-1, 1)]])
def test_p05_rejects_invalid_events(commits):
    with pytest.raises(ValueError, match="commit"):
        oracle.decode_p05(0, 5, commits)


@pytest.fixture
def arms():
    trial = oracle.Trial
    return {
        "standalone": {"a": trial(100, True), "b": trial(100, True)},
        "random": {"a": trial(100, False), "b": trial(100, True)},
        "contiguous": {"a": trial(100, True), "b": trial(100, False)},
        "same_state": {"a": trial(200, True, "a"), "b": trial(200, True, "b")},
        "swapped_state": {"a": trial(200, False, "b"), "b": trial(200, False, "a")},
    }


def test_matched_read_requires_both_baselines(arms):
    assert oracle.check_controls(arms)["passes_screen"]
    arms["contiguous"]["b"] = oracle.Trial(100, True)
    assert not oracle.check_controls(arms)["passes_screen"]


def test_matched_read_rejects_aggregate_only_match(arms):
    arms["random"] = {"a": oracle.Trial(99, False), "b": oracle.Trial(101, False)}
    result = oracle.check_controls(arms)
    assert not result["passes_screen"]
    assert result["byte_mismatches"]["random"] == 2
    assert oracle.check_controls(arms, byte_tolerance=1)["passes_screen"]


def test_swapped_state_detects_shortcut_and_rejects_same_donor(arms):
    arms["standalone"]["b"] = oracle.Trial(100, False)
    result = oracle.check_controls(arms)
    assert result["state_shortcut_detected"]
    assert not result["passes_screen"]
    arms["swapped_state"]["a"] = oracle.Trial(200, False, "a")
    with pytest.raises(ValueError, match="derangement"):
        oracle.check_controls(arms)


def test_controls_keep_paired_denominator(arms):
    del arms["random"]["b"]
    with pytest.raises(ValueError, match="held-out cases"):
        oracle.check_controls(arms)
