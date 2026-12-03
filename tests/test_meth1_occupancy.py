"""METH-1 occupancy census from synthetic producer data."""
import argparse
import json
from pathlib import Path

import pytest

from scripts.kernel_rnd.autokernel import bnsig_planner as planner
from scripts.kernel_rnd.autokernel import profile_report as report


FIXTURE = Path(__file__).resolve().parents[1] / "data/c26-campaign-20261130/METH1-OCCUPANCY-CENSUS-FIXTURE.json"


def sample_dump():
    return {"total_wall_us": 100, "nodes": [
        {"op": "balanced", "wall_us": 40, "active_threads": 48, "team_threads": 48, "dead_pct": 0},
        {"op": "single_task", "wall_us": 20, "per_thread_us": [1.0] + [0.0] * 47, "dead_pct": 0},
        {"op": "legacy", "wall_us": 10, "dead_pct": 0},
    ]}


def test_census_ranks_single_task_and_preserves_legacy():
    rows = report.cpu_occupancy_report(sample_dump())["nodes"]
    assert [r["op"] for r in rows] == ["single_task", "balanced", "legacy"]
    assert rows[0]["occupancy"] == pytest.approx(1 / 48)
    assert rows[0]["occupancy_loss_pct"] == pytest.approx(20 * 47 / 48)
    assert rows[1]["occupancy"] == 1
    assert rows[1]["occupancy_loss_pct"] == 0
    assert rows[2]["occupancy"] is None and rows[2]["occupancy_loss_pct"] is None


def test_invalid_or_missing_data_is_unknown():
    for node in ({}, {"per_thread_us": []}, {"active_threads": 49, "team_threads": 48},
                 {"active_threads": 1, "team_threads": 0}):
        assert report.compute_node_occupancy(node) == {"occupancy": None, "occupancy_loss_pct": None}
    assert report.compute_node_occupancy({"active_threads": 1, "team_threads": 2}) == {
        "occupancy": 0.5, "occupancy_loss_pct": None}


def test_planner_reads_and_ranks_fixture(tmp_path):
    data = report.cpu_occupancy_report(sample_dump())
    data["nodes"].reverse()
    path = tmp_path / "census.json"
    path.write_text(json.dumps(data))
    view = planner.context_entry(argparse.Namespace(signature_prune="advisory", signature_census=path), cpu=True)[planner.CONTEXT_KEY]
    assert [r["op"] for r in view["cpu_occupancy"]] == ["single_task", "balanced"]
    assert "19.58%" in "\n".join(planner.render(view))


def test_checked_in_fixture_matches_report():
    assert json.loads(FIXTURE.read_text()) == report.cpu_occupancy_report(sample_dump())


def test_ggml_cpu_prof_parser_preserves_occupancy_end_to_end():
    from scripts.kernel_rnd.autokernel.loop import node_profile as np_

    base = {"schema": np_.NODE_DUMP_SCHEMA, "graph_evals_accumulated": 1, "n_nodes": 2,
            "n_threads": 48, "total_wall_us": 100, "total_compute_us": 90}
    occ = {"active_threads": 1, "team_threads": 48, "occ_pct": 100 / 48, "occ_loss_pct": 20 * 47 / 48}
    dump = dict(base, ops=[
        {"op": "MUL_MAT", "count": 1, "compute_us": 60, "wall_us": 60,
         "active_threads": 48, "team_threads": 48, "occ_pct": 100.0, "occ_loss_pct": 0.0},
        {"op": "ARGSORT", "count": 1, "compute_us": 20, "wall_us": 20, **occ}])
    parsed = np_.parse_node_dump(json.dumps(dump))
    by_op = {r["op"]: r for r in parsed["ops"]}
    assert {k: by_op["ARGSORT"][k] for k in occ} == occ
    census = parsed["occupancy"]["nodes"]
    assert census[0]["op"] == "ARGSORT"
    assert census[0]["occupancy"] == pytest.approx(1 / 48)
    assert census[0]["occupancy_loss_pct"] == pytest.approx(20 * 47 / 48)
    legacy = np_.parse_node_dump(json.dumps(dict(base, ops=[
        {"op": "MUL_MAT", "count": 1, "compute_us": 60, "wall_us": 60}])))
    assert "occupancy" not in legacy and "active_threads" not in legacy["ops"][0]
