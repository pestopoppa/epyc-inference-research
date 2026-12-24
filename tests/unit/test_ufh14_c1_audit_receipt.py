import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
M = json.loads((ROOT / "data/ufh14-c1-holistic-audit-20261224/UFH14_C1_MATRIX.json").read_text())
ROLES = {"frontdoor", "coder_escalation", "architect_general", "worker_fast", "embedder"}
DIMS = {"routing", "admission", "compaction", "caching", "telemetry", "per_model_parameters"}


def _cites():
    for r in M["roles"].values():
        yield from r["cites"]
    for d in M["dimensions"].values():
        yield d["cite"]
    for f in M["fixes"]:
        yield from f["cites"]


def test_schema_and_coverage():
    assert M["task"] == "UFH14-C1" and M["schema_version"] == 1
    assert set(M["roles"]) == ROLES
    assert set(M["dimensions"]) == DIMS
    assert M["delete_lens"] and M["follow_ups"]


def test_422_preserved():
    p = M["passthrough_422"]
    assert p["preserved"] is True and p["decision"] == "keep_422_by_design"


def test_cited_paths_exist():
    repo = Path(M["orchestrator_repo"])
    if not repo.exists():
        import pytest
        pytest.skip("orchestrator repo unavailable")
    for c in _cites():
        assert c["line"] > 0 and c["commit"]
        assert (repo / c["file"]).is_file(), c["file"]
