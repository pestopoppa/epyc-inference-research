import json
from dataclasses import FrozenInstanceError, asdict, replace

import pytest

from scripts.kernel_rnd.autokernel.cu_tuning_tree import (
    DEFAULT,
    MI210_TUNING_TREE,
    SCHEMA,
    TIMING_SCHEMA,
    TuningTree,
    TuningTreeDriftError,
    compare_graph_vs_eager,
    validate_tuning_entry,
)

TREE = MI210_TUNING_TREE
SHAPE = "m2_n124160_k2560"
SELECTION = TREE.lookup("gfx90a", 104, "lm_head", SHAPE)


@pytest.mark.parametrize("n", [248320, 124160])
@pytest.mark.parametrize("m", range(2, 17))
def test_exact_lm_head(m, n):
    selected = TREE.lookup("gfx90a", 104, "lm_head", f"m{m}_n{n}_k2560")
    row = selected.entry
    assert selected.selection_tier == "exact_cu"
    assert (row.m, row.n, row.k) == (m, n, 2560)
    assert (row.weight_load, row.register_transpose, row.num_stages) == ("LOAD_B_NK", True, 1)
    assert row.wavefront_size == 64
    assert row.lds_bytes <= 65536
    assert (row.kernel_variant, row.lowering) == (
        ("smw", "scalar_fma") if m <= 5 else ("smbm", "bf16_mfma_4x4x4")
    )


@pytest.mark.parametrize("m", [1, 5, 6, 16, 64])
def test_odd_n_exact_gate(m):
    selected = TREE.lookup("gfx90a", 104, "moe_gate", f"m{m}_n513_k2560")
    assert selected.selection_tier == "exact_cu"
    assert selected.entry.n == 513
    assert selected.entry.unaligned_tail_safe


@pytest.mark.parametrize("count", [64, 110])
def test_arch_fallback(count):
    selected = TREE.lookup("gfx90a", count, "lm_head", SHAPE)
    assert selected.selection_tier == "default_fallback"
    assert selected.entry.cu_count is None
    assert selected.entry.arch == "gfx90a"


def test_global_fallback_is_validated_against_target():
    row = replace(SELECTION.entry, arch=DEFAULT, cu_count=None)
    selected = TuningTree((row,)).lookup("gfx90a", 110, "lm_head", SHAPE)
    assert selected.selection_tier == "default_fallback"
    assert selected.entry == row
    tree = TuningTree((replace(row, wavefront_size=32),))
    with pytest.raises(TuningTreeDriftError, match="wave64"):
        tree.lookup("gfx90a", 110, "lm_head", SHAPE)


def test_exact_tier_does_not_fall_back_for_missing_shape():
    row = SELECTION.entry
    tree = TuningTree((replace(row, m=3), replace(row, cu_count=None)))
    with pytest.raises(KeyError):
        tree.lookup("gfx90a", 104, "lm_head", SHAPE)
    with pytest.raises(KeyError):
        TREE.lookup("gfx90a", 104, "lm_head", "m2_n124160_k2561")


@pytest.mark.parametrize(("changes", "message"), [
    ({"future_field": True}, "unknown keys"),
    ({"schema": "v2"}, "schema version"),
    ({"lds_bytes": 65537}, "LDS"),
    ({"wavefront_size": 32}, "wave64"),
    ({"num_stages": 0}, "positive integers"),
    ({"cu_count": True}, "invalid CU"),
    ({"lowering": "fp8_mfma"}, "native FP8 MFMA"),
    ({"precision": "fp8"}, "native FP8 MFMA"),
    ({"sha256": "0" * 64}, "sha256 mismatch"),
    ({"schema_fingerprint": "0" * 64}, "schema fingerprint mismatch"),
    ({"n": 513}, "tail-safe"),
])
def test_entry_drift(changes, message):
    with pytest.raises(TuningTreeDriftError, match=message):
        validate_tuning_entry(asdict(SELECTION.entry) | changes)


def test_required_key_and_duplicate_rows():
    row = asdict(SELECTION.entry)
    with pytest.raises(TuningTreeDriftError, match="duplicate tuning entry"):
        TuningTree.from_dict({"schema": SCHEMA, "entries": [row, row]})
    del row["k"]
    with pytest.raises(TuningTreeDriftError, match="missing keys"):
        validate_tuning_entry(row)


@pytest.mark.parametrize(("arch", "tier", "op"), [
    ("gfx942", "104cu", "lm_head"),
    ("gfx90a", "110cu", "lm_head"),
    ("gfx90a", "DEFAULT", "lm_head"),
    ("gfx90a", "104cu", "moe_gate"),
])
def test_directory_payload_mismatch(tmp_path, arch, tier, op):
    target = tmp_path / arch / tier / f"{op}.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(TuningTree((SELECTION.entry,)).to_dict()))
    with pytest.raises(TuningTreeDriftError, match="directory/payload mismatch"):
        TuningTree.load_directory(tmp_path)


def test_directory_and_registry_round_trip(tmp_path):
    TREE.save_directory(tmp_path)
    assert (tmp_path / "gfx90a/104cu/lm_head.json").is_file()
    assert (tmp_path / "gfx90a/DEFAULT/moe_gate.json").is_file()
    restored = TuningTree.load_directory(tmp_path)
    assert restored == TuningTree.from_dict(json.loads(json.dumps(TREE.to_dict()))) == TREE
    for row in TREE.entries:
        count = row.cu_count if row.cu_count is not None else 110
        assert restored.lookup(row.arch, count, row.op_family, row.shape_key).entry == row
    with pytest.raises(FrozenInstanceError):
        restored.entries[0].lds_bytes = 12


def test_directory_manifest_hash_drift(tmp_path):
    TREE.save_directory(tmp_path)
    target = tmp_path / "gfx90a/104cu/lm_head.json"
    payload = json.loads(target.read_text())
    payload["entries"][0]["lds_bytes"] = 64
    target.write_text(json.dumps(payload))
    with pytest.raises(TuningTreeDriftError, match="sha256 mismatch"):
        TuningTree.load_directory(tmp_path)


@pytest.mark.parametrize(("selection", "odd_n"), [
    (SELECTION, False),
    (TREE.lookup("gfx90a", 104, "moe_gate", "m3_n513_k2560"), True),
])
def test_abba_paired_launch_overhead_and_dispatch_metadata(selection, odd_n):
    # The median paired delta (4 us) differs from the marginal median difference (2 us).
    blocks = [[10, 5, 7, 10], [22, 18, 22, 22], [39, 29, 31, 41]]
    summary = compare_graph_vs_eager(blocks, selection=selection)
    assert summary.eager_median_us == 22
    assert summary.graph_median_us == 20
    assert summary.speedup == pytest.approx(1.1)
    assert summary.launch_overhead_delta_us == 4
    assert summary.verdict == "graph_faster"
    blocks[0][0] = 100
    receipt = json.loads(json.dumps(summary.to_dict()))
    assert receipt["schema"] == TIMING_SCHEMA
    assert receipt["abba_blocks_us"][0] == [10, 5, 7, 10]
    assert receipt["selection"]["selection_tier"] == "exact_cu"
    entry = receipt["selection"]["entry"]
    assert entry["unaligned_tail_safe"] is odd_n
    assert entry["m"] == (3 if odd_n else 2)


@pytest.mark.parametrize("blocks", [[], [[2, 1]], [[2, 0, 1, 2]], [[True, 1, 1, 2]], [[2, 1, float("nan"), 2]]])
def test_invalid_abba_samples(blocks):
    with pytest.raises(ValueError):
        compare_graph_vs_eager(blocks, selection=SELECTION)


@pytest.mark.parametrize(("block", "verdict"), [
    ([2, 3, 3, 2], "eager_faster"),
    ([2, 2, 2, 2], "tie"),
])
def test_abba_verdict(block, verdict):
    assert compare_graph_vs_eager([block], selection=SELECTION).verdict == verdict
