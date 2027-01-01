import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import spec_json_ngram_suffix_qkv_rot as m  # noqa: E402


@pytest.mark.parametrize("s", ['a"b', "x\\y", "l1\nl2\t", "é✓", "\\n literal"])
def test_escape_roundtrip_and_atomic_tokens(s):
    esc = m.json_escape(s)
    assert m.json_unescape(esc) == s
    assert "".join(m.tokenize_escaped(esc)) == esc
    assert "".join(m.normalize_tokens(m.tokenize_escaped(esc))) == s


def test_unicode_escape_is_single_token():
    assert m.tokenize_escaped("\\u00e9")== ["\\u00e9"]
    assert m.tokenize_escaped("\\\\n") == ["\\\\", "n"]


def test_foreign_tag_rejected():
    t = m.ShadowTable(cap_bytes=4096 * 8, tagged=True, slot_id=0)
    t.insert(["a", "b", "c"], "X", slot_id=1)
    assert t.lookup(["a", "b", "c"]) is None
    t.insert(["a", "b", "c"], "Y", slot_id=0)
    assert t.lookup(["a", "b", "c"]) == "Y"
    u = m.ShadowTable(cap_bytes=4096 * 8, tagged=False, slot_id=0)
    u.insert(["a", "b", "c"], "X", slot_id=1)
    assert u.lookup(["a", "b", "c"]) == "X"


def test_collision_tag_mismatch_ends_chain():
    t = m.ShadowTable(cap_bytes=64, tagged=True)  # 8 slots -> collisions
    for i in range(200):
        t.insert([str(i), "p", "q"], f"v{i}")
    for i in range(200):
        r = t.lookup([str(i), "p", "q"])
        assert r is None or r == f"v{i}"
    assert t.foreign_rejects > 0


def test_cap_enforced():
    with pytest.raises(ValueError):
        m.ShadowTable(cap_bytes=m.CAP_BYTES + 1)
    t = m.ShadowTable()
    assert t.n_slots * t.bytes_per == m.CAP_BYTES
    t.insert(["a"], "b")
    assert t.resident_bytes() == m.PAGE <= m.CAP_BYTES
    assert m.multi_slot_cap(4) == 64 * m.MIB


def test_positional_vs_shadow_index():
    h = list("abcdXYZ") + list("qqabcd")
    assert m.positional_suffix(h, k=4) == ["X", "Y", "Z", "q", "q", "a", "b", "c"]
    esc = ["x", "\\n", "y", "z", "x", "\\n"]
    assert m.shadow_index_draft(esc, k=2, max_draft=3) == ["y", "z", "x"]
    assert m.text_space_draft(esc, k=2, max_draft=3) == ["y", "z", "x"]


def test_rotation_mismatch_vs_aligned():
    for f in ("q8_0", "q4_0"):
        assert m.rotation_case(f, True, 0)["consistent"]
        assert not m.rotation_case(f, False, 0)["consistent"]
        assert not m.rotation_case(f, True, 1)["consistent"]
    assert m.rotation_case("q4_0", True)["rel_err"] > m.rotation_case("q8_0", True)["rel_err"]


def test_receipt_schema(tmp_path):
    out = tmp_path / "r.json"
    assert m.main(["--out", str(out), "--llama-cpp", str(tmp_path / "none")]) == 0
    r = json.loads(out.read_text())
    assert r["trace_provenance"] and r["simulation"]["cap_ok"]
    assert r["rotation_audit"]["static"]["available"] is False
    assert r["gates"]["M3_qkv_rotation_consistency"] == "HOLD"
    for k in ("M3_ngram_mod_tagged_16MiB", "M3_suffix_drafting"):
        assert r["gates"][k] in ("GO", "DROP", "HOLD")
