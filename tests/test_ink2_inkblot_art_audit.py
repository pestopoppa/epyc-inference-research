import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import ink2_inkblot_art_audit as m  # noqa: E402


def test_self_test_passes():
    assert m.self_test()["pass"]


def test_dry_run_cli(capsys):
    assert m.main(["--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["dry_run"] is True


def test_parse_roundtrip(tmp_path):
    p = tmp_path / "x.gguf"
    m.write_synthetic_gguf(p, [("blk.3.w", [4], "F32", bytes(16))], {"k": "v"})
    g = m.parse_gguf(p)
    assert g["tensors"][0]["name"] == "blk.3.w" and g["metadata"]["k"] == "v"


def test_bad_magic(tmp_path):
    p = tmp_path / "x.gguf"
    p.write_bytes(b"NOPE" + bytes(32))
    try:
        m.parse_gguf(p)
    except m.GGUFError:
        return
    raise AssertionError


def test_type_exception_and_verify(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    raw = bytes(18)
    m.write_synthetic_gguf(a, [("t", [32], "IQ4_NL", raw)])
    m.write_synthetic_gguf(b, [("t", [32], "Q4_0", raw)])
    au = m.audit_pair(a, b)
    assert au["classification_counts"] == {"type_exception": 1}
    assert not m.verify_pair(au, expected=1)["matched"]


def test_concentration():
    c = m.concentration([{"name": "blk.0.a", "sq_delta": 3.0}, {"name": "blk.1.a", "sq_delta": 1.0}])
    assert c["top1_share"] == 0.75


def test_build_commands_iq4nl():
    cmds = m.build_commands("B", "I", "O", "conv.py", "quant")
    assert len(cmds) == 4 and all("IQ4_NL" in c for c in cmds[1::2])


def test_prep_json_absent(tmp_path):
    out = tmp_path / "o.json"
    assert m.main(["--base-dir", "/nonexistent/a", "--inkblot-dir", "/nonexistent/b", "--output", str(out)]) == 0
    assert json.loads(out.read_text())["WEIGHTS_STATUS"] == "WEIGHTS_ABSENT_ON_DISK_NO_AUDIT_RUN"
