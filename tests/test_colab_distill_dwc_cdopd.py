import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
sys.path.insert(0, str(HERE))
import colab_common as cc  # noqa: E402
import colab_distill_dwc_cdopd as d  # noqa: E402
import validate_colab_package as v  # noqa: E402

GOOD = {
    "teacher_context": "external",
    "hard_tier": {"len_ratio": 0.95, "acc_delta": 0.0},
    "jailbreak_delta": 0.0,
    "seeds": [{"seed": s, "heldout": True, "len_ratio": 0.9, "acc_delta": 0.0, "jailbreak_delta": 0.0}
              for s in (1, 2, 3)],
}


def manifest():
    return json.loads(d.MANIFEST.read_text())


def make_traces(tmp_path, post_swap=True, teacher="Qwen/Qwen4-35B-A3B", sha=None):
    f = tmp_path / "t.jsonl"
    f.write_text("trace")
    entry = {"path": "t.jsonl", "sha256": sha or hashlib.sha256(b"trace").hexdigest(),
             "teacher_id": teacher, "post_swap": post_swap}
    man = tmp_path / "m.json"
    man.write_text(json.dumps({"traces": [entry]}))
    return man


def test_manifest_schema_valid():
    assert v.validate_manifest(manifest()) == []
    assert v.validate_script(HERE / "colab_distill_dwc_cdopd.py") == []


@pytest.mark.parametrize("g,spent,smoke,ok", [
    (2, 0, True, True), (2.1, 0, True, False), (10, 14, False, True), (10.5, 14, False, False),
    (0, 0, False, False), (float("nan"), 0, False, False), (1, -1, False, False)])
def test_budget(g, spent, smoke, ok):
    if ok:
        d.validate_budget(g, spent, smoke=smoke)
    else:
        with pytest.raises(cc.GateError):
            d.validate_budget(g, spent, smoke=smoke)


def test_cap_range():
    d.validate_budget(1, cap=12)
    for cap in (11, 25):
        with pytest.raises(cc.GateError):
            d.validate_budget(1, cap=cap)
    with pytest.raises(cc.GateError):
        d.validate_budget(1, spent=12, cap=12)


def test_student_spec():
    for s in ("Qwen/Qwen4-1.7B", "Qwen/Qwen4-4B"):
        d.check_student(s)
    for s in ("Qwen/Qwen4-35B-A3B", "Qwen/Qwen4-8B", "Qwen/Qwen4-0.6B", "meta/Llama-3B"):
        with pytest.raises(cc.GateError):
            d.check_student(s)


def test_gates_all_pass():
    g = d.eval_gates(GOOD)
    assert set(g) == set(d.GATES) and d.verdict(g) == "GO"


@pytest.mark.parametrize("mut,gate", [
    (lambda r: r.update(teacher_context="own_rollout"), "G1"),
    (lambda r: r["hard_tier"].update(len_ratio=0.3), "G2"),
    (lambda r: r["hard_tier"].update(acc_delta=-0.1), "G3"),
    (lambda r: r.update(jailbreak_delta=0.2), "G4"),
    (lambda r: r.update(seeds=r["seeds"][:2]), "G5"),
    (lambda r: r["seeds"][0].update(acc_delta=-0.5), "G6"),
])
def test_gate_failures(mut, gate):
    r = json.loads(json.dumps(GOOD))
    mut(r)
    g = d.eval_gates(r)
    assert g[gate] == "FAIL" and d.verdict(g) == "DROP"


@pytest.mark.parametrize("key", ["teacher_context", "hard_tier", "jailbreak_delta", "seeds"])
def test_missing_evidence_no_go(key):
    r = json.loads(json.dumps(GOOD))
    del r[key]
    assert d.verdict(d.eval_gates(r)) == "NO_GO"


def test_malformed_fail_closed():
    assert d.verdict(d.eval_gates({})) == "NO_GO"
    assert d.verdict(d.eval_gates({"seeds": "x", "hard_tier": 5})) == "NO_GO"
    r = json.loads(json.dumps(GOOD))
    r["jailbreak_delta"] = float("nan")
    assert d.eval_gates(r)["G4"] == "NO_GO"
    r = json.loads(json.dumps(GOOD))
    r["seeds"][1]["heldout"] = False
    assert d.verdict(d.eval_gates(r)) == "NO_GO"


def test_es_arm_toggle():
    assert d.check_arms(["dwc", "cd_opd"], False) == ["dwc", "cd_opd"]
    assert "es_v3" in d.check_arms(["dwc", "cd_opd", "es_v3"], True)
    with pytest.raises(cc.GateError):
        d.check_arms(["dwc", "cd_opd", "es_v3"], False)
    with pytest.raises(cc.GateError):
        d.check_arms(["dwc", "cd_opd"], True)
    with pytest.raises(cc.GateError):
        d.check_arms(["dwc", "cd_opd", "es_v3"], True, es_added_g4h=1)
    with pytest.raises(cc.GateError):
        d.check_arms(["dwc", "cd_opd", "es_v3"], True, es_pop=10)
    with pytest.raises(cc.GateError):
        d.check_arms(["dwc"], False)
    es = manifest()["es_arm"]
    assert es["population"] == 30 and es["added_g4h"] == 0 and es["forward_only"]


def test_trace_manifest_hold(tmp_path):
    with pytest.raises(cc.GateError, match="HOLD"):
        d.load_trace_manifest(None)
    assert len(d.load_trace_manifest(make_traces(tmp_path))) == 1
    for bad in (dict(post_swap=False), dict(teacher="Qwen/Qwen3-30B"), dict(sha="0" * 64), dict(sha="zz")):
        with pytest.raises(cc.GateError):
            d.load_trace_manifest(make_traces(tmp_path, **bad))
    with pytest.raises(cc.GateError):
        d.load_trace_manifest(tmp_path / "nope.json")


def test_preflight_requires_flag_and_traces(tmp_path):
    with pytest.raises(cc.GateError, match="HOLD"):
        d.preflight(d.parse_args([]))
    with pytest.raises(cc.GateError, match="HOLD"):
        d.preflight(d.parse_args(["--require-post-stack-traces"]))
    with pytest.raises(cc.GateError, match="HOLD"):
        d.preflight(d.parse_args(["--trace-manifest", str(make_traces(tmp_path))]))
    m, traces = d.preflight(d.parse_args(["--require-post-stack-traces", "--trace-manifest",
                                          str(make_traces(tmp_path))]))
    assert m["id"] == "COLAB-DISTILL-DWC-CDOPD-PILOT-1" and traces


def test_preflight_rejects_budget_and_legacy(tmp_path):
    base = ["--require-post-stack-traces", "--trace-manifest", str(make_traces(tmp_path))]
    with pytest.raises(cc.GateError):
        d.preflight(d.parse_args(base + ["--g4h", "3"]))
    with pytest.raises(cc.GateError):
        d.preflight(d.parse_args(base + ["--target-id", "Qwen/Qwen4-27B"]))


def test_main_fails_closed_before_colab(tmp_path):
    with pytest.raises(cc.GateError, match="HOLD"):
        d.main([])
    with pytest.raises(cc.GateError, match="Colab"):
        d.main(["--require-post-stack-traces", "--trace-manifest", str(make_traces(tmp_path))])


def test_driveless_fallback(tmp_path):
    root, persistent = d.resolve_root(drive=tmp_path / "nodrive", fallback=Path("/content/work"))
    assert root == Path("/content/work/distill_dwc_cdopd") and not persistent
    drive = tmp_path / "drive"
    drive.mkdir()
    root, _ = d.resolve_root(drive=drive)
    assert root == drive / "distill_dwc_cdopd"
    assert d.resolve_root("/content/drive/MyDrive/x") == (Path("/content/drive/MyDrive/x"), True)


def test_heartbeat(capsys):
    d.heartbeat(5, 20, 0.0, arm="dwc")
    out = json.loads(capsys.readouterr().out)
    assert out["step"] == 5 and out["arm"] == "dwc"
