import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/colab_prep"))
import opsd_diagnostics as od  # noqa: E402
import opsd_loopdetect_rescore as rs  # noqa: E402


def loop(period, copies, prefix=5):
    return list(range(1000, 1000 + prefix)) + list(range(period)) * copies


def test_period_boundaries():
    # period 1 is never reported (a long run of one token is a period-2 loop);
    # short single-token runs (<30 tokens) are rejected even with period_min=1
    assert not od.detect_terminal_loop([7] * 29, period_min=1)["terminal_loop"]
    assert od.detect_terminal_loop([7] * 40, period_min=1)["period"] == 2
    assert not od.detect_terminal_loop(loop(10, 2))["terminal_loop"]  # <3 periods
    assert not od.detect_terminal_loop(loop(2, 14))["terminal_loop"]  # 28 tokens < 30
    r = od.detect_terminal_loop(loop(10, 3))  # exactly 3 periods, 30 tokens
    assert r["terminal_loop"] and r["period"] == 10 and r["span"] == 30 and r["periods"] == 3
    assert od.detect_terminal_loop(loop(2, 15))["terminal_loop"]
    assert od.detect_terminal_loop(loop(50, 3))["terminal_loop"]
    assert not od.detect_terminal_loop(loop(51, 3))["terminal_loop"]  # period > 50


def test_requires_end_and_terminal():
    assert not od.detect_terminal_loop(loop(10, 3), reaches_end=False)["terminal_loop"]
    mid = loop(10, 3) + [5000, 5001, 5002]
    assert not od.detect_terminal_loop(mid)["terminal_loop"]
    m = od.detect_mature_repetition(mid)
    assert m["mature_repetition"] and m["terminal"] is False


def test_text_fallback_and_rate():
    text = "intro words here " + "so we try again, " * 12
    assert len(od.text_tokens("a, b")) == 3
    r = od.terminal_loop_rate([{"text": text}, {"tokens": list(range(100))},
                               {"tokens": loop(7, 5), "truncated": True}])
    assert r["n"] == 3 and r["terminal_loops"] == 2
    assert r["tokenization"] == {"token_ids": 2, "text_regex": 1}


def test_disagreement_diagnostics():
    same = [[.5, .5]] * 4
    d = od.disagreement_diagnostics(same, same)
    assert d["K0"] == 0 and d["trigger_rate"] == 0 and d["G_sup"] == 0
    assert d["top20_entropy_share"] is None
    student = [[.5, .5], [.99, .01], [.6, .4], [.9, .1], [.7, .3]]
    teacher = [[.9, .1], [.99, .01], [.6, .4], [.9, .1], [.7, .3]]
    d = od.disagreement_diagnostics(student, teacher, tau=0.05)
    assert d["positions"] == 5 and d["trigger_rate"] == 0.2
    # pos0: t0=.9*ln1.8=.529>tau; clipped mass p=.5 -> strength 2*.5*.5=.5
    assert math.isclose(d["G_sup"], .5 / 5)
    assert d["top20_entropy_share"] == 1.0  # position 0 has max entropy
    kl0 = .9 * math.log(1.8) + .1 * math.log(.2)
    assert math.isclose(d["K0"], kl0 / 5)
    assert od.disagreement_diagnostics([], [])["K0"] is None
    lg = od.disagreement_diagnostics([[0, 0]], [[math.log(.9), math.log(.1)]], logits=True)
    assert lg["trigger_rate"] == 1.0
    assert od.TAU == 0.05


def test_nonsense_arm_wiring():
    t = od.nonsense_teacher_text(3)
    assert len(t.split()) == 227 == od.NONSENSE_TOKENS
    assert t == od.nonsense_teacher_text(3) and t != od.nonsense_teacher_text(4)
    assert "Q?" in od.nonsense_teacher_content("Q?", "\nS", 0)
    src = importlib.util.spec_from_file_location(
        "sr_pilot", ROOT / "scripts/colab_prep/colab_stablereinforce_tam_vs_sdpo.py")
    mod = importlib.util.module_from_spec(src)
    src.loader.exec_module(mod)
    tok = SimpleNamespace(apply_chat_template=lambda m, **k: m[0]["content"])
    p = mod.chat_prompt(tok, "Q?", hint="42", nonsense_seed=1)
    assert "42" not in p and od.nonsense_teacher_text(1) in p
    assert "Privileged hint" in mod.chat_prompt(tok, "Q?", hint="42")
    assert mod.ARMS == ("base", "sdpo_lam1", "stablereinforce_tam")
    src_txt = (ROOT / "scripts/colab_prep/colab_stablereinforce_tam_vs_sdpo.py").read_text()
    assert '"--teacher-context"' in src_txt and "nonsense227" in src_txt


def test_lexicon_shift():
    assert len(od.LEXICON) == 106
    assert set(od.LEXICON.values()) == {"exploration", "reflection", "verification", "inference"}
    r = od.lexical_shift([-1, -1, -2], [-1.5, -1.2, -2], ["wait", "Maybe", "zebra"])
    assert math.isclose(r["reflection"]["mean_shift"], -.5) and r["exploration"]["n"] == 1
    assert "zebra" not in od.LEXICON
    f = od.lexicon_frequency("wait, therefore verify")
    assert f["counts"]["reflection"] == 1 and f["counts"]["inference"] == 1


def test_receipt_schema_and_rescore(tmp_path):
    import gzip
    d = tmp_path / "traces" / "armA"
    d.mkdir(parents=True)
    looped = "ok " + "so we try again, " * 12
    (d / "x.json.gz").write_bytes(gzip.compress(json.dumps(
        {"e0": [{"text": looped, "truncated": True}], "e1": [{"text": "fine answer 42"}]}).encode()))
    out = tmp_path / "r.json"
    rs.main(["--artifact-root", str(tmp_path), "--out", str(out)])
    r = json.loads(out.read_text())
    assert rs.validate_receipt(r) == []
    assert r["per_arm"]["armA"]["terminal_loops"] == 1 and r["per_arm"]["armA"]["generations"] == 2
    assert rs.validate_receipt({"schema": "x"})
    bad = dict(r, sources=[{"path": "p", "sha256": "abc"}])
    assert "bad sha p" in rs.validate_receipt(bad)


def test_committed_receipt():
    p = ROOT / "data/s4-colab-stablereinforce-tam-vs-sdpo-1/opsd_loopdetect_rescore_receipt_20270102.json"
    r = json.loads(p.read_text())
    assert rs.validate_receipt(r) == [] and p.stat().st_size < 100_000
    assert any("token_logprobs" in m for m in r["missing_fields"])
