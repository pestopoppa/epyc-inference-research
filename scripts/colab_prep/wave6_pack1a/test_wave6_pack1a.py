import importlib, json, py_compile, sys, tarfile
from pathlib import Path
import pytest

STAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE)); sys.path.insert(0, str(STAGE / "bundle_src"))
import run_wave6_pack1a as R  # noqa: E402
import wave6_lib as W  # noqa: E402

@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("w")
    with tarfile.open(R.build_bundle(), "r:gz") as tf:
        tf.extractall(d)
    return d

def test_compile():
    for f in ("remote_wave6_pack1a.py", "run_wave6_pack1a.py", "test_wave6_pack1a.py", "bundle_src/wave6_lib.py"):
        py_compile.compile(str(STAGE / f), doraise=True)

def test_bundle_integrity(work):
    for rel in ("fixtures/cj15_judge_cascade_v1/stress_rows.jsonl", "fixtures/cj15_judge_cascade_v1/manifest.json", "fixtures/cmp3_live_r3_cases.json",
                "fixtures/sample_manifest_v2.json", "fixtures/td16-lookalikes.jsonl", "fixtures/cjset-dcba6ff0990d.jsonl",
                "helpers/judge_cases.py", "helpers/cj16_local_cascade_shadow.py", "helpers/compaction_judge_shim.py", "wave6_lib.py"):
        assert (work / rel).is_file(), rel
    assert len(W._jsonl(work / "fixtures/td16-lookalikes.jsonl")) == 240
    assert len(W._jsonl(work / "fixtures/cjset-dcba6ff0990d.jsonl")) == 32
    assert len(json.loads((work / "fixtures/sample_manifest_v2.json").read_text())["rows"]) == 165
    assert len(W._jsonl(work / "fixtures/cj15_judge_cascade_v1/stress_rows.jsonl")) == 14

def test_cj13_cases():
    cs = W.judge_cases.build_cases()
    assert len(cs) == 24 and sum(len(c.criteria) for c in cs) == 72

def test_parsers():
    assert W.parse_verdicts('{"verdicts":[true,false]}', 2) == ((True, False), None)
    assert W.parse_verdicts('{"verdicts":[true]}', 2)[0] is None
    assert W.parse_verdicts('{"verdicts":[1,0]}', 2)[0] is None
    assert W.parse_verdicts("nothing", 1)[0] is None
    assert W.parse_yesno("<think>x</think> Yes.") == "yes" and W.parse_yesno("maybe") is None
    assert W.parse_goodbad("Bad") == "bad"
    assert W.parse_last_number("so 1,234.5 final: 42.") == 42.0
    assert W.cj16.parse_judge_response('{"status":"decision","choice_id":"a","confidence":0.9}', {"a"})["status"] == "selected"
    assert W.shim.parse_score(" 7 ") == 7 and W.shim.parse_score("x") is None

def test_stats():
    assert W.cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert abs(W.cohen_kappa(list("aabb"), list("abab"))) < 1e-9
    assert W.weighted_auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert W.weighted_auroc([0.5, 0.5], [1, 0]) == 0.5 and W.weighted_auroc([1], [1]) is None
    w = W.prevalence_weights([1] * 100 + [0] * 65, 0.9721)
    assert abs(sum(x for x, l in zip(w, [1] * 100 + [0] * 65) if l) / sum(w) - 0.9721) < 1e-9
    assert W.weighted_ece([1.0, 1.0], [1, 0]) == 0.5
    assert W.mean_token_conf([]) == (None, None) and abs(W.mean_token_conf([0.0])[0] - 1.0) < 1e-9

def test_excerpts_and_td14(work):
    t = "line one about cats.\n" * 200
    assert len(W.positional_excerpt(t, 300)) < 400
    ex = W.embedding_excerpt(t, "cats", W.MockCtx().embed, 300)
    assert 0 < len(ex) <= 400
    it = W._jsonl(work / "fixtures/td16-lookalikes.jsonl")[0]
    d, u = W.td14_prompt(it, True), W.td14_prompt(it, False)
    assert it["check"]["yes_if"] in d and it["check"]["yes_if"] not in u

@pytest.mark.parametrize("box", W.BOXES)
def test_each_box_mock(box, work, tmp_path):
    r = W.run_box(box, W.BOX_FUNCS[box], W.MockCtx(), work, tmp_path)
    assert r["status"] == "ok", r.get("traceback")
    assert (tmp_path / f"{box}.json").is_file()
    if box == "CJ-13": assert r["n_cases"] == 24 and r["n_criteria"] == 72
    if box == "TD-14": assert r["n_items"] == 240
    if box == "TD-30c": assert r["n_pairs"] == 32
    if box == "EV-CONF-2": assert r["n_scored"] == 165 and r["auroc_reweighted"] is not None

def test_box_isolation(work, tmp_path):
    funcs = dict(W.BOX_FUNCS); funcs["CJ-16"] = lambda c, w: 1 / 0
    old = dict(W.BOX_FUNCS); W.BOX_FUNCS.update(funcs)
    try:
        s = W.run_all(W.MockCtx(), work, tmp_path)
    finally:
        W.BOX_FUNCS.clear(); W.BOX_FUNCS.update(old)
    assert s["CJ-16"]["status"] == "error" and sum(v["status"] == "ok" for v in s.values()) == 5
    assert json.loads((tmp_path / "CJ-16.json").read_text())["status"] == "error"

def test_dry_run_pack(tmp_path):
    out = tmp_path / "o.tar.gz"
    s = R.dry_run(out, workdir=tmp_path / "b")
    assert all(v["status"] == "ok" for v in s.values())
    with tarfile.open(out) as tf:
        names = set(tf.getnames())
    assert {f"{b}.json" for b in W.BOXES} | {"summary.json"} <= names
    assert not out.with_name(out.name + ".tmp").exists()

def test_remote_script_static():
    s = (STAGE / "remote_wave6_pack1a.py").read_text()
    for needle in ("wait(20)", "-GNinja", "CMAKE_CUDA_ARCHITECTURES=native", "aria2c", '"-x", "16", "-s", "16"', "3491e7cd686ae33d406931faf76db98fc6cb9c06",
                   "/content/wave6_pack1a_out.tar.gz", "embeddinggemma-300m", 'TAG = "pack1a"', '{TAG}_bundle.tar.gz'):
        assert needle in s, needle
    assert s.count("build_server()") == 2  # def + single call
