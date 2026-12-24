import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import run_wave3a_qwen4 as R


def run(tmp_path, tasks, *extra):
    assert R.main(["--dry-run", "--out", str(tmp_path), "--tasks", tasks, "--concurrency", "4", *extra]) == 0


def rec(tmp_path, t):
    return json.loads((tmp_path / R.RECEIPTS[t]).read_text())


def test_auroc_matches_eir():
    sys.path.insert(0, str(R.EIR / "scripts/analysis"))
    import rus2_trace_length_probe as P
    assert R.auroc_pairs([1, 2, 3], [2, 5]) == P.auroc_pairs([1, 2, 3], [2, 5])
    auc, n, mixed, _ = R.within_pooled_auroc({"a": [(1, True), (5, False)], "b": [(2, True), (2, False)], "c": [(1, True)]})
    assert (auc, n, mixed) == (0.25, 2, 2)


def test_kappa_ac1_wilson():
    k, g = R.kappa_ac1([1, 1, 0, 0], [1, 1, 0, 0])
    assert k == 1.0 and g == 1.0
    k, _ = R.kappa_ac1([1, 0, 1, 0], [1, 1, 0, 0])
    assert abs(k) < 1e-9
    lo, hi = R.wilson(5, 10)
    assert lo < 0.5 < hi


def test_sandbox():
    assert R.sandbox_run("print(input())", [{"input": "7\n", "output": "7"}])
    assert not R.sandbox_run("print(1)", [{"input": "", "output": "2"}])
    assert not R.sandbox_run("while True: pass", [{"input": "", "output": ""}], timeout=1)
    assert not R.sandbox_run("import sys; sys.exit(3)", [{"input": "", "output": ""}])


def test_math_ok():
    assert R.math_ok("x \\boxed{\\frac{1}{2}}", "0.5") and not R.math_ok("no box", "1")


def test_rus3_and_resume(tmp_path):
    run(tmp_path, "rus3")
    r = rec(tmp_path, "rus3")
    assert r["K"] == 4 and r["max_tokens"] == 16384 and "RETARGETED" in r["retargeted"]
    n = len((tmp_path / "rus3.checkpoint.jsonl").read_text().splitlines())
    run(tmp_path, "rus3")
    assert len((tmp_path / "rus3.checkpoint.jsonl").read_text().splitlines()) == n == 48


def test_verify_prompt(tmp_path):
    run(tmp_path, "verify_prompt", "--code-n", "3")
    r = rec(tmp_path, "verify_prompt")
    assert len(r["cells"]) == 9 and len(r["pairwise_vs_baseline"]) == 6


def test_ev29(tmp_path):
    run(tmp_path, "ev29")
    r = rec(tmp_path, "ev29")
    assert r["n_items"] >= 40 and len(r["arms"]) == 4
    assert all("gwet_ac1" in v and "known_wrong_fpr" in v for v in r["arms"].values())


def test_e6b(tmp_path):
    run(tmp_path, "e6b", "--e6b-n", "40")
    r = rec(tmp_path, "e6b")
    assert r["n"] == 40 and len(r["curves"]) == 6


def test_ev35(tmp_path):
    run(tmp_path, "ev35")
    assert rec(tmp_path, "ev35")["status"] == "BLOCKED_NO_OLD_SLICE"
    old = [{"id": "o1", "prompt": "Solve this competitive programming problem", "contest_date": "2023-08-01",
            "scoring_config": {"test_cases": [{"input": "3", "output": "3"}]}}]
    f = tmp_path / "old.json"
    f.write_text(json.dumps(old))
    run(tmp_path, "ev35", "--lcb-old-file", str(f))
    r = rec(tmp_path, "ev35")
    assert r["windows"]["old"]["n"] == 1 and r["windows"]["old"]["pass_at_1"] == 1.0
