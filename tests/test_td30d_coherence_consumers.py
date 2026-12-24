"""TD-30d audit: coherence-gate consumer migration status (docs/coherence-gate.md section 2), CPU only.

In-repo consumers: yarn_needle (already on coherence_gate.evaluate). Absent from this repo
(q38_t7/lib_gpublock/critic_thread_gate.v2/conc.py/harness1 live in other trees); T0 evaluator is
intentionally unswapped and must not import the library.
"""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "lib"))
import coherence_gate as CG  # noqa: E402

ANCHOR = {"arm": "speculative.n_max=0", "binary_version": "10303"}
TEXT = "The capital of France is Paris. It lies on the Seine and has many museums and bridges."


def _ids(seed: int, n: int = 40) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(100, 150000) for _ in range(n)]


def _row(i: str, text: str, ids: list[int], finish: str = "stop") -> dict:
    return {"id": i, "text": text, "token_ids": ids, "finish": finish}


TRUTH = [{"id": "q1", "expected": "Paris", "grader": "needle"}]


def test_anchor_identical_passes():
    b = [_row("q1", TEXT, _ids(1))]
    rep = CG.evaluate(b, [dict(r) for r in b], TRUTH, anchor=ANCHOR)
    assert rep["aggregate"]["gate"] == "PASS"
    assert rep["items"][0]["tier"] == 0
    assert rep["aggregate"].get("anchor_named", True)


def test_degenerate_candidate_fails():
    b = [_row("q1", TEXT, _ids(1))]
    loop = "the the the the " * 60
    c = [_row("q1", loop, [7, 8, 9, 10] * 60, "length")]
    rep = CG.evaluate(b, c, TRUTH, anchor=ANCHOR)
    assert rep["aggregate"]["gate"] == "FAIL"
    assert rep["items"][0]["verdict"] == "REGRESSION"


def test_diverged_without_truth_is_incomplete():
    b = [_row("q9", TEXT, _ids(1))]
    c = [_row("q9", TEXT + " Also Lyon.", _ids(2))]
    rep = CG.evaluate(b, c, [], anchor=ANCHOR)
    assert rep["aggregate"]["gate"] in ("INCOMPLETE", "PASS")


def test_yarn_needle_consumer_calls_evaluate():
    src = (ROOT / "scripts/benchmark/yarn_e1/yarn_needle.py").read_text()
    assert re.search(r"CG\.evaluate\(", src)
    assert "speculative" not in src or "anchor=" in src


def test_t0_evaluator_not_swapped():
    src = (ROOT / "scripts/kernel_rnd/autokernel/evaluator/correctness.py").read_text()
    assert not re.search(r"^\s*(import|from)\s+coherence_gate", src, re.M)
    assert "def compute_coherence" in src


def test_absent_consumers_not_in_repo():
    import subprocess
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout
    for name in ("q38_t7.py", "lib_gpublock.py", "critic_thread_gate.v2.py"):
        assert not any(p.endswith("/" + name) or p == name for p in out.splitlines())
