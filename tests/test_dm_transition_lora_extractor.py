import hashlib
import importlib.util
import json
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "scripts/colab_prep/extract_dm_transition_trajectories.py"
_s = importlib.util.spec_from_file_location("dm_ext", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)


def _ev(t, tid, **d):
    return {"event_type": t, "task_id": tid, "data": d}


def _log(path, n=40):
    evs = []
    for i in range(n):
        tid = f"t{i}"
        gate = {"catalogues": [{"route_tier": "architect_consult"}]}
        if i == 0:
            gate["thinking_tier"] = "deep"
        evs.append(_ev("routing_decision", tid, assigned_role="x", decision_model_gate=gate))
        lineage = [["frontdoor"], ["architect_general"], ["architect_general", "coder_escalation"],
                   ["architect_general", "coder_escalation", "coder_escalation"]][i % 4]
        evs.append(_ev("task_completed", tid, delegation_lineage=lineage, final_answer_role=lineage[-1],
                       tokens_generated=100, uncertainty_gate={"action": "accept"} if i % 4 == 0 else None))
    evs.append(evs[1])  # duplicate
    path.write_text("\n".join(json.dumps(e) for e in evs))


def test_extract_edges_split_dedup(tmp_path):
    log = tmp_path / "p.jsonl"
    _log(log)
    recs = m.records(m.build(m.read_events([log]), 42), 42)
    assert {r["edge"] for r in recs} == set(m.EDGES)
    assert len({(r["edge"], r["task_id"]) for r in recs}) == len(recs)
    sp = {}
    for r in recs:
        sp.setdefault(r["task_id"], set()).add(r["split"])
    assert all(len(v) == 1 for v in sp.values())
    by = {(r["edge"], r["task_id"]): r["labels"] for r in recs}
    assert by[("ingress", "t0")]["thinking_tier"] == "deep"
    assert by[("ingress", "t1")]["thinking_tier"] == "none"
    assert by[("post_frontdoor", "t0")]["decision"] == "accept"
    assert by[("phase_a", "t1")]["decision"] == "direct"
    assert by[("phase_a", "t2")]["decision"] == "delegate"
    assert by[("post_specialist", "t2")]["decision"] == "finalize"
    assert by[("post_specialist", "t3")]["decision"] == "reinvestigate"


def test_ready_and_manifest(tmp_path):
    log = tmp_path / "p.jsonl"
    _log(log)
    out = tmp_path / "out"
    assert m.main(["--progress-jsonl", str(log), "--out-dir", str(out), "--min-rows-per-edge", "5"]) == 0
    s = json.loads((out / "readiness_summary.json").read_text())
    assert s["ready_for_colab"] is True
    assert s["multitask_count"] == sum(s["edge_counts"].values())
    for rel, h in s["sha256"].items():
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == h
    mt = [json.loads(x) for sp in ("train", "val", "test")
          for x in (out / "multitask" / f"{sp}.jsonl").read_text().splitlines()]
    assert len(mt) == s["multitask_count"] and all("edge" in r for r in mt)
    assert m.main(["--progress-jsonl", str(log), "--audit-only", "--min-rows-per-edge", "500"]) == 0
    assert m.summarize(m.records(m.build(m.read_events([log]), 42), 42), 500)["ready_for_colab"] is False


def test_no_label_leakage_and_min_timestamp(tmp_path):
    log = tmp_path / "p.jsonl"
    _log(log)
    recs = m.records(m.build(m.read_events([log]), 42), 42)
    bad = {"assigned_role", "decision_model_gate", "decision_source", "strategy",
           "escalated", "uncertainty_action", "lineage_len", "specialist_hops"}
    assert recs and all(not (bad & set(r["features"])) for r in recs)
    evs = [json.loads(x) for x in log.read_text().splitlines()]
    for i, e in enumerate(evs):
        e["timestamp"] = "2026-01-01T00:00:00Z" if e["task_id"] == "t0" else "2026-12-01T00:00:00Z"
    log.write_text("\n".join(json.dumps(e) for e in evs))
    kept = {e["task_id"] for e in m.read_events([log], "2026-06-01T00:00:00Z")}
    assert "t0" not in kept and "t1" in kept


def test_best_of_n_and_frozen_outputs():
    frozen = {"b": [2, 1], "a": "snapshot"}
    events = []
    for tid, cost, success in [("a", 100, True), ("b", 20, True), ("c", 1, False)]:
        events.extend([_ev("routing_decision", tid, question_id="q", frozen_tool_outputs=frozen),
                       _ev("task_completed", tid, delegation_lineage=["frontdoor"],
                           final_answer_role="frontdoor", tokens_generated=cost, success=success, reward=1)])
    rows = m.records(m.build(events, 42), 42)
    selected = m.select_best_of_n_teachers(rows)
    assert selected and {r["task_id"] for r in selected} == {"b"}
    canonical = json.dumps(frozen, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert all(r["metadata"]["frozen_tool_outputs_sha256"] == hashlib.sha256(canonical.encode()).hexdigest()
               for r in selected)
    forbidden = {"assigned_role", "decision_model_gate", "decision_source", "strategy", "escalated",
                 "uncertainty_action", "lineage_len", "specialist_hops", "frozen_tool_outputs"}
    assert all(not (forbidden & set(r["features"])) for r in selected)


def test_journal_join_holdout_pool_and_both_classes(tmp_path):
    events, jr = [], []
    for i in range(6):
        tid, ans = f"r{i}", f"Answer  {i}"
        q = f"q{i % 3}"
        events.append(_ev("routing_decision", tid, question_id=q,
                          decision_model_gate={"catalogues": [{"route_tier": "architect_consult"}]}))
        events.append(_ev("task_completed", tid, delegation_lineage=["frontdoor"], final_answer_role="frontdoor",
                          tokens_generated=10 + i, work={"answer": ans}, uncertainty_gate={"action": "accept"}))
        jr.append({"question_id": q, "answer": f"answer {i}", "correct": i % 2 == 0, "route": "frontdoor",
                   "tokens_generated": 10 + i, "tier": 3 if q == "q0" else 1})
    log, jf, pf = tmp_path / "p.jsonl", tmp_path / "j.jsonl", tmp_path / "pool.jsonl"
    log.write_text("\n".join(json.dumps(e) for e in events))
    jf.write_text(json.dumps({"eval_details": {"question_results": jr}}) + "\n")
    pf.write_text("\n".join(json.dumps({"question_id": q, "prompt": "p" * 2000, "context": "c" * 500,
                                        "expected": "SECRET"}) for q in ("q0", "q1", "zz")))
    out = tmp_path / "out"
    assert m.main(["--progress-jsonl", str(log), "--journal-jsonl", str(jf), "--prompt-pool-jsonl", str(pf),
                   "--holdout-tier", "3", "--out-dir", str(out), "--min-rows-per-edge", "1"]) == 0
    s = json.loads((out / "readiness_summary.json").read_text())
    assert s["journal_matched_rows"] == 6 and s["prompt_pool_matched_rows"] == 4 and s["holdout_tiers"] == [3]
    rows = [json.loads(x) for sp in ("train", "val", "test") for x in (out / "multitask" / f"{sp}.jsonl").read_text().splitlines()]
    assert all(r["split"] == "test" for r in rows if r["metadata"]["question_id"] == "q0")
    assert all(r["split"] != "test" for r in rows if r["metadata"]["question_id"] != "q0")
    assert "SECRET" not in json.dumps(rows)
    pf_rows = [r for r in rows if r["edge"] == "post_frontdoor" and "request" in r["features"]]
    assert all(len(r["features"]["request"]) <= 800 and len(r["features"]["context"]) <= 200 for r in pf_rows)
    assert all(len(r["features"]["candidate_answer"]) <= 400 for r in pf_rows)
    assert {r["labels"]["decision"] for r in rows if r["edge"] == "post_frontdoor"} == {"accept", "escalate"}
    assert m.normalized_answer_hash("  A   b ") == m.normalized_answer_hash("a b") and m.normalized_answer_hash(" ") is None
    assert m.main(["--progress-jsonl", str(log), "--journal-jsonl", str(jf), "--best-of-n", "--audit-only",
                   "--min-rows-per-edge", "1"]) == 0
