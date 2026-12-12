import importlib.util
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "scripts/benchmark/ri25_fold_replay_audit.py"
_s = importlib.util.spec_from_file_location("audit", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)


def call(i, role="worker_math", **kw):
    d = {"schema": m.SCHEMA, "record_type": "delegation_call", "record_id": f"r{i}",
         "target_role": role, "handoff_truncated": False, "context_full_chars": 100,
         "caller_followup_event": None, "previous_call_id_for_role": None}
    d.update(kw)
    return d


def test_fail_closed_zero():
    t = m.role_table([])
    assert all(v["verdict"] == "INSUFFICIENT_REPLAYABLE_RECORDS" and v["truncation_rate"] is None for v in t.values())


def test_safe_and_do_not_fold():
    safe = [call(i) for i in range(30)]
    assert m.role_table(safe)["worker_math"]["verdict"] == "SAFE_FOLD_CANDIDATE"
    trunc = [call(i, handoff_truncated=True) for i in range(30)]
    r = m.role_table(trunc)["worker_math"]
    assert r["verdict"] == "DO_NOT_FOLD" and r["truncated_4000"] == 30 and r["role_context_required"] == 30
    assert m.role_table([call(i, persona="p") for i in range(30)])["worker_math"]["verdict"] == "DO_NOT_FOLD"


def test_reask_accounting():
    recs = [call(i) for i in range(30)]
    for i in range(5):
        recs.append({"schema": m.SCHEMA, "record_type": "caller_followup", "record_id": f"f{i}",
                     "caller_followup_event": {"is_reask": True, "linked_record_id": f"r{i}"}})
    r = m.role_table(recs)["worker_math"]
    assert r["caller_reask"] == 5 and r["verdict"] == "DO_NOT_FOLD"


def test_cap_by_chars_and_insufficient():
    assert m.classify(29, 0, 0, 0) == "INSUFFICIENT_REPLAYABLE_RECORDS"
    r = m.role_table([call(1, context_full_chars=4001)])["worker_math"]
    assert r["truncated_4000"] == 1
