import hashlib
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/colab_prep"))

import extract_dm_counterfactual_v4 as ex  # noqa: E402

ROLE_DIR = {"worker_fast": "lfm", "frontdoor": "q4", "coder_escalation": "q38"}


def qrow(qid, role, correct, tier, answer="ans", route="same"):
    return {"row_type": "question_result", "label": f"T{tier}", "eval_batch_id": f"b{tier}",
            "elapsed_s": 5.0, "answer": answer,
            "result": {"question_id": qid, "route": role if route == "same" else route,
                       "correct": correct, "details": {"role_history": [role]}}}


def write_sidecar(root, tier, rows, name=None):
    d = root / f"t{tier}"
    d.mkdir(parents=True, exist_ok=True)
    meta = {"label": f"T{tier}", "eval_batch_id": f"b{tier}"}
    n = len(rows)
    lines = [{**meta, "row_type": "batch_start", "requested_n": n}, *rows,
             {**meta, "row_type": "batch_complete", "complete": True, "completed_n": n,
              "requested_n": n}]
    (d / (name or f"question_results.T{tier}.jsonl")).write_text(
        "".join(json.dumps(r) + "\n" for r in lines))


def fixture(tmp_path, retry=False):
    qids = {1: ["a1", "b1", "c1", "d1", "e1", "f1", "g1", "h1", "i1", "j1", "k1", "l1"],
            2: ["aime_2024-I-2", "sv_HE/1::sol0", "sv_HE/1::sol1", "x2", "y2", "z2", "w2", "v2"]}
    for role, d in ROLE_DIR.items():
        for tier, ids in qids.items():
            write_sidecar(tmp_path / d, tier, [qrow(q, role, q[0] in "abcdefaix", tier) for q in ids])
    arch = "architect_general"
    ds1, ds2 = tmp_path / "ds1", tmp_path / "ds2"
    write_sidecar(ds1, 1, [qrow("a1", arch, True, 1), qrow("b1", arch, False, 1, route=None)])
    write_sidecar(ds1, 2, [qrow("x2", arch, True, 2)])
    write_sidecar(ds2, 3, [qrow("zz", arch, True, 3)])  # not in solo set: ignored
    write_sidecar(ds2, 2, [qrow("y2", arch, False, 2, answer="[ERROR: infra]")])
    retry_dir = None
    if retry:
        retry_dir = tmp_path / "retry"
        write_sidecar(retry_dir, 1, [qrow("b1", arch, True, 1)])
        write_sidecar(retry_dir, 2, [qrow("y2", arch, True, 2, answer="[ERROR: again]")])
    pool = tmp_path / "pool.jsonl"
    pool.write_text("".join(json.dumps({"id": q, "prompt": f"prompt {q}"}) + "\n"
                            for ids in qids.values() for q in ids))
    v3 = tmp_path / "v3"
    v3.mkdir()
    v3rows = []
    for q, tier_label in (("w2", "deep"), ("v2", "none")):
        meta = {"group_key": q, "question_id": q, "tier": 2, "oracle_role": "worker_fast",
                "role_attribution": {}}
        v3rows.append({"edge": "pre_routing", "task_id": q, "features": {}, "metadata": meta,
                       "labels": {"route_tier": "architect_consult", "thinking_tier": tier_label}})
        v3rows.append({"edge": "post_specialist", "task_id": q + ":architect_general",
                       "features": {"candidate_answer": "v3 arch"}, "metadata": meta,
                       "labels": {"decision": "finalize"}})
    (v3 / "dm_counterfactual_v3_dropin_train.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in v3rows))
    manifest = {"prune_keys": [{"task_id": "aime_2024-I-2", "edge": "pre_routing"}],
                "audited_rows": [
                    {"task_id": "aime_2024-I-2", "edge": "pre_routing", "disposition": ex.PRUNE},
                    {"task_id": "x2:coder_escalation", "edge": "post_specialist",
                     "disposition": ex.REVIEW},
                    {"task_id": "a1:coder_escalation", "edge": "post_specialist",
                     "disposition": ex.KEEP}]}
    mpath = tmp_path / "ekfac.json"
    mpath.write_text(json.dumps(manifest))
    t4d, t4m = tmp_path / "t4.jsonl", tmp_path / "t4m.json"
    t4d.write_text("")
    return Namespace(
        lambda_time=0.002, output_dir=tmp_path / "out", prompt_pool=pool, t4_dataset=t4d,
        t4_manifest=t4m, ekfac_manifest=mpath, v3_dir=v3, ds41f_retry_dir=retry_dir,
        solo_dirs={r: tmp_path / d for r, d in ROLE_DIR.items()}, ds41f_dirs=(ds1, ds2))


@pytest.fixture(autouse=True)
def no_t4(monkeypatch):
    monkeypatch.setattr(ex, "load_t4", lambda *_: ({}, {"held_out"}))


def read(out, split):
    return [json.loads(line) for line in (out / f"{ex.PREFIX}_{split}.jsonl").read_text().splitlines()]


def test_retry_overlay_replaces_error_rows_only(tmp_path):
    args = fixture(tmp_path, retry=True)
    layers = [ex.load_solo(args.ds41f_dirs[0]), ex.load_solo(args.ds41f_dirs[1], (2, 3)),
              ex.load_overlay(args.ds41f_retry_dir)]
    merged, replaced = ex.merge_layers(layers, "architect_general")
    assert not ex.is_error(merged["b1"][1], "architect_general") and replaced >= 1
    assert ex.is_error(merged["y2"][1], "architect_general")  # retry also errored -> stays error
    assert merged["a1"][1]["result"]["correct"] is True


def test_full_merge_v3_carry_and_summary(tmp_path):
    args = fixture(tmp_path, retry=True)
    summary = ex.extract(args)
    src = summary["architect_source"]
    assert src["ds41f_solo"] == 3 and src["v3_carry_forward"] == 2
    assert summary["thinking_tier"]["v3_carried"] == 2
    rows = read(args.output_dir, "train") + read(args.output_dir, "val")
    pre = {r["task_id"]: r for r in rows if r["edge"] == "pre_routing"}
    assert all(set(r) == {"edge", "task_id", "features", "labels", "metadata", "split"} for r in rows)
    attr = {r["metadata"]["question_id"]: r["metadata"]["role_attribution"] for r in rows}
    assert attr["w2"]["architect_general"] == "v3_carry_forward"
    assert attr["x2"]["architect_general"] == "solo"
    if "w2" in pre:
        assert pre["w2"]["labels"]["thinking_tier"] == "deep"


def test_ekfac_prunes_exact_keys_and_annotates(tmp_path):
    args = fixture(tmp_path)
    summary = ex.extract(args)
    rows = read(args.output_dir, "train") + read(args.output_dir, "val")
    keys = {(r["task_id"], r["edge"]) for r in rows}
    assert ("aime_2024-I-2", "pre_routing") not in keys
    assert any(r["task_id"] == "aime_2024-I-2" and r["edge"] == "post_frontdoor" for r in rows)
    assert summary["ekfac"]["dropped"] == 1 and summary["ekfac"]["prune_keys_not_found"] == []
    weighted = [r for r in rows if r["metadata"].get("sample_weight")]
    assert [r["task_id"] for r in weighted] == ["x2:coder_escalation"]
    assert summary["ekfac"]["downweighted"] == 1 and summary["ekfac"]["kept_hard_valid"] == 1


def test_manifest_inconsistency_fails_closed(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"prune_keys": [{"task_id": "q", "edge": "pre_routing"}],
                                "audited_rows": []}))
    with pytest.raises(ValueError):
        ex.load_ekfac(path)


def test_cluster_split_zero_leakage(tmp_path):
    args = fixture(tmp_path)
    ex.extract(args)
    train, val = read(args.output_dir, "train"), read(args.output_dir, "val")
    tc = {ex.cluster_of(r["task_id"]) for r in train}
    vc = {ex.cluster_of(r["task_id"]) for r in val}
    assert tc and vc and tc.isdisjoint(vc)
    with pytest.raises(ValueError, match="leakage"):
        ex.audit_clusters({"train": [{"task_id": "s::sol0", "metadata": {"question_id": "s::sol0"}}],
                           "val": [{"task_id": "s::sol1", "metadata": {"question_id": "s::sol1"}}]},
                          set())


def test_sha256sums_and_atomic_outputs(tmp_path):
    args = fixture(tmp_path)
    summary = ex.extract(args)
    out = args.output_dir
    sums = dict(line.split("  ")[::-1] for line in (out / "SHA256SUMS").read_text().splitlines())
    assert set(sums) == {f"{ex.PREFIX}_train.jsonl", f"{ex.PREFIX}_val.jsonl", "summary.json"}
    for name, digest in sums.items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    assert json.loads((out / "summary.json").read_text())["sha256"] == summary["sha256"]
