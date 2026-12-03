"""Offline coverage of keep timing and its legacy store reader."""
from pathlib import Path
from itertools import count
import sys
from types import SimpleNamespace

_KERNEL_RND = Path(__file__).resolve().parents[1] / "scripts" / "kernel_rnd"
sys.path.insert(0, str(_KERNEL_RND))

from autokernel.loop import keep_timing, run  # noqa: E402


def test_promote_keep_stages(monkeypatch, tmp_path):
    ticks = count()
    timer = keep_timing.KeepTimer(head="abc", clock=lambda: next(ticks) / 100)
    stage = lambda: lambda name, **kw: run._keep_stage([timer], name, **kw)  # noqa: E731
    anchor = [tmp_path / "old"]
    commit = ["old"]
    monkeypatch.setattr(run, "_git", lambda *a: "abc")
    monkeypatch.setattr(run.gates, "ppl_contract_anchor_obligated", lambda _: False)
    monkeypatch.setattr(run.pool, "promote_anchor", lambda *a, **k: tmp_path / "new")
    monkeypatch.setattr(run.pool, "prune_anchor_generations", lambda *a, **k:
                        SimpleNamespace(removed=[], failed=[], quarantined=[], retention_unknown=[]))

    def verify(**_kwargs):
        with stage()("anchor_guard_build", commit="abc", build_dir="scratch"):
            pass
        with stage()("anchor_guard_aa"):
            pass

    run._promote_anchor(
        set_runtime_selection=lambda *a: None, direct_launch=lambda: None,
        cpu_launch=lambda: None, serving_recipe=lambda: None,
        publish=lambda: lambda *a, **k: None, latest=lambda: None, hotspot_rows=lambda: [],
        args=lambda: SimpleNamespace(worktree=tmp_path, store=tmp_path), keep_stage=stage,
        anchor_build=lambda: anchor, build_champion=lambda: lambda _: None,
        recipe=lambda: SimpleNamespace(to_dict=lambda: {}), current_anchor_commit=lambda: commit,
        experimental=lambda: False, source_instrument=lambda: False, floor=lambda: 1.0,
        feedback_anchor=lambda: [None], invalidate_source_floor=lambda: lambda: None,
        verify_anchor=lambda: verify, runtime_enabled=lambda: False,
        install_runtime_owner=lambda: lambda: None, publish_headline=lambda: lambda: None,
        reprofile=lambda: lambda: None, runtime_recipe_reference=lambda: [None],
        runtime_owner=lambda: [None], cor_build=lambda: [None])
    timing = timer.to_dict()
    stages = {s["stage"]: s["duration_s"] for s in timing["stages"]}
    names = ("anchor_clean_build", "anchor_guard_build", "anchor_guard_aa", "headline", "reprofile")
    assert all(isinstance(stages[n], float) and stages[n] >= 0 for n in names)
    # These are siblings; enclosing promote/guard spans must not be added again.
    assert sum(stages[n] for n in names) <= timing["total_s"]
    assert timing["duplicate_builds"][0]["commit"] == "abc"


def test_legacy_record_and_duplicate_build_accounting():
    stages = [
        {"stage": "anchor_clean_build", "commit": "a", "duration_s": 2.0},
        {"stage": "anchor_guard_build", "commit": "a", "duration_s": 3.0},
        {"stage": "anchor_guard_heal_build", "commit": "a", "skipped": True},
        {"stage": "anchor_guard_build", "commit": "b", "duration_s": 8.0},
    ]
    duplicates = keep_timing.duplicate_builds(stages)
    assert len(duplicates) == 1
    assert duplicates[0]["builds"] == 2 and duplicates[0]["build_s"] == 5.0
    report = keep_timing.summarize([{}, {"keep_path_timing": {"stages": stages}}])
    assert report["keeps_untimed"] == 1 and report["keeps_timed"] == 1
