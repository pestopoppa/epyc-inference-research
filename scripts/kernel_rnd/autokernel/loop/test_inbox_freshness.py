"""Tests for DS41-W-23 (DS41-C48): inbox ceiling freshness gate & REMEASURE_STALE_CEILING."""
from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

from . import (
    inbox_freshness as inf,
    loop,
    pipeline,
    provider_breaker as pb,
    same_state_stop as ss,
    serial_scheduling,
    trial_lifecycle,
)


def _git_repo(path):
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    (path / "kernel.c").write_text("int x = 1;\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "kernel.c"], check=True)
    subprocess.run(
        ["git", "-C", str(path), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "c0"],
        check=True,
    )
    return path


class _CeilingAbstainer:
    def __init__(self, reason: str = "Cannot exceed ~220 GB/s CPU read ceiling; already saturated"):
        self.calls = 0
        self.reason = reason
        self.backend = SimpleNamespace(describe=lambda: "codex:stub")

    def propose(self, context):
        self.calls += 1
        return loop.Abstain(self.reason, mechanism_id="akm-cpu-read-ceiling")

    def author(self, hypothesis, context):  # pragma: no cover - never called on abstention
        raise AssertionError("author should not be called")


def _worker(repo):
    return pipeline.Worker("lane0", repo, repo / "build")


def _ctx(inbox_dir, host_config=None, **extra):
    from ..controller import inbox as ctl_inbox

    ctx = {
        "program": "optimize CPU decode",
        "inbox": ctl_inbox.read_inbox(inbox_dir, note=lambda _m: None),
        "prior_experiments": [],
    }
    if host_config is not None:
        ctx["host_config"] = host_config.to_dict() if isinstance(host_config, inf.HostConfig) else host_config
    ctx.update(extra)
    return ctx


def test_parse_yaml_frontmatter_and_evaluate_fresh_vs_stale(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "10-pre-change.md").write_text(
        "---\n"
        "measured_at_utc: 2026-09-02T12:00:00Z\n"
        "host_config_id: pre-20260921-bios-4800\n"
        "metric: read_bw_gbps\n"
        "value: 220\n"
        "unit: GB/s\n"
        "era: pre-E22\n"
        "---\n"
        "# Stale ceiling\n"
        "Read ceiling is ~220 GB/s.\n",
        encoding="utf-8",
    )
    (inbox / "20-post-change.md").write_text(
        "---\n"
        "measured_at_utc: 2026-11-30T08:00:00Z\n"
        f"host_config_id: {inf.E22_ERA_ID}\n"
        "metric: read_bw_gbps\n"
        "value: 485.9\n"
        "unit: GB/s\n"
        f"era: {inf.E22_ERA_ID}\n"
        "---\n"
        "# Fresh ceiling\n"
        "Post-reset full-host interleaved read ceiling is 485.9 GB/s.\n",
        encoding="utf-8",
    )

    cfg = inf.default_host_config()
    ceilings = inf.load_inbox_ceilings(inbox)
    assert len(ceilings) == 2

    stale_eval = inf.evaluate_ceiling(ceilings[0], cfg)
    assert stale_eval.is_stale is True
    assert "older_than_host_config_change" in stale_eval.reasons
    assert "host_config_mismatch" in stale_eval.reasons
    assert "era_mismatch" in stale_eval.reasons

    fresh_eval = inf.evaluate_ceiling(ceilings[1], cfg)
    assert fresh_eval.is_stale is False
    assert fresh_eval.reasons == ()


def test_structured_markdown_headers_and_json_sidecar_and_fail_closed_missing(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()

    # Structured markdown header (fresh)
    (inbox / "01-header-fresh.md").write_text(
        "# Read Ceiling\n"
        "measured_at_utc: 2026-11-30T10:00:00Z\n"
        f"host_config_id: {inf.E22_ERA_ID}\n"
        "metric: read_bw_gbps\n"
        "value: 539.3\n"
        f"era: {inf.E22_ERA_ID}\n",
        encoding="utf-8",
    )
    # Structured markdown header missing host_config_id & era -> fails closed as stale
    (inbox / "02-header-incomplete.md").write_text(
        "# Incomplete Ceiling\n"
        "measured_at_utc: 2026-11-30T10:00:00Z\n"
        "metric: read_bw_gbps\n"
        "value: 250\n",
        encoding="utf-8",
    )
    # Plain prose ceiling with NO metadata or sidecar -> fails closed as stale
    (inbox / "03-prose-untagged.md").write_text(
        "# Legacy Note\n"
        "Host read ceiling is ~165 GB/s per INF-70.\n",
        encoding="utf-8",
    )
    # JSON sidecar with recent timestamp but mismatched host_config_id -> stale
    (inbox / "04-sidecar.md").write_text(
        "# Sidecar-backed note\n"
        "Read bandwidth ceiling is 300 GB/s.\n",
        encoding="utf-8",
    )
    (inbox / "04-sidecar.ceiling.json").write_text(
        json.dumps(
            {
                "measured_at_utc": "2026-11-30T11:00:00Z",
                "host_config_id": "ddr5-4800-df-interleave-off",
                "metric": "read_bw_gbps",
                "value": 300,
                "unit": "GB/s",
                "era": inf.E22_ERA_ID,
            }
        ),
        encoding="utf-8",
    )

    cfg = inf.default_host_config()
    by_src = {c.source: inf.evaluate_ceiling(c, cfg) for c in inf.load_inbox_ceilings(inbox)}

    assert by_src["01-header-fresh.md"].is_stale is False
    assert by_src["02-header-incomplete.md"].is_stale is True
    assert "missing_host_config_id" in by_src["02-header-incomplete.md"].reasons
    assert "missing_era" in by_src["02-header-incomplete.md"].reasons
    assert by_src["03-prose-untagged.md"].is_stale is True
    assert "missing_measured_at_utc" in by_src["03-prose-untagged.md"].reasons
    assert by_src["04-sidecar.ceiling.json"].is_stale is True
    assert by_src["04-sidecar.ceiling.json"].reasons == ("host_config_mismatch",)
    # The sidecar covers 04-sidecar.md so prose fallback does not duplicate it.
    assert "04-sidecar.md" not in by_src


def test_stub_campaign_pre_change_ceiling_triggers_remeasure_instead_of_second_abstention(tmp_path):
    """Acceptance test (DS41-W-23): pre-change ~220 GB/s ceiling triggers REMEASURE_STALE_CEILING."""
    repo = _git_repo(tmp_path / "wt")
    store = tmp_path / "store"
    inbox = store / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "10-ds41-read-ceiling.md").write_text(
        "---\n"
        "measured_at_utc: 2026-09-02T00:00:00Z\n"
        "host_config_id: pre-20260921-bios\n"
        "metric: cpu_read_bw_gbps\n"
        "value: 220\n"
        "unit: GB/s\n"
        "era: pre-20261129\n"
        "---\n"
        "# DS41 CPU Read Ceiling\n"
        "Measured read ceiling: ~220 GB/s.\n",
        encoding="utf-8",
    )

    cfg = inf.HostConfig(
        host_config_id=inf.E22_ERA_ID,
        last_host_config_change_utc="2026-11-29T00:00:00Z",
        era=inf.E22_ERA_ID,
    )
    guard = ss.SameStateGuard(1, lanes=1)
    inner = _CeilingAbstainer("Abstain: read bandwidth already near ~220 GB/s ceiling")
    planner = ss.GuardedPlanner(
        inner,
        guard,
        workspace=repo,
        lane="lane0",
        inbox_dir=inbox,
        host_config=cfg,
    )

    recorded_attempts = []
    outcomes = pipeline.run_pool(
        workers=[_worker(repo)],
        make_planner=lambda _w: planner,
        make_critic=lambda _w: None,
        build_context=lambda: _ctx(inbox, cfg),
        make_gate=lambda _w: (lambda _h, _p: (True, [])),
        make_measure=lambda _w: (lambda _h, _p: None),
        commit=lambda _w, _h, _p, _c: "x",
        record=lambda outcome: (
            setattr(outcome, "journal_receipt", {"attempt_id": f"att-{len(recorded_attempts) + 1}"}),
            recorded_attempts.append(outcome.to_attempt()),
            guard.observe(outcome),
        ),
        record_abandoned=lambda _w, _c: None,
        champion_head=lambda: "c0",
        reset_to_champion=lambda _w: "c0",
        iterations=2,
        should_stop=lambda: guard.tripped,
    )

    assert [o.status for o in outcomes] == ["abstained", inf.REMEASURE_STALE_CEILING]
    assert outcomes[1].status == loop.REMEASURE_STALE_CEILING
    assert outcomes[1].status == trial_lifecycle.OutcomeStatus.REMEASURE_STALE_CEILING.value
    assert not guard.tripped
    assert inner.calls == 1

    row = recorded_attempts[1]
    assert row["status"] == inf.REMEASURE_STALE_CEILING
    meta = row["remeasure_stale_ceiling"]
    assert meta["action"] == "REMEASURE_STALE_CEILING"
    assert meta["disposition"] == inf.REMEASURE_STALE_CEILING
    assert meta["prior_abstention_id"] == "att-1"
    assert meta["stale_ceilings"][0]["ceiling"]["value"] == 220.0
    assert "older_than_host_config_change" in meta["stale_ceilings"][0]["reasons"]
    assert pb.classify(outcomes[1]) == "success"
    assert serial_scheduling._iteration_class(outcomes[1].status) == "failed"


def test_skip_after_zero_still_intercepts_second_abstention_on_stale_ceiling(tmp_path):
    """Even with SameStateGuard skip_after=0, a second abstention on stale ceiling routes to REMEASURE_STALE_CEILING."""
    repo = _git_repo(tmp_path / "wt")
    inbox = tmp_path / "store" / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "10-stale.md").write_text(
        "# Legacy ceiling\n"
        "CPU read ceiling is ~220 GB/s.\n",
        encoding="utf-8",
    )

    cfg = inf.default_host_config()
    guard = ss.SameStateGuard(0, lanes=1)
    inner = _CeilingAbstainer("Abstaining due to ~220 GB/s read ceiling")
    planner = ss.GuardedPlanner(
        inner, guard, workspace=repo, lane="lane0", inbox_dir=inbox, host_config=cfg
    )

    first = loop.iterate(
        planner=planner,
        critic=None,
        context=_ctx(inbox, cfg),
        measure=lambda _h, _p: None,
        gate=lambda _h, _p: (True, []),
        commit=lambda _h, _p, _c: "x",
        record_abandoned=lambda _c: None,
    )
    second = loop.iterate(
        planner=planner,
        critic=None,
        context=_ctx(inbox, cfg),
        measure=lambda _h, _p: None,
        gate=lambda _h, _p: (True, []),
        commit=lambda _h, _p, _c: "x",
        record_abandoned=lambda _c: None,
    )

    assert first.status == "abstained"
    assert second.status == inf.REMEASURE_STALE_CEILING
    assert second.remeasure_stale_ceiling["action"] == "REMEASURE_STALE_CEILING"
    assert "missing_measured_at_utc" in second.remeasure_stale_ceiling["stale_ceilings"][0]["reasons"]


def test_fresh_post_change_ceiling_allows_normal_abstention(tmp_path):
    """Fresh post-change ceiling does NOT trigger REMEASURE_STALE_CEILING and allows normal abstention."""
    repo = _git_repo(tmp_path / "wt")
    inbox = tmp_path / "store" / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "10-fresh.md").write_text("# Fresh CPU read ceiling\n485.9 GB/s full-host.\n", encoding="utf-8")
    (inbox / "10-fresh.ceiling.json").write_text(
        json.dumps(
            {
                "measured_at_utc": "2026-11-30T01:00:00Z",
                "host_config_id": inf.E22_ERA_ID,
                "metric": "cpu_read_bw_gbps",
                "value": 485.9,
                "unit": "GB/s",
                "era": inf.E22_ERA_ID,
            }
        ),
        encoding="utf-8",
    )

    cfg = inf.default_host_config()

    # With skip_after=0: both abstentions proceed normally as "abstained".
    guard_off = ss.SameStateGuard(0, lanes=1)
    inner_off = _CeilingAbstainer("Abstain: saturated at 485.9 GB/s fresh ceiling")
    planner_off = ss.GuardedPlanner(
        inner_off, guard_off, workspace=repo, lane="lane0", inbox_dir=inbox, host_config=cfg
    )
    statuses_off = [
        loop.iterate(
            planner=planner_off,
            critic=None,
            context=_ctx(inbox, cfg),
            measure=lambda _h, _p: None,
            gate=lambda _h, _p: (True, []),
            commit=lambda _h, _p, _c: "x",
            record_abandoned=lambda _c: None,
        ).status
        for _ in range(2)
    ]
    assert statuses_off == ["abstained", "abstained"]
    assert inner_off.calls == 2

    # With skip_after=1: normal same-state skip applies, never REMEASURE_STALE_CEILING.
    guard_on = ss.SameStateGuard(1, lanes=1)
    inner_on = _CeilingAbstainer("Abstain: saturated at 485.9 GB/s fresh ceiling")
    planner_on = ss.GuardedPlanner(
        inner_on, guard_on, workspace=repo, lane="lane0", inbox_dir=inbox, host_config=cfg
    )
    first = loop.iterate(
        planner=planner_on,
        critic=None,
        context=_ctx(inbox, cfg),
        measure=lambda _h, _p: None,
        gate=lambda _h, _p: (True, []),
        commit=lambda _h, _p, _c: "x",
        record_abandoned=lambda _c: None,
    )
    second = loop.iterate(
        planner=planner_on,
        critic=None,
        context=_ctx(inbox, cfg),
        measure=lambda _h, _p: None,
        gate=lambda _h, _p: (True, []),
        commit=lambda _h, _p, _c: "x",
        record_abandoned=lambda _c: None,
    )
    assert first.status == "abstained"
    assert second.status == ss.PLANNER_SAME_STATE_SKIP


def test_remeasuring_inbox_ceiling_clears_gate_for_next_iteration(tmp_path):
    """After REMEASURE_STALE_CEILING, refreshing the inbox ceiling lets the planner re-run cleanly."""
    repo = _git_repo(tmp_path / "wt")
    inbox = tmp_path / "store" / "inbox"
    inbox.mkdir(parents=True)
    seed_file = inbox / "10-ceiling.md"
    seed_file.write_text(
        "---\n"
        "measured_at_utc: 2026-09-02T00:00:00Z\n"
        "host_config_id: pre-20260921\n"
        "metric: cpu_read_bw_gbps\n"
        "value: 220\n"
        "unit: GB/s\n"
        "era: pre-E22\n"
        "---\n"
        "Read ceiling: ~220 GB/s.\n",
        encoding="utf-8",
    )

    cfg = inf.default_host_config()
    guard = ss.SameStateGuard(1, lanes=1)
    inner = _CeilingAbstainer("Abstaining at ~220 GB/s ceiling")
    planner = ss.GuardedPlanner(
        inner, guard, workspace=repo, lane="lane0", inbox_dir=inbox, host_config=cfg
    )

    def _run_one():
        return loop.iterate(
            planner=planner,
            critic=None,
            context=_ctx(inbox, cfg),
            measure=lambda _h, _p: None,
            gate=lambda _h, _p: (True, []),
            commit=lambda _h, _p, _c: "x",
            record_abandoned=lambda _c: None,
        )

    assert _run_one().status == "abstained"
    assert _run_one().status == inf.REMEASURE_STALE_CEILING

    # Simulate re-measurement updating the seeded ceiling with fresh E22 evidence.
    seed_file.write_text(
        "---\n"
        "measured_at_utc: 2026-11-30T12:00:00Z\n"
        f"host_config_id: {inf.E22_ERA_ID}\n"
        "metric: cpu_read_bw_gbps\n"
        "value: 485.9\n"
        "unit: GB/s\n"
        f"era: {inf.E22_ERA_ID}\n"
        "---\n"
        "Read ceiling: 485.9 GB/s.\n",
        encoding="utf-8",
    )
    inner.reason = "Abstaining at 485.9 GB/s fresh ceiling"
    third = _run_one()
    assert third.status == "abstained"
    assert inner.calls == 2
