#!/usr/bin/env python3
"""AK-ATTEMPT-DIGEST-1: offline journal replay measuring planner bundle index growth.

Zero GPU/CPU inference. Reads closed AutoKernel experiment stores (`mode=ro&immutable=1`)
via `ak_lesson_demote_replay`, replays every non-transient iteration chronologically per
`(store, epoch)` using the real `actor_context.materialize` bundle builder, and compares:
  - before: current variable-mode bundle (`attempts=None`, recency window in `already_tried`)
  - after:  context-folded variable-mode bundle (`attempts=all_epoch_attempts`,
            2-3 sentence digest catalog in `INDEX.md` + full per-call files in `attempts/`)

Budget: `growth_pct <= 10.0%` across the replayed journal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..loop import actor_context, actor_render, scratch, test_actor_context as fx
from . import ak_lesson_demote_replay as ldr

SCHEMA = "epyc.autokernel.attempt_digest_replay.v1"
BUDGET_MAX_GROWTH_PCT = 10.0


def _splice_prior_sections(base_sections: Sequence[actor_context.Section],
                           prior_rows: Sequence[Mapping[str, Any]]) -> tuple[str, int]:
    """Render `prior_rows` via `actor_render.render_context` and splice into `base_sections`.

    Returns `(context_text, attempts_visible_in_already_tried)`.
    """
    rendered = actor_render.render_context({
        "target": {"recipe": {"backend": "cpu"}},
        "prior_experiments": list(prior_rows),
    })
    prior_secs = {s.key: s for s in actor_context.split_sections(rendered)}
    at_sec = prior_secs.get("already_tried") or actor_context.Section("already_tried", "## Already tried\n(nothing yet)\n")
    visible_before = sum(
        1 for line in at_sec.text.splitlines()
        if line.startswith("- ") and not line.startswith("- … ")
    )

    out_parts: list[str] = []
    for sec in base_sections:
        if sec.key == "profile":
            if "superseded" in prior_secs:
                sup_txt = prior_secs["superseded"].text
                out_parts.append(sup_txt if sup_txt.endswith("\n\n") else sup_txt.rstrip("\n") + "\n\n")
            out_parts.append(sec.text)
        elif sec.key == "node_profile":
            out_parts.append(sec.text)
            for key in ("exhausted_families", "stagnant_families", "characterised"):
                if key in prior_secs:
                    txt = prior_secs[key].text
                    out_parts.append(txt if txt.endswith("\n\n") else txt.rstrip("\n") + "\n\n")
            at_txt = at_sec.text
            out_parts.append(at_txt if at_txt.endswith("\n\n") else at_txt.rstrip("\n") + "\n\n")
        elif sec.key == "already_tried":
            continue
        else:
            out_parts.append(sec.text)
    return "".join(out_parts), visible_before


def _recalled_window(hist_newest_first: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Simulate `run.prior_experiments` (`store.recall(limit=40)` + `_with_pinned_history`)."""
    prepared = []
    for row in hist_newest_first:
        r = dict(row)
        r["same_epoch"] = True
        r["stale_epoch"] = False
        prepared.append(r)
    recalled = prepared[:40]
    seen = {r.get("attempt_id") for r in recalled if r.get("attempt_id")}
    pinned = [
        r for r in prepared
        if r.get("status") in ("kept", "keep_candidate", "abstained", "measured_null")
        and r.get("attempt_id") not in seen
    ][:500]
    return [*recalled, *pinned]


def run_replay(*, ak_root: Path = ldr.DEFAULT_AUTOKERNEL_ROOT,
               max_episodes: int | None = None) -> dict[str, Any]:
    specs = ldr.discover_store_specs(ak_root)
    stores = [ldr.load_store_bundle(db, inbox) for db, inbox in specs]
    episodes = ldr.build_episodes(stores)
    if max_episodes is not None:
        episodes = episodes[:max_episodes]

    base_context_text = fx._real_context_text()
    base_sections = actor_context.split_sections(base_context_text)

    inputs = []
    for sb in stores:
        digest, size = ldr.sha256_file(sb.db_path)
        inputs.append({
            "path": str(sb.db_path),
            "kind": "experiments_db",
            "sha256": digest,
            "bytes": size,
            "entry_count": len(sb.rows),
        })
    inputs.sort(key=lambda item: item["path"])
    composite_sha256 = hashlib.sha256(
        json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    before_chars: list[int] = []
    after_chars: list[int] = []
    vis_before_list: list[int] = []
    vis_after_list: list[int] = []
    per_store: dict[str, dict[str, Any]] = {}
    digest_sentence_violations = 0
    missing_attempt_files = 0

    with tempfile.TemporaryDirectory(prefix="ak-attempt-digest-replay-") as tmp:
        tmp_path = Path(tmp)
        reg = scratch.ScratchRegistry(tmp_path / "scratch", {"run_id": "ak-digest-replay"}, 0)
        bundle_parent = tmp_path / "bundles"
        bundle_parent.mkdir()

        for ep in episodes:
            store_key = ep["store"]
            st_stat = per_store.setdefault(store_key, {
                "store": store_key,
                "epochs": 0,
                "iterations": 0,
                "index_chars_before_total": 0,
                "index_chars_after_total": 0,
                "attempts_visible_before_total": 0,
                "attempts_visible_after_total": 0,
            })
            st_stat["epochs"] += 1

            hist_newest: list[dict[str, Any]] = []
            for row in ep["rows"]:
                prior_window = _recalled_window(hist_newest)
                ctx_text, vis_before = _splice_prior_sections(base_sections, prior_window)

                with reg.scope("call", "replay-before") as scope_b:
                    bundle_b = actor_context.materialize(
                        ctx_text, bundle_parent, role="planner", scope=scope_b, attempts=None
                    )
                    b_chars = len(bundle_b.index)

                all_attempts = [dict(h, same_epoch=True, stale_epoch=False) for h in hist_newest]
                with reg.scope("call", "replay-after") as scope_a:
                    bundle_a = actor_context.materialize(
                        ctx_text, bundle_parent, role="planner", scope=scope_a,
                        attempts=all_attempts or None,
                    )
                    a_chars = len(bundle_a.index)
                    if all_attempts:
                        att_dir = bundle_a.directory / actor_context.ATTEMPTS_DIR
                        written = len(list(att_dir.iterdir())) if att_dir.is_dir() else 0
                        if written != len(all_attempts):
                            missing_attempt_files += abs(len(all_attempts) - written)
                        for line in bundle_a.index.splitlines():
                            if line.startswith("- Tried "):
                                sents = [s for s in line.split(". ") if s.strip()]
                                if not (2 <= len(sents) <= 4):
                                    digest_sentence_violations += 1

                vis_after = len(all_attempts)
                before_chars.append(b_chars)
                after_chars.append(a_chars)
                vis_before_list.append(vis_before)
                vis_after_list.append(vis_after)

                st_stat["iterations"] += 1
                st_stat["index_chars_before_total"] += b_chars
                st_stat["index_chars_after_total"] += a_chars
                st_stat["attempts_visible_before_total"] += vis_before
                st_stat["attempts_visible_after_total"] += vis_after

                hist_newest.insert(0, dict(row))

    tot_before = sum(before_chars)
    tot_after = sum(after_chars)
    growth_pct = ((tot_after - tot_before) / tot_before * 100.0) if tot_before else 0.0

    store_rows = []
    for st_stat in sorted(per_store.values(), key=lambda x: x["store"]):
        sb = st_stat["index_chars_before_total"]
        sa = st_stat["index_chars_after_total"]
        it = st_stat["iterations"]
        store_rows.append({
            **st_stat,
            "index_chars_before_mean": round(sb / it, 2) if it else 0.0,
            "index_chars_after_mean": round(sa / it, 2) if it else 0.0,
            "growth_pct": round(((sa - sb) / sb * 100.0), 3) if sb else 0.0,
            "attempts_visible_before_mean": round(st_stat["attempts_visible_before_total"] / it, 2) if it else 0.0,
            "attempts_visible_after_mean": round(st_stat["attempts_visible_after_total"] / it, 2) if it else 0.0,
        })

    iters = len(before_chars)
    return {
        "schema": SCHEMA,
        "task_id": "AK-ATTEMPT-DIGEST-1",
        "handoff": "handoffs/active/autokernel-loop.md",
        "sources": ["intake-2874"],
        "zero_inference": True,
        "journal_digest": {
            "composite_sha256": composite_sha256,
            "experiments_db_files": len(stores),
            "episodes_replayed": len(episodes),
            "iterations_replayed": iters,
            "inputs": inputs,
        },
        "comparison": {
            "index_chars_before_total": tot_before,
            "index_chars_after_total": tot_after,
            "index_chars_before": round(statistics.mean(before_chars), 2) if iters else 0.0,
            "index_chars_after": round(statistics.mean(after_chars), 2) if iters else 0.0,
            "index_chars_before_median": statistics.median(before_chars) if iters else 0,
            "index_chars_after_median": statistics.median(after_chars) if iters else 0,
            "growth_pct": round(growth_pct, 3),
            "attempts_visible_before_total": sum(vis_before_list),
            "attempts_visible_after_total": sum(vis_after_list),
            "attempts_visible_before": round(statistics.mean(vis_before_list), 2) if iters else 0.0,
            "attempts_visible_after": round(statistics.mean(vis_after_list), 2) if iters else 0.0,
            "attempts_visible_before_max": max(vis_before_list) if iters else 0,
            "attempts_visible_after_max": max(vis_after_list) if iters else 0,
        },
        "invariants": {
            "budget_max_growth_pct": BUDGET_MAX_GROWTH_PCT,
            "budget_met": growth_pct <= BUDGET_MAX_GROWTH_PCT,
            "digest_sentence_violations": digest_sentence_violations,
            "missing_attempt_files": missing_attempt_files,
        },
        "per_store": store_rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--autokernel-root", type=Path, default=ldr.DEFAULT_AUTOKERNEL_ROOT)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--out", type=Path, required=False)
    args = ap.parse_args(argv)
    result = run_replay(ak_root=args.autokernel_root, max_episodes=args.max_episodes)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
