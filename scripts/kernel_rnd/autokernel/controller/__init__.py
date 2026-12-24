"""autokernel.controller — the hypothesis plane.

WHAT IS LEFT HERE, AND WHY
--------------------------
This package used to hold the AK4 planner/critic/controller plane: `composition`,
`context`, `critic`, `fingerprint`, `guards`, `oracles`, `planner`, `selection`
and `state_machine` — about 20,000 lines encoding research *strategy* in Python.
It was removed on 2026-08-04 and is recoverable from the tag
`autokernel-preserve-20260804`.

The reason is not that strategy-in-code is wrong in principle. It is that
`selection.py` encoded 22 rejection codes and **zero domain knowledge about what
makes an EPYC or MI210 kernel fast**, and `campaign.py`'s real import closure
reached none of this plane — the loop was drivable without any of it. Against
`karpathy/autoresearch`, whose equivalent control surface is 114 lines of prose in
a `program.md` a human edits, 20,000 lines of scaffolding around an empty centre
is the wrong trade. Ours is `../loop/program.md`.

WHAT SURVIVES, AND WHY IT IS NOT STRATEGY
-----------------------------------------
`hypotheses` and `do_not_repeat` are MEMORY, not strategy. They exist because the
operator asked for one specific thing — *"I want to be able to drop in hypotheses,
but ultimately it's the agents that have to iterate on ideas / modifications /
tweaks to find what works"* — and because a loop that cannot tell "tried and
failed" from "never tried" re-runs dead ideas until someone notices.

  * `hypotheses` — the operator-editable store (read-only here), `Hypothesis`,
    `Attempt`, the ledger fold and `trace()`. A falsifier is optional when the
    operator writes an entry and mandatory before a claim is spent on it, so the
    discipline that stops an agent chasing a dead idea does not become a barrier to
    writing one down. The adoption WRITE path was removed (C3-04, no callers); the
    `Adoption` record and its fold remain so old ledgers still decode.
  * `do_not_repeat` — the ledger `check_do_not_repeat()` had always consumed and
    that nothing had ever built. A negative result against an anchor that has
    since moved is a SUPERSEDED_FACT, not a MATCHED_NEGATIVE; a measurement taken
    under contention is CONFOUNDED_RESULT and closes nothing.

Neither decides what to try next. That is the agent's job, per the operator, and
that is the whole point of the removal above.

`authoring_contract` is the deliberate off-campaign-path adapter seam. It
provides prompt hygiene, priced context, reversible log compaction, and
structured external-number validation without selecting work or calling a
model, so it does not restore the deleted strategy plane.

`reward_monitor` is another explicit off-path seam. It names the C6
sabotage/sandbagging threat, derives the complete evaluated search tree from raw
journal events (including discarded higher-scoring variants), requires
monitor-awareness and reasoning-trace visibility, reduces a complete repeated/model
panel, and calibrates a declared false-positive-rate budget. It calls no model and
cannot stamp correctness.

`arena_adapter` is the INF-03 off-path framework bridge. It pins the GEAK and
AgentKernelArena sources, proves the physical gfx90a identity, binds C4 through
the authoring contract, and registers whole-agent task launchers. It never
imports into campaign #1 and never converts an arena score into a verdict.

`champion` and `sequencer` restore only the narrow AK4 lifecycle seam: project
validated banked candidates, reject incompatible source evidence, request one
real combined rebuild/evaluation through an injected runner, and preserve exact
champion/production-anchor lineage. They contain no proposal strategy, source
mutation, build, benchmark, process, release, or production-write capability and
remain deliberately unbound here, so campaign #1 cannot import them through the
controller package.

CURRENT MODULE MAP (C3-07; supersedes any "four-file" reading of this package)
--------------------------------------------------------------------------------
The package is no longer just the two memory modules above.  It also holds the
off-path discovery/arena/GPU-evidence plane, grouped by role:

  * discovery: `discovery_controller` (contains `CodexPlanner`/`ClaudeCritic`
    and portfolio-binding ranking, so it DOES select work, unlike the memory
    modules), `discovery_supervisor[_secure]`, `discovery_deployment[_factory]`,
    `discovery_static_registry`, `discovery_owned_cgroup`, `discovery_telemetry`.
  * GPU source evidence: `gpu_source_evidence`, `gpu_source_adapter`,
    `gpu_source_proofs`, `gpu_utilization`, `gpu_residency_sampler`,
    `gpu_hot_residency_runner`, `gpu_load_admission`, `hip_decision_grade[_worker]`.
  * arenas/actors: `arena_*`, `geak_v1_arena`, `k_search_arena`,
    `kernelfoundry_arena`, `xe_forge_arena`, `evoengineer_arena`,
    `claude_codex_actor_critic`, `claude_fable5_critic_actor`,
    `codex_container_actor`, `hip_authoring_arm`.
  * loop/experiment support: `loop_experiments`, `loop_experiment_runner`,
    `loop_scaffold_runner`, `experiments`, `rung_confirm`, `rung_routing`,
    `multi_draw`, `keep_drought`, `run_budget`, `inbox`.
  * build/anchor/admission: `build_recipe`, `build_store_lookup`,
    `composite_build`, `anchor_integrity`, `admissibility_policy`,
    `gate_parameters`, `workload_contract`, `surface_recipes`.
See `ARENA_INTEGRATION.md` for the arena seam; the module list is by directory
listing, not exhaustive prose -- `ls controller/` is authoritative.

THE LEGACY CAMPAIGN DRIVER (2026-08-04 .. 2026-11-02)
----------------------------------------------------
From 2026-08-04 the legacy `campaign.py` driver imported both and acquired its
region claim through `hypotheses.claim_for_hypothesis` (`campaign.py
--hypothesis`), with `do_not_repeat` behind `authorize_claim(ledger=…)`. That
driver, its `--hypothesis` drop-in path and the `HYPOTHESES.md` runbook were
retired on 2026-11-02 (C5-05); the live entry point is `loop/run.py`. The store,
the gate and the ledger remain here unchanged: neither module ranks anything, and
neither is consulted about what to try.

Governing instrument: `epyc-root/measurement/protocols/kernel-research.md`
(Annex K, **P-AK-SEARCH-1**, RATIFIED 2026-08-03).
"""
from __future__ import annotations

from . import do_not_repeat, hypotheses

__all__ = ["do_not_repeat", "hypotheses"]
