"""Resolve owned launch inputs into the existing serial runner's ordinary argv.

Enrollment describes workloads, not ownership of editable source trees. Only the
missing local ownership/request facts live in the owner map; no launch, build,
model read, resource claim, branch creation or promotion occurs here.
"""
from __future__ import annotations

import os
from pathlib import Path

from . import (archive, belief_context, champion, legacy_targets, planned_serving,
               resolved_recipe, serving)


def build_targets(resolved_path, owned_path, *, target_root, common_path=None, state_root=None):
    from . import campaign_cli, serial_run as sr

    resolved_path = Path(resolved_path).resolve()
    # Bound before the existing owning parser reads the same source document.
    sr._read(resolved_path)
    resolved = campaign_cli.load_previous(resolved_path)
    owners, _ = sr._json(Path(owned_path), limit=64 * 1024)
    if not isinstance(owners, dict) or not 0 < len(owners) <= 64:
        raise sr.SerialRefused("owned targets must be an object with 1–64 target aliases")
    if len(resolved.targets) > 64:
        raise sr.SerialRefused("resolved roster exceeds 64 targets")
    allowed_cpus = frozenset(resolved.resources.cpu_logical)
    if not allowed_cpus or len(allowed_cpus) > 4096:
        raise sr.SerialRefused("owned serving roster requires 1–4096 declared host CPUs")
    aliases = [alias for target in resolved.targets for alias in target.target_ids]
    if len(aliases) != len(set(aliases)):
        raise sr.SerialRefused("resolved roster has ambiguous target aliases")
    if set(owners) - set(aliases):
        raise sr.SerialRefused(f"owned aliases are not enrolled: {sorted(set(owners) - set(aliases))}")
    required = {"worktree", "anchor_build", "branch", "frozen_prompts"}
    optional = {"launch", "store", "cor_build", "calibrate_serving",
                "heldout_frozen_prompts", "calibrate_heldout", "allow_unverified_anchor",
                "focus_symbols"}
    for alias, owner in owners.items():
        if not isinstance(owner, dict) or required - owner.keys() or owner.keys() - required - optional:
            raise sr.SerialRefused(f"{alias}: expected ownership fields {sorted(required)} plus {sorted(optional)}")
        for key in required | (owner.keys() & {"launch", "store", "cor_build",
                                              "heldout_frozen_prompts"}):
            value = owner[key]
            if not isinstance(value, str) or not value.strip() or "\0" in value:
                raise sr.SerialRefused(f"{alias}: {key} must be nonempty text")
            if key != "branch" and not Path(value).is_absolute():
                raise sr.SerialRefused(f"{alias}: {key} must be an absolute path")
        count = owner.get("calibrate_serving")
        if count is not None and (type(count) is not int or count < 2):
            raise sr.SerialRefused(f"{alias}: calibrate_serving needs at least two launches")
        heldout_count = owner.get("calibrate_heldout")
        if heldout_count is not None and (type(heldout_count) is not int or heldout_count < 2):
            raise sr.SerialRefused(f"{alias}: calibrate_heldout needs at least two launches")
        if heldout_count is not None and "heldout_frozen_prompts" not in owner:
            raise sr.SerialRefused(f"{alias}: held-out calibration needs heldout_frozen_prompts")
        if type(owner.get("allow_unverified_anchor", False)) is not bool:
            raise sr.SerialRefused(f"{alias}: allow_unverified_anchor must be boolean")
        if "focus_symbols" in owner:
            symbols = owner["focus_symbols"]
            if (not isinstance(symbols, list)
                    or not 0 < len(symbols) <= belief_context.FOCUS_SYMBOLS_MAX):
                raise sr.SerialRefused(f"{alias}: focus_symbols must be a list of 1-"
                                       f"{belief_context.FOCUS_SYMBOLS_MAX} symbol names")
            try:
                [belief_context.focus_symbol(symbol) for symbol in symbols]
            except ValueError as exc:
                raise sr.SerialRefused(f"{alias}: {exc}") from exc
    common = ["--planner-model", dict(resolved.actors)["planner"],
              "--critic-model", dict(resolved.actors)["critic"]]
    if common_path is not None:
        extra, _ = sr._json(Path(common_path), limit=16 * 1024)
        if not isinstance(extra, list) or len(extra) > 64 or not all(isinstance(x, str) for x in extra):
            raise sr.SerialRefused("common args must be a bounded JSON string array")
        # Target/workload/resource identities are never overridden by common argv.
        valued = {"--workers", "--planner-model", "--planner-effort", "--critic-model",
                  "--critic-effort", "--pairs", "--serving-pairs", "--belief-root-repo",
                  # The mandatory belief reader's paths, deadlines and degraded-mode seed
                  # list (belief_context.py): reader configuration, never an identity.
                  "--belief-ledger", "--belief-known-good", "--belief-escalate-after-s",
                  "--belief-reader-timeout-s", "--preseeded-hypotheses",
                  "--shared-history-root", "--node-profile-level", "--actor-timeout-s",
                  # CPU windows (cpu_window.py): a claim-yield policy, not an identity.
                  "--cpu-held-intervals-v2", "--cpu-window-yield", "--cpu-window-wait-bound-s",
                  "--cpu-window-bus-agent",
                  # Whether measurements take the orchestrator's gpu-quiet lock
                  # (run.py --cpu-measurement-gpu-quiet): host hygiene, not an identity.
                  "--cpu-measurement-gpu-quiet",
                  # Post-keep measurement cadence (accumulate bench every N keeps,
                  # anchor-guard A/A window): a measurement schedule over the SAME
                  # lineage, never an identity (serial_run.MEASUREMENT_SCHEDULE_FLAGS).
                  *sr.MEASUREMENT_SCHEDULE_FLAGS,
                  # Lane -> target binding (lane_targets.py): which instance runs
                  # which target, plus a cross-target keep veto; never an identity
                  # (serial_run.LANE_BINDING_FLAGS).
                  *sr.LANE_BINDING_FLAGS,
                  # The opt-in long-context surface and the all-dimension keep gate /
                  # GPU claim posture: keep policy, never an identity
                  # (serial_run.LONGCTX_SURFACE_FLAGS, serial_run.KEEP_POLICY_FLAGS).
                  *sr.LONGCTX_SURFACE_FLAGS, *sr.KEEP_POLICY_FLAGS,
                  # Best-of-N author wall budgets (bestof.WallBudget): a time policy.
                  "--actor-authors-wall", "--actor-authors-panel-wall",
                  "--actor-authors-cancel-factor",
                  # Per-lane planner/author models (lane_actors.py): actor provenance,
                  # never a target/workload identity (serial_run.POOL_ACTOR_FLAGS).
                  "--lane-actor-models",
                  # The planner context arms (same exclusion, POOL_ACTOR_FLAGS): the
                  # seat's context cap, planner reasoning history, context bundle mode
                  # and author count -- actor provenance, never an identity.
                  "--actor-context-limit", "--actor-planner-reasoning-history",
                  "--actor-context-mode", "--actor-authors", "--actor-author-sandbox",
                  # Declared runtime arms and their evidence protocol (runtime_arms.py,
                  # P-AK-SEARCH-1-A4): a search policy over the SAME launch. Each arm is a
                  # single-field delta the child builds from the target's own launch; the
                  # launch, request and campaign documents are not overridden.
                  *sr.RUNTIME_PROTOCOL_FLAGS,
                  # AKX-AUTO-6: a champion-advance re-anchor (first child only; serial_run drops it
                  # from continuations) and the opt-in floor registry (serial_run.ANCHOR_EPOCH_FLAGS,
                  # serial_run.FLOOR_REGISTRY_FLAGS). Both are lineage policy, never an identity.
                  *sr.ANCHOR_EPOCH_FLAGS, *sr.FLOOR_REGISTRY_FLAGS}
        # Bare switches: instruments and rankers, never identities.
        switches = {"--rank-prior-experiments", "--no-rank-prior-experiments",
                    "--node-profile", "--no-node-profile",
                    "--require-serving-floor", "--serving-calibration-only",
                    *sr.RUNTIME_PROTOCOL_SWITCHES, *sr.FLOOR_REGISTRY_SWITCHES}
        iterator = iter(extra)
        for arg in iterator:
            flag, equals, value = arg.partition("=")
            if flag in switches and not equals:
                continue
            if flag not in valued:
                raise sr.SerialRefused(f"not a shared actor/measurement option: {flag}")
            value = value if equals else next(iterator, "")
            if not value or value.startswith("--") or "\0" in value:
                raise sr.SerialRefused(f"common argument {flag} has no valid value")
        common += extra
    retained_instruments = None
    state_path = Path(state_root if state_root is not None else Path(target_root).parent) / "serial-state.json"
    if state_path.exists():
        original, _ = sr._json(state_path)
        if original.get("schema") != sr.SERIAL_SCHEMA:
            raise sr.SerialRefused("original serial state schema differs")
        retained_instruments = original.get("serving_instruments", {})
        if (not isinstance(retained_instruments, dict)
                or any(not isinstance(key, str) or value not in (serving.LEGACY_INSTRUMENT,
                       serving.MATCHED_INSTRUMENT) for key, value in retained_instruments.items())):
            raise sr.SerialRefused("original serving instrument selection differs")
    targets, skipped = [], []
    for target in resolved.targets:
        selected = [alias for alias in target.target_ids if alias in owners]
        reason = (f"{target.status}: {', '.join(target.missing)}" if target.status != "ready"
                  else "no owned source/anchor/request inputs" if not selected
                  else "requires explicit single-backend enrollment" if target.execution.backend not in {"cpu", "gpu"}
                  else None)
        if reason:
            skipped.append({"target_ids": list(target.target_ids), "reason": reason})
            continue
        alias = selected[0]
        owner = owners[alias]
        if any(owners[other] != owner for other in selected[1:]):
            raise sr.SerialRefused(f"aliases for {alias} have conflicting ownership inputs")
        backend = target.execution.backend
        legacy_targets.select_target(resolved, alias, cpu_serving=backend == "cpu")
        launch_path = Path(owner.get("launch", target.execution.recipe.path))
        launch_body, launch_sha = sr._json(launch_path)
        if "launch" not in owner and launch_sha != target.execution.recipe.sha256:
            raise sr.SerialRefused(f"{alias}: enrolled recipe bytes changed")
        launch = resolved_recipe.CanonicalResolvedRecipe.from_dict(launch_body)
        if launch.backend != backend:
            raise sr.SerialRefused(f"{alias}: launch backend differs from enrollment")
        legacy_targets.validate_resources(resolved.resources, launch, backend=backend,
                                          environment=os.environ)
        if Path(launch.build_dir).resolve() != Path(owner["anchor_build"]).resolve():
            raise sr.SerialRefused(f"{alias}: launch differs from original anchor build")
        legacy_targets.validate_serving_workload(target, launch)
        prompts_body, _ = sr._json(Path(owner["frozen_prompts"]))
        try:
            prompts = planned_serving.FrozenPromptManifest.from_dict(prompts_body)
            prompts.requests(tuple(row.prompt_id for row in prompts.prompts), launch.template)
        except planned_serving.PlannedServingError as exc:
            raise sr.SerialRefused(f"{alias}: {exc}") from exc
        if len(prompts.prompts) != launch.template.np:
            raise sr.SerialRefused(f"{alias}: requests differ from selected serving concurrency")
        if owner.get("heldout_frozen_prompts"):
            from . import heldout_serving
            heldout_body, _ = sr._json(Path(owner["heldout_frozen_prompts"]))
            heldout_manifest = planned_serving.FrozenPromptManifest.from_dict(heldout_body)
            heldout = heldout_manifest.requests(
                tuple(row.prompt_id for row in heldout_manifest.prompts), launch.template)
            if len(heldout) != launch.template.np:
                raise sr.SerialRefused(f"{alias}: held-out requests differ from serving concurrency")
            try:
                heldout_serving.validate_requests(
                    launch.template,
                    prompts.requests(tuple(row.prompt_id for row in prompts.prompts), launch.template),
                    heldout)
            except ValueError as exc:
                raise sr.SerialRefused(f"{alias}: {exc}") from exc
        branch = owner["branch"]
        if branch.startswith("production-") or (backend == "cpu" and branch == champion.CANONICAL_BRANCH):
            raise sr.SerialRefused(f"{alias}: this serving target needs an experimental branch")
        # Full original target, including seed/production provenance and baseline,
        # scopes each automatically generated output namespace; aliases share it.
        root = Path(target_root).resolve() / sr._digest(target.to_dict())
        argv = ["--resolved-campaign", str(resolved_path), "--target-id", alias,
                "--model", target.execution.model.path,
                "--worktree", owner["worktree"], "--anchor-build", owner["anchor_build"],
                "--store", owner.get("store", str(root / "store")),
                "--worker-root", str(root / "workers"), "--worker-build-root", str(root / "builds"),
                f"--{backend}-serving-launch", str(launch_path),
                "--frozen-prompts", owner["frozen_prompts"]]
        if owner.get("heldout_frozen_prompts"):
            argv += ["--heldout-frozen-prompts", owner["heldout_frozen_prompts"]]
        if owner.get("cor_build"):
            argv += ["--cor-build", owner["cor_build"]]
        if backend == "cpu":
            if retained_instruments is not None:
                instrument = retained_instruments.get(alias, serving.LEGACY_INSTRUMENT)
            else:
                # A fresh unified CPU campaign always uses the session-paired
                # instrument. An identity-matching legacy floor proves only the
                # declared recipe/request, not a valid quiet lifecycle; it must
                # not select the new campaign's statistical contract. Existing
                # serial state remains pinned above for deterministic restart.
                instrument = serving.MATCHED_INSTRUMENT
            if instrument == serving.MATCHED_INSTRUMENT:
                argv += ["--serving-instrument", instrument]
        if branch != champion.CANONICAL_BRANCH:
            argv += ["--experimental-branch", branch]
        if owner.get("calibrate_serving") is not None:
            if backend == "cpu" and instrument == serving.MATCHED_INSTRUMENT \
                    and owner["calibrate_serving"] < serving.MATCHED_CALIBRATION_PAIRS:
                raise sr.SerialRefused(f"{alias}: matched calibration requires >=24 A/A pairs (48 launches)")
            argv += [f"--{backend}-calibrate-serving", str(owner["calibrate_serving"])]
        if owner.get("calibrate_heldout") is not None:
            if backend != "cpu":
                raise sr.SerialRefused(f"{alias}: held-out calibration is CPU serving only")
            if instrument == serving.MATCHED_INSTRUMENT \
                    and owner["calibrate_heldout"] < serving.MATCHED_CALIBRATION_PAIRS:
                raise sr.SerialRefused(f"{alias}: matched held-out calibration requires >=24 A/A pairs")
            argv += ["--cpu-calibrate-heldout", str(owner["calibrate_heldout"])]
        if owner.get("allow_unverified_anchor"):
            argv.append("--allow-unverified-anchor")
        # Belief redesign §7.5: the target's own symbols rank first in the planner's belief
        # section. Absent => the child argv is byte-identical to before.
        for symbol in sorted({belief_context.focus_symbol(s)
                              for s in owner.get("focus_symbols", ())}):
            argv += ["--belief-focus-symbol", symbol]
        targets.append(argv + common)
    if not targets:
        raise sr.SerialRefused(f"no ready owned executable targets: {skipped}")
    history_roots = [str(archive.CANONICAL_HISTORY_ROOT),
                     *[sr.option(row, "--store") for row in targets]]
    for row in targets:
        own = Path(sr.option(row, "--store")).resolve()
        for history in dict.fromkeys(history_roots):
            if Path(history).resolve() != own:
                row += ["--shared-history-root", history]
    return targets, skipped, tuple(sorted(allowed_cpus))
