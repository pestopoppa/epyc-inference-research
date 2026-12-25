"""Shared serving preparation test fixtures."""
import time
from dataclasses import replace

from ..evaluator import api
from ..evaluator import statistics as st
from ..loop import experiment_plan as ep
from ..loop import measurement_capture as mc
from ..loop import observation_binding as ob
from ..loop import planned_serving as ps
from ..loop import scheduling, serving
from ..loop import serving_preparation as prep
from ..loop.resolved_recipe import resolve_canonical_launch
from . import experiment_plan_fixtures as _experiment_plan
from . import unified_planner_fixtures as _unified_planner
from . import unified_worker_fixtures as _worker


def stopping_rule(*, ceiling=20):
    return st.StoppingRule(
        rule_id="ak-stop-1", final_table="t1a_paired_block_table",
        decisions=(("evidence_threshold_crossed", "compose_into_champion_lineage"),
                   ("extension_exhausted", "abandon"),
                   ("block_ceiling_reached", "abandon")),
        extension=st.BoundedExtension(max_rounds=1, blocks_per_round=5),
        max_blocks_per_candidate=ceiling)


def statistics():
    rule = stopping_rule()
    controls = api.CampaignControls(
        calibration_block_count=2, contribution_floor=0.10, max_candidates=10,
        confirmation_admission_count=2, max_blocks_per_candidate=20,
        storage_floor_bytes_free=10 * 2 ** 30)
    return prep.ServingStatisticsDeclaration(
        "original-seed", controls, rule,
        st.StoppingRuleCommitment.commit(rule, campaign_id="calibration-campaign",
                                         committed_at="2026-09-09T00:00:00+00:00"),
        st.StratumSplitRule("split-original", "original-seed", 0.25,
                            st.RotationSchedule("bundle-rotation", 1)),
        "sign_martingale_predictable_lambda/v1", st.EFFECT_SCALE_RELATIVE,
        "improvement", 0.0,
        st.OwningProtocolRepRule("explicit-fixture-protocol", st.REP_RULE_FLOOR, 5,
                                 "fixture declaration: original independent blocks"))


def neutral_copy(anchor):
    artifacts = {"model": anchor.model.to_dict(), "drafter": None,
                 "executable": {**anchor.executable.to_dict(),
                                "path": "/private-copy/bin/llama-server"},
                 "dsos": [item.to_dict() for item in anchor.dsos]}
    candidate = resolve_canonical_launch(
        anchor.template, build_dir="/private-copy",
        command_argv=("/private-copy/bin/llama-server", *anchor.command_argv[1:]),
        topology_prefix=anchor.topology_prefix, launch_environment=dict(anchor.launch_env),
        artifact_identities=artifacts, backend=anchor.backend,
        environment_policy=anchor.environment_policy, port=anchor.port,
        runtime_binary_dir="/private-copy/bin", runtime_ld_paths=anchor.runtime_ld_paths,
        provenance={**dict(anchor.provenance),
                    "material": "explicit-byte-identical-copy"})
    return prep.PreparationArmPair("neutral", anchor, candidate, "original-copy-reference")


def declaration(*, neutral=False, max_attempts=1):
    anchor = _unified_planner.canonical_recipe()
    return prep.ServingPreparationDeclaration(
        "calibration-original", "calibration-campaign", "1" * 64,
        "2026-09-09T00:00:01+00:00",
        {"backend": "cpu", "phase": "decode", "cell_class": "serving",
         "model_sha256": anchor.model.sha256, "quant": "explicit-Q8_0",
         "metric": "aggregate_tok_s", "metric_direction": "higher_better",
         "estimator_id": "original-estimator", "epoch": "original-epoch"},
        statistics(), prep.PreparationArmPair("aa", anchor, anchor, None),
        neutral_copy(anchor) if neutral else None, "2" * 64,
        scheduling.ResourceVector(0.5, (), 1024), 60, 5,
        {"original-owner": "3" * 64},
        prep.PreparationRetryPolicy(max_attempts, ("failed", "contaminated")))


def request(tmp_path, *, kind="aa", block_start=0, blocks=2, attempt=0, max_attempts=1):
    original = declaration(neutral=kind == "neutral", max_attempts=max_attempts)
    pair = original.aa_pair if kind == "aa" else original.neutral_pair
    prompts = _worker._prompt(pair.anchor.template)
    original = replace(original, prompt_manifest_digest=prep._digest(prompts.to_dict()))
    store = mc.ArtifactStore(tmp_path / "instrument")
    try:
        loaded = ob.seal_loaded_instrument(store=store, measurement_callable=serving._measure_once,
            fence_clock=time.monotonic, serving_timer=time.time).to_dict()
    finally:
        store.close()
    plan = _experiment_plan.plan_dict(n=blocks, instrument="serving", unit="process")
    plan.update(schema=ep.PLAN_SCHEMA_V2, phase="observation", record_class="observation",
        intended_use="explore", campaign_id=original.campaign_id,
        target_revision=original.target_revision, epoch=original.frame["epoch"],
        metric=original.frame["metric"], estimator_id=original.frame["estimator_id"],
        metric_direction="higher", changed_factors=[], calibration_ref=None,
        loaded_instrument=loaded, stopping={"kind": "fixed_n", "n_per_arm": blocks, "paired": True},
        anchor_identity=ps.arm_identity(pair.anchor.template, pair.anchor, loaded_instrument=loaded),
        candidate_identity=ps.arm_identity(pair.candidate.template, pair.candidate, loaded_instrument=loaded))
    schedule = st.OrderSchedule.derive(campaign_seed=original.statistics.campaign_seed,
        candidate_id=f"{original.declaration_id}:{kind}",
        base_blocks=original.statistics.controls.calibration_block_count, attempt=attempt)
    units, membership = [], []
    for local in range(blocks):
        index = local + block_start
        arms = ("anchor", "candidate") if schedule.order_for(index) == st.ORDER_ANCHOR_FIRST else (
            "candidate", "anchor")
        material = f"explicit-material-{kind}-{index}"
        row = {"block_index": index, "material_unit_id": material,
               "stratum": original.statistics.split_rule.assign(material)}
        for offset, arm in enumerate(arms):
            unit_id = f"{kind}-{index}-{arm}-attempt-{attempt}"
            row[f"{arm}_unit_id"] = unit_id
            units.append({"unit_id": unit_id, "arm": arm, "process_id": f"process:{unit_id}",
                "expected_prompt_ids": ["p1"], "order_index": 2 * local + offset, "pair_id": local})
        membership.append(row)
    plan["expected_units"] = units
    stage = scheduling.StageProposal(f"calibration:{kind}:{block_start}:attempt:{attempt}", 1.0, "cpu",
        original.target_revision, "original-alias", None, False, None, "calibration", 30,
        original.resources, True, original.digest, "calibration", False, (), False)
    return prep.CalibrationPreparationRequest(original, kind, ep.ExperimentPlan.from_dict(plan),
                                             prompts, tuple(membership), stage, attempt)
