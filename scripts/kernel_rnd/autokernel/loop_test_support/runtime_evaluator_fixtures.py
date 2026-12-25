"""Synthetic evaluator inputs used by runtime admission tests."""

from __future__ import annotations

import hashlib
import random

from autokernel.evaluator import api
from autokernel.evaluator import statistics as st

from .. import schemas as S

PASS = S.Check(S.PASS)


V8_COMMIT = "67a433bf45a8a091d83b4ea0b32ff0735fd51800"


def sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def anchor() -> api.AnchorIdentity:
    return api.AnchorIdentity(
        source_commit=V8_COMMIT,
        binary_sha256=sha("anchor-binary"),
        linkage_sha256=sha("anchor-linkage"),
        measurement_event_ids=("ake-anchor-0001",),
    )


def controls(**overrides) -> api.ControlPanel:
    kwargs = dict(positive=PASS, neutral=PASS, degraded_negative=PASS, aa=PASS,
                  historical_replay=PASS)
    kwargs.update(overrides)
    return api.ControlPanel(**kwargs)


def recipe() -> api.RecipeReceipt:
    return api.RecipeReceipt(
        constructor_id="ak.microbench.llama_gpu.decode/v1",
        constructor_sha256=sha("recipe-constructor"),
        argv_sha256=sha("argv"),
    )


def window(**overrides) -> api.WindowAttestations:
    kwargs = dict(
        resource_claim_receipt="gpu_device.mi210_0:claim-20260803T1200Z-8801",
        resource_claim_open=PASS,
        resource_claim_close=PASS,
        resource_claim_same_holder=PASS,
        no_concurrent_inference=PASS,
        preflight_attestation_ref="ake-preflight-0007",
        host_receipt="host-health-20260803T1159Z",
        host_health=PASS,
        anchor_at_open=anchor(),
        anchor_at_close=anchor(),
        anchor_gate=PASS,
        evaluator_bundle=PASS,
        runtime_source_label=PASS,
        recipe=recipe(),
        storage_open=PASS,
        storage_close=PASS,
        strata=PASS,
        stopping_rule_id="ak.stopping.bounded_extension/v1",
        rule_immutability=PASS,
        order_randomized=PASS,
        order_seed="campaign-seed-4711",
        aa_cadence=PASS,
        controls=controls(),
        calibration=PASS,
        control_definitions_immutable=PASS,
        raw_evidence_ref="data/ak-gpu-1/raw/akc-0001/",
    )
    kwargs.update(overrides)
    return api.WindowAttestations(**kwargs)


CAMPAIGN_SEED = "campaign-seed-0001"


SCALE = st.EFFECT_SCALE_RELATIVE


HIGHER = "higher_better"


def make_blocks(n, *, effect, noise, seed, stratum=api.STRATUM_SELECTION,
                unit_prefix="u", start=0, base=100.0, reps=3):
    """`n` paired blocks whose true relative effect is `effect`.

    The two arms are drawn independently around the same base, so the A/A
    fixture (`effect=0`) has exactly the dispersion a real A/A control would.
    """
    rng = random.Random(seed)
    out = []
    for i in range(n):
        anchor = tuple(base + rng.gauss(0, noise * base) for _ in range(reps))
        a_med = sorted(anchor)[reps // 2]
        cand = tuple(a_med * (1.0 + effect) + rng.gauss(0, noise * base)
                     for _ in range(reps))
        idx = start + i
        out.append(st.PairedBlock(
            block_index=idx, unit_id=f"{unit_prefix}-{idx}", stratum=stratum,
            order=st.ORDER_ANCHOR_FIRST if idx % 2 == 0 else st.ORDER_CANDIDATE_FIRST,
            anchor_samples=anchor, candidate_samples=cand))
    return tuple(out)


def make_rule(*, max_rounds=1, blocks_per_round=5, ceiling=20, futility=None):
    return st.StoppingRule(
        rule_id="ak-stop-1", final_table="t1a_paired_block_table",
        decisions=(("evidence_threshold_crossed", "compose_into_champion_lineage"),
                   ("extension_exhausted", "abandon"),
                   ("block_ceiling_reached", "abandon"))
        + ((("futility_stop", "abandon"),) if futility is not None else ()),
        extension=st.BoundedExtension(max_rounds=max_rounds,
                                      blocks_per_round=blocks_per_round),
        max_blocks_per_candidate=ceiling, futility=futility)


def make_controls(**over):
    kwargs = dict(calibration_block_count=200, contribution_floor=0.10, max_candidates=10,
                  confirmation_admission_count=2, max_blocks_per_candidate=20,
                  storage_floor_bytes_free=10 * 2 ** 30)
    kwargs.update(over)
    return api.CampaignControls(**kwargs)


def make_inputs(**over):
    construction = over.pop("construction",
                            st.select_construction("sign_martingale_predictable_lambda/v1"))
    rule = over.pop("stopping_rule", make_rule())
    controls = over.pop("controls", make_controls())
    kwargs = dict(
        backend="llama_cpu", phase="decode", cell_class="microbench_op",
        campaign_seed=CAMPAIGN_SEED, controls=controls, stopping_rule=rule,
        construction=construction, effect_scale=SCALE, metric_direction=HIGHER,
        hypothesis=st.HYPOTHESIS_IMPROVEMENT, margin=0.0,
        aa_blocks=make_blocks(200, effect=0.0, noise=0.01, seed=1, unit_prefix="aa"),
        neutral_blocks=make_blocks(60, effect=0.0, noise=0.01, seed=2, unit_prefix="nt"),
        anchor_calibration_values=_anchor_values(),
        samples_ref="ak-raw://calibration/0001")
    kwargs.update(over)
    return st.CalibrationInputs(**kwargs)


def _anchor_values(n=200, seed=3, base=100.0, sd=1.0):
    rng = random.Random(seed)
    return tuple(base + rng.gauss(0, sd) for _ in range(n))
