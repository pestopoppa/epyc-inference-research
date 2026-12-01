"""Unit and artifact-contract tests for scripts/benchmark/kv_nondet_first_diff.py."""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_BENCH = REPO_ROOT / "scripts" / "benchmark"
if str(SCRIPTS_BENCH) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_BENCH))

import kv_nondet_first_diff as mod  # noqa: E402

DURABLE_JSON = REPO_ROOT / "data" / "c26-campaign-20261130" / "KV-NONDET-FIRST-DIFF.json"


# ---------------------------------------------------------------------------
# 1. Core comparison & parsing primitives
# ---------------------------------------------------------------------------


def test_compare_token_sequences_exact_and_divergent() -> None:
    eq = mod.compare_token_sequences([10, 20, 30], [10, 20, 30])
    assert eq["exact_match"] is True
    assert eq["first_diff_token_idx"] is None
    assert eq["prefix_match_len"] == 3

    diff = mod.compare_token_sequences([10, 20, 30, 40], [10, 20, 99, 40])
    assert diff["exact_match"] is False
    assert diff["first_diff_token_idx"] == 2
    assert diff["tok_a"] == 30
    assert diff["tok_b"] == 99

    short = mod.compare_token_sequences([10, 20], [10, 20, 30])
    assert short["exact_match"] is False
    assert short["first_diff_token_idx"] == 2
    assert short["tok_a"] is None
    assert short["tok_b"] == 30


def test_compare_sha_repeats_counts() -> None:
    same = mod.compare_sha_repeats(["aaa", "aaa", "aaa", "aaa", "aaa"])
    assert same["n_runs"] == 5
    assert same["n_pairs"] == 10
    assert same["n_unique_shas"] == 1
    assert same["mismatches_vs_first"] == 0
    assert same["pairwise_mismatches"] == 0
    assert same["within_width_variation_detected"] is False

    drifted = mod.compare_sha_repeats(["aaa", "bbb", "aaa", "ccc", "ddd"])
    assert drifted["n_unique_shas"] == 4
    assert drifted["mismatches_vs_first"] == 3
    assert drifted["pairwise_mismatches"] == 9
    assert drifted["within_width_variation_detected"] is True


def test_parse_and_compare_cb_eval_traces() -> None:
    log_a = "\n".join(
        [
            "step=0 idx=0 node=node_0 op=GET_ROWS sha256=1111aaaa",
            "step=0 idx=1 node=node_1 op=RMS_NORM sha256=2222bbbb",
            "step=0 idx=2 node=node_13 op=MUL_MAT sha256=3333cccc",
            "step=0 idx=3 node=node_14 op=ADD sha256=4444dddd",
        ]
    )
    log_b = "\n".join(
        [
            "step=0 idx=0 node=node_0 op=GET_ROWS sha256=1111aaaa",
            "step=0 idx=1 node=node_1 op=RMS_NORM sha256=2222bbbb",
            "step=0 idx=2 node=node_13 op=MUL_MAT sha256=9999eeee",
            "step=0 idx=3 node=node_14 op=ADD sha256=8888ffff",
        ]
    )
    ta = mod.parse_cb_eval_log(log_a)
    tb = mod.parse_cb_eval_log(log_b)
    assert len(ta) == 4
    assert mod.compare_node_hash_traces(ta, ta)["exact_match"] is True

    cmp = mod.compare_node_hash_traces(ta, tb)
    assert cmp["exact_match"] is False
    assert cmp["first_different_op"] == "node_13 (MUL_MAT)"
    assert cmp["first_different_node"] == "node_13"
    assert cmp["first_different_idx"] == 2
    assert cmp["n_nodes_differing"] == 2


def test_clean_float_prevents_long_digit_runs() -> None:
    assert mod.clean_float(None) is None
    assert mod.clean_float(0.0) == 0.0
    val = mod.clean_float(2.1472435295581818)
    assert val == pytest.approx(2.14724, rel=1e-5)
    assert len(str(val).split(".")[-1]) <= 6


# ---------------------------------------------------------------------------
# 2. Classification separation & cb_eval end-to-end replay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("repeat_pair", "width_pair", "missing", "expected"),
    [
        (
            {"status": "evaluated", "within_width_variation_detected": False},
            {"status": "evaluated", "width_dependent_difference_detected": False},
            [],
            "deterministic_exact_match",
        ),
        (
            {"status": "evaluated", "within_width_variation_detected": False},
            {"status": "missing_inputs", "width_dependent_difference_detected": None},
            ["width_1_arm_missing"],
            "deterministic_exact_match",
        ),
        (
            {"status": "evaluated", "within_width_variation_detected": True},
            {"status": "missing_inputs", "width_dependent_difference_detected": None},
            ["width_1_arm_missing"],
            "within_width_nondeterminism",
        ),
        (
            {"status": "evaluated", "within_width_variation_detected": False},
            {"status": "evaluated", "width_dependent_difference_detected": True},
            [],
            "width_dependent_route_difference",
        ),
        (
            {"status": "evaluated", "within_width_variation_detected": True},
            {"status": "evaluated", "width_dependent_difference_detected": True},
            [],
            "within_width_plus_cross_width_confounded",
        ),
        (
            {"status": "missing_inputs", "within_width_variation_detected": None},
            {"status": "evaluated", "width_dependent_difference_detected": True},
            ["repeat_missing"],
            "width_dependent_uncontrolled_repeat",
        ),
        (
            {"status": "missing_inputs", "within_width_variation_detected": None},
            {"status": "missing_inputs", "width_dependent_difference_detected": None},
            ["all_missing"],
            "insufficient_inputs",
        ),
    ],
)
def test_classify_replay_branches(
    repeat_pair: dict,
    width_pair: dict,
    missing: list[str],
    expected: str,
) -> None:
    assert mod.classify_replay(repeat_pair, width_pair, missing) == expected


def test_replay_from_cb_eval_logs_separates_within_vs_cross_width() -> None:
    base_log = (
        "step=0 idx=0 node=blk.0.attn_norm op=RMS_NORM sha256=aaaa1111\n"
        "step=0 idx=1 node=blk.0.attn_k op=MUL_MAT sha256=bbbb2222\n"
        "step=0 idx=2 node=blk.0.fattn op=FLASH_ATTN_EXT sha256=cccc3333\n"
    )
    atomic_drift_log = (
        "step=0 idx=0 node=blk.0.attn_norm op=RMS_NORM sha256=aaaa1111\n"
        "step=0 idx=1 node=blk.0.attn_k op=MUL_MAT sha256=deadbeef\n"
        "step=0 idx=2 node=blk.0.fattn op=FLASH_ATTN_EXT sha256=feedface\n"
    )
    wide_route_diff_log = (
        "step=0 idx=0 node=blk.0.attn_norm op=RMS_NORM sha256=aaaa1111\n"
        "step=0 idx=1 node=blk.0.attn_k op=MUL_MAT sha256=bbbb2222\n"
        "step=0 idx=2 node=blk.0.fattn op=FLASH_ATTN_EXT sha256=99998888\n"
    )

    # Clean width-dependent route difference (repeat exact, cross-width diverges at FA)
    r_width = mod.replay_from_cb_eval_logs(
        replay_id="syn_width_diff",
        title="Synthetic width-dependent FA divergence",
        prompt_text="Long prompt bytes for deterministic replay",
        device="MI210",
        era="c26",
        env={"GGML_HIP_Q8_SKINNY_DET": "1", "GGML_HIP_Q8_MF_DET": "1", "GGML_HIP_VATTN_RF": "7"},
        width_narrow=1,
        width_wide=8,
        repeat_log_a=base_log,
        repeat_log_b=base_log,
        wide_log=wide_route_diff_log,
    )
    assert r_width["classification"] == "width_dependent_route_difference"
    assert r_width["first_different_op"] == "blk.0.fattn (FLASH_ATTN_EXT)"
    assert r_width["prompt_sha"] == mod.sha256_text("Long prompt bytes for deterministic replay")

    # Within-width atomic nondeterminism (repeat diverges at blk.0.attn_k)
    r_atomic = mod.replay_from_cb_eval_logs(
        replay_id="syn_atomic_drift",
        title="Synthetic skinny atomic drift",
        prompt_text="Long prompt bytes for deterministic replay",
        device="MI210",
        era="c21",
        env={"GGML_HIP_Q8_SKINNY": "1", "GGML_HIP_Q8_SKINNY_DET": "0"},
        width_narrow=8,
        width_wide=8,
        repeat_log_a=base_log,
        repeat_log_b=atomic_drift_log,
        wide_log=None,
    )
    assert r_atomic["classification"] == "within_width_nondeterminism"
    assert r_atomic["first_different_op"] == "blk.0.attn_k (MUL_MAT)"

    # Missing inputs -> insufficient_inputs and null first_different_op (never fabricated)
    r_missing = mod.replay_from_cb_eval_logs(
        replay_id="syn_missing",
        title="Synthetic missing logs",
        prompt_text=None,
        device="MI210",
        era="c26",
        env={},
        width_narrow=1,
        width_wide=8,
    )
    assert r_missing["classification"] == "insufficient_inputs"
    assert r_missing["first_different_op"] is None
    assert "cb_eval_node_hash_trace" in r_missing["missing_inputs"]
    assert "prompt_bytes_missing" in r_missing["missing_inputs"]


# ---------------------------------------------------------------------------
# 3. Source-grounded reduction_route resolver
# ---------------------------------------------------------------------------


def test_reduction_route_c21_vs_c26_det_and_rf7() -> None:
    r_c21 = mod.resolve_reduction_route(
        device="MI210",
        era="c21",
        env={"GGML_HIP_Q8_MF": "6", "GGML_HIP_Q8_MF_INPLACE": "1", "GGML_HIP_Q8_SKINNY": "1"},
        widths=[1, 8],
        kv_type="q8_0",
    )
    assert len(r_c21["atomic_nondeterminism_sources"]) == 2
    assert r_c21["deterministic_barriers_active"] == []
    assert any("mmq-q8-skinny.cu:236-243" in ref for ref in r_c21["source_refs"])
    assert any("mmq-q8-mf.cu:1450-1455" in ref for ref in r_c21["source_refs"])

    r_c26 = mod.resolve_reduction_route(
        device="MI210",
        era="c26",
        env={
            "GGML_HIP_Q8_MF": "6",
            "GGML_HIP_Q8_MF_INPLACE": "1",
            "GGML_HIP_Q8_MF_DET": "1",
            "GGML_HIP_Q8_SKINNY": "1",
            "GGML_HIP_Q8_SKINNY_DET": "1",
            "GGML_HIP_VATTN_RF": "7",
        },
        widths=[1, 8],
        kv_type="q8_0",
    )
    assert r_c26["atomic_nondeterminism_sources"] == []
    assert len(r_c26["deterministic_barriers_active"]) == 2
    assert any("VATTN_RF=7" in t for t in r_c26["cross_width_route_transitions"])
    assert any("fattn-gqa-verify.cu:1812-1865" in ref for ref in r_c26["source_refs"])


# ---------------------------------------------------------------------------
# 4. Synthetic fixture tests for receipt adapters
# ---------------------------------------------------------------------------


def test_replay_c26_champion_smoke_synthetic(tmp_path: Path) -> None:
    def _mk_runs(shas: list[str], prompt_n: int, draft_n: int) -> dict:
        return {
            "runs": [
                {
                    "sha": s,
                    "prompt_n": prompt_n,
                    "pp": 850.0,
                    "tg": 65.0,
                    "pred_n": 160,
                    "draft_n": draft_n,
                    "draft_acc": 100,
                }
                for s in shas
            ],
            "unique_shas": sorted(set(shas)),
            "drift_count": len(set(shas)) - 1,
            "mean_tg": 65.0,
        }

    smoke = {
        "timestamp": "2026-11-30T16:35:53Z",
        "arms": [
            {
                "arm": "det_on_p00",
                "depths": {
                    "d4k": _mk_runs(["aaaa"] * 5, 3453, 376),
                    "d16k": _mk_runs(["bbbb"] * 5, 14658, 371),
                },
            },
            {
                "arm": "det_on_p50",
                "depths": {
                    "d4k": _mk_runs(["aaaa"] * 5, 3453, 185),
                    "d16k": _mk_runs(["cccc"] * 5, 14658, 190),
                },
            },
            {
                "arm": "det_off_p00",
                "depths": {
                    "d4k": _mk_runs(["aaaa", "dddd", "aaaa", "aaaa", "aaaa"], 3453, 385),
                    "d16k": _mk_runs(["bbbb", "cccc", "eeee", "ffff", "bbbb"], 14658, 387),
                },
            },
            {
                "arm": "det_off_p50",
                "depths": {
                    "d4k": _mk_runs(["aaaa", "eeee", "aaaa", "aaaa", "aaaa"], 3453, 190),
                    "d16k": _mk_runs(["cccc"] * 5, 14658, 191),
                },
            },
        ],
    }
    p = tmp_path / "smoke.json"
    p.write_text(json.dumps(smoke), encoding="utf-8")
    replays = {r["replay_id"]: r for r in mod.replay_c26_champion_smoke(p)}
    assert replays["c26_27b_champ_d16k_det_on"]["classification"] == "width_dependent_route_difference"
    assert replays["c26_27b_champ_d4k_det_on"]["classification"] == "deterministic_exact_match"
    assert replays["c26_27b_champ_d16k_det_off"]["classification"] == "within_width_plus_cross_width_confounded"
    assert replays["c26_27b_champ_d16k_det_on"]["first_different_op"] is None

    # Missing file degrades gracefully to insufficient_inputs
    missing_replays = mod.replay_c26_champion_smoke(tmp_path / "does_not_exist.json")
    assert len(missing_replays) == 1
    assert missing_replays[0]["classification"] == "insufficient_inputs"


def test_replay_longctx_bisect_holdout_and_skinny0_clear(tmp_path: Path) -> None:
    corpus = tmp_path / "long_ctx.txt"
    corpus.write_text("X" * 100000, encoding="utf-8")

    units = []
    for run in (1, 2):
        units.append(
            {
                "arm": "BASE",
                "run": run,
                "req": [{"prompt": p, "tokens_sha": f"base_p{p}_r{run if p < 5 else 1}"} for p in range(6)],
            }
        )
        units.append(
            {
                "arm": "SKINNY0",
                "run": run,
                "req": [{"prompt": p, "tokens_sha": f"sk0_p{p}"} for p in range(6)],
            }
        )
    bisect_path = tmp_path / "RESULT.json"
    bisect_path.write_text(json.dumps({"units": units}), encoding="utf-8")

    replays = mod.replay_longctx_bisect_and_g3(bisect_path, long_ctx_txt=corpus)
    assert len(replays) == 6
    assert replays[0]["holdout_status"] == "primary_diagnostic"
    assert replays[4]["holdout_status"] == "held_out_later_prompt"
    assert replays[5]["holdout_status"] == "held_out_later_prompt"
    assert replays[0]["classification"] == "within_width_nondeterminism"
    assert replays[0]["repeat_pair"]["cleared_by_skinny0"] is True
    assert replays[0]["width_pair"]["status"] == "missing_inputs"


# ---------------------------------------------------------------------------
# 5. Hygiene & anti-fabrication validator tests
# ---------------------------------------------------------------------------


def _minimal_valid_payload() -> dict:
    replay = {
        "replay_id": "test_r1",
        "prompt_sha": mod.sha256_text("hello"),
        "repeat_pair": {"status": "evaluated", "within_width_variation_detected": False},
        "width_pair": {"status": "evaluated", "width_dependent_difference_detected": False},
        "first_different_op": None,
        "reduction_route": {"device": "MI210", "active_routes": ["Q8_SKINNY"]},
        "classification": "deterministic_exact_match",
        "missing_inputs": [],
    }
    return {
        "schema": mod.SCHEMA_VERSION,
        "prompt_sha": replay["prompt_sha"],
        "repeat_pair": replay["repeat_pair"],
        "width_pair": replay["width_pair"],
        "first_different_op": None,
        "reduction_route": replay["reduction_route"],
        "replays": [replay],
    }


def test_validator_catches_hygiene_and_contract_violations() -> None:
    good = _minimal_valid_payload()
    assert mod.validate_output_payload(good) == []

    # 1. Forbidden /tmp/ substring
    bad_tmp = copy.deepcopy(good)
    bad_tmp["replays"][0]["note"] = "read from /mnt/raid0/llm/tmp/secret.json"
    errs = mod.validate_output_payload(bad_tmp)
    assert any("/tmp/" in e for e in errs)

    # 2. Raw integer >= 10^11
    bad_int = copy.deepcopy(good)
    bad_int["replays"][0]["timestamp_ns"] = 10**18 + 795512885
    errs = mod.validate_output_payload(bad_int)
    assert any("10^11" in e for e in errs)

    # 3. Missing required key
    bad_key = copy.deepcopy(good)
    del bad_key["replays"][0]["reduction_route"]
    errs = mod.validate_output_payload(bad_key)
    assert any("reduction_route" in e for e in errs)

    # 4. Fabricated first_different_op when cb_eval is missing
    bad_fab = copy.deepcopy(good)
    bad_fab["replays"][0]["first_different_op"] = "fabricated_op"
    bad_fab["replays"][0]["missing_inputs"] = ["cb_eval_node_hash_trace"]
    errs = mod.validate_output_payload(bad_fab)
    assert any("fabricated" in e for e in errs)


# ---------------------------------------------------------------------------
# 6. Durable artifact verification (KV-NONDET-FIRST-DIFF.json)
# ---------------------------------------------------------------------------


def test_durable_kv_nondet_first_diff_json_contract_and_hygiene() -> None:
    assert DURABLE_JSON.is_file(), f"Missing durable output: {DURABLE_JSON}"
    raw = DURABLE_JSON.read_text(encoding="utf-8")
    payload = json.loads(raw)

    # Strict validator pass
    assert mod.validate_output_payload(payload) == []

    # Strict zero '/tmp/' substring check
    assert "/tmp/" not in raw

    # Strict zero raw integers >= 10^11 AND zero 12+-digit unquoted numeric tokens
    def _assert_no_big_ints(obj: object) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, int):
            assert abs(obj) < 10**11, f"Found integer >= 10^11: {obj}"
        elif isinstance(obj, list):
            for item in obj:
                _assert_no_big_ints(item)
        elif isinstance(obj, dict):
            for v in obj.values():
                _assert_no_big_ints(v)

    _assert_no_big_ints(payload)
    assert re.findall(r"(?<![\"0-9a-fA-F])\b\d{12,}\b(?![\"0-9a-fA-F])", raw) == []

    # Every required key present at top level AND on every replay record
    for key in mod.REQUIRED_KEYS:
        assert key in payload
    replays = payload["replays"]
    assert len(replays) >= 20
    by_id = {r["replay_id"]: r for r in replays}
    for r in replays:
        for key in mod.REQUIRED_KEYS:
            assert key in r

    # Verify key empirical findings are cleanly separated & never fabricated
    d16k_on = by_id["c26_27b_champ_d16k_det_on"]
    assert d16k_on["classification"] == "width_dependent_route_difference"
    assert d16k_on["repeat_pair"]["within_width_variation_detected"] is False
    assert d16k_on["width_pair"]["width_dependent_difference_detected"] is True
    assert d16k_on["first_different_op"] is None
    assert "cb_eval_node_hash_trace" in d16k_on["missing_inputs"]

    d4k_on = by_id["c26_27b_champ_d4k_det_on"]
    assert d4k_on["classification"] == "deterministic_exact_match"

    # Long-context bisect p0..p5 all cleared by SKINNY0; p4..p5 held out
    for p_idx in range(6):
        rid = f"longctx_28k_bisect_p{p_idx}"
        assert rid in by_id
        assert by_id[rid]["repeat_pair"]["cleared_by_skinny0"] is True
        assert by_id[rid]["first_different_op"] is None
        assert by_id[rid]["prompt_sha"] is not None
        if p_idx >= 4:
            assert by_id[rid]["holdout_status"] == "held_out_later_prompt"

    # CPU CH-31 cb_eval locates node_13 for route=0 and clears on route=4
    ch31_r0 = by_id["cpu_ch31_node13_route0_cb_eval"]
    assert ch31_r0["classification"] == "width_dependent_route_difference"
    assert ch31_r0["first_different_op"] is not None
    assert "node_13" in ch31_r0["first_different_op"]

    ch31_r4 = by_id["cpu_ch31_node13_route4_pinned_cb_eval"]
    assert ch31_r4["classification"] == "deterministic_exact_match"
    assert ch31_r4["first_different_op"] is None

    # CPU 54k batch invariance separates b1==b1rep from b2/b4/b8
    cpu_bi = by_id["cpu_q38fn_54k_batch_invariance"]
    assert cpu_bi["classification"] == "width_dependent_route_difference"
    assert cpu_bi["repeat_pair"]["aa_bitwise_equal"] is True
    assert cpu_bi["width_pair"]["large_starts_at_batch"] == 2
