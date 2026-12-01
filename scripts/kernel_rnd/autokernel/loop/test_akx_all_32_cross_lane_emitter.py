"""AKX-ALL-32: structured numeric cross-lane emitter + end-to-end promotion wiring tests."""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from . import cross_lane_gate as clg
from . import cross_target as ct
from . import gates
from . import served_shape_cases as ssc

GUARD = "autokernel.loop.kernel_mutation_guard.ensure_kernel_mutation_allowed"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _init_ppl_repo(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "k.c").write_text("int k = 0;\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    anchor = _git(repo, "rev-parse", "HEAD")
    _git(repo, "branch", "champ")
    (repo / "k.c").write_text("int k = 1;\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "lowbit keep\n\nAK-Numerics: ppl_contract")
    keep = _git(repo, "rev-parse", "HEAD")
    return repo, anchor, keep


def _fold(repo: Path, keep: str, **kw) -> dict:
    with mock.patch(GUARD, return_value=None):
        return ct.fold_onto_champion(
            repo,
            "champ",
            [keep],
            note="akx-all-32",
            fold_check=lambda **k: {"passed": True},
            **kw,
        )


def _served_recipe() -> SimpleNamespace:
    return SimpleNamespace(
        topology_prefix=(),
        command_argv=("llama-server", "-m", "m.gguf", "-t", "16"),
        launch_env={},
    )


def _passing_case_records(nmse_val: float = 1.2e-4) -> tuple[dict, ...]:
    return tuple(
        {
            "op": "MUL_MAT_ID",
            "params": f"type_a=iq3_s,type_b=f32,n={w},k=2560,m=640",
            "types": {"type_a": "iq3_s", "type_b": "f32"},
            "status": "ok",
            "passed": True,
            "metric_id": "NMSE",
            "observed": nmse_val * (0.8 + 0.04 * w),
            "tolerance": 5e-4,
            "fraction_of_tolerance": (nmse_val * (0.8 + 0.04 * w)) / 5e-4,
            "oracle_id": "ggml_cpu_reference/v1",
            "output_rms": None,
        }
        for w in gates.PPL_CONTRACT_SERVED_WIDTHS
    )


def _make_gen_coherence(agree_cand_anchor: float = 0.99, agree_cand_ref: float = 0.99):
    prompt_ids = tuple(range(5000))
    total = 200
    anchor_ids = tuple(range(10_000, 10_000 + total))
    k_a = int(round(agree_cand_anchor * total))
    cand_ids = tuple(
        anchor_ids[i] if i < k_a else (90_000 + i) for i in range(total)
    )
    k_r = int(round(agree_cand_ref * total))
    ref_ids = tuple(
        cand_ids[i] if i < k_r else (80_000 + i) for i in range(total)
    )
    by_build = {
        Path("/cor"): ("anchor text", 5000, anchor_ids, prompt_ids),
        Path("/tip"): ("cand text", 5000, cand_ids, prompt_ids),
        Path("/ref"): ("ref text", 5000, ref_ids, prompt_ids),
    }
    return lambda build, _prompt: by_build[Path(build)]


def _make_gen_canary(
    *,
    tokens: int = 1024,
    agree: float = 0.995,
    repeat_tail: int = 0,
):
    prompt_ids = tuple(range(128))
    base_ids = [1000 + ((i * 7 + (i // 13)) % 900) for i in range(tokens)]
    anchor_ids = tuple(base_ids)
    ref_ids = tuple(base_ids)
    cand_list = list(base_ids)
    keep_prefix = int(agree * tokens)
    for i in range(keep_prefix, tokens):
        cand_list[i] = 50_000 + i
    if repeat_tail > 0:
        for i in range(tokens - repeat_tail, tokens):
            cand_list[i] = 777
    by_build = {
        Path("/cor"): ("anchor canary", 128, anchor_ids, prompt_ids),
        Path("/tip"): ("cand canary", 128, tuple(cand_list), prompt_ids),
        Path("/ref"): ("ref canary", 128, ref_ids, prompt_ids),
    }
    return lambda build, _prompt, _n: by_build[Path(build)]


def _run_bundle_with_real_layer_fns(
    tmp_path: Path,
    *,
    store: Path,
    candidate_commit: str,
    anchor_commit: str,
    lane: str = "q38fn",
    nmse_val: float = 1.2e-4,
    ppl_map: dict[Path, float] | None = None,
    agree_cand_anchor: float = 0.99,
    agree_cand_ref: float = 0.99,
    canary_tokens: int = 1024,
    canary_repeat_tail: int = 0,
    served_manifest: Path | None = None,
    cross_lane_store: Path | None = None,
    metrics_out: dict | None = None,
    extra_layers: dict | None = None,
):
    if served_manifest is None:
        served_manifest = tmp_path / "served_shape" / "manifest.json"
        served_manifest.parent.mkdir(parents=True, exist_ok=True)
        served_manifest.write_text("{}", encoding="utf-8")
    ppls = ppl_map or {
        Path("/cor"): 10.0,
        Path("/tip"): 10.02,
        Path("/ref"): 10.0,
    }
    gen_coh = _make_gen_coherence(agree_cand_anchor, agree_cand_ref)
    gen_can = _make_gen_canary(tokens=canary_tokens, repeat_tail=canary_repeat_tail)
    records = _passing_case_records(nmse_val)

    def fake_op_correctness(build_dir, **kw):
        return gates.Verdict("correctness", True, "ok", case_records=records)

    def fake_served_check(build_dir, **kw):
        passed = nmse_val <= clg.NMSE_BOUND
        return gates.Verdict(
            "served_shape_case_set",
            passed,
            "ok" if passed else f"nmse {nmse_val} > {clg.NMSE_BOUND}",
            case_records=records,
        )

    def fake_prl(*a, **kw):
        return gates.Verdict("production_reference_load", True, "ok")

    layers_override = dict(extra_layers or {})
    with (
        mock.patch.object(gates, "check_production_reference_loads", fake_prl),
        mock.patch.object(gates, "op_correctness", fake_op_correctness),
        mock.patch.object(gates, "check_served_shape_case_set", fake_served_check),
        mock.patch.object(
            gates,
            "ppl_wikitext2",
            lambda a, c, **kw: gates._ppl_wikitext2_orig(a, c, **kw)
            if hasattr(gates, "_ppl_wikitext2_orig")
            else None,
        )
        if False
        else mock.patch.object(gates, "_lane_for_model", return_value=lane),
    ):
        # Patch the underlying binary seams for ppl, coherence, and long_canary
        orig_ppl = gates.ppl_wikitext2
        orig_coh = gates.ppl_contract_coherence
        orig_can = gates.ppl_contract_long_canary
        with (
            mock.patch.object(
                gates,
                "ppl_wikitext2",
                lambda *a, **kw: orig_ppl(
                    *a, _run_binary=lambda b: ppls[Path(b)], **kw
                ),
            ),
            mock.patch.object(
                gates,
                "ppl_contract_coherence",
                lambda *a, **kw: orig_coh(*a, _generate=gen_coh, **kw),
            ),
            mock.patch.object(
                gates,
                "ppl_contract_long_canary",
                lambda *a, **kw: orig_can(*a, _generate=gen_can, **kw),
            ),
        ):
            return gates.ppl_contract_bundle_gate(
                Path("/cor"),
                Path("/tip"),
                resolved_recipe=_served_recipe(),
                model=Path("/models/Qwen3.8-Flash-Next-UD-IQ4_XS.gguf"),
                threads=16,
                cpu_list="0-15",
                env={},
                log_dir=tmp_path / "logs",
                reference_build=Path("/ref"),
                prod_prompts=("prompt zero", "prompt one"),
                canary_prompt="canary prompt",
                served_shape_manifest=served_manifest,
                _layers=layers_override or None,
                metrics_out=metrics_out,
                cross_lane_store=cross_lane_store,
                candidate_commit=candidate_commit,
                anchor_commit=anchor_commit,
                lane=lane,
            )


def test_round_trip_layers_emit_and_fold_lifts_hold(tmp_path):
    repo, anchor, keep = _init_ppl_repo(tmp_path)
    store = tmp_path / "store"
    metrics: dict = {}

    verdict = _run_bundle_with_real_layer_fns(
        tmp_path,
        store=store,
        candidate_commit=keep,
        anchor_commit=anchor,
        lane="q38fn",
        metrics_out=metrics,
        cross_lane_store=store,
    )
    assert verdict.passed is True, verdict.reason
    evidence_path = store / clg.EVIDENCE_DIR / "q38fn.json"
    assert evidence_path.is_file()
    assert metrics["cross_lane_evidence_path"] == str(evidence_path)

    doc = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert doc["schema"] == clg.EVIDENCE_SCHEMA
    assert doc["lane"] == "q38fn"
    assert doc["model_id"] == "Qwen3.8-Flash-Next-UD-IQ4_XS"
    assert doc["candidate_commit"] == keep
    assert doc["anchor_commit"] == anchor
    assert doc["nmse"]["served_shapes"] is True
    assert doc["nmse"]["widths"] == [1, 2, 3, 4, 5]
    assert "iq3_s" in doc["nmse"]["quant_types"]
    assert math.isclose(doc["nmse"]["max_nmse"], 1.2e-4)
    assert doc["ppl"]["anchor_ppl"] == 10.0
    assert doc["ppl"]["candidate_ppl"] == 10.02
    assert doc["ppl"]["reference_ppl"] == 10.0
    assert math.isclose(doc["ppl"]["abs_delta_ppl"], 0.02)
    assert len(doc["coherence"]["prompts"]) == 2
    assert all(p["prompt_tokens"] >= 4096 and p["agreement"] >= 0.98 for p in doc["coherence"]["prompts"])
    assert len(doc["coherence"]["reference_agreement"]) == 2
    assert doc["canary"]["tokens"] == 1024
    assert doc["canary"]["longest_repeat_run"] <= gates.PPL_CONTRACT_CANARY_MAX_REPEAT_RUN

    # End-to-end promotion fold reads <store>/cross_lane/<lane>.json natively
    out = _fold(repo, keep, store=store, lane="q38fn")
    assert out["result"] == "folded"
    assert out["cross_lane"]["admissible"] is True
    assert _git(repo, "rev-parse", "champ") == out["commit"]


def test_failing_layer_captures_metrics_but_refuses_emission_and_keeps_hold(tmp_path):
    repo, anchor, keep = _init_ppl_repo(tmp_path)
    store = tmp_path / "store"
    old_champ = _git(repo, "rev-parse", "champ")
    metrics: dict = {}

    # Layer 2 fails: |dppl| = 2.0% > 0.5%
    verdict = _run_bundle_with_real_layer_fns(
        tmp_path,
        store=store,
        candidate_commit=keep,
        anchor_commit=anchor,
        lane="q38fn",
        ppl_map={Path("/cor"): 10.0, Path("/tip"): 10.20, Path("/ref"): 10.0},
        metrics_out=metrics,
        cross_lane_store=store,
    )
    assert verdict.passed is False
    assert metrics["passed"] is False
    assert metrics["failed_layer"] == "ppl"
    assert metrics["ppl"]["candidate_ppl"] == 10.20
    assert "coherence" not in metrics  # stopped on first refusal
    assert not (store / clg.EVIDENCE_DIR / "q38fn.json").exists()

    out = _fold(repo, keep, store=store, lane="q38fn")
    assert out["result"] == "ppl_contract_held"
    assert _git(repo, "rev-parse", "champ") == old_champ


def test_foreign_commit_and_corrupted_json_refused_by_fold(tmp_path):
    repo, anchor, keep = _init_ppl_repo(tmp_path)
    store = tmp_path / "store"
    old_champ = _git(repo, "rev-parse", "champ")
    foreign = "f" * 40

    verdict = _run_bundle_with_real_layer_fns(
        tmp_path,
        store=store,
        candidate_commit=foreign,
        anchor_commit=anchor,
        lane="q38fn",
        cross_lane_store=store,
    )
    assert verdict.passed is True
    out = _fold(repo, keep, store=store, lane="q38fn")
    assert out["result"] == "ppl_contract_held"
    assert out["cross_lane"]["admissible"] is False
    assert any("different build" in r for r in out["cross_lane"]["lanes"]["q38fn"]["reasons"])

    # Corrupt the file -> still fails closed
    (store / clg.EVIDENCE_DIR / "q38fn.json").write_text("{corrupt", encoding="utf-8")
    out2 = _fold(repo, keep, store=store, lane="q38fn")
    assert out2["result"] == "ppl_contract_held"
    assert _git(repo, "rev-parse", "champ") == old_champ


def test_partial_layers_and_candidate_tier_refuse_emission(tmp_path):
    store = tmp_path / "store"
    served = tmp_path / "served_shape" / "manifest.json"
    served.parent.mkdir(parents=True)
    served.write_text("{}", encoding="utf-8")

    # Candidate tier only runs layer (a); requesting cross_lane emission must fail closed
    with mock.patch.object(
        gates,
        "op_correctness",
        lambda *a, **kw: gates.Verdict("correctness", True, "ok", case_records=_passing_case_records()),
    ), mock.patch.object(
        gates,
        "check_served_shape_case_set",
        lambda *a, **kw: gates.Verdict("served_shape_case_set", True, "ok", case_records=_passing_case_records()),
    ):
        verdict = gates._ppl_contract_layers(
            Path("/a"),
            Path("/c"),
            route_name="iqk_iquants_dequant",
            resolved_recipe=_served_recipe(),
            model=Path("/m.gguf"),
            threads=16,
            cpu_list="0-15",
            env={},
            log_dir=tmp_path / "logs",
            reference_build=None,
            cache_dir=None,
            prod_prompts=None,
            canary_prompt=None,
            _layers=None,
            gate_name="ppl_contract",
            served_shape_manifest=served,
            layer_names=gates.PPL_CONTRACT_CANDIDATE_LAYERS,
            cross_lane_store=store,
            candidate_commit="c" * 40,
            anchor_commit="a" * 40,
            lane="q38fn",
        )
    assert verdict.passed is False
    assert "missing bundle layers" in verdict.reason
    assert not (store / clg.EVIDENCE_DIR / "q38fn.json").exists()

    # Text-only _layers stub with no numeric metrics must also fail closed when emitting
    verdict2 = gates.ppl_contract_bundle_gate(
        Path("/a"),
        Path("/c"),
        resolved_recipe=_served_recipe(),
        model=Path("/m.gguf"),
        threads=16,
        cpu_list="0-15",
        env={},
        log_dir=tmp_path / "logs",
        reference_build=Path("/ref"),
        _layers={
            k: (lambda name=k: gates.Verdict(name, True, "ok"))
            for k in gates.PPL_CONTRACT_BUNDLE_LAYERS
        },
        cross_lane_store=store,
        candidate_commit="c" * 40,
        anchor_commit="a" * 40,
        lane="q38fn",
    )
    assert verdict2.passed is False
    assert "emission refused" in verdict2.reason
    assert not (store / clg.EVIDENCE_DIR / "q38fn.json").exists()


def test_never_fabricates_nmse_from_bound_when_observed_absent(tmp_path):
    store = tmp_path / "store"
    manifest = tmp_path / "served_shape" / "manifest.json"
    cases = ssc.case_set({(s.name, t, w): 1e-5 for s in ssc.lane_served_shapes("ds41")
                          for t in ssc.lane_types("ds41") if ssc.type_fits(s, t)
                          for w in ssc.SERVED_WIDTHS}, lane="ds41")
    ssc.write_manifest(manifest, cases, lane="ds41")
    build = tmp_path / "build"
    (build / "bin").mkdir(parents=True)
    (build / "bin" / "test-backend-ops").write_bytes(
        b"\0ELF" + ssc.CASE_SET_ID.encode() + b"\0" + ssc.BACKEND_THREADS_ENV.encode()
        + ssc.SEED_MARKER.encode()
    )
    nmse_metrics: dict = {}
    with mock.patch.object(
        gates,
        "op_correctness",
        lambda *a, **kw: gates.Verdict("correctness", True, "ok"),
    ):
        v = gates.ppl_contract_op_nmse(
            build,
            resolved_recipe=_served_recipe(),
            served_shape_manifest=manifest,
            routed_lane="ds41",
            metrics_out=nmse_metrics,
        )
    assert v.passed is True
    assert nmse_metrics["served_shapes"] is True
    assert nmse_metrics["widths"] == [1, 2, 3, 4, 5]
    assert nmse_metrics["max_nmse"] is None
    assert nmse_metrics["max_nmse_bound"] is not None

    with pytest.raises(ValueError, match="max_nmse missing"):
        clg.emit_lane_evidence(
            store=store,
            lane="ds41",
            candidate_commit="c" * 40,
            anchor_commit="a" * 40,
            model_id="ds41-mxfp4",
            metrics={
                "nmse": nmse_metrics,
                "ppl": {"anchor_ppl": 10.0, "candidate_ppl": 10.01, "reference_ppl": 10.0},
                "coherence": {
                    "prompts": [{"prompt_tokens": 4096, "agreement": 0.99}] * 2,
                    "reference_agreement": [0.99, 0.99],
                },
                "canary": {
                    "tokens": 1024,
                    "distinct4_ratio": 0.9,
                    "anchor_distinct4_ratio": 0.9,
                    "longest_repeat_run": 4,
                },
            },
        )


def test_gate_case_records_and_repack_capture(tmp_path):
    console = (
        "Testing 1 devices\n"
        "Backend 1/1: CPU\n"
        "  MUL_MAT_ID(type_a=iq3_s,type_b=f32,n_mats=16,n_used=10,b=0,m=640,n=1,k=2560,max_nmse=5e-05): OK\n"
        "AK_SERVED_NMSE\ttype_a=iq3_s,type_b=f32,n_mats=16,n_used=10,b=0,m=640,n=1,k=2560,max_nmse=5e-05\t1.5e-05\n"
        "  1/1 tests passed\n"
        "  Backend CPU: OK\n"
        "1/1 backends passed\n"
    )
    recs = gates.gate_case_records(console, "CPU", "MUL_MAT_ID")
    assert recs is not None and len(recs) == 1
    assert math.isclose(recs[0]["observed"], 1.5e-5)

    repack_records = tuple(
        {
            "case": "ds41_gate_up",
            "type": "MXFP4",
            "n": w,
            "nmse": 2.5e-5,
            "nmse_bound": 1e-4,
            "maxrel": 0.01,
            "maxrel_bound": 0.05,
            "nmse_plain": 2.4e-5,
            "passed": True,
        }
        for w in (1, 2, 3, 4, 5, 8)
    )
    repack_detail = "\n".join(json.dumps(r) for r in repack_records)
    nmse_metrics: dict = {}
    repack_manifest = tmp_path / "cpu_repack" / "manifest.json"
    repack_manifest.parent.mkdir()
    repack_manifest.write_text("{}", encoding="utf-8")
    served = tmp_path / "served_shape" / "manifest.json"
    served.parent.mkdir()
    served.write_text("{}", encoding="utf-8")

    v = gates.ppl_contract_op_nmse(
        Path("/cand"),
        resolved_recipe=_served_recipe(),
        route_name="cpu_repack_mmid",
        served_shape_manifest=served,
        routed_lane="ds41",
        cpu_repack_manifest=repack_manifest,
        _op_correctness=lambda *a, **kw: gates.Verdict("correctness", True, "ok"),
        _check_served_shape_case_set=lambda *a, **kw: gates.Verdict("served_shape_case_set", True, "ok"),
        _check_cpu_repack=lambda *a, **kw: gates.Verdict("cpu_repack_case_set", True, "ok", repack_detail),
        metrics_out=nmse_metrics,
    )
    assert v.passed is True
    assert nmse_metrics["served_shapes"] is True
    assert nmse_metrics["widths"] == [1, 2, 3, 4, 5, 8]
    assert nmse_metrics["quant_types"] == ["MXFP4"]
    assert math.isclose(nmse_metrics["max_nmse"], 2.5e-5)


def test_atomic_write_preserves_prior_file_on_replace_failure_and_rejects_bad_lanes(tmp_path):
    store = tmp_path / "store"
    valid_metrics = {
        "nmse": {"served_shapes": True, "widths": [1, 2, 3, 4, 5], "quant_types": ["IQ3_S"], "max_nmse": 1e-4},
        "ppl": {"anchor_ppl": 10.0, "candidate_ppl": 10.01, "reference_ppl": 10.0},
        "coherence": {
            "prompts": [{"prompt_tokens": 4096, "agreement": 0.99}] * 2,
            "reference_agreement": [0.99, 0.99],
        },
        "canary": {"tokens": 1024, "distinct4_ratio": 0.9, "anchor_distinct4_ratio": 0.9, "longest_repeat_run": 4},
    }
    first = clg.emit_lane_evidence(
        store=store, lane="q38fn", candidate_commit="c" * 40, anchor_commit="a" * 40,
        model_id="q38fn-iq4xs", metrics=valid_metrics,
    )
    original_text = first.read_text(encoding="utf-8")

    with mock.patch("os.replace", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            clg.emit_lane_evidence(
                store=store, lane="q38fn", candidate_commit="d" * 40, anchor_commit="a" * 40,
                model_id="q38fn-iq4xs", metrics=valid_metrics,
            )
    assert first.read_text(encoding="utf-8") == original_text
    assert list((store / clg.EVIDENCE_DIR).glob("*.tmp")) == []

    for bad_lane in ("", ".", "..", "../escape", "a/b"):
        with pytest.raises(ValueError):
            clg.emit_lane_evidence(
                store=store, lane=bad_lane, candidate_commit="c" * 40, anchor_commit="a" * 40,
                model_id="m", metrics=valid_metrics,
            )


def test_ink2_c26_receipt_projection_fails_closed_without_fabricating_missing_layers():
    """Project real committed INK2-MI210-6182CF594-300TPS.json fields honestly:
    only 2 PPL scalars exist (no reference_ppl, no served-shape NMSE, no >=4096 coherence
    token-ID agreement, no >=1024 canary), so cross_lane_gate MUST refuse without fabricating."""
    receipt_path = (
        Path(__file__).resolve().parents[4]
        / "data"
        / "c26-campaign-20261130"
        / "INK2-MI210-6182CF594-300TPS.json"
    )
    if not receipt_path.is_file():
        pytest.skip(f"receipt missing: {receipt_path}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    ppl_block = receipt["stage_a"]["wikitext2_16c_ppl"]
    commit = receipt["commit"]
    # Real measured prompt counts exist in stage_a.served.fuse_1, but only 128 predicted tokens
    # and no token-ID prefix agreement against anchor & fixed reference.
    projected = {
        "schema": clg.EVIDENCE_SCHEMA,
        "lane": "ink2_mi210",
        "model_id": Path(receipt["target_model"]).stem,
        "candidate_commit": commit,
        "anchor_commit": commit,
        "nmse": None,
        "ppl": {
            "anchor_ppl": ppl_block["fuse_0"]["ppl"],
            "candidate_ppl": ppl_block["fuse_1"]["ppl"],
            "reference_ppl": None,
        },
        "coherence": None,
        "canary": None,
    }
    verdict = clg.lane_verdict(projected, candidate_commit=commit)
    assert verdict.admissible is False
    assert any("nmse: evidence missing" in r for r in verdict.reasons)
    assert any("fixed-reference ppl missing" in r for r in verdict.reasons)
    assert any("coherence: evidence missing" in r for r in verdict.reasons)
    assert any("canary: evidence missing" in r for r in verdict.reasons)


@pytest.mark.parametrize(
    "case,kw",
    [
        ("nmse_over_bound", {"nmse_val": 1e-3}),
        ("coherence_below_floor", {"agree_cand_anchor": 0.90}),
        ("coherence_ref_below_floor", {"agree_cand_ref": 0.90}),
        ("canary_short", {"canary_tokens": 512}),
        ("canary_repeat_loop", {"canary_repeat_tail": 64}),
    ],
)
def test_every_layer_failure_refuses_emission_and_holds_fold(tmp_path, case, kw):
    repo, anchor, keep = _init_ppl_repo(tmp_path)
    store = tmp_path / "store"
    metrics: dict = {}
    verdict = _run_bundle_with_real_layer_fns(
        tmp_path,
        store=store,
        candidate_commit=keep,
        anchor_commit=anchor,
        lane="q38fn",
        metrics_out=metrics,
        cross_lane_store=store,
        **kw,
    )
    assert verdict.passed is False, case
    assert not (store / clg.EVIDENCE_DIR / "q38fn.json").exists(), case
    assert _fold(repo, keep, store=store, lane="q38fn")["result"] == "ppl_contract_held"


def test_schema_mismatch_refused_and_backwards_compat_text_layers(tmp_path):
    store = tmp_path / "store"
    (store / clg.EVIDENCE_DIR).mkdir(parents=True)
    bad = {
        "schema": "epyc.autokernel.cross_lane_evidence.v0",
        "lane": "q38fn",
        "model_id": "q38fn-iq4xs",
        "candidate_commit": "c" * 40,
        "anchor_commit": "a" * 40,
        "nmse": {"served_shapes": True, "widths": [1, 2, 3, 4, 5], "quant_types": ["IQ3_S"], "max_nmse": 1e-4},
        "ppl": {"anchor_ppl": 10.0, "candidate_ppl": 10.01, "reference_ppl": 10.0},
        "coherence": {"prompts": [{"prompt_tokens": 4096, "agreement": 0.99}] * 2, "reference_agreement": [0.99, 0.99]},
        "canary": {"tokens": 1024, "distinct4_ratio": 0.9, "anchor_distinct4_ratio": 0.9, "longest_repeat_run": 4},
    }
    (store / clg.EVIDENCE_DIR / "q38fn.json").write_text(json.dumps(bad), encoding="utf-8")
    v = clg.promotion_verdict("c" * 40, ["q38fn"], clg.load_lane_evidence(store))
    assert v.admissible is False
    assert any("schema" in r for r in v.lanes[0].reasons)

    # Backwards compatibility: existing zero-arg text-only _layers without cross_lane_store
    verdict = gates.ppl_contract_bundle_gate(
        Path("/cor"),
        Path("/tip"),
        resolved_recipe=None,
        model=Path("/m.gguf"),
        threads=48,
        cpu_list="0-47",
        env={},
        log_dir=tmp_path / "logs",
        reference_build=Path("/ref"),
        _layers={name: (lambda n=name: gates.Verdict(n, True, "ok")) for name in gates.PPL_CONTRACT_BUNDLE_LAYERS},
    )
    assert verdict.passed is True
