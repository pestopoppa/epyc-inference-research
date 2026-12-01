"""AKX-P3b: offline wiring tests for `run.py --validate-source-loo` and promotion records."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
from unittest import mock

import pytest

from .. import schemas
from . import (accumulate, archive, blast_radius, campaign, campaign_cli, champion, claim, gates,
               keep_screen, loo_touched, loop, planned_serving as ps,
               promotion_evidence, resolved_recipe as rr, run, serial_run,
               serving, source_loo, surface_fold, surface_validation)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *args],
        text=True,
    ).strip()


def _now_iso(*, offset_s: float = 0.0) -> str:
    stamp = datetime.now(timezone.utc) + timedelta(seconds=offset_s)
    return stamp.isoformat().replace("+00:00", "Z")


def _write_build(build: Path, *, repo: Path, commit: str, extra: bytes = b"") -> None:
    bin_dir = build / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name in ("llama-server", "libggml.so", "libggml-cpu.so", "test-backend-ops", "llama-bench"):
        (bin_dir / name).write_bytes(b"fixture-binary" + extra)
    (build / "provenance.json").write_text(json.dumps({"champion_commit": commit}))
    files = []
    for name in ("llama-server", "libggml-cpu.so"):
        raw = (bin_dir / name).read_bytes()
        files.append({"path": str((bin_dir / name).resolve()),
                      "sha256": hashlib.sha256(raw).hexdigest(),
                      "size": len(raw)})
    (build / "IDENTITY.json").write_text(json.dumps({
        "schema": "epyc.champion-candidate-build.v1",
        "kind": "serving",
        "head": commit,
        "source": str(repo.resolve()),
        "source_status": "clean",
        "build": str(build.resolve()),
        "build_dir": str(build.resolve()),
        "files": files,
    }))


def _measured_comparison(store: Path, *, surface: str, anchor: float, candidate: float) -> dict:
    native = {"surface": surface, "model": "fixture", "pairs": 1,
              "anchor_samples": [anchor], "candidate_samples": [candidate]}
    artifact = {
        "schema": "epyc.autokernel.measured_comparison.v1",
        "comparison": native,
        "measured_value": candidate,
        "baseline_value": anchor,
        "baseline_path": "/fixture/baseline",
        "measured_under": "a" * 64,
    }
    raw = surface_fold.canonical_bytes(artifact)
    digest = hashlib.sha256(raw).hexdigest()
    path = store / "measured-comparisons" / f"{digest}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {
        **native,
        "measured_value": candidate,
        "baseline_value": anchor,
        "baseline_path": artifact["baseline_path"],
        "measured_under": artifact["measured_under"],
        "measurement_ref": {"path": str(path), "sha256": digest},
    }


def _make_keep_receipt(store: Path, repo: Path, *, filename: str, content: str,
                       mechanism_id: str, selected_target: dict,
                       anchor: float = 100.0, candidate: float = 105.0) -> tuple[dict, surface_fold.ExperimentalKeepReceipt]:
    parent = _git(repo, "rev-parse", "HEAD")
    (repo / filename).write_text(content)
    _git(repo, "add", filename)
    patch = archive.retain_patch(store, repo, lane="fixture", mechanism_id=mechanism_id)
    _git(repo, "commit", "-qm", f"keep {mechanism_id}")
    kept = _git(repo, "rev-parse", "HEAD")
    comp = _measured_comparison(store, surface="serving:fixture", anchor=anchor, candidate=candidate)
    receipt = surface_fold.ExperimentalKeepReceipt(
        "serving", mechanism_id, "request-1", str(repo.resolve()), "experimental",
        parent, kept, str(patch.resolve()), hashlib.sha256(patch.read_bytes()).hexdigest(),
        str(patch.with_suffix(".json").resolve()),
        hashlib.sha256(patch.with_suffix(".json").read_bytes()).hexdigest(),
        selected_target, "1" * 64, "2" * 64, "process", comp, surface_fold._digest(comp))
    retained = surface_fold.retain_receipt(store, receipt)
    return surface_fold.receipt_reference(retained), receipt


def _write_keep_screen(store: Path, *, keep_id: str, resolved_campaign: campaign.ResolvedCampaign,
                       manifest_path: Path, statuses: dict[str, str],
                       observed_at: str | None = None) -> Path:
    stamp = observed_at or _now_iso()
    workloads = blast_radius._resolved_workloads([t.to_dict() for t in resolved_campaign.targets])
    rows = []
    for wid in sorted(workloads):
        cls = statuses[wid]
        row = {
            "schema": keep_screen.ROW_SCHEMA,
            "keep_id": keep_id,
            "parent": None,
            "child": None,
            "workload_id": wid,
            "census_freshness_key": f"fixture:{wid}",
            "footprint_sha256": None,
            "touched_detail": {},
            "tool_versions": {},
            "created_at": stamp,
            "witnesses": None,
            "tier": None,
            "classification": cls,
            "decision_class": "INERT" if cls == "INERT" else "TOUCHED",
            "unknown_reason": "fixture_unknown" if cls == "UNKNOWN" else None,
        }
        if cls == "INERT":
            row["tier"] = "T0"
            row["witnesses"] = {
                "dso_digests_anchor": {"libggml-cpu.so": "e" * 64},
                "dso_digests_candidate": {"libggml-cpu.so": "e" * 64},
            }
        rows.append(row)
    screen, rows = blast_radius._assemble(keep_id, rows)
    source = manifest_path.resolve()
    return keep_screen.write_record(
        store, keep_id=keep_id, campaign_id=resolved_campaign.campaign_id,
        campaign_manifest_sha256=resolved_campaign.manifest_digest,
        source_path=str(source),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        workload_signatures=workloads, observed_at=stamp, screen=screen, rows=rows)


def _setup_run_fixture(tmp_path: Path, *, target_ids: tuple[str, ...] = ("target-a", "target-b")):
    cpu = min(os.sched_getaffinity(0))
    repo = tmp_path / "repo"
    store = tmp_path / "store"
    repo.mkdir()
    _git(repo, "init", "-b", "experimental")
    (repo / "base.c").write_text("int base = 0;\n")
    _git(repo, "add", "base.c")
    _git(repo, "commit", "-qm", "base")
    _git(repo, "branch", champion.CANONICAL_BRANCH)
    base_commit = _git(repo, "rev-parse", "HEAD")

    model = tmp_path / f"{run.bench.MEASURED_FLOOR_MODEL_STEM}.gguf"
    model.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    model_sha = hashlib.sha256(model.read_bytes()).hexdigest()

    recipe = serving.Recipe(
        name="cpu-fixture", model=str(model), cpu_list=str(cpu),
        np=1, ctx=512, threads=1, batch=512, ubatch=512, device="none", ngl=0,
        n_predict=4, temperature=0.0, top_k=1)
    prompt_body = {
        "prompt": [1, 2, 3, 4], "n_predict": 4, "seed": 42,
        "temperature": 0.0, "top_k": 1, "cache_prompt": False,
        "ignore_eos": True, "return_tokens": True, "stream": False,
    }
    prompt_row = {"prompt_id": "p0", "request": prompt_body,
                  "request_digest": hashlib.sha256(ps._canonical(prompt_body)).hexdigest()}
    prompt_doc = {"schema": ps.PROMPT_SCHEMA_V2, "version": "fixture-p0", "prompts": [prompt_row]}
    prompt_manifest = ps.FrozenPromptManifest.from_dict(
        {**prompt_doc, "digest": schemas.content_hash(prompt_doc)})
    prompt_path = tmp_path / "prompts.json"
    prompt_path.write_text(json.dumps(prompt_manifest.to_dict()))
    frozen = prompt_manifest.requests(("p0",), recipe)

    def artifact(kind: str, ref: str, path: str, sha: str) -> dict:
        return {"schema": campaign.ARTIFACT_SCHEMA, "kind": kind, "ref": ref,
                "path": path, "sha256": sha}

    build_a_path = tmp_path / "anchor-base"
    _write_build(build_a_path, repo=repo, commit=base_commit)
    registry = {
        "source": {"ef81196d5": artifact("source", "ef81196d5", "/s/k", "1" * 64),
                   "1d9733f1": artifact("source", "1d9733f1", "/s/r", "2" * 64)},
        "model": {"model-a": artifact("model", "model-a", str(model), model_sha)},
        "build": {"build-a": artifact("build", "build-a", str(build_a_path), "c" * 64),
                  "production-v9": artifact("build", "production-v9", "/b/prod", "d" * 64)},
        "recipe": {"recipe-a": artifact("recipe", "recipe-a", "/r/rec", "e" * 64)},
    }
    command = recipe.server_argv(build_a_path, 18311)[3:]
    topology_prefix = recipe.server_argv(build_a_path, 18311)[:3]
    template = rr.canonical_recipe_projection(
        name="cpu-fixture", command_argv=command, topology_prefix=topology_prefix,
        n_predict=4, temperature=0.0, top_k=1)
    seeds = []
    for tid in target_ids:
        seeds.append({
            "schema": campaign.TARGET_SCHEMA, "request_id": "request-1",
            "target_id": tid, "backend": "cpu", "model_ref": "model-a",
            "build_ref": "build-a", "recipe_ref": "recipe-a",
            "baseline_ref": "production-v9",
            "context": template.ctx, "concurrency": template.np,
            "speculation": "none", "env": {},
            "metric": "aggregate_tok_s", "metric_direction": "higher",
            "roles": ["candidate"], "required_obligations": ["cpu-serving"],
        })
    declaration = {
        "schema": campaign.MANIFEST_SCHEMA, "campaign_id": "akx-p3b-test",
        "request_id": "request-1",
        "source_snapshot": {"kernel": "ef81196d5", "recipes": "1d9733f1"},
        "resources": {"schema": campaign.RESOURCE_SCHEMA,
                      "cpu_logical": [cpu], "gpu_ids": [],
                      "stage_timeout_s": 900, "build_timeout_s": 1800,
                      "build_jobs": 1, "max_builds": 2},
        "objective_ref": "objective/aggregate-throughput-v1",
        "actors": {"planner": "gpt-5.6-sol", "critic": "fable-5.1"},
        "fallbacks": {"planner": ["gpt-5.5"], "critic": []},
        "production": [], "seeds": seeds,
    }
    resolved_campaign = campaign.resolve_manifest(
        campaign.CampaignManifest.from_dict(declaration), registry_snapshot=registry)
    resolved_path = tmp_path / "resolved-campaign.json"
    resolved_path.write_text(json.dumps(campaign_cli.build_output(resolved_campaign, verify_artifacts=False)))

    def make_launch(build_dir: Path) -> rr.CanonicalResolvedRecipe:
        def art(role: str, path: Path) -> dict:
            return rr.ArtifactDigest(role, str(path), hashlib.sha256(path.read_bytes()).hexdigest()).to_dict()
        cmd = recipe.server_argv(build_dir, 18311)[3:]
        topo = recipe.server_argv(build_dir, 18311)[:3]
        return rr.resolve_canonical_launch(
            template, build_dir=build_dir, command_argv=cmd, topology_prefix=topo,
            launch_environment={"LD_LIBRARY_PATH": str(build_dir / "bin")},
            artifact_identities={"model": art("model", model), "drafter": None,
                "executable": art("executable", build_dir / "bin" / "llama-server"),
                "dsos": [art("dso", build_dir / "bin" / "libggml-cpu.so")]},
            backend="cpu", environment_policy={
                "schema": rr.ENVIRONMENT_POLICY_SCHEMA, "version": "fixture",
                "measurement_keys": [], "allowed_inherit_keys": [], "witnesses": {}},
            port=18311, runtime_binary_dir=str(build_dir / "bin"),
            runtime_ld_paths=(str(build_dir / "bin"),),
            provenance={"export_sha256": "0" * 64, "instance_mode": "full", "source:fixture": "fixture"})

    launch_path = tmp_path / "launch.json"
    launch_path.write_text(json.dumps(make_launch(build_a_path).to_dict()))
    serving.write_floor(
        store, recipe,
        {"floor_pct": 1.0, "n": 5, "recipe_hash": recipe.recipe_hash,
         "request_digest": serving.request_digest(recipe, frozen)},
        frozen_requests=frozen, unit=serving.CALIBRATION_UNIT)

    selected_identity = {
        "campaign_id": resolved_campaign.campaign_id,
        "request_id": resolved_campaign.request_id,
        "manifest_digest": resolved_campaign.manifest_digest,
        "selected_id": "target-a",
        "scope": "cpu_serving_selected_workload",
        "original_target": resolved_campaign.targets[0].to_dict(),
    }
    return {
        "cpu": cpu, "repo": repo, "store": store, "base_commit": base_commit,
        "build_base": build_a_path, "model": model, "recipe": recipe, "frozen": frozen,
        "prompt_path": prompt_path, "launch_path": launch_path,
        "resolved_campaign": resolved_campaign, "resolved_path": resolved_path,
        "selected_identity": selected_identity,
    }


def _finalize_source_and_continuations(fx: dict, tmp_path: Path, keep_refs: list[dict], *,
                                       out_dir: Path) -> list[str]:
    tip = _git(fx["repo"], "rev-parse", "HEAD")
    build_tip = tmp_path / "anchor-tip"
    _write_build(build_tip, repo=fx["repo"], commit=tip, extra=b"-tip")
    accumulate.Bundle(
        champion_of_record=fx["base_commit"],
        tip=tip,
        keeps=[surface_fold.reopen_reference(r).mechanism_id for r in keep_refs],
        compounded_bench_pct=5.0,
    ).save(fx["store"])

    base_argv = [
        "--worktree", str(fx["repo"]),
        "--anchor-build", str(fx["build_base"]),
        "--model", str(fx["model"]),
        "--store", str(fx["store"]),
        "--resolved-campaign", str(fx["resolved_path"]),
        "--target-id", "target-a",
        "--cpu-serving-launch", str(fx["launch_path"]),
        "--frozen-prompts", str(fx["prompt_path"]),
        "--experimental-branch", "experimental",
        "--serving-instrument", serving.LEGACY_INSTRUMENT,
        "--serving-pairs", "1",
        "--allow-untested-actor-seats", "offline-test",
        "--iterations", "1",
    ]

    cand_arm = run._cpu_arm(
        rr.CanonicalResolvedRecipe.from_dict(json.loads(fx["launch_path"].read_text())),
        build_tip)
    val_comp = _measured_comparison(fx["store"], surface="serving:target-a", anchor=100.0, candidate=105.0)
    val_comp.update({
        "schema": "epyc.autokernel.serving_ab.v1",
        "recipe": fx["recipe"].name,
        "effect": 0.05,
        "effect_pct": 5.0,
        "noise_floor_pct": 1.0,
        "decisive": True,
        "effect_unit": serving.COMPARE_EFFECT_UNIT,
        "floor_unit": serving.COMPARE_EFFECT_UNIT,
        "request_digest": serving.request_digest(fx["recipe"], fx["frozen"]),
        "belief_capture": {"capture_id": "0" * 64, "inputs": {"resolved_arms": {"candidate": {
            "execution_digest": cand_arm.execution_digest}}}},
    })
    val_row = surface_validation.row(
        source_commit=tip, source_tree=_git(fx["repo"], "rev-parse", f"{tip}^{{tree}}"),
        source_keep_ids=[surface_fold.reopen_reference(r).keep_id for r in keep_refs],
        target=fx["selected_identity"],
        original_anchor={"path": str(fx["build_base"].resolve()), "commit": fx["base_commit"]},
        candidate_anchor={"path": str(build_tip.resolve()), "commit": tip},
        request_digest=serving.request_digest(fx["recipe"], fx["frozen"]),
        recipe_execution_digest=cand_arm.execution_digest,
        comparison=val_comp, intended_target=True)
    prior_val_dir = tmp_path / "prior-val"
    prior_val_dir.mkdir()
    val_ref = surface_validation.retain(prior_val_dir, val_row)

    source_cont_dir = tmp_path / "source-cont"
    source_cont_dir.mkdir()
    (source_cont_dir / "loop-run.json").write_text("{}\n")
    source_argv = [*base_argv[:-2], "--iterations", str(len(keep_refs)), "--out", str(source_cont_dir)]
    source_cont = serial_run.continuation(
        argv=source_argv, binding=serial_run.input_binding(source_argv), terminal="complete",
        worktree=fx["repo"], branch="experimental", model=fx["model"],
        selected_target=fx["selected_identity"], anchor_build=build_tip, anchor_commit=tip,
        iterations_requested=len(keep_refs),
        outcomes=[loop.Outcome("kept") for _ in keep_refs],
        cor_build=fx["build_base"], cor_commit=fx["base_commit"],
        experimental_source_keeps=keep_refs, source_lineage_keeps=keep_refs)
    source_cont_path = source_cont_dir / "loop-continuation.json"
    source_cont_raw = json.dumps(source_cont, sort_keys=True, separators=(",", ":")).encode()
    source_cont_path.write_bytes(source_cont_raw)
    source_cont_sha = hashlib.sha256(source_cont_raw).hexdigest()

    (prior_val_dir / "loop-run.json").write_text("{}\n")
    resume_argv = [
        *base_argv,
        "--source-anchor-continuation", str(source_cont_path),
        "--source-anchor-sha256", source_cont_sha,
        "--validate-source-continuation",
        "--out", str(prior_val_dir),
    ]
    resume_cont = serial_run.continuation(
        argv=resume_argv, binding=serial_run.input_binding(resume_argv), terminal="complete",
        worktree=fx["repo"], branch="experimental", model=fx["model"],
        selected_target=fx["selected_identity"], anchor_build=fx["build_base"],
        anchor_commit=fx["base_commit"], iterations_requested=1,
        outcomes=[loop.Outcome("source_validation_passed")],
        cor_build=fx["build_base"], cor_commit=fx["base_commit"],
        source_validation=val_ref, source_lineage_keeps=keep_refs)
    resume_cont_path = prior_val_dir / "loop-continuation.json"
    resume_cont_path.write_text(json.dumps(resume_cont))

    return [
        *base_argv,
        "--resume-run", str(resume_cont_path),
        "--source-anchor-continuation", str(source_cont_path),
        "--source-anchor-sha256", source_cont_sha,
        "--validate-source-continuation",
        "--validate-source-loo",
        "--out", str(out_dir),
    ]


def _run_offline_loo(monkeypatch, fx: dict, argv: list[str], *, rates_by_build: dict[str, tuple[float, float]]):
    from contextlib import contextmanager

    calls = []

    @contextmanager
    def fake_hold_cpu(cpu_list, **_kwargs):
        lock_path = fx["store"] / "fake-cpu.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("w") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            owner = claim.HeldCpuClaim({"device_id": "cpu"}, [lock_path], affinity=(fx["cpu"],))
            try:
                yield owner
            finally:
                owner._closing()
                fcntl.flock(stream, fcntl.LOCK_UN)
                owner._released_now()

    def fake_compiles(source, build, **kwargs):
        calls.append(("build", Path(build).name))
        _write_build(Path(build), repo=Path(source), commit=_git(Path(source), "rev-parse", "HEAD"),
                     extra=Path(build).name.encode())
        return gates.Verdict("compiles", True, "fixture build")

    def fake_oracle(build, **kwargs):
        calls.append(("oracle", Path(build).name))
        return gates.Verdict("op_correctness", True, "fixture oracle")

    def fake_gdn(build, source, **kwargs):
        calls.append(("gdn", Path(build).name))
        return gates.Verdict("reference_comparison", True, "fixture gdn")

    def paired_measure_once(recipe, build, port, **kwargs):
        bname = Path(build).name
        calls.append(("measure", bname))
        kwargs["evidence"].append({"backend": "cpu", "status": "not_applicable",
                                   "window_start": 1.0, "window_end": 2.0})
        if bname.startswith("build-"):
            kid = bname.removeprefix("build-")
            return rates_by_build[kid][1]
        if bname == "anchor-base":
            return 95.0
        return 100.0

    monkeypatch.setattr(claim, "hold_cpu", fake_hold_cpu)
    monkeypatch.setattr(gates, "compiles", fake_compiles)
    monkeypatch.setattr(gates, "op_correctness", fake_oracle)
    monkeypatch.setattr(gates, "check_cpu_gdn_reference", fake_gdn)
    monkeypatch.setattr(serving, "_measure_once", paired_measure_once)
    rc = run._main(argv)
    return rc, calls


def test_validate_source_loo_looks_up_screens_skips_inert_runs_touched_and_unknown(tmp_path, monkeypatch):
    fx = _setup_run_fixture(tmp_path, target_ids=("target-a", "target-b"))
    ref_inert, r_inert = _make_keep_receipt(
        fx["store"], fx["repo"], filename="k_inert.c", content="int k1 = 1;\n",
        mechanism_id="mech-inert", selected_target=fx["selected_identity"])
    ref_touched, r_touched = _make_keep_receipt(
        fx["store"], fx["repo"], filename="k_touched.c", content="int k2 = 2;\n",
        mechanism_id="mech-touched", selected_target=fx["selected_identity"])
    ref_unknown, r_unknown = _make_keep_receipt(
        fx["store"], fx["repo"], filename="k_unknown.c", content="int k3 = 3;\n",
        mechanism_id="mech-unknown", selected_target=fx["selected_identity"])

    # Record INERT keep under receipt.keep_id, TOUCHED under mechanism_id, and omit UNKNOWN (absent -> UNKNOWN)
    _write_keep_screen(fx["store"], keep_id=r_inert.keep_id,
                       resolved_campaign=fx["resolved_campaign"], manifest_path=fx["resolved_path"],
                       statuses={"target-a": "INERT", "target-b": "INERT"})
    _write_keep_screen(fx["store"], keep_id=r_touched.mechanism_id,
                       resolved_campaign=fx["resolved_campaign"], manifest_path=fx["resolved_path"],
                       statuses={"target-a": "TOUCHED", "target-b": "INERT"})
    # Give r_unknown an explicit UNKNOWN on target-a and INERT on target-b via keep_screen
    # (and test absent keep-screen separately below).
    _write_keep_screen(fx["store"], keep_id=r_unknown.keep_id,
                       resolved_campaign=fx["resolved_campaign"], manifest_path=fx["resolved_path"],
                       statuses={"target-a": "UNKNOWN", "target-b": "INERT"})

    out_dir = tmp_path / "loo-out"
    argv = _finalize_source_and_continuations(fx, tmp_path, [ref_inert, ref_touched, ref_unknown], out_dir=out_dir)

    seen_calls = []
    real_execute = source_loo.execute_surface

    def spy_execute(**kwargs):
        seen_calls.append({"loo_plan": kwargs.get("loo_plan"), "surface_id": kwargs.get("surface_id")})
        return real_execute(**kwargs)

    monkeypatch.setattr(source_loo, "execute_surface", spy_execute)
    rc, hw_calls = _run_offline_loo(
        monkeypatch, fx, argv,
        rates_by_build={
            r_touched.keep_id: (100.0, 102.0),  # omission faster -> Goodharted
            r_unknown.keep_id: (100.0, 90.0),   # omission slower -> supports keep
        })
    assert rc == 0
    assert len(seen_calls) == 1
    assert seen_calls[0]["surface_id"] == "target-a"
    assert seen_calls[0]["loo_plan"] == {
        r_inert.keep_id: {"required": [], "skipped_inert": ["target-a", "target-b"]},
        r_touched.keep_id: {"required": ["target-a"], "skipped_inert": ["target-b"]},
        r_unknown.keep_id: {"required": ["target-a"], "skipped_inert": ["target-b"]},
    }

    built = [name for kind, name in hw_calls if kind == "build"]
    assert f"build-{r_inert.keep_id}" not in built
    assert f"build-{r_touched.keep_id}" in built
    assert f"build-{r_unknown.keep_id}" in built

    loop_run = json.loads((out_dir / "loop-run.json").read_text())
    assert loop_run["continuation"]["source_loo"]["loo_scope"] == {
        "surface_id": "target-a", "skipped_inert": [r_inert.keep_id]}
    rec = loop_run["source_loo_record"]
    assert rec["schema"] == loo_touched.SCHEMA
    assert rec["goodharted_count"] == 1
    assert rec["goodharted_keep_ids"] == [r_touched.keep_id]
    assert len(rec["loo_receipts"]) == 2

    # Promotion record carries AK-GH-1 count_touched and LOO receipts
    prod_commit, recipe_hash = "a" * 40, "b" * 64
    promo = run.build_source_promotion_record(
        launches=[{"pair_id": "h1", "effect": 0.08,
                   "production_commit": prod_commit, "recipe_hash": recipe_hash}],
        deciding_pair_ids=["d1"],
        production_commit=prod_commit,
        recipe_hash=recipe_hash,
        loo_record=rec,
    )
    assert promo["schema"] == promotion_evidence.SCHEMA
    assert promo["loo"]["goodharted_count"] == 1
    assert promo["loo"]["loo_receipts"] == rec["loo_receipts"]


def test_missing_or_malformed_keep_screen_defaults_to_unknown_and_executes_arm(tmp_path, monkeypatch):
    fx = _setup_run_fixture(tmp_path, target_ids=("target-a",))
    ref_absent, r_absent = _make_keep_receipt(
        fx["store"], fx["repo"], filename="k_absent.c", content="int ka = 1;\n",
        mechanism_id="mech-absent", selected_target=fx["selected_identity"])
    ref_bad, r_bad = _make_keep_receipt(
        fx["store"], fx["repo"], filename="k_bad.c", content="int kb = 2;\n",
        mechanism_id="mech-bad", selected_target=fx["selected_identity"])

    # Write a valid INERT record for r_bad, then corrupt its JSON so it is malformed
    bad_path = _write_keep_screen(fx["store"], keep_id=r_bad.keep_id,
                                  resolved_campaign=fx["resolved_campaign"], manifest_path=fx["resolved_path"],
                                  statuses={"target-a": "INERT"})
    bad_path.write_text("{corrupt-json", encoding="utf-8")

    out_dir = tmp_path / "loo-malformed"
    argv = _finalize_source_and_continuations(fx, tmp_path, [ref_absent, ref_bad], out_dir=out_dir)
    rc, hw_calls = _run_offline_loo(
        monkeypatch, fx, argv,
        rates_by_build={
            r_absent.keep_id: (100.0, 92.0),
            r_bad.keep_id: (100.0, 91.0),
        })
    assert rc == 0
    built = [name for kind, name in hw_calls if kind == "build"]
    assert f"build-{r_absent.keep_id}" in built
    assert f"build-{r_bad.keep_id}" in built

    loop_run = json.loads((out_dir / "loop-run.json").read_text())
    assert loop_run["source_loo_plan"] == {
        r_absent.keep_id: {"required": ["target-a"], "skipped_inert": []},
        r_bad.keep_id: {"required": ["target-a"], "skipped_inert": []},
    }
    assert loop_run["source_loo_record"]["goodharted_count"] == 0
    assert len(loop_run["source_loo_record"]["loo_receipts"]) == 2


def test_stale_keep_screen_defaults_to_unknown_fail_closed(tmp_path):
    fx = _setup_run_fixture(tmp_path, target_ids=("target-a",))
    ref, receipt = _make_keep_receipt(
        fx["store"], fx["repo"], filename="k_stale.c", content="int ks = 1;\n",
        mechanism_id="mech-stale", selected_target=fx["selected_identity"])
    _write_keep_screen(fx["store"], keep_id=receipt.keep_id,
                       resolved_campaign=fx["resolved_campaign"], manifest_path=fx["resolved_path"],
                       statuses={"target-a": "INERT"}, observed_at=_now_iso(offset_s=-7200))
    plan = run._build_source_loo_plan(
        fx["store"], [ref], [receipt],
        resolved_campaign=fx["resolved_campaign"], manifest_path=fx["resolved_path"])
    assert plan == {receipt.keep_id: {"required": ["target-a"], "skipped_inert": []}}


def test_promotion_record_end_to_end_from_multi_surface_loo_results(tmp_path):
    fx = _setup_run_fixture(tmp_path, target_ids=("target-a", "target-b"))
    ref1, r1 = _make_keep_receipt(
        fx["store"], fx["repo"], filename="m1.c", content="int m1 = 1;\n",
        mechanism_id="m1", selected_target=fx["selected_identity"], anchor=100.0, candidate=103.0)
    ref2, r2 = _make_keep_receipt(
        fx["store"], fx["repo"], filename="m2.c", content="int m2 = 2;\n",
        mechanism_id="m2", selected_target=fx["selected_identity"], anchor=100.0, candidate=104.0)
    _write_keep_screen(fx["store"], keep_id=r1.keep_id,
                       resolved_campaign=fx["resolved_campaign"], manifest_path=fx["resolved_path"],
                       statuses={"target-a": "TOUCHED", "target-b": "INERT"})
    _write_keep_screen(fx["store"], keep_id=r2.keep_id,
                       resolved_campaign=fx["resolved_campaign"], manifest_path=fx["resolved_path"],
                       statuses={"target-a": "INERT", "target-b": "TOUCHED"})
    plan = run._build_source_loo_plan(
        fx["store"], [ref1, ref2], [r1, r2],
        resolved_campaign=fx["resolved_campaign"], manifest_path=fx["resolved_path"])

    def write_loo_file(name: str, kid: str, anchor: float, loo_val: float) -> dict:
        p = tmp_path / f"{name}.json"
        raw = json.dumps({
            "operation": "loo",
            "keep_id": kid,
            "comparison": {"anchor_samples": [anchor], "candidate_samples": [loo_val]},
            "disposition": "supports_removal" if loo_val >= anchor else "supports_keep",
        }).encode()
        p.write_bytes(raw)
        return {"path": str(p), "sha256": hashlib.sha256(raw).hexdigest(),
                "disposition": "supports_removal" if loo_val >= anchor else "supports_keep"}

    loo_by_surface = {
        "target-a": {"loo": [write_loo_file("loo-a-k1", r1.keep_id, 100.0, 101.0)], "rebaseline": None},
        "target-b": {"loo": [write_loo_file("loo-b-k2", r2.keep_id, 80.0, 72.0)], "rebaseline": None},
    }
    prod_commit, recipe_hash = "c" * 40, "d" * 64
    promo = run.build_source_promotion_record(
        launches=[{"pair_id": "h-a", "effect": 0.05,
                   "production_commit": prod_commit, "recipe_hash": recipe_hash}],
        deciding_pair_ids=["d-1"],
        production_commit=prod_commit,
        recipe_hash=recipe_hash,
        plan=plan,
        receipts=[r1, r2],
        loo_results_by_surface=loo_by_surface,
    )
    assert promo["loo"]["goodharted_count"] == 1
    assert promo["loo"]["goodharted_keep_ids"] == [r1.keep_id]
    assert len(promo["loo"]["loo_receipts"]) == 2
    assert promo["compounded_gain"] == pytest.approx(0.05)


def test_refuses_missing_count_missing_receipt_unclassed_surface_and_unplanned_keep(tmp_path):
    fx = _setup_run_fixture(tmp_path, target_ids=("target-a",))
    ref, receipt = _make_keep_receipt(
        fx["store"], fx["repo"], filename="k_refuse.c", content="int kr = 1;\n",
        mechanism_id="mech-refuse", selected_target=fx["selected_identity"])
    _write_keep_screen(fx["store"], keep_id=receipt.keep_id,
                       resolved_campaign=fx["resolved_campaign"], manifest_path=fx["resolved_path"],
                       statuses={"target-a": "TOUCHED"})
    plan = run._build_source_loo_plan(
        fx["store"], [ref], [receipt],
        resolved_campaign=fx["resolved_campaign"], manifest_path=fx["resolved_path"])
    prod_commit, recipe_hash = "a" * 40, "b" * 64
    base_kw = dict(
        launches=[{"pair_id": "h1", "effect": 0.05,
                   "production_commit": prod_commit, "recipe_hash": recipe_hash}],
        deciding_pair_ids=["d1"],
        production_commit=prod_commit,
        recipe_hash=recipe_hash,
    )

    # 1. Missing count or missing LOO receipts or missing loo_record -> refuses
    valid_loo = {"schema": loo_touched.SCHEMA, "loo_plan": plan, "goodharted_count": 0,
                 "goodharted_keep_ids": [], "loo_receipts": [str(tmp_path / "r1.json")]}
    with pytest.raises(promotion_evidence.PromotionEvidenceRefusal, match="LOO block refused"):
        run.build_source_promotion_record(**base_kw)
    for bad in (
        {**valid_loo, "goodharted_count": None},
        {**valid_loo, "goodharted_count": True},
        {**valid_loo, "goodharted_count": -1},
        {**valid_loo, "loo_receipts": []},
        {**valid_loo, "loo_receipts": [""]},
        {**valid_loo, "loo_plan": {}},
    ):
        with pytest.raises(promotion_evidence.PromotionEvidenceRefusal, match="LOO block refused"):
            run.build_source_promotion_record(**base_kw, loo_record=bad)

    # 2. Missing LOO receipt / missing comparison in loo_results_by_surface -> refuses
    inconclusive = tmp_path / "inc.json"
    inc_raw = json.dumps({"operation": "loo", "keep_id": receipt.keep_id, "comparison": None}).encode()
    inconclusive.write_bytes(inc_raw)
    with pytest.raises(promotion_evidence.PromotionEvidenceRefusal, match="LOO block refused"):
        run.build_source_promotion_record(
            **base_kw, plan=plan, receipts=[receipt],
            loo_results_by_surface={"target-a": {"loo": [{"path": str(inconclusive)}], "rebaseline": None}})
    with pytest.raises(promotion_evidence.PromotionEvidenceRefusal, match="LOO block refused"):
        run.build_source_promotion_record(
            **base_kw, plan=plan, receipts=[receipt],
            loo_results_by_surface={"target-a": {"loo": [], "rebaseline": None}})

    # 3. Unplanned keep in loo_results_by_surface -> refuses
    unplanned = tmp_path / "unplanned.json"
    unplanned.write_text(json.dumps({
        "operation": "loo", "keep_id": "z" * 64,
        "comparison": {"anchor_samples": [100.0], "candidate_samples": [90.0]}}))
    with pytest.raises(promotion_evidence.PromotionEvidenceRefusal, match="absent from the TOUCHED-scoped LOO plan"):
        run.build_source_promotion_record(
            **base_kw, plan=plan, receipts=[receipt],
            loo_results_by_surface={"target-a": {"loo": [{"path": str(unplanned)}], "rebaseline": None}})

    # 4. Missing / unclassed surface or unplanned keep in source_loo.execute_surface -> refuses
    tip = _git(fx["repo"], "rev-parse", "HEAD")
    tip_tree = _git(fx["repo"], "rev-parse", f"{tip}^{{tree}}")
    launch = rr.CanonicalResolvedRecipe.from_dict(json.loads(fx["launch_path"].read_text()))
    lock_path = fx["store"] / "refuse.lock"
    lock_path.write_text("1")
    owner = claim.HeldCpuClaim({"device_id": "cpu"}, [lock_path], affinity=(fx["cpu"],))
    common = dict(
        directory=tmp_path / "op-fail", store_root=fx["store"], repo=fx["repo"],
        assembled_commit=tip, assembled_tree=tip_tree, keep_references=[ref],
        target=fx["selected_identity"], full_launch=launch, baseline=None,
        frozen_requests=fx["frozen"], instrument=serving.LEGACY_INSTRUMENT,
        pairs=1, cmake_defines=("GGML_NATIVE=ON",), jobs=1,
        build_cpu_list=str(fx["cpu"]), held_cpu=owner, epoch="e",
        campaign_id="c", should_stop=lambda: False)
    with mock.patch.object(owner, "observe", return_value={"status": "held"}), \
            mock.patch.object(serial_run, "verify_exact_anchor"), \
            mock.patch.object(run, "_cpu_arm", return_value=launch):
        for kwargs, err_match in (
            ({"loo_plan": plan, "surface_id": ""}, "LOO surface id is required"),
            ({"loo_plan": plan, "surface_id": "unclassed-surface"}, "not classed by its screen"),
            ({"loo_plan": {}, "surface_id": "target-a"}, "absent from the TOUCHED-scoped LOO plan"),
            ({"loo_plan": run._build_source_loo_plan(
                fx["store"], [ref], [receipt], resolved_campaign=None, manifest_path=None),
              "surface_id": "target-a"}, "not classed by its screen"),
        ):
            with pytest.raises(loo_touched.LOOTouchedRefusal, match=err_match):
                source_loo.execute_surface(**common, **kwargs)


def test_all_inert_surface_skips_all_loo_arms_and_refuses_vacuous_promotion(tmp_path, monkeypatch):
    fx = _setup_run_fixture(tmp_path, target_ids=("target-a",))
    ref_inert, r_inert = _make_keep_receipt(
        fx["store"], fx["repo"], filename="k_only_inert.c", content="int ki = 1;\n",
        mechanism_id="mech-only-inert", selected_target=fx["selected_identity"])
    _write_keep_screen(fx["store"], keep_id=r_inert.keep_id,
                       resolved_campaign=fx["resolved_campaign"], manifest_path=fx["resolved_path"],
                       statuses={"target-a": "INERT"})
    out_dir = tmp_path / "loo-all-inert"
    argv = _finalize_source_and_continuations(fx, tmp_path, [ref_inert], out_dir=out_dir)
    rc, hw_calls = _run_offline_loo(monkeypatch, fx, argv, rates_by_build={})
    assert rc == 0
    assert not [c for c in hw_calls if c[0] == "build"]
    loop_run = json.loads((out_dir / "loop-run.json").read_text())
    assert loop_run["continuation"]["source_loo"]["loo"] == []
    assert loop_run["continuation"]["source_loo"]["loo_scope"] == {
        "surface_id": "target-a", "skipped_inert": [r_inert.keep_id]}
    assert "source_loo_record" not in loop_run
    # serial_run.load_completed accepts the scoped empty-loo result when skipped_inert is non-empty
    cont_row, _ = serial_run.load_completed(out_dir / "loop-continuation.json")
    assert cont_row["source_loo"]["loo_scope"]["skipped_inert"] == [r_inert.keep_id]
    # All-INERT everywhere refuses promotion record creation (no TOUCHED LOO arm to count)
    prod_commit, recipe_hash = "a" * 40, "b" * 64
    with pytest.raises(promotion_evidence.PromotionEvidenceRefusal, match="INERT everywhere"):
        run.build_source_promotion_record(
            launches=[{"pair_id": "h1", "effect": 0.05,
                       "production_commit": prod_commit, "recipe_hash": recipe_hash}],
            deciding_pair_ids=["d1"], production_commit=prod_commit, recipe_hash=recipe_hash,
            plan=loop_run["source_loo_plan"], receipts=[r_inert],
            loo_results_by_surface={"target-a": loop_run["continuation"]["source_loo"]})
