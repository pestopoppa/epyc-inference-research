"""Synthetic anchor and keep-path setup shared by legacy loop tests."""

from __future__ import annotations

import io
import json
import signal
import subprocess
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest import mock

from autokernel.loop import (
    accumulate,
    anchor,
    bench,
    champion,
    gates,
    hotspots,
    lane_watchdog,
    loop,
    pipeline,
)
from autokernel.loop import run as run_mod

CANONICAL = champion.CANONICAL_BRANCH


def _sh(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *args],
        capture_output=True, text=True, timeout=60)
    if done.returncode != 0:
        raise AssertionError(f"git {' '.join(args)}: {done.stderr}")
    return done.stdout.strip()


class AnchorKeepFixture(unittest.TestCase):
    """One simulated keep, end-to-end through `run.main`'s automatic path."""

    GOOD_SEED = "USE THE MEASURED MFMA LEVER FROM THE BACKLOG"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # `run.main` installs SIGTERM/SIGINT handlers; put the suite's back after.
        for sig in (signal.SIGTERM, signal.SIGINT):
            self.addCleanup(signal.signal, sig, signal.getsignal(sig))

        # The champion tree: a real repo with THE canonical branch checked out.
        self.repo = self.root / "tree"
        self.repo.mkdir()
        subprocess.run(["git", "-C", str(self.repo), "init", "-q", "-b", CANONICAL],
                       capture_output=True, text=True, timeout=60)
        for key, value in (("user.email", "t@t"), ("user.name", "t")):
            subprocess.run(["git", "-C", str(self.repo), "config", key, value],
                           capture_output=True, text=True, timeout=60)
        kernel = self.repo / "ggml/src/kernel.c"
        kernel.parent.mkdir(parents=True)
        kernel.write_text("base\n", encoding="utf-8")
        _sh(self.repo, "add", "ggml/src/kernel.c")
        _sh(self.repo, "commit", "-q", "-m", "champion tip")
        self.tip = _sh(self.repo, "rev-parse", "HEAD")

        self.store = self.root / "store"
        startup_anchor = self.store / "anchor-gen-001"
        startup_anchor.mkdir(parents=True)
        (startup_anchor / "provenance.json").write_text(json.dumps(
            {"champion_commit": self.tip, "build_recipe": {"name": "house-gpu"}}),
            encoding="utf-8")
        self.startup_anchor = startup_anchor
        (startup_anchor / "bin").mkdir()
        (startup_anchor / "bin/libggml-cpu.so").write_bytes(b"synthetic kernel library")
        (self.root / f"{bench.MEASURED_FLOOR_MODEL_STEM}.gguf").write_text("", encoding="utf-8")

        # R22-6's live shape, riding along: one good seed, two unreadable files.
        inbox_dir = self.store / "inbox"
        inbox_dir.mkdir()
        (inbox_dir / "seed.md").write_text(f"  {self.GOOD_SEED}\n", encoding="utf-8")
        (inbox_dir / "bad-utf8.md").write_bytes(b"\xff\xfe\xfa")
        (inbox_dir / "dangling.md").symlink_to(inbox_dir / "no-such-target")

    def _run_one_keep(self, *, candidate_symbols=None, surface=None, refuse_first=False,
                      fail_disposition=False, no_edit=False, refuse_all=False,
                      dirty_extra=False, allow_untested_actors=True):
        """Drive `run.main` through exactly one kept iteration; return the record."""
        accumulate.Bundle(champion_of_record=self.tip, tip=self.tip,
                          surface=surface).save(self.store, surface=surface)
        compile_calls: list[dict] = []
        planners: list = []
        scratch = self.root / "scratch-verify"
        repo, root, tip = self.repo, self.root, self.tip

        dispatch_calls = []
        def fake_dispatch(*_args, **_kwargs):
            dispatch_calls.append(1)
            failed = refuse_all or (refuse_first and len(dispatch_calls) == 1)
            return gates.Verdict("no_fallback_dispatch", not failed,
                                 "synthetic first refusal" if failed else "")

        def fake_compiles(source_root, build_dir, *, cmake_defines, jobs, cpu_list,
                          targets=gates.DEFAULT_TARGETS, cmake="cmake"):
            compile_calls.append({"source": Path(source_root),
                                  "dest": Path(build_dir),
                                  "targets": tuple(targets)})
            (Path(build_dir) / "bin").mkdir(parents=True, exist_ok=True)
            (Path(build_dir) / "bin" / "llama-bench").write_text("elf",
                                                                 encoding="utf-8")
            (Path(build_dir) / "bin/libggml-cpu.so").write_bytes(b"synthetic kernel library")
            return gates.Verdict("compile", True)

        def synthetic_symbols(path):
            # Builds and serving observations in this harness are doubles. Supply
            # their symbol observation too, but run the real preservation gate,
            # source inventory, verdict persistence, and promotion/pruning owners.
            if candidate_symbols is not None and Path(path).parent.parent == root / "lane0-build":
                return candidate_symbols
            return ["ggml_compute_forward_mul_mat"]

        class _Planner:
            def __init__(self, workspace):
                self.workspace = Path(workspace)
                self.contexts: list[dict] = []
                planners.append(self)

            def propose(self, context):
                self.contexts.append(dict(context))
                return loop.Hypothesis(mechanism_id="akm-e2e-keep", statement="s",
                                       falsifier="f", target_surface="ggml/src/kernel.c",
                                       target_symbol="sym")

            def author(self, hypothesis, context):
                if not no_edit:
                    (self.workspace / "ggml/src/kernel.c").write_text(
                        "patched\n", encoding="utf-8")
                if dirty_extra:
                    (self.workspace / "untracked.txt").write_text("unretained data")
                return ("ggml/src/kernel.c",)

        class _Critic:
            def __init__(self, workspace):
                pass

            def review_hypothesis(self, hypothesis, context):
                return loop.Review(True)

            def review_patch(self, hypothesis, paths, context):
                return loop.Review(True)

        def fake_compare(anchor_arm, candidate_arm, model, **kw):
            # The lane's A/B keeps (decisively over the pp512 floor); the anchor
            # guard's A/A of two same-commit builds reads exactly zero.
            effect = 0.05 if anchor_arm.name == "anchor" else 0.0
            return bench.Comparison(
                surface=kw["surface"], anchor_samples=[100.0] * 4,
                candidate_samples=[100.0 * (1 + effect)] * 4, effect=effect,
                estimator="median_over_median", pairs=kw["pairs"],
                noise_floor_pct=kw["noise_floor_pct"],
                residency={"invocations": 10, "resident": 10},
                calibrated=kw["calibrated"])

        def fake_provision(count, **kwargs):
            lane, build = root / "lane0", root / "lane0-build"
            if not (lane / ".git").exists():
                _sh(repo, "worktree", "add", "--detach", str(lane), tip)
            build.mkdir(exist_ok=True)
            return [pipeline.Worker("lane0", lane, build)]

        @contextmanager
        def fake_hold(*args, **kwargs):
            yield {"device_id": "e2e-double"}

        real_verify = anchor.verify
        real_validate = run_mod.integrity.validate_candidate
        real_record = run_mod.archive.record

        def fixture_validate(worktree, paths, **kwargs):
            if no_edit:
                # CONTROL_ONLY: reach a later refusal with no source delta;
                # native lane-cleanliness proof and record callbacks remain real.
                return run_mod.integrity.CandidateIntegrity(
                    tuple(paths), run_mod.integrity.candidate_tree(worktree), ())
            return real_validate(worktree, paths, **kwargs)

        def record_with_fault(store, attempt, **kwargs):
            if fail_disposition and attempt.get("status") == "gate_refused":
                raise OSError("synthetic disposition archive failure")
            return real_record(store, attempt, **kwargs)

        def verify_in_scratch(**kwargs):
            kwargs["scratch_build"] = scratch
            return real_verify(**kwargs)

        argv = ["--worktree", str(self.repo),
                "--anchor-build", str(self.startup_anchor),
                "--model", str(self.root / f"{bench.MEASURED_FLOOR_MODEL_STEM}.gguf"), "--store", str(self.store),
                "--iterations", "1", "--workers", "1",
                "--worker-root", str(self.root / "lanes"),
                "--worker-build-root", str(self.root / "builds")]
        if allow_untested_actors:
            argv += ["--allow-untested-actor-seats", "synthetic fixture actors"]
        out = io.StringIO()
        # CONTROL_ONLY: exercise the in-process core so fake actors/builds remain installed;
        # separate watchdog tests cover the subprocess supervision boundary.
        with mock.patch.object(lane_watchdog, "_SUPERVISED", True), \
             mock.patch.object(run_mod.integrity, "validate_candidate", side_effect=fixture_validate), \
             mock.patch.object(run_mod.archive, "record", side_effect=record_with_fault), \
             mock.patch.object(gates, "compiles", fake_compiles), \
             mock.patch.object(run_mod.kernel_coverage, "_nm", synthetic_symbols), \
             mock.patch.object(gates, "op_correctness",
                               lambda _b, **_k: gates.Verdict("op_correctness", True)), \
             mock.patch.object(gates, "affected_op_scope", return_value=("MUL_MAT",)), \
             mock.patch.object(gates, "deterministic",
                               lambda *_a, **_k: gates.Verdict("determinism", True)), \
             mock.patch.object(gates, "no_fallback_dispatch", fake_dispatch), \
             mock.patch.object(run_mod.bench, "compare", fake_compare), \
             mock.patch.object(run_mod.actors, "AgentPlanner",
                               lambda workspace, **_: _Planner(workspace)), \
             mock.patch.object(run_mod.actors, "AgentCritic",
                               lambda workspace, **_: _Critic(workspace)), \
             mock.patch.object(run_mod.pool, "provision", fake_provision), \
             mock.patch.object(run_mod.claim, "hold", fake_hold), \
             mock.patch.object(run_mod.hotspots, "profile",
                               mock.Mock(side_effect=hotspots.ProfileFailed("e2e"))), \
             mock.patch.object(run_mod.workload_contract, "verify_workload",
                               lambda _m: mock.Mock(n_embd=1536,
                                                    dominant_quant="Q4_K", quant_label="Q4_K")), \
             mock.patch.object(run_mod.production, "refresh",
                               lambda **kw: run_mod.production.Refresh(
                                   published=False, reason="stubbed for the e2e")), \
             mock.patch.object(run_mod.anchor, "verify", verify_in_scratch), \
             redirect_stdout(out):
            rc = run_mod.main(argv)
        return rc, compile_calls, planners, scratch, out.getvalue()
