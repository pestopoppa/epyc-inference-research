"""Shared resume test fixtures."""
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path

from autokernel.controller import experiments
from autokernel.loop import archive, bench, gates, loop, pipeline, resume

TESTDATA = Path(__file__).resolve().parents[1] / "loop" / "testdata" / "resume_ds41_run9c"


ROUND1 = ("akm-q4k-x4-actscale-hoist.lane0."
          "29713a2be3500f2527db7fed59ff5e179f51cb63d6b521288d1107584768e9d1")


ROUND2 = ("akm-q4k-x4-actscale-hoist.lane0."
          "1ea649594464ee6c9e2123b164afd88692bc97426223eb9e7caba956ec23f29e")


SRC = "ggml/src/ggml-cpu/demo.cpp"


EPOCH = "e" * 64


TARGET = resume.target_identity(measurement_surface="serving:demo", model="/models/demo.gguf")


CHANGED_RULES = "rules-changed-since-the-refusal"


GIT_ENV = {"GIT_AUTHOR_NAME": "ak-test", "GIT_AUTHOR_EMAIL": "ak-test",
           "GIT_COMMITTER_NAME": "ak-test", "GIT_COMMITTER_EMAIL": "ak-test"}


def git(repo, *args, stdin=None):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          input=stdin, env={**os.environ, **GIT_ENV}).stdout.decode()


def make_repo(root: Path, files: dict) -> tuple[Path, str]:
    repo = root / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "anchor")
    return repo, git(repo, "rev-parse", "HEAD").strip()


def base_text():
    return "".join(f"line {n}\n" for n in range(1, 21))


def hyp(mechanism="akm-demo-hoist"):
    return loop.Hypothesis(mechanism_id=mechanism, statement="hoist the scales",
                           falsifier="no effect above the floor", target_surface=SRC,
                           target_symbol="demo_symbol")


def comparison(effect=0.0):
    return bench.Comparison(surface="tg128", anchor_samples=[100.0],
                            candidate_samples=[100.0 * (1 + effect)], effect=effect,
                            estimator="median_over_median", pairs=5, noise_floor_pct=1.0,
                            residency={"invocations": 10, "resident": 10})


class Planner:
    """Authors a real edit into the lane; counts every actor call."""

    def __init__(self, repo, hypotheses=(), *, author_raises=None, edit="EDITED"):
        self.repo, self.hypotheses = repo, list(hypotheses)
        self.author_raises, self.edit = author_raises, edit
        self.proposals, self.authored = 0, []

    def propose(self, context):
        self.proposals += 1
        return self.hypotheses[min(self.proposals, len(self.hypotheses)) - 1]

    def author(self, hypothesis, context):
        self.authored.append((hypothesis, list(context.get("prior_patch_rejections", ()))))
        if self.author_raises is not None:
            raise self.author_raises
        path = self.repo / SRC
        path.write_text(path.read_text().replace("line 5\n", f"line 5 {self.edit}\n", 1))
        return (SRC,)


class NoActors:
    """A resumed build must reach the gates with no planner, critic or author call."""

    def __init__(self, case):
        self.case = case

    def propose(self, context):
        self.case.fail("resumed at build: the planner must not be asked")

    def author(self, hypothesis, context):
        self.case.fail("resumed at build: the author must not be asked")

    def review_hypothesis(self, hypothesis, context):
        self.case.fail("resumed: critic pass 1 must not run again")

    def review_patch(self, hypothesis, paths, context):
        self.case.fail("resumed at build: critic pass 2 must not run again")


class Critic:
    def __init__(self, hypothesis_verdicts=(), patch_verdicts=(), *, hypothesis_fails=None):
        self.hypothesis_verdicts = list(hypothesis_verdicts)
        self.patch_verdicts = list(patch_verdicts)
        self.hypothesis_fails = hypothesis_fails
        self.patch_reviews = 0

    def review_hypothesis(self, hypothesis, context):
        if self.hypothesis_fails is not None:
            self.hypothesis_fails.fail("resumed at author: critic pass 1 must not run again")
        return self.hypothesis_verdicts.pop(0) if self.hypothesis_verdicts \
            else loop.Review(True, validator_identity="critic:test", validator_kind="llm_critic",
                             independence="different_family")

    def review_patch(self, hypothesis, paths, context):
        self.patch_reviews += 1
        return self.patch_verdicts.pop(0) if self.patch_verdicts else loop.Review(True)


REFUSAL = "CPU IQK source refused before build: generic per-type marker (the old rule)"


def refusing_gate(_hypothesis, _paths):
    return False, [gates.Verdict("op_scope", False, REFUSAL)]


def passing_gate(_hypothesis, _paths):
    return True, [gates.Verdict("op_scope", True), gates.Verdict("compile", True)]


class Owner:
    """What run.py does around `iterate`: retain the diff, bind, record durably."""

    def __init__(self, store, repo, anchor):
        self.store, self.repo, self.anchor = store, repo, anchor
        self.rows = []

    def _record(self, outcome):
        attempt = outcome.to_attempt()
        attempt.setdefault("spawn_parent", self.anchor)
        resume.bind_checkpoints(attempt, epoch=EPOCH, anchor_commit=self.anchor, target=TARGET)
        with experiments.ExperimentStore(self.store) as store:
            store.record(attempt, epoch=EPOCH, recorded_at=loop._now(), campaign_id="ak-loop")
        self.rows.append(attempt)
        if outcome.resumed_from is not None:
            with resume.ClaimLedger(self.store) as ledger:
                ledger.settle(outcome.resumed_from, self.anchor, result_status=outcome.status)

    def record_abandoned(self, candidate):
        if candidate.hypothesis is not None and candidate.status != "hypothesis_rejected":
            kept = archive.retain_patch(self.store, self.repo, lane="lane0",
                                        mechanism_id=candidate.hypothesis.mechanism_id)
            if kept is not None:
                candidate.retained_patch = {
                    "patch_file": str(kept.resolve()),
                    "metadata_file": str(kept.with_suffix(".json").resolve()),
                    "patch_sha256": resume._sha256(kept.read_bytes())}
        self._record(candidate)

    def record(self, outcome):
        self._record(outcome)

    def rejected(self, attempt):
        with experiments.ExperimentStore(self.store) as store:
            store.record(attempt, epoch=EPOCH, recorded_at=loop._now(), campaign_id="ak-loop")
        self.rows.append(attempt)


def rows_with(store, status):
    connection = sqlite3.connect(Path(store) / "experiments.db")
    try:
        return [json.loads(row[0]) for row in connection.execute(
            "SELECT payload FROM experiments WHERE status=? ORDER BY rowid", (status,))]
    finally:
        connection.close()


class Worker:
    def __init__(self, repo):
        self.name, self.worktree = "lane0", repo


def reset(repo):
    git(repo, "checkout", "--force", "HEAD")
    git(repo, "clean", "-fdq", "--", "ggml/src/")


class Fixture(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ak-resume-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.store = self.tmp / "store"
        self.store.mkdir()
        self.repo, self.anchor = make_repo(self.tmp, {SRC: base_text()})
        self.owner = Owner(self.store, self.repo, self.anchor)

    def refuse_once(self, *, patch_rounds=1, hypothesis=None):
        """One iteration whose accepted patch the (old) op_scope rule refuses."""
        outcome = loop.iterate(
            planner=Planner(self.repo, [hypothesis or hyp()]), critic=Critic(), context={},
            measure=lambda h, p: self.fail("never measured"), gate=refusing_gate,
            commit=lambda h, p, c: self.fail("no commit"), hypothesis_rounds=1,
            patch_rounds=patch_rounds, record_abandoned=self.owner.record_abandoned)
        self.owner.record(outcome)
        reset(self.repo)
        return outcome

    def prepare(self, **overrides):
        kwargs = dict(epoch=EPOCH, anchor_commit=self.anchor, target=TARGET, repo=self.repo,
                      rules_fingerprint=CHANGED_RULES, on_rejected=self.owner.rejected,
                      scratch=self.tmp)
        kwargs.update(overrides)
        return resume.prepare(self.store, **kwargs)

    def claims(self):
        with resume.ClaimLedger(self.store) as ledger:
            return {row["checkpoint_id"]: row for row in ledger.rows()}


class QueuedResumeFixture(Fixture):
    def author_checkpoint(self, mechanism):
        """An accepted hypothesis whose patch failed to compile: resumable at author."""
        outcome = loop.iterate(
            planner=Planner(self.repo, [hyp(mechanism)], edit="BROKEN"), critic=Critic(),
            context={}, measure=lambda h, p: self.fail("never measured"),
            gate=lambda h, p: (False, [gates.Verdict("compile", False, "error: x")]),
            commit=lambda h, p, c: self.fail("no commit"), hypothesis_rounds=1,
            patch_rounds=1, record_abandoned=self.owner.record_abandoned)
        self.owner.record(outcome)
        reset(self.repo)

    def pool(self, planner, critic, gate):
        def reset_lane(worker):
            reset(self.repo)
            return self.anchor

        queue, report = self.prepare()
        (outcome,) = pipeline.run_pool(
            workers=[pipeline.Worker("lane0", self.repo, self.tmp / "build")],
            make_planner=lambda w: planner, make_critic=lambda w: critic,
            build_context=dict, make_gate=lambda w: gate,
            make_measure=lambda w: lambda h, p: comparison(0.0),
            commit=lambda w, h, p, c: self.fail("a null is not kept"),
            champion_head=lambda: self.anchor, reset_to_champion=reset_lane,
            record=self.owner.record,
            record_abandoned=lambda w, candidate: self.owner.record_abandoned(candidate),
            iterations=1, next_resume=queue.take)
        return outcome, report

    def exercise_next_queued_checkpoint(self):
        self.refuse_once(hypothesis=hyp("akm-build"))
        self.author_checkpoint("akm-author")
        gated = []

        def gate(hypothesis, paths):
            gated.append(hypothesis.mechanism_id)
            # The CURRENT gates refuse the resumed build patch (run 10i: the CPU quant
            # probe failed to compile); the re-authored patch passes.
            return refusing_gate(hypothesis, paths) if len(gated) == 1 \
                else passing_gate(hypothesis, paths)

        planner = Planner(self.repo, [])
        planner.propose = lambda context: self.fail("a queued checkpoint remains: "
                                                    "the planner must not be asked")
        outcome, report = self.pool(planner, Critic(hypothesis_fails=self), gate)
        self.assertEqual([row["stage"] for row in report["queued"]], ["build", "author"])
        build_id, author_id = (row["checkpoint_id"] for row in report["queued"])
        self.assertEqual(gated, ["akm-build", "akm-author"])
        self.assertEqual(outcome.status, "measured_null")
        self.assertEqual((outcome.hypothesis.mechanism_id, outcome.resumed_from,
                          outcome.resume_stage), ("akm-author", author_id, "author"))
        self.assertEqual(planner.authored[0][0].mechanism_id, "akm-author")
        (rejected,) = rows_with(self.store, "resume_rejected")
        self.assertEqual((rejected["resumed_from"], rejected["refusal_gate"]),
                         (build_id, "op_scope"))
        claims = self.claims()
        self.assertEqual((claims[build_id]["result_status"],
                          claims[author_id]["result_status"]),
                         ("resume_rejected", "measured_null"))


def load_row():
    return json.loads((TESTDATA / "row_22d950a4.json").read_text())


def preimage(patch: bytes) -> str:
    """The anchor text the hunks need (context and removed lines, hunk by hunk)."""
    lines, inside = [], False
    for line in patch.decode().splitlines():
        if line.startswith("@@"):
            inside = True
        elif inside and line[:1] in {" ", "-"}:
            lines.append(line[1:])
    return "\n".join(lines) + "\n"
