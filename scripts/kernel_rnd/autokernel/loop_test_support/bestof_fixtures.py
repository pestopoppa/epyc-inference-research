"""Shared bestof fixtures."""

from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

from autokernel.loop import actor_metrics, archive, bestof, scratch
from autokernel.loop.loop import ActorStopped, Hypothesis, Review

TARGET = "ggml/src/kernel.c"


OTHER = "ggml/src/other.c"


HYP = Hypothesis("akh-bestof", "statement", "falsifier", f"{TARGET}: f()", "f")


def _git(repo: Path, *args: str, input_bytes: bytes | None = None) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], input=input_bytes,
                          capture_output=True, timeout=120)
    if done.returncode:
        raise AssertionError(f"git {args}: {done.stderr.decode()}")
    return done.stdout.decode().strip()


def _worktrees(repo: Path) -> set[str]:
    listing = _git(repo, "worktree", "list", "--porcelain")
    return {line.split(" ", 1)[1] for line in listing.splitlines() if line.startswith("worktree ")}


class Fixture(unittest.TestCase):
    """A real repo, a detached lane worktree at `base`, a patch store."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.repo = self.root / "repo"
        (self.repo / "ggml/src").mkdir(parents=True)
        (self.repo / TARGET).write_text("int f(void) { return 1; }\n")
        (self.repo / OTHER).write_text("int g(void) { return 2; }\n")
        _git(self.repo, "init", "-q")
        _git(self.repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
        _git(self.repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")
        self.base = _git(self.repo, "rev-parse", "HEAD")
        self.workers = self.root / "workers"
        self.lane = self.workers / "lane0"
        _git(self.repo, "worktree", "add", "--detach", str(self.lane), self.base)
        self.store = self.root / "store"
        self.registry = self.real_registry()
        self.stop = threading.Event()

    def real_registry(self, min_free_bytes=0):
        return scratch.ScratchRegistry(self.root / "scratch", owner={"test": self.id()},
                                       min_free_bytes=min_free_bytes)

    def tearDown(self):
        self._tmp.cleanup()

    def panel(self, authors, *, specs="off,medium", registry=None, validator=None, **kw):
        specs = bestof.parse_authors(specs)
        return bestof.AuthorPanel(
            lane="lane0", specs=specs,
            make_author=lambda spec, ws, stop: authors[spec.thinking](spec, Path(ws), stop),
            scratch=registry or self.registry, budget=bestof.author_budget(len(specs)),
            validator=validator or bestof.integrity_validator,
            retain=lambda **patch: archive.retain_patch_bytes(self.store, **patch),
            should_stop=self.stop.is_set, **kw)

    def call(self, panel, solo=None, lane=None, context=None):
        records = []
        solo = solo or (lambda h, c: (_ for _ in ()).throw(AssertionError("solo called")))
        result = panel(HYP, context or {"k": "v"}, lane=lane or (self.lane, self.base),
                       solo=solo, record=records.append)
        return result, records

    def assert_no_scratch_left(self):
        root = str(Path(self.registry.root).resolve())
        left = {p for p in _worktrees(self.repo) if p.startswith(root)}
        self.assertEqual(left, set(), "a scratch worktree survived the panel")
        for kind in ("author", "worktrees"):
            home = Path(root) / kind
            self.assertFalse(home.exists() and any(home.iterdir()), f"{home} not empty")
        for kind, path in getattr(self.registry, "events", []):
            if kind == "create":
                self.assertFalse(Path(path).exists(), path)


class Editor:
    """An author that edits the target in ITS workspace and reports it."""

    def __init__(self, spec, ws, stop, *, text="int f(void) { return 7; }\n", path=TARGET,
                 barrier=None, delay=0.0, log=None, rows=None):
        self.spec, self.ws, self.stop = spec, ws, stop
        self.text, self.path, self.barrier, self.delay, self.log = text, path, barrier, delay, log
        self.rows = rows

    def author(self, hypothesis, context):
        if self.log is not None:
            self.log.append(("start", self.spec.label, time.monotonic()))
        if self.barrier is not None:
            self.barrier.wait(timeout=10)      # only a CONCURRENT runner releases it
        time.sleep(self.delay)
        (self.ws / self.path).write_text(self.text)
        if self.rows is not None:
            _write_metric_rows(self.ws, self.spec, **self.rows)
        if self.log is not None:
            self.log.append(("end", self.spec.label, time.monotonic()))
        return (self.path,)


class Blocker:
    """An author whose call runs until the panel's stop reaches it (the C22 path)."""

    def __init__(self, spec, ws, stop, *, barrier=None, log=None, edit=True):
        self.spec, self.ws, self.stop, self.barrier, self.log, self.edit = \
            spec, ws, stop, barrier, log, edit
        self.stopped = threading.Event()

    def author(self, hypothesis, context):
        if self.log is not None:
            self.log.append(("start", self.spec.label, time.monotonic()))
        if self.barrier is not None:
            self.barrier.wait(timeout=10)
        if self.edit:
            (self.ws / TARGET).write_text("int f(void) { return 99; } /* partial */\n")
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if self.stop():
                self.stopped.set()
                if self.log is not None:
                    self.log.append(("stopped", self.spec.label, time.monotonic()))
                raise ActorStopped("stop asked during the actor call; group ended")
            time.sleep(0.01)
        raise AssertionError("the panel never stopped the losing author")


def _write_metric_rows(ws: Path, spec, *, steps, decoded):
    target = ws.parent / actor_metrics.REPLY_DIR_NAME
    target.mkdir(parents=True, exist_ok=True)
    with open(target / actor_metrics.CALL_LOG_NAME, "a") as fh:
        fh.write(json.dumps({"schema": actor_metrics.METRICS_SCHEMA, "role": "author",
                             "wall_s": 1.5, "failure_class": None,
                             "opencode": {"totals": {"steps": steps, "decoded_tokens": decoded,
                                                     "compactions": 0}},
                             "budgets": {"thinking": spec.thinking}}) + "\n")
        fh.write(json.dumps({"schema": "vb-ak-seat.call.v1", "sealed": True}) + "\n")


class _Planner:
    def __init__(self):
        self.author_calls = 0

    def propose(self, context):
        return HYP

    def author(self, hypothesis, context):
        self.author_calls += 1
        raise AssertionError("the single author must not run under a panel")


class _Critic:
    def __init__(self, patch_error=None):
        self.patch_error = patch_error

    def review_hypothesis(self, hypothesis, context):
        return Review(True)

    def review_patch(self, hypothesis, paths, context):
        if self.patch_error is not None:
            raise self.patch_error
        return Review(False, "patch rejected by the critic")
