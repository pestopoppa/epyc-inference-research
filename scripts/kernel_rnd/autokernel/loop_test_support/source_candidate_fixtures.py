"""Shared source candidate fixtures."""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from .. import source_candidate as S
from ..execution import worktree as W

CAMPAIGN = "ak-source-test"


CANDIDATE = "akc-source-test"


PROPOSAL = "akp-source-test"


PATH = "ggml/src/kernel.cpp"


SYMBOL = "kernel_step"


def _git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True,
                          text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE).stdout.strip()


class SourceFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="ak-source-candidate-")
        self.addCleanup(self.tmp.cleanup)
        self.repo_path = os.path.join(self.tmp.name, "repo")
        os.makedirs(os.path.join(self.repo_path, "ggml", "src"))
        _git("init", "-b", "measurement", cwd=self.repo_path)
        _git("config", "user.name", "AutoKernel Test", cwd=self.repo_path)
        _git("config", "user.email", "ak@test.invalid", cwd=self.repo_path)
        Path(self.repo_path, PATH).write_text(
            "// kernel fixture\nint kernel_step(int x) {\n    return x + 1;\n}\n",
            encoding="utf-8")
        _git("add", "--", PATH, cwd=self.repo_path)
        _git("commit", "-m", "base", "--", PATH, cwd=self.repo_path)
        self.prod = _git("rev-parse", "HEAD", cwd=self.repo_path)
        _git("commit", "--allow-empty", "-m", "instrument", cwd=self.repo_path)
        self.base = _git("rev-parse", "HEAD", cwd=self.repo_path)
        Path(self.repo_path, PATH).write_text(
            "// kernel fixture\nint kernel_step(int x) {\n    return x + 2;\n}\n",
            encoding="utf-8")
        self.patch = _git("diff", "--unified=1", "--", PATH,
                          cwd=self.repo_path).replace(
                              "@@ -2,3 +2,3 @@", "@@ -2,3 +2,3 @@ int kernel_step(int x) {") + "\n"
        _git("restore", "--", PATH, cwd=self.repo_path)
        self.repo = W.GitRepo(self.repo_path)
        dest = W.SandboxPath.create(
            os.path.join(self.tmp.name, "actor"), sandbox_root=self.tmp.name,
            production_trees=())
        self.actor = self.repo.add_worktree(
            dest, self.base, branch=W.SafeBranch.for_campaign(CAMPAIGN, "source"))
        self.addCleanup(lambda: self.repo.remove_worktree(dest, force=True)
                        if dest.path in self.repo.worktree_paths() else None)

    def proposal(self):
        return {
            "proposal_id": PROPOSAL, "change_class": "arithmetic",
            "change": {"files_and_symbols": [f"{PATH}:{S.FILE_SCOPE}",
                                               f"{PATH}:{SYMBOL}"],
                       "estimated_diff_size": 20},
        }

    def manifest(self, **changes):
        raw = self.patch.encode()
        values = dict(
            campaign_id=CAMPAIGN, proposal_id=PROPOSAL, candidate_id=CANDIDATE,
            source_tree="llama.cpp", production_base_commit=self.prod,
            instrument_commit=self.base, change_class="arithmetic",
            declared_files=(PATH,), declared_symbols={PATH: (S.FILE_SCOPE, SYMBOL)},
            mechanism_id="ak.mechanism.kernel-step/v1",
            patch_sha256=hashlib.sha256(raw).hexdigest(), patch_bytes=raw)
        values.update(changes)
        return S.SourcePatchManifest(**values)
