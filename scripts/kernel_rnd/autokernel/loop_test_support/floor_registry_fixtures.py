"""Shared fixtures for floor registry tests."""

from __future__ import annotations

import json
import subprocess

import pytest

from ..loop import apply_registry_serving_floors as ap
from ..loop import floor_registry as fr

BRANCH = "ak/champion/test"


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def commit(repo, files: dict, msg):
    for name, body in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", msg)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture()
def repo(tmp_path):
    r = tmp_path / "llama"
    r.mkdir()
    git(r, "init", "-q", "-b", BRANCH)
    commit(r, {"ggml/a.c": "A", "CMakeLists.txt": "cmake", "tests/t.cpp": "T", "docs/x.md": "D"}, "base")
    return r


def build(tmp_path, repo, name, sha, flags="-O3"):
    b = tmp_path / name
    b.mkdir()
    (b / "VERSION.txt").write_text(f"version: 1 ({sha[:9]})\nbuilt with GNU 15.2.0 for Linux x86_64\n")
    (b / "SHA256SUMS").write_text(f"{'a' * 64}  ./libggml-cpu.so.0\n")
    (b / "PROVENANCE.md").write_text("x")
    (b / "CMakeCache.txt").write_text(
        f"CMAKE_BUILD_TYPE:STRING=Release\nCMAKE_CXX_FLAGS_RELEASE:STRING={flags}\n"
        "GGML_NATIVE:BOOL=ON\nLLAMA_BUILD_TESTS:BOOL=ON\nCMAKE_HOME_DIRECTORY:INTERNAL=/x\n")
    return b


def floor(*, recipe_hash="r" * 64, request="q" * 64, model="m" * 64, threads=48, pairs=5):
    frame = {"recipe_hash": recipe_hash, "request_digest": request, "backend": "cpu",
             "model": {"sha256": model, "path": "/m"}, "drafter": None, "environment": {},
             "topology_prefix": [], "applicability": "same_workload_source_build_treatment_only"}
    row = {"schema": fr.MATCHED_SCHEMA, "unit": "process", "n": 24, "recipe": "t", "recipe_hash": recipe_hash,
           "request_digest": request, "floor_pct": 1.5,
           "interval": {"level": 0.95, "low_pct": 1.0, "high_pct": 3.0}, "comparison_pairs": pairs, "frame": frame,
           "baseline_resolved_recipe": {"execution_digest": "e" * 64,
                                        "argv": ["taskset", "-c", "0", "/x/llama-server", "-t", str(threads)],
                                        "dsos": [{"path": "/b/libggml-cpu.so.0", "sha256": "d" * 64}],
                                        "executable": {"sha256": "f" * 64}},
           "residency": {"window_end": 1000.0}}
    row["content_sha256"] = fr.digest({k: v for k, v in row.items() if k != "content_sha256"})
    return row


QUIET = {"threads": 48, "co_tenancy": "quiet", "claim_class": "decision"}


ROLE = "ds41_test_role"


MASTER_TEXT = """# Master registry (test copy): the comments below must survive every edit.
schema_version: "1"

roles:
  ds41_test_role:
    tier: test   # inline comment
    model:
      name: x

# trailing comment block
observations:
  a: 1
"""


def master_in(tmp_path):
    root = tmp_path / "researchrepo"
    (root / "orchestration").mkdir(parents=True)
    path = root / "orchestration" / "model_registry.yaml"
    path.write_text(MASTER_TEXT)
    return path


def register(tmp_path, master, repo_build_eq, *, flr=None, grade=QUIET, epoch="n1", role=ROLE, note="n"):
    """Calibrated floor -> plan -> applier, exactly as the owning session would."""
    flr = flr or floor()
    f = tmp_path / "campaign" / f"floor-{flr['content_sha256'][:8]}-{grade['claim_class']}.json"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(flr))
    plan = fr.plan_registration(flr, floor_file=f, role=role, equivalence=repo_build_eq, grade=grade,
                                numerics_epoch=epoch, annotation=note)
    return ap.apply_plan(master, plan, allow_dirty=True), plan


def eq_of(tmp_path, repo, name="b"):
    return fr.equivalence_for_build(build(tmp_path, repo, name, git(repo, "rev-parse", "HEAD")),
                                    source_repo=repo)
