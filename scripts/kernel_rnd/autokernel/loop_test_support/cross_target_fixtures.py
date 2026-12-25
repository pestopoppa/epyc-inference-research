"""Shared cross target fixtures."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from ..loop import cross_target as ct
from ..loop import lane_targets

C = "c" * 40


def ev(lane="q38fn"):
    return {"lane": lane, "candidate_commit": C, "anchor_commit": "a" * 40,
            "nmse": {"served_shapes": True, "widths": [1, 2, 3, 4, 5], "quant_types": ["IQ2_XXS"], "max_nmse": 1e-4},
            "ppl": {"anchor_ppl": 10.0, "candidate_ppl": 10.02, "reference_ppl": 10.0},
            "coherence": {"prompts": [{"prompt_tokens": 5000, "agreement": 0.99},
                                      {"prompt_tokens": 6000, "agreement": 0.98}],
                          "reference_agreement": [0.99, 0.99]},
            "canary": {"tokens": 1024, "distinct4_ratio": 0.9, "anchor_distinct4_ratio": 0.9, "longest_repeat_run": 4}}


CHAMPION = "ak/champion/llama-cpp-test"


DS41_WB, Q38_WB = "experimental/ds41-wb", "experimental/q38-wb"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def _write(path: Path, body) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def g0_pass(**_kw):
    return {"passed": True, "reason": "no kernel path lost"}


@pytest.fixture
def world(tmp_path):
    """One repo. THE champion is checked out in its own tree, as pool.CHAMPION_TREE
    is. Each lane's working branch is checked out in its lane tree."""
    repo = tmp_path / "llama"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "base")
    _git(repo, "config", "user.name", "t")
    _git(repo, "config", "user.email", "t@t")
    (repo / "ggml").mkdir()
    (repo / "ggml" / "ops.cpp").write_text("a\nb\nc\nd\ne\nf\ng\nh\n")
    (repo / "src").mkdir()
    (repo / "src" / "deepseek.cpp").write_text("ds\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "champion")
    for branch in (CHAMPION, DS41_WB, Q38_WB):
        _git(repo, "branch", branch)
    champ_tree = tmp_path / "ak-loop-tree"
    _git(repo, "worktree", "add", "-q", str(champ_tree), CHAMPION)
    trees = {}
    for name, branch in (("ds41", DS41_WB), ("q38", Q38_WB)):
        trees[name] = tmp_path / f"lane-{name}"
        _git(repo, "worktree", "add", "-q", str(trees[name]), branch)
    owned0 = _write(tmp_path / "ds41" / "owned.json", {"ds41-t": {
        "launch": str(tmp_path / "l0.json"), "frozen_prompts": str(tmp_path / "p0.json")}})
    owned1 = _write(tmp_path / "q38" / "owned.json", {"q38-t": {
        "launch": str(tmp_path / "l1.json"), "frozen_prompts": str(tmp_path / "p1.json")}})
    binding = _write(tmp_path / "bind" / "lane-targets.json", {
        "schema": lane_targets.SCHEMA, "champion": {"branch": CHAMPION}, "lanes": {
            "lane0": {"target_id": "ds41-t", "owned_targets": str(owned0),
                      "exclusive_paths": ["src/deepseek*.cpp"], "as_peer_floor_file": None,
                      "as_peer_max_regression_pct": 2.0, "working_branch": DS41_WB},
            "lane1": {"target_id": "q38-t", "owned_targets": str(owned1),
                      "exclusive_paths": ["src/qwen*.cpp"], "as_peer_floor_file": None,
                      "as_peer_max_regression_pct": 2.0, "working_branch": Q38_WB}}})
    ds41 = lane_targets.resolve(binding, "lane0", target_id="ds41-t", workers=1, lock=False,
                                working_branch=DS41_WB, canonical_champion=CHAMPION)
    q38 = lane_targets.resolve(binding, "lane1", target_id="q38-t", workers=1, lock=False,
                               working_branch=Q38_WB, canonical_champion=CHAMPION)
    worker = tmp_path / "worker-q38"
    _git(repo, "worktree", "add", "-q", "--detach", str(worker), Q38_WB)
    return {"repo": repo, "trees": trees, "champ_tree": champ_tree, "worker": worker,
            "ds41": ds41, "q38": q38, "store": tmp_path / "ds41-store"}


def _keep(tree: Path, rel: str, text: str, message: str) -> str:
    (tree / rel).write_text(text)
    _git(tree, "commit", "-q", "-am", message)
    return _git(tree, "rev-parse", "HEAD")


def _cross(passed=True, effect=0.0, decisive=False, required=True):
    return {"required": required, "passed": passed, "peers": [] if not required else [
        {"lane": "lane1", "target_id": "q38-t", "passed": passed, "effect": effect,
         "decisive": decisive, "reason": "peer regressed" if not passed else "ok"}]}


UNCHANGED = {"q38-t": {"observed": True, "unchanged": True, "losses": [], "changed": []}}


REGRESSED = _cross(passed=False, effect=-0.35, decisive=True)


def _hold(world, text="a\nb\nc\nd\ne\nf\ng\nH\n", mechanism="m-ds41-only"):
    """A DS41 keep that regresses Q38FN: held, gate queued."""
    keep = _keep(world["trees"]["ds41"], "ggml/ops.cpp", text, "ds41 keep")
    row = ct.record_keep(world["ds41"], repo=world["repo"], keep_commit=keep,
                         decision=ct.decide(REGRESSED, UNCHANGED), cross=REGRESSED,
                         coverage=UNCHANGED, mechanism_id=mechanism, store=world["store"],
                         fold_check=g0_pass)
    return keep, row


def _gate(world, pid, line="if (model.arch == LLM_ARCH_DEEPSEEK2) { fast(); }\n", n=1):
    tree = world["trees"]["ds41"]
    path = tree / "src" / "deepseek.cpp"
    path.write_text(path.read_text() + line)
    _git(tree, "commit", "-q", "-am", f"gate {n}")
    gate = _git(tree, "rev-parse", "HEAD")
    statement = f"Gate the held keep to DeepSeek only. GATES-KEEP: {pid[:12]}"
    row = ct.record_keep(world["ds41"], repo=world["repo"], keep_commit=gate,
                         decision=ct.decide(_cross(effect=0.3, decisive=True), UNCHANGED),
                         cross=_cross(effect=0.3, decisive=True), coverage=UNCHANGED,
                         mechanism_id=f"m-gate-{n}", store=world["store"],
                         declaration_texts=(statement,), fold_check=g0_pass)
    return gate, row
