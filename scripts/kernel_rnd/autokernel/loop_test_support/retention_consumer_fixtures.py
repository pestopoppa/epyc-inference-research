"""Shared fixtures for retention consumer tests."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .. import storage
from ..loop import candidate_manifest as cm
from ..loop import resolved_recipe as rr
from ..loop import retention
from ..loop import retention_consumer as rc

NOW = datetime(2026, 9, 9, tzinfo=timezone.utc)


def _source(path: Path) -> cm.SourceIdentity:
    return cm.SourceIdentity("research", str(path), "sha1", "1" * 40, "2" * 40)


def _manifest(path: Path) -> cm.CandidateManifest:
    source = _source(path)
    build = cm.BuildIdentity(
        "build", "3" * 64, cm.source_set_digest((source,)),
        rr.ArtifactDigest("executable", str(path / "bin"), "4" * 64),
        (rr.ArtifactDigest("dso", str(path / "lib.so"), "5" * 64),))
    target = cm.CandidateTarget("target", "6" * 64, "cpu", build.execution_digest,
                                "7" * 64, "8" * 64, "9" * 64, None,
                                "b" * 64, True)
    return cm.CandidateManifest("candidate", "c" * 64, "d" * 64, (source,),
                                (build,), (target,), (), "e" * 64).validated()


def _state(manifest: cm.CandidateManifest) -> cm.CandidateState:
    return cm.CandidateState(manifest.production_ref_digest, manifest.manifest_digest,
                             None, 0, 0, 0, (), (), (), (), (), ()).validated()


def _node(path: Path, *, size: int | None = None) -> retention.ArtifactNode:
    digest = storage.hash_tree_manifest(path)
    return retention.ArtifactNode(
        "old-build", "build_dir", (), str(path), "expirable",
        storage.measure_usage(path).bytes_on_disk if size is None else size,
        retention.ExpiryDescriptor(
            "campaign", digest, "hash_and_provenance_only", "rejected_candidate_build_tree",
            "candidate rejected", "retention-v1", "maintenance",
            {"candidate_id": "old", "candidate_status": "rejected",
             "champion_status": "none", "evaluation_events_journaled": True}))


def _view(tmp_path: Path, *, generation: int = 1, extra_roots=(), uncertain=(),
          branch="experiment") -> tuple[rc.NativeRetentionView, Path]:
    old = tmp_path / "owned" / "old"
    old.mkdir(parents=True)
    (old / "artifact").write_text("obsolete", encoding="utf-8")
    manifest = _manifest(tmp_path / "repo")
    nodes = (
        retention.ArtifactNode("production", "candidate_artifact", (), None,
                               "permanent_in_repo", None, None),
        retention.ArtifactNode("rollback", "candidate_artifact", (), None,
                               "permanent_in_repo", None, None),
        retention.ArtifactNode("tip", "candidate_artifact", (), None,
                               "permanent_in_repo", None, None),
        _node(old),
    )
    roots = rc.NativeRoots(("production",), ("rollback",), launch_intents=extra_roots)
    identity = rc.NativeArtifactIdentity("old-build", str(old), nodes[-1].expiry.sha256,
                                         branch, _source(tmp_path / "repo"))
    view = rc.NativeRetentionView("native", generation, _state(manifest),
                                  (rc.ManifestArtifacts(manifest, ("tip",)),), nodes,
                                  roots, (identity,), uncertain)
    return view, old


def _policy(tmp_path):
    return storage.StoragePolicy(1, owned_roots=(str(tmp_path / "owned"),))
