"""Shared actor preparation test fixtures."""
from __future__ import annotations

import hashlib
import json
import stat
from dataclasses import dataclass
from pathlib import Path

from ..loop import actor_preparation as preparation
from ..loop import campaign
from . import campaign_fixtures as _campaign


@dataclass(frozen=True)
class _ForwardActorPreparationRequest:
    row: dict

    def to_dict(self):
        return json.loads(json.dumps(self.row))


def _resolved(*, fallback=True):
    raw = _campaign._manifest(production=[_campaign._target("prod")])
    if not fallback:
        raw["fallbacks"]["planner"] = []
    return campaign.resolve_manifest(campaign.CampaignManifest.from_dict(raw),
                                     registry_snapshot=_campaign._registry())


def _fake_executable(tmp_path: Path) -> Path:
    path = tmp_path / "fake-actor"
    path.write_text("""#!/usr/bin/env python3
import json, os, subprocess, sys
prompt = sys.argv[-1]
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "fail_primary" and "gpt-5.6-sol" in sys.argv:
    raise SystemExit(7)
if mode == "child":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                             start_new_session=True)
    open(os.environ["CHILD_PID"], "w").write(str(child.pid))
if "Review this proposed preparation" in prompt:
    print(json.dumps({"accepted": mode != "reject", "reason": "reviewed"}))
elif mode == "invalid":
    print(json.dumps({"compiled": True}))
elif "build_system" in prompt:
    print(json.dumps({"build_system": "cmake", "configured_options": ["-DX=1"],
                      "artifact_expectations": "unverified binary"}))
else:
    print(json.dumps({"mechanism": "tile loop", "target_surface": "src/x.cpp",
                      "target_symbol": "kernel_x", "implementation_plan": "edit one loop"}))
""")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _profile(profile_id, role, binary, *, model=None):
    return preparation.ActorProfile.from_dict({
        "schema": preparation.PROFILE_SCHEMA, "profile_id": profile_id, "role": role,
        "provider": "fake-provider", "model": model or profile_id, "effort": "low",
        "backend_kind": "codex", "binary": str(binary), "binary_sha256": _sha(binary),
    })


def _profiles(binary):
    return {item.profile_id: item for item in (
        _profile("gpt-5.6-sol", "planner", binary),
        _profile("gpt-5.5", "planner", binary),
        _profile("fable-5.1", "critic", binary),
    )}


def _request(profile, *, kind="source", marker="one"):
    row = {"schema": preparation.REQUEST_SCHEMA, "actor_kind": kind,
           "actor_identity": profile.to_dict(),
           "prompt": f"fresh target profile/model/quant/evidence {marker}",
           "mandatory_conflicts": [{"finding": "do not compose"}],
           "proposal": {"proposal_id": "proposal-1", "target_revision_digest": "a" * 64}}
    row["cache_key"] = preparation._digest({
        key: row[key] for key in ("actor_kind", "actor_identity", "prompt",
                                  "mandatory_conflicts", "proposal")})
    return _ForwardActorPreparationRequest(row)


def _budgets():
    return preparation.ActorBudgets(4, 2, 60, 2, 1, 20)
