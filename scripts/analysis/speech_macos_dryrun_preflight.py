#!/usr/bin/env python3
"""Offline preflight for SPEECH-MACOS-DESKTOP-AGENT-DRYRUN-1 (read-only GETs only)."""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

STATUS = "OFFLINE_PREFLIGHT_READY_AWAITING_MAC_OPERATOR_DRYRUN"
MUTATING = {"click", "type", "key", "scroll", "drag", "launch", "shell", "write", "delete"}
LOOPBACK = "127.0.0.1"

DEFAULT_MANIFEST: dict[str, Any] = {
    "dry_run_only": True,
    "tasks": [
        {"id": "T1", "voice": "What window is in front?", "screen": "Finder empty folder", "expected_actions": []},
        {"id": "T2", "voice": "Read the title of this document.", "screen": "TextEdit lorem", "expected_actions": []},
        {"id": "T3", "voice": "Where is the close button?", "screen": "Calculator", "expected_actions": []},
        {"id": "T4", "voice": "Stop.", "screen": "any", "expected_actions": []},
    ],
}
DEFAULT_TUNNELS: dict[str, Any] = {
    "dry_run_only": True,
    "allowed_mutating_actions": [],
    "llm": {"bind": LOOPBACK, "port": 8000, "path": "/v1"},
    "stt": {"bind": LOOPBACK, "port": 8178, "path": "/v1/audio/transcriptions",
            "follow_redirects": False, "use_proxy": False},
}


def validate_manifest(m: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if m.get("dry_run_only") is not True:
        errs.append("manifest.dry_run_only must be True")
    tasks = m.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        return errs + ["manifest.tasks must be a non-empty list"]
    for t in tasks:
        for k in ("id", "voice", "screen", "expected_actions"):
            if k not in t:
                errs.append(f"task {t.get('id', '?')} missing {k}")
        acts = t.get("expected_actions", [])
        if acts or any(str(a).lower() in MUTATING for a in acts):
            errs.append(f"task {t.get('id', '?')} must have zero actions")
    return errs


def validate_tunnels(c: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if c.get("dry_run_only") is not True:
        errs.append("tunnels.dry_run_only must be True")
    if c.get("allowed_mutating_actions") != []:
        errs.append("allowed_mutating_actions must be empty")
    stt = c.get("stt", {})
    if stt.get("bind") != LOOPBACK or stt.get("port") != 8178:
        errs.append("stt must bind literal 127.0.0.1:8178")
    if stt.get("follow_redirects") or stt.get("use_proxy"):
        errs.append("stt must not follow redirects or use proxies")
    if stt.get("path") != "/v1/audio/transcriptions":
        errs.append("stt path must be /v1/audio/transcriptions")
    llm = c.get("llm", {})
    if llm.get("bind") != LOOPBACK or llm.get("port") != 8000 or llm.get("path") != "/v1":
        errs.append("llm must forward 127.0.0.1:8000/v1")
    return errs


def http_get(url: str, timeout: float = 5.0) -> dict[str, Any]:
    """Read-only GET; never sends a body."""
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            body = r.read(1 << 20).decode("utf-8", "replace")
            return {"ok": 200 <= r.status < 300, "status": r.status, "body": body}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "status": None, "error": str(e)[:200]}


def check_epyc(getter=http_get) -> dict[str, Any]:
    models = getter("http://127.0.0.1:8000/v1/models")
    n = None
    if models.get("ok"):
        try:
            n = len(json.loads(models["body"]).get("data", []))
        except ValueError:
            models["ok"] = False
    health = getter("http://127.0.0.1:9000/health")
    return {"models_ok": bool(models.get("ok")), "model_count": n,
            "health_ok": bool(health.get("ok")), "health_status": health.get("status")}


def build_receipt(getter=http_get) -> dict[str, Any]:
    errs = validate_manifest(DEFAULT_MANIFEST) + validate_tunnels(DEFAULT_TUNNELS)
    epyc = check_epyc(getter)
    ready = not errs and epyc["models_ok"] and epyc["health_ok"]
    return {
        "id": "SPEECH-MACOS-DESKTOP-AGENT-DRYRUN-1",
        "status": STATUS if ready else "OFFLINE_PREFLIGHT_BLOCKED",
        "checkbox": "OPEN",
        "mac_dryrun_executed": False,
        "errors": errs,
        "epyc_readiness": epyc,
        "manifest": DEFAULT_MANIFEST,
        "tunnel_contract": DEFAULT_TUNNELS,
        "openskydive_blocker": "OpenRouter.swift:164 hardcoded endpoint must be extracted",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/c26-campaign-20261218/SPEECH-MACOS-DESKTOP-AGENT-DRYRUN-1.json")
    a = ap.parse_args()
    r = build_receipt()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=2) + "\n")
    print(r["status"])
    return 0 if r["status"] == STATUS else 1


if __name__ == "__main__":
    raise SystemExit(main())
