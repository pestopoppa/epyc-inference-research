#!/usr/bin/env python3
"""Colab Public API (v1beta) runtime provisioning helper.

Avoids the legacy /tun/m/assign endpoint (30s HTTP 503s). Stdlib-only at
import time; colab_cli is imported lazily inside functions that need it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

BASE_V1BETA = "https://colaboratory.googleapis.com/v1beta"
BASE_V1 = "https://colaboratory.googleapis.com/v1"
DEFAULT_QUOTA_PROJECT = "gen-lang-client-0289338565"
SERVICE_NAME = "colaboratory.googleapis.com"

_GPU = {"G4", "A100", "H100", "L4", "T4"}


def default_quota_project() -> str:
    return os.environ.get("COLAB_QUOTA_PROJECT", DEFAULT_QUOTA_PROJECT)


def parse_gpu_spec(spec: str) -> tuple[str, str, str]:
    """'A100-HM' -> (VARIANT_GPU, A100, SHAPE_HIGHMEM)."""
    s = spec.strip().upper()
    if s == "CPU":
        return ("VARIANT_CPU", "NONE", "SHAPE_STANDARD")
    shape = "SHAPE_STANDARD"
    if s.endswith("-HM"):
        s, shape = s[:-3], "SHAPE_HIGHMEM"
    if s not in _GPU:
        raise ValueError(f"unknown GPU spec: {spec!r}")
    return ("VARIANT_GPU", s, shape)


def _headers(quota_project: str) -> dict[str, str]:
    return {"x-goog-user-project": quota_project}


def _json(resp: Any) -> dict:
    resp.raise_for_status()
    return resp.json() if getattr(resp, "content", True) else {}


def endpoint_from_url(url: str) -> str:
    """'https://8080-gpu-g4-s-abc-c.region.prod.r.colab.dev' -> 'gpu-g4-s-abc'."""
    host = urlparse(url).hostname or ""
    label = host.split(".")[0]
    if label[:1].isdigit() and "-" in label:
        label = label.split("-", 1)[1]
    if label.endswith("-c"):
        label = label[:-2]
    return label


def _extract(op_response: dict, quota_project: str, spec: str) -> dict:
    ci = op_response.get("connectionInfo") or {}
    url = ci.get("url", "")
    endpoint = ci.get("endpoint") or endpoint_from_url(url)
    return {
        "runtime_name": op_response.get("name", ""),
        "endpoint": endpoint,
        "url": url,
        "token": ci.get("token") or ci.get("proxyToken", ""),
        "expire_time": op_response.get("expireTime") or ci.get("expireTime"),
        "spec": spec,
        "quota_project": quota_project,
    }


def create_runtime(sess, quota_project: str, spec_str: str,
                   max_polls: int = 10, wait_timeout: str = "30s") -> dict:
    variant, accel, shape = parse_gpu_spec(spec_str)
    url = (f"{BASE_V1BETA}/runtimes?runtimeId=r-{uuid.uuid4()}"
           f"&requestId={uuid.uuid4()}")
    body = {"runtimeSpec": {"variant": variant, "accelerator": accel,
                            "shape": shape}}
    op = _json(sess.post(url, json=body, headers=_headers(quota_project)))
    polls = 0
    while op.get("done") is not True:
        if op.get("error"):
            break
        if polls >= max_polls:
            raise RuntimeError(
                f"runtime create {spec_str}: not done after {max_polls} polls")
        polls += 1
        op = _json(sess.get(f"{BASE_V1}/{op['name']}:wait?timeout={wait_timeout}",
                            headers=_headers(quota_project)))
    if op.get("error"):
        raise RuntimeError(f"runtime create {spec_str} failed: {op['error']}")
    return _extract(op.get("response") or {}, quota_project, spec_str)


def provision_with_fallback(sess, quota_project: str,
                            gpu_order=("G4", "A100-HM"), max_polls: int = 10) -> dict:
    errors = []
    for spec in gpu_order:
        try:
            return create_runtime(sess, quota_project, spec, max_polls=max_polls)
        except Exception as e:  # one attempt per spec, no retry loops
            errors.append(f"{spec}: {e}")
    raise RuntimeError("all GPU specs failed: " + "; ".join(errors))


def list_runtimes(sess, quota_project: str) -> dict:
    return _json(sess.get(f"{BASE_V1BETA}/runtimes", headers=_headers(quota_project)))


def delete_runtime(sess, quota_project: str, runtime_name: str) -> dict:
    return _json(sess.delete(f"{BASE_V1BETA}/{runtime_name}?allowMissing=true",
                             headers=_headers(quota_project)))


def sidecar_path(config_path) -> Path:
    return Path(str(config_path) + ".runtime.json")


def register_in_state_store(config_path, session_name: str, runtime: dict) -> None:
    from colab_cli.state import SessionState, StateStore  # lazy

    variant, accel, shape = parse_gpu_spec(runtime.get("spec", "CPU"))
    StateStore(str(Path(config_path))).add(SessionState(
        name=session_name, token=runtime["token"], url=runtime["url"],
        endpoint=runtime["endpoint"], variant=variant.replace("VARIANT_", ""),
        accelerator=accel, machine_shape=shape.replace("SHAPE_", "")))
    sidecar_path(config_path).write_text(json.dumps({
        "runtime_name": runtime["runtime_name"],
        "quota_project": runtime["quota_project"]}))


def enable_api(sess, quota_project: str) -> dict:
    url = (f"https://serviceusage.googleapis.com/v1/projects/{quota_project}"
           f"/services/{SERVICE_NAME}:enable")
    return _json(sess.post(url, json={}, headers=_headers(quota_project)))


def _session():
    from colab_cli.auth import get_credentials  # lazy
    return get_credentials()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def q(sp):
        sp.add_argument("--quota-project", default=default_quota_project())

    sp = sub.add_parser("provision")
    sp.add_argument("--name", required=True)
    sp.add_argument("--config", required=True)
    sp.add_argument("--gpu-order", default="G4,A100-HM")
    q(sp)
    q(sub.add_parser("list"))
    sp = sub.add_parser("stop")
    sp.add_argument("--config")
    sp.add_argument("--runtime-name")
    q(sp)
    q(sub.add_parser("enable-api"))
    return p


def main(argv=None, sess=None) -> int:
    args = build_parser().parse_args(argv)
    sess = sess or _session()
    if args.cmd == "provision":
        order = tuple(s.strip() for s in args.gpu_order.split(",") if s.strip())
        rt = provision_with_fallback(sess, args.quota_project, order)
        register_in_state_store(args.config, args.name, rt)
        print(json.dumps({k: v for k, v in rt.items() if k != "token"}))
    elif args.cmd == "list":
        print(json.dumps(list_runtimes(sess, args.quota_project), indent=2))
    elif args.cmd == "stop":
        name, qp = args.runtime_name, args.quota_project
        if not name:
            if not args.config:
                print("stop needs --config or --runtime-name", file=sys.stderr)
                return 2
            side = json.loads(sidecar_path(args.config).read_text())
            name, qp = side["runtime_name"], side.get("quota_project", qp)
        delete_runtime(sess, qp, name)
        print(f"deleted {name}")
    elif args.cmd == "enable-api":
        enable_api(sess, args.quota_project)
        print("enabled")
    return 0


if __name__ == "__main__":
    sys.exit(main())
