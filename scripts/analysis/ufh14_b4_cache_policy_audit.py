#!/usr/bin/env python3
"""UFH14-B4 offline per-server --cache-ram / prefix-cache policy auditor."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

WATCH_PORTS = (8070, 8074, 8083, 8090, 8197, 8198)
MAX_TOTAL_CACHE_RAM_MIB = 256 * 1024
DS_HINTS = ("dsv4", "deepseek_v4", "deepseek-v4", "ds41")
HYBRID_HINTS = ("qwen4", "qwen3_8", "qwen38", "qwen3_6", "qwen36", "flash_next", "mtp")
POLICY_KEYS = ("cache_ram", "ctx_checkpoints", "cache_prompt")


def classify(model_role: str, port: int) -> str:
    m = (model_role or "").lower()
    if any(h in m for h in DS_HINTS):
        return "dsv4_compressed"
    if any(h in m for h in HYBRID_HINTS):
        return "hybrid_recurrent_or_swa"
    if port in (8197, 8198):
        return "dense_or_decision"
    return "dense_or_decision"


def _port(entry: dict):
    p = entry.get("port")
    if p is None and entry.get("url"):
        try:
            p = int(str(entry["url"]).rsplit(":", 1)[1].split("/")[0])
        except (ValueError, IndexError):
            p = None
    return p


def extract_servers(reg: dict) -> list[dict]:
    roles = reg.get("roles") or {}
    out = []
    for name, e in (reg.get("server_mode") or {}).items():
        if not isinstance(e, dict):
            continue
        port = _port(e)
        if port is None:
            continue
        role = roles.get(name) if isinstance(roles.get(name), dict) else {}
        serving = role.get("serving") if isinstance(role.get("serving"), dict) else {}
        pol = {}
        for k in POLICY_KEYS:
            pol[k] = e[k] if k in e else role.get(k, serving.get(k))
        alias_of = e.get("alias_of")
        is_alias = bool(alias_of)
        if not is_alias and e.get("shared_with") is None and "cache_ram" not in e and \
                "ctx_checkpoints" not in e:
            is_alias = False
        out.append({
            "name": name, "port": int(port), "is_alias": is_alias, "alias_of": alias_of,
            "model_role": e.get("model_role"),
            "arch": classify(str(e.get("model_role") or name), int(port)),
            "policy": pol, "slots": e.get("slots"),
            "patched": bool(e.get("dsv4_pr26756_patched") or role.get("dsv4_pr26756_patched")),
            "pin_slots": e.get("prefix_router_pin_slots"), "slot_fork": e.get("slot_fork"),
        })
    return out


def audit_servers(servers: list[dict]) -> dict:
    v = []

    def add(rule, s, msg):
        v.append({"rule": rule, "server": s["name"], "port": s["port"], "detail": msg})

    primaries = {}
    for s in servers:
        if not s["is_alias"]:
            primaries.setdefault(s["port"], s)
    total = 0
    for p in primaries.values():
        pol, ram, ck = p["policy"], p["policy"]["cache_ram"], p["policy"]["ctx_checkpoints"]
        if p["arch"] == "dsv4_compressed" and not p["patched"]:
            if (ram or 0) != 0 or (ck or 0) != 0 or pol["cache_prompt"] is not False:
                add("UNSAFE_DS41F_CROSS_SLOT_CACHE_CORRUPTION", p,
                    f"unpatched DS41F needs cache_ram=0, ctx_checkpoints=0, cache_prompt=False; got {pol}")
        if ram is not None:
            if not isinstance(ram, int) or isinstance(ram, bool) or ram < 0:
                add("CACHE_RAM_BOUNDED", p, f"cache_ram must be int >= 0, got {ram!r}")
            else:
                total += ram
        if p["arch"] == "hybrid_recurrent_or_swa" and isinstance(ram, int) and ram > 0 \
                and (ck is None or ck < 4):
            add("HYBRID_CTX_CHECKPOINTS_MIN_4", p, f"cache_ram={ram} but ctx_checkpoints={ck}")
        for k in ("pin_slots", "slot_fork"):
            if p[k] is True:
                add("NO_UNSAFE_SLOT_PINNING", p, f"{k} enabled")
    if total > MAX_TOTAL_CACHE_RAM_MIB:
        v.append({"rule": "CACHE_RAM_BOUNDED", "server": "*", "port": None,
                  "detail": f"total cache_ram {total} MiB > {MAX_TOTAL_CACHE_RAM_MIB}"})
    for s in servers:
        if s["is_alias"]:
            host = primaries.get(s["port"])
            if host:
                for k in POLICY_KEYS:
                    a = s["policy"][k]
                    if a is not None and a != host["policy"][k]:
                        add("ALIAS_CONSISTENCY", s, f"{k}={a!r} conflicts with host {host['name']} {host['policy'][k]!r}")
    return {"violations": v, "total_cache_ram_mib": total, "verdict": "FAIL" if v else "PASS"}


def audit_registry_cache_policy(reg: dict) -> dict:
    servers = extract_servers(reg)
    res = audit_servers(servers)
    have = {s["port"] for s in servers}
    res["servers"] = servers
    res["watch_ports_not_in_server_mode"] = [p for p in WATCH_PORTS if p not in have]
    return res


def to_md(r: dict) -> str:
    L = [f"# UFH14-B4 cache-policy audit ({r['source']})", "", f"Verdict: **{r['verdict']}**; total cache_ram MiB: {r['total_cache_ram_mib']}", "",
         "| server | port | alias | arch | cache_ram | ckpt | cache_prompt |", "|---|---|---|---|---|---|---|"]
    for s in r["servers"]:
        p = s["policy"]
        L.append(f"| {s['name']} | {s['port']} | {s['alias_of'] or '-'} | {s['arch']} | {p['cache_ram']} | {p['ctx_checkpoints']} | {p['cache_prompt']} |")
    L += ["", "Violations: " + (str(len(r["violations"])) if r["violations"] else "none")]
    L += [f"- {x['rule']} {x['server']}:{x['port']} {x['detail']}" for x in r["violations"]]
    L += ["", "Watch ports with no server_mode entry (not audited): " + ", ".join(map(str, r["watch_ports_not_in_server_mode"])) , "",
          "Note: server_mode carries no cache_prompt; the role-level value is used when present. DS41F is assumed unpatched unless dsv4_pr26756_patched is set."]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry-path")
    ap.add_argument("--git-repo")
    ap.add_argument("--git-rev")
    ap.add_argument("--output-json")
    ap.add_argument("--output-md")
    a = ap.parse_args()
    if a.registry_path:
        text, src = Path(a.registry_path).read_text(), a.registry_path
    else:
        text = subprocess.run(["git", "-C", a.git_repo, "show", f"{a.git_rev}:orchestration/model_registry.yaml"],
                              check=True, capture_output=True, text=True).stdout
        src = f"{Path(a.git_repo).name}@{a.git_rev}"
    r = audit_registry_cache_policy(yaml.safe_load(text))
    r["source"] = src
    r["date"] = "2026-12-19"
    if a.output_json:
        Path(a.output_json).write_text(json.dumps(r, indent=2, default=str) + "\n")
    if a.output_md:
        Path(a.output_md).write_text(to_md(r))
    print(r["verdict"], len(r["violations"]), "violations")
    return 0 if r["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
