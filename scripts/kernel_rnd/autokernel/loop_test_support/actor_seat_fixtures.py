"""Shared actor seat fixtures."""

from __future__ import annotations

import re
from pathlib import Path

GLOBAL = {"permission": {"bash": {"mount*": "deny", "sudo mount*": "deny",
                                  "systemctl*": "deny", "dd of=/dev/*": "deny"}}}


DEFAULTS = {"*": "allow", "doom_loop": "ask",
            "external_directory": {"*": "ask", "/tmp/opencode/*": "allow"},
            "question": "deny", "read": {"*": "allow", "*.env": "ask"}}


BUILD_AGENT = {"question": "allow"}


def _wildcard(text: str, pattern: str) -> bool:
    regex = re.sub(r"[.+^${}()|\[\]\\]", lambda m: "\\" + m.group(0), pattern)
    regex = regex.replace("*", ".*").replace("?", ".")
    if regex.endswith(" .*"):
        regex = regex[:-3] + "( .*)?"
    return re.fullmatch(regex, text, re.S) is not None


def _rules(config: dict) -> list[tuple[str, str, str]]:
    out = []
    for permission, value in config.items():
        for pattern, action in ({"*": value} if isinstance(value, str) else value).items():
            out.append((permission, pattern, action))
    return out


def _merge_deep(a: dict, b: dict) -> dict:
    out = dict(a)
    for key, value in b.items():
        out[key] = (_merge_deep(a[key], value)
                    if isinstance(a.get(key), dict) and isinstance(value, dict) else value)
    return out


class _Opencode:
    """The ruleset one plain-seat call runs under: defaults, then the global config
    deep-merged with OPENCODE_CONFIG, then (for a bounded agent) the agent's own rules."""

    def __init__(self, seat_config: dict | None, agent: dict | None = None):
        merged = _merge_deep(GLOBAL, seat_config or {})
        self.rules = (_rules(DEFAULTS) + _rules(BUILD_AGENT)
                      + _rules(merged.get("permission", {})) + _rules(agent or {}))

    def action(self, permission: str, pattern: str) -> str:
        hit = [r for r in self.rules if _wildcard(permission, r[0]) and _wildcard(pattern, r[1])]
        return hit[-1][2] if hit else "ask"

    def bash(self, *commands: str) -> str:
        """One tool call parses into commands; any denied command denies the call."""
        actions = [self.action("bash", c) for c in commands]
        return "deny" if "deny" in actions else ("ask" if "ask" in actions else "allow")

    def disabled(self, tool: str) -> bool:
        permission = "edit" if tool in ("edit", "write", "apply_patch") else tool
        hit = [r for r in self.rules if _wildcard(permission, r[0])]
        return bool(hit) and hit[-1][1] == "*" and hit[-1][2] == "deny"


def _anchor(tmp: Path) -> tuple[Path, Path]:
    """A fake anchor kernel tree: git root with source dirs and two build dirs."""
    root = tmp / "llama.cpp-experimental-x"
    for sub in (".git", "ggml/src", "src", "gguf-py", "build-cpu/bin", "build-cpu-prof/bin"):
        (root / sub).mkdir(parents=True)
    (root / "AGENTS.md").write_text("upstream policy\n")
    (root / "build-xcframework.sh").write_text("#!/bin/sh\n")   # a FILE named build*
    return root, root / "build-cpu"
