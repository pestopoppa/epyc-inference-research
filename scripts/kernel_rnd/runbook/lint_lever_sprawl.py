"""Reject kernel environment variables absent from the lever registry."""
import argparse
import json
import re
import sys
from pathlib import Path

ENV = re.compile(r'\bgetenv\s*\(\s*"((?:GGML|LLAMA)_[A-Za-z0-9_]+)"\s*\)')
NAME = re.compile(r'\b(?:GGML|LLAMA)_[A-Za-z0-9_]+\b')

STRING = r'"((?:[^"\\\n]|\\.)*)"'
STRING_RE = re.compile(STRING)
COMMENT = re.compile(r'("(?:[^"\\\n]|\\.)*")|//[^\n]*|/\*.*?\*/', re.DOTALL)
ENTRY = re.compile(r"\bGGML_LEVER\s*\(\s*" + r"\s*,\s*".join(
    [r"(\w+)", STRING, STRING, r"([01])", STRING, STRING, STRING, STRING]) + r"\s*\)")

# The registry's own controls; they are not levers and have no registry entry.
META_ENVS = frozenset({"GGML_LEVER_OVERRIDE", "GGML_LEVER_WITNESS"})


def registry_entries(text):
    """Parse 8-argument GGML_LEVER entries; reject any entry that does not parse."""
    # Drop comments while keeping string literals (which may contain "//" or ")").
    code = COMMENT.sub(lambda m: m[1] or "", text)
    entries = [m.groups() for m in ENTRY.finditer(code)]
    expected = len(re.findall(r"\bGGML_LEVER\s*\(", STRING_RE.sub('""', code)))
    if len(entries) != expected:
        raise ValueError(f"parsed {len(entries)} of {expected} GGML_LEVER entries")
    return entries


def registered_envs(registry, allowlist=None):
    # Only the LEGACY_ENV argument (the third) confers registration.
    entries = registry_entries(Path(registry).read_text())
    names = {entry[2] for entry in entries if entry[2]}
    if allowlist:
        names.update(NAME.findall(Path(allowlist).read_text()))
    return names


def lint_diff(diff, registered):
    registered = set(registered) | META_ENVS
    violations = []
    path = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[4:].removeprefix("b/")
        elif line.startswith("+") and not line.startswith("+++") and path and not path.endswith("ggml-lever-registry.def"):
            violations.extend((path, name) for name in ENV.findall(line[1:]) if name not in registered)
    return violations


def lint_sources(roots, registered):
    registered = set(registered) | META_ENVS
    violations = []
    for root in roots:
        for path in Path(root).rglob("*"):
            if path.is_file() and path.name != "ggml-lever-registry.def":
                try:
                    content = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                violations.extend((str(path), name) for name in ENV.findall(content) if name not in registered)
    return violations


WHOLE_ENV = re.compile(r'\bgetenv\s*\(\s*"((?:GGML_HIP_|GGML_CPU_|LLAMA_)[A-Z0-9_]+)"\s*\)')


def lint_whole_tree(repo_root, registered, baseline_json=None):
    """Baseline JSON is a reviewed list, {"exemptions": [names]}, or {"exemptions": {name: meta}}."""
    allowed = set(registered) | META_ENVS
    if baseline_json:
        baseline = json.loads(Path(baseline_json).read_text())
        if isinstance(baseline, dict):
            baseline = baseline.get("exemptions")
        names = list(baseline.keys()) if isinstance(baseline, dict) else baseline
        if not isinstance(names, list) or any(
                not isinstance(name, str) or not NAME.fullmatch(name) for name in names):
            raise ValueError("baseline must contain an exemptions list or mapping of environment names")
        allowed.update(names)
    violations, warnings = [], []
    for directory in ("ggml", "src", "common", "tools"):
        for path in (Path(repo_root) / directory).rglob("*"):
            if not path.is_file() or path.name == "ggml-lever-registry.def":
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            code = COMMENT.sub(lambda m: m[1] or "", content)
            violations.extend((str(path), name) for name in WHOLE_ENV.findall(code)
                              if name not in allowed)
            if re.search(r'\b\w*getenv\w*\s*\(\s*(?!")\w', code):
                warnings.append(f"{path}: advisory: custom or nonliteral getenv wrapper; review manually")
    return violations, warnings


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default="ggml/src/ggml-lever-registry.def")
    parser.add_argument("--allowlist")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diff", help="unified diff file; default stdin")
    mode.add_argument("--src-root", nargs="+")
    mode.add_argument("--whole-tree", type=Path)
    parser.add_argument("--baseline-json", type=Path)
    args = parser.parse_args(argv)
    try:
        registry = args.registry
        if args.whole_tree and registry == "ggml/src/ggml-lever-registry.def":
            registry = args.whole_tree / registry
        registered = registered_envs(registry, args.allowlist)
        if args.whole_tree:
            # Whole-tree exemptions must come from the reviewed JSON baseline.
            registered = registered_envs(registry)
            violations, warnings = lint_whole_tree(args.whole_tree, registered, args.baseline_json)
            for warning in warnings:
                print(warning, file=sys.stderr)
        else:
            violations = (lint_sources(args.src_root, registered) if args.src_root else
                          lint_diff(Path(args.diff).read_text() if args.diff else sys.stdin.read(), registered))
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    for path, name in violations:
        print(f"{path}: unregistered {name}")
    return 2 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
