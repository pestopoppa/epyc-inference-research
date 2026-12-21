#!/usr/bin/env python3
"""Static HIP wave64 (CDNA2 / gfx90a) ballot & shuffle lint.

Encodes davetha/llama.cpp-mi210 03-turboquant-wave64-fixes (intake e17) as a lint rule:
on a 64-lane wavefront a ballot is 64 bits, and a shuffle without an explicit width
addresses all 64 lanes. Neither crashes; both silently corrupt results.

Rules (each hit is a violation unless noted):
  W64-BALLOT-NARROW   ballot/activemask result initialised, assigned, cast or returned
                      into a 32-bit-or-narrower integer type (upper 32 lanes dropped).
  W64-BALLOT-ALIAS    a macro aliasing __ballot/__ballot_sync/__activemask that narrows.
  W64-BALLOT-MASK     __ballot_sync / __activemask-style call with a 32-bit literal mask
                      (0xffffffff) -> only lanes 0..31 participate on wave64.
  W64-SHFL-WIDTH      __shfl/__shfl_up/__shfl_down/__shfl_xor with < 3 args, or
                      __shfl*_sync with < 4 args (implicit width = warpSize = 64).
  W64-SHFL-IMPLICIT64 (advisory) native HIP __shfl*/__shfl_xor (no _sync) with implicit width, which
                      the HIP contract defines as the full 64-lane wavefront; xor offsets < 32 are
                      provably width-invariant and are not reported. --strict promotes advisories.
  W64-SHFL-ALIAS      vendors/hip.h __shfl*_sync alias not in 4-arg (explicit width) form.
  W64-POPC-FFS        __popc/__ffs (32-bit) applied to a ballot call or ballot variable;
                      use __popcll/__ffsll (or narrow explicitly via >> 32 / cast first).
  W64-ALLLANES-32     ballot variable compared against 0xffffffff (assumes 32 lanes).
  W64-LANE-SHIFT      32-bit literal shifted by an unbounded lane index (lane >= 32 is UB).
Unresolvable ballot destinations are reported as advisories (do not fail the gate).

Exit: 0 = no violations, 1 = violations, 2 = usage error.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

EXTS = {".cu", ".cuh", ".h", ".hpp", ".cpp", ".hip"}
NARROW = r"(?:unsigned\s+int|unsigned\s+short|unsigned\s+char|unsigned|signed\s+int|int|short|char|u?int(?:8|16|32)_t|uint|bool)"
WIDE = r"(?:unsigned\s+long\s+long(?:\s+int)?|long\s+long(?:\s+int)?|unsigned\s+long|long|u?int64_t|uint64|lane_mask_t|auto)"
BALLOT = r"(?:__ballot_sync|__ballot|__activemask|__builtin_amdgcn_ballot_w32)"
BALLOT_CALL = re.compile(r"\b" + BALLOT + r"\s*\(")
COMMENT = re.compile(r'("(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\')|//[^\n]*|/\*.*?\*/', re.DOTALL)


def strip_comments(text: str) -> str:
    # Replace comments with spaces of equal shape so line numbers survive.
    def repl(m):
        if m.group(1):
            return m.group(1)
        return re.sub(r"[^\n]", " ", m.group(0))
    return COMMENT.sub(repl, text)


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def split_args(text: str, open_paren: int):
    """Return (args, close_index) for the call whose '(' is at open_paren."""
    depth, start, args, i = 0, open_paren + 1, [], open_paren
    while i < len(text):
        c = text[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                tail = text[start:i].strip()
                if tail or args:
                    args.append(tail)
                return args, i
        elif c == "," and depth == 1:
            args.append(text[start:i].strip())
            start = i + 1
        i += 1
    return None, None


def decl_type(code: str, name: str, before: int):
    """Find the declared type of identifier `name` (nearest declaration before `before`, else anywhere)."""
    pat = re.compile(r"\b(" + WIDE + r"|" + NARROW + r")\s*(?:const\s+)?(?:\(\s*[&*]\s*|[&*]\s*)?\b" + re.escape(name)
                     + r"\s*\)?\s*(?:\[|=|;|,|\))")
    hits = [m for m in pat.finditer(code)]
    prior = [m for m in hits if m.start() < before]
    m = (prior or hits or [None])[-1]
    return None if m is None else re.sub(r"\s+", " ", m.group(1))


def enclosing_return_type(code: str, pos: int):
    sig = None
    for m in re.finditer(r"\b(?:__device__|__host__|__global__)\b([^;{}()]*?)\b(\w+)\s*\(", code[:pos]):
        sig = m
    if sig is None:
        return None
    quals = re.sub(r"\b(?:static|inline|__forceinline__|__device__|__host__|constexpr|__noinline__)\b", " ", sig.group(1))
    return re.sub(r"\s+", " ", quals).strip() or None


def is_narrow(t: str | None) -> bool:
    return bool(t) and re.fullmatch(NARROW, t.strip()) is not None and re.fullmatch(WIDE, t.strip()) is None


def lint_file(path: Path, rel: str):
    raw = path.read_text(errors="replace")
    code = strip_comments(raw)
    v, adv = [], []

    def add(rule, pos, msg, advisory=False):
        (adv if advisory else v).append({"rule": rule, "file": rel, "line": line_of(code, pos), "msg": msg})

    ballot_vars = set()
    for m in BALLOT_CALL.finditer(code):
        s = m.start()
        # Skip macro definitions here (handled by W64-BALLOT-ALIAS).
        line_start = code.rfind("\n", 0, s) + 1
        if re.match(r"\s*#\s*define\b", code[line_start:s + 1]):
            continue
        args, _ = split_args(code, m.end() - 1)
        if m.group(0).startswith("__ballot_sync") and args and re.fullmatch(r"0x[fF]{8}[uU]?", args[0]):
            add("W64-BALLOT-MASK", s, "__ballot_sync with 32-bit literal mask on wave64")
        if "ballot_w32" in m.group(0):
            add("W64-BALLOT-NARROW", s, "wave32 ballot builtin used in wave64 code")
            continue
        prefix = code[max(0, s - 200):s]
        # explicit cast directly around the call
        cast = re.search(r"(?:static_cast\s*<\s*(" + NARROW + r"|" + WIDE + r")\s*>\s*\(|\(\s*(" + NARROW + r"|" + WIDE + r")\s*\)\s*)$", prefix)
        if cast:
            t = cast.group(1) or cast.group(2)
            if is_narrow(t):
                add("W64-BALLOT-NARROW", s, f"ballot explicitly cast to narrow type '{t}'")
            continue
        if re.search(r"\b(?:__popc|__ffs)\s*\(\s*$", prefix):
            add("W64-POPC-FFS", s, "32-bit __popc/__ffs applied directly to 64-bit ballot")
            continue
        # declaration / assignment / return
        d = re.search(r"\b(" + NARROW + r"|" + WIDE + r")\s+(?:const\s+)?(\w+)\s*=\s*$", prefix)
        if d:
            t = re.sub(r"\s+", " ", d.group(1))
            ballot_vars.add(d.group(2))
            if is_narrow(t):
                add("W64-BALLOT-NARROW", s, f"ballot stored in narrow '{t} {d.group(2)}'")
            continue
        r = re.search(r"\breturn\s+$", prefix)
        if r:
            t = enclosing_return_type(code, s)
            if t is None:
                add("W64-BALLOT-NARROW", s, "cannot resolve enclosing return type", advisory=True)
            elif is_narrow(t):
                add("W64-BALLOT-NARROW", s, f"ballot returned as narrow '{t}'")
            continue
        a = re.search(r"([A-Za-z_][\w\.\->]*)(?:\s*\[[^\]]*\])*\s*(?:\||\^|&)?=\s*$", prefix)
        if a:
            base = re.split(r"\.|->", a.group(1))[-1]
            ballot_vars.add(base)
            t = decl_type(code, base, s)
            if t is None:
                add("W64-BALLOT-NARROW", s, f"cannot resolve type of '{a.group(1)}'", advisory=True)
            elif is_narrow(t):
                add("W64-BALLOT-NARROW", s, f"ballot assigned to narrow '{t} {base}'")
            continue
        # used inline in an expression (e.g. `if (__ballot(x) != 0)`): 64-bit temp, fine.

    for name in ballot_vars:
        for m in re.finditer(r"\b(__popc|__ffs)\s*\(\s*" + re.escape(name) + r"\s*\)", code):
            add("W64-POPC-FFS", m.start(), f"{m.group(1)} on 64-bit ballot var '{name}' (use {m.group(1)}ll)")
        for m in re.finditer(r"\b" + re.escape(name) + r"\s*[!=]=\s*0x[fF]{8}[uU]?\b(?![fF])", code):
            add("W64-ALLLANES-32", m.start(), f"ballot var '{name}' compared to 32-lane all-ones mask")

    # Alias macros that narrow ballots.
    for m in re.finditer(r"^[ \t]*#[ \t]*define[ \t]+(" + BALLOT + r")\b([^\n]*)", code, re.M):
        if re.search(r"\b(?:" + NARROW + r")\b", m.group(2)) and not re.search(r"\b(?:" + WIDE + r")\b", m.group(2)):
            add("W64-BALLOT-ALIAS", m.start(), f"alias {m.group(1)} narrows ballot: {m.group(2).strip()}")

    # Shuffle width.
    is_hip_vendor = rel.replace("\\", "/").endswith("vendors/hip.h")
    for m in re.finditer(r"\b(__shfl(?:_up|_down|_xor)?)(_sync)?\s*\(", code):
        line_start = code.rfind("\n", 0, m.start()) + 1
        if re.match(r"\s*#\s*define\b", code[line_start:m.start() + 1]):
            if m.group(2) and is_hip_vendor:
                args, _ = split_args(code, m.end() - 1)
                if args is None or len(args) != 4:
                    add("W64-SHFL-ALIAS", m.start(), f"{m.group(0).strip('( ')} alias lacks explicit width parameter")
            continue
        args, _ = split_args(code, m.end() - 1)
        need = 4 if m.group(2) else 3
        if args is None or len(args) >= need:
            continue
        name = f"{m.group(1)}{m.group(2) or ''}"
        if m.group(2):
            # CUDA-semantics *_sync call written for a 32-lane warp: implicit width silently becomes 64.
            add("W64-SHFL-WIDTH", m.start(), f"{name} with {len(args)} args: implicit width=warpSize(64)")
            continue
        off = args[1] if len(args) > 1 else ""
        lit = re.fullmatch(r"(\d+)[uU]?", off)
        if m.group(1) == "__shfl_xor" and lit and int(lit.group(1)) < 32:
            continue  # xor offset < 32 never leaves a 32-lane segment: width 32 == width 64, provably safe
        # Native HIP intrinsic: full-wavefront (64-lane) default is the HIP contract. Flag for review only.
        add("W64-SHFL-IMPLICIT64", m.start(), f"native {name}(.., {off}) uses full 64-lane wavefront; confirm intended",
            advisory=True)

    # 32-bit literal shifted by an unbounded lane index.
    for m in re.finditer(r"\b1[uU]?\s*<<\s*\(?\s*(lane|lane_id|laneid|__lane_id\(\)|threadIdx\.x)\s*\)?(?!\s*[%&])", code):
        add("W64-LANE-SHIFT", m.start(), f"32-bit '1 << {m.group(1)}' is UB for lanes 32..63 (use 1ull)")

    return v, adv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, help="write machine-readable report")
    ap.add_argument("--strict", action="store_true", help="treat advisories as violations")
    a = ap.parse_args(argv)
    files = []
    for root in a.roots:
        if not root.exists():
            print(f"error: {root} does not exist", file=sys.stderr)
            return 2
        files += [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in EXTS)
    violations, advisories = [], []
    for f in files:
        vv, aa = lint_file(f, str(f))
        violations += vv
        advisories += aa
    for x in violations:
        print(f"{x['file']}:{x['line']}: {x['rule']}: {x['msg']}")
    for x in advisories:
        print(f"{x['file']}:{x['line']}: advisory {x['rule']}: {x['msg']}")
    report = {"schema": "epyc.hip.wave64_ballot_lint.v1", "files_scanned": len(files),
              "violations": violations, "advisories": advisories}
    if a.json:
        a.json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"check_hip_wave64_ballot: files={len(files)} violations={len(violations)} advisories={len(advisories)}")
    return 1 if violations or (a.strict and advisories) else 0


if __name__ == "__main__":
    sys.exit(main())
