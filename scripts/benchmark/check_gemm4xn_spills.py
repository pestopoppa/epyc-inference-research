#!/usr/bin/env python3
"""Summarize static stack references in matching objdump symbols."""

import argparse
import json
import re
import subprocess
from pathlib import Path

DEFAULT_BINARY = "/mnt/raid0/llm/worktrees-cow/worktrees/s2-postv11-cpu-20261203/build-cpu/bin/libggml-cpu.so"
DEFAULT_PATTERN = r"gemm4x|mul_mat_q8_0|mul_mat_iq4_xs|mul_mat_iq3_s|ggml_gem[mv]_q[58]_0_4x8"
SYMBOL = re.compile(r"^\s*([0-9a-fA-F]+) <(.+)>:$")
INSTRUCTION = re.compile(r"^\s*([0-9a-fA-F]+):\s+([a-zA-Z][\w.]*)\s*(.*?)\s*$")
STACK = re.compile(r"\([^)]*%(?:rsp|rbp)(?:[,)]|\s)")
REGISTER = re.compile(r"%(zmm|ymm)([0-9]+)\b")
FRAME = re.compile(r"^\$(0x[0-9a-fA-F]+|[0-9]+),\s*%rsp\b")
TARGET = re.compile(r"^\s*([0-9a-fA-F]+)\b")


def parse_disassembly(disassembly, pattern=DEFAULT_PATTERN):
    """Count static instructions and stack references in backward branch ranges."""
    matcher = re.compile(pattern)
    results = []
    name = None
    instructions = []

    def finish():
        if name is None:
            return
        loops = []
        for address, mnemonic, operands in instructions:
            if mnemonic.startswith("j"):
                target = TARGET.match(operands)
                if target and int(target.group(1), 16) < address:
                    loops.append((int(target.group(1), 16), address))
        refs = {"vector": 0, "scalar": 0}
        inner = {"vector": 0, "scalar": 0}
        registers = {"zmm": set(), "ymm": set()}
        frame = 0
        for address, mnemonic, operands in instructions:
            if mnemonic in ("sub", "subq"):
                match = FRAME.match(operands)
                if match:
                    frame = max(frame, int(match.group(1), 0))
            for kind, number in REGISTER.findall(operands):
                if int(number) <= 31:
                    registers[kind].add(int(number))
            kind = None
            if mnemonic.startswith(("vmov", "vpdp", "vfmadd")):
                kind = "vector"
            elif mnemonic.startswith("mov"):
                kind = "scalar"
            if kind:
                count = len(STACK.findall(operands))
                refs[kind] += count
                if any(start <= address <= end for start, end in loops):
                    inner[kind] += count
        results.append({"symbol": name, "stack_frame_bytes": frame,
                        "total_stack_refs": refs, "inner_loop_stack_refs": inner,
                        "zmm_regs_used": len(registers["zmm"]),
                        "ymm_regs_used": len(registers["ymm"]),
                        "instruction_count": len(instructions)})

    for line in disassembly.splitlines():
        symbol = SYMBOL.match(line)
        if symbol:
            finish()
            name = symbol.group(2) if matcher.search(symbol.group(2)) else None
            instructions = []
        elif name is not None:
            instruction = INSTRUCTION.match(line)
            if instruction:
                instructions.append((int(instruction.group(1), 16),
                                     instruction.group(2), instruction.group(3)))
    finish()
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default=DEFAULT_BINARY)
    parser.add_argument("--pattern", default=DEFAULT_PATTERN)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--max-inner-spills", type=int, default=None,
                        help="fail if a symbol exceeds this vector stack-reference count")
    args = parser.parse_args(argv)
    if args.max_inner_spills is not None and args.max_inner_spills < 0:
        parser.error("--max-inner-spills must be nonnegative")
    try:
        re.compile(args.pattern)
        output = subprocess.run(["objdump", "-d", "-C", "--no-show-raw-insn", args.binary],
                                check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError, re.error) as exc:
        parser.exit(2, f"error: {exc}\n")
    symbols = parse_disassembly(output, args.pattern)
    report = {"binary": args.binary, "pattern": args.pattern,
              "max_inner_spills": args.max_inner_spills, "symbol_count": len(symbols),
              "symbols": symbols}
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{'inner vec/scalar':>16} {'total vec/scalar':>16} {'frame':>8} {'z/y':>7} {'insns':>8} symbol")
    for item in symbols:
        inner = item["inner_loop_stack_refs"]
        total = item["total_stack_refs"]
        print(f"{inner['vector']:>7}/{inner['scalar']:<8} {total['vector']:>7}/{total['scalar']:<8} "
              f"{item['stack_frame_bytes']:>8} {item['zmm_regs_used']:>3}/{item['ymm_regs_used']:<3} "
              f"{item['instruction_count']:>8} {item['symbol']}")
    return int(args.max_inner_spills is not None and any(
        item["inner_loop_stack_refs"]["vector"] > args.max_inner_spills for item in symbols))


if __name__ == "__main__":
    raise SystemExit(main())
