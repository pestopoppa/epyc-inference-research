"""Shared fixtures extracted from test_integrity.py (no test-to-test imports)."""
from __future__ import annotations

import hashlib
import struct
import sys
import tempfile
import unittest
from pathlib import Path

# Import through the PACKAGE so `integrity.schemas` is the same module object the
# journal validates with (README, "Import convention").
_KERNEL_RND = str(Path(__file__).resolve().parents[2])
if _KERNEL_RND not in sys.path:
    sys.path.insert(0, _KERNEL_RND)

from autokernel import schemas as S  # noqa: E402
from autokernel.evaluator import api  # noqa: E402
from autokernel.evaluator import integrity as I  # noqa: E402
from autokernel.evaluator import devices as D  # noqa: E402

PASS = S.Check(S.PASS)
NOW = "2026-08-03T12:00:00+00:00"
V8_COMMIT = "67a433bf45a8a091d83b4ea0b32ff0735fd51800"


def sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def outcomes(gates) -> dict:
    return {g.gate_id: g.check.outcome for g in gates}


def reasons_of(gates, gate_id: str) -> str:
    for g in gates:
        if g.gate_id == gate_id:
            return " | ".join(g.check.reasons)
    raise AssertionError(f"no gate {gate_id!r} in {[g.gate_id for g in gates]}")


# ---------------------------------------------------------------------------
# A minimal ELF64 writer, so the reader can be exercised on controlled input.
# It is NOT the only check on the reader: TestElfReaderAgainstRealBinary reads a
# shared library this file did not write, precisely so a shared misunderstanding
# between writer and reader cannot pass.
# ---------------------------------------------------------------------------

_BIND = {"LOCAL": 0, "GLOBAL": 1, "WEAK": 2, "GNU_UNIQUE": 10}
_TYPE = {"NOTYPE": 0, "OBJECT": 1, "FUNC": 2, "SECTION": 3, "FILE": 4, "TLS": 6,
         "GNU_IFUNC": 10}
_VIS = {"DEFAULT": 0, "INTERNAL": 1, "HIDDEN": 2, "PROTECTED": 3}


def build_elf64(symbols, *, table=".dynsym") -> bytes:
    """Build a valid little-endian ELF64 with one symbol table.

    `symbols` is a sequence of `(name, bind, type, visibility, defined)`.
    """
    str_table = ".dynstr" if table == ".dynsym" else ".strtab"
    sym_type = 11 if table == ".dynsym" else 2

    strtab = bytearray(b"\x00")
    offsets = {}
    for name, *_rest in symbols:
        offsets[name] = len(strtab)
        strtab += name.encode("utf-8") + b"\x00"

    syms = bytearray(struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0))  # index 0 is null
    for name, bind, styp, vis, defined in symbols:
        info = (_BIND[bind] << 4) | _TYPE[styp]
        shndx = 1 if defined else 0
        syms += struct.pack("<IBBHQQ", offsets[name], info, _VIS[vis], shndx, 0x1000, 8)

    shstr = bytearray(b"\x00")
    sh_off = {}
    for name in (str_table, table, ".shstrtab"):
        sh_off[name] = len(shstr)
        shstr += name.encode("ascii") + b"\x00"

    ehdr_size = 64
    o_strtab = ehdr_size
    o_syms = o_strtab + len(strtab)
    o_shstr = o_syms + len(syms)
    o_shdrs = o_shstr + len(shstr)

    # e_ident is exactly 16 bytes: magic(4) class data version osabi abiversion pad(7)
    ident = b"\x7fELF" + bytes([2, 1, 1, 0, 0]) + b"\x00" * 7
    assert len(ident) == 16
    ehdr = ident + struct.pack(
        "<HHIQQQIHHHHHH",
        3,        # e_type ET_DYN
        62,       # e_machine x86-64
        1,        # e_version
        0,        # e_entry
        0,        # e_phoff
        o_shdrs,  # e_shoff
        0,        # e_flags
        64,       # e_ehsize
        0, 0,     # e_phentsize, e_phnum
        64, 4,    # e_shentsize, e_shnum
        3,        # e_shstrndx
    )

    def shdr(name_off, sh_type, offset, size, link=0, info=0, entsize=0):
        return struct.pack("<IIQQQQIIQQ", name_off, sh_type, 0, 0, offset, size,
                           link, info, 1, entsize)

    shdrs = b"".join([
        shdr(0, 0, 0, 0),
        shdr(sh_off[str_table], 3, o_strtab, len(strtab)),
        shdr(sh_off[table], sym_type, o_syms, len(syms), link=1, info=1, entsize=24),
        shdr(sh_off[".shstrtab"], 3, o_shstr, len(shstr)),
    ])
    return bytes(ehdr) + bytes(strtab) + bytes(syms) + bytes(shstr) + shdrs


def write_elf(directory: Path, name: str, symbols, **kw) -> Path:
    path = directory / name
    path.write_bytes(build_elf64(symbols, **kw))
    return path


def fn(name: str, *, defined=True, bind="GLOBAL", vis="DEFAULT"):
    return (name, bind, "FUNC", vis, defined)


# Anchor ABI used throughout: two template specializations, a C entry point and a
# C++ member. The candidate variants below each break exactly one thing.
ANCHOR_SYMS = [
    fn("_ZN4ggml6detail15kernel_dispatchILi4EEEvPKfPfi"),
    fn("_ZN4ggml6detail15kernel_dispatchILi8EEEvPKfPfi"),
    fn("_ZN4ggml6TensorD1Ev"),
    fn("ggml_mul_mat"),
    fn("ggml_backend_hip_supports_op"),
    fn("_ZN4ggml3addEPKfS1_Pfi"),
]


def elf_table(tmp: Path, name: str, symbols, label: str) -> I.ElfSymbolTable:
    return I.extract_elf_symbols(write_elf(tmp, name, symbols), label=label)


def deltas(added=(), removed=(), arity_changed=()) -> I.DeclaredSymbolDeltas:
    return I.DeclaredSymbolDeltas(added=frozenset(added), removed=frozenset(removed),
                                  arity_changed=frozenset(arity_changed))


# ---------------------------------------------------------------------------
# ELF reader
# ---------------------------------------------------------------------------

__all__ = ['ANCHOR_SYMS', 'D', 'I', 'NOW', 'PASS', 'Path', 'S', 'V8_COMMIT', '_BIND', '_KERNEL_RND', '_TYPE', '_VIS', 'api', 'build_elf64', 'deltas', 'elf_table', 'fn', 'hashlib', 'outcomes', 'reasons_of', 'sha', 'struct', 'sys', 'tempfile', 'unittest', 'write_elf']
