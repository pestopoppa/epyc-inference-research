"""Structural checks for evaluator modules and their consumers."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .. import schemas
from . import devices


def _parse_source(source: Optional[str], *, default_path: Optional[Path] = None,
                  subject: str = "module") -> ast.Module | schemas.Check:
    if source is None and default_path is not None:
        try:
            source = default_path.read_text(encoding="utf-8")
        except OSError as exc:
            return schemas.Check(schemas.COULD_NOT_CHECK,
                                 (f"could not read {default_path}: {exc}",))
    try:
        return ast.parse(source)
    except SyntaxError as exc:
        return schemas.Check(schemas.COULD_NOT_CHECK, (f"could not parse {subject}: {exc}",))


# =============================================================================
# Self-audit — "no write path outside its own output root", proved not promised
# =============================================================================

#: Bare-name calls that can create or destroy state, or execute code.
_FORBIDDEN_CALL_NAMES = frozenset({"open", "exec", "eval", "compile", "__import__", "input"})

#: Attribute calls that write, delete, move, execute, or signal. The check is
#: blunt on purpose — it does not try to prove the receiver's type, so this module
#: simply does not use these method names on anything.
_FORBIDDEN_CALL_ATTRS = frozenset({
    "write", "writelines", "write_text", "write_bytes", "truncate", "flush", "fsync",
    "mkdir", "makedirs", "remove", "unlink", "rmdir", "rmtree", "rename", "chmod",
    "chown", "utime", "symlink", "link", "touch", "move", "copy", "copyfile", "copytree",
    "system", "popen", "Popen", "spawnv", "fork", "kill", "killpg", "send_signal",
    "terminate", "check_call", "check_output", "communicate", "setxattr",
})

#: Modules whose mere import would give this file the ability to write or signal.
_FORBIDDEN_IMPORTS = frozenset({
    "os", "subprocess", "shutil", "signal", "socket", "ctypes", "multiprocessing",
    "tempfile", "sqlite3", "urllib", "http", "requests", "pty", "fcntl", "resource",
    "shlex", "asyncio",
})


def _defines_module(tree: ast.AST, module_id: str) -> bool:
    """True when parsed source binds ``MODULE_ID`` to the expected identity.

    Copied from `release/packager._defines_this_module`, for the same reason it
    exists there: a self-audit that does not prove it read its OWN module is a
    clean bill of health for whatever text it was handed.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "MODULE_ID" and \
                        isinstance(node.value, ast.Constant) and \
                        node.value.value == module_id:
                    return True
    return False


def _is_an_audited_module(tree: ast.AST) -> bool:
    """True when the parsed source has a module BODY — something to audit.

    `""`, whitespace, a comment, a lone docstring and `x = 1` all contain no
    forbidden construct, so a search for forbidden constructs certified every one
    of them. That is the guarantee obtained by DELETING the thing under
    inspection, and it is the one shape of this call that is always wrong.
    """
    return any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
               for node in getattr(tree, "body", ()))


#: A clean result over source the caller chose is not evidence about this module.
_NOT_A_MODULE = (
    "the audited source defines no function or class, so there was nothing to audit. A "
    "PASS here would be the guarantee obtained by deleting the thing it inspects")
_NOT_THIS_MODULE = (
    "the audited source does not define MODULE_ID = {module_id!r}, so the AST parsed is "
    "not this module's. Call with no argument to audit this module")


def audit_no_write_or_process_paths(source: Optional[str] = None, *,
                                    module_id: Optional[str] = None, default_path: Path,
                                    default_module_id: str) -> schemas.Check:
    """Prove from an AST that it cannot write or signal. No argument = THIS module.

    Design §5.4: the trusted runner *"has no authority to modify candidate source
    or production state."* Prose cannot enforce that, and neither can a code
    review that happens once. This parses the module and FAILs if it finds a
    write-capable call, a process call, or an import of a module that would grant
    either. `test_api.py` asserts the result is PASS, so the property becomes a
    regression barrier rather than an intention.

    TWO CALLS, and the difference is what the PASS means:

      * **No argument.** The self-audit. The text is read from `__file__` and then
        BOUND with `_defines_module` — the assumption "we read our own file"
        is checked rather than trusted. This is the call `test_conformance.py` and
        `evaluator/__init__.py` mean by "the evaluator proves it cannot write".
      * **A supplied `source`.** The shared ENGINE. Several modules reuse this
        rather than copy the denylists — one definition of "cannot write, cannot
        signal" for the package, which is why `controls.py` and `correctness.py`
        delegate here instead of re-typing the tables. A result over supplied text
        is a finding about THAT TEXT, and the caller is the one that binds it to a
        module by passing its expected ``module_id``. Supplied source without
        that binding can find a violation, but can never receive PASS.

    `audit_no_write_or_process_paths("")` used to return PASS in both readings.
    It no longer does: source with no function or class in it is COULD_NOT_CHECK,
    because a search for forbidden constructs over no constructs certifies
    nothing. A FAIL is still returned unbound — a forbidden construct is a finding
    about the text whoever wrote it.

    COULD_NOT_CHECK when the source cannot be read or parsed — an unreadable
    module is not an audited one.
    """
    own = source is None
    if own and module_id is not None:
        return schemas.Check(schemas.COULD_NOT_CHECK, (
            "module_id is only accepted with supplied source; the no-argument audit "
            "binds itself to api.MODULE_ID",))
    return _audit_bound_module(source, default_path=default_path,
                               module_id=default_module_id if own else module_id)


def audit_no_write_or_process_paths_for_module(
        source: Optional[str] = None, *, default_path: Path, module_id: str) -> schemas.Check:
    """Apply the evaluator's write and process policy to a named module."""
    return _audit_bound_module(source, default_path=default_path, module_id=module_id)


def _audit_bound_module(source: Optional[str], *, default_path: Path,
                        module_id: Optional[str]) -> schemas.Check:
    tree = _parse_source(source, default_path=default_path)
    if isinstance(tree, schemas.Check):
        return tree
    findings: list = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_IMPORTS:
                    findings.append(f"line {node.lineno}: imports {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _FORBIDDEN_IMPORTS:
                findings.append(f"line {node.lineno}: imports from {node.module!r}")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in _FORBIDDEN_CALL_NAMES:
                findings.append(f"line {node.lineno}: calls {func.id}()")
            elif isinstance(func, ast.Attribute) and func.attr in _FORBIDDEN_CALL_ATTRS:
                findings.append(f"line {node.lineno}: calls .{func.attr}()")

    if findings:
        # Returned UNBOUND and before the module-shape test: a forbidden construct
        # is a finding about the text, whoever wrote it and however small it is.
        return schemas.Check(schemas.FAIL, tuple(findings))
    if not _is_an_audited_module(tree):
        return schemas.Check(schemas.COULD_NOT_CHECK, (_NOT_A_MODULE,))
    if not isinstance(module_id, str) or not module_id.strip():
        return schemas.Check(schemas.COULD_NOT_CHECK, (
            "supplied source has no expected module_id binding; a clean AST alone cannot "
            "prove which module was audited",))
    if not _defines_module(tree, module_id):
        return schemas.Check(schemas.COULD_NOT_CHECK,
                             (_NOT_THIS_MODULE.format(module_id=module_id),))
    return schemas.Check(schemas.PASS)

# =============================================================================
# Self-audit — read-only, no writes, no processes
# =============================================================================

_SURFACE_FORBIDDEN_CALL_NAMES = _FORBIDDEN_CALL_NAMES - {"open"}

_SURFACE_FORBIDDEN_CALL_ATTRS = _FORBIDDEN_CALL_ATTRS | {"replace"}

_SURFACE_FORBIDDEN_IMPORTS = (_FORBIDDEN_IMPORTS - {"shlex"}) | {
    # Every one of these exposes its own writable `open`, so leaving them out let
    # `io.open(p, "w")` and `codecs.open(p, "w")` through the audit.
    "io", "codecs", "gzip", "bz2", "lzma", "zipfile", "tarfile", "mmap", "pickle",
    "shelve", "dbm", "builtins", "runpy",
}

_READ_ONLY_MODES = frozenset({"r", "rb", "rt", "br", "tr"})


def audit_surface_module_is_read_only(source: Optional[str] = None, *,
                                      default_path: Path) -> schemas.Check:
    """Prove from this module's own AST that it reads but never writes or signals.

    Unlike `api.audit_no_write_or_process_paths()`, `open()` is permitted here — this
    module's inputs are files — but only with a **literal read-only mode**. A
    non-literal mode is a FAIL, because a mode this audit cannot read is a mode it
    cannot clear.

    COULD_NOT_CHECK when the source cannot be read or parsed: an unreadable module is
    not an audited one.
    """
    tree = _parse_source(source, default_path=default_path)
    if isinstance(tree, schemas.Check):
        return tree

    findings: list = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _SURFACE_FORBIDDEN_IMPORTS:
                    findings.append(f"line {node.lineno}: imports {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in _SURFACE_FORBIDDEN_IMPORTS:
                findings.append(f"line {node.lineno}: imports from {node.module!r}")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id in _SURFACE_FORBIDDEN_CALL_NAMES:
                    findings.append(f"line {node.lineno}: calls {func.id}()")
                elif func.id == "open":
                    findings.extend(_audit_open_call(node, mode_index=1))
            elif isinstance(func, ast.Attribute):
                if func.attr in _SURFACE_FORBIDDEN_CALL_ATTRS:
                    findings.append(f"line {node.lineno}: calls .{func.attr}()")
                elif func.attr == "open":
                    # `Path(p).open("w")` is `open` in attribute form, and its mode is
                    # positional arg 0 — the receiver is the path. Auditing only the
                    # bare `open` Name, at arg index 1, left every `.open()` call
                    # unexamined, so a write-mode open through a Path object cleared
                    # an audit whose whole claim is that it does not.
                    findings.extend(_audit_open_call(node, mode_index=0))

    if findings:
        return schemas.Check(schemas.FAIL, tuple(findings))
    return schemas.Check(schemas.PASS)


def _audit_open_call(node: ast.Call, *, mode_index: int = 1) -> list:
    """`open()` is allowed only with a literal read-only mode.

    `mode_index` is 1 for the builtin `open(path, mode)` and 0 for the bound form
    `Path(path).open(mode)`, whose receiver carries the path.
    """
    mode_node: Optional[ast.AST] = None
    if len(node.args) > mode_index:
        mode_node = node.args[mode_index]
    for kw in node.keywords:
        if kw.arg == "mode":
            mode_node = kw.value
    if mode_node is None:
        return []  # open(path) defaults to text read
    if not isinstance(mode_node, ast.Constant) or not isinstance(mode_node.value, str):
        return [f"line {node.lineno}: open() with a non-literal mode cannot be audited"]
    if mode_node.value not in _READ_ONLY_MODES:
        return [f"line {node.lineno}: open() with write-capable mode {mode_node.value!r}"]
    return []

# =============================================================================
# Self-audit — this module READS files; it must never write one or run a process
# =============================================================================

#: An AST audit cannot tell `Path.replace` from `str.replace`, so a few entries
#: here are broader than the write path they exist to forbid — the same trade
#: `flush` and `communicate` already make. Broader is the correct direction: the
#: cost is that a maintainer must spell an innocent call differently, and the
#: alternative is a permitted `Path(p).replace(q)`, which overwrites a file.
_INTEGRITY_FORBIDDEN_CALL_ATTRS = _FORBIDDEN_CALL_ATTRS | {
    "replace", "symlink_to", "hardlink_to", "mknod", "lchmod",
}

_INTEGRITY_FORBIDDEN_IMPORTS = _FORBIDDEN_IMPORTS | {"io", "runpy"}


def audit_integrity_no_write_or_process_paths(
        source: Optional[str] = None, *, default_path: Path, module_id: str) -> schemas.Check:
    """Prove from this module's own AST that it reads but cannot write or signal.

    Unlike `api.audit_no_write_or_process_paths`, this module legitimately opens
    files — ELF binaries and source trees. So the audit is not "no opener": it is
    "no opener that could write". `.open(...)` is permitted only with a literal
    read mode; a bare `open()`, a computed mode, or any write/process call FAILs.

    COULD_NOT_CHECK when the source cannot be read or parsed — an unreadable
    module is not an audited one.
    """
    supplied = source is not None
    tree = _parse_source(source, default_path=default_path)
    if isinstance(tree, schemas.Check):
        return tree

    findings: list = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _INTEGRITY_FORBIDDEN_IMPORTS:
                    findings.append(f"line {node.lineno}: imports {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _INTEGRITY_FORBIDDEN_IMPORTS:
                findings.append(f"line {node.lineno}: imports from {node.module!r}")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in _FORBIDDEN_CALL_NAMES:
                findings.append(f"line {node.lineno}: calls {func.id}()")
            elif isinstance(func, ast.Attribute):
                if func.attr == "open":
                    mode = node.args[0] if node.args else None
                    literal = (mode.value if isinstance(mode, ast.Constant)
                               and isinstance(mode.value, str) else None)
                    if literal is None:
                        for kw in node.keywords:
                            if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                                literal = kw.value.value
                    if literal not in _READ_ONLY_MODES:
                        findings.append(
                            f"line {node.lineno}: .open() with mode {literal!r}; only a "
                            f"literal read mode from {sorted(_READ_ONLY_MODES)} is permitted")
                elif func.attr in _INTEGRITY_FORBIDDEN_CALL_ATTRS:
                    findings.append(f"line {node.lineno}: calls .{func.attr}()")

    if findings:
        # A forbidden construct is a finding ABOUT THE TEXT, so it is returned
        # before any identity question — FAIL never depends on whose module it is.
        return schemas.Check(schemas.FAIL, tuple(findings))
    if not _defines_module(tree, module_id):
        # A clean bill of health is a statement about THIS module. Without this
        # branch `audit_no_write_or_process_paths("")` returned PASS — the
        # guarantee obtained by deleting the thing it inspects. Bound here rather
        # than trusted, whether the source was supplied or read from `__file__`
        # (which a repointed `__file__` would otherwise let lie).
        return schemas.Check(schemas.COULD_NOT_CHECK, (
            "the audited source does not define this module's MODULE_ID "
            f"({module_id!r}), so a clean result says nothing about "
            f"{'the supplied source' if supplied else 'this module'}",))
    return schemas.Check(schemas.PASS)

# =============================================================================
# The audit — one vocabulary, proved from a consumer's own AST
# =============================================================================

#: Collection literals in a consumer's source whose STRINGS are paths, sonames or
#: shell globs are not device vocabularies. `libggml-cpu.so` contains the token
#: `cpu` on a word boundary, and `EXPECTED_SHARED_LIBRARIES` legitimately names it.
_NOT_A_DEVICE_NAME = ("/", ".so", ".a", ".sh", "*", ".py", ".json", ".md")

#: A bare LANE identifier is not a device name. `schemas.RESOURCE_LANES` is the
#: lane vocabulary — `qwentts_tts.SIBLING_STABLE_TARGETS` is keyed `cpu`/`gpu`/`stt`
#: and names four production paths, not four devices — and an audit that forbade a
#: consumer's own lane keys would be a guard banning the idiom it exists to protect
#: (`feedback_guard_must_not_forbid_its_own_idiom`).
#:
#: The exclusion is deliberately CASE-SENSITIVE: lane identifiers are lowercase by
#: definition, while ggml prints its host device as `CPU`. `"CPU"` in a collection
#: literal is therefore still caught, and that is the string a divergent local
#: vocabulary would actually contain.
_LANE_IDENTIFIERS = frozenset(schemas.RESOURCE_LANES)


def _is_device_name_literal(text: str) -> bool:
    if text in _LANE_IDENTIFIERS:
        return False
    if any(marker in text for marker in _NOT_A_DEVICE_NAME):
        return False
    return devices.names_look_like_a_device(text)


def _collection_elements(value: Any) -> list:
    """The string-constant elements of a collection literal, keys included."""
    if isinstance(value, ast.Dict):
        return list(value.keys) + list(value.values)
    if isinstance(value, (ast.Set, ast.Tuple, ast.List)):
        return list(value.elts)
    return []


def _vocabulary_sites(tree: ast.AST) -> list:
    """Every collection literal a consumer could USE as a device vocabulary.

    Two site kinds, and neither is "any collection literal anywhere":

      * the value of a **binding** (`X = (...)`, annotated or augmented), at module
        level OR inside a function. Module level alone is not enough — moving the
        table inside `check_device_evidence` evades a module-level rule completely,
        and a table one indent deeper is the same table.
      * a **membership comparator** (`if name in ("MI210", "CPU")`), which is the
        table written without ever being bound to a name.

    Everything else is deliberately out of scope, and that exclusion is what keeps
    the guard off its own consumers' idioms: both speech adapters build a FAIL
    reason tuple containing the sentence *"a CPU cell's log carries `use gpu = 1`"*.
    That string names the device the checker SAW, in prose, as an argument to
    `schemas.Check` — it is a finding, not a vocabulary, and an audit that forbade a
    checker from naming the device it rejected would be routed around rather than
    obeyed (`feedback_guard_must_not_forbid_its_own_idiom`).
    """
    sites = []
    for node in ast.walk(tree):
        values = []
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            if node.value is not None:
                values = [node.value]
        elif isinstance(node, ast.Compare):
            values = list(node.comparators)
        for value in values:
            for element in _collection_elements(value):
                sites.append((node, element))
    return sites


def _module_identity(tree: ast.AST, *, expected_backend: str,
                     required_functions: Sequence[str]) -> Optional[str]:
    """None when the AST is recognisably the expected consumer; else the reason."""
    backend = None
    defined: set = set()
    for node in getattr(tree, "body", ()):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if (isinstance(target, ast.Name) and target.id == "BACKEND"
                        and isinstance(node.value, ast.Constant)):
                    backend = node.value.value
    if backend != expected_backend:
        return (f"the supplied source declares BACKEND = {backend!r}, not "
                f"{expected_backend!r}, so the AST audited is not this consumer's")
    missing = [name for name in required_functions if name not in defined]
    if missing:
        return (f"the supplied source does not define {missing}, so it is not the "
                f"consumer whose delegation is being audited")
    return None


def _delegating_calls(tree: ast.AST, function_name: str) -> set:
    """Names of `<something>.<attr>` calls made inside `function_name`."""
    calls: set = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
                    calls.add(inner.func.attr)
    return calls


def audit_delegates_device_vocabulary(
        source: Optional[str], *, expected_backend: str,
        checker_name: str = "check_device_evidence",
        identity_functions: Sequence[str] = ()) -> schemas.Check:
    """Prove, from a consumer's own AST, that it has no device vocabulary of its own.

    Two rules, and they are complementary — either alone is passable by deleting the
    other's subject:

      1. the consumer's device checker CALLS one of this module's graders
         (`check_device_names` / `check_device_name` / `classify_device_name`); and
      2. no collection literal BOUND to a name — at module level or inside any
         function — and no membership comparator in the consumer's source contains a
         string this vocabulary would classify as a device name. Module scope alone
         was not enough: a table moved inside `check_device_evidence` is the same
         table, and rule 1 is satisfied by a checker that consults its local table
         first and delegates only on the fall-through.

    Rule 2 excludes paths, sonames and globs on purpose: `libggml-cpu.so` carries
    the token `cpu` on a word boundary and the adapters' `EXPECTED_SHARED_LIBRARIES`
    legitimately names it. A guard that forbade its own consumer's necessary idiom
    would be worked around rather than obeyed, which is the failure the package
    keeps re-learning (`feedback_guard_must_not_forbid_its_own_idiom`).

    Returns **COULD_NOT_CHECK on empty, unparsable or foreign source** — the audit
    is a statement about a named consumer, and a clean audit of text nobody bound to
    that consumer (the empty string satisfies every rule) is not evidence about it.
    A FAIL is returned unbound: a local vocabulary is a finding about the text
    whoever the text belongs to.
    """
    if source is None:
        return schemas.Check(schemas.COULD_NOT_CHECK, (
            "no source supplied; this module reads no file, so the caller passes the "
            "consumer's module text",))
    if not isinstance(source, str):
        raise devices.DeviceVocabularyError("source must be a string")
    if not isinstance(expected_backend, str) or not expected_backend.strip():
        raise devices.DeviceVocabularyError("expected_backend must be a non-empty string")
    tree = _parse_source(source, subject="source")
    if isinstance(tree, schemas.Check):
        return tree

    findings = []
    for node, element in _vocabulary_sites(tree):
        if isinstance(element, ast.Constant) and isinstance(element.value, str):
            if _is_device_name_literal(element.value):
                findings.append(
                    f"line {node.lineno}: a collection literal names the device "
                    f"{element.value!r}. Device names live in `evaluator/devices.py`; "
                    f"a second copy diverges from the first and one of the two then "
                    f"grades a lane by a stale table. Scope makes no difference — a "
                    f"table inside the checker is the same table")
    if findings:
        return schemas.Check(schemas.FAIL, tuple(findings))

    identity_problem = _module_identity(tree, expected_backend=expected_backend,
                                        required_functions=tuple(identity_functions))
    if identity_problem is not None:
        return schemas.Check(schemas.COULD_NOT_CHECK, (identity_problem,))

    delegated = _delegating_calls(tree, checker_name)
    graders = {"check_device_names", "check_device_name", "classify_device_name"}
    if checker_name not in {n.name for n in ast.walk(tree)
                            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}:
        return schemas.Check(schemas.COULD_NOT_CHECK, (
            f"the supplied source defines no {checker_name!r}, so there is no device "
            f"checker to audit",))
    if not (delegated & graders):
        return schemas.Check(schemas.FAIL, (
            f"{checker_name}() calls none of {sorted(graders)}; it therefore decides "
            f"what a device name means on its own, which is the divergence this module "
            f"exists to prevent",))
    return schemas.Check(schemas.PASS)

# =============================================================================
# Self-audit — "constructs, never executes", proved not promised
# =============================================================================

_RECIPE_FORBIDDEN_CALL_ATTRS = _FORBIDDEN_CALL_ATTRS | {"run", "call"}


def audit_recipe_no_execution_paths(
        source: Optional[str] = None, *, default_path: Path, self_rel_path: str,
        module_hashes: Mapping[str, str]) -> schemas.Check:
    """Prove from this module's own AST that it constructs commands and runs none.

    A recipe constructor that could also *run* the recipe would be a benchmark
    launcher, and every launcher this project has had drifted off the recipe it
    was supposed to enforce (2026-05-02, 2026-05-28). Separating construction from
    execution is what makes `argv_sha256` a property of the recipe rather than of
    the run.

    The audit also FAILs on any read of `os.environ` — not merely on importing
    `os` — because the emitted environment is **fully declared**. An ambient
    variable would make the argv hash a function of the invoking shell, and two
    arms measured from two shells would silently differ.

    `importlib`'s `exec_module` is NOT forbidden: binding
    `scripts/lib/canonical_recipe.py` is an import, not an execution of measurement
    work, and the bound file's identity is asserted before anything is read from it.

    COULD_NOT_CHECK when the source cannot be read or parsed — an unreadable module
    is not an audited one.

    Two ways this audit used to be passable by REMOVING what it inspects, both
    closed here:

      * an empty or comment-only `source` parses to an empty AST, finds nothing,
        and returned PASS. "Nothing forbidden appears in no code" is vacuous, and
        a check that a blank string passes is not a check;
      * with `source=None` the audit read the file FROM DISK, which is not
        necessarily the module that is running. It now binds the bytes it audits
        to the import-time hash in `module_hashes`, so an on-disk edit after
        import reports COULD_NOT_CHECK instead of certifying a file nobody loaded
        — the same "verify THE consumer, not A consumer" rule the receipt obeys.
    """
    audited_self = source is None
    if audited_self:
        default_path = default_path.resolve()
        try:
            raw = default_path.read_bytes()
        except OSError as exc:
            return schemas.Check(schemas.COULD_NOT_CHECK,
                                 (f"could not read {default_path}: {exc}",))
        on_disk = hashlib.sha256(raw).hexdigest()
        expected = module_hashes.get(self_rel_path)
        if expected is not None and on_disk != expected:
            return schemas.Check(schemas.COULD_NOT_CHECK, (
                f"{default_path} has changed since it was imported (on disk "
                f"{on_disk[:12]}, loaded {expected[:12]}); auditing the file would "
                f"certify bytes that are not the running module",))
        try:
            source = raw.decode("utf-8")
        except UnicodeDecodeError as exc:  # pragma: no cover - a .py that is not utf-8
            return schemas.Check(schemas.COULD_NOT_CHECK,
                                 (f"could not decode {default_path}: {exc}",))
    if not isinstance(source, str) or not source.strip():
        return schemas.Check(schemas.COULD_NOT_CHECK, (
            "no source to audit: an empty or whitespace-only body yields an empty AST, "
            "in which nothing forbidden appears because nothing appears at all",))
    tree = _parse_source(source)
    if isinstance(tree, schemas.Check):
        return tree
    substantive = [
        node for node in tree.body
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str))
    ]
    if not substantive:
        return schemas.Check(schemas.COULD_NOT_CHECK, (
            "the audited source parses to a module body with no statement in it "
            "(comments and a docstring are not code); there is nothing to audit and "
            "PASS would be vacuous",))

    findings: list = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _FORBIDDEN_IMPORTS:
                    findings.append(f"line {node.lineno}: imports {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in _FORBIDDEN_IMPORTS:
                findings.append(f"line {node.lineno}: imports from {node.module!r}")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in _FORBIDDEN_CALL_NAMES:
                findings.append(f"line {node.lineno}: calls {func.id}()")
            elif isinstance(func, ast.Attribute) and func.attr in _RECIPE_FORBIDDEN_CALL_ATTRS:
                findings.append(f"line {node.lineno}: calls .{func.attr}()")
        elif isinstance(node, ast.Attribute) and node.attr == "environ":
            findings.append(
                f"line {node.lineno}: reads .environ — the emitted env must be fully "
                f"declared, or argv_sha256 becomes a function of the invoking shell")

    if findings:
        return schemas.Check(schemas.FAIL, tuple(findings))
    subject = (f"{self_rel_path}@{module_hashes[self_rel_path][:12]}, the bytes this "
               f"process imported" if audited_self else "the supplied source")
    return schemas.Check(schemas.PASS, (
        f"no write, process, or ambient-environment path in the AST of {subject}",))

def audit_c3_no_execution_paths(
        source: Optional[str] = None, *, default_path: Path) -> schemas.Check:
    """Prove this module has no process, network, device, or write-capable call."""
    if source is None:
        source = default_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_imports = {"os", "subprocess", "socket", "shutil", "signal", "torch", "triton"}
    forbidden_calls = {"run", "Popen", "system", "exec", "eval", "write_text", "write_bytes",
                       "open", "unlink", "remove", "rename", "replace", "mkdir"}
    findings: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            findings.extend(name.name for name in node.names
                            if name.name.split(".")[0] in forbidden_imports)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in forbidden_imports:
                findings.append(node.module)
        elif isinstance(node, ast.Call):
            name = (node.func.id if isinstance(node.func, ast.Name) else
                    node.func.attr if isinstance(node.func, ast.Attribute) else "")
            if name in forbidden_calls:
                findings.append(name)
    return (schemas.Check(schemas.PASS) if not findings else
            schemas.Check(schemas.FAIL,
                          (f"execution/write-capable paths found: {sorted(set(findings))}",)))
