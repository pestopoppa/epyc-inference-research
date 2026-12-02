#!/usr/bin/env python3
"""Executable Serving-Profile Loader & Fail-Closed Contract Validator.

Single-contract loader supporting BOTH:
  - Verified C27-R5 canonical serving profiles (`C27-R5-CANONICAL-SERVING-CONFIGS.json`)
  - Single-source-of-truth orchestrator registry (`orchestration/model_registry.yaml`)

Zero external dependencies (Python stdlib only). Fails closed on known silent
regression modes:
  - Qwen3.8-27B routed onto CPU (`GPU_ONLY_27B`)
  - CPU/GPU surface mismatch (`SURFACE_MISMATCH`)
  - Missing `GGML_HIP_GRAPHS=1` or `LD_LIBRARY_PATH` on GPU/store launches
  - MI210 GPU `draft-mtp` with `draft_p_min > 0` (HIP graph thrashing cliff)
  - Legacy frozen `/mnt/raid0/llm/llama.cpp/build/bin` binary paths
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import shlex
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG = REPO_ROOT / "data/c26-campaign-20261130/C27-R5-CANONICAL-SERVING-CONFIGS.json"
DEFAULT_REGISTRY = REPO_ROOT / "orchestration/model_registry.yaml"

_LEGACY_BUILD_BIN_RE = re.compile(r"(?:^|/)llama\.cpp/build(?:-hip)?/bin(?:/|$)")
_ALLOWED_BIN_ROOTS = ("kernels/production/", "kernels/builds/", "worktrees-cow/")
_GLOBAL_FORBIDDEN_LOG_PATTERNS = (
    "without LLAMA_LSA_CPU_MAP: disabled",
    "HIP graphs disabled",
    "HIP graph capture disabled",
    "falling back to CPU",
)

# Canonical C27-r5 champion GPU env required for MI210 Qwen3.6-35B-A3B and 27B.
_C27R5_GPU_REQUIRED_KEYS = (
    "GGML_HIP_GRAPHS",
    "GGML_CUDA_GRAPHS",
    "GGML_HIP_Q8_M1_OPT",
    "GGML_HIP_Q8_MF",
    "GGML_HIP_Q8_M1_BEFORE_MF",
    "GGML_HIP_VATTN_RF",
    "GGML_CUDA_AK_TF2_G2",
    "GGML_CUDA_AK_TF2_G3",
    "GGML_CUDA_AK_TF2_G5",
    "GGML_CUDA_AK_TF2_G6",
    "LLAMA_QKV_CONCAT",
    "GGML_CUDA_AK_CONCAT_FLAT",
    "GGML_HIP_TOPK_CAND",
)


class ServingProfileError(ValueError):
    """Fail-closed contract violation for serving profile resolution."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class LaunchSpec:
    """Executable launch contract produced by serving_profile."""

    profile_id: str
    source: str
    model: str
    model_path: str
    surface: str
    bin_dir: str
    numa_prefix: list[str]
    argv: list[str]
    env: dict[str, str]
    np: int
    ctx: int | None
    port: int
    required_witness_logs: list[str]
    forbidden_witness_logs: list[str]
    min_tps_floor: float
    min_draft_acc_floor: float | None = None
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize LaunchSpec to JSON-compatible dict."""
        return {
            "profile_id": self.profile_id,
            "source": self.source,
            "model": self.model,
            "model_path": self.model_path,
            "surface": self.surface,
            "bin_dir": self.bin_dir,
            "numa_prefix": list(self.numa_prefix),
            "argv": list(self.argv),
            "shell_command": shlex.join(self.argv),
            "env": dict(self.env),
            "np": self.np,
            "ctx": self.ctx,
            "port": self.port,
            "required_witness_logs": list(self.required_witness_logs),
            "forbidden_witness_logs": list(self.forbidden_witness_logs),
            "min_tps_floor": self.min_tps_floor,
            "min_draft_acc_floor": self.min_draft_acc_floor,
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Minimal pure-stdlib YAML subset parser (covers model_registry.yaml)
# ---------------------------------------------------------------------------


def _quote_can_open(text: str, pos: int) -> bool:
    return pos == 0 or text[pos - 1] in " \t[{,:"


def _strip_yaml_comment(line: str) -> str:
    """Strip `# ...` comments outside single/double-quoted YAML scalars."""
    in_sq = False
    in_dq = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "'" and not in_dq:
            if in_sq:
                if i + 1 < n and line[i + 1] == "'":
                    i += 2
                    continue
                in_sq = False
            elif _quote_can_open(line, i):
                in_sq = True
        elif ch == '"' and not in_sq:
            if in_dq:
                if i > 0 and line[i - 1] == "\\":
                    i += 1
                    continue
                in_dq = False
            elif _quote_can_open(line, i):
                in_dq = True
        elif ch == "#" and not in_sq and not in_dq:
            if i == 0 or line[i - 1].isspace():
                return line[:i].rstrip()
        i += 1
    return line.rstrip()


def _split_flow_items(inner: str) -> list[str]:
    """Split comma-separated flow collection items respecting quotes and nesting."""
    items: list[str] = []
    buf: list[str] = []
    depth = 0
    in_sq = False
    in_dq = False
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch == "'" and not in_dq:
            if in_sq:
                if i + 1 < n and inner[i + 1] == "'":
                    buf.append("''")
                    i += 2
                    continue
                in_sq = False
            elif _quote_can_open(inner, i):
                in_sq = True
            buf.append(ch)
        elif ch == '"' and not in_sq:
            if in_dq:
                if i > 0 and inner[i - 1] == "\\":
                    buf.append(ch)
                    i += 1
                    continue
                in_dq = False
            elif _quote_can_open(inner, i):
                in_dq = True
            buf.append(ch)
        elif not in_sq and not in_dq:
            if ch in "{[":
                depth += 1
                buf.append(ch)
            elif ch in "}]":
                depth -= 1
                buf.append(ch)
            elif ch == "," and depth == 0:
                item = "".join(buf).strip()
                if item:
                    items.append(item)
                buf = []
                i += 1
                continue
            else:
                buf.append(ch)
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _find_key_colon(text: str) -> int:
    """Return index of mapping `: ` (or trailing `:`) outside quotes/brackets."""
    in_sq = False
    in_dq = False
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "'" and not in_dq:
            if in_sq:
                if i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                in_sq = False
            elif _quote_can_open(text, i):
                in_sq = True
        elif ch == '"' and not in_sq:
            if in_dq:
                if i > 0 and text[i - 1] == "\\":
                    i += 1
                    continue
                in_dq = False
            elif _quote_can_open(text, i):
                in_dq = True
        elif not in_sq and not in_dq:
            if ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
            elif ch == ":" and depth == 0:
                if i + 1 == n or text[i + 1].isspace():
                    return i
        i += 1
    return -1


def _parse_yaml_scalar(token: str) -> Any:
    """Parse a YAML scalar or inline flow collection."""
    s = token.strip()
    if not s or s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        inner = s[1:-1]
        return (
            inner.replace('\\"', '"')
            .replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace("\\\\", "\\")
        )
    if s.startswith("[") and s.endswith("]"):
        return [_parse_yaml_scalar(x) for x in _split_flow_items(s[1:-1])]
    if s.startswith("{") and s.endswith("}"):
        out: dict[str, Any] = {}
        for item in _split_flow_items(s[1:-1]):
            cpos = _find_key_colon(item)
            if cpos < 0:
                raise ValueError(f"Malformed YAML flow mapping entry: {item!r}")
            k = str(_parse_yaml_scalar(item[:cpos]))
            v = _parse_yaml_scalar(item[cpos + 1 :])
            out[k] = v
        return out
    if re.fullmatch(r"[-+]?[0-9]+", s):
        return int(s)
    if re.fullmatch(r"[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?", s):
        return float(s)
    return s


def _has_open_quote_or_flow(text: str) -> bool:
    """Return True if text has an unclosed single/double quote or open `{[`."""
    bal = 0
    in_sq = False
    in_dq = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "'" and not in_dq:
            if in_sq:
                if i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                in_sq = False
            elif _quote_can_open(text, i):
                in_sq = True
        elif ch == '"' and not in_sq:
            if in_dq:
                if i > 0 and text[i - 1] == "\\":
                    i += 1
                    continue
                in_dq = False
            elif _quote_can_open(text, i):
                in_dq = True
        elif not in_sq and not in_dq:
            if ch in "{[":
                bal += 1
            elif ch in "}]":
                bal -= 1
        i += 1
    return in_sq or in_dq or bal > 0


def _load_yaml_stdlib(text: str) -> dict[str, Any]:
    """Parse YAML subset (mappings, sequences, block scalars, flow/multiline literals)."""
    raw_lines = text.splitlines()
    tokens: list[tuple[int, str]] = []
    raw_line_map: list[int] = []
    idx = 0
    n = len(raw_lines)
    while idx < n:
        raw = raw_lines[idx]
        stripped = raw.lstrip(" ")
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        indent = len(raw) - len(stripped)
        clean = _strip_yaml_comment(stripped)
        if not clean:
            idx += 1
            continue
        raw_line_map.append(idx)
        # Join multi-line flow expressions `{...}`, `[...]` and multi-line quoted scalars
        while _has_open_quote_or_flow(clean) and idx + 1 < n:
            idx += 1
            nxt_raw = raw_lines[idx].strip()
            nxt = _strip_yaml_comment(nxt_raw)
            if nxt:
                clean = f"{clean} {nxt}"
        # Join wrapped plain scalar lines (both `key: val\n  cont` and `- val\n  cont`)
        cpos = _find_key_colon(clean)
        is_plain_seq_scalar = (
            (clean.startswith("- ") and _find_key_colon(clean[2:].strip()) < 0)
            and not clean[2:].strip().startswith(("'", '"', "[", "{", "|", ">"))
        )
        is_plain_map_scalar = (
            cpos >= 0
            and clean[cpos + 1 :].strip() != ""
            and clean[cpos + 1 :].strip() not in ("|", "|-", ">", ">-")
            and not clean[cpos + 1 :].strip().startswith(("'", '"', "[", "{"))
        )
        if is_plain_map_scalar or is_plain_seq_scalar:
            while idx + 1 < n:
                peek_raw = raw_lines[idx + 1]
                peek_st = peek_raw.lstrip(" ")
                if not peek_st or peek_st.startswith("#"):
                    break
                peek_indent = len(peek_raw) - len(peek_st)
                peek_clean = _strip_yaml_comment(peek_st)
                if peek_indent <= indent or not peek_clean:
                    break
                if peek_clean == "-" or peek_clean.startswith("- ") or _find_key_colon(peek_clean) >= 0:
                    break
                clean = f"{clean} {peek_clean}"
                idx += 1
        tokens.append((indent, clean))
        idx += 1

    def consume_block_scalar(start_idx: int, parent_indent: int, style: str) -> tuple[str, int]:
        folded = style.startswith(">")
        chomp_strip = style.endswith("-")
        raw_text_lines: list[str] = []
        j = start_idx
        block_indent: int | None = None
        while j < len(raw_lines):
            rline = raw_lines[j]
            if not rline.strip():
                if block_indent is not None:
                    raw_text_lines.append("")
                j += 1
                continue
            r_indent = len(rline) - len(rline.lstrip(" "))
            if r_indent <= parent_indent:
                break
            if block_indent is None:
                block_indent = r_indent
            raw_text_lines.append(rline[block_indent:] if len(rline) >= block_indent else "")
            j += 1
        while raw_text_lines and raw_text_lines[-1] == "":
            raw_text_lines.pop()
        if folded:
            paragraphs: list[str] = []
            cur: list[str] = []
            for ln in raw_text_lines:
                if ln == "":
                    if cur:
                        paragraphs.append(" ".join(cur))
                        cur = []
                    paragraphs.append("")
                else:
                    cur.append(ln.strip())
            if cur:
                paragraphs.append(" ".join(cur))
            res = "\n".join(paragraphs)
        else:
            res = "\n".join(raw_text_lines)
        if not chomp_strip and res:
            res += "\n"
        return res, j

    def parse_block(pos: int, min_indent: int) -> tuple[Any, int]:
        if pos >= len(tokens):
            return None, pos
        indent, content = tokens[pos]
        if indent < min_indent:
            return None, pos
        if content == "-" or content.startswith("- "):
            return parse_seq(pos, indent)
        if _find_key_colon(content) >= 0:
            return parse_map(pos, indent)
        return _parse_yaml_scalar(content), pos + 1

    def parse_seq(pos: int, seq_indent: int) -> tuple[list[Any], int]:
        items: list[Any] = []
        while pos < len(tokens):
            indent, content = tokens[pos]
            if indent != seq_indent or not (content == "-" or content.startswith("- ")):
                break
            after = content[1:].strip()
            if not after:
                pos += 1
                if pos < len(tokens) and tokens[pos][0] > seq_indent:
                    val, pos = parse_block(pos, tokens[pos][0])
                    items.append(val)
                else:
                    items.append(None)
                continue
            cpos = _find_key_colon(after)
            if cpos >= 0:
                item_indent = indent + 2
                k = str(_parse_yaml_scalar(after[:cpos]))
                v_str = after[cpos + 1 :].strip()
                item_dict: dict[str, Any] = {}
                if v_str in ("|", "|-", ">", ">-"):
                    txt, next_raw = consume_block_scalar(raw_line_map[pos] + 1, seq_indent, v_str)
                    item_dict[k] = txt
                    pos += 1
                    while pos < len(tokens) and raw_line_map[pos] < next_raw:
                        pos += 1
                elif not v_str:
                    pos += 1
                    if pos < len(tokens) and (
                        tokens[pos][0] > item_indent
                        or (
                            tokens[pos][0] == item_indent
                            and (tokens[pos][1] == "-" or tokens[pos][1].startswith("- "))
                        )
                    ):
                        item_dict[k], pos = parse_block(pos, tokens[pos][0])
                    else:
                        item_dict[k] = None
                else:
                    item_dict[k] = _parse_yaml_scalar(v_str)
                    pos += 1
                if pos < len(tokens) and tokens[pos][0] >= item_indent and not tokens[pos][1].startswith("- "):
                    extra, pos = parse_map(pos, tokens[pos][0])
                    item_dict.update(extra)
                items.append(item_dict)
            else:
                items.append(_parse_yaml_scalar(after))
                pos += 1
        return items, pos

    def parse_map(pos: int, map_indent: int) -> tuple[dict[str, Any], int]:
        out: dict[str, Any] = {}
        while pos < len(tokens):
            indent, content = tokens[pos]
            if indent != map_indent or content == "-" or content.startswith("- "):
                break
            cpos = _find_key_colon(content)
            if cpos < 0:
                break
            key = str(_parse_yaml_scalar(content[:cpos]))
            val_str = content[cpos + 1 :].strip()
            if val_str in ("|", "|-", ">", ">-"):
                txt, next_raw = consume_block_scalar(raw_line_map[pos] + 1, map_indent, val_str)
                out[key] = txt
                pos += 1
                while pos < len(tokens) and raw_line_map[pos] < next_raw:
                    pos += 1
            elif not val_str:
                pos += 1
                if pos < len(tokens) and tokens[pos][0] > map_indent:
                    out[key], pos = parse_block(pos, tokens[pos][0])
                elif pos < len(tokens) and tokens[pos][0] == map_indent and (
                    tokens[pos][1] == "-" or tokens[pos][1].startswith("- ")
                ):
                    out[key], pos = parse_seq(pos, map_indent)
                else:
                    out[key] = None
            else:
                out[key] = _parse_yaml_scalar(val_str)
                pos += 1
        return out, pos

    root, _ = parse_block(0, 0)
    return root if isinstance(root, dict) else {}


def load_registry(path: Path | str = DEFAULT_REGISTRY) -> dict[str, Any]:
    """Load `orchestration/model_registry.yaml` using pure Python stdlib."""
    p = Path(path)
    if not p.is_file():
        raise ServingProfileError("REGISTRY_NOT_FOUND", f"Registry file not found: {p}")
    return _load_yaml_stdlib(p.read_text(encoding="utf-8"))


def load_catalog(path: Path | str = DEFAULT_CATALOG) -> dict[str, Any]:
    """Load the canonical serving config catalog JSON."""
    p = Path(path)
    if not p.is_file():
        raise ServingProfileError("CATALOG_NOT_FOUND", f"Catalog file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("configs"), list):
        raise ServingProfileError("INVALID_CATALOG", f"Malformed serving catalog: {p}")
    return data


def list_profiles(
    surface: str | None = None,
    *,
    path: Path | str = DEFAULT_CATALOG,
) -> list[dict[str, Any]]:
    """List serving profiles, optionally filtered by surface."""
    catalog = load_catalog(path)
    configs: list[dict[str, Any]] = list(catalog["configs"])
    if surface is None:
        return configs
    needle = surface.strip().upper()
    return [c for c in configs if str(c.get("surface", "")).upper() == needle]


def _normalize_env_dict(raw_env: dict[str, Any] | None) -> dict[str, str]:
    """Normalize env values cleanly (strip parenthetical wave annotations if present)."""
    out: dict[str, str] = {}
    if not raw_env:
        return out
    for k, v in raw_env.items():
        s = str(v).strip()
        if " (" in s and (s.startswith("1 ") or s.startswith("0 ")):
            s = s.split(" ", 1)[0]
        out[str(k)] = s
    return out


def _is_cpu_surface(surface: str) -> bool:
    u = surface.upper()
    return "CPU" in u and "MI210" not in u and "HYBRID" not in u and "ROCM" not in u


def _is_gpu_or_hybrid_surface(surface: str) -> bool:
    u = surface.upper()
    return "MI210" in u or "ROCM" in u or "GPU" in u or "HYBRID" in u


def _validate_bin_dir(bin_dir: str) -> None:
    norm = bin_dir.replace("\\", "/").rstrip("/")
    if not norm:
        raise ServingProfileError("LEGACY_BIN_DIR", "bin_dir must not be empty")
    if _LEGACY_BUILD_BIN_RE.search(norm):
        raise ServingProfileError(
            "LEGACY_BIN_DIR",
            f"Refusing frozen legacy llama.cpp build path: {bin_dir!r}. "
            "Must use a kernel store (kernels/production, kernels/builds) or worktrees-cow candidate build.",
        )
    if not any(root in norm for root in _ALLOWED_BIN_ROOTS):
        raise ServingProfileError(
            "LEGACY_BIN_DIR",
            f"bin_dir {bin_dir!r} is not under an approved store/build root "
            f"({', '.join(_ALLOWED_BIN_ROOTS)}).",
        )


def _validate_27b_gpu_only(model: str, surface: str, ngl: int | None, gpu_only_flag: bool) -> None:
    is_27b = "27B" in model.upper()
    if (is_27b or gpu_only_flag) and (_is_cpu_surface(surface) or ngl == 0):
        raise ServingProfileError(
            "GPU_ONLY_27B",
            f"Model {model!r} is strictly MI210 GPU-only and cannot run on CPU surface "
            f"{surface!r} (ngl={ngl}).",
        )


def _validate_surface_compatibility(
    canonical_surface: str,
    target_surface: str,
    bin_dir: str,
    contract_fields: dict[str, Any],
) -> None:
    guards = contract_fields.get("surface_guards") or {}
    allowed = [str(s).upper() for s in (contract_fields.get("allowed_surfaces") or [])]
    if target_surface.upper() != canonical_surface.upper():
        if _is_cpu_surface(canonical_surface) and _is_gpu_or_hybrid_surface(target_surface):
            raise ServingProfileError(
                "SURFACE_MISMATCH",
                f"CPU profile surface {canonical_surface!r} cannot run on GPU surface {target_surface!r}.",
            )
        if _is_gpu_or_hybrid_surface(canonical_surface) and _is_cpu_surface(target_surface):
            raise ServingProfileError(
                "SURFACE_MISMATCH",
                f"GPU/hybrid profile surface {canonical_surface!r} cannot run on CPU surface {target_surface!r}.",
            )
        if allowed and target_surface.upper() not in allowed:
            raise ServingProfileError(
                "SURFACE_MISMATCH",
                f"Surface {target_surface!r} not in allowed surfaces {allowed}.",
            )
    if guards.get("reject_cpu") and _is_cpu_surface(target_surface):
        raise ServingProfileError(
            "SURFACE_MISMATCH",
            f"Profile requires GPU/hybrid surface, got CPU surface {target_surface!r}.",
        )
    if guards.get("reject_gpu") and _is_gpu_or_hybrid_surface(target_surface):
        raise ServingProfileError(
            "SURFACE_MISMATCH",
            f"Profile is CPU-only, got GPU/hybrid surface {target_surface!r}.",
        )
    norm_bin = bin_dir.lower()
    if _is_cpu_surface(target_surface) and "/gpu-" in norm_bin:
        raise ServingProfileError(
            "SURFACE_MISMATCH",
            f"CPU surface {target_surface!r} cannot launch GPU kernel store {bin_dir!r}.",
        )
    if target_surface.upper() == "MI210_100PCT_VRAM" and "/cpu-" in norm_bin:
        raise ServingProfileError(
            "SURFACE_MISMATCH",
            f"MI210 GPU surface {target_surface!r} cannot launch CPU-only kernel store {bin_dir!r}.",
        )


def _validate_runtime_contracts(
    *,
    model: str,
    surface: str,
    bin_dir: str,
    env: dict[str, str],
    argv: list[str],
    spec_type: str | None,
    draft_p_min: float | None,
    contract_fields: dict[str, Any],
    allow_degraded: bool,
    allow_variable_draft_graph_thrash: bool,
) -> list[str]:
    warnings: list[str] = []
    guards = contract_fields.get("surface_guards") or {}
    is_gpu_surface = _is_gpu_or_hybrid_surface(surface)

    # 1. Legacy bin_dir check (always fail-closed)
    _validate_bin_dir(bin_dir)

    # 2. LD_LIBRARY_PATH check
    ld_path = env.get("LD_LIBRARY_PATH", "")
    ld_entries = [p for p in ld_path.split(":") if p]
    if not ld_path or bin_dir.rstrip("/") not in [p.rstrip("/") for p in ld_entries]:
        msg = (
            f"LD_LIBRARY_PATH must include bin_dir {bin_dir!r} (got {ld_path!r}) "
            "to prevent cross-generation ggml linkage mismatch."
        )
        if not allow_degraded:
            raise ServingProfileError("MISSING_LD_LIBRARY_PATH", msg)
        warnings.append(f"DEGRADED(MISSING_LD_LIBRARY_PATH): {msg}")

    # 3. GGML_HIP_GRAPHS=1 check on GPU / Hybrid surfaces
    if is_gpu_surface or guards.get("require_hip_graphs"):
        if env.get("GGML_HIP_GRAPHS") != "1":
            msg = (
                f"GPU/hybrid surface {surface!r} for {model!r} requires GGML_HIP_GRAPHS=1 "
                f"(got {env.get('GGML_HIP_GRAPHS')!r})."
            )
            if not allow_degraded:
                raise ServingProfileError("MISSING_HIP_GRAPHS", msg)
            warnings.append(f"DEGRADED(MISSING_HIP_GRAPHS): {msg}")

    # 4. MI210 GPU draft-mtp p_min == 0.0 check
    if (
        is_gpu_surface
        and spec_type == "draft-mtp"
        and draft_p_min is not None
        and float(draft_p_min) > 0.0
    ):
        msg = (
            f"MI210 GPU draft-mtp on {model!r} with draft_p_min={draft_p_min} (> 0) causes "
            "variable-length draft batches and HIP graph thrashing (-53% throughput cliff vs p_min=0.00)."
        )
        if not allow_variable_draft_graph_thrash:
            raise ServingProfileError("VARIABLE_DRAFT_GRAPH_THRASH", msg)
        warnings.append(f"DEGRADED(VARIABLE_DRAFT_GRAPH_THRASH): {msg}")

    # 5. Required env contract
    req_env = contract_fields.get("required_env") or {}
    for k, expected in req_env.items():
        actual = env.get(k)
        if actual != str(expected):
            msg = f"Required env {k}={expected!r} missing or overridden (got {actual!r})."
            if not allow_degraded:
                raise ServingProfileError("CONTRACT_VIOLATION", msg)
            warnings.append(f"DEGRADED(REQUIRED_ENV): {msg}")

    # 6. Forbidden CLI flags
    forbidden = contract_fields.get("forbidden_flags") or []
    argv_joined = " ".join(argv)
    for flag in forbidden:
        if flag == "--spec-draft-p-min>0":
            continue
        if flag in argv or flag in argv_joined:
            raise ServingProfileError(
                "FORBIDDEN_FLAG",
                f"Forbidden flag {flag!r} present in argv for {model!r}.",
            )

    return warnings


def _parse_numa_prefix(numa_binding: str) -> list[str]:
    if not numa_binding:
        return []
    tokens = shlex.split(numa_binding)
    cleaned: list[str] = []
    for tok in tokens:
        if tok.startswith("("):
            break
        if tok == "--no-mmap":
            continue
        cleaned.append(tok)
    return cleaned


def _resolve_min_tps_floor(contract_fields: dict[str, Any], np: int) -> float:
    floor_cfg = contract_fields.get("min_tps_floor")
    if isinstance(floor_cfg, (int, float)):
        return float(floor_cfg)
    if isinstance(floor_cfg, dict):
        by_np = floor_cfg.get("by_np") or {}
        if str(np) in by_np:
            return float(by_np[str(np)])
        if "default" in floor_cfg:
            return float(floor_cfg["default"])
    return 0.0


def _build_server_argv(
    *,
    numa_prefix: list[str],
    bin_dir: str,
    model_path: str,
    port: int,
    np: int,
    ctx: int | None,
    flags: dict[str, Any],
    spec_type: str | None,
    draft_max: int | None,
    draft_p_min: float | None,
    ngl: int | None,
) -> list[str]:
    argv = list(numa_prefix) + [
        f"{bin_dir.rstrip('/')}/llama-server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-webui",
        "-m",
        model_path,
    ]
    if ngl is not None:
        argv.extend(["-ngl", str(ngl)])
        if ngl == 0:
            argv.extend(["-dev", "none"])
    if flags.get("ngld") is not None:
        argv.extend(["-ngld", str(flags["ngld"])])
    if flags.get("ncmoe") is not None:
        argv.extend(["-ncmoe", str(flags["ncmoe"])])
    elif flags.get("hybrid_ncmoe") is not None and ngl != 0:
        argv.extend(["-ncmoe", str(flags["hybrid_ncmoe"])])
    if flags.get("threads") is not None:
        argv.extend(["-t", str(flags["threads"])])
    elif flags.get("hybrid_threads") is not None and ngl != 0:
        argv.extend(["-t", str(flags["hybrid_threads"])])
    if flags.get("fa") is not None:
        argv.extend(["-fa", str(flags["fa"])])
    if flags.get("kv_k"):
        argv.extend(["-ctk", str(flags["kv_k"])])
    if flags.get("kv_v"):
        argv.extend(["-ctv", str(flags["kv_v"])])
    if flags.get("kv_unified"):
        argv.append("--kv-unified")
    if flags.get("no_mmap") or flags.get("hybrid_no_mmap"):
        argv.append("--no-mmap")
    if flags.get("n_batch"):
        argv.extend(["-b", str(flags["n_batch"])])
    ubatch = flags.get("n_ubatch") or flags.get("n_ubatch_throughput")
    if ubatch:
        argv.extend(["-ub", str(ubatch)])
    if ctx is not None:
        argv.extend(["-c", str(ctx)])
    argv.extend(["-np", str(np)])

    if spec_type:
        if flags.get("model_draft") and str(flags["model_draft"]) != model_path:
            argv.extend(["-md", str(flags["model_draft"])])
        argv.extend(["--spec-type", str(spec_type)])
        if draft_max is not None:
            argv.extend(["--spec-draft-n-max", str(draft_max)])
        if draft_p_min is not None:
            argv.extend(["--spec-draft-p-min", f"{float(draft_p_min):.2f}"])

    if flags.get("moe_cache_mib"):
        argv.extend(["--moe-cache-mib", str(flags["moe_cache_mib"])])
    return argv


def build_launch_spec(
    profile_id: str,
    *,
    np: int = 1,
    ctx: int | None = None,
    port: int = 18127,
    bin_dir: str | None = None,
    extra_env: dict[str, str] | None = None,
    allow_degraded: bool = False,
    allow_variable_draft_graph_thrash: bool = False,
    surface_override: str | None = None,
    draft_p_min_override: float | None = None,
    path: Path | str = DEFAULT_CATALOG,
) -> LaunchSpec:
    """Build a fail-closed LaunchSpec from a verified C27-R5 canonical profile."""
    if np < 1:
        raise ServingProfileError("INVALID_NP", f"np must be >= 1, got {np}")
    catalog = load_catalog(path)
    entry = next((c for c in catalog["configs"] if c.get("config_id") == profile_id), None)
    if entry is None:
        known = [c.get("config_id") for c in catalog["configs"]]
        raise ServingProfileError("UNKNOWN_PROFILE", f"Unknown profile {profile_id!r}; known={known}")

    model = str(entry["model"])
    model_path = str(entry.get("model_path") or model)
    canonical_surface = str(entry["surface"])
    target_surface = surface_override or canonical_surface
    resolved_bin_dir = (bin_dir if bin_dir is not None else str(entry["store_bin_dir"])).rstrip("/")
    flags = dict(entry.get("flags") or {})
    contract_fields = dict(entry.get("contract_fields") or {})

    ngl = flags.get("ngl")
    if ngl is None and "hybrid_ngl" in flags:
        ngl = flags["hybrid_ngl"]

    # 1. 27B GPU-only guard before general surface check
    _validate_27b_gpu_only(model, target_surface, ngl, bool(entry.get("gpu_only_production_policy") or contract_fields.get("gpu_only")))

    # 2. Surface compatibility
    _validate_surface_compatibility(canonical_surface, target_surface, resolved_bin_dir, contract_fields)

    # 3. Context resolution
    resolved_ctx = ctx
    if resolved_ctx is None:
        n_ctx_by_np = flags.get("n_ctx_by_np") or {}
        if str(np) in n_ctx_by_np:
            resolved_ctx = int(n_ctx_by_np[str(np)])
        elif flags.get("n_ctx") is not None:
            resolved_ctx = int(flags["n_ctx"])

    # 4. Speculative decoding resolution
    spec_type = flags.get("spec_type") or flags.get("hybrid_spec_type")
    draft_max = flags.get("draft_max")
    if draft_max is None:
        draft_max = flags.get("draft_max_d1k") or flags.get("hybrid_draft_max")
    draft_p_min = draft_p_min_override
    if draft_p_min is None:
        draft_p_min = flags.get("draft_p_min")
        if draft_p_min is None:
            draft_p_min = flags.get("draft_p_min_d1k")

    # 5. Environment construction
    env = _normalize_env_dict(entry.get("env"))
    if _is_gpu_or_hybrid_surface(target_surface):
        env["LD_LIBRARY_PATH"] = f"{resolved_bin_dir}:/opt/rocm/lib"
        env.setdefault("HIP_VISIBLE_DEVICES", "0")
        env.setdefault("ROCR_VISIBLE_DEVICES", "0")
    else:
        env["LD_LIBRARY_PATH"] = resolved_bin_dir
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})

    # 6. Argv construction
    numa_prefix = _parse_numa_prefix(str(entry.get("numa_binding") or ""))
    argv = _build_server_argv(
        numa_prefix=numa_prefix,
        bin_dir=resolved_bin_dir,
        model_path=model_path,
        port=port,
        np=np,
        ctx=resolved_ctx,
        flags=flags,
        spec_type=spec_type,
        draft_max=int(draft_max) if draft_max is not None else None,
        draft_p_min=float(draft_p_min) if draft_p_min is not None else None,
        ngl=int(ngl) if ngl is not None else None,
    )

    # 7. Fail-closed runtime contract validation
    warnings = _validate_runtime_contracts(
        model=model,
        surface=target_surface,
        bin_dir=resolved_bin_dir,
        env=env,
        argv=argv,
        spec_type=spec_type,
        draft_p_min=float(draft_p_min) if draft_p_min is not None else None,
        contract_fields=contract_fields,
        allow_degraded=allow_degraded,
        allow_variable_draft_graph_thrash=allow_variable_draft_graph_thrash,
    )

    min_floor = _resolve_min_tps_floor(contract_fields, np)
    min_acc = contract_fields.get("min_draft_acc_floor")
    req_logs = list(contract_fields.get("required_witness_logs") or [])
    forb_logs = list(contract_fields.get("forbidden_witness_logs") or [])

    return LaunchSpec(
        profile_id=profile_id,
        source="catalog",
        model=model,
        model_path=model_path,
        surface=target_surface,
        bin_dir=resolved_bin_dir,
        numa_prefix=numa_prefix,
        argv=argv,
        env=env,
        np=np,
        ctx=resolved_ctx,
        port=port,
        required_witness_logs=req_logs,
        forbidden_witness_logs=forb_logs,
        min_tps_floor=min_floor,
        min_draft_acc_floor=float(min_acc) if min_acc is not None else None,
        warnings=warnings,
        metadata={
            "server_mode": entry.get("server_mode"),
            "champion": catalog.get("champion"),
            "era": catalog.get("era"),
            "spec_type": spec_type,
            "draft_max": draft_max,
            "draft_p_min": draft_p_min,
        },
    )


def slot_for_profile(profile: dict[str, Any]) -> str:
    """Return the deterministic 4-slot region-lock partition name for a serving profile."""
    surface = str(profile.get("surface") or "").strip()
    surface_u = surface.upper()
    surface_l = surface.lower()

    numa_binding = str(profile.get("numa_binding") or "")
    if not numa_binding and isinstance(profile.get("numa_prefix"), list):
        numa_binding = " ".join(str(x) for x in profile["numa_prefix"])
    numa_l = numa_binding.lower()

    flags = profile.get("flags") or {}
    threads = flags.get("threads")

    if (
        "96T" in surface_u
        or "INTERLEAVE_ALL" in surface_u
        or "interleave=all" in numa_l
        or "0-95" in numa_l
        or threads == 96
    ):
        return "fullbox-96t"

    if surface_l in ("mi210_vram", "mi210_hybrid") or _is_gpu_or_hybrid_surface(surface):
        return "mi210-run"

    if "24T" in surface_u or "cpunodebind=1" in numa_l or "24-47" in numa_l or threads == 24:
        return "node1-24t"
    if (
        "48T" in surface_u
        or "cpunodebind=2,3" in numa_l
        or "interleave=2,3" in numa_l
        or "48-95" in numa_l
        or threads == 48
    ):
        return "nodes23-48t"

    raise ServingProfileError(
        "UNKNOWN_SLOT",
        f"Cannot map profile surface={surface!r} numa_binding={numa_binding!r} to a region-lock slot.",
    )


def build_region_lock_cmd(
    profile: dict[str, Any],
    inner_cmd: list[str],
    *,
    worktree: str | None = None,
    pin: bool = True,
    region_lock_bin: str = "/mnt/raid0/llm/epyc-orchestrator/scripts/region-lock",
) -> list[str]:
    """Wrap an inner command with `region-lock run --slot <NAME>` for a serving profile."""
    cmd = [region_lock_bin, "run", "--slot", slot_for_profile(profile)]
    if pin:
        cmd.append("--pin")
    if worktree:
        cmd.extend(["--worktree", worktree, "--worktree-mode", "exec"])
    cmd.append("--")
    cmd.extend(inner_cmd)
    return cmd


def _extract_cli_flag_map(cli_flags: list[Any]) -> dict[str, Any]:
    """Parse list of CLI flags from champion_kernel_profiles into normalized dict."""
    out: dict[str, Any] = {}
    tokens = [str(t) for t in cli_flags]
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "-ngl" and i + 1 < len(tokens):
            val = tokens[i + 1]
            out["ngl"] = 99 if val == "all" else int(val)
            i += 2
        elif tok == "-ngld" and i + 1 < len(tokens):
            out["ngld"] = int(tokens[i + 1])
            i += 2
        elif tok == "-ncmoe" and i + 1 < len(tokens):
            out["ncmoe"] = int(tokens[i + 1])
            i += 2
        elif tok == "-fa" and i + 1 < len(tokens):
            out["fa"] = tokens[i + 1]
            i += 2
        elif tok == "-ctk" and i + 1 < len(tokens):
            out["kv_k"] = tokens[i + 1]
            i += 2
        elif tok == "-ctv" and i + 1 < len(tokens):
            out["kv_v"] = tokens[i + 1]
            i += 2
        elif tok == "--kv-unified":
            out["kv_unified"] = True
            i += 1
        elif tok == "--no-mmap":
            out["no_mmap"] = True
            i += 1
        elif tok == "-md" and i + 1 < len(tokens):
            out["model_draft"] = tokens[i + 1]
            i += 2
        elif tok == "--spec-type" and i + 1 < len(tokens):
            out["spec_type"] = tokens[i + 1]
            i += 2
        elif tok == "--spec-draft-n-max" and i + 1 < len(tokens):
            out["draft_max"] = int(tokens[i + 1])
            i += 2
        elif tok == "--spec-draft-p-min" and i + 1 < len(tokens):
            out["draft_p_min"] = float(tokens[i + 1])
            i += 2
        elif tok == "-t" and i + 1 < len(tokens):
            out["threads"] = int(tokens[i + 1])
            i += 2
        elif tok == "-b" and i + 1 < len(tokens):
            out["n_batch"] = int(tokens[i + 1])
            i += 2
        elif tok == "-ub" and i + 1 < len(tokens):
            out["n_ubatch"] = int(tokens[i + 1])
            i += 2
        else:
            i += 1
    return out


def _device_to_surface(device: str, topo: str | None) -> str:
    dev = device.upper()
    if "ROCM" in dev and "CPU" in dev:
        return "HYBRID_MI210_PLUS_96T_AND_PURE_CPU_96T" if "96T" in dev else "HYBRID_MI210_PLUS_16T_NODE0"
    if "ROCM" in dev or "MI210" in dev:
        return "MI210_100PCT_VRAM"
    if topo == "quarter_24t":
        return "CPU_24T_LOCAL_QUARTER"
    if topo == "half_48t":
        return "CPU_48T_HALF_SOCKET"
    if topo == "socket_96t":
        return "CPU_96T_INTERLEAVE_ALL"
    return "CPU_HOST"


def _topology_to_numa(numa_policy: dict[str, Any], topo: str | None) -> list[str]:
    if not topo:
        return []
    entry = numa_policy.get(topo) or {}
    prefix = entry.get("cmd_prefix")
    if isinstance(prefix, list):
        return [str(x).replace("<q>", "1").replace("<24q..24q+23>", "24-47") for x in prefix]
    return []


def from_registry_role(
    role_name: str,
    *,
    np: int = 1,
    ctx: int | None = None,
    port: int | None = None,
    bin_dir: str | None = None,
    extra_env: dict[str, str] | None = None,
    allow_degraded: bool = False,
    allow_variable_draft_graph_thrash: bool = False,
    surface_override: str | None = None,
    draft_p_min_override: float | None = None,
    champion_profile: str | None = None,
    registry_path: Path | str = DEFAULT_REGISTRY,
    catalog_path: Path | str = DEFAULT_CATALOG,
) -> LaunchSpec:
    """Build a fail-closed LaunchSpec directly from `orchestration/model_registry.yaml`."""
    if np < 1:
        raise ServingProfileError("INVALID_NP", f"np must be >= 1, got {np}")
    reg = load_registry(registry_path)
    roles = reg.get("roles") or {}
    server_modes = reg.get("server_mode") or {}
    ckp = reg.get("champion_kernel_profiles") or {}
    profiles = ckp.get("profiles") or {}
    if not profiles:
        raise ServingProfileError("REGISTRY_ERROR", "No champion_kernel_profiles.profiles in registry")

    profile_key = champion_profile or list(profiles.keys())[-1]
    if profile_key not in profiles:
        raise ServingProfileError("UNKNOWN_PROFILE", f"Unknown champion profile {profile_key!r} in registry")
    prof = profiles[profile_key]
    prof_roles = prof.get("roles") or {}

    # Resolve alias chain (e.g. coder_escalation -> architect_critic)
    effective_role = role_name
    if effective_role in roles and isinstance(roles[effective_role], dict) and "alias_of" in roles[effective_role]:
        effective_role = str(roles[effective_role]["alias_of"])
    if effective_role in prof_roles and isinstance(prof_roles[effective_role], dict) and "alias_of" in prof_roles[effective_role]:
        effective_role = str(prof_roles[effective_role]["alias_of"])

    if effective_role not in prof_roles and effective_role not in roles:
        raise ServingProfileError("UNKNOWN_ROLE", f"Role {role_name!r} not found in registry")

    prof_entry = dict(prof_roles.get(effective_role) or {})
    role_entry = dict(roles.get(effective_role) or {})
    sm_entry = dict(server_modes.get(effective_role) or {})

    # Resolve model name & path
    model_info = role_entry.get("model")
    if isinstance(model_info, dict):
        model_name = str(model_info.get("name") or prof_entry.get("model") or effective_role)
        model_path = str(model_info.get("path") or "")
    else:
        model_name = str(prof_entry.get("model") or effective_role)
        model_path = ""
    if not model_path and isinstance(sm_entry.get("model"), dict):
        model_path = str(sm_entry["model"].get("path") or "")
    if not model_path and prof_entry.get("model_path"):
        model_path = str(prof_entry["model_path"])
    if not model_path:
        model_path = model_name

    device = str(prof_entry.get("device") or "CPU")
    topo = prof_entry.get("recommended_topology")
    if not topo and _is_cpu_surface(_device_to_surface(device, None)):
        topo = prof_entry.get("cpu_fallback_topology")
    canonical_surface = _device_to_surface(device, topo)
    target_surface = surface_override or canonical_surface

    # Resolve bin_dir: explicit arg -> champion stores (when champion_profile requested) -> runtime_defaults.binaries.{gpu_base_dir,base_dir}
    if bin_dir is not None:
        resolved_bin_dir = bin_dir.rstrip("/")
    elif champion_profile is not None:
        stores = prof.get("stores") or {}
        store_key = "gpu" if _is_gpu_or_hybrid_surface(target_surface) else "cpu"
        resolved_bin_dir = str(stores.get(store_key) or "").rstrip("/")
        if resolved_bin_dir and not resolved_bin_dir.endswith("/bin") and (
            "kernels/builds/" in resolved_bin_dir or "kernels/production/" in resolved_bin_dir
        ):
            resolved_bin_dir = f"{resolved_bin_dir}/bin"
    else:
        binaries = (reg.get("runtime_defaults") or {}).get("binaries") or {}
        if _is_gpu_or_hybrid_surface(target_surface) and binaries.get("gpu_base_dir"):
            resolved_bin_dir = str(binaries.get("gpu_base_dir") or "").rstrip("/")
        else:
            resolved_bin_dir = str(binaries.get("base_dir") or "").rstrip("/")

    # Flags from champion cli_flags + server_mode + roles.<role>.acceleration
    cli_map = _extract_cli_flag_map(prof_entry.get("cli_flags") or [])
    serving_shape = sm_entry.get("serving_shape") or {}
    kvq = serving_shape.get("kv_quant") or {}
    if "kv_k" not in cli_map and kvq.get("k"):
        cli_map["kv_k"] = kvq["k"]
    if "kv_v" not in cli_map and kvq.get("v"):
        cli_map["kv_v"] = kvq["v"]
    if sm_entry.get("no_mmap") and "no_mmap" not in cli_map:
        cli_map["no_mmap"] = True

    accel = role_entry.get("acceleration") or {}
    spec_type = cli_map.get("spec_type") or accel.get("spec_type")
    draft_max = cli_map.get("draft_max") or accel.get("draft_max")
    draft_p_min = draft_p_min_override
    if draft_p_min is None:
        draft_p_min = cli_map.get("draft_p_min")
        if draft_p_min is None:
            draft_p_min = accel.get("draft_p_min")

    # Resolve model_role drafters (e.g. qwen38_27b_q8_local.drafters.dflash2)
    model_role_key = sm_entry.get("model_role")
    if model_role_key and model_role_key in roles:
        mr = roles[model_role_key] or {}
        drafters = mr.get("drafters") or {}
        if isinstance(drafters, dict) and drafters:
            preferred = "dflash2" if "dflash2" in drafters else next(iter(drafters))
            d_cfg = drafters.get(preferred) or {}
            spec_type = spec_type or d_cfg.get("spec_type")
            draft_max = draft_max or d_cfg.get("draft_max")
            if d_cfg.get("draft_model") and "model_draft" not in cli_map:
                cli_map["model_draft"] = d_cfg["draft_model"]
            if d_cfg.get("ngld") is not None and "ngld" not in cli_map:
                cli_map["ngld"] = d_cfg["ngld"]

    ngl = cli_map.get("ngl")
    if ngl is None:
        ngl = 99 if _is_gpu_or_hybrid_surface(target_surface) else 0

    mem = role_entry.get("memory") or {}
    gpu_only_flag = bool(mem.get("gpu_only_candidate")) or ("27B" in model_name.upper())

    # Contract checks
    _validate_27b_gpu_only(model_name, target_surface, ngl, gpu_only_flag)

    contract_fields: dict[str, Any] = {
        "gpu_only": gpu_only_flag,
        "allowed_surfaces": [canonical_surface],
        "required_env": {},
        "forbidden_flags": ["--cpu-only"],
        "surface_guards": {
            "reject_cpu": _is_gpu_or_hybrid_surface(canonical_surface),
            "reject_gpu": _is_cpu_surface(canonical_surface),
            "require_hip_graphs": _is_gpu_or_hybrid_surface(target_surface),
            "require_ld_library_path": True,
            "forbid_legacy_build_bin": True,
        },
    }
    _validate_surface_compatibility(canonical_surface, target_surface, resolved_bin_dir, contract_fields)

    env = _normalize_env_dict(prof_entry.get("env"))
    if _is_gpu_or_hybrid_surface(target_surface):
        env["LD_LIBRARY_PATH"] = f"{resolved_bin_dir}:/opt/rocm/lib"
        env.setdefault("HIP_VISIBLE_DEVICES", "0")
        env.setdefault("ROCR_VISIBLE_DEVICES", "0")
    else:
        env["LD_LIBRARY_PATH"] = resolved_bin_dir
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})

    resolved_port = port if port is not None else int(sm_entry.get("port") or 18127)
    resolved_ctx = ctx if ctx is not None else (int(serving_shape["n_ctx"]) if serving_shape.get("n_ctx") else None)
    numa_prefix = _topology_to_numa(ckp.get("numa_policy_post_20261129") or {}, topo)

    argv = _build_server_argv(
        numa_prefix=numa_prefix,
        bin_dir=resolved_bin_dir,
        model_path=model_path,
        port=resolved_port,
        np=np,
        ctx=resolved_ctx,
        flags=cli_map,
        spec_type=str(spec_type) if spec_type else None,
        draft_max=int(draft_max) if draft_max is not None else None,
        draft_p_min=float(draft_p_min) if draft_p_min is not None else None,
        ngl=int(ngl) if ngl is not None else None,
    )

    warnings = _validate_runtime_contracts(
        model=model_name,
        surface=target_surface,
        bin_dir=resolved_bin_dir,
        env=env,
        argv=argv,
        spec_type=str(spec_type) if spec_type else None,
        draft_p_min=float(draft_p_min) if draft_p_min is not None else None,
        contract_fields=contract_fields,
        allow_degraded=allow_degraded,
        allow_variable_draft_graph_thrash=allow_variable_draft_graph_thrash,
    )

    # Pull min_tps_floor from matching catalog profile if available
    min_floor = 0.0
    req_logs: list[str] = []
    if Path(catalog_path).is_file():
        cat = load_catalog(catalog_path)
        for c in cat["configs"]:
            if c.get("model") == model_name and _is_gpu_or_hybrid_surface(c.get("surface", "")) == _is_gpu_or_hybrid_surface(target_surface):
                cf = c.get("contract_fields") or {}
                min_floor = _resolve_min_tps_floor(cf, np)
                req_logs = list(cf.get("required_witness_logs") or [])
                break

    return LaunchSpec(
        profile_id=f"registry:{role_name}",
        source="registry",
        model=model_name,
        model_path=model_path,
        surface=target_surface,
        bin_dir=resolved_bin_dir,
        numa_prefix=numa_prefix,
        argv=argv,
        env=env,
        np=np,
        ctx=resolved_ctx,
        port=resolved_port,
        required_witness_logs=req_logs,
        forbidden_witness_logs=list(_GLOBAL_FORBIDDEN_LOG_PATTERNS),
        min_tps_floor=min_floor,
        min_draft_acc_floor=None,
        warnings=warnings,
        metadata={
            "role": role_name,
            "effective_role": effective_role,
            "champion_profile": profile_key,
            "spec_type": spec_type,
            "draft_max": draft_max,
            "draft_p_min": draft_p_min,
        },
    )


_KERNEL_BUILDS_PREFIX = "/mnt/raid0/llm/kernels/builds/"


def _has_c27r5_or_newer(profiles: dict[str, Any], latest_key: str, c27_sha: str) -> bool:
    """True if the latest profile is C27-r5 itself, or a C27 successor (e.g. c27_r7) of a registered C27-r5.

    Successors must name C27-r5/r6 lineage in `parent_candidate` and carry non-legacy
    `stores.cpu`/`stores.gpu` under the kernel builds root. Older profiles (c26_*) fail closed.
    """
    latest = profiles.get(latest_key) or {}
    if str(latest.get("source_sha") or "") == c27_sha:
        return True
    r5 = profiles.get("c27_r5_20261201") or {}
    if str(r5.get("source_sha") or "") != c27_sha or latest_key == "c27_r5_20261201":
        return False
    m = re.match(r"^c27_r(\d+)\w*$", latest_key)
    if not m or int(m.group(1)) < 5:
        return False
    parent = str(latest.get("parent_candidate") or "")
    if not any(tok in parent for tok in ("c27_r5", c27_sha, "c27_r6")):
        return False
    stores = latest.get("stores") or {}
    for key in ("cpu", "gpu"):
        path = str(stores.get(key) or "")
        if not path.startswith(_KERNEL_BUILDS_PREFIX) or _LEGACY_BUILD_BIN_RE.search(path):
            return False
    return True


def registry_sync_audit(
    registry_path: Path | str = DEFAULT_REGISTRY,
    catalog_path: Path | str = DEFAULT_CATALOG,
) -> dict[str, Any]:
    """Audit `orchestration/model_registry.yaml` against verified C27-R5 serving configs.

    Reports every drift (stale `llama.cpp/build/bin` paths, missing champion env
    knobs, missing `c27r5-35b-a3b-mi210-vram`, CPU `p_min > 0` on GPU roles, 27B
    on CPU) and emits a structured `registry_patch_proposal` dict.
    """
    reg = load_registry(registry_path)
    cat = load_catalog(catalog_path)
    cat_by_id = {c["config_id"]: c for c in cat["configs"]}
    drifts: list[dict[str, Any]] = []

    # 1. Check runtime_defaults.binaries.base_dir
    base_dir = str(((reg.get("runtime_defaults") or {}).get("binaries") or {}).get("base_dir") or "")
    expected_cpu_bin = cat["lineage"]["c27r5_unified"]["stores"]["cpu"] + "/bin"
    expected_gpu_bin = cat["lineage"]["c27r5_unified"]["stores"]["gpu"] + "/bin"
    if _LEGACY_BUILD_BIN_RE.search(base_dir):
        drifts.append({
            "code": "STALE_RUNTIME_BASE_DIR",
            "severity": "HIGH",
            "location": "runtime_defaults.binaries.base_dir",
            "detail": "Points to frozen legacy llama.cpp/build/bin instead of C27-r5 kernel store.",
            "actual": base_dir,
            "expected": expected_cpu_bin,
        })

    # 3. Check champion_kernel_profiles currency (missing c27_r5_20261201)
    ckp = reg.get("champion_kernel_profiles") or {}
    profiles = ckp.get("profiles") or {}
    latest_key = list(profiles.keys())[-1] if profiles else ""
    latest_prof = profiles.get(latest_key) or {}
    latest_roles = latest_prof.get("roles") or {}
    c27_sha = cat["lineage"]["c27r5_unified"]["short_sha"]
    has_c27r5_profile = _has_c27r5_or_newer(profiles, latest_key, c27_sha)

    # 2. Check stale optimal_gpu_serving.binary references under roles.*
    # Historical measurement records pinned to production-consolidated-v* are preserved verbatim
    # once champion_kernel_profiles carries C27-r5.
    roles = reg.get("roles") or {}
    for rname in ("qwen38_27b_q8_local", "qwen36_35b_a3b_mtp_q8_local"):
        rblock = roles.get(rname) or {}
        ogs = (rblock.get("acceleration") or {}).get("optimal_gpu_serving") or {}
        bpath = str(ogs.get("binary") or "")
        is_historical_v_record = str(ogs.get("kernel") or "").startswith("production-consolidated-v")
        if _LEGACY_BUILD_BIN_RE.search(bpath) and not (is_historical_v_record and has_c27r5_profile):
            drifts.append({
                "code": "STALE_OPTIMAL_GPU_BINARY",
                "severity": "MEDIUM",
                "location": f"roles.{rname}.acceleration.optimal_gpu_serving.binary",
                "detail": "Cites frozen legacy llama.cpp/build-hip/bin/llama-server.",
                "actual": bpath,
                "expected": f"{expected_gpu_bin}/llama-server",
            })

    if not has_c27r5_profile:
        drifts.append({
            "code": "MISSING_C27R5_CHAMPION_PROFILE",
            "severity": "HIGH",
            "location": "champion_kernel_profiles.profiles",
            "detail": f"Latest profile in registry is {latest_key!r} (sha={latest_prof.get('source_sha')}), behind C27-r5 ({c27_sha}).",
            "actual": latest_prof.get("source_sha"),
            "expected": c27_sha,
        })

    # 4. Check missing champion GPU env knobs on architect_critic, frontdoor.gpu_candidate_env, worker_vision
    c27b_env = cat_by_id["c27r5-27b-df2-mi210-vram"]["env"]
    reg_27b_env = {str(k): str(v) for k, v in ((latest_roles.get("architect_critic") or {}).get("env") or {}).items()}
    missing_27b = sorted(k for k in c27b_env if k not in reg_27b_env)
    if missing_27b:
        drifts.append({
            "code": "MISSING_CHAMPION_ENV_KNOBS",
            "severity": "HIGH",
            "location": f"champion_kernel_profiles.profiles.{latest_key}.roles.architect_critic.env",
            "detail": f"Missing {len(missing_27b)} C27-r5 GPU env knobs (including GGML_HIP_GRAPHS / Q8_M1_OPT / Q8_M1_BEFORE_MF).",
            "actual": sorted(reg_27b_env.keys()),
            "expected": missing_27b,
        })

    c35b_gpu_env = cat_by_id["c27r5-35b-a3b-mi210-vram"]["env"]
    reg_fd = latest_roles.get("frontdoor") or {}
    reg_fd_gpu_cand = {str(k): str(v) for k, v in (reg_fd.get("gpu_candidate_env") or {}).items()}
    missing_a3b = sorted(k for k in c35b_gpu_env if k not in reg_fd_gpu_cand)
    if missing_a3b:
        drifts.append({
            "code": "MISSING_35B_A3B_CHAMPION_GPU_ENV",
            "severity": "HIGH",
            "location": f"champion_kernel_profiles.profiles.{latest_key}.roles.frontdoor.gpu_candidate_env",
            "detail": f"Missing {len(missing_a3b)} C27-r5 MI210 35B-A3B env knobs (GGML_HIP_GRAPHS, Q8_M1_BEFORE_MF, VATTN_RF, TF2_G2, QKV_CONCAT, etc.).",
            "actual": len(reg_fd_gpu_cand),
            "expected": missing_a3b,
        })

    # 5. Missing c27r5-35b-a3b-mi210-vram MI210 GPU profile in registry
    has_35b_gpu = any(
        isinstance(r, dict)
        and "35B-A3B" in str(r.get("model", ""))
        and "ROCM" in str(r.get("device", "")).upper()
        for r in latest_roles.values()
    )
    if not has_35b_gpu:
        drifts.append({
            "code": "MISSING_35B_A3B_MI210_PROFILE",
            "severity": "HIGH",
            "location": f"champion_kernel_profiles.profiles.{latest_key}.roles",
            "detail": "Missing dedicated MI210 100%-VRAM role for Qwen3.6-35B-A3B-MTP-Q8_0 (c27r5-35b-a3b-mi210-vram, p_min=0.00).",
            "actual": None,
            "expected": "c27r5-35b-a3b-mi210-vram",
        })

    # 6. Check CPU p_min > 0 hazard on GPU-eligible roles (roles.frontdoor vs MI210)
    fd_accel = (roles.get("frontdoor") or {}).get("acceleration") or {}
    fd_pmin = fd_accel.get("draft_p_min")
    fd_gpu_entry = latest_roles.get("frontdoor_mi210_vram") or {}
    fd_gpu_flags = fd_gpu_entry.get("flags") or {}
    fd_gpu_cli = _extract_cli_flag_map(fd_gpu_entry.get("cli_flags") or [])
    fd_gpu_pmin = fd_gpu_flags.get("draft_p_min")
    if fd_gpu_pmin is None:
        fd_gpu_pmin = fd_gpu_cli.get("draft_p_min")
    has_gpu_pmin_zero_guard = (
        "ROCM" in str(fd_gpu_entry.get("device", "")).upper()
        and fd_gpu_pmin is not None
        and float(fd_gpu_pmin) == 0.0
    )
    if fd_pmin is not None and float(fd_pmin) > 0.0 and not has_gpu_pmin_zero_guard:
        drifts.append({
            "code": "CPU_PMIN_GT_ZERO_GUARD_NEEDED",
            "severity": "HIGH",
            "location": "roles.frontdoor.acceleration.draft_p_min",
            "detail": (
                f"roles.frontdoor sets CPU draft_p_min={fd_pmin}; copying this onto MI210 GPU causes "
                "HIP graph thrashing (137.87 vs 295.52 sum t/s at np=4). GPU 35B-A3B must pin draft_p_min=0.00."
            ),
            "actual": fd_pmin,
            "expected": "0.75 (CPU-only) / 0.00 (MI210 GPU)",
        })

    # 7. Check worker_vision GPU env parity
    reg_wv = latest_roles.get("worker_vision") or {}
    reg_wv_env = {str(k): str(v) for k, v in (reg_wv.get("env") or {}).items()}
    if "ROCM" in str(reg_wv.get("device", "")).upper() and reg_wv_env.get("GGML_HIP_GRAPHS") != "1":
        drifts.append({
            "code": "MISSING_HIP_GRAPHS_ON_GPU_ROLE",
            "severity": "MEDIUM",
            "location": f"champion_kernel_profiles.profiles.{latest_key}.roles.worker_vision.env",
            "detail": "worker_vision lists device=ROCm0 without GGML_HIP_GRAPHS=1 (and C27-r5 places Qwen3-VL-30B-A3B on CPU_48T_HALF_SOCKET).",
            "actual": reg_wv_env,
            "expected": "CPU_48T_HALF_SOCKET or GGML_HIP_GRAPHS=1",
        })

    # 8. Verify 27B GPU-only invariant across BOTH catalog & registry
    cat_27b_cpu = [
        c["config_id"]
        for c in cat["configs"]
        if "27B" in str(c.get("model", "")).upper() and _is_cpu_surface(str(c.get("surface", "")))
    ]
    reg_27b_cpu = [
        k
        for k, v in latest_roles.items()
        if isinstance(v, dict) and "27B" in str(v.get("model", "")).upper() and _is_cpu_surface(_device_to_surface(str(v.get("device", "")), None))
    ]
    if cat_27b_cpu or reg_27b_cpu:
        drifts.append({
            "code": "GPU_ONLY_27B",
            "severity": "CRITICAL",
            "location": "27B_surface_policy",
            "detail": "Qwen3.8-27B appeared on a CPU surface.",
            "actual": {"catalog": cat_27b_cpu, "registry": reg_27b_cpu},
            "expected": [],
        })
    gpu_only_27b_verified = not cat_27b_cpu and not reg_27b_cpu

    # Structured patch proposal ready to merge into orchestration/model_registry.yaml
    registry_patch_proposal = {
        "schema": "epyc.model_registry_sync_proposal.v1",
        "target_file": "orchestration/model_registry.yaml",
        "runtime_defaults": {
            "binaries": {
                "base_dir": expected_cpu_bin,
                "gpu_base_dir": expected_gpu_bin,
            }
        },
        "champion_kernel_profiles": {
            "profiles": {
                "c27_r5_20261201": {
                    "branch": cat["lineage"]["c27r5_unified"]["branch"],
                    "source_sha": cat["lineage"]["c27r5_unified"]["short_sha"],
                    "full_sha": cat["lineage"]["c27r5_unified"]["head_commit"],
                    "llama_version": cat["lineage"]["c27r5_unified"]["llama_version"],
                    "stores": {
                        "cpu": expected_cpu_bin,
                        "gpu": expected_gpu_bin,
                    },
                    "roles": {
                        "architect_critic": {
                            "canonical_config_id": "c27r5-27b-df2-mi210-vram",
                            "model": "Qwen3.8-27B-Q8_0",
                            "device": "ROCm0",
                            "gpu_only": True,
                            "recommended_topology": "gpu_local_q1",
                            "env": dict(cat_by_id["c27r5-27b-df2-mi210-vram"]["env"]),
                        },
                        "frontdoor": {
                            "canonical_config_id": "c27r5-35b-a3b-cpu-24t-optimal",
                            "model": "Qwen3.6-35B-A3B-MTP-Q8_0",
                            "device": "CPU",
                            "recommended_topology": "quarter_24t",
                            "env": dict(cat_by_id["c27r5-35b-a3b-cpu-24t-optimal"]["env"]),
                        },
                        "frontdoor_mi210_vram": {
                            "canonical_config_id": "c27r5-35b-a3b-mi210-vram",
                            "model": "Qwen3.6-35B-A3B-MTP-Q8_0",
                            "device": "ROCm0",
                            "recommended_topology": "taskset -c 0-15",
                            "flags": {
                                "ngl": 99,
                                "fa": "on",
                                "kv_k": "q8_0",
                                "kv_v": "q8_0",
                                "no_mmap": True,
                                "n_batch": 2048,
                                "n_ubatch": 2048,
                                "spec_type": "draft-mtp",
                                "draft_max": 3,
                                "draft_p_min": 0.0,
                            },
                            "env": dict(c35b_gpu_env),
                        },
                        "inkling2_mi210_vram": {
                            "canonical_config_id": "c27r5-ink2-dspark-mi210-vram",
                            "model": "Inkling-2-Mini-GSQ-RCO-IQ3_S-hip100.gguf",
                            "device": "ROCm0",
                            "env": dict(cat_by_id["c27r5-ink2-dspark-mi210-vram"]["env"]),
                        },
                        "worker_vision_cpu": {
                            "canonical_config_id": "c27r5-vl-30b-a3b-cpu-48t-optimal",
                            "model": "Qwen3-VL-30B-A3B-Q4_K_M",
                            "device": "CPU",
                            "recommended_topology": "half_48t",
                            "env": dict(cat_by_id["c27r5-vl-30b-a3b-cpu-48t-optimal"]["env"]),
                        },
                        "architect_general": {
                            "canonical_config_id": "c27r5-q38fn-125b-cpu-48t-optimal",
                            "model": "Qwen3.8-Flash-Next-UD-IQ4_XS",
                            "device": "CPU",
                            "recommended_topology": "half_48t",
                            "env": dict(cat_by_id["c27r5-q38fn-125b-cpu-48t-optimal"]["env"]),
                        },
                        "architect_general_hybrid": {
                            "canonical_config_id": "c27r5-q38fn-125b-hybrid-mi210",
                            "model": "Qwen3.8-Flash-Next-UD-IQ4_XS",
                            "device": "ROCm0+CPU(16T)",
                            "env": dict(cat_by_id["c27r5-q38fn-125b-hybrid-mi210"]["env"]),
                        },
                        "deepseek_v4_1_flash_hybrid": {
                            "canonical_config_id": "c27r5-ds41f-460b-cpu-and-hybrid",
                            "model": "DeepSeek-V4.1-Flash-MXFP4",
                            "device": "ROCm0+CPU(96T)",
                            "recommended_topology": "socket_96t",
                            "env": dict(cat_by_id["c27r5-ds41f-460b-cpu-and-hybrid"]["env"]),
                        },
                    },
                }
            }
        },
    }

    return {
        "ok": len(drifts) == 0,
        "status": "IN_SYNC" if not drifts else "DRIFT_DETECTED",
        "registry_path": str(registry_path),
        "catalog_path": str(catalog_path),
        "drift_count": len(drifts),
        "drifts": drifts,
        "gpu_only_27b_verified": gpu_only_27b_verified,
        "registry_patch_proposal": registry_patch_proposal,
    }


def verify_run_health(
    spec: LaunchSpec,
    *,
    measured_tps: float | None = None,
    log_text: str = "",
    draft_acc: float | None = None,
) -> dict[str, Any]:
    """Fail-closed post-run/startup health verification against LaunchSpec."""
    violations: list[str] = []

    if measured_tps is not None and spec.min_tps_floor > 0.0:
        if float(measured_tps) < spec.min_tps_floor:
            violations.append(
                f"THROUGHPUT_REGRESSION: measured_tps={measured_tps:.2f} < min_tps_floor={spec.min_tps_floor:.2f} "
                f"for {spec.profile_id} (np={spec.np})"
            )

    if draft_acc is not None and spec.min_draft_acc_floor is not None:
        if float(draft_acc) < spec.min_draft_acc_floor:
            violations.append(
                f"DRAFT_ACC_REGRESSION: draft_acc={draft_acc:.4f} < min_draft_acc_floor={spec.min_draft_acc_floor:.4f}"
            )

    if log_text.strip():
        for pattern in spec.required_witness_logs:
            if pattern not in log_text:
                violations.append(f"MISSING_WITNESS_LOG: expected {pattern!r} in server log")
        forbidden_set = list(dict.fromkeys(list(spec.forbidden_witness_logs) + list(_GLOBAL_FORBIDDEN_LOG_PATTERNS)))
        for pattern in forbidden_set:
            if pattern in log_text:
                violations.append(f"SILENT_DISABLE_DETECTED: found {pattern!r} in server log")

    return {
        "ok": len(violations) == 0,
        "status": "OK" if not violations else "CONFIG_REGRESSION",
        "profile_id": spec.profile_id,
        "violations": violations,
        "measured_tps": measured_tps,
        "min_tps_floor": spec.min_tps_floor,
    }


def validate_all_profiles(path: Path | str = DEFAULT_CATALOG) -> dict[str, Any]:
    """Validate every profile in the canonical catalog at default and tested np values."""
    catalog = load_catalog(path)
    results: list[dict[str, Any]] = []
    errors: list[str] = []

    # Check 27B GPU-only invariant across catalog
    for entry in catalog["configs"]:
        pid = str(entry.get("config_id"))
        model = str(entry.get("model", ""))
        surface = str(entry.get("surface", ""))
        if "27B" in model.upper() and _is_cpu_surface(surface):
            errors.append(f"{pid}: 27B model on CPU surface {surface!r}")

    for entry in catalog["configs"]:
        pid = str(entry["config_id"])
        flags = entry.get("flags") or {}
        nps = flags.get("n_parallel_matrix") or [int(flags.get("n_parallel") or 1)]
        if pid == "c27r5-35b-a3b-mi210-vram":
            nps = [1, 4, 8, 16]
        for np_val in nps:
            spec = build_launch_spec(pid, np=int(np_val), path=path)
            results.append({
                "profile_id": pid,
                "np": int(np_val),
                "surface": spec.surface,
                "min_tps_floor": spec.min_tps_floor,
                "env_count": len(spec.env),
                "ok": True,
            })

    return {
        "ok": len(errors) == 0,
        "profile_count": len(catalog["configs"]),
        "validated_specs": len(results),
        "errors": errors,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serving-profile loader & fail-closed contract validator")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG, help="Canonical serving catalog JSON")
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY, help="Orchestrator model_registry.yaml")
    parser.add_argument("--validate-all", action="store_true", help="Validate all profiles in catalog")
    parser.add_argument("--show", type=str, default=None, help="Print LaunchSpec JSON for catalog profile_id")
    parser.add_argument("--show-role", type=str, default=None, help="Print LaunchSpec JSON for model_registry.yaml role")
    parser.add_argument("--audit-registry", action="store_true", help="Audit model_registry.yaml vs canonical profiles")
    parser.add_argument("--strict", action="store_true", help="With --audit-registry, exit 1 if drift is detected")
    parser.add_argument("--np", type=int, default=1, help="Parallel slots (-np)")
    parser.add_argument("--ctx", type=int, default=None, help="Context size (-c)")
    parser.add_argument("--port", type=int, default=18127, help="Server port")
    parser.add_argument("--bin-dir", type=str, default=None, help="Override store bin_dir")
    parser.add_argument("--allow-degraded", action="store_true", help="Allow degraded env launch with warnings")
    parser.add_argument(
        "--allow-variable-draft-graph-thrash",
        action="store_true",
        help="Allow MI210 GPU draft-mtp p_min > 0 with warnings",
    )
    args = parser.parse_args(argv)

    try:
        if args.validate_all:
            report = validate_all_profiles(args.catalog)
            print(json.dumps(report, indent=2))
            return 0 if report["ok"] else 1
        if args.audit_registry:
            report = registry_sync_audit(args.registry, args.catalog)
            print(json.dumps(report, indent=2))
            return 1 if (args.strict and not report["ok"]) else 0
        if args.show:
            spec = build_launch_spec(
                args.show,
                np=args.np,
                ctx=args.ctx,
                port=args.port,
                bin_dir=args.bin_dir,
                allow_degraded=args.allow_degraded,
                allow_variable_draft_graph_thrash=args.allow_variable_draft_graph_thrash,
                path=args.catalog,
            )
            print(json.dumps(spec.to_dict(), indent=2))
            return 0
        if args.show_role:
            spec = from_registry_role(
                args.show_role,
                np=args.np,
                ctx=args.ctx,
                port=args.port,
                bin_dir=args.bin_dir,
                allow_degraded=args.allow_degraded,
                allow_variable_draft_graph_thrash=args.allow_variable_draft_graph_thrash,
                registry_path=args.registry,
                catalog_path=args.catalog,
            )
            print(json.dumps(spec.to_dict(), indent=2))
            return 0
    except ServingProfileError as exc:
        print(json.dumps({"ok": False, "error_code": exc.code, "message": exc.message}, indent=2), file=sys.stderr)
        return 2

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
