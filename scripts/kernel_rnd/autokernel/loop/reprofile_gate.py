"""AK-EVAL-KEEPTIME: compatibility re-export from ``autokernel.reprofile_gate``."""
from __future__ import annotations

from ..reprofile_gate import (  # noqa: F401
    BUILD_FILE_NAMES, BUILD_FILE_SUFFIXES, REASON_CODE, SHARED_HEADER_SUFFIXES,
    GateDecision, changed_identifiers, evaluate, hotspot_files, hotspot_name,
    hotspot_symbols, is_parseable_unified_diff, is_shared_or_build_path,
    maybe_skip_reprofile, parse_diff_paths, record_skip, safe_keep_diff, skip_reason)
