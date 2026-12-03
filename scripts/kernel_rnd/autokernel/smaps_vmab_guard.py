"""Read-only weight-VMA residency telemetry; never establishes weight identity.

Anonymous mappings are repack candidates, not proof of VMA B. The size filter
uses RSS + swap so that swapping a candidate out cannot hide the hazard.
Totals cover selected candidates only. Read/permission failures propagate.
"""

from pathlib import Path
import math
import re

_HEADER = re.compile(r"^([0-9a-fA-F]+-[0-9a-fA-F]+)\s+\S+\s+\S+\s+\S+\s+\d+(?:\s+(.*))?$")
_FIELDS = {"Size": "size_mib", "Rss": "rss_mib", "Locked": "locked_mib", "Swap": "swap_mib"}


def parse_smaps_vmas(smaps_text, min_rss_mib=512.0):
    """Return large anonymous or recognizable model-file mapping candidates.

    Linux smaps reports kB in units of 1024 bytes. File-backed candidates are
    GGUF, safetensors, and conventional model/weight .bin files.
    """
    if not math.isfinite(min_rss_mib) or min_rss_mib < 0:
        raise ValueError("min_rss_mib must be finite and nonnegative")
    candidates = []
    current = None
    eligible = False
    for line in smaps_text.splitlines():
        match = _HEADER.match(line)
        if match:
            path = (match.group(2) or "").removesuffix(" (deleted)").lower()
            eligible = (not path or path == "[heap]" or path.startswith("[anon:")
                        or path.startswith("[anon_shmem:")
                        or path.endswith((".gguf", ".safetensors"))
                        or (path.endswith(".bin") and any(
                            word in path for word in ("model", "weight", "pytorch"))))
            current = {"range": match.group(1), "size_mib": 0.0,
                       "rss_mib": 0.0, "locked_mib": 0.0, "swap_mib": 0.0,
                       "vmflags": [], "has_lo_flag": False}
            if eligible:
                candidates.append(current)
            continue
        if current is None or not eligible:
            continue
        key, sep, value = line.partition(":")
        if sep and key in _FIELDS:
            current[_FIELDS[key]] = float(value.split()[0]) / 1024.0
        elif key == "VmFlags" and sep:
            current["vmflags"] = value.split()
            current["has_lo_flag"] = "lo" in current["vmflags"]
    return [v for v in candidates if v["rss_mib"] + v["swap_mib"] >= min_rss_mib]


def capture_vmab_smaps(pid, min_rss_mib=512.0):
    """Capture locked host and unlocked repack candidates from /proc/<pid>."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise ValueError("pid must be a positive integer")
    vmas = parse_smaps_vmas(Path(f"/proc/{pid}/smaps").read_text(), min_rss_mib)
    return {"vmas": vmas,
            "total_rss_mib": sum(v["rss_mib"] for v in vmas),
            "total_locked_mib": sum(v["locked_mib"] for v in vmas),
            "total_swap_mib": sum(v["swap_mib"] for v in vmas),
            "any_unlocked_weight_vma": any(not v["has_lo_flag"] for v in vmas),
            "swap_hazard_detected": any(v["swap_mib"] > 0 for v in vmas)}


def compare_arm_smaps(start_snap, end_snap):
    """Flag pre-existing swap as well as swap introduced during an arm."""
    start = start_snap["total_swap_mib"]
    end = end_snap["total_swap_mib"]
    growth = end > start
    hazard = growth or start > 0 or end > 0
    return {"start_swap_mib": start, "end_swap_mib": end,
            "swap_growth_mib": end - start, "swap_growth_detected": growth,
            "swap_hazard_detected": hazard,
            "flags": ["SWAPPED_BASELINE_HAZARD"] if hazard else []}
