"""Synthetic and live checks for weight VMA telemetry."""
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.kernel_rnd.autokernel.smaps_vmab_guard import (  # noqa: E402
    capture_vmab_smaps, compare_arm_smaps, parse_smaps_vmas,
)


def mapping(address="1000-2000", path="", rss=614400, swap=0, locked=0, flags="rd wr mr mw me ac sd"):
    return (f"{address} rw-p 00000000 00:00 0 {path}\n"
            f"Size: 1048576 kB\nRss: {rss} kB\nLocked: {locked} kB\n"
            f"Swap: {swap} kB\nVmFlags: {flags}\n")


def capture(monkeypatch, text):
    def read(path):
        assert str(path) == "/proc/123/smaps"
        return text
    monkeypatch.setattr(Path, "read_text", read)
    return capture_vmab_smaps(123)


def test_clean_locked_host(monkeypatch):
    snap = capture(monkeypatch, mapping(path="/models/a.gguf", locked=614400, flags="rd mr lo"))
    assert snap["total_rss_mib"] == snap["total_locked_mib"] == 600
    assert snap["total_swap_mib"] == 0
    assert not snap["swap_hazard_detected"]
    assert not snap["any_unlocked_weight_vma"]
    assert snap["vmas"][0]["has_lo_flag"]
    assert snap["vmas"][0]["range"] == "1000-2000"
    assert snap["vmas"][0]["size_mib"] == 1024
    assert snap["vmas"][0]["vmflags"] == ["rd", "mr", "lo"]


def test_unlocked_vmab_swap(monkeypatch):
    snap = capture(monkeypatch, mapping(locked=614400, flags="rd lo")
                   + mapping("3000-4000", swap=409600))
    assert len(snap["vmas"]) == 2
    assert snap["total_swap_mib"] == 400
    assert snap["total_rss_mib"] == 1200
    assert snap["total_locked_mib"] == 600
    assert snap["any_unlocked_weight_vma"] and snap["swap_hazard_detected"]


@pytest.mark.parametrize("start,end,growth,hazard", [
    (0, 0, False, False), (0, 400, True, True),
    (400, 400, False, True), (400, 0, False, True),
])
def test_arm_comparison(start, end, growth, hazard):
    result = compare_arm_smaps({"total_swap_mib": start}, {"total_swap_mib": end})
    assert result["swap_growth_detected"] is growth
    assert result["swap_hazard_detected"] is hazard
    assert result["flags"] == (["SWAPPED_BASELINE_HAZARD"] if hazard else [])


def test_filtering_and_swapped_out_candidate():
    text = (mapping(rss=1024) + mapping("3000-4000", path="/usr/lib/liblarge.so")
            + mapping("5000-6000", rss=0, swap=614400)
            + mapping("7000-8000", path="[anon:repack]"))
    assert [v["range"] for v in parse_smaps_vmas(text)] == ["5000-6000", "7000-8000"]


@pytest.mark.parametrize("threshold", [-1, float("nan"), float("inf")])
def test_bad_threshold(threshold):
    with pytest.raises(ValueError):
        parse_smaps_vmas("", threshold)


def test_read_failure_propagates(monkeypatch):
    def fail(path):
        raise PermissionError("denied")
    monkeypatch.setattr(Path, "read_text", fail)
    with pytest.raises(PermissionError):
        capture_vmab_smaps(123)


def test_live_self():
    snap = capture_vmab_smaps(os.getpid(), min_rss_mib=0)
    assert snap["vmas"]
    for field in ("total_rss_mib", "total_locked_mib", "total_swap_mib"):
        assert snap[field] >= 0
