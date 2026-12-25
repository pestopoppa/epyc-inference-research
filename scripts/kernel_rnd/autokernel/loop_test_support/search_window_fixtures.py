"""Shared search window fixtures."""

from __future__ import annotations

from ..execution import microbench
from ..loop import search_window as sw


def configuration(tmp_path, cpus=(0,)):
    for name in ("proc", "sys", "claims", "storage"):
        (tmp_path / name).mkdir(exist_ok=True)
    for cpu in cpus:
        root = tmp_path / "sys" / f"cpu{cpu}"
        (root / "cpufreq").mkdir(parents=True, exist_ok=True)
        (root / "topology").mkdir(exist_ok=True)
        for name, value in (("scaling_cur_freq", "3000000"), ("cpuinfo_min_freq", "1000000"),
                            ("cpuinfo_max_freq", "4000000")):
            (root / "cpufreq" / name).write_text(value)
        (root / "topology" / "physical_package_id").write_text("0")
    (tmp_path / "proc" / "loadavg").write_text("0 0 0 1/1 1")
    (tmp_path / "proc" / "uptime").write_text("10000 9000")
    (tmp_path / "proc" / "locks").write_text("")
    (tmp_path / "claims" / "cpu_region.GLOBAL.fixture.lock").write_text("")
    return sw.InstalledSearchWindowConfiguration(str(tmp_path / "claims"),
        str(tmp_path / "proc"), str(tmp_path / "sys"), str(tmp_path / "storage"),
        ("fixture",), microbench.HostStatePolicy(nominal_khz=3000000), 1,
        sw.source_digest())


def _stat(pid, parent):
    return f"{pid} (fixture) " + " ".join(["S", str(parent)] + ["0"] * 17 + ["123"] + ["0"] * 12)
