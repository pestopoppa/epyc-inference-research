"""Read-only EPYC audit. The JSON omits unapproved kernel command-line fields."""
import json
import os
import re
import shlex
import stat
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIT = HERE / "host_irq_c6_audit.json"
CPU = Path("/sys/devices/system/cpu")
GROUPS = {"benchmark": range(48, 96), "reference": range(28, 48)}
BOOT_KEYS = (
    "nohz_full", "isolcpus", "rcu_nocbs", "processor.max_cstate", "amd_pstate",
    "idle", "cpuidle.off", "intel_idle.max_cstate", "irqaffinity", "nohz",
)


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def parse_loc(raw):
    lines = raw.splitlines()
    cpus = re.findall(r"CPU(\d+)", lines[0]) if lines else []
    values = next((line.split()[1:] for line in lines[1:] if line.strip().startswith("LOC:")), [])
    if not cpus or len(values) < len(cpus) or not all(v.isdigit() for v in values[:len(cpus)]):
        return {}
    return dict(zip(map(int, cpus), map(int, values)))


def irq_rates(before, after, elapsed):
    groups = {}
    for name, cpus in GROUPS.items():
        rates = {cpu: (after[cpu] - before[cpu]) / elapsed for cpu in cpus
                 if cpu in before and cpu in after and after[cpu] >= before[cpu]}
        groups[name] = {
            "per_cpu_hz": rates,
            "missing_cpus": sorted(set(cpus) - rates.keys()),
            "mean_hz": sum(rates.values()) / len(rates) if rates else None,
            "total_hz": sum(rates.values()) if rates else None,
        }
    return {"elapsed_s": elapsed, "groups": groups}


def idle_states(cpu_path):
    states = {}
    for state in sorted((cpu_path / "cpuidle").glob("state*")):
        fields = {}
        for key in ("name", "latency", "disable", "usage", "time"):
            value = read(state / key)
            fields[key] = int(value) if value and value.isdigit() else value
        states[state.name] = fields
    return states


def parse_numa(raw):
    nodes = {}
    for node, field, value in re.findall(r"^node (\d+) (size|free|cpus): *(.*)$", raw, re.MULTILINE):
        record = nodes.setdefault(node, {})
        record[field if field == "cpus" else field + "_mib"] = (
            list(map(int, value.split())) if field == "cpus" else int(value.split()[0])
        )
    return nodes


def numa_snapshot():
    nodes = parse_numa(subprocess.check_output(["numactl", "-H"], text=True))
    for node, record in nodes.items():
        raw = read(f"/sys/devices/system/node/node{node}/meminfo") or ""
        match = re.search(r"MemTotal:\s+(\d+) kB", raw)
        record["capacity_kib"] = int(match[1]) if match else None
    return nodes


def telemetry():
    freq = CPU / "cpu48/cpufreq"
    temperatures = {}
    for device in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        name = read(device / "name")
        if name not in {"k10temp", "zenpower", "spd5118", "jc42"}:
            continue
        temperatures[device.name] = {"driver": name, "millidegrees_c": {
            sensor.stem: read(sensor) for sensor in sorted(device.glob("temp*_input"))
        }}
    return {
        "temperatures": temperatures,
        "cpu48_idle": idle_states(CPU / "cpu48"),
        "cpu48_cpufreq": {key: read(freq / key) for key in
                         ("scaling_cur_freq", "scaling_driver", "scaling_governor", "boost")},
        "global_boost": read(CPU / "cpufreq/boost"),
        "amd_pstate_status": read(CPU / "amd_pstate/status"),
        "effective_nohz_full": read(CPU / "nohz_full"),
        "effective_isolated": read(CPU / "isolated"),
    }


def audit():
    cmdline = shlex.split(read("/proc/cmdline") or "")
    boot = {key: [v.partition("=")[2] or True for v in cmdline if v.partition("=")[0] == key]
            for key in BOOT_KEYS}
    # These settings accept CPU lists, numeric values or named kernel modes.
    boot = {key: [v if v is True or re.fullmatch(r"[a-zA-Z0-9_,:.-]+", v) else "redacted"
                  for v in values] for key, values in boot.items()}
    dma = Path("/dev/cpu_dma_latency")
    access = {"present": dma.exists(), "readable": os.access(dma, os.R_OK),
              "writable": os.access(dma, os.W_OK)}
    if access["present"]:
        info = dma.stat()
        access.update(mode=oct(stat.S_IMODE(info.st_mode)), root_owned=info.st_uid == 0)
    initial = telemetry()
    before = parse_loc(read("/proc/interrupts") or "")
    start = time.monotonic()
    time.sleep(2)
    after = parse_loc(read("/proc/interrupts") or "")
    elapsed = time.monotonic() - start
    return {"schema_version": 1, "boot": boot, "dma_latency_device": access,
            "numa": numa_snapshot(),
            "telemetry_before": initial, "telemetry_after": telemetry(),
            "timer_irq": irq_rates(before, after, elapsed)}


def rounded(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [rounded(item) for item in value]
    return value


def write_json(path, value):
    pending = path.with_suffix(".pending")
    # Exclusive creation prevents following a pre-existing symlink.
    with pending.open("x") as handle:
        json.dump(rounded(value), handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(path)


if __name__ == "__main__":
    write_json(AUDIT, audit())
