from __future__ import annotations



def _budgets(**overrides):
    result = {"max_samples": 32, "max_pending_markers": 16, "max_processes": 16,
              "max_proc_entries": 64, "max_retained_bytes": 4 * 1024 * 1024,
              "max_read_bytes": 65536, "max_map_entries": 32, "max_fd_entries": 16,
              "max_cpu_ids": 32, "max_numa_rows": 16, "max_dso_entries": 8,
              "phase_ack_timeout_s": 0.2, "join_timeout_s": 0.2,
              "max_probe_duration_s": 0.2}
    result.update(overrides)
    return result
