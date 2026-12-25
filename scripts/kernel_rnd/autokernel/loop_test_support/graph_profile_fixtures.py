"""Shared graph profile fixtures."""

from __future__ import annotations

import hashlib
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..loop import graph_profile_capture as c


class CaptureFixture(unittest.TestCase):
    def setUp(self):
        times = itertools.chain(("2026-01-01T00:00:00Z", "2026-01-01T00:00:02Z"), itertools.repeat("2026-01-01T00:00:04Z"))
        clock = patch.object(c, "writer_utc", side_effect=lambda: next(times))
        clock.start()
        self.addCleanup(clock.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw = {role: str(self.root / role) for role in c.ROLES}
        for role, path in self.raw.items():
            Path(path).write_text("\n".join(c.KNOBS) if role == "compiled_strings" else role)
        self.binary = self.root / "libggml-cpu.so"
        self.binary.write_bytes("\n".join(c.KNOBS).encode())
        def h(path):
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.p = {"capture_id": "synthetic-1", "owner": "synthetic-owner", "recorded_at": "2026-01-01T00:00:00Z",
                  "source": {"commit": "a"*40, "tree": "b"*40, "profiler_source_sha256": "c"*64},
                  "binary": {"path": str(self.binary), "sha256": h(self.binary), "mtime_ns": self.binary.stat().st_mtime_ns,
                             "build_commit": "a"*40, "compiled_knobs": list(c.KNOBS), "compiled_strings_sha256": h(self.raw["compiled_strings"])},
                  "knobs": dict.fromkeys(c.KNOBS), "threads": 2,
                  "graph": {"identity_sha256": h(self.raw["graph_identity"]), "identity_method": "owner_structural_receipt", "filter_semantics": "native_nnodes_eq_min_max_after_global_skip"},
                  "eval": {"skip": 0, "warmup_semantics": "skip_first_global_graph_evaluations_not_phase_detection", "accumulation_semantics": "post_skip_shape_filtered_node_index_aggregate", "measuring_thread": "thread0_wall_compute", "dispersion_semantics": "wall_max_accumulated_eval_and_threshold_spikes_no_thread_vector"},
                  "iqk": "disabled", "raw_paths": self.raw}
        self.raw["node_table"] = None
        self.p["outputs"] = {"node_table": {"availability": "unavailable", "path": None},
                             "log": {"availability": "retained_stderr", "path": self.raw["log"]},
                             "mm": {"availability": "unavailable", "path": None}}
        self.p["knobs"].update(GGML_CPU_PROF="1", GGML_CPU_PROF_PERNODE_FILE=self.raw["pernode"])
        self.p['measurement_metadata'] = {'schema':'epyc.graph_profile_measurement_metadata.v1',
            'date':'2026-01-01','category':'BASELINE','protocol_id':None,
            'metrics':[{'measurement_id':'synthetic-node-wall','metric':'node.wall_us',
                        'selector':{'kind':'node','identity':0,'field':'wall_us'},'metric_direction':'lower_better',
                        'unit':'us','claim':'Recorded instrumented thread-zero wall cost',
                        'reps_basis':'native_node_evals','attestation_role':'pernode'}]}
        self.o = {"started_at": "2026-01-01T00:00:01Z", "observed_at": "2026-01-01T00:00:02Z", "owner": self.p["owner"], "capture_id": self.p["capture_id"], "binary_sha256": h(self.binary), "effective_knobs": self.p["knobs"], "effective_threads": 2, "graph_identity_sha256": self.p["graph"]["identity_sha256"], "thread_availability": "unavailable"}
        self.closed = {"ended_at": "2026-01-01T00:00:03Z", "closed_at": "2026-01-01T00:00:04Z", "producer_exited": True, "all_handles_closed": True, "owner": self.p["owner"], "capture_id": self.p["capture_id"]}
        self.pre, self.during, self.seal = (self.root / name for name in ("pre.json", "during.json", "seal.json"))

    def phases(self):
        c.begin(self.pre, self.p)
        c.during(self.during, self.pre, self.o)
