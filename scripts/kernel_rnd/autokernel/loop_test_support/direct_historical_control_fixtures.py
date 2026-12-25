"""Shared direct historical control fixtures."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import random
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from ..loop import direct_historical_control as owner
from ..loop.claim import HeldCpuClaim
from ..loop.measurement_capture import ArtifactStore


@contextmanager
def held(tmp_path, cpu_list="0-95"):
    path = tmp_path / "fixture.lock"
    with path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        value = HeldCpuClaim({"device_id": "cpu", "cpu_list": cpu_list, "regions": ["fixture"]}, [path])
        try:
            yield value
        finally:
            value._closing()
            fcntl.flock(stream, fcntl.LOCK_UN)
            value._released_now()


def synthetic_execution(tmp_path, monkeypatch, *, failed_op=False, escaped=False):
    """Original native shapes with deterministic synthetic outputs, not findings.

    Only host/process I/O is substituted. Existing T0 parsers, gates, raw
    validation, calibration solve, paired reducer and control runner are real.
    """
    from ..execution import t0_provider as tp
    from . import search_window_fixtures as _search_window
    source = tmp_path / "instrument"
    binaries = source / "build" / "bin"
    binaries.mkdir(parents=True)
    for name in (*owner.lc.INSTRUMENT_BUILD_TARGETS, "libggml-base.so.0", "libggml-cpu.so.0", "libggml.so.0"):
        (binaries / name).write_bytes(b"synthetic-not-executable:" + name.encode())
    monkeypatch.setattr(owner.lc, "INSTRUMENT_BINARY", binaries / "llama-bench")
    monkeypatch.setattr(owner.lc, "INSTRUMENT_ROOT", source)
    monkeypatch.setattr(tp, "_complete_anchor_toolchain", lambda *args: ("synthetic-gcc", "1"))
    original_window = owner.inference_window.InferenceCallWindow
    monkeypatch.setattr(owner.inference_window, "InferenceCallWindow", lambda **kwargs:
        original_window(tmp_path / "synthetic-inference-window.lock", **kwargs))

    class OriginalProcesses:
        def __init__(self, **kwargs):
            pass

        def run(self, argv, *, env, cwd, timeout_s):
            if any("verify_ggml_linkage.sh" in arg for arg in argv):
                fixture = Path(tp.__file__).parent / "fixtures" / "recorded_t0_linkage_pass.txt"
                if not fixture.exists():
                    fixture = next(Path(tp.__file__).parents[1].rglob("recorded_t0_linkage_pass.txt"))
                text = fixture.read_text().replace("/mnt/raid0/llm/llama.cpp-experimental/build-v8-sanitize/bin", str(binaries))
            elif "--help" in argv:
                text = ("Usage: test-backend-ops [mode] [-o <op,..>] [-b <backend>] "
                    "[--output <console|sql|csv>] [--suite-seed <n>] "
                    "[--autokernel-properties] [-j <n>]\n")
            elif str(binaries / "test-backend-ops") in argv:
                ops = owner.correctness.MANDATORY_BACKEND_OPS
                rows = [f"  {op}(type=f32): {'FAIL' if failed_op and index == 0 else 'OK'}"
                        for index, op in enumerate(ops)]
                text = ("Testing 1 devices\n\nBackend 1/1: CPU\n" + "\n".join(rows)
                        + f"\n  {len(ops) - int(failed_op)}/{len(ops)} tests passed\n"
                        + f"  Backend CPU: {'FAIL' if failed_op else 'OK'}\n"
                        + ("0/1 backends passed\nFAIL\n" if failed_op else "1/1 backends passed\nOK\n"))
            else:
                assert str(binaries / "llama-completion") in argv
                assert env["GGML_IQK"] in ("0", "1")
                text = "The capital is Paris."
            return tp.CompletedProcess(tuple(argv), tuple(sorted(env.items())), cwd, 0, text, "",
                .001, False, False, (12345,) if escaped else ())

    monkeypatch.setattr(tp, "SubprocessRunner", OriginalProcesses)
    monkeypatch.setattr(owner.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=b"synthetic-original-git-tree"))
    # Retained evidence resolution is captured before replacing subprocess; it
    # must not use the synthetic source-tree command for its GitTrackedIndex.
    resolution = owner.controls.HistoricalWinReplayDeclaration("iqk-prefill-port", "llama_cpu", "prefill",
        "higher_better", owner.controls.ReferenceBand(.03, .60), owner.LOCATOR, "carried_in_git")
    raw = (Path(owner.__file__).resolve().parents[4] / owner.LOCATOR).read_bytes()
    def resolve(store):
        return store.write("direct-historical-resolution", {
            "resolution": owner.controls.HistoricalWinResolution("llama_cpu", True, resolution,
                owner.schemas.Check("PASS", ("synthetic source index, original Git-carried bytes",)),
                durability_outcome="PASS").to_dict(),
            "repo_relative_locator": owner.LOCATOR, "original_size_bytes": len(raw),
            "original_sha256": hashlib.sha256(raw).hexdigest()})
    monkeypatch.setattr(owner, "_resolve", resolve)
    monkeypatch.setattr(owner.lc, "_linkage", lambda *args: ("2" * 64, "synthetic-linkage"))
    def preflight(root, **kwargs):
        (root / "preflight.json").write_text(json.dumps({"checks": {
            "synthetic_fixture_host": {"outcome": "PASS", "reasons": ["synthetic fixture only"]}}}))
    monkeypatch.setattr(owner.lc, "_write_preflight", preflight)
    config_root = tmp_path / "host"
    config_root.mkdir()
    config = _search_window.configuration(config_root, tuple(range(96)))
    for pid, parent in ((os.getpid(), 1), (1, 0)):
        proc = config_root / "proc" / str(pid)
        proc.mkdir()
        (proc / "stat").write_text(_search_window._stat(pid, parent))
        (proc / "cgroup").write_text("0::/fixture")
        (proc / "cmdline").write_bytes(b"/fixture/python\0")
    monkeypatch.setattr(owner.rw, "configuration", lambda *args, **kwargs: config)
    snapshot = owner.rw.snapshot
    def synthetic_snapshot(*args, **kwargs):
        body = snapshot(*args, **kwargs)
        body["storage"]["free_bytes"] = 300 * 1024 ** 3  # Explicit synthetic host quantity.
        return body
    monkeypatch.setattr(owner.rw, "snapshot", synthetic_snapshot)
    calls = []
    def measure(*, label, blocks, claim, held_claim, candidate_iqk, anchor_iqk,
                output_root, identity, anchor, **kwargs):
        assert held_claim.owner is claim
        held_claim.attest()
        if label == "historical_win_replay":
            assert writes.index("direct-historical-stopping-rule") < len(writes)
        calls.append(label)
        rng = random.Random(1 if label == "aa_calibration" else 2)
        count = owner.lc._fresh_pairs_per_block()
        rows, paired = [], []
        started = datetime.now(timezone.utc).isoformat()
        schedule = owner.st.OrderSchedule.derive(campaign_seed=identity.campaign_seed + "/" + label,
            candidate_id="akc-control-" + label, base_blocks=blocks)
        for index in range(blocks):
            center = 100 + rng.gauss(0, .1)
            anchors = tuple(center + rng.gauss(0, .01) for _ in range(count))
            candidates = tuple(value * (1.4 if candidate_iqk == "1" else 1 + rng.gauss(0, .001)) for value in anchors)
            block = owner.st.PairedBlock(index, owner.lc._unit_id(label=label, prompt=512),
                "selection", schedule.order_for(index), anchors, candidates,
                measured_at=started)
            paired.append(block)
            rows.append({"paired_block": block.to_list(), "complete": True, "refusals": [],
                "plan": {"pairs": count}, "invocations": [{}] * (2 * count),
                "checks": [["fixture_original_host", {"outcome": "PASS", "reasons": ["synthetic fixture"]}]]})
        def receipt(iqk):
            return {"params": dict(owner.lc._params(prompt=512), ggml_iqk=iqk),
                    "constructor_id": "ak.microbench.llama_cpu.prefill/v1", "constructor_sha256": "3" * 64,
                    "argv_sha256": "4" * 64, "binary_path": str(binaries / "llama-bench"),
                    "binary_sha256": hashlib.sha256((binaries / "llama-bench").read_bytes()).hexdigest(),
                    "source_root": str(source), "library_path": str(binaries)}
        raw = {"schema": "epyc.autokernel.microbench_raw_vector.v1", "recipe_id": owner.lc.RECIPE_ID,
            "candidate_id": "akc-control-" + label,
            "campaign_seed_sha256": hashlib.sha256((identity.campaign_seed + "/" + label).encode()).hexdigest(),
            "complete": True, "refusals": [], "order_control": {"outcome": "PASS", "reasons": []},
            "order_schedule": {"orders": [row.order for row in paired]},
            "candidate_receipt": receipt(candidate_iqk), "anchor_receipt": receipt(anchor_iqk),
            "anchor_identity": anchor.to_dict(), "blocks": rows, "checks": [],
            "started_at": started, "ended_at": datetime.now(timezone.utc).isoformat()}
        (output_root / "raw").mkdir(exist_ok=True)
        (output_root / "raw" / (label + ".json")).write_text(json.dumps(raw))
        return owner.lc._load_recorded_material(output_root, identity=identity, label=label,
            expected_blocks=blocks, prompt=512, candidate_iqk=candidate_iqk, anchor_iqk=anchor_iqk)[0]
    writes = []
    original_write = ArtifactStore.write
    def writing(self, namespace, body):
        writes.append(namespace)
        return original_write(self, namespace, body)
    monkeypatch.setattr(ArtifactStore, "write", writing)
    monkeypatch.setattr(owner.lc, "_measure", measure)
    return calls
