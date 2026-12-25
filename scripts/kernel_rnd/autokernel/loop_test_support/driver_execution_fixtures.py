from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import threading
import time
from ..loop import a2_unit_permit
from ..loop import campaign_control
from ..loop import experiment_plan
from ..loop import measurement_capture as mc
from ..loop import native_capture_control as nc
from .. import journal as journal_module
from ..loop import planned_serving
from ..loop import observation_binding as ob
from ..loop import scheduling
from ..loop import unified_driver
from ..loop import unified_worker
from ..loop import worker_lifecycle as wl
from . import unified_driver_fixtures as _driver_fixtures
from . import unified_planner_fixtures as _planner_fixtures
from . import unified_worker_fixtures as _worker_fixtures
from . import lifecycle_observation_fixtures as _observation_fixtures
from . import worker_lifecycle_fixtures as _lifecycle_fixtures


class HeldProvider:
    """Explicit test provider; its claims prove no real resource ownership."""

    def __init__(self, root):
        self.root = root
        self.authorization = None
        self.claim_threads = []

    def authorize(self, request, container_id, deadline):
        del request
        grant = wl.GrantReceipt("test-grant", 1, deadline, wl.monotonic_clock_domain())
        self.authorization = wl.AuthorizedLaunch(
            grant, container_id, _lifecycle_fixtures.MockOwnedContainer(self.root, container_id))
        return self.authorization

    def refresh(self, authorization, deadline):
        del deadline
        return authorization.grant

    def release(self, authorization, deadline):
        del authorization, deadline
        return True

    def inspect_pending(self, identity, deadline):
        del identity, deadline
        return wl.PendingAcquisitionInspection(
            "absent", None, "test provider certifies no acquisition")

    def describe_active_observation_claim(
            self, *, authorization, request, unit_id,
            process_generation_id, deadline):
        del request, unit_id, process_generation_id, deadline
        self.claim_threads.append(threading.current_thread().name)
        body = {"schema": wl.ACTIVE_OBSERVATION_CLAIM_SCHEMA,
                "grant_id": authorization.grant.grant_id,
                "grant_generation": authorization.grant.generation,
                "container_id": authorization.container_id,
                "held_claim": {"logical_cpus": sorted(os.sched_getaffinity(0))[:4],
                               "gpu_devices": []},
                "active_claim_ref": f"fixture-claim:{authorization.container_id}"}
        return {**body, "claim_digest": wl._digest(body)}

    def close_held_receipt(self, *, authorization, request, worker_id,
                           worker_generation, container_identity,
                           lifecycle_started_at, released_at, deadline):
        del container_identity, deadline
        receipt = scheduling.HeldClaimReceipt(
            f"held:{worker_id}:{worker_generation}", request.request_id, "cpu", "search",
            lifecycle_started_at, released_at, worker_generation,
            authorization.grant.generation, (f"test:{authorization.container_id}",),
            0.5, (), 1024, ("0",), {request.request_id: 1.0})
        return wl.TrustedHeldClaimReceipt(
            request.request_id, request.plan_digest, worker_id, worker_generation,
            authorization.grant.grant_id, authorization.grant.generation,
            authorization.container_id, authorization.grant.clock_domain,
            lifecycle_started_at, released_at, receipt)


class DirectUnitAuthority:
    """Test-only adapter feeding the same bounded parent evidence cache."""

    def __init__(self, parent, start):
        self.parent, self.start = parent, start

    def admit(self, *, sequence, plan_digest, unit, prior_completion_digest):
        del plan_digest, prior_completion_digest
        return unified_worker.UnitPermit(
            sequence, unit.unit_id, unit.process_id, f"test-fence:{sequence}",
            self.start.provider_deadline, self.start.grant_id,
            self.start.grant_generation, self.start.container_id, True, "test held")

    def complete(self, *, sequence, fence, observation):
        key, completion = self.parent.request_completion(
            start=self.start, sequence=sequence, fence=fence, observation=observation)
        deadline = time.monotonic() + 2
        while completion is None and time.monotonic() < deadline:
            time.sleep(0.001)
            completion = self.parent.poll_completion(key)
        assert completion is not None
        return completion

    def verify_continuation(self, raw, plan, prompts, previous_lineage_id):
        del raw, plan, prompts, previous_lineage_id
        return False


def _resume(controller, campaign_id):
    digest = campaign_control.command_digest(
        operation="resume", payload={}, campaign_id=campaign_id, config_generation=1)
    controller.apply_command({
        "schema": campaign_control.COMMAND_SCHEMA, "campaign_id": campaign_id,
        "config_generation": 1, "request_id": "resume-execution",
        "operation": "resume", "payload": {}, "payload_digest": digest,
        "expected_control_revision": 0})


def _command(controller, operation, request_id):
    payload = {}
    digest = campaign_control.command_digest(
        operation=operation, payload=payload,
        campaign_id=controller.resolved.campaign_id,
        config_generation=controller.config_generation)
    return controller.apply_command({
        "schema": campaign_control.COMMAND_SCHEMA,
        "campaign_id": controller.resolved.campaign_id,
        "config_generation": controller.config_generation,
        "request_id": request_id, "operation": operation, "payload": payload,
        "payload_digest": digest,
        "expected_control_revision": controller.control_revision})


def _owned_stack(tmp_path, monkeypatch, *, return_code=0, recipe=None):
    driver, _old, enrolled, _target, target_digest = _driver_fixtures.runtime_driver(
        git_source=True, recipe=recipe)
    original_input = driver.execution_inputs[target_digest]
    prompt_body = original_input.prompt_manifest.to_dict()
    prompt_body["prompts"] = prompt_body["prompts"][:1]
    prompt_body["digest"] = unified_driver._digest({
        key: value for key, value in prompt_body.items() if key != "digest"})
    prompts = planned_serving.FrozenPromptManifest.from_dict(prompt_body)
    driver.execution_inputs = {target_digest: unified_driver.ExecutionInput(
        target_digest, prompts, original_input.max_stage_seconds,
        original_input.teardown_seconds, original_input.instrument_id)}
    plan_key, original_plan = next(iter(driver.experiment_plans.items()))
    plan_body = original_plan.to_dict()
    for unit in plan_body["expected_units"]:
        unit["expected_prompt_ids"] = ["p1"]
    driver.experiment_plans = {plan_key: experiment_plan.ExperimentPlan.from_dict(plan_body)}
    base, _ = _planner_fixtures.scheduler()
    config = scheduling.SchedulerConfig.from_dict(
        base.to_dict() | {"config_id": enrolled.campaign_id})
    engine = scheduling.SchedulerEngine(
        config, scheduling.initial_state(config, enrolled.campaign_id))
    containers = tmp_path / "containers"
    containers.mkdir(mode=0o700)
    provider = HeldProvider(containers)
    controller = campaign_control.CampaignController(
        enrolled, tmp_path / "controller", snapshot_version=3,
        scheduler_engine=engine, readiness_check=lambda: (True, None),
        lifecycle_provider=provider)
    controller.__enter__()
    _resume(controller, enrolled.campaign_id)
    driver.controller = controller
    driver.scheduler = engine

    lifecycle = controller._worker_lifecycle
    assert lifecycle is not None

    def fake_wait(process, fd, nonce, contract_digest, request, authorization, held_grant,
                  deadline, *, planned_invocation, container_identity, worker_id,
                  worker_generation, container_id):
        del fd, authorization
        start = unified_worker.WorkerStart(
            nonce, request.request_id, planned_invocation.prepared.prepared_digest,
            request.plan_digest, request.lineage_id, request.stage_id,
            lifecycle.binding.campaign_id, lifecycle.binding.config_digest,
            lifecycle.binding.config_generation, lifecycle.binding.supervisor_id,
            lifecycle.binding.supervisor_incarnation, worker_id, worker_generation,
            held_grant.grant_id, held_grant.generation, container_id,
            wl.process_identity(os.getpid()), container_identity, held_grant.clock_domain,
            deadline)
        planned_invocation.start = start
        authority = DirectUnitAuthority(planned_invocation.parent_authority, start)
        times = iter(f"2026-09-09T00:00:{index:02d}Z" for index in range(20))
        reference = unified_worker.run_prepared_stage(
            planned_invocation.prepared, start, _test_authority=authority,
            _test_membership_probe=lambda _: None, _test_measure=_worker_fixtures._measure,
            clock=lambda: 1.0, wall_clock=times.__next__)
        planned_invocation._reference = reference
        planned_invocation._reference_digest = unified_worker._digest(reference.to_dict())
        return {"schema": wl.OUTCOME_SCHEMA, "nonce": nonce,
                "contract_digest": contract_digest, "child_pid": process.pid,
                "return_code": return_code, "forwarded_signal": None, "stdout_bytes": 0,
                "stderr_bytes": 0, "stdout_sha256": hashlib.sha256(b"").hexdigest(),
                "stderr_sha256": hashlib.sha256(b"").hexdigest(),
                "stdout_truncated": False, "stderr_truncated": False}

    monkeypatch.setattr(lifecycle, "_wait_outcome", fake_wait)
    return driver, controller, lifecycle, engine


def _as_observed_v2(prepared, measurement_callable, *, scientific_adapters=None,
                    search_window_configuration=None):
    store = mc.ArtifactStore(prepared.artifact_root)
    try:
        instrument = ob.seal_loaded_instrument(
            store=store, measurement_callable=measurement_callable,
            fence_clock=time.monotonic, serving_timer=time.time,
            scientific_adapters=scientific_adapters,
            search_window_configuration=search_window_configuration)
    finally:
        store.close()
    plan_row = prepared.plan.to_dict() | {
        "schema": experiment_plan.PLAN_SCHEMA_V2,
        "loaded_instrument": instrument.to_dict(),
        "anchor_identity": planned_serving.arm_identity(
            prepared.runtime_pair.anchor.template, prepared.runtime_pair.anchor,
            loaded_instrument=instrument.to_dict()),
        "candidate_identity": planned_serving.arm_identity(
            prepared.runtime_pair.candidate.template, prepared.runtime_pair.candidate,
            loaded_instrument=instrument.to_dict())}
    plan = experiment_plan.ExperimentPlan.from_dict(plan_row)
    dispatch = unified_worker._plain(prepared.dispatch)
    proposal_row = dispatch["proposal"] | {"experiment_plan_digest": plan.digest}
    proposal = unified_worker.up.UnifiedProposal.from_dict(proposal_row)
    dispatch["proposal"] = proposal.to_dict()
    dispatch["experiment_intent"]["proposal_digest"] = proposal.digest
    dispatch["experiment_intent"]["experiment_plan_digest"] = plan.digest
    dispatch = unified_worker.up.DispatchRequest(**dispatch).to_dict()
    body = prepared.body() | {
        "schema": unified_worker.PREPARED_SCHEMA_V2, "dispatch": dispatch,
        "plan": plan.to_dict(), "capture_context_base":
            unified_worker._plain(prepared.capture_context_base)
            | {"instrument_id": instrument.identity_sha256}}
    return unified_worker.PreparedPlannedServingStage.from_dict(
        {**body, "prepared_digest": unified_worker._digest(body)}), instrument


def _observation_configuration(prepared):
    requested = {recipe.execution_digest: {
        "logical_cpus": sorted(os.sched_getaffinity(0))[:4], "numa_nodes": [0, 1],
        "thp_mode": "madvise"}
        for recipe in (prepared.runtime_pair.anchor, prepared.runtime_pair.candidate)}
    return ob.ParentObservationConfiguration(
        # Original owning T0 collection runs while placement is still held.
        # Its declared 30 s stage + 2 s teardown needs 329 samples at 100 ms.
        # Pin sufficient finite capacity; retain the 4 MiB byte cap and real
        # marker checks, rather than sizing from a successful run's duration.
        requested, {}, 0.1, 0.2, _observation_fixtures._budgets(
            max_samples=512, phase_ack_timeout_s=0.5, join_timeout_s=0.5))


def _run_real_controller_child_v2_capture_and_restart(
        tmp_path, monkeypatch, *, producer_type, recipe=None,
        scientific_adapters=None, search_window_configuration=None, prepare_transport=None,
        inspect_result=None):
    driver, controller, lifecycle, engine = _owned_stack(
        tmp_path, monkeypatch, recipe=recipe)
    # Restore the actual lifecycle watcher; this test does not inject a completion.
    monkeypatch.undo()
    issued = driver.tick(now=1.0)
    prepared = driver.materialize_runtime(issued)
    measure_module_path = tmp_path / "fixture_measure.py"
    measure_module_path.write_text("""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from autokernel.loop import worker_lifecycle as wl

def _stat(pid, start, ticks):
    fields = ['0'] * 40
    fields[0], fields[11], fields[12] = 'S', str(ticks), '0'
    fields[19], fields[36] = str(start), '0'
    return f'{pid} (fixture-server) ' + ' '.join(fields) + '\\n'

def observed_measure(template, build_dir, port, **kwargs):
    del build_dir, port
    session = kwargs['observation_session']
    preparation_root = os.environ.get('AUTOKERNEL_MODEL_PREPARATION_ROOT')
    if preparation_root:
        selected = kwargs['resolved_recipe']
        matches = []
        for path in Path(preparation_root).iterdir():
            if not path.is_file():
                continue
            try:
                row = json.loads(path.read_bytes())
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if row.get('schema') == 'epyc.autokernel.scheduled_model_preparation_binding.v1':
                preparation = row['preparation']
                if (preparation['recipe_execution_digest'] == selected.execution_digest
                        and preparation['entry_path'] == selected.model.path
                        and preparation['entry_sha256'] == selected.model.sha256):
                    matches.append(row)
        if len(matches) != 1:
            raise AssertionError('measurement started before model preparation receipt')
    proc_root = Path(os.environ['AUTOKERNEL_FIXTURE_PROC_ROOT'])
    pid_log = Path(os.environ['AUTOKERNEL_FIXTURE_PID_LOG'])
    server = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)'],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    fixture_cpus = {int(value) for value in
                    os.environ['AUTOKERNEL_FIXTURE_CPUS'].split(',')}
    os.sched_setaffinity(server.pid, fixture_cpus)
    identity = wl.process_identity(server.pid)
    with pid_log.open('a', encoding='ascii') as stream:
        stream.write(f'{identity.pid} {identity.start_ticks}\\n')
    root = proc_root / str(server.pid)
    (root / 'fd').mkdir(parents=True, exist_ok=True)
    (root / 'stat').write_text(_stat(server.pid, identity.start_ticks, 1))
    (root / 'status').write_text(
        'Cpus_allowed_list:\\t' + ','.join(str(value) for value in sorted(fixture_cpus))
        + '\\nMems_allowed_list:\\t0-1\\n')
    container = session.context['worker_binding']['container_identity']['path']
    (root / 'cgroup').write_text(f'0::{{container}}\\n')
    (root / 'numa_maps').write_text(
        '00400000 default kernelpagesize_kB=2048 N0=2\\n')
    (root / 'smaps_rollup').write_text(
        'Rss: 40 kB\\nAnonHugePages: 4 kB\\nShmemPmdMapped: 0 kB\\nFilePmdMapped: 8 kB\\n')
    (root / 'maps').write_text('')
    try:
        session.start()
        session.phase('load')
        session.attach_target(server.pid)
        for phase in ('placement', 'health', 'warmup', 'measurement'):
            session.phase(phase)
        # A labelled synthetic interval, not model work: let both actual
        # observer loops run DURING the fixture's measurement window.
        import time
        time.sleep(0.04)
        session.checkpoint('measurement_end')
        prompt_id, body = kwargs['frozen_requests'][0]
        kwargs['observation'].append({
            'schema': 'epyc.autokernel.serving_observation.v1',
            'process_pid': server.pid,
            'requests': [{'phase': 'measurement', 'slot_index': 0,
                'prompt_id': prompt_id, 'request_sha256': hashlib.sha256(body).hexdigest(),
                'predicted_n': template.n_predict, 'predicted_per_second': 10.0,
                'terminal': True, 'error': None}],
            'residency': {'status': 'mocked'}, 'teardown': 'terminated', 'failure': None})
        return 10.0
    finally:
        session.phase('teardown')
        server.terminate()
        server.wait(timeout=2)
        session.finish()
""", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("fixture_measure", measure_module_path)
    assert spec is not None and spec.loader is not None
    measure_module = importlib.util.module_from_spec(spec)
    sys.modules["fixture_measure"] = measure_module
    spec.loader.exec_module(measure_module)
    prepared, _instrument = _as_observed_v2(
        prepared, measure_module.observed_measure,
        scientific_adapters=scientific_adapters,
        search_window_configuration=search_window_configuration)
    if prepare_transport is not None:
        prepared = prepare_transport(prepared)
    transport_units = (prepared.selected_range.units(prepared.plan)
                       if prepared.selected_range is not None else prepared.plan.expected_units)
    store = mc.ArtifactStore(prepared.artifact_root)
    validator = nc.NativeCaptureValidator(
        binding=nc.NativeCaptureBinding(
            prepared.capture_context_base["campaign_id"],
            prepared.capture_context_base["config_digest"],
            prepared.capture_context_base["config_generation"],
            prepared.capture_context_base["supervisor_id"],
            prepared.capture_context_base["supervisor_incarnation"]),
        store=store, fence_provider=lambda *_args: None,
        observation_verifiers=ob.ParentObservationVerifiers())
    controller.register_native_capture(validator)
    authority = unified_worker.ParentUnitEvidenceAuthority(
        max_records=len(prepared.plan.expected_units) * (
            3 + len(unified_worker.OBSERVATION_WINDOW_MARKERS)))
    producer = producer_type(
        authority, prepared, lifecycle, _observation_configuration(prepared))
    invocation = unified_worker.PlannedWorkerInvocation.open(prepared, authority)
    probe_root = tmp_path / "fixture-probe"
    pid_log = tmp_path / "owned-serving-pids.txt"
    worker_script = tmp_path / "unified_worker.py"
    bootstrap_script = tmp_path / "worker_bootstrap.py"
    bootstrap_script.write_bytes(
        Path(wl.__file__).with_name("worker_bootstrap.py").read_bytes())
    source_root = Path(__file__).resolve().parents[2]  # scripts/kernel_rnd, cwd-independent
    fixture_cpus = sorted(os.sched_getaffinity(0))[:4]
    worker_script.write_text(f"""
import argparse, os, sys, types
from pathlib import Path
sys.path.insert(0, {str(source_root)!r})
yaml = types.ModuleType('yaml')
class UnavailableYamlError(Exception):
    pass
yaml.YAMLError = UnavailableYamlError
yaml.safe_load = lambda *_args, **_kwargs: (_ for _ in ()).throw(UnavailableYamlError())
sys.modules['yaml'] = yaml
from autokernel.loop import unified_worker as uw
from autokernel.loop import lifecycle_observation as lo
sys.path.insert(0, {str(tmp_path)!r})
from fixture_measure import observed_measure
parser = argparse.ArgumentParser()
parser.add_argument('--start-fd', type=int, required=True)
parser.add_argument('--control-fd', type=int, required=True)
parser.add_argument('--result-fd', type=int, required=True)
args = parser.parse_args()
root = Path({str(probe_root)!r})
proc, cpu, cgroups = root / 'proc', root / 'cpu', root / 'cgroup'
proc.mkdir(parents=True)
(cgroups / 'owned').mkdir(parents=True)
for index, number in enumerate({fixture_cpus!r}):
    siblings, node = str(number), index % 2
    item = cpu / f'cpu{{number}}'
    (item / 'topology').mkdir(parents=True)
    (item / 'topology' / 'thread_siblings_list').write_text(siblings)
    (item / f'node{{node}}').mkdir()
Path({str(probe_root / 'boot')!r}).write_text(
    Path('/proc/sys/kernel/random/boot_id').read_text(), encoding='ascii')
(root / 'pressure').write_text(
    'some avg10=0 avg60=0 avg300=0 total=10\\nfull avg10=0 avg60=0 avg300=0 total=2\\n')
(root / 'thp').write_text('always [madvise] never\\n')
(proc / 'meminfo').write_text(
    'MemAvailable: 1000 kB\\nSwapFree: 500 kB\\nSwapTotal: 500 kB\\n')
(proc / 'vmstat').write_text('pswpin 0\\npswpout 0\\n')
(root / 'global-vram').write_text('0\\n')
(root / 'kfd').mkdir()
probe = lo.FilesystemProbe(proc_root=proc, sysfs_cpu_root=cpu,
    boot_id_path=root / 'boot', memory_psi_path=root / 'pressure',
    thp_enabled_path=root / 'thp', cgroup_root=cgroups,
    global_vram_paths={{'gpu0': root / 'global-vram'}})
os.environ['AUTOKERNEL_FIXTURE_PROC_ROOT'] = {str(probe_root / 'proc')!r}
os.environ['AUTOKERNEL_FIXTURE_PID_LOG'] = {str(pid_log)!r}
os.environ['AUTOKERNEL_FIXTURE_CPUS'] = {','.join(str(value) for value in fixture_cpus)!r}
os.environ['AUTOKERNEL_MODEL_PREPARATION_ROOT'] = {
    str(prepared.artifact_root) if scientific_adapters is not None else ''!r}
uw.run_from_fds(start_fd=args.start_fd, control_fd=args.control_fd,
    result_fd=args.result_fd, _test_membership_probe=lambda _start: None,
    _test_measure=observed_measure,
    _test_observation_probe=probe)
""", encoding="utf-8")
    invocation._worker_path = worker_script
    invocation.argv = (
        invocation._interpreter, "-I", "-B", str(worker_script),
        "--start-fd", str(invocation._start_read),
        "--control-fd", str(invocation._control_child),
        "--result-fd", str(invocation._result_write))
    real_popen = wl.subprocess.Popen

    def fixture_bootstrap(argv, *args, **kwargs):
        if (isinstance(argv, tuple) and len(argv) > 4
                and Path(argv[4]).name == "worker_bootstrap.py"):
            argv = (*argv[:4], str(bootstrap_script), *argv[5:])
        return real_popen(argv, *args, **kwargs)

    monkeypatch.setattr(wl.subprocess, "Popen", fixture_bootstrap)
    selected_dispatch = prepared.selected_dispatch
    request = invocation.stage_request(
        request_id=selected_dispatch.request_id if selected_dispatch else "v2-real-fixture",
        lineage_id=selected_dispatch.lineage_id if selected_dispatch else "v2-lineage",
        stage_id=selected_dispatch.stage_id if selected_dispatch else "v2-stage",
        control_revision=controller.control_revision)
    producer.start()
    terminal = None
    try:
        terminal = controller.run_worker_stage(request, planned_invocation=invocation)
    finally:
        producer.stop_and_join()
    assert terminal.accepted
    a2_rows = [entry.payload for entry in controller._journal.read_all()
               if entry.kind == journal_module.KIND_A2_RUNTIME_EXECUTION]
    # AKU-04f: a selected launch is bracketed by its v2 unit chain; legacy writes none.
    assert [row["kind"] for row in a2_rows] == (
        ["INTENT", "PERMIT_ISSUED", "LAUNCHED", "TERMINAL"] if selected_dispatch else [])
    claim_threads = controller._lifecycle_provider.claim_threads
    assert all(name == "autokernel-parent-evidence" for name in claim_threads)
    checks_per_unit = 1 if search_window_configuration is None else 2
    assert len(claim_threads) >= checks_per_unit * len(transport_units)
    start = invocation.start
    assert start is not None
    reference = invocation.result_reference()
    fence = controller.worker_result_fence(terminal)
    reopened, _ = unified_worker.reopen_deferred_result(
        reference, prepared=prepared, start=start, terminal=terminal, fence=fence)
    if inspect_result is not None:
        inspect_result(prepared=prepared, start=start, terminal=terminal,
                       fence=fence, reference=reference, result=reopened)
    with controller.native_capture_callback() as capture:
        receipts = unified_worker.ingest_deferred_result(
            reference, prepared=prepared, start=start, terminal=terminal,
            fence=fence, capture_transaction=capture)
    assert len(receipts) == len({unit.arm for unit in transport_units})
    descendant_events = [row for row in controller._active_worker_events
                         if row["event"] == "OWNED_DESCENDANT_CAPTURED"]
    # Terminal projection clears the active list; durable replay below proves retention.
    assert descendant_events == []
    identities = []
    for line in pid_log.read_text(encoding="ascii").splitlines():
        pid, ticks = (int(value) for value in line.split())
        identities.append(wl.ProcessIdentity(
            pid, ticks, wl.process_identity(os.getpid()).boot_id))
    assert len(identities) == len(transport_units)
    assert all(not wl.same_process(identity) for identity in identities)
    for identity in identities:
        print(f"OWNED_V2_SERVING_PID pid={identity.pid} "
              f"start_ticks={identity.start_ticks} alive=false")

    store.close()
    controller_store = controller.store
    resolved = driver.resolved
    provider = controller._lifecycle_provider
    replay_engine = scheduling.SchedulerEngine(
        engine.config, scheduling.initial_state(engine.config, resolved.campaign_id))
    controller.close()
    restarted = campaign_control.CampaignController(
        resolved, controller_store, snapshot_version=3, scheduler_engine=replay_engine,
        readiness_check=lambda: (True, None), lifecycle_provider=provider)
    restarted.__enter__()
    try:
        # A restart replays the terminal but deliberately does not re-authorize it
        # as current-owner state in the new supervisor incarnation.
        assert restarted.worker_terminal_for_request(
            request_id=request.request_id, plan_digest=request.plan_digest,
            lineage_id=request.lineage_id, stage_id=request.stage_id) is None
        assert all(restarted.native_capture(item.record_id) is not None
                   for item in receipts)
        lifecycle_rows = [entry.payload for entry in restarted._journal.read_all()
                          if entry.kind == journal_module.KIND_WORKER_LIFECYCLE]
        captured = [row for row in lifecycle_rows
                    if row["event"] == "OWNED_DESCENDANT_CAPTURED"]
        assert len(captured) == len(transport_units)
        projection = wl.project_events(lifecycle_rows)
        assert not projection.active
        replayed_terminal = projection.terminal[terminal.worker_id]
        assert replayed_terminal["data"]["result_digest"] == terminal.result_digest
        assert restarted._acquisition_projection.pending is None
        if a2_rows:   # replayed terminal is final: never a relaunch authority
            state = a2_unit_permit.project_unit(list(restarted.replay_a2_unit_records(
                a2_unit_permit.unit_key(a2_rows[0]))))
            assert state.phase == "terminal" and state.terminal_status == "valid"
            assert not a2_unit_permit.may_relaunch(state)
    finally:
        restarted.close()
    return prepared, reopened, tuple(identities)
