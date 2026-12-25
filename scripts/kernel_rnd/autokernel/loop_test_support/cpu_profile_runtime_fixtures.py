"""Shared cpu profile runtime fixtures."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import sys
from pathlib import Path
from unittest.mock import patch

from ..loop import cpu_profile as cp
from ..loop import native_model_preparation as mp
from ..loop import planned_serving as ps
from ..loop import profile_preparation as pp
from ..loop import resolved_recipe as rr
from ..loop import scheduling as sched
from ..loop import serving
from ..loop import standalone_inputs as si
from ..loop import unified_driver as ud
from . import legacy_cpu_serving_fixtures as _legacy_cpu_serving
from . import profile_preparation_runtime_fixtures as _profile_preparation_runtime
from . import standalone_inputs_fixtures as _standalone_inputs
from . import unified_driver_fixtures as _unified_driver
from . import unified_planner_fixtures as _unified_planner
from . import unified_planner_fixtures as planner_fixture


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture(tmp_path, *, perf_failure="", server_failure="", original_request=None):
    build = tmp_path / "build"
    (build / "bin").mkdir(parents=True)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"synthetic model bytes, not a GGUF model")
    dso = build / "bin/libggml.so"
    shutil.copyfile(Path("/lib/x86_64-linux-gnu/libm.so.6").resolve(), dso)
    runtime_dso = tmp_path / "runtime/libggml.so"
    runtime_dso.parent.mkdir()
    shutil.copy2(dso, runtime_dso)
    events = tmp_path / "child-events"
    python = str(Path(sys.executable).resolve())
    server = build / "bin/llama-server"
    server.write_text(f"#!{python}\n" + _legacy_cpu_serving.FIXTURE_PARENT_WATCH + f'''
import ctypes,json,os,sys,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
time.sleep(0.05)
ctypes.CDLL({str(runtime_dso)!r})
events=Path({str(events)!r})
with events.open('a') as f: f.write('server '+str(os.getpid())+'\\n')
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*a): pass
 def do_GET(self):
  self.send_response(200); self.end_headers(); self.wfile.write(b'{{}}')
 def do_POST(self):
  req=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
  if {original_request!r} is None:
   assert set(req)=={{'prompt','n_predict','temperature','top_p','top_k','cache_prompt'}}
   assert req['cache_prompt'] is False
  else:
   assert req=={original_request!r}
  time.sleep(0.04)
  data=b'bad-json' if {server_failure!r}=='json' else json.dumps({{'content':'synthetic',
   'stop':{server_failure!r}!='truncated','timings':{{'predicted_n':1 if {server_failure!r}=='eos' else req['n_predict'],
   'predicted_per_second':20.0}}}}).encode()
  self.send_response(500 if {server_failure!r}=='http' else 200);self.end_headers();self.wfile.write(data)
HTTPServer(('127.0.0.1',int(sys.argv[sys.argv.index('--port')+1])),Handler).serve_forever()
''')
    server.chmod(0o700)
    perf = tmp_path / "synthetic-perf"
    perf.write_text(f"#!{python}\n" + _legacy_cpu_serving.FIXTURE_PARENT_WATCH + f'''
import json,os,select,signal,sys,time
from pathlib import Path
events=Path({str(events)!r})
with events.open('a') as f: f.write('perf '+str(os.getpid())+'\\n')
failure={perf_failure!r}
if sys.argv[1]=='--version':
 print('wrong' if failure=='version' else 'SYNTHETIC-test-only');sys.exit(0)
if sys.argv[1]=='script':
 assert 'pid,tid,cpu,time,period,event,ip,sym,dso' in sys.argv
 data=json.loads(Path(sys.argv[sys.argv.index('-i')+1]).read_text())
 if failure=='script_stderr': sys.stderr.write('x'*200000);sys.stderr.flush()
 for stamp in data['times']:
  print(str(data['pid'])+'/'+str(data['pid'])+' ['+format(min(os.sched_getaffinity(0)),'03d')+'] '+format(stamp,'.9f')+': 100 cycles:u: 0000 synthetic_kernel ({str(dso)})')
 sys.exit(0)
if failure=='denied': sys.stderr.write('synthetic permission denied');sys.exit(7)
kind=sys.argv[1];pid=int(sys.argv[sys.argv.index('-p')+1])
if kind=='record': assert '--sample-cpu' in sys.argv
output=Path(sys.argv[sys.argv.index('-o')+1])
ctl,ack=map(int,next(x for x in sys.argv if x.startswith('--control=fd:')).split(':')[1].split(','))
done=False;enabled=False;times=[]
def stop(*args):
 global done
 done=True
signal.signal(signal.SIGINT,stop)
while not done:
 if enabled: times.append(time.monotonic())
 ready,_,_=select.select([ctl],[],[],0.002)
 if ready:
  cmd=os.read(ctl,4096)
  if not cmd: break
  if failure=='verbose': os.write(2,b'x'*200000)
  if failure=='bad_ack': os.write(ack,b'nope\\n');continue
  if cmd==b'enable\\n': enabled=True
  if cmd==b'disable\\n':
   enabled=False
   if failure=='disable_ack': continue
  os.write(ack,b'ack\\n\\x00')
if kind=='record': output.write_text(json.dumps({{'pid':pid,'times':times}}))
else:
 output.write_text('\\n'.join(json.dumps({{'counter-value':'100','unit':'','event':event,
  'event-runtime':100,'pcnt-running':100}}) for event in {cp.EVENTS!r}))
''')
    perf.chmod(0o700)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    cpus = sorted(os.sched_getaffinity(0))[:4]
    template = serving.Recipe(name="synthetic-cpu-profile", model=str(model), device="none",
        ngl=0, cpu_list=",".join(map(str, cpus)), threads=4, np=1, ctx=128, n_predict=2, temperature=0.6)
    if original_request is not None:
        from dataclasses import replace
        template = replace(template, ctx=8192, n_predict=original_request["n_predict"],
            temperature=original_request["temperature"], top_k=original_request["top_k"],
            spec_decode={"type": "draft-mtp", "draft_n_max": 3})
    argv = template.server_argv(build, port)
    artifacts = {"model": {"schema": rr.ARTIFACT_SCHEMA, "role": "model", "path": str(model), "sha256": sha(model)},
        "drafter": None,
        "executable": {"schema": rr.ARTIFACT_SCHEMA, "role": "executable", "path": str(server), "sha256": sha(server)},
        "dsos": [{"schema": rr.ARTIFACT_SCHEMA, "role": "dso", "path": str(dso), "sha256": sha(dso)}]}
    recipe = rr.resolve_canonical_launch(template, build_dir=build, command_argv=argv[3:],
        topology_prefix=argv[:3], launch_environment=template.server_env(build, base={}),
        artifact_identities=artifacts, backend="cpu", port=port,
        environment_policy={"schema": rr.ENVIRONMENT_POLICY_SCHEMA, "version": "synthetic-v1",
            "measurement_keys": [], "allowed_inherit_keys": [], "witnesses": {}},
        runtime_binary_dir=str(build / "bin"), runtime_ld_paths=[str(build / "bin")],
        provenance={"export_sha256": "d"*64, "instance_mode": "full", "source:launcher": "e"*64})
    if original_request is not None:
        from . import glm_frozen_requests_fixtures as _glm_frozen_requests
        # Direct loop test: no enrollment, model verification or sealed profile is issued.
        return None, None, None, {"resolved_recipe": recipe.to_dict(),
            "prompt_manifest": _glm_frozen_requests._manifest(original_request).to_dict(),
            "profiler": {"path": str(perf),
                "server_interpreter": {"path": python, "sha256": sha(python)}}}, events, None
    original_artifact = planner_fixture.artifact
    def issued_artifact(kind, ref, digit):
        value = original_artifact(kind, ref, digit)
        if kind == "build" and ref.endswith(":executable"):
            value.update(path=str(server), sha256=sha(server))
        return value
    # Author the actual executable in the fixture's original registry, before
    # resolve_manifest/target enrollment; never patch a verifier or settled row.
    with patch.object(planner_fixture, "artifact", issued_artifact):
        seed, _, resolved, target, target_digest = _unified_driver.runtime_driver(git_source=True, recipe=recipe)
    document = _standalone_inputs._document(tmp_path)
    (tmp_path / "resolved.json").write_text(json.dumps(resolved.to_dict()))
    document["driver_config"].update({"runtime_anchors": {target_digest: _unified_planner.runtime_anchor(target, recipe, tmp_path)},
        "runtime_dimensions": {}, "experiment_plans": {}, "execution_inputs": {}, "profiles": {}})
    from ..loop import unified_planner as up
    recipe = up.prepare_runtime_anchors(resolved,
        document["driver_config"]["runtime_anchors"]).recipes[target_digest]
    arm = ps.arm_identity(template, recipe)
    loaded = {"target_revision_digest": target_digest, "model_digest": sha(model), "quantization": "Q8_0",
        "recipe_digest": recipe.snapshot_digest, "executable_digest": arm["executable_digest"],
        "dso_digest": arm["dso_set_digest"]}
    manifest_body = {"model_path": str(model), "files": [{"path": ".", "sha256": sha(model)}]}
    manifest = tmp_path / "model-manifest.json"
    manifest.write_text(json.dumps({"schema": "epyc.autokernel.model_identity.v1", **manifest_body}))
    prep = {"schema": mp.SPEC_SCHEMA, "target_revision_digest": target_digest,
        "recipe_execution_digest": recipe.execution_digest, "entry_path": str(model), "entry_sha256": sha(model),
        "inventory_identity": {"model_id": str(model), "model_manifest": str(manifest),
            "model_manifest_sha256": sha(manifest), "model_sha256": cp._digest(manifest_body)}}
    prep["preparation_digest"] = cp._digest(prep)
    prompts = _unified_driver._prompt_manifest(recipe).to_dict()
    prompts["prompts"] = prompts["prompts"][:1]
    prompts["digest"] = cp._digest({key: value for key, value in prompts.items() if key != "digest"})
    storage = tmp_path / "artifacts"
    storage.mkdir(mode=0o700)
    config = {"schema": cp.CONFIG_SCHEMA, "mode": cp.MODE, "loaded_identity": loaded,
        "resolved_recipe": recipe.to_dict(), "prompt_manifest": prompts, "model_preparation": prep,
        "profiler": {"path": str(perf), "sha256": sha(perf), "version": "SYNTHETIC-test-only",
            "server_interpreter": {"path": python, "sha256": sha(python)}},
        "source_closure": cp.source_identity(), "storage": str(storage),
        "budgets": {"max_stage_seconds": 20.0, "teardown_seconds": 2.0, "control_seconds": 0.5,
            "reduce_seconds": 2.0, "max_raw_file_bytes": 1024**2, "max_total_raw_bytes": 32*1024**2,
            "max_parser_bytes": 1024**2, "max_rows": 10000, "max_symbols": 16,
            "max_metadata_bytes": 4*1024**2}}
    config_file = tmp_path / "cpu-profile-config.json"
    config_file.write_bytes(cp._canonical(config))
    binding = cp.build_installed_cpu_profile_binding({"path": str(config_file), "sha256": sha(config_file)},
                                                    valid_for_seconds=120.0)
    stage = sched.StageProposal(proposal_id="profile:synthetic-cpu", submitted_at=1.0, backend="cpu",
        target_revision=target_digest, alias_identity=target.workload_signature,
        frontier_id=target_digest, production_frontier=True, seed_id=None, stage_class="prerequisite",
        estimated_duration_seconds=22.0, estimated_claims=sched.ResourceVector(1.0, (), 0),
        eligible=True, eligibility_ref="1"*64, reservation_kind=None, full_region=True,
        compatibility_authority_refs=(), safe_chunking_declared=False)
    request = ud.ProfilePreparationRequest.from_dict({"schema": ud.PROFILE_REQUEST_SCHEMA,
        "target_revision_digest": target_digest, "stage_proposal": stage.to_dict(),
        "profile_contract": {"schema": ud.PROFILE_CONTRACT_SCHEMA, "adapter_id": cp.MECHANISM_ID,
                             "adapter_digest": binding.adapter_digest}})
    document["driver_config"]["profile_requests"] = {target_digest: request.to_dict()}
    document["manifest_digest"] = si._digest({key: value for key, value in document.items() if key != "manifest_digest"})
    materialized = si.materialize(si.StartupManifest.from_dict(document))
    containers = tmp_path / "containers"
    containers.mkdir()
    provider = _profile_preparation_runtime.SyntheticSelectedProfileProvider(containers, {target_digest: request})
    registry = si.ProviderRegistry({"fixture-lifecycle": si.ProviderBinding(lifecycle_provider=provider),
        "fixture-readiness": si.ProviderBinding(readiness_check=lambda: (True, None))},
        evidence_verifiers={"fixture-evidence": _standalone_inputs._verifier()},
        profile_bindings={cp.MECHANISM_ID: pp.InstalledProfilePreparationBinding({target_digest: binding})})
    return materialized, registry, target_digest, config, events, request
